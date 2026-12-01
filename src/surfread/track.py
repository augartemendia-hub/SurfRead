"""M1: detect and track the surfer, pick the main rider, smooth, and crop.

Pipeline (two streaming passes over the video, so memory stays small):

1. **Detect + track** every frame with a backend:
   - ``yolo``: ultralytics YOLO person detection + built-in ByteTrack.
   - ``blob``: dark-blob detector + :class:`SimpleTracker` (synthetic fixture, no ML).
   Each box also gets a *water fraction*: how much of a ring around it looks like
   sea or whitewater, so people on the beach are ignored.
2. **Select** the main surfer: the longest track whose ring is mostly water.
3. **Smooth** its trajectory (gap interpolation + Gaussian filter; size is smoothed
   harder than position so the zoom stays steady).
4. **Crop** a stabilised square window around the surfer into ``crop.mp4`` and
   render debug overlays into ``debug/``.

All thresholds live in ``config/tracking.yaml``.
"""

from __future__ import annotations

import csv
import importlib.util
import math
import os
import sys
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
import numpy.typing as npt

from surfread.config import resolve_repo_path
from surfread.video import Frame, VideoInfo, iter_frames, open_writer

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Box:
    """A tracked bounding box in pixel coordinates (``x1, y1`` top-left)."""

    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    water: float = 0.0

    @property
    def center(self) -> tuple[float, float]:
        """Box centre ``(cx, cy)``."""
        return (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0

    @property
    def size(self) -> tuple[float, float]:
        """Box ``(width, height)``."""
        return self.x2 - self.x1, self.y2 - self.y1


Detection = tuple[tuple[float, float, float, float], float]
"""``((x1, y1, x2, y2), score)`` before a track id is assigned."""


class TrackerBackend(Protocol):
    """Turns a stream of frames into per-frame lists of tracked boxes."""

    name: str

    def track(self, frames: Iterable[Frame]) -> Iterator[list[Box]]:
        """Yield the tracked boxes of each frame, in order."""
        ...


# --------------------------------------------------------------------------- geometry


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersection-over-union of two ``(x1, y1, x2, y2)`` boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def gaussian_smooth(x: FloatArray, sigma: float) -> FloatArray:
    """Smooth a 1-D signal with a Gaussian kernel (same length).

    The ends are padded by extrapolating a least-squares line fitted to the first
    and last ``radius + 1`` samples, so linear motion is preserved exactly (no lag
    at the start/end of a track) while noise at the ends is still averaged out.
    """
    if sigma <= 0 or len(x) < 2:
        return x.astype(np.float64, copy=True)
    radius = max(1, int(3.0 * sigma + 0.5))
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    k /= k.sum()
    xf = x.astype(np.float64)
    m = min(len(xf), radius + 1)
    t = np.arange(m, dtype=np.float64)
    head_fit = np.polyfit(t, xf[:m], 1)
    tail_fit = np.polyfit(t, xf[-m:], 1)
    head = np.polyval(head_fit, np.arange(-radius, 0, dtype=np.float64))
    tail = np.polyval(tail_fit, np.arange(m, m + radius, dtype=np.float64))
    padded = np.concatenate([head, xf, tail])
    return np.convolve(padded, k, mode="valid")


def water_fraction(
    frame: Frame, xyxy: tuple[float, float, float, float], cfg: dict[str, Any]
) -> float:
    """Fraction of the ring of pixels around a box that looks like sea or whitewater."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = xyxy
    pad = float(cfg["ring_pad_frac"]) * max(x2 - x1, y2 - y1)
    rx1, ry1 = max(0, int(x1 - pad)), max(0, int(y1 - pad))
    rx2, ry2 = min(w, math.ceil(x2 + pad)), min(h, math.ceil(y2 + pad))
    if rx2 <= rx1 or ry2 <= ry1:
        return 0.0
    hsv = cv2.cvtColor(frame[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2HSV)
    ring = np.ones(hsv.shape[:2], dtype=bool)
    ix1, iy1 = max(0, int(x1) - rx1), max(0, int(y1) - ry1)
    ix2, iy2 = math.ceil(x2) - rx1, math.ceil(y2) - ry1
    ring[iy1:iy2, ix1:ix2] = False
    if not ring.any():
        return 0.0
    hue, sat, val = hsv[..., 0][ring], hsv[..., 1][ring], hsv[..., 2][ring]
    sea = (hue >= int(cfg["water_hue_min"])) & (hue <= int(cfg["water_hue_max"]))
    foam = (val >= int(cfg["foam_min_value"])) & (sat <= int(cfg["foam_max_saturation"]))
    return float(np.mean(sea | foam))


# --------------------------------------------------------------------------- backends


class SimpleTracker:
    """Greedy IoU / centre-distance tracker (enough for the synthetic fixture)."""

    def __init__(self, min_iou: float, max_center_dist: float, max_age: int) -> None:
        self.min_iou = min_iou
        self.max_center_dist = max_center_dist
        self.max_age = max_age
        self._tracks: dict[int, tuple[tuple[float, float, float, float], int]] = {}
        self._next_id = 1

    def update(self, detections: list[Detection]) -> list[Box]:
        """Associate this frame's detections with existing tracks and return boxes."""
        pairs: list[tuple[float, float, int, int]] = []
        for tid, (tbox, _age) in self._tracks.items():
            tcx, tcy = (tbox[0] + tbox[2]) / 2, (tbox[1] + tbox[3]) / 2
            for di, (dbox, _score) in enumerate(detections):
                ov = iou(tbox, dbox)
                dist = math.hypot((dbox[0] + dbox[2]) / 2 - tcx, (dbox[1] + dbox[3]) / 2 - tcy)
                if ov >= self.min_iou or dist <= self.max_center_dist:
                    pairs.append((-ov, dist, tid, di))
        pairs.sort()
        used_t: set[int] = set()
        assigned: dict[int, int] = {}
        for _negiou, _dist, tid, di in pairs:
            if tid in used_t or di in assigned:
                continue
            used_t.add(tid)
            assigned[di] = tid
        out: list[Box] = []
        for di, (dbox, score) in enumerate(detections):
            new_id = assigned.get(di)
            if new_id is None:
                new_id = self._next_id
                self._next_id += 1
            self._tracks[new_id] = (dbox, 0)
            out.append(Box(new_id, dbox[0], dbox[1], dbox[2], dbox[3], score))
        seen = {b.track_id for b in out}
        for tid in list(self._tracks):
            if tid not in seen:
                tbox, age = self._tracks[tid]
                if age + 1 > self.max_age:
                    del self._tracks[tid]
                else:
                    self._tracks[tid] = (tbox, age + 1)
        return out


class BlobBackend:
    """Dark-blob detector + :class:`SimpleTracker`. Used for the synthetic fixture."""

    name = "blob"

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.blob = cfg["blob"]
        self.trk = cfg["simple_tracker"]

    def detect(self, frame: Frame) -> list[Detection]:
        """Find dark compact blobs (the synthetic surfer)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = (gray <= int(self.blob["max_gray"])).astype(np.uint8)
        n, _labels, stats, _cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
        max_area = float(self.blob["max_area_frac"]) * frame.shape[0] * frame.shape[1]
        dets: list[Detection] = []
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            if int(self.blob["min_area"]) <= area <= max_area:
                dets.append(((float(x), float(y), float(x + w), float(y + h)), 1.0))
        return dets

    def track(self, frames: Iterable[Frame]) -> Iterator[list[Box]]:
        """Detect and track blobs frame by frame."""
        tracker: SimpleTracker | None = None
        for frame in frames:
            if tracker is None:
                diag = math.hypot(frame.shape[0], frame.shape[1])
                tracker = SimpleTracker(
                    float(self.trk["min_iou"]),
                    float(self.trk["max_center_dist_frac"]) * diag,
                    int(self.trk["max_age"]),
                )
            yield tracker.update(self.detect(frame))


class YoloBackend:
    """ultralytics YOLO person detection + ByteTrack."""

    name = "yolo"

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg["yolo"]

    def track(self, frames: Iterable[Frame]) -> Iterator[list[Box]]:
        """Run ``model.track(persist=True)`` on each frame."""
        configure_ultralytics()
        from ultralytics import YOLO  # type: ignore[attr-defined,unused-ignore]

        weights = resolve_repo_path(str(self.cfg["weights"]))
        weights.parent.mkdir(parents=True, exist_ok=True)
        # Typed as Any: ultralytics is optional, so its stubs differ between envs.
        model: Any = YOLO(str(weights))
        for frame in frames:
            res = model.track(
                frame,
                persist=True,
                tracker=str(self.cfg["tracker"]),
                classes=[int(self.cfg["person_class"])],
                conf=float(self.cfg["conf"]),
                imgsz=int(self.cfg["imgsz"]),
                device=yolo_device(str(self.cfg.get("device", "cpu"))),
                verbose=False,
            )[0]
            boxes: Any = res.boxes
            if boxes is None or boxes.id is None:
                yield []
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            ids = boxes.id.int().cpu().tolist()
            conf = boxes.conf.cpu().numpy()
            yield [
                Box(int(t), float(xy[0]), float(xy[1]), float(xy[2]), float(xy[3]), float(c))
                for t, xy, c in zip(ids, xyxy, conf, strict=True)
            ]


def yolo_device(choice: str) -> str:
    """``auto`` → Apple GPU (``mps``) when torch has it, else ``cpu``."""
    if choice != "auto":
        return choice
    try:
        import torch

        return "mps" if torch.backends.mps.is_available() else "cpu"
    except ImportError:  # pragma: no cover
        return "cpu"


def configure_ultralytics() -> None:
    """Keep ultralytics' settings/cache inside the repo (``models/.ultralytics``)."""
    cfg_dir = resolve_repo_path("models/.ultralytics")
    cfg_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cfg_dir))


def ultralytics_available() -> bool:
    """True if the optional ``ultralytics`` package is installed."""
    return importlib.util.find_spec("ultralytics") is not None


def make_backend(cfg: dict[str, Any], name: str | None = None) -> TrackerBackend:
    """Build the backend named ``name`` (or ``cfg['detector']``); ``auto`` prefers YOLO."""
    choice = name or str(cfg.get("detector", "auto"))
    if choice == "auto":
        if ultralytics_available():
            choice = "yolo"
        else:
            print(
                "warning: ultralytics not installed - using the blob detector "
                "(only suitable for the synthetic fixture). Install with `uv sync --extra ml`.",
                file=sys.stderr,
            )
            choice = "blob"
    if choice == "yolo":
        if not ultralytics_available():
            raise RuntimeError("detector 'yolo' needs ultralytics: run `uv sync --extra ml`")
        return YoloBackend(cfg)
    if choice == "blob":
        return BlobBackend(cfg)
    raise ValueError(f"Unknown detector: {choice!r}")


# --------------------------------------------------------------------------- shots


def frame_hist(frame: Frame, shots_cfg: dict[str, Any]) -> npt.NDArray[np.float32]:
    """Normalised hue/saturation histogram of a downscaled frame (for cut detection)."""
    width = int(shots_cfg["resize_width"])
    small = cv2.resize(frame, (width, max(1, round(frame.shape[0] * width / frame.shape[1]))))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    bins = int(shots_cfg["hist_bins"])
    hist = cv2.calcHist([hsv], [0, 1], None, [bins, bins], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return np.asarray(hist, dtype=np.float32)


def shot_starts(
    cut_dist: list[float],
    threshold: float,
    hists: list[npt.NDArray[np.float32]] | None = None,
    revert_frames: int = 0,
    revert_dist: float | None = None,
) -> list[int]:
    """First frame of every shot, given the histogram distance of each frame to the previous.

    With ``hists`` and ``revert_frames``, a jump is not a cut when the picture comes back
    within ``revert_frames``: some frame up to that far matches the frame before the jump
    again (distance below ``revert_dist``, default ``threshold``). Someone walking past the
    camera or a flash changes the colours for a moment; a real cut does not come back (own
    clip: a backpack in front of the lens for 0.6 s split one ride in two).
    """
    starts = [0]
    i = 1
    while i < len(cut_dist):
        if cut_dist[i] < threshold:
            i += 1
            continue
        back = None
        if hists is not None and revert_frames > 0:
            before = hists[i - 1]
            for j in range(i, min(len(hists), i + revert_frames + 1)):
                d = float(cv2.compareHist(before, hists[j], cv2.HISTCMP_BHATTACHARYYA))
                if d < (threshold if revert_dist is None else revert_dist):
                    back = j
                    break
        if back is None:
            starts.append(i)
            i += 1
        else:
            i = back + 1
    return starts


# --------------------------------------------------------------------------- selection


@dataclass
class Tracklet:
    """The boxes of one tracker id within one shot."""

    shot: int
    track_id: int
    boxes: dict[int, Box]

    @property
    def start(self) -> int:
        """First frame."""
        return min(self.boxes)

    @property
    def end(self) -> int:
        """Last frame."""
        return max(self.boxes)

    @property
    def water(self) -> float:
        """Median water fraction around the boxes."""
        return float(np.median([b.water for b in self.boxes.values()]))


def build_tracklets(per_frame: list[list[Box]], shots: list[int]) -> list[Tracklet]:
    """Group boxes by (shot, track id): a tracker id that survives a scene cut is split."""
    groups: dict[tuple[int, int], dict[int, Box]] = defaultdict(dict)
    for i, boxes in enumerate(per_frame):
        shot = int(np.searchsorted(shots, i, side="right")) - 1
        for b in boxes:
            groups[(shot, b.track_id)][i] = b
    return [Tracklet(s, t, bx) for (s, t), bx in groups.items()]


def _box_dist(a: Box, b: Box) -> float:
    """Centre distance normalised by the mean box size (longer side of each box).

    The longer side, not the height: in a turn with spray the box gets wide and short,
    and a height-only scale broke a surfer's track in two.
    """
    (ax, ay), (bx, by) = a.center, b.center
    scale = max((max(a.size) + max(b.size)) / 2, 1e-6)
    return math.hypot(ax - bx, ay - by) / scale


def _extrapolate(t: Tracklet, frame: int, n_last: int) -> Box:
    """Box of ``t`` moved to ``frame`` with the mean velocity of its last ``n_last`` frames."""
    last = sorted(t.boxes)[-max(2, n_last) :]
    b = t.boxes[last[-1]]
    if len(last) < 2:
        return b
    (x0, y0), (x1, y1) = t.boxes[last[0]].center, b.center
    dt = last[-1] - last[0]
    vx, vy = (x1 - x0) / dt, (y1 - y0) / dt
    k = frame - last[-1]
    return Box(b.track_id, b.x1 + vx * k, b.y1 + vy * k, b.x2 + vx * k, b.y2 + vy * k, b.score)


def _size_ok(a: Box, b: Box, max_ratio: float) -> bool:
    ratio = max(a.size[1], 1e-6) / max(b.size[1], 1e-6)
    return 1 / max_ratio <= ratio <= max_ratio


def link_frame(a: Tracklet, b: Tracklet, cfg: dict[str, Any], fps: float = 25.0) -> int | None:
    """Hand-off frame if ``b`` plausibly continues ``a`` (same person, new id), else None.

    Overlapping tracklets hand off where their boxes are closest (this also cuts an
    id switch out of ``b``); otherwise ``b`` must reappear close to where ``a`` ended,
    within a short gap, and the hand-off is b's first frame after ``a.end``. Gaps are
    measured in seconds (``stitching.max_gap_s``), so the same limit holds at 25 and 60 fps.
    """
    st = cfg["stitching"]
    if b.shot != a.shot or b.end <= a.end or b.start <= a.start:
        return None
    max_ratio = float(st["max_size_ratio"])
    common = sorted(set(a.boxes) & set(b.boxes))
    if common:
        d, f = min((_box_dist(a.boxes[f], b.boxes[f]), f) for f in common)
        if d <= float(st["max_overlap_dist"]) and _size_ok(a.boxes[f], b.boxes[f], max_ratio):
            return f
    # Gap (or id switch onto the surfer after ``a`` ended): continue from a's last box
    # to b's first box after it.
    later = [f for f in b.boxes if f > a.end]
    if not later:
        return None
    first_b = min(later)
    gap = first_b - a.end
    if gap > float(st["max_gap_s"]) * fps:
        return None
    limit = min(
        float(st["max_gap_dist"]) + float(st["gap_dist_per_s"]) * (gap - 1) / fps,
        float(st["gap_dist_cap"]),
    )
    n = max(2, round(float(st["velocity_s"]) * fps))
    predicted = _extrapolate(a, first_b, n)
    # Sizes are compared as medians over a few frames: the last boxes before a
    # detector loses someone (spray, a jump) are often truncated and much smaller.
    h_a = _median_height(a, n, last=True)
    h_b = _median_height(b, n, last=False, after=a.end)
    # Across a gap the pose may change a lot (crouched in an aerial, standing up after it):
    # a looser size ratio (own clip 2: 1.64 after an aerial).
    gap_ratio = float(st.get("gap_max_size_ratio", max_ratio))
    size_ok = 1 / gap_ratio <= h_a / max(h_b, 1e-6) <= gap_ratio
    ok = _box_dist(predicted, b.boxes[first_b]) <= limit and size_ok
    return first_b if ok else None


def _median_height(t: Tracklet, n: int, last: bool, after: int = -1) -> float:
    """Median box height of the last (or first, after ``after``) ``n`` frames of ``t``."""
    frames = sorted(f for f in t.boxes if f > after)
    pick = frames[-n:] if last else frames[:n]
    return float(np.median([t.boxes[f].size[1] for f in pick])) if pick else 1.0


@dataclass
class Selection:
    """The chosen surfer: tracklet segments ``(track_id, first, last)`` and their boxes."""

    shot: int
    segments: list[tuple[int, int, int]]
    boxes: dict[int, Box]


def select_main_track(
    per_frame: list[list[Box]],
    cfg: dict[str, Any],
    shots: list[int] | None = None,
    fps: float = 25.0,
) -> Selection | None:
    """Stitch tracklets into chains and pick the longest chain surrounded by water.

    The water test (blue / green sea or white foam around the box) keeps people on the
    beach out. Against the light the sea is golden or grey, so it can reject every
    candidate (backlight clip: 0.18 water, the surfer found in 111 / 116 frames by the
    detector): then the candidates above ``selection.fallback_min_water`` compete (a
    beach scene has none).
    Chains never cross a scene cut. Dynamic programming over tracklets sorted by end
    frame maximises the number of detected frames in the chain.
    """
    sel = cfg["selection"]
    min_water = float(sel["min_water_fraction"])
    every = build_tracklets(per_frame, shots or [0])
    tracklets = [t for t in every if t.water >= min_water]
    if not tracklets:
        tracklets = [t for t in every if t.water >= float(sel["fallback_min_water"])]
    tracklets.sort(key=lambda t: (t.end, t.start, t.track_id))
    # best[i] = (value, predecessor index or -1, hand-off frame into i)
    best: list[tuple[int, int, int]] = []
    for i, b in enumerate(tracklets):
        cand = (len(b.boxes), -1, b.start)
        for j in range(i):
            a = tracklets[j]
            h = link_frame(a, b, cfg, fps)
            if h is None:
                continue
            value = (
                best[j][0] - sum(1 for f in a.boxes if f >= h) + sum(1 for f in b.boxes if f >= h)
            )
            if value > cand[0]:
                cand = (value, j, h)
        best.append(cand)
    if not best:
        return None
    end_i = max(range(len(best)), key=lambda i: (best[i][0], -tracklets[i].track_id))
    if best[end_i][0] < round(float(sel["min_track_s"]) * fps):
        return None

    chain: list[tuple[int, int]] = []  # (tracklet index, hand-off frame)
    i = end_i
    while i >= 0:
        chain.append((i, best[i][2]))
        i = best[i][1]
    chain.reverse()
    segments: list[tuple[int, int, int]] = []
    boxes: dict[int, Box] = {}
    for k, (ti, h_in) in enumerate(chain):
        t = tracklets[ti]
        h_out = chain[k + 1][1] if k + 1 < len(chain) else t.end + 1
        lo = t.start if k == 0 else h_in
        mine = {f: bx for f, bx in t.boxes.items() if lo <= f < h_out}
        if mine:
            boxes.update(mine)
            segments.append((t.track_id, min(mine), max(mine)))
    return Selection(tracklets[end_i].shot, segments, boxes)


@dataclass
class MainTrack:
    """The selected surfer track with raw and smoothed per-frame geometry.

    Arrays cover every frame from ``start`` to ``end`` inclusive. ``raw`` holds
    ``(x1, y1, x2, y2)`` with NaN where the detector missed the surfer.
    ``segments`` lists the tracker ids stitched together, as ``(id, first, last)``.
    """

    shot: int
    segments: list[tuple[int, int, int]]
    start: int
    end: int
    raw: FloatArray
    scores: FloatArray
    center: FloatArray  # (N, 2) smoothed cx, cy
    size: FloatArray  # (N, 2) smoothed w, h
    crop: FloatArray  # (N, 3) crop window cx, cy, side
    water: float = math.nan  # median water fraction around the boxes (low: sea not blue)

    @property
    def track_ids(self) -> list[int]:
        """Tracker ids stitched into this track, in order."""
        return [s[0] for s in self.segments]

    def id_at(self, frame: int) -> int | None:
        """Tracker id used for the surfer at ``frame`` (None in a gap)."""
        for tid, lo, hi in self.segments:
            if lo <= frame <= hi:
                return tid
        return None

    @property
    def frames(self) -> npt.NDArray[np.int64]:
        """Frame indices covered by the track."""
        return np.arange(self.start, self.end + 1, dtype=np.int64)

    @property
    def detected(self) -> npt.NDArray[np.bool_]:
        """Mask of frames where the surfer was actually detected."""
        return ~np.isnan(self.raw[:, 0])

    @property
    def coverage(self) -> float:
        """Fraction of the span with a real detection."""
        return float(self.detected.mean()) if len(self.raw) else 0.0


def build_main_track(
    selection: Selection, frame_size: tuple[int, int], cfg: dict[str, Any], fps: float = 30.0
) -> MainTrack:
    """Interpolate gaps, smooth, and compute the crop window of the selected surfer."""
    frames = sorted(selection.boxes)
    start, end = frames[0], frames[-1]
    n = end - start + 1
    raw = np.full((n, 4), np.nan)
    scores = np.zeros(n)
    for i in frames:
        b = selection.boxes[i]
        raw[i - start] = (b.x1, b.y1, b.x2, b.y2)
        scores[i - start] = b.score

    ok = ~np.isnan(raw[:, 0])
    t = np.arange(n, dtype=np.float64)
    filled = np.column_stack([np.interp(t, t[ok], raw[ok, k]) for k in range(4)])
    cx, cy = (filled[:, 0] + filled[:, 2]) / 2, (filled[:, 1] + filled[:, 3]) / 2
    bw, bh = filled[:, 2] - filled[:, 0], filled[:, 3] - filled[:, 1]

    sm = cfg["smoothing"]
    cs, ss = float(sm["center_sigma_s"]) * fps, float(sm["size_sigma_s"]) * fps
    center = np.column_stack([gaussian_smooth(cx, cs), gaussian_smooth(cy, cs)])
    size = np.column_stack([gaussian_smooth(bw, ss), gaussian_smooth(bh, ss)])

    crop_cfg = cfg["crop"]
    width, height = frame_size
    side = np.maximum(float(crop_cfg["scale"]) * size.max(axis=1), float(crop_cfg["min_side_px"]))
    side = np.minimum(side, float(min(width, height)))
    # Keep the window inside the frame (shift rather than pad with smeared edges).
    ccx = np.clip(center[:, 0], side / 2, width - side / 2)
    ccy = np.clip(center[:, 1], side / 2, height - side / 2)
    crop = np.column_stack([ccx, ccy, side])
    water = float(np.median([selection.boxes[i].water for i in frames]))
    return MainTrack(
        selection.shot, selection.segments, start, end, raw, scores, center, size, crop, water
    )


# --------------------------------------------------------------------------- output


def crop_frame(frame: Frame, cx: float, cy: float, side: float, out_size: int) -> Frame:
    """Cut a square window of side ``side`` centred on ``(cx, cy)`` and resize it."""
    s = out_size / side
    m = np.array([[s, 0.0, -s * (cx - side / 2)], [0.0, s, -s * (cy - side / 2)]])
    out = cv2.warpAffine(
        frame, m, (out_size, out_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return np.asarray(out, dtype=np.uint8)


def draw_overlay(
    frame: Frame,
    idx: int,
    boxes: list[Box],
    main: MainTrack | None,
    trail: int | None = None,
    label: str = "",
) -> Frame:
    """Draw all tracks (grey), the main surfer (green), crop window (yellow), path (cyan).

    ``trail`` limits the drawn path to the last N frames (None = whole path so far).
    """
    img = frame.copy()
    thick = max(1, round(min(img.shape[:2]) / 360))
    for b in boxes:
        if main is not None and b.track_id == main.id_at(idx):
            continue
        p1, p2 = (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2))
        cv2.rectangle(img, p1, p2, (160, 160, 160), thick)
        cv2.putText(
            img, str(b.track_id), p1, cv2.FONT_HERSHEY_SIMPLEX, 0.3 * thick, (160, 160, 160)
        )
    if main is not None and main.start <= idx <= main.end:
        k = idx - main.start
        first = 0 if trail is None else max(0, k + 1 - trail)
        pts = main.center[first : k + 1].round().astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], False, (255, 255, 0), thick)
        cx, cy, side = main.crop[k]
        half = side / 2
        cv2.rectangle(
            img,
            (int(cx - half), int(cy - half)),
            (int(cx + half), int(cy + half)),
            (0, 220, 255),
            thick,
        )
        if main.detected[k]:
            x1, y1, x2, y2 = main.raw[k]
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), thick)
            cv2.putText(
                img, "surfer", (int(x1), int(y1) - 4 * thick), cv2.FONT_HERSHEY_SIMPLEX,
                0.35 * thick, (0, 255, 0), thick,
            )  # fmt: skip
    cv2.putText(
        img, f"#{idx} {label}".rstrip(), (4, 12 * thick), cv2.FONT_HERSHEY_SIMPLEX,
        0.4 * thick, (0, 0, 255), thick,
    )  # fmt: skip
    return img


def montage(images: list[Frame], cols: int = 3, width: int = 960) -> Frame:
    """Tile images (resized to a common width) into a grid."""
    if not images:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    tile_w = width // cols
    tiles = [
        cv2.resize(im, (tile_w, max(1, round(im.shape[0] * tile_w / im.shape[1])))) for im in images
    ]
    tile_h = max(t.shape[0] for t in tiles)
    rows = math.ceil(len(tiles) / cols)
    canvas = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        canvas[r * tile_h : r * tile_h + t.shape[0], c * tile_w : (c + 1) * tile_w] = t
    return canvas


def write_track_csv(path: Path, main: MainTrack) -> None:
    """Write per-frame raw and smoothed boxes plus the crop window."""
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["frame", "detected", "score", "x1", "y1", "x2", "y2", "cx", "cy", "w", "h",
             "crop_cx", "crop_cy", "crop_side"]
        )  # fmt: skip
        for k, idx in enumerate(main.frames):
            raw = ["" if np.isnan(v) else f"{v:.2f}" for v in main.raw[k]]
            smooth = [f"{v:.2f}" for v in (*main.center[k], *main.size[k], *main.crop[k])]
            w.writerow([int(idx), int(main.detected[k]), f"{main.scores[k]:.3f}", *raw, *smooth])


@dataclass
class TrackingResult:
    """Summary of M1 outputs for the report."""

    backend: str
    n_frames: int
    n_tracks: int
    main: MainTrack | None
    shots: list[int] = field(default_factory=lambda: [0])
    crop_video: Path | None = None
    overlay_video: Path | None = None
    track_csv: Path | None = None
    overview: Path | None = None
    crop_overview: Path | None = None
    debug_frames: list[Path] = field(default_factory=list)


def debug_indices(info_frames: int, main: MainTrack | None, n: int) -> list[int]:
    """Evenly spaced frame indices to render (within the main track if there is one)."""
    lo, hi = (main.start, main.end) if main is not None else (0, max(info_frames - 1, 0))
    if n <= 0:
        return []
    return sorted({round(v) for v in np.linspace(lo, hi, n)})


def detect_tracks(
    info: VideoInfo, cfg: dict[str, Any], backend: TrackerBackend
) -> tuple[list[list[Box]], list[float], list[npt.NDArray[np.float32]]]:
    """Pass 1: run the backend on every frame, attach each box's water fraction, and
    measure the histogram distance of each frame to the previous one (scene cuts).
    The small histograms are returned too, to tell a cut from a brief occlusion."""
    sel = cfg["selection"]
    per_frame: list[list[Box]] = []
    cut_dist: list[float] = []
    hists: list[npt.NDArray[np.float32]] = []
    prev_hist: npt.NDArray[np.float32] | None = None
    for frame, boxes in zip(
        iter_frames(info.path), backend.track(iter_frames(info.path)), strict=True
    ):
        hist = frame_hist(frame, cfg["shots"])
        cut_dist.append(
            0.0
            if prev_hist is None
            else float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
        )
        prev_hist = hist
        hists.append(hist)
        per_frame.append(
            [
                Box(b.track_id, b.x1, b.y1, b.x2, b.y2, b.score,
                    water_fraction(frame, (b.x1, b.y1, b.x2, b.y2), sel))
                for b in boxes
            ]
        )  # fmt: skip
    return per_frame, cut_dist, hists


def find_shots(
    cut_dist: list[float], hists: list[npt.NDArray[np.float32]], cfg: dict[str, Any], fps: float
) -> list[int]:
    """Shot starts with the tracking config (cut threshold, occlusion revert window)."""
    sh = cfg["shots"]
    revert = round(float(sh.get("revert_s", 0.0)) * fps)
    dist = sh.get("revert_dist")
    return shot_starts(
        cut_dist, float(sh["cut_threshold"]), hists, revert, None if dist is None else float(dist)
    )


ALL_TRACKS_HEADER = ["frame", "track_id", "x1", "y1", "x2", "y2", "score", "water"]


def write_all_tracks(path: Path, per_frame: list[list[Box]]) -> None:
    """Save every tracked box (all people) so selection can be re-run without the detector."""
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(ALL_TRACKS_HEADER)
        for i, boxes in enumerate(per_frame):
            for b in boxes:
                w.writerow(
                    [i, b.track_id, *(f"{v:.2f}" for v in (b.x1, b.y1, b.x2, b.y2)),
                     f"{b.score:.3f}", f"{b.water:.3f}"]
                )  # fmt: skip


def read_all_tracks(path: Path, n_frames: int) -> list[list[Box]]:
    """Load a file written by :func:`write_all_tracks`."""
    per_frame: list[list[Box]] = [[] for _ in range(n_frames)]
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            i = int(row["frame"])
            if i < n_frames:
                per_frame[i].append(
                    Box(int(row["track_id"]), float(row["x1"]), float(row["y1"]),
                        float(row["x2"]), float(row["y2"]), float(row["score"]),
                        float(row["water"]))
                )  # fmt: skip
    return per_frame


def run_tracking(
    info: VideoInfo, out_dir: Path, cfg: dict[str, Any], backend: TrackerBackend
) -> TrackingResult:
    """Run M1 on ``info.path``: detect + track, then select, smooth and crop.

    If the surfer is found in less than ``yolo.fallback_below`` of the frames, the clip is
    detected again with ``yolo.fallback_weights`` (a larger model) and the selection with
    more detected frames wins. YOLO 11s finds aerial surfers 11n misses (val clips:
    16 -> 80 and 35 -> 103 frames) but splits or loses others (Video_4, backlight, a
    barrel), so it is only a second try.
    """
    fps = info.fps or 25.0
    per_frame, cut_dist, hists = detect_tracks(info, cfg, backend)
    shots = find_shots(cut_dist, hists, cfg, fps)
    y = cfg.get("yolo", {})
    alt_path = y.get("fallback_weights")
    if backend.name == "yolo" and alt_path and resolve_repo_path(str(alt_path)).is_file():
        chosen = select_main_track(per_frame, cfg, shots, fps)
        found = 0 if chosen is None else len(chosen.boxes)
        if found < float(y["fallback_below"]) * len(per_frame):
            alt_cfg = {**cfg, "yolo": {**y, "weights": y["fallback_weights"]}}
            alt_frames, alt_cut, alt_hists = detect_tracks(
                info, alt_cfg, make_backend(alt_cfg, "yolo")
            )
            alt_shots = find_shots(alt_cut, alt_hists, cfg, fps)
            alt = select_main_track(alt_frames, cfg, alt_shots, fps)
            if alt is not None and len(alt.boxes) > found:
                per_frame, shots = alt_frames, alt_shots
    out_dir.mkdir(parents=True, exist_ok=True)
    write_all_tracks(out_dir / "tracks_all.csv", per_frame)
    return finish_tracking(info, out_dir, cfg, per_frame, backend.name, shots)


def finish_tracking(
    info: VideoInfo,
    out_dir: Path,
    cfg: dict[str, Any],
    per_frame: list[list[Box]],
    backend_name: str,
    shots: list[int] | None = None,
) -> TrackingResult:
    """Select the surfer, smooth, and write ``crop.mp4``, ``track.csv`` and ``debug/``."""
    n_tracks = len({b.track_id for boxes in per_frame for b in boxes})
    width, height = info.width, info.height

    shots = shots or [0]
    chosen = select_main_track(per_frame, cfg, shots, info.fps or 25.0)
    main = (
        build_main_track(chosen, (width, height), cfg, float(info.fps or 30.0))
        if chosen is not None
        else None
    )
    result = TrackingResult(backend_name, len(per_frame), n_tracks, main, shots=shots)

    debug_dir = out_dir / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    wanted = set(debug_indices(len(per_frame), main, int(cfg["debug"]["n_frames"])))
    out_size = int(cfg["crop"]["out_size_px"])
    writer = None
    if main is not None:
        result.crop_video = out_dir / "crop.mp4"
        writer = open_writer(result.crop_video, info.fps, (out_size, out_size))
        result.track_csv = out_dir / "track.csv"
        write_track_csv(result.track_csv, main)

    overlay_writer = None
    if bool(cfg["debug"]["overlay_video"]):
        result.overlay_video = out_dir / "overlay.mp4"
        overlay_writer = open_writer(result.overlay_video, info.fps, (width, height))
    trail = int(cfg["debug"]["trail_frames"])

    overlays: list[Frame] = []
    crops: list[Frame] = []
    try:
        for idx, frame in enumerate(iter_frames(info.path)):
            boxes = per_frame[idx] if idx < len(per_frame) else []
            if overlay_writer is not None:
                shot = int(np.searchsorted(shots, idx, side="right"))
                analysed = main is not None and shot - 1 == main.shot
                label = f"shot {shot}/{len(shots)}" + ("" if analysed else " (not analysed)")
                overlay_writer.write(draw_overlay(frame, idx, boxes, main, trail, label))
            crop = None
            if main is not None and writer is not None and main.start <= idx <= main.end:
                cx, cy, side = main.crop[idx - main.start]
                crop = crop_frame(frame, cx, cy, side, out_size)
                writer.write(crop)
            if idx in wanted:
                ov = draw_overlay(frame, idx, boxes, main)
                path = debug_dir / f"track_{idx:05d}.png"
                cv2.imwrite(str(path), ov)
                result.debug_frames.append(path)
                overlays.append(ov)
                if crop is not None:
                    crops.append(crop)
    finally:
        if writer is not None:
            writer.release()
        if overlay_writer is not None:
            overlay_writer.release()

    result.overview = debug_dir / "track_overview.png"
    cv2.imwrite(str(result.overview), montage(overlays))
    if crops:
        result.crop_overview = debug_dir / "crop_overview.png"
        cv2.imwrite(
            str(result.crop_overview), montage(crops, cols=len(crops), width=180 * len(crops))
        )
    return result
