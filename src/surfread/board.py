"""R2: surfboard segmentation with SAM 2 and the board signals the coach uses.

The board is segmented in a square crop that follows the surfer (the M1 crop window
x ``crop.scale``), streaming the frames through SAM 2's video predictor:

- **prompt**: a positive point just past the ankles along hip → feet (where the board
  is under a standing surfer) and negative points on the ankles, knees, hip and head; before
  the first pose, a point near the bottom of the surfer box;
- **re-prompt** when the mask is lost (area out of range, or a jump in centre or area
  from the last good mask) for ``quality.lost_frames`` processed frames;
- **chunks**: the memory restarts every ``quality.chunk_frames`` frames, seeded with the
  last good mask, so RAM stays bounded on long rides;
- frames before the first prompt are segmented in a second, reversed pass.

From every mask: centre, main axis (PCA), length, width and its two ends, mapped back
to frame pixels; skipped frames (``stride``) are interpolated over short gaps. Derived
per-frame signals (:func:`board_signals`): angle between the board and the travel
direction, board above the lip (airborne), angle to the lip, board-foam contact.
Thresholds in ``config/board.yaml``.
"""

from __future__ import annotations

import csv
import importlib
import itertools
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
import numpy.typing as npt

from surfread.config import resolve_repo_path
from surfread.pose import KP, PoseResult
from surfread.track import MainTrack, montage
from surfread.video import Frame, VideoInfo, iter_frames
from surfread.wave import WaveResult, whitewater_mask

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
Mat = npt.NDArray[np.float64]  # 2x3 affine, frame → crop

Point = tuple[float, float]


@dataclass(frozen=True)
class Prompt:
    """Points in crop pixels: ``pos`` on the board, ``neg`` on the body."""

    pos: list[Point]
    neg: list[Point] = field(default_factory=list)


class BoardSegmenter(Protocol):
    """A streaming video segmenter of one object."""

    name: str

    def reset(self) -> None:
        """Forget every frame seen so far."""

    def step(
        self, rgb: Frame, prompt: Prompt | None = None, mask: BoolArray | None = None
    ) -> BoolArray:
        """Segment the next frame (optionally prompted with points or a mask)."""


class Sam2Segmenter:
    """SAM 2.1 video predictor (Hugging Face ``transformers``) in streaming mode."""

    name = "sam2"

    def __init__(self, cfg: dict[str, Any]) -> None:
        import os

        m = cfg["model"]
        cache = resolve_repo_path(str(m["cache_dir"]))
        # Keep every Hugging Face file (hub and xet caches) inside models/.
        os.environ.setdefault("HF_HOME", str(cache))
        os.environ.setdefault("HF_XET_CACHE", str(cache / "xet"))
        try:
            transformers = importlib.import_module("transformers")
        except ImportError as exc:
            raise RuntimeError("the board model needs the extra: uv sync --extra video") from exc
        import torch

        self._torch = torch
        dev = str(m.get("device", "auto"))
        if dev == "auto":
            dev = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = dev
        self.dtype = (
            torch.float16 if dev == "mps" and bool(m.get("half_on_mps", True)) else torch.float32
        )
        kw = {"revision": str(m.get("revision", "main")), "cache_dir": str(cache)}
        self.model: Any = transformers.Sam2VideoModel.from_pretrained(str(m["name"]), **kw)
        self.model = self.model.to(dev, self.dtype).eval()
        self.proc: Any = transformers.Sam2VideoProcessor.from_pretrained(str(m["name"]), **kw)
        self.reset()

    def reset(self) -> None:
        self.session = self.proc.init_video_session(inference_device=self.device, dtype=self.dtype)
        self.idx = 0

    def step(
        self, rgb: Frame, prompt: Prompt | None = None, mask: BoolArray | None = None
    ) -> BoolArray:
        torch = self._torch
        inp = self.proc(images=rgb, device=self.device, return_tensors="pt")
        size = inp.original_sizes[0]
        if prompt is not None and prompt.pos:
            pts = [*prompt.pos, *prompt.neg]
            labels = [1] * len(prompt.pos) + [0] * len(prompt.neg)
            self.proc.add_inputs_to_inference_session(
                inference_session=self.session, frame_idx=self.idx, obj_ids=1,
                input_points=[[[list(p) for p in pts]]], input_labels=[[labels]],
                original_size=size,
            )  # fmt: skip
        elif mask is not None:
            self.proc.add_inputs_to_inference_session(
                inference_session=self.session, frame_idx=self.idx, obj_ids=1,
                input_masks=mask.astype(np.float32), original_size=size,
            )  # fmt: skip
        with torch.inference_mode():
            out = self.model(
                inference_session=self.session, frame=inp.pixel_values[0].to(self.dtype)
            )
        self.idx += 1
        m = self.proc.post_process_masks(
            [out.pred_masks.float()], original_sizes=inp.original_sizes, binarize=True
        )[0]
        return np.asarray(m[0, 0].cpu().numpy(), dtype=bool)


def make_board_segmenter(cfg: dict[str, Any], choice: str | None = None) -> BoardSegmenter | None:
    """SAM 2 when board segmentation is on (``choice`` on/off overrides the config).

    The default (config on, no explicit choice) degrades to None when the ``video`` extra
    is missing; an explicit ``on`` raises instead."""
    on = bool(cfg.get("enabled", True)) if choice is None else choice == "on"
    if not on:
        return None
    try:
        return Sam2Segmenter(cfg)
    except (RuntimeError, OSError):
        if choice == "on":
            raise
        return None


# --------------------------------------------------------------------------- geometry


def crop_matrix(cx: float, cy: float, side: float, size: int) -> Mat:
    """Affine frame → crop for a square of ``side`` pixels centred at (cx, cy)."""
    s = size / max(side, 1e-6)
    return np.array([[s, 0.0, -s * (cx - side / 2)], [0.0, s, -s * (cy - side / 2)]])


def to_crop(mat: Mat, p: FloatArray) -> FloatArray:
    """Frame pixels → crop pixels (points as (..., 2))."""
    return np.asarray(p * np.diag(mat[:, :2]) + mat[:, 2], dtype=np.float64)


def to_frame(mat: Mat, p: FloatArray) -> FloatArray:
    """Crop pixels → frame pixels."""
    return np.asarray((p - mat[:, 2]) / np.diag(mat[:, :2]), dtype=np.float64)


@dataclass(frozen=True)
class MaskGeometry:
    """Main-axis description of one mask (pixels of the image it was measured in)."""

    center: FloatArray  # (2,)
    axis: FloatArray  # (2,) unit vector, sign arbitrary
    length: float
    width: float
    area: float
    ends: FloatArray  # (2, 2) the two ends along the axis


def mask_geometry(mask: BoolArray) -> MaskGeometry | None:
    """PCA of the mask pixels: axis, extent (1st-99th percentile) and ends."""
    ys, xs = np.nonzero(mask)
    if xs.size < 5:
        return None
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    c = pts.mean(axis=0)
    cov = np.cov((pts - c).T)
    w, v = np.linalg.eigh(cov)
    axis = v[:, int(np.argmax(w))]
    normal = np.array([-axis[1], axis[0]])
    along = (pts - c) @ axis
    across = (pts - c) @ normal
    lo, hi = np.percentile(along, [1, 99])
    wlo, whi = np.percentile(across, [1, 99])
    ends = np.stack([c + lo * axis, c + hi * axis])
    return MaskGeometry(c, axis, float(hi - lo), float(whi - wlo), float(xs.size), ends)


def _centroid(mask: BoolArray) -> FloatArray:
    ys, xs = np.nonzero(mask)
    return np.array([xs.mean(), ys.mean()]) if xs.size else np.array([np.nan, np.nan])


def iou(a: BoolArray, b: BoolArray) -> float:
    """Intersection over union of two masks (0 if both empty)."""
    union = int(np.count_nonzero(a | b))
    return float(np.count_nonzero(a & b)) / union if union else 0.0


def warp_mask(mask: BoolArray, src: Mat, dst: Mat) -> BoolArray:
    """Move a mask from crop ``src`` to crop ``dst`` (both frame → crop affines)."""
    s = dst[0, 0] / src[0, 0]
    t = dst[:, 2] - s * src[:, 2]
    m = np.array([[s, 0.0, t[0]], [0.0, s, t[1]]])
    h, w = mask.shape
    out = cv2.warpAffine(mask.astype(np.uint8), m, (w, h), flags=cv2.INTER_NEAREST)
    return np.asarray(out > 0)


def prompt_from_pose(kps: FloatArray, mat: Mat, cfg: dict[str, Any]) -> Prompt | None:
    """Positive point past the ankles along hip → feet; negatives on ankles, knees, hip, head.

    ``kps`` are the cleaned keypoints of one frame (NaN where missing)."""
    ankles = [kps[KP[n]] for n in ("l_ankle", "r_ankle") if np.isfinite(kps[KP[n]]).all()]
    hip = kps[KP["hip"]]
    if not ankles or not np.isfinite(hip).all():
        return None
    feet = np.mean(ankles, axis=0)
    leg = feet - hip
    norm = float(np.linalg.norm(leg))
    if norm < 1e-6:
        return None
    pos = feet + leg / norm * float(cfg["prompt"]["below_feet"]) * norm
    knees = [kps[KP[n]] for n in ("l_knee", "r_knee") if np.isfinite(kps[KP[n]]).all()]
    neg = [*ankles, *knees, hip]
    head = kps[KP["head"]]
    if np.isfinite(head).all():
        neg.append(head)
    c = to_crop(mat, np.array([pos, *neg]))
    return Prompt([(float(c[0, 0]), float(c[0, 1]))], [(float(x), float(y)) for x, y in c[1:]])


def leg_mask(kps: FloatArray, mat: Mat, size: int, cfg: dict[str, Any]) -> BoolArray | None:
    """The shins (knee → ankle) drawn as thick lines in crop pixels; None without them."""
    out = np.zeros((size, size), np.uint8)
    drawn = False
    for side in ("l_", "r_"):
        knee, ankle = kps[KP[f"{side}knee"]], kps[KP[f"{side}ankle"]]
        if not (np.isfinite(knee).all() and np.isfinite(ankle).all()):
            continue
        a, b = to_crop(mat, knee), to_crop(mat, ankle)
        thick = max(2, round(float(cfg["quality"]["leg_width"]) * float(np.linalg.norm(b - a))))
        cv2.line(out, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 1, thick)
        drawn = True
    return np.asarray(out > 0) if drawn else None


def prompt_from_box(box: FloatArray, mat: Mat, cfg: dict[str, Any]) -> Prompt:
    """A positive point near the bottom centre of the surfer box (no pose yet)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    y = y1 + float(cfg["prompt"]["box_fallback_y"]) * (y2 - y1)
    c = to_crop(mat, np.array([(x1 + x2) / 2, y]))
    return Prompt([(float(c[0]), float(c[1]))])


# --------------------------------------------------------------------------- tracking


@dataclass
class BoardResult:
    """Per ride frame (index k = frame - ``frames[0]``), frame pixels; NaN where unknown."""

    frames: npt.NDArray[np.int64]
    measured: BoolArray  # a good SAM mask on this frame
    ok: BoolArray  # measured or interpolated
    center: FloatArray  # (N, 2)
    axis: FloatArray  # (N, 2) unit, sign arbitrary
    length: FloatArray
    width: FloatArray
    ends: FloatArray  # (N, 2, 2)
    foam_contact: FloatArray  # whitewater share in a ring around the board
    reprompts: int = 0
    backend: str = ""
    csv_path: Path | None = None
    overview: Path | None = None

    @property
    def coverage(self) -> float:
        return float(self.ok.mean()) if self.ok.size else 0.0


def _box(main: MainTrack, k: int) -> FloatArray:
    (cx, cy), (w, h) = main.center[k], main.size[k]
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class _Tracker:
    """Streaming state: prompts, quality checks, re-prompts and chunks."""

    def __init__(self, seg: BoardSegmenter, cfg: dict[str, Any]) -> None:
        self.seg, self.q = seg, cfg["quality"]
        self.started = False
        self.lost = 0
        self.in_chunk = 0
        self.reprompts = 0
        self.last: tuple[BoolArray, Mat] | None = None

    def good(
        self, mask: BoolArray, mat: Mat, box_area: float, legs: BoolArray | None = None
    ) -> bool:
        a = float(np.count_nonzero(mask))
        on_legs = float(np.count_nonzero(mask & legs)) / a if legs is not None and a > 0 else 0.0
        if on_legs > float(self.q["max_leg_overlap"]):
            return False  # drifted onto the shins (dark wetsuit in whitewater)
        if not float(self.q["min_area"]) <= a / max(box_area, 1.0) <= float(self.q["max_area"]):
            return False
        if self.last is None:
            return True
        prev = warp_mask(self.last[0], self.last[1], mat)
        pa = float(np.count_nonzero(prev))
        if pa == 0:
            return True
        change = float(self.q["max_area_change"])
        if not 1 / change <= a / pa <= change:
            return False
        jump = float(np.linalg.norm(_centroid(mask) - _centroid(prev)))
        return bool(jump <= float(self.q["max_jump"]) * np.sqrt(max(box_area, 1.0)))

    def step(
        self,
        rgb: Frame,
        mat: Mat,
        prompt: Prompt | None,
        box_area: float,
        legs: BoolArray | None = None,
    ) -> BoolArray | None:
        if not self.started:
            if prompt is None:
                return None
            self.seg.reset()
            mask = self.seg.step(rgb, prompt=prompt)
            self.started, self.in_chunk = True, 1
        elif self.in_chunk >= int(self.q["chunk_frames"]) and self.last is not None:
            self.seg.reset()
            mask = self.seg.step(rgb, mask=warp_mask(self.last[0], self.last[1], mat))
            self.in_chunk = 1
        elif (
            self.lost >= int(self.q["lost_frames"])
            and prompt is not None
            and self.reprompts < int(self.q["max_reprompts"])
        ):
            mask = self.seg.step(rgb, prompt=prompt)
            self.reprompts += 1
            self.lost = 0
            self.last = None  # trust the new prompt
            self.in_chunk += 1
        else:
            mask = self.seg.step(rgb)
            self.in_chunk += 1
        if self.good(mask, mat, box_area, legs):
            self.last, self.lost = (mask, mat), 0
            return mask
        self.lost += 1
        return None


def _interp_gaps(x: FloatArray, ok: BoolArray, max_gap: int) -> tuple[FloatArray, BoolArray]:
    """Linear interpolation of ``x`` (rows = frames) over gaps of at most ``max_gap``."""
    out, filled = x.copy(), ok.copy()
    idx = np.flatnonzero(ok)
    for a, b in itertools.pairwise(idx):
        if 1 < b - a <= max_gap + 1:
            t = (np.arange(a + 1, b) - a) / (b - a)
            t = t.reshape(-1, *([1] * (x.ndim - 1)))
            out[a + 1 : b] = x[a] + t * (x[b] - x[a])
            filled[a + 1 : b] = True
    return out, filled


def run_board(
    info: VideoInfo,
    out_dir: Path,
    cfg: dict[str, Any],
    wave_cfg: dict[str, Any],
    main: MainTrack,
    pose: PoseResult | None,
    seg: BoardSegmenter,
    progress: Callable[[int, int], None] | None = None,
) -> BoardResult:
    """Segment the board over the ride; write ``board.csv`` and ``debug/board_overview.png``."""
    n = main.end - main.start + 1
    size = int(cfg["crop"]["size_px"])
    stride = max(1, int(cfg["stride"]))
    ring = int(cfg["foam"]["ring_px"])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring + 1, 2 * ring + 1))
    geo: list[MaskGeometry | None] = [None] * n
    mats: list[Mat | None] = [None] * n
    foam = np.full(n, np.nan)
    ks = list(range(0, n, stride))
    for k in ks:
        cx, cy, side = main.crop[k]
        mats[k] = crop_matrix(float(cx), float(cy), float(side) * float(cfg["crop"]["scale"]), size)
    prompts: dict[int, Prompt] = {}
    if pose is not None:
        for k in ks:
            p = prompt_from_pose(pose.keypoints[k], _mat(mats, k), cfg) if pose.valid[k] else None
            if p is not None:
                prompts[k] = p
    first = min(prompts) if prompts else 0
    if not prompts and bool(cfg["prompt"]["box_fallback"]):
        prompts[0] = prompt_from_box(_box(main, 0), _mat(mats, 0), cfg)
    targets = {
        ks[i]
        for i in np.linspace(0, len(ks) - 1, max(1, int(cfg["debug"]["tiles"]))).round().astype(int)
    }
    shots: dict[int, tuple[Frame, BoolArray]] = {}
    before: list[
        tuple[int, Frame, float, BoolArray | None]
    ] = []  # frames before the first prompt (reverse pass)
    max_before = int(cfg["quality"]["chunk_frames"])
    tracker = _Tracker(seg, cfg)

    def keep(k: int, rgb: Frame, mask: BoolArray) -> None:
        g = mask_geometry(mask)
        if g is None:
            return
        geo[k] = g
        band = (cv2.dilate(mask.astype(np.uint8), kernel) > 0) & ~mask
        if band.any():
            hsv = np.asarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), dtype=np.uint8)
            foam[k] = float(whitewater_mask(hsv, wave_cfg)[band].mean())
        if k in targets:
            shots[k] = (rgb, mask)

    for k, frame in enumerate(_ride_frames(info, main)):
        if k % stride:
            continue
        mat = _mat(mats, k)
        rgb = np.asarray(cv2.cvtColor(
            cv2.warpAffine(frame, mat, (size, size), flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REPLICATE),
            cv2.COLOR_BGR2RGB,
        ), dtype=np.uint8)  # fmt: skip
        box = _box(main, k)
        box_area = float((box[2] - box[0]) * (box[3] - box[1])) * float(mat[0, 0]) ** 2
        legs = leg_mask(pose.keypoints[k], mat, size, cfg) if pose is not None else None
        if k <= first and prompts:
            before.append((k, rgb, box_area, legs))
            del before[: max(0, len(before) - max_before)]
            if k < first:
                continue
        mask = tracker.step(rgb, mat, prompts.get(k), box_area, legs)
        if mask is not None:
            keep(k, rgb, mask)
        if progress is not None:
            progress(k, n)

    # Frames before the first prompt: a reversed pass seeded at the prompt frame.
    if len(before) > 1:
        back = _Tracker(seg, cfg)
        for j, (k, rgb, box_area, legs) in enumerate(reversed(before)):
            seed = prompts[first] if j == 0 else None
            mask = back.step(rgb, _mat(mats, k), seed, box_area, legs)
            if mask is not None and j > 0:
                keep(k, rgb, mask)

    res = _assemble(main, geo, mats, foam, int(cfg["max_interp_gap"]))
    res.reprompts, res.backend = tracker.reprompts, seg.name
    res.csv_path = out_dir / "board.csv"
    _write_csv(res.csv_path, res, info.fps)
    debug = out_dir / "debug"
    debug.mkdir(parents=True, exist_ok=True)
    res.overview = debug / "board_overview.png"
    cv2.imwrite(str(res.overview), _overview(shots, mats, geo))
    return res


def _mat(mats: list[Mat | None], k: int) -> Mat:
    m = mats[k]
    assert m is not None
    return m


def _ride_frames(info: VideoInfo, main: MainTrack) -> Iterable[Frame]:
    for idx, frame in enumerate(iter_frames(info.path)):
        if idx < main.start:
            continue
        if idx > main.end:
            return
        yield frame


def _assemble(
    main: MainTrack,
    geo: list[MaskGeometry | None],
    mats: list[Mat | None],
    foam: FloatArray,
    max_gap: int,
) -> BoardResult:
    n = len(geo)
    center = np.full((n, 2), np.nan)
    axis = np.full((n, 2), np.nan)
    length = np.full(n, np.nan)
    width = np.full(n, np.nan)
    ends = np.full((n, 2, 2), np.nan)
    measured = np.zeros(n, dtype=bool)
    ref: FloatArray | None = None
    for k, (g, mat) in enumerate(zip(geo, mats, strict=True)):
        if g is None or mat is None:
            continue
        s = float(mat[0, 0])
        a = g.axis
        # Keep a consistent axis sign along the ride so interpolation does not flip it.
        if ref is not None and float(a @ ref) < 0:
            a = -a
        ref = a
        e = to_frame(mat, g.ends)
        if float((e[1] - e[0]) @ a) < 0:
            e = e[::-1]
        center[k], axis[k] = to_frame(mat, g.center), a
        length[k], width[k], ends[k] = g.length / s, g.width / s, e
        measured[k] = True
    center, ok = _interp_gaps(center, measured, max_gap)
    axis, _ = _interp_gaps(axis, measured, max_gap)
    norm = np.linalg.norm(axis, axis=1, keepdims=True)
    axis = np.where(norm > 1e-9, axis / np.where(norm > 1e-9, norm, 1.0), np.nan)
    length, _ = _interp_gaps(length, measured, max_gap)
    width, _ = _interp_gaps(width, measured, max_gap)
    flat, _ = _interp_gaps(ends.reshape(n, 4), measured, max_gap)
    ends = flat.reshape(n, 2, 2)
    ok &= np.isfinite(center).all(axis=1)
    return BoardResult(main.frames, measured, ok, center, axis, length, width, ends, foam)


def _write_csv(path: Path, res: BoardResult, fps: float) -> None:
    cols = ["frame", "time_s", "measured", "ok", "cx", "cy", "angle_deg", "length", "width",
            "end1_x", "end1_y", "end2_x", "end2_y", "foam_contact"]  # fmt: skip

    def f(v: float) -> str:
        return f"{v:.2f}" if np.isfinite(v) else ""

    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for k, fr in enumerate(res.frames):
            ang = float(np.degrees(np.arctan2(res.axis[k, 1], res.axis[k, 0])))
            w.writerow([
                int(fr), f"{fr / fps:.3f}" if fps > 0 else "", int(res.measured[k]),
                int(res.ok[k]), f(res.center[k, 0]), f(res.center[k, 1]), f(ang),
                f(res.length[k]), f(res.width[k]), *(f(v) for v in res.ends[k].ravel()),
                f(res.foam_contact[k]),
            ])  # fmt: skip


def _overview(
    shots: dict[int, tuple[Frame, BoolArray]],
    mats: list[Mat | None],
    geo: list[MaskGeometry | None],
) -> Frame:
    """Crops with the mask (red), the main axis (yellow) and the frame index."""
    tiles: list[Frame] = []
    for k in sorted(shots):
        rgb, mask = shots[k]
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        img[mask] = (0.5 * img[mask] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
        g = geo[k]
        if g is not None:
            p1, p2 = (tuple(int(v) for v in e) for e in g.ends)
            cv2.line(img, p1, p2, (0, 255, 255), 2)
        cv2.putText(img, str(k), (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(np.asarray(img, dtype=np.uint8))
    return montage(tiles, cols=4, width=1024)


# --------------------------------------------------------------------------- signals


def _angle_between_lines(a: FloatArray, b: FloatArray) -> FloatArray:
    """Angle in [0, 90] degrees between undirected lines with directions ``a``, ``b``."""
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.abs(np.sum(a * b, axis=-1)) / (na * nb)
    return np.asarray(np.degrees(np.arccos(np.clip(c, 0.0, 1.0))), dtype=np.float64)


def board_signals(
    board: BoardResult, wave: WaveResult | None, main: MainTrack, cfg: dict[str, Any], fps: float
) -> dict[str, FloatArray]:
    """Per-frame signals (NaN where unknown):

    - ``cruce_deg``: angle between the board and the travel direction (camera-compensated
      board centre velocity), 0 = going where it points, 90 = sideways;
    - ``en_el_aire``: 1 when the board's lowest end is above the lip by
      ``airborne_margin`` box heights, else 0;
    - ``ataque_labio_deg``: angle between the board and the lip line at the board;
    - ``espuma``: board-foam contact (whitewater share around the board)."""
    n = len(board.frames)
    out = {k: np.full(n, np.nan) for k in ("cruce_deg", "en_el_aire", "ataque_labio_deg")}
    out["espuma"] = board.foam_contact.copy()
    if wave is None:
        return out
    cam = wave.camera
    c = board.center
    ref = np.einsum("nij,nj->ni", cam[:, :2, :2], c) + cam[:, :2, 2]
    half = max(1, round(0.1 * fps))
    vel = np.full((n, 2), np.nan)
    for k in range(n):
        a, b = max(0, k - half), min(n - 1, k + half)
        if b > a and board.ok[a] and board.ok[b]:
            vel[k] = (ref[b] - ref[a]) / (b - a)
    ax_ref = np.einsum("nij,nj->ni", cam[:, :2, :2], board.axis)
    speed = np.linalg.norm(vel, axis=1)
    moving = speed > 0.02 * np.nanmedian(main.size[:, 1])
    out["cruce_deg"] = np.where(moving & board.ok, _angle_between_lines(ax_ref, vel), np.nan)
    margin = float(cfg["airborne_margin"])
    for k in range(n):
        if not board.ok[k]:
            continue
        low = float(np.nanmax(board.ends[k, :, 1]))
        if np.isfinite(wave.lip_y[k]):
            out["en_el_aire"][k] = float(low < wave.lip_y[k] - margin * main.size[k, 1])
        lip = wave.lips[k]
        if lip is not None:
            x = float(board.center[k, 0])
            slope = float((lip(x + 1.0) - lip(x - 1.0)).item() / 2.0)
            out["ataque_labio_deg"][k] = float(
                _angle_between_lines(board.axis[k], np.array([1.0, slope]))
            )
    return out
