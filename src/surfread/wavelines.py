"""Stage 5 of the wave detection: the surfed wave as two lines followed through the clip.

The wave is described by geometric descriptors: the **crest** (top of the wave) and the
**base** (where the face meets the flat water). Waves filmed from the shore or a drone are
horizontal bands, so the crest is found **wave first**, without the surfer, and the surfer
only says which wave (when visible):

- **Crest**: per frame, a row profile of horizontal edges across the whole width (mean
  ``|d gray / dy|``) and, when available, of depth (``wavedepth``: where the scene gets
  nearer going down; the wave face stands up in front of the sea behind it, so a big wave's
  lip shows up even when the foam below has stronger edges); over the whole clip, the row
  path that follows both and moves little from frame to frame (Viterbi / dynamic
  programming, in image rows). Offline: the clip is analysed after recording.
- **Surfer**: when detected, a soft prior: the crest about ``crest_prior`` surfer heights
  above the feet. The surfer climbs and drops on the face (owner's annotation: the crest
  varies about 45 % within a clip), so it is a preference, not a rule. Frames without a
  surfer (lost by the detector, take-off) keep following the same line.
- **Scale**: the surfer's box height, median over ``lineas.scale_window_s``.
- **Base**: with a surfer, a mix of a fixed depth below the feet and the wave height minus
  the crest; in frames where the detector loses the surfer, the clip's typical wave height
  below the crest. When the learned segmenter (``waveseg``) runs, its last wave row below
  the crest is mixed in (``lineas.seg_base_mix``): owner's videos 0.74 -> 0.79 / 0.78 ->
  0.77, aerials 0.61 -> 0.69. As a crest cue it lowered the owner's videos: not used.
- **No surfer in the whole clip** (e.g. backlight): the edges alone do not know which wave;
  the wave is the longest run of rows that an open text-prompted model calls "a wave"
  (``surfread.waveclip``), median-filtered over ``lineas.band_window_s``
  (``bands_to_lines``).
- **Masks**: the wave is the rows between crest and base; its foam is the foam inside them
  (colour thresholds; in clips without a surfer also the foam CLIPSeg sees); never the sky.
  The surfer's foam band filter (``wave.keep_surfer_band``) is not needed any more: the
  rows already pick the wave (foam IoU 0.49 -> 0.51 without it).

Measured and removed: following the crest relative to the feet with an edge profile next
to the surfer (surfer first; row-band IoU 0.64 against 0.70, crest error 0.21 against 0.07
image heights), a foam memory in the surfer's frame and foam above the crest.
Thresholds in ``config/wavecam.yaml`` (``lineas``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

Frame = npt.NDArray[np.uint8]
BoolArray = npt.NDArray[np.bool_]
FloatArray = npt.NDArray[np.float64]
Box = tuple[float, float, float, float]


def row_profile(gray: Frame) -> FloatArray:
    """Mean horizontal-edge strength per row, across the whole width."""
    g = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float64)
    return np.asarray(np.abs(np.diff(g, axis=0, prepend=g[:1])).mean(axis=1), np.float64)


def smooth_scale(heights: FloatArray, fps: float, cfg: dict[str, Any]) -> FloatArray:
    """Running median of the surfer's height over ``lineas.scale_window_s``."""
    win = max(1, round(float(cfg["lineas"]["scale_window_s"]) * fps)) | 1
    pad = np.pad(heights, win // 2, mode="edge")
    return np.array([np.median(pad[i : i + win]) for i in range(len(heights))], np.float64)


def track_crest(
    profiles: Sequence[FloatArray], boxes: Sequence[Box | None], bh: FloatArray | None,
    h: int, cfg: dict[str, Any], depth: Sequence[FloatArray | None] | None = None,
) -> FloatArray:  # fmt: skip
    """Crest row per frame: Viterbi over image rows (edges + depth + surfer prior +
    smoothness). ``depth``: per frame, how much nearer the scene gets going down each row
    (``wavedepth``); None where it was not run (the previous one is used)."""
    c = cfg["lineas"]
    rows = np.arange(2, h - 2, int(c["row_step"]), dtype=np.float64)
    cost = np.empty((len(profiles), rows.size))
    for i, p in enumerate(profiles):
        q = np.nan_to_num(p)
        q = q / (q.max() + 1e-6)
        cost[i] = -float(c["edge_weight"]) * np.interp(rows, np.arange(q.size), q)
        d = _latest(depth, i)
        if d is not None:
            dq = np.nan_to_num(d)
            dq = dq / (dq.max() + 1e-6)
            cost[i] -= float(c["depth_weight"]) * np.interp(rows, np.arange(dq.size), dq)
        b = boxes[i]
        if b is not None and bh is not None:
            u = (b[3] - rows) / bh[i]
            cost[i] += ((u - float(c["crest_prior"])) / float(c["crest_sigma"])) ** 2 / 2
    # moving a tenth of the image height costs ``smooth``
    # A crest in the bottom of the frame means the wave is out of view: foam right in front
    # of the camera has the strongest edges and the nearest depth (owner's annotation: the
    # crest is never below 0.79 of the height).
    low = np.clip(rows / h - float(c["crest_max_frac"]), 0, None)
    cost += float(c["low_crest_cost"]) * (low * 10) ** 2
    jump = float(c["smooth"]) * (np.subtract.outer(rows, rows) * 10 / h) ** 2
    acc = cost[0].copy()
    back = np.zeros(cost.shape, np.int64)
    for i in range(1, len(profiles)):
        m = acc[:, None] + jump
        back[i] = m.argmin(axis=0)
        acc = m.min(axis=0) + cost[i]
    idx = np.empty(len(profiles), np.int64)
    idx[-1] = int(acc.argmin())
    for i in range(len(profiles) - 1, 0, -1):
        idx[i - 1] = back[i, idx[i]]
    return np.asarray(rows[idx], np.float64)


def _latest(seq: Sequence[FloatArray | None] | None, i: int) -> FloatArray | None:
    """``seq[i]``, or the last one before it that is not None."""
    if seq is None:
        return None
    for j in range(min(i, len(seq) - 1), -1, -1):
        if seq[j] is not None:
            return seq[j]
    return None


def is_blank(gray: Frame, cfg: dict[str, Any]) -> bool:
    """A frame with nothing to look at: almost all dark (black, fades, title cards)."""
    v = cfg["vacio"]
    return bool(np.mean(gray < int(v["max_value"])) >= float(v["dark_frac"]))


def runs(n: int, cuts: Sequence[int], blank: Sequence[bool]) -> list[tuple[int, int]]:
    """[start, end) runs of frames with content, split at scene cuts and blank frames."""
    cut = set(cuts)
    out: list[tuple[int, int]] = []
    start = None
    for i in range(n + 1):
        stop = i == n or blank[i] or (i in cut and start is not None)
        if stop and start is not None:
            out.append((start, i))
            start = None
        if i < n and not blank[i] and start is None:
            start = i
    return out


def wave_lines(
    profiles: Sequence[FloatArray], boxes: Sequence[Box | None], fps: float, h: int,
    cfg: dict[str, Any], depth: Sequence[FloatArray | None] | None = None,
    seg: Sequence[FloatArray | None] | None = None, cuts: Sequence[int] = (),
    blank: Sequence[bool] | None = None,
) -> list[tuple[float, float] | None]:  # fmt: skip
    """(crest row, base row) for every frame of the clip, with or without a surfer; None on
    blank frames. Each shot (``cuts``: first frame of every shot) and each run of frames
    between blank ones is followed on its own: the crest of one shot says nothing about
    the next."""
    n = len(profiles)
    out: list[tuple[float, float] | None] = [None] * n
    for a, b in runs(n, cuts, blank if blank is not None else [False] * n):
        part = _shot_lines(
            profiles[a:b], boxes[a:b], fps, h, cfg,
            None if depth is None else depth[a:b], None if seg is None else seg[a:b],
        )  # fmt: skip
        out[a:b] = part
    return out


def _shot_lines(
    profiles: Sequence[FloatArray], boxes: Sequence[Box | None], fps: float, h: int,
    cfg: dict[str, Any], depth: Sequence[FloatArray | None] | None = None,
    seg: Sequence[FloatArray | None] | None = None,
) -> list[tuple[float, float]]:  # fmt: skip
    """``wave_lines`` for one run of frames of the same shot."""
    c = cfg["lineas"]
    if not profiles:
        return []
    raw = np.array([np.nan if b is None else max(b[3] - b[1], 1.0) for b in boxes], np.float64)
    bh = None
    if np.isfinite(raw).any():
        bh = smooth_scale(np.where(np.isfinite(raw), raw, np.nanmedian(raw)), fps, cfg)
        # A tiny surfer (drone shot) in front of a big wave: "a body above the feet" would
        # sit on the surfer. The body unit is never below this share of the image height.
        bh = np.maximum(bh, float(c.get("min_body_frac", 0.0)) * h)
    crest = track_crest(profiles, boxes, bh, h, cfg, depth)
    mix, height = float(c["base_mix"]), float(c["wave_height"])
    out: list[tuple[float, float]] = []
    for i, b in enumerate(boxes):
        if b is not None and bh is not None:
            u = (b[3] - crest[i]) / bh[i]
            down = mix * max(height - u, 0.1) + (1 - mix) * float(c["base_prior"])
            base = b[3] + down * bh[i]
        elif bh is not None:
            base = crest[i] + height * float(np.median(bh)) * float(c["gap_height_frac"])
        else:  # no surfer in the clip: callers use bands_to_lines; keep a quarter image
            base = crest[i] + 0.25 * h
        sq = _latest(seg, i)
        sb = float(c.get("seg_base_mix", 0.0))
        # the learned segmenter (``waveseg``): its last wave row below the crest
        if sq is not None and sb > 0:
            below = np.nonzero(sq[int(crest[i]) :] > 0.5)[0]
            if below.size:
                base = (1 - sb) * base + sb * (crest[i] + float(below[-1]))
        out.append((float(crest[i]), float(min(base, h - 1))))
    return out


def lines_wave(
    small: Frame, lines: tuple[float, float], sky: BoolArray | None,
    wave_cfg: dict[str, Any], cfg: dict[str, Any], extra_foam: BoolArray | None = None,
) -> tuple[BoolArray, BoolArray]:  # fmt: skip
    """(cara, espuma) at the size of ``small``: the rows between crest and base, and the
    foam inside them (colour, plus ``extra_foam`` when given); never the sky."""
    from surfread.wave import whitewater_mask

    e = cfg["espuma"]
    wc = {**wave_cfg, "whitewater": {**wave_cfg["whitewater"], "water_margin": e["water_margin"],
                                      "max_saturation": e["max_saturation"]}}  # fmt: skip
    foam = whitewater_mask(np.asarray(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), np.uint8), wc)
    if extra_foam is not None:
        foam = foam | extra_foam
    crest, base = lines
    rows = np.arange(small.shape[0], dtype=np.float64)[:, None]
    band = np.broadcast_to((rows >= crest) & (rows <= base), foam.shape)
    espuma = np.asarray(foam & band)
    ola = np.asarray(band.copy())
    if sky is not None:
        ola &= ~sky
        espuma &= ~sky
    return np.asarray(ola & ~espuma), espuma


def prob_band(prob_rows: FloatArray, threshold: float) -> tuple[float, float] | None:
    """Longest run of rows with probability above ``threshold`` (first, last row)."""
    on = prob_rows > threshold
    best: tuple[float, float] | None = None
    start = -1
    for r, v in enumerate([*on.tolist(), False]):
        if v and start < 0:
            start = r
        elif not v and start >= 0:
            if best is None or r - 1 - start > best[1] - best[0]:
                best = (float(start), float(r - 1))
            start = -1
    return best


def bands_to_lines(
    bands: Sequence[tuple[float, float] | None], fps: float, h: int, cfg: dict[str, Any]
) -> list[tuple[float, float]]:
    """(crest, base) per frame from per-frame bands: gaps interpolated, median-filtered."""
    n = len(bands)
    if not n:
        return []
    out = []
    for j in (0, 1):
        v = np.array([np.nan if b is None else b[j] for b in bands], np.float64)
        ok = np.isfinite(v)
        if not ok.any():
            v = np.full(n, (0.5 + 0.25 * j) * h)
        else:
            v = np.interp(np.arange(n), np.nonzero(ok)[0], v[ok])
        win = max(1, round(float(cfg["lineas"]["band_window_s"]) * fps)) | 1
        pad = np.pad(v, win // 2, mode="edge")
        out.append(np.array([np.median(pad[i : i + win]) for i in range(n)]))
    return [(float(c), float(b)) for c, b in zip(out[0], out[1], strict=True)]


def tilted_frames(
    tilts: Sequence[float], fps: float, cfg: dict[str, Any], cuts: Sequence[int] = (0,)
) -> list[bool]:
    """Frames whose wave runs clearly diagonal (a drone looking along the wave, a rolled
    camera): the running median of the long-axis angle of the learned segmenter's wave over
    ``inclinada.window_s`` is beyond ``inclinada.min_deg``. There the level crest and base
    lines cannot describe the wave and the segmenter's own shape is used instead. Decided
    per shot (``cuts``): a shot with at least ``inclinada.shot_share`` of such frames, and
    at least ``inclinada.shot_min_s`` seconds of them (a
    drone flying along the wave) uses the segmenter all through, since frame by frame the
    angle flickers and big waves seen from above also fool the level lines."""
    c = cfg["inclinada"]
    a = np.array([np.nan if t is None else t for t in tilts], np.float64)
    win = max(1, round(float(c["window_s"]) * fps)) | 1
    half = win // 2
    out = []
    for i in range(a.size):
        seg_ = a[max(0, i - half) : i + half + 1]
        seg_ = seg_[np.isfinite(seg_)]
        out.append(bool(seg_.size and abs(float(np.median(seg_))) >= float(c["min_deg"])))
    starts = sorted({0, *cuts})
    for lo, hi in zip(starts, [*starts[1:], len(out)], strict=True):
        n_tilted = int(np.sum(out[lo:hi]))
        long_enough = n_tilted >= float(c["shot_min_s"]) * fps
        if hi > lo and long_enough and n_tilted / (hi - lo) >= float(c["shot_share"]):
            out[lo:hi] = [True] * (hi - lo)
    return out


def tidy_shape(
    small: Frame, cara: BoolArray, espuma: BoolArray, wave_cfg: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[BoolArray, BoolArray]:  # fmt: skip
    """Clean the learned segmenter's shape (diagonal-wave mode): no face on foam-coloured
    pixels (the broken whitewater in front is not the wave's face) and only the largest
    blob of wave (loose patches elsewhere are dropped)."""
    from surfread.wave import whitewater_mask

    e = cfg["espuma"]
    wc = {**wave_cfg, "whitewater": {**wave_cfg["whitewater"], "water_margin": e["water_margin"],
                                      "max_saturation": e["max_saturation"]}}  # fmt: skip
    foam = whitewater_mask(np.asarray(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), np.uint8), wc)
    cara = cara & ~foam
    wave = (cara | espuma).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(wave, connectivity=8)
    if n > 1:
        keep = lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        cara, espuma = cara & keep, espuma & keep
    return np.asarray(cara), np.asarray(espuma)
