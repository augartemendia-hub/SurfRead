"""Stage 5 of the wave detection: the surfed wave as two lines followed through the clip.

The wave being surfed is described by geometric descriptors, in surfer heights from the
feet: the **crest** (top of the wave) and the **base** (where the face meets the flat
water). The surfer climbs and drops on the face, so neither sits at a fixed distance from
the feet (owner's annotation: about 45 % variation within a clip), but both move smoothly.

- **Scale**: the surfer's box height, median over ``lineas.scale_window_s`` (crouching or
  stretching does not resize the wave).
- **Crest**: per frame, a row profile of horizontal edges (mean ``|d gray / dy|`` across
  ``lineas.side`` surfer heights each side, the surfer excluded); over the whole clip, the
  path that follows strong edges near the prior height and changes little from frame to
  frame (Viterbi / dynamic programming). Offline: the clip is analysed after recording.
- **Base**: mix of a fixed depth below the feet and the wave height minus the crest
  (when the surfer is high on the face, the base is far below).
- **Masks**: the wave is the rows between crest and base; its foam is the surfer band's
  foam inside them (``wavecam`` thresholds); never the sky.
- A foam memory in the surfer's frame (previous foam moved with the surfer, mixed with
  this frame's) was measured and removed: same jumps (3 %), foam IoU 0.49 -> 0.48.

Owner's annotation (polygons + lines): crest error 0.39 -> 0.24 surfer heights against the
stage 3 band, base 0.40 -> 0.35, the same parameters when each clip is left out.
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


def row_profile(gray: Frame, box: Box, cfg: dict[str, Any]) -> FloatArray:
    """Mean horizontal-edge strength per row, around the surfer (the surfer excluded)."""
    c = cfg["lineas"]
    g = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float64)
    dy = np.abs(np.diff(g, axis=0, prepend=g[:1]))
    h, w = gray.shape
    x1, y1, x2, y2 = box
    bh = max(y2 - y1, 1.0)
    cx = (x1 + x2) / 2
    xa, xb = int(max(0, cx - c["side"] * bh)), int(min(w, cx + c["side"] * bh))
    if xb <= xa:
        return np.zeros(h)
    keep = np.ones((h, xb - xa), bool)
    keep[int(max(y1, 0)) : int(max(y2, 0)), int(max(x1 - xa, 0)) : int(max(x2 - xa, 0))] = False
    n = keep.sum(axis=1)
    s = np.where(keep, dy[:, xa:xb], 0.0).sum(axis=1)
    return np.asarray(np.where(n > 0, s / np.maximum(n, 1), 0.0), np.float64)


def smooth_scale(heights: FloatArray, fps: float, cfg: dict[str, Any]) -> FloatArray:
    """Running median of the surfer's height over ``lineas.scale_window_s``."""
    win = max(1, round(float(cfg["lineas"]["scale_window_s"]) * fps)) | 1
    pad = np.pad(heights, win // 2, mode="edge")
    return np.array([np.median(pad[i : i + win]) for i in range(len(heights))], np.float64)


def track_crest(
    profiles: Sequence[FloatArray], feet: FloatArray, bh: FloatArray, h: int,
    cfg: dict[str, Any],
) -> FloatArray:  # fmt: skip
    """Crest height above the feet (surfer heights) per frame: Viterbi over a grid."""
    c = cfg["lineas"]
    grid = np.linspace(float(c["grid_min"]), float(c["grid_max"]), int(c["grid_n"]))
    prior = ((grid - float(c["crest_prior"])) / float(c["crest_sigma"])) ** 2 / 2
    cost = np.empty((len(profiles), grid.size))
    for i, p in enumerate(profiles):
        rows = feet[i] - grid * bh[i]
        q = np.nan_to_num(p)
        q = q / (q.max() + 1e-6)
        val = np.interp(rows, np.arange(h), q)
        inside = (rows >= 1) & (rows < h - 1)
        cost[i] = np.where(inside, prior - float(c["edge_weight"]) * val, float(c["outside_cost"]))
    jump = float(c["smooth"]) * np.subtract.outer(grid, grid) ** 2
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
    return np.asarray(grid[idx], np.float64)


def wave_lines(
    profiles: Sequence[FloatArray | None], boxes: Sequence[Box | None], fps: float, h: int,
    cfg: dict[str, Any],
) -> list[tuple[float, float] | None]:  # fmt: skip
    """(crest row, base row) per frame, or None without a surfer. Each run of frames with a
    surfer is tracked on its own."""
    c = cfg["lineas"]
    out: list[tuple[float, float] | None] = [None] * len(boxes)
    k = 0
    while k < len(boxes):
        if boxes[k] is None or profiles[k] is None:
            k += 1
            continue
        j = k
        while j < len(boxes) and boxes[j] is not None and profiles[j] is not None:
            j += 1
        seg = [b for b in boxes[k:j] if b is not None]
        feet = np.array([b[3] for b in seg], np.float64)
        bh = smooth_scale(np.array([max(b[3] - b[1], 1.0) for b in seg], np.float64), fps, cfg)
        prof = [p for p in profiles[k:j] if p is not None]
        u = track_crest(prof, feet, bh, h, cfg)
        mix = float(c["base_mix"])
        down = mix * np.clip(float(c["wave_height"]) - u, float(c["grid_min"]), None)
        down += (1 - mix) * float(c["base_prior"])
        for i in range(len(seg)):
            out[k + i] = (float(feet[i] - u[i] * bh[i]), float(feet[i] + down[i] * bh[i]))
        k = j
    return out


def lines_wave(
    small: Frame, box: Box, lines: tuple[float, float], sky: BoolArray | None,
    wave_cfg: dict[str, Any], cfg: dict[str, Any],
) -> tuple[BoolArray, BoolArray]:  # fmt: skip
    """(cara, espuma) at the size of ``small``: the rows between crest and base, and the
    surfer band's foam inside them; never the sky."""
    from surfread.wave import keep_surfer_band, whitewater_mask

    e = cfg["espuma"]
    wc = {**wave_cfg, "whitewater": {**wave_cfg["whitewater"], "water_margin": e["water_margin"],
                                      "max_saturation": e["max_saturation"]}}  # fmt: skip
    foam = whitewater_mask(np.asarray(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), np.uint8), wc)
    kept, _band = keep_surfer_band(foam, box, wc)
    crest, base = lines
    bh = max(box[3] - box[1], 1.0)
    rows = np.arange(small.shape[0], dtype=np.float64)[:, None]
    band = np.broadcast_to((rows >= crest) & (rows <= base), foam.shape)
    in_rows = (rows >= crest - float(cfg["lineas"]["foam_above"]) * bh) & (rows <= base)
    espuma = np.asarray(kept & in_rows)
    ola = np.asarray(band | espuma)
    if sky is not None:
        ola &= ~sky
        espuma &= ~sky
    return np.asarray(ola & ~espuma), espuma
