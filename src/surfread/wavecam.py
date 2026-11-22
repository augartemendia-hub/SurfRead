"""Stages 2 and 3 of the wave detection: horizon and sky; the surfed wave as a band.

- **Horizon**: the sky/sea boundary. The sky is the run of smooth, bright, unsaturated
  rows at the top; the sea's texture starts at the horizon; a line through that point in
  several vertical strips allows a tilted camera. Most surf clips are telephoto shots of
  the sea with no sky: then there is no horizon.
- **Sky**: everything above the horizon line; never wave.
- **Tracking**: the horizon is followed through the clip (median of recent detections,
  held for a while when a frame misses it), so the sky mask does not flicker.

Camera stabilisation (ORB + RANSAC homography on the horizon band / far sea) and temporal
smoothing of the masks were tried and removed: a homography was found in only 28 % of the
frames (the far sea moves too) and the smoothing lowered the wave IoU (eval/RESULTADOS.md).

Thresholds in ``config/wavecam.yaml``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

Frame = npt.NDArray[np.uint8]
BoolArray = npt.NDArray[np.bool_]
FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Horizon:
    """Line ``y = y0 + slope * x`` in the pixels of the frame it was found in."""

    y0: float
    slope: float

    def y(self, x: float) -> float:
        return self.y0 + self.slope * x

    def sky(self, h: int, w: int) -> BoolArray:
        """Pixels above the line."""
        cols = np.arange(w, dtype=np.float64)
        rows = np.arange(h, dtype=np.float64)[:, None]
        return np.asarray(rows < (self.y0 + self.slope * cols)[None, :])


def find_horizon(gray: Frame, hsv: Frame, cfg: dict[str, Any]) -> Horizon | None:
    """The sky/sea boundary of a frame, or None (no sky in view).

    In each of ``strips`` vertical strips the horizon is the row with the strongest jump
    in texture (and drop in brightness) below a band that is sky: smooth
    (|Laplacian| ≤ ``sky_max_texture``), bright and unsaturated, as is everything above
    it. A robust line through the strips' rows gives the horizon (the camera may be
    tilted). Telephoto surf
    footage usually shows no sky: then the top rows are textured sea, or smooth but dark
    sea, and there is no horizon.
    """
    c = cfg["horizon"]
    h, w = gray.shape[:2]
    lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32), cv2.CV_32F))
    n = int(c["strips"])
    min_rows = max(2, int(float(c["min_sky_frac"]) * h))
    limit = int(float(c["max_row_frac"]) * h)
    win = max(2, int(float(c["window_frac"]) * h))
    xs, ys = [], []
    for k in range(n):
        x0, x1 = k * w // n, (k + 1) * w // n
        tex = lap[:limit, x0:x1].mean(axis=1)
        bright = gray[:limit, x0:x1].astype(np.float64).mean(axis=1)
        sat = hsv[:limit, x0:x1, 1].astype(np.float64).mean(axis=1)
        best, best_y = 0.0, -1
        for y in range(max(min_rows, win), limit - win):
            a_t, b_t = tex[y - win : y].mean(), tex[y : y + win].mean()
            a_b, b_b = bright[y - win : y].mean(), bright[y : y + win].mean()
            if (
                a_t > float(c["sky_max_texture"])
                or a_b < float(c["sky_min_brightness"])
                or sat[y - win : y].mean() > float(c["sky_max_saturation"])
                or tex[:y].mean() > float(c["sky_max_texture"])
            ):
                continue  # not sky above this row
            score = (b_t - a_t) / max(a_t, 0.05) + max(0.0, a_b - b_b) / 10.0
            if score > best:
                best, best_y = score, y
        if best_y >= 0 and best >= float(c["min_jump"]):
            xs.append((x0 + x1) / 2)
            ys.append(best_y)
    if len(xs) < int(c["min_strips"]):
        return None
    xa, ya = np.array(xs, float), np.array(ys, float)
    slope, y0 = np.polyfit(xa, ya, 1)
    keep = np.abs(ya - (slope * xa + y0)) <= float(c["max_residual_frac"]) * h
    if keep.sum() < int(c["min_strips"]):
        return None
    slope, y0 = np.polyfit(xa[keep], ya[keep], 1)
    if abs(math.degrees(math.atan(slope))) > float(c["max_tilt_deg"]):
        return None
    return Horizon(float(y0), float(slope))


class HorizonTracker:
    """The horizon followed through a clip: the median of the last ``track.window``
    detections, held for ``track.hold_s`` when a frame finds none (the camera barely
    moves the horizon from one frame to the next; a missed frame must not flicker)."""

    def __init__(self, cfg: dict[str, Any], fps: float) -> None:
        t = cfg["horizon"]["track"]
        self.window = int(t["window"])
        self.hold = max(0, round(float(t["hold_s"]) * (fps if fps > 0 else 25.0)))
        self.cfg = cfg
        self.recent: list[Horizon] = []
        self.missed = 0

    def step(self, gray: Frame, hsv: Frame) -> Horizon | None:
        hz = find_horizon(gray, hsv, self.cfg)
        if hz is None:
            self.missed += 1
            if self.missed > self.hold:
                self.recent.clear()
        else:
            self.missed = 0
            self.recent = [*self.recent, hz][-self.window :]
        if not self.recent:
            return None
        return Horizon(
            float(np.median([h.y0 for h in self.recent])),
            float(np.median([h.slope for h in self.recent])),
        )


def surfed_wave(
    small: Frame,
    box: tuple[float, float, float, float] | None,
    sky: BoolArray | None,
    wave_cfg: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[BoolArray, BoolArray] | None:
    """Stage 3: (cara, espuma) of the wave being surfed, at the size of ``small``.

    Waves filmed from the shore are horizontal bands, and the surfer rides inside the
    one we want: the wave is the rows from ``franja.up`` box heights above the feet to
    ``franja.down`` below them, across the frame, plus the foam of the surfer's foam band
    up to ``franja.foam_up`` above the feet; espuma is that foam (bright, unsaturated,
    ``espuma`` thresholds); cara the rest of the wave; never the sky. Owner's annotation:
    the height relative to the feet separates wave from rest with AUC 0.91; optical flow
    (0.56) and the vertical gradient (0.50) did not. None without a surfer box.
    """
    if box is None:
        return None
    from surfread.wave import keep_surfer_band, whitewater_mask

    f, e = cfg["franja"], cfg["espuma"]
    wc = {**wave_cfg, "whitewater": {**wave_cfg["whitewater"], "water_margin": e["water_margin"],
                                      "max_saturation": e["max_saturation"]}}  # fmt: skip
    foam = whitewater_mask(np.asarray(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), np.uint8), wc)
    kept, _band = keep_surfer_band(foam, box, wc)
    _x1, y1, _x2, y2 = box
    bh = max(y2 - y1, 1.0)
    rows = np.arange(small.shape[0], dtype=np.float64)[:, None]
    band = np.broadcast_to(
        (rows >= y2 - float(f["up"]) * bh) & (rows <= y2 + float(f["down"]) * bh), foam.shape
    )
    in_rows = (rows >= y2 - float(f["foam_up"]) * bh) & (rows <= y2 + float(f["down"]) * bh)
    espuma = np.asarray(kept & in_rows)
    ola = np.asarray(band | espuma)
    if sky is not None:
        ola &= ~sky
        espuma &= ~sky
    return np.asarray(ola & ~espuma), espuma
