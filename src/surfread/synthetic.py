"""Tiny synthetic surf clip so tests never need real footage.

The clip shows a blue sea, a sky band, a white breaking wave crest that
travels left, and a dark "surfer" blob riding a sinusoidal line across the
face. It is deterministic for a given set of parameters.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

Frame = npt.NDArray[np.uint8]


def render_frame(i: int, n_frames: int, width: int, height: int) -> Frame:
    """Render frame ``i`` of ``n_frames`` as a BGR image."""
    t = i / max(n_frames - 1, 1)
    img = np.zeros((height, width, 3), dtype=np.uint8)

    horizon = int(height * 0.25)
    img[:horizon] = (235, 206, 135)  # sky (BGR)
    # Sea gets darker towards the bottom.
    rows = np.linspace(0.0, 1.0, height - horizon)[:, None]
    sea = (np.array([170, 110, 30]) * (1.0 - 0.4 * rows)).astype(np.uint8)
    img[horizon:] = sea[:, None, :]

    # Breaking crest: a white band whose left edge (the peel) moves left.
    lip_y = int(height * 0.40)
    peel_x = int(width * (0.9 - 0.6 * t))
    cv2.rectangle(img, (peel_x, lip_y - 4), (width, lip_y + 6), (245, 245, 245), -1)
    cv2.line(img, (0, lip_y), (width, lip_y), (220, 180, 90), 1)

    # Surfer: dark ellipse moving along the face ahead of the peel.
    sx = int(width * (0.8 - 0.6 * t))
    sy = int(height * (0.62 + 0.14 * math.sin(2 * math.pi * 1.5 * t)))
    cv2.ellipse(img, (sx, sy), (4, 9), 0, 0, 360, (30, 30, 30), -1)
    return img


def make_clip(
    out: Path,
    *,
    width: int = 320,
    height: int = 180,
    fps: int = 24,
    seconds: float = 2.0,
) -> Path:
    """Write the synthetic clip to ``out`` (mp4) and return the path."""
    out.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(round(fps * seconds), 1)
    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video writer for {out}")
    try:
        for i in range(n_frames):
            writer.write(render_frame(i, n_frames, width, height))
    finally:
        writer.release()
    return out
