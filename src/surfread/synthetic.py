"""Tiny synthetic surf clip so tests never need real footage.

The clip shows a blue sea with fixed texture speckles, a sky band, a teal wave
face below the lip, a white breaking crest that peels to the left, and a dark
"surfer" blob riding a sinusoidal line across the face. The camera can pan
horizontally (``pan_px`` per frame) so camera compensation can be tested against a
known ground truth. It is deterministic for a given set of parameters.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

Frame = npt.NDArray[np.uint8]


def surfer_world_position(i: int, n_frames: int, width: int, height: int) -> tuple[int, int]:
    """Ground-truth surfer centre in scene (un-panned) pixels."""
    t = i / max(n_frames - 1, 1)
    sx = int(width * (0.8 - 0.6 * t))
    # Up and down the face: from the bottom (~0.77 h) up to the lip (~0.37 h).
    sy = int(height * (0.57 + 0.20 * math.sin(2 * math.pi * 1.5 * t)))
    return sx, sy


def render_frame(i: int, n_frames: int, width: int, height: int, pan_px: float = 0.0) -> Frame:
    """Render frame ``i`` of ``n_frames`` as a BGR image (camera offset ``i * pan_px``)."""
    t = i / max(n_frames - 1, 1)
    cam = round(i * pan_px)
    img = np.zeros((height, width, 3), dtype=np.uint8)

    horizon = int(height * 0.25)
    img[:horizon] = (235, 206, 135)  # sky (BGR)
    # Sea gets darker towards the bottom.
    rows = np.linspace(0.0, 1.0, height - horizon)[:, None]
    sea = (np.array([170, 110, 30]) * (1.0 - 0.4 * rows)).astype(np.uint8)
    img[horizon:] = sea[:, None, :]

    # Fixed sea texture (moves with the camera only).
    rng = np.random.default_rng(7)
    span = width + int(abs(pan_px) * n_frames) + 20
    for _ in range(int(span * height / 120)):
        x = int(rng.integers(-span, span)) - cam
        y = int(rng.integers(horizon + 3, height))
        if 0 <= x < width:
            shade = int(rng.integers(-35, 35))
            color = tuple(int(np.clip(int(c) + shade, 0, 255)) for c in img[y, x])
            cv2.circle(img, (x, y), 1, color, -1)

    # Teal wave face between the lip and the foam line.
    lip_y = int(height * 0.40)
    face_bottom = int(height * 0.85)
    img[lip_y:face_bottom] = (
        0.35 * img[lip_y:face_bottom] + 0.65 * np.array([150, 140, 20])
    ).astype(np.uint8)

    # Breaking crest: a white band whose left edge (the peel) moves left.
    peel_x = int(width * (0.9 - 0.6 * t)) - cam
    cv2.rectangle(img, (peel_x, lip_y - 4), (width + abs(cam), lip_y + 6), (245, 245, 245), -1)

    # Surfer: dark ellipse moving along the face ahead of the peel.
    sx, sy = surfer_world_position(i, n_frames, width, height)
    cv2.ellipse(img, (sx - cam, sy), (4, 9), 0, 0, 360, (30, 30, 30), -1)
    return img


def make_clip(
    out: Path,
    *,
    width: int = 320,
    height: int = 180,
    fps: int = 24,
    seconds: float = 2.0,
    pan_px: float = 0.0,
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
            writer.write(render_frame(i, n_frames, width, height, pan_px))
    finally:
        writer.release()
    return out
