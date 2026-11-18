"""Tiny synthetic surf clip so tests never need real footage.

The clip shows a blue sea with fixed texture speckles, a sky band, a teal wave
face below the lip, a white breaking crest that peels to the left, and a dark
stick-figure surfer (regular stance) riding a sinusoidal line across the face. The
figure crouches at the bottom of the wave and extends and rotates near the lip, and
its exact Halpe26 keypoints are available from :func:`stick_figure` so the pose
pipeline can be demonstrated without real footage. The camera can pan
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


SURFER_HEIGHT_FRAC = 0.11
"""Stick-figure height (head top to feet) as a fraction of the frame height."""


def depth_on_face(cy: float, height: int) -> float:
    """0 at the top of the synthetic path (lip), 1 at the bottom of the wave."""
    return float(np.clip((cy / height - 0.37) / 0.40, 0.0, 1.0))


def stick_figure(cx: float, cy: float, body_h: float, depth: float) -> npt.NDArray[np.float64]:
    """Halpe26 keypoints (26, 2) of a side-on regular-footer travelling image-left.

    ``(cx, cy)`` is the figure's centre, ``body_h`` its height and ``depth`` its
    position on the face (0 = lip, 1 = bottom). Low on the wave the knees bend and
    the hips drop; near the lip the legs extend and the shoulders rotate against
    the hips.
    """
    from surfread.pose import KP

    h = body_h
    knee = math.radians(25 + 75 * depth)  # knee flexion
    lean = math.radians(12 + 12 * depth)  # torso lean towards the travel direction
    rot = math.radians(35 * (1 - depth))  # shoulder line rotated against the hips
    leg = 0.27 * h
    feet_y = cy + 0.5 * h
    half_stance = 0.22 * h
    hip_y = feet_y - 2 * leg * math.cos(knee / 2)
    p = np.full((26, 2), np.nan)

    def put(name: str, x: float, y: float) -> None:
        p[KP[name]] = (x, y)

    # Regular stance travelling left: left foot leads (smaller x).
    put("l_ankle", cx - half_stance, feet_y)
    put("r_ankle", cx + half_stance, feet_y)
    put("l_hip", cx - 0.04 * h, hip_y)
    put("r_hip", cx + 0.04 * h, hip_y)
    put("hip", cx, hip_y)
    for side in ("l", "r"):
        hx, hy = p[KP[f"{side}_hip"]]
        ax, ay = p[KP[f"{side}_ankle"]]
        mx, my = (hx + ax) / 2, (hy + ay) / 2
        d = math.hypot(ax - hx, ay - hy)
        off = math.sqrt(max(leg * leg - (d / 2) ** 2, 0.0))
        nx, ny = (ay - hy) / d, -(ax - hx) / d  # unit normal; pick the one pointing left
        if nx > 0:
            nx, ny = -nx, -ny
        put(f"{side}_knee", mx + off * nx, my + off * ny)
        put(f"{side}_heel", ax + 0.03 * h, ay)
        put(f"{side}_big_toe", ax - 0.06 * h, ay)
        put(f"{side}_small_toe", ax - 0.05 * h, ay + 0.01 * h)
    torso = 0.32 * h
    sx, sy = cx - torso * math.sin(lean), hip_y - torso * math.cos(lean)
    half_sh = 0.09 * h
    put("l_shoulder", sx - half_sh * math.cos(rot), sy - half_sh * math.sin(rot))
    put("r_shoulder", sx + half_sh * math.cos(rot), sy + half_sh * math.sin(rot))
    put("neck", sx, sy)
    put("head", sx - 0.02 * h, sy - 0.17 * h)
    put("nose", sx - 0.07 * h, sy - 0.10 * h)
    put("l_eye", sx - 0.05 * h, sy - 0.11 * h)
    put("r_eye", sx - 0.05 * h, sy - 0.11 * h)
    put("l_ear", sx + 0.01 * h, sy - 0.10 * h)
    put("r_ear", sx + 0.01 * h, sy - 0.10 * h)
    lsx, lsy = p[KP["l_shoulder"]]
    rsx, rsy = p[KP["r_shoulder"]]
    put("l_elbow", lsx - 0.13 * h, lsy + 0.06 * h)
    put("l_wrist", lsx - 0.25 * h, lsy + 0.10 * h)
    put("r_elbow", rsx + 0.12 * h, rsy + 0.08 * h)
    put("r_wrist", rsx + 0.22 * h, rsy + 0.16 * h)
    return p


def draw_stick_figure(img: Frame, pts: npt.NDArray[np.float64], body_h: float) -> None:
    """Draw the stick figure (dark, thick enough for the blob detector)."""
    from surfread.pose import CENTER_EDGES, KP, LEFT_EDGES, RIGHT_EDGES

    thick = max(2, round(body_h / 10))
    color = (25, 25, 25)
    # Board under the feet: saturated yellow (neither whitewater nor "dark surfer").
    la, ra = pts[KP["l_ankle"]], pts[KP["r_ankle"]]
    y = round(max(la[1], ra[1]) + thick)
    cv2.line(img, (round(la[0] - 0.2 * body_h), y), (round(ra[0] + 0.15 * body_h), y),
             (40, 200, 240), thick)  # fmt: skip
    for a, b in (*CENTER_EDGES, *LEFT_EDGES, *RIGHT_EDGES):
        pa, pb = pts[KP[a]], pts[KP[b]]
        cv2.line(img, (round(pa[0]), round(pa[1])), (round(pb[0]), round(pb[1])), color, thick)
    hx, hy = pts[KP["head"]]
    cv2.circle(img, (round(hx), round(hy + 0.04 * body_h)), max(2, round(0.07 * body_h)), color, -1)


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
    body_h = SURFER_HEIGHT_FRAC * height
    pts = stick_figure(sx - cam, sy, body_h, depth_on_face(sy, height))
    draw_stick_figure(img, pts, body_h)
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
