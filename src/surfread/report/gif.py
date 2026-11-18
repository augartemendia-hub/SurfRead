"""Animated GIF of the analysed ride (for the report and the README).

Each frame shows the lip line (red), the surfer box (white), the pose skeleton,
a short camera-compensated trail (cyan) and a banner with the current manoeuvre.
Settings live in ``config/report.yaml``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from surfread.maneuvers import LABEL_COLORS, ManeuverResult
from surfread.pose import PoseResult, draw_skeleton
from surfread.track import MainTrack, crop_frame
from surfread.video import Frame, VideoInfo, iter_frames
from surfread.wave import WaveResult


def _bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return b, g, r


def gif_window(
    main: MainTrack, man: ManeuverResult | None, fps: float, max_seconds: float
) -> tuple[int, int]:
    """Frame range to animate: the whole ride, or the busiest ``max_seconds`` of it."""
    n_max = max(1, round(max_seconds * fps))
    if main.end - main.start + 1 <= n_max:
        return main.start, main.end
    best = (main.start, -1)
    for a in range(main.start, main.end - n_max + 2, max(1, n_max // 8)):
        b = a + n_max - 1
        covered = sum(
            max(0, min(b, it.rule.end) - max(a, it.rule.start) + 1)
            for it in (man.items if man else [])
        )
        if covered > best[1]:
            best = (a, covered)
    return best[0], best[0] + n_max - 1


def current_label(man: ManeuverResult | None, frame: int) -> tuple[str, str] | None:
    """(label, status) of the manoeuvre covering ``frame``, if any."""
    if man is None:
        return None
    for it in man.items:
        if it.rule.start <= frame <= it.rule.end:
            return it.label, it.status
    return None


def annotate(
    frame: Frame,
    idx: int,
    info: VideoInfo,
    main: MainTrack,
    pose: PoseResult | None,
    wave: WaveResult | None,
    man: ManeuverResult | None,
    width: int,
    trail_s: float = 1.0,
    banner: bool = True,
) -> Frame:
    """Draw lip, trail, box, skeleton and (optionally) the manoeuvre banner at ``width``."""
    s = width / info.width
    h = max(1, round(info.height * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    img: Frame = np.asarray(cv2.resize(frame, (width, h), interpolation=interp), dtype=np.uint8)
    k = idx - main.start
    thick = max(1, round(width / 240))
    if wave is not None:
        lip = wave.lips[k]
        if lip is not None:
            xs = np.arange(0, info.width, 4, dtype=np.float64)
            pts = np.column_stack([xs * s, lip(xs) * s]).round().astype(np.int32)
            cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, (40, 40, 230), thick)
        # Camera-compensated trail, drawn in the current frame.
        n_trail = max(2, round(trail_s * (info.fps or 1)))
        lo = max(0, k - n_trail)
        inv = np.linalg.inv(wave.camera[k])
        past = np.column_stack([wave.stab_center[lo : k + 1], np.ones(k + 1 - lo)]) @ inv.T
        tr = (past[:, :2] * s).round().astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [tr], False, (255, 230, 0), thick)
    (cx, cy), (bw, bh) = main.center[k], main.size[k]
    cv2.rectangle(
        img,
        (round((cx - bw / 2) * s), round((cy - bh / 2) * s)),
        (round((cx + bw / 2) * s), round((cy + bh / 2) * s)),
        (255, 255, 255),
        1,
    )
    if pose is not None and pose.valid[k]:
        img = draw_skeleton(img, pose.keypoints[k] * s, thick)
    if banner:
        t = idx / (info.fps or 1)
        cv2.putText(img, f"SurfRead  {t:5.2f}s", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)  # fmt: skip
        cur = current_label(man, idx)
        if cur is not None:
            label, status = cur
            text = label.replace("_", " ").upper() + (
                "  (review)" if status == "needs_review" else ""
            )
            bar_h = 26
            cv2.rectangle(
                img, (0, h - bar_h), (width, h), _bgr(LABEL_COLORS.get(label, "#999999")), -1
            )
            cv2.putText(img, text, (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
                        cv2.LINE_AA)  # fmt: skip
    return img


def render_gif_frame(
    frame: Frame,
    idx: int,
    info: VideoInfo,
    main: MainTrack,
    pose: PoseResult | None,
    wave: WaveResult | None,
    man: ManeuverResult | None,
    cfg: dict[str, Any],
) -> Frame:
    """One annotated frame at the GIF size."""
    gc = cfg["gif"]
    return annotate(frame, idx, info, main, pose, wave, man, int(gc["width_px"]),
                    float(gc["trail_s"]))  # fmt: skip


def write_peak_overlays(
    info: VideoInfo,
    out_dir: Path,
    main: MainTrack,
    pose: PoseResult | None,
    wave: WaveResult | None,
    man: ManeuverResult,
    cfg: dict[str, Any],
) -> dict[int, Path]:
    """Annotated crop of each manoeuvre's peak frame → ``{1-based index: path}``."""
    oc = cfg["peak_overlay"]
    size, scale = int(oc["size_px"]), float(oc["context_scale"])
    peaks = {it.rule.peak: n for n, it in enumerate(man.items, start=1)}
    out: dict[int, Path] = {}
    (out_dir / "maneuvers").mkdir(parents=True, exist_ok=True)
    for idx, frame in enumerate(iter_frames(info.path)):
        if idx > main.end:
            break
        if idx not in peaks:
            continue
        img = annotate(frame, idx, info, main, pose, wave, None, info.width, banner=False)
        k = idx - main.start
        side = min(scale * float(main.size[k, 1]), float(min(info.width, info.height)))
        cx = min(max(float(main.center[k, 0]), side / 2), info.width - side / 2)
        cy = min(max(float(main.center[k, 1]), side / 2), info.height - side / 2)
        crop = crop_frame(img, cx, cy, side, size)
        p = out_dir / "maneuvers" / f"m{peaks[idx]:02d}_peak.jpg"
        cv2.imwrite(str(p), crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
        out[peaks[idx]] = p
    return out


def write_ride_gif(
    info: VideoInfo,
    path: Path,
    main: MainTrack,
    pose: PoseResult | None,
    wave: WaveResult | None,
    man: ManeuverResult | None,
    cfg: dict[str, Any],
) -> Path:
    """Write the animated GIF of the ride and return its path."""
    gc = cfg["gif"]
    fps = info.fps or 25.0
    step = max(1, round(fps / float(gc["fps"])))
    a, b = gif_window(main, man, fps, float(gc["max_seconds"]))
    images: list[Image.Image] = []
    for idx, frame in enumerate(iter_frames(info.path)):
        if idx > b:
            break
        if idx < a or (idx - a) % step:
            continue
        img = render_gif_frame(frame, idx, info, main, pose, wave, man, cfg)
        rgb = Image.fromarray(np.ascontiguousarray(img[..., ::-1]))
        images.append(rgb.quantize(colors=int(gc["colors"])))
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=round(1000 * step / fps),
        loop=0,
        optimize=True,
    )
    return path
