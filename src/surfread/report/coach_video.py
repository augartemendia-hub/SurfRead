"""C4: annotated "video-analysis" render (``coach.mp4`` + a short ``coach.gif``).

The whole clip plays at normal speed with a small phase label; at each phase keyframe
it zooms smoothly onto the surfer, pauses for ``render.freeze_s`` seconds, then zooms
back out and carries on. The pause shows what the analysis (template or VLM, schema
``config/schemas/analisis.schema.json``) asks for:

- drawings anchored to that frame's keypoints: ``circulo`` on a body part,
  ``flecha_rotacion`` (arc or straight arrow), ``linea_gravedad`` (hips → feet),
  ``esqueleto``, ``resaltar_tabla`` (board line from the feet), ``texto``;
- colours: green = good, red = to improve / error, yellow = indication;
- the text (phase, headline with a ✓ / ✗ badge, explanation, tip) sits in a side
  column for landscape video or in top/bottom bands for portrait video, and the zoom
  places the surfer in the free area so the text never covers them.

After each manoeuvre a summary card shows what is done well, the one key to improve
and an exercise. Text is drawn with Pillow and the bundled DejaVu Sans font
(``assets/fonts``), because ``cv2.putText`` cannot draw accents or ñ.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
from PIL import Image, ImageDraw, ImageFont

from surfread.config import REPO_ROOT
from surfread.phases import Phase, PhaseResult, Sequence
from surfread.pose import KP, PoseResult, draw_skeleton
from surfread.track import MainTrack
from surfread.video import Frame, VideoInfo, iter_frames, open_writer

FloatArray = npt.NDArray[np.float64]
FONT_DIR = REPO_ROOT / "assets" / "fonts"

RGB = {
    "verde": (70, 205, 95),
    "rojo": (235, 60, 55),
    "amarillo": (250, 205, 40),
    "blanco": (255, 255, 255),
}
VERDICT_RGB = {
    "bien": RGB["verde"],
    "mejorable": RGB["rojo"],
    "error": RGB["rojo"],
    "no_evaluable": (165, 170, 175),
}
VERDICT_ICON = {"bien": "✓", "mejorable": "✗", "error": "✗", "no_evaluable": "?"}


def _bgr(name: str) -> tuple[int, int, int]:
    r, g, b = RGB.get(name, RGB["blanco"])
    return b, g, r


@lru_cache(maxsize=32)
def font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    """DejaVu Sans (accents, ñ, ✓, ✗) at ``size`` px."""
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(FONT_DIR / name), max(8, int(size)))


_EMOJI_MAP = {"✅": "✓", "✔️": "✓", "✔": "✓", "☑️": "✓", "❌": "✗", "✖️": "✗", "✖": "✗", "❎": "✗"}
_KEEP = set("✓✗✘·→←↑↓")


def clean_text(text: str) -> str:
    """Make analysis text drawable with DejaVu Sans: ✅→✓, ❌→✗, other emojis removed."""
    for k, v in _EMOJI_MAP.items():
        text = text.replace(k, v)
    out = []
    for ch in text:
        cp = ord(ch)
        is_emoji = (
            0x1F000 <= cp <= 0x1FAFF
            or (0x2600 <= cp <= 0x27BF and ch not in _KEEP)
            or cp in (0xFE0F, 0x200D, 0x20E3)
            or 0x1F1E6 <= cp <= 0x1F1FF
        )
        if not is_emoji:
            out.append(ch)
    return " ".join("".join(out).split())


def wrap(text: str, fnt: ImageFont.FreeTypeFont, width: float, max_lines: int) -> list[str]:
    """Greedy word wrap to ``width`` px (last line ellipsised if it overflows)."""
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if fnt.getlength(trial) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        while lines[-1] and fnt.getlength(lines[-1] + "…") > width:
            lines[-1] = lines[-1].rsplit(" ", 1)[0] if " " in lines[-1] else lines[-1][:-1]
        lines[-1] += "…"
    return lines


# --------------------------------------------------------------------------- geometry


@dataclass(frozen=True)
class Window:
    """One output frame's mapping: crop origin (x0, y0) in frame px, scale, output size."""

    x0: float
    y0: float
    scale: float
    out_w: int
    out_h: int

    def to_out(self, pts: FloatArray) -> FloatArray:
        """Frame px → output px."""
        out = np.asarray(pts, dtype=np.float64).copy()
        out[..., 0] = (out[..., 0] - self.x0) * self.scale
        out[..., 1] = (out[..., 1] - self.y0) * self.scale
        return out

    def image(self, frame: Frame) -> Frame:
        """Crop + resize with an affine warp (sub-pixel; outside the frame is dark)."""
        m = np.array(
            [[self.scale, 0.0, -self.scale * self.x0], [0.0, self.scale, -self.scale * self.y0]]
        )
        out = cv2.warpAffine(
            frame,
            m,
            (self.out_w, self.out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(18, 18, 18),
        )
        return np.asarray(out, dtype=np.uint8)

    def centre(self) -> tuple[float, float]:
        """Frame coordinates shown at the centre of the output."""
        return self.x0 + self.out_w / 2 / self.scale, self.y0 + self.out_h / 2 / self.scale


def lerp_window(a: Window, b: Window, t: float) -> Window:
    """Smooth (ease-in-out) interpolation between two windows of the same output size."""
    e = t * t * (3 - 2 * t)
    scale = a.scale * (b.scale / a.scale) ** e
    (ax, ay), (bx, by) = a.centre(), b.centre()
    cx, cy = ax + (bx - ax) * e, ay + (by - ay) * e
    return Window(cx - a.out_w / 2 / scale, cy - a.out_h / 2 / scale, scale, a.out_w, a.out_h)


@dataclass
class Canvas:
    """Output size and the normal (un-zoomed) window of every video frame."""

    out_w: int
    out_h: int
    crop_w: int
    crop_h: int
    x0: FloatArray  # per video frame: crop origin (frame px) of the 9:16 crop, or 0

    @property
    def landscape(self) -> bool:
        return self.out_w > 1.2 * self.out_h

    @property
    def short(self) -> int:
        """Short side of the output: all text sizes are relative to it."""
        return min(self.out_w, self.out_h)

    def base(self, idx: int) -> Window:
        """Normal framing of video frame ``idx``."""
        x0 = float(self.x0[min(max(idx, 0), len(self.x0) - 1)])
        return Window(x0, 0.0, self.out_w / self.crop_w, self.out_w, self.out_h)


def make_canvas(info: VideoInfo, main: MainTrack, cfg: dict[str, Any]) -> Canvas:
    """Output sized by its short side (portrait: width, landscape: height); optional 9:16
    crop that follows the surfer (``render.format: vertical``)."""
    rc = cfg["render"]
    n = max(info.frame_count, main.end + 1)
    crop_w, crop_h = info.width, info.height
    x0 = np.zeros(n)
    if str(rc.get("format", "original")) == "vertical" and info.width / info.height > 9 / 16:
        crop_w = round(info.height * 9 / 16)
        cx = np.interp(np.arange(n), main.frames, main.center[:, 0])
        x0 = np.clip(cx - crop_w / 2, 0, info.width - crop_w)
    short = int(rc["short_side_px"])
    if crop_w <= crop_h:
        out_w, out_h = short, round(short * crop_h / crop_w)
    else:
        out_h = short
        out_w = min(round(short * crop_w / crop_h), int(rc["max_long_side_px"]))
        out_h = round(out_w * crop_h / crop_w)
    return Canvas(out_w // 2 * 2, out_h // 2 * 2, crop_w, crop_h, x0)


def zoom_window(
    base: Window,
    main: MainTrack,
    k: int,
    info: VideoInfo,
    free: tuple[float, float, float, float],
    fill: float,
) -> Window:
    """Zoom so the surfer (ride frame ``k``) fills ``fill`` of the free area's height and
    sits at its centre; stays inside the frame when that keeps the surfer in the free area."""
    fx0, fy0, fx1, fy1 = free
    box_h = max(float(main.size[k, 1]), 1.0)
    cx, cy = (float(v) for v in main.center[k])
    scale = max(base.scale, fill * (fy1 - fy0) / box_h)
    tx, ty = (fx0 + fx1) / 2, (fy0 + fy1) / 2
    x0, y0 = cx - tx / scale, cy - ty / scale
    vis_w, vis_h = base.out_w / scale, base.out_h / scale
    xc = min(max(x0, 0.0), max(0.0, info.width - vis_w))
    yc = min(max(y0, 0.0), max(0.0, info.height - vis_h))
    px, py = (cx - xc) * scale, (cy - yc) * scale
    mx, my = 0.1 * (fx1 - fx0), 0.1 * (fy1 - fy0)
    x0 = xc if fx0 + mx <= px <= fx1 - mx else x0
    y0 = yc if fy0 + my <= py <= fy1 - my else y0
    return Window(x0, y0, scale, base.out_w, base.out_h)


def _sides(stance: str) -> tuple[str, str]:
    return ("r_", "l_") if stance == "goofy" else ("l_", "r_")


def part_points(part: str, kps: FloatArray, stance: str) -> FloatArray | None:
    """Keypoints (frame px) that make up a body part, or None if none is visible."""
    f, r = _sides(stance)
    names = {
        "cabeza": ["head", "nose"],
        "mirada": ["nose", "l_eye", "r_eye"],
        "hombros": ["l_shoulder", "r_shoulder"],
        "tronco": ["neck", "hip", "l_shoulder", "r_shoulder"],
        "brazo_delantero": [f + "elbow", f + "wrist"],
        "brazo_trasero": [r + "elbow", r + "wrist"],
        "cadera": ["l_hip", "r_hip", "hip"],
        "rodilla_delantera": [f + "knee"],
        "rodilla_trasera": [r + "knee"],
        "tobillos": ["l_ankle", "r_ankle"],
        "pie_delantero": [f + "ankle", f + "big_toe"],
        "pie_trasero": [r + "ankle", r + "heel"],
        "tabla": ["l_ankle", "r_ankle"],
        "rail": ["l_ankle", "r_ankle"],
        "cola": [r + "ankle", r + "heel"],
        "cuerpo_completo": ["l_shoulder", "r_shoulder", "l_hip", "r_hip", "l_ankle", "r_ankle"],
    }.get(part, ["hip"])
    pts = np.array([kps[KP[n]] for n in names])
    pts = pts[np.isfinite(pts).all(axis=1)]
    return pts if len(pts) else None


def _torso_px(kps: FloatArray, box_h: float) -> float:
    sh = (kps[KP["l_shoulder"]] + kps[KP["r_shoulder"]]) / 2
    hp = (kps[KP["l_hip"]] + kps[KP["r_hip"]]) / 2
    d = float(np.linalg.norm(sh - hp))
    return d if math.isfinite(d) and d > 1 else 0.3 * box_h


def _outlined_circle(
    img: Frame, c: tuple[int, int], r: int, color: tuple[int, int, int], t: int
) -> None:
    cv2.circle(img, c, r, (0, 0, 0), t + 3, cv2.LINE_AA)
    cv2.circle(img, c, r, color, t, cv2.LINE_AA)


def _arrow(img: Frame, p0: FloatArray, p1: FloatArray, color: tuple[int, int, int], t: int) -> None:
    a, b = tuple(int(v) for v in p0), tuple(int(v) for v in p1)
    cv2.arrowedLine(img, a, b, (0, 0, 0), t + 3, cv2.LINE_AA, tipLength=0.3)
    cv2.arrowedLine(img, a, b, color, t, cv2.LINE_AA, tipLength=0.3)


def draw_elements(
    img: Frame,
    elements: list[dict[str, Any]],
    kps: FloatArray,
    stance: str,
    box_h: float,
    win: Window,
) -> list[tuple[str, tuple[int, int], str]]:
    """Draw the analysis elements on ``img`` (output px). Returns text labels to draw later."""
    t = max(3, win.out_w // 150)
    torso = _torso_px(kps, box_h) * win.scale
    labels: list[tuple[str, tuple[int, int], str]] = []
    for el in elements:
        kind, part = str(el.get("tipo")), str(el.get("parte", "cuerpo_completo"))
        color = _bgr(str(el.get("color", "blanco")))
        pts = part_points(part, kps, stance)
        if kind == "esqueleto":
            img[:] = draw_skeleton(img, win.to_out(kps), max(2, t - 1))
            continue
        if pts is None:
            continue
        p = win.to_out(pts)
        c = p.mean(axis=0)
        ci = (int(c[0]), int(c[1]))
        if kind == "circulo":
            spread = float(np.max(np.linalg.norm(p - c, axis=1))) if len(p) > 1 else 0.0
            _outlined_circle(
                img, ci, int(max(0.9 * spread + 0.15 * torso, 0.28 * torso, 14)), color, t
            )
        elif kind == "flecha_rotacion":
            sentido = str(el.get("sentido", "horario"))
            if sentido in ("hacia_base", "hacia_playa", "hacia_labio"):
                d = np.array([0.0, -1.0 if sentido == "hacia_labio" else 1.0])
                _arrow(img, c + 0.2 * torso * d, c + 1.1 * torso * d, color, t)
            else:
                r = int(max(0.55 * torso, 18))
                a0, a1 = (200, 420) if sentido == "horario" else (340, 120)
                ang = np.radians(np.linspace(a0, a1, 24))
                arc = np.column_stack([c[0] + r * np.cos(ang), c[1] + r * np.sin(ang)]).astype(
                    np.int32
                )
                cv2.polylines(img, [arc.reshape(-1, 1, 2)], False, (0, 0, 0), t + 3, cv2.LINE_AA)
                cv2.polylines(img, [arc.reshape(-1, 1, 2)], False, color, t, cv2.LINE_AA)
                _arrow(img, arc[-3].astype(float), arc[-1].astype(float), color, t)
        elif kind == "linea_gravedad":
            hips = part_points("cadera", kps, stance)
            feet = part_points("tobillos", kps, stance)
            if hips is None or feet is None:
                continue
            h = win.to_out(hips).mean(axis=0)
            fpx = win.to_out(feet)
            y_end = float(fpx[:, 1].max()) + 0.15 * torso
            y = float(h[1])
            while y < y_end:  # dashed vertical line
                y2 = min(y + 0.12 * torso, y_end)
                cv2.line(
                    img, (int(h[0]), int(y)), (int(h[0]), int(y2)), (0, 0, 0), t + 3, cv2.LINE_AA
                )
                cv2.line(img, (int(h[0]), int(y)), (int(h[0]), int(y2)), color, t, cv2.LINE_AA)
                y = y2 + 0.08 * torso
            cv2.circle(img, (int(h[0]), int(h[1])), t + 3, color, -1, cv2.LINE_AA)
            for q in fpx:
                cv2.circle(img, (int(q[0]), int(q[1])), t + 2, color, -1, cv2.LINE_AA)
        elif kind == "resaltar_tabla":
            f, r_ = _sides(stance)
            fa, ra = kps[KP[f + "ankle"]], kps[KP[r_ + "ankle"]]
            if not (np.isfinite(fa).all() and np.isfinite(ra).all()):
                continue
            a, b = win.to_out(np.array([ra, fa]))
            v = b - a
            down = np.array([0.0, 0.1 * torso])
            p0, p1 = a - 0.45 * v + down, b + 0.45 * v + down
            cv2.line(
                img, tuple(p0.astype(int)), tuple(p1.astype(int)), (0, 0, 0), 2 * t + 3, cv2.LINE_AA
            )
            cv2.line(img, tuple(p0.astype(int)), tuple(p1.astype(int)), color, 2 * t, cv2.LINE_AA)
            if part == "cola":
                _outlined_circle(img, tuple(p0.astype(int)), int(0.3 * torso), color, t)
        elif kind == "texto":
            labels.append(
                (
                    str(el.get("etiqueta", "")),
                    (ci[0], int(c[1] - 1.6 * torso)),
                    str(el.get("color", "blanco")),
                )
            )
    return labels


# --------------------------------------------------------------------------- text layers


def _rgba(img: Frame) -> Image.Image:
    return Image.fromarray(np.ascontiguousarray(img[..., ::-1])).convert("RGBA")


def _bgr_array(im: Image.Image) -> Frame:
    return np.asarray(np.asarray(im.convert("RGB"))[..., ::-1], dtype=np.uint8).copy()


def phase_pill(img: Frame, left: str, right: str, short: int) -> Frame:
    """Small label in the top-left corner during normal playback."""
    im = _rgba(img)
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    f1, f2 = font(int(0.032 * short)), font(int(0.024 * short), bold=False)
    pad = int(0.015 * short)
    w1, w2 = f1.getlength(left), f2.getlength(right)
    h = int(0.05 * short)
    d.rounded_rectangle(
        (pad, pad, pad + w1 + w2 + 4 * pad, pad + h), radius=h // 3, fill=(0, 0, 0, 150)
    )
    d.text((2 * pad, pad + h / 2), left, font=f1, fill=(255, 255, 255, 255), anchor="lm")
    d.text((3 * pad + w1, pad + h / 2), right, font=f2, fill=(210, 220, 225, 255), anchor="lm")
    return _bgr_array(Image.alpha_composite(im, over))


@dataclass
class PanelText:
    """Text of one frozen phase, laid out in a side column or top/bottom bands."""

    header: str
    right: str
    fase: dict[str, Any]


def _title_and_badge(fase: dict[str, Any]) -> tuple[str, str, tuple[int, int, int]]:
    verdict = str(fase.get("veredicto", "bien"))
    title = clean_text(str(fase.get("titulo", ""))).replace("✓", "").replace("✗", "").strip()
    return title, VERDICT_ICON.get(verdict, "•"), VERDICT_RGB.get(verdict, RGB["blanco"])


def _fit_font(text: str, size: int, width: float, extra: float = 0.0) -> ImageFont.FreeTypeFont:
    f = font(size)
    while size > 12 and f.getlength(text) + extra > width:
        size -= 1
        f = font(size)
    return f


def layout_freeze(
    w: int, h: int, landscape: bool, pt: PanelText
) -> tuple[Image.Image, tuple[float, float, float, float]]:
    """Draw the text panel(s) on a transparent layer and return it with the free area
    (x0, y0, x1, y1) where the surfer should be placed."""
    s = min(w, h)
    over = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    title, icon, vcol = _title_and_badge(pt.fase)
    explanation = clean_text(str(pt.fase.get("explicacion", "")))
    tip = clean_text(str(pt.fase.get("como_mejorar", "")))
    pad = 0.03 * s
    if landscape:
        pw = 0.34 * w
        x0 = w - pw
        inner = pw - 2 * pad
        d.rectangle((x0, 0, w, h), fill=(0, 0, 0, 175))
        y = pad
        fh = font(int(0.04 * s))
        d.text((x0 + pad, y), pt.header, font=fh, fill=(255, 255, 255, 255))
        y += 0.055 * s
        d.text(
            (x0 + pad, y),
            pt.right,
            font=font(int(0.028 * s), bold=False),
            fill=(200, 210, 215, 255),
        )
        y += 0.06 * s
        badge = int(0.03 * s)
        ft = _fit_font(title, int(0.055 * s), inner, 2.6 * badge)
        d.text((x0 + pad, y), title, font=ft, fill=(255, 255, 255, 255))
        bx = x0 + pad + ft.getlength(title) + 1.6 * badge
        by = y + ft.size * 0.6
        d.ellipse((bx - badge, by - badge, bx + badge, by + badge), fill=(*vcol, 255))
        d.text((bx, by), icon, font=font(int(badge * 1.4)), fill=(255, 255, 255, 255), anchor="mm")
        y += ft.size * 1.6
        for rel in (0.034, 0.03, 0.027, 0.024):
            fb, ftip = font(int(rel * s), bold=False), font(int(rel * s))
            lines = wrap(explanation, fb, inner, 12)
            tips = wrap("→ " + tip, ftip, inner, 6) if tip else []
            lh = rel * s * 1.35
            if y + (len(lines) + len(tips) + 0.6) * lh <= h - pad and "…" not in "".join(lines):
                break
        for ln in lines:
            d.text((x0 + pad, y), ln, font=fb, fill=(255, 255, 255, 255))
            y += lh
        y += 0.4 * lh
        for ln in tips:
            d.text((x0 + pad, y), ln, font=ftip, fill=(*RGB["amarillo"], 255))
            y += lh
        return over, (0.0, 0.0, x0, float(h))
    # Portrait: compact top band (header + title) and a bottom panel (explanation + tip).
    inner = w - 2 * pad
    fh = font(int(0.04 * s))
    badge = int(0.032 * s)
    ft = _fit_font(title, int(0.058 * s), inner - 0.5 * inner * 0, 2.6 * badge)
    top_h = pad + fh.size * 1.4 + ft.size * 1.45 + 0.5 * pad
    d.rectangle((0, 0, w, top_h), fill=(0, 0, 0, 165))
    d.text((pad, pad), pt.header, font=fh, fill=(255, 255, 255, 255))
    d.text(
        (w - pad, pad + fh.size * 0.55),
        pt.right,
        font=font(int(0.026 * s), bold=False),
        fill=(200, 210, 215, 255),
        anchor="rm",
    )
    ty = pad + fh.size * 1.4
    d.text((pad, ty), title, font=ft, fill=(255, 255, 255, 255))
    bx = pad + ft.getlength(title) + 1.6 * badge
    by = ty + ft.size * 0.6
    d.ellipse((bx - badge, by - badge, bx + badge, by + badge), fill=(*vcol, 255))
    d.text((bx, by), icon, font=font(int(badge * 1.4)), fill=(255, 255, 255, 255), anchor="mm")
    for rel in (0.034, 0.03, 0.027):
        fb, ftip = font(int(rel * s), bold=False), font(int(rel * s))
        lines = wrap(explanation, fb, inner, 6)
        tips = wrap("→ " + tip, ftip, inner, 3) if tip else []
        lh = rel * s * 1.35
        if len(lines) + len(tips) <= 7 and "…" not in "".join(lines):
            break
    bottom_h = (len(lines) + len(tips) + 0.4) * lh + 2 * pad
    by0 = h - bottom_h
    d.rectangle((0, by0, w, h), fill=(0, 0, 0, 170))
    y = by0 + pad
    for ln in lines:
        d.text((pad, y), ln, font=fb, fill=(255, 255, 255, 255))
        y += lh
    y += 0.4 * lh
    for ln in tips:
        d.text((pad, y), ln, font=ftip, fill=(*RGB["amarillo"], 255))
        y += lh
    return over, (0.0, float(top_h), float(w), float(by0))


def compose_freeze(
    img: Frame, overlay: Image.Image, labels: list[tuple[str, tuple[int, int], str]], short: int
) -> Frame:
    """Zoomed frame + drawings + text panel + element labels."""
    im = Image.alpha_composite(_rgba(img), overlay)
    d = ImageDraw.Draw(im)
    lf = font(int(0.028 * short))
    for raw, (lx, ly), col in labels:
        text = clean_text(raw)
        if not text:
            continue
        tw = lf.getlength(text)
        cx = min(max(float(lx), tw / 2 + 8), im.size[0] - tw / 2 - 8)
        cy = max(float(ly), 0.04 * short)
        d.rounded_rectangle(
            (cx - tw / 2 - 8, cy - 0.022 * short, cx + tw / 2 + 8, cy + 0.022 * short),
            radius=8,
            fill=(0, 0, 0, 200),
        )
        d.text((cx, cy), text, font=lf, fill=(*RGB.get(col, RGB["blanco"]), 255), anchor="mm")
    return _bgr_array(im)


def end_card(img: Frame, title: str, analysis: dict[str, Any]) -> Frame:
    """Summary card: strengths, the key to improve, an exercise (sized by the short side)."""
    blurred = cv2.GaussianBlur(img, (0, 0), 9)
    im = _rgba(np.asarray(blurred * 0.3, dtype=np.uint8))
    w, h = im.size
    s = min(w, h)
    d = ImageDraw.Draw(im)
    r = analysis.get("resumen", {})
    width = min(w * 0.86, 1.25 * s)
    left = (w - width) / 2
    body = font(int(0.034 * s), bold=False)
    head = font(int(0.038 * s))
    lh = int(0.034 * s * 1.4)
    blocks: list[tuple[str, tuple[int, int, int], list[str]]] = []
    if r.get("resultado_texto"):  # R6: the outcome comes first
        col = {"completada": RGB["verde"], "caida": RGB["rojo"]}.get(
            str(r.get("resultado")), (200, 200, 200)
        )
        blocks.append(
            ("RESULTADO", col, wrap(clean_text(str(r["resultado_texto"])), body, width, 2))
        )
    good = [f"✓ {clean_text(str(x))}" for x in r.get("lo_que_haces_bien", [])]
    if good:
        blocks.append(
            (
                "LO QUE HACES BIEN",
                RGB["verde"],
                [ln for g in good for ln in wrap(g, body, width, 2)],
            )
        )
    if r.get("clave_para_mejorar"):
        blocks.append(
            (
                "CLAVE PARA MEJORAR",
                RGB["amarillo"],
                wrap(clean_text(str(r["clave_para_mejorar"])), body, width, 4),
            )
        )
    if r.get("ejercicio_proxima_sesion"):
        blocks.append(
            (
                "PRÓXIMA SESIÓN",
                (120, 190, 255),
                wrap(clean_text(str(r["ejercicio_proxima_sesion"])), body, width, 3),
            )
        )
    tf = font(int(0.055 * s))
    total = int(0.055 * s * 1.6) + sum(
        int(0.038 * s * 1.7) + len(b[2]) * lh + int(0.025 * s) for b in blocks
    )
    y = max(0.04 * s, (h - total) / 2)
    d.text((w / 2, y), title, font=tf, fill=(255, 255, 255, 255), anchor="mt")
    y += int(0.055 * s * 1.6)
    for name, col, lines in blocks:
        d.text((left, y), name, font=head, fill=(*col, 255))
        y += int(0.038 * s * 1.7)
        for ln in lines:
            d.text((left, y), ln, font=body, fill=(255, 255, 255, 255))
            y += lh
        y += int(0.025 * s)
    return _bgr_array(im)


# --------------------------------------------------------------------------- render


@dataclass
class CoachRender:
    """C4 outputs."""

    video: Path
    gif: Path | None = None
    debug: list[Path] = field(default_factory=list)


def _names(cfg: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    tc = cfg["templates"]
    return dict(tc["phase_names"]), dict(tc["maneuver_names"])


def _right_label(seq: Sequence, analysis: dict[str, Any], man_names: dict[str, str]) -> str:
    side = analysis["clip"].get("lado", "desconocido")
    name = man_names.get(analysis["clip"]["maniobra"], seq.maniobra).upper()
    return name if side == "desconocido" else f"{name} · {side.upper()}"


def render_coach_video(
    info: VideoInfo,
    out_dir: Path,
    cfg: dict[str, Any],
    main: MainTrack,
    pose: PoseResult | None,
    phases: PhaseResult,
    analyses: list[dict[str, Any]],
) -> CoachRender:
    """Write ``coach.mp4`` (+ ``coach.gif``): the whole clip at normal speed, pausing at
    every phase keyframe with a smooth zoom on the surfer, the drawings and the text."""
    rc = cfg["render"]
    fps = info.fps or 25.0
    canvas = make_canvas(info, main, cfg)
    short = canvas.short
    phase_names, man_names = _names(cfg)
    debug_dir = out_dir / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    for old in debug_dir.glob("coach_*.png"):
        old.unlink()

    freezes: dict[int, list[tuple[Sequence, Phase, dict[str, Any], dict[str, Any]]]] = {}
    ends: dict[int, list[tuple[Sequence, dict[str, Any]]]] = {}
    for seq, analysis in zip(phases.sequences, analyses, strict=True):
        entries = {int(f["numero"]): f for f in analysis["fases"]}
        for p in seq.phases:
            fase = entries.get(p.numero)
            if fase is None:
                continue
            kf = int(fase.get("fotograma_clave", p.keyframe))
            kf = kf if main.start <= kf <= main.end else p.keyframe
            freezes.setdefault(kf, []).append((seq, p, fase, analysis))
        ends.setdefault(min(seq.end, main.end), []).append((seq, analysis))

    res = CoachRender(out_dir / "coach.mp4")
    writer = open_writer(res.video, fps, (canvas.out_w, canvas.out_h))
    gif_w = int(rc["gif_width_px"])
    gif_h = round(canvas.out_h * gif_w / canvas.out_w)
    gif_step = max(1, round(fps / float(rc["gif_fps"])))
    gif_frames: list[tuple[Image.Image, int]] = []
    tick = [0]

    def emit(img: Frame, gif_ms: int | None = None) -> None:
        """Write one video frame; every ``gif_step``-th (or a held frame) also to the GIF."""
        writer.write(img)
        if gif_ms is not None or tick[0] % gif_step == 0:
            small = cv2.resize(img, (gif_w, gif_h), interpolation=cv2.INTER_AREA)
            ms = gif_ms if gif_ms is not None else round(1000 * gif_step / fps)
            gif_frames.append((Image.fromarray(small[..., ::-1]).quantize(colors=128), ms))
        tick[0] += 1

    n_zoom = max(1, round(float(rc["zoom_s"]) * fps))
    n_hold = max(1, round(float(rc["freeze_s"]) * fps))
    n_end = max(1, round(float(rc["end_card_s"]) * fps))
    fill = float(rc["freeze_fill"])
    try:
        for idx, frame in enumerate(iter_frames(info.path)):
            base_win = canvas.base(idx)
            base = base_win.image(frame)
            current = next(
                ((s, p) for s in phases.sequences for p in s.phases if p.start <= idx <= p.end),
                None,
            )
            if current is not None:
                s, p = current
                label = f"{p.numero} · {phase_names.get(p.nombre, p.nombre).upper()}"
                emit(
                    phase_pill(
                        base, label, _right_label(s, analyses[s.index - 1], man_names), short
                    )
                )
            else:
                emit(base)
            for s, p, fase, a in freezes.get(idx, []):
                k = idx - main.start
                header = f"{p.numero} · {phase_names.get(p.nombre, p.nombre).upper()}"
                overlay, free = layout_freeze(
                    canvas.out_w,
                    canvas.out_h,
                    canvas.landscape,
                    PanelText(header, _right_label(s, a, man_names), fase),
                )
                zoom = zoom_window(base_win, main, k, info, free, fill)
                for i in range(1, n_zoom + 1):  # smooth zoom in on the still frame
                    emit(lerp_window(base_win, zoom, i / n_zoom).image(frame))
                img = zoom.image(frame)
                labels: list[tuple[str, tuple[int, int], str]] = []
                if pose is not None:
                    labels = draw_elements(
                        img,
                        list(fase.get("dibujar", [])),
                        pose.keypoints[k],
                        pose.stance.label,
                        float(main.size[k, 1]),
                        zoom,
                    )
                frozen = compose_freeze(img, overlay, labels, short)
                writer_hold = n_hold
                emit(frozen, round(1000 * float(rc["freeze_s"])))
                for _ in range(writer_hold - 1):
                    writer.write(frozen)
                for i in range(n_zoom - 1, -1, -1):  # and back out
                    emit(lerp_window(base_win, zoom, i / n_zoom).image(frame))
                dbg = debug_dir / f"coach_{s.index:02d}_{p.numero}_{p.nombre}.png"
                cv2.imwrite(str(dbg), frozen)
                res.debug.append(dbg)
            for s, a in ends.get(idx, []):
                card = end_card(base, _right_label(s, a, man_names), a)
                emit(card, round(1000 * float(rc["end_card_s"])))
                for _ in range(n_end - 1):
                    writer.write(card)
                dbg = debug_dir / f"coach_{s.index:02d}_resumen.png"
                cv2.imwrite(str(dbg), card)
                res.debug.append(dbg)
    finally:
        writer.release()
    if gif_frames:
        res.gif = out_dir / "coach.gif"
        imgs = [g for g, _ in gif_frames]
        imgs[0].save(
            res.gif,
            save_all=True,
            append_images=imgs[1:],
            duration=[ms for _, ms in gif_frames],
            loop=0,
            optimize=True,
        )
    return res
