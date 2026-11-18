"""C4: annotated "video-analysis" render (``coach.mp4`` + a short ``coach.gif``).

The ride plays normally with a small phase banner; at each phase keyframe the video
freezes for ``render.freeze_s`` seconds and shows what the analysis (template or VLM,
schema ``config/schemas/analisis.schema.json``) asks for:

- drawings anchored to that frame's keypoints: ``circulo`` on a body part,
  ``flecha_rotacion`` (arc or straight arrow), ``linea_gravedad`` (hips → feet),
  ``esqueleto``, ``resaltar_tabla`` (board line from the feet), ``texto``;
- colours: green = good, red = to improve / error, yellow = indication;
- top banner "1 · COMPRESIÓN", a big headline with a ✓ / ✗ badge and a one or two line
  explanation plus the tip at the bottom.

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


@dataclass
class View:
    """Frame → output mapping: optional 9:16 crop that follows the surfer, then scale."""

    x0: FloatArray  # per ride frame crop origin (frame px)
    crop_w: int
    crop_h: int
    scale: float
    out_w: int
    out_h: int

    def to_out(self, k: int, pts: FloatArray) -> FloatArray:
        """Map (N, 2) frame points of ride frame ``k`` to output pixels."""
        out = np.asarray(pts, dtype=np.float64).copy()
        out[..., 0] = (out[..., 0] - self.x0[k]) * self.scale
        out[..., 1] = out[..., 1] * self.scale
        return out

    def image(self, frame: Frame, k: int) -> Frame:
        """Crop + resize ``frame`` (ride frame ``k``)."""
        x0 = round(self.x0[k])
        crop = frame[: self.crop_h, x0 : x0 + self.crop_w]
        interp = cv2.INTER_AREA if self.scale < 1 else cv2.INTER_LINEAR
        return np.asarray(
            cv2.resize(crop, (self.out_w, self.out_h), interpolation=interp), np.uint8
        )


@dataclass(frozen=True)
class Window:
    """One frame's mapping: crop origin (x0, y0) in frame px, scale, output size."""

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
        """Crop + resize with an affine warp (sub-pixel, edge-replicated)."""
        m = np.array(
            [[self.scale, 0.0, -self.scale * self.x0], [0.0, self.scale, -self.scale * self.y0]]
        )
        out = cv2.warpAffine(
            frame,
            m,
            (self.out_w, self.out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return np.asarray(out, dtype=np.uint8)


def window_at(view: View, k: int) -> Window:
    """The normal (un-zoomed) window of ride frame ``k``."""
    return Window(float(view.x0[k]), 0.0, view.scale, view.out_w, view.out_h)


def zoom_at(view: View, main: MainTrack, k: int, info: VideoInfo, context: float) -> Window:
    """A window with the output's aspect ratio, ``context`` box heights tall, on the surfer."""
    if context <= 0:
        return window_at(view, k)
    aspect = view.out_w / view.out_h
    h = min(context * float(main.size[k, 1]), float(view.crop_h))
    w = h * aspect
    if w > info.width:
        w, h = float(info.width), info.width / aspect
    cx, cy = (float(v) for v in main.center[k])
    x0 = min(max(cx - w / 2, 0.0), info.width - w)
    y0 = min(max(cy - h / 2, 0.0), info.height - h)
    return Window(x0, y0, view.out_w / w, view.out_w, view.out_h)


def make_view(info: VideoInfo, main: MainTrack, cfg: dict[str, Any]) -> View:
    """Original framing, or a 9:16 window following the surfer (``render.format: vertical``)."""
    rc = cfg["render"]
    n = len(main.frames)
    crop_w, crop_h = info.width, info.height
    x0 = np.zeros(n)
    if str(rc.get("format", "original")) == "vertical" and info.width / info.height > 9 / 16:
        crop_w = round(info.height * 9 / 16)
        x0 = np.clip(main.center[:, 0] - crop_w / 2, 0, info.width - crop_w)
    out_w = int(rc["width_px"]) // 2 * 2
    scale = out_w / crop_w
    out_h = round(crop_h * scale) // 2 * 2
    return View(x0, crop_w, crop_h, scale, out_w, out_h)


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


def phase_banner(img: Frame, left: str, right: str) -> Frame:
    """Small top banner during normal playback."""
    im = _rgba(img)
    w, _h = im.size
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    bar = int(0.06 * w) + 10
    d.rectangle((0, 0, w, bar), fill=(0, 0, 0, 140))
    f = font(int(bar * 0.5))
    d.text((12, bar / 2), left, font=f, fill=(255, 255, 255, 255), anchor="lm")
    d.text(
        (w - 12, bar / 2),
        right,
        font=font(int(bar * 0.4), bold=False),
        fill=(220, 225, 230, 255),
        anchor="rm",
    )
    return _bgr_array(Image.alpha_composite(im, over))


def freeze_layers(
    img: Frame,
    header: str,
    right: str,
    fase: dict[str, Any],
    labels: list[tuple[str, tuple[int, int], str]],
) -> Frame:
    """Banner, headline with verdict badge, explanation + tip, and element labels."""
    im = _rgba(img)
    w, h = im.size
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    bar = int(0.07 * w) + 12
    d.rectangle((0, 0, w, bar), fill=(0, 0, 0, 170))
    d.text(
        (14, bar / 2), header, font=font(int(bar * 0.52)), fill=(255, 255, 255, 255), anchor="lm"
    )
    d.text(
        (w - 14, bar / 2),
        right,
        font=font(int(bar * 0.38), bold=False),
        fill=(220, 225, 230, 255),
        anchor="rm",
    )
    # Headline + badge.
    verdict = str(fase.get("veredicto", "bien"))
    vcol = VERDICT_RGB.get(verdict, RGB["blanco"])
    title = clean_text(str(fase.get("titulo", ""))).replace("✓", "").replace("✗", "").strip()
    size = int(0.075 * w)
    tf = font(size)
    while size > 14 and tf.getlength(title) + 2 * int(size * 0.62) + 18 + 28 > 0.94 * w:
        size -= 2
        tf = font(size)
    tw = tf.getlength(title)
    badge = int(size * 0.62)
    total = tw + 2 * badge + 18
    x0, y0 = (w - total) / 2, bar + 0.02 * w
    th = int(size * 1.35)
    d.rounded_rectangle((x0 - 14, y0, x0 + total + 14, y0 + th), radius=12, fill=(0, 0, 0, 165))
    d.text((x0, y0 + th / 2), title, font=tf, fill=(255, 255, 255, 255), anchor="lm")
    bx = x0 + tw + 18 + badge
    d.ellipse((bx - badge, y0 + th / 2 - badge, bx + badge, y0 + th / 2 + badge), fill=(*vcol, 255))
    d.text(
        (bx, y0 + th / 2),
        VERDICT_ICON.get(verdict, "•"),
        font=font(int(badge * 1.4)),
        fill=(255, 255, 255, 255),
        anchor="mm",
    )
    # Explanation + tip.
    width = w * 0.9
    explanation = clean_text(str(fase.get("explicacion", "")))
    tip = clean_text(str(fase.get("como_mejorar", "")))
    for rel in (0.036, 0.032, 0.029):  # shrink the text until it fits in a few lines
        ef, tipf = font(int(rel * w), bold=False), font(int(rel * w))
        lines = wrap(explanation, ef, width, 7)
        tip_lines = wrap("→ " + tip, tipf, width, 3) if tip else []
        if len(lines) + len(tip_lines) <= 8 and "…" not in "".join(lines):
            break
    lh = int(rel * w * 1.35)
    panel = (len(lines) + len(tip_lines)) * lh + int(0.05 * w)
    d.rectangle((0, h - panel, w, h), fill=(0, 0, 0, 175))
    y = h - panel + int(0.025 * w)
    for ln in lines:
        d.text((w * 0.05, y), ln, font=ef, fill=(255, 255, 255, 255))
        y += lh
    for ln in tip_lines:
        d.text((w * 0.05, y), ln, font=tipf, fill=(*RGB["amarillo"], 255))
        y += lh
    for raw, (lx, ly), col in labels:
        text = clean_text(raw)
        if not text:
            continue
        lf = font(int(0.032 * w))
        tw2 = lf.getlength(text)
        cx = min(max(float(lx), tw2 / 2 + 8), w - tw2 / 2 - 8)
        cy = max(float(ly), bar + th + 0.05 * w)
        box = (cx - tw2 / 2 - 8, cy - 0.025 * w, cx + tw2 / 2 + 8, cy + 0.025 * w)
        d.rounded_rectangle(box, radius=8, fill=(0, 0, 0, 170))
        d.text((cx, cy), text, font=lf, fill=(*RGB.get(col, RGB["blanco"]), 255), anchor="mm")
    return _bgr_array(Image.alpha_composite(im, over))


def end_card(img: Frame, title: str, analysis: dict[str, Any]) -> Frame:
    """Summary card: strengths, the key to improve, an exercise."""
    blurred = cv2.GaussianBlur(img, (0, 0), 9)
    base = np.asarray(blurred * 0.3, dtype=np.uint8)
    im = _rgba(base)
    w, h = im.size
    d = ImageDraw.Draw(im)
    r = analysis.get("resumen", {})
    pad = w * 0.07
    width = w - 2 * pad
    body = font(int(0.04 * w), bold=False)
    head = font(int(0.045 * w))
    lh = int(0.04 * w * 1.4)
    blocks: list[tuple[str, tuple[int, int, int], list[str]]] = []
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
                wrap(clean_text(str(r["clave_para_mejorar"])), body, width, 5),
            )
        )
    if r.get("ejercicio_proxima_sesion"):
        blocks.append(
            (
                "PRÓXIMA SESIÓN",
                (120, 190, 255),
                wrap(clean_text(str(r["ejercicio_proxima_sesion"])), body, width, 4),
            )
        )
    tf = font(int(0.07 * w))
    total = int(0.07 * w * 1.6) + sum(
        int(0.045 * w * 1.8) + len(b[2]) * lh + int(0.03 * w) for b in blocks
    )
    y = max(pad, (h - total) / 2)
    d.text((w / 2, y), title, font=tf, fill=(255, 255, 255, 255), anchor="mt")
    y += int(0.07 * w * 1.6)
    for name, col, lines in blocks:
        d.text((pad, y), name, font=head, fill=(*col, 255))
        y += int(0.045 * w * 1.8)
        for ln in lines:
            d.text((pad, y), ln, font=body, fill=(255, 255, 255, 255))
            y += lh
        y += int(0.03 * w)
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
    """Write ``coach.mp4`` (+ ``coach.gif``) and one debug PNG per frozen phase."""
    rc = cfg["render"]
    fps = info.fps or 25.0
    view = make_view(info, main, cfg)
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
    writer = open_writer(res.video, fps, (view.out_w, view.out_h))
    gif_w = int(rc["gif_width_px"])
    gif_h = round(view.out_h * gif_w / view.out_w)
    gif_step = max(1, round(fps / float(rc["gif_fps"])))
    gif_frames: list[tuple[Image.Image, int]] = []

    def gif_add(img: Frame, ms: int) -> None:
        small = cv2.resize(img, (gif_w, gif_h), interpolation=cv2.INTER_AREA)
        gif_frames.append((Image.fromarray(small[..., ::-1]).quantize(colors=128), ms))

    n_freeze = max(1, round(float(rc["freeze_s"]) * fps))
    n_end = max(1, round(float(rc["end_card_s"]) * fps))
    try:
        for idx, frame in enumerate(iter_frames(info.path)):
            if idx < main.start:
                continue
            if idx > main.end:
                break
            k = idx - main.start
            base = view.image(frame, k)
            current = next(
                ((s, p) for s in phases.sequences for p in s.phases if p.start <= idx <= p.end),
                None,
            )
            shown = base
            if current is not None:
                s, p = current
                a = analyses[s.index - 1]
                shown = phase_banner(
                    base,
                    f"{p.numero} · {phase_names.get(p.nombre, p.nombre).upper()}",
                    _right_label(s, a, man_names),
                )
            writer.write(shown)
            if (idx - main.start) % gif_step == 0:
                gif_add(shown, round(1000 * gif_step / fps))
            for s, p, fase, a in freezes.get(idx, []):
                win = zoom_at(view, main, k, info, float(rc.get("freeze_zoom", 0.0)))
                img = win.image(frame)
                labels: list[tuple[str, tuple[int, int], str]] = []
                if pose is not None:
                    labels = draw_elements(
                        img,
                        list(fase.get("dibujar", [])),
                        pose.keypoints[k],
                        pose.stance.label,
                        float(main.size[k, 1]),
                        win,
                    )
                header = f"{p.numero} · {phase_names.get(p.nombre, p.nombre).upper()}"
                frozen = freeze_layers(img, header, _right_label(s, a, man_names), fase, labels)
                for _ in range(n_freeze):
                    writer.write(frozen)
                gif_add(frozen, round(1000 * float(rc["freeze_s"])))
                dbg = debug_dir / f"coach_{s.index:02d}_{p.numero}_{p.nombre}.png"
                cv2.imwrite(str(dbg), frozen)
                res.debug.append(dbg)
            for s, a in ends.get(idx, []):
                card = end_card(base, _right_label(s, a, man_names), a)
                for _ in range(n_end):
                    writer.write(card)
                gif_add(card, round(1000 * float(rc["end_card_s"])))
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
