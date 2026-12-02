"""Measure a wave-detection method against the hand-drawn polygons (stage 1).

    uv run python eval/evaluar.py [--anotacion data/labels/anotacion_ola_Axier.json] \\
        [--lineas data/labels/ola_dibujada_Axier.csv] [--metodo base] [--out out/eval_ola]

Classes, all of the wave being surfed: **ola** (face and foam), **cara** (its unbroken
face), **espuma** (its foam / breaking lip); **resto** is everything else (sky, flat sea,
other waves and their foam). Truth comes from polygons
(``scripts/anotar_ola.py``: cara and espuma; ola = their union) and/or from crest and base
lines (``scripts/dibujar_ola.py``: ola = the band between them; clips matched by the
``alias`` of ``eval/conjunto.json``). For every annotated frame: IoU per class present in
the truth (polygons rasterised at the video size; espuma drawn over cara). Temporal
stability: mean IoU between the method's masks of consecutive frames over each whole
clip (1 = no flicker). Time per frame. Writes
``<out>/<metodo>/resultados.json``, comparison images (truth | method) and one overlay
video per clip, and prints a row for ``eval/RESULTADOS.md``. Outputs of third-party clips
are internal only (CLAUDE.md). No API calls.

A method is a function ``(frame_bgr, ctx) -> (cara, espuma)`` of boolean masks at the
frame size; ``ctx`` keeps state between frames of one clip (for methods that propagate).
Register it in ``METODOS``.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from surfread.config import load_config, resolve_repo_path
from surfread.video import open_writer
from surfread.wave import face_mask, whitewater_mask
from surfread.wavecam import Horizon, HorizonTracker, surfed_wave

Mask = npt.NDArray[np.bool_]
Frame = npt.NDArray[np.uint8]
Metodo = Callable[[Frame, dict[str, Any]], tuple[Mask, Mask]]
CLASES = ("ola", "cara", "espuma", "resto")


# --------------------------------------------------------------------------- methods


def metodo_base(frame: Frame, ctx: dict[str, Any]) -> tuple[Mask, Mask]:
    """Line base: colour only, as the pipeline does today (``surfread.wave``): cara = the
    largest green/teal blob, espuma = bright unsaturated pixels (every wave's)."""
    cfg = ctx.setdefault("cfg", load_config("wave"))
    h, w = frame.shape[:2]
    ww = int(cfg["work_width_px"])
    small = cv2.resize(frame, (ww, round(h * ww / w)), interpolation=cv2.INTER_AREA)
    hsv = np.asarray(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), np.uint8)

    def up(m: Mask) -> Mask:
        return np.asarray(
            cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        )

    return up(face_mask(hsv, cfg)), up(whitewater_mask(hsv, cfg))


def _work(frame: Frame, width: int) -> tuple[Frame, float]:
    h, w = frame.shape[:2]
    s = width / w
    return np.asarray(
        cv2.resize(frame, (width, round(h * s)), interpolation=cv2.INTER_AREA), np.uint8
    ), s


def _horizon_sky(frame: Frame, ctx: dict[str, Any]) -> Mask | None:
    """Stage 2: sky above the horizon at the frame size (None without a horizon)."""
    cam = ctx.setdefault("cam", load_config("wavecam"))
    small, s = _work(frame, 640)
    tracker = ctx.setdefault("hz", HorizonTracker(cam, float(ctx.get("fps", 25.0))))
    hz = tracker.step(
        np.asarray(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), np.uint8),
        np.asarray(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), np.uint8),
    )
    if hz is None:
        return None
    h, w = frame.shape[:2]
    return Horizon(hz.y0 / s, hz.slope).sky(h, w)


def metodo_cielo(frame: Frame, ctx: dict[str, Any]) -> tuple[Mask, Mask]:
    """Stage 2a: the line base, nothing above the horizon (sky is never wave)."""
    cara, espuma = metodo_base(frame, ctx)
    sky = _horizon_sky(frame, ctx)
    if sky is not None:
        cara, espuma = cara & ~sky, espuma & ~sky
    return cara, espuma


def metodo_franja(frame: Frame, ctx: dict[str, Any]) -> tuple[Mask, Mask]:
    """Stage 3: the surfed wave as a band around the surfer (+ its foam), sky removed;
    without a surfer box, stage 2a."""
    box = ctx.get("track", {}).get(ctx.get("k", -1))
    if box is None:
        return metodo_cielo(frame, ctx)
    cfg = ctx.setdefault("cfg", load_config("wave"))
    cam = ctx.setdefault("cam", load_config("wavecam"))
    small, s = _work(frame, int(cfg["work_width_px"]))
    sky = _horizon_sky(frame, ctx)
    h, w = frame.shape[:2]
    skys = None if sky is None else np.asarray(
        cv2.resize(sky.astype(np.uint8), (small.shape[1], small.shape[0]),
                   interpolation=cv2.INTER_NEAREST) > 0)  # fmt: skip
    res = surfed_wave(small, (box[0] * s, box[1] * s, box[2] * s, box[3] * s), skys, cfg, cam)
    if res is None:
        return metodo_cielo(frame, ctx)

    def up(m: Mask) -> Mask:
        return np.asarray(
            cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        )

    return up(res[0]), up(res[1])


def metodo_lineas_sam(frame: Frame, ctx: dict[str, Any]) -> tuple[Mask, Mask]:
    """Stage 5 + SAM 2 (optional, slow): the wave is the stage 5 band; its foam comes from
    SAM 2 prompted with the stage 5 masks and propagated (``surfread.wavesam``), restarted
    when its foam drifts away from the colour foam. Clipping SAM's foam to the band and
    adding it to the colour foam were measured and dropped (espuma 0.55 and 0.62 vs 0.64)."""
    from surfread.sam import Sam2Video
    from surfread.wavesam import SurferGuidedSam

    cara, espuma = metodo_lineas(frame, ctx)
    guide = ctx.get("sam")
    if guide is None:
        guide = ctx["sam"] = SurferGuidedSam(Sam2Video(), ctx["cam"])
    sky = _horizon_sky(frame, ctx)
    rgb = np.asarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), np.uint8)
    res = guide.step(rgb, sky, (cara, espuma))
    ctx["restarts"] = guide.restarts
    return (cara, espuma) if res is None else (cara | espuma, res[1])


def _frames(video: str) -> Any:
    cap = cv2.VideoCapture(video)
    try:
        while True:
            ok, raw = cap.read()
            if not ok:
                return
            yield np.asarray(raw, np.uint8)
    finally:
        cap.release()


def _clip_lines(ctx: dict[str, Any]) -> Sequence[tuple[float, float] | None]:
    """Stage 5 pre-pass: crest / base rows (work size) for every frame of the clip; from
    CLIPSeg when the colour cues fail (``waveclip.needs_clipseg``)."""
    from surfread.track import frame_hist, shot_starts, water_fraction
    from surfread.waveclip import clip_lines, needs_clipseg
    from surfread.wavelines import is_blank, row_profile, wave_lines

    cfg = ctx.setdefault("cfg", load_config("wave"))
    cam = ctx.setdefault("cam", load_config("wavecam"))
    tcfg = load_config("tracking")
    sel, shots_cfg = tcfg["selection"], tcfg["shots"]
    profiles: list[Any] = []
    boxes: list[Any] = []
    water: list[float] = []
    blank: list[bool] = []
    cut_dist: list[float] = []
    prev_hist = None
    size = (int(cfg["work_width_px"]), 0)
    for k, frame in enumerate(_frames(str(ctx["video"]))):
        small, s = _work(frame, int(cfg["work_width_px"]))
        size = (small.shape[1], small.shape[0])
        box = ctx["track"].get(k)
        boxes.append(None if box is None else (box[0] * s, box[1] * s, box[2] * s, box[3] * s))
        if box is not None and k % 5 == 0:  # the surfer's water fraction, as tracking does
            water.append(water_fraction(frame, box, sel))
        gray = np.asarray(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), np.uint8)
        profiles.append(row_profile(gray))
        blank.append(is_blank(gray, cam))
        hist = frame_hist(frame, shots_cfg)
        cut_dist.append(
            0.0 if prev_hist is None
            else float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
        )  # fmt: skip
        prev_hist = hist
    cuts = shot_starts(cut_dist, float(cam["vacio"]["cut_threshold"]))
    fps = float(ctx.get("fps", 25.0))
    surfer_water = float(np.median(water)) if water else None
    if not needs_clipseg(surfer_water, cam):
        depth = None
        if bool(cam["profundidad"]["enabled"]):
            from surfread.wavedepth import depth_rows

            depth = depth_rows(_frames(str(ctx["video"])), size, cam)
        seg: list[Any] | None = None
        lc = cam["lineas"]
        weights = resolve_repo_path(str(cam["segmentador"]["weights"]))
        if float(lc.get("seg_base_mix", 0.0)) and weights.is_file():
            from surfread.wavelines import tilted_frames
            from surfread.waveseg import WaveSegmenter, top_tilt

            backend = str(cam["segmentador"].get("backend", "dinov2"))
            if "seg" not in ctx:
                if backend.startswith("segformer"):
                    # Reviewers' control: the same line tracker on a standard segmenter.
                    import sys

                    sys.path.insert(0, str(Path(__file__).resolve().parent))
                    from entrenar_segformer import SegFormerWave

                    ctx["seg"] = SegFormerWave(caja=backend == "segformer_caja")
                else:
                    ctx["seg"] = WaveSegmenter(cam)
            model = ctx["seg"]
            seg = []
            tilts: list[float] = []
            for k, frame in enumerate(_frames(str(ctx["video"]))):
                box = ctx["track"].get(k)
                if k % 2:
                    seg.append(None)
                    tilts.append(float("nan"))
                    continue
                p = model.probs(frame, box, size)
                seg.append(np.asarray(1.0 - p[0], np.float64).mean(axis=1))  # P(wave) per row
                tilts.append(top_tilt(p.argmax(axis=0) > 0))
            ctx["inclinada"] = tilted_frames(tilts, fps, cam, cuts)
        return wave_lines(profiles, boxes, fps, size[1], cam, depth, seg, cuts, blank)
    lines, ctx["clip_foam"] = clip_lines(_frames(str(ctx["video"])), size, fps, cam)
    return [None if b else line for line, b in zip(lines, blank, strict=True)]


def metodo_lineas(frame: Frame, ctx: dict[str, Any]) -> tuple[Mask, Mask]:
    """Stage 5: the wave between the crest and base lines followed through the clip, wave
    first (``surfread.wavelines``), its foam inside them, sky removed."""
    from surfread.wavelines import lines_wave

    if "lineas" not in ctx:
        ctx["lineas"] = _clip_lines(ctx)
    k = ctx.get("k", -1)
    if not 0 <= k < len(ctx["lineas"]):
        return metodo_cielo(frame, ctx)
    cfg = ctx["cfg"]
    cam = ctx["cam"]
    small, _s = _work(frame, int(cfg["work_width_px"]))
    sky = _horizon_sky(frame, ctx)
    h, w = frame.shape[:2]
    skys = None if sky is None else np.asarray(
        cv2.resize(sky.astype(np.uint8), (small.shape[1], small.shape[0]),
                   interpolation=cv2.INTER_NEAREST) > 0)  # fmt: skip
    from surfread.waveclip import nearest

    def up(m: Mask) -> Mask:
        return np.asarray(
            cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        )

    line = ctx["lineas"][k]
    if line is None:  # a blank frame (black, fade, title card): no wave
        return np.zeros((h, w), bool), np.zeros((h, w), bool)
    inclinada = ctx.get("inclinada")
    if inclinada and inclinada[k]:  # diagonal wave: the segmenter's own shape, tidied
        from surfread.wavelines import tidy_shape

        box = ctx["track"].get(k)
        sb = None if box is None else tuple(c * _s for c in box)
        raw_cara, raw_espuma = ctx["seg"](small, sb)
        cara, espuma = tidy_shape(small, raw_cara, raw_espuma, cfg, cam)
        if skys is not None:
            cara, espuma = cara & ~skys, espuma & ~skys
        return up(cara), up(espuma)
    extra = nearest(ctx.get("clip_foam", {}), k)  # CLIPSeg's foam when the colour fails
    cara, espuma = lines_wave(small, line, skys, cfg, cam, extra)
    return up(cara), up(espuma)


def metodo_segmentador(frame: Frame, ctx: dict[str, Any]) -> tuple[Mask, Mask]:
    """Stage 6: the learned segmenter (DINOv2-small + head trained on pseudo-labels), per
    frame, with the surfer's box; sky removed."""
    from surfread.waveseg import WaveSegmenter

    cam = ctx.setdefault("cam", load_config("wavecam"))
    seg = ctx.get("seg")
    if seg is None:
        seg = ctx["seg"] = WaveSegmenter(cam)
    box = ctx.get("track", {}).get(ctx.get("k", -1))
    cara, espuma = seg(frame, box)
    sky = _horizon_sky(frame, ctx)
    if sky is not None:
        cara, espuma = cara & ~sky, espuma & ~sky
    return cara, espuma


def _segformer(frame: Frame, ctx: dict[str, Any], caja: bool) -> tuple[Mask, Mask]:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from entrenar_segformer import SegFormerWave

    seg = ctx.get("segformer")
    if seg is None:
        seg = ctx["segformer"] = SegFormerWave(caja)
    box = ctx.get("track", {}).get(ctx.get("k", -1)) if caja else None
    cara, espuma = seg(frame, box)
    sky = _horizon_sky(frame, ctx)
    if sky is not None:
        cara, espuma = cara & ~sky, espuma & ~sky
    return cara, espuma


def metodo_segformer(frame: Frame, ctx: dict[str, Any]) -> tuple[Mask, Mask]:
    """Standard baseline: SegFormer-B0 fine-tuned on the same pseudo-labels, RGB only
    (``eval/entrenar_segformer.py``), per frame; sky removed."""
    return _segformer(frame, ctx, caja=False)


def metodo_segformer_caja(frame: Frame, ctx: dict[str, Any]) -> tuple[Mask, Mask]:
    """SegFormer-B0 with the surfer-box heat map as a 4th channel (``--caja``)."""
    return _segformer(frame, ctx, caja=True)


def metodo_clipseg(frame: Frame, ctx: dict[str, Any]) -> tuple[Mask, Mask]:
    """Zero-shot baseline: per frame, the band CLIPSeg calls "a wave" and the foam it calls
    "white foam of a breaking wave" (no surfer, no tracking); sky removed."""
    from surfread.waveclip import ClipSegWave, rows_of
    from surfread.wavelines import prob_band

    cam = ctx.setdefault("cam", load_config("wavecam"))
    model = ctx.get("clipseg")
    if model is None:
        model = ctx["clipseg"] = ClipSegWave(cam)
    h, w = frame.shape[:2]
    wave, foam = model.maps(frame, h, w)
    band = prob_band(rows_of(wave), float(cam["clipseg"]["threshold"]))
    ola = np.zeros((h, w), bool)
    if band is not None:
        ola[int(band[0]) : int(band[1]) + 1] = True
    espuma = ola & (foam > float(cam["clipseg"]["foam_threshold"]))
    sky = _horizon_sky(frame, ctx)
    if sky is not None:
        ola, espuma = ola & ~sky, espuma & ~sky
    return ola & ~espuma, espuma


METODOS: dict[str, Metodo] = {
    "base": metodo_base,
    "cielo": metodo_cielo,
    "franja": metodo_franja,
    "lineas_sam": metodo_lineas_sam,
    "lineas": metodo_lineas,
    "segmentador": metodo_segmentador,
    "clipseg": metodo_clipseg,
    "segformer": metodo_segformer,
    "segformer_caja": metodo_segformer_caja,
}


# --------------------------------------------------------------------------- truth & metrics


def truth_masks(polys: list[dict[str, Any]], h: int, w: int) -> dict[str, Mask]:
    """Rasterised classes; espuma is drawn over cara, resto is the rest, ola = cara | espuma."""
    lab = np.zeros((h, w), np.uint8)  # 0 resto, 1 cara, 2 espuma
    for clase, val in (("cara", 1), ("espuma", 2)):
        for p in polys:
            if p["clase"] == clase and len(p["puntos"]) >= 3:
                cv2.fillPoly(lab, [np.array(p["puntos"], np.int32)], val)
    return {"ola": lab > 0, "cara": lab == 1, "espuma": lab == 2, "resto": lab == 0}


def band_mask(cresta: list[list[int]], base: list[list[int]], h: int, w: int) -> Mask:
    """The wave between a drawn crest and base: the polygon crest (left → right) + base
    (right → left). Only ``ola`` is known from lines."""
    top = sorted(cresta)
    bot = sorted(base, reverse=True)
    m = np.zeros((h, w), np.uint8)
    if len(top) >= 2 and len(bot) >= 2:
        cv2.fillPoly(m, [np.array(top + bot, np.int32)], 1)
    return np.asarray(m > 0)


def load_lines(path: Path, conjunto: dict[str, Any]) -> list[dict[str, Any]]:
    """Crest / base lines (``dibujar_ola.py`` CSV) as annotations of the set's clips."""
    alias = {c.get("alias", c["id"]): c["id"] for c in conjunto["clips"]}
    acc: dict[tuple[str, int], dict[str, list[list[int]]]] = {}
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cid = alias.get(r["clip"])
            if cid is None or r["linea"] not in ("cresta", "base") or not r["x"]:
                continue
            d = acc.setdefault((cid, int(r["fotograma"])), {"cresta": [], "base": []})
            d[r["linea"]].append([int(r["x"]), int(r["y"])])
    return [{"clip": c, "frame": f, "banda": d} for (c, f), d in sorted(acc.items())]


def is_jump(pc: dict[str, Mask], prev: dict[str, Mask]) -> bool:
    """A visible jump between consecutive frames: the wave changes by more than a tenth
    (IoU < 0.9) or its foam by more than a half (IoU < 0.5), and the pixels that change
    cover more than 1 % of the image (specks of foam flickering are not a jump)."""

    def changed(c: str, limit: float) -> bool:
        return iou(pc[c], prev[c]) < limit and float((pc[c] ^ prev[c]).mean()) > 0.01

    return changed("ola", 0.9) or changed("espuma", 0.5)


def line_errors(ola: Mask, banda: dict[str, list[list[int]]], bh: float) -> list[float]:
    """Distance, in surfer heights, from each drawn crest / base point to the top / bottom
    of the predicted wave in that column (a missing column counts as a 1-body miss)."""
    w = ola.shape[1]
    out: list[float] = []
    for linea, top in (("cresta", True), ("base", False)):
        for x, y in banda[linea]:
            col = np.nonzero(ola[:, int(np.clip(x, 0, w - 1))])[0]
            if not col.size:
                out.append(1.0)
                continue
            out.append(min(abs(float(col[0] if top else col[-1]) - y) / max(bh, 1.0), 1.0))
    return out


def pred_classes(cara: Mask, espuma: Mask) -> dict[str, Mask]:
    """Exclusive classes from a method's masks (espuma wins over cara); ola = both."""
    c = cara & ~espuma
    return {"ola": c | espuma, "cara": c, "espuma": espuma, "resto": ~(c | espuma)}


def iou(a: Mask, b: Mask) -> float:
    """Intersection over union; NaN when both are empty (nothing to find)."""
    u = int((a | b).sum())
    return float((a & b).sum()) / u if u else float("nan")


# --------------------------------------------------------------------------- run


def load_track(path: Path) -> dict[int, tuple[float, float, float, float]]:
    """Surfer box per frame (``eval/preparar_tracks.py``), empty without a track."""
    if not path.exists():
        return {}
    out = {}
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cx, cy, w, h = (float(r[k]) for k in ("cx", "cy", "w", "h"))
            out[int(r["frame"])] = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
    return out


def evaluate(anot: dict[str, Any], conjunto: dict[str, Any], metodo: Metodo,
             out: Path | None = None,
             tracks: Path = Path("out/eval_ola/tracks")) -> dict[str, Any]:  # fmt: skip
    """Per-class IoU on annotated frames, temporal stability and time per frame."""
    by_clip: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for a in anot["anotaciones"]:
        if not a.get("no_se_ve"):
            by_clip.setdefault(a["clip"], {}).setdefault(int(a["frame"]), []).append(a)
    res: dict[str, Any] = {
        "clips": {}, "iou": {k: [] for k in CLASES}, "estab": [], "seg": [], "saltos": [],
        "lineas": [],
    }  # fmt: skip
    for clip in conjunto["clips"]:
        cid, ann = clip["id"], by_clip.get(clip["id"], {})
        cap = cv2.VideoCapture(clip["video"])
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        ctx: dict[str, Any] = {
            "fps": fps, "track": load_track(tracks / cid / "track.csv"), "video": clip["video"],
        }  # fmt: skip
        prev: dict[str, Mask] | None = None
        estab: list[float] = []
        saltos: list[float] = []
        lineas: list[float] = []
        writer = None
        ious: dict[str, list[float]] = {k: [] for k in CLASES}
        k = 0
        while True:
            ok, raw = cap.read()
            if not ok:
                break
            frame: Frame = np.asarray(raw, np.uint8)
            ctx["k"] = k
            t0 = time.perf_counter()
            cara, espuma = metodo(frame, ctx)
            res["seg"].append(time.perf_counter() - t0)
            pc = pred_classes(cara, espuma)
            if prev is not None:
                estab.append(float(np.nanmean([iou(pc[c], prev[c]) for c in ("cara", "espuma")])))
                saltos.append(float(is_jump(pc, prev)))
            prev = pc
            if out is not None:
                if writer is None:
                    out.mkdir(parents=True, exist_ok=True)
                    h, w = frame.shape[:2]
                    writer = open_writer(out / f"{cid}.mp4", fps, (w, h))
                writer.write(_overlay(frame, pc))
            for a in ann.get(k, []):
                h, w = frame.shape[:2]
                if "banda" in a:
                    tr = {"ola": band_mask(a["banda"]["cresta"], a["banda"]["base"], h, w)}
                    box = ctx["track"].get(k)
                    if box is not None:
                        lineas += line_errors(pc["ola"], a["banda"], box[3] - box[1])
                else:
                    tr = truth_masks(a["poligonos"], h, w)
                for c in tr:
                    ious[c].append(iou(pc[c], tr[c]))
                if out is not None:
                    pair = np.hstack([_overlay(frame, tr), _overlay(frame, pc)])
                    cv2.imwrite(str(out / f"{cid}_{k:05d}.jpg"), _shrink(pair, 1400))
            k += 1
        cap.release()
        if writer is not None:
            writer.release()
        res["clips"][cid] = {
            "iou": {c: _mean(v) for c, v in ious.items()},
            "estab": _mean(estab),
            "saltos": _mean(saltos),
            "lineas": _mean(lineas),
            "n_anotados": len(ann),
        }
        for c in CLASES:
            res["iou"][c] += ious[c]
        res["estab"] += estab
        res["saltos"] += saltos
        res["lineas"] += lineas
    res["resumen"] = {
        "iou_ola": _mean(res["iou"]["ola"]),
        "iou_cara": _mean(res["iou"]["cara"]),
        "iou_espuma": _mean(res["iou"]["espuma"]),
        "iou_resto": _mean(res["iou"]["resto"]),
        "estabilidad": _mean(res["estab"]),
        "saltos": _mean(res["saltos"]),
        "error_lineas": _mean(res["lineas"]),
        "ms_por_frame": 1000 * _mean(res["seg"]),
    }
    del res["seg"], res["saltos"], res["lineas"]
    return res


def _mean(v: list[float]) -> float:
    a = np.array(v, float)
    return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")


def _overlay(frame: Frame, cls: dict[str, Mask]) -> Frame:
    o = frame.copy()
    if "cara" not in cls:  # truth from lines: the wave band only
        o[cls["ola"]] = (0.5 * o[cls["ola"]] + np.array([200, 200, 0]) * 0.5).astype(np.uint8)
        return o
    o[cls["cara"]] = (0.5 * o[cls["cara"]] + np.array([209, 111, 31]) * 0.5).astype(np.uint8)
    o[cls["espuma"]] = (0.5 * o[cls["espuma"]] + np.array([154, 36, 192]) * 0.5).astype(np.uint8)
    return o


def _shrink(img: Frame, width: int) -> Frame:
    h, w = img.shape[:2]
    return (
        img if w <= width else np.asarray(cv2.resize(img, (width, round(h * width / w))), np.uint8)
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--anotacion", type=Path, help="polygons (scripts/anotar_ola.py)")
    ap.add_argument("--lineas", type=Path, help="crest / base lines (scripts/dibujar_ola.py)")
    ap.add_argument("--metodo", default="base", choices=sorted(METODOS))
    ap.add_argument("--conjunto", type=Path, default=Path("eval/conjunto.json"))
    ap.add_argument("--out", type=Path, default=Path("out/eval_ola"))
    ap.add_argument("--tracks", type=Path, default=Path("out/eval_ola/tracks"),
                    help="surfer track per clip: <tracks>/<clip id>/track.csv")  # fmt: skip
    args = ap.parse_args()
    conjunto = json.loads(args.conjunto.read_text(encoding="utf-8"))
    anot: dict[str, Any] = {"anotaciones": []}
    if args.anotacion is not None:
        anot = json.loads(args.anotacion.read_text(encoding="utf-8"))
    if args.lineas is not None:
        anot["anotaciones"] += load_lines(args.lineas, conjunto)
    out = args.out / args.metodo
    res = evaluate(anot, conjunto, METODOS[args.metodo], out, tracks=args.tracks)
    out.mkdir(parents=True, exist_ok=True)
    (out / "resultados.json").write_text(json.dumps(res["clips"] | {"resumen": res["resumen"]},
                                                    indent=2), encoding="utf-8")  # fmt: skip
    for cid, c in res["clips"].items():
        i = c["iou"]
        print(f"{cid:16s} ola {i['ola']:.2f}  cara {i['cara']:.2f}  espuma {i['espuma']:.2f}  "
              f"resto {i['resto']:.2f}  estab {c['estab']:.2f}  saltos {c['saltos']:.0%}  "
              f"lineas {c['lineas']:.2f}  ({c['n_anotados']} anotados)")  # fmt: skip
    r = res["resumen"]
    print(f"\n| {args.metodo} | {r['iou_ola']:.2f} | {r['iou_espuma']:.2f} | "
          f"{r['estabilidad']:.2f} | {r['saltos']:.0%} | {r['error_lineas']:.2f} | "
          f"{r['ms_por_frame']:.0f} ms | ? |")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
