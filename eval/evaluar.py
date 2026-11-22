"""Measure a wave-detection method against the hand-drawn polygons (stage 1).

    uv run python eval/evaluar.py --anotacion data/labels/anotacion_ola_Axier.json \\
        [--metodo base] [--conjunto eval/conjunto.json] [--out out/eval_ola]

Classes: **cara** (face of the wave being surfed), **espuma** (foam / breaking lip, any
wave), **resto**. For every annotated frame: IoU per class (polygons rasterised at the
video size; espuma drawn over cara). Temporal stability: mean IoU between the method's
masks of consecutive frames over each whole clip (1 = no flicker). Time per frame. Writes
``<out>/<metodo>/resultados.json``, comparison images (truth | method) and one overlay
video per clip, and prints a row for ``eval/RESULTADOS.md``. Outputs of third-party clips
are internal only (CLAUDE.md). No API calls.

A method is a function ``(frame_bgr, ctx) -> (cara, espuma)`` of boolean masks at the
frame size; ``ctx`` keeps state between frames of one clip (for methods that propagate).
Register it in ``METODOS``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from surfread.config import load_config
from surfread.video import open_writer
from surfread.wave import face_mask, whitewater_mask

Mask = npt.NDArray[np.bool_]
Frame = npt.NDArray[np.uint8]
Metodo = Callable[[Frame, dict[str, Any]], tuple[Mask, Mask]]
CLASES = ("cara", "espuma", "resto")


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


METODOS: dict[str, Metodo] = {"base": metodo_base}


# --------------------------------------------------------------------------- truth & metrics


def truth_masks(polys: list[dict[str, Any]], h: int, w: int) -> dict[str, Mask]:
    """Rasterised classes; espuma is drawn over cara, resto is the rest."""
    lab = np.zeros((h, w), np.uint8)  # 0 resto, 1 cara, 2 espuma
    for clase, val in (("cara", 1), ("espuma", 2)):
        for p in polys:
            if p["clase"] == clase and len(p["puntos"]) >= 3:
                cv2.fillPoly(lab, [np.array(p["puntos"], np.int32)], val)
    return {"cara": lab == 1, "espuma": lab == 2, "resto": lab == 0}


def pred_classes(cara: Mask, espuma: Mask) -> dict[str, Mask]:
    """Exclusive classes from a method's masks (espuma wins over cara)."""
    c = cara & ~espuma
    return {"cara": c, "espuma": espuma, "resto": ~(c | espuma)}


def iou(a: Mask, b: Mask) -> float:
    """Intersection over union; NaN when both are empty (nothing to find)."""
    u = int((a | b).sum())
    return float((a & b).sum()) / u if u else float("nan")


# --------------------------------------------------------------------------- run


def evaluate(anot: dict[str, Any], conjunto: dict[str, Any], metodo: Metodo,
             out: Path | None = None) -> dict[str, Any]:  # fmt: skip
    """Per-class IoU on annotated frames, temporal stability and time per frame."""
    by_clip: dict[str, dict[int, dict[str, Any]]] = {}
    for a in anot["anotaciones"]:
        if not a.get("no_se_ve"):
            by_clip.setdefault(a["clip"], {})[int(a["frame"])] = a
    res: dict[str, Any] = {"clips": {}, "iou": {k: [] for k in CLASES}, "estab": [], "seg": []}
    for clip in conjunto["clips"]:
        cid, ann = clip["id"], by_clip.get(clip["id"], {})
        cap = cv2.VideoCapture(clip["video"])
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        ctx: dict[str, Any] = {}
        prev: dict[str, Mask] | None = None
        estab: list[float] = []
        writer = None
        ious: dict[str, list[float]] = {k: [] for k in CLASES}
        k = 0
        while True:
            ok, raw = cap.read()
            if not ok:
                break
            frame: Frame = np.asarray(raw, np.uint8)
            t0 = time.perf_counter()
            cara, espuma = metodo(frame, ctx)
            res["seg"].append(time.perf_counter() - t0)
            pc = pred_classes(cara, espuma)
            if prev is not None:
                estab.append(float(np.nanmean([iou(pc[c], prev[c]) for c in ("cara", "espuma")])))
            prev = pc
            if out is not None:
                if writer is None:
                    out.mkdir(parents=True, exist_ok=True)
                    h, w = frame.shape[:2]
                    writer = open_writer(out / f"{cid}.mp4", fps, (w, h))
                writer.write(_overlay(frame, pc))
            if k in ann:
                tr = truth_masks(ann[k]["poligonos"], *frame.shape[:2])
                for c in CLASES:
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
            "n_anotados": len(ann),
        }
        for c in CLASES:
            res["iou"][c] += ious[c]
        res["estab"] += estab
    res["resumen"] = {
        "iou_cara": _mean(res["iou"]["cara"]),
        "iou_espuma": _mean(res["iou"]["espuma"]),
        "iou_resto": _mean(res["iou"]["resto"]),
        "estabilidad": _mean(res["estab"]),
        "ms_por_frame": 1000 * _mean(res["seg"]),
    }
    del res["seg"]
    return res


def _mean(v: list[float]) -> float:
    a = np.array(v, float)
    return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")


def _overlay(frame: Frame, cls: dict[str, Mask]) -> Frame:
    o = frame.copy()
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
    ap.add_argument("--anotacion", type=Path, required=True)
    ap.add_argument("--metodo", default="base", choices=sorted(METODOS))
    ap.add_argument("--conjunto", type=Path, default=Path("eval/conjunto.json"))
    ap.add_argument("--out", type=Path, default=Path("out/eval_ola"))
    args = ap.parse_args()
    anot = json.loads(args.anotacion.read_text(encoding="utf-8"))
    conjunto = json.loads(args.conjunto.read_text(encoding="utf-8"))
    out = args.out / args.metodo
    res = evaluate(anot, conjunto, METODOS[args.metodo], out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "resultados.json").write_text(json.dumps(res["clips"] | {"resumen": res["resumen"]},
                                                    indent=2), encoding="utf-8")  # fmt: skip
    for cid, c in res["clips"].items():
        i = c["iou"]
        print(f"{cid:16s} cara {i['cara']:.2f}  espuma {i['espuma']:.2f}  resto {i['resto']:.2f}  "
              f"estab {c['estab']:.2f}  ({c['n_anotados']} anotados)")  # fmt: skip
    r = res["resumen"]
    print(f"\n| {args.metodo} | {r['iou_cara']:.2f} | {r['iou_espuma']:.2f} | "
          f"{r['estabilidad']:.2f} | {r['ms_por_frame']:.0f} ms | ? |")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
