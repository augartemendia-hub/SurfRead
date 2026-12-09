# ruff: noqa: E501  (report lines)
"""Partial oracle wave (reviewers, round 3): how much F1 do the rules gain if the estimated wave
is corrected with the hand-annotated one?

    uv run python eval/oraculo_parcial.py

Only 5 frames per ride carry an annotated wave (``anotaciones/anotacion_ola_propios_Axier.json``),
so a full oracle is not possible. Instead, for each ride, the median error of the estimated base
(and crest) at the surfer over its annotated frames, in body heights, is subtracted from every
frame of the ride, and the final rules are run again. Annotated crest and base are the top and
bottom of the annotated face + foam in the surfer's column, as in ``error_ola_reglas.py``.
Variants: base corrected; crest and base corrected. F1 at tIoU 0.3 against the first coach, with
a video-cluster bootstrap of the paired difference. Rides with no usable annotated frame keep
their estimated wave. No API calls.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deteccion_temporal import f1, load_annotation, match, rule_segments
from error_ola_reglas import ANN, SET, read_rows
from evaluar_modelos import ride_signals_from_dir

from surfread.config import load_config
from surfread.maneuvers.rules import RideSignals


def offsets() -> dict[str, tuple[float, float]]:
    """Per ride: median (crest error, base error) in body heights, estimated - annotated."""
    ann = json.loads(ANN.read_text(encoding="utf-8"))["anotaciones"]
    rides = {
        c["id"]: Path(c["video"]).stem for c in json.loads(SET.read_text(encoding="utf-8"))["clips"]
    }
    errs: dict[str, list[tuple[float, float]]] = {}
    for a in ann:
        ride = rides.get(a["clip"])
        d = Path("out/propios") / str(ride)
        if a.get("no_se_ve") or ride is None or not (d / "wave.csv").exists():
            continue
        w, t = (
            read_rows(d / "wave.csv").get(int(a["frame"])),
            read_rows(d / "track.csv").get(int(a["frame"])),
        )
        if t is None or w is None or t["detected"] != "1" or not w["lip_y"] or not w["base_y"]:
            continue
        x1, y1, x2, y2 = (float(t[k]) for k in ("x1", "y1", "x2", "y2"))
        polys = [
            np.array(p["puntos"], np.int32)
            for p in a["poligonos"]
            if p["clase"] in ("cara", "espuma")
        ]
        if not polys:
            continue
        mask = np.zeros(
            (
                int(max(p[:, 1].max() for p in polys) + 2),
                int(max(max(p[:, 0].max() for p in polys), x2) + 2),
            ),
            np.uint8,
        )
        cv2.fillPoly(mask, polys, 1)
        ys = np.nonzero(mask[:, int(max(x1, 0)) : int(x2) + 1].any(axis=1))[0]
        if len(ys) == 0:
            continue
        body = y2 - y1
        errs.setdefault(str(ride), []).append(
            ((float(w["lip_y"]) - ys.min()) / body, (float(w["base_y"]) - ys.max()) / body)
        )
    return {
        r: (float(np.median([e[0] for e in v])), float(np.median([e[1] for e in v])))
        for r, v in errs.items()
    }


def corrected(sig: RideSignals, oc: float, ob: float) -> RideSignals:
    # lip_dist = (feet - crest) / body: crest moved by -oc body heights -> lip_dist + oc.
    lip = sig.lip + oc
    face = None if sig.face_h is None else sig.face_h - ob + oc
    return dataclasses.replace(sig, lip=lip, face_h=face)


def main() -> int:
    rules = load_config("rules")
    ann = load_annotation(Path("data/labels/anotacion_propios_Axier.csv"))
    off = offsets()
    clips = sorted(ann)
    used = [off[k] for k in clips if k in off]
    print(
        f"{len(used)} of {len(clips)} rides with an annotated wave; median per-ride error (estimated - annotated): base {np.median([o[1] for o in used]):+.2f}, crest {np.median([o[0] for o in used]):+.2f} body heights"
    )
    variants = {
        "estimated wave": (0, 0),
        "base corrected": (0, 1),
        "crest and base corrected": (1, 1),
    }
    per: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for name, (uc, ub) in variants.items():
        per[name] = {lv: {} for lv in ("segment", "family", "exact")}
        for k in clips:
            sig = ride_signals_from_dir(Path("out/propios") / k)
            if sig is None:
                pred = []
            else:
                oc, ob = off.get(k, (0.0, 0.0))
                pred = rule_segments(corrected(sig, uc * oc, ub * ob), rules)
            for lv in per[name]:
                per[name][lv][k] = np.array(match(ann[k], pred, 0.3, lv))
    vid = {k: k.rsplit("_", 1)[0] if k.endswith(("_a", "_b")) else k for k in clips}
    vids = sorted(set(vid.values()))
    rng = np.random.default_rng(0)
    for name in variants:
        row = []
        for lv in ("segment", "family", "exact"):
            row.append(f"{100 * f1(sum(per[name][lv].values(), np.zeros(3)))[2]:.0f}")
        line = f"  {name:26s} F1 {' / '.join(row)} % (any / class / exact)"
        if name != "estimated wave":
            a, b = per[name]["family"], per["estimated wave"]["family"]
            obs = f1(sum(a.values(), np.zeros(3)))[2] - f1(sum(b.values(), np.zeros(3)))[2]
            bs = []
            for _ in range(2000):
                pick = [k for v in rng.choice(vids, len(vids)) for k in clips if vid[k] == v]
                bs.append(
                    f1(sum((a[k] for k in pick), np.zeros(3)))[2]
                    - f1(sum((b[k] for k in pick), np.zeros(3)))[2]
                )
            lo, hi = np.percentile(bs, [2.5, 97.5])
            line += f"; class vs estimated {100 * obs:+.0f} pts [{100 * lo:+.0f}, {100 * hi:+.0f}]"
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
