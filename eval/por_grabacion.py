"""Manoeuvre detection on the own rides, by how they were filmed (groups fixed beforehand).

    uv run python eval/por_grabacion.py

Groups from ``data/propios/FICHA.csv`` only (camera and resolution), decided before scoring:

- ``good``: from the shore with zoom, landscape, short side >= 720 px;
- ``shore, low res``: from the shore with zoom, below 720 px;
- ``hard``: vertical phone shots from far away, and the camera in the water.

Per group: precision, recall and F1 at tIoU 0.3 for "any manoeuvre" and for the class (the
paper's main level), as in ``deteccion_temporal.py``. No API calls.
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deteccion_temporal import load_annotation, match, rule_segments
from evaluar_modelos import ride_signals_from_dir

from surfread.config import load_config


def group(camera: str, notes: str) -> str:
    m = re.search(r"(\d+)x(\d+)", notes)
    short = min(int(m.group(1)), int(m.group(2))) if m else 0
    if camera == "orilla-zoom":
        return "good" if short >= 720 else "shore, low res"
    return "hard"


def prf(c: np.ndarray) -> str:
    tp, fp, fn = c
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f = 2 * p * r / max(p + r, 1e-9)
    return f"{100 * p:.0f} / {100 * r:.0f} / **{100 * f:.0f}**"


def main() -> int:
    groups: dict[str, str] = {}
    with Path("data/propios/FICHA.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            stem = Path(r["archivo"]).stem
            groups[stem] = group(r["camara"], r["notas"])
            groups[stem + "_1080"] = groups[stem]
    ann = load_annotation(Path("data/labels/anotacion_propios_Axier.csv"))
    cfg = load_config("rules")
    tot: dict[str, dict[str, np.ndarray]] = {}
    count: dict[str, list[str]] = {}
    for clip in sorted(ann):
        sig = ride_signals_from_dir(Path("out/propios") / clip)
        g = groups.get(clip)
        if sig is None or g is None:
            print(f"(skipped {clip})")
            continue
        segs = rule_segments(sig, cfg)
        count.setdefault(g, []).append(clip)
        for lv in ("segment", "family"):
            tot.setdefault(g, {}).setdefault(lv, np.zeros(3))
            tot[g][lv] += np.array(match(ann[clip], segs, 0.3, lv))
    print("| group | videos | manoeuvres | any: P / R / F1 | class: P / R / F1 |")
    print("|---|---|---|---|---|")
    for g in ("good", "shore, low res", "hard"):
        if g not in tot:
            continue
        n_gt = int(tot[g]["segment"][0] + tot[g]["segment"][2])
        any_, cls = prf(tot[g]["segment"]), prf(tot[g]["family"])
        print(f"| {g} | {len(count[g])} | {n_gt} | {any_} | {cls} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
