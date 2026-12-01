# ruff: noqa: E501  (report tables)
"""Score the blind, mixed review of ``scripts/revisar_segmentos.py`` and redo the detection.

    uv run python eval/revision.py [--revision data/labels/revision_segmentos_Axier.json]

- **Controls** (the coach's own manoeuvres, unrecognised in the mix): share confirmed as a
  manoeuvre and share given the same label / family: the coach's self-consistency.
- **SurfRead extras**: share the coach accepts as a manoeuvre, by SurfRead label.
- **Revised annotation**: the original manoeuvres plus the accepted extras (with the coach's
  label, "added after review"), saved to ``data/labels/anotacion_propios_<anotador>_revisada.csv``;
  temporal detection (tIoU 0.3) against the original and the revised annotation, with the
  configured rules and with the body-height swing threshold. Both numbers are reported: the
  revision can only add manoeuvres the rules proposed, so the revised score is an upper bound
  for this set. No API calls.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deteccion_temporal import FAMILY, load_annotation, match, rule_segments
from evaluar_modelos import ride_signals_from_dir

from surfread.config import load_config


def fam(x: str) -> str:
    x = x.replace("closeout_", "")
    return FAMILY.get(x, x)


def f1(c: np.ndarray) -> float:
    return 100 * 2 * c[0] / max(2 * c[0] + c[1] + c[2], 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--revision", type=Path, default=Path("data/labels/revision_segmentos_Axier.json")
    )
    ap.add_argument("--anot", type=Path, default=Path("data/labels/anotacion_propios_Axier.csv"))
    ap.add_argument("--swing-body", type=float, default=0.3)
    args = ap.parse_args(argv)
    rev = json.loads(args.revision.read_text(encoding="utf-8"))
    frs = [f for f in rev["fragmentos"] if f["respuesta"]]
    ctrl = [f for f in frs if f["fuente"] == "entrenador"]
    extra = [f for f in frs if f["fuente"] == "surfread"]
    print(
        f"answered {len(frs)} of {len(rev['fragmentos'])}: {len(ctrl)} controls, {len(extra)} SurfRead extras"
    )
    if ctrl:
        yes = [f for f in ctrl if f["respuesta"] == "sí"]
        same = sum(f["maniobra"] == f["etiqueta"].replace("closeout_", "") for f in yes)
        samef = sum(fam(f["maniobra"]) == fam(f["etiqueta"]) for f in yes)
        print(f"controls: manoeuvre confirmed {100 * len(yes) / len(ctrl):.0f} % "
              f"(no {sum(f['respuesta'] == 'no' for f in ctrl)}, unsure {sum(f['respuesta'] == 'dudoso' for f in ctrl)}); "
              f"same label {100 * same / max(len(yes), 1):.0f} %, same family {100 * samef / max(len(yes), 1):.0f} %")  # fmt: skip
    if extra:
        acc = [f for f in extra if f["respuesta"] == "sí"]
        print(f"SurfRead extras: accepted {len(acc)} of {len(extra)} ({100 * len(acc) / len(extra):.0f} %), "
              f"no {sum(f['respuesta'] == 'no' for f in extra)}, unsure {sum(f['respuesta'] == 'dudoso' for f in extra)}")  # fmt: skip
        by = Counter((f["etiqueta"], f["respuesta"]) for f in extra)
        for lab in sorted({f["etiqueta"] for f in extra}):
            print(
                f"  {lab:12s} yes {by[lab, 'sí']} · no {by[lab, 'no']} · unsure {by[lab, 'dudoso']}"
            )
    else:
        acc = []
    # revised annotation
    who = rev.get("anotador", "anotador")
    out = args.anot.with_name(args.anot.stem + "_revisada.csv")
    with args.anot.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    fields = list(rows[0])
    for f in acc:
        rows.append({**dict.fromkeys(fields, ""), "clip": f["clip"], "n": f"r{f['id']}", "maniobra": f["maniobra"] or "otra",
                     "inicio_s": f"{f['inicio_s']:.1f}", "fin_s": f"{f['fin_s']:.1f}", "resultado": "completada",
                     "confianza": "media", "notas": "añadida tras revisión ciega", "anotador": who})  # fmt: skip
    with out.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)
    print(f"revised annotation: {out} (+{len(acc)} manoeuvres)")
    base = load_config("rules")
    swing = copy.deepcopy(base)
    swing["segmentation"]["face"]["min_swing_body"] = args.swing_body
    print("\n| rules | annotation | F1 any / family / exact (tIoU 0.3) |\n|---|---|---|")
    for name_a, path in (("original", args.anot), ("revised", out)):
        ann = load_annotation(path)
        sigs = {c: ride_signals_from_dir(Path("out/propios") / c) for c in ann}
        clips = [c for c in sorted(ann) if sigs[c] is not None]
        for name_r, cfg in (("configured", base), (f"swing {args.swing_body} body", swing)):
            segs = {c: rule_segments(sigs[c], cfg) for c in clips}
            cells = [f1(sum((np.array(match(ann[c], segs[c], 0.3, lv)) for c in clips), np.zeros(3)))
                     for lv in ("segment", "family", "exact")]  # fmt: skip
            print(f"| {name_r} | {name_a} | {cells[0]:.0f} / {cells[1]:.0f} / {cells[2]:.0f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
