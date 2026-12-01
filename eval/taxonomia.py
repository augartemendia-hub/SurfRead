# ruff: noqa: E501  (report tables)
"""Old labels vs the standard list (no "top turn", no "giro"): does SurfRead score better?

    uv run python eval/taxonomia.py [--reetiquetado data/labels/reetiquetado_Axier.json]

The coach relabelled their top turns and linking turns blind (``scripts/reetiquetar.py``).
The new annotation replaces those labels (and drops turns the coach now says are not a
manoeuvre); it is saved as ``data/labels/anotacion_propios_Axier_v2.csv``. SurfRead's labels are
mapped to the new list with a mapping fixed **before** seeing the relabel (from the
definitions): top turn, linking turn and carve -> carving; everything else unchanged. Families
of the new list: top (snap, re-entry), wall (carving, cutback, roundhouse), bottom, air (aerial,
360), take-off, floater, pumping. Prints the temporal-detection F1 (tIoU 0.3) with the old and
the new labels, and the coach's old -> new label table. No API calls.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deteccion_temporal import Seg, load_annotation, match, rule_segments, tiou
from evaluar_modelos import ride_signals_from_dir

from surfread.config import load_config

SR_TO_NEW = {"top_turn": "carving", "turn": "carving", "carve": "carving"}
FAMILY_NEW = {
    "snap": "top", "re_entry": "top", "closeout_re_entry": "top",
    "carving": "wall", "cutback": "wall", "roundhouse_cutback": "wall",
    "bottom_turn": "bottom", "aerial": "air", "giro_360": "air",
    "take_off": "take_off", "floater": "floater", "pumping": "pumping", "bombeo": "pumping",
}  # fmt: skip


def match_new(gts: list[Seg], prs: list[Seg], level: str) -> tuple[int, int, int]:
    def same(a: str, b: str) -> bool:
        a, b = a.replace("closeout_", ""), b.replace("closeout_", "")
        if level == "segment":
            return True
        if level == "exact":
            return a == b
        return FAMILY_NEW.get(a, a) == FAMILY_NEW.get(b, b)

    cand = sorted(
        (
            (tiou(g, p), i, j)
            for i, g in enumerate(gts)
            for j, p in enumerate(prs)
            if same(g[0], p[0])
        ),
        reverse=True,
    )
    ug: set[int] = set()
    up: set[int] = set()
    for v, i, j in cand:
        if v < 0.3:
            break
        if i in ug or j in up:
            continue
        ug.add(i)
        up.add(j)
    return len(ug), len(prs) - len(ug), len(gts) - len(ug)


def f1(c: np.ndarray) -> float:
    return 100 * 2 * c[0] / max(2 * c[0] + c[1] + c[2], 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--reetiquetado", type=Path, default=Path("data/labels/reetiquetado_Axier.json")
    )
    ap.add_argument("--anot", type=Path, default=Path("data/labels/anotacion_propios_Axier.csv"))
    args = ap.parse_args(argv)
    rel = json.loads(args.reetiquetado.read_text(encoding="utf-8"))
    new_lab = {
        (f["clip"], round(float(f["inicio_s"]), 1)): f for f in rel["fragmentos"] if f["respuesta"]
    }
    with args.anot.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    fields = list(rows[0])
    out, changes = [], Counter()
    for r in rows:
        f = new_lab.get((r["clip"], round(float(r["inicio_s"] or 0), 1)))
        if f is not None and r["maniobra"] in ("top_turn", "giro"):
            if f["respuesta"] != "sí":
                changes[
                    (r["maniobra"], "(not a manoeuvre)" if f["respuesta"] == "no" else "(unsure)")
                ] += 1
                if f["respuesta"] == "no":
                    continue
            else:
                changes[(r["maniobra"], f["maniobra"] or "otra")] += 1
                r = {
                    **r,
                    "maniobra": f["maniobra"] or "otra",
                    "notas": (r["notas"] + " reetiquetado").strip(),
                }
        out.append(r)
    v2 = args.anot.with_name(args.anot.stem + "_v2.csv")
    with v2.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(out)
    print("coach's relabel:", ", ".join(f"{a} -> {b} {n}" for (a, b), n in changes.most_common()))
    print(f"new annotation: {v2}")
    old, new = load_annotation(args.anot), load_annotation(v2)
    cfg = load_config("rules")
    sigs = {c: ride_signals_from_dir(Path("out/propios") / c) for c in old}
    clips = [c for c in sorted(old) if sigs[c] is not None]
    segs = {c: rule_segments(sigs[c], cfg) for c in clips}
    segs_new = {c: [(SR_TO_NEW.get(lab, lab), a, b) for lab, a, b in segs[c]] for c in clips}
    o = [
        f1(sum((np.array(match(old[c], segs[c], 0.3, lv)) for c in clips), np.zeros(3)))
        for lv in ("segment", "family", "exact")
    ]
    n = [
        f1(sum((np.array(match_new(new.get(c, []), segs_new[c], lv)) for c in clips), np.zeros(3)))
        for lv in ("segment", "family", "exact")
    ]
    print("\n| labels | F1 any / family / exact (tIoU 0.3) |\n|---|---|")
    print(f"| old (top turn, giro) | {o[0]:.0f} / {o[1]:.0f} / {o[2]:.0f} |")
    print(f"| standard list | {n[0]:.0f} / {n[1]:.0f} / {n[2]:.0f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
