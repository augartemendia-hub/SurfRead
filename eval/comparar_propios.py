"""Compare SurfRead's manoeuvres on the own footage with a manual annotation.

    uv run python eval/comparar_propios.py [--anot data/labels/anotacion_propios_Claude.csv]
        [--out-dir out/propios]

For every annotated manoeuvre (``clip, n, maniobra, inicio_s, fin_s, ...``) the SurfRead
segments of that clip (``out/propios/<clip>[_1080]/maneuvers.json``) that overlap it in time
(with ``--tol`` seconds of slack) are found. It counts as:

- **detectada**: some segment overlaps it;
- **exacta**: an overlapping segment has the same label;
- **familia**: same family (top turn / snap / re-entry are one family, cutback / roundhouse
  another), as the broad accuracy of the HF evaluation.

SurfRead segments that overlap no annotation are counted as extra. Prints a table per label and
writes ``<out-dir>/comparacion.csv`` (one row per annotated manoeuvre). Own, consented footage.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

FAMILY = {
    "top_turn": "arriba", "snap": "arriba", "re_entry": "arriba", "closeout_re_entry": "arriba",
    "cutback": "cutback", "roundhouse_cutback": "cutback", "carve": "cutback",
    "bottom_turn": "bottom", "aerial": "aerial", "caida": "caida", "take_off": "take_off",
    "floater": "floater", "tube": "tube", "giro_360": "360", "giro": "giro", "turn": "giro",
}  # fmt: skip


def family(label: str) -> str:
    return FAMILY.get(label, label)


def load_segments(out_dir: Path, clip: str) -> list[dict[str, Any]] | None:
    """SurfRead segments of ``clip`` (label, start, end in s), or None if not analysed."""
    for name in (f"{clip}_1080", clip):
        path = out_dir / name / "maneuvers.json"
        if path.exists():
            items = json.loads(path.read_text())["maneuvers"]
            return [
                {"label": m["label"], "t0": m["features"]["t_start"], "t1": m["features"]["t_end"]}
                for m in items
                if "t_start" in m.get("features", {})
            ]
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--anot", type=Path, default=Path("data/labels/anotacion_propios_Claude.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("out/propios"))
    ap.add_argument("--tol", type=float, default=0.3, help="time slack for overlap (s)")
    args = ap.parse_args(argv)

    rows = [r for r in csv.DictReader(args.anot.open()) if r["maniobra"] != "sin_anotar"]
    by_clip: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_clip[r["clip"]].append(r)

    out_rows: list[dict[str, Any]] = []
    stats: dict[str, Counter[str]] = defaultdict(Counter)
    extra: Counter[str] = Counter()
    missing: list[str] = []
    for clip, anns in sorted(by_clip.items()):
        segs = load_segments(args.out_dir, clip)
        if segs is None:
            missing.append(clip)
            continue
        used = [False] * len(segs)
        for a in anns:
            t0, t1 = float(a["inicio_s"]) - args.tol, float(a["fin_s"]) + args.tol
            hits = [i for i, s in enumerate(segs) if s["t0"] <= t1 and s["t1"] >= t0]
            for i in hits:
                used[i] = True
            labels = [segs[i]["label"] for i in hits]
            exact = a["maniobra"] in labels
            fam = family(a["maniobra"]) in {family(x) for x in labels}
            st = stats[a["maniobra"]]
            st["n"] += 1
            st["detectada"] += bool(hits)
            st["exacta"] += exact
            st["familia"] += fam
            out_rows.append({
                "clip": clip, "n": a["n"], "anotada": a["maniobra"], "confianza": a["confianza"],
                "surfread": "|".join(labels), "exacta": int(exact), "familia": int(fam),
            })  # fmt: skip
        extra.update(s["label"] for s, u in zip(segs, used, strict=True) if not u)

    total: Counter[str] = Counter()
    print(f"{'maniobra':14s} {'n':>3s} {'detectada':>9s} {'exacta':>7s} {'familia':>8s}")
    for lab, st in sorted(stats.items(), key=lambda kv: -kv[1]["n"]):
        total.update(st)
        n = st["n"]
        print(f"{lab:14s} {n:3d} {st['detectada'] / n:9.0%} {st['exacta'] / n:7.0%} "
              f"{st['familia'] / n:8.0%}")  # fmt: skip
    n = total["n"]
    if n:
        print(f"{'TOTAL':14s} {n:3d} {total['detectada'] / n:9.0%} {total['exacta'] / n:7.0%} "
              f"{total['familia'] / n:8.0%}")  # fmt: skip
    print("SurfRead sin anotación que solape:", dict(extra))
    if missing:
        print("sin analizar:", ", ".join(missing))
    path = args.out_dir / "comparacion.csv"
    if out_rows:
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
            w.writeheader()
            w.writerows(out_rows)
        print("filas:", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
