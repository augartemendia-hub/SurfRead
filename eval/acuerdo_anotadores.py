"""Inter-annotator agreement: the second coach against the first, and SurfRead against both.

    uv run --with openpyxl python eval/acuerdo_anotadores.py \\
        --segundo data/segundo_anotador/anotacion_maniobras_devuelta.xlsx
    uv run python eval/acuerdo_anotadores.py --segundo data/segundo_anotador/segundo_anotador.csv

Reads the second coach's sheet (``scripts/hoja_segundo_anotador.py``; or a CSV with the same
columns), maps ``ola_NN`` back to the source videos (``data/segundo_anotador/mapa_videos.csv``)
and, on those videos only, matches segments one to one at tIoU 0.3 as in
``deteccion_temporal.py``. Prints:

- coach 2 vs coach 1: F1 (any / family / exact) and Cohen's kappa of the labels of the matched
  pairs (exact and family): the human ceiling SurfRead should be read against;
- SurfRead vs coach 1 and vs coach 2 on the same videos;
- snap vs top turn: the coaches' confusion, and how the spray column of coach 2 agrees with
  coach 1's snap / top-turn label.

No API calls.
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
from deteccion_temporal import FAMILY, Seg, load_annotation, match, rule_segments, tiou
from evaluar_modelos import ride_signals_from_dir

from surfread.config import load_config


def read_second(
    path: Path, mapa: dict[str, str]
) -> tuple[dict[str, list[Seg]], list[dict[str, str]]]:
    rows: list[dict[str, str]] = []
    if path.suffix == ".xlsx":
        from openpyxl import load_workbook

        ws = load_workbook(path, data_only=True)["Anotar"]
        vals = list(ws.iter_rows(values_only=True))
        head = [str(h) for h in vals[0]]
        rows = [{h: ("" if v is None else str(v)) for h, v in zip(head, r, strict=False)}
                for r in vals[1:]]  # fmt: skip
    else:
        with path.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    segs: dict[str, list[Seg]] = {}
    kept = []
    for r in rows:
        if not r.get("Maniobra") or not r.get("Inicio (s)") or not r.get("Fin (s)"):
            continue
        if r["Maniobra"] in ("otra", "sin_anotar"):  # as load_annotation does for coach 1
            continue
        clip = Path(mapa[r["Ola"]]).stem
        a, b = (float(r[k].replace(",", ".")) for k in ("Inicio (s)", "Fin (s)"))
        segs.setdefault(clip, []).append((r["Maniobra"], min(a, b), max(a, b)))
        kept.append({**r, "clip": clip})
    return segs, kept


def kappa(a: list[str], b: list[str]) -> float:
    if not a:
        return float("nan")
    cats = sorted(set(a) | set(b))
    po = float(np.mean([x == y for x, y in zip(a, b, strict=True)]))
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in cats) / len(a) ** 2
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def pairs(ref: list[Seg], other: list[Seg], tau: float = 0.3) -> list[tuple[str, str]]:
    cand = sorted(((tiou(g, p), i, j) for i, g in enumerate(ref) for j, p in enumerate(other)),
                  reverse=True)  # fmt: skip
    ug: set[int] = set()
    up: set[int] = set()
    out = []
    for v, i, j in cand:
        if v < tau:
            break
        if i in ug or j in up:
            continue
        ug.add(i)
        up.add(j)
        out.append((ref[i][0].replace("closeout_", ""), other[j][0].replace("closeout_", "")))
    return out


def f1s(ref: dict[str, list[Seg]], other: dict[str, list[Seg]], clips: list[str]) -> str:
    cells = []
    for lv in ("segment", "family", "exact"):
        c = sum((np.array(match(ref.get(k, []), other.get(k, []), 0.3, lv)) for k in clips),
                np.zeros(3))  # fmt: skip
        tp, fp, fn = c
        f = 2 * tp / max(2 * tp + fp + fn, 1)
        cells.append(f"{lv} {100 * f:.0f} %")
    return ", ".join(cells)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--segundo", type=Path, required=True)
    ap.add_argument("--primero", type=Path, default=Path("data/labels/anotacion_propios_Axier.csv"))
    ap.add_argument("--mapa", type=Path, default=Path("data/segundo_anotador/mapa_videos.csv"))
    args = ap.parse_args(argv)
    with args.mapa.open(encoding="utf-8") as fh:
        mapa = {r["ola"]: r["original"] for r in csv.DictReader(fh)}
    c2, rows2 = read_second(args.segundo, mapa)
    c1 = load_annotation(args.primero)
    clips = sorted(Path(v).stem for v in mapa.values())
    rules = load_config("rules")
    sr: dict[str, list[Seg]] = {}
    for k in clips:
        sig = ride_signals_from_dir(Path("out/propios") / k)
        if sig is not None:
            sr[k] = rule_segments(sig, rules)
    n1 = sum(len(c1.get(k, [])) for k in clips)
    n2 = sum(len(c2.get(k, [])) for k in clips)
    print(f"{len(clips)} videos · coach 1: {n1} manoeuvres · coach 2: {n2}")
    print("F1 at tIoU 0.3")
    print("  coach 2 vs coach 1:  " + f1s(c1, c2, clips))
    print("  SurfRead vs coach 1: " + f1s(c1, sr, clips))
    print("  SurfRead vs coach 2: " + f1s(c2, sr, clips))
    pr = [p for k in clips for p in pairs(c1.get(k, []), c2.get(k, []))]
    ex = kappa([a for a, _ in pr], [b for _, b in pr])
    fa = kappa([FAMILY.get(a, a) for a, _ in pr], [FAMILY.get(b, b) for _, b in pr])
    print(f"Cohen's kappa on {len(pr)} matched pairs: exact {ex:.2f}, family {fa:.2f}")
    top = [(a, b) for a, b in pr if a in ("snap", "top_turn") and b in ("snap", "top_turn")]
    conf = Counter(top)
    print("snap / top turn (coach 1 -> coach 2):", dict(conf))
    # Spray column of coach 2 against coach 1's snap / top-turn label.
    spray = []
    for r in rows2:
        if r.get("Spray") not in ("sí", "no"):
            continue
        s = (r["Maniobra"], float(r["Inicio (s)"].replace(",", ".")),
             float(r["Fin (s)"].replace(",", ".")))  # fmt: skip
        best = max(c1.get(r["clip"], []), key=lambda g: tiou(g, s), default=None)
        if best is not None and tiou(best, s) >= 0.3 and best[0] in ("snap", "top_turn"):
            spray.append((best[0], r["Spray"]))
    print("coach 1 label vs coach 2 spray:", dict(Counter(spray)))
    defs = args.segundo.with_suffix(".json")
    if defs.exists():  # definitions judged on scripts/pagina_segundo_anotador.py
        st = json.loads(defs.read_text(encoding="utf-8"))
        print("definitions (coach 2):")
        for k, v in st.get("definiciones", {}).items():
            print(f"  {k:11s} {v.get('r', ''):11s} {v.get('c', '')}")
        if st.get("comentario"):
            print("  comment:", st["comentario"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
