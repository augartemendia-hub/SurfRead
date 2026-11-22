"""Measure the wave lip SurfRead found against wave lines drawn by hand.

    uv run python scripts/medir_ola.py --dibujo data/labels/ola_dibujada_Axier.csv \\
        --run data/Video_4.mov out/p4 [--run ...] [--tol 0.3] [--detalle]

Lines come from ``scripts/dibujar_ola.py`` (crest and base, video pixels). For every
drawn frame the lip the pipeline wrote (``wave.csv`` ``lip_y``, at the surfer) is compared
with the drawn crest at the surfer's column, in box heights (+ = the detected lip is lower
in the image). Prints per-video and total: frames within ``--tol`` and median |error|.
There is no detected base yet: the drawn one is kept for later stages. No API calls.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

Lines = dict[tuple[str, int], dict[str, list[tuple[int, int]]]]


def drawn_lines(path: Path) -> Lines:
    out: Lines = defaultdict(lambda: defaultdict(list))
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["linea"] in ("cresta", "base") and r["x"]:
                out[(r["clip"], int(r["fotograma"]))][r["linea"]].append((int(r["x"]), int(r["y"])))
    return out


def at(pts: list[tuple[int, int]], x: float) -> float:
    """The drawn polyline's height at column ``x`` (NaN without points)."""
    if not pts:
        return float("nan")
    p = sorted(pts)
    return float(np.interp(x, [a for a, _ in p], [b for _, b in p]))


def _rows(path: Path) -> dict[int, dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        return {int(r["frame"]): r for r in csv.DictReader(f)}


def _num(r: dict[str, str], k: str) -> float:
    v = r.get(k, "")
    return float(v) if v else float("nan")


def measure(clip: str, run: Path, lines: Lines) -> list[dict[str, Any]]:
    """Crest error (box heights) of every drawn frame of ``clip``."""
    track, wave = _rows(run / "track.csv"), _rows(run / "wave.csv")
    out = []
    for (c, f), d in sorted(lines.items()):
        if c != clip or f not in track:
            continue
        t = track[f]
        cx, bh = _num(t, "cx"), _num(t, "h")
        lip = _num(wave.get(f, {}), "lip_y")
        out.append({"clip": clip, "frame": f, "cresta": (lip - at(d["cresta"], cx)) / bh})
    return out


def summary(errs: list[float], tol: float) -> str:
    e = np.array(errs, dtype=float)
    ok = np.isfinite(e)
    if not ok.any():
        return f"sin datos (0/{len(e)})"
    within = int((np.abs(e[ok]) < tol).sum())
    med = float(np.median(np.abs(e[ok])))
    return f"{within}/{len(e)} a menos de {tol} (mediana {med:.2f}, sin dato {int((~ok).sum())})"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dibujo", type=Path, required=True)
    ap.add_argument("--run", nargs=2, action="append", metavar=("VIDEO", "OUTDIR"), required=True)
    ap.add_argument("--tol", type=float, default=0.3)
    ap.add_argument("--detalle", action="store_true")
    args = ap.parse_args()
    lines = drawn_lines(args.dibujo)
    allrows = []
    for video, run in args.run:
        rows = measure(Path(video).stem, Path(run), lines)
        allrows += rows
        if args.detalle:
            for r in rows:
                print(f"  {r['clip']} #{r['frame']:4d}  cresta {r['cresta']:+.2f}")
        if rows:
            print(f"{rows[0]['clip']}: cresta {summary([r['cresta'] for r in rows], args.tol)}")
    print(f"TOTAL: cresta {summary([r['cresta'] for r in allrows], args.tol)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
