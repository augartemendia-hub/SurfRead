"""Downstream check: do the phases' keyframes land on the coach's marks?

    uv run python eval/aguas_abajo.py --marcas data/labels/anotacion_Axier.csv \\
        --salida antiguo=out/aguas/antiguo_v{n} --salida nuevo=out/aguas/nuevo_v{n}

For each moment the coach marked (``momento`` rows of the annotation CSV: frame numbers of
Video_3 / Video_4), the distance in seconds to the nearest keyframe of any phase in the
pipeline's ``phases.json`` (and to the nearest phase boundary). Owner's videos only. No API
calls.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def marks(path: Path) -> dict[str, list[tuple[str, int]]]:
    """Coach moments per clip: (name, frame)."""
    out: dict[str, list[tuple[str, int]]] = {}
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["tipo"] == "momento" and r["valor"].strip().isdigit():
                out.setdefault(r["clip"], []).append((r["campo"], int(r["valor"])))
    return out


def phase_frames(phases_json: Path) -> tuple[list[int], list[int]]:
    """Keyframes and boundaries (start / end frames) of every phase."""
    d = json.loads(phases_json.read_text(encoding="utf-8"))
    keys, edges = [], []
    for seq in d.get("sequences", []):
        for p in seq.get("phases", []):
            keys.append(int(p["keyframe"]))
            edges += [int(p["start_frame"]), int(p["end_frame"])]
    return keys, edges


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--marcas", type=Path, default=Path("data/labels/anotacion_Axier.csv"))
    ap.add_argument("--salida", action="append", required=True,
                    help="name=dir pattern with {n} for the video number")  # fmt: skip
    ap.add_argument("--fps", type=float, default=60.0, help="frame rate of the clips")
    args = ap.parse_args()
    m = marks(args.marcas)
    for spec in args.salida:
        name, pattern = spec.split("=", 1)
        errs_k, errs_e = [], []
        for clip, ms in sorted(m.items()):
            n = clip.split("_")[-1]
            d = Path(pattern.format(n=n))
            fps = args.fps
            keys, edges = phase_frames(d / "phases.json")
            for label, fr in ms:
                ek = min(abs(fr - k) for k in keys) / fps if keys else np.nan
                ee = min(abs(fr - e) for e in edges) / fps if edges else np.nan
                errs_k.append(ek)
                errs_e.append(ee)
                print(f"{name:8s} {clip} {label:28s} marca {fr:4d}  "
                      f"clave más cercana {ek:.2f} s  borde más cercano {ee:.2f} s")  # fmt: skip
        k, e = np.array(errs_k), np.array(errs_e)
        print(f"== {name}: error medio a la clave {np.nanmean(k):.2f} s (mediana "
              f"{np.nanmedian(k):.2f}); a un borde {np.nanmean(e):.2f} s; "
              f"marcas a ≤ 0,25 s de una clave: {np.mean(k <= 0.25):.0%}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
