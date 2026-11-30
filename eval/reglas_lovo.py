"""Rule thresholds tuned honestly on the own clips: leave one video out.

    uv run python eval/reglas_lovo.py [--anot data/labels/anotacion_propios_Axier.csv]

Several thresholds of ``config/rules.yaml`` were chosen while looking at the coach's
annotation of the own clips, so scoring the rules on that same annotation is optimistic. Here,
for every source video, the thresholds are picked on the *other* videos (grid below, best exact
accuracy) and the held-out video is scored with them; the sum over videos is an honest estimate.
Also prints the score of the configured values on all videos (the optimistic number). Uses the
cached runs in ``out/propios/<clip>``. No API calls.
"""

from __future__ import annotations

import argparse
import copy
import csv
import itertools
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluar_modelos import ride_signals_from_dir

from surfread.config import load_config
from surfread.maneuvers.rules import label_ride

FAMILY = {
    "top_turn": "arriba", "snap": "arriba", "re_entry": "arriba", "closeout_re_entry": "arriba",
    "cutback": "cutback", "roundhouse_cutback": "cutback", "carve": "cutback",
    "bottom_turn": "bottom", "aerial": "aerial", "take_off": "take_off", "giro": "giro",
    "turn": "giro", "floater": "floater",
}  # fmt: skip
GRID = {
    ("top_turn", "snap_min_stall_s"): [0.1, 0.2, 0.3],
    ("segmentation", "face", "min_vertical_swing"): [0.15, 0.2, 0.25],
    ("aerial", "max_face_pos"): [-0.01, -0.03, -0.1],
    ("bottom_turn", "min_face_pos"): [0.3, 0.4, 0.5],
}


def setp(cfg: dict[str, Any], path: tuple[str, ...], v: float) -> None:
    d = cfg
    for k in path[:-1]:
        d = d[k]
    d[path[-1]] = v


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--anot", type=Path, default=Path("data/labels/anotacion_propios_Axier.csv"))
    args = ap.parse_args(argv)
    ann: dict[str, list[dict[str, str]]] = defaultdict(list)
    with args.anot.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["maniobra"] in ("sin_anotar", "otra") or r["clip"].startswith("C7B95"):
                continue
            if r["clip"].startswith("C0C0") and float(r["inicio_s"]) > 12:
                continue
            ann[r["clip"]].append(r)
    sigs = {c: ride_signals_from_dir(Path("out/propios") / c) for c in ann}
    base = load_config("rules")
    combos = list(itertools.product(*GRID.values()))
    # hits[combo][clip] = (exact hits, family hits, n)
    hits: list[dict[str, tuple[int, int, int]]] = []
    for combo in combos:
        cfg = copy.deepcopy(base)
        for path, v in zip(GRID, combo, strict=True):
            setp(cfg, path, v)
        per: dict[str, tuple[int, int, int]] = {}
        for clip, rows in ann.items():
            sig = sigs[clip]
            if sig is None:
                continue
            segs = []
            for m in label_ride(sig, cfg):
                i0 = int(np.searchsorted(sig.frames, m.start))
                i1 = int(np.searchsorted(sig.frames, min(m.end, int(sig.frames[-1]))))
                segs.append((m.label, float(sig.t[i0]), float(sig.t[i1])))
            ex = fa = 0
            for r in rows:
                a, b = float(r["inicio_s"]) - 0.3, float(r["fin_s"]) + 0.3
                labs = [lab for lab, t0, t1 in segs if t0 <= b and t1 >= a]
                k = r["maniobra"].replace("closeout_", "")
                ex += k in labs
                fa += FAMILY.get(k, k) in {FAMILY.get(x, x) for x in labs}
            per[clip] = (ex, fa, len(rows))
        hits.append(per)
    clips = sorted(hits[0])
    fixed = combos.index(tuple(
        base[p[0]][p[1]] if len(p) == 2 else base[p[0]][p[1]][p[2]] for p in GRID
    ))  # fmt: skip
    tot = sum(hits[fixed][c][2] for c in clips)
    fx = sum(hits[fixed][c][0] for c in clips)
    ff = sum(hits[fixed][c][1] for c in clips)
    lo_ex = lo_fa = 0
    chosen = []
    for c in clips:
        others = [x for x in clips if x != c]
        best = max(range(len(combos)), key=lambda i: sum(hits[i][o][0] for o in others))
        chosen.append(combos[best])
        lo_ex += hits[best][c][0]
        lo_fa += hits[best][c][1]
    print(f"{len(clips)} videos, {tot} coach manoeuvres")
    print(f"configured thresholds, all videos (optimistic): exact {100 * fx / tot:.0f} %, "
          f"family {100 * ff / tot:.0f} %")  # fmt: skip
    print(f"tuned leaving each video out (honest):          exact {100 * lo_ex / tot:.0f} %, "
          f"family {100 * lo_fa / tot:.0f} %")  # fmt: skip
    names = [".".join(p) for p in GRID]
    for j, n in enumerate(names):
        vals = [c[j] for c in chosen]
        print(f"  {n}: chosen {sorted(set(vals))} (configured {combos[fixed][j]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
