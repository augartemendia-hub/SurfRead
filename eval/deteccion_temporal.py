"""Temporal detection on the own full rides: precision, recall and F1 at tIoU thresholds.

    uv run python eval/deteccion_temporal.py [--anot data/labels/anotacion_propios_Axier.csv]

The lenient score of ``reglas_lovo.py`` counts a coach manoeuvre as found if *any* rule segment
of the right label overlaps it (+/- 0.3 s). Here the standard temporal-action-detection protocol
is used instead: each rule segment may match at most one coach segment (greedy, highest temporal
IoU first) and a match needs tIoU >= tau, tau in {0.1, 0.3, 0.5}. Unmatched rule segments are
false positives, unmatched coach segments false negatives. Three levels:

- ``segment``: any manoeuvre vs any manoeuvre (is the timing right?),
- ``family``: the label family must agree (top family = top turn, snap, re-entry...),
- ``exact``: the label must agree.

The rules give no confidence score, so instead of mAP (which ranks detections) the table gives
precision, recall and F1 (with constant scores, AP reduces to precision x recall). 95 % intervals
by bootstrapping the videos. Also: a *label-blind* baseline (the same segments, all labelled
``bottom_turn``, the coach's most frequent class) and the thresholds tuned leaving one video out
(``reglas_lovo.GRID``, chosen by F1 at tIoU 0.3). Uses ``out/propios/<clip>``. No API calls.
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
from reglas_lovo import FAMILY, GRID, setp

from surfread.config import load_config
from surfread.maneuvers.rules import label_ride

TAUS = (0.1, 0.3, 0.5)
LEVELS = ("segment", "family", "exact")
Seg = tuple[str, float, float]


def tiou(a: Seg, b: Seg) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[1], b[1]))
    union = max(a[2], b[2]) - min(a[1], b[1])
    return inter / union if union > 0 else 0.0


def same(level: str, gt: str, pr: str) -> bool:
    if level == "segment":
        return True
    gt = gt.replace("closeout_", "")
    if level == "exact":
        return gt == pr or (gt == "giro" and pr == "turn")
    return FAMILY.get(gt, gt) == FAMILY.get(pr, pr)


def match(gts: list[Seg], prs: list[Seg], tau: float, level: str) -> tuple[int, int, int]:
    """(TP, FP, FN) with greedy one-to-one matching by decreasing tIoU."""
    pairs = sorted(
        ((tiou(g, p), i, j) for i, g in enumerate(gts) for j, p in enumerate(prs)
         if same(level, g[0], p[0])),
        reverse=True,
    )  # fmt: skip
    used_g: set[int] = set()
    used_p: set[int] = set()
    for v, i, j in pairs:
        if v < tau:
            break
        if i in used_g or j in used_p:
            continue
        used_g.add(i)
        used_p.add(j)
    tp = len(used_g)
    return tp, len(prs) - tp, len(gts) - tp


def f1(c: np.ndarray) -> tuple[float, float, float]:
    tp, fp, fn = (float(v) for v in c)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def load_annotation(path: Path) -> dict[str, list[Seg]]:
    ann: dict[str, list[Seg]] = defaultdict(list)
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["maniobra"] in ("sin_anotar", "otra") or r["clip"].startswith("C7B95"):
                continue
            ann[r["clip"]].append((r["maniobra"], float(r["inicio_s"]), float(r["fin_s"])))
    return ann


NOT_MANOEUVRES = {"bombeo", "caida", "fade"}  # pumping, falls: not marked by the coach


def rule_segments(sig: Any, cfg: dict[str, Any]) -> list[Seg]:
    segs = []
    for m in label_ride(sig, cfg):
        if m.label in NOT_MANOEUVRES:
            continue
        i0 = int(np.searchsorted(sig.frames, m.start))
        i1 = int(np.searchsorted(sig.frames, min(m.end, int(sig.frames[-1]))))
        segs.append((m.label, float(sig.t[i0]), float(sig.t[i1])))
    return segs


Counts = dict[tuple[str, float], dict[str, np.ndarray]]


def counts(ann: dict[str, list[Seg]], pred: dict[str, list[Seg]]) -> Counts:
    out: Counts = {}
    for lv, tau in itertools.product(LEVELS, TAUS):
        out[lv, tau] = {c: np.array(match(ann[c], pred[c], tau, lv)) for c in pred}
    return out


def boot_ci(per: dict[str, np.ndarray], n: int = 2000) -> tuple[float, float]:
    clips = sorted(per)
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(n):
        pick = rng.choice(len(clips), len(clips), replace=True)
        vals.append(f1(sum((per[clips[i]] for i in pick), np.zeros(3)))[2])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--anot", type=Path, default=Path("data/labels/anotacion_propios_Axier.csv"))
    args = ap.parse_args(argv)
    ann = load_annotation(args.anot)
    sigs = {c: ride_signals_from_dir(Path("out/propios") / c) for c in ann}
    clips = sorted(c for c in ann if sigs[c] is not None)
    base = load_config("rules")
    pred = {c: rule_segments(sigs[c], base) for c in clips}
    blind = {c: [("bottom_turn", a, b) for _, a, b in pred[c]] for c in clips}
    n_gt = sum(len(ann[c]) for c in clips)
    n_pr = sum(len(pred[c]) for c in clips)
    print(f"{len(clips)} videos, {n_gt} coach manoeuvres, {n_pr} rule segments")

    tables = {"rules (configured)": counts(ann, pred), "label-blind (all bottom_turn)":
              counts(ann, blind)}  # fmt: skip

    # Thresholds tuned leaving one video out, by exact F1 at tIoU 0.3.
    combos = list(itertools.product(*GRID.values()))
    per_combo = []
    for combo in combos:
        cfg = copy.deepcopy(base)
        for path, v in zip(GRID, combo, strict=True):
            setp(cfg, path, v)
        per_combo.append(counts(ann, {c: rule_segments(sigs[c], cfg) for c in clips}))
    lovo: Counts = {k: {} for k in per_combo[0]}
    for c in clips:
        others = [o for o in clips if o != c]
        best = max(
            range(len(combos)),
            key=lambda i: f1(sum((per_combo[i]["exact", 0.3][o] for o in others), np.zeros(3)))[2],
        )
        for k in lovo:
            lovo[k][c] = per_combo[best][k][c]
    tables["rules (LOVO-tuned)"] = lovo

    print("| method | level | " + " | ".join(f"tIoU {t}: P / R / F1" for t in TAUS) + " |")
    print("|---|---|" + "---|" * len(TAUS))
    for name, tab in tables.items():
        for lv in LEVELS:
            cells = []
            for tau in TAUS:
                per = tab[lv, tau]
                p, r, f = f1(sum(per.values(), np.zeros(3)))
                lo, hi = boot_ci(per)
                cells.append(f"{100 * p:.0f} / {100 * r:.0f} / **{100 * f:.0f}** "
                             f"[{100 * lo:.0f}-{100 * hi:.0f}]")  # fmt: skip
            print(f"| {name} | {lv} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
