# ruff: noqa: E501  (report tables)
"""Where are the manoeuvres lost? Error breakdown of the temporal detection on own rides.

    uv run python eval/errores_deteccion.py

Same matching as ``deteccion_temporal.py`` (any label, tIoU >= 0.3, one to one). Each coach
manoeuvre that is not matched is put in one cause:

- ``no segment``: no SurfRead segment overlaps it at all;
- ``merged``: the overlapping segment was matched to another coach manoeuvre (SurfRead made one
  segment of two manoeuvres);
- ``boundaries``: a free segment overlaps it but with tIoU < 0.3 (start / end differ);

and, for the ``no segment`` ones, what SurfRead saw then: surfer tracked (share of frames with
the detected main track), crest known, and whether SurfRead was inside another segment's gap
or before the take-off / after the last segment. Each SurfRead segment that is not matched is
``extra`` (overlaps nothing), ``split`` (overlaps a coach manoeuvre already matched) or
``boundaries``. By coach class. No API calls.
"""

from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deteccion_temporal import Seg, load_annotation, rule_segments, tiou
from evaluar_modelos import ride_signals_from_dir

from surfread.config import load_config

RUNS = Path("out/propios")


def pairs(
    gts: list[Seg], prs: list[Seg], tau: float = 0.3
) -> tuple[dict[int, int], dict[int, int]]:
    cand = sorted(
        ((tiou(g, p), i, j) for i, g in enumerate(gts) for j, p in enumerate(prs)), reverse=True
    )
    g2p: dict[int, int] = {}
    p2g: dict[int, int] = {}
    for v, i, j in cand:
        if v < tau:
            break
        if i in g2p or j in p2g:
            continue
        g2p[i] = j
        p2g[j] = i
    return g2p, p2g


def overlap(a: Seg, b: Seg) -> bool:
    return min(a[2], b[2]) > max(a[1], b[1])


def coverage(clip: str, t0: float, t1: float) -> tuple[float, float]:
    """(share of frames with the detected main track, share with a known crest) in [t0, t1]."""
    tr = list(csv.DictReader((RUNS / clip / "track.csv").open(encoding="utf-8")))
    wv = list(csv.DictReader((RUNS / clip / "wave.csv").open(encoding="utf-8")))
    fps = (
        (len(wv) - 1) / max(float(wv[-1]["time_s"]) - float(wv[0]["time_s"]), 1e-6)
        if len(wv) > 1
        else 25.0
    )
    f0, f1 = int(t0 * fps), int(t1 * fps)
    n = max(f1 - f0 + 1, 1)
    det = sum(1 for r in tr if f0 <= int(r["frame"]) <= f1 and r.get("detected") == "1")
    crest = sum(1 for r in wv if f0 <= int(r["frame"]) <= f1 and r["lip_y"] not in ("", "nan"))
    return det / n, crest / n


def main() -> int:
    ann = load_annotation(Path("data/labels/anotacion_propios_Axier.csv"))
    cfg = load_config("rules")
    fn: Counter[str] = Counter()
    fn_cls: dict[str, Counter[str]] = defaultdict(Counter)
    fp: Counter[str] = Counter()
    fp_lab: dict[str, Counter[str]] = defaultdict(Counter)
    lost: list[tuple[str, Seg, float, float, str]] = []
    n_gt = n_pr = 0
    for clip in sorted(ann):
        sig = ride_signals_from_dir(RUNS / clip)
        if sig is None:
            continue
        gts, prs = ann[clip], rule_segments(sig, cfg)
        n_gt += len(gts)
        n_pr += len(prs)
        g2p, p2g = pairs(gts, prs)
        first = min((p[1] for p in prs), default=np.inf)
        last = max((p[2] for p in prs), default=-np.inf)
        for i, g in enumerate(gts):
            if i in g2p:
                fn["matched"] += 1
                fn_cls[g[0]]["matched"] += 1
                continue
            ov = [j for j, p in enumerate(prs) if overlap(g, p)]
            if not ov:
                cause = "no segment"
                det, crest = coverage(clip, g[1], g[2])
                where = (
                    "before first segment"
                    if g[2] <= first
                    else "after last segment"
                    if g[1] >= last
                    else "between segments"
                )
                lost.append((clip, g, det, crest, where))
            elif all(j in p2g for j in ov):
                cause = "merged"
            else:
                cause = "boundaries"
            fn[cause] += 1
            fn_cls[g[0]][cause] += 1
        for j, p in enumerate(prs):
            if j in p2g:
                continue
            ov = [i for i, g in enumerate(gts) if overlap(g, p)]
            cause = "extra" if not ov else "split" if all(i in g2p for i in ov) else "boundaries"
            fp[cause] += 1
            fp_lab[p[0]][cause] += 1
    print(f"{n_gt} coach manoeuvres, {n_pr} SurfRead segments (tIoU 0.3, any label)\n")
    print("Coach manoeuvres:", ", ".join(f"{k} {v}" for k, v in fn.most_common()))
    print(
        "\n| coach class | n | matched | no segment | merged | boundaries |\n|---|---|---|---|---|---|"
    )
    for c, cnt in sorted(fn_cls.items(), key=lambda kv: -sum(kv[1].values())):
        print(
            f"| {c} | {sum(cnt.values())} | {cnt['matched']} | {cnt['no segment']} | {cnt['merged']} | {cnt['boundaries']} |"
        )
    print("\nSurfRead segments not matched:", ", ".join(f"{k} {v}" for k, v in fp.most_common()))
    print("| SurfRead label | extra | split | boundaries |\n|---|---|---|---|")
    for lab, cnt in sorted(fp_lab.items(), key=lambda kv: -sum(kv[1].values())):
        print(f"| {lab} | {cnt['extra']} | {cnt['split']} | {cnt['boundaries']} |")
    print("\nNo segment at all — what SurfRead saw then:")
    where = Counter(w for *_, w in lost)
    print("  ", ", ".join(f"{k} {v}" for k, v in where.most_common()))
    det = np.array([d for _, _, d, _, _ in lost])
    crest = np.array([c for _, _, _, c, _ in lost])
    print(
        f"   surfer detected in < 50 % of its frames: {int((det < 0.5).sum())} of {len(lost)}; "
        f"crest known in < 50 %: {int((crest < 0.5).sum())}"
    )
    for clip, g, d, c, w in lost:
        print(
            f"   {clip[:12]:12s} {g[0]:18s} {g[1]:5.1f}-{g[2]:5.1f} s  surfer {100 * d:3.0f} %  crest {100 * c:3.0f} %  {w}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
