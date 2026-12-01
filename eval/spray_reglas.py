# ruff: noqa: E501  (scratch-style evaluation tables)
"""Does the automatic spray improve the snap rule on the own rides? (leave one video out)

    uv run python eval/spray_reglas.py

For every own ride annotated by the coach, the spray amount (``surfread.spray``) is computed
on every other frame of the SurfRead track and cached in ``out/propios/<clip>/spray_lovo.csv``,
**with the detector head trained without that video** (``out/spray/lovo_w.npz`` from
``eval/spray_detector.py``; videos the head never saw use the head trained on all). Then the
rules are run with each snap rule of ``top_turn.snap_rule`` (stall, spray, either, both) and
spray thresholds, and scored as temporal detection at tIoU 0.3 (``deteccion_temporal.py``):
exact F1, and the snap / top-turn confusion of matched pairs. The threshold of each spray rule
is also chosen leaving one video out. No API calls.
"""

from __future__ import annotations

import copy
import csv
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deteccion_temporal import load_annotation, match, rule_segments, tiou
from evaluar_modelos import ride_signals_from_dir
from spray import boxes

from surfread.config import load_config, resolve_repo_path
from surfread.spray import GRID, PatchFeatures, crop_square

RUNS = Path("out/propios")
THRS = (0.2, 0.3, 0.4, 0.6, 0.8)


def video_of(clip: str) -> Path:
    return next(p for p in Path("data/propios").iterdir() if p.stem == clip)


def spray_series(clip: str, feats: PatchFeatures, w: np.ndarray, b: float, k: float) -> Path:
    out = RUNS / clip / "spray_lovo.csv"
    if out.exists():
        return out
    bx = boxes(RUNS / clip / "track.csv")
    cap = cv2.VideoCapture(str(video_of(clip)))
    idx, crops, f = [], [], 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if f % 2 == 0 and f in bx:
            idx.append(f)
            crops.append(crop_square(img, bx[f], k)[0])
        f += 1
    cap.release()
    vals = []
    for i in range(0, len(crops), 32):
        z = feats(crops[i : i + 32]) @ w + b
        vals.append((1 / (1 + np.exp(-z))).sum(axis=1) * (k / GRID) ** 2 / 0.5)
    amount = np.concatenate(vals) if vals else np.array([])
    with out.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["frame", "spray"])
        wr.writerows([[i, f"{a:.3f}"] for i, a in zip(idx, amount, strict=True)])
    return out


def with_spray(sig, path: Path):  # type: ignore[no-untyped-def]
    with path.open(encoding="utf-8") as fh:
        d = {int(r["frame"]): float(r["spray"]) for r in csv.DictReader(fh)}
    fr = np.array(sorted(d))
    vals = np.array([d[i] for i in fr])
    sp = np.interp(sig.frames, fr, vals, left=np.nan, right=np.nan) if len(fr) > 1 else None
    sig2 = copy.copy(sig)
    sig2.spray = sp
    return sig2


def score(ann, sigs, cfg, clips):  # type: ignore[no-untyped-def]
    tot = np.zeros(3)
    conf: Counter[tuple[str, str]] = Counter()
    per = {}
    for c in clips:
        segs = rule_segments(sigs[c], cfg)
        r = np.array(match(ann[c], segs, 0.3, "exact"))
        per[c] = r
        tot += r
        for g in ann[c]:
            if g[0] not in ("snap", "top_turn"):
                continue
            best = max(segs, key=lambda s: tiou(g, s), default=None)
            if best is not None and tiou(g, best) >= 0.3 and best[0] in ("snap", "top_turn"):
                conf[(g[0], best[0])] += 1
    return tot, conf, per


def f1(c: np.ndarray) -> float:
    return 100 * 2 * c[0] / max(2 * c[0] + c[1] + c[2], 1)


def main() -> int:
    ann = load_annotation(Path("data/labels/anotacion_propios_Axier.csv"))
    rules = load_config("rules")
    k = float(rules["spray"]["crop_boxes"])
    lw = np.load(resolve_repo_path("out/spray/lovo_w.npz"))
    allw = np.load(resolve_repo_path(str(rules["spray"]["weights"])))
    feats = PatchFeatures(load_config("wavecam"))
    sigs = {}
    for c in sorted(ann):
        sig = ride_signals_from_dir(RUNS / c)
        if sig is None:
            continue
        w, b = (
            (lw[f"w_{c}"], float(lw[f"b_{c}"]))
            if f"w_{c}" in lw.files
            else (allw["w"], float(allw["b"]))
        )
        sigs[c] = with_spray(sig, spray_series(c, feats, w, b, k))
    clips = sorted(sigs)
    print(f"{len(clips)} rides")
    print("| snap rule | spray >= s | exact F1 | snap->snap | snap->top | top->top | top->snap |")
    print("|---|---|---|---|---|---|---|")
    results = {}
    for mode in ("stall", "spray", "either", "both"):
        for t in THRS if mode != "stall" else (None,):
            cfg = copy.deepcopy(rules)
            cfg["top_turn"]["snap_rule"] = mode
            if t is not None:
                cfg["top_turn"]["snap_min_spray_s"] = t
            tot, conf, per = score(ann, sigs, cfg, clips)
            results[(mode, t)] = per
            print(f"| {mode} | {t if t is not None else '-'} | {f1(tot):.0f} | {conf['snap', 'snap']} | "
                  f"{conf['snap', 'top_turn']} | {conf['top_turn', 'top_turn']} | {conf['top_turn', 'snap']} |")  # fmt: skip
    for mode in ("spray", "either", "both"):
        tot = np.zeros(3)
        for c in clips:
            others = [o for o in clips if o != c]
            best = max(
                THRS, key=lambda t: f1(sum((results[(mode, t)][o] for o in others), np.zeros(3)))
            )
            tot += results[(mode, best)][c]
        print(f"{mode}: threshold chosen leaving one video out -> exact F1 {f1(tot):.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
