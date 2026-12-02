# ruff: noqa: E501, N806  (report tables; X, y as in scikit-learn)
"""Learned baselines on the own rides, both evaluated leaving one video out (reviewers R1, R3).

    uv run --with scikit-learn python eval/baselines_aprendidos.py

1. **Interpretable learned labeller.** The same turn segments and the same features the rules use
   (``segment_turns``: height on the face, stall, heading change, duration, foam, turn rate,
   back-and-forth, ...). For the segments that match a coach manoeuvre (tIoU >= 0.3) the target is
   the coach's class. A shallow decision tree (depth 3) and a sparse (L1) logistic regression are
   trained on the other videos and label the held-out video's segments. Score: class agreement on
   matched segments, next to the rules' on the same segments.
2. **Learned temporal detector.** Per-frame signals of the ride (height on the face, its velocity,
   speed, heading rate, foam, hip height, box aspect, crest validity) with a +/-0.5 s context
   window; a gradient-boosted classifier predicts the coach class or "none" per frame (trained on
   the other videos), the frame labels are smoothed (0.3 s median) and runs longer than 0.3 s
   become segments. Scored like the rules (``deteccion_temporal``, tIoU 0.3).

No API calls.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deteccion_temporal import FAMILY, load_annotation, match, rule_segments, tiou
from evaluar_modelos import ride_signals_from_dir

from surfread.config import load_config
from surfread.maneuvers.rules import _fill_nan, face_position, segment_turns, wave_velocities

FEATS = ["face_pos", "stall_s", "turn_angle_deg", "core_s", "duration_s", "foam", "peak_rate_deg_s",
         "back_s", "lip_at_peak", "attack_deg", "along_speed", "reverse_s", "torso_max_deg"]  # fmt: skip


def fam(x: str) -> str:
    x = x.replace("closeout_", "")
    return FAMILY.get(x, x)


def f1(c: np.ndarray) -> float:
    return 100 * 2 * c[0] / max(2 * c[0] + c[1] + c[2], 1)


def main() -> int:
    from scipy.ndimage import median_filter
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier, export_text

    ann = load_annotation(Path("data/labels/anotacion_propios_Axier.csv"))
    cfg = load_config("rules")
    sigs = {c: ride_signals_from_dir(Path("out/propios") / c) for c in ann}
    clips = [c for c in sorted(ann) if sigs[c] is not None]

    # ---- 1. interpretable labeller on the rules' segments
    rows = []  # (clip, features, coach class, rules class)
    for c in clips:
        sig = sigs[c]
        rule = rule_segments(sig, cfg)
        for m in segment_turns(sig, cfg):
            i0 = int(np.searchsorted(sig.frames, m.start))
            i1 = int(np.searchsorted(sig.frames, min(m.end, int(sig.frames[-1]))))
            seg = ("?", float(sig.t[i0]), float(sig.t[i1]))
            g = max(ann[c], key=lambda g: tiou(g, seg), default=None)
            if g is None or tiou(g, seg) < 0.3:
                continue
            r = max(rule, key=lambda s: tiou(s, seg), default=None)
            rlab = fam(r[0]) if r is not None and tiou(r, seg) >= 0.5 else "none"
            x = [float(m.features.get(k, np.nan)) for k in FEATS] + [
                1.0 if m.kind == "bottom" else 0.0
            ]
            rows.append((c, x, fam(g[0]), rlab))
    X = np.nan_to_num(np.array([r[1] for r in rows]), nan=0.0)
    y = np.array([r[2] for r in rows])
    vid = np.array([r[0] for r in rows])
    rules_ok = np.array([r[3] == r[2] for r in rows])
    print(f"1. {len(rows)} turn segments matching a coach manoeuvre; classes {dict(Counter(y))}")
    for name, make in (
        (
            "decision tree (depth 3)",
            lambda: DecisionTreeClassifier(max_depth=3, min_samples_leaf=3, random_state=0),
        ),
        (
            "sparse logistic (L1)",
            lambda: make_pipeline(
                StandardScaler(),
                LogisticRegression(penalty="l1", solver="saga", C=0.5, max_iter=5000),
            ),
        ),
    ):
        pred = np.empty(len(y), dtype=object)
        for v in sorted(set(vid)):
            tr = vid != v
            mdl = make().fit(X[tr], y[tr])
            pred[~tr] = mdl.predict(X[~tr])
        print(f"   {name}: class agreement {100 * (pred == y).mean():.0f} % (leave one video out)")
    print(f"   rules on the same segments: {100 * rules_ok.mean():.0f} %")
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=3, random_state=0).fit(X, y)
    print("   tree trained on all videos (for reading):")
    print("   " + export_text(tree, feature_names=[*FEATS, "is_bottom"]).replace("\n", "\n   "))

    # ---- 2. learned temporal detector
    def frame_feats(sig: object) -> np.ndarray:
        fps = sig.fps if sig.fps > 0 else 25.0
        pos = face_position(sig, cfg)
        if pos is None:
            pos = np.asarray(sig.lip, float)
        pos = _fill_nan(np.asarray(pos, float))
        along, up = wave_velocities(sig, cfg)
        speed = np.hypot(along, up)
        heading = np.unwrap(np.arctan2(up, along))
        rate = np.abs(np.gradient(heading)) * fps
        cols = [pos, np.gradient(pos) * fps, speed, rate, _fill_nan(np.asarray(sig.foam, float)),
                np.isfinite(np.asarray(sig.lip, float)).astype(float)]  # fmt: skip
        for extra in (sig.hip_height, sig.box_aspect):
            cols.append(
                _fill_nan(np.asarray(extra, float)) if extra is not None else np.zeros(len(pos))
            )
        base = np.stack(cols, 1)
        k = max(1, round(0.5 * fps))
        shifted = [np.roll(base, s, axis=0) for s in (-k, -k // 2, k // 2, k)]
        return np.concatenate([base, *shifted], 1)

    data = {}
    for c in clips:
        sig = sigs[c]
        Xf = frame_feats(sig)
        yf = np.array(["none"] * len(sig.t), dtype=object)
        for g in ann[c]:
            yf[(sig.t >= g[1]) & (sig.t <= g[2])] = fam(g[0])
        data[c] = (Xf, yf, sig)
    tot = {lv: np.zeros(3) for lv in ("segment", "family")}
    rule_tot = {lv: np.zeros(3) for lv in ("segment", "family")}
    for c in clips:
        Xtr = np.concatenate([data[o][0] for o in clips if o != c])
        ytr = np.concatenate([data[o][1] for o in clips if o != c])
        clf = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.1, class_weight="balanced", random_state=0
        )
        clf.fit(Xtr, ytr)
        Xf, _, sig = data[c]
        lab = clf.predict(Xf)
        fps = sig.fps if sig.fps > 0 else 25.0
        codes = {k: i for i, k in enumerate(sorted(set(lab)))}
        inv = {i: k for k, i in codes.items()}
        sm = median_filter(np.array([codes[x] for x in lab]), size=max(1, round(0.3 * fps)))
        segs, start = [], 0
        for i in range(1, len(sm) + 1):
            if i == len(sm) or sm[i] != sm[start]:
                name = inv[int(sm[start])]
                if name != "none" and (i - start) / fps >= 0.3:
                    segs.append((name, float(sig.t[start]), float(sig.t[i - 1])))
                start = i
        gts = [(fam(g[0]), g[1], g[2]) for g in ann[c]]
        for lv in tot:
            tot[lv] += np.array(match(gts, segs, 0.3, lv))
            rule_tot[lv] += np.array(match(ann[c], rule_segments(sig, cfg), 0.3, lv))
    print(
        "2. learned temporal detector (gradient boosting per frame, leave one video out), F1 at tIoU 0.3:"
    )
    print(
        f"   any {f1(tot['segment']):.0f} %, class {f1(tot['family']):.0f} %   (rules: any {f1(rule_tot['segment']):.0f} %, class {f1(rule_tot['family']):.0f} %)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
