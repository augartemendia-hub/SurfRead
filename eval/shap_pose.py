"""Exact Shapley values (SHAP) of the pose model, by group of input features.

    uv run python eval/shap_pose.py [--hf out/eval_hf_ola6] [--own out/propios_clips]

For each clip, the value of a coalition S of feature groups is the model's probability of the
class it predicts with all groups, when the groups outside S are replaced by their mean over the
public train frames ("absent"). With 6 groups there are 2^6 = 64 coalitions, so the Shapley
values are computed exactly (no sampling, no ``shap`` package):

    phi_g = sum over S not containing g of |S|! (G-|S|-1)! / G! * (v(S + g) - v(S)).

They add up to v(all) - v(none) per clip (local accuracy). Prints, for the public test and the
own clips, the mean |phi| of each group, its share, and how often it is the top group; and the
Spearman rank agreement with the permutation importance of ``importancia_pose.py`` when given
(``--perm``). No API calls.
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ablacion_ola import feats
from importancia_pose import GROUPS

from surfread.config import load_config, resolve_repo_path
from surfread.eval_hf import load_eval_config, load_split_clips
from surfread.maneuvers.learned import FloatArray, PoseClassifier


def shapley(model: PoseClassifier, x: FloatArray, base: FloatArray) -> np.ndarray:
    names = list(GROUPS)
    g = len(names)
    full = model.predict_features(x)
    target = full.label
    cache: dict[frozenset[int], float] = {}

    def v(s: frozenset[int]) -> float:
        if s not in cache:
            y = x.copy()
            for k in range(g):
                if k not in s:
                    cols = list(GROUPS[names[k]])
                    y[:, cols] = base[cols]
            cache[s] = float(model.predict_features(y).probs[target])
        return cache[s]

    phi = np.zeros(g)
    for k in range(g):
        others = [i for i in range(g) if i != k]
        for r in range(g):
            for sub in itertools.combinations(others, r):
                s = frozenset(sub)
                w = math.factorial(r) * math.factorial(g - r - 1) / math.factorial(g)
                phi[k] += w * (v(s | {k}) - v(s))
    return phi


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hf", type=Path, default=Path("out/eval_hf_ola6"))
    ap.add_argument("--own", type=Path, default=Path("out/propios_clips"))
    ap.add_argument(
        "--perm", type=str, default="", help="permutation drops on the public test, comma-separated"
    )
    args = ap.parse_args(argv)
    mcfg = load_config("maneuver_model")
    classes = sorted(mcfg["label_map"])
    model = PoseClassifier.load(resolve_repo_path(str(mcfg["weights"])))
    cfg = load_eval_config()
    cfg["out"] = resolve_repo_path(str(args.hf))
    train_x = [x for x in feats(load_split_clips("train", cfg, classes), mcfg) if x is not None]
    base = np.concatenate(train_x).mean(axis=0)
    own_cfg = {
        **cfg,
        "root": resolve_repo_path("data/propios_clips"),
        "out": resolve_repo_path(str(args.own)),
    }
    sets = {
        "public test": load_split_clips("test", cfg, classes),
        "own clips": load_split_clips("test", own_cfg, classes),
    }
    names = list(GROUPS)
    summary = {}
    for k, items in sets.items():
        phis = np.array([shapley(model, x, base) for x in feats(items, mcfg) if x is not None])
        mag = np.abs(phis).mean(0)
        top = np.bincount(np.abs(phis).argmax(1), minlength=len(names)) / len(phis)
        summary[k] = mag
        print(f"{k} ({len(phis)} clips): mean |phi| (share) · top group")
        for i, n in enumerate(names):
            print(f"  {n:13s} {mag[i]:.3f} ({100 * mag[i] / mag.sum():.0f} %) · top in "
                  f"{100 * top[i]:.0f} %")  # fmt: skip
    if args.perm:
        perm = np.array([float(v) for v in args.perm.split(",")])
        rs = np.argsort(np.argsort(-summary["public test"]))
        rp = np.argsort(np.argsort(-perm))
        rho = 1 - 6 * np.sum((rs - rp) ** 2) / (len(rs) * (len(rs) ** 2 - 1))
        print(f"Spearman rank agreement SHAP vs permutation (public test): {rho:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
