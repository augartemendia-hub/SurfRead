"""What does the pose model rely on? Permutation importance by group of features.

    uv run python eval/importancia_pose.py [--hf out/eval_hf_ola6] [--own out/propios_clips]

The pose-sequence model (``config/maneuver_model.yaml`` weights) is scored on the public test
and on the own clips; then each group of input columns of ``frame_features`` is swapped between
clips (a random permutation of the clips, the donor sequence resampled to the receiver's length),
which breaks its link to the label while keeping its distribution. The drop in accuracy (mean of
10 permutations) is the group's importance: a global, model-agnostic attribution in the spirit
of SHAP (Breiman's permutation importance). Groups: keypoints, keypoint visibility, body signals
(torso angle, knee flexion, hip height, shoulder-hip rotation, stance), box (aspect, size),
camera-compensated motion (vx, vy), wave (distance below the crest, its validity, foam, face).
No API calls.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ablacion_ola import feats

from surfread.config import load_config, resolve_repo_path
from surfread.eval_hf import is_correct, load_eval_config, load_split_clips
from surfread.maneuvers.learned import FloatArray, PoseClassifier, resample

GROUPS = {
    "keypoints": range(0, 52),
    "visibility": range(52, 78),
    "body signals": range(78, 84),
    "box": range(84, 86),
    "motion": range(86, 88),
    "wave": range(88, 92),
}


def accuracy(model: PoseClassifier, xs: list[FloatArray | None], classes_true: list[str],
             label_map: dict[str, str], cfg: dict[str, Any]) -> float:  # fmt: skip
    hits = [
        x is not None and is_correct(c, str(label_map[model.predict_features(x).label]), cfg)
        for x, c in zip(xs, classes_true, strict=True)
    ]
    return float(np.mean(hits))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hf", type=Path, default=Path("out/eval_hf_ola6"))
    ap.add_argument("--own", type=Path, default=Path("out/propios_clips"))
    ap.add_argument("--reps", type=int, default=10)
    args = ap.parse_args(argv)
    mcfg = load_config("maneuver_model")
    classes = sorted(mcfg["label_map"])
    model = PoseClassifier.load(resolve_repo_path(str(mcfg["weights"])))
    cfg = load_eval_config()
    cfg["out"] = resolve_repo_path(str(args.hf))
    sets = {"public test": load_split_clips("test", cfg, classes)}
    own_cfg = {
        **cfg,
        "root": resolve_repo_path("data/propios_clips"),
        "out": resolve_repo_path(str(args.own)),
    }
    sets["own clips"] = load_split_clips("test", own_cfg, classes)
    rng = np.random.default_rng(0)
    print("| group | " + " | ".join(f"{k} drop" for k in sets) + " |")
    print("|---|" + "---|" * len(sets))
    base = {}
    data = {}
    for k, items in sets.items():
        xs = feats(items, mcfg)
        ys = [it.result.clase for it in items]
        data[k] = (xs, ys)
        base[k] = accuracy(model, xs, ys, mcfg["label_map"], cfg)
    print("| (none: accuracy) | " + " | ".join(f"{100 * base[k]:.0f} %" for k in sets) + " |")
    for g, cols in GROUPS.items():
        cells = []
        for k in sets:
            xs, ys = data[k]
            ok = [i for i, x in enumerate(xs) if x is not None]
            drops = []
            for _ in range(args.reps):
                perm = rng.permutation(ok)
                xs2: list[FloatArray | None] = list(xs)
                for i, j in zip(ok, perm, strict=True):
                    xi, xj = xs[i], xs[j]
                    assert xi is not None and xj is not None
                    y = xi.copy()
                    y[:, list(cols)] = resample(xj[:, list(cols)], len(xi))
                    xs2[i] = y
                drops.append(base[k] - accuracy(model, xs2, ys, mcfg["label_map"], cfg))
            cells.append(f"{100 * np.mean(drops):.0f} ± {100 * np.std(drops):.0f} pts")
        print(f"| {g} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
