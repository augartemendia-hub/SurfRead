"""Ablation: the same pose-sequence model with and without the wave signals.

    uv run python eval/ablacion_ola.py [--hf out/eval_hf_ola6] [--own out/propios_clips] [--seeds 3]

Per-frame features of ``surfread.maneuvers.learned.frame_features`` (92 columns): pose (keypoints,
visibility, body signals: 84), box and camera-compensated motion (aspect, size, vx, vy: 4) and
**wave** (distance below the crest, its validity, foam and unbroken face around the surfer: 4).
Variants, same network, same training (``train``), several seeds:

- ``pose + motion + wave`` (the model used by SurfRead),
- ``pose + motion`` (wave columns zeroed),
- ``pose only`` (motion and wave zeroed: what a skeleton model sees).

Trained on the public train split, epoch on public val; scored on public test and on the own
clips (accuracy and balanced accuracy, mean ± sd over seeds). No API calls.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from surfread.config import load_config, resolve_repo_path
from surfread.eval_hf import NO_TRACK, SplitClip, is_correct, load_eval_config, load_split_clips
from surfread.maneuvers.learned import FloatArray, frame_features, from_dir, train

N_POSE, N_MOTION, N_WAVE = 84, 4, 4
VARIANTS = {
    "pose + motion + wave": [],
    "pose + motion": list(range(N_POSE + N_MOTION, N_POSE + N_MOTION + N_WAVE)),
    "pose only": list(range(N_POSE, N_POSE + N_MOTION + N_WAVE)),
}


def feats(items: list[SplitClip], mcfg: dict[str, Any]) -> list[FloatArray | None]:
    out: list[FloatArray | None] = []
    for it in items:
        c = from_dir(it.out_dir) if it.result.pred != NO_TRACK else None
        out.append(frame_features(c, mcfg) if c is not None else None)
    return out


def masked(xs: list[FloatArray | None], cols: list[int]) -> list[FloatArray | None]:
    out: list[FloatArray | None] = []
    for x in xs:
        if x is None:
            out.append(None)
            continue
        y = x.copy()
        y[:, cols] = 0.0
        out.append(y)
    return out


def score(
    items: list[SplitClip], preds: list[str | None], cfg: dict[str, Any]
) -> tuple[float, float]:
    labels = np.array([it.result.clase for it in items])
    hits = np.array(
        [
            p is not None and is_correct(it.result.clase, p, cfg)
            for it, p in zip(items, preds, strict=True)
        ],
        dtype=float,
    )
    bal = float(np.mean([hits[labels == c].mean() for c in sorted(set(labels))]))
    return float(hits.mean()), bal


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hf", type=Path, default=Path("out/eval_hf_ola6"))
    ap.add_argument("--own", type=Path, default=Path("out/propios_clips"))
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args(argv)
    mcfg = load_config("maneuver_model")
    classes = sorted(mcfg["label_map"])
    cfg = load_eval_config()
    cfg["out"] = resolve_repo_path(str(args.hf))
    split = {s: load_split_clips(s, cfg, classes) for s in ("train", "val", "test")}
    own_cfg = {
        **cfg,
        "root": resolve_repo_path("data/propios_clips"),
        "out": resolve_repo_path(str(args.own)),
    }
    own = load_split_clips("test", own_cfg, classes)
    f = {s: feats(its, mcfg) for s, its in split.items()}
    f_own = feats(own, mcfg)
    d = next(x.shape[1] for x in f["train"] if x is not None)
    assert d == N_POSE + N_MOTION + N_WAVE, d

    print("| variant | public test acc | bal | own acc | bal |")
    print("|---|---|---|---|---|")
    for name, cols in VARIANTS.items():
        res = []
        for seed in range(args.seeds):
            c2 = copy.deepcopy(mcfg)
            c2["train"]["seed"] = 7 + seed
            tr = [
                (x, it.label)
                for x, it in zip(masked(f["train"], cols), split["train"], strict=True)
                if x is not None
            ]
            va = [
                (x, it.label)
                for x, it in zip(masked(f["val"], cols), split["val"], strict=True)
                if x is not None
            ]
            model, _ = train(
                [x for x, _ in tr],
                [y for _, y in tr],
                [x for x, _ in va],
                [y for _, y in va],
                classes,
                c2,
            )

            def predict(xs: list[FloatArray | None], model: Any = model) -> list[str | None]:
                return [
                    None if x is None else str(mcfg["label_map"][model.predict_features(x).label])
                    for x in xs
                ]

            res.append(
                (
                    *score(split["test"], predict(masked(f["test"], cols)), cfg),
                    *score(own, predict(masked(f_own, cols)), cfg),
                )
            )
        r = 100 * np.array(res)
        m, s = r.mean(0), r.std(0)
        cells = " | ".join(f"{m[i]:.0f} ± {s[i]:.0f} %" for i in range(4))
        print(f"| {name} | {cells} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
