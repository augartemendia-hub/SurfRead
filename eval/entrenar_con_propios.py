"""Train the pose and video models with own footage too, leave-one-video-out.

    uv run python eval/entrenar_con_propios.py [--hf out/eval_hf_ola6] \
        [--root data/propios_clips] [--cache out/propios_clips] [--repeat 5]

For every source video of the own clips (the part of the clip name before ``__``): train the
pose model and the video head on the public train split plus the own clips of the *other*
videos (repeated ``--repeat`` times so they weigh against ~730 public clips), pick the epoch
on the public val split, and predict the clips of the held-out video. No own clip is ever
predicted by a model that saw it, nor any clip of its video. Fusion with the configured
weight. Prints the table of ``eval/evaluar_modelos.py`` (baselines, 95 % bootstrap
intervals) and writes ``<cache>/modelos_lovo.csv``. No API calls.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluar_modelos import bootstrap, rules_label

from surfread.config import load_config, resolve_repo_path
from surfread.eval_hf import NO_TRACK, SplitClip, is_correct, load_eval_config, load_split_clips
from surfread.maneuvers.learned import FloatArray, combine, frame_features, from_dir, train
from surfread.maneuvers.video_model import fuse, train_head


def features(items: list[SplitClip], mcfg: dict[str, Any]) -> list[FloatArray | None]:
    out: list[FloatArray | None] = []
    for it in items:
        c = from_dir(it.out_dir) if it.result.pred != NO_TRACK else None
        out.append(frame_features(c, mcfg) if c is not None else None)
    return out


def embeddings(items: list[SplitClip]) -> list[FloatArray]:
    return [np.load(it.out_dir / "video_emb.npy") for it in items]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hf", type=Path, default=Path("out/eval_hf_ola6"))
    ap.add_argument("--root", type=Path, default=Path("data/propios_clips"))
    ap.add_argument("--cache", type=Path, default=Path("out/propios_clips"))
    ap.add_argument("--repeat", type=int, default=5)
    args = ap.parse_args(argv)
    mcfg = load_config("maneuver_model")
    rules = load_config("rules")
    classes = sorted(mcfg["label_map"])
    w_pose = float(mcfg["fusion"]["w_pose"])

    hf = load_eval_config()
    hf["out"] = resolve_repo_path(str(args.hf))
    tr, va = (load_split_clips(s, hf, classes) for s in ("train", "val"))
    own_cfg = {**hf, "root": resolve_repo_path(str(args.root)),
               "out": resolve_repo_path(str(args.cache))}  # fmt: skip
    own = load_split_clips("test", own_cfg, classes)
    tr_f, va_f, own_f = features(tr, mcfg), features(va, mcfg), features(own, mcfg)
    tr_e, va_e, own_e = embeddings(tr), embeddings(va), embeddings(own)
    tr_y, va_y = [it.label for it in tr], [it.label for it in va]
    groups = [it.video.stem.split("__")[0] for it in own]
    print(f"public train {len(tr)} · val {len(va)} · own {len(own)} clips "
          f"in {len(set(groups))} videos")  # fmt: skip

    rows: list[dict[str, Any]] = []
    for g in sorted(set(groups)):
        test_i = [i for i, x in enumerate(groups) if x == g]
        train_i = [i for i, x in enumerate(groups) if x != g]
        ts = [s for s in tr_f if s is not None]
        ty = [y for s, y in zip(tr_f, tr_y, strict=True) if s is not None]
        for _ in range(args.repeat):
            for i in train_i:
                if own_f[i] is not None:
                    ts.append(own_f[i])  # type: ignore[arg-type]
                    ty.append(own[i].label)
        vs = [s for s in va_f if s is not None]
        vy = [y for s, y in zip(va_f, va_y, strict=True) if s is not None]
        pose, _ = train(ts, ty, vs, vy, classes, mcfg)
        te = list(tr_e) + [own_e[i] for i in train_i for _ in range(args.repeat)]
        tey = list(tr_y) + [own[i].label for i in train_i for _ in range(args.repeat)]
        head, _ = train_head(te, tey, va_e, va_y, classes, mcfg)
        for i in test_i:
            it = own[i]
            rl = rules_label(it, rules)
            f_i = own_f[i]
            p = pose.predict_features(f_i) if f_i is not None else None
            v = head.predict_views(own_e[i])
            preds = {"reglas": rl}
            for mode, pr in (("pose", p), ("video", v), ("fusion", fuse(p, v, w_pose))):
                preds[mode] = combine(rl, pr, mode, mcfg)[0] if pr is not None else rl
            rows.append({"video": g, "clip": it.result.clip, "clase": it.result.clase, **preds})
        print(f"  {g}: {len(test_i)} clips done")

    labels = np.array([r["clase"] for r in rows])
    present = sorted(set(labels))
    counts = {k: int((labels == k).sum()) for k in present}
    major = max(counts, key=lambda k: counts[k])
    n, k = len(rows), len(present)
    print(f"own clips {n} · {counts}")
    print("| | acierto | IC 95 % | acierto medio por clase | IC 95 % |")
    print("|---|---|---|---|---|")
    print(f"| azar (1/{k}) | {100 / k:.0f} % | | {100 / k:.0f} % | |")
    print(f"| siempre «{major}» | {100 * counts[major] / n:.0f} % | | {100 / k:.0f} % | |")
    for mode in ("reglas", "pose", "video", "fusion"):
        hits = np.array([is_correct(r["clase"], r[mode], hf) for r in rows], dtype=float)
        bal = np.mean([hits[labels == c].mean() for c in present])
        lo, hi, blo, bhi = bootstrap(hits, labels)
        per = ", ".join(f"{c} {100 * hits[labels == c].mean():.0f}" for c in present)
        print(f"| {mode} | {100 * hits.mean():.0f} % | {100 * lo:.0f}-{100 * hi:.0f} | "
              f"{100 * bal:.0f} % | {100 * blo:.0f}-{100 * bhi:.0f} |  ({per})")  # fmt: skip
    path = resolve_repo_path(str(args.cache)) / "modelos_lovo.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("filas:", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
