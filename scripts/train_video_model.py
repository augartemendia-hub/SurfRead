"""R4 model 2: VideoMAE embeddings + linear head, compared with rules / pose / fusion.

    uv sync --extra ml --extra video
    uv run python scripts/train_video_model.py

Needs the per-clip cache of ``scripts/eval_hf_dataset.py`` (train, val, test) and, for
the fusion columns, the pose model of ``scripts/train_maneuver_model.py``. Embeds every
clip once (cached as ``video_emb.npy`` next to its results; ``--force`` recomputes),
trains the head on train, keeps the best val epoch and scores test. The VideoMAE encoder
(CC-BY-NC 4.0, research only) is downloaded into ``models/hf``; the head is saved to
``models/maneuver_video.pt``. Outputs in ``out/eval_hf/modelo_video/`` are internal only
(third-party clips, see CLAUDE.md). No API calls.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from surfread.config import load_config, resolve_repo_path
from surfread.eval_hf import (
    NO_TRACK,
    ClipResult,
    SplitClip,
    load_eval_config,
    load_split_clips,
    per_class,
    write_confusion,
)
from surfread.maneuvers.learned import (
    FloatArray,
    PoseClassifier,
    Prediction,
    balanced_accuracy,
    combine,
    frame_features,
    from_dir,
)
from surfread.maneuvers.video_model import (
    VideoClassifier,
    VideoEncoder,
    clip_frames,
    crop_from_dir,
    fuse,
    train_head,
)

MODES = ("reglas", "pose", "video", "fusion")


def embeddings(items: list[SplitClip], enc: VideoEncoder | None, mcfg: dict[str, Any],
               force: bool) -> list[FloatArray]:  # fmt: skip
    """(2, D) view embeddings of every clip, cached in the clip's directory."""
    out: list[FloatArray] = []
    t0 = time.time()
    for i, it in enumerate(items):
        path = it.out_dir / "video_emb.npy"
        if path.exists() and not force:
            out.append(np.load(path))
            continue
        assert enc is not None
        tr = crop_from_dir(it.out_dir) if it.result.pred != NO_TRACK else None
        frames = clip_frames(it.video, tr[0] if tr else None, tr[1] if tr else 0, mcfg)
        e = enc.embed_views(frames)
        np.save(path, e)
        out.append(e)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(items)} embedded ({time.time() - t0:.0f} s)")
    return out


def pose_preds(items: list[SplitClip], model: PoseClassifier | None,
               mcfg: dict[str, Any]) -> list[Prediction | None]:  # fmt: skip
    """Pose-model prediction per clip (None without a track or without the model)."""
    preds: list[Prediction | None] = []
    for it in items:
        c = from_dir(it.out_dir) if model is not None and it.result.pred != NO_TRACK else None
        preds.append(model.predict_features(frame_features(c, mcfg)) if c and model else None)
    return preds


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="recompute the cached embeddings")
    ap.add_argument("--cache", type=Path, help="per-clip cache folder (default: config `out`)")
    ap.add_argument("--pesos", type=Path, help="pose-model weights to fuse (default: config)")
    ap.add_argument("--pesos-video", type=Path, help="where to save the video head")
    args = ap.parse_args()
    cfg = load_eval_config()
    if args.cache is not None:
        cfg["out"] = resolve_repo_path(str(args.cache))
    mcfg = load_config("maneuver_model")
    if args.pesos is not None:
        mcfg["weights"] = str(args.pesos)
    if args.pesos_video is not None:
        mcfg["video_weights"] = str(args.pesos_video)
    classes = sorted(mcfg["label_map"])
    out = cfg["out"] / "modelo_video"
    out.mkdir(parents=True, exist_ok=True)

    splits = {s: load_split_clips(s, cfg, classes) for s in ("train", "val", "test")}
    need = args.force or any(
        not (it.out_dir / "video_emb.npy").exists() for its in splits.values() for it in its
    )
    enc = VideoEncoder(mcfg) if need else None
    emb = {}
    for s, its in splits.items():
        print(f"{s}: {len(its)} clips")
        emb[s] = embeddings(its, enc, mcfg, args.force)

    ys = {s: [it.label for it in its] for s, its in splits.items()}
    head, hist = train_head(emb["train"], ys["train"], emb["val"], ys["val"], classes, mcfg,
                            log=print)  # fmt: skip
    weights = resolve_repo_path(str(mcfg["video_weights"]))
    head.save(weights)
    print(f"weights: {weights}")
    (out / "historial.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")

    pose_w = resolve_repo_path(str(mcfg["weights"]))
    pose_model = PoseClassifier.load(pose_w) if pose_w.exists() else None
    video = VideoClassifier.load(weights)

    # Fusion weight: report val accuracy across weights (the config value is used).
    vp = pose_preds(splits["val"], pose_model, mcfg)
    vv = [video.predict_views(e) for e in emb["val"]]
    sweep = {}
    for w in np.linspace(0, 1, 11):
        pr = [fuse(p, v, float(w)) for p, v in zip(vp, vv, strict=True)]
        pred = np.array([classes.index(p.label) if p else -1 for p in pr])
        sweep[f"{w:.1f}"] = balanced_accuracy(np.array(ys["val"]), pred, len(classes))
    print("val balanced acc by w_pose:", {k: round(v, 3) for k, v in sweep.items()})

    w_pose = float(mcfg["fusion"]["w_pose"])
    tp = pose_preds(splits["test"], pose_model, mcfg)
    by_mode: dict[str, list[ClipResult]] = {m: [] for m in MODES}
    for it, e, p in zip(splits["test"], emb["test"], tp, strict=True):
        r = it.result
        by_mode["reglas"].append(r)
        v = video.predict_views(e)
        cand: dict[str, Prediction | None] = {"pose": p, "video": v, "fusion": fuse(p, v, w_pose)}
        for mode, pred in cand.items():
            if pred is None:  # no track: the pose model cannot run
                by_mode[mode].append(r)
                continue
            label, why = combine(r.pred, pred, mode, mcfg)
            by_mode[mode].append(replace(r, pred=label, reasons=[why]))

    lines = [
        "# R4: reglas vs pose vs vídeo (VideoMAE) vs fusión (test, SOLO USO INTERNO)",
        "",
        f"Cabeza entrenada con {len(emb['train'])} clips de train, elegida con "
        f"{len(emb['val'])} de val; test {len(emb['test'])}. Fusión con w_pose = {w_pose}. "
        "Acierto amplio (config/eval_hf.yaml).",
        "",
        "| clase | n | " + " | ".join(MODES) + " |",
        "|---|---|" + "---|" * len(MODES),
    ]
    tables = {m: {row["clase"]: row for row in per_class(rs, cfg)} for m, rs in by_mode.items()}
    for cls in tables["reglas"]:
        n = tables["reglas"][cls]["n"]
        vals = " | ".join(f"{100 * tables[m][cls]['acierto_amplio']:.0f} %" for m in MODES)
        lines.append(f"| {cls} | {n} | {vals} |")
    best_val = max(h["val_bal_acc"] for h in hist)
    lines += [
        "",
        f"Mejor acierto equilibrado en val (vídeo): {100 * best_val:.0f} %.",
        "Val por peso de la pose en la fusión: "
        + ", ".join(f"{k}: {100 * v:.0f} %" for k, v in sweep.items()),
    ]
    (out / "resumen.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for mode in ("video", "fusion"):
        d = out / mode
        d.mkdir(exist_ok=True)
        write_confusion(d, by_mode[mode], cfg)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
