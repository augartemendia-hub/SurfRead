"""Rules, pose, video and fusion on one split, with baselines and confidence intervals.

    uv run python eval/evaluar_modelos.py --cache out/eval_hf_ola6 --split test
    uv run python eval/evaluar_modelos.py --root data/propios_clips --cache out/propios_clips \
        --split test

Needs the per-clip cache of ``scripts/eval_hf_dataset.py`` for ``--root`` (default: the HF
dataset of ``config/eval_hf.yaml``) and the weights of ``config/maneuver_model.yaml``.

- **rules**: relabelled from the cached signals with the *current* ``config/rules.yaml``
  (so every clip is judged by the same rules, whatever version cached it);
- **pose / video / fusion**: the trained models (video embeddings cached as
  ``video_emb.npy``; computed with VideoMAE when missing).

For each mode: broad accuracy (``accept`` of ``config/eval_hf.yaml``), balanced accuracy (mean
of the per-class recalls: not fooled by the largest class), and a 95 % bootstrap interval over
clips; plus two baselines: always the most frequent class of the split, and chance (1 / K).
Prints a markdown table and writes ``<cache>/modelos_<split>.csv`` (one row per clip).
No API calls.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from surfread.config import load_config, resolve_repo_path
from surfread.eval_hf import NO_TRACK, SplitClip, is_correct, load_eval_config, load_split_clips
from surfread.maneuvers.learned import PoseClassifier, Prediction, combine, frame_features, from_dir
from surfread.maneuvers.rules import RideSignals, clip_maneuver, label_ride
from surfread.maneuvers.video_model import (
    VideoClassifier,
    VideoEncoder,
    clip_frames,
    crop_from_dir,
    fuse,
)

MODES = ("reglas", "pose", "video", "fusion")


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _col(rows: Sequence[dict[str, str]], key: str) -> np.ndarray:
    out = []
    for r in rows:
        v = r.get(key, "")
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            out.append(math.nan)
    return np.array(out, dtype=float)


def ride_signals_from_dir(d: Path) -> RideSignals | None:
    """Rule inputs rebuilt from a run's CSVs (wave, track and, if present, pose signals)."""
    if not (d / "wave.csv").exists() or not (d / "track.csv").exists():
        return None
    w = _rows(d / "wave.csv")
    if len(w) < 2:
        return None
    tr = {int(r["frame"]): r for r in _rows(d / "track.csv")}
    frames = np.array([int(r["frame"]) for r in w])
    rows_t = [tr.get(int(f), {}) for f in frames]
    h, wd = _col(rows_t, "h"), _col(rows_t, "w")
    sig_rows: list[dict[str, str]] = []
    if (d / "signals.csv").exists():
        by = {int(r["frame"]): r for r in _rows(d / "signals.csv")}
        sig_rows = [by.get(int(f), {}) for f in frames]
    t = _col(w, "time_s")
    fps = (len(t) - 1) / max(float(t[-1] - t[0]), 1e-6)
    sx = _col(w, "stab_x")
    fin = np.isfinite(sx)
    sign = 1.0 if fin.sum() < 2 or sx[fin][-1] >= sx[fin][0] else -1.0
    face_h = None
    if "base_y" in w[0]:
        face_h = (_col(w, "base_y") - _col(w, "lip_y")) / np.maximum(h, 1.0)
    return RideSignals(
        frames=frames, fps=fps, lip=_col(w, "lip_dist"), stab_x=sx, foam=_col(w, "foam_near"),
        box_h=float(np.nanmedian(h)) if np.isfinite(h).any() else 50.0, travel_sign=sign,
        torso=_col(sig_rows, "torso_angle") if sig_rows else None,
        pose_valid=(_col(sig_rows, "valid") == 1) if sig_rows else None,
        face=_col(w, "face_near"),
        hip_height=_col(sig_rows, "hip_height") if sig_rows else None,
        box_aspect=wd / np.maximum(h, 1e-6), face_h=face_h,
    )  # fmt: skip


def rules_label(it: SplitClip, rules: dict[str, Any]) -> str:
    if it.result.pred == NO_TRACK:
        return NO_TRACK
    sig = ride_signals_from_dir(it.out_dir)
    if sig is None:
        return it.result.pred
    return clip_maneuver(label_ride(sig, rules, clip=True), sig, rules).label


def bootstrap(
    hits: np.ndarray, classes: np.ndarray, n: int = 2000, groups: np.ndarray | None = None
) -> tuple[float, ...]:
    """95 % intervals of (accuracy, balanced accuracy) by resampling clips, or whole groups
    (``groups``: e.g. the source video of each clip, whose clips are not independent)."""
    rng = np.random.default_rng(0)
    acc, bal = [], []
    m = len(hits)
    uniq = np.unique(groups) if groups is not None else None
    members = [np.nonzero(groups == g)[0] for g in uniq] if uniq is not None else []
    for _ in range(n):
        if uniq is not None:
            pick = rng.integers(0, len(uniq), len(uniq))
            idx = np.concatenate([members[i] for i in pick])
        else:
            idx = rng.integers(0, m, m)
        h, c = hits[idx], classes[idx]
        acc.append(h.mean())
        bal.append(np.mean([h[c == k].mean() for k in np.unique(c)]))
    return (*np.percentile(acc, [2.5, 97.5]), *np.percentile(bal, [2.5, 97.5]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, help="dataset root <split>/<class>/*.mp4")
    ap.add_argument("--cache", type=Path, help="per-clip cache of eval_hf_dataset.py")
    ap.add_argument("--split", default="test")
    args = ap.parse_args(argv)
    cfg = load_eval_config()
    if args.root is not None:
        cfg["root"] = resolve_repo_path(str(args.root))
    if args.cache is not None:
        cfg["out"] = resolve_repo_path(str(args.cache))
    mcfg = load_config("maneuver_model")
    rules = load_config("rules")
    classes = sorted(mcfg["label_map"])
    items = load_split_clips(args.split, cfg, classes)
    pose_w = resolve_repo_path(str(mcfg["weights"]))
    pose = PoseClassifier.load(pose_w) if pose_w.exists() else None
    video = VideoClassifier.load(resolve_repo_path(str(mcfg["video_weights"])))
    enc: VideoEncoder | None = None
    w_pose = float(mcfg["fusion"]["w_pose"])

    out_rows: list[dict[str, Any]] = []
    for it in items:
        rl = rules_label(it, rules)
        emb_path = it.out_dir / "video_emb.npy"
        if emb_path.exists():
            emb = np.load(emb_path)
        else:
            enc = enc or VideoEncoder(mcfg)
            trk = crop_from_dir(it.out_dir) if it.result.pred != NO_TRACK else None
            emb = enc.embed_views(clip_frames(it.video, trk[0] if trk else None,
                                              trk[1] if trk else 0, mcfg))  # fmt: skip
            np.save(emb_path, emb)
        c = from_dir(it.out_dir) if pose is not None and rl != NO_TRACK else None
        p: Prediction | None = (
            pose.predict_features(frame_features(c, mcfg)) if c and pose else None
        )
        v = video.predict_views(emb)
        preds = {"reglas": rl}
        for mode, pr in (("pose", p), ("video", v), ("fusion", fuse(p, v, w_pose))):
            preds[mode] = combine(rl, pr, mode, mcfg)[0] if pr is not None else rl
        out_rows.append({"clip": it.result.clip, "clase": it.result.clase, **preds})

    labels = np.array([r["clase"] for r in out_rows])
    present = sorted(set(labels))
    counts = {k: int((labels == k).sum()) for k in present}
    major = max(counts, key=lambda k: counts[k])
    n = len(out_rows)
    print(f"{args.split}: {n} clips · clases {counts}")
    print("| | acierto | IC 95 % | acierto medio por clase | IC 95 % |")
    print("|---|---|---|---|---|")
    k = len(present)
    print(f"| azar (1/{k}) | {100 / k:.0f} % | | {100 / k:.0f} % | |")
    print(f"| siempre «{major}» | {100 * counts[major] / n:.0f} % | | {100 / k:.0f} % | |")
    for mode in MODES:
        hits = np.array([is_correct(r["clase"], r[mode], cfg) for r in out_rows], dtype=float)
        bal = np.mean([hits[labels == c].mean() for c in present])
        groups = np.array([str(r["clip"]).split("/")[-1].split("__")[0] for r in out_rows])
        by_video = len(set(groups)) < len(groups)
        lo, hi, blo, bhi = bootstrap(hits, labels, groups=groups if by_video else None)
        per = ", ".join(f"{c} {100 * hits[labels == c].mean():.0f}" for c in present)
        print(f"| {mode} | {100 * hits.mean():.0f} % | {100 * lo:.0f}-{100 * hi:.0f} | "
              f"{100 * bal:.0f} % | {100 * blo:.0f}-{100 * bhi:.0f} |  ({per})")  # fmt: skip
    path = cfg["out"] / f"modelos_{args.split}.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        wr.writeheader()
        wr.writerows(out_rows)
    print("filas:", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
