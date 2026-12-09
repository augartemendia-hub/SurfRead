# ruff: noqa: E501, N806  (report tables; X: design matrix)
"""Controls for the heat-map lift (reviewer 2): is "less on the surfer" just a smaller surfer?

    uv run python eval/xai_controles.py --root data/propios_clips --cache out/propios_clips
    uv run python eval/xai_controles.py --cache out/eval_hf_ola6 --limit 60

The 4 x 4 occlusion of ``explicar_video.py`` uses cells of 1/16 of the frame, much larger than a
small surfer, so its lift can fall for geometric reasons alone. Here the occluder is scaled to the
surfer: a grey square of the median box side (in the 224 x 224 input), slid over the frame with
half that stride, for the class the model predicts. Per clip: the lift on the surfer box (enlarged
1.5 x, as before) and the box's share of the frame. Rows in ``<cache>/xai_control_<split>.csv``;
the summary (with the public run) is printed by ``--summary``. No API calls.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines_publicos import MODELS, sample_frames, sample_indices, surfer_boxes
from explicar_video import lift

from surfread.config import resolve_repo_path
from surfread.eval_hf import clip_id, is_correct, list_clips, load_eval_config


def occlusion_scaled(model: Any, x: Any, target: int, side: int, batch: int = 32) -> np.ndarray:
    import torch

    side = int(np.clip(side, 12, 112))
    step = max(6, side // 2)
    pos = [(i, j) for i in range(0, 224 - side + 1, step) for j in range(0, 224 - side + 1, step)]
    with torch.no_grad():
        p0 = torch.softmax(model(pixel_values=x).logits, -1)[0, target].item()
    heat = np.zeros((224, 224), np.float32)
    cnt = np.zeros((224, 224), np.float32)
    for b0 in range(0, len(pos), batch):
        chunk = pos[b0 : b0 + batch]
        xo = x.repeat(len(chunk), 1, 1, 1, 1)
        for b, (i, j) in enumerate(chunk):
            xo[b, ..., i : i + side, j : j + side] = 0.0
        with torch.no_grad():
            p = torch.softmax(model(pixel_values=xo).logits, -1)[:, target].cpu().numpy()
        for b, (i, j) in enumerate(chunk):
            heat[i : i + side, j : j + side] += max(p0 - float(p[b]), 0.0)
            cnt[i : i + side, j : j + side] += 1
    return heat / np.maximum(cnt, 1)


def summary() -> int:
    for split_name, path in (("public test", Path("out/eval_hf_ola6/xai_control_test.csv")),
                             ("own clips", Path("out/propios_clips/xai_control_test.csv"))):  # fmt: skip
        if not path.exists():
            continue
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        for m in MODELS:
            sel = [r for r in rows if r["model"] == m and r["lift"] not in ("", "nan")]
            if not sel:
                continue
            lift_v = np.array([float(r["lift"]) for r in sel])
            share = np.array([float(r["box_share"]) for r in sel])
            right = np.array([int(r["right"]) for r in sel])
            print(
                f"{split_name:11s} {m:17s} n={len(sel):3d} scaled-occlusion lift median {np.median(lift_v):.2f} "
                f"(right {np.median(lift_v[right == 1]):.2f} / wrong {np.median(lift_v[right == 0]) if (right == 0).any() else float('nan'):.2f}); "
                f"box share median {100 * np.median(share):.1f} %"
            )
    rows = []
    for path in (
        Path("out/eval_hf_ola6/xai_control_test.csv"),
        Path("out/propios_clips/xai_control_test.csv"),
    ):
        if path.exists():
            rows += [
                dict(r, own=str(int("propios" in str(path))))
                for r in csv.DictReader(path.open(encoding="utf-8"))
            ]
    for m in MODELS:
        sel = [r for r in rows if r["model"] == m and r["lift"] not in ("", "nan")]
        if not sel:
            continue
        share = np.array([float(r["box_share"]) for r in sel])
        lift_v = np.log(np.array([float(r["lift"]) for r in sel]).clip(1e-3))
        own = np.array([int(r["own"]) for r in sel])
        X = np.column_stack([np.ones(len(sel)), np.log(share), own])
        coef, *_ = np.linalg.lstsq(X, lift_v, rcond=None)
        resid = lift_v - X @ coef
        # Cluster bootstrap: own clips are resampled by video (clip name = <video>__...), public
        # clips (no video identifier) one by one; each group keeps its size.
        unit = [Path(r["clip"]).name.split("__")[0] if r["own"] == "1" else r["clip"] for r in sel]
        groups: dict[str, dict[str, list[int]]] = {"0": {}, "1": {}}
        for i, (u, r) in enumerate(zip(unit, sel, strict=True)):
            groups[r["own"]].setdefault(u, []).append(i)
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(2000):
            idx = []
            for g in groups.values():
                keys = list(g)
                if keys:
                    idx += [i for k in rng.choice(keys, len(keys)) for i in g[k]]
            c, *_ = np.linalg.lstsq(X[idx], lift_v[idx], rcond=None)
            bs.append(c[2])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(
            f"{m}: log-lift ~ log(box share) + own: own-footage effect {coef[2]:+.2f} [{lo:+.2f}, {hi:+.2f}] "
            f"(x{np.exp(coef[2]):.2f} lift at equal box size); box-share slope {coef[1]:+.2f}; resid sd {resid.std():.2f}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    import torch
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForVideoClassification

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args(argv)
    if args.summary:
        return summary()
    cfg = load_eval_config()
    root = resolve_repo_path(str(args.root)) if args.root else cfg["root"]
    cache = resolve_repo_path(str(args.cache))
    clips = list_clips(root, [args.split])
    if args.limit:
        rng = np.random.default_rng(0)  # same 60 clips as explicar_video.py
        clips = [clips[i] for i in sorted(rng.choice(len(clips), args.limit, replace=False))]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    hf_cache = str(resolve_repo_path("models/hf"))
    rows: list[dict[str, Any]] = []
    out_csv = cache / f"xai_control_{args.split}.csv"
    for name, (repo, rev) in MODELS.items():
        conf = AutoConfig.from_pretrained(repo, revision=rev, cache_dir=hf_cache)
        proc = AutoImageProcessor.from_pretrained(repo, revision=rev, cache_dir=hf_cache)  # type: ignore[no-untyped-call]
        model = (
            AutoModelForVideoClassification.from_pretrained(
                repo, revision=rev, cache_dir=hf_cache, use_safetensors=True
            )
            .to(device)
            .eval()
        )
        n = int(getattr(conf, "num_frames", 16))
        for split, clase, path in clips:
            idx = sample_indices(path, n, "tutorial")
            cap = cv2.VideoCapture(str(path))
            w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            cap.release()
            bx = surfer_boxes(cache / "clips" / clip_id(split, clase, path) / "track.csv")
            boxes = {}
            for k, fi in enumerate(idx):
                b = bx.get(int(fi))
                if b is None:
                    continue
                cx, cy = (b[0] + b[2]) / 2 * 224 / w, (b[1] + b[3]) / 2 * 224 / h
                bw, bh = (b[2] - b[0]) * 224 / w * 1.5, (b[3] - b[1]) * 224 / h * 1.5
                bb = (
                    int(max(0, cx - bw / 2)),
                    int(max(0, cy - bh / 2)),
                    int(min(224, cx + bw / 2)),
                    int(min(224, cy + bh / 2)),
                )
                if bb[2] > bb[0] and bb[3] > bb[1]:
                    boxes[k] = bb
            if not boxes:
                continue
            side = int(np.median([max(b[2] - b[0], b[3] - b[1]) / 1.5 for b in boxes.values()]))
            share = float(
                np.median([(b[2] - b[0]) * (b[3] - b[1]) / 224**2 for b in boxes.values()])
            )
            x = proc(
                sample_frames(path, n, "tutorial"),
                do_resize=False,
                do_center_crop=False,
                return_tensors="pt",
            )["pixel_values"].to(device)
            with torch.no_grad():
                target = int(model(pixel_values=x).logits.argmax(-1))
            pred = str(conf.id2label[target])
            right = pred == clase or is_correct(clase, pred, cfg)
            heat = occlusion_scaled(model, x, target, side)
            vals = [lift(heat, bb) for bb in boxes.values()]
            rows.append({"model": name, "clip": str(path), "right": int(right), "box_share": share,
                         "side_px": side, "lift": float(np.nanmedian(vals))})  # fmt: skip
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print(f"{name}: {sum(r['model'] == name for r in rows)} clips", flush=True)
    print("rows:", out_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
