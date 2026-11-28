"""Train the stage 6 wave segmenter head on the pseudo-labels.

    uv run python eval/entrenar_segmentador.py [--datos data/autoetiquetas] [--epocas 40]

Keeps the pseudo-labelled frames with a surfer whose edges/CLIPSeg agreement reaches
``segmentador.min_acuerdo`` (``eval/autoetiquetar.py``), computes the frozen DINOv2-small
features once, and trains the small head (``surfread.waveseg``) with cross-entropy on the
patch grid upsampled x4. 10 % of the clips are held out for the validation loss. Writes
``segmentador.weights`` (models/, git-ignored). No API calls.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datos", type=Path, default=Path("data/autoetiquetas"))
    ap.add_argument("--epocas", type=int, default=40)
    args = ap.parse_args()

    from surfread.config import load_config, resolve_repo_path
    from surfread.waveseg import GRID_H, GRID_W, Features, box_map, make_head

    cfg = load_config("wavecam")
    c = cfg["segmentador"]
    recs = [json.loads(line) for line in (args.datos / "indice.jsonl").open(encoding="utf-8")]
    recs = [r for r in recs if r["surfista"] and (r["acuerdo"] or 0) >= float(c["min_acuerdo"])]
    feats = Features(cfg)
    torch = feats.torch
    up_h, up_w = GRID_H * 4, GRID_W * 4
    xs, ys, clips = [], [], []
    for r in recs:
        img = cv2.imread(str(args.datos / "img" / f"{r['nombre']}.jpg"))
        lab = cv2.imread(str(args.datos / "mask" / f"{r['nombre']}.png"), cv2.IMREAD_GRAYSCALE)
        if img is None or lab is None:
            continue
        h, w = img.shape[:2]
        f = np.concatenate(
            [feats(np.asarray(img, np.uint8)), box_map(tuple(r["box"]), (w, h))[None]], axis=0
        )
        xs.append(f)
        ys.append(cv2.resize(lab, (up_w, up_h), interpolation=cv2.INTER_NEAREST))
        clips.append(r["clip"])
    x = torch.from_numpy(np.stack(xs))
    y = torch.from_numpy(np.stack(ys).astype(np.int64))
    names = sorted(set(clips))
    rng = np.random.default_rng(0)
    held = set(rng.choice(names, max(1, len(names) // 10), replace=False).tolist())
    val = np.array([cl in held for cl in clips])
    print(
        f"{len(xs)} fotogramas ({(~val).sum()} entreno, {val.sum()} validación), {len(names)} clips"
    )

    dev = feats.dev
    head = make_head(torch).to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
    counts = np.bincount(np.stack(ys).ravel(), minlength=3).astype(np.float64)
    weight = torch.tensor((counts.sum() / (3 * np.maximum(counts, 1))) ** 0.5, dtype=torch.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight.to(dev))
    tr_idx, va_idx = np.nonzero(~val)[0], np.nonzero(val)[0]

    def run(idx: np.ndarray, train: bool) -> float:
        head.train(train)
        tot = 0.0
        order = rng.permutation(idx) if train else idx
        for i in range(0, len(order), 32):
            b = order[i : i + 32]
            xb, yb = x[b].to(dev), y[b].to(dev)
            if train and rng.random() < 0.5:  # horizontal flip
                xb, yb = xb.flip(-1), yb.flip(-1)
            with torch.set_grad_enabled(train):
                out = torch.nn.functional.interpolate(head(xb), size=(up_h, up_w), mode="bilinear")
                loss = loss_fn(out, yb)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            tot += float(loss.detach()) * len(b)
        return tot / max(len(idx), 1)

    best = float("inf")
    out_path = resolve_repo_path(str(c["weights"]))
    for ep in range(args.epocas):
        tr = run(tr_idx, True)
        va = run(va_idx, False)
        if va < best:
            best = va
            torch.save({k: v.cpu() for k, v in head.state_dict().items()}, out_path)
        if ep % 5 == 0 or ep == args.epocas - 1:
            print(f"época {ep}: entreno {tr:.3f}  validación {va:.3f}", flush=True)
    print(f"mejor validación {best:.3f} → {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
