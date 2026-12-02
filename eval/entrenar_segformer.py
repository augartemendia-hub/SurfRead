"""Standard-segmenter baseline: SegFormer-B0 fine-tuned on the same wave pseudo-labels.

    uv run python eval/entrenar_segformer.py [--caja] [--epocas 40]

Same data as ``entrenar_segmentador.py`` (the stage 6 pseudo-labels with edges/CLIPSeg
agreement >= ``segmentador.min_acuerdo``, the same 10 % of clips held out for the validation
loss), same classes (resto / cara / espuma) and class-weighted cross-entropy, but a standard
end-to-end semantic segmenter instead of frozen DINOv2 features + a small head: SegFormer-B0
(Xie et al., NeurIPS 2021; ``nvidia/mit-b0`` ImageNet-1k encoder, all layers trained, AdamW
6e-5 / head 6e-4, input 512 x 288, horizontal flip and colour jitter). ``--caja`` adds the
surfer-box heat map as a 4th input channel (the first patch embedding gets a zero-initialised
extra filter), which is the cue our segmenter has for *which* wave is surfed; without it the
model sees RGB only. Writes ``models/segformer_ola[_caja].pt`` (git-ignored). The encoder's
licence (NVIDIA Source Code License, non-commercial) allows this research comparison only; it
is not used by SurfRead. No API calls.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

W, H = 512, 288
REPO, REV = "nvidia/mit-b0", "main"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def box_heat(box: tuple[float, float, float, float] | None, size: tuple[int, int]) -> np.ndarray:
    """Gaussian of the surfer box at W x H (same shape as ``waveseg.box_map``, finer grid)."""
    m = np.zeros((H, W), np.float32)
    if box is None:
        return m
    w, h = size
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2 / w * W, (y1 + y2) / 2 / h * H
    sx, sy = max((x2 - x1) / w * W, 16.0), max((y2 - y1) / h * H, 16.0)
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    return np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2) / 2).astype(np.float32)


def to_input(bgr: np.ndarray, box: Any, caja: bool) -> np.ndarray:
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    x = ((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)
    if caja:
        x = np.concatenate([x, box_heat(box, (w, h))[None]], axis=0)
    return x


def build(caja: bool, pretrained: bool = True) -> Any:
    """SegFormer-B0 with 3 classes (and a 4-channel stem with ``caja``)."""
    import torch
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    from surfread.config import resolve_repo_path

    cache = str(resolve_repo_path("models/hf"))
    if pretrained:
        model = SegformerForSemanticSegmentation.from_pretrained(
            REPO, revision=REV, cache_dir=cache, num_labels=3
        )
    else:
        conf = SegformerConfig.from_pretrained(REPO, revision=REV, cache_dir=cache, num_labels=3)
        model = SegformerForSemanticSegmentation(conf)
    if caja:
        old = model.segformer.stages[0].patch_embeddings.proj
        new = torch.nn.Conv2d(4, old.out_channels, old.kernel_size, old.stride, old.padding)
        with torch.no_grad():
            new.weight.zero_()
            new.weight[:, :3] = old.weight
            new.bias.copy_(old.bias)
        model.segformer.stages[0].patch_embeddings.proj = new
        model.config.num_channels = 4
    return model


class SegFormerWave:
    """Trained baseline: (cara, espuma) masks of a BGR frame."""

    def __init__(self, caja: bool) -> None:
        import torch

        from surfread.config import resolve_repo_path

        self.torch, self.caja = torch, caja
        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = build(caja, pretrained=False)
        path = resolve_repo_path(f"models/segformer_ola{'_caja' if caja else ''}.pt")
        self.model.load_state_dict(torch.load(path, map_location="cpu"))
        self.model.eval().to(self.dev)

    def probs(self, bgr: np.ndarray, box: Any, size: tuple[int, int]) -> np.ndarray:
        """Class probabilities (3, h, w) at ``size`` = (w, h), as ``waveseg.WaveSegmenter.probs``,
        so the line tracker can use this model instead (``segmentador.backend``)."""
        torch = self.torch
        x = torch.from_numpy(to_input(bgr, box, self.caja)[None]).to(self.dev)
        with torch.no_grad():
            lo = self.model(pixel_values=x).logits
            up = torch.nn.functional.interpolate(lo, size=(size[1], size[0]), mode="bilinear")
        return np.asarray(up.softmax(1)[0].cpu().numpy(), np.float32)

    def __call__(self, bgr: np.ndarray, box: Any) -> tuple[np.ndarray, np.ndarray]:
        torch = self.torch
        h, w = bgr.shape[:2]
        x = torch.from_numpy(to_input(bgr, box, self.caja)[None]).to(self.dev)
        with torch.no_grad():
            lo = self.model(pixel_values=x).logits
            up = torch.nn.functional.interpolate(lo, size=(h, w), mode="bilinear")
        lab = up[0].argmax(0).cpu().numpy()
        return lab == 1, lab == 2


def main(argv: list[str] | None = None) -> int:
    import torch

    from surfread.config import load_config, resolve_repo_path

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datos", type=Path, default=Path("data/autoetiquetas"))
    ap.add_argument("--epocas", type=int, default=40)
    ap.add_argument("--caja", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config("wavecam")
    c = cfg["segmentador"]
    recs = [json.loads(line) for line in (args.datos / "indice.jsonl").open(encoding="utf-8")]
    recs = [r for r in recs if r["surfista"] and (r["acuerdo"] or 0) >= float(c["min_acuerdo"])]
    xs, ys, clips = [], [], []
    for r in recs:
        img = cv2.imread(str(args.datos / "img" / f"{r['nombre']}.jpg"))
        lab = cv2.imread(str(args.datos / "mask" / f"{r['nombre']}.png"), cv2.IMREAD_GRAYSCALE)
        if img is None or lab is None:
            continue
        xs.append(to_input(img, tuple(r["box"]), args.caja))
        ys.append(cv2.resize(lab, (W // 4, H // 4), interpolation=cv2.INTER_NEAREST))
        clips.append(r["clip"])
    x = torch.from_numpy(np.stack(xs))
    y = torch.from_numpy(np.stack(ys).astype(np.int64))
    names = sorted(set(clips))
    rng = np.random.default_rng(0)  # same held-out clips as entrenar_segmentador.py
    held = set(rng.choice(names, max(1, len(names) // 10), replace=False).tolist())
    val = np.array([cl in held for cl in clips])
    print(f"{len(xs)} frames ({(~val).sum()} train, {val.sum()} val), {len(names)} clips")

    torch.manual_seed(0)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = build(args.caja).to(dev)
    head = [p for n, p in model.named_parameters() if n.startswith("decode_head")]
    enc = [p for n, p in model.named_parameters() if not n.startswith("decode_head")]
    opt = torch.optim.AdamW([{"params": enc, "lr": 6e-5}, {"params": head, "lr": 6e-4}],
                            weight_decay=1e-2)  # fmt: skip
    counts = np.bincount(np.stack(ys).ravel(), minlength=3).astype(np.float64)
    weight = torch.tensor((counts.sum() / (3 * np.maximum(counts, 1))) ** 0.5, dtype=torch.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight.to(dev))
    tr_idx, va_idx = np.nonzero(~val)[0], np.nonzero(val)[0]

    def run(idx: np.ndarray, train: bool) -> float:
        model.train(train)
        tot = 0.0
        order = rng.permutation(idx) if train else idx
        for i in range(0, len(order), 16):
            b = order[i : i + 16]
            xb, yb = x[b].to(dev), y[b].to(dev)
            if train:
                if rng.random() < 0.5:
                    xb, yb = xb.flip(-1), yb.flip(-1)
                jit = torch.from_numpy(rng.normal(0, 0.1, (len(b), 3, 1, 1)).astype(np.float32))
                xb = torch.cat([xb[:, :3] * (1 + jit.to(dev)), xb[:, 3:]], 1)
            with torch.set_grad_enabled(train):
                loss = loss_fn(model(pixel_values=xb).logits, yb)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            tot += float(loss.detach()) * len(b)
        return tot / max(len(idx), 1)

    best = float("inf")
    out_path = resolve_repo_path(f"models/segformer_ola{'_caja' if args.caja else ''}.pt")
    for ep in range(args.epocas):
        tr = run(tr_idx, True)
        va = run(va_idx, False)
        if va < best:
            best = va
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out_path)
        if ep % 5 == 0 or ep == args.epocas - 1:
            print(f"epoch {ep}: train {tr:.3f}  val {va:.3f}", flush=True)
    print(f"best val {best:.3f} -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
