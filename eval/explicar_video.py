"""Where do the video models look? Three heat-map methods and how much falls on the surfer.

    uv run python eval/explicar_video.py --root data/propios_clips --cache out/propios_clips
    uv run python eval/explicar_video.py --cache out/eval_hf_ola6 --limit 60   # public test

For each clip, the frames the public models see (``baselines_publicos.sample_frames`` with the
tutorial recipe: centred window, 224 x 224 without crop), the predicted class, and three maps:

- **SmoothGrad** (Smilkov et al. 2017): gradient of the class logit w.r.t. the pixels, averaged
  over noisy copies, absolute, max over colour;
- **occlusion** (Zeiler & Fergus 2014): a 4 x 4 grid of patches greyed out in every frame at once,
  heat = drop of the class probability (model-agnostic, no gradients);
- **attention rollout** (Abnar & Zuidema 2020, VideoMAE only: joint space-time attention): the
  attention each token receives through all layers, mapped back to its patch and frames.

The surfer box of each sampled frame comes from SurfRead's tracker (``track.csv``). Metric: the
*lift*, share of the heat inside the box enlarged 1.5 x divided by the box's share of the image
(1 = no preference for the surfer). One row per clip and method in ``<cache>/xai_<split>.csv``;
the median lift and the share of clips with lift > 1 are printed per model, method and
right/wrong prediction. Overlays of a few own clips go to ``--figs``. No API calls.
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

from surfread.config import resolve_repo_path
from surfread.eval_hf import clip_id, is_correct, list_clips, load_eval_config


def smoothgrad(model: Any, x: Any, target: int, n: int = 4, sigma: float = 0.15) -> np.ndarray:
    """All ``n`` noisy copies in one batch (one forward/backward on the GPU)."""
    import torch

    xn = x.repeat(n, 1, 1, 1, 1) + sigma * torch.randn((n, *x.shape[1:]), device=x.device)
    xn.requires_grad_(True)
    (g,) = torch.autograd.grad(model(pixel_values=xn).logits[:, target].sum(), xn)
    sal = g.abs().mean(0).amax(dim=1).detach().cpu().numpy()  # (T, 224, 224)
    return np.stack([cv2.GaussianBlur(s, (0, 0), 4) for s in sal])


def occlusion(model: Any, x: Any, target: int, grid: int = 4) -> np.ndarray:
    """The ``grid`` x ``grid`` occluded copies in one batch."""
    import torch

    step = 224 // grid
    cells = [(i, j) for i in range(grid) for j in range(grid)]
    xo = x.repeat(len(cells), 1, 1, 1, 1)
    for b, (i, j) in enumerate(cells):
        xo[b, ..., i * step : (i + 1) * step, j * step : (j + 1) * step] = 0.0  # mean grey
    with torch.no_grad():
        p0 = torch.softmax(model(pixel_values=x).logits, -1)[0, target].item()
        p = torch.softmax(model(pixel_values=xo).logits, -1)[:, target].cpu().numpy()
    heat = np.zeros((224, 224), np.float32)
    for b, (i, j) in enumerate(cells):
        heat[i * step : (i + 1) * step, j * step : (j + 1) * step] = max(p0 - float(p[b]), 0.0)
    return np.repeat(heat[None], x.shape[1], axis=0)


def rollout(model: Any, x: Any, conf: Any) -> np.ndarray | None:
    """VideoMAE joint attention rollout -> (T, 224, 224); None for other architectures."""
    import torch

    if "VideoMAE" not in type(model).__name__:
        return None
    with torch.no_grad():
        att = model(pixel_values=x, output_attentions=True).attentions
    n_tok = att[0].shape[-1]
    eye = torch.eye(n_tok, device=x.device)
    r = eye.clone()
    for a in att:
        a = 0.5 * a[0].mean(0) + 0.5 * eye
        r = (a / a.sum(-1, keepdim=True)) @ r
    recv = r.mean(0).cpu().numpy()  # attention each token receives
    t_tub = int(conf.num_frames) // int(conf.tubelet_size)
    side = int(conf.image_size) // int(conf.patch_size)
    grid = recv.reshape(t_tub, side, side)
    maps = [
        cv2.resize(g.astype(np.float32), (224, 224), interpolation=cv2.INTER_CUBIC) for g in grid
    ]
    return np.repeat(np.stack(maps), int(conf.tubelet_size), axis=0)


def lift(heat: np.ndarray, bb: tuple[int, int, int, int]) -> float:
    x0, y0, x1, y1 = bb
    h = np.clip(heat, 0, None)
    tot = float(h.sum())
    if tot <= 0:
        return float("nan")
    return float(h[y0:y1, x0:x1].sum() / tot / ((x1 - x0) * (y1 - y0) / 224**2))


def overlay(
    frame: np.ndarray, hm: np.ndarray, bb: tuple[int, int, int, int], text: str
) -> np.ndarray:
    s = hm / max(float(hm.max()), 1e-9)
    heat = cv2.applyColorMap((255 * s).astype(np.uint8), cv2.COLORMAP_JET)
    over = cv2.addWeighted(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), 0.55, heat, 0.45, 0)
    cv2.rectangle(over, bb[:2], bb[2:], (255, 255, 255), 1)
    cv2.putText(over, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return over


def main(argv: list[str] | None = None) -> int:
    import torch
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForVideoClassification

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--figs", type=Path, default=Path("paper/figs"))
    args = ap.parse_args(argv)
    cfg = load_eval_config()
    root = resolve_repo_path(str(args.root)) if args.root else cfg["root"]
    cache = resolve_repo_path(str(args.cache))
    own = args.root is not None
    clips = list_clips(root, [args.split])
    if args.limit:
        rng = np.random.default_rng(0)
        clips = [clips[i] for i in sorted(rng.choice(len(clips), args.limit, replace=False))]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    hf_cache = str(resolve_repo_path("models/hf"))
    out_csv = cache / f"xai_{args.split}.csv"
    torch.set_num_threads(10)
    rows: list[dict[str, Any]] = []
    for name, (repo, rev) in MODELS.items():
        conf = AutoConfig.from_pretrained(repo, revision=rev, cache_dir=hf_cache)
        proc = AutoImageProcessor.from_pretrained(  # type: ignore[no-untyped-call]
            repo, revision=rev, cache_dir=hf_cache
        )
        model = AutoModelForVideoClassification.from_pretrained(
            repo,
            revision=rev,
            cache_dir=hf_cache,
            use_safetensors=True,
            attn_implementation="eager",
        ).to(device)
        model.eval()
        # Gradients are ~20 x faster on the CPU than on Apple's MPS for these models: a CPU
        # copy computes SmoothGrad; the GPU copy does the forward passes.
        model_cpu = AutoModelForVideoClassification.from_pretrained(
            repo,
            revision=rev,
            cache_dir=hf_cache,
            use_safetensors=True,
            attn_implementation="eager",
        )
        model_cpu.eval()
        n = int(getattr(conf, "num_frames", 16))
        shown = 0
        for c_i, (split, clase, path) in enumerate(clips):
            idx = sample_indices(path, n, "tutorial")
            cap = cv2.VideoCapture(str(path))
            w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            cap.release()
            bx = surfer_boxes(cache / "clips" / clip_id(split, clase, path) / "track.csv")
            frames = sample_frames(path, n, "tutorial")
            enc = proc(frames, do_resize=False, do_center_crop=False, return_tensors="pt")
            x = enc["pixel_values"].to(device)
            with torch.no_grad():
                target = int(model(pixel_values=x).logits.argmax(-1))
            pred = str(conf.id2label[target])
            right = pred == clase or is_correct(clase, pred, cfg)
            maps = {
                "smoothgrad": smoothgrad(model_cpu, x.cpu(), target),
                "occlusion": occlusion(model, x, target),
            }
            ro = rollout(model, x, conf)
            if ro is not None:
                maps["attention"] = ro
            boxes224: dict[int, tuple[int, int, int, int]] = {}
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
                    boxes224[k] = bb
            if not boxes224:
                continue
            for meth, hm in maps.items():
                vals = [lift(hm[k], bb) for k, bb in boxes224.items() if k < len(hm)]
                rows.append(
                    {
                        "model": name,
                        "clip": str(path),
                        "clase": clase,
                        "pred": pred,
                        "right": int(right),
                        "method": meth,
                        "lift": float(np.nanmedian(vals)),
                    }
                )
            if own and shown < 3 and right is (shown != 2):
                k = sorted(boxes224)[len(boxes224) // 2]
                strip = np.hstack(
                    [overlay(frames[k], hm[k], boxes224[k], m) for m, hm in maps.items()]
                )
                bar = np.zeros((22, strip.shape[1], 3), np.uint8)
                tag = f"{name}: {clase} -> {pred} ({'right' if right else 'wrong'})"
                cv2.putText(bar, tag, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                args.figs.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(args.figs / f"xai_{name}_{shown}.png"), np.vstack([bar, strip]))
                shown += 1
            if (c_i + 1) % 10 == 0:
                print(f"  {name}: {c_i + 1}/{len(clips)}", flush=True)
            with out_csv.open("w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)
    for name in MODELS:
        for meth in ("smoothgrad", "occlusion", "attention"):
            sel = [r for r in rows if r["model"] == name and r["method"] == meth]
            if not sel:
                continue
            v = np.array([r["lift"] for r in sel], float)
            line = f"{name:17s} {meth:10s} n={len(v):3d} lift {np.nanmedian(v):.2f}"
            line += f", >1 in {100 * np.nanmean(v > 1):.0f} %"
            for ok in (1, 0):
                vv = np.array([r["lift"] for r in sel if r["right"] == ok], float)
                if len(vv):
                    line += f" | {'right' if ok else 'wrong'} {np.nanmedian(vv):.2f}"
            print(line)
    print("rows:", out_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
