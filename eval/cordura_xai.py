"""Sanity check of the heat maps: do they change when the model's weights are randomised?

    uv run python eval/cordura_xai.py --root data/propios_clips --cache out/propios_clips
    uv run python eval/cordura_xai.py --cache out/eval_hf_ola6 --limit 40   # public test

Model-parameter randomisation test (Adebayo et al., NeurIPS 2018): a map that explains the
model must depend on what the model learned. For each clip and method of ``explicar_video.py``
(SmoothGrad, occlusion, attention rollout) the map of the trained model is compared with the
map, for the same input and the same target class, of

- ``head``: the classification head re-initialised (the last layer only),
- ``all``: every weight re-initialised (the network's random init, from its config).

Similarity = Spearman rank correlation of the two maps (all sampled frames, pooled to 28 x 28),
mean over clips; plus the surfer lift of the randomised maps. A method that passes keeps high
similarity to nothing: the trained map should be far from both randomised ones (rho near 0). An
edge detector that ignores the model would keep rho near 1. Rows in ``<cache>/cordura_<split>.csv``.
No API calls.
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
from explicar_video import lift, occlusion, rollout, smoothgrad

from surfread.config import resolve_repo_path
from surfread.eval_hf import clip_id, list_clips, load_eval_config


def pooled(m: np.ndarray) -> np.ndarray:
    return np.stack([cv2.resize(f.astype(np.float32), (28, 28), interpolation=cv2.INTER_AREA)
                     for f in m]).ravel()  # fmt: skip


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def maps_for(model: Any, model_cpu: Any, x: Any, target: int, conf: Any) -> dict[str, np.ndarray]:
    out = {
        "smoothgrad": smoothgrad(model_cpu, x.cpu(), target),
        "occlusion": occlusion(model, x, target),
    }
    ro = rollout(model, x, conf)
    if ro is not None:
        out["attention"] = ro
    return out


def main(argv: list[str] | None = None) -> int:
    import torch
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForVideoClassification

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    cfg = load_eval_config()
    root = resolve_repo_path(str(args.root)) if args.root else cfg["root"]
    cache = resolve_repo_path(str(args.cache))
    clips = list_clips(root, [args.split])
    if args.limit:
        rng = np.random.default_rng(0)
        clips = [clips[i] for i in sorted(rng.choice(len(clips), args.limit, replace=False))]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    hf_cache = str(resolve_repo_path("models/hf"))
    torch.set_num_threads(8)
    rows: list[dict[str, Any]] = []
    out_csv = cache / f"cordura_{args.split}.csv"
    for name, (repo, rev) in MODELS.items():
        conf = AutoConfig.from_pretrained(repo, revision=rev, cache_dir=hf_cache)
        proc = AutoImageProcessor.from_pretrained(  # type: ignore[no-untyped-call]
            repo, revision=rev, cache_dir=hf_cache
        )

        def load(kind: str, dev: str, conf: Any = conf, repo: str = repo, rev: str = rev) -> Any:
            if kind == "all":
                torch.manual_seed(0)
                conf.attn_implementation = "eager"
                m = AutoModelForVideoClassification.from_config(conf, attn_implementation="eager")
            else:
                m = AutoModelForVideoClassification.from_pretrained(
                    repo, revision=rev, cache_dir=hf_cache, use_safetensors=True,
                    attn_implementation="eager",
                )  # fmt: skip
                if kind == "head":
                    torch.manual_seed(0)
                    m.classifier.reset_parameters()
            return m.eval().to(dev)

        variants = {k: (load(k, device), load(k, "cpu")) for k in ("trained", "head", "all")}
        n = int(getattr(conf, "num_frames", 16))
        for c_i, (split, clase, path) in enumerate(clips):
            idx = sample_indices(path, n, "tutorial")
            cap = cv2.VideoCapture(str(path))
            w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            cap.release()
            bx = surfer_boxes(cache / "clips" / clip_id(split, clase, path) / "track.csv")
            frames = sample_frames(path, n, "tutorial")
            x = proc(frames, do_resize=False, do_center_crop=False, return_tensors="pt")[
                "pixel_values"
            ].to(device)
            with torch.no_grad():
                target = int(variants["trained"][0](pixel_values=x).logits.argmax(-1))
            maps = {k: maps_for(g, c, x, target, conf) for k, (g, c) in variants.items()}
            boxes: dict[int, tuple[int, int, int, int]] = {}
            for k, fi in enumerate(idx):
                b = bx.get(int(fi))
                if b is None:
                    continue
                cx, cy = (b[0] + b[2]) / 2 * 224 / w, (b[1] + b[3]) / 2 * 224 / h
                bw, bh = (b[2] - b[0]) * 224 / w * 1.5, (b[3] - b[1]) * 224 / h * 1.5
                bb = (int(max(0, cx - bw / 2)), int(max(0, cy - bh / 2)),
                      int(min(224, cx + bw / 2)), int(min(224, cy + bh / 2)))  # fmt: skip
                if bb[2] > bb[0] and bb[3] > bb[1]:
                    boxes[k] = bb
            for meth, m0 in maps["trained"].items():
                row: dict[str, Any] = {"model": name, "clip": str(path), "method": meth}
                for kind in ("trained", "head", "all"):
                    mk = maps[kind][meth]
                    vals = [lift(mk[k], bb) for k, bb in boxes.items() if k < len(mk)]
                    row[f"lift_{kind}"] = float(np.nanmedian(vals)) if vals else float("nan")
                    if kind != "trained":
                        row[f"rho_{kind}"] = spearman(pooled(m0), pooled(mk))
                rows.append(row)
            if (c_i + 1) % 10 == 0:
                print(f"  {name}: {c_i + 1}/{len(clips)}", flush=True)
            with out_csv.open("w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)
        del variants
    print("| model | method | n | rho trained vs head-random | rho trained vs all-random | "
          "lift trained | lift head-random | lift all-random |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|")
    for name in MODELS:
        for meth in ("smoothgrad", "occlusion", "attention"):
            sel = [r for r in rows if r["model"] == name and r["method"] == meth]
            if not sel:
                continue

            def med(col: str, sel: list[dict[str, Any]] = sel) -> float:
                return float(np.nanmedian([r[col] for r in sel]))

            print(
                f"| {name} | {meth} | {len(sel)} | {med('rho_head'):.2f} | {med('rho_all'):.2f} "
                f"| {med('lift_trained'):.2f} | {med('lift_head'):.2f} | {med('lift_all'):.2f} |"
            )
    print("rows:", out_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
