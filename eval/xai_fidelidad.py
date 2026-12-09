# ruff: noqa: E501, N806  (report lines; X: inputs)
"""Faithfulness of the heat maps by deletion (reviewer 2): does removing what a map ranks first
lower the predicted class faster than removing cells at random?

    uv run python eval/xai_fidelidad.py --root data/propios_clips --cache out/propios_clips
    uv run python eval/xai_fidelidad.py --cache out/eval_hf_ola6 --limit 60
    uv run python eval/xai_fidelidad.py --summary

Same clips, sampling and 4 x 4 cells as ``explicar_video.py`` (Table 8). For each clip the cells
are ordered by the occlusion map, by the SmoothGrad map (heat summed per cell) and at random
(5 orders), and deleted one after another (mean grey, all frames); the probability of the
predicted class is read after each step. Score: the normalised deletion area, mean over the 17
steps of p_k / p_0 (lower = the map points at what the decision needs). Rows in
``<cache>/xai_fidelity_<split>.csv``. No API calls.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines_publicos import MODELS, sample_frames
from explicar_video import occlusion, smoothgrad

from surfread.config import resolve_repo_path
from surfread.eval_hf import is_correct, list_clips, load_eval_config

GRID, STEP = 4, 224 // 4
CELLS = [(i, j) for i in range(GRID) for j in range(GRID)]


def deletion(model: Any, x: Any, target: int, order: list[int]) -> float:
    import torch

    X = x.repeat(len(order) + 1, 1, 1, 1, 1)
    for k in range(1, len(order) + 1):
        for c in order[:k]:
            i, j = CELLS[c]
            X[k, ..., i * STEP : (i + 1) * STEP, j * STEP : (j + 1) * STEP] = 0.0
    with torch.no_grad():
        p = torch.softmax(model(pixel_values=X).logits, -1)[:, target].cpu().numpy()
    return float(np.mean(p / max(p[0], 1e-6)))


def cell_scores(heat: np.ndarray) -> np.ndarray:
    h = heat.mean(0) if heat.ndim == 3 else heat
    return np.array(
        [h[i * STEP : (i + 1) * STEP, j * STEP : (j + 1) * STEP].sum() for i, j in CELLS]
    )


def summary() -> int:
    for split_name, path in (("public test", Path("out/eval_hf_ola6/xai_fidelity_test.csv")),
                             ("own clips", Path("out/propios_clips/xai_fidelity_test.csv"))):  # fmt: skip
        if not path.exists():
            continue
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        for m in MODELS:
            sel = [r for r in rows if r["model"] == m]
            if not sel:
                continue
            rnd = np.array([float(r["random"]) for r in sel])
            for meth in ("occlusion", "smoothgrad"):
                v = np.array([float(r[meth]) for r in sel])
                d = v - rnd
                rng = np.random.default_rng(0)
                # Own clips: resample whole videos (clip name = <video>__<n>_<label>); public: clips.
                grp = np.array(
                    [
                        Path(r["clip"]).name.split("__")[0]
                        if split_name == "own clips"
                        else r["clip"]
                        for r in sel
                    ]
                )
                ug = np.unique(grp)
                idx = {g: np.nonzero(grp == g)[0] for g in ug}
                bs = [
                    d[np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])].mean()
                    for _ in range(4000)
                ]
                lo, hi = np.percentile(bs, [2.5, 97.5])
                print(f"{split_name:11s} {m:17s} {meth:10s} n={len(sel)} deletion area {np.mean(v):.2f} vs random {np.mean(rnd):.2f}: "
                      f"diff {np.mean(d):+.2f} [{lo:+.2f}, {hi:+.2f}], lower than random in {100 * np.mean(d < 0):.0f} % of clips")  # fmt: skip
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
        rng = np.random.default_rng(0)  # same clips as explicar_video.py
        clips = [clips[i] for i in sorted(rng.choice(len(clips), args.limit, replace=False))]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    hf_cache = str(resolve_repo_path("models/hf"))
    torch.set_num_threads(10)
    rows: list[dict[str, Any]] = []
    out_csv = cache / f"xai_fidelity_{args.split}.csv"
    for name, (repo, rev) in MODELS.items():
        conf = AutoConfig.from_pretrained(repo, revision=rev, cache_dir=hf_cache)
        proc = AutoImageProcessor.from_pretrained(repo, revision=rev, cache_dir=hf_cache)  # type: ignore[no-untyped-call]
        kw = {
            "revision": rev,
            "cache_dir": hf_cache,
            "use_safetensors": True,
            "attn_implementation": "eager",
        }
        model = AutoModelForVideoClassification.from_pretrained(repo, **kw).to(device).eval()
        model_cpu = AutoModelForVideoClassification.from_pretrained(
            repo, **kw
        ).eval()  # gradients on CPU
        n = int(getattr(conf, "num_frames", 16))
        rng = np.random.default_rng(1)
        for _split, clase, path in clips:
            enc = proc(
                sample_frames(path, n, "tutorial"),
                do_resize=False,
                do_center_crop=False,
                return_tensors="pt",
            )
            x = enc["pixel_values"].to(device)
            with torch.no_grad():
                target = int(model(pixel_values=x).logits.argmax(-1))
            pred = str(conf.id2label[target])
            occ = cell_scores(occlusion(model, x, target))
            sg = cell_scores(smoothgrad(model_cpu, x.cpu(), target))
            r = {
                "model": name, "clip": str(path),
                "right": int(pred == clase or is_correct(clase, pred, cfg)),
                "occlusion": deletion(model, x, target, list(np.argsort(-occ, kind="stable"))),
                "smoothgrad": deletion(model, x, target, list(np.argsort(-sg, kind="stable"))),
                "random": float(np.mean([deletion(model, x, target, list(rng.permutation(len(CELLS)))) for _ in range(5)])),
            }  # fmt: skip
            rows.append(r)
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print(f"{name}: {sum(r['model'] == name for r in rows)} clips", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
