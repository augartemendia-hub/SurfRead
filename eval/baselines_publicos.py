"""Public surf-manoeuvre models of the dataset author as baselines (VideoMAE, TimeSformer).

    uv run python eval/baselines_publicos.py --split test                     # HF test
    uv run python eval/baselines_publicos.py --root data/propios_clips --split test  # own

``2nzi/videomae-surf-analytics`` and ``2nzi/timesformer-surf-analytics`` (CC BY-NC 4.0,
fine-tuned end to end on the surf-maneuvers dataset; their card reports 85.3 % on a 211-clip
test set, the size of our test split). Weights pinned by revision in ``models/hf`` (only
config, preprocessor and safetensors were downloaded). Each clip: frames sampled uniformly
over the whole clip (16 for VideoMAE, 8 for TimeSformer), the model's own preprocessor, argmax.
Prints accuracy, balanced accuracy and 95 % bootstrap intervals (as ``evaluar_modelos.py``)
and writes ``<out>/publicos_<split>.csv``. No API calls.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluar_modelos import bootstrap

from surfread.config import resolve_repo_path
from surfread.eval_hf import clip_id, is_correct, list_clips, load_eval_config

MODELS = {
    "videomae_2nzi": ("2nzi/videomae-surf-analytics", "3ef3e95682533684ce1948da92c44fdf7b3e2e0f"),
    "timesformer_2nzi": (
        "2nzi/timesformer-surf-analytics",
        "fed1adc5d04547b1162c1817818c6399de3a1e6a",
    ),
}


def surfer_boxes(track_csv: Path) -> dict[int, tuple[float, float, float, float]]:
    """SurfRead's surfer box per frame of a clip (empty if the clip was not tracked)."""
    out: dict[int, tuple[float, float, float, float]] = {}
    if not track_csv.exists():
        return out
    with track_csv.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                out[int(r["frame"])] = (
                    float(r["x1"]),
                    float(r["y1"]),
                    float(r["x2"]),
                    float(r["y2"]),
                )
            except (TypeError, ValueError):
                continue
    return out


Box = tuple[float, float, float, float]


def crop_on_surfer(
    frames: list[np.ndarray], idx: np.ndarray, bx: dict[int, Box], zoom: float
) -> list[np.ndarray]:
    """Square crops of side ``zoom`` x the surfer's longer box side (median over the clip),
    centred on the box of each frame (nearest tracked frame), resized to 224 x 224."""
    if not bx:
        return [cv2.resize(f, (224, 224), interpolation=cv2.INTER_AREA) for f in frames]
    known = np.array(sorted(bx))
    side = zoom * float(np.median([max(b[2] - b[0], b[3] - b[1]) for b in bx.values()]))
    out = []
    for f, i in zip(frames, idx, strict=True):
        b = bx[int(known[np.argmin(np.abs(known - i))])]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        h, w = f.shape[:2]
        s = min(side, w, h)
        x0 = int(np.clip(cx - s / 2, 0, w - s))
        y0 = int(np.clip(cy - s / 2, 0, h - s))
        out.append(
            cv2.resize(
                f[y0 : int(y0 + s), x0 : int(x0 + s)], (224, 224), interpolation=cv2.INTER_AREA
            )
        )
    return out


def sample_indices(path: Path, n: int, mode: str) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    lo, hi = 0, max(total - 1, 0)
    if mode != "uniforme" and total > 4 * n:
        mid = total // 2
        lo, hi = mid - 2 * n, mid + 2 * n - 1
    return np.linspace(lo, hi, n).round().astype(int)


def sample_frames(path: Path, n: int, mode: str = "uniforme") -> list[np.ndarray]:
    """``n`` RGB frames: spread evenly over the clip (``uniforme``), or over a centred window
    of ``n * 4`` frames squashed to 224 x 224 (``tutorial``: the pytorchvideo recipe of the
    Hugging Face VideoMAE fine-tuning tutorial, sample rate 4, Resize without crop)."""
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    lo, hi = 0, max(total - 1, 0)
    if mode in ("tutorial", "raw") and total > 4 * n:
        mid = total // 2
        lo, hi = mid - 2 * n, mid + 2 * n - 1
    frames: list[np.ndarray] = []
    for i in np.linspace(lo, hi, n).round().astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if not ok:
            f = frames[-1] if frames else np.zeros((224, 224, 3), np.uint8)
        else:
            f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            if mode == "tutorial":
                f = cv2.resize(f, (224, 224), interpolation=cv2.INTER_AREA)
        frames.append(f)
    cap.release()
    return frames


def main(argv: list[str] | None = None) -> int:
    import torch
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForVideoClassification

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, help="dataset root (default: config/eval_hf.yaml)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", type=Path, help="where to write the CSV (default: config out)")
    ap.add_argument("--muestreo", choices=["uniforme", "tutorial"], default="uniforme")
    ap.add_argument("--recorte", type=float, default=0.0,
                    help="crop on the surfer: side = this x the box (0 = whole frame)")  # fmt: skip
    ap.add_argument("--cache", type=Path, help="per-clip cache with track.csv (for --recorte)")
    ap.add_argument(
        "--si-menor",
        type=float,
        default=1.0,
        help="crop only clips whose surfer (median box height) is below this share of the frame",
    )
    args = ap.parse_args(argv)
    cfg = load_eval_config()
    root = resolve_repo_path(str(args.root)) if args.root else cfg["root"]
    out = resolve_repo_path(str(args.out)) if args.out else cfg["out"]
    clips = list_clips(root, [args.split])
    split_of = {str(p): sp for sp, _, p in clips}
    cls_of = {str(p): c for _, c, p in clips}
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    cache = str(resolve_repo_path("models/hf"))
    rows: list[dict[str, str]] = [{"clip": str(p), "clase": c} for _, c, p in clips]
    for name, (repo, rev) in MODELS.items():
        conf = AutoConfig.from_pretrained(repo, revision=rev, cache_dir=cache)
        proc = AutoImageProcessor.from_pretrained(  # type: ignore[no-untyped-call]
            repo, revision=rev, cache_dir=cache
        )
        model = AutoModelForVideoClassification.from_pretrained(
            repo, revision=rev, cache_dir=cache, use_safetensors=True
        )
        model.eval().to(device)
        n = int(getattr(conf, "num_frames", 16))
        for row, (_, _, path) in zip(rows, clips, strict=True):
            small = True
            if args.recorte > 0 and args.si_menor < 1.0:
                cd = resolve_repo_path(str(args.cache)) / "clips"
                bx0 = surfer_boxes(
                    cd / clip_id(split_of[str(path)], cls_of[str(path)], path) / "track.csv"
                )
                cap0 = cv2.VideoCapture(str(path))
                frame_h = cap0.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1.0
                cap0.release()
                hs = [b[3] - b[1] for b in bx0.values()]
                small = bool(hs) and float(np.median(hs)) / frame_h < args.si_menor
            if args.recorte > 0 and small:
                raw = sample_frames(path, n, "raw")
                cdir = (
                    resolve_repo_path(str(args.cache))
                    / "clips"
                    / clip_id(split_of[str(path)], cls_of[str(path)], path)
                )
                frames = crop_on_surfer(raw, sample_indices(path, n, "tutorial"),
                                        surfer_boxes(cdir / "track.csv"), args.recorte)  # fmt: skip
                inputs = proc(frames, do_resize=False, do_center_crop=False, return_tensors="pt")
            elif args.muestreo == "tutorial" or args.recorte > 0:
                frames = sample_frames(path, n, "tutorial")
                inputs = proc(frames, do_resize=False, do_center_crop=False, return_tensors="pt")
            else:
                frames = sample_frames(path, n, args.muestreo)
                inputs = proc(frames, return_tensors="pt")
            inputs = inputs.to(device)
            with torch.no_grad():
                logits = model(**inputs).logits
            row[name] = str(conf.id2label[int(logits.argmax(-1))])
        print(f"{name}: {len(rows)} clips")

    # Map the dataset class names they predict to our labels (accept lists of eval_hf.yaml).
    labels = np.array([r["clase"] for r in rows])
    present = sorted(set(labels))
    counts = {k: int((labels == k).sum()) for k in present}
    major = max(counts, key=lambda k: counts[k])
    n, k = len(rows), len(present)
    print(f"{args.split}: {n} clips · {counts}")
    print("| | acierto | IC 95 % | acierto medio por clase | IC 95 % |")
    print("|---|---|---|---|---|")
    print(f"| siempre «{major}» | {100 * counts[major] / n:.0f} % | | {100 / k:.0f} % | |")
    for name in MODELS:
        hits = np.array(
            [r[name] == r["clase"] or is_correct(r["clase"], r[name], cfg) for r in rows],
            dtype=float,
        )
        bal = np.mean([hits[labels == c].mean() for c in present])
        lo, hi, blo, bhi = bootstrap(hits, labels)
        per = ", ".join(f"{c} {100 * hits[labels == c].mean():.0f}" for c in present)
        print(f"| {name} | {100 * hits.mean():.0f} % | {100 * lo:.0f}-{100 * hi:.0f} | "
              f"{100 * bal:.0f} % | {100 * blo:.0f}-{100 * bhi:.0f} |  ({per})")  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    tag = f"recorte{args.recorte:g}" if args.recorte > 0 else args.muestreo
    if args.recorte > 0 and args.si_menor < 1.0:
        tag += f"_si{args.si_menor:g}"
    path = out / f"publicos_{args.split}_{tag}.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("filas:", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
