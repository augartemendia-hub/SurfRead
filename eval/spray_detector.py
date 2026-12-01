# ruff: noqa: E501, N806  (X, Y: feature matrices; long table lines)
"""Train and evaluate the spray detector on the coach's spray polygons.

    uv run python eval/spray_detector.py [--spray data/labels/anotacion_spray_Axier.json]

Data: the frames the coach saw in ``scripts/anotar_spray.py`` (6 per top-of-wave turn), of the
turns marked "spray" or "no spray". Each frame is cropped around the SurfRead surfer box
(``out/propios/<clip>/track.csv``; ``spray.crop_boxes`` box heights) and described by frozen
DINOv2-small patch features (``surfread.spray``); a patch is spray if the coach's polygons cover
at least ``--pos`` of it, not spray if they cover nothing (in between: ignored). A logistic
regression on the patch features (class-balanced, L2) is evaluated **leaving one video out**:

- patch AUC;
- frame AUC of the spray amount (box areas) against "the coach drew spray in this frame";
- the frame-level threshold that best matches the coach (chosen on the other videos).

Then it is trained on all videos and saved to ``spray.weights`` (``models/``, git-ignored).
Features are cached in ``out/spray/feats.npz``. No API calls.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spray import auc, boxes, near

from surfread.config import load_config, resolve_repo_path
from surfread.spray import GRID, PatchFeatures, crop_square, patch_labels


def video_of(clip: str) -> Path:
    return next(p for p in Path("data/propios").iterdir() if p.stem == clip)


def build(spray_json: Path, k: float, cache: Path) -> dict[str, np.ndarray]:
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        if float(d["k"]) == k:
            return {key: d[key] for key in d.files}
    data = json.loads(spray_json.read_text(encoding="utf-8"))
    feats = PatchFeatures(load_config("wavecam"))
    X, Y, V, F, T, L = [], [], [], [], [], []
    for gi, g in enumerate(data["giros"]):
        if g["spray"] not in ("sí", "no hay spray"):
            continue
        bx = boxes(Path("out/propios") / g["clip"] / "track.csv")
        cap = cv2.VideoCapture(str(video_of(g["clip"])))
        crops, labs = [], []
        for fr in g["fotogramas"]:
            b = near(bx, fr["frame"])
            if b is None:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, fr["frame"])
            ok, img = cap.read()
            if not ok:
                continue
            crop, geo = crop_square(img, b, k)
            crops.append(crop)
            labs.append(patch_labels(fr["poligonos"], img.shape[:2], geo))
            F.append(int(bool(fr["poligonos"])))
            V.append(g["clip"])
            T.append(gi)
            L.append(g["maniobra"])
        cap.release()
        if crops:
            X.append(feats(crops))
            Y.extend(labs)
    out = {"X": np.concatenate(X), "Y": np.stack(Y), "video": np.array(V), "frame_spray": np.array(F),
           "turn": np.array(T), "label": np.array(L), "k": np.array(k)}  # fmt: skip
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


def fit(
    x: np.ndarray, y: np.ndarray, l2: float = 1e-3, iters: int = 300
) -> tuple[np.ndarray, float]:
    """Class-balanced logistic regression (full-batch Adam, on the GPU when there is one)."""
    import torch

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    xt = torch.from_numpy(np.ascontiguousarray(x, np.float32)).to(dev)
    yt = torch.from_numpy(y.astype(np.float32)).to(dev)
    w = torch.zeros(x.shape[1], device=dev, requires_grad=True)
    b = torch.zeros(1, device=dev, requires_grad=True)
    pos = float(y.mean())
    wt = torch.where(yt > 0, 0.5 / max(pos, 1e-6), 0.5 / max(1 - pos, 1e-6))
    opt = torch.optim.Adam([w, b], lr=0.05)
    for _ in range(iters):
        opt.zero_grad()
        z = xt @ w + b
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(z, yt, reduction="none") * wt
        ).mean()
        (loss + l2 * (w**2).sum()).backward()
        opt.step()
    return w.detach().cpu().numpy(), float(b.detach().cpu())


def turn_durations(
    spray_json: Path,
    lovo_w: dict[str, tuple[np.ndarray, float]],
    soft: np.ndarray,
    fs: np.ndarray,
    vids: np.ndarray,
    k: float,
) -> None:
    """Spray duration of every coach top-of-wave turn over all its frames (15 fps), each video
    scored by the head trained without it; snap vs top turn."""
    data = json.loads(spray_json.read_text(encoding="utf-8"))
    feats = PatchFeatures(load_config("wavecam"))
    rows = []
    for g in data["giros"]:
        lab = g["maniobra"].replace("closeout_", "")
        bx = boxes(Path("out/propios") / g["clip"] / "track.csv")
        cap = cv2.VideoCapture(str(video_of(g["clip"])))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, round(fps / 15))
        f0, f1 = int(max(0.0, g["inicio_s"] - 0.2) * fps), int((g["fin_s"] + 0.4) * fps)
        crops = []
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        for f in range(f0, f1 + 1):
            ok, img = cap.read()
            if not ok:
                break
            b = near(bx, f)
            if (f - f0) % step == 0 and b is not None:
                crops.append(crop_square(img, b, k)[0])
        cap.release()
        if not crops or g["clip"] not in lovo_w:
            continue
        w, b0 = lovo_w[g["clip"]]
        others = vids != g["clip"]
        cands = np.unique(soft[others])
        thr = max(cands, key=lambda t: np.mean((soft[others] >= t) == fs[others]))
        pr = np.concatenate([1 / (1 + np.exp(-(feats(crops[i : i + 32]) @ w + b0)))
                             for i in range(0, len(crops), 32)])  # fmt: skip
        area = pr.sum(axis=1) * (k / GRID) ** 2 / 0.5
        rows.append({"label": lab, "spray_s": float((area >= thr).sum() * step / fps),
                     "peak": float(area.max()), "coach": g["spray"]})  # fmt: skip
    print("\nautomatic spray per turn (each video scored by the head trained without it):")
    for lab in ("snap", "top_turn", "re_entry"):
        sel = [r for r in rows if r["label"] == lab]
        print(f"  {lab:8s} n={len(sel):2d} spray time median {np.median([r['spray_s'] for r in sel]):.2f} s"
              f" · peak area median {np.median([r['peak'] for r in sel]):.2f}")  # fmt: skip
    sn = [r for r in rows if r["label"] == "snap"]
    tp = [r for r in rows if r["label"] == "top_turn"]
    for m in ("spray_s", "peak"):
        both = sn + tp
        y = np.array([r["label"] == "snap" for r in both])
        x = np.array([r[m] for r in both])
        hits = 0
        for i in range(len(both)):
            mask = np.arange(len(both)) != i
            best = max(np.unique(x[mask]), key=lambda t: np.mean((x[mask] >= t) == y[mask]))
            hits += int((x[i] >= best) == y[i])
        print(f"  snap vs top turn, {m}: AUC {auc([r[m] for r in sn], [r[m] for r in tp]):.2f}, "
              f"threshold leave-one-out {100 * hits / len(both):.0f} % (majority {100 * y.mean():.0f} %)")  # fmt: skip
    np.save(resolve_repo_path("out/spray/turns.npy"), np.array(rows, dtype=object))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spray", type=Path, default=Path("data/labels/anotacion_spray_Axier.json"))
    ap.add_argument("--pos", type=float, default=0.3)
    args = ap.parse_args(argv)
    cfg = load_config("rules")["spray"]
    k = float(cfg["crop_boxes"])
    d = build(args.spray, k, resolve_repo_path("out/spray/feats.npz"))
    X, Y = d["X"].astype(np.float32), d["Y"]
    n, p, _ = X.shape
    videos = sorted(set(d["video"]))
    print(f"{n} frames ({int(d['frame_spray'].sum())} with spray) from {len(videos)} videos, "
          f"{p} patches each")  # fmt: skip
    scores = np.zeros((n, p), np.float32)
    lovo_w: dict[str, tuple[np.ndarray, float]] = {}
    for v in videos:
        tr = d["video"] != v
        xs, ys = X[tr].reshape(-1, X.shape[2]), Y[tr].ravel()
        keep = (ys >= args.pos) | (ys == 0)
        w, b = fit(xs[keep], (ys[keep] >= args.pos).astype(np.float32))
        lovo_w[v] = (w, b)
        z = X[~tr] @ w + b
        scores[~tr] = 1 / (1 + np.exp(-z))
    lab = Y.ravel()
    keep = (lab >= args.pos) | (lab == 0)
    sc = scores.ravel()
    patch_auc = auc(list(sc[keep & (lab >= args.pos)]), list(sc[keep & (lab == 0)]))
    print(f"patch AUC (leave one video out): {patch_auc:.3f}")
    thr = float(cfg["patch_threshold"])
    amount = (scores >= thr).sum(axis=1) * (k / GRID) ** 2 / 0.5
    soft = scores.sum(axis=1) * (k / GRID) ** 2 / 0.5
    fs = d["frame_spray"].astype(bool)
    print(f"frame AUC, area of patches >= {thr}: {auc(list(amount[fs]), list(amount[~fs])):.3f} · "
          f"soft area: {auc(list(soft[fs]), list(soft[~fs])):.3f}")  # fmt: skip
    # frame threshold chosen on the other videos
    hits = 0
    for v in videos:
        tr = d["video"] != v
        cands = np.unique(soft[tr])
        best = max(cands, key=lambda t: np.mean((soft[tr] >= t) == fs[tr]))
        hits += int(((soft[~tr] >= best) == fs[~tr]).sum())
    print(f"frame accuracy, threshold leaving one video out: {100 * hits / n:.0f} % "
          f"(majority {100 * max(fs.mean(), 1 - fs.mean()):.0f} %)")  # fmt: skip
    np.savez(resolve_repo_path("out/spray/loo_scores.npz"), soft=soft, video=d["video"],
             turn=d["turn"], label=d["label"], frame_spray=fs)  # fmt: skip
    np.savez(resolve_repo_path("out/spray/lovo_w.npz"),
             **{f"w_{v}": w for v, (w, _) in lovo_w.items()},
             **{f"b_{v}": np.array(b) for v, (_, b) in lovo_w.items()})  # fmt: skip
    cands = np.unique(soft)
    best = max(cands, key=lambda t: np.mean((soft >= t) == fs))
    print(f"frame threshold on all videos (spray.frame_area): {best:.2f} box areas")
    turn_durations(args.spray, lovo_w, soft, fs, d["video"], k)
    # final model on everything
    xs, ys = X.reshape(-1, X.shape[2]), Y.ravel()
    keep = (ys >= args.pos) | (ys == 0)
    w, b = fit(xs[keep], (ys[keep] >= args.pos).astype(np.float32))
    out = resolve_repo_path(str(cfg["weights"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, w=w, b=np.array(b))
    print("weights:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
