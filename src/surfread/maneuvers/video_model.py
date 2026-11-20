"""R4 model 2: manoeuvre classifier on video, a frozen VideoMAE encoder + a linear head.

``n_frames`` frames are sampled evenly over the surfer track and cropped around the
surfer (the M1 crop window times ``crop_margin``; the whole frame, padded square, when
there is no track). A pretrained VideoMAE (``encoder`` in ``config/maneuver_model.yaml``)
turns them into one embedding, and a small linear head trained on the dataset classes
labels it. Each clip is also embedded mirrored: training uses both views as
augmentation, prediction averages them.

The encoder weights (CC-BY-NC 4.0: research only, no commercial use) and the head
(trained on third-party clips) are downloaded to / saved in ``models/`` (git-ignored)
and never published. Needs the ``video`` extra (``transformers``).
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from surfread.config import resolve_repo_path
from surfread.maneuvers.learned import FloatArray, Prediction, balanced_accuracy

U8Array = npt.NDArray[np.uint8]
_MEAN = np.array([0.485, 0.456, 0.406])
_STD = np.array([0.229, 0.224, 0.225])


def sample_indices(start: int, end: int, n: int) -> npt.NDArray[np.int64]:
    """``n`` frame indices spread evenly over ``start..end`` (inclusive)."""
    return np.round(np.linspace(start, max(start, end), n)).astype(np.int64)


def square_crop(frame: U8Array, cx: float, cy: float, side: float, size: int) -> U8Array:
    """Square window centred on (cx, cy), padded with edge pixels, resized to ``size``."""
    h, w = frame.shape[:2]
    half = max(2, round(side / 2))
    x0, y0 = round(cx) - half, round(cy) - half
    pad = max(0, -x0, -y0, x0 + 2 * half - w, y0 + 2 * half - h)
    if pad:
        frame = np.asarray(
            cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_REPLICATE), np.uint8
        )
        x0, y0 = x0 + pad, y0 + pad
    win = frame[y0 : y0 + 2 * half, x0 : x0 + 2 * half]
    return np.asarray(cv2.resize(win, (size, size), interpolation=cv2.INTER_AREA), np.uint8)


def clip_frames(
    video: Path,
    crop: FloatArray | None,
    start: int,
    cfg: dict[str, Any],
) -> U8Array:
    """(n_frames, size, size, 3) RGB crops of a clip.

    ``crop``: per-track-frame (cx, cy, side) from M1, starting at frame ``start``; None
    samples the whole clip uncropped (frame padded to a square)."""
    v = cfg["video"]
    n, size, margin = int(v["n_frames"]), int(v["size"]), float(v["crop_margin"])
    cap = cv2.VideoCapture(str(video))
    frames: list[U8Array] = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(np.asarray(f, np.uint8))
    cap.release()
    if not frames:
        raise ValueError(f"cannot read frames from {video}")
    if crop is not None and len(crop):
        lo, hi = start, min(start + len(crop) - 1, len(frames) - 1)
    else:
        lo, hi = 0, len(frames) - 1
    out = []
    for i in sample_indices(lo, hi, n):
        f = frames[int(i)]
        if crop is not None and len(crop):
            cx, cy, side = crop[min(int(i) - start, len(crop) - 1)]
            win = square_crop(f, cx, cy, side * margin, size)
        else:
            h, w = f.shape[:2]
            win = square_crop(f, w / 2, h / 2, max(w, h), size)
        out.append(cv2.cvtColor(win, cv2.COLOR_BGR2RGB))
    return np.stack(out)


def crop_from_dir(out_dir: Path) -> tuple[FloatArray, int] | None:
    """(crop windows, first frame) from a run's ``track.csv``; None without a track."""
    import csv

    path = out_dir / "track.csv"
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    crop = np.array([[float(r["crop_cx"]), float(r["crop_cy"]), float(r["crop_side"])]
                     for r in rows])  # fmt: skip
    return crop, int(rows[0]["frame"])


class VideoEncoder:
    """Frozen pretrained VideoMAE: frames → one embedding (mean of the last tokens)."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        import os

        enc = cfg["encoder"]
        cache = resolve_repo_path(str(enc["cache_dir"]))
        # Keep every Hugging Face file (hub and xet caches) inside models/.
        os.environ.setdefault("HF_HOME", str(cache))
        os.environ.setdefault("HF_XET_CACHE", str(cache / "xet"))
        try:
            transformers = importlib.import_module("transformers")
        except ImportError as exc:
            raise RuntimeError("the video model needs the extra: uv sync --extra video") from exc
        import torch

        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model: Any = transformers.VideoMAEForVideoClassification.from_pretrained(
            str(enc["name"]), revision=str(enc.get("revision", "main")), cache_dir=str(cache)
        ).to(self.device)
        self.model.eval()

    def embed(self, frames: U8Array) -> FloatArray:
        """(D,) embedding of (T, H, W, 3) RGB frames."""
        import torch

        x = (frames.astype(np.float64) / 255.0 - _MEAN) / _STD
        t = torch.tensor(x.transpose(0, 3, 1, 2)[None], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            out = self.model(pixel_values=t, output_hidden_states=True)
            z = out.hidden_states[-1].mean(dim=1)
            norm = getattr(self.model, "fc_norm", None)
            if norm is not None:
                z = norm(z)
        return np.asarray(z[0].float().cpu().numpy(), dtype=np.float64)

    def embed_views(self, frames: U8Array) -> FloatArray:
        """(2, D): the clip as filmed and mirrored left-right."""
        return np.stack([self.embed(frames), self.embed(frames[:, :, ::-1].copy())])


class VideoClassifier:
    """Linear head on VideoMAE embeddings + its normalisation (``models/``)."""

    def __init__(self, weight: FloatArray, bias: FloatArray, classes: list[str],
                 mean: FloatArray, std: FloatArray, cfg: dict[str, Any]) -> None:  # fmt: skip
        self.weight, self.bias, self.classes = weight, bias, classes
        self.mean, self.std, self.cfg = mean, std, cfg

    def predict_views(self, views: FloatArray) -> Prediction:
        """Classify (V, D) embeddings of one clip (probabilities averaged over views)."""
        z = (views - self.mean) / self.std
        logits = z @ self.weight.T + self.bias
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        p = (e / e.sum(axis=1, keepdims=True)).mean(axis=0)
        k = int(np.argmax(p))
        probs = {c: round(float(v), 3) for c, v in zip(self.classes, p, strict=True)}
        return Prediction(self.classes[k], float(p[k]), probs, source="video model")

    def save(self, path: Path) -> None:
        import torch

        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"weight": self.weight.tolist(), "bias": self.bias.tolist(),
             "classes": self.classes, "mean": self.mean.tolist(), "std": self.std.tolist(),
             "cfg": self.cfg},
            path,
        )  # fmt: skip

    @classmethod
    def load(cls, path: Path) -> VideoClassifier:
        import torch

        b = torch.load(path, map_location="cpu", weights_only=False)
        return cls(np.array(b["weight"]), np.array(b["bias"]), list(b["classes"]),
                   np.array(b["mean"]), np.array(b["std"]), b["cfg"])  # fmt: skip


def train_head(
    train_x: list[FloatArray],
    train_y: list[int],
    val_x: list[FloatArray],
    val_y: list[int],
    classes: list[str],
    cfg: dict[str, Any],
    log: Any = None,
) -> tuple[VideoClassifier, list[dict[str, float]]]:
    """Fit the linear head on (V, D) view embeddings; keep the best val balanced accuracy."""
    import torch
    from torch import nn

    t = cfg["video_train"]
    torch.manual_seed(int(t["seed"]))
    xs = np.concatenate(train_x)  # every view is a training sample
    ys = np.concatenate([[y] * len(x) for x, y in zip(train_x, train_y, strict=True)])
    mean, std = xs.mean(axis=0), xs.std(axis=0) + 1e-6
    k = len(classes)
    counts = np.bincount(ys, minlength=k).astype(np.float64)
    w_cls = torch.tensor(counts.sum() / (k * np.maximum(counts, 1)), dtype=torch.float32)
    head = nn.Sequential(nn.Dropout(float(t["dropout"])), nn.Linear(xs.shape[1], k))
    opt = torch.optim.AdamW(head.parameters(), lr=float(t["lr"]),
                            weight_decay=float(t["weight_decay"]))  # fmt: skip
    loss_fn = nn.CrossEntropyLoss(weight=w_cls, label_smoothing=float(t["label_smoothing"]))
    xt = torch.tensor((xs - mean) / std, dtype=torch.float32)
    yt = torch.tensor(ys, dtype=torch.long)
    vy = np.array(val_y)
    hist: list[dict[str, float]] = []
    best: tuple[float, VideoClassifier | None] = (-1.0, None)
    for epoch in range(int(t["epochs"])):
        head.train()
        opt.zero_grad()
        loss = loss_fn(head(xt), yt)
        loss.backward()
        opt.step()
        lin: nn.Linear = head[1]  # type: ignore[assignment]
        clf = VideoClassifier(lin.weight.detach().numpy().astype(np.float64),
                              lin.bias.detach().numpy().astype(np.float64),
                              classes, mean, std, cfg)  # fmt: skip
        pred = np.array([classes.index(clf.predict_views(x).label) for x in val_x])
        bal = balanced_accuracy(vy, pred, k)
        hist.append({"epoch": epoch + 1, "loss": float(loss.detach()), "val_bal_acc": bal})
        if log is not None and (epoch + 1) % 25 == 0:
            log(f"epoch {epoch + 1:4d}  loss {float(loss.detach()):.3f}  val bal acc {bal:.3f}")
        if bal > best[0]:
            best = (bal, clf)
    assert best[1] is not None
    return best[1], hist


def fuse(pose: Prediction | None, video: Prediction | None, w_pose: float) -> Prediction | None:
    """Weighted mean of the two models' probabilities (either may be missing)."""
    if pose is None or video is None:
        return pose or video
    probs = {c: w_pose * pose.probs.get(c, 0.0) + (1 - w_pose) * video.probs.get(c, 0.0)
             for c in video.probs}  # fmt: skip
    label = max(probs, key=lambda c: probs[c])
    rounded = {c: round(v, 3) for c, v in probs.items()}
    return Prediction(label, probs[label], rounded, source="pose+video")
