"""Learned wave segmenter: frozen DINOv2-small features + a small head (stage 6).

The head predicts, per pixel, resto (0) / cara (1) / espuma (2) of the surfed wave from the
DINOv2 patch features of the frame and a heat map of the surfer's box (which wave is the
surfed one). It is trained on pseudo-labels: the stage 5 method on unannotated clips of
the open dataset's train split, kept only where two independent cues agree
(``eval/autoetiquetar.py``, ``eval/entrenar_segmentador.py``). DINOv2-small
(``facebook/dinov2-small``, Apache-2.0) runs locally; no API or LLM call.
"""

from __future__ import annotations

import functools
import importlib
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from surfread.config import resolve_repo_path

Frame = npt.NDArray[np.uint8]
FloatArray = npt.NDArray[np.float32]
Box = tuple[float, float, float, float]

GRID_W, GRID_H, PATCH = 32, 18, 14  # input 448 x 252
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


@functools.lru_cache(maxsize=1)
def _backbone(name: str, revision: str, cache_dir: str) -> tuple[Any, Any, str]:
    import os

    cache = resolve_repo_path(cache_dir)
    os.environ.setdefault("HF_HOME", str(cache))
    os.environ.setdefault("HF_XET_CACHE", str(cache / "xet"))
    try:
        transformers = importlib.import_module("transformers")
    except ImportError as exc:
        raise RuntimeError("the segmenter needs the extra: uv sync --extra video") from exc
    import torch

    kw = {"revision": revision, "cache_dir": str(cache)}
    model = transformers.AutoModel.from_pretrained(name, **kw).eval()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    return torch, model.to(dev), dev


def box_map(box: Box | None, size: tuple[int, int]) -> FloatArray:
    """Gaussian heat map of the surfer box on the patch grid (zeros without a surfer).
    ``size`` is the (w, h) of the image the box is given in."""
    m = np.zeros((GRID_H, GRID_W), np.float32)
    if box is None:
        return m
    w, h = size
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2 / w * GRID_W, (y1 + y2) / 2 / h * GRID_H
    sx, sy = max((x2 - x1) / w * GRID_W, 1.0), max((y2 - y1) / h * GRID_H, 1.0)
    yy, xx = np.mgrid[:GRID_H, :GRID_W].astype(np.float32)
    return np.asarray(np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2) / 2), np.float32)


class Features:
    """DINOv2-small patch features of a BGR frame: (384, GRID_H, GRID_W)."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        c = cfg["segmentador"]
        self.torch, self.model, self.dev = _backbone(
            str(c["backbone"]), str(c["revision"]), str(c["cache_dir"])
        )

    def __call__(self, bgr: Frame) -> FloatArray:
        rgb = cv2.cvtColor(
            cv2.resize(bgr, (GRID_W * PATCH, GRID_H * PATCH), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2RGB,
        )
        x = (rgb.astype(np.float32) / 255 - MEAN) / STD
        t = self.torch.from_numpy(x.transpose(2, 0, 1)[None]).to(self.dev)
        with self.torch.no_grad():
            tok = self.model(pixel_values=t).last_hidden_state[0, 1:]
        f = tok.reshape(GRID_H, GRID_W, -1).permute(2, 0, 1).cpu().numpy()
        return np.asarray(f, np.float32)


def make_head(torch: Any, channels: int = 385) -> Any:
    """The small head: features + box map → 3 classes on the patch grid."""
    nn = torch.nn
    return nn.Sequential(
        nn.Conv2d(channels, 128, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(128, 64, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 3, 1),
    )


class WaveSegmenter:
    """Trained head on DINOv2 features: (cara, espuma) masks for a frame."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.features = Features(cfg)
        torch = self.features.torch
        path = resolve_repo_path(str(cfg["segmentador"]["weights"]))
        if not path.is_file():
            raise FileNotFoundError(f"segmenter weights not found: {path}")
        self.head = make_head(torch)
        self.head.load_state_dict(torch.load(path, map_location="cpu"))
        self.head.eval().to(self.features.dev)

    def probs(self, bgr: Frame, box: Box | None, size: tuple[int, int]) -> FloatArray:
        """Class probabilities (3, h, w) at ``size`` = (w, h); ``box`` in ``bgr`` pixels."""
        torch = self.features.torch
        h, w = bgr.shape[:2]
        f = np.concatenate([self.features(bgr), box_map(box, (w, h))[None]], axis=0)
        with torch.no_grad():
            logits = self.head(torch.from_numpy(f[None]).to(self.features.dev))
            up = torch.nn.functional.interpolate(
                logits, size=(size[1], size[0]), mode="bilinear"
            ).softmax(1)
        return np.asarray(up[0].cpu().numpy(), np.float32)

    def __call__(self, bgr: Frame, box: Box | None) -> tuple[npt.NDArray[np.bool_], ...]:
        torch = self.features.torch
        h, w = bgr.shape[:2]
        f = np.concatenate([self.features(bgr), box_map(box, (w, h))[None]], axis=0)
        with torch.no_grad():
            logits = self.head(torch.from_numpy(f[None]).to(self.features.dev))
            up = torch.nn.functional.interpolate(logits, size=(h, w), mode="bilinear")
        lab = up[0].argmax(0).cpu().numpy()
        return np.asarray(lab == 1), np.asarray(lab == 2)


def top_tilt(
    wave: npt.NDArray[np.bool_], min_elongation: float = 1.5, min_area: float = 0.08
) -> float:
    """Angle (degrees, + = rising to the right) of the long axis of the wave mask's largest
    blob (principal axis of its pixels); NaN when there is no blob or it is not elongated
    enough to have a direction, or smaller than ``min_area`` of the frame (a small blob's
    direction is noise). Loose blobs of foam elsewhere are ignored. The long axis
    also works for a wave that runs almost vertical in the image, where a line fitted to
    the top of each column does not."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(wave.astype(np.uint8), connectivity=8)
    if n <= 1:
        return float("nan")
    blob = lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero(blob)
    if xs.size < max(10, min_area * wave.size):
        return float("nan")
    vals, vecs = np.linalg.eigh(np.cov(np.vstack([xs, ys]).astype(np.float64)))
    if np.sqrt(vals[1] / max(vals[0], 1e-6)) < min_elongation:
        return float("nan")
    major = vecs[:, 1]
    ang = float(np.degrees(np.arctan2(-major[1], major[0])))
    return (ang + 90.0) % 180.0 - 90.0
