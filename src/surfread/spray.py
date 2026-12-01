"""Spray detector: how much water the surfer throws, frame by frame (snap vs top turn).

The coach's rule is "no spray, no snap", and on own footage the spray separates the snap from
the top turn by how long it lasts (``eval/spray.py``). Spray is grey and semi-transparent, not
white foam, so a colour threshold cannot tell it from the wave's foam. Instead, a square crop
around the surfer (``crop_boxes`` box heights, centred on the box) is described by frozen
DINOv2-small patch features (``facebook/dinov2-small``, Apache-2.0, as in ``surfread.waveseg``)
and a linear classifier per patch, trained on the coach's spray polygons
(``eval/spray_detector.py``), gives the probability that the patch is spray. The amount is the
spray area in surfer-box areas. Runs locally; no API or LLM call.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from surfread.config import resolve_repo_path

Frame = npt.NDArray[np.uint8]
FloatArray = npt.NDArray[np.float32]
Box = tuple[float, float, float, float]

SIDE, PATCH = 224, 14
GRID = SIDE // PATCH  # 16 x 16 patches
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def crop_square(frame: Frame, box: Box, k: float) -> tuple[Frame, tuple[float, float, float]]:
    """Square crop of side ``k`` x box height centred on the box (padded with grey at the
    border), resized to ``SIDE``. Returns the crop and (x0, y0, side) in frame pixels."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = max(k * (box[3] - box[1]), 8.0)
    x0, y0 = cx - side / 2, cy - side / 2
    m = np.array([[SIDE / side, 0, -x0 * SIDE / side], [0, SIDE / side, -y0 * SIDE / side]])
    crop = cv2.warpAffine(frame, m, (SIDE, SIDE), flags=cv2.INTER_AREA,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(128, 128, 128))  # fmt: skip
    return np.asarray(crop, np.uint8), (x0, y0, side)


class PatchFeatures:
    """DINOv2-small patch features of square crops: (n, GRID*GRID, 384)."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        from surfread.waveseg import _backbone

        c = cfg["segmentador"]
        self.torch, self.model, self.dev = _backbone(
            str(c["backbone"]), str(c["revision"]), str(c["cache_dir"])
        )

    def __call__(self, crops: list[Frame]) -> FloatArray:
        torch = self.torch
        x = np.stack([(cv2.cvtColor(c, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - MEAN) / STD
                      for c in crops]).transpose(0, 3, 1, 2)  # fmt: skip
        with torch.no_grad():
            tok = self.model(pixel_values=torch.from_numpy(x).to(self.dev)).last_hidden_state
        return np.asarray(tok[:, 1:].cpu().numpy(), np.float32)


def patch_labels(polys: list[list[list[int]]], frame_shape: tuple[int, int],
                 crop: tuple[float, float, float]) -> FloatArray:  # fmt: skip
    """Share of each crop patch covered by the spray polygons (GRID*GRID,)."""
    mask = np.zeros(frame_shape, np.uint8)
    for p in polys:
        cv2.fillPoly(mask, [np.array(p, np.int32)], 1)
    x0, y0, side = crop
    m = np.array([[SIDE / side, 0, -x0 * SIDE / side], [0, SIDE / side, -y0 * SIDE / side]])
    warped = cv2.warpAffine(mask.astype(np.float32), m, (SIDE, SIDE), flags=cv2.INTER_AREA)
    return np.asarray(
        warped.reshape(GRID, PATCH, GRID, PATCH).mean(axis=(1, 3)).ravel(), np.float32
    )


class SprayDetector:
    """Trained linear head on DINOv2 patch features (weights from ``eval/spray_detector.py``)."""

    def __init__(self, cfg: dict[str, Any], wave_cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.features = PatchFeatures(wave_cfg)
        path = resolve_repo_path(str(cfg["weights"]))
        w = np.load(path)
        self.w, self.b = w["w"].astype(np.float32), float(w["b"])

    def probs(self, frames: list[Frame], boxes: list[Box]) -> FloatArray:
        """Spray probability per patch (n, GRID*GRID)."""
        crops = [
            crop_square(f, b, float(self.cfg["crop_boxes"]))[0]
            for f, b in zip(frames, boxes, strict=True)
        ]
        out = []
        for i in range(0, len(crops), 32):
            z = self.features(crops[i : i + 32]) @ self.w + self.b
            out.append(1 / (1 + np.exp(-z)))
        return np.asarray(np.concatenate(out), np.float32)

    def amount(self, frames: list[Frame], boxes: list[Box]) -> FloatArray:
        """Spray per frame in surfer-box areas: summed patch probabilities x patch area.

        A patch covers (k*h/GRID)^2 frame pixels; a box is about 0.5 h^2 (aspect ~0.5).
        Compared with ``frame_area`` (calibrated on the coach's frames)."""
        p = self.probs(frames, boxes)
        k = float(self.cfg["crop_boxes"])
        return np.asarray(p.sum(axis=1) * (k / GRID) ** 2 / 0.5, np.float32)


def weights_exist(cfg: dict[str, Any]) -> bool:
    return Path(resolve_repo_path(str(cfg["weights"]))).is_file()
