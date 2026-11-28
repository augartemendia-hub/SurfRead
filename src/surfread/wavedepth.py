"""Stage 5: depth cue for the crest, from an open monocular depth model.

Depth Anything V2 Small (``depth-anything/Depth-Anything-V2-Small-hf``, Apache-2.0,
Hugging Face ``transformers``, run locally; no API or LLM call) gives a relative inverse
depth per pixel. A wave face stands up in front of the sea behind it, so going down the
image the scene gets nearer at the crest. The row profile of that change (mean positive
``d inverse-depth / dy`` across the width) is a cue for ``wavelines.track_crest``.

Owner's annotation (7 clips): row-band IoU 0.747 -> 0.773, crest error 0.074 -> 0.054 image
heights (hollow wave 0.67 -> 0.90; owner's videos unchanged). About 40 ms per frame on the
Apple GPU; run on one frame in ``profundidad.every``. Settings in ``config/wavecam.yaml``
(``profundidad``: pinned revision, files kept inside ``models/hf``). Needs the optional
extra ``video``.
"""

from __future__ import annotations

import functools
import importlib
from collections.abc import Iterable
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from surfread.config import resolve_repo_path

Frame = npt.NDArray[np.uint8]
FloatArray = npt.NDArray[np.float64]


@functools.lru_cache(maxsize=1)
def _load(name: str, revision: str, cache_dir: str) -> tuple[Any, Any, Any, str]:
    import os

    cache = resolve_repo_path(cache_dir)
    os.environ.setdefault("HF_HOME", str(cache))
    os.environ.setdefault("HF_XET_CACHE", str(cache / "xet"))
    try:
        transformers = importlib.import_module("transformers")
    except ImportError as exc:
        raise RuntimeError("depth needs the extra: uv sync --extra video") from exc
    import torch

    kw = {"revision": revision, "cache_dir": str(cache)}
    proc = transformers.AutoImageProcessor.from_pretrained(name, **kw)
    model = transformers.AutoModelForDepthEstimation.from_pretrained(name, **kw).eval()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    return torch, model.to(dev), proc, dev


class DepthWave:
    """Row profile of "the scene gets nearer going down" (one frame at a time)."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        c = cfg["profundidad"]
        self.width = int(c["input_width"])
        self._torch, self.model, self.proc, self.dev = _load(
            str(c["name"]), str(c["revision"]), str(c["cache_dir"])
        )

    def rows(self, bgr: Frame, size: tuple[int, int]) -> FloatArray:
        """Per row of a ``size`` = (w, h) image: mean positive d(inverse depth)/dy."""
        h0, w0 = bgr.shape[:2]
        small = cv2.resize(bgr, (self.width, round(h0 * self.width / w0)))
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        inp = {k: v.to(self.dev) for k, v in self.proc(images=rgb, return_tensors="pt").items()}
        with self._torch.no_grad():
            d = self.model(**inp).predicted_depth[0].cpu().numpy()
        d = cv2.GaussianBlur(cv2.resize(np.asarray(d, np.float32), size), (5, 5), 0)
        gy = np.diff(d, axis=0, prepend=d[:1])
        return np.asarray(np.clip(gy, 0, None).mean(axis=1), np.float64)


def depth_rows(
    frames: Iterable[Frame], size: tuple[int, int], cfg: dict[str, Any]
) -> list[FloatArray | None]:
    """``DepthWave.rows`` on one frame in ``profundidad.every`` (None on the others)."""
    model = DepthWave(cfg)
    every = int(cfg["profundidad"]["every"])
    return [model.rows(f, size) if k % every == 0 else None for k, f in enumerate(frames)]
