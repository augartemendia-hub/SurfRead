"""Stage 5, clips without a surfer: where the wave is, from an open text-prompted model.

CLIPSeg (``CIDAS/clipseg-rd64-refined``, Hugging Face ``transformers``, run locally; no
API or LLM call) gives a per-pixel probability for the prompt "a wave". Averaged across the
width it is a row profile: the wave is the longest run of rows above ``threshold``.

Only used when the surfer is never detected in a clip (e.g. backlight): with a surfer the
classical wave-first lines are better, because CLIPSeg also marks the waves behind and in
front (owner's videos: row-band IoU 0.10 / 0.51 against 0.76 / 0.82). Without a surfer:
0.10 -> 0.85 on the backlight clip. The model is loaded once per process from
``config/wavecam.yaml`` (``clipseg``: pinned revision, files kept inside ``models/hf``).
Needs the optional extra ``video``: ``uv sync --extra video``.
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
FloatArray = npt.NDArray[np.float64]


@functools.lru_cache(maxsize=1)
def _load(name: str, revision: str, cache_dir: str) -> tuple[Any, Any, Any]:
    import os

    cache = resolve_repo_path(cache_dir)
    os.environ.setdefault("HF_HOME", str(cache))
    os.environ.setdefault("HF_XET_CACHE", str(cache / "xet"))
    try:
        transformers = importlib.import_module("transformers")
    except ImportError as exc:
        raise RuntimeError("CLIPSeg needs the extra: uv sync --extra video") from exc
    import torch

    kw = {"revision": revision, "cache_dir": str(cache)}
    proc = transformers.CLIPSegProcessor.from_pretrained(name, **kw)
    model = transformers.CLIPSegForImageSegmentation.from_pretrained(name, **kw).eval()
    return torch, model, proc


class ClipSegWave:
    """Row profile of the probability of "a wave" (one frame at a time)."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        c = cfg["clipseg"]
        self.prompt = str(c["prompt"])
        self._torch, self.model, self.proc = _load(
            str(c["name"]), str(c["revision"]), str(c["cache_dir"])
        )

    def rows(self, bgr: Frame, h: int) -> FloatArray:
        """Mean probability per row, resampled to ``h`` rows."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        inp = self.proc(text=[self.prompt], images=[rgb], return_tensors="pt", padding=True)
        with self._torch.no_grad():
            logits = self.model(**inp).logits
        prob = np.asarray(self._torch.sigmoid(logits).numpy(), np.float64).reshape(
            -1, logits.shape[-1]
        )
        prof = prob.mean(axis=1)
        return np.asarray(np.interp(np.linspace(0, prof.size - 1, h), np.arange(prof.size), prof))
