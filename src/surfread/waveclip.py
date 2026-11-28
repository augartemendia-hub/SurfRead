"""Stage 5, clips without a surfer: where the wave is, from an open text-prompted model.

CLIPSeg (``CIDAS/clipseg-rd64-refined``, Hugging Face ``transformers``, run locally; no
API or LLM call) gives a per-pixel probability for the prompt "a wave". Averaged across the
width it is a row profile: the wave is the longest run of rows above ``threshold``. A second
prompt ("white foam of a breaking wave") adds foam the colour thresholds miss (golden foam
against the light): foam IoU 0.00 -> 0.44 on the backlight clip. With a surfer it lowers
the foam (Video_1 0.65 -> 0.50, Video_4 0.68 -> 0.63), so it is not used there.

Only used when the colour cues cannot be trusted: no surfer in the clip, or a surfer whose
surroundings are not blue / green sea (water fraction below ``clipseg.max_surfer_water``,
e.g. against the light). Otherwise the classical wave-first lines are better, because
CLIPSeg also marks the waves behind and in front (owner's videos: row-band IoU 0.10 / 0.51
against 0.76 / 0.82). Backlight clip: wave 0.55 (classical, surfer found) -> 0.80.
The model is loaded once per process from
``config/wavecam.yaml`` (``clipseg``: pinned revision, files kept inside ``models/hf``).
Needs the optional extra ``video``: ``uv sync --extra video``.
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
        self.foam_prompt = str(c["foam_prompt"])
        self._torch, self.model, self.proc = _load(
            str(c["name"]), str(c["revision"]), str(c["cache_dir"])
        )

    def maps(self, bgr: Frame, h: int, w: int) -> tuple[FloatArray, FloatArray]:
        """Probability of "a wave" and of its foam per pixel, at ``(h, w)``."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        prompts = [self.prompt, self.foam_prompt]
        inp = self.proc(text=prompts, images=[rgb] * 2, return_tensors="pt", padding=True)
        with self._torch.no_grad():
            prob = self._torch.sigmoid(self.model(**inp).logits).numpy()
        wave, foam = (
            np.asarray(cv2.resize(np.asarray(p, np.float32), (w, h)), np.float64) for p in prob
        )
        return wave, foam


def rows_of(prob: FloatArray) -> FloatArray:
    """Mean probability per row."""
    return np.asarray(prob.mean(axis=1), np.float64)


def needs_clipseg(surfer_water: float | None, cfg: dict[str, Any]) -> bool:
    """No surfer (``None``), or the sea around it is not blue / green: the colour cues
    fail. An unknown water fraction (NaN) keeps the classical lines."""
    if surfer_water is None:
        return True
    return bool(surfer_water < float(cfg["clipseg"]["max_surfer_water"]))


def clip_lines(
    frames: Iterable[Frame], size: tuple[int, int], fps: float, cfg: dict[str, Any]
) -> tuple[list[tuple[float, float]], dict[int, npt.NDArray[np.bool_]]]:
    """Crest / base rows (``size`` = work (w, h)) of the band CLIPSeg calls "a wave", and
    its foam masks on the frames it ran on (one in ``clipseg.every``). The band is
    median-filtered over ``lineas.band_window_s`` and the foam probability averaged with
    ``clipseg.foam_window`` runs each side before thresholding, so neither flickers
    (backlight clip: jumps 19 % -> 3 %, same IoU)."""
    from surfread.wavelines import bands_to_lines, prob_band

    c = cfg["clipseg"]
    model = ClipSegWave(cfg)
    every, thr, foam_thr = int(c["every"]), float(c["threshold"]), float(c["foam_threshold"])
    w, h = size
    bands: list[tuple[float, float] | None] = []
    probs: dict[int, FloatArray] = {}
    for k, frame in enumerate(frames):
        if k % every:
            bands.append(None)
            continue
        wave, fm = model.maps(frame, h, w)
        bands.append(prob_band(rows_of(wave), thr))
        probs[k] = fm
    keys = sorted(probs)
    win = int(c["foam_window"])
    foam: dict[int, npt.NDArray[np.bool_]] = {}
    for i, k in enumerate(keys):
        near = keys[max(0, i - win) : i + win + 1]
        foam[k] = np.asarray(np.mean([probs[j] for j in near], axis=0) > foam_thr)
    return bands_to_lines(bands, fps, h, cfg), foam


def nearest(masks: dict[int, npt.NDArray[np.bool_]], k: int) -> npt.NDArray[np.bool_] | None:
    """The mask of the frame nearest to ``k`` (None if there are none)."""
    if not masks:
        return None
    return masks[min(masks, key=lambda j: abs(j - k))]
