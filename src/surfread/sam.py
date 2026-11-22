"""SAM 2.1 video predictor (Hugging Face ``transformers``) in streaming mode.

Shared by the board (R2, one object) and the wave (R5, face + foam). The model is loaded
once per process (cached) from ``config/sam.yaml`` (pinned revision, files kept inside
``models/hf``). Needs the optional extra ``video``: ``uv sync --extra video``.
"""

from __future__ import annotations

import functools
import importlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from surfread.config import load_config, resolve_repo_path

BoolArray = npt.NDArray[np.bool_]
Point = tuple[float, float]


@dataclass(frozen=True)
class Prompt:
    """Points in image pixels: ``pos`` on the object, ``neg`` off it."""

    pos: list[Point]
    neg: list[Point] = field(default_factory=list)


@functools.lru_cache(maxsize=2)
def _load(name: str, revision: str, cache_dir: str, device: str, half: bool) -> tuple[Any, ...]:
    import os

    cache = resolve_repo_path(cache_dir)
    # Keep every Hugging Face file (hub and xet caches) inside models/.
    os.environ.setdefault("HF_HOME", str(cache))
    os.environ.setdefault("HF_XET_CACHE", str(cache / "xet"))
    try:
        transformers = importlib.import_module("transformers")
    except ImportError as exc:
        raise RuntimeError("SAM 2 needs the extra: uv sync --extra video") from exc
    import torch

    dev = device
    if dev == "auto":
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if dev == "mps" and half else torch.float32
    kw = {"revision": revision, "cache_dir": str(cache)}
    model = transformers.Sam2VideoModel.from_pretrained(name, **kw).to(dev, dtype).eval()
    proc = transformers.Sam2VideoProcessor.from_pretrained(name, **kw)
    return torch, model, proc, dev, dtype


class Sam2Video:
    """One streaming session: feed frames one by one, prompt objects when needed."""

    name = "sam2"

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        m = (cfg or load_config("sam"))["model"]
        self._torch, self.model, self.proc, self.device, self.dtype = _load(
            str(m["name"]), str(m.get("revision", "main")), str(m["cache_dir"]),
            str(m.get("device", "auto")), bool(m.get("half_on_mps", True)),
        )  # fmt: skip
        self.reset()

    def reset(self) -> None:
        """Forget every frame and object seen so far."""
        self.session = self.proc.init_video_session(inference_device=self.device, dtype=self.dtype)
        self.idx = 0
        self.objects: list[int] = []

    def step(
        self,
        rgb: npt.NDArray[np.uint8],
        prompts: dict[int, Prompt] | None = None,
        masks: dict[int, BoolArray] | None = None,
    ) -> dict[int, BoolArray]:
        """Segment the next frame; ``prompts`` / ``masks`` (by object id) add or correct
        objects on this frame. Returns one mask (image size) per tracked object."""
        torch = self._torch
        inp = self.proc(images=rgb, device=self.device, return_tensors="pt")
        size = inp.original_sizes[0]
        if prompts:
            ids = sorted(prompts)
            k = max(len(prompts[i].pos) + len(prompts[i].neg) for i in ids)
            pts, labels = [], []
            for i in ids:
                p = prompts[i]
                pad = k - len(p.pos) - len(p.neg)
                pts.append([list(q) for q in (*p.pos, *p.neg)] + [[0.0, 0.0]] * pad)
                labels.append([1] * len(p.pos) + [0] * len(p.neg) + [-1] * pad)
            self.proc.add_inputs_to_inference_session(
                inference_session=self.session, frame_idx=self.idx, obj_ids=ids,
                input_points=[pts], input_labels=[labels], original_size=size,
            )  # fmt: skip
            self.objects = sorted({*self.objects, *ids})
        if masks:
            # Several objects go in one call (one by one, the model rejects the second).
            ids = sorted(masks)
            self.proc.add_inputs_to_inference_session(
                inference_session=self.session, frame_idx=self.idx,
                obj_ids=ids if len(ids) > 1 else ids[0],
                input_masks=[masks[i].astype(np.float32) for i in ids] if len(ids) > 1
                else masks[ids[0]].astype(np.float32),
                original_size=size,
            )  # fmt: skip
            self.objects = sorted({*self.objects, *masks})
        if not self.objects:
            return {}  # nothing to track yet: the frame is not fed to the session
        with torch.inference_mode():
            out = self.model(
                inference_session=self.session, frame=inp.pixel_values[0].to(self.dtype)
            )
        self.idx += 1
        m = self.proc.post_process_masks(
            [out.pred_masks.float()], original_sizes=inp.original_sizes, binarize=True
        )[0]
        arr = np.asarray(m.cpu().numpy(), dtype=bool)
        ids_out = list(getattr(out, "object_ids", None) or self.objects)
        return {int(i): arr[j, 0] for j, i in enumerate(ids_out)}
