"""Stage 4 of the wave detection: SAM 2 guided by the surfer, propagated through the clip.

Two objects, the face of the surfed wave (1) and its foam / breaking lip (2), prompted
on a key frame with the stage 3 masks (``wavecam.surfed_wave``) and followed by the SAM 2
video predictor (``surfread.sam.Sam2Video``). Point prompts from the surfer's box alone
were measured and removed (IoU ola 0.36 against 0.60 for stage 3).

The session restarts from new prompts when the wave mask's IoU with the previous frame
drops below ``sam.reinit_iou`` (the propagation lost it) or every ``sam.max_frames``.
Without a surfer box (or stage 3 masks) nothing is prompted (the caller falls back to stage 2/3).
Thresholds in ``config/wavecam.yaml`` (``sam``).
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from surfread.sam import Prompt

BoolArray = npt.NDArray[np.bool_]
Frame = npt.NDArray[np.uint8]
Box = tuple[float, float, float, float]
CARA, ESPUMA = 1, 2


class VideoSegmenter(Protocol):
    def reset(self) -> None: ...

    def step(
        self,
        rgb: Frame,
        prompts: dict[int, Prompt] | None = None,
        masks: dict[int, BoolArray] | None = None,
    ) -> dict[int, BoolArray]: ...


def _iou(a: BoolArray, b: BoolArray) -> float:
    u = int((a | b).sum())
    return float((a & b).sum()) / u if u else 1.0


class SurferGuidedSam:
    """One clip: prompt on a key frame, propagate, restart when the wave is lost."""

    def __init__(self, seg: VideoSegmenter, cfg: dict[str, Any]) -> None:
        self.seg = seg
        self.cfg = cfg
        self.prev: BoolArray | None = None
        self.since = 0
        self.started = False
        self.restarts = 0

    def step(
        self,
        rgb: Frame,
        box: Box | None,
        sky: BoolArray | None,
        stage3: tuple[BoolArray, BoolArray] | None,
    ) -> tuple[BoolArray, BoolArray] | None:
        """(cara, espuma) at the frame size, or None (no key frame yet)."""
        c = self.cfg["sam"]
        h, w = rgb.shape[:2]
        need = not self.started or self.since >= int(c["max_frames"])
        out: dict[int, BoolArray] = {}
        if self.started and not need:
            out = self.seg.step(rgb)
            ola = out.get(CARA, np.zeros((h, w), bool)) | out.get(ESPUMA, np.zeros((h, w), bool))
            lost = self.prev is not None and _iou(ola, self.prev) < float(c["reinit_iou"])
            empty = ola.mean() < float(c["min_area_frac"])
            need = lost or empty
        if need:
            if box is None or stage3 is None:
                return None if not out else self._result(out, sky, h, w)
            self.seg.reset()
            self.restarts += int(self.started)
            out = self.seg.step(rgb, masks={CARA: stage3[0], ESPUMA: stage3[1]})
            self.started, self.since = True, 0
        self.since += 1
        return self._result(out, sky, h, w)

    def _result(
        self, out: dict[int, BoolArray], sky: BoolArray | None, h: int, w: int
    ) -> tuple[BoolArray, BoolArray]:
        espuma = out.get(ESPUMA, np.zeros((h, w), bool))
        cara = out.get(CARA, np.zeros((h, w), bool)) & ~espuma
        if sky is not None:
            cara, espuma = cara & ~sky, espuma & ~sky
        self.prev = cara | espuma
        return np.asarray(cara), np.asarray(espuma)
