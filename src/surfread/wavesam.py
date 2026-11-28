"""SAM 2 refines the foam of the surfed wave (optional, about 13 x slower than stage 5).

Two objects, the face of the surfed wave (1) and its foam / breaking lip (2), prompted
on a key frame with the stage 5 masks (``surfread.wavelines``) and followed by the SAM 2
video predictor (``surfread.sam.Sam2Video``). The caller keeps the stage 5 wave and takes
only SAM's foam (espuma 0.57 -> 0.64; Video_3 0.50 -> 0.55, Video_4 0.67 -> 0.75).

The session restarts from new prompts when the wave mask's IoU with the previous frame
drops below ``sam.reinit_iou`` (the propagation lost it), when the mask nearly vanishes,
every ``sam.max_frames``, or when SAM's foam overlaps this frame's colour foam less than
``sam.foam_reinit_iou`` (the foam object drifted to the board or a streak on the face:
without this check Video_3 fell to 0.27). Empty masks are not prompted. Measured and
removed: point prompts from the surfer's box (IoU ola 0.36), SAM's own face (lowers the
wave), clipping SAM's foam to the band, adding it to the colour foam.
Thresholds in ``config/wavecam.yaml`` (``sam``).
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from surfread.sam import Prompt

BoolArray = npt.NDArray[np.bool_]
Frame = npt.NDArray[np.uint8]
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
            # the foam object drifted (to the board, a streak on the face …): its overlap
            # with this frame's colour foam is too small
            drift = (
                stage3 is not None
                and bool(stage3[1].any())
                and _iou(out.get(ESPUMA, np.zeros((h, w), bool)), stage3[1])
                < float(c["foam_reinit_iou"])
            )
            need = lost or empty or drift
        if need:
            masks = {} if stage3 is None else {CARA: stage3[0], ESPUMA: stage3[1]}
            masks = {i: m for i, m in masks.items() if m.any()}  # SAM needs a non-empty prompt
            if not masks:
                return None if not out else self._result(out, sky, h, w)
            self.seg.reset()
            self.restarts += int(self.started)
            out = self.seg.step(rgb, masks=masks)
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
