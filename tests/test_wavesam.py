"""Stage 4: SAM 2 guided by the surfer, with a fake video segmenter (no model)."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surfread.config import load_config
from surfread.sam import Prompt
from surfread.wavesam import CARA, ESPUMA, SurferGuidedSam

H, W = 120, 160
BOX = (70.0, 50.0, 90.0, 70.0)


class FakeSeg:
    """Returns fixed masks; counts resets and what each step was given."""

    def __init__(self, masks: list[dict[int, npt.NDArray[np.bool_]]]) -> None:
        self.masks = masks
        self.k = 0
        self.resets = 0
        self.calls: list[str] = []

    def reset(self) -> None:
        self.resets += 1

    def step(
        self,
        rgb: npt.NDArray[np.uint8],
        prompts: dict[int, Prompt] | None = None,
        masks: dict[int, npt.NDArray[np.bool_]] | None = None,
    ) -> dict[int, npt.NDArray[np.bool_]]:
        self.calls.append("prompts" if prompts else "masks" if masks else "propagate")
        out = self.masks[min(self.k, len(self.masks) - 1)]
        self.k += 1
        return out


def _rows(a: int, b: int) -> npt.NDArray[np.bool_]:
    m = np.zeros((H, W), bool)
    m[a:b] = True
    return m


def _cfg() -> dict[str, Any]:
    return load_config("wavecam")


def test_propagates_then_restarts_when_lost() -> None:
    cara, espuma = _rows(60, 90), _rows(40, 60)
    seg = FakeSeg([{CARA: cara, ESPUMA: espuma}, {CARA: cara, ESPUMA: espuma}, {CARA: _rows(0, 2)}])
    sam = SurferGuidedSam(seg, _cfg())
    rgb = np.zeros((H, W, 3), np.uint8)
    s3 = (cara, espuma)
    a = sam.step(rgb, None, s3)
    assert a is not None and a[0].sum() == cara.sum()
    sam.step(rgb, None, s3)
    sam.step(rgb, None, s3)  # mask nearly gone: restart from stage 3
    assert seg.calls == ["masks", "propagate", "propagate", "masks"]
    assert sam.restarts == 1


def test_needs_stage3_and_removes_sky() -> None:
    cara = _rows(0, 90)
    seg = FakeSeg([{CARA: cara, ESPUMA: _rows(40, 60)}])
    sam = SurferGuidedSam(seg, _cfg())
    rgb = np.zeros((H, W, 3), np.uint8)
    assert sam.step(rgb, None, None) is None  # no stage 3 masks: nothing to prompt
    assert sam.step(rgb, None, (_rows(0, 0), _rows(0, 0))) is None  # empty masks neither
    out = sam.step(rgb, _rows(0, 20), (cara, _rows(40, 60)))
    assert out is not None and seg.calls == ["masks"]
    assert not out[0][:20].any() and not (out[0] & out[1]).any()


def test_restarts_when_the_foam_drifts() -> None:
    cara, espuma = _rows(60, 90), _rows(40, 60)
    board = np.zeros((H, W), bool)
    board[70:75, 10:20] = True  # SAM's foam object jumped to something else
    seg = FakeSeg([{CARA: cara, ESPUMA: espuma}, {CARA: cara, ESPUMA: board}])
    sam = SurferGuidedSam(seg, _cfg())
    rgb = np.zeros((H, W, 3), np.uint8)
    sam.step(rgb, None, (cara, espuma))
    sam.step(rgb, None, (cara, espuma))
    assert seg.calls == ["masks", "propagate", "masks"]
