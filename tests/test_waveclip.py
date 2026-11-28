"""When the wave comes from CLIPSeg instead of the colour cues (no model needed)."""

from __future__ import annotations

import numpy as np

from surfread.config import load_config
from surfread.waveclip import nearest, needs_clipseg


def test_needs_clipseg() -> None:
    cfg = load_config("wavecam")
    assert needs_clipseg(None, cfg)  # no surfer
    assert needs_clipseg(0.18, cfg)  # backlight: the sea around the surfer is not blue
    assert not needs_clipseg(0.9, cfg)
    assert not needs_clipseg(float("nan"), cfg)  # unknown: keep the classical lines


def test_nearest_mask() -> None:
    a, b = np.zeros((2, 2), bool), np.ones((2, 2), bool)
    assert nearest({}, 3) is None
    m = nearest({0: a, 10: b}, 7)
    assert m is not None and m.all()
