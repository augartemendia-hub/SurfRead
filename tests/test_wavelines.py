"""Stage 5: crest / base lines followed through the clip."""

from __future__ import annotations

from typing import Any

import numpy as np

from surfread.config import load_config
from surfread.wavelines import (
    lines_wave,
    row_profile,
    smooth_scale,
    track_crest,
    wave_lines,
)

H, W = 200, 300


def _cfg() -> dict[str, Any]:
    return load_config("wavecam")


def _frame(crest: int) -> np.ndarray[Any, np.dtype[np.uint8]]:
    """Dark sea above a bright wave face starting at ``crest``."""
    g = np.full((H, W), 40, np.uint8)
    g[crest:] = 160
    return g


def test_row_profile_peaks_at_the_edge() -> None:
    p = row_profile(_frame(80), (140.0, 100.0, 160.0, 140.0), _cfg())
    assert abs(int(np.argmax(p)) - 80) <= 3


def test_smooth_scale_ignores_a_crouch() -> None:
    h = np.full(31, 40.0)
    h[15] = 20.0
    assert smooth_scale(h, 30.0, _cfg())[15] == 40.0


def test_crest_follows_the_edge_without_jumping() -> None:
    cfg = _cfg()
    box = (140.0, 100.0, 160.0, 140.0)
    crests = [80] * 10 + [60] + [80] * 10  # one frame with a spurious edge
    profiles = [row_profile(_frame(c), box, cfg) for c in crests]
    feet = np.full(len(crests), 140.0)
    bh = np.full(len(crests), 40.0)
    u = track_crest(profiles, feet, bh, H, cfg)
    rows = feet - u * bh
    assert abs(rows[0] - 80) <= 4
    assert abs(rows[10] - rows[9]) <= 4  # the single odd frame does not pull the line


def test_wave_lines_gap_and_order() -> None:
    cfg = _cfg()
    box = (140.0, 100.0, 160.0, 140.0)
    prof = row_profile(_frame(80), box, cfg)
    out = wave_lines([prof, None, prof], [box, None, box], 30.0, H, cfg)
    assert out[1] is None
    first = out[0]
    assert first is not None and first[0] < 140.0 < first[1]


def test_lines_wave_masks_between_lines() -> None:
    cfg = _cfg()
    wave_cfg = load_config("wave")
    small = np.zeros((H, W, 3), np.uint8)
    small[:, :] = (120, 80, 20)
    cara, espuma = lines_wave(
        small, (140.0, 100.0, 160.0, 140.0), (80.0, 170.0), None, wave_cfg, cfg
    )
    assert cara[100].all() and not cara[50].any() and not cara[190].any()
    assert not espuma.any()
