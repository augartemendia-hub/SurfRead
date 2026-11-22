"""Stage 2: horizon (sky/sea boundary) and its tracking."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import pytest

from surfread.config import load_config
from surfread.wavecam import HorizonTracker, find_horizon


@pytest.fixture()
def cfg() -> dict[str, Any]:
    return load_config("wavecam")


def _scene(sky_rows: int, h: int = 360, w: int = 640, seed: int = 0) -> tuple[Any, Any]:
    """Bright smooth sky above ``sky_rows``, darker textured sea below (BGR → gray, hsv)."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    img[:sky_rows] = (200, 190, 170)  # pale blue-grey sky
    sea = rng.normal(0, 18, (h - sky_rows, w, 1)) + np.array([120, 100, 60])
    img[sky_rows:] = np.clip(sea, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.cvtColor(img, cv2.COLOR_BGR2HSV)


def test_horizon_found_at_the_sky_sea_boundary(cfg: dict[str, Any]) -> None:
    gray, hsv = _scene(70)
    hz = find_horizon(gray, hsv, cfg)
    assert hz is not None and abs(hz.y(320) - 70) <= 4 and abs(hz.slope) < 0.02
    sky = hz.sky(360, 640)
    assert sky[10, 300] and not sky[200, 300]


def test_no_horizon_without_sky(cfg: dict[str, Any]) -> None:
    gray, hsv = _scene(0)
    assert find_horizon(gray, hsv, cfg) is None
    dark = np.full((360, 640), 45, np.uint8)  # smooth but dark: sea, not sky
    dark_hsv = cv2.cvtColor(cv2.merge([dark, dark, dark]), cv2.COLOR_BGR2HSV)
    dark_hsv[..., 1] = 150
    assert find_horizon(dark, dark_hsv, cfg) is None


def test_tracker_holds_a_missed_frame(cfg: dict[str, Any]) -> None:
    t = HorizonTracker(cfg, 30.0)
    sky = _scene(70)
    none = _scene(0)
    assert t.step(*sky) is not None
    held = t.step(*none)  # one frame without a horizon: held
    assert held is not None and abs(held.y(320) - 70) <= 4
    for _ in range(40):  # longer than hold_s: dropped
        last = t.step(*none)
    assert last is None


def test_surfed_wave_is_a_band_around_the_surfer(cfg: dict[str, Any]) -> None:
    from surfread.wavecam import surfed_wave

    wave_cfg = load_config("wave")
    img = np.zeros((200, 300, 3), np.uint8)
    img[:] = (120, 90, 40)  # dark blue sea
    img[60:90] = (235, 235, 235)  # the surfer's foam band, just above him
    box = (140.0, 90.0, 160.0, 130.0)  # 40 px tall, feet at 130
    res = surfed_wave(img, box, None, wave_cfg, cfg)
    assert res is not None
    cara, espuma = res
    assert cara[120, 20] and cara[165, 20]  # face rows across the frame (feet ± 1 box)
    assert not cara[180, 20] and not cara[50, 20]  # beyond the band
    assert espuma[75, 150] and not cara[75, 150]  # its foam, 1-1.5 boxes up
    sky = np.zeros((200, 300), bool)
    sky[:100] = True
    cara_s, espuma_s = surfed_wave(img, box, sky, wave_cfg, cfg) or (None, None)
    assert cara_s is not None and espuma_s is not None
    assert not espuma_s[75, 150] and not cara_s[95, 20]  # never in the sky
    assert surfed_wave(img, None, None, wave_cfg, cfg) is None
