"""R3: robust pose crop (enlarged, fixed resolution, rotation retries) and gap flags."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from surfread.config import load_config
from surfread.pose import (
    KEYPOINTS,
    RobustPoseBackend,
    clean_keypoints,
    interpolated_mask,
)


class BrightSpot:
    """Fake pose model: every keypoint at the brightest pixel of its input; confident only
    when that pixel is in the top half (an 'upright' person)."""

    name = "fake"

    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def estimate(self, frame: Any, box: tuple[float, float, float, float]) -> Any:
        g = frame.sum(axis=2)
        y, x = np.unravel_index(int(np.argmax(g)), g.shape)
        self.calls.append(frame.shape[:2])
        conf = 0.9 if y < frame.shape[0] / 2 else 0.1
        return np.tile([float(x), float(y)], (len(KEYPOINTS), 1)), np.full(len(KEYPOINTS), conf)


@pytest.fixture()
def rcfg() -> dict[str, Any]:
    c = dict(load_config("pose")["robust"])
    c.update(enabled=True, crop_px=96)
    return c


def _frame(x: int, y: int) -> np.ndarray:
    f = np.zeros((240, 320, 3), np.uint8)
    f[y - 1 : y + 2, x - 1 : x + 2] = 255
    return f


def test_crop_maps_back_to_frame(rcfg: dict[str, Any]) -> None:
    inner = BrightSpot()
    kp, sc = RobustPoseBackend(inner, rcfg).estimate(_frame(150, 100), (130, 90, 170, 150))
    assert inner.calls == [(96, 96)]  # upright and confident: no rotation tried
    assert np.allclose(kp[0], [150, 100], atol=2.5) and sc[0] == 0.9


@pytest.mark.parametrize(("rot", "x"), [(180, 140), (90, 140), (270, 160)])
def test_rotation_retry_for_inverted_body(rcfg: dict[str, Any], rot: int, x: int) -> None:
    rcfg["rotations"] = [rot]
    inner = BrightSpot()
    # Bright spot low in the box (an 'inverted' surfer); left or right of centre so that
    # this rotation brings it to the top half.
    kp, sc = RobustPoseBackend(inner, rcfg).estimate(_frame(x, 140), (130, 90, 170, 150))
    assert len(inner.calls) == 2 and sc[0] == 0.9
    assert np.allclose(kp[0], [x, 140], atol=2.5)  # mapped back through the rotation


def test_interpolated_mask_flags_filled_gaps() -> None:
    cfg = load_config("pose")
    n = 10
    kps = np.tile(np.arange(n, dtype=float)[:, None, None], (1, len(KEYPOINTS), 2))
    conf = np.full((n, len(KEYPOINTS)), 0.9)
    conf[4:6, 0] = 0.1  # short gap on keypoint 0
    conf[0, 1] = 0.1  # leading gap on keypoint 1: not interpolated
    cleaned = clean_keypoints(kps, conf, cfg)
    mask = interpolated_mask(conf, cleaned, cfg)
    assert mask[4:6, 0].all() and mask.sum() == 2
