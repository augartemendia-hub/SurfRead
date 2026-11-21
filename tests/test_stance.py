"""--stance: the owner's stance and the pose model's left/right mirror (back views)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from surfread.config import load_config
from surfread.pose import (
    KEYPOINTS,
    KP,
    PoseResult,
    Stance,
    apply_known_stance,
    compute_signals,
    lead_share,
    lr_permutation,
)
from surfread.synthetic import stick_figure

N = 40


@pytest.fixture()
def cfg() -> dict[str, Any]:
    return load_config("pose")


def _pose(left_ankle_dx: float) -> PoseResult:
    """Surfer whose keypoint called *left* ankle sits ``left_ankle_dx`` px from the right
    one along x (negative = image-left of it)."""
    kps = np.stack([stick_figure(200, 200, 100, 1.0) for _ in range(N)])
    mid = (kps[:, KP["l_ankle"], 0] + kps[:, KP["r_ankle"], 0]) / 2
    kps[:, KP["l_ankle"], 0] = mid + left_ankle_dx / 2
    kps[:, KP["r_ankle"], 0] = mid - left_ankle_dx / 2
    conf = np.full((N, len(KEYPOINTS)), 0.9)
    conf[:, KP["l_ankle"]] = 0.6  # tell the pair apart after a swap
    return PoseResult("t", np.arange(N), kps.copy(), conf, kps, np.ones(N, bool),
                      compute_signals(kps), Stance("goofy", 0.6, N))  # fmt: skip


def test_permutation_swaps_pairs_and_is_an_involution() -> None:
    perm = lr_permutation()
    assert perm[KP["l_ankle"]] == KP["r_ankle"] and perm[KP["nose"]] == KP["nose"]
    assert [perm[i] for i in perm] == list(range(len(KEYPOINTS)))


def test_lead_share_follows_the_ride_direction(cfg: dict[str, Any]) -> None:
    p = _pose(-60.0)  # "left" ankle on the image left
    assert lead_share(p.keypoints, p.valid, "right", cfg)[0] == 1.0  # travels image-left
    assert lead_share(p.keypoints, p.valid, "left", cfg)[0] == 0.0
    share, votes = lead_share(p.keypoints, p.valid, "unknown", cfg)
    assert np.isnan(share) and votes == 0
    assert lead_share(_pose(-2.0).keypoints, p.valid, "right", cfg)[1] == 0  # feet together


def test_back_view_is_unmirrored(cfg: dict[str, Any]) -> None:
    """Regular surfer on a right-hander (travels image-left), seen from the back: the
    model calls the image-left ankle *right*, so its 'left' ankle trails → swap."""
    p = _pose(+60.0)
    fixed, mirrored = apply_known_stance(p, "regular", "right", cfg)
    assert mirrored and fixed.stance.label == "regular"
    assert fixed.keypoints[0, KP["l_ankle"], 0] < fixed.keypoints[0, KP["r_ankle"], 0]
    assert fixed.conf[0, KP["r_ankle"]] == 0.6  # confidences travel with their keypoint
    assert lead_share(fixed.keypoints, fixed.valid, "right", cfg)[0] == 1.0


def test_consistent_or_unknown_poses_are_kept(cfg: dict[str, Any]) -> None:
    p = _pose(-60.0)
    same, mirrored = apply_known_stance(p, "regular", "right", cfg)
    assert not mirrored and same.stance.label == "regular"
    assert np.array_equal(same.keypoints, p.keypoints, equal_nan=True)
    _, mirrored = apply_known_stance(_pose(+60.0), "goofy", "right", cfg)
    assert not mirrored  # goofy on a right-hander: the right foot leads image-left
    _, mirrored = apply_known_stance(p, "regular", "unknown", cfg)
    assert not mirrored


def test_checked_flag(cfg: dict[str, Any]) -> None:
    assert apply_known_stance(_pose(+60.0), "regular", "right", cfg)[0].lr_checked
    assert apply_known_stance(_pose(-60.0), "regular", "right", cfg)[0].lr_checked
    assert not apply_known_stance(_pose(-60.0), "regular", "unknown", cfg)[0].lr_checked
