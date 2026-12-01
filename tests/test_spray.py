"""Spray detector geometry (no model needed)."""

from __future__ import annotations

import numpy as np

from surfread.spray import GRID, SIDE, crop_square, patch_labels


def test_crop_square_is_centred_on_the_box() -> None:
    frame = np.zeros((400, 600, 3), np.uint8)
    frame[180:220, 280:320] = 255  # a white square at the box centre
    crop, (x0, y0, side) = crop_square(frame, (290.0, 170.0, 310.0, 230.0), 3.0)
    assert crop.shape == (SIDE, SIDE, 3)
    assert side == 180.0 and (x0, y0) == (210.0, 110.0)
    assert crop[SIDE // 2, SIDE // 2].min() == 255
    assert crop[5, 5].max() == 0


def test_crop_square_pads_outside_the_frame() -> None:
    frame = np.zeros((100, 100, 3), np.uint8)
    crop, _ = crop_square(frame, (0.0, 0.0, 10.0, 20.0), 3.0)
    assert tuple(crop[0, 0]) == (128, 128, 128)


def test_patch_labels_cover_the_polygon() -> None:
    geo = (0.0, 0.0, 224.0)  # crop = frame top-left 224 x 224, 1:1
    poly = [[[0, 0], [28, 0], [28, 28], [0, 28]]]  # exactly 2 x 2 patches
    lab = patch_labels(poly, (300, 300), geo)
    assert lab.shape == (GRID * GRID,)
    assert np.isclose(lab.sum(), 4.0, atol=0.3)
    assert lab[0] > 0.9 and lab[-1] == 0.0
