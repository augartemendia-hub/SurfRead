"""Stage 6 segmenter pieces that need no downloaded model."""

from __future__ import annotations

import numpy as np

from surfread.waveseg import GRID_H, GRID_W, box_map, make_head


def test_box_map_peaks_at_the_surfer() -> None:
    m = box_map((300.0, 100.0, 340.0, 180.0), (640, 360))
    assert m.shape == (GRID_H, GRID_W)
    y, x = np.unravel_index(int(m.argmax()), m.shape)
    assert abs(x - 320 / 640 * GRID_W) <= 1 and abs(y - 140 / 360 * GRID_H) <= 1
    assert not box_map(None, (640, 360)).any()


def test_head_outputs_three_classes_on_the_grid() -> None:
    import torch

    head = make_head(torch)
    out = head(torch.zeros(1, 385, GRID_H, GRID_W))
    assert tuple(out.shape) == (1, 3, GRID_H, GRID_W)


def test_top_tilt_of_a_diagonal_wave() -> None:
    from surfread.waveseg import top_tilt

    m = np.zeros((100, 200), bool)
    for x in range(200):
        m[80 - x // 4 :, x] = True  # top rises to the right, 1 row every 4 columns
    assert abs(top_tilt(m) - np.degrees(np.arctan(0.25))) < 1.0
    assert np.isnan(top_tilt(np.zeros((10, 10), bool)))
