"""Stage 5: crest / base lines followed through the clip, wave first."""

from __future__ import annotations

from typing import Any

import numpy as np

from surfread.config import load_config
from surfread.wavelines import (
    bands_to_lines,
    lines_wave,
    prob_band,
    row_profile,
    smooth_scale,
    track_crest,
    wave_lines,
)

H, W = 200, 300
BOX = (140.0, 100.0, 160.0, 140.0)


def _cfg() -> dict[str, Any]:
    return load_config("wavecam")


def _frame(crest: int) -> np.ndarray[Any, np.dtype[np.uint8]]:
    """Dark sea above a bright wave face starting at ``crest``."""
    g = np.full((H, W), 40, np.uint8)
    g[crest:] = 160
    return g


def test_row_profile_peaks_at_the_edge() -> None:
    assert abs(int(np.argmax(row_profile(_frame(80)))) - 80) <= 3


def test_smooth_scale_ignores_a_crouch() -> None:
    h = np.full(31, 40.0)
    h[15] = 20.0
    assert smooth_scale(h, 30.0, _cfg())[15] == 40.0


def test_crest_follows_the_edge_without_jumping() -> None:
    crests = [80] * 10 + [40] + [80] * 10  # one frame with a spurious edge
    profiles = [row_profile(_frame(c)) for c in crests]
    rows = track_crest(profiles, [None] * len(crests), None, H, _cfg())
    assert abs(rows[0] - 80) <= 4
    assert abs(rows[10] - 80) <= 4  # the single odd frame does not pull the line


def test_wave_lines_with_and_without_surfer() -> None:
    cfg = _cfg()
    prof = row_profile(_frame(80))
    out = wave_lines([prof, prof, prof], [BOX, None, BOX], 30.0, H, cfg)
    assert len(out) == 3
    for line in out:  # the gap frame keeps the same wave
        assert line is not None and abs(line[0] - 80) <= 4 and line[1] > 140.0
    alone = wave_lines([prof], [None], 30.0, H, cfg)[0]  # no surfer in the whole clip
    assert alone is not None and abs(alone[0] - 80) <= 4 and alone[1] > alone[0]


def test_lines_wave_masks_between_lines() -> None:
    small = np.zeros((H, W, 3), np.uint8)
    small[:, :] = (120, 80, 20)
    cara, espuma = lines_wave(small, (80.0, 170.0), None, load_config("wave"), _cfg())
    assert cara[100].all() and not cara[50].any() and not cara[190].any()
    assert not espuma.any()
    extra = np.zeros((H, W), bool)
    extra[60:120, 10:40] = True  # foam from elsewhere (CLIPSeg) counts only inside the rows
    cara, espuma = lines_wave(small, (80.0, 170.0), None, load_config("wave"), _cfg(), extra)
    assert espuma[100, 20] and not espuma[70, 20] and not cara[100, 20]


def test_prob_band_takes_the_longest_run() -> None:
    p = np.zeros(100)
    p[10:15] = 0.9
    p[40:80] = 0.7
    assert prob_band(p, 0.5) == (40.0, 79.0)
    assert prob_band(np.zeros(10), 0.5) is None


def test_bands_to_lines_fills_gaps_and_ignores_one_outlier() -> None:
    bands: list[tuple[float, float] | None] = [(50.0, 150.0), None] * 10
    bands[10] = (5.0, 20.0)
    out = bands_to_lines(bands, 30.0, H, _cfg())
    assert len(out) == 20
    assert all(abs(c - 50) < 1 and abs(b - 150) < 1 for c, b in out)


def test_depth_pulls_the_crest_to_a_big_wave_lip() -> None:
    """Strong foam texture low in the frame, a soft lip high up: depth finds the lip."""
    g = np.full((H, W), 90, np.uint8)
    g[30:] = 110  # soft lip at row 30
    stripes = np.repeat(np.array([40, 220] * 7, np.uint8), 4)[: H - 150]
    g[150:] = stripes[:, None]  # foam texture: many strong edges
    prof = row_profile(g)
    depth = np.zeros(H)
    depth[30] = 1.0  # the scene gets nearer at the wave face
    cfg = _cfg()
    no_depth = track_crest([prof] * 5, [None] * 5, None, H, cfg)
    with_depth = track_crest(
        [prof] * 5, [None] * 5, None, H, cfg, [depth, None, depth, None, depth]
    )
    assert abs(no_depth[0] - 30) > 20  # edges alone pick the foam texture
    assert all(abs(r - 30) <= 3 for r in with_depth)  # frames without depth reuse the last one


def test_crest_is_not_the_foam_at_the_bottom_of_the_frame() -> None:
    """Foam right in front of the camera has stronger edges; the crest stays above."""
    g = np.full((H, W), 90, np.uint8)
    g[70:] = 130  # the wave's crest at row 70
    stripes = np.repeat(np.array([100, 160] * 5, np.uint8), 3)[: H - 172]
    g[172:] = stripes[:, None]  # foam texture in the bottom 14 %
    rows = track_crest([row_profile(g)] * 3, [None] * 3, None, H, _cfg())
    assert all(abs(r - 70) <= 3 for r in rows)


def test_blank_frames_and_shots_split_the_runs() -> None:
    from surfread.wavelines import is_blank, runs

    cfg = _cfg()
    assert is_blank(np.zeros((H, W), np.uint8), cfg)
    assert not is_blank(_frame(80), cfg)
    blank = [False] * 10
    blank[4] = True
    assert runs(10, [0, 7], blank) == [(0, 4), (5, 7), (7, 10)]


def test_wave_lines_none_on_blank_frames_and_new_shot_restarts() -> None:
    cfg = _cfg()
    profs = [row_profile(_frame(60))] * 5 + [row_profile(_frame(120))] * 5
    out = wave_lines(profs, [None] * 10, 30.0, H, cfg, cuts=[0, 5], blank=[False] * 9 + [True])
    assert out[9] is None
    first, second = out[0], out[5]
    assert first is not None and second is not None
    assert abs(first[0] - 60) <= 4 and abs(second[0] - 120) <= 4  # no smoothing across the cut


def test_tilted_frames_need_a_sustained_angle() -> None:
    from surfread.wavelines import tilted_frames

    cfg = _cfg()
    tilts = [2.0] * 20 + [40.0] * 30 + [float("nan")] * 5
    flags = tilted_frames(tilts, 30.0, cfg, cuts=[0, 20])
    assert not any(flags[:20]) and all(flags[20:])  # the second shot is decided as a whole
    assert not any(tilted_frames([2.0] * 50, 30.0, cfg))


def test_tidy_shape_drops_face_on_foam_and_loose_patches() -> None:
    from surfread.wavelines import tidy_shape

    small = np.zeros((H, W, 3), np.uint8)
    small[:, :] = (120, 80, 20)  # sea
    small[150:, :] = (235, 235, 235)  # broken whitewater in front
    cara = np.zeros((H, W), bool)
    cara[60:190, 20:200] = True  # face spilling onto the whitewater
    cara[10:20, 250:260] = True  # a loose patch
    out_cara, _ = tidy_shape(small, cara, np.zeros((H, W), bool), load_config("wave"), _cfg())
    assert out_cara[100, 100] and not out_cara[170, 100] and not out_cara[15, 255]
