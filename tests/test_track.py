from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import pytest

from surfread.cli import main
from surfread.config import load_config
from surfread.track import (
    BlobBackend,
    Box,
    Selection,
    SimpleTracker,
    build_main_track,
    crop_frame,
    gaussian_smooth,
    iou,
    make_backend,
    run_tracking,
    select_main_track,
    shot_starts,
    water_fraction,
)
from surfread.video import probe


@pytest.fixture()
def cfg() -> dict[str, object]:
    return load_config("tracking")


def test_iou() -> None:
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0.0


def test_gaussian_smooth_keeps_constant_and_length() -> None:
    x = np.full(20, 3.0)
    y = gaussian_smooth(x, 2.0)
    assert y.shape == x.shape
    np.testing.assert_allclose(y, 3.0)
    np.testing.assert_allclose(gaussian_smooth(np.arange(5.0), 3.0), np.arange(5.0), atol=1e-9)
    noisy = np.array([0.0, 10.0] * 10)
    assert gaussian_smooth(noisy, 2.0).std() < noisy.std() / 5


def test_simple_tracker_keeps_ids() -> None:
    trk = SimpleTracker(min_iou=0.1, max_center_dist=20, max_age=2)
    a = trk.update([((0, 0, 10, 10), 1.0), ((100, 100, 110, 110), 1.0)])
    b = trk.update([((102, 101, 112, 111), 1.0), ((2, 1, 12, 11), 1.0)])
    assert {x.track_id for x in a} == {1, 2}
    assert b[0].track_id == a[1].track_id
    assert b[1].track_id == a[0].track_id
    # Lost for longer than max_age → a new id.
    for _ in range(3):
        trk.update([])
    assert trk.update([((0, 0, 10, 10), 1.0)])[0].track_id == 3


def test_water_fraction_sea_vs_sand(cfg: dict[str, object]) -> None:
    sel = cfg["selection"]
    assert isinstance(sel, dict)
    sea = np.zeros((60, 60, 3), np.uint8)
    sea[:] = (170, 110, 30)  # blue sea (BGR)
    sand = np.zeros((60, 60, 3), np.uint8)
    sand[:] = (120, 180, 210)  # sand (BGR)
    box = (25.0, 20.0, 35.0, 40.0)
    assert water_fraction(sea, box, sel) > 0.9
    assert water_fraction(sand, box, sel) < 0.1


def test_select_main_track_prefers_long_water_track(cfg: dict[str, object]) -> None:
    beach = [Box(1, 0, 0, 5, 5, 0.9, water=0.0) for _ in range(30)]
    surfer = [Box(2, 0, 0, 5, 5, 0.5, water=0.8) for _ in range(20)]
    short = [Box(3, 0, 0, 5, 5, 0.9, water=0.9) for _ in range(3)]
    per_frame = [beach[i : i + 1] + surfer[i : i + 1] + short[i : i + 1] for i in range(30)]
    chosen = select_main_track(per_frame, cfg)
    assert chosen is not None
    assert [s[0] for s in chosen.segments] == [2]
    assert select_main_track([[b] for b in beach], cfg) is None
    # Against the light the sea is not blue: when nobody passes the water test, a surfer
    # with some water around still wins (the beach, with none, still does not).
    backlit = [Box(4, 0, 0, 5, 5, 0.7, water=0.18) for _ in range(20)]
    lit = select_main_track([backlit[i : i + 1] + beach[i : i + 1] for i in range(20)], cfg)
    assert lit is not None and [s[0] for s in lit.segments] == [4]


def _walker(tid: int, x0: float, frames: range, dx: float = 5.0) -> dict[int, Box]:
    return {f: Box(tid, x0 + dx * f, 50, x0 + dx * f + 10, 70, 0.8, 1.0) for f in frames}


def test_stitching_joins_fragments_and_cuts_id_switch(cfg: dict[str, object]) -> None:
    n = 60
    per_frame: list[list[Box]] = [[] for _ in range(n)]
    surfer_a = _walker(1, 0, range(0, 20))  # surfer, id 1
    surfer_b = _walker(2, 0, range(23, 40))  # same surfer after a 3-frame dropout, id 2
    # id 3 starts on someone far away, then switches onto the surfer at frame 40.
    other = {f: Box(3, 250, 50, 260, 70, 0.8, 1.0) for f in range(30, 40)}
    surfer_c = _walker(3, 0, range(40, n))
    for d in (surfer_a, surfer_b, other, surfer_c):
        for f, b in d.items():
            per_frame[f].append(b)
    chosen = select_main_track(per_frame, cfg)
    assert chosen is not None
    assert [s[0] for s in chosen.segments] == [1, 2, 3]
    assert chosen.segments[-1][1] >= 39  # the far-away part of id 3 is not used
    assert all(abs(b.x1 - 5.0 * f) < 1e-6 for f, b in chosen.boxes.items())


def test_stitching_never_crosses_a_cut(cfg: dict[str, object]) -> None:
    per_frame: list[list[Box]] = [[] for _ in range(40)]
    for d in (_walker(1, 0, range(0, 20)), _walker(2, 0, range(21, 30))):
        for f, b in d.items():
            per_frame[f].append(b)
    joined = select_main_track(per_frame, cfg, shots=[0])
    split = select_main_track(per_frame, cfg, shots=[0, 21])
    assert joined is not None and len(joined.segments) == 2
    assert split is not None and split.segments == [(1, 0, 19)]


def test_shot_starts() -> None:
    assert shot_starts([0.0, 0.05, 0.6, 0.1, 0.3], 0.25) == [0, 2, 4]


def _hist(v: float) -> np.ndarray:
    h = np.zeros((4, 4), np.float32)
    h[0, 0], h[3, 3] = 1.0 - v, v
    return h


def test_shot_starts_ignores_a_brief_occlusion() -> None:
    # Frames 0-4 scene A, 5-6 someone in front of the lens, 7-9 scene A again, 10+ scene B.
    hists = [_hist(0.0)] * 5 + [_hist(1.0)] * 2 + [_hist(0.0)] * 3 + [_hist(1.0)] * 5
    dist = [0.0] + [
        float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA)) for a, b in pairwise(hists)
    ]
    assert shot_starts(dist, 0.25) == [0, 5, 7, 10]
    # The picture comes back within 3 frames after frame 5: not a cut; frame 10 never does.
    assert shot_starts(dist, 0.25, hists, revert_frames=3) == [0, 10]


def test_gap_limit_is_in_seconds(cfg: dict[str, object]) -> None:
    # The same surfer lost for 20 frames (0.8 s at 25 fps, 0.33 s at 60 fps).
    per_frame: list[list[Box]] = [[] for _ in range(60)]
    for d in (_walker(1, 0, range(0, 20), dx=1.0), _walker(2, 0, range(40, 60), dx=1.0)):
        for f, b in d.items():
            per_frame[f].append(b)
    for fps in (25.0, 60.0):
        chosen = select_main_track(per_frame, cfg, fps=fps)
        assert chosen is not None and [s[0] for s in chosen.segments] == [1, 2]
    # 20 frames at 10 fps is 2 s: too long.
    chosen = select_main_track(per_frame, cfg, fps=10.0)
    assert chosen is not None and len(chosen.segments) == 1


def test_build_main_track_interpolates_gaps(cfg: dict[str, object]) -> None:
    per_frame: list[list[Box]] = [[] for _ in range(12)]
    for i in (2, 3, 4, 8, 9, 10):
        per_frame[i] = [Box(7, 10.0 * i, 50, 10.0 * i + 8, 66, 1.0, 1.0)]
    boxes = {i: b for i, bx in enumerate(per_frame) for b in bx}
    m = build_main_track(Selection(0, [(7, 2, 10)], boxes), (320, 180), cfg)
    assert (m.start, m.end) == (2, 10)
    assert m.detected.tolist() == [True] * 3 + [False] * 3 + [True] * 3
    assert m.coverage == pytest.approx(6 / 9)
    assert not np.isnan(m.center).any()
    # Linear motion stays linear after interpolation + smoothing (away from edges).
    np.testing.assert_allclose(np.diff(m.center[:, 0]), 10.0, atol=1e-6)
    assert (m.crop[:, 2] >= 64).all()
    # The crop window always stays inside the frame.
    half = m.crop[:, 2] / 2
    assert (m.crop[:, 0] - half >= 0).all() and (m.crop[:, 0] + half <= 320).all()
    assert (m.crop[:, 1] - half >= 0).all() and (m.crop[:, 1] + half <= 180).all()


def test_crop_frame_centres_point() -> None:
    img = np.zeros((100, 200, 3), np.uint8)
    img[40:50, 150:160] = 255
    out = crop_frame(img, 155, 45, 40, 80)
    assert out.shape == (80, 80, 3)
    ys, xs = np.nonzero(out[..., 0] > 128)
    assert abs(xs.mean() - 40) < 2 and abs(ys.mean() - 40) < 2


def test_make_backend(cfg: dict[str, object]) -> None:
    assert make_backend(cfg, "blob").name == "blob"
    with pytest.raises(ValueError):
        make_backend(cfg, "nope")


def test_tracking_on_fixture(sample_video: Path, tmp_path: Path, cfg: dict[str, object]) -> None:
    info = probe(sample_video)
    res = run_tracking(info, tmp_path, cfg, BlobBackend(cfg))
    assert res.main is not None
    assert res.n_tracks == 1
    assert (res.main.start, res.main.end) == (0, info.frame_count - 1)
    assert res.main.coverage > 0.95
    crop = probe(tmp_path / "crop.mp4")
    assert crop.frame_count == info.frame_count
    assert (crop.width, crop.height) == (256, 256)
    assert (tmp_path / "debug" / "track_overview.png").is_file()
    overlay = probe(tmp_path / "overlay.mp4")
    assert overlay.frame_count == info.frame_count
    assert (overlay.width, overlay.height) == (info.width, info.height)
    # Smoothed centre stays close to the synthetic surfer.
    raw = res.main.raw[res.main.detected]
    raw_c = np.column_stack([(raw[:, 0] + raw[:, 2]) / 2, (raw[:, 1] + raw[:, 3]) / 2])
    assert np.abs(res.main.center[res.main.detected] - raw_c).max() < 6


def test_analyze_report_has_tracking(sample_video: Path, tmp_path: Path) -> None:
    out = tmp_path / "r"
    assert main(["analyze", str(sample_video), "--out", str(out), "--detector", "blob"]) == 0
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "Surfer tracking" in html
    assert "crop.mp4" in html
    assert (out / "track.csv").is_file()


def test_stitching_survives_truncated_boxes_before_a_jump(cfg: dict[str, object]) -> None:
    """The detector's last boxes before losing a jumping surfer shrink; the next id's
    first box is much bigger. Medians over a few frames must still link them."""
    per_frame: list[list[Box]] = [[] for _ in range(40)]
    for f in range(0, 20):
        h = 40.0 if f < 17 else 40.0 - 9 * (f - 16)  # truncated: 31, 22, 13
        per_frame[f].append(Box(1, 100 - 2 * f, 80 - h / 2, 120 - 2 * f, 80 + h / 2, 0.8, 1.0))
    for f in range(22, 40):  # new id, airborne, normal size again
        per_frame[f].append(Box(2, 100 - 2 * f, 62, 125 - 2 * f, 94, 0.8, 1.0))
    chosen = select_main_track(per_frame, cfg)
    assert chosen is not None and [s[0] for s in chosen.segments] == [1, 2]


def test_stitching_survives_a_wide_box_in_a_turn(cfg: dict[str, object]) -> None:
    """In a turn with spray the next id's box is wide and short (w 212, h 115 after
    h 155): measured against box height alone the hand-off looked too far (own video)."""
    per_frame: list[list[Box]] = [[] for _ in range(60)]
    for f in range(0, 30):  # upright surfer, ~155 x 160
        per_frame[f].append(Box(1, 320 + f, 620, 480 + f, 775, 0.8, 1.0))
    for f in range(31, 60):  # same surfer turning: wide, short box, centre shifted
        per_frame[f].append(Box(2, 374 + f, 587, 586 + f, 702, 0.8, 1.0))
    chosen = select_main_track(per_frame, cfg)
    assert chosen is not None and [s[0] for s in chosen.segments] == [1, 2]
