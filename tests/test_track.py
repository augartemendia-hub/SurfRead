from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from surfread.cli import main
from surfread.config import load_config
from surfread.track import (
    BlobBackend,
    Box,
    SimpleTracker,
    build_main_track,
    crop_frame,
    gaussian_smooth,
    iou,
    make_backend,
    run_tracking,
    select_main_track,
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
    assert select_main_track(per_frame, cfg) == 2
    assert select_main_track([[b] for b in beach], cfg) is None


def test_build_main_track_interpolates_gaps(cfg: dict[str, object]) -> None:
    per_frame: list[list[Box]] = [[] for _ in range(12)]
    for i in (2, 3, 4, 8, 9, 10):
        per_frame[i] = [Box(7, 10.0 * i, 50, 10.0 * i + 8, 66, 1.0, 1.0)]
    m = build_main_track(per_frame, 7, (320, 180), cfg)
    assert (m.start, m.end) == (2, 10)
    assert m.detected.tolist() == [True] * 3 + [False] * 3 + [True] * 3
    assert m.coverage == pytest.approx(6 / 9)
    assert not np.isnan(m.center).any()
    # Linear motion stays linear after interpolation + smoothing (away from edges).
    np.testing.assert_allclose(np.diff(m.center[:, 0]), 10.0, atol=1e-6)
    assert (m.crop[:, 2] >= 64).all()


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
