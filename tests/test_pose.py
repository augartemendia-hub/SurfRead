from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from surfread.cli import main
from surfread.config import load_config
from surfread.pose import (
    KEYPOINTS,
    KP,
    clean_keypoints,
    compute_signals,
    estimate_stance,
    make_pose_backend,
    run_pose,
    valid_frames,
)
from surfread.track import BlobBackend, run_tracking
from surfread.video import Frame, probe

FloatArray = np.ndarray


@pytest.fixture()
def cfg() -> dict[str, object]:
    return load_config("pose")


def skeleton(
    *,
    knee_bend: float = 0.0,
    facing: int = 1,
    left_front: bool = True,
    origin: tuple[float, float] = (100.0, 100.0),
) -> FloatArray:
    """A side-on standing figure (y down). ``knee_bend`` in degrees; ``facing`` = ±1."""
    ox, oy = origin
    p = np.full((len(KEYPOINTS), 2), np.nan)
    hip = np.array([ox, oy])
    p[KP["l_hip"]] = hip + (-3, 0)
    p[KP["r_hip"]] = hip + (3, 0)
    p[KP["hip"]] = hip
    p[KP["l_shoulder"]] = hip + (-6, -40)
    p[KP["r_shoulder"]] = hip + (6, -40)
    p[KP["neck"]] = hip + (0, -42)
    p[KP["head"]] = hip + (0, -55)
    p[KP["nose"]] = hip + (8 * facing, -50)
    p[KP["l_ear"]] = hip + (-1 * facing, -50)
    p[KP["r_ear"]] = hip + (-1 * facing, -50)
    front = 1 if left_front else -1
    for side, sgn in (("l", front * facing), ("r", -front * facing)):
        h = p[KP[f"{side}_hip"]]
        knee = h + (sgn * 8, 25)
        p[KP[f"{side}_knee"]] = knee
        thigh = (knee - h) / np.linalg.norm(knee - h)
        a = np.radians(knee_bend)
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        p[KP[f"{side}_ankle"]] = knee + 25 * (rot @ thigh)
    return p


def test_signals_upright_and_bent() -> None:
    straight = compute_signals(skeleton()[None])
    assert straight["torso_angle"][0] == pytest.approx(0.0, abs=1e-6)
    assert straight["knee_flex_l"][0] == pytest.approx(0.0, abs=1e-6)
    assert straight["hip_height"][0] > 1.0
    bent = compute_signals(skeleton(knee_bend=60)[None])
    assert bent["knee_flex"][0] == pytest.approx(60.0, abs=1e-6)
    assert bent["hip_height"][0] < straight["hip_height"][0]


def test_torso_angle_lying() -> None:
    p = skeleton()
    hip = p[KP["hip"]].copy()
    for name in ("l_shoulder", "r_shoulder"):
        p[KP[name]] = hip + (40, -3 if name == "l_shoulder" else 3)
    assert compute_signals(p[None])["torso_angle"][0] == pytest.approx(90.0, abs=6)


def test_rotation_blank_when_side_on() -> None:
    p = skeleton()
    p[KP["r_shoulder"]] = p[KP["l_shoulder"]] + (1, 0)  # shoulder line collapsed
    assert np.isnan(compute_signals(p[None])["shoulder_hip_rot"][0])


def test_clean_keypoints(cfg: dict[str, object]) -> None:
    n = 30
    kps = np.repeat(skeleton()[None], n, axis=0)
    kps[:, :, 0] += np.arange(n)[:, None]
    conf = np.ones((n, len(KEYPOINTS)))
    conf[10:13, KP["l_knee"]] = 0.05  # short dropout → interpolated
    conf[15:28, KP["r_knee"]] = 0.05  # long dropout → stays missing
    out = clean_keypoints(kps, conf, cfg)
    assert np.isfinite(out[10:13, KP["l_knee"]]).all()
    np.testing.assert_allclose(out[11, KP["l_knee"], 0], kps[11, KP["l_knee"], 0], atol=0.5)
    assert np.isnan(out[16:27, KP["r_knee"]]).all()
    valid = valid_frames(out, cfg)
    assert valid.all()  # 7/8 core joints still present


@pytest.mark.parametrize(("facing", "left_front", "label"), [
    (1, True, "regular"), (-1, True, "regular"), (1, False, "goofy"), (-1, False, "goofy"),
])  # fmt: skip
def test_stance(cfg: dict[str, object], facing: int, left_front: bool, label: str) -> None:
    kps = np.repeat(skeleton(facing=facing, left_front=left_front)[None], 20, axis=0)
    stance = estimate_stance(kps, np.ones(20, bool), cfg)
    assert stance.label == label
    assert stance.confidence == pytest.approx(1.0)


def test_stance_unknown_without_votes(cfg: dict[str, object]) -> None:
    kps = np.repeat(skeleton()[None], 3, axis=0)
    assert estimate_stance(kps, np.ones(3, bool), cfg).label == "unknown"


def test_make_pose_backend_none(cfg: dict[str, object]) -> None:
    assert make_pose_backend(cfg, "none") is None
    with pytest.raises(ValueError):
        make_pose_backend(cfg, "nope")


class FakePose:
    """Places the test skeleton inside the given box."""

    name = "fake"

    def estimate(
        self, frame: Frame, box: tuple[float, float, float, float]
    ) -> tuple[FloatArray, FloatArray]:
        x1, y1, x2, y2 = box
        p = skeleton(knee_bend=30, origin=(0.0, 0.0))
        scale = (y2 - y1) / 80.0
        p = p * scale + ((x1 + x2) / 2, y1 + 55 * scale)
        return p, np.full(len(KEYPOINTS), 0.9)


def test_run_pose_on_fixture(sample_video: Path, tmp_path: Path) -> None:
    tcfg = load_config("tracking")
    info = probe(sample_video)
    tracking = run_tracking(info, tmp_path, tcfg, BlobBackend(tcfg))
    assert tracking.main is not None
    res = run_pose(info, tmp_path, load_config("pose"), tracking.main, FakePose())
    assert res.valid_fraction == 1.0
    assert res.summary()["knee_flex"] == pytest.approx(30.0, abs=1)
    assert res.stance.label == "regular"
    assert res.signals_png is not None and res.signals_png.is_file()
    pose_video = probe(tmp_path / "pose.mp4")
    assert pose_video.frame_count == info.frame_count
    assert (tmp_path / "pose.csv").read_text().count("\n") == info.frame_count + 1
    assert "knee_flex" in (tmp_path / "signals.csv").read_text().splitlines()[0]


def test_report_without_pose(sample_video: Path, tmp_path: Path) -> None:
    out = tmp_path / "r"
    assert main(["analyze", str(sample_video), "--out", str(out), "--detector", "blob"]) == 0
    assert "Body pose" in (out / "index.html").read_text(encoding="utf-8")


def test_too_small_for_pose() -> None:
    from surfread.config import load_config
    from surfread.pose import too_small_for_pose

    cfg = load_config("pose")
    assert too_small_for_pose([220.0, 230.0], 1080, cfg) is None  # owner's videos
    assert too_small_for_pose([43.0, 45.0], 720, cfg) is not None  # drone: 6 % of the height
    assert too_small_for_pose([22.0], 240, cfg) is not None  # tiny low-res clip
