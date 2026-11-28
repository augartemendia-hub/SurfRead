from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from surfread.cli import main
from surfread.config import load_config
from surfread.synthetic import make_clip, render_frame, surfer_world_position
from surfread.track import BlobBackend, run_tracking
from surfread.video import probe
from surfread.wave import (
    WaveDirection,
    decide_direction,
    estimate_motion,
    face_mask,
    frontside_backside,
    run_wave,
    whitewater_mask,
)


@pytest.fixture()
def cfg() -> dict[str, object]:
    return load_config("wave")


def _work(frame: np.ndarray, cfg: dict[str, object]) -> tuple[np.ndarray, np.ndarray, float]:
    w = int(cfg["work_width_px"])  # type: ignore[call-overload]
    s = w / frame.shape[1]
    small = cv2.resize(frame, (w, round(frame.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2HSV), cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), s


def test_masks_on_synthetic(cfg: dict[str, object]) -> None:
    frame = render_frame(10, 48, 320, 180)
    hsv, _gray, _s = _work(frame, cfg)
    assert face_mask(hsv, cfg).mean() > 0.3
    assert whitewater_mask(hsv, cfg).any()


def test_estimate_motion_recovers_shift(cfg: dict[str, object]) -> None:
    rng = np.random.default_rng(1)
    base = cv2.GaussianBlur(rng.integers(0, 255, (240, 320)).astype(np.uint8), (5, 5), 0)
    m = np.float32([[1, 0, 6], [0, 1, -3]])
    moved = cv2.warpAffine(base, m, (320, 240), borderMode=cv2.BORDER_REFLECT)
    mask = np.full(base.shape, 255, np.uint8)
    t, inliers = estimate_motion(base, moved, mask, cfg)
    assert inliers > 20
    assert t[0, 2] == pytest.approx(6, abs=0.3)
    assert t[1, 2] == pytest.approx(-3, abs=0.3)


@pytest.mark.parametrize(("direction", "stance", "side"), [
    ("right", "regular", "frontside"), ("right", "goofy", "backside"),
    ("left", "goofy", "frontside"), ("left", "regular", "backside"),
    ("right", None, "unknown"), ("unknown", "goofy", "unknown"),
])  # fmt: skip
def test_frontside_backside(direction: str, stance: str | None, side: str) -> None:
    assert frontside_backside(direction, stance) == side


def test_decide_direction(cfg: dict[str, object]) -> None:
    left_travel = np.column_stack([np.linspace(500, 100, 20), np.full(20, 300.0)])
    assert decide_direction(left_travel, 50, np.nan, cfg) == WaveDirection("right", "motion", -8.0)
    still = np.column_stack([np.full(20, 300.0), np.full(20, 300.0)])
    assert decide_direction(still, 50, -1.0, cfg).label == "left"  # foam on the left
    assert decide_direction(still, 50, np.nan, cfg).label == "unknown"
    # A clip full of manoeuvres: net travel says left-hander, but foam sits on the image right
    # (→ the surfer rides image-left, a right-hander) in 75 % of frames: foam wins.
    assert decide_direction(left_travel * -1, 50, 0.35, cfg, 0.75) == WaveDirection(
        "right", "foam", 8.0
    )
    assert decide_direction(left_travel * -1, 50, 0.35, cfg, 0.5).source == "motion"
    # Clear foam decides even when the travel is short.
    assert decide_direction(still, 50, 0.3, cfg, 0.8) == WaveDirection("right", "foam", 0.0)


def test_run_wave_on_panning_clip(tmp_path: Path, cfg: dict[str, object]) -> None:
    pan = 3.0
    clip = make_clip(tmp_path / "pan.mp4", pan_px=pan)
    info = probe(clip)
    tcfg = load_config("tracking")
    tracking = run_tracking(info, tmp_path / "out", tcfg, BlobBackend(tcfg))
    assert tracking.main is not None
    m = tracking.main
    res = run_wave(info, tmp_path / "out", cfg, m, stance="regular")

    # Camera: the scene moves left by `pan` px per frame → reference shift grows by +pan.
    tx = res.camera[:, 0, 2]
    np.testing.assert_allclose(np.diff(tx), pan, atol=0.6)
    # Compensated surfer path follows the scene (world) path, up to a constant offset.
    world = np.array([surfer_world_position(int(i), 48, 320, 180) for i in m.frames], float)
    offset = world[0] - res.stab_center[0]
    err = np.abs(res.stab_center + offset - world)
    assert err[:, 0].max() < 8 and err[:, 1].max() < 6

    # The synthetic wave breaks on one side: travel and (surfed-wave) foam agree.
    assert res.direction.label == "right" and res.direction.source in ("foam", "motion")
    assert res.side == "frontside"  # regular on a right
    assert res.lip_found == 1.0  # the crest line is followed in every frame
    assert res.base_y is not None and np.all(res.base_y > res.lip_y - 1)
    assert res.face_near is not None and np.nanmedian(res.face_near) > 0.3  # on the teal face
    assert np.nanmedian(res.lip_dist) > 0  # the surfer rides below the lip
    assert (tmp_path / "out" / "wave.mp4").is_file()
    assert (tmp_path / "out" / "debug" / "trajectory.png").is_file()


def test_report_has_wave(sample_video: Path, tmp_path: Path) -> None:
    out = tmp_path / "r"
    assert main(["analyze", str(sample_video), "--out", str(out), "--detector", "blob"]) == 0
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "Wave direction" in html
    assert "wave.mp4" in html


def test_foam_bands_keep_the_surfers_wave(cfg: dict[str, object]) -> None:
    """Three horizontal foam bands: the wave behind (top), the surfer's wave and the
    broken wave in front (bottom). Only the surfer's band survives."""
    from surfread.wave import foam_bands, keep_surfer_band

    foam = np.zeros((200, 300), dtype=bool)
    foam[10:30, :] = True  # wave behind
    foam[70:95, 40:260] = True  # the surfer's wave, crest at row 70
    foam[170:195, :] = True  # broken wave in front
    box = (140.0, 90.0, 160.0, 130.0)  # just below the surfer's foam
    assert len(foam_bands(foam, 0, 300, cfg)) == 3
    kept, band = keep_surfer_band(foam, box, cfg)
    assert band == (70, 94)
    assert kept[80, 150] and not kept[20, 150] and not kept[180, 150]
    # A thin line of spray on the surfer is not a band; no band → foam unchanged.
    spray = np.zeros_like(foam)
    spray[110:112, :] = True
    same, none = keep_surfer_band(spray, box, cfg)
    assert none is None and np.array_equal(same, spray)


def test_whitewater_threshold_follows_the_water(cfg: dict[str, object]) -> None:
    """Grey foam over dark water counts once the threshold is relative to the water."""
    import copy

    hsv = np.zeros((40, 40, 3), dtype=np.uint8)
    hsv[..., 0], hsv[..., 1], hsv[..., 2] = 105, 120, 60  # dark blue water
    hsv[10:30, 10:30, 1], hsv[10:30, 10:30, 2] = 20, 140  # grey foam in shade
    assert whitewater_mask(hsv, cfg)[20, 20]
    fixed = copy.deepcopy(cfg)
    del fixed["whitewater"]["water_margin"]  # type: ignore[attr-defined]
    assert not whitewater_mask(hsv, fixed)[20, 20]
