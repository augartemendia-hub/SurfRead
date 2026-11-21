"""R5: SAM wave masks (fake segmenter): prompts, checks, fallback, stride and re-prompts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from surfread.config import load_config
from surfread.sam import Prompt
from surfread.wave_sam import FACE, FOAM, SamWave, peaks

W, H = 120, 60  # wave work size
SW = 240  # SAM width in the tests (scale 2)


class FakeSam:
    """Face = the bottom half, foam = the top-right quarter (at SAM size), once prompted.
    ``drop`` = processed-frame numbers where the face comes back empty."""

    def __init__(self, drop: set[int] | None = None) -> None:
        self.drop = drop or set()
        self.n = 0
        self.prompts: list[dict[int, Prompt]] = []
        self.objects: set[int] = set()

    def reset(self) -> None:
        self.objects = set()

    def step(
        self, rgb: Any, prompts: dict[int, Prompt] | None = None, masks: Any = None
    ) -> dict[int, Any]:
        self.n += 1
        if prompts:
            self.prompts.append(prompts)
            self.objects |= set(prompts)
        h, w = rgb.shape[:2]
        face = np.zeros((h, w), bool)
        face[h // 2 :] = True
        foam = np.zeros((h, w), bool)
        foam[: h // 2, w // 2 :] = True
        out = {}
        if FACE in self.objects:
            out[FACE] = np.zeros_like(face) if self.n in self.drop else face
        if FOAM in self.objects:
            out[FOAM] = foam
        return out


@pytest.fixture()
def cfg() -> dict[str, Any]:
    c = load_config("wave")
    c["sam"].update(sam_width_px=SW, stride=1)
    return c


def _heur() -> tuple[np.ndarray, np.ndarray]:
    """Colour masks: only parts of the regions (a shaded face is missed by colour)."""
    face = np.zeros((H, W), bool)
    face[32:, :60] = True
    foam = np.zeros((H, W), bool)
    foam[5:25, 70:110] = True
    return face, foam


def _frame() -> np.ndarray:
    return np.zeros((H * 4, W * 4, 3), np.uint8)  # full-res frame, 4x the work size


def test_peaks_inside_and_apart() -> None:
    m = np.zeros((100, 200), bool)
    m[20:80, 10:190] = True
    pts = peaks(m, 3)
    assert 1 <= len(pts) <= 3
    assert all(m[int(y), int(x)] for x, y in pts)
    assert peaks(np.zeros((5, 5), bool), 3) == []


def test_sam_grows_the_colour_masks(cfg: dict[str, Any]) -> None:
    fake = FakeSam()
    sw = SamWave(fake, cfg)
    hf, hw = _heur()
    face, foam = sw.segment(_frame(), hf, hw, 0, (60.0, 30.0))
    assert face[H // 2 :].all() and not face[: H // 2].any()  # whole bottom half
    assert foam[: H // 2, W // 2 :].all()
    p = fake.prompts[0]
    assert set(p) == {FACE, FOAM}
    # Prompts are in SAM pixels (2x work size), with the surfer as a negative point.
    assert (120.0, 60.0) in p[FACE].neg
    assert all(y >= 32 * 2 for _x, y in p[FACE].pos)
    assert sw.share_used() == {"face": 1.0, "foam": 1.0}


def test_lost_face_falls_back_then_reprompts(cfg: dict[str, Any]) -> None:
    fake = FakeSam(drop={2, 3})
    sw = SamWave(fake, cfg)
    hf, hw = _heur()
    for k in range(5):
        face, _ = sw.segment(_frame(), hf, hw, k)
        if k in (1, 2):  # SAM face lost → the colour face is used
            assert np.array_equal(face, hf)
    assert sw.reprompts >= 1
    assert any(FACE in p for p in fake.prompts[1:])
    face, _ = sw.segment(_frame(), hf, hw, 5)
    assert face[H // 2 :].all()


def test_stride_reuses_masks(cfg: dict[str, Any]) -> None:
    cfg["sam"]["stride"] = 3
    fake = FakeSam()
    sw = SamWave(fake, cfg)
    hf, hw = _heur()
    for k in range(6):
        face, _ = sw.segment(_frame(), hf, hw, k)
        assert face[H // 2 :].all()
    assert fake.n == 2


def test_no_colour_mask_no_sam(cfg: dict[str, Any]) -> None:
    fake = FakeSam()
    sw = SamWave(fake, cfg)
    empty = np.zeros((H, W), bool)
    face, foam = sw.segment(_frame(), empty, empty, 0)
    assert not face.any() and not foam.any() and fake.n == 0


def test_face_spilling_behind_the_lip_is_rejected(cfg: dict[str, Any]) -> None:
    """SAM merging the face with the open sea behind it would put the lip at the top."""
    from surfread.wave_sam import behind_lip

    hf, hw = _heur()
    behind = behind_lip(hf, hw, 4)
    assert behind[:28, :60].all() and not behind[30:].any()
    sw = SamWave(FakeSam(), cfg)
    spill = hf.copy()
    spill[:, :60] = True
    assert not sw._good(FACE, spill, {FACE: hf, FOAM: hw})
    assert sw._good(FACE, hf, {FACE: hf, FOAM: hw})
