"""R7: camera view per frame / phase and the groups it lets the coach measure."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from surfread.coach.templates import no_evaluable_text
from surfread.coach.traits import NO_EVALUABLE, TraitContext, judge_phase
from surfread.coach.view import (
    DESCONOCIDA,
    ESPALDAS,
    FRENTE,
    LADO,
    frame_views,
    measurable,
    phase_view,
)
from surfread.config import load_config
from surfread.phases import Phase
from surfread.pose import KEYPOINTS, KP, PoseResult, Stance, compute_signals
from surfread.synthetic import stick_figure

N = 30


@pytest.fixture()
def cfg() -> dict[str, Any]:
    return load_config("coach")


def _pose(width: float, face: float, mirrored: bool = False) -> PoseResult:
    """Standing surfer whose shoulders and hips are ``width`` torso lengths wide and whose
    nose/eyes have confidence ``face``."""
    kps = np.stack([stick_figure(200, 200, 100, 0.5) for _ in range(N)])
    for i in range(N):
        sh = (kps[i, KP["l_shoulder"]] + kps[i, KP["r_shoulder"]]) / 2
        hp = (kps[i, KP["l_hip"]] + kps[i, KP["r_hip"]]) / 2
        half = width * float(np.linalg.norm(sh - hp)) / 2 * (-1 if mirrored else 1)
        kps[i, KP["l_shoulder"]], kps[i, KP["r_shoulder"]] = sh + (half, 0), sh - (half, 0)
        kps[i, KP["l_hip"]], kps[i, KP["r_hip"]] = hp + (half, 0), hp - (half, 0)
    conf = np.full((N, len(KEYPOINTS)), 0.9)
    conf[:, [KP["nose"], KP["l_eye"], KP["r_eye"]]] = face
    return PoseResult("t", np.arange(N), kps.copy(), conf, kps, np.ones(N, bool),
                      compute_signals(kps), Stance("regular", 1.0, N))  # fmt: skip


def test_views(cfg: dict[str, Any]) -> None:
    sl = slice(0, N)
    assert phase_view(frame_views(_pose(0.8, 0.9), cfg), sl, cfg) == FRENTE
    assert phase_view(frame_views(_pose(0.8, 0.2, mirrored=True), cfg), sl, cfg) == ESPALDAS
    # A blurred face alone (shoulders as seen from the front) is not a back view.
    assert phase_view(frame_views(_pose(0.8, 0.2), cfg), sl, cfg) == DESCONOCIDA
    assert phase_view(frame_views(_pose(0.1, 0.9), cfg), sl, cfg) == LADO
    assert phase_view(frame_views(_pose(0.42, 0.9), cfg), sl, cfg) == DESCONOCIDA  # 3/4 view


def test_measurable_table(cfg: dict[str, Any]) -> None:
    assert not measurable("recepcion", FRENTE, cfg)
    assert measurable("recepcion", LADO, cfg)
    assert not measurable("rotacion", LADO, cfg)
    assert not measurable("mirada", ESPALDAS, cfg)
    assert measurable("giro", ESPALDAS, cfg)  # trajectory: any view
    assert measurable("recepcion", DESCONOCIDA, cfg)


def test_unmeasurable_groups_say_camera_angle(cfg: dict[str, Any]) -> None:
    ctx = TraitContext(_pose(0.1, 0.9), None, 1.0, "regular", -1.0, 30.0, cfg)  # side-on
    traits = {t.grupo: t for t in judge_phase(ctx, Phase(1, "rotacion", 0, N - 1, 15, "t"))}
    assert traits["rotacion"].etiqueta == NO_EVALUABLE
    assert "ángulo" in traits["rotacion"].motivo
    assert "ángulo" in no_evaluable_text([traits["rotacion"].motivo], cfg).lower()
    # From the front, the landing knee angle is not measured, and not inferred either.
    front = TraitContext(_pose(0.8, 0.9), None, 1.0, "regular", -1.0, 30.0, cfg)
    rec = {t.grupo: t for t in judge_phase(front, Phase(1, "recepcion", 0, N - 1, 15, "t"))}
    assert rec["recepcion"].etiqueta == NO_EVALUABLE and "ángulo" in rec["recepcion"].motivo


def test_checked_left_right_trusts_the_shoulders(cfg: dict[str, Any]) -> None:
    """With --stance the left/right labels are verified: mirrored shoulders are a back
    view even though the model is sure about the face (it always is)."""
    from dataclasses import replace

    sl = slice(0, N)
    back = replace(_pose(0.8, 0.9, mirrored=True), lr_checked=True)
    assert phase_view(frame_views(back, cfg), sl, cfg) == ESPALDAS
    front = replace(_pose(0.8, 0.3), lr_checked=True)
    assert phase_view(frame_views(front, cfg), sl, cfg) == FRENTE
