"""R6: outcome of each manoeuvre (completed / fall / not visible) and the power tags."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from surfread.board import BoardResult
from surfread.coach.outcome import CAIDA, COMPLETADA, NO_SE_VE, judge_outcome
from surfread.coach.templates import apply_outcomes, outcome_text, template_analyses
from surfread.coach.traits import TraitContext, TraitsResult, judge_phase
from surfread.config import load_config
from surfread.phases import Phase, PhaseResult, Sequence
from surfread.pose import KEYPOINTS, KP, PoseResult, Stance, compute_signals
from surfread.synthetic import stick_figure
from surfread.track import MainTrack

N = 60
FPS = 30.0


@pytest.fixture()
def cfg() -> dict[str, Any]:
    return load_config("coach")


def _pose(fall_from: int | None = None, hide_from: int | None = None) -> PoseResult:
    """Standing surfer; lying (torso horizontal) from ``fall_from``; no pose from ``hide_from``."""
    kps = np.stack([stick_figure(200, 200, 100, 0.5) for _ in range(N)])
    if fall_from is not None:
        for i in range(fall_from, N):
            hip = kps[i, KP["hip"]].copy()
            kps[i] = hip + (kps[i] - hip) @ np.array([[0.0, 1.0], [-1.0, 0.0]])  # rotate 90°
    valid = np.ones(N, bool)
    if hide_from is not None:
        kps[hide_from:] = np.nan
        valid[hide_from:] = False
    conf = np.full((N, len(KEYPOINTS)), 0.9)
    return PoseResult("t", np.arange(N), kps.copy(), conf, kps, valid, compute_signals(kps),
                      Stance("regular", 1.0, N))  # fmt: skip


def _main() -> MainTrack:
    size = np.tile([110.0, 120.0], (N, 1))
    return MainTrack(0, [(1, 0, N - 1)], 0, N - 1, np.zeros((N, 4)), np.ones(N),
                     np.zeros((N, 2)), size, np.zeros((N, 3)))  # fmt: skip


def _seq(end: int = 30) -> Sequence:
    phases = [Phase(1, "giro", 10, 20, 15, "t"), Phase(2, "recepcion", 21, end, 25, "t")]
    return Sequence(1, "snap", [1], ["snap"], 10, end, phases)


def _board(gap_px: float = 0.0) -> BoardResult:
    """A board under the feet (ankles at y = 250), shifted down by ``gap_px``."""
    c = np.tile([200.0, 258.0 + gap_px], (N, 1))
    a = np.tile([1.0, 0.0], (N, 1))
    ends = np.stack([c - [50, 0], c + [50, 0]], axis=1)
    ok = np.ones(N, bool)
    return BoardResult(np.arange(N), ok, ok, c, a, np.full(N, 100.0), np.full(N, 10.0), ends,
                       np.zeros(N))  # fmt: skip


def test_completed_when_standing_after(cfg: dict[str, Any]) -> None:
    out = judge_outcome(_seq(), _pose(), _main(), None, _board(), FPS, cfg)
    assert out.resultado == COMPLETADA and out.fase == "recepcion"


def test_fall_when_lying_after(cfg: dict[str, Any]) -> None:
    out = judge_outcome(_seq(), _pose(fall_from=32), _main(), None, None, FPS, cfg)
    assert out.resultado == CAIDA


def test_fall_when_the_board_separates(cfg: dict[str, Any]) -> None:
    out = judge_outcome(_seq(), _pose(), _main(), None, _board(gap_px=200.0), FPS, cfg)
    assert out.resultado == CAIDA and "tabla" in out.motivo


def test_at_the_end_of_the_ride(cfg: dict[str, Any]) -> None:
    seq = _seq(end=N - 1)
    assert judge_outcome(seq, _pose(), _main(), None, None, FPS, cfg).resultado == COMPLETADA
    fell = judge_outcome(seq, _pose(fall_from=N - 15), _main(), None, None, FPS, cfg)
    assert fell.resultado == CAIDA


def test_not_visible(cfg: dict[str, Any]) -> None:
    assert judge_outcome(_seq(), None, _main(), None, None, FPS, cfg).resultado == NO_SE_VE
    # Pose lost right after but no fall evidence beyond it: hidden ≠ fall unless it lasts.
    out = judge_outcome(_seq(), _pose(hide_from=31), _main(), None, None, FPS, cfg)
    assert out.resultado in (CAIDA, NO_SE_VE)


def test_summary_starts_with_the_outcome(cfg: dict[str, Any]) -> None:
    from surfread.coach.outcome import Outcome

    seq = _seq()
    phases = PhaseResult([seq])
    analyses = template_analyses(phases, TraitsResult({}), "frontside", cfg)
    analyses[0]["resumen"]["lo_que_haces_bien"] = ["Completas la maniobra y sigues surfeando"]
    apply_outcomes(analyses, phases, {1: Outcome(CAIDA, "recepcion")}, cfg)
    r = analyses[0]["resumen"]
    assert list(r)[:2] == ["resultado", "resultado_texto"]
    assert r["resultado_texto"] == "Caída en la recepción"
    assert all("ompleta" not in g for g in r["lo_que_haces_bien"])
    assert outcome_text(COMPLETADA, "giro", cfg) == "Maniobra completada"
    # A strength of the phase where the surfer falls is dropped too.
    from surfread.coach.traits import Trait

    traits = TraitsResult({(1, 2): [Trait("tabla_centro", "aterriza_centrado", 0.6)]})
    analyses = template_analyses(phases, traits, "frontside", cfg)
    assert "Recibes con el peso centrado" in analyses[0]["resumen"]["lo_que_haces_bien"]
    apply_outcomes(analyses, phases, {1: Outcome(CAIDA, "recepcion")}, cfg, traits, "frontside")
    assert "Recibes con el peso centrado" not in analyses[0]["resumen"]["lo_que_haces_bien"]


# --------------------------------------------------------------------------- power


def _power_tags(vel: float, water_before: float, water_turn: float, cfg: dict[str, Any]) -> str:
    pose = _pose()
    agua = np.full(N, water_before)
    agua[10:21] = water_turn
    power = {"velocidad": np.full(N, vel), "agua": agua}
    ctx = TraitContext(pose, None, 1.0, "regular", -1.0, FPS, cfg, power_sig=power)
    traits = judge_phase(ctx, Phase(1, "giro", 10, 20, 15, "t"))
    return next((t.etiqueta for t in traits if t.grupo == "potencia"), "")


def test_power_tags(cfg: dict[str, Any]) -> None:
    assert _power_tags(3.0, 0.05, 0.5, cfg) == "giro_con_potencia"
    assert _power_tags(1.0, 0.05, 0.06, cfg) == "giro_sin_agua"
    assert _power_tags(1.0, 0.05, 0.15, cfg) == ""  # in between: nothing to say
    pose = _pose()
    ctx = TraitContext(pose, None, 1.0, "regular", -1.0, FPS, cfg)
    assert not [t for t in judge_phase(ctx, Phase(1, "giro", 10, 20, 15, "t"))
                if t.grupo == "potencia"]  # fmt: skip


def _tilted(angles: dict[int, float]) -> PoseResult:
    """Standing surfer, with the body rotated by ``angles[i]`` degrees on frame i."""
    kps = np.stack([stick_figure(200, 200, 100, 0.5) for _ in range(N)])
    for i, deg in angles.items():
        r = np.radians(deg)
        rot = np.array([[np.cos(r), np.sin(r)], [-np.sin(r), np.cos(r)]])
        hip = kps[i, KP["hip"]].copy()
        kps[i] = hip + (kps[i] - hip) @ rot
    conf = np.full((N, len(KEYPOINTS)), 0.9)
    return PoseResult("t", np.arange(N), kps.copy(), conf, kps, np.ones(N, bool),
                      compute_signals(kps), Stance("regular", 1.0, N))  # fmt: skip


def test_fall_in_the_last_frames_of_the_video(cfg: dict[str, Any]) -> None:
    """Video_2-like: upright until the last few frames, leans back and ends lying."""
    seq = _seq(end=N - 1)
    fall = {N - 6 + i: -a for i, a in enumerate([25, 35, 42, 38, 40, 130])}  # torso ≈ 43…148°
    out = judge_outcome(seq, _tilted(fall), _main(), None, None, FPS, cfg)
    assert out.resultado == CAIDA
    # Leaning into a turn when the video ends is not a fall (the last frame is not down).
    lean = {N - 6 + i: -30.0 for i in range(6)}  # torso ≈ 48°
    out = judge_outcome(seq, _tilted(lean), _main(), None, None, FPS, cfg)
    assert out.resultado != CAIDA


def test_run_traits_passes_the_power_signals(cfg: dict[str, Any], tmp_path: Any) -> None:
    from surfread.coach.traits import run_traits

    agua = np.full(N, 0.05)
    agua[10:21] = 0.5
    power = {"velocidad": np.full(N, 3.0), "agua": agua}
    seq = Sequence(1, "snap", [1], ["snap"], 10, 20, [Phase(1, "giro", 10, 20, 15, "t")])
    res = run_traits(tmp_path, cfg, PhaseResult([seq]), _pose(), None, 1.0, -1.0, FPS,
                     power_sig=power)  # fmt: skip
    assert "giro_con_potencia" in {t.etiqueta for t in res.by_phase[(1, 1)]}
