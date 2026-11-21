"""Turning points (low / high / change of direction) and phases anchored on them."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from surfread.config import load_config
from surfread.maneuvers import ManeuverResult
from surfread.maneuvers.merge import MergedManeuver
from surfread.maneuvers.rules import Maneuver
from surfread.phases import (
    PhaseSignals,
    Sequence,
    detect_phases,
    extend_to_turns,
    group_sequences,
    widen_windows,
)
from surfread.track import MainTrack
from surfread.turns import ALTO, BAJO, GIRO, extremes, find_turns

FPS = 30.0


@pytest.fixture()
def cfg() -> dict[str, Any]:
    return load_config("coach")


def test_extremes_alternate_and_ignore_wobble() -> None:
    t = np.arange(120, dtype=float)
    y = np.cos(2 * np.pi * (t - 30) / 60)  # high at 30, low at 60, high at 90
    y += 0.1 * np.sin(2 * np.pi * t / 7)  # pumping wobble well below the swing
    ex = [e for e in extremes(y, 0.5) if not e[3]]  # the low near the end is provisional
    kinds = [k for _i, k, _s, _p in ex]
    assert kinds == [ALTO, BAJO, ALTO]
    assert [abs(i - c) <= 3 for (i, *_), c in zip(ex, (30, 60, 90), strict=True)] == [1, 1, 1]
    assert extremes(0.2 * np.sin(t / 5), 0.5) == []  # nothing ever swings 0.5


def test_last_extreme_is_provisional_and_edges_are_not_turns() -> None:
    t = np.arange(70, dtype=float)
    y = np.cos(2 * np.pi * (t - 20) / 60)  # high at 20, low at 50, rising to the end
    y[60:] = y[60]  # lands and rides on flat: the low is never confirmed by a rise
    y[55:] = np.minimum(y[55:], y[50])
    ex = extremes(y, 0.5)
    assert [(k, p) for _i, k, _s, p in ex] == [(ALTO, False), (BAJO, True)]
    assert all(0 < i < 69 for i, *_ in ex)


def _main(cx: np.ndarray, cy: np.ndarray, h: float = 50.0, start: int = 0) -> MainTrack:
    n = len(cx)
    size = np.column_stack([np.full(n, h * 0.8), np.full(n, h)])
    center = np.column_stack([cx, cy])
    raw = np.column_stack([cx - 20, cy - h / 2, cx + 20, cy + h / 2])
    crop = np.column_stack([cx, cy, np.full(n, 3 * h)])
    return MainTrack(0, [(1, start, start + n - 1)], start, start + n - 1, raw, np.ones(n),
                     center, size, crop)  # fmt: skip


def test_find_turns_on_a_cutback_track(cfg: dict[str, Any]) -> None:
    """Bottom at 30, goes right and up, turns back (direction change ~55), rebounds
    high at 70, comes down to 100."""
    t = np.arange(130, dtype=float)
    cy = 400 + 60 * np.cos(2 * np.pi * (t - 30) / 80)  # image y grows down: low at 30, high at 70
    cx = 300 + 80 * np.sin(2 * np.pi * (t - 15) / 80)  # rightmost at 35, leftmost at 75
    res = find_turns(_main(cx, cy, start=200), None, cfg, FPS)
    lows, highs, flips = res.of(BAJO), res.of(ALTO), res.of(GIRO)
    assert any(abs(f - 230) <= 3 for f in lows) and any(abs(f - 270) <= 3 for f in highs)
    assert any(abs(f - 235) <= 3 for f in flips)
    assert res.start == 200 and len(res.height) == 130


def _man(*specs: tuple[str, int, int, int]) -> ManeuverResult:
    items = [MergedManeuver(Maneuver(lab, "x", a, p, b), None, lab, "rules_only", "")
             for lab, a, p, b in specs]  # fmt: skip
    return ManeuverResult(0, 10, items, False)


def _sig(n: int, lows: list[int], highs: list[int], flips: list[int]) -> PhaseSignals:
    nan = np.full(n, np.nan)  # no lip, no pose: only the turning points are known
    return PhaseSignals(0, FPS, nan.copy(), np.zeros(n), np.zeros(n), nan.copy(), nan.copy(),
                        lows, highs, flips)  # fmt: skip


def test_cutback_phases_sit_on_the_coach_moments(cfg: dict[str, Any]) -> None:
    sig = _sig(200, lows=[40, 130], highs=[100], flips=[75])
    man = _man(("cutback", 60, 80, 95))
    seq = group_sequences(man, FPS, cfg)[0]
    widen_windows([seq], 0, 199, FPS, cfg)
    extend_to_turns([seq], man, sig, FPS, cfg)
    assert seq.start <= 40 and seq.end >= 130  # reaches the low before and the landing
    detect_phases(seq, man, sig, cfg)
    kf = {p.nombre: (p.keyframe, p.signal) for p in seq.phases}
    assert kf["salida_del_bottom"] == (40, "punto_bajo")
    assert kf["rotacion"] == (75, "cambio_de_direccion")
    assert kf["finalizacion"] == (100, "punto_alto")
    assert kf["transicion"] == (130, "punto_bajo")


def test_snap_and_bottom_turn_use_turns(cfg: dict[str, Any]) -> None:
    sig = _sig(200, lows=[50, 120], highs=[90], flips=[70])
    man = _man(("snap", 75, 88, 100))
    seq = group_sequences(man, FPS, cfg)[0]
    widen_windows([seq], 0, 199, FPS, cfg)
    extend_to_turns([seq], man, sig, FPS, cfg)
    detect_phases(seq, man, sig, cfg)
    kf = {p.nombre: p.keyframe for p in seq.phases}
    assert kf["bottom_turn"] == 50 and kf["giro"] == 90 and kf["recepcion"] == 120
    man2 = _man(("bottom_turn", 40, 52, 65))
    bt = group_sequences(man2, FPS, cfg)[0]
    widen_windows([bt], 0, 199, FPS, cfg)
    detect_phases(bt, man2, sig, cfg)
    kf2 = {p.nombre: (p.keyframe, p.signal) for p in bt.phases}
    assert kf2["arco_en_la_base"][0] == 50
    assert kf2["orientacion_al_labio"] == (70, "cambio_de_direccion")


def test_extension_never_overlaps_neighbours(cfg: dict[str, Any]) -> None:
    sig = _sig(300, lows=[20, 110, 200], highs=[], flips=[])
    man = _man(("snap", 60, 70, 80), ("snap", 130, 140, 150))
    seqs = group_sequences(man, FPS, cfg)
    widen_windows(seqs, 0, 299, FPS, cfg)
    extend_to_turns(seqs, man, sig, FPS, cfg)
    assert seqs[0].end < seqs[1].start
    assert seqs[1].end >= 200  # the landing after the second snap


def test_without_turns_nothing_changes(cfg: dict[str, Any]) -> None:
    sig = _sig(200, [], [], [])
    man = _man(("snap", 60, 70, 80))
    seq = group_sequences(man, FPS, cfg)[0]
    widen_windows([seq], 0, 199, FPS, cfg)
    before = (seq.start, seq.end)
    extend_to_turns([seq], man, sig, FPS, cfg)
    assert (seq.start, seq.end) == before
    assert isinstance(seq, Sequence)
