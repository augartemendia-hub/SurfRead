from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from surfread.cli import main
from surfread.config import load_config
from surfread.maneuvers import ManeuverResult
from surfread.maneuvers.merge import MergedManeuver
from surfread.maneuvers.rules import Maneuver
from surfread.phases import (
    PhaseSignals,
    Sequence,
    detect_phases,
    group_sequences,
    widen_windows,
)


@pytest.fixture()
def cfg() -> dict[str, Any]:
    return load_config("coach")


def _man(*specs: tuple[str, int, int, int]) -> ManeuverResult:
    items = [MergedManeuver(Maneuver(lab, "x", a, p, b), None, lab, "rules_only", "")
             for lab, a, p, b in specs]  # fmt: skip
    return ManeuverResult(0, 10, items, False)


def test_grouping_merges_bottom_turn_into_next_top_manoeuvre(cfg: dict[str, Any]) -> None:
    man = _man(("bottom_turn", 0, 10, 20), ("top_turn", 40, 55, 70),
               ("bottom_turn", 200, 210, 220), ("snap", 400, 410, 420))  # fmt: skip
    seqs = group_sequences(man, 30.0, cfg)
    assert [(s.maniobra, s.m4_items) for s in seqs] == [
        ("reentry", [1, 2]),  # top_turn maps to reentry
        ("bottom_turn", [3]),  # the snap is 6 s later: not the same sequence
        ("snap", [4]),
    ]
    assert (seqs[0].start, seqs[0].end) == (0, 70)


def test_widen_windows_never_overlap(cfg: dict[str, Any]) -> None:
    seqs = [Sequence(1, "otra", [1], ["turn"], 30, 50), Sequence(2, "otra", [2], ["turn"], 56, 80)]
    widen_windows(seqs, 0, 100, 30.0, cfg)
    assert seqs[0].start == 6 and seqs[0].end < seqs[1].start
    assert seqs[1].end == 98


def _signals(
    n: int, lip: np.ndarray, hip: np.ndarray, torso: np.ndarray, start: int = 0
) -> PhaseSignals:
    up = -np.gradient(lip) * 30.0
    return PhaseSignals(start, 30.0, lip, up, np.full(n, 1.0), hip, torso)


def _snap_ride(n: int = 90) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.arange(n, dtype=float)
    lip = 1.4 + 1.4 * np.cos(2 * np.pi * (t - 20) / 60)  # bottom at 20, top at 50, bottom at 80
    hip = 1.4 - 0.6 * np.exp(-0.5 * ((t - 17) / 4) ** 2)  # crouch just before the bottom
    torso = 20 + 120 * np.exp(-0.5 * ((t - 52) / 4) ** 2)  # big lean at the lip
    return lip, hip, torso


def _check_order(seq: Sequence) -> None:
    keys = [p.keyframe for p in seq.phases]
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    for p in seq.phases:
        assert seq.start <= p.start <= p.keyframe <= p.end <= seq.end
    starts = [p.start for p in seq.phases]
    assert starts[0] == seq.start and seq.phases[-1].end == seq.end


def test_snap_phases_follow_their_signals(cfg: dict[str, Any]) -> None:
    lip, hip, torso = _snap_ride()
    sig = _signals(90, lip, hip, torso, start=100)
    man = _man(("bottom_turn", 112, 120, 128), ("snap", 140, 150, 160))
    seq = group_sequences(man, 30.0, cfg)[0]
    widen_windows([seq], 100, 189, 30.0, cfg)
    detect_phases(seq, man, sig, cfg)
    assert [p.nombre for p in seq.phases] == cfg["phases"]["snap"]
    _check_order(seq)
    kf = {p.nombre: p.keyframe - 100 for p in seq.phases}
    assert abs(kf["compresion"] - 17) <= 1
    assert kf["bottom_turn"] == 20
    assert 20 < kf["subida_al_labio"] < kf["giro"]
    assert abs(kf["giro"] - 52) <= 1
    assert kf["recepcion"] > kf["giro"]
    assert not any(p.fallback for p in seq.phases)


def test_snap_without_pose_falls_back_but_keeps_order(cfg: dict[str, Any]) -> None:
    lip, _hip, _torso = _snap_ride()
    nan = np.full(90, np.nan)
    sig = _signals(90, lip, nan, nan)
    man = _man(("bottom_turn", 12, 20, 28), ("snap", 40, 50, 60))
    seq = group_sequences(man, 30.0, cfg)[0]
    widen_windows([seq], 0, 89, 30.0, cfg)
    detect_phases(seq, man, sig, cfg)
    _check_order(seq)
    by_name = {p.nombre: p for p in seq.phases}
    assert by_name["compresion"].fallback
    assert by_name["giro"].keyframe == 50  # falls back to the manoeuvre's peak


def test_bottom_turn_pumping(cfg: dict[str, Any]) -> None:
    n = 100
    t = np.arange(n, dtype=float)
    lip = np.where(
        t < 45,
        1.5 + 0.3 * np.sin(2 * np.pi * t / 15),
        1.5 + 1.2 * np.exp(-0.5 * ((t - 60) / 6) ** 2),
    )
    hip = 1.4 - 0.5 * np.exp(-0.5 * ((t - 57) / 3) ** 2)
    sig = _signals(n, lip, hip, np.full(n, 20.0))
    man = _man(("bottom_turn", 50, 60, 70))
    seq = group_sequences(man, 30.0, cfg)[0]
    seq.start, seq.end = 0, 99
    detect_phases(seq, man, sig, cfg)
    assert [p.nombre for p in seq.phases] == cfg["phases"]["bottom_turn"]
    assert seq.phases[0].extra["bombeos"] >= 2
    _check_order(seq)
    flat = _signals(n, np.where(t < 45, 1.5, lip), hip, np.full(n, 20.0))
    seq2 = group_sequences(man, 30.0, cfg)[0]
    seq2.start, seq2.end = 0, 99
    detect_phases(seq2, man, flat, cfg)
    assert seq2.omitted == ["bombeo"] and seq2.phases[0].nombre == "compresion"


@pytest.mark.parametrize("label", ["cutback", "aerial", "floater"])
def test_other_manoeuvres_keep_order(cfg: dict[str, Any], label: str) -> None:
    lip, hip, torso = _snap_ride()
    sig = _signals(90, lip, hip, torso)
    sig.along[45:55] = -1.0  # travelling back for the cutback
    man = _man((label, 40, 50, 60))
    seq = group_sequences(man, 30.0, cfg)[0]
    widen_windows([seq], 0, 89, 30.0, cfg)
    detect_phases(seq, man, sig, cfg)
    assert [p.nombre for p in seq.phases] == cfg["phases"][seq.maniobra]
    _check_order(seq)


def test_phases_on_synthetic_clip(sample_video: Path, tmp_path: Path, cfg: dict[str, Any]) -> None:
    out = tmp_path / "r"
    assert main(["analyze", str(sample_video), "--out", str(out), "--detector", "blob"]) == 0
    data = json.loads((out / "phases.json").read_text())
    seqs = data["sequences"]
    assert seqs[0]["maniobra"] in ("reentry", "snap", "aereo") and len(seqs[0]["m4_items"]) == 2
    assert [p["nombre"] for p in seqs[0]["phases"]] == cfg["phases"][seqs[0]["maniobra"]]
    for s in seqs:
        keys = [p["keyframe"] for p in s["phases"]]
        assert keys == sorted(keys)
        assert all(s["start_frame"] <= k <= s["end_frame"] for k in keys)
    assert (out / "debug" / "phases_signals.png").is_file()
    assert len(list((out / "debug").glob("phases_0*.png"))) == len(seqs)
