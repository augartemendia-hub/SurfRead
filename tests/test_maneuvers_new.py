"""M4b: rule-only manoeuvres with status `nueva` in config/knowledge/maniobras.yaml.

Every pair listed under `distinguir_de` has a synthetic case below where the two
labels must come out different (or be flagged as ambiguous for review)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from surfread.config import REPO_ROOT, load_config
from surfread.maneuvers.rules import (
    LABELS,
    Maneuver,
    RideSignals,
    detect_fade,
    detect_pumping,
    detect_takeoff,
    detect_wipeout,
    label_ride,
    label_turn,
    mark_closeout,
)

FPS = 30.0


@pytest.fixture()
def cfg() -> dict[str, Any]:
    return load_config("rules")


def turn(kind: str, **feats: float) -> Maneuver:
    """A measured turn (features as segment_turns writes them)."""
    base = {
        "t_start": 0.0, "t_peak": 0.5, "t_end": 1.0, "duration_s": 1.0, "core_s": 0.6,
        "lip_at_peak": 0.0, "lip_min": 0.0, "heading_in_deg": 30.0, "heading_out_deg": -70.0,
        "attack_deg": 30.0, "turn_angle_deg": 130.0, "peak_rate_deg_s": 200.0, "reverse_s": 0.0,
        "foam": 0.05, "foam_start": 0.05, "foam_end": 0.05, "rebound_s": float("nan"),
        "face": 0.2, "along_speed": 1.0,
    }  # fmt: skip
    base.update(feats)
    return Maneuver("turn", kind, 0, 5, 10, base)


def ride(lip: np.ndarray, along_x: np.ndarray, torso: np.ndarray | None = None,
         foam: np.ndarray | None = None) -> RideSignals:  # fmt: skip
    """Signals from a synthetic trajectory: lip distance and compensated x (box heights)."""
    n = len(lip)
    return RideSignals(
        frames=np.arange(n), fps=FPS, lip=lip, stab_x=along_x * 100.0,
        foam=foam if foam is not None else np.full(n, 0.05), box_h=100.0, travel_sign=1.0,
        torso=torso, pose_valid=None if torso is None else np.isfinite(torso),
        face=np.full(n, 0.2),
    )  # fmt: skip


# --------------------------------------------------------------------- pairs of distinguir_de


def case_take_off_vs_fade(cfg: dict[str, Any]) -> None:
    n = 90
    torso = np.r_[np.full(10, 85.0), np.linspace(85, 10, 10), np.full(n - 20, 10.0)]
    x_takeoff = np.linspace(0, 6, n)  # with the wave all the time
    s = ride(np.full(n, 1.5), x_takeoff, torso)
    assert detect_takeoff(s, cfg) is not None and detect_fade(s, 19, cfg) is None
    t = np.arange(n) / FPS  # same take-off, then heads back against the wave and turns
    x_fade = np.where(t < 0.7, 0.0, np.where(t < 1.4, -(t - 0.7) * 1.2, -0.84 + (t - 1.4) * 1.5))
    s2 = ride(np.full(n, 1.5), x_fade, torso)
    fade = detect_fade(s2, 19, cfg)
    assert fade is not None and fade.label == "fade"


def case_fade_vs_cutback(cfg: dict[str, Any]) -> None:
    n = 240
    t = np.arange(n) / FPS
    # Reversal 5 s into the ride (mid-wave): not a fade.
    x = np.where(t < 5, t * 1.5, np.where(t < 6, 7.5 - (t - 5) * 1.2, 6.3 + (t - 6) * 1.5))
    assert detect_fade(ride(np.full(n, 1.5), x), None, cfg) is None
    m = label_turn(turn("top", lip_at_peak=0.4, reverse_s=0.8), cfg)
    assert m.label == "cutback"


def case_bombeo_vs_bottom_turn(cfg: dict[str, Any]) -> None:
    n = 120
    t = np.arange(n) / FPS
    lip = 1.4 + 0.25 * np.sin(2 * np.pi * t / 0.8)  # quick small swings
    s = ride(lip, t * 1.2)
    pumps = detect_pumping(s, [], cfg)
    assert pumps and pumps[0].label == "bombeo" and pumps[0].features["pumps"] >= 2
    assert all(m.label != "bottom_turn" for m in label_ride(s, cfg))
    deep = 1.4 + 1.4 * np.sin(2 * np.pi * t / 2.0)  # one deep arc to the base: a turn
    assert "bottom_turn" in [m.label for m in label_ride(ride(deep, t * 0.3), cfg)]
    assert not detect_pumping(ride(deep, t * 0.3), [], cfg)


def case_bottom_turn_vs_carve(cfg: dict[str, Any]) -> None:
    assert label_turn(turn("bottom", lip_at_peak=2.5), cfg).label == "bottom_turn"
    assert label_turn(turn("bottom", lip_at_peak=0.9), cfg).label == "carve"  # open face


def case_top_turn_vs_snap(cfg: dict[str, Any]) -> None:
    assert label_turn(turn("top", lip_at_peak=0.2), cfg).label == "top_turn"
    assert label_turn(turn("top", lip_at_peak=0.2, peak_rate_deg_s=950.0), cfg).label == "snap"
    doubt = label_turn(turn("top", lip_at_peak=0.2, peak_rate_deg_s=620.0), cfg)
    assert doubt.label == "turn" and doubt.candidates == ["snap", "top_turn"]


def case_top_turn_vs_re_entry(cfg: dict[str, Any]) -> None:
    below = turn("top", lip_at_peak=0.2, lip_min=0.1, attack_deg=70.0)
    assert label_turn(below, cfg).label == "top_turn"  # turns under the lip
    above = turn("top", lip_at_peak=-0.4, lip_min=-0.5, attack_deg=70.0)
    assert label_turn(above, cfg).label == "re_entry"


def case_top_turn_vs_cutback(cfg: dict[str, Any]) -> None:
    assert label_turn(turn("top", lip_at_peak=0.3), cfg).label == "top_turn"
    assert label_turn(turn("top", lip_at_peak=0.3, reverse_s=0.8), cfg).label == "cutback"


def case_re_entry_vs_aerial(cfg: dict[str, Any]) -> None:
    assert label_turn(turn("top", lip_min=-0.5, attack_deg=70.0), cfg).label == "re_entry"
    assert label_turn(turn("top", lip_min=-1.6, attack_deg=70.0), cfg).label == "aerial"
    doubt = label_turn(turn("top", lip_min=-0.9, attack_deg=70.0), cfg)
    assert doubt.label == "turn" and doubt.candidates == ["aerial", "re_entry"]


def case_re_entry_vs_floater(cfg: dict[str, Any]) -> None:
    up_down = turn("top", lip_at_peak=-0.4, lip_min=-0.5, attack_deg=75.0, along_speed=0.2)
    assert label_turn(up_down, cfg).label == "re_entry"
    across = turn("top", lip_at_peak=-0.2, lip_min=-0.3, attack_deg=20.0, foam=0.4, along_speed=1.6)
    assert label_turn(across, cfg).label == "floater"


def case_cutback_vs_roundhouse(cfg: dict[str, Any]) -> None:
    plain = turn("top", lip_at_peak=0.4, reverse_s=0.8, foam_end=0.05)
    assert label_turn(plain, cfg).label == "cutback"
    rh = turn("top", lip_at_peak=0.4, reverse_s=0.8, foam_end=0.4, rebound_s=0.5)
    assert label_turn(rh, cfg).label == "roundhouse_cutback"
    no_rebound = turn("top", lip_at_peak=0.4, reverse_s=0.8, foam_end=0.4)
    assert label_turn(no_rebound, cfg).label == "cutback"


def case_carve_vs_cutback(cfg: dict[str, Any]) -> None:
    wide = turn("top", lip_at_peak=1.5, duration_s=1.0, peak_rate_deg_s=200.0)
    assert label_turn(wide, cfg).label == "carve"
    assert label_turn(turn("top", lip_at_peak=1.5, reverse_s=0.8), cfg).label == "cutback"
    doubt = label_turn(turn("top", lip_at_peak=1.5, reverse_s=0.35), cfg)
    assert doubt.label == "turn" and doubt.candidates == ["carve", "cutback"]


PAIRS = {
    frozenset({"take_off", "fade"}): case_take_off_vs_fade,
    frozenset({"fade", "cutback"}): case_fade_vs_cutback,
    frozenset({"bombeo", "bottom_turn"}): case_bombeo_vs_bottom_turn,
    frozenset({"bottom_turn", "carve"}): case_bottom_turn_vs_carve,
    frozenset({"top_turn", "snap"}): case_top_turn_vs_snap,
    frozenset({"top_turn", "re_entry"}): case_top_turn_vs_re_entry,
    frozenset({"top_turn", "cutback"}): case_top_turn_vs_cutback,
    frozenset({"re_entry", "aerial"}): case_re_entry_vs_aerial,
    frozenset({"re_entry", "floater"}): case_re_entry_vs_floater,
    frozenset({"cutback", "roundhouse_cutback"}): case_cutback_vs_roundhouse,
    frozenset({"carve", "cutback"}): case_carve_vs_cutback,
}


def knowledge_pairs() -> set[frozenset[str]]:
    import yaml

    data = yaml.safe_load((REPO_ROOT / "config/knowledge/maniobras.yaml").read_text("utf-8"))
    out = set()
    for name, m in data["maniobras"].items():
        for other in (m or {}).get("distinguir_de", {}) or {}:
            out.add(frozenset({name, other}))
    return out


def test_every_distinguir_de_pair_has_a_case() -> None:
    missing = knowledge_pairs() - set(PAIRS)
    assert not missing, f"pairs without a synthetic test: {sorted(map(sorted, missing))}"


@pytest.mark.parametrize("pair", sorted(PAIRS, key=sorted), ids=lambda p: "_vs_".join(sorted(p)))
def test_pair(cfg: dict[str, Any], pair: frozenset[str]) -> None:
    PAIRS[pair](cfg)


# --------------------------------------------------------------------- other `nueva` manoeuvres


def test_new_labels_are_known() -> None:
    import yaml

    data = yaml.safe_load((REPO_ROOT / "config/knowledge/maniobras.yaml").read_text("utf-8"))
    for name, m in data["maniobras"].items():
        if m.get("estado") == "nueva" and name != "layback":  # layback is an attribute
            assert name in LABELS


def test_closeout_re_entry(cfg: dict[str, Any]) -> None:
    s = ride(np.full(60, 1.0), np.linspace(0, 3, 60))
    last = turn("top", lip_min=-0.5, attack_deg=70.0, foam_end=0.5)
    last = label_turn(last, cfg)
    last.start, last.end = 40, 55
    mark_closeout([last], s, cfg)
    assert last.label == "closeout_re_entry"
    early = label_turn(turn("top", lip_min=-0.5, attack_deg=70.0, foam_end=0.5), cfg)
    early.start, early.end = 5, 15  # far from the end of the ride
    mark_closeout([early], s, cfg)
    assert early.label == "re_entry"


def test_layback_attribute(cfg: dict[str, Any]) -> None:
    laid = label_turn(turn("top", lip_at_peak=0.2, peak_rate_deg_s=950.0, lean_back_max=0.8), cfg)
    assert laid.label == "snap" and laid.attrs == ["layback"]
    upright = label_turn(
        turn("top", lip_at_peak=0.2, peak_rate_deg_s=950.0, lean_back_max=0.1), cfg
    )
    assert upright.attrs == []


def test_wipeout(cfg: dict[str, Any]) -> None:
    n = 60
    standing = np.full(n, 15.0)
    assert detect_wipeout(ride(np.full(n, 1.0), np.linspace(0, 3, n), standing), cfg) is None
    falls = standing.copy()
    falls[-20:] = np.nan  # pose lost at the end
    m = detect_wipeout(ride(np.full(n, 1.0), np.linspace(0, 3, n), falls), cfg)
    assert m is not None and m.label == "caida"


def test_layback_needs_a_sustained_lean() -> None:
    from surfread.maneuvers.rules import _sustained_max

    spike = np.array([0.1, 0.1, 1.0, 0.1, 0.1, 0.1])
    held = np.array([0.1, 0.8, 0.9, 0.85, 0.7, 0.1])
    assert _sustained_max(spike, 3) < 0.6
    assert _sustained_max(held, 3) >= 0.6
    assert np.isnan(_sustained_max(np.array([np.nan, 0.9, np.nan]), 2))


def test_zigzag_closes_the_last_turn_at_the_end_of_a_clip() -> None:
    from surfread.maneuvers.rules import zigzag

    climb = np.array([3.4, 2.8, 2.1, 1.4, 0.8, 0.4, 0.45, 0.6, 0.7])  # up to the lip, clip ends
    assert zigzag(climb, 0.8) == []
    assert zigzag(climb, 0.8, end_swing=0.25) == [(5, "min")]
    assert zigzag(climb, 0.8, end_swing=0.5) == []
