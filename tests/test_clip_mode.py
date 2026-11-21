"""R1: clip mode (the whole clip is one manoeuvre), C2 norm and the HF evaluation helpers.

Everything synthetic: no third-party footage is needed (or allowed) in the tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from surfread.cli import main
from surfread.coach.traits import norm_for
from surfread.config import load_config
from surfread.eval_hf import (
    NO_TRACK,
    ClipResult,
    confusion,
    is_correct,
    list_clips,
    load_corrections,
    per_class,
    write_confusion,
    write_review_html,
)
from surfread.maneuvers.rules import (
    Maneuver,
    RideSignals,
    clip_maneuver,
    detect_reversal,
    detect_takeoff,
    label_ride,
)

FPS = 30.0


@pytest.fixture()
def rules() -> dict[str, Any]:
    return load_config("rules")


@pytest.fixture()
def ecfg() -> dict[str, Any]:
    return load_config("eval_hf")


def sig(lip: np.ndarray, x: np.ndarray, torso: np.ndarray | None = None,
        hip: np.ndarray | None = None) -> RideSignals:  # fmt: skip
    n = len(lip)
    return RideSignals(
        frames=np.arange(n), fps=FPS, lip=lip, stab_x=x * 100.0, foam=np.full(n, 0.05),
        box_h=100.0, travel_sign=1.0, torso=torso,
        pose_valid=None if torso is None else np.isfinite(torso), face=np.full(n, 0.2),
        hip_height=hip,
    )  # fmt: skip


# --------------------------------------------------------------------------- clip mode (M4)


def test_clip_closes_a_turn_cut_by_the_end_of_the_clip(rules: dict[str, Any]) -> None:
    """A roller clip: up to the lip, turns back down, the clip ends shortly after."""
    n = 60
    lip = np.concatenate([np.linspace(3.0, 0.2, 40), np.linspace(0.2, 0.6, 20)])
    x = np.concatenate([np.linspace(0, 3, 40), np.linspace(3, 3.3, 20)])
    assert not [m for m in label_ride(sig(lip, x), rules) if m.kind == "top"]
    items = label_ride(sig(lip, x), rules, clip=True)
    top = [m for m in items if m.kind == "top"]
    assert len(top) == 1
    m = clip_maneuver(items, sig(lip, x), rules)
    assert (m.start, m.end) == (0, n - 1)  # the whole clip
    assert m.label in ("top_turn", "snap", "re_entry", "turn")
    assert m.reasons[0].startswith("clip mode")


def test_clip_reversal_is_a_cutback(rules: dict[str, Any]) -> None:
    """No lip at all (close framing): with the wave, then back against it."""
    n = 90
    x = np.concatenate([np.linspace(0, 4, 40), np.linspace(4, 2.5, 30), np.linspace(2.5, 3, 20)])
    s = sig(np.full(n, np.nan), x)
    rv = detect_reversal(s, [], rules)
    assert rv is not None and rv.label == "cutback"
    m = clip_maneuver(label_ride(s, rules, clip=True), s, rules)
    assert m.label == "cutback"
    # A ride that starts going backwards has no "with the wave" part first: no cutback.
    back_first = np.concatenate([np.linspace(0, -1.5, 40), np.linspace(-1.5, 3, 50)])
    assert detect_reversal(sig(np.full(n, np.nan), back_first), [], rules) is None


def test_clip_reversal_replaces_a_top_turn(rules: dict[str, Any]) -> None:
    """A top turn seen by the lip zig-zag, but the surfer then travels back for long:
    the sustained horizontal reversal is the cutback (R5)."""
    n = 90
    x = np.concatenate([np.linspace(0, 4, 40), np.linspace(4, 2.5, 30), np.linspace(2.5, 3, 20)])
    s = sig(np.full(n, np.nan), x)
    top = Maneuver("top_turn", "top", 35, 45, 55)
    assert detect_reversal(s, [top], rules) is not None
    rules["clip"]["reversal_overrides"] = []
    assert detect_reversal(s, [top], rules) is None


def test_sam_overrides_only_for_sam_waves(rules: dict[str, Any]) -> None:
    from types import SimpleNamespace

    from surfread.maneuvers import rules_for_wave

    colour = rules_for_wave(rules, SimpleNamespace(sam_share=None))  # type: ignore[arg-type]
    assert colour is rules
    sam = rules_for_wave(rules, SimpleNamespace(sam_share={"face": 1.0}))  # type: ignore[arg-type]
    assert sam["cutback"]["max_foam"] == rules["sam_overrides"]["cutback"]["max_foam"]
    assert sam["cutback"]["min_reverse_s"] == rules["cutback"]["min_reverse_s"]
    assert rules["cutback"]["max_foam"] != sam["cutback"]["max_foam"]  # original untouched


def test_clip_fade_needs_a_takeoff(rules: dict[str, Any]) -> None:
    n = 90
    x = np.concatenate([np.linspace(0, -1.5, 40), np.linspace(-1.5, 3, 50)])
    labels = [m.label for m in label_ride(sig(np.full(n, np.nan), x), rules, clip=True)]
    assert "fade" not in labels


def test_takeoff_is_not_a_crouch_or_an_inverted_body(rules: dict[str, Any]) -> None:
    n = 45
    torso = np.concatenate([np.full(15, 85.0), np.linspace(85, 10, 15), np.full(15, 10.0)])
    lying_hip = np.concatenate([np.full(15, 0.1), np.linspace(0.1, 1.5, 15), np.full(15, 1.5)])
    lip, x = np.full(n, 2.0), np.linspace(0, 2, n)
    assert detect_takeoff(sig(lip, x, torso, lying_hip), rules) is not None
    crouch_hip = np.full(n, 1.0)  # flat torso but hips well above the feet
    assert detect_takeoff(sig(lip, x, torso, crouch_hip), rules) is None
    inverted = torso.copy()
    inverted[:15] = 150.0
    assert detect_takeoff(sig(lip, x, inverted, lying_hip), rules) is None
    late = np.concatenate([np.full(20, 10.0), torso[:25]])  # lying only after standing
    assert detect_takeoff(sig(lip, x, late, lying_hip), rules) is None


def test_clip_forced_and_fallback(rules: dict[str, Any]) -> None:
    s = sig(np.full(30, 2.0), np.linspace(0, 1, 30))
    assert clip_maneuver([], s, rules).label == "other"
    forced = clip_maneuver([], s, rules, forced="cutback")
    assert forced.label == "cutback" and "--maneuver" in forced.reasons[0]
    with pytest.raises(ValueError):
        clip_maneuver([], s, rules, forced="kickflip")
    a = Maneuver("bottom_turn", "bottom", 3, 5, 8)
    b = Maneuver("snap", "top", 12, 14, 18)
    assert clip_maneuver([a, b], s, rules).label == "snap"  # priority, not order


def test_cli_clip_mode_on_fixture(sample_video: Path, tmp_path: Path) -> None:
    out = tmp_path / "c"
    args = ["analyze", str(sample_video), "--out", str(out), "--detector", "blob"]
    assert main([*args, "--mode", "clip", "--maneuver", "cutback"]) == 0
    man = json.loads((out / "maneuvers.json").read_text())
    assert [m["label"] for m in man["maneuvers"]] == ["cutback"]
    phases = json.loads((out / "phases.json").read_text())
    assert len(phases["sequences"]) == 1 and phases["sequences"][0]["maniobra"] == "cutback"
    assert (out / "coach.json").exists() and (out / "index.html").exists()
    assert main([*args, "--maneuver", "cutback"]) == 2  # only with --mode clip


# --------------------------------------------------------------------------- C2 norm


def test_norm_lookup() -> None:
    norms = load_config("norms")
    own = norm_for(norms, "bottom_turn", "compresion", "cadera_min")
    common = norm_for(norms, "snap", "compresion", "cadera_min")
    assert own is not None and common is not None and own != common
    assert all(b < m for b, m in (own, common))
    assert norm_for(norms, "snap", "giro", "cadera_min") is None
    assert norm_for(None, "snap", "compresion", "cadera_min") is None


# --------------------------------------------------------------------------- evaluation


def _r(clase: str, pred: str, cands: list[str] | None = None) -> ClipResult:
    return ClipResult("test", clase, f"test/{clase}/{pred}.mp4", pred, cands or [],
                      pose_cov=0.8, track_cov=1.0, frame="clips/x/review.jpg")  # fmt: skip


def test_eval_scoring(ecfg: dict[str, Any]) -> None:
    assert is_correct("roller", "top_turn", ecfg) and not is_correct(
        "roller", "top_turn", ecfg, strict=True
    )
    assert is_correct("roller", "re_entry", ecfg, strict=True)
    assert is_correct("cutback-frontside", "roundhouse_cutback", ecfg)
    assert not is_correct("take-off", "cutback", ecfg)
    res = [
        _r("roller", "re_entry"),
        _r("roller", "top_turn"),
        _r("roller", "turn", ["snap", "top_turn"]),
        _r("take-off", NO_TRACK),
    ]
    rows, cols, counts = confusion(res)
    assert rows == ["roller", "take-off"] and counts[("roller", "top_turn")] == 1
    assert set(cols) == {"re_entry", "top_turn", "turn", NO_TRACK}
    by = {r["clase"]: r for r in per_class(res, ecfg)}
    assert by["roller"]["acierto_estricto"] == pytest.approx(1 / 3)
    assert by["roller"]["acierto_amplio"] == pytest.approx(2 / 3)
    assert by["roller"]["acierto_amplio_con_dudas"] == pytest.approx(1.0)
    assert by["take-off"]["sin_surfista"] == 1.0
    assert by["TOTAL"]["n"] == 4


def test_eval_outputs(tmp_path: Path, ecfg: dict[str, Any]) -> None:
    root = tmp_path / "ds"
    for split, cls in (("test", "roller"), ("test", "take-off"), ("train", "roller")):
        (root / split / cls).mkdir(parents=True)
        (root / split / cls / "a.mp4").write_bytes(b"")
    assert [c for _s, c, _p in list_clips(root, ["test"])] == ["roller", "take-off"]
    res = [_r("roller", "re_entry"), _r("roller", "cutback"), _r("take-off", "other")]
    write_confusion(tmp_path, res, ecfg)
    assert (tmp_path / "confusion.png").stat().st_size > 0
    with (tmp_path / "confusion.csv").open() as fh:
        assert next(csv.reader(fh))[0].startswith("clase")
    page = tmp_path / "revisar.html"
    n = write_review_html(page, res, ecfg, root, {})
    html = page.read_text()
    assert n == 2 and html.count('class="card"') == 2  # only the disagreements
    assert "correcciones.csv" in html and 'src="ds/test/roller/cutback.mp4"' in html
    corr = tmp_path / "c.csv"
    corr.write_text(
        "clip,clase_dataset,veredicto,clase_correcta,pred_surfread\n"
        "test/roller/cutback.mp4,roller,etiqueta_mal,cutback-frontside,cutback\n"
    )
    loaded = load_corrections(corr)
    assert loaded["test/roller/cutback.mp4"]["clase_correcta"] == "cutback-frontside"
    write_review_html(page, res, ecfg, root, loaded)
    assert "cutback-frontside" in page.read_text()


def test_build_norms_from_waves(sample_video: Path, tmp_path: Path) -> None:
    from surfread.coach.norms import build, collect

    out = tmp_path / "w"
    assert main(["analyze", str(sample_video), "--out", str(out), "--detector", "blob"]) == 0
    values = collect([out] * 6, ["compresion", "bottom_turn", "giro"], 5)
    assert values and all(len(v) == 6 for v in values.values())
    norms = build(values, load_config("coach"))
    assert norms["fuente"] == "olas de referencia"
    # Identical waves: no spread, so bueno == malo and no usable entry is written.
    assert norms["maniobras"] == {} and norms["comun"] == {}
    spread = {k: [v[0] * f for f in (0.8, 0.9, 1.0, 1.1, 1.2, 1.3)] for k, v in values.items()}
    built = build(spread, load_config("coach"))
    for ph, entry in built["comun"].items():
        e = entry["cadera_min"]
        assert e["bueno"] < e["malo"]
        assert e["n"] == sum(len(v) for (_m, p), v in spread.items() if p == ph)


def _box(aspect: np.ndarray) -> RideSignals:
    """A clip seen only through the surfer's box (no pose: a small, flat, lying surfer)."""
    n = len(aspect)
    s = sig(np.full(n, np.nan), np.linspace(0, 1, n))
    s.box_aspect = aspect
    return s


def test_takeoff_is_lying_first_then_standing(rules: dict[str, Any]) -> None:
    """User definition: the clip STARTS lying and at some point the surfer stands up."""
    lie, rise, stand = np.full(20, 2.2), np.linspace(2.2, 0.8, 15), np.full(20, 0.8)
    m = detect_takeoff(_box(np.concatenate([lie, rise, stand])), rules)
    assert m is not None and m.label == "take_off" and "starts lying" in m.reasons[0]
    s = _box(np.concatenate([lie, rise, stand]))
    assert clip_maneuver(label_ride(s, rules, clip=True), s, rules).label == "take_off"


def test_standing_then_lying_then_standing_is_not_a_takeoff(rules: dict[str, Any]) -> None:
    """Starts standing, lies down on the board, stands up again → other, not take-off."""
    aspect = np.concatenate([np.full(20, 0.8), np.full(20, 2.2), np.full(20, 0.8)])
    assert detect_takeoff(_box(aspect), rules) is None
    s = _box(aspect)
    assert clip_maneuver(label_ride(s, rules, clip=True), s, rules).label != "take_off"


def test_takeoff_needs_to_stand_up(rules: dict[str, Any]) -> None:
    assert detect_takeoff(_box(np.full(60, 2.2)), rules) is None  # only paddling
    blip = np.concatenate([np.full(20, 2.2), np.full(3, 0.8), np.full(37, 2.2)])
    assert detect_takeoff(_box(blip), rules) is None  # one-frame "stand" is a glitch
