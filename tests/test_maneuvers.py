from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from surfread.cli import main
from surfread.config import load_config
from surfread.maneuvers import run_maneuvers
from surfread.maneuvers.merge import MergedManeuver, merge_labels, update_review_queue
from surfread.maneuvers.rules import (
    Maneuver,
    RideSignals,
    detect_takeoff,
    face_position,
    label_ride,
    label_turn,
    zigzag,
)
from surfread.maneuvers.vlm import AnthropicVlm, VlmLabel, make_vlm, parse_answer
from surfread.track import BlobBackend, run_tracking
from surfread.video import probe
from surfread.wave import run_wave


@pytest.fixture()
def rules() -> dict[str, Any]:
    return load_config("rules")


@pytest.fixture()
def vcfg() -> dict[str, Any]:
    return load_config("vlm")


def test_zigzag() -> None:
    x = np.array([2.0, 2.5, 2.8, 2.0, 1.0, 0.0, -0.4, 0.3, 1.5, 2.6, 2.7, 2.0, 1.0])
    assert zigzag(x, 0.8) == [(2, "max"), (6, "min"), (10, "max")]
    assert zigzag(np.array([1.0, 1.1, 1.2]), 0.8) == []
    # The first sample is never a turning point.
    assert zigzag(np.array([3.0, 2.0, 1.0, 2.5]), 0.8) == [(2, "min")]


def _turn(kind: str, **feats: float) -> Maneuver:
    base = {
        "t_start": 0.0, "t_peak": 0.5, "t_end": 1.0, "duration_s": 1.0, "core_s": 0.6,
        "lip_at_peak": 0.0, "lip_min": 0.0, "heading_in_deg": 60.0, "heading_out_deg": -70.0,
        "turn_angle_deg": 130.0, "peak_rate_deg_s": 200.0, "reverse_s": 0.0, "foam": 0.05,
        "along_speed": 1.0,
    }  # fmt: skip
    base.update(feats)
    return Maneuver("turn", kind, 0, 5, 10, base)


@pytest.mark.parametrize(("kind", "feats", "label"), [
    ("bottom", {"lip_at_peak": 2.5}, "bottom_turn"),
    ("bottom", {"lip_at_peak": 0.5, "peak_rate_deg_s": 700.0, "duration_s": 0.3}, "turn"),
    ("top", {"lip_at_peak": -0.2}, "top_turn"),
    ("top", {"lip_at_peak": -0.2, "peak_rate_deg_s": 900.0}, "snap"),
    ("top", {"lip_at_peak": -0.2, "core_s": 0.3}, "snap"),
    ("top", {"lip_at_peak": 0.3, "reverse_s": 0.8, "foam": 0.02}, "cutback"),
    ("top", {"lip_at_peak": 0.3, "reverse_s": 0.8, "foam": 0.3}, "top_turn"),
    # Travels back towards the foam long after the turn core: cutback, even in foam.
    ("top", {"lip_at_peak": 0.3, "reverse_s": 0.3, "foam": 0.3, "reverse_after_s": 1.2},
     "cutback"),
    ("top", {"lip_at_peak": -0.2, "core_s": 0.3, "reverse_after_s": 0.2}, "snap"),
    ("top", {"lip_at_peak": -0.1, "foam": 0.4, "along_speed": 1.5}, "floater"),
    ("top", {"lip_at_peak": -1.2, "lip_min": -1.5}, "aerial"),
    ("top", {"lip_at_peak": -1.2, "lip_min": -1.5, "face": 0.1}, "aerial"),
    ("top", {"lip_at_peak": -1.2, "lip_min": -1.5, "face": 0.0}, "turn"),  # in whitewater
    ("top", {"lip_at_peak": 2.0, "peak_rate_deg_s": 700.0, "duration_s": 0.3}, "turn"),
    ("top", {"lip_at_peak": 0.0, "turn_angle_deg": 40.0}, "turn"),
])  # fmt: skip
def test_label_turn(rules: dict[str, Any], kind: str, feats: dict[str, float], label: str) -> None:
    m = label_turn(_turn(kind, **feats), rules)
    assert m.label == label
    assert m.reasons  # every decision is explained


def _sine_ride(n: int = 120, fps: float = 30.0, torso: np.ndarray | None = None) -> RideSignals:
    t = np.arange(n) / fps
    lip = 1.4 - 1.6 * np.sin(2 * np.pi * t / 2.0)  # bottom (3.0) ↔ lip (-0.2), period 2 s
    stab_x = 500.0 - 2.0 * np.arange(n)  # steady travel image-left (0.6 box heights/s)
    return RideSignals(np.arange(n), fps, lip, stab_x, np.full(n, 0.05), 100.0, -1.0, torso)


def test_label_ride_on_sine(rules: dict[str, Any]) -> None:
    labels = [m.label for m in label_ride(_sine_ride(), rules)]
    # Snap or top turn depends on whether the surfer stalls in the turn (stall rule).
    assert labels[0] in ("snap", "top_turn") and labels[2] in ("snap", "top_turn")
    assert labels[1] == "bottom_turn"
    for m in label_ride(_sine_ride(), rules):
        assert 3 <= len(m.key_frames) <= 5 and m.peak in m.key_frames
        assert m.start <= m.peak <= m.end


def test_takeoff(rules: dict[str, Any]) -> None:
    n = 60
    torso = np.concatenate([np.full(15, 85.0), np.linspace(85, 10, 15), np.full(n - 30, 10.0)])
    m = detect_takeoff(_sine_ride(n, torso=torso), rules)
    assert m is not None and m.label == "take_off"
    assert detect_takeoff(_sine_ride(n, torso=np.full(n, 10.0)), rules) is None


def _vl(label: str, conf: float = 0.9) -> VlmLabel:
    return VlmLabel(label, conf, "because", "test-model")


def test_merge(vcfg: dict[str, Any]) -> None:
    m = Maneuver("bottom_turn", "bottom", 0, 5, 10)
    assert merge_labels(m, _vl("bottom_turn"), vcfg).status == "accepted"
    assert merge_labels(m, None, vcfg).status == "rules_only"
    assert merge_labels(m, _vl("cutback"), vcfg).status == "needs_review"
    assert merge_labels(m, _vl("bottom_turn", 0.3), vcfg).status == "needs_review"
    top = Maneuver("top_turn", "top", 0, 5, 10)
    fam = merge_labels(top, _vl("snap"), vcfg)
    assert fam.status == "accepted" and fam.label == "snap"
    unk = Maneuver("turn", "top", 0, 5, 10)
    assert merge_labels(unk, _vl("snap"), vcfg).status == "needs_review"


def test_review_queue(tmp_path: Path, vcfg: dict[str, Any]) -> None:
    q = tmp_path / "queue.jsonl"
    other = {"video": "other.mp4", "start_frame": 1, "end_frame": 2, "human_label": "cutback"}
    q.write_text(json.dumps(other) + "\n")
    m = Maneuver("bottom_turn", "bottom", 10, 15, 20)
    bad = merge_labels(m, _vl("cutback"), vcfg)
    good = merge_labels(Maneuver("snap", "top", 30, 35, 40), _vl("snap"), vcfg)
    assert update_review_queue(q, Path("ride.mp4"), [bad, good]) == 1
    lines = [json.loads(x) for x in q.read_text().splitlines()]
    assert len(lines) == 2 and lines[0]["video"] == "other.mp4"
    assert lines[1]["rule_label"] == "bottom_turn" and lines[1]["vlm_label"] == "cutback"
    # A human label survives a re-run for the same segment.
    lines[1]["human_label"] = "bottom_turn"
    q.write_text("".join(json.dumps(x) + "\n" for x in lines))
    update_review_queue(q, Path("ride.mp4"), [bad])
    again = [json.loads(x) for x in q.read_text().splitlines()]
    assert again[1]["human_label"] == "bottom_turn"


def test_parse_answer() -> None:
    a = parse_answer('{"label": "snap", "confidence": 1.4, "reason": "spray"}', "m")
    assert (a.label, a.confidence) == ("snap", 1.0)
    assert (
        parse_answer('{"label": "kickflip", "confidence": 0.5, "reason": ""}', "m").label == "other"
    )


def test_make_vlm_modes(vcfg: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert make_vlm(vcfg, "off") is None
    assert make_vlm(vcfg, "auto") is None  # no key → never sends frames
    with pytest.raises(ValueError):
        make_vlm(vcfg, "maybe")


class _FakeMessages:
    def __init__(self, answer: str, stop: str = "end_turn") -> None:
        self.answer, self.stop = answer, stop
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(
            stop_reason=self.stop,
            model=kwargs["model"],
            content=[SimpleNamespace(type="text", text=self.answer)],
        )


def _fake_vlm(
    vcfg: dict[str, Any], monkeypatch: pytest.MonkeyPatch, msgs: _FakeMessages
) -> AnthropicVlm:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    monkeypatch.setenv("SURFREAD_VLM_MODEL", "claude-test-model")
    vlm = AnthropicVlm(vcfg)
    vlm.client = SimpleNamespace(beta=SimpleNamespace(messages=msgs), messages=msgs)
    return vlm


def test_anthropic_vlm_request(vcfg: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    msgs = _FakeMessages('{"label": "bottom_turn", "confidence": 0.8, "reason": "low on the face"}')
    vlm = _fake_vlm(vcfg, monkeypatch, msgs)
    out = vlm.label(
        [b"\xff\xd8jpeg1", b"\xff\xd8jpeg2", b"\xff\xd8jpeg3"], "the wave is a right-hander."
    )
    assert out == VlmLabel("bottom_turn", 0.8, "low on the face", "claude-test-model")
    call = msgs.calls[0]
    assert call["model"] == "claude-test-model"
    assert call["output_config"]["format"]["type"] == "json_schema"
    images = [b for b in call["messages"][0]["content"] if b["type"] == "image"]
    assert len(images) == 3
    assert call["fallbacks"] == "default"
    refused = _fake_vlm(vcfg, monkeypatch, _FakeMessages("", stop="refusal"))
    assert refused.label([b"x"], "").label == "other"  # type: ignore[union-attr]


class _ConstVlm:
    name = "const"

    def __init__(self, label: str) -> None:
        self.answer = label
        self.seen: list[int] = []

    def label(self, images: list[bytes], context: str) -> VlmLabel:
        self.seen.append(len(images))
        return _vl(self.answer)


def test_run_maneuvers_on_fixture(sample_video: Path, tmp_path: Path, vcfg: dict[str, Any]) -> None:
    info = probe(sample_video)
    tcfg = load_config("tracking")
    tr = run_tracking(info, tmp_path, tcfg, BlobBackend(tcfg))
    assert tr.main is not None
    wave = run_wave(info, tmp_path, load_config("wave"), tr.main)
    vlm = _ConstVlm("bottom_turn")
    queue = tmp_path / "queue.jsonl"
    res = run_maneuvers(info, tmp_path, load_config("rules"), vcfg, tr.main, wave, None, vlm, queue)
    labels = [it.rule.label for it in res.items]
    assert labels[0] == labels[2] == "bottom_turn" and labels[1] in ("top_turn", "snap", "aerial")
    assert len(labels) == 3
    assert [it.status for it in res.items] == ["accepted", "needs_review", "accepted"]
    assert all(3 <= n <= 5 for n in vlm.seen)
    assert res.n_review == 1 and len(queue.read_text().splitlines()) == 1
    timeline = json.loads((tmp_path / "maneuvers.json").read_text())
    assert [m["label"] for m in timeline["maneuvers"]] == labels
    assert all((tmp_path / k).is_file() for m in timeline["maneuvers"] for k in m["key_frames"])


def test_report_has_timeline(sample_video: Path, tmp_path: Path) -> None:
    out = tmp_path / "r"
    args = ["analyze", str(sample_video), "--out", str(out), "--detector", "blob", "--vlm", "off"]
    assert main(args) == 0
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "bottom turn" in html and "rules only" in html
    assert (out / "maneuvers.json").is_file()


def test_merged_dataclass_defaults() -> None:
    mm = MergedManeuver(Maneuver("turn", "top", 0, 1, 2), None, "turn", "rules_only", "")
    assert mm.key_frame_paths == []


def test_face_position_and_small_wave_turns(rules: dict[str, Any]) -> None:
    """On a small face the surfer climbs ~0.6 body heights from bottom turn to snap: too
    little in body heights (min swing 0.8), enough as a fraction of the face."""
    n, fps = 80, 25.0
    t = np.arange(n) / fps
    face_h = np.full(n, 1.4)  # swing 0.5 of the face = 0.7 body heights
    pos = 0.35 - 0.25 * np.cos(2 * np.pi * t / 1.6)  # 0.1 (near the crest) .. 0.6 (low)
    lip = pos * face_h
    stab_x = 40.0 * t * 25.0
    sig = RideSignals(np.arange(n), fps, lip, stab_x, np.full(n, 0.05), 100.0, 1.0,
                      face_h=face_h)  # fmt: skip
    np.testing.assert_allclose(face_position(sig, rules), pos)
    kinds = {m.kind for m in label_ride(sig, rules)}
    assert {"bottom", "top"} <= kinds
    off = {**rules, "segmentation": {**rules["segmentation"], "face": {"enabled": False}}}
    assert face_position(sig, off) is None
    assert not [m for m in label_ride(sig, off) if m.kind in ("bottom", "top")]


@pytest.mark.parametrize(("kind", "feats", "label"), [
    ("bottom", {"lip_at_peak": 1.0, "face_pos": 0.5}, "bottom_turn"),   # low on a small wave
    ("bottom", {"lip_at_peak": 0.5, "face_pos": 0.2}, "carve"),         # high: not a bottom turn
    ("top", {"lip_at_peak": 0.9, "lip_min": 0.9, "face_pos": 0.2}, "top_turn"),  # high, small wave
    ("top", {"lip_at_peak": 1.5, "lip_min": 1.5, "face_pos": 0.6}, "carve"),     # low on the face
])  # fmt: skip
def test_label_turn_with_face_position(
    rules: dict[str, Any], kind: str, feats: dict[str, float], label: str
) -> None:
    assert label_turn(_turn(kind, **feats), rules).label == label


def test_face_path_top_turn_needs_no_angle(rules: dict[str, Any]) -> None:
    # High on the face and back down: a top turn even if pans flatten the trajectory angle.
    m = _turn("top", lip_at_peak=0.5, lip_min=0.5, face_pos=0.15, turn_angle_deg=20.0)
    assert label_turn(m, rules).label in {"top_turn", "snap"}
    # Without the face fraction the angle is still required.
    m = _turn("top", lip_at_peak=0.5, lip_min=0.5, turn_angle_deg=20.0)
    assert label_turn(m, rules).label == "turn"


def test_aerial_above_the_crest_on_a_small_wave(rules: dict[str, Any]) -> None:
    # Feet a little above the tracked crest; no unbroken face around (sky and spray).
    m = _turn("top", lip_at_peak=-0.3, lip_min=-0.3, face_pos=-0.15, face_pos_min=-0.15, face=0.0)
    assert label_turn(m, rules).label == "aerial"
    m = _turn("top", lip_at_peak=0.3, lip_min=0.3, face_pos=0.1, face_pos_min=0.1, face=0.0)
    assert label_turn(m, rules).label != "aerial"


def test_takeoff_with_low_hips_and_a_moderately_wide_box(rules: dict[str, Any]) -> None:
    # Prone surfer: box only ~1.45 wide (< lying_min_aspect) but hips at the feet's height,
    # with a pose gap and noisy upright-looking torsos; stands up (tall box, hips up) at 1.2 s.
    n = 60
    aspect = np.concatenate([np.full(25, 1.45), np.linspace(1.45, 0.9, 5), np.full(30, 0.6)])
    hips = np.concatenate([np.full(25, -0.2), np.full(5, np.nan), np.full(30, 1.4)])
    hips[10:13] = np.nan
    torso = np.concatenate([np.full(25, 80.0), np.full(35, 20.0)])
    torso[[8, 15]] = 5.0  # pose noise while lying
    sig = _sine_ride(n, fps=25.0, torso=torso)
    sig.hip_height, sig.box_aspect = hips, aspect
    m = detect_takeoff(sig, rules)
    assert m is not None and m.label == "take_off"
    assert m.features["t_end"] >= 1.0  # not ended by the noisy upright torso at 0.3-0.6 s
