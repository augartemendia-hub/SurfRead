from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from surfread.config import load_config
from surfread.maneuvers import ManeuverResult
from surfread.maneuvers.merge import MergedManeuver
from surfread.maneuvers.rules import Maneuver
from surfread.maneuvers.vlm import AnthropicVlm
from surfread.pose import KEYPOINTS, PoseResult, Stance
from surfread.technique import (
    Tip,
    apply_rewrite,
    baseline_metrics,
    maneuver_metrics,
    rule_tips,
    run_technique,
    select_tips,
    tip_quotes_value,
)


@pytest.fixture()
def cfg() -> dict[str, Any]:
    return load_config("technique")


def _pose(n: int = 100) -> PoseResult:
    """Trimming at hip height 1.4 / knees 40°, with a deep crouch in frames 40-59."""
    frames = np.arange(n)
    hip = np.full(n, 1.4)
    knee = np.full(n, 40.0)
    hip[40:60] = 0.7
    knee[40:60] = 75.0
    rot = np.zeros(n)
    rot[70:90] = np.linspace(-30, 30, 20)
    signals = {
        "torso_angle": np.full(n, 20.0),
        "knee_flex_l": knee, "knee_flex_r": knee, "knee_flex": knee,
        "stance_width": np.full(n, 1.2),
        "hip_height": hip,
        "shoulder_hip_rot": rot,
    }  # fmt: skip
    k = len(KEYPOINTS)
    return PoseResult(
        "fake", frames, np.zeros((n, k, 2)), np.ones((n, k)), np.zeros((n, k, 2)),
        np.ones(n, dtype=bool), signals, Stance("regular", 1.0, 20),
    )  # fmt: skip


def _maneuvers(*specs: tuple[str, int, int]) -> ManeuverResult:
    items = [
        MergedManeuver(Maneuver(lab, "bottom", a, (a + b) // 2, b), None, lab, "rules_only", "")
        for lab, a, b in specs
    ]
    return ManeuverResult(0.0, 3.3, items, False)


def test_metrics_against_baseline() -> None:
    pose = _pose()
    base = baseline_metrics(pose, [(40, 59), (70, 89)])
    assert base["hip_height"] == pytest.approx(1.4)
    m, cov = maneuver_metrics(pose, 40, 59, base)
    assert cov == 1.0
    assert m["com_drop_pct"] == pytest.approx(50.0)
    assert m["knee_flex"] == pytest.approx(75.0)
    m2, _ = maneuver_metrics(pose, 70, 89, base)
    assert m2["rotation"] == pytest.approx(48.0, abs=2)  # p90 - p10 of a -30..30 ramp


def test_rule_tips_quote_values(cfg: dict[str, Any]) -> None:
    metrics = {"com_drop_pct": 50.4, "knee_flex": 30.0, "stance_width": 0.85}
    tips = {t.metric: t for t in rule_tips("bottom_turn", metrics, cfg)}
    assert tips["com_drop_pct"].kind == "strength" and "50%" in tips["com_drop_pct"].text
    assert tips["knee_flex"].kind == "fix" and "30°" in tips["knee_flex"].text
    assert tips["stance_width"].kind == "ok" and "0.8" in tips["stance_width"].text
    assert all(tip_quotes_value(t.text, t) for t in tips.values())
    # Unknown labels use the default rules; NaN metrics produce no tip.
    assert {t.metric for t in rule_tips("floater", {"knee_flex": 60.0}, cfg)} == {"knee_flex"}
    assert rule_tips("snap", {"rotation": float("nan")}, cfg) == []


def test_select_tips(cfg: dict[str, Any]) -> None:
    t = [Tip("a", "strength", "x", 1), Tip("b", "strength", "y", 1), Tip("c", "ok", "z", 1),
         Tip("d", "fix", "w", 1)]  # fmt: skip
    assert [x.text for x in select_tips(t, cfg)] == ["a", "d", "c"]


def test_apply_rewrite() -> None:
    tips = [Tip("hips dropped 50%", "strength", "com_drop_pct", 50.4),
            Tip("stance 0.8", "ok", "stance_width", 0.84)]  # fmt: skip
    ok = apply_rewrite(tips, ["¡Bajaste la cadera un 50 %!", "Postura de 0,8 largos de torso."])
    assert ok is not None and all(t.source == "vlm" for t in ok)
    assert apply_rewrite(tips, ["Great compression!", "Postura de 0,8."]) is None  # lost 50
    assert apply_rewrite(tips, ["only one tip with 50"]) is None
    assert apply_rewrite(tips, None) is None


class _Writer:
    def __init__(self, keep_numbers: bool) -> None:
        self.keep = keep_numbers
        self.calls: list[tuple[str, str]] = []

    def rewrite_tips(
        self, label: str, context: str, tips: list[str], language: str, cfg: dict[str, Any]
    ) -> list[str] | None:
        self.calls.append((label, language))
        return [("¡Bien! " + t) if self.keep else "¡Bien hecho!" for t in tips]


def test_run_technique(tmp_path: Path, cfg: dict[str, Any]) -> None:
    pose = _pose()
    man = _maneuvers(("bottom_turn", 40, 59), ("snap", 70, 89))
    cfg = {**cfg, "language": "es"}
    w = _Writer(keep_numbers=True)
    res = run_technique(tmp_path, cfg, pose, man, w, "regular, frontside")
    assert res.rewritten and w.calls == [("bottom turn", "es"), ("snap", "es")]
    for item in res.items:
        assert 2 <= len(item.tips) <= 3
        assert all(t.source == "vlm" and tip_quotes_value(t.text, t) for t in item.tips)
    data = json.loads((tmp_path / "technique.json").read_text())
    assert data["items"][0]["metrics"]["com_drop_pct"] == pytest.approx(50.0)

    rejected = run_technique(tmp_path, cfg, pose, man, _Writer(keep_numbers=False))
    assert not rejected.rewritten
    assert all(t.source == "rules" for it in rejected.items for t in it.tips)
    assert "rejected" in rejected.items[0].note


def test_low_pose_coverage_gives_no_tips(tmp_path: Path, cfg: dict[str, Any]) -> None:
    pose = _pose()
    pose.valid[40:60] = False
    res = run_technique(tmp_path, cfg, pose, _maneuvers(("bottom_turn", 40, 59)))
    assert res.items[0].tips == [] and "not enough" in res.items[0].note


def test_vlm_rewrite_request(cfg: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def create(**kwargs: Any) -> SimpleNamespace:
        calls.append(kwargs)
        return SimpleNamespace(
            stop_reason="end_turn", model=kwargs["model"],
            content=[SimpleNamespace(type="text", text='{"tips": ["uno 50", "dos 0,8"]}')],
        )  # fmt: skip

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    vlm = AnthropicVlm(load_config("vlm"))
    msgs = SimpleNamespace(create=create)
    vlm.client = SimpleNamespace(beta=SimpleNamespace(messages=msgs), messages=msgs)
    out = vlm.rewrite_tips("bottom turn", "goofy", ["a 50%", "b 0.8"], "es", cfg)
    assert out == ["uno 50", "dos 0,8"]
    prompt = calls[0]["messages"][0]["content"][0]["text"]
    assert "Spanish" in prompt and "exactly 2 tips" in prompt
    assert calls[0]["output_config"]["effort"] == "low"
    assert not any(b.get("type") == "image" for b in calls[0]["messages"][0]["content"])
