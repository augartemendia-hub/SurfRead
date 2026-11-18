"""M5: per-manoeuvre technique metrics, rule flags and 2-3 tips.

For every labelled manoeuvre the M2 pose signals inside its segment are reduced to
a few robust metrics (percentiles, not maxima: single-frame pose glitches are
common in spray) and compared with the surfer's own *trimming* baseline (valid
frames of the ride outside any manoeuvre):

- ``knee_flex``: 75th percentile of knee flexion (degrees);
- ``com_drop_pct``: how much lower the hips get than while trimming (%);
- ``extension_pct``: how much higher the hips get than while trimming (%);
- ``torso_lean``: 90th percentile of torso angle from vertical (degrees);
- ``rotation``: spread of the shoulder-vs-hip angle (degrees, shoulder lead);
- ``stance_width``: median ankle distance (torso lengths).

``config/technique.yaml`` maps each manoeuvre to rules (``good`` / ``weak``
thresholds) whose templates turn a measured value into a strength, an "ok" note or
a fix. 2-3 tips are selected (one strength first, then fixes). If the VLM is
available the tips are rewritten into friendlier language; a rewrite is only
accepted if every tip still quotes a measured value.

All metrics are image-plane (2-D) estimates from a single camera.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from surfread.maneuvers import ManeuverResult
from surfread.pose import PoseResult

FloatArray = npt.NDArray[np.float64]

METRIC_FORMAT = {"stance_width": "{:.1f}"}
"""Display format per metric (default: integer)."""


def fmt_metric(name: str, value: float) -> str:
    """Format a metric value the way tips show it."""
    return METRIC_FORMAT.get(name, "{:.0f}").format(value)


class TipWriter(Protocol):
    """Rewrites rule tips into friendlier language (e.g. the VLM)."""

    def rewrite_tips(
        self, label: str, context: str, tips: list[str], language: str, cfg: dict[str, Any]
    ) -> list[str] | None:
        """Return the rewritten tips, or None on failure."""
        ...


@dataclass
class Tip:
    """One coaching tip, tied to the metric it quotes."""

    text: str
    kind: str  # strength | ok | fix
    metric: str
    value: float
    source: str = "rules"  # rules | vlm


@dataclass
class TechniqueItem:
    """Metrics and tips for one manoeuvre."""

    index: int  # 1-based position in the manoeuvre timeline
    label: str
    metrics: dict[str, float]
    coverage: float
    tips: list[Tip] = field(default_factory=list)
    note: str = ""


@dataclass
class TechniqueResult:
    """M5 output for the whole ride."""

    baseline: dict[str, float]
    items: list[TechniqueItem]
    language: str
    rewritten: bool
    json_path: Path | None = None


def _pct(x: FloatArray, q: float) -> float:
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if x.size else math.nan


def _segment_mask(pose: PoseResult, start: int, end: int) -> npt.NDArray[np.bool_]:
    return np.asarray((pose.frames >= start) & (pose.frames <= end))


def baseline_metrics(pose: PoseResult, segments: list[tuple[int, int]]) -> dict[str, float]:
    """Trimming baseline: medians over valid frames outside every manoeuvre."""
    inside = np.zeros(len(pose.frames), dtype=bool)
    for a, b in segments:
        inside |= _segment_mask(pose, a, b)
    sel = pose.valid & ~inside
    if sel.sum() < 5:  # very short ride: fall back to all valid frames
        sel = pose.valid
    return {
        k: _pct(pose.signals[k][sel], 50)
        for k in ("knee_flex", "hip_height", "torso_angle", "stance_width")
    }


def maneuver_metrics(
    pose: PoseResult, start: int, end: int, base: dict[str, float]
) -> tuple[dict[str, float], float]:
    """Robust metrics of one segment and the share of frames with a valid pose."""
    seg = _segment_mask(pose, start, end)
    coverage = float(pose.valid[seg].mean()) if seg.any() else 0.0
    sel = seg & pose.valid
    s = pose.signals
    hip_lo, hip_hi = _pct(s["hip_height"][sel], 10), _pct(s["hip_height"][sel], 90)
    bh = base["hip_height"]
    ok_base = np.isfinite(bh) and bh > 0
    metrics = {
        "knee_flex": _pct(s["knee_flex"][sel], 75),
        "com_drop_pct": 100 * (bh - hip_lo) / bh if ok_base else math.nan,
        "extension_pct": 100 * (hip_hi - bh) / bh if ok_base else math.nan,
        "torso_lean": _pct(s["torso_angle"][sel], 90),
        "rotation": _pct(s["shoulder_hip_rot"][sel], 90) - _pct(s["shoulder_hip_rot"][sel], 10),
        "stance_width": _pct(s["stance_width"][sel], 50),
    }
    return metrics, coverage


def _rules_for(label: str, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    rules = cfg["rules"]
    return list(rules.get(label) or rules["default"])


def rule_tips(label: str, metrics: dict[str, float], cfg: dict[str, Any]) -> list[Tip]:
    """Evaluate every rule of ``label``: one candidate tip per metric with a value."""
    out: list[Tip] = []
    for r in _rules_for(label, cfg):
        name = str(r["metric"])
        v = metrics.get(name, math.nan)
        if not np.isfinite(v):
            continue
        good, weak = float(r["good"]), float(r["weak"])
        kind = "strength" if v >= good else ("fix" if v < weak else "ok")
        text = str(r[kind]).format(
            value=fmt_metric(name, v),
            good=fmt_metric(name, good),
            weak=fmt_metric(name, weak),
        )
        out.append(Tip(text, kind, name, float(v)))
    return out


def select_tips(tips: list[Tip], cfg: dict[str, Any]) -> list[Tip]:
    """One strength first (encouragement), then fixes, then ok notes; 2-3 in total."""
    max_n = int(cfg["max_tips"])
    strengths = [t for t in tips if t.kind == "strength"]
    fixes = [t for t in tips if t.kind == "fix"]
    oks = [t for t in tips if t.kind == "ok"]
    ordered = strengths[:1] + fixes + oks + strengths[1:]
    return ordered[:max_n]


def _numbers(text: str) -> set[str]:
    return {m.replace(",", ".") for m in re.findall(r"\d+(?:[.,]\d+)?", text)}


def tip_quotes_value(text: str, tip: Tip) -> bool:
    """True if ``text`` contains the measured value of ``tip`` as shown to the user."""
    return fmt_metric(tip.metric, tip.value) in _numbers(text)


def apply_rewrite(tips: list[Tip], rewritten: list[str] | None) -> list[Tip] | None:
    """Accept a rewrite only if it keeps the tip count and every measured value."""
    if not rewritten or len(rewritten) != len(tips):
        return None
    if not all(tip_quotes_value(text, tip) for text, tip in zip(rewritten, tips, strict=True)):
        return None
    return [
        Tip(text.strip(), tip.kind, tip.metric, tip.value, "vlm")
        for text, tip in zip(rewritten, tips, strict=True)
    ]


def run_technique(
    out_dir: Path,
    cfg: dict[str, Any],
    pose: PoseResult,
    maneuvers: ManeuverResult,
    writer: TipWriter | None = None,
    context: str = "",
) -> TechniqueResult:
    """Compute metrics and tips for every manoeuvre and write ``technique.json``."""
    segments = [(it.rule.start, it.rule.end) for it in maneuvers.items]
    base = baseline_metrics(pose, segments)
    language = str(cfg.get("language", "en"))
    use_writer = writer is not None and bool(cfg["vlm_rewrite"]["enabled"])
    items: list[TechniqueItem] = []
    any_rewritten = False
    for n, it in enumerate(maneuvers.items, start=1):
        metrics, coverage = maneuver_metrics(pose, it.rule.start, it.rule.end, base)
        item = TechniqueItem(n, it.label, metrics, coverage)
        if coverage < float(cfg["min_pose_coverage"]):
            item.note = (
                f"Body visible in only {100 * coverage:.0f}% of this manoeuvre - not enough "
                "to judge technique."
            )
            items.append(item)
            continue
        tips = select_tips(rule_tips(it.label, metrics, cfg), cfg)
        if len(tips) < int(cfg["min_tips"]):
            item.note = "Not enough measurable body signals for this manoeuvre."
        if use_writer and tips and writer is not None:
            label = it.label.replace("_", " ")
            new = apply_rewrite(
                tips, writer.rewrite_tips(label, context, [t.text for t in tips], language, cfg)
            )
            if new is not None:
                tips, any_rewritten = new, True
            else:
                item.note = (item.note + " " if item.note else "") + (
                    "VLM rewrite rejected (lost a measured value); showing rule tips."
                )
        item.tips = tips
        items.append(item)
    res = TechniqueResult(base, items, language, any_rewritten)
    res.json_path = out_dir / "technique.json"
    res.json_path.write_text(json.dumps(technique_dict(res), indent=2), encoding="utf-8")
    return res


def _clean(v: float) -> float | None:
    return None if not math.isfinite(v) else round(float(v), 2)


def technique_dict(res: TechniqueResult) -> dict[str, Any]:
    """JSON-serialisable view (also used by the report)."""
    return {
        "language": res.language,
        "rewritten": res.rewritten,
        "baseline": {k: _clean(v) for k, v in res.baseline.items()},
        "items": [
            {
                "index": it.index,
                "label": it.label,
                "coverage": round(it.coverage, 3),
                "metrics": {k: _clean(v) for k, v in it.metrics.items()},
                "tips": [
                    {
                        "text": t.text,
                        "kind": t.kind,
                        "metric": t.metric,
                        "value": _clean(t.value),
                        "source": t.source,
                    }
                    for t in it.tips
                ],
                "note": it.note,
            }
            for it in res.items
        ],
    }
