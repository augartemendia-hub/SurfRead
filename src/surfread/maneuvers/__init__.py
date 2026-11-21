"""M4: manoeuvre recognition (rules + VLM, cross-checked) and the ride timeline."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from surfread.maneuvers.learned import combine
from surfread.maneuvers.merge import MergedManeuver, merge_labels, update_review_queue
from surfread.maneuvers.models import ManeuverModels
from surfread.maneuvers.rules import FloatArray, RideSignals, clip_maneuver, label_ride
from surfread.maneuvers.vlm import VlmLabeller
from surfread.pose import PoseResult
from surfread.track import MainTrack, crop_frame
from surfread.video import VideoInfo, iter_frames
from surfread.wave import WaveResult

LABEL_COLORS = {
    "take_off": "#8e44ad", "bottom_turn": "#1f77b4", "top_turn": "#ff7f0e", "snap": "#d62728",
    "cutback": "#2ca02c", "floater": "#17becf", "aerial": "#e377c2", "tube": "#7f7f7f",
    "re_entry": "#e6550d", "closeout_re_entry": "#a63603", "roundhouse_cutback": "#1b7837",
    "carve": "#6baed6", "bombeo": "#bcbd22", "fade": "#9e9ac8", "caida": "#636363",
    "giro_360": "#8c6d31",
    "turn": "#b0b0b0", "other": "#b0b0b0",
}  # fmt: skip
"""Hex colour per manoeuvre label (report timeline and GIF banner)."""


@dataclass
class ManeuverResult:
    """The labelled timeline of one ride."""

    t_start: float
    t_end: float
    items: list[MergedManeuver]
    vlm_used: bool
    timeline_json: Path | None = None
    review_queue: Path | None = None
    n_review: int = 0
    counts: dict[str, int] = field(default_factory=dict)


def rules_for_wave(cfg: dict[str, Any], wave: WaveResult) -> dict[str, Any]:
    """The rule thresholds for this wave: ``sam_overrides`` applied when its masks came
    from SAM 2 (R5), the config as is otherwise."""
    if wave.sam_share is None or not cfg.get("sam_overrides"):
        return cfg
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in cfg.items()}
    for section, values in cfg["sam_overrides"].items():
        out[section] = {**out.get(section, {}), **values}
    return out


def ride_signals(
    info: VideoInfo, main: MainTrack, wave: WaveResult, pose: PoseResult | None
) -> RideSignals:
    """Collect the per-frame rule inputs from the M1-M3 results."""
    travel = wave.direction.travel_box_heights
    sign = -1.0 if travel < 0 else 1.0
    if wave.direction.label in ("right", "left") and wave.direction.source == "foam":
        sign = -1.0 if wave.direction.label == "right" else 1.0
    return RideSignals(
        frames=main.frames,
        fps=info.fps,
        lip=wave.lip_dist,
        stab_x=wave.stab_center[:, 0],
        foam=wave.foam_near,
        face=wave.face_near,
        box_h=float(np.median(main.size[:, 1])),
        travel_sign=sign,
        torso=pose.signals["torso_angle"] if pose is not None else None,
        pose_valid=pose.valid if pose is not None else None,
        lean_back=lean_back(pose, sign) if pose is not None else None,
        hip_height=pose.signals["hip_height"] if pose is not None else None,
        box_aspect=main.size[:, 0] / np.maximum(main.size[:, 1], 1e-6),
    )


def lean_back(pose: PoseResult, travel_sign: float) -> FloatArray:
    """Horizontal torso tilt against the travel direction (-1..1, + = laid back), per frame.

    Uses the image-plane vector hips → shoulders; positive when the shoulders are behind
    the hips relative to where the surfer is going (layback).
    """
    from surfread.pose import KP

    k = pose.keypoints
    sh = (k[:, KP["l_shoulder"]] + k[:, KP["r_shoulder"]]) / 2
    hp = (k[:, KP["l_hip"]] + k[:, KP["r_hip"]]) / 2
    v = sh - hp
    norm = np.linalg.norm(v, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.asarray(-v[:, 0] * travel_sign / norm, dtype=np.float64)


def describe_context(wave: WaveResult, pose: PoseResult | None) -> str:
    """Short factual context for the VLM (never the rule label)."""
    parts = []
    if wave.direction.label in ("right", "left"):
        parts.append(f"the wave is a {wave.direction.label}-hander")
    if pose is not None and pose.stance.label in ("regular", "goofy"):
        parts.append(f"the surfer rides {pose.stance.label} foot")
    if wave.side in ("frontside", "backside"):
        parts.append(f"so they surf {wave.side}")
    return (", ".join(parts) + ".") if parts else "unknown wave direction and stance."


def run_maneuvers(
    info: VideoInfo,
    out_dir: Path,
    rules_cfg: dict[str, Any],
    vlm_cfg: dict[str, Any],
    main: MainTrack,
    wave: WaveResult,
    pose: PoseResult | None,
    vlm: VlmLabeller | None,
    review_queue: Path | None,
    clip: bool = False,
    forced: str | None = None,
    models: ManeuverModels | None = None,
) -> ManeuverResult:
    """Label the ride with rules (+ VLM), merge, and write ``maneuvers.json`` and key frames.

    ``clip``: the whole clip is one manoeuvre (R1); ``forced`` sets its type; ``models``
    (R4, clip mode) lets a learned classifier label it."""
    rules_cfg = rules_for_wave(rules_cfg, wave)
    sig = ride_signals(info, main, wave, pose)
    rule_items = label_ride(sig, rules_cfg, clip)
    if clip:
        rule_items = [clip_maneuver(rule_items, sig, rules_cfg, forced)]
        pred = models.predict(info, main, pose, wave) if models and forced is None else None
        if models is not None and pred is not None:
            # R4: a learned classifier (pose sequence and/or video) labels the clip.
            item = rule_items[0]
            label, why = combine(item.label, pred, models.mode, models.cfg)
            if label != item.label:
                item.label, item.candidates = label, []
            item.reasons.insert(1, why)
            item.features["model_conf"] = pred.confidence

    # Key-frame crops (wave context around the surfer).
    kf = rules_cfg["key_frames"]
    size, scale = int(kf["size_px"]), float(kf["context_scale"])
    wanted = {f for m in rule_items for f in m.key_frames}
    crops: dict[int, bytes] = {}
    kf_dir = out_dir / "maneuvers"
    kf_dir.mkdir(parents=True, exist_ok=True)
    q = int(vlm_cfg.get("jpeg_quality", 85))
    for idx, frame in enumerate(iter_frames(info.path)):
        if idx > main.end:
            break
        if idx not in wanted:
            continue
        k = idx - main.start
        cx, cy = (float(v) for v in main.center[k])
        side = min(scale * float(main.size[k, 1]), float(min(info.width, info.height)))
        cx = min(max(cx, side / 2), info.width - side / 2)
        cy = min(max(cy, side / 2), info.height - side / 2)
        ok, buf = cv2.imencode(
            ".jpg", crop_frame(frame, cx, cy, side, size), [cv2.IMWRITE_JPEG_QUALITY, q]
        )
        if ok:
            crops[idx] = buf.tobytes()

    context = describe_context(wave, pose)
    items: list[MergedManeuver] = []
    for n, m in enumerate(rule_items, start=1):
        paths: list[Path] = []
        imgs: list[bytes] = []
        for f in m.key_frames:
            if f in crops:
                p = kf_dir / f"m{n:02d}_{f:05d}.jpg"
                p.write_bytes(crops[f])
                paths.append(p)
                imgs.append(crops[f])
        answer = vlm.label(imgs, context) if (vlm is not None and imgs) else None
        merged = merge_labels(m, answer, vlm_cfg)
        if m.candidates and answer is None:
            # Rule-only doubt: never forced, a person decides (data/review_queue.jsonl).
            merged.status = "needs_review"
            merged.note = f"candidatas: {' / '.join(m.candidates)} (reglas, sin VLM)"
        merged.key_frame_paths = paths
        items.append(merged)

    fps = info.fps if info.fps > 0 else 1.0
    res = ManeuverResult(main.start / fps, main.end / fps, items, vlm is not None)
    for it in items:
        res.counts[it.label] = res.counts.get(it.label, 0) + 1
    has_doubts = any(it.status == "needs_review" for it in items)
    if review_queue is not None and (vlm is not None or has_doubts):
        res.review_queue = review_queue
        res.n_review = update_review_queue(review_queue, info.path, items)
    res.timeline_json = out_dir / "maneuvers.json"
    payload = json.dumps(timeline_dict(res, out_dir), indent=2, default=_jsonable)
    res.timeline_json.write_text(payload, encoding="utf-8")
    return res


def _jsonable(o: object) -> object:
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def timeline_dict(res: ManeuverResult, out_dir: Path) -> dict[str, Any]:
    """Serialisable timeline (also used by the report)."""
    return {
        "t_start": res.t_start,
        "t_end": res.t_end,
        "vlm_used": res.vlm_used,
        "maneuvers": [
            {
                "label": it.label,
                "status": it.status,
                "note": it.note,
                "rule_label": it.rule.label,
                "rule_reasons": it.rule.reasons,
                "attrs": it.rule.attrs,
                "candidates": it.rule.candidates,
                "vlm": None
                if it.vlm is None
                else {
                    "label": it.vlm.label,
                    "confidence": it.vlm.confidence,
                    "reason": it.vlm.reason,
                    "model": it.vlm.model,
                },
                "start_frame": it.rule.start,
                "peak_frame": it.rule.peak,
                "end_frame": it.rule.end,
                "features": {
                    k: (None if not math.isfinite(v) else round(v, 3))
                    for k, v in it.rule.features.items()
                },
                "key_frames": [p.relative_to(out_dir).as_posix() for p in it.key_frame_paths],
            }
            for it in res.items
        ],
    }
