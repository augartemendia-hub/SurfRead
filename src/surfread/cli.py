"""Command-line interface: ``surfread analyze <video> --out <dir>``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from dotenv import load_dotenv

from surfread import __version__
from surfread.board import BoardResult, board_signals, make_board_segmenter, run_board
from surfread.coach.analyst import JsonRequester, run_analyst
from surfread.coach.learned_traits import load_learned
from surfread.coach.outcome import outcomes, power_signals, write_outcomes
from surfread.coach.templates import apply_outcomes, template_analyses, write_coach_json
from surfread.coach.traits import run_traits
from surfread.config import load_config, resolve_repo_path
from surfread.maneuvers import ManeuverResult, describe_context, ride_signals, run_maneuvers
from surfread.maneuvers.merge import replace_queue_entries
from surfread.maneuvers.models import ManeuverModels
from surfread.maneuvers.rules import LABELS
from surfread.maneuvers.vlm import make_vlm
from surfread.phases import run_phases
from surfread.pose import (
    PoseResult,
    apply_known_stance,
    make_pose_backend,
    rewrite_pose_csvs,
    run_pose,
    too_small_for_pose,
)
from surfread.report import render_report
from surfread.report.coach_video import render_coach_video
from surfread.report.gif import write_peak_overlays, write_ride_gif
from surfread.technique import TechniqueResult, TipWriter, baseline_metrics, run_technique
from surfread.track import make_backend, run_tracking
from surfread.video import probe
from surfread.wave import WaveResult, run_wave


def _switch(raw: object, what: str) -> bool:
    """An on/off config value (YAML reads a bare ``on``/``off`` as a bool)."""
    if isinstance(raw, bool):
        return raw
    mode = str(raw).lower()
    if mode not in ("on", "off", "true", "false"):
        raise ValueError(f"Unknown {what} mode: {raw!r}")
    return mode in ("on", "true")


def use_maneuver_vlm(vlm_cfg: dict[str, Any], choice: str | None = None) -> bool:
    """Whether M4 also asks the VLM to confirm manoeuvre labels (default: off, rules only)."""
    raw = choice if choice is not None else vlm_cfg.get("maneuvers", False)
    return _switch(raw, "manoeuvre VLM")


def use_coach_vlm(coach_cfg: dict[str, Any], choice: str | None = None) -> bool:
    """Whether the C3 analyst asks the VLM (default: off, consejos table only)."""
    raw = choice if choice is not None else coach_cfg.get("analyst", {}).get("use_vlm", False)
    return _switch(raw, "coach VLM")


def write_diagnostics(
    out: Path,
    wave: WaveResult,
    pose: PoseResult | None,
    known_stance: str | None,
    mirrored: bool,
) -> Path:
    """``diagnostico.json``: how the wave direction, side and stance were decided (read by
    ``scripts/diagnostico.py``)."""
    d = wave.direction
    data = {
        "ola": {
            "direccion": d.label,
            "fuente": d.source,
            "desplazamiento_cuerpos": round(d.travel_box_heights, 2),
            "espuma_lado": None if not np.isfinite(wave.foam_side) else round(wave.foam_side, 2),
            "espuma_mismo_lado": None
            if not np.isfinite(wave.foam_side_share)
            else round(wave.foam_side_share, 2),
            "lado": wave.side,
        },
        "stance": {
            "valor": known_stance or (pose.stance.label if pose is not None else "unknown"),
            "fuente": "usuario" if known_stance else "estimado",
            "confianza": None if pose is None or known_stance else round(pose.stance.confidence, 2),
            "espejo_corregido": mirrored,
        },
    }
    path = out / "diagnostico.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(prog="surfread", description=__doc__)
    parser.add_argument("--version", action="version", version=f"surfread {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze", help="Analyse a surf video and write an HTML report.")
    analyze.add_argument("video", type=Path, help="Input video file.")
    analyze.add_argument("--out", type=Path, required=True, help="Output directory.")
    analyze.add_argument(
        "--detector",
        choices=["auto", "yolo", "blob"],
        default=None,
        help="Surfer detector (default: from config/tracking.yaml).",
    )
    analyze.add_argument(
        "--pose",
        choices=["auto", "rtmpose", "synthetic", "none"],
        default=None,
        help="Pose backend (default: from config/pose.yaml).",
    )
    analyze.add_argument(
        "--vlm",
        choices=["auto", "on", "off"],
        default=None,
        help="Vision-language manoeuvre labelling via the Anthropic API "
        "(default: config/vlm.yaml; auto = only if ANTHROPIC_API_KEY is set).",
    )
    analyze.add_argument(
        "--maneuver-vlm",
        choices=["on", "off"],
        default=None,
        help="Also confirm manoeuvre labels (M4) with the VLM "
        "(default: `maneuvers` in config/vlm.yaml, off = geometric rules only).",
    )
    analyze.add_argument(
        "--coach-vlm",
        choices=["on", "off"],
        default=None,
        help="Write the coach analysis with the VLM instead of the consejos table "
        "(default: analyst.use_vlm in config/coach.yaml, off).",
    )
    analyze.add_argument(
        "--board",
        choices=["on", "off"],
        default=None,
        help="Segment the surfboard with SAM 2 (R2; extra 'video') for the board tags "
        "(default: enabled in config/board.yaml; skipped if the extra is missing).",
    )
    analyze.add_argument(
        "--traits",
        choices=["rules", "learned", "hybrid"],
        default=None,
        help="Coach traits (R9): geometric rules, models learned from coach annotations "
        "(models/traits, scripts/train_traits.py) or both (default: traits.mode in "
        "config/coach.yaml, rules).",
    )
    analyze.add_argument(
        "--stance",
        choices=["auto", "regular", "goofy"],
        default="auto",
        help="The surfer's stance if you know it (regular = left foot forward). Fixes "
        "frontside/backside and undoes the pose model's left/right mirror when the surfer "
        "is seen from the back (default: auto, estimated from the pose).",
    )
    analyze.add_argument(
        "--wave-sam",
        action="store_true",
        help="Refine the foam of the surfed wave with SAM 2 (extra 'video'; about 13 x slower "
        "wave step; foam IoU 0.57 -> 0.64 in eval/RESULTADOS.md).",
    )
    analyze.add_argument(
        "--mode",
        choices=["ride", "clip"],
        default="ride",
        help="ride = a whole wave (default); clip = the clip is ONE manoeuvre (R1): M4 only "
        "picks its type and C2 compares with config/norms.yaml instead of the trimming.",
    )
    analyze.add_argument(
        "--maneuver",
        choices=sorted(LABELS),
        default=None,
        help="Clip mode: force the manoeuvre type instead of letting the rules decide.",
    )
    analyze.add_argument(
        "--maneuver-model",
        choices=["rules", "pose", "video", "fusion", "ensemble"],
        default=None,
        help="Clip mode: who labels the clip (default: default_clip_mode in "
        "config/maneuver_model.yaml, fusion; rules if its weights are missing). "
        "rules = geometric rules; pose = the "
        "R4 pose-sequence classifier; video = the VideoMAE classifier (extra 'video'); "
        "fusion = mean of pose and video; ensemble = the pose classifier when confident or "
        "when the rules are unsure. Weights in models/ (see scripts/train_*_model.py).",
    )
    return parser


def load_maneuver_models(choice: str | None) -> ManeuverModels | None:
    """R4 models for clip mode. ``choice`` None takes ``default_clip_mode`` from the
    config and falls back to the rules (with a warning) when its weights or the
    ``video`` extra are missing; an explicit choice that cannot load is an error."""
    cfg = load_config("maneuver_model")
    mode = choice or str(cfg.get("default_clip_mode", "rules"))
    if mode == "rules":
        return None
    try:
        return ManeuverModels.load(mode, cfg)
    except (FileNotFoundError, RuntimeError) as exc:
        if choice is not None:
            raise
        print(
            f"warning: manoeuvre model {mode!r} unavailable, using rules ({exc})", file=sys.stderr
        )
        return None


def cmd_analyze(
    video: Path,
    out: Path,
    detector: str | None = None,
    pose: str | None = None,
    vlm: str | None = None,
    maneuver_vlm: str | None = None,
    coach_vlm: str | None = None,
    mode: str = "ride",
    maneuver: str | None = None,
    maneuver_model: str | None = None,
    board: str | None = None,
    traits: str | None = None,
    stance: str = "auto",
    wave_sam: bool = False,
) -> int:
    """Run the analysis pipeline on ``video`` and write the report to ``out``."""
    if maneuver is not None and mode != "clip":
        print("error: --maneuver needs --mode clip", file=sys.stderr)
        return 2
    clip = mode == "clip"
    try:
        info = probe(video)
        cfg = load_config("tracking")
        backend = make_backend(cfg, detector)
        pose_cfg = load_config("pose")
        wave_cfg = load_config("wave")
        rules_cfg = load_config("rules")
        vlm_cfg = load_config("vlm")
        tech_cfg = load_config("technique")
        report_cfg = load_config("report")
        coach_cfg = load_config("coach")
        norms = load_config("norms")
        board_cfg = load_config("board")
        learned = load_learned(coach_cfg, traits)
        models = None
        if maneuver_model is not None and maneuver_model != "rules" and not clip:
            raise ValueError(f"--maneuver-model {maneuver_model} needs --mode clip")
        if clip and maneuver is None:
            models = load_maneuver_models(maneuver_model)
        vlm_labeller = make_vlm(vlm_cfg, vlm)
        # The blob detector only exists for the synthetic clip: use its ground-truth pose.
        pose_choice = pose or ("synthetic" if backend.name == "blob" else None)
        pose_backend = make_pose_backend(pose_cfg, pose_choice)
        # The synthetic clip has no board to segment.
        board_seg = (
            make_board_segmenter(board_cfg, board)
            if backend.name != "blob" or board == "on"
            else None
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    tracking = run_tracking(info, out, cfg, backend)
    pose_result: PoseResult | None = None
    pose_note: str | None = None
    if tracking.main is None:
        print("warning: no surfer track found", file=sys.stderr)
    wave_result: WaveResult | None = None
    man_result: ManeuverResult | None = None
    tech_result: TechniqueResult | None = None
    gif: Path | None = None
    peaks: dict[int, Path] = {}
    if tracking.main is not None:
        # The size limit is RTMPose's; the synthetic clip's pose is ground truth.
        if pose_backend is not None and getattr(pose_backend, "name", "") != "synthetic":
            pose_note = too_small_for_pose(tracking.main.size[:, 1], info.height, pose_cfg)
        if pose_note is not None:
            print(f"note: pose no disponible: {pose_note}", file=sys.stderr)
        elif pose_backend is not None:
            pose_result = run_pose(info, out, pose_cfg, tracking.main, pose_backend)
        known = stance if stance in ("regular", "goofy") else None
        est = pose_result.stance.label if pose_result is not None else None
        wave_result = run_wave(info, out, wave_cfg, tracking.main, known or est, wave_sam)
        mirrored = False
        if known is not None and pose_result is not None:
            pose_result, mirrored = apply_known_stance(
                pose_result, known, wave_result.direction.label, pose_cfg
            )
            if mirrored:
                rewrite_pose_csvs(pose_result, info.fps or 25.0)
                print("note: pose seen from the back, left/right swapped (--stance)",
                      file=sys.stderr)  # fmt: skip
        write_diagnostics(out, wave_result, pose_result, known, mirrored)
        board_result: BoardResult | None = None
        board_sig = None
        if board_seg is not None:
            board_result = run_board(
                info, out, board_cfg, wave_cfg, tracking.main, pose_result, board_seg
            )
            board_sig = board_signals(
                board_result, wave_result, tracking.main, board_cfg, info.fps or 25.0
            )
        queue = resolve_repo_path(str(vlm_cfg["merge"]["review_queue"]))
        man_result = run_maneuvers(
            info, out, rules_cfg, vlm_cfg, tracking.main, wave_result, pose_result,
            vlm_labeller if use_maneuver_vlm(vlm_cfg, maneuver_vlm) else None, queue,
            clip=clip, forced=maneuver, models=models,
        )  # fmt: skip
        if man_result.n_review:
            print(f"{man_result.n_review} manoeuvre(s) need review: {queue}", file=sys.stderr)
        if man_result.items:
            phase_result = run_phases(
                info, out, coach_cfg, rules_cfg, tracking.main, wave_result, pose_result, man_result
            )
            segments = [(it.rule.start, it.rule.end) for it in man_result.items]
            # Clip mode has no trimming of the rider: C2 uses config/norms.yaml instead.
            base_hip = (
                baseline_metrics(pose_result, segments)["hip_height"]
                if pose_result is not None and not clip
                else float("nan")
            )
            power = power_signals(tracking.main, wave_result, board_sig, info.fps or 25.0)
            traits_result = run_traits(
                out, coach_cfg, phase_result, pose_result, phase_result.signals, base_hip,
                ride_signals(info, tracking.main, wave_result, pose_result).travel_sign,
                info.fps or 25.0, norms, board_result, board_sig, power, learned,
                info.path.stem,
            )  # fmt: skip
            if learned is not None:
                n_rev = replace_queue_entries(queue, info.path, "rasgos", learned.review,
                                              ("secuencia", "fase", "grupo"))  # fmt: skip
                if n_rev:
                    print(f"{n_rev} trait(s) where rules and models disagree: {queue}",
                          file=sys.stderr)  # fmt: skip
            templates = template_analyses(phase_result, traits_result, wave_result.side, coach_cfg)
            client = (
                cast(JsonRequester, vlm_labeller)
                if hasattr(vlm_labeller, "request_json") and use_coach_vlm(coach_cfg, coach_vlm)
                else None
            )
            analyst = run_analyst(
                info, coach_cfg, tracking.main, phase_result, traits_result, templates, client,
                str(getattr(vlm_labeller, "model", "")), queue,
            )  # fmt: skip
            for note in analyst.notes:
                print(f"coach: {note}", file=sys.stderr)
            if analyst.n_review:
                print(f"{analyst.n_review} coach phase(s) need review: {queue}", file=sys.stderr)
            ends = outcomes(phase_result, pose_result, tracking.main, wave_result, board_result,
                            info.fps or 25.0, coach_cfg)  # fmt: skip
            write_outcomes(out / "outcome.json", ends)
            apply_outcomes(
                analyst.analyses, phase_result, ends, coach_cfg, traits_result, wave_result.side
            )
            write_coach_json(
                out / "coach.json", phase_result, analyst.analyses, analyst.sources,
                analyst.usage, analyst.notes,
            )  # fmt: skip
            render_coach_video(
                info, out, coach_cfg, tracking.main, pose_result, phase_result, analyst.analyses
            )
        if pose_result is not None:
            writer = (
                cast(TipWriter, vlm_labeller) if hasattr(vlm_labeller, "rewrite_tips") else None
            )
            tech_result = run_technique(
                out, tech_cfg, pose_result, man_result, writer,
                describe_context(wave_result, pose_result),
            )  # fmt: skip
    if tracking.main is not None and bool(report_cfg["gif"]["enabled"]):
        gif = write_ride_gif(
            info, out / "ride.gif", tracking.main, pose_result, wave_result, man_result, report_cfg
        )
    if tracking.main is not None and man_result is not None and man_result.items:
        peaks = write_peak_overlays(
            info, out, tracking.main, pose_result, wave_result, man_result, report_cfg
        )
    report = render_report(
        info,
        out,
        tracking,
        pose_result,
        wave_result,
        man_result,
        tech_result,
        gif,
        peaks,
        pose_note,
    )
    print(f"Report written to {report}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    load_dotenv()
    args = build_parser().parse_args(argv)
    if args.command == "analyze":
        return cmd_analyze(
            args.video,
            args.out,
            args.detector,
            args.pose,
            args.vlm,
            args.maneuver_vlm,
            args.coach_vlm,
            args.mode,
            args.maneuver,
            args.maneuver_model,
            args.board,
            args.traits,
            args.stance,
            args.wave_sam,
        )
    return 1  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
