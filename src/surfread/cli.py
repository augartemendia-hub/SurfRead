"""Command-line interface: ``surfread analyze <video> --out <dir>``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from dotenv import load_dotenv

from surfread import __version__
from surfread.config import load_config
from surfread.report import render_report
from surfread.track import make_backend, run_tracking
from surfread.video import probe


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
    return parser


def cmd_analyze(video: Path, out: Path, detector: str | None = None) -> int:
    """Run the analysis pipeline on ``video`` and write the report to ``out``."""
    try:
        info = probe(video)
        cfg = load_config("tracking")
        backend = make_backend(cfg, detector)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    tracking = run_tracking(info, out, cfg, backend)
    if tracking.main is None:
        print("warning: no surfer track found", file=sys.stderr)
    report = render_report(info, out, tracking)
    print(f"Report written to {report}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    load_dotenv()
    args = build_parser().parse_args(argv)
    if args.command == "analyze":
        return cmd_analyze(args.video, args.out, args.detector)
    return 1  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
