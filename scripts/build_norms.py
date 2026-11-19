"""R1: rebuild ``config/norms.yaml`` from analysed reference waves.

    uv run python scripts/build_norms.py out/ola1 out/ola2 ... [--write]

Each folder must come from ``surfread analyze`` on OWN or CONSENTED footage
(docs/consentimiento_grabacion.md); never from data/external/ (CLAUDE.md). Without
``--write`` it only prints the proposal.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from surfread.coach.norms import build, collect
from surfread.config import REPO_ROOT, load_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("outs", nargs="+", type=Path, help="analysed wave folders")
    ap.add_argument("--write", action="store_true", help="overwrite config/norms.yaml")
    args = ap.parse_args(argv)
    if any("external" in p.resolve().as_posix() for p in args.outs):
        print(
            "error: norms must come from own/consented footage, not data/external", file=sys.stderr
        )
        return 2
    cfg = load_config("coach")
    b = cfg["norms"]["build"]
    values = collect(args.outs, list(b["phases"]), int(b["window_frames"]))
    norms = build(values, cfg)
    text = yaml.safe_dump(norms, allow_unicode=True, sort_keys=False)
    print(text)
    if args.write:
        (REPO_ROOT / "config" / "norms.yaml").write_text(text, encoding="utf-8")
        print("written: config/norms.yaml", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
