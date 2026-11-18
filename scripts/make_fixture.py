"""Generate the tiny synthetic test clip (default: tests/fixtures/sample.mp4)."""

from __future__ import annotations

import argparse
from pathlib import Path

from surfread.synthetic import make_clip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("tests/fixtures/sample.mp4"))
    parser.add_argument("--seconds", type=float, default=2.0)
    args = parser.parse_args()
    path = make_clip(args.out, seconds=args.seconds)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
