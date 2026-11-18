"""Build the README example from the synthetic clip (no real footage, no personal data).

Writes ``docs/sample/`` (a self-contained report without the .mp4 videos, which are
never committed) and ``docs/sample.gif`` (the animated analysis shown in the README).
The VLM is never called: labels and tips come from the rules only.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import tempfile
from pathlib import Path

from surfread.cli import main as surfread_main
from surfread.synthetic import make_clip

DROP_SUFFIXES = {".mp4"}


def strip_videos(html: str) -> str:
    """Remove <video> players and links to .mp4 files (not shipped with the docs)."""
    html = re.sub(r"<video\b[^>]*>.*?</video>", "", html, flags=re.S)
    html = re.sub(r'<a href="[^"]+\.mp4">[^<]*</a>( · )?', "", html)
    return html


def build(docs: Path, seconds: float) -> None:
    """Analyse a fresh synthetic clip and copy the report into ``docs``."""
    os.environ["SURFREAD_VLM"] = "off"
    with tempfile.TemporaryDirectory() as tmp:
        clip = make_clip(Path(tmp) / "sample.mp4", seconds=seconds)
        out = Path(tmp) / "report"
        code = surfread_main(["analyze", str(clip), "--out", str(out), "--detector", "blob"])
        if code != 0:
            raise SystemExit(code)
        target = docs / "sample"
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(
            out,
            target,
            ignore=lambda _d, names: [n for n in names if Path(n).suffix in DROP_SUFFIXES],
        )
        index = target / "index.html"
        index.write_text(strip_videos(index.read_text(encoding="utf-8")), encoding="utf-8")
        shutil.copy(out / "ride.gif", docs / "sample.gif")
    print(f"Wrote {docs / 'sample' / 'index.html'} and {docs / 'sample.gif'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, default=Path("docs"))
    parser.add_argument("--seconds", type=float, default=4.0)
    args = parser.parse_args()
    build(args.docs, args.seconds)


if __name__ == "__main__":
    main()
