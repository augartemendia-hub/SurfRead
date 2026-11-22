"""Track the surfer in every clip of the evaluation set (stages 3 and 4 use the box).

    uv run python eval/preparar_tracks.py [--conjunto eval/conjunto.json] \\
        [--out out/eval_ola/tracks]

Writes ``<out>/<clip>/track.csv`` with the pipeline's own tracking (M1). Outputs of
third-party clips stay internal (CLAUDE.md). No API calls.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from surfread.config import load_config
from surfread.track import make_backend, run_tracking
from surfread.video import probe


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--conjunto", type=Path, default=Path("eval/conjunto.json"))
    ap.add_argument("--out", type=Path, default=Path("out/eval_ola/tracks"))
    args = ap.parse_args()
    cfg = load_config("tracking")
    backend = make_backend(cfg)
    for clip in json.loads(args.conjunto.read_text(encoding="utf-8"))["clips"]:
        out = args.out / clip["id"]
        res = run_tracking(probe(Path(clip["video"])), out, cfg, backend)
        n = 0 if res.main is None else len(res.main.frames)
        print(f"{clip['id']:16s} surfista en {n} fotogramas")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
