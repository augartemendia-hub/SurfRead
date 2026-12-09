"""Heat-map lift on the surfer with the video as unit (reviewer 2, round 3).

    uv run python eval/lift_por_video.py

Reads the per-clip lifts of ``explicar_video.py`` (``<cache>/xai_test.csv``). Own clips: each
video's lift is the median over its clips, and the table value is the median over videos, with a
95 % interval resampling videos (clip name = ``<video>__<n>_<label>``). Public clips carry no
video identifier, so they are resampled by clip. Right / wrong: the same, within the clips the
model got right or wrong. No API calls.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

SETS = {
    "public test": Path("out/eval_hf_ola6/xai_test.csv"),
    "own clips": Path("out/propios_clips/xai_test.csv"),
}


def per_unit(rows: list[dict[str, str]], own: bool) -> dict[str, float]:
    by: dict[str, list[float]] = {}
    for r in rows:
        u = Path(r["clip"]).name.split("__")[0] if own else r["clip"]
        by.setdefault(u, []).append(float(r["lift"]))
    return {u: float(np.nanmedian(v)) for u, v in by.items()}


def summary(vals: dict[str, float]) -> str:
    if not vals:
        return "--"
    v = np.array(list(vals.values()))
    rng = np.random.default_rng(0)
    bs = [np.nanmedian(v[rng.integers(0, len(v), len(v))]) for _ in range(4000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return f"{np.nanmedian(v):.2f} [{lo:.2f}-{hi:.2f}] (n={len(v)})"


def main() -> int:
    for name, path in SETS.items():
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        own = name == "own clips"
        for model in sorted({r["model"] for r in rows}):
            for meth in sorted({r["method"] for r in rows if r["model"] == model}):
                sel = [r for r in rows if r["model"] == model and r["method"] == meth]
                allv = summary(per_unit(sel, own))
                right = summary(per_unit([r for r in sel if r["right"] == "1"], own))
                wrong = summary(per_unit([r for r in sel if r["right"] == "0"], own))
                print(
                    f"{name:11s} {model:17s} {meth:10s} lift {allv}; right {right}; wrong {wrong}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
