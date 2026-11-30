"""The SurfRead-guided crop, chosen honestly: leave one video out.

    uv run python eval/recorte_lovo.py [--own out/propios_clips]

The crop of ``baselines_publicos.py`` has two knobs: its side (``--recorte`` = R x the surfer
box) and when it is applied (``--si-menor`` = only if the surfer's median box height is below
S of the frame). R = 6, S = 0.15 was picked looking at the own clips, which inflates its score.
Here, for every own source video, the configuration (none, or R in {3, 6, 9} x S in {0.1, 0.15,
0.25, 1}) is picked by the accuracy on the *other* videos (ties: the smaller change, i.e. no
crop first, then smaller S, then smaller R) and the held-out video's clips are scored with it;
those predictions go to ``publicos_test_recorte_lovo.csv`` (for ``mcnemar.py``).
Needs the ``publicos_test_*.csv`` of each configuration (``baselines_publicos.py --root
data/propios_clips --recorte R --si-menor S --cache out/propios_clips``). No API calls.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from surfread.config import resolve_repo_path
from surfread.eval_hf import is_correct, load_eval_config

MODELS = ("videomae_2nzi", "timesformer_2nzi")
RS = (3, 6, 9)
SS = (0.1, 0.15, 0.25, 1.0)


def csv_name(r: int, s: float) -> str:
    if r == 0:
        return "publicos_test_tutorial.csv"
    return f"publicos_test_recorte{r}.csv" if s >= 1 else f"publicos_test_recorte{r}_si{s:g}.csv"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--own", type=Path, default=Path("out/propios_clips"))
    args = ap.parse_args(argv)
    cfg = load_eval_config()
    own = resolve_repo_path(str(args.own))
    configs = [(0, 1.0)] + [(r, s) for s in SS for r in RS]
    hits: dict[tuple[int, float], dict[str, dict[str, bool]]] = {}
    preds: dict[tuple[int, float], dict[str, dict[str, str]]] = {}
    clase: dict[str, str] = {}
    for c in configs:
        p = own / csv_name(*c)
        if not p.exists():
            print(f"(missing {p.name}: skipped)")
            continue
        with p.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        hits[c] = {
            m: {r["clip"]: r[m] == r["clase"] or is_correct(r["clase"], r[m], cfg) for r in rows}
            for m in MODELS
        }
        preds[c] = {m: {r["clip"]: r[m] for r in rows} for m in MODELS}
        clase.update({r["clip"]: r["clase"] for r in rows})
    configs = [c for c in configs if c in hits]
    clips = sorted(clase)
    group = {k: Path(k).stem.split("__")[0] for k in clips}
    videos = sorted(set(group.values()))
    labels = np.array([clase[k] for k in clips])

    def bal(h: np.ndarray) -> float:
        return float(np.mean([h[labels == c].mean() for c in sorted(set(labels))]))

    print(f"{len(clips)} own clips in {len(videos)} videos · {len(configs)} configurations")
    print("| model | no crop | R6 S0.15 (picked on all clips) | best on all (optimistic) | "
          "LOVO-chosen (honest) | chosen configurations |")  # fmt: skip
    print("|---|---|---|---|---|---|")
    out_rows: dict[str, dict[str, str]] = {k: {"clip": k, "clase": clase[k]} for k in clips}
    for m in MODELS:

        def acc(c: tuple[int, float], keys: list[str], m: str = m) -> float:
            return float(np.mean([hits[c][m][k] for k in keys])) if keys else 0.0

        best_all = max(configs, key=lambda c: acc(c, clips))
        chosen: list[tuple[int, float]] = []
        honest = np.zeros(len(clips))
        for v in videos:
            train = [k for k in clips if group[k] != v]
            pick = max(configs, key=lambda c: (acc(c, train), -configs.index(c)))
            chosen.append(pick)
            for i, k in enumerate(clips):
                if group[k] == v:
                    honest[i] = hits[pick][m][k]
                    out_rows[k][m] = preds[pick][m][k]

        def fmt(h: np.ndarray) -> str:
            return f"{100 * h.mean():.0f} % (bal {100 * bal(h):.0f} %)"

        def arr(c: tuple[int, float], m: str = m) -> np.ndarray:
            return np.array([hits[c][m][k] for k in clips], float)

        ref = arr((6, 0.15)) if (6, 0.15) in hits else np.zeros(len(clips))
        cnt = Counter(chosen).most_common()
        ch = ", ".join(f"{'none' if r == 0 else f'R{r} S{s:g}'} x{n}" for (r, s), n in cnt)
        tag = "none" if best_all[0] == 0 else f"R{best_all[0]} S{best_all[1]:g}"
        print(f"| {m} | {fmt(arr((0, 1.0)))} | {fmt(ref)} | {fmt(arr(best_all))} ({tag}) | "
              f"**{fmt(honest)}** | {ch} |")  # fmt: skip
    path = own / "publicos_test_recorte_lovo.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["clip", "clase", *MODELS])
        wr.writeheader()
        wr.writerows(out_rows.values())
    print("rows:", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
