"""Paired significance: exact McNemar tests between methods, Holm-corrected.

    uv run python eval/mcnemar.py [--hf out/eval_hf_ola6] [--own out/propios_clips]

Two methods scored on the *same* clips are compared on the clips where exactly one of them is
right (b: only A right, c: only B right). Under "equally accurate", b ~ Binomial(b + c, 1/2):
the exact two-sided p-value is ``2 * P(X <= min(b, c))``. Overlapping bootstrap intervals do not
mean "no difference" and disjoint ones are not a test; this is the paired test for classifiers
(Dietterich 1998). The comparisons are planned (listed below, the claims of the paper) and the
p-values of each test set are corrected with Holm's step-down method.

Per-clip predictions come from the CSVs written by ``evaluar_modelos.py`` (rules, pose, video,
fusion), ``entrenar_con_propios.py`` (LOVO), ``baselines_publicos.py`` (2nzi models, tutorial
recipe and SurfRead-guided crop) and ``stgcn.py``. Correctness uses the ``accept`` lists of
``config/eval_hf.yaml``. No API calls.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from surfread.config import resolve_repo_path
from surfread.eval_hf import is_correct, load_eval_config

HF_PAIRS = [
    ("fusion", "pose"),
    ("pose", "video"),
    ("pose", "videomae (public)"),
    ("fusion", "videomae (public)"),
    ("pose", "ST-GCN"),
    ("pose", "rules"),
    ("videomae (public)", "timesformer (public)"),
]
OWN_PAIRS = [
    ("rules", "pose"),
    ("rules", "videomae (public)"),
    ("videomae + crop", "videomae (public)"),
    ("timesformer + crop", "timesformer (public)"),
    ("fusion (LOVO)", "fusion"),
    ("video (LOVO)", "video"),
    ("pose", "ST-GCN"),
    ("videomae + crop", "rules"),
]


def key(clip: str) -> str:
    """'.../test/<class>/<file>' -> 'test/<class>/<file>' (the CSVs store either)."""
    parts = Path(clip).parts
    i = max(i for i, p in enumerate(parts) if p in ("train", "val", "test"))
    return "/".join(parts[i:])


def read(path: Path, cols: dict[str, str]) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    preds: dict[str, dict[str, str]] = {}
    truth: dict[str, str] = {}
    if not path.exists():
        print(f"(missing {path})")
        return preds, truth
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            k = key(r["clip"])
            truth[k] = r["clase"]
            for col, name in cols.items():
                preds.setdefault(name, {})[k] = r[col]
    return preds, truth


def ok(truth: str, pred: str, cfg: dict[str, object]) -> bool:
    """Right if the prediction is the class itself (public models use the dataset's names) or
    one our labels accepted for it."""
    return bool(pred) and (pred == truth or is_correct(truth, pred, cfg))


def exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [0.0] * len(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def run(title: str, sources: list[tuple[Path, dict[str, str]]], pairs: list[tuple[str, str]],
        cfg: dict[str, object]) -> None:  # fmt: skip
    preds: dict[str, dict[str, str]] = {}
    truth: dict[str, str] = {}
    for path, cols in sources:
        p, t = read(path, cols)
        preds.update(p)
        truth.update(t)
    rows = []
    for a, b in pairs:
        if a not in preds or b not in preds:
            continue
        clips = sorted(set(preds[a]) & set(preds[b]) & set(truth))
        ra = [ok(truth[k], preds[a][k], cfg) for k in clips]
        rb = [ok(truth[k], preds[b][k], cfg) for k in clips]
        only_a = sum(x and not y for x, y in zip(ra, rb, strict=True))
        only_b = sum(y and not x for x, y in zip(ra, rb, strict=True))
        acc_a, acc_b = 100 * sum(ra) / len(clips), 100 * sum(rb) / len(clips)
        rows.append((a, b, len(clips), acc_a, acc_b, only_a, only_b, exact_p(only_a, only_b)))
    adj = holm([r[-1] for r in rows])
    print(f"\n{title}")
    print("| A | B | n | acc A | acc B | only A right | only B right | p | p (Holm) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r, pa in zip(rows, adj, strict=True):
        a, b, n, xa, xb, oa, ob, p = r
        star = " *" if pa < 0.05 else ""
        print(f"| {a} | {b} | {n} | {xa:.0f} % | {xb:.0f} % | {oa} | {ob} | {p:.3g} | "
              f"{pa:.3g}{star} |")  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hf", type=Path, default=Path("out/eval_hf_ola6"))
    ap.add_argument("--own", type=Path, default=Path("out/propios_clips"))
    args = ap.parse_args(argv)
    cfg = load_eval_config()
    hf, own = resolve_repo_path(str(args.hf)), resolve_repo_path(str(args.own))
    models = {"reglas": "rules", "pose": "pose", "video": "video", "fusion": "fusion"}
    public = {"videomae_2nzi": "videomae (public)", "timesformer_2nzi": "timesformer (public)"}
    crop = {"videomae_2nzi": "videomae + crop", "timesformer_2nzi": "timesformer + crop"}
    run("Public test (HF 2nzi)", [
        (hf / "modelos_test.csv", models),
        (hf / "publicos_test_tutorial.csv", public),
        (hf / "stgcn_test.csv", {"stgcn": "ST-GCN"}),
    ], HF_PAIRS, cfg)  # fmt: skip
    run("Own clips (Zarautz)", [
        (own / "modelos_test.csv", models),
        (own / "modelos_lovo.csv", {"video": "video (LOVO)", "fusion": "fusion (LOVO)"}),
        (own / "publicos_test_tutorial.csv", public),
        (own / "publicos_test_recorte_lovo.csv", crop),
        (own / "stgcn_test.csv", {"stgcn": "ST-GCN"}),
    ], OWN_PAIRS, cfg)  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
