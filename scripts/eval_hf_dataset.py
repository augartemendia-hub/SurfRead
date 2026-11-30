"""R1: evaluate SurfRead's clip mode on the Hugging Face surf-manoeuvre clips.

    uv run python scripts/eval_hf_dataset.py [--split test] [--limit N] [--force]

Reads ``config/eval_hf.yaml``; writes ``out/eval_hf/`` (confusion matrix, per-class
accuracy and pose coverage, ``revisar.html``). Results are cached per clip
(``out/eval_hf/clips/<id>/result.json``): re-running only analyses new clips.
INTERNAL USE ONLY: third-party footage (CLAUDE.md, research exception). No VLM calls.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from surfread.config import load_config, resolve_repo_path
from surfread.eval_hf import (
    ClipResult,
    analyze_clip,
    clip_id,
    list_clips,
    load_corrections,
    load_eval_config,
    load_result,
    per_class,
    write_confusion,
    write_results_csv,
    write_review_html,
    write_summary,
)
from surfread.pose import make_pose_backend
from surfread.track import make_backend


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", action="append", help="split(s) to evaluate (default: config)")
    ap.add_argument("--limit", type=int, default=0, help="at most N clips per class (0 = all)")
    ap.add_argument("--force", action="store_true", help="re-analyse cached clips")
    ap.add_argument("--shard", default="0/1", help="i/n: analyse only every n-th clip from i")
    ap.add_argument(
        "--no-report", action="store_true", help="only fill the per-clip cache (R4 features)"
    )
    ap.add_argument("--out", type=Path, help="output folder (default: config `out`)")
    ap.add_argument(
        "--root", type=Path, help="dataset root <split>/<class>/*.mp4 (default: config)"
    )
    args = ap.parse_args(argv)
    shard_i, shard_n = (int(v) for v in args.shard.split("/"))

    cfg = load_eval_config()
    if args.root is not None:
        cfg["root"] = resolve_repo_path(str(args.root))
    splits = args.split or list(cfg["splits"])
    clips = list_clips(cfg["root"], splits)
    if args.limit:
        per: dict[tuple[str, str], int] = {}
        kept = []
        for s, c, p in clips:
            if per.get((s, c), 0) < args.limit:
                per[(s, c)] = per.get((s, c), 0) + 1
                kept.append((s, c, p))
        clips = kept
    clips = clips[shard_i::shard_n]
    if not clips:
        print(f"no clips under {cfg['root']} for {splits}", file=sys.stderr)
        return 2
    if args.out is not None:
        cfg["out"] = args.out
    out = cfg["out"]
    cfgs = {n: load_config(n) for n in ("tracking", "pose", "wave", "rules", "vlm")}
    backend = make_backend(cfgs["tracking"], None)
    pose_backend = make_pose_backend(cfgs["pose"], None)
    width = int(cfg["review"]["frame_width_px"])
    results: list[ClipResult] = []
    t0 = time.perf_counter()
    for k, (split, clase, path) in enumerate(clips, start=1):
        cdir = out / "clips" / clip_id(split, clase, path)
        cached = cdir / "result.json"
        if cached.exists() and not args.force:
            results.append(load_result(cached))
            continue
        r = analyze_clip(
            split, clase, path, cfg["root"], cdir, backend, pose_backend, cfgs, width,
        )  # fmt: skip
        results.append(r)
        el = time.perf_counter() - t0
        print(
            f"[{k}/{len(clips)}] {clase:>18} -> {r.pred:<18} ({r.seconds:.1f} s, total {el:.0f} s)",
            flush=True,
        )

    if args.no_report:
        print(f"{len(results)} clips cached under {out / 'clips'}")
        return 0
    write_results_csv(out / "resultados.csv", results, cfg)
    write_confusion(out, results, cfg)
    write_summary(out / "resumen.md", results, cfg)
    n_review = write_review_html(
        out / "revisar.html", results, cfg, cfg["root"], load_corrections(cfg["corrections"])
    )
    for row in per_class(results, cfg):
        print(f"{row['clase']:>18}  n={row['n']:<4} estricto {row['acierto_estricto']:.0%}  "
              f"amplio {row['acierto_amplio']:.0%}  pose {row['cobertura_pose']:.0%}")  # fmt: skip
    print(f"{n_review} clips to review: {out / 'revisar.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
