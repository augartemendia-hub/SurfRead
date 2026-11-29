"""R4: train the pose-sequence manoeuvre classifier and compare it with the rules.

    uv run python scripts/train_maneuver_model.py [--cache out/eval_hf] [--pesos models/x.pt]

Needs the per-clip cache of ``scripts/eval_hf_dataset.py`` for the train, val and test
splits (``--split train --split val --split test --no-report``). Trains on train, keeps
the epoch with the best validation balanced accuracy, then scores rules / pose /
ensemble on test. Writes ``models/maneuver_pose.pt`` (never published) and
``out/eval_hf/modelo_pose/`` (internal use only: third-party clips, see CLAUDE.md).
No API calls; runs on the CPU in a few minutes.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from typing import Any

from surfread.config import load_config, resolve_repo_path
from surfread.eval_hf import (
    NO_TRACK,
    ClipResult,
    load_eval_config,
    load_split_clips,
    per_class,
    write_confusion,
)
from surfread.maneuvers.learned import (
    FloatArray,
    PoseClassifier,
    combine,
    frame_features,
    from_dir,
    train,
)


def load_split(
    split: str, cfg: dict[str, Any], mcfg: dict[str, Any], classes: list[str]
) -> tuple[list[FloatArray | None], list[int], list[ClipResult]]:
    """(per-frame features or None without a track, labels, rule results) of one split."""
    seqs: list[FloatArray | None] = []
    for it in (items := load_split_clips(split, cfg, classes)):
        c = from_dir(it.out_dir) if it.result.pred != NO_TRACK else None
        seqs.append(frame_features(c, mcfg) if c is not None else None)
    return seqs, [it.label for it in items], [it.result for it in items]


def _tracked(seqs: list[FloatArray | None], ys: list[int]) -> tuple[list[FloatArray], list[int]]:
    """Only the clips with a tracked surfer (the others have no sequence to learn from)."""
    pairs = [(s, y) for s, y in zip(seqs, ys, strict=True) if s is not None]
    return [s for s, _ in pairs], [y for _, y in pairs]


def main() -> int:
    import argparse
    from pathlib import Path

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, help="per-clip cache folder (default: config `out`)")
    ap.add_argument("--pesos", type=Path, help="where to save the weights (default: config)")
    args = ap.parse_args()
    cfg = load_eval_config()
    if args.cache is not None:
        cfg["out"] = resolve_repo_path(str(args.cache))
    mcfg = load_config("maneuver_model")
    if args.pesos is not None:
        mcfg["weights"] = str(args.pesos)
    classes = sorted(mcfg["label_map"])
    out = cfg["out"] / "modelo_pose"
    out.mkdir(parents=True, exist_ok=True)

    tr_s, tr_y, _ = load_split("train", cfg, mcfg, classes)
    va_s, va_y, _ = load_split("val", cfg, mcfg, classes)
    te_s, _te_y, te_rules = load_split("test", cfg, mcfg, classes)
    tr_s2, tr_y2 = _tracked(tr_s, tr_y)
    va_s2, va_y2 = _tracked(va_s, va_y)
    print(f"train {len(tr_s2)} · val {len(va_s2)} · test {len(te_s)} clips · classes {classes}")
    if not tr_s2 or not va_s2:
        print(
            "error: no cached train/val clips (run scripts/eval_hf_dataset.py first)",
            file=sys.stderr,
        )
        return 2
    model, hist = train(tr_s2, tr_y2, va_s2, va_y2, classes, mcfg, log=print)
    weights = resolve_repo_path(str(mcfg["weights"]))
    model.save(weights)
    print(f"weights: {weights}")
    (out / "historial.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")

    # ---- test: rules vs pose vs ensemble
    loaded = PoseClassifier.load(weights)
    by_mode: dict[str, list[ClipResult]] = {"reglas": [], "pose": [], "ensemble": []}
    for feats, r in zip(te_s, te_rules, strict=True):
        by_mode["reglas"].append(r)
        if feats is None:  # no surfer tracked: every method fails alike
            by_mode["pose"].append(r)
            by_mode["ensemble"].append(r)
            continue
        pred = loaded.predict_features(feats)
        for mode in ("pose", "ensemble"):
            label, why = combine(r.pred, pred, mode, mcfg)
            by_mode[mode].append(replace(r, pred=label, reasons=[why]))

    lines = [
        "# R4: reglas vs modelo de pose vs ensemble (test, SOLO USO INTERNO)",
        "",
        f"Entrenado con {len(tr_s2)} clips de train, elegido con {len(va_s2)} de val; "
        f"medido en {len(te_s)} de test. Acierto amplio (config/eval_hf.yaml).",
        "",
        "| clase | n | reglas | pose | ensemble |",
        "|---|---|---|---|---|",
    ]
    tables = {m: {row["clase"]: row for row in per_class(rs, cfg)} for m, rs in by_mode.items()}
    for cls in tables["reglas"]:
        row = [tables[m][cls]["acierto_amplio"] for m in ("reglas", "pose", "ensemble")]
        n = tables["reglas"][cls]["n"]
        lines.append(f"| {cls} | {n} | " + " | ".join(f"{100 * v:.0f} %" for v in row) + " |")
    best_val = max(h["val_bal_acc"] for h in hist)
    lines += ["", f"Mejor acierto equilibrado en val: {100 * best_val:.0f} %."]
    (out / "resumen.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for mode in ("pose", "ensemble"):
        d = out / mode
        d.mkdir(exist_ok=True)
        write_confusion(d, by_mode[mode], cfg)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
