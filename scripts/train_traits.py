"""R9: train the trait models from coach annotations and compare rules / learned / hybrid.

    uv run python scripts/train_traits.py --labels data/labels/traits.csv \\
        --features out/*/traits_features.csv [--out out/rasgos]

For every tag with enough labelled phases (``traits.learned.min_examples``, at least two
clips): fit threshold / logistic / tree, score them with cross-validation grouped by
clip, save the best to ``models/traits/<tag>.json`` and report, per tag, precision /
recall / F1 of the rules, the learned model and the hybrid (out-of-fold), plus Cohen's
kappa rules-vs-coaches and, with two or more annotators, coach-vs-coach. Writes
``<out>/resumen.md`` and ``<out>/metricas.json``. No API calls.

Models trained only on own or consented footage may be published; never those trained
with third-party clips (CLAUDE.md).
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

from surfread.coach.learned_traits import (
    TAG_GROUP,
    cohen_kappa,
    consensus,
    cv_predictions,
    examples,
    prf,
    read_features,
    read_labels,
    train_tag,
)
from surfread.config import load_config, resolve_repo_path


def annotator_kappa(labels: list[dict[str, str]]) -> dict[str, float]:
    """Cohen's kappa for every pair of annotators on the items both answered sí/no."""
    by: dict[str, dict[tuple[str, ...], int]] = {}
    for r in labels:
        if r["valor"] in ("si", "no"):
            k = (r["clip"], str(r["secuencia"]), r["fase"], r["etiqueta"])
            by.setdefault(r["anotador"], {})[k] = int(r["valor"] == "si")
    out = {}
    for a, b in combinations(sorted(by), 2):
        common = sorted(set(by[a]) & set(by[b]))
        if common:
            out[f"{a} vs {b}"] = cohen_kappa([by[a][k] for k in common], [by[b][k] for k in common])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", type=Path, nargs="+", required=True)
    ap.add_argument("--features", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("out/rasgos"))
    ap.add_argument("--models", type=Path, help="model folder (default: traits.learned.dir)")
    args = ap.parse_args()
    cfg = load_config("coach")
    lc = cfg["traits"]["learned"]
    labels = [r for p in args.labels for r in read_labels(p)]
    feats = read_features(args.features)
    cons = consensus(labels)
    model_dir = args.models or resolve_repo_path(str(lc["dir"]))
    args.out.mkdir(parents=True, exist_ok=True)
    report: dict[str, dict[str, object]] = {}
    for tag in sorted(TAG_GROUP):
        ex = examples(feats, cons, tag)
        if not ex:
            continue
        y = [e.y for e in ex]
        rule = [e.rule for e in ex]
        entry: dict[str, object] = {
            "n": len(ex), "clips": len({e.clip for e in ex}), "positivos": int(sum(y)),
            "reglas": prf(y, rule), "kappa_reglas": cohen_kappa(y, rule),
        }  # fmt: skip
        model = train_tag(ex, tag, cfg)
        if model is not None:
            model.save(model_dir / f"{tag}.json")
            probs = cv_predictions(ex, model.kind, model.features, tag, int(lc["folds"]))
            learned = [int(p is not None and p >= 0.5) for p in probs]
            hybrid = [
                (lp if (p is not None and max(p, 1 - p) >= float(lc["override_p"])) else e.rule)
                for e, p, lp in zip(ex, probs, learned, strict=True)
            ]
            entry.update(modelo=model.kind, importancia=model.importance,
                         aprendido=prf(y, learned), hibrido=prf(y, hybrid),
                         kappa_aprendido=cohen_kappa(y, learned))  # fmt: skip
        report[tag] = entry
    kappas = annotator_kappa(labels)
    (args.out / "metricas.json").write_text(
        json.dumps({"etiquetas": report, "kappa_entre_anotadores": kappas}, indent=2,
                   ensure_ascii=False), encoding="utf-8")  # fmt: skip
    lines = ["# R9: rasgos con reglas vs aprendidos vs híbrido (validación cruzada por clip)", "",
             "| etiqueta | n | clips | F1 reglas | F1 aprendido | F1 híbrido | modelo | κ reglas |",
             "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for tag, e in report.items():
        f1 = {k: f"{e[k]['f1']:.2f}" if k in e else "—"  # type: ignore[index]
              for k in ("reglas", "aprendido", "hibrido")}  # fmt: skip
        lines.append(
            f"| {tag} | {e['n']} | {e['clips']} | {f1['reglas']} | {f1['aprendido']} | "
            f"{f1['hibrido']} | {e.get('modelo', '—')} | {e['kappa_reglas']} |"
        )
    if kappas:
        lines += ["", "Acuerdo entre anotadores (κ): "
                  + ", ".join(f"{k} {v}" for k, v in kappas.items())]  # fmt: skip
    if not report:
        lines += ["", "Sin fases anotadas que casen con las características."]
    (args.out / "resumen.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    n_models = sum("modelo" in e for e in report.values())
    print(f"\n{n_models} model(s) in {model_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
