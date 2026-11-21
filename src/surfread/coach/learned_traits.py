"""R9: trait tags learned from coach annotations, combined with the rule verdicts.

Data
    *features*: ``traits_features.csv`` of every run (one row per sequence, phase and
    group: the rule verdict and every measure, see :func:`surfread.coach.traits.write_features`);
    *labels*: ``data/labels/traits.csv`` from the annotation page
    (``scripts/annotate_traits.py``): clip, secuencia, fase, fotograma, etiqueta,
    valor (si | no | no_se_ve), anotador. Several annotators → majority (ties dropped).

Models per tag, from least to most complex, all explainable (numpy only):

1. **threshold** on one measure (the best single measure by Youden's J, both
   directions) — the learned version of the rule threshold;
2. **logistic** regression on the group's measures (standardised, L2);
3. **tree**: a depth-2 decision tree (feature importance = impurity decrease).

Each is scored with cross-validation **grouped by clip** (never frames of one clip in
train and test); the best F1 wins, the simpler one on ties. Models are JSON files in
``models/traits/<tag>.json`` with their CV metrics and importances.

Combination (``traits.mode`` / ``--traits``): ``rules`` ignores the models; ``learned``
lets them decide the tags they cover; ``hybrid``: agreement → higher confidence;
disagreement → the model wins only with probability ≥ ``override_p``, otherwise the
rule stays (lower confidence) and the phase goes to the review queue.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from surfread.coach.traits import GROUP_TAGS, NO_EVALUABLE, Trait

FloatArray = npt.NDArray[np.float64]
LABEL_COLUMNS = ("clip", "secuencia", "fase", "fotograma", "etiqueta", "valor", "anotador")
TAG_GROUP = {tag: grp for grp, tags in GROUP_TAGS.items() for tag in tags}
_SKIP = {"interpolado"}  # bookkeeping, not a measure of the technique


# --------------------------------------------------------------------------- data


def read_labels(path: Path) -> list[dict[str, str]]:
    """Rows of ``data/labels/traits.csv``."""
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_features(paths: Iterable[Path]) -> list[dict[str, Any]]:
    """Rows of every ``traits_features.csv``, with ``medidas`` parsed."""
    rows: list[dict[str, Any]] = []
    for p in paths:
        with p.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append({**r, "medidas": json.loads(r["medidas"] or "{}")})
    return rows


def consensus(labels: list[dict[str, str]]) -> dict[tuple[str, str, str, str], int]:
    """(clip, secuencia, fase, etiqueta) → 1 / 0 by majority of the annotators who saw it
    (``no_se_ve`` ignored, ties dropped)."""
    votes: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
    for r in labels:
        if r["valor"] in ("si", "no"):
            key = (r["clip"], str(r["secuencia"]), r["fase"], r["etiqueta"])
            votes[key].append(1 if r["valor"] == "si" else 0)
    out = {}
    for k, v in votes.items():
        s = sum(v)
        if 2 * s != len(v):
            out[k] = int(2 * s > len(v))
    return out


@dataclass
class Example:
    """One phase and tag with its group's measures, the rule verdict and the coach label."""

    clip: str
    secuencia: str
    fase: str
    x: dict[str, float]
    rule: int  # the rule gave this tag
    y: int


def examples(
    features: list[dict[str, Any]], labels: dict[tuple[str, str, str, str], int], tag: str
) -> list[Example]:
    """Training rows for ``tag``: its group judged (not ``no_evaluable``) and labelled."""
    grp = TAG_GROUP[tag]
    out = []
    for r in features:
        if r["grupo"] != grp or r["etiqueta_regla"] == NO_EVALUABLE:
            continue
        key = (r["clip"], str(r["secuencia"]), r["fase"], tag)
        if key not in labels:
            continue
        x = {k: float(v) for k, v in r["medidas"].items() if k not in _SKIP}
        out.append(Example(r["clip"], str(r["secuencia"]), r["fase"], x,
                           int(r["etiqueta_regla"] == tag), labels[key]))  # fmt: skip
    return out


# --------------------------------------------------------------------------- models


def _sigmoid(z: FloatArray | float) -> Any:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


@dataclass
class TraitModel:
    """A fitted model of one tag (JSON-serialisable)."""

    tag: str
    kind: str  # threshold | logistic | tree
    features: list[str]
    params: dict[str, Any]
    cv: dict[str, float] = field(default_factory=dict)
    importance: dict[str, float] = field(default_factory=dict)
    n: int = 0

    def proba(self, x: dict[str, float]) -> float | None:
        """Probability of the tag from the group's measures (None: measures missing)."""
        v = np.array([x.get(f, math.nan) for f in self.features], dtype=np.float64)
        p = self.params
        if self.kind == "threshold":
            if not np.isfinite(v[0]):
                return None
            return float(_sigmoid(p["sign"] * (v[0] - p["thr"]) / p["scale"]))
        if self.kind == "logistic":
            v = np.where(np.isfinite(v), v, np.array(p["mean"]))
            z = (v - np.array(p["mean"])) / np.array(p["std"])
            return float(_sigmoid(float(z @ np.array(p["w"])) + p["b"]))
        node: dict[str, Any] = p["tree"]
        while "leaf" not in node:
            val = v[node["f"]]
            val = node["fill"] if not np.isfinite(val) else val
            node = node["left"] if val <= node["thr"] else node["right"]
        return float(node["leaf"])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.__dict__, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> TraitModel:
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def _matrix(ex: list[Example], feats: list[str]) -> FloatArray:
    return np.array([[e.x.get(f, math.nan) for f in feats] for e in ex], dtype=np.float64)


def fit_threshold(ex: list[Example], feats: list[str], tag: str) -> TraitModel:
    """Best single measure and cut by Youden's J (sensitivity + specificity - 1)."""
    y = np.array([e.y for e in ex])
    best = (-1.0, feats[0], 0.0, 1.0)
    for j, f in enumerate(feats):
        col = _matrix(ex, feats)[:, j]
        ok = np.isfinite(col)
        if ok.sum() < 2 or len(set(y[ok])) < 2:
            continue
        for thr in np.unique(col[ok]):
            for sign in (1.0, -1.0):
                pred = (sign * (col[ok] - thr)) >= 0
                tp = np.sum(pred & (y[ok] == 1))
                tn = np.sum(~pred & (y[ok] == 0))
                jv = tp / max(1, np.sum(y[ok] == 1)) + tn / max(1, np.sum(y[ok] == 0)) - 1
                if jv > best[0]:
                    best = (float(jv), f, float(thr), sign)
    _, f, thr, sign = best
    col = _matrix(ex, [f])[:, 0]
    scale = float(np.nanstd(col)) or 1.0
    return TraitModel(tag, "threshold", [f], {"thr": thr, "sign": sign, "scale": 0.25 * scale},
                      importance={f: 1.0}, n=len(ex))  # fmt: skip


def fit_logistic(ex: list[Example], feats: list[str], tag: str, l2: float = 1.0) -> TraitModel:
    """L2 logistic regression on standardised measures (gradient descent)."""
    xm = _matrix(ex, feats)
    y = np.array([e.y for e in ex], dtype=np.float64)
    mean = np.nanmean(xm, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    xm = np.where(np.isfinite(xm), xm, mean)
    std = xm.std(axis=0)
    std = np.where(std > 1e-9, std, 1.0)
    z = (xm - mean) / std
    w, b = np.zeros(len(feats)), 0.0
    for _ in range(2000):
        p = _sigmoid(z @ w + b)
        g = p - y
        w -= 0.1 * (z.T @ g / len(y) + l2 * w / len(y))
        b -= 0.1 * float(g.mean())
    imp = np.abs(w) / (np.abs(w).sum() or 1.0)
    return TraitModel(tag, "logistic", feats,
                      {"mean": mean.tolist(), "std": std.tolist(), "w": w.tolist(), "b": b},
                      importance={f: round(float(v), 3) for f, v in zip(feats, imp, strict=True)},
                      n=len(ex))  # fmt: skip


def _gini(y: FloatArray) -> float:
    if y.size == 0:
        return 0.0
    p = float(y.mean())
    return 2 * p * (1 - p)


def fit_tree(ex: list[Example], feats: list[str], tag: str, depth: int = 2,
             min_leaf: int = 3) -> TraitModel:  # fmt: skip
    """Depth-limited decision tree (Gini); leaves hold a smoothed positive rate."""
    xm = _matrix(ex, feats)
    y = np.array([e.y for e in ex], dtype=np.float64)
    fills = np.nanmedian(np.where(np.isfinite(xm), xm, np.nan), axis=0)
    fills = np.where(np.isfinite(fills), fills, 0.0)
    xm = np.where(np.isfinite(xm), xm, fills)
    imp = np.zeros(len(feats))

    def grow(idx: npt.NDArray[np.int64], d: int) -> dict[str, Any]:
        yy = y[idx]
        leaf = {"leaf": (yy.sum() + 1) / (yy.size + 2)}
        if d == 0 or yy.size < 2 * min_leaf or len(set(yy)) < 2:
            return leaf
        best = (0.0, -1, 0.0)
        for j in range(len(feats)):
            col = xm[idx, j]
            for thr in np.unique(col)[:-1]:
                lm = col <= thr
                if lm.sum() < min_leaf or (~lm).sum() < min_leaf:
                    continue
                gain = _gini(yy) - (lm.mean() * _gini(yy[lm]) + (~lm).mean() * _gini(yy[~lm]))
                if gain > best[0]:
                    best = (float(gain), j, float(thr))
        if best[1] < 0:
            return leaf
        gain, j, thr = best
        imp[j] += gain * yy.size
        lm = xm[idx, j] <= thr
        return {"f": j, "thr": thr, "fill": float(fills[j]),
                "left": grow(idx[lm], d - 1), "right": grow(idx[~lm], d - 1)}  # fmt: skip

    tree = grow(np.arange(len(y)), depth)
    tot = imp.sum() or 1.0
    importance = {f: round(float(v / tot), 3) for f, v in zip(feats, imp, strict=True)}
    return TraitModel(tag, "tree", feats, {"tree": tree}, importance=importance, n=len(ex))


FITTERS: dict[str, Callable[[list[Example], list[str], str], TraitModel]] = {
    "threshold": fit_threshold,
    "logistic": fit_logistic,
    "tree": fit_tree,
}


# --------------------------------------------------------------------------- metrics


def prf(y: Iterable[int], pred: Iterable[int]) -> dict[str, float]:
    """Precision, recall and F1 of the positive class."""
    ya, pa = np.array(list(y)), np.array(list(pred))
    tp = float(np.sum((ya == 1) & (pa == 1)))
    p = tp / max(1.0, float(np.sum(pa == 1)))
    r = tp / max(1.0, float(np.sum(ya == 1)))
    f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)}


def cohen_kappa(a: Iterable[int], b: Iterable[int]) -> float:
    """Cohen's kappa of two binary raters."""
    x, y = np.array(list(a)), np.array(list(b))
    if x.size == 0:
        return math.nan
    po = float(np.mean(x == y))
    pe = float(np.mean(x) * np.mean(y) + (1 - np.mean(x)) * (1 - np.mean(y)))
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


def cv_predictions(ex: list[Example], kind: str, feats: list[str], tag: str,
                   folds: int) -> list[float | None]:  # fmt: skip
    """Out-of-fold probabilities, folds grouped by clip."""
    clips = sorted({e.clip for e in ex})
    k = max(2, min(folds, len(clips)))
    fold_of = {c: i % k for i, c in enumerate(clips)}
    out: list[float | None] = [None] * len(ex)
    for f in range(k):
        train = [e for e in ex if fold_of[e.clip] != f]
        if len({e.y for e in train}) < 2:
            continue
        m = FITTERS[kind](train, feats, tag)
        for i, e in enumerate(ex):
            if fold_of[e.clip] == f:
                out[i] = m.proba(e.x)
    return out


def train_tag(ex: list[Example], tag: str, cfg: dict[str, Any]) -> TraitModel | None:
    """Fit every kind, score it with clip-grouped CV, keep the best F1 (simpler on ties)."""
    lc = cfg["traits"]["learned"]
    if len(ex) < int(lc["min_examples"]) or len({e.y for e in ex}) < 2:
        return None
    if len({e.clip for e in ex}) < 2:
        return None
    feats = sorted({k for e in ex for k in e.x})
    if not feats:
        return None
    y = [e.y for e in ex]
    scored: list[tuple[float, int, str, dict[str, float]]] = []
    for rank, kind in enumerate(lc["kinds"]):
        probs = cv_predictions(ex, kind, feats, tag, int(lc["folds"]))
        pred = [int(p is not None and p >= 0.5) for p in probs]
        m = prf(y, pred)
        scored.append((m["f1"], -rank, kind, m))
    _f1, _, kind, metrics = max(scored)
    model = FITTERS[kind](ex, feats, tag)
    rule = prf(y, [e.rule for e in ex])
    model.cv = {**metrics, "rule_f1": rule["f1"], "n_clips": float(len({e.clip for e in ex}))}
    return model


# --------------------------------------------------------------------------- combination


class LearnedTraits:
    """The fitted models and how they combine with the rules (``traits.mode``)."""

    def __init__(self, models: dict[str, TraitModel], mode: str, cfg: dict[str, Any]) -> None:
        if mode not in ("learned", "hybrid"):
            raise ValueError(f"unknown traits mode {mode!r}")
        self.models, self.mode, self.c = models, mode, cfg["traits"]["learned"]
        self.review: list[dict[str, Any]] = []

    @classmethod
    def load(cls, directory: Path, mode: str, cfg: dict[str, Any]) -> LearnedTraits:
        files = sorted(directory.glob("*.json")) if directory.is_dir() else []
        if not files:
            raise FileNotFoundError(f"no trait models in {directory}: train them with "
                                    "scripts/train_traits.py")  # fmt: skip
        return cls({m.tag: m for m in (TraitModel.load(f) for f in files)}, mode, cfg)

    def combine(self, t: Trait, ctx: Any, phase: Any) -> Trait:
        """The verdict of ``t``'s group after combining the rule with the models."""
        if t.etiqueta == NO_EVALUABLE:
            return t
        tags = [g for g in GROUP_TAGS.get(t.grupo, ()) if g in self.models]
        probs = {g: p for g in tags if (p := self.models[g].proba(t.medidas)) is not None}
        if not probs:
            return t
        best = max(probs, key=lambda g: probs[g])
        model_tag = best if probs[best] >= 0.5 else ""
        p_choice = probs[best] if model_tag else 1.0 - probs[best]
        rule_tag = t.etiqueta if t.etiqueta in tags or not t.etiqueta else None
        medidas = {**t.medidas, "p_modelo": round(probs[best], 3)}
        if rule_tag is None:  # the rule's tag has no model: nothing to compare
            return t
        maxc = float(self.c["max_conf"])
        if self.mode == "learned":
            conf = round(p_choice * maxc, 2) if model_tag else 0.0
            return replace(t, etiqueta=model_tag, confianza=conf, medidas=medidas,
                           motivo="modelo aprendido")  # fmt: skip
        if model_tag == rule_tag:
            conf = min(1.0, max(t.confianza, p_choice * maxc) + float(self.c["agree_bonus"]))
            return replace(t, confianza=round(conf, 2) if t.etiqueta else 0.0, medidas=medidas)
        if p_choice >= float(self.c["override_p"]):
            why = "modelo aprendido (gana a la regla)"
            conf = round(p_choice * maxc, 2)
            return replace(t, etiqueta=model_tag, confianza=conf, medidas=medidas, motivo=why)
        self.review.append({
            "clip": getattr(ctx, "clip", ""), "secuencia": getattr(ctx, "seq_index", 0),
            "fase": getattr(phase, "nombre", ""), "fotograma": getattr(phase, "keyframe", 0),
            "grupo": t.grupo, "etiqueta": rule_tag, "regla": rule_tag, "modelo": model_tag,
            "p_modelo": round(p_choice, 3),
        })  # fmt: skip
        conf = t.confianza * float(self.c["disagree_factor"])
        return replace(t, confianza=round(conf, 2), medidas=medidas)


def load_learned(cfg: dict[str, Any], choice: str | None = None) -> LearnedTraits | None:
    """The learned models for ``traits.mode`` (``choice`` overrides it); None for rules."""
    from surfread.config import resolve_repo_path

    mode = choice or str(cfg["traits"].get("mode", "rules"))
    if mode == "rules":
        return None
    directory = resolve_repo_path(str(cfg["traits"]["learned"]["dir"]))
    return LearnedTraits.load(directory, mode, cfg)
