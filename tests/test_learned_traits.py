"""R9: learned trait models (synthetic annotations): data join, fitting, CV, combination."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from surfread.coach.learned_traits import (
    Example,
    LearnedTraits,
    TraitModel,
    cohen_kappa,
    consensus,
    examples,
    fit_logistic,
    fit_threshold,
    fit_tree,
    prf,
    read_features,
    train_tag,
)
from surfread.coach.traits import Trait, run_traits
from surfread.config import load_config
from surfread.phases import Phase, PhaseResult, Sequence

TAG = "recepcion_compacta"


@pytest.fixture()
def cfg() -> dict[str, Any]:
    c = load_config("coach")
    c["traits"]["learned"]["min_examples"] = 8
    return c


def _ex(n: int = 40, thr: float = 30.0, seed: int = 0) -> list[Example]:
    """Coaches call the landing compact when the knee bends more than ``thr`` degrees
    (the rule says 35): the learned threshold should move towards 30."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        knee = float(rng.uniform(5, 60))
        out.append(Example(f"clip{i % 8}", str(i), "recepcion", {"rodilla": knee},
                           int(knee >= 35), int(knee >= thr)))  # fmt: skip
    return out


def test_consensus_majority_and_ties() -> None:
    rows = [
        {"clip": "a", "secuencia": "1", "fase": "f", "etiqueta": TAG, "valor": v, "anotador": w}
        for v, w in (("si", "x"), ("si", "y"), ("no", "z"))
    ] + [
        {"clip": "b", "secuencia": "1", "fase": "f", "etiqueta": TAG, "valor": v, "anotador": w}
        for v, w in (("si", "x"), ("no", "y"), ("no_se_ve", "z"))
    ]  # fmt: skip
    c = consensus(rows)
    assert c[("a", "1", "f", TAG)] == 1
    assert ("b", "1", "f", TAG) not in c  # tie


def test_examples_join_features_and_labels() -> None:
    feats = [
        {"clip": "a", "secuencia": "1", "fase": "recepcion", "grupo": "recepcion",
         "etiqueta_regla": TAG, "medidas": {"rodilla": 40.0, "interpolado": 0.1}},
        {"clip": "a", "secuencia": "2", "fase": "recepcion", "grupo": "recepcion",
         "etiqueta_regla": "no_evaluable", "medidas": {}},
    ]  # fmt: skip
    labels = {("a", "1", "recepcion", TAG): 1, ("a", "2", "recepcion", TAG): 0}
    ex = examples(feats, labels, TAG)
    assert len(ex) == 1 and ex[0].x == {"rodilla": 40.0} and ex[0].rule == 1 and ex[0].y == 1


def test_fitters_learn_the_coach_threshold() -> None:
    ex = _ex()
    m = fit_threshold(ex, ["rodilla"], TAG)
    assert m.kind == "threshold" and 25 <= m.params["thr"] <= 35 and m.params["sign"] > 0
    for fit in (fit_threshold, fit_logistic, fit_tree):
        model = fit(ex, ["rodilla"], TAG)
        assert model.proba({"rodilla": 55.0}) > 0.5 > model.proba({"rodilla": 10.0})  # type: ignore[operator]
    assert fit_threshold(ex, ["rodilla"], TAG).proba({}) is None  # measure missing


def test_train_tag_beats_the_rule_with_clip_cv(cfg: dict[str, Any], tmp_path: Path) -> None:
    ex = _ex(n=80)
    model = train_tag(ex, TAG, cfg)
    assert model is not None
    assert model.cv["f1"] >= model.cv["rule_f1"]
    assert model.cv["n_clips"] == 8
    model.save(tmp_path / f"{TAG}.json")
    again = TraitModel.load(tmp_path / f"{TAG}.json")
    assert again.proba({"rodilla": 50.0}) == pytest.approx(model.proba({"rodilla": 50.0}))
    # Too few examples, or a single clip → no model.
    assert train_tag(ex[:5], TAG, cfg) is None
    one_clip = [Example("c", e.secuencia, e.fase, e.x, e.rule, e.y) for e in ex]
    assert train_tag(one_clip, TAG, cfg) is None


def test_metrics() -> None:
    assert prf([1, 1, 0, 0], [1, 0, 0, 1]) == {"precision": 0.5, "recall": 0.5, "f1": 0.5}
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0.0


def _models(cfg: dict[str, Any], mode: str) -> LearnedTraits:
    m = TraitModel(TAG, "threshold", ["rodilla"], {"thr": 30.0, "sign": 1.0, "scale": 2.0})
    return LearnedTraits({TAG: m}, mode, cfg)


def test_combination_modes(cfg: dict[str, Any]) -> None:
    rule_no = Trait("recepcion", "", 0.0, "intermedio", {"rodilla": 33.0})  # rule: < 35
    rule_yes = Trait("recepcion", TAG, 0.6, "", {"rodilla": 50.0})
    phase = Phase(1, "recepcion", 0, 10, 5, "t")
    # learned: the model decides.
    t = _models(cfg, "learned").combine(rule_no, None, phase)
    assert t.etiqueta == TAG and "p_modelo" in t.medidas
    # hybrid, agreement → more confident.
    t = _models(cfg, "hybrid").combine(rule_yes, None, phase)
    assert t.etiqueta == TAG and t.confianza > 0.6
    # hybrid, disagreement with a sure model (p ≈ 0.82 at 33°) → the model wins.
    t = _models(cfg, "hybrid").combine(rule_no, None, phase)
    assert t.etiqueta == TAG
    # hybrid, disagreement with an unsure model → rule stays, review entry.
    lt = _models(cfg, "hybrid")
    t = lt.combine(Trait("recepcion", "", 0.0, "", {"rodilla": 31.0}), None, phase)
    assert t.etiqueta == "" and len(lt.review) == 1 and lt.review[0]["modelo"] == TAG
    # Not evaluable stays not evaluable; groups without models are untouched.
    ne = Trait("recepcion", "no_evaluable", 0.0, "piernas poco visibles")
    assert _models(cfg, "hybrid").combine(ne, None, phase) is ne
    other = Trait("peso", "peso_fuera_de_curva", 0.5, "", {"fuera_de_base": 0.3})
    assert _models(cfg, "hybrid").combine(other, None, phase) is other
    with pytest.raises(ValueError):
        LearnedTraits({}, "rules", cfg)


def test_run_traits_writes_features(cfg: dict[str, Any], tmp_path: Path) -> None:
    from surfread.pose import KEYPOINTS, PoseResult, Stance, compute_signals
    from surfread.synthetic import stick_figure

    n = 30
    kps = np.stack([stick_figure(200, 200, 100, 1.0) for _ in range(n)])
    conf = np.full((n, len(KEYPOINTS)), 0.9)
    pose = PoseResult("t", np.arange(n), kps.copy(), conf, kps, np.ones(n, bool),
                      compute_signals(kps), Stance("regular", 1.0, n))  # fmt: skip
    seq = Sequence(1, "snap", [1], ["snap"], 0, n - 1, [Phase(1, "recepcion", 0, n - 1, 15, "t")])
    res = run_traits(tmp_path, cfg, PhaseResult([seq]), pose, None, 1.0, -1.0, 30.0,
                     clip="Video_X")  # fmt: skip
    assert res.features_path is not None
    rows = read_features([res.features_path])
    assert rows and rows[0]["clip"] == "Video_X" and rows[0]["fase"] == "recepcion"
    with res.features_path.open(encoding="utf-8") as f:
        assert "medidas" in next(csv.reader(f))
