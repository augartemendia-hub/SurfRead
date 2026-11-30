from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from surfread.cli import main
from surfread.coach.traits import NO_EVALUABLE, TraitContext, judge_phase, run_traits
from surfread.config import load_config
from surfread.phases import Phase, PhaseResult, PhaseSignals, Sequence
from surfread.pose import KEYPOINTS, KP, PoseResult, Stance, compute_signals
from surfread.synthetic import stick_figure

N = 30
KF = 15

ALLOWED = {
    "buena_compresion", "cadera_alta_en_compresion", "recepcion_compacta",
    "piernas_rectas_en_recepcion", "contrarrotacion", "rotacion_conjunta",
    "brazo_delantero_alto", "brazo_delantero_eje", "brazo_trasero_atras",
    "peso_fuera_de_curva", "cadera_dentro_de_curva", "mirada_tarde", "bombeo_largo",
    "giro_cortado", "recepcion_completada", "tabla_cruzada_final", "aterriza_centrado",
    "aterriza_atras", "cutback_con_rebote", "giro_con_potencia", "giro_sin_agua", NO_EVALUABLE,
}  # fmt: skip


@pytest.fixture()
def cfg() -> dict[str, Any]:
    return load_config("coach")


def _pose(
    edit: Callable[[int, np.ndarray], None] | None = None,
    depth: float = 0.5,
    conf: float = 0.9,
    stance: str = "regular",
) -> PoseResult:
    """N frames of the synthetic regular-footer (travelling image-left), edited per frame."""
    kps = np.stack([stick_figure(200, 200, 100, depth) for _ in range(N)])
    for i in range(N):
        if edit is not None:
            edit(i, kps[i])
    c = np.full((N, len(KEYPOINTS)), conf)
    sig = compute_signals(kps)
    return PoseResult("test", np.arange(N), kps.copy(), c, kps, np.ones(N, bool), sig,
                      Stance(stance, 1.0, N))  # fmt: skip


def _ctx(pose: PoseResult, cfg: dict[str, Any], baseline_hip: float = 1.0,
         sig: PhaseSignals | None = None) -> TraitContext:  # fmt: skip
    return TraitContext(pose, sig, baseline_hip, pose.stance.label, -1.0, 30.0, cfg)


def _tags(
    ctx: TraitContext, nombre: str, prev: Phase | None = None, nxt: Phase | None = None
) -> dict[str, str]:
    traits = judge_phase(ctx, Phase(1, nombre, 0, N - 1, KF, "test"), prev, nxt)
    return {t.grupo: t.etiqueta for t in traits}


def _hip(pose: PoseResult) -> float:
    return float(np.nanmedian(pose.signals["hip_height"]))


def test_compression_vs_trimming(cfg: dict[str, Any]) -> None:
    upright = _pose(depth=0.0)
    crouched = _pose(depth=1.0)
    base = _hip(upright)
    assert _tags(_ctx(crouched, cfg, base), "compresion")["compresion"] == "buena_compresion"
    assert (
        _tags(_ctx(upright, cfg, base), "compresion")["compresion"] == "cadera_alta_en_compresion"
    )


def test_landing_legs(cfg: dict[str, Any]) -> None:
    def straighten(_i: int, p: np.ndarray) -> None:
        for side in ("l", "r"):
            p[KP[f"{side}_knee"]] = (p[KP[f"{side}_hip"]] + p[KP[f"{side}_ankle"]]) / 2

    assert _tags(_ctx(_pose(depth=1.0), cfg), "recepcion")["recepcion"] == "recepcion_compacta"
    assert (
        _tags(_ctx(_pose(straighten), cfg), "recepcion")["recepcion"]
        == "piernas_rectas_en_recepcion"
    )


def test_front_arm(cfg: dict[str, Any]) -> None:
    def arm_up(_i: int, p: np.ndarray) -> None:  # regular: the left arm is the front arm
        sx, sy = p[KP["l_shoulder"]]
        p[KP["l_wrist"]] = (sx - 20, sy - 50)

    def arm_in(_i: int, p: np.ndarray) -> None:
        p[KP["l_wrist"]] = (p[KP["l_hip"]] + p[KP["l_shoulder"]]) / 2 + (0, 5)

    assert (
        _tags(_ctx(_pose(arm_up), cfg), "compresion")["brazo_delantero"] == "brazo_delantero_alto"
    )
    assert _tags(_ctx(_pose(arm_in), cfg), "compresion")["brazo_delantero"] == "brazo_delantero_eje"
    unknown = _pose(arm_up, stance="unknown")
    assert _tags(_ctx(unknown, cfg), "compresion")["brazo_delantero"] == NO_EVALUABLE


def test_rear_arm_behind(cfg: dict[str, Any]) -> None:
    def arm_back(_i: int, p: np.ndarray) -> None:  # travelling left: behind = +x
        hx, hy = (p[KP["l_hip"]] + p[KP["r_hip"]]) / 2
        p[KP["r_wrist"]] = (hx + 60, hy - 10)

    assert _tags(_ctx(_pose(arm_back), cfg), "giro")["brazo_trasero"] == "brazo_trasero_atras"


def _rotate(p: np.ndarray, a: str, b: str, deg: float, half: float) -> None:
    c = (p[KP[a]] + p[KP[b]]) / 2
    r = np.radians(deg)
    v = np.array([np.cos(r), np.sin(r)]) * half
    p[KP[a]], p[KP[b]] = c - v, c + v


def test_counter_rotation_vs_joint_rotation(cfg: dict[str, Any]) -> None:
    def counter(i: int, p: np.ndarray) -> None:
        t = (i - KF) * 4.0
        _rotate(p, "l_shoulder", "r_shoulder", t, 15)
        _rotate(p, "l_hip", "r_hip", -t, 12)

    def joint(i: int, p: np.ndarray) -> None:
        t = (i - KF) * 4.0
        _rotate(p, "l_shoulder", "r_shoulder", t, 15)
        _rotate(p, "l_hip", "r_hip", t, 12)

    assert _tags(_ctx(_pose(counter), cfg), "giro")["rotacion"] == "contrarrotacion"
    assert _tags(_ctx(_pose(joint), cfg), "giro")["rotacion"] == "rotacion_conjunta"


def test_weight_over_or_outside_the_feet(cfg: dict[str, Any]) -> None:
    def hips_out(_i: int, p: np.ndarray) -> None:
        lo = min(p[KP["l_ankle"]][0], p[KP["r_ankle"]][0])
        for k in ("l_hip", "r_hip", "hip"):
            p[KP[k]][0] = lo - 25

    assert _tags(_ctx(_pose(), cfg), "bottom_turn")["peso"] == "cadera_dentro_de_curva"
    assert _tags(_ctx(_pose(hips_out), cfg), "bottom_turn")["peso"] == "peso_fuera_de_curva"


def test_low_confidence_is_not_evaluable(cfg: dict[str, Any]) -> None:
    pose = _pose(depth=1.0, conf=0.1)
    tags = _tags(_ctx(pose, cfg, _hip(_pose(depth=0.0))), "compresion")
    assert tags == {"compresion": NO_EVALUABLE, "brazo_delantero": NO_EVALUABLE}


def test_turn_cut_short(cfg: dict[str, Any]) -> None:
    up = np.linspace(2.0, 1.0, N)  # still climbing at the end: hardly turned
    sig = PhaseSignals(0, 30.0, np.zeros(N), up, np.full(N, 1.0), np.zeros(N), np.zeros(N))
    prev, nxt = Phase(0, "subida_al_labio", 0, 5, 2, "t"), Phase(2, "recepcion", 25, 29, 27, "t")
    assert _tags(_ctx(_pose(), cfg, sig=sig), "giro", prev, nxt)["giro"] == "giro_cortado"
    full = PhaseSignals(0, 30.0, np.zeros(N), np.linspace(2.0, -2.0, N), np.full(N, 0.2),
                        np.zeros(N), np.zeros(N))  # fmt: skip
    assert "giro" not in _tags(_ctx(_pose(), cfg, sig=full), "giro", prev, nxt)


def test_confidences_are_bounded(cfg: dict[str, Any]) -> None:
    ctx = _ctx(_pose(depth=1.0), cfg, _hip(_pose(depth=0.0)))
    for nombre in cfg["traits"]["phase_groups"]:
        for t in judge_phase(ctx, Phase(1, nombre, 0, N - 1, KF, "t")):
            assert t.etiqueta in ALLOWED and 0.0 <= t.confianza <= 1.0


def test_run_traits_without_pose(tmp_path: Path, cfg: dict[str, Any]) -> None:
    seq = Sequence(1, "snap", [1], ["snap"], 0, 29, [Phase(1, "compresion", 0, 29, 10, "t")])
    res = run_traits(tmp_path, cfg, PhaseResult([seq]), None, None, float("nan"), -1.0, 30.0)
    assert {t.etiqueta for t in res.by_phase[(1, 1)]} == {NO_EVALUABLE}
    assert (tmp_path / "traits.json").is_file()


def test_traits_on_synthetic_clip(sample_video: Path, tmp_path: Path) -> None:
    out = tmp_path / "r"
    assert main(["analyze", str(sample_video), "--out", str(out), "--detector", "blob"]) == 0
    data = json.loads((out / "traits.json").read_text())
    tags = [e for s in data["sequences"] for p in s["phases"] for e in p["etiquetas"]]
    assert tags, "the synthetic surfer should get at least one trait"
    for e in tags:
        assert e["etiqueta"] in ALLOWED and 0.0 <= e["confianza"] <= 1.0
    # Its top turn is a short one (snap with the face-fraction segmentation; re-entry with
    # its "recepcion_compacta" landing before, when the segment was longer).
    first = data["sequences"][0]
    seq1 = {e["etiqueta"] for p in first["phases"] for e in p["etiquetas"]}
    assert first["maniobra"] in {"snap", "reentry", "top_turn", "aereo"} and seq1


# ---------------------------------------------------------------- R3


def test_interpolated_keypoints_lower_confidence(cfg: dict[str, Any]) -> None:
    from dataclasses import replace

    crouched = _pose(depth=1.0)
    base = _hip(_pose(depth=0.0))
    clean = judge_phase(_ctx(crouched, cfg, base), Phase(1, "compresion", 0, N - 1, KF, "t"))
    mask = np.zeros((N, len(KEYPOINTS)), bool)
    mask[:, [KP["l_knee"], KP["r_knee"], KP["l_ankle"], KP["r_ankle"]]] = True  # half the core
    filled = replace(crouched, interpolated=mask)
    disc = judge_phase(_ctx(filled, cfg, base), Phase(1, "compresion", 0, N - 1, KF, "t"))
    a = next(t for t in clean if t.grupo == "compresion")
    b = next(t for t in disc if t.grupo == "compresion")
    assert a.etiqueta == b.etiqueta == "buena_compresion"
    pen = float(cfg["traits"]["interp_penalty"])
    assert b.confianza == pytest.approx(a.confianza * (1 - pen * 0.5), abs=0.002)
    assert b.medidas["interpolado"] == 0.5


def _hidden_landing(standing_after: bool = True) -> PoseResult:
    """Upright before and after; legs missing (no pose) around the landing keyframe."""

    def edit(i: int, k: np.ndarray) -> None:
        if 11 <= i <= 19:
            k[[KP["l_knee"], KP["r_knee"], KP["l_ankle"], KP["r_ankle"]]] = np.nan
        if i > 19 and not standing_after:  # lying flat after the landing: fell
            hip = (k[KP["l_hip"]] + k[KP["r_hip"]]) / 2
            d = k - hip
            k[:] = hip + np.stack([d[:, 1], -d[:, 0]], axis=1)

    p = _pose(edit, depth=0.0)
    p.valid[11:20] = False
    return p


def test_landing_inferred_when_hidden(cfg: dict[str, Any]) -> None:
    cfg["traits"]["window_s"] = 4 / 30  # landing window = frames 11..19
    cfg["traits"]["groups"]["recepcion"].update(infer_pre_s=0.3, infer_post_s=0.3)
    ok = judge_phase(_ctx(_hidden_landing(), cfg), Phase(1, "recepcion", 0, N - 1, KF, "t"))
    t = next(t for t in ok if t.grupo == "recepcion")
    assert t.etiqueta == "recepcion_completada" and 0 < t.confianza <= 0.6
    assert t.medidas["de_pie_antes"] >= 0.7 and t.medidas["de_pie_despues"] >= 0.7
    fell = judge_phase(_ctx(_hidden_landing(False), cfg),
                       Phase(1, "recepcion", 0, N - 1, KF, "t"))  # fmt: skip
    assert next(t for t in fell if t.grupo == "recepcion").etiqueta == NO_EVALUABLE
