"""C2: qualitative traits per phase (no numbers ever reach the user).

For every phase found by C1, the trait *groups* listed for that phase in
``config/coach.yaml`` (``traits.phase_groups``) are judged on the frames around the
phase keyframe. Each group yields at most one tag:

========================  ==========================================================
group                     tags
========================  ==========================================================
compresion                buena_compresion · cadera_alta_en_compresion
recepcion                 recepcion_compacta · piernas_rectas_en_recepcion
rotacion                  contrarrotacion · rotacion_conjunta
brazo_delantero           brazo_delantero_alto · brazo_delantero_eje
brazo_trasero             brazo_trasero_atras
peso                      cadera_dentro_de_curva · peso_fuera_de_curva
mirada                    mirada_tarde
bombeo                    bombeo_largo
giro                      giro_cortado
tabla_direccion           tabla_cruzada_final                          (R2, needs board)
tabla_centro              aterriza_centrado · aterriza_atras           (R2, needs board)
tabla_espuma              cutback_con_rebote                           (R2, needs board)
potencia                  giro_con_potencia · giro_sin_agua            (R6, speed + spray)
========================  ==========================================================

R7: the camera view of each phase (:mod:`surfread.coach.view`) decides which groups can
be measured in 2-D (``vista.medible``); the others yield ``no_evaluable`` with the
reason "ángulo de cámara" instead of a wrong judgement.

The board groups (R2) use the SAM 2 board mask (:mod:`surfread.board`); without it they
yield nothing at all, so a run without board segmentation reads as before.

A group that cannot be judged (its keypoints are missing or below the confidence
threshold in too many frames, the stance is unknown, ...) yields ``no_evaluable``.
Values between the "good" and "bad" thresholds yield no tag at all.

Every tag carries a confidence in [0, 1]:
``coverage * clarity * max_conf`` where *coverage* is the share of window frames with
all needed keypoints, *clarity* grows with the distance to the threshold, and
*max_conf* caps image-plane approximations (gaze, centre of mass, 2-D rotation).
For the arms, the confidence is also scaled by how consistently the front ankle leads
in the travel direction (left/right swaps of the pose model).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from surfread.board import BoardResult
from surfread.coach.view import frame_views, measurable, phase_view
from surfread.phases import Phase, PhaseResult, PhaseSignals
from surfread.pose import CORE, KP, PoseResult

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

NO_EVALUABLE = "no_evaluable"

# Tags each group can give (the annotation page and the learned models use this).
GROUP_TAGS: dict[str, tuple[str, ...]] = {
    "compresion": ("buena_compresion", "cadera_alta_en_compresion"),
    "recepcion": ("recepcion_compacta", "piernas_rectas_en_recepcion", "recepcion_completada"),
    "rotacion": ("contrarrotacion", "rotacion_conjunta"),
    "brazo_delantero": ("brazo_delantero_alto", "brazo_delantero_eje"),
    "brazo_trasero": ("brazo_trasero_atras",),
    "peso": ("cadera_dentro_de_curva", "peso_fuera_de_curva"),
    "mirada": ("mirada_tarde",),
    "bombeo": ("bombeo_largo",),
    "giro": ("giro_cortado",),
    "tabla_direccion": ("tabla_cruzada_final",),
    "tabla_centro": ("aterriza_centrado", "aterriza_atras"),
    "tabla_espuma": ("cutback_con_rebote",),
    "potencia": ("giro_con_potencia", "giro_sin_agua"),
}


@dataclass(frozen=True)
class Trait:
    """One judgement of one group in one phase."""

    grupo: str
    etiqueta: str  # a tag, or "no_evaluable"
    confianza: float
    motivo: str = ""  # internal note (e.g. why it was not evaluable); never shown as is
    medidas: dict[str, float] = field(default_factory=dict)  # internal, for debugging


@dataclass
class TraitContext:
    """Everything the group judges need, indexed by ride frame (0 = ``pose.frames[0]``)."""

    pose: PoseResult
    sig: PhaseSignals | None
    baseline_hip: float
    stance: str  # regular | goofy | unknown
    travel_sign: float  # +1: rides towards image-right, -1: image-left
    fps: float
    cfg: dict[str, Any]
    n_pumps: float = 0.0
    norms: dict[str, Any] | None = None  # config/norms.yaml (R1)
    maniobra: str = "otra"  # coach manoeuvre of the sequence being judged
    fase: str = ""  # phase being judged
    board: BoardResult | None = None  # R2, aligned with ``pose.frames``
    board_sig: dict[str, FloatArray] | None = None  # R2 :func:`surfread.board.board_signals`
    power_sig: dict[str, FloatArray] | None = None  # R6 coach.outcome.power_signals
    phase_start: int = 0  # ride frame where the judged phase starts (R6 water baseline)
    views: npt.NDArray[np.str_] | None = None  # R7 per-frame camera view (coach.view)
    vista: str = "desconocida"  # R7 view of the phase being judged
    learned: Any = None  # R9 coach.learned_traits.LearnedTraits (traits.mode learned|hybrid)
    clip: str = ""  # R9 clip id (features, review queue)
    seq_index: int = 0  # R9 sequence being judged

    @property
    def start(self) -> int:
        return int(self.pose.frames[0])


# --------------------------------------------------------------------------- helpers


def _ok(ctx: TraitContext, sl: slice, names: list[str]) -> BoolArray:
    """Frames of ``sl`` where every keypoint in ``names`` is present and confident."""
    tc = ctx.cfg["traits"]
    default = float(tc["min_keypoint_conf"])
    overrides: dict[str, float] = dict(tc.get("min_conf_overrides") or {})
    idx = [KP[n] for n in names]
    thr = np.array([float(overrides.get(n, default)) for n in names])
    present = np.isfinite(ctx.pose.keypoints[sl][:, idx, 0]).all(axis=1)
    confident = (ctx.pose.conf[sl][:, idx] >= thr).all(axis=1)
    return np.asarray(present & confident)


def _pt(ctx: TraitContext, sl: slice, name: str) -> FloatArray:
    return np.asarray(ctx.pose.keypoints[sl][:, KP[name], :], dtype=np.float64)


def _mid(ctx: TraitContext, sl: slice, a: str, b: str) -> FloatArray:
    return (_pt(ctx, sl, a) + _pt(ctx, sl, b)) / 2.0


def _torso_len(ctx: TraitContext, sl: slice) -> FloatArray:
    sh = _mid(ctx, sl, "l_shoulder", "r_shoulder")
    hp = _mid(ctx, sl, "l_hip", "r_hip")
    return np.asarray(np.linalg.norm(sh - hp, axis=1))


def unreliable_pose(ctx: TraitContext, sl: slice, arms: bool = False) -> str | None:
    """Reason why the pose model should not be trusted in this window, or None.

    - an inverted body (torso far from vertical): pose models are trained mostly on
      upright people and misplace limbs upside down;
    - for arm traits, both wrists predicted on top of each other (a typical failure).
    """
    tc = ctx.cfg["traits"]
    torso = ctx.pose.signals["torso_angle"][sl]
    if np.isfinite(torso).any() and float(np.nanmedian(torso)) > float(tc["inverted_torso_deg"]):
        return "cuerpo invertido: la pose no es fiable"
    if arms:
        gap = np.linalg.norm(
            _pt(ctx, sl, "l_wrist") - _pt(ctx, sl, "r_wrist"), axis=1
        ) / _torso_len(ctx, sl)
        ok = np.isfinite(gap)
        if ok.any() and float(np.mean(gap[ok] < float(tc["wrists_collapsed"]))) > 0.5:
            return "muñecas confundidas por el modelo de pose"
    return None


def _clarity(value: float, threshold: float, span: float) -> float:
    """0.5 right at the threshold, 1.0 once ``span`` away from it."""
    if not math.isfinite(value) or span <= 0:
        return 0.5
    return float(min(1.0, 0.5 + 0.5 * abs(value - threshold) / span))


def _conf(coverage: float, clarity: float, max_conf: float) -> float:
    return round(float(coverage * clarity * max_conf), 2)


def _tag(
    group: str,
    tag: str,
    coverage: float,
    value: float,
    threshold: float,
    span: float,
    max_conf: Any,
    medidas: dict[str, float],
) -> Trait:
    """A tag whose confidence grows with coverage and distance to its threshold."""
    conf = _conf(coverage, _clarity(value, threshold, span), float(max_conf))
    return Trait(group, tag, conf, medidas=medidas)


def _not_eval(group: str, why: str) -> Trait:
    return Trait(group, NO_EVALUABLE, 0.0, why)


def _sides(ctx: TraitContext) -> tuple[str, str] | None:
    """(front side, rear side) prefixes from the stance, e.g. ("r_", "l_") for goofy."""
    if ctx.stance == "regular":
        return "l_", "r_"
    if ctx.stance == "goofy":
        return "r_", "l_"
    return None


def _lead_consistency(ctx: TraitContext, sl: slice, front: str, rear: str) -> float:
    """Share of frames where the front ankle is ahead in the travel direction."""
    fa, ra = _pt(ctx, sl, f"{front}ankle"), _pt(ctx, sl, f"{rear}ankle")
    lead = (fa[:, 0] - ra[:, 0]) * ctx.travel_sign
    ok = np.isfinite(lead)
    return float(np.mean(lead[ok] > 0)) if ok.any() else 0.0


# --------------------------------------------------------------------------- groups


def norm_for(
    norms: dict[str, Any] | None, maniobra: str, fase: str, medida: str
) -> tuple[float, float] | None:
    """(bueno, malo) of ``medida`` for this manoeuvre and phase from ``config/norms.yaml``:
    the manoeuvre's own entry, else ``comun``; None if there is none."""
    if not norms:
        return None
    for table in ((norms.get("maniobras") or {}).get(maniobra) or {}, norms.get("comun") or {}):
        entry = (table.get(fase) or {}).get(medida)
        if entry:
            return float(entry["bueno"]), float(entry["malo"])
    return None


def judge_compresion(ctx: TraitContext, sl: slice) -> Trait:
    why = unreliable_pose(ctx, sl, arms=False)
    if why is not None:
        return _not_eval("compresion", why)
    g = ctx.cfg["traits"]["groups"]["compresion"]
    ok = _ok(ctx, sl, ["l_shoulder", "r_shoulder", "l_hip", "r_hip", "l_ankle", "r_ankle"])
    cov = float(ok.mean()) if ok.size else 0.0
    if cov < float(ctx.cfg["traits"]["min_coverage"]):
        return _not_eval("compresion", "caderas o tobillos poco visibles")
    hip_min = float(np.nanmin(ctx.pose.signals["hip_height"][sl][ok]))
    norm = norm_for(ctx.norms, ctx.maniobra, ctx.fase, "cadera_min")
    m: dict[str, float] = {"cadera_min": round(hip_min, 3)}
    if norm is not None:
        m.update(norma_bueno=norm[0], norma_malo=norm[1])
        m["norma_veredicto"] = 1.0 if hip_min <= norm[0] else (-1.0 if hip_min >= norm[1] else 0.0)
    if not (math.isfinite(ctx.baseline_hip) and ctx.baseline_hip > 0):
        # No trimming of this rider to compare with (clip mode): use the norm.
        if norm is None:
            return _not_eval("compresion", "sin referencia de deslizamiento ni norma")
        nb, nm = norm
        span = float(g["norm_span"])
        if hip_min <= nb:
            return _tag("compresion", "buena_compresion", cov, hip_min, nb, span, g["max_conf"], m)
        if hip_min >= nm:
            return _tag(
                "compresion", "cadera_alta_en_compresion", cov, hip_min, nm, span, g["max_conf"], m
            )
        return Trait("compresion", "", 0.0, "intermedio (norma)", m)
    ratio = hip_min / ctx.baseline_hip
    good, bad = float(g["good_ratio"]), float(g["bad_ratio"])
    m["ratio_cadera"] = round(ratio, 3)
    if ratio <= good:
        return _tag("compresion", "buena_compresion", cov, ratio, good, 0.2, g["max_conf"], m)
    if ratio >= bad:
        return _tag(
            "compresion", "cadera_alta_en_compresion", cov, ratio, bad, 0.2, g["max_conf"], m
        )
    return Trait("compresion", "", 0.0, "intermedio", m)


def judge_recepcion(ctx: TraitContext, sl: slice) -> Trait:
    why = unreliable_pose(ctx, sl, arms=False)
    if why is not None:
        return _not_eval("recepcion", why)
    g = ctx.cfg["traits"]["groups"]["recepcion"]
    ok = _ok(ctx, sl, ["l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"])
    cov = float(ok.mean()) if ok.size else 0.0
    if cov < float(ctx.cfg["traits"]["min_coverage"]):
        return _not_eval("recepcion", "piernas poco visibles")
    knee = float(np.nanmedian(ctx.pose.signals["knee_flex"][sl][ok]))
    compact, straight = float(g["compact_deg"]), float(g["straight_deg"])
    m = {"rodilla": round(knee, 1)}
    if knee >= compact:
        return _tag("recepcion", "recepcion_compacta", cov, knee, compact, 20, g["max_conf"], m)
    if knee <= straight:
        return _tag(
            "recepcion", "piernas_rectas_en_recepcion", cov, knee, straight, 15, g["max_conf"], m
        )
    return Trait("recepcion", "", 0.0, "intermedio", m)


def _line_angle(ctx: TraitContext, sl: slice, a: str, b: str, min_len: FloatArray) -> FloatArray:
    v = _pt(ctx, sl, a) - _pt(ctx, sl, b)
    ang = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    ang[np.linalg.norm(v, axis=1) < min_len] = np.nan
    return np.asarray(ang)


def _span_change(ang: FloatArray) -> float:
    """Signed change of an angle series from its first to its last valid value."""
    ok = np.isfinite(ang)
    if ok.sum() < 2:
        return math.nan
    u = np.degrees(np.unwrap(np.radians(ang[ok])))
    return float(u[-1] - u[0])


def judge_rotacion(ctx: TraitContext, sl: slice) -> Trait:
    why = unreliable_pose(ctx, sl, arms=False)
    if why is not None:
        return _not_eval("rotacion", why)
    g = ctx.cfg["traits"]["groups"]["rotacion"]
    names = ["l_shoulder", "r_shoulder", "l_hip", "r_hip"]
    ok = _ok(ctx, sl, names)
    cov = float(ok.mean()) if ok.size else 0.0
    if cov < float(ctx.cfg["traits"]["min_coverage"]):
        return _not_eval("rotacion", "hombros o caderas poco visibles")
    min_len = float(g["min_line_frac"]) * _torso_len(ctx, sl)
    sh = _line_angle(ctx, sl, "l_shoulder", "r_shoulder", min_len)
    hp = _line_angle(ctx, sl, "l_hip", "r_hip", min_len)
    sh[~ok], hp[~ok] = np.nan, np.nan
    ds, dh = _span_change(sh), _span_change(hp)
    if not (math.isfinite(ds) and math.isfinite(dh)):
        return _not_eval("rotacion", "de perfil: no se distingue la línea de hombros o caderas")
    thr = float(g["min_change_deg"])
    m = {"giro_hombros": round(ds, 1), "giro_caderas": round(dh, 1)}
    if abs(ds) >= thr and abs(dh) >= thr and np.sign(ds) != np.sign(dh):
        weaker = min(abs(ds), abs(dh))
        return _tag("rotacion", "contrarrotacion", cov, weaker, thr, 20, g["max_conf"], m)
    if abs(ds) >= thr and abs(dh) >= thr and np.sign(ds) == np.sign(dh):
        return _tag("rotacion", "rotacion_conjunta", cov, abs(ds), thr, 20, g["max_conf"], m)
    return Trait("rotacion", "", 0.0, "sin rotación clara", m)


def judge_brazo_delantero(ctx: TraitContext, sl: slice) -> Trait:
    why = unreliable_pose(ctx, sl, arms=True)
    if why is not None:
        return _not_eval("brazo_delantero", why)
    g = ctx.cfg["traits"]["groups"]["brazo_delantero"]
    sides = _sides(ctx)
    if sides is None:
        return _not_eval("brazo_delantero", "postura desconocida")
    front, rear = sides
    names = [f"{front}shoulder", f"{front}wrist", "l_hip", "r_hip", "l_shoulder", "r_shoulder"]
    ok = _ok(ctx, sl, names)
    cov = float(ok.mean()) if ok.size else 0.0
    if cov < float(ctx.cfg["traits"]["min_coverage"]):
        return _not_eval("brazo_delantero", "brazo delantero poco visible")
    tl = _torso_len(ctx, sl)
    sh, wr = _pt(ctx, sl, f"{front}shoulder"), _pt(ctx, sl, f"{front}wrist")
    height = float(np.nanmedian(((sh[:, 1] - wr[:, 1]) / tl)[ok]))
    centre = (_mid(ctx, sl, "l_shoulder", "r_shoulder") + _mid(ctx, sl, "l_hip", "r_hip")) / 2
    dist = float(np.nanmedian((np.linalg.norm(wr - centre, axis=1) / tl)[ok]))
    cons = _lead_consistency(ctx, sl, front, rear)
    m = {
        "altura_muneca": round(height, 2),
        "distancia_cuerpo": round(dist, 2),
        "coherencia_pies": round(cons, 2),
    }
    if height >= float(g["high"]):
        hi_thr = float(g["high"])
        return _tag("brazo_delantero", "brazo_delantero_alto", cov * cons, height, hi_thr, 0.4,
                    g["max_conf"], m)  # fmt: skip
    if height <= float(g["axis"]) and dist <= float(g["axis_max_dist"]):
        ax_thr = float(g["axis"])
        return _tag("brazo_delantero", "brazo_delantero_eje", cov * cons, height, ax_thr, 0.4,
                    g["max_conf"], m)  # fmt: skip
    return Trait("brazo_delantero", "", 0.0, "intermedio", m)


def judge_brazo_trasero(ctx: TraitContext, sl: slice) -> Trait:
    why = unreliable_pose(ctx, sl, arms=True)
    if why is not None:
        return _not_eval("brazo_trasero", why)
    g = ctx.cfg["traits"]["groups"]["brazo_trasero"]
    sides = _sides(ctx)
    if sides is None:
        return _not_eval("brazo_trasero", "postura desconocida")
    front, rear = sides
    ok = _ok(ctx, sl, [f"{rear}wrist", "l_hip", "r_hip", "l_shoulder", "r_shoulder"])
    cov = float(ok.mean()) if ok.size else 0.0
    if cov < float(ctx.cfg["traits"]["min_coverage"]):
        return _not_eval("brazo_trasero", "brazo trasero poco visible")
    tl = _torso_len(ctx, sl)
    wrist_x = _pt(ctx, sl, f"{rear}wrist")[:, 0]
    hips_x = _mid(ctx, sl, "l_hip", "r_hip")[:, 0]
    behind = -(wrist_x - hips_x) * ctx.travel_sign / tl
    b = float(np.nanmedian(behind[ok]))
    cons = _lead_consistency(ctx, sl, front, rear)
    m = {"atras": round(b, 2), "coherencia_pies": round(cons, 2)}
    thr = float(g["behind"])
    if b >= thr:
        return _tag(
            "brazo_trasero", "brazo_trasero_atras", cov * cons, b, thr, 0.4, g["max_conf"], m
        )
    return Trait("brazo_trasero", "", 0.0, "acompaña", m)


def judge_peso(ctx: TraitContext, sl: slice) -> Trait:
    why = unreliable_pose(ctx, sl, arms=False)
    if why is not None:
        return _not_eval("peso", why)
    g = ctx.cfg["traits"]["groups"]["peso"]
    ok = _ok(ctx, sl, ["l_hip", "r_hip", "l_ankle", "r_ankle", "l_shoulder", "r_shoulder"])
    cov = float(ok.mean()) if ok.size else 0.0
    if cov < float(ctx.cfg["traits"]["min_coverage"]):
        return _not_eval("peso", "caderas o tobillos poco visibles")
    tl = _torso_len(ctx, sl)
    hx = _mid(ctx, sl, "l_hip", "r_hip")[:, 0]
    la, ra = _pt(ctx, sl, "l_ankle")[:, 0], _pt(ctx, sl, "r_ankle")[:, 0]
    lo, hi = np.minimum(la, ra), np.maximum(la, ra)
    out = np.maximum(lo - hx, hx - hi) / tl  # > 0: hips outside the base between the feet
    o = float(np.nanmedian(out[ok]))
    m = {"fuera_de_base": round(o, 2)}
    thr = float(g["outside"])
    if o >= thr:
        return _tag("peso", "peso_fuera_de_curva", cov, o, thr, 0.4, g["max_conf"], m)
    return _tag("peso", "cadera_dentro_de_curva", cov, o, thr, 0.4, g["max_conf"], m)


def judge_mirada(ctx: TraitContext, sl: slice) -> Trait:
    """Head turns after the shoulders: fastest head-yaw change later than fastest shoulder turn."""
    why = unreliable_pose(ctx, sl, arms=False)
    if why is not None:
        return _not_eval("mirada", why)
    g = ctx.cfg["traits"]["groups"]["mirada"]
    names = ["nose", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_hip", "r_hip"]
    ok = _ok(ctx, sl, names)
    cov = float(ok.mean()) if ok.size else 0.0
    if cov < float(ctx.cfg["traits"]["min_coverage"]) or ok.sum() < 4:
        return _not_eval("mirada", "cabeza poco visible")
    tl = _torso_len(ctx, sl)
    yaw = (_pt(ctx, sl, "nose")[:, 0] - _mid(ctx, sl, "l_ear", "r_ear")[:, 0]) / tl
    min_len = float(ctx.cfg["traits"]["groups"]["rotacion"]["min_line_frac"]) * tl
    sh = _line_angle(ctx, sl, "l_shoulder", "r_shoulder", min_len)
    yaw[~ok], sh[~ok] = np.nan, np.nan
    if np.isfinite(sh).sum() < 3 or np.isfinite(yaw).sum() < 3:
        return _not_eval("mirada", "de perfil: no se distingue el giro de hombros")
    dy = np.abs(np.gradient(np.nan_to_num(yaw, nan=float(np.nanmedian(yaw)))))
    sh_filled = np.nan_to_num(sh, nan=float(np.nanmedian(sh)))
    ds = np.abs(np.gradient(np.degrees(np.unwrap(np.radians(sh_filled)))))
    lag = (int(np.argmax(dy)) - int(np.argmax(ds))) / ctx.fps
    m = {"retraso_cabeza_s": round(lag, 3)}
    thr = float(g["lag_s"])
    if lag >= thr:
        return _tag("mirada", "mirada_tarde", cov, lag, thr, 0.2, g["max_conf"], m)
    return Trait("mirada", "", 0.0, "cabeza a tiempo", m)


def judge_bombeo(ctx: TraitContext, sl: slice) -> Trait:
    g = ctx.cfg["traits"]["groups"]["bombeo"]
    m = {"bombeos": ctx.n_pumps}
    if ctx.n_pumps >= float(g["many"]):
        return _tag(
            "bombeo", "bombeo_largo", 1.0, ctx.n_pumps, float(g["many"]), 2, g["max_conf"], m
        )
    return Trait("bombeo", "", 0.0, "pocos bombeos", m)


def judge_giro(ctx: TraitContext, turn_sl: slice) -> Trait:
    """Heading change over the whole turn (wave frame): from the previous phase's keyframe
    (the climb) to the next one's (the landing). Too small = turn cut short."""
    g = ctx.cfg["traits"]["groups"]["giro"]
    if ctx.sig is None:
        return _not_eval("giro", "sin trayectoria")
    up, along = ctx.sig.up[turn_sl], ctx.sig.along[turn_sl]
    ok = np.isfinite(up) & np.isfinite(along)
    if ok.sum() < 3:
        return _not_eval("giro", "sin trayectoria")
    head = np.unwrap(np.arctan2(up[ok], along[ok]))
    change = float(np.degrees(abs(head[-1] - head[0])))
    cov = float(ok.mean())
    m = {"cambio_rumbo": round(change, 1)}
    thr = float(g["short_deg"])
    if change < thr:
        return _tag("giro", "giro_cortado", cov, change, thr, 45, g["max_conf"], m)
    return Trait("giro", "", 0.0, "giro completo", m)


def _no_board(group: str) -> Trait:
    return Trait(group, "", 0.0, "sin tabla")


def judge_tabla_direccion(ctx: TraitContext, sl: slice) -> Trait:
    """Board crossed to the travel direction at the end of the window (the exit)."""
    g = ctx.cfg["traits"]["groups"]["tabla_direccion"]
    if ctx.board_sig is None:
        return _no_board("tabla_direccion")
    cross = ctx.board_sig["cruce_deg"][sl]
    tail = cross[int(len(cross) * (1 - float(g["end_frac"]))) :]
    ok = np.isfinite(tail)
    if ok.sum() < int(g["min_frames"]):
        return _no_board("tabla_direccion")
    val = float(np.median(tail[ok]))
    m = {"cruce_deg": round(val, 1)}
    thr = float(g["crossed_deg"])
    if val >= thr:
        cov = float(ok.mean())
        return _tag("tabla_direccion", "tabla_cruzada_final", cov, val, thr, float(g["span_deg"]),
                    g["max_conf"], m)  # fmt: skip
    return Trait("tabla_direccion", "", 0.0, "tabla alineada", m)


def com_on_board(ctx: TraitContext, sl: slice) -> FloatArray:
    """Hip (centre-of-mass proxy) projected on the board axis, in half board lengths from
    the board centre; + = towards the nose (the end away from the rear ankle). NaN where
    the board, the hip or the stance is unknown."""
    board = ctx.board
    sides = _sides(ctx)
    n = len(ctx.pose.frames[sl])
    if board is None or sides is None:
        return np.full(n, np.nan)
    rear = _pt(ctx, sl, f"{sides[1]}ankle")
    hip = _pt(ctx, sl, "hip")
    c, ends, length = board.center[sl], board.ends[sl], board.length[sl]
    d0 = np.linalg.norm(ends[:, 0] - rear, axis=1)
    d1 = np.linalg.norm(ends[:, 1] - rear, axis=1)
    nose = np.where((d0 > d1)[:, None], ends[:, 0], ends[:, 1])
    u = nose - c
    with np.errstate(invalid="ignore", divide="ignore"):
        u = u / np.linalg.norm(u, axis=1, keepdims=True)
        off = np.sum((hip - c) * u, axis=1) / (length / 2)
    return np.asarray(np.where(board.ok[sl], off, np.nan), dtype=np.float64)


def judge_tabla_centro(ctx: TraitContext, sl: slice) -> Trait:
    """Centre of mass over the middle of the board (good) or over the tail (bad)."""
    g = ctx.cfg["traits"]["groups"]["tabla_centro"]
    if ctx.board is None:
        return _no_board("tabla_centro")
    if unreliable_pose(ctx, sl) is not None:
        return _no_board("tabla_centro")
    off = com_on_board(ctx, sl)
    ok = np.isfinite(off)
    if ok.sum() < int(g["min_frames"]):
        return _no_board("tabla_centro")
    val = float(np.median(off[ok]))
    cov = float(ok.mean())
    m = {"cdm_en_tabla": round(val, 2)}
    span = float(g["span"])
    if val <= float(g["back"]):
        return _tag("tabla_centro", "aterriza_atras", cov, val, float(g["back"]), span,
                    g["max_conf"], m)  # fmt: skip
    if abs(val) <= float(g["centred"]):
        return _tag("tabla_centro", "aterriza_centrado", cov, abs(val), float(g["centred"]),
                    span, g["max_conf"], m)  # fmt: skip
    return Trait("tabla_centro", "", 0.0, "peso algo descentrado", m)


def judge_tabla_espuma(ctx: TraitContext, sl: slice) -> Trait:
    """The board reaches the whitewater during the cutback transition (roundhouse)."""
    g = ctx.cfg["traits"]["groups"]["tabla_espuma"]
    if ctx.board_sig is None:
        return _no_board("tabla_espuma")
    foam = ctx.board_sig["espuma"][sl]
    ok = np.isfinite(foam)
    if ok.sum() < int(g["min_frames"]):
        return _no_board("tabla_espuma")
    val = float(np.max(foam[ok]))
    m = {"espuma_max": round(val, 2)}
    thr = float(g["contact"])
    if val >= thr:
        return _tag("tabla_espuma", "cutback_con_rebote", float(ok.mean()), val, thr,
                    float(g["span"]), g["max_conf"], m)  # fmt: skip
    return Trait("tabla_espuma", "", 0.0, "sin contacto con la espuma", m)


def judge_potencia(ctx: TraitContext, sl: slice) -> Trait:
    """Speed through the turn and new water thrown around the board (spray), over the
    whole turn (previous → next phase keyframe): both high = power; almost no new water on
    an open face (little foam before the turn) = a turn that does not move water."""
    g = ctx.cfg["traits"]["groups"]["potencia"]
    if ctx.power_sig is None:
        return Trait("potencia", "", 0.0, "sin señales de potencia")
    vel = ctx.power_sig["velocidad"][sl]
    agua = ctx.power_sig["agua"]
    pre = max(1, round(float(g["baseline_s"]) * ctx.fps))
    b0 = max(0, ctx.phase_start - pre)
    base = agua[b0 : max(b0 + 1, ctx.phase_start)]
    win = agua[sl]
    okv, okw, okb = np.isfinite(vel), np.isfinite(win), np.isfinite(base)
    if okv.sum() < int(g["min_frames"]) or okw.sum() < int(g["min_frames"]) or not okb.any():
        return Trait("potencia", "", 0.0, "potencia no medible")
    speed = float(np.median(vel[okv]))
    spray = float(np.max(win[okw]) - np.median(base[okb]))
    m = {"velocidad": round(speed, 2), "agua_nueva": round(spray, 2)}
    cov = float(min(okv.mean(), okw.mean()))
    if speed >= float(g["fast"]) and spray >= float(g["spray"]):
        clar = min(_clarity(speed, float(g["fast"]), float(g["fast_span"])),
                   _clarity(spray, float(g["spray"]), float(g["spray_span"])))  # fmt: skip
        return Trait("potencia", "giro_con_potencia", _conf(cov, clar, float(g["max_conf"])),
                     medidas=m)  # fmt: skip
    if spray <= float(g["dry"]) and float(np.median(base[okb])) <= float(g["max_base"]):
        return _tag("potencia", "giro_sin_agua", cov, spray, float(g["dry"]),
                    float(g["spray_span"]), g["max_conf"], m)  # fmt: skip
    return Trait("potencia", "", 0.0, "potencia normal", m)


JUDGES = {
    "compresion": judge_compresion,
    "recepcion": judge_recepcion,
    "rotacion": judge_rotacion,
    "brazo_delantero": judge_brazo_delantero,
    "brazo_trasero": judge_brazo_trasero,
    "peso": judge_peso,
    "mirada": judge_mirada,
    "bombeo": judge_bombeo,
    "tabla_direccion": judge_tabla_direccion,
    "tabla_centro": judge_tabla_centro,
    "tabla_espuma": judge_tabla_espuma,
    "potencia": judge_potencia,
}


def judge_phase(
    ctx: TraitContext, phase: Phase, prev: Phase | None = None, nxt: Phase | None = None
) -> list[Trait]:
    """All trait groups configured for this phase; tags only (empty verdicts dropped).

    ``prev`` / ``nxt`` are the neighbouring phases (the turn is measured between their
    keyframes). With learned trait models (R9, ``ctx.learned``) the verdicts are
    combined with theirs according to ``traits.mode``."""
    raw = judge_groups(ctx, phase, prev, nxt)
    if ctx.learned is not None:
        raw = [ctx.learned.combine(t, ctx, phase) for t in raw]
    return [t for t in raw if t.etiqueta]


def judge_groups(
    ctx: TraitContext, phase: Phase, prev: Phase | None = None, nxt: Phase | None = None
) -> list[Trait]:
    """Every group's verdict for this phase, including the empty ones (no tag) with their
    measures: the features of the learned trait models (R9)."""
    tc = ctx.cfg["traits"]
    groups: list[str] = list(tc["phase_groups"].get(phase.nombre, []))
    ctx.fase = phase.nombre
    ctx.phase_start = max(0, phase.start - ctx.start)
    half = max(1, round(float(tc["window_s"]) * ctx.fps))
    k = phase.keyframe - ctx.start
    lo = max(phase.start - ctx.start, k - half)
    hi = min(phase.end - ctx.start, k + half)
    sl = slice(max(0, lo), max(lo, hi) + 1)
    turn_lo = (prev.keyframe if prev is not None else phase.start) - ctx.start
    turn_hi = (nxt.keyframe if nxt is not None else phase.end) - ctx.start
    turn_sl = slice(max(0, turn_lo), turn_hi + 1)
    if "vista" in ctx.cfg:
        if ctx.views is None:
            ctx.views = frame_views(ctx.pose, ctx.cfg)
        ctx.vista = phase_view(ctx.views, sl, ctx.cfg)
    out: list[Trait] = []
    for grp in groups:
        if "vista" in ctx.cfg and not measurable(grp, ctx.vista, ctx.cfg):
            out.append(_not_eval(grp, f"ángulo de cámara: de {ctx.vista}"))
            continue
        if grp == "giro":
            t = judge_giro(ctx, turn_sl)
        elif grp == "potencia":
            t = judge_potencia(ctx, turn_sl)
        elif grp == "bombeo":
            ctx.n_pumps = float(phase.extra.get("bombeos", 0.0))
            t = judge_bombeo(ctx, sl)
        else:
            t = JUDGES[grp](ctx, sl)
        if grp == "recepcion" and t.etiqueta == NO_EVALUABLE and "ángulo" not in t.motivo:
            t = infer_landing(ctx, sl) or t
        t = _interp_discount(ctx, sl, t) if t.etiqueta else _interp_measure(ctx, sl, t)
        out.append(t)
    return out


def infer_landing(ctx: TraitContext, sl: slice) -> Trait | None:
    """R3: ``recepcion_completada`` when the landing window cannot be judged but the
    surfer is standing and steady (valid pose, upright torso, small spread) both before
    and after it. None when either side is missing or unsteady."""
    g = ctx.cfg["traits"]["groups"]["recepcion"]
    n = len(ctx.pose.frames)
    lo, hi = sl.start or 0, min(n, sl.stop if sl.stop is not None else n)
    pre_n = max(1, round(float(g["infer_pre_s"]) * ctx.fps))
    post_n = max(1, round(float(g["infer_post_s"]) * ctx.fps))
    torso = ctx.pose.signals["torso_angle"]
    meas: dict[str, float] = {}
    for side, a, b in (("antes", max(0, lo - pre_n), lo), ("despues", hi, min(n, hi + post_n))):
        ok = ctx.pose.valid[a:b] & np.isfinite(torso[a:b])
        vals = np.abs(torso[a:b][ok])
        if vals.size < int(g["infer_min_frames"]):
            return None
        standing = float((vals <= float(g["standing_deg"])).mean())
        spread = float(np.std(vals))
        meas[f"de_pie_{side}"] = round(standing, 2)
        meas[f"dispersion_tronco_{side}"] = round(spread, 1)
        if standing < float(g["infer_min_standing"]) or spread > float(
            g["infer_max_torso_std_deg"]
        ):
            return None
    return Trait("recepcion", "recepcion_completada", float(g["infer_conf"]),
                 "inferida: de pie y estable antes y después", meas)  # fmt: skip


def _interp_measure(ctx: TraitContext, sl: slice, t: Trait) -> Trait:
    """The interpolated share as a measure, for verdicts without a tag (R9 features)."""
    mask = ctx.pose.interpolated
    if mask is None or not t.medidas:
        return t
    win = mask[sl][:, [KP[n] for n in CORE]]
    frac = float(win.mean()) if win.size else 0.0
    return replace(t, medidas={**t.medidas, "interpolado": round(frac, 2)})


def _interp_discount(ctx: TraitContext, sl: slice, t: Trait) -> Trait:
    """R3: lower the confidence of a tag measured on interpolated keypoints.

    confidence * (1 - ``interp_penalty`` * share of core joints interpolated)."""
    mask = ctx.pose.interpolated
    if mask is None or t.confianza <= 0 or t.etiqueta == NO_EVALUABLE:
        return t
    win = mask[sl][:, [KP[n] for n in CORE]]
    frac = float(win.mean()) if win.size else 0.0
    if frac <= 0:
        return t
    pen = float(ctx.cfg["traits"].get("interp_penalty", 0.0))
    medidas = {**t.medidas, "interpolado": round(frac, 2)}
    return replace(t, confianza=round(t.confianza * (1 - pen * frac), 3), medidas=medidas)


# --------------------------------------------------------------------------- run


@dataclass
class TraitsResult:
    """Traits per sequence and phase (C2 output)."""

    by_phase: dict[tuple[int, int], list[Trait]]  # (sequence index, phase number) → traits
    views: dict[tuple[int, int], str] = field(default_factory=dict)  # R7 camera view per phase
    raw: dict[tuple[int, int], list[Trait]] = field(default_factory=dict)  # R9 all verdicts
    features_path: Path | None = None
    json_path: Path | None = None


def run_traits(
    out_dir: Path,
    cfg: dict[str, Any],
    phases: PhaseResult,
    pose: PoseResult | None,
    sig: PhaseSignals | None,
    baseline_hip: float,
    travel_sign: float,
    fps: float,
    norms: dict[str, Any] | None = None,
    board: BoardResult | None = None,
    board_sig: dict[str, FloatArray] | None = None,
    power_sig: dict[str, FloatArray] | None = None,
    learned: Any = None,
    clip: str = "",
) -> TraitsResult:
    """Judge every phase of every sequence and write ``traits.json``.

    ``baseline_hip`` NaN (clip mode) → compression is judged against ``norms``."""
    by_phase: dict[tuple[int, int], list[Trait]] = {}
    views: dict[tuple[int, int], str] = {}
    raw: dict[tuple[int, int], list[Trait]] = {}
    if pose is None:
        for s in phases.sequences:
            for p in s.phases:
                groups = cfg["traits"]["phase_groups"].get(p.nombre, [])
                by_phase[(s.index, p.numero)] = [_not_eval(gname, "sin pose") for gname in groups]
    else:
        ctx = TraitContext(
            pose,
            sig,
            baseline_hip,
            pose.stance.label,
            travel_sign,
            fps,
            cfg,
            norms=norms,
            board=board,
            board_sig=board_sig,
            power_sig=power_sig,
            learned=learned,
            clip=clip,
        )
        for s in phases.sequences:
            ctx.maniobra = s.maniobra
            ctx.seq_index = s.index
            for i, p in enumerate(s.phases):
                prev = s.phases[i - 1] if i > 0 else None
                nxt = s.phases[i + 1] if i + 1 < len(s.phases) else None
                raw_p = judge_groups(ctx, p, prev, nxt)
                raw[(s.index, p.numero)] = raw_p
                if ctx.learned is not None:
                    raw_p = [ctx.learned.combine(t, ctx, p) for t in raw_p]
                by_phase[(s.index, p.numero)] = [t for t in raw_p if t.etiqueta]
                views[(s.index, p.numero)] = ctx.vista
    res = TraitsResult(by_phase, views, raw)
    res.json_path = out_dir / "traits.json"
    payload = json.dumps(traits_dict(res, phases), indent=2, ensure_ascii=False)
    res.json_path.write_text(payload, encoding="utf-8")
    res.features_path = write_features(out_dir / "traits_features.csv", res, phases, clip)
    return res


FEATURE_COLUMNS = ("clip", "secuencia", "maniobra", "fase", "fotograma", "vista", "grupo",
                   "etiqueta_regla", "confianza", "medidas")  # fmt: skip


def write_features(path: Path, res: TraitsResult, phases: PhaseResult, clip: str) -> Path:
    """``traits_features.csv`` (R9): one row per sequence, phase and group with the rule
    verdict and every measure (JSON), the inputs of the learned trait models."""
    import csv

    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(FEATURE_COLUMNS)
        for s in phases.sequences:
            for p in s.phases:
                for t in res.raw.get((s.index, p.numero), []):
                    w.writerow([
                        clip, s.index, s.maniobra, p.nombre, p.keyframe,
                        res.views.get((s.index, p.numero), "desconocida"), t.grupo,
                        t.etiqueta, t.confianza, json.dumps(t.medidas, sort_keys=True),
                    ])  # fmt: skip
    return path


def traits_dict(res: TraitsResult, phases: PhaseResult) -> dict[str, Any]:
    """JSON view: per sequence, per phase, the tags with confidence (+ internal notes)."""
    return {
        "sequences": [
            {
                "index": s.index,
                "maniobra": s.maniobra,
                "phases": [
                    {
                        "numero": p.numero,
                        "nombre": p.nombre,
                        "keyframe": p.keyframe,
                        "vista": res.views.get((s.index, p.numero), "desconocida"),
                        "etiquetas": [
                            {
                                "grupo": t.grupo,
                                "etiqueta": t.etiqueta,
                                "confianza": t.confianza,
                                **({"motivo": t.motivo} if t.motivo else {}),
                                **({"medidas": t.medidas} if t.medidas else {}),
                            }
                            for t in res.by_phase.get((s.index, p.numero), [])
                        ],
                    }
                    for p in s.phases
                ],
            }
            for s in phases.sequences
        ]
    }
