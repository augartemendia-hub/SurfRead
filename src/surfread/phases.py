"""C1: split each manoeuvre into numbered phases with a keyframe per phase.

M4 labels individual turns, so a snap's approach (compression, bottom turn, climb)
belongs to a *different* M4 segment than the snap itself, and the climb usually falls
between the two. Phases are therefore computed on **sequences**:

- a bottom turn followed (within ``grouping.max_gap_s``) by a top manoeuvre listed in
  ``grouping.absorb_into`` is merged into that manoeuvre (it becomes its
  ``bottom_turn`` phase and is analysed once);
- every other M4 manoeuvre is its own sequence;
- each sequence window is widened by ``pre_s`` / ``post_s`` (pumping, compression,
  landing happen just outside the M4 segments) without overlapping its neighbours.

Inside a window the keyframes are searched **in order**, each as the extreme of the
signal that defines its phase (lowest hips = compression, lowest point on the face =
bottom turn, fastest climb = climb to the lip, largest torso lean = the turn,
fastest drop = landing, ...). Phase boundaries are the midpoints between keyframes.
When a signal is missing (no pose, no lip), the keyframe falls back to an even split
and is flagged ``fallback``.

Tables and thresholds live in ``config/coach.yaml``; nothing here is user-facing text.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from surfread.maneuvers import ManeuverResult, ride_signals
from surfread.maneuvers.rules import _fill_nan, wave_velocities, zigzag
from surfread.pose import PoseResult
from surfread.track import MainTrack, crop_frame, gaussian_smooth, montage
from surfread.video import Frame, VideoInfo, iter_frames
from surfread.wave import WaveResult

FloatArray = npt.NDArray[np.float64]


@dataclass
class Phase:
    """One phase of a manoeuvre (frames are video frame indices, inclusive)."""

    numero: int
    nombre: str
    start: int
    end: int
    keyframe: int
    signal: str  # which signal extreme picked the keyframe
    fallback: bool = False
    extra: dict[str, float] = field(default_factory=dict)


@dataclass
class Sequence:
    """A coach manoeuvre: one or more M4 segments analysed together."""

    index: int
    maniobra: str  # enum of the analysis schema
    m4_items: list[int]  # 1-based positions in the M4 timeline
    m4_labels: list[str]
    start: int
    end: int
    phases: list[Phase] = field(default_factory=list)
    omitted: list[str] = field(default_factory=list)  # phases not found (e.g. no pumping)


@dataclass
class PhaseSignals:
    """Per-ride-frame signals used to place phase keyframes (index 0 = main.start)."""

    start: int
    fps: float
    lip: FloatArray  # distance below the lip (box heights); larger = lower on the face
    up: FloatArray  # up-the-face speed (box heights/s)
    along: FloatArray  # along-the-wave speed, + = ride direction
    hip: FloatArray  # hip height (torso lengths); NaN without pose
    torso: FloatArray  # torso angle from vertical (deg); NaN without pose

    def __len__(self) -> int:
        return len(self.lip)


@dataclass
class PhaseResult:
    """C1 output."""

    sequences: list[Sequence]
    json_path: Path | None = None
    debug: list[Path] = field(default_factory=list)
    signals: PhaseSignals | None = None


# --------------------------------------------------------------------------- signals


def _smooth_keep_nan(x: FloatArray, sigma: float) -> FloatArray:
    ok = np.isfinite(x)
    if not ok.any():
        return np.full(len(x), np.nan)
    y = gaussian_smooth(_fill_nan(x), sigma)
    y[~ok] = np.nan
    return y


def phase_signals(
    info: VideoInfo,
    main: MainTrack,
    wave: WaveResult,
    pose: PoseResult | None,
    rules_cfg: dict[str, Any],
    cfg: dict[str, Any],
) -> PhaseSignals:
    """Assemble the signals from M2 (pose), M3 (wave) and the M4 wave-frame velocities."""
    sigma = float(cfg["signals"]["smooth_sigma_frames"])
    along, up = wave_velocities(ride_signals(info, main, wave, pose), rules_cfg)
    n = len(main.frames)
    nan = np.full(n, np.nan)
    hip = _smooth_keep_nan(pose.signals["hip_height"], sigma) if pose is not None else nan
    torso = _smooth_keep_nan(pose.signals["torso_angle"], sigma) if pose is not None else nan
    return PhaseSignals(
        start=main.start,
        fps=info.fps or 25.0,
        lip=_smooth_keep_nan(wave.lip_dist, sigma),
        up=up,
        along=along,
        hip=hip,
        torso=torso,
    )


# --------------------------------------------------------------------------- grouping


def group_sequences(man: ManeuverResult, fps: float, cfg: dict[str, Any]) -> list[Sequence]:
    """Merge each bottom turn into the top manoeuvre that follows it (see module doc)."""
    g = cfg["grouping"]
    absorb = set(g["absorb_into"])
    max_gap = round(float(g["max_gap_s"]) * fps)
    label_map: dict[str, str] = dict(cfg["label_map"])
    items = man.items
    out: list[Sequence] = []
    i = 0
    while i < len(items):
        it = items[i]
        nxt = items[i + 1] if i + 1 < len(items) else None
        if (
            it.label == "bottom_turn"
            and nxt is not None
            and nxt.label in absorb
            and nxt.rule.start - it.rule.end <= max_gap
        ):
            group = [i, i + 1]
            i += 2
        else:
            group = [i]
            i += 1
        last = items[group[-1]]
        out.append(
            Sequence(
                index=len(out) + 1,
                maniobra=label_map.get(last.label, "otra"),
                m4_items=[k + 1 for k in group],
                m4_labels=[items[k].label for k in group],
                start=items[group[0]].rule.start,
                end=last.rule.end,
            )
        )
    return out


def widen_windows(
    seqs: list[Sequence], first: int, last: int, fps: float, cfg: dict[str, Any]
) -> None:
    """Extend every sequence by ``pre_s`` / ``post_s`` without overlapping its neighbours."""
    g = cfg["grouping"]
    pre, post = round(float(g["pre_s"]) * fps), round(float(g["post_s"]) * fps)
    raw = [(s.start, s.end) for s in seqs]
    for k, s in enumerate(seqs):
        lo = max(first, raw[k][0] - pre)
        hi = min(last, raw[k][1] + post)
        if k > 0:
            lo = max(lo, (raw[k - 1][1] + raw[k][0]) // 2 + 1)
        if k + 1 < len(seqs):
            hi = min(hi, (raw[k][1] + raw[k + 1][0]) // 2)
        s.start, s.end = lo, max(lo, hi)


# --------------------------------------------------------------------------- keyframes


def _pick(x: FloatArray, a: int, b: int, mode: str) -> int | None:
    """Index of the max/min of ``x`` over ``[a, b]`` (ride indices), ignoring NaN."""
    if b < a:
        return None
    seg = x[a : b + 1]
    if not np.isfinite(seg).any():
        return None
    return a + int(np.nanargmax(seg) if mode == "max" else np.nanargmin(seg))


def _interior_max(x: FloatArray, a: int, b: int) -> int | None:
    """Max of ``x`` over ``[a, b]`` only if it is a real peak, not the edge of the range."""
    k = _pick(x, a, b, "max")
    if k is None or k in (a, b):
        return None
    return k


@dataclass
class _Ctx:
    sig: PhaseSignals
    lo: int  # ride-relative window
    hi: int
    gap: int
    bottom_peak: int | None  # ride-relative peak of the absorbed / own bottom turn
    main_start: int
    main_peak: int
    main_end: int
    giro_lip_band: float = 1.0
    min_approach_s: float = 0.25


Finder = Callable[[_Ctx], list[tuple[str, int | None, str]]]


def _ordered(
    ctx: _Ctx, steps: list[tuple[str, Callable[[int], int | None], str]]
) -> list[tuple[str, int | None, str]]:
    """Run keyframe finders in order; each search starts after the previous keyframe."""
    out: list[tuple[str, int | None, str]] = []
    prev = ctx.lo - ctx.gap
    for name, fn, signal in steps:
        k = fn(prev + ctx.gap)
        if k is not None and k <= prev:
            k = None
        out.append((name, k, signal))
        if k is not None:
            prev = k
    return out


def _find_snap(ctx: _Ctx) -> list[tuple[str, int | None, str]]:
    s, g = ctx.sig, ctx.gap
    kb = ctx.bottom_peak
    approach = True
    if kb is None:
        # No bottom turn grouped with this manoeuvre: only keep compression / bottom turn
        # phases if a real low point is visible well before the top of the manoeuvre.
        kb = _pick(s.lip, ctx.lo, ctx.main_peak, "max")
        min_run = max(g, round(ctx.min_approach_s * s.fps))
        approach = kb is not None and kb - ctx.lo >= min_run and ctx.main_peak - kb >= min_run
    kb = ctx.lo if kb is None else kb
    # The turn happens near the lip: only frames within ``giro_lip_band`` body heights of
    # the manoeuvre's highest point count (a deep lean mid-face is still the bottom turn).
    top_lip = s.lip[ctx.main_peak] if np.isfinite(s.lip[ctx.main_peak]) else np.nanmin(s.lip)
    with np.errstate(invalid="ignore"):
        near_lip = np.where(s.lip <= top_lip + ctx.giro_lip_band, s.torso, np.nan)
    giro = _interior_max(near_lip, max(kb + g, (kb + ctx.main_peak) // 2), ctx.main_end)
    giro = ctx.main_peak if giro is None else giro
    return _ordered(ctx, [
        ("compresion", lambda a: _pick(s.hip, a, kb - g, "min") if approach else None,
         "cadera_minima"),
        ("bottom_turn", lambda a: kb if approach and kb >= a else None, "punto_mas_bajo"),
        ("subida_al_labio", lambda a: _pick(s.up, a, giro - g, "max"), "subida_mas_rapida"),
        ("giro", lambda a: giro if giro >= a else _pick(s.torso, a, ctx.main_end, "max"),
         "torso_mas_inclinado"),
        ("recepcion", lambda a: _pick(-s.up, a, ctx.hi, "max"), "bajada_mas_rapida"),
    ])  # fmt: skip


def _find_bottom_turn(
    ctx: _Ctx, cfg: dict[str, Any]
) -> tuple[list[tuple[str, int | None, str]], float]:
    s, g = ctx.sig, ctx.gap
    arco = ctx.bottom_peak if ctx.bottom_peak is not None else ctx.main_peak
    comp = _pick(s.hip, ctx.lo, arco - g, "min")
    # Pumping: small up/down swings on the face before the compression.
    pumps_end = (comp if comp is not None else arco) - g
    ext = (
        []
        if pumps_end <= ctx.lo
        else zigzag(s.lip[ctx.lo : pumps_end + 1], float(cfg["signals"]["pump_swing"]))
    )
    n_pumps = float(sum(1 for _i, kind in ext if kind == "max"))
    last_pump = ctx.lo + ext[-1][0] if ext else None
    steps = _ordered(ctx, [
        ("bombeo", lambda a: last_pump if last_pump is not None and last_pump >= a else None,
         "ultimo_bombeo"),
        ("compresion", lambda a: _pick(s.hip, a, arco - g, "min"), "cadera_minima"),
        ("arco_en_la_base", lambda a: arco if arco >= a else None, "punto_mas_bajo"),
        ("orientacion_al_labio", lambda a: _pick(s.up, a, ctx.hi, "max"), "subida_mas_rapida"),
    ])  # fmt: skip
    return steps, n_pumps


def _find_cutback(ctx: _Ctx) -> list[tuple[str, int | None, str]]:
    s = ctx.sig
    return _ordered(ctx, [
        ("salida_del_bottom", lambda a: _pick(s.up, a, ctx.main_peak, "max"), "subida_mas_rapida"),
        ("rotacion", lambda a: _pick(s.along, a, ctx.main_end, "min"), "maximo_retroceso"),
        ("finalizacion", lambda a: _pick(-s.up, a, ctx.hi, "max"), "bajada_mas_rapida"),
        ("transicion", lambda a: _pick(-np.abs(s.up), a, ctx.hi, "max"), "trayectoria_estable"),
    ])  # fmt: skip


def _find_aereo(ctx: _Ctx) -> list[tuple[str, int | None, str]]:
    s, g = ctx.sig, ctx.gap
    vuelo = _pick(s.lip, ctx.main_start, ctx.main_end, "min")
    vuelo = ctx.main_peak if vuelo is None else vuelo
    return _ordered(ctx, [
        ("aproximacion", lambda a: _pick(s.lip, a, vuelo - 2 * g, "max"), "punto_mas_bajo"),
        ("despegue", lambda a: _pick(s.up, a, vuelo - g, "max"), "subida_mas_rapida"),
        ("vuelo", lambda a: vuelo if vuelo >= a else None, "punto_mas_alto"),
        ("recepcion", lambda a: _pick(-s.up, a, ctx.hi, "max"), "bajada_mas_rapida"),
    ])  # fmt: skip


def _assemble(
    steps: list[tuple[str, int | None, str]], ctx: _Ctx, expected: list[str], optional: set[str]
) -> tuple[list[Phase], list[str]]:
    """Turn found keyframes into contiguous phases; fill gaps with an even split."""
    found = {name: (k, sig) for name, k, sig in steps}
    names = [n for n in expected if not (n in optional and found.get(n, (None, ""))[0] is None)]
    omitted = [n for n in expected if n not in names]
    keys: list[int | None] = [found.get(n, (None, ""))[0] for n in names]
    # Fallback: missing keyframes are placed evenly between their found neighbours.
    span = np.linspace(ctx.lo, ctx.hi, len(names) + 2)[1:-1]
    fallback = [k is None for k in keys]
    filled = [round(float(span[i])) if k is None else k for i, k in enumerate(keys)]
    for i in range(1, len(filled)):  # keep strictly increasing
        filled[i] = max(filled[i], filled[i - 1] + 1)
    filled = [min(k, ctx.hi) for k in filled]
    bounds = (
        [ctx.lo]
        + [(filled[i] + filled[i + 1]) // 2 + 1 for i in range(len(filled) - 1)]
        + [ctx.hi + 1]
    )
    off = ctx.sig.start
    phases = [
        Phase(
            i + 1,
            names[i],
            off + bounds[i],
            off + max(bounds[i], bounds[i + 1] - 1),
            off + filled[i],
            "reparto_uniforme" if fallback[i] else found[names[i]][1],
            fallback[i],
        )
        for i in range(len(names))
    ]  # fmt: skip
    return phases, omitted


def detect_phases(
    seq: Sequence, man: ManeuverResult, sig: PhaseSignals, cfg: dict[str, Any]
) -> Sequence:
    """Fill ``seq.phases`` (in place) from the signals inside its window."""
    off = sig.start
    items = [man.items[k - 1] for k in seq.m4_items]
    main_it = items[-1]
    bottom = next((it for it in items if it.label == "bottom_turn"), None)
    ctx = _Ctx(
        sig=sig,
        lo=seq.start - off,
        hi=seq.end - off,
        gap=max(1, round(float(cfg["signals"]["min_phase_s"]) * sig.fps)),
        bottom_peak=bottom.rule.peak - off if bottom is not None else None,
        main_start=main_it.rule.start - off,
        main_peak=main_it.rule.peak - off,
        main_end=main_it.rule.end - off,
        giro_lip_band=float(cfg["signals"]["giro_lip_band"]),
        min_approach_s=float(cfg["signals"]["min_approach_s"]),
    )
    expected: list[str] = list(cfg["phases"].get(seq.maniobra, cfg["phases"]["otra"]))
    optional: set[str] = set()
    extra: dict[str, float] = {}
    if seq.maniobra in ("snap", "reentry"):
        steps = _find_snap(ctx)
        if bottom is None:
            optional = {"compresion", "bottom_turn"}
    elif seq.maniobra == "bottom_turn":
        steps, n_pumps = _find_bottom_turn(ctx, cfg)
        optional = {"bombeo"}
        extra["bombeos"] = n_pumps
    elif seq.maniobra in ("cutback", "carving"):
        steps = _find_cutback(ctx)
    elif seq.maniobra == "aereo":
        steps = _find_aereo(ctx)
    else:
        steps = [(expected[0], ctx.main_peak, "pico_de_la_maniobra")]
    seq.phases, seq.omitted = _assemble(steps, ctx, expected, optional)
    for p in seq.phases:
        if p.nombre == "bombeo":
            p.extra.update(extra)
    return seq


# --------------------------------------------------------------------------- output


def phases_dict(res: PhaseResult) -> dict[str, Any]:
    """JSON view of the phases (``phases.json``)."""
    return {
        "sequences": [
            {
                "index": s.index,
                "maniobra": s.maniobra,
                "m4_items": s.m4_items,
                "m4_labels": s.m4_labels,
                "start_frame": s.start,
                "end_frame": s.end,
                "omitted": s.omitted,
                "phases": [
                    {
                        "numero": p.numero,
                        "nombre": p.nombre,
                        "start_frame": p.start,
                        "end_frame": p.end,
                        "keyframe": p.keyframe,
                        "signal": p.signal,
                        "fallback": p.fallback,
                        **({"extra": p.extra} if p.extra else {}),
                    }
                    for p in s.phases
                ],
            }
            for s in res.sequences
        ]
    }


def _plot_signals(path: Path, sig: PhaseSignals, seqs: list[Sequence]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = (sig.start + np.arange(len(sig))) / sig.fps
    fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
    series = (
        ("below lip (body heights)", sig.lip, True),
        ("hip height (torso lengths)", sig.hip, False),
        ("up-the-face speed", sig.up, False),
        ("torso angle (deg)", sig.torso, False),
    )
    for ax, (label, y, invert) in zip(axes, series, strict=True):
        ax.plot(t, y, lw=1.3)
        ax.set_ylabel(label, fontsize=8)
        ax.grid(alpha=0.3)
        if invert:
            ax.invert_yaxis()
        for s in seqs:
            ax.axvspan(s.start / sig.fps, s.end / sig.fps, color="tab:orange", alpha=0.08)
            for p in s.phases:
                ax.axvline(
                    p.keyframe / sig.fps, color="red" if p.fallback else "k", lw=0.7, ls="--"
                )
    for s in seqs:
        for p in s.phases:
            axes[0].annotate(f"{s.index}.{p.numero} {p.nombre}", (p.keyframe / sig.fps, 0),
                             xycoords=("data", "axes fraction"), rotation=90, fontsize=6,
                             va="bottom", ha="right")  # fmt: skip
    axes[-1].set_xlabel("time (s) · dashed = phase keyframes (red = fallback) · shaded = sequences")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run_phases(
    info: VideoInfo,
    out_dir: Path,
    cfg: dict[str, Any],
    rules_cfg: dict[str, Any],
    main: MainTrack,
    wave: WaveResult,
    pose: PoseResult | None,
    man: ManeuverResult,
) -> PhaseResult:
    """C1 end to end: sequences, phases, ``phases.json`` and debug images."""
    fps = info.fps or 25.0
    sig = phase_signals(info, main, wave, pose, rules_cfg, cfg)
    seqs = group_sequences(man, fps, cfg)
    widen_windows(seqs, main.start, main.end, fps, cfg)
    for s in seqs:
        detect_phases(s, man, sig, cfg)
    res = PhaseResult(seqs, signals=sig)
    res.json_path = out_dir / "phases.json"
    res.json_path.write_text(
        json.dumps(phases_dict(res), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    debug_dir = out_dir / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    for old in debug_dir.glob("phases_*.png"):  # strips of a previous run
        old.unlink()
    plot = debug_dir / "phases_signals.png"
    _plot_signals(plot, sig, seqs)
    res.debug.append(plot)
    res.debug += _write_strips(info, debug_dir, main, pose, wave, seqs, cfg)
    return res


def _write_strips(
    info: VideoInfo,
    debug_dir: Path,
    main: MainTrack,
    pose: PoseResult | None,
    wave: WaveResult,
    seqs: list[Sequence],
    cfg: dict[str, Any],
) -> list[Path]:
    """One strip per sequence: each phase keyframe (annotated crop) with its name."""
    from surfread.report.gif import annotate

    dc = cfg["debug"]
    size, scale = int(dc["tile_px"]), float(dc["context_scale"])
    wanted = {p.keyframe for s in seqs for p in s.phases}
    tiles: dict[int, Frame] = {}
    for idx, frame in enumerate(iter_frames(info.path)):
        if idx > main.end:
            break
        if idx not in wanted:
            continue
        img = annotate(frame, idx, info, main, pose, wave, None, info.width, banner=False)
        k = idx - main.start
        side = min(scale * float(main.size[k, 1]), float(min(info.width, info.height)))
        cx = min(max(float(main.center[k, 0]), side / 2), info.width - side / 2)
        cy = min(max(float(main.center[k, 1]), side / 2), info.height - side / 2)
        tiles[idx] = crop_frame(img, cx, cy, side, size)
    out: list[Path] = []
    for s in seqs:
        row: list[Frame] = []
        for p in s.phases:
            t = tiles[p.keyframe].copy()
            color = (0, 0, 255) if p.fallback else (255, 255, 255)
            cv2.rectangle(t, (0, 0), (size, 22), (0, 0, 0), -1)
            cv2.putText(t, f"{p.numero} {p.nombre}", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        color, 1, cv2.LINE_AA)  # fmt: skip
            cv2.putText(t, f"#{p.keyframe}", (5, size - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (255, 255, 255), 1, cv2.LINE_AA)  # fmt: skip
            row.append(t)
        p_out = debug_dir / f"phases_{s.index:02d}_{s.maniobra}.png"
        cv2.imwrite(str(p_out), montage(row, cols=len(row), width=size * len(row)))
        out.append(p_out)
    return out
