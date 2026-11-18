"""Geometric rule labeller: segment the ride into turns and label them.

Turn segmentation uses the heading of the surfer *in the wave frame*:

- along-wave velocity = camera-compensated horizontal velocity, signed so that
  positive is the ride direction (away from the breaking section);
- up-the-face velocity = minus the rate of change of the distance below the lip.

A turn is a reversal of the vertical heading (down→up at the bottom of the wave,
up→down near the lip). These reversals are found with a zig-zag filter on the lip
distance (a swing must exceed ``min_vertical_swing``), which is far more robust than
peaks of the raw heading rate: near the lip the surfer almost stops relative to the
wave and the instantaneous heading is noise. The heading change of each turn is
then measured between the steady headings just before and after it.

Each turn is labelled with the README table, every threshold coming from
``config/rules.yaml``; the reasons (measured value vs threshold) are kept so each
label is explainable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from surfread.track import gaussian_smooth

FloatArray = npt.NDArray[np.float64]

LABELS: tuple[str, ...] = (
    "take_off", "bottom_turn", "top_turn", "snap", "cutback", "floater", "aerial", "tube",
    "turn",
)  # fmt: skip
"""Rule labels; ``turn`` = a turn the rules could not classify."""


@dataclass
class RideSignals:
    """Per-frame inputs of the rule labeller (all arrays have one value per ride frame)."""

    frames: npt.NDArray[np.int64]
    fps: float
    lip: FloatArray  # distance below the lip, box heights (NaN unknown)
    stab_x: FloatArray  # camera-compensated horizontal position, pixels
    foam: FloatArray  # whitewater share around the surfer
    box_h: float  # median surfer box height, pixels
    travel_sign: float  # +1 if the ride goes image-right, -1 if image-left
    torso: FloatArray | None = None  # torso angle from vertical (deg), from pose
    pose_valid: npt.NDArray[np.bool_] | None = None
    face: FloatArray | None = None  # unbroken wave face share around the surfer (lip reliability)

    @property
    def t(self) -> FloatArray:
        """Time of each frame in seconds."""
        return self.frames / (self.fps if self.fps > 0 else 1.0)


@dataclass
class Maneuver:
    """One labelled segment of the ride."""

    label: str
    kind: str  # bottom | top | takeoff | span
    start: int  # frame indices (video frames, inclusive)
    peak: int
    end: int
    features: dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    key_frames: list[int] = field(default_factory=list)


def _fill_nan(x: FloatArray) -> FloatArray:
    ok = np.isfinite(x)
    if ok.all() or not ok.any():
        return np.nan_to_num(x.astype(np.float64), nan=0.0)
    idx = np.arange(len(x))
    return np.interp(idx, idx[ok], x[ok])


def wave_velocities(sig: RideSignals, cfg: dict[str, Any]) -> tuple[FloatArray, FloatArray]:
    """(along, up) velocities in box heights per second, smoothed."""
    sigma = float(cfg["signals"]["smooth_sigma_frames"])
    fps = sig.fps if sig.fps > 0 else 1.0
    along = np.gradient(_fill_nan(sig.stab_x)) * fps * sig.travel_sign / max(sig.box_h, 1e-6)
    up = -np.gradient(_fill_nan(sig.lip)) * fps
    return gaussian_smooth(along, sigma), gaussian_smooth(up, sigma)


def zigzag(x: FloatArray, swing: float) -> list[tuple[int, str]]:
    """Alternating extrema of ``x`` whose swings exceed ``swing``.

    Returns ``(index, "max" | "min")``; NaNs are skipped. An extreme is confirmed
    once the series has retraced by ``swing`` from it. The very first sample is never
    reported (we cannot know it was a turning point).
    """
    idx = np.nonzero(np.isfinite(x))[0]
    if idx.size < 3:
        return []
    first = int(idx[0])
    out: list[tuple[int, str]] = []
    trend = 0  # 0 unknown, +1 rising (tracking a max), -1 falling (tracking a min)
    hi = lo = first
    for i in (int(j) for j in idx[1:]):
        v = float(x[i])
        if trend == 0:
            hi = i if v > x[hi] else hi
            lo = i if v < x[lo] else lo
            if x[hi] - v >= swing:
                if hi != first:
                    out.append((hi, "max"))
                trend, lo = -1, i
            elif v - x[lo] >= swing:
                if lo != first:
                    out.append((lo, "min"))
                trend, hi = 1, i
        elif trend == 1:
            if v > x[hi]:
                hi = i
            elif x[hi] - v >= swing:
                out.append((hi, "max"))
                trend, lo = -1, i
        else:
            if v < x[lo]:
                lo = i
            elif v - x[lo] >= swing:
                out.append((lo, "min"))
                trend, hi = 1, i
    return out


def _nanmean(x: FloatArray) -> float:
    return float(np.nanmean(x)) if np.isfinite(x).any() else math.nan


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _median_heading(along: FloatArray, up: FloatArray, sl: slice, min_speed: float) -> float:
    a, u = along[sl], up[sl]
    ok = np.hypot(a, u) >= min_speed
    if not ok.any():
        return math.nan
    # Circular mean of the heading (deg, 0 = along the wave, +90 = straight up).
    return float(np.degrees(np.arctan2(np.mean(np.sin(np.arctan2(u[ok], a[ok]))),
                                       np.mean(np.cos(np.arctan2(u[ok], a[ok]))))))  # fmt: skip


def _segment_bounds(
    lip: FloatArray, i: int, kind: str, lo_lim: int, hi_lim: int, band: float, max_half: int
) -> tuple[int, int]:
    v = lip[i]

    def inside(j: int) -> bool:
        if not np.isfinite(lip[j]):
            return True
        return bool(lip[j] >= v - band) if kind == "bottom" else bool(lip[j] <= v + band)

    lo = i
    while lo - 1 >= max(lo_lim, i - max_half) and inside(lo - 1):
        lo -= 1
    hi = i
    while hi + 1 <= min(hi_lim, i + max_half) and inside(hi + 1):
        hi += 1
    return lo, hi


def segment_turns(sig: RideSignals, cfg: dict[str, Any]) -> list[Maneuver]:
    """Find turns (vertical heading reversals) and measure their features."""
    seg = cfg["segmentation"]
    fps = sig.fps if sig.fps > 0 else 1.0
    lip = gaussian_smooth(_fill_nan(sig.lip), float(cfg["signals"]["smooth_sigma_frames"]))
    lip[~np.isfinite(sig.lip)] = np.nan
    along, up = wave_velocities(sig, cfg)
    heading = np.degrees(np.arctan2(up, along))
    speed = np.hypot(along, up)
    min_speed = float(cfg["signals"]["min_speed"])
    rate = np.abs(np.degrees(np.gradient(np.unwrap(np.radians(heading))))) * fps
    rate[speed < min_speed] = 0.0

    ext = zigzag(lip, float(seg["min_vertical_swing"]))
    n = len(lip)
    max_half = max(1, round(float(seg["max_half_duration_s"]) * fps))
    win = max(1, round(float(seg["heading_window_s"]) * fps))
    turns: list[Maneuver] = []
    for k, (i, mm) in enumerate(ext):
        kind = "bottom" if mm == "max" else "top"
        lo_lim = (ext[k - 1][0] + i) // 2 + 1 if k > 0 else 0
        hi_lim = (i + ext[k + 1][0]) // 2 if k + 1 < len(ext) else n - 1
        core = float(seg["core_band"])
        c_lo, c_hi = _segment_bounds(lip, i, kind, lo_lim, hi_lim, core, max_half)
        band = core if kind == "bottom" else float(seg["top_band"])
        lo, hi = _segment_bounds(lip, i, kind, lo_lim, hi_lim, band, max_half)
        h_in = _median_heading(along, up, slice(max(0, c_lo - win), c_lo + 1), min_speed)
        h_out = _median_heading(along, up, slice(c_hi, min(n, c_hi + win + 1)), min_speed)
        angle = (
            abs(_wrap_deg(h_out - h_in)) if np.isfinite(h_in) and np.isfinite(h_out) else math.nan
        )
        rev = (along[lo : hi + 1] <= -float(cfg["cutback"]["min_reverse_speed"])).sum() / fps
        feats = {
            "t_start": float(sig.t[lo]),
            "t_peak": float(sig.t[i]),
            "t_end": float(sig.t[hi]),
            "duration_s": float((hi - lo + 1) / fps),
            "core_s": float((c_hi - c_lo + 1) / fps),
            "lip_at_peak": float(lip[i]),
            "lip_min": float(np.nanmin(lip[lo : hi + 1])),
            "heading_in_deg": h_in,
            "heading_out_deg": h_out,
            "turn_angle_deg": angle,
            "peak_rate_deg_s": float(rate[lo : hi + 1].max()),
            "reverse_s": float(rev),
            "foam": _nanmean(sig.foam[lo : hi + 1]),
            "face": _nanmean(sig.face[lo : hi + 1]) if sig.face is not None else math.nan,
            "along_speed": float(np.mean(along[lo : hi + 1])),
        }  # fmt: skip
        if sig.torso is not None:
            tor = sig.torso[lo : hi + 1]
            feats["torso_max_deg"] = float(np.nanmax(tor)) if np.isfinite(tor).any() else math.nan
        turns.append(
            Maneuver(
                "turn", kind, int(sig.frames[lo]), int(sig.frames[i]), int(sig.frames[hi]), feats
            )
        )
    return turns


def _f(x: float, nd: int = 2) -> str:
    return "?" if not np.isfinite(x) else f"{x:.{nd}f}"


def label_turn(m: Maneuver, cfg: dict[str, Any]) -> Maneuver:
    """Apply the README rules to one turn (in place) and record the reasons."""
    f = m.features
    lip, foam = f["lip_at_peak"], f["foam"]
    ae, fl, cb, tt = cfg["aerial"], cfg["floater"], cfg["cutback"], cfg["top_turn"]
    r = m.reasons
    face = f.get("face", math.nan)
    lip_trusted = not np.isfinite(face) or face >= float(ae["min_face"])
    if m.kind == "top" and f["lip_min"] <= float(ae["max_lip"]) and not lip_trusted:
        r.append(
            f"looks above the lip, but there is no unbroken wave face around the surfer "
            f"(face {_f(face)} < {ae['min_face']}): riding in whitewater, lip not reliable"
        )
        return m
    if m.kind == "top" and f["lip_min"] <= float(ae["max_lip"]):
        m.label = "aerial"
        r.append(
            f"feet {_f(-f['lip_min'])} body heights above the lip (≥ {_f(-float(ae['max_lip']))})"
        )
        return m
    if (
        m.kind == "top"
        and lip <= float(fl["max_lip"])
        and np.isfinite(foam) and foam >= float(fl["min_foam"])
        and f["along_speed"] >= float(fl["min_along_speed"])
        and f["duration_s"] >= float(fl["min_duration_s"])
    ):  # fmt: skip
        m.label = "floater"
        r.append(f"on the lip ({_f(lip)}) over whitewater (foam {_f(foam)} ≥ {fl['min_foam']}), "
                 f"travelling along the wave for {_f(f['duration_s'])} s")  # fmt: skip
        return m
    if m.kind == "bottom":
        if lip >= float(cfg["bottom_turn"]["min_lip"]):
            m.label = "bottom_turn"
            r.append(
                f"lowest point {_f(lip)} body heights below the lip "
                f"(≥ {cfg['bottom_turn']['min_lip']}), heading turns from down to up"
            )
        else:
            r.append(
                f"down→up reversal but only {_f(lip)} below the lip "
                f"(< {cfg['bottom_turn']['min_lip']}): not at the base of the wave"
            )
        return m
    # Top of the wave.
    if lip > float(tt["max_lip"]):
        r.append(f"up→down reversal {_f(lip)} below the lip (> {tt['max_lip']}): not near the lip")
        return m
    if (
        f["reverse_s"] >= float(cb["min_reverse_s"])
        and np.isfinite(foam) and foam <= float(cb["max_foam"])
    ):  # fmt: skip
        m.label = "cutback"
        r.append(f"travels back towards the breaking section for {_f(f['reverse_s'])} s "
                 f"(≥ {cb['min_reverse_s']}) on the open shoulder (foam {_f(foam)})")  # fmt: skip
        return m
    angle = f["turn_angle_deg"]
    if np.isfinite(angle) and angle < float(tt["min_angle_deg"]):
        r.append(f"near the lip ({_f(lip)}) but heading changes only {_f(angle, 0)}° "
                 f"(< {tt['min_angle_deg']}°)")  # fmt: skip
        return m
    snappy = f["peak_rate_deg_s"] >= float(tt["snap_min_rate_deg_s"]) or f["core_s"] <= float(
        tt["snap_max_duration_s"]
    )
    m.label = "snap" if snappy else "top_turn"
    r.append(f"turns back down at the lip ({_f(lip)} below it, ≤ {tt['max_lip']}) by "
             f"{_f(angle, 0)}° (≥ {tt['min_angle_deg']}°)")  # fmt: skip
    r.append(
        f"peak turn rate {_f(f['peak_rate_deg_s'], 0)}°/s, core {_f(f['core_s'])} s → "
        + ("short radius: snap" if snappy else "wider arc: top turn")
    )
    return m


def detect_takeoff(sig: RideSignals, cfg: dict[str, Any]) -> Maneuver | None:
    """Take-off at the start of the ride: torso goes from lying to standing."""
    if sig.torso is None:
        return None
    c = cfg["takeoff"]
    fps = sig.fps if sig.fps > 0 else 1.0
    n = min(len(sig.torso), max(2, round(float(c["window_s"]) * fps)))
    tor = sig.torso[:n]
    lying = np.nonzero(tor >= float(c["lying_torso_deg"]))[0]
    if lying.size == 0:
        return None
    after = np.nonzero(tor[lying[0] :] <= float(c["standing_torso_deg"]))[0]
    if after.size == 0:
        return None
    lo, hi = int(lying[0]), int(lying[0] + after[0])
    m = Maneuver("take_off", "takeoff", int(sig.frames[lo]), int(sig.frames[(lo + hi) // 2]),
                 int(sig.frames[hi]),
                 {"t_start": float(sig.t[lo]), "t_end": float(sig.t[hi]),
                  "duration_s": float((hi - lo + 1) / fps)})  # fmt: skip
    m.reasons.append(f"torso from {_f(float(tor[lo]), 0)}° (lying, ≥ {c['lying_torso_deg']}°) to "
                     f"{_f(float(tor[hi]), 0)}° (standing, ≤ {c['standing_torso_deg']}°) "
                     f"at the start of the ride")  # fmt: skip
    return m


def detect_tubes(sig: RideSignals, cfg: dict[str, Any]) -> list[Maneuver]:
    """Spans where the surfer is low under the lip, in foam, and hidden from the pose model."""
    if sig.pose_valid is None:
        return []
    c = cfg["tube"]
    fps = sig.fps if sig.fps > 0 else 1.0
    with np.errstate(invalid="ignore"):
        cand = (sig.lip >= float(c["min_lip"])) & (sig.foam >= float(c["min_foam"]))
    hidden = ~sig.pose_valid
    out: list[Maneuver] = []
    i = 0
    n = len(cand)
    win = max(1, round(0.5 * fps))
    while i < n:
        if not cand[i]:
            i += 1
            continue
        j = i
        while j < n and cand[j]:
            j += 1
        dur = (j - i) / fps
        hidden_frac = float(hidden[i:j].mean())
        if dur >= float(c["min_duration_s"]) and hidden_frac >= 1 - float(c["max_pose_valid"]):
            m = Maneuver("tube", "span", int(sig.frames[i]), int(sig.frames[(i + j - 1) // 2]),
                         int(sig.frames[j - 1]),
                         {"t_start": float(sig.t[i]), "t_end": float(sig.t[j - 1]),
                          "duration_s": dur, "hidden_frac": hidden_frac})  # fmt: skip
            m.reasons.append(f"{_f(dur)} s under the lip in whitewater with the body hidden "
                             f"{_f(100 * hidden_frac, 0)}% of the time")  # fmt: skip
            out.append(m)
        i = max(j, i + win)
    return out


def key_frames(start: int, peak: int, end: int, n: int) -> list[int]:
    """``n`` evenly spaced frames over the segment, with the one nearest the peak
    replaced by the peak itself (never more than ``n`` frames)."""
    frames = [int(v) for v in np.linspace(start, end, n).round()]
    nearest = min(range(len(frames)), key=lambda i: abs(frames[i] - peak))
    frames[nearest] = peak
    return sorted(set(frames))


def label_ride(sig: RideSignals, cfg: dict[str, Any]) -> list[Maneuver]:
    """Full rule labelling of a ride, sorted by start time."""
    out = [label_turn(m, cfg) for m in segment_turns(sig, cfg)]
    to = detect_takeoff(sig, cfg)
    if to is not None:
        out = [m for m in out if m.start > to.end] + [to]
    out += detect_tubes(sig, cfg)
    out.sort(key=lambda m: m.start)
    n_kf = max(1, int(cfg["key_frames"]["per_segment"]))
    for m in out:
        m.key_frames = key_frames(m.start, m.peak, m.end, n_kf)
    return out
