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
    "take_off", "fade", "bombeo", "bottom_turn", "top_turn", "snap", "re_entry",
    "closeout_re_entry", "cutback", "roundhouse_cutback", "carve", "floater", "aerial", "tube",
    "caida", "giro_360", "turn",
)  # fmt: skip
"""Rule labels; ``turn`` = a turn the rules could not classify (or an ambiguous one, with
``candidates``). Definitions: ``config/knowledge/maniobras.yaml``."""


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
    lean_back: FloatArray | None = None  # torso tilt against the travel direction (-1..1), pose
    hip_height: FloatArray | None = None  # hips above ankles (torso lengths), pose
    box_aspect: FloatArray | None = None  # surfer box width / height (lying ≫ 1, standing < 1)
    face_h: FloatArray | None = None  # wave face height (base - crest) in box heights, per frame
    spray: FloatArray | None = (
        None  # spray near the surfer (surfread.spray), box areas; NaN unknown
    )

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
    attrs: list[str] = field(default_factory=list)  # modifiers, e.g. "layback"
    candidates: list[str] = field(default_factory=list)  # ambiguous: the labels in doubt


def _fill_nan(x: FloatArray) -> FloatArray:
    ok = np.isfinite(x)
    if ok.all() or not ok.any():
        return np.nan_to_num(x.astype(np.float64), nan=0.0)
    idx = np.arange(len(x))
    return np.interp(idx, idx[ok], x[ok])


def wave_velocities(sig: RideSignals, cfg: dict[str, Any]) -> tuple[FloatArray, FloatArray]:
    """(along, up) velocities in box heights per second, smoothed."""
    fps = sig.fps if sig.fps > 0 else 1.0
    sigma = float(cfg["signals"]["smooth_sigma_s"]) * fps
    along = np.gradient(_fill_nan(sig.stab_x)) * fps * sig.travel_sign / max(sig.box_h, 1e-6)
    up = -np.gradient(_fill_nan(sig.lip)) * fps
    return gaussian_smooth(along, sigma), gaussian_smooth(up, sigma)


def zigzag(x: FloatArray, swing: float, end_swing: float | None = None) -> list[tuple[int, str]]:
    """Alternating extrema of ``x`` whose swings exceed ``swing``.

    Returns ``(index, "max" | "min")``; NaNs are skipped. An extreme is confirmed
    once the series has retraced by ``swing`` from it. The very first sample is never
    reported (we cannot know it was a turning point). ``end_swing`` (clip mode): the
    series ends mid-manoeuvre, so the last tracked extreme is also confirmed if it has
    retraced at least this much by the end.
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
    if end_swing is not None:
        last = float(x[int(idx[-1])])
        if trend == 0:  # one long move in the clip, e.g. all the way up to the lip
            if x[first] - x[lo] >= swing:
                trend = -1
            elif x[hi] - x[first] >= swing:
                trend = 1
        if trend == 1 and hi != int(idx[-1]) and x[hi] - last >= end_swing:
            out.append((hi, "max"))
        elif trend == -1 and lo != int(idx[-1]) and last - x[lo] >= end_swing:
            out.append((lo, "min"))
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


def face_position(sig: RideSignals, cfg: dict[str, Any]) -> FloatArray | None:
    """Height on the wave face as a fraction of the face (0 = crest, 1 = base), or None.

    A coach says "low" or "high" on the wave whatever its size; body heights do not: on a
    2-body face the surfer climbs only ~0.6 body heights from bottom turn to snap (own
    Zarautz clips, coach's annotation: bottom turns at 0.54 of the face, top turns at 0.18,
    AUC 0.99 against 0.88 in body heights). None when the face height is unknown in too many
    frames (``segmentation.face.min_known``) or the option is off."""
    fc = cfg["segmentation"].get("face")
    if not fc or not fc.get("enabled", False) or sig.face_h is None:
        return None
    fh = np.asarray(sig.face_h, dtype=float)
    ok = np.isfinite(fh) & (fh > float(fc["min_face_h"]))
    if ok.mean() < float(fc["min_known"]):
        return None
    fh = _fill_nan(np.where(ok, fh, np.nan))
    return np.asarray(sig.lip, dtype=float) / fh


def segment_turns(sig: RideSignals, cfg: dict[str, Any], clip: bool = False) -> list[Maneuver]:
    """Find turns (vertical heading reversals) and measure their features.

    The zig-zag runs on the height as a fraction of the face (:func:`face_position`) when it
    is known, else on the distance below the lip in body heights.
    ``clip``: the series may end mid-turn (``clip.end_swing`` closes the last one)."""
    seg = cfg["segmentation"]
    fps = sig.fps if sig.fps > 0 else 1.0
    sigma = float(cfg["signals"]["smooth_sigma_s"]) * fps
    lip = gaussian_smooth(_fill_nan(sig.lip), sigma)
    lip[~np.isfinite(sig.lip)] = np.nan
    pos_raw = face_position(sig, cfg)
    if pos_raw is not None:
        pos = gaussian_smooth(_fill_nan(pos_raw), sigma)
        pos[~np.isfinite(pos_raw)] = np.nan
        units = seg["face"]
    else:
        pos, units = lip, seg
    along, up = wave_velocities(sig, cfg)
    heading = np.degrees(np.arctan2(up, along))
    speed = np.hypot(along, up)
    min_speed = float(cfg["signals"]["min_speed"])
    rate = np.abs(np.degrees(np.gradient(np.unwrap(np.radians(heading))))) * fps
    rate[speed < min_speed] = 0.0

    end_swing = float(cfg["clip"]["end_swing"]) if clip else None
    if end_swing is not None and pos_raw is not None:
        end_swing = float(units.get("end_swing", end_swing))
    min_swing = float(units["min_vertical_swing"])
    if pos_raw is not None and units.get("min_swing_body") is not None and sig.face_h is not None:
        # Surfers swing about the same number of body heights on any wave (coach's turns:
        # ~0.7 on 2- and 3-body faces), so on a big face the swing is a smaller fraction of
        # it: the threshold is also met by ``min_swing_body`` body heights.
        fh = float(np.nanmedian(sig.face_h)) if np.isfinite(sig.face_h).any() else math.nan
        if np.isfinite(fh) and fh > 0:
            min_swing = min(min_swing, float(units["min_swing_body"]) / fh)
    ext = zigzag(pos, min_swing, end_swing)
    n = len(lip)
    max_half = max(1, round(float(seg["max_half_duration_s"]) * fps))
    win = max(1, round(float(seg["heading_window_s"]) * fps))
    turns: list[Maneuver] = []
    for k, (i, mm) in enumerate(ext):
        kind = "bottom" if mm == "max" else "top"
        lo_lim = (ext[k - 1][0] + i) // 2 + 1 if k > 0 else 0
        hi_lim = (i + ext[k + 1][0]) // 2 if k + 1 < len(ext) else n - 1
        core = float(units["core_band"])
        c_lo, c_hi = _segment_bounds(pos, i, kind, lo_lim, hi_lim, core, max_half)
        band = core if kind == "bottom" else float(units["top_band"])
        lo, hi = _segment_bounds(pos, i, kind, lo_lim, hi_lim, band, max_half)
        h_in = _median_heading(along, up, slice(max(0, c_lo - win), c_lo + 1), min_speed)
        h_out = _median_heading(along, up, slice(c_hi, min(n, c_hi + win + 1)), min_speed)
        angle = (
            abs(_wrap_deg(h_out - h_in)) if np.isfinite(h_in) and np.isfinite(h_out) else math.nan
        )
        min_rev = float(cfg["cutback"]["min_reverse_speed"])
        reversing = along[lo : hi + 1] <= -min_rev
        rev = reversing.sum() / fps
        # Rebound after a reversal: back to travelling with the wave (roundhouse cutback).
        rebound = math.nan
        if reversing.any():
            last_rev = lo + int(np.nonzero(reversing)[0][-1])
            limit = min(n - 1, hi + round(float(cfg["roundhouse"]["max_rebound_s"]) * fps))
            fwd = np.nonzero(along[last_rev : limit + 1] >= min_rev)[0]
            if fwd.size:
                rebound = float(fwd[0] / fps)
        third = max(1, (hi - lo + 1) // 3)
        # A cutback keeps travelling back towards the foam well after its turn core: the
        # longest run against the wave that starts between the peak and the end of the
        # segment, followed for up to ``cutback.after_window_s`` past it.
        after_lim = min(n, hi + 1 + round(float(cfg["cutback"]["after_window_s"]) * fps))
        rev_after, k2 = 0, i
        while k2 <= hi:
            if along[k2] <= -min_rev:
                j2 = k2
                while j2 < after_lim and along[j2] <= -min_rev:
                    j2 += 1
                rev_after = max(rev_after, j2 - k2)
                k2 = j2
            else:
                k2 += 1
        # Stall: snaps stop for a few frames while the tail throws spray; top turns keep
        # moving (coach's Zarautz turns: a stop >= 0.2 s in 80 % of snaps, 20 % of top turns).
        speed = np.hypot(along, up)
        pre = speed[max(0, lo - round(0.5 * fps)) : lo]
        v_in = (
            float(np.nanmedian(pre))
            if np.isfinite(pre).sum() >= 3
            else float(np.nanmedian(speed[lo : min(n, lo + 4)]))
        )
        stall_rel = float(cfg["top_turn"].get("stall_rel_speed", 0.35))
        slow = speed[lo : hi + 1] < stall_rel * v_in if v_in > 0 else np.zeros(hi - lo + 1, bool)
        run = best_run = 0
        for sl in slow:
            run = run + 1 if sl else 0
            best_run = max(best_run, run)
        # Back and forth (re-entry): travel back towards where the surfer came from, then
        # with the wave again, around the turn.
        re_cfg = cfg["re_entry"]
        w_lo = max(0, lo - round(0.2 * fps))
        w_hi = min(n, hi + 1 + round(float(re_cfg.get("after_s", 0.6)) * fps))
        back = np.nonzero(along[w_lo:w_hi] <= -min_rev)[0]
        back_s = len(back) / fps
        returns = bool(back.size) and bool(np.any(along[w_lo + int(back[-1]) : w_hi] >= min_rev))
        # Spray (coach: "no spray, no snap"): time with spray from just before the turn to
        # just after it (the window the coach saw when drawing it).
        spray_s = math.nan
        if sig.spray is not None:
            s_lo = max(0, lo - round(0.2 * fps))
            s_hi = min(n, hi + 1 + round(0.4 * fps))
            sp = sig.spray[s_lo:s_hi]
            if np.isfinite(sp).any():
                thr_sp = float(cfg.get("spray", {}).get("frame_area", math.inf))
                spray_s = float(np.sum(sp[np.isfinite(sp)] >= thr_sp)) / fps
        feats = {
            "spray_s": spray_s,
            "stall_s": best_run / fps,
            "back_s": back_s,
            "back_returns": float(returns),
            "t_start": float(sig.t[lo]),
            "t_peak": float(sig.t[i]),
            "t_end": float(sig.t[hi]),
            "duration_s": float((hi - lo + 1) / fps),
            "core_s": float((c_hi - c_lo + 1) / fps),
            "lip_at_peak": float(lip[i]),
            "lip_min": float(np.nanmin(lip[lo : hi + 1])) if np.isfinite(lip[lo : hi + 1]).any()
            else math.nan,
            "face_pos": float(pos[i]) if pos_raw is not None else math.nan,
            "face_pos_min": float(np.nanmin(pos[lo : hi + 1]))
            if pos_raw is not None and np.isfinite(pos[lo : hi + 1]).any()
            else math.nan,
            "heading_in_deg": h_in,
            "heading_out_deg": h_out,
            "turn_angle_deg": angle,
            "peak_rate_deg_s": float(rate[lo : hi + 1].max()),
            "reverse_s": float(rev),
            "reverse_after_s": float(rev_after / fps),
            "foam": _nanmean(sig.foam[lo : hi + 1]),
            "foam_start": _nanmean(sig.foam[lo : lo + 2 * third]),
            "foam_end": _nanmean(sig.foam[hi + 1 - third : hi + 1]),
            "rebound_s": rebound,
            "attack_deg": h_in,
            "end_frame_rel": float(hi),
            "ride_frames": float(n),
            "face": _nanmean(sig.face[lo : hi + 1]) if sig.face is not None else math.nan,
            "along_speed": float(np.mean(along[lo : hi + 1])),
        }  # fmt: skip
        if sig.torso is not None:
            tor = sig.torso[lo : hi + 1]
            feats["torso_max_deg"] = float(np.nanmax(tor)) if np.isfinite(tor).any() else math.nan
            if sig.lean_back is not None:
                lb = cfg["layback"]
                lean = sig.lean_back[lo : hi + 1].copy()
                with np.errstate(invalid="ignore"):
                    upright_ok = (tor >= float(lb["min_torso_deg"])) & (
                        tor <= float(lb["max_torso_deg"])
                    )
                # Against the LOCAL travel: after a turn the surfer goes the other way.
                vx = np.gradient(sig.stab_x[lo : hi + 1]) if hi > lo else np.zeros(1)
                lean *= sig.travel_sign * np.where(vx < 0, -1.0, 1.0)
                lean[~upright_ok] = np.nan
                if sig.pose_valid is not None:
                    lean[~sig.pose_valid[lo : hi + 1]] = np.nan
                hold = max(1, round(float(lb["min_hold_s"]) * fps))
                feats["lean_back_max"] = _sustained_max(lean, hold)
        turns.append(
            Maneuver(
                "turn", kind, int(sig.frames[lo]), int(sig.frames[i]), int(sig.frames[hi]), feats
            )
        )
    return turns


def _f(x: float, nd: int = 2) -> str:
    return "?" if not np.isfinite(x) else f"{x:.{nd}f}"


def _ambiguous(m: Maneuver, cands: list[str], why: str) -> Maneuver:
    m.label = "turn"
    m.candidates = cands
    m.reasons.append(f"ambiguous between {' / '.join(cands)}: {why}")
    return m


def _carve_ok(f: dict[str, float], cfg: dict[str, Any]) -> bool:
    c = cfg["carve"]
    angle, torso = f["turn_angle_deg"], f.get("torso_max_deg", math.nan)
    return (
        np.isfinite(angle) and angle >= float(c["min_angle_deg"])
        and f["duration_s"] >= float(c["min_duration_s"])
        and f["peak_rate_deg_s"] <= float(c["max_rate_deg_s"])
        and (not np.isfinite(torso) or torso >= float(c["min_torso_deg"]))
    )  # fmt: skip


def _label_carve(m: Maneuver, cfg: dict[str, Any], where: str) -> Maneuver:
    f, c = m.features, cfg["carve"]
    if _carve_ok(f, cfg):
        m.label = "carve"
        m.reasons.append(
            f"{where}: long ({_f(f['duration_s'])} s ≥ {c['min_duration_s']}) wide turn of "
            f"{_f(f['turn_angle_deg'], 0)}° with a gentle rate ({_f(f['peak_rate_deg_s'], 0)}°/s "
            f"≤ {c['max_rate_deg_s']})"
        )
    else:
        m.reasons.append(f"{where}: not a long, wide carve either")
    return m


def label_turn(m: Maneuver, cfg: dict[str, Any]) -> Maneuver:
    """Apply the rules (priority of ``maniobras.yaml``) to one turn and record the reasons."""
    f = m.features
    lip, foam = f["lip_at_peak"], f["foam"]
    ae, fl, cb, tt = cfg["aerial"], cfg["floater"], cfg["cutback"], cfg["top_turn"]
    re, rh, amb = cfg["re_entry"], cfg["roundhouse"], cfg["ambiguity"]
    r = m.reasons
    face = f.get("face", math.nan)
    lip_trusted = not np.isfinite(face) or face >= float(ae["min_face"])
    aerial_lip = float(ae["max_lip"])
    band = float(amb["aerial_lip_band"])
    above_face = np.isfinite(f.get("face_pos_min", math.nan)) and f["face_pos_min"] <= float(
        ae.get("max_face_pos", -math.inf)
    )
    if (
        m.kind == "top" and f["lip_min"] <= float(re["max_lip"]) and not lip_trusted
        and not above_face
    ):  # fmt: skip
        r.append(
            f"looks above the lip, but there is no unbroken wave face around the surfer "
            f"(face {_f(face)} < {ae['min_face']}): riding in whitewater, lip not reliable"
        )
        return m
    if m.kind == "top" and aerial_lip - band < f["lip_min"] <= aerial_lip + band:
        return _ambiguous(
            m, ["aerial", "re_entry"],
            f"feet {_f(-f['lip_min'])} body heights above the lip, within {band} of the aerial "
            f"threshold ({_f(-aerial_lip)}): the board may or may not leave the water",
        )  # fmt: skip
    if m.kind == "top" and f["lip_min"] <= aerial_lip:
        m.label = "aerial"
        r.append(f"feet {_f(-f['lip_min'])} body heights above the lip (≥ {_f(-aerial_lip)})")
        return m
    # Small waves: the feet clear the crest by a fraction of the face (coach's Zarautz
    # aerials -0.04..-0.28; snaps and top turns stay at or below it, >= 0.04).
    fmin = f.get("face_pos_min", math.nan)
    # In the air the ring around the surfer is sky and spray, not an unbroken face, so the
    # face check would veto every aerial; with the crest and base tracked it is not needed.
    if (
        m.kind == "top" and np.isfinite(fmin)
        and fmin <= float(ae.get("max_face_pos", -math.inf))
    ):  # fmt: skip
        m.label = "aerial"
        thr = -float(ae["max_face_pos"])
        r.append(f"feet {_f(-fmin)} of the face above the crest (≥ {_f(thr)})")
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
    fpos = f.get("face_pos", math.nan)
    bt = cfg["bottom_turn"]
    if m.kind == "bottom" and np.isfinite(fpos):
        if fpos >= float(bt["min_face_pos"]) or lip >= float(bt["min_lip"]):
            m.label = "bottom_turn"
            r.append(
                f"lowest point at {_f(fpos)} of the face below the crest "
                f"(≥ {bt['min_face_pos']}), heading turns from down to up"
            )
            return m
        r.append(
            f"down→up reversal at only {_f(fpos)} of the face below the crest "
            f"(< {bt['min_face_pos']}): not in the lower part of the wave"
        )
        return _label_carve(m, cfg, "mid-face")
    if m.kind == "bottom":
        if lip >= float(cfg["bottom_turn"]["min_lip"]):
            m.label = "bottom_turn"
            r.append(
                f"lowest point {_f(lip)} body heights below the lip "
                f"(≥ {cfg['bottom_turn']['min_lip']}), heading turns from down to up"
            )
            return m
        r.append(
            f"down→up reversal but only {_f(lip)} below the lip "
            f"(< {cfg['bottom_turn']['min_lip']}): not at the base of the wave"
        )
        return _label_carve(m, cfg, "mid-face")
    # Top of the wave (or an up→down reversal on the face).
    angle = f["turn_angle_deg"]
    attack = f.get("attack_deg", math.nan)
    if (
        f["lip_min"] <= float(re["max_lip"])
        and np.isfinite(attack) and attack >= float(re["min_attack_deg"])
        and (not np.isfinite(angle) or angle >= float(tt["min_angle_deg"]))
    ):  # fmt: skip
        m.label = "re_entry"
        r.append(
            f"near-vertical attack ({_f(attack, 0)}° ≥ {re['min_attack_deg']}°), feet "
            f"{_f(-f['lip_min'])} above the lip line (≥ {_f(-float(re['max_lip']))}) and back down"
        )
        return _layback(m, cfg)
    high = (np.isfinite(fpos) and fpos <= float(tt["max_face_pos"])) or lip <= float(tt["max_lip"])
    back_s = f.get("back_s", 0.0)
    if (
        high and back_s >= float(re.get("min_back_s", math.inf))
        and back_s <= float(re.get("max_back_s", 0.0)) and f.get("back_returns", 0.0) > 0
    ):  # fmt: skip
        m.label = "re_entry"
        r.append(
            f"high on the wave, goes back the way it came for {_f(back_s)} s "
            f"(≥ {re['min_back_s']} s) and turns again the original way"
        )
        return _layback(m, cfg)
    foam_start = f.get("foam_start", foam)
    rev_after = f.get("reverse_after_s", 0.0)
    if (
        f["reverse_s"] >= float(cb["min_reverse_s"])
        and (not np.isfinite(foam_start) or foam_start <= float(cb["max_foam"]))
    ) or rev_after >= float(cb["min_reverse_after_s"]):
        foam_end, rebound = f.get("foam_end", math.nan), f.get("rebound_s", math.nan)
        if (
            np.isfinite(foam_end) and foam_end >= float(rh["min_foam_end"])
            and np.isfinite(rebound) and rebound <= float(rh["max_rebound_s"])
        ):  # fmt: skip
            m.label = "roundhouse_cutback"
            r.append(
                f"cutback ({_f(f['reverse_s'])} s back towards the breaking section) that reaches "
                f"the foam (foam {_f(foam_end)} ≥ {rh['min_foam_end']}) and turns back with the "
                f"wave after {_f(rebound)} s"
            )
            return _layback(m, cfg)
        m.label = "cutback"
        if rev_after >= float(cb["min_reverse_after_s"]):
            r.append(
                f"turns at the top and keeps travelling back towards the breaking section for "
                f"{_f(rev_after)} s (≥ {cb['min_reverse_after_s']})"
            )
        else:
            r.append(
                f"travels back towards the breaking section for {_f(f['reverse_s'])} s "
                f"(≥ {cb['min_reverse_s']}) on the open shoulder (foam {_f(foam_start)})"
            )
        return _layback(m, cfg)
    if float(amb["cutback_min_reverse_s"]) <= f["reverse_s"] < float(cb["min_reverse_s"]) and (
        _carve_ok(f, cfg)
    ):
        return _ambiguous(
            m, ["carve", "cutback"],
            f"wide turn that travels back only {_f(f['reverse_s'])} s "
            f"(cutback needs {cb['min_reverse_s']} s)",
        )  # fmt: skip
    # High on the wave by either measure: the face fraction (small waves) or the distance
    # to the lip in body heights (broadcast clips, where the base is less certain).
    if np.isfinite(fpos) and fpos > float(tt["max_face_pos"]) and lip > float(tt["max_lip"]):
        r.append(f"up→down reversal at {_f(fpos)} of the face below the crest "
                 f"(> {tt['max_face_pos']}): not in the upper part of the wave")  # fmt: skip
        return _label_carve(m, cfg, "open face")
    if not np.isfinite(fpos) and lip > float(tt["max_lip"]):
        r.append(f"up→down reversal {_f(lip)} below the lip (> {tt['max_lip']}): not near the lip")
        return _label_carve(m, cfg, "open face")
    # On the face-fraction path the up→down reversal high on the face already is the turn
    # (the zig-zag saw the climb and the descent); the trajectory angle, flattened by the
    # camera, is only required on the body-height path (``top_turn.angle_with_face``).
    need_angle = not np.isfinite(fpos) or bool(tt.get("angle_with_face", True))
    if need_angle and np.isfinite(angle) and angle < float(tt["min_angle_deg"]):
        r.append(f"near the lip ({_f(lip)}) but heading changes only {_f(angle, 0)}° "
                 f"(< {tt['min_angle_deg']}°)")  # fmt: skip
        return m
    if tt.get("snap_min_stall_s") is not None and np.isfinite(f.get("stall_s", math.nan)):
        stall = f["stall_s"]
        thr = tt["snap_min_stall_s"]
        stalls = stall >= float(thr)
        spray_s = f.get("spray_s", math.nan)
        mode = str(tt.get("snap_rule", "stall"))
        sthr = tt.get("snap_min_spray_s")
        r.append(f"turns back down high on the wave ({_f(lip)} below the lip)")
        giro_max = tt.get("giro_max_angle_deg")
        if giro_max is not None and not stalls and np.isfinite(angle) and angle < float(giro_max):
            # Coach's plain linking turns ("giro") barely change heading (median 15° against
            # 73-80° for snaps, top turns and re-entries) and do not stop.
            m.label = "turn"
            r.append(f"heading changes only {_f(angle, 0)}° (< {giro_max}°) without stopping: "
                     "a linking turn")  # fmt: skip
            return m
        pump_core = tt.get("bombeo_min_core_s")
        core_s = f.get("core_s", math.nan)
        slow = pump_core is not None and np.isfinite(core_s) and core_s > float(pump_core)
        if slow and not stalls:
            # A long, slow swing high on the wave without a stop is pumping, not a turn
            # (coach's blind review: SurfRead's rejected top turns lasted 1.2-1.4 s, no stall).
            m.label = "bombeo"
            r.append(f"slow swing of {_f(core_s)} s (> {pump_core} s) without stopping: pumping")
            return m
        if mode != "stall" and sthr is not None and np.isfinite(spray_s):
            sprays = spray_s >= float(sthr)
            snap = {"spray": sprays, "either": sprays or stalls, "both": sprays and stalls}[mode]
            m.label = "snap" if snap else "top_turn"
            r.append(f"throws spray for {_f(spray_s)} s ({'≥' if sprays else '<'} {sthr} s)"
                     f" and stops {_f(stall)} s ({'≥' if stalls else '<'} {thr} s)")  # fmt: skip
            r.append("the tail slides out: snap" if snap else "continuous arc: top turn")
            return _layback(m, cfg)
        m.label = "snap" if stalls else "top_turn"
        if m.label == "snap":
            r.append(f"stops for {_f(stall)} s while turning (≥ {thr} s): the tail slides out")
        else:
            r.append(f"stops only {_f(stall)} s (< {thr} s): continuous arc, top turn")
        return _layback(m, cfg)
    rate_thr = float(tt["snap_min_rate_deg_s"])
    rband = float(amb["snap_rate_band"]) * rate_thr
    short_core = f["core_s"] <= float(tt["snap_max_duration_s"])
    if not short_core and abs(f["peak_rate_deg_s"] - rate_thr) <= rband:
        return _ambiguous(
            m, ["snap", "top_turn"],
            f"peak turn rate {_f(f['peak_rate_deg_s'], 0)}°/s is within {_f(rband, 0)}°/s of the "
            f"snap threshold ({_f(rate_thr, 0)}°/s)",
        )  # fmt: skip
    snappy = f["peak_rate_deg_s"] >= rate_thr or short_core
    m.label = "snap" if snappy else "top_turn"
    r.append(f"turns back down at the lip ({_f(lip)} below it, ≤ {tt['max_lip']}) by "
             f"{_f(angle, 0)}° (≥ {tt['min_angle_deg']}°)")  # fmt: skip
    r.append(
        f"peak turn rate {_f(f['peak_rate_deg_s'], 0)}°/s, core {_f(f['core_s'])} s → "
        + ("short radius: snap" if snappy else "wider arc: top turn")
    )
    return _layback(m, cfg)


def _sustained_max(x: FloatArray, hold: int) -> float:
    """Largest value held for ``hold`` consecutive finite frames (NaN if never)."""
    best = math.nan
    for k in range(len(x) - hold + 1):
        w = x[k : k + hold]
        if np.isfinite(w).all():
            v = float(w.min())
            best = v if not np.isfinite(best) else max(best, v)
    return best


def _layback(m: Maneuver, cfg: dict[str, Any]) -> Maneuver:
    """Add the ``layback`` attribute when the torso lies back against the travel."""
    lb = cfg["layback"]
    lean = m.features.get("lean_back_max", math.nan)
    if np.isfinite(lean) and lean >= float(lb["min_lean_back"]):
        m.attrs.append("layback")
        m.reasons.append(
            f"layback: torso laid back against the travel ({_f(lean)} ≥ {lb['min_lean_back']})"
        )
    return m


def _runs(mask: npt.NDArray[np.bool_]) -> list[tuple[int, int]]:
    """``(start, end)`` (inclusive) of every run of True."""
    out: list[tuple[int, int]] = []
    k = 0
    while k < len(mask):
        if mask[k]:
            j = k
            while j + 1 < len(mask) and mask[j + 1]:
                j += 1
            out.append((k, j))
            k = j + 1
        else:
            k += 1
    return out


def _fill_gaps(x: FloatArray, max_gap: int) -> FloatArray:
    """Linear interpolation over NaN runs of at most ``max_gap`` samples (longer stay NaN)."""
    out = x.copy()
    bad = ~np.isfinite(out)
    i, n = 0, len(out)
    while i < n:
        if not bad[i]:
            i += 1
            continue
        j = i
        while j < n and bad[j]:
            j += 1
        if i > 0 and j < n and j - i <= max_gap:
            out[i:j] = np.linspace(out[i - 1], out[j], j - i + 2)[1:-1]
        i = j
    return out


def body_states(
    sig: RideSignals, cfg: dict[str, Any]
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Per frame: (lying, standing) from the surfer's box and, where it exists, the pose.

    A lying surfer is often too small and flat for the pose model, but their box is
    clearly wider than tall; standing up makes it taller than wide. The pose adds
    evidence where it is trusted (a flat torso with the hips down at the board; an
    inverted torso or a deep crouch is not lying)."""
    c = cfg["takeoff"]
    n = len(sig.frames)
    gap = max(1, round(float(c["fill_gap_s"]) * (sig.fps if sig.fps > 0 else 30.0)))
    lying = np.zeros(n, dtype=bool)
    standing = np.zeros(n, dtype=bool)
    box_wide = np.zeros(n, dtype=bool)
    with np.errstate(invalid="ignore"):
        # Hips well above the feet (where the pose sees them) = crouching, never lying.
        hips_up = (
            sig.hip_height > float(c["max_lying_hip_height"])
            if sig.hip_height is not None
            else np.zeros(n, dtype=bool)
        )
        if sig.box_aspect is not None:
            box_wide = sig.box_aspect >= float(c["lying_min_aspect"])
            lying |= box_wide & ~hips_up
            standing |= sig.box_aspect <= float(c["standing_max_aspect"])
            # A prone surfer's box is often only ~1.4 wide (arms and board foreshortened); with
            # the hips at the feet's height (pose, short gaps filled) that is lying too
            # (own MAH00012: aspect 1.2-1.5 and hips -0.3..0.2 torso lengths before the pop-up).
            if sig.hip_height is not None and c.get("lying_low_hips_aspect") is not None:
                hh = _fill_gaps(np.asarray(sig.hip_height, dtype=float), gap)
                hips_low = hh <= float(c["lying_low_hips"])
                lying |= (sig.box_aspect >= float(c["lying_low_hips_aspect"])) & hips_low
        if sig.torso is not None:
            tor = sig.torso
            flat = (tor >= float(c["lying_torso_deg"])) & (tor <= float(c["max_lying_torso_deg"]))
            lying |= flat & ~hips_up
            # An upright torso counts unless the box still says the surfer is lying.
            standing |= (tor <= float(c["standing_torso_deg"])) & ~box_wide
    if sig.hip_height is not None and c.get("lying_low_hips_aspect") is not None:
        # With hip data, an upright torso counts as standing only with the hips seen up; where
        # the pose is missing (often while the surfer pops up) only a tall box says standing.
        hh = _fill_gaps(np.asarray(sig.hip_height, dtype=float), gap)
        tall = (
            sig.box_aspect <= float(c["standing_max_aspect"])
            if sig.box_aspect is not None
            else np.zeros(n, dtype=bool)
        )
        with np.errstate(invalid="ignore"):
            standing &= tall | (hh > float(c["lying_low_hips"]))
    standing &= ~lying
    return lying, standing


def detect_takeoff(sig: RideSignals, cfg: dict[str, Any]) -> Maneuver | None:
    """Take-off: the ride (or clip) STARTS with the surfer lying and later they stand up.

    Lying down again later and standing up is not a take-off (it is ``other``): only a
    lying run that begins at the very start counts."""
    if sig.torso is None and sig.box_aspect is None:
        return None
    c = cfg["takeoff"]
    fps = sig.fps if sig.fps > 0 else 1.0
    n = min(len(sig.frames), max(2, round(float(c["window_s"]) * fps)))
    lying, standing = (x[:n] for x in body_states(sig, cfg))
    runs = _runs(lying)
    if not runs:
        return None
    lo, lie_end = runs[0]
    if lo > round(float(c["max_start_s"]) * fps):
        return None  # starts standing (or unseen): not a take-off
    if lie_end - lo + 1 < max(1, round(float(c["min_lying_s"]) * fps)):
        return None
    need = max(1, round(float(c["min_standing_s"]) * fps))
    up = next(((a, b) for a, b in _runs(standing) if a > lie_end and b - a + 1 >= need), None)
    if up is None:
        return None
    hi = up[0]
    m = Maneuver("take_off", "takeoff", int(sig.frames[lo]), int(sig.frames[(lo + hi) // 2]),
                 int(sig.frames[hi]),
                 {"t_start": float(sig.t[lo]), "t_end": float(sig.t[hi]),
                  "duration_s": float((hi - lo + 1) / fps),
                  "lying_s": float((lie_end - lo + 1) / fps)})  # fmt: skip
    m.reasons.append(
        f"starts lying for {_f((lie_end - lo + 1) / fps)} s (box width/height "
        f"≥ {c['lying_min_aspect']}, or flat torso) and stands up at "
        f"{_f(float(sig.t[hi]) - float(sig.t[0]))} s "
        f"(held ≥ {c['min_standing_s']} s)"
    )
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


def detect_pumping(sig: RideSignals, turns: list[Maneuver], cfg: dict[str, Any]) -> list[Maneuver]:
    """Pumping: several small up/down swings on the face, with the wave, outside any turn."""
    c = cfg["bombeo"]
    fps = sig.fps if sig.fps > 0 else 1.0
    lip = gaussian_smooth(_fill_nan(sig.lip), float(cfg["signals"]["smooth_sigma_s"]) * fps)
    lip[~np.isfinite(sig.lip)] = np.nan
    along, _up = wave_velocities(sig, cfg)
    busy = np.zeros(len(lip), dtype=bool)
    for m in turns:
        busy[(sig.frames >= m.start) & (sig.frames <= m.end)] = True
    ext = [(i, k) for i, k in zigzag(lip, float(c["min_swing"])) if not busy[i]]
    max_gap = round(float(c["max_half_period_s"]) * fps)
    out: list[Maneuver] = []
    run: list[int] = []

    def flush() -> None:
        if len(run) >= 2 * int(c["min_cycles"]):
            lo, hi = run[0], run[-1]
            speed = float(np.mean(along[lo : hi + 1]))
            if speed >= float(c["min_along_speed"]):
                amp = float(np.nanmax(lip[lo : hi + 1]) - np.nanmin(lip[lo : hi + 1]))
                m = Maneuver("bombeo", "span", int(sig.frames[lo]), int(sig.frames[(lo + hi) // 2]),
                             int(sig.frames[hi]),
                             {"t_start": float(sig.t[lo]), "t_end": float(sig.t[hi]),
                              "duration_s": (hi - lo + 1) / fps, "pumps": len(run) / 2,
                              "amplitude": amp, "along_speed": speed})  # fmt: skip
                m.reasons.append(
                    f"{len(run) // 2} small up/down swings (amplitude {_f(amp)} body heights, each "
                    f"under {c['max_half_period_s']} s) while travelling with the wave"
                )
                out.append(m)

    for i, _kind in ext:
        if run and (i - run[-1] > max_gap or busy[run[-1] : i].any()):
            flush()
            run = []
        run.append(i)
    flush()
    return out


def detect_fade(sig: RideSignals, start_frame: int | None, cfg: dict[str, Any]) -> Maneuver | None:
    """Fade: just after the take-off, travels towards the breaking part, then turns back."""
    c = cfg["fade"]
    fps = sig.fps if sig.fps > 0 else 1.0
    along, _up = wave_velocities(sig, cfg)
    i0 = 0 if start_frame is None else int(np.searchsorted(sig.frames, start_frame))
    i1 = min(len(along), i0 + round(float(c["window_s"]) * fps))
    rev = along <= -float(c["min_reverse_speed"])
    i = i0
    while i < i1 and not rev[i]:
        i += 1
    if i >= i1:
        return None
    j = i
    while j < len(rev) and rev[j]:
        j += 1
    dur = (j - i) / fps
    if dur < float(c["min_reverse_s"]):
        return None
    k_lim = min(len(along), j + round(float(c["max_turn_s"]) * fps))
    fwd = np.nonzero(along[j:k_lim] >= float(c["min_reverse_speed"]))[0]
    if fwd.size == 0:
        return None
    k = j + int(fwd[0])
    feats = {
        "t_start": float(sig.t[i]),
        "t_end": float(sig.t[k]),
        "duration_s": (k - i + 1) / fps,
        "reverse_s": dur,
    }
    m = Maneuver(
        "fade", "span", int(sig.frames[i]), int(sig.frames[j - 1]), int(sig.frames[k]), feats
    )
    m.reasons.append(
        f"at the start of the ride, travels towards the breaking part for {_f(dur)} s "
        f"(≥ {c['min_reverse_s']}) and then turns to ride with the wave"
    )
    return m


def detect_wipeout(sig: RideSignals, cfg: dict[str, Any]) -> Maneuver | None:
    """Caída: in the last frames the surfer is no longer standing (or not visible at all)."""
    if sig.torso is None:
        return None
    c = cfg["caida"]
    fps = sig.fps if sig.fps > 0 else 1.0
    n = len(sig.torso)
    w = min(n, max(2, round(float(c["window_s"]) * fps)))
    tor = sig.torso[n - w :]
    valid = sig.pose_valid[n - w :] if sig.pose_valid is not None else np.isfinite(tor)
    with np.errstate(invalid="ignore"):
        down = (~valid) | ~np.isfinite(tor) | (tor >= float(c["min_torso_deg"]))
    share = float(down.mean())
    if share < float(c["min_share"]):
        return None
    lo = n - w
    feats = {
        "t_start": float(sig.t[lo]),
        "t_end": float(sig.t[n - 1]),
        "duration_s": w / fps,
        "down_share": share,
    }
    last = int(sig.frames[n - 1])
    m = Maneuver("caida", "span", int(sig.frames[lo]), last, last, feats)
    m.reasons.append(
        f"ride ends with the surfer down or out of sight in {_f(100 * share, 0)}% of the last "
        f"{_f(w / fps)} s (≥ {_f(100 * float(c['min_share']), 0)}%)"
    )
    return m


def mark_closeout(turns: list[Maneuver], sig: RideSignals, cfg: dict[str, Any]) -> None:
    """The last top turn of the ride against a closing section becomes ``closeout_re_entry``."""
    c = cfg["closeout"]
    fps = sig.fps if sig.fps > 0 else 1.0
    tops = [m for m in turns if m.label in ("re_entry", "top_turn", "snap")]
    if not tops:
        return
    m = tops[-1]
    end_gap = (int(sig.frames[-1]) - m.end) / fps
    foam_end = m.features.get("foam_end", math.nan)
    if (
        end_gap <= float(c["end_window_s"])
        and np.isfinite(foam_end)
        and foam_end >= float(c["min_foam_end"])
    ):
        was = m.label
        m.label = "closeout_re_entry"
        m.reasons.append(
            f"{was.replace('_', ' ')} at the end of the ride ({_f(end_gap)} s before it ends) "
            f"against a closing section (foam {_f(foam_end)} ≥ {c['min_foam_end']})"
        )


def label_ride(sig: RideSignals, cfg: dict[str, Any], clip: bool = False) -> list[Maneuver]:
    """Full rule labelling of a ride (or of a short clip), sorted by start time."""
    turns = [label_turn(m, cfg) for m in segment_turns(sig, cfg, clip)]
    to = detect_takeoff(sig, cfg)
    if to is not None:
        turns = [m for m in turns if m.start > to.end]
    # A video that starts mid-ride (clip, or a ride filmed after the take-off): reverse
    # travel at its start is a cutback, not a fade. A fade needs the take-off on screen.
    fade = detect_fade(sig, to.end, cfg) if to is not None else None
    if fade is not None:
        # A "cutback" right at the start of the ride is the fade itself.
        turns = [m for m in turns if not (m.label == "cutback" and m.start <= fade.end)]
    mark_closeout(turns, sig, cfg)
    out = list(turns)
    # The fade still removes the false cutback above; it is reported only if asked for
    # (``fade.report``): the coach does not use it and it is not a scored manoeuvre.
    shown_fade = fade if bool(cfg["fade"].get("report", True)) else None
    out += [x for x in (to, shown_fade, detect_wipeout(sig, cfg)) if x is not None]
    if clip and to is None:  # after a take-off, reverse travel is the fade
        rv = detect_reversal(sig, turns, cfg)
        if rv is not None:
            # A sustained reversal is the cutback even where the lip zig-zag saw a turn
            # at the top (its own window is too short to see the reverse travel).
            over = set(cfg["clip"].get("reversal_overrides", []))
            out = [m for m in out if not (m.label in over and _overlaps(m, rv))]
            out.append(rv)
    out += detect_pumping(sig, turns, cfg)
    out += detect_tubes(sig, cfg)
    out.sort(key=lambda m: m.start)
    n_kf = max(1, int(cfg["key_frames"]["per_segment"]))
    for m in out:
        m.key_frames = key_frames(m.start, m.peak, m.end, n_kf)
    return out


def _overlaps(a: Maneuver, b: Maneuver) -> bool:
    return a.start <= b.end and a.end >= b.start


def detect_reversal(
    sig: RideSignals, turns: list[Maneuver], cfg: dict[str, Any]
) -> Maneuver | None:
    """Clip mode: a cutback seen only as a horizontal reversal.

    Short clips often lack a usable lip (close framing, no horizon), so the vertical
    zig-zag finds no turn. If the surfer first travels with the wave and then back
    against it for ``cutback.min_reverse_s`` (and no turn already covers it, except the
    ``clip.reversal_overrides`` turns at the top, which it replaces), that is a cutback."""
    c, cc = cfg["cutback"], cfg["clip"]
    fps = sig.fps if sig.fps > 0 else 1.0
    along, _up = wave_velocities(sig, cfg)
    rev = along <= -float(c["min_reverse_speed"])
    fwd = along >= float(c["min_reverse_speed"])
    need = max(1, round(float(c["min_reverse_s"]) * fps))
    before = max(1, round(float(cc["min_forward_before_s"]) * fps))
    k = 0
    while k < len(rev):
        if not rev[k]:
            k += 1
            continue
        j = k
        while j < len(rev) and rev[j]:
            j += 1
        if j - k >= need and int(fwd[:k].sum()) >= before:
            lo, hi = k, j - 1
            over = {"turn", *cfg["clip"].get("reversal_overrides", [])}
            if any(m.start <= sig.frames[hi] and m.end >= sig.frames[lo] and m.label not in over
                   for m in turns):  # fmt: skip
                return None
            dur = (hi - lo + 1) / fps
            feats = {"t_start": float(sig.t[lo]), "t_end": float(sig.t[hi]), "duration_s": dur,
                     "reverse_s": dur}  # fmt: skip
            mid = int(sig.frames[(lo + hi) // 2])
            m = Maneuver("cutback", "span", int(sig.frames[lo]), mid, int(sig.frames[hi]), feats)
            m.reasons.append(
                f"travels with the wave, then back against it for {_f(dur)} s "
                f"(≥ {c['min_reverse_s']}): horizontal reversal (no lip-based turn)"
            )
            return m
        k = j
    return None


def clip_maneuver(
    items: list[Maneuver], sig: RideSignals, cfg: dict[str, Any], forced: str | None = None
) -> Maneuver:
    """Clip mode (R1): the whole clip is ONE manoeuvre.

    The type is the forced label, or the highest-priority label found by
    :func:`label_ride` (``clip.priority`` in ``config/rules.yaml``). The segment spans
    the whole track; the peak is the chosen item's peak (else the middle frame).
    """
    first, last = int(sig.frames[0]), int(sig.frames[-1])
    found = [m.label for m in items]
    if forced is not None:
        if forced not in LABELS:
            raise ValueError(f"unknown manoeuvre {forced!r}; one of {sorted(LABELS)}")
        best = next((m for m in items if m.label == forced), None)
        label, why = forced, f"clip mode: type forced with --maneuver ({forced})"
    else:
        prio: list[str] = list(cfg["clip"]["priority"])
        rank = {lab: k for k, lab in enumerate(prio)}
        ranked = sorted(
            (m for m in items if m.label in rank),
            key=lambda m: (rank[m.label], -m.features.get("turn_angle_deg", 0.0)),
        )
        best = ranked[0] if ranked else None
        label = best.label if best is not None else str(cfg["clip"]["fallback"])
        why = (
            f"clip mode: {label} has the highest priority among [{', '.join(found)}]"
            if best is not None
            else f"clip mode: nothing recognised in the clip → {label}"
        )
    peak = best.peak if best is not None else int(sig.frames[len(sig.frames) // 2])
    m = Maneuver(label, best.kind if best is not None else "span", first, peak, last)
    if best is not None:
        m.features = dict(best.features)
        m.reasons = list(best.reasons)
        m.attrs = list(best.attrs)
        m.candidates = list(best.candidates) if forced is None else []
    m.features["clip_found"] = float(len(found))
    m.reasons.insert(0, why)
    n_kf = max(1, int(cfg["key_frames"]["per_segment"]))
    m.key_frames = key_frames(m.start, m.peak, m.end, n_kf)
    return m
