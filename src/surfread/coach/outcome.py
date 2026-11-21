"""R6: how each coach manoeuvre ends (completed / fall / not visible) and its power signals.

**Outcome**, judged on the frames right after the sequence (``post_s``), or its last
``post_s`` when the ride ends with it:

- *caída*: the standing pose ends (no pose, or torso beyond ``fall_torso_deg``) in at
  least ``fall_share`` of the window; or the board (R2) separates from the feet by more
  than ``max_board_gap`` leg lengths in at least ``gap_share`` of the frames where both
  are seen; or the track ends inside the window in foam (``foam_end``) without the
  surfer standing again;
- *completada*: standing (torso within ``standing_deg``) in at least ``stand_share`` of
  the window with a valid pose, and the board under the feet when it is seen;
- *no_se_ve*: neither (too few frames, spray, out of frame).

**Power** (per frame, used by the ``potencia`` trait group): body speed (camera-
compensated surfer centre, in box heights per second) and water around the board
(R2 foam contact; without the board, the M3 foam share around the surfer).

Thresholds in ``config/coach.yaml`` (``outcome``). Nothing here reaches the user as a
number: the coach says "maniobra completada" / "caída en la recepción".
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from surfread.board import BoardResult
from surfread.phases import PhaseResult, Sequence
from surfread.pose import KP, PoseResult
from surfread.track import MainTrack
from surfread.wave import WaveResult

FloatArray = npt.NDArray[np.float64]

COMPLETADA, CAIDA, NO_SE_VE = "completada", "caida", "no_se_ve"


@dataclass(frozen=True)
class Outcome:
    """How one sequence ends."""

    resultado: str  # completada | caida | no_se_ve
    fase: str  # phase where it ends (the last phase of the sequence)
    motivo: str = ""  # internal reason (never shown as is)
    medidas: dict[str, float] = field(default_factory=dict)


def board_gap(board: BoardResult | None, pose: PoseResult) -> FloatArray:
    """Distance from the feet (ankle midpoint) to the nearest point of the board axis
    segment, in leg lengths (hip → feet); NaN where either is unknown."""
    n = len(pose.frames)
    if board is None:
        return np.full(n, np.nan)
    k = pose.keypoints
    feet = (k[:, KP["l_ankle"]] + k[:, KP["r_ankle"]]) / 2
    leg = np.linalg.norm(feet - k[:, KP["hip"]], axis=1)
    a, b = board.ends[:, 0], board.ends[:, 1]
    ab = b - a
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.clip(np.sum((feet - a) * ab, axis=1) / np.sum(ab * ab, axis=1), 0.0, 1.0)
        near = a + t[:, None] * ab
        gap = np.linalg.norm(feet - near, axis=1) / leg
    return np.asarray(np.where(board.ok & (leg > 0), gap, np.nan), dtype=np.float64)


def judge_outcome(
    seq: Sequence,
    pose: PoseResult | None,
    main: MainTrack,
    wave: WaveResult | None,
    board: BoardResult | None,
    fps: float,
    cfg: dict[str, Any],
) -> Outcome:
    """Completed, fall or not visible, from the frames right after ``seq``."""
    c = cfg["outcome"]
    fase = seq.phases[-1].nombre if seq.phases else ""
    if pose is None:
        return Outcome(NO_SE_VE, fase, "sin pose")
    n = len(pose.frames)
    w = max(2, round(float(c["post_s"]) * fps))
    end = seq.end - main.start
    lo, hi = end + 1, min(n, end + 1 + w)
    at_end = hi - lo < int(c["min_frames"])
    if at_end:  # the ride ends with this manoeuvre: judge its last frames
        lo, hi = max(0, end + 1 - w), min(n, end + 1)
    sl = slice(lo, hi)
    torso = np.abs(pose.signals["torso_angle"][sl])
    valid = pose.valid[sl] & np.isfinite(torso)
    with np.errstate(invalid="ignore"):
        down = ~valid | (torso >= float(c["fall_torso_deg"]))
        standing = valid & (torso <= float(c["standing_deg"]))
    m = {"de_pie": round(float(standing.mean()), 2), "abajo": round(float(down.mean()), 2)}
    gap = board_gap(board, pose)[sl]
    seen = np.isfinite(gap)
    if seen.sum() >= int(c["min_frames"]):
        sep = float((gap[seen] > float(c["max_board_gap"])).mean())
        m["tabla_separada"] = round(sep, 2)
        if sep >= float(c["gap_share"]):
            return Outcome(CAIDA, fase, "la tabla se separa de los pies", m)
    track_end = at_end or hi >= n
    foam = wave.foam_near[sl] if wave is not None else np.full(hi - lo, np.nan)
    foam_end = float(np.nanmean(foam)) if np.isfinite(foam).any() else 0.0
    m["espuma"] = round(foam_end, 2)
    if float(down.mean()) >= float(c["fall_share"]) and not at_end:
        return Outcome(CAIDA, fase, "deja de estar de pie", m)
    if at_end:
        # The ride ends with this manoeuvre: a fall is the standing pose ending abruptly in
        # the very last frames (not standing most of them, and the last one down or gone).
        k = max(int(c["min_frames"]), round(float(c["end_s"]) * fps))
        last = slice(max(lo, hi - k), hi)
        t_last = torso[last.start - lo :]
        v_last = valid[last.start - lo :]
        with np.errstate(invalid="ignore"):
            off = ~v_last | (t_last > float(c["standing_deg"]))
            gone = (not v_last[-1]) or bool(t_last[-1] >= float(c["fall_torso_deg"]))
        m["final_no_de_pie"] = round(float(off.mean()), 2)
        if float(off.mean()) >= float(c["fall_share"]) and gone:
            return Outcome(CAIDA, fase, "termina cayendo al final del vídeo", m)
    if track_end and hi - lo < w and foam_end >= float(c["foam_end"]) and not standing[-1:].all():
        return Outcome(CAIDA, fase, "desaparece en la espuma", m)
    if valid.sum() >= int(c["min_frames"]) and float(standing.mean()) >= float(c["stand_share"]):
        return Outcome(COMPLETADA, fase, "de pie y con la tabla bajo los pies", m)
    return Outcome(NO_SE_VE, fase, "no se ve bien el final", m)


def outcomes(
    phases: PhaseResult,
    pose: PoseResult | None,
    main: MainTrack,
    wave: WaveResult | None,
    board: BoardResult | None,
    fps: float,
    cfg: dict[str, Any],
) -> dict[int, Outcome]:
    """Outcome of every sequence, by sequence index."""
    return {s.index: judge_outcome(s, pose, main, wave, board, fps, cfg) for s in phases.sequences}


def write_outcomes(path: Path, res: dict[int, Outcome]) -> Path:
    """``outcome.json`` (internal): per sequence the outcome, its reason and measures."""
    data = {str(k): asdict(v) for k, v in sorted(res.items())}
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def power_signals(
    main: MainTrack,
    wave: WaveResult | None,
    board_sig: dict[str, FloatArray] | None,
    fps: float,
) -> dict[str, FloatArray]:
    """Per ride frame: ``velocidad`` (box heights/s, camera-compensated) and ``agua``
    (foam around the board, else around the surfer)."""
    n = len(main.frames)
    if wave is None:
        return {"velocidad": np.full(n, np.nan), "agua": np.full(n, np.nan)}
    h = np.maximum(main.size[:, 1], 1.0)
    st = wave.stab_center
    vel = np.full(n, np.nan)
    if n > 2:
        d = np.gradient(st, axis=0) * fps
        vel = np.linalg.norm(d, axis=1) / h
    agua = board_sig["espuma"] if board_sig is not None else wave.foam_near
    if board_sig is not None:
        agua = np.where(np.isfinite(agua), agua, np.nan)
    return {"velocidad": np.asarray(vel, np.float64), "agua": np.asarray(agua, np.float64)}
