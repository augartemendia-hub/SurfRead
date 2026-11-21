"""Turning points of a ride: where the surfer stops going down and starts going up
(``bajo``), the other way round (``alto``), and where the horizontal direction flips
(``giro``, the board changing direction).

Coaches anchor a manoeuvre on these moments: a bottom turn is the lowest point and the
moment it heads back up; a cutback leaves the bottom (low), turns (direction change),
rebounds in the foam (high) and comes down again. Phases and clips are placed on them
(``surfread.phases``).

The vertical signal is the surfer's box centre (or feet) in box heights, read from the
image (``source: image``) or from the camera-compensated centre
(``source: stab``). On hand-held footage that follows the surfer the image signal held
up better: the camera estimate drifts. A turning point is confirmed once the signal
has moved back by ``min_swing`` box heights (hysteresis), so pumping wobbles do not
count. Thresholds live in ``config/coach.yaml`` (``turns``).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from surfread.track import MainTrack
from surfread.wave import WaveResult

FloatArray = npt.NDArray[np.float64]

BAJO = "bajo"
ALTO = "alto"
GIRO = "giro"


@dataclass(frozen=True)
class Turn:
    """One turning point (``frame`` is a video frame index)."""

    frame: int
    kind: str  # bajo | alto | giro
    swing: float  # box heights moved since the previous turning point of the same axis
    provisional: bool = False  # last extreme of the ride, not confirmed by a reversal


@dataclass
class TurnResult:
    """Turning points of the main track plus the signals they were read from."""

    start: int  # video frame of index 0
    height: FloatArray  # (N,) height in box heights, larger = higher
    across: FloatArray  # (N,) horizontal position in box heights
    turns: list[Turn] = field(default_factory=list)
    csv_path: Path | None = None

    def of(self, kind: str) -> list[int]:
        """Frames of every turning point of ``kind``."""
        return [t.frame for t in self.turns if t.kind == kind]


def _smooth(x: FloatArray, k: int) -> FloatArray:
    """Fill NaN by interpolation, then a centred moving average of ``k`` frames."""
    ok = np.isfinite(x)
    if not ok.any():
        return np.full(len(x), np.nan)
    y = np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])
    if k <= 1 or len(y) < 2:
        return y
    pad = np.pad(y, k // 2, mode="edge")
    out = np.convolve(pad, np.ones(k) / k, mode="valid")
    return np.asarray(out[: len(y)], dtype=np.float64)


def extremes(y: FloatArray, swing: float) -> list[tuple[int, str, float, bool]]:
    """Alternating extremes of ``y`` (larger = higher) with hysteresis ``swing``.

    Returns ``(index, "alto"|"bajo", swing_from_previous, provisional)``. An extreme is
    confirmed when ``y`` moves back by at least ``swing``; the last running extreme is
    added as provisional when it is already ``swing`` away from the previous one. The
    ride's first and last frames are never extremes (the track starts or ends there).
    """
    n = len(y)
    out: list[tuple[int, str, float, bool]] = []
    if n < 3 or not np.isfinite(y).all():
        return out
    ext, d = 0, 0  # d = +1 rising (looking for a high), -1 falling (looking for a low)
    last_val = float(y[0])
    for i in range(1, n):
        if d == 0:
            if y[i] - y[ext] >= swing:
                d = 1
                ext = i
            elif y[ext] - y[i] >= swing:
                d = -1
                ext = i
            continue
        if d == 1:
            if y[i] > y[ext]:
                ext = i
            elif y[ext] - y[i] >= swing:
                out.append((ext, ALTO, abs(float(y[ext]) - last_val), False))
                last_val, d, ext = float(y[ext]), -1, i
        else:
            if y[i] < y[ext]:
                ext = i
            elif y[i] - y[ext] >= swing:
                out.append((ext, BAJO, abs(float(y[ext]) - last_val), False))
                last_val, d, ext = float(y[ext]), 1, i
    if d != 0 and 0 < ext < n - 1 and abs(float(y[ext]) - last_val) >= swing:
        out.append((ext, ALTO if d == 1 else BAJO, abs(float(y[ext]) - last_val), True))
    return [e for e in out if 0 < e[0] < n - 1]


def turn_signals(
    main: MainTrack, wave: WaveResult | None, cfg: dict[str, Any], fps: float
) -> tuple[FloatArray, FloatArray]:
    """Height (box centre or feet) and horizontal position of the ride, in box heights."""
    tc = cfg["turns"]
    h = float(np.nanmedian(main.size[:, 1])) if len(main.size) else 1.0
    h = h if np.isfinite(h) and h > 0 else 1.0
    if tc["source"] == "stab" and wave is not None and np.isfinite(wave.stab_center).any():
        cx, cy = wave.stab_center[:, 0], wave.stab_center[:, 1]
    else:
        cx, cy = main.center[:, 0], main.center[:, 1]
    y = cy + main.size[:, 1] / 2 if tc["point"] == "feet" else cy
    k = max(1, round(float(tc["smooth_s"]) * fps))
    return _smooth(-y / h, k), _smooth(cx / h, k)


def find_turns(
    main: MainTrack, wave: WaveResult | None, cfg: dict[str, Any], fps: float
) -> TurnResult:
    """Vertical turning points and horizontal direction changes of the main track."""
    tc = cfg["turns"]
    height, across = turn_signals(main, wave, cfg, fps)
    turns = [
        Turn(main.start + i, kind, round(sw, 3), prov)
        for i, kind, sw, prov in extremes(height, float(tc["min_swing"]))
    ]
    turns += [
        Turn(main.start + i, GIRO, round(sw, 3), prov)
        for i, _k, sw, prov in extremes(across, float(tc["min_reversal"]))
    ]
    turns.sort(key=lambda t: (t.frame, t.kind))
    return TurnResult(main.start, height, across, turns)


def write_turns(res: TurnResult, path: Path, fps: float) -> Path:
    """``turns.csv``: frame, time, kind, swing, provisional."""
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "tipo", "recorrido", "provisional"])
        for t in res.turns:
            w.writerow([t.frame, f"{t.frame / fps:.3f}", t.kind, t.swing, int(t.provisional)])
    res.csv_path = path
    return path


def run_turns(
    main: MainTrack, wave: WaveResult | None, cfg: dict[str, Any], fps: float, out_dir: Path
) -> TurnResult:
    """Find the turning points and write ``turns.csv``."""
    res = find_turns(main, wave, cfg, fps)
    write_turns(res, out_dir / "turns.csv", fps)
    return res
