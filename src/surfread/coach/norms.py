"""R1: build ``config/norms.yaml`` from reference waves (own or consented footage only).

For every analysed wave (an ``out/<wave>/`` folder with ``phases.json`` and ``signals.csv``)
the lowest hip height (hips above ankles, torso lengths) is measured around the keyframe
of each phase that the norm covers. Per manoeuvre and phase, ``bueno`` / ``malo`` are
percentiles of those values (``norms.build`` in ``config/coach.yaml``).
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _pose_hip(out_dir: Path) -> dict[int, float]:
    """frame → hip_height for frames with a valid pose."""
    with (out_dir / "signals.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out: dict[int, float] = {}
    for r in rows:
        if r.get("valid") in ("1", "True", "true") and r.get("hip_height"):
            out[int(r["frame"])] = float(r["hip_height"])
    return out


def collect(
    out_dirs: list[Path], phases: list[str], window_frames: int
) -> dict[tuple[str, str], list[float]]:
    """(manoeuvre, phase) → lowest hip height around the phase keyframe, one per wave."""
    values: dict[tuple[str, str], list[float]] = {}
    for d in out_dirs:
        hip = _pose_hip(d)
        data = json.loads((d / "phases.json").read_text(encoding="utf-8"))
        for s in data["sequences"]:
            for p in s["phases"]:
                if p["nombre"] not in phases:
                    continue
                k = int(p["keyframe"])
                lo, hi = (
                    max(int(p["start_frame"]), k - window_frames),
                    min(int(p["end_frame"]), k + window_frames),
                )
                vals = [hip[f] for f in range(lo, hi + 1) if f in hip]
                if vals:
                    values.setdefault((s["maniobra"], p["nombre"]), []).append(min(vals))
    return values


def build(values: dict[tuple[str, str], list[float]], cfg: dict[str, Any]) -> dict[str, Any]:
    """``norms.yaml`` content: per manoeuvre and phase (and ``comun`` per phase)."""
    b = cfg["norms"]["build"]
    min_n, p_good, p_bad = int(b["min_waves"]), float(b["good_pct"]), float(b["bad_pct"])

    def entry(v: list[float]) -> dict[str, float] | None:
        if len(v) < min_n:
            return None
        good, bad = float(np.percentile(v, p_good)), float(np.percentile(v, p_bad))
        if not (math.isfinite(good) and math.isfinite(bad)) or bad <= good:
            return None
        return {"bueno": round(good, 2), "malo": round(bad, 2), "n": len(v)}

    out: dict[str, Any] = {
        "version": 1,
        "fuente": "olas de referencia",
        "comun": {},
        "maniobras": {},
    }
    by_phase: dict[str, list[float]] = {}
    for (man, ph), v in sorted(values.items()):
        by_phase.setdefault(ph, []).extend(v)
        e = entry(v)
        if e is not None:
            out["maniobras"].setdefault(man, {})[ph] = {"cadera_min": e}
    for ph, v in sorted(by_phase.items()):
        e = entry(v)
        if e is not None:
            out["comun"][ph] = {"cadera_min": e}
    return out
