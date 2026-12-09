# ruff: noqa: E501  (report lines)
"""What does the wave give the final rules? (reviewers, round 3: "19 % -> 61 %" mixes the wave
with rule development).

    uv run python eval/ablacion_ola_reglas.py

The final rules (``config/rules.yaml``, frozen tag) are run unchanged on three waves:

- ``SurfRead``: the final wave (public test: ``out/eval_hf_ola6``; own rides: ``out/propios``);
- ``colour``: the first, colour-only wave of the pipeline, still cached for the public test
  (``out/eval_hf``: crest from colour, no base, so the rules fall back to body heights below
  the crest);
- ``trajectory only``: no wave at all; within +-2 s, the highest and lowest points of the
  surfer's camera-compensated path stand in for crest and base (the rules then read "high" and
  "low" on the surfer's own path);
- ``fixed band``: the fixed band at the surfer of Table 3 (crest ``franja.up`` = 1 body height
  above the feet, base ``franja.down`` = 1 below): the surfer is always mid-face, i.e. the rules
  get no position on the wave. Built from the SurfRead cache by overriding the crest distance and
  the face height; everything else (track, pose, foam, camera motion) is unchanged.

Public test: broad accuracy and balanced accuracy of the four classes (as Table 4), with the
majority baseline. Own rides: temporal detection F1 at tIoU 0.3 against the first coach (as
Table 11). No API calls.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deteccion_temporal import f1, load_annotation, match, rule_segments
from evaluar_modelos import ride_signals_from_dir

from surfread.config import load_config
from surfread.eval_hf import NO_TRACK, is_correct, load_eval_config
from surfread.maneuvers.rules import RideSignals, clip_maneuver, label_ride

CACHES = {"SurfRead": Path("out/eval_hf_ola6/clips"), "colour": Path("out/eval_hf/clips")}


TRAJ_WINDOW_S = 2.0  # half-window of the trajectory-only "crest" and "base"


def trajectory(sig: RideSignals, d: Path) -> RideSignals:
    """No wave at all: the surfer's own camera-compensated height stands in for it. Within
    +-TRAJ_WINDOW_S, the highest point reached is the "crest" and the lowest the "base"."""
    import csv

    w = {int(r["frame"]): r for r in csv.DictReader((d / "wave.csv").open(encoding="utf-8"))}
    y = np.array([float(w[int(f)]["stab_y"] or "nan") for f in sig.frames]) / max(sig.box_h, 1.0)
    half = max(1, round(TRAJ_WINDOW_S * sig.fps))
    top, bot = np.full_like(y, np.nan), np.full_like(y, np.nan)
    for i in range(len(y)):
        seg = y[max(0, i - half) : i + half + 1]
        if np.isfinite(seg).any():
            top[i], bot[i] = np.nanmin(seg), np.nanmax(seg)
    return dataclasses.replace(sig, lip=y - top, face_h=np.maximum(bot - top, 0.5))


def band(sig: RideSignals, d: Path | None = None) -> RideSignals:
    cam = load_config("wavecam")["franja"]
    one = np.ones_like(sig.lip, dtype=float)
    return dataclasses.replace(sig, lip=one * float(cam["up"]),
                               face_h=one * float(cam["up"] + cam["down"]))  # fmt: skip


def public(rules: dict, cfg: dict) -> None:
    print("## Public test (211 clips), final rules: broad accuracy / balanced accuracy")
    for name, cache, fn in (("SurfRead wave", CACHES["SurfRead"], None),
                            ("colour wave", CACHES["colour"], None),
                            ("fixed band (no position)", CACHES["SurfRead"], band),
                            ("trajectory only (no wave)", CACHES["SurfRead"], trajectory)):  # fmt: skip
        hit, cls = [], []
        for d in sorted(cache.glob("test__*")):
            res = json.loads((d / "result.json").read_text(encoding="utf-8"))
            clase = res["clase"]
            sig = ride_signals_from_dir(d)
            if res["pred"] == NO_TRACK or sig is None:
                pred = res["pred"]
            else:
                sig = fn(sig, d) if fn else sig
                pred = clip_maneuver(label_ride(sig, rules, clip=True), sig, rules).label
            hit.append(is_correct(clase, pred, cfg))
            cls.append(clase)
        h, c = np.array(hit), np.array(cls)
        bal = np.mean([h[c == k].mean() for k in np.unique(c)])
        print(f"  {name:26s} {100 * h.mean():.0f} % / {100 * bal:.0f} %  (n={len(h)})")
    c = np.array(cls)
    maj = max(np.unique(c), key=lambda k: (c == k).sum())
    print(f"  majority ({maj}): {100 * (c == maj).mean():.0f} %")


def own(rules: dict) -> None:
    print(
        "## Own rides (21 videos), final rules: F1 at tIoU 0.3 against the first coach (any / class / exact)"
    )
    ann = load_annotation(Path("data/labels/anotacion_propios_Axier.csv"))
    clips = sorted(ann)
    for name, fn in (("SurfRead wave", None), ("fixed band (no position)", band),
                     ("trajectory only (no wave)", trajectory)):  # fmt: skip
        cells = []
        for lv in ("segment", "family", "exact"):
            tot = np.zeros(3)
            for k in clips:
                sig = ride_signals_from_dir(Path("out/propios") / k)
                d = Path("out/propios") / k
                pred = rule_segments(fn(sig, d) if fn else sig, rules) if sig is not None else []
                tot += np.array(match(ann[k], pred, 0.3, lv))
            cells.append(f"{100 * f1(tot)[2]:.0f}")
        print(f"  {name:26s} {' / '.join(cells)} %")


def main() -> int:
    rules = load_config("rules")
    public(rules, load_eval_config())
    own(rules)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
