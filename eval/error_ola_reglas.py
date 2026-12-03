# ruff: noqa: E501  (report lines)
"""How wrong is the estimated wave where the rules read it? (reviewers: oracle wave vs. estimated)

    uv run python eval/error_ola_reglas.py

On the 107 own frames with hand-drawn wave polygons (``anotaciones/anotacion_ola_propios_Axier.json``,
copied to ``data/labels/`` or read from ``anotaciones/``), compare the surfer's height on the face
that the rules use, p = (feet - crest) / (base - crest), computed with the pipeline's crest and base
(``out/propios/<ride>/wave.csv``: ``lip_y``, ``base_y``) and with the annotated ones (top and bottom
of the annotated face + foam in the surfer's column). Feet = bottom of the tracker box
(``track.csv``). Reports the error in p and in body heights, and how often the zone the rules use
(top: p <= 0.3, bottom: p >= 0.4, in between) is the same with both waves. Frames where the coach
marked "no se ve", without a tracked surfer or without annotated wave in the surfer's column are
skipped. A full oracle test (rules on a hand-annotated wave over whole rides) needs every frame
annotated; this measures the wave error at 5 frames per ride. No API calls.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import cv2
import numpy as np

ANN = Path("anotaciones/anotacion_ola_propios_Axier.json")
SET = Path("eval/conjunto_propios.json")
TOP, LOW = 0.3, 0.4  # config/rules.yaml: top turn p <= 0.3, bottom turn p >= 0.4


def zone(p: float) -> str:
    return "top" if p <= TOP else "low" if p >= LOW else "mid"


def read_rows(path: Path) -> dict[int, dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        return {int(r["frame"]): r for r in csv.DictReader(fh)}


def main() -> int:
    ann = json.loads(ANN.read_text(encoding="utf-8"))["anotaciones"]
    rides = {
        c["id"]: Path(c["video"]).stem for c in json.loads(SET.read_text(encoding="utf-8"))["clips"]
    }
    rows, skipped = [], 0
    for a in ann:
        ride = rides.get(a["clip"])
        d = Path("out/propios") / str(ride)
        if a.get("no_se_ve") or ride is None or not (d / "wave.csv").exists():
            skipped += 1
            continue
        wave, track = read_rows(d / "wave.csv"), read_rows(d / "track.csv")
        f = int(a["frame"])
        t = track.get(f)
        w = wave.get(f)
        if t is None or w is None or t["detected"] != "1" or not w["lip_y"] or not w["base_y"]:
            skipped += 1
            continue
        x1, y1, x2, y2 = (float(t[k]) for k in ("x1", "y1", "x2", "y2"))
        polys = [
            np.array(p["puntos"], np.int32)
            for p in a["poligonos"]
            if p["clase"] in ("cara", "espuma")
        ]
        if not polys:
            skipped += 1
            continue
        hmax = int(max(p[:, 1].max() for p in polys) + 2)
        wmax = int(max(max(p[:, 0].max() for p in polys), x2) + 2)
        mask = np.zeros((hmax, wmax), np.uint8)
        cv2.fillPoly(mask, polys, 1)
        cols = mask[:, int(max(x1, 0)) : int(x2) + 1].any(axis=1)
        ys = np.nonzero(cols)[0]
        if len(ys) == 0:
            skipped += 1
            continue
        crest_t, base_t = float(ys.min()), float(ys.max())
        crest_e, base_e = float(w["lip_y"]), float(w["base_y"])
        if base_t - crest_t < 1 or base_e - crest_e < 1:
            skipped += 1
            continue
        body = y2 - y1
        pt = (y2 - crest_t) / (base_t - crest_t)
        pe = (y2 - crest_e) / (base_e - crest_e)
        rows.append({"ride": ride, "video": re.sub(r"_[ab]$", "", str(ride)), "p_true": pt, "p_est": pe,
                     "crest_err_body": (crest_e - crest_t) / body, "base_err_body": (base_e - base_t) / body})  # fmt: skip
    dp = np.array([r["p_est"] - r["p_true"] for r in rows])
    ce = np.array([r["crest_err_body"] for r in rows])
    be = np.array([r["base_err_body"] for r in rows])
    same = np.array([zone(r["p_est"]) == zone(r["p_true"]) for r in rows])
    opp = np.array([{zone(r["p_est"]), zone(r["p_true"])} == {"top", "low"} for r in rows])
    vids = sorted({r["video"] for r in rows})
    rng = np.random.default_rng(0)
    by = {v: [i for i, r in enumerate(rows) if r["video"] == v] for v in vids}
    bs = [same[[i for v in rng.choice(vids, len(vids)) for i in by[v]]].mean() for _ in range(4000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"{len(rows)} frames used ({skipped} skipped), {len(vids)} videos")
    print(
        f"p error (est - annotated): median {np.median(dp):+.2f}, median |error| {np.median(np.abs(dp)):.2f}, |error| > 0.2 in {100 * np.mean(np.abs(dp) > 0.2):.0f} %"
    )
    print(
        f"crest error: median |.| {np.median(np.abs(ce)):.2f} body heights; base error: median |.| {np.median(np.abs(be)):.2f} body heights"
    )
    print(
        f"same rule zone (top / between / low): {100 * same.mean():.0f} % [{100 * lo:.0f}-{100 * hi:.0f}, video bootstrap]; opposite zones (top vs low): {100 * opp.mean():.0f} %"
    )
    zt = [zone(r["p_true"]) for r in rows]
    for z in ("top", "mid", "low"):
        sel = [i for i, v in enumerate(zt) if v == z]
        if sel:
            print(
                f"  annotated {z:3s}: n={len(sel):3d}, estimated in the same zone {100 * same[sel].mean():.0f} %"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
