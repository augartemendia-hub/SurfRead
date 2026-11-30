"""Sensitivity to resolution and frame rate on own rides.

    uv run python eval/resolucion.py [--jobs 2]          # prepare, run and score
    uv run python eval/resolucion.py --solo-medir        # score existing runs only

Six own high-resolution rides (51 coach manoeuvres) are re-encoded with OpenCV into variants:
``orig`` (as filmed), ``720p`` and ``480p`` (short side, same frame rate) and ``fps_mitad``
(every other frame, original resolution). The full pipeline (``surfread analyze``) runs on
each (videos in ``data/resolucion/``, runs in ``out/resolucion/``, both git-ignored) and is
scored against the ``orig`` run and the coach:

- surfer found: share of the video's frames where the main track is detected;
- wave: median |difference| of the crest and base heights at the surfer (``lip_dist``,
  ``base_y`` normalised by the frame height) against ``orig`` at the same time;
- manoeuvres: temporal-detection F1 at tIoU 0.3 against the coach (``deteccion_temporal.py``);
- run time per second of video.

No API calls (``--vlm off``).
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deteccion_temporal import load_annotation, match, rule_segments
from evaluar_modelos import ride_signals_from_dir

from surfread.config import load_config

CLIPS = {
    "MAH00023": "MAH00023.MP4",
    "1EE4AAA4-D182-42B0-85A5-B37B915E8187_1080": "1EE4AAA4-D182-42B0-85A5-B37B915E8187_1080.mp4",
    "MAH00012": "MAH00012.MP4",
    "MAH00004": "MAH00004.MP4",
    "MAH00010": "MAH00010.MP4",
    "4152E5C2-ED44-407B-A35A-0A91F132DB51_1080": "4152E5C2-ED44-407B-A35A-0A91F132DB51_1080.mp4",
}
VARIANTS = ("orig", "720p", "480p", "fps_mitad")
SRC, VID, OUT = Path("data/propios"), Path("data/resolucion"), Path("out/resolucion")


def make_variant(src: Path, dst: Path, variant: str) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(src))
    fps, w, h = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4))
    step, scale = 1, 1.0
    if variant in ("720p", "480p"):
        scale = int(variant[:-1]) / min(w, h)
    elif variant == "fps_mitad":
        step = 2
    size = (round(w * scale / 2) * 2, round(h * scale / 2) * 2)
    wr = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"avc1"), fps / step, size)
    k = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if k % step == 0:
            wr.write(f if scale == 1.0 else cv2.resize(f, size, interpolation=cv2.INTER_AREA))
        k += 1
    wr.release()
    cap.release()


def run(variant: str, clip: str) -> float:
    out = OUT / variant / clip
    t_file = out / "tiempo_s.txt"
    if (out / "index.html").exists() and t_file.exists():
        return float(t_file.read_text())
    video = VID / variant / f"{clip}.mp4"
    t0 = time.time()
    with (OUT / variant / f"{clip}.log").open("w") as log:
        cmd = ["uv", "run", "surfread", "analyze", str(video), "--out", str(out), "--vlm", "off"]
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
    dt = time.time() - t0
    out.mkdir(parents=True, exist_ok=True)
    t_file.write_text(f"{dt:.1f}")
    return dt


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def wave_at(run_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(time_s, crest height, base height) at the surfer, as fractions of the frame height."""
    w = rows(run_dir / "wave.csv")
    cap = cv2.VideoCapture(str(VID / run_dir.parent.name / f"{run_dir.name}.mp4"))
    h = cap.get(4) or 1.0
    cap.release()

    def col(k: str) -> np.ndarray:
        return np.array([float(r[k]) if r.get(k) not in (None, "", "nan") else np.nan for r in w])

    return col("time_s"), col("lip_y") / h, col("base_y") / h


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--solo-medir", action="store_true")
    args = ap.parse_args(argv)
    if not args.solo_medir:
        for v in VARIANTS:
            for clip, f in CLIPS.items():
                make_variant(SRC / f, VID / v / f"{clip}.mp4", v)
        (OUT / "orig").mkdir(parents=True, exist_ok=True)
        for v in VARIANTS:
            (OUT / v).mkdir(parents=True, exist_ok=True)
        jobs = [(v, c) for v in VARIANTS for c in CLIPS]
        with ThreadPoolExecutor(args.jobs) as ex:
            for (v, c), dt in zip(jobs, ex.map(lambda j: run(*j), jobs), strict=True):
                print(f"{v:9s} {c[:12]:12s} {dt:6.0f} s", flush=True)

    ann = load_annotation(Path("data/labels/anotacion_propios_Axier.csv"))
    cfg = load_config("rules")
    dur = {}
    for c, f in CLIPS.items():
        cap = cv2.VideoCapture(str(SRC / f))
        dur[c] = cap.get(7) / (cap.get(5) or 1.0)
        cap.release()
    print("| variant | surfer found | crest diff | base diff | F1 any / family / exact | s per s |")
    print("|---|---|---|---|---|---|")
    for v in VARIANTS:
        found, dl, db, tt = [], [], [], []
        tot = {lv: np.zeros(3) for lv in ("segment", "family", "exact")}
        for c in CLIPS:
            d = OUT / v / c
            if not (d / "track.csv").exists():
                continue
            tr = rows(d / "track.csv")
            cap = cv2.VideoCapture(str(VID / v / f"{c}.mp4"))
            n_frames = cap.get(7) or 1.0
            cap.release()
            found.append(min(1.0, sum(r["detected"] == "1" for r in tr) / n_frames))
            t, lip, base = wave_at(d)
            t0, lip0, base0 = wave_at(OUT / "orig" / c)
            ok = np.isfinite(lip0)
            if ok.sum() > 1:
                dl.append(np.nanmedian(np.abs(lip - np.interp(t, t0[ok], lip0[ok]))))
                okb = np.isfinite(base0)
                db.append(np.nanmedian(np.abs(base - np.interp(t, t0[okb], base0[okb]))))
            sig = ride_signals_from_dir(d)
            if sig is not None:
                segs = rule_segments(sig, cfg)
                for lv in tot:
                    tot[lv] += np.array(match(ann[c], segs, 0.3, lv))
            tf = d / "tiempo_s.txt"
            if tf.exists():
                tt.append(float(tf.read_text()) / dur[c])

        def f1(x: np.ndarray) -> float:
            return 100 * 2 * x[0] / max(2 * x[0] + x[1] + x[2], 1)

        print(f"| {v} | {100 * np.mean(found):.0f} % | {np.mean(dl):.3f} | {np.mean(db):.3f} | "
              f"{f1(tot['segment']):.0f} / {f1(tot['family']):.0f} / {f1(tot['exact']):.0f} | "
              f"{np.mean(tt):.1f} |")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
