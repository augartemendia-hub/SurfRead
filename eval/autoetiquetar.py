"""Pseudo-labels for a learned wave segmenter: the current method on unannotated clips.

    uv run python eval/autoetiquetar.py [--split train] [--por-categoria 100] \\
        [--fotogramas 4] [--out data/autoetiquetas]

For up to ``--por-categoria`` clips of each manoeuvre folder of the open dataset split
(``data/external/hf_surf_maneuvers/data-split/<split>``; train only by default, so the
evaluation clips in test / val stay unseen), the surfer is tracked and the wave detected
with ``eval/evaluar.metodo_lineas`` (stage 5). ``--fotogramas`` frames per clip are saved
at work size with their masks (0 resto, 1 cara, 2 espuma) and a confidence record:

- ``surfista``: the surfer was detected in that frame;
- ``acuerdo``: row-band IoU between the wave rows and the band CLIPSeg calls "a wave"
  (two independent cues; only computed here, never used to make the label);
- ``clipseg``: the wave itself came from CLIPSeg (colour cues failed).

Outputs go to ``data/`` (git-ignored; third-party footage, internal use only). No API
calls.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path("data/external/hf_surf_maneuvers/data-split")


def _evaluar() -> Any:
    spec = importlib.util.spec_from_file_location("evaluar", Path(__file__).with_name("evaluar.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def band_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    """IoU of two row intervals."""
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="train")
    ap.add_argument("--por-categoria", type=int, default=100)
    ap.add_argument("--fotogramas", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("data/autoetiquetas"))
    args = ap.parse_args()

    from surfread.config import load_config
    from surfread.track import make_backend, run_tracking
    from surfread.video import probe
    from surfread.waveclip import ClipSegWave, rows_of
    from surfread.wavelines import prob_band

    ev = _evaluar()
    tcfg = load_config("tracking")
    tcfg["debug"] = {**tcfg["debug"], "overlay_video": False, "n_frames": 0}
    backend = make_backend(tcfg)
    cam = load_config("wavecam")
    clip_model = ClipSegWave(cam)
    (args.out / "img").mkdir(parents=True, exist_ok=True)
    (args.out / "mask").mkdir(parents=True, exist_ok=True)
    index_path = args.out / "indice.jsonl"
    done = set()
    if index_path.exists():
        done = {json.loads(line)["clip"] for line in index_path.open(encoding="utf-8")}
    rng = np.random.default_rng(0)
    videos: list[Path] = []
    for cat in sorted(p for p in (ROOT / args.split).iterdir() if p.is_dir()):
        vids = sorted(cat.glob("*.mp4"))
        pick = rng.choice(len(vids), min(args.por_categoria, len(vids)), replace=False)
        videos += [vids[i] for i in sorted(pick)]
    with index_path.open("a", encoding="utf-8") as index:
        for n, video in enumerate(videos):
            cid = f"{args.split}_{video.parent.name}_{video.stem}".replace(" ", "_")
            if cid in done:
                continue
            info = probe(video)
            tdir = Path("out/autoetiquetas/tracks") / cid
            res = run_tracking(info, tdir, tcfg, backend)
            track = ev.load_track(tdir / "track.csv") if res.main is not None else {}
            cap = cv2.VideoCapture(str(video))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            want = {
                round(x) for x in np.linspace(0.1 * (total - 1), 0.9 * (total - 1), args.fotogramas)
            }
            ctx: dict[str, Any] = {"fps": cap.get(cv2.CAP_PROP_FPS) or 25.0, "track": track,
                                   "video": str(video), "cam": cam}  # fmt: skip
            k = 0
            while True:
                ok, raw = cap.read()
                if not ok:
                    break
                frame = np.asarray(raw, np.uint8)
                ctx["k"] = k
                cara, espuma = ev.metodo_lineas(frame, ctx)
                if k in want:
                    small, _s = ev._work(frame, 360)
                    h, w = small.shape[:2]
                    lab = np.zeros((h, w), np.uint8)
                    down = (w, h)
                    lab[
                        cv2.resize(cara.astype(np.uint8), down, interpolation=cv2.INTER_NEAREST) > 0
                    ] = 1
                    lab[
                        cv2.resize(espuma.astype(np.uint8), down, interpolation=cv2.INTER_NEAREST)
                        > 0
                    ] = 2
                    line = ctx["lineas"][k]
                    if line is None:  # blank frame: nothing to label
                        k += 1
                        continue
                    wave, _foam = clip_model.maps(frame, h, w)
                    band = prob_band(rows_of(wave), float(cam["clipseg"]["threshold"]))
                    name = f"{cid}_{k:05d}"
                    cv2.imwrite(str(args.out / "img" / f"{name}.jpg"), small)
                    cv2.imwrite(str(args.out / "mask" / f"{name}.png"), lab)
                    rec = {
                        "clip": cid, "frame": k, "nombre": name, "video": str(video),
                        "surfista": track.get(k) is not None,
                        "clipseg": bool(ctx.get("clip_foam")),
                        "acuerdo": None if band is None else round(band_iou(line[:2], band), 3),
                        "box": None if track.get(k) is None
                        else [round(v * 360 / frame.shape[1], 1) for v in track[k]],
                    }  # fmt: skip
                    index.write(json.dumps(rec) + "\n")
                k += 1
            cap.release()
            index.flush()
            print(f"{n + 1}/{len(videos)} {cid}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
