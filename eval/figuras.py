# ruff: noqa: SIM115, E501  (one-off figure script: short reads, long plotting lines)
"""Paper figures from own, consented footage (never third-party clips).

    uv run python eval/figuras.py recorrido MAH00012 [--out paper/figs]
    uv run python eval/figuras.py cuadricula MAH00012:5.6:snap A03CDBD5-...:3.0 ... [--out paper/figs]

- ``recorrido``: one ride end to end. Top: key frames at the coach's manoeuvres. Middle: height on
  the face (0 crest, 1 base) and speed over time. Bottom: the coach's (and the second coach's, if they annotated the ride) manoeuvres and SurfRead's
  (current ``config/rules.yaml``), as coloured spans.
- ``cuadricula``: frames of the high-resolution wave render (``out/figuras/<clip>/wave.mp4``:
  wave face green, foam magenta, crest red, base yellow, surfer box white, compensated path cyan)
  with the pose skeleton drawn on top, one tile per ``clip:seconds``.

Images of people are written to ``paper/figs`` (git-ignored). No API calls.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluar_modelos import ride_signals_from_dir

from surfread.config import load_config
from surfread.maneuvers.rules import label_ride
from surfread.pose import KEYPOINTS, KP, LEFT_EDGES, RIGHT_EDGES

COLOURS = {
    "take_off": "#8c8c8c", "bottom_turn": "#4477aa", "top_turn": "#66ccee", "snap": "#ee6677",
    "re_entry": "#aa3377", "closeout_re_entry": "#aa3377", "aerial": "#ccbb44",
    "cutback": "#228833", "roundhouse_cutback": "#228833", "giro": "#bbbbbb", "turn": "#bbbbbb",
    "floater": "#ee8866", "caida": "#000000", "carve": "#228833", "tube": "#555555",
}  # fmt: skip
CENTRE = (("head", "neck"), ("neck", "l_shoulder"), ("neck", "r_shoulder"), ("neck", "hip"),
          ("hip", "l_hip"), ("hip", "r_hip"))  # fmt: skip


def _f(v: str) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def coach(clip: str) -> list[dict[str, str]]:
    rows = csv.DictReader(open("data/labels/anotacion_propios_Axier.csv", encoding="utf-8"))
    return [r for r in rows if r["clip"] == clip and r["maniobra"] not in ("sin_anotar", "otra")]


def coach2(clip: str) -> list[tuple[str, float, float]]:
    """The second coach's manoeuvres on ``clip`` (empty if they did not annotate it)."""
    mapa_p = Path("data/segundo_anotador/mapa_videos.csv")
    labels = Path("data/segundo_anotador/segundo_anotador.csv")
    if not mapa_p.exists() or not labels.exists():
        return []
    from acuerdo_anotadores import read_second

    mapa = {r["ola"]: r["original"] for r in csv.DictReader(open(mapa_p, encoding="utf-8"))}
    return read_second(labels, mapa)[0].get(clip, [])


def video_of(clip: str) -> Path:
    return next(Path("data/propios").glob(f"{clip}.*"))


def frame_at(path: Path, t: float) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * (cap.get(cv2.CAP_PROP_FPS) or 25.0)))
    ok, f = cap.read()
    cap.release()
    return f if ok else np.zeros((10, 10, 3), np.uint8)


def recorrido(clip: str, out: Path, at: dict[str, float] | None = None) -> Path:
    """``at``: frame time to show for a manoeuvre label, or ``label#n`` for its n-th occurrence
    (default: middle of the coach's span)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = Path("out/propios") / clip
    w = list(csv.DictReader(open(d / "wave.csv", encoding="utf-8")))
    tr = {int(r["frame"]): r for r in csv.DictReader(open(d / "track.csv", encoding="utf-8"))}
    t = np.array([_f(r["time_s"]) for r in w])
    h = np.array([_f(tr.get(int(r["frame"]), {}).get("h", "")) for r in w])
    face = (np.array([_f(r["base_y"]) for r in w]) - np.array([_f(r["lip_y"]) for r in w])) / h
    pos = np.array([_f(r["lip_dist"]) for r in w]) / face
    hb = float(np.nanmedian(h))
    x = np.array([_f(r["stab_x"]) for r in w]) / hb * 1.6
    y = np.array([_f(r["stab_y"]) for r in w]) / hb * 1.6
    k = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)
    k /= k.sum()
    xs, ys = np.convolve(x, k, "same"), np.convolve(y, k, "same")
    fps = 1 / float(np.median(np.diff(t)))
    speed = np.hypot(np.gradient(xs), np.gradient(ys)) * fps
    speed[:6] = speed[-6:] = np.nan  # edge effect of the smoothing
    sig = ride_signals_from_dir(d)
    assert sig is not None
    ours = [(m.label, float(sig.t[np.searchsorted(sig.frames, m.start)]),
             float(sig.t[np.searchsorted(sig.frames, min(m.end, sig.frames[-1]))]))
            for m in label_ride(sig, load_config("rules"))]  # fmt: skip
    ann = coach(clip)
    ann2 = coach2(clip)
    peaks = [a for a in ann if a["maniobra"] != "bottom_turn"][:5]

    fig = plt.figure(figsize=(7.2, 5.0), dpi=200)
    gs = fig.add_gridspec(
        3, max(1, len(peaks)), height_ratios=[1.3, 1.6, 1.0 if ann2 else 0.8], hspace=0.35
    )
    video = video_of(clip)
    for i, a in enumerate(peaks):
        nth = sum(1 for x in peaks[: i + 1] if x["maniobra"] == a["maniobra"])
        mid = (float(a["inicio_s"]) + float(a["fin_s"])) / 2
        tm = (at or {}).get(f"{a['maniobra']}#{nth}", (at or {}).get(a["maniobra"], mid))
        img = frame_at(video, tm)
        j = int(np.argmin(np.abs(t - tm)))
        box = tr.get(int(w[j]["frame"]))
        if box and box.get("x1"):
            cx, cy = (_f(box["x1"]) + _f(box["x2"])) / 2, (_f(box["y1"]) + _f(box["y2"])) / 2
            s = 3.0 * max(_f(box["x2"]) - _f(box["x1"]), _f(box["y2"]) - _f(box["y1"]))
            y0, x0 = int(max(0, cy - s / 2)), int(max(0, cx - s / 2))
            img = img[y0 : int(cy + s / 2), x0 : int(cx + s / 2)]
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{tm:.1f} s · {a['maniobra'].replace('_', ' ')}", fontsize=6.5)
        ax.axis("off")
    ax = fig.add_subplot(gs[1, :])
    ax.plot(t, pos, color="#333333", lw=1.2, label="height on the face (0 crest, 1 base)")
    ax.set_ylim(1.1, -0.4)
    ax.set_ylabel("face fraction", fontsize=7)
    ax.axhline(0, color="#cc3311", lw=0.6, ls="--")
    ax.tick_params(labelsize=6)
    ax2 = ax.twinx()
    ax2.plot(t, speed, color="#0077bb", lw=0.9, alpha=0.8, label="speed (m/s)")
    ax2.set_ylim(0, 1.3 * float(np.nanpercentile(speed, 99)))
    ax2.set_ylabel("speed (m/s)", fontsize=7, color="#0077bb")
    ax2.tick_params(labelsize=6, colors="#0077bb")
    ax.legend(loc="upper left", fontsize=6, frameon=False)
    ax.set_xlim(t[0], t[-1])
    ax = fig.add_subplot(gs[2, :])
    rows = [
        (
            "coach 1" if ann2 else "coach",
            [(a["maniobra"], float(a["inicio_s"]), float(a["fin_s"])) for a in ann],
        )
    ]
    if ann2:
        rows.append(("coach 2", ann2))
    rows.append(("SurfRead", ours))
    for row, (_name, items) in zip(range(len(rows) - 1, -1, -1), rows, strict=True):
        for lab, a0, a1 in items:
            ax.barh(row, a1 - a0, left=a0, height=0.7, color=COLOURS.get(lab, "#dddddd"),
                    edgecolor="white", lw=0.5)  # fmt: skip
            ax.text((a0 + a1) / 2, row, lab.replace("_", " ").replace("roundhouse cutback", "r.h. cutback"),
                    ha="center", va="center", fontsize=4.8, color="white" if lab in ("caida", "re_entry") else "black")  # fmt: skip
    ax.set_yticks(range(len(rows)), [n for n, _ in reversed(rows)], fontsize=6.5)
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("time (s)", fontsize=7)
    ax.tick_params(labelsize=6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"recorrido_{clip[:12]}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def draw_pose(img: np.ndarray, kps: np.ndarray, conf: np.ndarray, scale: float) -> None:
    pts = {n: (kps[KP[n]] * scale) for n in KEYPOINTS}
    for (a, b), col in [*[(e, (255, 160, 0)) for e in LEFT_EDGES],
                        *[(e, (0, 140, 255)) for e in RIGHT_EDGES],
                        *[(e, (255, 255, 255)) for e in CENTRE]]:  # fmt: skip
        if conf[KP[a]] >= 0.3 and conf[KP[b]] >= 0.3:
            p, q = pts[a], pts[b]
            cv2.line(img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), col, 2, cv2.LINE_AA)


def cuadricula(specs: list[str], out: Path) -> Path:
    tiles: list[np.ndarray] = []
    for spec in specs:
        parts = spec.split(":")
        clip, t = parts[0], float(parts[1])
        label = parts[2].replace("_", " ") if len(parts) > 2 else ""
        d = Path("out/figuras") / clip
        src = video_of(clip)
        cap = cv2.VideoCapture(str(src))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        cap.release()
        fr = round(t * fps)
        w = list(csv.DictReader(open(d / "wave.csv", encoding="utf-8")))
        start = int(w[0]["frame"])
        wv = cv2.VideoCapture(str(d / "wave.mp4"))
        wv.set(cv2.CAP_PROP_POS_FRAMES, fr - start)
        ok, img = wv.read()
        wv.release()
        if not ok:
            continue
        scale = img.shape[1] / width
        pose = {int(r["frame"]): r for r in csv.DictReader(open(d / "pose.csv", encoding="utf-8"))}
        if fr in pose:
            r = pose[fr]
            kps = np.array([[_f(r[f"{k}_x"]), _f(r[f"{k}_y"])] for k in KEYPOINTS])
            conf = np.nan_to_num(np.array([_f(r[f"{k}_conf"]) for k in KEYPOINTS]))
            draw_pose(img, kps, conf, scale)
        tr = {int(x["frame"]): x for x in csv.DictReader(open(d / "track.csv", encoding="utf-8"))}
        b = tr.get(fr)
        if b and b.get("x1"):
            cx = (_f(b["x1"]) + _f(b["x2"])) / 2 * scale
            cy = (_f(b["y1"]) + _f(b["y2"])) / 2 * scale
            s = 4.0 * max(_f(b["x2"]) - _f(b["x1"]), _f(b["y2"]) - _f(b["y1"])) * scale
            s = max(s, 0.35 * img.shape[0])
            y0, x0 = int(max(0, cy - s / 2)), int(max(0, cx - s * 0.65))
            img = img[y0 : int(y0 + s), x0 : int(x0 + 1.3 * s)]
        tile = cv2.resize(img, (520, 400), interpolation=cv2.INTER_AREA)
        if label:
            text = f"({chr(97 + len(tiles))}) {label}"
            cv2.rectangle(tile, (0, 0), (16 + 13 * len(text), 34), (0, 0, 0), -1)
            cv2.putText(tile, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                        cv2.LINE_AA)  # fmt: skip
        tiles.append(tile)
    cols = 3
    rows = [np.hstack(tiles[i : i + cols] + [np.full_like(tiles[0], 255)] * (cols - len(tiles[i : i + cols])))
            for i in range(0, len(tiles), cols)]  # fmt: skip
    grid = np.vstack(rows)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "cuadricula_ola_surfista_pose.jpg"
    cv2.imwrite(str(path), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("kind", choices=["recorrido", "cuadricula"])
    ap.add_argument("items", nargs="+")
    ap.add_argument("--out", type=Path, default=Path("paper/figs"))
    ap.add_argument("--t", action="append", default=[], metavar="LABEL=SECONDS",
                    help="recorrido: frame to show for a manoeuvre, e.g. aerial=14.0 or snap#1=9.4")  # fmt: skip
    args = ap.parse_args(argv)
    at = {k: float(v) for k, v in (x.split("=") for x in args.t)}
    if args.kind == "recorrido":
        for c in args.items:
            print(recorrido(c, args.out, at))
    else:
        print(cuadricula(args.items, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
