"""R3: compare pose variants on the HF test clips (pose coverage per class).

    uv run python scripts/eval_pose_variants.py [--split test] [--limit N]

Reuses the cached surfer track of ``scripts/eval_hf_dataset.py`` (``track.csv``) and
runs only pose, once per variant:

- ``base``: RTMPose on the track box (the M2 default);
- ``recorte``: enlarged square crop at fixed resolution (``config/pose.yaml`` robust);
- ``recorte+giro``: the crop plus rotation retries for inverted bodies.

Coverage = share of track frames with a valid pose after cleaning. Writes
``out/eval_hf/pose_robusta/`` (resumen.md, resultados.csv, montaje.jpg): internal use
only (third-party clips, see CLAUDE.md). No API calls.
"""

from __future__ import annotations

import argparse
import csv
import time
from typing import Any

import cv2
import numpy as np

from surfread.config import load_config
from surfread.eval_hf import NO_TRACK, load_eval_config, load_split_clips
from surfread.pose import (
    CORE,
    KEYPOINTS,
    KP,
    PoseBackend,
    RobustPoseBackend,
    RtmPoseBackend,
    clean_keypoints,
    draw_skeleton,
    valid_frames,
)
from surfread.video import iter_frames


def boxes(path: Any) -> tuple[int, list[tuple[float, float, float, float]]]:
    """(first frame, per-frame box) from a cached ``track.csv`` (smoothed box in gaps)."""
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        if r["detected"] == "1" and r["x1"]:
            out.append((float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])))
        else:
            cx, cy, w, h = (float(r[k]) for k in ("cx", "cy", "w", "h"))
            out.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return int(rows[0]["frame"]), out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    cfg = load_eval_config()
    pcfg = load_config("pose")
    classes = sorted(load_config("maneuver_model")["label_map"])
    base = RtmPoseBackend(pcfg)
    robust = dict(pcfg["robust"])
    variants: dict[str, PoseBackend] = {
        "base": base,
        "recorte": RobustPoseBackend(base, {**robust, "rotations": []}),
        "recorte+giro": RobustPoseBackend(base, robust),
    }
    items = [it for it in load_split_clips(args.split, cfg, classes) if it.result.pred != NO_TRACK]
    if args.limit:
        items = items[: args.limit]
    out = cfg["out"] / "pose_robusta"
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    timing = {v: 0.0 for v in variants}
    n_frames = 0
    shots: list[tuple[float, Any, dict[str, Any]]] = []
    core = [KP[n] for n in CORE]
    for i, it in enumerate(items):
        start, bxs = boxes(it.out_dir / "track.csv")
        n = len(bxs)
        res = {v: (np.full((n, len(KEYPOINTS), 2), np.nan), np.zeros((n, len(KEYPOINTS))))
               for v in variants}  # fmt: skip
        mid_frame = None
        for idx, frame in enumerate(iter_frames(it.video)):
            k = idx - start
            if k < 0:
                continue
            if k >= n:
                break
            for v, be in variants.items():
                t = time.perf_counter()
                kp, sc = be.estimate(frame, bxs[k])
                timing[v] += time.perf_counter() - t
                res[v][0][k], res[v][1][k] = kp[: len(KEYPOINTS)], sc[: len(KEYPOINTS)]
            if k == n // 2:
                mid_frame = frame.copy()
            n_frames += 1
        row: dict[str, Any] = {"clip": it.result.clip, "clase": it.result.clase, "frames": n}
        for v, (kp, sc) in res.items():
            cleaned = clean_keypoints(kp, sc, pcfg)
            row[f"cob_{v}"] = float(valid_frames(cleaned, pcfg).mean())
            row[f"conf_{v}"] = float(sc[:, core].mean())
        rows.append(row)
        gain = row["cob_recorte+giro"] - row["cob_base"]
        if mid_frame is not None:
            m = n // 2
            shots.append((gain, mid_frame, {v: (res[v][0][m], bxs[m]) for v in variants}))
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(items)} clips")

    with (out / "resultados.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [
        f"# R3: cobertura de pose por variante ({args.split}, SOLO USO INTERNO)",
        "",
        f"{len(rows)} clips con surfista, {n_frames} fotogramas. Cobertura = fotogramas con "
        "pose válida tras la limpieza (media por clip). Conf = confianza media de las "
        "articulaciones del núcleo.",
        "",
        "| clase | n | " + " | ".join(f"cob. {v}" for v in variants) + " | "
        + " | ".join(f"conf {v}" for v in variants) + " |",
        "|---|---|" + "---|" * (2 * len(variants)),
    ]  # fmt: skip
    for cls in [*classes, "TOTAL"]:
        sel = [r for r in rows if cls in ("TOTAL", r["clase"])]
        if not sel:
            continue
        cob = " | ".join(f"{100 * np.mean([r[f'cob_{v}'] for r in sel]):.0f} %" for v in variants)
        conf = " | ".join(f"{np.mean([r[f'conf_{v}'] for r in sel]):.2f}" for v in variants)
        lines.append(f"| {cls} | {len(sel)} | {cob} | {conf} |")
    lines += ["", "Tiempo por fotograma: " + ", ".join(
        f"{v} {1000 * timing[v] / max(1, n_frames):.0f} ms" for v in variants)]  # fmt: skip
    (out / "resumen.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Visual self-check: the clips where the robust crop gained most, one row each.
    tiles = []
    for _, frame, per in sorted(shots, key=lambda s: -s[0])[:6]:
        row_imgs = []
        for v, (kp, (x1, y1, x2, y2)) in per.items():
            side = max(x2 - x1, y2 - y1) * 1.6
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            s = 240 / side
            mat = np.array([[s, 0, -s * (cx - side / 2)], [0, s, -s * (cy - side / 2)]])
            img = cv2.warpAffine(frame, mat, (240, 240), borderMode=cv2.BORDER_REPLICATE)
            pts = np.stack([(kp[:, 0] - cx + side / 2) * s, (kp[:, 1] - cy + side / 2) * s], 1)
            img = draw_skeleton(np.asarray(img, np.uint8), pts, 2)
            cv2.putText(img, v, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            row_imgs.append(img)
        tiles.append(np.hstack(row_imgs))
    if tiles:
        cv2.imwrite(str(out / "montaje.jpg"), np.vstack(tiles))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
