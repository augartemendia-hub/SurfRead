# ruff: noqa: E501  (long table lines)
"""Prototype: how well does a bright-unsaturated (white) measure near the surfer find the spray?

    uv run python eval/spray_proto.py

Scratch evaluation against the coach's spray polygons (``data/labels/anotacion_spray_Axier.json``)
before writing ``surfread.spray``. Per annotated frame: white pixels (``wave.whitewater_mask``)
in a region around the surfer box, outside the shrunken box, in box areas; frame-level AUC
against "the coach drew spray here"; pixel precision / recall of the white mask against the
polygon. Variants of the region and of the baseline subtraction. No API calls.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spray import auc, boxes, near

from surfread.config import load_config
from surfread.wave import whitewater_mask

VIDEOS = Path("data/propios")


def video_of(clip: str) -> Path:
    return next(p for p in VIDEOS.iterdir() if p.stem == clip)


def roi(
    b: tuple[float, float, float, float], shape: tuple[int, int], k: tuple[float, ...]
) -> tuple[int, int, int, int]:
    w, h = b[2] - b[0], b[3] - b[1]
    x0 = int(max(0, b[0] - k[0] * w))
    x1 = int(min(shape[1], b[2] + k[0] * w))
    y0 = int(max(0, b[1] - k[1] * h))
    y1 = int(min(shape[0], b[3] + k[2] * h))
    return x0, y0, x1, y1


def main() -> int:
    data = json.loads(Path("data/labels/anotacion_spray_Axier.json").read_text(encoding="utf-8"))
    wcfg = load_config("wave")
    variants = {"tight (1,1,0.3)": (1.0, 1.0, 0.3), "wide (1.5,1.5,0.5)": (1.5, 1.5, 0.5),
                "upper (1.5,1.5,0)": (1.5, 1.5, 0.0)}  # fmt: skip
    res: dict[str, list[tuple[int, float, float, str]]] = {v: [] for v in variants}
    pix: dict[str, list[tuple[float, float]]] = {v: [] for v in variants}
    for g in data["giros"]:
        if g["spray"] not in ("sí", "no hay spray"):
            continue
        bx = boxes(Path("out/propios") / g["clip"] / "track.csv")
        cap = cv2.VideoCapture(str(video_of(g["clip"])))
        for fr in g["fotogramas"]:
            b = near(bx, fr["frame"])
            if b is None:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, fr["frame"])
            ok, img = cap.read()
            if not ok:
                continue
            poly = np.zeros(img.shape[:2], np.uint8)
            for p in fr["poligonos"]:
                cv2.fillPoly(poly, [np.array(p, np.int32)], 1)
            label = int(bool(fr["poligonos"]))
            bw, bh = b[2] - b[0], b[3] - b[1]
            for name, k in variants.items():
                x0, y0, x1, y1 = roi(b, img.shape[:2], k)
                hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
                white = whitewater_mask(hsv, wcfg)
                # drop the surfer: the box shrunk to 70 %
                sx0, sy0 = int(b[0] + 0.15 * bw) - x0, int(b[1] + 0.15 * bh) - y0
                sx1, sy1 = int(b[2] - 0.15 * bw) - x0, int(b[3] - 0.15 * bh) - y0
                white[max(sy0, 0) : max(sy1, 0), max(sx0, 0) : max(sx1, 0)] = False
                amount = float(white.sum()) / max(bw * bh, 1.0)
                res[name].append((label, amount, 0.0, g["maniobra"]))
                if label:
                    pr = poly[y0:y1, x0:x1].astype(bool)
                    inter = float((white & pr).sum())
                    pix[name].append((inter / max(white.sum(), 1), inter / max(pr.sum(), 1)))
        cap.release()
    for name in variants:
        r = res[name]
        pos = [a for lab, a, _, _ in r if lab]
        neg = [a for lab, a, _, _ in r if not lab]
        p = np.array(pix[name])
        print(
            f"{name:20s} frames {len(r)} (spray {len(pos)}) · AUC {auc(pos, neg):.2f} · "
            f"median white: spray {np.median(pos):.2f}, none {np.median(neg):.2f} · "
            f"pixels in spray frames: precision {np.median(p[:, 0]):.2f}, recall {np.median(p[:, 1]):.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
