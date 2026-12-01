# ruff: noqa: E501  (report tables printed as long f-strings)
"""Does the spray separate the snap from the top turn? (coach's spray polygons)

    uv run python eval/spray.py [--spray data/labels/anotacion_spray_Axier.json]
        [--runs out/propios_frames]

Reads the spray polygons the coach drew (``scripts/anotar_spray.py``: six frames per top-of-wave
turn, label hidden) and, per turn, measures:

- ``spray``: yes / no / (blank with a note): blank turns with a "spray but not a snap" note
  count as small spray;
- ``area``: the largest spray polygon, in surfer-box areas (box of the SurfRead track at that
  frame, from ``<runs>/<clip>/track.csv``), so it does not depend on the zoom;
- ``frames``: share of the six frames with spray;
- ``height``: top of the spray above the surfer's feet, in box heights.

Prints them by coach label (snap vs top turn; re-entries apart), the AUC of each measure for
snap vs top turn, and the best single threshold with its leave-one-out accuracy. No API calls.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def poly_area(p: list[list[int]]) -> float:
    x = np.array([q[0] for q in p], float)
    y = np.array([q[1] for q in p], float)
    return float(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def boxes(track: Path) -> dict[int, tuple[float, float, float, float]]:
    out: dict[int, tuple[float, float, float, float]] = {}
    if track.exists():
        with track.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if not r["x1"] or r.get("detected") == "0":
                    continue
                out[int(r["frame"])] = (
                    float(r["x1"]),
                    float(r["y1"]),
                    float(r["x2"]),
                    float(r["y2"]),
                )
    return out


def near(
    bx: dict[int, tuple[float, float, float, float]], f: int
) -> tuple[float, float, float, float] | None:
    if not bx:
        return None
    k = min(bx, key=lambda i: abs(i - f))
    return bx[k] if abs(k - f) <= 15 else None


def auc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    # Mann-Whitney via ranks (ties get the average rank): O(n log n).
    x = np.concatenate([np.asarray(pos, float), np.asarray(neg, float)])
    order = x.argsort(kind="mergesort")
    ranks = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spray", type=Path, default=Path("data/labels/anotacion_spray_Axier.json"))
    ap.add_argument("--runs", type=Path, default=Path("out/propios_frames"))
    args = ap.parse_args(argv)
    data = json.loads(args.spray.read_text(encoding="utf-8"))
    rows = []
    for g in data["giros"]:
        bx = boxes(args.runs / g["clip"] / "track.csv")
        areas, heights, n_sp = [], [], 0
        for fr in g["fotogramas"]:
            if not fr["poligonos"]:
                continue
            n_sp += 1
            b = near(bx, fr["frame"])
            if b is None:
                continue
            bw, bh = b[2] - b[0], b[3] - b[1]
            areas.append(sum(poly_area(p) for p in fr["poligonos"]) / max(bw * bh, 1.0))
            top = min(q[1] for p in fr["poligonos"] for q in p)
            heights.append((b[3] - top) / max(bh, 1.0))
        note = g.get("notas", "")
        status = g["spray"] or ("poco" if "spray" in note else "?")
        rows.append({
            "clip": g["clip"][:12], "n": g["n"], "label": g["maniobra"].replace("closeout_", ""),
            "spray": status, "area": max(areas) if areas else 0.0,
            "frames": n_sp / max(len(g["fotogramas"]), 1),
            "height": max(heights) if heights else 0.0, "note": note,
        })  # fmt: skip
    print(f"{len(rows)} turns · coach labels: "
          + ", ".join(f"{k} {sum(r['label'] == k for r in rows)}" for k in ("snap", "top_turn", "re_entry")))  # fmt: skip
    print(
        "\n| label | spray yes / small / no / ? | median area (box areas) | median share of frames | median height (box h) |"
    )
    print("|---|---|---|---|---|")
    for lab in ("snap", "top_turn", "re_entry"):
        sel = [r for r in rows if r["label"] == lab]
        cnt = [sum(r["spray"] == s for r in sel) for s in ("sí", "poco", "no hay spray", "?")]
        cnt[3] += sum(r["spray"] == "no se ve" for r in sel)
        print(f"| {lab} | {' / '.join(map(str, cnt))} | {np.median([r['area'] for r in sel]):.2f} | "
              f"{np.median([r['frames'] for r in sel]):.2f} | {np.median([r['height'] for r in sel]):.2f} |")  # fmt: skip
    snaps = [r for r in rows if r["label"] == "snap"]
    tops = [r for r in rows if r["label"] == "top_turn"]
    print("\nsnap vs top turn:")
    for m in ("area", "frames", "height"):
        a = auc([r[m] for r in snaps], [r[m] for r in tops])
        # best threshold, leave one out
        both = snaps + tops
        y = np.array([r["label"] == "snap" for r in both])
        x = np.array([r[m] for r in both])
        hits = 0
        for i in range(len(both)):
            mask = np.arange(len(both)) != i
            cands = np.unique(x[mask])
            best = max(cands, key=lambda t: np.mean((x[mask] >= t) == y[mask]))
            hits += (x[i] >= best) == y[i]
        print(f"  {m:7s} AUC {a:.2f} · threshold, leave-one-out accuracy {100 * hits / len(both):.0f} % "
              f"(majority {100 * max(y.mean(), 1 - y.mean()):.0f} %)")  # fmt: skip
    print("\nturns against the rule 'no spray, no snap':")
    for r in rows:
        if (r["label"] == "snap" and r["spray"] != "sí") or (
            r["label"] == "top_turn" and r["spray"] == "sí"
        ):
            print(f"  {r['label']:8s} {r['clip']} #{r['n']}: spray {r['spray']}, area {r['area']:.2f}, "
                  f"frames {r['frames']:.2f} {('· ' + r['note']) if r['note'] else ''}")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
