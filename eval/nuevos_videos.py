# ruff: noqa: E501  (report lines)
"""Held-out test: frozen rules on new videos annotated blind by the second coach (reviewers' main ask).

    uv run python eval/nuevos_videos.py

The 13 videos in ``data/propios/nuevos/`` were filmed after (IMG_39xx, 3 Dec 2026) or without
being seen during (SR_0x, 1 Dec 2026) the rule development, which ended at the tag
``reglas-congeladas-2026-12-02``. SurfRead was run on them with that code
(``out/nuevos/<video>/``) before any label existed. The second coach labelled them blind on
``scripts/pagina_segundo_anotador.py --conjunto nuevos`` (``data/nuevos_anotacion/nuevos_fran.csv``,
names ``nueva_NN`` mapped back with ``mapa_videos.csv``). Matching, levels and exclusions
("otra": pumping, unfinished 360s) are those of ``acuerdo_anotadores.py``. Reports F1 at tIoU
0.3 for all videos and by surfer level (``nivel`` in ``data/propios/FICHA.csv``), with a
video-cluster bootstrap 95 % interval. No API calls.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from acuerdo_anotadores import read_second
from deteccion_temporal import Seg, boot_ci, f1, match, rule_segments
from evaluar_modelos import ride_signals_from_dir

from surfread.config import load_config

LABELS = Path("data/nuevos_anotacion/nuevos_fran.csv")
MAPA = Path("data/nuevos_anotacion/mapa_videos.csv")
FICHA = Path("data/propios/FICHA.csv")
TAU = 0.3


def levels() -> dict[str, str]:
    with FICHA.open(encoding="utf-8") as fh:
        return {Path(r["archivo"]).stem: r["nivel"] for r in csv.DictReader(fh)
                if r["archivo"].startswith("nuevos/")}  # fmt: skip


def report(
    name: str, ref: dict[str, list[Seg]], sr: dict[str, list[Seg]], clips: list[str]
) -> None:
    n_ref = sum(len(ref.get(k, [])) for k in clips)
    n_sr = sum(len(sr.get(k, [])) for k in clips)
    cells = []
    for lv in ("segment", "family", "exact"):
        per = {k: np.array(match(ref.get(k, []), sr.get(k, []), TAU, lv)) for k in clips}
        p, r, f = f1(sum(per.values(), np.zeros(3)))
        lo, hi = boot_ci(per) if len(clips) > 2 else (float("nan"), float("nan"))
        cells.append(
            f"{lv} F1 {100 * f:.0f} % [{100 * lo:.0f}-{100 * hi:.0f}] (P {100 * p:.0f}, R {100 * r:.0f})"
        )
    print(f"{name}: {len(clips)} videos, coach {n_ref} manoeuvres, SurfRead {n_sr}")
    for c in cells:
        print("    " + c)


def main() -> int:
    with MAPA.open(encoding="utf-8") as fh:
        mapa = {r["ola"]: r["original"] for r in csv.DictReader(fh)}
    coach, _ = read_second(LABELS, mapa)
    clips = sorted(Path(v).stem for v in mapa.values())
    rules = load_config("rules")
    sr: dict[str, list[Seg]] = {}
    for k in clips:
        sig = ride_signals_from_dir(Path("out/nuevos") / k)
        sr[k] = rule_segments(sig, rules) if sig is not None else []
    report("all new videos", coach, sr, clips)
    lv = levels()
    for group in sorted({lv.get(k, "?") for k in clips}):
        report(f"level {group}", coach, sr, [k for k in clips if lv.get(k, "?") == group])
    print("per video (coach | SurfRead):")
    for k in clips:
        print(
            f"  {k:9s} {lv.get(k, '?'):10s} {[s[0] for s in coach.get(k, [])]} | {[s[0] for s in sr[k]]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
