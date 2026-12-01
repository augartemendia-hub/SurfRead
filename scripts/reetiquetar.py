# ruff: noqa: E501  (the embedded page text)
"""Blind relabel of the coach's top turns and linking turns with the standard manoeuvre list.

    uv run python scripts/reetiquetar.py [--anot data/labels/anotacion_propios_Axier.csv]

The coach proposed a standard list without "top turn" or "giro": at the top of the wave there
are re-entry (off the lip), snap and carving. The coach's top turns and "giro" turns are shown
again, shuffled, without their old label (frames embedded, surfer boxed, as in
``scripts/revisar_segmentos.py``), to be named with the new list. ``eval/taxonomia.py`` then
scores SurfRead with the old and the new labels, with a mapping of SurfRead's labels fixed
beforehand (top turn and linking turn -> carving). Saves ``reetiquetado_<anotador>.json``
(put it in ``data/labels/``). Own footage only; nothing leaves the computer. No API calls.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from revisar_segmentos import PAGE, frames_of

NEW_TYPES = [
    "re_entry",
    "snap",
    "carving",
    "bottom_turn",
    "cutback",
    "floater",
    "pumping",
    "aerial",
    "giro_360",
    "otra",
]
INTRO = """<div class="intro"><b>Qué hacer</b> ({{N}} giros, unos 10 minutos)
<p>Nombra cada giro con la lista estándar (la tuya). No se dice cómo lo llamaste antes.</p>
<ul><li><b>re_entry</b> (off the lip): subir a la parte alta o al labio y girar brusco ~180° para volver a bajar.</li>
<li><b>snap</b>: giro muy cerrado y rápido en la parte alta, a menudo con derrape de la cola (spray).</li>
<li><b>carving</b>: giro amplio y potente en la pared clavando el canto, manteniendo la velocidad.</li>
<li><b>bottom_turn</b>: bajar a la base y girar hacia la pared. <b>cutback</b>: girar hacia el pocket, de vuelta a la espuma.</li>
<li><b>pumping</b>: movimientos cortos para mantener o ganar velocidad. <b>otra</b>: explícalo en notas.</li>
<li>Si no es una maniobra, marca <b>No</b>. Se guarda en este navegador; al final, <b>Descargar JSON</b>.</li></ul></div>"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--anot", type=Path, default=Path("data/labels/anotacion_propios_Axier.csv"))
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("out/reetiquetar"))
    args = ap.parse_args(argv)
    with args.anot.open(encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["maniobra"] in ("top_turn", "giro")]
    random.Random(5).shuffle(rows)
    items = []
    for k, r in enumerate(rows, start=1):
        a, b = float(r["inicio_s"]), float(r["fin_s"])
        items.append({"id": k, "clip": r["clip"], "n": r["n"], "fuente": "entrenador", "etiqueta": r["maniobra"],
                      "ini": a, "fin": b, "frames": frames_of(r["clip"], a - 0.3, b + 0.3, args.n)})  # fmt: skip
    i, j = PAGE.index('<div class="intro">'), PAGE.index('<div class="card">')
    page = PAGE[:i] + INTRO + "\n" + PAGE[j:]
    page = page.replace("<title>Revisar maniobras</title>", "<title>Reetiquetar giros</title>")
    page = page.replace("<b>Revisar maniobras</b>", "<b>Reetiquetar giros</b>")
    page = page.replace("surfread_revisar_segmentos_v1", "surfread_reetiquetar_v1")
    page = page.replace('"revision_segmentos_" + w', '"reetiquetado_" + w')
    page = page.replace("{{DATA}}", json.dumps(items)).replace("{{N}}", str(len(items)))
    page = page.replace("{{TYPES}}", json.dumps(NEW_TYPES))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "index.html").write_text(page, encoding="utf-8")
    print(f"{len(items)} turns -> {args.out / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
