# ruff: noqa: E501
"""Excel sheet for a second coach to annotate the own rides blind (inter-annotator agreement).

    uv run --with openpyxl python scripts/hoja_segundo_anotador.py

Writes ``data/segundo_anotador/para_enviar/anotacion_maniobras.xlsx`` (git-ignored): a sheet of
instructions with the same manoeuvre definitions the first coach used
(``docs/definiciones_medibles.md``) and a sheet to fill, with drop-down lists for the wave,
the manoeuvre, the spray and the confidence. The videos are renamed ``ola_NN`` (map in
``data/segundo_anotador/mapa_videos.csv``, not sent). No API calls.
"""

from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

OUT = Path("data/segundo_anotador/para_enviar/anotacion_maniobras.xlsx")
N_OLAS = 12
MANIOBRAS = [
    ("take_off", "De tumbado a de pie, al principio de la ola."),
    ("bottom_turn", "Baja a la base de la ola y gira hacia arriba."),
    ("top_turn", "Arriba, giro amplio y fluido sobre el canto, SIN spray."),
    ("snap", "Arriba, giro muy cerrado y brusco: la cola derrapa y suelta SPRAY. Sin spray no hay snap."),
    ("re_entry", "Sube casi vertical hasta el labio (o encima) y vuelve a entrar bajando con él."),
    ("closeout_re_entry", "Re-entry contra una sección que se cierra de golpe, al final de la ola."),
    ("cutback", "Giro amplio de unos 180° hacia la espuma, que invierte la dirección."),
    ("roundhouse_cutback", "Cutback que llega a la espuma, rebota y vuelve a girar (un ocho)."),
    ("floater", "Sube encima de la parte que rompe, avanza por encima y baja con ella."),
    ("aerial", "La tabla sale por encima de la cresta, en el aire, y aterriza."),
    ("giro", "Giro de enlace normal que no es ninguno de los anteriores."),
    ("otra", "Algo que no encaja: explícalo en Notas."),
]  # fmt: skip


def main() -> int:
    wb = Workbook()
    ins = wb.active
    assert ins is not None
    ins.title = "Instrucciones"
    bold = Font(bold=True)
    lines = [
        ("Anotación de maniobras de surf", Font(bold=True, size=14)),
        ("", None),
        ("Gracias por ayudar. Son 12 olas cortas (unos 3-4 minutos de vídeo en total).", None),
        ("Para cada ola, apunta cada maniobra en una fila de la hoja «Anotar»:", None),
        ("  1. Ola: el nombre del vídeo (ola_01 ... ola_12).", None),
        ("  2. Maniobra: elígela de la lista (definiciones abajo).", None),
        ("  3. Inicio y Fin: segundo en que empieza y acaba, con un decimal (ej. 3,5).", None),
        ("     No hace falta mucha precisión: medio segundo arriba o abajo está bien.", None),
        ("  4. Spray: solo en giros arriba (top turn, snap, re-entry): ¿suelta spray la cola?", None),
        ("  5. Seguridad: alta / media / baja, según lo seguro que estés.", None),
        ("", None),
        ("Hazlo con tu criterio, sin comentarlo con nadie. Si una ola se ve mal, apúntalo en Notas.", None),
        ("Consejo: en el reproductor de vídeo, pausa y avanza fotograma a fotograma para ver el tiempo.", None),
        ("", None),
        ("Definiciones", bold),
    ]  # fmt: skip
    for i, (text, font) in enumerate(lines, start=1):
        c = ins.cell(row=i, column=1, value=text)
        if font is not None:
            c.font = font
    r0 = len(lines) + 1
    ins.cell(row=r0, column=1, value="Maniobra").font = bold
    ins.cell(row=r0, column=2, value="Qué es").font = bold
    for k, (name, desc) in enumerate(MANIOBRAS, start=1):
        ins.cell(row=r0 + k, column=1, value=name)
        ins.cell(row=r0 + k, column=2, value=desc)
    ins.column_dimensions["A"].width = 22
    ins.column_dimensions["B"].width = 95

    ws = wb.create_sheet("Anotar")
    head = ["Ola", "N.º", "Maniobra", "Inicio (s)", "Fin (s)", "Spray", "Seguridad", "Notas"]
    fill = PatternFill("solid", fgColor="DDEBF7")
    for j, h in enumerate(head, start=1):
        c = ws.cell(row=1, column=j, value=h)
        c.font, c.fill = bold, fill
        c.alignment = Alignment(horizontal="center")
    rows_per_wave = 12
    for w in range(N_OLAS):
        for k in range(rows_per_wave):
            r = 2 + w * rows_per_wave + k
            ws.cell(row=r, column=1, value=f"ola_{w + 1:02d}")
            ws.cell(row=r, column=2, value=k + 1)
    last = 1 + N_OLAS * rows_per_wave
    lists = {
        "C": ",".join(m for m, _ in MANIOBRAS),
        "F": "sí,no,no se ve",
        "G": "alta,media,baja",
    }
    for col, opts in lists.items():
        dv = DataValidation(type="list", formula1=f'"{opts}"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{last}")
    num = DataValidation(type="decimal", operator="between", formula1="0", formula2="60",
                         allow_blank=True)  # fmt: skip
    num.error = "Segundos entre 0 y 60"
    ws.add_data_validation(num)
    num.add(f"D2:E{last}")
    for col, wd in zip("ABCDEFGH", [9, 5, 22, 11, 9, 11, 11, 50], strict=True):
        ws.column_dimensions[col].width = wd
    ws.freeze_panes = "A2"
    wb.active = 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
