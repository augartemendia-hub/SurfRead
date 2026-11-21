"""R9: local annotation page for coaches (trait tags per phase keyframe).

    uv run python scripts/annotate_traits.py --run data/Video_1.mov out/v1 [--run ...]
        [--out out/anotar]

For every analysed run (video + its output folder), every sequence and phase of
``phases.json``: the keyframe cropped around the surfer (no SurfRead overlay or verdict,
so the coach judges blind) and, for each tag the phase's groups can give
(``config/coach.yaml`` traits.phase_groups), the buttons sí / no / no se ve.
"Descargar CSV" saves ``traits.csv`` (clip, secuencia, fase, fotograma, etiqueta, valor,
anotador): put it in ``data/labels/`` (one file per coach, or concatenated). Answers are
kept in the browser while the page is open.

The keyframes are embedded in the page, so ``index.html`` works on its own (sent to a
phone, by mail…); ``img/`` keeps a copy. Only own or consented footage may be shown to
external coaches (CLAUDE.md); a page built from third-party clips is for internal use only.
No API calls.
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import json
from pathlib import Path

import cv2
import numpy as np

from surfread.coach.traits import GROUP_TAGS
from surfread.config import load_config

TEXT = {  # short, neutral Spanish descriptions of every tag (no verdict wording)
    "buena_compresion": "comprime bien (cadera baja)",
    "cadera_alta_en_compresion": "cadera alta al comprimir",
    "recepcion_compacta": "recibe con las piernas flexionadas",
    "piernas_rectas_en_recepcion": "recibe con las piernas rectas",
    "recepcion_completada": "termina de pie y con control",
    "contrarrotacion": "hombros y cadera giran en sentidos opuestos",
    "rotacion_conjunta": "hombros y cadera giran juntos",
    "brazo_delantero_alto": "brazo delantero alto, señalando",
    "brazo_delantero_eje": "brazo delantero pegado al cuerpo",
    "brazo_trasero_atras": "brazo trasero se queda atrás",
    "cadera_dentro_de_curva": "cadera dentro de la curva",
    "peso_fuera_de_curva": "peso fuera de la curva",
    "mirada_tarde": "mira tarde hacia donde va",
    "bombeo_largo": "demasiados bombeos",
    "giro_cortado": "giro cortado (no termina de girar)",
    "tabla_cruzada_final": "la tabla sale cruzada",
    "aterriza_centrado": "recibe con el peso centrado en la tabla",
    "aterriza_atras": "recibe con el peso atrás",
    "cutback_con_rebote": "rebota en la espuma",
    "giro_con_potencia": "giro con velocidad y agua",
    "giro_sin_agua": "giro sin levantar agua",
}


def keyframe(video: Path, frame: int, track: dict[int, dict[str, str]], size: int) -> np.ndarray:
    """The keyframe cropped around the surfer (crop window x 1.3), ``size`` px square."""
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, img = cap.read()
    cap.release()
    if not ok:
        return np.zeros((size, size, 3), np.uint8)
    r = track.get(frame)
    if r is None:
        h, w = img.shape[:2]
        return np.asarray(cv2.resize(img, (size, round(size * h / w))), np.uint8)
    cx, cy, side = float(r["crop_cx"]), float(r["crop_cy"]), float(r["crop_side"]) * 1.3
    s = size / side
    mat = np.array([[s, 0, -s * (cx - side / 2)], [0, s, -s * (cy - side / 2)]])
    out = cv2.warpAffine(img, mat, (size, size), borderMode=cv2.BORDER_REPLICATE)
    return np.asarray(out, np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--run", nargs=2, action="append", metavar=("VIDEO", "OUTDIR"), required=True,
        help="a video and the folder `surfread analyze` wrote",
    )  # fmt: skip
    ap.add_argument("--out", type=Path, default=Path("out/anotar"))
    ap.add_argument("--size", type=int, default=420)
    args = ap.parse_args()
    groups = load_config("coach")["traits"]["phase_groups"]
    img_dir = args.out / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    cards = []
    for video_s, run_s in args.run:
        video, run = Path(video_s), Path(run_s)
        clip = video.stem
        with (run / "track.csv").open(encoding="utf-8") as f:
            track = {int(r["frame"]): r for r in csv.DictReader(f)}
        phases = json.loads((run / "phases.json").read_text(encoding="utf-8"))
        for s in phases["sequences"]:
            for p in s["phases"]:
                tags = [t for g in groups.get(p["nombre"], []) for t in GROUP_TAGS.get(g, ())]
                if not tags:
                    continue
                fr = int(p["keyframe"])
                name = f"{clip}_{s['index']:02d}_{p['numero']}_{fr:05d}.jpg"
                img = keyframe(video, fr, track, args.size)
                cv2.imwrite(str(img_dir / name), img)
                _, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                src = "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode()
                cards.append((clip, s["index"], p["nombre"], fr, src, tags))
    rows = []
    for clip, seq, fase, fr, img, tags in cards:
        buttons = "".join(
            f'<div class="t" data-k="{html.escape(f"{clip}|{seq}|{fase}|{fr}|{t}")}">'
            f"<span>{html.escape(TEXT.get(t, t))}</span>"
            + "".join(f'<button data-v="{v}">{lab}</button>'
                      for v, lab in (("si", "sí"), ("no", "no"), ("no_se_ve", "no se ve")))
            + "</div>"
            for t in tags
        )  # fmt: skip
        rows.append(
            f'<section><img src="{img}" alt=""><div><h3>{html.escape(clip)} · '
            f"maniobra {seq} · {html.escape(fase.replace('_', ' '))}</h3>{buttons}</div></section>"
        )
    page = PAGE.replace("{{ROWS}}", "\n".join(rows)).replace("{{N}}", str(len(cards)))
    (args.out / "index.html").write_text(page, encoding="utf-8")
    print(f"{len(cards)} phases to annotate: {args.out / 'index.html'}")
    return 0


PAGE = """<!doctype html><html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Anotar rasgos</title>
<style>
body{font:15px system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}
header{position:sticky;top:0;background:#fafafa;padding:8px 0;border-bottom:1px solid #ddd}
section{display:flex;gap:16px;flex-wrap:wrap;margin:16px 0;padding:12px;background:#fff;
border:1px solid #e3e3e3;border-radius:8px}
img{width:min(420px,100%);border-radius:6px}h3{margin:0 0 8px}
.t{display:flex;align-items:center;gap:6px;margin:6px 0;flex-wrap:wrap}.t span{min-width:16em}
button{border:1px solid #bbb;background:#fff;border-radius:6px;padding:4px 10px;cursor:pointer}
button.on{background:#2b6cb0;color:#fff;border-color:#2b6cb0}
</style>
<header>{{N}} fases. Marca solo lo que veas en la imagen (sin mirar el informe de SurfRead).
Anotador: <input id="who" placeholder="tu nombre">
<button id="dl">Descargar CSV</button> <span id="n"></span></header>
{{ROWS}}
<script>
const ans = {};
function count() {
  document.getElementById("n").textContent = Object.keys(ans).length + " respuestas";
}
document.querySelectorAll(".t button").forEach(b => b.onclick = () => {
  const t = b.parentElement; t.querySelectorAll("button").forEach(x => x.classList.remove("on"));
  b.classList.add("on"); ans[t.dataset.k] = b.dataset.v; count();
});
document.getElementById("dl").onclick = () => {
  const who = document.getElementById("who").value.trim() || "anonimo";
  const rows = ["clip,secuencia,fase,fotograma,etiqueta,valor,anotador"];
  for (const [k, v] of Object.entries(ans)) rows.push([...k.split("|"), v, who].join(","));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.join("\\n") + "\\n"], {type: "text/csv"}));
  a.download = "traits.csv"; a.click();
};
</script></html>
"""

if __name__ == "__main__":
    raise SystemExit(main())
