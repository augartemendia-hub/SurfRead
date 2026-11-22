# ruff: noqa: E501  (the embedded page is one long template)
"""Page to draw the wave by hand: the line of the wave (crest / lip) and its base.

    uv run python scripts/dibujar_ola.py --run data/Video_4.mov out/p4 [--frames 54,386] \\
        [--run ...] [--n 8] [--out out/dibujar]

For every run, ``--n`` frames spread over the ride (plus any ``--frames``), with the
surfer's box. The annotator clicks points along the wave line and, optionally, along the
base; "Descargar CSV" saves ``ola_dibujada.csv`` (anotador, clip, fotograma, linea, punto,
x, y in original video pixels, or ``no_se_ve``). Put it in ``data/labels/``: the wave
detection is measured against it. Drawings are kept in the browser while it is open and
after closing it. One self-contained HTML file. Only own or consented footage may be
shown to others (CLAUDE.md). No API calls.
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

WIDTH = 900


def pick_frames(track: dict[int, dict[str, str]], n: int, extra: list[int]) -> list[int]:
    """``n`` detected frames spread over the ride, plus ``extra`` (sorted, unique)."""
    det = sorted(f for f, r in track.items() if r.get("detected") == "1") or sorted(track)
    spread = [det[round((len(det) - 1) * q)] for q in np.linspace(0.04, 0.96, n)] if det else []
    return sorted({*spread, *(f for f in extra if f in track)})


def frame_card(video: Path, frame: int, row: dict[str, str]) -> dict[str, object]:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read frame {frame} of {video}")
    h, w = img.shape[:2]
    s = WIDTH / w
    small = cv2.resize(img, (WIDTH, round(h * s)), interpolation=cv2.INTER_AREA)
    cx, cy, bw, bh = (float(row[k]) for k in ("cx", "cy", "w", "h"))
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return {
        "frame": frame,
        "src": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode(),
        "scale": s,  # displayed px = video px * scale
        "box": [(cx - bw / 2) * s, (cy - bh / 2) * s, (cx + bw / 2) * s, (cy + bh / 2) * s],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", nargs=2, action="append", metavar=("VIDEO", "OUTDIR"), required=True)
    ap.add_argument("--frames", action="append", default=[],
                    help="extra frames for the matching --run, comma separated")  # fmt: skip
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("out/dibujar"))
    args = ap.parse_args()
    clips = []
    for k, (video_s, run_s) in enumerate(args.run):
        video, run = Path(video_s), Path(run_s)
        with (run / "track.csv").open(encoding="utf-8") as f:
            track = {int(r["frame"]): r for r in csv.DictReader(f)}
        extra = [int(x) for x in args.frames[k].split(",") if x] if k < len(args.frames) else []
        frames = pick_frames(track, args.n, extra)
        clips.append({"clip": video.stem,
                      "cards": [frame_card(video, f, track[f]) for f in frames]})  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    n = sum(len(c["cards"]) for c in clips)
    page = PAGE.replace("{{DATA}}", json.dumps(clips)).replace("{{N}}", str(n))
    page = page.replace("{{CLIPS}}", html.escape(", ".join(str(c["clip"]) for c in clips)))
    out = args.out / "index.html"
    out.write_text(page, encoding="utf-8")
    print(f"{n} frames: {out}")
    return 0


PAGE = """<!doctype html><html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dibujar la ola</title>
<style>
body{font:15px system-ui,sans-serif;margin:0;background:#f6f6f4;color:#222}
header{position:sticky;top:0;z-index:2;background:#fff;border-bottom:1px solid #ddd;padding:8px 16px;
display:flex;gap:8px;flex-wrap:wrap;align-items:center}
main{max-width:960px;margin:0 auto;padding:0 12px 40px}
.intro,.card{background:#fff;border:1px solid #e3e3e3;border-radius:8px;padding:10px 12px;margin:12px 0}
.wrap{position:relative;width:100%;touch-action:manipulation}
.wrap img{width:100%;display:block;border-radius:4px;user-select:none;-webkit-user-drag:none}
canvas{position:absolute;left:0;top:0;width:100%;height:100%;cursor:crosshair}
.bar{display:flex;gap:6px;flex-wrap:wrap;margin:8px 0 2px;align-items:center}
button{border:1px solid #bbb;background:#fff;border-radius:6px;padding:5px 10px;cursor:pointer;font:inherit}
button.on{color:#fff}button.cresta.on{background:#d69e00;border-color:#d69e00}
button.base.on{background:#2b6cb0;border-color:#2b6cb0}.st{color:#555;font-size:13px}
h2{font-size:16px;margin:18px 0 0}
</style>
<header><b>Dibujar la ola</b> Anotador: <input id="who" size="12" placeholder="tu nombre">
<button id="dl">Descargar CSV</button><span id="n" class="st"></span></header>
<main>
<div class="intro"><b>Qué hacer</b> ({{N}} fotogramas de {{CLIPS}})
<ol><li>Elige <b>Ola</b> y haz clic en 4 a 8 puntos a lo largo de la línea de la ola que tú ves
(de izquierda a derecha, sobre todo cerca del surfista).</li>
<li>Si quieres, elige <b>Base</b> y marca dónde la ola se junta con el agua plana.</li>
<li>Si en un fotograma no se ve, pulsa <b>No se ve</b>.</li>
<li>Al final, <b>Descargar CSV</b>. Lo que dibujas se guarda en este navegador.</li></ol>
El recuadro blanco es el surfista que sigue SurfRead.</div>
<div id="cards"></div></main>
<script>
const CLIPS = {{DATA}};
const KEY = "surfread_ola_v1";
let st = {};
try { st = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { st = {}; }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) {} count(); };
function count() {
  let n = 0; for (const v of Object.values(st)) if ((v.cresta || []).length || v.no_se_ve) n++;
  document.getElementById("n").textContent = n + " fotogramas hechos";
}
const COL = {cresta: "#ffcc00", base: "#3b9bff"};
const root = document.getElementById("cards");
for (const c of CLIPS) {
  const h = document.createElement("h2"); h.textContent = c.clip; root.append(h);
  for (const card of c.cards) {
    const id = c.clip + "|" + card.frame;
    const s = st[id] = st[id] || {cresta: [], base: [], no_se_ve: false, scale: card.scale};
    s.scale = card.scale;
    const el = document.createElement("div"); el.className = "card";
    el.innerHTML = `<div class="bar"><b>#${card.frame}</b>
      <button class="cresta on">Ola</button><button class="base">Base</button>
      <button class="undo">Deshacer</button><button class="clear">Borrar</button>
      <button class="ns">No se ve</button><span class="st"></span></div>
      <div class="wrap"><img><canvas></canvas></div>`;
    root.append(el);
    const img = el.querySelector("img"), cv = el.querySelector("canvas"), stx = el.querySelector(".st");
    let mode = "cresta";
    const draw = () => {
      cv.width = img.naturalWidth; cv.height = img.naturalHeight;
      const g = cv.getContext("2d"); g.clearRect(0, 0, cv.width, cv.height);
      const b = card.box; g.strokeStyle = "#fff"; g.lineWidth = 2;
      g.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
      for (const k of ["cresta", "base"]) {
        const pts = [...s[k]].sort((p, q) => p[0] - q[0]);
        g.strokeStyle = COL[k]; g.fillStyle = COL[k]; g.lineWidth = 3;
        g.beginPath(); pts.forEach((p, i) => i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1])); g.stroke();
        for (const p of pts) { g.beginPath(); g.arc(p[0], p[1], 5, 0, 7); g.fill(); }
      }
      stx.textContent = s.no_se_ve ? "no se ve" : `ola ${s.cresta.length} puntos · base ${s.base.length}`;
      el.querySelector(".ns").classList.toggle("on", s.no_se_ve);
    };
    img.onload = draw;
    img.src = card.src;
    if (img.complete) draw();
    cv.addEventListener("click", e => {
      const r = cv.getBoundingClientRect();
      if (!cv.width || !r.width || !r.height) return;  // image not loaded yet
      const x = (e.clientX - r.left) * cv.width / r.width, y = (e.clientY - r.top) * cv.height / r.height;
      s[mode].push([Math.round(x), Math.round(y)]); s.no_se_ve = false; save(); draw();
    });
    const setMode = m => { mode = m;
      el.querySelector(".cresta").classList.toggle("on", m == "cresta");
      el.querySelector(".base").classList.toggle("on", m == "base"); };
    el.querySelector(".cresta").onclick = () => setMode("cresta");
    el.querySelector(".base").onclick = () => setMode("base");
    el.querySelector(".undo").onclick = () => { s[mode].pop(); save(); draw(); };
    el.querySelector(".clear").onclick = () => { s.cresta = []; s.base = []; s.no_se_ve = false; save(); draw(); };
    el.querySelector(".ns").onclick = () => { s.no_se_ve = !s.no_se_ve; save(); draw(); };
  }
}
const who = document.getElementById("who");
try { who.value = localStorage.getItem(KEY + "_who") || ""; } catch (e) {}
who.oninput = () => { try { localStorage.setItem(KEY + "_who", who.value); } catch (e) {} };
document.getElementById("dl").onclick = () => {
  const w = (who.value.trim() || "anonimo").replace(/[",]/g, " ");
  const rows = ["anotador,clip,fotograma,linea,punto,x,y"];
  for (const [id, s] of Object.entries(st)) {
    const [clip, fr] = id.split("|");
    if (s.no_se_ve) { rows.push([w, clip, fr, "no_se_ve", "", "", ""].join(",")); continue; }
    for (const k of ["cresta", "base"])
      [...s[k]].sort((p, q) => p[0] - q[0]).forEach((p, i) =>
        rows.push([w, clip, fr, k, i, Math.round(p[0] / s.scale), Math.round(p[1] / s.scale)].join(",")));
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.join("\\n") + "\\n"], {type: "text/csv"}));
  a.download = "ola_dibujada_" + w + ".csv"; a.click();
};
count();
</script></html>
"""

if __name__ == "__main__":
    raise SystemExit(main())
