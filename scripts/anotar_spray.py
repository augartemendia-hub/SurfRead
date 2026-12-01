# ruff: noqa: E501  (the embedded page is one long template)
"""Page to draw the spray of the turns at the top of the wave (snap vs top turn).

    uv run python scripts/anotar_spray.py [--anot data/labels/anotacion_propios_Axier.csv]

The coach's definition is "no spray, no snap". For every turn of the top family in the coach's
annotation (snap, top turn, re-entry, closeout re-entry) ``--n`` frames from just before the
turn to just after it are read from the own video (``data/propios``) and embedded in one page
(``out/anotar_spray/index.html``, no other files needed). On each frame the annotator draws a
polygon around the spray (as in ``scripts/anotar_ola.py``), or marks the turn as "no spray" /
"can't see". Turns come shuffled and their label is hidden, so the spray is judged on its own.
Drawings are kept in the browser; "Descargar JSON" saves ``anotacion_spray_<anotador>.json``
with the polygons in original video pixels (put it in ``data/labels/``). Own, consented footage
only; nothing leaves the computer. No API calls.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np

TOP = {"snap", "top_turn", "re_entry", "closeout_re_entry"}
SHOW = 860  # longer side of the shown frame, px


def video_of(clip: str, root: Path) -> Path | None:
    for ext in (".mp4", ".MP4", ".mov", ".MOV"):
        p = root / f"{clip}{ext}"
        if p.exists():
            return p
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--anot", type=Path, default=Path("data/labels/anotacion_propios_Axier.csv"))
    ap.add_argument("--videos", type=Path, default=Path("data/propios"))
    ap.add_argument("--out", type=Path, default=Path("out/anotar_spray"))
    ap.add_argument("--n", type=int, default=6, help="frames per turn")
    args = ap.parse_args(argv)
    turns = []
    with args.anot.open(encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["maniobra"] in TOP]
    random.Random(7).shuffle(rows)
    for k, r in enumerate(rows, start=1):
        video = video_of(r["clip"], args.videos)
        if video is None:
            print(f"(no video for {r['clip']})")
            continue
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        a, b = float(r["inicio_s"]), float(r["fin_s"])
        idx = np.linspace(max(0.0, a - 0.2) * fps, (b + 0.4) * fps, args.n).round().astype(int)
        frames = []
        for f in sorted({min(int(i), n_frames - 1) for i in idx}):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            if not ok:
                continue
            h, w = img.shape[:2]
            s = SHOW / max(h, w)
            small = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            _ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frames.append({"frame": f, "t": round(f / fps, 2), "scale": s,
                           "src": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()})  # fmt: skip
        cap.release()
        turns.append({"id": k, "clip": r["clip"], "n": r["n"], "maniobra": r["maniobra"],
                      "ini": a, "fin": b, "frames": frames})  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    page = PAGE.replace("{{DATA}}", json.dumps(turns)).replace("{{N}}", str(len(turns)))
    (args.out / "index.html").write_text(page, encoding="utf-8")
    size = (args.out / "index.html").stat().st_size / 1e6
    print(f"{len(turns)} turns -> {args.out / 'index.html'} ({size:.0f} MB)")
    return 0


PAGE = """<!doctype html><html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Anotar el spray</title>
<style>
body{font:15px system-ui,sans-serif;margin:0;background:#f6f6f4;color:#222}
header{position:sticky;top:0;z-index:2;background:#fff;border-bottom:1px solid #ddd;padding:8px 16px;display:flex;gap:8px;flex-wrap:wrap;align-items:center}
main{max-width:960px;margin:0 auto;padding:0 12px 40px}
.intro,.card{background:#fff;border:1px solid #e3e3e3;border-radius:8px;padding:10px 12px;margin:12px 0}
.stage{text-align:center}.wrap{position:relative;display:inline-block;max-width:100%}
.wrap img{display:block;max-width:100%;max-height:70vh;width:auto;height:auto;border-radius:4px;user-select:none;-webkit-user-drag:none}
canvas{position:absolute;left:0;top:0;width:100%;height:100%;cursor:crosshair}
.bar{display:flex;gap:6px;flex-wrap:wrap;margin:8px 0 2px;align-items:center}
button{border:1px solid #bbb;background:#fff;border-radius:6px;padding:5px 10px;cursor:pointer;font:inherit}
button.on{background:#555;border-color:#555;color:#fff}
.thumbs{display:flex;gap:4px;flex-wrap:wrap;margin:6px 0}.thumbs button{padding:2px;position:relative}
.thumbs img{height:58px;display:block;border-radius:3px}.thumbs button.sel{outline:3px solid #1f6fd1}
.thumbs .dot{position:absolute;right:3px;top:3px;width:10px;height:10px;border-radius:5px;background:#c0249a}
.st{color:#555;font-size:13px}h2{font-size:16px;margin:0}
.nav{display:flex;justify-content:space-between;margin-top:10px}
</style>
<header><b>Anotar el spray</b> Anotador: <input id="who" size="12" placeholder="tu nombre">
<button id="dl">Descargar JSON</button><span id="n" class="st"></span></header>
<main>
<div class="intro"><b>Qué hacer</b> ({{N}} giros arriba, unos 15-20 minutos)
<ul><li>Cada giro trae 6 fotogramas, de justo antes a justo después. Elige uno con las miniaturas.</li>
<li>Si hay <b>spray</b> (agua despedida por la cola al derrapar), haz clic alrededor de él; <b>Cerrar polígono</b> (o clic sobre el primer punto) lo termina. Bastan 6-10 puntos.
Márcalo en <b>todos los fotogramas donde se vea</b> (las miniaturas con punto morado ya lo tienen).</li>
<li>Si en el giro no hay spray: <b>No hay spray</b>. Si no se puede saber: <b>No se ve</b>.</li>
<li>No se dice qué maniobra es: júzgalo solo por el agua. Se guarda en este navegador; al final, <b>Descargar JSON</b>.</li></ul></div>
<div class="card"><div class="bar"><h2 id="title"></h2><span class="st" id="info"></span></div>
<div class="thumbs" id="thumbs"></div>
<div class="bar"><button class="close">Cerrar polígono</button><button class="undo">Deshacer punto</button>
<button class="dellast">Borrar último polígono</button><button class="clear">Borrar este fotograma</button>
<span style="flex:1"></span><button class="nos">No hay spray</button><button class="ns">No se ve</button></div>
<div class="stage"><div class="wrap"><img id="img"><canvas id="cv"></canvas></div></div>
<div class="bar"><input id="notas" placeholder="Notas (opcional)" style="flex:1;padding:5px"></div>
<div class="nav"><button id="prev">← Anterior</button><span class="st" id="pos"></span><button id="next">Siguiente →</button></div></div>
</main>
<script>
const TURNS = {{DATA}};
const KEY = "surfread_anotar_spray_v2";
let st = {};
try { st = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { st = {}; }
let cur = 0, fi = 0;
const $ = id => document.getElementById(id);
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) {} count(); };
const T = () => TURNS[cur];
const S = () => { const t = T(); return st[t.id] = st[t.id] || {polys: {}, cur: [], estado: "", notas: ""}; };
function done(t) { const s = st[t.id]; return s && (s.estado || Object.values(s.polys).some(p => p.length)); }
function count() { $("n").textContent = TURNS.filter(done).length + " / " + TURNS.length + " giros hechos"; }
const img = $("img"), cv = $("cv");
function draw() {
  if (!img.naturalWidth) return;
  cv.width = img.naturalWidth; cv.height = img.naturalHeight;
  const g = cv.getContext("2d"), s = S(), key = T().frames[fi].frame;
  g.clearRect(0, 0, cv.width, cv.height);
  for (const p of (s.polys[key] || [])) {
    g.fillStyle = "rgba(192,36,154,0.35)"; g.strokeStyle = "rgb(192,36,154)"; g.lineWidth = 2;
    g.beginPath(); p.forEach((q, i) => i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1])); g.closePath(); g.fill(); g.stroke();
  }
  if (s.cur.length) {
    g.strokeStyle = "rgb(192,36,154)"; g.fillStyle = "rgb(192,36,154)"; g.lineWidth = 2;
    g.beginPath(); s.cur.forEach((q, i) => i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1])); g.stroke();
    for (const q of s.cur) { g.beginPath(); g.arc(q[0], q[1], 4, 0, 7); g.fill(); }
  }
  const nf = Object.values(s.polys).filter(p => p.length).length;
  $("info").textContent = s.estado ? s.estado : (nf ? `spray en ${nf} fotograma(s)` : "sin marcar");
  document.querySelector(".nos").classList.toggle("on", s.estado === "no hay spray");
  document.querySelector(".ns").classList.toggle("on", s.estado === "no se ve");
  thumbs();
}
function thumbs() {
  const t = T(), s = S(), box = $("thumbs"); box.innerHTML = "";
  t.frames.forEach((f, i) => {
    const b = document.createElement("button"); if (i === fi) b.className = "sel";
    b.innerHTML = `<img src="${f.src}">` + ((s.polys[f.frame] || []).length ? '<span class="dot"></span>' : "");
    b.onclick = () => { closePoly(); fi = i; show(); }; box.append(b);
  });
}
function show() { const f = T().frames[fi]; img.onload = draw; img.src = f.src; if (img.complete) draw(); }
function load() {
  fi = 0;
  $("title").textContent = `Giro ${cur + 1} de ${TURNS.length}`; $("pos").textContent = `${cur + 1} / ${TURNS.length}`;
  $("notas").value = S().notas || ""; show();
}
function closePoly() {
  const s = S(), key = T().frames[fi].frame;
  if (s.cur.length >= 3) { (s.polys[key] = s.polys[key] || []).push(s.cur); s.estado = ""; }
  s.cur = []; save(); draw();
}
cv.addEventListener("click", e => {
  const r = cv.getBoundingClientRect(); if (!cv.width || !r.width) return;
  const x = (e.clientX - r.left) * cv.width / r.width, y = (e.clientY - r.top) * cv.height / r.height, s = S();
  if (s.cur.length >= 3 && Math.hypot(x - s.cur[0][0], y - s.cur[0][1]) < cv.width * 0.02) return closePoly();
  s.cur.push([Math.round(x), Math.round(y)]); save(); draw();
});
document.querySelector(".close").onclick = closePoly;
document.querySelector(".undo").onclick = () => { S().cur.pop(); save(); draw(); };
document.querySelector(".dellast").onclick = () => { const p = S().polys[T().frames[fi].frame]; if (p) p.pop(); save(); draw(); };
document.querySelector(".clear").onclick = () => { const s = S(); s.polys[T().frames[fi].frame] = []; s.cur = []; save(); draw(); };
const setEstado = v => { const s = S(); s.estado = s.estado === v ? "" : v; if (s.estado) { s.polys = {}; s.cur = []; } save(); draw(); };
document.querySelector(".nos").onclick = () => setEstado("no hay spray");
document.querySelector(".ns").onclick = () => setEstado("no se ve");
$("notas").oninput = e => { S().notas = e.target.value; save(); };
$("prev").onclick = () => { closePoly(); cur = Math.max(0, cur - 1); load(); };
$("next").onclick = () => { closePoly(); cur = Math.min(TURNS.length - 1, cur + 1); load(); };
const who = $("who");
try { who.value = localStorage.getItem(KEY + "_who") || ""; } catch (e) {}
who.oninput = () => { try { localStorage.setItem(KEY + "_who", who.value); } catch (e) {} };
$("dl").onclick = () => {
  const w = (who.value.trim() || "anonimo").replace(/[^\\w-]/g, "_");
  const out = {anotador: w, giros: []};
  for (const t of TURNS) {
    const s = st[t.id] || {polys: {}};
    const fr = t.frames.map(f => ({frame: f.frame, t: f.t,
      poligonos: (s.polys[f.frame] || []).map(p => p.map(q => [Math.round(q[0] / f.scale), Math.round(q[1] / f.scale)]))}));
    const spray = s.estado ? s.estado : (fr.some(f => f.poligonos.length) ? "sí" : "");
    out.giros.push({clip: t.clip, n: t.n, maniobra: t.maniobra, inicio_s: t.ini, fin_s: t.fin, spray, notas: s.notas || "", fotogramas: fr});
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: "application/json"}));
  a.download = "anotacion_spray_" + w + ".json"; a.click();
};
count(); load();
</script></html>
"""

if __name__ == "__main__":
    raise SystemExit(main())
