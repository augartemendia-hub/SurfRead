# ruff: noqa: E501  (the embedded page is one long template)
"""Stage 1: frames of the evaluation set and a page to annotate them with polygons.

    uv run python scripts/anotar_ola.py [--conjunto eval/conjunto.json] [--out out/anotar_ola]

For every clip of the set (``eval/conjunto.json``), ``fotogramas_por_clip`` frames spread
over the clip are saved to ``data/eval_ola/frames/<clip>/<frame>.png`` (data/ is not
committed: third-party clips stay internal) with ``data/eval_ola/frames.json``. The page
shows them; the annotator draws polygons of two classes of the wave being surfed only,
**cara** (its unbroken face) and **espuma** (its foam / breaking lip); everything else is
**resto** (sky, flat sea, other waves and their foam). "Descargar JSON" saves the polygons in original
video pixels: put the file in ``data/labels/`` for ``eval/evaluar.py``. Drawings are kept
in the browser. No API calls.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SHOW_W = 900


def pick(n_frames: int, n: int) -> list[int]:
    """``n`` frames spread over the clip (5 %-95 %)."""
    return sorted(
        {round(float(x)) for x in np.linspace(0.05 * (n_frames - 1), 0.95 * (n_frames - 1), n)}
    )


def extract(conjunto: dict[str, Any], root: Path) -> list[dict[str, Any]]:
    out = []
    for c in conjunto["clips"]:
        cap = cv2.VideoCapture(c["video"])
        if not cap.isOpened():
            raise FileNotFoundError(c["video"])
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for f in pick(n, int(conjunto["fotogramas_por_clip"])):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            if not ok:
                continue
            path = root / "frames" / c["id"] / f"{f:05d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), img)
            h, w = img.shape[:2]
            out.append({"clip": c["id"], "frame": f, "w": w, "h": h, "png": str(path)})
        cap.release()
    (root / "frames.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--conjunto", type=Path, default=Path("eval/conjunto.json"))
    ap.add_argument("--datos", type=Path, default=Path("data/eval_ola"))
    ap.add_argument("--out", type=Path, default=Path("out/anotar_ola"))
    args = ap.parse_args()
    conjunto = json.loads(args.conjunto.read_text(encoding="utf-8"))
    frames = extract(conjunto, args.datos)
    cards = []
    for fr in frames:
        img = cv2.imread(fr["png"])
        if img is None:
            raise FileNotFoundError(fr["png"])
        s = SHOW_W / fr["w"]
        small = cv2.resize(
            img,
            (SHOW_W, round(fr["h"] * s)),
            interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC,
        )
        _ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
        cards.append(
            {
                "clip": fr["clip"],
                "frame": fr["frame"],
                "scale": s,
                "src": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode(),
            }
        )
    args.out.mkdir(parents=True, exist_ok=True)
    page = PAGE.replace("{{DATA}}", json.dumps(cards)).replace("{{N}}", str(len(cards)))
    (args.out / "index.html").write_text(page, encoding="utf-8")
    print(f"{len(cards)} frames: {args.out / 'index.html'}")
    return 0


PAGE = """<!doctype html><html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Anotar la ola</title>
<style>
body{font:15px system-ui,sans-serif;margin:0;background:#f6f6f4;color:#222}
header{position:sticky;top:0;z-index:2;background:#fff;border-bottom:1px solid #ddd;padding:8px 16px;display:flex;gap:8px;flex-wrap:wrap;align-items:center}
main{max-width:960px;margin:0 auto;padding:0 12px 40px}
.intro,.card{background:#fff;border:1px solid #e3e3e3;border-radius:8px;padding:10px 12px;margin:12px 0}
.wrap{position:relative;width:100%}
.wrap img{width:100%;display:block;border-radius:4px;user-select:none;-webkit-user-drag:none}
canvas{position:absolute;left:0;top:0;width:100%;height:100%;cursor:crosshair}
.bar{display:flex;gap:6px;flex-wrap:wrap;margin:8px 0 2px;align-items:center}
button{border:1px solid #bbb;background:#fff;border-radius:6px;padding:5px 10px;cursor:pointer;font:inherit}
button.cara.on{background:#1f6fd1;border-color:#1f6fd1;color:#fff}button.espuma.on{background:#c0249a;border-color:#c0249a;color:#fff}
button.ns.on{background:#666;color:#fff}.st{color:#555;font-size:13px}h2{font-size:16px;margin:18px 0 0}
</style>
<header><b>Anotar la ola</b> Anotador: <input id="who" size="12" placeholder="tu nombre">
<button id="dl">Descargar JSON</button><span id="n" class="st"></span></header>
<main>
<div class="intro"><b>Qué hacer</b> ({{N}} fotogramas)
<p><b>Solo la ola que surfea</b> el surfista:</p>
<ul><li><b>Cara</b> (azul): su cara, el agua sin romper entre su cresta y su base.</li>
<li><b>Espuma</b> (morado): su espuma y su labio rompiendo (también la espuma que cae por su cara).</li>
<li>Lo que no marques es <b>resto</b>: cielo, mar plano y <b>las otras olas, también su espuma</b> (la ola de detrás, la ola rota de delante).</li>
<li><b>El spray del surfista</b> (el agua que levanta con la tabla): como si no estuviera. Sobre la cara, márcalo como cara; por encima de la cresta, no lo marques. Solo si se confunde con el labio rompiendo, como espuma.</li></ul>
Elige la clase y haz clic alrededor de la zona; <b>Cerrar</b> (o clic sobre el primer punto) termina
el polígono. Puedes hacer varios polígonos por clase. Basta con 8-15 puntos por polígono.
Al final, <b>Descargar JSON</b>. Se guarda en este navegador.</div>
<div id="cards"></div></main>
<script>
const CARDS = {{DATA}};
const KEY = "surfread_anotar_ola_v1";
let st = {};
try { st = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { st = {}; }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) {} count(); };
function count() {
  let n = 0; for (const v of Object.values(st)) if ((v.polys || []).length || v.no_se_ve) n++;
  document.getElementById("n").textContent = n + " / " + CARDS.length + " fotogramas hechos";
}
const COL = {cara: [31, 111, 209], espuma: [192, 36, 154]};
const root = document.getElementById("cards");
let lastClip = "";
for (const card of CARDS) {
  if (card.clip !== lastClip) { const h = document.createElement("h2"); h.textContent = card.clip; root.append(h); lastClip = card.clip; }
  const id = card.clip + "|" + card.frame;
  const s = st[id] = st[id] || {polys: [], cur: [], no_se_ve: false};
  s.scale = card.scale;
  const el = document.createElement("div"); el.className = "card";
  el.innerHTML = `<div class="bar"><b>#${card.frame}</b>
    <button class="cara on">Cara</button><button class="espuma">Espuma</button>
    <button class="close">Cerrar</button><button class="undo">Deshacer punto</button>
    <button class="dellast">Borrar último polígono</button><button class="clear">Borrar todo</button>
    <button class="ns">No se ve</button><span class="st"></span></div>
    <div class="wrap"><img><canvas></canvas></div>`;
  root.append(el);
  const img = el.querySelector("img"), cv = el.querySelector("canvas"), stx = el.querySelector(".st");
  let cls = "cara";
  const draw = () => {
    if (!img.naturalWidth) return;
    cv.width = img.naturalWidth; cv.height = img.naturalHeight;
    const g = cv.getContext("2d"); g.clearRect(0, 0, cv.width, cv.height);
    for (const p of s.polys) {
      const c = COL[p.clase]; g.fillStyle = `rgba(${c},0.35)`; g.strokeStyle = `rgb(${c})`; g.lineWidth = 2;
      g.beginPath(); p.pts.forEach((q, i) => i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1])); g.closePath(); g.fill(); g.stroke();
    }
    if (s.cur.length) {
      const c = COL[cls]; g.strokeStyle = `rgb(${c})`; g.fillStyle = `rgb(${c})`; g.lineWidth = 2;
      g.beginPath(); s.cur.forEach((q, i) => i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1])); g.stroke();
      for (const q of s.cur) { g.beginPath(); g.arc(q[0], q[1], 4, 0, 7); g.fill(); }
    }
    const nc = s.polys.filter(p => p.clase === "cara").length, ne = s.polys.length - nc;
    stx.textContent = s.no_se_ve ? "no se ve" : `cara ${nc} · espuma ${ne}` + (s.cur.length ? ` · en curso ${s.cur.length} puntos` : "");
    el.querySelector(".ns").classList.toggle("on", s.no_se_ve);
  };
  img.onload = draw; img.src = card.src; if (img.complete) draw();
  const close = () => { if (s.cur.length >= 3) s.polys.push({clase: cls, pts: s.cur}); s.cur = []; save(); draw(); };
  cv.addEventListener("click", e => {
    const r = cv.getBoundingClientRect();
    if (!cv.width || !r.width) return;
    const x = (e.clientX - r.left) * cv.width / r.width, y = (e.clientY - r.top) * cv.height / r.height;
    if (s.cur.length >= 3 && Math.hypot(x - s.cur[0][0], y - s.cur[0][1]) < cv.width * 0.02) return close();
    s.cur.push([Math.round(x), Math.round(y)]); s.no_se_ve = false; save(); draw();
  });
  const setCls = c => { if (s.cur.length) close(); cls = c;
    el.querySelector(".cara").classList.toggle("on", c === "cara"); el.querySelector(".espuma").classList.toggle("on", c === "espuma"); };
  el.querySelector(".cara").onclick = () => setCls("cara");
  el.querySelector(".espuma").onclick = () => setCls("espuma");
  el.querySelector(".close").onclick = close;
  el.querySelector(".undo").onclick = () => { s.cur.pop(); save(); draw(); };
  el.querySelector(".dellast").onclick = () => { s.polys.pop(); save(); draw(); };
  el.querySelector(".clear").onclick = () => { s.polys = []; s.cur = []; s.no_se_ve = false; save(); draw(); };
  el.querySelector(".ns").onclick = () => { s.no_se_ve = !s.no_se_ve; save(); draw(); };
}
const who = document.getElementById("who");
try { who.value = localStorage.getItem(KEY + "_who") || ""; } catch (e) {}
who.oninput = () => { try { localStorage.setItem(KEY + "_who", who.value); } catch (e) {} };
document.getElementById("dl").onclick = () => {
  const w = (who.value.trim() || "anonimo").replace(/[^\\w-]/g, "_");
  const out = {anotador: w, anotaciones: []};
  for (const c of CARDS) {
    const s = st[c.clip + "|" + c.frame]; if (!s) continue;
    const polys = s.polys.map(p => ({clase: p.clase, puntos: p.pts.map(q => [Math.round(q[0] / c.scale), Math.round(q[1] / c.scale)])}));
    if (polys.length || s.no_se_ve) out.anotaciones.push({clip: c.clip, frame: c.frame, no_se_ve: !!s.no_se_ve, poligonos: polys});
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: "application/json"}));
  a.download = "anotacion_ola_" + w + ".json"; a.click();
};
count();
</script></html>
"""

if __name__ == "__main__":
    raise SystemExit(main())
