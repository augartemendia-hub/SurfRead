# ruff: noqa: E501  (the embedded page is one long template)
"""Local page for coaches to judge SurfRead's explanations segment by segment (reviewers R1, R3).

    uv run python scripts/pagina_explicaciones.py --build
    python3 scripts/pagina_explicaciones.py --serve --anotador fran     # http://127.0.0.1:8769

``--build`` picks a stratified sample of SurfRead segments on the 22 own rides (frozen rules,
``out/propios/<ride>/maneuvers.json``; seed 0, at most ``PER_LABEL`` per label), cuts frames from
0.5 s before to 0.5 s after each segment (``out/explicaciones/frames/s_NN/``) and writes the page
with SurfRead's label and its reasons rendered in Spanish. For each segment the coach says
(1) whether the label is right (or which manoeuvre it is, or that it is none), (2) whether the
reason describes what happens in the video, and (3) whether the reason helps to tell if the label
is right. Answers are saved as they go to ``data/explicaciones/explicaciones_<anotador>.json``;
``--resumen`` prints the shares. Own, consented footage; nothing leaves the computer. No API calls.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out/explicaciones"
SAVE = ROOT / "data/explicaciones"
PORT = 8769
STEM = "explicaciones"
PER_LABEL = {
    "bottom_turn": 8,
    "top_turn": 8,
    "snap": 8,
    "turn": 6,
    "cutback": 5,
    "aerial": 4,
    "take_off": 2,
    "carve": 1,
}
NOMBRE = {
    "take_off": "Take-off", "bottom_turn": "Bottom turn", "top_turn": "Top turn", "snap": "Snap",
    "cutback": "Cutback", "carve": "Carve", "aerial": "Aéreo", "turn": "Giro de enlace",
}  # fmt: skip
OTRAS = [
    "take_off",
    "bottom_turn",
    "top_turn",
    "snap",
    "re_entry",
    "cutback",
    "roundhouse_cutback",
    "carve",
    "floater",
    "aerial",
    "giro",
    "otra",
]
N = r"(-?\d+(?:\.\d+)?)"
# SurfRead's reason templates (src/surfread/maneuvers/rules.py) in Spanish.
ES = [
    (rf"feet {N} body heights above the lip \(≥ {N}\)", "los pies {0} alturas de cuerpo por encima del labio (≥ {1})"),
    (rf"feet {N} of the face above the crest \(≥ {N}\)", "los pies {0} de la altura de la cara por encima de la cresta (≥ {1})"),
    (rf"lowest point at {N} of the face below the crest \(≥ {N}\), heading turns from down to up", "punto más bajo a {0} de la cara por debajo de la cresta (≥ {1}) y la dirección pasa de bajar a subir"),
    (rf"open face: long \({N} s ≥ {N}\) wide turn of {N}° with a gentle rate \({N}°/s ≤ {N}\)", "cara abierta: giro largo ({0} s ≥ {1}) y amplio, de {2}°, sin brusquedad ({3}°/s ≤ {4})"),
    (rf"up→down reversal at {N} of the face below the crest \(> {N}\): not in the upper part of the wave", "cambio de subir a bajar a {0} de la cara bajo la cresta (> {1}): no está en la parte alta de la ola"),
    (rf"layback: torso laid back against the travel \({N} ≥ {N}\)", "layback: el tronco se echa hacia atrás contra la marcha ({0} ≥ {1})"),
    (rf"travels back towards the breaking section for {N} s \(≥ {N}\) on the open shoulder \(foam {N}\)", "vuelve hacia la zona que rompe durante {0} s (≥ {1}) por el hombro abierto (espuma {2})"),
    (rf"turns at the top and keeps travelling back towards the breaking section for {N} s \(≥ {N}\)", "gira arriba y sigue volviendo hacia la zona que rompe durante {0} s (≥ {1})"),
    (rf"stops for {N} s while turning \(≥ {N} s\): the tail slides out", "se frena {0} s en el giro (≥ {1} s): la cola derrapa"),
    (rf"turns back down high on the wave \({N} below the lip\)", "vuelve a bajar desde arriba de la ola ({0} por debajo del labio)"),
    (rf"starts lying for {N} s \(box width/height ≥ {N}, or flat torso\) and stands up at {N} s \(held ≥ {N} s\)", "empieza tumbado {0} s (caja ancho/alto ≥ {1}, o tronco horizontal) y se pone de pie a los {2} s (mantenido ≥ {3} s)"),
    (rf"stops only {N} s \(< {N} s\): continuous arc, top turn", "solo se frena {0} s (< {1} s): arco continuo, top turn"),
    (rf"ambiguous between aerial / re_entry: feet {N} body heights above the lip, within {N} of the aerial threshold \({N}\): the board may or may not leave the water", "dudoso entre aéreo y re-entry: los pies {0} alturas de cuerpo sobre el labio, a {1} del umbral del aéreo ({2}): la tabla puede salir o no del agua"),
    (rf"ambiguous between carve / cutback: wide turn that travels back only {N} s \(cutback needs {N} s\)", "dudoso entre carve y cutback: giro amplio que vuelve solo {0} s (el cutback necesita {1} s)"),
    (rf"down→up reversal at only {N} of the face below the crest \(< {N}\): not in the lower part of the wave", "cambio de bajar a subir a solo {0} de la cara bajo la cresta (< {1}): no está en la parte baja de la ola"),
    (rf"down→up reversal but only {N} below the lip \(< {N}\): not at the base of the wave", "cambio de bajar a subir pero solo {0} por debajo del labio (< {1}): no está en la base de la ola"),
    (rf"looks above the lip, but there is no unbroken wave face around the surfer \(face {N} < {N}\): riding in whitewater, lip not reliable", "parece estar sobre el labio, pero no hay cara de ola sin romper alrededor (cara {0} < {1}): va por la espuma y el labio no es fiable"),
    (r"mid-face: not a long, wide carve either", "a media cara: tampoco es un carve largo y amplio"),
    (r"open face: not a long, wide carve either", "cara abierta: tampoco es un carve largo y amplio"),
]  # fmt: skip


def en_espanol(reason: str) -> str:
    for pat, tpl in ES:
        m = re.fullmatch(pat, reason.strip())
        if m:
            return tpl.format(*(g.replace(".", ",") for g in m.groups()))
    return reason  # untranslated template: shown as is


def build(fps: float, size: int, seed: int) -> int:
    import numpy as np

    sys.path.insert(0, str(ROOT / "scripts"))
    import cv2

    rides = [
        Path(c["video"])
        for c in json.loads((ROOT / "eval/conjunto_propios.json").read_text(encoding="utf-8"))[
            "clips"
        ]
    ]
    pool: dict[str, list[dict]] = {}
    for v in rides:
        f = ROOT / "out/propios" / v.stem / "maneuvers.json"
        if not f.exists():
            continue
        for m in json.loads(f.read_text(encoding="utf-8"))["maneuvers"]:
            if m["label"] in PER_LABEL and m.get("rule_reasons"):
                pool.setdefault(m["label"], []).append({"video": str(v), "ride": v.stem, **m})
    rng = np.random.default_rng(seed)
    chosen = []
    for lab, k in PER_LABEL.items():
        c = pool.get(lab, [])
        chosen += [c[i] for i in sorted(rng.choice(len(c), min(k, len(c)), replace=False))]
    order = rng.permutation(len(chosen))
    segs = []
    for n, i in enumerate(order, start=1):
        m = chosen[i]
        sid = f"s_{n:02d}"
        cap = cv2.VideoCapture(str(ROOT / m["video"]))
        src = cap.get(cv2.CAP_PROP_FPS) or 30.0
        t0 = max(0.0, m["start_frame"] / src - 0.5)
        t1 = m["end_frame"] / src + 0.5
        dst = OUT / "frames" / sid
        dst.mkdir(parents=True, exist_ok=True)
        k, t = 0, t0
        while t <= t1:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, img = cap.read()
            if not ok:
                break
            h, w = img.shape[:2]
            s = size / max(h, w)
            cv2.imwrite(
                str(dst / f"{k:05d}.jpg"),
                cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 82],
            )
            k += 1
            t = t0 + k / fps
        cap.release()
        segs.append({
            "id": sid, "n": k, "ride": m["ride"], "label": m["label"], "nombre": NOMBRE[m["label"]],
            "t_ini": round(m["start_frame"] / src, 2), "t_fin": round(m["end_frame"] / src, 2),
            "seg_ini": round(m["start_frame"] / src - t0, 2), "seg_fin": round(m["end_frame"] / src - t0, 2),
            "razones": [en_espanol(r) for r in m["rule_reasons"]],
        })  # fmt: skip
        print(sid, m["label"], k, "frames", flush=True)
    data = {"fps": fps, "segs": segs, "otras": OTRAS}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "segmentos.json").write_text(
        json.dumps(segs, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (OUT / "index.html").write_text(
        PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False)), encoding="utf-8"
    )
    print(OUT / "index.html", Counter(s["label"] for s in segs))
    return 0


def resumen() -> int:
    segs = {s["id"]: s for s in json.loads((OUT / "segmentos.json").read_text(encoding="utf-8"))}
    for f in sorted(SAVE.glob(f"{STEM}_*.json")):
        st = json.loads(f.read_text(encoding="utf-8"))
        r = st.get("respuestas", {})
        n = len(r)
        if not n:
            continue
        ok = sum(v.get("etiqueta") == "si" for v in r.values())
        desc = Counter(v.get("razon") for v in r.values())
        ayuda = Counter(v.get("ayuda") for v in r.values())
        wrong = [k for k, v in r.items() if v.get("etiqueta") != "si"]
        ayuda_wrong = Counter(r[k].get("ayuda") for k in wrong)
        print(
            f"{f.stem}: {n} segments; label right {ok} ({100 * ok / n:.0f} %); reason describes the video: {dict(desc)}; helps to judge: {dict(ayuda)}; on wrong labels: {dict(ayuda_wrong)}"
        )
        by = Counter(
            (segs[k]["label"], v.get("etiqueta") == "si") for k, v in r.items() if k in segs
        )
        print(
            "  by label (right / total):",
            {lab: f"{by[(lab, True)]}/{by[(lab, True)] + by[(lab, False)]}" for lab in PER_LABEL},
        )
    return 0


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a: object, **k: object) -> None:
        super().__init__(*a, directory=str(OUT), **k)  # type: ignore[arg-type]

    def log_message(self, *a: object) -> None:  # quiet
        pass

    def do_GET(self) -> None:
        if self.path == "/estado":
            p = SAVE / f"{STEM}.json"
            body = p.read_bytes() if p.exists() else b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def do_POST(self) -> None:
        if self.path != "/guardar" or self.headers.get("Origin", "").split("//")[-1] not in (
            "",
            f"127.0.0.1:{PORT}",
            f"localhost:{PORT}",
        ):
            self.send_error(403)
            return
        n = int(self.headers.get("Content-Length", 0))
        state = json.loads(self.rfile.read(n))
        SAVE.mkdir(parents=True, exist_ok=True)
        tmp = SAVE / f"{STEM}.json.tmp"
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(SAVE / f"{STEM}.json")
        self.send_response(204)
        self.end_headers()


def main(argv: list[str] | None = None) -> int:
    global STEM
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--resumen", action="store_true")
    ap.add_argument("--anotador", default="")
    ap.add_argument("--fps", type=float, default=12.0)
    ap.add_argument("--size", type=int, default=1100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.build:
        return build(args.fps, args.size, args.seed)
    if args.resumen:
        return resumen()
    if args.serve:
        if not args.anotador:
            ap.error("--anotador is needed with --serve")
        STEM = f"explicaciones_{args.anotador.lower()}"
        print(f"http://127.0.0.1:{PORT}", flush=True)
        ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
    return 0


PAGE = r"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>¿Acierta SurfRead y por qué? · juicio de explicaciones</title>
<style>
:root{--bg:#f4f6f8;--fg:#17202a;--muted:#5d6a76;--line:#d6dce2;--acc:#0b72c8;--acc2:#e8f2fb;--ok:#1a8a4a;--warn:#c07a00;--card:#fff;--bad:#c0392b}
*{box-sizing:border-box}body{margin:0;font:15px/1.45 system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--fg)}
header{display:flex;align-items:center;gap:14px;padding:10px 18px;background:var(--card);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:5}
header h1{font-size:16px;margin:0}#prog{flex:1;height:8px;background:var(--acc2);border-radius:4px;overflow:hidden}#prog div{height:100%;background:var(--ok)}
#saved{font-size:12px;color:var(--muted)}.wrap{max-width:1400px;margin:0 auto;padding:16px 18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}.intro{max-width:760px;margin:30px auto}
button{font:inherit;cursor:pointer}.btn{padding:9px 16px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--fg)}
.btn.p{background:var(--acc);border-color:var(--acc);color:#fff;font-weight:600}.btn.big{padding:12px 22px;font-size:16px}.btn:disabled{opacity:.4}
#g{display:grid;grid-template-columns:minmax(0,1fr) 420px;gap:14px}@media (max-width:1100px){#g{grid-template-columns:1fr}}
#imgbox{position:relative;background:#000;border-radius:8px;display:flex;justify-content:center;align-items:center;height:58vh;overflow:hidden}
#img{max-width:100%;max-height:100%;transition:transform .15s;cursor:zoom-in}#tbig{position:absolute;left:10px;top:8px;color:#fff;font:600 18px ui-monospace,monospace;text-shadow:0 1px 3px #000}
#badge{position:absolute;right:10px;top:8px;padding:4px 10px;border-radius:14px;background:var(--warn);color:#fff;font-weight:600;display:none}
#tl{position:relative;height:22px;background:var(--acc2);border-radius:6px;cursor:pointer;margin-top:8px}#tl .seg{position:absolute;top:3px;bottom:3px;background:var(--warn);opacity:.6;border-radius:4px}
#tl .head{position:absolute;top:0;bottom:0;width:2px;background:var(--bad)}
.ctrl{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin-top:8px}.sp{flex:1}
.lab{font-size:22px;font-weight:700;margin:2px 0 8px}.why{background:var(--acc2);border-radius:8px;padding:10px 12px;margin-bottom:12px}.why li{margin:3px 0}
.q{margin:12px 0}.q>label{display:block;font-weight:600;margin-bottom:6px}.chips{display:flex;gap:6px;flex-wrap:wrap}
.chips button{padding:7px 12px;border:1px solid var(--line);border-radius:16px;background:var(--card);color:var(--fg)}.chips button.on{background:var(--acc);border-color:var(--acc);color:#fff}
select,input[type=text]{font:inherit;padding:7px;border:1px solid var(--line);border-radius:8px;width:100%}.hint{font-size:12px;color:var(--muted)}.err{color:var(--bad);min-height:18px;font-size:13px}
</style></head><body>
<header><h1>🏄 ¿Acierta SurfRead y por qué?</h1><div id="prog"><div></div></div><span id="n"></span><span id="saved"></span></header>
<div class="wrap" id="app"></div>
<script>
const D = __DATA__, FPS = D.fps, $ = s => document.querySelector(s);
const NOM = {take_off:"Take-off",bottom_turn:"Bottom turn",top_turn:"Top turn",snap:"Snap",re_entry:"Re-entry",cutback:"Cutback",roundhouse_cutback:"Roundhouse",carve:"Carve",floater:"Floater",aerial:"Aéreo",giro:"Giro de enlace",otra:"Otra"};
let S = {nombre:"", respuestas:{}}, i = -1, f = 0, timer = null, saveT = null;
function save(){ clearTimeout(saveT); $("#saved").textContent = "guardando…"; saveT = setTimeout(() => fetch("/guardar",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(S)}).then(r => $("#saved").textContent = r.ok ? "✓ guardado" : "⚠ no se pudo guardar").catch(() => $("#saved").textContent = "⚠ no se pudo guardar"), 300); }
const done = () => Object.values(S.respuestas).filter(r => r.etiqueta && r.razon && r.ayuda).length;
function prog(){ $("#prog div").style.width = (100*done()/D.segs.length)+"%"; $("#n").textContent = done()+" / "+D.segs.length; }
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
function intro(){ $("#app").innerHTML = `<div class="card intro"><h2>Última ayuda: ¿acierta el programa y se entiende por qué? 🙌</h2>
<p>Vas a ver <b>${D.segs.length} trozos cortos</b> de olas. En cada uno, SurfRead dice qué maniobra cree que es y <b>por qué</b> (la razón, con lo que ha medido). Responde tres preguntas:</p>
<ol><li>¿La maniobra es la que dice? Si no, ¿cuál es?</li><li>¿La razón describe bien lo que pasa en el vídeo?</li><li>¿La razón te ayuda a saber si el programa acierta o se equivoca?</li></ol>
<p>El tramo naranja de la barra es lo que el programa marca como maniobra. Unos 20-30 minutos. Se guarda solo; puedes parar y seguir.</p>
<p class="hint">Las cifras de la razón: la altura en la ola va de 0 (cresta) a 1 (base); «alturas de cuerpo» es la altura del surfista en la imagen.</p>
<label>Tu nombre <input id="nom" type="text" value="${esc(S.nombre)}"></label><div class="err" id="e"></div>
<button class="btn p big" id="go">Empezar →</button></div>`;
  $("#go").onclick = () => { const n = $("#nom").value.trim(); if (!n) { $("#e").textContent = "Escribe tu nombre."; return; } S.nombre = n; save();
    const k = D.segs.findIndex(s => { const r = S.respuestas[s.id] || {}; return !(r.etiqueta && r.razon && r.ayuda); }); show(k < 0 ? D.segs.length-1 : k); }; }
function src(){ return `frames/${D.segs[i].id}/${String(f).padStart(5,"0")}.jpg`; }
function draw(){ const s = D.segs[i]; f = Math.max(0, Math.min(s.n-1, f)); $("#img").src = src(); const t = f/FPS; $("#tbig").textContent = (s.t_ini - s.seg_ini + t).toFixed(1).replace(".",",")+" s";
  $("#badge").style.display = t >= s.seg_ini && t <= s.seg_fin ? "block" : "none"; $("#tl .head").style.left = (100*f/s.n)+"%";
  for (let k = 1; k < 6; k++) if (f+k < s.n) (new Image()).src = `frames/${s.id}/${String(f+k).padStart(5,"0")}.jpg`; }
function stop(){ clearInterval(timer); timer = null; const b = $("#play"); if (b) b.textContent = "▶ Reproducir"; }
function play(){ if (timer) return stop(); $("#play").textContent = "⏸ Pausa"; timer = setInterval(() => { if (f >= D.segs[i].n-1) { f = 0; } else f++; draw(); }, 1000/FPS/parseFloat($("#vel").value)); }
function show(k){ stop(); i = k; f = 0; const s = D.segs[i], r = S.respuestas[s.id] = S.respuestas[s.id] || {};
  $("#app").innerHTML = `<div id="g"><div class="card"><div class="ctrl" style="margin:0 0 8px"><b>Trozo ${i+1} de ${D.segs.length}</b><span class="sp"></span><span class="hint">clic en la imagen: zoom · <kbd>espacio</kbd> reproducir · <kbd>←</kbd><kbd>→</kbd> fotograma</span></div>
<div id="imgbox"><img id="img"><div id="tbig"></div><div id="badge">maniobra</div></div>
<div id="tl"><div class="seg" style="left:${100*s.seg_ini/(s.n/FPS)}%;width:${100*(s.seg_fin-s.seg_ini)/(s.n/FPS)}%"></div><div class="head"></div></div>
<div class="ctrl"><button class="btn" id="bf">◀</button><button class="btn p" id="play">▶ Reproducir</button><button class="btn" id="ff">▶</button><span class="sp"></span><label class="hint">Velocidad <select id="vel" style="width:auto"><option value="0.25">¼</option><option value="0.5" selected>½</option><option value="1">normal</option></select></label></div></div>
<div class="card"><div class="hint">SurfRead dice:</div><div class="lab">${s.nombre}</div><div class="hint">porque…</div><ul class="why">${s.razones.map(x => `<li>${esc(x)}</li>`).join("")}</ul>
<div class="q"><label>1. ¿Es ${s.nombre}?</label><div class="chips" data-k="etiqueta"><button data-v="si">Sí</button><button data-v="otra">No, es otra</button><button data-v="ninguna">No es una maniobra</button></div>
<div id="cual" style="margin-top:6px;display:none"><select id="otra"><option value="">¿Cuál?</option>${D.otras.map(o => `<option value="${o}">${NOM[o]}</option>`).join("")}</select></div></div>
<div class="q"><label>2. ¿La razón describe bien lo que pasa en el vídeo?</label><div class="chips" data-k="razon"><button data-v="si">Sí</button><button data-v="en_parte">En parte</button><button data-v="no">No</button></div></div>
<div class="q"><label>3. ¿La razón te ayuda a saber si el programa acierta o se equivoca?</label><div class="chips" data-k="ayuda"><button data-v="si">Sí</button><button data-v="no">No</button></div></div>
<div class="q"><label style="font-weight:400">Comentario (opcional)</label><input type="text" id="nota" value="${esc(r.nota)}"></div>
<div class="err" id="e"></div><div class="ctrl"><button class="btn" id="prev">← Anterior</button><span class="sp"></span><button class="btn p big" id="next">${i === D.segs.length-1 ? "Terminar ✓" : "Siguiente →"}</button></div></div></div>`;
  document.querySelectorAll(".chips").forEach(ch => { ch.querySelectorAll("button").forEach(b => b.classList.toggle("on", r[ch.dataset.k] === b.dataset.v));
    ch.onclick = e => { const b = e.target.closest("button"); if (!b) return; r[ch.dataset.k] = b.dataset.v; ch.querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b)); $("#cual").style.display = r.etiqueta === "otra" ? "" : "none"; save(); prog(); }; });
  $("#cual").style.display = r.etiqueta === "otra" ? "" : "none"; $("#otra").value = r.otra || ""; $("#otra").onchange = e => { r.otra = e.target.value; save(); };
  $("#nota").oninput = e => { r.nota = e.target.value; save(); };
  $("#img").onclick = e => { const im = $("#img"), rc = im.getBoundingClientRect(); if (im.style.transform && im.style.transform !== "scale(1)") { im.style.transform = "scale(1)"; return; } im.style.transformOrigin = `${100*(e.clientX-rc.left)/rc.width}% ${100*(e.clientY-rc.top)/rc.height}%`; im.style.transform = "scale(3)"; };
  $("#tl").onclick = e => { const rc = $("#tl").getBoundingClientRect(); stop(); f = Math.round((e.clientX-rc.left)/rc.width*s.n); draw(); };
  $("#play").onclick = play; $("#bf").onclick = () => { stop(); f--; draw(); }; $("#ff").onclick = () => { stop(); f++; draw(); };
  $("#prev").disabled = i === 0; $("#prev").onclick = () => show(i-1);
  $("#next").onclick = () => { if (!(r.etiqueta && r.razon && r.ayuda)) { $("#e").textContent = "Responde las tres preguntas."; return; } if (r.etiqueta === "otra" && !r.otra) { $("#e").textContent = "Elige cuál es la maniobra."; return; }
    if (i < D.segs.length-1) show(i+1); else fin(); };
  prog(); draw(); play(); }
function fin(){ stop(); S.fin = new Date().toISOString(); save(); $("#app").innerHTML = `<div class="card intro" style="text-align:center"><h2>¡Terminado! Muchas gracias 🤙</h2><p>Has revisado ${done()} trozos. Todo está guardado.</p></div>`; }
document.addEventListener("keydown", e => { if (i < 0 || e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (e.key === " ") { e.preventDefault(); play(); } else if (e.key === "ArrowLeft") { stop(); f--; draw(); } else if (e.key === "ArrowRight") { stop(); f++; draw(); } });
fetch("/estado").then(r => r.json()).then(st => { if (st && st.respuestas) S = Object.assign(S, st); }).catch(() => {}).finally(() => { intro(); prog(); });
</script></body></html>
"""

if __name__ == "__main__":
    raise SystemExit(main())
