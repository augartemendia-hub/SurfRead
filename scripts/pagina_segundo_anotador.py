# ruff: noqa: E501, RUF001  (the embedded page is one long template with UI symbols)
"""Local, step-by-step page for the second coach: annotate the 12 rides blind, then judge the
definitions in plain words. Everything is saved on this computer as it goes.

    uv run python scripts/pagina_segundo_anotador.py --build     # frames + page (once)
    python3 scripts/pagina_segundo_anotador.py --serve           # http://127.0.0.1:8767

    # test of the frozen rules on new footage (data/propios/nuevos/), one coach at a time:
    uv run python scripts/pagina_segundo_anotador.py --conjunto nuevos --build
    python3 scripts/pagina_segundo_anotador.py --conjunto nuevos --anotador fran --serve

``--build`` samples ``data/segundo_anotador/para_enviar/videos/ola_NN.mp4`` at ``--fps`` into
JPEG frames under ``out/segundo_anotador/frames/ola_NN/`` (some of the videos are MPEG-4 part 2,
which browsers cannot play) and writes ``out/segundo_anotador/index.html``. ``--serve`` (standard
library only) serves that folder and saves every change the page posts to
``data/segundo_anotador/segundo_anotador.json`` and ``segundo_anotador.csv`` (the columns of the
Excel sheet, read by ``eval/acuerdo_anotadores.py --segundo``). Blind: the page shows no SurfRead
output and no other annotation; the definitions sheet opens only after the 12 rides are done, so
it cannot steer the labels. With ``--conjunto nuevos`` the videos of ``data/propios/nuevos/`` are
shown as ``nueva_NN`` (map in ``data/nuevos_anotacion/mapa_videos.csv``), without the definitions
sheet, and each coach's work goes to ``data/nuevos_anotacion/nuevos_<anotador>.json/.csv``.
Own, consented footage; nothing leaves the computer. No API calls.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = ROOT / "data/segundo_anotador/para_enviar/videos"
OUT = ROOT / "out/segundo_anotador"
SAVE = ROOT / "data/segundo_anotador"
PORT = 8767
STEM = "segundo_anotador"
SOLO: set[str] = set()
NUEVOS = False

# Same names and definitions as the Excel sheet (scripts/hoja_segundo_anotador.py).
MANIOBRAS = [
    ("take_off", "Take-off", "De tumbado a de pie, al principio de la ola."),
    ("bottom_turn", "Bottom turn", "Baja a la base de la ola y gira hacia arriba."),
    ("top_turn", "Top turn", "Arriba, giro amplio y fluido sobre el canto, SIN spray."),
    ("snap", "Snap", "Arriba, giro muy cerrado y brusco: la cola derrapa y suelta SPRAY. Sin spray no hay snap."),
    ("re_entry", "Re-entry", "Sube casi vertical hasta el labio (o encima) y vuelve a entrar bajando con él."),
    ("closeout_re_entry", "Closeout re-entry", "Re-entry contra una sección que se cierra de golpe, al final de la ola."),
    ("cutback", "Cutback", "Giro amplio de unos 180° hacia la espuma, que invierte la dirección."),
    ("roundhouse_cutback", "Roundhouse", "Cutback que llega a la espuma, rebota y vuelve a girar (un ocho)."),
    ("floater", "Floater", "Sube encima de la parte que rompe, avanza por encima y baja con ella."),
    ("aerial", "Aéreo", "La tabla sale por encima de la cresta, en el aire, y aterriza."),
    ("giro", "Giro de enlace", "Giro de enlace normal que no es ninguno de los anteriores."),
    ("otra", "Otra", "Algo que no encaja: explícalo en la nota."),
]  # fmt: skip
ARRIBA = {"top_turn", "snap", "re_entry", "closeout_re_entry"}

# How SurfRead decides, in words (paper, Table "Measurable criteria" and appendix A), no numbers.
DEFINICIONES = [
    ("familias", "Familias", "Top turn, snap y re-entry son variantes de un mismo tipo de maniobra: «giro arriba». Cutback, roundhouse y carve son variantes de «cutback»."),
    ("bottom", "Bottom turn", "Un bottom turn es el giro de abajo hacia arriba que se hace en la mitad baja de la pared."),
    ("top", "Giro arriba", "Un giro arriba es el giro de arriba hacia abajo que se hace en el tercio alto de la pared, cerca de la cresta."),
    ("snap", "Snap", "Lo que separa un snap de un top turn es que en el snap el surfista casi se para un instante en el giro (la cola derrapa); en el top turn el arco es continuo."),
    ("spray", "Spray", "El spray ayuda, pero no basta: también hay top turns que sueltan algo de spray."),
    ("cutback", "Cutback", "Un cutback es un giro arriba seguido de un tramo (más de medio segundo) en el que el surfista viaja de vuelta hacia la espuma."),
    ("roundhouse", "Roundhouse", "Un roundhouse es un cutback que llega a la espuma y rebota para seguir con la ola en un segundo o menos."),
    ("aereo", "Aéreo", "Hay aéreo cuando los pies del surfista quedan por encima de la cresta, aunque sea un instante."),
    ("floater", "Floater", "Un floater es avanzar por encima del labio o de la espuma, a lo largo de la ola, un rato (no solo tocarlo)."),
    ("takeoff", "Take-off", "El take-off es el paso de tumbado a de pie al principio de la ola."),
    ("bombeo", "Bombeo", "Bombear (subir y bajar para coger velocidad) no es una maniobra y no se cuenta."),
]  # fmt: skip


def build(fps: float, size: int) -> int:
    sys.path.insert(0, str(ROOT / "scripts"))
    from anotar_maniobras import extract

    clips = []
    if NUEVOS:
        vids = sorted(p for p in VIDEOS.iterdir() if p.suffix.lower() in (".mov", ".mp4", ".m4v"))
        pairs = [(f"nueva_{i:02d}", v) for i, v in enumerate(vids, start=1)]
        SAVE.mkdir(parents=True, exist_ok=True)
        with (SAVE / "mapa_videos.csv").open("w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["ola", "original"])
            wr.writerows([(k, v.name) for k, v in pairs])
        if SOLO:  # only these clips on the page (same names as the full set)
            pairs = [(k, v) for k, v in pairs if k in SOLO]
    else:
        pairs = [(v.stem, v) for v in sorted(VIDEOS.glob("ola_*.mp4"))]
    for cid, v in pairs:
        n = extract(v, OUT / "frames" / cid, fps, size)
        clips.append({"id": cid, "n": n})
        print(cid, n, "frames", flush=True)
    data = {
        "fps": fps,
        "clips": clips,
        "maniobras": [{"k": k, "n": n, "d": d} for k, n, d in MANIOBRAS],
        "arriba": sorted(ARRIBA),
        "definiciones": [] if NUEVOS else [{"k": k, "n": n, "d": d} for k, n, d in DEFINICIONES],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.html").write_text(
        PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False)), encoding="utf-8"
    )
    print(OUT / "index.html")
    return 0


def write_csv(state: dict) -> None:
    rows = []
    for ola, anns in sorted(state.get("anotaciones", {}).items()):
        for i, a in enumerate(sorted(anns, key=lambda a: float(a.get("ini", 0))), start=1):
            rows.append({
                "Ola": ola, "N.º": i, "Maniobra": a.get("m", ""),
                "Inicio (s)": f"{float(a['ini']):.1f}", "Fin (s)": f"{float(a['fin']):.1f}",
                "Spray": a.get("spray", ""), "Seguridad": a.get("seg", ""), "Notas": a.get("nota", ""),
            })  # fmt: skip
    with (SAVE / f"{STEM}.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(
            fh,
            fieldnames=[
                "Ola",
                "N.º",
                "Maniobra",
                "Inicio (s)",
                "Fin (s)",
                "Spray",
                "Seguridad",
                "Notas",
            ],
        )
        wr.writeheader()
        wr.writerows(rows)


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
        tmp = SAVE / f"{STEM}.json.tmp"
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(SAVE / f"{STEM}.json")
        write_csv(state)
        self.send_response(204)
        self.end_headers()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--size", type=int, default=1100)
    ap.add_argument("--conjunto", choices=["segundo", "nuevos"], default="segundo")
    ap.add_argument("--anotador", default="", help="with --conjunto nuevos: whose file to write")
    ap.add_argument(
        "--solo",
        default="",
        help="with --conjunto nuevos: comma-separated nueva_NN to show (own page, port 8770)",
    )
    args = ap.parse_args(argv)
    global VIDEOS, OUT, SAVE, STEM, NUEVOS, PORT, SOLO
    if args.conjunto == "nuevos":
        NUEVOS = True
        PORT = 8768
        VIDEOS = ROOT / "data/propios/nuevos"
        OUT = ROOT / "out/nuevos_anotacion"
        SAVE = ROOT / "data/nuevos_anotacion"
        if args.serve and not args.anotador:
            ap.error("--anotador is needed with --conjunto nuevos --serve")
        STEM = f"nuevos_{args.anotador.lower()}"
        if args.solo:
            SOLO = {x.strip() for x in args.solo.split(",") if x.strip()}
            OUT = ROOT / "out/nuevos_anotacion_solo"
            PORT = 8770
    if args.build:
        return build(args.fps, args.size)
    if args.serve:
        print(f"http://127.0.0.1:{PORT}", flush=True)
        ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
    return 0


PAGE = r"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Anotación de maniobras · segundo entrenador</title>
<style>
:root{--bg:#f4f6f8;--fg:#17202a;--muted:#5d6a76;--line:#d6dce2;--acc:#0b72c8;--acc2:#e8f2fb;--ok:#1a8a4a;--warn:#c07a00;--card:#fff;--bad:#c0392b}
*{box-sizing:border-box}body{margin:0;font:15px/1.45 system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--fg)}
header{display:flex;align-items:center;gap:14px;padding:10px 18px;background:var(--card);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:5}
header h1{font-size:16px;margin:0}#steps{display:flex;gap:4px;flex-wrap:wrap;flex:1}
#steps span{min-width:30px;height:26px;padding:0 6px;border-radius:13px;display:flex;align-items:center;justify-content:center;font-size:12px;border:1px solid var(--line);color:var(--muted);cursor:pointer;background:var(--card)}
#steps span.done{background:var(--ok);border-color:var(--ok);color:#fff}#steps span.on{outline:2px solid var(--acc);outline-offset:1px;color:var(--fg);font-weight:600}
#steps span.lock{opacity:.45;cursor:not-allowed}#saved{font-size:12px;color:var(--muted);white-space:nowrap}
.wrap{max-width:1400px;margin:0 auto;padding:16px 18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.intro{max-width:760px;margin:30px auto}.intro h2{margin-top:0}.intro li{margin:6px 0}
button{font:inherit;cursor:pointer}.btn{padding:9px 16px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--fg)}
.btn.p{background:var(--acc);border-color:var(--acc);color:#fff;font-weight:600}.btn:disabled{opacity:.4;cursor:not-allowed}
.btn.big{padding:12px 22px;font-size:16px}
input[type=text],textarea{font:inherit;width:100%;padding:8px;border:1px solid var(--line);border-radius:8px}
#ann{display:grid;grid-template-columns:minmax(0,1fr) 400px;gap:14px}
@media (max-width:1100px){#ann{grid-template-columns:1fr}}
#viewer{display:flex;flex-direction:column;gap:10px}
#imgbox{position:relative;background:#000;border-radius:8px;display:flex;justify-content:center;align-items:center;height:62vh}
#imgbox{overflow:hidden}#img{max-width:100%;max-height:100%;transition:transform .15s;cursor:zoom-in}
#tbig{position:absolute;left:10px;top:8px;color:#fff;font:600 20px ui-monospace,monospace;text-shadow:0 1px 3px #000}
#tl{position:relative;height:46px;background:var(--acc2);border-radius:6px;cursor:pointer;user-select:none}
#tl .seg{position:absolute;top:6px;bottom:18px;border-radius:4px;background:var(--acc);opacity:.75;color:#fff;font-size:11px;padding:1px 4px;overflow:hidden;white-space:nowrap}
#tl .seg.sel{outline:2px solid var(--fg)}
#tl .pend{position:absolute;top:6px;bottom:18px;background:var(--warn);opacity:.5;border-radius:4px}
#tl .head{position:absolute;top:0;bottom:0;width:2px;background:var(--bad)}
#tl .tick{position:absolute;bottom:2px;font-size:10px;color:var(--muted);transform:translateX(-50%)}
.ctrl{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
.ctrl .btn{padding:7px 11px}.sp{flex:1}
.mark{display:flex;gap:8px}.mark .btn{flex:1;font-weight:600}
#ini.set,#fin.set{background:var(--warn);border-color:var(--warn);color:#fff}
h3{margin:4px 0 8px;font-size:14px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}
#types{display:grid;grid-template-columns:1fr 1fr;gap:6px}
#types button{text-align:left;padding:7px 9px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--fg)}
#types button b{display:block;font-size:14px}#types button small{display:block;color:var(--muted);font-size:11.5px;line-height:1.3}
#types button.on{border-color:var(--acc);background:var(--acc2);outline:2px solid var(--acc)}
.chips{display:flex;gap:6px;flex-wrap:wrap}.chips button{padding:6px 12px;border:1px solid var(--line);border-radius:16px;background:var(--card);color:var(--fg)}
.chips button.on{background:var(--acc);border-color:var(--acc);color:#fff}
.field{margin:10px 0}.field>label{display:block;font-size:12.5px;color:var(--muted);margin-bottom:4px}
#list{width:100%;border-collapse:collapse;font-size:13px;margin-top:6px}#list td{padding:6px 4px;border-bottom:1px solid var(--line)}
#list tr{cursor:pointer}#list tr.sel{background:var(--acc2)}.x{border:none;background:none;color:var(--bad);font-size:16px}
.hint{font-size:12px;color:var(--muted)}kbd{border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:0 5px;font-size:11px;background:var(--card)}
.err{color:var(--bad);font-size:13px;min-height:18px}
.def{display:grid;grid-template-columns:1fr 330px;gap:12px;align-items:start;padding:14px 0;border-bottom:1px solid var(--line)}
.def p{margin:2px 0 0}.def b{font-size:15px}@media (max-width:900px){.def{grid-template-columns:1fr}}
</style></head><body>
<header><h1>🏄 Anotación de maniobras</h1><div id="steps"></div><span id="saved"></span></header>
<div class="wrap" id="app"></div>
<script>
const D = __DATA__;
const FPS = D.fps, ARR = new Set(D.arriba), NAME = Object.fromEntries(D.maniobras.map(m => [m.k, m.n]));
let S = {nombre: "", inicio: null, anotaciones: {}, hechas: [], definiciones: {}, comentario: "", fin: null};
let step = 0;  // 0 intro, 1..12 olas, 13 definiciones, 14 fin
let cur = {frame: 0, playing: false, ini: null, fin: null, m: null, spray: "", seg: "", nota: "", sel: -1};
const nClips = D.clips.length, $ = s => document.querySelector(s);
let saveTimer = null;
function save(){ clearTimeout(saveTimer); $("#saved").textContent = "guardando…";
  saveTimer = setTimeout(() => fetch("/guardar", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(S)})
    .then(r => { $("#saved").textContent = r.ok ? "✓ guardado " + new Date().toLocaleTimeString().slice(0,5) : "⚠ no se pudo guardar"; })
    .catch(() => { $("#saved").textContent = "⚠ no se pudo guardar"; }), 300); }
const clip = () => D.clips[step-1], t = f => (f / FPS), fmt = x => x.toFixed(1).replace(".", ",") + " s";
function unlocked(i){ if (i === 0) return true; if (!S.nombre) return false;
  if (i <= nClips) return i === 1 || S.hechas.includes(D.clips[i-2].id) || S.hechas.includes(D.clips[i-1].id);
  return S.hechas.length === nClips; }
function steps(){ const el = $("#steps"); el.innerHTML = "";
  const add = (lab, i, done) => { const s = document.createElement("span"); s.textContent = lab;
    s.className = (done ? "done " : "") + (i === step ? "on " : "") + (unlocked(i) ? "" : "lock");
    s.title = i === 0 ? "Inicio" : i <= nClips ? "Ola " + i : i === nClips+1 ? "Definiciones" : "Fin";
    s.onclick = () => { if (unlocked(i)) go(i); }; el.appendChild(s); };
  add("Inicio", 0, !!S.nombre);
  D.clips.forEach((c, i) => add(String(i+1), i+1, S.hechas.includes(c.id)));
  add("Definiciones", nClips+1, Object.keys(S.definiciones).length === D.definiciones.length);
  add("Fin", nClips+2, !!S.fin); }
function go(i){ stop(); step = i; cur = {frame:0, playing:false, ini:null, fin:null, m:null, spray:"", seg:"", nota:"", sel:-1};
  steps(); if (i === 0) intro(); else if (i <= nClips) wave(); else if (i === nClips+1) defs(); else fin(); window.scrollTo(0,0); }

function intro(){ $("#app").innerHTML = `<div class="card intro"><h2>Hola, gracias por ayudar 🙌</h2>
<p>Vas a ver <b>${nClips} olas cortas</b> y a marcar cada maniobra que hace el surfista.${D.definiciones.length ? " Calcula entre 45 minutos y 1 hora. Al final hay una hoja corta (5 min) con definiciones para que digas si estás de acuerdo." : ""}</p>
<ol><li>En cada ola, mueve el vídeo hasta donde <b>empieza</b> la maniobra y pulsa <b>Inicio</b>; luego hasta donde <b>acaba</b> y pulsa <b>Fin</b>. Medio segundo arriba o abajo da igual.</li>
<li>Elige la <b>maniobra</b> (la definición está en cada botón), la <b>seguridad</b> y, si es un giro arriba, si suelta <b>spray</b>.</li>
<li>Pulsa <b>Añadir</b>. Repite con todas las maniobras de la ola y pulsa <b>Ola terminada</b>.</li></ol>
<p>Hazlo <b>con tu criterio</b>, sin preguntar ni comentarlo con nadie: lo que se mide es cuánto coincidimos dos entrenadores. Si dudas, elige lo que te parezca y marca seguridad <b>baja</b>. Todo se guarda solo en este ordenador; puedes parar y seguir luego.</p>
<p class="hint">Bombear (subir y bajar para coger velocidad) y las caídas no se anotan.</p>
<div class="field"><label>Tu nombre (para los agradecimientos del artículo, si quieres)</label><input id="nom" type="text" value="${esc(S.nombre)}" placeholder="Nombre y apellido"></div>
<div class="err" id="e"></div><button class="btn p big" id="start">Empezar →</button></div>`;
  $("#start").onclick = () => { const n = $("#nom").value.trim(); if (!n) { $("#e").textContent = "Escribe tu nombre (o unas iniciales) para empezar."; return; }
    S.nombre = n; S.inicio = S.inicio || new Date().toISOString(); save();
    const next = D.clips.findIndex(c => !S.hechas.includes(c.id)); go(next < 0 ? nClips+1 : next+1); }; }
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

let timer = null, cache = {};
function src(f){ return `frames/${clip().id}/${String(f).padStart(5,"0")}.jpg`; }
function show(){ const c = clip(); cur.frame = Math.max(0, Math.min(c.n-1, cur.frame)); $("#img").src = src(cur.frame);
  $("#tbig").textContent = fmt(t(cur.frame)); for (let k = 1; k <= 8; k++) { const f = cur.frame + k; if (f < c.n && !cache[c.id+f]) { const im = new Image(); im.src = src(f); cache[c.id+f] = im; } }
  drawTl(); }
function play(){ if (cur.playing) return stop(); cur.playing = true; $("#play").textContent = "⏸ Pausa";
  timer = setInterval(() => { if (cur.frame >= clip().n-1) return stop(); cur.frame++; show(); }, 1000 / FPS / speed()); }
function stop(){ cur.playing = false; clearInterval(timer); const b = $("#play"); if (b) b.textContent = "▶ Reproducir"; }
const speed = () => parseFloat(($("#vel") || {}).value || "1");
function drawTl(){ const c = clip(), tl = $("#tl"), dur = c.n / FPS; tl.innerHTML = "";
  for (let s = 0; s <= dur; s += (dur > 20 ? 5 : 2)) { const k = document.createElement("div"); k.className = "tick"; k.style.left = (100*s/dur)+"%"; k.textContent = s+" s"; tl.appendChild(k); }
  (S.anotaciones[c.id] || []).forEach((a, i) => { const d = document.createElement("div"); d.className = "seg" + (i === cur.sel ? " sel" : "");
    d.style.left = (100*a.ini/dur)+"%"; d.style.width = Math.max(0.6, 100*(a.fin-a.ini)/dur)+"%"; d.textContent = NAME[a.m]; d.title = NAME[a.m]+" "+fmt(a.ini)+"–"+fmt(a.fin);
    d.onclick = e => { e.stopPropagation(); pick(i); }; tl.appendChild(d); });
  if (cur.ini !== null) { const a = cur.ini, b = cur.fin ?? t(cur.frame); const p = document.createElement("div"); p.className = "pend";
    p.style.left = (100*Math.min(a,b)/dur)+"%"; p.style.width = Math.max(0.4, 100*Math.abs(b-a)/dur)+"%"; tl.appendChild(p); }
  const h = document.createElement("div"); h.className = "head"; h.style.left = (100*cur.frame/c.n)+"%"; tl.appendChild(h); }
function wave(){ const c = clip();
  $("#app").innerHTML = `<div id="ann"><div id="viewer" class="card">
<div class="ctrl"><b style="font-size:17px">Ola ${step} de ${nClips}</b><span class="sp"></span><span class="hint">clic en la imagen: zoom ahí · <kbd>Z</kbd> quitar zoom · <kbd>espacio</kbd> reproducir · <kbd>←</kbd><kbd>→</kbd> fotograma · <kbd>Mayús</kbd>+<kbd>←</kbd><kbd>→</kbd> 1 s · <kbd>I</kbd> inicio · <kbd>F</kbd> fin</span></div>
<div id="imgbox"><img id="img" alt="fotograma"><div id="tbig"></div></div>
<div id="tl" title="Haz clic para ir a ese momento"></div>
<div class="ctrl"><button class="btn" id="b1">⏮ −1 s</button><button class="btn" id="bf">◀ fotograma</button><button class="btn p" id="play">▶ Reproducir</button><button class="btn" id="ff">fotograma ▶</button><button class="btn" id="f1">+1 s ⏭</button>
<span class="sp"></span><label class="hint">Zoom <select id="zoom"><option value="1" selected>×1</option><option value="2">×2</option><option value="3">×3</option><option value="4">×4</option></select></label> <label class="hint">Velocidad <select id="vel"><option value="0.25">¼</option><option value="0.5">½</option><option value="1" selected>normal</option></select></label></div>
</div>
<div class="card"><h3 id="ftitle">Nueva maniobra</h3>
<div class="mark"><button class="btn" id="ini">Inicio: —</button><button class="btn" id="fin">Fin: —</button></div>
<div class="field"><label>Maniobra</label><div id="types"></div></div>
<div class="field" id="sprayf"><label>¿Suelta spray la cola?</label><div class="chips" data-k="spray"><button>sí</button><button>no</button><button>no se ve</button></div></div>
<div class="field"><label>Seguridad</label><div class="chips" data-k="seg"><button>alta</button><button>media</button><button>baja</button></div></div>
<div class="field"><label>Nota (opcional)</label><input type="text" id="nota" placeholder="p. ej. se ve mal, dudo entre snap y top turn…"></div>
<div class="err" id="e"></div>
<div class="ctrl"><button class="btn p" id="add">＋ Añadir</button><button class="btn" id="cancel">Limpiar</button><span class="sp"></span></div>
<h3 style="margin-top:16px">Maniobras de esta ola</h3><table id="list"></table>
<p class="hint" id="empty"></p>
<div class="ctrl" style="margin-top:12px"><button class="btn" id="prev">← Ola anterior</button><span class="sp"></span><button class="btn p big" id="done">Ola terminada →</button></div>
</div></div>`;
  $("#types").innerHTML = D.maniobras.map(m => `<button data-k="${m.k}"><b>${m.n}</b><small>${m.d}</small></button>`).join("");
  $("#types").onclick = e => { const b = e.target.closest("button"); if (!b) return; cur.m = b.dataset.k; form(); };
  document.querySelectorAll(".chips").forEach(ch => ch.onclick = e => { const b = e.target.closest("button"); if (!b) return; cur[ch.dataset.k] = cur[ch.dataset.k] === b.textContent ? "" : b.textContent; form(); });
  $("#nota").oninput = e => cur.nota = e.target.value;
  $("#play").onclick = play; $("#b1").onclick = () => mv(-FPS); $("#f1").onclick = () => mv(FPS); $("#bf").onclick = () => mv(-1); $("#ff").onclick = () => mv(1);
  $("#vel").onchange = () => { if (cur.playing) { stop(); play(); } };
  $("#ini").onclick = () => { cur.ini = t(cur.frame); if (cur.fin !== null && cur.fin < cur.ini) cur.fin = null; form(); };
  $("#fin").onclick = () => { cur.fin = t(cur.frame); form(); };
  $("#tl").onclick = e => { const r = $("#tl").getBoundingClientRect(); stop(); cur.frame = Math.round((e.clientX - r.left) / r.width * c.n); show(); };
  const zoom = () => { $("#img").style.transform = `scale(${$("#zoom").value})`; $("#img").style.cursor = $("#zoom").value === "1" ? "zoom-in" : "zoom-out"; };
  $("#zoom").onchange = zoom;
  $("#img").onclick = e => { const r = $("#img").getBoundingClientRect(), im = $("#img");
    if ($("#zoom").value !== "1") { $("#zoom").value = "1"; zoom(); return; }
    im.style.transformOrigin = `${100*(e.clientX-r.left)/r.width}% ${100*(e.clientY-r.top)/r.height}%`; $("#zoom").value = "3"; zoom(); };
  $("#add").onclick = add; $("#cancel").onclick = clear;
  $("#prev").disabled = step === 1; $("#prev").onclick = () => go(step-1);
  $("#done").onclick = () => { if (!S.hechas.includes(c.id)) S.hechas.push(c.id); save(); go(step+1); };
  form(); list(); show(); }
function mv(k){ stop(); cur.frame += k; show(); }
function form(){ $("#ini").textContent = "Inicio: " + (cur.ini === null ? "—" : fmt(cur.ini)); $("#ini").classList.toggle("set", cur.ini !== null);
  $("#fin").textContent = "Fin: " + (cur.fin === null ? "—" : fmt(cur.fin)); $("#fin").classList.toggle("set", cur.fin !== null);
  document.querySelectorAll("#types button").forEach(b => b.classList.toggle("on", b.dataset.k === cur.m));
  document.querySelectorAll(".chips").forEach(ch => ch.querySelectorAll("button").forEach(b => b.classList.toggle("on", cur[ch.dataset.k] === b.textContent)));
  $("#sprayf").style.display = cur.m && ARR.has(cur.m) ? "" : "none"; $("#nota").value = cur.nota;
  $("#ftitle").textContent = cur.sel >= 0 ? "Editando maniobra " + (cur.sel+1) : "Nueva maniobra"; $("#add").textContent = cur.sel >= 0 ? "✓ Guardar cambios" : "＋ Añadir";
  $("#e").textContent = ""; drawTl(); }
function add(){ const c = clip(); let e = "";
  if (cur.ini === null || cur.fin === null) e = "Marca el inicio y el fin."; else if (cur.fin <= cur.ini) e = "El fin tiene que ir después del inicio.";
  else if (!cur.m) e = "Elige la maniobra."; else if (!cur.seg) e = "Elige la seguridad."; else if (ARR.has(cur.m) && !cur.spray) e = "Di si suelta spray (o «no se ve»).";
  if (e) { $("#e").textContent = e; return; }
  const a = {m: cur.m, ini: +cur.ini.toFixed(2), fin: +cur.fin.toFixed(2), spray: ARR.has(cur.m) ? cur.spray : "", seg: cur.seg, nota: cur.nota.trim()};
  const L = S.anotaciones[c.id] = S.anotaciones[c.id] || []; if (cur.sel >= 0) L[cur.sel] = a; else L.push(a); L.sort((x, y) => x.ini - y.ini);
  save(); clear(); }
function clear(){ cur.ini = cur.fin = cur.m = null; cur.spray = cur.seg = cur.nota = ""; cur.sel = -1; form(); list(); }
function pick(i){ const a = S.anotaciones[clip().id][i]; Object.assign(cur, {sel: i, ini: a.ini, fin: a.fin, m: a.m, spray: a.spray, seg: a.seg, nota: a.nota}); stop(); cur.frame = Math.round(a.ini * FPS); form(); list(); show(); }
function list(){ const L = S.anotaciones[clip().id] || [];
  $("#list").innerHTML = L.map((a, i) => `<tr class="${i === cur.sel ? "sel" : ""}" data-i="${i}"><td>${i+1}</td><td><b>${NAME[a.m]}</b>${a.spray ? " · spray " + a.spray : ""}</td><td>${fmt(a.ini)}–${fmt(a.fin)}</td><td>${a.seg}</td><td><button class="x" data-d="${i}" title="Borrar">✕</button></td></tr>`).join("");
  $("#empty").textContent = L.length ? "Clic en una fila (o en la barra) para revisarla o corregirla." : "Todavía ninguna. Si en esta ola no hay ninguna maniobra, pulsa «Ola terminada».";
  $("#list").onclick = e => { const d = e.target.dataset.d; if (d !== undefined) { if (confirm("¿Borrar esta maniobra?")) { L.splice(+d, 1); save(); clear(); } return; }
    const tr = e.target.closest("tr"); if (tr) pick(+tr.dataset.i); }; }
document.addEventListener("keydown", e => { if (step < 1 || step > nClips || e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  const k = e.key.toLowerCase();
  if (k === " ") { e.preventDefault(); play(); } else if (k === "arrowleft") { e.preventDefault(); mv(e.shiftKey ? -FPS : -1); }
  else if (k === "arrowright") { e.preventDefault(); mv(e.shiftKey ? FPS : 1); } else if (k === "i") $("#ini").click(); else if (k === "f") $("#fin").click();
  else if (k === "enter") add(); else if (k === "z") { $("#zoom").value = "1"; $("#zoom").onchange(); } });

function defs(){ if (!D.definiciones.length) { S.fin = S.fin || new Date().toISOString(); save(); return go(nClips+2); }
  $("#app").innerHTML = `<div class="card" style="max-width:1100px;margin:0 auto"><h2 style="margin-top:0">Última parte: ¿estás de acuerdo? (5 min)</h2>
<p>Así decide el programa cada maniobra, dicho en palabras. Di si estás de acuerdo con cada frase según tu experiencia como entrenador. Si matizarías algo, escríbelo.</p>
<div id="dl"></div><div class="field"><label>¿Algo más que quieras comentar? (opcional)</label><textarea id="com" rows="3">${esc(S.comentario)}</textarea></div>
<div class="err" id="e"></div><div class="ctrl"><button class="btn" id="prev">← Volver a las olas</button><span class="sp"></span><button class="btn p big" id="ok">Terminar →</button></div></div>`;
  $("#dl").innerHTML = D.definiciones.map(d => { const r = S.definiciones[d.k] || {}; return `<div class="def" data-k="${d.k}"><div><b>${d.n}</b><p>${d.d}</p></div><div>
    <div class="chips">${["De acuerdo","Matizaría","No"].map(o => `<button class="${r.r === o ? "on" : ""}">${o}</button>`).join("")}</div>
    <input type="text" placeholder="¿Qué cambiarías? (opcional)" value="${esc(r.c)}" style="margin-top:6px"></div></div>`; }).join("");
  document.querySelectorAll(".def").forEach(el => { const k = el.dataset.k;
    el.querySelector(".chips").onclick = e => { const b = e.target.closest("button"); if (!b) return; S.definiciones[k] = {...(S.definiciones[k] || {}), r: b.textContent};
      el.querySelectorAll(".chips button").forEach(x => x.classList.toggle("on", x === b)); save(); steps(); };
    el.querySelector("input").oninput = e => { S.definiciones[k] = {...(S.definiciones[k] || {}), c: e.target.value}; save(); }; });
  $("#com").oninput = e => { S.comentario = e.target.value; save(); };
  $("#prev").onclick = () => go(nClips);
  $("#ok").onclick = () => { const miss = D.definiciones.filter(d => !(S.definiciones[d.k] || {}).r).length;
    if (miss) { $("#e").textContent = `Falta responder ${miss} frase${miss > 1 ? "s" : ""}.`; return; }
    S.fin = new Date().toISOString(); save(); go(nClips+2); }; }
function fin(){ const n = Object.values(S.anotaciones).reduce((s, L) => s + L.length, 0);
  $("#app").innerHTML = `<div class="card intro" style="text-align:center"><h2>¡Terminado! Muchas gracias 🤙</h2>
<p>Has anotado <b>${n} maniobras</b> en ${S.hechas.length} olas. Todo está guardado en este ordenador; no hace falta hacer nada más.</p>
<p class="hint">Si quieres corregir algo, vuelve a cualquier ola con los números de arriba.</p></div>`; }

fetch("/estado").then(r => r.json()).then(st => { if (st && st.anotaciones) S = Object.assign(S, st); }).catch(() => {}).finally(() => go(0));
</script></body></html>
"""

if __name__ == "__main__":
    raise SystemExit(main())
