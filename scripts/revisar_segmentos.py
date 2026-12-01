# ruff: noqa: E501  (the embedded page is one long template)
"""Blind, mixed review: are SurfRead's extra segments real manoeuvres the coach did not mark?

    uv run python scripts/revisar_segmentos.py [--anot data/labels/anotacion_propios_Axier.csv]

Two kinds of short windows of the own rides are mixed in a random order, with nothing that
says where each comes from or what label it has:

- **SurfRead extras**: segments of the rules (with the body-height swing threshold
  ``--swing-body``, which proposes the most) that match no coach manoeuvre (tIoU < 0.3, any
  label);
- **controls**: as many of the coach's own manoeuvres, drawn at random.

For each window (``--n`` frames from 0.3 s before to 0.3 s after, embedded in the page) the
coach answers: is there a manoeuvre here (yes / no / unsure), which one, and a note. Controls
measure how consistent the coach is; extras accepted become "added after review" in
``eval/revision.py``. Videos C0C0FE5F (second ride not annotated) and C7B95FCB (not annotated)
are left out. Drawings are kept in the browser; "Descargar JSON" saves
``revision_segmentos_<anotador>.json`` (put it in ``data/labels/``). Own, consented footage
only; nothing leaves the computer. No API calls.
"""

from __future__ import annotations

import argparse
import base64
import copy
import csv
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from deteccion_temporal import load_annotation, rule_segments, tiou
from evaluar_modelos import ride_signals_from_dir

from surfread.config import load_config

SHOW = 640
SKIP = ("C0C0", "C7B95")
TYPES = ["take_off", "bottom_turn", "top_turn", "snap", "re_entry", "closeout_re_entry", "cutback",
         "roundhouse_cutback", "carve", "floater", "aerial", "giro", "giro_360", "caida", "otra"]  # fmt: skip


def video_of(clip: str) -> Path:
    return next(p for p in Path("data/propios").iterdir() if p.stem == clip)


def surfer_boxes(clip: str) -> dict[int, tuple[float, float, float, float]]:
    out: dict[int, tuple[float, float, float, float]] = {}
    path = Path("out/propios") / clip / "track.csv"
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("x1"):
                    out[int(r["frame"])] = (
                        float(r["x1"]),
                        float(r["y1"]),
                        float(r["x2"]),
                        float(r["y2"]),
                    )
    return out


def frames_of(clip: str, t0: float, t1: float, n: int) -> list[dict[str, object]]:
    """``n`` frames of the window with a thin box on the tracked surfer (same for every item,
    so it says nothing about where the item comes from)."""
    bx = surfer_boxes(clip)
    cap = cv2.VideoCapture(str(video_of(clip)))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    last = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
    out = []
    for f in sorted({min(last, round(t * fps)) for t in np.linspace(max(0.0, t0), t1, n)}):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        h, w = img.shape[:2]
        if f in bx:
            x1, y1, x2, y2 = (int(v) for v in bx[f])
            pad = max(4, (y2 - y1) // 4)
            cv2.rectangle(
                img, (x1 - pad, y1 - pad), (x2 + pad, y2 + pad), (0, 220, 255), max(2, h // 400)
            )
        s = SHOW / max(h, w)
        small = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        _ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])
        out.append(
            {
                "t": round(f / fps, 2),
                "src": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode(),
            }
        )
    cap.release()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--anot", type=Path, default=Path("data/labels/anotacion_propios_Axier.csv"))
    ap.add_argument("--swing-body", type=float, default=0.3)
    ap.add_argument("--n", type=int, default=10, help="frames per window")
    ap.add_argument("--out", type=Path, default=Path("out/revisar_segmentos"))
    args = ap.parse_args(argv)
    ann = load_annotation(args.anot)
    cfg = copy.deepcopy(load_config("rules"))
    cfg["segmentation"]["face"]["min_swing_body"] = args.swing_body
    extras, coach = [], []
    for clip in sorted(ann):
        if clip.startswith(SKIP):
            continue
        sig = ride_signals_from_dir(Path("out/propios") / clip)
        if sig is None:
            continue
        segs = rule_segments(sig, cfg)
        for s in segs:
            if max((tiou(g, s) for g in ann[clip]), default=0.0) < 0.3:
                extras.append(
                    {"clip": clip, "fuente": "surfread", "etiqueta": s[0], "ini": s[1], "fin": s[2]}
                )
        for g in ann[clip]:
            coach.append(
                {"clip": clip, "fuente": "entrenador", "etiqueta": g[0], "ini": g[1], "fin": g[2]}
            )
    rng = random.Random(11)
    controls = rng.sample(coach, min(len(extras), len(coach)))
    items = extras + controls
    rng.shuffle(items)
    for k, it in enumerate(items, start=1):
        it["id"] = k
        it["frames"] = frames_of(
            str(it["clip"]), float(it["ini"]) - 0.3, float(it["fin"]) + 0.3, args.n
        )
    args.out.mkdir(parents=True, exist_ok=True)
    page = PAGE.replace("{{DATA}}", json.dumps(items)).replace("{{N}}", str(len(items)))
    page = page.replace("{{TYPES}}", json.dumps(TYPES))
    (args.out / "index.html").write_text(page, encoding="utf-8")
    size = (args.out / "index.html").stat().st_size / 1e6
    print(
        f"{len(extras)} SurfRead extras + {len(controls)} coach controls -> {args.out / 'index.html'} ({size:.0f} MB)"
    )
    return 0


PAGE = """<!doctype html><html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Revisar maniobras</title>
<style>
body{font:15px system-ui,sans-serif;margin:0;background:#f6f6f4;color:#222}
header{position:sticky;top:0;z-index:2;background:#fff;border-bottom:1px solid #ddd;padding:8px 16px;display:flex;gap:8px;flex-wrap:wrap;align-items:center}
main{max-width:960px;margin:0 auto;padding:0 12px 40px}
.intro,.card{background:#fff;border:1px solid #e3e3e3;border-radius:8px;padding:10px 12px;margin:12px 0}
.stage{text-align:center}#img{max-width:100%;max-height:62vh;border-radius:4px}
.bar{display:flex;gap:6px;flex-wrap:wrap;margin:8px 0;align-items:center}
button{border:1px solid #bbb;background:#fff;border-radius:6px;padding:6px 12px;cursor:pointer;font:inherit}
button.on{color:#fff}button.si.on{background:#1a7f37;border-color:#1a7f37}button.no.on{background:#cf222e;border-color:#cf222e}button.du.on{background:#555;border-color:#555}
select,input{font:inherit;padding:5px;border:1px solid #bbb;border-radius:6px}
input[type=range]{width:100%}.st{color:#555;font-size:13px}h2{font-size:16px;margin:0}
.nav{display:flex;justify-content:space-between;margin-top:10px}
</style>
<header><b>Revisar maniobras</b> Anotador: <input id="who" size="12" placeholder="tu nombre">
<button id="dl">Descargar JSON</button><span id="n" class="st"></span></header>
<main>
<div class="intro"><b>Qué hacer</b> ({{N}} fragmentos cortos, unos 20-30 minutos)
<ul><li>Cada fragmento son unos segundos de una ola (de justo antes a justo después). Reprodúcelo o muévete con la barra.</li>
<li>Responde: <b>¿hay aquí una maniobra?</b> Sí / No / Dudoso. Si es sí, elige <b>cuál</b>.</li>
<li>Algunos fragmentos los propone el programa y otros son tuyos de antes, mezclados: no se dice cuál es cuál. Júzgalos todos igual.</li>
<li>Se guarda en este navegador; al final, <b>Descargar JSON</b>. Teclas: <kbd>s</kbd> sí, <kbd>n</kbd> no, <kbd>d</kbd> dudoso, <kbd>espacio</kbd> reproducir, <kbd>Intro</kbd> siguiente.</li></ul></div>
<div class="card"><div class="bar"><h2 id="title"></h2><span class="st" id="info"></span></div>
<div class="stage"><img id="img"></div>
<input type="range" id="slider" min="0" value="0">
<div class="bar" style="justify-content:center"><button id="play">▶ Reproducir</button><span id="t" class="st"></span></div>
<div class="bar"><b>¿Hay una maniobra?</b><button class="si" data-r="sí">Sí (s)</button><button class="no" data-r="no">No (n)</button><button class="du" data-r="dudoso">Dudoso (d)</button>
<span style="flex:1"></span>¿Cuál? <select id="tipo"><option value="">—</option></select></div>
<div class="bar"><input id="notas" placeholder="Notas (opcional)" style="flex:1"></div>
<div class="nav"><button id="prev">← Anterior</button><span class="st" id="pos"></span><button id="next">Siguiente (Intro) →</button></div></div>
</main>
<script>
const ITEMS = {{DATA}}, TYPES = {{TYPES}};
const KEY = "surfread_revisar_segmentos_v1";
let st = {}; try { st = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { st = {}; }
let cur = 0, fi = 0, timer = null;
const $ = id => document.getElementById(id);
for (const t of TYPES) { const o = document.createElement("option"); o.value = o.textContent = t; $("tipo").append(o); }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) {} count(); };
const S = () => { const it = ITEMS[cur]; return st[it.id] = st[it.id] || {r: "", tipo: "", notas: ""}; };
function count() { $("n").textContent = ITEMS.filter(i => st[i.id] && st[i.id].r).length + " / " + ITEMS.length + " hechos"; }
function show() { const f = ITEMS[cur].frames[fi]; $("img").src = f.src; $("slider").value = fi; $("t").textContent = f.t.toFixed(1) + " s"; }
function paint() { const s = S(); document.querySelectorAll("[data-r]").forEach(b => b.classList.toggle("on", b.dataset.r === s.r));
  $("tipo").value = s.tipo || ""; $("notas").value = s.notas || ""; $("info").textContent = s.r ? "respondido: " + s.r + (s.tipo ? " · " + s.tipo : "") : "sin responder"; }
function load() { if (timer) play(); fi = 0; const it = ITEMS[cur];
  $("title").textContent = `Fragmento ${cur + 1} de ${ITEMS.length}`; $("pos").textContent = `${cur + 1} / ${ITEMS.length}`;
  $("slider").max = it.frames.length - 1; show(); paint(); }
function play() { if (timer) { clearInterval(timer); timer = null; $("play").textContent = "▶ Reproducir"; return; }
  $("play").textContent = "❚❚ Pausa"; timer = setInterval(() => { fi = (fi + 1) % ITEMS[cur].frames.length; show(); }, 250); }
function setR(v) { const s = S(); s.r = s.r === v ? "" : v; if (s.r !== "sí") s.tipo = ""; save(); paint(); }
document.querySelectorAll("[data-r]").forEach(b => b.onclick = () => setR(b.dataset.r));
$("tipo").onchange = e => { const s = S(); s.tipo = e.target.value; if (s.tipo) s.r = "sí"; save(); paint(); };
$("notas").oninput = e => { S().notas = e.target.value; save(); };
$("slider").oninput = e => { fi = +e.target.value; show(); };
$("play").onclick = play;
$("prev").onclick = () => { cur = Math.max(0, cur - 1); load(); };
$("next").onclick = () => { cur = Math.min(ITEMS.length - 1, cur + 1); load(); };
document.addEventListener("keydown", e => { if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (e.key === "s") setR("sí"); else if (e.key === "n") setR("no"); else if (e.key === "d") setR("dudoso");
  else if (e.key === " ") { e.preventDefault(); play(); } else if (e.key === "Enter") $("next").click();
  else if (e.key === "ArrowRight") { fi = Math.min(fi + 1, ITEMS[cur].frames.length - 1); show(); }
  else if (e.key === "ArrowLeft") { fi = Math.max(fi - 1, 0); show(); } });
const who = $("who"); try { who.value = localStorage.getItem(KEY + "_who") || ""; } catch (e) {}
who.oninput = () => { try { localStorage.setItem(KEY + "_who", who.value); } catch (e) {} };
$("dl").onclick = () => { const w = (who.value.trim() || "anonimo").replace(/[^\\w-]/g, "_");
  const out = {anotador: w, fragmentos: ITEMS.map(it => { const s = st[it.id] || {};
    return {id: it.id, clip: it.clip, fuente: it.fuente, etiqueta: it.etiqueta, inicio_s: it.ini, fin_s: it.fin,
            respuesta: s.r || "", maniobra: s.tipo || "", notas: s.notas || ""}; })};
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: "application/json"}));
  a.download = "revision_segmentos_" + w + ".json"; a.click(); };
count(); load();
</script></html>
"""

if __name__ == "__main__":
    raise SystemExit(main())
