# ruff: noqa: E501, RUF001  (the embedded page is one long template with UI symbols)
"""Local page to mark the spray of the turns at the top of the wave (snap vs top turn).

    uv run python scripts/anotar_spray.py [--anot data/labels/anotacion_propios_Axier.csv]

The coach's definition is "no spray, no snap". For every turn of the top family in the coach's
annotation (snap, top turn, re-entry, closeout re-entry) the page shows the frames from 0.6 s
before to 0.6 s after it (the 10 fps frames of ``scripts/anotar_maniobras.py`` in
``out/anotar_maniobras/frames``) and asks: is there spray (yes / no / can't see), and when does
it start and end. The turns come in a shuffled order and their label is hidden, so the spray
is judged on its own. Work is kept in the browser; "Descargar CSV" saves
``anotacion_spray_<anotador>.csv`` (put it in ``data/labels/``). Own, consented footage only;
nothing leaves the computer. No API calls.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from pathlib import Path

TOP = {"snap", "top_turn", "re_entry", "closeout_re_entry"}
PAD_S = 0.6
FPS = 10


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--anot", type=Path, default=Path("data/labels/anotacion_propios_Axier.csv"))
    ap.add_argument("--frames", type=Path, default=Path("out/anotar_maniobras/frames"))
    ap.add_argument("--out", type=Path, default=Path("out/anotar_spray"))
    args = ap.parse_args(argv)
    items = []
    with args.anot.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["maniobra"] not in TOP:
                continue
            d = args.frames / r["clip"]
            n = len(list(d.glob("*.jpg")))
            if n == 0:
                print(f"(no frames for {r['clip']}: run scripts/anotar_maniobras.py)")
                continue
            a, b = float(r["inicio_s"]), float(r["fin_s"])
            f0 = max(0, int((a - PAD_S) * FPS))
            f1 = min(n - 1, round((b + PAD_S) * FPS))
            items.append({"clip": r["clip"], "n": r["n"], "maniobra": r["maniobra"],
                          "ini": a, "fin": b, "f0": f0, "f1": f1})  # fmt: skip
    random.Random(7).shuffle(items)
    for k, it in enumerate(items):
        it["id"] = k + 1
    args.out.mkdir(parents=True, exist_ok=True)
    rel = os.path.relpath(args.frames, args.out)
    page = PAGE.replace("__ITEMS__", json.dumps(items)).replace("__FRAMES__", str(rel))
    page = page.replace("__FPS__", str(FPS))
    (args.out / "index.html").write_text(page, encoding="utf-8")
    print(f"{len(items)} turns -> {args.out / 'index.html'}")
    return 0


PAGE = r"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Anotar spray</title>
<style>
:root{--bg:#f6f7f8;--fg:#1d2329;--muted:#5b6670;--line:#d5dadf;--acc:#1f6feb;--card:#fff;--ok:#1a7f37;--no:#cf222e}
@media (prefers-color-scheme: dark){:root{--bg:#15191d;--fg:#e6e9ec;--muted:#9aa5ae;--line:#2c343b;--acc:#4c8dff;--card:#1c2227;--ok:#3fb950;--no:#f85149}}
*{box-sizing:border-box}body{margin:0;font:15px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--fg)}
header{display:flex;gap:12px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line);flex-wrap:wrap}
header h1{font-size:17px;margin:0 8px 0 0}.muted{color:var(--muted);font-size:13px}
main{max-width:1100px;margin:0 auto;padding:12px 16px;display:flex;flex-direction:column;gap:10px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px}
#img{width:100%;max-height:62vh;object-fit:contain;background:#000;border-radius:6px}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
button{padding:8px 12px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg);cursor:pointer;font-size:14px}
button.p{background:var(--acc);border-color:var(--acc);color:#fff}
button.sel{outline:3px solid var(--acc)}button.si.sel{background:var(--ok);color:#fff;border-color:var(--ok)}button.no.sel{background:var(--no);color:#fff;border-color:var(--no)}
input[type=range]{width:100%}input[type=text]{padding:6px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg);width:100%}
#t{font:600 17px ui-monospace,monospace;min-width:80px;text-align:center}
#prog{height:8px;background:var(--bg);border:1px solid var(--line);border-radius:4px;overflow:hidden;flex:1;min-width:120px}#prog div{height:100%;background:var(--acc)}
kbd{border:1px solid var(--line);border-radius:4px;padding:0 4px;font-size:12px}
</style></head><body>
<header><h1>¿Hay spray?</h1>
<label class="muted">Anotador <input id="who" type="text" style="width:120px" placeholder="nombre"></label>
<button class="p" id="dl">Descargar CSV</button><span class="muted" id="saved"></span>
<div id="prog"><div></div></div><span id="count" class="muted"></span></header>
<main>
<div class="card muted">Para cada giro arriba: mira si la cola suelta <b>spray</b> (agua despedida por el derrape).
Si lo hay, marca cuándo empieza (<kbd>i</kbd>) y, si puedes, cuándo acaba (<kbd>f</kbd>). Teclas: <kbd>←</kbd><kbd>→</kbd> fotograma ·
<kbd>espacio</kbd> reproducir · <kbd>s</kbd> sí · <kbd>n</kbd> no · <kbd>v</kbd> no se ve · <kbd>Intro</kbd> siguiente.</div>
<section class="card">
  <div class="row" style="justify-content:space-between"><b id="title"></b><span class="muted" id="where"></span></div>
  <img id="img" alt="fotograma">
  <input type="range" id="slider" min="0" value="0">
  <div class="row" style="justify-content:center"><button data-d="-1">−1</button><span id="t">0.0 s</span><button data-d="1">+1</button>
  <button id="play">▶ Reproducir</button></div>
</section>
<section class="card">
  <div class="row"><b>¿Spray?</b><button class="si" data-s="sí">Sí (s)</button><button class="no" data-s="no">No (n)</button><button data-s="no se ve">No se ve (v)</button></div>
  <div class="row" style="margin-top:8px"><button id="seti">Empieza aquí (i)</button><span id="vi" class="muted">—</span>
  <button id="setf">Acaba aquí (f)</button><span id="vf" class="muted">—</span><button id="clr">Borrar tiempos</button></div>
  <div style="margin-top:8px"><input id="notas" type="text" placeholder="Notas (opcional)"></div>
  <div class="row" style="margin-top:10px;justify-content:space-between"><button id="prev">← Anterior</button><button class="p" id="next">Siguiente (Intro) →</button></div>
</section>
</main>
<script>
const ITEMS=__ITEMS__, FR="__FRAMES__", FPS=__FPS__, KEY="spray_v1";
let st={}; try{st=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
let who=""; try{who=localStorage.getItem(KEY+"_who")||""}catch(e){}
let cur=0, f=0, timer=null;
const $=id=>document.getElementById(id);
$("who").value=who;$("who").oninput=e=>{try{localStorage.setItem(KEY+"_who",e.target.value)}catch(_){}};
function save(){try{localStorage.setItem(KEY,JSON.stringify(st));$("saved").textContent="guardado"}catch(e){$("saved").textContent="no se puede guardar en este navegador: descarga el CSV a menudo"}}
function rec(){const it=ITEMS[cur];return st[it.id]||(st[it.id]={spray:"",ini:null,fin:null,notas:""})}
function pad(n){return String(n).padStart(5,"0")}
function show(){const it=ITEMS[cur];f=Math.min(Math.max(f,it.f0),it.f1);$("img").src=`${FR}/${it.clip}/${pad(f)}.jpg`;$("slider").value=f;$("t").textContent=(f/FPS).toFixed(1)+" s"}
function load(reset){const it=ITEMS[cur],r=rec();$("title").textContent=`Giro ${cur+1} de ${ITEMS.length}`;$("where").textContent=`vídeo ${it.clip.slice(0,12)}`;
 $("slider").min=it.f0;$("slider").max=it.f1;if(reset)f=it.f0;show();
 document.querySelectorAll("[data-s]").forEach(b=>b.classList.toggle("sel",b.dataset.s===r.spray));
 $("vi").textContent=r.ini==null?"—":r.ini.toFixed(1)+" s";$("vf").textContent=r.fin==null?"—":r.fin.toFixed(1)+" s";$("notas").value=r.notas||"";
 const done=ITEMS.filter(x=>st[x.id]&&st[x.id].spray).length;$("count").textContent=`${done}/${ITEMS.length} hechos`;$("prog").firstChild.style.width=(100*done/ITEMS.length)+"%"}
function step(d){f+=d;show()}
function play(){if(timer){clearInterval(timer);timer=null;$("play").textContent="▶ Reproducir";return}
 $("play").textContent="❚❚ Pausa";timer=setInterval(()=>{const it=ITEMS[cur];f=f>=it.f1?it.f0:f+1;show()},1000/FPS)}
function setS(v){rec().spray=v;save();load()}
function go(d){if(timer)play();cur=Math.min(Math.max(cur+d,0),ITEMS.length-1);load(true)}
document.querySelectorAll("[data-d]").forEach(b=>b.onclick=()=>step(+b.dataset.d));
document.querySelectorAll("[data-s]").forEach(b=>b.onclick=()=>setS(b.dataset.s));
$("slider").oninput=e=>{f=+e.target.value;show()};$("play").onclick=play;
$("seti").onclick=()=>{const r=rec();r.ini=f/FPS;if(!r.spray)r.spray="sí";save();load()};
$("setf").onclick=()=>{const r=rec();r.fin=f/FPS;if(!r.spray)r.spray="sí";save();load()};
$("clr").onclick=()=>{const r=rec();r.ini=r.fin=null;save();load()};
$("notas").oninput=e=>{rec().notas=e.target.value;save()};
$("prev").onclick=()=>go(-1);$("next").onclick=()=>go(1);
document.addEventListener("keydown",e=>{if(e.target.tagName==="INPUT")return;const k=e.key;
 if(k==="ArrowLeft")step(-1);else if(k==="ArrowRight")step(1);else if(k===" "){e.preventDefault();play()}
 else if(k==="s")setS("sí");else if(k==="n")setS("no");else if(k==="v")setS("no se ve");
 else if(k==="i")$("seti").click();else if(k==="f")$("setf").click();else if(k==="Enter")go(1)});
$("dl").onclick=()=>{const name=($("who").value||"anotador").replace(/[^\w-]/g,"");
 const rows=[["clip","n","maniobra","inicio_s","fin_s","spray","spray_inicio_s","spray_fin_s","notas","anotador"]];
 ITEMS.forEach(it=>{const r=st[it.id]||{};rows.push([it.clip,it.n,it.maniobra,it.ini,it.fin,r.spray||"",r.ini==null?"":r.ini.toFixed(1),r.fin==null?"":r.fin.toFixed(1),(r.notas||"").replace(/"/g,"'"),name])});
 const csv=rows.map(r=>r.map(v=>`"${v}"`).join(",")).join("\n");
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([csv],{type:"text/csv"}));a.download=`anotacion_spray_${name}.csv`;a.click()};
load(true);
</script></body></html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
