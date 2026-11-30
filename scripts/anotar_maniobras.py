# ruff: noqa: E501, RUF001  (the embedded page is one long template with UI symbols)
"""Local page for a coach to annotate manoeuvres (start, end, type) on the own footage.

    uv run python scripts/anotar_maniobras.py [--videos data/propios] [--out out/anotar_maniobras]
        [--fps 10] [--size 960]

Every video in ``--videos`` (top level only; ``originales/`` is skipped) is sampled at
``--fps`` into JPEG frames under ``<out>/frames/<clip>/`` (longer side ``--size`` px) and
``<out>/index.html`` is written. Open it in a browser on this computer: step through the
frames, mark where each manoeuvre starts and ends, pick its type and result. Work is kept in
the browser; "Descargar CSV" saves ``anotacion_propios_<anotador>.csv`` in the format of
``data/labels/anotacion_propios_Claude.csv`` (put it in ``data/labels/``) for
``eval/comparar_propios.py``. Blind: no SurfRead output and no other annotation is shown.
Own, consented footage only; nothing leaves the computer. No API calls.

``giro`` is a plain turn that is no named manoeuvre (free surfing: re-direction, linking
turns), which SurfRead reports as ``turn``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

TYPES = [
    "take_off", "giro", "bottom_turn", "top_turn", "snap", "re_entry", "closeout_re_entry", "cutback",
    "roundhouse_cutback", "carve", "floater", "aerial", "giro_360", "tube", "caida", "otra",
]  # fmt: skip
VIDEO_EXT = {".mp4", ".mov", ".m4v"}


def extract(video: Path, dst: Path, fps: float, size: int) -> int:
    """Save frames of ``video`` every 1/``fps`` s into ``dst``; return how many."""
    dst.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n = 0
    i = 0
    t = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i >= round(t * src_fps):
            h, w = frame.shape[:2]
            k = size / max(h, w)
            small = cv2.resize(frame, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dst / f"{n:05d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 82])
            n += 1
            t = n / fps
        i += 1
        if i > n_src + 5 and n_src > 0:
            break
    cap.release()
    return n


PAGE = r"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Anotar maniobras</title>
<style>
:root{--bg:#f6f7f8;--fg:#1d2329;--muted:#5b6670;--line:#d5dadf;--acc:#1f6feb;--card:#fff}
@media (prefers-color-scheme: dark){:root{--bg:#15191d;--fg:#e6e9ec;--muted:#9aa5ae;--line:#2c343b;--acc:#4c8dff;--card:#1c2227}}
*{box-sizing:border-box}body{margin:0;font:14px/1.4 system-ui,sans-serif;background:var(--bg);color:var(--fg)}
header{display:flex;gap:12px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line);flex-wrap:wrap}
header h1{font-size:16px;margin:0 8px 0 0}main{display:grid;grid-template-columns:220px 1fr 340px;gap:12px;padding:12px 16px}
@media (max-width:1100px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px}
#clips button{display:block;width:100%;text-align:left;margin:2px 0;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:transparent;color:var(--fg);cursor:pointer;font-size:12px}
#clips button.on{border-color:var(--acc);outline:2px solid var(--acc)}#clips .n{float:right;color:var(--muted)}
#view{display:flex;flex-direction:column;align-items:center;gap:8px}#img{max-width:100%;max-height:68vh;background:#000;border-radius:6px}
.row{display:flex;gap:6px;align-items:center;flex-wrap:wrap;justify-content:center}
button.b{padding:6px 10px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg);cursor:pointer}
button.p{background:var(--acc);border-color:var(--acc);color:#fff}input[type=range]{width:100%}
#t{font:600 18px ui-monospace,monospace;min-width:90px;text-align:center}label{display:block;margin:6px 0 2px;color:var(--muted);font-size:12px}
select,input[type=text],input[type=number]{width:100%;padding:6px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg)}
table{width:100%;border-collapse:collapse;font-size:12px}td,th{padding:4px;border-bottom:1px solid var(--line);text-align:left}
.muted{color:var(--muted);font-size:12px}kbd{border:1px solid var(--line);border-radius:4px;padding:0 4px;font-size:11px}
#bar{position:relative;height:14px;width:100%;background:var(--bg);border:1px solid var(--line);border-radius:4px}
#bar div{position:absolute;top:0;bottom:0;background:var(--acc);opacity:.45}
</style></head><body>
<header><h1>Anotar maniobras</h1>
<label style="margin:0">Anotador <input id="who" type="text" style="width:120px" placeholder="nombre"></label>
<button class="b p" id="dl">Descargar CSV</button><span class="muted" id="saved"></span>
<span class="muted">Teclas: <kbd>←</kbd><kbd>→</kbd> fotograma · <kbd>Mayús</kbd>+flecha 1 s · <kbd>espacio</kbd> reproducir · <kbd>i</kbd> inicio · <kbd>f</kbd> fin · <kbd>Intro</kbd> añadir</span></header>
<main>
<section class="card" id="clips"></section>
<section class="card" id="view">
  <img id="img" alt="fotograma">
  <div id="bar"></div>
  <input type="range" id="slider" min="0" value="0">
  <div class="row"><button class="b" data-d="-10">−1 s</button><button class="b" data-d="-1">−1</button>
  <span id="t">0.0 s</span><button class="b" data-d="1">+1</button><button class="b" data-d="10">+1 s</button>
  <button class="b" id="play">▶ Reproducir</button>
  <select id="speed" style="width:auto"><option value="1">x1</option><option value="0.5">x0.5</option><option value="0.25">x0.25</option></select></div>
</section>
<section class="card">
  <b>Nueva maniobra</b>
  <label>Tipo</label><select id="tipo"></select>
  <div class="row" style="justify-content:flex-start"><div style="flex:1"><label>Inicio (s)</label><input id="ini" type="number" step="0.1"></div>
  <div style="flex:1"><label>Fin (s)</label><input id="fin" type="number" step="0.1"></div></div>
  <div class="row" style="justify-content:flex-start"><button class="b" id="seti">Inicio = ahora (i)</button><button class="b" id="setf">Fin = ahora (f)</button></div>
  <label>Resultado</label><select id="res"><option>completada</option><option>caida</option><option>dudosa</option></select>
  <label>Confianza</label><select id="conf"><option>alta</option><option>media</option><option>baja</option></select>
  <label>Notas</label><input id="notas" type="text">
  <div class="row" style="justify-content:flex-start;margin-top:8px"><button class="b p" id="add">Añadir (Intro)</button>
  <button class="b" id="none">Clip sin maniobras / no anotable</button></div>
  <p class="muted" id="msg"></p>
  <b>Maniobras de este clip</b><table id="list"></table>
</section>
</main>
<script>
const CLIPS = __CLIPS__;
const TYPES = __TYPES__;
const FPS = __FPS__;
const KEY = 'surfread-anotar-maniobras-v1';
let store = {}; try { store = JSON.parse(localStorage.getItem(KEY) || '{}'); } catch (e) { store = {}; }
store.items = store.items || {}; store.who = store.who || '';
const $ = id => document.getElementById(id);
let ci = 0, fi = 0, timer = null;
function save(){ try { localStorage.setItem(KEY, JSON.stringify(store)); $('saved').textContent = 'guardado en este navegador'; } catch(e){ $('saved').textContent = 'no se puede guardar: descarga el CSV a menudo'; } }
TYPES.forEach(t => { const o = document.createElement('option'); o.textContent = t; $('tipo').appendChild(o); });
$('who').value = store.who; $('who').oninput = () => { store.who = $('who').value.trim(); save(); };
function items(){ const c = CLIPS[ci].name; return store.items[c] = store.items[c] || []; }
function renderClips(){ const box = $('clips'); box.innerHTML = '<b>Clips</b>';
  CLIPS.forEach((c, i) => { const b = document.createElement('button'); const it = store.items[c.name] || [];
    b.innerHTML = `${c.name.slice(0, 22)}<span class="n">${it.length ? (it[0].tipo === 'sin_maniobras' ? '—' : it.length) : ''}</span>`;
    if (i === ci) b.className = 'on'; b.onclick = () => { ci = i; fi = 0; show(); renderClips(); }; box.appendChild(b); }); }
function show(){ const c = CLIPS[ci]; $('slider').max = c.n - 1; fi = Math.max(0, Math.min(fi, c.n - 1));
  $('img').src = `frames/${encodeURIComponent(c.name)}/${String(fi).padStart(5, '0')}.jpg`; $('slider').value = fi;
  $('t').textContent = (fi / FPS).toFixed(1) + ' s'; renderList(); }
function renderList(){ const t = $('list'); const it = items(); t.innerHTML = '<tr><th>tipo</th><th>inicio</th><th>fin</th><th>res.</th><th></th></tr>';
  const bar = $('bar'); bar.innerHTML = ''; const dur = CLIPS[ci].n / FPS;
  it.forEach((m, k) => { const r = t.insertRow(); r.innerHTML = `<td>${m.tipo}</td><td>${m.ini ?? ''}</td><td>${m.fin ?? ''}</td><td>${m.res ?? ''}</td>`;
    const d = r.insertCell(); const x = document.createElement('button'); x.className = 'b'; x.textContent = '×'; x.onclick = () => { it.splice(k, 1); save(); renderList(); renderClips(); }; d.appendChild(x);
    const go = r.cells[0]; go.style.cursor = 'pointer'; go.onclick = () => { if (m.ini != null) { fi = Math.round(m.ini * FPS); show(); } };
    if (m.ini != null) { const s = document.createElement('div'); s.style.left = (100 * m.ini / dur) + '%'; s.style.width = (100 * Math.max(0.05, m.fin - m.ini) / dur) + '%'; s.title = m.tipo; bar.appendChild(s); } }); }
$('slider').oninput = e => { fi = +e.target.value; show(); };
document.querySelectorAll('[data-d]').forEach(b => b.onclick = () => { fi += +b.dataset.d; show(); });
function togglePlay(){ if (timer) { clearInterval(timer); timer = null; $('play').textContent = '▶ Reproducir'; return; }
  $('play').textContent = '❚❚ Pausa'; timer = setInterval(() => { if (fi >= CLIPS[ci].n - 1) { togglePlay(); return; } fi++; show(); }, 1000 / (FPS * +$('speed').value)); }
$('play').onclick = togglePlay;
const now = () => +(fi / FPS).toFixed(1);
$('seti').onclick = () => { $('ini').value = now(); }; $('setf').onclick = () => { $('fin').value = now(); };
function add(){ const ini = parseFloat($('ini').value), fin = parseFloat($('fin').value);
  if (isNaN(ini) || isNaN(fin) || fin <= ini) { $('msg').textContent = 'Marca inicio y fin (fin después del inicio).'; return; }
  const it = items(); if (it.length && it[0].tipo === 'sin_maniobras') it.length = 0;
  it.push({ tipo: $('tipo').value, ini, fin, res: $('res').value, conf: $('conf').value, notas: $('notas').value.trim() });
  it.sort((a, b) => (a.ini ?? 0) - (b.ini ?? 0)); $('ini').value = ''; $('fin').value = ''; $('notas').value = ''; $('msg').textContent = 'Añadida.';
  save(); renderList(); renderClips(); }
$('add').onclick = add;
$('none').onclick = () => { store.items[CLIPS[ci].name] = [{ tipo: 'sin_maniobras', notas: prompt('¿Por qué? (opcional)') || '' }]; save(); renderList(); renderClips(); };
document.addEventListener('keydown', e => { if (['INPUT', 'SELECT'].includes(document.activeElement.tagName) && e.key !== 'Enter') return;
  const step = e.shiftKey ? FPS : 1;
  if (e.key === 'ArrowRight') { fi += step; show(); e.preventDefault(); } else if (e.key === 'ArrowLeft') { fi -= step; show(); e.preventDefault(); }
  else if (e.key === ' ') { togglePlay(); e.preventDefault(); } else if (e.key === 'i') { $('seti').click(); } else if (e.key === 'f') { $('setf').click(); }
  else if (e.key === 'Enter') { add(); e.preventDefault(); } });
function csvCell(v){ v = v == null ? '' : String(v); return /[",\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }
$('dl').onclick = () => { const who = (store.who || 'anotador').replace(/[^A-Za-z0-9_-]/g, '_');
  const rows = [['clip', 'n', 'maniobra', 'inicio_s', 'fin_s', 'resultado', 'confianza', 'notas', 'anotador']];
  CLIPS.forEach(c => (store.items[c.name] || []).forEach((m, k) => { const sin = m.tipo === 'sin_maniobras';
    rows.push([c.name, sin ? '' : k + 1, sin ? 'sin_anotar' : m.tipo, m.ini, m.fin, sin ? '' : (m.tipo === 'caida' ? '' : m.res), m.conf, m.notas, who]); }));
  const blob = new Blob([rows.map(r => r.map(csvCell).join(',')).join('\n') + '\n'], { type: 'text/csv' });
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = `anotacion_propios_${who}.csv`; a.click(); };
renderClips(); show();
</script></body></html>
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--videos", type=Path, default=Path("data/propios"))
    ap.add_argument("--out", type=Path, default=Path("out/anotar_maniobras"))
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--size", type=int, default=960)
    args = ap.parse_args(argv)
    clips = []
    for video in sorted(p for p in args.videos.iterdir() if p.suffix.lower() in VIDEO_EXT):
        dst = args.out / "frames" / video.stem
        n = len(list(dst.glob("*.jpg"))) if dst.exists() else 0
        if n == 0:
            n = extract(video, dst, args.fps, args.size)
        clips.append({"name": video.stem, "n": n})
        print(f"{video.stem}: {n} fotogramas")
    page = (
        PAGE.replace("__CLIPS__", json.dumps(clips))
        .replace("__TYPES__", json.dumps(TYPES))
        .replace("__FPS__", json.dumps(args.fps))
    )
    (args.out / "index.html").write_text(page, encoding="utf-8")
    print("abre", args.out / "index.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
