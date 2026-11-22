"""Diagnostic panel: every step of the analysis of one video, in order, to check by eye.

    uv run python scripts/diagnostico.py --run data/Video_4.mov out/p4 \\
        [--marcas data/labels/anotacion_Axier.csv] [--out out/p4/diagnostico.html]

Reads what ``surfread analyze`` wrote in the run folder (track, wave, turns, manoeuvres,
phases, coach, diagnostico.json) and re-draws the wave masks of a few frames with the
same functions as the pipeline (colour masks, no SAM). Steps:

1. Surfista · 2. Su ola (its foam vs the other waves', lip) · 3. Dirección y lado ·
4. Zonas (baja / media / cresta) · 5. Trayectoria (low / high points, changes of
direction) · 6. Giros (type, why) · 7. Fases · 8. Consejos.

With ``--marcas`` (the coach annotation CSV) the coach's moments and manoeuvre types are
drawn over the timeline. One self-contained HTML file (images embedded). Only own or
consented footage may be shared (CLAUDE.md). No API calls.
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from surfread.config import load_config
from surfread.wave import keep_surfer_band, whitewater_mask

N_TILES = 6
TILE_W = 300
KIND = {"bajo": ("v", "tab:blue"), "alto": ("^", "tab:red"), "giro": ("D", "tab:green")}


def _b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def _fig_b64(fig: Any) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _num(r: dict[str, str], k: str) -> float:
    v = r.get(k, "")
    return float(v) if v not in ("", None) else float("nan")


def _label(img: np.ndarray, text: str) -> np.ndarray:
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(img, text, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                cv2.LINE_AA)  # fmt: skip
    return img


def _row(tiles: list[np.ndarray]) -> str:
    return "".join(f'<img src="{_b64(t)}">' for t in tiles)


def load_marks(path: Path | None, clip: str) -> dict[str, Any]:
    """Coach moments ``[(frame, text)]`` and manoeuvre types ``[(n, type)]`` of ``clip``."""
    out: dict[str, Any] = {"momentos": [], "tipos": [], "comentarios": []}
    if path is None:
        return out
    for r in _csv(path):
        if r["clip"] != clip:
            continue
        if r["tipo"] == "momento" and r["valor"].isdigit():
            out["momentos"].append((int(r["valor"]), f"{r['maniobra_n']}: {r['campo']}"))
        elif r["tipo"] == "maniobra" and r["campo"] == "tipo":
            out["tipos"].append((r["maniobra_n"], r["valor"]))
        elif r["tipo"] == "comentario":
            out["comentarios"].append(r["valor"])
    return out


def wave_tiles(video: Path, track: dict[int, dict[str, str]], wave: dict[int, dict[str, str]],
               frames: list[int], wcfg: dict[str, Any]) -> list[np.ndarray]:  # fmt: skip
    """Frames with the other waves' foam (red), the surfer's foam (magenta), drawn with the
    pipeline's own mask functions, and the lip the pipeline found at the surfer
    (``wave.csv`` ``lip_y``, yellow segment)."""
    cap = cv2.VideoCapture(str(video))
    tiles: list[np.ndarray] = []
    for idx in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = cap.read()
        if not ok:
            continue
        r = track[idx]
        h, w = img.shape[:2]
        s = float(wcfg["work_width_px"]) / w
        small = cv2.resize(img, (int(wcfg["work_width_px"]), round(h * s)),
                           interpolation=cv2.INTER_AREA)  # fmt: skip
        hsv = np.asarray(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), np.uint8)
        cx, cy, bw, bh = (_num(r, k) * s for k in ("cx", "cy", "w", "h"))
        box = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
        foam_all = whitewater_mask(hsv, wcfg)
        foam = keep_surfer_band(foam_all, box, wcfg)[0] if wcfg["bands"]["enabled"] else foam_all
        t = small.copy()
        drop = foam_all & ~foam
        t[drop] = (0.45 * t[drop] + np.array([0, 0, 140])).astype(np.uint8)
        t[foam] = (0.45 * t[foam] + np.array([140, 0, 140])).astype(np.uint8)
        lip_y = _num(wave.get(idx, {}), "lip_y") * s
        if np.isfinite(lip_y):
            cv2.line(t, (int(cx - 1.5 * bh), int(lip_y)), (int(cx + 1.5 * bh), int(lip_y)),
                     (0, 255, 255), 2)  # fmt: skip
        cv2.rectangle(t, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])),
                      (255, 255, 255), 1)  # fmt: skip
        dist = (box[3] - lip_y) / max(bh, 1.0)
        t = cv2.resize(t, (TILE_W, round(TILE_W * t.shape[0] / t.shape[1])))
        tiles.append(_label(t, f"#{idx}  pies-labio {dist:+.2f}"))
    cap.release()
    return tiles


def surfer_tiles(
    video: Path, track: dict[int, dict[str, str]], frames: list[int]
) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video))
    tiles = []
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        r = track[f]
        cx, cy, bw, bh = (_num(r, k) for k in ("cx", "cy", "w", "h"))
        th = max(2, img.shape[1] // 300)
        p1, p2 = (int(cx - bw / 2), int(cy - bh / 2)), (int(cx + bw / 2), int(cy + bh / 2))
        cv2.rectangle(img, p1, p2,
                      (0, 255, 255), th)  # fmt: skip
        img = cv2.resize(img, (TILE_W, round(TILE_W * img.shape[0] / img.shape[1])))
        tiles.append(
            _label(img, f"#{f}  {'detectado' if r.get('detected') == '1' else 'interpolado'}")
        )
    cap.release()
    return tiles


def timeline(wave: list[dict[str, str]], turns: list[dict[str, str]], man: list[dict[str, Any]],
             marks: dict[str, Any], rules: dict[str, Any],
             fps: float) -> tuple[str, str]:  # fmt: skip
    """(zones figure, trajectory + manoeuvres figure)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fr = np.array([int(r["frame"]) for r in wave])
    d = np.array([_num(r, "lip_dist") for r in wave])
    top, low = float(rules["top_turn"]["max_lip"]), float(rules["bottom_turn"]["min_lip"])

    def base(ax: Any) -> None:
        lo, hi = float(np.nanmax(d)) if np.isfinite(d).any() else 3.0, -1.5
        ax.axhspan(hi, top, color="tab:red", alpha=0.08, label="cresta")
        ax.axhspan(top, low, color="tab:gray", alpha=0.06, label="media")
        ax.axhspan(low, max(lo, low + 0.5), color="tab:blue", alpha=0.08, label="baja")
        ax.plot(fr, d, color="k", lw=1.2)
        ax.axhline(0, color="tab:red", lw=0.8, ls="--")
        ax.set_ylim(max(lo, low + 0.5), hi)
        ax.set_ylabel("pies bajo el labio (cuerpos)")
        ax.set_xlabel(f"fotograma ({fps:.0f} por segundo)")
        ax.grid(alpha=0.25)

    fig, ax = plt.subplots(figsize=(11, 3.2))
    base(ax)
    ax.legend(loc="upper right", fontsize=8)
    zones = _fig_b64(fig)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.2))
    base(ax)
    for m in man:
        ax.axvspan(m["start_frame"], m["end_frame"], color="tab:orange", alpha=0.15)
        ax.text((m["start_frame"] + m["end_frame"]) / 2, -1.4, m["label"], ha="center",
                va="top", fontsize=8, rotation=0, color="tab:orange")  # fmt: skip
    for t in turns:
        mk, col = KIND.get(t["tipo"], ("o", "k"))
        f = int(t["frame"])
        k = int(np.searchsorted(fr, f))
        y = d[k] if 0 <= k < len(d) and np.isfinite(d[k]) else 0.0
        ax.plot([f], [y], marker=mk, color=col, ms=8, ls="none")
    for f, txt in marks["momentos"]:
        ax.axvline(f, color="tab:purple", lw=0.9, ls=":")
        ax.text(f, max(np.nanmax(d) if np.isfinite(d).any() else 2.0, 1.5), txt, rotation=90,
                fontsize=7, color="tab:purple", va="bottom")  # fmt: skip
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], marker=m, color=c, ls="none", label=k) for k, (m, c) in KIND.items()]
    if marks["momentos"]:
        handles.append(Line2D([], [], color="tab:purple", ls=":", label="tus marcas"))
    ax.legend(handles=handles, loc="lower right", fontsize=8)
    traj = _fig_b64(fig)
    plt.close(fig)
    return zones, traj


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", nargs=2, metavar=("VIDEO", "OUTDIR"), required=True)
    ap.add_argument("--marcas", type=Path, help="coach annotation CSV (optional)")
    ap.add_argument("--out", type=Path, help="HTML file (default: OUTDIR/diagnostico.html)")
    args = ap.parse_args()
    video, run = Path(args.run[0]), Path(args.run[1])
    clip = video.stem
    wcfg, rules = load_config("wave"), load_config("rules")
    track = {int(r["frame"]): r for r in _csv(run / "track.csv")}
    wave = _csv(run / "wave.csv")
    turns = _csv(run / "turns.csv")
    man = (_json(run / "maneuvers.json") or {}).get("maneuvers", [])
    phases = (_json(run / "phases.json") or {}).get("sequences", [])
    coach = (_json(run / "coach.json") or {}).get("analisis", [])
    meta = _json(run / "diagnostico.json") or {}
    marks = load_marks(args.marcas, clip)
    fps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS) or 25.0
    det = sorted(f for f, r in track.items() if r.get("detected") == "1")
    picks = (
        [det[round((len(det) - 1) * q)] for q in np.linspace(0.03, 0.97, N_TILES)] if det else []
    )

    wave_by = {int(r["frame"]): r for r in wave}
    sec: list[str] = []
    cover = len(det) / max(1, len(track))
    sec.append(_section("1", "Surfista", f"Seguido en {len(track)} fotogramas, detectado en el "
               f"{cover:.0%}. Mira que el recuadro esté siempre sobre el mismo surfista.",
               _row(surfer_tiles(video, track, picks))))  # fmt: skip
    sec.append(_section("2", "Su ola", "Magenta: espuma de la ola que surfea. Rojo: espuma de "
               "otras olas (detrás o delante), descartada. Amarillo: labio que usa SurfRead "
               "a la altura del surfista. "
               "“pies-labio” en cuerpos (0 = en el labio, negativo = por encima).",
               _row(wave_tiles(video, track, wave_by, picks, wcfg))))  # fmt: skip
    ola, st = meta.get("ola", {}), meta.get("stance", {})
    dir_txt = {"right": "derechas (el surfista va hacia la izquierda de la imagen)",
               "left": "izquierdas (el surfista va hacia la derecha de la imagen)"}  # fmt: skip
    sec.append(_section("3", "Dirección y lado", "<ul>"
        f"<li>Ola de <b>{html.escape(dir_txt.get(ola.get('direccion', ''), '¿?'))}</b>, decidido "
        f"por <b>{html.escape(str(ola.get('fuente', '¿?')))}</b> (espuma en el mismo lado en el "
        f"{_pct(ola.get('espuma_mismo_lado'))} de los fotogramas).</li>"
        f"<li>Stance <b>{html.escape(str(st.get('valor', '¿?')))}</b> "
        f"({html.escape(str(st.get('fuente', '¿?')))}); "
        f"espejo izquierda/derecha corregido: "
        f"<b>{'sí' if st.get('espejo_corregido') else 'no'}</b>.</li>"
        f"<li>Lado: <b>{html.escape(str(ola.get('lado', '¿?')))}</b>.</li></ul>", ""))  # fmt: skip
    zones, traj = timeline(wave, turns, man, marks, rules, fps)
    valid = sum(1 for r in wave if r.get("lip_dist"))
    sec.append(_section("4", "Zonas de la ola", f"Altura de los pies respecto al labio en toda la "
               f"ola (labio encontrado en el {valid / max(1, len(wave)):.0%} de los fotogramas). "
               "Cresta, media y baja según los umbrales de las reglas.",
               f'<img class="wide" src="{zones}">'))  # fmt: skip
    sec.append(_section("5", "Trayectoria y giros", "Puntos bajos (▼), altos (▲) y cambios de "
               "dirección (◆); en naranja, los giros que reconoce SurfRead"
               + ("; en morado, tus marcas" if marks["momentos"] else "") + ".",
               f'<img class="wide" src="{traj}">'))  # fmt: skip
    rows = "".join(
        f"<tr><td>{i}</td><td><b>{html.escape(m['label'])}</b></td>"
        f"<td>{m['start_frame']}-{m['end_frame']}</td>"
        f"<td>{m['start_frame'] / fps:.1f}-{m['end_frame'] / fps:.1f} s</td>"
        f"<td>{html.escape('; '.join(m.get('rule_reasons', [])))}</td></tr>"
        for i, m in enumerate(man, 1)
    )
    coach_types = "".join(f"<li>maniobra {html.escape(n)}: <b>{html.escape(t)}</b></li>"
                          for n, t in marks["tipos"])  # fmt: skip
    coach_notes = "".join(f"<li>{html.escape(c)}</li>" for c in marks["comentarios"])
    extra = (f"<p>Tus tipos:</p><ul>{coach_types}{coach_notes}</ul>" if coach_types or coach_notes
             else "")  # fmt: skip
    sec.append(_section("6", "Tipo de giro", "Cada giro con el motivo de la regla.",
               f"<table><tr><th>#</th><th>tipo</th><th>fotogramas</th><th>tiempo</th>"
               f"<th>por qué</th></tr>{rows}</table>{extra}"))  # fmt: skip
    strips = ""
    for s in phases:
        img = next(iter(sorted((run / "debug").glob(f"phases_{s['index']:02d}_*.png"))), None)
        ph = ", ".join(f"{p['nombre']} #{p['keyframe']}" for p in s["phases"])
        strips += (
            f"<h4>{s['index']}. {html.escape(s['maniobra'])} "
            f"({s['start_frame']}-{s['end_frame']})</h4><p class=small>{html.escape(ph)}</p>"
        )
        pic = cv2.imread(str(img)) if img is not None else None
        if pic is not None:
            strips += f'<img class="wide" src="{_b64(pic)}">'
    sec.append(_section("7", "Fases", "Fotograma clave de cada fase de cada maniobra.", strips))
    tips = ""
    for a in coach:
        an = a.get("analisis", {})
        res = an.get("resumen", {})
        fases = "".join(
            f"<li><b>{html.escape(f.get('nombre', ''))}</b>: {html.escape(f.get('titulo', ''))} "
            f"({html.escape(f.get('veredicto', ''))}) — {html.escape(f.get('explicacion', ''))}"
            + (f" <i>{html.escape(f['como_mejorar'])}</i>" if f.get("como_mejorar") else "")
            + "</li>"
            for f in an.get("fases", [])
        )
        tips += (f"<h4>{a.get('secuencia')}. {html.escape(an.get('clip', {}).get('maniobra', ''))}"
                 f" · {html.escape(res.get('resultado_texto', ''))}</h4><ul>{fases}</ul>"
                 f"<p><b>Clave:</b> "
                 f"{html.escape(res.get('clave_para_mejorar', '') or '—')}</p>")  # fmt: skip
    sec.append(_section("8", "Consejos", "Lo que diría el entrenador de SurfRead.", tips))
    out = args.out or run / "diagnostico.html"
    out.write_text(PAGE.replace("{{TITLE}}", html.escape(clip)).replace("{{BODY}}", "".join(sec)),
                   encoding="utf-8")  # fmt: skip
    print(out)
    return 0


def _pct(x: Any) -> str:
    return f"{float(x):.0%}" if isinstance(x, (int, float)) else "¿?"


def _section(num: str, title: str, lead: str, body: str) -> str:
    return (f'<section id="s{num}"><h2>{num}. {html.escape(title)}</h2>'
            f'<p class="lead">{lead}</p><div class="imgs">{body}</div></section>')  # fmt: skip


PAGE = """<!doctype html><html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Diagnóstico {{TITLE}}</title>
<style>
body{font:15px system-ui,sans-serif;margin:0;background:#f6f6f4;color:#222}
nav{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:8px 16px;
display:flex;gap:12px;flex-wrap:wrap;z-index:1}nav a{color:#2b6cb0;text-decoration:none}
main{max-width:1240px;margin:0 auto;padding:0 16px 40px}h1{font-size:20px}
section{background:#fff;border:1px solid #e3e3e3;border-radius:8px;padding:12px 16px;margin:16px 0}
h2{font-size:17px;margin:0 0 6px}.lead{color:#444;margin:0 0 10px}.small{color:#666;font-size:13px}
.imgs img{max-width:100%;margin:0 4px 4px 0;border-radius:4px;vertical-align:top}
.imgs img:not(.wide){width:min(300px,100%)}img.wide{width:100%}
table{border-collapse:collapse;width:100%;font-size:14px}td,th{border-bottom:1px solid #eee;
padding:4px 6px;text-align:left;vertical-align:top}
</style>
<nav><b>{{TITLE}}</b><a href="#s1">1 Surfista</a><a href="#s2">2 Ola</a>
<a href="#s3">3 Dirección</a>
<a href="#s4">4 Zonas</a><a href="#s5">5 Trayectoria</a><a href="#s6">6 Giros</a>
<a href="#s7">7 Fases</a><a href="#s8">8 Consejos</a></nav>
<main><h1>Diagnóstico de {{TITLE}}</h1>{{BODY}}</main></html>
"""

if __name__ == "__main__":
    raise SystemExit(main())
