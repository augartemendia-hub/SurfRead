"""Template mode: build the analysis JSON (``config/schemas/analisis.schema.json``) from
the C1 phases and C2 traits, with Spanish phrases from ``config/knowledge/consejos.yaml``
(per manoeuvre, phase and side; see :mod:`surfread.coach.consejos`) on top of the generic
ones in ``config/coach.yaml``.

Used directly before the VLM analyst exists (C4) and as its fallback afterwards (C3).
Rules:

- one headline per phase: the most confident tag above ``templates.min_conf_show``;
  a phase whose groups are all ``no_evaluable`` says so; a phase with nothing to fix
  gets a neutral "bien";
- the drawings are the headline's only (at most three);
- the summary lists up to three strengths, ONE key to improve (the most confident
  problem of the earliest phase, then the most confident) and an exercise;
- no digits anywhere in the user-facing text (checked by :func:`assert_no_numbers`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import jsonschema

from surfread.coach.consejos import phase_ideal, phase_rank, resolve_tag
from surfread.coach.traits import NO_EVALUABLE, Trait, TraitsResult
from surfread.config import REPO_ROOT
from surfread.phases import PhaseResult, Sequence

SCHEMA_PATH = REPO_ROOT / "config" / "schemas" / "analisis.schema.json"
TEXT_FIELDS = ("titulo", "explicacion", "como_mejorar", "comparacion_referencia", "etiqueta")
_DIGIT = re.compile(r"\d")


def load_schema() -> dict[str, Any]:
    """The analysis JSON schema."""
    data: dict[str, Any] = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    return data


def user_texts(analysis: dict[str, Any]) -> list[str]:
    """Every string a user will read in an analysis."""
    out: list[str] = []
    for f in analysis.get("fases", []):
        out += [str(f[k]) for k in TEXT_FIELDS if k in f]
        out += [str(d["etiqueta"]) for d in f.get("dibujar", []) if "etiqueta" in d]
    r = analysis.get("resumen", {})
    out += [str(r["resultado_texto"])] if "resultado_texto" in r else []
    out += [str(x) for x in r.get("lo_que_haces_bien", [])]
    out += [str(r[k]) for k in ("clave_para_mejorar", "ejercicio_proxima_sesion") if k in r]
    return out


def assert_no_numbers(analysis: dict[str, Any]) -> None:
    """Raise ValueError if any user-facing text contains a digit."""
    bad = [t for t in user_texts(analysis) if _DIGIT.search(t)]
    if bad:
        raise ValueError(f"numbers in user-facing text: {bad[:3]}")


def validate(analysis: dict[str, Any]) -> None:
    """Schema + no-numbers check (raises on failure)."""
    jsonschema.validate(analysis, load_schema())
    assert_no_numbers(analysis)


def _side(side: str | None) -> str:
    return side if side in ("frontside", "backside") else "desconocido"


def no_evaluable_text(reasons: list[str], cfg: dict[str, Any]) -> str:
    """User text for a phase that cannot be judged, from the internal reasons."""
    ne = cfg["templates"]["no_evaluable"]
    table: dict[str, str] = dict(ne.get("reasons") or {})
    for reason in reasons:
        for key, text in table.items():
            if key in reason:
                return text
    return str(ne["explicacion"])


def phase_entry(
    numero: int,
    nombre: str,
    keyframe: int,
    traits: list[Trait],
    cfg: dict[str, Any],
    maniobra: str | None = None,
    side: str | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """One ``fases[]`` element from the traits of that phase."""
    tc = cfg["templates"]
    tags = tc["tags"]
    shown = sorted(
        (t for t in traits if t.etiqueta in tags and t.confianza >= float(tc["min_conf_show"])),
        key=lambda t: t.confianza,
        reverse=True,
    )
    entry: dict[str, Any] = {"numero": numero, "nombre": nombre, "fotograma_clave": int(keyframe)}
    if shown:
        head = resolve_tag(shown[0].etiqueta, nombre, maniobra, side, cfg, seed)
        entry.update(
            titulo=head["titulo"], veredicto=head["veredicto"], explicacion=head["explicacion"]
        )
        if "como_mejorar" in head:
            entry["como_mejorar"] = head["como_mejorar"]
        # Only what the headline explains is drawn: a drawing without its text confuses.
        entry["dibujar"] = [dict(d) for d in head.get("dibujar", [])][:3]
        return entry
    nice = str(tc["phase_names"].get(nombre, nombre))
    if traits and all(t.etiqueta == NO_EVALUABLE for t in traits):
        ne = tc["no_evaluable"]
        entry.update(
            titulo=ne["titulo"],
            veredicto="no_evaluable",
            explicacion=no_evaluable_text([t.motivo for t in traits], cfg),
            dibujar=[],
        )
        return entry
    ideal = phase_ideal(nombre, maniobra, cfg)
    nothing = str(tc["nothing_to_fix"]["explicacion"])
    entry.update(
        titulo=nice.upper()[:30],
        veredicto="bien",
        explicacion=f"{nothing} Lo que se busca aquí: {ideal[0].lower()}{ideal[1:]}"
        if ideal
        else nothing,
        dibujar=[{"tipo": "esqueleto", "parte": "cuerpo_completo", "color": "blanco"}],
    )
    return entry


def sequence_analysis(
    seq: Sequence, traits: TraitsResult, side: str | None, cfg: dict[str, Any]
) -> dict[str, Any]:
    """Full schema-valid analysis of one sequence in template mode."""
    tc = cfg["templates"]
    tags = tc["tags"]

    def seed(numero: int) -> int:
        return seq.index * 7 + numero

    fases = [
        phase_entry(
            p.numero,
            p.nombre,
            p.keyframe,
            traits.by_phase.get((seq.index, p.numero), []),
            cfg,
            seq.maniobra,
            side,
            seed(p.numero),
        )
        for p in seq.phases
    ]
    min_conf = float(tc["min_conf_show"])
    # (phase, trait, resolved texts) for every shown tag of the sequence
    seen = [
        (p, t, resolve_tag(t.etiqueta, p.nombre, seq.maniobra, side, cfg, seed(p.numero)))
        for p in seq.phases
        for t in traits.by_phase.get((seq.index, p.numero), [])
        if t.etiqueta in tags and t.confianza >= min_conf
    ]
    good = sorted(
        (x for x in seen if x[2].get("veredicto") == "bien"),
        key=lambda x: x[1].confianza,
        reverse=True,
    )
    bad = sorted(
        (x for x in seen if x[2].get("veredicto") != "bien" and x[2].get("como_mejorar")),
        key=lambda x: (phase_rank(x[0].nombre, cfg), x[0].numero, -x[1].confianza),
    )
    strengths: list[str] = []
    for _p, _t, texts in good:
        text = str(texts.get("bien", ""))
        if text and text not in strengths:
            strengths.append(text)
    resumen: dict[str, Any] = {
        "lo_que_haces_bien": strengths[:3] or [str(tc["default_strength"])],
        "clave_para_mejorar": str(bad[0][2]["como_mejorar"]) if bad else str(tc["default_key"]),
        "ejercicio_proxima_sesion": str(bad[0][2].get("ejercicio", tc["default_exercise"]))
        if bad
        else str(tc["default_exercise"]),
    }
    maniobra = (
        seq.maniobra
        if seq.maniobra in load_schema()["properties"]["clip"]["properties"]["maniobra"]["enum"]
        else "otra"
    )
    analysis = {
        "clip": {"maniobra": maniobra, "lado": _side(side)},
        "fases": fases,
        "resumen": resumen,
    }
    validate(analysis)
    return analysis


def template_analyses(
    phases: PhaseResult, traits: TraitsResult, side: str | None, cfg: dict[str, Any]
) -> list[dict[str, Any]]:
    """Template analysis for every sequence."""
    return [sequence_analysis(s, traits, side, cfg) for s in phases.sequences]


def outcome_text(resultado: str, fase: str, cfg: dict[str, Any]) -> str:
    """User text of an outcome (R6), e.g. "Caída en la recepción"."""
    tc = cfg["templates"]
    art = dict(tc.get("fase_articulo") or {}).get(fase) or f"la {fase.replace('_', ' ')}"
    return str(tc["resultado"][resultado]).format(fase=art)


def _phase_strengths(
    seq: Sequence, fase: str, traits: TraitsResult | None, side: str | None, cfg: dict[str, Any]
) -> set[str]:
    """The "bien" texts of the tags of phase ``fase`` of ``seq`` (any variant)."""
    out: set[str] = set()
    if traits is None:
        return out
    for p in seq.phases:
        if p.nombre != fase:
            continue
        for t in traits.by_phase.get((seq.index, p.numero), []):
            for k in range(8):  # every deterministic variant of the text
                txt = resolve_tag(t.etiqueta, p.nombre, seq.maniobra, side, cfg, k).get("bien")
                if txt:
                    out.add(str(txt))
    return out


def apply_outcomes(
    analyses: list[dict[str, Any]],
    phases: PhaseResult,
    outcomes: dict[int, Any],
    cfg: dict[str, Any],
    traits: TraitsResult | None = None,
    side: str | None = None,
) -> None:
    """R6: put each sequence's outcome first in its summary (in place, any source).

    After a fall, strengths that claim the manoeuvre was completed, and those that come
    from the phase where the surfer falls (``traits``), are dropped."""
    tc = cfg["templates"]
    for seq, a in zip(phases.sequences, analyses, strict=True):
        out = outcomes.get(seq.index)
        if out is None:
            continue
        r = a.setdefault("resumen", {})
        texto = outcome_text(out.resultado, out.fase, cfg)
        rest = {k: v for k, v in r.items() if k not in ("resultado", "resultado_texto")}
        if out.resultado == "caida":
            drop = _phase_strengths(seq, out.fase, traits, side, cfg)
            good = [
                g for g in rest.get("lo_que_haces_bien", [])
                if "ompleta" not in str(g) and str(g) not in drop
            ]  # fmt: skip
            rest["lo_que_haces_bien"] = good or [str(tc["default_strength_caida"])]
        a["resumen"] = {"resultado": out.resultado, "resultado_texto": texto, **rest}
        validate(a)


def write_coach_json(
    path: Path,
    phases: PhaseResult,
    analyses: list[dict[str, Any]],
    sources: list[str] | str,
    usage: dict[str, int] | None = None,
    notes: list[str] | None = None,
) -> Path:
    """``coach.json``: per sequence its source (plantillas | vlm | vlm_cache) and analysis."""
    srcs = [sources] * len(analyses) if isinstance(sources, str) else sources
    data: dict[str, Any] = {
        "analisis": [
            {"secuencia": s.index, "fuente": src, "analisis": a}
            for s, a, src in zip(phases.sequences, analyses, srcs, strict=True)
        ]
    }
    if usage:
        data["uso"] = usage
    if notes:
        data["notas"] = notes
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
