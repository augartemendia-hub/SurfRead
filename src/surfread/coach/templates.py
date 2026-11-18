"""Template mode: build the analysis JSON (``config/schemas/analisis.schema.json``) from
the C1 phases and C2 traits, with Spanish phrases from ``config/coach.yaml``.

Used directly before the VLM analyst exists (C4) and as its fallback afterwards (C3).
Rules:

- one headline per phase: the most confident tag above ``templates.min_conf_show``;
  a phase whose groups are all ``no_evaluable`` says so; a phase with nothing to fix
  gets a neutral "bien";
- at most three drawing elements per phase (the headline's, then the next tag's);
- the summary lists up to three strengths, ONE key to improve (the most confident
  problem) and an exercise;
- no digits anywhere in the user-facing text (checked by :func:`assert_no_numbers`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import jsonschema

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
    numero: int, nombre: str, keyframe: int, traits: list[Trait], cfg: dict[str, Any]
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
        head = tags[shown[0].etiqueta]
        entry.update(
            titulo=head["titulo"], veredicto=head["veredicto"], explicacion=head["explicacion"]
        )
        if "como_mejorar" in head:
            entry["como_mejorar"] = head["como_mejorar"]
        draw = [dict(d) for d in head.get("dibujar", [])]
        for extra in shown[1:]:
            draw += [dict(d) for d in tags[extra.etiqueta].get("dibujar", [])[:1]]
        entry["dibujar"] = draw[:3]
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
    entry.update(
        titulo=nice.upper()[:30],
        veredicto="bien",
        explicacion=tc["nothing_to_fix"]["explicacion"],
        dibujar=[{"tipo": "esqueleto", "parte": "cuerpo_completo", "color": "blanco"}],
    )
    return entry


def sequence_analysis(
    seq: Sequence, traits: TraitsResult, side: str | None, cfg: dict[str, Any]
) -> dict[str, Any]:
    """Full schema-valid analysis of one sequence in template mode."""
    tc = cfg["templates"]
    tags = tc["tags"]
    fases = [
        phase_entry(
            p.numero, p.nombre, p.keyframe, traits.by_phase.get((seq.index, p.numero), []), cfg
        )
        for p in seq.phases
    ]
    min_conf = float(tc["min_conf_show"])
    seen = [
        t
        for p in seq.phases
        for t in traits.by_phase.get((seq.index, p.numero), [])
        if t.etiqueta in tags and t.confianza >= min_conf
    ]
    good = sorted(
        (t for t in seen if tags[t.etiqueta]["veredicto"] == "bien"),
        key=lambda t: t.confianza,
        reverse=True,
    )
    bad = sorted(
        (t for t in seen if tags[t.etiqueta]["veredicto"] != "bien"),
        key=lambda t: t.confianza,
        reverse=True,
    )
    strengths: list[str] = []
    for t in good:
        text = str(tags[t.etiqueta].get("bien", ""))
        if text and text not in strengths:
            strengths.append(text)
    resumen: dict[str, Any] = {
        "lo_que_haces_bien": strengths[:3] or [str(tc["default_strength"])],
        "clave_para_mejorar": str(tags[bad[0].etiqueta]["como_mejorar"])
        if bad
        else str(tc["default_key"]),
        "ejercicio_proxima_sesion": str(
            tags[bad[0].etiqueta].get("ejercicio", tc["default_exercise"])
        )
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
