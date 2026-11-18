"""C3: the VLM analyst - one schema-valid, number-free analysis per manoeuvre.

For each C1 sequence Claude receives the system prompt
(``config/prompts/analista_system.md``), one crop per phase keyframe (with its frame
number), the C2 tags of that phase *with their confidence but never their internal
measurements*, the manoeuvre and the side. It must return exactly those phases
(same numbers, names and ``fotograma_clave``).

The answer is checked with the full JSON schema, for digits in user-facing text and
for the phase list. A failed answer is retried once with the list of problems; a
second failure falls back to the template analysis. Answers are cached on disk by a
hash of the request, so re-running a video does not pay twice.

A coherence check flags phases where the analyst contradicts a confident C2 tag
(says "bien" over a confident fault, or "mejorable"/"error" over a confident
strength): those go to the review queue with ``tipo: "coach"``.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import jsonschema

from surfread.coach.templates import assert_no_numbers, load_schema
from surfread.coach.traits import NO_EVALUABLE, TraitsResult
from surfread.config import REPO_ROOT, resolve_repo_path
from surfread.maneuvers.merge import replace_queue_entries
from surfread.phases import PhaseResult, Sequence
from surfread.track import MainTrack, crop_frame
from surfread.video import Frame, VideoInfo, iter_frames

PROMPT_PATH = REPO_ROOT / "config" / "prompts" / "analista_system.md"

# JSON-schema keywords the structured-output API may not accept; the full schema is
# still enforced locally with jsonschema.
_STRIP = {
    "$schema",
    "$id",
    "title",
    "maxLength",
    "minLength",
    "maxItems",
    "minItems",
    "minimum",
    "maximum",
    "description",
}


class JsonRequester(Protocol):
    """The part of the VLM client the analyst needs (``AnthropicVlm`` implements it)."""

    usage: dict[str, int]

    def request_json(
        self,
        system: str,
        content: list[dict[str, Any]],
        schema: dict[str, Any],
        effort: str,
        max_tokens: int,
    ) -> tuple[str | None, str, bool]:
        """Return (json text or None, model, refused)."""
        ...


def api_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Copy of ``schema`` without the keywords in ``_STRIP`` (recursively)."""

    def clean(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: clean(v) for k, v in node.items() if k not in _STRIP}
        if isinstance(node, list):
            return [clean(v) for v in node]
        return node

    out: dict[str, Any] = clean(copy.deepcopy(schema))
    return out


# --------------------------------------------------------------------------- request


def keyframe_crops(
    info: VideoInfo, main: MainTrack, frames: set[int], size: int, context: float
) -> dict[int, bytes]:
    """JPEG crops around the surfer for the given video frames."""
    out: dict[int, bytes] = {}
    for idx, frame in enumerate(iter_frames(info.path)):
        if idx > main.end:
            break
        if idx not in frames:
            continue
        k = idx - main.start
        side = min(context * float(main.size[k, 1]), float(min(info.width, info.height)))
        cx = min(max(float(main.center[k, 0]), side / 2), info.width - side / 2)
        cy = min(max(float(main.center[k, 1]), side / 2), info.height - side / 2)
        crop: Frame = crop_frame(frame, cx, cy, side, size)
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if ok:
            out[idx] = buf.tobytes()
    return out


def _tag_lines(seq: Sequence, traits: TraitsResult, numero: int) -> str:
    tags = traits.by_phase.get((seq.index, numero), [])
    shown = [f"{t.etiqueta} ({t.confianza:.2f})" for t in tags if t.etiqueta != NO_EVALUABLE]
    hidden = [t.grupo for t in tags if t.etiqueta == NO_EVALUABLE]
    parts = []
    if shown:
        parts.append("etiquetas detectadas: " + ", ".join(shown))
    if hidden:
        parts.append("no evaluable por el pipeline: " + ", ".join(hidden))
    return "; ".join(parts) if parts else "sin etiquetas"


def build_content(
    seq: Sequence,
    analysis_clip: dict[str, Any],
    images: dict[int, bytes],
    traits: TraitsResult,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """User message: one text + image block per phase, then the instructions."""
    import base64

    names = cfg["templates"]["phase_names"]
    content: list[dict[str, Any]] = []
    for p in seq.phases:
        content.append(
            {
                "type": "text",
                "text": f"Fase {p.numero} · {names.get(p.nombre, p.nombre)} (nombre: {p.nombre}) · "
                f"fotograma_clave {p.keyframe} · {_tag_lines(seq, traits, p.numero)}",
            }
        )
        if p.keyframe in images:
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": base64.standard_b64encode(images[p.keyframe]).decode("ascii"),
                    },
                }
            )
    listing = "\n".join(
        f"- numero {p.numero}, nombre {p.nombre}, fotograma_clave {p.keyframe}" for p in seq.phases
    )
    content.append(
        {
            "type": "text",
            "text": (
                f"Maniobra: {analysis_clip['maniobra']}. Lado: {analysis_clip['lado']}.\n"
                "Analiza la maniobra con las imágenes de arriba (una por fase, recortadas "
                "alrededor del "
                "surfista) y las etiquetas del pipeline, que son pistas con su confianza.\n"
                f"Devuelve exactamente estas fases, en este orden y con estos valores:\n{listing}\n"
                "Recuerda: ningún número ni cifra en los textos; titulares sin emojis (el vídeo ya "
                "añade ✓ o ✗ según el veredicto); explicación de una o dos frases."
            ),
        }
    )
    return content


def check_analysis(analysis: Any, seq: Sequence, schema: dict[str, Any]) -> list[str]:
    """Problems with an analyst answer (empty list = valid)."""
    problems: list[str] = []
    try:
        jsonschema.validate(analysis, schema)
    except jsonschema.ValidationError as exc:
        problems.append(f"no cumple el esquema: {exc.message}")
        return problems
    try:
        assert_no_numbers(analysis)
    except ValueError:
        problems.append("hay cifras en los textos; descríbelo sin números")
    want = [(p.numero, p.nombre, p.keyframe) for p in seq.phases]
    got = [(f["numero"], f["nombre"], f["fotograma_clave"]) for f in analysis["fases"]]
    if got != want:
        problems.append("las fases no coinciden con las pedidas (numero, nombre y fotograma_clave)")
    return problems


def _cache_key(
    model: str, system: str, content: list[dict[str, Any]], schema: dict[str, Any]
) -> str:
    h = hashlib.sha256()
    h.update(model.encode())
    h.update(system.encode())
    h.update(json.dumps(content, sort_keys=True).encode())
    h.update(json.dumps(schema, sort_keys=True).encode())
    return h.hexdigest()[:32]


# --------------------------------------------------------------------------- coherence


def coherence_issues(
    analysis: dict[str, Any], seq: Sequence, traits: TraitsResult, cfg: dict[str, Any]
) -> list[dict[str, Any]]:
    """Phases where the analyst contradicts a confident C2 tag."""
    tags_cfg = cfg["templates"]["tags"]
    thr = float(cfg["analyst"]["coherence_min_conf"])
    issues: list[dict[str, Any]] = []
    for fase in analysis["fases"]:
        tags = traits.by_phase.get((seq.index, int(fase["numero"])), [])
        verdict = fase["veredicto"]
        for t in tags:
            if t.etiqueta not in tags_cfg or t.confianza < thr:
                continue
            positive = tags_cfg[t.etiqueta]["veredicto"] == "bien"
            if (verdict == "bien" and not positive) or (
                verdict in ("mejorable", "error") and positive
            ):
                issues.append(
                    {
                        "secuencia": seq.index,
                        "fase": int(fase["numero"]),
                        "nombre": fase["nombre"],
                        "fotograma_clave": int(fase["fotograma_clave"]),
                        "veredicto_vlm": verdict,
                        "titulo_vlm": fase["titulo"],
                        "etiqueta": t.etiqueta,
                        "confianza": t.confianza,
                        "note": f"el VLM dice '{verdict}' pero '{t.etiqueta}' es fiable",
                    }
                )
    return issues


# --------------------------------------------------------------------------- run


@dataclass
class AnalystResult:
    """C3 output: one analysis per sequence and where it came from."""

    analyses: list[dict[str, Any]]
    sources: list[str]  # vlm | vlm_cache | plantillas
    notes: list[str] = field(default_factory=list)
    issues: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    n_review: int = 0


def analyze_sequence(
    client: JsonRequester,
    model: str,
    seq: Sequence,
    template: dict[str, Any],
    images: dict[int, bytes],
    traits: TraitsResult,
    cfg: dict[str, Any],
    cache_dir: Path | None,
) -> tuple[dict[str, Any] | None, str, str]:
    """(analysis or None, source, note) for one sequence."""
    ac = cfg["analyst"]
    system = PROMPT_PATH.read_text(encoding="utf-8")
    full = load_schema()
    schema = api_schema(full)
    content = build_content(seq, template["clip"], images, traits, cfg)
    key = _cache_key(model, system, content, schema)
    cached = cache_dir / f"{key}.json" if cache_dir is not None else None
    if cached is not None and cached.is_file():
        data = json.loads(cached.read_text(encoding="utf-8"))
        if not check_analysis(data, seq, full):
            return data, "vlm_cache", ""
    attempt = content
    problems: list[str] = []
    for _ in range(1 + int(ac["retries"])):
        text, _model, refused = client.request_json(
            system, attempt, schema, str(ac["effort"]), int(ac["max_tokens"])
        )
        if refused:
            return None, "plantillas", "el modelo rechazó la petición"
        if text is None:
            return None, "plantillas", "sin respuesta del modelo"
        try:
            data = json.loads(text)
        except ValueError:
            problems = ["la respuesta no es JSON válido"]
        else:
            problems = check_analysis(data, seq, full)
            if not problems:
                if cached is not None:
                    cached.parent.mkdir(parents=True, exist_ok=True)
                    cached.write_text(
                        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                return data, "vlm", ""
        attempt = [
            *content,
            {
                "type": "text",
                "text": "Tu respuesta anterior no era válida: "
                + "; ".join(problems)
                + ". Corrígelo.",
            },
        ]
    return None, "plantillas", "respuesta inválida tras reintentar: " + "; ".join(problems)


def run_analyst(
    info: VideoInfo,
    cfg: dict[str, Any],
    main: MainTrack,
    phases: PhaseResult,
    traits: TraitsResult,
    templates: list[dict[str, Any]],
    client: JsonRequester | None,
    model: str,
    review_queue: Path | None,
) -> AnalystResult:
    """Analyse every sequence with the VLM, falling back to ``templates``."""
    if client is None:
        return AnalystResult(list(templates), ["plantillas"] * len(templates))
    ac = cfg["analyst"]
    frames = {p.keyframe for s in phases.sequences for p in s.phases}
    images = keyframe_crops(info, main, frames, int(ac["image_px"]), float(ac["context_scale"]))
    cache_dir = resolve_repo_path(str(ac["cache_dir"])) if ac.get("cache_dir") else None
    res = AnalystResult([], [])
    before = dict(client.usage)
    for seq, tmpl in zip(phases.sequences, templates, strict=True):
        analysis, source, note = analyze_sequence(
            client, model, seq, tmpl, images, traits, cfg, cache_dir
        )
        if analysis is None:
            res.analyses.append(tmpl)
            res.sources.append("plantillas")
            res.notes.append(f"secuencia {seq.index}: {note}")
            continue
        res.analyses.append(analysis)
        res.sources.append(source)
        res.issues += coherence_issues(analysis, seq, traits, cfg)
    res.usage = {k: int(client.usage.get(k, 0)) - int(before.get(k, 0)) for k in client.usage}
    if review_queue is not None:
        entries = [{"video": str(info.path), **i} for i in res.issues]
        res.n_review = replace_queue_entries(
            review_queue, info.path, "coach", entries, ("secuencia", "fase", "etiqueta")
        )
    return res
