from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

import surfread.coach.analyst as analyst_mod
from surfread.coach.analyst import (
    analyze_sequence,
    api_schema,
    build_content,
    check_analysis,
    coherence_issues,
    run_analyst,
)
from surfread.coach.templates import load_schema, sequence_analysis
from surfread.coach.traits import NO_EVALUABLE, Trait, TraitsResult
from surfread.config import REPO_ROOT, load_config
from surfread.phases import Phase, PhaseResult, Sequence

EXAMPLE = json.loads((REPO_ROOT / "docs" / "examples" / "snap_backside_ejemplo.json").read_text())


@pytest.fixture()
def cfg() -> dict[str, Any]:
    c = load_config("coach")
    c["analyst"]["cache_dir"] = ""
    return c


def _seq(index: int = 1) -> Sequence:
    names = ["compresion", "bottom_turn", "subida_al_labio", "giro", "recepcion"]
    phases = [
        Phase(i + 1, n, 100 + 10 * i, 109 + 10 * i, 105 + 10 * i, "t") for i, n in enumerate(names)
    ]
    return Sequence(index, "snap", [1, 2], ["bottom_turn", "snap"], 100, 149, phases)


def _traits() -> TraitsResult:
    return TraitsResult(
        {
            (1, 1): [Trait("compresion", "buena_compresion", 0.9, medidas={"ratio_cadera": 0.51})],
            (1, 4): [Trait("brazo_trasero", NO_EVALUABLE, 0.0, "cuerpo invertido")],
        }
    )


def adapt(example: dict[str, Any], seq: Sequence) -> dict[str, Any]:
    """The golden example re-mapped onto the requested phases (what a good answer looks like)."""
    a = copy.deepcopy(example)
    src = a["fases"]
    a["fases"] = []
    for i, p in enumerate(seq.phases):
        f = copy.deepcopy(src[i % len(src)])
        f.update(numero=p.numero, nombre=p.nombre, fotograma_clave=p.keyframe)
        a["fases"].append(f)
    return a


class FakeClient:
    """Mock VLM: returns the queued answers in order and records every request."""

    def __init__(self, *answers: str | None, refuse: bool = False) -> None:
        self.answers = list(answers)
        self.refuse = refuse
        self.calls: list[list[dict[str, Any]]] = []
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}

    def request_json(
        self,
        system: str,
        content: list[dict[str, Any]],
        schema: dict[str, Any],
        effort: str,
        max_tokens: int,
    ) -> tuple[str | None, str, bool]:
        assert "maxLength" not in json.dumps(schema)  # API schema is simplified
        assert "Nada de números" in system  # the analyst prompt is the system prompt
        self.calls.append(content)
        self.usage["calls"] += 1
        self.usage["input_tokens"] += 1000
        self.usage["output_tokens"] += 500
        if self.refuse:
            return None, "fake", True
        return (self.answers.pop(0) if self.answers else None), "fake", False


def _template(cfg: dict[str, Any]) -> dict[str, Any]:
    return sequence_analysis(_seq(), _traits(), "backside", cfg)


def test_api_schema_keeps_structure() -> None:
    s = api_schema(load_schema())
    text = json.dumps(s)
    assert "maxLength" not in text and "$schema" not in text and "minimum" not in text
    assert s["required"] == ["clip", "fases", "resumen"]
    assert "enum" in s["properties"]["clip"]["properties"]["maniobra"]


def test_content_has_tags_but_no_internal_measurements(cfg: dict[str, Any]) -> None:
    content = build_content(
        _seq(), {"maniobra": "snap", "lado": "backside"}, {105: b"jpg"}, _traits(), cfg
    )
    text = json.dumps(content, ensure_ascii=False)
    assert "buena_compresion (0.90)" in text and "ratio_cadera" not in text
    assert "no evaluable por el pipeline: brazo_trasero" in text
    assert sum(1 for b in content if b["type"] == "image") == 1
    assert "fotograma_clave 145" in content[-1]["text"]


def test_good_answer_is_used(cfg: dict[str, Any]) -> None:
    good = adapt(EXAMPLE, _seq())
    client = FakeClient(json.dumps(good))
    a, source, _ = analyze_sequence(client, "m", _seq(), _template(cfg), {}, _traits(), cfg, None)
    assert source == "vlm" and a == good and len(client.calls) == 1


def test_raw_example_has_wrong_keyframes_then_falls_back(cfg: dict[str, Any]) -> None:
    client = FakeClient(json.dumps(EXAMPLE), json.dumps(EXAMPLE))
    a, source, note = analyze_sequence(
        client, "m", _seq(), _template(cfg), {}, _traits(), cfg, None
    )
    assert a is None and source == "plantillas" and "no coinciden" in note
    assert len(client.calls) == 2  # one retry
    assert "no era válida" in client.calls[1][-1]["text"]


def test_numbers_trigger_a_retry(cfg: dict[str, Any]) -> None:
    bad = adapt(EXAMPLE, _seq())
    bad["fases"][0]["explicacion"] = "La cadera baja 20 cm."
    good = adapt(EXAMPLE, _seq())
    client = FakeClient(json.dumps(bad), json.dumps(good))
    a, source, _ = analyze_sequence(client, "m", _seq(), _template(cfg), {}, _traits(), cfg, None)
    assert source == "vlm" and a == good
    assert "cifras" in client.calls[1][-1]["text"]


def test_refusal_and_invalid_json(cfg: dict[str, Any]) -> None:
    a, source, note = analyze_sequence(
        FakeClient(refuse=True), "m", _seq(), _template(cfg), {}, _traits(), cfg, None
    )
    assert a is None and source == "plantillas" and "rechaz" in note
    a, source, _ = analyze_sequence(
        FakeClient("no json", "{}"), "m", _seq(), _template(cfg), {}, _traits(), cfg, None
    )
    assert a is None and source == "plantillas"


def test_cache_avoids_a_second_call(cfg: dict[str, Any], tmp_path: Path) -> None:
    good = json.dumps(adapt(EXAMPLE, _seq()))
    first = FakeClient(good)
    analyze_sequence(first, "m", _seq(), _template(cfg), {}, _traits(), cfg, tmp_path)
    second = FakeClient()
    a, source, _ = analyze_sequence(
        second, "m", _seq(), _template(cfg), {}, _traits(), cfg, tmp_path
    )
    assert source == "vlm_cache" and a is not None and second.calls == []


def test_coherence_flags_contradictions(cfg: dict[str, Any]) -> None:
    a = adapt(EXAMPLE, _seq())  # phase 1 says "mejorable" (BRAZO ALTO)
    issues = coherence_issues(a, _seq(), _traits(), cfg)
    assert len(issues) == 1 and issues[0]["etiqueta"] == "buena_compresion"
    a["fases"][0]["veredicto"] = "bien"
    assert coherence_issues(a, _seq(), _traits(), cfg) == []


def test_run_analyst_sources_queue_and_usage(
    cfg: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(analyst_mod, "keyframe_crops", lambda *a, **k: {})
    seqs = [_seq(1), _seq(2)]
    traits = _traits()
    templates = [sequence_analysis(s, traits, "backside", cfg) for s in seqs]
    queue = tmp_path / "queue.jsonl"
    queue.write_text(json.dumps({"video": "v.mp4", "start_frame": 1, "end_frame": 2}) + "\n")
    client = FakeClient(json.dumps(adapt(EXAMPLE, seqs[0])), "bad", "bad")
    info = type("Info", (), {"path": Path("v.mp4")})()
    res = run_analyst(info, cfg, None, PhaseResult(seqs), traits, templates, client, "m", queue)  # type: ignore[arg-type]
    assert res.sources == ["vlm", "plantillas"]
    assert res.analyses[1] == templates[1]
    assert res.usage == {"calls": 3, "input_tokens": 3000, "output_tokens": 1500}
    lines = [json.loads(x) for x in queue.read_text().splitlines()]
    assert len(lines) == 2 and lines[0].get("tipo", "maniobra") == "maniobra"
    assert lines[1]["tipo"] == "coach" and lines[1]["etiqueta"] == "buena_compresion"
    for a in res.analyses:
        assert check_analysis(a, seqs[res.analyses.index(a)], load_schema()) == []


def test_without_client_templates_are_used(cfg: dict[str, Any]) -> None:
    templates = [_template(cfg)]
    res = run_analyst(None, cfg, None, PhaseResult([_seq()]), _traits(), templates, None, "", None)  # type: ignore[arg-type]
    assert res.sources == ["plantillas"] and res.analyses == templates
