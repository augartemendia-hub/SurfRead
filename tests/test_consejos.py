"""The coaching table (config/knowledge/consejos.yaml) and coach-mode switches."""

from __future__ import annotations

import re
from typing import Any

import pytest

from surfread.cli import build_parser, use_coach_vlm
from surfread.coach.consejos import load_consejos, phase_ideal, resolve_tag
from surfread.coach.templates import load_schema
from surfread.config import load_config

DIGIT = re.compile(r"\d")
TEXT_KEYS = ("has_hecho", "deberia", "consejo", "ejercicio", "bien", "ideal", "titulo")


@pytest.fixture(scope="module")
def cfg() -> dict[str, Any]:
    return load_config("coach")


@pytest.fixture(scope="module")
def table(cfg: dict[str, Any]) -> dict[str, Any]:
    t = load_consejos(cfg)
    assert t, "consejos.yaml not found"
    return t


def _walk(node: Any, key: str = "") -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if isinstance(node, dict):
        for k, v in node.items():
            out += _walk(v, str(k))
    elif isinstance(node, list):
        for v in node:
            out += _walk(v, key)
    elif isinstance(node, str) and key in TEXT_KEYS:
        out.append((key, node))
    return out


def _entries(table: dict[str, Any]) -> list[tuple[str, str, str]]:
    """(manoeuvre, phase, tag) for every tag entry in the table."""
    out = []
    for m, mv in (table.get("maniobras") or {}).items():
        for f, fv in (mv.get("fases") or {}).items():
            out += [(m, f, k) for k in fv if k != "ideal"]
    return out


def test_no_numbers_anywhere(table: dict[str, Any]) -> None:
    bad = [t for _, t in _walk(table) if DIGIT.search(t)]
    assert not bad, bad[:3]


def test_tags_and_phases_exist(table: dict[str, Any], cfg: dict[str, Any]) -> None:
    tags = set(cfg["templates"]["tags"])
    phases = cfg["phases"]
    for m, f, tag in _entries(table):
        assert tag in tags, (m, f, tag)
        assert f in phases.get(m, []), (m, f)
    for tag in table.get("comun") or {}:
        assert tag in tags
    for m, mv in table["maniobras"].items():
        if "hereda" in mv:
            assert mv["hereda"] in table["maniobras"], m


def test_resolved_texts_fit_the_schema(table: dict[str, Any], cfg: dict[str, Any]) -> None:
    fase = load_schema()["properties"]["fases"]["items"]["properties"]
    for m, f, tag in _entries(table):
        for side in ("frontside", "backside", None):
            for seed in range(3):
                r = resolve_tag(tag, f, m, side, cfg, seed)
                assert len(r["titulo"]) <= fase["titulo"]["maxLength"]
                assert len(r["explicacion"]) <= fase["explicacion"]["maxLength"], (m, f, tag)
                assert len(r.get("como_mejorar", "")) <= fase["como_mejorar"]["maxLength"]
                if r["veredicto"] != "bien":
                    assert r.get("como_mejorar"), (m, f, tag)


def test_specific_beats_generic(cfg: dict[str, Any]) -> None:
    generic = cfg["templates"]["tags"]["cadera_alta_en_compresion"]["explicacion"]
    r = resolve_tag("cadera_alta_en_compresion", "compresion", "snap", None, cfg, 0)
    assert r["explicacion"] != generic and "snap" in r["explicacion"]
    inherited = resolve_tag("cadera_alta_en_compresion", "compresion", "reentry", None, cfg, 0)
    assert "reentry" in inherited["explicacion"] and "snap" not in inherited["explicacion"]
    assert "{" not in inherited["explicacion"]


def test_side_override_and_inheritance(cfg: dict[str, Any]) -> None:
    front = resolve_tag("peso_fuera_de_curva", "giro", "snap", "frontside", cfg, 0)
    back = resolve_tag("peso_fuera_de_curva", "giro", "snap", "backside", cfg, 0)
    assert front["como_mejorar"] != back["como_mejorar"]
    inherited = resolve_tag("contrarrotacion", "giro", "reentry", None, cfg, 0)
    snap = resolve_tag("contrarrotacion", "giro", "snap", None, cfg, 0)
    assert inherited["explicacion"] == snap["explicacion"].replace("snap", "reentry")
    assert phase_ideal("transicion", "carving", cfg) == phase_ideal("transicion", "cutback", cfg)


def test_variants_are_deterministic(cfg: dict[str, Any]) -> None:
    a = resolve_tag("contrarrotacion", "giro", "snap", None, cfg, 0)
    b = resolve_tag("contrarrotacion", "giro", "snap", None, cfg, 1)
    assert a == resolve_tag("contrarrotacion", "giro", "snap", None, cfg, 0)
    assert a["explicacion"] != b["explicacion"]


def test_disabled_table_falls_back(cfg: dict[str, Any]) -> None:
    off = {**cfg, "templates": {**cfg["templates"], "consejos": ""}}
    r = resolve_tag("cadera_alta_en_compresion", "compresion", "snap", None, off, 0)
    assert r == cfg["templates"]["tags"]["cadera_alta_en_compresion"]


def test_coach_vlm_default_off(cfg: dict[str, Any]) -> None:
    assert use_coach_vlm(cfg) is False
    assert use_coach_vlm(cfg, "on") is True
    args = build_parser().parse_args(["analyze", "x.mp4", "--out", "o", "--coach-vlm", "on"])
    assert args.coach_vlm == "on"
