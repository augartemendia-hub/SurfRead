"""Coaching table (``config/knowledge/consejos.yaml``): texts per manoeuvre, phase and tag.

Template mode looks a tag up from the most specific to the most general level::

    maniobras[m].fases[fase][tag] → maniobras[m].comun[tag] → (``hereda`` chain)
    → comun[tag] → coach.yaml templates.tags[tag]

and builds the user texts as ``explicacion = has_hecho + deberia`` ("what you did" +
"what should happen") and ``como_mejorar = consejo``. ``por_lado`` overrides fields
for frontside/backside. List values are variants, picked deterministically from a seed
so the same video always gives the same text and consecutive waves do not repeat it.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import yaml

from surfread.config import resolve_repo_path

DEFAULT_PATH = "config/knowledge/consejos.yaml"
COPY_FIELDS = ("titulo", "veredicto", "ejercicio", "bien")


@lru_cache(maxsize=4)
def _load(path: str) -> dict[str, Any]:
    p = resolve_repo_path(path)
    if not p.exists():
        return {}
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def load_consejos(cfg: dict[str, Any]) -> dict[str, Any]:
    """The coaching table named by ``templates.consejos`` (empty string → disabled)."""
    path = cfg.get("templates", {}).get("consejos", DEFAULT_PATH)
    return _load(str(path)) if path else {}


def _chain(table: dict[str, Any], maniobra: str | None) -> list[dict[str, Any]]:
    """The manoeuvre and its ``hereda`` ancestors, most specific first."""
    out: list[dict[str, Any]] = []
    name = maniobra
    mans = table.get("maniobras") or {}
    while name and name in mans and len(out) < 5:
        m = mans[name] or {}
        out.append(m)
        name = m.get("hereda")
    return out


def pick(value: Any, seed: int) -> Any:
    """One variant of a list value (deterministic), or the value itself."""
    if isinstance(value, list) and value and not isinstance(value[0], dict):
        return value[seed % len(value)]
    return value


def resolve_tag(
    tag: str,
    fase: str,
    maniobra: str | None,
    side: str | None,
    cfg: dict[str, Any],
    seed: int = 0,
) -> dict[str, Any]:
    """Texts and drawings for ``tag`` in ``fase`` of ``maniobra`` (coach.yaml as base)."""
    base: dict[str, Any] = dict(cfg["templates"]["tags"].get(tag, {}))
    table = load_consejos(cfg)
    if not table:
        return base
    layers: list[dict[str, Any] | None] = [(table.get("comun") or {}).get(tag)]
    for m in reversed(_chain(table, maniobra)):
        layers.append((m.get("comun") or {}).get(tag))
        layers.append(((m.get("fases") or {}).get(fase) or {}).get(tag))
    merged: dict[str, Any] = {}
    for layer in layers:
        if layer:
            merged.update(layer)
    por_lado = merged.pop("por_lado", None) or {}
    if side in por_lado:
        merged.update(por_lado[side] or {})
    name = str(cfg["templates"].get("maneuver_names", {}).get(maniobra or "", "maniobra"))

    def fill(text: Any) -> str:
        return str(text).replace("{maniobra}", name)

    out = base
    if "has_hecho" in merged:
        text = f"{pick(merged['has_hecho'], seed)} {merged.get('deberia', '')}"
        out["explicacion"] = fill(text.strip())
    if "consejo" in merged:
        out["como_mejorar"] = fill(pick(merged["consejo"], seed))
    for k in COPY_FIELDS:
        if k in merged:
            value = pick(merged[k], seed)
            out[k] = fill(value) if isinstance(value, str) and k != "veredicto" else value
    if "dibujar" in merged:
        out["dibujar"] = merged["dibujar"]
    return out


def phase_ideal(fase: str, maniobra: str | None, cfg: dict[str, Any]) -> str | None:
    """What the phase should look like (used when there is nothing to fix)."""
    for m in _chain(load_consejos(cfg), maniobra):
        ideal = ((m.get("fases") or {}).get(fase) or {}).get("ideal")
        if ideal:
            name = str(cfg["templates"].get("maneuver_names", {}).get(maniobra or "", "maniobra"))
            return str(ideal).replace("{maniobra}", name)
    return None


def phase_rank(fase: str, cfg: dict[str, Any]) -> int:
    """Position of ``fase`` in the summary priority (earlier phases first)."""
    order: list[str] = list((load_consejos(cfg).get("resumen") or {}).get("prioridad_fases", []))
    return order.index(fase) if fase in order else len(order)
