"""Data-driven QUDT-aligned unit registry & physics bounds loader."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

_UNIT_REGISTRY_PATH = Path(__file__).resolve().parents[3] / "data" / "ontology" / "unit_registry.json"


@lru_cache(maxsize=1)
def load_unit_registry() -> dict[str, Any]:
    """Load QUDT-aligned unit conversions, canonical units, and physics bounds from JSON."""
    if not _UNIT_REGISTRY_PATH.is_file():
        return {}
    try:
        payload = json.loads(_UNIT_REGISTRY_PATH.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError, ValueError):
        return {}


def get_simple_unit_map() -> dict[str, tuple[str, float]]:
    raw = load_unit_registry().get("simple_unit_map") or {}
    out: dict[str, tuple[str, float]] = {}
    for k, v in raw.items():
        if isinstance(v, list) and len(v) == 2:
            out[str(k)] = (str(v[0]), float(v[1]))
    return out


def get_unit_conversions() -> dict[tuple[str, str], float]:
    raw = load_unit_registry().get("unit_conversions") or []
    out: dict[tuple[str, str], float] = {}
    for item in raw:
        if isinstance(item, list) and len(item) == 3:
            out[(str(item[0]), str(item[1]))] = float(item[2])
    return out


def get_si_unit_canonical() -> dict[str, str]:
    raw = load_unit_registry().get("si_unit_canonical") or {}
    return {str(k): str(v) for k, v in raw.items()}


def get_physics_bounds() -> dict[str, tuple[float, float]]:
    raw = load_unit_registry().get("physics_bounds") or {}
    out: dict[str, tuple[float, float]] = {}
    for k, v in raw.items():
        if isinstance(v, list) and len(v) == 2:
            out[str(k)] = (float(v[0]), float(v[1]))
    return out


def get_non_temp_units_norm() -> frozenset[str]:
    return frozenset(str(x) for x in (load_unit_registry().get("non_temp_units_norm") or ()))


def get_non_temp_ocr_units() -> frozenset[str]:
    return frozenset(str(x) for x in (load_unit_registry().get("non_temp_ocr_units") or ()))


def get_regional_unconverted_units() -> frozenset[str]:
    return frozenset(str(x) for x in (load_unit_registry().get("regional_unconverted_units") or ()))


def get_ortho_replacements() -> tuple[tuple[str, str], ...]:
    raw = load_unit_registry().get("ortho_replacements") or []
    return tuple(
        (str(pair[0]), str(pair[1]))
        for pair in raw
        if isinstance(pair, list) and len(pair) == 2
    )
