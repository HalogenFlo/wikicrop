"""Data-driven QUDT-aligned unit registry & dense E5-small attribute context classifier (v7)."""

from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from wikicrop_kg.graph.semantic_router import EmbedFn, score_named_prototype_groups

_UNIT_REGISTRY_PATH = Path(__file__).resolve().parents[3] / "data" / "ontology" / "unit_registry.json"


@lru_cache(maxsize=1)
def load_unit_registry() -> dict[str, Any]:
    """Load QUDT-aligned unit conversions, canonical units, and physics bounds from JSON."""
    if not _UNIT_REGISTRY_PATH.is_file():
        raise RuntimeError(f"Unit registry file is missing: {_UNIT_REGISTRY_PATH}")
    try:
        payload = json.loads(_UNIT_REGISTRY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logging.getLogger(__name__).warning(
            "Could not load unit registry at %s", _UNIT_REGISTRY_PATH, exc_info=True
        )
        raise RuntimeError(f"Could not load unit registry at {_UNIT_REGISTRY_PATH}: {exc}") from exc
    if isinstance(payload, dict):
        return payload
    raise RuntimeError(f"Unit registry {_UNIT_REGISTRY_PATH} must contain a JSON object")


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


@lru_cache(maxsize=1)
def get_attribute_context_prototypes() -> dict[str, tuple[str, ...]]:
    """Return `{context_name: (prototype_phrases...)}` loaded from `unit_registry.json`."""
    raw = load_unit_registry().get("attribute_contexts") or {}
    out: dict[str, tuple[str, ...]] = {}
    for ctx_name, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        protos = tuple(str(x).strip() for x in (entry.get("prototypes_vi") or ()) if str(x).strip())
        if protos:
            out[str(ctx_name)] = protos
    return out


@lru_cache(maxsize=1)
def get_attribute_context_defs() -> dict[str, tuple[tuple[str, ...], tuple[str, ...]]]:
    """Backward-compatible accessor returning `((), prototypes_vi)` (Bucket A `terms` removed in v7)."""
    return {ctx_name: ((), protos) for ctx_name, protos in get_attribute_context_prototypes().items()}


def _phrase_boundary_hit(text_norm: str, proto_norm: str) -> bool:
    if not text_norm or not proto_norm:
        return False
    clean_t = " ".join(re.sub(r"[^\w\s°%‰/]", " ", text_norm, flags=re.UNICODE).split())
    clean_p = " ".join(re.sub(r"[^\w\s°%‰/]", " ", proto_norm, flags=re.UNICODE).split())
    if not clean_t or not clean_p:
        return False
    return f" {clean_p} " in f" {clean_t} "


def detect_attribute_contexts(
    text: str,
    *,
    include_semantic_fallback: bool = True,
    embed_fn: EmbedFn | None = None,
) -> set[str]:
    """Detect unit attribute contexts (`rainfall`, `salinity`, `brix`, `yield`, `ph`, `temperature`, etc.).

    v7 Zero-Whitelist: uses `prototypes_vi` only (no `terms` list).
    Uses dense E5-small via `embed_fn` or registered singleton in `semantic_router` when available;
    falls back to sparse prototype similarity (and tight prototype boundary check when
    `include_semantic_fallback=False`) for offline unit tests.
    """
    from wikicrop_kg.core.json_utils import norm_vi_key

    tn = norm_vi_key(text or "")
    if not tn:
        return set()

    proto_map = get_attribute_context_prototypes()
    if not proto_map:
        return set()

    matched: set[str] = set()
    # Direct prototype anchor check keeps precision high for short OCR contexts like "đun sôi 100C" / "pH"
    for ctx_name, protos in proto_map.items():
        for p in protos:
            if _phrase_boundary_hit(tn, norm_vi_key(p)):
                matched.add(ctx_name)
                break

    if not include_semantic_fallback:
        return matched

    scores, used_dense = score_named_prototype_groups(
        tn,
        proto_map,
        cache_namespace="unit_attr_contexts_v2",
        embed_fn=embed_fn,
        top_k=1,
    )
    thr = 0.82 if used_dense else 0.60
    for ctx_name, sc in scores.items():
        if sc >= thr:
            matched.add(ctx_name)
    return matched
