"""Data-driven Semantic Router replacing hardcoded intent/relation keyword whitelists."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key

_CONFIG_PATH = Path(__file__).resolve().parents[3] / "data" / "ontology" / "semantic_router_config.json"

EmbedFn = Callable[[str], list[float]]

# Cache prototype embeddings per embedder object id so repeated queries cost <1ms
_PROTO_VEC_CACHE: dict[int, dict[str, dict[str, list[list[float]]]]] = {}


@lru_cache(maxsize=1)
def load_router_config() -> dict[str, Any]:
    """Load semantic routing ontology definitions from JSON."""
    if not _CONFIG_PATH.is_file():
        return {}
    try:
        data = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError, ValueError):
        return {}


def _sparse_features(text: str) -> Counter[str]:
    """Lightweight Vietnamese Unicode token + word-bigram + char-3gram representation for offline/no-embedder mode."""
    norm = norm_vi_key(text or "")
    toks = re.findall(r"[^\W\d_]+|\d+", norm, flags=re.UNICODE)
    feats: Counter[str] = Counter()
    for t in toks:
        if len(t) >= 2:
            feats[f"w:{t}"] += 1.0
    for i in range(len(toks) - 1):
        feats[f"b:{toks[i]}_{toks[i+1]}"] += 1.35
    compact = " ".join(toks)
    if len(compact) >= 4:
        for i in range(len(compact) - 3):
            g = compact[i : i + 4]
            if " " not in g:
                feats[f"c:{g}"] += 0.28
    return feats


def _cosine_sparse(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = 0.0
    for k, va in a.items():
        vb = b.get(k)
        if vb:
            dot += va * vb
    if dot <= 0.0:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if (na > 0 and nb > 0) else 0.0


def _cosine_dense(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if (na > 0 and nb > 0) else 0.0


def _get_proto_vectors(embed_fn: EmbedFn) -> dict[str, dict[str, list[list[float]]]]:
    key = id(embed_fn)
    cached = _PROTO_VEC_CACHE.get(key)
    if cached is not None:
        return cached
    cfg = load_router_config()
    store: dict[str, dict[str, list[list[float]]]] = {
        "mode_prototypes": {},
        "relation_groups": {},
        "trait_groups": {},
    }
    for m_name, protos in (cfg.get("mode_prototypes") or {}).items():
        store["mode_prototypes"][m_name] = [embed_fn(str(p)) for p in protos if str(p).strip()]
    for g_name, g_def in (cfg.get("relation_groups") or {}).items():
        protos = (g_def or {}).get("prototypes_vi") or []
        store["relation_groups"][g_name] = [embed_fn(str(p)) for p in protos if str(p).strip()]
    for t_name, protos in (cfg.get("trait_groups") or {}).items():
        store["trait_groups"][t_name] = [embed_fn(str(p)) for p in protos if str(p).strip()]
    if len(_PROTO_VEC_CACHE) > 8:
        _PROTO_VEC_CACHE.clear()
    _PROTO_VEC_CACHE[key] = store
    return store


def _score_groups(
    query: str,
    section: str,
    *,
    embed_fn: EmbedFn | None = None,
) -> tuple[dict[str, float], bool]:
    """Score query against prototype groups using dense E5 embeddings (when provided) or sparse Vietnamese n-grams.

    Returns (scores_by_group, used_dense).
    """
    cfg = load_router_config()
    sec = cfg.get(section) or {}
    if not query or not sec:
        return {}, False

    if embed_fn is not None:
        try:
            q_vec = embed_fn(query)
            proto_vecs = _get_proto_vectors(embed_fn).get(section) or {}
            scores: dict[str, float] = {}
            for g_name, vecs in proto_vecs.items():
                if vecs:
                    # Top-1 max similarity across group prototypes handles multi-facet intents cleanly
                    scores[g_name] = max(_cosine_dense(q_vec, pv) for pv in vecs)
            if scores:
                return scores, True
        except (OSError, RuntimeError, TypeError, ValueError):
            scores = {}

    q_sp = _sparse_features(query)
    scores_sp: dict[str, float] = {}
    for g_name, val in sec.items():
        protos = val.get("prototypes_vi") if isinstance(val, dict) else val
        if not isinstance(protos, list) or not protos:
            continue
        scores_sp[g_name] = max(_cosine_sparse(q_sp, _sparse_features(str(p))) for p in protos)
    return scores_sp, False


def classify_mode_semantic(query: str, *, embed_fn: EmbedFn | None = None) -> tuple[str, dict[str, float]]:
    """Classify query mode (`local` | `global` | `hybrid`) semantically from ontology prototypes."""
    scores, used_dense = _score_groups(query, "mode_prototypes", embed_fn=embed_fn)
    if not scores:
        return "hybrid", {}
    ordered = sorted(scores.items(), key=lambda x: -x[1])
    best_mode, best_sc = ordered[0]
    second_sc = ordered[1][1] if len(ordered) > 1 else 0.0
    min_top = 0.78 if used_dense else 0.15
    margin = 0.015 if used_dense else 0.04
    if best_sc < min_top or best_sc - second_sc < margin:
        return "hybrid", scores
    return best_mode, scores


def detect_query_aspects_semantic(
    query: str,
    *,
    embed_fn: EmbedFn | None = None,
) -> list[tuple[str, float]]:
    """Return semantically matched relation-group aspects ordered by score with relative margin filtering."""
    cfg = load_router_config()
    cal = cfg.get("calibration") or {}
    scores, used_dense = _score_groups(query, "relation_groups", embed_fn=embed_fn)
    if not scores:
        return []
    ordered = sorted(scores.items(), key=lambda x: -x[1])
    top_sc = ordered[0][1]
    min_top = float(cal.get("aspect_top_min_e5", 0.78) if used_dense else cal.get("aspect_top_min_tfidf", 0.16))
    rel_margin = float(cal.get("aspect_rel_margin_e5", 0.035) if used_dense else cal.get("aspect_rel_margin_tfidf", 0.08))
    if top_sc < min_top:
        return []
    return [(g, sc) for g, sc in ordered if sc >= min_top and (top_sc - sc) <= rel_margin]


def detect_recommendation_traits_semantic(
    query: str,
    *,
    embed_fn: EmbedFn | None = None,
) -> list[str]:
    """Detect variety trait families (`pham_chat_cam_quan`, `nang_suat`, etc.) semantically for paraphrased queries."""
    cfg = load_router_config()
    cal = cfg.get("calibration") or {}
    scores, used_dense = _score_groups(query, "trait_groups", embed_fn=embed_fn)
    if not scores:
        return []
    ordered = sorted(scores.items(), key=lambda x: -x[1])
    top_sc = ordered[0][1]
    min_top = float(cal.get("trait_min_e5", 0.80) if used_dense else cal.get("trait_min_tfidf", 0.18))
    rel_margin = float(cal.get("trait_rel_margin_e5", 0.03) if used_dense else cal.get("trait_rel_margin_tfidf", 0.07))
    if top_sc < min_top:
        return []
    return [g for g, sc in ordered if sc >= min_top and (top_sc - sc) <= rel_margin]


def select_relevant_rel_types_semantic(
    query: str,
    *,
    wanted_traits: list[str] | None = None,
    rec_mode: bool = False,
    has_pest_focus: bool = False,
    has_mat_focus: bool = False,
    has_taxon_focus: bool = False,
    embed_fn: EmbedFn | None = None,
) -> set[str] | None:
    """Select query-relevant Neo4j relationship types using schema metadata + semantic aspect matching.

    Returns `None` only when the query is genuinely open-ended (keep all direct edges).
    """
    cfg = load_router_config()
    rel_groups = cfg.get("relation_groups") or {}

    if rec_mode:
        allowed: set[str] = {"BAO_GOM"}
        traits = set(wanted_traits or [])
        if "khang_sau_benh" in traits or has_pest_focus:
            allowed.update({"KHANG", "CHONG_CHIU", "BI_HAI_BOI", "NHIEM"})
        if "chong_chiu_moi_truong" in traits:
            allowed.update({"THICH_HOP_VOI", "CHIU_DUOC", "NHAY_CAM_VOI", "THICH_NGHI_TAI"})
        return allowed

    if has_mat_focus and not has_pest_focus:
        return set((rel_groups.get("material_composition") or {}).get("rel_types") or [])
    if has_pest_focus and has_mat_focus:
        return set((rel_groups.get("pest_treatment") or {}).get("rel_types") or [])
    if has_pest_focus:
        return set((rel_groups.get("pest_treatment") or {}).get("rel_types") or []) | {"BAO_GOM"}
    if has_taxon_focus:
        return set((rel_groups.get("taxonomy") or {}).get("rel_types") or [])

    aspects = detect_query_aspects_semantic(query, embed_fn=embed_fn)
    if not aspects:
        return None
    allowed_set: set[str] = set()
    for asp, _sc in aspects:
        allowed_set.update((rel_groups.get(asp) or {}).get("rel_types") or [])
    return allowed_set or None
