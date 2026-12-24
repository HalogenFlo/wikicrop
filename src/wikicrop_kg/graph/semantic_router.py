"""Data-driven v7 Semantic Router powered by dense multilingual-e5-small prototypes & symmetric TieBreaker.

Zero Bucket A keyword whitelists (`intent_markers`, `ood_metadata`, `query_hint_groups` removed in v7).
All public functions fall back to the registered module-level singleton embedder via
`register_default_embed_fn(fn)` / `get_default_embed_fn()`. Sparse Unicode n-gram prototype scoring
is used only when no dense embedder is registered (e.g., offline unit tests).

Prefix invariant: `LocalTransformersEmbedder.embed_query` already prepends `"query: "`.
This module passes raw text directly to `embed_fn` and NEVER prepends `"query: "` or `"passage: "`.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

from wikicrop_kg.core.contracts_v7 import (
    ALLOWED_TIE_CHOICES,
    DeterministicTieBreaker,
    RouteDecision,
    TieBreakerProtocol,
    TieChoice,
    resolve_tie_intents,
)
from wikicrop_kg.core.json_utils import norm_vi_key

_CONFIG_PATH = Path(__file__).resolve().parents[3] / "data" / "ontology" / "semantic_router_config.json"

EmbedFn = Callable[[str], list[float]]

# Module-level singleton embedder registered once at startup (shared across router, trait_families, unit_registry).
_DEFAULT_EMBED_FN: EmbedFn | None = None

# Cache prototype embeddings per embedder object id so repeated queries cost <1ms.
_PROTO_VEC_CACHE: dict[int, dict[str, dict[str, list[list[float]]]]] = {}
_CUSTOM_PROTO_VEC_CACHE: dict[tuple[int, str], dict[str, list[list[float]]]] = {}


def register_default_embed_fn(fn: EmbedFn | None) -> None:
    """Register (or clear when None) the shared dense query embedder used when `embed_fn is None`."""
    global _DEFAULT_EMBED_FN
    _DEFAULT_EMBED_FN = fn


def get_default_embed_fn() -> EmbedFn | None:
    """Return the registered shared dense query embedder, or None if not registered."""
    return _DEFAULT_EMBED_FN


def clear_default_embed_fn() -> None:
    """Clear the registered shared dense query embedder (useful for test isolation)."""
    register_default_embed_fn(None)


def clear_proto_cache() -> None:
    """Clear cached dense prototype vectors (call after config reload or test swap)."""
    _PROTO_VEC_CACHE.clear()
    _CUSTOM_PROTO_VEC_CACHE.clear()


def _resolve_embed_fn(embed_fn: EmbedFn | None) -> EmbedFn | None:
    return embed_fn if embed_fn is not None else _DEFAULT_EMBED_FN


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
    """Lightweight Vietnamese Unicode token + word-bigram + char-4gram representation for no-embedder fallback."""
    norm = norm_vi_key(text or "")
    toks = re.findall(r"[^\W\d_]+|\d+", norm, flags=re.UNICODE)
    feats: Counter[str] = Counter()
    for t in toks:
        if len(t) >= 2:
            feats[f"w:{t}"] += 1.0
    for i in range(len(toks) - 1):
        feats[f"b:{toks[i]}_{toks[i + 1]}"] += 1.35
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


def _apply_idf(feats: Counter[str], idf: dict[str, float] | None, default_idf: float = 1.0) -> Counter[str]:
    if not idf or not feats:
        return feats
    return Counter({k: v * idf.get(k, default_idf) for k, v in feats.items()})


@lru_cache(maxsize=8)
def _get_section_idf(section: str) -> tuple[dict[str, float], float]:
    """Compute smooth IDF weights dynamically across all prototypes of a config section (zero word lists)."""
    cfg = load_router_config()
    sec = cfg.get(section) or {}
    df: Counter[str] = Counter()
    n_docs = 0
    for val in sec.values():
        protos = val.get("prototypes_vi") if isinstance(val, dict) else val
        if not isinstance(protos, list):
            continue
        for p in protos:
            s = str(p).strip()
            if not s:
                continue
            n_docs += 1
            for k in _sparse_features(s):
                df[k] += 1
    if n_docs == 0:
        return {}, 1.0
    default_idf = math.log((n_docs + 1.0) / 1.0) + 1.0
    idf = {k: math.log((n_docs + 1.0) / (c + 1.0)) + 1.0 for k, c in df.items()}
    return idf, default_idf


def _vec_norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v)) if v else 0.0


def _cosine_dense(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if (na > 0 and nb > 0) else 0.0


def _top_k_mean(vals: list[float], k: int = 3) -> float:
    """Return mean of top-k similarities (or mean of all if fewer than k)."""
    if not vals:
        return 0.0
    top = sorted(vals, reverse=True)[: max(1, k)]
    return sum(top) / len(top)


def _normalized_softmax_entropy(scores: dict[str, float], temperature: float) -> float:
    """Compute normalized Shannon entropy H = -sum(p * ln(p)) / ln(K) in [0, 1]."""
    k = len(scores)
    if k < 2:
        return 0.0
    temp = max(1e-4, float(temperature))
    vals = list(scores.values())
    max_s = max(vals)
    exps = [math.exp((v - max_s) / temp) for v in vals]
    denom = sum(exps)
    if denom <= 0.0:
        return 0.0
    probs = [e / denom for e in exps]
    ent = -sum(p * math.log(p) for p in probs if p > 0.0)
    return max(0.0, min(1.0, ent / math.log(k)))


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
        "ood_domains": {},
        "query_intents": {},
    }
    for m_name, protos in (cfg.get("mode_prototypes") or {}).items():
        store["mode_prototypes"][m_name] = [embed_fn(str(p)) for p in protos if str(p).strip()]
    for g_name, g_def in (cfg.get("relation_groups") or {}).items():
        protos = (g_def or {}).get("prototypes_vi") or []
        store["relation_groups"][g_name] = [embed_fn(str(p)) for p in protos if str(p).strip()]
    for t_name, protos in (cfg.get("trait_groups") or {}).items():
        store["trait_groups"][t_name] = [embed_fn(str(p)) for p in protos if str(p).strip()]
    for o_name, protos in (cfg.get("ood_domains") or {}).items():
        store["ood_domains"][o_name] = [embed_fn(str(p)) for p in protos if str(p).strip()]
    for i_name, protos in (cfg.get("query_intents") or {}).items():
        store["query_intents"][i_name] = [embed_fn(str(p)) for p in protos if str(p).strip()]
    if len(_PROTO_VEC_CACHE) > 8:
        _PROTO_VEC_CACHE.clear()
    _PROTO_VEC_CACHE[key] = store
    return store


def score_named_prototype_groups(
    text: str,
    groups: dict[str, list[str] | tuple[str, ...]],
    *,
    cache_namespace: str,
    embed_fn: EmbedFn | None = None,
    top_k: int = 1,
) -> tuple[dict[str, float], bool]:
    """Score `text` against arbitrary `{group_name: [prototypes...]}` using dense E5 or sparse fallback.

    Reused by `trait_families.py` and `unit_registry.py` so every ontology classifier shares the
    exact same singleton E5 embedder without double-prefixing `"query: "`.
    """
    if not text or not groups:
        return {}, False
    eff_embed = _resolve_embed_fn(embed_fn)
    if eff_embed is not None:
        try:
            q_vec = eff_embed(text)
            if _vec_norm(q_vec) <= 1e-12:
                raise ValueError("zero-vector embedding")
            ckey = (id(eff_embed), cache_namespace)
            cached = _CUSTOM_PROTO_VEC_CACHE.get(ckey)
            if cached is None:
                cached = {
                    str(name): [eff_embed(str(p)) for p in protos if str(p).strip()]
                    for name, protos in groups.items()
                }
                if len(_CUSTOM_PROTO_VEC_CACHE) > 24:
                    _CUSTOM_PROTO_VEC_CACHE.clear()
                _CUSTOM_PROTO_VEC_CACHE[ckey] = cached
            scores: dict[str, float] = {}
            for name, vecs in cached.items():
                if vecs:
                    sims = [_cosine_dense(q_vec, pv) for pv in vecs]
                    scores[name] = max(sims) if top_k <= 1 else _top_k_mean(sims, top_k)
            if scores:
                return scores, True
        except (OSError, RuntimeError, TypeError, ValueError):
            pass

    q_sp = _sparse_features(text)
    if not q_sp:
        return {}, False
    scores_sp: dict[str, float] = {}
    for name, protos in groups.items():
        if not protos:
            continue
        sims_sp = [_cosine_sparse(q_sp, _sparse_features(str(p))) for p in protos if str(p).strip()]
        if sims_sp:
            scores_sp[str(name)] = max(sims_sp) if top_k <= 1 else _top_k_mean(sims_sp, top_k)
    return scores_sp, False


def get_router_hint_group(name: str) -> tuple[str, ...]:
    """Deprecated v7 compatibility stub: `query_hint_groups` and `intent_markers` were deleted in v7."""
    del name
    return ()


def get_premise_cues() -> dict[str, Any]:
    """Return structural taxonomy `rank_map` metadata from `semantic_router_config.json` (no marker lists)."""
    cfg = load_router_config()
    raw = cfg.get("premise_cues") or {}
    rank_map = raw.get("rank_map")
    if isinstance(rank_map, dict):
        return {"rank_map": {str(k): str(v) for k, v in rank_map.items()}}
    return {}


def _score_groups(
    query: str,
    section: str,
    *,
    embed_fn: EmbedFn | None = None,
    top_k: int = 1,
) -> tuple[dict[str, float], bool]:
    """Score query against prototype groups using dense E5 (when registered/provided) or sparse n-grams.

    Returns `(scores_by_group, used_dense)`.
    """
    cfg = load_router_config()
    sec = cfg.get(section) or {}
    if not query or not sec:
        return {}, False

    eff_embed = _resolve_embed_fn(embed_fn)
    if eff_embed is not None:
        try:
            q_vec = eff_embed(query)
            if _vec_norm(q_vec) <= 1e-12:
                raise ValueError("zero-vector embedding")
            proto_vecs = _get_proto_vectors(eff_embed).get(section) or {}
            scores: dict[str, float] = {}
            for g_name, vecs in proto_vecs.items():
                if vecs:
                    sims = [_cosine_dense(q_vec, pv) for pv in vecs]
                    scores[g_name] = max(sims) if top_k <= 1 else _top_k_mean(sims, top_k)
            if scores:
                return scores, True
        except (OSError, RuntimeError, TypeError, ValueError):
            pass

    q_sp_raw = _sparse_features(query)
    if not q_sp_raw:
        return {}, False
    idf_map, def_idf = _get_section_idf(section)
    q_sp = _apply_idf(q_sp_raw, idf_map, def_idf)
    scores_sp: dict[str, float] = {}
    for g_name, val in sec.items():
        protos = val.get("prototypes_vi") if isinstance(val, dict) else val
        if not isinstance(protos, list) or not protos:
            continue
        sims_sp = [
            _cosine_sparse(q_sp, _apply_idf(_sparse_features(str(p)), idf_map, def_idf))
            for p in protos
            if str(p).strip()
        ]
        if sims_sp:
            scores_sp[g_name] = max(sims_sp) if top_k <= 1 else _top_k_mean(sims_sp, top_k)
    return scores_sp, False


def route_query_v7(
    query: str,
    *,
    embed_fn: EmbedFn | None = None,
    tie_breaker: TieBreakerProtocol | None = None,
) -> RouteDecision:
    """Route a user query using top-3 prototype mean cosine + temperature-calibrated entropy + TieBreaker.

    Invariants (v7 Q2=A):
    - Zero pre-embedding substring gates (`intent_markers`, `ood_metadata`, `query_hint_groups`).
    - When top-2 intents fall in the gray zone (`score_a - score_b <= gray_margin` or `H >= entropy_gray_hi`),
      invokes `tie_breaker` (default `DeterministicTieBreaker()`).
    - Strict tie-breaker domain: ONLY `{"A", "B", "BOTH", "U", "none"}`. Never emits `"OOD"` or `"out_of_domain"`.
    - Complementary intent pairs (e.g. `pest_damage` + `pesticide_treatment`) activate `BOTH`.
    """
    raw_q = (query or "").strip()
    if not raw_q:
        return RouteDecision(primary_intent="", secondary_intents=(), all_intents=(), tie_choice="none", used_dense=False)

    cfg = load_router_config()
    cal = cfg.get("calibration") or {}
    top_k_proto = int(cal.get("route_top_k_proto", 3))
    temp_t = float(cal.get("temperature_T", 0.05))
    entropy_hi = float(cal.get("entropy_gray_hi", 0.82))

    scores, used_dense = _score_groups(raw_q, "query_intents", embed_fn=embed_fn, top_k=top_k_proto)
    if not scores:
        return RouteDecision(primary_intent="", secondary_intents=(), all_intents=(), tie_choice="none", used_dense=used_dense)

    gray_margin = float(
        cal.get("gray_margin", 0.04) if used_dense else cal.get("gray_margin_tfidf", 0.05)
    )
    ordered = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    entropy_h = _normalized_softmax_entropy(scores, temp_t)

    intent_a, score_a = ordered[0]
    intent_b, score_b = ordered[1] if len(ordered) > 1 else ("", 0.0)
    top_scores = {k: round(float(v), 6) for k, v in ordered[:5]}

    in_gray_zone = bool(
        intent_b
        and score_b > 0.0
        and ((score_a - score_b) <= gray_margin or entropy_h >= entropy_hi)
    )

    if in_gray_zone:
        tb = tie_breaker if tie_breaker is not None else DeterministicTieBreaker()
        raw_choice = tb.resolve_tie(
            raw_q,
            intent_a,
            intent_b,
            float(score_a),
            float(score_b),
            description_a=intent_a,
            description_b=intent_b,
        )
        # Hard v7 Q2=A guardrail: never allow tie-breaker to return OOD or unknown token
        safe_choice: TieChoice = raw_choice if raw_choice in ALLOWED_TIE_CHOICES else "U"
        primary, secondary = resolve_tie_intents(intent_a, intent_b, safe_choice)
        return RouteDecision(
            primary_intent=primary,
            secondary_intents=secondary,
            tie_choice=safe_choice,
            used_dense=used_dense,
            top_scores=top_scores,
            entropy_h=round(entropy_h, 6),
            status_hint=None,
        )

    return RouteDecision(
        primary_intent=intent_a,
        secondary_intents=(),
        tie_choice="none",
        used_dense=used_dense,
        top_scores=top_scores,
        entropy_h=round(entropy_h, 6),
        status_hint=None,
    )


def classify_mode_semantic(query: str, *, embed_fn: EmbedFn | None = None) -> tuple[str, dict[str, float]]:
    """Classify query mode (`local` | `global` | `hybrid`) semantically from ontology prototypes."""
    scores, used_dense = _score_groups(query, "mode_prototypes", embed_fn=embed_fn)
    if not scores:
        return "hybrid", {}
    ordered = sorted(scores.items(), key=lambda x: -x[1])
    best_mode, best_sc = ordered[0]
    second_sc = ordered[1][1] if len(ordered) > 1 else 0.0
    min_top = 0.78 if used_dense else 0.15
    margin = 0.015 if used_dense else 0.025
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


def classify_out_of_scope_semantic(
    query: str,
    *,
    embed_fn: EmbedFn | None = None,
) -> str | None:
    """Classify whether a query falls outside WikiCrop agronomy (`market_price` | `realtime_weather` | `household_cooking` | None).

    Pure prototype contrastive scoring (`ood_domains` vs `in_domain_agronomy`) using dense E5-small
    (registered singleton or explicit `embed_fn`) or sparse n-gram prototype cosine when no embedder is loaded.
    Zero `ood_metadata` substring whitelists.
    """
    qn = norm_vi_key(query or "")
    if not qn:
        return None
    cfg = load_router_config()
    cal = cfg.get("calibration") or {}

    scores, used_dense = _score_groups(qn, "ood_domains", embed_fn=embed_fn, top_k=1)
    if not scores:
        return None
    in_domain_sc = float(scores.get("in_domain_agronomy", 0.0))
    ood_items = [(k, float(v)) for k, v in scores.items() if k != "in_domain_agronomy"]
    if not ood_items:
        return None
    best_ood, best_sc = max(ood_items, key=lambda x: x[1])
    min_ood = float(cal.get("ood_min_e5", 0.80) if used_dense else cal.get("ood_min_tfidf", 0.22))
    margin = float(
        cal.get("ood_contrast_margin_e5", 0.02) if used_dense else cal.get("ood_contrast_margin_tfidf", 0.03)
    )
    if best_sc < min_ood or (best_sc - in_domain_sc) < margin:
        return None
    return best_ood


def classify_query_intents_semantic(
    query: str,
    *,
    embed_fn: EmbedFn | None = None,
) -> set[str]:
    """Return matched intent labels from `semantic_router_config.json` purely via prototype similarity.

    Zero `intent_markers` keyword whitelists. Uses dense E5-small when registered/passed, else sparse fallback.
    """
    qn = norm_vi_key(query or "")
    if not qn:
        return set()
    cfg = load_router_config()
    cal = cfg.get("calibration") or {}

    scores, used_dense = _score_groups(qn, "query_intents", embed_fn=embed_fn, top_k=1)
    if not scores:
        return set()
    if used_dense:
        base_min = float(cal.get("intent_min_e5", 0.80))
        rel_margin = float(cal.get("intent_rel_margin_e5", 0.025))
        top1_sc = max(float(v) for v in scores.values())
        eff_min = max(base_min, top1_sc - rel_margin)
        matched = {intent_name for intent_name, sc in scores.items() if float(sc) >= eff_min}
    else:
        min_sc = float(cal.get("intent_min_tfidf", 0.175))
        matched = {intent_name for intent_name, sc in scores.items() if float(sc) >= min_sc}
    # Pure ontology entailment: asking if banned/permitted is always a subtype of bvtv_legality
    if {"bvtv_ask_if_banned", "bvtv_ask_permitted"} & matched:
        matched.add("bvtv_legality")
    return matched


def is_asking_if_banned_semantic(
    query: str,
    *,
    embed_fn: EmbedFn | None = None,
) -> bool:
    """Distinguish 'is it banned?' (True) from 'is it permitted/legal to use?' (False) via semantic prototype contrast."""
    qn = norm_vi_key(query or "")
    if not qn:
        return False
    scores, used_dense = _score_groups(qn, "query_intents", embed_fn=embed_fn, top_k=1)
    if not scores:
        return False
    sc_perm = float(scores.get("bvtv_ask_permitted", 0.0))
    sc_ban = float(scores.get("bvtv_ask_if_banned", 0.0))
    if used_dense:
        if sc_perm >= 0.80 and sc_perm >= sc_ban:
            return False
        return bool(sc_ban >= 0.82 and sc_ban > sc_perm + 0.02)
    # Sparse fallback: contrastive margin between banned vs permitted prototypes
    if sc_ban < 0.22:
        return False
    return sc_ban > sc_perm + 0.02


def match_clauses_to_query_semantic(
    query: str,
    clauses: list[str],
    *,
    embed_fn: EmbedFn | None = None,
    min_score: float | None = None,
) -> set[int]:
    """Return 0-based indices of clauses semantically aligned with `query` or its detected aspect prototypes."""
    qn = norm_vi_key(query or "")
    if not qn or not clauses:
        return set()
    cfg = load_router_config()
    cal = cfg.get("calibration") or {}
    rel_groups = cfg.get("relation_groups") or {}

    aspect_names = [a for a, _sc in detect_query_aspects_semantic(query, embed_fn=embed_fn)]
    sub_queries = [s.strip() for s in re.split(r"[,;?]|\s+(?:và|hoặc|cùng)\s+", query) if len(s.strip()) >= 4]
    ref_texts = [query, *sub_queries]
    for sq in sub_queries:
        for asp, _sc in detect_query_aspects_semantic(sq, embed_fn=embed_fn):
            if asp not in aspect_names:
                aspect_names.append(asp)
    for asp in aspect_names:
        protos = (rel_groups.get(asp) or {}).get("prototypes_vi") or []
        ref_texts.extend(str(p) for p in protos[:3] if str(p).strip())

    trait_names = detect_recommendation_traits_semantic(query, embed_fn=embed_fn)
    trait_groups = cfg.get("trait_groups") or {}
    for tn in trait_names:
        ref_texts.extend(str(p) for p in (trait_groups.get(tn) or [])[:2] if str(p).strip())

    matched_idxs: set[int] = set()
    eff_embed = _resolve_embed_fn(embed_fn)
    if eff_embed is not None:
        try:
            ref_vecs = [eff_embed(t) for t in ref_texts if t.strip()]
            if not ref_vecs or all(_vec_norm(rv) <= 1e-12 for rv in ref_vecs):
                raise ValueError("zero-vector embedding")
            thr = float(min_score if min_score is not None else cal.get("clause_sim_min_e5", 0.77))
            for idx, cl in enumerate(clauses):
                cl_vec = eff_embed(cl)
                if any(_cosine_dense(cl_vec, rv) >= thr for rv in ref_vecs):
                    matched_idxs.add(idx)
            return matched_idxs
        except (OSError, RuntimeError, TypeError, ValueError):
            pass

    thr_sp = float(min_score if min_score is not None else cal.get("clause_sim_min_tfidf", 0.14))
    ref_feats = [_sparse_features(t) for t in ref_texts if t.strip()]
    for idx, cl in enumerate(clauses):
        cf = _sparse_features(cl)
        if not cf:
            continue
        if any(_cosine_sparse(cf, rf) >= thr_sp for rf in ref_feats):
            matched_idxs.add(idx)
            continue
        cl_norm = norm_vi_key(cl)
        for sq in sub_queries:
            sq_toks = [t for t in re.findall(r"[^\W\d_]+", norm_vi_key(sq), flags=re.UNICODE) if len(t) >= 2]
            if len(sq_toks) >= 2:
                hit_bg = any(f"{sq_toks[i]} {sq_toks[i + 1]}" in cl_norm for i in range(len(sq_toks) - 1))
                if hit_bg:
                    matched_idxs.add(idx)
                    break
    return matched_idxs
