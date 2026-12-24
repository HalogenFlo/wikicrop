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


def get_router_hint_group(name: str) -> tuple[str, ...]:
    """Return a tuple of data-driven query hint phrases from `semantic_router_config.json`."""
    cfg = load_router_config()
    hg = cfg.get("query_hint_groups") or {}
    val = hg.get(name)
    if isinstance(val, list):
        return tuple(str(x) for x in val if str(x))
    im = cfg.get("intent_markers") or {}
    val2 = im.get(name)
    if isinstance(val2, list):
        return tuple(str(x) for x in val2 if str(x))
    return ()


def get_premise_cues() -> dict[str, Any]:
    """Return taxonomy premise cues and rank map from `semantic_router_config.json`."""
    cfg = load_router_config()
    return dict(cfg.get("premise_cues") or {})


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


def _strip_punct_for_match(text_norm: str) -> str:
    """Replace punctuation with spaces so trailing `?`, `.`, `,` never break phrase boundary matching."""
    return " ".join(re.sub(r"[^\w\s/]", " ", text_norm, flags=re.UNICODE).split())


def _contains_any_phrase(text_norm: str, phrases: list[str] | tuple[str, ...]) -> bool:
    clean = _strip_punct_for_match(text_norm)
    padded = f" {clean} "
    for p in phrases:
        pn = norm_vi_key(str(p))
        if not pn:
            continue
        pn_clean = _strip_punct_for_match(pn)
        if not pn_clean:
            continue
        if pn.endswith(" "):
            if f" {pn_clean}" in padded:
                return True
        elif f" {pn_clean} " in padded:
            return True
    return False


def _mask_phrases(text_norm: str, phrases: list[str] | tuple[str, ...]) -> str:
    out = text_norm
    for p in sorted((norm_vi_key(str(x)) for x in phrases if str(x).strip()), key=len, reverse=True):
        if p and p in out:
            out = out.replace(p, " ")
    return " ".join(out.split())


def classify_out_of_scope_semantic(
    query: str,
    *,
    embed_fn: EmbedFn | None = None,
) -> str | None:
    """Classify whether a query falls outside WikiCrop agronomy (`market_price` | `realtime_weather` | `household_cooking` | None).

    Uses dense E5 embeddings with contrastive `in_domain_agronomy` anchor when available,
    plus data-driven ontology markers & sparse Vietnamese n-gram scoring for zero-AI / offline mode.
    """
    qn = norm_vi_key(query or "")
    if not qn:
        return None
    cfg = load_router_config()
    meta = cfg.get("ood_metadata") or {}
    cal = cfg.get("calibration") or {}

    masked = _mask_phrases(qn, meta.get("safe_agronomic_phrases") or [])
    if not masked:
        return None

    has_forecast_word = "dự báo" in masked
    has_meteo = _contains_any_phrase(masked, meta.get("meteo_markers") or [])
    has_rt_time = _contains_any_phrase(masked, meta.get("realtime_temporal_markers") or [])
    has_agro_keep = _contains_any_phrase(masked, meta.get("agronomic_domain_keep_cues") or [])
    has_agro_climate = _contains_any_phrase(masked, meta.get("agronomic_climate_cues") or [])
    has_market_phrase = _contains_any_phrase(masked, meta.get("market_markers") or [])
    has_gia_unit_pair = (
        (" giá " in f" {masked} " or masked.startswith("giá ") or masked.endswith(" giá"))
        and _contains_any_phrase(masked, meta.get("market_price_token_pairs") or [])
    )
    has_cooking_phrase = _contains_any_phrase(masked, meta.get("cooking_markers") or [])

    if (has_forecast_word and has_meteo) or (has_meteo and has_rt_time and not has_agro_climate):
        return "realtime_weather"
    if has_cooking_phrase and not has_agro_keep:
        return "household_cooking"
    if has_market_phrase or has_gia_unit_pair:
        if "thời tiết" in masked or has_forecast_word:
            return "realtime_weather"
        return "market_price"

    # Semantic prototype check (catches paraphrased OOD questions outside explicit markers)
    scores, used_dense = _score_groups(masked, "ood_domains", embed_fn=embed_fn)
    if not scores:
        return None
    in_domain_sc = float(scores.get("in_domain_agronomy", 0.0))
    ood_items = [(k, float(v)) for k, v in scores.items() if k != "in_domain_agronomy"]
    if not ood_items:
        return None
    best_ood, best_sc = max(ood_items, key=lambda x: x[1])
    min_ood = float(cal.get("ood_min_e5", 0.80) if used_dense else cal.get("ood_min_tfidf", 0.24))
    margin = float(
        cal.get("ood_contrast_margin_e5", 0.02) if used_dense else cal.get("ood_contrast_margin_tfidf", 0.04)
    )
    if best_sc < min_ood or (best_sc - in_domain_sc) < margin:
        return None
    if best_ood == "realtime_weather" and not (has_forecast_word or has_rt_time):
        return None
    if best_ood == "household_cooking" and has_agro_keep:
        return None
    return best_ood


def classify_query_intents_semantic(
    query: str,
    *,
    embed_fn: EmbedFn | None = None,
) -> set[str]:
    """Return matched business/query intent labels from `semantic_router_config.json`.

    Combines data-driven `intent_markers` with dense E5 / sparse n-gram prototype scoring
    so both exact phrasings and unseen paraphrases work reliably even when local AI is off.
    """
    qn = norm_vi_key(query or "")
    if not qn:
        return set()
    cfg = load_router_config()
    cal = cfg.get("calibration") or {}
    markers_map = cfg.get("intent_markers") or {}

    matched: set[str] = set()
    for intent_name, phrases in markers_map.items():
        if isinstance(phrases, list) and _contains_any_phrase(qn, phrases):
            matched.add(str(intent_name))

    scores, used_dense = _score_groups(qn, "query_intents", embed_fn=embed_fn)
    if scores:
        min_sc = float(cal.get("intent_min_e5", 0.80) if used_dense else cal.get("intent_min_tfidf", 0.26))
        for intent_name, sc in scores.items():
            if float(sc) >= min_sc:
                matched.add(str(intent_name))

    # Avoid false positive on bare "giữa" or "so sánh" unless matched intentionally
    return matched


def is_asking_if_banned_semantic(
    query: str,
    *,
    embed_fn: EmbedFn | None = None,
) -> bool:
    """Distinguish 'is it banned?' (True) from 'is it permitted/legal to use?' (False) via ontology & semantic scoring."""
    qn = norm_vi_key(query or "")
    if not qn:
        return False
    cfg = load_router_config()
    markers_map = cfg.get("intent_markers") or {}

    if _contains_any_phrase(qn, markers_map.get("bvtv_ask_permitted") or []):
        return False
    if "không bị cấm" in qn or "chưa bị cấm" in qn:
        return False
    if _contains_any_phrase(qn, markers_map.get("bvtv_ask_if_banned") or []):
        return True

    if embed_fn is not None:
        scores, used_dense = _score_groups(qn, "query_intents", embed_fn=embed_fn)
        if used_dense and scores:
            sc_perm = float(scores.get("bvtv_ask_permitted", 0.0))
            sc_ban = float(scores.get("bvtv_ask_if_banned", 0.0))
            if sc_perm >= 0.80 and sc_perm >= sc_ban:
                return False
            if sc_ban >= 0.82 and sc_ban > sc_perm + 0.02:
                return True
    return False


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
    # Split long multi-facet queries on clause separators so short facets are not diluted
    sub_queries = [s.strip() for s in re.split(r"[,;?]|\s+(?:và|hoặc|cùng)\s+", query) if len(s.strip()) >= 4]
    ref_texts = [query, *sub_queries]
    for sq in sub_queries:
        for asp, _sc in detect_query_aspects_semantic(sq, embed_fn=embed_fn):
            if asp not in aspect_names:
                aspect_names.append(asp)
    for asp in aspect_names:
        protos = (rel_groups.get(asp) or {}).get("prototypes_vi") or []
        ref_texts.extend(str(p) for p in protos[:3] if str(p).strip())

    # Add aspect-relevant trait prototypes when query asks about a trait
    trait_names = detect_recommendation_traits_semantic(query, embed_fn=embed_fn)
    trait_groups = cfg.get("trait_groups") or {}
    for tn in trait_names:
        ref_texts.extend(str(p) for p in (trait_groups.get(tn) or [])[:2] if str(p).strip())

    matched_idxs: set[int] = set()
    if embed_fn is not None:
        try:
            ref_vecs = [embed_fn(t) for t in ref_texts if t.strip()]
            thr = float(min_score if min_score is not None else cal.get("clause_sim_min_e5", 0.77))
            for idx, cl in enumerate(clauses):
                cl_vec = embed_fn(cl)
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
        # Dynamic facet check: match clauses containing key bigrams/words from short sub-queries
        cl_norm = norm_vi_key(cl)
        for sq in sub_queries:
            sq_toks = [t for t in re.findall(r"[^\W\d_]+", norm_vi_key(sq), flags=re.UNICODE) if len(t) >= 2]
            if len(sq_toks) >= 2:
                hit_bg = any(f"{sq_toks[i]} {sq_toks[i+1]}" in cl_norm for i in range(len(sq_toks) - 1))
                if hit_bg:
                    matched_idxs.add(idx)
                    break
    return matched_idxs
