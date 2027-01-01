"""Data-driven v7 Semantic Router powered by dense multilingual-e5-small prototypes & symmetric TieBreaker.

Zero Bucket A keyword whitelists (`intent_markers`, `ood_metadata`, `query_hint_groups` removed in v7).
All public functions fall back to the registered module-level singleton embedder via
`register_default_embed_fn(fn)` / `get_default_embed_fn()`. Sparse Unicode n-gram prototype scoring
is used only when no dense embedder is registered (e.g., offline unit tests).

Prefix invariant: `LocalTransformersEmbedder.embed_query` already prepends `"query: "`.
This module passes raw text directly to `embed_fn` and NEVER prepends `"query: "` or `"passage: "`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import threading
import unicodedata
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

# Cache prototype embeddings per embedder identity (safe for bound methods whose id() changes per access).
_PROTO_VEC_CACHE: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
_CUSTOM_PROTO_VEC_CACHE: dict[tuple[int, int, str], dict[str, Any]] = {}
_SPARSE_PROTO_CACHE: dict[str, dict[str, list[Counter[str]]]] = {}
_PROTO_CACHE_LOCK = threading.RLock()


def _embed_cache_key(fn: EmbedFn) -> tuple[int, int]:
    """Stable cache key for functions and bound methods (avoids re-encoding 600+ prototypes per call)."""
    self_obj = getattr(fn, "__self__", None)
    func_obj = getattr(fn, "__func__", None)
    if self_obj is not None and func_obj is not None:
        return (id(self_obj), id(func_obj))
    return (0, id(fn))


def _canonicalize_for_router(text: str) -> str:
    """Deterministic Unicode NFC + casefold canonicalizer for 100% casing & diacritic-form invariance."""
    s = unicodedata.normalize("NFC", text or "").casefold()
    s = unicodedata.normalize("NFC", s)
    return re.sub(r"\s+", " ", s).strip()


_FOLDED_SKIP_TOKS = frozenset({"ph", "npk", "ec", "wp", "sc", "sp", "f1", "wg", "od", "sl", "br"})


def _fold_vi_accents(text: str) -> str:
    """Fold Vietnamese diacritics (đ/Đ -> d/D, strip Unicode Mn combining marks)."""
    s = (text or "").replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")


def _needs_folded_space(canon_q: str) -> bool:
    """Return True when a post-slot query has unaccented Vietnamese words needing folded prototype space."""
    from wikicrop_kg.local_ai.vi_input_norm import parse_vi_syllable_5slot

    toks = [
        t for t in re.findall(r"[^\W_]+", canon_q or "", re.UNICODE)
        if len(t) >= 2 and not any(ch.isdigit() for ch in t) and t not in _FOLDED_SKIP_TOKS
    ]
    # Exclude non-Vietnamese Latin scientific names so accented queries with binomials stay accented
    vi_toks = [t for t in toks if any(ord(ch) > 127 for ch in t) or parse_vi_syllable_5slot(t) is not None]
    if len(vi_toks) < 2:
        return False
    accented_n = sum(1 for t in vi_toks if any(ord(ch) > 127 for ch in t))
    ratio = accented_n / len(vi_toks)
    if ratio < 0.35:
        return True
    cur = 0
    max_consec_ascii = 0
    for t in vi_toks:
        if all("a" <= ch <= "z" for ch in t):
            cur += 1
            max_consec_ascii = max(max_consec_ascii, cur)
        else:
            cur = 0
    return max_consec_ascii >= 3 or (max_consec_ascii >= 2 and ratio < 0.72)


def _l2_normalize(v: list[float]) -> list[float]:
    n = _vec_norm(v)
    if n <= 1e-12:
        return v
    return [x / n for x in v]


def _compute_unit_mean(vecs: list[list[float]]) -> list[float]:
    """Compute unit direction mu_hat = mean(e_i) / ||mean(e_i)||_2 (Ren, Sun & Liang, ICML 2026)."""
    if not vecs:
        return []
    d = len(vecs[0])
    if d == 0:
        return []
    inv_n = 1.0 / len(vecs)
    mu = [sum(v[i] for v in vecs) * inv_n for i in range(d)]
    return _l2_normalize(mu)


def _r2_project(v: list[float], mu_hat: list[float]) -> list[float]:
    """Refined Renormalization (R2): project out mean cone direction mu_hat, then L2-renormalize."""
    if not v or not mu_hat or len(v) != len(mu_hat):
        return _l2_normalize(v)
    vn = _l2_normalize(v)
    dot = sum(x * y for x, y in zip(vn, mu_hat, strict=True))
    proj = [x - dot * y for x, y in zip(vn, mu_hat, strict=True)]
    pn = _vec_norm(proj)
    if pn <= 1e-12:
        return vn
    return [x / pn for x in proj]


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
    with _PROTO_CACHE_LOCK:
        _PROTO_VEC_CACHE.clear()
        _CUSTOM_PROTO_VEC_CACHE.clear()
        _SPARSE_PROTO_CACHE.clear()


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
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logging.getLogger(__name__).warning("Could not load semantic router ontology %s: %s", _CONFIG_PATH, exc)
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


@lru_cache(maxsize=16)
def _get_section_idf(section: str, folded: bool = False) -> tuple[dict[str, float], float]:
    """Compute smooth IDF weights dynamically across all prototypes of a config section (zero word lists)."""
    cfg = load_router_config()
    sec = cfg.get(section) or {}
    df: Counter[str] = Counter()
    n_docs = 0
    for g_name, val in sec.items():
        if str(g_name).startswith("_"):
            continue
        protos = val.get("prototypes_vi") if isinstance(val, dict) else val
        if not isinstance(protos, list):
            continue
        for p in protos:
            s = str(p).strip()
            if not s:
                continue
            n_docs += 1
            for k in _sparse_features(_fold_vi_accents(s) if folded else s):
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


def _get_proto_vectors(embed_fn: EmbedFn) -> dict[str, dict[str, Any]]:
    key = _embed_cache_key(embed_fn)
    with _PROTO_CACHE_LOCK:
        cached = _PROTO_VEC_CACHE.get(key)
    if cached is not None:
        return cached
    cfg = load_router_config()
    store: dict[str, dict[str, Any]] = {}
    sections = ("mode_prototypes", "relation_groups", "trait_groups", "ood_domains", "query_intents")
    local_emb: dict[str, list[float]] = {}

    def _enc(raw_p: str) -> list[float]:
        cp = _canonicalize_for_router(raw_p)
        v = local_emb.get(cp)
        if v is None:
            v = _l2_normalize(embed_fn(cp))
            local_emb[cp] = v
        return v

    for sec_name in sections:
        sec_def = cfg.get(sec_name) or {}
        raw_map: dict[str, list[list[float]]] = {}
        unique_canon: dict[str, list[float]] = {}
        for g_name, val in sec_def.items():
            protos = (val or {}).get("prototypes_vi") if isinstance(val, dict) else val
            if not isinstance(protos, list):
                continue
            vecs: list[list[float]] = []
            for p in protos:
                ps = str(p).strip()
                if not ps:
                    continue
                cp = _canonicalize_for_router(ps)
                if not cp:
                    continue
                v = _enc(cp)
                vecs.append(v)
                unique_canon.setdefault(cp, v)
            raw_map[g_name] = vecs
        mu_hat = _compute_unit_mean(list(unique_canon.values()))
        r2_map = {
            g_name: [_r2_project(v, mu_hat) for v in vecs]
            for g_name, vecs in raw_map.items()
        }
        entry: dict[str, Any] = {"raw": raw_map, "r2": r2_map, "mu_hat": mu_hat}
        # Keep ood_domains strictly in accented space to preserve calibrated OOD vs in-domain margins
        if sec_name != "ood_domains":
            raw_folded_map: dict[str, list[list[float]]] = {}
            uniq_folded: dict[str, list[float]] = {}
            for g_name, val in sec_def.items():
                protos = (val or {}).get("prototypes_vi") if isinstance(val, dict) else val
                if not isinstance(protos, list):
                    continue
                fvecs: list[list[float]] = []
                for p in protos:
                    fp = _fold_vi_accents(_canonicalize_for_router(str(p).strip()))
                    if not fp:
                        continue
                    fv = _enc(fp)
                    fvecs.append(fv)
                    uniq_folded.setdefault(fp, fv)
                raw_folded_map[g_name] = fvecs
            mu_hat_folded = _compute_unit_mean(list(uniq_folded.values()))
            r2_folded_map = {
                g_name: [_r2_project(v, mu_hat_folded) for v in fvecs]
                for g_name, fvecs in raw_folded_map.items()
            }
            entry["raw_folded"] = raw_folded_map
            entry["r2_folded"] = r2_folded_map
            entry["mu_hat_folded"] = mu_hat_folded
        store[sec_name] = entry

    with _PROTO_CACHE_LOCK:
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
    use_r2: bool = False,
) -> tuple[dict[str, float], bool]:
    """Score `text` against arbitrary `{group_name: [prototypes...]}` using dense E5 or sparse fallback.

    Reused by `trait_families.py` and `unit_registry.py` so every ontology classifier shares the
    exact same singleton E5 embedder without double-prefixing `"query: "`.
    Always applies Unicode NFC + casefold canonicalization for 100% casing invariance.
    """
    canon_text = _canonicalize_for_router(text)
    if not canon_text or not groups:
        return {}, False
    eff_embed = _resolve_embed_fn(embed_fn)
    if eff_embed is not None:
        try:
            q_vec_raw = _l2_normalize(eff_embed(canon_text))
            if _vec_norm(q_vec_raw) <= 1e-12:
                raise ValueError("zero-vector embedding")
            ek_s, ek_f = _embed_cache_key(eff_embed)
            g_sig = hashlib.sha1(
                json.dumps(
                    sorted((str(k), [str(p) for p in v]) for k, v in groups.items()),
                    ensure_ascii=False,
                ).encode("utf-8")
            ).hexdigest()[:12]
            ckey = (ek_s, ek_f, f"{cache_namespace}:{g_sig}")
            with _PROTO_CACHE_LOCK:
                cached = _CUSTOM_PROTO_VEC_CACHE.get(ckey)
            if cached is None:
                raw_map: dict[str, list[list[float]]] = {}
                uniq_vecs: dict[str, list[float]] = {}
                for name, protos in groups.items():
                    vs: list[list[float]] = []
                    for p in protos:
                        cp = _canonicalize_for_router(str(p))
                        if not cp:
                            continue
                        pv = uniq_vecs.get(cp)
                        if pv is None:
                            pv = _l2_normalize(eff_embed(cp))
                            uniq_vecs[cp] = pv
                        vs.append(pv)
                    raw_map[str(name)] = vs
                mu_hat = _compute_unit_mean(list(uniq_vecs.values()))
                r2_map = {n: [_r2_project(v, mu_hat) for v in vs] for n, vs in raw_map.items()}
                cached = {"raw": raw_map, "r2": r2_map, "mu_hat": mu_hat}
                with _PROTO_CACHE_LOCK:
                    if len(_CUSTOM_PROTO_VEC_CACHE) > 24:
                        _CUSTOM_PROTO_VEC_CACHE.clear()
                    _CUSTOM_PROTO_VEC_CACHE[ckey] = cached
            p_map = cached["r2"] if use_r2 else cached["raw"]
            q_vec = _r2_project(q_vec_raw, cached["mu_hat"]) if use_r2 else q_vec_raw
            scores: dict[str, float] = {}
            for name, vecs in p_map.items():
                if vecs:
                    sims = [_cosine_dense(q_vec, pv) for pv in vecs]
                    scores[name] = max(sims) if top_k <= 1 else _top_k_mean(sims, top_k)
            if scores:
                return scores, True
        except (OSError, RuntimeError, TypeError, ValueError):
            pass

    q_sp = _sparse_features(canon_text)
    if not q_sp:
        return {}, False
    sp_sig = hashlib.sha1(
        json.dumps(
            sorted((str(k), [str(p) for p in v]) for k, v in groups.items()),
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()[:12]
    sp_ckey = f"{cache_namespace}:{sp_sig}"
    with _PROTO_CACHE_LOCK:
        sp_map = _SPARSE_PROTO_CACHE.get(sp_ckey)
    if sp_map is None:
        sp_map = {
            str(name): [_sparse_features(str(p)) for p in protos if str(p).strip()]
            for name, protos in groups.items()
            if protos
        }
        with _PROTO_CACHE_LOCK:
            if len(_SPARSE_PROTO_CACHE) > 32:
                _SPARSE_PROTO_CACHE.clear()
            _SPARSE_PROTO_CACHE[sp_ckey] = sp_map
    scores_sp: dict[str, float] = {}
    for name, p_feats in sp_map.items():
        if not p_feats:
            continue
        sims_sp = [_cosine_sparse(q_sp, p_sp) for p_sp in p_feats]
        if sims_sp:
            scores_sp[name] = max(sims_sp) if top_k <= 1 else _top_k_mean(sims_sp, top_k)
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
    use_r2: bool = False,
) -> tuple[dict[str, float], bool]:
    """Score query against prototype groups using dense E5 (optionally R2-renormalized) or sparse n-grams.

    Always canonicalizes `query` via Unicode NFC + casefold for 100% casing invariance.
    Returns `(scores_by_group, used_dense)`.
    """
    cfg = load_router_config()
    sec = cfg.get(section) or {}
    canon_q = _canonicalize_for_router(query)
    if not canon_q or not sec:
        return {}, False

    use_folded = section != "ood_domains" and _needs_folded_space(canon_q)
    eff_embed = _resolve_embed_fn(embed_fn)
    if eff_embed is not None:
        try:
            sec_entry = _get_proto_vectors(eff_embed).get(section) or {}
            if use_folded and "raw_folded" in sec_entry and "r2_folded" in sec_entry:
                q_vec_raw = _l2_normalize(eff_embed(_fold_vi_accents(canon_q)))
                if _vec_norm(q_vec_raw) <= 1e-12:
                    raise ValueError("zero-vector embedding")
                proto_vecs = sec_entry["r2_folded"] if use_r2 else sec_entry["raw_folded"]
                q_vec = _r2_project(q_vec_raw, sec_entry.get("mu_hat_folded") or []) if use_r2 else q_vec_raw
            else:
                q_vec_raw = _l2_normalize(eff_embed(canon_q))
                if _vec_norm(q_vec_raw) <= 1e-12:
                    raise ValueError("zero-vector embedding")
                # Back-compat in case tests mock `_PROTO_VEC_CACHE` directly with plain dict[str, list[list[float]]]
                if "raw" in sec_entry and "r2" in sec_entry:
                    proto_vecs = sec_entry["r2"] if use_r2 else sec_entry["raw"]
                    q_vec = _r2_project(q_vec_raw, sec_entry.get("mu_hat") or []) if use_r2 else q_vec_raw
                else:
                    proto_vecs = sec_entry
                    q_vec = q_vec_raw
            scores: dict[str, float] = {}
            for g_name, vecs in proto_vecs.items():
                if vecs:
                    sims = [_cosine_dense(q_vec, pv) for pv in vecs]
                    scores[g_name] = max(sims) if top_k <= 1 else _top_k_mean(sims, top_k)
            if scores:
                return scores, True
        except (OSError, RuntimeError, TypeError, ValueError):
            pass

    q_sp_src = _fold_vi_accents(canon_q) if use_folded else canon_q
    q_sp_raw = _sparse_features(q_sp_src)
    if not q_sp_raw:
        return {}, False
    idf_map, def_idf = _get_section_idf(section, folded=use_folded)
    q_sp = _apply_idf(q_sp_raw, idf_map, def_idf)
    scores_sp: dict[str, float] = {}
    for g_name, val in sec.items():
        protos = val.get("prototypes_vi") if isinstance(val, dict) else val
        if not isinstance(protos, list) or not protos:
            continue
        sims_sp = [
            _cosine_sparse(
                q_sp,
                _apply_idf(
                    _sparse_features(_fold_vi_accents(str(p)) if use_folded else str(p)),
                    idf_map,
                    def_idf,
                ),
            )
            for p in protos
            if str(p).strip()
        ]
        if sims_sp:
            # Sparse n-gram fallback thresholds are calibrated on max prototype cosine (top_k=1)
            scores_sp[g_name] = max(sims_sp)
    return scores_sp, False


def _score_groups_sparse_only(query: str, section: str) -> dict[str, float]:
    """Score a query strictly via sparse Unicode n-gram IDF cosine, bypassing `_DEFAULT_EMBED_FN`."""
    canon_q = _canonicalize_for_router(query)
    if not canon_q:
        return {}
    cfg = load_router_config()
    sec = cfg.get(section) or {}
    use_folded = _needs_folded_space(canon_q)
    q_sp_src = _fold_vi_accents(canon_q) if use_folded else canon_q
    q_sp_raw = _sparse_features(q_sp_src)
    if not q_sp_raw:
        return {}
    idf_map, def_idf = _get_section_idf(section, folded=use_folded)
    q_sp = _apply_idf(q_sp_raw, idf_map, def_idf)
    scores_sp: dict[str, float] = {}
    for g_name, val in sec.items():
        protos = val.get("prototypes_vi") if isinstance(val, dict) else val
        if not isinstance(protos, list) or not protos:
            continue
        sims_sp = [
            _cosine_sparse(
                q_sp,
                _apply_idf(
                    _sparse_features(_fold_vi_accents(str(p)) if use_folded else str(p)),
                    idf_map,
                    def_idf,
                ),
            )
            for p in protos
            if str(p).strip()
        ]
        if sims_sp:
            scores_sp[g_name] = max(sims_sp)
    return scores_sp


_TYPED_SLOT_MAP: dict[str, str] = {
    "CayTrong": "cây trồng này",
    "GiongCay": "giống cây này",
    "PhanNhomGiong": "giống cây này",
    "SauBenh": "sâu bệnh này",
    "HoatChatDuongChat": "hoạt chất này",
    "SanPhamVatTu": "vật tư này",
    "NhomCay": "nhóm cây trồng này",
    "DiaDanh": "địa phương này",
    "TacGiaDonVi": "đơn vị tác giả này",
}
_TAXON_SLOT_BY_RANK: dict[str, str] = {
    "ho": "họ thực vật này",
    "bo": "bộ thực vật này",
    "chi": "chi thực vật này",
    "loai": "loài thực vật này",
    "gioi": "giới thực vật này",
}
_SKIP_DELEX_SURFACES = frozenset({
    "cây", "giống", "bệnh", "sâu", "thuốc", "đất", "nước", "phân", "rầy", "nấm",
    "cây trồng", "giống cây", "sâu bệnh", "bệnh hại", "sâu hại", "hoạt chất", "vật tư",
    "phân bón", "nhóm cây", "nhóm cây trồng", "thực vật", "nông sản", "dịch hại",
})
_CLASSIFIER_PREFIX_FOR_SLOT: dict[str, tuple[str, ...]] = {
    "cây trồng này": ("cây trồng ", "cây "),
    "giống cây này": ("giống cây ", "giống "),
    "sâu bệnh này": ("sâu bệnh ", "bệnh ", "sâu "),
    "hoạt chất này": ("hoạt chất ", "thuốc "),
    "vật tư này": ("vật tư ", "thuốc ", "phân bón ", "phân "),
    "nhóm cây trồng này": ("nhóm cây trồng ", "nhóm cây ", "nhóm "),
    "họ thực vật này": ("họ thực vật ", "họ "),
    "bộ thực vật này": ("bộ thực vật ", "bộ "),
    "chi thực vật này": ("chi thực vật ", "chi "),
    "loài thực vật này": ("loài thực vật ", "loài "),
    "địa phương này": ("thành phố ", "khu vực ", "tỉnh ", "vùng ", "miền "),
    "đơn vị tác giả này": ("tác giả ", "đơn vị "),
}


def delexicalize_query_with_entities(
    query: str,
    entities: list[dict[str, Any]] | None = None,
) -> tuple[str, bool]:
    """Replace resolved KG entity surfaces with natural-language Vietnamese typed slots.

    Prevents entity-confounded embeddings on short queries (e.g. `các loại khoai lang` ->
    `các loại cây trồng này`) using native XLM-R tokens (never `[CROP]` brackets or `X`).
    Zero hardcoded crop lists: operates strictly on the passed KG `entities`.
    """
    raw = (query or "").strip()
    if not raw or not entities:
        return raw, False
    canon = _canonicalize_for_router(raw)
    if not canon:
        return raw, False

    candidates: list[tuple[str, str, bool]] = []
    seen_surf: set[str] = set()
    for ent in entities:
        if not isinstance(ent, dict):
            continue
        lbl = str(ent.get("label") or ent.get("sub_label") or "").strip()
        if lbl == "PhanLoaiSinhHoc":
            rk = norm_vi_key(str(ent.get("rank") or ""))
            slot = _TAXON_SLOT_BY_RANK.get(rk, "họ thực vật này")
        else:
            slot = _TYPED_SLOT_MAP.get(lbl, "")
        if not slot:
            continue
        raw_surfs = [
            str(ent.get("ten") or ent.get("ten_chinh") or "").strip(),
            *(str(a or "").strip() for a in (ent.get("cach_goi") or [])),
            *(str(a or "").strip() for a in (ent.get("aliases") or [])),
        ]
        canon_ent_n = _canonicalize_for_router(str(ent.get("ten") or ent.get("ten_chinh") or "").strip())
        for rs in raw_surfs:
            sn = _canonicalize_for_router(rs)
            if len(sn) < 2 or sn in _SKIP_DELEX_SURFACES or sn in seen_surf:
                continue
            # Never consume the verb "trồng" via a CayTrong alias like "lúa trồng" when canonical "lúa" exists
            if lbl == "CayTrong" and canon_ent_n and sn == f"{canon_ent_n} trồng":
                continue
            is_chem_sym = bool(
                lbl in {"HoatChatDuongChat", "SanPhamVatTu"}
                and len(rs) <= 6
                and " " not in rs
                and re.fullmatch(r"[A-Za-z0-9]+", rs)
                and (sum(1 for ch in rs if ch.isupper()) >= 2 or bool(re.fullmatch(r"[A-Z][a-z]?", rs)))
            )
            if is_chem_sym and not re.search(rf"(?<![A-Za-z0-9_]){re.escape(rs)}(?![A-Za-z0-9_])", raw):
                continue
            seen_surf.add(sn)
            candidates.append((sn, slot, is_chem_sym))

    if not candidates:
        return raw, False

    candidates.sort(key=lambda item: (-len(item[0]), item[0]))
    use_folded_delex = _needs_folded_space(canon)
    canon_folded = _fold_vi_accents(canon) if use_folded_delex else None
    spans: list[tuple[int, int, str]] = []
    for sn, slot, is_chem in candidates:
        match_hay = canon
        match_needle = sn
        is_folded_match = False
        if use_folded_delex and not is_chem and canon_folded is not None:
            folded_sn = _fold_vi_accents(sn)
            if len(canon_folded) == len(canon) and folded_sn:
                match_hay = canon_folded
                match_needle = folded_sn
                is_folded_match = True
        for m in re.finditer(rf"(?<!\w){re.escape(match_needle)}(?!\w)", match_hay):
            st, en = m.start(), m.end()
            # Absorb immediately preceding matching classifier word to avoid "cây cây trồng này"
            prefix_txt = match_hay[:st]
            for cl_pref in _CLASSIFIER_PREFIX_FOR_SLOT.get(slot, ()):
                cl_cmp = _fold_vi_accents(cl_pref) if is_folded_match else cl_pref
                if prefix_txt.endswith(cl_cmp):
                    cand_st = st - len(cl_cmp)
                    if cand_st == 0 or not match_hay[cand_st - 1].isalnum():
                        st = cand_st
                        break
            if any(not (en <= a_st or st >= a_en) for a_st, a_en, _ in spans):
                continue
            spans.append((st, en, slot))

    if not spans:
        return raw, False
    spans.sort(key=lambda t: t[0])
    parts: list[str] = []
    cursor = 0
    for st, en, slot in spans:
        parts.append(canon[cursor:st])
        parts.append(slot)
        cursor = en
    parts.append(canon[cursor:])
    masked = re.sub(r"\s+", " ", "".join(parts)).strip()
    return (masked, masked != canon)


def _prepare_router_query(
    query: str,
    entities: list[dict[str, Any]] | None = None,
    *,
    embed_fn: EmbedFn | None = None,
) -> tuple[str, bool]:
    # De-lexicalized typed slots ("cây trồng này") are calibrated for dense SentencePiece E5-small;
    # keep raw surface tokens in sparse TF-IDF fallback to avoid literal slot collisions.
    if not entities or _resolve_embed_fn(embed_fn) is None:
        return query, False
    return delexicalize_query_with_entities(query, entities)


def route_query_v7(
    query: str,
    *,
    embed_fn: EmbedFn | None = None,
    tie_breaker: TieBreakerProtocol | None = None,
    entities: list[dict[str, Any]] | None = None,
) -> RouteDecision:
    """Route a user query using top-3 prototype mean cosine + temperature-calibrated entropy + TieBreaker.

    Invariants (v7 Q2=A):
    - Zero pre-embedding substring gates (`intent_markers`, `ood_metadata`, `query_hint_groups`).
    - When top-2 intents fall in the gray zone (`score_a - score_b <= gray_margin` or `H >= entropy_gray_hi`),
      invokes `tie_breaker` (default `DeterministicTieBreaker()`).
    - Strict tie-breaker domain: ONLY `{"A", "B", "BOTH", "U", "none"}`. Never emits `"OOD"` or `"out_of_domain"`.
    - Complementary intent pairs (e.g. `pest_damage` + `pesticide_treatment`) activate `BOTH`.
    """
    raw_q, _ = _prepare_router_query((query or "").strip(), entities, embed_fn=embed_fn)
    if not raw_q:
        return RouteDecision(primary_intent="", secondary_intents=(), all_intents=(), tie_choice="none", used_dense=False)

    cfg = load_router_config()
    cal = cfg.get("calibration") or {}
    top_k_proto = int(cal.get("route_top_k_proto", 3))
    temp_t = float(cal.get("temperature_T", 0.05))
    entropy_hi = float(cal.get("entropy_gray_hi", 0.82))

    raw_scores, used_dense = _score_groups(
        raw_q, "query_intents", embed_fn=embed_fn, top_k=top_k_proto, use_r2=True
    )
    scores = {k: v for k, v in raw_scores.items() if not k.startswith("_")}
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


def classify_mode_semantic(
    query: str,
    *,
    embed_fn: EmbedFn | None = None,
    entities: list[dict[str, Any]] | None = None,
) -> tuple[str, dict[str, float]]:
    """Classify query mode (`local` | `global` | `hybrid`) semantically from ontology prototypes."""
    cfg = load_router_config()
    cal = cfg.get("calibration") or {}
    eff_q, _ = _prepare_router_query(query, entities, embed_fn=embed_fn)
    scores, used_dense = _score_groups(eff_q, "mode_prototypes", embed_fn=embed_fn, top_k=2, use_r2=True)
    if not scores:
        return "hybrid", {}
    ordered = sorted(scores.items(), key=lambda x: -x[1])
    best_mode, best_sc = ordered[0]
    second_sc = ordered[1][1] if len(ordered) > 1 else 0.0
    min_top = float(cal.get("mode_min_e5_r2", 0.22)) if used_dense else 0.15
    margin = float(cal.get("mode_margin_e5_r2", 0.03)) if used_dense else 0.025
    if best_sc < min_top or best_sc - second_sc < margin:
        return "hybrid", scores
    return best_mode, scores


def detect_query_aspects_semantic(
    query: str,
    *,
    embed_fn: EmbedFn | None = None,
    entities: list[dict[str, Any]] | None = None,
) -> list[tuple[str, float]]:
    """Return semantically matched relation-group aspects ordered by score with R2 + contrastive null-class."""
    cfg = load_router_config()
    cal = cfg.get("calibration") or {}
    eff_q, _ = _prepare_router_query(query, entities, embed_fn=embed_fn)
    scores, used_dense = _score_groups(eff_q, "relation_groups", embed_fn=embed_fn, top_k=2, use_r2=True)
    if not scores:
        return []
    has_null = used_dense and ("_general_profile" in scores)
    null_sc = float(scores.get("_general_profile", -1.0)) if has_null else -1.0
    null_margin = float(
        cal.get("aspect_null_margin_e5_r2", 0.05) if used_dense else cal.get("aspect_null_margin_tfidf", 0.03)
    )
    pos_scores = {g: float(sc) for g, sc in scores.items() if not g.startswith("_")}
    if not pos_scores:
        return []
    ordered = sorted(pos_scores.items(), key=lambda x: -x[1])
    top_sc = ordered[0][1]
    min_top = float(cal.get("aspect_top_min_e5_r2", 0.28) if used_dense else cal.get("aspect_top_min_tfidf", 0.16))
    rel_margin = float(cal.get("aspect_rel_margin_e5_r2", 0.11) if used_dense else cal.get("aspect_rel_margin_tfidf", 0.08))
    if top_sc < min_top:
        return []
    if has_null and (top_sc - null_sc) < null_margin:
        return []
    return [
        (g, sc)
        for g, sc in ordered
        if sc >= min_top
        and (top_sc - sc) <= rel_margin
        and (not has_null or (sc - null_sc) >= null_margin)
    ]


def detect_recommendation_traits_semantic(
    query: str,
    *,
    embed_fn: EmbedFn | None = None,
    entities: list[dict[str, Any]] | None = None,
    allow_default_embed: bool = True,
) -> list[str]:
    """Detect variety trait families with R2 anisotropy correction and contrastive null-class gate."""
    cfg = load_router_config()
    cal = cfg.get("calibration") or {}
    if not allow_default_embed and embed_fn is None:
        scores = _score_groups_sparse_only(query, "trait_groups")
        used_dense = False
        eff_q = query
    else:
        eff_q, _ = _prepare_router_query(query, entities, embed_fn=embed_fn)
        scores, used_dense = _score_groups(eff_q, "trait_groups", embed_fn=embed_fn, top_k=2, use_r2=True)
    if not scores:
        return []
    has_null = "_neutral_no_trait" in scores
    null_sc = float(scores.get("_neutral_no_trait", -1.0)) if has_null else -1.0
    null_margin = float(
        cal.get("trait_null_margin_e5_r2", 0.08) if used_dense else cal.get("trait_null_margin_tfidf", 0.04)
    )
    pos_scores = {g: float(sc) for g, sc in scores.items() if not g.startswith("_")}
    if not pos_scores:
        return []
    ordered = sorted(pos_scores.items(), key=lambda x: -x[1])
    top_sc = ordered[0][1]
    min_top = float(cal.get("trait_min_e5_r2", 0.18) if used_dense else cal.get("trait_min_tfidf", 0.14))
    min_sec = float(cal.get("trait_secondary_min_e5_r2", 0.13) if used_dense else cal.get("trait_min_tfidf", 0.14))
    rel_margin = float(cal.get("trait_rel_margin_e5_r2", 0.13) if used_dense else cal.get("trait_rel_margin_tfidf", 0.07))
    hits: list[str] = []
    if top_sc >= min_top and (not has_null or (top_sc - null_sc) >= null_margin):
        hits = [
            g
            for g, sc in ordered
            if (not has_null or (sc - null_sc) >= null_margin)
            and (
                (sc >= min_top if not used_dense else (sc >= min_top and (top_sc - sc) <= rel_margin))
                or (sc >= min_sec and (top_sc - sc) <= rel_margin)
                or (used_dense and sc >= min_top)
            )
        ]
    elif used_dense and top_sc >= min_top:
        # Borderline dense gray-zone confirmation via sparse lexical scoring:
        # only fires when top positive trait strongly beats #2 (>=0.15) AND strictly clears null (>=0.04)
        # AND sparse lexical scoring independently ranks the exact same trait #1 above threshold & null.
        top_g = ordered[0][0]
        second_sc = ordered[1][1] if len(ordered) > 1 else 0.0
        if (top_sc - second_sc) >= 0.15 and (not has_null or (top_sc - null_sc) >= 0.04):
            sp_scores = _score_groups_sparse_only(query, "trait_groups")
            sp_pos = sorted(((g, float(v)) for g, v in sp_scores.items() if not g.startswith("_")), key=lambda x: -x[1])
            sp_null = float(sp_scores.get("_neutral_no_trait", -1.0)) if "_neutral_no_trait" in sp_scores else -1.0
            sp_min = float(cal.get("trait_min_tfidf", 0.14))
            sp_nm = float(cal.get("trait_null_margin_tfidf", 0.04))
            if sp_pos and sp_pos[0][0] == top_g and sp_pos[0][1] >= sp_min and (sp_pos[0][1] - sp_null) >= sp_nm:
                hits = [top_g]
    # Clause-level max scoring for conjunctive multi-trait queries ("ngắn ngày và năng suất cao")
    clauses = [c.strip() for c in re.split(r"[,;]+|\s+(?:và|với|kết\s+hợp|đồng\s+thời|vừa)\s+", eff_q, flags=re.IGNORECASE) if len(c.strip()) >= 4]
    if len(clauses) >= 2:
        for cl in clauses:
            cl_scores, cl_dense = _score_groups(cl, "trait_groups", embed_fn=embed_fn, top_k=2, use_r2=True)
            if not cl_scores:
                continue
            cl_null = float(cl_scores.get("_neutral_no_trait", -1.0)) if "_neutral_no_trait" in cl_scores else -1.0
            cl_nm = float(cal.get("trait_null_margin_e5_r2", 0.08) if cl_dense else cal.get("trait_null_margin_tfidf", 0.04))
            cl_min = float(cal.get("trait_min_e5_r2", 0.18) if cl_dense else cal.get("trait_min_tfidf", 0.14))
            cl_pos = [(g, float(sc)) for g, sc in cl_scores.items() if not g.startswith("_")]
            if not cl_pos:
                continue
            bg, bsc = max(cl_pos, key=lambda x: x[1])
            if bsc >= cl_min and (cl_null < -0.5 or (bsc - cl_null) >= cl_nm) and bg not in hits:
                hits.append(bg)
    return hits


def select_relevant_rel_types_semantic(
    query: str,
    *,
    wanted_traits: list[str] | None = None,
    rec_mode: bool = False,
    has_pest_focus: bool = False,
    has_mat_focus: bool = False,
    has_taxon_focus: bool = False,
    embed_fn: EmbedFn | None = None,
    entities: list[dict[str, Any]] | None = None,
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

    aspects = detect_query_aspects_semantic(query, embed_fn=embed_fn, entities=entities)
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
    entities: list[dict[str, Any]] | None = None,
) -> str | None:
    """Classify whether a query falls outside WikiCrop agronomy (`market_price` | `realtime_weather` | `household_cooking` | None).

    When resolved KG `entities` are supplied, scores the de-lexicalized natural-language typed-slot query
    so crop names (e.g. `khoai lang`) never collide with cooking prototypes containing `khoai tây`.
    Zero `ood_metadata` substring whitelists.
    """
    eff_q, _did_mask = _prepare_router_query(query, entities, embed_fn=embed_fn)
    qn = norm_vi_key(eff_q or "")
    if not qn:
        return None
    cfg = load_router_config()
    cal = cfg.get("calibration") or {}

    scores, used_dense = _score_groups(qn, "ood_domains", embed_fn=embed_fn, top_k=2)
    if not used_dense and _did_mask:
        raw_qn = norm_vi_key(query or "")
        if raw_qn and raw_qn != qn:
            scores, used_dense = _score_groups(raw_qn, "ood_domains", embed_fn=embed_fn, top_k=2)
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
    entities: list[dict[str, Any]] | None = None,
) -> set[str]:
    """Return matched intent labels from `semantic_router_config.json` via R2-corrected prototype similarity.

    Zero `intent_markers` keyword whitelists. Uses dense E5-small with R2 Refined Renormalization
    when registered/passed, else sparse fallback.
    """
    eff_q, _ = _prepare_router_query(query, entities, embed_fn=embed_fn)
    qn = norm_vi_key(eff_q or "")
    if not qn:
        return set()
    cfg = load_router_config()
    cal = cfg.get("calibration") or {}

    scores, used_dense = _score_groups(qn, "query_intents", embed_fn=embed_fn, top_k=2, use_r2=True)
    if not scores:
        return set()
    has_null = used_dense and ("_general_profile" in scores)
    null_sc = float(scores.get("_general_profile", -1.0)) if has_null else -1.0
    null_margin = float(
        cal.get("intent_null_margin_e5_r2", 0.04) if used_dense else cal.get("intent_null_margin_tfidf", 0.02)
    )
    pos_scores = {k: float(v) for k, v in scores.items() if not k.startswith("_")}
    if not pos_scores:
        return set()
    if used_dense:
        base_min = float(cal.get("intent_min_e5_r2", 0.36))
        rel_margin = float(cal.get("intent_rel_margin_e5_r2", 0.15))
        top1_sc = max(pos_scores.values())
        if top1_sc < base_min:
            return set()
        if has_null and (top1_sc - null_sc) < null_margin:
            return set()
        eff_min = max(base_min, top1_sc - rel_margin)
        matched = {
            intent_name
            for intent_name, sc in pos_scores.items()
            if sc >= eff_min and (not has_null or (sc - null_sc) >= null_margin)
        }
    else:
        min_sc = float(cal.get("intent_min_tfidf", 0.175))
        matched = {
            intent_name
            for intent_name, sc in pos_scores.items()
            if sc >= min_sc and (not has_null or (sc - null_sc) >= null_margin)
        }
    # Pure ontology entailment: asking if banned/permitted is always a subtype of bvtv_legality
    if {"bvtv_ask_if_banned", "bvtv_ask_permitted"} & matched:
        matched.add("bvtv_legality")
    return matched


def is_asking_if_banned_semantic(
    query: str,
    *,
    embed_fn: EmbedFn | None = None,
) -> bool:
    """Distinguish 'is it banned?' (True) from 'is it permitted/legal to use?' (False) via R2 prototype contrast."""
    qn = norm_vi_key(query or "")
    if not qn:
        return False
    # F-03: Explicit positive-permission phrasing without banned markers asks if permitted (NOT if banned).
    _has_perm_cue = bool(
        re.search(
            r"\b(?:còn\s+được\s+phép|được\s+phép\s+(?:sử\s+dụng|dùng|lưu\s+hành|phun)|có\s+thể\s+(?:dùng|phun|xịt)|có\s+dùng\s+được|con\s+duoc\s+phep|duoc\s+phep\s+(?:su\s+dung|dung))\b",
            qn,
        )
    )
    _has_ban_cue = bool(
        re.search(
            r"\b(?:bị\s+cấm|cấm\s+dùng|cấm\s+sử\s+dụng|cấm\s+lưu\s+hành|loại\s+bỏ|rút\s+khỏi|bi\s+cam|cam\s+dung)\b",
            qn,
        )
    )
    if _has_perm_cue and not _has_ban_cue:
        return False
    scores, used_dense = _score_groups(qn, "query_intents", embed_fn=embed_fn, top_k=2, use_r2=True)
    if not scores:
        return False
    sc_perm = float(scores.get("bvtv_ask_permitted", 0.0))
    sc_ban = float(scores.get("bvtv_ask_if_banned", 0.0))
    if used_dense:
        if sc_perm >= sc_ban:
            return False
        return bool(sc_ban >= 0.45 and sc_ban > sc_perm + 0.08)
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
            canon_refs = [_canonicalize_for_router(t) for t in ref_texts if t.strip()]
            ref_vecs_raw = [_l2_normalize(eff_embed(t)) for t in canon_refs if t]
            if not ref_vecs_raw or all(_vec_norm(rv) <= 1e-12 for rv in ref_vecs_raw):
                raise ValueError("zero-vector embedding")
            mu_hat: list[float] = []
            try:
                pv_store = _get_proto_vectors(eff_embed)
                mu_hat = list((pv_store.get("relation_groups") or {}).get("mu_hat") or [])
            except (OSError, RuntimeError, TypeError, ValueError):
                mu_hat = []
            if min_score is not None:
                thr = float(min_score)
                use_r2_cl = False
            elif mu_hat:
                thr = float(cal.get("clause_sim_min_e5_r2", 0.24))
                use_r2_cl = True
            else:
                thr = float(cal.get("clause_sim_min_e5", 0.77))
                use_r2_cl = False
            ref_vecs = [_r2_project(rv, mu_hat) for rv in ref_vecs_raw] if use_r2_cl else ref_vecs_raw
            for idx, cl in enumerate(clauses):
                cl_c = _canonicalize_for_router(cl)
                cl_raw = _l2_normalize(eff_embed(cl_c))
                cl_vec = _r2_project(cl_raw, mu_hat) if use_r2_cl else cl_raw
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
