"""Xuất và nạp GraphRAG Index cục bộ (`data/graphrag_index/`) cho Local Search & Global Map-Reduce Search."""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.entity_linker_v712 import post_filter_linked_entities
from wikicrop_kg.graph.safety_filters import (
    is_safe_entity,
    is_safe_fact,
    is_safe_rel,
    is_safe_text_unit,
)
from wikicrop_kg.graph.semantic_router import score_named_prototype_groups
from wikicrop_kg.graph.soil_amendment import (
    SOIL_CONDITION_CUES,
    extract_material_search_patterns,
    is_soil_amendment_query,
    matches_strict_chemical_entity,
)

if TYPE_CHECKING:
    from wikicrop_kg.graph.neo4j_loader import GraphBundle

logger = logging.getLogger(__name__)

_MEGA_PLANTAE_KEYS = frozenset({"taxon:plantae", "phanloaisinhhoc:plantae"})


def resolve_manifest_embedding_config(
    manifest: dict[str, Any] | None,
    *,
    default_backend: str = "",
    default_model: str = "",
    default_dim: int = 384,
) -> tuple[str, str, int]:
    """Đọc cấu hình embedding nhất quán từ manifest v5.x (top-level) và v6.0 (`embeddings`)."""
    m = manifest if isinstance(manifest, dict) else {}
    emb_cfg = m.get("embeddings") if isinstance(m.get("embeddings"), dict) else {}
    backend = str(m.get("embedding_backend") or emb_cfg.get("backend") or default_backend)
    model_from_backend = (
        backend.split(":", 1)[1]
        if ":" in backend and backend.lower().startswith("transformers:")
        else ""
    )
    model = str(m.get("embedding_model") or emb_cfg.get("model") or model_from_backend or default_model)
    raw_dim = m.get("embedding_dim") or emb_cfg.get("dim")
    try:
        dim = int(raw_dim) if raw_dim not in (None, "") else int(default_dim)
    except (TypeError, ValueError):
        dim = int(default_dim)
    return backend, model, dim
_TAXON_KEY_PREFIXES = ("taxon:", "phanloaisinhhoc:")
_GROUP_KEY_PREFIXES = ("group:", "nhomcay:")
_SUBGROUP_KEY_PREFIXES = ("subgroup:", "phannhomgiong:")
_AUTHOR_KEY_PREFIXES = ("tacgia:", "tacgiadonvi:")
_CANONICAL_TRAIT_FAMILIES = frozenset({
    "hinh_dang_cau_truc", "thoi_gian_sinh_truong", "mau_sac", "kich_thuoc_hinh_thai",
    "nang_suat", "pham_chat_cam_quan", "ham_luong_dinh_duong", "khac",
    "kha_nang_sinh_san_ra_hoa", "chieu_cao_cay", "khang_sau_benh_stress",
    "ty_le_thanh_phan", "khoi_luong", "mat_do_khoang_cach", "di_truyen_te_bao",
    "do_am_luong_mua", "nhiet_do", "dien_tich_kinh_te", "dat_ph_do_man",
    "phan_bo_thich_nghi", "thoi_vu_thang",
})
_RANK_NORM_MAP = {
    "gioi": "gioi", "kingdom": "gioi", "giới": "gioi",
    "nganh": "nganh", "phylum": "nganh", "ngành": "nganh",
    "lop": "lop", "class": "lop", "lớp": "lop",
    "bo": "bo", "order": "bo", "bộ": "bo",
    "ho": "ho", "family": "ho", "họ": "ho",
    "phan ho": "phan_ho", "subfamily": "phan_ho", "phân họ": "phan_ho",
    "tong": "tong", "tribe": "tong", "tông": "tong",
    "chi": "chi", "genus": "chi",
    "phan chi": "phan_chi", "subgenus": "phan_chi", "phân chi": "phan_chi",
    "loai": "loai", "species": "loai", "loài": "loai",
    "duoi loai": "duoi_loai", "subspecies": "duoi_loai", "dưới loài": "duoi_loai",
}
_PHASE_COMPAT_MAP: dict[str, frozenset[str]] = {
    "lam_dat": frozenset({"lam_dat", "mat_do"}),
    "mat_do": frozenset({"mat_do", "lam_dat"}),
    "tuoi_nuoc": frozenset({"tuoi_nuoc", "nuoc"}),
    "nuoc": frozenset({"nuoc", "tuoi_nuoc"}),
}
_AUX_CLAUSE_SPLIT_RE = re.compile(
    r"(?:(?<!\d),(?!\d)|[;:]|\s+(?:và|với|cùng|kết\s+hợp|hay|hoặc|so\s+với|đối\s+chiếu|giữa)\s+)",
    re.IGNORECASE | re.UNICODE,
)


def _get_taxon_rank(key: str, ent: dict[str, Any] | None = None) -> str:
    """Resolve normalized taxonomic rank from either v5.x 3-part keys or v6.0 entity['rank']."""
    k = str(key or "")
    if k.startswith("taxon:"):
        parts = k.split(":", 2)
        if len(parts) >= 3 and parts[1]:
            rn = norm_vi_key(parts[1])
            return _RANK_NORM_MAP.get(rn, parts[1].lower())
    if ent is not None:
        raw_r = norm_vi_key(str(ent.get("rank") or ""))
        if raw_r:
            return _RANK_NORM_MAP.get(raw_r, raw_r.replace(" ", "_"))
    return ""


def _phases_compatible(fact_phase: str, wanted_phases: set[str]) -> bool:
    fp = str(fact_phase or "").strip().lower()
    if not fp or not wanted_phases:
        return False
    if fp in wanted_phases:
        return True
    return bool(_PHASE_COMPAT_MAP.get(fp, frozenset()) & wanted_phases)


@lru_cache(maxsize=4096)
def _cached_assign_trait_family(trait_name: str, canonical_unit: str) -> str:
    from wikicrop_kg.canonicalize.trait_families import assign_trait_family

    return assign_trait_family(trait_name, canonical_unit)


def _resolve_fact_trait_family(fact: dict[str, Any]) -> str:
    tf = str(fact.get("trait_family") or "").strip().lower()
    if tf in _CANONICAL_TRAIT_FAMILIES:
        return tf
    tn = str(fact.get("trait_name") or "").strip()
    if not tn:
        return ""
    cu = str(fact.get("canonical_unit") or fact.get("unit_raw") or "").strip()
    return _cached_assign_trait_family(tn, cu)


def score_aux_intents_clause_max(
    query: str,
    protos: dict[str, tuple[str, ...]],
    *,
    cache_namespace: str,
    embed_fn: Any = None,
) -> tuple[dict[str, float], bool]:
    """Compute elementwise max of R2 prototype scores over full query and non-decimal clauses (RC-3)."""
    q_raw = str(query or "").strip()
    if not q_raw or not protos:
        return {}, False
    candidates = [q_raw]
    for seg in _AUX_CLAUSE_SPLIT_RE.split(q_raw):
        cleaned = re.sub(r'^[\s"\'“”()?!.]+|[\s"\'“”()?!.]+$', "", seg).strip()
        if len(cleaned) >= 6 and cleaned != q_raw and cleaned not in candidates:
            candidates.append(cleaned)
    max_scores: dict[str, float] = {}
    used_dense_any = False
    for cand in candidates[:6]:
        sc, used_dense = score_named_prototype_groups(
            cand,
            protos,
            cache_namespace=cache_namespace,
            embed_fn=embed_fn,
            top_k=1,
            use_r2=True,
        )
        if used_dense:
            used_dense_any = True
        for k, v in sc.items():
            if v > max_scores.get(k, -1.0):
                max_scores[k] = v
    return max_scores, used_dense_any

_ONTOLOGY_DIR = Path(__file__).resolve().parents[3] / "data" / "ontology"


def _load_ontology_json(name: str) -> dict[str, Any]:
    p = _ONTOLOGY_DIR / name
    if not p.is_file():
        logger.warning("Missing ontology JSON %s", p)
        raise RuntimeError(f"Missing ontology JSON: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.warning("Could not load ontology JSON %s: %s", p, exc)
        raise RuntimeError(f"Could not load ontology JSON {p}: {exc}") from exc
    if not isinstance(data, dict):
        logger.warning("Invalid ontology JSON %s: expected dict, got %s", p, type(data).__name__)
        raise TypeError(f"Invalid ontology JSON {p}: expected dict, got {type(data).__name__}")
    return data


_VI_LEX_IDX = _load_ontology_json("vi_normalization_lexicon.json")
_UNIT_REG_IDX = _load_ontology_json("unit_registry.json")
_AG_CONCEPTS_IDX = _load_ontology_json("agronomic_concepts.json")

_VI_STOPWORDS = frozenset(str(x) for x in (_VI_LEX_IDX.get("vi_stopwords") or ()))
_TOKEN_RE = re.compile(r"[^\W\d_][\w-]+|\d+", re.UNICODE)
_SINGLE_CAP_RE = re.compile(r"\b[A-Z]\b")

_QUERY_DIM_SCALES_RAW: dict[str, Any] = _UNIT_REG_IDX.get("query_dimension_scales") or {}
_UNIT_SCALE: dict[str, tuple[str, float]] = {
    str(k).lower(): (str(v["dim"]), float(v["scale"]))
    for k, v in _QUERY_DIM_SCALES_RAW.items()
    if isinstance(v, dict) and v.get("dim") and v.get("scale") is not None
}
_UNIT_DIM_HINTS: dict[str, list[str]] = {
    str(k): [str(h) for h in (v or []) if h]
    for k, v in (_UNIT_REG_IDX.get("unit_dimension_to_metric_hints") or {}).items()
}
_QUERY_METRIC_PROTOS: dict[str, tuple[str, ...]] = {
    str(k): tuple(str(p) for p in (v or []) if str(p).strip())
    for k, v in (_UNIT_REG_IDX.get("query_metric_prototypes") or {}).items()
}
_UNIT_REGEX_PARTS: list[str] = sorted(
    [
        str(v.get("regex_pat") or re.escape(str(k)))
        for k, v in _QUERY_DIM_SCALES_RAW.items()
        if isinstance(v, dict) and bool(v.get("in_query_regex"))
    ],
    key=len,
    reverse=True,
)
_UNIT_PAT = "|".join(_UNIT_REGEX_PARTS) if _UNIT_REGEX_PARTS else r"%"
_NUM_PAT = r"(-?\d+(?:[.,]\d+)?)"
_RANGE_RE = re.compile(
    rf"(?:(?:từ|tu|khoảng|khoang)\s+{_NUM_PAT}\s*({_UNIT_PAT})?\s*(?:đến|den|tới|toi|-|–)\s*{_NUM_PAT}\s*({_UNIT_PAT})?|{_NUM_PAT}\s*({_UNIT_PAT})?\s*[-–]\s*{_NUM_PAT}\s*({_UNIT_PAT}))(?=\s|$|[,.;:?!])",
    re.IGNORECASE | re.UNICODE,
)
_GE_RE = re.compile(
    rf"(?:(?:>=|≥|tối\s+thiểu|toi\s+thieu|ít\s+nhất|it\s+nhat)\s*{_NUM_PAT}\s*({_UNIT_PAT})?|(?:từ|tu)\s+{_NUM_PAT}\s*({_UNIT_PAT})?\s*(?:trở\s+lên|tro\s+len))(?=\s|$|[,.;:?!])",
    re.IGNORECASE | re.UNICODE,
)
_GT_RE = re.compile(
    rf"(?:>|trên|tren|lớn\s+hơn|lon\s+hon|cao\s+hơn|cao\s+hon|nhiều\s+hơn|nhieu\s+hon|vượt|vuot)\s*{_NUM_PAT}\s*({_UNIT_PAT})?(?=\s|$|[,.;:?!])",
    re.IGNORECASE | re.UNICODE,
)
_LE_RE = re.compile(
    rf"(?:(?:<=|≤|tối\s+đa|toi\s+da|không\s+quá|khong\s+qua)\s*{_NUM_PAT}\s*({_UNIT_PAT})?|{_NUM_PAT}\s*({_UNIT_PAT})?\s*(?:trở\s+xuống|tro\s+xuong))(?=\s|$|[,.;:?!])",
    re.IGNORECASE | re.UNICODE,
)
_LT_RE = re.compile(
    rf"(?:<|dưới|duoi|nhỏ\s+hơn|nho\s+hon|thấp\s+hơn|thap\s+hon|ít\s+hơn|it\s+hon)\s*{_NUM_PAT}\s*({_UNIT_PAT})?(?=\s|$|[,.;:?!])",
    re.IGNORECASE | re.UNICODE,
)


def _norm_unit_str(unit: str) -> str:
    return (
        re.sub(r"\s+", " ", (unit or "").strip().lower())
        .replace("° c", "°c")
        .replace("° brix", "°brix")
    )


def _canonicalize_unit_value(value: float, unit: str) -> tuple[str, float] | None:
    u = _norm_unit_str(unit)
    if not u:
        return None
    entry = _UNIT_SCALE.get(u)
    if entry is None:
        return None
    return entry[0], value * entry[1]


def infer_metric_hint_semantic(
    raw: str,
    match_span: tuple[int, int] | int,
    unit: str,
    *,
    embed_fn: Any = None,
) -> str:
    """Suy ra ngữ cảnh chỉ tiêu đơn-nhãn quanh biểu thức số (QUDT dim candidates + local clause R2, F-01/F-10)."""
    u = _norm_unit_str(unit)
    start, end = (match_span, match_span) if isinstance(match_span, int) else match_span
    scale_entry = _UNIT_SCALE.get(u) if u else None
    candidates: list[str] = []
    if scale_entry is not None:
        raw_cands = _UNIT_DIM_HINTS.get(scale_entry[0])
        if raw_cands is not None and len(raw_cands) == 0:
            return ""
        candidates = list(raw_cands or ())
    if len(candidates) == 1:
        return candidates[0]

    # Slice local clause window around the numeric constraint so multi-constraint queries never bleed across clauses
    left_raw = raw[max(0, start - 48) : start]
    right_raw = raw[end : min(len(raw), end + 24)]
    left_clause = re.split(r"[,;]|(?:\s+(?:và|nhưng|hoặc|cùng)\s+)", left_raw, flags=re.IGNORECASE)[-1]
    right_clause = re.split(r"[,;.?]|(?:\s+(?:và|nhưng|hoặc|cùng)\s+)", right_raw, flags=re.IGNORECASE)[0]
    window = norm_vi_key(f"{left_clause} {right_clause}".strip())
    if not window:
        return candidates[0] if candidates else ""

    # Short explicit unitless markers inside the local window
    if not u:
        if re.search(r"\bph\b", window):
            return "ph"
        if re.search(r"\bbrix\b", window):
            return "brix"

    cand_protos = {
        k: _QUERY_METRIC_PROTOS[k]
        for k in (candidates if candidates else list(_QUERY_METRIC_PROTOS.keys()))
        if k in _QUERY_METRIC_PROTOS
    }
    if not cand_protos:
        return candidates[0] if candidates else ""
    scores, used_dense = score_named_prototype_groups(
        window,
        cand_protos,
        cache_namespace=f"query_metric_hints_v75:{','.join(sorted(cand_protos))}",
        embed_fn=embed_fn,
        top_k=1,
        use_r2=True,
    )
    if not scores:
        return ""
    best_k, best_v = max(scores.items(), key=lambda kv: kv[1])
    thr = 0.08 if used_dense else 0.12
    if best_v >= thr:
        return best_k
    return ""


def _infer_metric_hint(raw: str, match_start: int, unit: str) -> str:
    return infer_metric_hint_semantic(raw, match_start, unit)


def parse_numeric_constraints(query: str) -> list[dict[str, Any]]:
    """Phân tích điều kiện so sánh số học (> X, < X, >= X, <= X, từ X đến Y) kèm đơn vị quy đổi và ngữ cảnh chỉ tiêu."""
    raw = query or ""
    constraints: list[dict[str, Any]] = []
    used_spans: list[tuple[int, int]] = []

    def _overlaps(span: tuple[int, int]) -> bool:
        return any(not (span[1] <= s or span[0] >= e) for s, e in used_spans)

    def _infer_unit(unit_candidate: str | None, match_start: int) -> str:
        u = _norm_unit_str(unit_candidate or "")
        if u:
            return u
        prefix = norm_vi_key(raw[max(0, match_start - 28) : match_start])
        if re.search(r"\bph\b", prefix):
            return "ph"
        if re.search(r"\bbrix\b", prefix):
            return "brix"
        return ""

    for m in _RANGE_RE.finditer(raw):
        if _overlaps(m.span()):
            continue
        used_spans.append(m.span())
        lo_s = m.group(1) or m.group(5)
        u1_s = m.group(2) or m.group(6) or ""
        hi_s = m.group(3) or m.group(7)
        u2_s = m.group(4) or m.group(8) or ""
        if not lo_s or not hi_s:
            continue
        lo_raw = float(lo_s.replace(",", "."))
        hi_raw = float(hi_s.replace(",", "."))
        u1 = _norm_unit_str(u1_s)
        u2 = _norm_unit_str(u2_s)
        if u1 and u2 and u1 != u2:
            c1 = _canonicalize_unit_value(lo_raw, u1)
            c2 = _canonicalize_unit_value(hi_raw, u2)
            if c1 is not None and c2 is not None and c1[0] == c2[0]:
                scale_u2 = _UNIT_SCALE.get(u2, (c2[0], 1.0))[1]
                lo = c1[1] / scale_u2 if scale_u2 else lo_raw
                hi = c2[1] / scale_u2 if scale_u2 else hi_raw
                unit = u2
            else:
                lo, hi = lo_raw, hi_raw
                unit = _infer_unit(u2_s or u1_s, m.start())
        else:
            lo, hi = lo_raw, hi_raw
            unit = _infer_unit(u2_s or u1_s, m.start())
        if lo > hi:
            lo, hi = hi, lo
        hint = infer_metric_hint_semantic(raw, m.span(), unit)
        constraints.append({"op": "between", "min_val": lo, "max_val": hi, "unit": unit, "metric_hint": hint})

    for m in _GE_RE.finditer(raw):
        if _overlaps(m.span()):
            continue
        used_spans.append(m.span())
        val_str = m.group(1) or m.group(3)
        unit_str = m.group(2) or m.group(4)
        val = float(val_str.replace(",", "."))
        unit = _infer_unit(unit_str, m.start())
        hint = infer_metric_hint_semantic(raw, m.span(), unit)
        constraints.append({"op": ">=", "min_val": val, "max_val": val, "unit": unit, "metric_hint": hint})

    for m in _LE_RE.finditer(raw):
        if _overlaps(m.span()):
            continue
        used_spans.append(m.span())
        val_str = m.group(1) or m.group(3)
        unit_str = m.group(2) or m.group(4)
        val = float(val_str.replace(",", "."))
        unit = _infer_unit(unit_str, m.start())
        hint = infer_metric_hint_semantic(raw, m.span(), unit)
        constraints.append({"op": "<=", "min_val": val, "max_val": val, "unit": unit, "metric_hint": hint})

    # Negated inequality bounds: "không dưới X" -> >= X, "không vượt quá/không trên X" -> <= X
    for m_neg_ge in re.finditer(r"(?:không|khong)\s+(?:dưới|duoi)\s+(\d+(?:[.,]\d+)?)\s*([%‰a-zà-ỹđ°/]+)?", raw, flags=re.IGNORECASE):
        if _overlaps(m_neg_ge.span()):
            continue
        used_spans.append(m_neg_ge.span())
        val = float(m_neg_ge.group(1).replace(",", "."))
        unit = _infer_unit(m_neg_ge.group(2), m_neg_ge.start())
        hint = infer_metric_hint_semantic(raw, m_neg_ge.span(), unit)
        constraints.append({"op": ">=", "min_val": val, "max_val": val, "unit": unit, "metric_hint": hint})
    for m_neg_le in re.finditer(r"(?:không|khong)\s+(?:vượt\s+quá|vuot\s+qua|trên|tren)\s+(\d+(?:[.,]\d+)?)\s*([%‰a-zà-ỹđ°/]+)?", raw, flags=re.IGNORECASE):
        if _overlaps(m_neg_le.span()):
            continue
        used_spans.append(m_neg_le.span())
        val = float(m_neg_le.group(1).replace(",", "."))
        unit = _infer_unit(m_neg_le.group(2), m_neg_le.start())
        hint = infer_metric_hint_semantic(raw, m_neg_le.span(), unit)
        constraints.append({"op": "<=", "min_val": val, "max_val": val, "unit": unit, "metric_hint": hint})

    for m in _GT_RE.finditer(raw):
        if _overlaps(m.span()):
            continue
        pre_txt = norm_vi_key(raw[max(0, m.start() - 28) : m.start()])
        val = float(m.group(1).replace(",", "."))
        unit = _infer_unit(m.group(2), m.start())
        # Ignore rate preposition "trên 1 ha" (means "per 1 ha", NOT "> 1 ha")
        if unit == "ha" and (val == 1.0 or re.search(r"(?:mật\s+độ|năng\s+suất|sản\s+lượng|liều\s+lượng|bón|cây|kg|tấn|tạ)\s*$", pre_txt)):
            continue
        if re.search(r"\bkhông\s+$", pre_txt):
            continue
        used_spans.append(m.span())
        hint = infer_metric_hint_semantic(raw, m.span(), unit)
        constraints.append({"op": ">", "min_val": val, "max_val": val, "unit": unit, "metric_hint": hint})

    for m in _LT_RE.finditer(raw):
        if _overlaps(m.span()):
            continue
        pre_txt = norm_vi_key(raw[max(0, m.start() - 12) : m.start()])
        if re.search(r"\bkhông\s+$", pre_txt):
            continue
        used_spans.append(m.span())
        val = float(m.group(1).replace(",", "."))
        unit = _infer_unit(m.group(2), m.start())
        hint = infer_metric_hint_semantic(raw, m.span(), unit)
        constraints.append({"op": "<", "min_val": val, "max_val": val, "unit": unit, "metric_hint": hint})

    # pH interval without "từ ... đến" (e.g. "pH đất 5,5 - 6,5")
    for m_ph_r in re.finditer(
        r"\bph\s*(?:đất\s*)?(?:khoảng|tầm|từ|=|là)?\s*(\d+(?:[.,]\d+)?)\s*(?:[-–—]|đến|tới)\s*(\d+(?:[.,]\d+)?)",
        raw,
        flags=re.IGNORECASE,
    ):
        if _overlaps(m_ph_r.span()):
            continue
        lo_p = float(m_ph_r.group(1).replace(",", "."))
        hi_p = float(m_ph_r.group(2).replace(",", "."))
        if 0.0 <= lo_p <= 14.0 and 0.0 <= hi_p <= 14.0:
            used_spans.append(m_ph_r.span())
            if lo_p > hi_p:
                lo_p, hi_p = hi_p, lo_p
            constraints.append({"op": "between", "min_val": lo_p, "max_val": hi_p, "unit": "ph", "metric_hint": "ph"})

    # Q45: single-value approximate pH queries (e.g. "pH khoảng 4,5") not captured by range/inequality
    for m_ph in re.finditer(
        r"\bph\s*(?:đất\s*)?(?:khoảng|tầm|cỡ|khoang|=|là)?\s*(\d+(?:[.,]\d+)?)",
        raw,
        flags=re.IGNORECASE,
    ):
        if _overlaps(m_ph.span()):
            continue
        used_spans.append(m_ph.span())
        ph_val = float(m_ph.group(1).replace(",", "."))
        if 0.0 <= ph_val <= 14.0:
            constraints.append({"op": "contains_point", "min_val": ph_val, "max_val": ph_val, "unit": "ph", "metric_hint": "ph"})

    return constraints


def _fact_matches_metric_hint(fact: dict[str, Any], hint: str) -> bool:
    """Kiểm tra QuanSatTinhTrang có cùng loại chỉ tiêu với metric_hint của constraint hay không."""
    if not hint:
        return True
    tn = norm_vi_key(str(fact.get("trait_name") or ""))
    tf = _resolve_fact_trait_family(fact)
    if hint == "ph":
        return bool(re.search(r"\bph\b", tn)) or "ph " in tn or tn.endswith(" ph")
    if hint == "brix":
        return any(k in tn for k in ("brix", "độ ngọt", "chất khô hòa tan", "chất rắn hòa tan"))
    if hint == "salinity":
        return any(k in tn for k in ("độ mặn", "chịu mặn", "mặn"))
    if hint == "nang_suat":
        return tf == "nang_suat" or any(k in tn for k in ("năng suất", "sản lượng"))
    if hint == "thoi_gian_sinh_truong":
        return tf == "thoi_gian_sinh_truong" or any(k in tn for k in ("thời gian sinh trưởng", "tgst", "thu hoạch", "chín", "sinh trưởng"))
    if hint == "chieu_cao_cay":
        return tf == "chieu_cao_cay" or "chiều cao" in tn
    if hint == "nhiet_do":
        return tf == "nhiet_do" or "nhiệt độ" in tn
    if hint == "do_am_luong_mua":
        return tf == "do_am_luong_mua" or "lượng mưa" in tn or "độ ẩm" in tn
    if hint == "ham_luong_dinh_duong":
        if any(k in tn for k in ("độ ẩm", "lượng mưa", "brix", "mặn", "tỷ lệ nảy mầm")):
            return False
        return tf == "ham_luong_dinh_duong" or any(
            k in tn for k in ("protein", "đạm", "dầu", "béo", "tinh bột", "đường", "vitamin", "khoáng", "dinh dưỡng", "amylose")
        )
    if hint == "storage_phi_days":
        if tf == "thoi_gian_sinh_truong":
            return False
        return any(k in tn for k in ("bảo quản", "cách ly", "phi", "hạn sử dụng", "lưu trữ"))
    if hint == "dosage_conc":
        return any(k in tn for k in ("nồng độ", "liều lượng", "pha", "phun"))
    return True


def evaluate_fact_constraints_strict(fact: dict[str, Any], constraints: list[dict[str, Any]]) -> str:
    """Đánh giá chặt 1 QuanSatTinhTrang: 'contained' | 'overlap' | 'mismatch' | 'other_dim' | 'uncomparable'."""
    if not constraints or fact.get("fact_type") != "QuanSatTinhTrang":
        return "uncomparable"
    canon_unit_raw = str(fact.get("canonical_unit") or "").strip()
    if canon_unit_raw and (fact.get("canonical_value_min") is not None or fact.get("canonical_value_max") is not None):
        raw_min = fact.get("canonical_value_min")
        raw_max = fact.get("canonical_value_max")
        f_unit = _norm_unit_str(canon_unit_raw)
    else:
        raw_min = fact.get("gia_tri_min")
        raw_max = fact.get("gia_tri_max")
        f_unit = _norm_unit_str(str(fact.get("unit_raw") or canon_unit_raw or ""))
    if raw_min is None and raw_max is None:
        return "uncomparable"
    try:
        f_min = float(raw_min if raw_min is not None else raw_max)
        f_max = float(raw_max if raw_max is not None else raw_min)
    except (TypeError, ValueError):
        return "uncomparable"
    if f_min > f_max:
        f_min, f_max = f_max, f_min

    tn_low = norm_vi_key(str(fact.get("trait_name") or ""))
    if not f_unit and re.search(r"\bph\b", tn_low):
        f_unit = "ph"
    has_other_dim = False
    comparable_statuses: list[str] = []
    _yield_dims = {"yield", "yield_yr"}
    for c in constraints:
        hint = str(c.get("metric_hint") or "")
        if hint and not _fact_matches_metric_hint(fact, hint):
            has_other_dim = True
            continue
        q_unit = str(c.get("unit") or "")
        q_lo_raw = float(c["min_val"])
        q_hi_raw = float(c["max_val"])
        is_salinity_ctx = False
        if q_unit == "brix" and f_unit in {"%", "brix", "°brix", ""}:
            if hint == "brix" or "brix" in tn_low or "độ ngọt" in tn_low:
                q_lo, q_hi = q_lo_raw, q_hi_raw
                v_lo, v_hi = f_min, f_max
            else:
                has_other_dim = True
                continue
        elif q_unit:
            if not f_unit:
                has_other_dim = True
                continue
            # F-12: Salinity-scoped g/l <-> permille equivalence (1 g/l == 1 ‰ for salt concentration only)
            is_salinity_ctx = hint == "salinity" or "mặn" in tn_low or "salinity" in tn_low
            _sal_permille_units = {"g/l", "g/lít", "g/lit", "‰", "phần nghìn", "phan nghin", "ppt"}
            if is_salinity_ctx and q_unit in _sal_permille_units and f_unit in _sal_permille_units:
                q_lo, q_hi = q_lo_raw, q_hi_raw
                v_lo, v_hi = f_min, f_max
            elif is_salinity_ctx and q_unit in _sal_permille_units and f_unit == "%":
                q_lo, q_hi = q_lo_raw, q_hi_raw
                v_lo, v_hi = f_min * 10.0, f_max * 10.0
            elif is_salinity_ctx and q_unit == "%" and f_unit in _sal_permille_units:
                q_lo, q_hi = q_lo_raw * 10.0, q_hi_raw * 10.0
                v_lo, v_hi = f_min, f_max
            else:
                q_unit_norm = re.sub(r"/\s*(?:vụ|vu)$", "", q_unit).strip()
                f_unit_norm = re.sub(r"/\s*(?:vụ|vu)$", "", f_unit).strip()
                q_canon_lo = _canonicalize_unit_value(q_lo_raw, q_unit_norm)
                q_canon_hi = _canonicalize_unit_value(q_hi_raw, q_unit_norm)
                f_canon_lo = _canonicalize_unit_value(f_min, f_unit_norm)
                f_canon_hi = _canonicalize_unit_value(f_max, f_unit_norm)
                if q_canon_lo is not None and f_canon_lo is not None and q_canon_hi is not None and f_canon_hi is not None:
                    dims_ok = q_canon_lo[0] == f_canon_lo[0] or (
                        q_canon_lo[0] in _yield_dims and f_canon_lo[0] in _yield_dims
                    )
                    if not dims_ok:
                        has_other_dim = True
                        continue
                    q_lo, q_hi = q_canon_lo[1], q_canon_hi[1]
                    v_lo, v_hi = f_canon_lo[1], f_canon_hi[1]
                elif q_unit_norm == f_unit_norm:
                    q_lo, q_hi = q_lo_raw, q_hi_raw
                    v_lo, v_hi = f_min, f_max
                else:
                    has_other_dim = True
                    continue
        else:
            q_lo, q_hi = q_lo_raw, q_hi_raw
            v_lo, v_hi = f_min, f_max

        op = c["op"]
        is_sal_upper_bound = bool(
            is_salinity_ctx
            and (
                f_min == 0.0
                or re.search(
                    r"\b(?:lên\s+đến|tối\s+đa|đến|tới|dưới)\b",
                    norm_vi_key(str(fact.get("raw_value") or "")),
                )
            )
        )
        c_status = "mismatch"
        if op == ">":
            if v_lo > q_lo or (is_sal_upper_bound and v_hi > q_lo):
                c_status = "contained"
            elif v_hi > q_lo:
                c_status = "overlap"
        elif op == ">=":
            if v_lo >= q_lo or (is_sal_upper_bound and v_hi >= q_lo):
                c_status = "contained"
            elif v_hi >= q_lo:
                c_status = "overlap"
        elif op == "<":
            if v_hi < q_hi:
                c_status = "contained"
            elif v_lo < q_hi:
                c_status = "overlap"
        elif op == "<=":
            if v_hi <= q_hi:
                c_status = "contained"
            elif v_lo <= q_hi:
                c_status = "overlap"
        elif op == "contains_point":
            if v_lo <= q_lo <= v_hi:
                c_status = "contained"
        else:
            # between [q_lo, q_hi]
            if v_lo >= q_lo and v_hi <= q_hi:
                c_status = "contained"
            elif v_hi >= q_lo and v_lo <= q_hi:
                c_status = "overlap"
        if c_status == "mismatch":
            return "mismatch"
        comparable_statuses.append(c_status)
    if comparable_statuses:
        return "overlap" if "overlap" in comparable_statuses else "contained"
    return "other_dim" if has_other_dim else "uncomparable"


def _evaluate_fact_constraints(fact: dict[str, Any], constraints: list[dict[str, Any]]) -> str:
    """Kiểm tra 1 QuanSatTinhTrang trước các điều kiện số học: match | mismatch | other_dim | uncomparable."""
    res = evaluate_fact_constraints_strict(fact, constraints)
    if res in {"contained", "overlap"}:
        return "match"
    return res


def _compile_lexicon_alternation(patterns: list[Any]) -> re.Pattern[str]:
    clean = [str(p).strip() for p in (patterns or []) if str(p).strip()]
    if not clean:
        return re.compile(r"(?!)")
    return re.compile(r"\b(?:" + "|".join(clean) + r")\b", re.IGNORECASE | re.UNICODE)


_TAX_COMPOUND_MASK_RE = _compile_lexicon_alternation(_VI_LEX_IDX.get("tax_compound_mask_patterns") or [])


def has_taxonomy_query_intent(query: str) -> dict[str, bool]:
    """Nhận diện chính xác ý định hỏi phân loại sinh học / nhóm cây (khử nhiễu 'phân' bón và từ ghép 'Bắc Bộ', 'bộ rễ', 'chi phí')."""
    q_norm = norm_vi_key(query or "")
    q_masked = _TAX_COMPOUND_MASK_RE.sub(" ", q_norm)
    toks = set(re.findall(r"[^\W\d_][\w-]+|\d+", q_masked, re.UNICODE))
    ask_ho = "họ" in toks
    ask_chi = "chi" in toks
    ask_bo = "bộ" in toks
    ask_loai = bool(
        re.search(
            r"\b(?:thuộc\s+loài(?!\s+cây\s+trồng\s+nhóm)|loài\s+nào|loài\s+thực\s+vật|tên\s+khoa\s+học|danh\s+pháp)\b",
            q_masked,
        )
    )
    ask_phan_loai = "phân loại" in q_masked
    ask_nhom = "nhóm" in toks and any(
        k in q_norm for k in ("thuộc nhóm", "nhóm cây", "nhóm nào", "phân nhóm", "thuộc loài cây trồng nhóm")
    )
    is_tax = ask_ho or ask_chi or ask_bo or ask_loai or ask_phan_loai
    return {
        "is_tax": is_tax,
        "ask_ho": ask_ho,
        "ask_chi": ask_chi,
        "ask_bo": ask_bo,
        "ask_loai": ask_loai,
        "ask_phan_loai": ask_phan_loai,
        "ask_nhom": ask_nhom,
    }


def _content_tokens(text: str) -> list[str]:
    raw = text or ""
    norm = norm_vi_key(raw)
    toks = [t for t in _TOKEN_RE.findall(norm) if len(t) >= 2 and t not in _VI_STOPWORDS]
    cap_toks = [c.lower() for c in _SINGLE_CAP_RE.findall(raw)]
    if not cap_toks:
        return toks
    seen = set(toks)
    for c in cap_toks:
        if c not in seen:
            seen.add(c)
            toks.append(c)
    return toks


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def export_graphrag_index(
    bundle: GraphBundle,
    out_dir: Path,
    *,
    embedding_backend: str = "hash",
    embedding_model: str = "",
    embedding_dim: int = 384,
) -> dict[str, Any]:
    """Xuất toàn bộ GraphBundle + embedding sang thư mục GraphRAG Index cục bộ tự chứa."""
    from wikicrop_kg.graph.neo4j_loader import enrich_communities_v54

    out_dir.mkdir(parents=True, exist_ok=True)
    if bundle.communities:
        enrich_communities_v54(bundle, embedding_dim=embedding_dim)
    page_titles = {int(p["page_id"]): p["title"] for p in bundle.pages}
    page_types = {int(p["page_id"]): str(p.get("page_type") or "") for p in bundle.pages}

    # 1) TextUnits (loại bỏ vector nặng khỏi JSONL vì đã nén trong embeddings.npz)
    # V7 fail-closed: loại main_page / list / variety_list / quarantined / reference / excluded units
    unit_rows: list[dict[str, Any]] = []
    unit_vecs: list[list[float]] = []
    unit_ids: list[str] = []
    actual_dim = embedding_dim
    for u in bundle.text_units:
        pid = int(u["page_id"])
        ptype = str(u.get("page_type") or page_types.get(pid, "")).strip().lower()
        ptitle = page_titles.get(pid, "")
        is_ref = bool(u.get("is_reference_section", False) or u.get("chunk_kind") == "reference_section")
        is_q = bool(u.get("source_quarantined", False))
        is_excl = bool(u.get("exclude_from_retrieval", False))
        unit_payload = {
            **u,
            "page_id": pid,
            "page_title": ptitle,
            "page_type": ptype,
            "is_reference_section": is_ref,
            "source_quarantined": is_q,
            "exclude_from_retrieval": is_excl,
        }
        if not is_safe_text_unit(unit_payload):
            continue
        vec = u.get("embedding") or []
        if vec:
            actual_dim = len(vec)
        unit_vecs.append(vec or [0.0] * actual_dim)
        unit_ids.append(u["unit_id"])
        unit_rows.append({
            "unit_id": u["unit_id"],
            "page_id": pid,
            "page_title": ptitle,
            "page_type": ptype,
            "order_index": int(u["order_index"]),
            "chunk_kind": u["chunk_kind"],
            "heading_path": u["heading_path"],
            "clean_text": u["clean_text"],
            "source_quarantined": is_q,
            "is_reference_section": is_ref,
            "exclude_from_retrieval": is_excl,
        })

    # 2) Entities (Layer 1 + Layer 2)
    entity_rows: list[dict[str, Any]] = []
    entity_name_by_key: dict[str, str] = {}
    for label, items, key_field in (
        ("CayTrong", bundle.crops, "crop_key"),
        ("GiongCay", bundle.varieties, "variety_key"),
        ("NhomCay", bundle.crop_groups, "key"),
        ("PhanNhomGiong", bundle.variety_subgroups, "key"),
        ("PhanLoaiSinhHoc", bundle.taxa, "taxon_key"),
    ):
        for it in items:
            ek = it[key_field]
            ten = it.get("ten", "")
            entity_name_by_key[ek] = ten
            row_e: dict[str, Any] = {
                "entity_key": ek,
                "label": label,
                "ten": ten,
                "cach_goi": list(it.get("cach_goi", [])),
                "mo_ta": it.get("mo_ta", ""),
                "plantdb_id": it.get("plantdb_id", ""),
            }
            if label == "CayTrong":
                row_e["vai_tro"] = it.get("vai_tro", "cay_trong")
            entity_rows.append(row_e)
    for c in bundle.concepts:
        ck = c["concept_key"]
        entity_name_by_key[ck] = c.get("ten", "")
        entity_rows.append({
            "entity_key": ck,
            "label": c["sub_label"],
            "ten": c.get("ten", ""),
            "cach_goi": list(c.get("cach_goi", [])),
            "mo_ta": c.get("mo_ta", ""),
            "properties": c.get("properties", {}),
        })

    # 3) Facts (N-ary Layer 3 với subject, khái niệm và trích dẫn CHUNG_MINH_BOI đã giải mã sẵn)
    fact_subject: dict[str, tuple[str, str]] = {}
    fact_trait: dict[str, str] = {}
    fact_pests: dict[str, list[str]] = {}
    fact_materials: dict[str, list[str]] = {}
    fact_avoid_materials: dict[str, list[str]] = {}
    fact_replaces: dict[str, list[str]] = {}
    fact_baseline: dict[str, list[str]] = {}
    fact_concept_keys: dict[str, list[str]] = {}
    fact_evidence: dict[str, list[dict[str, str]]] = {}
    domain_rels: list[dict[str, Any]] = []
    comm_targets: dict[str, list[str]] = {}
    comm_parent: dict[str, str] = {}
    prov_labels = {"TaiLieuNguon", "DoanVanBan", "TheLoaiWiki", "PhienChay"}
    non_rel_export_labels = prov_labels | {"QuanSatTinhTrang", "HuongDanDacTri", "BuocCanhTac", "CongDong"}

    for e in bundle.edges:
        rt = e["rel_type"]
        sl, sk = e["src_label"], e["src_key"]
        dl, dk = e["dst_label"], e["dst_key"]
        if rt in {"DO_TINH_TRANG", "DAC_TRI_CHO", "SU_DUNG_VAT_TU", "TRANH_VAT_TU", "O_GIAI_DOAN", "TRONG_DIEU_KIEN", "AP_DUNG_TAI", "LIEN_QUAN_DEN", "DOI_CHUNG_VOI"}:
            fact_concept_keys.setdefault(sk, []).append(dk)
        if rt in {"CO_QUAN_SAT", "CO_HUONG_DAN_DAC_TRI", "CO_BUOC_CANH_TAC"}:
            fact_subject[dk] = (sk, entity_name_by_key.get(sk, sk))
        elif rt == "DO_TINH_TRANG":
            fact_trait[sk] = entity_name_by_key.get(dk, dk)
        elif rt == "DAC_TRI_CHO":
            fact_pests.setdefault(sk, []).append(entity_name_by_key.get(dk, dk))
        elif rt == "SU_DUNG_VAT_TU":
            fact_materials.setdefault(sk, []).append(entity_name_by_key.get(dk, dk))
        elif rt == "TRANH_VAT_TU":
            fact_avoid_materials.setdefault(sk, []).append(entity_name_by_key.get(dk, dk))
        elif rt == "THAY_THE_CHO" and sl == "BuocCanhTac" and dl == "BuocCanhTac":
            fact_replaces.setdefault(sk, []).append(dk)
        elif rt == "DOI_CHUNG_VOI" and sl == "QuanSatTinhTrang":
            fact_baseline.setdefault(sk, []).append(entity_name_by_key.get(dk, dk))
        elif rt == "CHUNG_MINH_BOI":
            uid = str(dk)
            pid = int(uid.split(":")[1]) if uid.startswith("u:") and uid.split(":")[1].isdigit() else -1
            props = e.get("props") or {}
            quotes_raw = props.get("evidence_quotes") or [props.get("quote", "")]
            seen_q = {(item.get("unit_id"), item.get("quote")) for item in fact_evidence.get(sk, [])}
            for q in quotes_raw:
                q_str = str(q or "")
                if (uid, q_str) in seen_q:
                    continue
                seen_q.add((uid, q_str))
                fact_evidence.setdefault(sk, []).append({
                    "unit_id": uid,
                    "page_title": page_titles.get(pid, ""),
                    "quote": q_str,
                    "char_start": props.get("char_start"),
                    "char_end": props.get("char_end"),
                })
        elif rt == "TOM_TAT" and sl == "CongDong":
            tname = entity_name_by_key.get(dk, dk)
            if tname:
                comm_targets.setdefault(sk, []).append(tname)
        elif rt == "BAO_GOM" and sl == "CongDong" and dl == "CongDong":
            comm_parent[dk] = sk

        if sl not in non_rel_export_labels and dl not in non_rel_export_labels and rt != "CHUNG_MINH_BOI":
            domain_rels.append({
                "rel_type": rt,
                "src_label": sl,
                "src_key": sk,
                "src_name": entity_name_by_key.get(sk, sk),
                "dst_label": dl,
                "dst_key": dk,
                "dst_name": entity_name_by_key.get(dk, dk),
                "props": e.get("props", {}),
            })

    fact_rows: list[dict[str, Any]] = []
    for obs in bundle.observations:
        fid = obs["fact_id"]
        subj_key, subj_name = fact_subject.get(fid, ("", ""))
        fact_rows.append({
            "fact_id": fid,
            "fact_type": "QuanSatTinhTrang",
            "subject_key": subj_key,
            "subject_name": subj_name,
            "trait_name": fact_trait.get(fid, ""),
            "trait_family": obs.get("trait_family", ""),
            "gia_tri_min": obs.get("gia_tri_min"),
            "gia_tri_max": obs.get("gia_tri_max"),
            "canonical_unit": obs.get("canonical_unit", ""),
            "raw_value": obs.get("raw_value", ""),
            "unit_raw": obs.get("unit_raw", ""),
            "unit_conversion_status": obs.get("unit_conversion_status", ""),
            "comparison_type": obs.get("comparison_type", "absolute"),
            "season": obs.get("season", ""),
            "stage_names": list(obs.get("stage_names", [obs["stage_name"]] if obs.get("stage_name") else [])),
            "condition_names": list(obs.get("condition_names", [])),
            "location_names": list(obs.get("location_names", [])),
            "ocr_temp_suspect": bool(obs.get("ocr_temp_suspect", False)),
            "unit_anomaly": bool(obs.get("unit_anomaly", False)),
            "source_quarantined": bool(obs.get("source_quarantined", False)),
            "concept_keys": sorted(set(fact_concept_keys.get(fid, []))),
            "baseline_subject_name": (
                (obs.get("baseline_subject_name") or "").strip()
                or (fact_baseline[fid][0] if fact_baseline.get(fid) else None)
            ) or None,
            "conflict_flag": bool(obs.get("conflict_flag", False)),
            "evidence": fact_evidence.get(fid, []),
        })
    for pg in bundle.pesticide_guidances:
        fid = pg["fact_id"]
        subj_key, subj_name = fact_subject.get(fid, ("", ""))
        fact_rows.append({
            "fact_id": fid,
            "fact_type": "HuongDanDacTri",
            "subject_key": subj_key,
            "subject_name": subj_name,
            "target_pests": fact_pests.get(fid, []),
            "materials": fact_materials.get(fid, []),
            "dosage_text": pg.get("dosage_text", ""),
            "timing_text": pg.get("timing_text", ""),
            "generic_untargeted": bool(pg.get("generic_untargeted", False)),
            "unit_anomaly": bool(pg.get("unit_anomaly", False)),
            "regulatory_status": pg.get("regulatory_status", "standard"),
            "banned_materials": list(pg.get("banned_materials", [])),
            "source_quarantined": bool(pg.get("source_quarantined", False)),
            "concept_keys": sorted(set(fact_concept_keys.get(fid, []))),
            "replaces_fact_id": (fact_replaces[fid][0] if fact_replaces.get(fid) else None),
            "evidence": fact_evidence.get(fid, []),
        })
    for step in bundle.cultivation_steps:
        fid = step["fact_id"]
        subj_key, subj_name = fact_subject.get(fid, ("", ""))
        fact_rows.append({
            "fact_id": fid,
            "fact_type": "BuocCanhTac",
            "subject_key": subj_key,
            "subject_name": subj_name,
            "phase": step.get("phase", ""),
            "step_order": step.get("step_order", 0),
            "summary": step.get("summary", ""),
            "materials": fact_materials.get(fid, []),
            "avoid_materials": fact_avoid_materials.get(fid, []),
            "stage_names": list(step.get("stage_names", [step["stage_name"]] if step.get("stage_name") else [])),
            "condition_names": list(step.get("condition_names", [])),
            "location_names": list(step.get("location_names", [])),
            "ocr_temp_suspect": bool(step.get("ocr_temp_suspect", False)),
            "unit_anomaly": bool(step.get("unit_anomaly", False)),
            "regulatory_status": step.get("regulatory_status", "standard"),
            "banned_materials": list(step.get("banned_materials", [])),
            "source_quarantined": bool(step.get("source_quarantined", False)),
            "concept_keys": sorted(set(fact_concept_keys.get(fid, []))),
            "replaces_fact_id": (fact_replaces[fid][0] if fact_replaces.get(fid) else None),
            "evidence": fact_evidence.get(fid, []),
        })

    # 4) Communities (Tầng 6)
    comm_rows: list[dict[str, Any]] = []
    comm_vecs: list[list[float]] = []
    comm_keys: list[str] = []
    for c in bundle.communities:
        vec = c.get("embedding") or [0.0] * actual_dim
        comm_vecs.append(vec)
        ck = c["community_key"]
        comm_keys.append(ck)
        comm_rows.append({
            "community_key": ck,
            "level": int(c.get("level", 0)),
            "tieu_de": c.get("tieu_de", ""),
            "tom_tat": c.get("tom_tat", ""),
            "diem_noi_bat": list(c.get("diem_noi_bat", [])),
            "sau_benh_chinh": list(c.get("sau_benh_chinh", [])),
            "ky_thuat_chinh": list(c.get("ky_thuat_chinh", [])),
            "do_quan_trong": float(c.get("do_quan_trong", 0.0)),
            "member_count": int(c.get("member_count", 0)),
            "taxonomy_only": bool(c.get("taxonomy_only", False)),
            "parent_community_key": c.get("parent_community_key") or comm_parent.get(ck),
            "target_entities": sorted(set(comm_targets.get(ck, []))),
        })

    _write_jsonl(out_dir / "text_units.jsonl", unit_rows)
    _write_jsonl(out_dir / "entities.jsonl", entity_rows)
    _write_jsonl(out_dir / "facts.jsonl", fact_rows)
    _write_jsonl(out_dir / "relationships.jsonl", domain_rels)
    _write_jsonl(out_dir / "communities.jsonl", comm_rows)

    unit_arr = (
        np.asarray(unit_vecs, dtype=np.float32)
        if unit_vecs
        else np.zeros((0, actual_dim), dtype=np.float32)
    )
    comm_arr = (
        np.asarray(comm_vecs, dtype=np.float32)
        if comm_vecs
        else np.zeros((0, actual_dim), dtype=np.float32)
    )
    np.savez_compressed(
        out_dir / "embeddings.npz",
        unit_embeddings=unit_arr,
        unit_ids=np.asarray(unit_ids),
        community_embeddings=comm_arr,
        community_keys=np.asarray(comm_keys),
    )

    manifest = {
        "schema_version": getattr(bundle, "schema_version", "wikicrop-v5.4-graphrag"),
        "embedding_backend": embedding_backend,
        "embedding_model": embedding_model,
        "embedding_dim": int(actual_dim),
        "counts": {
            "pages": len(bundle.pages),
            "text_units": len(unit_rows),
            "entities": len(entity_rows),
            "facts": len(fact_rows),
            "relationships": len(domain_rels),
            "communities": len(comm_rows),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def _normalize_matrix(mat: np.ndarray) -> np.ndarray:
    if mat.ndim != 2 or mat.size == 0 or mat.shape[0] == 0 or mat.shape[1] == 0:
        return mat
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return mat / norms


_HIGH_PRIORITY_REL_TYPES = frozenset({
    "CO_XUAT_XU_TU",
    "THICH_NGHI_TAI",
    "PHAT_SINH_TAI",
    "KE_NHIEM",
    "CHUA_HOAT_CHAT",
    "BI_HAI_BOI",
    "DUNG_DE",
    "KHANG",
    "NHIEM",
    "CHONG_CHIU",
    "THICH_HOP_VOI",
    "CHIU_DUOC",
    "NHAY_CAM_VOI",
    "CO_NGUON_GOC_TU",
    "DUOC_CHON_TAO_BOI",
    "CO_TAI_NGUYEN_GEN",
    "LAM_GOC_GHEP_CHO",
    "TRUYEN_BOI",
    "CO_KY_CHU_PHU",
    "CO_TRIEU_CHUNG",
})
_SEMANTIC_REL_TYPES = _HIGH_PRIORITY_REL_TYPES | frozenset({
    "BAO_GOM",
    "HO_TRO_CHAN_GIO",
    "XEN_CANH_VOI",
    "CUNG_CAP_DUONG_CHAT",
    "LUAN_CANH_VOI",
})


_VI_COMPOUND_MASK_RE = _compile_lexicon_alternation(_VI_LEX_IDX.get("compound_homonym_patterns") or [])

GENERIC_SINGLE_WORD_ALIAS_NOISE = frozenset(
    str(x) for x in (_VI_LEX_IDX.get("generic_single_word_alias_noise") or ())
)


def mask_vi_compound_homonyms(text_norm: str) -> str:
    """Che các từ ghép tiếng Việt dễ gây nhiễu từ đơn đồng âm với tên cây trồng (nạp từ `vi_normalization_lexicon.json`).

    Bảo toàn tuyệt đối độ dài & tọa độ ký tự `(start, end)` so với `text_norm` gốc để mọi thuật toán
    non-overlapping span decoding (`find_query_entities`, `_resolve_query_focus_entities`) luôn nhất quán.
    """
    return _VI_COMPOUND_MASK_RE.sub(lambda m: " " * len(m.group(0)), text_norm or "")


_PEST_PHRASE_BOUNDARY_RE = re.compile(
    r"(?<!\w)(?:trên|ở|tại|của|cho|với|và|hay|hoặc|là|có|bị|do|từ|khi|nên|cần|dùng|phun|trị|trừ|phòng|giống|cây|nhóm|loài|bằng|theo|như|về|vì)(?!\w)",
    re.IGNORECASE,
)


def is_span_inside_pest_phrase(text_norm: str, start: int, end: int) -> bool:
    """True khi `[start:end]` là bổ ngữ nằm gọn trong cụm tên sâu/bệnh liên tục kiểu 'bệnh <1-5 từ> <span...>'."""
    if not text_norm or start <= 0 or end <= start:
        return False
    prefix = text_norm[:start]
    markers = list(re.finditer(r"(?<!\w)(?:bệnh|sâu)\s+", prefix))
    if not markers:
        return False
    gap = prefix[markers[-1].end() :]
    if not gap or re.search(r"[,.;:!?()\[\]/—–\-]", gap):
        return False
    gap_words = [w for w in gap.split() if w]
    if not (1 <= len(gap_words) <= 5):
        return False
    return not bool(_PEST_PHRASE_BOUNDARY_RE.search(gap))
_CASE_SENSITIVE_ABBREV_RE = re.compile(r"^(?:[A-Z]{1,4}|[A-Z][a-z]|[A-Z][a-z]?[A-Z][a-z]?)$")
_CASE_SENSITIVE_ABBREV_FIND_RE = re.compile(r"\b(?:[A-Z]{1,4}|[A-Z][a-z]|[A-Z][a-z]?[A-Z][a-z]?)\b")
_GENERIC_1WORD_LABELS = frozenset({"DieuKienMoiTruong", "BoPhanCay", "GiaiDoanSinhTruong", "CongDungSanPham"})
_PHASE_KEYWORDS: dict[str, set[str]] = {
    str(k): {str(w) for w in (v or [])}
    for k, v in (_AG_CONCEPTS_IDX.get("cultivation_phase_keywords") or {}).items()
}
_PHASE_TRIGGERS_CFG: dict[str, tuple[str, ...]] = {
    str(k): tuple(str(w) for w in (v or []))
    for k, v in (_AG_CONCEPTS_IDX.get("cultivation_phase_triggers") or {}).items()
}
_PHASE_PROTOS_CFG: dict[str, tuple[str, ...]] = {
    str(k): tuple(str(w) for w in (v or []))
    for k, v in (_AG_CONCEPTS_IDX.get("cultivation_phase_prototypes") or {}).items()
}


def _detect_phase_intents(query: str) -> set[str]:
    """Nhận diện giai đoạn canh tác từ `agronomic_concepts.json` (trigger chính xác + fallback E5+R2)."""
    q_norm = norm_vi_key(query or "")
    # Q04 fix: do not lock onto harvest-only phase when "thu hoạch" is just asking growth duration ("mấy ngày thì thu hoạch")
    q_for_triggers = re.sub(
        r"\b(?:mấy|bao\s+nhiêu)\s+ngày\s+(?:thì\s+)?thu\s+hoạch\b",
        " ",
        q_norm,
    )
    matched: set[str] = set()
    for ph, triggers in _PHASE_TRIGGERS_CFG.items():
        if any(re.search(rf"(?<!\w){re.escape(tr)}(?!\w)", q_for_triggers) for tr in triggers):
            matched.add(ph)
    if (
        not matched
        and _PHASE_PROTOS_CFG
        and not (
            re.search(r"\b(?:mấy|bao\s+nhiêu)\s+ngày\s+(?:thì\s+)?thu\s+hoạch\b", q_norm)
            and any(k in q_norm for k in ("năng suất", "sinh trưởng"))
        )
    ):
        scores, used_dense = score_named_prototype_groups(
            q_norm,
            _PHASE_PROTOS_CFG,
            cache_namespace="cult_phases_v75",
            top_k=1,
            use_r2=True,
        )
        thr = 0.25 if used_dense else 0.35
        for ph, sc in scores.items():
            if sc >= thr:
                matched.add(ph)
    return matched


def _norm_surface_compact(text: str) -> str:
    s = norm_vi_key(text or "")
    s = re.sub(r"\s*-\s*", "-", s)
    s = re.sub(r"\s*/\s*", "/", s)
    return re.sub(r"\s+", " ", s).strip()


def fold_code_tokens_d_stroke(text: str) -> str:
    """Fold Vietnamese Đ/đ -> D/d strictly on alphanumeric tokens containing digits (cultivar codes like ĐT2008 <-> DT2008)."""
    if not text or not any(ch.isdigit() for ch in text):
        return text
    return re.sub(
        r"\b[^\W_]*\d[^\W_]*\b",
        lambda m: m.group(0).replace("đ", "d").replace("Đ", "D"),
        text,
        flags=re.UNICODE,
    )


_CULTIVAR_CODE_EXTRACT_RE = re.compile(
    r"(?<![\w.])([A-Za-z\u0110\u0111]{1,8})(?:-\s*|\s+-\s*|\s+)?(\d{1,5}[A-Za-z0-9]*)(?![\w.])"
)
_CULTIVAR_EXCL_PREFIXES = frozenset({
    "npk", "ph", "ec", "qcvn", "tcvn", "iso", "wp", "wg", "sc", "sl",
    "kg", "mg", "ml", "cm", "mm", "ha", "ppm",
})
_CULTIVAR_CHEMICAL_ELEMENTS = frozenset({
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Mo", "Ag", "Cd", "Sn", "I", "Ba", "Hg", "Pb",
})
_CULTIVAR_IUPAC_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_CULTIVAR_SIMPLE_IUPAC = frozenset({
    "CO2", "SO2", "SO3", "NO2", "NO3", "SO4", "PO4", "NH3", "NH4", "CH4", "H2O", "HNO3",
})


def _is_iupac_chemical_code(token: str) -> bool:
    """Return True for chemical/IUPAC formulas (e.g. CuSO4, KH2PO4, K2O, CO2) while preserving cultivar codes like VN20."""
    raw = str(token or "").strip()
    if len(raw) < 2 or not any(ch.isdigit() for ch in raw):
        return False
    if raw in _CULTIVAR_SIMPLE_IUPAC:
        return True
    pos = 0
    matched_elems = 0
    has_two_letter_elem = False
    has_internal_digit = False
    while pos < len(raw):
        m = _CULTIVAR_IUPAC_TOKEN_RE.match(raw, pos)
        if not m or not m.group(1):
            return False
        sym, num = m.group(1), m.group(2)
        if sym not in _CULTIVAR_CHEMICAL_ELEMENTS:
            return False
        if len(sym) == 2:
            has_two_letter_elem = True
        matched_elems += 1
        pos = m.end()
        if num and pos < len(raw):
            has_internal_digit = True
    return matched_elems >= 2 and (has_two_letter_elem or has_internal_digit)


def _plain_vi_tokens(text: str) -> set[str]:
    """Chuẩn hóa tiếng Việt không dấu (đ->d) để so khớp ý định/heading phase ổn định."""
    raw = (text or "").replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", raw)
    unaccented = "".join(ch for ch in nfd if not unicodedata.combining(ch)).lower()
    return set(re.findall(r"[a-z0-9]+", unaccented))


def _distinct_matched_crop_subjects(query: str, top_entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Xác định các thực thể cây/giống thực sự khớp độc lập trong câu hỏi (loại trừ tiền tố bị bao hàm)."""
    q_norm = norm_vi_key(query)
    candidates: list[dict[str, Any]] = []
    for ent in top_entities:
        labels = ent.get("nhan") or ([ent.get("label")] if ent.get("label") else [])
        if not any(lbl in {"CayTrong", "GiongCay"} for lbl in labels):
            continue
        matched = (
            bool(ent.get("exact_match"))
            or float(ent.get("match_score", 0.0) or 0.0) >= 0.75
        )
        if matched:
            candidates.append(ent)
    if len(candidates) < 2:
        return candidates

    # Sắp xếp bề mặt khớp dài nhất trước (gồm cả tên chính và alias); nếu bề mặt ngắn nằm trong bề mặt dài thì không tính tách biệt
    def _ent_surfaces(e: dict[str, Any]) -> list[str]:
        raw = [
            str(e.get("ten") or e.get("ten_chinh") or ""),
            str(e.get("ten_chinh") or ""),
            *(str(a) for a in (e.get("cach_goi") or [])),
        ]
        out_s: list[str] = []
        seen_s: set[str] = set()
        for r in raw:
            rn = norm_vi_key(r)
            if len(rn) >= 2 and rn not in seen_s:
                seen_s.add(rn)
                out_s.append(rn)
        out_s.sort(key=lambda s: (-len(s), s))
        return out_s

    def _best_surface_in_q(e: dict[str, Any], text: str) -> str:
        for s in _ent_surfaces(e):
            if re.search(rf"(?<!\w){re.escape(s)}(?!\w)", text):
                return s
        return ""

    ordered = sorted(
        candidates,
        key=lambda e: (-len(_best_surface_in_q(e, q_norm)), str(e.get("entity_key") or "")),
    )
    residual_q = q_norm
    kept: list[dict[str, Any]] = []
    for ent in ordered:
        surf = _best_surface_in_q(ent, residual_q)
        if not surf:
            continue
        kept.append(ent)
        residual_q = re.sub(rf"(?<!\w){re.escape(surf)}(?!\w)", " ", residual_q)
    return kept


_SUPERCLASS_LABELS = frozenset({"ThucTheCayTrong", "KhaiNiemMien"})


def _concrete_entity_label(e: dict[str, Any]) -> str:
    """Return the most specific non-superclass Neo4j/index label for an entity dict."""
    sub = str(e.get("sub_label") or "").strip()
    if sub and sub not in _SUPERCLASS_LABELS:
        return sub
    lbl = str(e.get("label") or "").strip()
    if lbl and lbl not in _SUPERCLASS_LABELS:
        return lbl
    for cand in (e.get("nhan") or e.get("labels") or ()):
        cs = str(cand or "").strip()
        if cs and cs not in _SUPERCLASS_LABELS:
            return cs
    return lbl or sub or str((e.get("nhan") or e.get("labels") or [""])[0] or "")


def score_and_filter_facts(
    query: str,
    facts: list[dict[str, Any]],
    top_entities: list[dict[str, Any]],
    top_units: list[dict[str, Any]],
    *,
    top_k_facts: int = 20,
    focus_subj_keys: set[str] | None = None,
    scope_to_focus: bool = False,
) -> list[dict[str, Any]]:
    """Lọc ocr_temp_suspect/generic_untargeted, áp điều kiện số học, chấm điểm & cân bằng slot so sánh."""
    safe_facts = [
        f for f in facts
        if is_safe_fact(f)
        and not f.get("ocr_temp_suspect")
        and not (f.get("fact_type") == "HuongDanDacTri" and f.get("generic_untargeted"))
    ]
    if not safe_facts:
        return []

    constraints = parse_numeric_constraints(query)
    if constraints:
        filtered: list[dict[str, Any]] = []
        constraint_status: dict[str, str] = {}
        for f in safe_facts:
            fid = str(f.get("fact_id") or "")
            st = _evaluate_fact_constraints(f, constraints)
            if st == "mismatch":
                continue
            constraint_status[fid] = st
            filtered.append(f)
        safe_facts = filtered
        if not safe_facts:
            return []
    else:
        constraint_status = {}

    q_tok_set = set(_content_tokens(query))
    wanted_phases = _detect_phase_intents(query)
    focus_keys = set(focus_subj_keys or set())
    if scope_to_focus and focus_keys:
        # V7 fail-closed: TUYỆT ĐỐI không fallback sang facts ngoại lai khi focused entity có 0 facts;
        # giữ các bộ phận cây (BoPhanCay, vd "Quả bưởi") gắn với đúng cây đích.
        focused_surfs = {
            norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or ""))
            for e in top_entities
            if str(e.get("entity_key") or "") in focus_keys and str(e.get("ten") or e.get("ten_chinh") or "").strip()
        }
        focused_facts = [
            f for f in safe_facts
            if str(f.get("subject_key") or "") in focus_keys
            or (
                str(f.get("subject_key") or "").startswith("bophancay:")
                and any(
                    re.search(rf"(?<!\w){re.escape(fs)}(?!\w)", norm_vi_key(str(f.get("subject_name") or "")))
                    for fs in focused_surfs
                    if len(fs) >= 2
                )
            )
        ]
        if not focused_facts:
            return []
        for f in focused_facts:
            sk_bp = str(f.get("subject_key") or "")
            if sk_bp.startswith("bophancay:"):
                focus_keys.add(sk_bp)
        safe_facts = focused_facts

    has_plant_subj_ent = any(
        _concrete_entity_label(e) in {"CayTrong", "GiongCay", "PhanNhomGiong"}
        and e.get("exact_match")
        for e in top_entities
    )
    allowed_exact_subj_labels = (
        {"CayTrong", "GiongCay", "PhanNhomGiong"}
        if has_plant_subj_ent
        else {"CayTrong", "GiongCay", "PhanNhomGiong", "BoPhanCay"}
    )
    exact_subj_keys = {
        str(e.get("entity_key") or "")
        for e in top_entities
        if e.get("exact_match")
        and _concrete_entity_label(e) in allowed_exact_subj_labels
        and e.get("entity_key")
    }
    has_exact_variety = any(k.startswith(("variety:", "giongcay:")) for k in exact_subj_keys)
    exact_crop_slugs = {
        k.split(":", 2)[1]
        for k in exact_subj_keys
        if k.startswith(("crop:", "caytrong:")) and len(k.split(":", 2)) >= 2
    }
    entity_score_by_key = {
        str(e.get("entity_key") or ""): float(e.get("match_score", 0.0) or 0.0)
        for e in top_entities
        if e.get("entity_key")
    }
    entity_score_by_name = {
        norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or "")): float(e.get("match_score", 0.0) or 0.0)
        for e in top_entities
        if e.get("ten") or e.get("ten_chinh")
    }
    unit_score_by_id = {
        str(u.get("unit_id") or u.get("chunk_id") or ""): float(u.get("score", 0.0) or 0.0)
        for u in top_units
        if u.get("unit_id") or u.get("chunk_id")
    }
    _aux_protos = {
        k: tuple(str(p) for p in (v.get("prototypes_vi") or ()) if str(p).strip())
        for k, v in (_AG_CONCEPTS_IDX.get("aux_intent_prototypes") or {}).items()
        if isinstance(v, dict)
    }
    _aux_scores, _aux_dense = score_aux_intents_clause_max(
        query or "",
        _aux_protos,
        cache_namespace="aux_fact_intents_v75",
    )
    _aux_thr = 0.20 if _aux_dense else 0.14
    strong_material_ask = _aux_scores.get("material_usage_ask", 0.0) >= (
        _aux_thr + 0.12 if _aux_dense else _aux_thr + 0.06
    )
    _avoid_toks = frozenset(
        str(x) for x in ((_VI_LEX_IDX.get("subject_scaffold_patterns") or {}).get("avoid_negation_words") or ())
    )
    has_pest_intent = (
        _aux_scores.get("material_usage_ask", 0.0) >= _aux_thr
        or _aux_scores.get("pest_damage_or_control", 0.0) >= _aux_thr
    )
    has_avoid_intent = bool(_avoid_toks & q_tok_set)
    has_cultivation_intent = bool(wanted_phases) or _aux_scores.get("soil_env_trait", 0.0) >= _aux_thr + 0.06
    has_soil_env_intent = _aux_scores.get("soil_env_trait", 0.0) >= _aux_thr
    has_quality_intent = _aux_scores.get("quality_trait", 0.0) >= _aux_thr
    has_yield_intent = _aux_scores.get("yield_trait", 0.0) >= _aux_thr

    def _score_fact(fact: dict[str, Any]) -> tuple[float, str]:
        hay_parts = [
            str(fact.get("subject_name") or ""),
            str(fact.get("trait_name") or ""),
            str(fact.get("summary") or ""),
            str(fact.get("dosage_text") or ""),
            str(fact.get("timing_text") or ""),
            " ".join(fact.get("target_pests") or []),
            " ".join(fact.get("materials") or []),
            " ".join(fact.get("avoid_materials") or []),
            " ".join(fact.get("stage_names") or []),
            " ".join(fact.get("condition_names") or []),
            " ".join(fact.get("location_names") or []),
            " ".join(str(ev.get("quote") or "") for ev in (fact.get("evidence") or []) if isinstance(ev, dict)),
        ]
        f_toks = set(_content_tokens(" ".join(hay_parts)))
        overlap = len(q_tok_set & f_toks) / max(1, len(q_tok_set)) if q_tok_set else 0.0
        subj_key = str(fact.get("subject_key") or "")
        subj_name_norm = norm_vi_key(str(fact.get("subject_name") or ""))
        subj_sc = entity_score_by_key.get(subj_key, entity_score_by_name.get(subj_name_norm, 0.0)) * 0.25
        ev_uids_f = [str(ev.get("unit_id") or "") for ev in (fact.get("evidence") or []) if isinstance(ev, dict) and ev.get("unit_id")]
        top_uid_f = str(fact.get("unit_id") or "")
        if top_uid_f:
            ev_uids_f.append(top_uid_f)
        best_u = max(
            (unit_score_by_id.get(uid_f, 0.0) for uid_f in ev_uids_f),
            default=0.0,
        ) * 0.3
        type_boost = 0.0
        ftype = fact.get("fact_type")
        if ftype == "HuongDanDacTri":
            subj_toks = set(_content_tokens(str(fact.get("subject_name") or "")))
            generic_pest_words = {"bệnh", "sâu", "hại", "trên", "cây", "rầy", "nấm", "bọ", "nhện"}
            pest_toks = (
                set(_content_tokens(" ".join(fact.get("target_pests") or [])))
                - subj_toks
                - generic_pest_words
            )
            mat_list = [str(m) for m in (fact.get("materials") or []) if m]
            mat_toks = set(_content_tokens(" ".join(mat_list)))
            has_named_formulation = bool(fact.get("product_keys")) or any(
                any(ch.isdigit() for ch in m) for m in mat_list
            )
            if q_tok_set & pest_toks:
                type_boost += 1.4
            if q_tok_set & mat_toks:
                type_boost += 1.2
            if has_pest_intent:
                type_boost += 1.85 if strong_material_ask else 0.95
                if has_named_formulation:
                    type_boost += 0.45
            elif not (q_tok_set & pest_toks) and not (q_tok_set & mat_toks):
                type_boost -= 1.8
        elif ftype == "QuanSatTinhTrang":
            trait_str = str(fact.get("trait_name") or "")
            trait_toks = set(_content_tokens(trait_str))
            subj_toks = set(_content_tokens(str(fact.get("subject_name") or "")))
            trait_ov = len(q_tok_set & trait_toks)
            if trait_ov:
                type_boost += 1.2 * (trait_ov / max(1, len(trait_toks))) + (0.6 if trait_toks <= q_tok_set else 0.0)
            if q_tok_set & subj_toks:
                type_boost += 0.45
            tf_str = _resolve_fact_trait_family(fact)
            trait_norm = norm_vi_key(trait_str)
            if has_quality_intent and tf_str == "pham_chat_cam_quan":
                if any(w in trait_norm for w in ("cứng cây", "cứng thân", "chống đổ")):
                    type_boost += 0.4
                else:
                    type_boost += 1.6
            if has_yield_intent and tf_str == "nang_suat":
                type_boost += 1.6
            if has_soil_env_intent or has_cultivation_intent:
                if tf_str in {"dat_ph_do_man", "nhiet_do", "do_am_luong_mua", "mat_do_khoang_cach", "phan_bo_thich_nghi"}:
                    type_boost += 1.3
                elif not trait_ov and tf_str in {"hinh_dang_cau_truc", "mau_sac", "kich_thuoc_hinh_thai"}:
                    type_boost -= 0.6
            elif (has_quality_intent or has_yield_intent) and not trait_ov and tf_str in {"hinh_dang_cau_truc", "mau_sac", "kich_thuoc_hinh_thai"}:
                type_boost -= 0.6
        elif ftype == "BuocCanhTac":
            avoid_list = fact.get("avoid_materials") or []
            avoid_toks = set(_content_tokens(" ".join(avoid_list)))
            if q_tok_set & avoid_toks:
                type_boost += 0.9
            if has_avoid_intent and avoid_list:
                type_boost += 2.2
            if has_cultivation_intent:
                type_boost += 1.1
            phase = str(fact.get("phase") or "").strip().lower()
            if phase and _phases_compatible(phase, wanted_phases):
                type_boost += 2.4 if phase in wanted_phases else 1.8
            elif wanted_phases:
                summ_plain = _plain_vi_tokens(str(fact.get("summary") or ""))
                matched_wp = any(len(summ_plain & _PHASE_KEYWORDS.get(wp, set())) >= 1 for wp in wanted_phases)
                if matched_wp:
                    type_boost += 1.4
                elif phase and not _phases_compatible(phase, wanted_phases) and not has_pest_intent and not has_yield_intent and not has_quality_intent:
                    # Chỉ phạt pha lệch khi câu hỏi tập trung thuần vào pha canh tác
                    type_boost -= 1.4

        if exact_subj_keys:
            if subj_key in exact_subj_keys:
                type_boost += 1.8 if has_exact_variety else 1.2
            elif subj_key in focus_keys:
                type_boost += 1.0 if not has_exact_variety else 0.75
            elif subj_key.startswith(("variety:", "giongcay:")) and any(
                subj_key.startswith((f"variety:{sl}:", f"giongcay:{sl}_"))
                for sl in exact_crop_slugs
            ):
                type_boost += 0.8 if not has_exact_variety else -1.5
            elif has_exact_variety and subj_key:
                _is_parent_bct_aspect = (
                    ftype == "BuocCanhTac"
                    and subj_key.startswith(("crop:", "caytrong:"))
                    and (
                        has_cultivation_intent
                        or bool(wanted_phases)
                        or bool(q_tok_set & {"xen", "luân", "ghép", "chắn"})
                    )
                    and (
                        bool(wanted_phases and _phases_compatible(str(fact.get("phase") or "").strip().lower(), wanted_phases))
                        or bool(q_tok_set & set(_content_tokens(str(fact.get("summary") or ""))) - {"cây", "giống", "trồng"})
                    )
                )
                if _is_parent_bct_aspect:
                    type_boost += 0.6
                else:
                    type_boost -= 1.8
        elif focus_keys:
            if subj_key in focus_keys:
                type_boost += 2.4
            elif scope_to_focus:
                type_boost -= 2.5

        fid = str(fact.get("fact_id") or "")
        c_status = constraint_status.get(fid, "")
        if c_status == "match":
            type_boost += 2.5
        elif c_status == "other_dim":
            type_boost -= 0.3
        return (round(overlap * 3.0 + subj_sc + best_u + type_boost, 4), fid)

    scored_safe = [(_score_fact(f), f) for f in safe_facts]
    scored_safe.sort(key=lambda item: (-item[0][0], item[0][1]))

    # Giảm nhẹ lặp cùng (subject_key, fact_type, trait_name) từ mục thứ 3 để đa tính trạng cùng lên top
    sig_seen: dict[tuple[str, str, str], int] = {}
    diversified: list[tuple[float, str, dict[str, Any]]] = []
    for (sc, fid), f in scored_safe:
        ftype_str = str(f.get("fact_type") or "")
        tname = norm_vi_key(str(f.get("trait_name") or "")) if ftype_str == "QuanSatTinhTrang" else ""
        dsig = (str(f.get("subject_key") or ""), ftype_str, tname)
        occ = sig_seen.get(dsig, 0)
        sig_seen[dsig] = occ + 1
        adj_sc = sc - (0.8 * (occ - 1) if (ftype_str == "QuanSatTinhTrang" and occ >= 2) else 0.0)
        diversified.append((round(adj_sc, 4), fid, f))
    diversified.sort(key=lambda item: (-item[0], item[1]))
    ranked_facts = [item[2] for item in diversified]

    def _ensure_pest_slots(selected: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not has_pest_intent or top_k_facts < 2:
            return selected[:top_k_facts]
        out = list(selected[:top_k_facts])
        present_fids = {str(f.get("fact_id") or "") for f in out if f.get("fact_id")}
        existing_pest = sum(1 for f in out if f.get("fact_type") == "HuongDanDacTri")
        need = max(0, 2 - existing_pest)
        if need <= 0:
            return out
        allowed_subjs = (exact_subj_keys | focus_keys) if (exact_subj_keys or focus_keys) else set()
        pest_cands: list[tuple[int, float, str, dict[str, Any]]] = []
        for (sc_val, fid_val), f_obj in scored_safe:
            if f_obj.get("fact_type") != "HuongDanDacTri" or fid_val in present_fids:
                continue
            sk_obj = str(f_obj.get("subject_key") or "")
            if allowed_subjs and sk_obj not in allowed_subjs:
                continue
            mats_obj = [str(m) for m in (f_obj.get("materials") or []) if m]
            has_num_mat = 1 if (f_obj.get("product_keys") or any(any(ch.isdigit() for ch in m) for m in mats_obj)) else 0
            pest_cands.append((has_num_mat, sc_val, fid_val, f_obj))
        if not pest_cands:
            return out
        pest_cands.sort(key=lambda item: (-item[0], -item[1], item[2]))
        picks = [item[3] for item in pest_cands[:need]]
        # Prefer replacing lowest-ranked non-HuongDanDacTri tail slots so pest guidance is retained
        for p_obj in picks:
            if len(out) < top_k_facts:
                out.append(p_obj)
                continue
            replace_idx: int | None = None
            seen_tail_counts: dict[tuple[str, str], int] = {}
            for i_out, cur in enumerate(out):
                sig_o = (str(cur.get("subject_key") or ""), str(cur.get("fact_type") or ""))
                seen_tail_counts[sig_o] = seen_tail_counts.get(sig_o, 0) + 1
            for i_out in range(len(out) - 1, -1, -1):
                cur = out[i_out]
                if cur.get("fact_type") == "HuongDanDacTri":
                    continue
                sig_o = (str(cur.get("subject_key") or ""), str(cur.get("fact_type") or ""))
                if seen_tail_counts.get(sig_o, 0) >= 2:
                    replace_idx = i_out
                    break
            if replace_idx is None:
                for i_out in range(len(out) - 1, -1, -1):
                    if out[i_out].get("fact_type") != "HuongDanDacTri":
                        replace_idx = i_out
                        break
            if replace_idx is not None:
                out[replace_idx] = p_obj
        return out[:top_k_facts]

    # Cân bằng slot khi câu hỏi so sánh >= 2 thực thể cây/giống hoặc câu hỏi họ/nhiều cây focus
    distinct_subjects = _distinct_matched_crop_subjects(query, top_entities)
    if (len(distinct_subjects) >= 2 or (focus_keys and scope_to_focus)) and len(ranked_facts) > 1:
        ds_keys = {str(e.get("entity_key") or "") for e in distinct_subjects if e.get("entity_key")} | (
            focus_keys if scope_to_focus else set()
        )
        buckets: dict[str, list[dict[str, Any]]] = {}
        bucket_order: list[str] = []
        for f in ranked_facts:
            bkey = str(f.get("subject_key") or norm_vi_key(str(f.get("subject_name") or "")) or f.get("fact_id") or "")
            if bkey not in buckets:
                buckets[bkey] = []
                bucket_order.append(bkey)
            buckets[bkey].append(f)
        if ds_keys:
            bucket_order.sort(key=lambda bk: (0 if bk in ds_keys else 1))
        if len(bucket_order) >= 2:
            balanced: list[dict[str, Any]] = []
            idx_pos = 0
            while len(balanced) < top_k_facts:
                added_any = False
                for bkey in bucket_order:
                    b_items = buckets[bkey]
                    if idx_pos < len(b_items):
                        balanced.append(b_items[idx_pos])
                        added_any = True
                        if len(balanced) >= top_k_facts:
                            break
                if not added_any:
                    break
                idx_pos += 1
            return _ensure_pest_slots(balanced)

    return _ensure_pest_slots(ranked_facts)


def score_and_sort_relationships(
    query: str,
    rels: list[dict[str, Any]],
    top_entities: list[dict[str, Any]],
    *,
    top_k_rels: int | None = None,
    parent_crops_by_variety: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    """Chấm điểm, ưu tiên cạnh cầu nối 2-anchor, đa dạng hóa nhóm cây và xếp hạng quan hệ nhị phân."""
    q_norm = norm_vi_key(query)
    q_tok_set = set(_content_tokens(query))
    has_origin_intent = any(k in q_norm for k in ("xuất xứ", "nguồn gốc", "từ đâu", "ở đâu"))
    has_same_origin_intent = ("cùng xuất xứ" in q_norm or "cùng nguồn gốc" in q_norm)

    generic_labels = {"TinhTrang", "CongDungSanPham", "BoPhanCay", "GiaiDoanSinhTruong", "DieuKienMoiTruong"}
    generic_pest_names = {"sâu bệnh", "sâu", "bệnh"}
    parent_map = parent_crops_by_variety or {}

    has_plant_subj_ent = any(
        _concrete_entity_label(e) in {"CayTrong", "GiongCay", "PhanNhomGiong"}
        and e.get("exact_match")
        for e in top_entities
    )
    allowed_exact_subj_labels = (
        {"CayTrong", "GiongCay", "PhanNhomGiong"}
        if has_plant_subj_ent
        else {"CayTrong", "GiongCay", "PhanNhomGiong", "BoPhanCay"}
    )
    exact_subj_keys = {
        str(e.get("entity_key") or "")
        for e in top_entities
        if e.get("exact_match")
        and _concrete_entity_label(e) in allowed_exact_subj_labels
        and e.get("entity_key")
    }
    anchor_all_keys: set[str] = set()
    specific_concept_keys: set[str] = set()
    for e in top_entities:
        ek = str(e.get("entity_key") or "")
        if not ek or ek in _MEGA_PLANTAE_KEYS:
            continue
        elabel = _concrete_entity_label(e)
        if elabel in generic_labels:
            continue
        if bool(e.get("exact_match")) or float(e.get("match_score", 0.0) or 0.0) >= 0.75:
            anchor_all_keys.add(ek)
            if elabel in {"DiaDanh", "SauBenh", "TacGiaDonVi", "PhanLoaiSinhHoc"} and norm_vi_key(str(e.get("ten") or "")) not in generic_pest_names:
                specific_concept_keys.add(ek)

    anchor_crop_children: set[str] = set()
    for r in rels:
        if r.get("rel_type") == "BAO_GOM" and str(r.get("src_key") or "") in anchor_all_keys:
            dk_c = str(r.get("dst_key") or "")
            if dk_c.startswith(("variety:", "giongcay:")):
                anchor_crop_children.add(dk_c)
    for vk, pcks in parent_map.items():
        if any(p in anchor_all_keys for p in pcks):
            anchor_crop_children.add(vk)
    bridge_nodes = anchor_all_keys | anchor_crop_children

    entity_score_by_key = {
        str(e.get("entity_key") or ""): float(e.get("match_score", 0.0) or 0.0)
        for e in top_entities
        if e.get("entity_key")
    }
    entity_score_by_name = {
        norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or "")): float(e.get("match_score", 0.0) or 0.0)
        for e in top_entities
        if e.get("ten") or e.get("ten_chinh")
    }

    non_self_rels = [
        r for r in rels
        if is_safe_rel(r) and str(r.get("src_key") or "") != str(r.get("dst_key") or "")
    ]

    def _score_rel(rel: dict[str, Any]) -> tuple[float, int, str, str]:
        r_toks = set(_content_tokens(f"{rel.get('src_name', '')} {rel.get('dst_name', '')} {rel.get('rel_type', '').replace('_', ' ')}"))
        ov = len(q_tok_set & r_toks) / max(1, len(q_tok_set)) if q_tok_set else 0.0
        sk = str(rel.get("src_key") or "")
        dk = str(rel.get("dst_key") or "")
        anc = max(
            entity_score_by_key.get(sk, entity_score_by_name.get(norm_vi_key(str(rel.get("src_name") or "")), 0.0)),
            entity_score_by_key.get(dk, entity_score_by_name.get(norm_vi_key(str(rel.get("dst_name") or "")), 0.0)),
        )
        rtype = str(rel.get("rel_type") or "")
        intent_boost = float(rel.get("_hop_boost", 0.0) or 0.0)
        if sk in bridge_nodes and dk in bridge_nodes and sk != dk and rtype in _HIGH_PRIORITY_REL_TYPES:
            intent_boost += 3.6
        elif specific_concept_keys and (sk in specific_concept_keys or dk in specific_concept_keys) and rtype in (_HIGH_PRIORITY_REL_TYPES | {"THUOC_PHAN_LOAI"}):
            intent_boost += 1.6
        if has_origin_intent and rtype in {"CO_XUAT_XU_TU", "CO_NGUON_GOC_TU", "THICH_NGHI_TAI"}:
            intent_boost += 3.2 if sk in exact_subj_keys else (1.5 if not has_same_origin_intent else 1.2)
            if rtype == "CO_XUAT_XU_TU":
                intent_boost += 0.8
        if has_same_origin_intent and rtype == "BI_HAI_BOI" and float(rel.get("_hop_boost", 0.0) or 0.0) <= 0:
            intent_boost -= 1.2
        if sk in exact_subj_keys or dk in exact_subj_keys:
            intent_boost += 1.2
        prio = 2 if rtype in _HIGH_PRIORITY_REL_TYPES else (1 if rtype in _SEMANTIC_REL_TYPES else 0)
        return (-round(ov * 4.0 + 0.1 * anc + 0.5 * prio + intent_boost, 4), -prio, rtype, dk)

    ordered = sorted(non_self_rels, key=_score_rel)
    if top_k_rels is None or top_k_rels <= 0 or len(ordered) <= top_k_rels:
        return [{k: v for k, v in r.items() if k != "_hop_boost"} for r in ordered]

    # Đa dạng hóa nhẹ khi có nhiều cạnh cùng loại/cùng nhóm cây cha so với top_k_rels
    def _div_bucket(rel: dict[str, Any]) -> tuple[str, str]:
        sk = str(rel.get("src_key") or "")
        rt = str(rel.get("rel_type") or "")
        if rt == "BAO_GOM" and sk.startswith(_TAXON_KEY_PREFIXES):
            return ("TAX_BAO_GOM", sk)
        if rt in {"BI_HAI_BOI", "KHANG", "CHONG_CHIU", "NHIEM", "THICH_NGHI_TAI", "PHAT_SINH_TAI", "DUOC_CHON_TAO_BOI", "THUOC_PHAN_LOAI"} and sk.startswith(("crop:", "variety:", "caytrong:", "giongcay:")):
            pck = parent_map[sk][0] if (sk.startswith(("variety:", "giongcay:")) and parent_map.get(sk)) else sk
            return (rt, pck)
        return (rt, sk)

    distinct_buckets = {_div_bucket(r) for r in ordered}
    if len(distinct_buckets) >= 4:
        selected_idxs: list[int] = []
        used_idxs: set[int] = set()
        bucket_counts: dict[tuple[str, str], int] = {}
        tax_bao_gom_count = 0
        max_tax_bao_gom = max(8, top_k_rels // 2)
        for idx_r, r in enumerate(ordered):
            sk_r = str(r.get("src_key") or "")
            dk_r = str(r.get("dst_key") or "")
            rt_r = str(r.get("rel_type") or "")
            is_query_bridge = (
                (sk_r in bridge_nodes and dk_r in bridge_nodes and sk_r != dk_r and rt_r in _HIGH_PRIORITY_REL_TYPES)
                or (
                    specific_concept_keys
                    and (sk_r in specific_concept_keys or dk_r in specific_concept_keys)
                    and rt_r in (_HIGH_PRIORITY_REL_TYPES | {"THUOC_PHAN_LOAI"})
                )
            )
            b = _div_bucket(r)
            if b[0] == "TAX_BAO_GOM":
                if tax_bao_gom_count >= max_tax_bao_gom:
                    continue
                tax_bao_gom_count += 1
            elif not is_query_bridge and bucket_counts.get(b, 0) >= 2:
                continue
            bucket_counts[b] = bucket_counts.get(b, 0) + 1
            selected_idxs.append(idx_r)
            used_idxs.add(idx_r)
            if len(selected_idxs) >= top_k_rels:
                break
        if len(selected_idxs) < top_k_rels:
            for idx_r in range(len(ordered)):
                if idx_r not in used_idxs:
                    selected_idxs.append(idx_r)
                    if len(selected_idxs) >= top_k_rels:
                        break
        ordered = [ordered[i] for i in selected_idxs]

    return [{k: v for k, v in r.items() if k != "_hop_boost"} for r in ordered[:top_k_rels]]


class LocalGraphRAGIndex:
    """Bộ đọc & truy xuất GraphRAG cục bộ (Local Vector + Graph Expansion + Global Communities)."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        manifest_path = index_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Chưa có GraphRAG Index tại {index_dir}. Hãy chạy `wikicrop-kg index` trước.")
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw_text_units = _read_jsonl(index_dir / "text_units.jsonl")
        self.entities = _read_jsonl(index_dir / "entities.jsonl")
        self.facts = _read_jsonl(index_dir / "facts.jsonl")
        for fact in self.facts:
            fact["unit_anomaly"] = bool(fact.get("unit_anomaly", False))
        self.relationships = _read_jsonl(index_dir / "relationships.jsonl")
        self.communities = _read_jsonl(index_dir / "communities.jsonl")

        npz = np.load(index_dir / "embeddings.npz", allow_pickle=False)
        raw_unit_embs = _normalize_matrix(npz["unit_embeddings"].astype(np.float32))
        raw_comm_embs = _normalize_matrix(npz["community_embeddings"].astype(np.float32))
        comm_dim = raw_comm_embs.shape[1] if raw_comm_embs.ndim == 2 else 0
        self.community_embeddings = (
            raw_comm_embs
            if (raw_comm_embs.ndim == 2 and raw_comm_embs.size > 0 and raw_comm_embs.shape[0] > 0)
            else np.zeros((0, comm_dim), dtype=np.float32)
        )

        keep_unit_idxs: list[int] = []
        filtered_units: list[dict[str, Any]] = []
        for idx_u, u in enumerate(raw_text_units):
            if not is_safe_text_unit(u):
                continue
            keep_unit_idxs.append(idx_u)
            filtered_units.append(u)
        self.text_units = filtered_units
        unit_emb_dim = raw_unit_embs.shape[1] if raw_unit_embs.ndim == 2 else 0
        if (
            raw_unit_embs.ndim == 2
            and raw_unit_embs.size > 0
            and len(keep_unit_idxs) == len(raw_text_units)
            and raw_unit_embs.shape[0] == len(raw_text_units)
        ):
            self.unit_embeddings = raw_unit_embs
        elif (
            raw_unit_embs.ndim == 2
            and raw_unit_embs.size > 0
            and raw_unit_embs.shape[0] == len(raw_text_units)
            and keep_unit_idxs
        ):
            self.unit_embeddings = raw_unit_embs[keep_unit_idxs]
        else:
            self.unit_embeddings = np.zeros((0, unit_emb_dim), dtype=np.float32)

        self._entity_by_key: dict[str, dict[str, Any]] = {
            str(e.get("entity_key") or ""): e for e in self.entities if e.get("entity_key")
        }
        self._entity_idx_by_key: dict[str, int] = {
            str(e.get("entity_key") or ""): i for i, e in enumerate(self.entities) if e.get("entity_key")
        }

        # Hydrate page_title cho text_units khi tệp index chưa kèm sẵn (vd graphrag_index_v60)
        page_titles_by_id: dict[int, str] = {}
        stage1_pages_candidates = (
            index_dir.parent / "stage1_v60" / "pages.jsonl",
            index_dir.parent / "stage1" / "pages.jsonl",
        )
        for sp_path in stage1_pages_candidates:
            if sp_path.is_file():
                try:
                    for row in _read_jsonl(sp_path):
                        pid_r = row.get("page_id")
                        ttl_r = str(row.get("title") or "").strip()
                        if pid_r is not None and ttl_r:
                            page_titles_by_id[int(pid_r)] = ttl_r
                except (OSError, ValueError, TypeError):
                    pass
                if page_titles_by_id:
                    break
        if not page_titles_by_id:
            for e in self.entities:
                pid_e = e.get("dedicated_page_id")
                ten_e = str(e.get("ten") or "").strip()
                if pid_e is not None and ten_e:
                    page_titles_by_id.setdefault(int(pid_e), ten_e)
        if page_titles_by_id:
            for u in self.text_units:
                if not str(u.get("page_title") or "").strip() and u.get("page_id") is not None:
                    try:
                        resolved_title = page_titles_by_id.get(int(u["page_id"]), "")
                        if resolved_title:
                            u["page_title"] = resolved_title
                    except (TypeError, ValueError):
                        pass

        # RC-4: Hydrate missing dedicated page_title aliases & slash-spaced codes (BT/GT -> BT GT)
        for e in self.entities:
            existing_aliases = list(e.get("cach_goi") or [])
            seen_al_norms = {norm_vi_key(str(e.get("ten") or ""))} | {norm_vi_key(str(a or "")) for a in existing_aliases}
            to_add: list[str] = []
            pid_e = e.get("dedicated_page_id")
            if pid_e is not None:
                try:
                    pt_e = page_titles_by_id.get(int(pid_e), "").strip()
                except (TypeError, ValueError):
                    pt_e = ""
                if pt_e:
                    to_add.append(pt_e)
                    if " / " in pt_e:
                        to_add.extend(part.strip() for part in pt_e.split(" / ") if len(part.strip()) >= 2)
            for surf_cand in [str(e.get("ten") or ""), *existing_aliases, *to_add]:
                if re.search(r"[A-Za-z0-9]/[A-Za-z0-9]", surf_cand):
                    spaced = re.sub(r"([A-Za-z0-9])/([A-Za-z0-9])", r"\1 \2", surf_cand)
                    if spaced != surf_cand:
                        to_add.append(spaced)
            changed_al = False
            for cand_a in to_add:
                ca = cand_a.strip()
                cn = norm_vi_key(ca)
                if ca and cn and cn not in seen_al_norms:
                    seen_al_norms.add(cn)
                    existing_aliases.append(ca)
                    changed_al = True
            if changed_al:
                e["cach_goi"] = existing_aliases

        # Hydrate unique alphanumeric cultivar codes (compact + letter-digit-spaced) for :GiongCay entities
        _code_to_ekeys: dict[str, set[str]] = {}
        _ent_code_pairs: dict[str, list[tuple[str, str, str]]] = {}
        for e in self.entities:
            if str(e.get("sub_label") or e.get("label") or "") != "GiongCay":
                continue
            ek = str(e.get("entity_key") or "")
            if not ek:
                continue
            for surf_raw in [str(e.get("ten") or ""), *(str(a or "") for a in (e.get("cach_goi") or []))]:
                if not surf_raw:
                    continue
                for m_code in _CULTIVAR_CODE_EXTRACT_RE.finditer(surf_raw):
                    pref, tail = m_code.group(1), m_code.group(2)
                    p_fold = pref.replace("Đ", "D").replace("đ", "d").lower()
                    t_low = tail.lower()
                    if not (len(p_fold) >= 2 or sum(ch.isdigit() for ch in t_low) >= 2):
                        continue
                    if p_fold in _CULTIVAR_EXCL_PREFIXES:
                        continue
                    compact_form = f"{pref}{tail}"
                    if _is_iupac_chemical_code(compact_form):
                        continue
                    norm_code = f"{p_fold}{t_low}"
                    _code_to_ekeys.setdefault(norm_code, set()).add(ek)
                    _ent_code_pairs.setdefault(ek, []).append((norm_code, compact_form, f"{pref} {tail}"))

        _unique_cultivar_codes = {code for code, ekeys in _code_to_ekeys.items() if len(ekeys) == 1}
        for e in self.entities:
            if str(e.get("sub_label") or e.get("label") or "") != "GiongCay":
                continue
            ek = str(e.get("entity_key") or "")
            pairs = _ent_code_pairs.get(ek)
            if not pairs:
                continue
            existing_cg = list(e.get("cach_goi") or [])
            seen_cg = {norm_vi_key(str(e.get("ten") or ""))} | {
                norm_vi_key(str(a or "")) for a in existing_cg
            }
            changed_cg = False
            for norm_code, compact_form, spaced_form in pairs:
                if norm_code not in _unique_cultivar_codes:
                    continue
                for cand_code in (compact_form, spaced_form):
                    cn_code = norm_vi_key(cand_code)
                    if cand_code and cn_code and cn_code not in seen_cg:
                        seen_cg.add(cn_code)
                        existing_cg.append(cand_code)
                        changed_cg = True
            if changed_cg:
                e["cach_goi"] = existing_cg
                if "aliases" in e:
                    existing_al_field = list(e.get("aliases") or [])
                    seen_al_field = {norm_vi_key(str(e.get("ten") or ""))} | {
                        norm_vi_key(str(a or "")) for a in existing_al_field
                    }
                    for cand_cg in existing_cg:
                        cn_cg = norm_vi_key(str(cand_cg or ""))
                        if cand_cg and cn_cg and cn_cg not in seen_al_field:
                            seen_al_field.add(cn_cg)
                            existing_al_field.append(cand_cg)
                    e["aliases"] = existing_al_field

        def _resolve_ent_name(ek: str) -> str:
            ent = self._entity_by_key.get(ek)
            if ent and str(ent.get("ten") or "").strip():
                return str(ent["ten"]).strip()
            slug = ek.split(":", 1)[-1].replace("_", " ").strip()
            return slug

        # RC-1: Hydrate target_pests, stage/condition/location names, concept_keys, top-level unit_id, and v6.0 evidence[]
        unit_title_by_id: dict[str, str] = {
            str(u.get("unit_id") or ""): str(u.get("page_title") or "").strip()
            for u in self.text_units
            if u.get("unit_id")
        }
        self.facts_by_subject: dict[str, list[dict[str, Any]]] = {}
        self.facts_by_concept: dict[str, list[dict[str, Any]]] = {}
        self.facts_by_unit: dict[str, list[dict[str, Any]]] = {}
        _seen_fact_unit_pairs: set[tuple[str, str]] = set()
        for f in self.facts:
            fid_f = str(f.get("fact_id") or "")
            if f.get("subject_key"):
                self.facts_by_subject.setdefault(f["subject_key"], []).append(f)

            if f.get("fact_type") == "HuongDanDacTri" and not (f.get("target_pests") or []):
                tp_keys = [str(k) for k in (f.get("target_pest_keys") or []) if k]
                if tp_keys:
                    f["target_pests"] = list(dict.fromkeys(_resolve_ent_name(k) for k in tp_keys if _resolve_ent_name(k)))

            if not (f.get("stage_names") or []):
                sn = str(f.get("stage_name") or "").strip()
                if not sn and f.get("stage_key"):
                    sn = _resolve_ent_name(str(f["stage_key"]))
                if sn:
                    f["stage_names"] = [sn]
            if not (f.get("condition_names") or []) and (f.get("condition_keys") or []):
                f["condition_names"] = list(dict.fromkeys(_resolve_ent_name(str(k)) for k in f["condition_keys"] if k))
            if not (f.get("location_names") or []) and (f.get("location_keys") or []):
                f["location_names"] = list(dict.fromkeys(_resolve_ent_name(str(k)) for k in f["location_keys"] if k))

            ckeys = [str(k) for k in (f.get("concept_keys") or []) if k]
            if not ckeys:
                synthesized_ckeys: list[str] = []
                for list_field in ("target_pest_keys", "product_keys", "active_ingredient_keys", "avoid_material_keys", "condition_keys", "location_keys"):
                    for k in (f.get(list_field) or []):
                        if k:
                            synthesized_ckeys.append(str(k))
                for single_field in ("stage_key", "trait_key", "part_key", "baseline_subject_key"):
                    val_sf = f.get(single_field)
                    if val_sf:
                        synthesized_ckeys.append(str(val_sf))
                ckeys = list(dict.fromkeys(synthesized_ckeys))
                if ckeys:
                    f["concept_keys"] = ckeys
            for ckey in ckeys:
                if ckey:
                    self.facts_by_concept.setdefault(ckey, []).append(f)

            ev_uids: list[str] = []
            top_uid = str(f.get("unit_id") or "").strip()
            if top_uid:
                ev_uids.append(top_uid)
                if not (f.get("evidence") or []):
                    pid_f = f.get("page_id")
                    pt_f = unit_title_by_id.get(top_uid, "")
                    if not pt_f and pid_f is not None:
                        try:
                            pt_f = page_titles_by_id.get(int(pid_f), "")
                        except (TypeError, ValueError):
                            pt_f = ""
                    if not pt_f:
                        pt_f = str(f.get("subject_name") or "").strip()
                    f["evidence"] = [
                        {
                            "unit_id": top_uid,
                            "page_title": pt_f,
                            "quote": str(f.get("quote") or "").strip(),
                        }
                    ]
            for ev in f.get("evidence") or []:
                if isinstance(ev, dict) and ev.get("unit_id"):
                    ev_uids.append(str(ev["unit_id"]).strip())
            for uid_f in ev_uids:
                pair = (uid_f, fid_f)
                if uid_f and (not fid_f or pair not in _seen_fact_unit_pairs):
                    if fid_f:
                        _seen_fact_unit_pairs.add(pair)
                    self.facts_by_unit.setdefault(uid_f, []).append(f)

        self.rels_by_key: dict[str, list[dict[str, Any]]] = {}
        self._origin_by_subject: dict[str, list[dict[str, Any]]] = {}
        self._origin_links_by_loc: dict[str, list[dict[str, Any]]] = {}
        self._pests_by_subject: dict[str, set[str]] = {}
        self._parent_crops_by_variety: dict[str, list[str]] = {}
        for r in self.relationships:
            sk, dk = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
            src_ent = self._entity_by_key.get(sk)
            dst_ent = self._entity_by_key.get(dk)
            if not str(r.get("src_name") or "").strip():
                r["src_name"] = str((src_ent or {}).get("ten") or sk).strip()
            if not str(r.get("dst_name") or "").strip():
                r["dst_name"] = str((dst_ent or {}).get("ten") or dk).strip()
            if not r.get("src_labels"):
                sl = str(r.get("src_label") or (src_ent or {}).get("sub_label") or (src_ent or {}).get("label") or "").strip()
                r["src_labels"] = [sl] if sl else []
            if not r.get("dst_labels"):
                dl = str(r.get("dst_label") or (dst_ent or {}).get("sub_label") or (dst_ent or {}).get("label") or "").strip()
                r["dst_labels"] = [dl] if dl else []
            self.rels_by_key.setdefault(sk, []).append(r)
            self.rels_by_key.setdefault(dk, []).append(r)
            rt = r.get("rel_type")
            if rt in {"CO_XUAT_XU_TU", "CO_NGUON_GOC_TU", "THICH_NGHI_TAI", "PHAT_SINH_TAI"}:
                self._origin_by_subject.setdefault(sk, []).append(r)
                if rt in {"CO_XUAT_XU_TU", "THICH_NGHI_TAI", "PHAT_SINH_TAI"}:
                    self._origin_links_by_loc.setdefault(dk, []).append(r)
            elif rt == "BI_HAI_BOI" and (r.get("dst_label") == "SauBenh" or dk.startswith("saubenh:")):
                pn = norm_vi_key(str(r.get("dst_name") or ""))
                if pn:
                    self._pests_by_subject.setdefault(sk, set()).add(pn)
                    if pn.startswith("bệnh "):
                        self._pests_by_subject[sk].add(pn[5:])
            elif rt == "BAO_GOM" and sk.startswith(("crop:", "caytrong:")) and dk.startswith(("variety:", "giongcay:")):
                self._parent_crops_by_variety.setdefault(dk, []).append(sk)

        for f in self.facts:
            if f.get("fact_type") == "HuongDanDacTri" and not f.get("generic_untargeted"):
                sk = str(f.get("subject_key") or "")
                if not sk:
                    continue
                for p in f.get("target_pests") or []:
                    pn = norm_vi_key(str(p))
                    if pn:
                        self._pests_by_subject.setdefault(sk, set()).add(pn)
                        if pn.startswith("bệnh "):
                            self._pests_by_subject[sk].add(pn[5:])

        # RC-4: Identify endogenous metadata-only PhanNhomGiong nodes (matching loai_giong, no dedicated page, 0 facts, not naming any CayTrong)
        _loai_giong_norms = {
            norm_vi_key(str(e.get("loai_giong") or ""))
            for e in self.entities
            if str(e.get("loai_giong") or "").strip()
        }
        _crop_names_norm = {
            norm_vi_key(str(e.get("ten") or ""))
            for e in self.entities
            if str(e.get("label") or "") == "CayTrong" and len(norm_vi_key(str(e.get("ten") or ""))) >= 2
        }
        self._generic_metadata_subgroup_keys: set[str] = {
            str(e.get("entity_key") or "")
            for e in self.entities
            if str(e.get("label") or "") == "PhanNhomGiong"
            and not bool(e.get("has_dedicated_page"))
            and int(e.get("fact_count") or 0) == 0
            and norm_vi_key(str(e.get("ten") or "")) in _loai_giong_norms
            and not any(
                re.search(rf"(?<!\w){re.escape(cn)}(?!\w)", norm_vi_key(str(e.get("ten") or "")))
                for cn in _crop_names_norm
            )
        }
        # Endogenous thin/mention-only PhanNhomGiong nodes (0 facts, no dedicated page, <=2 child varieties)
        # must NEVER suppress or demote their parent CayTrong (e.g. "Lúa chịu phèn", "Giống lúa thơm").
        self._thin_subgroup_keys: set[str] = set()
        for e in self.entities:
            if str(e.get("label") or "") != "PhanNhomGiong":
                continue
            ek_sg = str(e.get("entity_key") or "")
            if not ek_sg or bool(e.get("has_dedicated_page")) or int(e.get("fact_count") or 0) > 0:
                continue
            child_var_cnt = sum(
                1
                for r_sg in self.rels_by_key.get(ek_sg, ())
                if r_sg.get("rel_type") == "BAO_GOM"
                and str(r_sg.get("src_key") or "") == ek_sg
                and str(r_sg.get("dst_key") or "").startswith(("variety:", "giongcay:"))
            )
            if child_var_cnt <= 2:
                self._thin_subgroup_keys.add(ek_sg)

        # RC-6a: Enrich v6.0 topology-only communities with target_entities, sau_benh_chinh & grounded agronomic digest
        for c in self.communities:
            mkeys = [str(k) for k in (c.get("member_keys") or []) if k]
            if not mkeys:
                continue
            if not (c.get("target_entities") or []):
                t_ents: list[str] = []
                p_ents: list[str] = []
                seen_te: set[str] = set()
                seen_pe: set[str] = set()
                for mk in mkeys:
                    me = self._entity_by_key.get(mk)
                    if not me:
                        continue
                    ml = str(me.get("sub_label") or me.get("label") or "")
                    mt = str(me.get("ten") or "").strip()
                    if not mt:
                        continue
                    if ml in {"CayTrong", "GiongCay", "PhanNhomGiong"} and mt not in seen_te:
                        seen_te.add(mt)
                        t_ents.append(mt)
                    elif ml == "SauBenh" and mt not in seen_pe:
                        seen_pe.add(mt)
                        p_ents.append(mt)
                c["target_entities"] = t_ents[:30]
                if not (c.get("sau_benh_chinh") or []):
                    c["sau_benh_chinh"] = p_ents[:15]
                if not c.get("member_count"):
                    c["member_count"] = len(mkeys)
                if not c.get("do_quan_trong"):
                    c["do_quan_trong"] = min(10.0, round(len(t_ents) * 0.4 + len(mkeys) * 0.03, 2))
                raw_tt = str(c.get("tom_tat") or "").strip()
                if raw_tt.startswith("Bao gồm ") and "nút liên kết quanh:" in raw_tt:
                    c["_has_v60_topo_header"] = True
                    authors: list[str] = []
                    seen_au: set[str] = set()
                    for mk in mkeys:
                        me = self._entity_by_key.get(mk)
                        if not me:
                            continue
                        ml = str(me.get("sub_label") or me.get("label") or "")
                        if ml == "TacGiaDonVi":
                            mt = str(me.get("ten") or "").strip()
                            if mt and mt not in seen_au:
                                seen_au.add(mt)
                                authors.append(mt)
                        elif ml in {"CayTrong", "GiongCay"}:
                            for r_au in self.rels_by_key.get(mk, []):
                                if r_au.get("rel_type") == "DUOC_CHON_TAO_BOI" and r_au.get("src_key") == mk:
                                    dn = str(r_au.get("dst_name") or "").strip()
                                    if dn and dn not in seen_au:
                                        seen_au.add(dn)
                                        authors.append(dn)
                    plant_mkeys = [
                        mk for mk in mkeys
                        if str((self._entity_by_key.get(mk) or {}).get("sub_label") or (self._entity_by_key.get(mk) or {}).get("label") or "") in {"CayTrong", "GiongCay"}
                    ]
                    pest_recs: list[str] = []
                    quant_recs: list[str] = []
                    seen_dnorm: set[str] = set()
                    for mk in plant_mkeys:
                        for f_m in self.facts_by_subject.get(mk, []):
                            if f_m.get("ocr_temp_suspect") or not is_safe_fact(f_m):
                                continue
                            if f_m.get("fact_type") == "HuongDanDacTri" and not f_m.get("generic_untargeted"):
                                tp_s = ", ".join((f_m.get("target_pests") or [])[:3])
                                mt_list = [str(m) for m in (f_m.get("materials") or []) if m]
                                mt_s = ", ".join(mt_list[:4])
                                has_code = any(any(ch.isdigit() for ch in m) for m in mt_list)
                                if tp_s and mt_s and (has_code or f_m.get("dosage_text")):
                                    rec = f"{f_m.get('subject_name', '')} phòng trừ {tp_s} bằng {mt_s}".strip()
                                    rn = norm_vi_key(rec)
                                    if rn not in seen_dnorm and len(pest_recs) < 5:
                                        seen_dnorm.add(rn)
                                        pest_recs.append(rec)
                    # Quantitative observations prioritized across distinct members (1-2 per plant)
                    quant_cands_by_mk: dict[str, list[tuple[int, str]]] = {}
                    for mk in plant_mkeys:
                        q_list: list[tuple[int, str]] = []
                        for f_m in self.facts_by_subject.get(mk, []):
                            if f_m.get("fact_type") != "QuanSatTinhTrang" or not f_m.get("raw_value"):
                                continue
                            if f_m.get("ocr_temp_suspect") or not is_safe_fact(f_m):
                                continue
                            rv = str(f_m.get("raw_value") or "").strip()
                            if not any(ch.isdigit() for ch in rv):
                                continue
                            tf_m = _resolve_fact_trait_family(f_m)
                            prio = 0 if tf_m in {"nang_suat", "dat_ph_do_man", "nhiet_do", "thoi_gian_sinh_truong"} else 1
                            rec = f"{f_m.get('subject_name', '')} {f_m.get('trait_name', '')}: {rv} {f_m.get('unit_raw', '')}".strip()
                            q_list.append((prio, rec))
                        if q_list:
                            q_list.sort(key=lambda x: x[0])
                            quant_cands_by_mk[mk] = q_list
                    for pass_idx in (0, 1):
                        for mk in plant_mkeys:
                            if len(quant_recs) >= 10:
                                break
                            q_list = quant_cands_by_mk.get(mk) or []
                            if pass_idx < len(q_list):
                                rec = q_list[pass_idx][1]
                                rn = norm_vi_key(rec)
                                if rn not in seen_dnorm:
                                    seen_dnorm.add(rn)
                                    quant_recs.append(rec)
                    digest_parts: list[str] = []
                    extra_clauses: list[str] = []
                    if authors:
                        extra_clauses.append("Đơn vị/tác giả: " + ", ".join(authors[:6]) + ".")
                    if p_ents:
                        extra_clauses.append("Sâu bệnh ghi nhận: " + ", ".join(p_ents[:8]) + ".")
                    if pest_recs:
                        digest_parts.extend(pest_recs)
                    if quant_recs:
                        digest_parts.extend(quant_recs)
                    if digest_parts or extra_clauses:
                        c["diem_noi_bat"] = digest_parts
                        suffix = " ".join([*extra_clauses, ("; ".join(digest_parts) + ".") if digest_parts else ""]).strip()
                        c["tom_tat"] = f"{raw_tt} {suffix}".strip()

        # Tiền xử lý chỉ mục từ khóa cho thực thể và đoạn văn (tăng tốc search_local ở 15k+ thực thể)
        from wikicrop_kg.graph.entity_linker_v712 import (
            extract_joined_code_tokens as _extract_joined_codes,
        )
        from wikicrop_kg.graph.entity_linker_v712 import (
            fold_text as _fold_ent_tok,
        )

        _trigram_focus_labels = frozenset({
            "CayTrong", "GiongCay", "PhanNhomGiong", "SauBenh",
            "HoatChatDuongChat", "SanPhamVatTu", "NhomCay", "PhanLoaiSinhHoc",
            "DiaDanh", "TacGiaDonVi",
        })
        self._entity_names_info: list[list[tuple[str, set[str], str, str]]] = []
        self._token_to_entity_idxs: dict[str, set[int]] = {}
        self._folded_token_to_entity_idxs: dict[str, set[int]] = {}
        self._trigram_to_entity_idxs: dict[str, set[int]] = {}
        for idx, ent in enumerate(self.entities):
            elbl_idx = str(ent.get("sub_label") or ent.get("label") or "")
            use_trigram = elbl_idx in _trigram_focus_labels
            name_entries: list[tuple[str, set[str], str, str]] = []
            for nm in [ent.get("ten", ""), *ent.get("cach_goi", [])]:
                nm_raw = str(nm or "").strip()
                nm_norm = norm_vi_key(nm_raw)
                if not nm_norm:
                    continue
                nm_compact = _norm_surface_compact(nm_raw)
                nm_toks = set(_content_tokens(nm_raw))
                if not nm_toks:
                    nm_toks = {t for t in re.findall(r"\w+", nm_norm) if t not in _VI_STOPWORDS}
                name_entries.append((nm_norm, nm_toks, nm_raw, nm_compact))
                for t in nm_toks:
                    self._token_to_entity_idxs.setdefault(t, set()).add(idx)
                    ft = _fold_ent_tok(t)
                    if ft:
                        self._folded_token_to_entity_idxs.setdefault(ft, set()).add(idx)
                for jc in _extract_joined_codes(nm_norm):
                    self._token_to_entity_idxs.setdefault(jc, set()).add(idx)
                    ft_jc = _fold_ent_tok(jc)
                    if ft_jc:
                        self._folded_token_to_entity_idxs.setdefault(ft_jc, set()).add(idx)
                if use_trigram:
                    nm_fold = _fold_ent_tok(nm_norm)
                    if len(nm_fold) >= 3:
                        padded = f" {nm_fold} "
                        for ti in range(len(padded) - 2):
                            self._trigram_to_entity_idxs.setdefault(padded[ti : ti + 3], set()).add(idx)
            self._entity_names_info.append(name_entries)

        self._unit_tokens: list[set[str]] = [set(_content_tokens(u.get("clean_text", ""))) for u in self.text_units]
        self._unit_title_norms: list[str] = [norm_vi_key(u.get("page_title", "")) for u in self.text_units]
        self._unit_idxs_by_title_norm: dict[str, list[int]] = {}
        for idx_u, tnorm in enumerate(self._unit_title_norms):
            if tnorm:
                self._unit_idxs_by_title_norm.setdefault(tnorm, []).append(idx_u)

    def _cosine_top_k(self, mat: np.ndarray, query_vec: list[float], top_k: int) -> list[tuple[int, float]]:
        if mat.ndim != 2 or mat.size == 0 or mat.shape[0] == 0 or mat.shape[1] == 0 or top_k <= 0:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        if q.ndim != 1 or q.shape[0] != mat.shape[1]:
            raise ValueError(f"Query vector dim {q.shape[0] if q.ndim >= 1 else 0} != index dim {mat.shape[1]}")
        qnorm = float(np.linalg.norm(q))
        if qnorm > 0:
            q = q / qnorm
        scores = mat @ q
        k = min(top_k, mat.shape[0])
        idxs = np.argsort(-scores)[:k]
        return [(int(i), round(float(scores[i]), 4)) for i in idxs]

    def find_fuzzy_entity_candidates(
        self,
        query: str,
        *,
        covered_spans: list[tuple[int, int]] | None = None,
        allowed_labels: set[str] | None = None,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Recover unaccented multi-word/code and typo entities via trigram + folded inverted index."""
        from wikicrop_kg.graph.entity_linker_v712 import (
            _FUZZY_STOPWORDS,
            extract_joined_code_tokens,
            fold_text,
            fuzzy_match_single_word_entity,
            match_flexible_alnum_code,
            match_unaccented_window,
            post_filter_linked_entities,
        )
        from wikicrop_kg.web.answer_formatter import fuzzy_match_entity_in_query

        qn = norm_vi_key(query or "")
        if not qn:
            return []
        cov = list(covered_spans or ())
        labels_ok = allowed_labels or {
            "CayTrong", "GiongCay", "PhanNhomGiong", "SauBenh",
            "HoatChatDuongChat", "SanPhamVatTu", "NhomCay", "PhanLoaiSinhHoc",
            "DiaDanh", "TacGiaDonVi",
        }
        q_toks = [
            (m.group(0), m.start(), m.end())
            for m in re.finditer(r"[^\W_]+", qn, re.UNICODE)
            if len(m.group(0)) >= 2
        ]
        # Include tokens that are uncovered OR covered only by a single-word span (e.g. "xoài" + "cát" in "xoài cát chuu")
        single_word_cov = [(a_st, a_en) for a_st, a_en in cov if " " not in qn[a_st:a_en].strip()]
        cand_q_toks = [
            (t, st, en, any(a_st <= st and en <= a_en for a_st, a_en in single_word_cov))
            for t, st, en in q_toks
            if not any(a_st <= st and en <= a_en for a_st, a_en in cov)
            or any(a_st <= st and en <= a_en for a_st, a_en in single_word_cov)
        ]
        if not cand_q_toks:
            return []

        cand_scores: dict[int, int] = {}
        folded_map = getattr(self, "_folded_token_to_entity_idxs", {})
        tri_map = getattr(self, "_trigram_to_entity_idxs", {})
        for tok, _st, _en, is_1w_cov in cand_q_toks:
            ft = fold_text(tok)
            if len(ft) >= 2 and ft not in _VI_STOPWORDS:
                exact_tok_hits = self._token_to_entity_idxs.get(tok, ())
                tok_hits = exact_tok_hits if (tok != ft and exact_tok_hits) else folded_map.get(ft, ())
                df = len(tok_hits)
                if ft in _FUZZY_STOPWORDS and (tok == ft or df > 100):
                    continue
                if df:
                    idf_w = 6 if df <= 30 else (4 if df <= 80 else 2)
                    tok_w = max(1, idf_w - 1) if is_1w_cov else idf_w
                    for ei in tok_hits:
                        cand_scores[ei] = cand_scores.get(ei, 0) + tok_w
            if not is_1w_cov and len(ft) >= 3 and ft not in _VI_STOPWORDS:
                padded = f" {ft} "
                for ti in range(len(padded) - 2):
                    tri = padded[ti : ti + 3]
                    hits = tri_map.get(tri)
                    if hits and len(hits) <= 400:
                        for ei in hits:
                            cand_scores[ei] = cand_scores.get(ei, 0) + 1
        for jc in extract_joined_code_tokens(qn):
            for ei in folded_map.get(fold_text(jc), ()):
                cand_scores[ei] = cand_scores.get(ei, 0) + 8
        if not cand_scores:
            return []

        top_idxs_set: set[int] = set(sorted(cand_scores, key=lambda ei: (-cand_scores[ei], ei))[:120])
        # Guarantee each long uncovered token (e.g. typo'd chemical "buprofezn", "tricyclazle") gets its own top-30 trigram shortlist
        for tok, _st, _en, is_1w_cov in cand_q_toks:
            ft = fold_text(tok)
            if is_1w_cov or len(ft) < 6 or ft in _VI_STOPWORDS or ft in _FUZZY_STOPWORDS:
                continue
            tok_tri_scores: dict[int, int] = {}
            padded = f" {ft} "
            for ti in range(len(padded) - 2):
                tri = padded[ti : ti + 3]
                hits = tri_map.get(tri)
                if hits and len(hits) <= 400:
                    for ei in hits:
                        tok_tri_scores[ei] = tok_tri_scores.get(ei, 0) + 1
            if tok_tri_scores:
                top_idxs_set.update(sorted(tok_tri_scores, key=lambda ei: (-tok_tri_scores[ei], ei))[:30])
        top_idxs = sorted(top_idxs_set, key=lambda ei: (-cand_scores.get(ei, 0), ei))

        def _is_blocked_by_cov(st_c: int, en_c: int) -> bool:
            for a_st, a_en in cov:
                if en_c <= a_st or st_c >= a_en:
                    continue
                # Allow a strictly longer containing multi-word candidate (e.g. "lúa đài thm 8" containing "lúa")
                if st_c <= a_st and a_en <= en_c and (en_c - st_c) > (a_en - a_st):
                    continue
                return True
            return False

        # Track accepted non-overlapping spans (exact matches before fuzzy)
        recovered: list[tuple[int, int, int, float, int, int, dict[str, Any]]] = []
        for ei in top_idxs:
            ent = self.entities[ei]
            lbl = str(ent.get("sub_label") or ent.get("label") or "")
            if lbl not in labels_ok:
                continue
            ek = str(ent.get("entity_key") or "").strip()
            if not ek or ek in {"taxon:plantae", "phanloaisinhhoc:plantae"}:
                continue
            surfs = [str(ent.get("ten") or "").strip(), *(str(a or "").strip() for a in (ent.get("cach_goi") or []))]
            best_match: tuple[int, int, int, float] | None = None
            for sf in surfs:
                sfn = norm_vi_key(sf)
                if len(sfn) < 2:
                    continue
                if any(ch.isdigit() for ch in sfn):
                    mf = match_flexible_alnum_code(sfn, qn)
                    if mf is not None:
                        st, en = mf
                        if not _is_blocked_by_cov(st, en):
                            cand_m = (0, -(en - st), st, 10.0)
                            if best_match is None or cand_m[:2] < best_match[:2]:
                                best_match = cand_m
                                continue
                mu = match_unaccented_window(sfn, qn)
                if mu is not None:
                    st, en = mu
                    if not _is_blocked_by_cov(st, en):
                        cand_m = (0, -(en - st), st, 9.5)
                        if best_match is None or cand_m[:2] < best_match[:2]:
                            best_match = cand_m
            if best_match is None:
                fz = fuzzy_match_entity_in_query(query, ent)
                if fz is not None:
                    matched_txt, st, _sf_canon = fz
                    en = st + len(matched_txt)
                    if not _is_blocked_by_cov(st, en):
                        best_match = (1, -(en - st), st, 7.5)
                elif lbl in {"HoatChatDuongChat", "SanPhamVatTu", "SauBenh", "CayTrong"}:
                    fz1 = fuzzy_match_single_word_entity(query, ent)
                    if fz1 is not None:
                        matched_txt, st, _sf_canon = fz1
                        en = st + len(matched_txt)
                        if not _is_blocked_by_cov(st, en):
                            best_match = (2, -(en - st), st, 7.0)
            if best_match is None:
                continue
            tier_m, neg_len, st_m, base_sc = best_match
            en_m = st_m - neg_len
            lbl_prio = 2 if lbl in {"GiongCay", "PhanNhomGiong"} else (1 if lbl == "CayTrong" else 0)
            recovered.append((tier_m, neg_len, -lbl_prio, -float(ent.get("fact_count") or 0), st_m, en_m, {
                **ent,
                "entity_key": ek,
                "label": lbl,
                "ten": str(ent.get("ten") or ek),
                "cach_goi": list(ent.get("cach_goi") or [])[:12],
                "score": base_sc,
                "match_tier": "exact_folded" if tier_m == 0 else "fuzzy",
                "_span": (st_m, en_m),
            }))

        recovered.sort(key=lambda t: (t[0], t[1], t[2], t[3], t[4], t[6]["entity_key"]))
        accepted: list[tuple[int, int]] = []
        out: list[dict[str, Any]] = []
        seen_ek: set[str] = set()
        for _tier, _nl, _lp, _fc, st_m, en_m, item in recovered:
            if item["entity_key"] in seen_ek:
                continue
            if _is_blocked_by_cov(st_m, en_m) or any(
                not (en_m <= a_st or st_m >= a_en) for a_st, a_en in accepted
            ):
                continue
            seen_ek.add(item["entity_key"])
            accepted.append((st_m, en_m))
            out.append({k: v for k, v in item.items() if k != "_span"})
            if len(out) >= limit:
                break
        return post_filter_linked_entities(out, query)[:limit]

    def search_local(
        self,
        query: str,
        query_vec: list[float],
        *,
        top_k_units: int = 8,
        top_k_entities: int = 8,
    ) -> dict[str, Any]:
        """Truy xuất Local GraphRAG: khớp thực thể giữ dấu + cosine đoạn văn + bung 1-hop dữ kiện & quan hệ."""
        q_norm = norm_vi_key(query)
        q_compact = _norm_surface_compact(query)
        q_norm_single = _VI_COMPOUND_MASK_RE.sub(" ", q_norm)
        q_tokens = _content_tokens(query)
        q_tok_set = set(q_tokens)
        q_single_tok_set = set(_content_tokens(q_norm_single))
        # Pure-alphabetic short chemical symbols appearing ONLY in chemical-case (e.g. "CaO") must not pull lowercase Vietnamese tokens ("cao" -> "Vùng đất cao").
        _chem_only_lows: set[str] = set()
        for _cm in _CASE_SENSITIVE_ABBREV_FIND_RE.finditer(query or ""):
            _c_raw = _cm.group(0)
            _c_low = _c_raw.lower()
            if not re.search(rf"(?<![A-Za-zÀ-ỹĐđ]){re.escape(_c_low)}(?![A-Za-zÀ-ỹĐđ])", query or ""):
                _chem_only_lows.add(_c_low)
        q_lookup_toks = q_tok_set | {t for t in re.findall(r"\w+", q_norm) if t not in _VI_STOPWORDS}
        if _chem_only_lows:
            q_lookup_toks = {t for t in q_lookup_toks if t not in _chem_only_lows} | _chem_only_lows
        backend_lower = resolve_manifest_embedding_config(self.manifest)[0].lower()
        is_transformers = backend_lower.startswith("transformers")

        # 1) Rank candidate entities via inverted token index (O(|matched|) instead of O(|entities|))
        from wikicrop_kg.graph.entity_linker_v712 import (
            extract_joined_code_tokens as _extract_joined_codes,
        )
        from wikicrop_kg.graph.entity_linker_v712 import (
            fold_text as _fold_q_tok,
        )
        from wikicrop_kg.graph.entity_linker_v712 import (
            match_flexible_alnum_code as _match_flex_code,
        )
        from wikicrop_kg.graph.entity_linker_v712 import (
            match_unaccented_window as _match_unacc_win,
        )

        q_lookup_toks = q_lookup_toks | _extract_joined_codes(q_norm)
        q_fold = _fold_q_tok(q_norm)
        q_alpha_toks = [t for t in re.findall(r"[^\W\d_]+", q_norm) if len(t) >= 2]
        use_unaccented_fallback = (
            len(q_alpha_toks) >= 2
            and (
                q_norm == q_fold
                or sum(1 for t in q_alpha_toks if t.isascii()) / len(q_alpha_toks) >= 0.75
            )
        )
        candidate_idxs: set[int] = set()
        folded_map = getattr(self, "_folded_token_to_entity_idxs", {})
        for tok in q_lookup_toks:
            candidate_idxs.update(self._token_to_entity_idxs.get(tok, ()))
            if tok.isascii() and len(tok) >= 3 and tok not in _VI_STOPWORDS:
                candidate_idxs.update(folded_map.get(tok, ()))
        if use_unaccented_fallback:
            for tok in q_lookup_toks:
                ft = _fold_q_tok(tok)
                if ft:
                    candidate_idxs.update(folded_map.get(ft, ()))
        mid_cap_words = {
            norm_vi_key(m.group(0))
            for m in re.finditer(r"(?<=\s)[A-ZĐÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ][^\W\d_]+", query or "")
        }
        scored_entities: list[tuple[float, bool, int, dict[str, Any], str]] = []
        for ent_idx in candidate_idxs:
            ent = self.entities[ent_idx]
            if not is_safe_entity(ent):
                continue
            elabel = str(ent.get("label") or "")
            canon_norm = norm_vi_key(str(ent.get("ten") or ""))
            best = 0.0
            exact_matched = False
            best_overlap = 0
            matched_surface = ""
            for nm_norm, nm_toks, nm_raw, nm_compact in self._entity_names_info[ent_idx]:
                is_single_word = len(nm_norm.split()) == 1
                if (
                    _chem_only_lows
                    and elabel not in {"HoatChatDuongChat", "SanPhamVatTu"}
                    and bool(nm_toks & _chem_only_lows)
                    and not (q_tok_set & (nm_toks - _chem_only_lows))
                ):
                    continue
                if (
                    _chem_only_lows
                    and elabel not in {"HoatChatDuongChat", "SanPhamVatTu"}
                    and not is_single_word
                    and (nm_toks & _chem_only_lows)
                    and any(
                        re.search(rf"(?<![A-Za-zÀ-ỹĐđ]){re.escape(cl)}(?![A-Za-zÀ-ỹĐđ])", nm_raw)
                        for cl in _chem_only_lows
                    )
                ):
                    continue
                if _CASE_SENSITIVE_ABBREV_RE.fullmatch(nm_raw) and not re.search(
                    rf"(?<![A-Za-z0-9_]){re.escape(nm_raw)}(?![A-Za-z0-9_])",
                    query or "",
                ):
                    continue
                if is_single_word:
                    if (
                        elabel in {"GiongCay", "CayTrong", "PhanNhomGiong"}
                        and nm_norm != canon_norm
                        and nm_norm in GENERIC_SINGLE_WORD_ALIAS_NOISE
                    ):
                        continue
                    if elabel in _GENERIC_1WORD_LABELS and nm_norm in mid_cap_words and nm_raw[:1].islower():
                        continue
                    if re.search(rf"(?<!\w){re.escape(nm_norm)}(?!\w)", q_norm_single) or (
                        any(ch.isdigit() for ch in nm_norm) and _match_flex_code(nm_norm, q_norm) is not None
                    ):
                        bonus = 3.2
                        if bonus > best:
                            best = bonus
                            exact_matched = True
                            best_overlap = max(best_overlap, max(1, len(nm_toks)))
                            matched_surface = nm_norm
                    elif q_single_tok_set and nm_toks:
                        ov = len(q_single_tok_set & nm_toks)
                        if ov:
                            cov_e = ov / max(1, len(nm_toks))
                            cov_q = ov / max(1, len(q_single_tok_set))
                            f1 = 2.0 * cov_e * cov_q / (cov_e + cov_q)
                            if f1 > best:
                                best = f1
                                best_overlap = max(best_overlap, ov)
                else:
                    if re.search(rf"(?<!\w){re.escape(nm_norm)}(?!\w)", q_norm) or (
                        q_compact != q_norm and re.search(rf"(?<!\w){re.escape(nm_compact)}(?!\w)", q_compact)
                    ) or (
                        any(ch.isdigit() for ch in nm_norm) and _match_flex_code(nm_norm, q_norm) is not None
                    ) or (
                        _match_unacc_win(nm_norm, q_norm) is not None
                    ) or (
                        use_unaccented_fallback
                        and len(_fold_q_tok(nm_norm)) >= 4
                        and re.search(rf"(?<!\w){re.escape(_fold_q_tok(nm_norm))}(?!\w)", q_fold)
                    ):
                        bonus = 3.0 + min(1.5, 0.2 * len(nm_norm.split()))
                        if bonus > best:
                            best = bonus
                            exact_matched = True
                            best_overlap = max(best_overlap, max(1, len(nm_toks)))
                            matched_surface = nm_norm
                    elif q_tok_set and nm_toks:
                        ov_set = q_tok_set & nm_toks
                        ov = len(ov_set)
                        if ov:
                            if ov == 1 and len(nm_toks) >= 2:
                                only_tok = next(iter(ov_set))
                                is_code_tok = any(ch.isdigit() for ch in only_tok)
                                if not is_code_tok:
                                    if elabel in {"GiongCay", "PhanNhomGiong", "TacGiaDonVi", "DiaDanh"}:
                                        continue
                                    # F-05 / F-12: Zero-whitelist endogenous entity_df gate
                                    df_ent = len(self._token_to_entity_idxs.get(only_tok, ()))
                                    allow_rare_tok = False
                                    if (
                                        only_tok not in GENERIC_SINGLE_WORD_ALIAS_NOISE
                                        and only_tok in q_single_tok_set
                                        and len(nm_toks) <= 3
                                    ):
                                        if len(only_tok) >= 4 and df_ent <= 12:
                                            allow_rare_tok = True
                                        elif len(only_tok) == 3 and df_ent <= 5:
                                            from wikicrop_kg.local_ai.vi_input_norm import (
                                                parse_vi_syllable_5slot,
                                            )

                                            if parse_vi_syllable_5slot(only_tok) is None:
                                                allow_rare_tok = True
                                    if not allow_rare_tok:
                                        continue
                            cov_e = ov / max(1, len(nm_toks))
                            cov_q = ov / max(1, len(q_tok_set))
                            f1 = 2.0 * cov_e * cov_q / (cov_e + cov_q)
                            if f1 > best:
                                best = f1
                                best_overlap = max(best_overlap, ov)
            if best > 0:
                if best >= 0.5 and elabel in {"CayTrong", "GiongCay"}:
                    best *= 1.08
                if ent.get("entity_key") in getattr(self, "_generic_metadata_subgroup_keys", ()):
                    best *= 0.25
                    exact_matched = False
                scored_entities.append((round(best, 4), exact_matched, best_overlap, ent, matched_surface))

        # Chống nhiễu thực thể con nằm trọn bên trong thực thể dài hơn đã exact-match.
        # Chỉ dùng các nhãn thực thể cấu trúc (không dùng TinhTrang/GiaiDoanSinhTruong/thin PhanNhomGiong).
        _struct_suppress_labels = {
            "CayTrong", "GiongCay", "PhanNhomGiong", "SauBenh",
            "SanPhamVatTu", "HoatChatDuongChat", "DiaDanh",
            "TacGiaDonVi", "PhanLoaiSinhHoc", "NhomCay",
        }
        _protected_anchor_labels = {"SauBenh", "HoatChatDuongChat", "SanPhamVatTu", "DiaDanh"}
        _thin_sgs = getattr(self, "_thin_subgroup_keys", set())
        has_exact_crop_match = any(
            ex and ent.get("label") == "CayTrong"
            for _sc, ex, _ov, ent, _surf in scored_entities
        )
        if has_exact_crop_match and _thin_sgs:
            scored_entities = [
                (round(sc * 0.35, 4), False, ov, ent, surf)
                if (ent.get("entity_key") in _thin_sgs)
                else (sc, ex, ov, ent, surf)
                for sc, ex, ov, ent, surf in scored_entities
            ]
        # Prevent 0-fact SanPhamVatTu stubs (e.g. sanphamvattu:la_dua) from suppressing real CayTrong/GiongCay
        has_real_crop_or_var = any(
            ex and ent.get("label") in {"CayTrong", "GiongCay"} and int(ent.get("fact_count") or 0) > 0
            for _sc, ex, _ov, ent, _surf in scored_entities
        )
        longer_exact_surfaces = sorted(
            {
                surf
                for _sc, ex, _ov, ent, surf in scored_entities
                if ex
                and surf
                and ent.get("label") in _struct_suppress_labels
                and ent.get("entity_key") not in _thin_sgs
                and not (
                    has_real_crop_or_var
                    and ent.get("label") == "SanPhamVatTu"
                    and int(ent.get("fact_count") or 0) == 0
                    and not bool(ent.get("has_dedicated_page"))
                )
                and (len(surf.split()) >= 2 or ent.get("label") in {"CayTrong", "GiongCay", "SauBenh", "SanPhamVatTu"})
            },
            key=lambda s: (-len(s), s),
        )
        if longer_exact_surfaces:
            covered_tokens_by_exact: set[str] = set()
            for ls in longer_exact_surfaces:
                covered_tokens_by_exact.update(_content_tokens(ls))
            suppressed: list[tuple[float, bool, int, dict[str, Any], str]] = []
            for sc, ex, ov, ent, surf in scored_entities:
                if ex and surf:
                    ent_lbl = str(ent.get("label") or "")
                    covering_entries = [
                        ls
                        for _sc2, ex2, _ov2, ent2, ls in scored_entities
                        if ex2
                        and ls
                        and len(ls) > len(surf)
                        and ent2.get("label") in _struct_suppress_labels
                        and ent2.get("entity_key") not in _thin_sgs
                        and re.search(rf"(?<!\w){re.escape(surf)}(?!\w)", ls)
                        and (
                            ent_lbl not in _protected_anchor_labels
                            or ent2.get("label") == ent_lbl
                            or (
                                ent_lbl == "SauBenh"
                                and len(surf.split()) == 1
                                and int(ent.get("fact_count") or 0) == 0
                                and ent2.get("label") in {"SanPhamVatTu", "HoatChatDuongChat"}
                                and len(ls.split()) >= 2
                            )
                        )
                    ]
                    if covering_entries:
                        residual = q_norm_single if len(surf.split()) == 1 else q_norm
                        for ls in covering_entries:
                            residual = re.sub(rf"(?<!\w){re.escape(ls)}(?!\w)", " ", residual)
                        if not re.search(rf"(?<!\w){re.escape(surf)}(?!\w)", residual):
                            if ent_lbl not in {"CayTrong", "GiongCay", "PhanNhomGiong"}:
                                continue
                            sc = round(sc * 0.2, 4)
                            ex = False
                elif not ex and ov == 1:
                    # Loại bỏ ứng viên khớp một phần (1 token) khi toàn bộ token trùng khớp đã nằm trọn trong thực thể exact-match dài hơn
                    cand_ov_toks: set[str] = set()
                    for _nm_n, nm_toks, _nm_r, _nm_c in self._entity_names_info[self._entity_idx_by_key[ent["entity_key"]]] if hasattr(self, "_entity_idx_by_key") else ():
                        cand_ov_toks.update(q_tok_set & nm_toks)
                    if not cand_ov_toks:
                        for nm_s in [str(ent.get("ten") or ""), *(str(a) for a in (ent.get("cach_goi") or []))]:
                            cand_ov_toks.update(q_tok_set & set(_content_tokens(nm_s)))
                    if cand_ov_toks and cand_ov_toks <= covered_tokens_by_exact:
                        # Giữ lại giống cây con nếu khớp tên cây trồng exact (vd Lúa OM5451 khi hỏi "các giống lúa")
                        exact_crop_toks = {
                            t
                            for _sc2, ex2, _ov2, ent2, surf2 in scored_entities
                            if ex2 and ent2.get("label") == "CayTrong" and surf2
                            for t in _content_tokens(surf2)
                        }
                        if not (ent.get("label") in {"GiongCay", "PhanNhomGiong"} and (cand_ov_toks & exact_crop_toks)):
                            sc = round(sc * 0.15, 4)
                suppressed.append((sc, ex, ov, ent, surf))
            scored_entities = suppressed

        # Also merge fuzzy/unaccented candidates for uncovered spans so search_local never drops typo'd cultivars/pests/chemicals
        covered_sl: list[tuple[int, int]] = []
        for _sc_c, ex_c, _ov_c, _ent_c, surf_c in scored_entities:
            if ex_c and surf_c:
                m_c_sl = re.search(rf"(?<!\w){re.escape(surf_c)}(?!\w)", q_norm)
                if m_c_sl is not None:
                    covered_sl.append((m_c_sl.start(), m_c_sl.end()))
        seen_sl_eks = {str(ent.get("entity_key") or "") for _s, _e, _o, ent, _sf in scored_entities}
        for fz_ent in self.find_fuzzy_entity_candidates(query, covered_spans=covered_sl, limit=8):
            fek_sl = str(fz_ent.get("entity_key") or "")
            if fek_sl and fek_sl not in seen_sl_eks:
                seen_sl_eks.add(fek_sl)
                scored_entities.append((2.6, True, 2, fz_ent, norm_vi_key(str(fz_ent.get("ten") or ""))))

        scored_entities.sort(key=lambda x: (-x[0], x[3].get("entity_key", "")))
        top_entities = [
            {**ent, "match_score": sc, "exact_match": ex, "overlap_tokens": ov}
            for sc, ex, ov, ent, _surf in scored_entities[:top_k_entities]
        ]
        top_entities = post_filter_linked_entities(top_entities, query)

        # 2) Graph expansion 1-hop + 2/3-hop có chọn lọc (vật tư, phân loại họ, thuốc->bón phân, cùng xuất xứ)
        anchor_keys = {e["entity_key"] for e in top_entities}
        expanded_anchor_keys = set(anchor_keys)
        seen_rel_idx: dict[tuple[str, str, str], int] = {}
        expanded_rels: list[dict[str, Any]] = []
        extra_2hop: list[str] = []

        def _add_rel(r: dict[str, Any], *, hop_boost: float = 0.0) -> None:
            sig = (r["src_key"], r["rel_type"], r["dst_key"])
            if sig not in seen_rel_idx:
                seen_rel_idx[sig] = len(expanded_rels)
                expanded_rels.append({**r, "_hop_boost": hop_boost} if hop_boost else r)
            elif hop_boost > float(expanded_rels[seen_rel_idx[sig]].get("_hop_boost", 0.0) or 0.0):
                idx_existing = seen_rel_idx[sig]
                expanded_rels[idx_existing] = {**expanded_rels[idx_existing], "_hop_boost": hop_boost}

        for ak in anchor_keys:
            for r in self.rels_by_key.get(ak, []):
                _add_rel(r)

        graft_intent = any(term in q_norm for term in ("gốc ghép", "goc ghep", "làm gốc"))
        if graft_intent:
            rootstock_keys: set[str] = set()
            rootstock_types = {"KHANG", "CHONG_CHIU", "NHIEM", "THICH_HOP_VOI", "CHIU_DUOC"}
            for edge in self.relationships:
                if edge.get("rel_type") != "LAM_GOC_GHEP_CHO":
                    continue
                sk, dk = str(edge.get("src_key") or ""), str(edge.get("dst_key") or "")
                if sk in anchor_keys or dk in anchor_keys:
                    _add_rel(edge, hop_boost=4.2)
                    rootstock_keys.add(sk)
                    rootstock_keys.add(dk)
            rootstock_keys.difference_update(anchor_keys)
            for root_key in rootstock_keys:
                if root_key not in self._entity_by_key:
                    continue
                expanded_anchor_keys.add(root_key)
                if not any(e.get("entity_key") == root_key for e in top_entities) and len(top_entities) < top_k_entities + 4:
                    root_entity = self._entity_by_key[root_key]
                    top_entities.append({**root_entity, "match_score": 0.75, "exact_match": False, "overlap_tokens": 0})
                for edge in self.rels_by_key.get(root_key, []):
                    if edge.get("rel_type") in rootstock_types:
                        _add_rel(edge, hop_boost=2.8)
                        for endpoint in (str(edge.get("src_key") or ""), str(edge.get("dst_key") or "")):
                            if endpoint and endpoint not in expanded_anchor_keys:
                                extra_2hop.append(endpoint)

        pedigree_intent = any(term in q_norm for term in ("nguồn gốc", "lai tạo", "giống gốc", "xuất phát", "chọn tạo"))
        variety_anchors = [str(e.get("entity_key") or "") for e in top_entities if e.get("label") == "GiongCay" and str(e.get("entity_key") or "")]
        if pedigree_intent and len(set(variety_anchors)) >= 2:
            parents_by_child: dict[str, set[str]] = {}
            for child_key in set(variety_anchors):
                parents_by_child[child_key] = {
                    str(edge.get("dst_key") or "") for edge in self.rels_by_key.get(child_key, [])
                    if edge.get("rel_type") == "CO_NGUON_GOC_TU" and edge.get("src_key") == child_key and edge.get("dst_key")
                }
            shared_parents = set.intersection(*parents_by_child.values()) if parents_by_child and all(parents_by_child.values()) else set()
            pedigree_types = {"CO_NGUON_GOC_TU", "CO_XUAT_XU_TU", "DUOC_CHON_TAO_BOI"}
            for child_key in set(variety_anchors):
                for edge in self.rels_by_key.get(child_key, []):
                    if edge.get("rel_type") == "CO_NGUON_GOC_TU" and edge.get("dst_key") in shared_parents:
                        _add_rel(edge, hop_boost=3.6)
            for parent_key in shared_parents:
                expanded_anchor_keys.add(parent_key)
                for edge in self.rels_by_key.get(parent_key, []):
                    if edge.get("rel_type") in pedigree_types:
                        _add_rel(edge, hop_boost=3.2)
                        extra_2hop.extend(k for k in (str(edge.get("src_key") or ""), str(edge.get("dst_key") or "")) if k)

        has_explicit_crop_anchor = any(
            e.get("exact_match") and e.get("label") in {"CayTrong", "GiongCay", "PhanNhomGiong"}
            for e in top_entities
        )
        focus_subj_keys: set[str] = set()
        scope_to_focus = False

        has_concept_bridge_anchor = any(
            e.get("label") in {"DiaDanh", "SauBenh", "TacGiaDonVi"}
            and (e.get("exact_match") or float(e.get("match_score", 0.0) or 0.0) >= 0.75)
            for e in top_entities
        )
        has_crop_to_variety_intent = bool(
            parse_numeric_constraints(query)
            or (q_tok_set & {"không", "tránh", "cấm", "hạn", "chế", "giống", "liệt", "kê"})
            or (has_explicit_crop_anchor and has_concept_bridge_anchor)
        )
        if has_crop_to_variety_intent:
            wants_pedigree_q = any(
                k in q_norm for k in ("nguồn gốc", "xuất xứ", "lai tạo", "phả hệ", "cùng nguồn gốc", "cùng xuất xứ")
            )
            if not wants_pedigree_q and any(e.get("exact_match") and e.get("label") == "CayTrong" for e in top_entities):
                exact_var_keys_local = {
                    str(e.get("entity_key") or "")
                    for e in top_entities
                    if e.get("exact_match") and e.get("label") == "GiongCay"
                }
                expanded_rels = [
                    r for r in expanded_rels
                    if not (
                        r.get("rel_type") == "CO_NGUON_GOC_TU"
                        and str(r.get("src_key") or "").startswith(("variety:", "giongcay:"))
                        and str(r.get("src_key") or "") not in exact_var_keys_local
                    )
                ]
                seen_rel_idx = {
                    (r["src_key"], r["rel_type"], r["dst_key"]): i
                    for i, r in enumerate(expanded_rels)
                }
            variety_rel_types = {"BI_HAI_BOI", "KHANG", "CHONG_CHIU", "NHIEM", "THICH_NGHI_TAI", "PHAT_SINH_TAI", "DUOC_CHON_TAO_BOI", "CO_XUAT_XU_TU"}
            pure_list_boost = 1.4 if (
                (q_tok_set & {"liệt", "kê"} or "những giống" in q_norm or "các giống" in q_norm)
                and not (q_tok_set & {"sâu", "bệnh", "gây", "hại", "kháng", "thuốc"})
            ) else 0.0
            for ak in list(anchor_keys):
                if not ak.startswith(("crop:", "caytrong:")):
                    continue
                added_vars = 0
                want_var_expand = bool(q_tok_set & {"giống", "liệt", "kê"} or has_concept_bridge_anchor)
                for r in self.rels_by_key.get(ak, []):
                    if r.get("rel_type") == "BAO_GOM" and r.get("src_key") == ak:
                        dk = str(r.get("dst_key") or "")
                        if dk.startswith(("variety:", "giongcay:")):
                            expanded_anchor_keys.add(dk)
                            _add_rel(r, hop_boost=pure_list_boost)
                            if want_var_expand:
                                matched_any_anchor = False
                                for vr in self.rels_by_key.get(dk, []):
                                    if vr.get("rel_type") not in variety_rel_types:
                                        continue
                                    dst_v = str(vr.get("dst_key") or "")
                                    dst_v_name = norm_vi_key(str(vr.get("dst_name") or ""))
                                    is_anchored_vr = dst_v in anchor_keys or bool(
                                        dst_v_name and (set(_content_tokens(dst_v_name)) & q_tok_set)
                                    )
                                    if is_anchored_vr:
                                        _add_rel(vr, hop_boost=2.0)
                                        matched_any_anchor = True
                                    elif added_vars < 25:
                                        _add_rel(vr, hop_boost=1.2)
                                if not matched_any_anchor and added_vars < 25:
                                    added_vars += 1

        extra_drug_unit_ids: set[str] = set()

        # Bung các giống liên kết với TacGiaDonVi khi câu hỏi nêu đơn vị chọn tạo cụ thể
        for e in top_entities:
            ek_tg = str(e.get("entity_key") or "")
            if e.get("label") == "TacGiaDonVi" and ek_tg and (e.get("exact_match") or float(e.get("match_score", 0.0) or 0.0) >= 0.75):
                for r in self.rels_by_key.get(ek_tg, []):
                    if r.get("rel_type") == "DUOC_CHON_TAO_BOI" and r.get("dst_key") == ek_tg:
                        sk_v = str(r.get("src_key") or "")
                        if sk_v.startswith(("variety:", "crop:", "giongcay:", "caytrong:")):
                            _add_rel(r, hop_boost=3.2)
                            if sk_v not in expanded_anchor_keys:
                                extra_2hop.append(sk_v)

        for ak in list(anchor_keys):
            if ak.startswith(("variety:", "giongcay:")):
                for pck in self._parent_crops_by_variety.get(ak, []):
                    expanded_anchor_keys.add(pck)
                    focus_subj_keys.add(pck)

        sub_replace_intent = bool(q_tok_set & {"thay", "thế", "tương", "đương", "hoạt", "chất", "dưỡng", "cùng"})
        sub_intent = sub_replace_intent or bool(q_tok_set & {"thuốc", "phân", "bón", "sử", "dụng"})
        has_material_anchor = any(
            e.get("label") in {"SanPhamVatTu", "HoatChatDuongChat"} and norm_vi_key(e.get("ten", "")) != "phân"
            for e in top_entities
        )
        tax_flags = has_taxonomy_query_intent(query)
        tax_intent = tax_flags["is_tax"]
        has_tax_anchor = any(e.get("label") == "PhanLoaiSinhHoc" and e.get("entity_key") not in _MEGA_PLANTAE_KEYS for e in top_entities)
        if has_material_anchor or sub_intent:
            specific_mat_keys = [
                e["entity_key"]
                for e in top_entities
                if e.get("label") in {"SanPhamVatTu", "HoatChatDuongChat"}
                and norm_vi_key(e.get("ten", "")) not in {"phân", "thuốc"}
                and (e.get("exact_match") or float(e.get("match_score", 0.0) or 0.0) >= 0.75)
            ]
            for ak in anchor_keys:
                for r in self.rels_by_key.get(ak, []):
                    if r.get("rel_type") not in {"CHUA_HOAT_CHAT", "CUNG_CAP_DUONG_CHAT"}:
                        continue
                    mid = r["dst_key"] if r["src_key"] == ak else r["src_key"]
                    if mid and sub_replace_intent and mid not in expanded_anchor_keys:
                        extra_2hop.append(mid)
                    for r2 in self.rels_by_key.get(mid, []):
                        if r2.get("rel_type") not in {"CHUA_HOAT_CHAT", "CUNG_CAP_DUONG_CHAT"}:
                            continue
                        _add_rel(r2)
                        hop2 = r2["dst_key"] if r2["src_key"] == mid else r2["src_key"]
                        if hop2 and sub_replace_intent and hop2 not in expanded_anchor_keys:
                            extra_2hop.append(hop2)
            _is_soil_amendment_q = is_soil_amendment_query(
                query,
                has_crop_anchor=has_explicit_crop_anchor,
            )
            if specific_mat_keys and not has_explicit_crop_anchor and not _is_soil_amendment_q:
                drug_crop_keys: set[str] = set()
                for mk in specific_mat_keys:
                    for f in self.facts_by_concept.get(mk, []):
                        if f.get("fact_type") == "HuongDanDacTri":
                            _f_blob_m = " ".join([
                                str(f.get("quote") or ""),
                                str(f.get("summary") or ""),
                                str(f.get("raw_value") or ""),
                                " ".join(str(m) for m in (f.get("materials") or ())),
                            ])
                            if not matches_strict_chemical_entity(mk, _f_blob_m):
                                continue
                            sk = str(f.get("subject_key") or "")
                            if sk:
                                drug_crop_keys.add(sk)
                                for pck in self._parent_crops_by_variety.get(sk, []):
                                    drug_crop_keys.add(pck)
                            for ev in f.get("evidence") or []:
                                if isinstance(ev, dict) and ev.get("unit_id"):
                                    extra_drug_unit_ids.add(str(ev["unit_id"]))
                if drug_crop_keys:
                    focus_subj_keys.update(drug_crop_keys)
                    scope_to_focus = True
                    for dck in sorted(drug_crop_keys):
                        expanded_anchor_keys.add(dck)
                        for r in self.rels_by_key.get(dck, []):
                            if r.get("rel_type") in {"BAO_GOM", "BI_HAI_BOI"}:
                                _add_rel(r, hop_boost=2.0)

        if has_tax_anchor or tax_intent:
            tax_crop_keys: set[str] = set()
            for ak in anchor_keys:
                if ak in _MEGA_PLANTAE_KEYS or not ak.startswith(_TAXON_KEY_PREFIXES):
                    continue
                visited_taxa: set[str] = {ak}
                queue: list[tuple[str, int]] = [(ak, 0)]
                while queue:
                    cur, depth = queue.pop(0)
                    for r in self.rels_by_key.get(cur, []):
                        rt = r.get("rel_type")
                        if rt == "BAO_GOM" and r.get("src_key") == cur:
                            dk = str(r.get("dst_key") or "")
                            if dk.startswith(_TAXON_KEY_PREFIXES) and dk not in _MEGA_PLANTAE_KEYS and depth < 3:
                                _add_rel(r, hop_boost=round(4.2 - 0.3 * depth, 2))
                                if dk not in visited_taxa and len(visited_taxa) < 60:
                                    visited_taxa.add(dk)
                                    queue.append((dk, depth + 1))
                                    if dk not in expanded_anchor_keys:
                                        extra_2hop.append(dk)
                        elif rt == "THUOC_PHAN_LOAI" and r.get("dst_key") == cur:
                            sk = str(r.get("src_key") or "")
                            if sk.startswith(("crop:", "variety:", "caytrong:", "giongcay:")):
                                tax_crop_keys.add(sk)
                                for pck in self._parent_crops_by_variety.get(sk, []):
                                    tax_crop_keys.add(pck)
                                _add_rel(r, hop_boost=round(4.6 - 0.3 * depth, 2))
                                if sk not in expanded_anchor_keys:
                                    extra_2hop.append(sk)
            if tax_crop_keys and not has_explicit_crop_anchor:
                focus_subj_keys.update(tax_crop_keys)
                scope_to_focus = True
                for tck in sorted(tax_crop_keys)[:20]:
                    expanded_anchor_keys.add(tck)

        ask_higher_rank = (
            tax_flags["ask_ho"]
            or tax_flags["ask_chi"]
            or tax_flags["ask_bo"]
            or tax_flags["ask_phan_loai"]
        )
        if (tax_intent or tax_flags["ask_nhom"]) and has_explicit_crop_anchor:
            up_roots: list[str] = []
            seen_up: set[str] = set()
            for e in top_entities:
                ek = str(e.get("entity_key") or "")
                if (
                    e.get("label") in {"CayTrong", "GiongCay"}
                    and (e.get("exact_match") or float(e.get("match_score", 0.0) or 0.0) >= 0.75)
                    and ek not in seen_up
                ):
                    seen_up.add(ek)
                    up_roots.append(ek)
                    if ek.startswith(("variety:", "giongcay:")):
                        for pck in self._parent_crops_by_variety.get(ek, []):
                            if pck not in seen_up:
                                seen_up.add(pck)
                                up_roots.append(pck)
                            if ask_higher_rank or tax_flags["ask_nhom"]:
                                for pr in self.rels_by_key.get(pck, []):
                                    if pr.get("rel_type") == "BAO_GOM" and pr.get("src_key") == pck and pr.get("dst_key") == ek:
                                        _add_rel(pr, hop_boost=3.8)
            if tax_intent:
                wanted_ranks: set[str] = set()
                if tax_flags["ask_ho"] or tax_flags["ask_phan_loai"]:
                    wanted_ranks.add("ho")
                if tax_flags["ask_chi"] or tax_flags["ask_phan_loai"]:
                    wanted_ranks.add("chi")
                if tax_flags["ask_bo"] or tax_flags["ask_phan_loai"]:
                    wanted_ranks.add("bo")
                if tax_flags["ask_loai"]:
                    wanted_ranks.add("loai")
                for rk in up_roots:
                    t_queue: list[tuple[str, int]] = []
                    visited_up_taxa: set[str] = set()
                    for r in self.rels_by_key.get(rk, []):
                        if r.get("rel_type") == "THUOC_PHAN_LOAI" and r.get("src_key") == rk:
                            dk = str(r.get("dst_key") or "")
                            if not dk.startswith(_TAXON_KEY_PREFIXES) or dk in _MEGA_PLANTAE_KEYS:
                                continue
                            t_rank = _get_taxon_rank(dk, self._entity_by_key.get(dk))
                            if ask_higher_rank or t_rank in wanted_ranks:
                                is_target_t = t_rank in wanted_ranks
                                _add_rel(r, hop_boost=(4.8 if (is_target_t and ask_higher_rank) else (2.2 if is_target_t else 4.1)))
                                if dk not in expanded_anchor_keys:
                                    extra_2hop.append(dk)
                            if ask_higher_rank and dk not in visited_up_taxa:
                                visited_up_taxa.add(dk)
                                t_queue.append((dk, 0))
                    while t_queue:
                        cur_t, depth_t = t_queue.pop(0)
                        if depth_t >= 3:
                            continue
                        for r2 in self.rels_by_key.get(cur_t, []):
                            if r2.get("rel_type") == "BAO_GOM" and r2.get("dst_key") == cur_t:
                                pk = str(r2.get("src_key") or "")
                                if not pk.startswith(_TAXON_KEY_PREFIXES) or pk in _MEGA_PLANTAE_KEYS:
                                    continue
                                p_rank = _get_taxon_rank(pk, self._entity_by_key.get(pk))
                                _add_rel(r2, hop_boost=4.8 if p_rank in wanted_ranks else 4.1)
                                if pk not in expanded_anchor_keys:
                                    extra_2hop.append(pk)
                                if pk not in visited_up_taxa and len(visited_up_taxa) < 30:
                                    visited_up_taxa.add(pk)
                                    t_queue.append((pk, depth_t + 1))
            if tax_flags["ask_nhom"]:
                for rk in up_roots:
                    for r in self.rels_by_key.get(rk, []):
                        if (
                            r.get("rel_type") == "BAO_GOM"
                            and r.get("dst_key") == rk
                            and str(r.get("src_key") or "").startswith((*_GROUP_KEY_PREFIXES, *_SUBGROUP_KEY_PREFIXES))
                        ):
                            _add_rel(r, hop_boost=4.6)
                            if r["src_key"] not in expanded_anchor_keys:
                                extra_2hop.append(r["src_key"])

        if "cùng xuất xứ" in q_norm or "cùng nguồn gốc" in q_norm:
            pest_anchors = [
                e
                for e in top_entities
                if e.get("label") == "SauBenh"
                and e.get("exact_match")
                and norm_vi_key(e.get("ten", "")) not in {"sâu bệnh", "sâu", "bệnh"}
            ]
            subj_anchors = [
                e
                for e in top_entities
                if e.get("label") in {"GiongCay", "CayTrong"}
                and (e.get("exact_match") or float(e.get("match_score", 0.0) or 0.0) >= 0.75)
            ]
            if subj_anchors and pest_anchors:
                target_pest_norms: set[str] = set()
                for pe in pest_anchors:
                    pn = norm_vi_key(pe.get("ten", ""))
                    target_pest_norms.add(pn)
                    if pn.startswith("bệnh "):
                        target_pest_norms.add(pn[5:])
                g1_key = str(subj_anchors[0]["entity_key"])
                g1_orig_rels = sorted(
                    self._origin_by_subject.get(g1_key, []),
                    key=lambda r: (0 if r.get("rel_type") == "CO_XUAT_XU_TU" else (1 if r.get("rel_type") == "CO_NGUON_GOC_TU" else 2)),
                )
                if g1_orig_rels:
                    for r in g1_orig_rels[:3]:
                        _add_rel(r, hop_boost=5.0)
                    loc_keys = [r["dst_key"] for r in g1_orig_rels if r.get("rel_type") == "CO_XUAT_XU_TU"] or [g1_orig_rels[0]["dst_key"]]
                    direct_witnesses: list[tuple[str, dict[str, Any], list[dict[str, Any]]]] = []
                    parent_witnesses: list[tuple[str, dict[str, Any], list[dict[str, Any]]]] = []
                    for lk in loc_keys:
                        for lr in self._origin_links_by_loc.get(lk, []):
                            v2 = str(lr.get("src_key") or "")
                            if not v2 or v2 == g1_key or not v2.startswith(("variety:", "crop:", "giongcay:", "caytrong:")):
                                continue
                            if self._pests_by_subject.get(v2, set()) & target_pest_norms:
                                pest_rels = [
                                    pr
                                    for pr in self.rels_by_key.get(v2, [])
                                    if pr.get("rel_type") == "BI_HAI_BOI"
                                    and (
                                        norm_vi_key(str(pr.get("dst_name") or "")) in target_pest_norms
                                        or norm_vi_key(str(pr.get("dst_name") or "")).removeprefix("bệnh ") in target_pest_norms
                                    )
                                ]
                                direct_witnesses.append((v2, lr, pest_rels))
                            else:
                                for pck in self._parent_crops_by_variety.get(v2, []):
                                    if self._pests_by_subject.get(pck, set()) & target_pest_norms:
                                        pest_rels = [
                                            pr
                                            for pr in self.rels_by_key.get(pck, [])
                                            if pr.get("rel_type") == "BI_HAI_BOI"
                                            and (
                                                norm_vi_key(str(pr.get("dst_name") or "")) in target_pest_norms
                                                or norm_vi_key(str(pr.get("dst_name") or "")).removeprefix("bệnh ") in target_pest_norms
                                            )
                                        ]
                                        parent_witnesses.append((v2, lr, pest_rels))
                                        break
                            if len(direct_witnesses) >= 8:
                                break
                    for w_idx, (v2_key, orig_r, pest_rels) in enumerate((direct_witnesses + parent_witnesses)[:6]):
                        boost_val = 4.6 - 0.1 * w_idx
                        _add_rel(orig_r, hop_boost=boost_val)
                        for pr in pest_rels[:1]:
                            _add_rel(pr, hop_boost=boost_val - 0.1)
                        if v2_key in self._entity_by_key and len(top_entities) < top_k_entities + 4:
                            top_entities.append({**self._entity_by_key[v2_key], "match_score": 1.0, "exact_match": False, "overlap_tokens": 1})
                        if v2_key not in expanded_anchor_keys:
                            extra_2hop.append(v2_key)

        for k2 in dict.fromkeys(extra_2hop):
            if len(expanded_anchor_keys) >= len(anchor_keys) + 30:
                break
            expanded_anchor_keys.add(k2)

        # 3) Vector search trên :DoanVanBan + xét đầy đủ toàn bộ đoạn thuộc trang thực thể khớp / focus
        matched_titles_norm = {
            norm_vi_key(nm)
            for e in top_entities
            if (
                e.get("label") in {"CayTrong", "GiongCay", "PhanNhomGiong"}
                and (e.get("exact_match") or float(e.get("match_score", 0.0) or 0.0) >= 0.75)
            )
            for nm in [e.get("ten", ""), *(e.get("cach_goi") or [])]
            if str(nm).strip()
        }
        focus_titles_norm = {
            norm_vi_key(str(nm))
            for fk in focus_subj_keys
            if fk in self._entity_by_key
            for nm in [
                self._entity_by_key[fk].get("ten") or "",
                *(self._entity_by_key[fk].get("cach_goi") or []),
            ]
            if str(nm).strip()
        } | matched_titles_norm

        q_vec_arr = np.asarray(query_vec, dtype=np.float32)
        q_norm_val = float(np.linalg.norm(q_vec_arr)) if q_vec_arr.size else 0.0
        if q_norm_val > 0:
            q_vec_arr = q_vec_arr / q_norm_val
        has_unit_embs = (
            self.unit_embeddings.ndim == 2
            and self.unit_embeddings.size > 0
            and self.unit_embeddings.shape[0] > 0
            and self.unit_embeddings.shape[1] > 0
        )
        all_cos = (self.unit_embeddings @ q_vec_arr) if has_unit_embs else np.zeros((0,), dtype=np.float32)
        top_vec_k = min(max(top_k_units * 10, 60), len(all_cos))
        candidate_unit_idxs: set[int] = {int(i) for i in np.argsort(-all_cos)[:top_vec_k]} if top_vec_k > 0 else set()
        for ftn in focus_titles_norm:
            for ui in self._unit_idxs_by_title_norm.get(ftn, []):
                candidate_unit_idxs.add(ui)
        if extra_drug_unit_ids:
            for ui, u_row in enumerate(self.text_units):
                if u_row.get("unit_id") in extra_drug_unit_ids:
                    candidate_unit_idxs.add(ui)

        # When no crop/variety anchor matched, enforce lexical grounding for matched material/chemical
        # and environment/soil terms so high-cosine unrelated crop chunks cannot hijack the answer.
        mat_pats: list[re.Pattern[str]] = []
        env_terms: list[str] = []
        if not matched_titles_norm:
            mat_pats = extract_material_search_patterns(query, top_entities)
            q_norm_env = norm_vi_key(query)
            _seen_env_terms: set[str] = set()
            for e in top_entities:
                if e.get("label") == "DieuKienMoiTruong" and (
                    e.get("exact_match") or float(e.get("match_score", 0.0) or 0.0) >= 0.75
                ):
                    et_n = norm_vi_key(str(e.get("ten") or ""))
                    if len(et_n) >= 3 and et_n not in _seen_env_terms:
                        _seen_env_terms.add(et_n)
                        env_terms.append(et_n)
            for _env_cue in (*SOIL_CONDITION_CUES, "mặn"):
                if _env_cue in q_norm_env and _env_cue not in _seen_env_terms:
                    _seen_env_terms.add(_env_cue)
                    env_terms.append(_env_cue)
            if mat_pats:
                _both_hits: list[int] = []
                _mat_only_hits: list[int] = []
                for ui, u_row in enumerate(self.text_units):
                    if not is_safe_text_unit(u_row):
                        continue
                    u_txt_raw = str(u_row.get("clean_text") or "")
                    if not any(mp.search(u_txt_raw) for mp in mat_pats):
                        continue
                    if env_terms and any(et in norm_vi_key(u_txt_raw) for et in env_terms):
                        _both_hits.append(ui)
                    else:
                        _mat_only_hits.append(ui)
                for ui in (_both_hits + _mat_only_hits)[:120]:
                    candidate_unit_idxs.add(ui)

        matched_variety_cues = [
            nm_n
            for e in top_entities
            if e.get("label") == "GiongCay"
            and (e.get("exact_match") or float(e.get("match_score", 0.0) or 0.0) >= 0.75)
            for nm_n in (norm_vi_key(str(e.get("ten") or "")),)
            if len(nm_n) >= 3
        ]
        matched_short_codes = {
            re.sub(r"^(?:lúa|lạc|mía|sầu riêng|điều|ngô|đậu tương|cà phê)\s+", "", c).strip()
            for c in matched_variety_cues
        }
        matched_short_codes = {c for c in matched_short_codes if len(c) >= 3}

        wanted_phase_intents = _detect_phase_intents(query)
        intent_kws: set[str] = set()
        for ph in wanted_phase_intents:
            intent_kws.update(_PHASE_KEYWORDS.get(ph, set()))

        reranked_units: list[tuple[float, float, float, dict[str, Any]]] = []
        for idx in candidate_unit_idxs:
            u = self.text_units[idx]
            if not is_safe_text_unit(u):
                continue
            cos_sc = float(all_cos[idx]) if idx < len(all_cos) else 0.0
            u_toks = self._unit_tokens[idx]
            lex = len(q_tok_set & u_toks) / max(1, len(q_tok_set)) if q_tok_set else 0.0
            is_title_match = self._unit_title_norms[idx] in matched_titles_norm
            is_focus_title = self._unit_title_norms[idx] in focus_titles_norm or u.get("unit_id") in extra_drug_unit_ids
            has_mat_hit = False
            has_env_hit = False
            if mat_pats:
                u_raw_check = str(u.get("clean_text") or "")
                has_mat_hit = any(mp.search(u_raw_check) for mp in mat_pats)
                if not has_mat_hit and u.get("unit_id") not in extra_drug_unit_ids:
                    continue
                if env_terms and has_mat_hit:
                    u_norm_env = norm_vi_key(u_raw_check)
                    has_env_hit = any(et in u_norm_env for et in env_terms)
            lex_mat_exempt = has_mat_hit and (has_env_hit or not env_terms)
            if is_transformers and not is_focus_title and not lex_mat_exempt and cos_sc < 0.80 and not (cos_sc >= 0.78 and lex > 0):
                continue
            title_boost = (
                0.0
                if (mat_pats and env_terms and not matched_titles_norm)
                else (0.45 if is_title_match else (0.35 if is_focus_title else 0.0))
            )
            mat_env_boost = 0.0
            if has_mat_hit:
                if env_terms:
                    mat_env_boost = 0.55 if has_env_hit else 0.18
                else:
                    mat_env_boost = 0.25
            heading_boost = 0.0
            if intent_kws:
                u_plain_head = _plain_vi_tokens(u.get("heading_path", ""))
                u_plain_txt = _plain_vi_tokens(u.get("clean_text", "")[:250])
                if intent_kws & u_plain_head:
                    heading_boost = 0.45
                elif len(intent_kws & u_plain_txt) >= 2:
                    heading_boost = 0.22
            cue_boost = 0.0
            if is_focus_title and matched_short_codes:
                u_norm_txt = norm_vi_key(u.get("clean_text", ""))
                if any(re.search(rf"(?<!\w){re.escape(sc_code)}(?!\w)", u_norm_txt) for sc_code in matched_short_codes):
                    cue_boost = 0.18
            total_sc = round(cos_sc + 0.35 * lex + title_boost + heading_boost + cue_boost + mat_env_boost, 4)
            if total_sc <= 0.05:
                continue
            reranked_units.append((total_sc, round(cos_sc, 4), round(lex, 4), u))
        reranked_units.sort(key=lambda x: -x[0])

        diversify_titles = (
            set()
            if (mat_pats and env_terms and not matched_titles_norm)
            else (
                focus_titles_norm
                if (scope_to_focus and len(focus_titles_norm) >= 2)
                else (matched_titles_norm if len(matched_titles_norm) >= 2 else set())
            )
        )
        if diversify_titles:
            chosen_units: list[dict[str, Any]] = []
            title_pick_counts: dict[str, int] = {}
            seen_u_ids: set[str] = set()
            for pass_cap in (1, 2):
                for sc, cs, lx, u in reranked_units:
                    if u["unit_id"] in seen_u_ids:
                        continue
                    tn = norm_vi_key(u.get("page_title", ""))
                    if tn in diversify_titles and title_pick_counts.get(tn, 0) < pass_cap:
                        title_pick_counts[tn] = title_pick_counts.get(tn, 0) + 1
                        seen_u_ids.add(u["unit_id"])
                        chosen_units.append({**u, "score": sc, "cos_score": cs, "lex_score": lx})
                        if len(chosen_units) >= top_k_units:
                            break
                if len(chosen_units) >= top_k_units:
                    break
            for sc, cs, lx, u in reranked_units:
                if len(chosen_units) >= top_k_units:
                    break
                if u["unit_id"] not in seen_u_ids:
                    seen_u_ids.add(u["unit_id"])
                    chosen_units.append({**u, "score": sc, "cos_score": cs, "lex_score": lx})
            top_units = chosen_units[:top_k_units]
        else:
            top_units = [{**u, "score": sc, "cos_score": cs, "lex_score": lx} for sc, cs, lx, u in reranked_units[:top_k_units]]

        # 4) Bung Facts từ expanded_anchor_keys + top_units
        noisy_generic_keys = (
            {"sanphamvattu:phan", "saubenh:sau_benh", "giaidoansinhtruong:lam_dat"}
            if (scope_to_focus or has_explicit_crop_anchor)
            else set()
        )
        seen_fids: set[str] = set()
        expanded_facts: list[dict[str, Any]] = []
        for ak in expanded_anchor_keys:
            if ak in noisy_generic_keys:
                continue
            for f in self.facts_by_subject.get(ak, []):
                if f["fact_id"] not in seen_fids:
                    seen_fids.add(f["fact_id"])
                    expanded_facts.append(f)
            for f in self.facts_by_concept.get(ak, []):
                if f["fact_id"] not in seen_fids:
                    # Guard case-sensitive chemical concept keys (e.g. hoatchatduongchat:cao) against lowercase Vietnamese prose ("chiều cao", "nâng cao").
                    _f_blob_c = " ".join([
                        str(f.get("quote") or ""),
                        str(f.get("summary") or ""),
                        str(f.get("raw_value") or ""),
                        " ".join(str(m) for m in (f.get("materials") or ())),
                    ])
                    if not matches_strict_chemical_entity(ak, _f_blob_c):
                        continue
                    seen_fids.add(f["fact_id"])
                    expanded_facts.append(f)
        for u in top_units:
            for f in self.facts_by_unit.get(u["unit_id"], []):
                if f["fact_id"] not in seen_fids:
                    seen_fids.add(f["fact_id"])
                    expanded_facts.append(f)

        if mat_pats and env_terms and not has_explicit_crop_anchor:
            _soil_only_f = is_soil_amendment_query(query, has_crop_anchor=has_explicit_crop_anchor)
            if _soil_only_f:
                expanded_facts = [
                    f for f in expanded_facts
                    if any(
                        mp.search(" ".join([
                            str(f.get("quote") or ""),
                            str(f.get("summary") or ""),
                            str(f.get("raw_value") or ""),
                            " ".join(str(m) for m in (f.get("materials") or ())),
                        ]))
                        for mp in mat_pats
                    )
                    and any(
                        et in norm_vi_key(" ".join([
                            str(f.get("quote") or ""),
                            str(f.get("summary") or ""),
                            str(f.get("raw_value") or ""),
                        ]))
                        for et in (*env_terms, "chua")
                    )
                ]

        ranked_facts = score_and_filter_facts(
            query,
            expanded_facts,
            top_entities,
            top_units,
            top_k_facts=20,
            focus_subj_keys=focus_subj_keys,
            scope_to_focus=scope_to_focus,
        )
        ranked_rels = score_and_sort_relationships(
            query,
            expanded_rels,
            top_entities,
            top_k_rels=25,
            parent_crops_by_variety=self._parent_crops_by_variety,
        )

        return {
            "entities": top_entities,
            "text_units": top_units,
            "facts": ranked_facts,
            "relationships": ranked_rels,
        }

    def search_global(
        self,
        query: str,
        query_vec: list[float],
        *,
        top_k_communities: int = 6,
        level: int | None = None,
    ) -> list[dict[str, Any]]:
        """Truy xuất Global GraphRAG trên các báo cáo cộng đồng Tầng 6 (:CongDong)."""
        if not self.communities:
            return []
        l1_count = sum(1 for c in self.communities if c.get("level") == 1)
        eff_level = 1 if (level is None and l1_count >= top_k_communities) else level
        backend_lower = resolve_manifest_embedding_config(self.manifest)[0].lower()
        is_transformers = backend_lower.startswith("transformers")
        q_toks = set(_content_tokens(query))
        cos_hits = self._cosine_top_k(self.community_embeddings, query_vec, len(self.communities))
        scored: list[tuple[float, float, float, dict[str, Any]]] = []
        for idx, cos_sc in cos_hits:
            comm = self.communities[idx]
            if eff_level is not None and comm.get("level") != eff_level:
                continue
            hay = " ".join([
                comm.get("tieu_de", ""),
                comm.get("tom_tat", ""),
                " ".join(comm.get("target_entities", [])),
                " ".join(comm.get("sau_benh_chinh", [])),
            ])
            c_toks = set(_content_tokens(hay))
            lex = len(q_toks & c_toks) / max(1, len(q_toks)) if q_toks else 0.0
            if is_transformers and cos_sc < 0.80 and not (cos_sc >= 0.78 and lex > 0):
                continue
            total = round(cos_sc + 0.3 * lex, 4)
            if total <= 0.05:
                continue
            scored.append((total, round(float(cos_sc), 4), round(float(lex), 4), comm))
        scored.sort(key=lambda x: (bool(x[3].get("taxonomy_only", False)), -x[0], -x[3].get("do_quan_trong", 0.0)))
        return [{**c, "score": sc, "cos_score": cs, "lex_score": lx} for sc, cs, lx, c in scored[:top_k_communities]]
