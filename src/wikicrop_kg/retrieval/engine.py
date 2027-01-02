"""UnifiedRetrievalEngine for WikiCrop-KG v6.0: Entity Linker, Dual OOD Guard, Hybrid RRF + PPR + Cross-Encoder, Typed Query IR & Full Evidence Composer."""

from __future__ import annotations

import json
import re
import threading
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from wikicrop_kg.core.contracts_v7 import ResponseStatus
from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.entity_linker_v712 import (
    is_chemical_legality_query,
    post_filter_linked_entities,
)
from wikicrop_kg.graph.semantic_router import classify_query_intents_semantic
from wikicrop_kg.local_ai.vi_input_norm import load_vi_normalization_lexicon
from wikicrop_kg.retrieval.bm25 import VietnameseBM25Plus, fold_vi_ascii
from wikicrop_kg.retrieval.cross_encoder import LocalCrossEncoderReranker
from wikicrop_kg.retrieval.ppr import PersonalizedPageRankIndex
from wikicrop_kg.verify.pesticide_safety_gate import (
    detect_banned_bvtv_materials,
    format_banned_bvtv_warning,
)
from wikicrop_kg.web.bvtv_compliance import (
    apply_bvtv_output_compliance,
    detect_foreign_jurisdiction_legality,
    sanitize_facts_for_query,
)

try:
    from wikicrop_kg.graph.safety_filters import (
        is_safe_entity,
        is_safe_fact,
        is_safe_rel,
        is_safe_text_unit,
    )
except ImportError:  # pragma: no cover - fallback when safety_filters module is absent in isolated checks
    _FALLBACK_REF_HEADING_RE = re.compile(r"(?:tham\s+khảo|truy\s+cập\s+ngày)", re.IGNORECASE)

    def is_safe_entity(entity: dict[str, Any]) -> bool:
        return not bool(entity.get("source_quarantined"))

    def is_safe_fact(fact: dict[str, Any]) -> bool:
        return not bool(fact.get("source_quarantined"))

    def is_safe_rel(rel: dict[str, Any]) -> bool:
        props = rel.get("props") if isinstance(rel.get("props"), dict) else {}
        return not (
            bool(rel.get("source_quarantined"))
            or bool(rel.get("inferred_page_context"))
            or bool(props.get("source_quarantined"))
            or bool(props.get("inferred_page_context"))
        )

    def is_safe_text_unit(unit: dict[str, Any]) -> bool:
        if (
            bool(unit.get("source_quarantined"))
            or bool(unit.get("is_reference_section"))
            or bool(unit.get("exclude_from_retrieval"))
            or str(unit.get("chunk_kind") or "").strip().lower() == "reference_section"
        ):
            return False
        heading = str(unit.get("heading_path") or unit.get("section_path") or "")
        if _FALLBACK_REF_HEADING_RE.search(heading):
            return False
        txt = str(unit.get("clean_text") or unit.get("text") or "")
        return not bool(txt and "truy cập ngày" in norm_vi_key(txt) and len(txt) < 280 and "http" in txt.lower())

_MEGA_HUB_KEYS = frozenset({"taxon:plantae", "phanloaisinhhoc:plantae"})
_EXCLUDED_PAGE_TYPES = frozenset({"main_page", "list", "variety_list"})
_EXCLUDED_PAGE_TITLES = frozenset({"main page", "trang chinh"})


def _extract_unit_pid(unit: dict[str, Any]) -> int | None:
    """Trích page_id an toàn (kể cả page_id=0 hoặc suy từ unit_id 'u:<pid>:...')."""
    pid = unit.get("page_id")
    if pid is not None:
        try:
            return int(pid)
        except (TypeError, ValueError):
            pass
    uid = str(unit.get("unit_id") or "")
    if uid.startswith("u:"):
        parts = uid.split(":")
        if len(parts) >= 2 and parts[1].isdigit():
            return int(parts[1])
    return None


def _is_excluded_unit(unit: dict[str, Any]) -> bool:
    """Return True if a text unit must be excluded from retrieval & corpus OOD checks."""
    if not is_safe_text_unit(unit):
        return True
    ptype = str(unit.get("page_type") or "").strip().lower()
    if ptype in _EXCLUDED_PAGE_TYPES:
        return True
    ptitle = str(unit.get("page_title") or "").strip()
    if ptitle and fold_vi_ascii(ptitle).strip() in _EXCLUDED_PAGE_TITLES:
        return True
    heading = str(unit.get("heading_path") or unit.get("section_path") or "")
    if "tham khảo" in norm_vi_key(heading):
        return True
    # Catch Main Page units whose page_title wasn't attached by checking heading root
    h_root = fold_vi_ascii(heading.split(">")[0].strip()).strip() if heading else ""
    return h_root in _EXCLUDED_PAGE_TITLES

_PLANT_LABELS = frozenset({"CayTrong", "GiongCay", "PhanNhomGiong", "PhanLoaiSinhHoc"})
_VARIETY_LABELS = frozenset({"GiongCay", "PhanNhomGiong"})
_PEST_LABELS = frozenset({"SauBenh"})
_ACTIVE_LABELS = frozenset({"HoatChatDuongChat", "SanPhamVatTu"})

_PARENT_RELS = frozenset({"BAO_GOM", "THUOC_PHAN_LOAI", "TRUC_THUOC"})
_PEST_RELS = frozenset({"BI_HAI_BOI", "KHANG", "NHIEM", "CHONG_CHIU"})
_REMEDY_RELS = frozenset({"DAC_TRI_CHO", "SU_DUNG_VAT_TU", "CHUA_HOAT_CHAT"})

_VI_LEX_ENG = load_vi_normalization_lexicon()
_RET_SW = _VI_LEX_ENG.get("retrieval_stopwords") or {}
_BANNED_STATUS_VALUES = frozenset(str(x) for x in (_RET_SW.get("banned_status_values") or ()))
_BANNED_WARN_PHRASES = tuple(
    norm_vi_key(str(x)) for x in ((_VI_LEX_ENG.get("answer_quality_cues") or {}).get("banned_warning_phrases") or ())
    if str(x).strip()
)
_CODE_TOKEN_RE = re.compile(r"\b(?:[A-Za-zĐđ]{1,6}[-.]?\d{1,5}[A-Za-z0-9-]*|\d{2,4}[A-Za-z]{1,4})\b")
_GENERIC_SINGLE_WORD_NOISE = frozenset(str(x) for x in (_RET_SW.get("generic_single_word_noise") or ()))
_GENERIC_NOISE_SURFACES = frozenset(str(x) for x in (_RET_SW.get("generic_noise_surfaces") or ()))
_UNACCENTED_TRONG_GRAMMAR_STOPS = frozenset(str(x) for x in (_RET_SW.get("unaccented_trong_grammar_stops") or ()))
_OOD_PHRASE_STOP_LOOKAHEAD = (
    r"(?=\s+(?:o|tai|tren|cho|voi|va|hay|hoac|khi|vu|mua|la|co|nao|nhu|de|bi|thuong|"
    r"can|nen|phai|duoc|khong|chua|tu|den|theo|nhung|cac|trong|ra|vao|dat|gi|"
    r"bao|nhieu|sinh|phat|truong|nguoi|neu|ghi|nhan|dat|la|se|bat|dau|thich|chiu|"
    r"cho|thu|hoach|canh|tac|nang|suat|san|luong|khoi|luong|khang|nhiem)\b|[?,;.!()\"”]|$)"
)
_OOD_CULTIVATION_VERB_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(rf"\b(?:ky\s+thuat\s+trong|cach\s+trong|quy\s+trinh\s+trong)\s+([a-z0-9.-]+(?:\s+[a-z0-9.-]+){{0,4}}?){_OOD_PHRASE_STOP_LOOKAHEAD}"),
    re.compile(rf"\b(?:canh\s+tac|bon\s+phan\s+cho)\s+([a-z0-9.-]+(?:\s+[a-z0-9.-]+){{0,4}}?){_OOD_PHRASE_STOP_LOOKAHEAD}"),
    re.compile(rf"\b(?:cay|giong)\s+(?:cay\s+)?([a-z0-9.-]+(?:\s+[a-z0-9.-]+){{0,4}}?){_OOD_PHRASE_STOP_LOOKAHEAD}"),
    re.compile(rf"\btrong\s+([a-z0-9.-]+(?:\s+[a-z0-9.-]+){{0,4}}?){_OOD_PHRASE_STOP_LOOKAHEAD}"),
)
_EXPLICIT_TARGET_RE = re.compile(
    r"\b(?:giống|giong|cây|cay|nấm|nam|hoa|ruộng|ruong|vườn|vuon|vỏ|vo|rừng|rung)\s+(?:cây\s+|cay\s+)?([A-Za-zÀ-ỹĐđ0-9][A-Za-zÀ-ỹĐđ0-9.-]*(?:\s+[A-Za-zÀ-ỹĐđ0-9][A-Za-zÀ-ỹĐđ0-9.-]*){0,6})",
    re.IGNORECASE,
)
_EXPLICIT_CROP_VAR_RE = re.compile(
    r"\b(?:giống|giong|cây|cay)\s+(?:cây\s+|cay\s+)?([A-Za-zÀ-ỹĐđ0-9][A-Za-zÀ-ỹĐđ0-9.-]*(?:\s+[A-Za-zÀ-ỹĐđ0-9][A-Za-zÀ-ỹĐđ0-9.-]*){0,6})",
    re.IGNORECASE,
)
_CAP_TARGET_AFTER_PREP_RE = re.compile(
    r"\b(?:cho|của|trên|về|với|ở|tại)\s+(?:ruộng\s+|vườn\s+|vỏ\s+|cây\s+|giống\s+)?([A-ZÀ-ỸĐ][a-zà-ỹđ]+(?:\s+[A-Za-zÀ-ỹĐđ][a-zà-ỹđA-ZÀ-ỸĐ0-9-]*){1,3})"
)
_TAXONOMY_ORIGIN_CUE_RE = re.compile(
    r"(?:nguồn\s+gốc|xuất\s+xứ|chọn\s+tạo|cơ\s+quan|đơn\s+vị|họ\s+thực\s+vật|danh\s+pháp|tên\s+khoa\s+học|phân\s+loại|thuộc\s+họ|thuộc\s+bộ|thuộc\s+chi)",
    re.IGNORECASE,
)
_QUOTED_ENTITY_RE = re.compile(r'"([^"]{2,60})"|“([^”]{2,60})”')
_STRICT_CODE_RE = re.compile(
    r"\b([A-Z]{2,6}\s\d{1,5}[A-Za-z0-9-]*|[A-Za-z]{2,6}[-]?\d{1,5}[A-Za-z0-9-]*|[A-Za-z]\d{2,5}[A-Za-z0-9-]*)\b"
)
_CHEMICAL_FORMULA_EXCLUSIONS = frozenset({
    "npk",
    "k2o",
    "p2o5",
    "co2",
    "cao",
    "mgo",
    "nacl",
    "nh4",
    "no3",
    "so4",
    "feo",
})
_IGNORE_CODE_UNITS = (
    frozenset(str(x).lower() for x in (_RET_SW.get("ignore_code_units") or ()))
    | _CHEMICAL_FORMULA_EXCLUSIONS
)


def _is_ignored_code_token(code_raw: str) -> bool:
    """Return True if a matched alphanumeric code is a unit or common fertilizer/chemical formula."""
    folded = fold_vi_ascii(code_raw)
    compact = re.sub(r"[-_.\s]+", "", folded)
    if len(compact) < 3 or compact in _IGNORE_CODE_UNITS:
        return True
    if re.fullmatch(r"\d+(?:g|kg|cm|mm|m|ha|l|ml)", compact):
        return True
    prefix = re.sub(r"[^a-z]", "", compact)
    if prefix in _IGNORE_CODE_UNITS:
        return True
    lead_m = re.match(r"^[a-z]+", folded)
    lead_alpha = lead_m.group(0) if lead_m else ""
    if lead_alpha in _CHEMICAL_FORMULA_EXCLUSIONS:
        return True
    return any(
        compact.startswith(f) and any(ch.isdigit() for ch in f)
        for f in _CHEMICAL_FORMULA_EXCLUSIONS
    )
_GUIDE_TITLE_PREFIX_RE = re.compile(
    r"^(?:quy trình trồng và chăm sóc(?: cây)?|hướng dẫn kỹ thuật(?: trồng)?(?: cây)?|tài liệu hướng dẫn canh tác(?: cây)?|kỹ thuật trồng(?: và chăm sóc)?(?: cây)?)\s+",
    re.IGNORECASE,
)
_PHASE_HEADING_PATTERNS: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (re.compile(r"chuẩn\s+bị\s+đất|làm\s+đất", re.IGNORECASE), re.compile(r"đất|làm\s+đất|chuẩn\s+bị", re.IGNORECASE)),
    (re.compile(r"thời\s+vụ|gieo\s+trồng|lịch\s+thời\s+vụ", re.IGNORECASE), re.compile(r"thời\s+vụ|gieo|xuống\s+giống", re.IGNORECASE)),
    (re.compile(r"mật\s+độ|khoảng\s+cách", re.IGNORECASE), re.compile(r"mật\s+độ|khoảng\s+cách|hố\s+trồng", re.IGNORECASE)),
    (re.compile(r"bón\s+phân|dinh\s+dưỡng", re.IGNORECASE), re.compile(r"bón\s+phân|phân\s+bón|chăm\s+sóc", re.IGNORECASE)),
    (re.compile(r"tưới\s+tiêu|tưới\s+nước", re.IGNORECASE), re.compile(r"tưới|nước", re.IGNORECASE)),
    (re.compile(r"thu\s+hoạch|bảo\s+quản", re.IGNORECASE), re.compile(r"thu\s+hoạch|bảo\s+quản", re.IGNORECASE)),
)
_ACCENTED_OOD_STOPS = frozenset(str(x) for x in (_RET_SW.get("accented_ood_stops") or ()))
_ACCENTED_OOD_STOP_BIGRAMS = frozenset(
    (str(pair[0]), str(pair[1]))
    for pair in (_RET_SW.get("accented_ood_stop_bigrams") or ())
    if isinstance(pair, list) and len(pair) == 2
)
_PROPER_NOUN_NEVER_KEEP = frozenset(str(x) for x in (_RET_SW.get("proper_noun_never_keep") or ()))
_PAREN_TEXT_RE = re.compile(r"\(([^()]+)\)")
_VI_ACCENT_CHAR_RE = re.compile(r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", re.IGNORECASE)
_LEADING_CROP_PREFIX_RE = re.compile(r"^(?:cây|cay|giống|giong|bệnh|benh|sâu|sau)\s+")
_CONTENT_STOP_ASCII = frozenset(str(x) for x in (_RET_SW.get("content_stop_ascii") or ()))


def _is_global_multi_page_query(query: str, *, embed_fn: Any = None) -> bool:
    from wikicrop_kg.graph.graphrag_query import classify_query_mode

    if classify_query_mode(query, embed_fn=embed_fn) == "global":
        return True
    intents = set(classify_query_intents_semantic(query, embed_fn=embed_fn))
    if {"local_detail", "specific_local"} & intents:
        return False
    return bool({"global_multi_page", "broad_overview"} & intents)


def _norm_entity(raw: dict[str, Any]) -> dict[str, Any]:
    key = str(raw.get("entity_key") or raw.get("key") or "").strip()
    label = str(raw.get("sub_label") or raw.get("label") or "").strip()
    ten = str(raw.get("ten") or raw.get("name") or "").strip()
    raw_aliases = raw.get("aliases")
    if raw_aliases is None:
        raw_aliases = raw.get("cach_goi")
    aliases = [str(a).strip() for a in (raw_aliases or []) if str(a or "").strip()]
    return {
        **raw,
        "entity_key": key,
        "key": key,
        "sub_label": label,
        "label": label,
        "ten": ten,
        "aliases": aliases,
    }


def _norm_rel(raw: dict[str, Any]) -> dict[str, Any]:
    src = str(raw.get("src_key") or raw.get("src") or "").strip()
    dst = str(raw.get("dst_key") or raw.get("dst") or "").strip()
    rel_type = str(raw.get("rel_type") or raw.get("type") or "LIEN_QUAN_DEN").strip()
    quote = str(raw.get("quote") or (raw.get("props") or {}).get("quote") or "").strip()
    weight = float(raw.get("weight", 1.0) or 1.0)
    return {
        **raw,
        "src_key": src,
        "dst_key": dst,
        "src": src,
        "dst": dst,
        "rel_type": rel_type,
        "quote": quote,
        "weight": weight,
    }


def _raw_val_contains_unit(raw_val: str, unit: str) -> bool:
    """Return True when raw_val already includes/ends with unit (case/diacritic-normalized)."""
    if not raw_val or not unit:
        return False
    for fn in (norm_vi_key, fold_vi_ascii):
        rv = re.sub(r"\s+", " ", fn(raw_val)).strip()
        un = re.sub(r"\s+", " ", fn(unit)).strip()
        if not un:
            continue
        if rv == un or rv.endswith(f" {un}"):
            return True
        if rv.endswith(un) and (len(rv) == len(un) or not rv[-len(un) - 1].isalpha()):
            return True
        if re.search(rf"(?:^|[\d\s\-–,/()]){re.escape(un)}(?:$|[\s,;.)/])", rv):
            return True
    return False


def _render_fact_summary(fact: dict[str, Any], entity_by_key: dict[str, dict[str, Any]]) -> str:
    """Tổng hợp chuỗi mô tả chuẩn cho cả QuanSatTinhTrang, HuongDanDacTri và BuocCanhTac (schema v6.0)."""
    ftype = str(fact.get("fact_type") or "").strip()
    existing_summary = str(fact.get("summary") or fact.get("text") or "").strip()
    subj_key = str(fact.get("subject_key") or "").strip()
    subj_name = (
        str(fact.get("subject_name") or "").strip()
        or entity_by_key.get(subj_key, {}).get("ten", "")
    )

    if ftype == "QuanSatTinhTrang":
        if existing_summary:
            return existing_summary
        trait = str(fact.get("trait_name") or fact.get("attribute_canonical") or "").strip()
        raw_val = str(fact.get("raw_value") or "").strip()
        unit = str(fact.get("unit_raw") or "").strip()
        if not raw_val and fact.get("gia_tri_min") is not None:
            vmin = fact.get("gia_tri_min")
            vmax = fact.get("gia_tri_max")
            raw_val = f"{vmin}-{vmax}" if vmax is not None and vmax != vmin else str(vmin)
        if raw_val:
            val_txt = (
                raw_val
                if (not unit or _raw_val_contains_unit(raw_val, unit))
                else f"{raw_val} {unit}".strip()
            )
        else:
            val_txt = ""
        if trait and val_txt:
            body = f"{trait}: {val_txt}"
        elif trait:
            body = trait
        elif val_txt:
            body = val_txt
        else:
            body = str(fact.get("quote") or "").strip()
        ctx_bits = [
            str(fact.get("qualifier_context") or "").strip(),
            str(fact.get("stage_name") or "").strip(),
            str(fact.get("season") or "").strip(),
        ]
        ctx_unique = [b for i, b in enumerate(ctx_bits) if b and b not in ctx_bits[:i] and b.lower() not in body.lower()]
        if ctx_unique:
            body = f"{body} ({', '.join(ctx_unique)})" if body else ", ".join(ctx_unique)
        if subj_name and body:
            return f"{subj_name} — {body}"
        return body or subj_name

    if ftype == "HuongDanDacTri":
        pest_names = [
            entity_by_key.get(str(k), {}).get("ten", str(k))
            for k in (fact.get("target_pest_keys") or [])
            if k
        ]
        mat_names = [str(m).strip() for m in (fact.get("materials") or []) if str(m or "").strip()]
        if not mat_names:
            for k in list(fact.get("active_ingredient_keys") or []) + list(fact.get("product_keys") or []):
                nm = entity_by_key.get(str(k), {}).get("ten", "")
                if nm and nm not in mat_names:
                    mat_names.append(nm)
        dosage = str(fact.get("dosage_text") or "").strip()
        timing = str(fact.get("timing_text") or "").strip()
        parts: list[str] = []
        if subj_name:
            parts.append(subj_name)
        if mat_names:
            parts.append(f"dùng {', '.join(mat_names)}")
        if pest_names:
            parts.append(f"trị {', '.join(pest_names)}")
        if existing_summary and existing_summary.lower() not in {" ".join(parts).lower()}:
            parts.append(existing_summary)
        elif dosage:
            parts.append(dosage)
        if timing and timing.lower() not in existing_summary.lower():
            parts.append(timing)
        return " — ".join(parts) if parts else str(fact.get("quote") or "").strip()

    if existing_summary:
        if subj_name and subj_name.lower() not in existing_summary.lower():
            return f"{subj_name} — {existing_summary}"
        return existing_summary
    return str(fact.get("quote") or "").strip()


def _fmt_num_compact(val: Any) -> str:
    try:
        fv = float(val)
        return str(int(fv)) if fv.is_integer() else f"{fv:g}"
    except (TypeError, ValueError):
        return str(val).strip()


def _fact_text(fact: dict[str, Any], entity_by_key: dict[str, dict[str, Any]]) -> str:
    parts: list[str] = []
    summary = _render_fact_summary(fact, entity_by_key)
    if summary:
        parts.append(summary)
    for field in (
        "subject_name",
        "trait_name",
        "attribute_canonical",
        "raw_value",
        "unit_raw",
        "dosage_text",
        "timing_text",
        "quote",
    ):
        val = str(fact.get(field) or "").strip()
        if val and val not in parts:
            parts.append(val)
    cunit = str(fact.get("canonical_unit") or "").strip()
    cmin = fact.get("canonical_value_min")
    cmax = fact.get("canonical_value_max")
    if cunit and (cmin is not None or cmax is not None):
        if cmin is not None and cmax is not None and cmin != cmax:
            canon_txt = f"{_fmt_num_compact(cmin)}-{_fmt_num_compact(cmax)} {cunit}"
        else:
            canon_txt = f"{_fmt_num_compact(cmin if cmin is not None else cmax)} {cunit}"
        if canon_txt not in parts:
            parts.append(canon_txt)
    subj = str(fact.get("subject_key") or "")
    if subj in entity_by_key:
        parts.append(entity_by_key[subj]["ten"])
    for k in (
        list(fact.get("target_pest_keys") or [])
        + list(fact.get("active_ingredient_keys") or [])
        + list(fact.get("product_keys") or [])
    ):
        if k in entity_by_key:
            parts.append(entity_by_key[k]["ten"])
    for mat in list(fact.get("materials") or []) + list(fact.get("banned_materials") or []):
        if mat:
            parts.append(str(mat))
    for ev in fact.get("evidence") or []:
        if isinstance(ev, dict) and ev.get("quote"):
            parts.append(str(ev["quote"]))
    return " ".join(parts).strip()


def _unit_text(unit: dict[str, Any]) -> str:
    return str(unit.get("clean_text") or unit.get("text") or unit.get("noi_dung") or "").strip()


def score_and_rerank_candidates(
    query: str,
    units: Sequence[dict[str, Any]] | None = None,
    facts: Sequence[dict[str, Any]] | None = None,
    *,
    reranker: LocalCrossEncoderReranker | None = None,
    entity_by_key: dict[str, dict[str, Any]] | None = None,
    ppr_scores: dict[str, float] | None = None,
    query_vec: np.ndarray | Sequence[float] | None = None,
    unit_embeddings: np.ndarray | None = None,
    unit_emb_row_by_id: dict[str, int] | None = None,
    dense_tau_lo: float = 0.80,
    top_k: int | None = None,
    top_k_units: int | None = None,
    top_k_facts: int | None = None,
    rrf_k: float = 60.0,
) -> dict[str, list[dict[str, Any]]]:
    """Score and rerank candidate text units and facts using BM25+, optional dense/PPR RRF, and cross-encoder."""
    norm_q = (query or "").strip()
    eff_reranker = reranker if reranker is not None else LocalCrossEncoderReranker()
    ent_map = entity_by_key or {}
    ppr_map = ppr_scores or {}

    safe_units = [
        dict(u)
        for u in (units or ())
        if isinstance(u, dict) and _unit_text(u) and not _is_excluded_unit(u)
    ]
    safe_facts = [
        dict(f)
        for f in (facts or ())
        if isinstance(f, dict) and is_safe_fact(f)
    ]

    out_facts: list[dict[str, Any]] = []
    if safe_facts:
        fact_docs = [
            {
                "id": str(f.get("fact_id") or f"fact_{i}"),
                "idx": i,
                "text": _fact_text(f, ent_map),
            }
            for i, f in enumerate(safe_facts)
        ]
        fact_bm25_scores = VietnameseBM25Plus(fact_docs).score(norm_q)
        fact_ppr_list: list[float] = []
        for f in safe_facts:
            rel_keys = [str(f.get("subject_key") or "")]
            rel_keys.extend(str(x) for x in (f.get("target_pest_keys") or []))
            rel_keys.extend(str(x) for x in (f.get("active_ingredient_keys") or []))
            rel_keys.extend(str(x) for x in (f.get("product_keys") or []))
            p_val = max((float(ppr_map.get(rk, 0.0)) for rk in rel_keys if rk), default=0.0)
            if p_val <= 0.0:
                try:
                    p_val = float(f.get("ppr_score") or f.get("score") or 0.0)
                except (TypeError, ValueError):
                    p_val = 0.0
            fact_ppr_list.append(p_val)
        n_f = len(safe_facts)
        f_bm25_rank = {
            idx: r + 1
            for r, idx in enumerate(sorted(range(n_f), key=lambda i: fact_bm25_scores[i], reverse=True))
        }
        f_ppr_rank = {
            idx: r + 1
            for r, idx in enumerate(sorted(range(n_f), key=lambda i: fact_ppr_list[i], reverse=True))
        }
        f_pool: list[dict[str, Any]] = []
        for i, f in enumerate(safe_facts):
            rrf = 0.0
            if fact_bm25_scores[i] > 0.0:
                rrf += 1.0 / (rrf_k + f_bm25_rank[i])
            if fact_ppr_list[i] > 0.0:
                rrf += 1.0 / (rrf_k + f_ppr_rank[i])
            item = dict(f)
            item["_rerank_text"] = fact_docs[i]["text"]
            item["rrf_score"] = round(rrf, 6)
            item["bm25_score"] = round(float(fact_bm25_scores[i]), 6)
            item["ppr_score"] = round(float(fact_ppr_list[i]), 6)
            f_pool.append(item)
        f_pool.sort(key=lambda d: d["rrf_score"], reverse=True)
        k_f = top_k_facts if top_k_facts is not None else (top_k if top_k is not None else len(f_pool))
        k_f = max(0, int(k_f))
        if k_f > 0:
            reranked_f = eff_reranker.rerank(
                norm_q,
                f_pool[: max(k_f * 2, 20)],
                top_k=k_f,
                text_key="_rerank_text",
            )
            for fc in reranked_f:
                out_f = {k: v for k, v in fc.items() if k != "_rerank_text"}
                rendered_s = _render_fact_summary(out_f, ent_map)
                if rendered_s:
                    out_f["summary"] = rendered_s
                out_facts.append(out_f)

    out_units: list[dict[str, Any]] = []
    if safe_units:
        unit_docs = []
        for i, u in enumerate(safe_units):
            hp = str(u.get("heading_path") or "").strip()
            pt = str(u.get("page_title") or u.get("trang_nguon") or "").strip()
            head_prefix = f"{pt} > {hp}".strip(" >") if (pt and pt.lower() not in hp.lower()) else (hp or pt)
            unit_docs.append({
                "id": str(u.get("unit_id") or u.get("chunk_id") or f"unit_{i}"),
                "idx": i,
                "text": f"{head_prefix}\n{_unit_text(u)}".strip(),
            })
        unit_bm25_scores = VietnameseBM25Plus(unit_docs).score(norm_q)
        n_u = len(safe_units)
        u_bm25_rank = {
            idx: r + 1
            for r, idx in enumerate(sorted(range(n_u), key=lambda i: unit_bm25_scores[i], reverse=True))
        }
        unit_fused = [
            (1.0 / (rrf_k + u_bm25_rank[i]) if unit_bm25_scores[i] > 0.0 else 0.0)
            for i in range(n_u)
        ]

        q_vec_norm: np.ndarray | None = None
        if query_vec is not None:
            raw_v = np.asarray(query_vec, dtype=np.float32)
            vn = float(np.linalg.norm(raw_v))
            if vn > 1e-8:
                q_vec_norm = raw_v / vn

        unit_dense_scores: list[float] = [-1.0] * n_u
        has_dense_signal = False
        if (
            q_vec_norm is not None
            and unit_embeddings is not None
            and unit_emb_row_by_id
            and unit_embeddings.shape[1] == len(q_vec_norm)
        ):
            dense_sims = unit_embeddings @ q_vec_norm
            for i, u in enumerate(safe_units):
                uid = str(u.get("unit_id") or "")
                row_i = unit_emb_row_by_id.get(uid)
                if row_i is not None:
                    unit_dense_scores[i] = float(dense_sims[row_i])
                    has_dense_signal = True
        else:
            for i, u in enumerate(safe_units):
                if u.get("dense_score") is not None or u.get("score") is not None:
                    try:
                        d_val = float(
                            u.get("dense_score") if u.get("dense_score") is not None else u.get("score")
                        )
                        unit_dense_scores[i] = d_val
                        has_dense_signal = True
                    except (TypeError, ValueError):
                        pass

        if has_dense_signal:
            dense_order = sorted(range(n_u), key=lambda i: unit_dense_scores[i], reverse=True)
            dense_rank = {idx: r + 1 for r, idx in enumerate(dense_order)}
            for i in range(n_u):
                if unit_dense_scores[i] >= dense_tau_lo or (unit_embeddings is None and unit_dense_scores[i] > 0.0):
                    unit_fused[i] += 1.0 / (rrf_k + dense_rank[i])

        u_pool: list[dict[str, Any]] = []
        for i, u in enumerate(safe_units):
            item = dict(u)
            item["_rerank_text"] = _unit_text(u)
            item["rrf_score"] = round(float(unit_fused[i]), 6)
            item["bm25_score"] = round(float(unit_bm25_scores[i]), 6)
            if unit_dense_scores[i] >= 0.0:
                item["dense_score"] = round(float(unit_dense_scores[i]), 6)
            u_pool.append(item)
        u_pool.sort(key=lambda d: d["rrf_score"], reverse=True)
        k_u = top_k_units if top_k_units is not None else (top_k if top_k is not None else len(u_pool))
        k_u = max(0, int(k_u))
        if k_u > 0:
            reranked_u = eff_reranker.rerank(
                norm_q,
                u_pool[: max(k_u * 2, 24)],
                top_k=k_u,
                text_key="_rerank_text",
            )
            out_units = [{k: v for k, v in ex.items() if k != "_rerank_text"} for ex in reranked_u]

    return {"units": out_units, "facts": out_facts}


class UnifiedRetrievalEngine:
    """Lõi truy xuất thống nhất cho WikiCrop-KG v6.0 (không cắt trần `1,800` ký tự, hỗ trợ Offline CPU)."""

    def __init__(
        self,
        entities: Sequence[dict[str, Any]] | None = None,
        relationships: Sequence[dict[str, Any]] | None = None,
        facts: Sequence[dict[str, Any]] | None = None,
        text_units: Sequence[dict[str, Any]] | None = None,
        communities: Sequence[dict[str, Any]] | None = None,
        *,
        cross_encoder_model: str | None = None,
        cross_encoder_timeout_s: float = 3.0,
        unit_embeddings: np.ndarray | None = None,
        unit_ids: Sequence[str] | None = None,
        community_embeddings: np.ndarray | None = None,
        community_keys: Sequence[str] | None = None,
        use_dense: bool = True,
        dense_model_name: str = "intfloat/multilingual-e5-small",
        premise_verifier: Any = None,
        ppr_degree_beta: float = 0.25,
        ppr_hub_cap_percentile: float | None = 99.0,
        local_index: Any = None,
        embed_query_fn: Any = None,
        backend_name: str = "local",
    ) -> None:
        self.local_index = local_index
        self.embed_query_fn = embed_query_fn
        self._backend_name = str(backend_name or "local")
        self.premise_verifier = premise_verifier
        self._ppr_degree_beta = max(0.0, float(ppr_degree_beta))
        self._ppr_hub_cap_percentile = ppr_hub_cap_percentile
        self.entities: list[dict[str, Any]] = [
            _norm_entity(e) for e in (entities or []) if isinstance(e, dict)
        ]
        self.entities = [
            e for e in self.entities if e["entity_key"] and e["ten"] and is_safe_entity(e)
        ]
        self.entity_by_key: dict[str, dict[str, Any]] = {e["entity_key"]: e for e in self.entities}

        self.relationships: list[dict[str, Any]] = [
            _norm_rel(r) for r in (relationships or []) if isinstance(r, dict)
        ]
        # V7 fail-closed: loại bỏ cạnh inferred_page_context=true và cạnh source_quarantined=true
        self.relationships = [
            r
            for r in self.relationships
            if r["src_key"] and r["dst_key"] and is_safe_rel(r)
        ]

        # Loại bỏ tuyệt đối các fact bị cách ly nguồn (source_quarantined == True)
        self.facts: list[dict[str, Any]] = [
            dict(f) for f in (facts or []) if isinstance(f, dict) and is_safe_fact(f)
        ]
        # V7 fail-closed: loại main_page / list / variety_list / quarantined / reference / excluded units
        self.text_units: list[dict[str, Any]] = [
            dict(u)
            for u in (text_units or [])
            if isinstance(u, dict) and _unit_text(u) and not _is_excluded_unit(u)
        ]
        self.communities: list[dict[str, Any]] = [
            dict(c) for c in (communities or []) if isinstance(c, dict)
        ]
        self.unit_by_id: dict[str, dict[str, Any]] = {
            str(u.get("unit_id")): u for u in self.text_units if u.get("unit_id")
        }

        self.reranker = LocalCrossEncoderReranker(
            model_name=cross_encoder_model,
            timeout_s=cross_encoder_timeout_s,
        )

        # Adjacency maps for 3-hop Typed Query IR & inheritance
        self._parents_by_key: dict[str, set[str]] = defaultdict(set)
        self._children_by_key: dict[str, set[str]] = defaultdict(set)
        self._pests_by_host: dict[str, set[str]] = defaultdict(set)
        self._remedies_by_pest: dict[str, set[str]] = defaultdict(set)
        self._actives_by_product: dict[str, set[str]] = defaultdict(set)
        self._materials_by_host: dict[str, set[str]] = defaultdict(set)
        self._entity_page_ids: dict[str, set[int]] = defaultdict(set)
        self._entity_page_fact_counts: dict[str, Counter[int]] = defaultdict(Counter)
        self._title_page_ids: dict[str, set[int]] = defaultdict(set)
        self._page_to_unit_idxs: dict[int, list[int]] = defaultdict(list)
        self._ppr_edges: list[tuple[str, str, float, str]] = []
        self._build_graph_indices()
        self._ppr_index = PersonalizedPageRankIndex(
            self._ppr_edges,
            degree_beta=self._ppr_degree_beta,
            hub_cap_percentile=self._ppr_hub_cap_percentile,
            exclude_keys=_MEGA_HUB_KEYS,
        )

        # Dynamic KG agronomic catalog for Dual OOD / False-Premise guard
        self._kg_catalog: dict[str, Any] = self._build_kg_catalog()
        self._surface_entries: list[tuple[str, str, str, bool]] = self._build_surface_entries()
        self._surface_by_tokens: dict[tuple[str, ...], list[tuple[str, str, str, bool]]] = defaultdict(list)
        self._long_surface_entries: list[tuple[str, str, str, bool]] = []
        self._max_surface_tokens: int = 0
        for entry in self._surface_entries:
            toks = tuple(re.findall(r"\w+", entry[2]))
            if not toks:
                continue
            if len(toks) <= 12:
                self._surface_by_tokens[toks].append(entry)
                self._max_surface_tokens = max(self._max_surface_tokens, len(toks))
            else:
                self._long_surface_entries.append(entry)

        # Pure-Python Vietnamese BM25+ indices (include heading_path for unit BM25 to boost 1-hop phase/title matching)
        fact_docs = [
            {"id": str(f.get("fact_id") or f"fact_{i}"), "idx": i, "text": _fact_text(f, self.entity_by_key)}
            for i, f in enumerate(self.facts)
        ]
        unit_docs = []
        for i, u in enumerate(self.text_units):
            hp = str(u.get("heading_path") or "").strip()
            pt = str(u.get("page_title") or "").strip()
            head_prefix = f"{pt} > {hp}".strip(" >") if (pt and pt.lower() not in hp.lower()) else (hp or pt)
            unit_docs.append({
                "id": str(u.get("unit_id") or f"unit_{i}"),
                "idx": i,
                "text": f"{head_prefix}\n{_unit_text(u)}".strip(),
            })
        self._fact_bm25 = VietnameseBM25Plus(fact_docs)
        self._unit_bm25 = VietnameseBM25Plus(unit_docs)

        # Corpus-wide folded & accent-preserving token/text/code sets for dynamic zero-hit OOD detection
        self._corpus_folded_tokens: set[str] = set()
        self._corpus_norm_tokens: set[str] = set()
        self._corpus_codes: set[str] = set()
        folded_chunks: list[str] = []
        norm_chunks: list[str] = []
        for ent in self.entities:
            for nm in [ent["ten"], *ent["aliases"]]:
                fa = fold_vi_ascii(nm)
                toks_f = re.findall(r"[a-z0-9]+", fa)
                if toks_f:
                    self._corpus_folded_tokens.update(toks_f)
                    folded_chunks.append(" ".join(toks_f))
                nm_n = norm_vi_key(nm)
                toks_n = re.findall(r"\w+", nm_n)
                if toks_n:
                    self._corpus_norm_tokens.update(toks_n)
                    norm_chunks.append(" ".join(toks_n))
                for cm in _STRICT_CODE_RE.findall(nm):
                    if not _is_ignored_code_token(cm):
                        self._corpus_codes.add(re.sub(r"[-_.\s]+", "", fold_vi_ascii(cm)))
        for u in self.text_units:
            txt = f"{str(u.get('heading_path') or '').strip()} {_unit_text(u)}".strip()
            fa = fold_vi_ascii(txt)
            toks_f = re.findall(r"[a-z0-9]+", fa)
            if toks_f:
                self._corpus_folded_tokens.update(toks_f)
                folded_chunks.append(" ".join(toks_f))
            nm_n = norm_vi_key(txt)
            toks_n = re.findall(r"\w+", nm_n)
            if toks_n:
                self._corpus_norm_tokens.update(toks_n)
                norm_chunks.append(" ".join(toks_n))
            for cm in _STRICT_CODE_RE.findall(txt):
                if not _is_ignored_code_token(cm):
                    self._corpus_codes.add(re.sub(r"[-_.\s]+", "", fold_vi_ascii(cm)))
        self._corpus_folded_text: str = " | ".join(folded_chunks)
        self._corpus_norm_text: str = " | ".join(norm_chunks)

        # Optional dense E5 embeddings (CPU-only lazy query encoder)
        self._use_dense = bool(use_dense)
        self._dense_model_name = dense_model_name
        self._query_embedder: Any = None
        self._dense_load_attempted = False
        self._embedder_lock = threading.Lock()
        self._unit_emb_mat: np.ndarray | None = None
        self._unit_emb_row_by_id: dict[str, int] = {}
        if unit_embeddings is not None and unit_ids is not None and len(unit_ids) > 0:
            mat = np.asarray(unit_embeddings, dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            self._unit_emb_mat = mat / np.maximum(norms, 1e-8)
            self._unit_emb_row_by_id = {str(uid): i for i, uid in enumerate(unit_ids)}
        self._comm_emb_mat: np.ndarray | None = None
        self._comm_emb_row_by_key: dict[str, int] = {}
        if community_embeddings is not None and community_keys is not None and len(community_keys) > 0:
            cmat = np.asarray(community_embeddings, dtype=np.float32)
            cnorms = np.linalg.norm(cmat, axis=1, keepdims=True)
            self._comm_emb_mat = cmat / np.maximum(cnorms, 1e-8)
            self._comm_emb_row_by_key = {str(ck): i for i, ck in enumerate(community_keys)}

    @classmethod
    def from_local_index(
        cls,
        local_index: Any,
        **kwargs: Any,
    ) -> UnifiedRetrievalEngine:
        """Khởi tạo từ đối tượng LocalGraphRAGIndex (hoặc dict tương thích) và gắn tham chiếu local_index."""
        def _get_field(obj: Any, name: str, default: Any = None) -> Any:
            if isinstance(obj, dict):
                return obj.get(name, default)
            return getattr(obj, name, default)

        entities = kwargs.pop("entities", None)
        if entities is None:
            entities = _get_field(local_index, "entities", ())
        relationships = kwargs.pop("relationships", None)
        if relationships is None:
            relationships = _get_field(local_index, "relationships", ())
        facts = kwargs.pop("facts", None)
        if facts is None:
            facts = _get_field(local_index, "facts", ())
        text_units = kwargs.pop("text_units", None)
        if text_units is None:
            text_units = _get_field(local_index, "text_units", ())
        communities = kwargs.pop("communities", None)
        if communities is None:
            communities = _get_field(local_index, "communities", ())

        unit_embeddings = kwargs.pop("unit_embeddings", None)
        if unit_embeddings is None:
            unit_embeddings = _get_field(local_index, "unit_embeddings", None)
        unit_ids = kwargs.pop("unit_ids", None)
        if unit_ids is None:
            unit_ids = _get_field(local_index, "unit_ids", None)
        community_embeddings = kwargs.pop("community_embeddings", None)
        if community_embeddings is None:
            community_embeddings = _get_field(local_index, "community_embeddings", None)
        community_keys = kwargs.pop("community_keys", None)
        if community_keys is None:
            community_keys = _get_field(local_index, "community_keys", None)

        embed_query_fn = kwargs.pop("embed_query_fn", None)
        if embed_query_fn is None:
            embed_query_fn = _get_field(local_index, "embed_query_fn", None)
        if embed_query_fn is None:
            emb_obj = _get_field(local_index, "embedder", None)
            if emb_obj is not None and callable(getattr(emb_obj, "embed_query", None)):
                embed_query_fn = emb_obj.embed_query
        if embed_query_fn is None:
            def _fallback_embed_query(text: str) -> list[float]:
                vec = self_ref_dim
                toks = fold_vi_ascii(text or "").split()
                if not toks or vec <= 0:
                    return []
                out = np.zeros((vec,), dtype=np.float32)
                for tok in toks:
                    out[hash(tok) % vec] += 1.0
                norm = float(np.linalg.norm(out))
                return (out / norm).tolist() if norm > 0 else out.tolist()

            self_ref_dim = 0
            u_emb_arr = unit_embeddings if isinstance(unit_embeddings, np.ndarray) else None
            if u_emb_arr is not None and u_emb_arr.ndim == 2:
                self_ref_dim = int(u_emb_arr.shape[1])
            elif isinstance(manifest_dim := (_get_field(local_index, "manifest", None) or {}).get("embedding_dim"), int):
                self_ref_dim = manifest_dim
            else:
                self_ref_dim = 8
            embed_query_fn = _fallback_embed_query

        dense_model_name = kwargs.pop(
            "dense_model_name",
            _get_field(local_index, "dense_model_name", None)
            or _get_field(local_index, "embedding_model", None)
            or "intfloat/multilingual-e5-small",
        )
        backend_name = kwargs.pop(
            "backend_name",
            _get_field(local_index, "_backend_name", None)
            or _get_field(local_index, "backend_name", None)
            or "local",
        )
        supported_keys = {
            "cross_encoder_model",
            "cross_encoder_timeout_s",
            "use_dense",
            "premise_verifier",
            "ppr_degree_beta",
            "ppr_hub_cap_percentile",
        }
        init_kwargs = {k: v for k, v in kwargs.items() if k in supported_keys}
        return cls(
            entities=entities,
            relationships=relationships,
            facts=facts,
            text_units=text_units,
            communities=communities,
            unit_embeddings=unit_embeddings,
            unit_ids=unit_ids,
            community_embeddings=community_embeddings,
            community_keys=community_keys,
            dense_model_name=str(dense_model_name),
            local_index=local_index,
            embed_query_fn=embed_query_fn,
            backend_name=str(backend_name),
            **init_kwargs,
        )

    def score_and_rerank_candidates(
        self,
        query: str,
        units: Sequence[dict[str, Any]] | None = None,
        facts: Sequence[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> dict[str, list[dict[str, Any]]]:
        """Delegate to module-level score_and_rerank_candidates with engine defaults."""
        kwargs.setdefault("reranker", self.reranker)
        kwargs.setdefault("entity_by_key", self.entity_by_key)
        kwargs.setdefault("unit_embeddings", self._unit_emb_mat)
        kwargs.setdefault("unit_emb_row_by_id", self._unit_emb_row_by_id)
        if "query_vec" not in kwargs:
            emb_fn = self.embed_query_fn
            if emb_fn is None:
                emb_model = self._get_query_embedder()
                emb_fn = emb_model.embed_query if emb_model is not None else None
            if emb_fn is not None and self._unit_emb_mat is not None:
                kwargs["query_vec"] = emb_fn(query)
        return score_and_rerank_candidates(query, units, facts, **kwargs)

    def _get_query_embedder(self) -> Any:
        if not self._use_dense or self._unit_emb_mat is None:
            return None
        if self._dense_load_attempted:
            return self._query_embedder
        with self._embedder_lock:
            if self._dense_load_attempted:
                return self._query_embedder
            try:
                from wikicrop_kg.graph.embeddings import LocalTransformersEmbedder

                self._query_embedder = LocalTransformersEmbedder(
                    self._dense_model_name,
                    local_files_only=True,
                    device="cpu",
                )
            except (ImportError, OSError, RuntimeError, ValueError, AttributeError):
                self._query_embedder = None
            finally:
                self._dense_load_attempted = True
        return self._query_embedder

    @classmethod
    def from_index_dir(
        cls,
        index_dir: Path | str,
        *,
        cross_encoder_model: str | None = None,
        cross_encoder_timeout_s: float = 3.0,
        use_dense: bool = True,
    ) -> UnifiedRetrievalEngine:
        """Khởi tạo trực tiếp từ thư mục GraphRAG index JSONL + `embeddings.npz` (nếu có)."""
        idx = Path(index_dir)

        def _load_jsonl(name: str) -> list[dict[str, Any]]:
            p = idx / name
            if not p.is_file():
                return []
            with p.open("r", encoding="utf-8") as fh:
                return [json.loads(line) for line in fh if line.strip()]

        u_emb = u_ids = c_emb = c_keys = None
        dense_model = "intfloat/multilingual-e5-small"
        eff_use_dense = bool(use_dense)
        manifest_path = idx / "manifest.json"
        if manifest_path.is_file():
            try:
                from wikicrop_kg.graph.graphrag_index import resolve_manifest_embedding_config

                m_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
                m_backend, m_model, _m_dim = resolve_manifest_embedding_config(m_obj, default_model=dense_model)
                if m_model:
                    dense_model = m_model
                if str(m_backend or "").lower().startswith("hash"):
                    eff_use_dense = False
            except (OSError, json.JSONDecodeError, ValueError):
                pass

        npz_path = idx / "embeddings.npz"
        if eff_use_dense and npz_path.is_file():
            with np.load(npz_path, allow_pickle=False) as data:
                if "unit_embeddings" in data and "unit_ids" in data:
                    u_emb = np.array(data["unit_embeddings"])
                    u_ids = [str(x) for x in data["unit_ids"].tolist()]
                if "community_embeddings" in data and "community_keys" in data:
                    c_emb = np.array(data["community_embeddings"])
                    c_keys = [str(x) for x in data["community_keys"].tolist()]

        entities = _load_jsonl("entities.jsonl")
        relationships = _load_jsonl("relationships.jsonl")
        facts = _load_jsonl("facts.jsonl")
        text_units = _load_jsonl("text_units.jsonl")
        communities = _load_jsonl("communities.jsonl")

        # Hydrate page_title/page_type from pages_meta/pages.jsonl so v6.0 title anchoring matches 100%
        page_title_by_id: dict[int, str] = {}
        page_type_by_id: dict[int, str] = {}
        for meta_cand in (
            idx / "pages_meta.jsonl",
            idx / "pages.jsonl",
            idx.parent / "stage1_v60" / "pages.jsonl",
            idx.parent / "stage1_v60" / "pages_meta.jsonl",
            idx.parent / "stage1" / "pages_meta.jsonl",
        ):
            if not meta_cand.is_file():
                continue
            with meta_cand.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    pm = json.loads(line)
                    pid_pm = pm.get("page_id")
                    if pid_pm is None:
                        continue
                    pid_i = int(pid_pm)
                    t_pm = str(pm.get("title") or pm.get("page_title") or "").strip()
                    if t_pm and pid_i not in page_title_by_id:
                        page_title_by_id[pid_i] = t_pm
                    pt_pm = str(pm.get("page_type") or "").strip()
                    if pt_pm and pid_i not in page_type_by_id:
                        page_type_by_id[pid_i] = pt_pm
            if page_title_by_id:
                break

        if page_title_by_id:
            for u in text_units:
                pid_u = u.get("page_id")
                if pid_u is None:
                    uid_s = str(u.get("unit_id") or "")
                    parts_u = uid_s.split(":")
                    if uid_s.startswith("u:") and len(parts_u) >= 2 and parts_u[1].isdigit():
                        pid_u = int(parts_u[1])
                if pid_u is not None:
                    pid_i = int(pid_u)
                    if not u.get("page_title") and pid_i in page_title_by_id:
                        u["page_title"] = page_title_by_id[pid_i]
                    if not u.get("page_type") and pid_i in page_type_by_id:
                        u["page_type"] = page_type_by_id[pid_i]

            for ent in entities:
                ded_pid = ent.get("dedicated_page_id")
                if ded_pid is None:
                    continue
                ded_t = page_title_by_id.get(int(ded_pid))
                if not ded_t:
                    continue
                raw_al = ent.get("aliases")
                if raw_al is None:
                    raw_al = ent.get("cach_goi")
                al_list = [str(a).strip() for a in (raw_al or []) if str(a or "").strip()]
                al_norms = {norm_vi_key(a) for a in [str(ent.get("ten") or ""), *al_list] if a}
                extra_titles = [ded_t]
                if "/" in ded_t:
                    extra_titles.append(re.sub(r"\s*/\s*", " ", ded_t).strip())
                changed = False
                for et in extra_titles:
                    if et and norm_vi_key(et) not in al_norms:
                        al_list.append(et)
                        al_norms.add(norm_vi_key(et))
                        changed = True
                if changed:
                    ent["aliases"] = al_list
                    if "cach_goi" in ent:
                        ent["cach_goi"] = list(al_list)

        return cls(
            entities=entities,
            relationships=relationships,
            facts=facts,
            text_units=text_units,
            communities=communities,
            cross_encoder_model=cross_encoder_model,
            cross_encoder_timeout_s=cross_encoder_timeout_s,
            unit_embeddings=u_emb,
            unit_ids=u_ids,
            community_embeddings=c_emb,
            community_keys=c_keys,
            use_dense=eff_use_dense,
            dense_model_name=dense_model,
        )

    def _build_graph_indices(self) -> None:
        def _uid_pid(uid: str) -> int | None:
            if uid.startswith("u:"):
                parts = uid.split(":")
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1])
            return None

        page_title_to_pids: dict[str, set[int]] = defaultdict(set)
        for idx_u, u in enumerate(self.text_units):
            pid_u = u.get("page_id")
            if pid_u is None:
                pid_u = _uid_pid(str(u.get("unit_id") or ""))
            if pid_u is not None:
                pid_int = int(pid_u)
                self._page_to_unit_idxs[pid_int].append(idx_u)
                raw_title = str(u.get("page_title") or str(u.get("heading_path") or "").split(">")[0]).strip()
                t_norm = norm_vi_key(raw_title)
                if t_norm:
                    page_title_to_pids[t_norm].add(pid_int)
                    g_norm = _GUIDE_TITLE_PREFIX_RE.sub("", t_norm).strip()
                    if g_norm and g_norm != t_norm:
                        page_title_to_pids[g_norm].add(pid_int)
                    # Register parenthetical base & inner synonym (e.g. "Ngô (bắp)" -> "ngô", "bắp")
                    for cand_t in (t_norm, g_norm):
                        if "(" in cand_t and ")" in cand_t:
                            base_t = re.sub(r"\s*\([^()]*\)\s*", " ", cand_t).strip()
                            base_t = re.sub(r"\s+", " ", base_t)
                            if len(base_t) >= 2:
                                page_title_to_pids[base_t].add(pid_int)
                                base_stripped = _LEADING_CROP_PREFIX_RE.sub("", base_t).strip()
                                if len(base_stripped) >= 2:
                                    page_title_to_pids[base_stripped].add(pid_int)
                            for inner in _PAREN_TEXT_RE.findall(cand_t):
                                inner_n = norm_vi_key(inner)
                                if len(inner_n) >= 2:
                                    page_title_to_pids[inner_n].add(pid_int)
                    t_stripped = _LEADING_CROP_PREFIX_RE.sub("", t_norm).strip()
                    if len(t_stripped) >= 2:
                        page_title_to_pids[t_stripped].add(pid_int)
        for ent in self.entities:
            ek = ent["entity_key"]
            ded_pid = ent.get("dedicated_page_id")
            if ded_pid is not None:
                try:
                    self._title_page_ids[ek].add(int(ded_pid))
                except (TypeError, ValueError):
                    pass
            for nm in [ent["ten"], *ent["aliases"]]:
                nm_n = norm_vi_key(nm)
                if nm_n and nm_n in page_title_to_pids:
                    self._title_page_ids[ek].update(page_title_to_pids[nm_n])
                if nm_n:
                    stripped_nm = _LEADING_CROP_PREFIX_RE.sub("", nm_n).strip()
                    if stripped_nm and stripped_nm in page_title_to_pids:
                        self._title_page_ids[ek].update(page_title_to_pids[stripped_nm])

        for rel in self.relationships:
            src, dst, rtype, w = rel["src_key"], rel["dst_key"], rel["rel_type"], rel["weight"]
            if rel.get("inferred_page_context") or src in _MEGA_HUB_KEYS or dst in _MEGA_HUB_KEYS:
                continue
            self._ppr_edges.append((src, dst, w, rtype))
            rel_pid = _uid_pid(str(rel.get("unit_id") or ""))
            if rel_pid is not None:
                src_lbl = self.entity_by_key.get(src, {}).get("sub_label", "")
                dst_lbl = self.entity_by_key.get(dst, {}).get("sub_label", "")
                if src_lbl in _PLANT_LABELS:
                    self._entity_page_ids[src].add(rel_pid)
                if dst_lbl in _PLANT_LABELS and rtype not in {"BAO_GOM", "THUOC_PHAN_LOAI"}:
                    self._entity_page_ids[dst].add(rel_pid)
            if rtype in _PARENT_RELS:
                # In KG schema: crop:lua -[BAO_GOM]-> variety:lua:st25, variety -[THUOC_PHAN_LOAI]-> taxon
                if rtype == "BAO_GOM":
                    self._parents_by_key[dst].add(src)
                    self._children_by_key[src].add(dst)
                else:
                    self._parents_by_key[src].add(dst)
                    self._children_by_key[dst].add(src)
            elif rtype in _PEST_RELS:
                self._pests_by_host[src].add(dst)
            elif rtype in _REMEDY_RELS:
                if rtype == "DAC_TRI_CHO":
                    self._remedies_by_pest[dst].add(src)
                elif rtype == "CHUA_HOAT_CHAT":
                    self._actives_by_product[src].add(dst)
                else:
                    self._materials_by_host[src].add(dst)

        # Chiếu cạnh N-ary từ HuongDanDacTri vào chỉ mục PPR & tra cứu 3-hop + map entity -> page_id
        for fact in self.facts:
            subj = str(fact.get("subject_key") or "").strip()
            f_pid = fact.get("page_id")
            if f_pid is None:
                f_pid = _uid_pid(str(fact.get("unit_id") or ""))
            if subj and f_pid is not None:
                pid_f = int(f_pid)
                self._entity_page_ids[subj].add(pid_f)
                self._entity_page_fact_counts[subj][pid_f] += 1
            pests = [str(k).strip() for k in (fact.get("target_pest_keys") or []) if k]
            acts = [
                str(k).strip()
                for k in list(fact.get("active_ingredient_keys") or []) + list(fact.get("product_keys") or [])
                if k
            ]
            for pk in pests:
                if subj and subj not in _MEGA_HUB_KEYS and pk not in _MEGA_HUB_KEYS:
                    self._pests_by_host[subj].add(pk)
                    self._ppr_edges.append((subj, pk, 0.9, "BI_HAI_BOI"))
                for ak in acts:
                    if pk not in _MEGA_HUB_KEYS and ak not in _MEGA_HUB_KEYS:
                        self._remedies_by_pest[pk].add(ak)
                        self._ppr_edges.append((ak, pk, 1.0, "DAC_TRI_CHO"))
            for ak in acts:
                if subj and subj not in _MEGA_HUB_KEYS and ak not in _MEGA_HUB_KEYS:
                    self._ppr_edges.append((subj, ak, 0.7, "SU_DUNG_VAT_TU"))

    def _build_kg_catalog(self) -> dict[str, Any]:
        crop_surfaces: set[str] = set()
        variety_surfaces: set[str] = set()
        taxon_surfaces: set[str] = set()
        all_ascii: set[str] = set()

        def _add_surface(target: set[str], value: str) -> None:
            s = (value or "").strip()
            if not s:
                return
            sn = norm_vi_key(s)
            sa = re.sub(r"\s+", " ", fold_vi_ascii(s)).strip()
            if sn:
                target.add(sn)
            if sa:
                all_ascii.add(sa)
                # Strip leading "cây"/"giống" so "lua st25" also matches "Lúa ST25"
                stripped = _LEADING_CROP_PREFIX_RE.sub("", sa).strip()
                if stripped:
                    all_ascii.add(stripped)

        for ent in self.entities:
            lbl = ent["sub_label"]
            names = [ent["ten"], *ent["aliases"]]
            if lbl == "CayTrong":
                for nm in names:
                    _add_surface(crop_surfaces, nm)
            elif lbl in _VARIETY_LABELS:
                for nm in names:
                    _add_surface(variety_surfaces, nm)
            elif lbl == "PhanLoaiSinhHoc":
                for nm in names:
                    _add_surface(taxon_surfaces, nm)

        return {
            "known_crop_surfaces": crop_surfaces,
            "known_variety_surfaces": variety_surfaces,
            "known_taxon_surfaces": taxon_surfaces,
            "_known_all_ascii": all_ascii,
        }

    def _build_surface_entries(self) -> list[tuple[str, str, str, bool]]:
        """Danh sách `(entity_key, surface_norm, surface_ascii, is_code)` sắp xếp từ dài tới ngắn."""
        entries: list[tuple[str, str, str, bool]] = []
        seen: set[tuple[str, str]] = set()
        for ent in self.entities:
            ekey = ent["entity_key"]
            for raw_name in [ent["ten"], *ent["aliases"]]:
                s = (raw_name or "").strip()
                if not s:
                    continue
                from wikicrop_kg.graph.entity_linker_v712 import normalize_entity_surface

                sn = norm_vi_key(s)
                sa = normalize_entity_surface(s)
                if not sa:
                    continue
                compact = sa.replace(" ", "")
                is_code = bool(_CODE_TOKEN_RE.fullmatch(compact)) and any(ch.isdigit() for ch in compact)
                if len(sa) < 2:
                    continue
                if sa.isdigit():
                    continue
                if sa in _GENERIC_NOISE_SURFACES:
                    continue
                if len(sa.split()) == 1 and not is_code and (len(sa) <= 2 or sa in _GENERIC_SINGLE_WORD_NOISE):
                    continue
                if (ekey, sa) in seen:
                    continue
                seen.add((ekey, sa))
                entries.append((ekey, sn, sa, is_code))
                for code_match in re.finditer(r"(?<!\w)[a-z]+\s*\d+[a-z0-9]*(?!\w)", sa):
                    code_surface = code_match.group(0)
                    code_compact = code_surface.replace(" ", "")
                    if (ekey, code_compact) not in seen:
                        seen.add((ekey, code_compact))
                        entries.append((ekey, code_compact, code_compact, True))
                    code_spaced = re.sub(r"([a-z]+)(\d+)", r"\1 \2", code_compact)
                    if (ekey, code_spaced) not in seen:
                        seen.add((ekey, code_spaced))
                        entries.append((ekey, code_spaced, code_spaced, True))
                # Also register spaced/compact code variants (OM5451 <-> OM 5451)
                if is_code:
                    sa_sp = re.sub(r"([a-z]+)(\d+)", r"\1 \2", sa)
                    sa_cp = re.sub(r"([a-z]+)\s+(\d+)", r"\1\2", sa)
                    for alt in (sa_sp, sa_cp):
                        if alt != sa and len(alt) >= 2 and (ekey, alt) not in seen:
                            seen.add((ekey, alt))
                            entries.append((ekey, alt, alt, True))
        entries.sort(key=lambda x: (len(x[2].split()), len(x[2])), reverse=True)
        return entries

    def _label_priority(self, ent: dict[str, Any]) -> int:
        lbl = ent["sub_label"]
        if lbl in _VARIETY_LABELS:
            return 6
        if lbl == "CayTrong":
            return 5
        if lbl in _PEST_LABELS:
            return 4
        if lbl in _ACTIVE_LABELS:
            return 3
        if lbl == "PhanLoaiSinhHoc":
            return 2
        return 0

    def link_entities(self, query: str) -> list[dict[str, Any]]:
        """Liên kết thực thể: ưu tiên khớp chính xác/mã giống -> fallback không dấu -> ưu tiên giống hơn cây cha."""
        q_norm = re.sub(r"\s+", " ", norm_vi_key(query or "")).strip()
        q_ascii = re.sub(r"\s+", " ", fold_vi_ascii(query or "")).strip()
        if not q_ascii:
            return []

        q_toks = tuple(re.findall(r"\w+", q_ascii))
        candidates: list[tuple[str, str, str, bool]] = []
        seen_cands: set[tuple[str, str]] = set()
        max_n = min(len(q_toks), self._max_surface_tokens)
        for start in range(len(q_toks)):
            for length in range(1, min(max_n, len(q_toks) - start) + 1):
                hits = self._surface_by_tokens.get(q_toks[start : start + length])
                if not hits:
                    continue
                for entry in hits:
                    ck = (entry[0], entry[2])
                    if ck not in seen_cands:
                        seen_cands.add(ck)
                        candidates.append(entry)
        for entry in self._long_surface_entries:
            ck = (entry[0], entry[2])
            if ck not in seen_cands:
                seen_cands.add(ck)
                candidates.append(entry)

        q_has_accents = bool(_VI_ACCENT_CHAR_RE.search(query or ""))
        q_norm_tokens = re.findall(r"\w+", q_norm)
        q_ascii_tokens = [fold_vi_ascii(t) for t in q_norm_tokens]
        # Mask Vietnamese compound homonyms (nguồn gốc, danh pháp, điều kiện, tiêu chuẩn, lưu ý...)
        from wikicrop_kg.graph.entity_linker_v712 import (
            is_chemical_cao_reference,
            normalize_entity_surface,
        )
        from wikicrop_kg.graph.graphrag_index import mask_vi_compound_homonyms
        from wikicrop_kg.local_ai.vi_input_norm import normalize_vi_tone_placement

        q_norm_ortho = normalize_vi_tone_placement(q_norm)
        chemical_cao_query = is_chemical_cao_reference(query)
        if chemical_cao_query:
            for ent in self.entities:
                if (
                    ent.get("sub_label") == "HoatChatDuongChat"
                    and normalize_entity_surface(str(ent.get("ten") or "")) == "cao"
                ):
                    entry = (
                        str(ent["entity_key"]),
                        norm_vi_key(str(ent["ten"])),
                        normalize_entity_surface(str(ent["ten"])),
                        False,
                    )
                    candidate_key = (entry[0], entry[2])
                    if candidate_key not in seen_cands:
                        seen_cands.add(candidate_key)
                        candidates.append(entry)
        q_norm_masked = mask_vi_compound_homonyms(q_norm_ortho)
        q_ascii_masked = fold_vi_ascii(mask_vi_compound_homonyms(q_norm_ortho))
        if not q_has_accents:
            _hom_pats = (_VI_LEX_ENG.get("compound_homonym_patterns") or ())
            for _hp in _hom_pats:
                try:
                    _hp_ascii = fold_vi_ascii(str(_hp))
                    # "du du" is a valid unaccented crop name (papaya), not a homonym to erase.
                    if _hp_ascii.strip().lower() == "du du" and re.search(r"(?<!\w)du\s+du(?!\w)", q_ascii_masked):
                        continue
                    q_ascii_masked = re.sub(_hp_ascii, lambda m: " " * len(m.group(0)), q_ascii_masked, flags=re.IGNORECASE)
                except re.error:
                    continue
        best_by_key: dict[str, tuple[float, int, str]] = {}
        for ekey, sn, sa, is_code in candidates:
            ent = self.entity_by_key[ekey]
            sn_ortho = normalize_vi_tone_placement(sn) if sn else ""
            is_cao_chemical_entity = (
                ent.get("sub_label") == "HoatChatDuongChat"
                and normalize_entity_surface(str(ent.get("ten") or "")) == "cao"
            )
            use_unmasked_cao_query = is_cao_chemical_entity and chemical_cao_query
            hay_norm = (
                q_norm_ortho
                if use_unmasked_cao_query
                else q_norm_masked if (sn_ortho and " " not in sn_ortho) else q_norm_ortho
            )
            hay_ascii = (
                q_ascii
                if use_unmasked_cao_query
                else q_ascii_masked if (sa and " " not in sa) else q_ascii
            )
            exact_hit = bool(sn_ortho and re.search(rf"(?<!\w){re.escape(sn_ortho)}(?!\w)", hay_norm))
            ascii_hit = bool(re.search(rf"(?<!\w){re.escape(sa)}(?!\w)", hay_ascii))
            if not exact_hit and not ascii_hit:
                # Matching surfaces use a common trademark/cultivar normalization.
                q_surface = normalize_entity_surface(q_ascii)
                s_surface = normalize_entity_surface(sa)
                if not s_surface or not re.search(rf"(?<!\w){re.escape(s_surface)}(?!\w)", q_surface):
                    continue
                ascii_hit = True
            if (
                ent.get("sub_label") == "HoatChatDuongChat"
                and normalize_entity_surface(str(ent.get("ten") or "")) == "cao"
                and re.search(r"(?<!\w)cao(?!\w)", q_ascii, re.IGNORECASE)
                and not chemical_cao_query
            ):
                continue
            word_len = len(sa.split())
            # Chặn khớp nhầm không dấu cho CẢ cụm 1 từ lẫn nhiều từ khi span gốc ĐÃ có dấu tiếng Việt
            # (vd 'Bắc Hà' != 'Bạc hà', 'mè' != 'mô', 'dừa' != 'dưa'; nhưng vẫn cho phép span gõ không dấu 'lua ST25' -> 'Lúa ST25')
            if q_has_accents and not is_code and not exact_hit:
                if word_len == 1:
                    continue
                sa_toks = re.findall(r"\w+", sa)
                span_ok = False
                for pos in range(len(q_ascii_tokens) - len(sa_toks) + 1):
                    if q_ascii_tokens[pos : pos + len(sa_toks)] == sa_toks:
                        matched_orig_span = " ".join(q_norm_tokens[pos : pos + len(sa_toks)])
                        if not _VI_ACCENT_CHAR_RE.search(matched_orig_span):
                            span_ok = True
                            break
                if not span_ok:
                    continue
            score = (
                (2.5 if exact_hit else 1.5)
                + (1.2 if is_code else 0.0)
                + 0.45 * word_len
                + 0.35 * self._label_priority(ent)
            )
            match_type = "exact" if exact_hit else "accent_folded"
            prev = best_by_key.get(ekey)
            if prev is None or score > prev[0]:
                best_by_key[ekey] = (score, word_len, match_type)

        # Variety-over-parent priority: if a variety matched, ensure it stays ahead of its parent species
        for ekey in list(best_by_key):
            ent = self.entity_by_key[ekey]
            if ent["sub_label"] in _VARIETY_LABELS:
                v_score, v_len, v_type = best_by_key[ekey]
                for pkey in self._parents_by_key.get(ekey, ()):
                    if pkey in best_by_key:
                        p_score, p_len, p_type = best_by_key[pkey]
                        if v_score <= p_score:
                            best_by_key[ekey] = (p_score + 0.8, v_len, v_type)
                        best_by_key[pkey] = (min(p_score, v_score - 0.5), p_len, p_type)

        ordered = sorted(best_by_key.items(), key=lambda kv: kv[1][0], reverse=True)
        out: list[dict[str, Any]] = []
        for ekey, (score, _wlen, match_type) in ordered:
            item = dict(self.entity_by_key[ekey])
            item["link_score"] = round(score, 4)
            item["match_type"] = match_type
            out.append(item)
        return post_filter_linked_entities(out, query)

    def _check_unaccented_cultivation_ood(self, query_text: str, linked: list[dict[str, Any]]) -> bool:
        """Kiểm tra cụm đối tượng cây trồng ngoài kho sau động từ canh tác (chỉ áp dụng `trong` trần khi câu KHÔNG dấu)."""
        raw = (query_text or "").strip()
        qa = re.sub(r"\s+", " ", fold_vi_ascii(raw)).strip()
        if not qa:
            return False
        has_accents = bool(_VI_ACCENT_CHAR_RE.search(raw))
        if has_accents:
            # Câu có dấu đã do `_has_zero_hit_named_target` xử lý; tránh bắt nhầm ngữ pháp tiếng Việt
            return False
        known_all_ascii: set[str] = self._kg_catalog.get("_known_all_ascii") or set()
        if not known_all_ascii:
            return False

        linked_plant_ascii = {
            re.sub(r"\s+", " ", fold_vi_ascii(e["ten"])).strip()
            for e in linked
            if e["sub_label"] in _PLANT_LABELS
        }
        linked_plant_ascii |= {
            re.sub(r"\s+", " ", fold_vi_ascii(a)).strip()
            for e in linked
            if e["sub_label"] in _PLANT_LABELS
            for a in e["aliases"]
        }

        def _is_known_phrase(cand: str) -> bool:
            c = _LEADING_CROP_PREFIX_RE.sub("", cand).strip()
            if not c:
                return True
            if c in known_all_ascii or c in linked_plant_ascii:
                return True
            if any(p and len(p) >= 2 and (p in c or c in p) for p in linked_plant_ascii):
                return True
            toks = c.split()
            for span in range(min(4, len(toks)), 0, -1):
                head = " ".join(toks[:span])
                if head in known_all_ascii or head in linked_plant_ascii:
                    return True
                if span >= 2 and any(s.startswith(f"{head} ") for s in known_all_ascii):
                    return True
            return False

        for idx, pat in enumerate(_OOD_CULTIVATION_VERB_PATTERNS):
            is_bare_trong = idx == 3
            if is_bare_trong and has_accents:
                # Câu có dấu: phân biệt rõ 'trong' (giới từ) với 'trồng' (động từ)
                continue
            for m in pat.finditer(qa):
                phrase = m.group(1).strip()
                toks = phrase.split()
                if not toks:
                    continue
                if any(ch.isdigit() for ch in phrase):
                    continue
                if toks[0] in _UNACCENTED_TRONG_GRAMMAR_STOPS:
                    continue
                if is_bare_trong and len(toks) < 2 and toks[0] not in known_all_ascii:
                    continue
                if idx == 2 and len(toks) < 2:
                    continue
                if not _is_known_phrase(phrase):
                    return True
        return False

    def _has_zero_hit_named_target(self, query_text: str, linked: list[dict[str, Any]]) -> bool:
        """Phát hiện mã giống/tên cây cụ thể vắng mặt 0-hit trong cả KG lẫn toàn bộ `text_units` (0 whitelist)."""
        raw = (query_text or "").strip()
        if not raw or not self._corpus_folded_tokens:
            return False

        # 1) Mã giống/mã dòng chữ-số tường minh (RRIV 106, TRS1, TD1...) không tồn tại trong toàn kho
        linked_code_set = {
            re.sub(r"[-_.\s]+", "", fold_vi_ascii(nm))
            for e in linked
            for nm in [e.get("ten") or "", *(e.get("aliases") or [])]
            if nm
        }
        for m in _STRICT_CODE_RE.finditer(raw):
            code_raw = m.group(1)
            compact = re.sub(r"[-_.\s]+", "", fold_vi_ascii(code_raw))
            if _is_ignored_code_token(code_raw):
                continue
            if compact in linked_code_set or any(compact in lc for lc in linked_code_set if len(lc) >= len(compact)):
                continue
            if compact not in self._corpus_codes:
                return True

        # 2) Cụm tường minh sau 'giống'/'cây'/'nấm'/'hoa' có từ/cụm liên tiếp hoàn toàn 0-hit trong toàn kho
        has_accents = bool(_VI_ACCENT_CHAR_RE.search(raw))
        corpus_toks = self._corpus_norm_tokens if has_accents else self._corpus_folded_tokens
        corpus_txt = self._corpus_norm_text if has_accents else self._corpus_folded_text
        linked_plant_surfaces: set[str] = set()
        for e in linked:
            if e["sub_label"] in _PLANT_LABELS:
                for nm in [e["ten"], *e["aliases"]]:
                    sf = " ".join(re.findall(r"\w+", norm_vi_key(nm))) if has_accents else " ".join(re.findall(r"[a-z0-9]+", fold_vi_ascii(nm)))
                    if sf:
                        linked_plant_surfaces.add(sf)

        stop_after = (_UNACCENTED_TRONG_GRAMMAR_STOPS - {"hoa"}) | {
            "cho", "co", "nao", "gi", "la", "o", "tai", "tren", "duoi",
            "nhu", "de", "bi", "thuong", "thich", "chiu", "phat", "sinh",
            "bat", "dau", "can", "nen", "se", "khi", "va", "hay", "hoac",
            "nang", "suat", "san", "luong", "khang", "nhiem", "thu", "hoach",
            "trong", "vung", "mien", "tinh", "vu", "mua", "nam", "ngay", "thang",
            "canh", "tac", "tieu", "bieu", "chinh", "phu", "khac", "tu", "den",
            "nha", "kinh", "bo", "lieu", "tranh", "thoi", "ruot",
        }
        # Run both broad prefix matcher and dedicated crop/variety matcher so 'rừng ... cây Sâm Ngọc Linh' never hides 'cây Sâm Ngọc Linh'
        seen_target_spans: set[tuple[int, int]] = set()
        target_matches = []
        for pat_t in (_EXPLICIT_TARGET_RE, _EXPLICIT_CROP_VAR_RE):
            for mt in pat_t.finditer(raw):
                sp = (mt.start(), mt.end())
                if sp not in seen_target_spans:
                    seen_target_spans.add(sp)
                    target_matches.append(mt)
        for m in target_matches:
            prefix_word = fold_vi_ascii(m.group(0).split()[0])
            phrase = m.group(1).strip()
            raw_words = re.findall(r"\w+", phrase)
            p_norm = norm_vi_key(phrase) if has_accents else fold_vi_ascii(phrase)
            toks = re.findall(r"\w+" if has_accents else r"[a-z0-9]+", p_norm)
            if len(toks) < 2:
                continue
            # Zero-FRR guard: if the phrase carries a strict alphanumeric code confirmed in the corpus (e.g. HQ2000), skip contiguous check
            phrase_codes = [
                re.sub(r"[-_.\s]+", "", fold_vi_ascii(cm))
                for cm in _STRICT_CODE_RE.findall(phrase)
                if not _is_ignored_code_token(cm)
            ]
            if any(pc in self._corpus_codes for pc in phrase_codes):
                continue
            # Cắt dừng tại hư từ/động từ phổ thông đầu tiên (giữ 'là' trong tên riêng 'Chà là' & giữ từ có dấu != từ không dấu)
            trimmed: list[str] = []
            trimmed_raw: list[str] = []
            for idx_t, t in enumerate(toks):
                orig_w = raw_words[idx_t] if idx_t < len(raw_words) else t
                if has_accents:
                    if t == "là" and idx_t == 1 and raw_words and raw_words[0][:1].isupper():
                        trimmed.append(t)
                        trimmed_raw.append(orig_w)
                        continue
                    nxt_t = toks[idx_t + 1] if idx_t + 1 < len(toks) else ""
                    prev_t = toks[idx_t - 1] if idx_t > 0 else ""
                    if (t, nxt_t) in _ACCENTED_OOD_STOP_BIGRAMS or (prev_t, t) in _ACCENTED_OOD_STOP_BIGRAMS:
                        break
                    # Keep capitalized proper-noun tokens intact (e.g. 'Bắc Hà', 'Long Định', 'Vĩnh Linh')
                    is_proper_cap = bool(idx_t >= 1 and orig_w and orig_w[0].isupper() and t not in _PROPER_NOUN_NEVER_KEEP)
                    if is_proper_cap:
                        trimmed.append(t)
                        trimmed_raw.append(orig_w)
                        continue
                    keep_hoa = t == "hoa" and idx_t > 0 and (
                        prev_t == "tam"
                        or (idx_t + 1 < len(raw_words) and raw_words[idx_t + 1][:1].isupper())
                    )
                    if t in _ACCENTED_OOD_STOPS or (t == "hoa" and idx_t > 0 and not keep_hoa):
                        break
                else:
                    if t in stop_after or (t == "hoa" and idx_t > 0):
                        break
                trimmed.append(t)
                trimmed_raw.append(orig_w)
            if len(trimmed) < 2:
                continue
            t0_fold = fold_vi_ascii(trimmed[0])
            if t0_fold in {"thuoc", "cung", "co", "duoc", "la", "cua", "nay", "do", "khac", "nhung", "cac"}:
                continue
            if prefix_word == "hoa" and t0_fold in {"mau", "duc", "cai", "qua", "binh", "hoc", "chat", "tinh", "sinh", "ra", "no"}:
                continue
            if (
                prefix_word == "hoa"
                and not any(ch.isupper() for ch in raw_words[0] if raw_words)
                and f"hoa {trimmed[0]} {trimmed[1]}" not in corpus_txt
                and t0_fold not in {"hong", "lan", "cuc", "ly", "mai", "dao", "sen", "hoi"}
            ):
                continue
            missing_toks = [
                t for t in trimmed
                if len(t) >= (2 if has_accents else 3) and not t.isdigit() and t not in corpus_toks
            ]
            if missing_toks:
                return True
            head2 = f"{trimmed[0]} {trimmed[1]}"
            exact_head2_linked = any(ps == head2 or ps.startswith(f"{head2} ") for ps in linked_plant_surfaces)
            if len(trimmed) >= 3:
                # 1) Check 2-word capitalized proper-noun epithet bigrams (e.g. 'bắc hà', 'long định', 'vĩnh linh')
                for idx_c in range(2, len(trimmed)):
                    prev_orig = trimmed_raw[idx_c - 1]
                    cur_orig = trimmed_raw[idx_c]
                    if prev_orig[:1].isupper() and cur_orig[:1].isupper():
                        epi_bi = f"{trimmed[idx_c - 1]} {trimmed[idx_c]}"
                        if not any(epi_bi in ps for ps in linked_plant_surfaces):
                            bi_pat = rf"\b{re.escape(head2)}(?:\W+\w+){{0,6}}\W+{re.escape(epi_bi)}\b|\b{re.escape(trimmed[0])}(?:\W+\w+){{0,5}}\W+{re.escape(epi_bi)}\b"
                            if not re.search(bi_pat, corpus_txt):
                                return True
                # 2) Check individual capitalized/numeric epithet tokens
                for orig_w, tok_w in zip(trimmed_raw, trimmed, strict=False):
                    tok_f = fold_vi_ascii(tok_w)
                    if orig_w and (orig_w[0].isupper() or orig_w.isdigit()) and tok_w != trimmed[0] and len(tok_w) >= 3 and not tok_w.isdigit():
                        ep_pat = rf"\b{re.escape(head2)}(?:\W+\w+){{0,4}}\W+{re.escape(tok_w)}\b|\b{re.escape(trimmed[0])}(?:\W+\w+){{0,3}}\W+{re.escape(tok_w)}\b"
                        if (
                            not re.search(ep_pat, corpus_txt)
                            and tok_f not in {"do", "xanh", "vang", "trang", "tim", "den", "lon", "nho", "viet", "nam", "bac", "trung", "thai", "nhat", "an"}
                            and not any(tok_w in ps.split() for ps in linked_plant_surfaces)
                        ):
                            return True
            if exact_head2_linked:
                continue
            if head2 not in corpus_txt:
                return True
            if (
                prefix_word == "hoa"
                and t0_fold in {"hong", "lan", "hoi"}
                and f"hoa {trimmed[0]} {trimmed[1]}" not in corpus_txt
            ):
                return True
            if len(trimmed) >= 3 and any(ch.isupper() for ch in raw_words[0] if raw_words):
                head3 = f"{trimmed[0]} {trimmed[1]} {trimmed[2]}"
                t2_fold = fold_vi_ascii(trimmed[2])
                if (
                    head3 not in corpus_txt
                    and t2_fold not in {"do", "xanh", "vang", "trang", "tim", "den", "lon", "nho", "ngot", "chua", "thom", "som", "muon", "tuoi", "kho", "non", "gia", "lun", "cao", "ngan", "dai"}
                    and not any(head3 in ps for ps in linked_plant_surfaces)
                ):
                    return True

        # 3) Khi KHÔNG liên kết được bất kỳ thực thể cây/giống nào: quét cụm danh từ riêng viết hoa 2-4 từ 0-hit
        if not linked_plant_surfaces:
            non_plant_linked = {
                " ".join(re.findall(r"\w+" if has_accents else r"[a-z0-9]+", norm_vi_key(e["ten"]) if has_accents else fold_vi_ascii(e["ten"])))
                for e in linked
            }
            for m in _CAP_TARGET_AFTER_PREP_RE.finditer(raw):
                cand_words = re.findall(r"\w+" if has_accents else r"[a-z0-9]+", norm_vi_key(m.group(1)) if has_accents else fold_vi_ascii(m.group(1)))
                trimmed_c: list[str] = []
                for cw in cand_words:
                    if (cw in _ACCENTED_OOD_STOPS) if has_accents else (cw in stop_after):
                        break
                    trimmed_c.append(cw)
                if len(trimmed_c) < 2:
                    continue
                head2_c = f"{trimmed_c[0]} {trimmed_c[1]}"
                if head2_c in non_plant_linked or any(head2_c in ns for ns in non_plant_linked if len(ns) >= 4):
                    continue
                if head2_c not in corpus_txt:
                    return True
        return False

    def _build_plant_profile_for_verifier(self, linked: list[dict[str, Any]]) -> str:
        from wikicrop_kg.local_ai.premise_verifier import build_plant_profile_text

        enriched: list[dict[str, Any]] = []
        group_names: list[str] = []
        has_bio_info = False
        for ent in linked:
            lbl = str(ent.get("sub_label") or "")
            if lbl not in _PLANT_LABELS and lbl not in {"PhanLoaiSinhHoc", "NhomCay"}:
                continue
            item = dict(ent)
            # Walk up to 4 parent hops to recover CayTrong, NhomCay, and PhanLoaiSinhHoc (họ thực vật)
            visited_p: set[str] = {ent["entity_key"]}
            frontier_p = list(self._parents_by_key.get(ent["entity_key"], ()))
            for _depth in range(4):
                if not frontier_p:
                    break
                nxt_p: list[str] = []
                for pk in frontier_p:
                    if pk in visited_p:
                        continue
                    visited_p.add(pk)
                    pe = self.entity_by_key.get(pk)
                    if not pe:
                        continue
                    plbl = str(pe.get("sub_label") or "")
                    if plbl == "CayTrong" and not item.get("parent_crop_name"):
                        item["parent_crop_name"] = pe["ten"]
                    elif plbl == "NhomCay":
                        group_names.append(pe["ten"])
                        has_bio_info = True
                    elif plbl == "PhanLoaiSinhHoc" and (str(pe.get("rank") or "").lower() == "ho" or pk.startswith("taxon:ho:")) and not item.get("family"):
                        item["family"] = pe["ten"]
                        has_bio_info = True
                    nxt_p.extend(self._parents_by_key.get(pk, ()))
                frontier_p = nxt_p
            enriched.append(item)
        # Tránh xuất bare "{ten} (CayTrong)" khi không có thông tin phân loại/nhóm cây
        if not has_bio_info:
            return "không xác định"
        return build_plant_profile_text(enriched, group_names=group_names)

    def _is_ood_or_false_premise(
        self,
        raw_query: str,
        normalized_query: str,
        linked: list[dict[str, Any]],
        max_bm25: float,
        *,
        embed_fn: Any = None,
        use_premise_verifier: bool = True,
    ) -> tuple[bool, str]:
        """Dual OOD / semantic false-premise check (OOD bằng KG + semantic_router + LocalPremiseVerifier)."""
        candidates = [raw_query]
        if normalized_query and normalized_query.strip() != raw_query.strip():
            candidates.append(normalized_query)

        target_q = normalized_query or raw_query
        sem_intents = set(classify_query_intents_semantic(target_q, embed_fn=embed_fn))
        if sem_intents & {"out_of_domain", "non_agricultural", "off_topic", "ood"}:
            return True, "out_of_domain_semantic"

        # Kiểm tra câu hỏi tổng quát (global) — tránh từ chối oan các câu hỏi toàn kho,
        # nhưng vẫn chặn các câu hỏi nêu đích danh loài/giống ngoài kho (vd "Cây Bạch đậu khấu thuộc họ thực vật nào?")
        is_global_q = _is_global_multi_page_query(target_q, embed_fn=embed_fn)

        for cand in candidates:
            if self._has_zero_hit_named_target(cand, linked):
                return True, "ood_absent_crop"
            if not is_global_q and self._check_unaccented_cultivation_ood(cand, linked):
                return True, "ood_absent_crop"

        # Nếu không liên kết được bất kỳ thực thể nào và BM25 không khớp nội dung
        if not is_global_q and not linked and max_bm25 <= 0.0:
            return True, "no_matching_entities_or_evidence"

        # Kiểm định tiền đề sai sinh học/nông học bằng AI cục bộ (không dùng bảng regex cứng)
        verifier = self.premise_verifier
        if (
            use_premise_verifier
            and verifier is not None
            and callable(getattr(verifier, "verify", None))
            and (not hasattr(verifier, "is_available") or verifier.is_available())
        ):
            plant_profile = self._build_plant_profile_for_verifier(linked)
            res_v = verifier.verify(target_q, plant_profile=plant_profile)
            if res_v.is_false_premise:
                return True, "agronomic_false_premise"

        return False, ""

    def _build_typed_query_ir(
        self,
        query: str,
        linked: list[dict[str, Any]],
        *,
        query_banned: list[str] | None = None,
        embed_fn: Any = None,
    ) -> dict[str, Any]:
        """Xây dựng Typed Query IR: kế thừa species->variety 3-hop và bật slot `HuongDanDacTri`."""
        q_raw = query or ""
        q_intents = classify_query_intents_semantic(q_raw, embed_fn=embed_fn)
        is_pesticide = "pesticide_treatment" in q_intents
        is_pest = "pest_damage" in q_intents
        is_comparison = "comparison" in q_intents
        is_taxonomy = "taxonomy_query" in q_intents

        direct_keys = [e["entity_key"] for e in linked]
        has_plant_link = any(e.get("sub_label") in _PLANT_LABELS for e in linked)
        active_links = [e for e in linked if e.get("sub_label") in _ACTIVE_LABELS]
        if linked:
            if (is_pesticide or query_banned) and active_links and not has_plant_link:
                # Prioritize active ingredient / pesticide product over generic pest when no crop/variety is named
                best_ent = max(
                    active_links,
                    key=lambda e: (1 if e.get("sub_label") == "HoatChatDuongChat" else 0, float(e.get("link_score", 0.0))),
                )
                primary_key = best_ent["entity_key"]
            else:
                best_ent = max(linked, key=lambda e: (self._label_priority(e), float(e.get("link_score", 0.0))))
                primary_key = best_ent["entity_key"]
        else:
            primary_key = None

        inherited_parent_keys: set[str] = set()
        for ekey in direct_keys:
            for pkey in self._parents_by_key.get(ekey, ()):
                inherited_parent_keys.add(pkey)

        host_scope = set(direct_keys) | inherited_parent_keys
        inherited_pest_keys: set[str] = set()
        for hkey in host_scope:
            inherited_pest_keys |= self._pests_by_host.get(hkey, set())
        # Include directly mentioned pests as well
        for e in linked:
            if e["sub_label"] in _PEST_LABELS:
                inherited_pest_keys.add(e["entity_key"])

        remedy_keys: set[str] = set()
        for pk in inherited_pest_keys:
            remedy_keys |= self._remedies_by_pest.get(pk, set())
        # Expand products -> active ingredients (1-hop CHUA_HOAT_CHAT)
        expanded_actives: set[str] = set()
        for rk in remedy_keys:
            expanded_actives |= self._actives_by_product.get(rk, set())
        remedy_keys |= expanded_actives

        return {
            "primary_entity_key": primary_key,
            "direct_entity_keys": direct_keys,
            "inherited_parent_keys": sorted(inherited_parent_keys),
            "inherited_pest_keys": sorted(inherited_pest_keys),
            "remedy_keys": sorted(remedy_keys),
            "is_pesticide_query": is_pesticide,
            "is_pest_query": is_pest,
            "is_comparison_query": is_comparison,
            "is_taxonomy_query": is_taxonomy,
            "reserve_pesticide_slot": is_pesticide or is_pest,
        }

    def _collect_banned_warnings(self, selected_facts: list[dict[str, Any]]) -> list[str]:
        warnings: list[str] = []
        for fact in selected_facts:
            msg = format_banned_bvtv_warning(fact)
            if msg and msg not in warnings:
                warnings.append(msg)
            elif not msg:
                summary = str(fact.get("summary") or "").strip()
                if summary and any(ph in norm_vi_key(summary) for ph in _BANNED_WARN_PHRASES) and summary not in warnings:
                    warnings.append(summary)
        return warnings

    def _fact_matches_ir_remedy(self, fact: dict[str, Any], ir: dict[str, Any]) -> bool:
        if fact.get("fact_type") != "HuongDanDacTri":
            return False
        scope_hosts = set(ir["direct_entity_keys"]) | set(ir["inherited_parent_keys"])
        has_plant_host = any(
            self.entity_by_key.get(hk, {}).get("sub_label") in _PLANT_LABELS
            for hk in scope_hosts
        )
        scope_pests = set(ir["inherited_pest_keys"])
        subj = str(fact.get("subject_key") or "")
        pests = set(fact.get("target_pest_keys") or [])
        if has_plant_host:
            return bool(subj and subj in scope_hosts)
        return bool(pests & scope_pests)

    def _build_ui_subgraph(
        self,
        primary_key: str | None,
        linked: list[dict[str, Any]],
        selected_facts: list[dict[str, Any]],
        selected_rels: list[dict[str, Any]],
        ppr_scores: dict[str, float],
        *,
        max_nodes: int = 36,
    ) -> dict[str, list[dict[str, Any]]]:
        """Xây dựng subgraph UI tập trung vào `primary_entity_key` (0% cạnh treo)."""
        priority_keys: list[str] = []
        seen_p: set[str] = set()

        def _pin(k: str | None) -> None:
            if k and k in self.entity_by_key and k not in seen_p:
                seen_p.add(k)
                priority_keys.append(k)

        _pin(primary_key)
        for e in linked:
            _pin(e["entity_key"])
        for rel in selected_rels:
            _pin(rel["src_key"])
            _pin(rel["dst_key"])
        for fact in selected_facts:
            _pin(str(fact.get("subject_key") or ""))
            for k in (
                list(fact.get("target_pest_keys") or [])
                + list(fact.get("active_ingredient_keys") or [])
                + list(fact.get("product_keys") or [])
            ):
                _pin(str(k))

        node_keys_ordered = priority_keys[:max_nodes]
        node_key_set = set(node_keys_ordered)

        nodes: list[dict[str, Any]] = []
        for k in node_keys_ordered:
            ent = self.entity_by_key[k]
            nodes.append({
                "key": k,
                "label": ent["sub_label"],
                "name": ent["ten"],
                "is_primary": k == primary_key,
                "score": round(float(ppr_scores.get(k, 0.0)), 6),
            })

        edges: list[dict[str, Any]] = []
        seen_edges: set[tuple[str, str, str]] = set()
        for rel in selected_rels:
            s, d, rt = rel["src_key"], rel["dst_key"], rel["rel_type"]
            if s in node_key_set and d in node_key_set and (s, d, rt) not in seen_edges:
                seen_edges.add((s, d, rt))
                edges.append({
                    "src": s,
                    "dst": d,
                    "rel_type": rt,
                    "quote": rel["quote"],
                })
        return {"nodes": nodes, "edges": edges}

    def _resolve_linked_entities(
        self,
        norm_q: str,
        orig_q: str = "",
        *,
        prelinked_entities: Sequence[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        if prelinked_entities is not None:
            resolved: list[dict[str, Any]] = []
            for raw_ent in prelinked_entities:
                if not isinstance(raw_ent, dict):
                    continue
                ne = _norm_entity(raw_ent)
                ek = ne["entity_key"]
                if ek and ek in self.entity_by_key:
                    base = dict(self.entity_by_key[ek])
                    for keep_k in ("link_score", "match_score", "match_type"):
                        if keep_k in ne:
                            base[keep_k] = ne[keep_k]
                    ne = base
                if ne["entity_key"] and ne["ten"] and is_safe_entity(ne):
                    ne.setdefault("link_score", float(ne.get("match_score") or 3.0))
                    ne.setdefault("match_type", "prelinked")
                    resolved.append(ne)
            return post_filter_linked_entities(resolved, norm_q or orig_q)
        linked = self.link_entities(norm_q)
        if not linked and orig_q and orig_q != norm_q:
            linked = self.link_entities(orig_q)
        return linked

    def _run_local_retrieval(
        self,
        query: str,
        *,
        raw_query: str | None = None,
        top_k: int = 10,
        max_context_chars: int | None = None,
        dense_tau_lo: float = 0.80,
        ppr_normalize_mode: str = "raw",
        force_global: bool | None = None,
        use_premise_verifier: bool = True,
        prelinked_entities: Sequence[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Thực thi truy xuất thống nhất: Dual OOD -> Entity Linker -> RRF(BM25+ + PPR) -> Cross-Encoder -> Full Composer."""
        norm_q = (query or "").strip()
        orig_q = (raw_query if raw_query is not None else norm_q).strip()
        k_limit = max(1, int(top_k))

        foreign_refusal = detect_foreign_jurisdiction_legality(orig_q) or detect_foreign_jurisdiction_legality(norm_q)
        if foreign_refusal:
            return {
                "refused": True,
                "refusal_reason": "foreign_jurisdiction_pesticide_law",
                "response_status": ResponseStatus.OUT_OF_DOMAIN.value,
                "query": norm_q,
                "primary_entity_key": None,
                "linked_entities": [],
                "query_ir": {},
                "answer": foreign_refusal,
                "composed_context": "",
                "facts": [],
                "relationships": [],
                "source_excerpts": [],
                "graph": {"nodes": [], "edges": []},
                "banned_warnings": [],
            }

        linked = self._resolve_linked_entities(norm_q, orig_q, prelinked_entities=prelinked_entities)

        fact_bm25_scores = self._fact_bm25.score(norm_q)
        unit_bm25_scores = self._unit_bm25.score(norm_q)
        max_bm25 = max(
            max(fact_bm25_scores, default=0.0),
            max(unit_bm25_scores, default=0.0),
        )

        emb_model = self._get_query_embedder()
        emb_fn = self.embed_query_fn or (emb_model.embed_query if emb_model is not None else None)

        # 0. Detect banned BVTV materials BEFORE OOD gate (F-13: 0-hit banned queries must warn, not refuse)
        query_banned = detect_banned_bvtv_materials(summary=norm_q) or detect_banned_bvtv_materials(summary=orig_q)

        # 1. Dual OOD / false-premise check (chạy trên cả raw unaccented query và normalized query)
        if not query_banned:
            refused, refusal_reason = self._is_ood_or_false_premise(
                orig_q,
                norm_q,
                linked,
                max_bm25,
                embed_fn=emb_fn,
                use_premise_verifier=use_premise_verifier,
            )
        else:
            refused, refusal_reason = False, ""
        if refused:
            _not_found_reasons = {
                "ood_absent_crop",
                "no_matching_entities_or_evidence",
                "unmatched_cultivar_code",
            }
            _ref_status = (
                ResponseStatus.NOT_FOUND.value
                if str(refusal_reason or "") in _not_found_reasons
                else ResponseStatus.OUT_OF_DOMAIN.value
            )
            return {
                "refused": True,
                "refusal_reason": refusal_reason,
                "response_status": _ref_status,
                "query": norm_q,
                "primary_entity_key": None,
                "linked_entities": [],
                "query_ir": {},
                "answer": "Xin lỗi, thông tin bạn hỏi nằm ngoài phạm vi tri thức nông học hiện có hoặc chứa tiền đề chưa được xác thực trong kho dữ liệu WikiCrop-KG.",
                "composed_context": "",
                "facts": [],
                "relationships": [],
                "source_excerpts": [],
                "graph": {"nodes": [], "edges": []},
                "banned_warnings": [],
            }

        # 2. Typed Query IR & 3-hop species->variety inheritance
        ir = self._build_typed_query_ir(norm_q, linked, query_banned=query_banned, embed_fn=emb_fn)
        primary_key = ir["primary_entity_key"]

        # 3. Personalized PageRank (bidirectional multi-hop, NEVER seed mega-hubs like taxon:plantae)
        seeds: dict[str, float] = {}
        for i, ent in enumerate(linked):
            ek = str(ent["entity_key"] or "").strip()
            if not ek or ek in _MEGA_HUB_KEYS:
                continue
            seeds[ek] = 1.0 if i == 0 else max(0.4, 1.0 - 0.15 * i)
        for pk in ir["inherited_parent_keys"]:
            pks = str(pk or "").strip()
            if pks and pks not in _MEGA_HUB_KEYS:
                seeds.setdefault(pks, 0.65)
        for pest_k in ir["inherited_pest_keys"]:
            pes = str(pest_k or "").strip()
            if pes and pes not in _MEGA_HUB_KEYS:
                seeds.setdefault(pes, 0.55)
        intent_mask: dict[str, float] | None = None
        if ir.get("reserve_pesticide_slot"):
            intent_mask = {
                "DAC_TRI_CHO": 1.6,
                "SU_DUNG_VAT_TU": 1.5,
                "CHUA_HOAT_CHAT": 1.4,
                "BI_HAI_BOI": 1.3,
                "BAO_GOM": 1.0,
                "THUOC_PHAN_LOAI": 0.4,
                "*": 0.7,
            }
        ppr_scores = self._ppr_index.score(
            seeds,
            alpha=0.85,
            intent_mask=intent_mask,
            normalize_mode=ppr_normalize_mode,
        )

        # 4. Hybrid RRF (BM25+ + Graph PPR) + Direct Banned BVTV active-ingredient pinning
        query_banned_bases = {
            re.sub(r"\s*\(.*?\)\s*", "", b).strip().lower()
            for b in query_banned
            if b.strip()
        }
        has_crop_or_pest_focus = any(
            e.get("sub_label") in (_PLANT_LABELS | _PEST_LABELS)
            for e in linked
        )
        matched_banned_fact_idxs: set[int] = set()
        if query_banned_bases:
            for idx_b, f_b in enumerate(self.facts):
                b_mats = [str(m).lower() for m in (f_b.get("banned_materials") or [])]
                r_stat = str(f_b.get("regulatory_status") or "").lower()
                if r_stat not in _BANNED_STATUS_VALUES and not b_mats:
                    continue
                hay_b = " ".join([
                    *b_mats,
                    *(str(m).lower() for m in (f_b.get("materials") or [])),
                    str(f_b.get("summary") or "").lower(),
                    str(f_b.get("quote") or "").lower(),
                ])
                if any(base in hay_b for base in query_banned_bases):
                    matched_banned_fact_idxs.add(idx_b)

        n_facts = len(self.facts)
        rrf_k = 60.0
        fact_ppr_scores: list[float] = []
        for fact in self.facts:
            rel_keys = [str(fact.get("subject_key") or "")]
            rel_keys.extend(str(x) for x in (fact.get("target_pest_keys") or []))
            rel_keys.extend(str(x) for x in (fact.get("active_ingredient_keys") or []))
            rel_keys.extend(str(x) for x in (fact.get("product_keys") or []))
            best_p = max((ppr_scores.get(rk, 0.0) for rk in rel_keys if rk), default=0.0)
            fact_ppr_scores.append(best_p)

        bm25_order = sorted(range(n_facts), key=lambda i: fact_bm25_scores[i], reverse=True)
        ppr_order = sorted(range(n_facts), key=lambda i: fact_ppr_scores[i], reverse=True)
        bm25_rank = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}
        ppr_rank = {idx: rank + 1 for rank, idx in enumerate(ppr_order)}

        scope_entity_keys = (
            set(ir["direct_entity_keys"])
            | set(ir["inherited_parent_keys"])
            | set(ir["inherited_pest_keys"])
            | set(ir["remedy_keys"])
        )
        scope_entity_keys -= _MEGA_HUB_KEYS
        # V7 fail-closed: bỏ rank-only RRF floor — chỉ đưa vào RRF những fact có tín hiệu thật
        eligible_fact_idxs = [
            idx
            for idx, fact in enumerate(self.facts)
            if fact_bm25_scores[idx] > 0.0
            or fact_ppr_scores[idx] > 0.0
            or idx in matched_banned_fact_idxs
            or (ir["reserve_pesticide_slot"] and self._fact_matches_ir_remedy(fact, ir))
            or (str(fact.get("subject_key") or "") in scope_entity_keys)
        ]

        fact_candidates: list[dict[str, Any]] = []
        reserved_remedy_ids: set[int] = set()
        for idx in eligible_fact_idxs:
            fact = self.facts[idx]
            is_banned_pin = idx in matched_banned_fact_idxs
            is_remedy_slot = (ir["reserve_pesticide_slot"] and self._fact_matches_ir_remedy(fact, ir)) or is_banned_pin
            if is_remedy_slot:
                reserved_remedy_ids.add(idx)
            rrf = 0.0
            if fact_bm25_scores[idx] > 0.0:
                rrf += 1.0 / (rrf_k + bm25_rank[idx])
            if fact_ppr_scores[idx] > 0.0:
                rrf += 1.0 / (rrf_k + ppr_rank[idx])
            if is_banned_pin:
                rrf += 0.25
            elif is_remedy_slot:
                rrf += 0.05
            item = dict(fact)
            item["_idx"] = idx
            item["text"] = _fact_text(fact, self.entity_by_key)
            item["rrf_score"] = round(rrf, 6)
            item["bm25_score"] = round(fact_bm25_scores[idx], 6)
            item["ppr_score"] = round(fact_ppr_scores[idx], 6)
            fact_candidates.append(item)

        # Pre-select top pool for Cross-Encoder reranking, always retaining reserved HuongDanDacTri slots
        pool_size = max(k_limit * 2, 20)
        fact_candidates.sort(key=lambda d: d["rrf_score"], reverse=True)
        pool = fact_candidates[:pool_size]
        pool_idxs = {d["_idx"] for d in pool}
        extra_remedy_cap = max(k_limit, 12)
        extra_remedy_added = 0
        for fc in fact_candidates:
            if fc["_idx"] in reserved_remedy_ids and fc["_idx"] not in pool_idxs:
                pool.append(fc)
                pool_idxs.add(fc["_idx"])
                extra_remedy_added += 1
                if extra_remedy_added >= extra_remedy_cap:
                    break

        reranked_facts = self.reranker.rerank(norm_q, pool, top_k=len(pool), text_key="text")
        selected_facts: list[dict[str, Any]] = []
        seen_fidxs: set[int] = set()
        # Pin direct banned-BVTV matches first (especially when asking about a banned active ingredient directly)
        for fc in reranked_facts:
            if fc["_idx"] in matched_banned_fact_idxs and len(selected_facts) < k_limit:
                selected_facts.append(fc)
                seen_fidxs.add(fc["_idx"])
        # Pin reserved HuongDanDacTri slots so descriptive long facts never crowd them out
        if not (matched_banned_fact_idxs and not has_crop_or_pest_focus):
            for fc in reranked_facts:
                if fc["_idx"] in reserved_remedy_ids and fc["_idx"] not in seen_fidxs and len(selected_facts) < k_limit:
                    selected_facts.append(fc)
                    seen_fidxs.add(fc["_idx"])
            for fc in reranked_facts:
                if len(selected_facts) >= k_limit:
                    break
                if fc["_idx"] not in seen_fidxs:
                    selected_facts.append(fc)
                    seen_fidxs.add(fc["_idx"])

        # Clean internal helper keys from output facts & attach rendered summary for v6.0 schema
        clean_facts = []
        for fc in selected_facts:
            out_f = {k: v for k, v in fc.items() if k not in {"_idx", "text"}}
            rendered_s = _render_fact_summary(out_f, self.entity_by_key)
            if rendered_s:
                out_f["summary"] = rendered_s
            clean_facts.append(out_f)

        is_legality_q = is_chemical_legality_query(norm_q) or is_chemical_legality_query(orig_q)
        raw_clean_facts = list(clean_facts)
        clean_facts, suppressed_banned = sanitize_facts_for_query(
            clean_facts,
            pre_query_banned=query_banned,
            is_legality_query=is_legality_q,
        )
        # Ruling 4: When query explicitly asks for pest treatment/remedy and 100% of retrieved HuongDanDacTri
        # facts in the KG are banned/withdrawn (zero permitted remedies exist), retain those banned historical
        # records so mandatory [Cảnh báo pháp lý: ...] warnings are surfaced instead of silent omission.
        if (
            reserved_remedy_ids
            and any(f.get("fact_type") == "HuongDanDacTri" for f in raw_clean_facts)
            and not any(f.get("fact_type") == "HuongDanDacTri" for f in clean_facts)
        ):
            banned_remedies = [
                f for f in raw_clean_facts
                if f.get("fact_type") == "HuongDanDacTri"
            ]
            clean_facts = [*banned_remedies, *clean_facts]

        # 5. Select relevant relationships (preserving 3-hop species->variety->pest<-active_ingredient chain)
        scope_nodes = (
            set(ir["direct_entity_keys"])
            | set(ir["inherited_parent_keys"])
            | set(ir["inherited_pest_keys"])
            | set(ir["remedy_keys"])
        )
        scored_rels: list[tuple[float, dict[str, Any]]] = []
        for rel in self.relationships:
            s, d = rel["src_key"], rel["dst_key"]
            in_scope = int(s in scope_nodes) + int(d in scope_nodes)
            if in_scope == 0 and scope_nodes:
                continue
            r_score = in_scope * 1.0 + ppr_scores.get(s, 0.0) + ppr_scores.get(d, 0.0)
            scored_rels.append((r_score, rel))
        scored_rels.sort(key=lambda pair: pair[0], reverse=True)
        selected_rels = [r for _sc, r in scored_rels[: max(k_limit * 2, 16)]]

        # 6. Select & rerank source excerpts with BM25+ + Dense E5 RRF + Community retrieval (NO character truncation!)
        q_vec: np.ndarray | None = None
        is_global_q = bool(force_global) if force_global is not None else _is_global_multi_page_query(norm_q, embed_fn=emb_fn)
        if emb_fn is not None:
            raw_v = np.asarray(emb_fn(norm_q), dtype=np.float32)
            vn = float(np.linalg.norm(raw_v))
            if vn > 1e-8:
                q_vec = raw_v / vn

        unit_dense_scores: list[float] = [-1.0] * len(self.text_units)
        bm25_u_order = sorted(range(len(self.text_units)), key=lambda i: unit_bm25_scores[i], reverse=True)
        bm25_u_rank = {idx: r + 1 for r, idx in enumerate(bm25_u_order)}
        # Always normalize unit BM25 scores into RRF scale so boosts remain calibrated when dense is off
        unit_fused_scores = [
            (1.0 / (60.0 + bm25_u_rank[i]) if unit_bm25_scores[i] > 0.0 else 0.0)
            for i in range(len(self.text_units))
        ]
        if (
            q_vec is not None
            and self._unit_emb_mat is not None
            and self._unit_emb_row_by_id
            and self._unit_emb_mat.shape[1] == len(q_vec)
        ):
            dense_sims = self._unit_emb_mat @ q_vec
            dense_pairs = []
            for idx, u in enumerate(self.text_units):
                uid = str(u.get("unit_id") or "")
                row_i = self._unit_emb_row_by_id.get(uid)
                d_val = float(dense_sims[row_i]) if row_i is not None else -1.0
                unit_dense_scores[idx] = d_val
                dense_pairs.append((d_val, idx))
            dense_pairs.sort(key=lambda x: x[0], reverse=True)
            dense_u_rank = {idx: r + 1 for r, (_sc, idx) in enumerate(dense_pairs)}
            unit_fused_scores = [
                unit_fused_scores[i]
                + (1.0 / (60.0 + dense_u_rank[i]) if unit_dense_scores[i] >= dense_tau_lo else 0.0)
                for i in range(len(self.text_units))
            ]

        referenced_uids: set[str] = set()
        for f in selected_facts:
            for ev in f.get("evidence") or []:
                if isinstance(ev, dict) and ev.get("unit_id"):
                    referenced_uids.add(str(ev["unit_id"]))
        for r in selected_rels:
            r_uid = str(r.get("unit_id") or "").strip()
            if r_uid:
                referenced_uids.add(r_uid)

        # Primary-Entity Exact Title-Page Anchoring & Secondary-Plant Page Anchoring (nâng recall 1-hop & 2/3-hop)
        exact_title_pids: set[int] = set(self._title_page_ids.get(primary_key, set())) if primary_key else set()
        mention_primary_pids: set[int] = set(self._entity_page_ids.get(primary_key, set())) if primary_key else set()
        # Quoted entity exact anchoring: e.g. "Dưa hấu Hắc Mỹ Nhân", "Lúa", "Mía", "Bưởi da xanh"
        for qa, qb in _QUOTED_ENTITY_RE.findall(norm_q):
            q_ent_norm = norm_vi_key(qa or qb)
            if not q_ent_norm:
                continue
            for ent in linked:
                names_n = {norm_vi_key(ent["ten"])} | {norm_vi_key(a) for a in ent.get("aliases") or []}
                if q_ent_norm in names_n:
                    exact_title_pids.update(self._title_page_ids.get(ent["entity_key"], set()))
                    mention_primary_pids.update(self._entity_page_ids.get(ent["entity_key"], set()))
            for u in self.text_units:
                raw_t = str(u.get("page_title") or str(u.get("heading_path") or "").split(">")[0]).strip()
                hp = norm_vi_key(raw_t)
                g_hp = _GUIDE_TITLE_PREFIX_RE.sub("", hp).strip()
                if (hp == q_ent_norm or g_hp == q_ent_norm) and u.get("page_id") is not None:
                    exact_title_pids.add(int(u["page_id"]))

        if exact_title_pids:
            primary_page_ids: set[int] = set(exact_title_pids)
            secondary_page_ids: set[int] = mention_primary_pids - primary_page_ids
        else:
            primary_page_ids = set(mention_primary_pids)
            secondary_page_ids = set()

        linked_plants = [e["entity_key"] for e in linked if e.get("sub_label") in _PLANT_LABELS]
        for ek in linked_plants[:3]:
            if ek != primary_key:
                secondary_page_ids.update(self._title_page_ids.get(ek, set()))
                secondary_page_ids.update(self._entity_page_ids.get(ek, set()))
        for pk in ir.get("inherited_parent_keys") or []:
            secondary_page_ids.update(self._title_page_ids.get(str(pk), set()))
            secondary_page_ids.update(self._entity_page_ids.get(str(pk), set()))
        secondary_page_ids -= primary_page_ids

        # Nếu primary_key chưa có page riêng từ facts/rels/title, dò nhanh heading_path
        if not primary_page_ids and primary_key and primary_key in self.entity_by_key:
            p_ent = self.entity_by_key[primary_key]
            p_norm = norm_vi_key(p_ent.get("ten") or "")
            if len(p_norm) >= 3:
                for u in self.text_units:
                    if p_norm in norm_vi_key(str(u.get("heading_path") or "")):
                        pid_h = u.get("page_id")
                        if pid_h is not None:
                            primary_page_ids.add(int(pid_h))
                        else:
                            referenced_uids.add(str(u.get("unit_id") or ""))
                        if len(primary_page_ids) >= 2:
                            break

        # 1-hop taxonomy/origin/breeding exact head-chunk anchoring (rank by dedicated title page & fact count)
        wants_head_units = bool(_TAXONOMY_ORIGIN_CUE_RE.search(norm_q))
        pinned_head_uids: list[str] = []
        if not is_global_q and wants_head_units and primary_page_ids:
            p_fcounts = self._entity_page_fact_counts.get(primary_key, Counter()) if primary_key else Counter()
            ranked_pids = sorted(
                primary_page_ids,
                key=lambda pid: (pid in exact_title_pids, int(p_fcounts.get(pid, 0)), -pid),
                reverse=True,
            )
            for pid in ranked_pids[:3]:
                for ord_i in ("0000", "0001", "0002"):
                    cand_uid = f"u:{pid}:{ord_i}"
                    if cand_uid in self.unit_by_id:
                        pinned_head_uids.append(cand_uid)
                        referenced_uids.add(cand_uid)

        active_phase_heading_pats = [h_pat for q_pat, h_pat in _PHASE_HEADING_PATTERNS if q_pat.search(norm_q)]
        primary_unit_idxs: set[int] = set()
        for pid in primary_page_ids:
            primary_unit_idxs.update(self._page_to_unit_idxs.get(pid, ()))
        secondary_unit_idxs: set[int] = set()
        for pid in secondary_page_ids:
            secondary_unit_idxs.update(self._page_to_unit_idxs.get(pid, ()))

        # Cộng trọng số RRF cho đoạn văn nằm trên đúng trang tiêu đề / pha canh tác / rels
        if not is_global_q:
            rel_uid_set = {str(r.get("unit_id") or "") for r in selected_rels if r.get("unit_id")}
            pinned_set = set(pinned_head_uids)
            for i in range(len(self.text_units)):
                boost = 0.0
                in_primary = i in primary_unit_idxs
                in_secondary = i in secondary_unit_idxs
                if in_primary:
                    boost += 0.045
                elif in_secondary:
                    boost += 0.012
                uid_i = str(self.text_units[i].get("unit_id") or "")
                if uid_i in rel_uid_set:
                    boost += 0.015
                if uid_i in pinned_set:
                    boost += 0.05
                if active_phase_heading_pats and (in_primary or in_secondary):
                    hp_i = str(self.text_units[i].get("heading_path") or "")
                    if any(hp_pat.search(hp_i) for hp_pat in active_phase_heading_pats):
                        boost += 0.04
                if boost > 0.0:
                    unit_fused_scores[i] = float(unit_fused_scores[i]) + boost

        selected_communities: list[dict[str, Any]] = []
        comm_member_pages: set[int] = set()
        stratified_global_uids: list[str] = []
        if is_global_q:
            # Scoped Multi-Page Global Retrieval: khi câu hỏi global nhắc tới một cây trồng/họ thực vật cụ thể,
            # duyệt 1-2 hop con cháu (CayTrong -> GiongCay, PhanLoaiSinhHoc -> CayTrong -> GiongCay) và chọn đại diện từng trang.
            scope_roots: set[str] = set()
            quoted_norms = {norm_vi_key(qa or qb) for qa, qb in _QUOTED_ENTITY_RE.findall(norm_q) if (qa or qb).strip()}
            for ent in linked:
                lbl_e = ent.get("sub_label") or ""
                if lbl_e in {"CayTrong", "PhanLoaiSinhHoc", "GiongCay"}:
                    ent_n = norm_vi_key(ent.get("ten") or "")
                    if quoted_norms:
                        names_n = {ent_n} | {norm_vi_key(a) for a in ent.get("aliases") or []}
                        if not (names_n & quoted_norms):
                            continue
                    scope_roots.add(ent["entity_key"])
                    # Include same-name CayTrong/GiongCay siblings (e.g. "chuối", "khoai tây")
                    for other in self.entities:
                        if other.get("sub_label") in {"CayTrong", "GiongCay"} and norm_vi_key(other.get("ten") or "") == ent_n:
                            scope_roots.add(other["entity_key"])
            if quoted_norms and not scope_roots:
                # Relaxed token-subset match (e.g. "ngô bắp" -> CayTrong: "Ngô" / alias "bắp")
                for other in self.entities:
                    if other.get("sub_label") not in {"CayTrong", "PhanLoaiSinhHoc", "GiongCay"}:
                        continue
                    names_n = {norm_vi_key(other.get("ten") or "")} | {norm_vi_key(a) for a in other.get("aliases") or []}
                    for qn_item in quoted_norms:
                        q_toks_sub = {t for t in qn_item.split() if len(t) >= 2}
                        if not q_toks_sub:
                            continue
                        if any(
                            nm and len(nm) >= 2 and ({t for t in nm.split() if len(t) >= 2} <= q_toks_sub or q_toks_sub <= {t for t in nm.split() if len(t) >= 2})
                            for nm in names_n
                        ):
                            scope_roots.add(other["entity_key"])
                            break

            scope_pages: set[int] = set()
            if scope_roots:
                has_taxon_root = any(
                    self.entity_by_key.get(sk, {}).get("sub_label") == "PhanLoaiSinhHoc"
                    for sk in scope_roots
                )
                max_depth = 5 if has_taxon_root else 2
                frontier = set(scope_roots)
                visited_scope = set(scope_roots)
                for _depth in range(max_depth):
                    nxt_f: set[str] = set()
                    for node_k in frontier:
                        for ch_k in self._children_by_key.get(node_k, ()):
                            if ch_k not in visited_scope:
                                visited_scope.add(ch_k)
                                nxt_f.add(ch_k)
                    if not nxt_f:
                        break
                    frontier = nxt_f

                # Boost facts whose subject belongs to the scoped crop/family ranked by BM25 + page diversity
                if visited_scope:
                    scope_fact_bonus: set[str] = {str(fc.get("fact_id") or "") for fc in clean_facts}
                    scored_extra: list[tuple[float, int, dict[str, Any]]] = []
                    for f_idx, fc in enumerate(self.facts):
                        sk_f = str(fc.get("subject_key") or "")
                        fid_f = str(fc.get("fact_id") or "")
                        if sk_f in visited_scope and fid_f not in scope_fact_bonus:
                            raw_pid_f = fc.get("page_id")
                            if raw_pid_f is None:
                                u_parts_f = str(fc.get("unit_id") or "").split(":")
                                raw_pid_f = int(u_parts_f[1]) if len(u_parts_f) >= 2 and u_parts_f[1].isdigit() else -1
                            pid_f = int(raw_pid_f)
                            b_sc = float(fact_bm25_scores[f_idx]) if f_idx < len(fact_bm25_scores) else 0.0
                            scored_extra.append((b_sc, pid_f, fc))
                    scored_extra.sort(key=lambda t: t[0], reverse=True)
                    extra_scope_facts: list[dict[str, Any]] = []
                    per_page_taken: Counter[int] = Counter()
                    for _b_sc, pid_f, fc in scored_extra:
                        if pid_f >= 0 and per_page_taken[pid_f] >= 2:
                            continue
                        out_sf = dict(fc)
                        rs = _render_fact_summary(out_sf, self.entity_by_key)
                        if rs:
                            out_sf["summary"] = rs
                        extra_scope_facts.append(out_sf)
                        if pid_f >= 0:
                            per_page_taken[pid_f] += 1
                        if len(extra_scope_facts) >= max(8, k_limit):
                            break
                    if extra_scope_facts:
                        pinned_b = [fc for fc in clean_facts if str(fc.get("regulatory_status") or "").lower() in _BANNED_STATUS_VALUES]
                        non_b = [fc for fc in clean_facts if str(fc.get("regulatory_status") or "").lower() not in _BANNED_STATUS_VALUES]
                        clean_facts = [*pinned_b, *non_b[: max(4, k_limit // 2)], *extra_scope_facts[: max(6, k_limit)]][: max(k_limit, 14)]

                # Pin root species exact title page (overview u:{pid}:0000) + primary-subject diverse child pages
                root_title_pages: set[int] = set()
                child_pages: set[int] = set()
                root_pages: set[int] = set()
                title_child_pages: set[int] = set()
                crop_groups_pages: dict[str, list[int]] = defaultdict(list)

                for sk_e in visited_scope:
                    lbl_se = self.entity_by_key.get(sk_e, {}).get("sub_label", "")
                    tp_s = self._title_page_ids.get(sk_e, set())
                    raw_ep_s = self._entity_page_ids.get(sk_e, set())
                    if has_taxon_root:
                        # Restrict taxon member pages to exact title pages OR primary-subject pages (>=2 facts)
                        # to prevent cross-crop rotation mentions (e.g. Dưa hấu/Lạc mentioning Lúa) polluting Poaceae!
                        fc_map = self._entity_page_fact_counts.get(sk_e) or {}
                        primary_ep_s = {p for p in raw_ep_s if p in tp_s or fc_map.get(p, 0) >= 2}
                        ep_s = tp_s | primary_ep_s
                    else:
                        ep_s = tp_s | raw_ep_s
                    if sk_e in scope_roots:
                        root_title_pages.update(tp_s)
                        root_pages.update(ep_s)
                    else:
                        child_pages.update(ep_s)
                        title_child_pages.update(tp_s)
                        if has_taxon_root and lbl_se == "CayTrong" and ep_s:
                            for pid_c in sorted(ep_s):
                                crop_groups_pages[sk_e].append(pid_c)

                seen_strat_pids: set[int] = set()

                def _push_strat_uid(uid_val: str, pid_val: int) -> None:
                    if uid_val and uid_val in self.unit_by_id and uid_val not in referenced_uids:
                        stratified_global_uids.append(uid_val)
                        referenced_uids.add(uid_val)
                        seen_strat_pids.add(pid_val)
                    elif uid_val and uid_val in self.unit_by_id and uid_val not in stratified_global_uids:
                        stratified_global_uids.append(uid_val)
                        seen_strat_pids.add(pid_val)

                # Tier 3: root species exact title overview (u:{pid}:0000)
                if not has_taxon_root:
                    for pid_r in sorted(root_title_pages)[:2]:
                        u0 = f"u:{pid_r}:0000"
                        if u0 in self.unit_by_id:
                            _push_strat_uid(u0, pid_r)
                        else:
                            u_idxs_r = self._page_to_unit_idxs.get(pid_r, ())
                            if u_idxs_r:
                                best_r = max(u_idxs_r, key=lambda idx_u: unit_fused_scores[idx_u])
                                _push_strat_uid(str(self.text_units[best_r].get("unit_id") or ""), pid_r)

                if has_taxon_root and crop_groups_pages:
                    # Round-robin across member CayTrong crops so 1 crop doesn't monopolize all global slots
                    ranked_crops = sorted(
                        crop_groups_pages.items(),
                        key=lambda kv: max(
                            (max((unit_fused_scores[ui] for ui in self._page_to_unit_idxs.get(p, ())), default=0.0) for p in kv[1]),
                            default=0.0,
                        ),
                        reverse=True,
                    )
                    # First pick each top crop's own title page 0000/best unit
                    for ck_crop, c_pids in ranked_crops[: max(6, k_limit // 2)]:
                        c_title_p = sorted(self._title_page_ids.get(ck_crop, set()))
                        pick_pid = c_title_p[0] if c_title_p else c_pids[0]
                        if pick_pid in seen_strat_pids:
                            continue
                        u0_c = f"u:{pick_pid}:0000"
                        if u0_c in self.unit_by_id:
                            _push_strat_uid(u0_c, pick_pid)
                        else:
                            u_idxs_c = self._page_to_unit_idxs.get(pick_pid, ())
                            if u_idxs_c:
                                best_c = max(u_idxs_c, key=lambda idx_u: unit_fused_scores[idx_u])
                                _push_strat_uid(str(self.text_units[best_c].get("unit_id") or ""), pick_pid)
                        if len(stratified_global_uids) >= k_limit:
                            break

                # Strict 1-unit-per-distinct-page global selection (maximizes multi-page coverage in top_k):
                # Prefer exact title page lead u:{pid}:0000 for dedicated species/variety pages (catches overview definitions),
                # and fall back to highest-scoring unit for non-title pages.
                lead_candidates = sorted(
                    (pid for pid in (title_child_pages | child_pages) if pid not in seen_strat_pids and self._page_to_unit_idxs.get(pid)),
                    key=lambda pid: (
                        1 if pid in title_child_pages else 0,
                        max(unit_fused_scores[idx_u] for idx_u in self._page_to_unit_idxs[pid]),
                    ),
                    reverse=True,
                )
                for pid_tc in lead_candidates:
                    if len(stratified_global_uids) >= k_limit:
                        break
                    u0_tc = f"u:{pid_tc}:0000"
                    if u0_tc in self.unit_by_id:
                        _push_strat_uid(u0_tc, pid_tc)
                    else:
                        u_idxs_tc = self._page_to_unit_idxs.get(pid_tc, ())
                        best_ui_tc = max(u_idxs_tc, key=lambda idx_u: unit_fused_scores[idx_u])
                        _push_strat_uid(str(self.text_units[best_ui_tc].get("unit_id") or ""), pid_tc)

                scope_pages = root_title_pages | title_child_pages | child_pages | root_pages
                page_best_units: list[tuple[int, float, str, int]] = []
                for pid in scope_pages:
                    if pid in seen_strat_pids:
                        continue
                    u_idxs = self._page_to_unit_idxs.get(pid, ())
                    if not u_idxs:
                        continue
                    best_ui = max(u_idxs, key=lambda idx_u: unit_fused_scores[idx_u])
                    uid_b = str(self.text_units[best_ui].get("unit_id") or "")
                    if uid_b:
                        tier = 3 if pid in root_title_pages else (2 if pid in title_child_pages else (1 if pid in child_pages else 0))
                        page_best_units.append((tier, float(unit_fused_scores[best_ui]), uid_b, pid))
                page_best_units.sort(key=lambda t: (t[0], t[1]), reverse=True)
                for _tier, _sc_u, uid_b, pid_b in page_best_units:
                    if len(stratified_global_uids) >= k_limit:
                        break
                    _push_strat_uid(uid_b, pid_b)

            if self.communities:
                q_tok_set = set(re.findall(r"[a-z0-9]+", fold_vi_ascii(norm_q)))
                comm_scored: list[tuple[float, dict[str, Any]]] = []
                comm_dense = (self._comm_emb_mat @ q_vec) if (q_vec is not None and self._comm_emb_mat is not None) else None
                for c in self.communities:
                    c_txt = f"{c.get('tieu_de', '')} {c.get('tom_tat', '')}"
                    c_toks = set(re.findall(r"[a-z0-9]+", fold_vi_ascii(c_txt)))
                    lex_ov = len(q_tok_set & c_toks) / max(1, len(q_tok_set))
                    d_sc = 0.0
                    ck = str(c.get("community_key") or "")
                    if comm_dense is not None and ck in self._comm_emb_row_by_key:
                        d_sc = float(comm_dense[self._comm_emb_row_by_key[ck]])
                    comm_scored.append((0.6 * d_sc + 0.4 * lex_ov, c))
                comm_scored.sort(key=lambda pair: pair[0], reverse=True)
                selected_communities = [c for _sc, c in comm_scored[: max(12, k_limit)]]
                if not stratified_global_uids:
                    # DRIFT-Lite Stratified MMR fallback when no crop/taxon scope is present
                    seen_strat: set[str] = set()
                    for c in selected_communities:
                        c_pages: set[int] = set()
                        for mk in c.get("member_keys") or []:
                            mks = str(mk)
                            c_pages.update(self._entity_page_ids.get(mks, set()))
                            comm_member_pages.update(self._entity_page_ids.get(mks, set()))
                        c_unit_idxs: list[int] = []
                        for pid in sorted(c_pages)[:15]:
                            c_unit_idxs.extend(self._page_to_unit_idxs.get(pid, ())[:3])
                        c_unit_idxs.sort(key=lambda i: unit_fused_scores[i], reverse=True)
                        picked = 0
                        for ui in c_unit_idxs:
                            uid_c = str(self.text_units[ui].get("unit_id") or "")
                            if uid_c and uid_c not in seen_strat:
                                seen_strat.add(uid_c)
                                stratified_global_uids.append(uid_c)
                                referenced_uids.add(uid_c)
                                unit_fused_scores[ui] = float(unit_fused_scores[ui]) + 0.015
                                picked += 1
                            if picked >= 2:
                                break
                    for pid in sorted(comm_member_pages)[:60]:
                        for u_i in self._page_to_unit_idxs.get(pid, ())[:2]:
                            unit_fused_scores[u_i] = float(unit_fused_scores[u_i]) + 0.008

        # V7 fail-closed: bỏ rank-only RRF floor — chỉ lấy đoạn văn có tín hiệu thật
        eligible_unit_idxs = [
            i
            for i in range(len(self.text_units))
            if unit_bm25_scores[i] > 0.0
            or unit_dense_scores[i] >= dense_tau_lo
            or str(self.text_units[i].get("unit_id") or "") in referenced_uids
            or i in primary_unit_idxs
            or i in secondary_unit_idxs
        ]
        unit_order = sorted(eligible_unit_idxs, key=lambda i: unit_fused_scores[i], reverse=True)
        excerpt_pool: list[dict[str, Any]] = []
        seen_uids: set[str] = set()
        # Ưu tiên nạp head units (phân loại/xuất xứ) & đoạn trang đích trước
        for uid in [*pinned_head_uids, *stratified_global_uids]:
            if uid in self.unit_by_id and uid not in seen_uids:
                u = dict(self.unit_by_id[uid])
                u["text"] = _unit_text(u)
                excerpt_pool.append(u)
                seen_uids.add(uid)
        if not is_global_q and primary_unit_idxs:
            p_sorted = sorted(primary_unit_idxs, key=lambda i: unit_fused_scores[i], reverse=True)
            for idx in p_sorted[: max(k_limit, 12)]:
                u = dict(self.text_units[idx])
                uid = str(u.get("unit_id") or f"unit_{idx}")
                if uid not in seen_uids:
                    u["text"] = _unit_text(u)
                    excerpt_pool.append(u)
                    seen_uids.add(uid)
        pool_cap = max(k_limit * 4, 40) if is_global_q else max(k_limit * 2, 24)
        for idx in unit_order[:pool_cap]:
            u = dict(self.text_units[idx])
            uid = str(u.get("unit_id") or f"unit_{idx}")
            if uid not in seen_uids:
                u["text"] = _unit_text(u)
                excerpt_pool.append(u)
                seen_uids.add(uid)
        for uid in referenced_uids:
            if len(excerpt_pool) >= max(k_limit * 4, 48):
                break
            if uid in self.unit_by_id and uid not in seen_uids:
                u = dict(self.unit_by_id[uid])
                u["text"] = _unit_text(u)
                excerpt_pool.append(u)
                seen_uids.add(uid)
        reranked_excerpts = self.reranker.rerank(norm_q, excerpt_pool, top_k=max(k_limit, 10), text_key="text")
        if not is_global_q and (pinned_head_uids or primary_page_ids):
            pinned_ex = [dict(self.unit_by_id[u]) for u in pinned_head_uids[:3] if u in self.unit_by_id]
            anchored_top = [ex for ex in reranked_excerpts if (_extract_unit_pid(ex) in primary_page_ids)]
            extra_p = [
                dict(self.text_units[idx])
                for idx in sorted(primary_unit_idxs, key=lambda i: unit_fused_scores[i], reverse=True)
                if str(self.text_units[idx].get("unit_id") or "") not in {str(x.get("unit_id") or "") for x in reranked_excerpts}
            ]
            merged_ex: list[dict[str, Any]] = []
            seen_m: set[str] = set()
            target_anchored = min(7, k_limit)
            for ex in [*pinned_ex, *anchored_top, *extra_p[: max(0, target_anchored - len(anchored_top))], *reranked_excerpts]:
                uid_m = str(ex.get("unit_id") or "")
                if uid_m and uid_m not in seen_m:
                    seen_m.add(uid_m)
                    merged_ex.append(ex)
                if len(merged_ex) >= k_limit:
                    break
            reranked_excerpts = merged_ex
        elif is_global_q and stratified_global_uids:
            # Ensure global top_k retains diverse stratified scoped/community representatives
            merged_g: list[dict[str, Any]] = []
            seen_g: set[str] = set()
            for uid_s in stratified_global_uids[:k_limit]:
                if uid_s in self.unit_by_id and uid_s not in seen_g:
                    seen_g.add(uid_s)
                    merged_g.append(dict(self.unit_by_id[uid_s]))
            for ex in reranked_excerpts:
                uid_m = str(ex.get("unit_id") or "")
                if uid_m and uid_m not in seen_g:
                    seen_g.add(uid_m)
                    merged_g.append(ex)
                if len(merged_g) >= k_limit:
                    break
            reranked_excerpts = merged_g
        clean_excerpts = [{k: v for k, v in ex.items() if k != "text"} for ex in reranked_excerpts[:k_limit]]

        # 7. Structured Evidence Composer — TUYỆT ĐỐI KHÔNG CẮT TRẦN 1,800 KÝ TỰ (F-69)
        context_sections: list[str] = []
        if selected_communities:
            comm_lines = [
                f"- [{c.get('community_key', '')}] {c.get('tieu_de', '')}: {c.get('tom_tat', '')}".strip()
                for c in selected_communities
            ]
            context_sections.append("Cộng đồng tổng hợp:\n" + "\n".join(comm_lines))
        if clean_facts:
            fact_lines = [
                f"- [{f.get('fact_type', 'Fact')}] {f.get('summary') or ''}".strip()
                for f in clean_facts
                if (f.get("summary") or "").strip()
            ]
            if fact_lines:
                context_sections.append("Dữ kiện đồ thị:\n" + "\n".join(fact_lines))

        if selected_rels:
            rel_lines = []
            for r in selected_rels:
                s_name = self.entity_by_key.get(r["src_key"], {}).get("ten", r["src_key"])
                d_name = self.entity_by_key.get(r["dst_key"], {}).get("ten", r["dst_key"])
                q_txt = f" (\"{r['quote']}\")" if r.get("quote") else ""
                rel_lines.append(f"- {s_name} -[{r['rel_type']}]-> {d_name}{q_txt}")
            context_sections.append("Quan hệ liên kết:\n" + "\n".join(rel_lines))

        if clean_excerpts:
            ex_lines = [
                f"- [{ex.get('unit_id', '')}] {_unit_text(ex)}"
                for ex in clean_excerpts
            ]
            context_sections.append("Trích đoạn nguồn:\n" + "\n".join(ex_lines))

        composed_context = "\n\n".join(context_sections)
        if max_context_chars is not None and max_context_chars > 0 and len(composed_context) > max_context_chars:
            composed_context = composed_context[:max_context_chars].rsplit("\n", 1)[0].strip()

        # 8. Banned warnings & deterministic answer (always include direct query banned-BVTV warning!)
        answer_parts: list[str] = []
        for f in clean_facts:
            s = str(f.get("summary") or "").strip()
            if s and s not in answer_parts:
                answer_parts.append(s.rstrip(".") + ".")
        if not answer_parts and selected_rels:
            for r in selected_rels[:4]:
                s_name = self.entity_by_key.get(r["src_key"], {}).get("ten", r["src_key"])
                d_name = self.entity_by_key.get(r["dst_key"], {}).get("ten", r["dst_key"])
                answer_parts.append(f"{s_name} {r['rel_type']} {d_name}.")
        answer_body = " ".join(answer_parts).strip()

        compliance = apply_bvtv_output_compliance(
            norm_q,
            [answer_body] if answer_body else [],
            [],
            [],
            facts=clean_facts,
            query_banned=query_banned,
            suppressed_banned=suppressed_banned,
        )
        banned_warnings = list(compliance.get("banned_warnings") or ())
        if not banned_warnings:
            banned_warnings = self._collect_banned_warnings(clean_facts)
            if query_banned:
                direct_warn = format_banned_bvtv_warning({
                    "regulatory_status": "banned_or_withdrawn_vn",
                    "banned_materials": query_banned,
                })
                if (
                    direct_warn
                    and direct_warn not in banned_warnings
                    and not any(base in w.lower() for w in banned_warnings for base in query_banned_bases)
                ):
                    banned_warnings = [direct_warn, *banned_warnings]
        comp_paras = [p for p in (compliance.get("summary_paragraphs") or ()) if p]
        if comp_paras:
            answer = " ".join(comp_paras).strip()
        elif query_banned:
            answer = " ".join([p for p in [*banned_warnings, answer_body] if p]).strip()
        else:
            answer = " ".join([p for p in [answer_body, *banned_warnings] if p]).strip()

        # 9. UI Graph Subgraph (Primary Hub = 100%, Spurious Edge = 0%)
        graph = self._build_ui_subgraph(primary_key, linked, clean_facts, selected_rels, ppr_scores)

        # V7 8-state ResponseStatus classification
        if clean_facts:
            resp_status = ResponseStatus.ANSWERED.value
        elif clean_excerpts or selected_communities:
            resp_status = ResponseStatus.PARTIAL.value
        elif selected_rels and linked:
            resp_status = ResponseStatus.MENTION_ONLY.value
        elif linked:
            resp_status = ResponseStatus.STUB_EMPTY.value
        else:
            resp_status = ResponseStatus.NOT_FOUND.value

        return {
            "refused": False,
            "refusal_reason": "",
            "response_status": resp_status,
            "query": norm_q,
            "primary_entity_key": primary_key,
            "linked_entities": linked,
            "query_ir": ir,
            "answer": answer,
            "composed_context": composed_context,
            "facts": clean_facts,
            "relationships": selected_rels,
            "source_excerpts": clean_excerpts,
            "graph": graph,
            "banned_warnings": banned_warnings,
        }

    def ask(
        self,
        query: str,
        *,
        raw_query: str | None = None,
        top_k: int = 10,
        max_context_chars: int | None = None,
        dense_tau_lo: float = 0.80,
        ppr_normalize_mode: str = "raw",
    ) -> dict[str, Any]:
        """Thực thi truy xuất thống nhất: Dual OOD -> Entity Linker -> RRF(BM25+ + PPR) -> Cross-Encoder -> Full Composer."""
        return self._run_local_retrieval(
            query,
            raw_query=raw_query,
            top_k=top_k,
            max_context_chars=max_context_chars,
            dense_tau_lo=dense_tau_lo,
            ppr_normalize_mode=ppr_normalize_mode,
        )

    def _build_key_specs_from_facts(self, facts: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        specs: list[dict[str, Any]] = []
        for f in facts:
            if not isinstance(f, dict):
                continue
            subj = str(
                f.get("subject_name")
                or self.entity_by_key.get(str(f.get("subject_key") or ""), {}).get("ten")
                or ""
            ).strip()
            ftype = str(f.get("fact_type") or "").strip()
            if ftype == "QuanSatTinhTrang":
                lbl = str(f.get("trait_name") or f.get("attribute_canonical") or "Đặc điểm").strip()
                raw_v = str(f.get("raw_value") or "").strip()
                unit = str(f.get("unit_raw") or "").strip()
                if raw_v:
                    val = raw_v if (not unit or _raw_val_contains_unit(raw_v, unit)) else f"{raw_v} {unit}".strip()
                else:
                    val = str(f.get("summary") or "").strip()
            else:
                lbl = "Hướng dẫn đặc trị" if ftype == "HuongDanDacTri" else (ftype or "Thông tin")
                val = str(f.get("summary") or _render_fact_summary(f, self.entity_by_key) or "").strip()
            if val:
                specs.append({"subject": subj, "label": lbl, "value": val})
        return specs

    def _retrieve_impl(
        self,
        query: str,
        *,
        mode: str = "auto",
        top_k: int = 6,
        prelinked_entities: Sequence[dict[str, Any]] | None = None,
        use_premise_verifier: bool = True,
    ) -> dict[str, Any]:
        norm_q = (query or "").strip()
        k_limit = max(1, int(top_k))
        eff_mode = (mode or "auto").strip().lower()

        foreign_refusal = detect_foreign_jurisdiction_legality(norm_q)
        if foreign_refusal:
            return {
                "refused": True,
                "refusal_reason": "foreign_jurisdiction_pesticide_law",
                "response_status": ResponseStatus.OUT_OF_DOMAIN.value,
                "query": norm_q,
                "mode": eff_mode,
                "backend": self._backend_name,
                "primary_entity_key": None,
                "entities": [],
                "linked_entities": [],
                "query_ir": {},
                "answer": foreign_refusal,
                "composed_context": "",
                "facts": [],
                "relationships": [],
                "source_excerpts": [],
                "text_units": [],
                "source_unit_ids": [],
                "citations": [],
                "graph": {"nodes": [], "edges": []},
                "banned_warnings": [],
            }

        linked = self._resolve_linked_entities(norm_q, norm_q, prelinked_entities=prelinked_entities)
        query_banned = detect_banned_bvtv_materials(summary=norm_q)

        if eff_mode in {"auto", "global"} and not query_banned and not self._has_zero_hit_named_target(norm_q, linked):
            from wikicrop_kg.graph.global_analytics import (
                classify_global_analytical_intent,
                execute_global_analytics_local,
            )

            intent = classify_global_analytical_intent(norm_q, entities=linked)
            if intent.kind != "thematic_community":
                ga_res = execute_global_analytics_local(
                    self.local_index if self.local_index is not None else self,
                    intent,
                    norm_q,
                    limit=k_limit,
                )
                if ga_res is not None:
                    ga_facts = list(ga_res.get("facts") or ())
                    ga_rels = list(ga_res.get("relationships") or ())
                    ga_uids = [str(u) for u in (ga_res.get("source_unit_ids") or ()) if str(u)]
                    ga_excerpts = [dict(self.unit_by_id[u]) for u in ga_uids if u in self.unit_by_id][:k_limit]
                    ga_paras = [str(p) for p in (ga_res.get("summary_paragraphs") or ()) if str(p).strip()]
                    return {
                        "refused": False,
                        "refusal_reason": "",
                        "response_status": ResponseStatus.ANSWERED.value,
                        "query": norm_q,
                        "mode": "global",
                        "backend": self._backend_name,
                        "primary_entity_key": linked[0]["entity_key"] if linked else None,
                        "entities": list(ga_res.get("entities") or linked),
                        "linked_entities": linked,
                        "query_ir": {},
                        "answer": "\n\n".join(ga_paras),
                        "summary_paragraphs": ga_paras,
                        "key_specs": list(ga_res.get("key_specs") or ()),
                        "intent_kind": ga_res.get("intent_kind", intent.kind),
                        "rank_certificate": ga_res.get("rank_certificate", {}),
                        "composed_context": "\n\n".join(ga_paras),
                        "facts": ga_facts,
                        "relationships": ga_rels,
                        "source_excerpts": ga_excerpts,
                        "text_units": ga_excerpts,
                        "source_unit_ids": ga_uids,
                        "citations": list(ga_res.get("citations") or ()),
                        "graph": {"nodes": list(ga_res.get("entities") or ()), "edges": ga_rels},
                        "banned_warnings": [],
                        "global_analytics": ga_res,
                    }

        if eff_mode == "global":
            force_global: bool | None = True
        elif eff_mode in {"local", "multihop"}:
            force_global = False
        else:
            force_global = None

        res = self._run_local_retrieval(
            norm_q,
            top_k=k_limit,
            force_global=force_global,
            use_premise_verifier=use_premise_verifier,
            prelinked_entities=prelinked_entities,
        )
        excerpts = list(res.get("source_excerpts") or ())
        src_uids = [str(ex.get("unit_id") or "") for ex in excerpts if ex.get("unit_id")]
        cits = [
            {
                "source_id": str(ex.get("unit_id") or ""),
                "page_title": str(ex.get("page_title") or ""),
                "quote": _unit_text(ex)[:220],
            }
            for ex in excerpts
            if ex.get("unit_id")
        ]
        resolved_mode = eff_mode if eff_mode in {"local", "global", "multihop"} else (
            "global" if _is_global_multi_page_query(norm_q, embed_fn=self.embed_query_fn) else "local"
        )
        out = {
            **res,
            "mode": resolved_mode,
            "backend": self._backend_name,
            "entities": list(res.get("linked_entities") or ()),
            "text_units": excerpts,
            "source_unit_ids": src_uids,
            "citations": cits,
        }
        if eff_mode == "multihop" and not res.get("refused") and linked:
            try:
                from wikicrop_kg.graph.multihop_engine import MultiHopPathEngine

                mh_engine = MultiHopPathEngine(self.local_index if self.local_index is not None else self)
                if len(linked) >= 2:
                    mh_res = mh_engine.find_bridge_paths(
                        [e["entity_key"] for e in linked[:4]],
                        min_hops=2,
                        max_hops=4,
                    )
                else:
                    mh_res = mh_engine.find_chain_paths(
                        linked[0]["entity_key"],
                        query=norm_q,
                        min_hops=1,
                        max_hops=3,
                    )
                out["multihop_paths"] = list(mh_res.get("paths") or ())[:k_limit]
            except (ImportError, OSError, ValueError, TypeError, RuntimeError):
                out["multihop_paths"] = []
        return out

    def retrieve(
        self,
        query: str,
        *,
        mode: str = "auto",
        top_k: int = 6,
        prelinked_entities: Sequence[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """WikiCropGraphRAG-compatible retrieval entrypoint (local, global, multihop, or auto)."""
        res = self._retrieve_impl(
            query,
            mode=mode,
            top_k=top_k,
            prelinked_entities=prelinked_entities,
        )
        if "mode_used" not in res or not res.get("mode_used"):
            res = {**res, "mode_used": str(res.get("mode") or (mode if mode != "auto" else "local"))}
        return res

    def answer(
        self,
        query: str,
        *,
        mode: str = "auto",
        top_k: int = 6,
        retrieval_only: bool = False,
        include_context: bool = False,
        use_premise_verifier: bool = True,
        prelinked_entities: Sequence[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """WikiCropGraphRAG-compatible end-to-end answer entrypoint with BVTV compliance."""
        ret = self._retrieve_impl(
            query,
            mode=mode,
            top_k=top_k,
            prelinked_entities=prelinked_entities,
            use_premise_verifier=use_premise_verifier,
        )
        context_str = str(ret.get("composed_context") or "") if include_context else ""
        if ret.get("refused"):
            return {
                **ret,
                "composed_context": context_str,
                "context": context_str if include_context else None,
                "summary_paragraphs": [str(ret.get("answer") or "")] if ret.get("answer") else [],
                "answer_points": [],
                "key_specs": [],
            }

        facts = list(ret.get("facts") or ())
        if "global_analytics" in ret:
            raw_paras = list(ret.get("summary_paragraphs") or ())
            raw_specs = list(ret.get("key_specs") or ())
        else:
            raw_paras = [str(ret.get("answer") or "").strip()] if str(ret.get("answer") or "").strip() else []
            raw_specs = self._build_key_specs_from_facts(facts)

        query_banned = detect_banned_bvtv_materials(summary=(query or "").strip())
        comp = apply_bvtv_output_compliance(
            (query or "").strip(),
            raw_paras,
            [],
            raw_specs,
            facts=facts,
            query_banned=query_banned,
        )
        comp_paras = list(comp.get("summary_paragraphs") or ())
        comp_specs = list(comp.get("key_specs") or ())
        banned_warnings = list(comp.get("banned_warnings") or ret.get("banned_warnings") or ())

        if retrieval_only:
            out_answer = ""
            out_paras: list[str] = []
        else:
            out_paras = comp_paras
            out_answer = "\n\n".join(p for p in out_paras if p).strip()

        return {
            **ret,
            "answer": out_answer,
            "summary_paragraphs": out_paras,
            "answer_points": list(comp.get("answer_points") or ()) if not retrieval_only else [],
            "key_specs": comp_specs,
            "banned_warnings": banned_warnings,
            "composed_context": context_str,
            "context": context_str if include_context else None,
        }
