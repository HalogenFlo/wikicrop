"""Xử lý truy vấn nông học không neo thực thể đơn lẻ — Zero-Whitelist Dual-Path Hybrid GraphRAG (v7.5).

Toàn bộ định nghĩa khái niệm, prototype phân loại ý định, phân cực quan hệ và diễn ngôn định nghĩa
được nạp từ `data/ontology/agronomic_concepts.json` và `data/ontology/vi_normalization_lexicon.json`,
chấm điểm bằng `Multilingual-E5-Small + R2` (tái sử dụng singleton từ `semantic_router.py`).

Phân tầng 3 mức Trung thực Nhận thức (3-Tier Epistemic Grounding):
- Tier A (Grounded Definition): có định nghĩa/giải thích trực tiếp thỏa `p_subj = 1` (lọc sạch mảnh bảng OCR).
- Tier B (Adjacent / Mention-Only Context): chưa có mục định nghĩa riêng nhưng có câu văn xuôi / cạnh KG
  nói trực tiếp về chủ thể `X` (`p_subj = 1`), kèm lời dẫn minh bạch phạm vi.
- Tier C (Out-of-Corpus Hard Gate): trả trực tiếp `status="not_found"`, `refused=True` (KHÔNG trả `None`
  rơi xuống SLM). Ngoại lệ ưu tiên: hoạt chất BVTV cấm 0 bài viết vẫn trả cảnh báo `75/2025/TT-BNNMT`.
"""

from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.graphrag_index import (
    GENERIC_SINGLE_WORD_ALIAS_NOISE,
    evaluate_fact_constraints_strict,
    mask_vi_compound_homonyms,
    parse_numeric_constraints,
)
from wikicrop_kg.graph.graphrag_query import _has_unmatched_cultivar_code
from wikicrop_kg.graph.semantic_router import EmbedFn, get_default_embed_fn, score_named_prototype_groups
from wikicrop_kg.local_ai.vi_input_norm import load_vi_normalization_lexicon
from wikicrop_kg.verify.pesticide_safety_gate import (
    detect_banned_bvtv_materials,
    format_banned_bvtv_warning,
    load_bvtv_registry,
)
from wikicrop_kg.web.scale_explainer import load_agronomic_scales

_CONCEPTS_PATH = Path(__file__).resolve().parents[3] / "data" / "ontology" / "agronomic_concepts.json"
_ANCHORED_PROFILE_LABELS = frozenset({
    "CayTrong",
    "GiongCay",
    "PhanNhomGiong",
    "PhanLoaiSinhHoc",
    "SauBenh",
    "NhomCay",
    "TacGiaDonVi",
})
_CONCEPT_KG_LABELS = frozenset({
    "DieuKienMoiTruong",
    "SanPhamVatTu",
    "HoatChatDuongChat",
    "TrieuChung",
    "TinhTrang",
    "GiaiDoanSinhTruong",
    "BoPhanCay",
    "CongDungSanPham",
    "TaiNguyenGen",
})
_OCR_TABLE_ROW_RE = re.compile(
    r"(?:^\s*(?:STT|Tên\s+giống|Giống|TT|Mã\s+giống)\s*:|^[A-Za-zÀ-ỹĐđ_]{2,28}:\s*$)",
    re.IGNORECASE,
)
_SENT_BOUNDARY_RE = re.compile(r"(?<!\d)(?<=[.!?])\s+|\n+")


@lru_cache(maxsize=1)
def load_agronomic_concepts() -> dict[str, Any]:
    """Load versioned v7.5 concept, polarity, and discourse prototypes from JSON."""
    if not _CONCEPTS_PATH.is_file():
        raise RuntimeError(f"Agronomic concepts file is missing: {_CONCEPTS_PATH}")
    try:
        data = json.loads(_CONCEPTS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logging.getLogger(__name__).warning(
            "Could not load agronomic concepts at %s", _CONCEPTS_PATH, exc_info=True
        )
        raise RuntimeError(f"Could not load agronomic concepts at {_CONCEPTS_PATH}: {exc}") from exc
    if isinstance(data, dict):
        return data
    raise RuntimeError(f"Agronomic concepts {_CONCEPTS_PATH} must contain a JSON object")


def _get_umbrella_profile_norms() -> frozenset[str]:
    """Load generic umbrella class nouns dynamically from vi_normalization_lexicon.json (zero-whitelist)."""
    umb = load_vi_normalization_lexicon().get("generic_umbrella_terms") or {}
    out = {norm_vi_key(str(x)) for x in GENERIC_SINGLE_WORD_ALIAS_NOISE if str(x).strip()}
    for grp in ("breeding_phan_nhom", "umbrella_pest", "generic_pest_focus_terms", "umbrella_material"):
        for term in umb.get(grp) or ():
            nt = norm_vi_key(str(term))
            if nt:
                out.add(nt)
    return frozenset(out)


def _get_scaffold_cfg() -> dict[str, Any]:
    return load_vi_normalization_lexicon().get("subject_scaffold_patterns") or {}


def _get_regional_syn_groups() -> list[tuple[str, ...]]:
    raw = load_vi_normalization_lexicon().get("regional_concept_synonyms") or []
    return [
        tuple(norm_vi_key(str(x)) for x in grp if str(x).strip())
        for grp in raw
        if isinstance(grp, list) and len(grp) >= 2
    ]


def _word_bounded_hit(term_norm: str, hay_norm: str) -> bool:
    if not term_norm or not hay_norm:
        return False
    return bool(re.search(rf"(?<!\w){re.escape(term_norm)}(?!\w)", hay_norm))


def _expand_subject_aliases(subject: str, matched_kg_ents: list[dict[str, Any]] | None = None) -> list[str]:
    """Mở rộng biến thể đồng nghĩa cho chủ thể `X` từ KG aliases + `regional_concept_synonyms`."""
    base = norm_vi_key(subject)
    out: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        vn = norm_vi_key(val)
        if len(vn) >= 2 and vn not in seen:
            seen.add(vn)
            out.append(vn)

    _add(base)
    for ent in matched_kg_ents or []:
        _add(str(ent.get("ten") or ent.get("ten_chinh") or ""))
        for a in ent.get("cach_goi") or ent.get("aliases") or []:
            _add(str(a or ""))
    # Expand regional synonym pairs from vi_normalization_lexicon.json (e.g. rụng trái non <-> rụng quả non)
    for grp in _get_regional_syn_groups():
        snapshot = tuple(out)
        for src in snapshot:
            for term in grp:
                if _word_bounded_hit(term, src):
                    for alt in grp:
                        if alt != term:
                            _add(re.sub(rf"(?<!\w){re.escape(term)}(?!\w)", alt, src))
    return out


def _is_exact_entity_in_query(query: str, ent: dict[str, Any]) -> str:
    """Trả về bề mặt khớp nguyên cụm (chỉ nhận exact match, loại khớp mờ ov==1 — F-12)."""
    qn = norm_vi_key(query or "")
    qm = mask_vi_compound_homonyms(qn)
    for raw_nm in [str(ent.get("ten") or ent.get("ten_chinh") or ""), *(str(a) for a in (ent.get("cach_goi") or ent.get("aliases") or []))]:
        nm = norm_vi_key(raw_nm)
        if len(nm) < 2:
            continue
        hay = qm if len(nm.split()) == 1 else qn
        if _word_bounded_hit(nm, hay):
            return nm
    return ""


def _has_concrete_plant_entity(query: str, mentioned_entities: list[dict[str, Any]] | None) -> bool:
    for e in mentioned_entities or []:
        lbl = str(e.get("sub_label") or e.get("label") or "")
        if lbl in {"CayTrong", "GiongCay"} and _is_exact_entity_in_query(query, e):
            return True
    return False


def _score_unanchored_intents(query: str, *, embed_fn: EmbedFn | None = None) -> tuple[dict[str, float], bool]:
    cfg = load_agronomic_concepts().get("unanchored_query_intents") or {}
    groups = {
        str(k): tuple(str(p) for p in (v.get("prototypes_vi") or ()) if str(p).strip())
        for k, v in cfg.items()
        if isinstance(v, dict)
    }
    if not groups:
        return {}, False
    return score_named_prototype_groups(
        query,
        groups,
        cache_namespace="unanchored_intents_v75",
        embed_fn=embed_fn,
        top_k=2,
        use_r2=True,
    )


def _has_explicit_def_marker(query: str) -> bool:
    qn = norm_vi_key(query or "")
    sc_cfg = _get_scaffold_cfg()
    copula_markers = [norm_vi_key(str(m)) for m in (sc_cfg.get("def_copula_markers") or ()) if str(m).strip()]
    return any(_word_bounded_hit(m, qn) for m in copula_markers)


def _is_definitional_query(query: str, *, embed_fn: EmbedFn | None = None) -> bool:
    qn = norm_vi_key(query or "")
    if _has_explicit_def_marker(qn):
        return True
    scores, used_dense = _score_unanchored_intents(qn, embed_fn=embed_fn)
    if not scores:
        return False
    def_sc = float(scores.get("concept_definition_explain", 0.0))
    null_sc = float(scores.get("_anchored_factual_null", 0.0))
    enum_sc = float(scores.get("open_entity_enumeration", 0.0))
    if used_dense:
        return def_sc >= 0.30 and def_sc > null_sc + 0.06 and def_sc >= enum_sc
    return def_sc >= 0.25 and def_sc > null_sc + 0.04


def _is_open_enumeration_query(query: str, *, embed_fn: EmbedFn | None = None) -> bool:
    qn = norm_vi_key(query or "")
    sc_cfg = _get_scaffold_cfg()
    enum_markers = [norm_vi_key(str(m)) for m in (sc_cfg.get("open_enum_markers") or ()) if str(m).strip()]
    if any(_word_bounded_hit(m, qn) for m in enum_markers):
        return True
    scores, used_dense = _score_unanchored_intents(qn, embed_fn=embed_fn)
    if not scores:
        return False
    enum_sc = float(scores.get("open_entity_enumeration", 0.0))
    null_sc = float(scores.get("_anchored_factual_null", 0.0))
    def_sc = float(scores.get("concept_definition_explain", 0.0))
    if used_dense:
        return enum_sc >= 0.30 and enum_sc > null_sc + 0.06 and enum_sc > def_sc
    return enum_sc >= 0.25 and enum_sc > null_sc + 0.04


def is_banned_bvtv_catalog_query(query: str, *, embed_fn: EmbedFn | None = None) -> bool:
    """Return True when the user requests the full catalog of banned/withdrawn BVTV active ingredients in Vietnam."""
    if detect_banned_bvtv_materials(summary=query):
        return False
    qn = norm_vi_key(query or "")
    if not qn:
        return False
    scores, used_dense = _score_unanchored_intents(qn, embed_fn=embed_fn)
    ban_sc = float(scores.get("banned_bvtv_catalog", 0.0))
    other_max = max(
        (float(v) for k, v in scores.items() if k != "banned_bvtv_catalog"),
        default=0.0,
    )
    if used_dense:
        return ban_sc >= 0.42 and ban_sc >= other_max + 0.08
    return ban_sc >= 0.34 and ban_sc >= other_max + 0.05


def detect_environment_polarity(query: str, *, embed_fn: EmbedFn | None = None, env_surfaces: list[str] | None = None) -> str:
    """Phân cực ngữ nghĩa E5+R2: 'positive_tolerance' | 'negative_sensitivity' | 'neutral_info' (`F-04`)."""
    pol_cfg = load_agronomic_concepts().get("polarity_prototypes") or {}
    groups = {
        str(k): tuple(str(p) for p in (v.get("prototypes_vi") or ()) if str(p).strip())
        for k, v in pol_cfg.items()
        if isinstance(v, dict)
    }
    if not groups:
        return "neutral_info"
    q_for_pol = norm_vi_key(query or "")
    for sf in sorted((norm_vi_key(str(x)) for x in (env_surfaces or ()) if str(x or "").strip()), key=len, reverse=True):
        if len(sf) >= 2:
            q_for_pol = re.sub(rf"(?<!\w){re.escape(sf)}(?!\w)", " ", q_for_pol)
    q_for_pol = re.sub(r"\s+", " ", q_for_pol).strip() or norm_vi_key(query or "")
    scores, used_dense = score_named_prototype_groups(
        q_for_pol,
        groups,
        cache_namespace="env_polarity_v75",
        embed_fn=embed_fn,
        top_k=1,
        use_r2=True,
    )
    if not scores:
        return "neutral_info"
    pos_sc = float(scores.get("positive_tolerance", -1.0))
    neg_sc = float(scores.get("negative_sensitivity", -1.0))
    neu_sc = float(scores.get("neutral_info", -1.0))
    margin = 0.05 if used_dense else 0.04
    min_sc = 0.12 if used_dense else 0.10
    if pos_sc >= min_sc and pos_sc >= neg_sc + margin and pos_sc >= neu_sc:
        return "positive_tolerance"
    if neg_sc >= min_sc and neg_sc >= pos_sc + margin and neg_sc >= neu_sc:
        return "negative_sensitivity"
    return "neutral_info"


def _extract_concept_subjects(query: str) -> list[str]:
    """Tách danh sách chủ thể `[X_1, ...]` từ câu hỏi định nghĩa / phân biệt (hỗ trợ đa chủ thể `F-06`)."""
    sc_cfg = _get_scaffold_cfg()
    s = norm_vi_key(query or "")
    s = re.sub(r"[?!.]+$", "", s).strip()
    # N-20: Khi câu hỏi có dạng "<X> là gì và cách/làm sao/biện pháp <Y>", chỉ lấy <X> làm chủ thể định nghĩa
    m_def_and_action = re.match(
        r"^(.+?)\s+(?:là\s+gì|nghĩa\s+là\s+gì|được\s+hiểu\s+(?:là|như\s+thế\s+nào))\s+(?:và|với|cũng\s+như)\s+(?:cách|biện\s+pháp|làm\s+sao|như\s+thế\s+nào|quy\s+trình|hướng\s+dẫn|phương\s+pháp)\b",
        s,
        flags=re.IGNORECASE | re.UNICODE,
    )
    if m_def_and_action:
        s = m_def_and_action.group(1).strip()
    for pat in sc_cfg.get("def_tail_patterns") or []:
        s = re.sub(str(pat), "", s, flags=re.IGNORECASE | re.UNICODE).strip()
    for pat in sc_cfg.get("def_lead_patterns") or []:
        s = re.sub(str(pat), "", s, flags=re.IGNORECASE | re.UNICODE).strip()
    if not s:
        return []
    conn_pat = str(sc_cfg.get("compare_connectors") or r"\s+(?:và|với|hay|hoặc|vs\.?)\s+")
    parts = [p.strip(" ,;:") for p in re.split(conn_pat, s, flags=re.IGNORECASE | re.UNICODE) if p.strip(" ,;:")]
    out: list[str] = []
    for p in parts:
        p_clean = p
        for pat in sc_cfg.get("def_tail_patterns") or []:
            p_clean = re.sub(str(pat), "", p_clean, flags=re.IGNORECASE | re.UNICODE).strip()
        for pat in sc_cfg.get("def_lead_patterns") or []:
            p_clean = re.sub(str(pat), "", p_clean, flags=re.IGNORECASE | re.UNICODE).strip()
        if len(p_clean) >= 2 and p_clean not in out:
            out.append(p_clean)
    return out


def _strip_known_entities_and_scaffolds(
    subject_phrase: str,
    exact_ents: list[dict[str, Any]],
) -> str:
    """Tính phần dư danh từ chưa được giải thích (`Unexplained Head-Concept Residual`, `F-06`)."""
    work = f" {norm_vi_key(subject_phrase)} "
    surfs: list[str] = []
    for e in exact_ents:
        lbl = str(e.get("sub_label") or e.get("label") or "")
        if lbl not in _ANCHORED_PROFILE_LABELS:
            continue
        for nm in [str(e.get("ten") or e.get("ten_chinh") or ""), *(str(a) for a in (e.get("cach_goi") or e.get("aliases") or []))]:
            nmn = norm_vi_key(nm)
            if len(nmn) >= 2:
                surfs.append(nmn)
    for sf in sorted(set(surfs), key=len, reverse=True):
        work = re.sub(rf"(?<!\w){re.escape(sf)}(?!\w)", " ", work)
    sc_cfg = _get_scaffold_cfg()
    prep_verbs = [norm_vi_key(str(w)) for w in (sc_cfg.get("leading_prep_verbs") or ()) if str(w).strip()]
    for w in sorted(set(prep_verbs), key=len, reverse=True):
        work = re.sub(rf"(?<!\w){re.escape(w)}(?!\w)", " ", work)
    # Strip bare Vietnamese classifier tokens only when a concrete anchored entity was already removed
    if surfs:
        vi_gen_cls = [str(x) for x in (sc_cfg.get("anchored_classifier_words") or ()) if str(x).strip()]
        for w in vi_gen_cls:
            work = re.sub(rf"(?<!\w){re.escape(w)}(?!\w)", " ", work)
    return re.sub(r"\s+", " ", work).strip()


def _is_ocr_table_fragment(sentence: str) -> bool:
    """Chặn mảnh bảng OCR / infobox cụt khỏi bộ ứng viên định nghĩa Tier A & Tier B (`F-03`)."""
    s = (sentence or "").strip()
    if len(s) < 35:
        return True
    if s.count("|") >= 2:
        return True
    if _OCR_TABLE_ROW_RE.search(s):
        return True
    return s.endswith(("?", ":"))


def _has_corpus_hit(
    phrase: str,
    *,
    local_index: Any = None,
    explorer: Any = None,
) -> bool:
    """Kiểm tra word-bounded sự tồn tại thật của cụm `phrase` trong KG entities hoặc `text_units`."""
    pn = norm_vi_key(phrase)
    if len(pn) < 2:
        return False
    aliases = _expand_subject_aliases(pn)
    if local_index is not None:
        for e in getattr(local_index, "entities", None) or ():
            names = [str(e.get("ten") or ""), *(str(a) for a in (e.get("aliases") or e.get("cach_goi") or []))]
            for nm in names:
                nmn = norm_vi_key(nm)
                if any(_word_bounded_hit(al, nmn) and nmn == al for al in aliases):
                    return True
        for u in getattr(local_index, "text_units", None) or ():
            if u.get("exclude_from_retrieval") or u.get("is_reference_section"):
                continue
            txt = norm_vi_key(str(u.get("clean_text") or ""))
            if any(_word_bounded_hit(al, txt) for al in aliases):
                return True
        return False
    if explorer is not None and getattr(explorer, "driver", None) is not None:
        if hasattr(explorer, "find_concept_nodes_by_aliases"):
            try:
                nodes = explorer.find_concept_nodes_by_aliases(aliases, limit=6) or []
                for n in nodes:
                    names = [str(n.get("ten") or ""), *(str(a) for a in (n.get("cach_goi") or []))]
                    if any(norm_vi_key(nm) == al for nm in names for al in aliases if nm):
                        return True
            except (OSError, RuntimeError, AttributeError, TypeError, ValueError):
                pass
        try:
            with explorer.driver.session(database=explorer.database) as sess:
                rows = sess.run(
                    """
                    MATCH (u:DoanVanBan)
                    WHERE coalesce(u.exclude_from_retrieval, false) = false
                      AND coalesce(u.is_reference_section, false) = false
                      AND any(al IN $aliases WHERE toLower(coalesce(u.clean_text, '')) CONTAINS al)
                    RETURN u.clean_text AS clean_text LIMIT 40
                    """,
                    aliases=aliases[:6],
                ).data()
                for row in rows:
                    tn = norm_vi_key(str(row.get("clean_text") or ""))
                    if any(_word_bounded_hit(al, tn) for al in aliases):
                        return True
        except (OSError, RuntimeError, AttributeError, TypeError, ValueError):
            pass
    return False


def _match_exact_kg_entities(
    query: str,
    mentioned_entities: list[dict[str, Any]] | None,
    local_index: Any = None,
    explorer: Any = None,
) -> list[dict[str, Any]]:
    """Thu thập thực thể KG khớp bề mặt nguyên cụm (`exact_match=True`, `F-12`), ưu tiên tên chuẩn khớp trực tiếp."""
    out: list[tuple[tuple[int, int, int], dict[str, Any]]] = []
    seen: set[str] = set()
    sources = list(mentioned_entities or [])
    if local_index is not None:
        sources.extend(getattr(local_index, "entities", None) or ())
    elif explorer is not None and getattr(explorer, "driver", None) is not None and hasattr(explorer, "find_inverse_concept_entities"):
        try:
            inv_ents = explorer.find_inverse_concept_entities(
                query,
                labels=(
                    "DieuKienMoiTruong",
                    "SanPhamVatTu",
                    "HoatChatDuongChat",
                    "TrieuChung",
                    "CongDungSanPham",
                    "TaiNguyenGen",
                    "BoPhanCay",
                    "GiaiDoanSinhTruong",
                ),
                allow_single_env=True,
                limit=10,
            ) or []
            sources.extend(inv_ents)
        except TypeError:
            try:
                sources.extend(explorer.find_inverse_concept_entities(query) or [])
            except (OSError, RuntimeError, AttributeError, TypeError, ValueError):
                pass
        except (OSError, RuntimeError, AttributeError, ValueError):
            pass
    qn = norm_vi_key(query or "")
    qm = mask_vi_compound_homonyms(qn)
    for e in sources:
        ek = str(e.get("entity_key") or "").strip()
        if not ek or ek in seen:
            continue
        matched_surf = _is_exact_entity_in_query(query, e)
        if matched_surf:
            seen.add(ek)
            ten = str(e.get("ten") or e.get("ten_chinh") or "")
            ten_n = norm_vi_key(ten)
            hay_ten = qm if len(ten_n.split()) == 1 else qn
            is_canon_exact = 1 if (len(ten_n) >= 2 and _word_bounded_hit(ten_n, hay_ten)) else 0
            sort_key = (is_canon_exact, len(matched_surf), -len(ten_n))
            out.append((
                sort_key,
                {
                    **e,
                    "label": str(e.get("sub_label") or e.get("label") or ""),
                    "ten": ten,
                    "cach_goi": list(e.get("cach_goi") or e.get("aliases") or []),
                },
            ))
    out.sort(key=lambda item: item[0], reverse=True)
    # Longest-span non-overlapping decoding across all matched entities (incl. DiaDanh)
    qn_span = norm_vi_key(query or "")
    qm_span = mask_vi_compound_homonyms(qn_span)
    spans_taken: list[tuple[int, int, str]] = []
    # Sort strictly by span length desc (then canonical exactness, then label priority: DiaDanh > CayTrong > others)
    def _ent_span(ent_obj: dict[str, Any]) -> tuple[int, int] | None:
        best_sp: tuple[int, int] | None = None
        for sf_raw in [ent_obj.get("ten", ""), *(ent_obj.get("cach_goi") or [])]:
            sf_n = norm_vi_key(str(sf_raw or ""))
            if len(sf_n) < 2:
                continue
            hay_sp = qm_span if len(sf_n.split()) == 1 else qn_span
            m_sp = re.search(rf"(?<!\w){re.escape(sf_n)}(?!\w)", hay_sp)
            if m_sp is not None and (best_sp is None or (m_sp.end() - m_sp.start()) > (best_sp[1] - best_sp[0])):
                best_sp = (m_sp.start(), m_sp.end())
        return best_sp

    kept_dedup: list[dict[str, Any]] = []
    sp_candidates: list[tuple[tuple[int, int, int], tuple[int, int] | None, dict[str, Any]]] = []
    for _sk, ent_obj in out:
        sp = _ent_span(ent_obj)
        sp_len = (sp[1] - sp[0]) if sp is not None else 0
        lbl_e = str(ent_obj.get("label") or "")
        lbl_p = 3 if lbl_e == "DiaDanh" else (2 if lbl_e in {"CayTrong", "GiongCay"} else (1 if lbl_e in {"SauBenh", "NhomCay"} else 0))
        sp_candidates.append(((sp_len, lbl_p, int(_sk[0])), sp, ent_obj))
    sp_candidates.sort(key=lambda t: t[0], reverse=True)
    for _key, sp, ent_obj in sp_candidates:
        if sp is not None:
            st, en = sp
            lbl_e = str(ent_obj.get("label") or "")
            if any(
                not (en <= a_st or st >= a_en)
                and (a_lbl == "DiaDanh" or (a_en - a_st) > (en - st) or lbl_e == a_lbl)
                for a_st, a_en, a_lbl in spans_taken
            ):
                continue
            spans_taken.append((st, en, lbl_e))
        kept_dedup.append(ent_obj)
    return kept_dedup


def classify_unanchored_agronomic_query(
    query: str,
    *,
    mentioned_entities: list[dict[str, Any]] | None = None,
    local_index: Any = None,
    explorer: Any = None,
    embed_fn: EmbedFn | None = None,
) -> dict[str, Any] | None:
    """Phân loại truy vấn không neo thực thể đơn lẻ (0-whitelist, kèm đủ 3 rào biên `F-06`/`F-12`/`F-13`)."""
    raw = (query or "").strip()
    qn = norm_vi_key(raw)
    if not qn:
        return None

    concepts = load_agronomic_concepts()
    rel_specs: dict[str, dict[str, Any]] = concepts.get("relation_concepts") or {}
    metric_defs: list[dict[str, Any]] = list(concepts.get("metric_concepts") or [])
    practice_defs: dict[str, dict[str, Any]] = concepts.get("practice_concepts") or {}
    season_defs: list[dict[str, Any]] = list(concepts.get("season_concepts") or [])

    # Guardrail 1 (F-13 / N-19): Banned BVTV active ingredients MUST run ABOVE _has_unmatched_cultivar_code
    banned_hits = detect_banned_bvtv_materials(summary=raw)
    is_def = _is_definitional_query(raw, embed_fn=embed_fn)
    exact_ents = _match_exact_kg_entities(raw, mentioned_entities, local_index=local_index, explorer=explorer)
    umbrella_norms = _get_umbrella_profile_norms()
    profile_ents = [
        e for e in exact_ents
        if str(e.get("label") or "") in _ANCHORED_PROFILE_LABELS
        and norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or "")) not in umbrella_norms
    ]
    has_anchored_profile = bool(profile_ents)

    if banned_hits:
        if is_def and not has_anchored_profile:
            return {"kind": "banned_bvtv_substance_info", "materials": banned_hits}
        return None

    if _has_unmatched_cultivar_code(raw, mentioned_entities or []):
        return None

    # 1) Global banned BVTV catalog — F-04 / N-18: NEVER dump the VN catalog when the user names
    # concrete non-banned material entities, plant/pest anchors, or a foreign jurisdiction (non-VN DiaDanh / region).
    _reg_cqa = load_bvtv_registry()
    _generic_mat_norms = {
        norm_vi_key(str(x))
        for _gk in ("generic_materials", "vague_agro_materials", "non_mat_bare_generic")
        for x in (_reg_cqa.get(_gk) or ())
        if str(x or "").strip()
    } | {
        "thuoc", "hoat chat", "thuoc bvtv", "thuoc bao ve thuc vat", "vat tu", "phan bon",
        "thuốc", "hoạt chất", "thuốc bvtv", "thuốc bảo vệ thực vật", "vật tư", "phân bón",
    }
    _has_concrete_named_material = any(
        str(e.get("label") or "") in {"SanPhamVatTu", "HoatChatDuongChat"}
        and norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or "")) not in _generic_mat_norms
        and len(norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or ""))) >= 3
        for e in exact_ents
    )
    _has_foreign_jurisdiction = bool(
        re.search(
            r"\b(?:châu\s+(?:âu|phi|mỹ|úc|á)|hoa\s+kỳ|nhật\s+bản|trung\s+quốc|hàn\s+quốc|thái\s+lan|ấn\s+độ|úc|nga|eu|usa|fda|epa|who|fao|brazil|canada|indonesia|malaysia|philippines|campuchia|lào)\b",
            qn,
        )
    ) or any(
        str(e.get("label") or "") == "DiaDanh"
        and norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or "")) not in {"việt nam", "vn", "viet nam"}
        and not any(
            norm_vi_key(str(al)) in {"việt nam", "vn", "viet nam"}
            for al in (e.get("cach_goi") or ())
        )
        for e in profile_ents
    )
    _has_plant_or_pest_anchor = any(
        str(e.get("label") or "") in {"CayTrong", "GiongCay", "PhanNhomGiong", "SauBenh", "PhanLoaiSinhHoc", "NhomCay"}
        for e in profile_ents
    )
    if (
        not _has_concrete_named_material
        and not _has_foreign_jurisdiction
        and not _has_plant_or_pest_anchor
        and is_banned_bvtv_catalog_query(raw, embed_fn=embed_fn)
    ):
        return {"kind": "banned_bvtv_catalog"}
    if (
        not _has_concrete_named_material
        and _has_foreign_jurisdiction
        and not _has_plant_or_pest_anchor
        and (
            is_banned_bvtv_catalog_query(raw, embed_fn=embed_fn)
            or (
                bool(re.search(r"\b(?:thuốc|hoạt\s+chất|bvtv|bảo\s+vệ\s+thực\s+vật)\b", qn))
                and bool(re.search(r"\b(?:cấm|bị\s+cấm|loại\s+bỏ|rút\s+khỏi|danh\s+mục\s+cấm)\b", qn))
            )
        )
    ):
        return {"kind": "banned_bvtv_foreign_jurisdiction"}

    is_open = _is_open_enumeration_query(raw, embed_fn=embed_fn)

    # 2) Metric definitions (độ Brix, độ pH đất, độ bền gel, amylose...)
    if is_def and not has_anchored_profile and not _has_concrete_named_material:
        for mdef in metric_defs:
            if any(_word_bounded_hit(norm_vi_key(str(ph)), qn) for ph in (mdef.get("phrases") or ())):
                return {"kind": "concept_definition", "subtype": "metric", "metric": mdef}

    # 3) Relation concept definitions (xen canh, luân canh, gốc ghép, chắn gió...)
    if is_def and not has_anchored_profile and not _has_concrete_named_material:
        for rtype, rspec in rel_specs.items():
            if any(_word_bounded_hit(norm_vi_key(str(ph)), qn) for ph in (rspec.get("phrases") or ())):
                return {"kind": "concept_definition", "subtype": "relation", "rel_types": [rtype], "spec": rspec}

    # 4) Practice concept definitions / comparisons (IPM, thời gian cách ly, bón lót vs bón thúc...)
    if is_def and not has_anchored_profile and not _has_concrete_named_material:
        matched_practices = [
            spec
            for spec in practice_defs.values()
            if any(_word_bounded_hit(norm_vi_key(str(ph)), qn) for ph in (spec.get("phrases") or ()))
        ]
        if matched_practices:
            return {"kind": "concept_definition", "subtype": "practice", "practices": matched_practices}

    # 5) Open relation-centric enumeration across corpus
    if is_open and not has_anchored_profile:
        for rtype in (
            "CO_KY_CHU_PHU",
            "HO_TRO_CHAN_GIO",
            "LAM_GOC_GHEP_CHO",
            "TRUYEN_BOI",
            "KE_NHIEM",
            "XEN_CANH_VOI",
            "LUAN_CANH_VOI",
            "DOI_CHUNG_VOI",
        ):
            rspec = rel_specs.get(rtype) or {}
            if any(_word_bounded_hit(norm_vi_key(str(ph)), qn) for ph in (rspec.get("phrases") or ())):
                target_filter = ""
                if rtype == "CO_KY_CHU_PHU" and _word_bounded_hit("cỏ", qn):
                    target_filter = "cỏ"
                return {
                    "kind": "relation_centric",
                    "rel_types": [rtype],
                    "spec": rspec,
                    "target_filter": target_filter,
                }

    # 6) Open numeric corpus filter
    constraints = parse_numeric_constraints(raw)
    if is_open and constraints and not has_anchored_profile:
        return {"kind": "numeric_corpus_filter", "constraints": constraints}

    # 7) Open season inverse enumeration
    if is_open and not has_anchored_profile:
        matched_seasons = [
            (str(s.get("label") or ""), tuple(str(t) for t in (s.get("terms") or ())))
            for s in season_defs
            if any(_word_bounded_hit(norm_vi_key(str(t)), qn) for t in (s.get("terms") or ()))
        ]
        if matched_seasons:
            return {"kind": "season_inverse", "seasons": matched_seasons}

    # 8) Open environment polarity enumeration ("cây nào chịu được đất phèn?", `F-04`)
    if is_open and not has_anchored_profile:
        env_ents = [e for e in exact_ents if str(e.get("label") or "") == "DieuKienMoiTruong"]
        if env_ents:
            env_surfs = [str(e.get("ten") or "") for e in env_ents]
            pol = detect_environment_polarity(raw, embed_fn=embed_fn, env_surfaces=env_surfs)
            return {"kind": "environment_polarity_enumeration", "env_entities": env_ents, "polarity": pol}

    # 9) General Dual-Path Hybrid GraphRAG for definitional queries ("đất phèn là gì", "biochar là gì",
    # "hiện tượng rụng trái non là gì", "nấm Trichoderma là gì", "thủy canh là gì", "nhà màng là gì")
    if is_def:
        subjects = _extract_concept_subjects(raw)
        if not subjects:
            return None
        # Guardrail 2 (F-06) & Guardrail 3 (F-13): Check anchored profile entities across ALL extracted subjects
        # (so cultivar comparisons like "so sánh lúa ST24 và ST25" and attribute queries stay in Anchored GraphRAG!)
        if profile_ents:
            if not _has_explicit_def_marker(raw):
                return None
            residuals = [_strip_known_entities_and_scaffolds(s, profile_ents) for s in subjects]
            if all(not r for r in residuals):
                # Pure anchored profile entities (e.g. "cây dừa nước là gì", "so sánh lúa ST24 và ST25")
                return None
            if len(subjects) == 1 and residuals[0]:
                residual = residuals[0]
                known_concept_phrases: list[str] = []
                for mdef in metric_defs:
                    known_concept_phrases.extend(str(ph) for ph in (mdef.get("phrases") or ()))
                for rspec in rel_specs.values():
                    known_concept_phrases.extend(str(ph) for ph in (rspec.get("phrases") or ()))
                for pspec in practice_defs.values():
                    known_concept_phrases.extend(str(ph) for ph in (pspec.get("phrases") or ()))
                for sdef in season_defs:
                    known_concept_phrases.extend(str(t) for t in (sdef.get("terms") or ()))
                in_ontology_concepts = any(
                    _word_bounded_hit(norm_vi_key(ph), residual)
                    for ph in known_concept_phrases
                    if norm_vi_key(ph)
                )
                if in_ontology_concepts:
                    return None
                if _has_corpus_hit(residual, local_index=local_index, explorer=explorer):
                    return None
                # Attribute-ownership queries ("<thuộc tính X> của <thực thể neo> là gì?") must stay in Anchored GraphRAG
                # when at least one content token of the attribute phrase exists in the corpus (avoids false Tier-C refusals).
                if re.search(r"(?<!\w)(?:của|cua)(?!\w)", qn):
                    res_toks = [t for t in re.findall(r"[^\W\d_]{3,}", residual) if t != residual]
                    if any(_has_corpus_hit(tok, local_index=local_index, explorer=explorer) for tok in res_toks[:5]):
                        return None
                return {
                    "kind": "open_concept_rag",
                    "subjects": [residual],
                    "tier_override": "tier_c_not_found",
                }
            # Multi-clause entity-anchored queries (e.g. "Bưởi da xanh thuộc họ thực vật nào và danh pháp khoa học là gì?")
            # must stay in Anchored GraphRAG rather than falling through to open concept definition lookup.
            return None
        return {
            "kind": "open_concept_rag",
            "subjects": subjects,
            "concept_entities": [e for e in exact_ents if str(e.get("label") or "") in _CONCEPT_KG_LABELS],
        }

    return None


def _entity_stub_from_edge(key: str, name: str, labels: list[str]) -> dict[str, Any]:
    return {
        "entity_key": key,
        "label": labels[0] if labels else "ThucThe",
        "ten": name,
        "cach_goi": [],
    }


def _build_local_excerpts(
    local_index: Any,
    *,
    unit_ids: list[str] | None = None,
    keywords: list[str] | None = None,
    limit: int = 8,
) -> list[dict[str, Any]]:
    if local_index is None:
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    kw_low = [norm_vi_key(k) for k in (keywords or []) if k]

    def _push(u: dict[str, Any]) -> None:
        uid = str(u.get("unit_id") or "").strip()
        txt = str(u.get("clean_text") or "").strip()
        if not uid or not txt or uid in seen or u.get("exclude_from_retrieval") or u.get("is_reference_section"):
            return
        seen.add(uid)
        sents = [s.strip() for s in _SENT_BOUNDARY_RE.split(txt) if not _is_ocr_table_fragment(s.strip())]
        quote = ""
        if kw_low:
            for s in sents:
                sn = norm_vi_key(s)
                if any(_word_bounded_hit(k, sn) for k in kw_low):
                    quote = s[:320]
                    break
        if not quote and sents:
            quote = sents[0][:320]
        elif not quote:
            quote = txt[:240].strip()
        out.append({
            "unit_id": uid,
            "page_id": u.get("page_id"),
            "page_title": str(u.get("page_title") or "Tài liệu gốc WikiCrop"),
            "section_path": str(u.get("heading_path") or u.get("section_path") or ""),
            "unit_index": u.get("order_index"),
            "quotes": [quote] if quote else [],
            "full_text": txt,
            "excerpt_origin": "retrieved_passage",
            "score": None,
            "related_facts": [],
        })

    uid_map = {str(u.get("unit_id") or ""): u for u in (getattr(local_index, "text_units", None) or [])}
    for uid in unit_ids or []:
        u = uid_map.get(str(uid))
        if u is not None:
            _push(u)
            if len(out) >= limit:
                return out
    if kw_low and len(out) < limit:
        for u in getattr(local_index, "text_units", None) or []:
            tn = norm_vi_key(str(u.get("clean_text") or ""))
            if any(_word_bounded_hit(k, tn) for k in kw_low):
                _push(u)
                if len(out) >= limit:
                    return out
    return out


def _citations_from_excerpts(excerpts: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {
            "source_id": str(ex.get("unit_id") or ""),
            "page_title": str(ex.get("page_title") or ""),
            "quote": str(((ex.get("quotes") or [""])[0]) or ""),
        }
        for ex in excerpts[:6]
        if ex.get("unit_id")
    ]


def _pick_matching_sentences(
    texts: list[str],
    keywords: list[str],
    *,
    limit: int = 3,
    prefer_general: bool = False,
) -> list[str]:
    kw_n = [norm_vi_key(k) for k in keywords if k]
    disc_cfg = load_agronomic_concepts().get("definitional_discourse_prototypes") or {}
    disc_groups = {
        str(k): tuple(str(p) for p in (v.get("prototypes_vi") or ()) if str(p).strip())
        for k, v in disc_cfg.items()
        if isinstance(v, dict)
    }
    # Pre-rank candidate sentences deterministically and only run E5+R2 discourse scoring on top 8 (CPU-friendly)
    raw_cands: list[tuple[int, int, str]] = []
    seen_s: set[str] = set()
    for t in texts:
        for raw_s in _SENT_BOUNDARY_RE.split(str(t or "")):
            s = re.sub(r"\s+", " ", raw_s).strip()
            if _is_ocr_table_fragment(s) or len(s) > 380:
                continue
            sn = norm_vi_key(s)
            if sn in seen_s or not any(_word_bounded_hit(k, sn) for k in kw_n):
                continue
            seen_s.add(sn)
            hit_cnt = sum(1 for k in kw_n if _word_bounded_hit(k, sn))
            raw_cands.append((hit_cnt, -len(s), s))
    raw_cands.sort(reverse=True)
    cands: list[tuple[float, int, int, str]] = []
    for hit_cnt, neg_len, s in raw_cands[:8]:
        def_score = 0.0
        if prefer_general and disc_groups:
            sc_map, _ = score_named_prototype_groups(
                norm_vi_key(s), disc_groups, cache_namespace="def_discourse_v75", top_k=1, use_r2=True
            )
            def_score = float(sc_map.get("definitional_predicate", 0.0)) - float(
                sc_map.get("application_or_tabular_predicate", 0.0)
            )
        cands.append((def_score, hit_cnt, neg_len, s))
    cands.sort(reverse=True)
    return [c[3] for c in cands[:limit]]


def _collect_edges(
    rel_types: list[str],
    *,
    target_filter: str = "",
    target_keys: set[str] | None = None,
    explorer: Any = None,
    local_index: Any = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    edges: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and hasattr(explorer, "get_edges_by_rel_types"):
        try:
            raw_edges = list(
                explorer.get_edges_by_rel_types(
                    rel_types,
                    target_filter=target_filter,
                    target_keys=target_keys,
                    limit=limit,
                )
                or []
            )
        except TypeError:
            raw_edges = list(explorer.get_edges_by_rel_types(rel_types, target_filter=target_filter, limit=limit) or [])
        if target_keys is not None:
            edges = [
                e for e in raw_edges
                if str(e.get("dst_key") or "").strip() in target_keys
                or str(e.get("src_key") or "").strip() in target_keys
            ]
        else:
            edges = raw_edges
    if not edges and local_index is not None:
        rset = set(rel_types)
        tf_n = norm_vi_key(target_filter)
        seen_sig: set[tuple[str, str, str]] = set()
        for r in getattr(local_index, "relationships", None) or []:
            rt = str(r.get("rel_type") or "")
            if rt not in rset:
                continue
            sk = str(r.get("src_key") or "").strip()
            dk = str(r.get("dst_key") or "").strip()
            sn = str(r.get("src_name") or "").strip()
            dn = str(r.get("dst_name") or "").strip()
            if not sk or not dk or not sn or not dn or sk == dk:
                continue
            if target_keys is not None and dk not in target_keys and sk not in target_keys:
                continue
            if tf_n and tf_n not in norm_vi_key(dn) and tf_n not in norm_vi_key(sn):
                continue
            sig = (sk, rt, dk)
            if sig in seen_sig:
                continue
            seen_sig.add(sig)
            edges.append({
                "src_key": sk,
                "src_name": sn,
                "src_labels": list(r.get("src_labels") or []),
                "rel_type": rt,
                "dst_key": dk,
                "dst_name": dn,
                "dst_labels": list(r.get("dst_labels") or []),
                "unit_id": str(r.get("unit_id") or ""),
                "quote": str(r.get("quote") or ""),
            })
            if limit is not None and len(edges) >= limit:
                break
    return edges


def _run_banned_bvtv_substance_info(
    plan: dict[str, Any],
    *,
    explorer: Any = None,
    local_index: Any = None,
) -> dict[str, Any]:
    """Hồ sơ pháp lý cho câu hỏi định nghĩa hoạt chất BVTV cấm có 0 text_units (`F-13`)."""
    banned = [str(m) for m in (plan.get("materials") or []) if str(m).strip()]
    warn_txt = format_banned_bvtv_warning({
        "regulatory_status": "banned_or_withdrawn_vn",
        "banned_materials": banned,
    })
    reg = load_bvtv_registry()
    circ = str(reg.get("default_circular") or "75/2025/TT-BNNMT")
    lead = (
        f"Theo danh mục pháp lý thuốc BVTV cập nhật trong WikiCrop ({circ}), "
        f"{', '.join(banned)} là hoạt chất thuộc diện bị cấm, rút khỏi danh mục hoặc đang lộ trình loại bỏ khỏi lưu hành tại Việt Nam."
    )
    summary_paras = [lead] + ([warn_txt] if warn_txt else [])
    key_specs = [
        {"subject": b, "label": "Tình trạng pháp lý", "value": f"Cấm / rút đăng ký hoặc lộ trình loại bỏ tại Việt Nam ({circ})"}
        for b in banned
    ]
    kg_facts: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and hasattr(explorer, "get_banned_material_facts"):
        kg_facts = list(explorer.get_banned_material_facts(banned, limit=8) or [])
    elif local_index is not None:
        bases = [re.sub(r"\s*\(.*?\)\s*", "", b).strip().lower() for b in banned]
        kg_facts = [
            f
            for f in (getattr(local_index, "facts", None) or [])
            if str(f.get("regulatory_status") or "") == "banned_or_withdrawn_vn"
            and any(bs in " ".join(str(x).lower() for x in (f.get("banned_materials") or [])) for bs in bases if bs)
        ][:8]
    uids = [
        str(ev.get("unit_id") or "")
        for f in kg_facts
        for ev in (f.get("evidence") or [])
        if isinstance(ev, dict) and ev.get("unit_id")
    ]
    excerpts: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and kg_facts and hasattr(explorer, "enrich_source_excerpts"):
        excerpts = explorer.enrich_source_excerpts([], kg_facts[:6], [], max_excerpts=4)
    elif local_index is not None and uids:
        excerpts = _build_local_excerpts(local_index, unit_ids=uids, limit=4)
    return {
        "status": "answered",
        "mode_used": "local",
        "graph_mode": "empty",
        "primary_entity_key": "",
        "entities": [],
        "relationships": [],
        "facts": [],
        "summary_paragraphs": summary_paras,
        "key_specs": key_specs,
        "answer_points": summary_paras,
        "answer": " ".join(summary_paras),
        "source_excerpts": excerpts,
        "citations": _citations_from_excerpts(excerpts),
    }


def _run_banned_bvtv_catalog(
    *,
    explorer: Any = None,
    local_index: Any = None,
) -> dict[str, Any] | None:
    reg = load_bvtv_registry()
    groups = list(reg.get("banned_or_withdrawn") or [])
    if not groups:
        return None
    circ = str(reg.get("default_circular") or "75/2025/TT-BNNMT")
    eff = str(reg.get("default_effective_date") or "2026-02-10")

    prohibited_names: list[str] = []
    withdrawn_names: list[str] = []
    phase_out_names: list[str] = []
    key_specs: list[dict[str, str]] = []
    seen_active: set[str] = set()

    for grp in groups:
        if not isinstance(grp, dict):
            continue
        active = str(grp.get("active_ingredient") or "").strip()
        if not active or active.lower() in seen_active:
            continue
        seen_active.add(active.lower())
        tier = str(grp.get("legal_tier") or "withdrawn_not_permitted")
        g_circ = str(grp.get("circular_id") or circ)
        deadline = str(grp.get("phase_out_deadline") or "").strip()
        annex = str(grp.get("annex_ref") or "").strip()
        brands: list[str] = []
        for ent in grp.get("entries") or []:
            lbl = str((ent or {}).get("label") or "").strip()
            for br in re.findall(r"\(([^)]+)\)", lbl):
                bs = br.strip()
                if bs and bs not in brands:
                    brands.append(bs)
        disp = f"{active} ({', '.join(brands[:2])})" if brands else active
        if tier in {"phase_out_scheduled", "transitional_phase_out"} or deadline:
            phase_out_names.append(active)
            status_val = f"Lộ trình loại bỏ (hạn sử dụng: {deadline or 'theo quy định'}) — {g_circ}"
        elif tier == "prohibited_annex2":
            prohibited_names.append(active)
            status_val = f"Cấm sử dụng tuyệt đối — {g_circ}" + (f" ({annex})" if annex else " (Phụ lục II)")
        else:
            withdrawn_names.append(active)
            status_val = f"Đã loại bỏ / rút khỏi danh mục được phép tại Việt Nam — {g_circ}" + (f" ({annex})" if annex else "")
        key_specs.append({"subject": disp, "label": "Tình trạng pháp lý", "value": status_val})

    kg_facts: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and hasattr(explorer, "get_all_banned_material_facts"):
        kg_facts = list(explorer.get_all_banned_material_facts(limit=25) or [])
    if not kg_facts and local_index is not None:
        kg_facts = [
            f
            for f in (getattr(local_index, "facts", None) or [])
            if str(f.get("regulatory_status") or "") == "banned_or_withdrawn_vn"
            and not f.get("source_quarantined")
        ][:25]

    ex_uids = [
        str(ev.get("unit_id") or "")
        for f in kg_facts
        for ev in (f.get("evidence") or [])
        if isinstance(ev, dict) and ev.get("unit_id")
    ]
    excerpts: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and kg_facts:
        excerpts = explorer.enrich_source_excerpts([], kg_facts[:10], [], max_excerpts=8)
    if not excerpts and local_index is not None and ex_uids:
        excerpts = _build_local_excerpts(local_index, unit_ids=ex_uids, limit=8)

    summary_paras = [
        f"Theo danh mục pháp lý thuốc BVTV cập nhật trong WikiCrop (căn cứ {circ}, hiệu lực {eff}), hiện ghi nhận {len(seen_active)} hoạt chất bị cấm, đã loại bỏ hoặc đang trong lộ trình loại bỏ khỏi lưu hành tại Việt Nam.",
    ]
    if prohibited_names:
        summary_paras.append(
            f"Các hoạt chất cấm sử dụng tuyệt đối — Phụ lục II ({len(prohibited_names)} hoạt chất): {', '.join(prohibited_names)}."
        )
    if withdrawn_names:
        summary_paras.append(
            f"Các hoạt chất đã loại bỏ / rút khỏi danh mục được phép ({len(withdrawn_names)} hoạt chất): {', '.join(withdrawn_names)}."
        )
    if phase_out_names:
        summary_paras.append(
            f"Các hoạt chất thuộc diện lộ trình loại bỏ ({len(phase_out_names)} hoạt chất): {', '.join(phase_out_names)}."
        )
    if kg_facts:
        summary_paras.append(
            f"Trên đồ thị tri thức WikiCrop hiện có {len(kg_facts)} hướng dẫn tài liệu gốc liên quan đến các hoạt chất trên đã được gắn cảnh báo pháp lý (không khuyến nghị sử dụng)."
        )
    summary_paras.append(
        "Lưu ý phạm vi: danh sách trên phản ánh các hoạt chất đã được số hóa trong WikiCrop và có thể chưa bao quát toàn bộ văn bản pháp quy; vui lòng đối chiếu phụ lục chính thức của Thông tư 75/2025/TT-BNNMT khi tra cứu pháp lý."
    )

    formatted_facts = [
        {
            "fact_id": f.get("fact_id"),
            "fact_type": f.get("fact_type"),
            "subject_name": f.get("subject_name") or "",
            "regulatory_status": f.get("regulatory_status", "banned_or_withdrawn_vn"),
            "banned_materials": f.get("banned_materials") or [],
            "formatted": f"{f.get('subject_name') or 'Tài liệu gốc'}: {', '.join(str(x) for x in (f.get('banned_materials') or []) if x)}",
            "evidence": f.get("evidence") or [],
        }
        for f in kg_facts[:15]
    ]

    return {
        "status": "answered",
        "mode_used": "global",
        "graph_mode": "empty",
        "primary_entity_key": "",
        "entities": [],
        "relationships": [],
        "facts": formatted_facts,
        "summary_paragraphs": summary_paras,
        "key_specs": key_specs,
        "answer_points": summary_paras,
        "answer": " ".join(summary_paras),
        "source_excerpts": excerpts,
        "citations": _citations_from_excerpts(excerpts),
    }


def _run_relation_centric(
    plan: dict[str, Any],
    *,
    explorer: Any = None,
    local_index: Any = None,
    as_definition: bool = False,
) -> dict[str, Any] | None:
    rel_specs: dict[str, dict[str, Any]] = load_agronomic_concepts().get("relation_concepts") or {}
    rel_types = list(plan.get("rel_types") or [])
    spec = plan.get("spec") or rel_specs.get(rel_types[0] if rel_types else "", {})
    target_filter = str(plan.get("target_filter") or "")
    edges = _collect_edges(rel_types, target_filter=target_filter, explorer=explorer, local_index=local_index, limit=None)
    if not edges:
        return None

    by_src: dict[str, list[str]] = {}
    ents_map: dict[str, dict[str, Any]] = {}
    edge_uids: list[str] = []
    for e in edges:
        sn, dn = str(e["src_name"]), str(e["dst_name"])
        by_src.setdefault(sn, [])
        if dn not in by_src[sn]:
            by_src[sn].append(dn)
        ents_map.setdefault(e["src_key"], _entity_stub_from_edge(e["src_key"], sn, e.get("src_labels") or []))
        ents_map.setdefault(e["dst_key"], _entity_stub_from_edge(e["dst_key"], dn, e.get("dst_labels") or []))
        if e.get("unit_id"):
            edge_uids.append(str(e["unit_id"]))

    verb_vi = str(spec.get("verb_vi") or "liên quan đến")
    label_vi = str(spec.get("label_vi") or "Đối tượng liên kết")
    doc_kws = list(spec.get("doc_keywords") or [])

    summary_paras: list[str] = []
    if as_definition and spec.get("intro_vi"):
        summary_paras.append(str(spec["intro_vi"]))
        if local_index is not None and doc_kws:
            step_txts = [
                str(f.get("summary") or "")
                for f in (getattr(local_index, "facts", None) or [])
                if f.get("fact_type") == "BuocCanhTac"
                and any(k in norm_vi_key(str(f.get("summary") or "")) for k in doc_kws)
            ]
            picked_defs = _pick_matching_sentences(step_txts, doc_kws, limit=1, prefer_general=True)
            if picked_defs:
                summary_paras.append(f"Ví dụ áp dụng trong WikiCrop: {picked_defs[0]}")

    pair_bits = [f"{sn} ({', '.join(dsts[:6])})" for sn, dsts in list(by_src.items())[:14]]
    filter_note = f" lọc theo «{target_filter}»" if target_filter else ""
    summary_paras.append(
        f"Trong WikiCrop hiện ghi nhận {len(edges)} cặp quan hệ {verb_vi}{filter_note} trên {len(by_src)} đối tượng chính: {'; '.join(pair_bits)}."
    )

    key_specs = [
        {"subject": sn, "label": label_vi, "value": ", ".join(dsts[:10])}
        for sn, dsts in list(by_src.items())[:25]
    ]

    excerpts: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and edge_uids:
        excerpts = explorer.enrich_source_excerpts(
            [{"source_id": uid, "page_title": "", "quote": ""} for uid in dict.fromkeys(edge_uids[:10])],
            [],
            [],
            max_excerpts=8,
        )
    if not excerpts and local_index is not None:
        excerpts = _build_local_excerpts(local_index, unit_ids=list(dict.fromkeys(edge_uids[:10])), keywords=doc_kws, limit=8)

    draw_edges = [
        {
            "src_key": e["src_key"],
            "src_name": e["src_name"],
            "src_labels": e.get("src_labels") or [],
            "rel_type": e["rel_type"],
            "dst_key": e["dst_key"],
            "dst_name": e["dst_name"],
            "dst_labels": e.get("dst_labels") or [],
        }
        for e in edges
    ]
    used_keys = {k for e in draw_edges for k in (e["src_key"], e["dst_key"])}
    draw_ents = [ents_map[k] for k in ents_map if k in used_keys]

    return {
        "status": "answered",
        "mode_used": "global",
        "graph_mode": "analytical_ranking",
        "primary_entity_key": "",
        "entities": draw_ents,
        "relationships": draw_edges,
        "facts": [],
        "summary_paragraphs": summary_paras,
        "key_specs": key_specs,
        "answer_points": summary_paras,
        "answer": " ".join(summary_paras),
        "source_excerpts": excerpts,
        "citations": _citations_from_excerpts(excerpts),
    }


def _run_environment_polarity_enum(
    plan: dict[str, Any],
    *,
    explorer: Any = None,
    local_index: Any = None,
) -> dict[str, Any] | None:
    """Liệt kê cây/giống theo đúng cực tính môi trường (`F-04`: tách bạch THICH_HOP_VOI vs NHAY_CAM_VOI)."""
    env_ents = list(plan.get("env_entities") or [])
    pol = str(plan.get("polarity") or "neutral_info")
    if not env_ents:
        return None
    base_name = str(env_ents[0].get("ten") or "").strip()
    env_keys = {str(e.get("entity_key") or "") for e in env_ents if e.get("entity_key")}
    # Expand child environment variants containing the base phrase (e.g. "đất phèn nhẹ", "đất phèn nặng", "đất phèn mặn")
    base_n = norm_vi_key(base_name)
    if local_index is not None and len(base_n) >= 4:
        for e in getattr(local_index, "entities", None) or ():
            if str(e.get("sub_label") or e.get("label") or "") == "DieuKienMoiTruong":
                tn = norm_vi_key(str(e.get("ten") or ""))
                if _word_bounded_hit(base_n, tn) and e.get("entity_key"):
                    env_keys.add(str(e["entity_key"]))
    elif explorer is not None and getattr(explorer, "driver", None) is not None and len(base_n) >= 4 and hasattr(explorer, "find_concept_nodes_by_aliases"):
        try:
            sub_envs = explorer.find_concept_nodes_by_aliases([base_n], labels=("DieuKienMoiTruong",), limit=20) or []
            for e in sub_envs:
                tn = norm_vi_key(str(e.get("ten") or ""))
                if _word_bounded_hit(base_n, tn) and e.get("entity_key"):
                    env_keys.add(str(e["entity_key"]))
        except (OSError, RuntimeError, AttributeError, TypeError, ValueError):
            pass

    pol_cfg = load_agronomic_concepts().get("polarity_prototypes") or {}
    pos_rts = list((pol_cfg.get("positive_tolerance") or {}).get("rel_types") or ["THICH_HOP_VOI", "CHIU_DUOC", "CHONG_CHIU", "KHANG"])
    neg_rts = list((pol_cfg.get("negative_sensitivity") or {}).get("rel_types") or ["NHAY_CAM_VOI", "NHIEM"])

    if pol == "positive_tolerance":
        want_rts = pos_rts
    elif pol == "negative_sensitivity":
        want_rts = neg_rts
    else:
        want_rts = [*pos_rts, *neg_rts]

    edges = _collect_edges(want_rts, target_keys=env_keys, explorer=explorer, local_index=local_index, limit=None)
    if not edges:
        return None

    pos_items: dict[str, str] = {}
    neg_items: dict[str, str] = {}
    draw_edges: list[dict[str, Any]] = []
    ents_map: dict[str, dict[str, Any]] = {}
    edge_uids: list[str] = []
    for e in edges:
        rt = str(e.get("rel_type") or "")
        sn = str(e.get("src_name") or "").strip()
        dn = str(e.get("dst_name") or "").strip()
        sk = str(e.get("src_key") or "").strip()
        dk = str(e.get("dst_key") or "").strip()
        if not sn or not sk or not dk:
            continue
        if rt in pos_rts:
            if pol == "negative_sensitivity":
                continue
            pos_items.setdefault(sn, f"{rt} -> {dn}")
        elif rt in neg_rts:
            if pol == "positive_tolerance":
                continue
            neg_items.setdefault(sn, f"{rt} -> {dn}")
        else:
            continue
        draw_edges.append({
            "src_key": sk, "src_name": sn, "src_labels": e.get("src_labels") or ["GiongCay"],
            "rel_type": rt,
            "dst_key": dk, "dst_name": dn, "dst_labels": e.get("dst_labels") or ["DieuKienMoiTruong"],
        })
        ents_map.setdefault(sk, _entity_stub_from_edge(sk, sn, e.get("src_labels") or ["GiongCay"]))
        ents_map.setdefault(dk, _entity_stub_from_edge(dk, dn, e.get("dst_labels") or ["DieuKienMoiTruong"]))
        if e.get("unit_id"):
            edge_uids.append(str(e["unit_id"]))

    summary_paras: list[str] = []
    key_specs: list[dict[str, str]] = []
    if pos_items and pol != "negative_sensitivity":
        p_names = sorted(pos_items.keys(), key=norm_vi_key)[:25]
        summary_paras.append(
            f"Trong WikiCrop, các cây trồng / giống ghi nhận thích hợp hoặc chịu được {base_name} ({len(pos_items)} kết quả) gồm: {', '.join(p_names)}."
        )
        for nm in p_names[:20]:
            key_specs.append({"subject": nm, "label": "Thích nghi / chịu đựng", "value": base_name})
    if neg_items and pol != "positive_tolerance":
        n_names = sorted(neg_items.keys(), key=norm_vi_key)[:20]
        summary_paras.append(
            f"Các cây trồng / giống ghi nhận nhạy cảm / mẫn cảm với {base_name} ({len(neg_items)} kết quả) gồm: {', '.join(n_names)}."
        )
        for nm in n_names[:15]:
            key_specs.append({"subject": nm, "label": "Nhạy cảm / hạn chế", "value": base_name})

    if not summary_paras:
        return None
    excerpts: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and edge_uids and hasattr(explorer, "enrich_source_excerpts"):
        excerpts = explorer.enrich_source_excerpts(
            [{"source_id": uid, "page_title": "", "quote": ""} for uid in dict.fromkeys(edge_uids[:10])],
            [],
            [],
            max_excerpts=8,
        )
    elif local_index is not None:
        excerpts = _build_local_excerpts(local_index, unit_ids=list(dict.fromkeys(edge_uids[:10])), keywords=[base_name], limit=8)
    return {
        "status": "answered",
        "mode_used": "global",
        "graph_mode": "analytical_ranking",
        "primary_entity_key": "",
        "entities": list(ents_map.values()),
        "relationships": draw_edges,
        "facts": [],
        "summary_paragraphs": summary_paras,
        "key_specs": key_specs,
        "answer_points": summary_paras,
        "answer": " ".join(summary_paras),
        "source_excerpts": excerpts,
        "citations": _citations_from_excerpts(excerpts),
    }


def _run_metric_definition(
    plan: dict[str, Any],
    *,
    explorer: Any = None,
    local_index: Any = None,
) -> dict[str, Any] | None:
    mdef = plan.get("metric") or {}
    name_vi = str(mdef.get("name_vi") or "")
    summ = str(mdef.get("summary_vi") or "")
    trait_kws = list(mdef.get("trait_keywords") or [])
    trait_fams = list(mdef.get("trait_families") or [])
    scale_id = str(mdef.get("scale_id") or "")

    summary_paras = [summ] if summ else []
    key_specs: list[dict[str, str]] = []

    if scale_id:
        for sc in load_agronomic_scales():
            if str(sc.get("scale_id") or "") != scale_id:
                continue
            range_lbl = str(sc.get("range_label") or sc.get("standard") or "")
            if range_lbl:
                summary_paras.append(f"Chuẩn tham chiếu trong WikiCrop: {range_lbl}.")
            for lv in sc.get("levels") or []:
                lo, hi = lv.get("min"), lv.get("max")
                lbl = str(lv.get("label_vi") or "").strip()
                plain = str(lv.get("plain_vi") or "").strip()
                rng_txt = f"{lo}" if lo == hi else f"{lo}–{hi}"
                key_specs.append({"subject": name_vi, "label": f"Mức {rng_txt}", "value": f"{lbl} ({plain})" if plain else lbl})
            break

    obs_rows: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and hasattr(explorer, "get_trait_metric_examples"):
        obs_rows = list(explorer.get_trait_metric_examples(trait_kws, trait_families=trait_fams, limit=24) or [])
    if not obs_rows and local_index is not None:
        for f in getattr(local_index, "facts", None) or []:
            if f.get("fact_type") != "QuanSatTinhTrang" or f.get("source_quarantined"):
                continue
            tn = norm_vi_key(str(f.get("trait_name") or ""))
            tf = str(f.get("trait_family") or "")
            rv = str(f.get("raw_value") or "").strip()
            if not rv:
                continue
            kw_hit = any(_word_bounded_hit(norm_vi_key(k), tn) for k in trait_kws)
            if kw_hit and (not trait_fams or tf in trait_fams or len(trait_kws[0]) >= 3):
                obs_rows.append(f)
                if len(obs_rows) >= 24:
                    break

    seen_subj: set[str] = set()
    sample_bits: list[str] = []
    ex_uids: list[str] = []
    for f in obs_rows:
        sn = str(f.get("subject_name") or "").strip()
        tn = str(f.get("trait_name") or name_vi).strip()
        rv = str(f.get("raw_value") or "").strip()
        ur = str(f.get("unit_raw") or "").strip()
        val = f"{rv} {ur}".strip() if (ur and ur.lower() not in rv.lower()) else rv
        if not sn or not val or sn.lower() in seen_subj:
            continue
        seen_subj.add(sn.lower())
        sample_bits.append(f"{sn} ({val})")
        key_specs.append({"subject": sn, "label": tn, "value": val})
        for ev in f.get("evidence") or []:
            if isinstance(ev, dict) and ev.get("unit_id"):
                ex_uids.append(str(ev["unit_id"]))
        if len(sample_bits) >= 8:
            break

    if sample_bits:
        summary_paras.append(f"Ví dụ ghi nhận thực tế trong WikiCrop: {'; '.join(sample_bits)}.")

    excerpts: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and obs_rows:
        excerpts = explorer.enrich_source_excerpts([], obs_rows[:8], [], max_excerpts=6)
    elif local_index is not None:
        excerpts = _build_local_excerpts(local_index, unit_ids=ex_uids, keywords=list(trait_kws), limit=6)

    if not summary_paras and not key_specs:
        return None
    return {
        "status": "answered" if (obs_rows or scale_id) else "partial",
        "mode_used": "local",
        "graph_mode": "empty",
        "primary_entity_key": "",
        "entities": [],
        "relationships": [],
        "facts": [],
        "summary_paragraphs": summary_paras,
        "key_specs": key_specs[:20],
        "answer_points": summary_paras,
        "answer": " ".join(summary_paras),
        "source_excerpts": excerpts,
        "citations": _citations_from_excerpts(excerpts),
    }


def _run_practice_definition(
    plan: dict[str, Any],
    *,
    explorer: Any = None,
    local_index: Any = None,
) -> dict[str, Any] | None:
    practices = list(plan.get("practices") or [])
    if not practices:
        return None

    summary_paras: list[str] = []
    key_specs: list[dict[str, str]] = []
    all_kws: list[str] = []
    all_uids: list[str] = []
    used_facts: list[dict[str, Any]] = []

    for pspec in practices:
        pname = str(pspec.get("name_vi") or "").strip()
        pkws = [str(k) for k in (pspec.get("doc_keywords") or []) if k]
        pphases = [str(p) for p in (pspec.get("phases") or []) if p]
        all_kws.extend(pkws)

        ev_facts: list[dict[str, Any]] = []
        ev_texts: list[str] = []
        if explorer is not None and getattr(explorer, "driver", None) is not None and hasattr(explorer, "get_practice_concept_evidence"):
            got = explorer.get_practice_concept_evidence(pkws, phases=pphases, limit=18) or {}
            ev_facts = list(got.get("facts") or [])
            ev_texts = [str(u.get("clean_text") or "") for u in (got.get("units") or []) if u.get("clean_text")]
            for u in got.get("units") or []:
                if u.get("unit_id"):
                    all_uids.append(str(u["unit_id"]))
        if not ev_facts and local_index is not None:
            for f in getattr(local_index, "facts", None) or []:
                if f.get("source_quarantined") or f.get("fact_type") not in {"BuocCanhTac", "HuongDanDacTri"}:
                    continue
                blob = norm_vi_key(f"{f.get('summary') or ''} {f.get('timing_text') or ''} {f.get('dosage_text') or ''}")
                if any(_word_bounded_hit(k, blob) for k in pkws):
                    ev_facts.append(f)
                    if len(ev_facts) >= 18:
                        break
            for u in getattr(local_index, "text_units", None) or []:
                ut = str(u.get("clean_text") or "")
                if any(_word_bounded_hit(k, norm_vi_key(ut)) for k in pkws):
                    ev_texts.append(ut)
                    if u.get("unit_id"):
                        all_uids.append(str(u["unit_id"]))
                    if len(ev_texts) >= 10:
                        break

        all_candidate_texts = [
            *ev_texts,
            *(str(f.get("summary") or f.get("timing_text") or "") for f in ev_facts),
        ]
        picked = _pick_matching_sentences(all_candidate_texts, pkws, limit=2, prefer_general=True)
        if not picked:
            continue
        used_facts.extend(ev_facts[:4])
        if len(practices) >= 2:
            summary_paras.append(f"{pname}: {' '.join(picked)}")
        else:
            summary_paras.append(f"Theo tài liệu WikiCrop về {pname}: {' '.join(picked)}")

        seen_sub: set[str] = set()
        for f in ev_facts:
            sn = str(f.get("subject_name") or "").strip()
            sm = str(f.get("summary") or f.get("timing_text") or "").strip()
            if not sn or not sm or sn.lower() in seen_sub:
                continue
            seen_sub.add(sn.lower())
            key_specs.append({"subject": pname, "label": f"Áp dụng trên {sn}", "value": sm[:260]})
            for ev in f.get("evidence") or []:
                if isinstance(ev, dict) and ev.get("unit_id"):
                    all_uids.append(str(ev["unit_id"]))
            if len(seen_sub) >= 4:
                break

    if not summary_paras:
        return None

    excerpts: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and (used_facts or all_uids):
        excerpts = explorer.enrich_source_excerpts(
            [{"source_id": uid, "page_title": "", "quote": ""} for uid in dict.fromkeys(all_uids[:8])],
            used_facts[:8],
            [],
            max_excerpts=6,
        )
    elif local_index is not None:
        excerpts = _build_local_excerpts(local_index, unit_ids=list(dict.fromkeys(all_uids[:8])), keywords=all_kws, limit=6)

    return {
        "status": "answered",
        "mode_used": "local",
        "graph_mode": "empty",
        "primary_entity_key": "",
        "entities": [],
        "relationships": [],
        "facts": [],
        "summary_paragraphs": summary_paras,
        "key_specs": key_specs,
        "answer_points": summary_paras,
        "answer": " ".join(summary_paras),
        "source_excerpts": excerpts,
        "citations": _citations_from_excerpts(excerpts),
    }


def _run_numeric_corpus_filter(
    plan: dict[str, Any],
    query: str,
    *,
    explorer: Any = None,
    local_index: Any = None,
) -> dict[str, Any] | None:
    constraints = list(plan.get("constraints") or [])
    if not constraints:
        return None
    fam_map = load_agronomic_concepts().get("metric_trait_family_map") or {}
    all_fams: list[str] = []
    all_kws: list[str] = []
    for c_item in constraints:
        h = str(c_item.get("metric_hint") or "")
        for fm in fam_map.get(h) or []:
            if str(fm) not in all_fams:
                all_fams.append(str(fm))
        if h in {"ph", "brix"} and h not in all_kws:
            all_kws.append(h)

    cand_facts: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and hasattr(explorer, "get_trait_metric_examples"):
        if len(constraints) == 1:
            cand_facts = list(
                explorer.get_trait_metric_examples(all_kws, trait_families=all_fams or None, limit=250) or []
            )
        else:
            for c_item in constraints:
                h = str(c_item.get("metric_hint") or "")
                c_fams = [str(x) for x in (fam_map.get(h) or [])] or None
                c_kws = [h] if h in {"ph", "brix"} else []
                cand_facts.extend(
                    list(explorer.get_trait_metric_examples(c_kws, trait_families=c_fams, limit=250) or [])
                )
    if not cand_facts and local_index is not None:
        cand_facts = [
            f
            for f in (getattr(local_index, "facts", None) or [])
            if f.get("fact_type") == "QuanSatTinhTrang"
            and not f.get("source_quarantined")
            and (
                not all_fams
                or str(f.get("trait_family") or "") in all_fams
                or any(_word_bounded_hit(kw, norm_vi_key(str(f.get("trait_name") or ""))) for kw in all_kws)
            )
        ]

    # N-21: Group observations by subject_key and require AND across ALL constraints (e.g. yield AND duration)
    by_subj: dict[str, list[dict[str, Any]]] = {}
    for f in cand_facts:
        sk = str(f.get("subject_key") or f.get("subject_name") or "").strip()
        if not sk:
            continue
        by_subj.setdefault(sk, []).append(f)

    contained_hits: list[dict[str, Any]] = []
    overlap_hits: list[dict[str, Any]] = []
    for s_facts in by_subj.values():
        all_ok = True
        any_overlap = False
        matched_facts: list[dict[str, Any]] = []
        for c_item in constraints:
            best_v = ""
            best_f: dict[str, Any] | None = None
            for f in s_facts:
                v = evaluate_fact_constraints_strict(f, [c_item])
                if v == "contained":
                    best_v = "contained"
                    best_f = f
                    break
                if v == "overlap" and not best_v:
                    best_v = "overlap"
                    best_f = f
            if not best_v or best_f is None:
                all_ok = False
                break
            if best_v == "overlap":
                any_overlap = True
            if best_f not in matched_facts:
                matched_facts.append(best_f)
        if all_ok and matched_facts:
            if any_overlap:
                overlap_hits.extend(matched_facts)
            else:
                contained_hits.extend(matched_facts)

    hits = [*contained_hits, *overlap_hits]
    if not hits:
        return None

    seen_subj: set[str] = set()
    key_specs: list[dict[str, str]] = []
    ents: list[dict[str, Any]] = []
    sample_bits: list[str] = []
    ex_uids: list[str] = []
    grouped_vals: dict[str, tuple[str, str, list[str], list[str]]] = {}
    for f in hits:
        sn = str(f.get("subject_name") or "").strip()
        sk = str(f.get("subject_key") or "").strip()
        tn = str(f.get("trait_name") or "").strip()
        rv = str(f.get("raw_value") or "").strip()
        ur = str(f.get("unit_raw") or "").strip()
        val = f"{rv} {ur}".strip() if (ur and ur.lower() not in rv.lower()) else rv
        if not sn or not val:
            continue
        sl = sn.lower()
        entry = grouped_vals.setdefault(sl, (sn, sk, [], []))
        lbl_str = f"{tn}: {val}" if (tn and len(constraints) > 1) else val
        if lbl_str not in entry[2]:
            entry[2].append(lbl_str)
        if tn and tn not in entry[3]:
            entry[3].append(tn)
        for ev in f.get("evidence") or []:
            if isinstance(ev, dict) and ev.get("unit_id"):
                ex_uids.append(str(ev["unit_id"]))
    for sl, (sn, sk, vals, tns) in grouped_vals.items():
        if sl in seen_subj:
            continue
        seen_subj.add(sl)
        joined_v = "; ".join(vals[:3])
        key_specs.append({"subject": sn, "label": (tns[0] if len(tns) == 1 else "Thông số"), "value": joined_v})
        sample_bits.append(f"{sn} ({joined_v})")
        if sk:
            ents.append({"entity_key": sk, "label": "CayTrong", "ten": sn, "cach_goi": []})
        if len(key_specs) >= 25:
            break

    if not key_specs:
        return None
    summary_paras = [
        f"Trong WikiCrop hiện ghi nhận {len(key_specs)} cây trồng / giống thỏa mãn điều kiện «{query.strip()}»: {'; '.join(sample_bits[:12])}."
    ]
    excerpts: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and hits:
        excerpts = explorer.enrich_source_excerpts([], hits[:8], [], max_excerpts=6)
    if not excerpts and local_index is not None:
        excerpts = _build_local_excerpts(local_index, unit_ids=ex_uids[:10], limit=6)

    return {
        "status": "answered",
        "mode_used": "global",
        "graph_mode": "empty",
        "primary_entity_key": "",
        "entities": ents[:20],
        "relationships": [],
        "facts": [],
        "summary_paragraphs": summary_paras,
        "key_specs": key_specs,
        "answer_points": summary_paras,
        "answer": " ".join(summary_paras),
        "source_excerpts": excerpts,
        "citations": _citations_from_excerpts(excerpts),
    }


def _run_season_inverse(
    plan: dict[str, Any],
    *,
    explorer: Any = None,
    local_index: Any = None,
) -> dict[str, Any] | None:
    seasons = list(plan.get("seasons") or [])
    if not seasons:
        return None
    season_label = seasons[0][0]
    season_terms = [t for _lbl, pats in seasons for t in pats]

    items: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and hasattr(explorer, "get_season_member_plants"):
        got = explorer.get_season_member_plants(season_terms, limit=60) or {}
        items = list(got.get("plants") or [])
    if not items and local_index is not None:
        seen_p: set[str] = set()
        for f in getattr(local_index, "facts", None) or []:
            if f.get("source_quarantined"):
                continue
            sn = str(f.get("subject_name") or "").strip()
            sk = str(f.get("subject_key") or "").strip()
            if not sn or not sk or not sk.startswith(("caytrong:", "crop:", "giongcay:", "variety:")):
                continue
            ssn = norm_vi_key(str(f.get("season") or ""))
            summ = str(f.get("summary") or f.get("timing_text") or "").strip()
            blob = norm_vi_key(f"{ssn} {summ}")
            if any(_word_bounded_hit(t, blob) for t in season_terms):
                if sn.lower() in seen_p:
                    continue
                seen_p.add(sn.lower())
                detail = summ[:200] if summ else f"Ghi nhận vào {season_label}"
                ex_uid = ""
                for ev in f.get("evidence") or []:
                    if isinstance(ev, dict) and ev.get("unit_id"):
                        ex_uid = str(ev["unit_id"])
                        break
                items.append({
                    "plant_key": sk,
                    "plant_name": sn,
                    "plant_label": str(f.get("subject_label") or ("GiongCay" if sk.startswith(("giongcay:", "variety:")) else "CayTrong")),
                    "detail": detail,
                    "unit_id": ex_uid,
                })
                if len(items) >= 40:
                    break

    if not items:
        return None
    items.sort(key=lambda x: (0 if x.get("plant_label") == "CayTrong" else 1, norm_vi_key(str(x.get("plant_name") or ""))))
    names = [str(it["plant_name"]) for it in items[:25]]
    summary_paras = [
        f"Theo dữ liệu WikiCrop, các cây trồng / giống có ghi nhận gieo trồng hoặc thông số vào {season_label} ({len(items)} kết quả) gồm: {', '.join(names)}."
    ]
    key_specs = [
        {"subject": str(it["plant_name"]), "label": season_label, "value": str(it.get("detail") or f"Ghi nhận vào {season_label}")}
        for it in items[:25]
    ]
    ents = [
        {"entity_key": str(it["plant_key"]), "label": str(it.get("plant_label") or "CayTrong"), "ten": str(it["plant_name"]), "cach_goi": []}
        for it in items[:20]
        if it.get("plant_key")
    ]
    uids = [str(it["unit_id"]) for it in items if it.get("unit_id")]
    excerpts: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and uids:
        excerpts = explorer.enrich_source_excerpts(
            [{"source_id": uid, "page_title": "", "quote": ""} for uid in dict.fromkeys(uids[:8])],
            [],
            [],
            max_excerpts=6,
        )
    if not excerpts and local_index is not None:
        excerpts = _build_local_excerpts(local_index, unit_ids=list(dict.fromkeys(uids[:8])), keywords=season_terms, limit=6)

    return {
        "status": "answered",
        "mode_used": "global",
        "graph_mode": "empty",
        "primary_entity_key": "",
        "entities": ents,
        "relationships": [],
        "facts": [],
        "summary_paragraphs": summary_paras,
        "key_specs": key_specs,
        "answer_points": summary_paras,
        "answer": " ".join(summary_paras),
        "source_excerpts": excerpts,
        "citations": _citations_from_excerpts(excerpts),
    }


def _tier_c_not_found_payload(subjects: list[str]) -> dict[str, Any]:
    disp = ", ".join(f"«{s}»" for s in subjects if s)
    msg = (
        f"Kho tri thức nông học WikiCrop hiện chưa có dữ liệu hoặc đoạn văn nào đề cập đến {disp}."
        if disp
        else "Kho tri thức nông học WikiCrop hiện chưa có dữ liệu hoặc tài liệu phù hợp để trả lời câu hỏi này."
    )
    return {
        "status": "not_found",
        "refused": True,
        "mode_used": "local",
        "graph_mode": "empty",
        "primary_entity_key": "",
        "entities": [],
        "relationships": [],
        "facts": [],
        "summary_paragraphs": [msg],
        "key_specs": [],
        "answer_points": [msg],
        "answer": msg,
        "source_excerpts": [],
        "citations": [],
    }


def _run_open_concept_hybrid_rag(
    plan: dict[str, Any],
    query: str,
    *,
    explorer: Any = None,
    local_index: Any = None,
    embed_fn: EmbedFn | None = None,
) -> dict[str, Any]:
    """Dual-Path Hybrid GraphRAG (Tầng 1 `text_units` + KG Tầng 2–5) kèm Cổng 3 mức Nhận thức (`F-03`/`F-04`/`F-06`/`F-08`).

    KHÔNG BAO GIỜ trả `None` khi rơi vào Tier C — luôn trả payload `status="not_found", refused=True`.
    """
    subjects = [str(s).strip() for s in (plan.get("subjects") or []) if str(s).strip()]
    if not subjects or plan.get("tier_override") == "tier_c_not_found":
        return _tier_c_not_found_payload(subjects)

    sc_cfg = _get_scaffold_cfg()
    anaph_starts = tuple(norm_vi_key(str(x)) for x in (sc_cfg.get("anaphoric_starts") or ()) if str(x).strip())
    dangling_starts = tuple(norm_vi_key(str(x)) for x in (sc_cfg.get("dangling_discourse_starts") or ()) if str(x).strip())
    deictic_pats = [re.compile(str(p), re.IGNORECASE | re.UNICODE) for p in (sc_cfg.get("deictic_anaphora_patterns") or ()) if str(p).strip()]
    copula_pats = [re.compile(str(p), re.IGNORECASE | re.UNICODE) for p in (sc_cfg.get("definitional_copula_patterns") or ()) if str(p).strip()]
    disc_cfg = load_agronomic_concepts().get("definitional_discourse_prototypes") or {}
    disc_groups = {
        str(k): tuple(str(p) for p in (v.get("prototypes_vi") or ()) if str(p).strip())
        for k, v in disc_cfg.items()
        if isinstance(v, dict)
    }
    pol_cfg = load_agronomic_concepts().get("polarity_prototypes") or {}
    pos_rts = set((pol_cfg.get("positive_tolerance") or {}).get("rel_types") or ["THICH_HOP_VOI", "CHIU_DUOC", "CHONG_CHIU", "KHANG"])
    neg_rts = set((pol_cfg.get("negative_sensitivity") or {}).get("rel_types") or ["NHAY_CAM_VOI", "NHIEM"])

    summary_paras: list[str] = []
    key_specs: list[dict[str, str]] = []
    all_excerpts: list[dict[str, Any]] = []
    seen_ex_uids: set[str] = set()
    all_ents: list[dict[str, Any]] = []
    seen_ek: set[str] = set()
    all_rels: list[dict[str, Any]] = []
    seen_rel_sig: set[tuple[str, str, str]] = set()
    any_tier_a = False
    any_grounded = False

    # Optional dense passage ranking boost via unit_embeddings (CPU-only, offline) for both local_index & Neo4j
    active_embed_fn = embed_fn or get_default_embed_fn()
    q_vec: np.ndarray | None = None
    u_embs = getattr(local_index, "unit_embeddings", None) if local_index is not None else None
    if active_embed_fn is not None and (
        (u_embs is not None and len(u_embs) > 0)
        or (local_index is None and explorer is not None and getattr(explorer, "driver", None) is not None)
    ):
        try:
            qv_raw = np.asarray(active_embed_fn(query), dtype=np.float32)
            qn_norm = float(np.linalg.norm(qv_raw))
            if qn_norm > 1e-8:
                q_vec = qv_raw / qn_norm
        except (OSError, RuntimeError, TypeError, ValueError):
            q_vec = None

    for subj in subjects:
        subj_norm = norm_vi_key(subj)
        # Branch A: Match KG concept nodes whose name/alias closely matches subject
        matched_kg: list[dict[str, Any]] = []
        base_aliases = _expand_subject_aliases(subj_norm)
        if local_index is not None:
            for e in getattr(local_index, "entities", None) or ():
                lbl = str(e.get("sub_label") or e.get("label") or "")
                if lbl not in _CONCEPT_KG_LABELS and lbl not in {"SauBenh"}:
                    continue
                names = [str(e.get("ten") or ""), *(str(a) for a in (e.get("aliases") or e.get("cach_goi") or []))]
                if any(
                    any(norm_vi_key(nm) == al or (len(al) >= 4 and _word_bounded_hit(al, norm_vi_key(nm))) for al in base_aliases)
                    for nm in names
                ):
                    matched_kg.append({
                        "entity_key": str(e.get("entity_key") or ""),
                        "label": lbl,
                        "ten": str(e.get("ten") or ""),
                        "cach_goi": list(e.get("aliases") or e.get("cach_goi") or []),
                        "has_dedicated_page": bool(e.get("has_dedicated_page")),
                    })
        elif explorer is not None and getattr(explorer, "driver", None) is not None and hasattr(explorer, "find_concept_nodes_by_aliases"):
            try:
                matched_kg = list(explorer.find_concept_nodes_by_aliases(base_aliases, limit=24) or [])
            except (OSError, RuntimeError, AttributeError, TypeError, ValueError):
                matched_kg = []

        aliases = _expand_subject_aliases(subj_norm, matched_kg)
        exact_kg_keys = {
            str(e["entity_key"])
            for e in matched_kg
            if e.get("entity_key")
        }
        has_dedicated = any(
            bool(e.get("has_dedicated_page"))
            and norm_vi_key(str(e.get("ten") or "")) in aliases
            for e in matched_kg
        )

        # Branch A edges (polarity-separated)
        pos_plants: list[str] = []
        neg_plants: list[str] = []
        other_links: list[str] = []
        branch_a_edges: list[dict[str, Any]] = []
        if exact_kg_keys and local_index is not None:
            for r in getattr(local_index, "relationships", None) or []:
                sk = str(r.get("src_key") or "")
                dk = str(r.get("dst_key") or "")
                if sk in exact_kg_keys or dk in exact_kg_keys:
                    branch_a_edges.append(r)
        elif exact_kg_keys and explorer is not None and getattr(explorer, "driver", None) is not None:
            branch_a_edges = _collect_edges(
                list(pos_rts | neg_rts | {"SU_DUNG_VAT_TU", "DAC_TRI_CHO", "CO_TRIEU_CHUNG"}),
                target_keys=exact_kg_keys,
                explorer=explorer,
                local_index=None,
                limit=None,
            )
        for r in branch_a_edges:
            sk = str(r.get("src_key") or "")
            dk = str(r.get("dst_key") or "")
            rt = str(r.get("rel_type") or "")
            sn = str(r.get("src_name") or "").strip()
            dn = str(r.get("dst_name") or "").strip()
            if not sn or not dn:
                continue
            partner = sn if dk in exact_kg_keys else dn
            if rt in pos_rts and dk in exact_kg_keys:
                if partner not in pos_plants:
                    pos_plants.append(partner)
            elif rt in neg_rts and dk in exact_kg_keys:
                if partner not in neg_plants:
                    neg_plants.append(partner)
            elif rt in {"SU_DUNG_VAT_TU", "DAC_TRI_CHO", "CO_TRIEU_CHUNG"} and partner not in other_links:
                other_links.append(partner)
            sig = (sk, rt, dk)
            if sig not in seen_rel_sig and len(all_rels) < 35:
                seen_rel_sig.add(sig)
                all_rels.append({
                    "src_key": sk, "src_name": sn, "src_labels": list(r.get("src_labels") or []),
                    "rel_type": rt,
                    "dst_key": dk, "dst_name": dn, "dst_labels": list(r.get("dst_labels") or []),
                })

        # Branch B: Tier 1 passage retrieval strictly enforcing p_subj = 1 (word-bounded)
        cand_units: list[tuple[float, dict[str, Any]]] = []
        if local_index is not None:
            for idx_u, u in enumerate(getattr(local_index, "text_units", None) or []):
                if u.get("exclude_from_retrieval") or u.get("is_reference_section"):
                    continue
                raw_txt = str(u.get("clean_text") or "")
                if not raw_txt:
                    continue
                txt_n = norm_vi_key(raw_txt)
                head_n = norm_vi_key(str(u.get("heading_path") or u.get("section_path") or ""))
                hit_body = any(_word_bounded_hit(al, txt_n) for al in aliases)
                hit_leaf_head = any(_word_bounded_hit(al, head_n.split(">")[-1]) for al in aliases) if head_n else False
                if not hit_body and not hit_leaf_head:
                    continue
                cos = 0.0
                if q_vec is not None and u_embs is not None and idx_u < len(u_embs):
                    cos = float(np.dot(q_vec, u_embs[idx_u]))
                sc = (0.35 if hit_leaf_head else 0.0) + (0.20 if hit_body else 0.0) + cos
                cand_units.append((sc, u))
        elif explorer is not None and getattr(explorer, "driver", None) is not None:
            try:
                with explorer.driver.session(database=explorer.database) as sess:
                    rows = sess.run(
                        """
                        MATCH (doc:TaiLieuNguon)-[:CO_DOAN_VAN]->(u:DoanVanBan)
                        WHERE coalesce(u.exclude_from_retrieval, false) = false
                          AND coalesce(u.is_reference_section, false) = false
                          AND coalesce(doc.source_quarantined, false) = false
                          AND any(al IN $aliases WHERE toLower(coalesce(u.clean_text, '')) CONTAINS al)
                        RETURN u.unit_id AS unit_id, doc.page_id AS page_id, doc.title AS page_title,
                               coalesce(u.heading_path, u.section_path, '') AS heading_path,
                               u.order_index AS order_index,
                               u.clean_text AS clean_text,
                               u.embedding AS embedding
                        LIMIT 60
                        """,
                        aliases=aliases[:6],
                    ).data()
                    for r in rows:
                        u = dict(r)
                        raw_txt = str(u.get("clean_text") or "")
                        if not raw_txt:
                            continue
                        txt_n = norm_vi_key(raw_txt)
                        head_n = norm_vi_key(str(u.get("heading_path") or u.get("section_path") or ""))
                        hit_body = any(_word_bounded_hit(al, txt_n) for al in aliases)
                        hit_leaf_head = any(_word_bounded_hit(al, head_n.split(">")[-1]) for al in aliases) if head_n else False
                        if not hit_body and not hit_leaf_head:
                            continue
                        cos = 0.0
                        emb_raw = u.pop("embedding", None)
                        if q_vec is not None and isinstance(emb_raw, list) and len(emb_raw) == len(q_vec):
                            uv = np.asarray(emb_raw, dtype=np.float32)
                            un = float(np.linalg.norm(uv))
                            if un > 1e-8:
                                cos = float(np.dot(q_vec, uv / un))
                        sc = (0.35 if hit_leaf_head else 0.0) + (0.20 if hit_body else 0.0) + cos
                        cand_units.append((sc, u))
            except (OSError, RuntimeError, AttributeError, TypeError, ValueError):
                cand_units = []

        cand_units.sort(key=lambda x: -x[0])

        # Sentence extraction with OCR Table Fragment Filter + Subject Coverage Guard (p_subj = 1)
        # Collect prose candidates first and run E5+R2 discourse scoring on at most 8 sentences (CPU-friendly)
        pre_sents: list[tuple[int, int, int, str, str, dict[str, Any]]] = []
        seen_sents: set[str] = set()
        for _sc, u in cand_units[:10]:
            raw_txt = str(u.get("clean_text") or "")
            raw_sents = [re.sub(r"\s+", " ", s).strip() for s in _SENT_BOUNDARY_RE.split(raw_txt) if s.strip()]
            head_leaf_n = norm_vi_key(str(u.get("heading_path") or u.get("section_path") or "").split(">")[-1])
            head_matches = any(_word_bounded_hit(al, head_leaf_n) for al in aliases)
            prev_matched_subj = False
            for s in raw_sents:
                if _is_ocr_table_fragment(s) or len(s) > 400:
                    prev_matched_subj = False
                    continue
                sn = norm_vi_key(s)
                if sn in seen_sents:
                    continue
                s_has_subj = any(_word_bounded_hit(al, sn) for al in aliases)
                is_anaphoric_follow = (
                    (prev_matched_subj or head_matches)
                    and bool(anaph_starts)
                    and any(sn.startswith(af) for af in anaph_starts)
                )
                if not s_has_subj and not is_anaphoric_follow and not (head_matches and len(raw_sents) <= 2):
                    prev_matched_subj = False
                    continue
                prev_matched_subj = s_has_subj
                seen_sents.add(sn)
                is_dangling = (
                    any(sn.startswith((f"{ds} ", f"{ds},")) for ds in dangling_starts)
                    or any(dp.search(sn) for dp in deictic_pats)
                )
                # Prefer standalone sentences where the subject appears directly near the beginning (more definitional)
                subj_pos = min((sn.find(al) for al in aliases if al in sn), default=999)
                pre_sents.append((1 if is_dangling else 0, 0 if s_has_subj else 1, subj_pos, sn, s, u))
                if len(pre_sents) >= 24:
                    break
            if len(pre_sents) >= 24:
                break

        pre_sents.sort(key=lambda x: (x[0], x[1], x[2], len(x[4])))
        subj_sentences: list[tuple[float, bool, str, dict[str, Any]]] = []
        for dang_flag, _rank_t, _pos, sn, s, u in pre_sents[:8]:
            is_dangling = bool(dang_flag)
            # Strip subject before scoring predicate discourse role (F-03)
            pred = sn
            for al in sorted(aliases, key=len, reverse=True):
                pred = re.sub(rf"(?<!\w){re.escape(al)}(?!\w)", " ", pred)
            pred = re.sub(r"\s+", " ", pred).strip()
            def_margin = -0.1
            if pred and disc_groups:
                d_scores, _d_dense = score_named_prototype_groups(
                    pred,
                    disc_groups,
                    cache_namespace="def_discourse_v75",
                    embed_fn=embed_fn,
                    top_k=1,
                    use_r2=True,
                )
                def_margin = float(d_scores.get("definitional_predicate", 0.0)) - float(
                    d_scores.get("application_or_tabular_predicate", 0.0)
                )
            if is_dangling:
                def_margin -= 0.25
            subj_sentences.append((def_margin, is_dangling, s, u))

        subj_sentences.sort(key=lambda x: (-x[0], len(x[2])))
        if not subj_sentences and not pos_plants and not neg_plants and not other_links:
            if len(subjects) >= 2:
                summary_paras.append(f"Kho tri thức WikiCrop hiện chưa có dữ liệu trực tiếp cho «{subj}».")
            continue

        any_grounded = True
        top_def_margin = subj_sentences[0][0] if subj_sentences else -1.0
        top_is_dangling = subj_sentences[0][1] if subj_sentences else True
        top_s = subj_sentences[0][2] if subj_sentences else ""
        top_has_copula = False
        if top_s and copula_pats and not top_s.lstrip().startswith(("*", "-", "•")):
            top_sn = norm_vi_key(top_s)
            for al in aliases:
                m_al = re.search(rf"(?<!\w){re.escape(al)}(?!\w)", top_sn)
                if not m_al:
                    continue
                al_end = m_al.end()
                if any(0 <= mc.start() - al_end <= 45 for cp in copula_pats for mc in cp.finditer(top_sn)):
                    top_has_copula = True
                    break
        is_tier_a = bool(
            has_dedicated
            or (subj_sentences and not top_is_dangling and top_has_copula and top_def_margin >= 0.10)
        )
        if is_tier_a:
            any_tier_a = True

        picked_texts = [s for _m, _d, s, _u in subj_sentences[:3]]
        for _m, _d, s, u in subj_sentences[:4]:
            uid = str(u.get("unit_id") or "").strip()
            if uid and uid not in seen_ex_uids and len(all_excerpts) < 8:
                seen_ex_uids.add(uid)
                all_excerpts.append({
                    "unit_id": uid,
                    "page_id": u.get("page_id"),
                    "page_title": str(u.get("page_title") or "Tài liệu gốc WikiCrop"),
                    "section_path": str(u.get("heading_path") or u.get("section_path") or ""),
                    "unit_index": u.get("order_index"),
                    "quotes": [s[:320]],
                    "full_text": str(u.get("clean_text") or ""),
                    "excerpt_origin": "retrieved_passage",
                    "score": None,
                    "related_facts": [],
                })

        for me in matched_kg[:6]:
            ek = str(me.get("entity_key") or "")
            if ek and ek not in seen_ek:
                seen_ek.add(ek)
                all_ents.append({
                    "entity_key": ek,
                    "label": str(me.get("label") or "DieuKienMoiTruong"),
                    "ten": str(me.get("ten") or ""),
                    "cach_goi": [],
                })

        # Compose transparent Tier A vs Tier B explanation strictly grounded in p_subj=1 evidence
        if is_tier_a:
            if picked_texts:
                summary_paras.append(f"Theo tài liệu WikiCrop về «{subj}»: {' '.join(picked_texts[:2])}")
        else:
            lead_b = (
                f"Kho tri thức WikiCrop hiện chưa có mục định nghĩa khái niệm riêng về «{subj}», "
                f"nhưng ghi nhận thông tin kỹ thuật và cây trồng liên quan trực tiếp đến «{subj}» như sau:"
            )
            if picked_texts:
                summary_paras.append(f"{lead_b} {' '.join(picked_texts[:2])}")
            else:
                summary_paras.append(lead_b)

        if pos_plants:
            summary_paras.append(
                f"Nhóm cây trồng / giống ghi nhận thích hợp hoặc chịu được «{subj}» ({len(pos_plants)} kết quả): {', '.join(pos_plants[:12])}."
            )
            key_specs.append({"subject": subj, "label": "Cây trồng thích hợp / chịu được", "value": ", ".join(pos_plants[:12])})
        if neg_plants:
            summary_paras.append(
                f"Nhóm cây trồng / giống ghi nhận nhạy cảm / hạn chế với «{subj}» ({len(neg_plants)} kết quả): {', '.join(neg_plants[:10])}."
            )
            key_specs.append({"subject": subj, "label": "Cây trồng nhạy cảm / hạn chế", "value": ", ".join(neg_plants[:10])})
        if other_links and not pos_plants and not neg_plants:
            summary_paras.append(
                f"Các đối tượng liên kết trực tiếp với «{subj}» trên đồ thị tri thức: {', '.join(other_links[:10])}."
            )
            key_specs.append({"subject": subj, "label": "Liên kết đồ thị", "value": ", ".join(other_links[:10])})
        if not key_specs and picked_texts:
            key_specs.append({"subject": subj, "label": "Ngữ cảnh ghi nhận", "value": picked_texts[0][:240]})

    # N-25: Ensure endpoints referenced in all_rels appear in all_ents so graph rendering never drops edges
    for rel_i in all_rels:
        for side_k, side_n, side_l in (
            ("src_key", "src_name", "src_labels"),
            ("dst_key", "dst_name", "dst_labels"),
        ):
            rk = str(rel_i.get(side_k) or "").strip()
            rn = str(rel_i.get(side_n) or "").strip()
            if rk and rn and rk not in seen_ek:
                seen_ek.add(rk)
                lbls_i = list(rel_i.get(side_l) or [])
                all_ents.append({
                    "entity_key": rk,
                    "label": lbls_i[0] if lbls_i else "ThucThe",
                    "ten": rn,
                    "cach_goi": [],
                })

    if not any_grounded:
        # Tier C hard gate: NEVER return None!
        return _tier_c_not_found_payload(subjects)

    return {
        "status": "answered" if any_tier_a else "partial",
        "refused": False,
        "mode_used": "local",
        "graph_mode": "entity_focus" if (all_ents and all_rels) else "empty",
        "primary_entity_key": str(all_ents[0]["entity_key"]) if (all_ents and all_rels) else "",
        "entities": all_ents,
        "relationships": all_rels,
        "facts": [],
        "summary_paragraphs": summary_paras,
        "key_specs": key_specs[:20],
        "answer_points": summary_paras,
        "answer": " ".join(summary_paras),
        "source_excerpts": all_excerpts,
        "citations": _citations_from_excerpts(all_excerpts),
    }


def execute_unanchored_agronomic_query(
    plan: dict[str, Any] | None,
    query: str,
    *,
    explorer: Any = None,
    local_index: Any = None,
    embed_fn: EmbedFn | None = None,
) -> dict[str, Any] | None:
    """Thực thi plan truy vấn không neo thực thể, trả payload sẵn sàng cho `/api/ask`.

    Lưu ý `F-08`: với `kind == "open_concept_rag"`, Tier C luôn trả dict `status="not_found", refused=True`.
    """
    if not plan:
        return None
    kind = str(plan.get("kind") or "")
    if kind == "banned_bvtv_substance_info":
        return _run_banned_bvtv_substance_info(plan, explorer=explorer, local_index=local_index)
    if kind == "banned_bvtv_catalog":
        return _run_banned_bvtv_catalog(explorer=explorer, local_index=local_index)
    if kind == "banned_bvtv_foreign_jurisdiction":
        msg = (
            "Kho tri thức WikiCrop chỉ lưu trữ Danh mục thuốc bảo vệ thực vật cấm sử dụng tại Việt Nam "
            "(Phụ lục II, Thông tư 75/2025/TT-BNNMT) và không có dữ liệu quy định pháp lý về thuốc BVTV "
            "cấm tại quốc gia hoặc khu vực ngoài Việt Nam."
        )
        return {
            "status": "not_found",
            "refused": True,
            "mode_used": "local",
            "graph_mode": "empty",
            "primary_entity_key": "",
            "entities": [],
            "relationships": [],
            "facts": [],
            "summary_paragraphs": [msg],
            "key_specs": [],
            "answer_points": [msg],
            "answer": msg,
            "source_excerpts": [],
            "citations": [],
        }
    if kind == "relation_centric":
        return _run_relation_centric(plan, explorer=explorer, local_index=local_index, as_definition=False)
    if kind == "environment_polarity_enumeration":
        return _run_environment_polarity_enum(plan, explorer=explorer, local_index=local_index)
    if kind == "concept_definition":
        subtype = str(plan.get("subtype") or "")
        if subtype == "relation":
            return _run_relation_centric(plan, explorer=explorer, local_index=local_index, as_definition=True)
        if subtype == "metric":
            return _run_metric_definition(plan, explorer=explorer, local_index=local_index)
        if subtype == "practice":
            return _run_practice_definition(plan, explorer=explorer, local_index=local_index)
    if kind == "numeric_corpus_filter":
        return _run_numeric_corpus_filter(plan, query, explorer=explorer, local_index=local_index)
    if kind == "season_inverse":
        return _run_season_inverse(plan, explorer=explorer, local_index=local_index)
    if kind == "open_concept_rag":
        return _run_open_concept_hybrid_rag(plan, query, explorer=explorer, local_index=local_index, embed_fn=embed_fn)
    return None
