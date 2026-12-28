"""Ứng dụng FastAPI cho Web Hỏi đáp & Dẫn chứng Tài liệu gốc WikiCrop trên Neo4j."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from starlette.responses import Response
from starlette.types import Scope

import wikicrop_kg.graph.semantic_router as _semantic_router_mod
from wikicrop_kg.config import settings
from wikicrop_kg.core.contracts_v7 import ResponseStatus
from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.global_analytics import (
    _METRIC_COLLISION_WORDS,
    _detect_quant_extrema_query,
    classify_global_analytical_intent,
    classify_saubenh_kind,
)
from wikicrop_kg.graph.graphrag_index import (
    _CASE_SENSITIVE_ABBREV_RE,
    GENERIC_SINGLE_WORD_ALIAS_NOISE,
    _concrete_entity_label,
    _detect_phase_intents,
    fold_code_tokens_d_stroke,
    mask_vi_compound_homonyms,
    parse_numeric_constraints,
)
from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG, _has_unmatched_cultivar_code
from wikicrop_kg.graph.neo4j_loader import Neo4jV51Loader
from wikicrop_kg.graph.neo4j_loader_v60 import infer_taxon_rank
from wikicrop_kg.graph.semantic_router import (
    classify_out_of_scope_semantic,
    classify_query_intents_semantic,
    detect_query_aspects_semantic,
    get_premise_cues,
    is_asking_if_banned_semantic,
    score_named_prototype_groups,
    select_relevant_rel_types_semantic,
)
from wikicrop_kg.graph.synthesizer import build_web_synthesizer
from wikicrop_kg.local_ai import (
    LocalGGUFRunner,
    LocalPremiseVerifier,
    LocalQueryPlanner,
    LockedFactRewriter,
    build_plant_profile_text,
    run_planned_ask,
)
from wikicrop_kg.local_ai.planner import build_entity_accent_map
from wikicrop_kg.local_ai.rewriter import ShortSummaryPolisher
from wikicrop_kg.local_ai.vi_input_norm import load_vi_normalization_lexicon, normalize_vietnamese_input
from wikicrop_kg.verify.pesticide_safety_gate import (
    detect_banned_bvtv_materials,
    format_banned_bvtv_warning,
    format_bvtv_legality_lead,
    has_household_non_ag_chemical,
)
from wikicrop_kg.web.answer_formatter import (
    _count_query_aspects,
    detect_variety_recommendation_traits,
    filter_excerpts_by_plant_scope,
    filter_facts_by_plant_scope,
    format_web_answer,
    fuzzy_match_entity_in_query,
    split_answer_points,
)
from wikicrop_kg.web.concept_qa import (
    classify_unanchored_agronomic_query,
    detect_environment_polarity,
    execute_unanchored_agronomic_query,
    is_banned_bvtv_catalog_query,
    load_agronomic_concepts,
)
from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer, format_fact_summary

STATIC_DIR = Path(__file__).resolve().parent / "static"


class _RevalidatingStaticFiles(StaticFiles):
    """Force browser/CDN revalidation on static assets while preserving ETag/304."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers.setdefault("Cache-Control", "no-cache, must-revalidate")
        return response

_SUGGESTED_QUERIES: list[dict[str, str]] = [
    {
        "category": "1 bước · Giống cây",
        "label": "Năng suất & thời gian sinh trưởng lúa ST25",
        "query": "Giống lúa ST25 có năng suất và thời gian sinh trưởng bao nhiêu?",
        "mode": "local",
    },
    {
        "category": "2 bước · Sâu bệnh & BVTV",
        "label": "Hoạt chất phòng trừ đạo ôn trên lúa",
        "query": "Bệnh đạo ôn trên cây lúa phòng trừ bằng thuốc hoặc hoạt chất nào?",
        "mode": "hybrid",
    },
    {
        "category": "3 bước · Phân loại & Canh tác",
        "label": "Họ thực vật & kỹ thuật trồng bưởi da xanh",
        "query": "Bưởi da xanh thuộc họ thực vật nào và cần điều kiện đất, kỹ thuật trồng ra sao?",
        "mode": "hybrid",
    },
    {
        "category": "Tổng quan · Toàn kho",
        "label": "Các nhóm cây trồng chính trong WikiCrop",
        "query": "Tổng hợp các nhóm cây trồng chính và đặc điểm nổi bật trong WikiCrop?",
        "mode": "global",
    },
]


_APP_UMBRELLA = load_vi_normalization_lexicon().get("generic_umbrella_terms") or {}
_TRANSIENT_NEO4J_ERR_NAMES = frozenset({
    "ServiceUnavailable", "SessionExpired", "TransientError", "IncompleteCommit",
})
_GENERIC_BREEDING_PHAN_NHOM = frozenset(str(x) for x in (_APP_UMBRELLA.get("breeding_phan_nhom") or ()))
_GENERIC_UMBRELLA_PEST = frozenset(str(x) for x in (_APP_UMBRELLA.get("umbrella_pest") or ()))
_GENERIC_UMBRELLA_MAT = frozenset(str(x) for x in (_APP_UMBRELLA.get("umbrella_material") or ()))


def _call_with_neo4j_retry[T](fn: Callable[[], T]) -> T:
    """Thử lại 1 lần nếu kết nối Neo4j AuraDB rảnh bị ngắt tạm thời."""
    try:
        return fn()
    except Exception as exc:
        if isinstance(exc, OSError) or type(exc).__name__ in _TRANSIENT_NEO4J_ERR_NAMES:
            time.sleep(0.25)
            return fn()
        raise


_PREMISE_CUES = get_premise_cues()
_PREMISE_ASSERT_MARKERS: tuple[str, ...] = tuple(str(x) for x in (_PREMISE_CUES.get("assert_markers") or ()))
_PREMISE_OPEN_MARKERS: tuple[str, ...] = tuple(str(x) for x in (_PREMISE_CUES.get("open_tax_question_markers") or ()))
_PREMISE_RANK_MAP: dict[str, str] = {
    str(k): str(v) for k, v in (_PREMISE_CUES.get("rank_map") or {"họ": "ho", "bộ": "bo", "chi": "chi", "loài": "loai"}).items()
}


class _SemanticIntentMatcher:
    """Adapter không dùng regex giữ tương thích giao diện `.search()` cho bộ test lịch sử."""

    def __init__(self, intent_name: str) -> None:
        self._intent_name = intent_name

    def search(self, text: str) -> bool | None:
        return True if self._intent_name in classify_query_intents_semantic(text) else None


_BVTV_LEGALITY_Q_RE = _SemanticIntentMatcher("bvtv_legality")
_VECTOR_TRANSMISSION_Q_RE = _SemanticIntentMatcher("vector_transmission")
_FALSE_HYBRID_REASON_RE = re.compile(
    r"(?:lai\s+giữa|lai\s+chéo|phương\s+pháp\s+lai|nhân\s+giống\s+bằng.{0,25}lai)",
    re.IGNORECASE,
)
_BREEDING_ASK_RE = re.compile(
    r"\b(?:lai\s+tạo|lai\s+giữa|lai\s+chéo|lai\s+giống|ghép|chiết|giâm|nhân\s+giống)\b",
    re.IGNORECASE,
)
_CULTIVAR_HYBRID_DESC_RE = re.compile(
    r"\b(?:lai\s*f\s*\d+|(?:ngô|bắp|ngo|bap|lúa|lua|nếp|nep|bông|bong|tiểu\s+mạch|tieu\s+mach)\s+(?:nếp\s+|nep\s+)?lai)\b",
    re.IGNORECASE,
)


def _is_false_hybrid_refusal(query: str, reason: str) -> bool:
    """Chặn từ chối nhầm của SLM khi câu hỏi chỉ nêu tên giống có chữ 'lai F1' / 'ngô lai' (vd hỏi chung 2 cây trồng)."""
    if not reason or not _FALSE_HYBRID_REASON_RE.search(reason):
        return False
    qn = norm_vi_key(query or "")
    if not qn or _BREEDING_ASK_RE.search(qn):
        return False
    return bool(_CULTIVAR_HYBRID_DESC_RE.search(qn))


def _format_pest_transmission_answer(
    query: str,
    pest_entities: list[dict[str, Any]],
    tx_info: dict[str, Any],
) -> str | None:
    """Tạo câu trả lời tất định cho câu hỏi môi giới truyền bệnh dựa trên TRUYEN_BOI và CO_NGUON_GOC_TU."""
    if not pest_entities:
        return None
    vectors_of = tx_info.get("vectors_of") or {}
    transmitted_by = tx_info.get("transmitted_by") or {}
    causes_of = tx_info.get("causes_of") or {}
    qn = norm_vi_key(query or "")

    # Sắp xếp thực thể theo vị trí xuất hiện trong câu hỏi (vd "A có do B truyền không?" -> A trước, B sau)
    def _pos(e: dict[str, Any]) -> int:
        tn = norm_vi_key(str(e.get("ten") or ""))
        idx = qn.find(tn) if tn else -1
        return idx if idx >= 0 else 9999

    ordered = sorted(pest_entities, key=_pos)
    unique_pests: list[dict[str, Any]] = []
    seen_pk: set[str] = set()
    for e in ordered:
        ek = str(e.get("entity_key") or "").strip()
        if ek and ek not in seen_pk:
            seen_pk.add(ek)
            unique_pests.append(e)
    if not unique_pests:
        return None

    is_open_wh = bool(
        re.search(
            r"\b(?:con\s+gì|loài\s+nào|sâu\s+nào|côn\s+trùng\s+nào|tác\s+nhân\s+nào|môi\s+giới\s+nào|do\s+gì|bởi\s+gì)\b",
            qn,
        )
    )
    all_diseases = all(
        classify_saubenh_kind(str(p.get("ten") or "")) == "disease"
        for p in unique_pests
    )

    if len(unique_pests) >= 2 and not is_open_wh and not all_diseases:
        a_ent, b_ent = unique_pests[0], unique_pests[1]
        a_key, a_name = str(a_ent["entity_key"]), str(a_ent.get("ten") or a_ent["entity_key"]).strip()
        b_key, b_name = str(b_ent["entity_key"]), str(b_ent.get("ten") or b_ent["entity_key"]).strip()
        # Nếu câu hỏi là "B có truyền A không?" thì đảo lại vai trò (disease=A, vector=B)
        if re.search(rf"{re.escape(norm_vi_key(b_name))}\s+truyền\s+.*{re.escape(norm_vi_key(a_name))}", qn):
            a_key, a_name, b_key, b_name = b_key, b_name, a_key, a_name
        a_vecs = [str(x) for x in (vectors_of.get(a_key) or []) if x]
        a_causes = [str(x) for x in (causes_of.get(a_key) or []) if x]
        b_diseases = [str(x) for x in (transmitted_by.get(b_key) or []) if x]
        matched = any(norm_vi_key(v) == norm_vi_key(b_name) for v in a_vecs)
        parts: list[str] = []
        if matched:
            parts.append(f"Theo WikiCrop, {a_name} được ghi nhận truyền bởi {b_name}.")
        else:
            parts.append(f"Trong WikiCrop không ghi nhận {a_name} truyền bởi {b_name}.")
            if a_causes:
                parts.append(f"Tác nhân gây {a_name} được ghi nhận là: {', '.join(a_causes)}.")
            elif a_vecs:
                parts.append(f"Môi giới truyền {a_name} được ghi nhận là: {', '.join(a_vecs)}.")
        if b_diseases:
            parts.append(f"{b_name} trong WikiCrop được ghi nhận là môi giới truyền các bệnh: {', '.join(b_diseases)}.")
        return " ".join(parts)

    parts_all: list[str] = []
    for item in unique_pests:
        ik, iname = str(item["entity_key"]), str(item.get("ten") or item["entity_key"]).strip()
        o_vecs = [str(x) for x in (vectors_of.get(ik) or []) if x]
        o_dis = [str(x) for x in (transmitted_by.get(ik) or []) if x]
        o_causes = [str(x) for x in (causes_of.get(ik) or []) if x]
        if o_vecs:
            parts_all.append(f"Theo WikiCrop, {iname} được ghi nhận truyền bởi: {', '.join(o_vecs)}.")
        if o_dis:
            parts_all.append(f"Theo WikiCrop, {iname} được ghi nhận là môi giới truyền các bệnh: {', '.join(o_dis)}.")
        if o_causes:
            parts_all.append(f"Tác nhân gây {iname} được ghi nhận là: {', '.join(o_causes)}.")
        if not (o_vecs or o_dis or o_causes) and len(unique_pests) == 1:
            parts_all.append(f"Trong WikiCrop hiện chưa ghi nhận thông tin môi giới truyền bệnh cho {iname}.")
    if not parts_all:
        names = ", ".join(str(p.get("ten") or p["entity_key"]).strip() for p in unique_pests)
        return f"Trong WikiCrop hiện chưa ghi nhận thông tin môi giới truyền bệnh cho {names}."
    return " ".join(parts_all)


def _get_taxonomy_for_entities_local(local_index: Any, entity_keys: list[str]) -> list[dict[str, Any]]:
    """Fallback tra cứu chuỗi phân loại sinh học từ LocalGraphRAGIndex (parity với Neo4jExplorer.get_taxonomy_for_entities)."""
    keys = [str(k).strip() for k in (entity_keys or []) if str(k or "").strip()]
    if local_index is None or not keys:
        return []
    entity_by_key: dict[str, dict[str, Any]] = (
        getattr(local_index, "_entity_by_key", None)
        or getattr(local_index, "entity_by_key", None)
        or {}
    )
    rels_by_key: dict[str, list[dict[str, Any]]] = getattr(local_index, "rels_by_key", None) or {}
    if not entity_by_key or not rels_by_key:
        return []

    plant_labels = {"CayTrong", "GiongCay", "PhanNhomGiong"}
    skip_taxa = {"taxon:plantae", "phanloaisinhhoc:plantae"}

    def _ent_label(ent: dict[str, Any] | None) -> str:
        if not ent:
            return ""
        return str(ent.get("sub_label") or ent.get("label") or "").strip()

    def _is_noisy_taxon_name(nm: str) -> int:
        low_n = (nm or "").strip().lower()
        if low_n.startswith(("họ ", "bộ ", "chi ", "loài ")) or low_n.endswith((" (họ)", " (bộ)", " (chi)", " (loài)")):
            return 1
        return 0

    out: list[dict[str, Any]] = []
    for ek in keys[:10]:
        start_ent = entity_by_key.get(ek)
        subj_name = str((start_ent or {}).get("ten") or "").strip()
        # Leo ngược tối đa 3 bậc BAO_GOM để lấy cây cha (CayTrong/GiongCay) và NhomCay
        roots: dict[str, int] = {ek: 0}
        frontier: list[tuple[str, int]] = [(ek, 0)]
        crop_name = ""
        groups_set: list[str] = []
        while frontier:
            cur, depth = frontier.pop(0)
            cur_ent = entity_by_key.get(cur)
            if _ent_label(cur_ent) == "CayTrong" and not crop_name:
                crop_name = str((cur_ent or {}).get("ten") or "").strip()
            for r in rels_by_key.get(cur) or ():
                if str(r.get("rel_type") or "") != "BAO_GOM" or str(r.get("dst_key") or "") != cur:
                    continue
                parent_k = str(r.get("src_key") or "").strip()
                if not parent_k:
                    continue
                parent_ent = entity_by_key.get(parent_k)
                p_lbl = _ent_label(parent_ent)
                if p_lbl == "NhomCay":
                    gn = str((parent_ent or {}).get("ten") or r.get("src_name") or "").strip()
                    if gn and gn not in groups_set:
                        groups_set.append(gn)
                elif p_lbl in plant_labels and depth < 3:
                    if parent_k not in roots or depth + 1 < roots[parent_k]:
                        roots[parent_k] = depth + 1
                        frontier.append((parent_k, depth + 1))

        if not crop_name:
            crop_name = subj_name

        # Thu tập taxon trực tiếp (THUOC_PHAN_LOAI) và leo ngược tối đa 8 bậc BAO_GOM giữa các PhanLoaiSinhHoc
        taxa_by_tk: dict[str, dict[str, Any]] = {}
        tax_queue: list[tuple[str, int]] = []
        for root_k, root_hop in roots.items():
            for r in rels_by_key.get(root_k) or ():
                if str(r.get("rel_type") or "") != "THUOC_PHAN_LOAI" or str(r.get("src_key") or "") != root_k:
                    continue
                tk = str(r.get("dst_key") or "").strip()
                if not tk or tk.lower() in skip_taxa:
                    continue
                t_ent = entity_by_key.get(tk)
                ten_t = str((t_ent or {}).get("ten") or r.get("dst_name") or "").strip()
                if not ten_t:
                    continue
                rank = str((t_ent or {}).get("rank") or "").strip() or infer_taxon_rank(ten_t)
                prev = taxa_by_tk.get(tk)
                if prev is None or root_hop < int(prev["hop"]):
                    taxa_by_tk[tk] = {"taxon_key": tk, "ten": ten_t, "rank": rank, "hop": root_hop}
                    tax_queue.append((tk, 0))

        seen_depth: dict[str, int] = {tk: 0 for tk, _ in tax_queue}
        while tax_queue:
            cur_tk, t_depth = tax_queue.pop(0)
            if t_depth >= 8:
                continue
            base_hop = int(taxa_by_tk[cur_tk]["hop"])
            for r in rels_by_key.get(cur_tk) or ():
                if str(r.get("rel_type") or "") != "BAO_GOM" or str(r.get("dst_key") or "") != cur_tk:
                    continue
                pk = str(r.get("src_key") or "").strip()
                if not pk or pk.lower() in skip_taxa:
                    continue
                p_ent = entity_by_key.get(pk)
                if _ent_label(p_ent) != "PhanLoaiSinhHoc":
                    continue
                ten_p = str((p_ent or {}).get("ten") or r.get("src_name") or "").strip()
                if not ten_p:
                    continue
                rank_p = str((p_ent or {}).get("rank") or "").strip() or infer_taxon_rank(ten_p)
                prev = taxa_by_tk.get(pk)
                if prev is None or base_hop < int(prev["hop"]):
                    taxa_by_tk[pk] = {"taxon_key": pk, "ten": ten_p, "rank": rank_p, "hop": base_hop}
                if pk not in seen_depth or t_depth + 1 < seen_depth[pk]:
                    seen_depth[pk] = t_depth + 1
                    tax_queue.append((pk, t_depth + 1))

        taxa = sorted(
            taxa_by_tk.values(),
            key=lambda x: (int(x["hop"]), _is_noisy_taxon_name(str(x.get("ten") or "")), str(x.get("ten") or "")),
        )
        if taxa or groups_set:
            out.append({
                "entity_key": ek,
                "subject_name": subj_name,
                "crop_name": crop_name,
                "taxa": taxa,
                "crop_groups": groups_set,
            })
    return out


def _find_query_entities_local(local_index: Any, query: str, limit: int = 10) -> list[dict[str, Any]]:
    """Fallback liên kết thực thể trên LocalGraphRAGIndex khi Neo4j offline (`F-RT-04`)."""
    raw_q = (query or "").strip()
    if local_index is None or not raw_q:
        return []
    qn = norm_vi_key(raw_q)
    if not qn:
        return []
    q_masked = mask_vi_compound_homonyms(qn)
    allowed_labels = {
        "CayTrong", "GiongCay", "PhanNhomGiong", "SauBenh", "HoatChatDuongChat",
        "SanPhamVatTu", "PhanLoaiSinhHoc", "NhomCay", "DiaDanh", "TacGiaDonVi",
    }
    label_prio = {
        "GiongCay": 6,
        "CayTrong": 5,
        "PhanNhomGiong": 4,
        "SauBenh": 4,
        "HoatChatDuongChat": 3,
        "SanPhamVatTu": 3,
        "PhanLoaiSinhHoc": 3,
        "TacGiaDonVi": 3,
        "DiaDanh": 2,
        "NhomCay": 2,
    }
    cands: list[tuple[tuple[int, int, int, int, str], tuple[int, int], dict[str, Any]]] = []
    seen_ek: set[str] = set()
    for ent in getattr(local_index, "entities", None) or ():
        ek = str(ent.get("entity_key") or "").strip()
        if not ek or ek in seen_ek or ek in {"taxon:plantae", "phanloaisinhhoc:plantae"}:
            continue
        lbl = str(ent.get("sub_label") or ent.get("label") or "").strip()
        if lbl not in allowed_labels:
            continue
        ten = str(ent.get("ten") or ent.get("ten_chinh") or "").strip()
        if not ten:
            continue
        aliases = [str(a).strip() for a in (ent.get("cach_goi") or ent.get("aliases") or []) if str(a or "").strip()]
        best_span: tuple[int, int] | None = None
        best_len = 0
        best_exact_canon = 0
        for raw_sf in [ten, *aliases]:
            sf = norm_vi_key(raw_sf)
            if len(sf) < 2:
                continue
            if " " not in sf and sf in GENERIC_SINGLE_WORD_ALIAS_NOISE:
                continue
            if _CASE_SENSITIVE_ABBREV_RE.fullmatch(raw_sf) and not re.search(rf"(?<![A-Za-z0-9_]){re.escape(raw_sf)}(?![A-Za-z0-9_])", raw_q):
                continue
            hay = q_masked if " " not in sf else qn
            m = re.search(rf"(?<!\w){re.escape(sf)}(?!\w)", hay)
            if not m:
                continue
            if len(sf) > best_len:
                best_len = len(sf)
                best_span = (m.start(), m.end())
                best_exact_canon = 1 if sf == norm_vi_key(ten) else 0
        if best_span is None:
            continue
        seen_ek.add(ek)
        out_ent = {
            **ent,
            "entity_key": ek,
            "label": lbl,
            "ten": ten,
            "cach_goi": aliases,
        }
        sort_k = (
            -(best_span[1] - best_span[0]),
            -best_exact_canon,
            -label_prio.get(lbl, 0),
            -int(ent.get("fact_count") or 0),
            ek,
        )
        cands.append((sort_k, best_span, out_ent))
    cands.sort(key=lambda x: x[0])
    chosen: list[dict[str, Any]] = []
    accepted_spans: list[tuple[int, int, str]] = []
    for _sk, (st, en), ent_obj in cands:
        e_lbl = str(ent_obj["label"])
        overlaps = any(
            (not (en <= a_st or st >= a_en))
            and not (a_lbl == "NhomCay" and e_lbl != "NhomCay")
            for a_st, a_en, a_lbl in accepted_spans
        )
        if overlaps:
            continue
        accepted_spans.append((st, en, e_lbl))
        chosen.append(ent_obj)
        if len(chosen) >= limit:
            break
    # F-02: Promote canonical GiongCay (fact_count > 0) when a zero-fact stub shadows exact surface
    all_local_ents = getattr(local_index, "entities", None) or ()
    promoted_chosen: list[dict[str, Any]] = []
    seen_prom_ek: set[str] = set()
    for ch in chosen:
        if (
            str(ch.get("label") or "") == "GiongCay"
            and ch.get("fact_count") is not None
            and int(ch.get("fact_count") or 0) == 0
            and not bool(ch.get("has_dedicated_page"))
        ):
            tn_l = str(ch.get("ten") or "").strip().lower()
            if tn_l and (len(tn_l) >= 4 or (len(tn_l) >= 3 and any(c.isdigit() for c in tn_l))):
                st_re = re.compile(rf"(?<!\w){re.escape(tn_l)}(?!\w)", re.IGNORECASE)
                sib_cands = []
                for le in all_local_ents:
                    if str(le.get("sub_label") or le.get("label") or "") != "GiongCay":
                        continue
                    l_fc = int(le.get("fact_count") or 0)
                    if l_fc <= 0:
                        continue
                    surfs_l = [str(le.get("ten") or ""), *(str(a) for a in (le.get("cach_goi") or le.get("aliases") or []))]
                    if any(st_re.search(sf) for sf in surfs_l):
                        sib_cands.append((0 if le.get("has_dedicated_page") else 1, -l_fc, len(str(le.get("ten") or "")), le))
                if sib_cands:
                    sib_cands.sort(key=lambda x: (x[0], x[1], x[2]))
                    best_le = sib_cands[0][3]
                    b_ek = str(best_le.get("entity_key") or "").strip()
                    if b_ek and b_ek not in seen_prom_ek:
                        seen_prom_ek.add(b_ek)
                        promoted_chosen.append({**best_le, "entity_key": b_ek, "label": "GiongCay", "ten": str(best_le.get("ten") or b_ek)})
                    continue
        c_ek = str(ch.get("entity_key") or "")
        if c_ek not in seen_prom_ek:
            seen_prom_ek.add(c_ek)
            promoted_chosen.append(ch)
    return promoted_chosen


def _get_taxon_member_crops_local(local_index: Any, taxon_keys: list[str]) -> list[dict[str, Any]]:
    """Fallback tra cứu cây trồng/giống/sâu hại thuộc :PhanLoaiSinhHoc trên LocalGraphRAGIndex."""
    keys = [str(k).strip() for k in (taxon_keys or []) if str(k or "").strip()]
    if local_index is None or not keys:
        return []
    ent_by_key = getattr(local_index, "_entity_by_key", None) or getattr(local_index, "entity_by_key", None) or {}
    rels_by_key = getattr(local_index, "rels_by_key", None) or {}
    out: list[dict[str, Any]] = []
    for tk in keys:
        t_ent = ent_by_key.get(tk) or {}
        if not t_ent:
            continue
        t_name = str(t_ent.get("ten") or tk)
        t_rank = str(t_ent.get("rank") or infer_taxon_rank(t_name))
        t_aliases = list(t_ent.get("cach_goi") or t_ent.get("aliases") or [])
        # Collect descendant taxa via BAO_GOM
        subtaxa: list[dict[str, Any]] = []
        desc_taxa: set[str] = {tk}
        frontier = [tk]
        for depth in range(6):
            nxt: list[str] = []
            for cur in frontier:
                for r in rels_by_key.get(cur) or ():
                    if r.get("rel_type") != "BAO_GOM" or r.get("src_key") != cur:
                        continue
                    dk = str(r.get("dst_key") or "")
                    de = ent_by_key.get(dk) or {}
                    if str(de.get("sub_label") or de.get("label") or "") != "PhanLoaiSinhHoc":
                        continue
                    if dk not in desc_taxa:
                        desc_taxa.add(dk)
                        nxt.append(dk)
                        if depth == 0:
                            subtaxa.append({"taxon_key": dk, "ten": str(de.get("ten") or dk), "rank": str(de.get("rank") or "")})
            if not nxt:
                break
            frontier = nxt
        crops_found: dict[str, dict[str, Any]] = {}
        direct_vars: list[dict[str, Any]] = []
        pest_mems: list[dict[str, Any]] = []
        seen_dv: set[str] = set()
        seen_pm: set[str] = set()
        for dtk in desc_taxa:
            for r in rels_by_key.get(dtk) or ():
                if r.get("rel_type") != "THUOC_PHAN_LOAI" or r.get("dst_key") != dtk:
                    continue
                sk = str(r.get("src_key") or "")
                se = ent_by_key.get(sk) or {}
                sl = str(se.get("sub_label") or se.get("label") or "")
                sn = str(se.get("ten") or sk)
                if sl == "CayTrong":
                    v_cnt = sum(
                        1 for vr in (rels_by_key.get(sk) or ())
                        if vr.get("rel_type") == "BAO_GOM" and vr.get("src_key") == sk
                        and str((ent_by_key.get(str(vr.get("dst_key") or "")) or {}).get("sub_label") or "") == "GiongCay"
                    )
                    crops_found[sk] = {"crop_key": sk, "crop_name": sn, "variety_count": v_cnt}
                elif sl in {"GiongCay", "PhanNhomGiong"} and sk not in seen_dv:
                    seen_dv.add(sk)
                    direct_vars.append({"variety_key": sk, "variety_name": sn, "label": sl})
                elif sl == "SauBenh" and sk not in seen_pm:
                    seen_pm.add(sk)
                    pest_mems.append({"pest_key": sk, "pest_name": sn})
        if crops_found:
            for ck, cinfo in crops_found.items():
                out.append({
                    "taxon_key": tk,
                    "taxon_name": t_name,
                    "taxon_rank": t_rank,
                    "taxon_aliases": t_aliases,
                    "crop_key": ck,
                    "crop_name": cinfo["crop_name"],
                    "variety_count": cinfo["variety_count"],
                    "subtaxa": subtaxa,
                    "direct_varieties": direct_vars[:40],
                    "pest_members": pest_mems[:30],
                })
        elif direct_vars or subtaxa or pest_mems:
            out.append({
                "taxon_key": tk,
                "taxon_name": t_name,
                "taxon_rank": t_rank,
                "taxon_aliases": t_aliases,
                "crop_key": "",
                "crop_name": "",
                "variety_count": len(direct_vars),
                "subtaxa": subtaxa,
                "direct_varieties": direct_vars[:40],
                "pest_members": pest_mems[:30],
            })
    return out


def _get_crop_group_members_local(local_index: Any, group_keys: list[str]) -> list[dict[str, Any]]:
    """Fallback tra cứu cây trồng thuộc :NhomCay trên LocalGraphRAGIndex."""
    keys = [str(k).strip() for k in (group_keys or []) if str(k or "").strip()]
    if local_index is None or not keys:
        return []
    ent_by_key = getattr(local_index, "_entity_by_key", None) or getattr(local_index, "entity_by_key", None) or {}
    rels_by_key = getattr(local_index, "rels_by_key", None) or {}
    out: list[dict[str, Any]] = []
    for gk in keys:
        ge = ent_by_key.get(gk) or {}
        g_name = str(ge.get("ten") or gk)
        for r in rels_by_key.get(gk) or ():
            if r.get("rel_type") != "BAO_GOM" or r.get("src_key") != gk:
                continue
            ck = str(r.get("dst_key") or "")
            ce = ent_by_key.get(ck) or {}
            if str(ce.get("sub_label") or ce.get("label") or "") != "CayTrong":
                continue
            v_cnt = sum(
                1 for vr in (rels_by_key.get(ck) or ())
                if vr.get("rel_type") == "BAO_GOM" and vr.get("src_key") == ck
                and str((ent_by_key.get(str(vr.get("dst_key") or "")) or {}).get("sub_label") or "") == "GiongCay"
            )
            out.append({
                "group_key": gk,
                "group_name": g_name,
                "crop_key": ck,
                "crop_name": str(ce.get("ten") or ck),
                "variety_count": v_cnt,
            })
    out.sort(key=lambda x: (-int(x["variety_count"]), x["crop_name"]))
    return out


def _get_location_member_plants_local(
    local_index: Any,
    location_keys: list[str],
    *,
    crop_keys: list[str] | None = None,
    limit: int = 200,
) -> dict[str, Any] | None:
    """Fallback tra cứu cây/giống theo :DiaDanh trên LocalGraphRAGIndex."""
    keys = [str(k).strip() for k in (location_keys or []) if str(k or "").strip()]
    if local_index is None or not keys:
        return None
    ent_by_key = getattr(local_index, "_entity_by_key", None) or getattr(local_index, "entity_by_key", None) or {}
    rels_by_key = getattr(local_index, "rels_by_key", None) or {}
    allowed_plants: set[str] | None = None
    if crop_keys:
        allowed_plants = set(crop_keys)
        for ck in crop_keys:
            for r in rels_by_key.get(ck) or ():
                if r.get("rel_type") == "BAO_GOM" and r.get("src_key") == ck:
                    allowed_plants.add(str(r.get("dst_key") or ""))
    locs_out: list[dict[str, Any]] = []
    origin_plants: list[dict[str, Any]] = []
    adapted_plants: list[dict[str, Any]] = []
    seen_orig: set[tuple[str, str]] = set()
    seen_adap: set[tuple[str, str]] = set()
    for lk in keys:
        le = ent_by_key.get(lk) or {}
        ln = str(le.get("ten") or lk)
        locs_out.append({"location_key": lk, "location_name": ln})
        # Include child locations (e.g. ĐBSCL -> Bến Tre, Sóc Trăng)
        loc_scope: dict[str, str] = {lk: ln}
        for r in rels_by_key.get(lk) or ():
            if r.get("rel_type") == "BAO_GOM" and r.get("src_key") == lk:
                slk = str(r.get("dst_key") or "")
                sle = ent_by_key.get(slk) or {}
                if str(sle.get("sub_label") or sle.get("label") or "") == "DiaDanh":
                    loc_scope[slk] = str(sle.get("ten") or slk)
        for sub_k, sub_n in loc_scope.items():
            for r in rels_by_key.get(sub_k) or ():
                rt = str(r.get("rel_type") or "")
                if rt not in {"CO_XUAT_XU_TU", "THICH_NGHI_TAI"} or r.get("dst_key") != sub_k:
                    continue
                pk = str(r.get("src_key") or "")
                if allowed_plants is not None and pk not in allowed_plants:
                    continue
                pe = ent_by_key.get(pk) or {}
                pl = str(pe.get("sub_label") or pe.get("label") or "")
                if pl not in {"CayTrong", "GiongCay", "PhanNhomGiong"}:
                    continue
                item = {
                    "plant_key": pk,
                    "plant_name": str(pe.get("ten") or pk),
                    "plant_label": pl,
                    "loc_key": lk,
                    "loc_name": ln,
                    "sub_location_key": sub_k,
                    "sub_location_name": sub_n,
                }
                if rt == "CO_XUAT_XU_TU" and (pk, sub_k) not in seen_orig and len(origin_plants) < limit:
                    seen_orig.add((pk, sub_k))
                    origin_plants.append(item)
                elif rt == "THICH_NGHI_TAI" and (pk, sub_k) not in seen_adap and len(adapted_plants) < limit:
                    seen_adap.add((pk, sub_k))
                    adapted_plants.append(item)
    if not origin_plants and not adapted_plants:
        return None
    return {"locations": locs_out, "origin_plants": origin_plants, "adapted_plants": adapted_plants, "pest_occurrences": []}


def _get_pest_host_plants(
    explorer: Any,
    local_index: Any,
    pest_keys: list[str],
    *,
    limit: int = 40,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Tra cứu nghịch đảo các cây trồng/giống bị hại hoặc kháng một :SauBenh (hỗ trợ cả Neo4j & Local-Index)."""
    keys = [str(k).strip() for k in (pest_keys or []) if str(k or "").strip()]
    if not keys:
        return [], []
    ents_out: list[dict[str, Any]] = []
    edges_out: list[dict[str, Any]] = []
    seen_e: set[str] = set()
    seen_r: set[tuple[str, str, str]] = set()
    rel_allow = {"BI_HAI_BOI", "NHIEM", "KHANG", "CHONG_CHIU", "DAC_TRI_CHO"}
    if local_index is not None:
        ent_by_key = getattr(local_index, "_entity_by_key", None) or getattr(local_index, "entity_by_key", None) or {}
        rels_by_key = getattr(local_index, "rels_by_key", None) or {}
        for pk in keys:
            pe = ent_by_key.get(pk) or {}
            pn = str(pe.get("ten") or pk)
            if pk not in seen_e:
                seen_e.add(pk)
                ents_out.append({"entity_key": pk, "label": "SauBenh", "ten": pn, "cach_goi": list(pe.get("cach_goi") or [])})
            for r in rels_by_key.get(pk) or ():
                rt = str(r.get("rel_type") or "")
                if rt not in rel_allow:
                    continue
                sk = str(r.get("src_key") or "")
                dk = str(r.get("dst_key") or "")
                other_k = sk if dk == pk else dk
                oe = ent_by_key.get(other_k) or {}
                ol = str(oe.get("sub_label") or oe.get("label") or "")
                if ol not in {"CayTrong", "GiongCay", "PhanNhomGiong"}:
                    continue
                on = str(oe.get("ten") or other_k)
                if other_k not in seen_e:
                    seen_e.add(other_k)
                    ents_out.append({"entity_key": other_k, "label": ol, "ten": on, "cach_goi": []})
                sig = (other_k, rt, pk)
                if sig not in seen_r and len(edges_out) < limit:
                    seen_r.add(sig)
                    edges_out.append({
                        "src_key": other_k,
                        "src_name": on,
                        "src_labels": [ol],
                        "rel_type": rt,
                        "dst_key": pk,
                        "dst_name": pn,
                        "dst_labels": ["SauBenh"],
                        "unit_id": str(r.get("unit_id") or ""),
                        "quote": str(r.get("quote") or ""),
                    })
    if not edges_out and getattr(explorer, "driver", None) is not None:
        try:
            with explorer.driver.session(database=explorer.database) as sess:
                rows = sess.run(
                    """
                    MATCH (p:ThucTheCayTrong)-[r:BI_HAI_BOI|NHIEM|KHANG|CHONG_CHIU]->(sb:SauBenh)
                    WHERE sb.concept_key IN $keys
                    RETURN coalesce(p.crop_key, p.variety_key, p.key) AS plant_key,
                           coalesce([l IN labels(p) WHERE NOT l IN ['ThucTheCayTrong', 'KhaiNiemMien']][0], labels(p)[0]) AS plant_label,
                           p.ten AS plant_name,
                           type(r) AS rel_type,
                           sb.concept_key AS pest_key,
                           sb.ten AS pest_name,
                           coalesce(r.unit_id, '') AS unit_id,
                           coalesce(r.quote, '') AS quote
                    LIMIT $lim
                    """,
                    keys=keys[:5],
                    lim=limit,
                ).data()
                for row in rows:
                    pk_r = str(row.get("pest_key") or "")
                    pn_r = str(row.get("pest_name") or pk_r)
                    ck_r = str(row.get("plant_key") or "")
                    cn_r = str(row.get("plant_name") or ck_r)
                    cl_r = str(row.get("plant_label") or "CayTrong")
                    rt_r = str(row.get("rel_type") or "BI_HAI_BOI")
                    if pk_r and pk_r not in seen_e:
                        seen_e.add(pk_r)
                        ents_out.append({"entity_key": pk_r, "label": "SauBenh", "ten": pn_r, "cach_goi": []})
                    if ck_r and ck_r not in seen_e:
                        seen_e.add(ck_r)
                        ents_out.append({"entity_key": ck_r, "label": cl_r, "ten": cn_r, "cach_goi": []})
                    if ck_r and pk_r and (ck_r, rt_r, pk_r) not in seen_r:
                        seen_r.add((ck_r, rt_r, pk_r))
                        edges_out.append({
                            "src_key": ck_r, "src_name": cn_r, "src_labels": [cl_r],
                            "rel_type": rt_r,
                            "dst_key": pk_r, "dst_name": pn_r, "dst_labels": ["SauBenh"],
                            "unit_id": str(row.get("unit_id") or ""),
                            "quote": str(row.get("quote") or ""),
                        })
        except (OSError, RuntimeError, AttributeError, TypeError, ValueError):
            pass
    return ents_out, edges_out


def _check_kg_taxonomy_premise_contradiction(
    query: str,
    mentioned_entities: list[dict[str, Any]],
    explorer: Any,
    *,
    local_index: Any = None,
) -> str | None:
    """Chặn tất định câu hỏi chứa tiền đề sai về họ/bộ/chi/loài thực vật đối chiếu trực tiếp với Neo4j."""
    qn = norm_vi_key(query or "")
    if not qn:
        return None
    m_rank = re.search(
        r"\b(?:thuộc|(?:được\s+)?xếp\s+vào|nằm\s+trong|là(?:\s+cây|\s+loại)?)\s+(họ|bộ|chi|loài)\s+(.+)",
        qn,
    )
    if not m_rank:
        return None
    is_open_tax = (
        bool(re.search(r"\b(?:họ|bộ|chi|loài)\s+(?:nào|gì|thực\s+vật\s+nào|thực\s+vật\s+gì)\b", qn))
        or bool(re.search(r"\bcó\s+(?:thuộc|(?:được\s+)?xếp\s+vào|nằm\s+trong|là)\b.+\bkhông\s*\??$", qn))
        or (
            bool(_PREMISE_OPEN_MARKERS)
            and any(m in qn for m in _PREMISE_OPEN_MARKERS if m not in {"nào", "gì"})
        )
    )
    has_assert_tax = (
        any(m in qn for m in _PREMISE_ASSERT_MARKERS)
        if _PREMISE_ASSERT_MARKERS
        else bool(
            re.search(
                r"\b(?:thuộc|(?:được\s+)?xếp\s+vào|nằm\s+trong|là(?:\s+cây|\s+loại)?)\s+(?:họ|bộ|chi|loài)\s+[a-zà-ỹđ]",
                qn,
            )
        )
    )
    if is_open_tax or not has_assert_tax:
        return None
    if not hasattr(explorer, "get_taxonomy_for_entities") and local_index is None:
        return None

    # Clause-scoped extraction so 2-clause truthful comparisons ("Cây lúa thuộc họ Hòa thảo còn cây bưởi da xanh cần đất gì?")
    # only check the plant subject belonging to the SAME clause as the taxonomy assertion.
    clauses = [c.strip() for c in re.split(r"\b(?:còn|trong\s+khi|nhưng|và)\b|[;,]", qn) if c.strip()]
    target_clause = next(
        (
            c for c in clauses
            if re.search(
                r"\b(?:thuộc|(?:được\s+)?xếp\s+vào|nằm\s+trong|là(?:\s+cây|\s+loại)?)\s+(họ|bộ|chi|loài)\s+([a-zà-ỹđ].+)",
                c,
            )
        ),
        qn,
    )
    m_clause = re.search(
        r"\b(?:thuộc|(?:được\s+)?xếp\s+vào|nằm\s+trong|là(?:\s+cây|\s+loại)?)\s+(họ|bộ|chi|loài)\s+(.+)",
        target_clause,
    )
    rank_vi = m_clause.group(1) if m_clause else m_rank.group(1)
    rank_key = _PREMISE_RANK_MAP.get(rank_vi, "ho")
    fam_span = m_clause.group(2) if m_clause else m_rank.group(2)
    subject_clause_before = target_clause[: m_clause.start()] if m_clause else qn
    asserted_fam_keys: set[str] = set()
    asserted_fam_names: set[str] = set()
    asserted_disp_parts: list[str] = []
    for e in mentioned_entities:
        if str(e.get("label") or "") != "PhanLoaiSinhHoc":
            continue
        ek = str(e.get("entity_key") or "").strip()
        ten = str(e.get("ten") or "").strip()
        aliases = [str(a).strip() for a in (e.get("cach_goi") or []) if str(a or "").strip()]
        surfaces = [ten, *aliases]
        if any(
            len(norm_vi_key(sf)) >= 3 and re.search(rf"(?<!\w){re.escape(norm_vi_key(sf))}(?!\w)", fam_span)
            for sf in surfaces
        ) or any(
            len(norm_vi_key(sf)) >= 3 and re.search(rf"(?<!\w){re.escape(norm_vi_key(sf))}(?!\w)", f"{rank_vi} {fam_span}")
            for sf in surfaces
        ):
            if ek:
                asserted_fam_keys.add(ek)
            if ten:
                asserted_fam_names.add(norm_vi_key(ten))
                if ten not in asserted_disp_parts:
                    asserted_disp_parts.append(ten)
            for al in aliases:
                an = norm_vi_key(al)
                if an:
                    asserted_fam_names.add(an)
    if not asserted_fam_keys and not asserted_fam_names:
        return None

    q_masked = mask_vi_compound_homonyms(subject_clause_before)
    plant_hits: list[tuple[dict[str, Any], str]] = []
    for e in mentioned_entities:
        lbl = str(e.get("label") or "")
        if lbl not in {"CayTrong", "GiongCay", "PhanNhomGiong"}:
            continue
        surf = _surface_match_in_query(subject_clause_before, subject_clause_before, q_masked, e)
        if not surf:
            continue
        # Loại bỏ tên cây chỉ xuất hiện ngay sau "họ/bộ/chi/loài " (vd "Đậu" trong "họ Đậu")
        occs = list(re.finditer(rf"(?<!\w){re.escape(surf)}(?!\w)", subject_clause_before))
        if occs and all(bool(re.search(r"(?<!\w)(?:họ|bộ|chi|loài)\s+$", subject_clause_before[: m.start()])) for m in occs):
            continue
        plant_hits.append((e, surf))
    if not plant_hits:
        return None

    longer_surfs = sorted({s for _e, s in plant_hits}, key=lambda s: (-len(s), s))
    kept_plant_keys: list[str] = []
    seen_pk: set[str] = set()
    for e, surf in plant_hits:
        covering = [
            ls for ls in longer_surfs
            if len(ls) > len(surf) and re.search(rf"(?<!\w){re.escape(surf)}(?!\w)", ls)
        ]
        if covering:
            residual = q_masked if len(surf.split()) == 1 else subject_clause_before
            for ls in covering:
                residual = re.sub(rf"(?<!\w){re.escape(ls)}(?!\w)", " ", residual)
            if not re.search(rf"(?<!\w){re.escape(surf)}(?!\w)", residual):
                continue
        ek = str(e.get("entity_key") or "").strip()
        if ek and ek not in seen_pk:
            seen_pk.add(ek)
            kept_plant_keys.append(ek)
    if not kept_plant_keys:
        return None

    tax_rows: list[dict[str, Any]] = []
    if hasattr(explorer, "get_taxonomy_for_entities"):
        try:
            tax_rows = _call_with_neo4j_retry(lambda: explorer.get_taxonomy_for_entities(kept_plant_keys[:4])) or []
        except (OSError, RuntimeError, ValueError):
            tax_rows = []
    if not tax_rows and local_index is not None:
        tax_rows = _get_taxonomy_for_entities_local(local_index, kept_plant_keys[:4])
    if not tax_rows:
        return None

    from wikicrop_kg.graph.neo4j_loader_v60 import infer_taxon_rank

    contradictions: list[str] = []
    for tr in tax_rows:
        rank_taxa = [
            tk for tk in (tr.get("taxa") or [])
            if (norm_vi_key(str(tk.get("rank") or "")) or infer_taxon_rank(str(tk.get("ten") or ""))) == rank_key
            and str(tk.get("ten") or "").strip()
        ]
        if not rank_taxa:
            continue
        matched_asserted = any(
            str(tk.get("taxon_key") or "") in asserted_fam_keys
            or norm_vi_key(str(tk.get("ten") or "")) in asserted_fam_names
            for tk in rank_taxa
        )
        if not matched_asserted:
            subj = str(tr.get("subject_name") or tr.get("crop_name") or "").strip()
            actual_name = str(rank_taxa[0].get("ten") or "").strip()
            if subj and actual_name:
                contradictions.append(f"{subj} thuộc {rank_vi} {actual_name}")
    if not contradictions:
        return None
    asserted_disp = ", ".join(asserted_disp_parts) if asserted_disp_parts else f"{rank_vi} được nêu"
    return (
        "Câu hỏi chứa tiền đề phân loại thực vật chưa chính xác theo WikiCrop: "
        + "; ".join(contradictions)
        + f" — không thuộc {rank_vi} {asserted_disp}."
    )


_DOMAIN_SUBJECT_LABELS = frozenset({
    "CayTrong", "GiongCay", "PhanNhomGiong", "NhomCay", "PhanLoaiSinhHoc",
    "SauBenh", "HoatChatDuongChat", "SanPhamVatTu", "TacGiaDonVi", "DiaDanh",
})


def _is_asking_if_banned(qn: str) -> bool:
    """Phân biệt câu hỏi 'có bị cấm không?' (Có — bị cấm) với 'có hợp pháp/dùng được không?' (Không — không được phép)."""
    return is_asking_if_banned_semantic(qn)


_AUX_INTENT_PROTOS_APP: dict[str, tuple[str, ...]] = {
    str(k): tuple(str(p) for p in (v.get("prototypes_vi") or ()) if str(p).strip())
    for k, v in (load_agronomic_concepts().get("aux_intent_prototypes") or {}).items()
    if isinstance(v, dict)
}


def _has_aux_intent_app(query: str, intent_name: str, *, embed_fn: Any = None, min_dense: float = 0.20, min_sparse: float = 0.14) -> bool:
    if not _AUX_INTENT_PROTOS_APP:
        return False
    scores, used_dense = score_named_prototype_groups(
        query or "",
        _AUX_INTENT_PROTOS_APP,
        cache_namespace="aux_app_intents_v75",
        embed_fn=embed_fn,
        top_k=1,
        use_r2=True,
    )
    return float(scores.get(intent_name, 0.0)) >= (min_dense if used_dense else min_sparse)


def _check_out_of_scope_query(
    query: str,
    *,
    entities: list[dict[str, Any]] | None = None,
    biocontrol_entities: list[dict[str, Any]] | None = None,
) -> str | None:
    """Từ chối an toàn các câu hỏi ngoài miền qua Semantic Router (không dùng whitelist từ khóa)."""
    if is_banned_bvtv_catalog_query(query):
        return None
    ood_kind = classify_out_of_scope_semantic(query, entities=entities)
    # F-06: Biocontrol/pathogenic fungus present in KG (e.g. Trichoderma, Phytophthora) is IN-DOMAIN agronomy
    if ood_kind == "mushroom_cultivation":
        qn_ood = norm_vi_key(query or "")
        veto_ents = biocontrol_entities if biocontrol_entities is not None else (entities or ())
        for e_ood in veto_ents:
            lbl_ood = str(e_ood.get("sub_label") or e_ood.get("label") or "")
            if lbl_ood not in {"SanPhamVatTu", "SauBenh"}:
                continue
            for nm_ood in [str(e_ood.get("ten") or ""), *(str(a) for a in (e_ood.get("cach_goi") or e_ood.get("aliases") or []))]:
                nmn = norm_vi_key(nm_ood)
                if len(nmn) >= 3 and re.search(rf"(?<!\w){re.escape(nmn)}(?!\w)", qn_ood):
                    return None
    if ood_kind == "realtime_weather":
        return (
            "Kho tri thức nông học WikiCrop chỉ lưu trữ dữ liệu kỹ thuật canh tác, giống cây, "
            "phân loại và sâu bệnh; không chứa dữ liệu dự báo thời tiết hoặc khí tượng theo thời gian thực."
        )
    if ood_kind == "household_cooking":
        return (
            "Kho tri thức nông học WikiCrop chỉ lưu trữ dữ liệu kỹ thuật canh tác, giống cây, "
            "phân loại và sâu bệnh; không chứa công thức nấu ăn hoặc hướng dẫn chế biến ẩm thực gia đình."
        )
    if ood_kind == "market_price":
        return (
            "Kho tri thức nông học WikiCrop chỉ lưu trữ dữ liệu kỹ thuật canh tác, giống cây, "
            "phân loại và sâu bệnh; không chứa dữ liệu giá cả thị trường hoặc giao dịch theo thời gian thực."
        )
    if ood_kind == "aquaculture_livestock":
        return (
            "Kho tri thức nông học WikiCrop chuyên về cây trồng, giống cây, phân loại thực vật và sâu bệnh hại cây; "
            "không chứa dữ liệu kỹ thuật chăn nuôi gia súc, gia cầm hoặc nuôi trồng thủy sản."
        )
    if ood_kind == "software_tech":
        return (
            "Kho tri thức nông học WikiCrop chuyên về cây trồng và kỹ thuật nông học; "
            "không hỗ trợ lập trình, phần mềm hay tư vấn thiết bị công nghệ."
        )
    if ood_kind == "finance_business":
        return (
            "Kho tri thức nông học WikiCrop chuyên về cây trồng và kỹ thuật nông học; "
            "không chứa dữ liệu tài chính, giá vàng, tiền điện tử, tỷ giá hoặc đầu tư."
        )
    if ood_kind == "human_medicine":
        return (
            "Kho tri thức nông học WikiCrop chuyên về cây trồng và kỹ thuật nông học; "
            "không tư vấn y tế, chẩn đoán bệnh hay liều dùng thuốc điều trị cho người."
        )
    if ood_kind == "sports_entertainment":
        return (
            "Kho tri thức nông học WikiCrop chuyên về cây trồng và kỹ thuật nông học; "
            "không chứa thông tin thể thao, lịch thi đấu, phim ảnh hay giải trí."
        )
    if ood_kind == "mushroom_cultivation":
        return (
            "Kho tri thức nông học WikiCrop chuyên về cây trồng, giống cây, phân loại thực vật và sâu bệnh hại cây; "
            "hiện chưa lưu trữ dữ liệu kỹ thuật làm phôi hoặc nuôi trồng nấm ăn, nấm dược liệu."
        )
    if ood_kind == "general_non_agronomy":
        return (
            "Kho tri thức nông học WikiCrop chỉ hỗ trợ câu hỏi về cây trồng, giống cây, canh tác, "
            "phân loại thực vật và sâu bệnh hại cây; câu hỏi này nằm ngoài phạm vi tri thức của hệ thống."
        )
    return None


_FOCUS_ENTITY_LABELS = frozenset({
    "GiongCay", "PhanNhomGiong", "CayTrong",
    "SauBenh", "HoatChatDuongChat", "SanPhamVatTu",
    "TacGiaDonVi", "DiaDanh", "PhanLoaiSinhHoc", "NhomCay",
})


def _surface_match_in_query(
    query: str,
    q_norm: str,
    q_masked: str,
    entity: dict[str, Any],
) -> str:
    """Trả về bề mặt khớp chính xác dài nhất của thực thể trong câu hỏi (che đồng âm & alias nhiễu)."""
    canon_raw = str(entity.get("ten") or entity.get("ten_chinh") or "").strip()
    canon_norm = norm_vi_key(canon_raw)
    lbl = str(entity.get("label") or "")
    best_surf = ""
    for raw_sf in [canon_raw, *(str(a or "").strip() for a in (entity.get("cach_goi") or []))]:
        sf_n = norm_vi_key(raw_sf)
        if len(sf_n) < 2:
            continue
        if _CASE_SENSITIVE_ABBREV_RE.fullmatch(raw_sf) and not re.search(
            rf"(?<![A-Za-z0-9_]){re.escape(raw_sf)}(?![A-Za-z0-9_])",
            query or "",
        ):
            continue
        is_chem_symbol = bool(
            lbl in {"HoatChatDuongChat", "SanPhamVatTu"}
            and len(raw_sf) <= 6
            and " " not in raw_sf
            and re.fullmatch(r"[A-Za-z0-9]+", raw_sf)
            and sum(1 for ch in raw_sf if ch.isupper()) >= 2
        )
        if is_chem_symbol and not re.search(
            rf"(?<![A-Za-z0-9_]){re.escape(raw_sf)}(?![A-Za-z0-9_])",
            query or "",
        ):
            continue
        is_single = len(sf_n.split()) == 1
        if (
            is_single
            and lbl in {"GiongCay", "CayTrong", "PhanNhomGiong"}
            and sf_n != canon_norm
            and sf_n in GENERIC_SINGLE_WORD_ALIAS_NOISE
        ):
            continue
        hay = q_masked if is_single else q_norm
        hit_sf = bool(re.search(rf"(?<!\w){re.escape(sf_n)}(?!\w)", hay))
        if not hit_sf and (any(ch.isdigit() for ch in sf_n) or any(ch.isdigit() for ch in hay)):
            sf_fold = fold_code_tokens_d_stroke(sf_n)
            hay_fold = fold_code_tokens_d_stroke(hay)
            if sf_fold != sf_n or hay_fold != hay:
                hit_sf = bool(re.search(rf"(?<!\w){re.escape(sf_fold)}(?!\w)", hay_fold))
        if hit_sf and len(sf_n) > len(best_surf):
            best_surf = sf_n
    if not best_surf and lbl in {"GiongCay", "PhanNhomGiong", "CayTrong"}:
        fz = fuzzy_match_entity_in_query(query, entity)
        if fz is not None:
            best_surf = fz[0]
    return best_surf


def _surface_match_exact_flag(
    query: str,
    q_norm: str,
    q_masked: str,
    entity: dict[str, Any],
) -> tuple[str, bool]:
    """Return `(matched_surface, is_fuzzy)` so focus decoding always prioritizes exact matches over fuzzy."""
    surf = _surface_match_in_query(query, q_norm, q_masked, entity)
    if not surf:
        return "", False
    lbl = str(entity.get("label") or "")
    if lbl not in {"GiongCay", "PhanNhomGiong", "CayTrong"}:
        return surf, False
    canon_raw = str(entity.get("ten") or entity.get("ten_chinh") or "").strip()
    for raw_sf in [canon_raw, *(str(a or "").strip() for a in (entity.get("cach_goi") or []))]:
        sf_n = norm_vi_key(raw_sf)
        if sf_n == surf:
            hay = q_masked if len(sf_n.split()) == 1 else q_norm
            if re.search(rf"(?<!\w){re.escape(sf_n)}(?!\w)", hay):
                return surf, False
            if any(ch.isdigit() for ch in sf_n) or any(ch.isdigit() for ch in hay):
                sf_fold = fold_code_tokens_d_stroke(sf_n)
                hay_fold = fold_code_tokens_d_stroke(hay)
                if (sf_fold != sf_n or hay_fold != hay) and re.search(rf"(?<!\w){re.escape(sf_fold)}(?!\w)", hay_fold):
                    return surf, False
    return surf, True


def _asks_specific_crop_attr(query: str, q_intents: set[str] | frozenset[str] = ()) -> bool:
    """Return True when a crop query asks a specific attribute (nutrition, cultivation, pest, traits) rather than a variety catalog."""
    qn = norm_vi_key(query or "")
    if set(q_intents or ()) & {
        "composition_metrics",
        "season_cultivation",
        "pesticide_treatment",
        "pest_damage",
    }:
        return True
    return any(
        k in qn
        for k in (
            "nhạy cảm", "nhay cam", "dùng để", "dung de", "công dụng", "cong dung",
            "dưỡng chất", "duong chat", "vitamin", "dinh dưỡng", "dinh duong",
            "hàm lượng", "ham luong", "protein", "calo", "kcal", "khoáng chất", "khoang chat",
            "thành phần", "thanh phan", "đường", "brix", "tinh bột", "chất xơ", "chất béo",
            "tài nguyên gen", "tai nguyen gen", "nguồn gen", "nguon gen", "gen kháng",
            "bộ phận", "bo phan", "giai đoạn", "giai doan", "vòng đời",
            "chắn gió", "đối chứng", "kế nhiệm", "ký chủ phụ", "phát sinh", "triệu chứng",
            "thời gian cách ly", "thoi gian cach ly", "cách ly", "xen canh", "luân canh",
        )
    )


def _should_run_location_inverse(
    query: str,
    *,
    crop_only_keys: list[str] | tuple[str, ...] | set[str] = (),
    q_intents: set[str] | frozenset[str] = (),
) -> bool:
    """Run location inverse lookup unless the query targets a specific crop for cultivation/traits/pests."""
    qn = norm_vi_key(query or "")
    _strict_loc_var_phrases = (
        "giống nào", "giong nao", "những giống", "nhung giong", "các giống", "cac giong",
        "loài nào", "loai nao", "cây nào", "cay nao", "đặc sản nào", "dac san nao",
        "những cây", "nhung cay", "các cây", "cac cay",
    )
    # Q48 root fix: cultivation/pest query naming a specific unindexed plant ("kỹ thuật trồng cây nho Mẫu Đơn ở Nhật Bản")
    # must NOT fall back to listing unrelated crops from that country/location.
    if (
        not any(k in qn for k in _strict_loc_var_phrases)
        and re.search(
            r"\b(?:kỹ\s+thuật\s+trồng|cách\s+trồng|chăm\s+sóc|bón\s+phân|thu\s+hoạch|sâu\s+bệnh\s+(?:trên|hại))\s+(?:cây|giống)\s+(?!nào\b|gì\b|trồng\s+nào\b|đặc\s+sản\b|ăn\s+quả\b|công\s+nghiệp\b|lương\s+thực\b)",
            qn,
        )
    ):
        return False
    if not crop_only_keys:
        return True
    intents = set(q_intents or ())
    if any(k in qn for k in _strict_loc_var_phrases):
        return True
    _cultivation_or_control_cues = (
        "kỹ thuật", "ky thuat", "cách trồng", "cach trong", "làm đất", "lam dat",
        "lên liếp", "len liep", "bón phân", "bon phan", "phòng trừ", "phong tru",
        "trị bệnh", "tri benh", "phun thuốc", "phun thuoc",
        "sâu bệnh", "sau benh", "bệnh hại", "benh hai", "dịch hại", "dich hai",
    )
    if _asks_specific_crop_attr(query, intents) or any(k in qn for k in _cultivation_or_control_cues):
        return False
    _soft_loc_var_phrases = (
        "xuất xứ", "xuat xu", "nguồn gốc", "nguon goc",
        "thích nghi", "thich nghi", "phổ biến", "pho bien", "trồng nhiều", "trong nhieu",
    )
    if any(k in qn for k in _soft_loc_var_phrases):
        return True
    if intents & {"variety_list", "variety_catalog", "origin_author", "pedigree_origin", "broad_overview"}:
        return True
    return bool(
        re.match(r"^(?:các\s+|những\s+|danh\s+sách\s+|liệt\s+kê\s+)?(?:giống|giong|loại|loai)\b", qn)
    )


def _verify_chemical_context_dense(
    query: str,
    surface: str,
    entity: dict[str, Any],
    embed_fn: Any,
    *,
    min_margin: float = 0.03,
) -> bool:
    """Xác minh ngữ cảnh Bi-Encoder (zero whitelist, zero regex) cho HoatChatDuongChat/SanPhamVatTu.

    Khi câu hỏi không có ý định thuốc/sâu bệnh rõ ràng, đặt thẻ `[ENT] <surface> [ENT]` vào ngữ cảnh gốc
    và so sánh cosine E5 với verbalization của nút hóa chất vs ngữ cảnh địa phương/cây trồng trung tính.
    Kết quả thực nghiệm trên E5-small: thuốc thật `diff = +0.063..+0.123`, va chạm cắt biên từ `diff = -0.003..+0.002`.
    """
    if embed_fn is None or not surface or not query:
        return True
    qn = norm_vi_key(query)
    sn = norm_vi_key(surface)
    m = re.search(rf"(?<!\w){re.escape(sn)}(?!\w)", qn)
    if not m:
        return True
    left = qn[: m.start()].strip()
    right = qn[m.end() :].strip()
    tagged = f"{left} [ENT] {sn} [ENT] {right}".strip()
    ten = str(entity.get("ten") or entity.get("ten_chinh") or surface).strip()
    chem_desc = f"hoạt chất thuốc bảo vệ thực vật trừ nấm bệnh: {ten}"
    nonchem_desc = "nguồn gốc địa phương đặc điểm giống cây trồng"
    try:
        import math

        v_q = embed_fn(tagged)
        v_c = embed_fn(chem_desc)
        v_n = embed_fn(nonchem_desc)

        def _cos(a: list[float], b: list[float]) -> float:
            if not a or not b or len(a) != len(b):
                return 0.0
            dot = sum(x * y for x, y in zip(a, b, strict=True))
            na = math.sqrt(sum(x * x for x in a))
            nb = math.sqrt(sum(y * y for y in b))
            return dot / (na * nb) if (na > 0 and nb > 0) else 0.0

        return (_cos(v_q, v_c) - _cos(v_q, v_n)) >= min_margin
    except (OSError, RuntimeError, TypeError, ValueError):
        return True


def _resolve_query_focus_entities(
    query: str,
    entities: list[dict[str, Any]],
    *,
    embed_fn: Any = None,
) -> dict[str, Any]:
    """Xác định chính xác thực thể đích trung tâm và chế độ vẽ đồ thị cho câu hỏi.

    Áp dụng Longest-Span Non-Overlapping Decoding ở mức tọa độ `(start, end)` trên chuỗi
    chuẩn hóa để triệt tiêu mọi xung đột cắt ngang ranh giới từ (vd "gốc đồng" giao một phần
    với "đồng bằng sông cửu long") mà không dùng bất kỳ whitelist hay regex từ khóa cứng nào.
    """
    qn = norm_vi_key(query or "")
    q_masked = mask_vi_compound_homonyms(qn)
    hits_with_span: list[tuple[dict[str, Any], str, tuple[int, int], bool]] = []
    for e in entities:
        ek = str(e.get("entity_key") or "").strip()
        lbl = str(e.get("label") or "")
        if not ek or lbl not in _FOCUS_ENTITY_LABELS:
            continue
        surf, is_fz = _surface_match_exact_flag(query, qn, q_masked, e)
        if not surf:
            continue
        hay = q_masked if len(surf.split()) == 1 else qn
        m_sp = re.search(rf"(?<!\w){re.escape(surf)}(?!\w)", hay)
        span = (m_sp.start(), m_sp.end()) if m_sp else (0, len(surf))
        hits_with_span.append((e, surf, span, is_fz))

    # Exact-First + Longest-Span Non-Overlapping Decoding:
    # NEVER let a fuzzy match suppress an exact match overlapping it (e.g. fuzzy "xoài trong" -> xoai_tuong vs exact "xoài").
    def _focus_sort_key(item: tuple[dict[str, Any], str, tuple[int, int], bool]) -> tuple[int, int, int, int, str]:
        e_i, s_i, (st_i, en_i), is_fz_i = item
        lbl_i = str(e_i.get("label") or "")
        prio_i = (
            2 if lbl_i in {"GiongCay", "PhanNhomGiong"}
            else (1 if lbl_i == "CayTrong" else (-1 if lbl_i == "NhomCay" else 0))
        )
        return (1 if is_fz_i else 0, -(en_i - st_i), -len(s_i), -prio_i, str(e_i.get("entity_key") or ""))

    hits: list[tuple[dict[str, Any], str]] = [(e, s) for e, s, _, _ in hits_with_span]
    filtered_hits: list[tuple[dict[str, Any], str]] = []
    accepted_spans: list[tuple[int, int, bool]] = []
    for e, surf, (st, en), _is_fz in sorted(hits_with_span, key=_focus_sort_key):
        e_lbl = str(e.get("label") or "")
        is_stub_pn = e_lbl == "PhanNhomGiong" and str(e.get("coverage_status") or "") == "mention_only"
        overlaps = any(
            (not (a_stub and e_lbl == "CayTrong")) and (not (en <= a_st or st >= a_en))
            for a_st, a_en, a_stub in accepted_spans
        )
        if overlaps:
            # Check if canonical name matches cleanly outside already-accepted spans
            canon_raw_e = str(e.get("ten") or e.get("ten_chinh") or "").strip()
            canon_norm_e = norm_vi_key(canon_raw_e)
            if (
                canon_norm_e
                and canon_norm_e != surf
                and len(canon_norm_e) >= 2
                and (
                    not _CASE_SENSITIVE_ABBREV_RE.fullmatch(canon_raw_e)
                    or re.search(rf"(?<![A-Za-z0-9_]){re.escape(canon_raw_e)}(?![A-Za-z0-9_])", query or "")
                )
            ):
                hay_c = q_masked if len(canon_norm_e.split()) == 1 else qn
                m_c = next(
                    (
                        mc for mc in re.finditer(rf"(?<!\w){re.escape(canon_norm_e)}(?!\w)", hay_c)
                        if not any(
                            (not (a_stub and e_lbl == "CayTrong")) and (not (mc.end() <= a_st or mc.start() >= a_en))
                            for a_st, a_en, a_stub in accepted_spans
                        )
                    ),
                    None,
                )
                if m_c is not None:
                    accepted_spans.append((m_c.start(), m_c.end(), is_stub_pn))
                    filtered_hits.append((e, canon_norm_e))
                    continue
            continue
        accepted_spans.append((st, en, is_stub_pn))
        filtered_hits.append((e, surf))

    # Loại bỏ nút phân nhóm phương pháp chọn tạo chung chung, sâu bệnh bao quát & vật tư quá chung
    generic_dropped: set[str] = set()
    has_specific_plant = any(str(e.get("label") or "") in {"GiongCay", "CayTrong"} for e, _ in filtered_hits)
    has_breeding_verb_ctx = bool(
        re.search(r"\b(?:được|từ|bằng|theo|phương\s+pháp)\s+(?:lai\s+tạo|chọn\s+lọc|nhập\s+nội)\b", qn)
    )
    cleaned_hits: list[tuple[dict[str, Any], str]] = []
    for e, surf in filtered_hits:
        lbl_h = str(e.get("label") or "")
        ten_h = norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or ""))
        ek_h = str(e.get("entity_key") or "")
        if lbl_h == "SauBenh" and ten_h in _GENERIC_UMBRELLA_PEST:
            if ek_h:
                generic_dropped.add(ek_h)
            continue
        if lbl_h in {"SanPhamVatTu", "HoatChatDuongChat"} and (
            ten_h in _GENERIC_UMBRELLA_MAT
            or ek_h in {"sanphamvattu:giong", "sanphamvattu:dat", "sanphamvattu:nuoc", "sanphamvattu:phan"}
        ):
            if ek_h:
                generic_dropped.add(ek_h)
            continue
        if (
            lbl_h == "PhanNhomGiong"
            and ten_h in _GENERIC_BREEDING_PHAN_NHOM
            and (has_specific_plant or has_breeding_verb_ctx)
        ):
            if ek_h:
                generic_dropped.add(ek_h)
            continue
        cleaned_hits.append((e, surf))
    filtered_hits = cleaned_hits

    by_lbl = lambda lbls: [e for e, _s in filtered_hits if str(e.get("label") or "") in lbls]
    exact_vars = by_lbl({"GiongCay", "PhanNhomGiong"})
    exact_mats = by_lbl({"HoatChatDuongChat", "SanPhamVatTu"})
    exact_pests = by_lbl({"SauBenh"})
    exact_crops = by_lbl({"CayTrong"})
    exact_groups = by_lbl({"NhomCay"})
    exact_others = by_lbl({"TacGiaDonVi", "DiaDanh", "PhanLoaiSinhHoc"})
    taxon_list_intent = any(k in qn for k in ("thuộc họ", "thuộc bộ", "thuộc chi", "thuộc loài", "họ nào", "chi nào", "các loài thuộc"))
    taxon_label_dropped: set[str] = set()
    if any(str(e.get("label") or "") == "PhanLoaiSinhHoc" for e in exact_others) and (
        taxon_list_intent or re.search(r"\b(?:họ|bộ|chi|loài|phân\s+họ)\s+\w+", qn)
    ):
        kept_crops: list[dict[str, Any]] = []
        for ce in exact_crops:
            c_surf = _surface_match_in_query(query, qn, q_masked, ce)
            if not c_surf:
                kept_crops.append(ce)
                continue
            occs = list(re.finditer(rf"(?<!\w){re.escape(c_surf)}(?!\w)", qn))
            all_after_rank = bool(occs) and all(
                bool(re.search(r"(?<!\w)(?:họ|bộ|chi|loài|phân\s+họ)\s+$", qn[: m.start()]))
                for m in occs
            )
            if all_after_rank:
                taxon_label_dropped.add(str(ce.get("entity_key") or ""))
            else:
                kept_crops.append(ce)
        exact_crops = kept_crops
    has_explicit_mat_intent = (
        any(str(e.get("label") or "") == "HoatChatDuongChat" for e in exact_mats)
        or _has_aux_intent_app(query, "material_usage_ask", embed_fn=embed_fn)
    )

    q_intents = classify_query_intents_semantic(qn, entities=entities)
    # Descriptive mention-only PhanNhomGiong stubs (e.g. "giống lúa ngắn ngày", 0 facts) must NOT hijack
    # a trait-based recommendation/comparison away from its real CayTrong anchor ("Lúa").
    if any(
        str(e.get("label") or "") == "PhanNhomGiong"
        and str(e.get("coverage_status") or "") == "mention_only"
        for e in exact_vars
    ) and exact_crops:
        from wikicrop_kg.graph.semantic_router import detect_recommendation_traits_semantic

        if detect_recommendation_traits_semantic(query, embed_fn=embed_fn, entities=entities):
            kept_ev: list[dict[str, Any]] = []
            for ev in exact_vars:
                if str(ev.get("label") or "") == "PhanNhomGiong" and str(ev.get("coverage_status") or "") == "mention_only":
                    if ev.get("entity_key"):
                        generic_dropped.add(str(ev["entity_key"]))
                else:
                    kept_ev.append(ev)
            exact_vars = kept_ev
    # Dense E5 contextual mention verification for HoatChatDuongChat / SanPhamVatTu without chemical/pest intent
    if (
        embed_fn is not None
        and exact_mats
        and not exact_pests
        and not ({"pesticide_treatment", "bvtv_legality"} & q_intents)
    ):
        verified_mats: list[dict[str, Any]] = []
        for me in exact_mats:
            m_surf = _surface_match_in_query(query, qn, q_masked, me) or str(me.get("ten") or "")
            if _verify_chemical_context_dense(query, m_surf, me, embed_fn):
                verified_mats.append(me)
            elif me.get("entity_key"):
                generic_dropped.add(str(me["entity_key"]))
        exact_mats = verified_mats
        has_explicit_mat_intent = bool(
            any(str(e.get("label") or "") == "HoatChatDuongChat" for e in exact_mats)
            or _has_aux_intent_app(query, "material_usage_ask", embed_fn=embed_fn)
        )
    is_comparison_q = "comparison" in q_intents
    is_relational_cross_q = ("cross_crop_rel" in q_intents) or any(
        k in qn
        for k in (
            "xen canh",
            "trồng xen",
            "xen với",
            "cây trồng xen",
            "luân canh",
            "gốc ghép",
            "chắn gió",
            "chan gio",
            "đối chứng",
            "doi chung",
            "kế nhiệm",
            "ke nhiem",
        )
    )
    is_variety_list_q = "variety_list" in q_intents
    if len(exact_vars) == 1 and not exact_crops:
        # Single specific variety focus (e.g. "Giống lúa ST25 có năng suất...?") is not a broad comparison/list
        is_comparison_q = False
        is_variety_list_q = False
    wants_pedigree_q = "pedigree_origin" in q_intents

    # Xác định primary_focus_keys & primary_entity_key theo thứ tự ưu tiên rõ ràng
    primary_focus_ents: list[dict[str, Any]] = []
    primary_entity_key = ""
    if exact_vars:
        primary_focus_ents = [*exact_vars]
        if is_comparison_q or re.search(r"\b(?:và|với|như|cùng)\b", qn):
            var_names_low = [norm_vi_key(str(v.get("ten") or "")) for v in exact_vars]
            for e in [*exact_crops, *exact_pests, *exact_mats]:
                e_lbl = str(e.get("label") or "")
                e_name_n = norm_vi_key(str(e.get("ten") or ""))
                if not is_comparison_q and e_lbl == "CayTrong" and e_name_n and any(e_name_n in vn for vn in var_names_low):
                    continue
                if str(e["entity_key"]) not in {str(x["entity_key"]) for x in primary_focus_ents}:
                    primary_focus_ents.append(e)
        primary_entity_key = str(exact_vars[0]["entity_key"])
    elif exact_mats and (has_explicit_mat_intent or not (exact_crops or exact_pests or exact_others)):
        primary_focus_ents = [*exact_mats, *exact_crops, *exact_pests] if (is_comparison_q or exact_crops or exact_pests) else [*exact_mats]
        primary_entity_key = str(exact_mats[0]["entity_key"])
    elif exact_pests and exact_crops:
        # Câu "bệnh đạo ôn trên lúa" -> cả 2 là focus; nếu câu bắt đầu bằng "bệnh ..." hoặc hỏi về bệnh thì ưu tiên pest hoặc crop
        primary_focus_ents = [*exact_crops, *exact_pests]
        q_starts_pest = bool(re.match(r"^(?:bệnh|sâu|rầy|rệp|bọ|nhện|nấm)\b", qn))
        primary_entity_key = str(exact_pests[0]["entity_key"] if q_starts_pest and "phòng trừ" not in qn else exact_crops[0]["entity_key"])
    elif exact_pests:
        primary_focus_ents = [*exact_pests]
        primary_entity_key = str(exact_pests[0]["entity_key"])
    elif exact_crops:
        primary_focus_ents = [*exact_crops]
        primary_entity_key = str(exact_crops[0]["entity_key"])
    elif exact_others:
        primary_focus_ents = [*exact_others]
        primary_entity_key = str(exact_others[0]["entity_key"])
    elif exact_groups:
        primary_focus_ents = [*exact_groups]
        primary_entity_key = str(exact_groups[0]["entity_key"])

    primary_focus_keys = {str(e["entity_key"]) for e in primary_focus_ents if e.get("entity_key")}
    return {
        "exact_vars": exact_vars,
        "exact_mats": exact_mats,
        "exact_pests": exact_pests,
        "exact_crops": exact_crops,
        "exact_groups": exact_groups,
        "exact_others": exact_others,
        "primary_focus_keys": primary_focus_keys,
        "primary_entity_key": primary_entity_key,
        "is_comparison_q": is_comparison_q,
        "is_relational_cross_q": is_relational_cross_q,
        "is_variety_list_q": is_variety_list_q,
        "wants_pedigree_q": wants_pedigree_q,
        "q_intents": q_intents,
        "dropped_keys": (
            {
                str(e.get("entity_key") or "")
                for e, _s in hits
                if (e, _s) not in filtered_hits and e.get("entity_key")
            }
            | taxon_label_dropped
            | generic_dropped
        ),
    }


def _synthesize_material_edges(
    mat_ents: list[dict[str, Any]],
    safe_facts: list[dict[str, Any]],
    material_rows: list[dict[str, Any]],
    existing_rels: list[dict[str, Any]],
    *,
    max_edges: int | None = None,
) -> list[dict[str, Any]]:
    """Tổng hợp cạnh quan hệ grounded cho câu hỏi hoạt chất/vật tư từ dữ kiện HuongDanDacTri và material_usage."""
    out = list(existing_rels)
    seen = {(str(r.get("src_key") or ""), str(r.get("rel_type") or ""), str(r.get("dst_key") or "")) for r in out}

    def _add(sk: str, sn: str, sl: list[str], rt: str, dk: str, dn: str, dl: list[str]) -> None:
        if not sk or not dk or sk == dk or (max_edges is not None and len(out) >= max_edges):
            return
        sig = (sk, rt, dk)
        if sig in seen:
            return
        seen.add(sig)
        out.append({
            "src_key": sk,
            "src_name": sn,
            "src_labels": sl,
            "rel_type": rt,
            "dst_key": dk,
            "dst_name": dn,
            "dst_labels": dl,
        })

    for me in mat_ents:
        mk = str(me.get("entity_key") or "").strip()
        mn = str(me.get("ten") or mk).strip()
        ml = [str(me.get("label") or "HoatChatDuongChat")]
        mn_norm = norm_vi_key(mn)
        if not mk or not mn_norm:
            continue

        for mr in material_rows or []:
            if str(mr.get("material_key") or "") != mk:
                continue
            for prod in (mr.get("linked_products") or []):
                p_nm = str(prod or "").strip()
                if p_nm and norm_vi_key(p_nm) != mn_norm:
                    p_key = f"sanphamvattu:{norm_vi_key(p_nm).replace(' ', '_')}"
                    _add(p_key, p_nm, ["SanPhamVatTu"], "CHUA_HOAT_CHAT", mk, mn, ml)
            for pest in (mr.get("target_pests") or []):
                pest_nm = str(pest or "").strip()
                if pest_nm:
                    pest_key = f"saubenh:{norm_vi_key(pest_nm).replace(' ', '_')}"
                    _add(mk, mn, ml, "DAC_TRI_CHO", pest_key, pest_nm, ["SauBenh"])
            s_key = str(mr.get("subject_key") or "").strip()
            s_nm = str(mr.get("subject_name") or "").strip()
            if s_key and s_nm:
                _add(s_key, s_nm, ["CayTrong"], "SU_DUNG_VAT_TU", mk, mn, ml)

        for f in safe_facts or []:
            if f.get("fact_type") != "HuongDanDacTri":
                continue
            mats_f = [norm_vi_key(str(x or "")) for x in (f.get("materials") or [])]
            ckeys_f = {
                str(x or "")
                for x in (
                    *(f.get("concept_keys") or []),
                    *(f.get("active_ingredient_keys") or []),
                    *(f.get("product_keys") or []),
                )
            }
            if mk not in ckeys_f and not any(mn_norm in m_str or m_str == mn_norm for m_str in mats_f if m_str):
                continue
            for pest in (f.get("target_pests") or []):
                pest_nm = str(pest or "").strip()
                if pest_nm:
                    pest_key = f"saubenh:{norm_vi_key(pest_nm).replace(' ', '_')}"
                    _add(mk, mn, ml, "DAC_TRI_CHO", pest_key, pest_nm, ["SauBenh"])
            s_key = str(f.get("subject_key") or "").strip()
            s_nm = str(f.get("subject_name") or "").strip()
            if s_key and s_nm:
                _add(s_key, s_nm, ["CayTrong"], "SU_DUNG_VAT_TU", mk, mn, ml)
    return out[:max_edges] if max_edges else out


def _cap_open_profile_hub_edges(
    edge_list: list[dict[str, Any]],
    primary_entity_key: str,
    *,
    max_per_facet: int = 5,
    max_total: int = 32,
) -> list[dict[str, Any]]:
    """Apply balanced per-facet degree capping for genuinely open-ended super-hub profiles."""
    if len(edge_list) <= max_total:
        return edge_list

    _facet_map = {
        "THUOC_PHAN_LOAI": "taxonomy",
        "CO_XUAT_XU_TU": "origin",
        "DUOC_CHON_TAO_BOI": "origin",
        "CO_NGUON_GOC_TU": "origin",
        "LUAN_CANH_VOI": "cropping_system",
        "XEN_CANH_VOI": "cropping_system",
        "LAM_GOC_GHEP_CHO": "cropping_system",
        "HO_TRO_CHAN_GIO": "cropping_system",
        "KE_NHIEM": "cropping_system",
        "THAY_THE_CHO": "cropping_system",
        "BAO_GOM": "varieties",
        "KHANG": "pests",
        "CHONG_CHIU": "pests",
        "BI_HAI_BOI": "pests",
        "NHIEM": "pests",
        "CO_TRIEU_CHUNG": "pests",
        "TRUYEN_BOI": "pests",
        "GAY_HAI_TREN": "pests",
        "THICH_HOP_VOI": "ecology",
        "CHIU_DUOC": "ecology",
        "NHAY_CAM_VOI": "ecology",
        "THICH_NGHI_TAI": "region",
        "CO_GIAI_DOAN": "cultivation",
        "CO_BO_PHAN": "anatomy",
        "DUNG_DE": "uses",
        "CUNG_CAP_DUONG_CHAT": "nutrition",
        "SU_DUNG_VAT_TU": "materials",
        "DAC_TRI_CHO": "materials",
        "CHUA_HOAT_CHAT": "materials",
        "TRANH_VAT_TU": "materials",
    }
    _facet_caps = {
        "taxonomy": 6,
        "origin": 5,
        "cropping_system": 5,
        "varieties": 6,
        "pests": 6,
        "ecology": 5,
        "region": 4,
        "cultivation": 4,
        "anatomy": 3,
        "uses": 3,
        "nutrition": 3,
        "materials": 3,
        "other": 3,
    }
    _facet_order = (
        "taxonomy",
        "origin",
        "cropping_system",
        "varieties",
        "pests",
        "ecology",
        "region",
        "cultivation",
        "anatomy",
        "uses",
        "nutrition",
        "materials",
        "other",
    )

    def _edge_prio(r: dict[str, Any]) -> tuple[int, int, str]:
        touches_p = 0 if (
            primary_entity_key
            and (str(r.get("src_key") or "") == primary_entity_key or str(r.get("dst_key") or "") == primary_entity_key)
        ) else 1
        dl = set(r.get("dst_labels") or [])
        lbl_p = (
            0 if (dl & {"PhanLoaiSinhHoc", "GiongCay", "PhanNhomGiong"})
            else (1 if (dl & {"SauBenh", "DieuKienMoiTruong", "TacGiaDonVi"}) else 2)
        )
        return (touches_p, lbl_p, str(r.get("dst_name") or r.get("dst_key") or ""))

    buckets: dict[str, list[dict[str, Any]]] = {}
    for r in edge_list:
        f_name = _facet_map.get(str(r.get("rel_type") or ""), "other")
        buckets.setdefault(f_name, []).append(r)

    capped: list[dict[str, Any]] = []
    for f_name in _facet_order:
        items = buckets.get(f_name)
        if not items:
            continue
        items.sort(key=_edge_prio)
        f_cap = min(_facet_caps.get(f_name, max_per_facet), max_per_facet if f_name not in {"taxonomy", "varieties", "pests"} else _facet_caps.get(f_name, 6))
        for r in items[:f_cap]:
            capped.append(r)
            if len(capped) >= max_total:
                return capped
    return capped


def _resolve_retrieval_budget(query: str, mode: str, requested_top_k: int) -> tuple[int, int]:
    """Tính ngân sách truy xuất vector và số đoạn dẫn chứng (requested_top_k=0 -> tự động co giãn)."""
    if requested_top_k > 0:
        return requested_top_k, requested_top_k
    qn = norm_vi_key(query or "")
    is_broad = (
        mode == "global"
        or len((query or "").split()) >= 18
        or "large_budget" in classify_query_intents_semantic(qn)
    )
    if is_broad:
        return 20, 50
    return 8, 30


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    mode: Literal["auto", "local", "global", "hybrid"] = "auto"
    top_k: int = Field(default=0, ge=0, le=100)
    use_local_ai: bool = True

    @field_validator("query")
    @classmethod
    def _strip_non_empty(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Câu hỏi không được để trống.")
        return cleaned


def create_app(
    engine: Any = None,
    explorer: Neo4jExplorer | None = None,
    *,
    neo4j_driver: Any = None,
    neo4j_database: str | None = None,
    local_ai_backend: Any = None,
) -> FastAPI:
    """Khởi tạo ứng dụng FastAPI gắn WikiCropGraphRAG, Neo4jExplorer và AI Local GGUF tùy chọn."""

    def _init_local_ai_components() -> tuple[Any, LocalQueryPlanner, LockedFactRewriter, ShortSummaryPolisher, LocalPremiseVerifier]:
        backend = local_ai_backend if local_ai_backend is not None else LocalGGUFRunner()
        accent_map = build_entity_accent_map()
        return (
            backend,
            LocalQueryPlanner(backend, entity_accent_map=accent_map),
            LockedFactRewriter(backend),
            ShortSummaryPolisher(backend),
            LocalPremiseVerifier(backend),
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned_loader: Neo4jV51Loader | None = None
        slm_backend, slm_planner, slm_rewriter, slm_polisher, slm_verifier = _init_local_ai_components()
        app.state.local_ai_backend = slm_backend
        app.state.local_planner = slm_planner
        app.state.local_rewriter = slm_rewriter
        app.state.local_polisher = slm_polisher
        app.state.premise_verifier = slm_verifier
        # Khởi động ấm llama-server ở nền khi chạy server thật để tránh Cold Start 7.2s ở request đầu
        if local_ai_backend is None and hasattr(slm_backend, "warmup") and slm_backend.is_available():
            threading.Thread(target=slm_backend.warmup, name="wikicrop-slm-warmup", daemon=True).start()
        if engine is not None and explorer is not None:
            app.state.engine = engine
            app.state.explorer = explorer
            app.state.init_error = None
            try:
                yield
            finally:
                close_fn = getattr(slm_backend, "close", None)
                if callable(close_fn):
                    close_fn()
            return

        active_driver = neo4j_driver
        active_db = neo4j_database or settings.neo4j_database
        init_error: str | None = None
        if active_driver is None:
            try:
                owned_loader = Neo4jV51Loader()
                active_driver = owned_loader.driver
                active_db = owned_loader.database
            except (OSError, RuntimeError, ValueError) as exc:
                init_error = str(exc)
                active_driver = None

        app.state.explorer = explorer or Neo4jExplorer(active_driver, active_db)
        if app.state.explorer.driver is not None:
            try:
                from wikicrop_kg.local_ai.planner import build_entity_accent_map_from_neo4j

                neo_map = _call_with_neo4j_retry(lambda: build_entity_accent_map_from_neo4j(app.state.explorer))
                if neo_map:
                    slm_planner._entity_accent_map = neo_map
            except (OSError, RuntimeError, ValueError, TypeError):
                pass
        if engine is not None:
            app.state.engine = engine
        elif active_driver is not None:
            try:
                app.state.engine = WikiCropGraphRAG(
                    neo4j_driver=active_driver,
                    neo4j_database=active_db,
                    transport=build_web_synthesizer(),
                    premise_verifier=slm_verifier,
                )
                _raw_e_life = getattr(app.state.engine, "embed_query_fn", None)
                _bk_e_life = str(
                    getattr(app.state.engine, "_backend_name", "")
                    or getattr(app.state.engine, "embed_backend", "")
                    or ""
                ).lower()
                if _raw_e_life is not None and (
                    _bk_e_life.startswith("transformers")
                    or bool(getattr(getattr(_raw_e_life, "__self__", None), "is_e5", False))
                ):
                    _reg_e_life = getattr(_semantic_router_mod, "register_default_embed_fn", None)
                    if callable(_reg_e_life):
                        _reg_e_life(_raw_e_life)
            except (OSError, RuntimeError, ValueError) as exc:
                init_error = str(exc)
                app.state.engine = None
        else:
            app.state.engine = None
        app.state.init_error = init_error
        try:
            yield
        finally:
            if owned_loader is not None:
                owned_loader.close()
            slm_b = getattr(app.state, "local_ai_backend", None)
            close_fn = getattr(slm_b, "close", None)
            if callable(close_fn):
                close_fn()

    app = FastAPI(
        title="WikiCrop Web Q&A",
        description="Hệ thống hỏi đáp nông học tiếng Việt nối trực tiếp Neo4j kèm dẫn chứng tài liệu gốc.",
        version="0.1.0",
        lifespan=lifespan,
    )
    if engine is not None:
        app.state.engine = engine
        _raw_e0 = getattr(engine, "embed_query_fn", None)
        _bk_e0 = str(getattr(engine, "_backend_name", "") or getattr(engine, "embed_backend", "") or "").lower()
        if _raw_e0 is not None and (
            _bk_e0.startswith("transformers")
            or bool(getattr(getattr(_raw_e0, "__self__", None), "is_e5", False))
        ):
            _reg_e0 = getattr(_semantic_router_mod, "register_default_embed_fn", None)
            if callable(_reg_e0):
                _reg_e0(_raw_e0)
    if explorer is not None:
        app.state.explorer = explorer
    app.state.init_error = None
    _slm_b, _slm_p, _slm_r, _slm_pol, _slm_ver = _init_local_ai_components()
    app.state.local_ai_backend = _slm_b
    app.state.local_planner = _slm_p
    app.state.local_rewriter = _slm_r
    app.state.local_polisher = _slm_pol
    app.state.premise_verifier = _slm_ver
    app.mount("/static", _RevalidatingStaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "index.html",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "Expires": "0",
            },
        )

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        exp: Neo4jExplorer = app.state.explorer
        info = exp.health_and_stats()
        eng = getattr(app.state, "engine", None)
        info["synthesizer"] = getattr(getattr(eng, "transport", None), "model_name", None)
        info["embedding_backend"] = getattr(eng, "_backend_name", None) or (info.get("run_info") or {}).get("embedding_backend")
        slm_backend = getattr(app.state, "local_ai_backend", None)
        info["local_ai"] = slm_backend.status() if slm_backend is not None else {"enabled": False, "available": False, "fallback_reason": "not_configured"}
        if getattr(app.state, "init_error", None) and not info.get("error"):
            info["error"] = app.state.init_error
        return info

    @app.get("/api/suggestions")
    def api_suggestions() -> dict[str, list[dict[str, str]]]:
        return {"suggestions": _SUGGESTED_QUERIES}

    @app.post("/api/ask")
    def api_ask(req: AskRequest) -> dict[str, Any]:
        eng = getattr(app.state, "engine", None)
        if eng is None:
            detail = getattr(app.state, "init_error", None) or "Chưa kết nối được cơ sở dữ liệu Neo4j."
            raise HTTPException(status_code=503, detail=detail)
        exp: Neo4jExplorer = app.state.explorer
        slm_planner: LocalQueryPlanner = getattr(app.state, "local_planner", LocalQueryPlanner(None))
        slm_rewriter: LockedFactRewriter = getattr(app.state, "local_rewriter", LockedFactRewriter(None))
        use_ai = bool(req.use_local_ai)

        # Nhận diện thực thể KG trước OOD Gate để áp dụng Entity-Aware Typed-Slot De-lexicalization
        _local_idx_pre0 = getattr(eng, "local_index", None)
        mentioned_raw = _call_with_neo4j_retry(lambda: exp.find_query_entities(req.query, limit=10))
        if not mentioned_raw and _local_idx_pre0 is not None:
            mentioned_raw = _find_query_entities_local(_local_idx_pre0, req.query, limit=10)
        _ent_ood_cands = list(mentioned_raw)
        if _local_idx_pre0 is not None:
            _qn_o0 = norm_vi_key(req.query)
            _qm_o0 = mask_vi_compound_homonyms(_qn_o0)
            _seen_o0 = {str(e.get("entity_key") or "") for e in _ent_ood_cands if e.get("entity_key")}
            for _le0 in getattr(_local_idx_pre0, "entities", None) or ():
                _l0 = str(_le0.get("sub_label") or _le0.get("label") or "")
                if _l0 not in {"SanPhamVatTu", "SauBenh", "CayTrong", "GiongCay", "PhanNhomGiong", "DieuKienMoiTruong"}:
                    continue
                _ek0 = str(_le0.get("entity_key") or "")
                if _ek0 in _seen_o0:
                    continue
                if _surface_match_in_query(req.query, _qn_o0, _qm_o0, _le0):
                    _seen_o0.add(_ek0)
                    _ent_ood_cands.append(_le0)
        elif getattr(exp, "driver", None) is not None and hasattr(exp, "find_inverse_concept_entities"):
            _seen_o0 = {str(e.get("entity_key") or "") for e in _ent_ood_cands if e.get("entity_key")}
            try:
                _inv_o0 = _call_with_neo4j_retry(
                    lambda: exp.find_inverse_concept_entities(
                        req.query,
                        labels=("DieuKienMoiTruong", "SanPhamVatTu", "HoatChatDuongChat", "TrieuChung", "CongDungSanPham", "TaiNguyenGen"),
                        allow_single_env=True,
                        limit=8,
                    )
                ) or []
            except TypeError:
                _inv_o0 = _call_with_neo4j_retry(lambda: exp.find_inverse_concept_entities(req.query)) or []
            for _ie0 in _inv_o0:
                _ek0 = str(_ie0.get("entity_key") or "")
                if _ek0 and _ek0 not in _seen_o0:
                    _seen_o0.add(_ek0)
                    _ent_ood_cands.append(_ie0)
        _has_vi_diacritics = bool(
            re.search(
                r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
                (req.query or "").lower(),
            )
        )
        _will_run_planner = req.mode == "auto" and req.top_k == 0

        # Cổng 1: kiểm tra ngoài phạm vi trên câu gốc (với câu không dấu ở auto mode, đợi planner khôi phục dấu rồi kiểm tra ở Cổng 2)
        oos_reason = (
            _check_out_of_scope_query(
                req.query,
                entities=mentioned_raw,
                biocontrol_entities=_ent_ood_cands,
            )
            if (_has_vi_diacritics or not _will_run_planner)
            else None
        )
        if oos_reason:
            fallback_k, _ = _resolve_retrieval_budget(req.query, req.mode, req.top_k)
            return {
                "query": req.query,
                "normalized_query": req.query,
                "mode_used": req.mode,
                "planned_mode": req.mode,
                "scope_tier": "narrow",
                "status": ResponseStatus.OUT_OF_DOMAIN.value,
                "use_local_ai": use_ai,
                "slm_used": False,
                "slm_accepted": False,
                "slm_fallback_reason": "out_of_scope_raw",
                "answer": oos_reason,
                "summary_paragraphs": [oos_reason],
                "key_specs": [],
                "answer_points": [oos_reason],
                "refused": True,
                "citations": [],
                "source_excerpts": [],
                "total_excerpts": 0,
                "effective_top_k": fallback_k,
                "entities": [],
                "primary_entity_key": "",
                "graph_mode": "empty",
                "facts": [],
                "relationships": [],
                "communities": [],
                "entities_used": [],
                "communities_used": [],
            }

        # F-07: Hoist impossible biological riddle guard ABOVE unanchored concept/environment handlers
        # (so "không cần ánh sáng, không cần nước và không cần đất" never routes to environment enumeration).
        _qn_riddle_pre = norm_vi_key(req.query or "")
        _has_concrete_plant_riddle = any(
            str(e.get("label") or "") in {"CayTrong", "GiongCay", "PhanNhomGiong"}
            for e in mentioned_raw
        )
        if len(re.findall(r"\bkhông\s+cần\b", _qn_riddle_pre)) >= 2 and not _has_concrete_plant_riddle:
            _riddle_msg = (
                "Kho tri thức nông học WikiCrop không ghi nhận loài cây trồng nào có thể sinh trưởng "
                "khi thiếu đồng thời các điều kiện sinh tồn cơ bản (như ánh sáng, nước hoặc đất/giá thể)."
            )
            _riddle_k, _ = _resolve_retrieval_budget(req.query, req.mode, req.top_k)
            return {
                "query": req.query,
                "normalized_query": req.query,
                "mode_used": "local",
                "planned_mode": "local",
                "scope_tier": "narrow",
                "status": ResponseStatus.NOT_FOUND.value,
                "use_local_ai": use_ai,
                "slm_used": False,
                "slm_accepted": False,
                "slm_fallback_reason": "impossible_riddle",
                "answer": _riddle_msg,
                "summary_paragraphs": [_riddle_msg],
                "key_specs": [],
                "answer_points": [_riddle_msg],
                "refused": True,
                "citations": [],
                "source_excerpts": [],
                "total_excerpts": 0,
                "effective_top_k": _riddle_k,
                "entities": [],
                "primary_entity_key": "",
                "graph_mode": "empty",
                "facts": [],
                "relationships": [],
                "communities": [],
                "entities_used": [],
                "communities_used": [],
            }

        # V7.5 F-08 / F-13: Fast deterministic Tier-C / unanchored pre-check BEFORE calling GGUF SLM planner
        # so out-of-corpus concept queries ("thủy canh là gì", "nhà màng là gì") return NOT_FOUND with slm_used=False!
        if req.mode == "auto" and req.top_k == 0 and _has_vi_diacritics:
            _det_q_pre = normalize_vietnamese_input(req.query, entity_accent_map=slm_planner._entity_accent_map)
            _unanch_pre0 = classify_unanchored_agronomic_query(
                _det_q_pre,
                mentioned_entities=_ent_ood_cands,
                local_index=_local_idx_pre0,
                explorer=exp,
            )
            if _unanch_pre0 is not None and _unanch_pre0.get("kind") in {"open_concept_rag", "banned_bvtv_substance_info"}:
                _u_res0 = execute_unanchored_agronomic_query(
                    _unanch_pre0,
                    _det_q_pre,
                    explorer=exp,
                    local_index=_local_idx_pre0,
                )
                if _u_res0 is not None:
                    _u_ref0 = bool(_u_res0.get("refused"))
                    return {
                        "query": req.query,
                        "normalized_query": _det_q_pre,
                        "mode_used": _u_res0["mode_used"],
                        "planned_mode": _u_res0["mode_used"],
                        "scope_tier": "broad" if _u_res0["mode_used"] == "global" else "balanced",
                        "status": _u_res0["status"],
                        "use_local_ai": use_ai,
                        "slm_used": False,
                        "slm_accepted": False,
                        "slm_fallback_reason": f"v75_{_unanch_pre0.get('kind', 'concept')}",
                        "answer": _u_res0["answer"],
                        "summary_paragraphs": _u_res0["summary_paragraphs"],
                        "key_specs": _u_res0["key_specs"],
                        "answer_points": _u_res0["answer_points"],
                        "refused": _u_ref0,
                        "citations": _u_res0["citations"],
                        "source_excerpts": _u_res0["source_excerpts"],
                        "total_excerpts": len(_u_res0["source_excerpts"]),
                        "effective_top_k": _resolve_retrieval_budget(_det_q_pre, "local", 0)[0],
                        "entities": _u_res0["entities"],
                        "primary_entity_key": _u_res0["primary_entity_key"],
                        "graph_mode": _u_res0["graph_mode"],
                        "facts": _u_res0["facts"],
                        "relationships": _u_res0["relationships"],
                        "communities": [],
                        "entities_used": [str(e.get("ten") or "") for e in _u_res0["entities"][:10] if e.get("ten")],
                        "communities_used": [],
                    }

        # Chuẩn hóa & định tuyến tự động qua AI local (tự fallback tất định nếu thiếu/lỗi hoặc khi người dùng tắt AI)
        if req.mode == "auto" and req.top_k == 0:
            pre_route = (
                slm_planner.plan(req.query)
                if use_ai
                else LocalQueryPlanner(None, entity_accent_map=slm_planner._entity_accent_map).plan(req.query)
            )
        else:
            pre_route = None
        if pre_route is not None:
            effective_query = pre_route.normalized_query or req.query
            _slm_altered_entity = False
            # Protect every already-resolved KG proper noun from SLM diacritic/spelling distortion
            # (e.g. Qwen3-1.7B turning "Hồ Quang Cua" into "Hồ Quang Cửa"). Zero whitelists.
            if pre_route.used_slm and effective_query != req.query and mentioned_raw:
                _raw_qn = norm_vi_key(req.query)
                _eff_qn = norm_vi_key(effective_query)
                for _e_raw in mentioned_raw:
                    if str(_e_raw.get("label") or "") not in {
                        "TacGiaDonVi", "DiaDanh", "PhanLoaiSinhHoc", "GiongCay",
                        "CayTrong", "SauBenh", "HoatChatDuongChat", "SanPhamVatTu",
                        "PhanNhomGiong", "NhomCay", "TaiNguyenGen", "BoPhanCay",
                        "GiaiDoanSinhTruong", "TrieuChung", "DieuKienMoiTruong", "CongDungSanPham",
                    }:
                        continue
                    _surfs_r = [
                        norm_vi_key(str(_s or ""))
                        for _s in [_e_raw.get("ten"), *(_e_raw.get("cach_goi") or [])]
                        if len(norm_vi_key(str(_s or ""))) >= 2
                    ]
                    _in_raw = any(re.search(rf"(?<!\w){re.escape(_sf)}(?!\w)", _raw_qn) for _sf in _surfs_r)
                    _in_eff = any(re.search(rf"(?<!\w){re.escape(_sf)}(?!\w)", _eff_qn) for _sf in _surfs_r)
                    if _in_raw and not _in_eff:
                        effective_query = req.query
                        _slm_altered_entity = True
                        break
            # Union thực thể giữa câu gốc & câu chuẩn hóa (F-53) trước Cổng 2;
            # khi chỉ là sửa chính tả tất định (not used_slm), bỏ thực thể cũ không còn khớp trong câu đã sửa (vd "Lan" từ "khoai lan" -> "Khoai lang")
            if effective_query != req.query:
                mentioned_norm = _call_with_neo4j_retry(lambda: exp.find_query_entities(effective_query, limit=10))
                if not mentioned_norm and _local_idx_pre0 is not None:
                    mentioned_norm = _find_query_entities_local(_local_idx_pre0, effective_query, limit=10)
                if pre_route.used_slm:
                    seen_m = {str(e.get("entity_key") or "") for e in mentioned_raw if e.get("entity_key")}
                    mentioned_entities = [
                        *mentioned_raw,
                        *(e for e in mentioned_norm if str(e.get("entity_key") or "") not in seen_m),
                    ][:12]
                else:
                    _eff_qn_det = norm_vi_key(effective_query)
                    kept_raw_det = [
                        e for e in mentioned_raw
                        if any(
                            len(norm_vi_key(str(sf or ""))) >= 2
                            and re.search(rf"(?<!\w){re.escape(norm_vi_key(str(sf or '')))}(?!\w)", _eff_qn_det)
                            for sf in [e.get("ten"), *(e.get("cach_goi") or [])]
                        )
                    ]
                    seen_m = {str(e.get("entity_key") or "") for e in mentioned_norm if e.get("entity_key")}
                    mentioned_entities = [
                        *mentioned_norm,
                        *(e for e in kept_raw_det if str(e.get("entity_key") or "") not in seen_m),
                    ][:12]
            else:
                mentioned_entities = mentioned_raw
            # Cổng 2: kiểm tra ngoài phạm vi trên câu đã chuẩn hóa (F-49) — luôn chạy cho câu không dấu
            oos_norm = (
                _check_out_of_scope_query(
                    effective_query,
                    entities=mentioned_entities,
                    biocontrol_entities=_ent_ood_cands,
                )
                if (effective_query != req.query or not _has_vi_diacritics)
                else None
            )
            if oos_norm and pre_route.used_slm and not _has_vi_diacritics:
                _det_check_q = normalize_vietnamese_input(req.query, entity_accent_map=slm_planner._entity_accent_map)
                if (
                    _check_out_of_scope_query(
                        _det_check_q,
                        entities=mentioned_entities,
                        biocontrol_entities=_ent_ood_cands,
                    )
                    is None
                ):
                    oos_norm = None
            if oos_norm:
                return {
                    "query": req.query,
                    "normalized_query": effective_query,
                    "mode_used": pre_route.mode,
                    "planned_mode": pre_route.mode,
                    "scope_tier": pre_route.scope_tier,
                    "status": ResponseStatus.OUT_OF_DOMAIN.value,
                    "use_local_ai": use_ai,
                    "slm_used": pre_route.used_slm if use_ai else False,
                    "slm_accepted": False,
                    "slm_fallback_reason": "out_of_scope_norm",
                    "answer": oos_norm,
                    "summary_paragraphs": [oos_norm],
                    "key_specs": [],
                    "answer_points": [oos_norm],
                    "refused": True,
                    "citations": [],
                    "source_excerpts": [],
                    "total_excerpts": 0,
                    "effective_top_k": pre_route.top_k,
                    "entities": [],
                    "primary_entity_key": "",
                    "graph_mode": "empty",
                    "facts": [],
                    "relationships": [],
                    "communities": [],
                    "entities_used": [],
                    "communities_used": [],
                }
            retrieval_top_k = pre_route.top_k
            max_excerpts = pre_route.max_excerpts
            planned_mode = pre_route.mode
            scope_tier = pre_route.scope_tier
            planner_used_slm = pre_route.used_slm if use_ai else False
            planner_fallback_reason = (
                "slm_altered_entity"
                if _slm_altered_entity
                else (pre_route.fallback_reason if use_ai else "disabled_by_user")
            )
        else:
            effective_query = req.query
            mentioned_entities = mentioned_raw
            retrieval_top_k, max_excerpts = _resolve_retrieval_budget(req.query, req.mode, req.top_k)
            planned_mode = req.mode
            scope_tier = "broad" if retrieval_top_k >= 16 else "balanced"
            planner_used_slm = False
            planner_fallback_reason = "explicit_override"

        # Promote whole-corpus analytical queries (including group-scoped pest ranking like "sâu bệnh trên cây ăn quả")
        _generic_noise_ek = {"sanphamvattu:giong", "sanphamvattu:dat"}
        _generic_noise_lbls = {"SanPhamVatTu", "BoPhanCay", "GiaiDoanSinhTruong", "TinhTrang"}
        non_group_entities = [
            e for e in mentioned_entities
            if str(e.get("label") or "") != "NhomCay"
            and str(e.get("entity_key") or "") not in _generic_noise_ek
            and not (
                str(e.get("label") or "") in _generic_noise_lbls
                and norm_vi_key(str(e.get("ten") or "")) in GENERIC_SINGLE_WORD_ALIAS_NOISE
            )
        ]
        ga_pre = (
            classify_global_analytical_intent(effective_query, entities=non_group_entities or mentioned_entities)
            if req.mode == "auto"
            else None
        )
        _ga_ext_hit_pre = _detect_quant_extrema_query(norm_vi_key(effective_query))
        _ga_author_rank_ok = bool(
            ga_pre is not None
            and ga_pre.kind == "author_origin_ranking"
            and not any(
                str(e.get("label") or "") in {"CayTrong", "GiongCay", "PhanNhomGiong", "TacGiaDonVi", "DiaDanh", "SauBenh"}
                for e in non_group_entities
            )
        )
        _ga_crop_scoped_ok = bool(
            ga_pre is not None
            and ga_pre.kind in {"quantitative_extrema", "pest_disease_ranking"}
            and bool(ga_pre.target_crop_key)
        )
        _blocking_non_group = [
            e for e in non_group_entities
            if not (
                _ga_ext_hit_pre is not None
                and str(e.get("label") or "") in {"HoatChatDuongChat", "BoPhanCay", "TinhTrang"}
                and norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or "")) in _METRIC_COLLISION_WORDS
            )
            and not (
                _ga_ext_hit_pre is not None
                and _ga_ext_hit_pre[0] == "thoi_gian_sinh_truong"
                and str(e.get("label") or "") == "PhanNhomGiong"
                and any(k in norm_vi_key(str(e.get("ten") or "")) for k in ("dài ngày", "ngắn ngày", "trung ngày"))
            )
        ]
        _ga_promote = bool(
            ga_pre is not None
            and ga_pre.kind != "thematic_community"
            and (not ga_pre.target_entity_hint or _ga_crop_scoped_ok)
            and (not _blocking_non_group or _ga_author_rank_ok or _ga_crop_scoped_ok)
        )
        if _ga_promote:
            planned_mode = "global"
            engine_mode = "global"
            if req.top_k == 0:
                retrieval_top_k = max(retrieval_top_k, 20)
                max_excerpts = max(max_excerpts, 24)
        else:
            has_group_or_taxon = any(str(e.get("label") or "") in {"NhomCay", "PhanLoaiSinhHoc"} for e in mentioned_entities)
            if has_group_or_taxon or _count_query_aspects(effective_query) >= 2:
                retrieval_top_k = max(retrieval_top_k, 12)
                max_excerpts = max(max_excerpts, 24)
            engine_mode = (
                "hybrid"
                if (
                    (planned_mode in {"auto", "global"} and non_group_entities and req.mode in {"auto", "global"})
                    or (has_group_or_taxon and planned_mode == "local" and req.mode == "auto")
                )
                else (req.mode if req.mode != "auto" else planned_mode)
            )
        # Kiểm tra trước câu hỏi pháp lý BVTV cấm để không bị AI 1.7B bịa lý do tiền đề sai (vd Chlorpyrifos)
        pre_query_banned = detect_banned_bvtv_materials(summary=effective_query) or detect_banned_bvtv_materials(summary=req.query)
        pre_qn_eff = norm_vi_key(effective_query)
        pre_q_intents = classify_query_intents_semantic(pre_qn_eff, entities=mentioned_entities)
        is_explicit_legality_q = bool(pre_query_banned and "bvtv_legality" in pre_q_intents)
        is_any_legality_q = "bvtv_legality" in pre_q_intents
        # Cổng thẩm định tiền đề phân loại thực vật tất định đối chiếu trực tiếp KG (chạy cho cả AI ON & AI OFF)
        tax_contra = _check_kg_taxonomy_premise_contradiction(
            effective_query,
            mentioned_entities,
            exp,
            local_index=_local_idx_pre0,
        )
        if tax_contra is None and effective_query != req.query:
            tax_contra = _check_kg_taxonomy_premise_contradiction(
                req.query,
                mentioned_entities,
                exp,
                local_index=_local_idx_pre0,
            )
        if tax_contra:
            return {
                "query": req.query,
                "normalized_query": effective_query,
                "mode_used": planned_mode,
                "planned_mode": planned_mode,
                "scope_tier": scope_tier,
                "status": ResponseStatus.OUT_OF_DOMAIN.value,
                "use_local_ai": use_ai,
                "slm_used": planner_used_slm,
                "slm_accepted": False,
                "slm_fallback_reason": "false_premise_taxonomy",
                "answer": tax_contra,
                "summary_paragraphs": [tax_contra],
                "key_specs": [],
                "answer_points": [tax_contra],
                "refused": True,
                "citations": [],
                "source_excerpts": [],
                "total_excerpts": 0,
                "effective_top_k": retrieval_top_k,
                "entities": [],
                "primary_entity_key": "",
                "graph_mode": "empty",
                "facts": [],
                "relationships": [],
                "communities": [],
                "entities_used": [],
                "communities_used": [],
            }

        # Trả lời tất định câu hỏi Có/Không về phân loại thực vật (vd "cây bưởi có thuộc họ Lúa không?")
        # đảm bảo AI=0 và AI=1 đồng nhất 100% dựa trên Neo4j KG (không đổi hợp đồng _check_kg_taxonomy_premise_contradiction).
        _yn_tax_match = re.search(
            r"\bcó\s+(?:thuộc|(?:được\s+)?xếp\s+vào|nằm\s+trong)\s+(họ|bộ|chi|loài)\s+(.+?)\s+không\s*\??$",
            norm_vi_key(req.query or ""),
        )
        if _yn_tax_match and (hasattr(exp, "get_taxonomy_for_entities") or _local_idx_pre0 is not None):
            _yn_rank_vi = _yn_tax_match.group(1)
            _yn_rank_k = _PREMISE_RANK_MAP.get(_yn_rank_vi, "ho")
            _yn_span = _yn_tax_match.group(2)
            _yn_taxa = [
                e for e in mentioned_entities
                if str(e.get("label") or "") == "PhanLoaiSinhHoc"
                and any(
                    len(norm_vi_key(str(sf or ""))) >= 2
                    and re.search(rf"(?<!\w){re.escape(norm_vi_key(str(sf or '')))}(?!\w)", f"{_yn_rank_vi} {_yn_span}")
                    for sf in [e.get("ten"), *(e.get("cach_goi") or [])]
                )
            ]
            # Also match crops appearing inside "<rank> <crop>" (e.g. "họ Lúa" -> poaceae!)
            _yn_tax_keys = {str(e.get("entity_key") or "") for e in _yn_taxa if e.get("entity_key")}
            _yn_tax_names = {norm_vi_key(str(e.get("ten") or "")) for e in _yn_taxa if e.get("ten")}
            _yn_plants = [
                e for e in mentioned_entities
                if str(e.get("label") or "") in {"CayTrong", "GiongCay", "PhanNhomGiong"}
                and e.get("entity_key")
                and not (
                    norm_vi_key(str(e.get("ten") or "")) in _yn_span
                    and norm_vi_key(str(e.get("ten") or "")) not in norm_vi_key(req.query or "").split(" có ")[0]
                )
            ]
            # Handle "họ Lúa" where user references Poaceae via its member crop "Lúa"
            if not _yn_taxa:
                _span_crop_keys = [
                    str(e.get("entity_key") or "")
                    for e in mentioned_entities
                    if str(e.get("label") or "") in {"CayTrong", "GiongCay"}
                    and e.get("entity_key")
                    and re.search(rf"(?<!\w){re.escape(norm_vi_key(str(e.get('ten') or '')))}(?!\w)", _yn_span)
                ]
                if _span_crop_keys:
                    _span_tax_rows = (
                        _call_with_neo4j_retry(lambda: exp.get_taxonomy_for_entities(_span_crop_keys[:2])) or []
                        if hasattr(exp, "get_taxonomy_for_entities")
                        else []
                    )
                    if not _span_tax_rows and _local_idx_pre0 is not None:
                        _span_tax_rows = _get_taxonomy_for_entities_local(_local_idx_pre0, _span_crop_keys[:2])
                    for _str_row in _span_tax_rows:
                        for _tk in _str_row.get("taxa") or []:
                            if norm_vi_key(str(_tk.get("rank") or "")) == _yn_rank_k and _tk.get("ten"):
                                _yn_tax_keys.add(str(_tk.get("taxon_key") or ""))
                                _yn_tax_names.add(norm_vi_key(str(_tk.get("ten") or "")))
                                _yn_taxa.append({"entity_key": str(_tk.get("taxon_key") or ""), "ten": str(_tk.get("ten") or "")})
            if _yn_plants and (_yn_tax_keys or _yn_tax_names):
                _subj_ent_yn = _yn_plants[0]
                _subj_tax_rows = (
                    _call_with_neo4j_retry(lambda: exp.get_taxonomy_for_entities([str(_subj_ent_yn["entity_key"])])) or []
                    if hasattr(exp, "get_taxonomy_for_entities")
                    else []
                )
                if not _subj_tax_rows and _local_idx_pre0 is not None:
                    _subj_tax_rows = _get_taxonomy_for_entities_local(_local_idx_pre0, [str(_subj_ent_yn["entity_key"])])
                if _subj_tax_rows:
                    _actual_tk = [
                        tk for tk in (_subj_tax_rows[0].get("taxa") or [])
                        if norm_vi_key(str(tk.get("rank") or "")) == _yn_rank_k and tk.get("ten")
                    ]
                    if _actual_tk:
                        _subj_nm = str(_subj_tax_rows[0].get("subject_name") or _subj_ent_yn.get("ten") or "").strip()
                        _act_nm = str(_actual_tk[0].get("ten") or "").strip()
                        _assert_nm = str(_yn_taxa[0].get("ten") or _yn_span).strip()
                        _is_match = any(
                            str(tk.get("taxon_key") or "") in _yn_tax_keys or norm_vi_key(str(tk.get("ten") or "")) in _yn_tax_names
                            for tk in _actual_tk
                        )
                        _yn_msg = (
                            f"Có — theo WikiCrop, {_subj_nm} thuộc {_yn_rank_vi} {_act_nm}."
                            if _is_match
                            else f"Không — theo WikiCrop, {_subj_nm} thuộc {_yn_rank_vi} {_act_nm}, không thuộc {_yn_rank_vi} {_assert_nm}."
                        )
                        return {
                            "query": req.query,
                            "normalized_query": effective_query,
                            "mode_used": "local",
                            "planned_mode": "local",
                            "scope_tier": "narrow",
                            "status": ResponseStatus.ANSWERED.value,
                            "use_local_ai": use_ai,
                            "slm_used": False,
                            "slm_accepted": False,
                            "slm_fallback_reason": "kg_taxonomy_yesno",
                            "answer": _yn_msg,
                            "summary_paragraphs": [_yn_msg],
                            "key_specs": [{"subject": _subj_nm, "label": f"Phân loại ({_yn_rank_vi})", "value": _act_nm}],
                            "answer_points": [_yn_msg],
                            "refused": False,
                            "citations": [],
                            "source_excerpts": [],
                            "total_excerpts": 0,
                            "effective_top_k": retrieval_top_k,
                            "entities": [_subj_ent_yn],
                            "primary_entity_key": str(_subj_ent_yn["entity_key"]),
                            "graph_mode": "entity_focus",
                            "facts": [],
                            "relationships": [],
                            "communities": [],
                            "entities_used": [_subj_nm],
                            "communities_used": [],
                        }

        # V7.5 F-08 / F-13: Chạy cổng truy vấn nông học không neo thực thể đơn lẻ TRƯỚC LocalPremiseVerifier SLM
        _local_idx_live = getattr(eng, "local_index", None)
        _ents_for_unanchored = list(mentioned_entities)
        if _local_idx_live is not None:
            _qn_u = norm_vi_key(effective_query or req.query)
            _qm_u = mask_vi_compound_homonyms(_qn_u)
            _seen_u = {str(e.get("entity_key") or "") for e in _ents_for_unanchored if e.get("entity_key")}
            for _le in getattr(_local_idx_live, "entities", None) or ():
                _l_lbl = str(_le.get("sub_label") or _le.get("label") or "")
                if _l_lbl not in {"CayTrong", "GiongCay", "PhanNhomGiong", "DieuKienMoiTruong", "SanPhamVatTu", "TrieuChung", "SauBenh", "PhanLoaiSinhHoc", "NhomCay"}:
                    continue
                _ek_u = str(_le.get("entity_key") or "")
                if _ek_u in _seen_u:
                    continue
                if _surface_match_in_query(effective_query or req.query, _qn_u, _qm_u, _le):
                    _seen_u.add(_ek_u)
                    _ents_for_unanchored.append(_le)
                    if len(_ents_for_unanchored) >= 12:
                        break
        elif getattr(exp, "driver", None) is not None and hasattr(exp, "find_inverse_concept_entities"):
            _seen_u = {str(e.get("entity_key") or "") for e in _ents_for_unanchored if e.get("entity_key")}
            try:
                _inv_u = _call_with_neo4j_retry(
                    lambda: exp.find_inverse_concept_entities(
                        effective_query or req.query,
                        labels=("DieuKienMoiTruong", "SanPhamVatTu", "HoatChatDuongChat", "TrieuChung", "CongDungSanPham", "TaiNguyenGen"),
                        allow_single_env=True,
                        limit=8,
                    )
                ) or []
            except TypeError:
                _inv_u = _call_with_neo4j_retry(lambda: exp.find_inverse_concept_entities(effective_query or req.query)) or []
            for _ie_u in _inv_u:
                _ek_u = str(_ie_u.get("entity_key") or "")
                if _ek_u and _ek_u not in _seen_u:
                    _seen_u.add(_ek_u)
                    _ents_for_unanchored.append(_ie_u)
        _unanchored_plan = classify_unanchored_agronomic_query(
            effective_query or req.query,
            mentioned_entities=_ents_for_unanchored,
            local_index=_local_idx_live,
            explorer=exp,
        )
        if _unanchored_plan is not None and req.top_k == 0:
            _unanchored_res = execute_unanchored_agronomic_query(
                _unanchored_plan,
                effective_query or req.query,
                explorer=exp,
                local_index=_local_idx_live,
            )
            if _unanchored_res is not None:
                _u_ref = bool(_unanchored_res.get("refused"))
                return {
                    "query": req.query,
                    "normalized_query": effective_query,
                    "mode_used": _unanchored_res["mode_used"],
                    "planned_mode": _unanchored_res["mode_used"],
                    "scope_tier": "broad" if _unanchored_res["mode_used"] == "global" else "balanced",
                    "status": _unanchored_res["status"],
                    "use_local_ai": use_ai,
                    "slm_used": False if _u_ref else planner_used_slm,
                    "slm_accepted": False,
                    "slm_fallback_reason": f"v75_{_unanchored_plan.get('kind', 'unanchored')}",
                    "answer": _unanchored_res["answer"],
                    "summary_paragraphs": _unanchored_res["summary_paragraphs"],
                    "key_specs": _unanchored_res["key_specs"],
                    "answer_points": _unanchored_res["answer_points"],
                    "refused": _u_ref,
                    "citations": _unanchored_res["citations"],
                    "source_excerpts": _unanchored_res["source_excerpts"],
                    "total_excerpts": len(_unanchored_res["source_excerpts"]),
                    "effective_top_k": retrieval_top_k,
                    "entities": _unanchored_res["entities"],
                    "primary_entity_key": _unanchored_res["primary_entity_key"],
                    "graph_mode": _unanchored_res["graph_mode"],
                    "facts": _unanchored_res["facts"],
                    "relationships": _unanchored_res["relationships"],
                    "communities": [],
                    "entities_used": [str(e.get("ten") or "") for e in _unanchored_res["entities"][:10] if e.get("ten")],
                    "communities_used": [],
                }

        # Cổng thẩm định tiền đề sinh học/nông học bằng AI cục bộ (không dùng bảng regex cứng)
        slm_verifier: LocalPremiseVerifier = getattr(app.state, "premise_verifier", LocalPremiseVerifier(None))
        is_whole_corpus_global = bool(
            ga_pre is not None and ga_pre.kind != "thematic_community" and not ga_pre.target_entity_hint
        )
        if use_ai and not is_whole_corpus_global and not is_explicit_legality_q and not is_any_legality_q and slm_verifier.is_available():
            plant_keys_pre = [
                str(e.get("entity_key") or "")
                for e in mentioned_entities
                if str(e.get("label") or "") in {"CayTrong", "GiongCay", "PhanNhomGiong"} and e.get("entity_key")
            ]
            tax_pre: list[dict[str, Any]] = []
            if plant_keys_pre and hasattr(exp, "get_taxonomy_for_entities"):
                try:
                    tax_pre = _call_with_neo4j_retry(lambda: exp.get_taxonomy_for_entities(plant_keys_pre[:3]))
                except (OSError, RuntimeError, ValueError):
                    tax_pre = []
            if not tax_pre and plant_keys_pre and _local_idx_live is not None:
                tax_pre = _get_taxonomy_for_entities_local(_local_idx_live, plant_keys_pre[:3])
            plant_profile_pre = build_plant_profile_text(mentioned_entities, taxonomy_rows=tax_pre)
            _has_non_plant_only_ent = bool(
                not plant_keys_pre
                and any(
                    str(e.get("sub_label") or e.get("label") or "")
                    in {"SanPhamVatTu", "HoatChatDuongChat", "DieuKienMoiTruong", "TrieuChung"}
                    for e in _ents_for_unanchored
                )
            )
            premise_res = (
                slm_verifier.verify(effective_query, plant_profile=plant_profile_pre)
                if not _has_non_plant_only_ent
                else None
            )
            if premise_res is not None and premise_res.is_false_premise and effective_query != req.query:
                # Cross-check câu gốc phòng trường hợp planner làm méo từ không dấu (vd "duc cu" -> "đủ quả")
                raw_check = slm_verifier.verify(req.query, plant_profile=plant_profile_pre)
                if not raw_check.is_false_premise:
                    premise_res = raw_check
                    effective_query = req.query
            if premise_res is not None and premise_res.is_false_premise and (
                _is_false_hybrid_refusal(effective_query, premise_res.reason)
                or _is_false_hybrid_refusal(req.query, premise_res.reason)
            ):
                premise_res = type(premise_res)(
                    is_false_premise=False,
                    verdict="VALID",
                    reason="",
                    used_slm=premise_res.used_slm,
                    fallback_reason="override_false_hybrid_refusal",
                    latency_ms=premise_res.latency_ms,
                    cache_hit=premise_res.cache_hit,
                )
            if premise_res is not None and premise_res.is_false_premise and plant_keys_pre and hasattr(exp, "has_direct_relation"):
                _verified_rel_allow = {
                    "LAM_GOC_GHEP_CHO",
                    "LUAN_CANH_VOI",
                    "XEN_CANH_VOI",
                    "HO_TRO_CHAN_GIO",
                    "KE_NHIEM",
                    "DOI_CHUNG_VOI",
                    "TRUYEN_BOI",
                    "CO_KY_CHU_PHU",
                }
                if "graft_action" in pre_q_intents:
                    _check_rel_types = {"LAM_GOC_GHEP_CHO"}
                elif "vector_transmission" in pre_q_intents:
                    _check_rel_types = {"TRUYEN_BOI"}
                else:
                    _sem_rel_pre = select_relevant_rel_types_semantic(effective_query or req.query) or set()
                    _check_rel_types = _sem_rel_pre & _verified_rel_allow
                if _check_rel_types:
                    try:
                        _has_kg_edge = _call_with_neo4j_retry(
                            lambda: exp.has_direct_relation(plant_keys_pre[:3], _check_rel_types)
                        )
                    except (OSError, RuntimeError, ValueError):
                        _has_kg_edge = False
                    if _has_kg_edge:
                        premise_res = type(premise_res)(
                            is_false_premise=False,
                            verdict="VALID",
                            reason="",
                            used_slm=premise_res.used_slm,
                            fallback_reason="override_kg_verified_relation",
                            latency_ms=premise_res.latency_ms,
                            cache_hit=premise_res.cache_hit,
                        )
            if premise_res is not None and premise_res.is_false_premise:
                reason_txt = premise_res.reason.strip()
                ref_msg = (
                    f"Câu hỏi chứa tiền đề sinh học/kỹ thuật chưa phù hợp: {reason_txt}"
                    if reason_txt
                    else "Câu hỏi chứa tiền đề kỹ thuật không phù hợp với đặc điểm sinh học của cây trồng được hỏi trong WikiCrop."
                )
                return {
                    "query": req.query,
                    "normalized_query": effective_query,
                    "mode_used": planned_mode,
                    "planned_mode": planned_mode,
                    "scope_tier": scope_tier,
                    "status": ResponseStatus.OUT_OF_DOMAIN.value,
                    "use_local_ai": use_ai,
                    "slm_used": True,
                    "slm_accepted": False,
                    "slm_fallback_reason": "false_premise",
                    "answer": ref_msg,
                    "summary_paragraphs": [ref_msg],
                    "key_specs": [],
                    "answer_points": [ref_msg],
                    "refused": True,
                    "citations": [],
                    "source_excerpts": [],
                    "total_excerpts": 0,
                    "effective_top_k": retrieval_top_k,
                    "entities": [],
                    "primary_entity_key": "",
                    "graph_mode": "empty",
                    "facts": [],
                    "relationships": [],
                    "communities": [],
                    "entities_used": [],
                    "communities_used": [],
                }

        try:
            pipe = _call_with_neo4j_retry(
                lambda: run_planned_ask(
                    effective_query,
                    eng,
                    planner=LocalQueryPlanner(None),  # Đã định tuyến ở trên để tránh gọi SLM 2 lần
                    rewriter=None,
                    requested_mode=engine_mode,
                    requested_top_k=retrieval_top_k,
                    include_context=True,
                    rewrite_answer=False,
                    use_premise_verifier=False,
                )
            )
            res = pipe.raw_response
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Lỗi truy vấn Neo4j/GraphRAG: {exc}") from exc

        refused = bool(res.get("refused"))
        answer_text = str(res.get("answer") or "").strip()
        ctx = res.get("context") or {}
        # Kiểm tra cứu trợ truy vấn nghịch đảo trước khi trả NOT_FOUND:
        # nếu câu hỏi chứa thực thể DiaDanh / TacGiaDonVi / PhanLoaiSinhHoc / NhomCay hoặc
        # khái niệm nhiều từ (DieuKienMoiTruong / CongDungSanPham / TrieuChung) có dữ liệu thật trong Neo4j,
        # không bao giờ từ chối oan.
        _has_inv_candidate = False
        if refused:
            _has_non_loc_inv = any(
                str(e.get("label") or "") in {"TacGiaDonVi", "PhanLoaiSinhHoc", "NhomCay"}
                for e in mentioned_entities
            )
            _has_loc_inv = any(str(e.get("label") or "") == "DiaDanh" for e in mentioned_entities)
            _refused_q_aspects = (
                {
                    a
                    for a, _sc in detect_query_aspects_semantic(
                        effective_query or req.query, entities=mentioned_entities
                    )
                }
                if _has_loc_inv
                else set()
            )
            _has_ag_or_geo_signal = bool((pre_q_intents - {"_general_profile"}) or _refused_q_aspects)
            _loc_inv_allowed = _has_loc_inv and _has_ag_or_geo_signal and _should_run_location_inverse(
                effective_query or req.query,
                crop_only_keys=[],
                q_intents=pre_q_intents | _refused_q_aspects,
            )
            _has_inv_candidate = _has_non_loc_inv or _loc_inv_allowed
        _refused_inv_concepts: list[dict[str, Any]] = []
        if refused and not (is_explicit_legality_q and pre_query_banned) and not _has_inv_candidate and hasattr(exp, "find_inverse_concept_entities"):
            _refused_inv_concepts = _call_with_neo4j_retry(
                lambda: exp.find_inverse_concept_entities(effective_query or req.query, limit=4)
            )
            _has_inv_candidate = bool(_refused_inv_concepts)
        if refused and not _has_inv_candidate:
            if is_explicit_legality_q and pre_query_banned:
                asks_if_banned_pre = _is_asking_if_banned(pre_qn_eff)
                legal_msg = format_bvtv_legality_lead(pre_query_banned, asks_if_banned=asks_if_banned_pre)
                warn_txt = format_banned_bvtv_warning({
                    "regulatory_status": "banned_or_withdrawn_vn",
                    "banned_materials": pre_query_banned,
                })
                sum_legal = [legal_msg] + ([warn_txt] if warn_txt else [])
                return {
                    "query": req.query,
                    "normalized_query": effective_query,
                    "mode_used": res.get("mode_used", planned_mode),
                    "planned_mode": planned_mode,
                    "scope_tier": scope_tier,
                    "status": ResponseStatus.ANSWERED.value,
                    "use_local_ai": use_ai,
                    "slm_used": planner_used_slm,
                    "slm_accepted": False,
                    "slm_fallback_reason": "banned_bvtv_legal",
                    "answer": " ".join(sum_legal),
                    "summary_paragraphs": sum_legal,
                    "key_specs": [],
                    "answer_points": sum_legal,
                    "refused": False,
                    "citations": [],
                    "source_excerpts": [],
                    "total_excerpts": 0,
                    "effective_top_k": retrieval_top_k,
                    "entities": [],
                    "primary_entity_key": "",
                    "graph_mode": "empty",
                    "facts": [],
                    "relationships": [],
                    "communities": [],
                    "entities_used": [],
                    "communities_used": [],
                }
            return {
                "query": req.query,
                "normalized_query": effective_query,
                "mode_used": res.get("mode_used", planned_mode),
                "planned_mode": planned_mode,
                "scope_tier": scope_tier,
                "status": ResponseStatus.NOT_FOUND.value,
                "use_local_ai": use_ai,
                "slm_used": planner_used_slm,
                "slm_accepted": False,
                "slm_fallback_reason": "refused",
                "answer": answer_text,
                "summary_paragraphs": [answer_text] if answer_text else [],
                "key_specs": [],
                "answer_points": [answer_text] if answer_text else [],
                "refused": True,
                "citations": [],
                "source_excerpts": [],
                "total_excerpts": 0,
                "effective_top_k": retrieval_top_k,
                "entities": [],
                "primary_entity_key": "",
                "graph_mode": "empty",
                "facts": [],
                "relationships": [],
                "communities": [],
                "entities_used": [],
                "communities_used": [],
            }

        safe_facts = [f for f in (ctx.get("facts") or []) if not f.get("source_quarantined")]
        # Bảo đảm mọi giống cây được hỏi trực tiếp đều có đủ dữ kiện từ Neo4j
        pre_focus_check = _resolve_query_focus_entities(effective_query or req.query, [
            {
                "entity_key": e.get("entity_key"),
                "label": e.get("label") or "",
                "ten": e.get("ten") or e.get("ten_chinh") or "",
                "cach_goi": list(e.get("cach_goi") or e.get("aliases") or []),
            }
            for e in (ctx.get("entities") or []) + (mentioned_entities or [])
        ])
        pre_var_keys = list(dict.fromkeys(str(e.get("entity_key") or "") for e in pre_focus_check["exact_vars"] if e.get("entity_key")))
        qn_fb = norm_vi_key(effective_query or req.query)
        pre_q_aspects = {a for a, _sc in detect_query_aspects_semantic(effective_query or req.query, entities=mentioned_entities)}
        wants_cult_fb = (
            "season_cultivation" in pre_q_aspects
            or any(
                kw in qn_fb for kw in ("kỹ thuật", "trồng", "chăm sóc", "bón phân", "canh tác", "tưới", "mật độ", "khoảng cách")
            )
        )
        wants_pest_fb = (
            bool({"pest_damage", "pesticide_treatment"} & pre_q_intents)
            or _has_aux_intent_app(effective_query or req.query, "material_usage_ask")
        )
        if pre_var_keys and hasattr(exp, "get_facts_for_entities"):
            missing_vks: list[str] = []
            for vk in pre_var_keys[:4]:
                hit_cnt = sum(1 for sf in safe_facts if str(sf.get("subject_key") or "") == vk)
                has_vk_bct = any(
                    str(sf.get("subject_key") or "") == vk and str(sf.get("fact_type") or "") == "BuocCanhTac"
                    for sf in safe_facts
                )
                has_vk_dt = any(
                    str(sf.get("subject_key") or "") == vk and str(sf.get("fact_type") or "") == "HuongDanDacTri"
                    for sf in safe_facts
                )
                if (
                    hit_cnt < 3
                    or (wants_cult_fb and not has_vk_bct)
                    or (wants_pest_fb and not has_vk_dt)
                    or not (has_vk_bct or has_vk_dt)
                ):
                    missing_vks.append(vk)
            if missing_vks:
                direct_v_facts = _call_with_neo4j_retry(lambda: exp.get_facts_for_entities(missing_vks, limit=30 * len(missing_vks)))
                seen_vfids = {str(sf.get("fact_id") or "") for sf in safe_facts}
                for df in direct_v_facts:
                    dfid = str(df.get("fact_id") or "")
                    if dfid and dfid not in seen_vfids:
                        seen_vfids.add(dfid)
                        safe_facts.append(df)
            # Khi giống được hỏi vẫn thiếu fact tổng HOẶC thiếu facet đang hỏi (obs>0 nhưng bct==0 / dt==0) sau khi đã nạp trực tiếp -> nạp facts loài gốc
            if wants_cult_fb or wants_pest_fb:
                missing_vks = [
                    vk for vk in pre_var_keys[:4]
                    if (
                        sum(1 for sf in safe_facts if str(sf.get("subject_key") or "") == vk) == 0
                        or (
                            wants_cult_fb
                            and sum(
                                1 for sf in safe_facts
                                if str(sf.get("subject_key") or "") == vk and str(sf.get("fact_type") or "") == "BuocCanhTac"
                            ) < 3
                        )
                        or (
                            wants_pest_fb
                            and not any(
                                str(sf.get("subject_key") or "") == vk and str(sf.get("fact_type") or "") == "HuongDanDacTri"
                                for sf in safe_facts
                            )
                        )
                    )
                ]
                if missing_vks:
                    parent_cks: list[str] = []
                    for r_p in ctx.get("relationships") or []:
                        if str(r_p.get("rel_type") or "") == "BAO_GOM" and str(r_p.get("dst_key") or "") in missing_vks:
                            pk_cand = str(r_p.get("src_key") or "").strip()
                            if pk_cand.startswith(("crop:", "caytrong:")) and pk_cand not in parent_cks:
                                parent_cks.append(pk_cand)
                    if not parent_cks and getattr(exp, "driver", None) is not None:
                        try:
                            with exp.driver.session(database=exp.database) as sess_p:
                                p_rows = sess_p.run(
                                    "MATCH (c:CayTrong)-[:BAO_GOM*1..3]->(v:GiongCay) WHERE coalesce(v.variety_key, v.key) IN $vks RETURN DISTINCT coalesce(c.crop_key, c.key) AS ck",
                                    vks=missing_vks,
                                ).data()
                                for pr in p_rows:
                                    pk_cand = str(pr.get("ck") or "").strip()
                                    if pk_cand and pk_cand not in parent_cks:
                                        parent_cks.append(pk_cand)
                        except (OSError, RuntimeError, AttributeError, TypeError, ValueError):
                            pass
                    if parent_cks:
                        p_facts = _call_with_neo4j_retry(lambda: exp.get_facts_for_entities(parent_cks[:2], limit=40))
                        seen_vfids = {str(sf.get("fact_id") or "") for sf in safe_facts}
                        for pf in p_facts:
                            pfid = str(pf.get("fact_id") or "")
                            if pfid and pfid not in seen_vfids:
                                seen_vfids.add(pfid)
                                safe_facts.append(pf)
        elif (wants_cult_fb or wants_pest_fb) and hasattr(exp, "get_facts_for_entities"):
            pre_crop_keys = list(dict.fromkeys(str(e.get("entity_key") or "") for e in pre_focus_check["exact_crops"] if e.get("entity_key")))
            missing_cks = [
                ck for ck in pre_crop_keys[:2]
                if (
                    (
                        wants_cult_fb
                        and not any(
                            str(sf.get("subject_key") or "") == ck and str(sf.get("fact_type") or "") == "BuocCanhTac"
                            for sf in safe_facts
                        )
                    )
                    or (
                        wants_pest_fb
                        and not any(
                            str(sf.get("subject_key") or "") == ck and str(sf.get("fact_type") or "") == "HuongDanDacTri"
                            for sf in safe_facts
                        )
                    )
                )
            ]
            if missing_cks:
                direct_c_facts = _call_with_neo4j_retry(lambda: exp.get_facts_for_entities(missing_cks, limit=40 * len(missing_cks)))
                seen_cfids = {str(sf.get("fact_id") or "") for sf in safe_facts}
                for cf in direct_c_facts:
                    cfid = str(cf.get("fact_id") or "")
                    if cfid and cfid not in seen_cfids:
                        seen_cfids.add(cfid)
                        safe_facts.append(cf)
        formatted_facts = []
        for f in safe_facts:
            fmt = format_fact_summary(f)
            if not fmt:
                continue
            formatted_facts.append(
                {
                    "fact_id": f.get("fact_id"),
                    "fact_type": f.get("fact_type"),
                    "subject_name": f.get("subject_name") or "",
                    "regulatory_status": f.get("regulatory_status", "standard"),
                    "banned_materials": f.get("banned_materials") or [],
                    "formatted": fmt,
                    "evidence": f.get("evidence") or [],
                }
            )
        safe_units = [u for u in (ctx.get("text_units") or []) if not u.get("source_quarantined")]

        qn = norm_vi_key(effective_query or "")
        q_masked = mask_vi_compound_homonyms(qn)
        noisy_chip_labels = {
            "CongDungSanPham",
            "TinhTrang",
            "DieuKienMoiTruong",
            "GiaiDoanSinhTruong",
            "BoPhanCay",
            "TacGiaDonVi",
            "DiaDanh",
        }
        entities_raw = [
            {
                "entity_key": e.get("entity_key"),
                "label": _concrete_entity_label(e),
                "ten": e.get("ten") or e.get("ten_chinh") or "",
                "cach_goi": e.get("cach_goi") or [],
                "coverage_status": e.get("coverage_status") or "",
                "has_dedicated_page": e.get("has_dedicated_page"),
                "fact_count": e.get("fact_count"),
                "degree": e.get("degree"),
            }
            for e in (ctx.get("entities") or [])
        ]
        _ENT_DEDUP_PRIO = {
            "GiongCay": 4,
            "CayTrong": 3,
            "PhanNhomGiong": 2,
            "PhanLoaiSinhHoc": 1,
        }
        seen_ekeys: set[str] = set()
        seen_name_idx: dict[str, int] = {}
        entities: list[dict[str, Any]] = []
        for e in [*mentioned_entities, *entities_raw]:
            ek = str(e.get("entity_key") or "").strip()
            if ek and ek in seen_ekeys:
                continue
            lbl_e = _concrete_entity_label(e)
            ten_e = str(e.get("ten") or e.get("ten_chinh") or "")
            aliases_e = list(e.get("cach_goi") or [])
            if lbl_e in noisy_chip_labels:
                matched_in_q = any(
                    len(norm_vi_key(nm)) >= 2
                    and re.search(
                        rf"(?<!\w){re.escape(norm_vi_key(nm))}(?!\w)",
                        q_masked if len(norm_vi_key(nm).split()) == 1 else qn,
                    )
                    for nm in [ten_e, *(str(a) for a in aliases_e)]
                )
                if not matched_in_q:
                    continue
            name_norm_e = norm_vi_key(ten_e)
            ent_obj = {
                "entity_key": e.get("entity_key"),
                "label": lbl_e,
                "ten": ten_e,
                "cach_goi": aliases_e,
                "coverage_status": e.get("coverage_status") or "",
                "has_dedicated_page": e.get("has_dedicated_page"),
                "fact_count": e.get("fact_count"),
                "degree": e.get("degree"),
            }
            if name_norm_e and name_norm_e in seen_name_idx:
                prev_idx = seen_name_idx[name_norm_e]
                if _ENT_DEDUP_PRIO.get(lbl_e, 0) > _ENT_DEDUP_PRIO.get(str(entities[prev_idx].get("label") or ""), 0):
                    entities[prev_idx] = ent_obj
                    if ek:
                        seen_ekeys.add(ek)
                continue
            if ek:
                seen_ekeys.add(ek)
            if name_norm_e:
                seen_name_idx[name_norm_e] = len(entities)
            entities.append(ent_obj)

        # Giữ toàn bộ cạnh để lọc ưu tiên theo focus & cross-crop trước khi cắt hiển thị UI (N10, M09)
        relationships = [
            {
                "src_key": r.get("src_key"),
                "src_name": r.get("src_name"),
                "src_labels": r.get("src_labels") or [],
                "rel_type": r.get("rel_type"),
                "dst_key": r.get("dst_key"),
                "dst_name": r.get("dst_name"),
                "dst_labels": r.get("dst_labels") or [],
            }
            for r in (ctx.get("relationships") or [])
        ]

        # Khóa phạm vi entity chips & sơ đồ quan hệ theo thực thể đích được hỏi
        # (chặn Lúa HD16, Lúa OM5451, Mè trắng, Kê Ý, Bạc hà/Lạc trên Azoxystrobin, Lúa mì trên so sánh ST24/ST25)
        ga_ctx = ctx.get("global_analytics") if isinstance(ctx.get("global_analytics"), dict) else None
        eng_live = getattr(app.state, "engine", None) or engine
        _raw_embed_ui = getattr(eng_live, "embed_query_fn", None)
        _eng_backend = str(getattr(eng_live, "embed_backend", "") or "").lower()
        _is_dense_ui = _raw_embed_ui is not None and (
            _eng_backend.startswith("transformers")
            or bool(getattr(getattr(_raw_embed_ui, "__self__", None), "is_e5", False))
        )
        embed_fn_ui = _raw_embed_ui if _is_dense_ui else None
        _reg_default = getattr(_semantic_router_mod, "register_default_embed_fn", None)
        if _is_dense_ui and callable(_reg_default):
            _reg_default(embed_fn_ui)
        focus_info = _resolve_query_focus_entities(effective_query or req.query, entities, embed_fn=embed_fn_ui)
        focus_var_keys = {str(e["entity_key"]) for e in focus_info["exact_vars"]}
        focus_mat_keys = {str(e["entity_key"]) for e in focus_info["exact_mats"]}
        focus_pest_keys = {str(e["entity_key"]) for e in focus_info["exact_pests"]}
        primary_focus_keys: set[str] = focus_info["primary_focus_keys"]
        primary_entity_key: str = focus_info["primary_entity_key"]
        is_comparison_q: bool = focus_info["is_comparison_q"]
        is_relational_cross_q: bool = focus_info["is_relational_cross_q"]
        is_variety_list_q: bool = focus_info["is_variety_list_q"]
        wants_pedigree_q: bool = focus_info["wants_pedigree_q"]
        dropped_focus_keys: set[str] = focus_info["dropped_keys"]

        # Intent-aligned edge pruning: keep 100% of query-relevant edges while dropping unrelated hub noise
        q_aspects_ui = {
            a for a, _sc in detect_query_aspects_semantic(
                effective_query or req.query, embed_fn=embed_fn_ui, entities=entities
            )
        }
        semantic_rel_allow = (
            select_relevant_rel_types_semantic(
                effective_query or req.query,
                has_pest_focus=bool(focus_pest_keys),
                has_mat_focus=bool(focus_mat_keys - {"sanphamvattu:dat"}),
                has_taxon_focus=any(
                    str(e.get("label") or "") == "PhanLoaiSinhHoc" for e in focus_info["exact_others"]
                ),
                embed_fn=embed_fn_ui,
                entities=entities,
            )
            if ga_ctx is None
            else None
        )
        if (is_variety_list_q or is_comparison_q) and not focus_pest_keys and semantic_rel_allow is not None:
            semantic_rel_allow = set(semantic_rel_allow) | {"BAO_GOM"}
        # Multi-intent BOTH support: keep disease/treatment edges when pest_damage / pesticide_treatment fire
        q_intents_ui = focus_info.get("q_intents") or classify_query_intents_semantic(
            effective_query or req.query, embed_fn=embed_fn_ui, entities=entities
        )
        # Strict separation: pest_damage (without pesticide_treatment or material focus) never dumps fertilizers/pesticides
        if (
            ga_ctx is None
            and "pest_damage" in q_intents_ui
            and "pesticide_treatment" not in q_intents_ui
            and not (focus_mat_keys - {"sanphamvattu:dat"})
            and not focus_pest_keys
        ):
            semantic_rel_allow = {
                "BI_HAI_BOI", "KHANG", "CHONG_CHIU", "NHIEM",
                "CO_TRIEU_CHUNG", "TRUYEN_BOI", "GAY_HAI_TREN",
            }
        elif (
            ga_ctx is None
            and "season_cultivation" in q_aspects_ui
            and not focus_pest_keys
            and not (focus_mat_keys - {"sanphamvattu:dat"})
            and "pesticide_treatment" not in q_intents_ui
        ):
            cult_rels = {
                "CO_GIAI_DOAN", "THICH_HOP_VOI", "CHIU_DUOC",
                "NHAY_CAM_VOI", "THICH_NGHI_TAI",
            }
            base_rels = {
                rt for rt in (semantic_rel_allow or set())
                if rt not in {"SU_DUNG_VAT_TU", "DAC_TRI_CHO", "CHUA_HOAT_CHAT", "CUNG_CAP_DUONG_CHAT"}
            }
            semantic_rel_allow = base_rels | cult_rels
        elif semantic_rel_allow is not None:
            if "pest_damage" in q_intents_ui:
                semantic_rel_allow = set(semantic_rel_allow) | {
                    "KHANG", "CHONG_CHIU", "BI_HAI_BOI", "NHIEM", "CO_TRIEU_CHUNG", "TRUYEN_BOI", "GAY_HAI_TREN",
                }
            if "pesticide_treatment" in q_intents_ui:
                semantic_rel_allow = set(semantic_rel_allow) | {
                    "DAC_TRI_CHO", "SU_DUNG_VAT_TU", "CHUA_HOAT_CHAT", "TRANH_VAT_TU",
                    "BI_HAI_BOI", "KHANG", "CHONG_CHIU", "NHIEM",
                }
        # In pest/disease queries on a crop, don't leak 196 generic BAO_GOM variety edges or chemical composition noise
        if focus_pest_keys and semantic_rel_allow:
            semantic_rel_allow = {
                rt for rt in semantic_rel_allow
                if rt not in {"BAO_GOM", "CHUA_HOAT_CHAT", "CUNG_CAP_DUONG_CHAT"}
            }
        # In pure planting-density / spacing queries, don't leak pesticides, diseases, or vitamins
        if (
            ga_ctx is None
            and _detect_phase_intents(effective_query or req.query) == {"mat_do"}
            and not focus_pest_keys
            and not (focus_mat_keys - {"sanphamvattu:dat"})
            and "pesticide_treatment" not in q_intents_ui
            and "pest_damage" not in q_intents_ui
        ):
            semantic_rel_allow = {"CO_GIAI_DOAN", "THICH_HOP_VOI", "THICH_NGHI_TAI", "BAO_GOM"}

        def _prune_hub_noise_edges(edge_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
            if not edge_list or not semantic_rel_allow:
                return edge_list
            only_variety_bao_gom = semantic_rel_allow == {"BAO_GOM"} or (
                is_variety_list_q and not focus_pest_keys and not focus_mat_keys
            )
            pruned: list[dict[str, Any]] = []
            for r in edge_list:
                sk_e = str(r.get("src_key") or "")
                dk_e = str(r.get("dst_key") or "")
                rt_e = str(r.get("rel_type") or "")
                sl_e = set(r.get("src_labels") or [])
                dl_e = set(r.get("dst_labels") or [])
                # Keep direct edges touching explicit non-crop focus anchors (pest/material)
                touches_specific_focus = (
                    (focus_pest_keys and (sk_e in focus_pest_keys or dk_e in focus_pest_keys))
                    or (focus_mat_keys and (sk_e in focus_mat_keys or dk_e in focus_mat_keys))
                )
                if touches_specific_focus:
                    pruned.append(r)
                    continue
                if rt_e not in semantic_rel_allow:
                    continue
                # Target-label constraint for BAO_GOM on variety catalogs: never include stages/organs
                if (
                    rt_e == "BAO_GOM"
                    and only_variety_bao_gom
                    and ("CayTrong" in sl_e or sk_e.startswith("caytrong:"))
                    and not (
                        dl_e & {"GiongCay", "PhanNhomGiong"}
                        or dk_e.startswith(("giongcay:", "variety:", "phannhomgiong:"))
                    )
                ):
                    continue
                # In pure taxonomy queries on a single plant ("lúa thuộc họ và chi nào"), exclude variety BAO_GOM edges
                if (
                    rt_e == "BAO_GOM"
                    and "taxonomy_query" in q_intents_ui
                    and not is_variety_list_q
                    and primary_entity_key.startswith(("caytrong:", "crop:", "giongcay:", "variety:"))
                    and ("CayTrong" in sl_e or sk_e.startswith(("caytrong:", "crop:")))
                    and (
                        dl_e & {"GiongCay", "PhanNhomGiong"}
                        or dk_e.startswith(("giongcay:", "variety:", "phannhomgiong:"))
                    )
                ):
                    continue
                # When user asked about a specific pest/disease, drop unrelated SauBenh or SU_DUNG_VAT_TU crop hub edges
                if focus_pest_keys:
                    if rt_e in {"SU_DUNG_VAT_TU", "CHUA_HOAT_CHAT", "BAO_GOM"}:
                        continue
                    if ("SauBenh" in sl_e and sk_e not in focus_pest_keys) or (
                        "SauBenh" in dl_e and dk_e not in focus_pest_keys
                    ):
                        continue
                pruned.append(r)
            # Keep all direct valid pest edges, prioritizing direct focus-pest edges first
            if focus_pest_keys and pruned:
                pruned.sort(
                    key=lambda r_p: (
                        0 if (str(r_p.get("src_key") or "") in focus_pest_keys or str(r_p.get("dst_key") or "") in focus_pest_keys) else 1,
                        0 if str(r_p.get("rel_type") or "") in {"TRUYEN_BOI", "DAC_TRI_CHO", "BI_HAI_BOI", "KHANG", "CHONG_CHIU"} else 1,
                    )
                )
            # Fail closed when intent-scoped pruning removes hub noise; only keep direct 1-hop edges
            # of a single focused entity on genuinely OPEN general-profile queries (never dump medical/vitamin
            # hub edges when an aspect-specific query like intercropping/rootstock/density has 0 matching edges).
            _is_narrow_aspect_q = (
                is_relational_cross_q
                or bool(
                    q_aspects_ui
                    & {
                        "cropping_system",
                        "taxonomy",
                        "origin_author",
                        "pest_treatment",
                        "pest_resistance",
                        "season_cultivation",
                    }
                )
                or bool(_detect_phase_intents(effective_query or req.query))
                or ("cách ly" in qn)
            )
            if (
                not pruned
                and primary_entity_key
                and not focus_pest_keys
                and not focus_mat_keys
                and not is_comparison_q
                and not _is_narrow_aspect_q
                and len(edge_list) <= 25
            ):
                return [
                    r for r in edge_list
                    if str(r.get("src_key") or "") == primary_entity_key
                    or str(r.get("dst_key") or "") == primary_entity_key
                ]
            return pruned

        if ga_ctx is not None:
            graph_mode = "analytical_ranking"
            primary_entity_key = ""
        elif len(primary_focus_keys) >= 2:
            graph_mode = "comparison"
            # Giữ cạnh chạm ít nhất một thực thể đích (bỏ giống ngoài) và xen kẽ round-robin để không sót thực thể nào
            def _is_crop_child_variety_bao_gom(rel_obj: dict[str, Any]) -> bool:
                if str(rel_obj.get("rel_type") or "") != "BAO_GOM":
                    return False
                sk_v = str(rel_obj.get("src_key") or "")
                dk_v = str(rel_obj.get("dst_key") or "")
                sl_v = set(rel_obj.get("src_labels") or [])
                dl_v = set(rel_obj.get("dst_labels") or [])
                src_is_crop = ("CayTrong" in sl_v) or sk_v.startswith(("caytrong:", "crop:"))
                dst_is_var = bool(dl_v & {"GiongCay", "PhanNhomGiong"}) or dk_v.startswith(("giongcay:", "variety:", "phannhomgiong:"))
                return src_is_crop and dst_is_var

            raw_cmp_rels = [
                r for r in relationships
                if (
                    str(r.get("src_key") or "") in primary_focus_keys
                    or str(r.get("dst_key") or "") in primary_focus_keys
                )
                and (wants_pedigree_q or r.get("rel_type") != "CO_NGUON_GOC_TU" or str(r.get("src_key") or "") in focus_var_keys)
                and (is_variety_list_q or focus_var_keys or not _is_crop_child_variety_bao_gom(r))
            ]
            if focus_pest_keys or focus_mat_keys or len(raw_cmp_rels) > 12:
                raw_cmp_rels = _prune_hub_noise_edges(raw_cmp_rels)
            ordered_focus_keys = [
                *([primary_entity_key] if primary_entity_key in primary_focus_keys else []),
                *sorted(k for k in primary_focus_keys if k != primary_entity_key),
            ]
            buckets: dict[str, list[dict[str, Any]]] = {fk: [] for fk in ordered_focus_keys}
            for r in raw_cmp_rels:
                sk_r = str(r.get("src_key") or "")
                dk_r = str(r.get("dst_key") or "")
                for fk in ordered_focus_keys:
                    if sk_r == fk or dk_r == fk:
                        buckets[fk].append(r)
                        break
            interleaved_cmp: list[dict[str, Any]] = []
            seen_cmp_sig: set[tuple[str, str, str]] = set()
            max_bucket_len = max((len(b) for b in buckets.values()), default=0)
            for idx_b in range(max_bucket_len):
                for fk in ordered_focus_keys:
                    b = buckets[fk]
                    if idx_b >= len(b):
                        continue
                    rel_item = b[idx_b]
                    sig = (str(rel_item.get("src_key") or ""), str(rel_item.get("rel_type") or ""), str(rel_item.get("dst_key") or ""))
                    if sig in seen_cmp_sig:
                        continue
                    seen_cmp_sig.add(sig)
                    interleaved_cmp.append(rel_item)
            relationships = interleaved_cmp
            connected_cmp: set[str] = set(primary_focus_keys)
            for r in relationships:
                connected_cmp.add(str(r.get("src_key") or ""))
                connected_cmp.add(str(r.get("dst_key") or ""))
            entities = [
                e for e in entities
                if str(e.get("entity_key") or "") in primary_focus_keys
                or (
                    str(e.get("entity_key") or "") in connected_cmp
                    and str(e.get("entity_key") or "") not in dropped_focus_keys
                    and str(e.get("label") or "") not in {"GiaiDoanSinhTruong", "TinhTrang", "CongDungSanPham"}
                    and not (str(e.get("label") or "") == "GiongCay" and str(e.get("entity_key") or "") not in focus_var_keys)
                )
            ]
            entities.sort(
                key=lambda e: (
                    0 if str(e.get("entity_key") or "") == primary_entity_key else (1 if str(e.get("entity_key") or "") in primary_focus_keys else 2),
                )
            )
        elif primary_focus_keys:
            graph_mode = "entity_focus"
            # Ego-subgraph invariant: every edge MUST touch primary_focus_keys (or valid parent crop of a focused variety).
            # Even when is_relational_cross_q is True, NEVER fall through to unfiltered 2-hop super-hub edges.
            _CROSS_CROP_REL_SET = {
                "LUAN_CANH_VOI",
                "XEN_CANH_VOI",
                "LAM_GOC_GHEP_CHO",
                "HO_TRO_CHAN_GIO",
                "KE_NHIEM",
                "THAY_THE_CHO",
            }
            _specific_cross_rels: set[str] = set()
            if any(k in qn for k in ("xen canh", "trồng xen", "xen với", "cây trồng xen")):
                _specific_cross_rels.add("XEN_CANH_VOI")
            if "luân canh" in qn:
                _specific_cross_rels.add("LUAN_CANH_VOI")
            if "gốc ghép" in qn:
                _specific_cross_rels.add("LAM_GOC_GHEP_CHO")
            if "chắn gió" in qn or "chan gio" in qn:
                _specific_cross_rels.add("HO_TRO_CHAN_GIO")
            if "đối chứng" in qn or "doi chung" in qn:
                _specific_cross_rels.add("DOI_CHUNG_VOI")
            if "kế nhiệm" in qn or "ke nhiem" in qn:
                _specific_cross_rels.add("KE_NHIEM")
            if "thay thế" in qn:
                _specific_cross_rels.add("THAY_THE_CHO")
            _active_cross_rels = _specific_cross_rels or _CROSS_CROP_REL_SET
            parent_crop_keys_ui: set[str] = set()
            if focus_var_keys:
                child_frontier = set(focus_var_keys)
                for _ in range(3):
                    next_frontier: set[str] = set()
                    for r in relationships:
                        if r.get("rel_type") == "BAO_GOM" and str(r.get("dst_key") or "") in child_frontier:
                            sk_p = str(r.get("src_key") or "")
                            if sk_p.startswith(("crop:", "caytrong:")):
                                parent_crop_keys_ui.add(sk_p)
                            elif sk_p.startswith(("phannhomgiong:", "giongcay:", "variety:")) and sk_p not in child_frontier:
                                next_frontier.add(sk_p)
                    if not next_frontier:
                        break
                    child_frontier |= next_frontier
            allowed_parent_rel_types = {"BI_HAI_BOI", "THUOC_PHAN_LOAI", "KHANG", "CHONG_CHIU", "BAO_GOM"}
            filtered_rels: list[dict[str, Any]] = []
            connected_to_focus: set[str] = set(primary_focus_keys) | parent_crop_keys_ui
            for r in relationships:
                sk_r = str(r.get("src_key") or "")
                dk_r = str(r.get("dst_key") or "")
                rt_r = str(r.get("rel_type") or "")
                if not wants_pedigree_q and rt_r == "CO_NGUON_GOC_TU" and sk_r not in focus_var_keys:
                    continue
                touches_primary = sk_r in primary_focus_keys or dk_r in primary_focus_keys
                is_parent_safe = (
                    sk_r in parent_crop_keys_ui
                    and rt_r in allowed_parent_rel_types
                    and (not dk_r.startswith(("variety:", "giongcay:")) or dk_r in focus_var_keys)
                )
                if touches_primary:
                    # Khi hỏi danh sách giống của một cây (chưa có rec_mode_active), bỏ cạnh nguồn gốc giống khác
                    if is_variety_list_q and not focus_var_keys and rt_r == "CO_NGUON_GOC_TU":
                        continue
                    filtered_rels.append(r)
                    connected_to_focus.add(sk_r)
                    connected_to_focus.add(dk_r)
                elif is_parent_safe and not (focus_var_keys and rt_r == "BAO_GOM" and dk_r not in focus_var_keys):
                    filtered_rels.append(r)
                    connected_to_focus.add(sk_r)
                    connected_to_focus.add(dk_r)
            if is_relational_cross_q:
                cross_direct = [r for r in filtered_rels if str(r.get("rel_type") or "") in _active_cross_rels]
                filtered_rels = cross_direct
            filtered_rels.sort(
                key=lambda r: (
                    0 if (str(r.get("src_key") or "") == primary_entity_key or str(r.get("dst_key") or "") == primary_entity_key) else (
                        1 if (str(r.get("src_key") or "") in primary_focus_keys or str(r.get("dst_key") or "") in primary_focus_keys) else 2
                    ),
                    0 if r.get("rel_type") in {"KHANG", "CHONG_CHIU", "BI_HAI_BOI", "NHIEM", "DAC_TRI_CHO", "SU_DUNG_VAT_TU", "CHUA_HOAT_CHAT"} else 1,
                )
            )
            filtered_rels = _prune_hub_noise_edges(filtered_rels)
            if not is_variety_list_q and not focus_var_keys and primary_entity_key.startswith(("caytrong:", "crop:")):
                filtered_rels = [
                    r for r in filtered_rels
                    if not (
                        str(r.get("rel_type") or "") == "BAO_GOM"
                        and str(r.get("src_key") or "") == primary_entity_key
                        and (
                            bool(set(r.get("dst_labels") or []) & {"GiongCay", "PhanNhomGiong"})
                            or str(r.get("dst_key") or "").startswith(("giongcay:", "variety:", "phannhomgiong:"))
                        )
                    )
                ]
            relationships = filtered_rels
            # Rebuild connected node set strictly from surviving edges + primary anchors
            connected_to_focus = set(primary_focus_keys) | parent_crop_keys_ui
            for r in relationships:
                connected_to_focus.add(str(r.get("src_key") or ""))
                connected_to_focus.add(str(r.get("dst_key") or ""))

            # Lọc entity chips: chỉ giữ thực thể đích, cây cha và nút thực sự nối trực tiếp với thực thể đích
            entities = [
                e for e in entities
                if str(e.get("entity_key") or "") not in dropped_focus_keys
                and (
                    str(e.get("entity_key") or "") in primary_focus_keys
                    or str(e.get("entity_key") or "") in parent_crop_keys_ui
                    or (
                        str(e.get("entity_key") or "") in connected_to_focus
                        and str(e.get("label") or "") not in {"GiaiDoanSinhTruong", "TinhTrang", "CongDungSanPham"}
                    )
                )
                and not (
                    str(e.get("label") or "") == "GiongCay"
                    and str(e.get("entity_key") or "") not in focus_var_keys
                    and not (is_variety_list_q and not focus_var_keys)
                )
                and not (
                    str(e.get("label") or "") == "CayTrong"
                    and str(e.get("entity_key") or "") not in (primary_focus_keys | parent_crop_keys_ui)
                    and not (focus_pest_keys or focus_mat_keys)
                )
            ]
            # Đặt primary_entity_key lên entities[0] để SVG luôn chọn đúng hub trung tâm
            entities.sort(
                key=lambda e: (
                    0 if str(e.get("entity_key") or "") == primary_entity_key else (
                        1 if str(e.get("entity_key") or "") in primary_focus_keys else (
                            2 if str(e.get("entity_key") or "") in parent_crop_keys_ui else 3
                        )
                    ),
                )
            )
        else:
            # v7.4 hygiene: khi không có thực thể neo cụ thể (không phải global/inverse), loại bỏ
            # các nút khớp bán phần không xuất hiện trong câu hỏi để tránh vẽ đồ thị lạc đề.
            if ga_ctx is None:
                _kept_unanchored: list[dict[str, Any]] = []
                for _ue in entities:
                    _u_lbl = str(_ue.get("label") or "")
                    if (
                        _u_lbl in {"CayTrong", "GiongCay", "PhanNhomGiong", "SauBenh", "HoatChatDuongChat", "SanPhamVatTu", "PhanLoaiSinhHoc", "NhomCay", "DiaDanh", "TacGiaDonVi"}
                        and _surface_match_in_query(effective_query or req.query, qn, q_masked, _ue)
                    ):
                        _kept_unanchored.append(_ue)
                entities = _kept_unanchored
                _kept_ek = {str(e.get("entity_key") or "") for e in entities if e.get("entity_key")}
                if _kept_ek:
                    relationships = [
                        r for r in relationships
                        if str(r.get("src_key") or "") in _kept_ek or str(r.get("dst_key") or "") in _kept_ek
                    ]
                    graph_mode = "entity_focus" if primary_entity_key else ("analytical_ranking" if relationships else "empty")
                else:
                    relationships = []
                    graph_mode = "empty"
            else:
                graph_mode = "entity_focus" if primary_entity_key else "analytical_ranking"

        raw_plant_keys = [
            str(e.get("entity_key") or "")
            for e in entities
            if (
                str(e.get("label") or "") in {"CayTrong", "GiongCay", "PhanNhomGiong"}
                or str(e.get("entity_key") or "").startswith(("crop:", "variety:", "caytrong:", "giongcay:"))
            )
            and str(e.get("entity_key") or "") not in dropped_focus_keys
            and _surface_match_in_query(effective_query or req.query, qn, q_masked, e)
        ]
        # Ưu tiên variety/giongcay trước crop/caytrong, và bỏ cây cha nếu đã có giống cùng cây
        variety_slugs = {
            k.split(":")[1]
            for k in raw_plant_keys
            if k.startswith(("variety:", "giongcay:")) and len(k.split(":")) >= 2
        }
        plant_keys = [
            k for k in raw_plant_keys
            if k.startswith(("variety:", "giongcay:"))
        ] + [
            k for k in raw_plant_keys
            if not k.startswith(("variety:", "giongcay:"))
            and not (k.startswith(("crop:", "caytrong:")) and len(k.split(":")) >= 2 and k.split(":")[1] in variety_slugs)
        ]
        mat_keys = [
            str(e.get("entity_key") or "")
            for e in focus_info["exact_mats"]
            if str(e.get("entity_key") or "")
        ]
        # Remove entities dropped by span collision or dense E5 chemical-context verification from visible chips
        if dropped_focus_keys:
            entities = [
                e for e in entities
                if str(e.get("entity_key") or "") not in dropped_focus_keys
            ]
        q_intents_live = classify_query_intents_semantic(qn, entities=entities)
        q_aspects_live = {
            a for a, _sc in detect_query_aspects_semantic(effective_query or req.query, embed_fn=embed_fn_ui, entities=entities)
        }
        taxonomy_rows: list[dict[str, Any]] = []
        if plant_keys and (({"taxonomy_query", "pedigree_origin", "graft_action"} & q_intents_live) or "taxonomy" in q_aspects_live):
            if hasattr(exp, "get_taxonomy_for_entities"):
                taxonomy_rows = _call_with_neo4j_retry(lambda: exp.get_taxonomy_for_entities(plant_keys))
            if not taxonomy_rows and _local_idx_live is not None:
                taxonomy_rows = _get_taxonomy_for_entities_local(_local_idx_live, plant_keys)

        material_rows: list[dict[str, Any]] = []
        has_active_mat = any(str(e.get("label") or "") == "HoatChatDuongChat" for e in focus_info["exact_mats"])
        if mat_keys and (not plant_keys or has_active_mat) and hasattr(exp, "get_material_usage"):
            material_rows = _call_with_neo4j_retry(lambda: exp.get_material_usage(mat_keys))

        # v7.4: Inverse Nutrient lookup (CUNG_CAP_DUONG_CHAT + QuanSatTinhTrang ham_luong_dinh_duong)
        nutrient_members: dict[str, Any] | None = None
        _asks_nutrient_inv = any(
            kw in qn
            for kw in ("giàu ", "nhiều ", "hàm lượng", "dưỡng chất", "dinh dưỡng", "vitamin", "khoáng chất", "chứa ")
        )
        _nut_ents = [e for e in focus_info["exact_mats"] if str(e.get("label") or "") == "HoatChatDuongChat"]
        if not _nut_ents and _asks_nutrient_inv and _local_idx_live is not None:
            for _le_n in getattr(_local_idx_live, "entities", None) or ():
                if str(_le_n.get("sub_label") or _le_n.get("label") or "") != "HoatChatDuongChat":
                    continue
                if _surface_match_in_query(effective_query or req.query, qn, q_masked, _le_n):
                    _nut_ents.append({**_le_n, "label": "HoatChatDuongChat"})
                    if len(_nut_ents) >= 3:
                        break
        if (
            ga_ctx is None
            and _nut_ents
            and not plant_keys
            and not focus_pest_keys
            and (_asks_nutrient_inv or not material_rows)
        ):
            _nut_keys = [str(e.get("entity_key") or "") for e in _nut_ents if e.get("entity_key")]
            _nut_names = [str(e.get("ten") or "").strip() for e in _nut_ents if str(e.get("ten") or "").strip()]
            if getattr(exp, "driver", None) is not None and hasattr(exp, "get_nutrient_member_plants"):
                nutrient_members = _call_with_neo4j_retry(
                    lambda: exp.get_nutrient_member_plants(_nut_keys, nutrient_names=_nut_names, limit=80)
                )
            elif _local_idx_live is not None and (_nut_keys or _nut_names):
                _nk_set = set(_nut_keys)
                _nn_low = [norm_vi_key(nm) for nm in _nut_names if nm]
                _np_list: list[dict[str, Any]] = []
                _seen_np: set[str] = set()
                for _lr in getattr(_local_idx_live, "relationships", None) or ():
                    if str(_lr.get("rel_type") or "") != "CUNG_CAP_DUONG_CHAT":
                        continue
                    _dk_n = str(_lr.get("dst_key") or "")
                    _dn_n = str(_lr.get("dst_name") or "")
                    if _dk_n in _nk_set or any(nn in norm_vi_key(_dn_n) for nn in _nn_low):
                        _sk_n = str(_lr.get("src_key") or "")
                        _sn_n = str(_lr.get("src_name") or "")
                        if _sk_n and _sn_n and _sk_n not in _seen_np and _sk_n.startswith(("caytrong:", "crop:", "giongcay:", "variety:", "phannhomgiong:")):
                            _seen_np.add(_sk_n)
                            _np_list.append({
                                "plant_key": _sk_n,
                                "plant_name": _sn_n,
                                "plant_label": "CayTrong" if _sk_n.startswith(("caytrong:", "crop:")) else "GiongCay",
                                "nutrient_key": _dk_n,
                                "nutrient_name": _dn_n,
                                "value_text": f"Cung cấp {_dn_n}",
                            })
                for _lf in getattr(_local_idx_live, "facts", None) or ():
                    if _lf.get("fact_type") != "QuanSatTinhTrang" or _lf.get("source_quarantined"):
                        continue
                    if str(_lf.get("trait_family") or "") != "ham_luong_dinh_duong":
                        continue
                    _tn_n = norm_vi_key(str(_lf.get("trait_name") or ""))
                    if any(nn in _tn_n for nn in _nn_low):
                        _sk_n = str(_lf.get("subject_key") or "")
                        _sn_n = str(_lf.get("subject_name") or "")
                        if _sk_n and _sn_n and _sk_n not in _seen_np:
                            _seen_np.add(_sk_n)
                            _rv_n = str(_lf.get("raw_value") or "").strip()
                            _ur_n = str(_lf.get("unit_raw") or "").strip()
                            _vt_n = f"{_rv_n} {_ur_n}".strip() if (_ur_n and _ur_n.lower() not in _rv_n.lower()) else _rv_n
                            _np_list.append({
                                "plant_key": _sk_n,
                                "plant_name": _sn_n,
                                "plant_label": "CayTrong" if _sk_n.startswith(("caytrong:", "crop:")) else "GiongCay",
                                "nutrient_key": _nut_keys[0] if _nut_keys else "",
                                "nutrient_name": _nut_names[0] if _nut_names else str(_lf.get("trait_name") or ""),
                                "value_text": _vt_n,
                            })
                if _np_list:
                    _np_list.sort(key=lambda x: (0 if x["plant_label"] == "CayTrong" else 1, norm_vi_key(x["plant_name"])))
                    nutrient_members = {
                        "nutrients": [{"nutrient_key": k, "nutrient_name": n} for k, n in zip(_nut_keys, _nut_names, strict=False)],
                        "plants": _np_list[:60],
                    }

        taxon_focus_ents = (
            [
                e for e in focus_info["exact_others"]
                if str(e.get("label") or "") == "PhanLoaiSinhHoc" and e.get("entity_key")
            ]
            if not focus_var_keys and not focus_pest_keys and not focus_mat_keys and (
                not plant_keys
                or any(k in qn for k in ("thuộc họ", "thuộc bộ", "thuộc chi", "thuộc loài", "gồm những", "những giống", "các giống", "các loài", "những loài"))
            )
            else []
        )

        def _taxon_pos(ent_t: dict[str, Any]) -> int:
            best = len(qn) + 10
            for sf in [str(ent_t.get("ten") or ""), *(str(a) for a in (ent_t.get("cach_goi") or []))]:
                sfn = norm_vi_key(sf)
                if len(sfn) >= 2:
                    mt = re.search(rf"(?<!\w){re.escape(sfn)}(?!\w)", qn)
                    if mt and mt.start() < best:
                        best = mt.start()
            return best

        taxon_focus_ents.sort(key=_taxon_pos)
        taxon_focus_keys = [str(e["entity_key"]) for e in taxon_focus_ents][:6]
        taxon_members: list[dict[str, Any]] = []
        taxon_pests: list[dict[str, Any]] = []
        if taxon_focus_keys:
            raw_taxon_members = _call_with_neo4j_retry(
                lambda: exp.get_taxon_member_crops(taxon_focus_keys)
            )
            if not raw_taxon_members and _local_idx_live is not None:
                raw_taxon_members = _get_taxon_member_crops_local(_local_idx_live, taxon_focus_keys)
            tk_order = {tk: i for i, tk in enumerate(taxon_focus_keys)}
            taxon_members = sorted(
                raw_taxon_members,
                key=lambda m: (tk_order.get(str(m.get("taxon_key") or ""), 999), -int(m.get("variety_count") or 0), str(m.get("crop_name") or "")),
            )
            if taxon_members and any(k in qn for k in ("sâu bệnh", "bệnh hại", "dịch hại", "sâu hại")):
                t_ckeys = [str(m.get("crop_key") or "") for m in taxon_members if m.get("crop_key")]
                if t_ckeys and hasattr(exp, "get_top_pests_for_crops"):
                    taxon_pests = _call_with_neo4j_retry(lambda: exp.get_top_pests_for_crops(t_ckeys, limit=30))
            if taxon_members:
                tax_entities: list[dict[str, Any]] = []
                tax_edges: list[dict[str, Any]] = []
                seen_tax_ek: set[str] = set()
                seen_tax_edge: set[tuple[str, str, str]] = set()
                distinct_taxon_keys: list[str] = []
                for tm in taxon_members:
                    tk_i = str(tm.get("taxon_key") or "").strip()
                    tn_i = str(tm.get("taxon_name") or tk_i).strip()
                    ta_i = list(tm.get("taxon_aliases") or [])
                    if tk_i and tk_i not in seen_tax_ek:
                        seen_tax_ek.add(tk_i)
                        distinct_taxon_keys.append(tk_i)
                        tax_entities.append({
                            "entity_key": tk_i,
                            "label": "PhanLoaiSinhHoc",
                            "ten": tn_i,
                            "cach_goi": ta_i,
                        })
                for tm in taxon_members:
                    tk_i = str(tm.get("taxon_key") or "").strip()
                    tn_i = str(tm.get("taxon_name") or tk_i).strip()
                    ck = str(tm.get("crop_key") or "").strip()
                    cn = str(tm.get("crop_name") or "").strip()
                    if tk_i and ck and cn:
                        if ck not in seen_tax_ek:
                            seen_tax_ek.add(ck)
                            tax_entities.append({
                                "entity_key": ck,
                                "label": "CayTrong",
                                "ten": cn,
                                "cach_goi": [],
                            })
                        if (ck, "THUOC_PHAN_LOAI", tk_i) not in seen_tax_edge:
                            seen_tax_edge.add((ck, "THUOC_PHAN_LOAI", tk_i))
                            tax_edges.append({
                                "src_key": ck,
                                "src_name": cn,
                                "src_labels": ["CayTrong"],
                                "rel_type": "THUOC_PHAN_LOAI",
                                "dst_key": tk_i,
                                "dst_name": tn_i,
                                "dst_labels": ["PhanLoaiSinhHoc"],
                            })
                    # Subtaxa (child ranks like order -> family, family -> genus)
                    for st in (tm.get("subtaxa") or [])[:25]:
                        stk = str(st.get("taxon_key") or "").strip()
                        stn = str(st.get("ten") or "").strip()
                        if not stk or not stn:
                            continue
                        if stk not in seen_tax_ek:
                            seen_tax_ek.add(stk)
                            tax_entities.append({
                                "entity_key": stk,
                                "label": "PhanLoaiSinhHoc",
                                "ten": stn,
                                "cach_goi": [],
                            })
                        if (tk_i, "BAO_GOM", stk) not in seen_tax_edge:
                            seen_tax_edge.add((tk_i, "BAO_GOM", stk))
                            tax_edges.append({
                                "src_key": tk_i,
                                "src_name": tn_i,
                                "src_labels": ["PhanLoaiSinhHoc"],
                                "rel_type": "BAO_GOM",
                                "dst_key": stk,
                                "dst_name": stn,
                                "dst_labels": ["PhanLoaiSinhHoc"],
                            })
                    # Direct pest members (e.g. Lepidoptera, Pyralidae, Gracillariidae)
                    for pm in (tm.get("pest_members") or [])[:30]:
                        pk_m = str(pm.get("pest_key") or "").strip()
                        pn_m = str(pm.get("pest_name") or "").strip()
                        if not pk_m or not pn_m:
                            continue
                        if pk_m not in seen_tax_ek:
                            seen_tax_ek.add(pk_m)
                            tax_entities.append({
                                "entity_key": pk_m,
                                "label": "SauBenh",
                                "ten": pn_m,
                                "cach_goi": [],
                            })
                        if (pk_m, "THUOC_PHAN_LOAI", tk_i) not in seen_tax_edge:
                            seen_tax_edge.add((pk_m, "THUOC_PHAN_LOAI", tk_i))
                            tax_edges.append({
                                "src_key": pk_m,
                                "src_name": pn_m,
                                "src_labels": ["SauBenh"],
                                "rel_type": "THUOC_PHAN_LOAI",
                                "dst_key": tk_i,
                                "dst_name": tn_i,
                                "dst_labels": ["PhanLoaiSinhHoc"],
                            })
                    # Direct varieties when taxon has no CayTrong owner OR user asks species/genus varieties
                    if not ck or str(tm.get("taxon_rank") or "") in {"loai", "duoi_loai", "chi"}:
                        for dv in (tm.get("direct_varieties") or [])[:45]:
                            vk_m = str(dv.get("variety_key") or "").strip()
                            vn_m = str(dv.get("variety_name") or "").strip()
                            vl_m = str(dv.get("label") or "GiongCay")
                            if not vk_m or not vn_m:
                                continue
                            if vk_m not in seen_tax_ek:
                                seen_tax_ek.add(vk_m)
                                tax_entities.append({
                                    "entity_key": vk_m,
                                    "label": vl_m,
                                    "ten": vn_m,
                                    "cach_goi": [],
                                })
                            if (vk_m, "THUOC_PHAN_LOAI", tk_i) not in seen_tax_edge:
                                seen_tax_edge.add((vk_m, "THUOC_PHAN_LOAI", tk_i))
                                tax_edges.append({
                                    "src_key": vk_m,
                                    "src_name": vn_m,
                                    "src_labels": [vl_m],
                                    "rel_type": "THUOC_PHAN_LOAI",
                                    "dst_key": tk_i,
                                    "dst_name": tn_i,
                                    "dst_labels": ["PhanLoaiSinhHoc"],
                                })
                if tax_edges:
                    entities = tax_entities
                    relationships = tax_edges
                    if len(distinct_taxon_keys) >= 2:
                        graph_mode = "comparison"
                        primary_entity_key = ""
                    else:
                        graph_mode = "entity_focus"
                        primary_entity_key = distinct_taxon_keys[0]

        group_focus_keys = (
            [
                str(e.get("entity_key") or "")
                for e in focus_info["exact_groups"]
                if e.get("entity_key")
            ]
            if (ga_ctx is None and not plant_keys and not focus_pest_keys and not focus_mat_keys and not taxon_members)
            else []
        )
        group_members: list[dict[str, Any]] = []
        if group_focus_keys:
            group_members = _call_with_neo4j_retry(
                lambda: exp.get_crop_group_members(group_focus_keys)
            )
            if not group_members and _local_idx_live is not None:
                group_members = _get_crop_group_members_local(_local_idx_live, group_focus_keys)
            if group_members:
                g_key = str(group_members[0].get("group_key") or group_focus_keys[0])
                g_name = str(group_members[0].get("group_name") or g_key)
                grp_entities: list[dict[str, Any]] = [{
                    "entity_key": g_key,
                    "label": "NhomCay",
                    "ten": g_name,
                    "cach_goi": [],
                }]
                grp_edges: list[dict[str, Any]] = []
                seen_gm_ck: set[str] = set()
                for gm in group_members:
                    ck = str(gm.get("crop_key") or "").strip()
                    cn = str(gm.get("crop_name") or "").strip()
                    if not ck or not cn or ck in seen_gm_ck:
                        continue
                    seen_gm_ck.add(ck)
                    grp_entities.append({
                        "entity_key": ck,
                        "label": "CayTrong",
                        "ten": cn,
                        "cach_goi": [],
                    })
                    grp_edges.append({
                        "src_key": g_key,
                        "src_name": g_name,
                        "src_labels": ["NhomCay"],
                        "rel_type": "BAO_GOM",
                        "dst_key": ck,
                        "dst_name": cn,
                        "dst_labels": ["CayTrong"],
                    })
                if grp_edges:
                    entities = grp_entities
                    relationships = grp_edges
                    primary_entity_key = g_key
                    graph_mode = "entity_focus"

        # Inverse-Entity Handlers: TacGiaDonVi (with optional Crop x Author x Pest) & DiaDanh (with optional Crop x Location)
        inv_crop_filter_keys = [k for k in plant_keys if k.startswith(("crop:", "caytrong:"))]
        _pest_host_inv_summary = ""
        _ph_edges: list[dict[str, Any]] = []
        _asks_pest_hosts_inv = bool(
            ga_ctx is None
            and not plant_keys
            and focus_pest_keys
            and not focus_mat_keys
            and any(k in qn for k in ("cây nào", "giống nào", "những cây", "các cây", "cây trồng nào", "cây gì", "gây hại trên những", "gây hại trên cây"))
        )
        if _asks_pest_hosts_inv:
            _ordered_pest_keys = [
                str(e["entity_key"]) for e in focus_info["exact_pests"] if e.get("entity_key")
            ] or sorted(focus_pest_keys)
            _ph_ents, _ph_edges = _get_pest_host_plants(exp, _local_idx_live, _ordered_pest_keys, limit=40)
            if _ph_edges:
                entities = _ph_ents
                relationships = _ph_edges
                primary_entity_key = _ordered_pest_keys[0]
                graph_mode = "entity_focus"
                _pest_nm_disp = next((str(e.get("ten") or "") for e in _ph_ents if e.get("entity_key") == _ordered_pest_keys[0]), "Sâu bệnh này")
                _aff_hosts = list(dict.fromkeys(
                    str(r["src_name"]) for r in _ph_edges if str(r.get("rel_type") or "") in {"BI_HAI_BOI", "NHIEM", "DAC_TRI_CHO"}
                ))
                _res_hosts = list(dict.fromkeys(
                    str(r["src_name"]) for r in _ph_edges if str(r.get("rel_type") or "") in {"KHANG", "CHONG_CHIU"}
                ))
                _ph_parts: list[str] = []
                if _aff_hosts:
                    _ph_parts.append(f"Theo đồ thị WikiCrop, {_pest_nm_disp} được ghi nhận gây hại/nhiễm trên: {', '.join(_aff_hosts[:15])}.")
                if _res_hosts:
                    _ph_parts.append(f"Các cây/giống ghi nhận kháng hoặc chống chịu {_pest_nm_disp}: {', '.join(_res_hosts[:15])}.")
                _pest_host_inv_summary = " ".join(_ph_parts)
        author_focus_keys = (
            [
                str(e.get("entity_key") or "")
                for e in focus_info["exact_others"]
                if str(e.get("label") or "") == "TacGiaDonVi" and e.get("entity_key")
            ]
            if (ga_ctx is None and not focus_var_keys and not focus_mat_keys and not taxon_members and not group_members)
            else []
        )
        author_members: dict[str, Any] | None = None
        if author_focus_keys and hasattr(exp, "get_author_member_plants"):
            try:
                author_members = _call_with_neo4j_retry(
                    lambda: exp.get_author_member_plants(
                        author_focus_keys,
                        crop_keys=inv_crop_filter_keys or None,
                        pest_keys=focus_pest_keys or None,
                        limit=200,
                    )
                )
            except TypeError:
                author_members = _call_with_neo4j_retry(
                    lambda: exp.get_author_member_plants(
                        author_focus_keys,
                        crop_keys=inv_crop_filter_keys or None,
                        limit=200,
                    )
                )
            if author_members and author_members.get("bred_plants"):
                a_ents: list[dict[str, Any]] = []
                a_edges: list[dict[str, Any]] = []
                seen_ae: set[str] = set()
                seen_ar: set[tuple[str, str, str]] = set()
                for au in author_members.get("authors") or []:
                    ak_i = str(au.get("author_key") or "")
                    an_i = str(au.get("author_name") or ak_i)
                    if ak_i and ak_i not in seen_ae:
                        seen_ae.add(ak_i)
                        a_ents.append({"entity_key": ak_i, "label": "TacGiaDonVi", "ten": an_i, "cach_goi": []})
                for bp in list(author_members.get("bred_plants") or [])[:45]:
                    pk_i = str(bp.get("plant_key") or "")
                    pn_i = str(bp.get("plant_name") or "")
                    pl_i = str(bp.get("plant_label") or "GiongCay")
                    ak_i = str(bp.get("author_key") or author_focus_keys[0])
                    an_i = str(bp.get("author_name") or ak_i)
                    if not pk_i or not pn_i:
                        continue
                    if pk_i not in seen_ae:
                        seen_ae.add(pk_i)
                        a_ents.append({"entity_key": pk_i, "label": pl_i, "ten": pn_i, "cach_goi": []})
                    if (pk_i, "DUOC_CHON_TAO_BOI", ak_i) not in seen_ar:
                        seen_ar.add((pk_i, "DUOC_CHON_TAO_BOI", ak_i))
                        a_edges.append({
                            "src_key": pk_i,
                            "src_name": pn_i,
                            "src_labels": [pl_i],
                            "rel_type": "DUOC_CHON_TAO_BOI",
                            "dst_key": ak_i,
                            "dst_name": an_i,
                            "dst_labels": ["TacGiaDonVi"],
                        })
                if a_edges:
                    entities = a_ents
                    relationships = a_edges
                    primary_entity_key = author_focus_keys[0]
                    graph_mode = "entity_focus"

        _loc_crop_only_keys = [k for k in plant_keys if k.startswith(("crop:", "caytrong:"))]
        location_focus_keys = (
            [
                str(e.get("entity_key") or "")
                for e in focus_info["exact_others"]
                if str(e.get("label") or "") == "DiaDanh" and e.get("entity_key")
            ]
            if (
                ga_ctx is None
                and not focus_var_keys
                and not focus_pest_keys
                and not focus_mat_keys
                and not taxon_members
                and not group_members
                and not (author_members and author_members.get("bred_plants"))
                and _should_run_location_inverse(
                    effective_query or req.query,
                    crop_only_keys=_loc_crop_only_keys,
                    q_intents=q_intents_live | q_aspects_live,
                )
            )
            else []
        )
        location_members: dict[str, Any] | None = None
        if location_focus_keys and (hasattr(exp, "get_location_member_plants") or _local_idx_live is not None):
            location_members = (
                _call_with_neo4j_retry(
                    lambda: exp.get_location_member_plants(location_focus_keys, crop_keys=inv_crop_filter_keys or None, limit=200)
                )
                if hasattr(exp, "get_location_member_plants")
                else None
            )
            if not location_members and _local_idx_live is not None:
                location_members = _get_location_member_plants_local(
                    _local_idx_live,
                    location_focus_keys,
                    crop_keys=inv_crop_filter_keys or None,
                    limit=200,
                )
            has_loc_data = bool(
                location_members
                and (
                    location_members.get("origin_plants")
                    or location_members.get("adapted_plants")
                    or location_members.get("pest_occurrences")
                )
            )
            if has_loc_data and location_members is not None:
                l_ents: list[dict[str, Any]] = []
                l_edges: list[dict[str, Any]] = []
                seen_le: set[str] = set()
                seen_lr: set[tuple[str, str, str]] = set()
                origin_focus_g = any(
                    k in qn
                    for k in ("nguồn gốc", "xuất xứ", "bắt nguồn", "khởi nguồn", "sinh ra", "nguon goc", "xuat xu", "bat nguon")
                )
                for lx in location_members.get("locations") or []:
                    lk_i = str(lx.get("location_key") or "")
                    ln_i = str(lx.get("location_name") or lk_i)
                    if lk_i and lk_i not in seen_le:
                        seen_le.add(lk_i)
                        l_ents.append({"entity_key": lk_i, "label": "DiaDanh", "ten": ln_i, "cach_goi": []})
                orig_list = list(location_members.get("origin_plants") or [])
                adap_list = list(location_members.get("adapted_plants") or [])
                # Keep origin diagrams pure on large adaptation lists; include compact adaptation sets (<= 10) to match answer 1:1
                if origin_focus_g and orig_list:
                    draw_orig = orig_list[:45]
                    draw_adap = adap_list[:10] if len(adap_list) <= 10 else []
                else:
                    draw_orig = orig_list[:20]
                    draw_adap = adap_list[:35]
                for rt_lbl, lst_items in (("CO_XUAT_XU_TU", draw_orig), ("THICH_NGHI_TAI", draw_adap)):
                    for lp in lst_items:
                        pk_i = str(lp.get("plant_key") or "")
                        pn_i = str(lp.get("plant_name") or "")
                        pl_i = str(lp.get("plant_label") or "GiongCay")
                        sub_k = str(lp.get("sub_location_key") or lp.get("loc_key") or location_focus_keys[0])
                        sub_n = str(lp.get("sub_location_name") or lp.get("loc_name") or sub_k)
                        par_k = str(lp.get("loc_key") or location_focus_keys[0])
                        par_n = str(lp.get("loc_name") or par_k)
                        if not pk_i or not pn_i:
                            continue
                        if pk_i not in seen_le:
                            seen_le.add(pk_i)
                            l_ents.append({"entity_key": pk_i, "label": pl_i, "ten": pn_i, "cach_goi": []})
                        if sub_k and sub_k not in seen_le:
                            seen_le.add(sub_k)
                            l_ents.append({"entity_key": sub_k, "label": "DiaDanh", "ten": sub_n, "cach_goi": []})
                        if sub_k and par_k and sub_k != par_k and (par_k, "BAO_GOM", sub_k) not in seen_lr:
                            seen_lr.add((par_k, "BAO_GOM", sub_k))
                            l_edges.append({
                                "src_key": par_k,
                                "src_name": par_n,
                                "src_labels": ["DiaDanh"],
                                "rel_type": "BAO_GOM",
                                "dst_key": sub_k,
                                "dst_name": sub_n,
                                "dst_labels": ["DiaDanh"],
                            })
                        if (pk_i, rt_lbl, sub_k) not in seen_lr:
                            seen_lr.add((pk_i, rt_lbl, sub_k))
                            l_edges.append({
                                "src_key": pk_i,
                                "src_name": pn_i,
                                "src_labels": [pl_i],
                                "rel_type": rt_lbl,
                                "dst_key": sub_k,
                                "dst_name": sub_n,
                                "dst_labels": ["DiaDanh"],
                            })
                if l_edges:
                    entities = l_ents
                    relationships = l_edges
                    primary_entity_key = location_focus_keys[0]
                    graph_mode = "entity_focus"

        # Inverse-Concept Handlers: DieuKienMoiTruong / CongDungSanPham / TrieuChung / TaiNguyenGen / BoPhanCay / GiaiDoanSinhTruong
        # Allow a longer multi-word inverse concept (e.g. "đất cát pha") to override a shorter single-word SanPhamVatTu ("cát")!
        env_members: dict[str, Any] | None = None
        use_members: dict[str, Any] | None = None
        symptom_members: dict[str, Any] | None = None
        concept_members: dict[str, Any] | None = None
        _inv_concepts_pre: list[dict[str, Any]] = []
        if ga_ctx is None and not focus_var_keys and not focus_pest_keys and not taxon_members and hasattr(exp, "find_inverse_concept_entities"):
            _inv_concepts_pre = _refused_inv_concepts or _call_with_neo4j_retry(
                lambda: exp.find_inverse_concept_entities(effective_query or req.query, limit=4)
            )
            if focus_mat_keys and _inv_concepts_pre:
                _mat_single_surfs = [
                    norm_vi_key(str(em.get("ten") or ""))
                    for em in focus_info["exact_mats"]
                    if len(norm_vi_key(str(em.get("ten") or "")).split()) == 1
                ]
                _long_concept_covers_mat = any(
                    len(norm_vi_key(str(c.get("ten") or "")).split()) >= 2
                    and any(
                        ms and re.search(rf"(?<!\w){re.escape(ms)}(?!\w)", norm_vi_key(str(c.get("ten") or "")))
                        for ms in _mat_single_surfs
                    )
                    for c in _inv_concepts_pre
                )
                if _long_concept_covers_mat:
                    focus_mat_keys = []
                    focus_info["exact_mats"] = []
        _already_claimed = bool(
            ga_ctx is not None
            or focus_var_keys
            or focus_pest_keys
            or focus_mat_keys
            or taxon_members
            or (author_members and author_members.get("bred_plants"))
            or (location_members and (location_members.get("origin_plants") or location_members.get("adapted_plants") or location_members.get("pest_occurrences")))
        )
        # Allow CongDungSanPham ("làm thức ăn chăn nuôi") when NhomCay matched the same phrase
        if _already_claimed is False and group_members and not _inv_concepts_pre:
            _already_claimed = True
        if not _already_claimed and not _asks_pest_hosts_inv and hasattr(exp, "find_inverse_concept_entities"):
            inv_concepts = _inv_concepts_pre or _call_with_neo4j_retry(
                lambda: exp.find_inverse_concept_entities(effective_query or req.query, limit=4)
            )
            sym_keys = [c["entity_key"] for c in inv_concepts if c.get("label") == "TrieuChung"]
            env_keys = [c["entity_key"] for c in inv_concepts if c.get("label") == "DieuKienMoiTruong"]
            use_keys = [c["entity_key"] for c in inv_concepts if c.get("label") == "CongDungSanPham"]
            _asks_stage_inv = any(k in qn for k in ("giai đoạn", "giai doan", "thời kỳ", "thoi ky"))
            gen_part_stage_keys = [
                c["entity_key"] for c in inv_concepts
                if c.get("label") in {"TaiNguyenGen", "BoPhanCay"}
                or (
                    c.get("label") == "GiaiDoanSinhTruong"
                    and _asks_stage_inv
                    and not (
                        inv_crop_filter_keys
                        and norm_vi_key(str(c.get("ten") or "")) in {"giai đoạn sinh trưởng", "giai đoạn", "giai doan sinh truong"}
                    )
                )
            ]
            # Allow multi-word inverse concept lookup when no single crop asks a regular crop question, OR explicit attribute filter
            _inv_attr_ask = bool(
                not inv_crop_filter_keys
                or _has_aux_intent_app(effective_query or req.query, "crop_sensitivity")
                or _has_aux_intent_app(effective_query or req.query, "pest_symptom")
                or _has_aux_intent_app(effective_query or req.query, "growth_stage")
                or _has_aux_intent_app(effective_query or req.query, "genetic_resource")
                or _has_aux_intent_app(effective_query or req.query, "plant_part")
            )
            if _inv_attr_ask and sym_keys and hasattr(exp, "get_symptom_linked_entities"):
                symptom_members = _call_with_neo4j_retry(
                    lambda: exp.get_symptom_linked_entities(sym_keys, crop_keys=inv_crop_filter_keys or None, limit=100)
                )
                if symptom_members and (symptom_members.get("linked_pests") or symptom_members.get("linked_plants")):
                    s_ents: list[dict[str, Any]] = []
                    s_edges: list[dict[str, Any]] = []
                    seen_se: set[str] = set()
                    for sx in symptom_members.get("symptoms") or []:
                        sk_i, sn_i = str(sx["symptom_key"]), str(sx["symptom_name"])
                        if sk_i not in seen_se:
                            seen_se.add(sk_i)
                            s_ents.append({"entity_key": sk_i, "label": "TrieuChung", "ten": sn_i, "cach_goi": []})
                    for it in [*list(symptom_members.get("linked_pests") or []), *list(symptom_members.get("linked_plants") or [])][:40]:
                        ek_i, en_i, el_i = str(it["entity_key"]), str(it["entity_name"]), str(it["entity_label"])
                        sk_i, sn_i = str(it["symptom_key"]), str(it["symptom_name"])
                        if ek_i not in seen_se:
                            seen_se.add(ek_i)
                            s_ents.append({"entity_key": ek_i, "label": el_i, "ten": en_i, "cach_goi": []})
                        s_edges.append({
                            "src_key": ek_i, "src_name": en_i, "src_labels": [el_i],
                            "rel_type": "CO_TRIEU_CHUNG",
                            "dst_key": sk_i, "dst_name": sn_i, "dst_labels": ["TrieuChung"],
                        })
                    if s_edges:
                        entities, relationships = s_ents, s_edges
                        primary_entity_key = sym_keys[0]
                        graph_mode = "entity_focus"
                else:
                    symptom_members = None
            elif _inv_attr_ask and env_keys and hasattr(exp, "get_environment_member_plants"):
                env_members = _call_with_neo4j_retry(
                    lambda: exp.get_environment_member_plants(env_keys, crop_keys=inv_crop_filter_keys or None, limit=150)
                )
                if env_members:
                    # F-04: Environment Polarity Alignment
                    _env_pol = detect_environment_polarity(effective_query or req.query, embed_fn=embed_fn_ui)
                    if _env_pol == "positive_tolerance":
                        env_members = {**env_members, "sensitive_plants": []}
                    elif _env_pol == "negative_sensitivity":
                        env_members = {**env_members, "suitable_plants": []}
                if env_members and (env_members.get("suitable_plants") or env_members.get("sensitive_plants")):
                    e_ents: list[dict[str, Any]] = []
                    e_edges: list[dict[str, Any]] = []
                    seen_ee: set[str] = set()
                    for cx in env_members.get("conditions") or []:
                        ek_i, en_i = str(cx["env_key"]), str(cx["env_name"])
                        if ek_i not in seen_ee:
                            seen_ee.add(ek_i)
                            e_ents.append({"entity_key": ek_i, "label": "DieuKienMoiTruong", "ten": en_i, "cach_goi": []})
                    for it in [*list(env_members.get("suitable_plants") or [])[:30], *list(env_members.get("sensitive_plants") or [])[:15]]:
                        pk_i, pn_i, pl_i = str(it["plant_key"]), str(it["plant_name"]), str(it["plant_label"])
                        ek_i, en_i, rt_i = str(it["env_key"]), str(it["env_name"]), str(it["rel_type"])
                        if pk_i not in seen_ee:
                            seen_ee.add(pk_i)
                            e_ents.append({"entity_key": pk_i, "label": pl_i, "ten": pn_i, "cach_goi": []})
                        e_edges.append({
                            "src_key": pk_i, "src_name": pn_i, "src_labels": [pl_i],
                            "rel_type": rt_i,
                            "dst_key": ek_i, "dst_name": en_i, "dst_labels": ["DieuKienMoiTruong"],
                        })
                    if e_edges:
                        entities, relationships = e_ents, e_edges
                        primary_entity_key = env_keys[0]
                        graph_mode = "entity_focus"
                else:
                    env_members = None
            elif _inv_attr_ask and use_keys and hasattr(exp, "get_use_member_plants"):
                use_members = _call_with_neo4j_retry(
                    lambda: exp.get_use_member_plants(use_keys, crop_keys=inv_crop_filter_keys or None, limit=150)
                )
                if use_members and use_members.get("plants"):
                    u_ents: list[dict[str, Any]] = []
                    u_edges: list[dict[str, Any]] = []
                    seen_ue: set[str] = set()
                    for ux in use_members.get("uses") or []:
                        uk_i, un_i = str(ux["use_key"]), str(ux["use_name"])
                        if uk_i not in seen_ue:
                            seen_ue.add(uk_i)
                            u_ents.append({"entity_key": uk_i, "label": "CongDungSanPham", "ten": un_i, "cach_goi": []})
                    for it in list(use_members.get("plants") or [])[:40]:
                        pk_i, pn_i, pl_i = str(it["plant_key"]), str(it["plant_name"]), str(it["plant_label"])
                        uk_i, un_i = str(it["use_key"]), str(it["use_name"])
                        if pk_i not in seen_ue:
                            seen_ue.add(pk_i)
                            u_ents.append({"entity_key": pk_i, "label": pl_i, "ten": pn_i, "cach_goi": []})
                        u_edges.append({
                            "src_key": pk_i, "src_name": pn_i, "src_labels": [pl_i],
                            "rel_type": "DUNG_DE",
                            "dst_key": uk_i, "dst_name": un_i, "dst_labels": ["CongDungSanPham"],
                        })
                    if u_edges:
                        entities, relationships = u_ents, u_edges
                        primary_entity_key = use_keys[0]
                        graph_mode = "entity_focus"
                        if not group_members or len(use_members["plants"]) >= len(group_members):
                            group_members = None
                        else:
                            # Keep NhomCay list when the matched CongDungSanPham is a narrower 1-plant duplicate node
                            use_members = None
                else:
                    use_members = None
            elif _inv_attr_ask and gen_part_stage_keys and hasattr(exp, "get_concept_linked_entities"):
                concept_members = _call_with_neo4j_retry(
                    lambda: exp.get_concept_linked_entities(gen_part_stage_keys, crop_keys=inv_crop_filter_keys or None, limit=120)
                )
                if concept_members and (concept_members.get("linked_entities") or concept_members.get("stage_facts")):
                    c_ents: list[dict[str, Any]] = []
                    c_edges: list[dict[str, Any]] = []
                    seen_ce: set[str] = set()
                    for cx in concept_members.get("concepts") or []:
                        ck_i, cl_i, cn_i = str(cx["concept_key"]), str(cx["concept_label"]), str(cx["concept_name"])
                        if ck_i not in seen_ce:
                            seen_ce.add(ck_i)
                            c_ents.append({"entity_key": ck_i, "label": cl_i, "ten": cn_i, "cach_goi": []})
                    for it in list(concept_members.get("linked_entities") or [])[:40]:
                        lk_i, ln_i, ll_i = str(it["linked_key"]), str(it["linked_name"]), str(it["linked_label"])
                        ck_i, cl_i, cn_i, rt_i = str(it["concept_key"]), str(it["concept_label"]), str(it["concept_name"]), str(it["rel_type"])
                        if lk_i not in seen_ce:
                            seen_ce.add(lk_i)
                            c_ents.append({"entity_key": lk_i, "label": ll_i, "ten": ln_i, "cach_goi": []})
                        c_edges.append({
                            "src_key": lk_i, "src_name": ln_i, "src_labels": [ll_i],
                            "rel_type": rt_i,
                            "dst_key": ck_i, "dst_name": cn_i, "dst_labels": [cl_i],
                        })
                    if c_ents:
                        entities, relationships = c_ents, c_edges
                        primary_entity_key = gen_part_stage_keys[0]
                        graph_mode = "entity_focus"
                else:
                    concept_members = None

        # If run_planned_ask originally refused and NONE of the inverse handlers returned verified data, return NOT_FOUND cleanly!
        _has_any_inv_result = bool(
            taxon_members
            or group_members
            or (author_members and author_members.get("bred_plants"))
            or (location_members and (location_members.get("origin_plants") or location_members.get("adapted_plants") or location_members.get("pest_occurrences")))
            or env_members
            or use_members
            or symptom_members
            or concept_members
            or (_asks_pest_hosts_inv and _ph_edges)
        )
        if refused and not _has_any_inv_result:
            return {
                "query": req.query,
                "normalized_query": effective_query,
                "mode_used": res.get("mode_used", planned_mode),
                "planned_mode": planned_mode,
                "scope_tier": scope_tier,
                "status": ResponseStatus.NOT_FOUND.value,
                "use_local_ai": use_ai,
                "slm_used": planner_used_slm,
                "slm_accepted": False,
                "slm_fallback_reason": "refused",
                "answer": answer_text,
                "summary_paragraphs": [answer_text] if answer_text else [],
                "key_specs": [],
                "answer_points": [answer_text] if answer_text else [],
                "refused": True,
                "citations": [],
                "source_excerpts": [],
                "total_excerpts": 0,
                "effective_top_k": retrieval_top_k,
                "entities": [],
                "primary_entity_key": "",
                "graph_mode": "empty",
                "facts": [],
                "relationships": [],
                "communities": [],
                "entities_used": [],
                "communities_used": [],
            }

        if ga_ctx is None and focus_mat_keys and primary_entity_key in focus_mat_keys and not is_relational_cross_q:
            direct_mat_rels = [
                r for r in relationships
                if str(r.get("src_key") or "") in focus_mat_keys or str(r.get("dst_key") or "") in focus_mat_keys
            ]
            if len(direct_mat_rels) < 3:
                relationships = _synthesize_material_edges(
                    focus_info["exact_mats"],
                    safe_facts,
                    material_rows,
                    direct_mat_rels,
                    max_edges=None,
                )
            else:
                relationships = direct_mat_rels

        if (
            ga_ctx is None
            and is_relational_cross_q
            and "gốc ghép" in qn
            and focus_info["exact_groups"]
            and hasattr(exp, "get_rootstock_relations_for_group_keys")
        ):
            grp_keys_rt = [
                str(e.get("entity_key") or "")
                for e in focus_info["exact_groups"]
                if e.get("entity_key")
            ]
            grp_rt_rels = _call_with_neo4j_retry(
                lambda: exp.get_rootstock_relations_for_group_keys(grp_keys_rt, limit=None)
            )
            if grp_rt_rels:
                seen_rel_sig = {
                    (str(r.get("src_key") or ""), str(r.get("rel_type") or ""), str(r.get("dst_key") or ""))
                    for r in relationships
                }
                for gr in grp_rt_rels:
                    sig_g = (str(gr.get("src_key") or ""), str(gr.get("rel_type") or ""), str(gr.get("dst_key") or ""))
                    if sig_g not in seen_rel_sig:
                        seen_rel_sig.add(sig_g)
                        relationships.append(gr)

        crop_only_keys = [k for k in plant_keys if k.startswith(("crop:", "caytrong:"))]
        has_var_key = any(k.startswith(("variety:", "giongcay:")) for k in plant_keys)
        wanted_rec_traits = (
            detect_variety_recommendation_traits(effective_query, entities)
            if (crop_only_keys and not has_var_key)
            else []
        )
        # v7.4: Luôn đưa trait_family có ràng buộc số học vào wanted_rec_traits (vd "năng suất trên 8 tấn/ha", "TGST dưới 95 ngày")
        _q_num_constraints = parse_numeric_constraints(effective_query or req.query)
        if crop_only_keys and not has_var_key and _q_num_constraints:
            for _nc in _q_num_constraints:
                _nh = str(_nc.get("metric_hint") or "")
                _nu = str(_nc.get("unit") or "")
                if (_nh == "nang_suat" or _nu in {"tấn/ha", "tạ/ha", "kg/ha"}) and "nang_suat" not in wanted_rec_traits:
                    wanted_rec_traits.append("nang_suat")
                elif (_nh == "thoi_gian_sinh_truong" or _nu in {"ngày", "tháng"}) and "thoi_gian_sinh_truong" not in wanted_rec_traits:
                    wanted_rec_traits.append("thoi_gian_sinh_truong")
        variety_trait_facts: list[dict[str, Any]] = []
        if wanted_rec_traits and hasattr(exp, "get_crop_varieties_by_traits"):
            variety_trait_facts = _call_with_neo4j_retry(
                lambda: exp.get_crop_varieties_by_traits(crop_only_keys, wanted_rec_traits, limit=2000)
            )
        if not variety_trait_facts and wanted_rec_traits and _local_idx_live is not None and crop_only_keys:
            _ck_set = set(crop_only_keys)
            _w_set = set(wanted_rec_traits)
            _pmap_l = getattr(_local_idx_live, "_parent_crops_by_variety", None) or {}
            _child_vars: set[str] = set()
            for _vk_l, _pcks_l in _pmap_l.items():
                if any(_pc in _ck_set for _pc in _pcks_l):
                    _child_vars.add(_vk_l)
            for _lf_l in getattr(_local_idx_live, "facts", None) or ():
                if _lf_l.get("fact_type") != "QuanSatTinhTrang" or _lf_l.get("source_quarantined") or _lf_l.get("ocr_temp_suspect"):
                    continue
                _sk_l = str(_lf_l.get("subject_key") or "")
                if _sk_l not in _child_vars:
                    continue
                _tf_l = str(_lf_l.get("trait_family") or "")
                if _tf_l in _w_set:
                    _crop_nm_l = str((getattr(_local_idx_live, "_entity_by_key", {}).get(next(iter(_ck_set), "")) or {}).get("ten") or "")
                    variety_trait_facts.append({**_lf_l, "crop_name": _crop_nm_l})
        _asks_specific_attr = _asks_specific_crop_attr(qn, q_intents_live | q_aspects_live)
        is_crop_variety_catalog_q = bool(
            ga_ctx is None
            and len(crop_only_keys) == 1
            and not has_var_key
            and not wanted_rec_traits
            and not focus_pest_keys
            and not focus_mat_keys
            and not taxon_members
            and not group_members
            and not (author_members and author_members.get("bred_plants"))
            and not (location_members and (location_members.get("origin_plants") or location_members.get("adapted_plants") or location_members.get("pest_occurrences")))
            and not env_members
            and not use_members
            and not symptom_members
            and not concept_members
            and not _asks_specific_attr
            and not is_relational_cross_q
            and (is_variety_list_q or is_comparison_q)
        )
        # Guarantee small rare/specific typed edges are NEVER starved by 50-edge hub caps on busy nodes
        # (zero keyword gating: always fetch the compact typed-edge subset for active focus entities).
        _RARE_TYPED_RELS = [
            "CO_KY_CHU_PHU",
            "PHAT_SINH_TAI",
            "CO_TRIEU_CHUNG",
            "CO_TAI_NGUYEN_GEN",
            "CO_BO_PHAN",
            "CO_GIAI_DOAN",
            "NHAY_CAM_VOI",
            "HO_TRO_CHAN_GIO",
            "DOI_CHUNG_VOI",
            "KE_NHIEM",
            "DUNG_DE",
            "CUNG_CAP_DUONG_CHAT",
        ]
        if (
            ga_ctx is None
            and not _has_any_inv_result
            and not is_crop_variety_catalog_q
            and hasattr(exp, "get_direct_typed_edges")
        ):
            _rare_allow: set[str] | None = None
            if is_relational_cross_q:
                _rare_allow = set()
                if any(k in qn for k in ("xen canh", "trồng xen", "xen với", "cây trồng xen")):
                    _rare_allow.add("XEN_CANH_VOI")
                if "luân canh" in qn:
                    _rare_allow.add("LUAN_CANH_VOI")
                if "gốc ghép" in qn:
                    _rare_allow.add("LAM_GOC_GHEP_CHO")
                if "chắn gió" in qn or "chan gio" in qn:
                    _rare_allow.add("HO_TRO_CHAN_GIO")
                if "đối chứng" in qn or "doi chung" in qn:
                    _rare_allow.add("DOI_CHUNG_VOI")
                if "kế nhiệm" in qn or "ke nhiem" in qn:
                    _rare_allow.add("KE_NHIEM")
                if "thay thế" in qn:
                    _rare_allow.add("THAY_THE_CHO")
            elif semantic_rel_allow is not None:
                _rare_allow = set(semantic_rel_allow)
            elif (
                bool(
                    q_aspects_ui
                    & {
                        "cropping_system",
                        "taxonomy",
                        "origin_author",
                        "pest_treatment",
                        "pest_resistance",
                        "season_cultivation",
                    }
                )
                or bool(_detect_phase_intents(effective_query or req.query))
                or ("cách ly" in qn)
            ):
                _rare_allow = set()
            _rare_types_req = (
                [rt for rt in _RARE_TYPED_RELS if rt in _rare_allow]
                if _rare_allow is not None
                else _RARE_TYPED_RELS
            )
            _ensure_keys = list(dict.fromkeys([*focus_pest_keys, *focus_var_keys, *crop_only_keys]))[:4]
            if _ensure_keys and _rare_types_req:
                _extra_edges = _call_with_neo4j_retry(
                    lambda: exp.get_direct_typed_edges(_ensure_keys, _rare_types_req, limit=40)
                )
                if _extra_edges:
                    _seen_sig_x = {
                        (str(r.get("src_key") or ""), str(r.get("rel_type") or ""), str(r.get("dst_key") or ""))
                        for r in relationships
                    }
                    _seen_ent_x = {str(e.get("entity_key") or "") for e in entities if e.get("entity_key")}
                    for _er in _extra_edges:
                        _sig_x = (_er["src_key"], _er["rel_type"], _er["dst_key"])
                        if _sig_x not in _seen_sig_x:
                            _seen_sig_x.add(_sig_x)
                            relationships.append(_er)
                        for _ek_x, _en_x, _el_x in (
                            (_er["src_key"], _er["src_name"], _er["src_labels"]),
                            (_er["dst_key"], _er["dst_name"], _er["dst_labels"]),
                        ):
                            if _ek_x and _ek_x not in _seen_ent_x:
                                _seen_ent_x.add(_ek_x)
                                entities.append({
                                    "entity_key": _ek_x,
                                    "label": _concrete_entity_label({"nhan": _el_x}) if _el_x else "Concept",
                                    "ten": _en_x,
                                    "cach_goi": [],
                                })

        crop_varieties_overview: dict[str, Any] | None = None
        if is_crop_variety_catalog_q and hasattr(exp, "get_crop_varieties_overview"):
            crop_varieties_overview = _call_with_neo4j_retry(
                lambda: exp.get_crop_varieties_overview(crop_only_keys[0])
            )
            if crop_varieties_overview and crop_varieties_overview.get("varieties"):
                cv_ck = str(crop_varieties_overview.get("crop_key") or crop_only_keys[0])
                cv_cn = str(crop_varieties_overview.get("crop_name") or cv_ck)
                cv_ents: list[dict[str, Any]] = [{"entity_key": cv_ck, "label": "CayTrong", "ten": cv_cn, "cach_goi": []}]
                cv_edges: list[dict[str, Any]] = []
                for v_item in list(crop_varieties_overview["varieties"]):
                    vk = str(v_item.get("variety_key") or "").strip()
                    vn = str(v_item.get("variety_name") or "").strip()
                    if not vk or not vn:
                        continue
                    cv_ents.append({"entity_key": vk, "label": "GiongCay", "ten": vn, "cach_goi": []})
                    cv_edges.append({
                        "src_key": cv_ck,
                        "src_name": cv_cn,
                        "src_labels": ["CayTrong"],
                        "rel_type": "BAO_GOM",
                        "dst_key": vk,
                        "dst_name": vn,
                        "dst_labels": ["GiongCay"],
                    })
                entities = cv_ents
                relationships = cv_edges
                primary_entity_key = cv_ck
                graph_mode = "entity_focus"

        mat_fact_proxies = [
            {
                "fact_id": m.get("fact_id") or f"mat:{idx}",
                "fact_type": "HuongDanDacTri",
                "subject_name": m.get("subject_name") or "",
                "target_pests": m.get("target_pests") or [],
                "materials": m.get("linked_products") or [m.get("material_name") or ""],
                "dosage_text": m.get("dosage_text") or "",
                "timing_text": m.get("timing_text") or "",
                "evidence": m.get("evidence") or [],
            }
            for idx, m in enumerate(material_rows)
            if m.get("evidence")
        ]
        communities = [
            {
                "community_key": c.get("community_key"),
                "tieu_de": c.get("tieu_de") or "",
                "tom_tat": c.get("tom_tat") or "",
                "diem_noi_bat": c.get("diem_noi_bat") or [],
                "sau_benh_chinh": c.get("sau_benh_chinh") or [],
                "ky_thuat_chinh": c.get("ky_thuat_chinh") or [],
                "target_entities": c.get("target_entities") or [],
            }
            for c in (ctx.get("communities") or [])[:max(retrieval_top_k, 8)]
        ]
        resolved_mode = str(res.get("mode_used") or req.mode)
        if len(plant_keys) == 1 and resolved_mode != "global" and ga_ctx is None and communities:
            plant_surfs_comm = {
                norm_vi_key(str(e.get("ten") or ""))
                for e in entities
                if str(e.get("label") or "") in {"CayTrong", "GiongCay", "PhanNhomGiong"} and str(e.get("ten") or "").strip()
            }
            if plant_surfs_comm:
                scoped_comms = [
                    c for c in communities
                    if any(
                        ps in norm_vi_key(
                            f"{c.get('tieu_de', '')} {c.get('tom_tat', '')} {' '.join(str(x) for x in (c.get('target_entities') or []))}"
                        )
                        for ps in plant_surfs_comm if len(ps) >= 2
                    )
                ]
                communities = scoped_comms
        global_intent_ui = (
            classify_global_analytical_intent(effective_query, entities=entities or mentioned_entities)
            if resolved_mode == "global"
            else None
        )
        crop_groups: list[dict[str, Any]] = []
        if (
            resolved_mode == "global"
            and ga_ctx is None
            and global_intent_ui is not None
            and global_intent_ui.kind == "crop_groups_overview"
        ):
            crop_groups = _call_with_neo4j_retry(lambda: exp.get_crop_groups_overview())
        # Semantic safety net: if the query asks for system crop catalog with no specific plant/pest/mat/taxon,
        # promote to crop_groups_overview only in auto/global mode (never override explicit top_k budgets).
        if (
            not crop_groups
            and req.top_k == 0
            and ga_ctx is None
            and not plant_keys
            and not focus_pest_keys
            and not focus_mat_keys
            and not taxon_members
            and not group_members
            and not has_active_mat
        ):
            ga_fb = classify_global_analytical_intent(effective_query, entities=entities or mentioned_entities)
            if ga_fb.kind == "crop_groups_overview":
                crop_groups = _call_with_neo4j_retry(lambda: exp.get_crop_groups_overview())
                if crop_groups:
                    resolved_mode = "global"
        if resolved_mode == "global" and not relationships and (crop_groups or communities):
            global_rel_focus = [str(e.get("entity_key") or "") for e in entities if e.get("entity_key")]
            global_rels = _call_with_neo4j_retry(
                lambda: exp.get_global_graph_relationships(
                    communities,
                    crop_groups,
                    focus_entity_keys=global_rel_focus or None,
                    limit=None,
                )
            )
            if global_rels:
                relationships = global_rels
                graph_mode = "analytical_ranking"
                primary_entity_key = ""

        scoped_units = (
            filter_excerpts_by_plant_scope(effective_query or req.query, safe_units, entities, relationships)
            if (safe_units and plant_keys and len(primary_focus_keys) < 2 and not is_relational_cross_q and ga_ctx is None)
            else safe_units
        )
        scoped_unit_keys = {
            str(u.get("unit_id") or u.get("chunk_id") or id(u))
            for u in scoped_units
        }
        rejected_units = [
            u for u in safe_units
            if str(u.get("unit_id") or u.get("chunk_id") or id(u)) not in scoped_unit_keys
        ]
        formatted_web = format_web_answer(
            effective_query,
            answer_text,
            mode_used=resolved_mode,
            refused=False,
            entities=entities,
            facts=safe_facts,
            relationships=relationships,
            text_units=scoped_units,
            rejected_units=rejected_units,
            communities=communities,
            crop_groups=crop_groups,
            taxonomy=taxonomy_rows,
            material_usage=material_rows,
            variety_trait_facts=variety_trait_facts,
            wanted_rec_traits=wanted_rec_traits,
            global_analytics=ga_ctx,
            taxon_members=taxon_members,
            taxon_pests=taxon_pests,
            group_members=group_members,
            location_members=location_members,
            author_members=author_members,
            env_members=env_members,
            use_members=use_members,
            nutrient_members=nutrient_members,
            symptom_members=symptom_members,
            concept_members=concept_members,
            crop_varieties_overview=crop_varieties_overview,
        )

        rec_subject_norms = {norm_vi_key(sp["subject"]) for sp in formatted_web["key_specs"] if sp.get("subject")}
        prioritized_rec_facts = (
            [
                f for f in variety_trait_facts
                if norm_vi_key(str(f.get("subject_name") or "")) in rec_subject_norms
            ]
            if (variety_trait_facts and rec_subject_norms)
            else []
        )
        prioritized_rec_ev_facts = [f for f in prioritized_rec_facts if f.get("evidence")]
        rec_mode_active = bool(wanted_rec_traits and prioritized_rec_facts and rec_subject_norms)
        # Trong chế độ khuyến cáo/so sánh giống (rec_mode_active), chỉ giữ BAO_GOM từ cây gốc tới ĐÚNG các giống khớp (0 bệnh/địa danh/giống thừa)
        def _align_rec_rels(c_key: str, rec_var_entities: list[dict[str, Any]], base_rels: list[dict[str, Any]]) -> list[dict[str, Any]]:
            rec_var_key_set = {ve["entity_key"] for ve in rec_var_entities}
            rec_rel_allow = select_relevant_rel_types_semantic(
                effective_query or req.query,
                wanted_traits=wanted_rec_traits,
                rec_mode=True,
                has_pest_focus=bool(focus_pest_keys),
                has_mat_focus=bool(focus_mat_keys),
                embed_fn=embed_fn_ui,
                entities=entities,
            ) or {"BAO_GOM"}
            seen_sig_r: set[tuple[str, str, str]] = set()
            merged_r: list[dict[str, Any]] = []
            c_name_r = str(next((e.get("ten") for e in entities if str(e.get("entity_key") or "") == c_key), c_key))
            for ve in rec_var_entities:
                sig_e = (c_key, "BAO_GOM", ve["entity_key"])
                if sig_e not in seen_sig_r:
                    seen_sig_r.add(sig_e)
                    merged_r.append({
                        "src_key": c_key,
                        "src_name": c_name_r,
                        "src_labels": ["CayTrong"],
                        "rel_type": "BAO_GOM",
                        "dst_key": ve["entity_key"],
                        "dst_name": ve["ten"],
                        "dst_labels": ["GiongCay"],
                    })
            for r in base_rels:
                sk_e = str(r.get("src_key") or "")
                dk_e = str(r.get("dst_key") or "")
                rt_e = str(r.get("rel_type") or "")
                if rt_e not in rec_rel_allow or rt_e == "BAO_GOM":
                    continue
                if not wants_pedigree_q and rt_e == "CO_NGUON_GOC_TU":
                    continue
                if sk_e not in rec_var_key_set and dk_e not in rec_var_key_set:
                    continue
                if focus_pest_keys and rt_e in {"KHANG", "CHONG_CHIU", "BI_HAI_BOI", "NHIEM"} and not (
                    sk_e in focus_pest_keys or dk_e in focus_pest_keys
                ):
                    continue
                sig_r = (sk_e, rt_e, dk_e)
                if sig_r not in seen_sig_r:
                    seen_sig_r.add(sig_r)
                    merged_r.append(r)
            return merged_r

        if rec_mode_active:
            # Căn chỉnh chip thực thể, bảng dữ kiện đa ngôi và sơ đồ quan hệ theo đúng các giống được đề xuất
            primary_crop_ent = next(
                (e for e in entities if str(e.get("entity_key") or "") in crop_only_keys),
                None,
            )
            rec_var_entities: list[dict[str, Any]] = []
            seen_rec_ek: set[str] = set()
            for rf in prioritized_rec_facts:
                r_ek = str(rf.get("subject_key") or "").strip()
                r_nm = str(rf.get("subject_name") or "").strip()
                if r_ek and r_ek not in seen_rec_ek:
                    seen_rec_ek.add(r_ek)
                    rec_var_entities.append({
                        "entity_key": r_ek,
                        "label": "GiongCay",
                        "ten": r_nm,
                        "cach_goi": [],
                    })
            if rec_var_entities:
                entities = ([primary_crop_ent] if primary_crop_ent else []) + rec_var_entities
                if primary_crop_ent:
                    c_key = str(primary_crop_ent.get("entity_key") or "")
                    relationships = _align_rec_rels(c_key, rec_var_entities, relationships)
                    primary_entity_key = c_key
            rec_formatted_facts = []
            for rf in prioritized_rec_facts:
                fmt_r = format_fact_summary(rf)
                if not fmt_r:
                    continue
                rec_formatted_facts.append({
                    "fact_id": rf.get("fact_id"),
                    "fact_type": rf.get("fact_type"),
                    "subject_name": rf.get("subject_name") or "",
                    "regulatory_status": rf.get("regulatory_status", "standard"),
                    "banned_materials": rf.get("banned_materials") or [],
                    "formatted": fmt_r,
                    "evidence": rf.get("evidence") or [],
                })
            if rec_formatted_facts:
                formatted_facts = rec_formatted_facts

        # Xử lý trực tiếp hoạt chất BVTV thuộc danh mục cấm VN (vd "hoat chat paraquat co bi cam o viet nam khong")
        # và tự động tra cứu hoạt chất cho vật tư chưa rõ trạng thái (vd "dưa hấu bón vôi bột có bị cấm không?")
        query_banned = detect_banned_bvtv_materials(summary=effective_query) or detect_banned_bvtv_materials(summary=req.query)
        non_banned_legality_lead = ""
        legality_mat_keys = sorted(
            mk for mk in focus_mat_keys
            if mk not in {"sanphamvattu:dat"}
        )
        _has_explicit_legal_cue = any(
            k in qn
            for k in (
                "cấm", "cam ", "được phép", "duoc phep", "hợp pháp", "hop phap",
                "loại bỏ", "rút khỏi", "danh mục", "lưu hành", "pháp lý", "75/2025",
            )
        )
        _asks_target_pest_only = (
            not _has_explicit_legal_cue
            and any(k in qn for k in ("bệnh gì", "sâu gì", "trị bệnh gì", "phòng trừ bệnh gì", "dùng để trị", "đặc trị", "diệt sâu"))
        )
        if (
            not query_banned
            and not nutrient_members
            and not _asks_nutrient_inv
            and "bvtv_legality" in q_intents_live
            and _has_explicit_legal_cue
            and not _asks_target_pest_only
            and legality_mat_keys
            and hasattr(exp, "get_material_active_ingredients")
        ):
            mat_ai_rows = _call_with_neo4j_retry(lambda: exp.get_material_active_ingredients(legality_mat_keys))
            if mat_ai_rows:
                ai_terms: list[str] = []
                mat_names_disp: list[str] = []
                for mr in mat_ai_rows:
                    mn = str(mr.get("material_name") or "").strip()
                    if mn and mn not in mat_names_disp:
                        mat_names_disp.append(mn)
                        ai_terms.append(mn)
                    for ai_nm in mr.get("active_ingredients") or []:
                        if ai_nm and ai_nm not in ai_terms:
                            ai_terms.append(ai_nm)
                escalated_banned = detect_banned_bvtv_materials(ai_terms)
                if escalated_banned:
                    query_banned = escalated_banned
                elif mat_names_disp:
                    non_banned_legality_lead = (
                        f"Theo kiểm tra danh mục thuốc BVTV cấm/rút khỏi lưu hành trong WikiCrop, "
                        f"{', '.join(mat_names_disp)} không nằm trong danh sách hoạt chất bị cấm tại Việt Nam."
                    )
        _asks_active_composition = any(
            kw in qn
            for kw in (
                "chứa hoạt chất",
                "hoạt chất gì",
                "hoạt chất nào",
                "thành phần hoạt chất",
                "gồm hoạt chất",
                "thuộc nhóm hoạt chất",
            )
        )
        banned_legal_q = bool(
            query_banned
            and (
                "bvtv_legality" in q_intents_live
                or (not plant_keys and not focus_pest_keys and not _asks_active_composition)
            )
        )
        direct_banned_facts: list[dict[str, Any]] = []
        if query_banned and hasattr(exp, "get_banned_material_facts"):
            direct_banned_facts = _call_with_neo4j_retry(lambda: exp.get_banned_material_facts(query_banned, limit=8))
        if query_banned and direct_banned_facts:
            existing_fids = {str(f.get("fact_id") or "") for f in safe_facts}
            new_banned = [bf for bf in direct_banned_facts if str(bf.get("fact_id") or "") not in existing_fids]
            if banned_legal_q:
                query_banned_bases = {
                    re.sub(r"\s*\(.*?\)\s*", "", b).strip().lower()
                    for b in query_banned
                    if b.strip()
                }
                already_matching = [
                    f for f in safe_facts
                    if f.get("regulatory_status") == "banned_or_withdrawn_vn"
                    and any(
                        base in " ".join(str(m).lower() for m in (f.get("banned_materials") or []))
                        for base in query_banned_bases
                    )
                ]
                safe_facts = [*already_matching, *new_banned]
            else:
                safe_facts = [*new_banned, *safe_facts]
            formatted_facts = []
            for f in safe_facts:
                fmt = format_fact_summary(f)
                if not fmt:
                    continue
                formatted_facts.append(
                    {
                        "fact_id": f.get("fact_id"),
                        "fact_type": f.get("fact_type"),
                        "subject_name": f.get("subject_name") or "",
                        "regulatory_status": f.get("regulatory_status", "standard"),
                        "banned_materials": f.get("banned_materials") or [],
                        "formatted": fmt,
                        "evidence": f.get("evidence") or [],
                    }
                )
        direct_banned_warns: list[str] = []
        if query_banned:
            matched_labels: list[str] = list(query_banned)
            for f in safe_facts:
                for bm in f.get("banned_materials") or []:
                    bm_s = str(bm or "").strip()
                    if bm_s and bm_s not in matched_labels and any(
                        re.sub(r"\s*\(.*?\)\s*", "", qb).strip().lower() in bm_s.lower()
                        for qb in query_banned
                    ):
                        matched_labels.append(bm_s)
            direct_warn = format_banned_bvtv_warning({
                "regulatory_status": "banned_or_withdrawn_vn",
                "banned_materials": matched_labels,
            })
            if direct_warn:
                direct_banned_warns.append(direct_warn)

        should_scope_facts = (
            ga_ctx is None
            and not is_relational_cross_q
            and not (banned_legal_q and direct_banned_facts)
            and not mat_fact_proxies
            and not rec_mode_active
        )
        scoped_safe_facts = (
            filter_facts_by_plant_scope(effective_query, safe_facts, entities, relationships)
            if should_scope_facts
            else safe_facts
        )
        if should_scope_facts:
            formatted_facts = filter_facts_by_plant_scope(effective_query, formatted_facts, entities, relationships)

        cv_ev_proxies = [
            {
                "fact_id": f"cv:{v.get('variety_key')}",
                "fact_type": "QuanSatTinhTrang",
                "subject_name": v.get("variety_name") or "",
                "trait_name": "Thông số giống",
                "raw_value": v.get("yield_val") or v.get("duration") or "",
                "evidence": v.get("evidence") or [],
            }
            for v in ((crop_varieties_overview or {}).get("varieties") or [])
            if v.get("evidence")
        ]
        _summary_norm_blob = norm_vi_key(" ".join(str(p or "") for p in (formatted_web.get("summary_paragraphs") or [])))
        _aspect_matched_facts: list[dict[str, Any]] = []
        _other_excerpt_facts: list[dict[str, Any]] = []
        for _ef_item in (scoped_safe_facts or []):
            _ef_sum_n = norm_vi_key(str(_ef_item.get("summary") or _ef_item.get("raw_value") or ""))
            if _ef_sum_n and len(_ef_sum_n) >= 18 and _ef_sum_n[:45] in _summary_norm_blob:
                _aspect_matched_facts.append(_ef_item)
            else:
                _other_excerpt_facts.append(_ef_item)
        _ordered_scoped_facts = [*_aspect_matched_facts, *_other_excerpt_facts] if _aspect_matched_facts else scoped_safe_facts
        excerpt_facts = (
            safe_facts
            if (banned_legal_q and direct_banned_facts)
            else (
                [*mat_fact_proxies, *safe_facts]
                if mat_fact_proxies
                else (
                    cv_ev_proxies
                    if cv_ev_proxies
                    else (prioritized_rec_ev_facts if rec_mode_active and prioritized_rec_ev_facts else _ordered_scoped_facts)
                )
            )
        )
        excerpt_units = [] if ((banned_legal_q and direct_banned_facts) or mat_fact_proxies or cv_ev_proxies or (rec_mode_active and prioritized_rec_ev_facts) or _aspect_matched_facts) else safe_units
        overview_crop_keys = [
            str(m.get("crop_key") or "")
            for m in (group_members or taxon_members)
            if m.get("crop_key")
        ]
        inv_entity_keys: list[str] = []
        inv_entity_names: list[str] = []
        inv_parent_crop_keys: list[str] = []
        inv_kw_terms: list[str] = []
        _seen_inv_ek: set[str] = set()

        def _add_inv_target(ek_val: Any, en_val: Any, pck_val: Any = "") -> None:
            ek_s = str(ek_val or "").strip()
            en_s = str(en_val or "").strip()
            pck_s = str(pck_val or "").strip()
            if pck_s and pck_s not in inv_parent_crop_keys:
                inv_parent_crop_keys.append(pck_s)
            if not ek_s or ek_s in _seen_inv_ek:
                return
            _seen_inv_ek.add(ek_s)
            inv_entity_keys.append(ek_s)
            inv_entity_names.append(en_s)

        if not overview_crop_keys and location_members:
            for lx in location_members.get("locations") or []:
                ln_kw = str(lx.get("location_name") or "").strip()
                if ln_kw and ln_kw not in inv_kw_terms:
                    inv_kw_terms.append(ln_kw)
            for lp in [*list(location_members.get("origin_plants") or []), *list(location_members.get("adapted_plants") or [])]:
                _add_inv_target(
                    lp.get("plant_key"),
                    lp.get("plant_name"),
                    lp.get("parent_crop_key") or (lp.get("plant_key") if lp.get("plant_label") == "CayTrong" else ""),
                )
        elif not overview_crop_keys and author_members:
            for ax in author_members.get("authors") or []:
                an_kw = str(ax.get("author_name") or "").strip()
                if an_kw and an_kw not in inv_kw_terms:
                    inv_kw_terms.append(an_kw)
            for bp in list(author_members.get("bred_plants") or []):
                _add_inv_target(
                    bp.get("plant_key"),
                    bp.get("plant_name"),
                    bp.get("parent_crop_key") or (bp.get("plant_key") if bp.get("plant_label") == "CayTrong" else ""),
                )
        elif not overview_crop_keys and env_members:
            for cx in env_members.get("conditions") or []:
                en_kw = str(cx.get("env_name") or "").strip()
                if en_kw and en_kw not in inv_kw_terms:
                    inv_kw_terms.append(en_kw)
            for ep in [*list(env_members.get("suitable_plants") or []), *list(env_members.get("sensitive_plants") or [])]:
                _add_inv_target(
                    ep.get("plant_key"),
                    ep.get("plant_name"),
                    ep.get("parent_crop_key") or (ep.get("plant_key") if ep.get("plant_label") == "CayTrong" else ""),
                )
        elif not overview_crop_keys and use_members:
            for ux in use_members.get("uses") or []:
                un_kw = str(ux.get("use_name") or "").strip()
                if un_kw and un_kw not in inv_kw_terms:
                    inv_kw_terms.append(un_kw)
            for up in list(use_members.get("plants") or []):
                _add_inv_target(
                    up.get("plant_key"),
                    up.get("plant_name"),
                    up.get("parent_crop_key") or (up.get("plant_key") if up.get("plant_label") == "CayTrong" else ""),
                )
        elif not overview_crop_keys and symptom_members:
            for sx in symptom_members.get("symptoms") or []:
                sn_kw = str(sx.get("symptom_name") or "").strip()
                if sn_kw and sn_kw not in inv_kw_terms:
                    inv_kw_terms.append(sn_kw)
            for sp in [*list(symptom_members.get("linked_pests") or []), *list(symptom_members.get("linked_plants") or [])]:
                _add_inv_target(sp.get("entity_key"), sp.get("entity_name"))
        elif not overview_crop_keys and concept_members:
            for cx in concept_members.get("concepts") or []:
                cn_kw = str(cx.get("concept_name") or "").strip()
                if cn_kw and cn_kw not in inv_kw_terms:
                    inv_kw_terms.append(cn_kw)
            for cp in list(concept_members.get("linked_entities") or []):
                _add_inv_target(cp.get("linked_key"), cp.get("linked_name"))

        # Scope formatted_facts strictly to matched inverse entities (avoid dumping unrelated generic crop facts)
        if _has_any_inv_result and not rec_mode_active and not (banned_legal_q and direct_banned_facts):
            inv_allowed_subjects = {norm_vi_key(str(e.get("ten") or "")) for e in entities if e.get("ten")}
            formatted_facts = [
                f for f in formatted_facts
                if norm_vi_key(str(f.get("subject_name") or "")) in inv_allowed_subjects
            ]
            if (
                not formatted_facts
                and inv_entity_keys
                and len(inv_entity_keys) <= 12
                and hasattr(exp, "get_facts_for_entities")
            ):
                inv_direct_facts = _call_with_neo4j_retry(
                    lambda: exp.get_facts_for_entities(inv_entity_keys[:6], limit=15)
                )
                for rf_i in inv_direct_facts:
                    fmt_i = format_fact_summary(rf_i)
                    if not fmt_i:
                        continue
                    formatted_facts.append({
                        "fact_id": rf_i.get("fact_id"),
                        "fact_type": rf_i.get("fact_type"),
                        "subject_name": rf_i.get("subject_name") or "",
                        "regulatory_status": rf_i.get("regulatory_status", "standard"),
                        "banned_materials": rf_i.get("banned_materials") or [],
                        "formatted": fmt_i,
                        "evidence": rf_i.get("evidence") or [],
                    })

        inv_excerpts_used = False
        if overview_crop_keys and hasattr(exp, "get_excerpts_for_crops"):
            excerpts = _call_with_neo4j_retry(
                lambda: exp.get_excerpts_for_crops(overview_crop_keys, limit=max(12, min(len(overview_crop_keys), 24)))
            )
        elif inv_entity_keys and hasattr(exp, "get_excerpts_for_entities"):
            inv_excerpts_used = True
            excerpts = _call_with_neo4j_retry(
                lambda: exp.get_excerpts_for_entities(
                    inv_entity_keys[:24],
                    keyword_terms=inv_kw_terms or None,
                    entity_names=inv_entity_names[:24],
                    parent_crop_keys=inv_parent_crop_keys or None,
                    limit=min(max(len(inv_entity_keys), 4), 12),
                )
            )
        elif inv_parent_crop_keys and hasattr(exp, "get_excerpts_for_crops"):
            excerpts = _call_with_neo4j_retry(
                lambda: exp.get_excerpts_for_crops(inv_parent_crop_keys, limit=max(12, min(len(inv_parent_crop_keys), 24)))
            )
        else:
            excerpts = _call_with_neo4j_retry(
                lambda: exp.enrich_source_excerpts(
                    citations=[] if ((banned_legal_q and direct_banned_facts) or mat_fact_proxies or cv_ev_proxies or (rec_mode_active and prioritized_rec_ev_facts) or _aspect_matched_facts) else (res.get("citations") or []),
                    facts=excerpt_facts,
                    text_units=excerpt_units,
                    max_excerpts=max_excerpts,
                )
            )
        if resolved_mode == "global" and not excerpts:
            focus_keys = [str(e.get("entity_key") or "") for e in entities if e.get("entity_key")]
            global_limit = req.top_k if req.top_k > 0 else min(max(max_excerpts, 100), 150)
            excerpts = _call_with_neo4j_retry(
                lambda: exp.get_global_source_excerpts(
                    communities,
                    crop_groups,
                    focus_entity_keys=focus_keys or None,
                    limit=global_limit,
                )
            )
        if not inv_excerpts_used:
            excerpts = filter_excerpts_by_plant_scope(effective_query, excerpts, entities, relationships)

        # Giữ đầy đủ các dòng thông số đã gom nhóm & khử trùng (không cắt bỏ ngẫu nhiên bằng AI Local)
        # Riêng câu hỏi pháp lý thuốc BVTV bị cấm: chỉ giữ dòng liên quan trực tiếp hoạt chất đang hỏi
        query_banned_bases = {
            re.sub(r"\s*\(.*?\)\s*", "", b).strip().lower()
            for b in (query_banned or [])
            if b.strip()
        }
        if banned_legal_q and query_banned_bases:
            q_crop_surfs_sp = {norm_vi_key(str(e.get("ten") or "")) for e in focus_info["exact_crops"] if e.get("ten")}
            q_pest_surfs_sp = {norm_vi_key(str(e.get("ten") or "")) for e in focus_info["exact_pests"] if e.get("ten")}
            filtered_key_specs = [
                sp for sp in formatted_web["key_specs"]
                if any(
                    base in f"{sp.get('subject', '')} {sp.get('label', '')} {sp.get('value', '')}".lower()
                    for base in query_banned_bases
                )
                and (
                    not q_crop_surfs_sp
                    or any(cs in norm_vi_key(str(sp.get("subject") or "")) for cs in q_crop_surfs_sp if cs)
                )
                and (
                    not q_pest_surfs_sp
                    or any(ps in norm_vi_key(f"{sp.get('label', '')} {sp.get('value', '')}") for ps in q_pest_surfs_sp if ps)
                )
            ]
        else:
            filtered_key_specs = list(formatted_web["key_specs"])

        # Khử ký tự `|` thô và loại câu lạc giống khác (vd ST24 khi chỉ hỏi ST25) trước khi biên tập
        # Hợp nhất cảnh báo pháp lý BVTV bị cấm CHỈ cho hoạt chất xuất hiện trong câu hỏi
        # hoặc thực sự nằm trong nội dung đã hiển thị (`summary_paragraphs` / `key_specs`),
        # tránh gắn nhầm cảnh báo Fipronil/Cartap cho câu hỏi thuốc hợp lệ như Bactocide/Hexaconazole.
        # F-13: Scope summary-level consolidated BVTV warnings strictly to query + summary_paragraphs
        # (never pull warnings from buried key_specs rows that aren't displayed in the summary;
        # individual key_specs rows already carry inline warnings in answer_formatter.py).
        _is_household_chem_q = has_household_non_ag_chemical(qn) and any(
            w in qn for w in ("phun", "tưới", "xịt", "rải", "bôi", "pha", "trị", "diệt", "phòng trừ", "lên cây", "cho cây")
        )
        rendered_blob_low = " ".join(str(p or "") for p in (formatted_web.get("summary_paragraphs") or [])).lower()
        rendered_blob_nosc = re.sub(r"\s*\[cảnh báo pháp lý:[^\]]+\]\s*", " ", rendered_blob_low)
        all_banned_mats: list[str] = []
        for src_m in (query_banned or []):
            ms = str(src_m or "").strip()
            if ms and ms not in all_banned_mats:
                all_banned_mats.append(ms)
        if not query_banned and not _is_household_chem_q:
            for f_b in safe_facts:
                for bm in (f_b.get("banned_materials") or []):
                    ms = str(bm or "").strip()
                    if not ms or ms in all_banned_mats:
                        continue
                    base_m = re.sub(r"\s*\(.*?\)\s*", "", ms).strip().lower()
                    prod_m_list = [p.strip().lower() for p in re.findall(r"\(([^)]+)\)", ms) if p.strip()]
                    if (
                        (len(base_m) >= 3 and re.search(rf"(?<!\w){re.escape(base_m)}(?!\w)", rendered_blob_nosc))
                        or any(len(pm) >= 3 and re.search(rf"(?<!\w){re.escape(pm)}(?!\w)", rendered_blob_nosc) for pm in prod_m_list)
                    ):
                        all_banned_mats.append(ms)
        richer_bases = {
            re.sub(r"\s*\(.*?\)\s*", "", m).strip().lower()
            for m in all_banned_mats
            if "(" in m
        }
        consolidated_banned = [
            m for m in all_banned_mats
            if "(" in m or m.strip().lower() not in richer_bases
        ]
        banned_warns: list[str] = []
        if consolidated_banned:
            one_warn = format_banned_bvtv_warning({
                "regulatory_status": "banned_or_withdrawn_vn",
                "banned_materials": consolidated_banned,
            })
            if one_warn:
                banned_warns.append(one_warn)
        direct_banned_warns = list(banned_warns) if query_banned else []
        det_summary: list[str] = []
        if banned_legal_q and query_banned:
            asks_if_banned = _is_asking_if_banned(qn)
            banned_intro = format_bvtv_legality_lead(
                consolidated_banned or query_banned,
                asks_if_banned=asks_if_banned,
            )
            det_summary.append(banned_intro)
            # Chỉ kèm các hướng dẫn cùng cây/cùng sâu bệnh đang hỏi (không kéo Dưa hấu sang câu hỏi Lúa!)
            q_crop_surfs = {norm_vi_key(str(e.get("ten") or "")) for e in focus_info["exact_crops"] if e.get("ten")}
            q_pest_surfs = {norm_vi_key(str(e.get("ten") or "")) for e in focus_info["exact_pests"] if e.get("ten")}
            for bf in safe_facts:
                bf_fmt = format_fact_summary(bf)
                bf_match_blob = (" ".join(str(m) for m in (bf.get("banned_materials") or [])) + " " + bf_fmt).lower()
                if query_banned_bases and not any(base in bf_match_blob for base in query_banned_bases):
                    continue
                bf_subj_n = norm_vi_key(str(bf.get("subject_name") or ""))
                bf_pests_n = norm_vi_key(" ".join(str(x) for x in (bf.get("target_pests") or [])))
                if q_crop_surfs and not any(cs in bf_subj_n or bf_subj_n in cs for cs in q_crop_surfs if cs):
                    continue
                if q_pest_surfs and bf_pests_n and not any(ps in bf_pests_n for ps in q_pest_surfs if ps):
                    continue
                # Tách bỏ phần cảnh báo pháp lý lặp lại trong từng dòng (đã gắn 1 lần ở banned_warns)
                bf_fmt = re.sub(r"\s*\[Cảnh báo pháp lý:.*?\]\s*", " ", bf_fmt).strip()
                bf_fmt = re.sub(r"^([^:]+?)\s+phòng\s+trừ\s+\1\s+bằng\s+", r"\1: ", bf_fmt, flags=re.IGNORECASE)
                if bf_fmt and bf_fmt not in det_summary:
                    det_summary.append(bf_fmt)
                if len(det_summary) >= 4:
                    break
        else:
            raw_sum_pts: list[str] = []
            for p_raw in formatted_web["summary_paragraphs"]:
                if " | " in str(p_raw or ""):
                    raw_sum_pts.extend(split_answer_points(str(p_raw)))
                elif str(p_raw or "").strip():
                    raw_sum_pts.append(str(p_raw).strip())
            if ga_ctx is None and len(focus_var_keys) == 1 and not is_comparison_q:
                target_var_ent = focus_info["exact_vars"][0]
                target_var_name = str(target_var_ent.get("ten") or "")
                target_var_norm = norm_vi_key(target_var_name)
                target_var_codes = {
                    c.lower()
                    for c in re.findall(r"\b[A-Za-z]{1,6}[-.]?\d{1,5}[A-Za-z0-9]*\b", target_var_name)
                }
                foreign_cultivar_re = re.compile(
                    r"\b(?:OM|ST|DT|ĐT|HP|TBR|VNR|KL|KT|LD|ROC|IR|LH|CK|TC|HD|VT|ĐS|DS|AGPPS|HT|VD|VN|BC)[-.]?\d{1,5}[A-Za-z0-9]*\b|\bSHT\b",
                    re.IGNORECASE,
                )
                cleaned_pts = []
                for pt in raw_sum_pts:
                    sub_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", pt) if s.strip()]
                    kept_sub: list[str] = []
                    for s in sub_sents:
                        sn = norm_vi_key(s)
                        has_target = (
                            (bool(target_var_codes) and any(tc in s.lower() for tc in target_var_codes))
                            or (bool(target_var_norm) and target_var_norm in sn)
                        )
                        found_codes = [m.group(0).lower() for m in foreign_cultivar_re.finditer(s)]
                        has_foreign_code = any(fc not in target_var_codes for fc in found_codes)
                        if has_foreign_code and not has_target:
                            continue
                        kept_sub.append(s)
                    if kept_sub:
                        cleaned_pts.append(" ".join(kept_sub))
                det_summary = cleaned_pts
            else:
                det_summary = raw_sum_pts

        if _pest_host_inv_summary and _pest_host_inv_summary not in " ".join(det_summary):
            det_summary = [_pest_host_inv_summary, *det_summary]

        _has_any_child_var_in_graph = bool(focus_var_keys) or any(
            str(r.get("rel_type") or "") == "BAO_GOM"
            and str(r.get("src_key") or "") in set(crop_only_keys)
            and (
                str(r.get("dst_key") or "").startswith(("giongcay:", "variety:", "phannhomgiong:"))
                or bool(set(r.get("dst_labels") or []) & {"GiongCay", "PhanNhomGiong"})
            )
            for r in (res.get("relationships") or [])
        )
        if formatted_web.get("aspect_not_recorded"):
            relationships = []
            if primary_focus_keys:
                entities = [
                    e for e in entities
                    if str(e.get("entity_key") or "") in primary_focus_keys
                ] or entities[:1]
        if (
            is_crop_variety_catalog_q
            and not crop_varieties_overview
            and not _has_any_child_var_in_graph
            and _detect_quant_extrema_query(qn) is None
        ):
            _cv_crop_ent = next(
                (e for e in entities if str(e.get("entity_key") or "") in crop_only_keys),
                None,
            )
            _cv_crop_nm = str((_cv_crop_ent or {}).get("ten") or "cây trồng này").strip()
            _no_var_note = (
                f"Trong WikiCrop hiện chưa ghi nhận danh sách giống con riêng biệt cho {_cv_crop_nm}."
            )
            if _no_var_note not in " ".join(det_summary):
                det_summary = [_no_var_note, *det_summary]

        # Strip inline [Cảnh báo pháp lý: ...] (kể cả ngoặc chưa đóng do cắt cụt) so it appears ONCE cleanly
        cleaned_det_summary: list[str] = []
        for s_item in det_summary:
            s_clean = re.sub(r"\s*(?:—\s*)?\[Cảnh báo pháp lý:[^\]]*(?:\]\.?|$)\s*", " ", str(s_item or "")).strip()
            s_clean = re.sub(r"\s+([;,.)\]])", r"\1", s_clean)
            s_clean = re.sub(r"—\s*([;.)\]])", r"\1", s_clean)
            s_clean = re.sub(r"(?<!\.)\.\.(?!\.)", ".", s_clean)
            s_clean = re.sub(r"\s{2,}", " ", s_clean).strip()
            if s_clean:
                cleaned_det_summary.append(s_clean)
        det_summary = cleaned_det_summary

        # Biên tập lại `summary_paragraphs` bằng `ShortSummaryPolisher` (Phương án B), bảo toàn 100% số liệu/đơn vị/cảnh báo BVTV cấm
        # Không cho SLM viết lại phản hồi Global Analytics (bảo toàn hợp đồng Epistemic Honesty / Rank-Certificate)
        slm_polisher: ShortSummaryPolisher = getattr(app.state, "local_polisher", ShortSummaryPolisher(None))
        final_summary = list(det_summary)
        rw_used = False
        rw_accepted = False
        rw_reason = planner_fallback_reason
        is_multi_entity_summary = len(primary_focus_keys) >= 2 and len(det_summary) >= 2
        skip_polish_for_length = (
            bool(taxon_members)
            or bool(group_members)
            or bool(location_members)
            or bool(author_members)
            or bool(env_members)
            or bool(use_members)
            or bool(nutrient_members)
            or bool(symptom_members)
            or bool(concept_members)
            or bool(crop_groups)
            or bool(crop_varieties_overview)
            or bool(rec_mode_active)
            or len(det_summary) >= 3
            or len(" ".join(det_summary)) > 750
        )
        if ga_ctx is None and not is_multi_entity_summary and not skip_polish_for_length and use_ai and det_summary and slm_polisher.backend is not None and slm_polisher.backend.is_available():
            req_ents = [str(e.get("ten") or "") for e in entities if e.get("ten")][:4]
            polish_bullets: list[str] = []
            for p_txt in det_summary:
                for s_pt in re.split(r"(?<=[.!?])\s+|\s*\|\s*", str(p_txt or "")):
                    sc = s_pt.strip().rstrip(".")
                    if sc and sc not in polish_bullets:
                        polish_bullets.append(sc)
            pol = slm_polisher.polish(
                effective_query,
                polish_bullets,
                banned_warnings=banned_warns,
                required_entities=req_ents,
            )
            rw_used = pol.used_slm
            rw_accepted = pol.accepted
            rw_reason = pol.fallback_reason or planner_fallback_reason
            if pol.accepted and pol.text:
                final_summary = [pol.text]
            elif pol.fallback_reason == "source_too_long" and slm_rewriter.backend is not None and slm_rewriter.backend.is_available():
                rw = slm_rewriter.rewrite(
                    " ".join(det_summary),
                    query=effective_query,
                    required_entities=req_ents,
                    extra_warnings=banned_warns,
                    separator="\n",
                    select_relevant=False,
                )
                rw_used = rw.used_slm
                rw_accepted = rw.accepted
                rw_reason = rw.fallback_reason or planner_fallback_reason
                if rw.accepted and rw.text:
                    final_summary = [rw.text]

        # Bảo đảm tuyệt đối cảnh báo pháp lý BVTV cấm LUÔN có mặt dù polisher bị bỏ qua hay fallback (M16)
        joined_final = " ".join(final_summary)
        if direct_banned_warns and not any(dw in joined_final for dw in direct_banned_warns):
            final_summary = [*direct_banned_warns, *final_summary]
            joined_final = " ".join(final_summary)
        for bw in banned_warns:
            if bw not in joined_final:
                final_summary.append(bw)
                joined_final = f"{joined_final} {bw}"

        final_answer_text = answer_text
        if non_banned_legality_lead and not query_banned:
            mat_surfs = [
                norm_vi_key(str(e.get("ten") or ""))
                for e in entities
                if str(e.get("entity_key") or "") in focus_mat_keys
                and str(e.get("entity_key") or "") != "sanphamvattu:dat"
                and str(e.get("ten") or "").strip()
            ]
            q_crop_surfs_nb = {
                norm_vi_key(str(e.get("ten") or ""))
                for e in focus_info["exact_crops"]
                if e.get("ten")
            }
            for ek_p in crop_only_keys:
                for e_p in entities:
                    if str(e_p.get("entity_key") or "") == ek_p and e_p.get("ten"):
                        q_crop_surfs_nb.add(norm_vi_key(str(e_p.get("ten") or "")))
            for e_m in mentioned_entities:
                if str(e_m.get("label") or "") == "CayTrong" and e_m.get("ten"):
                    q_crop_surfs_nb.add(norm_vi_key(str(e_m.get("ten") or "")))
            mat_match_terms = [
                mt for ms in mat_surfs for mt in ([ms, "vôi"] if "vôi" in ms else [ms])
            ]
            mat_facts_all = [
                f
                for f in safe_facts
                if mat_match_terms and any(
                    re.search(rf"(?<!\w){re.escape(mt)}(?!\w)", norm_vi_key(" ".join(str(x) for x in (f.get("materials") or [])) + " " + str(f.get("summary") or "")))
                    for mt in mat_match_terms
                )
            ]
            if q_crop_surfs_nb:
                mat_facts_crop = [
                    f for f in mat_facts_all
                    if any(
                        re.search(rf"(?<!\w){re.escape(cs)}(?!\w)", norm_vi_key(str(f.get("subject_name") or "")))
                        for cs in q_crop_surfs_nb if cs
                    )
                ]
                mat_facts_matched_objs = mat_facts_crop
                crop_specs_nb = [
                    sp for sp in filtered_key_specs
                    if any(
                        re.search(rf"(?<!\w){re.escape(cs)}(?!\w)", norm_vi_key(str(sp.get("subject") or "")))
                        for cs in q_crop_surfs_nb if cs
                    )
                ]
                if crop_specs_nb:
                    filtered_key_specs = crop_specs_nb
            else:
                mat_facts_matched_objs = mat_facts_all
            mat_facts_matched = [format_fact_summary(f) for f in mat_facts_matched_objs]
            mat_facts_matched = [x for x in mat_facts_matched if x][:2]
            if mat_facts_matched:
                final_summary = [non_banned_legality_lead, *mat_facts_matched]
            elif final_summary and any(k in qn for k in ("trừ sâu", "phòng trừ", "dùng để trị", "trị bệnh", "diệt sâu")):
                final_summary = [non_banned_legality_lead, *final_summary]
            else:
                final_summary = [non_banned_legality_lead]
            final_answer_text = " ".join(final_summary)

        # Xử lý câu hỏi môi giới truyền bệnh dựa trực tiếp trên TRUYEN_BOI / CO_NGUON_GOC_TU (tránh kéo hướng dẫn thuốc lạc đề)
        # KHÔNG chiếm quyền khi người dùng đang hỏi về ký chủ phụ / ký chủ trung gian (CO_KY_CHU_PHU).
        is_pest_ask_tx = any(w in qn for w in ("thuốc", "phun", "xịt", "phòng trừ", "hoạt chất", "đặc trị"))
        is_secondary_host_q = any(w in qn for w in ("ký chủ phụ", "ky chu phu", "ký chủ trung gian", "ky chu trung gian"))
        is_var_resistance_level_q = bool(
            focus_var_keys
            and (
                "khang_sau_benh" in set(wanted_rec_traits)
                or bool({"pest_resistance", "quality_trait"} & q_aspects_live)
                or bool(re.search(r"\bcấp\s*mấy\b|\bcap\s*may\b|\bmức\s*(?:độ\s*)?(?:nhiễm|kháng|phản\s*ứng)\b", qn))
            )
        )
        pest_ents_tx = [e for e in entities if str(e.get("label") or "") == "SauBenh" and e.get("entity_key")]
        if (
            "vector_transmission" in q_intents_live
            and not is_secondary_host_q
            and not is_var_resistance_level_q
            and pest_ents_tx
            and not is_pest_ask_tx
            and not query_banned
            and hasattr(exp, "get_pest_transmission_info")
        ):
            tx_keys = [str(e["entity_key"]) for e in pest_ents_tx]
            tx_info = _call_with_neo4j_retry(lambda: exp.get_pest_transmission_info(tx_keys))
            from wikicrop_kg.graph.semantic_router import route_query_v7

            is_tx_primary = route_query_v7(effective_query or req.query, entities=entities).primary_intent == "vector_transmission"
            tx_ans = _format_pest_transmission_answer(effective_query or req.query, pest_ents_tx, tx_info) if is_tx_primary else ""
            if tx_ans:
                final_summary = [tx_ans]
                final_answer_text = tx_ans
                formatted_web["answer_points"] = [tx_ans]
                banned_warns = []
                tx_specs: list[dict[str, str]] = []
                seen_tx_subj: set[str] = set()
                vectors_of_tx = (tx_info or {}).get("vectors_of") or {}
                transmitted_by_tx = (tx_info or {}).get("transmitted_by") or {}
                causes_of_tx = (tx_info or {}).get("causes_of") or {}
                for pe in pest_ents_tx:
                    pk_t = str(pe.get("entity_key") or "")
                    pn_t = str(pe.get("ten") or pk_t).strip()
                    if not pk_t or pn_t in seen_tx_subj:
                        continue
                    seen_tx_subj.add(pn_t)
                    vs_t = [str(x) for x in (vectors_of_tx.get(pk_t) or []) if x]
                    ds_t = [str(x) for x in (transmitted_by_tx.get(pk_t) or []) if x]
                    cs_t = [str(x) for x in (causes_of_tx.get(pk_t) or []) if x]
                    if vs_t:
                        tx_specs.append({"subject": pn_t, "label": "Môi giới truyền bệnh", "value": ", ".join(vs_t)})
                    if ds_t:
                        tx_specs.append({"subject": pn_t, "label": "Truyền các bệnh", "value": ", ".join(ds_t)})
                    if cs_t:
                        tx_specs.append({"subject": pn_t, "label": "Tác nhân gây bệnh", "value": ", ".join(cs_t)})
                if tx_specs:
                    filtered_key_specs = tx_specs

        # Cảnh báo hóa chất tẩy rửa gia dụng (W06)
        household_warn = ""
        if has_household_non_ag_chemical(qn) and any(
            w in qn for w in ("phun", "tưới", "xịt", "rải", "bôi", "pha", "trị", "diệt", "phòng trừ", "lên cây", "cho cây")
        ):
            household_warn = (
                "Không nên dùng hóa chất tẩy rửa gia dụng hoặc dầu nhớt/nhiên liệu không dùng trong nông nghiệp "
                "(như thuốc tẩy Javel, nước rửa chén, bột giặt, dầu nhớt thải...) "
                "để phun hoặc tưới lên cây trồng vì có thể gây cháy lá, tổn thương mô thực vật, ô nhiễm đất/nước "
                "và không thuộc danh mục thuốc BVTV được phép sử dụng."
            )
            if household_warn not in " ".join(final_summary):
                final_summary = [household_warn, *final_summary]
                final_answer_text = " ".join(final_summary)
            # F-09: cap unrelated graph edges on household chemical misuse warnings
            if len(relationships) > 16:
                relationships = relationships[:16]

        # Kiểm tra tiền đề ghép hai loài khác họ thực vật không tương thích (W08)
        graft_reject_msg = ""
        if "graft_action" in q_intents_live and len(taxonomy_rows) >= 2:
            fam_entries: list[tuple[str, str]] = []
            seen_fam_subj: set[str] = set()
            for tr in taxonomy_rows:
                sn_tr = str(tr.get("subject_name") or tr.get("crop_name") or "").strip()
                sn_k = norm_vi_key(sn_tr)
                if not sn_tr or sn_k in seen_fam_subj:
                    continue
                ho_taxa = [
                    str(tk.get("ten") or "").strip()
                    for tk in (tr.get("taxa") or [])
                    if norm_vi_key(str(tk.get("rank") or "")) == "ho" and str(tk.get("ten") or "").strip()
                ]
                if ho_taxa:
                    seen_fam_subj.add(sn_k)
                    fam_entries.append((sn_tr, ho_taxa[0]))
            if len(fam_entries) >= 2:
                def _q_pos(item: tuple[str, str]) -> int:
                    m_p = re.search(rf"(?<!\w){re.escape(norm_vi_key(item[0]))}(?!\w)", qn)
                    return m_p.start() if m_p else 9999
                fam_entries.sort(key=_q_pos)
                (na, fa), (nb, fb) = fam_entries[0], fam_entries[1]
                pair_names = {norm_vi_key(na), norm_vi_key(nb)}
                has_pair_graft_edge = any(
                    str(r.get("rel_type") or "") == "LAM_GOC_GHEP_CHO"
                    and {norm_vi_key(str(r.get("src_name") or "")), norm_vi_key(str(r.get("dst_name") or ""))} == pair_names
                    for r in relationships
                )
                if not has_pair_graft_edge and norm_vi_key(fa) != norm_vi_key(fb):
                    graft_reject_msg = (
                        f"Không thể ghép {na} (họ {fa}) lên gốc {nb} (họ {fb}) vì hai loài khác họ thực vật, "
                        "không tương thích về cấu trúc mô dẫn và sinh lý ghép cây "
                        "(trong WikiCrop cũng không ghi nhận quan hệ gốc ghép giữa hai loài này)."
                    )
                    final_summary = [graft_reject_msg]
                    final_answer_text = graft_reject_msg
                    filtered_key_specs = [
                        {"subject": na, "label": "Họ thực vật", "value": fa},
                        {"subject": nb, "label": "Họ thực vật", "value": fb},
                    ]
                    formatted_web["answer_points"] = [graft_reject_msg]
                    # F-09: keep only taxonomy/graft edges touching the compared pair (<= 12)
                    relationships = [
                        r for r in relationships
                        if str(r.get("rel_type") or "") in {"THUOC_PHAN_LOAI", "LAM_GOC_GHEP_CHO"}
                        and (
                            norm_vi_key(str(r.get("src_name") or "")) in pair_names
                            or norm_vi_key(str(r.get("dst_name") or "")) in pair_names
                        )
                    ][:12]

        # Từ chối trung thực câu đố/câu không có bất kỳ thực thể miền nông học nào (W13)
        def _is_non_placeholder_domain_ent(e: dict[str, Any]) -> bool:
            lbl = str(e.get("label") or "")
            nm = norm_vi_key(str(e.get("ten") or ""))
            ek = str(e.get("entity_key") or "")
            if lbl == "SanPhamVatTu" and (nm == "đất" or ek == "sanphamvattu:dat"):
                return False
            return lbl in _DOMAIN_SUBJECT_LABELS

        has_domain_entity = any(_is_non_placeholder_domain_ent(e) for e in entities)
        _has_grounded_query_entity = bool(
            focus_var_keys
            or crop_only_keys
            or focus_pest_keys
            or focus_mat_keys
            or focus_info.get("exact_groups")
            or focus_info.get("exact_others")
            or any(_is_non_placeholder_domain_ent(e) for e in mentioned_entities)
        )
        _is_explicit_corpus_overview = bool(
            req.mode == "global"
            or ga_ctx is not None
            or crop_groups
            or (ga_pre is not None and ga_pre.kind not in {"none", "thematic_community"})
            or any(
                k in qn
                for k in (
                    "wikicrop",
                    "toàn kho",
                    "toàn hệ thống",
                    "trong hệ thống",
                    "các nhóm cây",
                    "nhóm cây trồng chính",
                    "tổng quan",
                    "tổng hợp",
                )
            )
        )
        is_impossible_riddle = len(re.findall(r"\bkhông\s+cần\b", qn)) >= 2
        only_env_placeholder_ent = bool(
            entities
            and all(not _is_non_placeholder_domain_ent(e) for e in entities)
        )
        _q_guide_toks = set(re.findall(r"[^\W\d_]{2,}", norm_vi_key(effective_query or req.query)))
        _has_grounded_non_crop_guide_fact = bool(
            safe_facts
            and any(
                str(f.get("fact_type") or "") == "BuocCanhTac"
                and not str(f.get("subject_key") or "").strip()
                and len(_q_guide_toks & set(re.findall(r"[^\W\d_]{2,}", norm_vi_key(str(f.get("summary") or ""))))) >= 3
                for f in safe_facts
            )
        )
        _missing_entity_global_dump = (
            resolved_mode == "global"
            and not _has_grounded_query_entity
            and not _is_explicit_corpus_overview
            and not _has_any_inv_result
            and not crop_varieties_overview
            and not query_banned
            and not household_warn
            and not graft_reject_msg
        )
        if _missing_entity_global_dump or (
            not has_domain_entity
            and resolved_mode != "global"
            and ga_ctx is None
            and not group_members
            and not taxon_members
            and not location_members
            and not author_members
            and not env_members
            and not use_members
            and not symptom_members
            and not crop_groups
            and not crop_varieties_overview
            and not query_banned
            and not _has_grounded_non_crop_guide_fact
            and (is_impossible_riddle or only_env_placeholder_ent)
        ):
            no_ent_msg = (
                "Kho tri thức nông học WikiCrop hiện chưa có dữ liệu về loài cây trồng, giống cây hoặc sâu bệnh cụ thể "
                "trong câu hỏi này; vui lòng kiểm tra lại tên gọi hoặc hỏi về các cây trồng có trong hệ thống."
                if _missing_entity_global_dump
                else (
                    "Kho tri thức nông học WikiCrop không tìm thấy loài cây trồng, giống cây hoặc sâu bệnh cụ thể nào "
                    "khớp với câu hỏi này; vui lòng nêu rõ tên cây trồng hoặc chủ đề nông học cần tra cứu."
                )
            )
            return {
                "query": req.query,
                "normalized_query": effective_query,
                "mode_used": res.get("mode_used", planned_mode),
                "planned_mode": planned_mode,
                "scope_tier": scope_tier,
                "status": ResponseStatus.NOT_FOUND.value,
                "use_local_ai": use_ai,
                "slm_used": planner_used_slm,
                "slm_accepted": False,
                "slm_fallback_reason": "no_domain_entity",
                "answer": no_ent_msg,
                "summary_paragraphs": [no_ent_msg],
                "key_specs": [],
                "answer_points": [no_ent_msg],
                "refused": True,
                "citations": [],
                "source_excerpts": [],
                "total_excerpts": 0,
                "effective_top_k": retrieval_top_k,
                "entities": [],
                "primary_entity_key": "",
                "graph_mode": "empty",
                "facts": [],
                "relationships": [],
                "communities": [],
                "entities_used": [],
                "communities_used": [],
            }

        # Sync final_answer_text with final_summary whenever final_summary was produced/updated
        # or when raw Neo4j relation names / raw InfoCropPlant / pipe-table dumps leaked into the engine draft.
        _raw_dump_in_answer = bool(
            re.search(
                r"\b[A-Z]{2,}_[A-Z_]{2,}\b|Giới\s+Plantae\s*;\s*Bộ\s+|\bSTT\s*:\s*\d+\s*\||\s\|\s",
                final_answer_text or "",
            )
        )
        if final_summary and (
            rec_mode_active
            or ga_ctx is not None
            or bool(taxon_members)
            or bool(group_members)
            or bool(location_members)
            or bool(author_members)
            or bool(env_members)
            or bool(use_members)
            or bool(nutrient_members)
            or bool(symptom_members)
            or bool(concept_members)
            or bool(crop_groups)
            or bool(crop_varieties_overview)
            or rw_accepted
            or not final_answer_text
            or final_summary != det_summary
            or _raw_dump_in_answer
        ):
            final_answer_text = " ".join(final_summary)
        if (banned_legal_q or (not banned_warns and re.search(r"cảnh\s+báo\s+pháp\s+lý", answer_text or "", re.IGNORECASE))) and final_summary:
            final_answer_text = " ".join(final_summary)
        elif direct_banned_warns and not any(dw in final_answer_text for dw in direct_banned_warns):
            final_answer_text = " ".join([*direct_banned_warns, final_answer_text]).strip()
        final_answer_points = list(formatted_web["answer_points"])
        if household_warn and household_warn not in final_answer_points:
            final_answer_points = [household_warn, *final_answer_points]
        if non_banned_legality_lead and not query_banned and non_banned_legality_lead not in final_answer_points:
            final_answer_points = [non_banned_legality_lead, *final_answer_points]
        if not banned_warns:
            final_answer_points = [
                pt for pt in final_answer_points
                if not re.search(r"cảnh\s+báo\s+pháp\s+lý", str(pt or ""), re.IGNORECASE)
            ]

        final_summary = [
            str(p).strip() for p in final_summary
            if str(p or "").strip() and re.search(r"[A-Za-zÀ-ỹĐđ0-9]", str(p))
        ]

        # v7 fail-closed coverage classification for single-target plant queries (mention_only / stub_empty)
        resp_status = ResponseStatus.ANSWERED.value
        _target_ent_pre = (
            next((e for e in entities if str(e.get("entity_key") or "") == primary_entity_key), None)
            if primary_entity_key
            else None
        )
        _target_cov_pre = str((_target_ent_pre or {}).get("coverage_status") or "").strip()
        _code_match_ents = [
            *entities,
            *(
                {"label": "GiongCay", "ten": str(f.get("subject_name") or ""), "cach_goi": []}
                for f in safe_facts
                if str(f.get("subject_name") or "").strip()
            ),
        ]
        if (
            _has_unmatched_cultivar_code(effective_query or req.query, _code_match_ents)
            and not is_comparison_q
            and not banned_legal_q
            and not non_banned_legality_lead
            and not household_warn
            and not graft_reject_msg
            and resolved_mode != "global"
        ):
            missing_code_msg = (
                "Trong WikiCrop hiện chưa tìm thấy hồ sơ giống cây khớp chính xác với mã giống bạn hỏi."
            )
            return {
                "query": req.query,
                "normalized_query": effective_query,
                "mode_used": res.get("mode_used", planned_mode),
                "planned_mode": planned_mode,
                "scope_tier": scope_tier,
                "status": ResponseStatus.NOT_FOUND.value,
                "use_local_ai": use_ai,
                "slm_used": False,
                "slm_accepted": False,
                "slm_fallback_reason": "disabled_by_user" if not use_ai else "unmatched_cultivar_code",
                "answer": missing_code_msg,
                "summary_paragraphs": [missing_code_msg],
                "key_specs": [],
                "answer_points": [missing_code_msg],
                "refused": True,
                "citations": [],
                "source_excerpts": [],
                "total_excerpts": 0,
                "effective_top_k": retrieval_top_k,
                "entities": [],
                "primary_entity_key": "",
                "graph_mode": "empty",
                "facts": [],
                "relationships": [],
                "communities": [],
                "entities_used": [],
                "communities_used": [],
            }
        is_explicit_stub_single_target = (
            len(primary_focus_keys) == 1
            and _target_cov_pre in {"mention_only", "stub_empty"}
            and resolved_mode != "global"
            and ga_ctx is None
            and not group_members
            and not taxon_members
            and not crop_groups
            and not banned_legal_q
            and not non_banned_legality_lead
            and not household_warn
            and not graft_reject_msg
        )
        is_single_plant_target = (
            is_explicit_stub_single_target
            or (
                len(primary_focus_keys) == 1
                and not is_comparison_q
                and not is_relational_cross_q
                and not is_variety_list_q
                and ga_ctx is None
                and not group_members
                and not taxon_members
                and not crop_groups
                and not crop_varieties_overview
                and not banned_legal_q
                and not non_banned_legality_lead
                and not household_warn
                and not graft_reject_msg
                and resolved_mode != "global"
            )
        )
        if is_single_plant_target and primary_entity_key:
            target_ent = next((e for e in entities if str(e.get("entity_key") or "") == primary_entity_key), None)
            target_lbl = str((target_ent or {}).get("label") or "")
            target_name = str((target_ent or {}).get("ten") or primary_entity_key).strip()
            if target_lbl in {"CayTrong", "GiongCay", "PhanNhomGiong"}:
                scoped_facts_only = filter_facts_by_plant_scope(effective_query, safe_facts, entities, relationships)
                raw_ctx_rels = ctx.get("relationships") or []
                direct_rels_only = [
                    r for r in relationships
                    if str(r.get("src_key") or "") == primary_entity_key
                    or str(r.get("dst_key") or "") == primary_entity_key
                ]
                if not direct_rels_only:
                    direct_rels_only = [
                        r for r in raw_ctx_rels
                        if not r.get("inferred_page_context")
                        and not r.get("source_quarantined")
                        and (
                            str(r.get("src_key") or "") == primary_entity_key
                            or str(r.get("dst_key") or "") == primary_entity_key
                        )
                    ]
                if not scoped_facts_only:
                    target_norm_mo = norm_vi_key(target_name)
                    cov_status_mo = str((target_ent or {}).get("coverage_status") or "").strip()
                    non_mainpage_excerpts = [
                        ex for ex in excerpts
                        if norm_vi_key(str(ex.get("page_title") or "")) not in {"main page", "trang chính", "trang chủ"}
                        and target_norm_mo
                        and re.search(
                            rf"(?<!\w){re.escape(target_norm_mo)}(?!\w)",
                            norm_vi_key(f"{ex.get('page_title') or ''} {ex.get('full_text') or ''} {ex.get('clean_text') or ''} {' '.join(ex.get('quotes') or [])}"),
                        )
                    ]
                    if cov_status_mo in {"mention_only", "stub_empty"} or not non_mainpage_excerpts:
                        if direct_rels_only:
                            from wikicrop_kg.local_ai.vi_input_norm import load_vi_normalization_lexicon

                            rel_vi_map_mo = load_vi_normalization_lexicon().get("relation_labels_vi") or {}
                            rel_parts_mo: list[str] = []
                            seen_mo: set[str] = set()
                            for r_mo in direct_rels_only:
                                rt_mo = str(r_mo.get("rel_type") or "")
                                rt_label_mo = str(rel_vi_map_mo.get(rt_mo) or "").strip() or rt_mo.lower().replace("_", " ")
                                if str(r_mo.get("src_key") or "") == primary_entity_key:
                                    other_nm = str(r_mo.get("dst_name") or "").strip()
                                    phrase_mo = f"thuộc nhóm {other_nm}" if rt_mo == "THUOC_NHOM" else f"{rt_label_mo} {other_nm}"
                                else:
                                    other_nm = str(r_mo.get("src_name") or "").strip()
                                    phrase_mo = f"liên kết từ {other_nm} ({rt_label_mo})"
                                if other_nm and phrase_mo not in seen_mo:
                                    seen_mo.add(phrase_mo)
                                    rel_parts_mo.append(phrase_mo)
                            rel_summary = ", ".join(rel_parts_mo[:6])
                            mo_msg = (
                                f"Trong WikiCrop hiện chưa có trang hồ sơ chi tiết hoặc dữ kiện kỹ thuật trực tiếp cho {target_name}. "
                                f"Dữ liệu đã xác minh trên đồ thị chỉ ghi nhận quan hệ trực tiếp: {rel_summary}."
                            )
                            return {
                                "query": req.query,
                                "normalized_query": effective_query,
                                "mode_used": res.get("mode_used", planned_mode),
                                "planned_mode": planned_mode,
                                "scope_tier": scope_tier,
                                "status": ResponseStatus.MENTION_ONLY.value,
                                "use_local_ai": use_ai,
                                "slm_used": False,
                                "slm_accepted": False,
                                "slm_fallback_reason": "disabled_by_user" if not use_ai else "mention_only_no_facts",
                                "answer": mo_msg,
                                "summary_paragraphs": [mo_msg],
                                "key_specs": [],
                                "answer_points": [mo_msg],
                                "refused": False,
                                "citations": [],
                                "source_excerpts": non_mainpage_excerpts,
                                "total_excerpts": len(non_mainpage_excerpts),
                                "effective_top_k": retrieval_top_k,
                                "entities": [target_ent] if target_ent else entities[:1],
                                "primary_entity_key": primary_entity_key,
                                "graph_mode": "entity_focus",
                                "facts": [],
                                "relationships": direct_rels_only,
                                "communities": [],
                                "entities_used": [target_name],
                                "communities_used": [],
                            }
                        stub_msg = (
                            f"Trong WikiCrop hiện chưa có dữ liệu chi tiết hoặc quan hệ trực tiếp đã xác minh cho {target_name}."
                        )
                        return {
                            "query": req.query,
                            "normalized_query": effective_query,
                            "mode_used": res.get("mode_used", planned_mode),
                            "planned_mode": planned_mode,
                            "scope_tier": scope_tier,
                            "status": ResponseStatus.STUB_EMPTY.value,
                            "use_local_ai": use_ai,
                            "slm_used": False,
                            "slm_accepted": False,
                            "slm_fallback_reason": "disabled_by_user" if not use_ai else "stub_empty",
                            "answer": stub_msg,
                            "summary_paragraphs": [stub_msg],
                            "key_specs": [],
                            "answer_points": [stub_msg],
                            "refused": True,
                            "citations": [],
                            "source_excerpts": [],
                            "total_excerpts": 0,
                            "effective_top_k": retrieval_top_k,
                            "entities": [target_ent] if target_ent else [],
                            "primary_entity_key": primary_entity_key,
                            "graph_mode": "empty",
                            "facts": [],
                            "relationships": [],
                            "communities": [],
                            "entities_used": [],
                            "communities_used": [],
                        }
        if not final_summary and not filtered_key_specs:
            resp_status = ResponseStatus.NOT_FOUND.value
        elif not formatted_facts and not ga_ctx and not _has_any_inv_result and not crop_groups and not crop_varieties_overview and not banned_legal_q and not non_banned_legality_lead:
            resp_status = ResponseStatus.PARTIAL.value

        raw_citations = list(res.get("citations") or [])
        excerpt_uid_set = {str(ex.get("unit_id") or "").strip() for ex in excerpts if ex.get("unit_id")}
        kept_raw_cites = [
            c for c in raw_citations
            if isinstance(c, dict)
            and str(c.get("source_id") or c.get("unit_id") or c.get("chunk_id") or "").strip() in excerpt_uid_set
        ]
        if (
            inv_excerpts_used
            or overview_crop_keys
            or bool(cv_ev_proxies)
            or rec_mode_active
            or bool(mat_fact_proxies)
            or (excerpts and not kept_raw_cites)
        ):
            out_citations = [
                {
                    "source_id": str(ex.get("unit_id") or ""),
                    "page_title": str(ex.get("page_title") or ""),
                    "quote": str(((ex.get("quotes") or [""])[0]) or ""),
                }
                for ex in excerpts[:6]
                if ex.get("unit_id")
            ]
        else:
            out_citations = kept_raw_cites

        return {
            "query": req.query,
            "normalized_query": effective_query,
            "mode_used": res.get("mode_used", planned_mode),
            "planned_mode": planned_mode,
            "scope_tier": scope_tier,
            "status": resp_status,
            "use_local_ai": use_ai,
            "slm_used": planner_used_slm or rw_used,
            "slm_accepted": rw_accepted,
            "slm_fallback_reason": rw_reason,
            "answer": final_answer_text,
            "summary_paragraphs": final_summary,
            "key_specs": filtered_key_specs,
            "answer_points": final_answer_points,
            "refused": False,
            "citations": out_citations,
            "source_excerpts": excerpts,
            "total_excerpts": len(excerpts),
            "effective_top_k": retrieval_top_k,
            "entities": entities,
            "primary_entity_key": primary_entity_key,
            "graph_mode": graph_mode,
            "facts": formatted_facts,
            "relationships": relationships,
            "communities": communities,
            "entities_used": res.get("entities_used") or [],
            "communities_used": res.get("communities_used") or [],
        }

    @app.get("/api/document/passage/{unit_id:path}")
    def api_document_passage(unit_id: str) -> dict[str, Any]:
        exp: Neo4jExplorer = app.state.explorer
        try:
            doc = _call_with_neo4j_retry(lambda: exp.get_document_passage(unit_id))
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Lỗi đọc đoạn văn từ Neo4j: {exc}") from exc
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy đoạn văn gốc `{unit_id}`.")
        return doc

    @app.get("/api/explore/search")
    def api_explore_search(
        q: str = Query(..., min_length=1, max_length=200),
        limit: int = Query(default=12, ge=1, le=30),
    ) -> dict[str, Any]:
        exp: Neo4jExplorer = app.state.explorer
        try:
            items = _call_with_neo4j_retry(lambda: exp.search_entities(q, limit=limit))
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Lỗi tìm kiếm thực thể Neo4j: {exc}") from exc
        return {"query": q, "items": items}

    @app.get("/api/explore/entity/{entity_key:path}")
    def api_explore_entity(entity_key: str) -> dict[str, Any]:
        exp: Neo4jExplorer = app.state.explorer
        try:
            detail = _call_with_neo4j_retry(lambda: exp.get_entity_detail(entity_key))
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Lỗi truy vấn thực thể Neo4j: {exc}") from exc
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy thực thể `{entity_key}`.")
        return detail

    return app
