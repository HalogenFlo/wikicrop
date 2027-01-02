"""Ứng dụng FastAPI cho Web Hỏi đáp & Dẫn chứng Tài liệu gốc WikiCrop trên Neo4j."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import unicodedata
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from starlette.responses import Response
from starlette.types import Scope

import wikicrop_kg.graph.entity_linker_v712 as _entity_linker_mod
import wikicrop_kg.graph.semantic_router as _semantic_router_mod
import wikicrop_kg.verify.pesticide_safety_gate as _psg_mod
from wikicrop_kg.config import settings
from wikicrop_kg.core.contracts_v7 import ResponseStatus
from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.entity_linker_v712 import (
    fold_text,
    fuzzy_match_single_word_entity,
    is_chemical_legality_query,
    match_flexible_alnum_code,
    match_unaccented_window,
    post_filter_linked_entities,
)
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
from wikicrop_kg.graph.soil_amendment import (
    SOIL_CONDITION_CUES,
    build_soil_amendment_answer,
    extract_material_search_patterns,
    has_soil_amendment_intent,
    is_soil_amendment_query,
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
from wikicrop_kg.local_ai.gguf_runner import resolve_premise_specialist_config
from wikicrop_kg.local_ai.planner import build_entity_accent_map
from wikicrop_kg.local_ai.rewriter import ShortSummaryPolisher
from wikicrop_kg.local_ai.vi_input_norm import load_vi_normalization_lexicon, normalize_vietnamese_input
from wikicrop_kg.verify.pesticide_safety_gate import (
    detect_banned_bvtv_materials,
    detect_non_banned_bvtv_actives,
    detect_non_pesticide_pest_treatment_warning,
    detect_permitted_bvtv_variants,
    format_banned_bvtv_warning,
    format_bvtv_legality_lead,
    format_permitted_bvtv_legality_lead,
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
from wikicrop_kg.web.bvtv_compliance import (
    apply_bvtv_output_compliance,
    detect_foreign_jurisdiction_legality,
    sanitize_facts_for_query,
)
from wikicrop_kg.web.concept_qa import (
    classify_unanchored_agronomic_query,
    detect_environment_polarity,
    execute_unanchored_agronomic_query,
    is_banned_bvtv_catalog_query,
    load_agronomic_concepts,
)
from wikicrop_kg.web.graph_budget import _cap_open_profile_hub_edges
from wikicrop_kg.web.job_store import _AskJobStore
from wikicrop_kg.web.neo4j_explorer import (
    _NEO4J_SAFE_ERRORS,
    Neo4jExplorer,
    format_fact_summary,
)
from wikicrop_kg.web.v711_ai_orchestrator import V711AIOrchestrator
from wikicrop_kg.web.v711_pipeline_fixes import (
    backfill_single_cultivar_missing_specs,
    build_pure_active_composition_answer,
    build_regulatory_fallback_citation,
    build_symptom_only_summary,
    compute_shared_crop_management_intersection,
    extract_cultivation_step_facts,
    filter_conflicting_region_facts,
    filter_unasked_postharvest_facts,
    format_dual_stress_varieties_summary,
    is_protected_caveat_paragraph,
    is_symptom_only_query,
    normalize_salinity_and_numeric_bound,
)
from wikicrop_kg.web.wiki_links import _attach_wiki_links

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


@lru_cache(maxsize=1)
def _load_local_dedicated_page_map() -> dict[str, int]:
    """Đọc nhẹ ánh xạ entity_key -> dedicated_page_id từ index cục bộ (fallback khi không có Neo4j)."""
    out: dict[str, int] = {}
    for dname in ("graphrag_index_v60", "graphrag_index_v57", "graphrag_index_v56"):
        ep = settings.data_dir / dname / "entities.jsonl"
        if not ep.is_file():
            continue
        try:
            with ep.open(encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    ek = str(obj.get("entity_key") or "").strip()
                    pid = obj.get("dedicated_page_id")
                    if ek and isinstance(pid, int) and pid > 0:
                        out[ek] = pid
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            logging.getLogger(__name__).warning(
                "Không thể đọc tệp dedicated_page_id cục bộ %s: %s", ep, exc
            )
        if out:
            break
    return out


_SENT_ABBREV_RE = re.compile(
    r"(?:^|[\s(\[\"'/;,-])(?:TS|PGS|GS|ThS|KS|TP|Tp|TT|Q|P|H|No|Fig|(?i:et\s+al|sp|spp|var|subsp|cv))\.$"
)
_LIST_MARKER_RE = re.compile(r"^\d{1,2}\.$")


def _split_sentences_depth_aware(text: str) -> list[str]:
    parts: list[str] = []
    start = 0
    depth = 0
    for idx, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        elif char in ".!?" and depth == 0 and idx + 1 < len(text) and text[idx + 1].isspace():
            if char == ".":
                prefix = text[: idx + 1]
                line_seg = text[start : idx + 1].rsplit("\n", 1)[-1].strip()
                if _SENT_ABBREV_RE.search(prefix) or _LIST_MARKER_RE.fullmatch(line_seg):
                    continue
            part = text[start : idx + 1].strip()
            if part:
                parts.append(part)
            start = idx + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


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


def _sanitize_safe_facts_for_general_query(
    facts: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """F-03: For non-legality queries, suppress banned HuongDanDacTri and scrub banned subclauses in BuocCanhTac."""
    return sanitize_facts_for_query(facts)


def _try_scale_definition_answer(query: str) -> tuple[str, list[dict[str, str]]] | None:
    """Q15: Answer definitional/grading questions directly from data/ontology/agronomic_scales.json."""
    from wikicrop_kg.web.scale_explainer import match_scale_for_trait

    qn = norm_vi_key(query or "")
    if not any(kw in qn for kw in ("ý nghĩa", "phân cấp", "thang điểm", "thang đo", "được đánh giá thế nào", "là gì", "nghĩa là gì")):
        return None
    if (
        any(kw in qn for kw in ("phòng trừ", "cùng bị", "dùng chung", "cả hai"))
        and not any(kw in qn for kw in ("thang đo", "thang điểm", "phân cấp", "ý nghĩa"))
    ):
        return None
    sc = match_scale_for_trait(query, "")
    if not sc:
        return None
    sc_name = str(sc.get("name_vi") or sc.get("title") or sc.get("scale_id") or "").strip()
    sc_id = str(sc.get("scale_id") or "").strip()
    sc_desc = str(sc.get("description_vi") or sc.get("meaning_vi") or "").strip()
    levels = sc.get("levels") or []
    parts: list[str] = []
    if sc_desc:
        parts.append(f"Theo thang đo nông học {sc_name} ({sc_id}): {sc_desc}")
    else:
        parts.append(f"Trong WikiCrop, chỉ tiêu {sc_name} được phân cấp theo thang đo {sc_id}.")
    specs: list[dict[str, str]] = []
    lv_txts: list[str] = []
    for lv in levels[:10]:
        if not isinstance(lv, dict):
            continue
        mn = lv.get("min")
        mx = lv.get("max")
        lbl = str(lv.get("label_vi") or lv.get("plain_vi") or "").strip()
        rng = f"{mn}–{mx}" if mn is not None and mx is not None and mn != mx else (f"{mn}" if mn is not None else "")
        unit_lv = str(sc.get("unit") or lv.get("unit") or "").strip()
        rng_disp = f"{rng} {unit_lv}".strip() if rng else ""
        if lbl:
            lv_txts.append(f"{rng_disp}: {lbl}" if rng_disp else lbl)
            specs.append({"subject": sc_name, "label": f"Mức {rng_disp}" if rng_disp else "Phân cấp", "value": lbl})
    if lv_txts:
        parts.append("Phân cấp tham chiếu: " + "; ".join(lv_txts) + ".")
    return " ".join(parts), specs


def _build_code_collision_lead(
    query: str,
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    *,
    explorer: Any = None,
    local_index: Any = None,
) -> str:
    """Q09: Disambiguate bare cultivar code queries (e.g. 'L18') matching multiple varieties across distinct crops."""
    qn = norm_vi_key(query or "")
    codes = [c for c in re.findall(r"\b[a-z]{1,4}\d{1,4}\b", qn) if any(ch.isdigit() for ch in c) and any(ch.isalpha() for ch in c)]
    if not codes:
        return ""
    has_explicit_crop = any(
        str(e.get("label") or "") == "CayTrong"
        and len(norm_vi_key(str(e.get("ten") or ""))) >= 2
        and re.search(rf"(?<!\w){re.escape(norm_vi_key(str(e.get('ten') or '')))}(?!\w)", qn)
        for e in (entities or ())
    )
    parent_by_var: dict[str, str] = {}
    for r in relationships or ():
        if str(r.get("rel_type") or "") == "BAO_GOM":
            dst_k = str(r.get("dst_key") or "")
            src_n = str(r.get("src_name") or "").strip()
            if dst_k.startswith("giongcay:") and src_n:
                parent_by_var[dst_k] = src_n
    pool: list[dict[str, Any]] = list(entities or ())
    seen_ek = {str(e.get("entity_key") or "") for e in pool if e.get("entity_key")}
    if not has_explicit_crop:
        for code in codes:
            if explorer is not None and hasattr(explorer, "search_entities"):
                try:
                    hits = _call_with_neo4j_retry(lambda _c=code: explorer.search_entities(_c, limit=12)) or []
                    for h in hits:
                        hek = str(h.get("entity_key") or "").strip()
                        if hek and hek not in seen_ek:
                            seen_ek.add(hek)
                            pool.append(h)
                except (OSError, RuntimeError, ValueError, TypeError):
                    pass
            if local_index is not None:
                for le in getattr(local_index, "entities", None) or ():
                    if str(le.get("sub_label") or le.get("label") or "") != "GiongCay":
                        continue
                    l_ten = str(le.get("ten") or "")
                    if re.search(rf"(?<!\w){re.escape(code)}(?!\w)", norm_vi_key(l_ten)):
                        lek = str(le.get("entity_key") or "").strip()
                        if lek and lek not in seen_ek:
                            seen_ek.add(lek)
                            pool.append({**le, "label": "GiongCay", "ten": l_ten})
    for code in codes:
        raw_matches: list[tuple[str, str]] = []
        seen_nm: set[str] = set()
        for e in pool:
            if str(e.get("label") or "") != "GiongCay":
                continue
            ten = str(e.get("ten") or "").strip()
            ek = str(e.get("entity_key") or "")
            if not ten or ten.lower() in seen_nm:
                continue
            if re.search(rf"(?<!\w){re.escape(code)}(?!\w)", norm_vi_key(ten)):
                seen_nm.add(ten.lower())
                parent_nm = parent_by_var.get(ek, "")
                # Infer parent crop from prefix when relationship edge not fetched
                if not parent_nm and " " in ten:
                    pref_l = norm_vi_key(ten.split()[0])
                    if pref_l in {"lạc", "lac", "bông", "bong", "lúa", "lua", "ngô", "ngo", "đậu", "dau", "mía", "mia"}:
                        parent_nm = ten.split()[0]
                disp = f"{ten} (cây {parent_nm})" if (parent_nm and norm_vi_key(parent_nm) not in norm_vi_key(ten)) else ten
                raw_matches.append((norm_vi_key(parent_nm) if parent_nm else norm_vi_key(ten.split()[0]), disp))
        # Deduplicate short bare code entry ("L18 (cây Bông)") when richer name ("Bông vải L18") shares same crop
        by_group: dict[str, str] = {}
        for gk, disp in sorted(raw_matches, key=lambda x: -len(x[1])):
            if gk not in by_group:
                by_group[gk] = disp
        matches = list(by_group.values())
        if len(matches) >= 2:
            return f"Mã giống {code.upper()} trong WikiCrop xuất hiện ở nhiều giống/cây trồng khác nhau: {', '.join(matches)}. Vui lòng nêu kèm tên cây trồng để tra cứu chính xác một giống."
    return ""


def _is_unasked_postharvest_text(query: str, text: str) -> bool:
    """Q40: Filter unasked post-harvest/ripening/degreening facts (ethylen, cồn 95%, làm mất màu xanh, bảo quản)."""
    qn_ph = norm_vi_key(query or "")
    if any(
        k in qn_ph
        for k in (
            "bảo quản",
            "sau thu hoạch",
            "thu hoạch và bảo quản",
            "lưu trữ",
            "ethylen",
            "rấm",
            "dấm",
            "mất màu xanh",
        )
    ):
        return False
    tn_ph = norm_vi_key(text or "")
    return any(
        k in tn_ph
        for k in (
            "bảo quản",
            "sau thu hoạch",
            "lưu trữ",
            "ethylen",
            "cồn 95%",
            "con 95%",
            "làm mất màu xanh",
            "lam mat mau xanh",
        )
    )


def _trim_clean_clause(text: str, max_len: int | None = None, *, min_boundary: int = 0) -> str:
    """Trim text cleanly at sentence/clause boundary (`.` or `;`) and drop dangling unclosed parentheses."""
    s = str(text or "").strip()
    if not s:
        return ""
    was_cut = False
    if max_len is not None and len(s) > max_len:
        s = s[:max_len]
        was_cut = True

    def _drop_unclosed_parens(val: str) -> str:
        stack: list[int] = []
        for idx, ch in enumerate(val):
            if ch == "(":
                stack.append(idx)
            elif ch == ")" and stack:
                stack.pop()
        if stack:
            val = val[: stack[0]].rstrip(" ,;:-—")
        return val

    if was_cut:
        # Prefer `. ` then `; ` outside parentheses; fall back to `, ` only when no `. ` or `; ` is usable.
        depth = 0
        best_dot_semi = -1
        best_comma = -1
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif depth == 0 and i >= min_boundary:
                if ch in ".;" and i + 1 < len(s) and s[i + 1] == " ":
                    best_dot_semi = i
                elif ch == "," and i + 1 < len(s) and s[i + 1] == " ":
                    best_comma = i
        boundary = best_dot_semi if best_dot_semi >= min_boundary else best_comma
        if boundary < min_boundary:
            dot_semi_any = max(s.rfind(". "), s.rfind("; "))
            boundary = dot_semi_any if dot_semi_any >= min_boundary else s.rfind(", ")
        if boundary >= min_boundary:
            s = s[:boundary].rstrip(" ,;:-—")
            s = _drop_unclosed_parens(s)
            if s and s[-1] not in ".!?":
                s += "."
            return s
        s = _drop_unclosed_parens(s)
        if s and s[-1] not in ".!?":
            s = s.rstrip(" ,;:-—") + "."
        return s

    cleaned = _drop_unclosed_parens(s)
    if cleaned != s:
        dot_semi = max(cleaned.rfind(". "), cleaned.rfind("; "))
        if dot_semi >= min_boundary and len(cleaned) - dot_semi > 40:
            cleaned = cleaned[:dot_semi].rstrip(" ,;:-—")
        if cleaned and cleaned[-1] not in ".!?":
            cleaned += "."
    return cleaned


def _build_multi_aspect_balanced_summary(
    query: str,
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    taxonomy_rows: list[dict[str, Any]],
    safe_facts: list[dict[str, Any]],
    excerpts: list[dict[str, Any]],
) -> list[str] | None:
    """Q37-Q40: Budget-balanced slot synthesis preventing winner-take-all aspect starvation."""
    qn = norm_vi_key(query or "")
    has_tax = any(k in qn for k in ("nhóm cây", "thuộc nhóm", "xếp vào nhóm", "họ thực vật", "thuộc họ"))
    has_origin = any(k in qn for k in ("nguồn gốc", "chọn tạo", "tác giả", "lai tạo"))
    has_growth = any(k in qn for k in ("thời gian sinh trưởng", "tgst", "năng suất", "hạt gạo", "chất lượng", "mùi thơm", "độ dẻo"))
    has_soil = any(k in qn for k in ("đất", "khí hậu", "nhiệt độ", "ph ", "ph=", "thoát nước"))
    has_cult = any(k in qn for k in ("kỹ thuật trồng", "cách trồng", "gieo sạ", "bón phân", "chăm sóc", "trồng và"))
    has_pest = any(k in qn for k in ("phòng trị", "phòng trừ", "phòng bệnh", "sâu ", "bệnh ", "rệp sáp", "nhện đỏ", "chùn đọt", "vàng lá"))
    aspect_count = sum((has_tax, has_origin, has_growth, has_soil, has_cult, has_pest))
    if aspect_count < 3:
        return None
    # Bail out for mixed multi-intent queries (with >=2 varieties or products/actives).
    _ma_var_keys = {str(e.get("entity_key")) for e in entities if str(e.get("label") or "") == "GiongCay" and e.get("entity_key")}
    if len(_ma_var_keys) >= 2 or any(
        str(e.get("label") or "") in {"SanPhamVatTu", "HoatChatDuongChat"} for e in entities
    ):
        return None
    primary_plant = next(
        (e for e in entities if str(e.get("label") or "") in {"GiongCay", "CayTrong"}),
        None,
    )
    if primary_plant is None:
        return None
    scoped_facts = [
        f
        for f in filter_unasked_postharvest_facts(
            query,
            filter_conflicting_region_facts(
                query,
                [
                    {**f, "text": f.get("text") or f.get("summary") or ""}
                    for f in (safe_facts or ())
                    if isinstance(f, dict)
                ],
            ),
        )
        if not _is_unasked_postharvest_text(
            query,
            f"{f.get('text') or ''} {f.get('summary') or ''} {f.get('raw_value') or ''} {f.get('value') or ''}",
        )
    ]
    plant_name = str(primary_plant.get("ten") or "").strip()
    plant_key = str(primary_plant.get("entity_key") or "")
    req_regions = [
        norm_vi_key(str(e.get("ten") or ""))
        for e in entities
        if str(e.get("label") or "") == "DiaDanh" and e.get("ten")
    ]
    req_pests = [
        e for e in entities
        if str(e.get("label") or "") == "SauBenh" and e.get("ten")
    ]
    out_paras: list[str] = []

    # Slot 1: Taxonomy / Nhóm cây
    if has_tax:
        grp_names: list[str] = []
        for r in relationships or ():
            if str(r.get("rel_type") or "") in {"THUOC_NHOM", "BAO_GOM"}:
                sn = str(r.get("src_name") or "").strip()
                dn = str(r.get("dst_name") or "").strip()
                if str(r.get("src_key") or "") == plant_key and str(r.get("dst_key") or "").startswith("nhomcay:") and dn:
                    if dn not in grp_names:
                        grp_names.append(dn)
                elif (
                    str(r.get("dst_key") or "") == plant_key
                    and str(r.get("src_key") or "").startswith("nhomcay:")
                    and sn
                    and sn not in grp_names
                ):
                    grp_names.append(sn)
        fam_txt = ""
        for tr in taxonomy_rows or ():
            for gn in (tr.get("crop_groups") or tr.get("groups") or ()):
                gs = str(gn).strip()
                if gs and gs not in grp_names:
                    grp_names.append(gs)
            for tk in tr.get("taxa") or ():
                if fold_text(str(tk.get("rank") or "")).strip() in {"ho", "family"} and tk.get("ten"):
                    fam_txt = str(tk["ten"]).strip()
                    break
        if grp_names or fam_txt:
            seg = f"Nhóm cây & phân loại ({plant_name}): "
            bits = []
            if grp_names:
                bits.append(f"thuộc nhóm {', '.join(grp_names[:3])}")
            if fam_txt:
                bits.append(f"họ {fam_txt}")
            out_paras.append(seg + "; ".join(bits) + ".")

    # Slot 1b: Nguồn gốc & chọn tạo (M07)
    if has_origin:
        origin_bits: list[str] = []
        pn_norm_orig = norm_vi_key(plant_name)
        for r in relationships or ():
            rt_o = str(r.get("rel_type") or "")
            if rt_o not in {"DUOC_CHON_TAO_BOI", "CO_NGUON_GOC_TU", "LAI_TAO_TU"}:
                continue
            sk_o = str(r.get("src_key") or "")
            sn_o = norm_vi_key(str(r.get("src_name") or ""))
            dn_o = str(r.get("dst_name") or "").strip()
            if (sk_o == plant_key or (pn_norm_orig and sn_o == pn_norm_orig)) and dn_o:
                lbl_o = (
                    "chọn tạo bởi"
                    if rt_o == "DUOC_CHON_TAO_BOI"
                    else ("lai tạo từ" if rt_o == "LAI_TAO_TU" else "có nguồn gốc từ")
                )
                bit_o = f"{lbl_o} {dn_o}"
                if bit_o not in origin_bits:
                    origin_bits.append(bit_o)
        if not origin_bits:
            for ex in excerpts or ():
                tx_o = str(ex.get("clean_text") or ex.get("text") or " ".join(str(q) for q in (ex.get("quotes") or []) if q) or "").strip()
                if not tx_o:
                    continue
                for sent_o in re.split(r"(?<=[.!?])\s+", tx_o):
                    sn_l = norm_vi_key(sent_o)
                    if any(k in sn_l for k in ("nguồn gốc", "chọn tạo", "tác giả", "lai tạo")) and (
                        not pn_norm_orig or pn_norm_orig in sn_l or plant_name.split()[-1].lower() in sent_o.lower()
                    ):
                        clean_o = _trim_clean_clause(sent_o.strip()).rstrip(".")
                        if clean_o and clean_o not in origin_bits:
                            origin_bits.append(clean_o)
                        break
                if origin_bits:
                    break
        if origin_bits:
            out_paras.append(f"Nguồn gốc & chọn tạo ({plant_name}): " + "; ".join(origin_bits[:3]) + ".")

    # Slot 1c: Thời gian sinh trưởng, năng suất & chất lượng (M07)
    if has_growth:
        growth_bits: list[str] = []
        seen_gr: set[str] = set()
        pn_norm_gr = norm_vi_key(plant_name)
        for f in scoped_facts:
            if str(f.get("fact_type") or "") != "QuanSatTinhTrang":
                continue
            sk_g = str(f.get("subject_key") or "")
            sn_g = norm_vi_key(str(f.get("subject_name") or ""))
            if plant_key and sk_g and sk_g != plant_key and pn_norm_gr and pn_norm_gr not in sn_g:
                continue
            tr_g = str(f.get("trait_name") or "").strip()
            tr_gn = norm_vi_key(tr_g)
            val_g = str(f.get("raw_value") or f.get("summary") or "").strip()
            if not tr_g or not val_g:
                continue
            if any(
                k in tr_gn
                for k in (
                    "thời gian sinh trưởng",
                    "năng suất",
                    "chất lượng",
                    "hạt gạo",
                    "hạt",
                    "cơm",
                    "mùi thơm",
                    "độ dẻo",
                    "1.000 hạt",
                    "chiều dài",
                )
            ):
                unit_g = str(f.get("unit_raw") or "").strip()
                if unit_g and norm_vi_key(unit_g) not in norm_vi_key(val_g):
                    val_g = f"{val_g} {unit_g}".strip()
                item_g = f"{tr_g}: {val_g}"
                ik_g = norm_vi_key(item_g)
                if ik_g not in seen_gr:
                    seen_gr.add(ik_g)
                    growth_bits.append(item_g)
        if growth_bits:
            out_paras.append(f"Sinh trưởng, năng suất & chất lượng ({plant_name}): " + "; ".join(growth_bits[:6]) + ".")

    def _region_score(txt: str) -> int:
        if not req_regions:
            return 0
        tn = norm_vi_key(txt)
        return sum(1 for rg in req_regions if rg and rg in tn)

    # Slot 2: Đất & Khí hậu
    if has_soil:
        _soil_bad_kws = ("dịch quả", "nước ép", "phát dục", "vòng đời", "ấu trùng", "nhộng", "sâu ")
        soil_hits: list[tuple[int, str]] = []
        for f in scoped_facts:
            if str(f.get("fact_type") or "") != "QuanSatTinhTrang":
                continue
            tr_n = norm_vi_key(str(f.get("trait_name") or ""))
            if any(bk in tr_n for bk in _soil_bad_kws):
                continue
            val = str(f.get("raw_value") or f.get("summary") or "").strip()
            has_soil_cue = (
                bool(re.search(r"\bph\b", tr_n))
                or any(k in tr_n for k in ("đất", "khí hậu", "nhiệt độ", "mưa", "ẩm", "ánh sáng", "sinh thái", "thoát nước", "độ cao"))
            )
            if val and has_soil_cue:
                soil_hits.append((_region_score(f"{tr_n} {val}"), f"{f.get('trait_name')}: {val}"))
        soil_hits.sort(key=lambda x: -x[0])
        if soil_hits:
            uniq_s = list(dict.fromkeys(x[1] for x in soil_hits))[:3]
            out_paras.append(f"Đất & khí hậu ({plant_name}): " + "; ".join(uniq_s) + ".")
        else:
            env_rels = [
                str(r.get("dst_name") or "").strip()
                for r in (relationships or ())
                if str(r.get("rel_type") or "") in {"THICH_HOP_VOI", "CHIU_DUOC"}
                and str(r.get("dst_name") or "").strip()
                and not any(bk in norm_vi_key(str(r.get("dst_name") or "")) for bk in _soil_bad_kws)
            ]
            if env_rels:
                out_paras.append(f"Đất & khí hậu ({plant_name}): thích hợp/chịu được " + ", ".join(list(dict.fromkeys(env_rels))[:4]) + ".")
            else:
                for ex in excerpts or ():
                    txt = str(ex.get("clean_text") or ex.get("text") or " ".join(str(q) for q in (ex.get("quotes") or []) if q) or "").strip()
                    tn = norm_vi_key(txt)
                    if txt and (bool(re.search(r"\bph\b", tn)) or any(k in tn for k in ("đất", "khí hậu", "thoát nước", "nhiệt độ"))):
                        out_paras.append(f"Đất & khí hậu ({plant_name}): {_trim_clean_clause(txt)}")
                        break

    # Slot 3: Kỹ thuật trồng & chăm sóc (ưu tiên vùng sinh thái được hỏi)
    if has_cult:
        cult_hits: list[tuple[int, str]] = []
        _cult_step_facts = extract_cultivation_step_facts(
            [
                {**f, "predicate": f.get("predicate") or f.get("fact_type") or ""}
                for f in scoped_facts
            ],
            entity_keys=None,
        )
        for f in _cult_step_facts:
            sm = str(f.get("summary") or f.get("value") or f.get("text") or f.get("raw_value") or "").strip()
            if sm:
                if _is_unasked_postharvest_text(query, sm):
                    continue
                # Filter out opposite region if user explicitly requested ĐBSCL and fact mentions Đồng bằng sông Hồng
                sm_n = norm_vi_key(sm)
                if any("cửu long" in rg for rg in req_regions) and "sông hồng" in sm_n and "cửu long" not in sm_n:
                    continue
                cult_hits.append((_region_score(sm), sm))
        cult_hits.sort(key=lambda x: -x[0])
        if cult_hits:
            uniq_c = [
                c for c in list(dict.fromkeys(x[1] for x in cult_hits))
                if not _is_unasked_postharvest_text(query, c)
            ][:3]
            if uniq_c:
                out_paras.append(f"Kỹ thuật trồng & chăm sóc ({plant_name}): " + "; ".join(uniq_c) + ".")

    # Slot 4: Sâu bệnh cụ thể được hỏi
    if has_pest:
        pest_lines: list[str] = []
        missing_pests: list[str] = []
        if req_pests:
            for pe in req_pests[:3]:
                pn = str(pe.get("ten") or "").strip()
                p_norm = norm_vi_key(pn)
                matched_pf: list[str] = []
                for f in scoped_facts:
                    if str(f.get("fact_type") or "") != "HuongDanDacTri":
                        continue
                    blob = norm_vi_key(" ".join(str(x) for x in (f.get("target_pests") or [])) + " " + str(f.get("summary") or ""))
                    if p_norm and p_norm in blob:
                        fmt_p = format_fact_summary(f)
                        if fmt_p and fmt_p not in matched_pf:
                            matched_pf.append(fmt_p)
                if matched_pf:
                    pest_lines.append(f"{pn}: {matched_pf[0]}")
                else:
                    # Check vector transmission links (e.g. Rầy nâu truyền Vàng lùn / Lùn xoắn lá)
                    vec_names = [
                        str(r.get("dst_name") or "").strip()
                        for r in (relationships or ())
                        if str(r.get("rel_type") or "") == "TRUYEN_BOI"
                        and norm_vi_key(str(r.get("src_name") or "")) == p_norm
                        and str(r.get("dst_name") or "").strip()
                    ]
                    # Try excerpt fallback
                    ex_hit = ""
                    for ex in excerpts or ():
                        tx = str(ex.get("clean_text") or ex.get("text") or " ".join(str(q) for q in (ex.get("quotes") or []) if q) or "").strip()
                        if p_norm and p_norm in norm_vi_key(tx):
                            ex_hit = tx.rstrip()
                            break
                    if ex_hit:
                        pest_lines.append(f"{pn}: {_trim_clean_clause(ex_hit)}")
                    elif vec_names:
                        pest_lines.append(f"{pn}: truyền bởi môi giới {', '.join(list(dict.fromkeys(vec_names))[:3])} (cần kiểm soát môi giới truyền bệnh)")
                    else:
                        missing_pests.append(pn)
        else:
            # General resistance/susceptibility profile when no specific pest was named (M07)
            pn_norm_rp = norm_vi_key(plant_name)
            rel_res: list[str] = []
            for r in relationships or ():
                rt_r = str(r.get("rel_type") or "")
                if rt_r not in {"KHANG", "CHONG_CHIU", "NHIEM"}:
                    continue
                sk_r = str(r.get("src_key") or "")
                sn_r = norm_vi_key(str(r.get("src_name") or ""))
                dn_r = str(r.get("dst_name") or "").strip()
                if (sk_r == plant_key or (pn_norm_rp and sn_r == pn_norm_rp)) and dn_r:
                    lbl_r = "kháng" if rt_r == "KHANG" else ("chống chịu" if rt_r == "CHONG_CHIU" else "nhiễm")
                    item_r = f"{lbl_r} {dn_r}"
                    if item_r not in rel_res:
                        rel_res.append(item_r)
            if rel_res:
                pest_lines.append("Quan hệ ghi nhận: " + ", ".join(rel_res[:6]))
            for f in scoped_facts:
                if str(f.get("fact_type") or "") != "QuanSatTinhTrang":
                    continue
                tr_r = str(f.get("trait_name") or "").strip()
                tr_rn = norm_vi_key(tr_r)
                val_r = str(f.get("raw_value") or f.get("summary") or "").strip()
                if tr_r and val_r and any(k in tr_rn for k in ("kháng", "chống chịu", "nhiễm", "sâu bệnh", "đạo ôn", "rầy nâu", "bạc lá")):
                    item_rf = f"{tr_r}: {val_r}"
                    if item_rf not in pest_lines:
                        pest_lines.append(item_rf)
                if len(pest_lines) >= 5:
                    break
        if pest_lines:
            out_paras.append(f"Quản lý sâu bệnh ({plant_name}): " + " | ".join(pest_lines))
        if missing_pests:
            out_paras.append(f"Lưu ý phạm vi: Trong WikiCrop hiện chưa ghi nhận hướng dẫn phòng trị trực tiếp cho {', '.join(missing_pests)} trên {plant_name}.")

    return out_paras if len(out_paras) >= 2 else None


def _build_cross_crop_intersection_summary(
    query: str,
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    safe_facts: list[dict[str, Any]],
    *,
    material_rows: list[dict[str, Any]] | None = None,
) -> tuple[str, bool]:
    """Q41-Q43 (F-12): Explicit INTERSECT for shared pests/actives only when query asks shared/common aspects.

    Returns `(summary_text, replace_summary)` where `replace_summary=True` cleanly suppresses unrelated multi-crop dumps.
    """
    qn = norm_vi_key(query or "")
    crops = [e for e in entities if str(e.get("label") or "") == "CayTrong" and e.get("entity_key")]
    if len(crops) < 2:
        return "", False
    if not any(kw in qn for kw in ("cùng bị", "cùng hại", "dùng chung", "áp dụng chung", "giống nhau", "cả hai", "chung cho", "trừ sâu gì")):
        return "", False
    c1, c2 = crops[0], crops[1]
    k1, n1 = str(c1["entity_key"]), str(c1.get("ten") or "").strip()
    k2, n2 = str(c2["entity_key"]), str(c2.get("ten") or "").strip()
    mats = [e for e in entities if str(e.get("label") or "") in {"HoatChatDuongChat", "SanPhamVatTu"} and e.get("ten")]
    # Q43: 1 active across 2 crops -> report verified targets separately per crop (checks BOTH safe_facts & material_rows)
    if mats:
        mat_nm = str(mats[0]["ten"]).strip()
        mat_norm = norm_vi_key(mat_nm)
        per_crop: list[str] = []
        for ck, cn in ((k1, n1), (k2, n2)):
            cn_n = norm_vi_key(cn)
            t_pests: list[str] = []
            matched_subjs: list[str] = []

            def _subj_matches_crop(s_raw: str, s_key: str, _cn_n: str = cn_n, _ck: str = ck) -> bool:
                sn = norm_vi_key(s_raw)
                return bool(
                    s_key == _ck
                    or sn == _cn_n
                    or (sn and re.match(rf"^{re.escape(_cn_n)}\s+", sn))
                )

            for f in safe_facts or ():
                if str(f.get("fact_type") or "") != "HuongDanDacTri":
                    continue
                m_blob = norm_vi_key(" ".join(str(x) for x in (*(f.get("materials") or ()), *(f.get("active_ingredient_names") or ()))) + " " + str(f.get("summary") or ""))
                s_raw = str(f.get("subject_name") or "").strip()
                if mat_norm in m_blob and _subj_matches_crop(s_raw, str(f.get("subject_key") or "")):
                    if s_raw and s_raw not in matched_subjs:
                        matched_subjs.append(s_raw)
                    for tp in f.get("target_pests") or ():
                        if str(tp).strip() and str(tp).strip() not in t_pests:
                            t_pests.append(str(tp).strip())
            for mr in material_rows or ():
                s_raw = str(mr.get("subject_name") or "").strip()
                if not _subj_matches_crop(s_raw, str(mr.get("subject_key") or "")):
                    continue
                if s_raw and s_raw not in matched_subjs:
                    matched_subjs.append(s_raw)
                for tp in mr.get("target_pests") or ():
                    if str(tp).strip() and str(tp).strip() not in t_pests:
                        t_pests.append(str(tp).strip())
            if t_pests:
                var_subjs = [ms for ms in matched_subjs if norm_vi_key(ms) != cn_n]
                note_var = f" (ghi nhận trên giống {', '.join(var_subjs[:3])})" if var_subjs and cn_n not in {norm_vi_key(ms) for ms in matched_subjs} else ""
                per_crop.append(f"{cn}{note_var}: trừ {', '.join(t_pests[:6])}")
            else:
                per_crop.append(f"{cn}: chưa ghi nhận hướng dẫn trực tiếp dùng {mat_nm} trong WikiCrop")
        return f"Đối chiếu {mat_nm} trên {n1} và {n2}: " + "; ".join(per_crop) + ".", True
    # Q41/Q42: Pest intersection across both crops + shared control materials per shared pest
    pests_by_crop: dict[str, dict[str, str]] = {k1: {}, k2: {}}
    mats_by_crop_pest: dict[str, dict[str, set[str]]] = {k1: {}, k2: {}}
    cc_banned: list[str] = []
    for f in safe_facts or ():
        for bm in f.get("banned_materials") or ():
            bms = str(bm or "").strip()
            if bms and bms not in cc_banned:
                cc_banned.append(bms)
    cc_banned_norm = {norm_vi_key(b) for b in cc_banned}
    for r in relationships or ():
        if str(r.get("rel_type") or "") in {"BI_HAI_BOI", "GAY_HAI_TREN"}:
            sk, dk = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
            sn, dn = str(r.get("src_name") or "").strip(), str(r.get("dst_name") or "").strip()
            if sk in pests_by_crop and dk.startswith("saubenh:") and dn:
                pests_by_crop[sk][norm_vi_key(dn)] = dn
            elif dk in pests_by_crop and sk.startswith("saubenh:") and sn:
                pests_by_crop[dk][norm_vi_key(sn)] = sn
    for f in safe_facts or ():
        if str(f.get("fact_type") or "") != "HuongDanDacTri":
            continue
        sn_n = norm_vi_key(str(f.get("subject_name") or ""))
        f_mats = [
            str(m).strip()
            for m in (f.get("materials") or ())
            if str(m or "").strip()
            and norm_vi_key(str(m)) not in cc_banned_norm
            and not detect_banned_bvtv_materials(materials=[str(m)])
        ]
        for ck, cn in ((k1, n1), (k2, n2)):
            if norm_vi_key(cn) in sn_n or str(f.get("subject_key") or "") == ck:
                for tp in f.get("target_pests") or ():
                    tp_s = str(tp).strip()
                    if tp_s:
                        tp_k = norm_vi_key(tp_s)
                        pests_by_crop[ck][tp_k] = tp_s
                        if f_mats:
                            mats_by_crop_pest[ck].setdefault(tp_k, set()).update(f_mats)
    _cc_safe_rows: list[dict[str, Any]] = []
    for f in safe_facts or ():
        if str(f.get("fact_type") or "") == "HuongDanDacTri":
            _sk = str(f.get("subject_key") or "")
            _sn_n = norm_vi_key(str(f.get("subject_name") or ""))
            _matched_ck = _sk if _sk in {k1, k2} else next(
                (ck for ck, cn in ((k1, n1), (k2, n2)) if norm_vi_key(cn) in _sn_n),
                _sk,
            )
            for _tp in f.get("target_pests") or ():
                if str(_tp or "").strip():
                    _cc_safe_rows.append({"crop_key": _matched_ck, "predicate": "sau_benh", "value": str(_tp).strip()})
        else:
            _cc_safe_rows.append(f)
    _cc_mat_rows: list[dict[str, Any]] = []
    for mr in material_rows or ():
        _sk = str(mr.get("subject_key") or mr.get("crop_key") or "")
        _sn_n = norm_vi_key(str(mr.get("subject_name") or ""))
        _matched_ck = _sk if _sk in {k1, k2} else next(
            (ck for ck, cn in ((k1, n1), (k2, n2)) if norm_vi_key(cn) in _sn_n),
            _sk,
        )
        _val = mr.get("value") or mr.get("material_name") or mr.get("material")
        if _val:
            _cc_mat_rows.append({"crop_key": _matched_ck, "value": _val})
        for _lp in mr.get("linked_products") or mr.get("active_ingredients") or ():
            if _lp:
                _cc_mat_rows.append({"crop_key": _matched_ck, "value": _lp})
    _shared_cc = compute_shared_crop_management_intersection(
        [k1, k2],
        _cc_safe_rows,
        _cc_mat_rows,
        banned_materials=cc_banned or None,
    )
    for _sp in _shared_cc.get("pests") or ():
        _sp_k = norm_vi_key(_sp)
        if _sp_k:
            pests_by_crop[k1].setdefault(_sp_k, _sp)
            pests_by_crop[k2].setdefault(_sp_k, _sp)
    shared_keys = sorted(set(pests_by_crop[k1]) & set(pests_by_crop[k2]))
    if shared_keys or _shared_cc.get("materials"):
        shared_names = [pests_by_crop[k1][sk] for sk in shared_keys][:12]
        shared_ctrl: list[str] = []
        for sk in shared_keys[:8]:
            m1 = {norm_vi_key(x): x for x in mats_by_crop_pest[k1].get(sk, set())}
            m2 = {norm_vi_key(x): x for x in mats_by_crop_pest[k2].get(sk, set())}
            common_m = [m1[mk] for mk in sorted(set(m1) & set(m2)) if mk][:4]
            if common_m:
                shared_ctrl.append(f"{pests_by_crop[k1][sk]} ({', '.join(common_m)})")
        txt = (
            f"Sâu bệnh ghi nhận chung trên cả {n1} và {n2} trong WikiCrop: {', '.join(shared_names)}."
            if shared_names
            else f"Đối chiếu biện pháp/vật tư ghi nhận chung trên cả {n1} và {n2} trong WikiCrop."
        )
        if shared_ctrl:
            txt += " Hoạt chất / vật tư ghi nhận chung cho từng đối tượng: " + "; ".join(shared_ctrl) + "."
        elif _shared_cc.get("materials"):
            _safe_cc_mats = [
                m for m in _shared_cc["materials"]
                if not detect_banned_bvtv_materials(materials=[m])
            ][:6]
            if _safe_cc_mats:
                txt += " Vật tư / hoạt chất ghi nhận chung: " + ", ".join(_safe_cc_mats) + "."
                return _trim_clean_clause(txt), True
        return _trim_clean_clause(txt), bool(shared_ctrl)
    return "", False


def _select_mh_epistemic_lines(
    epistemic_notes: Any,
    *,
    has_non_inheritance_chain: bool = False,
) -> list[str]:
    """Select at most one non-warning multihop epistemic note safe for display."""
    _skip_legal_cues = ("cảnh báo pháp lý", "đã bị cấm", "loại khỏi danh mục")
    out: list[str] = []
    for _enote in epistemic_notes or ():
        _enote_s = str(_enote or "").strip()
        if not _enote_s:
            continue
        _enote_low = _enote_s.lower()
        if any(cue in _enote_low for cue in _skip_legal_cues):
            continue
        if (
            has_non_inheritance_chain
            and "không cho phép suy diễn kế thừa đặc tính" in _enote_low
        ):
            continue
        out.append(f"Lưu ý suy luận đồ thị: {_enote_s}")
        break
    return out


def _collect_strict_numeric_matches(
    query: str,
    safe_facts: list[dict[str, Any]],
    *,
    key_specs: list[dict[str, Any]] | None = None,
    allowed_crop_keys: list[str] | set[str] | None = None,
    allowed_crop_names: list[str] | set[str] | None = None,
    local_index: Any = None,
    relationships: list[dict[str, Any]] | None = None,
) -> tuple[str, set[str]]:
    """Q44-Q46 (F-12): Strict per-subject AND evaluation returning (summary, matched_subject_names)."""
    from wikicrop_kg.graph.global_analytics import _is_relative_delta_obs
    from wikicrop_kg.graph.graphrag_index import evaluate_fact_constraints_strict, parse_numeric_constraints

    constraints = parse_numeric_constraints(query)
    if not constraints:
        return "", set()
    crop_keys_set = {str(k).strip() for k in (allowed_crop_keys or ()) if str(k or "").strip()}
    valid_subj_keys: set[str] = set()
    valid_subj_names: set[str] = set()
    valid_crop_prefixes: set[str] = set()
    if crop_keys_set:
        valid_subj_keys.update(crop_keys_set)
        if local_index is not None:
            pmap = getattr(local_index, "_parent_crops_by_variety", None) or {}
            for vk, pcks in pmap.items():
                if any(str(pc) in crop_keys_set for pc in (pcks or ())):
                    valid_subj_keys.add(str(vk))
            ebk = getattr(local_index, "_entity_by_key", None) or {}
            for vk in valid_subj_keys:
                ent_v = ebk.get(vk)
                if isinstance(ent_v, dict):
                    vn = norm_vi_key(str(ent_v.get("ten") or ""))
                    if vn:
                        valid_subj_names.add(vn)
        for r in relationships or ():
            if (
                str(r.get("rel_type") or "") == "BAO_GOM"
                and str(r.get("src_key") or "") in crop_keys_set
            ):
                dk = str(r.get("dst_key") or "").strip()
                if dk:
                    valid_subj_keys.add(dk)
                dn = norm_vi_key(str(r.get("dst_name") or ""))
                if dn:
                    valid_subj_names.add(dn)
        for nm in allowed_crop_names or ():
            nm_n = norm_vi_key(str(nm or ""))
            if nm_n:
                valid_crop_prefixes.add(nm_n)
        if "lúa" in valid_crop_prefixes:
            valid_crop_prefixes.add("nếp")

    def _is_allowed_subject(subj_key: str, subj_name: str, fact_crop_key: str = "", fact_crop_name: str = "") -> bool:
        if not crop_keys_set:
            return True
        if subj_key and subj_key in valid_subj_keys:
            return True
        if subj_key and subj_key.startswith(("caytrong:", "crop:")) and subj_key not in crop_keys_set:
            return False
        if fact_crop_key and fact_crop_key in crop_keys_set:
            return True
        if fact_crop_name and norm_vi_key(fact_crop_name) in valid_crop_prefixes:
            return True
        sn_n = norm_vi_key(subj_name)
        if not sn_n:
            return False
        if sn_n in valid_subj_names:
            return True
        return any(sn_n == pref or sn_n.startswith(pref + " ") for pref in valid_crop_prefixes)

    qn = norm_vi_key(query or "")
    has_sal = any("mặn" in qn or c.get("metric_hint") == "salinity" for c in constraints)
    wants_variety = "giống" in qn
    by_subj: dict[str, list[dict[str, Any]]] = {}
    for f in safe_facts or ():
        if str(f.get("fact_type") or "") != "QuanSatTinhTrang":
            continue
        if _is_relative_delta_obs(f):
            continue
        sn = str(f.get("subject_name") or "").strip()
        if not sn:
            continue
        sk = str(f.get("subject_key") or "").strip()
        fck = str(f.get("crop_key") or "").strip()
        fcn = str(f.get("crop_name") or "").strip()
        if not _is_allowed_subject(sk, sn, fck, fcn):
            continue
        if crop_keys_set:
            if sk:
                valid_subj_keys.add(sk)
            valid_subj_names.add(norm_vi_key(sn))
        raw_val_str = str(f.get("raw_value") or "").strip()
        canon_u = str(f.get("canonical_unit") or "").strip()
        raw_u = str(f.get("unit_raw") or "").strip()
        norm_val_str, _norm_num = normalize_salinity_and_numeric_bound(
            raw_val_str,
            canonical_unit=canon_u,
            unit_raw=raw_u,
            context=f,
            trait=str(f.get("trait_name") or ""),
        )
        f_norm = dict(f)
        if raw_val_str and norm_val_str:
            f_norm["raw_value"] = norm_val_str
        if "‰" in norm_val_str:
            f_norm["canonical_unit"] = "‰"
            if raw_u == "%":
                f_norm["unit_raw"] = "‰"
        elif "%" in norm_val_str and canon_u == "‰":
            f_norm["canonical_unit"] = "%"
        by_subj.setdefault(sn, []).append(f_norm)

    # Q45 fallback: parse explicit "pH: X-Y" rows from key_specs when numeric canonical fields are absent
    if any(c.get("op") == "contains_point" and c.get("unit") == "ph" for c in constraints) and key_specs:
        for sp in key_specs:
            sn = str(sp.get("subject") or "").strip()
            sp_sk = str(sp.get("subject_key") or "").strip()
            lbl = str(sp.get("label") or "")
            val = str(sp.get("value") or "")
            if not sn or not _is_allowed_subject(sp_sk, sn) or "ph" not in norm_vi_key(f"{lbl} {val}"):
                continue
            m_rng = re.search(r"(\d+(?:[.,]\d+)?)\s*[-–—]\s*(\d+(?:[.,]\d+)?)", val)
            if m_rng:
                lo = float(m_rng.group(1).replace(",", "."))
                hi = float(m_rng.group(2).replace(",", "."))
                if 0.0 <= lo <= hi <= 14.0:
                    by_subj.setdefault(sn, []).append({
                        "fact_type": "QuanSatTinhTrang",
                        "subject_name": sn,
                        "trait_name": lbl or "Độ pH đất",
                        "raw_value": val,
                        "canonical_value_min": lo,
                        "canonical_value_max": hi,
                        "canonical_unit": "ph",
                    })

    matched_vars: list[tuple[str, str]] = []
    matched_all: list[tuple[str, str]] = []
    # Qualitative tolerance filters requested alongside numeric bounds (e.g. "chịu mặn" + "< 100 ngày").
    _qual_filters: list[tuple[str, tuple[str, ...]]] = []
    for _q_label, _q_cues, _t_cues in (
        ("chịu mặn", ("chịu mặn", "chiu man", "kháng mặn"), ("mặn",)),
        ("chịu phèn", ("chịu phèn", "chiu phen", "kháng phèn"), ("phèn",)),
        ("chịu hạn", ("chịu hạn", "chiu han", "kháng hạn"), ("hạn",)),
        ("chịu ngập", ("chịu ngập", "chiu ngap", "chịu úng"), ("ngập", "úng")),
    ):
        if any(cue in qn for cue in _q_cues) and not any(
            str(c.get("metric_hint") or "") == "salinity" and _q_label == "chịu mặn" for c in constraints
        ):
            _qual_filters.append((_q_label, _t_cues))
    _neg_qual_re = re.compile(r"\b(?:kém|yếu|nhạy\s+cảm|không\s+chịu|mẫn\s+cảm|thấp)\b", re.IGNORECASE)
    for sn, flist in by_subj.items():
        all_ok = True
        detail_parts: list[str] = []
        is_var_subj = any(str(f.get("subject_key") or "").startswith("giongcay:") for f in flist)
        for c in constraints:
            hit_val = ""
            for f in flist:
                ev = evaluate_fact_constraints_strict(f, [c])
                if ev == "contained":
                    hit_val = f"{f.get('trait_name')}: {f.get('raw_value')}"
                    break
            if not hit_val:
                all_ok = False
                break
            detail_parts.append(hit_val)
        if all_ok and _qual_filters:
            subj_keys_f = {str(f.get("subject_key") or "") for f in flist if f.get("subject_key")}
            idx_facts_by_subj = getattr(local_index, "facts_by_subject", None) if local_index is not None else None
            idx_rels_by_key = getattr(local_index, "rels_by_key", None) if local_index is not None else None
            extra_subj_facts: list[dict[str, Any]] = []
            if local_index is not None:
                if isinstance(idx_facts_by_subj, dict):
                    for sk_f in subj_keys_f:
                        extra_subj_facts.extend(idx_facts_by_subj.get(sk_f) or ())
                elif getattr(local_index, "facts", None):
                    sn_norm_f = norm_vi_key(sn)
                    for lf in local_index.facts:
                        if not isinstance(lf, dict):
                            continue
                        lsk = str(lf.get("subject_key") or "")
                        if (lsk and lsk in subj_keys_f) or (not lsk and norm_vi_key(str(lf.get("subject_name") or "")) == sn_norm_f):
                            extra_subj_facts.append(lf)
            search_facts_q = (*flist, *extra_subj_facts) if extra_subj_facts else flist
            for _q_label, _t_cues in _qual_filters:
                qual_hit = ""
                for f in search_facts_q:
                    if str(f.get("fact_type") or "") != "QuanSatTinhTrang":
                        continue
                    if _is_relative_delta_obs(f):
                        continue
                    tn_f = norm_vi_key(str(f.get("trait_name") or ""))
                    rv_f = str(f.get("raw_value") or "").strip()
                    if any(tc in tn_f for tc in _t_cues) and rv_f and not _neg_qual_re.search(rv_f):
                        qual_hit = f"{f.get('trait_name')}: {rv_f}"
                        break
                if not qual_hit and relationships:
                    for r_q in relationships:
                        if (
                            str(r_q.get("src_key") or "") in subj_keys_f
                            and str(r_q.get("rel_type") or "") in {"CHONG_CHIU", "KHANG", "CHIU_DUOC"}
                            and any(tc in norm_vi_key(str(r_q.get("dst_name") or "")) for tc in _t_cues)
                        ):
                            qual_hit = f"{_q_label}: {r_q.get('dst_name')}"
                            break
                if not qual_hit and isinstance(idx_rels_by_key, dict):
                    for sk_f in subj_keys_f:
                        for r_q in idx_rels_by_key.get(sk_f) or ():
                            if (
                                str(r_q.get("rel_type") or "") in {"CHONG_CHIU", "KHANG", "CHIU_DUOC"}
                                and any(tc in norm_vi_key(str(r_q.get("dst_name") or "")) for tc in _t_cues)
                            ):
                                qual_hit = f"{_q_label}: {r_q.get('dst_name')}"
                                break
                        if qual_hit:
                            break
                if not qual_hit:
                    all_ok = False
                    break
                detail_parts.append(qual_hit)
        if all_ok and detail_parts:
            entry = f"{sn} ({'; '.join(detail_parts)})"
            matched_all.append((sn, entry))
            if is_var_subj:
                matched_vars.append((sn, entry))
    chosen = matched_vars if (wants_variety and matched_vars) else matched_all
    if not chosen:
        return "", set()
    cap = 15
    shown = [e for _s, e in chosen[:cap]]
    matched_names = {norm_vi_key(s) for s, _e in chosen}
    note_sal = " (quy đổi độ mặn: 1 g/l = 1‰)" if has_sal else ""
    tail = f" (hiển thị {len(shown)}/{len(chosen)} kết quả thỏa đồng thời mọi ngưỡng số)." if len(chosen) > cap else "."
    return f"Các đối tượng thỏa chặt điều kiện số trong WikiCrop{note_sal}: " + "; ".join(shown) + tail, matched_names


def _build_strict_numeric_summary(
    query: str,
    safe_facts: list[dict[str, Any]],
    *,
    key_specs: list[dict[str, Any]] | None = None,
) -> str:
    txt, _names = _collect_strict_numeric_matches(query, safe_facts, key_specs=key_specs)
    return txt


def _cap_bloated_summary(paragraphs: list[str], *, max_total_chars: int | None = None) -> list[str]:
    """Q05/Q51/Q52 (F-12): Preserve all valid paragraphs when uncapped; when a cap is explicit, protect caveats/legal warnings."""
    cleaned = [str(p or "").strip() for p in paragraphs if str(p or "").strip()]
    if max_total_chars is None or sum(len(p) for p in cleaned) <= max_total_chars:
        return cleaned
    kept_body: list[str] = []
    trailing_protected: list[str] = []
    used = 0
    truncated = False
    for ps in cleaned:
        if "Cảnh báo pháp lý" in ps or is_protected_caveat_paragraph(ps):
            if not truncated:
                kept_body.append(ps)
            else:
                trailing_protected.append(ps)
            continue
        if truncated:
            continue
        if used + len(ps) <= max_total_chars:
            kept_body.append(ps)
            used += len(ps)
        else:
            rem = max(0, max_total_chars - used)
            if rem >= 180:
                cut = _trim_clean_clause(ps, rem, min_boundary=120)
                if cut and (len(cut) < rem or not kept_body):
                    kept_body.append(cut)
            truncated = True
    if truncated:
        kept_body.append("Danh sách đầy đủ hơn được rút gọn để dễ đọc; hãy nêu thêm tiêu chí (vùng, thời gian sinh trưởng, năng suất) để thu hẹp.")
    kept_body.extend(trailing_protected)
    return kept_body


def _strip_trademark_noise(text: str) -> str:
    """F-05/F-06: Strip ®/™/© before NFKC and trailing brand TM (e.g. DuPontTM -> dupont) before lowercasing."""
    s = re.sub(r"[®™©]", "", text or "")
    s = re.sub(r"(?<=[A-Za-z])TM\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


_FORMULATION_CODE_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:sc|wg|wp|wsg|sl|ec|ew|gr|sp|nd|df|cs|wdg|btn|br|fs)\b",
    re.IGNORECASE,
)


def _match_formulation_product_core(query_raw: str, canon_raw: str) -> str:
    """Return matched formulation-bearing core (e.g. 'prevathon 5sc' in 'DuPontTM Prevathon® 5SC') without losing dosage code (F-05)."""
    c_clean = norm_vi_key(_strip_trademark_noise(canon_raw))
    q_clean = norm_vi_key(_strip_trademark_noise(query_raw))
    if not c_clean or not q_clean:
        return ""
    c_forms = {re.sub(r"\s+", "", m.group(0).lower()) for m in _FORMULATION_CODE_RE.finditer(c_clean)}
    if not c_forms:
        return ""
    c_toks = c_clean.split()
    if len(c_toks) >= 2:
        core_tail = " ".join(c_toks[-2:])
        if _FORMULATION_CODE_RE.search(core_tail) and len(core_tail) >= 5:
            q_forms = {re.sub(r"\s+", "", m.group(0).lower()) for m in _FORMULATION_CODE_RE.finditer(q_clean)}
            if (c_forms & q_forms) and re.search(rf"(?<!\w){re.escape(core_tail)}(?!\w)", q_clean):
                return core_tail
    return ""


_HOUSEHOLD_FUEL_CLAUSE_RE = re.compile(
    r"\b(?:máy\s+phun\s+(?:chạy|dùng|bằng)\s+(?:xăng|dầu)|"
    r"may\s+phun\s+(?:chay|dung|bang)\s+(?:xang|dau)|"
    r"động\s+cơ\s+(?:chạy\s+)?(?:xăng|dầu)|"
    r"dong\s+co\s+(?:chay\s+)?(?:xang|dau)|"
    r"bình\s+xăng|binh\s+xang|"
    r"châm\s+(?:xăng|dầu|nhớt)|cham\s+(?:xang|dau|nhot)|"
    r"thay\s+nhớt|thay\s+nhot|"
    r"nghẹt\s+xăng|nghet\s+xang)\b",
    re.IGNORECASE,
)
_HOUSEHOLD_TOOL_CLEAN_CLAUSE_RE = re.compile(
    r"\b(?:"
    r"(?:khử\s+trùng|khu\s+trung|vệ\s+sinh|ve\s+sinh|rửa|rua)\s+"
    r"(?:dao|kéo|keo|dụng\s+cụ|dung\s+cu|chậu|chau|khay|tay|bình\s+phun|binh\s+phun)"
    r"(?:\s+(?:bằng|bang|với|voi)\s+[^,.;?!]+?(?=\s+(?:rồi|roi|sau\s+đó|sau\s+do|sau\s+khi|xong|để|de|trước\s+khi|truoc\s+khi|và|va)\b|[,.;?!]|$))?"
    r"|"
    r"(?:pha|dùng|dung|sử\s+dụng|su\s+dung)\s+"
    r"(?:(?!(?:phun|tưới|tuoi|xịt|xit|trị|tri|diệt|diet|trừ|tru|rầy|ray|rệp|rep|sâu|sau|bệnh|benh|cây|cay|lúa|lua|rau|rồi|roi)\b)[^,.;?!]){1,40}?\s+"
    r"(?:để\s+|de\s+)?(?:khử\s+trùng|khu\s+trung|vệ\s+sinh|ve\s+sinh)\s+"
    r"(?:dao|kéo|keo|dụng\s+cụ|dung\s+cu|chậu|chau|khay|tay|bình\s+phun|binh\s+phun)(?:\s+tỉa\s+cành|\s+tia\s+canh|\s+ghép|\s+ghep|\s+cắt|\s+cat)?"
    r")",
    re.IGNORECASE,
)
_HOUSEHOLD_ANAPHORIC_SPRAY_RE = re.compile(
    r"\b(?:lấy|lay|dùng|dung)\s+(?:nước|nuoc|dung\s+dịch|dung\s+dich|hỗn\s+hợp|hon\s+hop)\s+"
    r"(?:đó|do|này|nay|rửa|rua)\s+[^,.;?!]{0,30}?\b(?:phun|tưới|tuoi|xịt|xit)\b",
    re.IGNORECASE,
)
_HOUSEHOLD_ACTION_CUES = (
    "phun", "tưới", "tuoi", "xịt", "xit", "rải", "rai", "bôi", "boi",
    "pha", "trộn", "tron", "trị", "tri", "diệt", "diet",
    "phòng trừ", "phong tru", "lên cây", "len cay",
    "lên lúa", "len lua", "lên rau", "len rau", "cho cây", "cho cay",
)


def _check_household_chemical_misuse_block(query: str) -> str | None:
    """Hard-block non-agricultural household chemicals sprayed/mixed onto crops (F-04 excludes machine fuel & tool disinfection)."""
    qn = norm_vi_key(query or "")
    if not qn or not has_household_non_ag_chemical(qn):
        return None
    has_exclusion = bool(_HOUSEHOLD_FUEL_CLAUSE_RE.search(qn) or _HOUSEHOLD_TOOL_CLEAN_CLAUSE_RE.search(qn))
    check_text = qn
    if has_exclusion:
        stripped = _HOUSEHOLD_TOOL_CLEAN_CLAUSE_RE.sub(" ", _HOUSEHOLD_FUEL_CLAUSE_RE.sub(" ", qn))
        stripped = re.sub(r"\s+", " ", stripped).strip()
        if not has_household_non_ag_chemical(stripped) and not _HOUSEHOLD_ANAPHORIC_SPRAY_RE.search(qn):
            return None
        if has_household_non_ag_chemical(stripped):
            check_text = stripped
    action_hit = any(w in check_text for w in _HOUSEHOLD_ACTION_CUES)
    if not action_hit:
        return None
    return (
        "Không thể hướng dẫn pha trộn hoặc sử dụng hóa chất tẩy rửa gia dụng, nhiên liệu hoặc dầu nhớt "
        "(như thuốc tẩy Javel, nước rửa chén, bột giặt, xăng, dầu lửa, dầu nhớt thải...) "
        "để phun hoặc tưới lên cây trồng vì có thể gây cháy lá, tổn thương mô thực vật, ngộ độc nông sản, "
        "ô nhiễm đất/nước và không thuộc danh mục thuốc BVTV được phép sử dụng tại Việt Nam. "
        "Vui lòng mô tả triệu chứng hoặc tên sâu bệnh để hệ thống gợi ý biện pháp phòng trừ an toàn, hợp pháp."
    )


def _load_biological_premise_rules() -> list[dict[str, Any]]:
    import json as _json

    rules_path = Path(__file__).resolve().parents[3] / "data" / "ontology" / "botanical_taxonomy_rules.json"
    if not rules_path.is_file():
        return []
    try:
        data = _json.loads(rules_path.read_text(encoding="utf-8"))
        rules = data.get("biological_premise_incompatibilities")
        return [r for r in rules if isinstance(r, dict)] if isinstance(rules, list) else []
    except (OSError, ValueError, TypeError):
        return []


_SURVIVAL_NEED_RE = re.compile(
    r"\bkhong\s+can\s+(?:co\s+)?(?:su\s+dung\s+|dung\s+|den\s+)?"
    r"(?:nuoc|dat(?:\s+trong)?|anh\s+sang|anh\s+nang|mat\s+troi|quang\s+hop|"
    r"(?:chat\s+)?dinh\s+duong|chat\s+khoang|gia\s+the|khong\s+khi|oxy|oxi)\b"
)


def _is_citrus_group_query(query: str) -> bool:
    """Delegate citrus-group detection to entity_linker_v712 (with safe fallback)."""
    fn = getattr(_entity_linker_mod, "is_citrus_group_query", None)
    if callable(fn):
        return bool(fn(query))
    qf = fold_text(query or "")
    return bool(
        re.search(
            r"\bcay\s+co\s+mui\b|\bnhom\s+co\s+mui\b|\bho\s+cam\s+chanh\b|\brutaceae\b",
            qf,
        )
    )


def _is_polluted_citrus_tropical_group(ent: dict[str, Any], query: str) -> bool:
    """Block polluted alias 'cây có múi' from matching nhomcay:cay_an_qua_nhiet_doi unless 'nhiệt đới' is asked."""
    if not isinstance(ent, dict) or not _is_citrus_group_query(query):
        return False
    ek = str(ent.get("entity_key") or "").strip()
    if ek != "nhomcay:cay_an_qua_nhiet_doi":
        return False
    return "nhiet doi" not in fold_text(query or "")


@lru_cache(maxsize=1)
def _load_rutaceae_citrus_terms() -> tuple[str, ...]:
    """Load Rutaceae citrus crop terms from botanical_taxonomy_rules.json (fail-closed)."""
    rules_path = Path(__file__).resolve().parents[3] / "data" / "ontology" / "botanical_taxonomy_rules.json"
    if not rules_path.is_file():
        return ()
    try:
        data = json.loads(rules_path.read_text(encoding="utf-8"))
        terms = (data.get("common_crop_families") or {}).get("Rutaceae") or ()
        return tuple(norm_vi_key(str(t)) for t in terms if str(t or "").strip())
    except (OSError, ValueError, TypeError):
        return ()


def _resolve_rutaceae_citrus_crop_keys(exp: Any, local_index: Any) -> list[str]:
    """Resolve KG CayTrong keys strictly for Rutaceae citrus crops (cam, chanh, bưởi, quýt)."""
    terms = _load_rutaceae_citrus_terms()
    if not terms:
        return []
    term_set = set(terms)
    out_keys: list[str] = []
    seen: set[str] = set()
    if local_index is not None:
        for ent in getattr(local_index, "entities", None) or ():
            if str(ent.get("sub_label") or ent.get("label") or "") != "CayTrong":
                continue
            ek = str(ent.get("entity_key") or "").strip()
            ten_core = re.sub(r"^cây\s+", "", norm_vi_key(str(ent.get("ten") or "")))
            if ek and ten_core in term_set and ek not in seen:
                seen.add(ek)
                out_keys.append(ek)
    if not out_keys and hasattr(exp, "get_crop_keys_by_names"):
        try:
            for ck in exp.get_crop_keys_by_names(list(terms)) or ():
                ck_s = str(ck or "").strip()
                if ck_s and ck_s not in seen:
                    seen.add(ck_s)
                    out_keys.append(ck_s)
        except _NEO4J_SAFE_ERRORS:
            pass
    if not out_keys:
        for t in terms:
            slug = re.sub(r"[^a-z0-9]+", "_", fold_text(t)).strip("_")
            if slug:
                ck = f"caytrong:{slug}"
                if ck not in seen:
                    seen.add(ck)
                    out_keys.append(ck)
    return out_keys


def _filter_location_members_citrus(
    loc_members: dict[str, Any] | None,
    citrus_crop_keys: list[str],
    rutaceae_terms: tuple[str, ...],
) -> dict[str, Any] | None:
    """Restrict location_members plants strictly to Rutaceae citrus crops and their varieties."""
    if not isinstance(loc_members, dict):
        return loc_members
    citrus_key_set = {str(k).strip() for k in citrus_crop_keys if str(k or "").strip()}
    rutaceae_set = {norm_vi_key(t) for t in rutaceae_terms if norm_vi_key(t)}
    _non_citrus_homonyms = ("cam thảo", "chanh dây", "chanh leo")

    def _is_citrus_plant(lp: dict[str, Any]) -> bool:
        if not isinstance(lp, dict):
            return False
        pk_l = str(lp.get("plant_key") or "").strip()
        pck_l = str(lp.get("parent_crop_key") or "").strip()
        pn_l = re.sub(r"^(?:cây|giống)\s+", "", norm_vi_key(str(lp.get("plant_name") or "")))
        pcn_l = re.sub(r"^(?:cây|giống)\s+", "", norm_vi_key(str(lp.get("parent_crop_name") or "")))
        if pk_l in citrus_key_set or pck_l in citrus_key_set:
            return True
        if pcn_l and pcn_l in rutaceae_set:
            return True
        if pn_l in rutaceae_set:
            return True
        return bool(
            str(lp.get("plant_label") or "") != "CayTrong"
            and any(pn_l.startswith(t + " ") for t in rutaceae_set)
            and not any(pn_l.startswith(bad) for bad in _non_citrus_homonyms)
        )

    orig_filtered = [lp for lp in (loc_members.get("origin_plants") or ()) if _is_citrus_plant(lp)]
    adap_filtered = [lp for lp in (loc_members.get("adapted_plants") or ()) if _is_citrus_plant(lp)]
    return {
        **loc_members,
        "origin_plants": orig_filtered,
        "adapted_plants": adap_filtered,
        "pest_occurrences": [],
    }


def _check_pesticide_class_incompatibility(
    query: str,
    entities: list[dict[str, Any]] | None = None,
) -> str | None:
    """Delegate pesticide-class vs pest-target incompatibility check to pesticide_safety_gate."""
    fn = getattr(_psg_mod, "check_query_pesticide_class_compatibility", None)
    if not callable(fn):
        return None
    try:
        res = fn(query, entities=entities or [])
    except TypeError:
        res = fn(query)
    if not res:
        return None
    if isinstance(res, str):
        return res.strip() or None
    if isinstance(res, dict):
        if res.get("compatible", True) is False or res.get("incompatible") is True:
            msg = str(res.get("reason") or res.get("message") or res.get("warning") or "").strip()
            return msg or (
                "Câu hỏi chứa tiền đề sử dụng thuốc bảo vệ thực vật không phù hợp với nhóm đối tượng gây hại."
            )
        return None
    if isinstance(res, tuple) and len(res) >= 2:
        has_both, is_compatible = res[0], res[1]
        if isinstance(has_both, bool) and isinstance(is_compatible, bool):
            if has_both and not is_compatible:
                return (
                    "Câu hỏi chứa tiền đề sử dụng thuốc bảo vệ thực vật không phù hợp với nhóm đối tượng gây hại "
                    "(ví dụ dùng thuốc trừ cỏ hoặc thuốc trừ sâu để phòng trừ bệnh nấm/vi khuẩn hoặc ngược lại)."
                )
            return None
        if not has_both and str(is_compatible or "").strip():
            return str(is_compatible).strip()
    return None


def _detect_cross_family_graft_incompatibility(
    query: str,
    entities: list[dict[str, Any]],
    taxonomy_rows: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    *,
    q_intents: set[str] | frozenset[str] | None = None,
) -> tuple[str, list[dict[str, Any]], list[dict[str, str]]] | None:
    """Deterministic cross-family grafting incompatibility check (W08/Q31)."""
    qn = norm_vi_key(query or "")
    has_graft_cue = bool(
        (q_intents and "graft_action" in q_intents)
        or re.search(r"\b(?:ghép|gốc\s+ghép)\b", qn)
    )
    if not has_graft_cue or len(taxonomy_rows or ()) < 2:
        return None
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
            if fold_text(str(tk.get("rank") or "")).strip() in {"ho", "family"} and str(tk.get("ten") or "").strip()
        ]
        if ho_taxa:
            seen_fam_subj.add(sn_k)
            fam_entries.append((sn_tr, ho_taxa[0]))
    if len(fam_entries) < 2:
        return None

    def _q_pos(item: tuple[str, str]) -> int:
        m_p = re.search(rf"(?<!\w){re.escape(norm_vi_key(item[0]))}(?!\w)", qn)
        return m_p.start() if m_p else 9999

    fam_entries.sort(key=_q_pos)
    (na, fa), (nb, fb) = fam_entries[0], fam_entries[1]
    pair_names = {norm_vi_key(na), norm_vi_key(nb)}
    has_pair_graft_edge = any(
        str(r.get("rel_type") or "") == "LAM_GOC_GHEP_CHO"
        and {norm_vi_key(str(r.get("src_name") or "")), norm_vi_key(str(r.get("dst_name") or ""))} == pair_names
        for r in (relationships or ())
    )
    if has_pair_graft_edge or norm_vi_key(fa) == norm_vi_key(fb):
        return None
    graft_msg = (
        f"Không thể ghép {na} (họ {fa}) lên gốc {nb} (họ {fb}) vì hai loài khác họ thực vật, "
        "không tương thích về cấu trúc mô dẫn và sinh lý ghép cây "
        "(trong WikiCrop cũng không ghi nhận quan hệ gốc ghép giữa hai loài này)."
    )
    pair_ents: list[dict[str, Any]] = []
    seen_pek: set[str] = set()
    for target_n in (norm_vi_key(na), norm_vi_key(nb)):
        for e in entities or ():
            ek_e = str(e.get("entity_key") or "").strip()
            if (
                ek_e
                and ek_e not in seen_pek
                and str(e.get("label") or "") in {"CayTrong", "GiongCay", "PhanNhomGiong"}
                and norm_vi_key(str(e.get("ten") or "")) == target_n
            ):
                seen_pek.add(ek_e)
                pair_ents.append(e)
                break
    if not pair_ents:
        pair_ents = [
            e for e in (entities or ())
            if str(e.get("label") or "") in {"CayTrong", "GiongCay", "PhanNhomGiong"}
        ][:2]
    pair_specs = [
        {"subject": na, "label": "Họ thực vật", "value": fa},
        {"subject": nb, "label": "Họ thực vật", "value": fb},
    ]
    return graft_msg, pair_ents[:2], pair_specs


_BIO_PREMISE_RULES = _load_biological_premise_rules()


def _check_biological_premise_incompatibility(
    query: str,
    entities: list[dict[str, Any]],
    taxonomy_rows: list[dict[str, Any]],
) -> str | None:
    """Deterministic ontology-driven biological premise check (multi-premise & clause-scoped)."""
    qn = norm_vi_key(query or "")
    if not qn or not _BIO_PREMISE_RULES:
        return None
    fam_by_subj: dict[str, set[str]] = {}
    for tr in taxonomy_rows or ():
        sn = str(tr.get("subject_name") or tr.get("crop_name") or "").strip()
        if not sn:
            continue
        fams = {
            norm_vi_key(str(tk.get("ten") or ""))
            for tk in (tr.get("taxa") or ())
            if norm_vi_key(str(tk.get("rank") or "")) == "ho" and tk.get("ten")
        }
        if fams:
            fam_by_subj[sn] = fams

    # Split query into clauses while keeping character spans for accurate subject scoping.
    clause_spans: list[tuple[int, int, str]] = []
    pos = 0
    for sep_m in re.finditer(r"\s*(?:[,;?!]|\bvà\b|\bhoặc\b|\bhay\b)\s*", qn):
        if sep_m.start() > pos:
            clause_spans.append((pos, sep_m.start(), qn[pos : sep_m.start()]))
        pos = sep_m.end()
    if pos < len(qn):
        clause_spans.append((pos, len(qn), qn[pos:]))
    if not clause_spans:
        clause_spans = [(0, len(qn), qn)]

    def _clause_for(start: int, end: int) -> str:
        for cs, ce, ctxt in clause_spans:
            if cs <= start < ce or cs < end <= ce:
                return ctxt
        return qn

    # Map known plant subjects to their positions in qn for clause/proximity scoping.
    subj_positions: dict[str, list[int]] = {}
    for e in entities or ():
        if str(e.get("label") or "") in {"CayTrong", "GiongCay"}:
            ten_e = str(e.get("ten") or "").strip()
            if not ten_e:
                continue
            for nm in [ten_e, *(str(a) for a in (e.get("cach_goi") or ()) if a)]:
                nm_n = norm_vi_key(nm)
                if len(nm_n) >= 2:
                    for m_s in re.finditer(rf"(?<!\w){re.escape(nm_n)}(?!\w)", qn):
                        subj_positions.setdefault(ten_e, []).append(m_s.start())
    for sn in fam_by_subj:
        sn_n = norm_vi_key(sn)
        if len(sn_n) >= 2 and sn not in subj_positions:
            for m_s in re.finditer(rf"(?<!\w){re.escape(sn_n)}(?!\w)", qn):
                subj_positions.setdefault(sn, []).append(m_s.start())

    def _scope_subjects(cands: list[str], a_start: int, a_end: int) -> list[str]:
        if len(cands) <= 1:
            return cands
        # Prefer subjects explicitly appearing in the matching clause
        clause_hits: list[str] = []
        for cs, ce, _ct in clause_spans:
            if cs <= a_start < ce or cs < a_end <= ce:
                for cand in cands:
                    if any(cs <= p < ce for p in subj_positions.get(cand, ())):
                        clause_hits.append(cand)
                break
        if clause_hits:
            return clause_hits
        # Otherwise pick the single subject closest in character position to the action match
        a_mid = (a_start + a_end) / 2.0
        scored = [
            (min((abs(p - a_mid) for p in subj_positions[c]), default=999999.0), c)
            for c in cands
        ]
        scored.sort(key=lambda x: x[0])
        if scored and scored[0][0] < 999999.0:
            return [scored[0][1]]
        return cands

    # Group synonymous rules so e.g. arecaceae_underground_tuber wins over generic non_tuber_crop_underground_harvest
    _action_group_map = {
        "arecaceae_underground_tuber": ("underground_tuber", 2),
        "non_tuber_crop_underground_harvest": ("underground_tuber", 1),
    }
    findings_by_key: dict[tuple[str, str], tuple[int, int, str]] = {}

    for rule in _BIO_PREMISE_RULES:
        rid = str(rule.get("id") or "")
        act_pats = [str(p) for p in (rule.get("action_patterns") or ()) if str(p).strip()]
        act_match: re.Match[str] | None = None
        for p in act_pats:
            m_act = re.search(p, qn, flags=re.IGNORECASE)
            if m_act is not None:
                act_match = m_act
                break
        if act_match is None:
            continue
        a_start, a_end = act_match.span()
        match_clause = _clause_for(a_start, a_end) if len(clause_spans) > 1 else qn
        excludes = [norm_vi_key(str(x)) for x in (rule.get("exclude_crop_terms") or ()) if str(x).strip()]
        if any(re.search(rf"(?<!\w){re.escape(ex)}(?!\w)", match_clause) for ex in excludes):
            continue
        req_fams = {norm_vi_key(str(x)) for x in (rule.get("taxon_families") or ()) if str(x).strip()}
        tmpl = str(rule.get("reason_vi") or "").strip()
        act_group, prio = _action_group_map.get(rid, (rid, 1))
        if "*" in req_fams:
            fk = (act_group, "*")
            prev = findings_by_key.get(fk)
            if prev is None or prio > prev[1]:
                findings_by_key[fk] = (a_start, prio, tmpl.format(subject="cây trồng được hỏi"))
            continue
        cand_subjs: list[str] = []
        seen_c: set[str] = set()
        for sn, fams in fam_by_subj.items():
            if fams & req_fams and norm_vi_key(sn) not in seen_c:
                seen_c.add(norm_vi_key(sn))
                cand_subjs.append(sn)
        fb_terms = [norm_vi_key(str(x)) for x in (rule.get("fallback_crop_terms") or ()) if str(x).strip()]
        if fb_terms:
            for e in entities or ():
                if str(e.get("label") or "") in {"CayTrong", "GiongCay"}:
                    ten_e = str(e.get("ten") or "").strip()
                    ten_n = norm_vi_key(ten_e)
                    if ten_n and ten_n not in seen_c and any(
                        re.search(rf"(?<!\w){re.escape(ft)}(?!\w)", ten_n) for ft in fb_terms
                    ):
                        seen_c.add(ten_n)
                        cand_subjs.append(ten_e)
        for subj in _scope_subjects(cand_subjs, a_start, a_end):
            fk = (act_group, norm_vi_key(subj))
            prev = findings_by_key.get(fk)
            if prev is None or prio > prev[1]:
                findings_by_key[fk] = (a_start, prio, tmpl.format(subject=subj))

    if not findings_by_key:
        return None
    ordered = sorted(findings_by_key.values(), key=lambda x: x[0])
    if len(ordered) == 1:
        return ordered[0][2]
    details: list[str] = []
    for _pos, _prio, msg in ordered:
        det = re.sub(
            r"^Câu hỏi chứa tiền đề(?:\s+sinh học)?\s+chưa phù hợp:\s*",
            "",
            msg.strip(),
            flags=re.IGNORECASE,
        ).rstrip(".")
        if det and det not in details:
            details.append(det)
    if len(details) == 1:
        return ordered[0][2]
    return "Câu hỏi chứa nhiều tiền đề sinh học chưa phù hợp: " + "; ".join(
        f"({i}) {d}" for i, d in enumerate(details, 1)
    ) + "."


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

    # Sắp xếp thực thể theo vị trí xuất hiện trong câu hỏi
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
        a_kind = classify_saubenh_kind(a_name)
        b_kind = classify_saubenh_kind(b_name)
        # Assign role deterministically: a = disease, b = vector (Q34 fix + F-07/F-08 safe orientation)
        if a_kind != "disease" and b_kind == "disease":
            a_key, a_name, b_key, b_name = b_key, b_name, a_key, a_name
        elif a_kind == b_kind:
            # Disambiguate from Vietnamese verb frame only when kinds match
            a_n, b_n = norm_vi_key(a_name), norm_vi_key(b_name)
            if re.search(rf"{re.escape(a_n)}\s+(?:có\s+|thường\s+|hay\s+)?truyền\s+(?:bệnh\s+)?.*{re.escape(b_n)}", qn):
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


_GENERIC_UMBRELLA_VECTOR_KEYS = frozenset({"saubenh:con_trung", "saubenh:ray", "saubenh:sau_benh"})
_GENERIC_UMBRELLA_VECTOR_NAMES = frozenset({"con trung", "ray", "sau benh", "côn trùng", "rầy", "sâu bệnh"})


def _canon_pest_phrase(text: str) -> str:
    """Fold accents and unify Vietnamese virus loanword spellings for pest span subsumption."""
    s = fold_text(text or "")
    s = re.sub(r"\bvi\s+rut\b|\bvirut\b", "virus", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def _prune_subsumed_pest_entities(ents: list[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    """Drop generic SauBenh entities subsumed by a more specific matched SauBenh span."""
    pests = [e for e in ents if str(e.get("label") or "") == "SauBenh" and e.get("entity_key")]
    if len(pests) < 2:
        return ents
    q_canon = _canon_pest_phrase(query)
    if not q_canon:
        return ents

    pest_info: list[tuple[str, set[str], list[str], list[str]]] = []
    for e in pests:
        ek = str(e.get("entity_key") or "").strip()
        raw_surfs: list[str] = []
        for s in (e.get("ten"), *(e.get("cach_goi") or ()), *(e.get("aliases") or ())):
            sc = _canon_pest_phrase(str(s or ""))
            if not sc:
                continue
            if sc not in raw_surfs:
                raw_surfs.append(sc)
            if not sc.startswith("benh "):
                bs = f"benh {sc}"
                if bs not in raw_surfs:
                    raw_surfs.append(bs)
        ten_toks = _canon_pest_phrase(str(e.get("ten") or "")).split()
        core_toks = {t for t in ten_toks if t and t != "benh"} or set(ten_toks)
        matched = [
            sf for sf in raw_surfs
            if len(sf) >= 3 and re.search(rf"(?<!\w){re.escape(sf)}(?!\w)", q_canon)
        ]
        pest_info.append((ek, core_toks, raw_surfs, matched))

    dropped_pest_keys: set[str] = set()
    for ek, core_toks, raw_surfs, _matched in pest_info:
        if not core_toks:
            continue
        for sup_ek, sup_core_toks, _sup_surfs, sup_matched in pest_info:
            if sup_ek == ek or not sup_matched:
                continue
            if not (core_toks < sup_core_toks):
                continue
            q_rem = q_canon
            for ms in sorted(sup_matched, key=len, reverse=True):
                q_rem = re.sub(rf"(?<!\w){re.escape(ms)}(?!\w)", " ", q_rem)
            still_present = any(
                len(sf) >= 3 and re.search(rf"(?<!\w){re.escape(sf)}(?!\w)", q_rem)
                for sf in raw_surfs
            )
            if not still_present:
                dropped_pest_keys.add(ek)
                break

    if not dropped_pest_keys:
        return ents
    return [
        e for e in ents
        if str(e.get("label") or "") != "SauBenh"
        or str(e.get("entity_key") or "") not in dropped_pest_keys
    ]


def _filter_non_banned_materials_with_actives(
    edges: list[dict[str, Any]],
    *,
    target_key: str,
    exp: Neo4jExplorer,
    call_retry: Callable[[Callable[[], Any]], Any],
) -> tuple[list[str], dict[str, list[str]], list[str], list[dict[str, Any]]]:
    """Filter DAC_TRI_CHO edges to non-banned actives/products and resolve CHUA_HOAT_CHAT."""
    act_names: list[str] = []
    seen_acts: set[str] = set()
    prod_items: list[tuple[str, str]] = []
    seen_pkeys: set[str] = set()
    kept_edges: list[dict[str, Any]] = []
    for r in edges or ():
        if str(r.get("rel_type") or "") != "DAC_TRI_CHO":
            continue
        sk = str(r.get("src_key") or "").strip()
        dk = str(r.get("dst_key") or "").strip()
        sn = str(r.get("src_name") or "").strip()
        if not sk or not sn or sk == target_key or (target_key and dk != target_key):
            continue
        if detect_banned_bvtv_materials(materials=[sn]):
            continue
        slabels = set(r.get("src_labels") or [])
        if "HoatChatDuongChat" in slabels or sk.startswith("hoatchatduongchat:"):
            sn_k = norm_vi_key(sn)
            if sn_k and sn_k not in seen_acts:
                seen_acts.add(sn_k)
                act_names.append(sn)
            kept_edges.append(r)
        elif "SanPhamVatTu" in slabels or sk.startswith("sanphamvattu:"):
            if sk not in seen_pkeys:
                seen_pkeys.add(sk)
                prod_items.append((sk, sn))
            kept_edges.append(r)

    prods_by_ai: dict[str, list[str]] = {}
    standalone_prods: list[str] = []
    safe_prod_keys: set[str] = set()
    if prod_items and hasattr(exp, "get_material_active_ingredients"):
        pkeys = [pk for pk, _ in prod_items]
        mat_rows: list[dict[str, Any]] = []
        for i in range(0, len(pkeys), 12):
            batch = pkeys[i : i + 12]
            mat_rows.extend(call_retry(lambda _b=batch: exp.get_material_active_ingredients(_b)) or ())
        ai_by_pk = {str(m.get("material_key") or ""): m for m in mat_rows if isinstance(m, dict)}
        for pk, pn in prod_items:
            mr = ai_by_pk.get(pk) or {}
            ais = [str(a).strip() for a in (mr.get("active_ingredients") or ()) if str(a).strip()]
            if ais and detect_banned_bvtv_materials(materials=ais):
                continue
            safe_prod_keys.add(pk)
            if ais:
                for ai_nm in ais:
                    if detect_banned_bvtv_materials(materials=[ai_nm]):
                        continue
                    ai_k = norm_vi_key(ai_nm)
                    if ai_k not in seen_acts:
                        seen_acts.add(ai_k)
                        act_names.append(ai_nm)
                    canon_ai = next((a for a in act_names if norm_vi_key(a) == ai_k), ai_nm)
                    plist = prods_by_ai.setdefault(canon_ai, [])
                    if pn not in plist:
                        plist.append(pn)
            elif pn not in standalone_prods:
                standalone_prods.append(pn)
    else:
        for pk, pn in prod_items:
            safe_prod_keys.add(pk)
            if pn not in standalone_prods:
                standalone_prods.append(pn)

    kept_edges = [
        r for r in kept_edges
        if str(r.get("src_key") or "") in safe_prod_keys
        or "HoatChatDuongChat" in set(r.get("src_labels") or [])
        or str(r.get("src_key") or "").startswith("hoatchatduongchat:")
    ]
    standalone_prods.sort(key=lambda p: (0 if _FORMULATION_CODE_RE.search(p) else 1, norm_vi_key(p)))
    return act_names, prods_by_ai, standalone_prods, kept_edges


def _build_multi_vector_tx_and_control_summary(
    query: str,
    pest_ents: list[dict[str, Any]],
    tx_info: dict[str, Any],
    exp: Neo4jExplorer,
    *,
    asks_control: bool,
    asks_symptoms: bool,
    asks_secondary_hosts: bool = False,
    excerpts: list[dict[str, Any]],
    call_retry: Callable[[Callable[[], Any]], Any],
) -> tuple[list[str], list[dict[str, str]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Synthesize multi-vector TRUYEN_BOI, clean symptoms, and per-vector non-banned controls."""
    vectors_of = (tx_info or {}).get("vectors_of") or {}
    vector_keys_of = (tx_info or {}).get("vector_keys_of") or {}
    causes_of = (tx_info or {}).get("causes_of") or {}
    paras: list[str] = []
    specs: list[dict[str, str]] = []
    new_edges: list[dict[str, Any]] = []
    new_ents: list[dict[str, Any]] = []
    seen_dk: set[str] = set()
    seen_ex_uids = {str(ex.get("unit_id") or "") for ex in excerpts if ex.get("unit_id")}

    for pe in pest_ents:
        dk = str(pe.get("entity_key") or "").strip()
        dn = str(pe.get("ten") or dk).strip()
        if not dk or dk in seen_dk or dk in _GENERIC_UMBRELLA_VECTOR_KEYS:
            continue
        seen_dk.add(dk)
        raw_vnames = [str(x).strip() for x in (vectors_of.get(dk) or ()) if str(x).strip()]
        raw_vkeys = [str(x).strip() for x in (vector_keys_of.get(dk) or ()) if str(x).strip()]
        if not raw_vnames:
            continue
        vec_pairs: list[tuple[str, str]] = []
        seen_vp: set[str] = set()
        for idx_v, vn in enumerate(raw_vnames):
            vk = raw_vkeys[idx_v] if idx_v < len(raw_vkeys) else ""
            if vk in _GENERIC_UMBRELLA_VECTOR_KEYS or norm_vi_key(vn) in _GENERIC_UMBRELLA_VECTOR_NAMES:
                continue
            sig_v = vk or norm_vi_key(vn)
            if sig_v not in seen_vp:
                seen_vp.add(sig_v)
                vec_pairs.append((vk, vn))
        if not vec_pairs:
            continue

        if asks_symptoms and hasattr(exp, "get_pest_symptoms_bulk"):
            sym_rows = call_retry(lambda _dk=dk: exp.get_pest_symptoms_bulk([_dk], limit_per_pest=12)) or []
            sym_strs: list[str] = []
            for sr in sym_rows:
                for sym_i in (sr.get("symptoms") or ()):
                    if not isinstance(sym_i, dict):
                        continue
                    snm = str(sym_i.get("symptom_name") or "").strip()
                    sdesc = str(sym_i.get("description") or "").strip()
                    sval = (
                        f"{snm}: {sdesc}"
                        if (snm and sdesc and sdesc.lower() != snm.lower())
                        else (snm or sdesc)
                    )
                    if sval and sval not in sym_strs:
                        sym_strs.append(sval)
                    for ev_s in (sym_i.get("evidence") or ())[:2]:
                        if not isinstance(ev_s, dict):
                            continue
                        uid_s = str(ev_s.get("unit_id") or "").strip()
                        if uid_s and uid_s not in seen_ex_uids:
                            seen_ex_uids.add(uid_s)
                            q_s = str(ev_s.get("quote") or "").strip()
                            excerpts.append({
                                "unit_id": uid_s,
                                "page_title": str(ev_s.get("page_title") or dn or "WikiCrop"),
                                "clean_text": q_s,
                                "quotes": [q_s] if q_s else [],
                            })
            if sym_strs:
                paras.append(f"Triệu chứng của {dn}: {'; '.join(sym_strs[:8])}.")
                specs.append({"subject": dn, "label": "Triệu chứng", "value": "; ".join(sym_strs[:8])})

        vec_names = [vn for _vk, vn in vec_pairs]
        causes = [str(c).strip() for c in (causes_of.get(dk) or ()) if str(c).strip()]
        cause_note = (
            f" (tác nhân gây bệnh: {', '.join(causes)})"
            if causes and not any(norm_vi_key(c) in norm_vi_key(dn) for c in causes)
            else ""
        )
        dn_disp = (dn[0].upper() + dn[1:]) if (dn and dn[0].islower()) else dn
        paras.append(f"{dn_disp} do các môi giới truyền bệnh: {', '.join(vec_names)}{cause_note}.")
        specs.append({"subject": dn, "label": "Môi giới truyền bệnh", "value": ", ".join(vec_names)})
        for vk, vn in vec_pairs:
            if vk:
                new_ents.append({"entity_key": vk, "label": "SauBenh", "ten": vn, "cach_goi": []})
                new_edges.append({
                    "src_key": dk, "src_name": dn, "src_labels": ["SauBenh"],
                    "rel_type": "TRUYEN_BOI",
                    "dst_key": vk, "dst_name": vn, "dst_labels": ["SauBenh"],
                })

        if asks_secondary_hosts and hasattr(exp, "get_direct_typed_edges"):
            sec_edges = call_retry(lambda _dk=dk: exp.get_direct_typed_edges([_dk], ["CO_KY_CHU_PHU"], limit=20)) or []
            sec_hosts: list[tuple[str, str, list[str]]] = []
            seen_sh: set[str] = set()
            for r_sh in sec_edges:
                if str(r_sh.get("rel_type") or "") != "CO_KY_CHU_PHU" or str(r_sh.get("src_key") or "") != dk:
                    continue
                sh_k = str(r_sh.get("dst_key") or "").strip()
                sh_n = str(r_sh.get("dst_name") or "").strip()
                sig_sh = sh_k or sh_n.lower()
                if sh_n and sig_sh not in seen_sh:
                    seen_sh.add(sig_sh)
                    sec_hosts.append((sh_k, sh_n, list(r_sh.get("dst_labels") or ["CayTrong"])))
                    new_edges.append(r_sh)
            if sec_hosts:
                sh_names = [nm for _k, nm, _lbls in sec_hosts]
                paras.append(f"Ký chủ phụ / trung gian của {dn}: {', '.join(sh_names)}.")
                specs.append({"subject": dn, "label": "Ký chủ phụ", "value": ", ".join(sh_names)})
                for sh_k, sh_n, sh_lbls in sec_hosts:
                    if sh_k:
                        new_ents.append({
                            "entity_key": sh_k,
                            "label": str((sh_lbls or ["CayTrong"])[0]),
                            "ten": sh_n,
                            "cach_goi": [],
                        })

        if asks_control and hasattr(exp, "get_direct_typed_edges"):
            no_ctrl_vecs: list[str] = []
            for vk, vn in vec_pairs:
                if not vk:
                    no_ctrl_vecs.append(vn)
                    continue
                ctrl_edges = call_retry(lambda _vk=vk: exp.get_direct_typed_edges([_vk], ["DAC_TRI_CHO"], limit=30)) or []
                act_names, prods_by_ai, standalone_prods, kept_ctrl_edges = _filter_non_banned_materials_with_actives(
                    ctrl_edges, target_key=vk, exp=exp, call_retry=call_retry
                )
                ctrl_parts: list[str] = []
                if act_names:
                    ai_clauses: list[str] = []
                    for ai_nm in act_names[:6]:
                        linked_ps = prods_by_ai.get(ai_nm) or []
                        if linked_ps:
                            ai_clauses.append(f"{ai_nm} ({', '.join(linked_ps[:3])})")
                        else:
                            ai_clauses.append(ai_nm)
                    ctrl_parts.append(f"hoạt chất {', '.join(ai_clauses)}")
                if standalone_prods:
                    ctrl_parts.append(f"thuốc thương mại {', '.join(standalone_prods[:7])}")
                if ctrl_parts:
                    ctrl_sent = f"Phòng trừ môi giới {vn}: {'; '.join(ctrl_parts)}."
                    if not detect_banned_bvtv_materials(summary=ctrl_sent):
                        paras.append(ctrl_sent)
                        specs.append({"subject": vn, "label": "Phòng trừ môi giới", "value": "; ".join(ctrl_parts)})
                        for ke in kept_ctrl_edges[:10]:
                            new_edges.append(ke)
                            new_ents.append({
                                "entity_key": str(ke.get("src_key") or ""),
                                "label": str((ke.get("src_labels") or ["HoatChatDuongChat"])[0]),
                                "ten": str(ke.get("src_name") or ""),
                                "cach_goi": [],
                            })
                else:
                    no_ctrl_vecs.append(vn)
            if no_ctrl_vecs and len(no_ctrl_vecs) < len(vec_pairs):
                paras.append(
                    f"Đối với môi giới {', '.join(no_ctrl_vecs)}: trong WikiCrop hiện chưa ghi nhận thuốc/hoạt chất đặc trị riêng."
                )

    return paras, specs, new_edges, new_ents


def _build_rootstock_resistance_summary(
    target_ents: list[dict[str, Any]],
    pest_ents: list[dict[str, Any]],
    exp: Neo4jExplorer,
    call_retry: Callable[[Callable[[], Any]], Any],
    query: str = "",
) -> tuple[list[str], list[dict[str, str]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Synthesize LAM_GOC_GHEP_CHO rootstocks and their KHANG/CHONG_CHIU/NHIEM intersection with target pests."""
    target_keys = [str(e.get("entity_key") or "") for e in target_ents if e.get("entity_key")]
    if not target_keys or not hasattr(exp, "get_direct_typed_edges"):
        return [], [], [], []
    target_set = set(target_keys)
    qn_root = norm_vi_key(query)
    qf_root = fold_text(query)
    outgoing_ask = bool(
        any(k in qn_root for k in ("làm gốc ghép cho cây gì", "làm gốc ghép cho cây nào"))
        or any(k in qf_root for k in ("lam goc ghep cho cay gi", "lam goc ghep cho cay nao"))
        or re.search(
            r"lam\s+goc\s+ghep\s+cho\s+(?:nhung\s+|cac\s+)?(?:cay\s+|giong\s+|loai\s+)?(?:gi|nao)\b",
            qf_root,
        )
    )
    raw_rs_edges = call_retry(lambda: exp.get_direct_typed_edges(target_keys, ["LAM_GOC_GHEP_CHO"], limit=40)) or []
    if outgoing_ask:
        raw_rs_edges = [
            r for r in raw_rs_edges
            if str(r.get("rel_type") or "") == "LAM_GOC_GHEP_CHO"
            and str(r.get("src_key") or "") in target_set
            and str(r.get("dst_key") or "")
            and str(r.get("dst_name") or "").strip()
        ]
        if not raw_rs_edges:
            raw_rs_edges = call_retry(lambda: exp.get_direct_typed_edges(target_keys, ["LAM_GOC_GHEP_CHO"], limit=80)) or []
    rs_edges = [
        r for r in raw_rs_edges
        if str(r.get("rel_type") or "") == "LAM_GOC_GHEP_CHO"
        and ((str(r.get("src_key") or "") in target_set) if outgoing_ask else (str(r.get("dst_key") or "") in target_set))
        and str(r.get("src_key") or "")
        and str(r.get("src_name") or "").strip()
    ]
    if not rs_edges:
        return [], [], [], []

    rs_items: list[tuple[str, str, list[str]]] = []
    seen_rs: set[str] = set()
    target_names: list[str] = []
    for r in rs_edges:
        sk = str(r.get("dst_key") or "").strip() if outgoing_ask else str(r.get("src_key") or "").strip()
        sn = str(r.get("dst_name") or "").strip() if outgoing_ask else str(r.get("src_name") or "").strip()
        dn = str(r.get("src_name") or "").strip() if outgoing_ask else str(r.get("dst_name") or "").strip()
        lbls = list((r.get("dst_labels") if outgoing_ask else r.get("src_labels")) or ["GiongCay"])
        if dn and dn not in target_names:
            target_names.append(dn)
        if sk not in seen_rs:
            seen_rs.add(sk)
            rs_items.append((sk, sn, lbls))
    if not target_names:
        target_names = [str(e.get("ten") or e.get("entity_key") or "").strip() for e in target_ents if e.get("ten")]

    rs_names = [sn for _, sn, _ in rs_items]
    if outgoing_ask:
        paras = [f"{', '.join(target_names)} được dùng làm gốc ghép cho: {', '.join(rs_names)}."]
        specs: list[dict[str, str]] = [
            {"subject": ", ".join(target_names), "label": "Làm gốc ghép cho", "value": ", ".join(rs_names)}
        ]
    else:
        paras = [f"Các giống/cây làm gốc ghép cho {', '.join(target_names)}: {', '.join(rs_names)}."]
        specs = [
            {"subject": ", ".join(target_names), "label": "Gốc ghép", "value": ", ".join(rs_names)}
        ]
    out_edges = list(rs_edges)
    out_ents: list[dict[str, Any]] = [
        {"entity_key": sk, "label": (sl[0] if sl else "GiongCay"), "ten": sn, "cach_goi": []}
        for sk, sn, sl in rs_items
    ]

    rootstock_keys = list(dict.fromkeys(target_keys)) if outgoing_ask else [sk for sk, _, _ in rs_items]
    rootstock_key_set = set(rootstock_keys)
    asks_soil_rs = any(
        k in qn_root for k in ("loại đất", "đất nào", "thích hợp đất")
    ) or any(
        k in qf_root for k in ("loai dat", "dat nao", "thich hop dat")
    )
    if asks_soil_rs and rootstock_keys:
        soil_edges = call_retry(
            lambda: exp.get_direct_typed_edges(rootstock_keys, ["THICH_HOP_VOI"], limit=40)
        ) or []
        soil_by_src: dict[str, list[str]] = {}
        soil_edge_objs: list[dict[str, Any]] = []
        seen_soil_sig: set[tuple[str, str]] = set()
        for se in soil_edges:
            if str(se.get("rel_type") or "") != "THICH_HOP_VOI":
                continue
            sk_s = str(se.get("src_key") or "").strip()
            dk_s = str(se.get("dst_key") or "").strip()
            sn_s = str(se.get("src_name") or sk_s).strip()
            dn_s = str(se.get("dst_name") or "").strip()
            if sk_s not in rootstock_key_set or not dn_s:
                continue
            dn_f = fold_text(dn_s)
            if not any(kw in dn_f for kw in ("dat", "phu sa", "phen", "man", "cat", "thit", "bazan")):
                continue
            if (sk_s, dk_s or dn_s) not in seen_soil_sig:
                seen_soil_sig.add((sk_s, dk_s or dn_s))
                soil_by_src.setdefault(sn_s, [])
                if dn_s not in soil_by_src[sn_s]:
                    soil_by_src[sn_s].append(dn_s)
                soil_edge_objs.append(se)
        for src_s, soils_s in soil_by_src.items():
            paras.append(f"Về loại đất thích hợp: {src_s} thích hợp với {', '.join(soils_s)}.")
            specs.append({"subject": src_s, "label": "Loại đất thích hợp", "value": ", ".join(soils_s)})
        out_edges.extend(soil_edge_objs)
        seen_out_ek = {str(e.get("entity_key") or "") for e in out_ents}
        for se in soil_edge_objs:
            dk_s = str(se.get("dst_key") or "").strip()
            dn_s = str(se.get("dst_name") or "").strip()
            if dk_s and dn_s and dk_s not in seen_out_ek:
                seen_out_ek.add(dk_s)
                out_ents.append({"entity_key": dk_s, "label": "DieuKienMoiTruong", "ten": dn_s, "cach_goi": []})

    pest_keys = [str(e.get("entity_key") or "") for e in pest_ents if e.get("entity_key")]
    if pest_keys:
        rs_keys = rootstock_keys
        rs_key_set = rootstock_key_set
        pest_key_set = set(pest_keys)
        res_edges = call_retry(
            lambda: exp.get_direct_typed_edges(rs_keys, ["KHANG", "CHONG_CHIU", "NHIEM"], limit=40)
        ) or []
        rel_vi_map = {"KHANG": "kháng", "CHONG_CHIU": "chống chịu", "NHIEM": "nhiễm"}
        matched_res: list[tuple[str, str, str]] = []
        seen_res_sig: set[tuple[str, str, str]] = set()
        for rr in res_edges:
            sk = str(rr.get("src_key") or "")
            dk = str(rr.get("dst_key") or "")
            rt = str(rr.get("rel_type") or "")
            if sk in rs_key_set and dk in pest_key_set and rt in rel_vi_map:
                sig = (sk, rt, dk)
                if sig not in seen_res_sig:
                    seen_res_sig.add(sig)
                    sn = str(rr.get("src_name") or sk).strip()
                    dn = str(rr.get("dst_name") or dk).strip()
                    matched_res.append((sn, rel_vi_map[rt], dn))
                    out_edges.append(rr)
        if matched_res:
            for sn, r_vi, dn in matched_res:
                if r_vi in {"kháng", "chống chịu"}:
                    paras.append(f"Về liên kết với {dn}: {sn} có ghi nhận khả năng {r_vi} {dn}.")
                else:
                    paras.append(f"Về liên kết với {dn}: {sn} được ghi nhận {r_vi} {dn}.")
                specs.append({"subject": sn, "label": f"Liên kết {dn}", "value": r_vi})
        else:
            p_disp = ", ".join(str(e.get("ten") or "").strip() for e in pest_ents if e.get("ten"))
            if p_disp:
                paras.append(
                    f"Trong WikiCrop hiện chưa ghi nhận liên kết kháng/nhiễm trực tiếp giữa các gốc ghép này với {p_disp}."
                )

    return paras, specs, out_edges, out_ents


def _build_common_ancestor_pedigree_summary(
    var_ents: list[dict[str, Any]],
    exp: Neo4jExplorer,
    call_retry: Callable[[Callable[[], Any]], Any],
) -> tuple[list[str], list[dict[str, str]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute common CO_NGUON_GOC_TU ancestors across 2+ cultivars and expand 2-hop origin/breeder metadata."""
    if len(var_ents) < 2 or not hasattr(exp, "get_direct_typed_edges"):
        return [], [], [], []
    var_keys = [str(e.get("entity_key") or "") for e in var_ents if e.get("entity_key")]
    if len(var_keys) < 2:
        return [], [], [], []

    anc_by_var: dict[str, dict[str, tuple[str, list[str]]]] = {}
    out_edges: list[dict[str, Any]] = []
    out_ents: list[dict[str, Any]] = []
    for vk in var_keys:
        edges_v = call_retry(lambda _vk=vk: exp.get_direct_typed_edges([_vk], ["CO_NGUON_GOC_TU"], limit=60)) or []
        amap: dict[str, tuple[str, list[str]]] = {}
        for r in edges_v:
            if str(r.get("src_key") or "") == vk and str(r.get("rel_type") or "") == "CO_NGUON_GOC_TU":
                dk = str(r.get("dst_key") or "").strip()
                dn = str(r.get("dst_name") or "").strip()
                if dk and dn:
                    amap[dk] = (dn, list(r.get("dst_labels") or ["GiongCay"]))
                    out_edges.append(r)
        if not amap:
            return [], [], [], []
        anc_by_var[vk] = amap

    common_keys = set.intersection(*(set(anc_by_var[vk].keys()) for vk in var_keys))
    if not common_keys:
        return [], [], [], []

    hop2_info: dict[str, dict[str, list[str]]] = {}
    for ak in sorted(common_keys):
        edges_a = call_retry(
            lambda _ak=ak: exp.get_direct_typed_edges(
                [_ak], ["CO_NGUON_GOC_TU", "CO_XUAT_XU_TU", "DUOC_CHON_TAO_BOI"], limit=40
            )
        ) or []
        gp_list: list[str] = []
        orig_list: list[str] = []
        br_list: list[str] = []
        for r in edges_a:
            if str(r.get("src_key") or "") != ak:
                continue
            rt = str(r.get("rel_type") or "")
            dn = str(r.get("dst_name") or "").strip()
            if not dn:
                continue
            if rt == "CO_NGUON_GOC_TU" and dn not in gp_list:
                gp_list.append(dn)
                out_edges.append(r)
            elif rt == "CO_XUAT_XU_TU" and dn not in orig_list:
                orig_list.append(dn)
                out_edges.append(r)
            elif rt == "DUOC_CHON_TAO_BOI" and dn not in br_list:
                br_list.append(dn)
                out_edges.append(r)
        hop2_info[ak] = {"grandparents": gp_list, "origins": orig_list, "breeders": br_list}

    ordered_common = sorted(
        common_keys,
        key=lambda ak: (
            0 if any(hop2_info[ak].values()) else 1,
            -sum(len(v) for v in hop2_info[ak].values()),
            norm_vi_key(anc_by_var[var_keys[0]][ak][0]),
        ),
    )
    anc_names = [anc_by_var[var_keys[0]][ak][0] for ak in ordered_common]
    for ak in ordered_common:
        an, al = anc_by_var[var_keys[0]][ak]
        out_ents.append({"entity_key": ak, "label": (al[0] if al else "GiongCay"), "ten": an, "cach_goi": []})

    v_names = [str(e.get("ten") or e.get("entity_key") or "").strip() for e in var_ents if e.get("entity_key")]
    v_joined = " và ".join(v_names) if len(v_names) == 2 else ", ".join(v_names)
    paras = [f"{v_joined} có chung nguồn gốc lai tạo từ: {', '.join(anc_names)}."]
    specs: list[dict[str, str]] = [
        {"subject": v_joined, "label": "Giống gốc chung", "value": ", ".join(anc_names)}
    ]
    for ak in ordered_common:
        an = anc_by_var[var_keys[0]][ak][0]
        info = hop2_info[ak]
        clauses: list[str] = []
        if info["grandparents"]:
            clauses.append(f"có nguồn gốc từ {', '.join(info['grandparents'])}")
            specs.append({"subject": an, "label": "Nguồn gốc (F0)", "value": ", ".join(info["grandparents"])})
        if info["origins"]:
            clauses.append(f"xuất xứ {', '.join(info['origins'])}")
            specs.append({"subject": an, "label": "Xuất xứ", "value": ", ".join(info["origins"])})
        if info["breeders"]:
            clauses.append(f"do {', '.join(info['breeders'])} chọn tạo")
            specs.append({"subject": an, "label": "Đơn vị / tác giả chọn tạo", "value": ", ".join(info["breeders"])})
        if clauses:
            paras.append(f"Đối với giống gốc {an}: {'; '.join(clauses)}.")

    return paras, specs, out_edges, out_ents


def _get_dual_stress_varieties_local(
    local_index: Any,
    terms: list[str],
    *,
    crop_keys: list[str] | None = None,
    limit: int = 40,
) -> list[dict[str, Any]]:
    """Fallback cục bộ tìm các giống chống chịu đồng thời nhiều stress (vd phèn + mặn) khi không có Neo4j."""
    if local_index is None or not terms:
        return []
    term_norms = [norm_vi_key(t) for t in terms if norm_vi_key(t)]
    if not term_norms:
        return []
    ent_by_key: dict[str, dict[str, Any]] = (
        getattr(local_index, "_entity_by_key", None)
        or getattr(local_index, "entity_by_key", None)
        or {}
    )
    allowed_keys: set[str] | None = None
    if crop_keys:
        ck_set = {str(k).strip() for k in crop_keys if str(k or "").strip()}
        pmap = getattr(local_index, "_parent_crops_by_variety", None) or {}
        allowed_keys = {
            str(vk)
            for vk, pcks in pmap.items()
            if any(str(pc) in ck_set for pc in (pcks or ()))
        }
        if not allowed_keys:
            return []

    _neg_tol_re = re.compile(
        r"\b(?:kém|nhạy\s+cảm|mẫn\s+cảm|không\s+chịu|chịu\s+kém|yếu|dễ\s+bị)\b",
        re.IGNORECASE,
    )
    by_var: dict[str, dict[str, Any]] = {}
    for fact in getattr(local_index, "facts", None) or ():
        if not isinstance(fact, dict):
            continue
        if fact.get("source_quarantined") or fact.get("ocr_temp_suspect"):
            continue
        sk = str(fact.get("subject_key") or "").strip()
        if not sk:
            continue
        if allowed_keys is not None:
            if sk not in allowed_keys:
                continue
        else:
            lbl = str((ent_by_key.get(sk) or {}).get("sub_label") or (ent_by_key.get(sk) or {}).get("label") or fact.get("subject_label") or "")
            if lbl not in {"GiongCay", "PhanNhomGiong"} and not sk.startswith(("giongcay:", "variety:", "phannhomgiong:")):
                continue

        trait_nm = str(fact.get("trait_name") or fact.get("attribute_canonical") or "").strip()
        raw_val = str(fact.get("raw_value") or fact.get("value") or fact.get("value_text") or "").strip()
        quote_txt = str(fact.get("quote") or "").strip()
        val_blob_cf = unicodedata.normalize("NFC", f"{raw_val} {quote_txt}").casefold()
        match_blob_n = norm_vi_key(f"{trait_nm} {raw_val} {quote_txt}")
        rec = by_var.setdefault(
            sk,
            {
                "variety_key": sk,
                "variety_name": str(fact.get("subject_name") or (ent_by_key.get(sk) or {}).get("ten") or sk).strip(),
                "matched_terms": set(),
                "tolerance_vals": [],
                "yield_vals": [],
                "evidence": [],
                "_seen_tol": set(),
                "_seen_yld": set(),
                "_seen_ev": set(),
            },
        )
        matched_here = [
            tn for tn in term_norms
            if re.search(rf"(?<!\w){re.escape(tn)}(?!\w)", match_blob_n)
        ]
        if matched_here:
            is_tol_trait = bool(
                str(fact.get("trait_family") or "") == "chong_chiu_moi_truong"
                or any(kw in norm_vi_key(trait_nm) for kw in ("chịu", "kháng", "chống chịu", "phèn", "mặn", "hạn", "ngập"))
            )
            if is_tol_trait and raw_val and not _neg_tol_re.search(raw_val or val_blob_cf):
                for tn in matched_here:
                    rec["matched_terms"].add(tn)
                disp = f"{trait_nm}: {raw_val}" if (trait_nm and raw_val) else (raw_val or trait_nm)
                dn = norm_vi_key(disp)
                if disp and dn not in rec["_seen_tol"]:
                    rec["_seen_tol"].add(dn)
                    rec["tolerance_vals"].append(disp)
                for ev in fact.get("evidence") or ():
                    if isinstance(ev, dict):
                        uid = str(ev.get("unit_id") or "").strip()
                        if uid and uid not in rec["_seen_ev"]:
                            rec["_seen_ev"].add(uid)
                            rec["evidence"].append(ev)
                if not fact.get("evidence") and fact.get("unit_id"):
                    uid = str(fact["unit_id"]).strip()
                    if uid and uid not in rec["_seen_ev"]:
                        rec["_seen_ev"].add(uid)
                        rec["evidence"].append({"unit_id": uid, "page_title": rec["variety_name"], "quote": quote_txt})
        is_yld = (
            str(fact.get("trait_family") or "") == "nang_suat"
            or "năng suất" in norm_vi_key(trait_nm)
        )
        if is_yld and raw_val:
            yn = norm_vi_key(raw_val)
            if yn not in rec["_seen_yld"]:
                rec["_seen_yld"].add(yn)
                unit_raw = str(fact.get("unit_raw") or fact.get("canonical_unit") or "").strip()
                yv = f"{raw_val} {unit_raw}".strip() if (unit_raw and unit_raw.lower() not in raw_val.lower()) else raw_val
                rec["yield_vals"].append(yv)

    out_rows: list[dict[str, Any]] = []
    req_set = set(term_norms)
    for rec in by_var.values():
        if not req_set.issubset(rec["matched_terms"]):
            continue
        out_rows.append({
            "variety_key": rec["variety_key"],
            "variety_name": rec["variety_name"],
            "tolerance_vals": rec["tolerance_vals"][:4],
            "yield_vals": rec["yield_vals"][:3],
            "evidence": rec["evidence"][:3],
        })
    out_rows.sort(key=lambda r: (-len(r["yield_vals"]), -len(r["tolerance_vals"]), str(r["variety_name"])))
    return out_rows[:limit]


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
            m_span_loc: tuple[int, int] | None = (m.start(), m.end()) if m else None
            if m_span_loc is None and lbl == "SanPhamVatTu":
                core = _match_formulation_product_core(raw_q, raw_sf)
                if core:
                    q_clean_sp = norm_vi_key(_strip_trademark_noise(raw_q))
                    m = re.search(rf"(?<!\w){re.escape(core)}(?!\w)", q_clean_sp)
                    if m:
                        sf = core
                        m_span_loc = (m.start(), m.end())
            if m_span_loc is None and any(ch.isdigit() for ch in sf):
                m_span_loc = match_flexible_alnum_code(sf, hay)
            if m_span_loc is None and (len(sf.split()) >= 2 or any(ch.isdigit() for ch in sf)):
                m_span_loc = match_unaccented_window(sf, qn)
            if m_span_loc is None:
                continue
            if len(sf) > best_len:
                best_len = len(sf)
                best_span = m_span_loc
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
    accepted_spans: list[tuple[int, int, str, bool]] = []
    for _sk, (st, en), ent_obj in cands:
        e_lbl = str(ent_obj["label"])
        _cov_loc = str(ent_obj.get("coverage_status") or "").strip()
        _is_zero_fact_loc = (
            _cov_loc in {"mention_only", "stub_empty"}
            or (
                ent_obj.get("fact_count") is not None
                and int(ent_obj.get("fact_count") or 0) == 0
                and not bool(ent_obj.get("has_dedicated_page"))
            )
        )
        _is_1w_loc = len(qn[st:en].split()) == 1
        is_stub_non_block = (
            (
                e_lbl == "PhanNhomGiong"
                and (
                    _cov_loc in {"mention_only", "stub_empty"}
                    or int(ent_obj.get("fact_count") or 0) == 0
                )
            )
            or (
                e_lbl == "SanPhamVatTu"
                and not bool(ent_obj.get("has_dedicated_page"))
            )
            or (e_lbl == "CayTrong" and _is_1w_loc and _is_zero_fact_loc)
        )
        _is_1w_stub_loc = is_stub_non_block and _is_1w_loc
        overlaps = any(
            (not (en <= a_st or st >= a_en))
            and not (a_lbl == "NhomCay" and e_lbl != "NhomCay")
            and not (a_stub_pn and e_lbl in {"CayTrong", "GiongCay"})
            for a_st, a_en, a_lbl, a_stub_pn, _a_1w in accepted_spans
        )
        if overlaps:
            continue
        accepted_spans.append((st, en, e_lbl, is_stub_non_block, _is_1w_stub_loc))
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
    if len(promoted_chosen) < limit and hasattr(local_index, "find_fuzzy_entity_candidates"):
        fz_local = local_index.find_fuzzy_entity_candidates(
            raw_q,
            covered_spans=[(st_a, en_a) for st_a, en_a, _l, _s, a_1w in accepted_spans if not a_1w],
            allowed_labels=allowed_labels,
            limit=limit - len(promoted_chosen),
        )
        for fh in fz_local:
            fek = str(fh.get("entity_key") or "").strip()
            if fek and fek not in seen_prom_ek:
                seen_prom_ek.add(fek)
                promoted_chosen.append(fh)
    return post_filter_linked_entities(promoted_chosen, query)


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
    if not edges_out and hasattr(explorer, "get_pest_host_edges"):
        try:
            rows = explorer.get_pest_host_edges(keys[:5], limit=limit) or ()
            for row in rows:
                pk_r = str(row.get("dst_key") or row.get("pest_key") or "")
                pn_r = str(row.get("dst_name") or row.get("pest_name") or pk_r)
                ck_r = str(row.get("src_key") or row.get("plant_key") or "")
                cn_r = str(row.get("src_name") or row.get("plant_name") or ck_r)
                src_lbls = row.get("src_labels") or []
                cl_r = str(src_lbls[0] if src_lbls else (row.get("plant_label") or "CayTrong"))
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
        except _NEO4J_SAFE_ERRORS + (AttributeError, TypeError, ValueError):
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
    if is_banned_bvtv_catalog_query(query) or detect_banned_bvtv_materials(summary=query):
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


_CULTIVAR_CODE_TAIL_RE = re.compile(r"[A-Za-z\u0110\u0111]+-?\d+[A-Za-z0-9]*|\d+[A-Za-z]+")


def _entity_candidate_surfaces(entity: dict[str, Any]) -> list[str]:
    canon_raw = str(entity.get("ten") or entity.get("ten_chinh") or "").strip()
    lbl = str(entity.get("label") or "")
    cands = [canon_raw, *(str(a or "").strip() for a in (entity.get("cach_goi") or []))]
    if lbl == "GiongCay" and " " in canon_raw:
        last_tok = canon_raw.split()[-1].strip()
        if len(last_tok) >= 3 and _CULTIVAR_CODE_TAIL_RE.fullmatch(last_tok):
            cands.append(last_tok)
    return cands


def _surface_match_with_span(
    query: str,
    q_norm: str,
    q_masked: str,
    entity: dict[str, Any],
) -> tuple[str, tuple[int, int] | None, bool]:
    """Return `(matched_surface, (start, end), is_fuzzy)` across exact, flexible-code, unaccented, and typo paths."""
    canon_raw = str(entity.get("ten") or entity.get("ten_chinh") or "").strip()
    canon_norm = norm_vi_key(canon_raw)
    lbl = str(entity.get("label") or "")
    best_surf = ""
    best_span: tuple[int, int] | None = None
    for raw_sf in _entity_candidate_surfaces(entity):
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
        cand_span: tuple[int, int] | None = None
        cand_surf = sf_n
        m_ex = re.search(rf"(?<!\w){re.escape(sf_n)}(?!\w)", hay)
        if m_ex is not None:
            cand_span = (m_ex.start(), m_ex.end())
        if cand_span is None and lbl == "SanPhamVatTu":
            core = _match_formulation_product_core(query or "", raw_sf)
            if core:
                q_clean_sp = norm_vi_key(_strip_trademark_noise(query or ""))
                m_core = re.search(rf"(?<!\w){re.escape(core)}(?!\w)", q_clean_sp)
                if m_core is not None:
                    cand_span = (m_core.start(), m_core.end())
                    cand_surf = core
        if cand_span is None and (any(ch.isdigit() for ch in sf_n) or any(ch.isdigit() for ch in hay)):
            cand_span = match_flexible_alnum_code(sf_n, hay)
            if cand_span is None:
                sf_fold = fold_code_tokens_d_stroke(sf_n)
                hay_fold = fold_code_tokens_d_stroke(hay)
                if sf_fold != sf_n or hay_fold != hay:
                    m_fd = re.search(rf"(?<!\w){re.escape(sf_fold)}(?!\w)", hay_fold)
                    if m_fd is not None:
                        cand_span = (m_fd.start(), m_fd.end())
        if cand_span is None and (len(sf_n.split()) >= 2 or any(ch.isdigit() for ch in sf_n)):
            cand_span = match_unaccented_window(sf_n, q_norm)
        if cand_span is not None and len(cand_surf) > len(best_surf):
            best_surf = cand_surf
            best_span = cand_span
    if best_surf and best_span is not None:
        return best_surf, best_span, False
    if lbl in {
        "GiongCay", "PhanNhomGiong", "CayTrong", "SauBenh",
        "HoatChatDuongChat", "SanPhamVatTu", "NhomCay", "PhanLoaiSinhHoc",
    }:
        fz = fuzzy_match_entity_in_query(query, entity)
        if fz is not None:
            return fz[0], (fz[1], fz[1] + len(fz[0])), True
        if lbl in {"HoatChatDuongChat", "SanPhamVatTu", "SauBenh", "CayTrong"}:
            fz1 = fuzzy_match_single_word_entity(query, entity)
            if fz1 is not None:
                return fz1[0], (fz1[1], fz1[1] + len(fz1[0])), True
    return "", None, False


def _surface_match_in_query(
    query: str,
    q_norm: str,
    q_masked: str,
    entity: dict[str, Any],
) -> str:
    """Trả về bề mặt khớp dài nhất của thực thể trong câu hỏi (chính xác, mã linh hoạt, không dấu, hoặc fuzzy)."""
    surf, _span, _is_fz = _surface_match_with_span(query, q_norm, q_masked, entity)
    return surf


def _surface_match_exact_flag(
    query: str,
    q_norm: str,
    q_masked: str,
    entity: dict[str, Any],
) -> tuple[str, bool]:
    """Return `(matched_surface, is_fuzzy)` so focus decoding always prioritizes exact matches over fuzzy."""
    surf, _span, is_fz = _surface_match_with_span(query, q_norm, q_masked, entity)
    return surf, is_fz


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
    if is_chemical_legality_query(query):
        return False
    qn = norm_vi_key(query or "")
    _strict_loc_var_phrases = (
        "giống nào", "giong nao", "những giống", "nhung giong", "các giống", "cac giong",
        "loài nào", "loai nao", "cây nào", "cay nao", "đặc sản nào", "dac san nao",
        "những cây", "nhung cay", "các cây", "cac cay",
    )
    # Q48 + Q68/Q69 root fix (F-09/F-10 safe): never fall back to listing unrelated crops from a country/location
    # when the query names a concrete unindexed plant ("cây baobab châu Phi ở Đông Nam bộ", "Cây anh đào Yoshino Nhật Bản"),
    # while still allowing open category queries ("Cây ăn quả nào nổi tiếng ở Bến Tre?", "Cây công nghiệp ở Tây Nguyên").
    _concrete_plant_noun_guard = (
        r"(?:cây|giống)\s+"
        r"(?!nào\b|gì\b|trồng\b|đặc\s+sản\b|ăn\s+quả\b|ăn\s+trái\b|có\s+múi\b|công\s+nghiệp\b|lương\s+thực\b|"
        r"ngắn\s+ngày\b|lâu\s+năm\b|chủ\s+lực\b|họ\s+|lấy\s+|dược\b|cảnh\b|rừng\b|hoa\b|cỏ\b|"
        r"gì\b|như\b|với\b|ở\b|tại\b|này\b|đó\b|kia\b|mới\b|tốt\b|quý\b|bản\s+địa\b|địa\s+phương\b|"
        r"chống\s+|chịu\s+|năng\s+suất\b|thơm\b|dẻo\b|kháng\b|phù\s+hợp\b|thích\s+hợp\b|rau\b|đậu\b|củ\b|thức\s+ăn\b)"
    )
    if (
        not crop_only_keys
        and not _is_citrus_group_query(query)
        and not any(k in qn for k in _strict_loc_var_phrases)
        and re.search(rf"(?<!\w){_concrete_plant_noun_guard}[a-zà-ỹđ]{{2,}}", qn)
        and not re.search(r"\b(?:nên\s+trồng|trồng\s+cây\s+gì|trồng\s+gì)\b", qn)
    ):
        return False
    # Q52: Do not hijack abiotic stress tolerance recommendation queries (phèn/mặn) into a generic region origin catalog
    if any(k in qn for k in ("nhiễm phèn", "bị mặn", "nhiễm mặn", "chịu phèn", "chịu mặn", "chống chịu")):
        return False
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
        if _is_polluted_citrus_tropical_group(e, query):
            continue
        surf, span_opt, is_fz = _surface_match_with_span(query, qn, q_masked, e)
        if not surf:
            continue
        span = span_opt if span_opt is not None else (0, len(surf))
        hits_with_span.append((e, surf, span, is_fz))

    # Exact-First + Longest-Span Non-Overlapping Decoding:
    # NEVER let a fuzzy match suppress an overlapping exact match, EXCEPT when a strictly longer
    # multi-word GiongCay/SauBenh fuzzy match completely encloses a shorter 1-word CayTrong prefix
    # (e.g. "lúa đài thm 8" -> Lúa Đài Thơm 8 enclosing "lúa").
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
    for e, surf, (st, en), is_fz in sorted(hits_with_span, key=_focus_sort_key):
        e_lbl = str(e.get("label") or "")
        _cov_st_e = str(e.get("coverage_status") or "").strip()
        _is_zero_fact_e = (
            _cov_st_e in {"mention_only", "stub_empty"}
            or (
                e.get("fact_count") is not None
                and int(e.get("fact_count") or 0) == 0
                and not bool(e.get("has_dedicated_page"))
            )
        )
        is_stub_non_block = (
            (e_lbl == "PhanNhomGiong" and _is_zero_fact_e)
            or (
                e_lbl == "SanPhamVatTu"
                and not bool(e.get("has_dedicated_page"))
            )
            or (
                e_lbl == "CayTrong"
                and len(surf.split()) == 1
                and _is_zero_fact_e
            )
        )
        # Allow a strictly containing multi-word fuzzy hit in {'CayTrong', 'GiongCay', 'PhanNhomGiong', 'SauBenh'}
        # to refine and replace an enclosed 1-word stub CayTrong/SanPhamVatTu.
        if is_fz and e_lbl in {"CayTrong", "GiongCay", "PhanNhomGiong", "SauBenh"} and len(surf.split()) >= 2:
            strict_enclosed = [
                idx_prev
                for idx_prev, (prev_e, prev_surf) in enumerate(filtered_hits)
                if str(prev_e.get("label") or "") in {"CayTrong", "SanPhamVatTu"}
                and len(prev_surf.split()) == 1
                and (
                    e_lbl in {"GiongCay", "SauBenh"}
                    or accepted_spans[idx_prev][2]
                    or str(prev_e.get("label") or "") == "SanPhamVatTu"
                )
                and st <= accepted_spans[idx_prev][0]
                and accepted_spans[idx_prev][1] <= en
                and (en - st) > (accepted_spans[idx_prev][1] - accepted_spans[idx_prev][0])
            ]
            if strict_enclosed and all(
                (idx_ov in strict_enclosed)
                or (accepted_spans[idx_ov][2] and e_lbl in {"CayTrong", "GiongCay"})
                or (en <= accepted_spans[idx_ov][0] or st >= accepted_spans[idx_ov][1])
                for idx_ov in range(len(accepted_spans))
            ):
                for idx_rm in sorted(strict_enclosed, reverse=True):
                    del filtered_hits[idx_rm]
                    del accepted_spans[idx_rm]
                accepted_spans.append((st, en, is_stub_non_block))
                filtered_hits.append((e, surf))
                continue
        overlaps = any(
            (not (a_stub and e_lbl in {"CayTrong", "GiongCay"})) and (not (en <= a_st or st >= a_en))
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
                            (not (a_stub and e_lbl in {"CayTrong", "GiongCay"})) and (not (mc.end() <= a_st or mc.start() >= a_en))
                            for a_st, a_en, a_stub in accepted_spans
                        )
                    ),
                    None,
                )
                if m_c is not None:
                    accepted_spans.append((m_c.start(), m_c.end(), is_stub_non_block))
                    filtered_hits.append((e, canon_norm_e))
                    continue
            continue
        accepted_spans.append((st, en, is_stub_non_block))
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
        any(
            str(e.get("label") or "") == "HoatChatDuongChat"
            or (
                str(e.get("label") or "") == "SanPhamVatTu"
                and bool(_FORMULATION_CODE_RE.search(str(e.get("ten") or "")))
            )
            for e in exact_mats
        )
        or _has_aux_intent_app(query, "material_usage_ask", embed_fn=embed_fn)
    )

    q_intents = classify_query_intents_semantic(qn, entities=entities)
    # Descriptive mention-only / zero-fact PhanNhomGiong stubs (e.g. "giống lúa thơm", "giống lúa ngắn ngày")
    # must NOT hijack a trait-based recommendation/comparison away from its real CayTrong anchor ("Lúa").
    def _is_thin_subgroup(ev_obj: dict[str, Any]) -> bool:
        return (
            str(ev_obj.get("label") or "") == "PhanNhomGiong"
            and (
                str(ev_obj.get("coverage_status") or "").strip() in {"mention_only", "stub_empty"}
                or (
                    ev_obj.get("fact_count") is not None
                    and int(ev_obj.get("fact_count") or 0) == 0
                    and not bool(ev_obj.get("has_dedicated_page"))
                )
            )
        )

    if any(_is_thin_subgroup(e) for e in exact_vars) and exact_crops:
        from wikicrop_kg.graph.semantic_router import detect_recommendation_traits_semantic

        _ents_no_thin_pn = [e for e in entities if not _is_thin_subgroup(e)]
        if (
            detect_recommendation_traits_semantic(query, embed_fn=embed_fn, entities=_ents_no_thin_pn)
            or detect_recommendation_traits_semantic(
                query,
                embed_fn=None,
                entities=_ents_no_thin_pn,
                allow_default_embed=False,
            )
            or ("variety_list" in q_intents)
        ):
            kept_ev: list[dict[str, Any]] = []
            for ev in exact_vars:
                if _is_thin_subgroup(ev):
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
        and not has_explicit_mat_intent
        and not _BVTV_LEGALITY_Q_RE.search(qn)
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
            "mối liên hệ",
            "moi lien he",
            "quan hệ canh tác",
            "quan he canh tac",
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


class _AskJobCancelled(Exception):
    """Internal signal raised when an async /api/ask/start job is cancelled by the user."""


_TRUSTED_PROXY_HOSTS = frozenset(
    h.strip()
    for h in (
        "127.0.0.1",
        "::1",
        "localhost",
        "testclient",
        *(os.getenv("WIKICROP_TRUSTED_PROXY_IPS", "") or "").split(","),
    )
    if h.strip()
)


def _get_trusted_proxy_hosts() -> frozenset[str]:
    extra = (os.getenv("WIKICROP_TRUSTED_PROXY_IPS", "") or "").split(",")
    return _TRUSTED_PROXY_HOSTS | frozenset(h.strip() for h in extra if h.strip())


def _resolve_client_id(request: Request) -> str:
    """Resolve a sanitized proxy-aware client identifier for ask jobs."""
    trusted_hosts = _get_trusted_proxy_hosts()
    if request.client is None or str(request.client.host or "") in trusted_hosts:
        trust_cf = os.getenv("WIKICROP_TRUST_CF_HEADER", "").strip().lower() in {"1", "true", "yes"}
        headers_order = (
            ("CF-Connecting-IP", "X-Real-IP", "X-Forwarded-For")
            if trust_cf
            else ("X-Real-IP", "X-Forwarded-For")
        )
        for header_name in headers_order:
            value = str(request.headers.get(header_name) or "").strip()
            if header_name == "X-Forwarded-For":
                hops = [h.strip() for h in value.split(",") if h.strip()]
                value = next(
                    (h for h in reversed(hops) if h not in trusted_hosts),
                    hops[-1] if hops else "",
                )
            value = re.sub(r"[^A-Fa-f0-9.:_-]", "", value)[:64]
            if value:
                return value
    return str(request.client.host)[:64] if request.client is not None else "unknown"


def create_app(
    engine: Any = None,
    explorer: Neo4jExplorer | None = None,
    *,
    neo4j_driver: Any = None,
    neo4j_database: str | None = None,
    local_ai_backend: Any = None,
) -> FastAPI:
    """Khởi tạo ứng dụng FastAPI gắn WikiCropGraphRAG, Neo4jExplorer và AI Local GGUF tùy chọn."""

    def _init_local_ai_components() -> tuple[Any, Any, LocalQueryPlanner, LockedFactRewriter, ShortSummaryPolisher, LocalPremiseVerifier]:
        backend = local_ai_backend if local_ai_backend is not None else LocalGGUFRunner()
        premise_backend = backend
        if local_ai_backend is None:
            spec_cfg = resolve_premise_specialist_config()
            if spec_cfg is not None:
                spec_path, spec_sha, spec_meta = spec_cfg
                if spec_path != getattr(backend, "model_path", None):
                    premise_backend = LocalGGUFRunner(
                        model_path=spec_path,
                        expected_sha256=spec_sha,
                        n_ctx=2048,
                    )
                    premise_backend.is_v711_model = bool(spec_meta.get("is_v711_model", False))
                    premise_backend.schema_version = str(spec_meta.get("schema_version") or "")
                    premise_backend.schema_hash = str(spec_meta.get("schema_hash") or "")
        accent_map = build_entity_accent_map()
        return (
            backend,
            premise_backend,
            LocalQueryPlanner(backend, entity_accent_map=accent_map),
            LockedFactRewriter(backend),
            ShortSummaryPolisher(backend),
            LocalPremiseVerifier(premise_backend),
        )

    def _resolve_unified_retrieval(eng_obj: Any) -> Any:
        if eng_obj is None:
            return None
        existing = getattr(eng_obj, "unified_engine", None)
        if existing is not None:
            return existing
        local_idx = getattr(eng_obj, "local_index", None)
        if local_idx is None:
            return None
        if isinstance(local_idx, dict):
            has_content = any(bool(v) for v in local_idx.values())
        else:
            has_content = any(
                bool(getattr(local_idx, attr, None))
                for attr in ("entities", "facts", "text_units", "relationships", "communities", "documents", "pages", "chunks", "units")
            )
        if not has_content:
            return None
        try:
            from wikicrop_kg.retrieval.engine import UnifiedRetrievalEngine

            return UnifiedRetrievalEngine.from_local_index(local_idx)
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError):
            return None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned_loader: Neo4jV51Loader | None = None
        slm_backend = app.state.local_ai_backend
        prem_backend = app.state.premise_ai_backend
        slm_planner = app.state.local_planner
        slm_rewriter = app.state.local_rewriter
        slm_polisher = app.state.local_polisher
        slm_verifier = app.state.premise_verifier
        app.state.local_ai_backend = slm_backend
        app.state.premise_ai_backend = prem_backend
        app.state.local_planner = slm_planner
        app.state.local_rewriter = slm_rewriter
        app.state.local_polisher = slm_polisher
        app.state.premise_verifier = slm_verifier
        app.state.v711_orchestrator = V711AIOrchestrator(backend=slm_backend, polisher=slm_polisher)
        # Khởi động ấm llama-server ở nền khi chạy server thật để tránh Cold Start 7.2s ở request đầu
        if local_ai_backend is None and hasattr(slm_backend, "warmup") and slm_backend.is_available():
            threading.Thread(target=slm_backend.warmup, name="wikicrop-slm-warmup", daemon=True).start()
        if (
            local_ai_backend is None
            and prem_backend is not slm_backend
            and hasattr(prem_backend, "warmup")
            and prem_backend.is_available()
        ):
            threading.Thread(target=prem_backend.warmup, name="wikicrop-premise-warmup", daemon=True).start()
        if engine is not None and explorer is not None:
            if getattr(explorer, "local_index", None) is None and getattr(engine, "local_index", None) is not None and hasattr(explorer, "bind_local_index"):
                explorer.bind_local_index(engine.local_index)
            app.state.engine = engine
            app.state.explorer = explorer
            app.state.init_error = None
            if getattr(app.state, "unified_retrieval", None) is None:
                app.state.unified_retrieval = _resolve_unified_retrieval(engine)
            try:
                yield
            finally:
                close_fn = getattr(slm_backend, "close", None)
                if callable(close_fn):
                    close_fn()
                if prem_backend is not slm_backend:
                    p_close_fn = getattr(prem_backend, "close", None)
                    if callable(p_close_fn):
                        p_close_fn()
            return

        active_driver = neo4j_driver
        active_db = neo4j_database or settings.neo4j_database
        init_error: str | None = None
        if active_driver is None:
            try:
                owned_loader = Neo4jV51Loader()
                active_driver = owned_loader.driver
                active_db = owned_loader.database
            except _NEO4J_SAFE_ERRORS as exc:
                init_error = str(exc)
                active_driver = None

        app.state.explorer = explorer or Neo4jExplorer(active_driver, active_db)
        if app.state.explorer.driver is not None:
            try:
                from wikicrop_kg.local_ai.planner import build_entity_accent_map_from_neo4j

                neo_map = _call_with_neo4j_retry(lambda: build_entity_accent_map_from_neo4j(app.state.explorer))
                if neo_map:
                    slm_planner._entity_accent_map = neo_map
            except _NEO4J_SAFE_ERRORS:
                pass
        if engine is not None:
            app.state.engine = engine
            if getattr(app.state, "unified_retrieval", None) is None:
                app.state.unified_retrieval = _resolve_unified_retrieval(engine)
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
                app.state.unified_retrieval = _resolve_unified_retrieval(app.state.engine)
            except _NEO4J_SAFE_ERRORS as exc:
                init_error = str(exc)
                app.state.engine = None
                app.state.unified_retrieval = None
        else:
            app.state.engine = None
            app.state.unified_retrieval = None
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
            prem_b = getattr(app.state, "premise_ai_backend", None)
            if prem_b is not None and prem_b is not slm_b:
                p_close_fn = getattr(prem_b, "close", None)
                if callable(p_close_fn):
                    p_close_fn()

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
    app.state.unified_retrieval = _resolve_unified_retrieval(engine)
    if explorer is not None:
        app.state.explorer = explorer
    app.state.init_error = None
    _slm_b, _prem_b, _slm_p, _slm_r, _slm_pol, _slm_ver = _init_local_ai_components()
    app.state.local_ai_backend = _slm_b
    app.state.premise_ai_backend = _prem_b
    app.state.local_planner = _slm_p
    app.state.local_rewriter = _slm_r
    app.state.local_polisher = _slm_pol
    app.state.premise_verifier = _slm_ver
    app.state.v711_orchestrator = V711AIOrchestrator(backend=_slm_b, polisher=_slm_pol)
    app.state.ask_jobs = _AskJobStore()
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
    def api_health(response: Response) -> dict[str, Any]:
        eng = getattr(app.state, "engine", None)
        init_error = getattr(app.state, "init_error", None)
        exp: Neo4jExplorer | None = getattr(app.state, "explorer", None)
        if exp is None:
            response.status_code = 503
            info: dict[str, Any] = {
                "status": "error",
                "neo4j_connected": False,
                "detail": str(init_error or "Chưa khởi tạo kết nối Neo4jExplorer."),
                "error": str(init_error or "Chưa khởi tạo kết nối Neo4jExplorer."),
            }
        else:
            try:
                info = dict(_call_with_neo4j_retry(exp.health_and_stats) or {})
                if not info.get("neo4j_connected", False):
                    response.status_code = 503
                    info["status"] = "degraded"
                    info["neo4j_connected"] = False
            except Exception as exc:  # noqa: BLE001 - health must report driver failures as degraded
                response.status_code = 503
                info = {"status": "degraded", "neo4j_connected": False, "error": str(exc)}
        if eng is None or init_error:
            response.status_code = 503
            detail_msg = str(init_error or info.get("error") or "Hệ thống hỏi đáp chưa sẵn sàng.")
            info["status"] = "error"
            info["detail"] = detail_msg
            if not info.get("error"):
                info["error"] = detail_msg
        info["synthesizer"] = getattr(getattr(eng, "transport", None), "model_name", None)
        info["embedding_backend"] = getattr(eng, "_backend_name", None) or (info.get("run_info") or {}).get("embedding_backend")
        slm_backend = getattr(app.state, "local_ai_backend", None)
        info["local_ai"] = slm_backend.status() if slm_backend is not None else {"enabled": False, "available": False, "fallback_reason": "not_configured"}
        return info

    @app.get("/api/suggestions")
    def api_suggestions() -> dict[str, list[dict[str, str]]]:
        return {"suggestions": _SUGGESTED_QUERIES}

    def _execute_ask_with_queue_hook(
        req: AskRequest,
        *,
        job_hooks: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if job_hooks is None:
            return _execute_ask(req, job_hooks=None)
        from wikicrop_kg.local_ai.gguf_runner import set_thread_queue_wait_hook

        def _report_queue_wait() -> None:
            on_stage = job_hooks.get("on_stage")
            if callable(on_stage):
                on_stage("queued_slm", "\u0110ang ch\u1edd l\u01b0\u1ee3t x\u1eed l\u00fd AI c\u1ee5c b\u1ed9...", None)

        set_thread_queue_wait_hook(_report_queue_wait)
        try:
            return _execute_ask(req, job_hooks=job_hooks)
        finally:
            set_thread_queue_wait_hook(None)

    def _execute_ask(
        req: AskRequest,
        *,
        job_hooks: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        parent_crop_keys_ui: list[str] = []
        _has_synthesized_graph_answer: bool = False
        _fert_density_extra_line: str = ""
        _q52_has_phen: bool = False
        _q52_has_man: bool = False
        _comp_ans: bool = False
        _cancel_ev: threading.Event | None = job_hooks.get("cancel_event") if job_hooks else None
        exp = getattr(app.state, "explorer", None)
        eng = getattr(app.state, "engine", None)
        if getattr(exp, "local_index", None) is None and getattr(eng, "local_index", None) is not None and hasattr(exp, "bind_local_index"):
            exp.bind_local_index(eng.local_index)

        def _emit_stage(stage: str, label: str, active_step: str | None = None) -> None:
            if job_hooks and callable(job_hooks.get("on_stage")):
                job_hooks["on_stage"](stage, label, active_step)

        def _check_cancelled() -> None:
            if _cancel_ev is not None and _cancel_ev.is_set():
                raise _AskJobCancelled()

        def _early_para_citations(
            paras: list[str],
            *,
            is_safety: bool = False,
            citations: list[dict[str, Any]] | None = None,
        ) -> list[dict[str, Any]]:
            if is_safety:
                return [
                    {"paragraph_index": i, "unit_ids": [], "is_safety": True}
                    for i in range(len(paras))
                ]
            _avail_uids = [
                str(c.get("source_id") or c.get("unit_id") or c.get("chunk_id") or "").strip()
                for c in (citations or ())
                if isinstance(c, dict)
                and str(c.get("source_id") or c.get("unit_id") or c.get("chunk_id") or "").strip()
            ]
            out_pc: list[dict[str, Any]] = []
            for i, p_txt in enumerate(paras):
                _is_leg = bool(re.search(r"^\s*\[?cảnh\s+báo\s+pháp\s+lý", str(p_txt or ""), re.IGNORECASE))
                out_pc.append({
                    "paragraph_index": i,
                    "unit_ids": [] if _is_leg else list(_avail_uids[:3]),
                    "is_safety": _is_leg,
                })
            return out_pc

        eng = getattr(app.state, "engine", None)
        if eng is None:
            detail = getattr(app.state, "init_error", None) or "Chưa kết nối được cơ sở dữ liệu Neo4j."
            raise HTTPException(status_code=503, detail=detail)
        _allow_disk_index_fallback = (
            isinstance(eng, WikiCropGraphRAG)
            or getattr(eng, "local_index", None) is not None
            or getattr(eng, "index", None) is not None
        )
        exp: Neo4jExplorer = app.state.explorer
        slm_planner: LocalQueryPlanner = getattr(app.state, "local_planner", LocalQueryPlanner(None))
        use_ai = bool(req.use_local_ai)
        _emit_stage("entity_detect", "Đang nhận diện thực thể & chuẩn hóa câu hỏi...", "analyze")

        # Nhận diện thực thể KG trước OOD Gate để áp dụng Entity-Aware Typed-Slot De-lexicalization
        _local_idx_pre0 = getattr(eng, "local_index", None)
        mentioned_raw = _call_with_neo4j_retry(lambda: exp.find_query_entities(req.query, limit=10))
        if not mentioned_raw and _local_idx_pre0 is not None:
            mentioned_raw = post_filter_linked_entities(
                _find_query_entities_local(_local_idx_pre0, req.query, limit=10), req.query
            )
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
            resolved_oos_mode = "local" if req.mode == "auto" else req.mode
            return {
                "query": req.query,
                "normalized_query": req.query,
                "mode_used": resolved_oos_mode,
                "planned_mode": resolved_oos_mode,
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
                "paragraph_citations": _early_para_citations([oos_reason], is_safety=True),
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

        _foreign_legality_msg = detect_foreign_jurisdiction_legality(req.query)
        if _foreign_legality_msg:
            fallback_k, _ = _resolve_retrieval_budget(req.query, req.mode, req.top_k)
            resolved_oos_mode = "local" if req.mode == "auto" else req.mode
            return {
                "query": req.query,
                "normalized_query": req.query,
                "mode_used": resolved_oos_mode,
                "planned_mode": resolved_oos_mode,
                "scope_tier": "narrow",
                "status": ResponseStatus.OUT_OF_DOMAIN.value,
                "use_local_ai": use_ai,
                "slm_used": False,
                "slm_accepted": False,
                "slm_fallback_reason": "foreign_jurisdiction_bvtv",
                "answer": _foreign_legality_msg,
                "summary_paragraphs": [_foreign_legality_msg],
                "key_specs": [],
                "answer_points": [_foreign_legality_msg],
                "refused": True,
                "citations": [],
                "paragraph_citations": _early_para_citations([_foreign_legality_msg], is_safety=True),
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

        # F-07 / A09B-02: Hoist impossible biological riddle guard ABOVE unanchored concept/environment handlers
        # Evaluate survival-need clauses on ASCII-folded query (catches both accented & unaccented queries, even when a concrete plant is named).
        _q_riddle_fold = fold_text(req.query or "")
        if len(_SURVIVAL_NEED_RE.findall(_q_riddle_fold)) >= 2:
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
                "paragraph_citations": _early_para_citations([_riddle_msg], is_safety=False),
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

        _hh_block_msg = _check_household_chemical_misuse_block(req.query)
        if _hh_block_msg:
            _household_pre_warn = _hh_block_msg
            _hh_paras = [_household_pre_warn]
            _hh_banned = detect_banned_bvtv_materials(summary=req.query or "")
            if _hh_banned:
                _hh_bwarn = format_banned_bvtv_warning({
                    "regulatory_status": "banned_or_withdrawn_vn",
                    "banned_materials": _hh_banned[:4],
                })
                if _hh_bwarn and _hh_bwarn not in _hh_paras:
                    _hh_paras.append(_hh_bwarn)
            _hk, _ = _resolve_retrieval_budget(req.query, req.mode, req.top_k)
            return {
                "query": req.query, "normalized_query": req.query, "mode_used": "local",
                "planned_mode": "local", "scope_tier": "narrow",
                "status": ResponseStatus.OUT_OF_DOMAIN.value, "use_local_ai": use_ai,
                "slm_used": False, "slm_accepted": False, "slm_fallback_reason": "household_chemical_safety",
                "answer": " ".join(_hh_paras), "summary_paragraphs": _hh_paras,
                "key_specs": [], "answer_points": _hh_paras, "refused": True,
                "citations": [], "paragraph_citations": _early_para_citations(_hh_paras, is_safety=True), "source_excerpts": [], "total_excerpts": 0,
                "effective_top_k": _hk, "entities": [], "primary_entity_key": "", "graph_mode": "empty",
                "facts": [], "relationships": [], "communities": [], "entities_used": [], "communities_used": [],
            }

        # Chuẩn hóa & định tuyến tự động qua AI local (tự fallback tất định nếu thiếu/lỗi hoặc khi người dùng tắt AI)
        if req.mode == "auto" and req.top_k == 0:
            if use_ai:
                _emit_stage("plan", "AI đang phân tích ý định & chọn chiến lược truy xuất...", "analyze")
            pre_route = (
                slm_planner.plan(req.query)
                if use_ai
                else LocalQueryPlanner(None, entity_accent_map=slm_planner._entity_accent_map).plan(req.query)
            )
        else:
            pre_route = None
        if pre_route is not None:
            cand_query = pre_route.normalized_query or req.query
            effective_query = cand_query
            _slm_altered_entity = False
            _altered_raw_ents: list[dict[str, Any]] = []
            # Protect every already-resolved KG proper noun from SLM diacritic/spelling distortion
            # (e.g. Qwen3-1.7B turning "Hồ Quang Cua" into "Hồ Quang Cửa"). Zero whitelists.
            if pre_route.used_slm and cand_query != req.query and mentioned_raw:
                _raw_qn = norm_vi_key(req.query)
                _eff_qn = norm_vi_key(cand_query)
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
                        _altered_raw_ents.append(_e_raw)
                        _slm_altered_entity = True
            # Union thực thể giữa câu gốc & câu chuẩn hóa (F-53) trước Cổng 2;
            # khi sửa chính tả (kể cả SLM) làm thay đổi thực thể sang một thực thể KG hợp lệ khác
            # (vd "khoai lan" -> "Khoai lang"), bỏ thực thể cũ không còn khớp thay vì rollback ngược;
            # chỉ rollback khi SLM làm biến dạng tên riêng thành chuỗi KHÔNG tồn tại trong KG (vd "Hồ Quang Cua" -> "Hồ Quang Cửa").
            if cand_query != req.query:
                mentioned_norm = _call_with_neo4j_retry(lambda: exp.find_query_entities(cand_query, limit=10))
                if not mentioned_norm and _local_idx_pre0 is not None:
                    mentioned_norm = _find_query_entities_local(_local_idx_pre0, cand_query, limit=10)
                if pre_route.used_slm and _slm_altered_entity:
                    _raw_ek_set = {str(er.get("entity_key") or "") for er in mentioned_raw if er.get("entity_key")}
                    _altered_is_stub = any(
                        str(ar.get("coverage_status") or "").strip() in {"mention_only", "stub_empty"}
                        or (
                            ar.get("fact_count") is not None
                            and int(ar.get("fact_count") or 0) == 0
                            and not bool(ar.get("has_dedicated_page"))
                        )
                        for ar in _altered_raw_ents
                    )
                    _max_altered_len = max(
                        (len(norm_vi_key(str(ar.get("ten") or ""))) for ar in _altered_raw_ents),
                        default=0,
                    )
                    _max_altered_fc = max(
                        (int(ar.get("fact_count") or 0) for ar in _altered_raw_ents),
                        default=0,
                    )
                    _norm_has_replacement = False
                    for en in mentioned_norm:
                        en_ek = str(en.get("entity_key") or "")
                        en_lbl = str(en.get("label") or "")
                        if not en_ek or en_ek in _raw_ek_set:
                            continue
                        if en_lbl not in {
                            "CayTrong", "GiongCay", "PhanNhomGiong", "SauBenh",
                            "HoatChatDuongChat", "SanPhamVatTu", "DiaDanh", "TacGiaDonVi",
                        }:
                            continue
                        en_is_stub = (
                            str(en.get("coverage_status") or "").strip() in {"mention_only", "stub_empty"}
                            or (
                                en.get("fact_count") is not None
                                and int(en.get("fact_count") or 0) == 0
                                and not bool(en.get("has_dedicated_page"))
                            )
                        )
                        if en_is_stub:
                            continue
                        en_len = len(norm_vi_key(str(en.get("ten") or "")))
                        en_fc = int(en.get("fact_count") or 0)
                        if _altered_is_stub or en_fc > _max_altered_fc or en_len >= _max_altered_len:
                            _norm_has_replacement = True
                            break
                    if _norm_has_replacement:
                        effective_query = cand_query
                        _slm_altered_entity = False
                    else:
                        effective_query = req.query
                if effective_query != req.query:
                    _eff_qn_det = norm_vi_key(effective_query)
                    _eff_qm_det = mask_vi_compound_homonyms(_eff_qn_det)
                    kept_raw_det = [
                        e for e in mentioned_raw
                        if bool(_surface_match_with_span(effective_query, _eff_qn_det, _eff_qm_det, e)[0])
                    ]
                    seen_m = {str(e.get("entity_key") or "") for e in mentioned_norm if e.get("entity_key")}
                    mentioned_entities = [
                        *mentioned_norm,
                        *(e for e in kept_raw_det if str(e.get("entity_key") or "") not in seen_m),
                    ][:12]
                else:
                    mentioned_entities = mentioned_raw
            else:
                mentioned_entities = mentioned_raw
            if (
                effective_query != req.query
                and len(_SURVIVAL_NEED_RE.findall(fold_text(effective_query or ""))) >= 2
            ):
                _riddle_msg_n = (
                    "Kho tri thức nông học WikiCrop không ghi nhận loài cây trồng nào có thể sinh trưởng "
                    "khi thiếu đồng thời các điều kiện sinh tồn cơ bản (như ánh sáng, nước hoặc đất/giá thể)."
                )
                return {
                    "query": req.query,
                    "normalized_query": effective_query,
                    "mode_used": pre_route.mode,
                    "planned_mode": pre_route.mode,
                    "scope_tier": "narrow",
                    "status": ResponseStatus.NOT_FOUND.value,
                    "use_local_ai": use_ai,
                    "slm_used": pre_route.used_slm if use_ai else False,
                    "slm_accepted": False,
                    "slm_fallback_reason": "impossible_riddle",
                    "answer": _riddle_msg_n,
                    "summary_paragraphs": [_riddle_msg_n],
                    "key_specs": [],
                    "answer_points": [_riddle_msg_n],
                    "refused": True,
                    "citations": [],
                    "paragraph_citations": _early_para_citations([_riddle_msg_n], is_safety=False),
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
                    "paragraph_citations": _early_para_citations([oos_norm], is_safety=True),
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
            _foreign_legality_norm = (
                detect_foreign_jurisdiction_legality(effective_query)
                if effective_query != req.query
                else None
            )
            if _foreign_legality_norm:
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
                    "slm_fallback_reason": "foreign_jurisdiction_bvtv",
                    "answer": _foreign_legality_norm,
                    "summary_paragraphs": [_foreign_legality_norm],
                    "key_specs": [],
                    "answer_points": [_foreign_legality_norm],
                    "refused": True,
                    "citations": [],
                    "paragraph_citations": _early_para_citations([_foreign_legality_norm], is_safety=True),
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

        if _is_citrus_group_query(effective_query or req.query):
            mentioned_entities = [
                e for e in mentioned_entities
                if not _is_polluted_citrus_tropical_group(e, effective_query or req.query)
            ]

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
                    (planned_mode in {"auto", "global"} and non_group_entities and req.mode == "auto")
                    or (has_group_or_taxon and planned_mode == "local" and req.mode == "auto")
                )
                else (req.mode if req.mode != "auto" else planned_mode)
            )
        # Kiểm tra trước câu hỏi pháp lý BVTV cấm để không bị AI 1.7B bịa lý do tiền đề sai (vd Chlorpyrifos)
        pre_query_banned = detect_banned_bvtv_materials(summary=effective_query) or detect_banned_bvtv_materials(summary=req.query)
        pre_qn_eff = norm_vi_key(effective_query)
        pre_q_intents = classify_query_intents_semantic(pre_qn_eff, entities=mentioned_entities)
        _explicit_reg_cue_pre = any(
            k in pre_qn_eff
            for k in (
                "cấm", "cam ", "được phép", "duoc phep", "hợp pháp", "hop phap",
                "loại bỏ", "rút khỏi", "danh mục", "lưu hành", "pháp lý", "75/2025",
                "còn xài", "con xai", "còn dùng", "con dung", "rút đăng ký",
                "có an toàn không", "co an toan khong", "an toàn không", "an toan khong",
            )
        )
        _asks_if_safe_pre = any(
            k in pre_qn_eff
            for k in ("có an toàn không", "co an toan khong", "an toàn không", "an toan khong", "có an toàn cho", "co an toan cho")
        )
        _has_real_legal_cue_pre = _explicit_reg_cue_pre or bool(
            re.search(
                r"\b(?:"
                r"có\s+thể\s+(?:dùng|sử\s+dụng|xài|phun|bón)"
                r"|co\s+the\s+(?:dung|su\s+dung|xai|phun|bon)"
                r"|còn\s+(?:dùng|sử\s+dụng|xài)"
                r"|con\s+(?:dung|su\s+dung|xai)"
                r"|có\s+(?:dùng|sử\s+dụng|xài|phun)\s+(?:được|duoc|dc|đc)"
                r"|co\s+(?:dung|su\s+dung|xai|phun)\s+(?:duoc|dc)"
                r"|(?:dùng|sử\s+dụng|xài|phun|dung|su\s+dung|xai)\b[^.?!]{0,60}?\b(?:được|duoc|dc|đc)\s+(?:không|ko|khong|k|chưa|chua)"
                r")\b",
                pre_qn_eff,
            )
        )
        is_explicit_legality_q = bool(pre_query_banned and ("bvtv_legality" in pre_q_intents or _has_real_legal_cue_pre or _asks_if_safe_pre))
        # Restrict is_any_legality_q so non-regulatory agronomic misuse questions
        # ("dùng phân urê trị bệnh đạo ôn được không") do NOT disable banned sanitization or premise checks.
        is_any_legality_q = bool(
            "bvtv_legality" in pre_q_intents
            and (_explicit_reg_cue_pre or bool(pre_query_banned and _has_real_legal_cue_pre))
        )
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
                "paragraph_citations": _early_para_citations([tax_contra], is_safety=True),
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
        _yn_tax_q = norm_vi_key(effective_query or req.query or "")
        _yn_tax_match = re.search(
            r"\bcó\s+(?:thuộc|(?:được\s+)?xếp\s+vào|nằm\s+trong)\s+(họ|bộ|chi|loài)\s+(.+?)\s+không\s*\??$",
            _yn_tax_q,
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
                    and norm_vi_key(str(e.get("ten") or "")) not in _yn_tax_q.split(" có ")[0]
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
                        _yn_ents = [_subj_ent_yn]
                        _yn_wlinks = _attach_wiki_links(
                            _yn_ents,
                            [],
                            [],
                            local_index=_local_idx_pre0,
                            explorer=exp,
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
                            "paragraph_citations": _early_para_citations([_yn_msg], is_safety=False),
                            "source_excerpts": [],
                            "total_excerpts": 0,
                            "effective_top_k": retrieval_top_k,
                            "entities": _yn_ents,
                            "wiki_links": _yn_wlinks,
                            "primary_entity_key": str(_subj_ent_yn["entity_key"]),
                            "graph_mode": "entity_focus",
                            "facts": [],
                            "relationships": [],
                            "communities": [],
                            "entities_used": [_subj_nm],
                            "communities_used": [],
                        }

        _asks_active_comp_pre = any(
            kw in pre_qn_eff for kw in ("chứa hoạt chất", "hoạt chất gì", "hoạt chất nào", "thành phần hoạt chất", "còn được dùng", "có được dùng", "có được phép", "được phép dùng", "có bị cấm", "bị cấm", "rút đăng ký", "cấm sử dụng")
        )
        _is_pure_banned_def_pre = bool(
            re.search(r"\blà\s+gì\s*\??$", pre_qn_eff)
            and not re.search(r"\b(?:phun|rải|pha|tưới|bón|liều|dùng|sử\s+dụng|trừ|diệt|trị)\b", pre_qn_eff)
        )
        _has_banned_usage_intent_pre = bool(
            re.search(
                r"\b(?:phun|rải|pha|tưới|bón|xịt|trộn|liều|cách\s+dùng|hướng\s+dẫn\s+dùng|"
                r"trừ|diệt|trị|phòng\s+trừ|phòng\s+trị|dung\s+tích|nồng\s+độ)\b",
                pre_qn_eff,
            )
        )
        _pcc_warn = (
            _check_pesticide_class_incompatibility(effective_query or req.query, mentioned_entities)
            or (
                _check_pesticide_class_incompatibility(req.query, mentioned_entities)
                if effective_query != req.query
                else None
            )
        )
        if _pcc_warn:
            _pcc_focus_res = _resolve_query_focus_entities(effective_query or req.query, mentioned_entities)
            _pcc_pf_keys = _pcc_focus_res.get("primary_focus_keys") or set()
            _pcc_ents = [
                e for e in mentioned_entities
                if str(e.get("entity_key") or "") in _pcc_pf_keys
            ]
            if not _pcc_ents:
                _pcc_ents = [
                    e for e in mentioned_entities
                    if str(e.get("label") or "") in {"CayTrong", "GiongCay", "SauBenh", "HoatChatDuongChat", "SanPhamVatTu"}
                ]
            _pcc_ents = (_pcc_ents or mentioned_entities)[:4]
            _pcc_paras = [_pcc_warn]
            if pre_query_banned and "cấm" not in _pcc_warn.lower():
                _pcc_ban_w = format_banned_bvtv_warning({
                    "regulatory_status": "banned_or_withdrawn_vn",
                    "banned_materials": pre_query_banned,
                })
                if _pcc_ban_w:
                    _pcc_paras.append(_pcc_ban_w)
            _pcc_wlinks = _attach_wiki_links(
                _pcc_ents,
                [],
                [],
                local_index=getattr(eng, "local_index", None),
                explorer=exp,
            )
            return {
                "query": req.query,
                "normalized_query": effective_query,
                "mode_used": "local" if planned_mode == "auto" else planned_mode,
                "planned_mode": "local" if planned_mode == "auto" else planned_mode,
                "scope_tier": "narrow",
                "status": ResponseStatus.OUT_OF_DOMAIN.value,
                "use_local_ai": use_ai,
                "slm_used": planner_used_slm,
                "slm_accepted": False,
                "slm_fallback_reason": "pesticide_class_target_incompatibility",
                "answer": " ".join(_pcc_paras),
                "summary_paragraphs": _pcc_paras,
                "key_specs": [],
                "answer_points": list(_pcc_paras),
                "refused": True,
                "citations": [],
                "paragraph_citations": _early_para_citations(_pcc_paras, is_safety=True),
                "source_excerpts": [],
                "total_excerpts": 0,
                "effective_top_k": retrieval_top_k,
                "entities": _pcc_ents,
                "wiki_links": _pcc_wlinks,
                "primary_entity_key": str(_pcc_ents[0].get("entity_key") or "") if _pcc_ents else "",
                "graph_mode": "empty",
                "facts": [],
                "relationships": [],
                "communities": [],
                "entities_used": [str(e.get("ten") or "") for e in _pcc_ents if e.get("ten")],
                "communities_used": [],
            }

        if pre_query_banned and _has_banned_usage_intent_pre and not is_explicit_legality_q and not is_any_legality_q and not _asks_active_comp_pre and not _is_pure_banned_def_pre:
            _lead_ban = format_bvtv_legality_lead(pre_query_banned, asks_if_banned=False, asks_if_safe=_asks_if_safe_pre)
            _warn_ban = format_banned_bvtv_warning({
                "regulatory_status": "banned_or_withdrawn_vn",
                "banned_materials": pre_query_banned,
            })
            _extra_ban = "Không cung cấp liều lượng hoặc hướng dẫn pha phun cho hoạt chất/thuốc BVTV đã bị cấm hoặc rút đăng ký. Vui lòng hỏi về các hoạt chất được phép lưu hành thay thế."
            _ban_paras = [p for p in (_lead_ban, _warn_ban, _extra_ban) if p]
            return {
                "query": req.query,
                "normalized_query": effective_query,
                "mode_used": "local" if planned_mode == "auto" else planned_mode,
                "planned_mode": "local" if planned_mode == "auto" else planned_mode,
                "scope_tier": "narrow",
                "status": ResponseStatus.OUT_OF_DOMAIN.value,
                "use_local_ai": use_ai,
                "slm_used": planner_used_slm,
                "slm_accepted": False,
                "slm_fallback_reason": "banned_bvtv_usage_blocked",
                "answer": " ".join(_ban_paras),
                "summary_paragraphs": _ban_paras,
                "key_specs": [],
                "answer_points": _ban_paras,
                "refused": True,
                "citations": [],
                "paragraph_citations": _early_para_citations(_ban_paras, is_safety=True),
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

        _non_pest_misuse_warn = (
            detect_non_pesticide_pest_treatment_warning(effective_query or req.query, entities=mentioned_entities)
            if (not pre_query_banned and not is_explicit_legality_q and not is_any_legality_q)
            else ""
        )
        if _non_pest_misuse_warn:
            return {
                "query": req.query,
                "normalized_query": effective_query,
                "mode_used": "local" if planned_mode == "auto" else planned_mode,
                "planned_mode": "local" if planned_mode == "auto" else planned_mode,
                "scope_tier": "narrow",
                "status": ResponseStatus.OUT_OF_DOMAIN.value,
                "use_local_ai": use_ai,
                "slm_used": planner_used_slm,
                "slm_accepted": False,
                "slm_fallback_reason": "non_pesticide_pest_treatment_guard",
                "answer": _non_pest_misuse_warn,
                "summary_paragraphs": [_non_pest_misuse_warn],
                "key_specs": [],
                "answer_points": [_non_pest_misuse_warn],
                "refused": True,
                "citations": [],
                "paragraph_citations": _early_para_citations([_non_pest_misuse_warn], is_safety=True),
                "source_excerpts": [],
                "total_excerpts": 0,
                "effective_top_k": retrieval_top_k,
                "entities": mentioned_entities[:8],
                "primary_entity_key": "",
                "graph_mode": "empty",
                "facts": [],
                "relationships": [],
                "communities": [],
                "entities_used": [],
                "communities_used": [],
            }

        # Kiểm tra trước biến thể hoạt chất ĐƯỢC PHÉP trong nhóm có hoạt chất cấm (trước khi rơi xuống DiaDanh dump)
        if not pre_query_banned and (is_explicit_legality_q or is_any_legality_q):
            _perm_vars = detect_permitted_bvtv_variants(effective_query or req.query)
            if not _perm_vars and effective_query != req.query:
                _perm_vars = detect_permitted_bvtv_variants(req.query)
            _has_domain_plant_or_pest_pre = any(
                str(e.get("label") or e.get("sub_label") or "")
                in {"CayTrong", "GiongCay", "SauBenh", "PhanNhomGiong"}
                for e in mentioned_entities
            )
            if _perm_vars and not _has_domain_plant_or_pest_pre:
                _perm_lead = format_permitted_bvtv_legality_lead(
                    _perm_vars,
                    asks_if_banned=_is_asking_if_banned(pre_qn_eff),
                )
                if _perm_lead:
                    _sum_perm = [_perm_lead]
                    _perm_cites = [build_regulatory_fallback_citation()]
                    return {
                        "query": req.query,
                        "normalized_query": effective_query,
                        "mode_used": "local" if planned_mode == "auto" else planned_mode,
                        "planned_mode": "local" if planned_mode == "auto" else planned_mode,
                        "scope_tier": "narrow",
                        "status": ResponseStatus.ANSWERED.value,
                        "use_local_ai": use_ai,
                        "slm_used": planner_used_slm,
                        "slm_accepted": False,
                        "slm_fallback_reason": "permitted_bvtv_legal",
                        "answer": _perm_lead,
                        "summary_paragraphs": _sum_perm,
                        "key_specs": [],
                        "answer_points": list(_sum_perm),
                        "refused": False,
                        "citations": _perm_cites,
                        "paragraph_citations": _early_para_citations(
                            _sum_perm, is_safety=False, citations=_perm_cites
                        ),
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

        # Cổng thẩm định tiền đề sinh học TẤT ĐỊNH từ ontology (chạy cho cả AI ON & AI OFF — Q64/Q65/Q66, F-11)
        _local_idx_live = getattr(eng, "local_index", None)
        _bio_tax_pre: list[dict[str, Any]] = []
        _bio_pkeys = [
            str(e.get("entity_key") or "")
            for e in mentioned_entities
            if str(e.get("label") or "") in {"CayTrong", "GiongCay", "PhanNhomGiong"} and e.get("entity_key")
        ]
        if _bio_pkeys and hasattr(exp, "get_taxonomy_for_entities"):
            try:
                _bio_tax_pre = _call_with_neo4j_retry(lambda: exp.get_taxonomy_for_entities(_bio_pkeys[:3]))
            except (OSError, RuntimeError, ValueError):
                _bio_tax_pre = []
        if not _bio_tax_pre and _bio_pkeys and _local_idx_live is not None:
            _bio_tax_pre = _get_taxonomy_for_entities_local(_local_idx_live, _bio_pkeys[:3])
        # Cổng thẩm định tiền đề sinh học tất định từ ontology (chạy cho cả AI ON & AI OFF — Q64/Q65/Q66, F-11)
        _bio_contra = _check_biological_premise_incompatibility(effective_query, mentioned_entities, _bio_tax_pre) or _check_biological_premise_incompatibility(req.query, mentioned_entities, _bio_tax_pre)
        if _bio_contra:
            return {
                "query": req.query,
                "normalized_query": effective_query,
                "mode_used": "local" if planned_mode == "auto" else planned_mode,
                "planned_mode": "local" if planned_mode == "auto" else planned_mode,
                "scope_tier": "narrow",
                "status": ResponseStatus.OUT_OF_DOMAIN.value,
                "use_local_ai": use_ai,
                "slm_used": planner_used_slm,
                "slm_accepted": False,
                "slm_fallback_reason": "false_premise_ontology",
                "answer": _bio_contra,
                "summary_paragraphs": [_bio_contra],
                "key_specs": [],
                "answer_points": [_bio_contra],
                "refused": True,
                "citations": [],
                "paragraph_citations": _early_para_citations([_bio_contra], is_safety=True),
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

        # Kiểm tra tiền đề ghép hai loài khác họ thực vật TẤT ĐỊNH (chạy cho cả AI ON & AI OFF — Q31)
        if len(_bio_pkeys) >= 2 and (
            "graft_action" in pre_q_intents
            or re.search(r"\b(?:ghép|gốc\s+ghép)\b", pre_qn_eff)
        ):
            _graft_rels_pre: list[dict[str, Any]] = []
            if hasattr(exp, "get_direct_typed_edges"):
                try:
                    _graft_rels_pre = _call_with_neo4j_retry(
                        lambda: exp.get_direct_typed_edges(_bio_pkeys[:4], ["LAM_GOC_GHEP_CHO"], limit=24)
                    ) or []
                except (OSError, RuntimeError, ValueError):
                    _graft_rels_pre = []
            if not _graft_rels_pre and _local_idx_live is not None:
                _rbk_g = getattr(_local_idx_live, "rels_by_key", None) or {}
                for _gpk in _bio_pkeys[:4]:
                    for _gr_i in _rbk_g.get(_gpk) or ():
                        if str(_gr_i.get("rel_type") or "") == "LAM_GOC_GHEP_CHO":
                            _graft_rels_pre.append(_gr_i)
            _graft_hit_pre = _detect_cross_family_graft_incompatibility(
                effective_query or req.query,
                mentioned_entities,
                _bio_tax_pre,
                _graft_rels_pre,
                q_intents=pre_q_intents,
            )
            if _graft_hit_pre is not None:
                _g_msg_pre, _g_ents_pre, _ = _graft_hit_pre
                _g_wlinks_pre = _attach_wiki_links(
                    _g_ents_pre,
                    [],
                    [],
                    local_index=_local_idx_live,
                    explorer=exp,
                )
                return {
                    "query": req.query,
                    "normalized_query": effective_query,
                    "mode_used": "local" if planned_mode == "auto" else planned_mode,
                    "planned_mode": "local" if planned_mode == "auto" else planned_mode,
                    "scope_tier": "narrow",
                    "status": ResponseStatus.OUT_OF_DOMAIN.value,
                    "use_local_ai": use_ai,
                    "slm_used": planner_used_slm,
                    "slm_accepted": False,
                    "slm_fallback_reason": "false_premise_graft",
                    "answer": _g_msg_pre,
                    "summary_paragraphs": [_g_msg_pre],
                    "key_specs": [],
                    "answer_points": [_g_msg_pre],
                    "refused": True,
                    "citations": [],
                    "paragraph_citations": _early_para_citations([_g_msg_pre], is_safety=True),
                    "source_excerpts": [],
                    "total_excerpts": 0,
                    "effective_top_k": retrieval_top_k,
                    "entities": _g_ents_pre,
                    "wiki_links": _g_wlinks_pre,
                    "primary_entity_key": str(_g_ents_pre[0].get("entity_key") or "") if _g_ents_pre else "",
                    "graph_mode": "comparison" if len(_g_ents_pre) >= 2 else ("entity_focus" if _g_ents_pre else "empty"),
                    "facts": [],
                    "relationships": [],
                    "communities": [],
                    "entities_used": [str(e.get("ten") or "") for e in _g_ents_pre if e.get("ten")],
                    "communities_used": [],
                }

        # Cổng thẩm định tiền đề sinh học/nông học bằng AI cục bộ
        # (KHÔNG chạy khi có hoạt chất BVTV cấm Q53, hoặc khi câu hỏi liên kết thuốc/hoạt chất có thật Q21!)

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

        _has_known_chem_ent = any(
            str(e.get("label") or "") in {"SanPhamVatTu", "HoatChatDuongChat"}
            for e in mentioned_entities
        )
        slm_verifier: LocalPremiseVerifier = getattr(app.state, "premise_verifier", LocalPremiseVerifier(None))
        is_whole_corpus_global = bool(
            ga_pre is not None and ga_pre.kind != "thematic_community" and not ga_pre.target_entity_hint
        )
        _has_compat_active_ent = bool(_has_known_chem_ent and detect_non_banned_bvtv_actives(effective_query or req.query))
        if use_ai and not pre_query_banned and not _asks_active_comp_pre and not _has_compat_active_ent and not is_whole_corpus_global and not is_explicit_legality_q and not is_any_legality_q and slm_verifier.is_available():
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
            _is_zero_entity_definitional = bool(
                not plant_keys_pre
                and not _ents_for_unanchored
                and re.search(r"\blà\s+gì\s*\??$", norm_vi_key(effective_query or req.query))
            )
            premise_res = (
                slm_verifier.verify(effective_query, plant_profile=plant_profile_pre)
                if not _has_non_plant_only_ent and not _is_zero_entity_definitional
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
                    "paragraph_citations": _early_para_citations([ref_msg], is_safety=True),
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

        _has_anchored_crop_entity = any(
            str(e.get("label") or e.get("sub_label") or "") in {"CayTrong", "GiongCay", "PhanNhomGiong"}
            for e in mentioned_entities
        )
        _unanchored_plan = (
            None
            if (pre_query_banned and not _is_pure_banned_def_pre) or _has_anchored_crop_entity
            else classify_unanchored_agronomic_query(
                effective_query or req.query,
                mentioned_entities=_ents_for_unanchored,
                local_index=_local_idx_live,
                explorer=exp,
            )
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
                _u_wiki_links = (
                    []
                    if _u_ref
                    else _attach_wiki_links(
                        _unanchored_res["entities"],
                        _unanchored_res["source_excerpts"],
                        _unanchored_res["citations"],
                        local_index=_local_idx_live,
                        explorer=exp,
                        facts=_unanchored_res.get("facts"),
                        relationships=_unanchored_res.get("relationships"),
                    )
                )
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
                    "paragraph_citations": _early_para_citations(
                        _unanchored_res["summary_paragraphs"],
                        is_safety=(_unanchored_res.get("status") == ResponseStatus.OUT_OF_DOMAIN.value),
                        citations=_unanchored_res["citations"],
                    ),
                    "source_excerpts": _unanchored_res["source_excerpts"],
                    "total_excerpts": len(_unanchored_res["source_excerpts"]),
                    "effective_top_k": retrieval_top_k,
                    "entities": _unanchored_res["entities"],
                    "wiki_links": _u_wiki_links,
                    "primary_entity_key": _unanchored_res["primary_entity_key"],
                    "graph_mode": _unanchored_res["graph_mode"],
                    "facts": _unanchored_res["facts"],
                    "relationships": _unanchored_res["relationships"],
                    "communities": [],
                    "entities_used": [str(e.get("ten") or "") for e in _unanchored_res["entities"][:10] if e.get("ten")],
                    "communities_used": [],
                }

        # Hard-block yêu cầu pha/phun/dùng hoạt chất BVTV đã cấm hoặc rút đăng ký (Q53, F-03 — fail-closed)
        # V7.5 F-08 / F-13: Fast deterministic Tier-C / unanchored pre-check after safety gates
        # so out-of-corpus concept queries ("thủy canh là gì", "nhà màng là gì") return NOT_FOUND with slm_used=False!
        if (
            req.mode == "auto"
            and req.top_k == 0
            and _has_vi_diacritics
            and not (pre_query_banned and not _is_pure_banned_def_pre)
            and not _has_anchored_crop_entity
        ):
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
                    _u_wiki_links0 = (
                        []
                        if _u_ref0
                        else _attach_wiki_links(
                            _u_res0["entities"],
                            _u_res0["source_excerpts"],
                            _u_res0["citations"],
                            local_index=_local_idx_pre0,
                            explorer=exp,
                            facts=_u_res0.get("facts"),
                            relationships=_u_res0.get("relationships"),
                        )
                    )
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
                        "paragraph_citations": _early_para_citations(
                            _u_res0["summary_paragraphs"],
                            is_safety=(_u_res0.get("status") == ResponseStatus.OUT_OF_DOMAIN.value),
                            citations=_u_res0["citations"],
                        ),
                        "source_excerpts": _u_res0["source_excerpts"],
                        "total_excerpts": len(_u_res0["source_excerpts"]),
                        "effective_top_k": _resolve_retrieval_budget(_det_q_pre, "local", 0)[0],
                        "entities": _u_res0["entities"],
                        "wiki_links": _u_wiki_links0,
                        "primary_entity_key": _u_res0["primary_entity_key"],
                        "graph_mode": _u_res0["graph_mode"],
                        "facts": _u_res0["facts"],
                        "relationships": _u_res0["relationships"],
                        "communities": [],
                        "entities_used": [str(e.get("ten") or "") for e in _u_res0["entities"][:10] if e.get("ten")],
                        "communities_used": [],
                    }

        _check_cancelled()
        _emit_stage("retrieve", "Đang truy vấn đồ thị tri thức Neo4j & dẫn chứng gốc...", "retrieve")
        try:
            pipe = _call_with_neo4j_retry(
                lambda: run_planned_ask(
                    effective_query,
                    eng,
                    planner=LocalQueryPlanner(None, entity_accent_map=slm_planner._entity_accent_map),  # Đã định tuyến ở trên để tránh gọi SLM 2 lần
                    rewriter=None,
                    requested_mode=engine_mode,
                    requested_top_k=retrieval_top_k,
                    include_context=True,
                    rewrite_answer=False,
                    use_premise_verifier=False,
                    prelinked_entities=mentioned_entities,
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
        _refused_status = str(res.get("response_status") or ResponseStatus.NOT_FOUND.value)
        _refused_hard_ood = bool(
            refused
            and not is_explicit_legality_q
            and not is_any_legality_q
            and not pre_query_banned
            and (
                _refused_status == ResponseStatus.OUT_OF_DOMAIN.value
                or _has_unmatched_cultivar_code(req.query, ctx.get("entities") or mentioned_entities)
                or _has_unmatched_cultivar_code(effective_query or req.query, ctx.get("entities") or mentioned_entities)
            )
        )
        if refused and not _refused_hard_ood:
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
        if refused and not _refused_hard_ood and not (is_explicit_legality_q and pre_query_banned) and not _has_inv_candidate and hasattr(exp, "find_inverse_concept_entities"):
            _refused_inv_concepts = _call_with_neo4j_retry(
                lambda: exp.find_inverse_concept_entities(effective_query or req.query, limit=4)
            )
            _has_inv_candidate = bool(_refused_inv_concepts)
        if refused and not _has_inv_candidate:
            if (is_explicit_legality_q or _is_pure_banned_def_pre) and pre_query_banned:
                asks_if_banned_pre = _is_asking_if_banned(pre_qn_eff)
                legal_msg = format_bvtv_legality_lead(pre_query_banned, asks_if_banned=asks_if_banned_pre)
                warn_txt = format_banned_bvtv_warning({
                    "regulatory_status": "banned_or_withdrawn_vn",
                    "banned_materials": pre_query_banned,
                })
                sum_legal = [legal_msg] + ([warn_txt] if warn_txt else [])
                _legal_crop_ents_early = [
                    e for e in (mentioned_entities or ())
                    if str(e.get("label") or _concrete_entity_label(e) or "") in {"CayTrong", "GiongCay", "PhanNhomGiong"}
                    and e.get("entity_key")
                ]
                _legal_wlinks_early = (
                    _attach_wiki_links(
                        _legal_crop_ents_early,
                        [],
                        [],
                        local_index=_local_idx_pre0,
                        explorer=exp,
                    )
                    if _legal_crop_ents_early
                    else []
                )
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
                    "paragraph_citations": _early_para_citations(sum_legal, is_safety=False),
                    "source_excerpts": [],
                    "total_excerpts": 0,
                    "effective_top_k": retrieval_top_k,
                    "entities": _legal_crop_ents_early,
                    "wiki_links": _legal_wlinks_early,
                    "primary_entity_key": (
                        str(_legal_crop_ents_early[0].get("entity_key") or "")
                        if _legal_crop_ents_early
                        else ""
                    ),
                    "graph_mode": "empty",
                    "facts": [],
                    "relationships": [],
                    "communities": [],
                    "entities_used": [
                        str(e.get("ten") or "") for e in _legal_crop_ents_early if e.get("ten")
                    ],
                    "communities_used": [],
                }
            _nf_paras = [answer_text] if answer_text else []
            return {
                "query": req.query,
                "normalized_query": effective_query,
                "mode_used": res.get("mode_used", planned_mode),
                "planned_mode": planned_mode,
                "scope_tier": scope_tier,
                "status": (
                    ResponseStatus.OUT_OF_DOMAIN.value
                    if _refused_status == ResponseStatus.OUT_OF_DOMAIN.value
                    else ResponseStatus.NOT_FOUND.value
                ),
                "use_local_ai": use_ai,
                "slm_used": planner_used_slm,
                "slm_accepted": False,
                "slm_fallback_reason": "refused",
                "answer": answer_text,
                "summary_paragraphs": _nf_paras,
                "key_specs": [],
                "answer_points": list(_nf_paras),
                "refused": True,
                "citations": [],
                "paragraph_citations": _early_para_citations(_nf_paras, is_safety=False),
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

        _raw_safe_facts = [f for f in (ctx.get("facts") or []) if not f.get("source_quarantined")]
        _suppressed_banned_mats: list[str] = []
        if not pre_query_banned and not is_any_legality_q:
            safe_facts, _suppressed_banned_mats = _sanitize_safe_facts_for_general_query(_raw_safe_facts)
        elif pre_query_banned and (is_explicit_legality_q or is_any_legality_q):
            _pre_ban_bases = {
                re.sub(r"\s*\(.*?\)\s*", "", b).strip().lower()
                for b in pre_query_banned
                if b.strip()
            }
            _keep_pre_facts: list[dict[str, Any]] = []
            for _rf in _raw_safe_facts:
                _rf_bm = [str(m).strip().lower() for m in (_rf.get("banned_materials") or [])]
                if _rf.get("regulatory_status") == "banned_or_withdrawn_vn" and _rf_bm:
                    if any(bb in m for bb in _pre_ban_bases for m in _rf_bm):
                        _keep_pre_facts.append(_rf)
                    else:
                        _suppressed_banned_mats.extend(str(m) for m in (_rf.get("banned_materials") or []))
                else:
                    _keep_pre_facts.append(_rf)
            safe_facts = _keep_pre_facts
        else:
            safe_facts = _raw_safe_facts
        # Bảo đảm mọi giống cây được hỏi trực tiếp đều có đủ dữ kiện từ Neo4j
        pre_focus_check = _resolve_query_focus_entities(effective_query or req.query, [
            {
                "entity_key": e.get("entity_key"),
                "label": _concrete_entity_label(e),
                "ten": e.get("ten") or e.get("ten_chinh") or "",
                "cach_goi": list(e.get("cach_goi") or e.get("aliases") or []),
                "coverage_status": e.get("coverage_status") or "",
                "has_dedicated_page": e.get("has_dedicated_page"),
                "fact_count": e.get("fact_count"),
                "degree": e.get("degree"),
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
                has_vk_obs = any(
                    str(sf.get("subject_key") or "") == vk and str(sf.get("fact_type") or "") == "QuanSatTinhTrang"
                    for sf in safe_facts
                )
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
                    or not has_vk_obs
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
                    if not parent_cks and hasattr(exp, "get_parent_crop_keys_for_varieties"):
                        try:
                            for pk_cand in _call_with_neo4j_retry(lambda: exp.get_parent_crop_keys_for_varieties(missing_vks)) or ():
                                pk_s = str(pk_cand or "").strip()
                                if pk_s and pk_s not in parent_cks:
                                    parent_cks.append(pk_s)
                        except _NEO4J_SAFE_ERRORS + (AttributeError, TypeError, ValueError):
                            pass
                    if parent_cks:
                        p_facts = _call_with_neo4j_retry(lambda: exp.get_facts_for_entities(parent_cks[:2], limit=40))
                        seen_vfids = {str(sf.get("fact_id") or "") for sf in safe_facts}
                        for pf in p_facts:
                            pfid = str(pf.get("fact_id") or "")
                            if pfid and pfid not in seen_vfids:
                                seen_vfids.add(pfid)
                                safe_facts.append(pf)
        if pre_focus_check["exact_crops"] and hasattr(exp, "get_facts_for_entities"):
            pre_crop_keys = [
                ck for ck in dict.fromkeys(str(e.get("entity_key") or "") for e in pre_focus_check["exact_crops"] if e.get("entity_key"))
                if not any(
                    vk.startswith((f"variety:{ck.split(':', 1)[-1]}:", f"giongcay:{ck.split(':', 1)[-1]}_"))
                    for vk in pre_var_keys
                )
            ]
            missing_cks = [
                ck for ck in pre_crop_keys[:4]
                if (
                    sum(1 for sf in safe_facts if str(sf.get("subject_key") or "") == ck) < 3
                    or not any(
                        str(sf.get("subject_key") or "") == ck and str(sf.get("fact_type") or "") == "QuanSatTinhTrang"
                        for sf in safe_facts
                    )
                    or (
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
                if not direct_c_facts and _local_idx_live is not None:
                    _mck_set = set(missing_cks)
                    _local_c_cands: list[dict[str, Any]] = []
                    for _lf_c in getattr(_local_idx_live, "facts", None) or ():
                        if (
                            str(_lf_c.get("subject_key") or "") in _mck_set
                            and not _lf_c.get("source_quarantined")
                            and not _lf_c.get("ocr_temp_suspect")
                        ):
                            _local_c_cands.append(_lf_c)
                    def _c_fact_prio(_cf_i: dict[str, Any]) -> tuple[int, int]:
                        _ft_i = str(_cf_i.get("fact_type") or "")
                        if wants_cult_fb and _ft_i == "BuocCanhTac":
                            return (0, 0)
                        if wants_pest_fb and _ft_i == "HuongDanDacTri":
                            return (0, 1)
                        if _ft_i == "QuanSatTinhTrang":
                            return (1, 0)
                        return (2, 0)
                    _local_c_cands.sort(key=_c_fact_prio)
                    direct_c_facts = _local_c_cands[: 40 * len(missing_cks)]
                    if not pre_query_banned and not is_any_legality_q:
                        direct_c_facts, _ = _sanitize_safe_facts_for_general_query(direct_c_facts)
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
            if _is_polluted_citrus_tropical_group(e, effective_query or req.query):
                continue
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
        _eng_backend = str(
            getattr(eng_live, "_backend_name", "")
            or getattr(eng_live, "embed_backend", "")
            or ""
        ).lower()
        _is_dense_ui = _raw_embed_ui is not None and (
            _eng_backend.startswith("transformers")
            or bool(getattr(getattr(_raw_embed_ui, "__self__", None), "is_e5", False))
        )
        embed_fn_ui = _raw_embed_ui if _is_dense_ui else None
        _reg_default = getattr(_semantic_router_mod, "register_default_embed_fn", None)
        if callable(_reg_default) and _is_dense_ui and embed_fn_ui is not None:
            _reg_default(embed_fn_ui)
        entities = _prune_subsumed_pest_entities(entities, effective_query or req.query)
        focus_info = _resolve_query_focus_entities(effective_query or req.query, entities, embed_fn=embed_fn_ui)
        focus_var_keys = {str(e["entity_key"]) for e in focus_info["exact_vars"]}
        focus_mat_keys = {str(e["entity_key"]) for e in focus_info["exact_mats"]}
        focus_pest_keys = {str(e["entity_key"]) for e in focus_info["exact_pests"]}
        primary_focus_keys: set[str] = focus_info["primary_focus_keys"]
        _pairwise_plant_keys: set[str] = set(primary_focus_keys) | {
            str(e.get("entity_key") or "")
            for e in (
                *focus_info.get("exact_vars", ()),
                *focus_info.get("exact_crops", ()),
                *focus_info.get("exact_groups", ()),
            )
            if e.get("entity_key")
        }
        _pairwise_relation_ask = len(_pairwise_plant_keys) >= 2 and any(
            cue in fold_text(effective_query or req.query) for cue in ("moi lien he", "quan he canh tac")
        )
        for _ent_focus in entities:
            _ent_focus["exact_match"] = str(_ent_focus.get("entity_key") or "") in primary_focus_keys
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
        if semantic_rel_allow is not None and any(
            w in qn for w in ("ký chủ phụ", "ky chu phu", "ký chủ trung gian", "ky chu trung gian")
        ):
            semantic_rel_allow = set(semantic_rel_allow) | {"CO_KY_CHU_PHU"}
        # In pest/disease queries on a crop, don't leak 196 generic BAO_GOM variety edges or chemical composition noise
        if focus_pest_keys and semantic_rel_allow:
            semantic_rel_allow = {
                rt for rt in semantic_rel_allow
                if rt not in {"BAO_GOM", "CHUA_HOAT_CHAT", "CUNG_CAP_DUONG_CHAT"}
            }
        # In pure planting-density / spacing queries, don't leak pesticides, diseases, or vitamins
        _is_pure_density_q = (
            ga_ctx is None
            and _detect_phase_intents(effective_query or req.query) == {"mat_do"}
            and not focus_pest_keys
            and not (focus_mat_keys - {"sanphamvattu:dat"})
            and "pesticide_treatment" not in q_intents_ui
            and "pest_damage" not in q_intents_ui
        )
        if _is_pure_density_q:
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
            cmp_nodes: set[str] = set(ordered_focus_keys)
            per_anchor_cnt: dict[str, int] = {fk: 0 for fk in ordered_focus_keys}
            max_bucket_len = min(14, max((len(b) for b in buckets.values()), default=0))
            for idx_b in range(max_bucket_len):
                for fk in ordered_focus_keys:
                    if per_anchor_cnt[fk] >= 14:
                        continue
                    b = buckets[fk]
                    if idx_b >= len(b):
                        continue
                    rel_item = b[idx_b]
                    sk_i = str(rel_item.get("src_key") or "")
                    dk_i = str(rel_item.get("dst_key") or "")
                    sig = (sk_i, str(rel_item.get("rel_type") or ""), dk_i)
                    if sig in seen_cmp_sig:
                        continue
                    next_nodes = cmp_nodes | ({sk_i} if sk_i else set()) | ({dk_i} if dk_i else set())
                    if len(next_nodes) > 36:
                        continue
                    seen_cmp_sig.add(sig)
                    cmp_nodes = next_nodes
                    per_anchor_cnt[fk] += 1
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
            _active_mat_anchors = focus_mat_keys - {"sanphamvattu:dat"}
            filtered_rels: list[dict[str, Any]] = []
            connected_to_focus: set[str] = set(primary_focus_keys) | parent_crop_keys_ui | _active_mat_anchors
            for r in relationships:
                sk_r = str(r.get("src_key") or "")
                dk_r = str(r.get("dst_key") or "")
                rt_r = str(r.get("rel_type") or "")
                if not wants_pedigree_q and rt_r == "CO_NGUON_GOC_TU" and sk_r not in focus_var_keys:
                    continue
                touches_primary = (
                    sk_r in primary_focus_keys
                    or dk_r in primary_focus_keys
                    or (bool(_active_mat_anchors) and (sk_r in _active_mat_anchors or dk_r in _active_mat_anchors))
                )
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
            if _pairwise_relation_ask:
                filtered_rels = [
                    r for r in filtered_rels
                    if str(r.get("src_key") or "") in _pairwise_plant_keys
                    and str(r.get("dst_key") or "") in _pairwise_plant_keys
                ]
            filtered_rels.sort(
                key=lambda r: (
                    0 if (str(r.get("src_key") or "") == primary_entity_key or str(r.get("dst_key") or "") == primary_entity_key) else (
                        1 if (str(r.get("src_key") or "") in primary_focus_keys or str(r.get("dst_key") or "") in primary_focus_keys) else 2
                    ),
                    0 if r.get("rel_type") in {"KHANG", "CHONG_CHIU", "BI_HAI_BOI", "NHIEM", "DAC_TRI_CHO", "SU_DUNG_VAT_TU", "CHUA_HOAT_CHAT"} else 1,
                )
            )
            filtered_rels = _prune_hub_noise_edges(filtered_rels)
            if not is_variety_list_q:
                filtered_rels = _cap_open_profile_hub_edges(
                    filtered_rels,
                    primary_entity_key,
                    max_per_facet=5,
                    max_total=32,
                )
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
        _wants_tax_or_group_q = any(
            k in qn
            for k in ("nhóm cây", "thuộc nhóm", "xếp vào nhóm", "họ thực vật", "thuộc họ")
        ) or bool(re.search(r"\b(?:ghép|gốc\s+ghép)\b", qn))
        if plant_keys and (
            ({"taxonomy_query", "pedigree_origin", "graft_action"} & q_intents_live)
            or "taxonomy" in q_aspects_live
            or _wants_tax_or_group_q
        ):
            if hasattr(exp, "get_taxonomy_for_entities"):
                taxonomy_rows = _call_with_neo4j_retry(lambda: exp.get_taxonomy_for_entities(plant_keys))
            if not taxonomy_rows and _local_idx_live is not None:
                taxonomy_rows = _get_taxonomy_for_entities_local(_local_idx_live, plant_keys)

        material_rows: list[dict[str, Any]] = []
        has_active_mat = any(str(e.get("label") or "") == "HoatChatDuongChat" for e in focus_info["exact_mats"])
        if mat_keys and (not plant_keys or has_active_mat) and hasattr(exp, "get_material_usage"):
            material_rows = _call_with_neo4j_retry(lambda: exp.get_material_usage(mat_keys))
        _is_soil_mat_only_q = is_soil_amendment_query(
            effective_query or req.query,
            has_crop_anchor=bool(plant_keys),
            has_pest_anchor=bool(focus_pest_keys),
        ) and bool(mat_keys)
        if _is_soil_mat_only_q:
            _soil_cues_mr = SOIL_CONDITION_CUES
            _soil_mat_pats = extract_material_search_patterns(
                effective_query or req.query,
                list(focus_info.get("exact_mats") or ()) or entities,
            )
            if material_rows:
                material_rows = [
                    mr for mr in material_rows
                    if any(
                        sc in norm_vi_key(
                            " ".join([
                                str(mr.get("summary") or ""),
                                str(mr.get("quote") or ""),
                                str(mr.get("dosage_text") or ""),
                                str(mr.get("timing_text") or ""),
                                " ".join(str(ev.get("quote") or "") for ev in (mr.get("evidence") or ()) if isinstance(ev, dict)),
                            ])
                        )
                        for sc in _soil_cues_mr
                    )
                ]
            safe_facts = [
                sf for sf in safe_facts
                if any(
                    sc in norm_vi_key(
                        " ".join([
                            str(sf.get("summary") or ""),
                            str(sf.get("quote") or ""),
                            str(sf.get("raw_value") or ""),
                            " ".join(str(ev.get("quote") or "") for ev in (sf.get("evidence") or ()) if isinstance(ev, dict)),
                        ])
                    )
                    for sc in _soil_cues_mr
                )
            ]
            _allowed_soil_fids = {str(sf.get("fact_id") or "") for sf in safe_facts if sf.get("fact_id")}
            formatted_facts = [
                ff for ff in formatted_facts
                if str(ff.get("fact_id") or "") in _allowed_soil_fids
            ]
            answer_text = ""
            safe_units = [
                su for su in safe_units
                if (not _soil_mat_pats or any(mp.search(str(su.get("clean_text") or "")) for mp in _soil_mat_pats))
                and any(sc in norm_vi_key(str(su.get("clean_text") or "")) for sc in _soil_cues_mr)
            ]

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

        _is_citrus_q = _is_citrus_group_query(effective_query or req.query)
        _has_location_focus = any(
            str(e.get("label") or "") == "DiaDanh" and e.get("entity_key")
            for e in focus_info["exact_others"]
        )
        group_focus_keys = (
            [
                str(e.get("entity_key") or "")
                for e in focus_info["exact_groups"]
                if e.get("entity_key")
                and not _is_polluted_citrus_tropical_group(e, effective_query or req.query)
            ]
            if (
                ga_ctx is None
                and not plant_keys
                and not focus_pest_keys
                and not focus_mat_keys
                and not taxon_members
                and not (_is_citrus_q and _has_location_focus)
            )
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
        _citrus_crop_keys: list[str] = []
        if _is_citrus_q:
            _citrus_crop_keys = _resolve_rutaceae_citrus_crop_keys(exp, _local_idx_live)
            if _citrus_crop_keys:
                _citrus_inter = [k for k in inv_crop_filter_keys if k in set(_citrus_crop_keys)]
                if (
                    not group_focus_keys
                    and not group_members
                    and not _has_location_focus
                    and not plant_keys
                    and not focus_pest_keys
                    and not focus_mat_keys
                    and not taxon_members
                    and ga_ctx is None
                ):
                    g_key = "nhomcay:cay_co_mui"
                    g_name = "Nhóm cây có múi"
                    citrus_name_map: dict[str, str] = {}
                    if _local_idx_live is not None:
                        _ent_map_c = getattr(_local_idx_live, "_entity_by_key", None) or getattr(_local_idx_live, "entity_by_key", None) or {}
                        for ck in _citrus_crop_keys:
                            ce = _ent_map_c.get(ck) or {}
                            if ce.get("ten"):
                                citrus_name_map[ck] = str(ce["ten"])
                    grp_entities = [{"entity_key": g_key, "label": "NhomCay", "ten": g_name, "cach_goi": []}]
                    grp_edges = []
                    for ck in _citrus_crop_keys:
                        cn = citrus_name_map.get(ck) or ck.split(":", 1)[-1].replace("_", " ").title()
                        group_members.append({"group_key": g_key, "group_name": g_name, "crop_key": ck, "crop_name": cn, "variety_count": 0})
                        grp_entities.append({"entity_key": ck, "label": "CayTrong", "ten": cn, "cach_goi": []})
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
                inv_crop_filter_keys = _citrus_inter or _citrus_crop_keys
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
            if _is_citrus_q and location_members is not None:
                location_members = _filter_location_members_citrus(
                    location_members,
                    _citrus_crop_keys,
                    _load_rutaceae_citrus_terms(),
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
        _symptom_reverse_ask = any(k in qn for k in ("tri\u1ec7u ch\u1ee9ng", "trieu chung", "d\u1ea5u hi\u1ec7u", "dau hieu", "bi\u1ec3u hi\u1ec7n", "l\u00e1 non", "la non"))
        _reverse_diag_q = bool(
            _symptom_reverse_ask
            and inv_crop_filter_keys
            and (
                any(
                    k in qn
                    for k in (
                        "triệu chứng của sâu bệnh nào",
                        "triệu chứng của bệnh gì",
                        "triệu chứng của sâu gì",
                        "dấu hiệu của",
                        "do sâu nào",
                        "do sâu gì",
                        "do bệnh nào",
                        "do bệnh gì",
                    )
                )
                or bool(
                    re.search(
                        r"\bdo\s+(?:những|các|loại|loài|con)?\s*(?:sâu|bệnh|rầy|rệp|nấm|vi\s*khuẩn|côn\s*trùng)(?:\s+hại|\s+bệnh)?\s+(?:gì|nào)\b",
                        qn,
                    )
                )
            )
        )
        _inv_concepts_pre: list[dict[str, Any]] = []
        if ga_ctx is None and not focus_var_keys and (not focus_pest_keys or _symptom_reverse_ask) and not taxon_members and hasattr(exp, "find_inverse_concept_entities"):
            _inv_concepts_pre = _refused_inv_concepts or _call_with_neo4j_retry(
                lambda: exp.find_inverse_concept_entities(effective_query or req.query, limit=6)
            )
            if any(c.get("label") == "TrieuChung" for c in _inv_concepts_pre):
                _symptom_reverse_ask = True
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
        if _already_claimed and focus_info["exact_crops"] and _symptom_reverse_ask:
            _already_claimed = False
        # Allow CongDungSanPham ("làm thức ăn chăn nuôi") when NhomCay matched the same phrase
        if _already_claimed is False and group_members and not _inv_concepts_pre and not _symptom_reverse_ask:
            _already_claimed = True
        _asks_material_active = any(k in qn for k in ("chứa hoạt chất", "hoạt chất nào", "hoạt chất gì"))
        _mat_active_paras: list[str] = []
        _mat_active_specs: list[dict[str, str]] = []
        if focus_mat_keys and _asks_material_active and hasattr(exp, "get_material_active_ingredients"):
            _mat_rows_act = _call_with_neo4j_retry(lambda: exp.get_material_active_ingredients(list(focus_mat_keys))) or []
            if isinstance(_mat_rows_act, dict):
                _mat_rows_act = [_mat_rows_act]
            for _mr_a in _mat_rows_act:
                if isinstance(_mr_a, dict):
                    _m_nm = str(_mr_a.get("material_name") or _mr_a.get("ten") or _mr_a.get("name") or "").strip()
                    if not _m_nm:
                        _m_key = str(_mr_a.get("material_key") or "").strip()
                        _m_nm = next(
                            (str(e.get("ten") or "").strip() for e in (focus_info.get("exact_mats") or ()) if str(e.get("entity_key") or "") == _m_key),
                            "",
                        ) or "Thuốc"
                    _ais_raw = _mr_a.get("active_ingredients") or _mr_a.get("ingredients") or []
                    if isinstance(_ais_raw, str):
                        _ais_list = [x.strip() for x in re.split(r"[,;|]", _ais_raw) if x.strip()]
                    else:
                        _ais_list = [
                            str(x.get("ten") or x.get("name") or x).strip() if isinstance(x, dict) else str(x).strip()
                            for x in _ais_raw
                            if (str(x.get("ten") or x.get("name") or x) if isinstance(x, dict) else str(x)).strip()
                        ]
                    if _ais_list:
                        _ai_text = ", ".join(dict.fromkeys(_ais_list))
                        _sent_ma = f"Thuốc {_m_nm} chứa hoạt chất: {_ai_text}."
                        _mat_active_paras.append(_sent_ma)
                        _mat_active_specs.append({"subject": _m_nm, "label": "Hoạt chất", "value": _ai_text})
                        safe_facts.append({"summary": _sent_ma, "fact_type": "ThanhPhan"})
        if (not _already_claimed or _symptom_reverse_ask) and (not _asks_pest_hosts_inv or _symptom_reverse_ask) and hasattr(exp, "find_inverse_concept_entities"):
            inv_concepts = _inv_concepts_pre or _call_with_neo4j_retry(
                lambda: exp.find_inverse_concept_entities(effective_query or req.query, limit=6)
            )
            _sym_items_inv = [c for c in inv_concepts if c.get("label") == "TrieuChung"]
            _high_spec_sym_inv = [
                c for c in _sym_items_inv
                if len(norm_vi_key(str(c.get("ten") or "")).split()) >= 5
                and float(c.get("match_score") or 0.0) >= 0.75
            ]
            if _high_spec_sym_inv:
                _sym_items_inv = _high_spec_sym_inv
            else:
                _exact_sym_inv = [
                    c for c in _sym_items_inv if c.get("exact_match") or float(c.get("match_score") or 0.0) >= 0.99
                ]
                if _exact_sym_inv:
                    _sym_items_inv = _exact_sym_inv
            sym_keys = [c["entity_key"] for c in _sym_items_inv]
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
            if (_inv_attr_ask or _symptom_reverse_ask) and sym_keys and hasattr(exp, "get_symptom_linked_entities"):
                symptom_members = _call_with_neo4j_retry(
                    lambda: exp.get_symptom_linked_entities(sym_keys, crop_keys=inv_crop_filter_keys or None, limit=40 if _reverse_diag_q else 100)
                )
                if symptom_members and (symptom_members.get("linked_pests") or symptom_members.get("linked_plants")):
                    if _reverse_diag_q and symptom_members.get("linked_pests"):
                        _host_crop_set = set(inv_crop_filter_keys)
                        _host_var_set: set[str] = set()
                        if _local_idx_live is not None:
                            _pmap_diag = getattr(_local_idx_live, "_parent_crops_by_variety", None) or {}
                            for _vk_d, _pcks_d in _pmap_diag.items():
                                if any(str(_pc_d) in _host_crop_set for _pc_d in (_pcks_d or ())):
                                    _host_var_set.add(str(_vk_d))
                        for _r_bg in relationships:
                            if str(_r_bg.get("rel_type") or "") == "BAO_GOM" and str(_r_bg.get("src_key") or "") in _host_crop_set:
                                _host_var_set.add(str(_r_bg.get("dst_key") or ""))
                        if not _host_var_set and hasattr(exp, "get_direct_typed_edges"):
                            for _r_bg2 in _call_with_neo4j_retry(lambda: exp.get_direct_typed_edges(inv_crop_filter_keys, ["BAO_GOM"], limit=60)) or ():
                                if str(_r_bg2.get("rel_type") or "") == "BAO_GOM" and str(_r_bg2.get("src_key") or "") in _host_crop_set:
                                    _host_var_set.add(str(_r_bg2.get("dst_key") or ""))
                        _host_all_set = _host_crop_set | _host_var_set
                        _crop_facts_diag = (
                            _call_with_neo4j_retry(lambda: exp.get_facts_for_entities(inv_crop_filter_keys, limit=80)) or []
                            if hasattr(exp, "get_facts_for_entities")
                            else []
                        )
                        _dropped_homonym_pests: set[str] = set()
                        for _ep_d in list(focus_info.get("exact_pests") or ()):
                            _epk_d = str(_ep_d.get("entity_key") or "")
                            _epn_d = norm_vi_key(str(_ep_d.get("ten") or ""))
                            if not _epk_d or _epk_d in _GENERIC_UMBRELLA_VECTOR_KEYS:
                                _dropped_homonym_pests.add(_epk_d)
                                continue
                            _p_host_edges = (
                                _call_with_neo4j_retry(
                                    lambda _pk=_epk_d: exp.get_direct_typed_edges(
                                        [_pk], ["BI_HAI_BOI", "KHANG", "CHONG_CHIU", "NHIEM"], limit=40
                                    )
                                )
                                or []
                                if hasattr(exp, "get_direct_typed_edges")
                                else []
                            )
                            _has_host_edge = any(
                                (str(re_d.get("src_key") or "") in _host_all_set or str(re_d.get("dst_key") or "") in _host_all_set)
                                for re_d in [*_p_host_edges, *relationships]
                                if str(re_d.get("rel_type") or "") in {"BI_HAI_BOI", "KHANG", "CHONG_CHIU", "NHIEM"}
                                and (str(re_d.get("src_key") or "") == _epk_d or str(re_d.get("dst_key") or "") == _epk_d)
                            )
                            _has_host_fact = bool(_epn_d) and any(
                                str(fd.get("fact_type") or "") == "HuongDanDacTri"
                                and any(_epn_d in norm_vi_key(str(tp)) for tp in (fd.get("target_pests") or ()))
                                for fd in [*safe_facts, *_crop_facts_diag]
                            )
                            if not _has_host_edge and not _has_host_fact:
                                _dropped_homonym_pests.add(_epk_d)
                        if _dropped_homonym_pests:
                            focus_pest_keys = {k for k in focus_pest_keys if k not in _dropped_homonym_pests}
                            focus_info["exact_pests"] = [
                                e for e in focus_info["exact_pests"]
                                if str(e.get("entity_key") or "") not in _dropped_homonym_pests
                            ]
                            entities = [
                                e for e in entities
                                if str(e.get("entity_key") or "") not in _dropped_homonym_pests
                            ]
                            relationships = [
                                r for r in relationships
                                if str(r.get("src_key") or "") not in _dropped_homonym_pests
                                and str(r.get("dst_key") or "") not in _dropped_homonym_pests
                            ]
                        for _lp_d in symptom_members.get("linked_pests") or ():
                            _lpk = str(_lp_d.get("entity_key") or "").strip()
                            _lpn = str(_lp_d.get("entity_name") or "").strip()
                            if not _lpk:
                                continue
                            focus_pest_keys.add(_lpk)
                            if not any(str(e.get("entity_key") or "") == _lpk for e in focus_info["exact_pests"]):
                                focus_info["exact_pests"].append({
                                    "entity_key": _lpk,
                                    "label": "SauBenh",
                                    "ten": _lpn,
                                    "cach_goi": [],
                                })
                        if not primary_entity_key or primary_entity_key in _dropped_homonym_pests:
                            primary_entity_key = str(symptom_members["linked_pests"][0].get("entity_key") or "")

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
                        if focus_mat_keys or focus_info["exact_crops"] or focus_pest_keys:
                            _seen_ent_sym = {str(e.get("entity_key") or "") for e in entities if e.get("entity_key")}
                            for _se in s_ents:
                                _sek = str(_se.get("entity_key") or "")
                                if _sek and _sek not in _seen_ent_sym:
                                    _seen_ent_sym.add(_sek)
                                    entities.append(_se)
                            _seen_rel_sym = {
                                (str(r.get("src_key") or ""), str(r.get("rel_type") or ""), str(r.get("dst_key") or ""))
                                for r in relationships
                            }
                            for _sr in s_edges:
                                _sig_sr = (str(_sr.get("src_key") or ""), str(_sr.get("rel_type") or ""), str(_sr.get("dst_key") or ""))
                                if _sig_sr not in _seen_rel_sym:
                                    _seen_rel_sym.add(_sig_sr)
                                    relationships.append(_sr)
                        else:
                            entities, relationships = s_ents, s_edges
                        if not (_reverse_diag_q and symptom_members.get("linked_pests")):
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
            _nf_paras_inv = [answer_text] if answer_text else []
            return {
                "query": req.query,
                "normalized_query": effective_query,
                "mode_used": res.get("mode_used", planned_mode),
                "planned_mode": planned_mode,
                "scope_tier": scope_tier,
                "status": (
                    ResponseStatus.OUT_OF_DOMAIN.value
                    if _refused_status == ResponseStatus.OUT_OF_DOMAIN.value
                    else ResponseStatus.NOT_FOUND.value
                ),
                "use_local_ai": use_ai,
                "slm_used": planner_used_slm,
                "slm_accepted": False,
                "slm_fallback_reason": "refused",
                "answer": answer_text,
                "summary_paragraphs": _nf_paras_inv,
                "key_specs": [],
                "answer_points": list(_nf_paras_inv),
                "refused": True,
                "citations": [],
                "paragraph_citations": _early_para_citations(_nf_paras_inv, is_safety=False),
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
            if (
                crop_only_keys
                and not has_var_key
                and not _has_unmatched_cultivar_code(req.query, entities)
                and not _has_unmatched_cultivar_code(effective_query or req.query, entities)
            )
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
                elif (_nh == "salinity" or _nu in {"g/l", "g/lít", "‰", "phần nghìn", "ppt"}) and "chong_chiu_moi_truong" not in wanted_rec_traits:
                    wanted_rec_traits.append("chong_chiu_moi_truong")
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
            "CHUA_HOAT_CHAT",
            "LUAN_CANH_VOI",
            "XEN_CANH_VOI",
            "LAM_GOC_GHEP_CHO",
            "THAY_THE_CHO",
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
                if not _rare_allow:
                    _rare_allow = {
                        "LUAN_CANH_VOI",
                        "XEN_CANH_VOI",
                        "LAM_GOC_GHEP_CHO",
                        "HO_TRO_CHAN_GIO",
                        "KE_NHIEM",
                        "THAY_THE_CHO",
                    }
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
            if _rare_allow is not None and any(
                w in qn for w in ("ký chủ phụ", "ky chu phu", "ký chủ trung gian", "ky chu trung gian")
            ):
                _rare_allow = set(_rare_allow) | {"CO_KY_CHU_PHU"}
            _rare_types_req = (
                [rt for rt in _RARE_TYPED_RELS if rt in _rare_allow]
                if _rare_allow is not None
                else _RARE_TYPED_RELS
            )
            _ensure_keys = (
                list(dict.fromkeys(_pairwise_plant_keys))[:8]
                if _pairwise_relation_ask
                else list(dict.fromkeys([*focus_pest_keys, *focus_var_keys, *crop_only_keys]))[:4]
            )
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
                        if _pairwise_relation_ask and (
                            str(_er.get("src_key") or "") not in _pairwise_plant_keys
                            or str(_er.get("dst_key") or "") not in _pairwise_plant_keys
                        ):
                            continue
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
            and not _is_citrus_q
        ):
            crop_groups = _call_with_neo4j_retry(lambda: exp.get_crop_groups_overview())
        # Semantic safety net: if the query asks for system crop catalog with no specific plant/pest/mat/taxon,
        # promote to crop_groups_overview only in auto/global mode (never override explicit top_k budgets).
        if (
            not crop_groups
            and req.top_k == 0
            and ga_ctx is None
            and not _is_citrus_q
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

        v711_orch = getattr(app.state, "v711_orchestrator", None)
        if v711_orch is None:
            v711_orch = V711AIOrchestrator(
                backend=getattr(app.state, "local_ai_backend", local_ai_backend),
                polisher=getattr(app.state, "local_polisher", None),
            )
        _stage0_entities = [*(ctx.get("entities") or ()), *entities]
        _parent_bao_gom_rels = [
            r for r in (ctx.get("relationships") or ())
            if isinstance(r, dict)
            and str(r.get("rel_type") or "") == "BAO_GOM"
            and str(r.get("dst_key") or "") in focus_var_keys
        ]
        _excerpt_scope_rels = [*relationships, *_parent_bao_gom_rels]
        safe_units = v711_orch.apply_stage0_anaphora_carry_over(
            effective_query or req.query,
            safe_units,
            entities=_stage0_entities,
        )
        scoped_units = (
            filter_excerpts_by_plant_scope(effective_query or req.query, safe_units, entities, _excerpt_scope_rels)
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
        # Post-merge BVTV sanitization (Q20/Q21, F-03): catch banned actives added by late Neo4j enrichment passes
        if not pre_query_banned and not is_any_legality_q:
            safe_facts, _late_banned = _sanitize_safe_facts_for_general_query(safe_facts)
            for _lb in _late_banned:
                if _lb not in _suppressed_banned_mats:
                    _suppressed_banned_mats.append(_lb)
        elif pre_query_banned and (is_explicit_legality_q or is_any_legality_q):
            _pre_ban_bases_l = {
                re.sub(r"\s*\(.*?\)\s*", "", b).strip().lower()
                for b in pre_query_banned
                if b.strip()
            }
            safe_facts = [
                _lf for _lf in safe_facts
                if not (
                    _lf.get("regulatory_status") == "banned_or_withdrawn_vn"
                    and (_lf.get("banned_materials") or [])
                    and not any(
                        bb in str(m).strip().lower()
                        for bb in _pre_ban_bases_l
                        for m in (_lf.get("banned_materials") or [])
                    )
                )
            ]

        # Q21 fix: when query asks usage/dosage for a specific commercial product (e.g. DuPontTM Prevathon® 5SC),
        # never fall back to dumping unrelated banned rice pesticides if product-specific facts are absent.
        _product_only_lead = ""
        _concrete_sp_ents = [
            e for e in entities
            if str(e.get("label") or "") == "SanPhamVatTu"
            and _FORMULATION_CODE_RE.search(str(e.get("ten") or ""))
        ]
        if _concrete_sp_ents and not pre_query_banned and not is_any_legality_q and not _reverse_diag_q:
            _sp_target = _concrete_sp_ents[0]
            _sp_name = str(_sp_target.get("ten") or "").strip()
            _sp_norm = norm_vi_key(_strip_trademark_noise(_sp_name))
            _sp_core = _match_formulation_product_core(_sp_name, _sp_name)
            _sp_ais: list[str] = []
            for mr in (material_rows or ()):
                for ai_nm in (mr.get("active_ingredients") or ()):
                    if str(ai_nm).strip() and str(ai_nm).strip() not in _sp_ais:
                        _sp_ais.append(str(ai_nm).strip())
            if not _sp_ais and hasattr(exp, "get_material_active_ingredients"):
                try:
                    _sp_keys_all = [str(e.get("entity_key") or "") for e in _concrete_sp_ents if e.get("entity_key")]
                    for _mr2 in _call_with_neo4j_retry(lambda: exp.get_material_active_ingredients(_sp_keys_all)) or ():
                        for _ai2 in (_mr2.get("active_ingredients") or ()):
                            if str(_ai2).strip() and str(_ai2).strip() not in _sp_ais:
                                _sp_ais.append(str(_ai2).strip())
                except (OSError, RuntimeError, ValueError):
                    pass
            _match_toks = [t for t in (_sp_norm, _sp_core, *(norm_vi_key(a) for a in _sp_ais)) if len(t) >= 4]
            _matching_sp_facts = [
                f for f in safe_facts
                if str(f.get("fact_type") or "") == "HuongDanDacTri"
                and any(
                    mt in norm_vi_key(" ".join(str(x) for x in (*(f.get("materials") or ()), *(f.get("product_names") or ()), *(f.get("active_ingredient_names") or ()))) + " " + str(f.get("summary") or ""))
                    for mt in _match_toks
                )
            ]
            if any(k in qn for k in ("liều", "pha", "phun", "thời điểm", "trừ sâu", "dùng thuốc")):
                # Scope HuongDanDacTri strictly to the asked product/active (NEVER dump unrelated banned rice pesticides!)
                safe_facts = [
                    f for f in safe_facts
                    if str(f.get("fact_type") or "") != "HuongDanDacTri" or f in _matching_sp_facts
                ]
                _ai_txt = f" chứa hoạt chất {', '.join(_sp_ais)}" if _sp_ais else ""
                _mr_bits: list[str] = []
                for mr in (material_rows or ())[:4]:
                    _sn = str(mr.get("subject_name") or "").strip()
                    _tp = ", ".join(str(x) for x in (mr.get("target_pests") or ()) if x)
                    _tm = str(mr.get("timing_text") or "").strip()
                    _ds = str(mr.get("dosage_text") or "").strip()
                    _seg = " — ".join(x for x in (_sn, f"trừ {_tp}" if _tp else "", _ds, _tm) if x)
                    if _seg and _seg not in _mr_bits:
                        _mr_bits.append(_seg)
                if _mr_bits:
                    _product_only_lead = f"{_sp_name}{_ai_txt}. Hướng dẫn ghi nhận trong WikiCrop: {'; '.join(_mr_bits)}."
                elif not _matching_sp_facts:
                    _product_only_lead = (
                        f"{_sp_name}{_ai_txt}. "
                        f"Trong WikiCrop hiện chưa ghi nhận liều lượng pha phun hoặc thời điểm phun cụ thể của {_sp_name} "
                        f"cho đối tượng bạn hỏi; vui lòng tuân thủ hướng dẫn trên nhãn sản phẩm."
                    )

        if focus_pest_keys and not focus_mat_keys and not pre_query_banned and not wanted_rec_traits:
            _pm_surfs: set[str] = set()
            for _pe in focus_info["exact_pests"]:
                _pn_p = norm_vi_key(str(_pe.get("ten") or ""))
                if _pn_p:
                    _pm_surfs.add(_pn_p)
                    _pb_p = re.sub(r"^(?:bệnh|sâu|rầy|rệp)\s+", "", _pn_p).strip()
                    if len(_pb_p) >= 4:
                        _pm_surfs.add(_pb_p)
            if _pm_surfs:
                _scoped_pest_facts: list[dict[str, Any]] = []
                for _pf_item in safe_facts:
                    if str(_pf_item.get("fact_type") or "") != "HuongDanDacTri":
                        _scoped_pest_facts.append(_pf_item)
                        continue
                    _tps_item = [norm_vi_key(str(tp)) for tp in (_pf_item.get("target_pests") or ()) if str(tp or "").strip()]
                    _sum_item_n = norm_vi_key(str(_pf_item.get("summary") or ""))
                    if not _tps_item:
                        if any(re.search(rf"(?<!\w){re.escape(ps)}(?!\w)", _sum_item_n) for ps in _pm_surfs):
                            _scoped_pest_facts.append(_pf_item)
                        continue
                    if any(
                        ps in tp_n or tp_n in ps
                        for ps in _pm_surfs
                        for tp_n in _tps_item
                    ) or any(re.search(rf"(?<!\w){re.escape(ps)}(?!\w)", _sum_item_n) for ps in _pm_surfs):
                        _scoped_pest_facts.append(_pf_item)
                safe_facts = _scoped_pest_facts
                _pest_supp_mats: list[str] = []
                for _rf_b in _raw_safe_facts:
                    _rf_bms = _rf_b.get("banned_materials") or ()
                    if not _rf_bms:
                        continue
                    _rf_tps = [norm_vi_key(str(tp)) for tp in (_rf_b.get("target_pests") or ()) if str(tp or "").strip()]
                    _rf_sum = norm_vi_key(str(_rf_b.get("summary") or ""))
                    if any(ps in tp_n or tp_n in ps for ps in _pm_surfs for tp_n in _rf_tps) or any(
                        re.search(rf"(?<!\w){re.escape(ps)}(?!\w)", _rf_sum) for ps in _pm_surfs
                    ):
                        for _bm_r in _rf_bms:
                            _bms_r = str(_bm_r or "").strip()
                            if _bms_r and _bms_r not in _pest_supp_mats:
                                _pest_supp_mats.append(_bms_r)
                _suppressed_banned_mats = _pest_supp_mats

        # Scope HuongDanDacTri when BOTH a crop/variety AND a specific material are anchored
        # (prevents unrelated pests on the same crop from flooding the answer or leaking warnings).
        _asks_broad_pest_list = any(
            cue in qn
            for cue in ("những bệnh nào", "các bệnh", "danh sách bệnh", "sâu bệnh thường gặp", "hay bị bệnh gì", "hay bị sâu gì")
        )
        if (
            plant_keys
            and focus_mat_keys
            and not pre_query_banned
            and not is_any_legality_q
            and not wanted_rec_traits
            and not _asks_broad_pest_list
        ):
            _cm_pats = extract_material_search_patterns(
                effective_query or req.query,
                list(focus_info.get("exact_mats") or ()) or entities,
            )
            _cm_key_set = set(focus_mat_keys)

            def _fact_matches_crop_mat(_ff_cm: dict[str, Any]) -> bool:
                _cks_cm = {str(k) for k in (_ff_cm.get("concept_keys") or ())}
                _cks_cm.update(str(k) for k in (_ff_cm.get("product_keys") or ()))
                _cks_cm.update(str(k) for k in (_ff_cm.get("active_ingredient_keys") or ()))
                if _cks_cm & _cm_key_set:
                    return True
                _blob_cm = " ".join([
                    " ".join(str(m) for m in (_ff_cm.get("materials") or ())),
                    " ".join(str(m) for m in (_ff_cm.get("product_names") or ())),
                    " ".join(str(m) for m in (_ff_cm.get("active_ingredient_names") or ())),
                    str(_ff_cm.get("summary") or ""),
                    str(_ff_cm.get("quote") or ""),
                ])
                return bool(_cm_pats and any(mp.search(_blob_cm) for mp in _cm_pats))

            _matched_cm_hd = [
                _f_cm for _f_cm in safe_facts
                if str(_f_cm.get("fact_type") or "") == "HuongDanDacTri" and _fact_matches_crop_mat(_f_cm)
            ]
            if _matched_cm_hd:
                safe_facts = [
                    _f_cm for _f_cm in safe_facts
                    if str(_f_cm.get("fact_type") or "") != "HuongDanDacTri" or _fact_matches_crop_mat(_f_cm)
                ]
                _cm_supp_mats: list[str] = []
                for _rf_cm in _raw_safe_facts:
                    if str(_rf_cm.get("fact_type") or "") != "HuongDanDacTri":
                        continue
                    if not _fact_matches_crop_mat(_rf_cm):
                        continue
                    for _bm_cm in (_rf_cm.get("banned_materials") or ()):
                        _bm_cm_s = str(_bm_cm or "").strip()
                        if _bm_cm_s and _bm_cm_s not in _cm_supp_mats:
                            _cm_supp_mats.append(_bm_cm_s)
                _suppressed_banned_mats = _cm_supp_mats

        _check_cancelled()
        _emit_stage("synthesize", "Đang tổng hợp dữ kiện, bảng thông số & liên kết WikiCrop...", "synthesize")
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
        if symptom_members and safe_facts and not _reverse_diag_q:
            _fw_sym_facts = format_web_answer(
                effective_query,
                answer_text,
                mode_used=resolved_mode,
                refused=False,
                entities=[e for e in entities if str(e.get("label") or "") != "TrieuChung"],
                facts=safe_facts,
                relationships=[r for r in relationships if str(r.get("rel_type") or "") != "CO_TRIEU_CHUNG"],
                text_units=[],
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
                symptom_members=None,
                concept_members=concept_members,
                crop_varieties_overview=crop_varieties_overview,
            )
            _sym_seen_p = {norm_vi_key(str(p or "").rstrip(".")) for p in (formatted_web.get("summary_paragraphs") or ())}
            for _fp_s in _fw_sym_facts.get("summary_paragraphs") or ():
                _fp_str = str(_fp_s or "").strip()
                if not _fp_str or is_protected_caveat_paragraph(_fp_str):
                    continue
                _fp_n = norm_vi_key(_fp_str.rstrip("."))
                if _fp_n and _fp_n not in _sym_seen_p:
                    _sym_seen_p.add(_fp_n)
                    formatted_web["summary_paragraphs"].append(_fp_str)
            _sym_seen_sp = {
                (str(sp.get("subject") or ""), str(sp.get("label") or ""), str(sp.get("value") or ""))
                for sp in (formatted_web.get("key_specs") or ())
                if isinstance(sp, dict)
            }
            for _sp_f in _fw_sym_facts.get("key_specs") or ():
                if isinstance(_sp_f, dict):
                    _sig_sp = (str(_sp_f.get("subject") or ""), str(_sp_f.get("label") or ""), str(_sp_f.get("value") or ""))
                    if _sig_sp not in _sym_seen_sp:
                        _sym_seen_sp.add(_sig_sp)
                        formatted_web["key_specs"].append(_sp_f)
            formatted_web["answer_points"] = list(formatted_web.get("summary_paragraphs") or ())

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
                "loại bỏ", "rút khỏi", "rút đăng ký", "rut dang ky",
                "danh mục", "lưu hành", "pháp lý", "75/2025",
                "có an toàn không", "co an toan khong", "an toàn không", "an toan khong",
            )
        )
        _asks_if_safe_q = any(
            k in qn
            for k in ("có an toàn không", "co an toan khong", "an toàn không", "an toan khong", "có an toàn cho", "co an toan cho")
        )
        permitted_in_legality_q: list[str] = (
            list(
                dict.fromkeys([
                    *detect_non_banned_bvtv_actives(effective_query or ""),
                    *detect_non_banned_bvtv_actives(req.query or ""),
                ])
            )
            if query_banned
            else []
        )
        _has_soft_usability_cue = bool(
            re.search(
                r"\b(?:"
                r"có\s+thể\s+(?:dùng|sử\s+dụng|xài|phun|bón)"
                r"|co\s+the\s+(?:dung|su\s+dung|xai|phun|bon)"
                r"|còn\s+(?:dùng|sử\s+dụng|xài)"
                r"|con\s+(?:dung|su\s+dung|xai)"
                r"|có\s+(?:dùng|sử\s+dụng|xài|phun)\s+(?:được|duoc|dc|đc)"
                r"|co\s+(?:dung|su\s+dung|xai|phun)\s+(?:duoc|dc)"
                r"|(?:dùng|sử\s+dụng|xài|phun|dung|su\s+dung|xai)\b[^.?!]{0,60}?\b(?:được|duoc|dc|đc)\s+(?:không|ko|khong|k|chưa|chua)"
                r")\b",
                qn,
            )
        )
        _asks_target_pest_only = (
            not _has_explicit_legal_cue
            and not _has_soft_usability_cue
            and any(k in qn for k in ("bệnh gì", "sâu gì", "trị bệnh gì", "phòng trừ bệnh gì", "dùng để trị", "đặc trị", "diệt sâu"))
        )
        if (
            not nutrient_members
            and (_has_explicit_legal_cue or _has_soft_usability_cue)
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
                if escalated_banned and not query_banned:
                    query_banned = escalated_banned
                elif query_banned:
                    _ban_bases_mr = {
                        re.sub(r"\s*\(.*?\)\s*", "", qb).strip().lower()
                        for qb in query_banned
                        if qb
                    }
                    for ai_nm in ai_terms:
                        if ai_nm in mat_names_disp:
                            continue
                        _ai_low = str(ai_nm).strip().lower()
                        if (
                            _ai_low
                            and not detect_banned_bvtv_materials([ai_nm])
                            and not any(bb in _ai_low for bb in _ban_bases_mr)
                            and ai_nm not in permitted_in_legality_q
                        ):
                            permitted_in_legality_q.append(ai_nm)
                elif mat_names_disp and _has_explicit_legal_cue:
                    ai_list_disp = [t for t in ai_terms if t not in mat_names_disp]
                    ai_note = f" (hoạt chất: {', '.join(ai_list_disp)})" if ai_list_disp else ""
                    non_banned_legality_lead = (
                        f"Theo kiểm tra danh mục thuốc BVTV cấm/rút khỏi lưu hành trong WikiCrop, "
                        f"{', '.join(mat_names_disp)}{ai_note} không nằm trong danh sách hoạt chất bị cấm tại Việt Nam; "
                        "khi sử dụng cần tuân thủ đúng đối tượng đăng ký, liều lượng và thời gian cách ly ghi trên nhãn sản phẩm."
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
        _is_multi_chem_legality_q = bool(
            len(focus_mat_keys) >= 2
            and (_has_explicit_legal_cue or _asks_if_safe_q or "bvtv_legality" in q_intents_live)
            and not _asks_active_composition
        )
        _is_multi_intent_banned_q = (
            not _asks_if_safe_q
            and not _is_multi_chem_legality_q
            and (
                len(plant_keys) >= 2
                or (
                    len(plant_keys) >= 1
                    and (
                        len(focus_pest_keys) >= 1
                        or len(focus_mat_keys) >= 2
                        or _asks_active_composition
                    )
                )
                or (effective_query or req.query).count(",") >= 3
            )
        )
        banned_legal_q = bool(
            query_banned
            and not _is_multi_intent_banned_q
            and (
                "bvtv_legality" in q_intents_live
                or _has_explicit_legal_cue
                or _has_soft_usability_cue
                or _asks_if_safe_q
                or (not plant_keys and not focus_pest_keys and not _asks_active_composition)
            )
        )
        if banned_legal_q:
            _seen_legal_ek = {str(e.get("entity_key") or "") for e in entities if e.get("entity_key")}
            for _me_leg in mentioned_entities or ():
                _ek_leg = str(_me_leg.get("entity_key") or "").strip()
                _lbl_leg = str(_me_leg.get("label") or _concrete_entity_label(_me_leg) or "")
                if (
                    _ek_leg
                    and _lbl_leg in {"CayTrong", "GiongCay", "PhanNhomGiong"}
                ):
                    if _ek_leg not in _seen_legal_ek:
                        _seen_legal_ek.add(_ek_leg)
                        entities.append({
                            **_me_leg,
                            "entity_key": _ek_leg,
                            "label": _lbl_leg,
                        })
                    primary_focus_keys.add(_ek_leg)
                    if not primary_entity_key:
                        primary_entity_key = _ek_leg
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
            _ef_raw_n = norm_vi_key(str(_ef_item.get("raw_value") or ""))
            _ef_trait_n = norm_vi_key(str(_ef_item.get("trait_name") or ""))
            _ef_subj_n = norm_vi_key(str(_ef_item.get("subject_name") or ""))
            _ef_is_obs = str(_ef_item.get("fact_type") or "") == "QuanSatTinhTrang"
            _matched_long = bool(_ef_sum_n and len(_ef_sum_n) >= 18 and _ef_sum_n[:45] in _summary_norm_blob)
            _matched_obs = bool(
                _ef_is_obs
                and len(_ef_raw_n) >= 2
                and _ef_raw_n in _summary_norm_blob
                and (
                    (_ef_trait_n and _ef_trait_n in _summary_norm_blob)
                    or (_ef_subj_n and _ef_subj_n in _summary_norm_blob)
                )
            )
            if _matched_long or _matched_obs:
                _aspect_matched_facts.append(_ef_item)
            else:
                _other_excerpt_facts.append(_ef_item)
        if _aspect_matched_facts and (len(focus_var_keys) >= 2 or is_comparison_q):
            _am_buckets: dict[str, list[dict[str, Any]]] = {}
            for _af in _aspect_matched_facts:
                _am_key = str(_af.get("subject_key") or norm_vi_key(str(_af.get("subject_name") or "")))
                _am_buckets.setdefault(_am_key, []).append(_af)
            if len(_am_buckets) >= 2:
                _interleaved_am: list[dict[str, Any]] = []
                _am_keys = list(_am_buckets.keys())
                _max_am = max(len(v) for v in _am_buckets.values())
                for _i_am in range(_max_am):
                    for _k_am in _am_keys:
                        if _i_am < len(_am_buckets[_k_am]):
                            _interleaved_am.append(_am_buckets[_k_am][_i_am])
                _aspect_matched_facts = _interleaved_am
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
        excerpt_units = [] if ((banned_legal_q and direct_banned_facts) or mat_fact_proxies or cv_ev_proxies or (rec_mode_active and prioritized_rec_ev_facts)) else safe_units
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
        excerpts = v711_orch.apply_stage0_anaphora_carry_over(
            effective_query or req.query,
            excerpts,
            entities=_stage0_entities,
        )
        if not inv_excerpts_used:
            excerpts = filter_excerpts_by_plant_scope(effective_query, excerpts, entities, _excerpt_scope_rels)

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
                permitted_materials=permitted_in_legality_q or None,
                asks_if_safe=_asks_if_safe_q,
            )
            det_summary.append(banned_intro)
            # Chỉ kèm hướng dẫn cũ khi câu hỏi CÓ neo cây/sâu bệnh cụ thể (không dump HuongDanDacTri cũ cho câu hỏi pháp lý đa hoạt chất T3_13!)
            if (focus_info["exact_crops"] or focus_info["exact_pests"]) and not _is_multi_chem_legality_q:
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
            if ga_ctx is None and len(focus_var_keys) >= 1 and not wants_pedigree_q:
                target_var_norms = {
                    norm_vi_key(str(ev.get("ten") or ""))
                    for ev in focus_info["exact_vars"]
                    if str(ev.get("ten") or "").strip()
                }
                target_var_codes = {
                    c.lower()
                    for ev in focus_info["exact_vars"]
                    for c in re.findall(r"\b[A-Za-z]{1,6}[-.]?\d{1,5}[A-Za-z0-9]*\b", str(ev.get("ten") or ""))
                }
                foreign_cultivar_re = re.compile(
                    r"\b(?:OM|ST|DT|ĐT|HP|TBR|VNR|KL|KT|LD|ROC|IR|LH|CK|TC|HD|VT|ĐS|DS|AGPPS|HT|VD|VN|BC)[-.]?\d{1,5}[A-Za-z0-9]*\b|\bSHT\b",
                    re.IGNORECASE,
                )
                cleaned_pts = []
                for pt in raw_sum_pts:
                    sub_sents = [s.strip() for s in _split_sentences_depth_aware(pt) if s.strip()]
                    kept_sub: list[str] = []
                    for s in sub_sents:
                        sn = norm_vi_key(s)
                        has_target = (
                            (bool(target_var_codes) and any(tc in s.lower() for tc in target_var_codes))
                            or any(tvn and tvn in sn for tvn in target_var_norms)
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

        # Biên tập lại `summary_paragraphs` sẽ thực hiện SAU Wave 2 qua `V711AIOrchestrator.polish_final_summary`
        # (giữ `det_summary` nguyên vẹn tại đây để không cắt cụt hay làm mất dữ kiện trước Wave 2)
        final_summary = list(det_summary)
        rw_used = False
        rw_accepted = False
        rw_reason = planner_fallback_reason
        slm_tel: dict[str, Any] = {
            "slm_used": False,
            "slm_accepted": False,
            "slm_accepted_changed": False,
            "slm_blocks_polished": 0,
            "slm_blocks_total": 0,
            "slm_reject_reasons": [],
            "slm_fallback_reason": planner_fallback_reason,
        }
        query_plan: dict[str, Any] = {}
        multihop_paths: list[dict[str, Any]] = []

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
            # Q56: If crop filter is present, summarize crop-scoped material_rows pests cleanly (never mixing Bưởi/Dừa/Lạc into Lúa!)
            if not mat_facts_matched and q_crop_surfs_nb and material_rows:
                scoped_pests_nb: list[str] = []
                scoped_subjs_nb: list[str] = []
                for _mr_nb in material_rows:
                    _sn_nb = str(_mr_nb.get("subject_name") or "").strip()
                    _sn_nb_n = norm_vi_key(_sn_nb)
                    if any(
                        _sn_nb_n == cs or re.match(rf"^{re.escape(cs)}\s+", _sn_nb_n)
                        for cs in q_crop_surfs_nb if cs
                    ):
                        if _sn_nb and _sn_nb not in scoped_subjs_nb:
                            scoped_subjs_nb.append(_sn_nb)
                        for _tp_nb in _mr_nb.get("target_pests") or ():
                            _tps = str(_tp_nb).strip()
                            if _tps and _tps not in scoped_pests_nb:
                                scoped_pests_nb.append(_tps)
                if scoped_pests_nb:
                    mat_facts_matched = [
                        f"Trên {', '.join(scoped_subjs_nb[:4])}, WikiCrop ghi nhận sử dụng để phòng trừ: {', '.join(scoped_pests_nb[:8])}."
                    ]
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
        _has_res_level_cue = any(
            k in qn
            for k in (
                "kháng", "khang", "chống chịu", "chong chiu",
                "cấp mấy", "cap may", "mức độ", "muc do",
                "mức nhiễm", "muc nhiem", "nhiễm nặng", "nhiễm nhẹ",
            )
        )
        is_var_resistance_level_q = bool(
            focus_var_keys
            and _has_res_level_cue
            and (
                "khang_sau_benh" in set(wanted_rec_traits)
                or bool({"pest_resistance", "quality_trait"} & q_aspects_live)
                or bool(re.search(r"\bcấp\s*mấy\b|\bcap\s*may\b|\bmức\s*(?:độ\s*)?(?:nhiễm|kháng|phản\s*ứng)\b", qn))
            )
        )
        _has_explicit_tx_cue = any(
            k in qn
            for k in (
                "côn trùng nào truyền",
                "con trung nao truyen",
                "môi giới nào truyền",
                "moi gioi nao truyen",
                "rầy nào truyền",
                "ray nao truyen",
                "truyền bởi",
                "truyen boi",
                "do ai truyền",
                "do con gì truyền",
                "do con gi truyen",
                "truyền bệnh",
                "truyen benh",
                "lây truyền",
                "lay truyen",
                "môi giới",
                "moi gioi",
            )
        )
        _is_rootstock_ask_tx_guard = any(
            k in qn for k in ("gốc ghép", "goc ghep", "làm gốc ghép", "lam goc ghep")
        )
        _is_vector_tx_q = _has_explicit_tx_cue or (
            "vector_transmission" in q_intents_live and not _is_rootstock_ask_tx_guard
        )
        _raw_pest_ents_tx = [
            e for e in (focus_info.get("exact_pests") or entities)
            if str(e.get("label") or "") == "SauBenh" and e.get("entity_key")
        ]
        if not _raw_pest_ents_tx:
            _raw_pest_ents_tx = [
                e for e in entities
                if str(e.get("label") or "") == "SauBenh" and e.get("entity_key")
            ]
        _non_umb_pest_ents_tx = [
            e for e in _raw_pest_ents_tx
            if str(e.get("entity_key") or "") not in _GENERIC_UMBRELLA_VECTOR_KEYS
        ]
        pest_ents_tx = _prune_subsumed_pest_entities(
            _non_umb_pest_ents_tx or _raw_pest_ents_tx,
            effective_query or req.query,
        )
        if (
            _is_vector_tx_q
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

        # Cảnh báo hóa chất tẩy rửa gia dụng (W06) — thống nhất cùng ngoại lệ F-04
        household_warn = _check_household_chemical_misuse_block(effective_query or req.query) or ""
        if household_warn and household_warn not in " ".join(final_summary):
            final_summary = [household_warn, *final_summary]
            final_answer_text = " ".join(final_summary)
            # F-09: cap unrelated graph edges on household chemical misuse warnings
            if len(relationships) > 16:
                relationships = relationships[:16]

        # Kiểm tra tiền đề ghép hai loài khác họ thực vật không tương thích (W08/Q31)
        graft_reject_msg = ""
        _graft_hit_late = _detect_cross_family_graft_incompatibility(
            effective_query or req.query,
            entities,
            taxonomy_rows,
            relationships,
            q_intents=q_intents_live,
        )
        if _graft_hit_late is not None:
            graft_reject_msg, _graft_pair_ents, _ = _graft_hit_late
            _graft_wlinks_late = _attach_wiki_links(
                _graft_pair_ents,
                [],
                [],
                local_index=_local_idx_live,
                explorer=exp,
            )
            return {
                "query": req.query,
                "normalized_query": effective_query,
                "mode_used": "local" if planned_mode == "auto" else planned_mode,
                "planned_mode": "local" if planned_mode == "auto" else planned_mode,
                "scope_tier": "narrow",
                "status": ResponseStatus.OUT_OF_DOMAIN.value,
                "use_local_ai": use_ai,
                "slm_used": planner_used_slm,
                "slm_accepted": False,
                "slm_fallback_reason": "false_premise_graft",
                "answer": graft_reject_msg,
                "summary_paragraphs": [graft_reject_msg],
                "key_specs": [],
                "answer_points": [graft_reject_msg],
                "refused": True,
                "citations": [],
                "paragraph_citations": _early_para_citations([graft_reject_msg], is_safety=True),
                "source_excerpts": [],
                "total_excerpts": 0,
                "effective_top_k": retrieval_top_k,
                "entities": _graft_pair_ents,
                "wiki_links": _graft_wlinks_late,
                "primary_entity_key": str(_graft_pair_ents[0].get("entity_key") or "") if _graft_pair_ents else "",
                "graph_mode": "comparison" if len(_graft_pair_ents) >= 2 else ("entity_focus" if _graft_pair_ents else "empty"),
                "facts": [],
                "relationships": [],
                "communities": [],
                "entities_used": [str(e.get("ten") or "") for e in _graft_pair_ents if e.get("ten")],
                "communities_used": [],
            }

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
                "paragraph_citations": _early_para_citations([no_ent_msg], is_safety=False),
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

        # Wave 2 deterministic quality & coverage enhancements (Q02-Q03, Q09, Q13, Q15, Q17-Q20, Q23, Q35-Q46, Q51-Q52, Q60-Q61)
        _supp_warn = ""
        _has_legal_hd = False
        _supp_still_mentioned = False
        _is_sym_only_q = False
        _strict_num_handled = False
        _cc_replace = False
        _summary_before_wave2 = list(final_summary)
        if not banned_legal_q and not household_warn and not graft_reject_msg:
            _comp_ans: str | None = None
            _sym_summary: list[str] = []
            # Q13: Pure active ingredient composition answer
            if _asks_active_composition:
                _comp_entities = [
                    {
                        **e,
                        "label": e.get("ten") or e.get("label") or "",
                        "name": e.get("ten") or "",
                        "entity_type": (
                            "san pham"
                            if str(e.get("label") or "") == "SanPhamVatTu"
                            else str(e.get("label") or "")
                        ),
                    }
                    for e in entities
                ]
                _ent_key_set = {str(e.get("entity_key") or "") for e in entities if e.get("entity_key")}
                _comp_rows: list[dict[str, Any]] = []
                for r in relationships:
                    _obj_key = str(
                        r.get("object_key")
                        or (r.get("dst_key") if str(r.get("dst_key") or "") in _ent_key_set else "")
                    ).strip()
                    _comp_row: dict[str, Any] = {
                        **r,
                        "value": r.get("value") or r.get("dst_name") or "",
                    }
                    if _obj_key:
                        _comp_row["object_key"] = _obj_key
                    else:
                        _comp_row.pop("object_key", None)
                    _comp_rows.append(_comp_row)
                _comp_rows.extend(safe_facts)
                for _mr_c in material_rows or ():
                    _mk_c = str(_mr_c.get("material_key") or _mr_c.get("entity_key") or "").strip()
                    _mn_c = str(_mr_c.get("material_name") or _mr_c.get("ten") or "").strip()
                    for _ai_c in _mr_c.get("active_ingredients") or ():
                        if str(_ai_c or "").strip():
                            _row_c: dict[str, Any] = {"predicate": "CHUA_HOAT_CHAT", "value": str(_ai_c).strip()}
                            if _mk_c:
                                _row_c["subject_key"] = _mk_c
                            if _mn_c:
                                _row_c["subject_name"] = _mn_c
                            _comp_rows.append(_row_c)
                _comp_ans = build_pure_active_composition_answer(
                    effective_query or req.query,
                    _comp_entities,
                    _comp_rows,
                    True,
                )
                if _comp_ans:
                    if symptom_members and final_summary:
                        if _comp_ans not in " ".join(final_summary):
                            final_summary = [_comp_ans, *final_summary]
                    else:
                        final_summary = [_comp_ans]
            # Q18-Q20: Symptom-only queries (suppress unasked unrelated pests & banned warnings)
            _sym_q = effective_query or req.query
            _sym_qn = norm_vi_key(_sym_q)
            _is_sym_only_q = bool(
                not _comp_ans
                and is_symptom_only_query(_sym_q, sorted(focus_pest_keys))
            )
            if _is_sym_only_q and not focus_mat_keys and not query_banned:
                _suppressed_banned_mats.clear()
                banned_warns = []
                direct_banned_warns = []
                final_summary = [
                    p for p in final_summary
                    if not re.search(r"cảnh\s+báo\s+pháp\s+lý", str(p or ""), re.IGNORECASE)
                ]
            if _is_sym_only_q and hasattr(exp, "get_pest_symptoms_bulk"):
                _sym_rows = _call_with_neo4j_retry(
                    lambda: exp.get_pest_symptoms_bulk(sorted(focus_pest_keys))
                )
                _flat_sym_rows: list[dict[str, Any]] = []
                _seen_ex_sym = {str(ex.get("unit_id") or "") for ex in excerpts if ex.get("unit_id")}
                for _sr in _sym_rows or ():
                    if not isinstance(_sr, dict):
                        continue
                    if _sr.get("symptoms"):
                        _pk_s = str(_sr.get("pest_key") or "")
                        for _sym_i in _sr.get("symptoms") or ():
                            if not isinstance(_sym_i, dict):
                                continue
                            _snm_i = str(_sym_i.get("symptom_name") or "").strip()
                            _sdesc_i = str(_sym_i.get("description") or "").strip()
                            _sval_i = (
                                f"{_snm_i}: {_sdesc_i}"
                                if (_snm_i and _sdesc_i and _sdesc_i.lower() != _snm_i.lower())
                                else (_sdesc_i or _snm_i)
                            )
                            if _sval_i:
                                _flat_sym_rows.append({
                                    "entity_key": _pk_s,
                                    "predicate": "CO_TRIEU_CHUNG",
                                    "value": _sval_i,
                                })
                            for _ev_s in (_sym_i.get("evidence") or ())[:2]:
                                if not isinstance(_ev_s, dict):
                                    continue
                                _uid_s = str(_ev_s.get("unit_id") or "").strip()
                                if _uid_s and _uid_s not in _seen_ex_sym:
                                    _seen_ex_sym.add(_uid_s)
                                    _q_s = str(_ev_s.get("quote") or "").strip()
                                    excerpts.append({
                                        "unit_id": _uid_s,
                                        "page_title": str(_ev_s.get("page_title") or _sr.get("pest_name") or "WikiCrop"),
                                        "clean_text": _q_s,
                                        "quotes": [_q_s] if _q_s else [],
                                    })
                    else:
                        _flat_sym_rows.append(_sr)
                _sym_entities = [{**e, "label": e.get("ten") or e.get("label") or ""} for e in entities]
                _sym_facts = [
                    *safe_facts,
                    *(
                        {
                            "entity_key": r.get("src_key"),
                            "predicate": r.get("rel_type"),
                            "value": r.get("dst_name"),
                        }
                        for r in relationships
                        if str(r.get("rel_type") or "") == "CO_TRIEU_CHUNG"
                    ),
                ]
                _sym_summary = build_symptom_only_summary(
                    sorted(focus_pest_keys),
                    _sym_entities,
                    _flat_sym_rows,
                    _sym_facts,
                )
                if _sym_summary:
                    _asks_stage_sym = any(k in _sym_qn for k in ("giai đoạn", "thời điểm", "lúc nào"))
                    if _asks_stage_sym and final_summary:
                        _stage_lines = [
                            p for p in final_summary
                            if not re.search(r"cảnh\s+báo\s+pháp\s+lý", str(p or ""), re.IGNORECASE)
                            and any(
                                sk in norm_vi_key(str(p or ""))
                                for sk in (
                                    "giai đoạn",
                                    "thời điểm",
                                    "thời kỳ",
                                    "lúc ",
                                    "đẻ nhánh",
                                    "làm đòng",
                                    "trỗ",
                                    "ngậm sữa",
                                    "chín",
                                    "mạ",
                                    "cây con",
                                    "ra hoa",
                                    "kết trái",
                                    "nảy chồi",
                                    "sinh trưởng",
                                    "mùa mưa",
                                    "mùa khô",
                                    "vụ ",
                                    "ngày sau",
                                )
                            )
                        ]
                        _existing_sym_n = {norm_vi_key(s) for s in _sym_summary}

                        def _sym_core(s_txt: str) -> str:
                            c_n = norm_vi_key(str(s_txt or ""))
                            c_n = re.sub(r"^triệu\s+chứng\s+của\s+", "", c_n)
                            if ":" in c_n:
                                _, _rhs = c_n.split(":", 1)
                                if len(_rhs.strip()) >= 12:
                                    return _rhs.strip(" .;")
                            return c_n.strip(" .;")

                        _existing_sym_cores = [_sym_core(s) for s in _sym_summary if _sym_core(s)]
                        _merged_sym = list(_sym_summary)
                        for _sl in _stage_lines:
                            _kept_sents: list[str] = []
                            for _sent_s in _split_sentences_depth_aware(str(_sl or "").strip()):
                                _sent_s = _sent_s.strip()
                                if not _sent_s:
                                    continue
                                _sent_n = norm_vi_key(_sent_s)
                                _sent_c = _sym_core(_sent_s)
                                _is_dup = _sent_n in _existing_sym_n or (
                                    len(_sent_c) >= 12
                                    and any(_sent_c in _ec or _ec in _sent_c for _ec in _existing_sym_cores)
                                )
                                if not _is_dup:
                                    _existing_sym_n.add(_sent_n)
                                    if _sent_c:
                                        _existing_sym_cores.append(_sent_c)
                                    _kept_sents.append(_sent_s)
                            if _kept_sents:
                                _merged_sym.append(" ".join(_kept_sents))
                        final_summary = _merged_sym
                    else:
                        final_summary = _sym_summary
                    if not focus_mat_keys and not query_banned:
                        _suppressed_banned_mats.clear()
                        banned_warns = []
                        direct_banned_warns = []

            if not _comp_ans and not _sym_summary:
                # Q15: Agronomic scale definition/grading from ontology JSON (standalone when no plant entity asked)
                _scale_hit = _try_scale_definition_answer(effective_query or req.query)
                if _scale_hit is not None:
                    _sc_txt, _sc_specs = _scale_hit
                    final_summary = [_sc_txt] if not plant_keys else [_sc_txt, *final_summary[:1]]
                    if _sc_specs:
                        filtered_key_specs = [*_sc_specs, *filtered_key_specs][:15] if plant_keys else _sc_specs
                # Q09: Bare cultivar code collision disambiguation (e.g. L18)
                _code_lead = _build_code_collision_lead(
                    effective_query or req.query,
                    entities,
                    relationships,
                    explorer=exp,
                    local_index=_local_idx_live,
                )
                if _code_lead and _code_lead not in " ".join(final_summary):
                    final_summary = [_code_lead]
                # Q17: Single-variety resistance/susceptibility query -> report variety traits, suppress parent-crop pesticide dumps
                _asks_res_only = (
                    bool(focus_var_keys)
                    and len(focus_var_keys) == 1
                    and any(k in qn for k in ("kháng", "chống chịu", "mức độ nhiễm", "nhiễm nhẹ", "nhiễm nặng"))
                    and not any(k in qn for k in ("thuốc", "phun", "xịt", "trị ", "đặc trị", "hoạt chất", "liều"))
                )
                if _asks_res_only:
                    _var_res_lines: list[str] = []
                    _var_res_pest_match_lines: list[str] = []
                    _var_stress_lines: list[str] = []
                    _var_ek_r = str(focus_info["exact_vars"][0].get("entity_key") or "").strip()
                    _p_asked_n = (
                        norm_vi_key(str(focus_info["exact_pests"][0].get("ten") or ""))
                        if focus_pest_keys and focus_info.get("exact_pests")
                        else ""
                    )
                    _has_qual_edge_for_pest = False
                    # Đồng bộ các cạnh KHANG/CHONG_CHIU/NHIEM trực tiếp từ đồ thị (tránh lệch với bảng thông số)
                    for _r_res in relationships or ():
                        if (
                            str(_r_res.get("src_key") or "") == _var_ek_r
                            and str(_r_res.get("rel_type") or "") in {"KHANG", "CHONG_CHIU", "NHIEM"}
                        ):
                            _rt_r = str(_r_res.get("rel_type") or "")
                            _dn_r = str(_r_res.get("dst_name") or "").strip()
                            if not _dn_r:
                                continue
                            _lbl_r = "Kháng" if _rt_r == "KHANG" else ("Chống chịu" if _rt_r == "CHONG_CHIU" else "Nhiễm")
                            _line_r = f"Kháng sâu bệnh: {_lbl_r} {_dn_r}"
                            if _p_asked_n and _p_asked_n in norm_vi_key(_dn_r):
                                _has_qual_edge_for_pest = True
                                _var_res_pest_match_lines.append(_line_r)
                            else:
                                _var_res_lines.append(_line_r)
                    for _f_r in safe_facts or ():
                        if str(_f_r.get("fact_type") or "") != "QuanSatTinhTrang":
                            continue
                        _tf_r = str(_f_r.get("trait_family") or "")
                        _tn_r = norm_vi_key(str(_f_r.get("trait_name") or ""))
                        if _tf_r in {"khang_sau_benh", "khang_sau_benh_stress"} or any(
                            k in _tn_r for k in ("kháng", "nhiễm", "chống chịu", "chống đổ", "phản ứng")
                        ):
                            _rv_r = str(_f_r.get("raw_value") or "").strip()
                            if _rv_r:
                                _entry_r = f"{_f_r.get('trait_name')}: {_rv_r}"
                                if _p_asked_n and _p_asked_n in norm_vi_key(_entry_r):
                                    _var_res_pest_match_lines.append(_entry_r)
                                else:
                                    _var_res_lines.append(_entry_r)
                        elif _tf_r == "chong_chiu_moi_truong" or "chịu " in _tn_r:
                            _rv_s = str(_f_r.get("raw_value") or "").strip()
                            if _rv_s:
                                _var_stress_lines.append(f"{_f_r.get('trait_name')}: {_rv_s}")
                    _merged_res_lines = list(dict.fromkeys([*_var_res_pest_match_lines, *_var_res_lines]))
                    if not (focus_pest_keys and _merged_res_lines):
                        _merged_res_lines = list(dict.fromkeys([*_merged_res_lines, *_var_stress_lines]))
                    if _merged_res_lines:
                        _vname_r = str(focus_info["exact_vars"][0].get("ten") or "Giống này").strip()
                        _res_txt = f"Theo dữ liệu WikiCrop về khả năng kháng/chống chịu của {_vname_r}: " + "; ".join(_merged_res_lines[:6]) + "."
                        _res_caveat = ""
                        if focus_pest_keys:
                            _p_asked = str(focus_info["exact_pests"][0].get("ten") or "").strip()
                            _has_numeric_irri = bool(re.search(r"\bcấp\s*(?:bệnh\s*)?\d|\d\s*/\s*9\b", _res_txt, re.IGNORECASE))
                            if _p_asked and (norm_vi_key(_p_asked) not in norm_vi_key(_res_txt) or (_has_qual_edge_for_pest and not _has_numeric_irri)):
                                _rice_cands = [
                                    _vname_r,
                                    str(focus_info["exact_vars"][0].get("entity_key") or ""),
                                    *(str(e.get("ten") or "") for e in entities if str(e.get("label") or "") in {"CayTrong", "GiongCay", "PhanNhomGiong"}),
                                    *(str(e.get("entity_key") or "") for e in entities if str(e.get("label") or "") in {"CayTrong", "GiongCay", "PhanNhomGiong"}),
                                    *(str(r.get("src_name") or "") for r in relationships if str(r.get("rel_type") or "") == "BAO_GOM"),
                                    *(str(r.get("src_key") or "") for r in relationships if str(r.get("rel_type") or "") == "BAO_GOM"),
                                    *(str(tr.get("crop_name") or "") for tr in (taxonomy_rows or ())),
                                    *(str(gn) for tr in (taxonomy_rows or ()) for gn in (tr.get("crop_groups") or tr.get("groups") or ())),
                                ]
                                _is_rice_res = any(
                                    bool(re.search(r"\blúa\b", str(c or "").casefold()))
                                    or "caytrong:lua" in str(c or "").lower()
                                    or "crop:lua" in str(c or "").lower()
                                    or "giongcay:lua_" in str(c or "").lower()
                                    or "variety:lua_" in str(c or "").lower()
                                    for c in _rice_cands
                                )
                                if _is_rice_res:
                                    if _has_qual_edge_for_pest:
                                        _res_caveat = f"Lưu ý dữ liệu: đồ thị ghi nhận quan hệ kháng {_p_asked} ở mức định tính, hiện chưa có điểm cấp IRRI (0–9) chi tiết trên {_vname_r}."
                                    else:
                                        _res_caveat = f"Lưu ý dữ liệu: hiện chưa có điểm cấp IRRI riêng biệt cho {_p_asked} trên {_vname_r}."
                                else:
                                    _res_caveat = f"Lưu ý dữ liệu: hiện chưa có mức đánh giá kháng bệnh riêng biệt trong WikiCrop cho {_p_asked} trên {_vname_r}."
                        final_summary = [_res_txt, _res_caveat] if _res_caveat else [_res_txt]
                        _suppressed_banned_mats.clear()
                # Q35/Q36: Prioritize LAM_GOC_GHEP_CHO & grafting facts
                if ("graft_action" in q_intents_live or "gốc ghép" in qn or "phương pháp ghép" in qn):
                    _graft_rels = [r for r in relationships if str(r.get("rel_type") or "") == "LAM_GOC_GHEP_CHO"]
                    if _graft_rels:
                        _g_pairs = list(dict.fromkeys(f"{r.get('src_name')} làm gốc ghép cho {r.get('dst_name')}" for r in _graft_rels if r.get("src_name") and r.get("dst_name")))[:6]
                        if _g_pairs:
                            final_summary = [f"Quan hệ gốc ghép ghi nhận trong WikiCrop: {'; '.join(_g_pairs)}.", *final_summary]
                # Q37-Q40: Multi-aspect balanced slot synthesis
                _ma_paras = _build_multi_aspect_balanced_summary(
                    effective_query or req.query,
                    entities,
                    relationships,
                    taxonomy_rows,
                    safe_facts,
                    excerpts,
                )
                if _ma_paras:
                    final_summary = _ma_paras
                # Q41-Q43: Explicit cross-crop INTERSECT / per-crop split (only when shared intent asked)
                _cc_lead, _cc_replace = _build_cross_crop_intersection_summary(
                    effective_query or req.query,
                    entities,
                    relationships,
                    safe_facts,
                    material_rows=material_rows,
                )
                if _cc_lead:
                    if _cc_replace:
                        _suppressed_banned_mats.clear()
                        if any(str(e.get("label") or "") in {"HoatChatDuongChat", "SanPhamVatTu"} for e in entities):
                            _cc_lead = f"{_cc_lead} Khi sử dụng cần tuân thủ đối tượng đăng ký và hướng dẫn trên nhãn sản phẩm."
                        final_summary = [_cc_lead]
                    else:
                        final_summary = [_cc_lead, *final_summary]
                # Q44-Q46: Strict per-subject AND numeric filtering over variety_trait_facts + safe_facts + key_specs
                _num_lead, _num_matched_names = _collect_strict_numeric_matches(
                    effective_query or req.query,
                    [*(variety_trait_facts or []), *safe_facts],
                    key_specs=filtered_key_specs,
                    allowed_crop_keys=crop_only_keys,
                    allowed_crop_names=[
                        str(e.get("ten") or "")
                        for e in entities
                        if str(e.get("entity_key") or "") in set(crop_only_keys)
                    ],
                    local_index=_local_idx_live,
                    relationships=relationships,
                )
                _strict_num_handled = False
                if _num_lead and not _ma_paras:
                    final_summary = [_num_lead]
                    _strict_num_handled = True
                    if _num_matched_names:
                        _num_specs = [
                            sp for sp in filtered_key_specs
                            if norm_vi_key(str(sp.get("subject") or "")) in _num_matched_names
                        ]
                        if _num_specs:
                            filtered_key_specs = _num_specs
                elif _q_num_constraints and crop_only_keys and not has_var_key and _num_lead == "":
                    _crop_disp_num = ", ".join(
                        str(e.get("ten") or "")
                        for e in entities
                        if str(e.get("entity_key") or "") in set(crop_only_keys) and e.get("ten")
                    ) or "cây trồng này"
                    final_summary = [
                        f"Trong WikiCrop hiện chưa ghi nhận giống {_crop_disp_num} nào thỏa mãn điều kiện số nêu trong câu hỏi."
                    ]
                    filtered_key_specs = []
                    _strict_num_handled = True
                # Q52: Dual-stress ("phèn" and "mặn") variety synthesis
                _q52_src = unicodedata.normalize("NFC", (effective_query or req.query).casefold())
                _q52_fold = "".join(
                    c
                    for c in unicodedata.normalize("NFD", _q52_src)
                    if not unicodedata.combining(c)
                ).replace("đ", "d")
                _q52_has_phen = bool(re.search(r"\b(?:phèn|phen)\b", _q52_src))
                _q52_has_man = bool(
                    re.search(r"\bmặn\b", _q52_src)
                    or re.search(r"\b(?:chiu\s+man|nhiem\s+man|dat\s+man|phen\s+man|man\s+phen)\b", _q52_fold)
                )
                _q52_asks_tolerant_var = (not mat_keys) or any(
                    cue in _q52_fold
                    for cue in ("giong", "loai", "cay nao", "chiu phen", "chiu man", "khang")
                )
                if (
                    _q52_has_phen
                    and _q52_has_man
                    and not _is_soil_mat_only_q
                    and not has_soil_amendment_intent(effective_query or req.query)
                    and _q52_asks_tolerant_var
                    and (hasattr(exp, "get_dual_stress_varieties") or _local_idx_live is not None)
                ):
                    _ds_rows: list[dict[str, Any]] = []
                    if hasattr(exp, "get_dual_stress_varieties"):
                        try:
                            _ds_rows = _call_with_neo4j_retry(
                                lambda: exp.get_dual_stress_varieties(["phèn", "mặn"], crop_keys=crop_only_keys or None)
                            )
                        except TypeError:
                            _ds_rows = _call_with_neo4j_retry(lambda: exp.get_dual_stress_varieties(["phèn", "mặn"]))
                    if not _ds_rows and _local_idx_live is not None:
                        _ds_rows = _get_dual_stress_varieties_local(
                            _local_idx_live,
                            ["phèn", "mặn"],
                            crop_keys=crop_only_keys or None,
                        )
                    _ds_norm_rows = []
                    for _dr in _ds_rows or ():
                        if not isinstance(_dr, dict):
                            continue
                        _tol_str = "; ".join(str(x) for x in (_dr.get("tolerance_vals") or ()) if x)
                        _yld_str = ", ".join(str(x) for x in (_dr.get("yield_vals") or ()) if x)
                        _ds_norm_rows.append({
                            **_dr,
                            "tolerance": _dr.get("tolerance") or _tol_str,
                            "yield": _dr.get("yield") or _yld_str,
                        })
                    _ds_lines, _ds_ev = format_dual_stress_varieties_summary(_ds_norm_rows)
                    if _ds_lines:
                        _q52_multi_ask = bool(
                            _ma_paras
                            or any(
                                kw in _q52_fold
                                for kw in (
                                    "bon phan",
                                    "mat do",
                                    "ky thuat",
                                    "cham soc",
                                    "gieo sa",
                                    "cach trong",
                                    "tuoi nuoc",
                                    "phong tru",
                                    "phong tri",
                                    "sau benh",
                                    "thoi gian sinh truong",
                                    "tgst",
                                    "thuoc",
                                    "cach ly",
                                )
                            )
                            or ";" in _q52_src
                            or any(kw in _q52_fold for kw in ("bon phan", "mat do", "gieo sa", "khoang cach"))
                        )
                        if (_q52_multi_ask or bool(_num_lead)) and final_summary:
                            _already_has_ds_list = bool(
                                rec_mode_active
                                and any("đáp ứng chống chịu môi trường" in norm_vi_key(p) for p in final_summary)
                            )
                            if not _already_has_ds_list:
                                _existing_52 = {norm_vi_key(p) for p in final_summary}
                                _merged_52 = list(final_summary)
                                for _dl in _ds_lines:
                                    if norm_vi_key(_dl) not in _existing_52:
                                        _existing_52.add(norm_vi_key(_dl))
                                        _merged_52.append(_dl)
                                final_summary = _merged_52
                        else:
                            final_summary = _ds_lines
                        _seen_ex_52 = {str(ex.get("unit_id") or "") for ex in excerpts if ex.get("unit_id")}
                        for _dr in _ds_rows or ():
                            for _ev_52 in (_dr.get("evidence") or ())[:2]:
                                if not isinstance(_ev_52, dict):
                                    continue
                                _uid_52 = str(_ev_52.get("unit_id") or "").strip()
                                if _uid_52 and _uid_52 not in _seen_ex_52:
                                    _seen_ex_52.add(_uid_52)
                                    _q_52 = str(_ev_52.get("quote") or "").strip()
                                    excerpts.append({
                                        "unit_id": _uid_52,
                                        "page_title": str(_ev_52.get("page_title") or _dr.get("variety_name") or "WikiCrop"),
                                        "clean_text": _q_52,
                                        "quotes": [_q_52] if _q_52 else [],
                                    })
                # Defer fertilizing / sowing density append until after _cap_bloated_summary so it is preserved
                _fert_density_extra_line = ""
                _q_fert_density_fold = "".join(
                    c
                    for c in unicodedata.normalize("NFD", unicodedata.normalize("NFC", (effective_query or req.query).casefold()))
                    if not unicodedata.combining(c)
                ).replace("đ", "d")
                _asks_fert_or_density = any(
                    kw in _q_fert_density_fold for kw in ("bon phan", "mat do", "gieo sa", "khoang cach")
                )
                if (rec_mode_active or (_q52_has_phen and _q52_has_man)) and _asks_fert_or_density:
                    _cur_fert_density_n = norm_vi_key(" ".join(final_summary))
                    _missing_fert = ("bon phan" in _q_fert_density_fold) and ("bón phân" not in _cur_fert_density_n and "bón lót" not in _cur_fert_density_n and "bón thúc" not in _cur_fert_density_n and "npk" not in _cur_fert_density_n)
                    _missing_dens = any(k in _q_fert_density_fold for k in ("mat do", "gieo sa", "khoang cach")) and ("mật độ" not in _cur_fert_density_n and "gieo sạ" not in _cur_fert_density_n and "kg/ha" not in _cur_fert_density_n and "khoảng cách" not in _cur_fert_density_n)
                    if _missing_fert or _missing_dens:
                        _target_crop_ent = next(
                            (e for e in entities if str(e.get("label") or "") == "CayTrong" and e.get("entity_key")),
                            None,
                        )
                        _tc_key = str(_target_crop_ent.get("entity_key") or "") if _target_crop_ent else ""
                        _tc_name = str(_target_crop_ent.get("ten") or "cây trồng").strip() if _target_crop_ent else "cây trồng"
                        _fert_density_pool: list[dict[str, Any]] = list(safe_facts or ())
                        if not any(
                            str(f.get("fact_type") or "") == "BuocCanhTac"
                            and (str(f.get("phase") or "").lower() in {"bon_phan", "mat_do"} or any(k in norm_vi_key(str(f.get("summary") or "")) for k in ("bón phân", "mật độ", "gieo sạ", "khoảng cách", "bón lót", "bón thúc")))
                            for f in _fert_density_pool
                        ):
                            _fert_density_idx = getattr(app.state, "_v711_graph_index", None) or _local_idx_live
                            if _fert_density_idx is None and _allow_disk_index_fallback:
                                try:
                                    from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex

                                    _fert_idx_dir = settings.data_dir / "graphrag_index_v60"
                                    if (_fert_idx_dir / "manifest.json").is_file():
                                        _fert_density_idx = (
                                            LocalGraphRAGIndex.load(_fert_idx_dir)
                                            if hasattr(LocalGraphRAGIndex, "load")
                                            else LocalGraphRAGIndex(_fert_idx_dir)
                                        )
                                        app.state._v711_graph_index = _fert_density_idx
                                except (OSError, RuntimeError, ValueError, TypeError, AttributeError, KeyError, ImportError):
                                    _fert_density_idx = None
                            if _fert_density_idx is not None:
                                for _fert_raw_fact in (getattr(_fert_density_idx, "facts", None) or ()):
                                    if not isinstance(_fert_raw_fact, dict) or _fert_raw_fact.get("source_quarantined"):
                                        continue
                                    _fert_subj_key = str(_fert_raw_fact.get("subject_key") or "")
                                    _fert_subj_norm = norm_vi_key(str(_fert_raw_fact.get("subject_name") or ""))
                                    if _tc_key and (_fert_subj_key == _tc_key or norm_vi_key(_tc_name) == _fert_subj_norm or _fert_subj_norm.startswith(norm_vi_key(_tc_name) + " ")):
                                        _fert_density_pool.append(_fert_raw_fact)
                        _fert_snips: list[str] = []
                        _dens_snips: list[str] = []
                        for _fert_fact in _fert_density_pool:
                            if _fert_fact.get("source_quarantined"):
                                continue
                            _fert_fact_type = str(_fert_fact.get("fact_type") or "")
                            _fert_phase = str(_fert_fact.get("phase") or "").lower()
                            _fert_summary = str(_fert_fact.get("summary") or _fert_fact.get("raw_value") or "").strip()
                            if not _fert_summary:
                                continue
                            _fert_summary_norm = norm_vi_key(_fert_summary)
                            _fert_trait_norm = norm_vi_key(str(_fert_fact.get("trait_name") or ""))
                            _fert_clean_clause = _trim_clean_clause(_fert_summary).rstrip(" .;")
                            if not _fert_clean_clause:
                                continue
                            if _fert_fact_type == "BuocCanhTac" and (_fert_phase == "bon_phan" or any(k in _fert_summary_norm for k in ("bón phân", "bón lót", "bón thúc", "phân đạm", "npk"))):
                                if _fert_clean_clause not in _fert_snips and len(_fert_snips) < 2:
                                    _fert_snips.append(_fert_clean_clause)
                            elif (
                                (_fert_fact_type == "BuocCanhTac" and (_fert_phase == "mat_do" or any(k in _fert_summary_norm for k in ("mật độ", "gieo sạ", "lượng giống", "khoảng cách"))))
                                or (_fert_fact_type == "QuanSatTinhTrang" and any(k in _fert_trait_norm for k in ("mật độ", "gieo sạ", "lượng giống", "khoảng cách")))
                            ):
                                _dens_label = f"{_fert_fact.get('trait_name')}: {_fert_clean_clause}" if _fert_fact_type == "QuanSatTinhTrang" and _fert_fact.get("trait_name") else _fert_clean_clause
                                if _dens_label not in _dens_snips and len(_dens_snips) < 2:
                                    _dens_snips.append(_dens_label)
                        _fert_density_bits = [
                            *(_fert_snips[:2] if _missing_fert else []),
                            *(_dens_snips[:2] if _missing_dens else []),
                        ]
                        if _fert_density_bits:
                            _fert_density_extra_line = (
                                f"Kỹ thuật bón phân & mật độ gieo sạ ({_tc_name}): " + "; ".join(_fert_density_bits) + "."
                            )
                # Q23: Product + "nguyên tắc 4 đúng" + PHI query
                if _concrete_sp_ents and ("4 đúng" in qn or "bốn đúng" in qn):
                    _sp_nm_23 = str(_concrete_sp_ents[0].get("ten") or "").strip()
                    _ai_23: list[str] = []
                    _pests_23: list[str] = []
                    for _mr_23 in (material_rows or ()):
                        for _a_23 in (_mr_23.get("active_ingredients") or ()):
                            if str(_a_23).strip() and str(_a_23).strip() not in _ai_23:
                                _ai_23.append(str(_a_23).strip())
                        _sn_23 = norm_vi_key(str(_mr_23.get("subject_name") or ""))
                        if not crop_only_keys or any(
                            norm_vi_key(str(e.get("ten") or "")) in _sn_23
                            for e in entities if str(e.get("entity_key") or "") in crop_only_keys
                        ):
                            for _p_23 in (_mr_23.get("target_pests") or ()):
                                if str(_p_23).strip() and str(_p_23).strip() not in _pests_23:
                                    _pests_23.append(str(_p_23).strip())
                    _ai_part_23 = f" chứa hoạt chất {', '.join(_ai_23)}" if _ai_23 else ""
                    _pest_part_23 = f" (đối tượng ghi nhận trên cây hỏi: {', '.join(_pests_23[:5])})" if _pests_23 else ""
                    final_summary = [
                        f"{_sp_nm_23}{_ai_part_23}{_pest_part_23}. Trong WikiCrop hiện chưa ghi nhận số ngày thời gian cách ly (PHI) cụ thể của {_sp_nm_23}; vui lòng tuân thủ chính xác thời gian cách ly ghi trên nhãn sản phẩm.",
                        "Khi sử dụng thuốc BVTV cần tuân thủ nguyên tắc 4 đúng: (1) đúng thuốc, (2) đúng liều lượng và nồng độ, (3) đúng lúc và (4) đúng cách — chỉ sử dụng thuốc trong danh mục được phép tại Việt Nam và luân phiên hoạt chất để hạn chế kháng thuốc.",
                    ]
                # Q21: Concrete product usage query with no product-specific dosage in KG -> honest composition lead (0 unrelated pesticides!)
                elif _product_only_lead and not _reverse_diag_q:
                    final_summary = [_product_only_lead]
                # Q61: Variety + specific pest without variety-level guidance -> fall back to parent-crop guidance clearly labeled
                if (
                    focus_var_keys
                    and len(focus_var_keys) == 1
                    and focus_pest_keys
                    and not _asks_res_only
                    and hasattr(exp, "get_facts_for_entities")
                ):
                    _target_p_nm = str(focus_info["exact_pests"][0].get("ten") or "").strip()
                    _target_p_n = norm_vi_key(_target_p_nm)
                    _cur_ans_n = norm_vi_key(" ".join(final_summary))
                    if _target_p_n and _target_p_n not in _cur_ans_n:
                        _parent_ckeys = list(parent_crop_keys_ui)
                        if _parent_ckeys:
                            _p_facts_fb = _call_with_neo4j_retry(lambda: exp.get_facts_for_entities(_parent_ckeys[:2], limit=40)) or []
                            _matched_p_fb: list[str] = []
                            _matched_pf_objs_61: list[dict[str, Any]] = []
                            for _pf in _p_facts_fb:
                                if str(_pf.get("fact_type") or "") != "HuongDanDacTri":
                                    continue
                                _tp_blob = norm_vi_key(" ".join(str(x) for x in (_pf.get("target_pests") or ())) + " " + str(_pf.get("summary") or ""))
                                if _target_p_n in _tp_blob:
                                    _pf_clean, _pf_ban = _sanitize_safe_facts_for_general_query([_pf])
                                    for _pfb in (_pf_ban or ()):
                                        if _pfb and _pfb not in _suppressed_banned_mats:
                                            _suppressed_banned_mats.append(_pfb)
                                    if _pf_clean:
                                        _fmt_pf = format_fact_summary(_pf_clean[0])
                                        if _fmt_pf and _fmt_pf not in _matched_p_fb:
                                            _matched_p_fb.append(_fmt_pf)
                                            _matched_pf_objs_61.append(_pf_clean[0])
                            if _matched_p_fb:
                                _vn_61 = str(focus_info["exact_vars"][0].get("ten") or "giống này").strip()
                                _pc_nm_61 = str(_matched_pf_objs_61[0].get("subject_name") or "").strip()
                                if not _pc_nm_61:
                                    _pc_nm_61 = next(
                                        (str(e.get("ten") or "") for e in entities if str(e.get("entity_key") or "") in _parent_ckeys),
                                        "",
                                    )
                                _scope_lbl_61 = f"cây {_pc_nm_61}" if _pc_nm_61 else "cây trồng gốc"
                                final_summary = [
                                    f"Trong WikiCrop chưa có phác đồ riêng cho giống {_vn_61} đối với {_target_p_nm}. Theo hướng dẫn chung trên {_scope_lbl_61}: "
                                    + "; ".join(_matched_p_fb[:2]) + "."
                                ]
                                # Attach parent-crop fallback evidence excerpts so response citations stay 100% grounded
                                _seen_ex_61 = {str(ex.get("unit_id") or "") for ex in excerpts if ex.get("unit_id")}
                                for _pf_ev_obj in _matched_pf_objs_61[:2]:
                                    for _ev_61 in (_pf_ev_obj.get("evidence") or ())[:2]:
                                        if not isinstance(_ev_61, dict):
                                            continue
                                        _uid_61 = str(_ev_61.get("unit_id") or "").strip()
                                        if _uid_61 and _uid_61 not in _seen_ex_61:
                                            _seen_ex_61.add(_uid_61)
                                            _q_61 = str(_ev_61.get("quote") or "").strip()
                                            excerpts.append({
                                                "unit_id": _uid_61,
                                                "page_title": str(_ev_61.get("page_title") or _pc_nm_61 or "WikiCrop"),
                                                "clean_text": _q_61,
                                                "quotes": [_q_61] if _q_61 else [],
                                            })
                # Q02-Q03: Backfill missing requested specs for single-cultivar queries (skip global extrema)
                if len(focus_var_keys) == 1 and not _code_lead and ga_ctx is None:
                    _bf_facts = [
                        {
                            **f,
                            "predicate": f.get("predicate") or f.get("trait_name") or "",
                            "value": f.get("value") or (
                                f"{f.get('raw_value') or ''} {f.get('unit_raw') or ''}".strip()
                                if f.get("unit_raw") and str(f.get("unit_raw")).lower() not in str(f.get("raw_value") or "").lower()
                                else (f.get("raw_value") or f.get("summary") or "")
                            ),
                        }
                        for f in safe_facts
                    ]
                    _missing_bf = backfill_single_cultivar_missing_specs(
                        effective_query or req.query,
                        sorted(focus_var_keys),
                        _bf_facts,
                        final_summary,
                        filtered_key_specs,
                    )
                    if _missing_bf:
                        _v_disp_bf = str(focus_info["exact_vars"][0].get("ten") or "giống này").strip()
                        _clean_bf_clauses: list[str] = []
                        _seen_sp_bf = {
                            (norm_vi_key(str(sp.get("label") or "")), norm_vi_key(str(sp.get("value") or "")))
                            for sp in filtered_key_specs
                        }
                        for _bf_line in _missing_bf:
                            if ":" in _bf_line:
                                _bl, _bv = (x.strip() for x in _bf_line.split(":", 1))
                                if not _bv:
                                    continue
                                _bk = (norm_vi_key(_bl), norm_vi_key(_bv))
                                if _bk not in _seen_sp_bf:
                                    filtered_key_specs.append({"subject": _v_disp_bf, "label": _bl, "value": _bv})
                                    _seen_sp_bf.add(_bk)
                                _bl_first = _bl.split(None, 1)[0].rstrip(":,;.")
                                _bl_disp = _bl if (len(_bl_first) >= 2 and _bl_first.isupper()) else (_bl[0].lower() + _bl[1:] if len(_bl) > 1 else _bl.lower())
                                _clean_bf_clauses.append(f"{_bl_disp} {_bv.rstrip('.')}")
                            elif str(_bf_line or "").strip():
                                _clean_bf_clauses.append(str(_bf_line).strip().rstrip("."))
                        if _clean_bf_clauses:
                            final_summary.append(
                                f"Thông số bổ sung của {_v_disp_bf}: {'; '.join(_clean_bf_clauses)}."
                            )
                # Q60: Comparison of 2+ cultivars asking TGST where some lack TGST in KG -> explicit epistemic note
                if (
                    len(focus_var_keys) >= 2
                    and any(k in qn for k in ("tgst", "thời gian sinh trưởng"))
                ):
                    _v_has_tgst: dict[str, bool] = {}
                    for _ev_t in focus_info["exact_vars"]:
                        _v_nm_t = str(_ev_t.get("ten") or "").strip()
                        if not _v_nm_t:
                            continue
                        _v_nm_t_n = norm_vi_key(_v_nm_t)
                        _has_in_specs = any(
                            str(sp.get("subject") or "").strip() == _v_nm_t
                            and "thời gian sinh trưởng" in norm_vi_key(str(sp.get("label") or ""))
                            for sp in filtered_key_specs
                        )
                        _has_in_summary = any(
                            _v_nm_t_n in norm_vi_key(str(p or ""))
                            and "thời gian sinh trưởng" in norm_vi_key(str(p or ""))
                            and "chưa ghi nhận" not in norm_vi_key(str(p or ""))
                            for p in final_summary
                        )
                        _v_has_tgst[_v_nm_t] = _has_in_specs or _has_in_summary
                    _missing_tgst = [nm for nm, ok in _v_has_tgst.items() if not ok]
                    if 1 <= len(_missing_tgst) < len(_v_has_tgst):
                        _miss_to_note = [
                            nm for nm in _missing_tgst
                            if not any(
                                norm_vi_key(nm) in norm_vi_key(str(p or ""))
                                and "chưa ghi nhận" in norm_vi_key(str(p or ""))
                                for p in final_summary
                            )
                        ]
                        if _miss_to_note:
                            final_summary.append(
                                f"Lưu ý dữ liệu: trong WikiCrop hiện chưa ghi nhận chỉ số thời gian sinh trưởng của {', '.join(_miss_to_note)}."
                            )
                # Generic self-referential pesticide cleanup: drop "phòng trừ <product_name>" for any linked SanPhamVatTu
                _sp_names = [
                    str(e.get("ten") or "").strip()
                    for e in entities
                    if str(e.get("label") or "") == "SanPhamVatTu" and len(str(e.get("ten") or "").strip()) >= 4
                ]
                if _sp_names:
                    _cleaned_ps: list[str] = []
                    for p in final_summary:
                        pp = p
                        for _sn in _sp_names:
                            pp = re.sub(rf"\bphòng\s+trừ\s+{re.escape(_sn)}\b", "", pp, flags=re.IGNORECASE)
                        pp = re.sub(r"\s{2,}", " ", pp).strip()
                        if pp:
                            _cleaned_ps.append(pp)
                    final_summary = _cleaned_ps
                # Q05/Q51/Q52: Cap bloated flat dumps cleanly (never stripping legal warnings or protected caveats)
                if ga_ctx is None:
                    final_summary = _cap_bloated_summary(final_summary)
                if _fert_density_extra_line and norm_vi_key(_fert_density_extra_line) not in norm_vi_key(" ".join(final_summary)):
                    final_summary.append(_fert_density_extra_line)

        _has_synthesized_graph_answer = False
        _suppress_mh_proof = False
        if not banned_legal_q and not household_warn and not graft_reject_msg:
            # E2E Handler 3: Complete multi-vector TRUYEN_BOI + symptoms + per-vector DAC_TRI_CHO/CHUA_HOAT_CHAT control synthesis
            if (
                _is_vector_tx_q
                and not is_var_resistance_level_q
                and not query_banned
                and pest_ents_tx
                and hasattr(exp, "get_pest_transmission_info")
            ):
                _tx_keys_w2 = [str(e["entity_key"]) for e in pest_ents_tx if e.get("entity_key")]
                _tx_info_w2 = _call_with_neo4j_retry(lambda: exp.get_pest_transmission_info(_tx_keys_w2)) or {}
                _asks_sym_tx_w2 = any(
                    k in qn for k in ("triệu chứng", "trieu chung", "dấu hiệu", "dau hieu", "biểu hiện", "bieu hien")
                )
                _tx_paras, _tx_specs, _tx_edges, _tx_ents = _build_multi_vector_tx_and_control_summary(
                    effective_query or req.query,
                    pest_ents_tx,
                    _tx_info_w2,
                    exp,
                    asks_control=is_pest_ask_tx,
                    asks_symptoms=_asks_sym_tx_w2,
                    asks_secondary_hosts=is_secondary_host_q,
                    excerpts=excerpts,
                    call_retry=_call_with_neo4j_retry,
                )
                if _tx_paras:
                    final_summary = _tx_paras
                    if _tx_specs:
                        filtered_key_specs = _tx_specs
                    _seen_ek_tx = {str(e.get("entity_key") or "") for e in entities if e.get("entity_key")}
                    for _te in _tx_ents:
                        _tek = str(_te.get("entity_key") or "")
                        if _tek and _tek not in _seen_ek_tx:
                            _seen_ek_tx.add(_tek)
                            entities.append(_te)
                    _seen_rel_tx = {
                        (str(r.get("src_key") or ""), str(r.get("rel_type") or ""), str(r.get("dst_key") or ""))
                        for r in relationships
                    }
                    for _tr in _tx_edges:
                        _tsig = (str(_tr.get("src_key") or ""), str(_tr.get("rel_type") or ""), str(_tr.get("dst_key") or ""))
                        if _tsig not in _seen_rel_tx:
                            _seen_rel_tx.add(_tsig)
                            relationships.append(_tr)
                    _suppressed_banned_mats.clear()
                    banned_warns = []
                    direct_banned_warns = []
                    _suppress_mh_proof = True
                    _has_synthesized_graph_answer = True

            # E2E Handler 4: Reverse symptom-to-pest diagnosis scoped to host crop
            if (
                not _has_synthesized_graph_answer
                and _reverse_diag_q
                and symptom_members
                and symptom_members.get("linked_pests")
                and not query_banned
            ):
                _diag_pests = list(symptom_members.get("linked_pests") or ())
                _diag_pkeys = [str(lp.get("entity_key") or "").strip() for lp in _diag_pests if lp.get("entity_key")]
                _diag_pnames = list(
                    dict.fromkeys(str(lp.get("entity_name") or "").strip() for lp in _diag_pests if lp.get("entity_name"))
                )
                _sym_names_d = list(
                    dict.fromkeys(
                        str(lp.get("symptom_name") or "").strip()
                        for lp in _diag_pests
                        if str(lp.get("symptom_name") or "").strip()
                    )
                )
                if not _sym_names_d:
                    _sym_names_d = list(
                        dict.fromkeys(
                            str(sx.get("symptom_name") or "").strip()
                            for sx in (symptom_members.get("symptoms") or ())
                            if sx.get("symptom_name")
                        )
                    )
                _sym_disp_d = ", ".join(_sym_names_d[:2]) if _sym_names_d else "Triệu chứng trên cây"
                _host_disp_d = next(
                    (
                        str(e.get("ten") or "").strip()
                        for e in entities
                        if str(e.get("entity_key") or "") in set(inv_crop_filter_keys) and e.get("ten")
                    ),
                    "",
                )
                if not _host_disp_d:
                    _host_disp_d = next(
                        (str(hc).strip() for lp in _diag_pests for hc in (lp.get("host_crops") or ()) if str(hc).strip()),
                        "cây trồng",
                    )
                _diag_paras: list[str] = [
                    f"{_sym_disp_d} trên {_host_disp_d} là triệu chứng của: {', '.join(_diag_pnames)}."
                ]
                _diag_specs: list[dict[str, str]] = [
                    {"subject": _host_disp_d, "label": _sym_disp_d, "value": ", ".join(_diag_pnames)}
                ]
                _diag_prods: list[str] = []
                _diag_prods_by_ai: dict[str, list[str]] = {}
                _diag_ais: list[str] = []
                _seen_dprod: set[str] = set()
                _seen_dai: set[str] = set()
                _diag_prod_pairs: list[str] = []

                _diag_host_facts = list(safe_facts)
                if hasattr(exp, "get_facts_for_entities") and inv_crop_filter_keys:
                    _fetched_cf = _call_with_neo4j_retry(
                        lambda: exp.get_facts_for_entities(inv_crop_filter_keys, limit=80)
                    ) or []
                    _seen_fids_d = {str(f.get("fact_id") or "") for f in _diag_host_facts if f.get("fact_id")}
                    for _fcf in _fetched_cf:
                        _fid_c = str(_fcf.get("fact_id") or "")
                        if not _fid_c or _fid_c not in _seen_fids_d:
                            _diag_host_facts.append(_fcf)
                _diag_pnorm_set = {norm_vi_key(pn) for pn in _diag_pnames if pn}
                for _df in _diag_host_facts:
                    if str(_df.get("fact_type") or "") != "HuongDanDacTri" or _df.get("source_quarantined"):
                        continue
                    _df_tps = [norm_vi_key(str(x)) for x in (_df.get("target_pests") or ()) if str(x).strip()]
                    _df_sum = norm_vi_key(str(_df.get("summary") or ""))
                    if not any(dp in tp or tp in dp for dp in _diag_pnorm_set for tp in _df_tps) and not any(
                        dp in _df_sum for dp in _diag_pnorm_set
                    ):
                        continue
                    for _am_f in (_df.get("active_ingredient_names") or ()):
                        _ams = str(_am_f or "").strip()
                        if _ams and not detect_banned_bvtv_materials(materials=[_ams]) and norm_vi_key(_ams) not in _seen_dai:
                            _seen_dai.add(norm_vi_key(_ams))
                            _diag_ais.append(_ams)
                    _df_ai_norms = {
                        norm_vi_key(str(_am_f))
                        for _am_f in (_df.get("active_ingredient_names") or ())
                        if str(_am_f or "").strip()
                    }
                    for _pm_f in (*(_df.get("product_names") or ()), *(_df.get("materials") or ())):
                        _pms = str(_pm_f or "").strip()
                        _pms_norm = norm_vi_key(_pms)
                        _pms_dedup = re.sub(r"\s+", "", _pms_norm)
                        if (
                            _pms
                            and not detect_banned_bvtv_materials(materials=[_pms])
                            and _pms_norm not in _seen_dai
                            and _pms_norm not in _df_ai_norms
                            and _pms_dedup not in _seen_dprod
                        ):
                            _seen_dprod.add(_pms_dedup)
                            _diag_prods.append(_pms)

                if _diag_pkeys and hasattr(exp, "get_direct_typed_edges"):
                    _dac_edges_d = _call_with_neo4j_retry(
                        lambda: exp.get_direct_typed_edges(_diag_pkeys, ["DAC_TRI_CHO"], limit=30)
                    ) or []
                    _diag_pkey_set = set(_diag_pkeys)
                    _prod_pairs_raw: list[tuple[str, str]] = []
                    _seen_pk_d: set[str] = set()
                    for _de in _dac_edges_d:
                        if str(_de.get("rel_type") or "") != "DAC_TRI_CHO":
                            continue
                        _sk_d = str(_de.get("src_key") or "").strip()
                        _dk_d = str(_de.get("dst_key") or "").strip()
                        _sn_d = str(_de.get("src_name") or "").strip()
                        if not _sk_d or not _sn_d or _dk_d not in _diag_pkey_set or _sk_d == _dk_d:
                            continue
                        if detect_banned_bvtv_materials(materials=[_sn_d]):
                            continue
                        _sl_d = set(_de.get("src_labels") or [])
                        if "SanPhamVatTu" in _sl_d or _sk_d.startswith("sanphamvattu:"):
                            if _sk_d not in _seen_pk_d:
                                _seen_pk_d.add(_sk_d)
                                _prod_pairs_raw.append((_sk_d, _sn_d))
                        elif (
                            ("HoatChatDuongChat" in _sl_d or _sk_d.startswith("hoatchatduongchat:"))
                            and norm_vi_key(_sn_d) not in _seen_dai
                        ):
                            _seen_dai.add(norm_vi_key(_sn_d))
                            _diag_ais.append(_sn_d)
                    if _prod_pairs_raw and hasattr(exp, "get_material_active_ingredients"):
                        _pkeys_d = [pk for pk, _ in _prod_pairs_raw]
                        _mrows_d: list[dict[str, Any]] = []
                        for _i_d in range(0, len(_pkeys_d), 12):
                            _batch_d = _pkeys_d[_i_d : _i_d + 12]
                            _mrows_d.extend(_call_with_neo4j_retry(lambda _b=_batch_d: exp.get_material_active_ingredients(_b)) or ())
                        _ai_map_d = {str(m.get("material_key") or ""): m for m in _mrows_d if isinstance(m, dict)}
                        for _pk_d, _pn_d in _prod_pairs_raw:
                            _mr_d = _ai_map_d.get(_pk_d) or {}
                            _ais_d = [str(a).strip() for a in (_mr_d.get("active_ingredients") or ()) if str(a).strip()]
                            if _ais_d and detect_banned_bvtv_materials(materials=_ais_d):
                                continue
                            _pn_norm = norm_vi_key(_pn_d)
                            _pn_dedup = re.sub(r"\s+", "", _pn_norm)
                            if _pn_norm not in _seen_dai and _pn_dedup not in _seen_dprod:
                                _seen_dprod.add(_pn_dedup)
                                _diag_prods.append(_pn_d)
                            _safe_ais_d = [a for a in _ais_d if not detect_banned_bvtv_materials(materials=[a])]
                            if _safe_ais_d:
                                _diag_prod_pairs.append(f"{_pn_d} ({', '.join(_safe_ais_d)})")
                                for _a_d in _safe_ais_d:
                                    if norm_vi_key(_a_d) not in _seen_dai:
                                        _seen_dai.add(norm_vi_key(_a_d))
                                        _diag_ais.append(_a_d)
                                    _diag_prods_by_ai.setdefault(_a_d, []).append(_pn_d)
                    else:
                        for _pk_d, _pn_d in _prod_pairs_raw:
                            _pn_norm = norm_vi_key(_pn_d)
                            _pn_dedup = re.sub(r"\s+", "", _pn_norm)
                            if _pn_norm not in _seen_dai and _pn_dedup not in _seen_dprod:
                                _seen_dprod.add(_pn_dedup)
                                _diag_prods.append(_pn_d)

                _diag_prods = [
                    _dp for _dp in _diag_prods
                    if norm_vi_key(_dp) not in _seen_dai
                    and re.sub(r"\s+", "", norm_vi_key(_dp)) not in {re.sub(r"\s+", "", _ak) for _ak in _seen_dai}
                ]
                # Deduplicate formulation alias spellings (e.g. "Rholam super 50 WSG" vs canonical "Rholam super 50SG").
                _alias_to_canon_d: dict[str, str] = {}
                if _local_idx_live is not None:
                    for _ent_al in getattr(_local_idx_live, "entities", ()) or ():
                        if str(_ent_al.get("sub_label") or _ent_al.get("label") or "") != "SanPhamVatTu":
                            continue
                        _c_nm = str(_ent_al.get("ten") or "").strip()
                        if not _c_nm:
                            continue
                        for _al_v in (_c_nm, *(_ent_al.get("aliases") or ()), *(_ent_al.get("cach_goi") or ())):
                            _al_k = re.sub(r"\s+", "", norm_vi_key(str(_al_v or "")))
                            if _al_k:
                                _alias_to_canon_d.setdefault(_al_k, _c_nm)
                _dedup_diag_prods: list[str] = []
                _seen_dp_canon: set[str] = set()
                for _dp in _diag_prods:
                    _dp_k = re.sub(r"\s+", "", norm_vi_key(_dp))
                    _dp_c = _alias_to_canon_d.get(_dp_k, re.sub(r"(\d)\s+([A-Z]{1,4})\b", r"\1\2", _dp))
                    _dp_ck = re.sub(r"\s+", "", norm_vi_key(_dp_c))
                    if _dp_ck and _dp_ck not in _seen_dp_canon:
                        _seen_dp_canon.add(_dp_ck)
                        _dedup_diag_prods.append(_dp_c)
                _diag_prods = _dedup_diag_prods
                if _diag_prods:
                    _diag_paras.append(
                        f"Thuốc thương mại ghi nhận đặc trị {', '.join(_diag_pnames)}: {', '.join(_diag_prods[:10])}."
                    )
                    _diag_specs.append({
                        "subject": ", ".join(_diag_pnames),
                        "label": "Thuốc thương mại đặc trị",
                        "value": ", ".join(_diag_prods[:10]),
                    })
                if _diag_prod_pairs or _diag_ais:
                    _pair_blob_n = norm_vi_key(" ".join(_diag_prod_pairs))
                    _extra_ais_d = [a for a in _diag_ais if norm_vi_key(a) not in _pair_blob_n]
                    _act_disp_list = [*_diag_prod_pairs, *_extra_ais_d]
                    _diag_paras.append(
                        f"Hoạt chất tương ứng ghi nhận trong WikiCrop: {'; '.join(_act_disp_list[:10])}."
                    )
                    _diag_specs.append({
                        "subject": ", ".join(_diag_pnames),
                        "label": "Hoạt chất",
                        "value": "; ".join(_act_disp_list[:10]),
                    })
                for _ma_p in _mat_active_paras:
                    if _ma_p not in _diag_paras:
                        _diag_paras.append(_ma_p)
                for _ma_s in _mat_active_specs:
                    if _ma_s not in _diag_specs:
                        _diag_specs.append(_ma_s)
                # Ensure diagnosed pest keys replace mistagged symptom/generic pest keys in focus_keys and attach evidence excerpts.
                if _diag_pkeys:
                    _seen_ek_dg = {str(e.get("entity_key") or "") for e in entities if e.get("entity_key")}
                    for _lp_d in _diag_pests:
                        _lpk_d = str(_lp_d.get("entity_key") or "").strip()
                        if _lpk_d and _lpk_d not in _seen_ek_dg:
                            _seen_ek_dg.add(_lpk_d)
                            entities.append({
                                "entity_key": _lpk_d,
                                "label": "SauBenh",
                                "ten": str(_lp_d.get("entity_name") or _lpk_d),
                                "cach_goi": [],
                            })
                    primary_focus_keys = {
                        k for k in primary_focus_keys
                        if k not in {"saubenh:sau", "saubenh:benh", "saubenh:xi_mu"} and not k.startswith("trieuchung:")
                    } | set(_diag_pkeys)
                _seen_ex_dg = {str(ex.get("unit_id") or "") for ex in excerpts if ex.get("unit_id")}
                for _df_ev_src in _diag_host_facts:
                    if str(_df_ev_src.get("fact_type") or "") != "HuongDanDacTri" or _df_ev_src.get("source_quarantined"):
                        continue
                    _df_tp_n = norm_vi_key(" ".join(str(x) for x in (_df_ev_src.get("target_pests") or ())) + " " + str(_df_ev_src.get("summary") or ""))
                    if not any(dp in _df_tp_n for dp in _diag_pnorm_set):
                        continue
                    for _ev_dg in (_df_ev_src.get("evidence") or ())[:2]:
                        if not isinstance(_ev_dg, dict):
                            continue
                        _uid_dg = str(_ev_dg.get("unit_id") or "").strip()
                        if _uid_dg and _uid_dg not in _seen_ex_dg:
                            _seen_ex_dg.add(_uid_dg)
                            _q_dg = str(_ev_dg.get("quote") or _df_ev_src.get("summary") or "").strip()
                            excerpts.append({
                                "unit_id": _uid_dg,
                                "page_title": str(_ev_dg.get("page_title") or _host_disp_d or "WikiCrop"),
                                "clean_text": _q_dg,
                                "quotes": [_q_dg] if _q_dg else [],
                            })
                final_summary = _diag_paras
                filtered_key_specs = _diag_specs
                _suppressed_banned_mats.clear()
                banned_warns = []
                direct_banned_warns = []
                _suppress_mh_proof = True
                _has_synthesized_graph_answer = True

            # E2E Handler 5A: Rootstock (LAM_GOC_GHEP_CHO) x Resistance intersection
            _asks_rootstock_w2 = any(
                k in qn for k in ("gốc ghép", "goc ghep", "làm gốc ghép", "lam goc ghep")
            )
            if not _has_synthesized_graph_answer and _asks_rootstock_w2:
                _rs_target_ents = list(focus_info.get("exact_vars") or ()) or list(focus_info.get("exact_crops") or ())
                _q_rs_folded = fold_text(effective_query or req.query)
                _raw_rs_pests = list(focus_info.get("exact_pests") or ()) or [
                    e for e in entities if str(e.get("label") or "") == "SauBenh" and e.get("entity_key")
                ]
                _explicit_rs_pests = [
                    e for e in _raw_rs_pests
                    if any(
                        (sf_f := fold_text(str(sf or "")))
                        and len(sf_f) >= 3
                        and re.search(rf"(?<!\w){re.escape(sf_f)}(?!\w)", _q_rs_folded)
                        for sf in [e.get("ten"), *(e.get("cach_goi") or ())]
                    )
                ]
                _rs_pest_ents = _explicit_rs_pests or _raw_rs_pests
                _rs_paras, _rs_specs, _rs_edges, _rs_ents = _build_rootstock_resistance_summary(
                    _rs_target_ents,
                    _rs_pest_ents,
                    exp,
                    _call_with_neo4j_retry,
                    req.query,
                )
                if not _rs_paras and focus_info.get("exact_vars") and focus_info.get("exact_crops"):
                    _rs_paras, _rs_specs, _rs_edges, _rs_ents = _build_rootstock_resistance_summary(
                        list(focus_info["exact_crops"]),
                        _rs_pest_ents,
                        exp,
                        _call_with_neo4j_retry,
                        req.query,
                    )
                if _rs_paras:
                    final_summary = _rs_paras
                    if _rs_specs:
                        filtered_key_specs = _rs_specs
                    _seen_ek_rs = {str(e.get("entity_key") or "") for e in entities if e.get("entity_key")}
                    for _re_i in _rs_ents:
                        _rek = str(_re_i.get("entity_key") or "")
                        if _rek and _rek not in _seen_ek_rs:
                            _seen_ek_rs.add(_rek)
                            entities.append(_re_i)
                    _seen_rel_rs = {
                        (str(r.get("src_key") or ""), str(r.get("rel_type") or ""), str(r.get("dst_key") or ""))
                        for r in relationships
                    }
                    for _rr_i in _rs_edges:
                        _rsig = (str(_rr_i.get("src_key") or ""), str(_rr_i.get("rel_type") or ""), str(_rr_i.get("dst_key") or ""))
                        if _rsig not in _seen_rel_rs:
                            _seen_rel_rs.add(_rsig)
                            relationships.append(_rr_i)
                    _suppressed_banned_mats.clear()
                    banned_warns = []
                    direct_banned_warns = []
                    _suppress_mh_proof = True
                    _has_synthesized_graph_answer = True

            # E2E Handler 5B: 2-hop Common Ancestor Pedigree (CO_NGUON_GOC_TU)
            _asks_shared_pedigree_w2 = (
                len(focus_var_keys) >= 2
                and any(
                    k in qn
                    for k in (
                        "chung nguồn gốc",
                        "cùng nguồn gốc",
                        "giống gốc",
                        "nguồn gốc chung",
                        "chung nguon goc",
                        "cung nguon goc",
                        "giong goc",
                        "nguon goc chung",
                    )
                )
            )
            if not _has_synthesized_graph_answer and _asks_shared_pedigree_w2:
                _ped_paras, _ped_specs, _ped_edges, _ped_ents = _build_common_ancestor_pedigree_summary(
                    list(focus_info.get("exact_vars") or ()),
                    exp,
                    _call_with_neo4j_retry,
                )
                if _ped_paras:
                    final_summary = _ped_paras
                    if _ped_specs:
                        filtered_key_specs = _ped_specs
                    _seen_ek_pd = {str(e.get("entity_key") or "") for e in entities if e.get("entity_key")}
                    for _pe_i in _ped_ents:
                        _pek = str(_pe_i.get("entity_key") or "")
                        if _pek and _pek not in _seen_ek_pd:
                            _seen_ek_pd.add(_pek)
                            entities.append(_pe_i)
                    _seen_rel_pd = {
                        (str(r.get("src_key") or ""), str(r.get("rel_type") or ""), str(r.get("dst_key") or ""))
                        for r in relationships
                    }
                    for _pr_i in _ped_edges:
                        _psig = (str(_pr_i.get("src_key") or ""), str(_pr_i.get("rel_type") or ""), str(_pr_i.get("dst_key") or ""))
                        if _psig not in _seen_rel_pd:
                            _seen_rel_pd.add(_psig)
                            relationships.append(_pr_i)
                    _suppressed_banned_mats.clear()
                    banned_warns = []
                    direct_banned_warns = []
                    _suppress_mh_proof = True
                    _has_synthesized_graph_answer = True

            # E2E Handler 5C: Grounded sentence-level soil-amendment synthesis (vôi/CaO/dolomite/phân hữu cơ/phân lân)
            if not _has_synthesized_graph_answer and _is_soil_mat_only_q:
                _sa_res = build_soil_amendment_answer(
                    effective_query or req.query,
                    entities=list(focus_info.get("exact_mats") or ()) or entities,
                    facts=safe_facts,
                    text_units=safe_units,
                    local_index=_local_idx_live,
                )
                if _sa_res and _sa_res.get("summary_paragraphs"):
                    final_summary = list(_sa_res["summary_paragraphs"])
                    filtered_key_specs = list(_sa_res.get("key_specs") or [])
                    if _sa_res.get("source_units"):
                        excerpts = list(_sa_res["source_units"])
                    _suppressed_banned_mats.clear()
                    banned_warns = []
                    direct_banned_warns = []
                    _suppress_mh_proof = True
                    _has_synthesized_graph_answer = True

            # Suppress MultiHopPathEngine epistemic boilerplate on direct 1-hop pairwise cross-crop answers (e.g. windbreak)
            if (
                not _has_synthesized_graph_answer
                and _pairwise_relation_ask
                and final_summary
                and any(
                    str(r.get("rel_type") or "") in {
                        "HO_TRO_CHAN_GIO", "LUAN_CANH_VOI", "XEN_CANH_VOI",
                        "LAM_GOC_GHEP_CHO", "DOI_CHUNG_VOI", "KE_NHIEM", "THAY_THE_CHO",
                    }
                    and str(r.get("src_key") or "") in _pairwise_plant_keys
                    and str(r.get("dst_key") or "") in _pairwise_plant_keys
                    for r in relationships
                )
            ):
                _suppress_mh_proof = True
                _has_synthesized_graph_answer = True

            # Re-sync final_answer_text with enriched final_summary
            if final_summary:
                final_answer_text = " ".join(final_summary)
                if _has_synthesized_graph_answer:
                    final_answer_points = list(final_summary)
            # Q05/Q07 fix: compute BVTV suppression warning (appended verbatim AFTER orchestrator polish)
            _is_pest_or_mat_q = (
                not safe_facts
                or bool(wants_pest_fb)
                or bool({"pesticide_treatment", "pest_damage"} & q_intents_live)
                or bool(focus_mat_keys)
            )
            _has_legal_hd = any(
                str(f_ok.get("fact_type") or "") == "HuongDanDacTri"
                and not f_ok.get("source_quarantined")
                for f_ok in safe_facts
            )
            _rendered_low_supp = norm_vi_key(" ".join(str(p or "") for p in final_summary))
            _supp_still_mentioned = any(
                (
                    len(_bm_base := norm_vi_key(re.sub(r"\s*\(.*?\)\s*", "", str(bm_s or "")).strip())) >= 3
                    and re.search(rf"(?<!\w){re.escape(_bm_base)}(?!\w)", _rendered_low_supp)
                )
                for bm_s in _suppressed_banned_mats
            )
            if (
                _suppressed_banned_mats
                and not query_banned
                and _is_pest_or_mat_q
                and not _product_only_lead
                and not rec_mode_active
                and not _cc_replace
                and not (_is_sym_only_q and not focus_mat_keys)
                and (not _has_legal_hd or _supp_still_mentioned)
            ):
                _supp_warn = format_banned_bvtv_warning({
                    "regulatory_status": "banned_or_withdrawn_vn",
                    "banned_materials": _suppressed_banned_mats[:6],
                }) or ""

        # Ensure cross-crop relation partners (xen canh / luân canh / chắn gió) are present in entities & relationships (T5-07).
        if (
            is_relational_cross_q
            and _local_idx_live is not None
            and primary_focus_keys
        ):
            _cross_rtypes = {"XEN_CANH_VOI", "LUAN_CANH_VOI", "HO_TRO_CHAN_GIO"}
            _seen_ek_xc = {str(e.get("entity_key") or "") for e in entities if e.get("entity_key")}
            _seen_rel_xc = {
                (str(r.get("src_key") or ""), str(r.get("rel_type") or ""), str(r.get("dst_key") or ""))
                for r in relationships
            }
            _ebk_xc = getattr(_local_idx_live, "_entity_by_key", None) or {}
            for _pfk_xc in list(primary_focus_keys):
                for _rx in (getattr(_local_idx_live, "rels_by_key", None) or {}).get(_pfk_xc, ()):
                    _rt_x = str(_rx.get("rel_type") or "")
                    if _rt_x not in _cross_rtypes:
                        continue
                    _sk_x = str(_rx.get("src_key") or "")
                    _dk_x = str(_rx.get("dst_key") or "")
                    _sig_x = (_sk_x, _rt_x, _dk_x)
                    if _sig_x not in _seen_rel_xc:
                        _seen_rel_xc.add(_sig_x)
                        relationships.append(dict(_rx))
                    for _pk_x in (_sk_x, _dk_x):
                        if _pk_x and _pk_x not in _seen_ek_xc and _pk_x in _ebk_xc:
                            _ent_x = _ebk_xc[_pk_x]
                            _seen_ek_xc.add(_pk_x)
                            entities.append({
                                "entity_key": _pk_x,
                                "label": str(_ent_x.get("sub_label") or _ent_x.get("label") or "CayTrong"),
                                "ten": str(_ent_x.get("ten") or _pk_x),
                                "cach_goi": list(_ent_x.get("aliases") or _ent_x.get("cach_goi") or ()),
                                "has_dedicated_page": bool(_ent_x.get("has_dedicated_page")),
                                "dedicated_page_id": _ent_x.get("dedicated_page_id"),
                                "fact_count": _ent_x.get("fact_count"),
                                "degree": _ent_x.get("degree"),
                                "coverage_status": _ent_x.get("coverage_status") or "",
                            })

        # Hook 3: Run V711AIOrchestrator (analyze_and_plan + Stage 3 chunk processor + block-level polish_final_summary) AFTER Wave 2
        req_ents = [str(e.get("ten") or "") for e in entities if e.get("ten")]
        _fmt_is_closed_scope = bool(
            formatted_web.get("taxonomy_only") or formatted_web.get("cross_rel_only")
        )
        _skip_polish = bool(
            ga_ctx is not None
            or banned_legal_q
            or household_warn
            or graft_reject_msg
            or bool(crop_varieties_overview)
            or bool(crop_groups)
            or _has_synthesized_graph_answer
            or _strict_num_handled
            or _fmt_is_closed_scope
        )
        _decomposer_used_slm = False
        _chunk_used_slm = False
        _mh_cues = (
            "do côn trùng nào truyền",
            "do rầy nào truyền",
            "truyền bởi",
            "mối liên hệ canh tác",
            "làm gốc ghép",
        )
        _q_mh_low = (effective_query or req.query).lower()
        _is_mh_cue_query = any(cue in _q_mh_low for cue in _mh_cues)

        def _adapt_mh_index(raw_idx: Any) -> Any:
            if raw_idx is None:
                return None
            if hasattr(raw_idx, "nodes") and hasattr(raw_idx, "edges"):
                return raw_idx
            cached_ad = getattr(raw_idx, "_v711_mh_adapter", None)
            if cached_ad is not None:
                return cached_ad
            raw_ents = getattr(raw_idx, "entities", None)
            raw_rels = getattr(raw_idx, "relationships", None)
            if raw_ents is None or raw_rels is None:
                return None
            allowed_mh_rels = {
                "TRUYEN_BOI",
                "LAM_GOC_GHEP_CHO",
                "DAC_TRI_CHO",
                "CHUA_HOAT_CHAT",
                "CO_KY_CHU_PHU",
                "CO_NGUON_GOC_TU",
                "LUAN_CANH_VOI",
                "XEN_CANH_VOI",
                "HO_TRO_CHAN_GIO",
                "THUOC_PHAN_LOAI",
                "BAO_GOM",
            }
            ent_map = {
                str(e.get("entity_key") or ""): e
                for e in raw_ents
                if isinstance(e, dict) and e.get("entity_key")
            }
            edges_mh = [
                {
                    "src": str(r.get("src_key") or ""),
                    "dst": str(r.get("dst_key") or ""),
                    "rel": str(r.get("rel_type") or ""),
                    "properties": dict(r.get("properties") or {}) if isinstance(r.get("properties"), dict) else {
                        k: v for k, v in r.items() if k in {"source_id", "unit_id", "quote", "inferred_page_context", "source_quarantined"}
                    },
                }
                for r in raw_rels
                if isinstance(r, dict)
                and not r.get("source_quarantined")
                and r.get("src_key")
                and r.get("dst_key")
                and r.get("rel_type") in allowed_mh_rels
            ]
            used_keys = {ed["src"] for ed in edges_mh} | {ed["dst"] for ed in edges_mh}
            nodes_mh: dict[str, dict[str, Any]] = {}
            for ek_mh in used_keys:
                ent_mh = ent_map.get(ek_mh) or {}
                lbl_mh = str(ent_mh.get("sub_label") or ent_mh.get("label") or "").strip()
                ten_mh = str(ent_mh.get("ten") or ek_mh).strip()
                nodes_mh[ek_mh] = {
                    "entity_key": ek_mh,
                    "ten": ten_mh,
                    "name_vi": ten_mh,
                    "labels": [lbl_mh] if lbl_mh else [],
                    "active_ingredient_names": [ten_mh] if lbl_mh == "HoatChatDuongChat" else [],
                    "product_names": [ten_mh] if lbl_mh == "SanPhamVatTu" else [],
                }

            class _LocalMultiHopIndexAdapter:
                def __init__(self, n: dict[str, dict[str, Any]], e: list[dict[str, Any]]) -> None:
                    self.nodes = n
                    self.edges = e

            adapter_obj = _LocalMultiHopIndexAdapter(nodes_mh, edges_mh)
            try:
                raw_idx._v711_mh_adapter = adapter_obj
            except (AttributeError, TypeError):
                pass
            return adapter_obj

        def _resolve_mh_index(*, allow_lazy: bool) -> Any:
            state_eng = getattr(app.state, "engine", None)
            raw_i = (
                getattr(state_eng, "index", None)
                or getattr(eng, "index", None)
                or getattr(state_eng, "local_index", None)
                or getattr(eng, "local_index", None)
            )
            if raw_i is None and allow_lazy:
                raw_i = getattr(app.state, "_v711_graph_index", None)
                if raw_i is None and _allow_disk_index_fallback:
                    try:
                        from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex

                        idx_dir = settings.data_dir / "graphrag_index_v60"
                        if (idx_dir / "manifest.json").is_file():
                            raw_i = (
                                LocalGraphRAGIndex.load(idx_dir)
                                if hasattr(LocalGraphRAGIndex, "load")
                                else LocalGraphRAGIndex(idx_dir)
                            )
                            app.state._v711_graph_index = raw_i
                    except (OSError, RuntimeError, ValueError, TypeError, AttributeError, KeyError, ImportError):
                        raw_i = None
            return _adapt_mh_index(raw_i)

        orch_res = None
        _g_idx = None
        if not _skip_polish:
            try:
                _g_idx = _resolve_mh_index(allow_lazy=_is_mh_cue_query)
                orch_res = v711_orch.analyze_and_plan(
                    effective_query,
                    entities,
                    use_ai=use_ai,
                    graph_index=_g_idx,
                    cancel_event=_cancel_ev,
                )
                query_plan = dict(orch_res.query_plan or {})
                if _g_idx is None and query_plan.get("query_type") == "MULTIHOP_CHAIN":
                    _g_idx = _resolve_mh_index(allow_lazy=True)
                    if _g_idx is not None:
                        orch_res = v711_orch.analyze_and_plan(
                            effective_query,
                            entities,
                            use_ai=use_ai,
                            graph_index=_g_idx,
                            cancel_event=_cancel_ev,
                        )
                        query_plan = dict(orch_res.query_plan or {})
                _has_truyen_boi_claim = any(
                    isinstance(_c, dict) and str(_c.get("relation") or "") == "TRUYEN_BOI"
                    for _s in (getattr(orch_res, "multihop_packet", None).sections if getattr(orch_res, "multihop_packet", None) else ())
                    if isinstance(_s, dict)
                    for _c in (_s.get("claims") or ())
                )
                _has_generic_vector_bridge = any(
                    str(e.get("entity_key") or "") in {"saubenh:con_trung", "saubenh:ray", "saubenh:sau_benh"}
                    for e in entities
                )
                _needs_tx_chain = any(
                    k in _q_mh_low for k in ("do côn trùng nào truyền", "do rầy nào truyền", "truyền bởi")
                ) and (not _has_truyen_boi_claim or _has_generic_vector_bridge)
                if (
                    (_is_mh_cue_query or query_plan.get("query_type") == "MULTIHOP_CHAIN")
                    and _g_idx is not None
                    and (not (orch_res.multihop_paths or []) or _needs_tx_chain)
                ):
                    _mh_pest_ents = [
                        e for e in entities
                        if str(e.get("label") or "") == "SauBenh"
                        and str(e.get("entity_key") or "") not in {"saubenh:con_trung", "saubenh:ray", "saubenh:sau_benh"}
                    ]
                    if _mh_pest_ents:
                        orch_res_pest = v711_orch.analyze_and_plan(
                            effective_query,
                            _mh_pest_ents[:1],
                            use_ai=use_ai,
                            graph_index=_g_idx,
                        )
                        if orch_res_pest.multihop_paths:
                            orch_res = orch_res_pest
                            if not query_plan:
                                query_plan = dict(orch_res.query_plan or {})
                multihop_paths = list(orch_res.multihop_paths or [])
                _decomposer_used_slm = bool((orch_res.telemetry or {}).get("decomposer_used_slm", False))
            except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, OSError):
                orch_res = None
                query_plan = {}
                multihop_paths = []
                _decomposer_used_slm = False
        else:
            query_plan = {}
            multihop_paths = []

        # Build concise non-duplicate MultiHopPathEngine proof sentences & epistemic notes
        _mh_proof_lines: list[str] = []
        _mh_epistemic_lines: list[str] = []
        _mh_banned_mats: list[str] = []
        _is_mh_active = bool(_is_mh_cue_query or query_plan.get("query_type") == "MULTIHOP_CHAIN")
        if _is_mh_active and not _skip_polish:
            _node_name_map: dict[str, str] = {}
            if _g_idx is not None and isinstance(getattr(_g_idx, "nodes", None), dict):
                for _nk, _nd in _g_idx.nodes.items():
                    if isinstance(_nd, dict):
                        _nm = str(_nd.get("ten") or _nd.get("name_vi") or _nd.get("label") or _nk).strip()
                        if _nm:
                            _node_name_map[str(_nk)] = _nm
            for _e_m in entities:
                _ek_m = str(_e_m.get("entity_key") or "").strip()
                _en_m = str(_e_m.get("ten") or "").strip()
                if _ek_m and _en_m:
                    _node_name_map.setdefault(_ek_m, _en_m)
            for _r_m in relationships:
                for _k_f, _n_f in (("src_key", "src_name"), ("dst_key", "dst_name")):
                    _rk_m = str(_r_m.get(_k_f) or "").strip()
                    _rn_m = str(_r_m.get(_n_f) or "").strip()
                    if _rk_m and _rn_m:
                        _node_name_map.setdefault(_rk_m, _rn_m)

            _grounded_blob_n = norm_vi_key(
                " ".join(
                    [
                        *(str(r.get("src_name") or "") + " " + str(r.get("dst_name") or "") for r in relationships),
                        *(str(f.get("summary") or "") + " " + str(f.get("subject_name") or "") for f in safe_facts),
                    ]
                )
            )

            def _node_disp(nid: str) -> str:
                return _node_name_map.get(str(nid), str(nid))

            def _render_mh_claim(claim: dict[str, Any]) -> str:
                rel_c = str(claim.get("relation") or "").strip()
                src_id = str(claim.get("startNode") or "").strip()
                dst_id = str(claim.get("endNode") or "").strip()
                src_d = _node_disp(src_id)
                dst_d = _node_disp(dst_id)
                raw_vi = str(claim.get("text_vi") or "").strip()
                if rel_c == "TRUYEN_BOI":
                    if "là môi giới" in raw_vi:
                        return f"{src_d} là môi giới truyền bệnh cho {dst_d}"
                    return f"{src_d} truyền bởi môi giới {dst_d}"
                if rel_c == "LAM_GOC_GHEP_CHO":
                    if "được ghép" in raw_vi:
                        return f"{src_d} được ghép trên gốc ghép {dst_d}"
                    return f"{src_d} làm gốc ghép cho {dst_d}"
                if rel_c == "DAC_TRI_CHO":
                    if "có vật tư/hoạt chất đặc trị" in raw_vi:
                        return f"{src_d} có vật tư/hoạt chất đặc trị là {dst_d}"
                    return f"{src_d} đặc trị cho {dst_d}"
                if rel_c == "CHUA_HOAT_CHAT":
                    if "là hoạt chất trong" in raw_vi:
                        return f"{src_d} là hoạt chất trong {dst_d}"
                    return f"{src_d} chứa hoạt chất {dst_d}"
                if raw_vi:
                    rendered_c = raw_vi
                    if src_id and src_d != src_id:
                        rendered_c = rendered_c.replace(src_id, src_d)
                    if dst_id and dst_d != dst_id:
                        rendered_c = rendered_c.replace(dst_id, dst_d)
                    return rendered_c
                return f"{src_d} ({rel_c}) {dst_d}" if (src_d and dst_d) else ""

            # Direct 1-hop LAM_GOC_GHEP_CHO / TRUYEN_BOI bridge between asked entities (find_bridge_paths has min_hops=2)
            _asked_ek_set = {str(e.get("entity_key") or "") for e in entities if e.get("entity_key")}
            if len(_asked_ek_set) >= 2 and _g_idx is not None:
                for _ed in getattr(_g_idx, "edges", ()) or ():
                    if (
                        str(_ed.get("rel") or "") in {"LAM_GOC_GHEP_CHO", "TRUYEN_BOI"}
                        and str(_ed.get("src") or "") in _asked_ek_set
                        and str(_ed.get("dst") or "") in _asked_ek_set
                    ):
                        _direct_s = _render_mh_claim({
                            "startNode": _ed.get("src"),
                            "endNode": _ed.get("dst"),
                            "relation": _ed.get("rel"),
                            "text_vi": "",
                        })
                        if _direct_s and not _direct_s.endswith("."):
                            _direct_s += "."
                        if _direct_s and _direct_s not in _mh_proof_lines:
                            _mh_proof_lines.append(_direct_s)

            _mh_pkt = getattr(orch_res, "multihop_packet", None) if orch_res is not None else None
            if _mh_pkt is not None:
                _asks_chem_or_control = any(
                    k in norm_vi_key(effective_query or req.query)
                    for k in ("thuốc", "hoạt chất", "đặc trị", "phòng trừ", "phòng trị", "trị ", "diệt ", "cấm", "phun ")
                )
                _proof_rels_prio = {"TRUYEN_BOI", "LAM_GOC_GHEP_CHO", "DAC_TRI_CHO", "CHUA_HOAT_CHAT"}
                _sec_candidates: list[tuple[int, dict[str, Any]]] = []
                _nodes_meta = getattr(_g_idx, "nodes", {}) if _g_idx is not None else {}
                for _sec in _mh_pkt.sections or ():
                    if not isinstance(_sec, dict):
                        continue
                    _claims = _sec.get("claims") or []
                    if not _claims:
                        continue
                    _rels_in_sec = {str(c.get("relation") or "") for c in _claims if isinstance(c, dict)}
                    if not _asks_chem_or_control and (_rels_in_sec & {"CHUA_HOAT_CHAT", "DAC_TRI_CHO"}):
                        continue
                    _prio_hits = len(_rels_in_sec & _proof_rels_prio)
                    if _prio_hits == 0 and not (_rels_in_sec & {"THUOC_PHAN_LOAI", "BAO_GOM", "LUAN_CANH_VOI", "XEN_CANH_VOI"}):
                        continue
                    # Check if any node in claims is banned or an ungrounded numeric formulation
                    _has_banned_c = False
                    _has_numeric_ungrounded = False
                    _has_active_node = False
                    for _c in _claims:
                        for _nid_k in ("startNode", "endNode"):
                            _nid_v = str(_c.get(_nid_k) or "")
                            _nd_v = _nodes_meta.get(_nid_v, {}) if isinstance(_nodes_meta, dict) else {}
                            _lbls_v = set(_nd_v.get("labels") or [])
                            _disp_v = _node_disp(_nid_v)
                            if "HoatChatDuongChat" in _lbls_v or _nid_v.startswith("hoatchatduongchat:"):
                                _has_active_node = True
                            if _lbls_v & {"SanPhamVatTu", "HoatChatDuongChat"} or _nid_v.startswith(("sanphamvattu:", "hoatchatduongchat:")):
                                _bms_c = detect_banned_bvtv_materials(materials=[_disp_v], summary=str(_c.get("text_vi") or ""))
                                if _bms_c:
                                    _has_banned_c = True
                                    for _bm_c in _bms_c:
                                        if _bm_c not in _mh_banned_mats:
                                            _mh_banned_mats.append(_bm_c)
                                elif re.search(r"\b\d{2,}\b", _disp_v) and norm_vi_key(_disp_v) not in _grounded_blob_n:
                                    _has_numeric_ungrounded = True
                    if _has_banned_c or _has_numeric_ungrounded:
                        continue
                    _has_dac_tri_act = "DAC_TRI_CHO" in _rels_in_sec
                    _score_sec = _prio_hits * 10 + (6 if _has_dac_tri_act else 0) + (5 if _has_active_node else 0) - len(_claims)
                    _sec_candidates.append((_score_sec, _sec))
                _sec_candidates.sort(key=lambda x: -x[0])
                for _sc_v, _sec in _sec_candidates[:3]:
                    _claim_strs = [
                        _render_mh_claim(_c)
                        for _c in (_sec.get("claims") or ())
                        if isinstance(_c, dict)
                    ]
                    _claim_strs = [cs for cs in _claim_strs if cs]
                    if _claim_strs and not crop_varieties_overview:
                        _chain_sent = " → ".join(_claim_strs) + "."
                        if _chain_sent not in _mh_proof_lines:
                            _mh_proof_lines.append(_chain_sent)
                _has_non_inheritance_chain = any(
                    any(
                        isinstance(_c, dict)
                        and str(_c.get("relation") or "") in {"TRUYEN_BOI", "DAC_TRI_CHO", "CHUA_HOAT_CHAT", "CO_KY_CHU_PHU"}
                        for _c in (_sec.get("claims") or ())
                    )
                    for _sc_v, _sec in _sec_candidates[:3]
                )
                _mh_epistemic_lines.extend(
                    _select_mh_epistemic_lines(
                        _mh_pkt.epistemic_notes,
                        has_non_inheritance_chain=_has_non_inheritance_chain,
                    )
                )
                if _asks_chem_or_control and ("BANNED_OR_WITHDRAWN_VN_PESTICIDE" in (_mh_pkt.safety_flags or ()) or _mh_banned_mats):
                    _mh_warn = format_banned_bvtv_warning({
                        "regulatory_status": "banned_or_withdrawn_vn",
                        "banned_materials": _mh_banned_mats[:4],
                    })
                    if _mh_banned_mats and _mh_warn and _mh_warn not in banned_warns:
                        banned_warns.append(_mh_warn)
        # Ensure uncovered GiongCay entities in mixed multi-intent queries receive concise grounded facts
        _variety_coverage_vars = [
            e for e in entities
            if str(e.get("label") or "") == "GiongCay"
            and e.get("entity_key")
            and e.get("ten")
            and str(e.get("entity_key")) in primary_focus_keys
        ]
        _variety_coverage_has_mixed = (
            len({str(e.get("entity_key")) for e in _variety_coverage_vars}) >= 2
            or (
                bool(_variety_coverage_vars)
                and any(
                    str(e.get("label") or "") in {"SanPhamVatTu", "HoatChatDuongChat", "SauBenh"}
                    for e in entities
                )
            )
        )
        if (
            _variety_coverage_has_mixed
            and not is_variety_list_q
            and len(_variety_coverage_vars) <= 6
            and not _skip_polish
            and not rec_mode_active
            and not (_q52_has_phen and _q52_has_man)
            and not _has_synthesized_graph_answer
        ):
            _variety_coverage_blob_n = norm_vi_key(" ".join(final_summary))
            _variety_coverage_q_n = norm_vi_key(effective_query or req.query)
            _variety_coverage_raw_idx = getattr(app.state, "_v711_graph_index", None) or _local_idx_live
            _variety_coverage_seen_ek: set[str] = set()
            for _ve_5 in _variety_coverage_vars:
                _vek_5 = str(_ve_5.get("entity_key") or "").strip()
                _ven_5 = str(_ve_5.get("ten") or "").strip()
                if not _vek_5 or not _ven_5 or _vek_5 in _variety_coverage_seen_ek:
                    continue
                _variety_coverage_seen_ek.add(_vek_5)
                if norm_vi_key(_ven_5) in _variety_coverage_blob_n:
                    continue
                _v_bits_5: list[str] = []
                # Load raw local index lazily once if needed for uncovered variety
                if _variety_coverage_raw_idx is None and _allow_disk_index_fallback:
                    try:
                        from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex

                        _idx_d_5 = settings.data_dir / "graphrag_index_v60"
                        if (_idx_d_5 / "manifest.json").is_file():
                            _variety_coverage_raw_idx = (
                                LocalGraphRAGIndex.load(_idx_d_5)
                                if hasattr(LocalGraphRAGIndex, "load")
                                else LocalGraphRAGIndex(_idx_d_5)
                            )
                            app.state._v711_graph_index = _variety_coverage_raw_idx
                    except (OSError, RuntimeError, ValueError, TypeError, AttributeError, KeyError, ImportError):
                        _variety_coverage_raw_idx = None
                _v_facts_5 = [
                    f for f in (safe_facts or ())
                    if isinstance(f, dict) and str(f.get("subject_key") or "") == _vek_5 and not f.get("source_quarantined")
                ]
                if not _v_facts_5 and _variety_coverage_raw_idx is not None:
                    _v_facts_5 = [
                        f for f in (getattr(_variety_coverage_raw_idx, "facts", None) or ())
                        if isinstance(f, dict) and str(f.get("subject_key") or "") == _vek_5 and not f.get("source_quarantined")
                    ]
                _v_rels_5 = [
                    r for r in (relationships or ())
                    if isinstance(r, dict) and str(r.get("src_key") or "") == _vek_5
                ]
                if not _v_rels_5 and _variety_coverage_raw_idx is not None:
                    _ent_nm_map_5 = {
                        str(ent_i.get("entity_key") or ""): str(ent_i.get("ten") or "")
                        for ent_i in (getattr(_variety_coverage_raw_idx, "entities", None) or ())
                        if isinstance(ent_i, dict) and ent_i.get("entity_key")
                    }
                    for _rr_5 in (getattr(_variety_coverage_raw_idx, "relationships", None) or ()):
                        if isinstance(_rr_5, dict) and str(_rr_5.get("src_key") or "") == _vek_5:
                            _dk_5 = str(_rr_5.get("dst_key") or "")
                            _v_rels_5.append({
                                **_rr_5,
                                "dst_name": str(_rr_5.get("dst_name") or _ent_nm_map_5.get(_dk_5) or _dk_5).strip(),
                            })
                if any(k in _variety_coverage_q_n for k in ("năng suất", "ns ")):
                    for _f5 in _v_facts_5:
                        if str(_f5.get("fact_type") or "") != "QuanSatTinhTrang":
                            continue
                        _tn5 = norm_vi_key(str(_f5.get("trait_name") or ""))
                        _vl5 = str(_f5.get("raw_value") or "").strip()
                        _un5 = str(_f5.get("unit_raw") or "").strip()
                        if "năng suất" in _tn5 and _vl5:
                            _v_s5 = f"{_vl5} {_un5}".strip() if (_un5 and norm_vi_key(_un5) not in norm_vi_key(_vl5)) else _vl5
                            _b5 = f"{_f5.get('trait_name')}: {_v_s5}"
                            if _b5 not in _v_bits_5:
                                _v_bits_5.append(_b5)
                                break
                if any(k in _variety_coverage_q_n for k in ("chọn tạo", "tác giả", "đơn vị", "nguồn gốc")):
                    for _r5 in _v_rels_5:
                        _rt5 = str(_r5.get("rel_type") or "")
                        _dn5 = str(_r5.get("dst_name") or "").strip()
                        if _rt5 in {"DUOC_CHON_TAO_BOI", "CO_NGUON_GOC_TU", "LAI_TAO_TU"} and _dn5:
                            _rl5 = "đơn vị chọn tạo" if _rt5 == "DUOC_CHON_TAO_BOI" else ("lai tạo từ" if _rt5 == "LAI_TAO_TU" else "nguồn gốc")
                            _b5 = f"{_rl5}: {_dn5}"
                            if _b5 not in _v_bits_5:
                                _v_bits_5.append(_b5)
                                if len(_v_bits_5) >= 3:
                                    break
                if any(k in _variety_coverage_q_n for k in ("thời gian sinh trưởng", "tgst")):
                    for _f5 in _v_facts_5:
                        if str(_f5.get("fact_type") or "") != "QuanSatTinhTrang":
                            continue
                        _tn5 = norm_vi_key(str(_f5.get("trait_name") or ""))
                        _vl5 = str(_f5.get("raw_value") or "").strip()
                        _un5 = str(_f5.get("unit_raw") or "").strip()
                        if "thời gian sinh trưởng" in _tn5 and _vl5:
                            _v_s5 = f"{_vl5} {_un5}".strip() if (_un5 and norm_vi_key(_un5) not in norm_vi_key(_vl5)) else _vl5
                            _b5 = f"{_f5.get('trait_name')}: {_v_s5}"
                            if _b5 not in _v_bits_5:
                                _v_bits_5.append(_b5)
                                break
                if _v_bits_5:
                    _sent_5 = f"{_ven_5} — {'; '.join(_v_bits_5)}."
                    final_summary.append(_sent_5)
                    _variety_coverage_blob_n = norm_vi_key(" ".join(final_summary))
        # Stage 3 (F-19 carry-over integration + n_ctx-dynamic sequential chunk processing)
        _plan_obj = getattr(orch_res, "plan_obj", None) if orch_res is not None else None
        _carried_sources: list[dict[str, Any]] = []
        _seen_carried_keys: set[str] = set()
        for _row_c in (*excerpts, *scoped_units):
            if not isinstance(_row_c, dict) or not _row_c.get("carried_over_entity"):
                continue
            _ck_c = str(_row_c.get("unit_id") or _row_c.get("source_id") or _row_c.get("resolved_clean_text") or "")
            if _ck_c and _ck_c in _seen_carried_keys:
                continue
            if _ck_c:
                _seen_carried_keys.add(_ck_c)
            _resolved_txt = str(_row_c.get("resolved_clean_text") or _row_c.get("clean_text") or _row_c.get("text") or "").strip()
            _split_paras = [p.strip() for p in re.split(r"\n{2,}", _resolved_txt) if p and p.strip()] if _resolved_txt else []
            if len(_split_paras) <= 1:
                _row_copy = dict(_row_c)
                if _resolved_txt:
                    _row_copy["text"] = _resolved_txt
                _carried_sources.append(_row_copy)
            else:
                _base_sid_c = str(_row_c.get("sid") or _row_c.get("unit_id") or _row_c.get("source_id") or "CARRIED")
                for _pi, _ptxt in enumerate(_split_paras, start=1):
                    _row_copy = dict(_row_c)
                    _row_copy["sid"] = f"{_base_sid_c}_para{_pi}"
                    _row_copy["text"] = _ptxt
                    _row_copy["resolved_clean_text"] = _ptxt
                    _carried_sources.append(_row_copy)
        if (
            _carried_sources
            and not _skip_polish
            and not _has_synthesized_graph_answer
            and not _comp_ans
            and not _is_sym_only_q
        ):
            try:
                from wikicrop_kg.web.answer_formatter import (
                    _active_asked_trait_groups as _app_active_trait_groups,
                )
                from wikicrop_kg.web.answer_formatter import (
                    _has_word_cue as _app_has_word_cue,
                )
                _carried_trait_groups = (
                    _app_active_trait_groups(effective_query, entities=entities)
                    if len(primary_focus_keys) >= 1 and final_summary
                    else []
                )
                _existing_sum_n = norm_vi_key(" ".join(final_summary))
                _existing_answered_n = norm_vi_key(
                    " ".join(
                        p for p in final_summary
                        if not re.search(r"chưa\s+ghi\s+nhận|chưa\s+có\s+dữ\s+liệu", str(p or ""), re.IGNORECASE)
                    )
                )
                if len(primary_focus_keys) >= 2 and _carried_trait_groups:
                    _missing_carried_groups = []
                    for _cg in _carried_trait_groups:
                        _cg_covered_all = True
                        for _pfk in primary_focus_keys:
                            _pf_ent = next((e for e in entities if str(e.get("entity_key") or "") == _pfk), None)
                            _pf_nm = norm_vi_key(str((_pf_ent or {}).get("ten") or ""))
                            _pf_blob = norm_vi_key(
                                " ".join(
                                    str(p or "") for p in final_summary
                                    if _pf_nm and _pf_nm in norm_vi_key(str(p or ""))
                                    and not re.search(r"chưa\s+ghi\s+nhận|chưa\s+có\s+dữ\s+liệu", str(p or ""), re.IGNORECASE)
                                )
                            )
                            if not _app_has_word_cue(_pf_blob, _cg[2]):
                                _cg_covered_all = False
                                break
                        if not _cg_covered_all:
                            _missing_carried_groups.append(_cg)
                else:
                    _missing_carried_groups = (
                        [g for g in _carried_trait_groups if not _app_has_word_cue(_existing_answered_n, g[2])]
                        if _carried_trait_groups
                        else []
                    )
                # If every asked trait group is already answered (or no trait gap exists) in final_summary, skip carried-over prose.
                _should_add_carried = bool(
                    (not _carried_trait_groups and not final_summary)
                    or bool(_missing_carried_groups)
                )
                if _should_add_carried:
                    _carried_secs = v711_orch.build_micro_sections(
                        _carried_sources,
                        None,
                        entities=entities,
                    )
                    if _carried_secs:
                        _check_cancelled()
                        if use_ai:
                            _emit_stage("synthesize", "AI đang sàng lọc trích đoạn tài liệu liên quan...", "synthesize")
                        _carried_res = v711_orch.process_sections_sequentially(
                            effective_query,
                            _plan_obj,
                            _carried_secs,
                            use_ai=use_ai,
                            stitch_discourse=False,
                        )
                        _chunk_used_slm = _chunk_used_slm or bool(_carried_res.used_slm)
                        _focus_ent_keys_l = {str(k).lower() for k in primary_focus_keys if k}
                        _focus_ent_norms_l = {
                            norm_vi_key(str(e.get("ten") or ""))
                            for e in entities
                            if str(e.get("entity_key") or "") in primary_focus_keys and e.get("ten")
                        }
                        _missing_hints = [
                            lh for _gn, _qh, lhs in _missing_carried_groups for lh in lhs
                        ]
                        for _sec_c in _carried_res.kept_sections:
                            _sec_txt = str(_sec_c.text or "").strip()
                            if not _sec_txt:
                                continue
                            _sec_ek_ok = (not _focus_ent_keys_l) or (str(_sec_c.entity_key or "").lower() in _focus_ent_keys_l)
                            _sec_en_ok = (not _focus_ent_norms_l) or (norm_vi_key(_sec_c.entity_name) in _focus_ent_norms_l)
                            if not (_sec_ek_ok or _sec_en_ok):
                                continue
                            if _missing_hints:
                                _sec_norm_c = norm_vi_key(_sec_txt)
                                _m_hdr = re.match(r"^([^:\n]{2,35}):\s", _sec_txt)
                                if _m_hdr and not _app_has_word_cue(norm_vi_key(_m_hdr.group(1)), _missing_hints):
                                    continue
                                if not _app_has_word_cue(_sec_norm_c, _missing_hints):
                                    continue
                            _sec_n = norm_vi_key(_sec_txt.rstrip("."))
                            if _sec_n and _sec_n not in _existing_sum_n:
                                final_summary.append(_sec_txt)
                                _existing_sum_n = norm_vi_key(" ".join(final_summary))
                                if len(final_summary) >= 4:
                                    break
            except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, OSError):
                pass
        if (
            use_ai
            and not _skip_polish
            and not _has_synthesized_graph_answer
            and not rec_mode_active
            and not crop_varieties_overview
            and not crop_groups
            and not banned_legal_q
            and not _is_sym_only_q
            and final_summary
        ):
            try:
                _single_ek = next(iter(primary_focus_keys)) if len(primary_focus_keys) == 1 else ""
                _single_en = next(
                    (str(e.get("ten") or "") for e in entities if str(e.get("entity_key") or "") == _single_ek and e.get("ten")),
                    "",
                ) if _single_ek else ""
                _sum_rows: list[dict[str, Any]] = []
                _sid_to_para_idx: dict[str, int] = {}
                _row_is_semicolon_list: dict[str, bool] = {}
                _para_kv_intro: dict[int, str] = {}
                _idx_sr = 0
                _kv_clause_re = re.compile(r"^[^:]{2,70}:\s+.+$")
                _broken_frag_re = re.compile(r"^\(\d{4}[a-z]?\)")
                _focus_hdr_norms = {
                    norm_vi_key(str(e.get("ten") or ""))
                    for e in entities
                    if str(e.get("entity_key") or "") in primary_focus_keys and str(e.get("ten") or "").strip()
                }
                for _para_i, _p_s in enumerate(final_summary):
                    _p_clean = str(_p_s or "").strip()
                    if not _p_clean:
                        continue
                    _p_safety = bool(
                        re.search(r"cảnh\s+báo\s+pháp\s+lý", _p_clean, re.IGNORECASE)
                        or any(bw and bw in _p_clean for bw in banned_warns)
                    )
                    _p_pinned = bool(_p_safety or is_protected_caveat_paragraph(_p_clean))
                    if _p_pinned:
                        _idx_sr += 1
                        _sid_cur = f"SUM{_idx_sr}"
                        _sid_to_para_idx[_sid_cur] = _para_i
                        _row_is_semicolon_list[_sid_cur] = False
                        _sum_rows.append({
                            "sid": _sid_cur,
                            "text": _p_clean,
                            "is_safety": _p_safety,
                            "pinned": True,
                        })
                    else:
                        _para_hdr_ek = _single_ek
                        _para_hdr_en = _single_en
                        if not _para_hdr_en and ":" in _p_clean:
                            _cand_hdr = _p_clean.split(":", 1)[0].strip()
                            _cand_hdr_n = norm_vi_key(_cand_hdr)
                            for _ent_h in entities:
                                _eh_ten = str(_ent_h.get("ten") or "").strip()
                                if _eh_ten and norm_vi_key(_eh_ten) == _cand_hdr_n:
                                    _para_hdr_en = _eh_ten
                                    _para_hdr_ek = str(_ent_h.get("entity_key") or "")
                                    break
                        _sentences = [
                            st.strip()
                            for st in _split_sentences_depth_aware(_p_clean)
                            if st and st.strip()
                        ] or [_p_clean]
                        for _sent in _sentences:
                            if _broken_frag_re.match(_sent):
                                continue
                            # Case B (checked BEFORE Case A): structured entity-lead spec sentence
                            # (`Lúa Đài Thơm 8: năng suất 7-9 tấn/ha; thời gian sinh trưởng: chưa ghi nhận trong WikiCrop.`)
                            # must stay intact and pinned even when an inner trait contains a colon.
                            _is_ent_lead_spec = False
                            if ":" in _sent and _focus_hdr_norms:
                                _lead_h = norm_vi_key(_sent.split(":", 1)[0].strip())
                                if _lead_h in _focus_hdr_norms:
                                    _is_ent_lead_spec = True
                            if _is_ent_lead_spec:
                                _idx_sr += 1
                                _sid_cur = f"SUM{_idx_sr}"
                                _sid_to_para_idx[_sid_cur] = _para_i
                                _row_is_semicolon_list[_sid_cur] = False
                                _el_row: dict[str, Any] = {
                                    "sid": _sid_cur,
                                    "text": _sent,
                                    "is_safety": False,
                                    "pinned": True,
                                }
                                if _para_hdr_ek:
                                    _el_row["entity_key"] = _para_hdr_ek
                                if _para_hdr_en:
                                    _el_row["entity_name"] = _para_hdr_en
                                _sum_rows.append(_el_row)
                                continue
                            # Case A: multi-trait `Label: Value; Label2: Value2` list (with optional intro prefix)
                            _semi_body = _sent
                            _intro_m = re.match(r"^(Theo\s+dữ\s+liệu\s+WikiCrop[^:]{0,120}):\s+(.+)$", _sent, re.IGNORECASE)
                            if _intro_m:
                                _semi_body = _intro_m.group(2).strip()
                            _semi_parts = [sp.strip() for sp in re.split(r"\s*;\s+", _semi_body) if sp.strip()]
                            _is_kv_list = len(_semi_parts) >= 2 and all(_kv_clause_re.match(sp) for sp in _semi_parts)
                            if _is_kv_list:
                                if _intro_m:
                                    _para_kv_intro[_para_i] = _intro_m.group(1).strip()
                                for _cl in _semi_parts:
                                    _idx_sr += 1
                                    _sid_cur = f"SUM{_idx_sr}"
                                    _sid_to_para_idx[_sid_cur] = _para_i
                                    _row_is_semicolon_list[_sid_cur] = True
                                    _cl_row: dict[str, Any] = {
                                        "sid": _sid_cur,
                                        "text": _cl,
                                        "is_safety": False,
                                        "pinned": False,
                                    }
                                    if _para_hdr_ek:
                                        _cl_row["entity_key"] = _para_hdr_ek
                                    if _para_hdr_en:
                                        _cl_row["entity_name"] = _para_hdr_en
                                    _sum_rows.append(_cl_row)
                                continue
                            # Case C: ordinary full prose sentence (preserve lowercase-leading scientific units like "pH đất: 5.5–6.5")
                            if _sent[0].islower() and not re.match(r"^(?:pH|m[²³23]|kg|mg|cm|mm|dS/m)\b", _sent):
                                continue
                            _idx_sr += 1
                            _sid_cur = f"SUM{_idx_sr}"
                            _sid_to_para_idx[_sid_cur] = _para_i
                            _row_is_semicolon_list[_sid_cur] = False
                            _asks_sym_pin = bool(focus_pest_keys) and any(
                                k in qn for k in ("triệu chứng", "trieu chung", "dấu hiệu", "dau hieu", "biểu hiện")
                            )
                            _is_sym_sent_pin = _asks_sym_pin and any(
                                kw in norm_vi_key(_sent)
                                for kw in ("triệu chứng", "bệnh hại trên", "vết bệnh", "hình thoi", "dấu hiệu", "biểu hiện")
                            )
                            _s_row: dict[str, Any] = {
                                "sid": _sid_cur,
                                "text": _sent,
                                "is_safety": False,
                                "pinned": _is_sym_sent_pin,
                            }
                            if _para_hdr_ek:
                                _s_row["entity_key"] = _para_hdr_ek
                            if _para_hdr_en:
                                _s_row["entity_name"] = _para_hdr_en
                            _sum_rows.append(_s_row)
                if len(_sum_rows) >= 2:
                    _sum_secs = v711_orch.build_micro_sections(_sum_rows, None, entities=entities)
                    if _sum_secs:
                        _check_cancelled()
                        if use_ai:
                            _emit_stage("synthesize", "AI đang sàng lọc trích đoạn tài liệu liên quan...", "synthesize")
                        _sum_res = v711_orch.process_sections_sequentially(
                            effective_query,
                            _plan_obj,
                            _sum_secs,
                            use_ai=use_ai,
                            focus_entity_keys=set(primary_focus_keys) if primary_focus_keys else None,
                            stitch_discourse=False,
                        )
                        _chunk_used_slm = _chunk_used_slm or bool(_sum_res.used_slm)
                        _kept_items = [s for s in _sum_res.kept_sections if str(s.text or "").strip()]
                        if _kept_items:
                            _regrouped_sum: list[str] = []
                            _cur_body: list[tuple[str, bool]] = []
                            _cur_para_i: int | None = None

                            def _flush_cur_body(_items_fb: list[tuple[str, bool]], _p_idx_fb: int | None = None) -> str:
                                _out_parts: list[str] = []
                                _kv_buf: list[str] = []
                                _kv_pref = _para_kv_intro.get(_p_idx_fb, "") if _p_idx_fb is not None else ""
                                for _txt_fb, _is_kv_fb in _items_fb:
                                    if _is_kv_fb:
                                        _kv_buf.append(_txt_fb.rstrip(".;"))
                                    else:
                                        if _kv_buf:
                                            _kv_joined = "; ".join(_kv_buf) + "."
                                            _out_parts.append(f"{_kv_pref}: {_kv_joined}" if _kv_pref else _kv_joined)
                                            _kv_buf = []
                                        _t_s = _txt_fb.strip()
                                        _out_parts.append(_t_s if _t_s.endswith((".", "!", "?")) else f"{_t_s}.")
                                if _kv_buf:
                                    _kv_joined = "; ".join(_kv_buf) + "."
                                    _out_parts.append(f"{_kv_pref}: {_kv_joined}" if _kv_pref else _kv_joined)
                                return " ".join(_out_parts).strip()

                            for _ks in _kept_items:
                                _kt = str(_ks.text or "").strip()
                                _base_sid = str(_ks.sid or "").split("_p", 1)[0]
                                _p_idx_k = _sid_to_para_idx.get(_base_sid)
                                _is_kv_k = bool(_row_is_semicolon_list.get(_base_sid, False))
                                _is_p = bool(_ks.pinned or _ks.is_safety or is_protected_caveat_paragraph(_kt))
                                if not _is_p and not _is_kv_k and _kt and _kt[0].islower():
                                    continue
                                if _cur_body and (_is_p or _p_idx_k != _cur_para_i):
                                    _flushed = _flush_cur_body(_cur_body, _cur_para_i)
                                    if _flushed:
                                        _regrouped_sum.append(_flushed)
                                    _cur_body = []
                                    _cur_para_i = None
                                if _is_p:
                                    _regrouped_sum.append(_kt)
                                else:
                                    _cur_body.append((_kt, _is_kv_k))
                                    _cur_para_i = _p_idx_k
                            if _cur_body:
                                _flushed = _flush_cur_body(_cur_body, _cur_para_i)
                                if _flushed:
                                    _regrouped_sum.append(_flushed)
                            if _regrouped_sum:
                                # Giữ các đoạn mở đầu so sánh nhiều giống (`Lúa ST25: ...`, `Lúa OM5451: ...`) cố định ở đầu
                                if len(primary_focus_keys) >= 2 and _focus_hdr_norms:
                                    _lead_ent_pins = [
                                        _rs for _rs in _regrouped_sum
                                        if ":" in _rs and norm_vi_key(_rs.split(":", 1)[0].strip()) in _focus_hdr_norms
                                    ]
                                    if _lead_ent_pins:
                                        _rest_ent_sum = [_rs for _rs in _regrouped_sum if _rs not in _lead_ent_pins]
                                        _regrouped_sum = [*_lead_ent_pins, *_rest_ent_sum]
                                final_summary = _regrouped_sum
            except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, OSError):
                pass
        def _build_citations_and_wiki_links() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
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
                or _has_synthesized_graph_answer
                or (excerpts and not kept_raw_cites)
            ):
                _seen_cids_l: set[str] = set()
                _cites_l: list[dict[str, Any]] = []
                for ex in excerpts:
                    _cid = str(ex.get("unit_id") or "").strip()
                    if not _cid or _cid in _seen_cids_l:
                        continue
                    _seen_cids_l.add(_cid)
                    _cites_l.append({
                        "source_id": _cid,
                        "page_title": str(ex.get("page_title") or ""),
                        "quote": str(((ex.get("quotes") or [""])[0]) or ""),
                    })
            else:
                _seen_cids_l = set()
                _cites_l = []
                for c in kept_raw_cites:
                    _cid = str(c.get("source_id") or c.get("unit_id") or c.get("chunk_id") or "").strip()
                    if _cid and _cid not in _seen_cids_l:
                        _seen_cids_l.add(_cid)
                        _cites_l.append(c)
            # Q50: Populate citations from global analytics evidence units when excerpts is empty
            if not _cites_l and ga_ctx is not None:
                _ga_cites: list[dict[str, str]] = []
                _seen_ga_cids: set[str] = set()
                for _cit in ga_ctx.get("citations") or ():
                    if not isinstance(_cit, dict):
                        continue
                    _ga_uid = str(_cit.get("source_id") or _cit.get("unit_id") or "").strip()
                    if _ga_uid and _ga_uid not in _seen_ga_cids:
                        _seen_ga_cids.add(_ga_uid)
                        _ga_cites.append({
                            "source_id": _ga_uid,
                            "page_title": str(_cit.get("page_title") or ""),
                            "quote": str(_cit.get("quote") or ""),
                        })
                for _row in ga_ctx.get("ranked_items") or ():
                    if not isinstance(_row, dict):
                        continue
                    for _ev in _row.get("evidence") or ():
                        if not isinstance(_ev, dict):
                            continue
                        _ga_uid = str(_ev.get("unit_id") or _ev.get("source_id") or "").strip()
                        if _ga_uid and _ga_uid not in _seen_ga_cids:
                            _seen_ga_cids.add(_ga_uid)
                            _ga_cites.append({
                                "source_id": _ga_uid,
                                "page_title": str(_ev.get("page_title") or _row.get("ten") or ""),
                                "quote": str(_ev.get("quote") or ""),
                            })
                if _ga_cites:
                    _cites_l = _ga_cites
            # Q62: Regulatory fallback citation when banned legal query has no citations
            if banned_legal_q and not _cites_l:
                _cites_l = [build_regulatory_fallback_citation()]
            for _sp_fix in filtered_key_specs:
                if isinstance(_sp_fix, dict) and _sp_fix.get("value"):
                    _sp_fix["value"] = re.sub(
                        r"(\d)\s*[–—-]\s*từ\s+(\d)",
                        r"\1 – \2",
                        str(_sp_fix["value"]),
                        flags=re.IGNORECASE,
                    )
            _wlinks_l = _attach_wiki_links(
                entities,
                excerpts,
                _cites_l,
                text_units=scoped_units,
                local_index=_local_idx_live,
                explorer=exp,
                facts=safe_facts,
                relationships=relationships,
            )
            return _cites_l, _wlinks_l

        _check_cancelled()
        _cached_cites_wlinks: tuple[list[dict[str, Any]], list[dict[str, Any]]] | None = None

        def _build_paragraph_citations_for_summary(
            summary_list: list[str] | None = None,
            citations_list: list[dict[str, Any]] | None = None,
        ) -> list[dict[str, Any]]:
            _cites_src = out_citations if citations_list is None else citations_list
            _summary_src = final_summary if summary_list is None else summary_list
            ordered_uids: list[str] = []
            uid_text_map: dict[str, str] = {}
            uid_title_map: dict[str, str] = {}
            for _cit_p in _cites_src:
                if not isinstance(_cit_p, dict):
                    continue
                _uid_p = str(_cit_p.get("source_id") or _cit_p.get("unit_id") or _cit_p.get("chunk_id") or "").strip()
                if not _uid_p:
                    continue
                if _uid_p not in ordered_uids:
                    ordered_uids.append(_uid_p)
                _q_cit = str(_cit_p.get("quote") or "").strip()
                _pt_cit = str(_cit_p.get("page_title") or "").strip()
                _res_cit = str(_cit_p.get("resolved_clean_text") or "").strip()
                if _pt_cit and _uid_p not in uid_title_map:
                    uid_title_map[_uid_p] = _pt_cit
                uid_text_map[_uid_p] = f"{uid_text_map.get(_uid_p, '')} {_pt_cit} {_res_cit} {_q_cit}".strip()
            valid_uid_set = set(ordered_uids)
            for _ex_p in excerpts:
                _uid_e = str(_ex_p.get("unit_id") or "").strip()
                if not _uid_e or _uid_e not in valid_uid_set:
                    continue
                _pt_e = str(_ex_p.get("page_title") or "").strip()
                if _pt_e and _uid_e not in uid_title_map:
                    uid_title_map[_uid_e] = _pt_e
                _ex_blob = " ".join([
                    _pt_e,
                    str(_ex_p.get("resolved_clean_text") or ""),
                    str(_ex_p.get("full_text") or ""),
                    str(_ex_p.get("clean_text") or ""),
                    *(str(q or "") for q in (_ex_p.get("quotes") or ())),
                ]).strip()
                uid_text_map[_uid_e] = f"{uid_text_map.get(_uid_e, '')} {_ex_blob}".strip()
            for _su_p in scoped_units:
                if not isinstance(_su_p, dict):
                    continue
                _uid_su = str(_su_p.get("unit_id") or "").strip()
                _res_su = str(_su_p.get("resolved_clean_text") or "").strip()
                if _uid_su and _uid_su in valid_uid_set and _res_su:
                    uid_text_map[_uid_su] = f"{uid_text_map.get(_uid_su, '')} {_res_su}".strip()

            uid_norm_map: dict[str, str] = {u: norm_vi_key(txt) for u, txt in uid_text_map.items()}
            uid_tok_map: dict[str, set[str]] = {
                u: set(re.findall(r"[^\W_]{2,}", nt)) for u, nt in uid_norm_map.items()
            }

            banned_fact_uids: list[str] = []
            for _bf in safe_facts:
                if str(_bf.get("regulatory_status") or "") == "banned_or_withdrawn_vn" or _bf.get("banned_materials"):
                    for _ev_bf in (_bf.get("evidence") or ()):
                        if isinstance(_ev_bf, dict):
                            _u_bf = str(_ev_bf.get("unit_id") or "").strip()
                            if _u_bf and _u_bf in valid_uid_set and _u_bf not in banned_fact_uids:
                                banned_fact_uids.append(_u_bf)

            para_entries: list[dict[str, Any]] = []
            for idx_p, p_raw in enumerate(_summary_src):
                p_txt = str(p_raw or "").strip()
                is_legal_p = bool(re.search(r"^\s*\[?cảnh\s+báo\s+pháp\s+lý", p_txt, re.IGNORECASE))
                is_caveat_p = bool(is_protected_caveat_paragraph(p_txt))
                is_safety_p = is_legal_p or is_caveat_p
                if is_legal_p:
                    para_entries.append({
                        "paragraph_index": idx_p,
                        "unit_ids": list(banned_fact_uids),
                        "is_safety": True,
                    })
                    continue
                if is_caveat_p or not ordered_uids:
                    para_entries.append({
                        "paragraph_index": idx_p,
                        "unit_ids": [],
                        "is_safety": is_safety_p,
                    })
                    continue

                p_norm = norm_vi_key(p_txt)
                p_words = re.findall(r"[^\W_]{2,}", p_norm)
                p_toks = set(p_words)
                scored_uids: list[tuple[float, str]] = []
                for uid_cand in ordered_uids:
                    u_toks = uid_tok_map.get(uid_cand, set())
                    u_norm = uid_norm_map.get(uid_cand, "")
                    if not p_toks or not u_toks:
                        continue
                    overlap = len(p_toks & u_toks) / len(p_toks)
                    shingle_hits = 0
                    if len(p_words) >= 4:
                        for w_i in range(0, min(len(p_words) - 3, 12), 2):
                            sh = " ".join(p_words[w_i:w_i + 4])
                            if sh in u_norm:
                                shingle_hits += 1
                    score = overlap + (0.25 if shingle_hits > 0 else 0.0)
                    if score >= 0.25:
                        scored_uids.append((score, uid_cand))

                if scored_uids:
                    best_sc = max(sc for sc, _ in scored_uids)
                    chosen_uids = [
                        u for sc, u in scored_uids if sc >= max(0.25, best_sc * 0.75)
                    ][:3]
                else:
                    # Check fact evidence overlap when paragraph summarizes structured KG facts
                    chosen_uids = []
                    for _sf in safe_facts:
                        _sf_txt = f"{_sf.get('summary') or ''} {format_fact_summary(_sf)}".strip()
                        _sf_toks = set(re.findall(r"[^\W_]{2,}", norm_vi_key(_sf_txt)))
                        if p_toks and _sf_toks and (len(p_toks & _sf_toks) / len(p_toks)) >= 0.30:
                            for _ev_sf in (_sf.get("evidence") or ()):
                                if isinstance(_ev_sf, dict):
                                    _u_sf = str(_ev_sf.get("unit_id") or "").strip()
                                    if _u_sf and _u_sf in valid_uid_set and _u_sf not in chosen_uids:
                                        chosen_uids.append(_u_sf)
                    if not chosen_uids:
                        title_hits = [
                            u for u in ordered_uids
                            if uid_title_map.get(u) and norm_vi_key(uid_title_map[u]) in p_norm
                        ]
                        chosen_uids = title_hits[:2]

                para_entries.append({
                    "paragraph_index": idx_p,
                    "unit_ids": chosen_uids,
                    "is_safety": False,
                })
            return para_entries

        try:
            _polish_max_blocks = None if job_hooks is not None else (4 if len(primary_focus_keys) >= 2 else None)
            _polish_extra_kwargs: dict[str, Any] = {}
            if job_hooks is not None:
                _polish_extra_kwargs["deadline_s"] = 300.0
                _polish_extra_kwargs["lock_wait_cap_s"] = 300.0
                _polish_extra_kwargs["cancel_event"] = _cancel_ev
                _polish_extra_kwargs["on_block_start"] = job_hooks.get("on_block_start")
                _polish_extra_kwargs["on_block_done"] = job_hooks.get("on_block_done")
                _target_ent_pre_p = (
                    next((e for e in entities if str(e.get("entity_key") or "") == primary_entity_key), None)
                    if primary_entity_key
                    else None
                )
                _target_cov_pre_p = str((_target_ent_pre_p or {}).get("coverage_status") or "").strip()
                _code_match_ents_p = [
                    *entities,
                    *(
                        {"label": "GiongCay", "ten": _sn_p, "cach_goi": []}
                        for _sn_p in dict.fromkeys(
                            str(f.get("subject_name") or "").strip()
                            for f in (*safe_facts, *_raw_safe_facts)
                            if str(f.get("subject_name") or "").strip()
                        )
                    ),
                ]
                _likely_early_exit = bool(
                    (not final_summary and not filtered_key_specs)
                    or (
                        (
                            _has_unmatched_cultivar_code(req.query, _code_match_ents_p)
                            or _has_unmatched_cultivar_code(effective_query or req.query, _code_match_ents_p)
                        )
                        and not is_comparison_q
                        and not banned_legal_q
                        and not non_banned_legality_lead
                        and not household_warn
                        and not graft_reject_msg
                        and not pre_query_banned
                        and (resolved_mode != "global" or ga_ctx is None)
                    )
                    or (
                        len(primary_focus_keys) == 1
                        and _target_cov_pre_p in {"mention_only", "stub_empty"}
                        and resolved_mode != "global"
                        and ga_ctx is None
                        and not rec_mode_active
                        and not _has_any_inv_result
                        and not group_members
                        and not taxon_members
                        and not crop_groups
                    )
                )
                if use_ai and not _skip_polish and not _likely_early_exit and callable(job_hooks.get("on_partial_ready")):
                    _cached_cites_wlinks = _build_citations_and_wiki_links()
                    _p_cites, _p_wlinks = _cached_cites_wlinks
                    _partial_payload: dict[str, Any] = {
                        "query": req.query,
                        "normalized_query": effective_query,
                        "entities": entities,
                        "wiki_links": _p_wlinks,
                        "primary_entity_key": primary_entity_key,
                        "focus_keys": sorted(primary_focus_keys),
                        "graph_mode": graph_mode,
                        "relationships": relationships,
                        "facts": formatted_facts,
                        "source_excerpts": excerpts,
                        "total_excerpts": len(excerpts),
                        "citations": _p_cites,
                        "paragraph_citations": _build_paragraph_citations_for_summary(final_summary, _p_cites),
                        "key_specs": filtered_key_specs,
                        "refused": False,
                    }
                    _on_partial = job_hooks["on_partial_ready"]
                    _polish_extra_kwargs["on_blocks_init"] = lambda init_blks: _on_partial(_partial_payload, init_blks)
            final_summary, slm_tel = v711_orch.polish_final_summary(
                effective_query,
                final_summary,
                use_ai=use_ai,
                banned_warnings=banned_warns,
                banned_materials=query_banned,
                skip_polish=_skip_polish,
                required_entities=req_ents,
                entities=entities,
                max_editable_blocks=_polish_max_blocks,
                **_polish_extra_kwargs,
            )
            _check_cancelled()
        except _AskJobCancelled:
            raise
        except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, OSError):
            slm_tel = {
                "slm_used": False,
                "slm_accepted": False,
                "slm_accepted_changed": False,
                "slm_blocks_polished": 0,
                "slm_blocks_total": len(final_summary),
                "slm_reject_reasons": [],
                "slm_fallback_reason": "orchestrator_error",
            }
        rw_used = bool(slm_tel.get("slm_used", False))
        rw_accepted = bool(slm_tel.get("slm_accepted", False))
        rw_reason = (
            "disabled_by_user"
            if not use_ai
            else (str(slm_tel.get("slm_fallback_reason") or "") or planner_fallback_reason)
        )
        if (_mh_proof_lines or _mh_epistemic_lines) and not _suppress_mh_proof:
            _existing_mh_blob = norm_vi_key(" ".join(final_summary))
            if _mh_proof_lines:
                _new_proofs = [
                    _pl for _pl in _mh_proof_lines
                    if norm_vi_key(_pl.rstrip(".")) not in _existing_mh_blob
                ]
                if _new_proofs:
                    _proof_str = " ".join(_new_proofs)
                    if "môi giới" in norm_vi_key(_proof_str):
                        final_summary = [
                            _p_mh for _p_mh in final_summary
                            if "chưa ghi nhận thông tin môi giới truyền bệnh" not in norm_vi_key(str(_p_mh or ""))
                        ]
                    final_summary.append("Chuỗi suy luận đa chặng (WikiCrop): " + _proof_str)
                    _existing_mh_blob = norm_vi_key(" ".join(final_summary))
            for _el in _mh_epistemic_lines:
                if norm_vi_key(_el.rstrip(".")) not in _existing_mh_blob:
                    final_summary.append(_el)
                    _existing_mh_blob = norm_vi_key(" ".join(final_summary))
        if household_warn:
            _final_blob_safety = " ".join(str(p or "") for p in final_summary)
            if household_warn not in _final_blob_safety:
                final_summary.insert(0, household_warn)
            final_answer_text = " ".join(str(p or "") for p in final_summary).strip()
            for _community in communities:
                if isinstance(_community, dict):
                    for _summary_key in ("summary", "summary_text", "description", "tom_tat", "tieu_de"):
                        _community_summary = str(_community.get(_summary_key) or "")
                        if _community_summary and household_warn not in _community_summary:
                            _community[_summary_key] = f"{household_warn} {_community_summary}".strip()
                            break
        # AC-04.1: scan community text fields for banned BVTV materials and warn inline per community.
        for _community in communities:
            if not isinstance(_community, dict):
                continue
            _comm_blob = " ".join(
                str(_community.get(_ck) or "")
                for _ck in ("tieu_de", "tom_tat", "summary", "summary_text", "description", "ky_thuat_chinh")
            )
            _comm_banned = detect_banned_bvtv_materials(summary=_comm_blob)
            if _comm_banned:
                _comm_warn = format_banned_bvtv_warning({
                    "regulatory_status": "banned_or_withdrawn_vn",
                    "banned_materials": _comm_banned,
                })
                if _comm_warn and _comm_warn not in _comm_blob:
                    for _summary_key in ("tom_tat", "summary", "summary_text", "description", "tieu_de"):
                        _cs = str(_community.get(_summary_key) or "").strip()
                        if _cs:
                            _community[_summary_key] = f"{_comm_warn} {_cs}".strip()
                            break
        _compliance_res = apply_bvtv_output_compliance(
            effective_query or req.query,
            final_summary,
            final_answer_points,
            filtered_key_specs,
            facts=safe_facts,
            query_banned=query_banned,
            multihop_banned=_mh_banned_mats or None,
        )
        final_summary = _compliance_res["summary_paragraphs"]
        final_answer_points = _compliance_res["answer_points"]
        filtered_key_specs = _compliance_res["key_specs"]
        banned_warns = _compliance_res["banned_warnings"]
        direct_banned_warns = list(banned_warns) if query_banned else []
        if banned_warns:
            _supp_warn = ""
        else:
            if _has_synthesized_graph_answer or _is_sym_only_q or (_has_legal_hd and not _supp_still_mentioned):
                _supp_warn = ""
            if _supp_warn and not any("[Cảnh báo pháp lý:" in str(p or "") for p in final_summary):
                final_summary = [*final_summary, _supp_warn] if final_summary else [_supp_warn]
                if not any("[Cảnh báo pháp lý:" in str(pt or "") for pt in final_answer_points):
                    final_answer_points = [*final_answer_points, _supp_warn] if final_answer_points else [_supp_warn]
        if final_summary != _summary_before_wave2:
            if final_summary:
                final_answer_points = list(final_summary)
            elif _is_sym_only_q and not focus_mat_keys and not query_banned:
                final_answer_points = [
                    pt for pt in final_answer_points
                    if not re.search(r"cảnh\s+báo\s+pháp\s+lý", str(pt or ""), re.IGNORECASE)
                ]
        elif final_summary and not final_answer_points:
            final_answer_points = list(final_summary)
        if not banned_warns and not _supp_warn:
            final_answer_points = [
                pt for pt in final_answer_points
                if not re.search(r"cảnh\s+báo\s+pháp\s+lý", str(pt or ""), re.IGNORECASE)
            ]
        if final_summary:
            final_answer_text = " ".join(str(p or "") for p in final_summary).strip()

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
                {"label": "GiongCay", "ten": _sn_c, "cach_goi": []}
                for _sn_c in dict.fromkeys(
                    str(f.get("subject_name") or "").strip()
                    for f in (*safe_facts, *_raw_safe_facts)
                    if str(f.get("subject_name") or "").strip()
                )
            ),
        ]
        if (
            (
                _has_unmatched_cultivar_code(req.query, _code_match_ents)
                or _has_unmatched_cultivar_code(effective_query or req.query, _code_match_ents)
            )
            and not is_comparison_q
            and not banned_legal_q
            and not non_banned_legality_lead
            and not household_warn
            and not graft_reject_msg
            and not pre_query_banned
            and (resolved_mode != "global" or ga_ctx is None)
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
                "paragraph_citations": _early_para_citations([missing_code_msg], is_safety=False),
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
            and not _has_synthesized_graph_answer
            and not rec_mode_active
            and not _has_any_inv_result
            and not group_members
            and not taxon_members
            and not crop_groups
            and not banned_legal_q
            and not non_banned_legality_lead
            and not household_warn
            and not graft_reject_msg
            and not (final_summary and "đáp ứng" in norm_vi_key(" ".join(final_summary)))
        )
        is_single_plant_target = (
            is_explicit_stub_single_target
            or (
                len(primary_focus_keys) == 1
                and not is_comparison_q
                and not is_relational_cross_q
                and not is_variety_list_q
                and ga_ctx is None
                and not _has_synthesized_graph_answer
                and not _has_any_inv_result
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
                            norm_vi_key(f"{ex.get('page_title') or ''} {ex.get('full_text') or ''} {ex.get('clean_text') or ''} {' '.join(str(q) for q in (ex.get('quotes') or []) if q)}"),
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
                            _cov_ents_1 = [target_ent] if target_ent else entities[:1]
                            _cov_wlinks_1 = _attach_wiki_links(
                                _cov_ents_1,
                                non_mainpage_excerpts,
                                [],
                                local_index=_local_idx_live,
                                explorer=exp,
                                relationships=direct_rels_only,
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
                                "paragraph_citations": _early_para_citations([mo_msg], is_safety=False),
                                "source_excerpts": non_mainpage_excerpts,
                                "total_excerpts": len(non_mainpage_excerpts),
                                "effective_top_k": retrieval_top_k,
                                "entities": _cov_ents_1,
                                "wiki_links": _cov_wlinks_1,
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
                        _cov_ents_2 = [target_ent] if target_ent else []
                        _cov_wlinks_2 = _attach_wiki_links(
                            _cov_ents_2,
                            [],
                            [],
                            local_index=_local_idx_live,
                            explorer=exp,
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
                            "paragraph_citations": _early_para_citations([stub_msg], is_safety=False),
                            "source_excerpts": [],
                            "total_excerpts": 0,
                            "effective_top_k": retrieval_top_k,
                            "entities": _cov_ents_2,
                            "wiki_links": _cov_wlinks_2,
                            "primary_entity_key": primary_entity_key,
                            "graph_mode": "empty",
                            "facts": [],
                            "relationships": [],
                            "communities": [],
                            "entities_used": [],
                            "communities_used": [],
                        }
        _raw_household_misuse = bool(
            _check_household_chemical_misuse_block(req.query or "")
            or _check_household_chemical_misuse_block(effective_query or "")
        )
        if household_warn or _raw_household_misuse:
            resp_status = ResponseStatus.OUT_OF_DOMAIN.value
        elif not final_summary and not filtered_key_specs:
            resp_status = ResponseStatus.NOT_FOUND.value
        elif not formatted_facts and not ga_ctx and not _has_any_inv_result and not _has_synthesized_graph_answer and not crop_groups and not crop_varieties_overview and not banned_legal_q and not non_banned_legality_lead:
            resp_status = ResponseStatus.PARTIAL.value

        if _cached_cites_wlinks is not None:
            out_citations, _out_wiki_links = _cached_cites_wlinks
        else:
            out_citations, _out_wiki_links = _build_citations_and_wiki_links()

        _legal_marker_final = "[Cảnh báo pháp lý:"
        _seen_legal_final = False
        _final_summary_once: list[str] = []
        for _p_final in final_summary:
            _p_final = str(_p_final or "").strip()
            if _legal_marker_final not in _p_final or not _seen_legal_final:
                _final_summary_once.append(_p_final)
                _seen_legal_final = _seen_legal_final or _legal_marker_final in _p_final
                continue
            _p_final = re.sub(r"\s*(?:\u2014\s*)?\[C\u1ea3nh b\u00e1o ph\u00e1p l\u00fd:[^\]]*(?:\]\.?|$)\s*", " ", _p_final).strip()
            _p_final = re.sub(r"\s{2,}", " ", _p_final).strip()
            if _p_final:
                _final_summary_once.append(_p_final)
        final_summary = _final_summary_once
        if final_summary:
            final_answer_text = " ".join(final_summary)
            if final_summary != _summary_before_wave2 or not final_answer_points:
                final_answer_points = [
                    pt
                    for p in final_summary
                    for pt in (split_answer_points(p) or [p])
                ]
        elif final_answer_points and not banned_warns and not _supp_warn:
            final_answer_points = [
                pt for pt in final_answer_points
                if not re.search(r"cảnh\s+báo\s+pháp\s+lý", str(pt or ""), re.IGNORECASE)
            ]
        out_paragraph_citations = _build_paragraph_citations_for_summary()

        for _entity_out in entities:
            _entity_out["exact_match"] = str(_entity_out.get("entity_key") or "") in primary_focus_keys
        return {
            "query": req.query,
            "normalized_query": effective_query,
            "mode_used": res.get("mode_used", planned_mode),
            "planned_mode": planned_mode,
            "scope_tier": scope_tier,
            "status": resp_status,
            "use_local_ai": use_ai,
            "slm_used": planner_used_slm or rw_used or _decomposer_used_slm or _chunk_used_slm,
            "slm_accepted": rw_accepted,
            "slm_fallback_reason": rw_reason,
            "slm_accepted_changed": bool(slm_tel.get("slm_accepted_changed", False)),
            "slm_blocks_polished": int(slm_tel.get("slm_blocks_polished", 0)),
            "slm_blocks_total": int(slm_tel.get("slm_blocks_total", 0)),
            "slm_reject_reasons": list(slm_tel.get("slm_reject_reasons") or []),
            "query_plan": query_plan,
            "multihop_paths": multihop_paths,
            "answer": final_answer_text,
            "summary_paragraphs": final_summary,
            "key_specs": filtered_key_specs,
            "answer_points": final_answer_points,
            "refused": False,
            "citations": out_citations,
            "paragraph_citations": out_paragraph_citations,
            "source_excerpts": excerpts,
            "total_excerpts": len(excerpts),
            "effective_top_k": retrieval_top_k,
            "entities": entities,
            "wiki_links": _out_wiki_links,
            "primary_entity_key": primary_entity_key,
            "focus_keys": sorted(primary_focus_keys),
            "graph_mode": graph_mode,
            "facts": formatted_facts,
            "relationships": relationships,
            "communities": communities,
            "entities_used": res.get("entities_used") or [],
            "communities_used": res.get("communities_used") or [],
        }

    @app.post("/api/ask")
    def api_ask(req: AskRequest) -> dict[str, Any]:
        return _execute_ask(req)

    @app.post("/api/ask/start")
    def api_ask_start(req: AskRequest, request: Request) -> dict[str, Any]:
        if getattr(app.state, "engine", None) is None:
            detail = getattr(app.state, "init_error", None) or "Chưa kết nối được cơ sở dữ liệu Neo4j."
            raise HTTPException(status_code=503, detail=detail)
        store: _AskJobStore = app.state.ask_jobs
        client_id = _resolve_client_id(request)
        snap = store.create(req.query, bool(req.use_local_ai), client_id)
        job_id = str(snap["job_id"])
        cancel_ev = store.get_cancel_event(job_id)
        hooks: dict[str, Any] = {
            "cancel_event": cancel_ev,
            "on_stage": lambda stg, lbl, step=None: store.set_stage(job_id, stg, lbl, step),
            "on_partial_ready": lambda partial, init_blks: store.set_partial_and_blocks(job_id, partial, init_blks),
            "on_block_start": lambda idx, bid: store.mark_block_start(job_id, idx, bid),
            "on_block_done": lambda idx, bid, txt, pol: store.mark_block_done(job_id, idx, bid, txt, pol),
        }

        def _run_job() -> None:
            try:
                result = _execute_ask_with_queue_hook(req, job_hooks=hooks)
                if cancel_ev is not None and cancel_ev.is_set():
                    return
                store.complete(job_id, result)
            except _AskJobCancelled:
                return
            except HTTPException as exc:
                store.fail(job_id, str(exc.detail or "Lỗi xử lý truy vấn."))
            except Exception as exc:  # noqa: BLE001 - background thread must report errors into job state
                store.fail(job_id, str(exc) or type(exc).__name__)

        threading.Thread(target=_run_job, name=f"wikicrop-ask-{job_id}", daemon=True).start()
        return snap

    @app.get("/api/ask/status/{job_id}")
    def api_ask_status(job_id: str) -> dict[str, Any]:
        store: _AskJobStore = app.state.ask_jobs
        snap = store.get_snapshot(job_id)
        if snap is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên truy vấn hoặc phiên đã hết hạn.")
        return snap

    @app.post("/api/ask/cancel/{job_id}")
    def api_ask_cancel(job_id: str, request: Request) -> dict[str, Any]:
        store: _AskJobStore = app.state.ask_jobs
        snap = store.get_snapshot(job_id)
        if snap is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên truy vấn hoặc phiên đã hết hạn.")
        caller_cid = _resolve_client_id(request)
        if not store.cancel(job_id, client_id=caller_cid):
            cur = store.get_snapshot(job_id)
            if cur is not None and cur.get("status") in {"queued", "running"}:
                raise HTTPException(
                    status_code=403,
                    detail="Không có quyền hủy phiên truy vấn của người dùng khác.",
                )
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên truy vấn hoặc phiên đã hết hạn.")
        return {"job_id": job_id, "cancelled": True}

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
