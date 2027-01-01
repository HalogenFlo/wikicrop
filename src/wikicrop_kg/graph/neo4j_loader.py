"""Stage 5: Lắp ráp dữ liệu WikiCrop-KG v5.1 và nạp Neo4j Multi-Label LPG (0 nút cô đơn, 0 dữ kiện thiếu span)."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

from neo4j import GraphDatabase
from neo4j.exceptions import DriverError, Neo4jError

_logger = logging.getLogger(__name__)

from wikicrop_kg.canonicalize.ai_canonicalizer import AiCanonicalizer, CropCluster
from wikicrop_kg.canonicalize.curation_rules import (
    load_curation_v54,
    load_curation_v55,
    load_curation_v56,
    load_curation_v57,
)
from wikicrop_kg.canonicalize.duplicate_detector import detect_duplicate_page_candidates
from wikicrop_kg.canonicalize.edc_canonicalizer import (
    EdcCanonicalizer,
    is_valid_concept_phrase,
    normalize_chemical_ocr_text,
    normalize_concept_surface,
)
from wikicrop_kg.canonicalize.taxonomy_guard import (
    TaxonomyAssessment,
    _normalize_binomial,
    assess_page_taxonomy,
    derive_corpus_crop_alias_map,
    derive_corpus_crop_titles,
    derive_corpus_family_to_order,
    extract_name_variants,
    normalize_taxon_rank_and_name,
    primary_display_name,
)
from wikicrop_kg.canonicalize.trait_families import assign_trait_family
from wikicrop_kg.config import settings
from wikicrop_kg.core.json_utils import norm_vi_key, slugify_vi
from wikicrop_kg.extract.prompts import KNOWLEDGE_PROMPT_VERSION
from wikicrop_kg.extract.schemas import BlockExtractionResult
from wikicrop_kg.graph.embeddings import deterministic_local_embedding
from wikicrop_kg.graph.v53_remediation import (
    apply_curation_v53,
    apply_curation_v56,
    apply_curation_v57,
    apply_v57_post_semantic_edges,
    bridge_pesticide_active_ingredients,
    consolidate_domain_concepts_v54,
    extract_baseline_subject_name,
    finalize_taxon_hierarchy_and_parents,
    infer_relative_comparison_type,
    repair_adverse_thich_hop_voi_edges,
    repair_schema_and_attach_provenance,
    repair_semantic_relationships,
)
from wikicrop_kg.verify.pesticide_safety_gate import (
    assess_pesticide_regulatory_status,
    check_pesticide_safety,
    filter_pesticide_terms,
    is_non_material_phrase,
)
from wikicrop_kg.verify.physics_unit_gate import (
    has_ocr_degree_artifact,
    mark_parallel_conflicts,
    validate_observation_physics_and_units,
)
from wikicrop_kg.verify.span_verifier import verify_and_resolve_spans
from wikicrop_kg.verify.triage_queue import TriageQueue

_SAFE_REL_RE = re.compile(r"^[A-Z][A-Z0-9_]+$")
_BIOCONTROL_PREFIX_RE = re.compile(
    r"^(?:thiên\s+địch|nấm\s+ký\s+sinh|ong\s+ký\s+sinh|vi\s+khuẩn\s+đối\s+kháng|nấm\s+đối\s+kháng)\b",
    re.IGNORECASE,
)

_TAXON_RANKS = (
    ("gioi", "Giới"),
    ("bo", "Bộ"),
    ("ho", "Họ"),
    ("chi", "Chi"),
    ("loai", "Loài"),
)

_KHAI_NIEM_SUBLABELS = frozenset({
    "TinhTrang",
    "SauBenh",
    "SanPhamVatTu",
    "HoatChatDuongChat",
    "GiaiDoanSinhTruong",
    "DieuKienMoiTruong",
    "BoPhanCay",
    "DiaDanh",
    "CongDungSanPham",
    "TaiNguyenGen",
    "TacGiaDonVi",
    "TrieuChung",
})
_DU_KIEN_SUBLABELS = frozenset({
    "QuanSatTinhTrang",
    "HuongDanDacTri",
    "BuocCanhTac",
})
_VARIETY_REANCHOR_OUT_RELS = frozenset({
    "BI_HAI_BOI",
    "KHANG",
    "THICH_HOP_VOI",
    "NHAY_CAM_VOI",
    "THICH_NGHI_TAI",
    "LUAN_CANH_VOI",
    "XEN_CANH_VOI",
    "HO_TRO_CHAN_GIO",
    "DUNG_DE",
    "CUNG_CAP_DUONG_CHAT",
})


def _node_label_expr(lbl: str) -> str:
    """Trả về chuỗi nhãn Cypher hợp lệ (hỗ trợ multi-label mà không sinh dấu `::`)."""
    if lbl in _KHAI_NIEM_SUBLABELS:
        return f"KhaiNiemMien:{lbl}"
    if lbl in _DU_KIEN_SUBLABELS:
        return f"DuKienNongHoc:{lbl}"
    return lbl


@dataclass
class GraphBundle:
    """Toàn bộ node và edge sẵn sàng nạp Neo4j Multi-Label v5.1..v5.5."""

    runs: list[dict[str, Any]] = field(default_factory=list)
    pages: list[dict[str, Any]] = field(default_factory=list)
    categories: list[dict[str, Any]] = field(default_factory=list)
    text_units: list[dict[str, Any]] = field(default_factory=list)
    crop_groups: list[dict[str, Any]] = field(default_factory=list)
    variety_subgroups: list[dict[str, Any]] = field(default_factory=list)
    taxa: list[dict[str, Any]] = field(default_factory=list)
    crops: list[dict[str, Any]] = field(default_factory=list)
    varieties: list[dict[str, Any]] = field(default_factory=list)
    concepts: list[dict[str, Any]] = field(default_factory=list)
    observations: list[dict[str, Any]] = field(default_factory=list)
    pesticide_guidances: list[dict[str, Any]] = field(default_factory=list)
    cultivation_steps: list[dict[str, Any]] = field(default_factory=list)
    communities: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    triage_queue: TriageQueue = field(default_factory=TriageQueue)
    schema_version: str = "wikicrop-v5.4-graphrag"


def _unit_pid(uid: str) -> int | None:
    if uid.startswith("u:"):
        parts = uid.split(":")
        if len(parts) >= 2 and parts[1].isdigit():
            return int(parts[1])
    return None


def _deduplicate_edges(
    edges: list[dict[str, Any]],
    *,
    quarantined_pages: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Gộp các cạnh song song trùng (rel_type, src_label, src_key, dst_label, dst_key) thành 1 cạnh và tích hợp toàn bộ chứng cứ."""

    def _extend_unique(acc: list[str], seen_vals: set[str], value: str) -> None:
        v = str(value or "").strip()
        if v and v not in seen_vals:
            seen_vals.add(v)
            acc.append(v)

    q_pids = quarantined_pages or set()
    buckets: dict[tuple[Any, ...], dict[str, Any]] = {}
    out: list[dict[str, Any]] = []
    for e in edges:
        sig = (
            e["rel_type"],
            e["src_label"],
            e["src_key"],
            e["dst_label"],
            e["dst_key"],
        )
        props = dict(e.get("props") or {})
        u_vals = [*(props.get("evidence_unit_ids") or []), props.get("unit_id") or ""]
        q_vals = [*(props.get("evidence_quotes") or []), props.get("quote") or ""]
        h_vals = [*(props.get("evidence_span_hashes") or []), props.get("span_hash") or ""]

        if sig not in buckets:
            state: dict[str, Any] = {
                "edge": {**e, "props": dict(props)},
                "unit_ids": [],
                "unit_seen": set(),
                "quotes": [],
                "quote_seen": set(),
                "hashes": [],
                "hash_seen": set(),
                "qualifiers": [],
                "qual_seen": set(),
                "clean_items": [],
                "q_items": [],
                "primary_quoted_unit_id": "",
                "primary_quoted_span_hash": "",
                "has_non_inferred": not bool(props.get("inferred_page_context")),
            }
            p_uid = str(props.get("unit_id") or (u_vals[0] if u_vals else "")).strip()
            p_pid = _unit_pid(p_uid) or (int(props["source_page_id"]) if str(props.get("source_page_id") or "").isdigit() else None)
            if p_uid:
                item_rec = (
                    p_uid,
                    str(props.get("quote") or ""),
                    str(props.get("span_hash") or ""),
                )
                if p_pid in q_pids or props.get("source_quarantined"):
                    state["q_items"].append(item_rec)
                else:
                    state["clean_items"].append(item_rec)
            for u in u_vals:
                _extend_unique(state["unit_ids"], state["unit_seen"], u)
            for q in q_vals:
                _extend_unique(state["quotes"], state["quote_seen"], q)
            for h in h_vals:
                _extend_unique(state["hashes"], state["hash_seen"], h)
            if state["quotes"] and not state["primary_quoted_unit_id"]:
                state["primary_quoted_unit_id"] = str(props.get("unit_id") or (state["unit_ids"][0] if state["unit_ids"] else ""))
                state["primary_quoted_span_hash"] = str(props.get("span_hash") or (state["hashes"][0] if state["hashes"] else ""))
            qtxt = str(props.get("qualifier_text") or "").strip()
            if qtxt:
                nk = norm_vi_key(qtxt)
                state["qual_seen"].add(nk or qtxt)
                state["qualifiers"].append(qtxt)
            buckets[sig] = state
            out.append(state["edge"])
        else:
            state = buckets[sig]
            merged_props = state["edge"]["props"]
            p_uid = str(props.get("unit_id") or (u_vals[0] if u_vals else "")).strip()
            p_pid = _unit_pid(p_uid) or (int(props["source_page_id"]) if str(props.get("source_page_id") or "").isdigit() else None)
            if p_uid:
                item_rec = (
                    p_uid,
                    str(props.get("quote") or ""),
                    str(props.get("span_hash") or ""),
                )
                if p_pid in q_pids or props.get("source_quarantined"):
                    state["q_items"].append(item_rec)
                else:
                    state["clean_items"].append(item_rec)
            had_quote_before = bool(state["quotes"])
            for u in u_vals:
                _extend_unique(state["unit_ids"], state["unit_seen"], u)
            for q in q_vals:
                _extend_unique(state["quotes"], state["quote_seen"], q)
            for h in h_vals:
                _extend_unique(state["hashes"], state["hash_seen"], h)
            if not had_quote_before and state["quotes"] and not state["primary_quoted_unit_id"]:
                state["primary_quoted_unit_id"] = str(props.get("unit_id") or "")
                state["primary_quoted_span_hash"] = str(props.get("span_hash") or "")
            qtxt = str(props.get("qualifier_text") or "").strip()
            if qtxt:
                nk = norm_vi_key(qtxt) or qtxt
                if nk not in state["qual_seen"]:
                    state["qual_seen"].add(nk)
                    state["qualifiers"].append(qtxt)
            if not props.get("inferred_page_context"):
                state["has_non_inferred"] = True
            for k, v in props.items():
                if k in {
                    "unit_id",
                    "quote",
                    "span_hash",
                    "qualifier_text",
                    "evidence_unit_ids",
                    "evidence_quotes",
                    "evidence_span_hashes",
                    "evidence_count",
                    "inferred_page_context",
                    "source_quarantined",
                }:
                    continue
                if k not in merged_props or merged_props[k] in ("", None, []):
                    merged_props[k] = v

    for state in buckets.values():
        merged_props = state["edge"]["props"]
        if state["clean_items"] and state["q_items"]:
            c_units: list[str] = []
            c_u_seen: set[str] = set()
            c_quotes: list[str] = []
            c_q_seen: set[str] = set()
            c_hashes: list[str] = []
            c_h_seen: set[str] = set()
            for cu, cq, ch in state["clean_items"]:
                _extend_unique(c_units, c_u_seen, cu)
                _extend_unique(c_quotes, c_q_seen, cq)
                _extend_unique(c_hashes, c_h_seen, ch)
            if c_units:
                state["unit_ids"] = c_units
                state["quotes"] = c_quotes
                state["hashes"] = c_hashes
                state["primary_quoted_unit_id"] = c_units[0]
                state["primary_quoted_span_hash"] = c_hashes[0] if c_hashes else ""
                merged_props["source_quarantined"] = False
                if _unit_pid(c_units[0]) is not None:
                    merged_props["source_page_id"] = _unit_pid(c_units[0])
        elif state["q_items"] and not state["clean_items"]:
            merged_props["source_quarantined"] = True

        has_ev = bool(state["unit_ids"] or state["quotes"] or state["hashes"])
        if has_ev:
            if state["unit_ids"]:
                merged_props["unit_id"] = state["primary_quoted_unit_id"] or state["unit_ids"][0]
                merged_props["evidence_unit_ids"] = state["unit_ids"]
            if state["quotes"]:
                merged_props["quote"] = state["quotes"][0]
                merged_props["evidence_quotes"] = state["quotes"]
            else:
                merged_props.pop("quote", None)
                merged_props.pop("evidence_quotes", None)
            if state["hashes"]:
                merged_props["span_hash"] = state["primary_quoted_span_hash"] or state["hashes"][0]
                merged_props["evidence_span_hashes"] = state["hashes"]
            merged_props["evidence_count"] = max(
                len(state["hashes"]),
                len(state["quotes"]),
                len(state["unit_ids"]),
            )
            merged_props.pop("inferred_page_context", None)
        elif state["has_non_inferred"]:
            merged_props.pop("inferred_page_context", None)
        if state["qualifiers"]:
            merged_props["qualifier_text"] = " ; ".join(state["qualifiers"])
    return out


def _add_edge(
    edges: list[dict[str, Any]],
    rel_type: str,
    src_label: str,
    src_key_field: str,
    src_key: Any,
    dst_label: str,
    dst_key_field: str,
    dst_key: Any,
    props: dict[str, Any] | None = None,
) -> None:
    if not _SAFE_REL_RE.match(rel_type):
        raise ValueError(f"Unsafe Cypher relationship type: {rel_type}")
    edges.append({
        "rel_type": rel_type,
        "src_label": src_label,
        "src_key_field": src_key_field,
        "src_key": src_key,
        "dst_label": dst_label,
        "dst_key_field": dst_key_field,
        "dst_key": dst_key,
        "props": dict(props or {}),
    })


_RANK_ATTR_MAP = {
    "bo": "bo",
    "bộ": "bo",
    "ho": "ho",
    "họ": "ho",
    "chi": "chi",
    "loai": "loai",
    "loài": "loai",
}


def _strip_generic_prefix(text: str, prefix: str) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned or not prefix:
        return cleaned
    stripped = re.sub(rf"^{re.escape(prefix)}\s+", "", cleaned, flags=re.IGNORECASE).strip()
    return stripped or cleaned


def _compact_code_key(text: str) -> str:
    """Chuẩn hóa mã giống chứa chữ số (vd 'Ab05-08' -> 'ab0508', 'OM 4900' -> 'om4900', 'Bắc Thơm số 7' -> 'bacthom7')."""
    no_so = re.sub(r"\bsố\s+(?=\d)", "", (text or "").strip(), flags=re.IGNORECASE)
    nk = norm_vi_key(no_so)
    compact = re.sub(r"[\s\-_/]+", "", nk)
    return compact if len(compact) >= 3 and any(ch.isdigit() for ch in compact) else ""


def _strip_variety_so(text: str) -> str:
    """Chuẩn hóa từ 'số' đứng ngay trước chữ số trong tên giống ('Bắc Thơm số 7' -> 'Bắc Thơm 7')."""
    return re.sub(r"\bsố\s+(?=\d)", "", re.sub(r"\s+", " ", (text or "").strip()), flags=re.IGNORECASE).strip()


def _sanitize_neo4j_props(props: dict[str, Any]) -> dict[str, Any]:
    """Đảm bảo mọi property truyền vào Neo4j là scalar hoặc list đồng nhất hợp lệ (chống CypherTypeError)."""
    out: dict[str, Any] = {}
    for k, v in props.items():
        if v is None or isinstance(v, (str, bool, int, float)):
            out[k] = v
        elif isinstance(v, dict):
            out[k] = json.dumps(v, ensure_ascii=False, sort_keys=True)
        elif isinstance(v, (list, tuple, set)):
            items = [x for x in v if x is not None]
            if not items:
                out[k] = []
            elif all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in items) or all(
                isinstance(x, bool) for x in items
            ):
                out[k] = list(items)
            else:
                out[k] = [
                    json.dumps(x, ensure_ascii=False, sort_keys=True) if isinstance(x, dict) else str(x)
                    for x in items
                ]
        else:
            out[k] = str(v)
    return out


def _disambiguate_key(base_key: str, norm: str, seen: dict[str, set[str]]) -> str:
    """Keep readable slugs unless distinct normalized names share the same slug."""
    norms = seen.setdefault(base_key, set())
    norms.add(norm)
    canonical_norm = min(norms)
    if norm == canonical_norm:
        return base_key
    return f"{base_key}__{hashlib.sha256(norm.encode('utf-8')).hexdigest()[:6]}"


def _tier1_rank_value(assessment: Any, rank: str, fallback: str) -> str:
    """Read fixed taxonomy ranks across dict/list/object TaxonomyAssessment variants."""
    fixes = getattr(assessment, "tier1_fixes", None)
    keys = (rank, rank.lower(), "Bộ" if rank == "Bo" else "Họ")
    if isinstance(fixes, dict):
        tier1 = fixes.get("tier1_auto", fixes.get("auto_fixes", []))
        if isinstance(tier1, dict):
            tier1 = [tier1]
        if isinstance(tier1, (list, tuple)):
            for fix in tier1:
                after = fix.get("after") if isinstance(fix, dict) else None
                if isinstance(after, dict):
                    for key in keys:
                        if after.get(key):
                            return str(after[key])
        for key in keys:
            value = fixes.get(key)
            if value:
                return str(value)
    elif isinstance(fixes, (list, tuple)):
        for fix in fixes:
            getter = fix.get if isinstance(fix, dict) else lambda key, default=None, item=fix: getattr(item, key, default)
            after = getter("after", {}) or {}
            for key in keys:
                value = after.get(key) if isinstance(after, dict) else None
                if value:
                    return str(value)
            fix_rank = getter("rank", getter("field", getter("key", "")))
            if norm_vi_key(str(fix_rank)) in {norm_vi_key(rank), norm_vi_key("Bộ" if rank == "Bo" else "Họ")}:
                value = getter("value", getter("fixed_value", getter("corrected", "")))
                if value:
                    return str(value)
    for key in keys:
        value = getattr(fixes, key, None) if fixes is not None else None
        if value:
            return str(value)
    return str(fallback or "")


def _resolve_extracted_taxon_info(
    ent_ten: str,
    ent_attrs: dict[str, Any],
    taxa_map: dict[str, dict[str, Any]],
    *,
    default_genus: str = "",
) -> dict[str, str]:
    """Xác định cấp bậc (Bo/Ho/Chi/Loai) cho PhanLoaiSinhHoc: ưu tiên attributes -> taxa_map -> danh pháp Latinh (chặn clade/Việt/Tông)."""
    clean_ten = re.sub(r"\s+", " ", (ent_ten or "").strip())
    has_non_ascii = bool(re.search(r"[^\x00-\x7F]", clean_ten))
    tinfo: dict[str, str] = {}
    for k in ("bo", "ho", "chi", "loai", "ncbi_txid"):
        v = str(ent_attrs.get(k) or "").strip()
        if not v:
            continue
        if k == "ncbi_txid":
            tinfo[k] = v
            continue
        norm_pair = normalize_taxon_rank_and_name(k, v, default_genus=default_genus or str(ent_attrs.get("chi") or ""))
        if norm_pair:
            tinfo[norm_pair[0].lower()] = norm_pair[1]
    if any(tinfo.get(k) for k in ("bo", "ho", "chi", "loai")):
        return tinfo

    if has_non_ascii:
        return {}

    norm_bin = _normalize_binomial(clean_ten, default_genus=default_genus)
    if norm_bin and " " in norm_bin:
        clean_ten = norm_bin

    rank_raw = norm_vi_key(str(ent_attrs.get("rank") or ""))
    if rank_raw in _RANK_ATTR_MAP:
        mapped_rk = _RANK_ATTR_MAP[rank_raw]
        norm_pair = normalize_taxon_rank_and_name(mapped_rk, clean_ten, default_genus=default_genus)
        if norm_pair:
            tinfo[norm_pair[0].lower()] = norm_pair[1]
        return tinfo

    norm_ten = norm_vi_key(clean_ten)
    for tnode in taxa_map.values():
        if norm_vi_key(tnode.get("ten", "")) == norm_ten:
            rk = (tnode.get("rank") or "").lower()
            if rk in {"bo", "ho", "chi", "loai"}:
                norm_pair = normalize_taxon_rank_and_name(rk, clean_ten, default_genus=default_genus)
                if norm_pair:
                    tinfo[norm_pair[0].lower()] = norm_pair[1]
                return tinfo

    low = clean_ten.lower()
    tokens = clean_ten.split()
    inferred_rk = ""
    if len(tokens) == 1 and low.endswith("ales"):
        inferred_rk = "Bo"
    elif len(tokens) == 1 and (low.endswith("aceae") or low in {"gramineae", "leguminosae", "cruciferae", "compositae", "umbelliferae", "labiatae", "palmae", "guttiferae"}):
        inferred_rk = "Ho"
    elif len(tokens) >= 2 and norm_bin and " " in norm_bin:
        inferred_rk = "Loai"
    elif len(tokens) == 1 and re.fullmatch(r"[A-Z][a-z]{2,24}", clean_ten):
        inferred_rk = "Chi"
    if inferred_rk:
        norm_pair = normalize_taxon_rank_and_name(inferred_rk, clean_ten, default_genus=default_genus)
        if norm_pair:
            tinfo[norm_pair[0].lower()] = norm_pair[1]
    return tinfo


def _extract_slash_variants(name: str) -> list[str]:
    clean = re.sub(r"\s+", " ", (name or "").strip())
    if not clean:
        return []
    out = [clean]
    if "/" in clean:
        for part in clean.split("/"):
            p = part.strip()
            if p and p not in out:
                out.append(p)
    return out


def _is_generic_plant_part(
    part_ten: str,
    crop_names: set[str],
    *,
    is_variety_page: bool,
    variety_names: set[str],
) -> bool:
    """Xác định BoPhanCay có phải bộ phận chung chưa gắn định danh loài/giống (0 whitelist)."""
    norm_part = norm_vi_key(part_ten)
    if not norm_part:
        return True

    def _contains_name(haystack: str, names: set[str]) -> bool:
        padded = f" {haystack} "
        return any(len(nm) >= 2 and f" {nm} " in padded for nm in names)

    if is_variety_page:
        return not _contains_name(norm_part, variety_names)
    return not _contains_name(norm_part, crop_names)


def _finalize_node_names_and_description(node: dict[str, Any], alias_pool: set[str]) -> None:
    """Gắn mảng cach_goi (khử trùng lặp không phân biệt hoa/thường), aliases và mô tả liệt kê các cách gọi."""
    main_ten = (node.get("ten") or "").strip()
    main_cf = main_ten.casefold()
    seen_cf: dict[str, str] = {main_cf: main_ten} if main_ten else {}
    for a in sorted(alias_pool):
        cleaned = re.sub(r"\s+", " ", (a or "").strip())
        if not cleaned:
            continue
        cf = cleaned.casefold()
        if cf in seen_cf:
            if cf != main_cf and seen_cf[cf].islower() and not cleaned.islower():
                seen_cf[cf] = cleaned
            continue
        seen_cf[cf] = cleaned

    cach_goi = sorted(v for k, v in seen_cf.items() if k != main_cf)
    node["cach_goi"] = cach_goi
    node["aliases"] = list(cach_goi)
    if cach_goi:
        extra = f"Các cách gọi khác: {', '.join(cach_goi)}."
        prev = (node.get("mo_ta") or "").strip()
        node["mo_ta"] = f"{prev} {extra}".strip() if prev and extra not in prev else extra
    else:
        node.setdefault("mo_ta", "")


def _merge_crops_union_find(
    crops_map: dict[str, dict[str, Any]],
    crop_aliases_map: dict[str, set[str]],
    crop_taxon_meta: dict[str, tuple[str, str]],  # ckey -> (family_low, species_low)
    edges: list[dict[str, Any]],
    ai_crop_clusters: list[CropCluster] | None = None,
) -> None:
    """
    Hợp nhất các node :CayTrong đồng nghĩa bằng Union-Find hoàn toàn theo dữ liệu & AI:
    - Rào chắn đồng âm sinh học (Family Homonym Barrier): không bao giờ gộp 2 cây khác Họ thực vật.
    - Tự động gộp qua chuỗi alias/tên trùng nhau (bao gồm aliases do LLM trích), cùng Loài + tên giao nhau,
      hoặc cụm đồng nghĩa do AiCanonicalizer trả về.
    """
    keys = list(crops_map.keys())
    if len(keys) <= 1 and not ai_crop_clusters:
        return

    parent = {k: k for k in keys}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _can_merge(k1: str, k2: str, *, allow_diff_species: bool = False) -> bool:
        r1, r2 = _find(k1), _find(k2)
        if r1 == r2:
            return False
        fam1, sp1 = crop_taxon_meta.get(r1, ("", ""))
        fam2, sp2 = crop_taxon_meta.get(r2, ("", ""))
        if fam1 and fam2 and fam1 != fam2:
            return False
        return not (not allow_diff_species and sp1 and sp2 and sp1 != sp2)

    def _union(k1: str, k2: str, *, allow_diff_species: bool = False) -> None:
        if k1 not in parent or k2 not in parent:
            return
        if not _can_merge(k1, k2, allow_diff_species=allow_diff_species):
            return
        r1, r2 = _find(k1), _find(k2)
        fam1, sp1 = crop_taxon_meta.get(r1, ("", ""))
        fam2, sp2 = crop_taxon_meta.get(r2, ("", ""))
        # Ưu tiên giữ khóa có loài chuẩn và không phải ':extracted' / ':unknown'
        def _rank(k: str) -> tuple[int, int, int]:
            return (
                0 if k.endswith((":extracted", ":unknown")) else 1,
                1 if crop_taxon_meta.get(k, ("", ""))[1] else 0,
                -len(k),
            )
        if _rank(r2) > _rank(r1):
            r1, r2 = r2, r1
        parent[r2] = r1
        crop_taxon_meta[r1] = (fam1 or fam2, sp1 or sp2)

    # 1) Alias closure (giữ dấu tiếng Việt, chỉ gộp khi không vi phạm Family Homonym Barrier và không khác Loài cụ thể)
    by_norm_name: dict[str, list[str]] = {}
    for k in keys:
        names = {crops_map[k]["ten"], *crop_aliases_map.get(k, set())}
        for nm in names:
            for var in extract_name_variants(nm):
                nk = norm_vi_key(var)
                if len(nk) >= 2:
                    by_norm_name.setdefault(nk, []).append(k)
    for k_list in by_norm_name.values():
        # Tránh nuốt nút cấp Chi (sp == '') ngẫu nhiên vào 1 loài khi cùng tên có >= 2 loài khác nhau cùng Họ
        distinct_sp = {crop_taxon_meta.get(k, ("", ""))[1] for k in k_list if k in parent and crop_taxon_meta.get(k, ("", ""))[1]}
        multi_species_same_name = len(distinct_sp) > 1
        for i, left in enumerate(k_list):
            for right in k_list[i + 1 :]:
                if multi_species_same_name:
                    sp_l = crop_taxon_meta.get(left, ("", ""))[1]
                    sp_r = crop_taxon_meta.get(right, ("", ""))[1]
                    if bool(sp_l) != bool(sp_r):
                        continue
                _union(left, right, allow_diff_species=False)

    # 2) Same concrete botanical species + overlapping word token
    by_species: dict[str, list[str]] = {}
    for k in keys:
        _fam, sp = crop_taxon_meta.get(k, ("", ""))
        if sp and " " in sp:
            by_species.setdefault(sp, []).append(k)
    for sp_keys in by_species.values():
        if len(sp_keys) > 1:
            # Gộp khi có chung ít nhất 1 biến thể/token hoặc từ đồng nghĩa
            for i in range(len(sp_keys)):
                for j in range(i + 1, len(sp_keys)):
                    ka, kb = sp_keys[i], sp_keys[j]
                    toks_a = {norm_vi_key(v) for v in extract_name_variants(crops_map[ka]["ten"])} | {
                        norm_vi_key(a) for a in crop_aliases_map.get(ka, set())
                    }
                    toks_b = {norm_vi_key(v) for v in extract_name_variants(crops_map[kb]["ten"])} | {
                        norm_vi_key(a) for a in crop_aliases_map.get(kb, set())
                    }
                    if toks_a & toks_b:
                        _union(ka, kb, allow_diff_species=False)

    # 3) Cụm đồng nghĩa được AiCanonicalizer quyết định (đã kiểm Family Homonym Barrier, cho phép gộp khác loài cùng Họ)
    cluster_preferred: dict[str, tuple[str, list[str]]] = {}
    if ai_crop_clusters:
        for cl in ai_crop_clusters:
            valid_members = [m for m in cl.member_keys if m in parent]
            if len(valid_members) >= 1:
                anchor = valid_members[0]
                for other in valid_members[1:]:
                    _union(anchor, other, allow_diff_species=True)
                root = _find(anchor)
                if all(_find(m) == root for m in valid_members):
                    cluster_preferred[root] = (cl.canonical_ten, cl.cach_goi)

    # Hợp nhất dữ liệu & viết lại các cạnh trỏ tới CayTrong
    remap: dict[str, str] = {k: _find(k) for k in keys}
    for k, root in remap.items():
        if k == root:
            continue
        aliases_root = crop_aliases_map.setdefault(root, set())
        aliases_root.add(crops_map[k]["ten"])
        aliases_root.update(crop_aliases_map.get(k, set()))
        crops_map.pop(k, None)

    for root, (canon_ten, extra_cg) in cluster_preferred.items():
        if root in crops_map:
            old_ten = crops_map[root]["ten"]
            aliases_root = crop_aliases_map.setdefault(root, set())
            if old_ten != canon_ten:
                aliases_root.add(old_ten)
            crops_map[root]["ten"] = canon_ten
            aliases_root.update(extra_cg)

    for e in edges:
        if e["src_label"] == "CayTrong" and e["src_key_field"] == "crop_key" and e["src_key"] in remap:
            e["src_key"] = remap[e["src_key"]]
        if e["dst_label"] == "CayTrong" and e["dst_key_field"] == "crop_key" and e["dst_key"] in remap:
            e["dst_key"] = remap[e["dst_key"]]
    edges[:] = [
        e for e in edges
        if not (e["src_label"] == e["dst_label"] and e["src_key"] == e["dst_key"])
    ]


def assemble_graph_bundle(
    pages_meta: list[dict[str, Any]],
    text_units: list[dict[str, Any]],
    extracted_records: list[dict[str, Any]],
    *,
    run_id: str = "wikicrop-run-v5.4",
    embed_fn: Callable[[str, int], list[float]] | None = None,
    embed_batch_fn: Callable[[list[str]], list[list[float]]] | None = None,
    embedding_dim: int | None = None,
    embedding_backend: str | None = None,
    embedding_model: str | None = None,
    filter_page_ids: set[int] | None = None,
    ai_crop_clusters: list[CropCluster] | None = None,
    ai_concept_map: dict[tuple[str, str], dict[str, Any]] | None = None,
    extra_triage_findings: list[dict[str, Any]] | None = None,
    ai_non_crop_actions: list[dict[str, Any]] | None = None,
    schema_version: str | None = None,
    curation_path: Any = None,
) -> GraphBundle:
    """
    Hợp nhất Stage 1..4 thành GraphBundle chuẩn WikiCrop-KG v5.1..v5.5:
    - 0 nút cô đơn (mỗi :PhanLoaiSinhHoc nối chuỗi Plantae -> Bo -> Ho -> Chi -> Loai; mỗi thực thể đều có liên kết domain + nguồn)
    - 0 dữ kiện thiếu CHUNG_MINH_BOI hoặc TAO_BOI (:PhienChay)
    - 0 thuộc tính tắt trên :GiongCay (F-16)
    """
    is_v57 = (schema_version == "wikicrop-v5.7-graphrag") or (
        schema_version is None and ("v5.7" in (run_id or "").lower() or "v57" in (run_id or "").lower())
    )
    is_v56_exact = (schema_version == "wikicrop-v5.6-graphrag") or (
        schema_version is None and ("v5.6" in (run_id or "").lower() or "v56" in (run_id or "").lower())
    )
    is_v56 = is_v56_exact or is_v57
    is_v55 = (schema_version == "wikicrop-v5.5-graphrag") or (
        schema_version is None and ("v5.5" in (run_id or "").lower() or "v55" in (run_id or "").lower())
    )
    is_v55_or_v56 = is_v55 or is_v56
    eff_schema_version = schema_version or (
        "wikicrop-v5.7-graphrag"
        if is_v57
        else (
            "wikicrop-v5.6-graphrag"
            if is_v56
            else ("wikicrop-v5.5-graphrag" if is_v55 else "wikicrop-v5.4-graphrag")
        )
    )

    extracted_records = sorted(
        extracted_records,
        key=lambda r: (int(r.get("page_id") or 0), str(r.get("block_id") or "")),
    )
    dim = embedding_dim or settings.embedding_dim
    embedder = embed_fn or (lambda text, d=dim: deterministic_local_embedding(text, d, nonzero_fallback=True))
    bundle = GraphBundle(schema_version=eff_schema_version)
    triage = bundle.triage_queue
    if extra_triage_findings:
        triage.extend(extra_triage_findings)
    edc = EdcCanonicalizer(ai_concept_map=ai_concept_map)

    # Collect redirect aliases from all pages before filtering redirects out
    redirect_aliases_by_target: dict[str, set[str]] = {}
    for p in pages_meta:
        if p.get("page_type") == "redirect" and p.get("redirect_target"):
            tgt_norm = p["redirect_target"].replace("_", " ").strip().lower()
            redirect_aliases_by_target.setdefault(tgt_norm, set()).update(_extract_slash_variants(p["title"]))

    active_pages = [
        p for p in pages_meta
        if p.get("page_type") not in {"redirect", "junk"}
        and (filter_page_ids is None or p["page_id"] in filter_page_ids)
    ]
    active_pids = {p["page_id"] for p in active_pages}

    # Duplicate candidates go to Tier 2 triage
    triage.extend(detect_duplicate_page_candidates(active_pages))

    units_by_pid: dict[int, list[dict[str, Any]]] = {}
    units_by_id: dict[str, str] = {}
    active_units: list[dict[str, Any]] = []
    for u in text_units:
        if u["page_id"] not in active_pids:
            continue
        units_by_pid.setdefault(u["page_id"], []).append(u)
        units_by_id[u["unit_id"]] = u["clean_text"]
        active_units.append(u)

    if active_units:
        if embed_batch_fn is not None:
            vectors = embed_batch_fn([u["clean_text"] for u in active_units])
            if len(vectors) != len(active_units):
                raise ValueError(f"embed_batch_fn returned {len(vectors)} vectors for {len(active_units)} units")
        else:
            vectors = [embedder(u["clean_text"], dim) for u in active_units]
        for u, vec in zip(active_units, vectors, strict=True):
            bundle.text_units.append({**u, "embedding": vec})

    # Order chains between consecutive TextUnits in same page
    for pid, p_units in units_by_pid.items():
        p_units_sorted = sorted(p_units, key=lambda x: x["order_index"])
        for u in p_units_sorted:
            _add_edge(bundle.edges, "CO_DOAN_VAN", "TaiLieuNguon", "page_id", pid, "DoanVanBan", "unit_id", u["unit_id"])
        for a, b in pairwise(p_units_sorted):
            _add_edge(bundle.edges, "DOAN_TIEP_THEO", "DoanVanBan", "unit_id", a["unit_id"], "DoanVanBan", "unit_id", b["unit_id"])

    # Provenance Run nodes (:PhienChay)
    bundle.runs.append({
        "run_id": run_id,
        "schema_version": eff_schema_version,
        "model": settings.agy_model_pass1,
        "embedding_backend": embedding_backend or settings.embedding_backend,
        "embedding_model": embedding_model or settings.embedding_model,
        "embedding_dim": int(dim),
        "prompt_version": KNOWLEDGE_PROMPT_VERSION,
        "status": "completed",
        "loaded_at": time.time(),
    })

    # Root Plantae kingdom anchors biological taxonomy so all crops form one connected domain graph
    taxa_map: dict[str, dict[str, Any]] = {
        "taxon:plantae": {"taxon_key": "taxon:plantae", "rank": "Gioi", "ten": "Plantae (Thực vật)", "ncbi_txid": "33090"},
    }
    taxon_first_pid: dict[str, int] = {}
    group_first_pid: dict[str, int] = {}
    subgroup_first_pid: dict[str, int] = {}
    variety_first_pid: dict[str, int] = {}
    group_aliases_map: dict[str, set[str]] = {}
    crop_groups_map: dict[str, dict[str, Any]] = {}
    variety_subgroups_map: dict[str, dict[str, Any]] = {}
    crops_map: dict[str, dict[str, Any]] = {}
    varieties_map: dict[str, dict[str, Any]] = {}
    categories_map: dict[str, dict[str, Any]] = {}
    cur_path_str = str(curation_path) if curation_path else None
    cur_v53 = (
        load_curation_v57(cur_path_str)
        if is_v57
        else (
            load_curation_v56(cur_path_str)
            if is_v56
            else (load_curation_v55(cur_path_str) if is_v55 else load_curation_v54(cur_path_str))
        )
    )
    infobox_sanitization: dict[int, dict[str, Any]] = dict(cur_v53.get("infobox_taxon_sanitization") or {})
    if infobox_sanitization:
        sanitized_pages: list[dict[str, Any]] = []
        for p in active_pages:
            spec = infobox_sanitization.get(int(p["page_id"]))
            if not spec:
                sanitized_pages.append(p)
                continue
            p_copy = dict(p)
            inf = dict(p.get("infobox") or {})
            ov_tax = spec.get("override_taxon") or {}
            drop_loai = {norm_vi_key(x) for x in (spec.get("drop_ten_loai") or ())}
            if spec.get("drop_infobox_taxon") or (inf.get("TenLoai") and norm_vi_key(str(inf.get("TenLoai") or "")) in drop_loai):
                if ov_tax:
                    inf["Bo"] = ov_tax.get("bo", inf.get("Bo", ""))
                    inf["Ho"] = ov_tax.get("ho", inf.get("Ho", ""))
                    inf["Chi"] = ov_tax.get("chi", inf.get("Chi", ""))
                    inf["TenLoai"] = ov_tax.get("loai", "")
                else:
                    inf.pop("TenLoai", None)
            if spec.get("override_parent_crop_ten"):
                inf["TenCayTrong"] = spec["override_parent_crop_ten"]
            p_copy["infobox"] = inf
            sanitized_pages.append(p_copy)
        active_pages = sanitized_pages
    nhom_canon_map = cur_v53["nhom_alias_to_canon"]
    _ambiguous_nhom_norms = {"đậu", "hoa", "rau", "hướng dẫn chung", "cây trồng nông nghiệp"}
    curation_nhom_filtered = {
        nk: entry
        for nk, entry in nhom_canon_map.items()
        if len(nk) >= 4 and nk not in _ambiguous_nhom_norms
    }
    intro_nhom_re = (
        re.compile(
            r"(?:là\s+(?:một\s+)?(?:loài|loại|nhóm|giống)?\s*|thuộc\s+nhóm\s+)("
            + "|".join(re.escape(k) for k in sorted(curation_nhom_filtered, key=len, reverse=True))
            + r")(?!\w)"
        )
        if curation_nhom_filtered
        else None
    )
    intro_texts_by_pid: dict[int, list[str]] = {
        p_id: [
            str(u.get("clean_text") or "")
            for u in p_units
            if int(u.get("unit_index", u.get("order_index", 0)) or 0) <= 2 and u.get("clean_text")
        ]
        for p_id, p_units in units_by_pid.items()
    }
    quarantined_forbidden_aliases: dict[int, set[str]] = cur_v53.get("quarantined_forbidden_aliases") or {}

    def _resolve_canonical_group(raw_ten: str, slug_src: str | None = None) -> tuple[str, str]:
        bare = _strip_generic_prefix(raw_ten, "nhóm")
        canon = nhom_canon_map.get(norm_vi_key(bare)) or nhom_canon_map.get(norm_vi_key(raw_ten))
        if canon:
            if bare and bare != canon["ten"]:
                group_aliases_map.setdefault(canon["key"], set()).add(bare)
            return canon["key"], canon["ten"]
        gkey_local = _disambiguate_key(f"group:{slugify_vi(slug_src or bare)}", norm_vi_key(bare), collision_norms if "collision_norms" in locals() else {})
        return gkey_local, bare

    def _ensure_taxon_hierarchy(
        tax_info: dict[str, str],
        *,
        attach_plantae: bool = True,
        source_pid: int | None = None,
    ) -> str:
        parent_key = "taxon:plantae"
        normalized_levels: dict[str, str] = {}
        default_gen = str(tax_info.get("chi") or "").strip()
        for raw_rk, raw_val in (
            ("Bo", tax_info.get("bo", "")),
            ("Ho", tax_info.get("ho", "")),
            ("Chi", tax_info.get("chi", "")),
            ("Loai", tax_info.get("loai", "")),
        ):
            if not raw_val or not raw_val.strip():
                continue
            norm_pair = normalize_taxon_rank_and_name(raw_rk, raw_val, default_genus=default_gen)
            if norm_pair:
                normalized_levels[norm_pair[0]] = norm_pair[1]
                if norm_pair[0] == "Chi" and not default_gen:
                    default_gen = norm_pair[1]
        chain_levels = [
            (rk, normalized_levels[rk])
            for rk in ("Bo", "Ho", "Chi", "Loai")
            if rk in normalized_levels
        ]
        leaf_key = parent_key
        for rank_name, val in chain_levels:
            clean_val = val.strip()
            if not clean_val:
                continue
            tkey = f"taxon:{rank_name.lower()}:{slugify_vi(clean_val)}"
            if tkey not in taxa_map:
                taxa_map[tkey] = {
                    "taxon_key": tkey,
                    "rank": rank_name,
                    "ten": clean_val,
                    "ncbi_txid": tax_info.get("ncbi_txid", "") if rank_name == "Loai" else "",
                }
            if source_pid is not None:
                taxon_first_pid.setdefault(tkey, source_pid)
            if parent_key != "taxon:plantae" or attach_plantae:
                _add_edge(
                    bundle.edges,
                    "BAO_GOM",
                    "PhanLoaiSinhHoc",
                    "taxon_key",
                    parent_key,
                    "PhanLoaiSinhHoc",
                    "taxon_key",
                    tkey,
                    {"provenance": "taxonomy_backbone"},
                )
            parent_key = tkey
            leaf_key = tkey
        return leaf_key

    # Two-pass Layer 1 baseline (100% phi-whitelist):
    known_crop_titles = derive_corpus_crop_titles(active_pages)
    crop_alias_map = derive_corpus_crop_alias_map(active_pages)
    family_to_order_map = derive_corpus_family_to_order(active_pages)
    crop_genus_by_title = {
        p["title"]: (p.get("infobox") or {}).get("Chi", "").strip()
        for p in active_pages
        if (p.get("infobox_type") == "InfoPlant1" or p.get("entity_scope") == "species_taxon")
        and (p.get("infobox") or {}).get("Chi", "").strip()
    }
    crop_family_by_title = {
        p["title"]: (p.get("infobox") or {}).get("Ho", "").strip()
        for p in active_pages
        if (p.get("infobox_type") == "InfoPlant1" or p.get("entity_scope") == "species_taxon")
        and (p.get("infobox") or {}).get("Ho", "").strip()
    }
    assessment_by_pid: dict[int, TaxonomyAssessment] = {}
    norm_to_known_crop_keys: dict[str, set[str]] = {}
    norm_alias_to_crop_keys: dict[str, set[str]] = {}
    for p in active_pages:
        pid = p["page_id"]
        body_concat = "\n".join(u["clean_text"] for u in units_by_pid.get(pid, []))
        tax_assess = assess_page_taxonomy(
            p,
            body_text=body_concat,
            known_crop_titles=known_crop_titles,
            crop_alias_map=crop_alias_map,
            family_to_order_map=family_to_order_map,
            crop_genus_by_title=crop_genus_by_title,
            crop_family_by_title=crop_family_by_title,
        )
        spec_san = infobox_sanitization.get(pid)
        if spec_san:
            ov_tax_s = spec_san.get("override_taxon") or {}
            if spec_san.get("override_parent_crop_ten"):
                ov_parent = str(spec_san["override_parent_crop_ten"]).strip()
                ov_slug = slugify_vi(ov_parent)
                ov_loai = str(ov_tax_s.get("loai") or tax_assess.primary_species or "unknown")
                tax_assess.crop_ten = ov_parent
                tax_assess.crop_slug = ov_slug
                tax_assess.crop_key = str(spec_san.get("override_parent_crop_key") or f"crop:{ov_slug}:{slugify_vi(ov_loai)}")
                tax_assess.variety_key = f"variety:{ov_slug}:{slugify_vi(primary_display_name(p['title']))}"
            elif spec_san.get("override_crop_key") or spec_san.get("override_crop_ten"):
                if spec_san.get("override_crop_ten"):
                    tax_assess.crop_ten = str(spec_san["override_crop_ten"]).strip()
                    tax_assess.crop_slug = slugify_vi(tax_assess.crop_ten)
                ov_loai = str(ov_tax_s.get("loai") or tax_assess.primary_species or "unknown")
                tax_assess.crop_key = str(spec_san.get("override_crop_key") or f"crop:{tax_assess.crop_slug}:{slugify_vi(ov_loai)}")
                tax_assess.variety_key = None
        assessment_by_pid[pid] = tax_assess
        triage.extend(tax_assess.auto_fixes)
        triage.extend(tax_assess.triage_findings)
        if not tax_assess.crop_key.endswith(":unknown") and p["page_type"] not in {"main_page", "non_crop_guide"}:
            norm_to_known_crop_keys.setdefault(norm_vi_key(tax_assess.crop_ten), set()).add(tax_assess.crop_key)

    # Hợp nhất các nút :CayTrong đa loài cùng tên Việt & cùng Chi (Lúa, Mía, Cam) + :unknown từ guide/list
    incoming_links_by_title: Counter[str] = Counter()
    for p in active_pages:
        for lt in p.get("resolved_links", []):
            incoming_links_by_title[lt] += 1

    ckey_genera: dict[str, set[str]] = {}
    ckey_has_species: dict[str, bool] = {}
    ckey_var_pages: Counter[str] = Counter()
    ckey_link_counts: Counter[str] = Counter()
    ckey_page_counts_pre: Counter[str] = Counter()
    ckey_has_infoplant1: dict[str, bool] = {}
    norm_to_all_ckeys: dict[str, set[str]] = {}

    for p in active_pages:
        if p.get("page_type") in {"main_page", "non_crop_guide"}:
            continue
        ta = assessment_by_pid[p["page_id"]]
        ck = ta.crop_key
        nt = norm_vi_key(ta.crop_ten)
        norm_to_all_ckeys.setdefault(nt, set()).add(ck)
        ckey_page_counts_pre[ck] += 1
        if p.get("infobox_type") == "InfoPlant1":
            ckey_has_infoplant1[ck] = True
        if ta.variety_key:
            ckey_var_pages[ck] += 1
        ckey_link_counts[ck] += incoming_links_by_title.get(p["title"], 0)
        g_set = ckey_genera.setdefault(ck, set())
        if ta.primary_genus.strip():
            g_set.add(ta.primary_genus.strip().lower())
        for tn in ta.taxonomy_nodes:
            if tn.get("chi", "").strip():
                g_set.add(tn["chi"].strip().lower())
            if " " in tn.get("loai", ""):
                ckey_has_species[ck] = True

    collapsed_crop_key: dict[str, str] = {}
    for norm_ten, known_keys in list(norm_to_known_crop_keys.items()):
        by_genus: dict[str, list[str]] = {}
        for k in known_keys:
            gs = ckey_genera.get(k, set())
            g_key = next(iter(gs)) if len(gs) == 1 else ""
            by_genus.setdefault(g_key, []).append(k)

        surviving: set[str] = set()
        non_empty_genera = [g for g in by_genus if g]
        single_genus_winner = ""
        for g_key, g_keys in by_genus.items():
            if len(g_keys) == 1:
                w = g_keys[0]
            elif g_key or len(known_keys) > 1 and all(not ckey_has_species.get(k) for k in g_keys):
                w = max(
                    g_keys,
                    key=lambda ck: (
                        1 if ckey_has_species.get(ck) else 0,
                        ckey_var_pages.get(ck, 0),
                        ckey_link_counts.get(ck, 0),
                        ckey_page_counts_pre.get(ck, 0),
                        1 if ckey_has_infoplant1.get(ck) else 0,
                        -len(ck),
                    ),
                )
                for ok in g_keys:
                    if ok != w:
                        collapsed_crop_key[ok] = w
            else:
                surviving.update(g_keys)
                continue
            surviving.add(w)
            if g_key and len(non_empty_genera) == 1:
                single_genus_winner = w

        if len(surviving) == 1 and not single_genus_winner:
            single_genus_winner = next(iter(surviving))

        # Gộp :unknown (từ cultivation_guide / variety_list) nếu cùng tên chỉ có 1 Chi duy nhất
        if single_genus_winner and (len(non_empty_genera) <= 1):
            for uk in norm_to_all_ckeys.get(norm_ten, set()):
                if uk.endswith(":unknown") and uk != single_genus_winner:
                    collapsed_crop_key[uk] = single_genus_winner
        norm_to_known_crop_keys[norm_ten] = surviving or known_keys

    crop_aliases_map: dict[str, set[str]] = {}
    crop_first_pid: dict[str, int] = {}
    crop_page_counts: dict[str, int] = {}
    crop_taxon_meta: dict[str, tuple[str, str]] = {}  # ckey -> (family_low, species_low)
    variety_aliases_map: dict[str, set[str]] = {}
    variety_parent_crop: dict[str, str] = {}
    own_page_variety_titles: dict[str, set[str]] = {}
    variety_subgroups_by_norm: dict[tuple[str, str], str] = {}
    page_primary_subject: dict[int, tuple[str, str, str]] = {}  # pid -> (sub_label, key_field, key_val)
    collision_norms: dict[str, set[str]] = {}

    for p in active_pages:
        tax_assess = assessment_by_pid[p["page_id"]]
        if tax_assess.crop_key.endswith(":unknown"):
            base = tax_assess.crop_key
            norm = norm_vi_key(tax_assess.crop_ten)
            collision_norms.setdefault(base, set()).add(norm)

    # Reserve extracted slug collisions in normalized-name order so readable keys
    # do not depend on record order.
    for rec in extracted_records:
        parsed = BlockExtractionResult.model_validate(rec["result"])
        for ent in parsed.entities:
            label = ent.sub_label
            name = _strip_generic_prefix(ent.ten, "nhóm") if label == "NhomCay" else ent.ten
            norm = norm_vi_key(name)
            if label == "CayTrong":
                base = f"crop:{slugify_vi(name)}:extracted"
            elif label == "GiongCay":
                base = f"variety:{slugify_vi(name)}:{slugify_vi(name)}"
            elif label == "NhomCay":
                base = f"group:{slugify_vi(name)}"
            else:
                continue
            collision_norms.setdefault(base, set()).add(norm)

    quarantined_pages: set[int] = set(cur_v53["quarantined_infobox_pages"])
    for q_pid, q_tax in assessment_by_pid.items():
        for q_tf in q_tax.triage_findings:
            if q_tf.get("code") in {"SOURCE_COPY_PASTE_MISMATCH", "INFOBOX_TITLE_MISMATCH", "INFOBOX_GENUS_SPECIES_MISMATCH"}:
                quarantined_pages.add(q_pid)
    for u_out in bundle.text_units:
        u_out["source_quarantined"] = int(u_out["page_id"]) in quarantined_pages

    for p in active_pages:
        pid = p["page_id"]
        bundle.pages.append({
            "page_id": pid,
            "title": p["title"],
            "page_type": p["page_type"],
            "entity_scope": p.get("entity_scope", ""),
            "wiki_approval_status": p.get("wiki_approval_status", "untracked"),
            "unresolved_redlinks": p.get("unresolved_redlinks", []),
            "page_hash": p["page_hash"],
            "source_quarantined": pid in quarantined_pages,
        })
        for cat in p.get("categories", []):
            if cat not in categories_map:
                categories_map[cat] = {"name": cat}
            _add_edge(bundle.edges, "THUOC_THE_LOAI", "TaiLieuNguon", "page_id", pid, "TheLoaiWiki", "name", cat)

        tax_assess = assessment_by_pid[pid]

        if p["page_type"] == "main_page":
            # Main page documents the root Plantae kingdom rather than creating an orphan CayTrong
            _add_edge(bundle.edges, "MO_TA_TRONG", "PhanLoaiSinhHoc", "taxon_key", "taxon:plantae", "TaiLieuNguon", "page_id", pid)
            page_primary_subject[pid] = ("PhanLoaiSinhHoc", "taxon_key", "taxon:plantae")
            continue

        if p["page_type"] == "non_crop_guide":
            # Hướng dẫn chung không thuộc 1 cây đơn lẻ -> gắn vào :NhomCay thay vì tạo :CayTrong giả
            inf_nhom = (p.get("infobox") or {}).get("NhomCay", "").strip()
            cat_nhom = next((c.strip() for c in p.get("categories", []) if c and c.strip()), "")
            default_ten = "Hoa kiểng" if "hoa kiểng" in p["title"].lower() else "Hướng dẫn chung"
            raw_g_ten = inf_nhom or cat_nhom or default_ten
            g_slug_src = inf_nhom or ("Hoa_kieng" if raw_g_ten == "Hoa kiểng" else raw_g_ten)
            gkey, g_ten = _resolve_canonical_group(raw_g_ten, g_slug_src)
            if gkey not in crop_groups_map:
                crop_groups_map[gkey] = {"key": gkey, "ten": g_ten}
            group_first_pid.setdefault(gkey, pid)
            _add_edge(bundle.edges, "THUOC_PHAN_LOAI", "NhomCay", "key", gkey, "PhanLoaiSinhHoc", "taxon_key", "taxon:plantae", {"provenance": "taxonomy_backbone", "source_page_id": pid})
            _add_edge(bundle.edges, "MO_TA_TRONG", "NhomCay", "key", gkey, "TaiLieuNguon", "page_id", pid)
            page_primary_subject[pid] = ("NhomCay", "key", gkey)
            continue

        # Pass B: Merge genus-only or ':unknown' keys into unique canonical species crop_key for same norm_vi_key(crop_ten)
        ckey = collapsed_crop_key.get(tax_assess.crop_key, tax_assess.crop_key)
        known_for_name = norm_to_known_crop_keys.get(norm_vi_key(tax_assess.crop_ten), set())
        if ckey.endswith(":unknown") and len(known_for_name) == 1:
            ckey = next(iter(known_for_name))
        if ckey.endswith(":unknown"):
            ckey = _disambiguate_key(ckey, norm_vi_key(tax_assess.crop_ten), collision_norms)
        tax_assess.crop_key = ckey

        if ckey not in crops_map:
            crops_map[ckey] = {"crop_key": ckey, "ten": tax_assess.crop_ten}
        crop_first_pid.setdefault(ckey, pid)
        crop_page_counts[ckey] = crop_page_counts.get(ckey, 0) + 1
        prev_fam, prev_sp = crop_taxon_meta.get(ckey, ("", ""))
        crop_taxon_meta[ckey] = (
            prev_fam or tax_assess.primary_family.lower(),
            prev_sp or tax_assess.primary_species.lower(),
        )
        c_alias_set = crop_aliases_map.setdefault(ckey, set())
        c_alias_set.update(tax_assess.cach_goi)
        if p["title"].lower() in redirect_aliases_by_target:
            c_alias_set.update(redirect_aliases_by_target[p["title"].lower()])
        if not tax_assess.variety_key:
            for nm in (tax_assess.crop_ten, *c_alias_set):
                nk = norm_vi_key(nm)
                if len(nk) >= 2:
                    norm_alias_to_crop_keys.setdefault(nk, set()).add(ckey)

        # Group mapping if present in infobox NhomCay / LoaiGiong
        nhom = (p.get("infobox") or {}).get("NhomCay", "").strip()
        if nhom:
            gkey, canon_nhom = _resolve_canonical_group(nhom)
            if gkey not in crop_groups_map:
                crop_groups_map[gkey] = {"key": gkey, "ten": canon_nhom}
            group_first_pid.setdefault(gkey, pid)
            _add_edge(bundle.edges, "BAO_GOM", "NhomCay", "key", gkey, "CayTrong", "crop_key", ckey, {"provenance": "infobox_structure", "source_page_id": pid})
            _add_edge(bundle.edges, "THUOC_PHAN_LOAI", "CayTrong", "crop_key", ckey, "PhanLoaiSinhHoc", "taxon_key", "taxon:plantae", {"provenance": "taxonomy_backbone", "source_page_id": pid})

        # Grounded :NhomCay extraction from Infobox LoaiGiong, Wiki categories & explicit intro sentences
        if curation_nhom_filtered:
            grounded_groups: dict[str, tuple[str, str]] = {}
            loai_giong_raw = str((p.get("infobox") or {}).get("LoaiGiong") or "").strip()
            if loai_giong_raw:
                lg_entry = curation_nhom_filtered.get(norm_vi_key(loai_giong_raw))
                if lg_entry:
                    grounded_groups.setdefault(lg_entry["key"], (lg_entry["ten"], "infobox_structure"))
            for cat_raw in p.get("categories") or []:
                c_entry = curation_nhom_filtered.get(norm_vi_key(str(cat_raw or "")))
                if c_entry:
                    grounded_groups.setdefault(c_entry["key"], (c_entry["ten"], "wiki_category"))
            if intro_nhom_re is not None:
                for intro_txt in intro_texts_by_pid.get(pid, []):
                    for m_grp in intro_nhom_re.finditer(norm_vi_key(intro_txt)):
                        c_entry = curation_nhom_filtered.get(m_grp.group(1))
                        if c_entry:
                            grounded_groups.setdefault(c_entry["key"], (c_entry["ten"], "intro_definition"))
            for gkey, (canon_ten, prov_src) in grounded_groups.items():
                if gkey not in crop_groups_map:
                    crop_groups_map[gkey] = {"key": gkey, "ten": canon_ten}
                group_first_pid.setdefault(gkey, pid)
                _add_edge(bundle.edges, "BAO_GOM", "NhomCay", "key", gkey, "CayTrong", "crop_key", ckey, {"provenance": prov_src, "source_page_id": pid})
                _add_edge(bundle.edges, "THUOC_PHAN_LOAI", "NhomCay", "key", gkey, "PhanLoaiSinhHoc", "taxon_key", "taxon:plantae", {"provenance": "taxonomy_backbone", "source_page_id": pid})

        # Attach taxonomy M:N
        if tax_assess.taxonomy_nodes:
            for tinfo in tax_assess.taxonomy_nodes:
                leaf_tkey = _ensure_taxon_hierarchy(tinfo, source_pid=pid)
                _add_edge(bundle.edges, "THUOC_PHAN_LOAI", "CayTrong", "crop_key", ckey, "PhanLoaiSinhHoc", "taxon_key", leaf_tkey)
        else:
            _add_edge(bundle.edges, "THUOC_PHAN_LOAI", "CayTrong", "crop_key", ckey, "PhanLoaiSinhHoc", "taxon_key", "taxon:plantae")

        if tax_assess.variety_key:
            vkey = tax_assess.variety_key
            # CHỈ hợp nhất 2 trang giống cùng crop_slug khi chính p["title"] khớp ex_node["ten"] sau khi bỏ tiền tố cây cha/'giống'/'số'/ngoặc
            title_no_parens = re.sub(r"\([^)]*\)", "", p["title"]).strip()
            matched_existing_vkey = ""
            for nm in (p["title"], title_no_parens):
                bare_own = _strip_variety_so(_strip_generic_prefix(nm, "giống"))
                stripped_own = _strip_generic_prefix(bare_own, tax_assess.crop_ten) if tax_assess.crop_ten else bare_own
                for probe in (bare_own, stripped_own):
                    if not probe:
                        continue
                    p_nk = norm_vi_key(probe)
                    p_ck = _compact_code_key(probe)
                    for ex_vk, ex_node in varieties_map.items():
                        if not ex_node.get("has_own_page"):
                            continue
                        ex_slug = ex_vk.split(":")[1] if ":" in ex_vk else ""
                        if ex_slug != tax_assess.crop_slug:
                            continue
                        ex_ten = ex_node["ten"]
                        ex_no_parens = re.sub(r"\([^)]*\)", "", ex_ten).strip()
                        for ex_nm in (ex_ten, ex_no_parens):
                            ex_bare = _strip_variety_so(_strip_generic_prefix(ex_nm, "giống"))
                            ex_stripped = _strip_generic_prefix(ex_bare, tax_assess.crop_ten) if tax_assess.crop_ten else ex_bare
                            if (p_nk and len(p_nk) >= 4 and p_nk in {norm_vi_key(ex_bare), norm_vi_key(ex_stripped)}) or (
                                p_ck and p_ck in {_compact_code_key(ex_bare), _compact_code_key(ex_stripped)}
                            ):
                                matched_existing_vkey = ex_vk
                                break
                        if matched_existing_vkey:
                            break
                    if matched_existing_vkey:
                        break
                if matched_existing_vkey:
                    break
            if matched_existing_vkey:
                vkey = matched_existing_vkey
                tax_assess.variety_key = vkey

            own_titles = own_page_variety_titles.setdefault(vkey, set())
            own_titles.add(norm_vi_key(p["title"]))
            own_titles.add(norm_vi_key(_strip_generic_prefix(p["title"], "giống")))

            if vkey not in varieties_map:
                varieties_map[vkey] = {
                    "variety_key": vkey,
                    "ten": p["title"],
                    "plantdb_id": p.get("plantdb_id") or "",
                    "morphology_ids": p.get("morphology_ids", []),
                    "has_own_page": True,
                }
                variety_parent_crop[vkey] = ckey
                _add_edge(bundle.edges, "BAO_GOM", "CayTrong", "crop_key", ckey, "GiongCay", "variety_key", vkey, {"provenance": "page_structure", "source_page_id": pid})
            else:
                if p.get("plantdb_id"):
                    varieties_map[vkey]["plantdb_id"] = p["plantdb_id"]
                varieties_map[vkey]["has_own_page"] = True
                # Không nối trùng cùng 1 giống từ 2 loài CayTrong khác nhau (vd Chuối tá quạ)
                if variety_parent_crop.get(vkey) == ckey or vkey not in variety_parent_crop:
                    variety_parent_crop.setdefault(vkey, ckey)
                    _add_edge(bundle.edges, "BAO_GOM", "CayTrong", "crop_key", variety_parent_crop[vkey], "GiongCay", "variety_key", vkey, {"provenance": "page_structure", "source_page_id": pid})
            variety_first_pid.setdefault(vkey, pid)
            v_alias_set = variety_aliases_map.setdefault(vkey, set())
            if p["title"] != varieties_map[vkey]["ten"]:
                v_alias_set.add(p["title"])
            v_alias_set.update(tax_assess.variety_cach_goi)
            if p["title"].lower() in redirect_aliases_by_target:
                v_alias_set.update(redirect_aliases_by_target[p["title"].lower()])
            _add_edge(bundle.edges, "MO_TA_TRONG", "GiongCay", "variety_key", vkey, "TaiLieuNguon", "page_id", pid)
            page_primary_subject[pid] = ("GiongCay", "variety_key", vkey)
        else:
            _add_edge(bundle.edges, "MO_TA_TRONG", "CayTrong", "crop_key", ckey, "TaiLieuNguon", "page_id", pid)
            page_primary_subject[pid] = ("CayTrong", "crop_key", ckey)

    # Link resolved Wiki pagelinks between TaiLieuNguon nodes (fallback case-insensitive trong v5.6)
    title_to_pid = {p["title"]: p["page_id"] for p in active_pages}
    norm_title_to_pid = {re.sub(r"\s+", " ", str(p["title"])).strip().casefold(): p["page_id"] for p in active_pages}
    for p in active_pages:
        for target_title in p.get("resolved_links", []):
            dst_pid = title_to_pid.get(target_title)
            if not dst_pid and is_v56:
                dst_pid = norm_title_to_pid.get(re.sub(r"\s+", " ", str(target_title)).strip().casefold())
            if dst_pid and dst_pid != p["page_id"]:
                _add_edge(bundle.edges, "LIEN_KET_TOI", "TaiLieuNguon", "page_id", p["page_id"], "TaiLieuNguon", "page_id", dst_pid)

    # Pre-scan Stage 2 để tránh trùng chéo nhãn (HoatChatDuongChat / CayTrong / GiongCay / NhomCay bị đúc trùng thành SanPhamVatTu)
    declared_active_norms: set[str] = set()
    for rec in extracted_records:
        if int(rec["page_id"]) not in active_pids:
            continue
        parsed_pre = BlockExtractionResult.model_validate(rec["result"])
        for ent in parsed_pre.entities:
            if ent.sub_label == "HoatChatDuongChat":
                nk = norm_vi_key(normalize_concept_surface("HoatChatDuongChat", ent.ten))
                if nk:
                    declared_active_norms.add(nk)
                for al in ent.aliases:
                    ak = norm_vi_key(normalize_concept_surface("HoatChatDuongChat", al))
                    if ak:
                        declared_active_norms.add(ak)
        for pg in parsed_pre.pesticide_guidances:
            for act in pg.active_ingredient_names:
                nk = norm_vi_key(normalize_concept_surface("HoatChatDuongChat", act))
                if nk:
                    declared_active_norms.add(nk)

    known_crop_by_norm: dict[str, str] = {}
    known_group_by_norm: dict[str, str] = {}
    known_variety_by_norm: dict[tuple[str, str], str] = {}
    known_variety_global: dict[str, str] = {}
    ambiguous_variety_global: set[str] = set()

    def _register_crop_lookup(ckey: str, names: list[str]) -> None:
        for nm in names:
            nk = norm_vi_key(nm)
            if len(nk) >= 2:
                known_crop_by_norm.setdefault(nk, ckey)
                known_variety_global.pop(nk, None)

    def _register_group_lookup(gkey: str, ten: str) -> None:
        for nm in (ten, _strip_generic_prefix(ten, "nhóm")):
            nk = norm_vi_key(nm)
            if len(nk) >= 2:
                known_group_by_norm.setdefault(nk, gkey)

    def _register_global_variety_key(key: str, vkey: str) -> None:
        if not key or key in known_crop_by_norm or key in ambiguous_variety_global:
            return
        existing = known_variety_global.get(key)
        if existing is None:
            known_variety_global[key] = vkey
        elif existing != vkey:
            known_variety_global.pop(key, None)
            ambiguous_variety_global.add(key)

    def _register_variety_lookup(crop_slug: str, crop_ten: str, vkey: str, names: list[str]) -> None:
        for nm in names:
            bare = _strip_generic_prefix(nm, "giống")
            bare_no_so = _strip_variety_so(bare)
            c_stripped = _strip_generic_prefix(bare, crop_ten) if crop_ten else bare
            c_stripped_no_so = _strip_variety_so(c_stripped)
            local_cands = [nm, bare, bare_no_so]
            if c_stripped and len(c_stripped) >= 3:
                local_cands.extend([c_stripped, c_stripped_no_so])
            for cand in local_cands:
                nk = norm_vi_key(cand)
                if len(nk) >= 2 and crop_slug:
                    known_variety_by_norm.setdefault((crop_slug, nk), vkey)
                ck = _compact_code_key(cand)
                if ck and crop_slug:
                    known_variety_by_norm.setdefault((crop_slug, ck), vkey)
            for cand in (nm, bare, bare_no_so):
                nk = norm_vi_key(cand)
                if len(nk) >= 2:
                    _register_global_variety_key(nk, vkey)
            if c_stripped:
                stripped_code = _compact_code_key(c_stripped)
                if stripped_code:
                    _register_global_variety_key(norm_vi_key(c_stripped), vkey)
                    _register_global_variety_key(norm_vi_key(c_stripped_no_so), vkey)
                    _register_global_variety_key(stripped_code, vkey)

    for ckey, cnode in crops_map.items():
        _register_crop_lookup(ckey, [cnode["ten"], *crop_aliases_map.get(ckey, set())])
    edc.known_crop_names = set(known_crop_by_norm.keys()) | {
        norm_vi_key(c["ten"]) for c in crops_map.values() if len(norm_vi_key(c["ten"])) >= 2
    }
    for gkey, gnode in crop_groups_map.items():
        _register_group_lookup(gkey, gnode["ten"])
    for p in active_pages:
        tax_a = assessment_by_pid[p["page_id"]]
        if tax_a.variety_key and tax_a.variety_key in varieties_map:
            vkey = tax_a.variety_key
            _register_variety_lookup(
                tax_a.crop_slug,
                tax_a.crop_ten,
                vkey,
                [varieties_map[vkey]["ten"], *variety_aliases_map.get(vkey, set())],
            )

    known_taxon_norms: set[str] = {
        norm_vi_key(t.get("ten", ""))
        for t in taxa_map.values()
        if t.get("ten")
    }
    other_variety_titles_by_vkey: dict[str, set[str]] = {}
    all_own_variety_title_norms: set[str] = set()
    for vk, tset in own_page_variety_titles.items():
        all_own_variety_title_norms.update(tset)
    for vk, tset in own_page_variety_titles.items():
        other_variety_titles_by_vkey[vk] = all_own_variety_title_norms - tset

    def _is_forbidden_variety_alias(cand: str, target_vkey: str, default_genus: str = "") -> bool:
        c = (cand or "").strip()
        if not c:
            return True
        nk = norm_vi_key(c)
        if not nk:
            return True
        if nk in other_variety_titles_by_vkey.get(target_vkey, set()):
            return True
        if re.match(r"^(?:var\.|subsp\.|ssp\.)\s+", c, re.IGNORECASE):
            return True
        norm_bin = _normalize_binomial(c, default_genus=default_genus)
        return bool(norm_bin and (" " in norm_bin or norm_vi_key(norm_bin) in known_taxon_norms))

    # Process Stage 2 Extracted Records through Gate 1, Gate 2, Gate 3
    valid_observations: list[dict[str, Any]] = []
    concept_first_pid: dict[str, int] = {}
    for rec in extracted_records:
        pid = int(rec["page_id"])
        if pid not in active_pids:
            continue
        parsed = BlockExtractionResult.model_validate(rec["result"])
        resolved_spans, gate1_errs = verify_and_resolve_spans(parsed, units_by_id)
        if gate1_errs:
            triage.extend([{"tier": "tier3_blocking", "code": "GATE1_SPAN_FAILURE", **err} for err in gate1_errs])

        spans_by_item: dict[str, list[dict[str, Any]]] = {}
        for sp in resolved_spans:
            spans_by_item.setdefault(sp["item_id"], []).append(sp)

        blk_run_id = run_id
        default_subj = page_primary_subject[pid]
        local_ref_map: dict[str, tuple[str, str, str]] = {"PAGE_SUBJECT": default_subj}  # local_id -> (sub_label, key_field, key_val)
        tax_page = assessment_by_pid[pid]
        crop_key_for_page = tax_page.crop_key
        page_crop_norm = norm_vi_key(tax_page.crop_ten)
        page_variety_norms: set[str] = set()
        if tax_page.variety_key and default_subj[0] == "GiongCay":
            for vn in (tax_page.title, *tax_page.variety_cach_goi, *variety_aliases_map.get(default_subj[2], set())):
                for cand in (vn, _strip_generic_prefix(vn, "giống")):
                    nk = norm_vi_key(cand)
                    if nk and nk != page_crop_norm:
                        page_variety_norms.add(nk)

        non_member_group_lids = {
            lid
            for dr in parsed.direct_relations
            if dr.rel_type in {"XEN_CANH_VOI", "LUAN_CANH_VOI", "HO_TRO_CHAN_GIO", "LAM_GOC_GHEP_CHO"}
            for lid in (dr.source_local_id, dr.target_local_id)
        }
        explicit_member_group_lids = {
            lid
            for dr in parsed.direct_relations
            if dr.rel_type in {"BAO_GOM", "THUOC_PHAN_LOAI"}
            for lid in (dr.source_local_id, dr.target_local_id)
        }

        # Map entities only if span-verified
        is_quarantined_pid = pid in quarantined_pages
        q_forbid_norms = quarantined_forbidden_aliases.get(pid, set())

        def _all_spans_0000(item_spans: list[dict[str, Any]] | None) -> bool:
            return bool(item_spans) and all(str(sp.get("unit_id") or "").endswith(":0000") for sp in item_spans)

        for ent in parsed.entities:
            if ent.local_id not in spans_by_item:
                continue
            ent_spans = spans_by_item[ent.local_id]
            ent_is_0000_only = is_quarantined_pid and _all_spans_0000(ent_spans)
            sl = ent.sub_label
            if sl == "CayTrong":
                c_ten = primary_display_name(ent.ten)
                c_slug = slugify_vi(c_ten)
                c_norm = norm_vi_key(c_ten)
                ent_norm = norm_vi_key(ent.ten)
                ent_bare_var_norm = norm_vi_key(_strip_generic_prefix(ent.ten, "giống"))
                if (
                    tax_page.variety_key
                    and default_subj[0] == "GiongCay"
                    and ({c_norm, ent_norm, ent_bare_var_norm} & page_variety_norms)
                ):
                    vkey = default_subj[2]
                    if not is_quarantined_pid:
                        v_pool = variety_aliases_map.setdefault(vkey, set())
                        for var in extract_name_variants(ent.ten):
                            if not _is_forbidden_variety_alias(var, vkey, tax_page.primary_genus):
                                v_pool.add(var)
                        for al in ent.aliases:
                            for var in extract_name_variants(al):
                                if not _is_forbidden_variety_alias(var, vkey, tax_page.primary_genus):
                                    v_pool.add(var)
                        if ent.ten != varieties_map[vkey]["ten"] and not _is_forbidden_variety_alias(ent.ten, vkey, tax_page.primary_genus):
                            v_pool.add(ent.ten)
                        _register_variety_lookup(
                            tax_page.crop_slug,
                            tax_page.crop_ten,
                            vkey,
                            [varieties_map[vkey]["ten"], *v_pool],
                        )
                    local_ref_map[ent.local_id] = default_subj
                    continue
                known_for_ent = norm_to_known_crop_keys.get(c_norm) or norm_alias_to_crop_keys.get(c_norm, set())
                page_alias_sources = [*tax_page.cach_goi, tax_page.crop_ten]
                if crop_key_for_page in crops_map:
                    page_alias_sources.append(crops_map[crop_key_for_page]["ten"])
                    page_alias_sources.extend(crop_aliases_map.get(crop_key_for_page, set()))
                page_alias_lows: set[str] = set()
                for src_nm in page_alias_sources:
                    for var_nm in extract_name_variants(src_nm):
                        for cand_nm in (var_nm, primary_display_name(var_nm)):
                            nk = norm_vi_key(cand_nm)
                            if nk:
                                page_alias_lows.add(nk)
                            bare_cay = norm_vi_key(_strip_generic_prefix(cand_nm, "cây"))
                            if bare_cay:
                                page_alias_lows.add(bare_cay)
                if not tax_page.variety_key:
                    page_alias_lows.add(norm_vi_key(tax_page.title))
                if crop_key_for_page in crops_map and (
                    c_norm in page_alias_lows
                    or ent_norm in page_alias_lows
                    or crop_key_for_page in known_for_ent
                ):
                    k = crop_key_for_page
                elif len(known_for_ent) == 1:
                    k = next(iter(known_for_ent))
                elif len(known_for_ent) > 1 and (
                    len({crop_taxon_meta.get(ck, ("", ""))[0] for ck in known_for_ent}) == 1
                    and "" not in {crop_taxon_meta.get(ck, ("", ""))[0] for ck in known_for_ent}
                ):
                    k = max(known_for_ent, key=lambda ck: (crop_page_counts.get(ck, 0), ck))
                else:
                    k = _disambiguate_key(f"crop:{c_slug}:extracted", c_norm, collision_norms)
                    crops_map.setdefault(k, {"crop_key": k, "ten": c_ten})
                    crop_first_pid.setdefault(k, pid)
                    crop_taxon_meta.setdefault(k, ("", ""))
                    _add_edge(bundle.edges, "THUOC_PHAN_LOAI", "CayTrong", "crop_key", k, "PhanLoaiSinhHoc", "taxon_key", "taxon:plantae")
                if not ent_is_0000_only:
                    c_pool = crop_aliases_map.setdefault(k, set())
                    for var_c in extract_name_variants(ent.ten):
                        if norm_vi_key(var_c) not in q_forbid_norms:
                            c_pool.add(var_c)
                    for al in ent.aliases:
                        for var_c in extract_name_variants(al):
                            if norm_vi_key(var_c) not in q_forbid_norms:
                                c_pool.add(var_c)
                    if ent.ten != crops_map[k]["ten"] and norm_vi_key(ent.ten) not in q_forbid_norms:
                        c_pool.add(ent.ten)
                    _register_crop_lookup(k, [crops_map[k]["ten"], *c_pool])
                local_ref_map[ent.local_id] = ("CayTrong", "crop_key", k)
            elif sl == "GiongCay":
                c_slug = assessment_by_pid[pid].crop_slug
                c_ten_ctx = assessment_by_pid[pid].crop_ten
                if re.match(r"^(?:var\.|subsp\.|ssp\.)\s+", ent.ten.strip(), re.IGNORECASE) or (
                    tax_page.primary_species
                    and " " in tax_page.primary_species
                    and norm_vi_key(ent.ten) == norm_vi_key(tax_page.primary_species)
                ):
                    tinfo = _resolve_extracted_taxon_info(ent.ten, ent.attributes, taxa_map, default_genus=tax_page.primary_genus)
                    if tinfo:
                        leaf = _ensure_taxon_hierarchy(tinfo, source_pid=pid)
                        local_ref_map[ent.local_id] = ("PhanLoaiSinhHoc", "taxon_key", leaf)
                    continue
                bare_var = _strip_generic_prefix(ent.ten, "giống")
                if is_v55_or_v56:
                    _fn_norm = norm_vi_key(bare_var)
                    if _fn_norm == "om42186":
                        bare_var = "OM4218"
                    elif _fn_norm == "om49006":
                        bare_var = "OM4900"
                    elif (
                        (pid == 326 and _fn_norm in {"đậu đỏ", "đậu trắng", "đậu trắng lạng sơn", "đậu mắt cua", "đậu cật lợn"})
                        or (is_v56 and re.fullmatch(r"\d+", bare_var.strip()))
                    ):
                        continue
                bare_var_no_so = _strip_variety_so(bare_var)
                crop_stripped_var = _strip_generic_prefix(bare_var, c_ten_ctx) if c_ten_ctx else bare_var
                vkey = ""
                for cand in (ent.ten, bare_var, bare_var_no_so, crop_stripped_var, *(ent.aliases or [])):
                    stripped_g = _strip_variety_so(_strip_generic_prefix(cand, "giống"))
                    stripped_c = _strip_generic_prefix(stripped_g, c_ten_ctx) if c_ten_ctx else stripped_g
                    for probe in (stripped_g, stripped_c):
                        for key_cand in (norm_vi_key(probe), _compact_code_key(probe)):
                            if not key_cand:
                                continue
                            vkey = known_variety_by_norm.get((c_slug, key_cand)) or ""
                            if vkey:
                                break
                        if vkey:
                            break
                    if vkey:
                        break
                if not vkey:
                    bare_var_nk = norm_vi_key(bare_var)
                    matched_crop_for_var = known_crop_by_norm.get(bare_var_nk) or known_crop_by_norm.get(norm_vi_key(ent.ten))
                    if matched_crop_for_var and (
                        matched_crop_for_var != crop_key_for_page
                        or (not tax_page.variety_key and bare_var_nk == norm_vi_key(tax_page.crop_ten))
                    ):
                        local_ref_map[ent.local_id] = ("CayTrong", "crop_key", matched_crop_for_var)
                        continue
                    v_norm = norm_vi_key(bare_var_no_so)
                    vkey = _disambiguate_key(f"variety:{c_slug}:{slugify_vi(bare_var)}", v_norm, collision_norms)
                if vkey not in varieties_map:
                    varieties_map[vkey] = {
                        "variety_key": vkey,
                        "ten": bare_var,
                        "plantdb_id": "",
                        "morphology_ids": [],
                        "has_own_page": False,
                    }
                    variety_first_pid.setdefault(vkey, pid)
                    var_ev = spans_by_item.get(ent.local_id) or []
                    var_edge_props = (
                        {
                            "unit_id": var_ev[0]["unit_id"],
                            "quote": var_ev[0]["quote"],
                            "span_hash": var_ev[0]["span_hash"],
                            "run_id": blk_run_id,
                            "provenance": "extracted_variety",
                        }
                        if var_ev
                        else {"provenance": "page_structure", "source_page_id": pid}
                    )
                    if crop_key_for_page in crops_map:
                        _add_edge(bundle.edges, "BAO_GOM", "CayTrong", "crop_key", crop_key_for_page, "GiongCay", "variety_key", vkey, var_edge_props)
                    else:
                        _add_edge(bundle.edges, "BAO_GOM", default_subj[0], default_subj[1], default_subj[2], "GiongCay", "variety_key", vkey, var_edge_props)
                if not (is_quarantined_pid and vkey == default_subj[2]):
                    v_pool = variety_aliases_map.setdefault(vkey, set())
                    for cand_al in (*extract_name_variants(ent.ten), *extract_name_variants(bare_var)):
                        if norm_vi_key(cand_al) not in q_forbid_norms and not _is_forbidden_variety_alias(cand_al, vkey, tax_page.primary_genus):
                            v_pool.add(cand_al)
                    for al in ent.aliases:
                        for cand_al in extract_name_variants(al):
                            if norm_vi_key(cand_al) not in q_forbid_norms and not _is_forbidden_variety_alias(cand_al, vkey, tax_page.primary_genus):
                                v_pool.add(cand_al)
                    if (
                        ent.ten != varieties_map[vkey]["ten"]
                        and norm_vi_key(ent.ten) not in q_forbid_norms
                        and not _is_forbidden_variety_alias(ent.ten, vkey, tax_page.primary_genus)
                    ):
                        v_pool.add(ent.ten)
                    _register_variety_lookup(c_slug, c_ten_ctx, vkey, [varieties_map[vkey]["ten"], *v_pool])
                local_ref_map[ent.local_id] = ("GiongCay", "variety_key", vkey)
            elif sl == "PhanLoaiSinhHoc":
                tinfo = _resolve_extracted_taxon_info(ent.ten, ent.attributes, taxa_map, default_genus=tax_page.primary_genus)
                if not tinfo:
                    continue
                leaf = _ensure_taxon_hierarchy(tinfo, source_pid=pid)
                local_ref_map[ent.local_id] = ("PhanLoaiSinhHoc", "taxon_key", leaf)
            elif sl == "NhomCay":
                gk, bare_g = _resolve_canonical_group(ent.ten)
                crop_groups_map.setdefault(gk, {"key": gk, "ten": bare_g})
                group_first_pid.setdefault(gk, pid)
                _register_group_lookup(gk, bare_g)
                grp_ev = spans_by_item.get(ent.local_id) or []
                grp_edge_props = (
                    {
                        "unit_id": grp_ev[0]["unit_id"],
                        "quote": grp_ev[0]["quote"],
                        "span_hash": grp_ev[0]["span_hash"],
                        "run_id": blk_run_id,
                        "provenance": "extracted_group",
                    }
                    if grp_ev
                    else {"provenance": "page_structure", "source_page_id": pid}
                )
                if crop_key_for_page in crops_map:
                    if ent.local_id not in non_member_group_lids or ent.local_id in explicit_member_group_lids:
                        _add_edge(bundle.edges, "BAO_GOM", "NhomCay", "key", gk, "CayTrong", "crop_key", crop_key_for_page, grp_edge_props)
                else:
                    _add_edge(bundle.edges, "THUOC_PHAN_LOAI", "NhomCay", "key", gk, "PhanLoaiSinhHoc", "taxon_key", "taxon:plantae", {"provenance": "taxonomy_backbone", "source_page_id": pid})
                local_ref_map[ent.local_id] = ("NhomCay", "key", gk)
            elif sl == "PhanNhomGiong":
                bare_sg = _strip_generic_prefix(ent.ten, "nhóm")
                bare_sg = _strip_generic_prefix(bare_sg, "giống")
                if re.fullmatch(r"[A-Za-z]\d", bare_sg.strip()) or re.fullmatch(r"(?:[A-Z]\.|[A-Z][a-z]+)\s+[a-z]{3,}", bare_sg.strip()):
                    continue
                sg_c_slug = tax_page.crop_slug
                sg_c_ten = tax_page.crop_ten
                sg_stripped_c = _strip_generic_prefix(bare_sg, sg_c_ten) if sg_c_ten else bare_sg
                bare_sg_norm = norm_vi_key(bare_sg)
                # Chặn sinh PhanNhomGiong giả khi thực thể trùng tên CayTrong khác (vd 'Lúa nước' trong câu luân canh Khoai tây/Đậu tương)
                matched_other_crop = known_crop_by_norm.get(bare_sg_norm) or known_crop_by_norm.get(norm_vi_key(sg_stripped_c))
                if matched_other_crop and matched_other_crop != crop_key_for_page:
                    local_ref_map[ent.local_id] = ("CayTrong", "crop_key", matched_other_crop)
                    continue
                if sg_c_slug != "lua" and re.match(r"^lúa\s+(?:nước|mùa|cạn|rẫy|nếp|tẻ)\b", bare_sg_norm):
                    lua_ckey = known_crop_by_norm.get("lúa") or "crop:lua:oryza_sativa"
                    if lua_ckey in crops_map:
                        local_ref_map[ent.local_id] = ("CayTrong", "crop_key", lua_ckey)
                        continue
                matched_vkey = ""
                for sg_probe in (bare_sg, sg_stripped_c):
                    for sg_cand in (norm_vi_key(sg_probe), _compact_code_key(sg_probe)):
                        if sg_cand:
                            matched_vkey = known_variety_by_norm.get((sg_c_slug, sg_cand)) or ""
                            if matched_vkey:
                                break
                    if matched_vkey:
                        break
                if matched_vkey and matched_vkey in varieties_map:
                    v_pool = variety_aliases_map.setdefault(matched_vkey, set())
                    if bare_sg != varieties_map[matched_vkey]["ten"]:
                        v_pool.add(bare_sg)
                    if ent.ten != varieties_map[matched_vkey]["ten"]:
                        v_pool.add(ent.ten)
                    local_ref_map[ent.local_id] = ("GiongCay", "variety_key", matched_vkey)
                else:
                    if bare_sg and bare_sg[0].islower():
                        bare_sg = bare_sg[0].upper() + bare_sg[1:]
                    lookup_sg = re.sub(r"^[a-z]\.\s+", "", sg_stripped_c.strip(), flags=re.IGNORECASE) or bare_sg
                    lookup_sg_norm = norm_vi_key(lookup_sg)
                    sgk = variety_subgroups_by_norm.get((sg_c_slug, lookup_sg_norm)) or variety_subgroups_by_norm.get((sg_c_slug, norm_vi_key(bare_sg))) or ""
                    if not sgk:
                        sg_base = f"subgroup:{sg_c_slug}:{slugify_vi(bare_sg)}"
                        sgk = _disambiguate_key(sg_base, norm_vi_key(bare_sg), collision_norms)
                        variety_subgroups_map[sgk] = {"key": sgk, "ten": bare_sg}
                        subgroup_first_pid.setdefault(sgk, pid)
                        variety_subgroups_by_norm.setdefault((sg_c_slug, lookup_sg_norm), sgk)
                        variety_subgroups_by_norm.setdefault((sg_c_slug, norm_vi_key(bare_sg)), sgk)
                    else:
                        existing_sg = variety_subgroups_map[sgk]
                        if (existing_sg["ten"].islower() and not bare_sg.islower()) or (len(bare_sg) < len(existing_sg["ten"]) and len(bare_sg) >= 4):
                            existing_sg["ten"] = bare_sg
                    sg_ev = spans_by_item.get(ent.local_id) or []
                    sg_edge_props = (
                        {
                            "unit_id": sg_ev[0]["unit_id"],
                            "quote": sg_ev[0]["quote"],
                            "span_hash": sg_ev[0]["span_hash"],
                            "run_id": blk_run_id,
                            "provenance": "extracted_subgroup",
                        }
                        if sg_ev
                        else {"provenance": "page_structure", "source_page_id": pid}
                    )
                    if crop_key_for_page in crops_map:
                        _add_edge(bundle.edges, "BAO_GOM", "CayTrong", "crop_key", crop_key_for_page, "PhanNhomGiong", "key", sgk, sg_edge_props)
                    else:
                        _add_edge(bundle.edges, "BAO_GOM", default_subj[0], default_subj[1], default_subj[2], "PhanNhomGiong", "key", sgk, sg_edge_props)
                    local_ref_map[ent.local_id] = ("PhanNhomGiong", "key", sgk)
            elif (
                (sl in {"DieuKienMoiTruong", "GiaiDoanSinhTruong"} and not is_valid_concept_phrase(sl, ent.ten))
                or (sl in {"SanPhamVatTu", "HoatChatDuongChat"} and (not ent.ten.strip() or is_non_material_phrase(ent.ten)))
            ):
                continue
            else:
                eff_sl = sl
                if sl == "SanPhamVatTu":
                    act_norm = norm_vi_key(normalize_concept_surface("HoatChatDuongChat", ent.ten))
                    if act_norm in declared_active_norms:
                        eff_sl = "HoatChatDuongChat"
                ckey = edc.canonicalize_domain_concept(eff_sl, ent.ten, ent.attributes, extra_aliases=ent.aliases)
                concept_first_pid.setdefault(ckey, pid)
                actual_sl = edc.concepts[ckey].sub_label if ckey in edc.concepts else eff_sl
                local_ref_map[ent.local_id] = (actual_sl, "concept_key", ckey)

        # Tập tên loài trong ngữ cảnh block (0 whitelist) để nhận diện BoPhanCay chung chung
        block_crop_names: set[str] = set(known_crop_by_norm.keys())
        for raw_cn in (tax_page.crop_ten, *tax_page.cach_goi):
            for v_cn in extract_name_variants(raw_cn):
                for c_nm in (v_cn, _strip_generic_prefix(v_cn, "cây")):
                    nk = norm_vi_key(c_nm)
                    if len(nk) >= 2:
                        block_crop_names.add(nk)
        for ent in parsed.entities:
            if ent.sub_label == "CayTrong":
                for raw_cn in (ent.ten, *(ent.aliases or [])):
                    for v_cn in extract_name_variants(raw_cn):
                        for c_nm in (v_cn, _strip_generic_prefix(v_cn, "cây")):
                            nk = norm_vi_key(c_nm)
                            if len(nk) >= 2:
                                block_crop_names.add(nk)

        # Track referenced concept keys so no unreferenced orphan concepts are written
        referenced_concepts: set[str] = set()

        # 1) TraitObservations (QuanSatTinhTrang) — hoãn khóa canonical_unit để bầu đa số toàn corpus
        for obs in parsed.trait_observations:
            ev_spans = spans_by_item.get(obs.local_id)
            if not ev_spans:
                continue
            subj = local_ref_map.get(obs.subject_local_id, default_subj)
            if (
                subj[0] == "PhanLoaiSinhHoc"
                and default_subj[0] in {"CayTrong", "GiongCay"}
                and subj[2] in taxa_map
            ):
                t_norm = norm_vi_key(taxa_map[subj[2]].get("ten", ""))
                if t_norm and t_norm in {
                    norm_vi_key(tax_page.primary_species),
                    norm_vi_key(tax_page.primary_genus),
                    *(norm_vi_key(tn.get("loai", "")) for tn in tax_page.taxonomy_nodes),
                    *(norm_vi_key(tn.get("chi", "")) for tn in tax_page.taxonomy_nodes),
                }:
                    subj = default_subj
            if (
                subj[0] == "BoPhanCay"
                and subj[1] == "concept_key"
                and subj[2] in edc.concepts
                and _is_generic_plant_part(
                    edc.concepts[subj[2]].ten,
                    block_crop_names,
                    is_variety_page=(default_subj[0] == "GiongCay"),
                    variety_names=page_variety_norms,
                )
            ):
                subj = default_subj
            if subj[1] == "concept_key":
                referenced_concepts.add(subj[2])
            inferred_unit = EdcCanonicalizer.infer_canonical_unit_from_raw(obs.unit_raw)
            trait_key, _trait_props = edc.canonicalize_trait(
                obs.trait_name,
                obs.trait_category,
                unit_hint="",
            )
            referenced_concepts.add(trait_key)

            fid = f"obs:{parsed.block_id}:{obs.local_id}"
            eff_comp_type = infer_relative_comparison_type(
                obs.raw_value,
                ev_spans[0].get("quote", "") if ev_spans else "",
                (getattr(obs, "comparison_type", None) or "absolute").strip() or "absolute",
            )
            obs_baseline = (getattr(obs, "baseline_subject_name", None) or "").strip()
            if is_v56 and not obs_baseline and str(eff_comp_type).startswith("relative"):
                q_str_obs = " ".join(str(sp.get("quote") or "") for sp in ev_spans)
                obs_baseline = extract_baseline_subject_name(q_str_obs, obs.raw_value)
            obs_quarantined = pid in quarantined_pages
            obs_row = {
                "fact_id": fid,
                "page_id": pid,
                "block_id": parsed.block_id,
                "subject_key": subj[2],
                "subject_label": subj[0],
                "subject_key_field": subj[1],
                "trait_key": trait_key,
                "obs_inferred_unit": inferred_unit,
                "raw_obs": obs.model_dump(),
                "gia_tri_min": None,
                "gia_tri_max": None,
                "canonical_unit": "",
                "raw_value": obs.raw_value,
                "unit_raw": obs.unit_raw or "",
                "unit_conversion_status": "non_numeric",
                "season": obs.season or "",
                "conflict_flag": False,
                "stage_name": obs.stage_name,
                "condition_names": obs.condition_names,
                "location_names": obs.location_names,
                "comparison_type": eff_comp_type,
                "baseline_subject_name": obs_baseline,
                "ocr_temp_suspect": False,
                "source_quarantined": obs_quarantined,
                "ev_spans": ev_spans,
                "run_id": blk_run_id,
            }
            valid_observations.append(obs_row)

        # 2) PesticideGuidances (HuongDanDacTri) with Gate 3 Safety
        for pg in parsed.pesticide_guidances:
            ev_spans = spans_by_item.get(pg.local_id)
            if not ev_spans:
                continue
            subj = local_ref_map.get(pg.subject_local_id, default_subj)
            if default_subj[0] == "GiongCay" and subj == ("CayTrong", "crop_key", crop_key_for_page):
                subj = default_subj
            if subj[1] == "concept_key":
                referenced_concepts.add(subj[2])
            fid = f"pest:{parsed.block_id}:{pg.local_id}"
            allow_specific, gate3_findings = check_pesticide_safety(pg.model_dump())
            for gf in gate3_findings:
                if isinstance(gf, dict):
                    gf.setdefault("page_id", pid)
                    gf.setdefault("block_id", parsed.block_id)
                    gf.setdefault("fact_id", fid)
                    if not allow_specific and gf.get("code") == "UNTARGETED_OR_INCOMPLETE_PESTICIDE_GUIDANCE":
                        gf["tier"] = "tier2_clustered"
                        gf["code"] = "GENERIC_UNTARGETED_SUPPRESSED"
                        gf["message"] = "Khuyến cáo BVTV chung chung/thiếu đích cụ thể đã được gắn cờ generic_untargeted=true và loại khỏi truy vấn đặc trị."
            triage.extend(gate3_findings)
            pg_quarantined = pid in quarantined_pages
            pg_reg = assess_pesticide_regulatory_status({
                "fact_id": fid,
                "target_pest_names": pg.target_pest_names,
                "product_names": pg.product_names,
                "active_ingredient_names": pg.active_ingredient_names,
                "summary": f"{pg.dosage_text or ''} {pg.timing_text or ''}".strip(),
                "quote": " ".join(str(sp.get("quote") or "") for sp in ev_spans),
                "source_quarantined": pg_quarantined,
            })
            bundle.pesticide_guidances.append({
                "fact_id": fid,
                "dosage_text": pg.dosage_text or "",
                "timing_text": pg.timing_text or "",
                "generic_untargeted": not allow_specific,
                "source_quarantined": pg_quarantined,
                "regulatory_status": pg_reg["regulatory_status"],
                "banned_materials": pg_reg["banned_materials"],
            })
            _add_edge(bundle.edges, "CO_HUONG_DAN_DAC_TRI", subj[0], subj[1], subj[2], "HuongDanDacTri", "fact_id", fid)
            for sp in ev_spans:
                _add_edge(bundle.edges, "CHUNG_MINH_BOI", "HuongDanDacTri", "fact_id", fid, "DoanVanBan", "unit_id", sp["unit_id"], sp)
            _add_edge(bundle.edges, "TAO_BOI", "HuongDanDacTri", "fact_id", fid, "PhienChay", "run_id", blk_run_id)

            clean_pests, clean_products, clean_actives = filter_pesticide_terms(
                pg.target_pest_names, pg.product_names, pg.active_ingredient_names
            )
            for pest_name in clean_pests:
                pk = edc.canonicalize_domain_concept("SauBenh", pest_name)
                referenced_concepts.add(pk)
                _add_edge(bundle.edges, "DAC_TRI_CHO", "HuongDanDacTri", "fact_id", fid, "SauBenh", "concept_key", pk)
                for sp in ev_spans:
                    _add_edge(
                        bundle.edges,
                        "BI_HAI_BOI",
                        subj[0],
                        subj[1],
                        subj[2],
                        "SauBenh",
                        "concept_key",
                        pk,
                        {
                            "unit_id": sp["unit_id"],
                            "quote": sp["quote"],
                            "span_hash": sp["span_hash"],
                            "run_id": blk_run_id,
                            **({"source_quarantined": True} if pg_quarantined else {}),
                        },
                    )
            product_keys: list[str] = []
            for prod_name in clean_products:
                act_norm = norm_vi_key(normalize_concept_surface("HoatChatDuongChat", prod_name))
                if act_norm in declared_active_norms:
                    ak = edc.canonicalize_domain_concept("HoatChatDuongChat", prod_name)
                    referenced_concepts.add(ak)
                    _add_edge(bundle.edges, "SU_DUNG_VAT_TU", "HuongDanDacTri", "fact_id", fid, "HoatChatDuongChat", "concept_key", ak)
                    continue
                mk = edc.canonicalize_domain_concept("SanPhamVatTu", prod_name)
                referenced_concepts.add(mk)
                if mk not in product_keys:
                    product_keys.append(mk)
                _add_edge(bundle.edges, "SU_DUNG_VAT_TU", "HuongDanDacTri", "fact_id", fid, "SanPhamVatTu", "concept_key", mk)
            for act_name in clean_actives:
                ak = edc.canonicalize_domain_concept("HoatChatDuongChat", act_name)
                referenced_concepts.add(ak)
                _add_edge(bundle.edges, "SU_DUNG_VAT_TU", "HuongDanDacTri", "fact_id", fid, "HoatChatDuongChat", "concept_key", ak)
                if len(product_keys) == 1:
                    _add_edge(
                        bundle.edges,
                        "CHUA_HOAT_CHAT",
                        "SanPhamVatTu",
                        "concept_key",
                        product_keys[0],
                        "HoatChatDuongChat",
                        "concept_key",
                        ak,
                        {
                            "provenance": "pesticide_guidance_structure",
                            "source_page_id": pid,
                            "unit_id": ev_spans[0]["unit_id"],
                        },
                    )

        # 3) CultivationSteps (BuocCanhTac)
        step_id_map: dict[str, str] = {}
        for cs in parsed.cultivation_steps:
            ev_spans = spans_by_item.get(cs.local_id)
            if not ev_spans:
                continue
            subj = local_ref_map.get(cs.subject_local_id, default_subj)
            if default_subj[0] == "GiongCay" and subj == ("CayTrong", "crop_key", crop_key_for_page):
                subj = default_subj
            if subj[1] == "concept_key":
                referenced_concepts.add(subj[2])
            fid = f"step:{parsed.block_id}:{cs.local_id}"
            step_id_map[cs.local_id] = fid
            stage_note = ""
            if cs.stage_name and not is_valid_concept_phrase("GiaiDoanSinhTruong", cs.stage_name):
                stage_note = cs.stage_name.strip()
            cond_notes: list[str] = []
            for cond in cs.condition_names:
                if is_valid_concept_phrase("DieuKienMoiTruong", cond):
                    ck = edc.canonicalize_domain_concept("DieuKienMoiTruong", cond)
                    referenced_concepts.add(ck)
                    _add_edge(bundle.edges, "TRONG_DIEU_KIEN", "BuocCanhTac", "fact_id", fid, "DieuKienMoiTruong", "concept_key", ck)
                elif cond.strip():
                    cond_notes.append(cond.strip())
            raw_avoid_inputs = [
                str(x).strip()
                for x in (getattr(cs, "avoid_input_names", None) or [])
                if str(x).strip() and not is_non_material_phrase(str(x))
            ]
            prohibit_clauses = [
                norm_vi_key(m.group(0))
                for m in re.finditer(
                    r"(?:tuyệt\s+đối\s+không|không\s+nên|không\s+được|cấm)[^.;\n]{2,80}",
                    cs.summary or "",
                    re.IGNORECASE,
                )
            ]
            effective_inputs: list[str] = []
            avoid_inputs: list[str] = list(raw_avoid_inputs)
            avoid_norms_seen = {norm_vi_key(x) for x in avoid_inputs}
            for inp in cs.input_names:
                inp_nk = norm_vi_key(inp)
                if inp_nk and any(re.search(rf"(?<!\w){re.escape(inp_nk)}(?!\w)", cl) for cl in prohibit_clauses):
                    if inp_nk not in avoid_norms_seen and not is_non_material_phrase(inp):
                        avoid_inputs.append(inp)
                        avoid_norms_seen.add(inp_nk)
                else:
                    effective_inputs.append(inp)
            if prohibit_clauses:
                for ent in parsed.entities:
                    if ent.sub_label in {"SanPhamVatTu", "HoatChatDuongChat"}:
                        enk = norm_vi_key(ent.ten)
                        if (
                            enk
                            and enk not in avoid_norms_seen
                            and not is_non_material_phrase(ent.ten)
                            and any(re.search(rf"(?<!\w){re.escape(enk)}(?!\w)", cl) for cl in prohibit_clauses)
                        ):
                            avoid_inputs.append(ent.ten)
                            avoid_norms_seen.add(enk)
            if not avoid_inputs and prohibit_clauses:
                for m_av in re.finditer(
                    r"(?:tuyệt\s+đối\s+không|không\s+nên|không\s+được|cấm)\s+(?:dùng|sử\s+dụng|bón|phun|pha|trộn|tưới|xịt)\s+([^.;\n]+)",
                    cs.summary or "",
                    re.IGNORECASE,
                ):
                    frag = re.split(
                        r"\b(?:khi|vì|do|để|trên|ở|vào|lúc|giai\s+đoạn|quá\s+nhiều|muộn|sớm)\b",
                        m_av.group(1),
                        maxsplit=1,
                        flags=re.IGNORECASE,
                    )[0]
                    for part_av in re.split(r"\s*(?:,|/|\bvà\b|\bhoặc\b)\s*", frag, flags=re.IGNORECASE):
                        cand_av = re.sub(r"\s+", " ", part_av).strip(" .,:;")
                        cand_nk = norm_vi_key(cand_av)
                        if (
                            cand_av
                            and len(cand_av) >= 2
                            and len(cand_av.split()) <= 6
                            and not is_non_material_phrase(cand_av)
                            and cand_nk not in avoid_norms_seen
                        ):
                            avoid_inputs.append(cand_av)
                            avoid_norms_seen.add(cand_nk)

            step_quote_txt = " ".join(str(sp.get("quote") or "") for sp in ev_spans)
            step_quote_low = step_quote_txt.lower()
            step_patches = (cur_v53.get("fact_patches") or {}).get(fid, {}) if is_v56 else {}
            drop_avoid_set = {norm_vi_key(x) for x in (step_patches.get("drop_avoid_materials") or [])}
            clean_avoid_inputs = [
                av for av in avoid_inputs
                if not is_non_material_phrase(av)
                and norm_vi_key(av) != "rãnh"
                and norm_vi_key(av) not in drop_avoid_set
                and not (norm_vi_key(av) == "hạt giống" and "hạt giống ở ruộng bị bệnh" in step_quote_low)
            ]
            if is_v56 and step_patches.get("subject_key"):
                subj = ("GiongCay" if str(step_patches["subject_key"]).startswith("variety:") else "CayTrong",
                        "variety_key" if str(step_patches["subject_key"]).startswith("variety:") else "crop_key",
                        str(step_patches["subject_key"]))
            step_summary = normalize_chemical_ocr_text(cs.summary or "") if is_v56 else cs.summary
            step_quarantined = pid in quarantined_pages
            step_ocr_suspect = has_ocr_degree_artifact(f"{step_summary or ''} {step_quote_txt}")
            if step_ocr_suspect:
                triage.extend([{
                    "tier": "tier1_auto",
                    "code": "OCR_DEGREE_ARTIFACT_FLAGGED",
                    "page_id": pid,
                    "fact_id": fid,
                }])
            step_reg = assess_pesticide_regulatory_status({
                "fact_id": fid,
                "materials": effective_inputs,
                "avoid_materials": clean_avoid_inputs,
                "summary": step_summary or "",
                "quote": step_quote_txt,
                "source_quarantined": step_quarantined,
            })
            bundle.cultivation_steps.append({
                "fact_id": fid,
                "phase": cs.phase,
                "step_order": cs.step_order or 0,
                "summary": step_summary,
                "stage_name": cs.stage_name or "",
                "condition_names": list(cs.condition_names),
                "location_names": list(cs.location_names),
                "avoid_input_names": clean_avoid_inputs,
                "stage_note": stage_note,
                "condition_notes": cond_notes,
                "ocr_temp_suspect": step_ocr_suspect,
                "source_quarantined": step_quarantined,
                "regulatory_status": step_reg["regulatory_status"],
                "banned_materials": step_reg["banned_materials"],
            })
            _add_edge(bundle.edges, "CO_BUOC_CANH_TAC", subj[0], subj[1], subj[2], "BuocCanhTac", "fact_id", fid)
            for sp in ev_spans:
                _add_edge(bundle.edges, "CHUNG_MINH_BOI", "BuocCanhTac", "fact_id", fid, "DoanVanBan", "unit_id", sp["unit_id"], sp)
            _add_edge(bundle.edges, "TAO_BOI", "BuocCanhTac", "fact_id", fid, "PhienChay", "run_id", blk_run_id)
            if cs.stage_name and is_valid_concept_phrase("GiaiDoanSinhTruong", cs.stage_name):
                sk = edc.canonicalize_domain_concept("GiaiDoanSinhTruong", cs.stage_name)
                referenced_concepts.add(sk)
                _add_edge(bundle.edges, "O_GIAI_DOAN", "BuocCanhTac", "fact_id", fid, "GiaiDoanSinhTruong", "concept_key", sk)
            for inp in effective_inputs:
                if not inp or not inp.strip() or is_non_material_phrase(inp):
                    continue
                act_norm = norm_vi_key(normalize_concept_surface("HoatChatDuongChat", inp))
                inp_norm = norm_vi_key(inp)
                bare_var_str = _strip_generic_prefix(inp, "giống")
                bare_var_norm = norm_vi_key(bare_var_str)
                bare_var_code = _compact_code_key(bare_var_str)
                local_vkey = (
                    known_variety_by_norm.get((tax_page.crop_slug, bare_var_norm))
                    or (known_variety_by_norm.get((tax_page.crop_slug, bare_var_code)) if bare_var_code else None)
                )
                global_vkey = (
                    known_variety_global.get(bare_var_norm)
                    or (known_variety_global.get(bare_var_code) if bare_var_code else None)
                )
                bare_grp_norm = norm_vi_key(_strip_generic_prefix(inp, "nhóm"))
                if act_norm in declared_active_norms:
                    ak = edc.canonicalize_domain_concept("HoatChatDuongChat", inp)
                    referenced_concepts.add(ak)
                    _add_edge(bundle.edges, "SU_DUNG_VAT_TU", "BuocCanhTac", "fact_id", fid, "HoatChatDuongChat", "concept_key", ak)
                elif inp_norm in known_crop_by_norm:
                    _add_edge(bundle.edges, "LIEN_QUAN_DEN", "BuocCanhTac", "fact_id", fid, "CayTrong", "crop_key", known_crop_by_norm[inp_norm])
                elif local_vkey:
                    _add_edge(bundle.edges, "LIEN_QUAN_DEN", "BuocCanhTac", "fact_id", fid, "GiongCay", "variety_key", local_vkey)
                elif global_vkey:
                    _add_edge(bundle.edges, "LIEN_QUAN_DEN", "BuocCanhTac", "fact_id", fid, "GiongCay", "variety_key", global_vkey)
                elif bare_grp_norm in known_group_by_norm:
                    _add_edge(bundle.edges, "LIEN_QUAN_DEN", "BuocCanhTac", "fact_id", fid, "NhomCay", "key", known_group_by_norm[bare_grp_norm])
                else:
                    ik = edc.canonicalize_domain_concept("SanPhamVatTu", inp)
                    referenced_concepts.add(ik)
                    _add_edge(bundle.edges, "SU_DUNG_VAT_TU", "BuocCanhTac", "fact_id", fid, "SanPhamVatTu", "concept_key", ik)
            for av in clean_avoid_inputs:
                if not av or not av.strip():
                    continue
                act_norm = norm_vi_key(normalize_concept_surface("HoatChatDuongChat", av))
                if act_norm in declared_active_norms:
                    ak = edc.canonicalize_domain_concept("HoatChatDuongChat", av)
                    referenced_concepts.add(ak)
                    _add_edge(bundle.edges, "TRANH_VAT_TU", "BuocCanhTac", "fact_id", fid, "HoatChatDuongChat", "concept_key", ak)
                else:
                    ik = edc.canonicalize_domain_concept("SanPhamVatTu", av)
                    referenced_concepts.add(ik)
                    _add_edge(bundle.edges, "TRANH_VAT_TU", "BuocCanhTac", "fact_id", fid, "SanPhamVatTu", "concept_key", ik)
            for loc in cs.location_names:
                lk = edc.canonicalize_domain_concept("DiaDanh", loc)
                referenced_concepts.add(lk)
                _add_edge(bundle.edges, "AP_DUNG_TAI", "BuocCanhTac", "fact_id", fid, "DiaDanh", "concept_key", lk)

        for cs in parsed.cultivation_steps:
            if cs.replaces_local_id and cs.local_id in step_id_map and cs.replaces_local_id in step_id_map:
                _add_edge(
                    bundle.edges,
                    "THAY_THE_CHO",
                    "BuocCanhTac",
                    "fact_id",
                    step_id_map[cs.local_id],
                    "BuocCanhTac",
                    "fact_id",
                    step_id_map[cs.replaces_local_id],
                )

        # 4) DirectRelations
        for dr in parsed.direct_relations:
            ev_spans = spans_by_item.get(dr.local_id)
            if not ev_spans:
                continue
            if is_quarantined_pid and _all_spans_0000(ev_spans):
                # Chặn cạnh infobox nhiễm chéo sinh ra từ :0000 của trang cách ly (vd CO_XUAT_XU_TU -> Đài Loan trên pid=382)
                continue
            src = local_ref_map.get(dr.source_local_id)
            dst = local_ref_map.get(dr.target_local_id)
            if not src or not dst:
                continue
            rel_type = dr.rel_type
            src_lbl = edc.concepts[src[2]].sub_label if (src[1] == "concept_key" and src[2] in edc.concepts) else src[0]
            dst_lbl = edc.concepts[dst[2]].sub_label if (dst[1] == "concept_key" and dst[2] in edc.concepts) else dst[0]
            if rel_type == "THUOC_PHAN_LOAI" and src_lbl == "PhanLoaiSinhHoc" and dst_lbl == "PhanLoaiSinhHoc":
                continue
            if rel_type == "THUOC_PHAN_LOAI" and dst_lbl != "PhanLoaiSinhHoc":
                if dst_lbl in {"CayTrong", "NhomCay", "PhanNhomGiong"} and src_lbl in {"GiongCay", "CayTrong", "PhanNhomGiong"}:
                    rel_type = "BAO_GOM"
                    src, dst = dst, src
                    src_lbl, dst_lbl = dst_lbl, src_lbl
                else:
                    continue
            elif rel_type in {"CO_XUAT_XU_TU", "KHANG", "THICH_NGHI_TAI"} and dst_lbl == "DieuKienMoiTruong":
                rel_type = "THICH_HOP_VOI"
            elif rel_type == "CO_XUAT_XU_TU" and dst_lbl == "TacGiaDonVi":
                rel_type = "DUOC_CHON_TAO_BOI"
            elif rel_type == "BAO_GOM" and src_lbl == "PhanNhomGiong" and dst_lbl == "CayTrong":
                src, dst = dst, src
                src_lbl, dst_lbl = dst_lbl, src_lbl
            elif (
                rel_type == "BAO_GOM"
                and dst_lbl == "BoPhanCay"
                and dst[1] == "concept_key"
                and dst[2] in edc.concepts
                and _is_generic_plant_part(
                    edc.concepts[dst[2]].ten,
                    block_crop_names,
                    is_variety_page=(default_subj[0] == "GiongCay"),
                    variety_names=page_variety_norms,
                )
            ):
                continue

            polarity_text = f"{ev_spans[0].get('quote', '')} {dr.qualifier_text or ''}".lower()
            if rel_type == "THICH_HOP_VOI" and any(kw in polarity_text for kw in ("không chịu được", "không thích hợp")):
                rel_type = "NHAY_CAM_VOI"
            elif rel_type == "KHANG" and any(kw in polarity_text for kw in ("nhiễm nhẹ", "hơi nhiễm")):
                rel_type = "BI_HAI_BOI"

            if (
                rel_type in {"DUNG_DE", "BI_HAI_BOI"}
                and src_lbl == "BoPhanCay"
                and src[1] == "concept_key"
                and src[2] in edc.concepts
                and _is_generic_plant_part(
                    edc.concepts[src[2]].ten,
                    block_crop_names,
                    is_variety_page=(default_subj[0] == "GiongCay"),
                    variety_names=page_variety_norms,
                )
            ):
                src = default_subj
                src_lbl = default_subj[0]

            if default_subj[0] == "GiongCay":
                parent_crop_ref = ("CayTrong", "crop_key", crop_key_for_page)
                if rel_type in _VARIETY_REANCHOR_OUT_RELS and src == parent_crop_ref:
                    src = default_subj
                    src_lbl = default_subj[0]
            if src == dst:
                continue
            if src[1] == "concept_key":
                referenced_concepts.add(src[2])
            if dst[1] == "concept_key":
                referenced_concepts.add(dst[2])
            _add_edge(
                bundle.edges,
                rel_type,
                src_lbl,
                src[1],
                src[2],
                dst_lbl,
                dst[1],
                dst[2],
                {
                    "qualifier_text": dr.qualifier_text or "",
                    "unit_id": ev_spans[0]["unit_id"],
                    "quote": ev_spans[0]["quote"],
                    "span_hash": ev_spans[0]["span_hash"],
                    "run_id": blk_run_id,
                    **({"source_quarantined": True} if is_quarantined_pid else {}),
                },
            )

        # Also connect any extracted concept entities that only had standalone mentions (0 orphan guarantee)
        fact_concept_norms = {
            norm_vi_key(name)
            for obs in parsed.trait_observations
            for name in (obs.trait_name, obs.stage_name, *obs.condition_names, *obs.location_names)
            if name
        }
        fact_concept_norms.update(
            norm_vi_key(name)
            for pg in parsed.pesticide_guidances
            for name in (*pg.target_pest_names, *pg.product_names, *pg.active_ingredient_names)
            if name
        )
        fact_concept_norms.update(
            norm_vi_key(name)
            for step in parsed.cultivation_steps
            for name in (
                step.stage_name,
                *step.condition_names,
                *step.input_names,
                *(getattr(step, "avoid_input_names", None) or []),
                *step.location_names,
            )
            if name
        )
        pest_vs_pest_targets = {
            e["dst_key"]
            for e in bundle.edges
            if e["rel_type"] == "BI_HAI_BOI" and e["src_label"] == "SauBenh" and e["dst_label"] == "SauBenh"
        }
        for ent in parsed.entities:
            ref = local_ref_map.get(ent.local_id)
            if ref and ref[1] == "concept_key" and norm_vi_key(ent.ten) in fact_concept_norms:
                referenced_concepts.add(ref[2])
            if ref and ref[1] == "concept_key" and ref[2] not in referenced_concepts and ref[2] in edc.concepts:
                ev_spans = spans_by_item.get(ent.local_id)
                if not ev_spans:
                    continue
                if is_quarantined_pid and _all_spans_0000(ev_spans):
                    continue
                sub = edc.concepts[ref[2]].sub_label
                rel_by_sub = {
                    "SauBenh": "BI_HAI_BOI",
                    "DieuKienMoiTruong": "THICH_HOP_VOI",
                    "DiaDanh": "THICH_NGHI_TAI",
                    "CongDungSanPham": "DUNG_DE",
                    "BoPhanCay": "BAO_GOM",
                    "TaiNguyenGen": "CO_TAI_NGUYEN_GEN",
                    "TacGiaDonVi": "DUOC_CHON_TAO_BOI",
                    "GiaiDoanSinhTruong": "CO_GIAI_DOAN",
                    "TrieuChung": "CO_TRIEU_CHUNG",
                }
                rel = rel_by_sub.get(sub, "LIEN_QUAN_DEN")
                if sub == "SauBenh" and (
                    _BIOCONTROL_PREFIX_RE.match(edc.concepts[ref[2]].ten)
                    or ref[2] in pest_vs_pest_targets
                ):
                    rel = "LIEN_QUAN_DEN"
                _add_edge(
                    bundle.edges,
                    rel,
                    default_subj[0],
                    default_subj[1],
                    default_subj[2],
                    sub,
                    "concept_key",
                    ref[2],
                    {
                        "unit_id": ev_spans[0]["unit_id"],
                        "quote": ev_spans[0]["quote"],
                        "span_hash": ev_spans[0]["span_hash"],
                        "run_id": blk_run_id,
                        **({"source_quarantined": True} if is_quarantined_pid else {}),
                    },
                )
                referenced_concepts.add(ref[2])

    # Bầu đơn vị SI chuẩn theo đa số cho mỗi TinhTrang (tránh bị observation đầu tiên khóa cứng '%' cho Năng suất)
    unit_votes_by_trait: dict[str, Counter[str]] = {}
    for obs_row in valid_observations:
        u_inf = obs_row["obs_inferred_unit"]
        if u_inf:
            unit_votes_by_trait.setdefault(obs_row["trait_key"], Counter())[u_inf] += 1
    for tk, counts in unit_votes_by_trait.items():
        if tk not in edc.concepts:
            continue
        cur_u = (edc.concepts[tk].properties.get("canonical_unit") or "").strip()
        if not cur_u:
            winner_u = max(counts.items(), key=lambda kv: (kv[1], 0 if kv[0] == "%" else 1, kv[0]))[0]
            edc.concepts[tk].properties["canonical_unit"] = winner_u
            if edc.concepts[tk].properties.get("scale_type") == "nominal":
                edc.concepts[tk].properties["scale_type"] = "ratio"

    for obs_row in valid_observations:
        # Bảng Tam giác U (page_id == 720): gắn đúng chủ thể từng loài Brassica thay vì dồn hết vào Cải dầu
        if obs_row["page_id"] == 720:
            q_720 = " ".join(str(sp.get("quote") or "") for sp in obs_row["ev_spans"])
            if "Loài: Brassica rapa" in q_720 and "crop:turnip_rape:extracted" in crops_map:
                obs_row["subject_label"], obs_row["subject_key_field"], obs_row["subject_key"] = (
                    "CayTrong", "crop_key", "crop:turnip_rape:extracted"
                )
            elif "Loài: Brassica juncea" in q_720:
                cbx_k = "crop:cai_be_xanh:brassica_juncea" if "crop:cai_be_xanh:brassica_juncea" in crops_map else "crop:cai_be_xanh:extracted"
                if cbx_k in crops_map:
                    obs_row["subject_label"], obs_row["subject_key_field"], obs_row["subject_key"] = (
                        "CayTrong", "crop_key", cbx_k
                    )
            elif "Loài: Brassica carinata" in q_720 and "crop:abyssinian_mustard:extracted" in crops_map:
                obs_row["subject_label"], obs_row["subject_key_field"], obs_row["subject_key"] = (
                    "CayTrong", "crop_key", "crop:abyssinian_mustard:extracted"
                )

        tk = obs_row["trait_key"]
        trait_name_pre = edc.concepts[tk].ten if tk in edc.concepts else ""
        trait_unit = (edc.concepts[tk].properties.get("canonical_unit") or "").strip() if tk in edc.concepts else ""
        obs_unit = obs_row["obs_inferred_unit"]
        eff_canon_unit = trait_unit or obs_unit
        if trait_unit and obs_unit and trait_unit != obs_unit:
            _, _, probe_status = EdcCanonicalizer.convert_to_canonical_unit(1.0, 1.0, obs_row["raw_obs"].get("unit_raw"), trait_unit)
            if probe_status == "unconverted":
                eff_canon_unit = obs_unit
        raw_unit_pre = str(obs_row["raw_obs"].get("unit_raw") or "").strip().lower()
        trait_pre_low = trait_name_pre.lower()
        if ("lượng mưa" in trait_pre_low or "rainfall" in trait_pre_low or re.search(r"\bmưa\b", trait_pre_low)) and raw_unit_pre in {"mm", "mm/năm"}:
            eff_canon_unit = "mm/năm" if "năm" in raw_unit_pre else "mm"
        elif "brix" in raw_unit_pre or "brix" in trait_pre_low:
            eff_canon_unit = "°Brix"
        phys = validate_observation_physics_and_units(obs_row["raw_obs"], eff_canon_unit)
        for tf in phys["findings"]:
            if isinstance(tf, dict):
                tf.setdefault("page_id", obs_row["page_id"])
                tf.setdefault("block_id", obs_row["block_id"])
                tf.setdefault("fact_id", obs_row["fact_id"])
        triage.extend(phys["findings"])
        obs_row["gia_tri_min"] = phys["canonical_min"]
        obs_row["gia_tri_max"] = phys["canonical_max"]
        obs_row["canonical_unit"] = phys["canonical_unit"]
        obs_row["unit_conversion_status"] = phys["unit_conversion_status"]
        if is_v56:
            f_patch = (cur_v53.get("fact_patches") or {}).get(obs_row["fact_id"])
            if f_patch:
                if "gia_tri_min" in f_patch:
                    obs_row["gia_tri_min"] = f_patch["gia_tri_min"]
                if "gia_tri_max" in f_patch:
                    obs_row["gia_tri_max"] = f_patch["gia_tri_max"]
                if f_patch.get("raw_value"):
                    obs_row["raw_value"] = str(f_patch["raw_value"])
                if f_patch.get("unit_raw"):
                    obs_row["unit_raw"] = str(f_patch["unit_raw"])
                if f_patch.get("canonical_unit"):
                    obs_row["canonical_unit"] = str(f_patch["canonical_unit"])
                    if obs_row.get("gia_tri_min") is not None or obs_row.get("gia_tri_max") is not None:
                        obs_row["unit_conversion_status"] = "canonical"
                if f_patch.get("subject_key"):
                    psk = str(f_patch["subject_key"])
                    if psk.startswith("variety:"):
                        obs_row["subject_label"], obs_row["subject_key_field"], obs_row["subject_key"] = ("GiongCay", "variety_key", psk)
                    elif psk.startswith("crop:"):
                        obs_row["subject_label"], obs_row["subject_key_field"], obs_row["subject_key"] = ("CayTrong", "crop_key", psk)
                    elif psk.startswith("taxon:") and psk in taxa_map:
                        obs_row["subject_label"], obs_row["subject_key_field"], obs_row["subject_key"] = ("PhanLoaiSinhHoc", "taxon_key", psk)
            qual_vi = cur_v53.get("qualitative_vi_map") or {}
            rv_s = str(obs_row.get("raw_value") or "").strip()
            if rv_s in qual_vi:
                obs_row["raw_value"] = qual_vi[rv_s]
            else:
                obs_row["raw_value"] = normalize_chemical_ocr_text(rv_s)

        # Độ cao địa hình (phan_bo_thich_nghi) không quy đổi m -> cm
        obs_tf_pre = assign_trait_family(trait_name_pre, obs_row["canonical_unit"])
        raw_unit_low = str(obs_row.get("unit_raw") or "").strip().lower()
        if obs_tf_pre == "phan_bo_thich_nghi" and obs_row["canonical_unit"] == "cm" and raw_unit_low in {"m", "mét", "met"}:
            if obs_row["gia_tri_min"] is not None:
                obs_row["gia_tri_min"] = round(float(obs_row["gia_tri_min"]) / 100.0, 4)
            if obs_row["gia_tri_max"] is not None:
                obs_row["gia_tri_max"] = round(float(obs_row["gia_tri_max"]) / 100.0, 4)
            obs_row["canonical_unit"] = "m"

        # Ngoại lai Xoài 'một trăm mét' & Lúa OM2517 '3-4%' lỗi gõ của 3-4‰
        mango_outlier = (
            norm_vi_key(str(obs_row.get("raw_value") or "")) == "một trăm"
            and raw_unit_low in {"mét", "m"}
        )
        if mango_outlier:
            obs_row["unit_conversion_status"] = "raw_only"
            obs_row["gia_tri_min"] = None
            obs_row["gia_tri_max"] = None
            obs_row["canonical_unit"] = ""

        om2517_salinity_typo = (
            obs_row["page_id"] == 209
            and ("mặn" in norm_vi_key(trait_name_pre) or obs_tf_pre == "khang_sau_benh_stress")
            and raw_unit_low == "%"
            and bool(re.match(r"^\s*3\s*[-–]\s*4\s*$", str(obs_row.get("raw_value") or "")))
        )

        obs_cunit_str = str(obs_row.get("canonical_unit") or "")
        obs_uraw_str = str(obs_row.get("unit_raw") or "")
        # Chỉ kiểm quote cho fact nhiệt độ/Brix thực sự khi bản thân raw_value không mang giá trị sạch ngoài vùng nghi ngờ OCR
        raw_val_str = str(obs_row.get("raw_value") or "").strip()
        extra_ocr_text = f"{raw_val_str} {obs_uraw_str}"
        if (
            obs_cunit_str.lower() in {"", "°c", "c", "°brix"}
            or obs_uraw_str.strip().lower() in {"", "0c", "oc", "0 c", "o c", "c"}
        ) and not (
            obs_cunit_str == "°C"
            and obs_uraw_str.strip().lower() in {"°c", "độ c"}
            and (obs_row["gia_tri_max"] or obs_row["gia_tri_min"] or 0.0) <= 55.0
            and not re.search(r"(?:[1-4]\d0|[6-9]0)", raw_val_str)
        ):
            extra_ocr_text = f"{extra_ocr_text} {' '.join(str(sp.get('quote') or '') for sp in obs_row['ev_spans'])}"
        extra_ocr = has_ocr_degree_artifact(
            extra_ocr_text,
            unit_raw=obs_uraw_str,
            vmax=obs_row["gia_tri_max"] if obs_row["gia_tri_max"] is not None else obs_row["gia_tri_min"],
            canonical_unit=obs_cunit_str,
        )
        obs_row["ocr_temp_suspect"] = bool(phys.get("ocr_temp_suspect", False)) or extra_ocr or mango_outlier or om2517_salinity_typo
        if is_v57:
            f_patch_ocr = (cur_v53.get("fact_patches") or {}).get(obs_row["fact_id"])
            if f_patch_ocr and "ocr_temp_suspect" in f_patch_ocr:
                obs_row["ocr_temp_suspect"] = bool(f_patch_ocr["ocr_temp_suspect"])
        if extra_ocr and not phys.get("ocr_temp_suspect", False) and obs_row["ocr_temp_suspect"]:
            triage.extend([{
                "tier": "tier1_auto",
                "code": "OCR_DEGREE_ARTIFACT_FLAGGED",
                "page_id": obs_row["page_id"],
                "fact_id": obs_row["fact_id"],
            }])

    # Finalize parallel conflicts across all observations & emit observation nodes + edges
    mark_parallel_conflicts(valid_observations)
    for obs_row in valid_observations:
        fid = obs_row["fact_id"]
        obs_stage_note = ""
        if obs_row["stage_name"] and not is_valid_concept_phrase("GiaiDoanSinhTruong", obs_row["stage_name"]):
            obs_stage_note = obs_row["stage_name"].strip()
        obs_cond_notes = [
            c.strip() for c in obs_row["condition_names"]
            if c.strip() and not is_valid_concept_phrase("DieuKienMoiTruong", c)
        ]
        obs_trait_name = edc.concepts[obs_row["trait_key"]].ten if obs_row["trait_key"] in edc.concepts else ""
        bundle.observations.append({
            "fact_id": fid,
            "trait_name": obs_trait_name,
            "trait_family": assign_trait_family(obs_trait_name, obs_row["canonical_unit"]),
            "gia_tri_min": obs_row["gia_tri_min"],
            "gia_tri_max": obs_row["gia_tri_max"],
            "canonical_unit": obs_row["canonical_unit"],
            "raw_value": obs_row["raw_value"],
            "unit_raw": obs_row["unit_raw"],
            "unit_conversion_status": obs_row["unit_conversion_status"],
            "season": obs_row["season"],
            "conflict_flag": obs_row["conflict_flag"],
            "stage_note": obs_stage_note,
            "condition_notes": obs_cond_notes,
            "stage_name": obs_row["stage_name"],
            "condition_names": obs_row["condition_names"],
            "location_names": obs_row["location_names"],
            "comparison_type": obs_row["comparison_type"],
            "baseline_subject_name": obs_row["baseline_subject_name"],
            "ocr_temp_suspect": obs_row["ocr_temp_suspect"],
            "source_quarantined": bool(obs_row.get("source_quarantined", False)),
        })
        _add_edge(
            bundle.edges,
            "CO_QUAN_SAT",
            obs_row["subject_label"],
            obs_row["subject_key_field"],
            obs_row["subject_key"],
            "QuanSatTinhTrang",
            "fact_id",
            fid,
        )
        _add_edge(bundle.edges, "DO_TINH_TRANG", "QuanSatTinhTrang", "fact_id", fid, "TinhTrang", "concept_key", obs_row["trait_key"])
        for sp in obs_row["ev_spans"]:
            _add_edge(bundle.edges, "CHUNG_MINH_BOI", "QuanSatTinhTrang", "fact_id", fid, "DoanVanBan", "unit_id", sp["unit_id"], sp)
        _add_edge(bundle.edges, "TAO_BOI", "QuanSatTinhTrang", "fact_id", fid, "PhienChay", "run_id", obs_row["run_id"])

        baseline_nm = obs_row.get("baseline_subject_name", "")
        if baseline_nm:
            obs_tax = assessment_by_pid.get(obs_row["page_id"])
            obs_c_slug = obs_tax.crop_slug if obs_tax else ""
            b_bare_var = _strip_generic_prefix(baseline_nm, "giống")
            b_var_nk = norm_vi_key(b_bare_var)
            b_var_code = _compact_code_key(b_bare_var)
            b_crop_nk = norm_vi_key(_strip_generic_prefix(baseline_nm, "cây"))
            b_local_vk = (
                known_variety_by_norm.get((obs_c_slug, b_var_nk))
                or (known_variety_by_norm.get((obs_c_slug, b_var_code)) if b_var_code else None)
            )
            b_global_vk = (
                known_variety_global.get(b_var_nk)
                or (known_variety_global.get(b_var_code) if b_var_code else None)
            )
            b_ckey = known_crop_by_norm.get(norm_vi_key(baseline_nm)) or known_crop_by_norm.get(b_crop_nk)
            target_vk = b_local_vk or b_global_vk
            if target_vk and target_vk != obs_row["subject_key"]:
                if is_v56:
                    _add_edge(
                        bundle.edges,
                        "DOI_CHUNG_VOI",
                        "QuanSatTinhTrang",
                        "fact_id",
                        fid,
                        "GiongCay",
                        "variety_key",
                        target_vk,
                        {"role": "baseline_control", "source_page_id": obs_row["page_id"]},
                    )
                    if obs_row["subject_label"] in {"GiongCay", "CayTrong"}:
                        _add_edge(
                            bundle.edges,
                            "DOI_CHUNG_VOI",
                            obs_row["subject_label"],
                            obs_row["subject_key_field"],
                            obs_row["subject_key"],
                            "GiongCay",
                            "variety_key",
                            target_vk,
                            {
                                "provenance": "observation_baseline",
                                "source_page_id": obs_row["page_id"],
                                **({"unit_id": obs_row["ev_spans"][0]["unit_id"], "quote": obs_row["ev_spans"][0]["quote"]} if obs_row.get("ev_spans") else {}),
                            },
                        )
                else:
                    _add_edge(
                        bundle.edges,
                        "LIEN_QUAN_DEN",
                        "QuanSatTinhTrang",
                        "fact_id",
                        fid,
                        "GiongCay",
                        "variety_key",
                        target_vk,
                        {"role": "baseline_control"},
                    )
            elif b_ckey and b_ckey != obs_row["subject_key"]:
                if is_v56:
                    _add_edge(
                        bundle.edges,
                        "DOI_CHUNG_VOI",
                        "QuanSatTinhTrang",
                        "fact_id",
                        fid,
                        "CayTrong",
                        "crop_key",
                        b_ckey,
                        {"role": "baseline_control", "source_page_id": obs_row["page_id"]},
                    )
                    if obs_row["subject_label"] in {"GiongCay", "CayTrong"}:
                        _add_edge(
                            bundle.edges,
                            "DOI_CHUNG_VOI",
                            obs_row["subject_label"],
                            obs_row["subject_key_field"],
                            obs_row["subject_key"],
                            "CayTrong",
                            "crop_key",
                            b_ckey,
                            {
                                "provenance": "observation_baseline",
                                "source_page_id": obs_row["page_id"],
                                **({"unit_id": obs_row["ev_spans"][0]["unit_id"], "quote": obs_row["ev_spans"][0]["quote"]} if obs_row.get("ev_spans") else {}),
                            },
                        )
                else:
                    _add_edge(
                        bundle.edges,
                        "LIEN_QUAN_DEN",
                        "QuanSatTinhTrang",
                        "fact_id",
                        fid,
                        "CayTrong",
                        "crop_key",
                        b_ckey,
                        {"role": "baseline_control"},
                    )

        if obs_row["stage_name"] and is_valid_concept_phrase("GiaiDoanSinhTruong", obs_row["stage_name"]):
            sk = edc.canonicalize_domain_concept("GiaiDoanSinhTruong", obs_row["stage_name"])
            _add_edge(bundle.edges, "O_GIAI_DOAN", "QuanSatTinhTrang", "fact_id", fid, "GiaiDoanSinhTruong", "concept_key", sk)
        for cond in obs_row["condition_names"]:
            if is_valid_concept_phrase("DieuKienMoiTruong", cond):
                ck = edc.canonicalize_domain_concept("DieuKienMoiTruong", cond)
                _add_edge(bundle.edges, "TRONG_DIEU_KIEN", "QuanSatTinhTrang", "fact_id", fid, "DieuKienMoiTruong", "concept_key", ck)
        for loc in obs_row["location_names"]:
            lk = edc.canonicalize_domain_concept("DiaDanh", loc)
            _add_edge(bundle.edges, "AP_DUNG_TAI", "QuanSatTinhTrang", "fact_id", fid, "DiaDanh", "concept_key", lk)

    # Phân loại lại hoặc loại bỏ các :extracted phi-cây-trồng theo quyết định AI (0 whitelist)
    non_crop_actions = [
        *[
            f
            for f in (extra_triage_findings or [])
            if isinstance(f, dict) and f.get("code") == "AI_NON_CROP_RECLASSIFIED"
        ],
        *(ai_non_crop_actions or []),
    ]
    seen_nc_keys: set[str] = set()
    for act in non_crop_actions:
        ckey = str(act.get("candidate_key") or "").strip()
        target_lbl = str(act.get("suggested_label") or "").strip()
        if (
            not ckey
            or ckey in seen_nc_keys
            or not ckey.endswith(":extracted")
            or ckey not in crops_map
            or target_lbl not in {"NhomCay", "DieuKienMoiTruong", "PhanLoaiSinhHoc", "drop"}
        ):
            continue
        if any(v for v in crop_taxon_meta.get(ckey, ("", ""))):
            continue
        seen_nc_keys.add(ckey)
        cnode = crops_map.pop(ckey)
        ten = cnode["ten"]
        aliases = crop_aliases_map.pop(ckey, set())
        crop_taxon_meta.pop(ckey, None)

        if target_lbl == "drop":
            kept_edges: list[dict[str, Any]] = []
            for e in bundle.edges:
                if e["src_label"] == "CayTrong" and e["src_key"] == ckey:
                    if e["rel_type"] in {"CO_QUAN_SAT", "CO_HUONG_DAN_DAC_TRI", "CO_BUOC_CANH_TAC"}:
                        m = re.match(r"^(?:obs|pest|step):blk:(\d+):", str(e["dst_key"]))
                        if m and int(m.group(1)) in page_primary_subject:
                            p_subj = page_primary_subject[int(m.group(1))]
                            if p_subj != ("CayTrong", "crop_key", ckey):
                                e["src_label"], e["src_key_field"], e["src_key"] = p_subj
                                kept_edges.append(e)
                    continue
                if e["dst_label"] == "CayTrong" and e["dst_key"] == ckey:
                    continue
                kept_edges.append(e)
            bundle.edges[:] = kept_edges
            continue

        if target_lbl == "NhomCay":
            gk, bare_g = _resolve_canonical_group(ten)
            crop_groups_map.setdefault(gk, {"key": gk, "ten": bare_g})
            _register_group_lookup(gk, bare_g)
            _add_edge(bundle.edges, "THUOC_PHAN_LOAI", "NhomCay", "key", gk, "PhanLoaiSinhHoc", "taxon_key", "taxon:plantae", {"provenance": "taxonomy_backbone"})
            target_ref: tuple[str, str, str] = ("NhomCay", "key", gk)
        elif target_lbl == "DieuKienMoiTruong":
            ck = edc.canonicalize_domain_concept("DieuKienMoiTruong", ten, extra_aliases=sorted(aliases))
            if ckey in crop_first_pid:
                concept_first_pid.setdefault(ck, crop_first_pid[ckey])
            actual_sl = edc.concepts[ck].sub_label if ck in edc.concepts else "DieuKienMoiTruong"
            target_ref = (actual_sl, "concept_key", ck)
        else:  # PhanLoaiSinhHoc
            tinfo = _resolve_extracted_taxon_info(ten, {}, taxa_map)
            leaf_tkey = _ensure_taxon_hierarchy(tinfo, source_pid=crop_first_pid.get(ckey))
            target_ref = ("PhanLoaiSinhHoc", "taxon_key", leaf_tkey)

        rewritten_edges: list[dict[str, Any]] = []
        for e in bundle.edges:
            if (
                e["rel_type"] == "THUOC_PHAN_LOAI"
                and e["src_label"] == "CayTrong"
                and e["src_key"] == ckey
                and e["dst_label"] == "PhanLoaiSinhHoc"
            ):
                continue
            if e["src_label"] == "CayTrong" and e["src_key"] == ckey:
                if target_lbl in {"DieuKienMoiTruong", "PhanLoaiSinhHoc"} and e["rel_type"] in {"CO_QUAN_SAT", "CO_HUONG_DAN_DAC_TRI", "CO_BUOC_CANH_TAC"}:
                    m = re.match(r"^(?:obs|pest|step):blk:(\d+):", str(e["dst_key"]))
                    if m and int(m.group(1)) in page_primary_subject:
                        p_subj = page_primary_subject[int(m.group(1))]
                        if p_subj != ("CayTrong", "crop_key", ckey):
                            e["src_label"], e["src_key_field"], e["src_key"] = p_subj
                            rewritten_edges.append(e)
                            continue
                if target_lbl == "DieuKienMoiTruong" and e["rel_type"] in {"BI_HAI_BOI", "BAO_GOM", "DUNG_DE", "LUAN_CANH_VOI", "XEN_CANH_VOI", "KHANG"}:
                    continue
                e["src_label"], e["src_key_field"], e["src_key"] = target_ref
            if e["dst_label"] == "CayTrong" and e["dst_key"] == ckey:
                if target_lbl == "DieuKienMoiTruong" and e["rel_type"] in {"CO_XUAT_XU_TU", "THICH_NGHI_TAI", "KHANG"}:
                    e["rel_type"] = "THICH_HOP_VOI"
                elif target_lbl == "DieuKienMoiTruong" and e["rel_type"] in {"LUAN_CANH_VOI", "XEN_CANH_VOI", "BAO_GOM"}:
                    continue
                e["dst_label"], e["dst_key_field"], e["dst_key"] = target_ref
            rewritten_edges.append(e)
        bundle.edges[:] = rewritten_edges

    bundle.edges[:] = [
        e for e in bundle.edges
        if not (e["src_label"] == e["dst_label"] and e["src_key"] == e["dst_key"])
    ]

    # Tách các nhánh PhanLoaiSinhHoc của sâu bệnh/động vật ra khỏi gốc Plantae (Thực vật)
    taxon_children: dict[str, set[str]] = {}
    plant_linked_taxa: set[str] = set()
    pest_linked_taxa: set[str] = set()
    for e in bundle.edges:
        if e["rel_type"] == "BAO_GOM" and e["src_label"] == "PhanLoaiSinhHoc" and e["dst_label"] == "PhanLoaiSinhHoc":
            taxon_children.setdefault(e["src_key"], set()).add(e["dst_key"])
        elif e["rel_type"] == "THUOC_PHAN_LOAI" and e["dst_label"] == "PhanLoaiSinhHoc":
            if e["src_label"] in {"CayTrong", "NhomCay", "GiongCay", "PhanNhomGiong"}:
                plant_linked_taxa.add(e["dst_key"])
            elif e["src_label"] == "SauBenh":
                pest_linked_taxa.add(e["dst_key"])
        elif e["src_label"] == "SauBenh" and e["dst_label"] == "PhanLoaiSinhHoc":
            pest_linked_taxa.add(e["dst_key"])
        elif e["src_label"] == "PhanLoaiSinhHoc" and e["dst_label"] == "SauBenh":
            pest_linked_taxa.add(e["src_key"])
    if pest_linked_taxa:
        pest_only_roots: set[str] = set()
        for root_t in taxon_children.get("taxon:plantae", set()):
            subtree: set[str] = set()
            q_t = deque([root_t])
            while q_t:
                cur_t = q_t.popleft()
                if cur_t in subtree:
                    continue
                subtree.add(cur_t)
                q_t.extend(taxon_children.get(cur_t, ()))
            if (subtree & pest_linked_taxa) and not (subtree & plant_linked_taxa):
                pest_only_roots.add(root_t)
        if pest_only_roots:
            bundle.edges[:] = [
                e for e in bundle.edges
                if not (
                    e["rel_type"] == "BAO_GOM"
                    and e["src_label"] == "PhanLoaiSinhHoc"
                    and e["src_key"] == "taxon:plantae"
                    and e["dst_label"] == "PhanLoaiSinhHoc"
                    and e["dst_key"] in pest_only_roots
                )
            ]

    # Thăng cấp Trophic phi-whitelist: thiên địch chỉ tấn công sâu bệnh khác hoặc mang tiền tố thiên địch (không hại cây & không bị DAC_TRI_CHO)
    biocontrol_targets = {
        e["dst_key"]
        for e in bundle.edges
        if e["rel_type"] == "BI_HAI_BOI" and e["src_label"] == "SauBenh" and e["dst_label"] == "SauBenh"
    }
    blocked_as_pest = {
        e["dst_key"]
        for e in bundle.edges
        if (
            (e["rel_type"] == "BI_HAI_BOI" and e["src_label"] in {"CayTrong", "GiongCay", "PhanNhomGiong", "NhomCay", "BoPhanCay"})
            or (e["rel_type"] == "DAC_TRI_CHO" and e["src_label"] == "HuongDanDacTri")
        )
    }
    promo_map: dict[str, str] = {}
    for old_ck in list(edc.concepts.keys()):
        old_c = edc.concepts[old_ck]
        if old_c.sub_label != "SauBenh" or old_ck in blocked_as_pest:
            continue
        if old_ck in biocontrol_targets or _BIOCONTROL_PREFIX_RE.match(old_c.ten):
            new_ck = edc.canonicalize_domain_concept(
                "SanPhamVatTu",
                old_c.ten,
                extra_props={**old_c.properties, "vai_tro_sinh_hoc": "thien_dich"},
                extra_aliases=sorted(old_c.aliases | {old_c.ten}),
            )
            edc.concepts[new_ck].properties["vai_tro_sinh_hoc"] = "thien_dich"
            if old_ck in concept_first_pid and new_ck not in concept_first_pid:
                concept_first_pid[new_ck] = concept_first_pid[old_ck]
            promo_map[old_ck] = new_ck
            del edc.concepts[old_ck]
    if promo_map:
        rewritten_edges: list[dict[str, Any]] = []
        for e in bundle.edges:
            sk, dk = e["src_key"], e["dst_key"]
            if sk in promo_map or dk in promo_map:
                e = dict(e)
                if sk in promo_map:
                    e["src_label"] = "SanPhamVatTu"
                    e["src_key_field"] = "concept_key"
                    e["src_key"] = promo_map[sk]
                if dk in promo_map:
                    e["dst_label"] = "SanPhamVatTu"
                    e["dst_key_field"] = "concept_key"
                    e["dst_key"] = promo_map[dk]
                if e["src_key"] == e["dst_key"]:
                    continue
            rewritten_edges.append(e)
        bundle.edges[:] = rewritten_edges

    # Hợp nhất cuối kỳ các CayTrong đồng nghĩa bằng Union-Find + Family Homonym Barrier + AI Clusters
    _merge_crops_union_find(
        crops_map,
        crop_aliases_map,
        crop_taxon_meta,
        bundle.edges,
        ai_crop_clusters=ai_crop_clusters,
    )

    # Dọn sạch bất kỳ alias nhiễm chéo nào còn sót trên các trang cách ly
    for q_pid, forbid_set in quarantined_forbidden_aliases.items():
        subj_q = page_primary_subject.get(q_pid)
        if not subj_q or not forbid_set:
            continue
        if subj_q[0] == "GiongCay" and subj_q[2] in variety_aliases_map:
            variety_aliases_map[subj_q[2]] = {
                a for a in variety_aliases_map[subj_q[2]] if norm_vi_key(a) not in forbid_set
            }
        elif subj_q[0] == "CayTrong" and subj_q[2] in crop_aliases_map:
            crop_aliases_map[subj_q[2]] = {
                a for a in crop_aliases_map[subj_q[2]] if norm_vi_key(a) not in forbid_set
            }

    # Áp dụng curation v5.3/v5.4/v5.5 (<=14 NhomCay, gộp/chuyển nhãn CayTrong, Việt hóa tên, vai_tro, va chạm xuyên nhãn)
    apply_curation_v53(
        crops_map=crops_map,
        crop_aliases_map=crop_aliases_map,
        crop_taxon_meta=crop_taxon_meta,
        crop_first_pid=crop_first_pid,
        crop_groups_map=crop_groups_map,
        group_first_pid=group_first_pid,
        group_aliases_map=group_aliases_map,
        page_primary_subject=page_primary_subject,
        edc=edc,
        concept_first_pid=concept_first_pid,
        edges=bundle.edges,
        taxa_map=taxa_map,
        varieties_map=varieties_map,
        variety_aliases_map=variety_aliases_map,
        variety_first_pid=variety_first_pid,
        variety_subgroups_map=variety_subgroups_map,
        curation=cur_v53,
    )

    if is_v55_or_v56:
        # 1) Tách phân nhóm & giống Brassica juncea khỏi Cải dầu (B. napus) sang Cải bẹ xanh (B. juncea)
        cbx_key = "crop:cai_be_xanh:brassica_juncea" if "crop:cai_be_xanh:brassica_juncea" in crops_map else "crop:cai_be_xanh:extracted"
        canola_sgs = {"canola", "cai_dau_mua_dong", "cai_dau_mua_xuan"}
        moved_juncea_sgs: set[str] = set()
        for sgk in list(variety_subgroups_map.keys()):
            if sgk.startswith("subgroup:cai_dau:") and sgk.split(":")[-1] not in canola_sgs:
                new_sgk = sgk.replace("subgroup:cai_dau:", "subgroup:cai_be_xanh:", 1)
                if new_sgk not in variety_subgroups_map:
                    sg_obj = dict(variety_subgroups_map.pop(sgk))
                    sg_obj["key"] = new_sgk
                    variety_subgroups_map[new_sgk] = sg_obj
                else:
                    variety_subgroups_map.pop(sgk, None)
                moved_juncea_sgs.add(new_sgk)
                for e_sg in bundle.edges:
                    if e_sg["src_label"] == "PhanNhomGiong" and e_sg["src_key"] == sgk:
                        e_sg["src_key"] = new_sgk
                    if e_sg["dst_label"] == "PhanNhomGiong" and e_sg["dst_key"] == sgk:
                        e_sg["dst_key"] = new_sgk
        if cbx_key in crops_map:
            for msg_k in moved_juncea_sgs:
                if not any(e["rel_type"] == "BAO_GOM" and e["src_key"] == cbx_key and e["dst_key"] == msg_k for e in bundle.edges):
                    _add_edge(bundle.edges, "BAO_GOM", "CayTrong", "crop_key", cbx_key, "PhanNhomGiong", "key", msg_k, {"provenance": "taxonomy_backbone"})
        # Chuyển variety:cai_dau:mu_tat_nau -> variety:cai_be_xanh:mu_tat_nau dưới Cải bẹ xanh
        if "variety:cai_dau:mu_tat_nau" in varieties_map and cbx_key in crops_map:
            mtn_v = varieties_map.pop("variety:cai_dau:mu_tat_nau")
            new_mtn_vk = "variety:cai_be_xanh:mu_tat_nau"
            mtn_v["variety_key"] = new_mtn_vk
            varieties_map.setdefault(new_mtn_vk, mtn_v)
            variety_aliases_map.setdefault(new_mtn_vk, set()).update(variety_aliases_map.pop("variety:cai_dau:mu_tat_nau", set()))
            if "variety:cai_dau:mu_tat_nau" in variety_first_pid:
                variety_first_pid.setdefault(new_mtn_vk, variety_first_pid.pop("variety:cai_dau:mu_tat_nau"))
            for e_mtn in bundle.edges:
                if e_mtn["src_label"] == "GiongCay" and e_mtn["src_key"] == "variety:cai_dau:mu_tat_nau":
                    e_mtn["src_key"] = new_mtn_vk
                if e_mtn["dst_label"] == "GiongCay" and e_mtn["dst_key"] == "variety:cai_dau:mu_tat_nau":
                    e_mtn["dst_key"] = new_mtn_vk
            if not any(e["rel_type"] == "BAO_GOM" and e["src_key"] == cbx_key and e["dst_key"] == new_mtn_vk for e in bundle.edges):
                _add_edge(bundle.edges, "BAO_GOM", "CayTrong", "crop_key", cbx_key, "GiongCay", "variety_key", new_mtn_vk, {"provenance": "taxonomy_backbone"})

        # Loại BAO_GOM sai từ Cải dầu (B. napus) -> nhóm B. juncea & loại THUOC_PHAN_LOAI ngoài B. napus trên Cải dầu
        # + đổi subgroup:dau_tuong:lua_nuong -> subgroup:lua:lua_nuong + lọc 5 giống không phải đậu đen + dọn infobox 323/324/351/374/391 & alias nhiễm
        bad_dau_den_vars = {
            "variety:dau_den:dau_do",
            "variety:dau_den:dau_trang",
            "variety:dau_den:dau_trang_lang_son",
            "variety:dau_den:dau_mat_cua",
            "variety:dau_den:dau_cat_lon",
        }
        for bdv in bad_dau_den_vars:
            varieties_map.pop(bdv, None)
            variety_aliases_map.pop(bdv, None)
        for fn_src, fn_dst, fn_ten in (
            ("variety:lua:om42186", "variety:lua:om4218", "OM4218"),
            ("variety:lua:om49006", "variety:lua:om4900", "OM4900"),
        ):
            if fn_src in varieties_map:
                src_fn = varieties_map.pop(fn_src)
                if fn_dst not in varieties_map:
                    src_fn["variety_key"] = fn_dst
                    src_fn["ten"] = fn_ten
                    varieties_map[fn_dst] = src_fn
                variety_aliases_map.setdefault(fn_dst, set()).update(variety_aliases_map.pop(fn_src, set()))
                for e_fn in bundle.edges:
                    if e_fn["src_label"] == "GiongCay" and e_fn["src_key"] == fn_src:
                        e_fn["src_key"] = fn_dst
                    if e_fn["dst_label"] == "GiongCay" and e_fn["dst_key"] == fn_src:
                        e_fn["dst_key"] = fn_dst

        if "subgroup:dau_tuong:lua_nuong" in variety_subgroups_map:
            ln_sg = variety_subgroups_map.pop("subgroup:dau_tuong:lua_nuong")
            ln_sg["key"] = "subgroup:lua:lua_nuong"
            variety_subgroups_map.setdefault("subgroup:lua:lua_nuong", ln_sg)
            for e_ln in bundle.edges:
                if e_ln["src_label"] == "PhanNhomGiong" and e_ln["src_key"] == "subgroup:dau_tuong:lua_nuong":
                    e_ln["src_key"] = "subgroup:lua:lua_nuong"
                if e_ln["dst_label"] == "PhanNhomGiong" and e_ln["dst_key"] == "subgroup:dau_tuong:lua_nuong":
                    e_ln["dst_key"] = "subgroup:lua:lua_nuong"
            if "crop:lua:oryza_sativa" in crops_map and not any(
                e["rel_type"] == "BAO_GOM" and e["src_key"] == "crop:lua:oryza_sativa" and e["dst_key"] == "subgroup:lua:lua_nuong"
                for e in bundle.edges
            ):
                _add_edge(bundle.edges, "BAO_GOM", "CayTrong", "crop_key", "crop:lua:oryza_sativa", "PhanNhomGiong", "key", "subgroup:lua:lua_nuong", {"provenance": "taxonomy_backbone"})

        v55_bad_crop_aliases = {
            "crop:ke_ngon:eleusine_coracana": {"kê chân vịt"},
            "crop:cam:citrus_sinensis": {"cam mật"},
            "crop:day_qua_dai:corchorus_olitorius": {"đay"},
        }
        for c_k, bad_als in v55_bad_crop_aliases.items():
            if c_k in crop_aliases_map:
                crop_aliases_map[c_k] = {a for a in crop_aliases_map[c_k] if norm_vi_key(a) not in bad_als}

        # Hợp nhất mọi variety:man:man_tam_hoa (nếu có từ trang Mận 342) về variety:man_ly:man_tam_hoa
        old_mth = "variety:man:man_tam_hoa"
        canon_mth = "variety:man_ly:man_tam_hoa"
        if old_mth in varieties_map:
            old_v_obj = varieties_map.pop(old_mth)
            if canon_mth not in varieties_map:
                old_v_obj["variety_key"] = canon_mth
                varieties_map[canon_mth] = old_v_obj
            variety_aliases_map.setdefault(canon_mth, set()).update(variety_aliases_map.pop(old_mth, set()))
            if old_mth in variety_first_pid:
                variety_first_pid.setdefault(canon_mth, variety_first_pid.pop(old_mth))
            for e_mth in bundle.edges:
                if e_mth["src_label"] == "GiongCay" and e_mth["src_key"] == old_mth:
                    e_mth["src_key"] = canon_mth
                if e_mth["dst_label"] == "GiongCay" and e_mth["dst_key"] == old_mth:
                    e_mth["dst_key"] = canon_mth

        # Hợp nhất Mận An Phước nhầm sang Mận Lý (từ u:351:0002) về variety:man:man_an_phuoc (Syzygium samarangense)
        bad_map_vk = "variety:man_ly:man_an_phuoc"
        canon_map_vk = "variety:man:man_an_phuoc"
        if bad_map_vk in varieties_map:
            bad_map_obj = varieties_map.pop(bad_map_vk)
            if canon_map_vk not in varieties_map:
                bad_map_obj["variety_key"] = canon_map_vk
                varieties_map[canon_map_vk] = bad_map_obj
            variety_aliases_map.setdefault(canon_map_vk, set()).update(variety_aliases_map.pop(bad_map_vk, set()))
            for e_map in bundle.edges:
                if e_map["src_label"] == "GiongCay" and e_map["src_key"] == bad_map_vk:
                    e_map["src_key"] = canon_map_vk
                if e_map["dst_label"] == "GiongCay" and e_map["dst_key"] == bad_map_vk:
                    e_map["dst_key"] = canon_map_vk

        filtered_v55_edges: list[dict[str, Any]] = []
        for e in bundle.edges:
            rt_e, sk_e, dk_e = e["rel_type"], str(e["src_key"]), str(e["dst_key"])
            if sk_e in bad_dau_den_vars or dk_e in bad_dau_den_vars:
                continue
            if sk_e == "crop:cai_dau:brassica_napus" and (
                (rt_e == "BAO_GOM" and (dk_e in moved_juncea_sgs or dk_e == "variety:cai_be_xanh:mu_tat_nau"))
                or (rt_e == "THUOC_PHAN_LOAI" and dk_e in {"taxon:loai:brassica_juncea", "taxon:loai:brassica_rapa", "taxon:loai:brassica_carinata"})
            ):
                continue
            if sk_e in {old_mth, canon_mth} and "syzygium" in dk_e:
                continue
            if dk_e in {old_mth, canon_mth} and sk_e == "crop:man:syzygium_samarangense":
                continue
            if dk_e == canon_map_vk and sk_e == "crop:man_ly:prunus_salicina":
                continue
            if rt_e == "THUOC_PHAN_LOAI" and sk_e.endswith(":bac_ha_au") and dk_e == "taxon:loai:mentha_arvensis":
                continue
            if rt_e == "THUOC_PHAN_LOAI" and sk_e.endswith(":dau_den_xanh_long") and dk_e == "taxon:loai:vigna_mungo":
                continue
            filtered_v55_edges.append(e)
        bundle.edges[:] = filtered_v55_edges

        # Gắn taxon đầy đủ cho mọi CayTrong theo crop_taxon_overrides nếu còn only_plantae / chưa có taxon cụ thể
        taxon_overrides_v55 = dict(cur_v53.get("crop_taxon_overrides") or {})
        existing_crop_specific_taxa = {
            e["src_key"]
            for e in bundle.edges
            if e["rel_type"] == "THUOC_PHAN_LOAI" and e["src_label"] == "CayTrong" and e["dst_key"] != "taxon:plantae"
        }
        for ckey_t, cnode_t in crops_map.items():
            if ckey_t in existing_crop_specific_taxa:
                continue
            ov = taxon_overrides_v55.get(norm_vi_key(cnode_t.get("ten", "")))
            if not ov:
                continue
            leaf_tk = _ensure_taxon_hierarchy(ov, source_pid=crop_first_pid.get(ckey_t))
            if leaf_tk and leaf_tk != "taxon:plantae":
                _add_edge(bundle.edges, "THUOC_PHAN_LOAI", "CayTrong", "crop_key", ckey_t, "PhanLoaiSinhHoc", "taxon_key", leaf_tk, {"provenance": "taxonomy_backbone"})
                fam_s = str(ov.get("ho") or "").lower()
                sp_s = str(ov.get("loai") or "").lower()
                crop_taxon_meta[ckey_t] = (fam_s, sp_s)
        # Bảo đảm variety:man_ly:man_tam_hoa nối về Mận Lý (Prunus salicina)
        if canon_mth in varieties_map:
            _ensure_taxon_hierarchy({"bo": "Rosales", "ho": "Rosaceae", "chi": "Prunus", "loai": "Prunus salicina"}, source_pid=351)
            if not any(e["rel_type"] == "THUOC_PHAN_LOAI" and e["src_key"] == canon_mth and e["dst_key"] == "taxon:loai:prunus_salicina" for e in bundle.edges):
                _add_edge(bundle.edges, "THUOC_PHAN_LOAI", "GiongCay", "variety_key", canon_mth, "PhanLoaiSinhHoc", "taxon_key", "taxon:loai:prunus_salicina", {"provenance": "taxonomy_backbone", "source_page_id": 351})
            if "crop:man_ly:prunus_salicina" in crops_map and not any(
                e["rel_type"] == "BAO_GOM" and e["src_key"] == "crop:man_ly:prunus_salicina" and e["dst_key"] == canon_mth
                for e in bundle.edges
            ):
                _add_edge(bundle.edges, "BAO_GOM", "CayTrong", "crop_key", "crop:man_ly:prunus_salicina", "GiongCay", "variety_key", canon_mth, {"provenance": "taxonomy_backbone", "source_page_id": 351})

    # Làm sạch chuỗi phân loại sinh học (0 clade/phân tông -inae, đúng thứ tự bậc, 0 Plantae nối tắt, <= 1 cha/taxon)
    finalize_taxon_hierarchy_and_parents(
        taxa_map=taxa_map,
        edges=bundle.edges,
        pest_linked_taxa=pest_linked_taxa,
        triage=triage,
        curation=cur_v53,
    )

    # Mở rộng phủ :NhomCay tất định theo họ thực vật / công dụng cho cây trồng chính chưa có nhóm
    crops_with_group = {
        e["dst_key"]
        for e in bundle.edges
        if e["rel_type"] == "BAO_GOM" and e["src_label"] == "NhomCay" and e["dst_label"] == "CayTrong"
    }
    taxon_parent_map: dict[str, str] = {
        e["dst_key"]: e["src_key"]
        for e in bundle.edges
        if e["rel_type"] == "BAO_GOM" and e["src_label"] == "PhanLoaiSinhHoc" and e["dst_label"] == "PhanLoaiSinhHoc"
    }
    crop_direct_taxa: dict[str, set[str]] = {}
    for e in bundle.edges:
        if e["rel_type"] == "THUOC_PHAN_LOAI" and e["src_label"] == "CayTrong" and e["dst_label"] == "PhanLoaiSinhHoc":
            crop_direct_taxa.setdefault(e["src_key"], set()).add(e["dst_key"])

    def _crop_ancestor_taxa(ck: str) -> set[str]:
        anc: set[str] = set()
        stack = list(crop_direct_taxa.get(ck, ()))
        while stack:
            tk = stack.pop()
            if tk in anc:
                continue
            anc.add(tk)
            pt = taxon_parent_map.get(tk)
            if pt and pt not in anc:
                stack.append(pt)
        return anc

    _SHORT_IND_CROPS = {
        "hướng dương", "mè", "vừng", "thầu dầu", "bông vải", "bông",
        "đay", "đay quả dài", "bạc hà", "cải dầu", "cải camelina",
    }
    _CEREAL_CROPS = {
        "tiểu mạch lai", "ý dĩ", "kê ngón", "kê nhỏ", "kê chân vịt",
        "kê proso", "kiều mạch", "yến mạch", "lúa mạch", "đại mạch",
        "lúa mì", "lúa miến", "cao lương",
    }
    crop_group_overrides = dict(cur_v53.get("crop_group_overrides") or {})
    canon_group_by_key = {str(g["key"]): str(g["ten"]) for g in (cur_v53.get("canonical_nhom_cay") or [])}
    for ck_n, cnode_n in crops_map.items():
        if ck_n in crops_with_group:
            continue
        if not is_v55_or_v56 and (ck_n.endswith(":extracted") or cnode_n.get("vai_tro", "cay_trong") != "cay_trong"):
            continue
        nk_crop = norm_vi_key(cnode_n.get("ten", ""))
        anc_taxa = _crop_ancestor_taxa(ck_n)
        fam_low = crop_taxon_meta.get(ck_n, ("", ""))[0]
        target_grp: tuple[str, str] | None = None
        if is_v55_or_v56 and nk_crop in crop_group_overrides:
            gk_ov = crop_group_overrides[nk_crop]
            gten_ov = canon_group_by_key.get(gk_ov) or (crop_groups_map[gk_ov]["ten"] if gk_ov in crop_groups_map else gk_ov)
            crop_groups_map.setdefault(gk_ov, {"key": gk_ov, "ten": gten_ov})
            target_grp = (gk_ov, gten_ov)
        elif nk_crop == "mía":
            target_grp = ("group:cay_cong_nghiep_ngan_ngay", "Cây công nghiệp ngắn ngày")
        elif nk_crop == "cỏ voi":
            target_grp = ("group:co_lam_thuc_an_cho_gia_suc", "Cỏ làm thức ăn cho gia súc")
        elif nk_crop == "gấc":
            target_grp = ("group:cay_an_qua", "Cây ăn quả")
        elif nk_crop in _SHORT_IND_CROPS:
            target_grp = ("group:cay_cong_nghiep_ngan_ngay", "Cây công nghiệp ngắn ngày")
        elif fam_low == "fabaceae" or "taxon:ho:fabaceae" in anc_taxa:
            target_grp = ("group:cay_ho_dau", "Cây họ đậu")
        elif fam_low == "poaceae" or "taxon:ho:poaceae" in anc_taxa or nk_crop in _CEREAL_CROPS:
            target_grp = ("group:cay_luong_thuc", "Cây lương thực")
        if target_grp and target_grp[0] in crop_groups_map:
            gk_t, _gten_t = target_grp
            src_pid_t = crop_first_pid.get(ck_n)
            if src_pid_t is not None:
                group_first_pid.setdefault(gk_t, src_pid_t)
            edge_props_t: dict[str, Any] = {"provenance": "taxonomy_backbone"}
            if src_pid_t is not None:
                edge_props_t["source_page_id"] = src_pid_t
            _add_edge(bundle.edges, "BAO_GOM", "NhomCay", "key", gk_t, "CayTrong", "crop_key", ck_n, edge_props_t)
            _add_edge(bundle.edges, "THUOC_PHAN_LOAI", "NhomCay", "key", gk_t, "PhanLoaiSinhHoc", "taxon_key", "taxon:plantae", {"provenance": "taxonomy_backbone"})
            crops_with_group.add(ck_n)
    if is_v55_or_v56:
        for gk_all in crop_groups_map:
            if not any(e["rel_type"] == "THUOC_PHAN_LOAI" and e["src_label"] == "NhomCay" and e["src_key"] == gk_all for e in bundle.edges):
                _add_edge(bundle.edges, "THUOC_PHAN_LOAI", "NhomCay", "key", gk_all, "PhanLoaiSinhHoc", "taxon_key", "taxon:plantae", {"provenance": "taxonomy_backbone"})

    # Bảo đảm Domain LCC (kể cả khi loại bỏ hub taxon:plantae): nối mọi cụm domain phụ chưa nối về nút neo Layer 1 theo trang gốc
    page_anchor_by_pid: dict[int, tuple[str, str, str]] = {}
    for e in bundle.edges:
        if e["rel_type"] == "MO_TA_TRONG" and e["dst_label"] == "TaiLieuNguon":
            page_anchor_by_pid.setdefault(int(e["dst_key"]), (e["src_label"], e["src_key_field"], e["src_key"]))
    anchor_keys = (
        {k for k in crops_map if not k.endswith(":extracted")}
        | set(varieties_map.keys())
        | set(crop_groups_map.keys())
        | set(variety_subgroups_map.keys())
        | {a[2] for a in page_anchor_by_pid.values() if a[2] != "taxon:plantae"}
    )
    domain_keys = (
        anchor_keys
        | set(crops_map.keys())
        | {k for k in taxa_map if k != "taxon:plantae"}
        | set(edc.concepts.keys())
        | {o["fact_id"] for o in bundle.observations}
        | {pg["fact_id"] for pg in bundle.pesticide_guidances}
        | {cs["fact_id"] for cs in bundle.cultivation_steps}
    )
    dom_adj: dict[str, set[str]] = {k: set() for k in domain_keys}
    for e in bundle.edges:
        sk, dk = e["src_key"], e["dst_key"]
        if sk == "taxon:plantae" or dk == "taxon:plantae":
            continue
        if sk in dom_adj and dk in dom_adj:
            dom_adj[sk].add(dk)
            dom_adj[dk].add(sk)
    visited_dom: set[str] = set()
    for start_k in sorted(domain_keys):
        if start_k in visited_dom:
            continue
        comp: list[str] = []
        q = deque([start_k])
        visited_dom.add(start_k)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nxt in sorted(dom_adj[cur]):
                if nxt not in visited_dom:
                    visited_dom.add(nxt)
                    q.append(nxt)
        if any(k in anchor_keys for k in comp):
            continue
        attached = False
        for ck in sorted(comp):
            pid_src = concept_first_pid.get(ck)
            if pid_src is None or ck not in edc.concepts:
                continue
            anchor = page_anchor_by_pid.get(pid_src)
            if anchor and anchor[2] in anchor_keys and anchor[2] not in comp:
                _add_edge(
                    bundle.edges,
                    "LIEN_QUAN_DEN",
                    anchor[0],
                    anchor[1],
                    anchor[2],
                    edc.concepts[ck].sub_label,
                    "concept_key",
                    ck,
                    {"inferred_page_context": True},
                )
                attached = True
                break
        if attached:
            continue
        for ckey_iso in sorted(comp):
            pid_src = crop_first_pid.get(ckey_iso)
            if pid_src is None or ckey_iso not in crops_map:
                continue
            anchor = page_anchor_by_pid.get(pid_src)
            if anchor and anchor[2] in anchor_keys and anchor[2] not in comp:
                _add_edge(
                    bundle.edges,
                    "LIEN_QUAN_DEN",
                    anchor[0],
                    anchor[1],
                    anchor[2],
                    "CayTrong",
                    "crop_key",
                    ckey_iso,
                    {"inferred_page_context": True},
                )
                attached = True
                break
        if attached:
            continue
        for tk_iso in sorted(comp):
            pid_src = taxon_first_pid.get(tk_iso)
            if pid_src is None or tk_iso not in taxa_map:
                continue
            anchor = page_anchor_by_pid.get(pid_src)
            if anchor and anchor[2] in anchor_keys and anchor[2] not in comp:
                _add_edge(
                    bundle.edges,
                    "LIEN_QUAN_DEN",
                    anchor[0],
                    anchor[1],
                    anchor[2],
                    "PhanLoaiSinhHoc",
                    "taxon_key",
                    tk_iso,
                    {"inferred_page_context": True},
                )
                attached = True
                break
        if attached:
            continue
        for gk_iso in sorted(comp):
            pid_src = group_first_pid.get(gk_iso)
            if pid_src is None or gk_iso not in crop_groups_map:
                continue
            anchor = page_anchor_by_pid.get(pid_src)
            if anchor and anchor[2] in anchor_keys and anchor[2] not in comp:
                _add_edge(
                    bundle.edges,
                    "LIEN_QUAN_DEN",
                    anchor[0],
                    anchor[1],
                    anchor[2],
                    "NhomCay",
                    "key",
                    gk_iso,
                    {"inferred_page_context": True},
                )
                break

    # Hợp nhất thực thể đồng nghĩa trong cùng sub_label & bắc cầu SauBenh -> TrieuChung (v5.4 vòng 2)
    consolidate_domain_concepts_v54(
        edc=edc,
        edges=bundle.edges,
        concept_first_pid=concept_first_pid,
        triage=triage,
    )

    # Khử trùng lặp trước khi sửa đảo cực, sửa schema & gắn provenance theo đồng xuất hiện
    bundle.edges = _deduplicate_edges(bundle.edges, quarantined_pages=quarantined_pages)
    entity_names_lookup: dict[str, list[str]] = {}
    for ck, cnode in crops_map.items():
        entity_names_lookup[ck] = [cnode.get("ten", ""), *sorted(crop_aliases_map.get(ck, set()))]
    for vk, vnode in varieties_map.items():
        entity_names_lookup[vk] = [vnode.get("ten", ""), *sorted(variety_aliases_map.get(vk, set()))]
    for gk, gnode in crop_groups_map.items():
        entity_names_lookup[gk] = [gnode.get("ten", ""), *sorted(group_aliases_map.get(gk, set()))]
    for sgk, sgnode in variety_subgroups_map.items():
        entity_names_lookup[sgk] = [sgnode.get("ten", "")]
    for tk, tnode in taxa_map.items():
        entity_names_lookup[tk] = [tnode.get("ten", "")]
    for ck, con in edc.concepts.items():
        entity_names_lookup[ck] = [con.ten, *sorted(con.aliases)]

    repair_adverse_thich_hop_voi_edges(
        bundle.edges,
        triage,
        entity_names_by_key=entity_names_lookup,
        promote_chiu_duoc=is_v55_or_v56,
    )
    if is_v56:
        apply_curation_v56(
            bundle=bundle,
            edc=edc,
            taxa_map=taxa_map,
            crops_map=crops_map,
            varieties_map=varieties_map,
            variety_subgroups_map=variety_subgroups_map,
            crop_aliases_map=crop_aliases_map,
            variety_aliases_map=variety_aliases_map,
            page_primary_subject=page_primary_subject,
            curation=cur_v53,
            triage=triage,
        )
    if is_v57:
        apply_curation_v57(
            bundle=bundle,
            edc=edc,
            taxa_map=taxa_map,
            crops_map=crops_map,
            varieties_map=varieties_map,
            variety_subgroups_map=variety_subgroups_map,
            crop_aliases_map=crop_aliases_map,
            variety_aliases_map=variety_aliases_map,
            page_primary_subject=page_primary_subject,
            curation=cur_v53,
            triage=triage,
        )
    repair_schema_and_attach_provenance(
        edges=bundle.edges,
        pesticide_guidances=bundle.pesticide_guidances,
        edc=edc,
        page_primary_subject=page_primary_subject,
        units_by_pid=units_by_pid,
        units_by_id=units_by_id,
        crop_first_pid=crop_first_pid,
        variety_first_pid=variety_first_pid,
        group_first_pid=group_first_pid,
        subgroup_first_pid=subgroup_first_pid,
        taxon_first_pid=taxon_first_pid,
        concept_first_pid=concept_first_pid,
        run_id=run_id,
        triage=triage,
        entity_names_by_key=entity_names_lookup,
    )
    repair_semantic_relationships(
        bundle.edges,
        triage,
        entity_names_by_key=entity_names_lookup,
        units_by_id=units_by_id,
    )
    if is_v57:
        apply_v57_post_semantic_edges(
            bundle.edges,
            cur_v53,
            edc,
            crops_map,
            varieties_map,
            triage,
            units_by_pid=units_by_pid,
            entity_names_by_key=entity_names_lookup,
        )
    bundle.edges = _deduplicate_edges(bundle.edges, quarantined_pages=quarantined_pages)
    bridge_pesticide_active_ingredients(
        edges=bundle.edges,
        edc=edc,
        pesticide_guidances=bundle.pesticide_guidances,
    )
    fids_with_material = {
        e["src_key"]
        for e in bundle.edges
        if e["rel_type"] == "SU_DUNG_VAT_TU" and e["src_label"] == "HuongDanDacTri"
    }
    for pg in bundle.pesticide_guidances:
        if pg["fact_id"] not in fids_with_material:
            pg["generic_untargeted"] = True

    # Bảo đảm Domain LCC sau cùng (0 nút cô lập kể cả khi bỏ taxon:plantae và sau khi sửa schema/curation)
    post_anchor_by_pid: dict[int, tuple[str, str, str]] = {}
    for e in bundle.edges:
        if e["rel_type"] == "MO_TA_TRONG" and e["dst_label"] == "TaiLieuNguon":
            post_anchor_by_pid.setdefault(int(e["dst_key"]), (e["src_label"], e["src_key_field"], e["src_key"]))
    post_anchor_keys = (
        {k for k in crops_map if not k.endswith(":extracted")}
        | set(varieties_map.keys())
        | set(crop_groups_map.keys())
        | set(variety_subgroups_map.keys())
        | {a[2] for a in post_anchor_by_pid.values() if a[2] != "taxon:plantae"}
    )
    post_domain_keys = (
        post_anchor_keys
        | set(crops_map.keys())
        | {k for k in taxa_map if k != "taxon:plantae"}
        | set(edc.concepts.keys())
        | {o["fact_id"] for o in bundle.observations}
        | {pg["fact_id"] for pg in bundle.pesticide_guidances}
        | {cs["fact_id"] for cs in bundle.cultivation_steps}
    )
    post_adj: dict[str, set[str]] = {k: set() for k in post_domain_keys}
    for e in bundle.edges:
        sk, dk = e["src_key"], e["dst_key"]
        if sk == "taxon:plantae" or dk == "taxon:plantae":
            continue
        if sk in post_adj and dk in post_adj:
            post_adj[sk].add(dk)
            post_adj[dk].add(sk)
    post_visited: set[str] = set()
    for start_k in sorted(post_domain_keys):
        if start_k in post_visited:
            continue
        comp: list[str] = []
        q_p = deque([start_k])
        post_visited.add(start_k)
        while q_p:
            cur_p = q_p.popleft()
            comp.append(cur_p)
            for nxt_p in sorted(post_adj[cur_p]):
                if nxt_p not in post_visited:
                    post_visited.add(nxt_p)
                    q_p.append(nxt_p)
        if any(k in post_anchor_keys for k in comp):
            continue
        for k_iso in sorted(comp):
            pid_src = (
                concept_first_pid.get(k_iso)
                or crop_first_pid.get(k_iso)
                or taxon_first_pid.get(k_iso)
                or group_first_pid.get(k_iso)
            )
            if pid_src is None:
                continue
            anchor = post_anchor_by_pid.get(pid_src)
            if not anchor or anchor[2] not in post_anchor_keys or anchor[2] in comp:
                continue
            if k_iso in edc.concepts:
                dst_lbl, dst_kf = edc.concepts[k_iso].sub_label, "concept_key"
            elif k_iso in crops_map:
                dst_lbl, dst_kf = "CayTrong", "crop_key"
            elif k_iso in taxa_map:
                dst_lbl, dst_kf = "PhanLoaiSinhHoc", "taxon_key"
            elif k_iso in crop_groups_map:
                dst_lbl, dst_kf = "NhomCay", "key"
            else:
                continue
            p_units = sorted(units_by_pid.get(pid_src, []), key=lambda x: x["order_index"])
            bridge_props: dict[str, Any] = {
                "inferred_page_context": True,
                "provenance": "page_context_bridge",
                "source_page_id": pid_src,
            }
            if is_v57:
                bridge_props["relation_subtype"] = "page_context_bridge"
            if p_units:
                best_u = p_units[0]
                dst_n_low = ""
                if is_v57:
                    dst_ten_raw = (
                        edc.concepts[k_iso].ten
                        if k_iso in edc.concepts
                        else (
                            crops_map[k_iso].get("ten", "")
                            if k_iso in crops_map
                            else (taxa_map[k_iso].get("ten", "") if k_iso in taxa_map else "")
                        )
                    )
                    dst_n_low = norm_vi_key(str(dst_ten_raw or ""))
                    if len(dst_n_low) >= 2:
                        for cand_u in p_units:
                            ct = str(cand_u.get("clean_text") or "")
                            if ct.startswith("TenCayTrong:") and len(ct) < 80:
                                continue
                            if dst_n_low in norm_vi_key(ct):
                                best_u = cand_u
                                break
                bridge_props["unit_id"] = best_u["unit_id"]
                if is_v56:
                    # Gắn trích dẫn ngắn nguyên văn trong đoạn văn để không còn page_context_bridge thiếu quote
                    first_txt = str(best_u.get("clean_text") or "").strip()
                    if first_txt:
                        sents_u = [s.strip() for s in first_txt.split(".") if s.strip()]
                        chosen_s = sents_u[0] if sents_u else first_txt
                        if is_v57 and len(dst_n_low) >= 2:
                            chosen_s = next((s for s in sents_u if dst_n_low in norm_vi_key(s)), chosen_s)
                        bridge_props["quote"] = chosen_s[:220]
                        bridge_props["span_hash"] = best_u.get("span_hash", "")
            _add_edge(bundle.edges, "LIEN_QUAN_DEN", anchor[0], anchor[1], anchor[2], dst_lbl, dst_kf, k_iso, bridge_props)
            break

    if is_v57:
        apply_v57_post_semantic_edges(
            bundle.edges,
            cur_v53,
            edc,
            crops_map,
            varieties_map,
            triage,
            units_by_pid=units_by_pid,
            entity_names_by_key=entity_names_lookup,
        )
        bundle.edges = _deduplicate_edges(bundle.edges, quarantined_pages=quarantined_pages)

    for ckey, cnode in crops_map.items():
        _finalize_node_names_and_description(cnode, crop_aliases_map.get(ckey, set()))
    for vkey, vnode in varieties_map.items():
        _finalize_node_names_and_description(vnode, variety_aliases_map.get(vkey, set()))
    for gkey, gnode in crop_groups_map.items():
        _finalize_node_names_and_description(gnode, group_aliases_map.get(gkey, set()))
    for sgnode in variety_subgroups_map.values():
        _finalize_node_names_and_description(sgnode, set())
    for tnode in taxa_map.values():
        _finalize_node_names_and_description(tnode, set())

    bundle.taxa = list(taxa_map.values())
    bundle.crop_groups = list(crop_groups_map.values())
    bundle.variety_subgroups = list(variety_subgroups_map.values())
    bundle.crops = list(crops_map.values())
    bundle.varieties = list(varieties_map.values())
    bundle.categories = list(categories_map.values())
    concepts_list: list[dict[str, Any]] = []
    for c in edc.concepts.values():
        if c.sub_label == "TinhTrang":
            c.properties["trait_family"] = assign_trait_family(
                c.ten,
                str(c.properties.get("canonical_unit") or ""),
            )
        c_dict = {
            "concept_key": c.concept_key,
            "sub_label": c.sub_label,
            "ten": c.ten,
            "properties": c.properties,
        }
        _finalize_node_names_and_description(c_dict, c.aliases)
        concepts_list.append(c_dict)
    bundle.concepts = concepts_list
    bundle.edges = _deduplicate_edges(bundle.edges, quarantined_pages=quarantined_pages)

    # Lan truyền cờ source_quarantined=True nhất quán cho mọi cạnh chỉ thuộc trang cách ly hoặc thực thể cách ly
    if quarantined_pages:
        non_q_mo_ta: set[str] = set()
        q_mo_ta_cand: set[str] = set()
        for e in bundle.edges:
            if e["rel_type"] == "MO_TA_TRONG" and e["dst_label"] == "TaiLieuNguon":
                pid_mt = int(e["dst_key"]) if str(e["dst_key"]).isdigit() else None
                if pid_mt in quarantined_pages:
                    q_mo_ta_cand.add(str(e["src_key"]))
                elif pid_mt is not None:
                    non_q_mo_ta.add(str(e["src_key"]))
        pure_q_subjects = q_mo_ta_cand - non_q_mo_ta
        q_fact_keys = {
            *(o["fact_id"] for o in bundle.observations if o.get("source_quarantined")),
            *(pg["fact_id"] for pg in bundle.pesticide_guidances if pg.get("source_quarantined")),
            *(cs["fact_id"] for cs in bundle.cultivation_steps if cs.get("source_quarantined")),
        }
        for e in bundle.edges:
            ep = e.setdefault("props", {})
            ev_uids = list(ep.get("evidence_unit_ids") or [])
            if ep.get("unit_id"):
                ev_uids.append(str(ep["unit_id"]))
            ev_pids = {p_u for u_s in ev_uids if (p_u := _unit_pid(str(u_s))) is not None}
            spid = ep.get("source_page_id")
            if isinstance(spid, int) or (isinstance(spid, str) and spid.isdigit()):
                ev_pids.add(int(spid))
            sk_e, dk_e = str(e["src_key"]), str(e["dst_key"])
            if (
                sk_e in pure_q_subjects
                or dk_e in pure_q_subjects
                or sk_e in q_fact_keys
                or dk_e in q_fact_keys
                or (ev_pids and ev_pids.issubset(quarantined_pages))
            ):
                ep["source_quarantined"] = True
            elif ep.get("source_quarantined") and ev_pids and not ev_pids.issubset(quarantined_pages):
                ep["source_quarantined"] = False

    return bundle


def enrich_communities_v54(
    bundle: GraphBundle,
    *,
    embed_batch_fn: Callable[[list[str]], list[list[float]]] | None = None,
    embedding_dim: int = 384,
) -> list[dict[str, Any]]:
    """Làm giàu tóm tắt định lượng theo giống (từ fact hợp lệ không bị cách ly) và lọc nhiễu nối chéo cho :CongDong."""
    if not bundle.communities:
        return []

    entity_name: dict[str, str] = {}
    crop_keys = {c["crop_key"] for c in bundle.crops}
    variety_keys = {v["variety_key"] for v in bundle.varieties}
    for c in bundle.crops:
        entity_name[c["crop_key"]] = c.get("ten", "")
    for v in bundle.varieties:
        entity_name[v["variety_key"]] = v.get("ten", "")
    for g in bundle.crop_groups:
        entity_name[g["key"]] = g.get("ten", "")
    for con in bundle.concepts:
        entity_name[con["concept_key"]] = con.get("ten", "")

    valid_obs_by_fid: dict[str, dict[str, Any]] = {
        o["fact_id"]: o
        for o in bundle.observations
        if not o.get("source_quarantined", False) and not o.get("ocr_temp_suspect", False)
    }
    quarantined_subjects: set[str] = set()
    for e in bundle.edges:
        if e["rel_type"] in {"CO_QUAN_SAT", "CO_HUONG_DAN_DAC_TRI", "CO_BUOC_CANH_TAC"}:
            fid_q = e["dst_key"]
            if any(
                row.get("fact_id") == fid_q and (row.get("source_quarantined") or row.get("ocr_temp_suspect"))
                for row in (*bundle.observations, *bundle.pesticide_guidances, *bundle.cultivation_steps)
            ):
                q_name = entity_name.get(e["src_key"], "")
                if q_name:
                    quarantined_subjects.add(q_name)

    subj_obs: dict[str, list[dict[str, Any]]] = {}
    subj_khang: dict[str, list[str]] = {}
    crop_varieties: dict[str, set[str]] = {}
    comm_targets: dict[str, list[tuple[str, str]]] = {}
    direct_rel_degree: dict[str, int] = {}

    for e in bundle.edges:
        rt = e["rel_type"]
        sl, sk = e["src_label"], e["src_key"]
        dl, dk = e["dst_label"], e["dst_key"]
        if rt == "CO_QUAN_SAT" and dk in valid_obs_by_fid:
            subj_obs.setdefault(sk, []).append(valid_obs_by_fid[dk])
        elif rt == "KHANG" and dl == "SauBenh":
            pname = entity_name.get(dk, "")
            if pname:
                subj_khang.setdefault(sk, []).append(pname)
        elif rt == "BAO_GOM" and sl == "CayTrong" and dl == "GiongCay":
            crop_varieties.setdefault(sk, set()).add(dk)
        elif rt == "TOM_TAT" and sl == "CongDong":
            comm_targets.setdefault(sk, []).append((dl, dk))
        if sl in crop_keys or sl in variety_keys:
            direct_rel_degree[sk] = direct_rel_degree.get(sk, 0) + 1
        if dl in crop_keys or dl in variety_keys:
            direct_rel_degree[dk] = direct_rel_degree.get(dk, 0) + 1

    priority_families = ("nang_suat", "thoi_gian_sinh_truong", "chieu_cao_cay", "khoi_luong", "ham_luong_dinh_duong")

    def _fmt_num(val: float) -> str:
        if abs(val - round(val)) < 1e-6:
            return f"{round(val):,}" if abs(val) >= 10000 else str(round(val))
        if abs(val) >= 10000:
            return f"{val:,.1f}".rstrip("0").rstrip(".")
        return f"{val:.3g}" if abs(val) < 1000 else f"{val:.1f}".rstrip("0").rstrip(".")

    def _format_obs_metric(obs: dict[str, Any]) -> str:
        tname = str(obs.get("trait_name") or "").strip()
        if not tname:
            return ""
        vmin = obs.get("gia_tri_min")
        vmax = obs.get("gia_tri_max")
        cu = str(obs.get("canonical_unit") or "").strip()
        u_s = cu or str(obs.get("unit_raw") or "").strip()
        if vmin is not None or vmax is not None:
            fmin = float(vmin) if vmin is not None else None
            fmax = float(vmax) if vmax is not None else None
            top_v = fmax if fmax is not None else fmin
            if u_s.lower() == "kg" and top_v is not None and top_v >= 1_000_000:
                fmin = (fmin / 1000.0) if fmin is not None else None
                fmax = (fmax / 1000.0) if fmax is not None else None
                u_s = "tấn"
            if fmin is not None and fmax is not None and abs(fmin - fmax) > 1e-6:
                val_s = f"{_fmt_num(fmin)}-{_fmt_num(fmax)}"
            else:
                v_one = fmin if fmin is not None else fmax
                val_s = _fmt_num(float(v_one))
            return f"{tname}: {val_s} {u_s}".strip()
        rv = str(obs.get("raw_value") or "").strip()
        if rv and len(rv) <= 40:
            return f"{tname}: {rv}"
        return ""

    updated_indices: list[int] = []
    updated_texts: list[str] = []

    for idx_c, cm in enumerate(bundle.communities):
        if "Chỉ tiêu định lượng tiêu biểu:" in str(cm.get("tom_tat") or ""):
            continue
        ckey = cm["community_key"]
        targets = comm_targets.get(ckey, [])
        target_keys = {k for _, k in targets}

        # Phát hiện cây trồng bị kéo vào cộng đồng chỉ qua 1 cạnh nhắc thoáng (0 giống trong cộng đồng, <=1 fact, lệch quy mô)
        crop_scores: dict[str, int] = {}
        for lbl, k in targets:
            if lbl == "CayTrong":
                var_in_comm = len(crop_varieties.get(k, set()) & target_keys)
                obs_cnt = len(subj_obs.get(k, []))
                crop_scores[k] = var_in_comm * 10 + obs_cnt * 2 + direct_rel_degree.get(k, 0)
        max_crop_score = max(crop_scores.values(), default=0)
        noise_crop_names: set[str] = set()
        for k in crop_scores:
            var_in_comm = len(crop_varieties.get(k, set()) & target_keys)
            obs_cnt = len(subj_obs.get(k, []))
            if max_crop_score >= 15 and var_in_comm == 0 and obs_cnt == 0 and direct_rel_degree.get(k, 0) <= 3:
                nm = entity_name.get(k, "")
                if nm:
                    noise_crop_names.add(nm)

        if noise_crop_names:
            dnb = [x for x in (cm.get("diem_noi_bat") or []) if x not in noise_crop_names]
            cm["diem_noi_bat"] = dnb
            td = str(cm.get("tieu_de") or "")
            for nm in sorted(noise_crop_names, key=len, reverse=True):
                td = re.sub(rf",\s*{re.escape(nm)}\b|\b{re.escape(nm)}\s*,\s*", "", td).strip()
            cm["tieu_de"] = td

        # Thu thập tóm tắt định lượng theo giống (ưu tiên GiongCay có nhiều quan sát định lượng)
        candidate_keys = [k for lbl, k in targets if lbl == "GiongCay"]
        if not candidate_keys:
            candidate_keys = [k for lbl, k in targets if lbl == "CayTrong" and entity_name.get(k, "") not in noise_crop_names]

        scored_subjects: list[tuple[int, int, str]] = []
        for sk in dict.fromkeys(candidate_keys):
            obs_list = subj_obs.get(sk, [])
            quant_cnt = sum(
                1 for o in obs_list
                if o.get("gia_tri_min") is not None or o.get("gia_tri_max") is not None
            )
            khang_cnt = len(subj_khang.get(sk, []))
            if quant_cnt > 0 or khang_cnt > 0:
                scored_subjects.append((quant_cnt, khang_cnt, sk))
        scored_subjects.sort(key=lambda item: (-item[0], -item[1], entity_name.get(item[2], "")))

        quant_snippets: list[str] = []
        for _, _, sk in scored_subjects[:8]:
            sname = entity_name.get(sk, sk)
            obs_list = subj_obs.get(sk, [])
            # Ưu tiên absolute & canonical trước
            sorted_obs = sorted(
                obs_list,
                key=lambda o: (
                    0 if o.get("comparison_type", "absolute") == "absolute" else 1,
                    0 if o.get("unit_conversion_status") in {"canonical", "assumed_canonical"} else 1,
                    priority_families.index(o["trait_family"]) if o.get("trait_family") in priority_families else 99,
                    str(o.get("trait_name") or ""),
                ),
            )
            metrics: list[str] = []
            seen_traits: set[str] = set()
            for o in sorted_obs:
                tkey_n = norm_vi_key(str(o.get("trait_name") or ""))
                if not tkey_n or tkey_n in seen_traits:
                    continue
                if o.get("trait_family") == "chieu_cao_cay":
                    meta_txt = f"{tkey_n} {norm_vi_key(str(o.get('raw_value') or ''))} {norm_vi_key(str(o.get('stage_note') or ''))}"
                    if any(w in meta_txt for w in ("xuất bán", "cây giống")):
                        continue
                m_str = _format_obs_metric(o)
                if m_str:
                    metrics.append(m_str)
                    seen_traits.add(tkey_n)
                if len(metrics) >= 3:
                    break
            khangs = list(dict.fromkeys(subj_khang.get(sk, [])))[:2]
            if khangs:
                metrics.append(f"kháng {', '.join(khangs)}")
            if metrics:
                quant_snippets.append(f"{sname} ({'; '.join(metrics)})")

        _comm_ocr_pat = re.compile(
            r"\b\d+(?:\s*[-–]\s*\d+)?\s*[0oO]\s*[Cc]\b|\b(?:1[4-9]0|[2-4]\d0|[4-9]0)\s*C\b",
            re.IGNORECASE,
        )
        if quant_snippets or quarantined_subjects or _comm_ocr_pat.search(str(cm.get("tom_tat") or "")):
            base_sum = str(cm.get("tom_tat") or "").strip()
            if "Dữ kiện tiêu biểu:" in base_sum:
                head_part, _, tail_part = base_sum.partition("Dữ kiện tiêu biểu:")
                items_dk = [seg.strip() for seg in tail_part.rstrip(".").split(";") if seg.strip()]
                safe_items = [
                    seg for seg in items_dk
                    if (not quarantined_subjects or not any(qs in seg for qs in quarantined_subjects))
                    and not _comm_ocr_pat.search(seg)
                ]
                base_sum = head_part.strip()
                if safe_items:
                    base_sum = f"{base_sum} Dữ kiện tiêu biểu: {'; '.join(safe_items)}.".strip()
            base_sum = _comm_ocr_pat.sub("", base_sum)
            base_sum = normalize_chemical_ocr_text(base_sum)
            base_sum = re.sub(r"\s{2,}", " ", base_sum).strip()
            add_txt = f"Chỉ tiêu định lượng tiêu biểu: {' | '.join(quant_snippets)}." if quant_snippets else ""
            cm["tom_tat"] = f"{base_sum} {add_txt}".strip()
            existing_dnb = [
                normalize_chemical_ocr_text(str(x))
                for x in (cm.get("diem_noi_bat") or [])
                if not _comm_ocr_pat.search(str(x))
            ]
            for qs in quant_snippets[:4]:
                if qs not in existing_dnb:
                    existing_dnb.append(qs)
            cm["diem_noi_bat"] = existing_dnb[:10]
            updated_indices.append(idx_c)
            updated_texts.append(f"{cm.get('tieu_de', '')}\n{cm['tom_tat']}")

    if updated_indices:
        if embed_batch_fn is not None:
            new_vecs = embed_batch_fn(updated_texts)
        else:
            dim = len(bundle.communities[0].get("embedding") or []) or embedding_dim
            new_vecs = [deterministic_local_embedding(t, dim, nonzero_fallback=True) for t in updated_texts]
        for idx_c, vec in zip(updated_indices, new_vecs, strict=True):
            bundle.communities[idx_c]["embedding"] = vec

    return bundle.communities


def run_ai_canonicalization_pass(
    pages_meta: list[dict[str, Any]],
    text_units: list[dict[str, Any]],
    extracted_records: list[dict[str, Any]],
    *,
    canonicalizer: AiCanonicalizer | None = None,
    filter_page_ids: set[int] | None = None,
    max_critique_rounds: int = 0,
) -> tuple[list[CropCluster], dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
    """Chạy AiCanonicalizer (agy.exe + cache SQLite) trên dữ liệu chưa qua whitelist."""
    # Pre-pass thu thập ứng viên cây trồng, khái niệm và bản tóm tắt phân loại học
    prelim = assemble_graph_bundle(
        pages_meta,
        text_units,
        extracted_records,
        filter_page_ids=filter_page_ids,
    )
    active_pages = [
        p for p in pages_meta
        if p.get("page_type") not in {"redirect", "junk"}
        and (filter_page_ids is None or p["page_id"] in filter_page_ids)
    ]
    units_by_pid: dict[int, list[dict[str, Any]]] = {}
    for u in text_units:
        units_by_pid.setdefault(u["page_id"], []).append(u)

    known_titles = derive_corpus_crop_titles(active_pages)
    crop_alias_map = derive_corpus_crop_alias_map(active_pages)
    family_to_order_map = derive_corpus_family_to_order(active_pages)
    crop_genus_by_title = {
        p["title"]: (p.get("infobox") or {}).get("Chi", "").strip()
        for p in active_pages
        if (p.get("infobox_type") == "InfoPlant1" or p.get("entity_scope") == "species_taxon")
        and (p.get("infobox") or {}).get("Chi", "").strip()
    }
    crop_family_by_title = {
        p["title"]: (p.get("infobox") or {}).get("Ho", "").strip()
        for p in active_pages
        if (p.get("infobox_type") == "InfoPlant1" or p.get("entity_scope") == "species_taxon")
        and (p.get("infobox") or {}).get("Ho", "").strip()
    }

    # Đọc phân cấp phân loại học (Bo, Ho, Chi, Loai) trực tiếp từ đồ thị prelim sau collapse/merge
    taxa_by_key = {t["taxon_key"]: t for t in prelim.taxa}
    taxon_parent: dict[str, str] = {}
    for e in prelim.edges:
        if e["rel_type"] == "BAO_GOM" and e["src_label"] == "PhanLoaiSinhHoc" and e["dst_label"] == "PhanLoaiSinhHoc":
            taxon_parent[e["dst_key"]] = e["src_key"]

    taxon_by_crop_key: dict[str, dict[str, str]] = {}
    for e in prelim.edges:
        if e["rel_type"] == "THUOC_PHAN_LOAI" and e["src_label"] == "CayTrong" and e["dst_label"] == "PhanLoaiSinhHoc":
            ckey = e["src_key"]
            ranks = taxon_by_crop_key.setdefault(ckey, {"bo": "", "ho": "", "chi": "", "loai": ""})
            cur: str | None = e["dst_key"]
            seen_t: set[str] = set()
            while cur and cur not in seen_t:
                seen_t.add(cur)
                tn = taxa_by_key.get(cur)
                if tn:
                    rk = (tn.get("rank") or "").lower()
                    if rk in ranks and not ranks[rk]:
                        ranks[rk] = tn.get("ten", "")
                cur = taxon_parent.get(cur)

    page_summaries: list[dict[str, Any]] = []
    for p in active_pages:
        pid = p["page_id"]
        assess = assess_page_taxonomy(
            p,
            known_crop_titles=known_titles,
            crop_alias_map=crop_alias_map,
            family_to_order_map=family_to_order_map,
            crop_genus_by_title=crop_genus_by_title,
            crop_family_by_title=crop_family_by_title,
        )
        inf = p.get("infobox") or {}
        if p["page_type"] == "taxon_or_crop" and (inf.get("Ho") or inf.get("Chi") or inf.get("TenLoai") or inf.get("Loai")):
            snippet = " ".join(u["clean_text"][:160] for u in units_by_pid.get(pid, [])[:1])
            page_summaries.append({
                "page_id": pid,
                "title": p["title"],
                "bo": _tier1_rank_value(assess, "Bo", inf.get("Bo", "")),
                "ho": _tier1_rank_value(assess, "Ho", inf.get("Ho", "")),
                "chi": inf.get("Chi", ""),
                "loai": assess.primary_species,
                "snippet": snippet[:200],
            })

    crop_candidates = []
    for c in prelim.crops:
        ranks = taxon_by_crop_key.get(c["crop_key"], {})
        crop_candidates.append({
            "candidate_key": c["crop_key"],
            "ten": c["ten"],
            "observed_aliases": c.get("cach_goi", []),
            "bo": ranks.get("bo", ""),
            "ho": ranks.get("ho", ""),
            "chi": ranks.get("chi", ""),
            "loai": ranks.get("loai", ""),
        })

    owns_canon = canonicalizer is None
    canon = canonicalizer or AiCanonicalizer(max_critique_rounds=max_critique_rounds)
    known_crop_names = {
        norm_vi_key(name)
        for c in prelim.crops
        for name in (c.get("ten", ""), *c.get("cach_goi", []), *c.get("aliases", []))
        if len(norm_vi_key(name)) >= 2
    }
    concept_barrier_warnings: list[dict[str, Any]] = []
    try:
        crop_res, barrier_warnings = canon.canonicalize_crops(crop_candidates)

        ai_concept_map: dict[tuple[str, str], dict[str, Any]] = {}
        for sub_lbl in (
            "TinhTrang",
            "SauBenh",
            "SanPhamVatTu",
            "HoatChatDuongChat",
            "GiaiDoanSinhTruong",
            "DieuKienMoiTruong",
            "BoPhanCay",
            "DiaDanh",
        ):
            items = [
                {"name": c["ten"], "aliases": c.get("cach_goi", [])}
                for c in prelim.concepts
                if c["sub_label"] == sub_lbl
            ]
            if items:
                ai_concept_map.update(
                    canon.canonicalize_concepts(sub_lbl, items, known_crop_names=known_crop_names)
                )
                concept_barrier_warnings.extend(getattr(canon, "last_barrier_warnings", []))

        non_crop_findings = [
            {
                "tier": "tier1_auto",
                "code": "AI_NON_CROP_RECLASSIFIED",
                "candidate_key": nc.candidate_key,
                "suggested_label": nc.suggested_label,
                "reason": nc.reason,
                "message": f"AI phân loại lại ứng viên :extracted '{nc.candidate_key}' -> {nc.suggested_label}: {nc.reason}",
            }
            for nc in getattr(crop_res, "non_crop_candidates", [])
        ]

        audit_findings = canon.audit_taxonomy_anomalies(page_summaries) if page_summaries else []
    finally:
        if owns_canon:
            canon.close()

    return crop_res.clusters, ai_concept_map, [*barrier_warnings, *non_crop_findings, *concept_barrier_warnings, *audit_findings]


class Neo4jV51Loader:
    """Bộ nạp đồ thị WikiCrop-KG v5.1 (Multi-Label Vietnamese LPG) vào Neo4j 5."""

    def __init__(
        self,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
        database: str | None = None,
    ) -> None:
        self.uri = uri or settings.neo4j_uri
        self.user = user or settings.neo4j_user
        self.password = password or settings.neo4j_password
        self.database = database or settings.neo4j_database
        self.driver = GraphDatabase.driver(
            self.uri,
            auth=(self.user, self.password),
            keep_alive=True,
            liveness_check_timeout=60.0,
            connection_timeout=60.0,
            max_connection_lifetime=1800.0,
        )

    def close(self) -> None:
        self.driver.close()

    def ensure_schema(self, embedding_dim: int | None = None) -> None:
        dim = embedding_dim or settings.embedding_dim
        statements = [
            "CREATE CONSTRAINT uq_nhom_cay IF NOT EXISTS FOR (n:NhomCay) REQUIRE n.key IS UNIQUE",
            "CREATE CONSTRAINT uq_phan_nhom IF NOT EXISTS FOR (n:PhanNhomGiong) REQUIRE n.key IS UNIQUE",
            "CREATE CONSTRAINT uq_phan_loai IF NOT EXISTS FOR (n:PhanLoaiSinhHoc) REQUIRE n.taxon_key IS UNIQUE",
            "CREATE CONSTRAINT uq_cay_trong IF NOT EXISTS FOR (n:CayTrong) REQUIRE n.crop_key IS UNIQUE",
            "CREATE CONSTRAINT uq_giong_cay IF NOT EXISTS FOR (n:GiongCay) REQUIRE n.variety_key IS UNIQUE",
            "CREATE CONSTRAINT uq_khai_niem IF NOT EXISTS FOR (n:KhaiNiemMien) REQUIRE n.concept_key IS UNIQUE",
            "CREATE CONSTRAINT uq_du_kien IF NOT EXISTS FOR (n:DuKienNongHoc) REQUIRE n.fact_id IS UNIQUE",
            "CREATE CONSTRAINT uq_tai_lieu IF NOT EXISTS FOR (n:TaiLieuNguon) REQUIRE n.page_id IS UNIQUE",
            "CREATE CONSTRAINT uq_phien_chay IF NOT EXISTS FOR (n:PhienChay) REQUIRE n.run_id IS UNIQUE",
            "CREATE CONSTRAINT uq_the_loai IF NOT EXISTS FOR (n:TheLoaiWiki) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT uq_doan_van IF NOT EXISTS FOR (n:DoanVanBan) REQUIRE n.unit_id IS UNIQUE",
            "CREATE CONSTRAINT uq_cong_dong IF NOT EXISTS FOR (n:CongDong) REQUIRE n.community_key IS UNIQUE",
            "CREATE INDEX idx_qs_range IF NOT EXISTS FOR (n:QuanSatTinhTrang) ON (n.gia_tri_min, n.gia_tri_max)",
            "CREATE INDEX idx_doan_page IF NOT EXISTS FOR (n:DoanVanBan) ON (n.page_id)",
            "CREATE INDEX idx_giong_plantdb IF NOT EXISTS FOR (n:GiongCay) ON (n.plantdb_id)",
            "CREATE INDEX idx_thucthe_ten IF NOT EXISTS FOR (n:ThucTheCayTrong) ON (n.ten)",
            "CREATE INDEX idx_vattu_ten IF NOT EXISTS FOR (n:SanPhamVatTu) ON (n.ten)",
            "CREATE INDEX idx_fact_generic IF NOT EXISTS FOR (n:DuKienNongHoc) ON (n.generic_untargeted)",
            "CREATE INDEX idx_obs_conversion IF NOT EXISTS FOR (n:QuanSatTinhTrang) ON (n.unit_conversion_status)",
            "CREATE FULLTEXT INDEX wikicrop_vietnamese_ft IF NOT EXISTS FOR (n:ThucTheCayTrong|KhaiNiemMien) ON EACH [n.ten, n.cach_goi, n.aliases]",
            (
                "CREATE VECTOR INDEX doan_van_embedding_index IF NOT EXISTS "
                "FOR (n:DoanVanBan) ON (n.embedding) "
                f"OPTIONS {{indexConfig: {{`vector.dimensions`: {int(dim)}, `vector.similarity_function`: 'cosine'}}}}"
            ),
            (
                "CREATE VECTOR INDEX cong_dong_embedding_index IF NOT EXISTS "
                "FOR (n:CongDong) ON (n.embedding) "
                f"OPTIONS {{indexConfig: {{`vector.dimensions`: {int(dim)}, `vector.similarity_function`: 'cosine'}}}}"
            ),
        ]
        with self.driver.session(database=self.database) as sess:
            try:
                idx_res = sess.run("SHOW VECTOR INDEXES YIELD name, options")
                if idx_res is not None:
                    for rec in idx_res:
                        idx_name = rec.get("name") if isinstance(rec, dict) else rec["name"]
                        opts = (rec.get("options") if isinstance(rec, dict) else rec["options"]) or {}
                        cfg = opts.get("indexConfig") or {}
                        cur_dim = cfg.get("vector.dimensions")
                        if (
                            idx_name in {"doan_van_embedding_index", "cong_dong_embedding_index"}
                            and cur_dim is not None
                            and int(cur_dim) != int(dim)
                        ):
                            sess.run(f"DROP INDEX {idx_name} IF EXISTS")
            except (Neo4jError, OSError, RuntimeError, ValueError, TypeError, LookupError, AttributeError) as exc:
                _logger.debug("Skipping vector index dimension check: %s", exc)
            for stmt in statements:
                sess.run(stmt)

    def clear_database(self) -> None:
        with self.driver.session(database=self.database) as sess:
            sess.run("DROP INDEX wikicrop_vietnamese_ft IF EXISTS")
            sess.run("DROP INDEX doan_van_embedding_index IF EXISTS")
            sess.run("DROP INDEX cong_dong_embedding_index IF EXISTS")
            sess.run("CALL () { MATCH (n) DETACH DELETE n } IN TRANSACTIONS OF 500 ROWS")

    def load_bundle(self, bundle: GraphBundle, *, batch_size: int = 200) -> dict[str, int]:
        actual_dim = (
            len(bundle.text_units[0]["embedding"])
            if bundle.text_units and bundle.text_units[0].get("embedding")
            else settings.embedding_dim
        )
        self.ensure_schema(embedding_dim=actual_dim)
        with self.driver.session(database=self.database) as sess:
            def _run_chunk(query: str, chunk: list[dict[str, Any]], attempt: int = 0) -> None:
                try:
                    if attempt == 0:
                        res = sess.run(query, rows=chunk)
                    else:
                        with self.driver.session(database=self.database) as retry_sess:
                            res = retry_sess.run(query, rows=chunk)
                    if hasattr(res, "consume"):
                        res.consume()
                except (DriverError, Neo4jError, OSError):
                    if attempt >= 4:
                        raise
                    if attempt >= 1 and len(chunk) > 10:
                        mid = len(chunk) // 2
                        _run_chunk(query, chunk[:mid], attempt)
                        _run_chunk(query, chunk[mid:], attempt)
                        return
                    time.sleep(min(4.0, 1.0 * (attempt + 1)))
                    _run_chunk(query, chunk, attempt + 1)

            def run_batched(query: str, rows: list[dict[str, Any]], *, chunk_size: int | None = None) -> None:
                step = max(1, chunk_size or batch_size)
                for start in range(0, len(rows), step):
                    _run_chunk(query, rows[start : start + step])

            if bundle.runs:
                run_batched(
                    "UNWIND $rows AS r MERGE (n:PhienChay {run_id: r.run_id}) SET n += r",
                    bundle.runs,
                )
            if bundle.pages:
                run_batched(
                    "UNWIND $rows AS r MERGE (n:TaiLieuNguon {page_id: r.page_id}) SET n += r",
                    bundle.pages,
                )
            if bundle.categories:
                run_batched(
                    "UNWIND $rows AS r MERGE (n:TheLoaiWiki {name: r.name})",
                    bundle.categories,
                )
            if bundle.text_units:
                unit_rows = [
                    _sanitize_neo4j_props({k: v for k, v in u.items() if k != "raw_wikitext"})
                    for u in bundle.text_units
                ]
                run_batched(
                    "UNWIND $rows AS r MERGE (n:DoanVanBan {unit_id: r.unit_id}) SET n += r",
                    unit_rows,
                    chunk_size=min(batch_size, 25),
                )
            if bundle.crop_groups:
                run_batched(
                    "UNWIND $rows AS r MERGE (n:ThucTheCayTrong:NhomCay {key: r.key}) SET n += r",
                    bundle.crop_groups,
                )
            if bundle.variety_subgroups:
                run_batched(
                    "UNWIND $rows AS r MERGE (n:ThucTheCayTrong:PhanNhomGiong {key: r.key}) SET n += r",
                    bundle.variety_subgroups,
                )
            if bundle.taxa:
                run_batched(
                    "UNWIND $rows AS r MERGE (n:ThucTheCayTrong:PhanLoaiSinhHoc {taxon_key: r.taxon_key}) SET n += r",
                    bundle.taxa,
                )
            if bundle.crops:
                run_batched(
                    "UNWIND $rows AS r MERGE (n:ThucTheCayTrong:CayTrong {crop_key: r.crop_key}) SET n += r",
                    bundle.crops,
                )
            if bundle.varieties:
                run_batched(
                    "UNWIND $rows AS r MERGE (n:ThucTheCayTrong:GiongCay {variety_key: r.variety_key}) SET n += r",
                    bundle.varieties,
                )

            # Layer 2 Concept nodes grouped by sub_label
            concepts_by_sub: dict[str, list[dict[str, Any]]] = {}
            for c in bundle.concepts:
                extra_props = dict(c.get("properties") or {})
                prop_mo_ta = str(extra_props.pop("mo_ta", "") or "").strip()
                alias_mo_ta = str(c.get("mo_ta", "") or "").strip()
                merged_mo_ta = (
                    f"{prop_mo_ta} {alias_mo_ta}".strip()
                    if prop_mo_ta and alias_mo_ta and alias_mo_ta not in prop_mo_ta
                    else (prop_mo_ta or alias_mo_ta)
                )
                flat = _sanitize_neo4j_props({
                    **extra_props,
                    "concept_key": c["concept_key"],
                    "ten": c["ten"],
                    "aliases": c.get("aliases", []),
                    "cach_goi": c.get("cach_goi", []),
                    "mo_ta": merged_mo_ta,
                })
                concepts_by_sub.setdefault(c["sub_label"], []).append(flat)
            for sub_label, rows in concepts_by_sub.items():
                if not re.match(r"^[A-Z][A-Za-z0-9]+$", sub_label):
                    raise ValueError(f"Unsafe Neo4j sub_label: {sub_label}")
                other_sublabels = ":".join(sorted(_KHAI_NIEM_SUBLABELS - {sub_label}))
                remove_clause = f"REMOVE n:{other_sublabels} " if other_sublabels else ""
                run_batched(
                    f"UNWIND $rows AS r MERGE (n:KhaiNiemMien {{concept_key: r.concept_key}}) {remove_clause}SET n:{sub_label}, n += r",
                    rows,
                )

            # Layer 3 Fact nodes
            if bundle.observations:
                run_batched(
                    "UNWIND $rows AS r MERGE (n:DuKienNongHoc:QuanSatTinhTrang {fact_id: r.fact_id}) SET n += r",
                    bundle.observations,
                )
            if bundle.pesticide_guidances:
                run_batched(
                    "UNWIND $rows AS r MERGE (n:DuKienNongHoc:HuongDanDacTri {fact_id: r.fact_id}) SET n += r",
                    bundle.pesticide_guidances,
                )
            if bundle.cultivation_steps:
                run_batched(
                    "UNWIND $rows AS r MERGE (n:DuKienNongHoc:BuocCanhTac {fact_id: r.fact_id}) SET n += r",
                    bundle.cultivation_steps,
                )
            sess.run("MATCH (c:CongDong) DETACH DELETE c")
            if bundle.communities:
                run_batched(
                    "UNWIND $rows AS r MERGE (n:CongDong {community_key: r.community_key}) SET n += r",
                    bundle.communities,
                    chunk_size=min(batch_size, 40),
                )

            # Group edges by (rel_type, src_label, src_key_field, dst_label, dst_key_field) for batched MERGE without parallel duplicates
            grouped_edges: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = {}
            for e in bundle.edges:
                sig = (e["rel_type"], e["src_label"], e["src_key_field"], e["dst_label"], e["dst_key_field"])
                grouped_edges.setdefault(sig, []).append({
                    "s": e["src_key"],
                    "d": e["dst_key"],
                    "props": e["props"],
                })

            for (rtype, slbl, skf, dlbl, dkf), rows in grouped_edges.items():
                src_label_expr = _node_label_expr(slbl)
                dst_label_expr = _node_label_expr(dlbl)
                safe_rows = [
                    {"s": r["s"], "d": r["d"], "props": _sanitize_neo4j_props(r["props"])}
                    for r in rows
                ]
                query = (
                    f"UNWIND $rows AS r "
                    f"MATCH (a:{src_label_expr} {{{skf}: r.s}}), "
                    f"(b:{dst_label_expr} {{{dkf}: r.d}}) "
                    f"MERGE (a)-[rel:{rtype}]->(b) "
                    f"SET rel += r.props"
                )
                run_batched(query, safe_rows, chunk_size=batch_size)

            if bundle.runs:
                run_batched(
                    "UNWIND $rows AS r MATCH (n:PhienChay {run_id: r.run_id}) SET n.status = 'completed'",
                    bundle.runs,
                )

            try:
                sess.run("CALL db.awaitIndexes(300)")
            except (Neo4jError, OSError, RuntimeError, ValueError, TypeError, LookupError, AttributeError) as exc:
                _logger.debug("Skipping db.awaitIndexes(300): %s", exc)

        return {
            "pages": len(bundle.pages),
            "text_units": len(bundle.text_units),
            "crops": len(bundle.crops),
            "varieties": len(bundle.varieties),
            "concepts": len(bundle.concepts),
            "facts": len(bundle.observations) + len(bundle.pesticide_guidances) + len(bundle.cultivation_steps),
            "communities": len(bundle.communities),
            "edges": len(bundle.edges),
        }
