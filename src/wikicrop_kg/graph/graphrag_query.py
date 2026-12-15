"""GraphRAG Query Engine cho WikiCrop-KG: Local Search, Global Map-Reduce Search, Hybrid & Safe Refusal."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable
from itertools import pairwise
from typing import Any, Literal

from pydantic import BaseModel, Field

from wikicrop_kg.config import settings
from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.extract.agy_transport import AgyTransport, ExtractorPort
from wikicrop_kg.graph.embeddings import build_query_embedder
from wikicrop_kg.graph.graphrag_index import (
    LocalGraphRAGIndex,
    _content_tokens,
    parse_numeric_constraints,
    score_and_filter_facts,
    score_and_sort_relationships,
)
from wikicrop_kg.graph.queries import (
    QUERY_FIND_CROP_BY_ANY_NAME,
    QUERY_GLOBAL_GRAPHRAG_COMMUNITIES,
    QUERY_HYBRID_VECTOR_GRAPHRAG,
)

_GLOBAL_HINTS = (
    "tổng quan", "tổng hợp", "toàn bộ", "toàn cục", "phổ biến nhất",
    "các nhóm", "xu hướng", "những họ", "thống kê chung", "chủ đề chính",
)
_GLOBAL_META_TOKENS = frozenset({
    "tổng", "quan", "hợp", "toàn", "bộ", "cục", "phổ", "biến", "nhóm",
    "xu", "hướng", "họ", "thống", "kê", "chung", "chủ", "đề", "chính",
    "wikicrop", "corpus", "dữ", "liệu",
})
_LOCAL_HINTS = (
    "năng suất", "bao nhiêu", "thuốc", "hoạt chất", "giống", "kg/ha",
    "tấn/ha", "cm", "ngày", "liều lượng", "phòng trừ", "đặc điểm",
)
_SPECIFIC_LOCAL_HINTS = (
    "bao nhiêu", "kg/ha", "tấn/ha", "tạ/ha", "cm", "mm", "liều lượng",
    "hoạt chất", "xuất xứ", "ở đâu", "khi nào", "cách trồng", "bón phân",
)

_SYSTEM_GLOBAL_MAP = """Bạn là Chuyên gia Tổng hợp Map cho WikiCrop-KG Global GraphRAG.
Từ danh sách các báo cáo cộng đồng (:CongDong) được cung cấp, hãy lọc và rút trích các ý chính liên quan trực tiếp đến câu hỏi của người dùng.
QUY TẮC: Chỉ dùng thông tin có thật trong dữ liệu cộng đồng được cung cấp, nêu rõ `community_keys[]` liên quan. Nếu không có ý liên quan đặt `relevant=false`. Chỉ trả về JSON hợp lệ theo schema."""

_SYSTEM_GRAPHRAG_ANSWER = """Bạn là Trợ lý Nông học WikiCrop-KG GraphRAG (100% tiếng Việt).
Nhiệm vụ: Tổng hợp câu trả lời chính xác, dễ hiểu từ `evidence_context` (dữ kiện đồ thị, trích dẫn :DoanVanBan và báo cáo :CongDong).
QUY TẮC BẮT BUỘC:
1. CHỈ sử dụng thông tin có trong `evidence_context`. Tuyệt đối KHÔNG bịa đặt liều lượng thuốc BVTV, tên hoạt chất hoặc số liệu ngoài ngữ cảnh.
2. Mọi nhận định quan trọng phải gắn trích dẫn trong `citations[]` (`source_id`, `page_title`, `quote`).
3. Giữ nguyên đơn vị vùng miền (sào/công) nếu `unit_conversion_status` là `unconverted`, và cảnh báo rõ nếu có số liệu mâu thuẫn (`conflict_flag=true`).
4. Nếu `evidence_context` không đủ để trả lời câu hỏi, đặt `refused=true` và giải thích rõ phần thiếu.
Chỉ trả về JSON hợp lệ theo schema."""


class CitationItem(BaseModel):
    """Dẫn chứng nguồn cho câu trả lời GraphRAG."""

    source_id: str
    page_title: str = ""
    quote: str = ""


class MapCommunityPartial(BaseModel):
    """Kết quả pha Map trên một lô báo cáo cộng đồng."""

    relevant: bool = False
    key_points: list[str] = Field(default_factory=list)
    community_keys: list[str] = Field(default_factory=list)


class GraphRAGAnswer(BaseModel):
    """Câu trả lời GraphRAG có cấu trúc kèm trích dẫn nguồn và cơ chế từ chối an toàn."""

    mode_used: Literal["local", "global", "hybrid"]
    answer: str
    citations: list[CitationItem] = Field(default_factory=list)
    communities_used: list[str] = Field(default_factory=list)
    entities_used: list[str] = Field(default_factory=list)
    refused: bool = False


def _has_specific_entity_cue(query: str) -> bool:
    if re.search(r"\b(?!(?:KG|V\d+)\b)(?:[A-Za-z]+\d+|\d+[A-Za-z]+)\b", query):
        return True
    if parse_numeric_constraints(query):
        return True
    words = re.findall(r"[^\s,;?!.()]+", query)
    for i, w in enumerate(words):
        if i == 0:
            continue
        clean_w = w.strip(".,;:?!\"'()-")
        if not clean_w or clean_w in {"WikiCrop", "WikiCrop-KG", "KG", "GraphRAG", "Neo4j"}:
            continue
        if clean_w[0].isupper() and any(ch.isalpha() for ch in clean_w):
            return True
    return False


def classify_query_mode(query: str) -> Literal["local", "global", "hybrid"]:
    """Phân loại tự động ý định câu hỏi sang Local, Global hay Hybrid GraphRAG."""
    low = norm_vi_key(query)
    is_global = any(h in low for h in _GLOBAL_HINTS)
    is_specific_local = any(h in low for h in _SPECIFIC_LOCAL_HINTS) or _has_specific_entity_cue(query)
    is_local = any(h in low for h in _LOCAL_HINTS) or is_specific_local
    if is_global and not is_specific_local:
        return "global"
    if is_global and is_specific_local:
        return "hybrid"
    if is_local and not is_global:
        return "local"
    return "hybrid"


class WikiCropGraphRAG:
    """Bộ truy vấn hợp nhất cho Local Index (`data/graphrag_index`) và Neo4j 5."""

    def __init__(
        self,
        *,
        local_index: LocalGraphRAGIndex | None = None,
        neo4j_driver: Any = None,
        neo4j_database: str | None = None,
        embed_query_fn: Callable[[str], list[float]] | None = None,
        transport: ExtractorPort | None = None,
        model_name: str | None = None,
    ) -> None:
        if local_index is None and neo4j_driver is None:
            raise ValueError("Cần cung cấp `local_index` hoặc `neo4j_driver`.")
        self.local_index = local_index
        self.neo4j_driver = neo4j_driver
        self.neo4j_database = neo4j_database or settings.neo4j_database
        self.transport: ExtractorPort = transport or AgyTransport()
        self.model_name = model_name or settings.agy_model_pass1

        if embed_query_fn is not None:
            self.embed_query_fn = embed_query_fn
            self._backend_name = (
                str((local_index.manifest if local_index is not None else {}).get("embedding_backend", ""))
                or settings.embedding_backend
            )
        elif local_index is not None:
            m = local_index.manifest
            fn, used = build_query_embedder(
                m.get("embedding_backend", "hash"),
                m.get("embedding_model") or settings.embedding_model,
                int(m.get("embedding_dim", settings.embedding_dim)),
            )
            self.embed_query_fn = fn
            self._backend_name = used
        else:
            eb, em, ed = settings.embedding_backend, settings.embedding_model, settings.embedding_dim
            try:
                with self.neo4j_driver.session(database=self.neo4j_database) as sess:
                    row = sess.run(
                        """
                        MATCH (r:PhienChay)
                        RETURN r.embedding_backend AS b, r.embedding_model AS m, r.embedding_dim AS d
                        ORDER BY coalesce(r.loaded_at, 0) DESC
                        LIMIT 1
                        """
                    ).single()
                    if row:
                        eb = row.get("b") or eb
                        em = row.get("m") or em
                        ed = int(row.get("d") or ed)
            except (OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                print(f"[CẢNH BÁO] Không đọc được metadata :PhienChay từ Neo4j ({exc}); dùng cấu hình mặc định.", file=sys.stderr)
            fn, used = build_query_embedder(eb, em, ed)
            self.embed_query_fn = fn
            self._backend_name = used

    def retrieve(
        self,
        query: str,
        *,
        mode: str = "auto",
        top_k: int = 6,
    ) -> dict[str, Any]:
        """Truy xuất ngữ cảnh Local/Global từ LocalGraphRAGIndex hoặc Neo4j 5."""
        resolved_mode: Literal["local", "global", "hybrid"] = (
            classify_query_mode(query) if mode == "auto" else mode  # type: ignore[assignment]
        )
        q_vec = self.embed_query_fn(query)

        if self.local_index is not None:
            local_res = (
                self.local_index.search_local(query, q_vec, top_k_units=top_k, top_k_entities=top_k)
                if resolved_mode in {"local", "hybrid"}
                else {"entities": [], "text_units": [], "facts": [], "relationships": []}
            )
            global_res = (
                self.local_index.search_global(query, q_vec, top_k_communities=max(top_k, 6))
                if resolved_mode in {"global", "hybrid"}
                else []
            )
            return {
                "mode_used": resolved_mode,
                "source": "local-index",
                **local_res,
                "communities": global_res,
            }

        # Neo4j 5 backend
        entities: list[dict[str, Any]] = []
        text_units: list[dict[str, Any]] = []
        facts: list[dict[str, Any]] = []
        relationships: list[dict[str, Any]] = []
        communities: list[dict[str, Any]] = []
        with self.neo4j_driver.session(database=self.neo4j_database) as sess:
            if resolved_mode in {"local", "hybrid"}:
                ft_terms = [
                    t for t in _content_tokens(query)
                    if t.upper() not in {"AND", "OR", "NOT"}
                ]
                ft_q = " ".join(ft_terms)
                if ft_q:
                    entities = sess.run(QUERY_FIND_CROP_BY_ANY_NAME, search_text=ft_q, limit=top_k).data()
                text_units = sess.run(QUERY_HYBRID_VECTOR_GRAPHRAG, top_k=top_k, query_vector=q_vec).data()
                entity_keys = [e["entity_key"] for e in entities if e.get("entity_key")]
                entity_names = [e.get("ten_chinh") or e.get("ten") for e in entities if e.get("ten_chinh") or e.get("ten")]
                use_keys = bool(entity_keys)
                if entity_keys or entity_names:
                    obs_rows = sess.run(
                        """
                        CALL {
                            MATCH (subj:ThucTheCayTrong|KhaiNiemMien)-[:CO_QUAN_SAT]->(q:QuanSatTinhTrang)-[:DO_TINH_TRANG]->(t:TinhTrang)
                            WHERE (($use_keys AND coalesce(subj.crop_key, subj.variety_key, subj.concept_key, subj.key, subj.taxon_key) IN $entity_keys)
                                   OR (NOT $use_keys AND subj.ten IN $names))
                              AND coalesce(q.ocr_temp_suspect, false) = false
                            OPTIONAL MATCH (q)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                            RETURN q.fact_id AS fact_id, 'QuanSatTinhTrang' AS fact_type,
                                   coalesce(subj.crop_key, subj.variety_key, subj.concept_key, subj.key, subj.taxon_key, '') AS subject_key,
                                   subj.ten AS subject_name,
                                   t.ten AS trait_name, [] AS target_pests, [] AS materials, [] AS avoid_materials,
                                   '' AS dosage_text, '' AS timing_text,
                                   '' AS phase, 0 AS step_order, '' AS summary,
                                   q.gia_tri_min AS gia_tri_min, q.gia_tri_max AS gia_tri_max,
                                   q.canonical_unit AS canonical_unit, q.raw_value AS raw_value,
                                   q.unit_raw AS unit_raw, q.unit_conversion_status AS unit_conversion_status,
                                   q.season AS season, q.conflict_flag AS conflict_flag, false AS generic_untargeted,
                                   coalesce(q.ocr_temp_suspect, false) AS ocr_temp_suspect,
                                   collect(DISTINCT {unit_id: u.unit_id, page_title: doc.title, quote: ev.quote, quotes: coalesce(ev.evidence_quotes, [ev.quote])}) AS evidence,
                                   reduce(acc = [], qs IN collect(DISTINCT coalesce(ev.evidence_quotes, [ev.quote])) | acc + [q_item IN qs WHERE q_item IS NOT NULL AND NOT q_item IN acc]) AS evidence_quotes
                            UNION ALL
                            MATCH (q:QuanSatTinhTrang)-[:DO_TINH_TRANG|AP_DUNG_TAI|TRONG_DIEU_KIEN|O_GIAI_DOAN]->(c:KhaiNiemMien)
                            WHERE (($use_keys AND c.concept_key IN $entity_keys)
                                   OR (NOT $use_keys AND c.ten IN $names))
                              AND coalesce(q.ocr_temp_suspect, false) = false
                            OPTIONAL MATCH (subj:ThucTheCayTrong|KhaiNiemMien)-[:CO_QUAN_SAT]->(q)
                            OPTIONAL MATCH (q)-[:DO_TINH_TRANG]->(t:TinhTrang)
                            OPTIONAL MATCH (q)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                            RETURN q.fact_id AS fact_id, 'QuanSatTinhTrang' AS fact_type,
                                   coalesce(subj.crop_key, subj.variety_key, subj.concept_key, subj.key, subj.taxon_key, '') AS subject_key,
                                   coalesce(subj.ten, '') AS subject_name,
                                   coalesce(t.ten, c.ten, '') AS trait_name, [] AS target_pests, [] AS materials, [] AS avoid_materials,
                                   '' AS dosage_text, '' AS timing_text,
                                   '' AS phase, 0 AS step_order, '' AS summary,
                                   q.gia_tri_min AS gia_tri_min, q.gia_tri_max AS gia_tri_max,
                                   q.canonical_unit AS canonical_unit, q.raw_value AS raw_value,
                                   q.unit_raw AS unit_raw, q.unit_conversion_status AS unit_conversion_status,
                                   q.season AS season, q.conflict_flag AS conflict_flag, false AS generic_untargeted,
                                   coalesce(q.ocr_temp_suspect, false) AS ocr_temp_suspect,
                                   collect(DISTINCT {unit_id: u.unit_id, page_title: doc.title, quote: ev.quote, quotes: coalesce(ev.evidence_quotes, [ev.quote])}) AS evidence,
                                   reduce(acc = [], qs IN collect(DISTINCT coalesce(ev.evidence_quotes, [ev.quote])) | acc + [q_item IN qs WHERE q_item IS NOT NULL AND NOT q_item IN acc]) AS evidence_quotes
                        }
                        RETURN DISTINCT fact_id, fact_type, subject_key, subject_name, trait_name, target_pests,
                               materials, avoid_materials, dosage_text, timing_text, phase, step_order, summary,
                               gia_tri_min, gia_tri_max, canonical_unit, raw_value, unit_raw, unit_conversion_status,
                               season, conflict_flag, generic_untargeted, ocr_temp_suspect, evidence, evidence_quotes
                        LIMIT 50
                        """,
                        entity_keys=entity_keys,
                        names=entity_names,
                        use_keys=use_keys,
                    ).data()

                    pest_rows = sess.run(
                        """
                        CALL {
                            MATCH (subj:ThucTheCayTrong|KhaiNiemMien)-[:CO_HUONG_DAN_DAC_TRI]->(p:HuongDanDacTri)
                            WHERE (($use_keys AND coalesce(subj.crop_key, subj.variety_key, subj.concept_key, subj.key, subj.taxon_key) IN $entity_keys)
                                   OR (NOT $use_keys AND subj.ten IN $names))
                              AND coalesce(p.generic_untargeted, false) = false
                            OPTIONAL MATCH (p)-[:DAC_TRI_CHO]->(sb:SauBenh)
                            OPTIONAL MATCH (p)-[:SU_DUNG_VAT_TU]->(m:SanPhamVatTu|HoatChatDuongChat)
                            OPTIONAL MATCH (p)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                            RETURN p.fact_id AS fact_id, 'HuongDanDacTri' AS fact_type,
                                   coalesce(subj.crop_key, subj.variety_key, subj.concept_key, subj.key, subj.taxon_key, '') AS subject_key,
                                   subj.ten AS subject_name,
                                   '' AS trait_name, collect(DISTINCT sb.ten) AS target_pests, collect(DISTINCT m.ten) AS materials,
                                   [] AS avoid_materials,
                                   p.dosage_text AS dosage_text, p.timing_text AS timing_text, '' AS phase, 0 AS step_order, '' AS summary,
                                   null AS gia_tri_min, null AS gia_tri_max, '' AS canonical_unit, '' AS raw_value,
                                   '' AS unit_raw, '' AS unit_conversion_status, '' AS season, false AS conflict_flag,
                                   coalesce(p.generic_untargeted, false) AS generic_untargeted, false AS ocr_temp_suspect,
                                   collect(DISTINCT {unit_id: u.unit_id, page_title: doc.title, quote: ev.quote, quotes: coalesce(ev.evidence_quotes, [ev.quote])}) AS evidence,
                                   reduce(acc = [], qs IN collect(DISTINCT coalesce(ev.evidence_quotes, [ev.quote])) | acc + [q_item IN qs WHERE q_item IS NOT NULL AND NOT q_item IN acc]) AS evidence_quotes
                            UNION ALL
                            MATCH (p:HuongDanDacTri)-[:DAC_TRI_CHO|SU_DUNG_VAT_TU|TRONG_DIEU_KIEN|AP_DUNG_TAI]->(c:KhaiNiemMien)
                            WHERE (($use_keys AND c.concept_key IN $entity_keys)
                                   OR (NOT $use_keys AND c.ten IN $names))
                              AND coalesce(p.generic_untargeted, false) = false
                            OPTIONAL MATCH (subj:ThucTheCayTrong|KhaiNiemMien)-[:CO_HUONG_DAN_DAC_TRI]->(p)
                            OPTIONAL MATCH (p)-[:DAC_TRI_CHO]->(sb:SauBenh)
                            OPTIONAL MATCH (p)-[:SU_DUNG_VAT_TU]->(m:SanPhamVatTu|HoatChatDuongChat)
                            OPTIONAL MATCH (p)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                            RETURN p.fact_id AS fact_id, 'HuongDanDacTri' AS fact_type,
                                   coalesce(subj.crop_key, subj.variety_key, subj.concept_key, subj.key, subj.taxon_key, '') AS subject_key,
                                   coalesce(subj.ten, '') AS subject_name,
                                   '' AS trait_name, collect(DISTINCT sb.ten) AS target_pests, collect(DISTINCT m.ten) AS materials,
                                   [] AS avoid_materials,
                                   p.dosage_text AS dosage_text, p.timing_text AS timing_text, '' AS phase, 0 AS step_order, '' AS summary,
                                   null AS gia_tri_min, null AS gia_tri_max, '' AS canonical_unit, '' AS raw_value,
                                   '' AS unit_raw, '' AS unit_conversion_status, '' AS season, false AS conflict_flag,
                                   coalesce(p.generic_untargeted, false) AS generic_untargeted, false AS ocr_temp_suspect,
                                   collect(DISTINCT {unit_id: u.unit_id, page_title: doc.title, quote: ev.quote, quotes: coalesce(ev.evidence_quotes, [ev.quote])}) AS evidence,
                                   reduce(acc = [], qs IN collect(DISTINCT coalesce(ev.evidence_quotes, [ev.quote])) | acc + [q_item IN qs WHERE q_item IS NOT NULL AND NOT q_item IN acc]) AS evidence_quotes
                        }
                        RETURN DISTINCT fact_id, fact_type, subject_key, subject_name, trait_name, target_pests,
                               materials, avoid_materials, dosage_text, timing_text, phase, step_order, summary,
                               gia_tri_min, gia_tri_max, canonical_unit, raw_value, unit_raw, unit_conversion_status,
                               season, conflict_flag, generic_untargeted, ocr_temp_suspect, evidence, evidence_quotes
                        LIMIT 40
                        """,
                        entity_keys=entity_keys,
                        names=entity_names,
                        use_keys=use_keys,
                    ).data()

                    step_rows = sess.run(
                        """
                        CALL {
                            MATCH (subj:ThucTheCayTrong|KhaiNiemMien)-[:CO_BUOC_CANH_TAC]->(s:BuocCanhTac)
                            WHERE (($use_keys AND coalesce(subj.crop_key, subj.variety_key, subj.concept_key, subj.key, subj.taxon_key) IN $entity_keys)
                                   OR (NOT $use_keys AND subj.ten IN $names))
                              AND coalesce(s.ocr_temp_suspect, false) = false
                            OPTIONAL MATCH (s)-[:SU_DUNG_VAT_TU]->(m:SanPhamVatTu|HoatChatDuongChat)
                            OPTIONAL MATCH (s)-[:TRANH_VAT_TU]->(am:SanPhamVatTu|HoatChatDuongChat)
                            OPTIONAL MATCH (s)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                            RETURN s.fact_id AS fact_id, 'BuocCanhTac' AS fact_type,
                                   coalesce(subj.crop_key, subj.variety_key, subj.concept_key, subj.key, subj.taxon_key, '') AS subject_key,
                                   subj.ten AS subject_name,
                                   '' AS trait_name, [] AS target_pests, collect(DISTINCT m.ten) AS materials,
                                   collect(DISTINCT am.ten) AS avoid_materials,
                                   '' AS dosage_text, '' AS timing_text,
                                   s.phase AS phase, s.step_order AS step_order, s.summary AS summary,
                                   null AS gia_tri_min, null AS gia_tri_max, '' AS canonical_unit, '' AS raw_value,
                                   '' AS unit_raw, '' AS unit_conversion_status, '' AS season, false AS conflict_flag,
                                   false AS generic_untargeted, coalesce(s.ocr_temp_suspect, false) AS ocr_temp_suspect,
                                   collect(DISTINCT {unit_id: u.unit_id, page_title: doc.title, quote: ev.quote, quotes: coalesce(ev.evidence_quotes, [ev.quote])}) AS evidence,
                                   reduce(acc = [], qs IN collect(DISTINCT coalesce(ev.evidence_quotes, [ev.quote])) | acc + [q_item IN qs WHERE q_item IS NOT NULL AND NOT q_item IN acc]) AS evidence_quotes
                            UNION ALL
                            MATCH (s:BuocCanhTac)-[:SU_DUNG_VAT_TU|TRANH_VAT_TU|AP_DUNG_TAI|TRONG_DIEU_KIEN|O_GIAI_DOAN]->(c:KhaiNiemMien)
                            WHERE (($use_keys AND c.concept_key IN $entity_keys)
                                   OR (NOT $use_keys AND c.ten IN $names))
                              AND coalesce(s.ocr_temp_suspect, false) = false
                            OPTIONAL MATCH (subj:ThucTheCayTrong|KhaiNiemMien)-[:CO_BUOC_CANH_TAC]->(s)
                            OPTIONAL MATCH (s)-[:SU_DUNG_VAT_TU]->(m:SanPhamVatTu|HoatChatDuongChat)
                            OPTIONAL MATCH (s)-[:TRANH_VAT_TU]->(am:SanPhamVatTu|HoatChatDuongChat)
                            OPTIONAL MATCH (s)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                            RETURN s.fact_id AS fact_id, 'BuocCanhTac' AS fact_type,
                                   coalesce(subj.crop_key, subj.variety_key, subj.concept_key, subj.key, subj.taxon_key, '') AS subject_key,
                                   coalesce(subj.ten, '') AS subject_name,
                                   '' AS trait_name, [] AS target_pests, collect(DISTINCT m.ten) AS materials,
                                   collect(DISTINCT am.ten) AS avoid_materials,
                                   '' AS dosage_text, '' AS timing_text,
                                   s.phase AS phase, s.step_order AS step_order, s.summary AS summary,
                                   null AS gia_tri_min, null AS gia_tri_max, '' AS canonical_unit, '' AS raw_value,
                                   '' AS unit_raw, '' AS unit_conversion_status, '' AS season, false AS conflict_flag,
                                   false AS generic_untargeted, coalesce(s.ocr_temp_suspect, false) AS ocr_temp_suspect,
                                   collect(DISTINCT {unit_id: u.unit_id, page_title: doc.title, quote: ev.quote, quotes: coalesce(ev.evidence_quotes, [ev.quote])}) AS evidence,
                                   reduce(acc = [], qs IN collect(DISTINCT coalesce(ev.evidence_quotes, [ev.quote])) | acc + [q_item IN qs WHERE q_item IS NOT NULL AND NOT q_item IN acc]) AS evidence_quotes
                        }
                        RETURN DISTINCT fact_id, fact_type, subject_key, subject_name, trait_name, target_pests,
                               materials, avoid_materials, dosage_text, timing_text, phase, step_order, summary,
                               gia_tri_min, gia_tri_max, canonical_unit, raw_value, unit_raw, unit_conversion_status,
                               season, conflict_flag, generic_untargeted, ocr_temp_suspect, evidence, evidence_quotes
                        LIMIT 40
                        """,
                        entity_keys=entity_keys,
                        names=entity_names,
                        use_keys=use_keys,
                    ).data()

                    facts_by_id: dict[str, dict[str, Any]] = {}
                    for row in [*obs_rows, *pest_rows, *step_rows]:
                        fid = row.get("fact_id")
                        if fid and fid not in facts_by_id:
                            facts_by_id[fid] = row
                    facts = list(facts_by_id.values())

                    relationships = sess.run(
                        """
                        MATCH (a:ThucTheCayTrong|KhaiNiemMien)-[r]->(b:ThucTheCayTrong|KhaiNiemMien)
                        WHERE (($use_keys AND coalesce(a.crop_key, a.variety_key, a.concept_key, a.key, a.taxon_key) IN $entity_keys)
                               OR (NOT $use_keys AND a.ten IN $names))
                          AND b.ten IS NOT NULL
                          AND coalesce(a.taxon_key, '') <> 'taxon:plantae'
                          AND coalesce(b.taxon_key, '') <> 'taxon:plantae'
                          AND NOT type(r) IN ['MO_TA_TRONG', 'TOM_TAT', 'CO_QUAN_SAT', 'CO_HUONG_DAN_DAC_TRI', 'CO_BUOC_CANH_TAC', 'CHUNG_MINH_BOI', 'CO_DOAN_VAN', 'TAO_BOI']
                        RETURN labels(a) AS src_labels,
                               coalesce(a.crop_key, a.variety_key, a.concept_key, a.key, a.taxon_key) AS src_key,
                               a.ten AS src_name, type(r) AS rel_type, labels(b) AS dst_labels,
                               coalesce(b.crop_key, b.variety_key, b.concept_key, b.key, b.taxon_key) AS dst_key,
                               b.ten AS dst_name, properties(r) AS props
                        UNION
                        MATCH (b:ThucTheCayTrong|KhaiNiemMien)-[r]->(a:ThucTheCayTrong|KhaiNiemMien)
                        WHERE (($use_keys AND coalesce(a.crop_key, a.variety_key, a.concept_key, a.key, a.taxon_key) IN $entity_keys)
                               OR (NOT $use_keys AND a.ten IN $names))
                          AND b.ten IS NOT NULL
                          AND coalesce(a.taxon_key, '') <> 'taxon:plantae'
                          AND coalesce(b.taxon_key, '') <> 'taxon:plantae'
                          AND NOT type(r) IN ['MO_TA_TRONG', 'TOM_TAT', 'CO_QUAN_SAT', 'CO_HUONG_DAN_DAC_TRI', 'CO_BUOC_CANH_TAC', 'CHUNG_MINH_BOI', 'CO_DOAN_VAN', 'TAO_BOI']
                        RETURN labels(b) AS src_labels,
                               coalesce(b.crop_key, b.variety_key, b.concept_key, b.key, b.taxon_key) AS src_key,
                               b.ten AS src_name, type(r) AS rel_type, labels(a) AS dst_labels,
                               coalesce(a.crop_key, a.variety_key, a.concept_key, a.key, a.taxon_key) AS dst_key,
                               a.ten AS dst_name, properties(r) AS props
                        LIMIT 60
                        """,
                        entity_keys=entity_keys,
                        names=entity_names,
                        use_keys=use_keys,
                    ).data()

                    # Mở rộng 2-hop có chọn lọc khi hỏi thay thế vật tư hoặc theo họ/chi thực vật
                    q_toks_neo = set(_content_tokens(query))
                    has_mat = any("SanPhamVatTu" in (e.get("nhan") or []) or "HoatChatDuongChat" in (e.get("nhan") or []) for e in entities)
                    if has_mat or (q_toks_neo & {"thay", "thế", "tương", "đương", "hoạt", "chất", "dưỡng"}):
                        sub_rels = sess.run(
                            """
                            MATCH (p1:SanPhamVatTu)-[r1:CHUA_HOAT_CHAT|CUNG_CAP_DUONG_CHAT]->(hc:HoatChatDuongChat)<-[r2:CHUA_HOAT_CHAT|CUNG_CAP_DUONG_CHAT]-(p2:SanPhamVatTu)
                            WHERE (($use_keys AND (p1.concept_key IN $entity_keys OR hc.concept_key IN $entity_keys))
                                   OR (NOT $use_keys AND (p1.ten IN $names OR hc.ten IN $names)))
                              AND p1 <> p2
                            RETURN labels(p2) AS src_labels, p2.concept_key AS src_key, p2.ten AS src_name,
                                   type(r2) AS rel_type, labels(hc) AS dst_labels, hc.concept_key AS dst_key,
                                   hc.ten AS dst_name, properties(r2) AS props
                            LIMIT 25
                            """,
                            entity_keys=entity_keys,
                            names=entity_names,
                            use_keys=use_keys,
                        ).data()
                        relationships.extend(sub_rels)
                    has_tax = any("PhanLoaiSinhHoc" in (e.get("nhan") or []) and e.get("entity_key") != "taxon:plantae" for e in entities)
                    if has_tax or (q_toks_neo & {"họ", "chi", "loài", "bộ", "phân", "loại"}):
                        tax_rels = sess.run(
                            """
                            MATCH (c:CayTrong|GiongCay|NhomCay)-[:THUOC_PHAN_LOAI|BAO_GOM*1..2]->(t:PhanLoaiSinhHoc)
                            WHERE (($use_keys AND t.taxon_key IN $entity_keys)
                                   OR (NOT $use_keys AND t.ten IN $names))
                              AND t.taxon_key <> 'taxon:plantae'
                            RETURN labels(c) AS src_labels,
                                   coalesce(c.crop_key, c.variety_key, c.key) AS src_key,
                                   c.ten AS src_name, 'THUOC_PHAN_LOAI' AS rel_type,
                                   labels(t) AS dst_labels, t.taxon_key AS dst_key,
                                   t.ten AS dst_name, {} AS props
                            LIMIT 25
                            """,
                            entity_keys=entity_keys,
                            names=entity_names,
                            use_keys=use_keys,
                        ).data()
                        relationships.extend(tax_rels)

            if text_units:
                seen_neo_fids = {f.get("fact_id") for f in facts if f.get("fact_id")}
                for tu in text_units:
                    for linked in tu.get("du_kien_lien_ket") or []:
                        lfid = linked.get("fact_id")
                        if lfid and lfid not in seen_neo_fids:
                            seen_neo_fids.add(lfid)
                            facts.append({
                                "fact_id": lfid,
                                "subject_name": linked.get("subject") or "",
                                "evidence": [{"unit_id": tu.get("chunk_id") or "", "page_title": tu.get("trang_nguon") or "", "quote": linked.get("quote") or ""}],
                            })
            if facts:
                facts = score_and_filter_facts(query, facts, entities, text_units, top_k_facts=20)
            if relationships:
                dedup_rels: list[dict[str, Any]] = []
                seen_rsigs: set[tuple[str, str, str]] = set()
                for r in relationships:
                    sig = (str(r.get("src_key") or ""), str(r.get("rel_type") or ""), str(r.get("dst_key") or ""))
                    if sig not in seen_rsigs:
                        seen_rsigs.add(sig)
                        dedup_rels.append(r)
                relationships = score_and_sort_relationships(query, dedup_rels, entities, top_k_rels=25)
            if resolved_mode in {"global", "hybrid"}:
                communities = sess.run(QUERY_GLOBAL_GRAPHRAG_COMMUNITIES, top_k=max(top_k, 6), query_vector=q_vec, level=None).data()
        return {
            "mode_used": resolved_mode,
            "source": "neo4j",
            "entities": entities,
            "text_units": text_units,
            "facts": facts,
            "relationships": relationships,
            "communities": communities,
        }

    @staticmethod
    def _has_grounding_evidence(
        retrieved: dict[str, Any], query: str = "", embedding_backend: str = ""
    ) -> bool:
        q_tokens = _content_tokens(query)
        q_tok_set = set(q_tokens)
        q_bigrams = set(pairwise(q_tokens)) if len(q_tokens) >= 2 else set()

        def _doc_grounds(text: str) -> bool:
            if not q_tok_set or not text:
                return False
            d_tokens = _content_tokens(text)
            if not d_tokens:
                return False
            d_tok_set = set(d_tokens)
            tok_ov = len(q_tok_set & d_tok_set)
            if tok_ov == 0:
                return False
            tok_cov = tok_ov / max(1, len(q_tok_set))
            bg_ov = len(q_bigrams & set(pairwise(d_tokens))) if q_bigrams and len(d_tokens) >= 2 else 0
            return bg_ov >= 1 or (tok_ov >= 2 and tok_cov >= 0.5 and len(q_tok_set) >= 3) or tok_ov >= 3

        entities = retrieved.get("entities", [])
        real_entity = False
        for e in entities:
            if bool(e.get("exact_match")):
                real_entity = True
                break
            cach_goi = e.get("cach_goi") or []
            if isinstance(cach_goi, str):
                cach_goi = [cach_goi]
            e_names = " ".join([
                str(e.get("ten") or ""),
                str(e.get("ten_chinh") or ""),
                *(str(x) for x in cach_goi),
            ])
            e_toks = set(_content_tokens(e_names))
            ov = len(q_tok_set & e_toks) if q_tok_set else 0
            msc = float(e.get("match_score", e.get("score", 0.0)) or 0.0)
            if (
                ov >= 2
                or (msc >= 0.75 and ov >= 1 and (len(e_toks) <= 1 or msc < 2.0 or e_toks <= q_tok_set))
                or (len(q_tok_set) <= 2 and ov >= 1 and e_toks and e_toks <= q_tok_set)
            ):
                real_entity = True
                break

        fact_overlap = False
        if q_tok_set:
            for f in retrieved.get("facts", []):
                ev_quotes = " ".join(str(ev.get("quote") or "") for ev in (f.get("evidence") or []) if isinstance(ev, dict))
                fact_text = " ".join([
                    str(f.get("subject_name") or ""),
                    str(f.get("trait_name") or ""),
                    str(f.get("summary") or ""),
                    str(f.get("dosage_text") or ""),
                    str(f.get("timing_text") or ""),
                    str(f.get("raw_value") or ""),
                    " ".join(f.get("target_pests") or []),
                    " ".join(f.get("materials") or []),
                    " ".join(f.get("avoid_materials") or []),
                    ev_quotes,
                ])
                if _doc_grounds(fact_text):
                    fact_overlap = True
                    break

        lexical_unit = any(
            _doc_grounds(str(u.get("clean_text", u.get("noi_dung", ""))))
            for u in retrieved.get("text_units", [])
        ) if q_tok_set else False

        comm_overlap = False
        if q_tok_set:
            for c in retrieved.get("communities", []):
                target_ents = c.get("target_entities") or c.get("thuc_the_dai_dien") or []
                c_txt = " ".join([
                    str(c.get("tieu_de", "")),
                    str(c.get("tom_tat", "")),
                    " ".join(str(x) for x in target_ents),
                    " ".join(str(x) for x in (c.get("sau_benh_chinh") or [])),
                    " ".join(str(x) for x in (c.get("ky_thuat_chinh") or [])),
                ])
                if _doc_grounds(c_txt):
                    comm_overlap = True
                    break

        backend = (embedding_backend or "").lower()
        is_transformers = backend.startswith("transformers")
        e5_vec_calibrated = is_transformers and any(
            float(row.get("cos_score", row.get("score", 0.0)) or 0.0) >= 0.85
            for row in [*retrieved.get("text_units", []), *retrieved.get("communities", [])]
        )

        has_facts = bool(retrieved.get("facts")) and (real_entity or fact_overlap)
        has_units = bool(retrieved.get("text_units")) and (real_entity or lexical_unit or e5_vec_calibrated)
        has_comms = bool(retrieved.get("communities")) and (real_entity or comm_overlap or lexical_unit or fact_overlap or e5_vec_calibrated)
        return real_entity or has_facts or has_units or has_comms

    def answer(
        self,
        query: str,
        *,
        mode: str = "auto",
        top_k: int = 6,
        retrieval_only: bool = False,
    ) -> dict[str, Any]:
        """Truy xuất + tổng hợp câu trả lời GraphRAG (hỗ trợ Map-Reduce cho Global Search & Safe Refusal)."""
        retrieved = self.retrieve(query, mode=mode, top_k=top_k)
        mode_used = retrieved["mode_used"]
        if retrieval_only:
            return {"query": query, **retrieved}

        refusal_msg = "Không tìm thấy dữ kiện có căn cứ trong WikiCrop-KG để trả lời câu hỏi này."
        backend = str(
            (self.local_index.manifest if self.local_index is not None else {}).get("embedding_backend", "")
            or getattr(self, "_backend_name", settings.embedding_backend)
        )
        comms = retrieved.get("communities", [])
        is_grounded = self._has_grounding_evidence(retrieved, query, backend)
        domain_q_toks = set(_content_tokens(query)) - _GLOBAL_META_TOKENS

        def _refuse() -> dict[str, Any]:
            return GraphRAGAnswer(
                mode_used=mode_used,
                answer=refusal_msg,
                citations=[],
                communities_used=[],
                entities_used=[],
                refused=True,
            ).model_dump()

        if mode_used == "local" and not is_grounded:
            return _refuse()
        if mode_used == "global" and (not comms or (len(comms) <= 4 and not is_grounded)):
            return _refuse()
        if mode_used in {"global", "hybrid"} and not is_grounded and classify_query_mode(query) != "global":
            return _refuse()
        if mode_used in {"global", "hybrid"} and domain_q_toks and not is_grounded:
            # Chặn Map-Reduce khi câu hỏi mang chủ đề OOD cụ thể nhưng không có cộng đồng/ngữ cảnh nào khớp
            has_comm_tok_or_sem = any(
                bool(domain_q_toks & set(_content_tokens(" ".join([
                    str(c.get("tieu_de", "")),
                    str(c.get("tom_tat", "")),
                    " ".join(str(x) for x in (c.get("target_entities") or c.get("thuc_the_dai_dien") or [])),
                ]))))
                for c in comms
            )
            if not has_comm_tok_or_sem:
                return _refuse()
        if mode_used == "hybrid" and not is_grounded and (not comms or len(comms) <= 4):
            return _refuse()

        # Global Map-Reduce khi có > 4 cộng đồng
        mapped_partials: list[dict[str, Any]] = []
        if mode_used in {"global", "hybrid"} and len(comms) > 4:
            map_schema = MapCommunityPartial.model_json_schema()
            for i in range(0, len(comms), 4):
                batch_comms = comms[i : i + 4]
                raw_map, _in, _out, _m = self.transport.extract_raw(
                    prompt=json.dumps({"query": query, "communities": batch_comms}, ensure_ascii=False),
                    system_prompt=_SYSTEM_GLOBAL_MAP,
                    schema=map_schema,
                    timeout_s=settings.agy_timeout_s,
                    max_output_tokens=2048,
                    model_override=self.model_name,
                )
                part = MapCommunityPartial.model_validate_json(raw_map)
                if part.relevant and part.key_points:
                    mapped_partials.append(part.model_dump())

        if mode_used in {"global", "hybrid"} and len(comms) > 4 and not mapped_partials and (mode_used == "global" or not is_grounded):
            return _refuse()

        evidence_ctx = {
            "query": query,
            "mode_used": mode_used,
            "entities": [
                {
                    "entity_key": e.get("entity_key"),
                    "label": e.get("label") or e.get("nhan"),
                    "ten": e.get("ten") or e.get("ten_chinh"),
                    "cach_goi": e.get("cach_goi") or [],
                }
                for e in retrieved.get("entities", [])
            ],
            "facts": retrieved.get("facts", []),
            "relationships": retrieved.get("relationships", [])[:15],
            "text_units": [
                {
                    "unit_id": u.get("unit_id") or u.get("chunk_id"),
                    "page_title": u.get("page_title") or u.get("trang_nguon", ""),
                    "clean_text": (u.get("clean_text") or u.get("noi_dung", ""))[:1200],
                }
                for u in retrieved.get("text_units", [])
            ],
            "communities": comms if not (mode_used in {"global", "hybrid"} and len(comms) > 4) else [],
            "global_map_points": mapped_partials,
        }
        raw_ans, _in, _out, _m = self.transport.extract_raw(
            prompt=json.dumps(evidence_ctx, ensure_ascii=False),
            system_prompt=_SYSTEM_GRAPHRAG_ANSWER,
            schema=GraphRAGAnswer.model_json_schema(),
            timeout_s=settings.agy_timeout_s,
            max_output_tokens=4096,
            model_override=self.model_name,
        )
        ans = GraphRAGAnswer.model_validate_json(raw_ans)
        if ans.refused:
            ans.citations = []
            ans.communities_used = []
            ans.entities_used = []
            if not ans.answer.strip():
                ans.answer = refusal_msg
            return ans.model_dump()

        # Post-Synthesis Grounding Verifier: xác minh citation IDs thuộc evidence_ctx
        valid_source_ids: set[str] = set()
        for e in evidence_ctx["entities"]:
            if e.get("entity_key"):
                valid_source_ids.add(str(e["entity_key"]))
        for u in evidence_ctx["text_units"]:
            if u.get("unit_id"):
                valid_source_ids.add(str(u["unit_id"]))
        for f in evidence_ctx["facts"]:
            if f.get("fact_id"):
                valid_source_ids.add(str(f["fact_id"]))
            for ev in f.get("evidence") or []:
                if isinstance(ev, dict) and ev.get("unit_id"):
                    valid_source_ids.add(str(ev["unit_id"]))
        for c in comms:
            if c.get("community_key"):
                valid_source_ids.add(str(c["community_key"]))
        for mp in mapped_partials:
            for ck in mp.get("community_keys") or []:
                if ck:
                    valid_source_ids.add(str(ck))

        ans.citations = [cit for cit in ans.citations if cit.source_id in valid_source_ids]
        if not ans.citations:
            fallback_citations: list[CitationItem] = []
            for u in evidence_ctx["text_units"]:
                uid = u.get("unit_id")
                if uid:
                    fallback_citations.append(CitationItem(
                        source_id=str(uid),
                        page_title=str(u.get("page_title") or ""),
                        quote=str(u.get("clean_text") or "")[:200],
                    ))
                    if len(fallback_citations) >= 2:
                        break
            if not fallback_citations:
                for f in evidence_ctx["facts"]:
                    evs = [ev for ev in (f.get("evidence") or []) if isinstance(ev, dict) and ev.get("unit_id")]
                    if evs:
                        fallback_citations.append(CitationItem(
                            source_id=str(evs[0]["unit_id"]),
                            page_title=str(evs[0].get("page_title") or ""),
                            quote=str(evs[0].get("quote") or "")[:200],
                        ))
                    elif f.get("fact_id"):
                        fallback_citations.append(CitationItem(
                            source_id=str(f["fact_id"]),
                            page_title=str(f.get("subject_name") or ""),
                            quote=str(f.get("summary") or f.get("trait_name") or f.get("dosage_text") or "")[:200],
                        ))
                    if len(fallback_citations) >= 2:
                        break
            if not fallback_citations:
                for c in comms:
                    ck = c.get("community_key")
                    if ck:
                        fallback_citations.append(CitationItem(
                            source_id=str(ck),
                            page_title=str(c.get("tieu_de") or ""),
                            quote=str(c.get("tom_tat") or "")[:200],
                        ))
                        if len(fallback_citations) >= 2:
                            break
            if not fallback_citations:
                for e in evidence_ctx["entities"]:
                    ek = e.get("entity_key")
                    if ek:
                        fallback_citations.append(CitationItem(
                            source_id=str(ek),
                            page_title=str(e.get("ten") or ""),
                            quote=str(e.get("ten") or ""),
                        ))
                        break

            if fallback_citations and (is_grounded or mapped_partials or (mode_used == "global" and comms)):
                ans.citations = fallback_citations
            else:
                return _refuse()

        return ans.model_dump()
