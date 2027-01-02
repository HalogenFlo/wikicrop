"""Kiểm thử GraphRAG Index (xuất + nạp + tìm Local/Global), Query Engine (Map-Reduce + Safe Refusal) và dọn hardcode."""

from __future__ import annotations

import json
from pathlib import Path

from wikicrop_kg.canonicalize.taxonomy_guard import (
    assess_page_taxonomy,
    derive_corpus_family_to_order,
)
from wikicrop_kg.graph.community_builder import build_and_attach_communities
from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex, export_graphrag_index
from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG, classify_query_mode
from wikicrop_kg.graph.neo4j_loader import assemble_graph_bundle
from wikicrop_kg.ingest.wikitext_cleaner import inspect_page_metadata


def test_zero_hardcode_family_to_order_and_page_type_detection():
    # Không phụ thuộc page_id == 188/189 hay "Poales" cứng
    m_junk = inspect_page_metadata("nội dung thử", page_id=9991, title="Sandbox")
    assert m_junk.page_type == "junk"
    m_guide = inspect_page_metadata("hướng dẫn chung", page_id=9992, title="Kỹ thuật trồng hoa kiểng")
    assert m_guide.page_type == "non_crop_guide"
    m_bo_bug = inspect_page_metadata("{{InfoPlant1|Bo=Fabaceae|Ho=Fabaceae}}", page_id=9993, title="Cây Đậu Mới")
    assert "bo_fabaceae_taxonomy_bug" in m_bo_bug.flags

    fam_order = derive_corpus_family_to_order([
        {"page_id": 1, "page_type": "taxon_or_crop", "infobox": {"Bo": "Poales", "Ho": "Poaceae"}},
        {"page_id": 2, "page_type": "taxon_or_crop", "infobox": {"Bo": "Fabales", "Ho": "Fabaceae"}},
    ])
    assert fam_order == {"poaceae": "Poales", "fabaceae": "Fabales"}

    res = assess_page_taxonomy(
        {"page_id": 500, "title": "Cây Đậu Lạ", "infobox": {"Bo": "Fabaceae", "Chi": "Vigna"}, "ncbi_txids": []},
        family_to_order_map=fam_order,
    )
    assert res.taxonomy_nodes[0]["bo"] == "Fabales"


def test_export_graphrag_index_and_local_global_query_engine(tmp_path: Path):
    pages_meta = [
        {"page_id": 62, "title": "Lúa", "page_type": "taxon_or_crop", "wiki_approval_status": "approved_current", "infobox_type": "InfoPlant1", "infobox": {"Bo": "Poales", "Ho": "Poaceae", "Chi": "Oryza", "Loai": "Oryza sativa"}, "categories": [], "resolved_links": [], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": None, "page_hash": "h62"},
        {"page_id": 200, "title": "Lúa ST25", "page_type": "taxon_or_crop", "wiki_approval_status": "approved_current", "infobox_type": "InfoCropPlant", "infobox": {"Bo": "Poales", "Ho": "Poaceae", "Chi": "Oryza", "TenLoai": "Oryza sativa"}, "categories": [], "resolved_links": ["Lúa"], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": "1162", "page_hash": "h200"},
        {"page_id": 30, "title": "Dừa", "page_type": "taxon_or_crop", "wiki_approval_status": "approved_current", "infobox_type": "InfoPlant1", "infobox": {"Bo": "Arecales", "Ho": "Arecaceae", "Chi": "Cocos", "TenLoai": "Cocos nucifera"}, "categories": [], "resolved_links": [], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": None, "page_hash": "h30"},
        {"page_id": 384, "title": "Khóm / Dứa", "page_type": "taxon_or_crop", "wiki_approval_status": "approved_current", "infobox_type": "InfoPlant1", "infobox": {"Bo": "Poales", "Ho": "Bromeliaceae", "Chi": "Ananas", "TenLoai": "Ananas comosus"}, "categories": [], "resolved_links": [], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": None, "page_hash": "h384"},
    ]
    text_units = [
        {"unit_id": "u:62:0000", "page_id": 62, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "GT", "clean_text": "Cây lúa nước.", "char_start": 0, "char_end": 13, "span_hash": "s62"},
        {"unit_id": "u:200:0000", "page_id": 200, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "NS", "clean_text": "Lúa ST25 đạt năng suất 7-8 tấn/ha vụ Đông Xuân. Trừ đạo ôn bằng Beam 75WP (Tricyclazole). Phun thuốc bảo vệ thực vật định kỳ.", "char_start": 0, "char_end": 122, "span_hash": "s200"},
        {"unit_id": "u:30:0000", "page_id": 30, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "GT", "clean_text": "Cây dừa nước ngọt Bến Tre.", "char_start": 0, "char_end": 26, "span_hash": "s30"},
        {"unit_id": "u:384:0000", "page_id": 384, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "GT", "clean_text": "Khóm còn gọi là Dứa, giàu bromelain.", "char_start": 0, "char_end": 37, "span_hash": "s384"},
    ]
    extracted_records = [
        {
            "block_id": "blk:200:000",
            "page_id": 200,
            "result": {
                "block_id": "blk:200:000",
                "page_id": 200,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "e1", "sub_label": "GiongCay", "ten": "Lúa ST25", "evidence": [{"chunk_id": "u:200:0000", "quote": "Lúa ST25"}]},
                ],
                "trait_observations": [
                    {
                        "local_id": "o1",
                        "subject_local_id": "e1",
                        "trait_name": "Năng suất",
                        "trait_category": "yield_quality",
                        "gia_tri_min": 7.0,
                        "gia_tri_max": 8.0,
                        "raw_value": "7-8",
                        "unit_raw": "tấn/ha",
                        "season": "Đông Xuân",
                        "evidence": [{"chunk_id": "u:200:0000", "quote": "năng suất 7-8 tấn/ha vụ Đông Xuân"}],
                    }
                ],
                "pesticide_guidances": [
                    {
                        "local_id": "p_safe",
                        "subject_local_id": "e1",
                        "target_pest_names": ["Đạo ôn"],
                        "product_names": ["Beam 75WP"],
                        "active_ingredient_names": ["Tricyclazole"],
                        "generic_untargeted": False,
                        "evidence": [{"chunk_id": "u:200:0000", "quote": "Trừ đạo ôn bằng Beam 75WP (Tricyclazole)"}],
                    },
                    {
                        "local_id": "p_unsafe",
                        "subject_local_id": "e1",
                        "target_pest_names": [],
                        "product_names": ["thuốc bảo vệ thực vật"],
                        "generic_untargeted": True,
                        "evidence": [{"chunk_id": "u:200:0000", "quote": "Phun thuốc bảo vệ thực vật định kỳ"}],
                    },
                ],
                "coverage": [{"chunk_id": "u:200:0000", "status": "COVERED", "extracted_ids": ["e1", "o1", "p_safe", "p_unsafe"]}],
            },
        }
    ]
    bundle = assemble_graph_bundle(pages_meta, text_units, extracted_records)
    build_and_attach_communities(bundle, use_ai_summary=False)

    idx_dir = tmp_path / "graphrag_index"
    manifest = export_graphrag_index(bundle, idx_dir, embedding_backend="hash", embedding_dim=384)
    assert manifest["counts"]["communities"] == len(bundle.communities)
    assert (idx_dir / "embeddings.npz").exists()

    idx = LocalGraphRAGIndex(idx_dir)

    # 1) Retrieval Local giữ dấu (Dứa -> Khóm, không nhầm Dừa) và chặn khuyến cáo BVTV generic_untargeted
    class AnswerPort:
        model_name = "gemini-4-hydrogen-medium"

        def __init__(self) -> None:
            self.map_calls = 0

        def extract_raw(self, prompt, system_prompt, schema, **kwargs):
            obj = json.loads(prompt)
            if "Map" in system_prompt:
                self.map_calls += 1
                keys = [c["community_key"] for c in obj["communities"]]
                return json.dumps({
                    "relevant": True,
                    "key_points": [f"Tổng hợp từ {', '.join(keys)}"],
                    "community_keys": keys,
                }, ensure_ascii=False), 20, 20, self.model_name
            return json.dumps({
                "mode_used": obj.get("mode_used", "local"),
                "answer": "Lúa ST25 đạt năng suất 7-8 tấn/ha vụ Đông Xuân và trị đạo ôn bằng Beam 75WP.",
                "citations": [{"source_id": "u:200:0000", "page_title": "Lúa ST25", "quote": "năng suất 7-8 tấn/ha vụ Đông Xuân"}],
                "communities_used": [c["community_key"] for c in obj.get("communities", [])[:2]],
                "entities_used": ["Lúa ST25"],
                "refused": False,
            }, ensure_ascii=False), 30, 30, self.model_name

    port = AnswerPort()
    rag = WikiCropGraphRAG(local_index=idx, transport=port)

    assert classify_query_mode("Lúa ST25 năng suất bao nhiêu tấn/ha?") == "local"
    assert classify_query_mode("Tổng quan các nhóm cây trong WikiCrop?") == "global"

    ret_dua = rag.answer("Cây Dứa có tác dụng gì?", mode="local", retrieval_only=True)
    assert ret_dua["entities"][0]["ten"] == "Khóm"

    ret_st25 = rag.answer("Lúa ST25 năng suất bao nhiêu?", mode="local", retrieval_only=True)
    fact_ids = {f["fact_id"] for f in ret_st25["facts"]}
    assert "pest:blk:200:000:p_safe" in fact_ids
    assert "pest:blk:200:000:p_unsafe" not in fact_ids

    # 2) Local synthesis có trích dẫn
    ans_local = rag.answer("Lúa ST25 năng suất bao nhiêu?", mode="local")
    assert ans_local["refused"] is False
    assert ans_local["citations"][0]["source_id"] == "u:200:0000"

    # 3) Safe refusal khi truy vấn ký tự không tồn tại
    ans_refuse = rag.answer("zxqvbnm12345 không tồn tại?", mode="local")
    assert ans_refuse["refused"] is True

    # 4) Global Map-Reduce khi có >4 cộng đồng
    import numpy as np

    while len(idx.communities) < 6:
        k = len(idx.communities)
        idx.communities.append({**idx.communities[0], "community_key": f"comm:L0:extra{k}"})
        idx.community_embeddings = np.vstack([idx.community_embeddings, idx.community_embeddings[0:1]])
    ans_global = rag.answer("Tổng quan các nhóm cây?", mode="global", top_k=6)
    assert port.map_calls == 2
    assert ans_global["mode_used"] == "global"


def test_neo4j_backend_retrieve_returns_structured_facts():
    class FakeResult:
        def __init__(self, rows):
            self._rows = rows

        def data(self):
            return self._rows

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, query, **params):
            if "wikicrop_vietnamese_ft" in query:
                return FakeResult([{"ten_chinh": "Lúa ST25", "cach_goi": [], "mo_ta": "", "score": 2.0}])
            if "doan_van_embedding_index" in query:
                return FakeResult([{"chunk_id": "u:66:0000", "score": 0.9, "trang_nguon": "Lúa ST25", "noi_dung": "...", "du_kien_lien_ket": []}])
            if "QuanSatTinhTrang" in query:
                return FakeResult([{"fact_id": "obs:1", "fact_type": "QuanSatTinhTrang", "subject_name": "Lúa ST25", "trait_name": "Năng suất", "gia_tri_min": 7.0, "gia_tri_max": 8.0, "canonical_unit": "tấn/ha", "raw_value": "7-8", "unit_raw": "tấn/ha", "unit_conversion_status": "canonical", "season": "Đông Xuân", "conflict_flag": False}])
            return FakeResult([])

    class FakeDriver:
        def session(self, database=None):
            return FakeSession()

    rag = WikiCropGraphRAG(neo4j_driver=FakeDriver(), embed_query_fn=lambda q: [0.1] * 384)
    ret = rag.retrieve("Lúa ST25 năng suất bao nhiêu?", mode="local", top_k=4)
    assert ret["source"] == "neo4j"
    assert len(ret["facts"]) == 1
    assert ret["facts"][0]["unit_conversion_status"] == "canonical"


def test_f17_f18_safe_grounding_refuses_default_score_and_accepts_real_match():
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG

    assert not WikiCropGraphRAG._has_grounding_evidence({"entities": [{"ten": "Lúa"}]}, "mystery crop", "e5")
    assert not WikiCropGraphRAG._has_grounding_evidence({"text_units": [{"score": 0.11, "clean_text": "unrelated"}]}, "bưởi", "neo4j")
    assert WikiCropGraphRAG._has_grounding_evidence({"entities": [{"ten": "Lúa ST25", "match_score": 0.8}]}, "Lúa ST25 năng suất", "e5")
    assert not WikiCropGraphRAG._has_grounding_evidence({"text_units": [{"score": 0.23}]}, "unknown", "hash")
    assert WikiCropGraphRAG._has_grounding_evidence({"text_units": [{"score": 0.23, "clean_text": "Lúa ST25 năng suất cao"}]}, "Lúa ST25 năng suất", "hash")


def test_f18_map_reduce_does_not_restore_unranked_communities():
    import json
    from types import SimpleNamespace

    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG

    class Port:
        def __init__(self, relevant: bool = False):
            self.relevant = relevant
            self.prompts = []

        def extract_raw(self, prompt, system_prompt, schema, **kwargs):
            self.prompts.append((system_prompt, prompt))
            if "Global GraphRAG" in system_prompt:
                return json.dumps({
                    "relevant": self.relevant,
                    "key_points": ["Tổng quan nhóm cây"] if self.relevant else [],
                    "community_keys": ["c0"] if self.relevant else [],
                }), 0, 0, "test"
            return json.dumps({"mode_used": "global", "answer": "ok", "citations": [], "communities_used": [], "entities_used": [], "refused": False}), 0, 0, "test"

    idx = SimpleNamespace(manifest={"embedding_backend": "hash"})
    port_empty = Port(relevant=False)
    rag_empty = WikiCropGraphRAG(local_index=idx, transport=port_empty)
    rag_empty.retrieve = lambda *args, **kwargs: {
        "mode_used": "global",
        "communities": [{"community_key": f"c{i}", "score": 0.8} for i in range(6)],
        "entities": [], "facts": [], "text_units": [], "relationships": [],
    }
    res_empty = rag_empty.answer("tổng quan cây", mode="global")
    assert res_empty["refused"] is True
    assert all("Global GraphRAG" in sys_p for sys_p, _ in port_empty.prompts)

    port_rel = Port(relevant=True)
    rag_rel = WikiCropGraphRAG(local_index=idx, transport=port_rel)
    rag_rel.retrieve = rag_empty.retrieve
    rag_rel.answer("tổng quan cây", mode="global")
    answer_payload = json.loads(port_rel.prompts[-1][1])
    assert answer_payload["communities"] == []
    assert len(answer_payload["global_map_points"]) == 2


def test_f17_neo4j_fulltext_query_drops_lucene_operators_without_raw_fallback():
    calls = []

    class Result:
        def data(self):
            return []

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, query, **params):
            calls.append((query, params))
            return Result()

    class Driver:
        def session(self, database=None):
            return Session()

    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG

    WikiCropGraphRAG(neo4j_driver=Driver(), embed_query_fn=lambda _: [0.0] * 384).retrieve("AND OR NOT !!!", mode="local")
    assert not any("wikicrop_vietnamese_ft" in query for query, _ in calls)


def test_f21_hash_embedding_normalizes_punctuation_and_stopwords():
    from wikicrop_kg.graph.embeddings import deterministic_local_embedding

    assert deterministic_local_embedding("lúa, ST25!") == deterministic_local_embedding("lúa ST25")
    assert deterministic_local_embedding("và của trong") == [0.0] * 384
    assert deterministic_local_embedding("cách trồng bưởi") != [0.0] * 384


def test_f21_fact_index_exports_layer2_context_keys_and_observation_metadata(tmp_path: Path):
    from wikicrop_kg.graph.neo4j_loader import GraphBundle

    bundle = GraphBundle(
        pages=[{"page_id": 1, "title": "Lúa"}],
        concepts=[{"concept_key": "stage:truong_thanh", "sub_label": "GiaiDoanSinhTruong", "ten": "trưởng thành"}],
        observations=[{
            "fact_id": "obs:1", "gia_tri_min": 1, "gia_tri_max": 2, "canonical_unit": "cm",
            "raw_value": "1-2", "unit_raw": "cm", "unit_conversion_status": "canonical",
            "season": "", "stage_name": "trưởng thành", "condition_names": ["đất ẩm"],
            "location_names": ["Đồng bằng sông Cửu Long"], "ocr_temp_suspect": True,
        }],
        edges=[
            {"rel_type": "CO_QUAN_SAT", "src_label": "CayTrong", "src_key": "crop:lua", "dst_label": "QuanSatTinhTrang", "dst_key": "obs:1", "props": {}},
            {"rel_type": "DO_TINH_TRANG", "src_label": "QuanSatTinhTrang", "src_key": "obs:1", "dst_label": "TinhTrang", "dst_key": "trait:nang_suat", "props": {}},
            {"rel_type": "O_GIAI_DOAN", "src_label": "QuanSatTinhTrang", "src_key": "obs:1", "dst_label": "GiaiDoanSinhTruong", "dst_key": "stage:truong_thanh", "props": {}},
            {"rel_type": "TRONG_DIEU_KIEN", "src_label": "QuanSatTinhTrang", "src_key": "obs:1", "dst_label": "DieuKienMoiTruong", "dst_key": "condition:dat_am", "props": {}},
            {"rel_type": "AP_DUNG_TAI", "src_label": "QuanSatTinhTrang", "src_key": "obs:1", "dst_label": "DiaDanh", "dst_key": "location:dbscl", "props": {}},
        ],
    )
    export_graphrag_index(bundle, tmp_path / "idx", embedding_dim=16)
    fact = json.loads((tmp_path / "idx" / "facts.jsonl").read_text(encoding="utf-8"))
    assert fact["concept_keys"] == ["condition:dat_am", "location:dbscl", "stage:truong_thanh", "trait:nang_suat"]
    assert fact["stage_names"] == ["trưởng thành"]
    assert fact["condition_names"] == ["đất ẩm"]
    assert fact["location_names"] == ["Đồng bằng sông Cửu Long"]
    assert fact["ocr_temp_suspect"] is True


def test_local_search_ranks_matching_pesticide_and_trait_facts_first(tmp_path: Path):
    pages_meta = [
        {"page_id": 2, "title": "Bưởi", "page_type": "taxon_or_crop", "wiki_approval_status": "approved_current", "infobox_type": "InfoPlant1", "infobox": {"Ho": "Rutaceae", "Chi": "Citrus", "TenLoai": "Citrus maxima"}, "categories": [], "resolved_links": [], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": None, "page_hash": "h2"},
    ]
    text_units = [
        {"unit_id": "u:2:0000", "page_id": 2, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "GT", "clean_text": "Bưởi có vitamin C 40 mg%, sâu đục trái bưởi hại nặng, phun Virtako 40 WG (Chlorantraniliprole). Bưởi Đoan Hùng đường kính 15 cm.", "char_start": 0, "char_end": 130, "span_hash": "s2"},
    ]
    noise_obs = [
        {
            "local_id": f"o_noise_{i}",
            "subject_local_id": "e_buoi",
            "trait_name": f"Chỉ tiêu phụ {i}",
            "raw_value": str(i),
            "unit_raw": "mg%",
            "evidence": [{"chunk_id": "u:2:0000", "quote": "vitamin C 40 mg%"}],
        }
        for i in range(25)
    ]
    extracted_records = [
        {
            "block_id": "blk:2:000",
            "page_id": 2,
            "result": {
                "block_id": "blk:2:000",
                "page_id": 2,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "e_buoi", "sub_label": "CayTrong", "ten": "Bưởi", "evidence": [{"chunk_id": "u:2:0000", "quote": "Bưởi"}]},
                    {"local_id": "v_dh", "sub_label": "GiongCay", "ten": "Bưởi Đoan Hùng", "evidence": [{"chunk_id": "u:2:0000", "quote": "Bưởi Đoan Hùng"}]},
                ],
                "trait_observations": [
                    *noise_obs,
                    {
                        "local_id": "o_dh_dk",
                        "subject_local_id": "v_dh",
                        "trait_name": "đường kính quả",
                        "gia_tri_min": 15.0,
                        "gia_tri_max": 15.0,
                        "raw_value": "15",
                        "unit_raw": "cm",
                        "evidence": [{"chunk_id": "u:2:0000", "quote": "Bưởi Đoan Hùng đường kính 15 cm"}],
                    },
                ],
                "pesticide_guidances": [
                    {
                        "local_id": "pg_sdt",
                        "subject_local_id": "e_buoi",
                        "target_pest_names": ["Sâu đục trái bưởi"],
                        "product_names": ["Virtako 40 WG"],
                        "active_ingredient_names": ["Chlorantraniliprole"],
                        "generic_untargeted": False,
                        "evidence": [{"chunk_id": "u:2:0000", "quote": "sâu đục trái bưởi hại nặng, phun Virtako 40 WG (Chlorantraniliprole)"}],
                    }
                ],
                "coverage": [{"chunk_id": "u:2:0000", "status": "COVERED", "extracted_ids": ["e_buoi", "v_dh", "o_dh_dk", "pg_sdt"]}],
            },
        }
    ]
    bundle = assemble_graph_bundle(pages_meta, text_units, extracted_records)
    idx_dir = tmp_path / "idx"
    export_graphrag_index(bundle, idx_dir, embedding_backend="hash", embedding_dim=384)
    idx = LocalGraphRAGIndex(idx_dir)
    rag = WikiCropGraphRAG(local_index=idx)

    ret_pest = rag.answer("Trị sâu đục trái bưởi bằng thuốc gì?", mode="local", retrieval_only=True)
    assert ret_pest["facts"][0]["fact_id"] == "pest:blk:2:000:pg_sdt"

    ret_dk = rag.answer("Đường kính quả Bưởi Đoan Hùng bao nhiêu?", mode="local", retrieval_only=True)
    assert ret_dk["facts"][0]["fact_id"] == "obs:blk:2:000:o_dh_dk"



def test_div01_untargeted_excluded_from_community_edges_and_hybrid_safe_refusal():
    from types import SimpleNamespace

    from wikicrop_kg.graph.community_builder import detect_graph_communities
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
    from wikicrop_kg.graph.neo4j_loader import GraphBundle

    bundle = GraphBundle(
        crops=[{"crop_key": "crop:a", "ten": "Cay A"}],
        concepts=[{"concept_key": "pest:a", "sub_label": "SauBenh", "ten": "Sau A"}],
        pesticide_guidances=[{"fact_id": "guide:generic", "generic_untargeted": True}],
        edges=[
            {"rel_type": "KHUYEN_CAO", "src_label": "CayTrong", "src_key": "crop:a", "dst_label": "HuongDanDacTri", "dst_key": "guide:generic"},
            {"rel_type": "AP_DUNG_CHO", "src_label": "HuongDanDacTri", "src_key": "guide:generic", "dst_label": "SauBenh", "dst_key": "pest:a"},
        ],
    )
    communities = detect_graph_communities(bundle, resolutions=(1.0,))
    assert all(
        not any(n[0] == "CayTrong" for n in comm["member_set"])
        or not any(n[0] == "SauBenh" for n in comm["member_set"])
        for comm in communities
    )

    calls = []

    class Port:
        def extract_raw(self, *args, **kwargs):
            calls.append((args, kwargs))
            raise AssertionError("answer synthesis must not run for an ungrounded hybrid query")

    rag = WikiCropGraphRAG(local_index=SimpleNamespace(manifest={"embedding_backend": "hash"}), transport=Port())
    rag.retrieve = lambda *args, **kwargs: {
        "mode_used": "hybrid",
        "communities": [{"community_key": "c1", "score": 0.1}],
        "entities": [], "facts": [], "text_units": [], "relationships": [],
    }
    answer = rag.answer("Giá vàng hôm nay?", mode="hybrid")
    assert answer["refused"] is True
    assert calls == []


def test_readiness_ood_safe_refusal_concept_anchor_vitamin_c_and_embeddings(tmp_path: Path):
    from wikicrop_kg.graph.community_builder import build_and_attach_communities
    from wikicrop_kg.graph.embeddings import deterministic_local_embedding
    from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex, _content_tokens, export_graphrag_index
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
    from wikicrop_kg.graph.neo4j_loader import assemble_graph_bundle

    # 1) "đ" được bỏ dấu chuẩn khi băm embedding (không dính chuỗi "??")
    assert deterministic_local_embedding("được") == [0.0] * 384
    assert "c" in _content_tokens("Hàm lượng vitamin C")

    pages_meta = [
        {"page_id": 2, "title": "Bưởi", "page_type": "taxon_or_crop", "wiki_approval_status": "approved_current", "infobox_type": "InfoPlant1", "infobox": {"Bo": "Sapindales", "Ho": "Rutaceae", "Chi": "Citrus", "TenLoai": "Citrus maxima"}, "categories": [], "resolved_links": [], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": None, "page_hash": "h2"},
        {"page_id": 20, "title": "Bưởi Luận Văn", "page_type": "taxon_or_crop", "wiki_approval_status": "approved_current", "infobox_type": "InfoCropPlant", "infobox": {"Bo": "Sapindales", "Ho": "Rutaceae", "Chi": "Citrus", "TenLoai": "Citrus maxima"}, "categories": [], "resolved_links": ["Bưởi"], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": None, "page_hash": "h20"},
    ]
    text_units = [
        {"unit_id": "u:2:0000", "page_id": 2, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "TP", "clean_text": "Quả bưởi giàu vitamin C (50 mg/100g) và có nhện vàng gây hại. Khoảng cách trồng 6 m.", "char_start": 0, "char_end": 80, "span_hash": "s2"},
        {"unit_id": "u:20:0000", "page_id": 20, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "XX", "clean_text": "Bưởi Luận Văn có xuất xứ từ Thanh Hóa. Gồm bưởi Lông Cổ cò.", "char_start": 0, "char_end": 60, "span_hash": "s20"},
    ]
    extracted = [
        {
            "block_id": "blk:2:000",
            "page_id": 2,
            "result": {
                "block_id": "blk:2:000",
                "page_id": 2,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "e_buoi", "sub_label": "CayTrong", "ten": "Bưởi", "evidence": [{"chunk_id": "u:2:0000", "quote": "Quả bưởi"}]},
                    {"local_id": "e_qua", "sub_label": "BoPhanCay", "ten": "Quả bưởi", "evidence": [{"chunk_id": "u:2:0000", "quote": "Quả bưởi"}]},
                    {"local_id": "e_nhen", "sub_label": "SauBenh", "ten": "Nhện vàng", "evidence": [{"chunk_id": "u:2:0000", "quote": "nhện vàng"}]},
                    {"local_id": "e_giong", "sub_label": "GiongCay", "ten": "Bưởi Lông Cổ cò", "evidence": [{"chunk_id": "u:20:0000", "quote": "bưởi Lông Cổ cò"}]},
                    {"local_id": "e_lv", "sub_label": "GiongCay", "ten": "Bưởi Luận Văn", "evidence": [{"chunk_id": "u:20:0000", "quote": "Bưởi Luận Văn"}]},
                    {"local_id": "e_loc", "sub_label": "DiaDanh", "ten": "Thanh Hóa", "evidence": [{"chunk_id": "u:20:0000", "quote": "Thanh Hóa"}]},
                ],
                "trait_observations": [
                    {"local_id": "o_vitc", "subject_local_id": "e_qua", "trait_name": "Hàm lượng vitamin C", "trait_category": "biochemical_nutritional", "raw_value": "50", "unit_raw": "mg/100g", "evidence": [{"chunk_id": "u:2:0000", "quote": "vitamin C (50 mg/100g)"}]},
                    {"local_id": "o_kc", "subject_local_id": "e_buoi", "trait_name": "Khoảng cách trồng", "trait_category": "agronomic_morphology", "raw_value": "6", "unit_raw": "m", "evidence": [{"chunk_id": "u:2:0000", "quote": "Khoảng cách trồng 6 m"}]},
                ],
                "direct_relations": [
                    {"local_id": "dr1", "source_local_id": "e_lv", "rel_type": "CO_XUAT_XU_TU", "target_local_id": "e_loc", "evidence": [{"chunk_id": "u:20:0000", "quote": "Bưởi Luận Văn có xuất xứ từ Thanh Hóa"}]},
                ],
                "coverage": [
                    {"chunk_id": "u:2:0000", "status": "COVERED", "extracted_ids": ["e_buoi", "e_qua", "e_nhen", "o_vitc", "o_kc"]},
                    {"chunk_id": "u:20:0000", "status": "COVERED", "extracted_ids": ["e_giong", "e_lv", "e_loc", "dr1"]},
                ],
            },
        }
    ]
    bundle = assemble_graph_bundle(pages_meta, text_units, extracted)
    build_and_attach_communities(bundle, use_ai_summary=False)
    idx_dir = tmp_path / "idx_ood"
    export_graphrag_index(bundle, idx_dir, embedding_backend="hash", embedding_dim=384)
    idx = LocalGraphRAGIndex(idx_dir)

    class FailIfCalledPort:
        def extract_raw(self, *args, **kwargs):
            raise AssertionError("OOD query must be refused without calling LLM")

    rag = WikiCropGraphRAG(local_index=idx, transport=FailIfCalledPort())
    ood_queries = [
        "Giá vàng hôm nay?",
        "Giá cổ phiếu Vingroup hôm nay bao nhiêu?",
        "Cách viết vòng lặp for trong Python?",
        "Cách nấu phở bò ngon?",
        "Bóng đá World Cup có bao nhiêu đội?",
    ]
    for q in ood_queries:
        for mode in ("local", "hybrid", "global"):
            res = rag.answer(q, mode=mode)
            assert res["refused"] is True, f"OOD not refused: {q} ({mode})"

    # 2) Concept 1-hop + token "vitamin C" + rel CO_XUAT_XU_TU
    ret_vitc = rag.retrieve("Hàm lượng vitamin C trong quả bưởi là bao nhiêu?", mode="local")
    assert ret_vitc["facts"][0]["fact_id"] == "obs:blk:2:000:o_vitc"

    ret_xx = rag.retrieve("Bưởi Luận Văn xuất xứ ở đâu?", mode="local")
    assert any(r["rel_type"] == "CO_XUAT_XU_TU" for r in ret_xx["relationships"][:5])


def test_stage6_v52_community_facts_nonzero_passage_embedding_and_index_quotes(tmp_path: Path):
    import json

    from wikicrop_kg.graph.community_builder import build_and_attach_communities, detect_graph_communities
    from wikicrop_kg.graph.embeddings import build_passage_embedder, deterministic_local_embedding
    from wikicrop_kg.graph.graphrag_index import export_graphrag_index
    from wikicrop_kg.graph.neo4j_loader import GraphBundle

    # 1) Query default vẫn trả [0.0]*dim với stopword, còn passage embedder bảo đảm norm > 0
    assert deterministic_local_embedding("và của trong", 64) == [0.0] * 64
    pass_fn, _backend, _dim = build_passage_embedder("hash", dim=64)
    pass_vecs = pass_fn(["và của trong", "...", ""])
    assert all(sum(x * x for x in v) > 0.9 for v in pass_vecs)

    # 2) community_builder điền sample_facts khi N-ary facts nối giữa >= 2 domain nodes (v[0] in fact_labels)
    bundle = GraphBundle(
        pages=[{"page_id": 62, "title": "Lúa"}],
        text_units=[{"unit_id": "u:62:0000", "page_id": 62, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "KT", "clean_text": "Lúa đạt năng suất 7 tấn/ha.", "embedding": pass_vecs[0]}],
        crops=[
            {"crop_key": "crop:lua:oryza_sativa", "ten": "Lúa"},
            {"crop_key": "crop:ngo:zea_mays", "ten": "Ngô"},
        ],
        concepts=[{"sub_label": "TinhTrang", "concept_key": "trait:nang_suat", "ten": "Năng suất"}],
        observations=[{"fact_id": "obs:blk:62:000:o1", "trait_name": "Năng suất", "raw_value": "7", "unit_raw": "tấn/ha"}],
        edges=[
            {"src_label": "CayTrong", "src_key": "crop:lua:oryza_sativa", "rel_type": "CO_QUAN_SAT", "dst_label": "QuanSatTinhTrang", "dst_key": "obs:blk:62:000:o1", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:ngo:zea_mays", "rel_type": "CO_QUAN_SAT", "dst_label": "QuanSatTinhTrang", "dst_key": "obs:blk:62:000:o1", "props": {}},
            {"src_label": "QuanSatTinhTrang", "src_key": "obs:blk:62:000:o1", "rel_type": "DO_TINH_TRANG", "dst_label": "TinhTrang", "dst_key": "trait:nang_suat", "props": {}},
            {"src_label": "QuanSatTinhTrang", "src_key": "obs:blk:62:000:o1", "rel_type": "CHUNG_MINH_BOI", "dst_label": "DoanVanBan", "dst_key": "u:62:0000", "props": {"quote": "năng suất 7 tấn/ha", "evidence_quotes": ["năng suất 7 tấn/ha", "Lúa đạt năng suất 7 tấn/ha", "năng suất 7 tấn/ha"]}},
            {"src_label": "CayTrong", "src_key": "crop:lua:oryza_sativa", "rel_type": "XEN_CANH_VOI", "dst_label": "CayTrong", "dst_key": "crop:ngo:zea_mays", "props": {}},
        ],
    )
    raw_comms = detect_graph_communities(bundle)
    assert raw_comms and any(len(c.get("sample_facts") or []) > 0 for c in raw_comms)
    build_and_attach_communities(bundle, use_ai_summary=False)
    assert bundle.communities, "Expected >= 1 community"

    out_dir = tmp_path / "idx_v52"
    export_graphrag_index(bundle, out_dir, embedding_backend="hash", embedding_dim=64)
    facts_rows = [json.loads(line) for line in (out_dir / "facts.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    rels_rows = [json.loads(line) for line in (out_dir / "relationships.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(facts_rows[0]["evidence"]) == 2
    assert any(r["rel_type"] == "XEN_CANH_VOI" for r in rels_rows)


def test_w4_build_query_embedder_preserves_model_case(monkeypatch):
    from wikicrop_kg.graph import embeddings as emb_mod

    seen_models: list[str] = []

    class FakeEmbedder:
        def __init__(self, model_name: str, local_files_only: bool = False):
            seen_models.append(model_name)

        def embed_query(self, q: str) -> list[float]:
            return [1.0, 0.0]

    monkeypatch.setattr(emb_mod, "LocalTransformersEmbedder", FakeEmbedder)
    fn, backend_used = emb_mod.build_query_embedder("transformers:BAAI/bge-m3")
    assert seen_models == ["BAAI/bge-m3"]
    assert backend_used == "transformers:BAAI/bge-m3"
    assert fn("lúa") == [1.0, 0.0]


def test_w4_community_enrichment_12_concepts_direct_rels_and_taxonomy_only(tmp_path: Path):
    from wikicrop_kg.graph.community_builder import build_and_attach_communities, detect_graph_communities
    from wikicrop_kg.graph.neo4j_loader import GraphBundle

    bundle = GraphBundle(
        crops=[
            {"crop_key": "crop:lua", "ten": "Lúa"},
            {"crop_key": "crop:ngo", "ten": "Ngô"},
            {"crop_key": "crop:khoai", "ten": "Khoai"},
            {"crop_key": "crop:san", "ten": "Sắn"},
        ],
        varieties=[
            {"variety_key": "var:khoai_nhat", "ten": "Khoai Nhật"},
        ],
        taxa=[
            {"taxon_key": "taxon:convolvulaceae", "ten": "Convolvulaceae"},
        ],
        concepts=[
            {"sub_label": "DiaDanh", "concept_key": "loc:dbscl", "ten": "Đồng bằng sông Cửu Long"},
            {"sub_label": "DieuKienMoiTruong", "concept_key": "cond:dat_phu_sa", "ten": "Đất phù sa"},
            {"sub_label": "CongDung", "concept_key": "use:luong_thuc", "ten": "Lương thực"},
            {"sub_label": "TinhTrang", "concept_key": "trait:chieu_cao", "ten": "Chiều cao cây"},
            {"sub_label": "GiaiDoanSinhTruong", "concept_key": "stage:de_nhanh", "ten": "Đẻ nhánh"},
            {"sub_label": "BoPhanCay", "concept_key": "part:la", "ten": "Lá"},
            {"sub_label": "TrieuChung", "concept_key": "sym:vang_la", "ten": "Vàng lá"},
        ],
        edges=[
            {"src_label": "CayTrong", "src_key": "crop:lua", "rel_type": "XEN_CANH_VOI", "dst_label": "CayTrong", "dst_key": "crop:ngo", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:lua", "rel_type": "THICH_NGHI_TAI", "dst_label": "DiaDanh", "dst_key": "loc:dbscl", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:lua", "rel_type": "THICH_HOP_VOI", "dst_label": "DieuKienMoiTruong", "dst_key": "cond:dat_phu_sa", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:lua", "rel_type": "DUNG_DE", "dst_label": "CongDung", "dst_key": "use:luong_thuc", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:lua", "rel_type": "CO_TRIEU_CHUNG", "dst_label": "TrieuChung", "dst_key": "sym:vang_la", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:ngo", "rel_type": "CO_NGUON_GOC_TU", "dst_label": "DiaDanh", "dst_key": "loc:dbscl", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:khoai", "rel_type": "BAO_GOM", "dst_label": "GiongCay", "dst_key": "var:khoai_nhat", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:khoai", "rel_type": "THUOC_PHAN_LOAI", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:convolvulaceae", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:san", "rel_type": "THUOC_PHAN_LOAI", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:convolvulaceae", "props": {}},
        ],
    )
    raw = detect_graph_communities(bundle, resolutions=(1.0,))
    rich_comms = [c for c in raw if "Lúa" in c["crops"]]
    tax_comms = [c for c in raw if "Khoai" in c["crops"]]
    assert rich_comms and not rich_comms[0]["taxonomy_only"]
    assert any("XEN_CANH_VOI" in sf for sf in rich_comms[0]["sample_facts"])
    assert "Đồng bằng sông Cửu Long" in rich_comms[0]["locations"]
    assert "Đất phù sa" in rich_comms[0]["conditions"]
    assert "Lương thực" in rich_comms[0]["uses"]
    assert "Vàng lá" in rich_comms[0]["concepts_by_label"].get("TrieuChung", [])

    assert tax_comms and tax_comms[0]["taxonomy_only"] is True

    class FailOnTaxonomyCanon:
        def __init__(self) -> None:
            self.called_keys: list[str] = []

        def _call_cached(self, task_name, payload, system_prompt, schema_cls):
            from wikicrop_kg.graph.community_builder import CommunityAuditResult, CommunityReport

            if task_name == "community_summary":
                self.called_keys.append(payload["community_key"])
                return CommunityReport(tieu_de="AI", tom_tat="AI summary"), False
            return CommunityAuditResult(verdict="PASS"), False

        def close(self) -> None:
            pass

    canon = FailOnTaxonomyCanon()
    rows = build_and_attach_communities(bundle, canonicalizer=canon, use_ai_summary=True)
    tax_rows = [r for r in rows if r["taxonomy_only"]]
    rich_rows = [r for r in rows if not r["taxonomy_only"]]
    assert tax_rows and all(r["do_quan_trong"] == 0.5 for r in tax_rows)
    assert all(r["community_key"] not in canon.called_keys for r in tax_rows)
    assert rich_rows and any("Địa danh:" in r["tom_tat"] or "Điều kiện" in r["tom_tat"] or "AI summary" in r["tom_tat"] for r in rich_rows)


def test_w4_index_tranh_vat_tu_negation_ocr_filter_numeric_and_comparison(tmp_path: Path):
    from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex, _content_tokens, export_graphrag_index
    from wikicrop_kg.graph.neo4j_loader import GraphBundle

    # "không" được giữ lại trong _content_tokens
    assert "không" in _content_tokens("không phun thuốc này")

    bundle = GraphBundle(
        pages=[{"page_id": 1, "title": "Lúa"}],
        text_units=[
            {"unit_id": "u:1:0000", "page_id": 1, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "KT", "clean_text": "Lúa A năng suất 8.5 tấn/ha. Lúa B năng suất 5 tấn/ha. Tránh dùng Urê liều cao. Bưởi không nên bón vôi.", "embedding": [0.1] * 32},
        ],
        crops=[{"crop_key": "crop:lua", "ten": "Lúa"}],
        varieties=[
            {"variety_key": "var:lua_a", "ten": "Lúa A"},
            {"variety_key": "var:lua_b", "ten": "Lúa B"},
        ],
        concepts=[
            {"sub_label": "TinhTrang", "concept_key": "trait:ns", "ten": "Năng suất"},
            {"sub_label": "SanPhamVatTu", "concept_key": "mat:ure", "ten": "Urê"},
        ],
        observations=[
            {"fact_id": "obs:a1", "gia_tri_min": 8500.0, "gia_tri_max": 8500.0, "canonical_unit": "kg/ha", "raw_value": "8500", "unit_raw": "kg/ha", "unit_conversion_status": "canonical", "ocr_temp_suspect": False},
            {"fact_id": "obs:b1", "gia_tri_min": 5.0, "gia_tri_max": 5.0, "canonical_unit": "tấn/ha", "raw_value": "5", "unit_raw": "tấn/ha", "unit_conversion_status": "canonical", "ocr_temp_suspect": False},
            {"fact_id": "obs:ocr", "gia_tri_min": 99.0, "gia_tri_max": 99.0, "canonical_unit": "tấn/ha", "raw_value": "99", "unit_raw": "tấn/ha", "unit_conversion_status": "canonical", "ocr_temp_suspect": True},
            *[
                {"fact_id": f"obs:a_extra_{i}", "gia_tri_min": 8.0, "gia_tri_max": 8.0, "canonical_unit": "tấn/ha", "raw_value": "8", "unit_raw": "tấn/ha", "unit_conversion_status": "canonical", "ocr_temp_suspect": False}
                for i in range(25)
            ],
        ],
        cultivation_steps=[
            {"fact_id": "step:avoid", "phase": "Bón phân", "step_order": 1, "summary": "Không bón thúc muộn bằng Urê", "ocr_temp_suspect": False},
        ],
        edges=[
            {"src_label": "GiongCay", "src_key": "var:lua_a", "rel_type": "CO_QUAN_SAT", "dst_label": "QuanSatTinhTrang", "dst_key": "obs:a1", "props": {}},
            {"src_label": "QuanSatTinhTrang", "src_key": "obs:a1", "rel_type": "DO_TINH_TRANG", "dst_label": "TinhTrang", "dst_key": "trait:ns", "props": {}},
            {"src_label": "QuanSatTinhTrang", "src_key": "obs:a1", "rel_type": "CHUNG_MINH_BOI", "dst_label": "DoanVanBan", "dst_key": "u:1:0000", "props": {"quote": "Lúa A năng suất 8.5 tấn/ha"}},
            {"src_label": "GiongCay", "src_key": "var:lua_b", "rel_type": "CO_QUAN_SAT", "dst_label": "QuanSatTinhTrang", "dst_key": "obs:b1", "props": {}},
            {"src_label": "QuanSatTinhTrang", "src_key": "obs:b1", "rel_type": "DO_TINH_TRANG", "dst_label": "TinhTrang", "dst_key": "trait:ns", "props": {}},
            {"src_label": "QuanSatTinhTrang", "src_key": "obs:b1", "rel_type": "CHUNG_MINH_BOI", "dst_label": "DoanVanBan", "dst_key": "u:1:0000", "props": {"quote": "Lúa B năng suất 5 tấn/ha"}},
            {"src_label": "GiongCay", "src_key": "var:lua_a", "rel_type": "CO_QUAN_SAT", "dst_label": "QuanSatTinhTrang", "dst_key": "obs:ocr", "props": {}},
            {"src_label": "QuanSatTinhTrang", "src_key": "obs:ocr", "rel_type": "DO_TINH_TRANG", "dst_label": "TinhTrang", "dst_key": "trait:ns", "props": {}},
            *[
                {"src_label": "GiongCay", "src_key": "var:lua_a", "rel_type": "CO_QUAN_SAT", "dst_label": "QuanSatTinhTrang", "dst_key": f"obs:a_extra_{i}", "props": {}}
                for i in range(25)
            ],
            *[
                {"src_label": "QuanSatTinhTrang", "src_key": f"obs:a_extra_{i}", "rel_type": "DO_TINH_TRANG", "dst_label": "TinhTrang", "dst_key": "trait:ns", "props": {}}
                for i in range(25)
            ],
            {"src_label": "CayTrong", "src_key": "crop:lua", "rel_type": "CO_BUOC_CANH_TAC", "dst_label": "BuocCanhTac", "dst_key": "step:avoid", "props": {}},
            {"src_label": "BuocCanhTac", "src_key": "step:avoid", "rel_type": "TRANH_VAT_TU", "dst_label": "SanPhamVatTu", "dst_key": "mat:ure", "props": {}},
        ],
    )
    idx_dir = tmp_path / "idx_w4"
    export_graphrag_index(bundle, idx_dir, embedding_backend="hash", embedding_dim=32)
    idx = LocalGraphRAGIndex(idx_dir)

    # TRANH_VAT_TU -> avoid_materials + concept_keys
    step_fact = next(f for f in idx.facts if f["fact_id"] == "step:avoid")
    assert step_fact["avoid_materials"] == ["Urê"]
    assert "mat:ure" in step_fact["concept_keys"]

    # Lọc bỏ ocr_temp_suspect và lọc ngưỡng số học quy đổi đơn vị (> 7 tấn/ha gồm 8500 kg/ha, loại 5 tấn/ha & 99 ocr_temp_suspect)
    res_num = idx.search_local("Giống Lúa A và Lúa B nào có năng suất > 7 tấn/ha?", [0.1] * 32)
    num_fids = {f["fact_id"] for f in res_num["facts"]}
    assert "obs:a1" in num_fids
    assert "obs:b1" not in num_fids
    assert "obs:ocr" not in num_fids

    # Cân bằng slot so sánh giữa Lúa A (26 facts) và Lúa B (1 fact)
    res_cmp = idx.search_local("So sánh năng suất của Lúa A và Lúa B?", [0.1] * 32)
    cmp_subjects = {f["subject_name"] for f in res_cmp["facts"]}
    assert "Lúa A" in cmp_subjects and "Lúa B" in cmp_subjects


def test_w4_neo4j_5_fixes_post_synthesis_verifier_and_routing(tmp_path: Path):
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG, classify_query_mode

    # 1) Routing Global vs Hybrid
    assert classify_query_mode("Tổng quan xu hướng sâu bệnh phổ biến nhất trên các nhóm cây?") == "global"
    assert classify_query_mode("Tổng quan năng suất Lúa ST25?") == "hybrid"

    # 2) Neo4j backend 5 fixes + Safe Refusal + Post-Synthesis Verifier
    executed_queries: list[tuple[str, dict]] = []

    class FakeSingle:
        def __init__(self, row):
            self._row = row

        def single(self):
            return self._row

        def data(self):
            return [self._row] if self._row else []

    class FakeResult:
        def __init__(self, rows):
            self._rows = rows

        def data(self):
            return self._rows

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, query, **params):
            executed_queries.append((query, params))
            if "PhienChay" in query:
                assert "ORDER BY coalesce(r.loaded_at, 0) DESC" in query
                return FakeSingle({"b": "hash", "m": "hash", "d": 384})
            if "wikicrop_vietnamese_ft" in query:
                # Stopwords ("của", "không" kept, "là")
                assert "của" not in params["search_text"].split()
                if "vàng" in params["search_text"]:
                    # Giả lập BM25 score cao (>= 2.0) nhưng thực thể hoàn toàn không khớp token
                    return FakeResult([{"nhan": ["CayTrong"], "entity_key": "crop:lua", "ten_chinh": "Lúa", "cach_goi": None, "match_score": 3.5}])
                return FakeResult([{"nhan": ["CayTrong"], "entity_key": "crop:man_myrt", "ten_chinh": "Mận", "cach_goi": None, "match_score": 2.8}])
            if "doan_van_embedding_index" in query:
                return FakeResult([{"chunk_id": "u:10:0000", "score": 0.9, "trang_nguon": "Mận", "noi_dung": "Mận không nên bón thừa đạm.", "du_kien_lien_ket": []}])
            if "HuongDanDacTri" in query:
                if params.get("entity_keys") == ["crop:lua"]:
                    return FakeResult([])
                assert params.get("entity_keys") == ["crop:man_myrt"]
                return FakeResult([{"fact_id": "pest:man1", "fact_type": "HuongDanDacTri", "subject_key": "crop:man_myrt", "subject_name": "Mận", "target_pests": ["Ruồi đục quả"], "materials": ["Vizubon-D"], "evidence": [{"unit_id": "u:10:0000", "page_title": "Mận", "quote": "Ruồi đục quả"}]}])
            if "BuocCanhTac" in query:
                assert "TRANH_VAT_TU" in query
                if params.get("entity_keys") == ["crop:lua"]:
                    return FakeResult([])
                return FakeResult([{"fact_id": "step:man1", "fact_type": "BuocCanhTac", "subject_key": "crop:man_myrt", "subject_name": "Mận", "summary": "Không bón thừa đạm", "avoid_materials": ["Đạm Urê"], "evidence": [{"unit_id": "u:10:0000", "page_title": "Mận", "quote": "Mận không nên bón thừa đạm"}]}])
            if "QuanSatTinhTrang" in query:
                assert "coalesce(q.ocr_temp_suspect, false) = false" in query
                return FakeResult([])
            if "THUOC_PHAN_LOAI" not in query and "CHUA_HOAT_CHAT" not in query and "src_labels" in query:
                assert "UNION" in query and "b.ten IS NOT NULL" in query and "taxon_key" in query
                return FakeResult([{"src_labels": ["CayTrong"], "src_key": "crop:man_myrt", "src_name": "Mận", "rel_type": "THICH_NGHI_TAI", "dst_labels": ["DiaDanh"], "dst_key": "loc:nam_bo", "dst_name": "Nam Bộ", "props": {}}])
            if "cong_dong_embedding_index" in query:
                return FakeResult([{"community_key": "comm:0", "level": 1, "tieu_de": "Mận", "tom_tat": "Cây ăn trái", "target_entities": None, "thuc_the_dai_dien": ["Mận"], "score": 0.7}])
            return FakeResult([])

    class FakeDriver:
        def session(self, database=None):
            return FakeSession()

    class HallucinatingPort:
        def extract_raw(self, prompt, system_prompt, schema, **kwargs):
            return json.dumps({
                "mode_used": "local",
                "answer": "Mận trị ruồi đục quả.",
                "citations": [{"source_id": "fabricated:999", "page_title": "Fake", "quote": "Fake"}],
                "communities_used": [],
                "entities_used": ["Mận"],
                "refused": False,
            }), 10, 10, "mock"

    rag = WikiCropGraphRAG(neo4j_driver=FakeDriver(), transport=HallucinatingPort())

    # Neo4j retrieval tách biệt entity_key, không bị đói HuongDanDacTri/BuocCanhTac, giữ avoid_materials
    ret = rag.retrieve("Mận không nên bón gì và thuốc trừ ruồi đục quả của Mận?", mode="local", top_k=5)
    fids = {f["fact_id"] for f in ret["facts"]}
    assert "pest:man1" in fids and "step:man1" in fids
    assert ret["relationships"][0]["src_key"] == "crop:man_myrt"

    # Post-Synthesis Grounding Verifier loại bỏ citation bịa và thay bằng nguồn thực từ retrieved
    ans = rag.answer("Mận không nên bón gì?", mode="local")
    assert ans["refused"] is False
    assert all(c["source_id"] != "fabricated:999" for c in ans["citations"])
    assert ans["citations"] and ans["citations"][0]["source_id"] in {"u:10:0000", "pest:man1", "step:man1", "crop:man_myrt"}

    # BM25 score >= 2.0 nhưng không overlap token thực -> phải từ chối an toàn
    ans_ood = rag.answer("Giá vàng hôm nay là bao nhiêu?", mode="hybrid")
    assert ans_ood["refused"] is True


def test_w4_quality_gates_excl_plantae_and_cli_schema_hash(tmp_path: Path, monkeypatch):
    import wikicrop_kg.cli as cli_mod
    from wikicrop_kg.graph.quality_gates import run_cypher_quality_gates

    queries_seen: list[str] = []

    class FakeSingle:
        def __init__(self, row):
            self._row = row

        def single(self):
            return self._row

    class FakeData:
        def __init__(self, rows):
            self._rows = rows

        def data(self):
            return self._rows

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, query, **params):
            queries_seen.append(query)
            if "COUNT {" in query or "ungrounded" in query or "TAO_BOI" in query or "generic_untargeted" in query:
                return FakeSingle({"c": 0})
            if "elementId(n) AS id" in query:
                return FakeData([
                    {"id": "p", "taxon_key": "taxon:plantae"},
                    {"id": "c1", "taxon_key": ""},
                    {"id": "c2", "taxon_key": ""},
                    {"id": "iso", "taxon_key": ""},
                ])
            if "MATCH (a)-[r]->(b)" in query:
                return FakeData([
                    {"u": "c1", "v": "p"},
                    {"u": "c1", "v": "c2"},
                ])
            return FakeSingle({"c": 0})

    class FakeDriver:
        def session(self, database=None):
            return FakeSession()

    rep = run_cypher_quality_gates(FakeDriver(), "neo4j")
    assert any("MATCH (a)-[r]->(b)" in q for q in queries_seen)
    assert rep["domain_isolated_nodes"] == 1
    assert rep["domain_isolated_nodes_excl_plantae"] == 1
    assert rep["domain_lcc_ratio"] == 0.75
    assert rep["domain_lcc_ratio_excl_plantae"] == round(2 / 3, 4)

    # CLI _current_schema_and_prompt_hashes trả về chuỗi ổn định
    sh, _ph = cli_mod._current_schema_and_prompt_hashes()
    assert isinstance(sh, str) and len(sh) >= 8


def test_w4_eval_thesis_benchmark_smoke(tmp_path: Path):
    import importlib.util

    from wikicrop_kg.graph.community_builder import build_and_attach_communities
    from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex, export_graphrag_index
    from wikicrop_kg.graph.neo4j_loader import assemble_graph_bundle

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "archive" / "eval_thesis_benchmark.py"
    spec = importlib.util.spec_from_file_location("eval_thesis_benchmark", script_path)
    assert spec is not None and spec.loader is not None
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    # 1) Extraction P/R/F1 smoke
    gold = [
        {
            "block_id": "b1",
            "result": {
                "entities": [{"local_id": "e1", "sub_label": "CayTrong", "ten": "Lúa"}],
                "trait_observations": [{"subject_local_id": "e1", "trait_name": "Năng suất", "raw_value": "7", "unit_raw": "tấn/ha"}],
            },
        }
    ]
    pred = [
        {
            "block_id": "b1",
            "result": {
                "entities": [{"local_id": "e1", "sub_label": "CayTrong", "ten": "Lúa"}],
                "trait_observations": [{"subject_local_id": "e1", "trait_name": "Năng suất", "raw_value": "7", "unit_raw": "tấn/ha"}],
            },
        }
    ]
    ext_res = bench.evaluate_extraction_prf1(gold, pred, n_bootstrap=50)
    assert ext_res["micro"]["f1"] == 1.0
    assert ext_res["record_f1_bootstrap_ci"]["mean"] == 1.0

    # 2) QA Ablation smoke across 4 modes
    pages_meta = [{"page_id": 62, "title": "Lúa", "page_type": "taxon_or_crop", "wiki_approval_status": "approved_current", "infobox_type": "InfoPlant1", "infobox": {"Bo": "Poales", "Ho": "Poaceae", "Chi": "Oryza", "Loai": "Oryza sativa"}, "categories": [], "resolved_links": [], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": None, "page_hash": "h62"}]
    text_units = [{"unit_id": "u:62:0000", "page_id": 62, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "NS", "clean_text": "Lúa đạt năng suất 7 tấn/ha.", "char_start": 0, "char_end": 26, "span_hash": "s62"}]
    extracted = [{"block_id": "blk:62:000", "page_id": 62, "result": {"block_id": "blk:62:000", "page_id": 62, "schema_version": "wikicrop-v5.1", "entities": [{"local_id": "e1", "sub_label": "CayTrong", "ten": "Lúa", "evidence": [{"chunk_id": "u:62:0000", "quote": "Lúa"}]}], "trait_observations": [{"local_id": "o1", "subject_local_id": "e1", "trait_name": "Năng suất", "raw_value": "7", "unit_raw": "tấn/ha", "evidence": [{"chunk_id": "u:62:0000", "quote": "năng suất 7 tấn/ha"}]}], "coverage": [{"chunk_id": "u:62:0000", "status": "COVERED", "extracted_ids": ["e1", "o1"]}]}}]
    bundle = assemble_graph_bundle(pages_meta, text_units, extracted)
    build_and_attach_communities(bundle, use_ai_summary=False)
    idx_dir = tmp_path / "bench_idx"
    export_graphrag_index(bundle, idx_dir, embedding_backend="hash", embedding_dim=64)
    idx = LocalGraphRAGIndex(idx_dir)

    qa_set = [
        {"id": "q1", "query": "Lúa năng suất bao nhiêu?", "is_ood": False, "expected_keywords": ["lúa", "7"]},
        {"id": "q2", "query": "Giá vàng hôm nay?", "is_ood": True},
    ]
    abl = bench.evaluate_qa_ablation(idx, qa_set, n_bootstrap=50)
    assert set(abl["ablation"]) == {"vector_only", "local", "hybrid", "global"}
    assert abl["ablation"]["local"]["safe_refusal"]["mean"] == 1.0
    assert abl["ablation"]["local"]["citation_valid_id_rate"]["mean"] == 1.0


def test_w4_local_2hop_substitution_and_taxonomy_expansion(tmp_path: Path):
    from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex, export_graphrag_index
    from wikicrop_kg.graph.neo4j_loader import GraphBundle

    bundle = GraphBundle(
        pages=[{"page_id": 1, "title": "Cây họ Cam"}],
        text_units=[{"unit_id": "u:1:0000", "page_id": 1, "order_index": 0, "chunk_kind": "prose", "heading_path": "GT", "clean_text": "Thuốc Beam 75WP và Kasai 21.2WP đều chứa hoạt chất Tricyclazole.", "embedding": [0.1] * 16}],
        crops=[{"crop_key": "crop:buoi", "ten": "Bưởi"}],
        taxa=[{"taxon_key": "taxon:rutaceae", "ten": "Rutaceae"}],
        concepts=[
            {"sub_label": "SanPhamVatTu", "concept_key": "mat:beam", "ten": "Beam 75WP"},
            {"sub_label": "SanPhamVatTu", "concept_key": "mat:kasai", "ten": "Kasai 21.2WP"},
            {"sub_label": "HoatChatDuongChat", "concept_key": "ai:tricyclazole", "ten": "Tricyclazole"},
        ],
        observations=[
            {"fact_id": "obs:buoi1", "trait_name": "Chiều cao", "raw_value": "4", "unit_raw": "m"},
        ],
        pesticide_guidances=[
            {"fact_id": "pest:kasai1", "dosage_text": "0.5 kg/ha", "generic_untargeted": False},
        ],
        edges=[
            {"src_label": "SanPhamVatTu", "src_key": "mat:beam", "rel_type": "CHUA_HOAT_CHAT", "dst_label": "HoatChatDuongChat", "dst_key": "ai:tricyclazole", "props": {}},
            {"src_label": "SanPhamVatTu", "src_key": "mat:kasai", "rel_type": "CHUA_HOAT_CHAT", "dst_label": "HoatChatDuongChat", "dst_key": "ai:tricyclazole", "props": {}},
            {"src_label": "HuongDanDacTri", "src_key": "pest:kasai1", "rel_type": "SU_DUNG_VAT_TU", "dst_label": "SanPhamVatTu", "dst_key": "mat:kasai", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:buoi", "rel_type": "THUOC_PHAN_LOAI", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:rutaceae", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:buoi", "rel_type": "CO_QUAN_SAT", "dst_label": "QuanSatTinhTrang", "dst_key": "obs:buoi1", "props": {}},
        ],
    )
    idx_dir = tmp_path / "idx_2hop"
    export_graphrag_index(bundle, idx_dir, embedding_backend="hash", embedding_dim=16)
    idx = LocalGraphRAGIndex(idx_dir)

    res_sub = idx.search_local("Thuốc nào thay thế cho Beam 75WP?", [0.1] * 16)
    assert any(r["src_key"] == "mat:kasai" and r["rel_type"] == "CHUA_HOAT_CHAT" for r in res_sub["relationships"])
    assert any(f["fact_id"] == "pest:kasai1" for f in res_sub["facts"])

    res_tax = idx.search_local("Cây họ Rutaceae có đặc điểm gì?", [0.1] * 16)
    assert any(f["fact_id"] == "obs:buoi1" for f in res_tax["facts"])


def test_graphrag_precision_filters_acronyms_compounds_subspans_avoid_and_global_quotes(tmp_path: Path):
    import importlib.util

    from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex, export_graphrag_index
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
    from wikicrop_kg.graph.neo4j_loader import GraphBundle

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "archive" / "eval_thesis_benchmark.py"
    spec = importlib.util.spec_from_file_location("eval_thesis_benchmark", script_path)
    assert spec is not None and spec.loader is not None
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    OfflineEvidenceSynthesizer = bench.OfflineEvidenceSynthesizer
    evaluate_qa_ablation = bench.evaluate_qa_ablation

    bundle = GraphBundle(
        pages=[{"page_id": 1, "title": "Khoai tây"}, {"page_id": 2, "title": "Mận Tam Hoa"}, {"page_id": 3, "title": "Điều"}],
        text_units=[
            {"unit_id": "u:1:0000", "page_id": 1, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "Phân bón", "clean_text": "Khoai tây KT1 tránh bón phân chuồng tươi.", "embedding": [0.2] * 16},
            {"unit_id": "u:2:0000", "page_id": 2, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "Đặc điểm", "clean_text": "Mận Tam Hoa quả ngọt; Lúa ST25 năng suất 7 tấn/ha.", "embedding": [0.2] * 16},
            {"unit_id": "u:3:0000", "page_id": 3, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "Đặc điểm", "clean_text": "Điều sinh trưởng mạnh.", "embedding": [0.2 if i % 2 == 0 else -0.2 for i in range(16)]},
        ],
        crops=[
            {"crop_key": "crop:khoai_tay", "ten": "Khoai tây", "cach_goi": [], "mo_ta": ""},
            {"crop_key": "crop:dieu", "ten": "Điều", "cach_goi": [], "mo_ta": ""},
        ],
        varieties=[
            {"variety_key": "variety:khoai_tay:kt1", "ten": "Khoai tây KT1", "cach_goi": [], "mo_ta": "", "plantdb_id": ""},
            {"variety_key": "variety:man:tam_hoa", "ten": "Mận Tam Hoa", "cach_goi": [], "mo_ta": "", "plantdb_id": ""},
            {"variety_key": "variety:lua:st25", "ten": "Lúa ST25", "cach_goi": [], "mo_ta": "", "plantdb_id": ""},
        ],
        concepts=[
            {"concept_key": "mat:em", "sub_label": "SanPhamVatTu", "ten": "EM", "cach_goi": [], "mo_ta": "", "properties": {}},
            {"concept_key": "part:hoa", "sub_label": "BoPhanCay", "ten": "Hoa", "cach_goi": [], "mo_ta": "", "properties": {}},
            {"concept_key": "loc:phap", "sub_label": "DiaDanh", "ten": "Pháp", "cach_goi": [], "mo_ta": "", "properties": {}},
            {"concept_key": "trait:ns", "sub_label": "TinhTrang", "ten": "Năng suất", "cach_goi": [], "mo_ta": "", "properties": {}},
            {"concept_key": "trait:tgst", "sub_label": "TinhTrang", "ten": "Thời gian sinh trưởng", "cach_goi": [], "mo_ta": "", "properties": {}},
            {"concept_key": "mat:phan_tuoi", "sub_label": "SanPhamVatTu", "ten": "phân chuồng tươi", "cach_goi": [], "mo_ta": "", "properties": {}},
        ],
        observations=[
            {"fact_id": "obs:st25:t1", "trait_name": "Thời gian sinh trưởng", "raw_value": "105 ngày", "unit_raw": "ngày", "canonical_unit": "ngày", "gia_tri_min": 105.0, "gia_tri_max": 105.0, "unit_conversion_status": "canonical"},
            {"fact_id": "obs:st25:t2", "trait_name": "Thời gian sinh trưởng", "raw_value": "102 ngày", "unit_raw": "ngày", "canonical_unit": "ngày", "gia_tri_min": 102.0, "gia_tri_max": 102.0, "unit_conversion_status": "canonical"},
            {"fact_id": "obs:st25:t3", "trait_name": "Thời gian sinh trưởng", "raw_value": "95 ngày", "unit_raw": "ngày", "canonical_unit": "ngày", "gia_tri_min": 95.0, "gia_tri_max": 95.0, "unit_conversion_status": "canonical"},
            {"fact_id": "obs:st25:ns", "trait_name": "Năng suất", "raw_value": "7", "unit_raw": "tấn/ha", "canonical_unit": "tấn/ha", "gia_tri_min": 7.0, "gia_tri_max": 7.0, "unit_conversion_status": "canonical"},
            {"fact_id": "obs:dieu:hoa", "trait_name": "Đặc điểm hoa", "raw_value": "nhỏ", "unit_raw": "", "canonical_unit": "", "unit_conversion_status": "non_numeric"},
        ],
        cultivation_steps=[
            {"fact_id": "step:kt1:avoid", "phase": "bon_phan", "step_order": 1, "summary": "Tránh bón phân chuồng tươi vì dễ gây bệnh.", "ocr_temp_suspect": False},
        ],
        communities=[
            {"community_key": "comm:L1:000", "level": 1, "tieu_de": "Cộng đồng Lúa", "tom_tat": "Tóm tắt riêng cho Lúa ST25.", "member_count": 5, "do_quan_trong": 8.0, "embedding": [0.2] * 16},
            {"community_key": "comm:L1:001", "level": 1, "tieu_de": "Cộng đồng Khoai tây", "tom_tat": "Tóm tắt riêng cho Khoai tây KT1.", "member_count": 4, "do_quan_trong": 7.0, "embedding": [0.2] * 16},
            {"community_key": "comm:L1:002", "level": 1, "tieu_de": "Cộng đồng Mận", "tom_tat": "Tóm tắt riêng cho Mận Tam Hoa.", "member_count": 3, "do_quan_trong": 6.0, "embedding": [0.2] * 16},
            {"community_key": "comm:L1:003", "level": 1, "tieu_de": "Cộng đồng Điều", "tom_tat": "Tóm tắt riêng cho Điều.", "member_count": 2, "do_quan_trong": 5.0, "embedding": [0.2] * 16},
            {"community_key": "comm:L1:004", "level": 1, "tieu_de": "Cộng đồng Bưởi", "tom_tat": "Tóm tắt riêng cho Bưởi.", "member_count": 2, "do_quan_trong": 4.0, "embedding": [0.2] * 16},
        ],
        edges=[
            {"src_label": "CayTrong", "src_key": "crop:khoai_tay", "rel_type": "BAO_GOM", "dst_label": "GiongCay", "dst_key": "variety:khoai_tay:kt1", "props": {}},
            {"src_label": "GiongCay", "src_key": "variety:khoai_tay:kt1", "rel_type": "CO_BUOC_CANH_TAC", "dst_label": "BuocCanhTac", "dst_key": "step:kt1:avoid", "props": {}},
            {"src_label": "BuocCanhTac", "src_key": "step:kt1:avoid", "rel_type": "TRANH_VAT_TU", "dst_label": "SanPhamVatTu", "dst_key": "mat:phan_tuoi", "props": {}},
            {"src_label": "BuocCanhTac", "src_key": "step:kt1:avoid", "rel_type": "CHUNG_MINH_BOI", "dst_label": "DoanVanBan", "dst_key": "u:1:0000", "props": {"quote": "Khoai tây KT1 tránh bón phân chuồng tươi."}},
            {"src_label": "GiongCay", "src_key": "variety:lua:st25", "rel_type": "CO_QUAN_SAT", "dst_label": "QuanSatTinhTrang", "dst_key": "obs:st25:t1", "props": {}},
            {"src_label": "GiongCay", "src_key": "variety:lua:st25", "rel_type": "CO_QUAN_SAT", "dst_label": "QuanSatTinhTrang", "dst_key": "obs:st25:t2", "props": {}},
            {"src_label": "GiongCay", "src_key": "variety:lua:st25", "rel_type": "CO_QUAN_SAT", "dst_label": "QuanSatTinhTrang", "dst_key": "obs:st25:t3", "props": {}},
            {"src_label": "GiongCay", "src_key": "variety:lua:st25", "rel_type": "CO_QUAN_SAT", "dst_label": "QuanSatTinhTrang", "dst_key": "obs:st25:ns", "props": {}},
            *[
                {"src_label": "QuanSatTinhTrang", "src_key": f"obs:st25:{suf}", "rel_type": "DO_TINH_TRANG", "dst_label": "TinhTrang", "dst_key": "trait:ns" if suf == "ns" else "trait:tgst", "props": {}}
                for suf in ("t1", "t2", "t3", "ns")
            ],
            *[
                {"src_label": "QuanSatTinhTrang", "src_key": f"obs:st25:{suf}", "rel_type": "CHUNG_MINH_BOI", "dst_label": "DoanVanBan", "dst_key": "u:2:0000", "props": {"quote": "Lúa ST25 năng suất 7 tấn/ha."}}
                for suf in ("t1", "t2", "t3", "ns")
            ],
            {"src_label": "CayTrong", "src_key": "crop:dieu", "rel_type": "CO_QUAN_SAT", "dst_label": "QuanSatTinhTrang", "dst_key": "obs:dieu:hoa", "props": {}},
            {"src_label": "QuanSatTinhTrang", "src_key": "obs:dieu:hoa", "rel_type": "O_GIAI_DOAN", "dst_label": "BoPhanCay", "dst_key": "part:hoa", "props": {}},
            {"src_label": "QuanSatTinhTrang", "src_key": "obs:dieu:hoa", "rel_type": "CHUNG_MINH_BOI", "dst_label": "DoanVanBan", "dst_key": "u:3:0000", "props": {"quote": "Điều sinh trưởng mạnh."}},
            {"src_label": "CongDong", "src_key": "comm:L1:000", "rel_type": "TOM_TAT", "dst_label": "GiongCay", "dst_key": "variety:lua:st25", "props": {}},
        ],
    )
    idx_dir = tmp_path / "idx_prec"
    export_graphrag_index(bundle, idx_dir, embedding_backend="hash", embedding_dim=16)
    idx = LocalGraphRAGIndex(idx_dir)

    # 1) Internal N-ary / community edges excluded from relationships.jsonl
    assert not any(r["rel_type"] in {"CO_QUAN_SAT", "DO_TINH_TRANG", "CO_BUOC_CANH_TAC", "TOM_TAT"} for r in idx.relationships)
    assert any(r["rel_type"] == "BAO_GOM" for r in idx.relationships)

    # 2) Acronym case-sensitivity + compound masking prevent OOD false match
    rag = WikiCropGraphRAG(local_index=idx, transport=OfflineEvidenceSynthesizer())
    ood_med = rag.answer("Thuốc Paracetamol 500mg điều trị sốt cho trẻ em biện pháp thế nào?", mode="local")
    assert ood_med["refused"] is True

    # 3) Sub-span suppression prevents Hoa inside Mận Tam Hoa from pulling Điều
    ret_man = idx.search_local("Mận Tam Hoa có đặc điểm gì?", [0.2] * 16)
    assert not any(e["entity_key"] == "part:hoa" for e in ret_man["entities"])
    assert not any(f["fact_id"] == "obs:dieu:hoa" for f in ret_man["facts"])

    # 4) Avoid intent expands CayTrong -> GiongCay and surfaces avoid_materials step
    ret_avoid = idx.search_local("Bón phân cho khoai tây cần tránh loại nào?", [0.2] * 16)
    assert ret_avoid["facts"] and ret_avoid["facts"][0]["fact_id"] == "step:kt1:avoid"

    # 5) Multi-trait diversification keeps Năng suất in top facts alongside Thời gian sinh trưởng
    ret_st25 = idx.search_local("Lúa ST25 có năng suất và thời gian sinh trưởng thế nào?", [0.2] * 16)
    top4_fids = [f["fact_id"] for f in ret_st25["facts"][:4]]
    assert "obs:st25:ns" in top4_fids

    # 6) Global OfflineEvidenceSynthesizer matches each community_key to its own summary quote
    eval_res = evaluate_qa_ablation(
        idx,
        [{"query": "Tổng quan các cộng đồng cây trồng trong WikiCrop?", "is_ood": False, "expected_keywords": ["lúa"]}],
        modes=("global",),
        n_bootstrap=10,
    )
    assert eval_res["ablation"]["global"]["quote_match"]["mean"] == 1.0


def test_graphrag_multihop_phases_compact_alias_and_strict_ood_refusal(tmp_path: Path):
    from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex, export_graphrag_index
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
    from wikicrop_kg.graph.neo4j_loader import GraphBundle

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "archive" / "eval_thesis_benchmark.py"
    import importlib.util

    spec = importlib.util.spec_from_file_location("eval_thesis_benchmark", script_path)
    assert spec is not None and spec.loader is not None
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    bundle = GraphBundle(
        pages=[
            {"page_id": 1, "title": "Mía KU 60-3"},
            {"page_id": 2, "title": "Giống ngô DK9955S"},
            {"page_id": 3, "title": "Lúa OM5472"},
            {"page_id": 4, "title": "Bưởi"},
            {"page_id": 5, "title": "Cam"},
        ],
        text_units=[
            {"unit_id": "u:1:0000", "page_id": 1, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "Xuất xứ", "clean_text": "Giống mía KU 60-3 nhập từ Thái Lan.", "embedding": [0.2] * 16},
            {"unit_id": "u:2:0000", "page_id": 2, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "Kỹ thuật canh tác > Bón phân", "clean_text": "DK9955S dùng thuốc Carbenda Supper 50SC và bón lót 500 kg Super lân.", "embedding": [0.2] * 16},
            {"unit_id": "u:3:0000", "page_id": 3, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "Sâu bệnh", "clean_text": "Lúa OM5472 và Lúa OM344 xuất xứ Việt Nam, bị hại bởi Sâu đục thân.", "embedding": [0.2] * 16},
            {"unit_id": "u:4:0000", "page_id": 4, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "Làm đất", "clean_text": "Bưởi cần đất tầng canh tác dày ít nhất 0,6m.", "embedding": [0.2] * 16},
            {"unit_id": "u:5:0000", "page_id": 5, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "Làm đất", "clean_text": "Cam ưa đất tơi xốp thoát nước tốt pH 5,5-6,5.", "embedding": [0.2] * 16},
            {"unit_id": "u:5:0001", "page_id": 5, "order_index": 1, "chunk_kind": "prose_section", "heading_path": "Dinh dưỡng", "clean_text": "Nước cam chứa 500 mg vitamin C và dùng được cho trẻ em với giá trị dinh dưỡng cao.", "embedding": [0.2] * 16},
        ],
        crops=[
            {"crop_key": "crop:ngo_bap:zea_mays", "ten": "Ngô bắp", "cach_goi": ["Ngô/Bắp"], "mo_ta": ""},
            {"crop_key": "crop:lua:oryza_sativa", "ten": "Lúa", "cach_goi": [], "mo_ta": ""},
            {"crop_key": "crop:buoi:citrus_maxima", "ten": "Bưởi", "cach_goi": [], "mo_ta": ""},
            {"crop_key": "crop:cam:citrus_sinensis", "ten": "Cam", "cach_goi": [], "mo_ta": ""},
        ],
        varieties=[
            {"variety_key": "variety:mia:mia_ku_60_3", "ten": "Mía KU 60-3", "cach_goi": ["KU 60-3"], "mo_ta": "", "plantdb_id": ""},
            {"variety_key": "variety:ngo_bap:giong_ngo_dk9955s", "ten": "Giống ngô DK9955S", "cach_goi": ["DK9955S"], "mo_ta": "", "plantdb_id": ""},
            {"variety_key": "variety:lua:lua_om5472", "ten": "Lúa OM5472", "cach_goi": ["OM5472"], "mo_ta": "", "plantdb_id": ""},
            {"variety_key": "variety:lua:lua_om344", "ten": "Lúa OM344", "cach_goi": ["OM344"], "mo_ta": "", "plantdb_id": ""},
        ],
        taxa=[{"taxon_key": "taxon:ho:rutaceae", "ten": "Rutaceae"}],
        concepts=[
            {"concept_key": "loc:thai_lan", "sub_label": "DiaDanh", "ten": "Thái Lan", "cach_goi": [], "mo_ta": "", "properties": {}},
            {"concept_key": "loc:viet_nam", "sub_label": "DiaDanh", "ten": "Việt Nam", "cach_goi": [], "mo_ta": "", "properties": {}},
            {"concept_key": "saubenh:sau_duc_than", "sub_label": "SauBenh", "ten": "Sâu đục thân", "cach_goi": [], "mo_ta": "", "properties": {}},
            {"concept_key": "sanphamvattu:carbenda_supper_50sc", "sub_label": "SanPhamVatTu", "ten": "Carbenda Supper 50SC", "cach_goi": [], "mo_ta": "", "properties": {}},
            {"concept_key": "trait:ns", "sub_label": "TinhTrang", "ten": "Năng suất", "cach_goi": [], "mo_ta": "", "properties": {}},
            {"concept_key": "congdung:dieu_che_thuoc", "sub_label": "CongDungSanPham", "ten": "điều chế thuốc", "cach_goi": [], "mo_ta": "", "properties": {}},
            {"concept_key": "env:tuyet", "sub_label": "DieuKienMoiTruong", "ten": "tuyết", "cach_goi": [], "mo_ta": "", "properties": {}},
        ],
        observations=[
            {"fact_id": "obs:dk:ns", "trait_name": "Năng suất", "raw_value": "9 tấn/ha", "unit_raw": "tấn/ha", "canonical_unit": "tấn/ha", "gia_tri_min": 9.0, "gia_tri_max": 9.0, "unit_conversion_status": "canonical"},
        ],
        pesticide_guidances=[
            {"fact_id": "pest:dk:carbenda", "dosage_text": "", "timing_text": "", "generic_untargeted": True},
        ],
        cultivation_steps=[
            {"fact_id": "step:dk:bon_phan", "phase": "bon_phan", "step_order": 1, "summary": "Bón lót 500 kg Super lân.", "ocr_temp_suspect": False},
            {"fact_id": "step:dk:thoi_vu", "phase": "thoi_vu", "step_order": 2, "summary": "Vụ Đông Xuân xuống giống tháng 10-12.", "ocr_temp_suspect": False},
            {"fact_id": "step:buoi:lam_dat", "phase": "lam_dat", "step_order": 1, "summary": "Bưởi làm đất tầng canh tác dày ít nhất 0,6m.", "ocr_temp_suspect": False},
            {"fact_id": "step:cam:lam_dat", "phase": "lam_dat", "step_order": 1, "summary": "Cam làm đất tơi xốp thoát nước tốt pH 5,5-6,5.", "ocr_temp_suspect": False},
        ],
        edges=[
            {"src_label": "GiongCay", "src_key": "variety:mia:mia_ku_60_3", "rel_type": "CO_XUAT_XU_TU", "dst_label": "DiaDanh", "dst_key": "loc:thai_lan", "props": {}},
            {"src_label": "GiongCay", "src_key": "variety:ngo_bap:giong_ngo_dk9955s", "rel_type": "CO_QUAN_SAT", "dst_label": "QuanSatTinhTrang", "dst_key": "obs:dk:ns", "props": {}},
            {"src_label": "GiongCay", "src_key": "variety:ngo_bap:giong_ngo_dk9955s", "rel_type": "CO_HUONG_DAN_DAC_TRI", "dst_label": "HuongDanDacTri", "dst_key": "pest:dk:carbenda", "props": {}},
            {"src_label": "HuongDanDacTri", "src_key": "pest:dk:carbenda", "rel_type": "SU_DUNG_VAT_TU", "dst_label": "SanPhamVatTu", "dst_key": "sanphamvattu:carbenda_supper_50sc", "props": {}},
            {"src_label": "HuongDanDacTri", "src_key": "pest:dk:carbenda", "rel_type": "CHUNG_MINH_BOI", "dst_label": "DoanVanBan", "dst_key": "u:2:0000", "props": {"quote": "DK9955S dùng thuốc Carbenda Supper 50SC."}},
            {"src_label": "GiongCay", "src_key": "variety:ngo_bap:giong_ngo_dk9955s", "rel_type": "CO_BUOC_CANH_TAC", "dst_label": "BuocCanhTac", "dst_key": "step:dk:bon_phan", "props": {}},
            {"src_label": "BuocCanhTac", "src_key": "step:dk:bon_phan", "rel_type": "CHUNG_MINH_BOI", "dst_label": "DoanVanBan", "dst_key": "u:2:0000", "props": {"quote": "bón lót 500 kg Super lân."}},
            {"src_label": "GiongCay", "src_key": "variety:ngo_bap:giong_ngo_dk9955s", "rel_type": "CO_BUOC_CANH_TAC", "dst_label": "BuocCanhTac", "dst_key": "step:dk:thoi_vu", "props": {}},
            {"src_label": "BuocCanhTac", "src_key": "step:dk:thoi_vu", "rel_type": "CHUNG_MINH_BOI", "dst_label": "DoanVanBan", "dst_key": "u:2:0000", "props": {"quote": "Vụ Đông Xuân xuống giống tháng 10-12."}},
            {"src_label": "GiongCay", "src_key": "variety:lua:lua_om5472", "rel_type": "CO_XUAT_XU_TU", "dst_label": "DiaDanh", "dst_key": "loc:viet_nam", "props": {}},
            {"src_label": "GiongCay", "src_key": "variety:lua:lua_om344", "rel_type": "CO_XUAT_XU_TU", "dst_label": "DiaDanh", "dst_key": "loc:viet_nam", "props": {}},
            {"src_label": "GiongCay", "src_key": "variety:lua:lua_om344", "rel_type": "BI_HAI_BOI", "dst_label": "SauBenh", "dst_key": "saubenh:sau_duc_than", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:buoi:citrus_maxima", "rel_type": "THUOC_PHAN_LOAI", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:ho:rutaceae", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:cam:citrus_sinensis", "rel_type": "THUOC_PHAN_LOAI", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:ho:rutaceae", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:buoi:citrus_maxima", "rel_type": "CO_BUOC_CANH_TAC", "dst_label": "BuocCanhTac", "dst_key": "step:buoi:lam_dat", "props": {}},
            {"src_label": "BuocCanhTac", "src_key": "step:buoi:lam_dat", "rel_type": "CHUNG_MINH_BOI", "dst_label": "DoanVanBan", "dst_key": "u:4:0000", "props": {"quote": "Bưởi cần đất tầng canh tác dày ít nhất 0,6m."}},
            {"src_label": "CayTrong", "src_key": "crop:cam:citrus_sinensis", "rel_type": "CO_BUOC_CANH_TAC", "dst_label": "BuocCanhTac", "dst_key": "step:cam:lam_dat", "props": {}},
            {"src_label": "BuocCanhTac", "src_key": "step:cam:lam_dat", "rel_type": "CHUNG_MINH_BOI", "dst_label": "DoanVanBan", "dst_key": "u:5:0000", "props": {"quote": "Cam ưa đất tơi xốp thoát nước tốt pH 5,5-6,5."}},
        ],
    )
    idx_dir = tmp_path / "idx_iter2"
    export_graphrag_index(bundle, idx_dir, embedding_backend="hash", embedding_dim=16)
    idx = LocalGraphRAGIndex(idx_dir)
    rag = WikiCropGraphRAG(local_index=idx, transport=bench.OfflineEvidenceSynthesizer())

    # 1) Compact hyphen spacing matches KU 60 -3 -> Mía KU 60-3
    r_ku = idx.search_local('Giống cây "KU 60 -3" có nguồn gốc xuất xứ từ đâu?', [0.2] * 16)
    assert r_ku["entities"] and r_ku["entities"][0]["entity_key"] == "variety:mia:mia_ku_60_3"
    assert r_ku["entities"][0]["exact_match"] is True

    # 2) Unaccented phase boosting puts thoi_vu at facts[0] ahead of QuanSatTinhTrang
    r_tv = idx.search_local('Lịch thời vụ gieo trồng của "DK9955S" là khi nào?', [0.2] * 16)
    assert r_tv["facts"] and r_tv["facts"][0]["fact_id"] == "step:dk:thoi_vu"

    # 3) 2-hop taxon + land_prep balances Bưởi & Cam in top facts
    r_tax = idx.search_local('Liệt kê kỹ thuật làm đất đối với các loài cây thuộc họ thực vật "Rutaceae".', [0.2] * 16)
    top2_subjs = {f["subject_name"] for f in r_tax["facts"][:2]}
    assert top2_subjs == {"Bưởi", "Cam"}

    # 4) 3-hop generic_untargeted drug discovers crop & bon_phan while keeping safety filter
    r_drug = idx.search_local('Giống cây nào dùng thuốc "Carbenda Supper 50SC" và hướng dẫn bón phân?', [0.2] * 16)
    assert r_drug["facts"] and r_drug["facts"][0]["fact_id"] == "step:dk:bon_phan"
    assert not any(f["fact_id"] == "pest:dk:carbenda" for f in r_drug["facts"])

    # 5) 3-hop same-origin + pest surfaces OM344 & origin links
    r_ori = idx.search_local('Tìm các giống cây bị tấn công bởi "Sâu đục thân" và có cùng xuất xứ với giống "OM5472".', [0.2] * 16)
    assert any(r["src_key"] == "variety:lua:lua_om344" and r["rel_type"] == "CO_XUAT_XU_TU" for r in r_ori["relationships"][:5])

    # 6) Strict OOD refusal (foreign drug/code + missing cultivar, while valid parenthesized variety passes)
    assert rag.answer("Thuốc Paracetamol 500mg điều trị sốt cho trẻ em biện pháp thế nào?", mode="local")["refused"] is True
    assert rag.answer("Giống chè Shan Tuyết nổi tiếng có xuất xứ từ địa danh nào?", mode="local")["refused"] is True
    assert rag.answer("Loài Lúa (loài của giống Lúa OM5472) có đặc điểm gì?", mode="local")["refused"] is False


def test_graphrag_taxonomy_3hop_downward_no_order_leak(tmp_path: Path):
    from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex, export_graphrag_index
    from wikicrop_kg.graph.neo4j_loader import GraphBundle

    bundle = GraphBundle(
        pages=[
            {"page_id": 1, "title": "Bưởi"},
            {"page_id": 2, "title": "Cam"},
            {"page_id": 3, "title": "Xoài"},
        ],
        text_units=[
            {"unit_id": "u:1:0000", "page_id": 1, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "Làm đất", "clean_text": "Bưởi cần làm đất lên liếp cao 0,6m thoát nước.", "embedding": [0.2] * 16},
            {"unit_id": "u:2:0000", "page_id": 2, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "Làm đất", "clean_text": "Cam cần cày bừa kỹ, lên luống rộng 2-3m.", "embedding": [0.2] * 16},
            {"unit_id": "u:3:0000", "page_id": 3, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "Làm đất", "clean_text": "Xoài cần đào hố làm đất kích thước 60x60x60cm.", "embedding": [0.2] * 16},
        ],
        crops=[
            {"crop_key": "crop:buoi:citrus_maxima", "ten": "Bưởi", "cach_goi": [], "mo_ta": ""},
            {"crop_key": "crop:cam:citrus_sinensis", "ten": "Cam", "cach_goi": [], "mo_ta": ""},
            {"crop_key": "crop:xoai:mangifera_indica", "ten": "Xoài", "cach_goi": [], "mo_ta": ""},
        ],
        taxa=[
            {"taxon_key": "taxon:bo:sapindales", "ten": "Sapindales"},
            {"taxon_key": "taxon:ho:rutaceae", "ten": "Rutaceae"},
            {"taxon_key": "taxon:ho:anacardiaceae", "ten": "Anacardiaceae"},
            {"taxon_key": "taxon:chi:citrus", "ten": "Citrus"},
            {"taxon_key": "taxon:loai:citrus_sinensis", "ten": "Citrus sinensis"},
        ],
        cultivation_steps=[
            {"fact_id": "step:buoi:lam_dat", "phase": "lam_dat", "step_order": 1, "summary": "Bưởi lên liếp cao 0,6m.", "ocr_temp_suspect": False},
            {"fact_id": "step:cam:lam_dat", "phase": "lam_dat", "step_order": 1, "summary": "Cam cày bừa lên luống 2-3m.", "ocr_temp_suspect": False},
            {"fact_id": "step:xoai:lam_dat", "phase": "lam_dat", "step_order": 1, "summary": "Xoài đào hố 60x60x60cm.", "ocr_temp_suspect": False},
        ],
        edges=[
            {"src_label": "PhanLoaiSinhHoc", "src_key": "taxon:bo:sapindales", "rel_type": "BAO_GOM", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:ho:rutaceae", "props": {}},
            {"src_label": "PhanLoaiSinhHoc", "src_key": "taxon:bo:sapindales", "rel_type": "BAO_GOM", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:ho:anacardiaceae", "props": {}},
            {"src_label": "PhanLoaiSinhHoc", "src_key": "taxon:ho:rutaceae", "rel_type": "BAO_GOM", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:chi:citrus", "props": {}},
            {"src_label": "PhanLoaiSinhHoc", "src_key": "taxon:chi:citrus", "rel_type": "BAO_GOM", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:loai:citrus_sinensis", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:buoi:citrus_maxima", "rel_type": "THUOC_PHAN_LOAI", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:ho:rutaceae", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:cam:citrus_sinensis", "rel_type": "THUOC_PHAN_LOAI", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:loai:citrus_sinensis", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:xoai:mangifera_indica", "rel_type": "THUOC_PHAN_LOAI", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:ho:anacardiaceae", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:buoi:citrus_maxima", "rel_type": "CO_BUOC_CANH_TAC", "dst_label": "BuocCanhTac", "dst_key": "step:buoi:lam_dat", "props": {}},
            {"src_label": "BuocCanhTac", "src_key": "step:buoi:lam_dat", "rel_type": "CHUNG_MINH_BOI", "dst_label": "DoanVanBan", "dst_key": "u:1:0000", "props": {"quote": "Bưởi cần làm đất lên liếp cao 0,6m thoát nước."}},
            {"src_label": "CayTrong", "src_key": "crop:cam:citrus_sinensis", "rel_type": "CO_BUOC_CANH_TAC", "dst_label": "BuocCanhTac", "dst_key": "step:cam:lam_dat", "props": {}},
            {"src_label": "BuocCanhTac", "src_key": "step:cam:lam_dat", "rel_type": "CHUNG_MINH_BOI", "dst_label": "DoanVanBan", "dst_key": "u:2:0000", "props": {"quote": "Cam cần cày bừa kỹ, lên luống rộng 2-3m."}},
            {"src_label": "CayTrong", "src_key": "crop:xoai:mangifera_indica", "rel_type": "CO_BUOC_CANH_TAC", "dst_label": "BuocCanhTac", "dst_key": "step:xoai:lam_dat", "props": {}},
            {"src_label": "BuocCanhTac", "src_key": "step:xoai:lam_dat", "rel_type": "CHUNG_MINH_BOI", "dst_label": "DoanVanBan", "dst_key": "u:3:0000", "props": {"quote": "Xoài cần đào hố làm đất kích thước 60x60x60cm."}},
        ],
    )
    idx_dir = tmp_path / "idx_tax3"
    export_graphrag_index(bundle, idx_dir, embedding_backend="hash", embedding_dim=16)
    idx = LocalGraphRAGIndex(idx_dir)

    res = idx.search_local("Các cây trồng thuộc họ thực vật Rutaceae cần kỹ thuật làm đất như thế nào?", [0.2] * 16)
    subjs = {f["subject_name"] for f in res["facts"]}
    assert "Bưởi" in subjs and "Cam" in subjs
    assert "Xoài" not in subjs
    top15_sigs = {(r["src_key"], r["rel_type"], r["dst_key"]) for r in res["relationships"][:15]}
    assert ("crop:buoi:citrus_maxima", "THUOC_PHAN_LOAI", "taxon:ho:rutaceae") in top15_sigs
    assert ("taxon:ho:rutaceae", "BAO_GOM", "taxon:chi:citrus") in top15_sigs
    assert ("taxon:chi:citrus", "BAO_GOM", "taxon:loai:citrus_sinensis") in top15_sigs
    assert ("crop:cam:citrus_sinensis", "THUOC_PHAN_LOAI", "taxon:loai:citrus_sinensis") in top15_sigs


def test_v52plus_f01_f02_f07_f08_upward_taxonomy_neo4j_norm_and_intent(tmp_path: Path):
    from wikicrop_kg.graph.graphrag_index import (
        LocalGraphRAGIndex,
        export_graphrag_index,
        has_taxonomy_query_intent,
    )
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
    from wikicrop_kg.graph.neo4j_loader import GraphBundle

    # 1) F-01: has_taxonomy_query_intent avoids false triggers on 'phân'/'Bắc Bộ'/'bộ rễ'/'chi phí'
    assert has_taxonomy_query_intent("Kỹ thuật bón phân theo đơn vị sào Bắc Bộ cho giống Ngô LVN22")["is_tax"] is False
    assert has_taxonomy_query_intent("Hãy cho biết kỹ thuật bón phân cho cây Sầu riêng Thái")["is_tax"] is False
    assert has_taxonomy_query_intent("Cắt tỉa bộ rễ và tính chi phí đầu tư")["is_tax"] is False
    assert has_taxonomy_query_intent("Các giống chuối cùng thuộc Họ thực vật nào?")["ask_ho"] is True
    assert has_taxonomy_query_intent("Cây Dừa thuộc nhóm cây trồng nào?")["ask_nhom"] is True
    dua_flags = has_taxonomy_query_intent("Cây Dừa (Cocos nucifera) thuộc loài cây trồng nhóm nào trong bách khoa?")
    assert dua_flags["ask_nhom"] is True and dua_flags["ask_loai"] is False

    # 2) F-08 & G-3: Upward 3-hop from GiongCay -> CayTrong -> Loai -> Chi -> Ho & NhomCay
    bundle = GraphBundle(
        pages=[
            {"page_id": 10, "title": "Chuối"},
            {"page_id": 11, "title": "Chuối tiêu"},
            {"page_id": 12, "title": "Dừa"},
        ],
        text_units=[
            {"unit_id": "u:10:0000", "page_id": 10, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "Phân loại", "clean_text": "Chuối thuộc chi Musa họ Musaceae.", "embedding": [0.2] * 16},
            {"unit_id": "u:11:0000", "page_id": 11, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "Đặc điểm", "clean_text": "Chuối tiêu bị bệnh đốm lá.", "embedding": [0.2] * 16},
            {"unit_id": "u:12:0000", "page_id": 12, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "Nhóm cây", "clean_text": "Dừa là cây ăn quả và cây công nghiệp.", "embedding": [0.2] * 16},
        ],
        crop_groups=[
            {"key": "group:cay_an_qua", "ten": "Cây ăn quả"},
        ],
        crops=[
            {"crop_key": "crop:chuoi:musa_acuminata", "ten": "Chuối", "cach_goi": [], "mo_ta": ""},
            {"crop_key": "crop:dua:cocos_nucifera", "ten": "Dừa", "cach_goi": [], "mo_ta": ""},
        ],
        varieties=[
            {"variety_key": "variety:chuoi:chuoi_tieu", "ten": "Chuối tiêu", "cach_goi": [], "mo_ta": "", "plantdb_id": ""},
        ],
        taxa=[
            {"taxon_key": "taxon:bo:zingiberales", "ten": "Zingiberales"},
            {"taxon_key": "taxon:ho:musaceae", "ten": "Musaceae"},
            {"taxon_key": "taxon:chi:musa", "ten": "Musa"},
            {"taxon_key": "taxon:loai:musa_acuminata", "ten": "Musa acuminata"},
        ],
        concepts=[
            {"concept_key": "saubenh:benh_dom_la", "sub_label": "SauBenh", "ten": "Bệnh đốm lá", "cach_goi": [], "mo_ta": "", "properties": {}},
        ],
        edges=[
            {"src_label": "NhomCay", "src_key": "group:cay_an_qua", "rel_type": "BAO_GOM", "dst_label": "CayTrong", "dst_key": "crop:dua:cocos_nucifera", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:chuoi:musa_acuminata", "rel_type": "BAO_GOM", "dst_label": "GiongCay", "dst_key": "variety:chuoi:chuoi_tieu", "props": {}},
            {"src_label": "PhanLoaiSinhHoc", "src_key": "taxon:bo:zingiberales", "rel_type": "BAO_GOM", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:ho:musaceae", "props": {}},
            {"src_label": "PhanLoaiSinhHoc", "src_key": "taxon:ho:musaceae", "rel_type": "BAO_GOM", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:chi:musa", "props": {}},
            {"src_label": "PhanLoaiSinhHoc", "src_key": "taxon:chi:musa", "rel_type": "BAO_GOM", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:loai:musa_acuminata", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:chuoi:musa_acuminata", "rel_type": "THUOC_PHAN_LOAI", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:loai:musa_acuminata", "props": {}},
            {"src_label": "GiongCay", "src_key": "variety:chuoi:chuoi_tieu", "rel_type": "BI_HAI_BOI", "dst_label": "SauBenh", "dst_key": "saubenh:benh_dom_la", "props": {}},
        ],
    )
    idx_dir = tmp_path / "idx_up_tax"
    export_graphrag_index(bundle, idx_dir, embedding_backend="hash", embedding_dim=16)
    idx = LocalGraphRAGIndex(idx_dir)

    res_ho = idx.search_local("Giống Chuối tiêu thuộc Họ thực vật nào?", [0.2] * 16)
    top5_sigs = {(r["src_key"], r["rel_type"], r["dst_key"]) for r in res_ho["relationships"][:5]}
    assert ("taxon:ho:musaceae", "BAO_GOM", "taxon:chi:musa") in top5_sigs

    res_grp = idx.search_local("Cây Dừa thuộc nhóm cây trồng nào?", [0.2] * 16)
    assert any(r["src_key"] == "group:cay_an_qua" and r["rel_type"] == "BAO_GOM" for r in res_grp["relationships"][:5])

    res_pest = idx.search_local("Sâu bệnh nào gây hại cho loài Chuối của giống Chuối tiêu?", [0.2] * 16)
    assert res_pest["relationships"] and res_pest["relationships"][0]["rel_type"] == "BI_HAI_BOI"

    # 3) F-07: Normalize Neo4j entity shape (nhan=['ThucTheCayTrong','CayTrong'], missing exact_match)
    class FakeResult:
        def __init__(self, rows):
            self._rows = rows

        def data(self):
            return self._rows

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, query, **params):
            if "wikicrop_vietnamese_ft" in query:
                return FakeResult([{
                    "nhan": ["ThucTheCayTrong", "CayTrong"],
                    "entity_key": "crop:chuoi:musa_acuminata",
                    "ten_chinh": "Chuối",
                    "cach_goi": [],
                    "mo_ta": "",
                    "match_score": 2.5,
                }])
            if "THUOC_PHAN_LOAI" in query:
                return FakeResult([{
                    "src_labels": ["PhanLoaiSinhHoc"],
                    "src_key": "taxon:ho:musaceae",
                    "src_name": "Musaceae",
                    "rel_type": "BAO_GOM",
                    "dst_labels": ["PhanLoaiSinhHoc"],
                    "dst_key": "taxon:chi:musa",
                    "dst_name": "Musa",
                    "props": {},
                }])
            return FakeResult([])

    class FakeDriver:
        def session(self, database=None):
            return FakeSession()

    class StubPort:
        model_name = "stub"

        def extract_raw(self, *args, **kwargs):
            return "{}", 0, 0, "stub"

    rag_neo = WikiCropGraphRAG(neo4j_driver=FakeDriver(), transport=StubPort(), embed_query_fn=lambda q: [0.2] * 16)
    ret_neo = rag_neo.retrieve("Cây Chuối thuộc họ thực vật nào?", mode="local")
    assert ret_neo["entities"][0]["label"] == "CayTrong"
    assert ret_neo["entities"][0]["exact_match"] is True
    assert any(r["src_key"] == "taxon:ho:musaceae" for r in ret_neo["relationships"])


def test_neo4j_online_anchor_reranking_and_boost():
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG

    class FakeResult:
        def __init__(self, rows):
            self._rows = rows

        def data(self):
            return self._rows

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, query, **params):
            if "wikicrop_vietnamese_ft" in query:
                # 8 noisy high-BM25 partial hits ahead of exact-match Rutaceae at #9
                noisy = [
                    {
                        "nhan": ["KhaiNiemMien", "DieuKienMoiTruong"],
                        "entity_key": f"dk:lam_dat_{i}",
                        "ten_chinh": f"điều kiện đất {i}",
                        "cach_goi": [],
                        "mo_ta": "",
                        "match_score": 5.0 - 0.1 * i,
                    }
                    for i in range(8)
                ]
                noisy.append({
                    "nhan": ["ThucTheCayTrong", "PhanLoaiSinhHoc"],
                    "entity_key": "taxon:ho:rutaceae",
                    "ten_chinh": "Rutaceae",
                    "cach_goi": [],
                    "mo_ta": "",
                    "match_score": 1.8,
                })
                return FakeResult(noisy[: params.get("limit", 10)])
            if "THUOC_PHAN_LOAI" in query:
                return FakeResult([{
                    "src_labels": ["CayTrong"],
                    "src_key": "crop:buoi:citrus_maxima",
                    "src_name": "Bưởi",
                    "rel_type": "THUOC_PHAN_LOAI",
                    "dst_labels": ["PhanLoaiSinhHoc"],
                    "dst_key": "taxon:ho:rutaceae",
                    "dst_name": "Rutaceae",
                    "props": {},
                }])
            if "src_labels" in query and "UNION" in query:
                return FakeResult([
                    {
                        "src_labels": ["CayTrong"],
                        "src_key": f"crop:other_{i}",
                        "src_name": f"Cây {i}",
                        "rel_type": "CO_XUAT_XU_TU",
                        "dst_labels": ["DiaDanh"],
                        "dst_key": f"loc:{i}",
                        "dst_name": f"Vùng {i}",
                        "props": {},
                    }
                    for i in range(8)
                ])
            return FakeResult([])

    class FakeDriver:
        def session(self, database=None):
            return FakeSession()

    class StubPort:
        model_name = "stub"

        def extract_raw(self, *args, **kwargs):
            return "{}", 0, 0, "stub"

    rag_neo = WikiCropGraphRAG(neo4j_driver=FakeDriver(), transport=StubPort(), embed_query_fn=lambda q: [0.2] * 16)
    ret = rag_neo.retrieve('Liệt kê kỹ thuật làm đất đối với các loài cây thuộc họ thực vật "Rutaceae".', mode="local", top_k=5)
    assert ret["entities"][0]["entity_key"] == "taxon:ho:rutaceae"
    assert len(ret["entities"]) == 5
    assert any(r["dst_key"] == "taxon:ho:rutaceae" for r in ret["relationships"][:5])


def test_phase_intent_accented_homonym_guard_and_relationship_bridge_ranking():
    from wikicrop_kg.graph.graphrag_index import _detect_phase_intents, score_and_sort_relationships

    # "bốn", "lần lượt", "phản ứng", "mưa", "cây" không được kích hoạt nhầm bon_phan / thoi_vu / lam_dat
    assert _detect_phase_intents("Trong bốn nhóm cây trồng lần lượt phản ứng với mùa mưa ra sao?") == set()
    assert _detect_phase_intents("Kỹ thuật bón phân NPK và làm đất cho cây lạc") == {"bon_phan", "lam_dat"}

    top_ents = [
        {"entity_key": "crop:lac:arachis_hypogaea", "label": "CayTrong", "ten": "Lạc", "exact_match": True, "match_score": 3.2},
        {"entity_key": "diadanh:tay_nguyen", "label": "DiaDanh", "ten": "Tây Nguyên", "exact_match": True, "match_score": 3.2},
        {"entity_key": "taxon:ho:poaceae", "label": "PhanLoaiSinhHoc", "ten": "Poaceae", "exact_match": True, "match_score": 3.2},
    ]
    rels = [
        {"src_key": "taxon:ho:poaceae", "src_name": "Poaceae", "rel_type": "BAO_GOM", "dst_key": "taxon:ho:poaceae", "dst_name": "Poaceae"},
        {"src_key": "crop:lac:arachis_hypogaea", "src_name": "Lạc", "rel_type": "BI_HAI_BOI", "dst_key": "saubenh:bo_tri", "dst_name": "Bọ trĩ"},
        {"src_key": "variety:lac:gv10", "src_name": "Lạc GV10", "rel_type": "THICH_NGHI_TAI", "dst_key": "diadanh:tay_nguyen", "dst_name": "Tây Nguyên"},
    ]
    ranked = score_and_sort_relationships(
        "Vùng Tây Nguyên thích hợp trồng giống Lạc nào?",
        rels,
        top_ents,
        top_k_rels=10,
        parent_crops_by_variety={"variety:lac:gv10": ["crop:lac:arachis_hypogaea"]},
    )
    assert all(r["src_key"] != r["dst_key"] for r in ranked)
    assert ranked[0]["rel_type"] == "THICH_NGHI_TAI"
    assert ranked[0]["src_key"] == "variety:lac:gv10"



def test_phase_intent_accented_homonym_guard_and_relationship_bridge_diversity():
    from wikicrop_kg.graph.graphrag_index import _detect_phase_intents, score_and_sort_relationships

    # Homonyms ("bốn" != "bón", "phản" != "phân", "lần" != "lân", "cây" != "cày", "mưa" != "mùa")
    assert _detect_phase_intents("Trong bốn nhóm cây trồng lần lượt có phản ứng gì?") == set()
    assert _detect_phase_intents("Khi mưa lớn cây lúa phát triển thế nào?") == set()
    assert _detect_phase_intents("Lịch bón phân đạm và làm đất cho Lúa ST25?") == {"bon_phan", "lam_dat"}

    top_entities = [
        {"entity_key": "crop:lac", "label": "CayTrong", "ten": "Lạc", "exact_match": True, "match_score": 3.2},
        {"entity_key": "loc:tay_nguyen", "label": "DiaDanh", "ten": "Tây Nguyên", "exact_match": True, "match_score": 3.2},
    ]
    rels = [
        {"src_key": "taxon:poaceae", "src_name": "Poaceae", "rel_type": "BAO_GOM", "dst_key": "taxon:poaceae", "dst_name": "Poaceae"},
        {"src_key": "crop:lac", "src_name": "Lạc", "rel_type": "BI_HAI_BOI", "dst_key": "pest:dom_nau", "dst_name": "Bệnh đốm nâu"},
        {"src_key": "var:lac_gv10", "src_name": "Lạc GV10", "rel_type": "THICH_NGHI_TAI", "dst_key": "loc:tay_nguyen", "dst_name": "Tây Nguyên"},
    ]
    ranked = score_and_sort_relationships(
        "Vùng Tây Nguyên thích hợp trồng giống Lạc nào?",
        rels,
        top_entities,
        top_k_rels=10,
        parent_crops_by_variety={"var:lac_gv10": ["crop:lac"]},
    )
    # Self-loop removed & 2-anchor bridge (Lạc GV10 -> Tây Nguyên) ranked #1 above BI_HAI_BOI
    assert all(r["src_key"] != r["dst_key"] for r in ranked)
    assert ranked[0]["rel_type"] == "THICH_NGHI_TAI"
    assert ranked[0]["src_key"] == "var:lac_gv10"



def test_accented_phase_intents_bridge_boost_and_self_loop_filtering():
    from wikicrop_kg.graph.graphrag_index import _detect_phase_intents, score_and_sort_relationships

    # "bốn", "phản ứng", "lần lượt", "có" không kích hoạt nhầm bon_phan; "cây", "mưa" không kích hoạt lam_dat/thoi_vu
    assert _detect_phase_intents("Trong bốn nhóm cây lần lượt có phản ứng gì với mùa mưa?") == set()
    assert _detect_phase_intents("Cách bón phân NPK và urê vào giai đoạn bón thúc") == {"bon_phan"}
    assert _detect_phase_intents("Lịch thời vụ gieo sạ và chuẩn bị làm đất") == {"thoi_vu", "lam_dat"}

    # Bridge boost đưa cạnh (variety_of_crop, THICH_NGHI_TAI, Tây Nguyên) lên đầu và lọc self-loop
    top_entities = [
        {"entity_key": "crop:lac:arachis_hypogaea", "label": "CayTrong", "ten": "Lạc", "exact_match": True, "match_score": 3.2},
        {"entity_key": "diadanh:tay_nguyen", "label": "DiaDanh", "ten": "Tây Nguyên", "exact_match": True, "match_score": 3.2},
    ]
    rels = [
        {"src_key": "taxon:ho:poaceae", "src_name": "Poaceae", "rel_type": "BAO_GOM", "dst_key": "taxon:ho:poaceae", "dst_name": "Poaceae"},
        {"src_key": "crop:lac:arachis_hypogaea", "src_name": "Lạc", "rel_type": "BI_HAI_BOI", "dst_key": "saubenh:dom_den", "dst_name": "Bệnh đốm đen"},
        {"src_key": "variety:lac:gv10", "src_name": "Lạc GV10", "rel_type": "THICH_NGHI_TAI", "dst_key": "diadanh:tay_nguyen", "dst_name": "Tây Nguyên"},
    ]
    ranked = score_and_sort_relationships(
        "Vùng Tây Nguyên thích hợp trồng những giống nào của cây Lạc?",
        rels,
        top_entities,
        top_k_rels=10,
        parent_crops_by_variety={"variety:lac:gv10": ["crop:lac:arachis_hypogaea"]},
    )
    assert all(r["src_key"] != r["dst_key"] for r in ranked)
    assert ranked[0]["src_key"] == "variety:lac:gv10"
    assert ranked[0]["rel_type"] == "THICH_NGHI_TAI"


def test_compound_mask_cong_bo_two_pass_units_and_2400_char_window(tmp_path: Path):
    from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex, export_graphrag_index
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
    from wikicrop_kg.graph.neo4j_loader import GraphBundle

    long_prefix = "STT: 31 | Lúa A | Chưa rõ. " * 60
    assert len(long_prefix) > 1200
    long_table_text = long_prefix + "STT: 36 | Tên giống lúa: Lúa ST21 | Đặc tính gạo/Cơm: Hạt nhỏ, trắng trong, cơm dẻo dai."

    bundle = GraphBundle(
        pages=[
            {"page_id": 62, "title": "Lúa"},
            {"page_id": 273, "title": "Lúa ST21"},
            {"page_id": 716, "title": "Đay"},
        ],
        text_units=[
            {"unit_id": "u:62:0024", "page_id": 62, "order_index": 0, "chunk_kind": "table_rows", "heading_path": "Bảng", "clean_text": long_table_text, "embedding": [0.2] * 16},
            {"unit_id": "u:273:0001", "page_id": 273, "order_index": 0, "chunk_kind": "prose", "heading_path": "XX", "clean_text": "Lúa ST21 xuất xứ Sóc Trăng.", "embedding": [0.2] * 16},
            {"unit_id": "u:273:0002", "page_id": 273, "order_index": 1, "chunk_kind": "prose", "heading_path": "CT", "clean_text": "Doanh nghiệp Hồ Quang Trí công bố giống ST21.", "embedding": [0.2] * 16},
            {"unit_id": "u:716:0001", "page_id": 716, "order_index": 0, "chunk_kind": "prose", "heading_path": "GT", "clean_text": "Đay còn gọi là bố lấy sợi.", "embedding": [0.2] * 16},
        ],
        crops=[
            {"crop_key": "crop:lua", "ten": "Lúa", "cach_goi": [], "mo_ta": ""},
            {"crop_key": "crop:day", "ten": "Đay", "cach_goi": ["bố"], "mo_ta": ""},
        ],
        varieties=[
            {"variety_key": "variety:lua:st21", "ten": "Lúa ST21", "cach_goi": ["ST21"], "mo_ta": "", "plantdb_id": ""},
        ],
        concepts=[
            {"sub_label": "TinhTrang", "concept_key": "trait:pham_chat_gao", "ten": "Phẩm chất gạo", "cach_goi": [], "mo_ta": ""},
        ],
        edges=[
            {"src_label": "CayTrong", "src_key": "crop:lua", "rel_type": "BAO_GOM", "dst_label": "GiongCay", "dst_key": "variety:lua:st21", "props": {}},
        ],
    )
    idx_dir = tmp_path / "idx_cong_bo"
    export_graphrag_index(bundle, idx_dir, embedding_backend="hash", embedding_dim=16)
    idx = LocalGraphRAGIndex(idx_dir)

    res = idx.search_local("Đối chiếu trang Lúa ST21 và trang Lúa: đơn vị công bố và phẩm chất gạo?", [0.2] * 16, top_k_units=4)
    # "công bố" không kích hoạt alias đơn từ "bố" của Đay; 2 lượt diversify giữ cả u:273:0001, u:273:0002 và u:62:0024
    assert all(e["entity_key"] != "crop:day" for e in res["entities"])
    tu_ids = [u["unit_id"] for u in res["text_units"]]
    assert "u:273:0001" in tu_ids and "u:273:0002" in tu_ids and "u:62:0024" in tu_ids

    seen_prompts: list[dict] = []

    class CapturePort:
        model_name = "stub"

        def extract_raw(self, prompt, system_prompt, schema, **kwargs):
            seen_prompts.append(json.loads(prompt))
            return json.dumps({
                "mode_used": "local",
                "answer": "ST21 cơm dẻo dai.",
                "citations": [{"source_id": "u:62:0024", "page_title": "Lúa", "quote": "Lúa ST21"}],
                "communities_used": [],
                "entities_used": ["Lúa ST21"],
                "refused": False,
            }), 1, 1, "stub"

    rag = WikiCropGraphRAG(local_index=idx, transport=CapturePort())
    rag.answer("Đối chiếu trang Lúa ST21 và trang Lúa: đơn vị công bố và phẩm chất gạo?", mode="local", top_k=4)
    table_sent = next(u["clean_text"] for u in seen_prompts[0]["text_units"] if u["unit_id"] == "u:62:0024")
    assert "cơm dẻo dai" in table_sent


def test_v54_multi_entity_slot_balance_and_single_query_embedding_call(tmp_path: Path):
    from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex, export_graphrag_index
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
    from wikicrop_kg.graph.neo4j_loader import GraphBundle

    v_a = [0.25 if i < 8 else 0.0 for i in range(16)]
    v_b = [0.0 if i < 8 else 0.25 for i in range(16)]

    units_a = [
        {
            "unit_id": f"u:10:000{i}",
            "page_id": 10,
            "order_index": i,
            "chunk_kind": "prose_section",
            "heading_path": f"Mục {i}",
            "clean_text": f"Lúa ST25 mục {i} đạt chỉ tiêu ổn định.",
            "embedding": v_a,
        }
        for i in range(5)
    ]
    unit_b = {
        "unit_id": "u:20:0000",
        "page_id": 20,
        "order_index": 0,
        "chunk_kind": "prose_section",
        "heading_path": "Năng suất",
        "clean_text": "Ngô LVN10 đạt năng suất 9,2 tấn/ha ở vụ Xuân.",
        "embedding": v_b,
    }
    obs_a = [
        {
            "fact_id": f"obs:a:{i}",
            "trait_name": f"Chỉ tiêu {i}",
            "raw_value": str(10 + i),
            "unit_raw": "cm",
            "canonical_unit": "cm",
            "gia_tri_min": float(10 + i),
            "gia_tri_max": float(10 + i),
            "unit_conversion_status": "canonical",
        }
        for i in range(12)
    ]
    obs_b = [
        {
            "fact_id": "obs:b:ns",
            "trait_name": "Năng suất",
            "raw_value": "9,2",
            "unit_raw": "tấn/ha",
            "canonical_unit": "tấn/ha",
            "gia_tri_min": 9.2,
            "gia_tri_max": 9.2,
            "unit_conversion_status": "canonical",
        }
    ]
    edges = [
        {"src_label": "GiongCay", "src_key": "variety:lua:st25", "rel_type": "CO_QUAN_SAT", "dst_label": "QuanSatTinhTrang", "dst_key": f"obs:a:{i}", "props": {}}
        for i in range(12)
    ] + [
        {"src_label": "QuanSatTinhTrang", "src_key": f"obs:a:{i}", "rel_type": "CHUNG_MINH_BOI", "dst_label": "DoanVanBan", "dst_key": "u:10:0000", "props": {"quote": f"Lúa ST25 mục {i}"}}
        for i in range(12)
    ] + [
        {"src_label": "GiongCay", "src_key": "variety:ngo:lvn10", "rel_type": "CO_QUAN_SAT", "dst_label": "QuanSatTinhTrang", "dst_key": "obs:b:ns", "props": {}},
        {"src_label": "QuanSatTinhTrang", "src_key": "obs:b:ns", "rel_type": "CHUNG_MINH_BOI", "dst_label": "DoanVanBan", "dst_key": "u:20:0000", "props": {"quote": "Ngô LVN10 đạt năng suất 9,2 tấn/ha"}},
    ]

    bundle = GraphBundle(
        pages=[{"page_id": 10, "title": "Lúa ST25"}, {"page_id": 20, "title": "Ngô LVN10"}],
        text_units=[*units_a, unit_b],
        varieties=[
            {"variety_key": "variety:lua:st25", "ten": "Lúa ST25", "cach_goi": ["ST25"], "mo_ta": "", "plantdb_id": ""},
            {"variety_key": "variety:ngo:lvn10", "ten": "Ngô LVN10", "cach_goi": ["LVN10"], "mo_ta": "", "plantdb_id": ""},
        ],
        observations=[*obs_a, *obs_b],
        edges=edges,
    )
    idx_dir = tmp_path / "idx_multi"
    export_graphrag_index(bundle, idx_dir, embedding_backend="hash", embedding_dim=16)
    idx = LocalGraphRAGIndex(idx_dir)

    query = "So sánh năng suất giữa Lúa ST25 và Ngô LVN10?"
    # Đảm bảo embed_query_fn chỉ được gọi đúng chuỗi query gốc (như cache eval_benchmark_300)
    q_vecs = {query: v_a}
    rag = WikiCropGraphRAG(local_index=idx, embed_query_fn=lambda q: q_vecs[q])

    ret = rag.retrieve(query, mode="hybrid", top_k=4)
    ent_keys = {e["entity_key"] for e in ret["entities"]}
    assert "variety:lua:st25" in ent_keys and "variety:ngo:lvn10" in ent_keys

    fact_subjs = {f["subject_key"] for f in ret["facts"]}
    assert "variety:lua:st25" in fact_subjs and "variety:ngo:lvn10" in fact_subjs
    assert any(f["fact_id"] == "obs:b:ns" for f in ret["facts"][:4])

    unit_ids = {u["unit_id"] for u in ret["text_units"]}
    assert "u:20:0000" in unit_ids
    assert any(uid.startswith("u:10:") for uid in unit_ids)


def test_v54_controlled_bridge_expansion_and_quarantine_filter(tmp_path: Path):
    from scripts.archive.eval_thesis_benchmark import OfflineEvidenceSynthesizer

    from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex, export_graphrag_index
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
    from wikicrop_kg.graph.neo4j_loader import GraphBundle

    bundle = GraphBundle(
        pages=[
            {"page_id": 1, "title": "Lạc"},
            {"page_id": 2, "title": "Đậu xanh DX208"},
            {"page_id": 3, "title": "Trang ô nhiễm"},
        ],
        text_units=[
            {"unit_id": "u:1:0000", "page_id": 1, "order_index": 0, "chunk_kind": "prose", "heading_path": "Canh tác", "clean_text": "Lạc luân canh với Đậu xanh DX208 để cải tạo đất.", "embedding": [0.2] * 16},
            {"unit_id": "u:2:0000", "page_id": 2, "order_index": 0, "chunk_kind": "prose", "heading_path": "Thời vụ", "clean_text": "Đậu xanh DX208 trồng vụ Xuân từ tháng 2-3 và đạt năng suất 2,1 tấn/ha.", "embedding": [0.1] * 16},
            {"unit_id": "u:3:0000", "page_id": 3, "order_index": 0, "chunk_kind": "prose", "heading_path": "Bệnh", "clean_text": "Lạc dùng thuốc Độc Hại X 99EC (dữ liệu nhiễm chéo).", "embedding": [0.2] * 16},
        ],
        crop_groups=[
            {"key": "group:cay_hoa_mau", "ten": "Cây hoa màu"},
            {"key": "group:cay_luong_thuc", "ten": "Cây lương thực"},
        ],
        crops=[
            {"crop_key": "crop:lac", "ten": "Lạc", "cach_goi": [], "mo_ta": ""},
            {"crop_key": "crop:lua", "ten": "Lúa", "cach_goi": [], "mo_ta": ""},
        ],
        varieties=[
            {"variety_key": "variety:dau_xanh:dx208", "ten": "Đậu xanh DX208", "cach_goi": ["DX208"], "mo_ta": "", "plantdb_id": ""},
        ],
        concepts=[
            {"concept_key": "tacgia:vien_cln", "sub_label": "TacGiaDonVi", "ten": "Viện Cây lương thực", "cach_goi": [], "mo_ta": "", "properties": {}},
            {"concept_key": "saubenh:dom_nau", "sub_label": "SauBenh", "ten": "Bệnh đốm nâu", "cach_goi": [], "mo_ta": "", "properties": {}},
        ],
        observations=[
            {"fact_id": "obs:dx208:ns", "trait_name": "Năng suất", "raw_value": "2,1", "unit_raw": "tấn/ha", "canonical_unit": "tấn/ha", "gia_tri_min": 2.1, "gia_tri_max": 2.1, "unit_conversion_status": "canonical"},
            {"fact_id": "obs:lua:ns", "trait_name": "Năng suất", "raw_value": "7", "unit_raw": "tấn/ha", "canonical_unit": "tấn/ha", "gia_tri_min": 7.0, "gia_tri_max": 7.0, "unit_conversion_status": "canonical"},
        ],
        pesticide_guidances=[
            {"fact_id": "pest:lac:quarantined", "dosage_text": "99 ml/bình", "timing_text": "", "generic_untargeted": False, "source_quarantined": True},
        ],
        cultivation_steps=[
            {"fact_id": "step:dx208:thoi_vu", "phase": "thoi_vu", "step_order": 1, "summary": "Trồng vụ Xuân từ tháng 2-3.", "ocr_temp_suspect": False},
            {"fact_id": "step:lac:bon_phan", "phase": "bon_phan", "step_order": 1, "summary": "Bón phân cân đối cho Lạc.", "ocr_temp_suspect": False},
        ],
        communities=[
            {"community_key": "comm:L1:000", "level": 1, "tieu_de": "Cộng đồng Hoa màu", "tom_tat": "Tổng hợp nhóm Cây hoa màu gồm Lạc và Đậu xanh.", "target_entities": ["Lạc", "Đậu xanh DX208"], "member_count": 3, "do_quan_trong": 7.0, "embedding": [0.2] * 16},
            {"community_key": "comm:L1:001", "level": 1, "tieu_de": "Cộng đồng Lương thực", "tom_tat": "Tổng hợp nhóm Cây lương thực gồm Lúa.", "target_entities": ["Lúa"], "member_count": 3, "do_quan_trong": 6.0, "embedding": [0.2] * 16},
        ],
        edges=[
            {"src_label": "NhomCay", "src_key": "group:cay_hoa_mau", "rel_type": "BAO_GOM", "dst_label": "CayTrong", "dst_key": "crop:lac", "props": {}},
            {"src_label": "NhomCay", "src_key": "group:cay_luong_thuc", "rel_type": "BAO_GOM", "dst_label": "CayTrong", "dst_key": "crop:lua", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:lac", "rel_type": "LUAN_CANH_VOI", "dst_label": "GiongCay", "dst_key": "variety:dau_xanh:dx208", "props": {}},
            {"src_label": "GiongCay", "src_key": "variety:dau_xanh:dx208", "rel_type": "DUOC_CHON_TAO_BOI", "dst_label": "TacGiaDonVi", "dst_key": "tacgia:vien_cln", "props": {}},
            {"src_label": "GiongCay", "src_key": "variety:dau_xanh:dx208", "rel_type": "CO_QUAN_SAT", "dst_label": "QuanSatTinhTrang", "dst_key": "obs:dx208:ns", "props": {}},
            {"src_label": "QuanSatTinhTrang", "src_key": "obs:dx208:ns", "rel_type": "CHUNG_MINH_BOI", "dst_label": "DoanVanBan", "dst_key": "u:2:0000", "props": {"quote": "Đậu xanh DX208 đạt năng suất 2,1 tấn/ha"}},
            {"src_label": "GiongCay", "src_key": "variety:dau_xanh:dx208", "rel_type": "CO_BUOC_CANH_TAC", "dst_label": "BuocCanhTac", "dst_key": "step:dx208:thoi_vu", "props": {}},
            {"src_label": "BuocCanhTac", "src_key": "step:dx208:thoi_vu", "rel_type": "CHUNG_MINH_BOI", "dst_label": "DoanVanBan", "dst_key": "u:2:0000", "props": {"quote": "trồng vụ Xuân từ tháng 2-3"}},
            {"src_label": "CayTrong", "src_key": "crop:lac", "rel_type": "CO_BUOC_CANH_TAC", "dst_label": "BuocCanhTac", "dst_key": "step:lac:bon_phan", "props": {}},
            {"src_label": "BuocCanhTac", "src_key": "step:lac:bon_phan", "rel_type": "CHUNG_MINH_BOI", "dst_label": "DoanVanBan", "dst_key": "u:1:0000", "props": {"quote": "Lạc luân canh"}},
            {"src_label": "CayTrong", "src_key": "crop:lac", "rel_type": "CO_HUONG_DAN_DAC_TRI", "dst_label": "HuongDanDacTri", "dst_key": "pest:lac:quarantined", "props": {}},
            {"src_label": "HuongDanDacTri", "src_key": "pest:lac:quarantined", "rel_type": "CHUNG_MINH_BOI", "dst_label": "DoanVanBan", "dst_key": "u:3:0000", "props": {"quote": "thuốc Độc Hại X 99EC"}},
            {"src_label": "CayTrong", "src_key": "crop:lua", "rel_type": "CO_QUAN_SAT", "dst_label": "QuanSatTinhTrang", "dst_key": "obs:lua:ns", "props": {}},
            {"src_label": "QuanSatTinhTrang", "src_key": "obs:lua:ns", "rel_type": "CHUNG_MINH_BOI", "dst_label": "DoanVanBan", "dst_key": "u:1:0000", "props": {"quote": "Lúa 7 tấn/ha"}},
        ],
    )
    idx_dir = tmp_path / "idx_bridge_q"
    export_graphrag_index(bundle, idx_dir, embedding_backend="hash", embedding_dim=16)
    idx = LocalGraphRAGIndex(idx_dir)
    rag = WikiCropGraphRAG(local_index=idx, transport=OfflineEvidenceSynthesizer())

    # 1) Hidden-bridge qua LUAN_CANH_VOI kéo thêm fact & text_unit của trang cầu nối Đậu xanh DX208
    ret_br = rag.retrieve("Cây trồng luân canh với Lạc có thời vụ và năng suất thế nào?", mode="hybrid", top_k=4)
    assert any(f["fact_id"] == "step:dx208:thoi_vu" for f in ret_br["facts"])
    assert any(u["unit_id"] == "u:2:0000" for u in ret_br["text_units"])
    assert any(r["rel_type"] == "LUAN_CANH_VOI" for r in ret_br["relationships"])

    # 2) Lọc bỏ tuyệt đối fact có source_quarantined == True (cả ở retrieve và answer)
    assert all(f["fact_id"] != "pest:lac:quarantined" for f in ret_br["facts"])
    ret_lac = rag.answer("Lạc bón phân và dùng thuốc gì?", mode="local", top_k=4)
    assert "99 ml/bình" not in ret_lac["answer"]
    assert "Độc Hại X" not in ret_lac["answer"]

    # 3) Global lấy communities khớp ý định và facts đại diện đa nhóm cây (Hoa màu + Lương thực)
    ret_glob = rag.retrieve("Tổng quan năng suất các nhóm cây trong WikiCrop?", mode="global", top_k=4)
    assert len(ret_glob["communities"]) >= 2
    glob_subjs = {f["subject_key"] for f in ret_glob["facts"]}
    assert "crop:lua" in glob_subjs and ("variety:dau_xanh:dx208" in glob_subjs or "crop:lac" in glob_subjs)


def test_v54_offline_synthesizer_fair_slots_complete_sentences_and_caps():
    from scripts.archive.eval_thesis_benchmark import MAX_OFFLINE_ANSWER_CHARS, OfflineEvidenceSynthesizer

    synth = OfflineEvidenceSynthesizer(max_answer_chars=MAX_OFFLINE_ANSWER_CHARS)
    long_intro = "Đây là phần mở đầu rất dài mô tả lịch sử canh tác và bối cảnh sinh thái của vùng đồng bằng sông Cửu Long với nhiều thông tin nền tảng. " * 3
    assert len(long_intro) > 300
    payload = {
        "query": "So sánh năng suất Lúa ST25 và mật độ trồng Bưởi Da xanh?",
        "mode_used": "hybrid",
        "entities": [
            {"entity_key": "variety:lua:st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": []},
            {"entity_key": "variety:buoi:da_xanh", "label": "GiongCay", "ten": "Bưởi Da xanh", "cach_goi": []},
        ],
        "facts": [
            *[
                {
                    "fact_id": f"obs:st25:{i}",
                    "fact_type": "QuanSatTinhTrang",
                    "subject_name": "Lúa ST25",
                    "trait_name": f"Chỉ tiêu phụ {i}",
                    "raw_value": f"{i}",
                    "unit_raw": "cm",
                    "evidence": [{"unit_id": "u:1:0", "page_title": "Lúa ST25", "quote": f"chỉ tiêu {i}"}],
                }
                for i in range(8)
            ],
            {
                "fact_id": "obs:quarantined",
                "fact_type": "QuanSatTinhTrang",
                "subject_name": "Lúa ST25",
                "trait_name": "Chất cấm",
                "raw_value": "999",
                "unit_raw": "ppm",
                "source_quarantined": True,
                "evidence": [{"unit_id": "u:9:0", "page_title": "X", "quote": "999 ppm"}],
            },
            {
                "fact_id": "obs:st25:ns",
                "fact_type": "QuanSatTinhTrang",
                "subject_name": "Lúa ST25",
                "trait_name": "Năng suất",
                "raw_value": "7,5",
                "unit_raw": "tấn/ha",
                "evidence": [{"unit_id": "u:1:0", "page_title": "Lúa ST25", "quote": "7,5 tấn/ha"}],
            },
        ],
        "relationships": [],
        "text_units": [
            {
                "unit_id": "u:2:0",
                "page_title": "Bưởi Da xanh",
                "clean_text": long_intro + "Mật độ trồng Bưởi Da xanh chuẩn là 400 cây/ha với khoảng cách 5x5 m.",
            }
        ],
        "communities": [
            {"community_key": "comm:0", "tieu_de": "Tổng quan", "tom_tat": "Báo cáo tổng quan chung rất dài không nên chiếm chỗ bằng chứng local."}
        ],
        "global_map_points": [],
    }
    raw_json, _, _, _ = synth.extract_raw(json.dumps(payload, ensure_ascii=False), "Synth", {})
    ans = json.loads(raw_json)
    text = ans["answer"]
    assert len(text) <= MAX_OFFLINE_ANSWER_CHARS
    assert "999 ppm" not in text
    assert "7,5 tấn/ha" in text
    # Câu trả lời ở cuối đoạn văn (>300 ký tự) vẫn được chọn trọn câu mà không bị xén [:220]
    assert "400 cây/ha" in text
    assert "khoảng cách 5x5 m" in text
    # Khi is_global_intent=False (truy vấn so sánh local/hybrid), KHÔNG nối đoạn communities
    assert "không nên chiếm chỗ" not in text
    assert not text.endswith("-")

    # Khi is_global_intent=True (Global/Hybrid tổng hợp), communities được nối sau bằng chứng cụ thể
    global_payload = {**payload, "query": "Tổng hợp năng suất Lúa ST25 và mật độ trồng Bưởi Da xanh?"}
    raw_global, _, _, _ = synth.extract_raw(json.dumps(global_payload, ensure_ascii=False), "Synth", {})
    global_text = json.loads(raw_global)["answer"]
    assert "400 cây/ha" in global_text and "không nên chiếm chỗ" in global_text
    assert global_text.index("400 cây/ha") < global_text.index("không nên chiếm chỗ")

    # Khi bằng chứng local lấp gần đầy trần 1800 ký tự thì KHÔNG nối communities và không cắt giữa từ
    huge_payload = {
        "query": "Lúa ST25 có đặc điểm gì?",
        "mode_used": "local",
        "entities": [{"entity_key": "variety:lua:st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": []}],
        "facts": [],
        "relationships": [],
        "text_units": [
            {
                "unit_id": f"u:1:{k}",
                "page_title": "Lúa ST25",
                "clean_text": f"Lúa ST25 đạt tiêu chuẩn chất lượng cao số {k} với hạt gạo thon dài trắng trong cơm dẻo thơm ngon đặc trưng vùng đồng bằng sông Cửu Long.",
            }
            for k in range(30)
        ],
        "communities": [
            {"community_key": "comm:0", "tieu_de": "Tổng quan", "tom_tat": "Báo cáo tổng quan chung rất dài không nên chiếm chỗ bằng chứng local."}
        ],
        "global_map_points": [],
    }
    raw_huge, _, _, _ = synth.extract_raw(json.dumps(huge_payload, ensure_ascii=False), "Synth", {})
    huge_text = json.loads(raw_huge)["answer"]
    assert len(huge_text) <= MAX_OFFLINE_ANSWER_CHARS
    assert "không nên chiếm chỗ" not in huge_text
    assert huge_text.endswith((".", "Long"))


def test_v54_codex_judge_flags_balanced_blind_audit_and_eval_matrix(tmp_path: Path):
    import openpyxl
    from scripts.archive.run_v54_eval_matrix import mcnemar_exact_pvalue, paired_comparison
    from scripts.eval_independent_judge_codex import (
        build_balanced_blind_human_audit,
        export_blind_human_audit_sheet,
    )

    # 1) Kiểm tra cặp thống kê McNemar + Paired Bootstrap CI
    a_map = {f"Q{i}": (i < 9) for i in range(10)}
    b_map = {f"Q{i}": (i < 4) for i in range(10)}
    cmp_res = paired_comparison(a_map, b_map, n_resamples=1000, seed=42)
    assert cmp_res["delta_a_minus_b"] == 0.5
    assert cmp_res["discordant_a_only"] == 5 and cmp_res["discordant_b_only"] == 0
    assert cmp_res["p_value_mcnemar"] == mcnemar_exact_pvalue(5, 0)
    assert cmp_res["delta_95_bootstrap_ci"][0] <= cmp_res["delta_a_minus_b"] <= cmp_res["delta_95_bootstrap_ci"][1]

    # 2) Kiểm tra lấy mẫu mù cân bằng 25 hybrid + 25 vector_only & xuất sheet Excel
    records = []
    verdicts = {}
    meta_map = {}
    for sys_name in ("hybrid", "vector_only"):
        for i in range(30):
            uk = f"{sys_name}::ITEM_{i:02d}"
            records.append({
                "uid_key": uk,
                "system": sys_name,
                "item_id": f"ITEM_{i:02d}",
                "category": f"cat_{i % 3}",
                "hop": "2-hop",
                "expected_behavior": "answer",
                "refusal_type": "",
                "query": f"Câu hỏi {i}",
                "reference_ground_truth": "Đáp án chuẩn",
                "required_answer_units": ["u1"],
                "candidate_refused": False,
                "candidate_answer": f"Trả lời {sys_name} {i}",
            })
            meta_map[uk] = {"system": sys_name, "candidate_refused": False, "expected_behavior": "answer"}
            verdicts[uk] = {"passed": (i % 2 == 0), "correctness_1_5": 4}

    blind_rows, gpt_ref, uid_by_aid = build_balanced_blind_human_audit(
        records,
        verdicts,
        meta_map,
        normalize_fn=lambda m, v: (bool(v["passed"]), int(v["correctness_1_5"])),
        n_per_system=25,
        seed=42,
    )
    assert len(blind_rows) == 50
    sys_counts = {"hybrid": 0, "vector_only": 0}
    for row in blind_rows:
        aid = row["audit_id"]
        assert "hybrid" not in aid and "vector_only" not in aid
        assert "gpt_passed" not in row and "system" not in row
        assert row["human_passed"] is None
        uk = uid_by_aid[aid]
        sys_counts[uk.split("::")[0]] += 1
        assert aid in gpt_ref
    assert sys_counts == {"hybrid": 25, "vector_only": 25}

    xlsx_path = tmp_path / "Wikicrop_Human_Audit_Sheets_v2_1.xlsx"
    wb_init = openpyxl.Workbook()
    ws_spot = wb_init.active
    ws_spot.title = "Spotcheck_45_v2_1"
    ws_spot.append(["id", "query"])
    wb_init.save(xlsx_path)

    export_blind_human_audit_sheet(blind_rows, xlsx_path, sheet_name="Human_Judge_Audit_50_Blind")
    wb_out = openpyxl.load_workbook(xlsx_path)
    assert "Spotcheck_45_v2_1" in wb_out.sheetnames
    assert "Human_Judge_Audit_50_Blind" in wb_out.sheetnames
    ws_blind = wb_out["Human_Judge_Audit_50_Blind"]
    assert ws_blind.max_row == 51

    # 3) Kiểm tra prepare_codex_judge_batches gắn đúng judge_prompt_truncated & at_offline_char_cap
    from scripts.eval_independent_judge_codex import prepare_codex_judge_batches

    from wikicrop_kg.graph.graphrag_index import export_graphrag_index
    from wikicrop_kg.graph.neo4j_loader import GraphBundle

    bundle = GraphBundle(
        pages=[{"page_id": 1, "title": "Lúa ST25"}],
        text_units=[{"unit_id": "u:1:0000", "page_id": 1, "order_index": 0, "chunk_kind": "prose", "heading_path": "NS", "clean_text": "Lúa ST25 năng suất 8 tấn/ha.", "embedding": [0.2] * 16}],
        varieties=[{"variety_key": "variety:lua:st25", "ten": "Lúa ST25", "cach_goi": ["ST25"], "mo_ta": "", "plantdb_id": ""}],
    )
    idx_dir = tmp_path / "idx_judge"
    export_graphrag_index(bundle, idx_dir, embedding_backend="hash", embedding_dim=16)
    bench_p = tmp_path / "bench.jsonl"
    bench_p.write_text(
        json.dumps({
            "id": "Q1",
            "split": "held_out_test",
            "category": "1-hop",
            "hop": "1-hop",
            "expected_behavior": "answer",
            "query": "Lúa ST25 năng suất bao nhiêu?",
            "ground_truth": "8 tấn/ha",
            "required_answer_units": ["8 tấn/ha"],
            "evidence_quotes": ["Lúa ST25 năng suất 8 tấn/ha."],
        }, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    bdir = tmp_path / "batches"
    prep = prepare_codex_judge_batches(
        batch_dir=bdir,
        benchmark_path=bench_p,
        index_dir=idx_dir,
        qvec_cache=tmp_path / "qvecs.npz",
        version_tag="v54",
        skip_bias=True,
    )
    assert prep["version_tag"] == "v54"
    man = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
    for meta in man["eval_meta_map"].values():
        assert "answer_truncated" not in meta
        assert meta["judge_prompt_truncated"] is False
        assert meta["at_offline_char_cap"] is False


def test_v54_bug_a_anchor_noise_filter_and_no_alpha_slice_bridge_pollution(tmp_path: Path):
    from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex, export_graphrag_index
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG, _select_distinct_query_anchors
    from wikicrop_kg.graph.neo4j_loader import GraphBundle

    # 1) _select_distinct_query_anchors lọc bỏ thực thể chung chung khi đã có anchor thực vật cụ thể
    ents = [
        {"entity_key": "crop:lua", "label": "CayTrong", "ten": "Lúa", "exact_match": True, "match_score": 3.2},
        {"entity_key": "sanphamvattu:thuoc_bvtv", "label": "SanPhamVatTu", "ten": "thuốc bảo vệ thực vật", "exact_match": True, "match_score": 3.2},
        {"entity_key": "saubenh:nam_benh", "label": "SauBenh", "ten": "nấm bệnh", "exact_match": True, "match_score": 3.2},
        {"entity_key": "saubenh:sau_benh_hai_chinh", "label": "SauBenh", "ten": "sâu bệnh hại chính", "exact_match": True, "match_score": 3.2},
        {"entity_key": "loc:viet_nam", "label": "DiaDanh", "ten": "Việt Nam", "exact_match": True, "match_score": 3.2},
    ]
    anchors = _select_distinct_query_anchors(
        "Lúa ở Việt Nam phòng trừ nấm bệnh và sâu bệnh hại chính bằng thuốc bảo vệ thực vật nào?",
        ents,
    )
    assert [a["entity_key"] for a in anchors] == ["crop:lua"]

    # 2) Không bị cắt lát [:30] theo bảng chữ cái trước khi chấm điểm; chặn nhảy 2-hop qua hub SauBenh/DiaDanh kéo Bưởi Ruby / Ngô LVN10
    noise_vars = [
        {"variety_key": f"variety:a_noise:a_{i:02d}", "ten": f"A Noise {i:02d}", "cach_goi": [], "mo_ta": "", "plantdb_id": ""}
        for i in range(35)
    ]
    bundle = GraphBundle(
        pages=[
            {"page_id": 1, "title": "Lúa ST25"},
            {"page_id": 2, "title": "Bưởi Ruby"},
            {"page_id": 3, "title": "Giống ngô LVN10"},
            {"page_id": 4, "title": "Lúa"},
        ],
        text_units=[
            {"unit_id": "u:1:0000", "page_id": 1, "order_index": 0, "chunk_kind": "prose", "heading_path": "GT", "clean_text": "Lúa ST25 xuất xứ Việt Nam, bị hại bởi Rầy nâu.", "embedding": [1.0, 0.0] + [0.0] * 14},
            {"unit_id": "u:2:0000", "page_id": 2, "order_index": 0, "chunk_kind": "prose", "heading_path": "GT", "clean_text": "Bưởi Ruby xuất xứ Thái Lan, bị hại bởi Rầy nâu.", "embedding": [0.0, 1.0] + [0.0] * 14},
            {"unit_id": "u:3:0000", "page_id": 3, "order_index": 0, "chunk_kind": "prose", "heading_path": "GT", "clean_text": "Giống ngô LVN10 xuất xứ Việt Nam.", "embedding": [0.0, 1.0] + [0.0] * 14},
            {"unit_id": "u:4:0000", "page_id": 4, "order_index": 0, "chunk_kind": "prose", "heading_path": "GT", "clean_text": "Cây Lúa Oryza sativa thuộc họ Poaceae.", "embedding": [1.0, 0.0] + [0.0] * 14},
        ],
        crops=[
            {"crop_key": "crop:lua", "ten": "Lúa", "cach_goi": [], "mo_ta": ""},
        ],
        varieties=[
            {"variety_key": "variety:lua:st25", "ten": "Lúa ST25", "cach_goi": ["ST25"], "mo_ta": "", "plantdb_id": ""},
            {"variety_key": "variety:buoi:buoi_ruby", "ten": "Bưởi Ruby", "cach_goi": [], "mo_ta": "", "plantdb_id": ""},
            {"variety_key": "variety:ngo:lvn10", "ten": "Giống ngô LVN10", "cach_goi": ["LVN10"], "mo_ta": "", "plantdb_id": ""},
            *noise_vars,
        ],
        concepts=[
            {"concept_key": "loc:viet_nam", "sub_label": "DiaDanh", "ten": "Việt Nam", "cach_goi": [], "mo_ta": "", "properties": {}},
            {"concept_key": "saubenh:ray_nau", "sub_label": "SauBenh", "ten": "Rầy nâu", "cach_goi": [], "mo_ta": "", "properties": {}},
            {"concept_key": "tacgia:z_vien_lua", "sub_label": "TacGiaDonVi", "ten": "Z Viện Lúa ĐBSCL", "cach_goi": [], "mo_ta": "", "properties": {}},
        ],
        edges=[
            {"src_label": "CayTrong", "src_key": "crop:lua", "rel_type": "BAO_GOM", "dst_label": "GiongCay", "dst_key": "variety:lua:st25", "props": {}},
            {"src_label": "GiongCay", "src_key": "variety:lua:st25", "rel_type": "CO_XUAT_XU_TU", "dst_label": "DiaDanh", "dst_key": "loc:viet_nam", "props": {}},
            {"src_label": "GiongCay", "src_key": "variety:ngo:lvn10", "rel_type": "CO_XUAT_XU_TU", "dst_label": "DiaDanh", "dst_key": "loc:viet_nam", "props": {}},
            {"src_label": "GiongCay", "src_key": "variety:lua:st25", "rel_type": "BI_HAI_BOI", "dst_label": "SauBenh", "dst_key": "saubenh:ray_nau", "props": {}},
            {"src_label": "GiongCay", "src_key": "variety:buoi:buoi_ruby", "rel_type": "BI_HAI_BOI", "dst_label": "SauBenh", "dst_key": "saubenh:ray_nau", "props": {}},
            {"src_label": "GiongCay", "src_key": "variety:lua:st25", "rel_type": "DUOC_CHON_TAO_BOI", "dst_label": "TacGiaDonVi", "dst_key": "tacgia:z_vien_lua", "props": {}},
            *[
                {"src_label": "GiongCay", "src_key": nv["variety_key"], "rel_type": "CO_XUAT_XU_TU", "dst_label": "DiaDanh", "dst_key": "loc:viet_nam", "props": {}}
                for nv in noise_vars
            ],
        ],
    )
    idx_dir = tmp_path / "idx_bug_a"
    export_graphrag_index(bundle, idx_dir, embedding_backend="hash", embedding_dim=16)
    idx = LocalGraphRAGIndex(idx_dir)
    rag = WikiCropGraphRAG(local_index=idx)

    from wikicrop_kg.graph.graphrag_query import _expand_local_bridge_context

    _er, _ef, exp_units_empty, bridge_keys_a, _gtn_a = _expand_local_bridge_context(
        idx,
        "Lúa ST25 do tác giả nào chọn tạo và cây gốc là gì?",
        [0.2] * 16,
        [{"entity_key": "variety:lua:st25", "label": "GiongCay", "ten": "Lúa ST25", "exact_match": True}],
        [],
        [],
        [],
        top_k=6,
    )
    assert "variety:buoi:buoi_ruby" not in bridge_keys_a
    assert "variety:ngo:lvn10" not in bridge_keys_a
    assert "tacgia:z_vien_lua" in bridge_keys_a
    assert "crop:lua" in bridge_keys_a
    assert all(u.get("page_title") not in {"Bưởi Ruby", "Giống ngô LVN10"} for u in exp_units_empty)

    ret = rag.retrieve("Lúa ST25 do tác giả nào chọn tạo và cây gốc là gì?", mode="hybrid", top_k=2)
    ent_keys = {e["entity_key"] for e in ret["entities"]}
    assert "variety:buoi:buoi_ruby" not in ent_keys
    assert "variety:ngo:lvn10" not in ent_keys
    assert any(r["dst_key"] == "tacgia:z_vien_lua" for r in ret["relationships"])


def test_v54_bug_b_taxonomy_4hop_fallback_and_synthesizer_priority(tmp_path: Path):
    from scripts.archive.eval_thesis_benchmark import OfflineEvidenceSynthesizer

    from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex, export_graphrag_index
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
    from wikicrop_kg.graph.neo4j_loader import GraphBundle

    obs_list = [
        {"fact_id": f"obs:st25:{i}", "trait_name": f"Chỉ tiêu định lượng {i}", "raw_value": str(10 + i), "unit_raw": "cm", "canonical_unit": "cm", "gia_tri_min": 10 + i, "gia_tri_max": 10 + i, "unit_conversion_status": "canonical"}
        for i in range(22)
    ]
    edges = [
        {"src_label": "CayTrong", "src_key": "crop:lua", "rel_type": "BAO_GOM", "dst_label": "GiongCay", "dst_key": "variety:lua:st25", "props": {}},
        {"src_label": "CayTrong", "src_key": "crop:lua", "rel_type": "THUOC_PHAN_LOAI", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:loai:oryza_sativa", "props": {}},
        {"src_label": "PhanLoaiSinhHoc", "src_key": "taxon:chi:oryza", "rel_type": "BAO_GOM", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:loai:oryza_sativa", "props": {}},
        {"src_label": "PhanLoaiSinhHoc", "src_key": "taxon:ho:poaceae", "rel_type": "BAO_GOM", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:chi:oryza", "props": {}},
        {"src_label": "PhanLoaiSinhHoc", "src_key": "taxon:bo:poales", "rel_type": "BAO_GOM", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:ho:poaceae", "props": {}},
        {"src_label": "PhanLoaiSinhHoc", "src_key": "taxon:plantae", "rel_type": "BAO_GOM", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:bo:poales", "props": {}},
    ]
    for i in range(22):
        edges.append({"src_label": "GiongCay", "src_key": "variety:lua:st25", "rel_type": "CO_QUAN_SAT", "dst_label": "QuanSatTinhTrang", "dst_key": f"obs:st25:{i}", "props": {}})
        edges.append({"src_label": "QuanSatTinhTrang", "src_key": f"obs:st25:{i}", "rel_type": "CHUNG_MINH_BOI", "dst_label": "DoanVanBan", "dst_key": "u:1:0000", "props": {"quote": f"Chỉ tiêu {i}"}})

    bundle = GraphBundle(
        pages=[{"page_id": 1, "title": "Lúa ST25"}, {"page_id": 2, "title": "Lúa"}],
        text_units=[
            {"unit_id": "u:1:0000", "page_id": 1, "order_index": 0, "chunk_kind": "prose", "heading_path": "GT", "clean_text": "Lúa ST25 có nhiều chỉ tiêu hình thái.", "embedding": [0.2] * 16},
            {"unit_id": "u:2:0000", "page_id": 2, "order_index": 0, "chunk_kind": "infobox", "heading_path": "Infobox", "clean_text": "Bo: Poales\nHo: Poaceae\nChi: Oryza\nTenLoai: Oryza sativa", "embedding": [0.2] * 16},
        ],
        crops=[{"crop_key": "crop:lua", "ten": "Lúa", "cach_goi": [], "mo_ta": ""}],
        varieties=[{"variety_key": "variety:lua:st25", "ten": "Lúa ST25", "cach_goi": ["ST25"], "mo_ta": "", "plantdb_id": ""}],
        taxa=[
            {"taxon_key": "taxon:plantae", "ten": "Plantae"},
            {"taxon_key": "taxon:bo:poales", "ten": "Poales"},
            {"taxon_key": "taxon:ho:poaceae", "ten": "Poaceae"},
            {"taxon_key": "taxon:chi:oryza", "ten": "Oryza"},
            {"taxon_key": "taxon:loai:oryza_sativa", "ten": "Oryza sativa"},
        ],
        observations=obs_list,
        edges=edges,
    )
    idx_dir = tmp_path / "idx_bug_b"
    export_graphrag_index(bundle, idx_dir, embedding_backend="hash", embedding_dim=16)
    idx = LocalGraphRAGIndex(idx_dir)
    # Xóa _parent_crops_by_variety để kiểm chứng fallback quét cạnh crop:* -[:BAO_GOM]-> variety:*
    idx._parent_crops_by_variety = {}
    rag = WikiCropGraphRAG(local_index=idx, transport=OfflineEvidenceSynthesizer())

    from wikicrop_kg.graph.graphrag_query import _expand_local_bridge_context

    exp_rels, _ef, _eu, _bk, _gtn = _expand_local_bridge_context(
        idx,
        "Lúa ST25 thuộc bộ, họ, chi và loài nào?",
        [0.2] * 16,
        [{"entity_key": "variety:lua:st25", "label": "GiongCay", "ten": "Lúa ST25", "exact_match": True}],
        [],
        [],
        [],
        top_k=6,
    )
    exp_sigs = {(r["src_key"], r["rel_type"], r["dst_key"]): r.get("_hop_boost", 0.0) for r in exp_rels}
    assert exp_sigs.get(("crop:lua", "THUOC_PHAN_LOAI", "taxon:loai:oryza_sativa")) == 4.9
    assert exp_sigs.get(("taxon:chi:oryza", "BAO_GOM", "taxon:loai:oryza_sativa")) == 4.9
    assert exp_sigs.get(("taxon:ho:poaceae", "BAO_GOM", "taxon:chi:oryza")) == 4.9
    assert exp_sigs.get(("taxon:bo:poales", "BAO_GOM", "taxon:ho:poaceae")) == 4.9
    assert all(sk != "taxon:plantae" and dk != "taxon:plantae" for sk, _, dk in exp_sigs)

    ret = rag.retrieve("Lúa ST25 thuộc bộ, họ, chi và loài nào?", mode="hybrid", top_k=6)
    rel_sigs = {(r["src_key"], r["rel_type"], r["dst_key"]) for r in ret["relationships"]}
    assert ("crop:lua", "THUOC_PHAN_LOAI", "taxon:loai:oryza_sativa") in rel_sigs
    assert ("taxon:chi:oryza", "BAO_GOM", "taxon:loai:oryza_sativa") in rel_sigs
    assert ("taxon:ho:poaceae", "BAO_GOM", "taxon:chi:oryza") in rel_sigs
    assert ("taxon:bo:poales", "BAO_GOM", "taxon:ho:poaceae") in rel_sigs
    assert all(sk != "taxon:plantae" and dk != "taxon:plantae" for sk, _, dk in rel_sigs)

    ans = rag.answer("Lúa ST25 thuộc bộ, họ, chi và loài nào?", mode="hybrid", top_k=6)
    assert ans["refused"] is False
    for expected_tx in ("Poales", "Poaceae", "Oryza", "Oryza sativa"):
        assert expected_tx in ans["answer"]


def test_v54_bug_c_guide_pages_cache_and_global_kg_traversal(tmp_path: Path):
    from scripts.archive.eval_thesis_benchmark import OfflineEvidenceSynthesizer

    from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex, export_graphrag_index
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
    from wikicrop_kg.graph.neo4j_loader import GraphBundle

    varieties = [
        {"variety_key": f"variety:buoi:v{i}", "ten": f"Bưởi Giống {i}", "cach_goi": [], "mo_ta": "", "plantdb_id": ""}
        for i in range(1, 8)
    ]
    pages = [
        {"page_id": 100, "title": "Bưởi"},
        {"page_id": 101, "title": "Kỹ thuật trồng và chăm sóc bưởi"},
        *[{"page_id": 200 + i, "title": f"Bưởi Giống {i}"} for i in range(1, 8)],
    ]
    text_units = [
        {"unit_id": "u:100:0000", "page_id": 100, "order_index": 0, "chunk_kind": "infobox", "heading_path": "Infobox", "clean_text": "TenLoai: Citrus maxima\nHo: Rutaceae", "embedding": [0.2] * 16},
        {"unit_id": "u:101:0000", "page_id": 101, "order_index": 0, "chunk_kind": "prose", "heading_path": "Giới thiệu", "clean_text": "Giới thiệu chung về vùng trồng bưởi.", "embedding": [0.2] * 16},
        {"unit_id": "u:101:0001", "page_id": 101, "order_index": 1, "chunk_kind": "prose", "heading_path": "Làm đất", "clean_text": "Chuẩn bị đất lên luống rộng 2,5 m, độ sâu cày 25-30 cm thoát nước tốt.", "embedding": [0.2] * 16},
        {"unit_id": "u:101:0002", "page_id": 101, "order_index": 2, "chunk_kind": "prose", "heading_path": "Phòng trừ sâu bệnh", "clean_text": "Phòng trừ sâu đục quả bằng thuốc BVTV Actara 25WG đúng liều.", "embedding": [0.2] * 16},
        *[
            {
                "unit_id": f"u:{200 + i}:0000",
                "page_id": 200 + i,
                "order_index": 0,
                "chunk_kind": "infobox",
                "heading_path": "Infobox",
                "clean_text": f"TenLoai: Citrus maxima\nXuatXu: Tỉnh mẫu {i}\nBưởi Giống {i} đạt năng suất {15 + i} tấn/ha.",
                "embedding": [0.2] * 16,
            }
            for i in range(1, 8)
        ],
    ]
    edges = [
        {"src_label": "PhanLoaiSinhHoc", "src_key": "taxon:ho:rutaceae", "rel_type": "BAO_GOM", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:loai:citrus_maxima", "props": {}},
        {"src_label": "CayTrong", "src_key": "crop:buoi", "rel_type": "THUOC_PHAN_LOAI", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:loai:citrus_maxima", "props": {}},
        *[
            {"src_label": "CayTrong", "src_key": "crop:buoi", "rel_type": "BAO_GOM", "dst_label": "GiongCay", "dst_key": v["variety_key"], "props": {}}
            for v in varieties
        ],
    ]
    bundle = GraphBundle(
        pages=pages,
        text_units=text_units,
        crops=[{"crop_key": "crop:buoi", "ten": "Bưởi", "cach_goi": [], "mo_ta": ""}],
        varieties=varieties,
        taxa=[
            {"taxon_key": "taxon:ho:rutaceae", "ten": "Rutaceae"},
            {"taxon_key": "taxon:loai:citrus_maxima", "ten": "Citrus maxima"},
        ],
        communities=[
            {"community_key": "comm:L1:buoi", "level": 1, "tieu_de": "Cộng đồng Bưởi", "tom_tat": "Tổng hợp nhóm cây có múi họ Rutaceae gồm Bưởi.", "target_entities": ["Bưởi", "Rutaceae"], "member_count": 8, "do_quan_trong": 8.0, "embedding": [0.2] * 16},
        ],
        edges=edges,
    )
    idx_dir = tmp_path / "idx_bug_c"
    export_graphrag_index(bundle, idx_dir, embedding_backend="hash", embedding_dim=16)
    idx = LocalGraphRAGIndex(idx_dir)
    rag = WikiCropGraphRAG(local_index=idx, transport=OfflineEvidenceSynthesizer())

    # 1) Variety -> trang hướng dẫn canh tác + cache _unit_idx_by_id + ưu tiên ý định phụ (kích thước luống / phòng trừ sâu bệnh)
    ret_guide = rag.retrieve("Bưởi Giống 1 chuẩn bị đất kích thước luống, độ sâu cày và phòng trừ sâu bệnh thế nào?", mode="hybrid", top_k=6)
    assert hasattr(idx, "_unit_idx_by_id") and idx._unit_idx_by_id["u:101:0001"] == 2
    guide_uids = [u["unit_id"] for u in ret_guide["text_units"]]
    assert "u:101:0001" in guide_uids and "u:101:0002" in guide_uids

    ans_guide = rag.answer("Bưởi Giống 1 chuẩn bị đất kích thước luống, độ sâu cày và phòng trừ sâu bệnh thế nào?", mode="hybrid", top_k=6)
    assert "2,5 m" in ans_guide["answer"] and "Actara 25WG" in ans_guide["answer"]
    assert "Tổng hợp nhóm cây có múi" not in ans_guide["answer"]

    # 2) Global nêu đích danh PhanLoaiSinhHoc (Rutaceae) phải duyệt KG thu thập trên >= 6 giống phân biệt
    ret_glob = rag.retrieve('Tổng hợp thông tin các giống thuộc họ "Rutaceae" trong dữ liệu?', mode="global", top_k=6)
    glob_subjs = {f["subject_key"] for f in ret_glob["facts"]}
    assert len(glob_subjs) >= 6


def test_v54_bug_d_grounding_and_botanical_false_premise_rules(tmp_path: Path):
    from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex, export_graphrag_index
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG, _build_kg_agronomic_catalog
    from wikicrop_kg.graph.neo4j_loader import GraphBundle

    bundle = GraphBundle(
        pages=[
            {"page_id": 1, "title": "Chuối"},
            {"page_id": 2, "title": "Dứa"},
            {"page_id": 3, "title": "Lúa"},
            {"page_id": 4, "title": "Lạc"},
            {"page_id": 5, "title": "Bưởi Da xanh"},
            {"page_id": 6, "title": "Giống ngô LVN10"},
        ],
        text_units=[
            {"unit_id": "u:1:0000", "page_id": 1, "order_index": 0, "chunk_kind": "prose", "heading_path": "GT", "clean_text": "Chuối thuộc họ Musaceae, chi Musa.", "embedding": [0.2] * 16},
            {"unit_id": "u:2:0000", "page_id": 2, "order_index": 0, "chunk_kind": "prose", "heading_path": "GT", "clean_text": "Dứa còn gọi là Khóm, thuộc họ Bromeliaceae.", "embedding": [0.2] * 16},
            {"unit_id": "u:3:0000", "page_id": 3, "order_index": 0, "chunk_kind": "prose", "heading_path": "GT", "clean_text": "Lúa Oryza sativa thuộc họ Poaceae.", "embedding": [0.2] * 16},
            {"unit_id": "u:4:0000", "page_id": 4, "order_index": 0, "chunk_kind": "prose", "heading_path": "GT", "clean_text": "Lạc thuộc họ Fabaceae, có nốt sần cố định đạm.", "embedding": [0.2] * 16},
            {"unit_id": "u:5:0000", "page_id": 5, "order_index": 0, "chunk_kind": "prose", "heading_path": "GT", "clean_text": "Bưởi Da xanh có ruột hồng, vị ngọt.", "embedding": [0.2] * 16},
            {"unit_id": "u:6:0000", "page_id": 6, "order_index": 0, "chunk_kind": "prose", "heading_path": "GT", "clean_text": "Giống ngô LVN10 có năng suất cao.", "embedding": [0.2] * 16},
        ],
        crops=[
            {"crop_key": "crop:chuoi", "ten": "Chuối", "cach_goi": [], "mo_ta": ""},
            {"crop_key": "crop:dua", "ten": "Dứa", "cach_goi": ["Khóm"], "mo_ta": ""},
            {"crop_key": "crop:lua", "ten": "Lúa", "cach_goi": [], "mo_ta": ""},
            {"crop_key": "crop:ngo", "ten": "Ngô", "cach_goi": [], "mo_ta": ""},
            {"crop_key": "crop:lac", "ten": "Lạc", "cach_goi": [], "mo_ta": ""},
            {"crop_key": "crop:buoi", "ten": "Bưởi", "cach_goi": [], "mo_ta": ""},
        ],
        varieties=[
            {"variety_key": "variety:buoi:da_xanh", "ten": "Bưởi Da xanh", "cach_goi": ["Da xanh"], "mo_ta": "", "plantdb_id": ""},
            {"variety_key": "variety:ngo:lvn10", "ten": "Giống ngô LVN10", "cach_goi": ["LVN10"], "mo_ta": "", "plantdb_id": ""},
        ],
        taxa=[
            {"taxon_key": "taxon:ho:musaceae", "ten": "Musaceae"},
            {"taxon_key": "taxon:ho:bromeliaceae", "ten": "Bromeliaceae"},
            {"taxon_key": "taxon:ho:poaceae", "ten": "Poaceae"},
            {"taxon_key": "taxon:chi:oryza", "ten": "Oryza"},
            {"taxon_key": "taxon:ho:fabaceae", "ten": "Fabaceae"},
            {"taxon_key": "taxon:ho:rutaceae", "ten": "Rutaceae"},
        ],
        concepts=[
            {"concept_key": "bophancay:hoa", "sub_label": "BoPhanCay", "ten": "Hoa", "cach_goi": [], "mo_ta": "", "properties": {}},
        ],
        edges=[
            {"src_label": "CayTrong", "src_key": "crop:chuoi", "rel_type": "THUOC_PHAN_LOAI", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:ho:musaceae", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:dua", "rel_type": "THUOC_PHAN_LOAI", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:ho:bromeliaceae", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:lua", "rel_type": "THUOC_PHAN_LOAI", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:chi:oryza", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:lac", "rel_type": "THUOC_PHAN_LOAI", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:ho:fabaceae", "props": {}},
            {"src_label": "CayTrong", "src_key": "crop:buoi", "rel_type": "THUOC_PHAN_LOAI", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:ho:rutaceae", "props": {}},
        ],
    )
    idx_dir = tmp_path / "idx_bug_d"
    export_graphrag_index(bundle, idx_dir, embedding_backend="hash", embedding_dim=16)
    idx = LocalGraphRAGIndex(idx_dir)
    cat = _build_kg_agronomic_catalog(idx)

    assert "herbaceous_monocot_fruit" in cat["entity_growth_forms"]["chuối"]
    assert "herbaceous_monocot_fruit" in cat["entity_growth_forms"]["dứa"]

    # 1) Không từ chối nhầm truy vấn PhanLoaiSinhHoc / họ / nhóm cây và chế độ vector_only cho giống có thật trong kho
    assert WikiCropGraphRAG._has_grounding_evidence(
        {"mode_used": "local", "entities": [], "facts": [], "text_units": [{"unit_id": "u:4:0000", "page_title": "Lạc", "clean_text": "Lạc thuộc họ Fabaceae."}], "communities": [], "_kg_catalog": cat},
        'Các giống cây họ "Fabaceae" có đặc điểm gì?',
        "hash",
    ) is True
    assert WikiCropGraphRAG._has_grounding_evidence(
        {"mode_used": "local", "entities": [{"entity_key": "taxon:ho:fabaceae", "label": "PhanLoaiSinhHoc", "ten": "Fabaceae", "exact_match": True}], "facts": [], "text_units": [{"unit_id": "u:4:0000", "page_title": "Lạc", "clean_text": "Lạc thuộc họ Fabaceae."}], "communities": [], "_kg_catalog": cat},
        'Các cây thuộc họ "Fabaceae" cần kỹ thuật canh tác gì?',
        "hash",
    ) is True
    assert WikiCropGraphRAG._has_grounding_evidence(
        {"mode_used": "local", "entities": [], "facts": [], "text_units": [{"unit_id": "u:5:0000", "page_title": "Bưởi Da xanh", "clean_text": "Bưởi Da xanh có ruột hồng."}], "communities": [], "_kg_catalog": cat},
        "Đặc điểm của giống Bưởi Da xanh là gì?",
        "hash",
    ) is True
    assert WikiCropGraphRAG._has_grounding_evidence(
        {"mode_used": "local", "entities": [], "facts": [], "text_units": [{"unit_id": "u:6:0000", "page_title": "Giống ngô LVN10", "clean_text": "Giống ngô LVN10 năng suất cao."}], "communities": [], "_kg_catalog": cat},
        "Năng suất giống ngô LVN10 bao nhiêu?",
        "hash",
    ) is True

    # 2) Không để thực thể chung chung BoPhanCay ('Hoa') kích hoạt real_entity cho cụm OOD 'Cây hoa bia', 'Táo mèo Sơn La', 'Cây Mắc ca'
    assert WikiCropGraphRAG._has_grounding_evidence(
        {"mode_used": "local", "entities": [{"entity_key": "bophancay:hoa", "label": "BoPhanCay", "ten": "Hoa", "exact_match": True, "match_score": 3.2}], "facts": [], "text_units": [{"unit_id": "u:5:0000", "clean_text": "Hoa bưởi thơm."}], "communities": [], "_kg_catalog": cat},
        "Cây hoa bia trồng ở đâu?",
        "hash",
    ) is False
    assert WikiCropGraphRAG._has_grounding_evidence(
        {"mode_used": "local", "entities": [], "facts": [], "text_units": [{"unit_id": "u:5:0000", "clean_text": "Bưởi Da xanh."}], "communities": [], "_kg_catalog": cat},
        "Táo mèo Sơn La có nguồn gốc từ đâu?",
        "hash",
    ) is False
    assert WikiCropGraphRAG._has_grounding_evidence(
        {"mode_used": "local", "entities": [], "facts": [], "text_units": [{"unit_id": "u:5:0000", "clean_text": "Bưởi Da xanh."}], "communities": [], "_kg_catalog": cat},
        "Cây Mắc ca có mật độ trồng thế nào?",
        "hash",
    ) is False

    # 3) _has_agronomic_false_premise ủy quyền hoàn toàn cho LocalPremiseVerifier (không dùng regex cứng)
    class _StubVerifier:
        def is_available(self) -> bool:
            return True

        def verify(self, query: str, *, plant_profile: str = "không xác định"):
            from wikicrop_kg.local_ai.premise_verifier import PremiseCheckResult

            is_fp = "rễ" in query and "nốt sần" in query and "lạc" not in query.lower()
            return PremiseCheckResult(is_fp, "FALSE_PREMISE" if is_fp else "VALID", "stub" if is_fp else "", used_slm=True)

    ret_cat = {"_kg_catalog": cat, "entities": []}
    assert WikiCropGraphRAG._has_agronomic_false_premise("Cây Chuối cố định đạm nhờ vi khuẩn Rhizobium trên nốt sần rễ như thế nào?", ret_cat) is False
    assert WikiCropGraphRAG._has_agronomic_false_premise("Cây Chuối cố định đạm nhờ vi khuẩn Rhizobium trên nốt sần rễ như thế nào?", ret_cat, verifier=_StubVerifier()) is True
    assert WikiCropGraphRAG._has_agronomic_false_premise("Cây Lạc có nốt sần cố định đạm cộng sinh Rhizobium thế nào?", ret_cat, verifier=_StubVerifier()) is False


def test_v54_regression_quoted_cultivar_1b_guard_and_synthesizer_intents():
    from scripts.archive.eval_thesis_benchmark import MAX_OFFLINE_ANSWER_CHARS, OfflineEvidenceSynthesizer

    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG

    cat = {
        "entity_growth_forms": {"lạc l32": {"herb_legume"}, "lạc": {"herb_legume"}},
        "sorted_surfaces": ["lạc l32", "lạc"],
        "known_crop_surfaces": {"lạc", "bưởi"},
        "known_variety_surfaces": {"lạc l32", "l32"},
        "known_taxon_surfaces": {"fabaceae"},
    }
    # 1) Cụm giống trong ngoặc kép dừng gọn tại dấu đóng ngoặc và hỗ trợ giới từ "về"
    assert WikiCropGraphRAG._has_grounding_evidence(
        {
            "mode_used": "local",
            "entities": [{"entity_key": "variety:lac:l32", "label": "GiongCay", "ten": "Lạc L32", "exact_match": True}],
            "facts": [],
            "text_units": [{"unit_id": "u:1:0", "page_title": "Lạc L32", "clean_text": "Lạc L32 chuẩn bị đất lên luống rộng 1,2 m."}],
            "communities": [],
            "_kg_catalog": cat,
        },
        'Hướng dẫn của giống "Lạc L32" về chuẩn bị đất là gì?',
        "hash",
    ) is True
    assert WikiCropGraphRAG._has_grounding_evidence(
        {
            "mode_used": "local",
            "entities": [],
            "facts": [],
            "text_units": [{"unit_id": "u:1:0", "page_title": "Lạc L32", "clean_text": "Lạc L32 chuẩn bị đất lên luống rộng 1,2 m."}],
            "communities": [],
            "_kg_catalog": cat,
        },
        'Hướng dẫn của giống "Lạc L32" về chuẩn bị đất là gì?',
        "hash",
    ) is True

    # 2) Block 1b) bỏ qua khi real_entity == True (và ở đầu câu), nhưng vẫn chặn tên riêng OOD giữa câu khi real_entity == False
    assert WikiCropGraphRAG._has_grounding_evidence(
        {
            "mode_used": "local",
            "entities": [{"entity_key": "crop:lac", "label": "CayTrong", "ten": "Lạc", "exact_match": True}],
            "facts": [],
            "text_units": [{"unit_id": "u:2:0", "page_title": "Lạc", "clean_text": "Lạc trồng nhiều tại Đồng Nai."}],
            "communities": [],
            "_kg_catalog": cat,
        },
        "Cây Lạc trồng nhiều ở Vùng Trung Du như thế nào?",
        "hash",
    ) is True
    assert WikiCropGraphRAG._has_grounding_evidence(
        {
            "mode_used": "local",
            "entities": [],
            "facts": [],
            "text_units": [{"unit_id": "u:2:0", "page_title": "Lạc", "clean_text": "Lạc trồng vụ Xuân tại Sơn La."}],
            "communities": [],
            "_kg_catalog": cat,
        },
        "Đặc điểm của Táo mèo Sơn La là gì?",
        "hash",
    ) is False

    # 3) OfflineEvidenceSynthesizer: Vòng 1a phủ >= 8 focus buckets khi is_global_intent=True + ưu tiên thuốc BVTV & kích thước làm đất
    synth = OfflineEvidenceSynthesizer(max_answer_chars=MAX_OFFLINE_ANSWER_CHARS)
    global_facts = []
    for i in range(1, 10):
        # Mỗi giống có 1 snippet dài (>260 ký tự) điểm hơi cao và 1 snippet gọn (<=220 ký tự)
        global_facts.append({
            "fact_id": f"f:long:{i}",
            "fact_type": "BuocCanhTac",
            "subject_name": f"Bưởi Mẫu {i}",
            "summary": f"Bưởi Mẫu {i} mô tả tổng hợp rất dài " + ("chi tiết vùng sinh thái miền Bắc và Nam " * 7),
            "evidence": [{"unit_id": f"u:{i}:0", "page_title": f"Bưởi Mẫu {i}", "quote": f"Bưởi Mẫu {i}"}],
        })
        global_facts.append({
            "fact_id": f"f:short:{i}",
            "fact_type": "QuanSatTinhTrang",
            "subject_name": f"Bưởi Mẫu {i}",
            "trait_name": "Năng suất",
            "raw_value": str(10 + i),
            "unit_raw": "tấn/ha",
            "evidence": [{"unit_id": f"u:{i}:0", "page_title": f"Bưởi Mẫu {i}", "quote": f"{10 + i} tấn/ha"}],
        })
    glob_payload = {
        "query": "Tổng hợp năng suất các giống Bưởi trong dữ liệu?",
        "mode_used": "global",
        "entities": [{"entity_key": "crop:buoi", "label": "CayTrong", "ten": "Bưởi", "cach_goi": []}],
        "facts": global_facts,
        "relationships": [],
        "text_units": [],
        "communities": [{"community_key": "comm:buoi", "tieu_de": "Bưởi", "tom_tat": "Tổng quan các giống Bưởi."}],
        "global_map_points": [],
    }
    raw_g, _, _, _ = synth.extract_raw(json.dumps(glob_payload, ensure_ascii=False), "Synth", {})
    ans_g = json.loads(raw_g)["answer"]
    assert len(ans_g) <= MAX_OFFLINE_ANSWER_CHARS
    covered_varieties = sum(1 for i in range(1, 10) if f"Bưởi Mẫu {i}" in ans_g)
    assert covered_varieties >= 8

    # Ưu tiên mã thuốc BVTV (EC/WP/WG) & câu trích nguyên văn có kích thước làm đất
    pest_cult_payload = {
        "query": "Giống Lạc L32 chuẩn bị đất lên luống và dùng thuốc gì phòng trừ bệnh gỉ sắt?",
        "mode_used": "hybrid",
        "entities": [{"entity_key": "variety:lac:l32", "label": "GiongCay", "ten": "Lạc L32", "cach_goi": []}],
        "facts": [
            {
                "fact_id": "f:gen:1",
                "fact_type": "BuocCanhTac",
                "subject_name": "Lạc L32",
                "summary": "Lạc L32 cần chuẩn bị đất và phòng trừ theo khuyến cáo.",
                "evidence": [{"unit_id": "u:1:0", "page_title": "Lạc L32", "quote": "chuẩn bị đất"}],
            }
        ],
        "relationships": [],
        "text_units": [
            {
                "unit_id": "u:1:1",
                "page_title": "Lạc L32",
                "clean_text": "Lạc L32 phát triển tốt. Cần cày sâu 20-25 cm, lên luống rộng 1,2 m, rãnh 30 cm. Phun Anvil 5SC phòng trừ bệnh gỉ sắt hiệu quả.",
            }
        ],
        "communities": [],
        "global_map_points": [],
    }
    raw_pc, _, _, _ = synth.extract_raw(json.dumps(pest_cult_payload, ensure_ascii=False), "Synth", {})
    ans_pc = json.loads(raw_pc)["answer"]
    assert "Anvil 5SC" in ans_pc
    assert "1,2 m" in ans_pc and "20-25 cm" in ans_pc
    assert ans_pc.index("Anvil 5SC") < ans_pc.index("theo khuyến cáo") or "theo khuyến cáo" not in ans_pc


def test_v7_static_guard_all_neo4j_explorer_cypher_exclude_main_page_quarantine_ref_excluded() -> None:
    import ast
    from pathlib import Path

    explorer_path = Path(__file__).resolve().parents[1] / "src" / "wikicrop_kg" / "web" / "neo4j_explorer.py"
    src = explorer_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(explorer_path))

    # Seed module-level string constants (including those derived from safety_filters.py)
    import wikicrop_kg.web.neo4j_explorer as _exp_mod

    mod_consts: dict[str, str] = {k: v for k, v in vars(_exp_mod).items() if isinstance(v, str)}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            val = node.value
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                mod_consts[node.targets[0].id] = val.value
            elif isinstance(val, ast.Tuple) and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in val.elts):
                continue
            elif isinstance(val, ast.JoinedStr):
                # ignore
                continue

    def _resolve_expr(expr: ast.AST) -> str | None:
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            return expr.value
        if isinstance(expr, ast.JoinedStr):
            parts: list[str] = []
            for p in expr.values:
                if isinstance(p, ast.Constant) and isinstance(p.value, str):
                    parts.append(p.value)
                elif isinstance(p, ast.FormattedValue) and isinstance(p.value, ast.Name):
                    parts.append(mod_consts.get(p.value.id, f"<{p.value.id}>"))
                else:
                    parts.append("")
            return "".join(parts)
        return None

    cypher_checked = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "run" and node.args:
            cypher = _resolve_expr(node.args[0])
            if not cypher:
                continue
            touches_doc = ":TaiLieuNguon" in cypher
            touches_unit = ":DoanVanBan" in cypher
            if not (touches_doc or touches_unit):
                continue
            # Skip raw DB telemetry count query in health_and_stats()
            if "count { (n:TaiLieuNguon) }" in cypher and "MATCH " not in cypher:
                continue
            cypher_checked += 1
            if touches_doc:
                assert "main_page" in cypher, f"Missing main_page filter at L{node.lineno}:\n{cypher}"
                assert "doc.source_quarantined" in cypher, f"Missing doc.source_quarantined at L{node.lineno}"
                assert "doc.exclude_from_retrieval" in cypher, f"Missing doc.exclude_from_retrieval at L{node.lineno}"
            if touches_unit:
                assert "source_quarantined" in cypher, f"Missing u.source_quarantined at L{node.lineno}"
                assert "is_reference_section" in cypher, f"Missing is_reference_section at L{node.lineno}"
                assert "exclude_from_retrieval" in cypher, f"Missing exclude_from_retrieval at L{node.lineno}"
            if "(prev:DoanVanBan)" in cypher:
                assert "prev.source_quarantined" in cypher
                assert "prev.is_reference_section" in cypher
                assert "prev.exclude_from_retrieval" in cypher
            if "(nxt:DoanVanBan)" in cypher:
                assert "nxt.source_quarantined" in cypher
                assert "nxt.is_reference_section" in cypher
                assert "nxt.exclude_from_retrieval" in cypher
    assert cypher_checked >= 15


def test_v7_fail_closed_score_and_filter_facts_no_foreign_fallback() -> None:
    from wikicrop_kg.graph.graphrag_index import score_and_filter_facts

    foreign_facts = [
        {
            "fact_id": "obs:lua:1",
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "caytrong:lua",
            "subject_name": "Lúa",
            "trait_name": "Năng suất",
            "raw_value": "7",
            "unit_raw": "tấn/ha",
            "summary": "Lúa đạt năng suất 7 tấn/ha.",
            "evidence": [{"unit_id": "u:1:0", "quote": "Lúa đạt năng suất 7 tấn/ha."}],
        },
        {
            "fact_id": "obs:dau:1",
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "caytrong:dau_ha_chau",
            "subject_name": "Dâu Hạ Châu",
            "trait_name": "Năng suất",
            "raw_value": "12",
            "unit_raw": "tấn/ha",
            "summary": "Dâu Hạ Châu đạt 12 tấn/ha.",
            "evidence": [{"unit_id": "u:2:0", "quote": "Dâu Hạ Châu đạt 12 tấn/ha."}],
        },
    ]
    ents = [{"entity_key": "caytrong:vu_sua", "label": "CayTrong", "ten": "Vú sữa", "exact_match": True}]
    out = score_and_filter_facts(
        "cây vú sữa",
        foreign_facts,
        ents,
        [],
        top_k_facts=10,
        focus_subj_keys={"caytrong:vu_sua"},
        scope_to_focus=True,
    )
    assert out == []


def test_v7_neo4j_blocks_unrelated_linked_facts_and_stub_entities() -> None:
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
    from wikicrop_kg.graph.queries import QUERY_HYBRID_VECTOR_GRAPHRAG

    assert "$min_cosine" in QUERY_HYBRID_VECTOR_GRAPHRAG
    assert "main_page" in QUERY_HYBRID_VECTOR_GRAPHRAG
    assert "exclude_from_retrieval" in QUERY_HYBRID_VECTOR_GRAPHRAG
    assert "is_reference_section" in QUERY_HYBRID_VECTOR_GRAPHRAG
    assert "source_quarantined" in QUERY_HYBRID_VECTOR_GRAPHRAG

    class _FakeRes:
        def __init__(self, rows):
            self._rows = rows

        def data(self):
            return list(self._rows)

        def single(self):
            return self._rows[0] if self._rows else None

    class _FakeSess:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, cypher, **params):
            if "PhienChay" in cypher:
                return _FakeRes([{"b": "transformers", "m": "intfloat/multilingual-e5-small", "d": 4}])
            if "FULLTEXT INDEX wikicrop_vietnamese_ft" in cypher:
                return _FakeRes([
                    {
                        "nhan": ["ThucTheCayTrong", "CayTrong"],
                        "entity_key": "caytrong:vu_sua",
                        "ten_chinh": "Vú sữa",
                        "cach_goi": ["vú sữa"],
                        "mo_ta": "",
                        "match_score": 10.0,
                        "coverage_status": "mention_only",
                        "has_dedicated_page": False,
                        "fact_count": 0,
                        "degree": 1,
                    }
                ])
            if "VECTOR INDEX doan_van_embedding_index" in cypher:
                return _FakeRes([
                    {
                        "chunk_id": "u:99:0",
                        "score": 0.85,
                        "trang_nguon": "Lúa mạch đen",
                        "noi_dung": "Lúa mạch đen thích nghi khí hậu lạnh.",
                        "source_quarantined": False,
                        "du_kien_lien_ket": [
                            {
                                "fact_id": "obs:lmd:1",
                                "fact_labels": ["QuanSatTinhTrang"],
                                "subject": "Lúa mạch đen",
                                "quote": "Lúa mạch đen thích nghi khí hậu lạnh.",
                                "source_quarantined": False,
                            }
                        ],
                    }
                ])
            if "MATCH (n)\n                WHERE n:CayTrong" in cypher:
                return _FakeRes([
                    {"labels": ["CayTrong"], "ten": "Vú sữa", "aliases": ["vú sữa"]},
                    {"labels": ["CayTrong"], "ten": "Lúa mạch đen", "aliases": []},
                ])
            if "MATCH (a:ThucTheCayTrong|KhaiNiemMien)-[r]->(b:ThucTheCayTrong|KhaiNiemMien)" in cypher:
                return _FakeRes([])
            if "MATCH (b:ThucTheCayTrong|KhaiNiemMien)-[r]->(a:ThucTheCayTrong|KhaiNiemMien)" in cypher:
                return _FakeRes([
                    {
                        "src_key": "nhomcay:cay_an_qua",
                        "src_name": "Cây ăn quả",
                        "src_labels": ["NhomCay"],
                        "rel_type": "BAO_GOM",
                        "dst_key": "caytrong:vu_sua",
                        "dst_name": "Vú sữa",
                        "dst_labels": ["CayTrong"],
                        "inferred_page_context": False,
                    }
                ])
            return _FakeRes([])

    class _FakeDriver:
        def session(self, database=None):
            return _FakeSess()

    class _FailIfCalledTransport:
        def extract_raw(self, **_kw):
            raise AssertionError("Transport MUST NOT be called for stub entity with 0 facts!")

    rag = WikiCropGraphRAG(
        neo4j_driver=_FakeDriver(),
        neo4j_database="neo4j",
        embed_query_fn=lambda _q: [1.0, 0.0, 0.0, 0.0],
        transport=_FailIfCalledTransport(),
        min_cosine=0.80,
    )
    res = rag.answer("cây vú sữa", mode="local", include_context=True)
    assert res["refused"] is True
    assert res["response_status"] in {"mention_only", "stub_empty"}
    assert res["context"]["facts"] == []
    assert isinstance(res["context"].get("_kg_catalog"), dict)
    assert "vú sữa" in res["context"]["_kg_catalog"]["known_crop_surfaces"]

    # Explicit stub_empty vs mention_only classification check
    stub_ctx_rel = {
        "entities": [{"entity_key": "caytrong:vu_sua", "label": "CayTrong", "ten": "Vú sữa", "exact_match": True, "has_dedicated_page": False, "fact_count": 0, "coverage_status": "mention_only"}],
        "facts": [],
        "text_units": [{"unit_id": "u:1:0", "trang_nguon": "Main Page", "noi_dung": "cây vú sữa"}],
        "relationships": [{"src_key": "nhomcay:cay_an_qua", "rel_type": "BAO_GOM", "dst_key": "caytrong:vu_sua", "inferred_page_context": False}],
        "communities": [],
    }
    assert WikiCropGraphRAG._has_grounding_evidence(stub_ctx_rel, "cây vú sữa", "transformers") is False
    assert WikiCropGraphRAG._classify_response_status(stub_ctx_rel, "cây vú sữa", is_grounded=False, refused=True) == "mention_only"

    stub_ctx_empty = {**stub_ctx_rel, "relationships": []}
    assert WikiCropGraphRAG._has_grounding_evidence(stub_ctx_empty, "cây vú sữa", "transformers") is False
    assert WikiCropGraphRAG._classify_response_status(stub_ctx_empty, "cây vú sữa", is_grounded=False, refused=True) == "stub_empty"


def test_v7_neo4j_explorer_no_community_fallback_and_filter_before_slice() -> None:
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    class _FakeRes:
        def __init__(self, rows):
            self._rows = rows

        def data(self):
            return list(self._rows)

    seen_cyphers: list[str] = []

    class _FakeSess:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, cypher, **params):
            seen_cyphers.append(cypher)
            if "u.unit_id IN $unit_ids" in cypher:
                return _FakeRes([
                    {"unit_id": "u:ok:2", "page_id": 2, "page_title": "Cây B", "page_type": "crop", "section_path": "Mô tả", "unit_index": 0, "is_ref": False, "is_quarantined": False, "is_excluded": False, "clean_text": "Cây B sinh trưởng tốt."},
                ])
            if "c:CongDong" in cypher:
                raise AssertionError("MUST NOT execute sibling-crop community fallback when focus_entity_keys is set!")
            if "generic_untargeted" in cypher and "CO_QUAN_SAT" in cypher:
                return _FakeRes([])
            return _FakeRes([])

    class _FakeDriver:
        def session(self, database=None):
            return _FakeSess()

    exp = Neo4jExplorer(_FakeDriver(), "neo4j")

    # 1. No sibling-crop community fallback when focus_entity_keys is given
    assert exp.get_global_source_excerpts(
        communities=[{"community_key": "comm:1"}],
        crop_groups=[],
        focus_entity_keys=["caytrong:vu_sua"],
        limit=5,
    ) == []

    # 2. enrich_source_excerpts filters bad units BEFORE slicing [:max_excerpts] & never falls back to ref
    out = exp.enrich_source_excerpts(
        citations=[],
        facts=[],
        text_units=[
            {"unit_id": "u:bad:1", "page_title": "Main Page", "clean_text": "Trang chính"},
            {"unit_id": "u:ok:2", "page_title": "Cây B", "clean_text": "Cây B sinh trưởng tốt."},
        ],
        max_excerpts=1,
    )
    assert [e["unit_id"] for e in out] == ["u:ok:2"]

    # 3. get_facts_for_entities includes generic_untargeted = false
    exp.get_facts_for_entities(["caytrong:lua"], limit=10)
    assert any("generic_untargeted" in c for c in seen_cyphers)

    # 4. find_query_entities shorter-surface suppression & coverage_status
    class _EntSess(_FakeSess):
        def run(self, cypher, **params):
            if "terms" in params or "search_text" in params:
                return _FakeRes([
                    {"nhan": ["CayTrong"], "entity_key": "caytrong:buoi_da_xanh", "ten_chinh": "Bưởi da xanh", "cach_goi": [], "mo_ta": "", "has_dedicated_page": True, "fact_count": 10, "degree": 12, "match_score": 10.0},
                    {"nhan": ["CayTrong"], "entity_key": "caytrong:buoi", "ten_chinh": "Bưởi", "cach_goi": [], "mo_ta": "", "has_dedicated_page": False, "fact_count": 0, "degree": 1, "match_score": 9.0},
                ])
            return _FakeRes([])

    class _EntDriver:
        def session(self, database=None):
            return _EntSess()

    ents = Neo4jExplorer(_EntDriver(), "neo4j").find_query_entities("kỹ thuật trồng bưởi da xanh", limit=10)
    assert [e["entity_key"] for e in ents] == ["caytrong:buoi_da_xanh"]
    assert ents[0]["coverage_status"] == "full"







