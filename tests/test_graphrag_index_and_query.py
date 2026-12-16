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

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "eval_thesis_benchmark.py"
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

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "eval_thesis_benchmark.py"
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

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "eval_thesis_benchmark.py"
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




