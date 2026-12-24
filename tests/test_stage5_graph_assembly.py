"""Kiểm thử Stage 5: Lắp ráp GraphBundle v5.1 (0 thuộc tính tắt, 0 dữ kiện thiếu span, 0 nút cô đơn)."""

from __future__ import annotations

from wikicrop_kg.graph.neo4j_loader import assemble_graph_bundle
from wikicrop_kg.graph.queries import (
    QUERY_FIND_CROP_BY_ANY_NAME,
    QUERY_HYBRID_VECTOR_GRAPHRAG,
    QUERY_SUBSTITUTE_MATERIAL_BY_ACTIVE,
    QUERY_VARIETY_AND_STEP_REPLACEMENT,
    QUERY_VARIETY_BY_TRAIT_RANGE,
)


def test_assemble_graph_bundle_enforces_v51_invariants():
    pages_meta = [
        {
            "page_id": 62,
            "title": "Lúa",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "pending",
            "infobox_type": "InfoPlant1",
            "infobox": {"Bo": "Poaceae", "Ho": "Poaceae", "Chi": "Oryza", "Loai": "Oryza sativa"},
            "categories": ["Cây lương thực"],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": ["4530"],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h62",
        },
        {
            "page_id": 200,
            "title": "Lúa ST25",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoCropPlant",
            "infobox": {"Bo": "Poaceae", "Chi": "Oryza", "Loai": "Oryza sativa"},
            "categories": ["Giống lúa"],
            "resolved_links": ["Lúa"],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": "1162",
            "page_hash": "h200",
        },
    ]
    text_units = [
        {
            "unit_id": "u:62:0000",
            "page_id": 62,
            "order_index": 0,
            "chunk_kind": "prose_section",
            "heading_path": "Giới thiệu",
            "raw_wikitext": "",
            "clean_text": "Lúa thuộc họ Poaceae, sinh trưởng tốt trên đất phù sa.",
            "char_start": 0,
            "char_end": 55,
            "span_hash": "sh62",
        },
        {
            "unit_id": "u:200:0000",
            "page_id": 200,
            "order_index": 0,
            "chunk_kind": "prose_section",
            "heading_path": "Đặc điểm",
            "raw_wikitext": "",
            "clean_text": "Lúa ST25 thuộc phân nhóm INDICA, kế nhiệm ST24, cho năng suất 7-8 tấn/ha vụ Đông Xuân. Phòng đạo ôn bằng Beam 75WP chứa Tricyclazole.",
            "char_start": 0,
            "char_end": 107,
            "span_hash": "sh200",
        },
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
                    {"local_id": "e2", "sub_label": "GiongCay", "ten": "ST24", "evidence": [{"chunk_id": "u:200:0000", "quote": "ST24"}]},
                    {"local_id": "e3", "sub_label": "PhanNhomGiong", "ten": "INDICA", "evidence": [{"chunk_id": "u:200:0000", "quote": "INDICA"}]},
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
                    },
                    {
                        "local_id": "o_ungrounded",
                        "subject_local_id": "e1",
                        "trait_name": "Năng suất",
                        "raw_value": "99",
                        "unit_raw": "tấn/ha",
                        "evidence": [{"chunk_id": "u:200:0000", "quote": "CHUOI_KHONG_TON_TAI"}],
                    },
                ],
                "pesticide_guidances": [
                    {
                        "local_id": "p1",
                        "subject_local_id": "e1",
                        "target_pest_names": ["Đạo ôn"],
                        "product_names": ["Beam 75WP"],
                        "active_ingredient_names": ["Tricyclazole"],
                        "evidence": [{"chunk_id": "u:200:0000", "quote": "Phòng đạo ôn bằng Beam 75WP chứa Tricyclazole"}],
                    }
                ],
                "direct_relations": [
                    {
                        "local_id": "r1",
                        "source_local_id": "e1",
                        "rel_type": "KE_NHIEM",
                        "target_local_id": "e2",
                        "evidence": [{"chunk_id": "u:200:0000", "quote": "Lúa ST25 kế nhiệm ST24"}],
                    }
                ],
                "coverage": [{"chunk_id": "u:200:0000", "status": "COVERED", "extracted_ids": ["e1", "e2", "o1", "p1", "r1"]}],
            },
        }
    ]

    bundle = assemble_graph_bundle(pages_meta, text_units, extracted_records)

    # F-16: GiongCay has NO materialized trait shortcut properties
    st25_node = next(v for v in bundle.varieties if "st25" in v["variety_key"])
    assert st25_node["plantdb_id"] == "1162"
    assert "nang_suat" not in st25_node and "tgst" not in st25_node

    # PhanNhomGiong is linked via (CayTrong)-[:BAO_GOM]->(PhanNhomGiong)
    assert any(sg["ten"] == "INDICA" for sg in bundle.variety_subgroups)
    assert any(
        e["rel_type"] == "BAO_GOM" and e["src_label"] == "CayTrong" and e["dst_label"] == "PhanNhomGiong"
        for e in bundle.edges
    )

    # Gate 1 fail-closed: o_ungrounded is rejected, only o1 survives
    assert len(bundle.observations) == 1
    assert bundle.observations[0]["fact_id"] == "obs:blk:200:000:o1"
    assert len(bundle.pesticide_guidances) == 1
    assert bundle.pesticide_guidances[0]["generic_untargeted"] is False

    # Every text_unit gets a 384-dim non-zero normalized embedding
    assert all(len(u["embedding"]) == 384 for u in bundle.text_units)
    assert all(sum(abs(x) for x in u["embedding"]) > 0 for u in bundle.text_units)

    # All 5 query templates contain valid Vietnamese Cypher labels
    assert "QuanSatTinhTrang" in QUERY_VARIETY_BY_TRAIT_RANGE
    assert "CHUA_HOAT_CHAT" in QUERY_SUBSTITUTE_MATERIAL_BY_ACTIVE
    assert "KE_NHIEM" in QUERY_VARIETY_AND_STEP_REPLACEMENT
    assert "doan_van_embedding_index" in QUERY_HYBRID_VECTOR_GRAPHRAG
    assert "cach_goi" in QUERY_FIND_CROP_BY_ANY_NAME


def test_synonym_crops_merge_with_cach_goi_and_mo_ta_while_preserving_homonyms():
    from wikicrop_kg.canonicalize.ai_canonicalizer import CropCluster

    pages_meta = [
        {
            "page_id": 70,
            "title": "Lạc",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoCropPlant",
            "infobox": {"Chi": "Arachis", "TenLoai": "Arachis hypogaea", "TenCayTrong": "Lạc"},
            "categories": [],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": ["3818"],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h70",
        },
        {
            "page_id": 708,
            "title": "Lạc/Đậu phộng",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "pending",
            "infobox_type": "InfoPlant1",
            "infobox": {"Ho": "Fabaceae", "Chi": "Arachis", "CacLoai": "A. hypogaea", "TenCayTrong": "Lạc"},
            "categories": [],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h708",
        },
        {
            "page_id": 89,
            "title": "Kỹ thuật trồng và chăm sóc ngô bắp",
            "page_type": "cultivation_guide",
            "wiki_approval_status": "pending",
            "infobox_type": None,
            "infobox": {},
            "categories": [],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h89",
        },
        {
            "page_id": 90,
            "title": "Ngô Bắp",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "pending",
            "infobox_type": "InfoPlant1",
            "infobox": {"Ho": "Poaceae", "Chi": "Zea", "CacLoai": "Z. mays", "TenCayTrong": "Ngô"},
            "categories": [],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": ["4577"],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h90",
        },
        {
            "page_id": 717,
            "title": "Lục lạc sợi / Sunhemp",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "pending",
            "infobox_type": "InfoPlant1",
            "infobox": {"Ho": "Fabaceae", "Chi": "Crotalaria", "CacLoai": "C. juncea"},
            "categories": [],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h717",
        },
        {
            "page_id": 718,
            "title": "Lưu bố mạch / Sunhemp",
            "page_type": "redirect",
            "redirect_target": "Lục lạc sợi / Sunhemp",
            "wiki_approval_status": "pending",
            "page_hash": "h718",
        },
        {
            "page_id": 901,
            "title": "Khoai Tím Lạ",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "pending",
            "infobox_type": "InfoPlant1",
            "infobox": {"Ho": "Dioscoreaceae", "Chi": "Dioscorea"},
            "categories": [],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h901",
        },
        {
            "page_id": 902,
            "title": "Củ Tím Lạ",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "pending",
            "infobox_type": "InfoPlant1",
            "infobox": {},
            "categories": [],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h902",
        },
        {
            "page_id": 342,
            "title": "Mận",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "pending",
            "infobox_type": "InfoPlant1",
            "infobox": {"Ho": "Myrtaceae", "Chi": "Syzygium", "TenCayTrong": "Mận (Roi)"},
            "categories": [],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h342",
        },
        {
            "page_id": 345,
            "title": "Mận Bắc",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "pending",
            "infobox_type": "InfoPlant1",
            "infobox": {"Ho": "Rosaceae", "Chi": "Prunus", "Loai": "Prunus salicina", "TenCayTrong": "Mận"},
            "categories": [],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h345",
        },
    ]
    text_units = [
        {"unit_id": "u:70:0000", "page_id": 70, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "GT", "clean_text": "Cây lạc tên khác là đậu phộng.", "char_start": 0, "char_end": 30, "span_hash": "s70"},
        {"unit_id": "u:708:0000", "page_id": 708, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "GT", "clean_text": "Lạc hay đậu phộng (Arachis hypogaea).", "char_start": 0, "char_end": 37, "span_hash": "s708"},
        {"unit_id": "u:89:0000", "page_id": 89, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "GT", "clean_text": "Bắp còn gọi là ngô, ưa đất phù sa.", "char_start": 0, "char_end": 34, "span_hash": "s89"},
        {"unit_id": "u:90:0000", "page_id": 90, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "GT", "clean_text": "Cây ngô (Zea mays).", "char_start": 0, "char_end": 19, "span_hash": "s90"},
        {"unit_id": "u:717:0000", "page_id": 717, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "GT", "clean_text": "Lục lạc sợi còn gọi là lưu bố mạch.", "char_start": 0, "char_end": 35, "span_hash": "s717"},
        {"unit_id": "u:901:0000", "page_id": 901, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "GT", "clean_text": "Khoai Tím Lạ đặc sản.", "char_start": 0, "char_end": 21, "span_hash": "s901"},
        {"unit_id": "u:902:0000", "page_id": 902, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "GT", "clean_text": "Củ Tím Lạ giàu dinh dưỡng.", "char_start": 0, "char_end": 26, "span_hash": "s902"},
        {"unit_id": "u:342:0000", "page_id": 342, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "GT", "clean_text": "Cây mận roi miền Nam.", "char_start": 0, "char_end": 22, "span_hash": "s342"},
        {"unit_id": "u:345:0000", "page_id": 345, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "GT", "clean_text": "Cây mận bắc miền Bắc.", "char_start": 0, "char_end": 22, "span_hash": "s345"},
    ]
    extracted_records = [
        {
            "block_id": "blk:89:000",
            "page_id": 89,
            "result": {
                "block_id": "blk:89:000",
                "page_id": 89,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {
                        "local_id": "e_bap",
                        "sub_label": "CayTrong",
                        "ten": "Bắp",
                        "aliases": ["Ngô", "Cây bắp", "Ngô Bắp"],
                        "evidence": [{"chunk_id": "u:89:0000", "quote": "Bắp còn gọi là ngô"}],
                    }
                ],
                "coverage": [{"chunk_id": "u:89:0000", "status": "COVERED", "extracted_ids": ["e_bap"]}],
            },
        }
    ]
    ai_clusters = [
        CropCluster(
            canonical_ten="Khoai Tím Lạ",
            member_keys=["crop:khoai_tim_la:dioscorea", "crop:cu_tim_la:unknown"],
            cach_goi=["Củ Tím Lạ"],
            rationale="Tên gọi khác nhau của cùng 1 cây mới chưa có trong danh sách",
        )
    ]

    bundle = assemble_graph_bundle(pages_meta, text_units, extracted_records, ai_crop_clusters=ai_clusters)
    crops_by_key = {c["crop_key"]: c for c in bundle.crops}

    # 1) Lạc (pid=70) và Lạc/Đậu phộng (pid=708) gộp thành ĐÚNG 1 node CayTrong theo Arachis hypogaea + overlap tên
    lac_nodes = [c for c in bundle.crops if c["ten"] == "Lạc"]
    assert len(lac_nodes) == 1
    assert "Đậu phộng" in lac_nodes[0]["cach_goi"]
    assert "Lạc/Đậu phộng" in lac_nodes[0]["cach_goi"]
    assert "Các cách gọi khác:" in lac_nodes[0]["mo_ta"]

    # 2) Kỹ thuật ngô bắp + Ngô Bắp + LLM aliases ["Ngô", "Cây bắp"] tự gộp KHÔNG CẦN whitelist
    ngo_nodes = [c for c in bundle.crops if "Ngô" in c["ten"] or "Ngô" in c["cach_goi"]]
    assert len(ngo_nodes) == 1
    assert {"Bắp", "Cây bắp"}.issubset(set(ngo_nodes[0]["cach_goi"]))

    # 3) Redirect Lưu bố mạch / Sunhemp tự gắn alias vào Lục lạc sợi
    ll_nodes = [c for c in bundle.crops if c["ten"] == "Lục lạc sợi"]
    assert len(ll_nodes) == 1
    assert {"Lưu bố mạch", "Sunhemp"}.issubset(set(ll_nodes[0]["cach_goi"]))

    # 4) Cây lạ hoàn toàn ("Khoai Tím Lạ" + "Củ Tím Lạ") được AI gộp 1 node kèm cach_goi và mo_ta
    unseen = [c for c in bundle.crops if c["ten"] == "Khoai Tím Lạ"]
    assert len(unseen) == 1
    assert "Củ Tím Lạ" in unseen[0]["cach_goi"]
    assert "Các cách gọi khác: Củ Tím Lạ." in unseen[0]["mo_ta"]

    # 5) Rào chắn Họ thực vật (Family Homonym Barrier): Mận (Myrtaceae) vs Mận Bắc (Rosaceae) KHÔNG BAO GIỜ gộp dù chung alias "Mận"
    man_nodes = [c for c in crops_by_key.values() if "Mận" in c["ten"] or "Mận" in c["cach_goi"]]
    assert len(man_nodes) == 2
    assert all("Mận" in [m["ten"], *m["cach_goi"]] for m in man_nodes)


def test_chua_hoat_chat_uses_ai_canonical_product_key_and_loader_preserves_cach_goi_mo_ta():
    from wikicrop_kg.graph.neo4j_loader import Neo4jV51Loader

    pages_meta = [
        {
            "page_id": 62,
            "title": "Lúa",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoPlant1",
            "infobox": {"Bo": "Poales", "Ho": "Poaceae", "Chi": "Oryza", "Loai": "Oryza sativa"},
            "categories": [],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": ["4530"],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h62",
        }
    ]
    text_units = [
        {
            "unit_id": "u:62:0000",
            "page_id": 62,
            "order_index": 0,
            "chunk_kind": "prose_section",
            "heading_path": "Sâu bệnh",
            "clean_text": "Bệnh đạo ôn trị bằng thuốc Beam 75 WP chứa hoạt chất Tricyclazole.",
            "char_start": 0,
            "char_end": 65,
            "span_hash": "s62",
        }
    ]
    extracted_records = [
        {
            "block_id": "blk:62:000",
            "page_id": 62,
            "result": {
                "block_id": "blk:62:000",
                "page_id": 62,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {
                        "local_id": "e_lua",
                        "sub_label": "CayTrong",
                        "ten": "Lúa",
                        "evidence": [{"chunk_id": "u:62:0000", "quote": "Bệnh đạo ôn"}],
                    }
                ],
                "pesticide_guidances": [
                    {
                        "local_id": "p1",
                        "subject_local_id": "e_lua",
                        "target_pest_names": ["Bệnh đạo ôn"],
                        "product_names": ["Beam 75 WP"],
                        "active_ingredient_names": ["Tricyclazole"],
                        "generic_untargeted": False,
                        "evidence": [{"chunk_id": "u:62:0000", "quote": "Beam 75 WP chứa hoạt chất Tricyclazole"}],
                    }
                ],
                "coverage": [{"chunk_id": "u:62:0000", "status": "COVERED", "extracted_ids": ["e_lua", "p1"]}],
            },
        }
    ]
    ai_concept_map = {
        ("SanPhamVatTu", "beam_75_wp"): {
            "ten_chuan": "Beam 75WP",
            "cach_goi": ["Beam 75 WP"],
            "canonical_unit": "",
            "scale_type": "nominal",
        }
    }

    bundle = assemble_graph_bundle(
        pages_meta,
        text_units,
        extracted_records,
        ai_concept_map=ai_concept_map,
    )
    prod_concepts = [c for c in bundle.concepts if c["sub_label"] == "SanPhamVatTu"]
    assert len(prod_concepts) == 1
    assert prod_concepts[0]["concept_key"] == "sanphamvattu:beam_75wp"
    assert "Beam 75 WP" in prod_concepts[0]["aliases"]

    chua_edges = [e for e in bundle.edges if e["rel_type"] == "CHUA_HOAT_CHAT"]
    assert len(chua_edges) == 1
    assert chua_edges[0]["src_key"] == "sanphamvattu:beam_75wp"

    # Kiểm tra Neo4jV51Loader.load_bundle giữ nguyên cach_goi và mo_ta trên :KhaiNiemMien
    captured_concept_rows: list[dict] = []

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, query, **params):
            if "MERGE (n:KhaiNiemMien" in query and "SET n:SanPhamVatTu" in query:
                captured_concept_rows.extend(params.get("rows", []))

    class FakeDriver:
        def session(self, database=None):
            return FakeSession()

    loader = object.__new__(Neo4jV51Loader)
    loader.uri = "bolt://fake"
    loader.user = "neo4j"
    loader.password = "fake"
    loader.database = "neo4j"
    loader.driver = FakeDriver()

    loader.load_bundle(bundle)
    assert len(captured_concept_rows) == 1
    row = captured_concept_rows[0]
    assert row["concept_key"] == "sanphamvattu:beam_75wp"
    assert "Beam 75 WP" in row["cach_goi"]
    assert "Các cách gọi khác:" in row["mo_ta"]


def test_audit_regressions_canonical_query_multispecies_ai_non_crop_guide_and_span_merge(tmp_path):
    from wikicrop_kg.canonicalize.ai_canonicalizer import AiCanonicalizer, CropCluster
    from wikicrop_kg.graph.neo4j_loader import (
        Neo4jV51Loader,
        run_ai_canonicalization_pass,
    )

    # 1) REQ-07: QUERY_VARIETY_BY_TRAIT_RANGE bắt buộc lọc canonical
    assert "unit_conversion_status = 'canonical'" in QUERY_VARIETY_BY_TRAIT_RANGE

    # 2) REQ-05, REQ-06, REQ-10: Dừa vs Dứa tách biệt; non_crop_guide thành NhomCay; AI gộp cùng họ khác loài
    pages_meta = [
        {"page_id": 30, "title": "Dừa", "page_type": "taxon_or_crop", "infobox_type": "InfoPlant1", "infobox": {"Ho": "Arecaceae", "Chi": "Cocos", "TenLoai": "Cocos nucifera"}, "categories": [], "resolved_links": [], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": None, "page_hash": "h30"},
        {"page_id": 384, "title": "Khóm / Dứa", "page_type": "taxon_or_crop", "infobox_type": "InfoPlant1", "infobox": {"Ho": "Bromeliaceae", "Chi": "Ananas", "TenLoai": "Ananas comosus"}, "categories": [], "resolved_links": [], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": None, "page_hash": "h384"},
        {"page_id": 51, "title": "Cam Sành", "page_type": "taxon_or_crop", "infobox_type": "InfoPlant1", "infobox": {"Ho": "Rutaceae", "Chi": "Citrus", "TenLoai": "Citrus nobilis"}, "categories": [], "resolved_links": [], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": None, "page_hash": "h51"},
        {"page_id": 52, "title": "Cam Xoàn", "page_type": "taxon_or_crop", "infobox_type": "InfoPlant1", "infobox": {"Ho": "Rutaceae", "Chi": "Citrus", "TenLoai": "Citrus sinensis"}, "categories": [], "resolved_links": [], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": "999", "page_hash": "h52"},
        {"page_id": 188, "title": "MỘT SỐ BIỆN PHÁP HOA KIỂNG TẾT", "page_type": "non_crop_guide", "infobox_type": None, "infobox": {}, "categories": [], "resolved_links": [], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": None, "page_hash": "h188"},
    ]
    text_units = [
        {"unit_id": "u:30:0000", "page_id": 30, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "GT", "clean_text": "Cây dừa bến tre. Dừa uống nước.", "char_start": 0, "char_end": 30, "span_hash": "s30"},
        {"unit_id": "u:384:0000", "page_id": 384, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "GT", "clean_text": "Khóm còn gọi là Dứa.", "char_start": 0, "char_end": 21, "span_hash": "s384"},
        {"unit_id": "u:188:0000", "page_id": 188, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "GT", "clean_text": "Chăm sóc hoa mai nở đúng Tết.", "char_start": 0, "char_end": 29, "span_hash": "s188"},
    ]
    extracted_records = [
        {
            "block_id": "blk:30:000",
            "page_id": 30,
            "result": {
                "block_id": "blk:30:000",
                "page_id": 30,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "e1", "sub_label": "CayTrong", "ten": "Dừa", "evidence": [{"chunk_id": "u:30:0000", "quote": "Cây dừa"}]},
                    {"local_id": "e2", "sub_label": "CongDungSanPham", "ten": "uống nước", "evidence": [{"chunk_id": "u:30:0000", "quote": "uống nước"}]},
                ],
                "direct_relations": [
                    {"local_id": "r1", "source_local_id": "e1", "rel_type": "DUNG_DE", "target_local_id": "e2", "evidence": [{"chunk_id": "u:30:0000", "quote": "Cây dừa bến tre"}]},
                    {"local_id": "r2", "source_local_id": "e1", "rel_type": "DUNG_DE", "target_local_id": "e2", "evidence": [{"chunk_id": "u:30:0000", "quote": "Dừa uống nước"}]},
                ],
                "coverage": [{"chunk_id": "u:30:0000", "status": "COVERED", "extracted_ids": ["e1", "e2", "r1", "r2"]}],
            },
        }
    ]

    bundle = assemble_graph_bundle(
        pages_meta,
        text_units,
        extracted_records,
        ai_crop_clusters=[
            CropCluster(
                canonical_ten="Cam",
                member_keys=["crop:cam_sanh:citrus_nobilis", "crop:cam_xoan:citrus_sinensis"],
                cach_goi=["Cam Sành", "Cam Xoàn"],
            )
        ],
    )
    # pid=188 không tạo CayTrong giả, đi qua NhomCay
    assert not any("hoa_kieng" in c["crop_key"] for c in bundle.crops)
    assert any(g["key"] == "group:hoa_kieng" for g in bundle.crop_groups)
    # Dừa và Khóm / Dứa không bao giờ gộp
    assert any(c["ten"] == "Dừa" for c in bundle.crops)
    assert any(c["ten"] == "Khóm" for c in bundle.crops)
    # Cam Sành & Cam Xoàn cùng họ Rutaceae được AI gộp 1 node
    cam_nodes = [c for c in bundle.crops if "Cam" in c["ten"] or "Cam Sành" in c["cach_goi"]]
    assert len(cam_nodes) == 1

    # 3) REQ-06: run_ai_canonicalization_pass truyền đúng ho cho mọi prelim crop
    captured_candidates: list[dict] = []

    class InspectPort:
        model_name = "gemini-4-hydrogen-medium"

        def extract_raw(self, prompt, system_prompt, schema, **kwargs):
            import json

            obj = json.loads(prompt)
            if isinstance(obj, list) and obj and "candidate_key" in obj[0]:
                captured_candidates.extend(obj)
                return json.dumps({"clusters": []}), 10, 10, self.model_name
            if isinstance(obj, dict) and "items" in obj:
                return json.dumps({"clusters": []}), 10, 10, self.model_name
            return json.dumps({"anomalies": []}), 10, 10, self.model_name

    canon = AiCanonicalizer(transport=InspectPort(), cache_path=tmp_path / "ai_pass.sqlite")
    run_ai_canonicalization_pass(pages_meta, text_units, extracted_records, canonicalizer=canon)
    canon.close()
    dua_cand = next(c for c in captured_candidates if c["candidate_key"] == "crop:dua:cocos_nucifera")
    assert dua_cand["ho"] == "Arecaceae"

    # 4) REQ-08 & REQ-11: Neo4jV51Loader MERGE cạnh có span_hash theo span_hash & clear_database drop vector index
    queries_run: list[str] = []
    span_rows: list[dict] = []

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, query, **params):
            queries_run.append(query)
            if "DUNG_DE" in query:
                span_rows.extend(params.get("rows", []))

    class FakeDriver:
        def session(self, database=None):
            return FakeSession()

    loader = object.__new__(Neo4jV51Loader)
    loader.uri = "bolt://fake"
    loader.user = "neo4j"
    loader.password = "fake"
    loader.database = "neo4j"
    loader.driver = FakeDriver()

    loader.clear_database()
    assert any("DROP INDEX doan_van_embedding_index IF EXISTS" in q for q in queries_run)

    loader.load_bundle(bundle)
    assert any("MERGE (a)-[rel:DUNG_DE]->(b)" in q for q in queries_run)
    assert len(span_rows) == 1 and span_rows[0]["props"]["evidence_count"] == 2 and len(span_rows[0]["props"]["evidence_span_hashes"]) == 2


def test_local_transformers_embedder_e5_prefixes_pooling_and_dynamic_vector_index_dim(monkeypatch):
    import math
    from types import SimpleNamespace

    import pytest
    import torch

    from wikicrop_kg.graph.embeddings import (
        LocalTransformersEmbedder,
        build_passage_embedder,
    )
    from wikicrop_kg.graph.neo4j_loader import Neo4jV51Loader

    seen_inputs: list[str] = []

    def fake_tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt"):
        seen_inputs.extend(texts)
        bs = len(texts)
        return {
            "input_ids": torch.ones((bs, 3), dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 0]] * bs, dtype=torch.long),
        }

    class FakeModel:
        config = SimpleNamespace(hidden_size=4)

        def to(self, _dev):
            return self

        def eval(self):
            return self

        def __call__(self, input_ids, attention_mask):
            bs = input_ids.shape[0]
            hidden = torch.tensor([[[1.0, 2.0, 0.0, 0.0], [3.0, 4.0, 0.0, 0.0], [99.0, 99.0, 99.0, 99.0]]] * bs)
            return SimpleNamespace(last_hidden_state=hidden)

    emb = LocalTransformersEmbedder(
        "intfloat/multilingual-e5-small",
        device="cpu",
        tokenizer=fake_tokenizer,
        model=FakeModel(),
    )
    p_vecs = emb.embed_passages(["Cây lúa chịu hạn tốt."])
    q_vec = emb.embed_query("chống chịu khô hạn")
    assert seen_inputs == ["passage: Cây lúa chịu hạn tốt.", "query: chống chịu khô hạn"]
    assert len(p_vecs[0]) == 4
    # Masked token index 2 (99.0) must be ignored by attention_mask pooling, and L2 norm == 1.0
    assert p_vecs[0][2] == 0.0 and p_vecs[0][3] == 0.0
    assert math.isclose(math.sqrt(sum(x * x for x in q_vec)), 1.0, abs_tol=1e-4)

    # build_passage_embedder('hash') returns 384-dim batch fn; 'transformers' fails loudly when unavailable
    hash_fn, backend_used, dim_used = build_passage_embedder("hash", dim=128)
    assert backend_used == "hash" and dim_used == 128
    assert len(hash_fn(["Lúa ST25"])[0]) == 128

    def fail_init(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr("wikicrop_kg.graph.embeddings.LocalTransformersEmbedder", fail_init)
    with pytest.raises(RuntimeError, match="Không thể tải model embedding"):
        build_passage_embedder("transformers", "intfloat/multilingual-e5-small")

    # assemble_graph_bundle(embed_batch_fn=...) + Neo4jV51Loader propagates dynamic 768-dim to CREATE VECTOR INDEX
    pages_meta = [{"page_id": 62, "title": "Lúa", "page_type": "taxon_or_crop", "wiki_approval_status": "approved_current", "infobox_type": "InfoPlant1", "infobox": {"Bo": "Poales", "Ho": "Poaceae", "Chi": "Oryza", "Loai": "Oryza sativa"}, "categories": [], "resolved_links": [], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": None, "page_hash": "h62"}]
    units = [{"unit_id": "u:62:0000", "page_id": 62, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "GT", "clean_text": "Lúa ST25.", "char_start": 0, "char_end": 9, "span_hash": "s62"}]
    bundle_768 = assemble_graph_bundle(pages_meta, units, [], embed_batch_fn=lambda xs: [[0.5] * 768 for _ in xs], embedding_dim=768)
    assert len(bundle_768.text_units[0]["embedding"]) == 768

    schema_queries: list[str] = []

    class CapSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, query, **params):
            schema_queries.append(query)

    class CapDriver:
        def session(self, database=None):
            return CapSession()

    loader = object.__new__(Neo4jV51Loader)
    loader.uri = "bolt://fake"
    loader.user = "neo4j"
    loader.password = "fake"
    loader.database = "neo4j"
    loader.driver = CapDriver()
    loader.load_bundle(bundle_768)
    assert any("`vector.dimensions`: 768" in q for q in schema_queries)


def test_stage6_community_detection_ai_grounding_critic_and_neo4j_schema(tmp_path):
    import json

    from wikicrop_kg.canonicalize.ai_canonicalizer import AiCanonicalizer
    from wikicrop_kg.graph.community_builder import (
        build_and_attach_communities,
        detect_graph_communities,
    )
    from wikicrop_kg.graph.neo4j_loader import Neo4jV51Loader
    from wikicrop_kg.graph.queries import QUERY_GLOBAL_GRAPHRAG_COMMUNITIES

    assert "cong_dong_embedding_index" in QUERY_GLOBAL_GRAPHRAG_COMMUNITIES

    pages_meta = [
        {"page_id": 62, "title": "Lúa", "page_type": "taxon_or_crop", "wiki_approval_status": "approved_current", "infobox_type": "InfoPlant1", "infobox": {"Bo": "Poales", "Ho": "Poaceae", "Chi": "Oryza", "Loai": "Oryza sativa"}, "categories": [], "resolved_links": [], "unresolved_redlinks": [], "ncbi_txids": ["4530"], "morphology_ids": [], "plantdb_id": None, "page_hash": "h62"},
        {"page_id": 200, "title": "Lúa ST25", "page_type": "taxon_or_crop", "wiki_approval_status": "approved_current", "infobox_type": "InfoCropPlant", "infobox": {"Bo": "Poales", "Ho": "Poaceae", "Chi": "Oryza", "TenLoai": "Oryza sativa"}, "categories": [], "resolved_links": ["Lúa"], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": "1162", "page_hash": "h200"},
        {"page_id": 30, "title": "Dừa", "page_type": "taxon_or_crop", "wiki_approval_status": "approved_current", "infobox_type": "InfoPlant1", "infobox": {"Bo": "Arecales", "Ho": "Arecaceae", "Chi": "Cocos", "TenLoai": "Cocos nucifera"}, "categories": [], "resolved_links": [], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": None, "page_hash": "h30"},
    ]
    text_units = [
        {"unit_id": "u:62:0000", "page_id": 62, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "GT", "clean_text": "Cây lúa nước.", "char_start": 0, "char_end": 13, "span_hash": "s62"},
        {"unit_id": "u:200:0000", "page_id": 200, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "GT", "clean_text": "Lúa ST25 kháng rầy nâu.", "char_start": 0, "char_end": 23, "span_hash": "s200"},
        {"unit_id": "u:30:0000", "page_id": 30, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "GT", "clean_text": "Cây dừa bến tre.", "char_start": 0, "char_end": 16, "span_hash": "s30"},
    ]
    bundle = assemble_graph_bundle(pages_meta, text_units, [])

    # 1) Bỏ hub taxon:plantae khi phân cụm -> tách thành >= 2 cộng đồng riêng biệt (Lúa vs Dừa)
    detected = detect_graph_communities(bundle)
    l0 = [c for c in detected if c["level"] == 0]
    assert len(l0) >= 2

    # 2) AI summary + Grounding Critic sửa báo cáo bịa thông tin
    class CommunityCriticPort:
        model_name = "gemini-4-hydrogen-medium"

        def extract_raw(self, prompt, system_prompt, schema, **kwargs):
            obj = json.loads(prompt)
            if "Kiểm toán viên Grounding" in system_prompt:
                rep = obj["proposed_report"]
                if "THUOC_BIA" in rep["tom_tat"]:
                    return json.dumps({
                        "verdict": "NEEDS_REVISION",
                        "unsupported_claims": ["THUOC_BIA không có trong dữ liệu cộng đồng"],
                        "missing_highlights": [],
                    }, ensure_ascii=False), 10, 10, self.model_name
                return json.dumps({"verdict": "PASS"}, ensure_ascii=False), 10, 10, self.model_name

            if "audit_feedback" in obj:
                crops = obj["community_context"].get("crops") or ["Cộng đồng"]
                return json.dumps({
                    "tieu_de": f"Cụm {crops[0]}",
                    "tom_tat": f"Tóm tắt đã kiểm chứng cho {', '.join(crops)}.",
                    "diem_noi_bat": crops,
                    "sau_benh_chinh": [],
                    "ky_thuat_chinh": [],
                    "do_quan_trong": 7.5,
                }, ensure_ascii=False), 10, 10, self.model_name

            crops = obj.get("crops") or ["Cộng đồng"]
            return json.dumps({
                "tieu_de": f"Cụm {crops[0]}",
                "tom_tat": f"Nêu {', '.join(crops)} và THUOC_BIA không có thật.",
                "diem_noi_bat": crops,
                "sau_benh_chinh": [],
                "ky_thuat_chinh": [],
                "do_quan_trong": 7.0,
            }, ensure_ascii=False), 10, 10, self.model_name

    canon = AiCanonicalizer(transport=CommunityCriticPort(), cache_path=tmp_path / "comm.sqlite")
    communities = build_and_attach_communities(bundle, canonicalizer=canon, use_ai_summary=True, max_critique_rounds=1)
    canon.close()

    assert len(communities) >= 2
    assert all("THUOC_BIA" not in c["tom_tat"] for c in communities)
    assert any(e["rel_type"] == "TOM_TAT" and e["src_label"] == "CongDong" for e in bundle.edges)

    # 3) Neo4jV51Loader tạo & dọn schema CongDong sạch sẽ
    queries_run: list[str] = []

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, query, **params):
            queries_run.append(query)

    class FakeDriver:
        def session(self, database=None):
            return FakeSession()

    loader = object.__new__(Neo4jV51Loader)
    loader.uri = "bolt://fake"
    loader.user = "neo4j"
    loader.password = "fake"
    loader.database = "neo4j"
    loader.driver = FakeDriver()

    loader.clear_database()
    assert any("DROP INDEX cong_dong_embedding_index IF EXISTS" in q for q in queries_run)

    stats = loader.load_bundle(bundle)
    assert stats["communities"] == len(communities)
    assert any("MERGE (n:CongDong {community_key: r.community_key})" in q for q in queries_run)
    assert any("cong_dong_embedding_index" in q for q in queries_run)


def test_dedup_taxon_ranks_cross_label_varieties_groups_and_clause_guard():
    pages_meta = [
        {"page_id": 2, "title": "Bưởi", "page_type": "taxon_or_crop", "wiki_approval_status": "approved_current", "infobox_type": "InfoPlant1", "infobox": {"Bo": "Sapindales", "Ho": "Rutaceae", "Chi": "Citrus", "TenLoai": "Citrus maxima", "NhomCay": "Cây có múi"}, "categories": [], "resolved_links": [], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": None, "page_hash": "h2"},
        {"page_id": 62, "title": "Lúa", "page_type": "taxon_or_crop", "wiki_approval_status": "approved_current", "infobox_type": "InfoPlant1", "infobox": {"Bo": "Poales", "Ho": "Poaceae", "Chi": "Oryza", "Loai": "Oryza sativa"}, "categories": [], "resolved_links": [], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": None, "page_hash": "h62"},
        {"page_id": 66, "title": "Lúa OM5451", "page_type": "taxon_or_crop", "wiki_approval_status": "approved_current", "infobox_type": "InfoCropPlant", "infobox": {"Bo": "Poales", "Ho": "Poaceae", "Chi": "Oryza", "TenLoai": "Oryza sativa"}, "categories": [], "resolved_links": ["Lúa"], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": None, "page_hash": "h66"},
    ]
    text_units = [
        {
            "unit_id": "u:2:0000",
            "page_id": 2,
            "order_index": 0,
            "chunk_kind": "prose_section",
            "heading_path": "KT",
            "clean_text": "Bưởi thuộc nhóm cây có múi (Rutaceae, Citrus). Trồng xen Bình linh chắn gió, bón P205 và P2O5. Phun Virtako 40 WG và Virtako 40WG khi chín hoặc giai đoạn sau khi thu hoạch. Nếu cây được trồng từ hạt và 28-29 tuần sau khi đậu quả thì chú ý rễ.",
            "char_start": 0,
            "char_end": 260,
            "span_hash": "s2",
        },
        {
            "unit_id": "u:62:0000",
            "page_id": 62,
            "order_index": 0,
            "chunk_kind": "prose_section",
            "heading_path": "DS",
            "clean_text": "Giống Lúa OM5451 và Jasmine 85 cùng Lúa Jasmine 85 phổ biến ở ĐBSCL.",
            "char_start": 0,
            "char_end": 70,
            "span_hash": "s62",
        },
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
                    {"local_id": "tx1", "sub_label": "PhanLoaiSinhHoc", "ten": "Rutaceae", "attributes": {}, "evidence": [{"chunk_id": "u:2:0000", "quote": "Rutaceae"}]},
                    {"local_id": "tx2", "sub_label": "PhanLoaiSinhHoc", "ten": "Citrus", "attributes": {}, "evidence": [{"chunk_id": "u:2:0000", "quote": "Citrus"}]},
                    {"local_id": "grp1", "sub_label": "NhomCay", "ten": "nhóm cây có múi", "evidence": [{"chunk_id": "u:2:0000", "quote": "nhóm cây có múi"}]},
                    {"local_id": "crop_bl", "sub_label": "CayTrong", "ten": "Bình linh", "evidence": [{"chunk_id": "u:2:0000", "quote": "Bình linh"}]},
                    {"local_id": "act_p", "sub_label": "HoatChatDuongChat", "ten": "P2O5", "evidence": [{"chunk_id": "u:2:0000", "quote": "P2O5"}]},
                    {"local_id": "prod1", "sub_label": "SanPhamVatTu", "ten": "Virtako 40 WG", "evidence": [{"chunk_id": "u:2:0000", "quote": "Virtako 40 WG"}]},
                    {"local_id": "prod2", "sub_label": "SanPhamVatTu", "ten": "Virtako 40WG", "evidence": [{"chunk_id": "u:2:0000", "quote": "Virtako 40WG"}]},
                    {"local_id": "cond_long", "sub_label": "DieuKienMoiTruong", "ten": "Nếu cây được trồng từ hạt", "evidence": [{"chunk_id": "u:2:0000", "quote": "Nếu cây được trồng từ hạt"}]},
                    {"local_id": "stg_long", "sub_label": "GiaiDoanSinhTruong", "ten": "28-29 tuần sau khi đậu quả", "evidence": [{"chunk_id": "u:2:0000", "quote": "28-29 tuần sau khi đậu quả"}]},
                    {"local_id": "stg_short1", "sub_label": "GiaiDoanSinhTruong", "ten": "khi chín", "evidence": [{"chunk_id": "u:2:0000", "quote": "khi chín"}]},
                    {"local_id": "stg_short2", "sub_label": "GiaiDoanSinhTruong", "ten": "giai đoạn sau khi thu hoạch", "evidence": [{"chunk_id": "u:2:0000", "quote": "giai đoạn sau khi thu hoạch"}]},
                ],
                "cultivation_steps": [
                    {
                        "local_id": "s1",
                        "subject_local_id": "e_buoi",
                        "phase": "cham_soc",
                        "summary": "Bón P205 và trồng xen Bình linh chắn gió.",
                        "stage_name": "28-29 tuần sau khi đậu quả",
                        "input_names": ["P205", "Bình linh"],
                        "condition_names": ["Nếu cây được trồng từ hạt"],
                        "evidence": [{"chunk_id": "u:2:0000", "quote": "Trồng xen Bình linh chắn gió, bón P205 và P2O5"}],
                    }
                ],
                "coverage": [{"chunk_id": "u:2:0000", "status": "COVERED", "extracted_ids": ["tx1", "tx2", "grp1", "crop_bl", "act_p", "prod1", "prod2", "s1"]}],
            },
        },
        {
            "block_id": "blk:62:000",
            "page_id": 62,
            "result": {
                "block_id": "blk:62:000",
                "page_id": 62,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "v1", "sub_label": "GiongCay", "ten": "Giống Lúa OM5451", "evidence": [{"chunk_id": "u:62:0000", "quote": "Giống Lúa OM5451"}]},
                    {"local_id": "v2", "sub_label": "GiongCay", "ten": "Jasmine 85", "evidence": [{"chunk_id": "u:62:0000", "quote": "Jasmine 85"}]},
                    {"local_id": "v3", "sub_label": "GiongCay", "ten": "Lúa Jasmine 85", "evidence": [{"chunk_id": "u:62:0000", "quote": "Lúa Jasmine 85"}]},
                ],
                "coverage": [{"chunk_id": "u:62:0000", "status": "COVERED", "extracted_ids": ["v1", "v2", "v3"]}],
            },
        },
    ]

    bundle = assemble_graph_bundle(pages_meta, text_units, extracted_records)

    # 1) PhanLoaiSinhHoc không tạo nút taxon:loai:rutaceae hay taxon:loai:citrus trùng
    taxon_keys = {t["taxon_key"] for t in bundle.taxa}
    assert "taxon:ho:rutaceae" in taxon_keys and "taxon:loai:rutaceae" not in taxon_keys
    assert "taxon:chi:citrus" in taxon_keys and "taxon:loai:citrus" not in taxon_keys

    # 2) NhomCay bỏ tiền tố 'nhóm ' gộp làm 1
    assert len(bundle.crop_groups) == 1

    # 3) GiongCay gộp 'Giống Lúa OM5451' vào 'Lúa OM5451', 'Jasmine 85' + 'Lúa Jasmine 85' vào 1 nút
    var_keys = {v["variety_key"] for v in bundle.varieties}
    assert var_keys == {"variety:lua:lua_om5451", "variety:lua:jasmine_85"}

    # 4) Không đúc SanPhamVatTu cho P205/P2O5 hoặc Bình linh; Virtako 40 WG & Virtako 40WG gộp thành 1
    sp_names = [c["ten"] for c in bundle.concepts if c["sub_label"] == "SanPhamVatTu"]
    hc_names = [c["ten"] for c in bundle.concepts if c["sub_label"] == "HoatChatDuongChat"]
    assert sp_names == ["Virtako 40WG"]
    assert hc_names == ["P2O5"]

    # 5) Mệnh đề dài bị chặn khỏi DieuKienMoiTruong & GiaiDoanSinhTruong nhưng vẫn giữ note trên fact
    cond_names = [c["ten"] for c in bundle.concepts if c["sub_label"] == "DieuKienMoiTruong"]
    stg_names = [c["ten"] for c in bundle.concepts if c["sub_label"] == "GiaiDoanSinhTruong"]
    assert cond_names == []
    assert "28-29 tuần sau khi đậu quả" not in stg_names
    assert bundle.cultivation_steps[0]["stage_note"] == "28-29 tuần sau khi đậu quả"
    assert bundle.cultivation_steps[0]["condition_notes"] == ["Nếu cây được trồng từ hạt"]

    # 6) Kiểm tra 0 cạnh treo (dangling edges) và 0 nút thực thể cô lập
    all_keys = (
        {p["page_id"] for p in bundle.pages}
        | {u["unit_id"] for u in bundle.text_units}
        | {r["run_id"] for r in bundle.runs}
        | {t["taxon_key"] for t in bundle.taxa}
        | {g["key"] for g in bundle.crop_groups}
        | {sg["key"] for sg in bundle.variety_subgroups}
        | {c["crop_key"] for c in bundle.crops}
        | {v["variety_key"] for v in bundle.varieties}
        | {c["concept_key"] for c in bundle.concepts}
        | {o["fact_id"] for o in bundle.observations}
        | {pg["fact_id"] for pg in bundle.pesticide_guidances}
        | {cs["fact_id"] for cs in bundle.cultivation_steps}
        | {cat["name"] for cat in bundle.categories}
    )
    for e in bundle.edges:
        assert e["src_key"] in all_keys and e["dst_key"] in all_keys


def test_domain_lcc_100_percent_anchors_isolated_part_use_islands():
    from collections import deque

    pages_meta = [
        {"page_id": 2, "title": "Bưởi", "page_type": "taxon_or_crop", "wiki_approval_status": "approved_current", "infobox_type": "InfoPlant1", "infobox": {"Ho": "Rutaceae", "Chi": "Citrus", "TenLoai": "Citrus maxima"}, "categories": [], "resolved_links": [], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": None, "page_hash": "h2"},
    ]
    text_units = [
        {"unit_id": "u:2:0000", "page_id": 2, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "CD", "clean_text": "Cùi bưởi dùng để chữa ho.", "char_start": 0, "char_end": 25, "span_hash": "s2"},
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
                    {"local_id": "p_cui", "sub_label": "BoPhanCay", "ten": "Cùi bưởi", "evidence": [{"chunk_id": "u:2:0000", "quote": "Cùi bưởi"}]},
                    {"local_id": "u_ho", "sub_label": "CongDungSanPham", "ten": "chữa ho", "evidence": [{"chunk_id": "u:2:0000", "quote": "chữa ho"}]},
                ],
                "direct_relations": [
                    {"local_id": "r1", "source_local_id": "p_cui", "rel_type": "DUNG_DE", "target_local_id": "u_ho", "evidence": [{"chunk_id": "u:2:0000", "quote": "Cùi bưởi dùng để chữa ho"}]},
                ],
                "coverage": [{"chunk_id": "u:2:0000", "status": "COVERED", "extracted_ids": ["p_cui", "u_ho", "r1"]}],
            },
        }
    ]
    bundle = assemble_graph_bundle(pages_meta, text_units, extracted_records)

    dom_keys = (
        {c["crop_key"] for c in bundle.crops}
        | {t["taxon_key"] for t in bundle.taxa}
        | {c["concept_key"] for c in bundle.concepts}
    )
    adj: dict[str, set[str]] = {k: set() for k in dom_keys}
    for e in bundle.edges:
        if e["src_key"] in adj and e["dst_key"] in adj:
            adj[e["src_key"]].add(e["dst_key"])
            adj[e["dst_key"]].add(e["src_key"])

    seen = set()
    q = deque([bundle.crops[0]["crop_key"]])
    seen.add(bundle.crops[0]["crop_key"])
    while q:
        cur = q.popleft()
        for nxt in adj[cur]:
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    assert seen == dom_keys


def test_deduplicate_exact_edges_in_graph_bundle():
    from collections import Counter

    pages_meta = [
        {"page_id": 2, "title": "Bưởi", "page_type": "taxon_or_crop", "wiki_approval_status": "approved_current", "infobox_type": "InfoPlant1", "infobox": {"Bo": "Sapindales", "Ho": "Rutaceae", "Chi": "Citrus", "TenLoai": "Citrus maxima", "NhomCay": "Cây có múi"}, "categories": [], "resolved_links": [], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": None, "page_hash": "h2"},
        {"page_id": 5, "title": "Bưởi da xanh", "page_type": "taxon_or_crop", "wiki_approval_status": "approved_current", "infobox_type": "InfoCropPlant", "infobox": {"Bo": "Sapindales", "Ho": "Rutaceae", "Chi": "Citrus", "TenLoai": "Citrus maxima", "NhomCay": "Cây có múi"}, "categories": [], "resolved_links": ["Bưởi"], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": None, "page_hash": "h5"},
    ]
    text_units = [
        {"unit_id": "u:2:0000", "page_id": 2, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "GT", "clean_text": "Bưởi.", "char_start": 0, "char_end": 5, "span_hash": "s2"},
        {"unit_id": "u:5:0000", "page_id": 5, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "GT", "clean_text": "Bưởi da xanh.", "char_start": 0, "char_end": 13, "span_hash": "s5"},
    ]
    bundle = assemble_graph_bundle(pages_meta, text_units, [])
    sigs = Counter(
        (
            e["rel_type"],
            e["src_label"],
            e["src_key"],
            e["dst_label"],
            e["dst_key"],
            str((e.get("props") or {}).get("span_hash") or ""),
            str((e.get("props") or {}).get("unit_id") or ""),
            str((e.get("props") or {}).get("quote") or ""),
        )
        for e in bundle.edges
    )
    assert all(cnt == 1 for cnt in sigs.values())


def test_f17_queries_use_unified_grounded_fact_shapes_and_search_domain_entities():
    assert "n:ThucTheCayTrong OR n:KhaiNiemMien" in QUERY_FIND_CROP_BY_ANY_NAME
    assert "AS entity_key" in QUERY_FIND_CROP_BY_ANY_NAME
    assert "AS match_score" in QUERY_FIND_CROP_BY_ANY_NAME
    assert "coalesce(f.generic_untargeted, false) = false" in QUERY_HYBRID_VECTOR_GRAPHRAG


def test_f19_key_collision_and_pairwise_compatible_crop_merge():
    from wikicrop_kg.graph.neo4j_loader import (
        _disambiguate_key,
        _merge_crops_union_find,
    )

    seen: dict[str, set[str]] = {}
    assert _disambiguate_key("crop:dua:cocos_nucifera", "dua", seen) == "crop:dua:cocos_nucifera"
    assert _disambiguate_key("crop:dua:cocos_nucifera", "dua", seen) == "crop:dua:cocos_nucifera"
    assert _disambiguate_key("crop:dua:cocos_nucifera", "dua_alt", seen).endswith("__" + __import__("hashlib").sha256(b"dua_alt").hexdigest()[:6])

    crops = {"a": {"ten": "Alpha"}, "b": {"ten": "Beta"}, "c": {"ten": "Gamma"}}
    aliases = {key: {"shared"} for key in crops}
    edges: list[dict] = []
    _merge_crops_union_find(crops, aliases, {"a": ("family_a", "species_a"), "b": ("family_b", "species_b"), "c": ("family_b", "species_b")}, edges)
    assert len(crops) == 2
    assert any("b" in e.values() and "c" in e.values() for e in edges) is False


def test_f20_taxonomy_tier1_fixed_ranks_are_read_defensively():
    from types import SimpleNamespace

    from wikicrop_kg.graph.neo4j_loader import _tier1_rank_value

    assert _tier1_rank_value(SimpleNamespace(tier1_fixes={"Bo": "Fabales"}), "Bo", "wrong") == "Fabales"
    assert _tier1_rank_value(SimpleNamespace(tier1_fixes=[{"rank": "Họ", "value": "Fabaceae"}]), "Ho", "wrong") == "Fabaceae"






def test_orderless_keys_taxonomy_aliases_and_observation_only_conditions():
    from wikicrop_kg.graph.neo4j_loader import run_ai_canonicalization_pass

    def page(pid, title, *, infobox_type="InfoPlant1", infobox=None):
        return {
            "page_id": pid,
            "title": title,
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": infobox_type,
            "infobox": infobox or {},
            "categories": [],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": f"h{pid}",
        }

    def unit(pid, text):
        return {
            "unit_id": f"u:{pid}:0000",
            "page_id": pid,
            "order_index": 0,
            "chunk_kind": "prose_section",
            "heading_path": "GT",
            "clean_text": text,
            "char_start": 0,
            "char_end": len(text),
            "span_hash": f"s{pid}",
        }

    def extraction(pid, crop_name, *, entities=None, trait_observations=None):
        result = {
            "block_id": f"blk:{pid}:000",
            "page_id": pid,
            "schema_version": "wikicrop-v5.1",
            "entities": entities or [],
            "coverage": [{"chunk_id": f"u:{pid}:0000", "status": "COVERED", "extracted_ids": [e["local_id"] for e in (entities or [])] + [o["local_id"] for o in (trait_observations or [])]}],
        }
        if trait_observations:
            result["trait_observations"] = trait_observations
        return {"block_id": f"blk:{pid}:000", "page_id": pid, "result": result}

    pages = [
        page(1, "Dứa", infobox_type="InfoCropPlant"),
        page(2, "Dừa", infobox_type="InfoCropPlant"),
    ]
    units = [unit(1, "Dứa"), unit(2, "Dừa")]
    mappings = []
    for order in ((1, 2), (2, 1)):
        bundle = assemble_graph_bundle(
            pages,
            units,
            [extraction(pid, "Dứa" if pid == 1 else "Dừa") for pid in order],
        )
        assert {"Dừa", "Dứa"}.issubset({crop["ten"] for crop in bundle.crops})
        mappings.append({crop["ten"]: crop["crop_key"] for crop in bundle.crops})
    map0, map1 = mappings
    assert map0["Dứa"] != map0["Dừa"]
    assert map0["Dứa"] == map1["Dứa"]
    assert map0["Dừa"] == map1["Dừa"]

    audit_page = page(63, "Cây hòe", infobox={"Bo": "Poaceae", "Ho": "Poaceae", "KhongPhanLoai1": "Poales"})
    alias_crop = page(64, "Bưởi Năm Roi", infobox_type="InfoCropPlant", infobox={"Ho": "Rutaceae", "TenCayTrong": "Bưởi Năm Roi / Bưởi da vàng"})
    trait_page = page(65, "Lúa", infobox_type="InfoPlant1", infobox={"Ho": "Poaceae", "Chi": "Oryza", "Loai": "Oryza sativa"})
    trait_unit = unit(65, "Lúa có năng suất trong điều kiện ngập nước.")
    audit_unit = unit(63, "Cây hòe thuộc Poales.")
    alias_unit = unit(64, "Bưởi Năm Roi.")

    class FakeCanon:
        def __init__(self):
            self.last_barrier_warnings = []
            self.page_summaries = []
            self.known_crop_names = set()

        def canonicalize_crops(self, candidates):
            return type("R", (), {"clusters": []})(), []

        def canonicalize_concepts(self, sub_label, items, *, known_crop_names=None):
            if known_crop_names:
                self.known_crop_names.update(known_crop_names)
            return {}

        def audit_taxonomy_anomalies(self, summaries):
            self.page_summaries = list(summaries)
            return []

    canon = FakeCanon()
    run_ai_canonicalization_pass(
        [audit_page, alias_crop, trait_page],
        [audit_unit, alias_unit, trait_unit],
        [
            extraction(63, "Cây hòe"),
            extraction(64, "Bưởi Năm Roi"),
            extraction(65, "Lúa", entities=[{"local_id": "t1", "sub_label": "TinhTrang", "ten": "Năng suất", "evidence": [{"chunk_id": "u:65:0000", "quote": "năng suất"}]}]),
        ],
        canonicalizer=canon,
    )
    assert next(row for row in canon.page_summaries if row["page_id"] == 63)["bo"] == "Poales"
    assert "bưởi da vàng" in canon.known_crop_names

    trait_entity = {
        "local_id": "crop_lua",
        "sub_label": "CayTrong",
        "ten": "Lúa",
        "evidence": [{"chunk_id": "u:65:0000", "quote": "Lúa"}],
    }
    cond_entity = {
        "local_id": "cond1",
        "sub_label": "DieuKienMoiTruong",
        "ten": "ngập nước",
        "evidence": [{"chunk_id": "u:65:0000", "quote": "ngập nước"}],
    }
    trait_observation = {
        "local_id": "obs1",
        "subject_local_id": "crop_lua",
        "trait_name": "Năng suất",
        "trait_category": "yield_quality",
        "raw_value": "cao",
        "unit_raw": "",
        "condition_names": ["ngập nước"],
        "evidence": [{"chunk_id": "u:65:0000", "quote": "ngập nước"}],
    }
    condition_record = extraction(65, "Lúa", entities=[trait_entity, cond_entity], trait_observations=[trait_observation])
    bundle = assemble_graph_bundle([trait_page], [trait_unit], [condition_record])
    cond_key = next(c["concept_key"] for c in bundle.concepts if c["ten"] == "ngập nước")
    assert not any(e["rel_type"] == "THICH_HOP_VOI" and e["dst_key"] == cond_key for e in bundle.edges)
    assert any(e["rel_type"] == "TRONG_DIEU_KIEN" and e["dst_key"] == cond_key for e in bundle.edges)


def test_readiness_neo4j_cypher_labels_chua_hoat_chat_cartesian_and_concept_sublabels():
    from wikicrop_kg.graph.neo4j_loader import (
        Neo4jV51Loader,
        _node_label_expr,
        assemble_graph_bundle,
    )

    assert _node_label_expr("TrieuChung") == "KhaiNiemMien:TrieuChung"
    assert _node_label_expr("QuanSatTinhTrang") == "DuKienNongHoc:QuanSatTinhTrang"
    assert _node_label_expr("CayTrong") == "CayTrong"

    pages_meta = [
        {"page_id": 4, "title": "Bưởi", "page_type": "taxon_or_crop", "wiki_approval_status": "approved_current", "infobox_type": "InfoPlant1", "infobox": {"Bo": "Sapindales", "Ho": "Rutaceae", "Chi": "Citrus", "TenLoai": "Citrus maxima"}, "categories": [], "resolved_links": [], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": None, "page_hash": "h4"},
    ]
    text_units = [
        {"unit_id": "u:4:0000", "page_id": 4, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "BVTV", "clean_text": "Nhện đỏ gây hại quả bưởi, nhiệt độ dưới 130 C hoặc dùng Aliette / Radiant trừ bọ trĩ.", "char_start": 0, "char_end": 85, "span_hash": "s4"},
    ]
    records = [
        {
            "block_id": "blk:4:000",
            "page_id": 4,
            "result": {
                "block_id": "blk:4:000",
                "page_id": 4,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "e_qua", "sub_label": "BoPhanCay", "ten": "Quả bưởi", "evidence": [{"chunk_id": "u:4:0000", "quote": "quả bưởi"}]},
                    {"local_id": "e_tr", "sub_label": "TrieuChung", "ten": "Vàng lá", "evidence": [{"chunk_id": "u:4:0000", "quote": "quả bưởi"}]},
                ],
                "trait_observations": [
                    {"local_id": "o1", "subject_local_id": "e_qua", "trait_name": "Nhiệt độ", "trait_category": "stress_resistance", "raw_value": "dưới 130 C", "unit_raw": "", "evidence": [{"chunk_id": "u:4:0000", "quote": "dưới 130 C"}]},
                ],
                "pesticide_guidances": [
                    {
                        "local_id": "pg_multi",
                        "subject_local_id": "e_qua",
                        "target_pest_names": ["Bọ trĩ"],
                        "product_names": ["Bột tỏi Well", "Radiant 60EC"],
                        "active_ingredient_names": ["Spinetoram", "Azadirachtin"],
                        "generic_untargeted": False,
                        "evidence": [{"chunk_id": "u:4:0000", "quote": "Aliette / Radiant trừ bọ trĩ"}],
                    },
                    {
                        "local_id": "pg_single",
                        "subject_local_id": "e_qua",
                        "target_pest_names": ["Bọ trĩ"],
                        "product_names": ["Regent 800WG"],
                        "active_ingredient_names": ["Fipronil"],
                        "generic_untargeted": False,
                        "evidence": [{"chunk_id": "u:4:0000", "quote": "Aliette / Radiant trừ bọ trĩ"}],
                    },
                ],
                "coverage": [{"chunk_id": "u:4:0000", "status": "COVERED", "extracted_ids": ["e_qua", "e_tr", "o1", "pg_multi", "pg_single"]}],
            },
        }
    ]
    bundle = assemble_graph_bundle(pages_meta, text_units, records, embedding_backend="hash", embedding_model="hash")

    chua_edges = [e for e in bundle.edges if e["rel_type"] == "CHUA_HOAT_CHAT"]
    assert all(e["src_key"] != "sanphamvattu:bot_toi_well" for e in chua_edges)
    assert any(e["src_key"] == "sanphamvattu:regent_800wg" and e["dst_key"] == "hoatchatduongchat:fipronil" for e in chua_edges)

    obs_edges = [e for e in bundle.edges if e["rel_type"] == "CO_QUAN_SAT"]
    assert obs_edges[0]["src_label"] == "BoPhanCay"
    assert bundle.observations[0]["trait_name"] == "Nhiệt độ"
    assert all(f.get("page_id") == 4 and f.get("block_id") == "blk:4:000" and f.get("fact_id") for f in bundle.triage_queue.tier3_blocking)
    assert bundle.runs[0]["embedding_backend"] == "hash"

    ran_queries: list[str] = []

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, query, **params):
            ran_queries.append(query)

    class FakeDriver:
        def session(self, database=None):
            return FakeSession()

        def close(self):
            pass

    loader = Neo4jV51Loader.__new__(Neo4jV51Loader)
    loader.database = "neo4j"
    loader.driver = FakeDriver()
    loader.load_bundle(bundle)
    assert ran_queries and all("::" not in q for q in ran_queries)
    assert any("KhaiNiemMien:BoPhanCay" in q and "DuKienNongHoc:QuanSatTinhTrang" in q for q in ran_queries)


def test_variety_page_reanchors_mistyped_variety_and_parent_crop_steps():
    pages_meta = [
        {
            "page_id": 10,
            "title": "Chuối",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoPlant1",
            "infobox": {"Ho": "Musaceae", "Chi": "Musa", "Loai": "Musa acuminata"},
            "categories": ["Cây ăn quả"],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h10",
        },
        {
            "page_id": 13,
            "title": "Chuối tiêu",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoCropPlant",
            "infobox": {"Ho": "Musaceae", "Chi": "Musa", "Loai": "Musa acuminata"},
            "categories": ["Giống chuối"],
            "resolved_links": ["Chuối"],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h13",
        },
        {
            "page_id": 62,
            "title": "Lúa",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoPlant1",
            "infobox": {"Ho": "Poaceae", "Chi": "Oryza", "Loai": "Oryza sativa"},
            "categories": ["Cây lương thực"],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h62",
        },
        {
            "page_id": 63,
            "title": "Lúa OM5451",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoCropPlant",
            "infobox": {"Ho": "Poaceae", "Chi": "Oryza", "Loai": "Oryza sativa"},
            "categories": ["Giống lúa"],
            "resolved_links": ["Lúa"],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h63",
        },
        {
            "page_id": 100,
            "title": "Điều",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoPlant1",
            "infobox": {"Ho": "Anacardiaceae", "Chi": "Anacardium", "Loai": "Anacardium occidentale"},
            "categories": ["Cây công nghiệp"],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h100",
        },
        {
            "page_id": 106,
            "title": "Điều ĐDH102-293",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoCropPlant",
            "infobox": {"Ho": "Anacardiaceae", "Chi": "Anacardium", "Loai": "Anacardium occidentale"},
            "categories": ["Giống điều"],
            "resolved_links": ["Điều"],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h106",
        },
    ]
    text_units = [
        {
            "unit_id": "u:10:0000",
            "page_id": 10,
            "order_index": 0,
            "chunk_kind": "prose_section",
            "heading_path": "Giới thiệu",
            "raw_wikitext": "",
            "clean_text": "Chuối là cây ăn quả nhiệt đới.",
            "char_start": 0,
            "char_end": 30,
            "span_hash": "sh10",
        },
        {
            "unit_id": "u:13:0000",
            "page_id": 13,
            "order_index": 0,
            "chunk_kind": "prose_section",
            "heading_path": "Đặc điểm",
            "raw_wikitext": "",
            "clean_text": "Chuối tiêu thích nghi tại Đồng bằng sông Hồng, thời gian sinh trưởng 12 tháng. Trồng mật độ 2000 cây/ha. Trừ sâu đục thân bằng Basudin 10H.",
            "char_start": 0,
            "char_end": 141,
            "span_hash": "sh13",
        },
        {
            "unit_id": "u:62:0000",
            "page_id": 62,
            "order_index": 0,
            "chunk_kind": "prose_section",
            "heading_path": "Giới thiệu",
            "raw_wikitext": "",
            "clean_text": "Lúa là cây lương thực chính.",
            "char_start": 0,
            "char_end": 28,
            "span_hash": "sh62",
        },
        {
            "unit_id": "u:63:0000",
            "page_id": 63,
            "order_index": 0,
            "chunk_kind": "prose_section",
            "heading_path": "Canh tác",
            "raw_wikitext": "",
            "clean_text": "Cây lúa cần cày sâu 20-25 cm. Phòng rầy nâu bằng Chess 50WG.",
            "char_start": 0,
            "char_end": 60,
            "span_hash": "sh63",
        },
        {
            "unit_id": "u:100:0000",
            "page_id": 100,
            "order_index": 0,
            "chunk_kind": "prose_section",
            "heading_path": "Giới thiệu",
            "raw_wikitext": "",
            "clean_text": "Điều là cây công nghiệp lâu năm.",
            "char_start": 0,
            "char_end": 32,
            "span_hash": "sh100",
        },
        {
            "unit_id": "u:106:0000",
            "page_id": 106,
            "order_index": 0,
            "chunk_kind": "prose_section",
            "heading_path": "Năng suất",
            "raw_wikitext": "",
            "clean_text": "So với năng suất bình quân điều hiện nay 6,0 tạ/ha.",
            "char_start": 0,
            "char_end": 51,
            "span_hash": "sh106",
        },
    ]
    extracted_records = [
        {
            "block_id": "blk:13:000",
            "page_id": 13,
            "result": {
                "block_id": "blk:13:000",
                "page_id": 13,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "e_ct", "sub_label": "CayTrong", "ten": "Chuối tiêu", "evidence": [{"chunk_id": "u:13:0000", "quote": "Chuối tiêu"}]},
                    {"local_id": "e_var", "sub_label": "GiongCay", "ten": "Giống Chuối tiêu", "evidence": [{"chunk_id": "u:13:0000", "quote": "Chuối tiêu"}]},
                    {"local_id": "e_loc", "sub_label": "DiaDanh", "ten": "Đồng bằng sông Hồng", "evidence": [{"chunk_id": "u:13:0000", "quote": "Đồng bằng sông Hồng"}]},
                ],
                "trait_observations": [
                    {
                        "local_id": "o_ct",
                        "subject_local_id": "e_ct",
                        "trait_name": "Thời gian sinh trưởng",
                        "trait_category": "growth_duration",
                        "gia_tri_min": 12.0,
                        "gia_tri_max": 12.0,
                        "raw_value": "12",
                        "unit_raw": "tháng",
                        "evidence": [{"chunk_id": "u:13:0000", "quote": "thời gian sinh trưởng 12 tháng"}],
                    }
                ],
                "cultivation_steps": [
                    {
                        "local_id": "s_ct",
                        "subject_local_id": "e_ct",
                        "phase": "mat_do",
                        "summary": "Trồng mật độ 2000 cây/ha",
                        "evidence": [{"chunk_id": "u:13:0000", "quote": "Trồng mật độ 2000 cây/ha"}],
                    }
                ],
                "pesticide_guidances": [
                    {
                        "local_id": "p_ct",
                        "subject_local_id": "e_ct",
                        "target_pest_names": ["Sâu đục thân"],
                        "product_names": ["Basudin 10H"],
                        "active_ingredient_names": [],
                        "evidence": [{"chunk_id": "u:13:0000", "quote": "Trừ sâu đục thân bằng Basudin 10H"}],
                    }
                ],
                "direct_relations": [
                    {
                        "local_id": "r_bao",
                        "source_local_id": "e_ct",
                        "rel_type": "BAO_GOM",
                        "target_local_id": "e_var",
                        "evidence": [{"chunk_id": "u:13:0000", "quote": "Chuối tiêu"}],
                    },
                    {
                        "local_id": "r_loc",
                        "source_local_id": "e_ct",
                        "rel_type": "THICH_NGHI_TAI",
                        "target_local_id": "e_loc",
                        "evidence": [{"chunk_id": "u:13:0000", "quote": "Chuối tiêu thích nghi tại Đồng bằng sông Hồng"}],
                    },
                ],
                "coverage": [{"chunk_id": "u:13:0000", "status": "COVERED", "extracted_ids": ["e_ct", "e_var", "e_loc", "o_ct", "s_ct", "p_ct", "r_bao", "r_loc"]}],
            },
        },
        {
            "block_id": "blk:63:000",
            "page_id": 63,
            "result": {
                "block_id": "blk:63:000",
                "page_id": 63,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "e_lua", "sub_label": "CayTrong", "ten": "Cây lúa", "evidence": [{"chunk_id": "u:63:0000", "quote": "Cây lúa"}]},
                ],
                "trait_observations": [],
                "cultivation_steps": [
                    {
                        "local_id": "s_lua",
                        "subject_local_id": "e_lua",
                        "phase": "lam_dat",
                        "summary": "Cày sâu 20-25 cm",
                        "evidence": [{"chunk_id": "u:63:0000", "quote": "Cây lúa cần cày sâu 20-25 cm"}],
                    }
                ],
                "pesticide_guidances": [
                    {
                        "local_id": "p_lua",
                        "subject_local_id": "e_lua",
                        "target_pest_names": ["Rầy nâu"],
                        "product_names": ["Chess 50WG"],
                        "active_ingredient_names": [],
                        "evidence": [{"chunk_id": "u:63:0000", "quote": "Phòng rầy nâu bằng Chess 50WG"}],
                    }
                ],
                "direct_relations": [],
                "coverage": [{"chunk_id": "u:63:0000", "status": "COVERED", "extracted_ids": ["e_lua", "s_lua", "p_lua"]}],
            },
        },
        {
            "block_id": "blk:106:000",
            "page_id": 106,
            "result": {
                "block_id": "blk:106:000",
                "page_id": 106,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "e_dieu", "sub_label": "CayTrong", "ten": "Điều", "evidence": [{"chunk_id": "u:106:0000", "quote": "điều"}]},
                ],
                "trait_observations": [
                    {
                        "local_id": "o_dieu",
                        "subject_local_id": "e_dieu",
                        "trait_name": "Năng suất bình quân",
                        "trait_category": "yield_quality",
                        "gia_tri_min": 6.0,
                        "gia_tri_max": 6.0,
                        "raw_value": "6,0",
                        "unit_raw": "tạ/ha",
                        "evidence": [{"chunk_id": "u:106:0000", "quote": "năng suất bình quân điều hiện nay 6,0 tạ/ha"}],
                    }
                ],
                "cultivation_steps": [],
                "pesticide_guidances": [],
                "direct_relations": [],
                "coverage": [{"chunk_id": "u:106:0000", "status": "COVERED", "extracted_ids": ["e_dieu", "o_dieu"]}],
            },
        },
    ]

    bundle = assemble_graph_bundle(pages_meta, text_units, extracted_records, embedding_backend="hash", embedding_model="hash")

    chuoi_crop = next(c for c in bundle.crops if c["ten"] == "Chuối")
    assert "Chuối tiêu" not in chuoi_crop.get("cach_goi", [])
    chuoi_tieu_vkey = next(v["variety_key"] for v in bundle.varieties if v["ten"] == "Chuối tiêu")

    # Chuối tiêu mistyped as CayTrong must re-anchor all facts to GiongCay without self-loop
    assert any(
        e["rel_type"] == "CO_QUAN_SAT" and e["src_label"] == "GiongCay" and e["src_key"] == chuoi_tieu_vkey and e["dst_key"] == "obs:blk:13:000:o_ct"
        for e in bundle.edges
    )
    assert any(
        e["rel_type"] == "CO_BUOC_CANH_TAC" and e["src_label"] == "GiongCay" and e["src_key"] == chuoi_tieu_vkey and e["dst_key"] == "step:blk:13:000:s_ct"
        for e in bundle.edges
    )
    assert any(
        e["rel_type"] == "CO_HUONG_DAN_DAC_TRI" and e["src_label"] == "GiongCay" and e["src_key"] == chuoi_tieu_vkey and e["dst_key"] == "pest:blk:13:000:p_ct"
        for e in bundle.edges
    )
    assert any(
        e["rel_type"] == "THICH_NGHI_TAI" and e["src_label"] == "GiongCay" and e["src_key"] == chuoi_tieu_vkey
        for e in bundle.edges
    )
    assert not any(
        e["rel_type"] == "BAO_GOM" and e["src_label"] == e["dst_label"] and e["src_key"] == e["dst_key"]
        for e in bundle.edges
    )

    # Lúa OM5451 steps and pesticide guidances targeting generic CayTrong("Cây lúa") re-anchor to GiongCay
    om5451_vkey = next(v["variety_key"] for v in bundle.varieties if v["ten"] == "Lúa OM5451")
    assert any(
        e["rel_type"] == "CO_BUOC_CANH_TAC" and e["src_label"] == "GiongCay" and e["src_key"] == om5451_vkey and e["dst_key"] == "step:blk:63:000:s_lua"
        for e in bundle.edges
    )
    assert any(
        e["rel_type"] == "CO_HUONG_DAN_DAC_TRI" and e["src_label"] == "GiongCay" and e["src_key"] == om5451_vkey and e["dst_key"] == "pest:blk:63:000:p_lua"
        for e in bundle.edges
    )
    assert any(
        e["rel_type"] == "BI_HAI_BOI" and e["src_label"] == "GiongCay" and e["src_key"] == om5451_vkey
        for e in bundle.edges
    )

    # Điều ĐDH102-293 benchmark trait observation on parent crop Điều stays on CayTrong: Điều
    dieu_ckey = next(c["crop_key"] for c in bundle.crops if c["ten"] == "Điều")
    assert any(
        e["rel_type"] == "CO_QUAN_SAT" and e["src_label"] == "CayTrong" and e["src_key"] == dieu_ckey and e["dst_key"] == "obs:blk:106:000:o_dieu"
        for e in bundle.edges
    )


def test_stage5_audit_fixes_direct_relations_slash_crop_aliases_variety_codes_and_concepts():
    pages_meta = [
        {
            "page_id": 1,
            "title": "Khóm / Dứa",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoPlant1",
            "infobox": {"TenPhoBien": "Khóm / Dứa", "Chi": "Ananas", "TenLoai": "Ananas comosus"},
            "resolved_links": [],
            "categories": ["Cây ăn quả"],
            "page_hash": "h1",
        },
        {
            "page_id": 2,
            "title": "Dứa MD2",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoCropPlant",
            "infobox": {"TenGiong": "Dứa MD2", "Chi": "Ananas", "TenLoai": "Ananas comosus"},
            "resolved_links": ["Khóm / Dứa"],
            "categories": ["Giống cây"],
            "page_hash": "h2",
        },
        {
            "page_id": 3,
            "title": "Dừa",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoPlant1",
            "infobox": {"TenPhoBien": "Dừa", "Chi": "Cocos", "TenLoai": "Cocos nucifera"},
            "resolved_links": [],
            "categories": ["Cây ăn quả"],
            "page_hash": "h3",
        },
        {
            "page_id": 4,
            "title": "Dừa dứa",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoCropPlant",
            "infobox": {"TenGiong": "Dừa dứa", "TenLoai": "Dừa"},
            "resolved_links": ["Dừa"],
            "categories": ["Giống cây"],
            "page_hash": "h4",
        },
        {
            "page_id": 5,
            "title": "Mít",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoPlant1",
            "infobox": {"TenPhoBien": "Mít", "Chi": "Artocarpus", "TenLoai": "Artocarpus heterophyllus"},
            "resolved_links": [],
            "categories": ["Cây ăn quả"],
            "page_hash": "h5",
        },
        {
            "page_id": 6,
            "title": "Mít ruột đỏ",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoCropPlant",
            "infobox": {"TenGiong": "Mít ruột đỏ", "TenLoai": "Mít"},
            "resolved_links": ["Mít"],
            "categories": ["Giống cây"],
            "page_hash": "h6",
        },
        {
            "page_id": 7,
            "title": "Ổi",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoPlant1",
            "infobox": {"TenPhoBien": "Ổi", "Chi": "Psidium", "TenLoai": "Psidium guajava"},
            "resolved_links": [],
            "categories": ["Cây ăn quả"],
            "page_hash": "h7",
        },
        {
            "page_id": 8,
            "title": "Ổi ruột đỏ",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoCropPlant",
            "infobox": {"TenGiong": "Ổi ruột đỏ", "TenLoai": "Ổi"},
            "resolved_links": ["Ổi"],
            "categories": ["Giống cây"],
            "page_hash": "h8",
        },
        {
            "page_id": 9,
            "title": "Điều",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoPlant1",
            "infobox": {"TenPhoBien": "Điều", "Chi": "Anacardium", "TenLoai": "Anacardium occidentale"},
            "resolved_links": [],
            "categories": ["Cây công nghiệp"],
            "page_hash": "h9",
        },
        {
            "page_id": 10,
            "title": "Điều Ab05-08",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoCropPlant",
            "infobox": {"TenGiong": "Điều Ab05-08", "TenLoai": "Điều"},
            "resolved_links": ["Điều"],
            "categories": ["Giống cây"],
            "page_hash": "h10",
        },
        {
            "page_id": 11,
            "title": "Lúa",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoPlant1",
            "infobox": {"TenPhoBien": "Lúa", "Chi": "Oryza", "TenLoai": "Oryza sativa"},
            "resolved_links": [],
            "categories": ["Cây lương thực"],
            "page_hash": "h11",
        },
        {
            "page_id": 12,
            "title": "Lúa OM4900",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoCropPlant",
            "infobox": {"TenGiong": "Lúa OM4900", "TenLoai": "Lúa"},
            "resolved_links": ["Lúa"],
            "categories": ["Giống cây"],
            "page_hash": "h12",
        },
        {
            "page_id": 13,
            "title": "Danh sách giống điều",
            "page_type": "variety_list",
            "wiki_approval_status": "approved_current",
            "infobox_type": "none",
            "infobox": {},
            "resolved_links": ["Điều"],
            "categories": ["Danh sách giống"],
            "page_hash": "h13",
        },
        {
            "page_id": 14,
            "title": "Danh sách giống lúa",
            "page_type": "variety_list",
            "wiki_approval_status": "approved_current",
            "infobox_type": "none",
            "infobox": {},
            "resolved_links": ["Lúa"],
            "categories": ["Danh sách giống"],
            "page_hash": "h14",
        },
    ]
    text_units = [
        {"unit_id": "u:2:0000", "page_id": 2, "order_index": 0, "clean_text": "Cây dứa MD2 bị rệp sáp gây hại và chịu hạn tốt ở Tiền Giang, Viện Cây ăn quả miền Nam chọn tạo. Cây dứa có thể làm gốc ghép cho cây dứa khác. Trộn phân dứa và ruột đỏ vào hố trồng. Thân giả cao 85 cm và thân giả dùng làm thức ăn chăn nuôi. Dứa MD2 xuất xứ nhiệt đới. Nhóm dừa lùn và Dừa lùn."},
        {"unit_id": "u:13:0000", "page_id": 13, "order_index": 0, "clean_text": "Giống điều AB0508 cho năng suất cao."},
        {"unit_id": "u:14:0000", "page_id": 14, "order_index": 0, "clean_text": "Giống lúa OM 4900 thơm nhẹ."},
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
                    {"local_id": "e_cay", "sub_label": "CayTrong", "ten": "Cây dứa", "evidence": [{"chunk_id": "u:2:0000", "quote": "Cây dứa"}]},
                    {"local_id": "e_rep", "sub_label": "SauBenh", "ten": "rệp sáp", "evidence": [{"chunk_id": "u:2:0000", "quote": "rệp sáp"}]},
                    {"local_id": "e_han", "sub_label": "DieuKienMoiTruong", "ten": "chịu hạn", "evidence": [{"chunk_id": "u:2:0000", "quote": "chịu hạn"}]},
                    {"local_id": "e_loc", "sub_label": "DiaDanh", "ten": "Tiền Giang", "evidence": [{"chunk_id": "u:2:0000", "quote": "Tiền Giang"}]},
                    {"local_id": "e_org", "sub_label": "TacGiaDonVi", "ten": "Viện Cây ăn quả miền Nam", "evidence": [{"chunk_id": "u:2:0000", "quote": "Viện Cây ăn quả miền Nam"}]},
                    {"local_id": "e_giong", "sub_label": "GiongCay", "ten": "Dứa MD2", "evidence": [{"chunk_id": "u:2:0000", "quote": "MD2"}]},
                    {"local_id": "e_part", "sub_label": "BoPhanCay", "ten": "Thân giả", "evidence": [{"chunk_id": "u:2:0000", "quote": "Thân giả"}]},
                    {"local_id": "e_use", "sub_label": "CongDungSanPham", "ten": "làm thức ăn chăn nuôi", "evidence": [{"chunk_id": "u:2:0000", "quote": "làm thức ăn chăn nuôi"}]},
                    {"local_id": "e_sg1", "sub_label": "PhanNhomGiong", "ten": "Nhóm dừa lùn", "evidence": [{"chunk_id": "u:2:0000", "quote": "Nhóm dừa lùn"}]},
                    {"local_id": "e_sg2", "sub_label": "PhanNhomGiong", "ten": "Dừa lùn", "evidence": [{"chunk_id": "u:2:0000", "quote": "Dừa lùn"}]},
                    {"local_id": "e_nd", "sub_label": "DieuKienMoiTruong", "ten": "nhiệt đới", "evidence": [{"chunk_id": "u:2:0000", "quote": "nhiệt đới"}]},
                ],
                "trait_observations": [
                    {
                        "local_id": "o_part",
                        "subject_local_id": "e_part",
                        "trait_name": "Chiều cao",
                        "trait_category": "agronomic_morphology",
                        "gia_tri_min": 85.0,
                        "gia_tri_max": 85.0,
                        "raw_value": "85",
                        "unit_raw": "cm",
                        "evidence": [{"chunk_id": "u:2:0000", "quote": "Thân giả cao 85 cm"}],
                    }
                ],
                "cultivation_steps": [
                    {
                        "local_id": "s1",
                        "subject_local_id": "e_cay",
                        "phase": "bon_phan",
                        "summary": "Bón lót vào hố trồng",
                        "input_names": ["dứa", "ruột đỏ"],
                        "evidence": [{"chunk_id": "u:2:0000", "quote": "Trộn phân dứa và ruột đỏ vào hố trồng"}],
                    }
                ],
                "pesticide_guidances": [],
                "direct_relations": [
                    {
                        "local_id": "dr1",
                        "rel_type": "GAY_HAI_TREN",
                        "source_local_id": "e_rep",
                        "target_local_id": "e_cay",
                        "evidence": [{"chunk_id": "u:2:0000", "quote": "rệp sáp gây hại"}],
                    },
                    {
                        "local_id": "dr2",
                        "rel_type": "CHIU_DUOC",
                        "source_local_id": "e_cay",
                        "target_local_id": "e_han",
                        "evidence": [{"chunk_id": "u:2:0000", "quote": "chịu hạn tốt"}],
                    },
                    {
                        "local_id": "dr3",
                        "rel_type": "LAM_GOC_GHEP_CHO",
                        "source_local_id": "e_giong",
                        "target_local_id": "e_cay",
                        "evidence": [{"chunk_id": "u:2:0000", "quote": "làm gốc ghép cho cây dứa"}],
                    },
                    {
                        "local_id": "dr4",
                        "rel_type": "DUNG_DE",
                        "source_local_id": "e_part",
                        "target_local_id": "e_use",
                        "evidence": [{"chunk_id": "u:2:0000", "quote": "thân giả dùng làm thức ăn chăn nuôi"}],
                    },
                    {
                        "local_id": "dr5",
                        "rel_type": "CO_XUAT_XU_TU",
                        "source_local_id": "e_cay",
                        "target_local_id": "e_nd",
                        "evidence": [{"chunk_id": "u:2:0000", "quote": "xuất xứ nhiệt đới"}],
                    },
                    {
                        "local_id": "dr6",
                        "rel_type": "THUOC_PHAN_LOAI",
                        "source_local_id": "e_giong",
                        "target_local_id": "e_cay",
                        "evidence": [{"chunk_id": "u:2:0000", "quote": "Cây dứa MD2"}],
                    },
                ],
                "coverage": [{"chunk_id": "u:2:0000", "status": "COVERED", "extracted_ids": ["e_cay", "e_rep", "e_han", "e_nd", "e_loc", "e_org", "e_giong", "e_part", "e_use", "e_sg1", "e_sg2", "o_part", "s1", "dr1", "dr2", "dr3", "dr4", "dr5", "dr6"]}],
            },
        },
        {
            "block_id": "blk:13:000",
            "page_id": 13,
            "result": {
                "block_id": "blk:13:000",
                "page_id": 13,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "e_ab", "sub_label": "GiongCay", "ten": "AB0508", "evidence": [{"chunk_id": "u:13:0000", "quote": "AB0508"}]},
                ],
                "trait_observations": [],
                "cultivation_steps": [],
                "pesticide_guidances": [],
                "direct_relations": [],
                "coverage": [{"chunk_id": "u:13:0000", "status": "COVERED", "extracted_ids": ["e_ab"]}],
            },
        },
        {
            "block_id": "blk:14:000",
            "page_id": 14,
            "result": {
                "block_id": "blk:14:000",
                "page_id": 14,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "e_om", "sub_label": "GiongCay", "ten": "OM 4900", "evidence": [{"chunk_id": "u:14:0000", "quote": "OM 4900"}]},
                ],
                "trait_observations": [],
                "cultivation_steps": [],
                "pesticide_guidances": [],
                "direct_relations": [],
                "coverage": [{"chunk_id": "u:14:0000", "status": "COVERED", "extracted_ids": ["e_om"]}],
            },
        },
    ]

    bundle = assemble_graph_bundle(pages_meta, text_units, extracted_records, embedding_backend="hash", embedding_model="hash")

    # 1. Slash crop alias: "Cây dứa" on Dứa MD2 must resolve to Khóm (not mint :extracted crop)
    assert not any(c["crop_key"].endswith(":extracted") for c in bundle.crops)
    md2_vkey = next(v["variety_key"] for v in bundle.varieties if v["ten"] == "Dứa MD2")
    khom_ckey = next(c["crop_key"] for c in bundle.crops if c["ten"] == "Khóm")

    # 2. 22 canonical relations & variety re-anchoring (GAY_HAI_TREN -> BI_HAI_BOI, CHIU_DUOC -> THICH_HOP_VOI, LAM_GOC_GHEP_CHO keeps CayTrong)
    assert not any(e["rel_type"] in {"GAY_HAI_TREN", "CHIU_DUOC", "TRUC_THUOC", "CHONG_CHIU", "NHIEM", "TIEN_HOA_TU", "LAI_TAO_TU", "CHON_LOC_TU"} for e in bundle.edges)
    assert any(
        e["rel_type"] == "BI_HAI_BOI" and e["src_label"] == "GiongCay" and e["src_key"] == md2_vkey and e["dst_key"] == "saubenh:rep_sap"
        for e in bundle.edges
    )
    assert any(
        e["rel_type"] == "THICH_HOP_VOI" and e["src_label"] == "GiongCay" and e["src_key"] == md2_vkey and e["dst_key"] == "dieukienmoitruong:chiu_han"
        for e in bundle.edges
    )
    assert any(
        e["rel_type"] == "LAM_GOC_GHEP_CHO"
        and e["src_label"] == "GiongCay"
        and e["src_key"] == md2_vkey
        and e["dst_label"] == "CayTrong"
        and e["dst_key"] == khom_ckey
        for e in bundle.edges
    )
    # Misdirected CO_XUAT_XU_TU -> DieuKienMoiTruong becomes THICH_HOP_VOI and THUOC_PHAN_LOAI -> CayTrong becomes BAO_GOM(CayTrong -> GiongCay)
    assert any(
        e["rel_type"] == "THICH_HOP_VOI" and e["src_label"] == "GiongCay" and e["src_key"] == md2_vkey and e["dst_key"] == "dieukienmoitruong:nhiet_doi"
        for e in bundle.edges
    )
    assert not any(
        e["rel_type"] == "CO_XUAT_XU_TU" and e["dst_label"] == "DieuKienMoiTruong"
        for e in bundle.edges
    )
    assert not any(
        e["rel_type"] == "THUOC_PHAN_LOAI" and e["dst_label"] != "PhanLoaiSinhHoc"
        for e in bundle.edges
    )

    # Generic BoPhanCay ("Thân giả") re-anchors CO_QUAN_SAT and DUNG_DE back to default subject GiongCay
    assert any(
        e["rel_type"] == "CO_QUAN_SAT" and e["src_label"] == "GiongCay" and e["src_key"] == md2_vkey and e["dst_key"] == "obs:blk:2:000:o_part"
        for e in bundle.edges
    )
    assert any(
        e["rel_type"] == "DUNG_DE" and e["src_label"] == "GiongCay" and e["src_key"] == md2_vkey and e["dst_key"] == "congdungsanpham:lam_thuc_an_chan_nuoi"
        for e in bundle.edges
    )

    # PhanNhomGiong strips "Nhóm " prefix ("Nhóm dừa lùn" + "Dừa lùn" merge into 1 node)
    subgroups_dua_lun = [sg for sg in bundle.variety_subgroups if "dua_lun" in sg["key"]]
    assert len(subgroups_dua_lun) == 1 and subgroups_dua_lun[0]["ten"] == "Dừa lùn"

    # Structural invariants: 0 self-loops and 0 parallel duplicate edges of same (rel_type, src, dst)
    assert not any(e["src_label"] == e["dst_label"] and e["src_key"] == e["dst_key"] for e in bundle.edges)
    edge_pairs = [(e["rel_type"], e["src_label"], e["src_key"], e["dst_label"], e["dst_key"]) for e in bundle.edges]
    assert len(edge_pairs) == len(set(edge_pairs))

    # 3. Anti-collision in known_variety_global: "dứa" and "ruột đỏ" must NOT attach step:blk:2:000:s1 to Dừa dứa / Mít ruột đỏ / Ổi ruột đỏ
    dua_dua_vkey = next(v["variety_key"] for v in bundle.varieties if v["ten"] == "Dừa dứa")
    mit_rd_vkey = next(v["variety_key"] for v in bundle.varieties if v["ten"] == "Mít ruột đỏ")
    oi_rd_vkey = next(v["variety_key"] for v in bundle.varieties if v["ten"] == "Ổi ruột đỏ")
    step_var_links = [
        e["dst_key"]
        for e in bundle.edges
        if e["rel_type"] == "LIEN_QUAN_DEN" and e["src_label"] == "BuocCanhTac" and e["dst_label"] == "GiongCay"
    ]
    assert dua_dua_vkey not in step_var_links
    assert mit_rd_vkey not in step_var_links
    assert oi_rd_vkey not in step_var_links

    # 4. Compact variety code matching: AB0508 merges into Điều Ab05-08, OM 4900 merges into Lúa OM4900
    dieu_vars = [v for v in bundle.varieties if "ab05" in v["variety_key"]]
    lua_om_vars = [v for v in bundle.varieties if "4900" in v["variety_key"]]
    assert len(dieu_vars) == 1
    assert len(lua_om_vars) == 1

    # 5. Standalone concept semantic links restored (not fallen back to inferred_page_context=True)
    assert any(
        e["rel_type"] == "THICH_NGHI_TAI"
        and e["src_label"] == "GiongCay"
        and e["src_key"] == md2_vkey
        and e["dst_key"] == "diadanh:tien_giang"
        and e.get("props", {}).get("quote") == "Tiền Giang"
        for e in bundle.edges
    )
    assert any(
        e["rel_type"] == "DUOC_CHON_TAO_BOI"
        and e["src_label"] == "GiongCay"
        and e["src_key"] == md2_vkey
        and e["dst_key"] == "tacgiadonvi:vien_cay_an_qua_mien_nam"
        and e.get("props", {}).get("quote") == "Viện Cây ăn quả miền Nam"
        for e in bundle.edges
    )
    assert not any(
        e.get("props", {}).get("inferred_page_context")
        and e["dst_key"] in {"diadanh:tien_giang", "tacgiadonvi:vien_cay_an_qua_mien_nam"}
        for e in bundle.edges
    )


def test_stage5_applies_ai_non_crop_reclassification_without_orphans():
    pages_meta = [
        {
            "page_id": 62,
            "title": "Lúa",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoPlant1",
            "infobox": {"TenPhoBien": "Lúa", "Ho": "Poaceae", "Chi": "Oryza", "TenLoai": "Oryza sativa"},
            "resolved_links": [],
            "categories": ["Cây lương thực"],
            "page_hash": "h62",
        }
    ]
    text_units = [
        {
            "unit_id": "u:62:0000",
            "page_id": 62,
            "order_index": 0,
            "clean_text": "Lúa thích hợp vụ đông, trồng xen hoa màu. Cây này cho năng suất 7 tấn/ha.",
        }
    ]
    extracted_records = [
        {
            "block_id": "blk:62:000",
            "page_id": 62,
            "result": {
                "block_id": "blk:62:000",
                "page_id": 62,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "e_lua", "sub_label": "CayTrong", "ten": "Lúa", "evidence": [{"chunk_id": "u:62:0000", "quote": "Lúa"}]},
                    {"local_id": "e_vd", "sub_label": "CayTrong", "ten": "vụ đông", "evidence": [{"chunk_id": "u:62:0000", "quote": "vụ đông"}]},
                    {"local_id": "e_hm", "sub_label": "CayTrong", "ten": "Hoa màu", "evidence": [{"chunk_id": "u:62:0000", "quote": "hoa màu"}]},
                    {"local_id": "e_cn", "sub_label": "CayTrong", "ten": "Cây này", "evidence": [{"chunk_id": "u:62:0000", "quote": "Cây này"}]},
                ],
                "trait_observations": [
                    {
                        "local_id": "o_ns",
                        "subject_local_id": "e_cn",
                        "trait_name": "Năng suất",
                        "trait_category": "yield_quality",
                        "gia_tri_min": 7.0,
                        "gia_tri_max": 7.0,
                        "raw_value": "7",
                        "unit_raw": "tấn/ha",
                        "evidence": [{"chunk_id": "u:62:0000", "quote": "năng suất 7 tấn/ha"}],
                    }
                ],
                "cultivation_steps": [],
                "pesticide_guidances": [],
                "direct_relations": [
                    {
                        "local_id": "r_vd",
                        "rel_type": "THICH_HOP_VOI",
                        "source_local_id": "e_lua",
                        "target_local_id": "e_vd",
                        "evidence": [{"chunk_id": "u:62:0000", "quote": "thích hợp vụ đông"}],
                    },
                    {
                        "local_id": "r_hm",
                        "rel_type": "XEN_CANH_VOI",
                        "source_local_id": "e_lua",
                        "target_local_id": "e_hm",
                        "evidence": [{"chunk_id": "u:62:0000", "quote": "trồng xen hoa màu"}],
                    },
                ],
                "coverage": [{"chunk_id": "u:62:0000", "status": "COVERED", "extracted_ids": ["e_lua", "e_vd", "e_hm", "e_cn", "o_ns", "r_vd", "r_hm"]}],
            },
        }
    ]
    findings = [
        {"tier": "tier1_auto", "code": "AI_NON_CROP_RECLASSIFIED", "candidate_key": "crop:vu_dong:extracted", "suggested_label": "DieuKienMoiTruong", "reason": "mùa vụ"},
        {"tier": "tier1_auto", "code": "AI_NON_CROP_RECLASSIFIED", "candidate_key": "crop:hoa_mau:extracted", "suggested_label": "NhomCay", "reason": "nhóm cây"},
        {"tier": "tier1_auto", "code": "AI_NON_CROP_RECLASSIFIED", "candidate_key": "crop:nay:extracted", "suggested_label": "drop", "reason": "hồi chỉ"},
    ]

    bundle = assemble_graph_bundle(
        pages_meta,
        text_units,
        extracted_records,
        embedding_backend="hash",
        embedding_model="hash",
        extra_triage_findings=findings,
    )

    assert [c["crop_key"] for c in bundle.crops] == ["crop:lua:oryza_sativa"]
    assert any(c["sub_label"] == "DieuKienMoiTruong" and c["concept_key"] == "dieukienmoitruong:vu_dong" for c in bundle.concepts)
    assert any(g["key"] == "group:hoa_mau" for g in bundle.crop_groups)
    assert any(
        e["rel_type"] == "THICH_HOP_VOI" and e["dst_label"] == "DieuKienMoiTruong" and e["dst_key"] == "dieukienmoitruong:vu_dong"
        for e in bundle.edges
    )
    assert any(
        e["rel_type"] == "XEN_CANH_VOI" and e["dst_label"] == "NhomCay" and e["dst_key"] == "group:hoa_mau"
        for e in bundle.edges
    )
    # QuanSatTinhTrang gắn vào "Cây này" (dropped) được neo lại về CayTrong: Lúa, 0 orphan
    assert any(
        e["rel_type"] == "CO_QUAN_SAT" and e["src_label"] == "CayTrong" and e["src_key"] == "crop:lua:oryza_sativa" and e["dst_key"] == "obs:blk:62:000:o_ns"
        for e in bundle.edges
    )
    assert not any(
        e["rel_type"] == "THUOC_PHAN_LOAI" and e["src_label"] == "DieuKienMoiTruong"
        for e in bundle.edges
    )
    assert not any(e["src_label"] == e["dst_label"] and e["src_key"] == e["dst_key"] for e in bundle.edges)





def test_stage5_v52_unit_election_trait_dedup_taxonomy_gate3_and_neo4j_props():
    from wikicrop_kg.graph.neo4j_loader import _sanitize_neo4j_props, assemble_graph_bundle

    # 1) _sanitize_neo4j_props ép list hỗn hợp thành str[] an toàn cho Neo4j và giữ dict thành JSON
    sanitized = _sanitize_neo4j_props({
        "mixed": [1, "hai", {"k": 2}],
        "nums": [1, 2.5],
        "bools": [True, False],
        "nested": {"b": 2, "a": 1},
        "mo_ta": "Mô tả giữ nguyên",
    })
    assert sanitized["mixed"] == ["1", "hai", '{"k": 2}']
    assert sanitized["nums"] == [1, 2.5]
    assert sanitized["bools"] == [True, False]
    assert sanitized["nested"] == '{"a": 1, "b": 2}'
    assert sanitized["mo_ta"] == "Mô tả giữ nguyên"

    # 2) Election đơn vị đa số + thống nhất trait:* + tách sâu bệnh khỏi Plantae + Gate 3 lọc rác + giữ BI_HAI_BOI
    pages_meta = [
        {
            "page_id": 62,
            "title": "Lúa",
            "page_type": "taxon_or_crop",
            "entity_scope": "species_taxon",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoPlant1",
            "infobox": {"Bo": "Poales", "Ho": "Poaceae", "Chi": "Oryza", "TenLoai": "Oryza sativa"},
            "categories": [],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h62",
        },
        {
            "page_id": 90,
            "title": "Rầy nâu",
            "page_type": "taxon_or_crop",
            "entity_scope": "species_taxon",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoTaxon",
            "infobox": {"Bo": "Hemiptera", "Ho": "Delphacidae", "Chi": "Nilaparvata", "TenLoai": "Nilaparvata lugens"},
            "categories": [],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h90",
        },
    ]
    t1 = "Lúa tăng năng suất 10 % nhờ giống mới. Hai vụ khác đạt năng suất 6,5 tấn/ha và 7 tấn/ha. Có Rầy nâu gây hại. Phun thuốc trừ sâu hoặc Sherpa 10EC."
    text_units = [
        {
            "unit_id": "u:62:0000",
            "page_id": 62,
            "order_index": 0,
            "chunk_kind": "prose_section",
            "heading_path": "KT",
            "clean_text": t1,
            "char_start": 0,
            "char_end": len(t1),
            "span_hash": "s62",
        }
    ]
    extracted_records = [
        {
            "block_id": "blk:62:000",
            "page_id": 62,
            "result": {
                "block_id": "blk:62:000",
                "page_id": 62,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "e_lua", "sub_label": "CayTrong", "ten": "Lúa", "evidence": [{"chunk_id": "u:62:0000", "quote": "Lúa"}]},
                    {"local_id": "e_trait", "sub_label": "TinhTrang", "ten": "Năng suất", "evidence": [{"chunk_id": "u:62:0000", "quote": "năng suất"}]},
                    {"local_id": "e_ray", "sub_label": "SauBenh", "ten": "Rầy nâu", "taxonomy": {"bo": "Hemiptera", "ho": "Delphacidae", "chi": "Nilaparvata", "loai": "Nilaparvata lugens"}, "evidence": [{"chunk_id": "u:62:0000", "quote": "Rầy nâu"}]},
                    {"local_id": "e_junk_mat", "sub_label": "SanPhamVatTu", "ten": "thuốc trừ sâu", "evidence": [{"chunk_id": "u:62:0000", "quote": "thuốc trừ sâu"}]},
                    {"local_id": "e_real_mat", "sub_label": "SanPhamVatTu", "ten": "Sherpa 10EC", "evidence": [{"chunk_id": "u:62:0000", "quote": "Sherpa 10EC"}]},
                ],
                "trait_observations": [
                    {
                        "local_id": "o1",
                        "subject_local_id": "e_lua",
                        "trait_name": "Năng suất",
                        "trait_category": "yield_quality",
                        "gia_tri_min": 10.0,
                        "gia_tri_max": 10.0,
                        "raw_value": "10",
                        "unit_raw": "%",
                        "evidence": [{"chunk_id": "u:62:0000", "quote": "năng suất 10 %"}],
                    },
                    {
                        "local_id": "o2",
                        "subject_local_id": "e_lua",
                        "trait_name": "Năng suất",
                        "trait_category": "yield_quality",
                        "gia_tri_min": 6.5,
                        "gia_tri_max": 6.5,
                        "raw_value": "6,5",
                        "unit_raw": "tấn/ha",
                        "evidence": [{"chunk_id": "u:62:0000", "quote": "năng suất 6,5 tấn/ha"}],
                    },
                    {
                        "local_id": "o3",
                        "subject_local_id": "e_lua",
                        "trait_name": "Năng suất",
                        "trait_category": "yield_quality",
                        "gia_tri_min": 7.0,
                        "gia_tri_max": 7.0,
                        "raw_value": "7",
                        "unit_raw": "tấn/ha",
                        "evidence": [{"chunk_id": "u:62:0000", "quote": "7 tấn/ha"}],
                    },
                ],
                "pesticide_guidances": [
                    {
                        "local_id": "pg1",
                        "subject_local_id": "e_lua",
                        "target_pest_names": ["Rầy nâu"],
                        "product_names": ["thuốc trừ sâu", "Sherpa 10EC"],
                        "active_ingredient_names": [],
                        "dosage_text": "",
                        "timing_text": "",
                        "evidence": [{"chunk_id": "u:62:0000", "quote": "Phun thuốc trừ sâu hoặc Sherpa 10EC"}],
                    }
                ],
                "coverage": [{"chunk_id": "u:62:0000", "status": "COVERED", "extracted_ids": ["e_lua", "e_trait", "e_ray", "e_junk_mat", "e_real_mat", "o1", "o2", "o3", "pg1"]}],
            },
        }
    ]

    bundle = assemble_graph_bundle(pages_meta, text_units, extracted_records, embedding_backend="hash", embedding_model="hash")

    # Không có duplicate tinhtrang:nang_suat
    tt_keys = [c["concept_key"] for c in bundle.concepts if c["sub_label"] == "TinhTrang"]
    assert tt_keys == ["trait:nang_suat"]
    # Năng suất bầu chọn đa số tấn/ha; o2 & o3 canonical, o1 không bị ép thành tấn/ha
    ns_concept = next(c for c in bundle.concepts if c["concept_key"] == "trait:nang_suat")
    assert ns_concept["properties"].get("canonical_unit") == "tấn/ha"
    obs_by_id = {o["fact_id"]: o for o in bundle.observations}
    assert obs_by_id["obs:blk:62:000:o2"]["unit_conversion_status"] == "canonical"
    assert obs_by_id["obs:blk:62:000:o3"]["unit_conversion_status"] == "canonical"
    assert obs_by_id["obs:blk:62:000:o1"]["canonical_unit"] != "tấn/ha" or obs_by_id["obs:blk:62:000:o1"]["unit_conversion_status"] == "unit_mismatch"
    # Gate 3 lọc vật tư chung "thuốc trừ sâu", giữ "Sherpa 10EC" và vẫn giữ BI_HAI_BOI có chứng cứ
    mat_names = {c["ten"] for c in bundle.concepts if c["sub_label"] == "SanPhamVatTu"}
    assert "thuốc trừ sâu" not in mat_names
    assert "Sherpa 10EC" in mat_names
    assert any(e["rel_type"] == "BI_HAI_BOI" and e["src_key"] == "crop:lua:oryza_sativa" for e in bundle.edges)
    # Taxon Hemiptera của Rầy nâu không bị nối vào taxon:plantae
    assert not any(
        e["rel_type"] == "THUOC_PHAN_LOAI" and e["dst_key"] == "taxon:plantae" and "hemiptera" in e["src_key"]
        for e in bundle.edges
    )


def test_w3_stage5_multispecies_variety_merge_avoid_inputs_polarity_lcc_and_loader_hardening():
    from collections import deque

    from wikicrop_kg.graph.neo4j_loader import Neo4jV51Loader

    pages_meta = [
        {
            "page_id": 100,
            "title": "Mía",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoPlant1",
            "infobox": {"Bo": "Poales", "Ho": "Poaceae", "Chi": "Saccharum", "CacLoai": "Saccharum barberi\nSaccharum officinarum"},
            "categories": [],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h100",
        },
        {
            "page_id": 101,
            "title": "Mía F156",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoCropPlant",
            "infobox": {"Bo": "Poales", "Ho": "Poaceae", "Chi": "Saccharum", "TenLoai": "Saccharum officinarum", "TenGiong": "Mía F156"},
            "categories": [],
            "resolved_links": ["Mía"],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h101",
        },
        {
            "page_id": 102,
            "title": "Kỹ thuật trồng và chăm sóc mía",
            "page_type": "cultivation_guide",
            "wiki_approval_status": "approved_current",
            "infobox_type": None,
            "infobox": {},
            "categories": [],
            "resolved_links": ["Mía"],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h102",
        },
        {
            "page_id": 201,
            "title": "Lúa OM5451",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoCropPlant",
            "infobox": {"Ho": "Poaceae", "Chi": "Oryza", "TenLoai": "Oryza sativa", "TenCayTrong": "Lúa", "TenGiong": "OM5451"},
            "categories": [],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h201",
        },
        {
            "page_id": 202,
            "title": "Lúa OM4900",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoCropPlant",
            "infobox": {"Ho": "Poaceae", "Chi": "Oryza", "TenLoai": "Oryza sativa", "TenCayTrong": "Lúa", "TenGiong": "OM4900"},
            "categories": [],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h202",
        },
        {
            "page_id": 203,
            "title": "Lúa AGPPS103",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoCropPlant",
            "infobox": {"Ho": "Poaceae", "Chi": "Oryza", "TenLoai": "Oryza sativa", "TenGiong": "AGPPS103"},
            "categories": [],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h203",
        },
        {
            "page_id": 204,
            "title": "Lúa AGPPS 103 (LT103)",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoCropPlant",
            "infobox": {"Ho": "Poaceae", "Chi": "Oryza", "TenLoai": "Oryza sativa", "TenGiong": "AGPPS 103"},
            "categories": [],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h204",
        },
        {
            "page_id": 200,
            "title": "Lúa",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoPlant1",
            "infobox": {"Ho": "Poaceae", "Chi": "Oryza", "TenLoai": "Oryza sativa"},
            "categories": [],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h200",
        },
    ]
    txt100 = "Mía có sâu ăn lá gây hại. Không thích hợp đất phèn nặng. Bón phân chuồng và phân hữu cơ vi sinh."
    txt102 = "Tuyệt đối không dùng Paraquat trừ cỏ mía. Không bón phân bón vô định."
    txt201 = "Lúa OM5451 nhiễm nhẹ đạo ôn, năng suất cao hơn Lúa OM4900 10 %. Mía cỏ xuất hiện ở ruộng."
    text_units = [
        {"unit_id": "u:100:0000", "page_id": 100, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "KT", "raw_wikitext": "RAW_SHOULD_NOT_WRITE", "clean_text": txt100, "char_start": 0, "char_end": len(txt100), "span_hash": "s100"},
        {"unit_id": "u:102:0000", "page_id": 102, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "KT", "raw_wikitext": "RAW_2", "clean_text": txt102, "char_start": 0, "char_end": len(txt102), "span_hash": "s102"},
        {"unit_id": "u:201:0000", "page_id": 201, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "KT", "raw_wikitext": "RAW_3", "clean_text": txt201, "char_start": 0, "char_end": len(txt201), "span_hash": "s201"},
    ]
    extracted_records = [
        {
            "block_id": "blk:100:000",
            "page_id": 100,
            "result": {
                "block_id": "blk:100:000",
                "page_id": 100,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "e_mia", "sub_label": "CayTrong", "ten": "Mía", "evidence": [{"chunk_id": "u:100:0000", "quote": "Mía"}]},
                    {"local_id": "e_sal", "sub_label": "SauBenh", "ten": "sâu ăn lá", "evidence": [{"chunk_id": "u:100:0000", "quote": "sâu ăn lá"}]},
                    {"local_id": "e_phen", "sub_label": "DieuKienMoiTruong", "ten": "đất phèn nặng", "evidence": [{"chunk_id": "u:100:0000", "quote": "đất phèn nặng"}]},
                    {"local_id": "e_pc", "sub_label": "SanPhamVatTu", "ten": "phân chuồng", "evidence": [{"chunk_id": "u:100:0000", "quote": "phân chuồng"}]},
                    {"local_id": "e_phc", "sub_label": "SanPhamVatTu", "ten": "phân hữu cơ vi sinh", "evidence": [{"chunk_id": "u:100:0000", "quote": "phân hữu cơ vi sinh"}]},
                ],
                "cultivation_steps": [
                    {
                        "local_id": "s1",
                        "subject_local_id": "e_mia",
                        "phase": "bon_phan",
                        "summary": "Bón phân chuồng và phân hữu cơ vi sinh",
                        "input_names": ["phân chuồng", "phân hữu cơ vi sinh"],
                        "evidence": [{"chunk_id": "u:100:0000", "quote": "Bón phân chuồng và phân hữu cơ vi sinh"}],
                    }
                ],
                "direct_relations": [
                    {
                        "local_id": "dr1",
                        "rel_type": "GAY_HAI_TREN",
                        "source_local_id": "e_sal",
                        "target_local_id": "e_mia",
                        "evidence": [{"chunk_id": "u:100:0000", "quote": "sâu ăn lá gây hại"}],
                    },
                    {
                        "local_id": "dr2",
                        "rel_type": "THICH_HOP_VOI",
                        "source_local_id": "e_mia",
                        "target_local_id": "e_phen",
                        "evidence": [{"chunk_id": "u:100:0000", "quote": "Không thích hợp đất phèn nặng"}],
                    },
                ],
                "coverage": [{"chunk_id": "u:100:0000", "status": "COVERED", "extracted_ids": ["e_mia", "e_sal", "e_phen", "e_pc", "e_phc", "s1", "dr1", "dr2"]}],
            },
        },
        {
            "block_id": "blk:102:000",
            "page_id": 102,
            "result": {
                "block_id": "blk:102:000",
                "page_id": 102,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "e_pq", "sub_label": "SanPhamVatTu", "ten": "Paraquat", "evidence": [{"chunk_id": "u:102:0000", "quote": "Paraquat"}]},
                ],
                "cultivation_steps": [
                    {
                        "local_id": "s_avoid",
                        "subject_local_id": "e_pq",
                        "phase": "cham_soc",
                        "summary": "Tuyệt đối không dùng Paraquat trừ cỏ mía",
                        "input_names": ["phân bón"],
                        "evidence": [{"chunk_id": "u:102:0000", "quote": "Tuyệt đối không dùng Paraquat trừ cỏ mía"}],
                    }
                ],
                "coverage": [{"chunk_id": "u:102:0000", "status": "COVERED", "extracted_ids": ["e_pq", "s_avoid"]}],
            },
        },
        {
            "block_id": "blk:201:000",
            "page_id": 201,
            "result": {
                "block_id": "blk:201:000",
                "page_id": 201,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "e_om", "sub_label": "GiongCay", "ten": "Lúa OM5451", "aliases": ["Oryza sativa", "Lúa OM4900"], "evidence": [{"chunk_id": "u:201:0000", "quote": "Lúa OM5451"}]},
                    {"local_id": "e_do", "sub_label": "SauBenh", "ten": "đạo ôn", "evidence": [{"chunk_id": "u:201:0000", "quote": "đạo ôn"}]},
                    {"local_id": "e_mc", "sub_label": "CayTrong", "ten": "Mía cỏ", "evidence": [{"chunk_id": "u:201:0000", "quote": "Mía cỏ"}]},
                    {"local_id": "e_tx", "sub_label": "PhanLoaiSinhHoc", "ten": "Brassicaceae", "evidence": [{"chunk_id": "u:201:0000", "quote": "Lúa OM5451"}]},
                ],
                "trait_observations": [
                    {
                        "local_id": "o_rel",
                        "subject_local_id": "e_om",
                        "trait_name": "Năng suất",
                        "trait_category": "yield_quality",
                        "gia_tri_min": 10.0,
                        "gia_tri_max": 10.0,
                        "raw_value": "10",
                        "unit_raw": "%",
                        "comparison_type": "relative_delta",
                        "baseline_subject_name": "Lúa OM4900",
                        "evidence": [{"chunk_id": "u:201:0000", "quote": "năng suất cao hơn Lúa OM4900 10 %"}],
                    }
                ],
                "direct_relations": [
                    {
                        "local_id": "dr_khang",
                        "rel_type": "KHANG",
                        "source_local_id": "e_om",
                        "target_local_id": "e_do",
                        "evidence": [{"chunk_id": "u:201:0000", "quote": "nhiễm nhẹ đạo ôn"}],
                    }
                ],
                "coverage": [{"chunk_id": "u:201:0000", "status": "COVERED", "extracted_ids": ["e_om", "e_do", "e_mc", "e_tx", "o_rel", "dr_khang"]}],
            },
        },
    ]

    bundle = assemble_graph_bundle(pages_meta, text_units, extracted_records, embedding_backend="hash", embedding_model="hash")

    mia_crops = [c for c in bundle.crops if c["ten"] == "Mía"]
    assert len(mia_crops) == 1
    mia_ckey = mia_crops[0]["crop_key"]
    assert mia_ckey == "crop:mia:saccharum_officinarum"
    mia_taxa = {e["dst_key"] for e in bundle.edges if e["rel_type"] == "THUOC_PHAN_LOAI" and e["src_key"] == mia_ckey}
    assert {"taxon:loai:saccharum_barberi", "taxon:loai:saccharum_officinarum"}.issubset(mia_taxa)

    var_names = {v["ten"] for v in bundle.varieties}
    assert {"Lúa OM5451", "Lúa OM4900", "Mía F156"}.issubset(var_names)
    agpps = [v for v in bundle.varieties if "agpps" in v["variety_key"]]
    assert len(agpps) == 1
    om5451 = next(v for v in bundle.varieties if v["ten"] == "Lúa OM5451")
    assert "Oryza sativa" not in om5451["cach_goi"] and "Lúa OM4900" not in om5451["cach_goi"]

    mat_names = {c["ten"] for c in bundle.concepts if c["sub_label"] == "SanPhamVatTu"}
    assert {"phân chuồng", "phân hữu cơ vi sinh", "Paraquat"}.issubset(mat_names)
    assert "phân bón" not in mat_names
    assert any(e["rel_type"] == "BI_HAI_BOI" and e["dst_key"] == "saubenh:sau_an_la" for e in bundle.edges)
    assert any(e["rel_type"] == "TRANH_VAT_TU" and e["src_key"] == "step:blk:102:000:s_avoid" and e["dst_key"] == "sanphamvattu:paraquat" for e in bundle.edges)

    assert any(e["rel_type"] == "NHAY_CAM_VOI" and e["src_key"] == mia_ckey and e["dst_key"] == "dieukienmoitruong:dat_phen_nang" for e in bundle.edges)
    assert any(e["rel_type"] == "BI_HAI_BOI" and e["src_key"] == om5451["variety_key"] and e["dst_key"] == "saubenh:dao_on" for e in bundle.edges)
    rel_obs = next(o for o in bundle.observations if o["fact_id"] == "obs:blk:201:000:o_rel")
    assert rel_obs["comparison_type"] == "relative_delta"
    assert rel_obs["baseline_subject_name"] == "Lúa OM4900"
    assert any(
        e["rel_type"] == "LIEN_QUAN_DEN"
        and e["src_key"] == "obs:blk:201:000:o_rel"
        and e["dst_key"] == "variety:lua:lua_om4900"
        and e["props"].get("role") == "baseline_control"
        for e in bundle.edges
    )

    non_plantae_dom = (
        {c["crop_key"] for c in bundle.crops}
        | {v["variety_key"] for v in bundle.varieties}
        | {t["taxon_key"] for t in bundle.taxa if t["taxon_key"] != "taxon:plantae"}
        | {c["concept_key"] for c in bundle.concepts}
    )
    adj_no_pl: dict[str, set[str]] = {k: set() for k in non_plantae_dom}
    for e in bundle.edges:
        if e["src_key"] in adj_no_pl and e["dst_key"] in adj_no_pl:
            adj_no_pl[e["src_key"]].add(e["dst_key"])
            adj_no_pl[e["dst_key"]].add(e["src_key"])
    seen_lua = set()
    q = deque(["crop:lua:oryza_sativa"])
    seen_lua.add("crop:lua:oryza_sativa")
    while q:
        cur = q.popleft()
        for nxt in adj_no_pl[cur]:
            if nxt not in seen_lua:
                seen_lua.add(nxt)
                q.append(nxt)
    assert "crop:mia_co:extracted" in seen_lua
    assert "taxon:ho:brassicaceae" in seen_lua
    assert all("cach_goi" in t and "mo_ta" in t for t in bundle.taxa)

    assert isinstance(bundle.runs[0].get("loaded_at"), float)
    ran_queries: list[str] = []
    unit_rows_captured: list[dict] = []

    class FakeResult(list):
        pass

    class HardenedFakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, query, **params):
            ran_queries.append(query)
            if "SHOW VECTOR INDEXES" in query:
                return FakeResult([
                    {"name": "doan_van_embedding_index", "options": {"indexConfig": {"vector.dimensions": 768}}},
                ])
            if "MERGE (n:DoanVanBan" in query:
                unit_rows_captured.extend(params.get("rows", []))
            return None

    class HardenedFakeDriver:
        def session(self, database=None):
            return HardenedFakeSession()

    loader = object.__new__(Neo4jV51Loader)
    loader.uri = "bolt://fake"
    loader.user = "neo4j"
    loader.password = "fake"
    loader.database = "neo4j"
    loader.driver = HardenedFakeDriver()
    loader.load_bundle(bundle)

    assert any("DROP INDEX doan_van_embedding_index IF EXISTS" in q for q in ran_queries)
    assert any("MERGE (n:KhaiNiemMien {concept_key: r.concept_key})" in q and "SET n:SanPhamVatTu" in q for q in ran_queries)
    assert any("MATCH (c:CongDong) DETACH DELETE c" in q for q in ran_queries)
    assert any("CALL db.awaitIndexes(300)" in q for q in ran_queries)
    assert unit_rows_captured and all("raw_wikitext" not in r for r in unit_rows_captured)


def test_assemble_extracts_nhom_cay_from_categories_and_intro_text():
    pages_meta = [
        {
            "page_id": 501,
            "title": "Xoài Cát",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoPlant1",
            "infobox": {"Ho": "Anacardiaceae", "Chi": "Mangifera", "Loai": "Mangifera indica"},
            "categories": ["Cây ăn quả nhiệt đới"],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h501",
        },
        {
            "page_id": 502,
            "title": "Lúa",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoPlant1",
            "infobox": {"Ho": "Poaceae", "Chi": "Oryza", "Loai": "Oryza sativa"},
            "categories": [],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h502",
        },
    ]
    text_units = [
        {
            "unit_id": "u:501:0000",
            "page_id": 501,
            "order_index": 0,
            "chunk_kind": "prose_section",
            "heading_path": "Mở đầu",
            "clean_text": "Xoài được trồng phổ biến tại miền Nam.",
            "char_start": 0,
            "char_end": 39,
            "span_hash": "sh501",
        },
        {
            "unit_id": "u:502:0000",
            "page_id": 502,
            "order_index": 0,
            "chunk_kind": "prose_section",
            "heading_path": "Mở đầu",
            "clean_text": "Lúa là một loài cây lương thực chủ lực ở Việt Nam.",
            "char_start": 0,
            "char_end": 50,
            "span_hash": "sh502",
        },
    ]
    bundle = assemble_graph_bundle(pages_meta, text_units, extracted_records=[])

    nhom_keys = {g["key"] for g in bundle.crop_groups}
    assert {"group:cay_an_qua", "group:cay_luong_thuc"} <= nhom_keys
    assert any(
        e["rel_type"] == "BAO_GOM"
        and e["src_label"] == "NhomCay"
        and e["src_key"] == "group:cay_an_qua"
        and e["dst_key"] == "crop:xoai_cat:mangifera_indica"
        for e in bundle.edges
    )
    assert any(
        e["rel_type"] == "BAO_GOM"
        and e["src_label"] == "NhomCay"
        and e["src_key"] == "group:cay_luong_thuc"
        and e["dst_key"] == "crop:lua:oryza_sativa"
        for e in bundle.edges
    )


def test_repair_semantic_relationships_cleans_all_four_noise_classes():
    from wikicrop_kg.graph.v53_remediation import repair_semantic_relationships

    edges = [
        {
            "rel_type": "DUOC_CHON_TAO_BOI",
            "src_label": "CayTrong",
            "src_key_field": "crop_key",
            "src_key": "crop:lua:oryza_sativa",
            "dst_label": "TacGiaDonVi",
            "dst_key_field": "concept_key",
            "dst_key": "tacgiadonvi:ngan_hang_kien_thuc_trong_lua",
            "props": {"quote": "của Ngân hàng Kiến thức Trồng lúa cho ĐBSH", "unit_id": "u:62:0001"},
        },
        {
            "rel_type": "DUOC_CHON_TAO_BOI",
            "src_label": "CayTrong",
            "src_key_field": "crop_key",
            "src_key": "crop:tieu_mach_lai:triticosecale",
            "dst_label": "TacGiaDonVi",
            "dst_key_field": "concept_key",
            "dst_key": "tacgiadonvi:wilhelm_rimpau",
            "props": {"quote": "Năm 1888, nhà chọn giống người Đức Wilhelm Rimpau tạo được một cây lai nửa hữu thụ", "unit_id": "u:400:0001"},
        },
        {
            "rel_type": "DUOC_CHON_TAO_BOI",
            "src_label": "GiongCay",
            "src_key_field": "variety_key",
            "src_key": "variety:lua:st24",
            "dst_label": "TacGiaDonVi",
            "dst_key_field": "concept_key",
            "dst_key": "tacgiadonvi:bo_nn_ptnt",
            "props": {"quote": "Bộ NN-PTNT công nhận chính thức các giống lúa ST24", "unit_id": "u:11:0001"},
        },
        {
            "rel_type": "DUOC_CHON_TAO_BOI",
            "src_label": "GiongCay",
            "src_key_field": "variety_key",
            "src_key": "variety:lua:st25",
            "dst_label": "TacGiaDonVi",
            "dst_key_field": "concept_key",
            "dst_key": "tacgiadonvi:ho_quang_cua",
            "props": {"quote": "là kết quả nghiên cứu suốt 20 năm của kỹ sư Hồ Quang Cua", "unit_id": "u:10:0001"},
        },
        {
            "rel_type": "TRUYEN_BOI",
            "src_label": "SauBenh",
            "src_key_field": "concept_key",
            "src_key": "saubenh:benh_thoi_nhun",
            "dst_label": "SauBenh",
            "dst_key_field": "concept_key",
            "dst_key": "saubenh:rizoctonia_solani",
            "props": {"quote": "Bệnh do nấm Rizoctonia solani, Sclerotium gây nên", "unit_id": "u:50:0001"},
        },
        {
            "rel_type": "TRUYEN_BOI",
            "src_label": "SauBenh",
            "src_key_field": "concept_key",
            "src_key": "saubenh:benh_vang_lun",
            "dst_label": "SauBenh",
            "dst_key_field": "concept_key",
            "dst_key": "saubenh:ray_nau",
            "props": {"quote": "bệnh vàng lùn do virus truyền bởi rầy nâu", "unit_id": "u:51:0001"},
        },
        {
            "rel_type": "BAO_GOM",
            "src_label": "CayTrong",
            "src_key_field": "crop_key",
            "src_key": "crop:dai_mach:hordeum_vulgare",
            "dst_label": "GiaiDoanSinhTruong",
            "dst_key_field": "concept_key",
            "dst_key": "giaidoansinhtruong:chin_hoan_toan",
            "props": {"quote": "gồm các giai đoạn chín hoàn toàn", "unit_id": "u:60:0001"},
        },
        {
            "rel_type": "THICH_NGHI_TAI",
            "src_label": "SauBenh",
            "src_key_field": "concept_key",
            "src_key": "saubenh:benh_lun_xoan_la",
            "dst_label": "DiaDanh",
            "dst_key_field": "concept_key",
            "dst_key": "diadanh:tien_giang",
            "props": {"quote": "Bệnh được phát hiện đầu tiên tại Tiền Giang", "unit_id": "u:61:0001"},
        },
        {
            "rel_type": "KHANG",
            "src_label": "GiongCay",
            "src_key_field": "variety_key",
            "src_key": "variety:lua:om5451",
            "dst_label": "SauBenh",
            "dst_key_field": "concept_key",
            "dst_key": "saubenh:benh_dao_on",
            "props": {"quote": "Kháng mạnh mẽ bệnh bạc lá, đạo ôn", "unit_id": "u:70:0001"},
        },
        {
            "rel_type": "BI_HAI_BOI",
            "src_label": "GiongCay",
            "src_key_field": "variety_key",
            "src_key": "variety:lua:om5451",
            "dst_label": "SauBenh",
            "dst_key_field": "concept_key",
            "dst_key": "saubenh:benh_dao_on",
            "props": {"quote": "Các loại sâu bệnh thường gặp trên lúa OM5451", "unit_id": "u:70:0002"},
        },
        {
            "rel_type": "KHANG",
            "src_label": "GiongCay",
            "src_key_field": "variety_key",
            "src_key": "variety:lua:om8",
            "dst_label": "SauBenh",
            "dst_key_field": "concept_key",
            "dst_key": "saubenh:benh_dao_on",
            "props": {"quote": "Chống chịu tốt đạo ôn (cấp 7)", "unit_id": "u:71:0001"},
        },
        {
            "rel_type": "BI_HAI_BOI",
            "src_label": "GiongCay",
            "src_key_field": "variety_key",
            "src_key": "variety:lua:om8",
            "dst_label": "SauBenh",
            "dst_key_field": "concept_key",
            "dst_key": "saubenh:benh_dao_on",
            "props": {"quote": "Phản ứng với bệnh đạo ôn ở cấp 7", "unit_id": "u:71:0002"},
        },
    ]
    names = {
        "crop:lua:oryza_sativa": ["Lúa"],
        "tacgiadonvi:ngan_hang_kien_thuc_trong_lua": ["Ngân hàng Kiến thức Trồng lúa"],
        "crop:tieu_mach_lai:triticosecale": ["Tiểu mạch lai"],
        "tacgiadonvi:wilhelm_rimpau": ["Wilhelm Rimpau"],
        "variety:lua:st24": ["Lúa ST24"],
        "tacgiadonvi:bo_nn_ptnt": ["Bộ NN-PTNT"],
        "variety:lua:st25": ["Lúa ST25"],
        "tacgiadonvi:ho_quang_cua": ["Hồ Quang Cua"],
        "saubenh:benh_thoi_nhun": ["Bệnh thối nhũn"],
        "saubenh:rizoctonia_solani": ["Rizoctonia solani"],
        "saubenh:benh_vang_lun": ["Bệnh vàng lùn"],
        "saubenh:ray_nau": ["Rầy nâu"],
        "crop:dai_mach:hordeum_vulgare": ["Đại mạch"],
        "giaidoansinhtruong:chin_hoan_toan": ["Chín hoàn toàn"],
        "saubenh:benh_lun_xoan_la": ["Bệnh lùn xoắn lá"],
        "diadanh:tien_giang": ["Tiền Giang"],
        "variety:lua:om5451": ["Lúa OM5451"],
        "variety:lua:om8": ["Lúa OM8"],
        "saubenh:benh_dao_on": ["Bệnh đạo ôn"],
    }
    triage: list[dict] = []
    repair_semantic_relationships(edges, triage, entity_names_by_key=names)

    by_pair = {(e["src_key"], e["dst_key"]): e["rel_type"] for e in edges}
    assert by_pair[("crop:lua:oryza_sativa", "tacgiadonvi:ngan_hang_kien_thuc_trong_lua")] == "LIEN_QUAN_DEN"
    assert by_pair[("crop:tieu_mach_lai:triticosecale", "tacgiadonvi:wilhelm_rimpau")] == "DUOC_CHON_TAO_BOI"
    assert by_pair[("variety:lua:st24", "tacgiadonvi:bo_nn_ptnt")] == "LIEN_QUAN_DEN"
    assert by_pair[("variety:lua:st25", "tacgiadonvi:ho_quang_cua")] == "DUOC_CHON_TAO_BOI"
    assert by_pair[("saubenh:benh_thoi_nhun", "saubenh:rizoctonia_solani")] == "CO_NGUON_GOC_TU"
    assert by_pair[("saubenh:benh_vang_lun", "saubenh:ray_nau")] == "TRUYEN_BOI"
    assert by_pair[("crop:dai_mach:hordeum_vulgare", "giaidoansinhtruong:chin_hoan_toan")] == "CO_GIAI_DOAN"
    assert by_pair[("saubenh:benh_lun_xoan_la", "diadanh:tien_giang")] == "PHAT_SINH_TAI"

    om5451_rels = [e["rel_type"] for e in edges if e["src_key"] == "variety:lua:om5451"]
    assert om5451_rels == ["KHANG"]
    om8_rels = [e["rel_type"] for e in edges if e["src_key"] == "variety:lua:om8"]
    assert om8_rels == ["CHONG_CHIU"]


def test_v54_round2_taxonomy_separates_insects_and_restores_glycine() -> None:
    from wikicrop_kg.graph.v53_remediation import finalize_taxon_hierarchy_and_parents

    taxa_map = {
        "taxon:plantae": {"taxon_key": "taxon:plantae", "rank": "Gioi", "ten": "Plantae", "ncbi_txid": ""},
        "taxon:bo:lepidoptera": {"taxon_key": "taxon:bo:lepidoptera", "rank": "Bo", "ten": "Lepidoptera", "ncbi_txid": ""},
        "taxon:ho:pyralidae": {"taxon_key": "taxon:ho:pyralidae", "rank": "Ho", "ten": "Pyralidae", "ncbi_txid": ""},
        "taxon:chi:glycine": {"taxon_key": "taxon:chi:glycine", "rank": "Chi", "ten": "Glycine", "ncbi_txid": ""},
        "taxon:chi:soja": {"taxon_key": "taxon:chi:soja", "rank": "Chi", "ten": "Soja", "ncbi_txid": ""},
        "taxon:loai:glycine_max": {"taxon_key": "taxon:loai:glycine_max", "rank": "Loai", "ten": "Glycine max", "ncbi_txid": "3847"},
    }
    edges = [
        {"rel_type": "BAO_GOM", "src_label": "PhanLoaiSinhHoc", "src_key_field": "taxon_key", "src_key": "taxon:plantae", "dst_label": "PhanLoaiSinhHoc", "dst_key_field": "taxon_key", "dst_key": "taxon:bo:lepidoptera", "props": {}},
        {"rel_type": "BAO_GOM", "src_label": "PhanLoaiSinhHoc", "src_key_field": "taxon_key", "src_key": "taxon:bo:lepidoptera", "dst_label": "PhanLoaiSinhHoc", "dst_key_field": "taxon_key", "dst_key": "taxon:ho:pyralidae", "props": {}},
        {"rel_type": "BAO_GOM", "src_label": "PhanLoaiSinhHoc", "src_key_field": "taxon_key", "src_key": "taxon:chi:soja", "dst_label": "PhanLoaiSinhHoc", "dst_key_field": "taxon_key", "dst_key": "taxon:loai:glycine_max", "props": {"quote": "Soja"}},
        {"rel_type": "THUOC_PHAN_LOAI", "src_label": "CayTrong", "src_key_field": "crop_key", "src_key": "crop:dau_tuong:glycine_max", "dst_label": "PhanLoaiSinhHoc", "dst_key_field": "taxon_key", "dst_key": "taxon:loai:glycine_max", "props": {}},
    ]
    triage: list[dict[str, object]] = []
    finalize_taxon_hierarchy_and_parents(taxa_map=taxa_map, edges=edges, pest_linked_taxa=set(), triage=triage)

    assert not any(e["src_key"] == "taxon:plantae" and e["dst_key"] in {"taxon:bo:lepidoptera", "taxon:ho:pyralidae"} for e in edges)
    assert "taxon:chi:soja" not in taxa_map
    assert any(e["src_key"] == "taxon:chi:glycine" and e["dst_key"] == "taxon:loai:glycine_max" for e in edges)


def test_v54_round2_irri_consolidate_and_ocr_degree_helper() -> None:
    from wikicrop_kg.canonicalize.edc_canonicalizer import EdcCanonicalizer
    from wikicrop_kg.graph.v53_remediation import (
        consolidate_domain_concepts_v54,
        repair_semantic_relationships,
    )
    from wikicrop_kg.verify.physics_unit_gate import has_ocr_degree_artifact

    edc = EdcCanonicalizer()
    k1 = edc.canonicalize_domain_concept("SauBenh", "Đạo ôn")
    k2 = edc.canonicalize_domain_concept("SauBenh", "Bệnh đạo ôn")
    ka1 = edc.canonicalize_domain_concept("TacGiaDonVi", "KS Hồ Quang Cua")
    ka2 = edc.canonicalize_domain_concept("TacGiaDonVi", "Hồ Quang Cua")
    triage: list[dict[str, object]] = []
    edges = [
        {"rel_type": "KHANG", "src_label": "GiongCay", "src_key_field": "variety_key", "src_key": "variety:lua:om380", "dst_label": "SauBenh", "dst_key_field": "concept_key", "dst_key": k1, "props": {"quote": "OM380 phản ứng bệnh đạo ôn cấp 7, rầy nâu cấp 3"}},
        {"rel_type": "DUOC_CHON_TAO_BOI", "src_label": "GiongCay", "src_key_field": "variety_key", "src_key": "variety:lua:st25", "dst_label": "TacGiaDonVi", "dst_key_field": "concept_key", "dst_key": ka1, "props": {"quote": "Do KS Hồ Quang Cua lai tạo"}},
    ]
    consolidate_domain_concepts_v54(edc=edc, edges=edges, concept_first_pid={k2: 1, ka2: 2}, triage=triage)
    assert sum(1 for c in edc.concepts.values() if c.sub_label == "SauBenh") == 1
    assert sum(1 for c in edc.concepts.values() if c.sub_label == "TacGiaDonVi") == 1

    names_lookup = {ck: [c.ten, *sorted(c.aliases)] for ck, c in edc.concepts.items()}
    repair_semantic_relationships(edges, triage, entity_names_by_key=names_lookup)
    assert edges[0]["rel_type"] == "NHIEM"
    assert has_ocr_degree_artifact("Ủ phân ở 160C-200C") is True
    assert has_ocr_degree_artifact("Bảo quản ở 16-20 °C") is False


def test_v7_title_case_and_coverage_metadata_for_vu_sua() -> None:
    from wikicrop_kg.graph.build_v60 import _normalize_plant_display_name, annotate_entity_coverage_v7

    assert _normalize_plant_display_name("vú sữa") == "Vú sữa"
    assert _normalize_plant_display_name("nếp CK89") == "Nếp CK89"
    for code in ("ST25", "OM5451", "CK92-D11", "IR4625", "VN10", "AGPPS103", "QĐ"):
        assert _normalize_plant_display_name(code) == code

    entities = [
        {"entity_key": "caytrong:vu_sua", "sub_label": "CayTrong", "label": "CayTrong", "ten": "vú sữa"},
        {"entity_key": "caytrong:lua", "sub_label": "CayTrong", "label": "CayTrong", "ten": "lúa"},
        {"entity_key": "giongcay:st25", "sub_label": "GiongCay", "label": "GiongCay", "ten": "ST25"},
        {"entity_key": "caytrong:orphan", "sub_label": "CayTrong", "label": "CayTrong", "ten": "cây lạ"},
        {"entity_key": "nhomcay:cay_an_qua_nhiet_doi", "sub_label": "NhomCay", "label": "NhomCay", "ten": "Cây ăn quả nhiệt đới"},
    ]
    facts = [
        {"fact_id": "f:1", "subject_key": "caytrong:lua", "fact_type": "QuanSatTinhTrang"},
    ]
    rels = [
        {"rel_type": "BAO_GOM", "src_key": "nhomcay:cay_an_qua_nhiet_doi", "dst_key": "caytrong:vu_sua"},
    ]
    pages_meta = [
        {"page_id": 1, "title": "Main Page", "page_type": "main_page", "entity_scope": "non_entity"},
        {"page_id": 62, "title": "Lúa", "page_type": "taxon_or_crop", "entity_scope": "species_taxon"},
    ]
    stats = annotate_entity_coverage_v7(entities, facts, rels, pages_meta)
    by_k = {e["entity_key"]: e for e in entities}

    vu = by_k["caytrong:vu_sua"]
    assert vu["ten"] == "Vú sữa"
    assert vu["has_dedicated_page"] is False
    assert vu["dedicated_page_id"] is None
    assert vu["fact_count"] == 0
    assert vu["degree"] == 1
    assert vu["coverage_status"] == "mention_only"

    lua = by_k["caytrong:lua"]
    assert lua["ten"] == "Lúa"
    assert lua["has_dedicated_page"] is True
    assert lua["dedicated_page_id"] == 62
    assert lua["dedicated_page_type"] == "taxon_or_crop"
    assert lua["fact_count"] == 1
    assert lua["coverage_status"] == "full"

    assert by_k["giongcay:st25"]["ten"] == "ST25"
    assert by_k["caytrong:orphan"]["coverage_status"] == "stub_empty"
    assert stats["plant_names_title_cased"] == 3

