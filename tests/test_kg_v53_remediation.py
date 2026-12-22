"""Test hồi quy hợp đồng cho các sửa đổi WikiCrop-KG v5.3 (Step 0.3 Red -> Phase A Green)."""

from __future__ import annotations

import json
from pathlib import Path

from wikicrop_kg.graph.neo4j_loader import assemble_graph_bundle


def test_a1_taxonomy_rejects_clades_and_enforces_rank_and_single_parent():
    pages_meta = [
        {
            "page_id": 80,
            "title": "Mía",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoPlant1",
            "infobox": {"Bo": "Poaceae", "Ho": "Poaceae", "Chi": "Saccharum", "TenLoai": "Saccharum"},
            "categories": ["Cây công nghiệp"],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h80",
        },
        {
            "page_id": 81,
            "title": "Cam",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoPlant1",
            "infobox": {"Bo": "Sapindales", "Ho": "Rutaceae", "Chi": "Citrus", "TenLoai": "Citrus sinensis"},
            "categories": ["Cây có múi"],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h81",
        },
    ]
    text_units = [
        {
            "unit_id": "u:80:0000",
            "page_id": 80,
            "order_index": 0,
            "chunk_kind": "infobox",
            "heading_path": "Infobox",
            "clean_text": "Bo: Poaceae\nHo: Poaceae\nChi: Saccharum\nTenLoai: Saccharum",
            "char_start": 0,
            "char_end": 55,
            "span_hash": "s80",
        },
        {
            "unit_id": "u:81:0000",
            "page_id": 81,
            "order_index": 0,
            "chunk_kind": "infobox",
            "heading_path": "Infobox",
            "clean_text": "Bo: Sapindales\nHo: Rutaceae\nChi: Citrus\nTenLoai: Citrus sinensis",
            "char_start": 0,
            "char_end": 64,
            "span_hash": "s81",
        },
    ]
    extracted_records = [
        {
            "block_id": "blk:81:000",
            "page_id": 81,
            "result": {
                "block_id": "blk:81:000",
                "page_id": 81,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "t_clade", "sub_label": "TinhTrang", "ten": "Chiều cao", "evidence": [{"chunk_id": "u:81:0000", "quote": "Bo: Sapindales"}]},
                    {"local_id": "e_eudicots", "sub_label": "PhanLoaiSinhHoc", "ten": "Eudicots", "attributes": {"rank": "chi"}, "evidence": [{"chunk_id": "u:81:0000", "quote": "Bo: Sapindales"}]},
                ],
                "trait_observations": [
                    {"local_id": "o1", "subject_local_id": "PAGE_SUBJECT", "trait_name": "Thời gian ra hoa", "raw_value": "chậm hơn 2 tháng", "unit_raw": "tháng", "evidence": [{"chunk_id": "u:81:0000", "quote": "Bo: Sapindales"}]},
                ],
                "direct_relations": [
                    {"local_id": "r1", "source_local_id": "PAGE_SUBJECT", "rel_type": "THUOC_PHAN_LOAI", "target_local_id": "e_eudicots", "evidence": [{"chunk_id": "u:81:0000", "quote": "Bo: Sapindales"}]},
                ],
            },
        }
    ]

    bundle = assemble_graph_bundle(pages_meta, text_units, extracted_records)
    tkeys = {t["taxon_key"] for t in bundle.taxa}
    assert "taxon:bo:poaceae" not in tkeys
    assert "taxon:loai:saccharum" not in tkeys
    assert "taxon:chi:eudicots" not in tkeys

    # Không taxon nào có >1 cha BAO_GOM
    parents: dict[str, set[str]] = {}
    for e in bundle.edges:
        if e["rel_type"] == "BAO_GOM" and e["src_label"] == "PhanLoaiSinhHoc" and e["dst_label"] == "PhanLoaiSinhHoc":
            parents.setdefault(e["dst_key"], set()).add(e["src_key"])
    assert all(len(v) <= 1 for v in parents.values()), f"Multi-parent taxa: { {k: v for k, v in parents.items() if len(v) > 1} }"

    # Tất cả cạnh cấu trúc đều phải có provenance hoặc quote
    domain_labels = {"CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong", "PhanLoaiSinhHoc", "TinhTrang"}
    missing_prov = [
        e for e in bundle.edges
        if e["src_label"] in domain_labels and e["dst_label"] in domain_labels
        and not (e.get("props") or {}).get("quote")
        and not (e.get("props") or {}).get("provenance")
    ]
    assert missing_prov == []


def test_a3_rotation_crop_not_created_as_variety_subgroup():
    pages_meta = [
        {
            "page_id": 62,
            "title": "Lúa",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoPlant1",
            "infobox": {"Bo": "Poales", "Ho": "Poaceae", "Chi": "Oryza", "TenLoai": "Oryza sativa"},
            "categories": ["Cây lương thực"],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h62",
        },
        {
            "page_id": 70,
            "title": "Khoai tây",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoPlant1",
            "infobox": {"Bo": "Solanales", "Ho": "Solanaceae", "Chi": "Solanum", "TenLoai": "Solanum tuberosum"},
            "categories": ["Cây lấy củ"],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h70",
        },
    ]
    text_units = [
        {
            "unit_id": "u:62:0000",
            "page_id": 62,
            "order_index": 0,
            "chunk_kind": "prose_section",
            "heading_path": "Tổng quan",
            "clean_text": "Lúa (Oryza sativa) gồm lúa nước và lúa cạn.",
            "char_start": 0,
            "char_end": 44,
            "span_hash": "s62",
        },
        {
            "unit_id": "u:70:0000",
            "page_id": 70,
            "order_index": 0,
            "chunk_kind": "prose_section",
            "heading_path": "Luân canh",
            "clean_text": "Khoai tây nên luân canh với lúa nước để phòng héo xanh.",
            "char_start": 0,
            "char_end": 55,
            "span_hash": "s70",
        },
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
                    {"local_id": "sg_ln", "sub_label": "PhanNhomGiong", "ten": "Lúa nước", "evidence": [{"chunk_id": "u:62:0000", "quote": "lúa nước"}]},
                ],
            },
        },
        {
            "block_id": "blk:70:000",
            "page_id": 70,
            "result": {
                "block_id": "blk:70:000",
                "page_id": 70,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "sg_ln2", "sub_label": "PhanNhomGiong", "ten": "Lúa nước", "evidence": [{"chunk_id": "u:70:0000", "quote": "luân canh với lúa nước"}]},
                ],
                "direct_relations": [
                    {"local_id": "r1", "source_local_id": "PAGE_SUBJECT", "rel_type": "LUAN_CANH_VOI", "target_local_id": "sg_ln2", "evidence": [{"chunk_id": "u:70:0000", "quote": "luân canh với lúa nước"}]},
                ],
            },
        },
    ]
    bundle = assemble_graph_bundle(pages_meta, text_units, extracted_records)
    sg_keys = {s["key"] for s in bundle.variety_subgroups}
    assert "subgroup:khoai_tay:lua_nuoc" not in sg_keys


def test_a5_a8_trait_family_and_relative_comparison_type():
    from wikicrop_kg.canonicalize.trait_families import assign_trait_family

    assert assign_trait_family("Năng suất củ tươi", "tấn/ha") == "nang_suat"
    assert assign_trait_family("Năng suất hạt", "tấn/ha") == "nang_suat"
    assert assign_trait_family("Thời gian sinh trưởng", "ngày") == "thoi_gian_sinh_truong"

    pages_meta = [
        {
            "page_id": 5,
            "title": "Bưởi da xanh",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoPlant1",
            "infobox": {"TenGiong": "Bưởi da xanh", "CayTrong": "Bưởi", "Bo": "Sapindales", "Ho": "Rutaceae", "Chi": "Citrus", "TenLoai": "Citrus maxima"},
            "categories": ["Cây ăn quả"],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h5",
        }
    ]
    text_units = [
        {
            "unit_id": "u:5:0000",
            "page_id": 5,
            "order_index": 0,
            "chunk_kind": "prose_section",
            "heading_path": "Đặc điểm",
            "clean_text": "Thời gian bắt đầu ra hoa chậm hơn 2 tháng so với bưởi Năm Roi. Năng suất quả đạt 15 tấn/ha.",
            "char_start": 0,
            "char_end": 94,
            "span_hash": "s5",
        }
    ]
    extracted_records = [
        {
            "block_id": "blk:5:000",
            "page_id": 5,
            "result": {
                "block_id": "blk:5:000",
                "page_id": 5,
                "schema_version": "wikicrop-v5.1",
                "trait_observations": [
                    {"local_id": "o1", "subject_local_id": "PAGE_SUBJECT", "trait_name": "Thời gian bắt đầu ra hoa", "raw_value": "chậm hơn 2 tháng", "unit_raw": "tháng", "evidence": [{"chunk_id": "u:5:0000", "quote": "chậm hơn 2 tháng"}]},
                    {"local_id": "o2", "subject_local_id": "PAGE_SUBJECT", "trait_name": "Năng suất quả", "raw_value": "15 tấn/ha", "unit_raw": "tấn/ha", "evidence": [{"chunk_id": "u:5:0000", "quote": "15 tấn/ha"}]},
                ],
            },
        }
    ]
    bundle = assemble_graph_bundle(pages_meta, text_units, extracted_records)
    obs_by_trait = {o["trait_name"]: o for o in bundle.observations}
    assert obs_by_trait["Thời gian bắt đầu ra hoa"]["comparison_type"] == "relative_delta"
    assert obs_by_trait["Năng suất quả"]["comparison_type"] == "absolute"
    assert obs_by_trait["Năng suất quả"]["trait_family"] == "nang_suat"


def test_a9_quality_gates_fails_on_unwaived_tier3_and_exposes_domain_counts():
    from wikicrop_kg.graph.quality_gates import evaluate_bundle_quality_gates
    from wikicrop_kg.graph.schema_contract import ALLOWED_DOMAIN_REL_SIGNATURES

    assert ("BI_HAI_BOI", "CayTrong", "SauBenh") in ALLOWED_DOMAIN_REL_SIGNATURES
    assert ("BI_HAI_BOI", "SauBenh", "SanPhamVatTu") not in ALLOWED_DOMAIN_REL_SIGNATURES

    pages_meta = [
        {
            "page_id": 1,
            "title": "Bưởi",
            "page_type": "taxon_or_crop",
            "wiki_approval_status": "approved_current",
            "infobox_type": "InfoPlant1",
            "infobox": {"Bo": "Sapindales", "Ho": "Rutaceae", "Chi": "Citrus", "TenLoai": "Citrus maxima"},
            "categories": ["Cây ăn quả"],
            "resolved_links": [],
            "unresolved_redlinks": [],
            "ncbi_txids": [],
            "morphology_ids": [],
            "plantdb_id": None,
            "page_hash": "h1",
        }
    ]
    text_units = [
        {"unit_id": "u:1:0000", "page_id": 1, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "BVTV", "clean_text": "Mía VN08-270 bị sâu đục thân.", "char_start": 0, "char_end": 29, "span_hash": "s1"}
    ]
    bundle = assemble_graph_bundle(pages_meta, text_units, [])
    bundle.triage_queue.extend([{"tier": "tier3_blocking", "code": "UNWAIVED_TEST_BLOCK", "page_id": 1, "message": "test"}])
    gates = evaluate_bundle_quality_gates(bundle, expected_page_ids=[1], expected_plantdb_ids=[])
    assert gates["unwaived_tier3_blocking"] == 1
    assert gates["all_passed"] is False
    assert "domain_entity_count_excl_plantae" in gates
    assert "domain_total_nodes_incl_facts_excl_plantae" in gates


def test_curation_config_exists_for_v53():
    curation_p = Path("data/curation/kg_curation_v53.json")
    assert curation_p.exists()
    data = json.loads(curation_p.read_text(encoding="utf-8"))
    assert len(data["canonical_nhom_cay"]) <= 14


def test_c3_general_agronomic_false_premise_guard():
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
    from wikicrop_kg.local_ai.premise_verifier import PremiseCheckResult

    class _FakeVerifier:
        def is_available(self) -> bool:
            return True

        def verify(self, query: str, *, plant_profile: str = "không xác định") -> PremiseCheckResult:
            bad = "cắt tỉa tạo tán cho cây lúa" in query.lower() or "củ ngầm dưới đất của cây dừa" in query.lower()
            return PremiseCheckResult(bad, "FALSE_PREMISE" if bad else "VALID", "fake reason" if bad else "", used_slm=True)

    # Không có verifier -> không dùng regex cứng
    assert WikiCropGraphRAG._has_agronomic_false_premise("Kỹ thuật cắt tỉa tạo tán cho cây Lúa là gì?") is False
    # Có verifier -> ủy quyền đúng sang verifier ngữ nghĩa
    fv = _FakeVerifier()
    assert WikiCropGraphRAG._has_agronomic_false_premise("Kỹ thuật cắt tỉa tạo tán cho cây Lúa là gì?", verifier=fv) is True
    assert WikiCropGraphRAG._has_agronomic_false_premise("Chu kỳ thu hoạch củ ngầm dưới đất của cây Dừa?", verifier=fv) is True
    assert WikiCropGraphRAG._has_agronomic_false_premise("Kỹ thuật cắt tỉa tạo tán cho cây Bưởi sau thu hoạch?", verifier=fv) is False
    assert WikiCropGraphRAG._has_agronomic_false_premise("Nhu cầu phân bón của cây Lúa trong giai đoạn làm đòng?", verifier=fv) is False


def test_unit_gate_clears_unconverted_canonical_unit_and_filters_stat_confidence():
    from wikicrop_kg.verify.physics_unit_gate import validate_observation_physics_and_units

    r_unconv = validate_observation_physics_and_units(
        {"trait_name": "Sản lượng toàn cầu", "raw_value": "270 triệu tấn mỗi năm", "unit_raw": "triệu tấn mỗi năm"},
        "tấn/ha",
    )
    assert r_unconv["unit_conversion_status"] != "canonical"
    assert r_unconv["canonical_unit"] == ""

    r_stat = validate_observation_physics_and_units(
        {"trait_name": "Tỷ lệ nảy mầm", "raw_value": "tương đương về mặt thống kê ở mức tin cậy 95%", "unit_raw": ""},
        "%",
    )
    assert r_stat["unit_conversion_status"] == "non_numeric"
    assert r_stat["canonical_unit"] == ""

    r_rel = validate_observation_physics_and_units(
        {"trait_name": "Năng suất", "raw_value": "bằng một nửa so với đối chứng", "unit_raw": ""},
        "tấn/ha",
    )
    assert r_rel["unit_conversion_status"] == "non_numeric"
    assert r_rel["canonical_unit"] == ""

    r_unitless = validate_observation_physics_and_units(
        {"trait_name": "Năng suất", "raw_value": "22,9 – 28,4", "unit_raw": ""},
        "tấn/ha",
    )
    assert r_unitless["unit_conversion_status"] == "raw_only"
    assert r_unitless["canonical_unit"] == ""

    r_ph = validate_observation_physics_and_units(
        {"trait_name": "Độ pH đất", "raw_value": "5,5 - 6,5", "unit_raw": ""},
        "pH",
    )
    assert r_ph["unit_conversion_status"] == "assumed_canonical"
    assert r_ph["canonical_unit"] == "pH"


def test_strict_schema_contract_and_audit_v53_transparency():
    from wikicrop_kg.graph.schema_contract import is_domain_rel_allowed

    assert is_domain_rel_allowed("LIEN_QUAN_DEN", "TacGiaDonVi", "DiaDanh") is False
    assert is_domain_rel_allowed("LIEN_QUAN_DEN", "SauBenh", "CongDungSanPham") is False

    audit_p = Path("data/runs/audit_kg_v53.json")
    assert audit_p.exists()
    audit = json.loads(audit_p.read_text(encoding="utf-8"))
    sg = audit["schema_and_grounding"]
    assert sg["unconverted_or_raw_with_canonical_unit"] == 0
    assert sg["schema_violations"] == 0
    assert sg["edges_missing_both_quote_and_provenance"] == 0
    assert sg["edges_with_verbatim_quote"] >= 10900
    assert sg["structural_edges_provenance_only"] >= 200
    assert audit["gates"]["tier3_quarantined_waived"] == 11


def test_kg_driven_false_premise_and_cultivar_specificity_ood_guard():
    from scripts.eval_thesis_benchmark import OfflineEvidenceSynthesizer

    from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
    from wikicrop_kg.local_ai.premise_verifier import PremiseCheckResult

    class _StubVer:
        def is_available(self) -> bool:
            return True

        def verify(self, query: str, *, plant_profile: str = "không xác định") -> PremiseCheckResult:
            bad = "khoai tây" in query.lower() and "đẻ nhánh" in query.lower()
            return PremiseCheckResult(bad, "FALSE_PREMISE" if bad else "VALID", "stub" if bad else "", used_slm=True)

    idx = LocalGraphRAGIndex(Path("data/graphrag_index_v53"))
    dim = int(idx.manifest.get("embedding_dim", 1024))
    rag = WikiCropGraphRAG(
        local_index=idx,
        embed_query_fn=lambda _q: [0.0] * dim,
        transport=OfflineEvidenceSynthesizer(),
        premise_verifier=_StubVer(),
    )
    rag._backend_name = "lexical-fallback"

    assert bool(rag.answer("Bón phân cho cây Khoai tây vào giai đoạn đẻ nhánh như thế nào?", mode="hybrid").get("refused")) is True
    assert bool(rag.answer("Kỹ thuật trồng giống Cà phê TR4 ở Tây Nguyên?", mode="hybrid").get("refused")) is True
    assert bool(rag.answer("Mật độ gieo trồng giống Đậu tương DT96?", mode="hybrid").get("refused")) is True
    assert bool(rag.answer("Quy trình chăm sóc giống Nhãn lồng Hưng Yên?", mode="hybrid").get("refused")) is True
    assert bool(rag.answer("Khoảng cách trồng giống Mắc ca OC?", mode="hybrid").get("refused")) is True
    assert bool(rag.answer("Thời gian sinh trưởng của giống Lúa ST25 là bao nhiêu?", mode="hybrid").get("refused")) is False
    assert bool(rag.answer("Đặc điểm của giống Bưởi Da xanh là gì?", mode="hybrid").get("refused")) is False


def test_strict_scoring_rules_for_refusal_multihop_and_ungrounded():
    from scripts.eval_benchmark_300 import score_benchmark_300_item

    # 1) Từ chối nhưng đáp án rỗng / thiếu giải thích -> phải fail
    ref_item = {"id": "T_REF", "expected_behavior": "refuse", "refusal_type": "true_ood", "required_answer_units": []}
    assert score_benchmark_300_item(ref_item, {"refused": True, "answer": ""}, {})["pass_answer"] is False
    assert (
        score_benchmark_300_item(
            ref_item,
            {"refused": True, "answer": "Kho dữ liệu hiện không có thông tin xác thực về giống cây này."},
            {},
        )["pass_answer"]
        is True
    )

    # 2) Câu 3-unit (3-hop): chỉ khớp 2/3 (0.6667 < 0.75) phải fail; khớp 3/3 phải pass
    hop3_item = {
        "id": "T_3HOP",
        "category": "3-hop_vat_tu_hoat_chat_cay_canh_tac",
        "expected_behavior": "answer",
        "required_answer_units": ["Radiant 60EC", "vôi bột", "bệnh gỉ sắt"],
    }
    ret_ok = {
        "text_units": [{"unit_id": "u:1:0000", "clean_text": "Sử dụng Radiant 60EC, bón vôi bột phòng trừ bệnh gỉ sắt."}],
        "facts": [],
        "relationships": [],
        "communities": [],
    }
    res_2of3 = {"refused": False, "answer": "Sử dụng Radiant 60EC và bón vôi bột theo quy trình.", "citations": []}
    res_3of3 = {"refused": False, "answer": "Sử dụng Radiant 60EC kết hợp vôi bột để phòng bệnh gỉ sắt.", "citations": []}
    assert score_benchmark_300_item(hop3_item, res_2of3, ret_ok)["pass_answer"] is False
    assert score_benchmark_300_item(hop3_item, res_3of3, ret_ok)["pass_answer"] is True

    # 3) Nhiều câu bịa đặt ngoài ngữ cảnh (ungrounded_sentence_rate > 0.35) -> fail dù đủ từ khóa
    res_ungrounded = {
        "refused": False,
        "answer": (
            "Sử dụng Radiant 60EC kết hợp vôi bột để phòng bệnh gỉ sắt. "
            "Hành tinh Sao Hỏa quay quanh quỹ đạo mặt trời. "
            "Chiếc xe đạp màu xanh chạy trên xa lộ cao tốc."
        ),
        "citations": [],
    }
    sc_bad = score_benchmark_300_item(hop3_item, res_ungrounded, ret_ok)
    assert sc_bad["ungrounded_sentence_rate"] > 0.35
    assert sc_bad["pass_answer"] is False


def test_equal_length_budget_and_untruncated_codex_judge_artifacts():
    from scripts.eval_thesis_benchmark import MAX_OFFLINE_ANSWER_CHARS

    assert MAX_OFFLINE_ANSWER_CHARS == 1800
    judge_p = Path("data/runs/eval_v53_benchmark_v2_codex_judge.json")
    assert judge_p.exists()
    judge = json.loads(judge_p.read_text(encoding="utf-8"))
    assert judge["v53_held_out_test_105"]["hybrid"]["truncated_answers_count"] == 0
    assert judge["v53_held_out_test_105"]["vector_only"]["truncated_answers_count"] == 0
    assert "gwets_ac1" in judge["self_preference_bias_audit_v1"]
    assert judge["post_aggregation_rubric_invariants"]["blind_evaluation"] is True
    assert judge["v53_held_out_test_105"]["hybrid"]["by_hop"]["3-hop"]["n"] >= 20

    b1_raw = Path("data/runs/codex_judge_batches/v53_test_batch_01.json").read_text(encoding="utf-8")
    assert '"blind_id"' in b1_raw
    for leak in ('"vector_only"', '"hybrid"', '"uid_key"', '"retrieved_digest"'):
        assert leak not in b1_raw

    audit_rows = [
        json.loads(ln)
        for ln in Path("data/benchmark/human_judge_audit_50.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(audit_rows) == 50
    assert all("gpt_passed" not in r for r in audit_rows)

