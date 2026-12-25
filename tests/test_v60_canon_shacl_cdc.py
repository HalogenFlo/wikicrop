"""Test-First (RED) cho Pha 2 WikiCrop-KG v6.0: EDC, đơn vị, chiếu cạnh N-ary, SHACL & CDC."""

from __future__ import annotations

from pathlib import Path


def test_f73_composite_key_prevents_cross_stage_and_part_conflict() -> None:
    from wikicrop_kg.canonicalize.edc_v60 import (
        canonicalize_bundle_v60,
        composite_trait_bucket_key,
        mark_conflicts_v60,
    )

    obs = [
        {
            "fact_id": "o1",
            "subject_key": "variety:lua:st25",
            "attribute_canonical": "Chiều cao",
            "qualifier_part": "cây",
            "stage_name": "cây con",
            "season": "Đông Xuân",
            "gia_tri_min": 25.0,
            "gia_tri_max": 30.0,
            "canonical_value_min": 25.0,
            "canonical_value_max": 30.0,
            "canonical_unit": "cm",
            "unit_conversion_status": "canonical",
        },
        {
            "fact_id": "o2",
            "subject_key": "variety:lua:st25",
            "attribute_canonical": "Chiều cao",
            "qualifier_part": "cây",
            "stage_name": "trưởng thành",
            "season": "Đông Xuân",
            "gia_tri_min": 105.0,
            "gia_tri_max": 110.0,
            "canonical_value_min": 105.0,
            "canonical_value_max": 110.0,
            "canonical_unit": "cm",
            "unit_conversion_status": "canonical",
        },
        # True conflict in the SAME composite key (same stage & part & season)
        {
            "fact_id": "o3",
            "subject_key": "variety:lua:st25",
            "attribute_canonical": "Chiều cao",
            "qualifier_part": "cây",
            "stage_name": "trưởng thành",
            "season": "Đông Xuân",
            "gia_tri_min": 150.0,
            "gia_tri_max": 160.0,
            "canonical_value_min": 150.0,
            "canonical_value_max": 160.0,
            "canonical_unit": "cm",
            "unit_conversion_status": "canonical",
        },
    ]
    assert composite_trait_bucket_key(obs[0]) != composite_trait_bucket_key(obs[1])
    assert composite_trait_bucket_key(obs[1]) == composite_trait_bucket_key(obs[2])
    conflicts = mark_conflicts_v60(obs)
    assert obs[0]["conflict_flag"] is False
    assert obs[1]["conflict_flag"] is True
    assert obs[2]["conflict_flag"] is True
    assert conflicts == 2

    # Same concept collapses to 1 canonical TinhTrang entity while keeping separate observations
    entities = [
        {"entity_key": "t1", "sub_label": "TinhTrang", "ten": "Chiều cao cây", "aliases": []},
        {"entity_key": "t2", "sub_label": "TinhTrang", "ten": "Chiều cao cây con", "aliases": []},
        {"entity_key": "c1", "sub_label": "CongDungSanPham", "ten": "ăn tươi", "aliases": []},
        {"entity_key": "c2", "sub_label": "CongDungSanPham", "ten": "Ăn tươi", "aliases": []},
        {"entity_key": "s1", "sub_label": "SanPhamVatTu", "ten": "Phân Urê", "aliases": []},
        {"entity_key": "s2", "sub_label": "SanPhamVatTu", "ten": "Phân đạm ure", "aliases": []},
    ]
    canon = canonicalize_bundle_v60(entities=entities, observations=obs, relationships=[])
    tinh_trangs = [e for e in canon["entities"] if e["sub_label"] == "TinhTrang"]
    assert len(tinh_trangs) == 1
    assert tinh_trangs[0]["ten"] == "Chiều cao"
    assert len([e for e in canon["entities"] if e["sub_label"] == "CongDungSanPham"]) == 1
    assert len([e for e in canon["entities"] if e["sub_label"] == "SanPhamVatTu"]) == 1


def test_f78_biological_and_chemical_guards_prevent_alias_hijacking() -> None:
    from wikicrop_kg.canonicalize.edc_v60 import can_merge_entities_v60, scope_growth_stage_key

    assert can_merge_entities_v60(
        {"sub_label": "SauBenh", "ten": "Bệnh thán thư", "aliases": ["đốm lá"]},
        {"sub_label": "SauBenh", "ten": "Bệnh đốm lá", "aliases": []},
    ) is False
    assert can_merge_entities_v60(
        {"sub_label": "SauBenh", "ten": "Sâu đục quả", "aliases": []},
        {"sub_label": "SauBenh", "ten": "Sâu xám", "aliases": []},
    ) is False
    assert can_merge_entities_v60(
        {"sub_label": "HoatChatDuongChat", "ten": "Kali", "aliases": ["K2O"]},
        {"sub_label": "HoatChatDuongChat", "ten": "K2O", "aliases": []},
    ) is False
    assert can_merge_entities_v60(
        {"sub_label": "HoatChatDuongChat", "ten": "Lân", "aliases": []},
        {"sub_label": "SanPhamVatTu", "ten": "Super lân", "aliases": []},
    ) is False
    assert can_merge_entities_v60(
        {"sub_label": "SanPhamVatTu", "ten": "Phân Urê", "aliases": []},
        {"sub_label": "SanPhamVatTu", "ten": "Phân đạm ure", "aliases": []},
    ) is True

    k_soy = scope_growth_stage_key("R1", crop_slug="dau_tuong")
    k_rice = scope_growth_stage_key("R1", crop_slug="lua")
    assert k_soy != k_rice


def test_f79_unit_norm_v60_preserves_meteorology_brix_calendar_month_and_ocr() -> None:
    from wikicrop_kg.verify.unit_norm_v60 import normalize_observation_unit_v60

    rain = normalize_observation_unit_v60(
        {"attribute_canonical": "Lượng mưa", "raw_value": "2000-5000", "unit_raw": "mm/năm", "gia_tri_min": 2000.0, "gia_tri_max": 5000.0}
    )
    assert rain["canonical_unit"] == "mm/năm"
    assert rain["canonical_value_min"] == 2000.0

    brix = normalize_observation_unit_v60(
        {"attribute_canonical": "Độ ngọt", "raw_value": "14-16", "unit_raw": "độ Brix", "gia_tri_min": 14.0, "gia_tri_max": 16.0}
    )
    assert brix["canonical_unit"] == "°Brix"

    cal = normalize_observation_unit_v60(
        {"attribute_canonical": "Thời vụ thu hoạch", "raw_value": "tháng 11-12", "unit_raw": "tháng", "gia_tri_min": 11.0, "gia_tri_max": 12.0}
    )
    assert cal["canonical_unit"] == "calendar_month"

    sal = normalize_observation_unit_v60(
        {"attribute_canonical": "Chịu mặn", "raw_value": "3-4%", "unit_raw": "%", "gia_tri_min": 3.0, "gia_tri_max": 4.0}
    )
    assert sal["canonical_unit"] == "‰"

    sao = normalize_observation_unit_v60(
        {"attribute_canonical": "Năng suất", "raw_value": "250", "unit_raw": "kg/sào", "gia_tri_min": 250.0, "gia_tri_max": 250.0}
    )
    assert sao["unit_conversion_status"] == "unconverted"

    yield_fruit = normalize_observation_unit_v60(
        {"attribute_canonical": "Năng suất", "raw_value": "32", "unit_raw": "tấn quả/ha", "gia_tri_min": 32.0, "gia_tri_max": 32.0}
    )
    assert yield_fruit["canonical_unit"] == "tấn/ha"
    assert yield_fruit["unit_conversion_status"] == "canonical"

    ocr_temp = normalize_observation_unit_v60(
        {"attribute_canonical": "Nhiệt độ", "raw_value": "160-200", "unit_raw": "°C", "gia_tri_min": 160.0, "gia_tri_max": 200.0}
    )
    assert ocr_temp["ocr_temp_suspect"] is True
    assert ocr_temp["gia_tri_min"] == 160.0  # Never silently divide by 10!

    ocr_brix = normalize_observation_unit_v60(
        {"attribute_canonical": "Độ Brix", "raw_value": "180-240", "unit_raw": "°Brix", "gia_tri_min": 180.0, "gia_tri_max": 240.0}
    )
    assert ocr_brix["ocr_temp_suspect"] is True
    assert ocr_brix["gia_tri_min"] == 180.0


def test_projection_v60_materializes_binary_edges_and_shacl_gate() -> None:
    from wikicrop_kg.graph.projection_v60 import (
        annotate_banned_bvtv_v60,
        materialize_binary_edges_v60,
    )
    from wikicrop_kg.verify.shacl_gate import validate_graph_shacl_v60

    facts = [
        {
            "fact_id": "pg1",
            "fact_type": "HuongDanDacTri",
            "subject_key": "crop:lua",
            "target_pest_keys": ["pest:dao_on"],
            "product_keys": ["prod:amistar"],
            "active_ingredient_keys": ["act:azoxystrobin"],
            "materials": ["Azoxystrobin", "Paraquat"],
            "evidence": [{"unit_id": "u:1:0001", "quote": "Phun Azoxystrobin trị đạo ôn, tránh Paraquat", "char_start": 0, "char_end": 43}],
        },
        {
            "fact_id": "obs_cmp",
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "variety:lua:st25",
            "baseline_subject_key": "variety:lua:om5451",
            "comparison_type": "relative_delta",
            "evidence": [{"unit_id": "u:1:0002", "quote": "ST25 cao hơn OM5451", "char_start": 0, "char_end": 19}],
        },
    ]
    annotate_banned_bvtv_v60(facts)
    assert facts[0]["regulatory_status"] == "banned_or_withdrawn_vn"
    assert "Paraquat" in facts[0]["banned_materials"]

    projected = materialize_binary_edges_v60(facts, existing_edges=[])
    sigs = {(e["rel_type"], e["src_key"], e["dst_key"]) for e in projected}
    assert ("DAC_TRI_CHO", "act:azoxystrobin", "pest:dao_on") in sigs
    assert ("CHUA_HOAT_CHAT", "prod:amistar", "act:azoxystrobin") in sigs
    assert ("SU_DUNG_VAT_TU", "crop:lua", "act:azoxystrobin") in sigs
    assert ("DOI_CHUNG_VOI", "variety:lua:st25", "variety:lua:om5451") in sigs
    assert all(e["quote"] and e["char_end"] > e["char_start"] for e in projected)

    entities = [
        {"entity_key": "crop:lua", "sub_label": "CayTrong", "ten": "Lúa", "aliases": []},
        {"entity_key": "variety:lua:st25", "sub_label": "GiongCay", "ten": "Lúa ST25", "aliases": ["ST25"]},
        {"entity_key": "variety:lua:om5451", "sub_label": "GiongCay", "ten": "Lúa OM5451", "aliases": ["OM5451"]},
        {"entity_key": "pest:dao_on", "sub_label": "SauBenh", "ten": "Bệnh đạo ôn", "aliases": []},
        {"entity_key": "prod:amistar", "sub_label": "SanPhamVatTu", "ten": "Amistar", "aliases": []},
        {"entity_key": "act:azoxystrobin", "sub_label": "HoatChatDuongChat", "ten": "Azoxystrobin", "aliases": []},
    ]
    clean_res = validate_graph_shacl_v60(entities=entities, facts=facts, relationships=projected, communities=[])
    assert clean_res["passed"] is True
    assert clean_res["violations"] == []

    # Bad edge (empty quote / reversed direction) must FAIL SHACL gate
    bad_edges = projected + [
        {"rel_type": "BI_HAI_BOI", "src_key": "pest:dao_on", "dst_key": "crop:lua", "src_label": "SauBenh", "dst_label": "CayTrong", "quote": ""},
    ]
    bad_res = validate_graph_shacl_v60(entities=entities, facts=facts, relationships=bad_edges, communities=[])
    assert bad_res["passed"] is False
    assert len(bad_res["violations"]) >= 2


def test_cdc_sync_skips_unchanged_supersedes_modified_and_merges_new(tmp_path: Path) -> None:
    from wikicrop_kg.graph.cdc_sync import apply_cdc_sync_v60

    state_path = tmp_path / "cdc_state.json"
    pages_v1 = [
        {"page_id": 1, "content_hash": "aaa", "facts": [{"fact_id": "f1", "value": "6 tấn/ha"}]},
        {"page_id": 2, "content_hash": "bbb", "facts": [{"fact_id": "f2", "value": "100 ngày"}]},
    ]
    r1 = apply_cdc_sync_v60(pages_v1, state_path=state_path)
    assert r1["inserted_pages"] == [1, 2]
    assert r1["skipped_pages"] == []

    pages_v2 = [
        {"page_id": 1, "content_hash": "aaa", "facts": [{"fact_id": "f1", "value": "6 tấn/ha"}]},
        {"page_id": 2, "content_hash": "bbb_new", "facts": [{"fact_id": "f2_v2", "value": "105 ngày"}]},
        {"page_id": 3, "content_hash": "ccc", "facts": [{"fact_id": "f3", "value": "chịu mặn 3‰"}]},
    ]
    r2 = apply_cdc_sync_v60(pages_v2, state_path=state_path)
    assert r2["skipped_pages"] == [1]
    assert r2["updated_pages"] == [2]
    assert r2["inserted_pages"] == [3]
    assert "f2" in r2["superseded_fact_ids"]
    assert "f2_v2" in r2["active_fact_ids"]
    assert "f3" in r2["active_fact_ids"]


def test_edc_env_beats_sanphamvattu_collision() -> None:
    from wikicrop_kg.canonicalize.edc_v60 import canonicalize_bundle_v60

    entities_in = [
        {"entity_key": "dieukienmoitruong:dat", "sub_label": "DieuKienMoiTruong", "label": "KhaiNiemMien", "ten": "đất", "aliases": []},
        {"entity_key": "sanphamvattu:dat", "sub_label": "SanPhamVatTu", "label": "KhaiNiemMien", "ten": "đất", "aliases": []},
    ]
    res = canonicalize_bundle_v60(entities_in, [], [])
    ents = res["entities"]
    assert len(ents) == 1
    assert ents[0]["entity_key"] == "dieukienmoitruong:dat"
    assert ents[0]["sub_label"] == "DieuKienMoiTruong"


def test_edc_nhomcay_beats_sanphamvattu_and_infer_taxon_rank() -> None:
    from wikicrop_kg.canonicalize.edc_v60 import canonicalize_bundle_v60
    from wikicrop_kg.graph.neo4j_loader_v60 import infer_taxon_rank

    entities_in = [
        {"entity_key": "nhomcay:cay_ho_dau", "sub_label": "NhomCay", "label": "ThucTheCayTrong", "ten": "Cây họ đậu", "aliases": []},
        {"entity_key": "sanphamvattu:cay_ho_dau", "sub_label": "SanPhamVatTu", "label": "KhaiNiemMien", "ten": "cây họ đậu", "aliases": []},
    ]
    res = canonicalize_bundle_v60(entities_in, [], [])
    assert len(res["entities"]) == 1
    assert res["entities"][0]["entity_key"] == "nhomcay:cay_ho_dau"
    assert res["entities"][0]["sub_label"] == "NhomCay"

    assert infer_taxon_rank("Plantae") == "gioi"
    assert infer_taxon_rank("Magnoliophyta") == "nganh"
    assert infer_taxon_rank("Poales") == "bo"
    assert infer_taxon_rank("Lepidoptera") == "bo"
    assert infer_taxon_rank("Poaceae") == "ho"
    assert infer_taxon_rank("Rutaceae") == "ho"
    assert infer_taxon_rank("Fabaceae") == "ho"
    assert infer_taxon_rank("Faboideae") == "phan_ho"
    assert infer_taxon_rank("Andropogoneae") == "tong"
    assert infer_taxon_rank("Oryza", parents=["Poaceae"]) == "chi"
    assert infer_taxon_rank("Citrus", parents=["Rutaceae"]) == "chi"
    assert infer_taxon_rank("Oryza sativa") == "loai"
    assert infer_taxon_rank("Citrus maxima") == "loai"
    assert infer_taxon_rank("Brassica napus subsp. napus") == "duoi_loai"
    # New edge-case taxon ranks (hybrids, hyphenated epithets, abbreviations, Vietnamese prefixes)
    assert infer_taxon_rank("Citrus × sinensis") == "loai"
    assert infer_taxon_rank("Musa × paradisiaca") == "loai"
    assert infer_taxon_rank("× Triticosecale") == "chi"
    assert infer_taxon_rank("× Triticosecale semisecale") == "loai"
    assert infer_taxon_rank("Coix lacryma-jobi") == "loai"
    assert infer_taxon_rank("Echinochloa crus-galli") == "loai"
    assert infer_taxon_rank("S.ajanhuiri") == "loai"
    assert infer_taxon_rank("A. h. fastigiata") == "duoi_loai"
    assert infer_taxon_rank("Zea Mays L.") == "loai"
    assert infer_taxon_rank("lớp 2 lá mầm") == "lop"
    assert infer_taxon_rank("chi Chuối") == "chi"

    # PhanLoaiSinhHoc prefix/suffix & Vietnamese family alias normalization
    taxon_bundle = canonicalize_bundle_v60(
        [
            {"entity_key": "phanloaisinhhoc:poaceae", "sub_label": "PhanLoaiSinhHoc", "label": "KhaiNiemMien", "ten": "Poaceae", "aliases": []},
            {"entity_key": "phanloaisinhhoc:ho_poaceae", "sub_label": "PhanLoaiSinhHoc", "label": "KhaiNiemMien", "ten": "Họ Poaceae", "aliases": []},
            {"entity_key": "phanloaisinhhoc:poaceae_bo", "sub_label": "PhanLoaiSinhHoc", "label": "KhaiNiemMien", "ten": "Poaceae (Bộ)", "aliases": []},
            {"entity_key": "phanloaisinhhoc:fabaceae", "sub_label": "PhanLoaiSinhHoc", "label": "KhaiNiemMien", "ten": "Fabaceae", "aliases": []},
            {"entity_key": "phanloaisinhhoc:ho_dau", "sub_label": "PhanLoaiSinhHoc", "label": "KhaiNiemMien", "ten": "họ Đậu", "aliases": []},
        ],
        [],
        [],
    )
    by_tk = {e["entity_key"]: e for e in taxon_bundle["entities"]}
    assert set(by_tk.keys()) == {"phanloaisinhhoc:poaceae", "phanloaisinhhoc:fabaceae"}
    assert "họ Đậu" in by_tk["phanloaisinhhoc:fabaceae"]["aliases"]


def test_v61_parent_scoped_er_merges_prefixes_and_unique_codes_zero_ctcr() -> None:
    from wikicrop_kg.canonicalize.edc_v60 import can_merge_entities_v60, canonicalize_bundle_v60

    # CayTrong prefix dedup
    assert can_merge_entities_v60(
        {"sub_label": "CayTrong", "ten": "Bưởi", "aliases": []},
        {"sub_label": "CayTrong", "ten": "Cây bưởi", "aliases": []},
    ) is True
    # GiongCay prefix dedup
    assert can_merge_entities_v60(
        {"sub_label": "GiongCay", "ten": "Lúa ST25", "aliases": []},
        {"sub_label": "GiongCay", "ten": "Giống lúa ST25", "aliases": []},
    ) is True
    # Different crops sharing a code MUST NOT merge directly
    assert can_merge_entities_v60(
        {"sub_label": "GiongCay", "ten": "Lúa HT1", "aliases": []},
        {"sub_label": "GiongCay", "ten": "Cà chua HT1", "aliases": []},
    ) is False

    entities = [
        {"entity_key": "caytrong:buoi", "sub_label": "CayTrong", "ten": "Bưởi", "aliases": []},
        {"entity_key": "caytrong:cay_buoi", "sub_label": "CayTrong", "ten": "Cây bưởi", "aliases": []},
        {"entity_key": "caytrong:lua", "sub_label": "CayTrong", "ten": "Lúa", "aliases": []},
        {"entity_key": "caytrong:ca_chua", "sub_label": "CayTrong", "ten": "Cà chua", "aliases": []},
        {"entity_key": "giongcay:lua_st25", "sub_label": "GiongCay", "ten": "Lúa ST25", "aliases": []},
        {"entity_key": "giongcay:giong_lua_st25", "sub_label": "GiongCay", "ten": "Giống lúa ST25", "aliases": []},
        {"entity_key": "giongcay:st25", "sub_label": "GiongCay", "ten": "ST25", "aliases": []},
        # Ambiguous code HT1 across 2 distinct crops -> must NOT merge!
        {"entity_key": "giongcay:lua_ht1", "sub_label": "GiongCay", "ten": "Lúa HT1", "aliases": []},
        {"entity_key": "giongcay:ca_chua_ht1", "sub_label": "GiongCay", "ten": "Cà chua HT1", "aliases": []},
        {"entity_key": "giongcay:ht1", "sub_label": "GiongCay", "ten": "HT1", "aliases": []},
    ]
    obs = [
        {"fact_id": "f1", "subject_key": "giongcay:st25", "subject_name": "ST25", "unit_id": "u:1:0001", "evidence": [{"unit_id": "u:1:0001", "quote": "ST25 đạt 8 tấn/ha"}]},
        {"fact_id": "f2", "subject_key": "giongcay:giong_lua_st25", "subject_name": "Giống lúa ST25", "unit_id": "u:1:0002", "evidence": [{"unit_id": "u:1:0002", "quote": "Giống lúa ST25 kháng bạc lá"}]},
    ]
    rels = [
        {"rel_type": "BAO_GOM", "src_key": "caytrong:lua", "dst_key": "giongcay:lua_st25", "unit_id": "u:1:0001", "quote": "Lúa ST25"},
        {"rel_type": "BAO_GOM", "src_key": "caytrong:lua", "dst_key": "giongcay:lua_ht1", "unit_id": "u:1:0003", "quote": "Lúa HT1"},
        {"rel_type": "BAO_GOM", "src_key": "caytrong:ca_chua", "dst_key": "giongcay:ca_chua_ht1", "unit_id": "u:2:0001", "quote": "Cà chua HT1"},
    ]
    res = canonicalize_bundle_v60(entities=entities, observations=obs, relationships=rels)
    buoi_nodes = [e for e in res["entities"] if e["sub_label"] == "CayTrong" and "bưởi" in e["ten"].lower()]
    assert len(buoi_nodes) == 1
    assert buoi_nodes[0]["ten"] == "Bưởi"
    assert "Cây bưởi" in buoi_nodes[0]["aliases"]

    st25_nodes = [e for e in res["entities"] if e["sub_label"] == "GiongCay" and "st25" in e["ten"].lower()]
    assert len(st25_nodes) == 1
    assert st25_nodes[0]["ten"] == "Lúa ST25"
    assert "ST25" in st25_nodes[0]["aliases"]
    assert "Giống lúa ST25" in st25_nodes[0]["aliases"]
    assert all(o["subject_key"] == st25_nodes[0]["entity_key"] for o in res["observations"])
    assert all(o["subject_name"] == "Lúa ST25" for o in res["observations"])

    # Ambiguous HT1 must remain 3 distinct nodes (zero cross-species false merge)
    ht1_nodes = [e for e in res["entities"] if e["sub_label"] == "GiongCay" and "ht1" in e["ten"].lower()]
    assert len(ht1_nodes) == 3
    assert res["ctcr"] == 0.0
    assert res["pcr_facts"] == 1.0
    assert res["pcr_rels"] == 1.0


def test_v62_hyphen_and_crop_prefix_omitted_variety_er_zero_ctcr() -> None:
    from wikicrop_kg.canonicalize.edc_v60 import can_merge_entities_v60, canonicalize_bundle_v60

    # Hyphen-normalized exact variety matches
    assert can_merge_entities_v60(
        {"sub_label": "GiongCay", "ten": "KPS-2", "aliases": []},
        {"sub_label": "GiongCay", "ten": "KPS2", "aliases": []},
    ) is True
    assert can_merge_entities_v60(
        {"sub_label": "GiongCay", "ten": "Điều Ab05-08", "aliases": []},
        {"sub_label": "GiongCay", "ten": "Giống điều AB0508", "aliases": []},
    ) is True

    entities = [
        {"entity_key": "caytrong:lua", "sub_label": "CayTrong", "ten": "Lúa", "aliases": []},
        {"entity_key": "caytrong:ngo", "sub_label": "CayTrong", "ten": "Ngô", "aliases": []},
        {"entity_key": "caytrong:dieu", "sub_label": "CayTrong", "ten": "Điều", "aliases": []},
        {"entity_key": "caytrong:lac", "sub_label": "CayTrong", "ten": "Lạc", "aliases": []},
        {"entity_key": "caytrong:bong_vai", "sub_label": "CayTrong", "ten": "Bông vải", "aliases": []},
        # 6 duplicate pairs that should merge cleanly
        {"entity_key": "giongcay:kps_2", "sub_label": "GiongCay", "ten": "KPS-2", "aliases": []},
        {"entity_key": "giongcay:kps2", "sub_label": "GiongCay", "ten": "KPS2", "aliases": []},
        {"entity_key": "giongcay:dieu_ab05_08", "sub_label": "GiongCay", "ten": "Điều Ab05-08", "aliases": []},
        {"entity_key": "giongcay:giong_dieu_ab0508", "sub_label": "GiongCay", "ten": "Giống điều AB0508", "aliases": []},
        {"entity_key": "giongcay:lua_japonica_ds1", "sub_label": "GiongCay", "ten": "Lúa Japonica DS1", "aliases": []},
        {"entity_key": "giongcay:japonica_ds1", "sub_label": "GiongCay", "ten": "Japonica DS1", "aliases": []},
        {"entity_key": "giongcay:lua_nep_ir4625", "sub_label": "GiongCay", "ten": "Lúa nếp IR4625", "aliases": []},
        {"entity_key": "giongcay:nep_ir4625", "sub_label": "GiongCay", "ten": "Nếp IR4625", "aliases": []},
        {"entity_key": "giongcay:nk67_bt_gt", "sub_label": "GiongCay", "ten": "NK67 BT/GT", "aliases": []},
        {"entity_key": "giongcay:giong_ngo_nk67_bt_gt", "sub_label": "GiongCay", "ten": "Giống ngô NK67 BT/GT", "aliases": []},
        {"entity_key": "giongcay:nk7328_bt_gt", "sub_label": "GiongCay", "ten": "NK7328 BT/GT", "aliases": []},
        {"entity_key": "giongcay:giong_ngo_nk7328_bt_gt", "sub_label": "GiongCay", "ten": "Giống ngô NK7328 BT/GT", "aliases": []},
        # Must remain DISTINCT
        {"entity_key": "giongcay:lac_l18", "sub_label": "GiongCay", "ten": "Lạc L18", "aliases": []},
        {"entity_key": "giongcay:l18", "sub_label": "GiongCay", "ten": "L18", "aliases": []},
        {"entity_key": "giongcay:bong_vai_l18", "sub_label": "GiongCay", "ten": "Bông vải L18", "aliases": []},
        {"entity_key": "giongcay:ir64", "sub_label": "GiongCay", "ten": "IR64", "aliases": []},
        {"entity_key": "giongcay:ir64_saltol", "sub_label": "GiongCay", "ten": "IR64 Saltol", "aliases": []},
        {"entity_key": "giongcay:nk66", "sub_label": "GiongCay", "ten": "NK66", "aliases": []},
        {"entity_key": "giongcay:nk66_bt", "sub_label": "GiongCay", "ten": "NK66 Bt", "aliases": []},
        {"entity_key": "giongcay:nk66_gt", "sub_label": "GiongCay", "ten": "NK66 GT", "aliases": []},
    ]
    rels = [
        {"rel_type": "BAO_GOM", "src_key": "caytrong:lua", "dst_key": "giongcay:lua_japonica_ds1", "unit_id": "u:1:0001", "quote": "Lúa Japonica DS1"},
        {"rel_type": "BAO_GOM", "src_key": "caytrong:lua", "dst_key": "giongcay:lua_nep_ir4625", "unit_id": "u:1:0002", "quote": "Lúa nếp IR4625"},
        {"rel_type": "BAO_GOM", "src_key": "caytrong:lua", "dst_key": "giongcay:ir64", "unit_id": "u:1:0003", "quote": "IR64"},
        {"rel_type": "BAO_GOM", "src_key": "caytrong:lua", "dst_key": "giongcay:ir64_saltol", "unit_id": "u:1:0004", "quote": "IR64 Saltol"},
        {"rel_type": "BAO_GOM", "src_key": "caytrong:ngo", "dst_key": "giongcay:giong_ngo_nk67_bt_gt", "unit_id": "u:2:0001", "quote": "Giống ngô NK67 BT/GT"},
        {"rel_type": "BAO_GOM", "src_key": "caytrong:ngo", "dst_key": "giongcay:giong_ngo_nk7328_bt_gt", "unit_id": "u:2:0002", "quote": "Giống ngô NK7328 BT/GT"},
        {"rel_type": "BAO_GOM", "src_key": "caytrong:ngo", "dst_key": "giongcay:nk66_bt", "unit_id": "u:2:0003", "quote": "NK66 Bt"},
        {"rel_type": "BAO_GOM", "src_key": "caytrong:ngo", "dst_key": "giongcay:nk66_gt", "unit_id": "u:2:0004", "quote": "NK66 GT"},
        {"rel_type": "BAO_GOM", "src_key": "caytrong:lac", "dst_key": "giongcay:lac_l18", "unit_id": "u:3:0001", "quote": "Lạc L18"},
        {"rel_type": "BAO_GOM", "src_key": "caytrong:bong_vai", "dst_key": "giongcay:bong_vai_l18", "unit_id": "u:4:0001", "quote": "Bông vải L18"},
    ]
    res = canonicalize_bundle_v60(entities=entities, observations=[], relationships=rels)
    vars_only = [e for e in res["entities"] if e["sub_label"] == "GiongCay"]
    def _find(sub: str) -> list[dict]:
        return [e for e in vars_only if sub in e["ten"].lower() or any(sub in a.lower() for a in e.get("aliases") or [])]

    assert len(_find("kps")) == 1
    assert len(_find("ab05")) == 1
    assert len(_find("ds1")) == 1
    assert len(_find("ir4625")) == 1
    nk67 = _find("nk67")
    assert len(nk67) == 1
    assert nk67[0]["ten"] == "Ngô NK67 BT/GT"
    assert "Giống ngô NK67 BT/GT" in nk67[0]["aliases"]
    assert "NK67 BT/GT" in nk67[0]["aliases"]
    nk7328 = _find("nk7328")
    assert len(nk7328) == 1
    assert nk7328[0]["ten"] == "Ngô NK7328 BT/GT"
    assert "Giống ngô NK7328 BT/GT" in nk7328[0]["aliases"]

    # Must stay separate
    assert len([e for e in vars_only if "l18" in e["ten"].lower()]) == 3
    assert len([e for e in vars_only if "ir64" in e["ten"].lower()]) == 2
    assert len([e for e in vars_only if "nk66" in e["ten"].lower()]) == 3
    assert res["ctcr"] == 0.0
    assert res["remaining_code_sharing_clusters"] == 3


def test_v63_strict_edge_normalization_reanchor_and_shacl_zero_orphan() -> None:
    from wikicrop_kg.graph.projection_v60 import materialize_binary_edges_v60
    from wikicrop_kg.verify.shacl_gate import validate_graph_shacl_v60

    entities = [
        {"entity_key": "crop:buoi", "sub_label": "CayTrong", "ten": "Bưởi", "aliases": []},
        {"entity_key": "crop:dua_hau", "sub_label": "CayTrong", "ten": "Dưa hấu", "aliases": []},
        {"entity_key": "pest:rep_sap", "sub_label": "SauBenh", "ten": "Rệp sáp", "aliases": []},
        {"entity_key": "pest:sau_ha", "sub_label": "SauBenh", "ten": "Sâu hà khoai tây", "aliases": []},
        {"entity_key": "sym:heo_vang", "sub_label": "TrieuChung", "ten": "Lá héo vàng", "aliases": []},
        {"entity_key": "sym:nut_trai", "sub_label": "TrieuChung", "ten": "Nứt trái", "aliases": []},
        {"entity_key": "loc:da_lat", "sub_label": "DiaDanh", "ten": "Đà Lạt", "aliases": []},
        {"entity_key": "env:khi_hau_nong", "sub_label": "DieuKienMoiTruong", "ten": "khí hậu nóng", "aliases": []},
    ]
    existing_edges = [
        {
            "rel_type": "THICH_NGHI_TAI",
            "src_key": "pest:sau_ha",
            "dst_key": "loc:da_lat",
            "src_label": "SauBenh",
            "dst_label": "DiaDanh",
            "quote": "Sâu hà khoai tây đã có ở Đà Lạt.",
            "char_start": 0,
            "char_end": 31,
            "unit_id": "u:1:0001",
        },
        {
            "rel_type": "CO_NGUON_GOC_TU",
            "src_key": "crop:dua_hau",
            "dst_key": "env:khi_hau_nong",
            "src_label": "CayTrong",
            "dst_label": "DieuKienMoiTruong",
            "quote": "Dưa hấu có nguồn gốc vùng khí hậu nóng",
            "char_start": 0,
            "char_end": 38,
            "unit_id": "u:2:0001",
        },
        {
            "rel_type": "CO_TRIEU_CHUNG",
            "src_key": "crop:buoi",
            "dst_key": "sym:heo_vang",
            "src_label": "CayTrong",
            "dst_label": "TrieuChung",
            "quote": "Rệp sáp sống và hút nhựa làm lá héo vàng.",
            "char_start": 0,
            "char_end": 41,
            "unit_id": "u:3:0001",
        },
        {
            "rel_type": "CO_TRIEU_CHUNG",
            "src_key": "crop:buoi",
            "dst_key": "sym:nut_trai",
            "src_label": "CayTrong",
            "dst_label": "TrieuChung",
            "quote": "Mưa dầm kéo dài gây hiện tượng nứt trái do thiếu canxi.",
            "char_start": 0,
            "char_end": 55,
            "unit_id": "u:3:0002",
        },
    ]

    norm_rels = materialize_binary_edges_v60(facts=[], existing_edges=existing_edges, entities=entities)
    sigs = {(r["rel_type"], r["src_key"], r["dst_key"]) for r in norm_rels}
    assert ("PHAT_SINH_TAI", "pest:sau_ha", "loc:da_lat") in sigs
    assert ("THICH_HOP_VOI", "crop:dua_hau", "env:khi_hau_nong") in sigs
    assert ("CO_TRIEU_CHUNG", "pest:rep_sap", "sym:heo_vang") in sigs
    # Abiotic disorder with no SauBenh in quote must be dropped (never fabricate a pest!)
    assert all(r["dst_key"] != "sym:nut_trai" for r in norm_rels)
    assert not any(r["rel_type"] == "THICH_NGHI_TAI" and r["src_label"] == "SauBenh" for r in norm_rels)

    # SHACL must catch orphan entities (crop:buoi and sym:nut_trai now have zero references)
    shacl = validate_graph_shacl_v60(entities=entities, facts=[], relationships=norm_rels, communities=[])
    assert shacl["passed"] is False
    orphan_targets = {v["target"] for v in shacl["violations"] if v["code"] == "ORPHAN_ENTITY"}
    assert "crop:buoi" in orphan_targets
    assert "sym:nut_trai" in orphan_targets

    # Passing only referenced entities passes SHACL cleanly with 0 violations
    referenced = {r["src_key"] for r in norm_rels} | {r["dst_key"] for r in norm_rels}
    clean_ents = [e for e in entities if e["entity_key"] in referenced]
    shacl_ok = validate_graph_shacl_v60(entities=clean_ents, facts=[], relationships=norm_rels, communities=[])
    assert shacl_ok["passed"] is True
    assert shacl_ok["violations"] == []


def test_v63_root_causes_baseline_fertilizer_cross_label_and_synonyms() -> None:
    from wikicrop_kg.canonicalize.edc_v60 import canonicalize_bundle_v60
    from wikicrop_kg.graph.build_v60 import _extract_bundle_from_blocks

    blocks = [
        {
            "block_id": "blk:test:0",
            "page_id": 100,
            "result": {
                "entities": [
                    {"local_id": "e1", "sub_label": "CayTrong", "ten": "Đậu tương", "aliases": []},
                    {"local_id": "e2", "sub_label": "GiongCay", "ten": "Lúa ST25", "aliases": []},
                    {"local_id": "e3", "sub_label": "GiongCay", "ten": "Lúa OM5451", "aliases": []},
                    {"local_id": "e4", "sub_label": "CayTrong", "ten": "Chuối", "aliases": []},
                    {"local_id": "e5", "sub_label": "GiongCay", "ten": "chuối", "aliases": []},
                    {"local_id": "e6", "sub_label": "SanPhamVatTu", "ten": "chuối", "aliases": []},
                    {"local_id": "e7", "sub_label": "HoatChatDuongChat", "ten": "Mancozeb", "aliases": []},
                    {"local_id": "e8", "sub_label": "SanPhamVatTu", "ten": "Mancozeb", "aliases": []},
                    {"local_id": "e9", "sub_label": "HoatChatDuongChat", "ten": "NPK", "aliases": []},
                    {"local_id": "e10", "sub_label": "SanPhamVatTu", "ten": "NPK", "aliases": []},
                    {"local_id": "e11", "sub_label": "CayTrong", "ten": "đậu phộng", "aliases": []},
                    {"local_id": "e12", "sub_label": "CayTrong", "ten": "Lạc", "aliases": []},
                    {"local_id": "e13", "sub_label": "NhomCay", "ten": "Cây ăn trái", "aliases": []},
                    {"local_id": "e14", "sub_label": "NhomCay", "ten": "Cây ăn quả", "aliases": []},
                    {"local_id": "e15", "sub_label": "HoatChatDuongChat", "ten": "Kali", "aliases": []},
                    {"local_id": "e16", "sub_label": "HoatChatDuongChat", "ten": "K2O", "aliases": []},
                ],
                "trait_observations": [
                    {
                        "subject_local_id": "e1",
                        "attribute_canonical": "Hàm lượng đạm",
                        "raw_value": "cao hơn",
                        "baseline_subject_name": "thịt",
                        "comparison_type": "relative_delta",
                        "evidence": [{"unit_id": "u:100:0001", "quote": "Đậu nành có nhiều đạm hơn thịt"}],
                    },
                    {
                        "subject_local_id": "e2",
                        "attribute_canonical": "Năng suất",
                        "raw_value": "cao hơn",
                        "baseline_subject_name": "Lúa OM5451",
                        "comparison_type": "relative_delta",
                        "evidence": [{"unit_id": "u:100:0002", "quote": "ST25 năng suất cao hơn OM5451"}],
                    },
                ],
                "pesticide_guidances": [
                    {
                        "subject_local_id": "e1",
                        "target_pest_names": [],
                        "product_names": ["phân DAP", "NPK"],
                        "dosage_text": "100 kg/ha",
                        "evidence": [{"unit_id": "u:100:0003", "quote": "Bón phân DAP 100 kg/ha"}],
                    },
                ],
                "cultivation_steps": [
                    {
                        "subject_local_id": "e2",
                        "phase": "chon_giong",
                        "summary": "Dùng giống Lúa OM5451 làm đối chứng",
                        "input_names": ["Lúa OM5451"],
                        "evidence": [{"unit_id": "u:100:0004", "quote": "Dùng giống Lúa OM5451 làm đối chứng"}],
                    },
                ],
                "direct_relations": [],
            },
        }
    ]

    raw_ents, raw_facts, raw_rels = _extract_bundle_from_blocks(blocks)
    # 1. Baseline "thịt" must NOT invent a fake CayTrong entity
    assert not any(e["ten"].lower() == "thịt" for e in raw_ents)
    # Real plant baseline "Lúa OM5451" keeps its key
    obs_om = next(f for f in raw_facts if f.get("baseline_subject_name") == "Lúa OM5451")
    assert obs_om["baseline_subject_key"] != ""
    obs_meat = next(f for f in raw_facts if f.get("baseline_subject_name") == "thịt")
    assert obs_meat["baseline_subject_key"] == ""
    # 2. Pest-less fertilizer guidance reclassified as BuocCanhTac (phase=bon_phan)
    assert not any(f["fact_type"] == "HuongDanDacTri" for f in raw_facts)
    fert_step = next(f for f in raw_facts if f["fact_type"] == "BuocCanhTac" and f["phase"] == "bon_phan")
    assert "phân DAP" in fert_step["materials"]
    # 3. Cultivar name in input_names must NOT become a fake SanPhamVatTu
    assert not any(e["sub_label"] == "SanPhamVatTu" and "om5451" in e["ten"].lower() for e in raw_ents)

    # 4. Cross-label collision resolution + crop/group synonyms + F-78 chemical guard preserved
    canon = canonicalize_bundle_v60(raw_ents, raw_facts, raw_rels)
    ents = canon["entities"]
    chuoi_nodes = [e for e in ents if e["ten"].lower() == "chuối"]
    assert len(chuoi_nodes) == 1 and chuoi_nodes[0]["sub_label"] == "CayTrong"
    manc_nodes = [e for e in ents if e["ten"].lower() == "mancozeb"]
    assert len(manc_nodes) == 1 and manc_nodes[0]["sub_label"] == "HoatChatDuongChat"
    npk_nodes = [e for e in ents if e["ten"].lower() == "npk"]
    assert len(npk_nodes) == 1 and npk_nodes[0]["sub_label"] == "SanPhamVatTu"
    lac_nodes = [e for e in ents if e["sub_label"] == "CayTrong" and e["ten"].lower() in {"lạc", "đậu phộng"}]
    assert len(lac_nodes) == 1 and lac_nodes[0]["ten"] == "Lạc" and "đậu phộng" in lac_nodes[0]["aliases"]
    fruit_groups = [e for e in ents if e["sub_label"] == "NhomCay" and "ăn" in e["ten"].lower()]
    assert len(fruit_groups) == 1 and fruit_groups[0]["ten"] == "Cây ăn quả nhiệt đới"
    # F-78 preserved: Kali and K2O stay distinct
    assert len([e for e in ents if e["ten"].lower() in {"kali", "k2o"}]) == 2


def test_v63_cross_label_preserves_vietnamese_diacritics_no_false_merge() -> None:
    from wikicrop_kg.canonicalize.edc_v60 import canonicalize_bundle_v60

    entities = [
        {"entity_key": "caytrong:dau_dua", "sub_label": "CayTrong", "ten": "đậu đũa", "aliases": []},
        {"entity_key": "sanphamvattu:dau_dua", "sub_label": "SanPhamVatTu", "ten": "Dầu dừa", "aliases": []},
        {"entity_key": "caytrong:cam", "sub_label": "CayTrong", "ten": "cam", "aliases": []},
        {"entity_key": "sanphamvattu:cam", "sub_label": "SanPhamVatTu", "ten": "cám", "aliases": []},
        {"entity_key": "caytrong:lan", "sub_label": "CayTrong", "ten": "Lan", "aliases": []},
        {"entity_key": "hoatchat:lan", "sub_label": "HoatChatDuongChat", "ten": "Lân", "aliases": []},
        {"entity_key": "caytrong:ca", "sub_label": "CayTrong", "ten": "Cà", "aliases": []},
        {"entity_key": "hoatchat:ca", "sub_label": "HoatChatDuongChat", "ten": "Ca", "aliases": []},
        {"entity_key": "caytrong:man", "sub_label": "CayTrong", "ten": "mận", "aliases": []},
        {"entity_key": "env:man", "sub_label": "DieuKienMoiTruong", "ten": "Mặn", "aliases": []},
    ]
    res = canonicalize_bundle_v60(entities=entities, observations=[], relationships=[])
    assert res["cross_label_merged_count"] == 0
    assert len(res["entities"]) == len(entities)


def test_v64_unit_norm_banned_actives_dual_resistance_and_manga_fix() -> None:
    from wikicrop_kg.canonicalize.edc_v60 import canonicalize_bundle_v60
    from wikicrop_kg.graph.build_v60 import _annotate_dual_resistance_v60, _materialize_banned_actives_v60
    from wikicrop_kg.graph.projection_v60 import annotate_banned_bvtv_v60
    from wikicrop_kg.verify.unit_norm_v60 import normalize_observation_unit_v60

    # 1. Temperature 'o C' & genuine '0 °C' & heat detox are canonical & NOT OCR suspect; '130 C' IS suspect
    t_oc = normalize_observation_unit_v60(
        {"trait_name": "Nhiệt độ thích hợp", "raw_value": "23-29o C", "unit_raw": "o C", "gia_tri_min": 23.0, "gia_tri_max": 29.0}
    )
    assert t_oc["canonical_unit"] == "°C"
    assert t_oc["unit_conversion_status"] == "canonical"
    assert t_oc["ocr_temp_suspect"] is False

    t_zero = normalize_observation_unit_v60(
        {"trait_name": "Nhiệt độ tối thiểu", "raw_value": "0 °C", "unit_raw": "°C", "gia_tri_min": 0.0, "gia_tri_max": 0.0}
    )
    assert t_zero["canonical_unit"] == "°C"
    assert t_zero["ocr_temp_suspect"] is False

    t_detox = normalize_observation_unit_v60(
        {"trait_name": "Nhiệt độ làm giảm chất độc", "raw_value": "trên 170 °C", "unit_raw": "°C", "gia_tri_min": 170.0, "gia_tri_max": None}
    )
    assert t_detox["ocr_temp_suspect"] is False

    t_bad = normalize_observation_unit_v60(
        {"trait_name": "Nhiệt độ ngừng sinh trưởng", "raw_value": "dưới 130 C", "unit_raw": "C", "gia_tri_min": None, "gia_tri_max": 130.0}
    )
    assert t_bad["ocr_temp_suspect"] is True

    # 2. Dimensionless numeric observations normalize while preserving unit_raw=""; regional units stay unconverted
    dim_cnt = normalize_observation_unit_v60(
        {"trait_name": "Số lá mầm", "raw_value": "2", "unit_raw": "", "gia_tri_min": 2.0, "gia_tri_max": 2.0}
    )
    assert dim_cnt["unit_raw"] == ""
    assert dim_cnt["canonical_unit"] == "count"
    assert dim_cnt["unit_conversion_status"] == "canonical"

    dim_ratio = normalize_observation_unit_v60(
        {"trait_name": "Hệ số kinh tế", "raw_value": "0,65-0,8", "unit_raw": "", "gia_tri_min": 0.65, "gia_tri_max": 0.8}
    )
    assert dim_ratio["canonical_unit"] == "ratio"
    assert dim_ratio["unit_conversion_status"] == "canonical"

    reg = normalize_observation_unit_v60(
        {"trait_name": "Lượng bón", "raw_value": "5", "unit_raw": "kg/sào", "gia_tri_min": 5.0, "gia_tri_max": 5.0}
    )
    assert reg["unit_conversion_status"] == "unconverted"

    # 3. Banned BVTV active materialization & CHUA_HOAT_CHAT edges
    ents = [
        {"entity_key": "caytrong:buoi", "sub_label": "CayTrong", "ten": "Bưởi", "aliases": []},
        {"entity_key": "sanphamvattu:regent", "sub_label": "SanPhamVatTu", "ten": "Regent", "aliases": []},
        {"entity_key": "saubenh:con_trung", "sub_label": "SauBenh", "ten": "côn trùng", "aliases": []},
        {"entity_key": "hoatchatduongchat:manga", "sub_label": "HoatChatDuongChat", "ten": "manga", "aliases": []},
        {"entity_key": "hoatchatduongchat:mangan", "sub_label": "HoatChatDuongChat", "ten": "mangan", "aliases": []},
        {"entity_key": "giongcay:manga", "sub_label": "GiongCay", "ten": "Manga", "aliases": []},
    ]
    facts = annotate_banned_bvtv_v60([
        {
            "fact_id": "pg:1",
            "fact_type": "HuongDanDacTri",
            "subject_key": "caytrong:buoi",
            "target_pest_keys": ["saubenh:con_trung"],
            "product_keys": ["sanphamvattu:regent"],
            "active_ingredient_keys": [],
            "materials": ["Regent"],
            "quote": "Dùng Regent xử lý côn trùng hại rễ bưởi.",
            "unit_id": "u:1:0001",
            "char_start": 0,
            "char_end": 41,
        }
    ])
    rels = [
        {"rel_type": "BI_HAI_BOI", "src_key": "caytrong:buoi", "dst_key": "saubenh:con_trung", "quote": "côn trùng hại bưởi"},
        {"rel_type": "KHANG", "src_key": "caytrong:buoi", "dst_key": "saubenh:con_trung", "quote": "kháng trung bình với côn trùng"},
    ]
    added_e, added_r = _materialize_banned_actives_v60(ents, facts, rels)
    assert added_e >= 1
    assert added_r >= 1
    assert any(e["sub_label"] == "HoatChatDuongChat" and e["ten"] == "Fipronil" for e in ents)
    assert any(r["rel_type"] == "CHUA_HOAT_CHAT" and r["src_key"] == "sanphamvattu:regent" for r in rels)
    assert _annotate_dual_resistance_v60(rels) == 1
    assert next(r for r in rels if r["rel_type"] == "KHANG")["resistance_level"] == "moderate_or_partial"

    # 4. HoatChatDuongChat 'manga' merges into 'mangan' while GiongCay 'Manga' stays separate
    canon = canonicalize_bundle_v60(ents, facts, rels)
    mn_nodes = [e for e in canon["entities"] if e["sub_label"] == "HoatChatDuongChat" and e["ten"].lower() in {"manga", "mangan"}]
    assert len(mn_nodes) == 1 and mn_nodes[0]["ten"] == "mangan"
    assert any(e["sub_label"] == "GiongCay" and e["ten"] == "Manga" for e in canon["entities"])

    # 5. Regression: multi-product fact must NEVER Cartesian-multiply CHUA_HOAT_CHAT edges to unrelated products
    from wikicrop_kg.graph.projection_v60 import materialize_binary_edges_v60

    mp_ents = [
        {"entity_key": "caytrong:lua", "sub_label": "CayTrong", "ten": "Lúa", "aliases": []},
        {"entity_key": "saubenh:ray_nau", "sub_label": "SauBenh", "ten": "Rầy nâu", "aliases": []},
        {"entity_key": "sanphamvattu:regent", "sub_label": "SanPhamVatTu", "ten": "Regent", "aliases": []},
        {"entity_key": "sanphamvattu:actara", "sub_label": "SanPhamVatTu", "ten": "Actara", "aliases": []},
        {"entity_key": "sanphamvattu:applaud", "sub_label": "SanPhamVatTu", "ten": "Applaud", "aliases": []},
    ]
    mp_facts = annotate_banned_bvtv_v60([
        {
            "fact_id": "pg:multi",
            "fact_type": "HuongDanDacTri",
            "subject_key": "caytrong:lua",
            "target_pest_keys": ["saubenh:ray_nau"],
            "product_keys": ["sanphamvattu:regent", "sanphamvattu:actara", "sanphamvattu:applaud"],
            "active_ingredient_keys": [],
            "materials": ["Regent", "Actara", "Applaud"],
            "quote": "Luân phiên phun Regent, Actara hoặc Applaud trừ rầy nâu.",
            "unit_id": "u:2:0001",
            "char_start": 0,
            "char_end": 56,
        }
    ])
    mp_rels: list[dict] = []
    _materialize_banned_actives_v60(mp_ents, mp_facts, mp_rels)
    mp_proj = materialize_binary_edges_v60(mp_facts, mp_rels, entities=mp_ents)
    chua_sigs = {(r["src_key"], r["dst_key"]) for r in mp_proj if r["rel_type"] == "CHUA_HOAT_CHAT"}
    assert ("sanphamvattu:regent", "hoatchatduongchat:fipronil") in chua_sigs
    assert ("sanphamvattu:actara", "hoatchatduongchat:fipronil") not in chua_sigs
    assert ("sanphamvattu:applaud", "hoatchatduongchat:fipronil") not in chua_sigs


def test_shacl_catches_dangling_fact_and_edge_references() -> None:
    from wikicrop_kg.verify.shacl_gate import validate_graph_shacl_v60

    entities = [
        {"entity_key": "caytrong:lua", "label": "CayTrong", "sub_label": "CayTrong", "ten": "Lúa"},
        {"entity_key": "saubenh:ray_nau", "label": "SauBenh", "sub_label": "SauBenh", "ten": "Rầy nâu"},
    ]
    facts = [
        {
            "fact_id": "step:1",
            "fact_type": "BuocCanhTac",
            "subject_key": "caytrong:lua",
            "location_keys": ["diadanh:dbscl"],
            "product_keys": ["sanphamvattu:nuoc"],
        }
    ]
    rels = [
        {
            "rel_type": "BI_HAI_BOI",
            "src_key": "caytrong:lua",
            "dst_key": "saubenh:khong_ton_tai",
            "src_label": "CayTrong",
            "dst_label": "SauBenh",
            "quote": "Lúa bị hại bởi rầy nâu.",
            "char_start": 0,
            "char_end": 23,
        }
    ]
    res = validate_graph_shacl_v60(entities, facts, rels, [])
    codes = {v["code"] for v in res["violations"]}
    assert res["passed"] is False
    assert "DANGLING_FACT_ENTITY_KEY" in codes
    assert "DANGLING_EDGE_ENDPOINT" in codes


def test_schema_contract_matches_rules_v60_allowed_signatures() -> None:
    from wikicrop_kg.graph.schema_contract import is_domain_rel_allowed
    from wikicrop_kg.verify.shacl_gate import load_rules_v60

    rules = load_rules_v60()
    missing_in_contract = [
        tuple(sig)
        for sig in rules.get("allowed_edge_signatures", [])
        if not is_domain_rel_allowed(sig[0], sig[1], sig[2])
    ]
    assert missing_in_contract == []


def test_chlorpyrifos_methyl_not_flagged_as_banned_ethyl() -> None:
    from wikicrop_kg.verify.pesticide_safety_gate import detect_banned_bvtv_materials

    assert detect_banned_bvtv_materials(["Chlorpyrifos-methyl"]) == []
    assert detect_banned_bvtv_materials(["Chlorpyrifos methyl"]) == []
    assert detect_banned_bvtv_materials(["Chlorpyrifos Ethyl"]) == ["Chlorpyrifos"]
    assert detect_banned_bvtv_materials(["Chlorpyrifos 48EC"]) == ["Chlorpyrifos"]
    assert detect_banned_bvtv_materials(["Clopyrifos 48EC"]) == ["Chlorpyrifos"]


def test_projection_blocks_non_pesticide_and_household_dac_tri_cho() -> None:
    from wikicrop_kg.graph.projection_v60 import materialize_binary_edges_v60

    ents = [
        {"entity_key": "caytrong:dieu", "sub_label": "CayTrong", "ten": "Điều", "aliases": []},
        {"entity_key": "saubenh:sau_benh", "sub_label": "SauBenh", "ten": "sâu bệnh", "aliases": []},
        {"entity_key": "saubenh:pythium", "sub_label": "SauBenh", "ten": "Pythium", "aliases": []},
        {"entity_key": "sanphamvattu:dau_nhot_thai", "sub_label": "SanPhamVatTu", "ten": "dầu nhớt thải", "aliases": []},
        {"entity_key": "sanphamvattu:phan_huu_co", "sub_label": "SanPhamVatTu", "ten": "phân hữu cơ", "aliases": []},
        {"entity_key": "sanphamvattu:ridomil", "sub_label": "SanPhamVatTu", "ten": "Ridomil", "aliases": []},
    ]
    facts = [
        {
            "fact_id": "pg:test_non_pest",
            "fact_type": "HuongDanDacTri",
            "subject_key": "caytrong:dieu",
            "target_pest_keys": ["saubenh:sau_benh", "saubenh:pythium"],
            "product_keys": ["sanphamvattu:dau_nhot_thai", "sanphamvattu:phan_huu_co", "sanphamvattu:ridomil"],
            "active_ingredient_keys": [],
            "materials": ["dầu nhớt thải", "phân hữu cơ", "Ridomil"],
            "quote": "Dùng dầu nhớt thải, phân hữu cơ và Ridomil.",
            "unit_id": "u:1:0001",
            "char_start": 0,
            "char_end": 43,
        }
    ]
    proj = materialize_binary_edges_v60(facts, [], entities=ents)
    dac_tri_srcs = {r["src_key"] for r in proj if r["rel_type"] == "DAC_TRI_CHO"}
    assert "sanphamvattu:dau_nhot_thai" not in dac_tri_srcs
    assert "sanphamvattu:phan_huu_co" not in dac_tri_srcs
    assert "sanphamvattu:ridomil" in dac_tri_srcs
