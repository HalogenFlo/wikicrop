"""Regression test suite for WikiCrop-KG v6.7 Full Root-Cause Remediation (Tracks A-C contract)."""

from __future__ import annotations

import networkx as nx
import pytest

from wikicrop_kg.canonicalize.edc_v60 import can_merge_entities_v60, mark_conflicts_v60
from wikicrop_kg.graph.build_v60 import build_communities_v60
from wikicrop_kg.graph.projection_v60 import annotate_banned_bvtv_v60, materialize_binary_edges_v60
from wikicrop_kg.verify.pesticide_safety_gate import (
    assess_pesticide_regulatory_status,
    detect_banned_bvtv_materials,
)
from wikicrop_kg.verify.shacl_gate import validate_graph_shacl_v60
from wikicrop_kg.verify.unit_norm_v60 import normalize_observation_unit_v60


def _edge(
    rel_type: str,
    src_key: str,
    dst_key: str,
    src_label: str,
    dst_label: str,
    quote: str = "Trích dẫn kiểm chứng.",
) -> dict:
    return {
        "rel_type": rel_type,
        "src_key": src_key,
        "dst_key": dst_key,
        "src_label": src_label,
        "dst_label": dst_label,
        "quote": quote,
        "char_start": 0,
        "char_end": len(quote),
        "unit_id": "u:1:0000",
        "provenance": "extract_v60",
    }


def _ent(key: str, label: str, ten: str, **extra) -> dict:
    return {
        "entity_key": key,
        "sub_label": label,
        "label": label,
        "ten": ten,
        "aliases": [],
        "cach_goi": [],
        **extra,
    }


def test_v67_toxin_and_contaminant_guard_blocks_bogus_edges() -> None:
    entities = [
        _ent("caytrong:thau_dau", "CayTrong", "Thầu dầu"),
        _ent("hoatchatduongchat:ricin", "HoatChatDuongChat", "Ricin"),
        _ent("sanphamvattu:phan_lan", "SanPhamVatTu", "Phân lân"),
        _ent("hoatchatduongchat:cadimi", "HoatChatDuongChat", "Cadimi"),
    ]
    existing = [
        _edge(
            "CUNG_CAP_DUONG_CHAT",
            "caytrong:thau_dau",
            "hoatchatduongchat:ricin",
            "CayTrong",
            "HoatChatDuongChat",
            "Hạt thầu dầu chứa độc tố ricin.",
        ),
        _edge(
            "CHUA_HOAT_CHAT",
            "sanphamvattu:phan_lan",
            "hoatchatduongchat:cadimi",
            "SanPhamVatTu",
            "HoatChatDuongChat",
            "Phân lân không rõ nguồn gốc có thể nhiễm cadimi.",
        ),
    ]
    projected = materialize_binary_edges_v60([], existing, entities=entities)
    sigs = {(r["rel_type"], r["src_key"], r["dst_key"]) for r in projected}
    assert ("CUNG_CAP_DUONG_CHAT", "caytrong:thau_dau", "hoatchatduongchat:ricin") not in sigs
    assert ("CHUA_HOAT_CHAT", "sanphamvattu:phan_lan", "hoatchatduongchat:cadimi") not in sigs


@pytest.mark.parametrize(
    ("prod_key", "prod_name", "pest_key", "pest_name"),
    [
        ("sanphamvattu:aliette", "Aliette", "saubenh:kien_vuong", "Kiến vương"),
        ("hoatchatduongchat:carbendazim", "Carbendazim", "saubenh:co_dai", "Cỏ dại"),
        ("sanphamvattu:confidor", "Confidor", "saubenh:benh_moc_suong", "Bệnh mốc sương"),
        ("sanphamvattu:wellof", "Wellof", "saubenh:co_dai", "Cỏ dại"),
        ("sanphamvattu:gorop", "Gorop", "saubenh:sau_duc_than", "Sâu đục thân"),
    ],
)
def test_v67_cartesian_dac_tri_cho_mismatches_blocked(
    prod_key: str,
    prod_name: str,
    pest_key: str,
    pest_name: str,
) -> None:
    prod_label = "HoatChatDuongChat" if prod_key.startswith("hoatchatduongchat:") else "SanPhamVatTu"
    entities = [
        _ent(prod_key, prod_label, prod_name),
        _ent(pest_key, "SauBenh", pest_name),
    ]
    edge = _edge("DAC_TRI_CHO", prod_key, pest_key, prod_label, "SauBenh", f"Phun {prod_name} trừ {pest_name}.")
    out_from_edge = materialize_binary_edges_v60([], [edge], entities=entities)
    assert not any(
        r["rel_type"] == "DAC_TRI_CHO" and r["src_key"] == prod_key and r["dst_key"] == pest_key
        for r in out_from_edge
    )

    fact = {
        "fact_id": "pg:test:cart",
        "fact_type": "HuongDanDacTri",
        "subject_key": "caytrong:dua",
        "subject_label": "CayTrong",
        "target_pest_keys": [pest_key],
        "product_keys": [prod_key] if prod_label == "SanPhamVatTu" else [],
        "active_ingredient_keys": [prod_key] if prod_label == "HoatChatDuongChat" else [],
        "quote": f"Phun {prod_name} trừ {pest_name}.",
        "unit_id": "u:1:0001",
        "char_start": 0,
        "char_end": 25,
    }
    out_from_fact = materialize_binary_edges_v60([fact], [], entities=entities)
    assert not any(
        r["rel_type"] == "DAC_TRI_CHO" and r["src_key"] == prod_key and r["dst_key"] == pest_key
        for r in out_from_fact
    )


@pytest.mark.parametrize(
    "brand",
    [
        "Daconil",
        "Malation",
        "Topsin M",
        "Marshal 200SC",
        "Gramaxone",
        "Owfatox",
        "Viben C",
    ],
)
def test_v67_circular_10_2019_banned_materials_detected(brand: str) -> None:
    detected = detect_banned_bvtv_materials([brand])
    assert detected, f"Expected banned/withdrawn detection for {brand}"

    fact = {
        "fact_id": f"pg:banned:{brand}",
        "fact_type": "HuongDanDacTri",
        "materials": [brand],
        "summary": f"Phun {brand} theo hướng dẫn.",
        "quote": f"Phun {brand} theo hướng dẫn.",
    }
    status = assess_pesticide_regulatory_status(fact)
    assert status["regulatory_status"] == "banned_or_withdrawn_vn"
    assert status["banned_materials"]

    annotated = annotate_banned_bvtv_v60([dict(fact)])
    assert annotated[0]["regulatory_status"] == "banned_or_withdrawn_vn"


def test_v67_viben_c_maps_to_benomyl_not_carbendazim() -> None:
    hits = detect_banned_bvtv_materials(["Viben C"])
    blob = " ".join(hits).lower()
    assert "benomyl" in blob
    assert "carbendazim" not in blob


def test_v67_unit_norm_calendar_year_ocr_clearing_and_relative_delta() -> None:
    # Calendar year must never be multiplied by 365
    cal_obs = normalize_observation_unit_v60({
        "attribute_canonical": "Năm hoàn thiện",
        "raw_value": "2016",
        "unit_raw": "năm",
        "gia_tri_min": 2016,
        "gia_tri_max": 2016,
    })
    assert cal_obs["canonical_unit"] != "ngày"
    assert cal_obs["canonical_value_min"] != 2016 * 365
    assert cal_obs["raw_value"] == "2016"

    # OCR temperature artifact must clear canonical_value_min/max while keeping raw_value
    ocr_temp = normalize_observation_unit_v60({
        "attribute_canonical": "Nhiệt độ thích hợp",
        "raw_value": "150C",
        "unit_raw": "°C",
        "gia_tri_min": 150,
        "gia_tri_max": 150,
    })
    assert ocr_temp["ocr_temp_suspect"] is True
    assert ocr_temp["canonical_value_min"] is None
    assert ocr_temp["canonical_value_max"] is None
    assert ocr_temp["raw_value"] == "150C"

    # OCR Brix artifact must clear canonical_value_min/max while keeping raw_value
    ocr_brix = normalize_observation_unit_v60({
        "attribute_canonical": "Độ Brix",
        "raw_value": "85 °Brix",
        "unit_raw": "°Brix",
        "gia_tri_min": 85,
        "gia_tri_max": 85,
    })
    assert ocr_brix["ocr_temp_suspect"] is True
    assert ocr_brix["canonical_value_min"] is None
    assert ocr_brix["canonical_value_max"] is None
    assert ocr_brix["raw_value"] == "85 °Brix"

    # Relative negative delta must not be flagged physics_outlier
    rel_delta = normalize_observation_unit_v60({
        "attribute_canonical": "Năng suất",
        "comparison_type": "relative_delta",
        "raw_value": "-15%",
        "unit_raw": "%",
        "gia_tri_min": -15,
        "gia_tri_max": -15,
        "quote": "Năng suất giảm 15% so với đối chứng.",
    })
    assert rel_delta["unit_conversion_status"] != "physics_outlier"


@pytest.mark.parametrize(
    ("label", "name_a", "name_b"),
    [
        ("CayTrong", "Dừa", "Dứa"),
        ("CayTrong", "tràm", "trâm"),
        ("SauBenh", "Bọ dưa", "bọ dừa"),
        ("SauBenh", "Bọ vẽ", "bọ ve"),
    ],
)
def test_v67_accent_distinction_invariant_preserved(label: str, name_a: str, name_b: str) -> None:
    ent_a = _ent(f"{label.lower()}:a", label, name_a)
    ent_b = _ent(f"{label.lower()}:b", label, name_b)
    assert can_merge_entities_v60(ent_a, ent_b) is False


def test_v67_tacgiadonvi_title_stripping_and_institute_merge() -> None:
    prof_a = _ent("tacgiadonvi:gs_ts_bui_chi_buu", "TacGiaDonVi", "GS.TS. Bùi Chí Bửu")
    prof_b = _ent("tacgiadonvi:bui_chi_buu", "TacGiaDonVi", "Bùi Chí Bửu")
    assert can_merge_entities_v60(prof_a, prof_b) is True

    inst_a = _ent("tacgiadonvi:vien_lua_dbscl", "TacGiaDonVi", "Viện Lúa ĐBSCL")
    inst_b = _ent(
        "tacgiadonvi:vien_lua_dong_bang_song_cuu_long",
        "TacGiaDonVi",
        "Viện Lúa Đồng Bằng Sông Cửu Long",
    )
    assert can_merge_entities_v60(inst_a, inst_b) is True


def test_v67_build_communities_enforces_subset_and_connectivity() -> None:
    entities = [
        _ent(f"caytrong:c{i}", "CayTrong", f"Cây {i}") for i in range(1, 5)
    ] + [
        _ent(f"giongcay:va{i}", "GiongCay", f"Giống A{i}") for i in range(1, 5)
    ] + [
        _ent(f"giongcay:vb{i}", "GiongCay", f"Giống B{i}") for i in range(1, 5)
    ]
    relationships = [
        # Component 1: dense clique + bridge
        _edge("BAO_GOM", "caytrong:c1", "giongcay:va1", "CayTrong", "GiongCay"),
        _edge("BAO_GOM", "caytrong:c1", "giongcay:va2", "CayTrong", "GiongCay"),
        _edge("DOI_CHUNG_VOI", "giongcay:va1", "giongcay:va2", "GiongCay", "GiongCay"),
        _edge("BAO_GOM", "caytrong:c2", "giongcay:va3", "CayTrong", "GiongCay"),
        _edge("BAO_GOM", "caytrong:c2", "giongcay:va4", "CayTrong", "GiongCay"),
        _edge("DOI_CHUNG_VOI", "giongcay:va3", "giongcay:va4", "GiongCay", "GiongCay"),
        _edge("DOI_CHUNG_VOI", "caytrong:c1", "caytrong:c2", "CayTrong", "CayTrong"),
        # Component 2: completely disconnected from Component 1
        _edge("BAO_GOM", "caytrong:c3", "giongcay:vb1", "CayTrong", "GiongCay"),
        _edge("BAO_GOM", "caytrong:c3", "giongcay:vb2", "CayTrong", "GiongCay"),
        _edge("DOI_CHUNG_VOI", "giongcay:vb1", "giongcay:vb2", "GiongCay", "GiongCay"),
        _edge("BAO_GOM", "caytrong:c4", "giongcay:vb3", "CayTrong", "GiongCay"),
        _edge("BAO_GOM", "caytrong:c4", "giongcay:vb4", "CayTrong", "GiongCay"),
        _edge("DOI_CHUNG_VOI", "giongcay:vb3", "giongcay:vb4", "GiongCay", "GiongCay"),
        _edge("DOI_CHUNG_VOI", "caytrong:c3", "caytrong:c4", "CayTrong", "CayTrong"),
    ]
    comms = build_communities_v60(entities, relationships)
    assert comms

    g = nx.Graph()
    for r in relationships:
        g.add_edge(r["src_key"], r["dst_key"])

    comm_map = {c["community_key"]: c for c in comms}
    for c in comms:
        members = set(c.get("member_keys") or [])
        if c.get("level") == 0:
            pk = c.get("parent_community_key") or ""
            assert pk in comm_map, f"L0 community {c['community_key']} missing valid L1 parent"
            parent_members = set(comm_map[pk].get("member_keys") or [])
            assert members <= parent_members, f"L0 {c['community_key']} not subset of L1 {pk}"
        if len(members) >= 2:
            sub = g.subgraph(members)
            assert nx.is_connected(sub), f"Community {c['community_key']} is internally disconnected"


def test_v67_mark_conflicts_is_context_aware() -> None:
    def _obs(**overrides) -> dict:
        base = {
            "subject_key": "caytrong:lua",
            "attribute_canonical": "Năng suất",
            "canonical_unit": "tấn/ha",
            "canonical_value_min": 5.0,
            "canonical_value_max": 5.5,
            "location_keys": ["diadanh:an_giang"],
            "condition_keys": ["dieukienmoitruong:dat_phu_sa"],
            "qualifier_context": "canh tác thông thường",
            "comparison_type": "absolute",
        }
        base.update(overrides)
        return base

    # Differing location_keys, condition_keys, qualifier_context, comparison_type -> NO conflict
    diff_loc = [_obs(location_keys=["diadanh:an_giang"]), _obs(location_keys=["diadanh:lao_cai"], canonical_value_min=8.0, canonical_value_max=8.5)]
    assert mark_conflicts_v60(diff_loc) == 0
    assert all(not o["conflict_flag"] for o in diff_loc)

    diff_cond = [_obs(condition_keys=["dieukienmoitruong:dat_man"]), _obs(condition_keys=["dieukienmoitruong:dat_phu_sa"], canonical_value_min=8.5, canonical_value_max=9.0)]
    assert mark_conflicts_v60(diff_cond) == 0

    diff_qual = [_obs(qualifier_context="vụ đông xuân"), _obs(qualifier_context="vụ hè thu", canonical_value_min=3.0, canonical_value_max=3.5)]
    assert mark_conflicts_v60(diff_qual) == 0

    diff_cmp = [_obs(comparison_type="absolute"), _obs(comparison_type="relative", canonical_value_min=1.0, canonical_value_max=1.2)]
    assert mark_conflicts_v60(diff_cmp) == 0

    # Genuine same-context conflict -> MUST trigger
    same_ctx = [_obs(canonical_value_min=5.0, canonical_value_max=5.5), _obs(canonical_value_min=8.0, canonical_value_max=8.5)]
    assert mark_conflicts_v60(same_ctx) == 2
    assert all(o["conflict_flag"] for o in same_ctx)


def test_v67_shacl_gate_catches_all_five_new_invariants() -> None:
    base_ents = [
        _ent("caytrong:lac", "CayTrong", "Lạc"),
        _ent("caytrong:bong", "CayTrong", "Bông"),
        _ent("giongcay:l18", "GiongCay", "L18"),
        _ent("diadanh:ha_noi", "DiaDanh", "Hà Nội"),
    ]
    base_rels = [
        _edge("BAO_GOM", "caytrong:lac", "giongcay:l18", "CayTrong", "GiongCay"),
    ]

    # 1. Calendar-year explosion
    cal_fact = {
        "fact_id": "f:cal",
        "fact_type": "QuanSatTinhTrang",
        "subject_key": "caytrong:lac",
        "canonical_unit": "ngày",
        "canonical_value_min": 2016 * 365,
        "canonical_value_max": 2016 * 365,
    }
    res_cal = validate_graph_shacl_v60(base_ents, [cal_fact], base_rels, [])
    assert res_cal["passed"] is False
    assert res_cal["violations"]

    # 2. OCR canonical leak
    ocr_fact = {
        "fact_id": "f:ocr",
        "fact_type": "QuanSatTinhTrang",
        "subject_key": "caytrong:lac",
        "ocr_temp_suspect": True,
        "canonical_value_min": 150.0,
        "canonical_value_max": 150.0,
    }
    res_ocr = validate_graph_shacl_v60(base_ents, [ocr_fact], base_rels, [])
    assert res_ocr["passed"] is False
    assert res_ocr["violations"]

    # 3. Community hierarchy violation (L0 member not in parent L1)
    bad_comms = [
        {"community_key": "comm:L1:000", "level": 1, "parent_community_key": "", "tieu_de": "L1", "tom_tat": "L1", "member_keys": ["caytrong:lac"]},
        {"community_key": "comm:L0:000", "level": 0, "parent_community_key": "comm:L1:000", "tieu_de": "L0", "tom_tat": "L0", "member_keys": ["caytrong:lac", "caytrong:bong"]},
    ]
    res_comm = validate_graph_shacl_v60(base_ents, [], base_rels, bad_comms)
    assert res_comm["passed"] is False
    assert res_comm["violations"]

    # 4. Fact target-label mismatch (location_keys pointing to CayTrong)
    bad_lbl_fact = {
        "fact_id": "f:lbl",
        "fact_type": "QuanSatTinhTrang",
        "subject_key": "caytrong:lac",
        "location_keys": ["caytrong:bong"],
        "active_ingredient_keys": ["diadanh:ha_noi"],
    }
    res_lbl = validate_graph_shacl_v60(base_ents, [bad_lbl_fact], base_rels, [])
    assert res_lbl["passed"] is False
    assert res_lbl["violations"]

    # 5. Cross-species variety contamination (one GiongCay with 2 CayTrong parents)
    cross_rels = [
        _edge("BAO_GOM", "caytrong:lac", "giongcay:l18", "CayTrong", "GiongCay"),
        _edge("BAO_GOM", "caytrong:bong", "giongcay:l18", "CayTrong", "GiongCay"),
    ]
    res_cross = validate_graph_shacl_v60(base_ents, [], cross_rels, [])
    assert res_cross["passed"] is False
    assert res_cross["violations"]


def test_v67_reclassify_rewrites_entity_key_prefix_for_benomyl_brassica_and_nuna() -> None:
    from wikicrop_kg.canonicalize.edc_v60 import canonicalize_bundle_v60

    entities = [
        {"entity_key": "sanphamvattu:benomyl", "sub_label": "SanPhamVatTu", "ten": "Benomyl", "aliases": []},
        {"entity_key": "sanphamvattu:viben_c", "sub_label": "SanPhamVatTu", "ten": "Viben C", "aliases": []},
        {"entity_key": "caytrong:brassica_rapa", "sub_label": "CayTrong", "ten": "Brassica rapa", "aliases": []},
        {"entity_key": "phanloaisinhhoc:brassica_rapa", "sub_label": "PhanLoaiSinhHoc", "ten": "Brassica rapa", "aliases": [], "rank": "loai"},
        {"entity_key": "phanloaisinhhoc:nuna", "sub_label": "PhanLoaiSinhHoc", "ten": "Nuña", "aliases": [], "rank": "loai"},
    ]
    rels = [
        {
            "rel_type": "CHUA_HOAT_CHAT",
            "src_key": "sanphamvattu:viben_c",
            "dst_key": "sanphamvattu:benomyl",
            "src_label": "SanPhamVatTu",
            "dst_label": "SanPhamVatTu",
            "quote": "Viben C chứa Benomyl.",
            "char_start": 0,
            "char_end": 21,
            "unit_id": "u:1:0001",
        },
        {
            "rel_type": "DOI_CHUNG_VOI",
            "src_key": "caytrong:brassica_rapa",
            "dst_key": "phanloaisinhhoc:brassica_rapa",
            "src_label": "CayTrong",
            "dst_label": "PhanLoaiSinhHoc",
            "quote": "So sánh Brassica rapa.",
            "char_start": 0,
            "char_end": 22,
            "unit_id": "u:1:0002",
        },
    ]
    out = canonicalize_bundle_v60(entities, [], rels)
    ent_keys = {e["entity_key"]: e for e in out["entities"]}
    assert "sanphamvattu:benomyl" not in ent_keys
    assert "hoatchatduongchat:benomyl" in ent_keys
    assert ent_keys["hoatchatduongchat:benomyl"]["sub_label"] == "HoatChatDuongChat"
    assert "caytrong:brassica_rapa" not in ent_keys
    assert "phanloaisinhhoc:brassica_rapa" in ent_keys
    assert "phanloaisinhhoc:nuna" not in ent_keys
    assert "phannhomgiong:nuna" in ent_keys
    assert ent_keys["phannhomgiong:nuna"]["sub_label"] == "PhanNhomGiong"
    assert any(
        r["rel_type"] == "CHUA_HOAT_CHAT" and r["dst_key"] == "hoatchatduongchat:benomyl"
        for r in out["relationships"]
    )


def test_v67_structured_table_u425_0013_and_lists_backfill() -> None:
    from wikicrop_kg.graph.build_v60 import _backfill_structured_tables_and_lists_v67

    entities = [
        {"entity_key": "caytrong:dau_xanh", "sub_label": "CayTrong", "label": "ThucTheCayTrong", "ten": "Đậu xanh", "aliases": [], "cach_goi": []},
        {"entity_key": "caytrong:chuoi", "sub_label": "CayTrong", "label": "ThucTheCayTrong", "ten": "Chuối", "aliases": [], "cach_goi": []},
    ]
    facts: list[dict] = []
    rels: list[dict] = []
    t425 = (
        "STT: 1 | Tên giống đậu xanh: Đậu xanh ĐX14 | Thời gian sinh trưởng: 70-80 ngày | "
        "Chiều cao cây: 55-77 cm | Năng suất: 18-21 tạ/ha | "
        "Kháng sâu bệnh: kháng khá cao bệnh đốm nâu và phấn trắng | Đặc tính hạt: Hạt xanh mốc\n"
        "STT: 2 | Tên giống đậu xanh: Đậu xanh ĐX21 | Thời gian sinh trưởng: Chưa rõ | "
        "Chiều cao cây: Chưa rõ | Năng suất: Chưa rõ | Kháng sâu bệnh: Chưa rõ | Đặc tính hạt: Chưa rõ"
    )
    t10 = "Danh sách giống Chuối\n\n# Chuối ngự\n# Chuối xiêm\n"
    stats = _backfill_structured_tables_and_lists_v67(
        entities,
        facts,
        rels,
        [
            {"unit_id": "u:425:0013", "clean_text": t425},
            {"unit_id": "u:10:0000", "clean_text": t10},
        ],
    )
    assert stats["table_list_facts_added"] == 4
    assert stats["table_list_rels_added"] >= 6
    assert all(f["unit_id"] == "u:425:0013" and f["char_end"] > f["char_start"] for f in facts)
    assert any(r["rel_type"] == "KHANG" and r["dst_key"] == "saubenh:benh_dom_nau" for r in rels)
    assert any(r["rel_type"] == "BAO_GOM" and r["src_key"] == "caytrong:chuoi" and r["dst_key"] == "giongcay:chuoi_ngu" for r in rels)


class _V67FakeResult:
    def data(self) -> list[dict]:
        return []

    def single(self) -> None:
        return None


class _V67FakeSession:
    def __enter__(self):
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def run(self, _query: str, **_params: object) -> _V67FakeResult:
        return _V67FakeResult()


class _V67NoopDriver:
    def session(self, database: str | None = None) -> _V67FakeSession:
        del database
        return _V67FakeSession()

    def close(self) -> None:
        return None


class _V67MinimalEngine:
    def __init__(self, entities: list[dict] | None = None) -> None:
        self._entities = entities or []

    def answer(self, _query: str, **_kwargs: object) -> dict:
        return {
            "mode_used": "hybrid",
            "answer": "",
            "citations": [],
            "refused": False,
            "context": {
                "entities": list(self._entities),
                "facts": [],
                "relationships": [],
                "text_units": [],
                "communities": [],
            },
        }


def test_v67_active_composition_query_not_hijacked_by_banned_legal_intro() -> None:
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from wikicrop_kg.core.json_utils import norm_vi_key
    from wikicrop_kg.web.app import _BVTV_LEGALITY_Q_RE, create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    q_active = "thuốc Viben C chứa hoạt chất gì"
    assert _BVTV_LEGALITY_Q_RE.search(norm_vi_key(q_active)) is None

    viben_entity = {"entity_key": "sanphamvattu:viben_c", "label": "SanPhamVatTu", "ten": "Viben C", "cach_goi": [], "exact_match": True}
    viben_usage = [
        {
            "material_key": "sanphamvattu:viben_c",
            "material_name": "Viben C",
            "linked_products": [],
            "active_ingredients": ["Benomyl", "Copper oxychloride"],
            "fact_id": "guide:viben",
            "subject_name": "Dưa hấu ruột vàng",
            "subject_key": "giongcay:dua_hau_ruot_vang",
            "target_pests": ["nấm"],
            "dosage_text": "",
            "timing_text": "",
            "evidence": [],
        }
    ]

    class _VibenExplorer(Neo4jExplorer):
        def find_query_entities(self, _q: str, limit: int = 10) -> list[dict]:
            del limit
            return [dict(viben_entity)]

        def get_material_usage(self, _keys: list[str]) -> list[dict]:
            return list(viben_usage)

        def get_crop_material_usage(self, _keys: list[str], **_kwargs: object) -> list[dict]:
            return list(viben_usage)

        def get_material_active_ingredients(self, _keys: list[str]) -> list[dict]:
            return [
                {
                    "material_key": "sanphamvattu:viben_c",
                    "material_name": "Viben C",
                    "label": "SanPhamVatTu",
                    "active_ingredients": ["Benomyl", "Copper oxychloride"],
                }
            ]

        def get_banned_material_facts(self, _banned: list[str], limit: int = 8) -> list[dict]:
            del limit
            return [
                {
                    "fact_id": "pg:viben",
                    "fact_type": "HuongDanDacTri",
                    "subject_name": "Dưa hấu ruột vàng",
                    "summary": "Phòng trừ nấm",
                    "materials": ["Viben C"],
                    "target_pests": ["nấm"],
                    "regulatory_status": "banned_or_withdrawn_vn",
                    "banned_materials": ["Benomyl (Viben)"],
                    "evidence": [],
                }
            ]

        def enrich_source_excerpts(self, **_kwargs: object) -> list[dict]:
            return []

    offline_ai = SimpleNamespace(available=False, loaded=False, model_name="")
    client = TestClient(
        create_app(
            engine=_V67MinimalEngine(entities=[viben_entity]),
            explorer=_VibenExplorer(_V67NoopDriver(), "test"),
            local_ai_backend=offline_ai,
        )
    )

    resp_active = client.post("/api/ask", json={"query": q_active, "use_local_ai": False})
    assert resp_active.status_code == 200
    body_active = resp_active.json()
    summary_active = " ".join(body_active["summary_paragraphs"])
    assert "chứa hoạt chất" in summary_active
    assert "benomyl" in summary_active.lower() and "copper oxychloride" in summary_active.lower()
    assert not body_active["summary_paragraphs"][0].startswith(("Có —", "Không —"))

    resp_banned = client.post("/api/ask", json={"query": "thuốc Viben C có bị cấm không", "use_local_ai": False})
    assert resp_banned.status_code == 200
    summary_banned = " ".join(resp_banned.json()["summary_paragraphs"])
    assert "Có —" in summary_banned
    assert "[Cảnh báo pháp lý:" in summary_banned
    assert "Benomyl" in summary_banned


def test_v67_material_usage_renders_active_ingredients_without_double_period() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer

    res = format_web_answer(
        "thuốc Viben C chứa hoạt chất gì",
        "",
        entities=[
            {"entity_key": "sanphamvattu:viben_c", "label": "SanPhamVatTu", "ten": "Viben C", "cach_goi": []},
        ],
        material_usage=[
            {
                "material_key": "sanphamvattu:viben_c",
                "material_name": "Viben C",
                "linked_products": [],
                "active_ingredients": ["Benomyl", "Copper oxychloride"],
                "fact_id": "guide:1",
                "subject_name": "Dưa hấu ruột vàng",
                "subject_key": "giongcay:dua_hau_ruot_vang",
                "target_pests": ["nấm"],
                "dosage_text": "",
                "timing_text": "",
                "evidence": [],
            },
        ],
    )
    summary_text = " ".join(res["summary_paragraphs"])
    assert "chứa hoạt chất Benomyl, Copper oxychloride" in summary_text
    assert ".." not in summary_text
    assert any(
        sp.get("subject") == "Viben C"
        and sp.get("label") == "Hoạt chất"
        and "Benomyl, Copper oxychloride" in str(sp.get("value") or "")
        and "[Cảnh báo pháp lý:" in str(sp.get("value") or "")
        for sp in res["key_specs"]
    )


def test_v67_clean_prose_drops_rendered_infobox_dump() -> None:
    from wikicrop_kg.web.answer_formatter import _clean_prose_sentence

    raw_infobox = (
        "Cây trồng Lúa nếp Phú Tân; Giới Plantae; Bộ Poales; Họ Poaceae; "
        "Giống Nếp Phú Tân; Chi Oryza; Loài Oryza sativa; Xuất xứ Phú Tân, An Giang, Việt Nam."
    )
    assert _clean_prose_sentence(raw_infobox) == ""
    assert _clean_prose_sentence("Lúa nếp Phú Tân đạt năng suất trên 7 tấn/ha khi sạ 120 kg/ha.") != ""


def test_v67_partial_variety_cultivation_supplements_missing_parent_phases() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer

    ents_rice = [
        {"entity_key": "giongcay:lua_nep_phu_tan", "label": "GiongCay", "ten": "Lúa nếp Phú Tân", "cach_goi": []},
        {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": []},
    ]
    rels_rice = [
        {"rel_type": "BAO_GOM", "src_key": "caytrong:lua", "src_name": "Lúa", "dst_key": "giongcay:lua_nep_phu_tan", "dst_name": "Lúa nếp Phú Tân"},
    ]
    facts_rice = [
        {"fact_id": "step:275:0", "fact_type": "BuocCanhTac", "subject_key": "giongcay:lua_nep_phu_tan", "subject_name": "Lúa nếp Phú Tân", "phase": "mat_do", "summary": "Sạ với lượng giống 120 kg/ha (giống Nếp AG)."},
        {"fact_id": "step:275:1", "fact_type": "BuocCanhTac", "subject_key": "giongcay:lua_nep_phu_tan", "subject_name": "Lúa nếp Phú Tân", "phase": "bon_phan", "summary": "Áp dụng công thức phân bón 100-46-60 chia làm 3 đợt bón."},
        {"fact_id": "step:61:1", "fact_type": "BuocCanhTac", "subject_key": "caytrong:lua", "subject_name": "Lúa", "phase": "lam_dat", "summary": "Cày bừa kỹ, san phẳng mặt ruộng trước khi gieo sạ."},
        {"fact_id": "step:61:2", "fact_type": "BuocCanhTac", "subject_key": "caytrong:lua", "subject_name": "Lúa", "phase": "thoi_vu", "summary": "Tại miền Bắc, trồng lúa vào 2 vụ chính là vụ Đông Xuân và vụ Mùa."},
        {"fact_id": "step:61:3", "fact_type": "BuocCanhTac", "subject_key": "caytrong:lua", "subject_name": "Lúa", "phase": "tuoi_tieu", "summary": "Duy trì lớp nước nông từ 2 đến 10 cm trên ruộng nước."},
        {"fact_id": "step:61:4", "fact_type": "BuocCanhTac", "subject_key": "caytrong:lua", "subject_name": "Lúa", "phase": "thu_hoach", "summary": "Thu hoạch khi lúa chín vàng khoảng 85-90% hạt trên bông."},
        {"fact_id": "step:61:5", "fact_type": "BuocCanhTac", "subject_key": "caytrong:lua", "subject_name": "Lúa", "phase": "cham_soc", "summary": "Làm cỏ sớm và kiểm tra mực nước định kỳ trên ruộng."},
    ]
    res_rice = format_web_answer(
        "cách canh tác lúa nếp phú tân",
        "",
        entities=ents_rice,
        facts=facts_rice,
        relationships=rels_rice,
    )
    specs_rice = res_rice["key_specs"]
    own_idx = [i for i, sp in enumerate(specs_rice) if sp["subject"] == "Lúa nếp Phú Tân"]
    fb_idx = [i for i, sp in enumerate(specs_rice) if sp["subject"] == "Lúa (hướng dẫn chung loài gốc)"]
    assert len(own_idx) == 2
    assert 1 <= len(fb_idx) <= 4
    assert max(own_idx) < min(fb_idx)
    prose_rice = " ".join(res_rice["summary_paragraphs"])
    assert "Đối với các khâu khác chưa có ghi nhận riêng cho Lúa nếp Phú Tân" in prose_rice
    assert "chưa ghi nhận quy trình riêng cho Lúa nếp Phú Tân" not in prose_rice

    # Variety with >= 3 own BuocCanhTac must NOT pull parent crop steps
    ents_pomelo = [
        {"entity_key": "giongcay:buoi_da_xanh", "label": "GiongCay", "ten": "Bưởi da xanh", "cach_goi": []},
        {"entity_key": "caytrong:buoi", "label": "CayTrong", "ten": "Bưởi", "cach_goi": []},
    ]
    rels_pomelo = [
        {"rel_type": "BAO_GOM", "src_key": "caytrong:buoi", "src_name": "Bưởi", "dst_key": "giongcay:buoi_da_xanh", "dst_name": "Bưởi da xanh"},
    ]
    facts_pomelo = [
        {"fact_id": "step:bdx:1", "fact_type": "BuocCanhTac", "subject_key": "giongcay:buoi_da_xanh", "subject_name": "Bưởi da xanh", "phase": "lam_dat", "summary": "Đắp mô cao 20-30 cm trên đất trũng ngập úng."},
        {"fact_id": "step:bdx:2", "fact_type": "BuocCanhTac", "subject_key": "giongcay:buoi_da_xanh", "subject_name": "Bưởi da xanh", "phase": "mat_do", "summary": "Trồng mật độ khoảng 5x5 m hoặc 6x6 m tùy địa hình."},
        {"fact_id": "step:bdx:3", "fact_type": "BuocCanhTac", "subject_key": "giongcay:buoi_da_xanh", "subject_name": "Bưởi da xanh", "phase": "bon_phan", "summary": "Bón phân hữu cơ hoai mục kết hợp NPK cân đối."},
        {"fact_id": "step:buoi:1", "fact_type": "BuocCanhTac", "subject_key": "caytrong:buoi", "subject_name": "Bưởi", "phase": "thu_hoach", "summary": "Thu hoạch bưởi chung khi vỏ chuyển màu."},
    ]
    res_pomelo = format_web_answer(
        "kỹ thuật trồng bưởi da xanh",
        "",
        entities=ents_pomelo,
        facts=facts_pomelo,
        relationships=rels_pomelo,
    )
    assert not any("hướng dẫn chung loài gốc" in sp.get("subject", "") for sp in res_pomelo["key_specs"])


def test_v67_ensure_period_and_banned_warning_no_double_period() -> None:
    from wikicrop_kg.web.answer_formatter import _ensure_period, format_web_answer

    warn = "[Cảnh báo pháp lý: Benomyl (Viben) là thuốc BVTV đã bị cấm hoặc rút khỏi danh mục được phép sử dụng tại Việt Nam (Thông tư 75/2025/TT-BNNMT) — chỉ mang tính tham khảo tư liệu]"
    assert _ensure_period(warn) == warn
    res = format_web_answer(
        "thuốc Viben C chứa hoạt chất gì",
        f"Hoạt chất / vật tư Viben C, được dùng để phòng trừ: nấm (ghi nhận trên Dưa hấu ruột vàng). {warn}",
        entities=[
            {"entity_key": "sanphamvattu:viben_c", "label": "SanPhamVatTu", "ten": "Viben C", "cach_goi": []},
        ],
        facts=[
            {
                "fact_id": "guide:viben",
                "fact_type": "HuongDanDacTri",
                "subject_name": "Dưa hấu ruột vàng",
                "target_pests": ["nấm"],
                "materials": ["Viben C"],
                "regulatory_status": "banned_or_withdrawn_vn",
                "banned_materials": ["Benomyl (Viben)"],
            },
        ],
        material_usage=[
            {
                "material_key": "sanphamvattu:viben_c",
                "material_name": "Viben C",
                "linked_products": [],
                "active_ingredients": ["Copper Oxychloride", "Benomyl"],
                "fact_id": "guide:viben",
                "subject_name": "Dưa hấu ruột vàng",
                "subject_key": "giongcay:dua_hau_ruot_vang",
                "target_pests": ["nấm"],
                "dosage_text": "",
                "timing_text": "",
                "evidence": [],
            },
        ],
    )
    summary_text = " ".join(res["summary_paragraphs"])
    assert ".." not in summary_text
    assert warn in summary_text
    assert "chứa hoạt chất Copper Oxychloride, Benomyl" in summary_text


def test_v67_partial_parent_fallback_skips_mixed_covered_phase_and_locks_label() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer

    ents = [
        {"entity_key": "giongcay:lua_nep_phu_tan", "label": "GiongCay", "ten": "Lúa nếp Phú Tân", "cach_goi": []},
        {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": []},
    ]
    rels = [
        {"rel_type": "BAO_GOM", "src_key": "caytrong:lua", "src_name": "Lúa", "dst_key": "giongcay:lua_nep_phu_tan", "dst_name": "Lúa nếp Phú Tân"},
    ]
    facts = [
        {"fact_id": "step:275:0", "fact_type": "BuocCanhTac", "subject_key": "giongcay:lua_nep_phu_tan", "subject_name": "Lúa nếp Phú Tân", "phase": "mat_do", "summary": "Sạ với lượng giống 120 kg/ha (giống Nếp AG)."},
        {"fact_id": "step:275:1", "fact_type": "BuocCanhTac", "subject_key": "giongcay:lua_nep_phu_tan", "subject_name": "Lúa nếp Phú Tân", "phase": "bon_phan", "summary": "Áp dụng công thức phân bón 100-46-60 chia làm 3 đợt bón."},
        # Parent step with phase='bon_phan' (matching real pg:blk:61:002:1) whose summary also mentions 'tưới' (tuoi_tieu) -> MUST be skipped
        {"fact_id": "pg:61:mixed", "fact_type": "BuocCanhTac", "subject_key": "caytrong:lua", "subject_name": "Lúa", "phase": "bon_phan", "summary": "ngâm với nước trong 1-2 ngày, hoà loãng tưới cho mạ hoặc trộn lân với tro mục rồi rắc đều."},
        # Clean missing-phase step (matching real step:blk:61:001:2) -> MUST be kept under its forced phase label
        {"fact_id": "step:61:land", "fact_type": "BuocCanhTac", "subject_key": "caytrong:lua", "subject_name": "Lúa", "phase": "lam_dat", "summary": "Vụ Đông xuân: dọn sạch cỏ, trục đánh bùn và san bằng mặt ruộng bằng máy cày bánh lồng."},
    ]
    res = format_web_answer(
        "cách canh tác lúa nếp phú tân",
        "",
        entities=ents,
        facts=facts,
        relationships=rels,
    )
    fb_specs = [sp for sp in res["key_specs"] if sp["subject"] == "Lúa (hướng dẫn chung loài gốc)"]
    assert not any("trộn lân" in sp["value"] for sp in fb_specs)
    assert not any(sp["label"] == "Bón phân" for sp in fb_specs)
    assert any(sp["label"] == "Làm đất" and "trục đánh bùn" in sp["value"] for sp in fb_specs)


def test_v67_compact_alnum_vi_preserves_diacritics_for_dua_and_tram() -> None:
    from wikicrop_kg.web.answer_formatter import (
        _build_plant_scope,
        _compact_alnum_vi,
        _extract_ordered_target_subjects,
        format_web_answer,
    )

    assert _compact_alnum_vi("Dừa") != _compact_alnum_vi("Dứa")
    assert _compact_alnum_vi("tràm") != _compact_alnum_vi("trâm")
    assert _compact_alnum_vi("Lúa OM 5451") == _compact_alnum_vi("Lúa OM5451")

    q08 = "Về mặt phân loại thực vật học, cây dừa và cây dứa khác nhau thế nào?"
    ents08 = [
        {"entity_key": "caytrong:dua", "label": "CayTrong", "ten": "Dừa", "cach_goi": ["cây dừa"]},
        {"entity_key": "caytrong:khom", "label": "CayTrong", "ten": "Dứa", "cach_goi": ["Khóm"]},
    ]
    sc08 = _build_plant_scope(q08, ents08, [])
    tg08 = [t["ten"] for t in _extract_ordered_target_subjects(q08, ents08, sc08)]
    assert "Dừa" in tg08 and "Dứa" in tg08

    q09 = "Phân biệt tên khoa học giữa cây tràm và cây trâm, cũng như mận Bắc và mận (roi)?"
    ents09 = [
        {"entity_key": "caytrong:tram", "label": "CayTrong", "ten": "tràm", "cach_goi": []},
        {"entity_key": "caytrong:tram_86f8", "label": "CayTrong", "ten": "trâm", "cach_goi": []},
        {"entity_key": "caytrong:man_bac", "label": "CayTrong", "ten": "Mận Bắc", "cach_goi": []},
        {"entity_key": "caytrong:man", "label": "CayTrong", "ten": "mận", "cach_goi": ["roi"]},
    ]
    res09 = format_web_answer(
        q09,
        "",
        entities=ents09,
        relationships=[
            {"rel_type": "THUOC_PHAN_LOAI", "src_key": "caytrong:tram_86f8", "src_name": "trâm", "dst_key": "phanloaisinhhoc:syzygium", "dst_name": "Syzygium"},
        ],
    )
    assert not any(sp.get("subject") == "tràm" and "Syzygium" in str(sp.get("value", "")) for sp in res09["key_specs"])
    assert any(sp.get("subject") == "trâm" and "Syzygium" in str(sp.get("value", "")) for sp in res09["key_specs"])


def test_v67_restore_and_vi_norm_protect_cultivar_codes_and_dau_xanh() -> None:
    from wikicrop_kg.local_ai.planner import restore_kg_entities_from_raw
    from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input

    emap = {
        "dau xanh": "đậu xanh",
        "dau xanh dx14": "Đậu xanh ĐX14",
        "dau xanh dx21": "Đậu xanh ĐX21",
        "dx14": "Đậu xanh ĐX14",
        "dx21": "Đậu xanh ĐX21",
        "giong leo": "Giống leo",
        "giong day": "Giống leo",
    }
    q_noisy = "giong dau xanh dx14 vs dx21 cai nao ns cao hon vay, tgst bao nhieu ngay"
    norm_n = normalize_vietnamese_input(q_noisy, entity_accent_map=emap)
    assert "Giống leo" not in norm_n
    assert "Đậu xanh ĐX14" in norm_n
    assert "Đậu xanh ĐX21" in norm_n

    q_orig = "Giống đậu xanh ĐX14 và ĐX21 cái nào năng suất cao hơn?"
    restored = restore_kg_entities_from_raw(q_orig, q_orig, entity_map=emap)
    assert "ĐX14" in restored and "ĐX21" in restored
    assert "ĐX21 và ĐX21" not in restored


def test_v67_global_analytics_composition_vs_author_ranking_intents() -> None:
    from wikicrop_kg.graph.global_analytics import classify_global_analytical_intent
    from wikicrop_kg.graph.graphrag_query import (
        _has_specific_author_or_variety_anchor,
        _has_specific_material_anchor,
    )

    ga_comp = classify_global_analytical_intent(
        "Thuốc bảo vệ thực vật thương mại Viben C và Topsin M chứa những hoạt chất chính nào, cơ chế tác động ra sao?"
    )
    assert ga_comp.kind != "material_ranking"

    ga_auth = classify_global_analytical_intent(
        "Theo dữ liệu chọn tạo giống, viện nghiên cứu hoặc nhóm tác giả nào ở Việt Nam có số lượng giống lúa và cây trồng được công nhận nhiều nhất?"
    )
    assert ga_auth.kind == "author_origin_ranking"
    assert ga_auth.sub_filter == "author"

    assert _has_specific_material_anchor([
        {"entity_key": "sanphamvattu:viben_c", "label": "SanPhamVatTu", "ten": "Viben C", "exact_match": True}
    ]) is True
    assert _has_specific_author_or_variety_anchor([
        {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "exact_match": True},
        {"entity_key": "diadanh:viet_nam", "label": "DiaDanh", "ten": "Việt Nam", "exact_match": True},
    ]) is False
    assert _has_specific_author_or_variety_anchor([
        {"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "exact_match": True},
    ]) is True


def test_v67_banned_intro_deduplicates_bare_and_brand_names() -> None:
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    class _BannedExplorer(Neo4jExplorer):
        def find_query_entities(self, _q: str, limit: int = 10) -> list[dict]:
            del limit
            return []

        def get_banned_material_facts(self, _banned: list[str], limit: int = 8) -> list[dict]:
            del limit
            return [
                {
                    "fact_id": "pg:1",
                    "fact_type": "HuongDanDacTri",
                    "subject_name": "Lúa",
                    "summary": "Phòng trừ bệnh đạo ôn",
                    "materials": ["Marshal", "Daconil"],
                    "target_pests": ["Bệnh đạo ôn"],
                    "regulatory_status": "banned_or_withdrawn_vn",
                    "banned_materials": ["Carbosulfan (Marshal)", "Chlorothalonil (Daconil)"],
                    "evidence": [],
                }
            ]

        def enrich_source_excerpts(self, **_kwargs: object) -> list[dict]:
            return []

    offline_ai = SimpleNamespace(available=False, loaded=False, model_name="")
    client = TestClient(
        create_app(
            engine=_V67MinimalEngine(),
            explorer=_BannedExplorer(_V67NoopDriver(), "test"),
            local_ai_backend=offline_ai,
        )
    )
    resp = client.post(
        "/api/ask",
        json={
            "query": "Theo Thông tư 10/2019, Marshal (carbosulfan) hay chlorothalonil/daconil có bị cấm không?",
            "use_local_ai": False,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is False
    paras = body["summary_paragraphs"]
    full_text = " ".join(paras).lower()
    assert "[cảnh báo pháp lý:" in full_text
    lead_part = next(
        (p.lower() for p in paras if not p.strip().lower().startswith("[cảnh báo pháp lý:")),
        full_text,
    )
    assert "phân loại theo quy định" in lead_part or "có —" in lead_part
    assert lead_part.count("chlorothalonil") == 1
    assert "carbosulfan" in lead_part
    assert "marshal" in lead_part and "daconil" in lead_part
    assert "lộ trình loại bỏ" in lead_part and "2028-02-10" in lead_part


@pytest.mark.parametrize(
    ("trait", "raw", "expected_substr", "exact"),
    [
        ("Độ bền gel", "cấp 1", "gel rất mềm, cơm dẻo khi để nguội", "gel rất mềm, cơm dẻo khi để nguội (cấp 1; thang độ bền gel IRRI 1–5)"),
        ("Độ bền gel", "cấp 1 (rất mềm)", "thang độ bền gel IRRI 1–5", "cấp 1 (rất mềm; thang độ bền gel IRRI 1–5)"),
        ("Độ trở hồ", "cấp 5", "nhiệt độ hóa hồ trung bình, 70–74 °C", "nhiệt độ hóa hồ trung bình, 70–74 °C (cấp 5; thang độ trở hồ IRRI 1–9)"),
        ("Độ trở hồ", "cấp 2 đến 4", "nhiệt độ hóa hồ cao, nấu lâu chín đến nhiệt độ hóa hồ trung bình", None),
        ("Độ cứng", "cấp 1", "rất cứng cây", None),
        ("Phản ứng với rầy nâu", "cấp 3", "thang kháng sâu bệnh IRRI 0–9", "kháng (cấp 3; thang kháng sâu bệnh IRRI 0–9)"),
        ("Phản ứng với đạo ôn", "Phản ứng đạo ôn cấp 5", "kháng trung bình", None),
        ("Khả năng kháng rầy nâu", "hơi kháng (cấp 5)", "thang kháng sâu bệnh IRRI 0–9", "hơi kháng (cấp 5; thang kháng sâu bệnh IRRI 0–9)"),
        ("Độ bạc bụng", "2,6% (cấp 1)", "rất ít bạc bụng", "2,6% — rất ít bạc bụng, <10% (cấp 1; thang độ bạc bụng IRRI 0–9)"),
        ("Độ bạc bụng", "cấp 9", "bạc bụng nhiều", None),
        ("Mùi thơm", "cấp 1", "thơm nhẹ", None),
        ("Chất lượng cơm", "mềm, ngon (điểm 3,1 – 3,9)", "thang thử nếm 1–5", "mềm, ngon (điểm 3,1 – 3,9; thang thử nếm 1–5)"),
        ("Chất lượng xơ", "tiêu chuẩn cấp 1", "loại 1", None),
    ],
)
def test_v67_scale_explainer_annotates_without_duplication(
    trait: str,
    raw: str,
    expected_substr: str | None,
    exact: str | None,
) -> None:
    from wikicrop_kg.web.scale_explainer import annotate_agronomic_scale

    out = annotate_agronomic_scale(trait, raw)
    if exact is not None:
        assert out == exact
    if expected_substr is not None:
        assert expected_substr in out
    assert annotate_agronomic_scale(trait, out) == out


def test_v67_ontology_scales_cover_all_facts_and_zero_graph_truncation() -> None:
    import json
    import re
    from pathlib import Path

    from wikicrop_kg.graph.graphrag_index import score_and_sort_relationships
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer
    from wikicrop_kg.web.scale_explainer import annotate_agronomic_scale

    # 1. Zero unexplained bare grade observations across facts.jsonl
    facts_path = Path("data/graphrag_index_v60/facts.jsonl")
    if facts_path.is_file():
        grade_pat = re.compile(r"\b(?:cấp|điểm|mức)\s*\d", re.IGNORECASE)
        checked = 0
        unchanged = 0
        for line in facts_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            f = json.loads(line)
            if f.get("fact_type") != "QuanSatTinhTrang":
                continue
            t = str(f.get("trait_name") or "").strip()
            rv = str(f.get("raw_value") or "").strip()
            ur = str(f.get("unit_raw") or "").strip()
            val = f"{rv} {ur}".strip() if (ur and ur.lower() not in rv.lower()) else rv
            if grade_pat.search(val):
                checked += 1
                out = annotate_agronomic_scale(t, val)
                if out == val:
                    unchanged += 1
                assert annotate_agronomic_scale(t, out) == out
        assert checked >= 100
        assert unchanged == 0

    # 2. score_and_sort_relationships keeps all edges by default (top_k_rels=None)
    many_rels = [
        {
            "src_key": "caytrong:lua",
            "src_name": "Lúa",
            "dst_key": f"giongcay:lua_{i}",
            "dst_name": f"Lúa {i}",
            "rel_type": "BAO_GOM",
        }
        for i in range(45)
    ]
    sorted_all = score_and_sort_relationships(
        "các giống lúa",
        many_rels,
        [{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "exact_match": True}],
    )
    assert len(sorted_all) == 45

    # 3. get_global_graph_relationships keeps all crop groups and sample nodes by default
    exp = Neo4jExplorer(driver=None, database="test")
    groups = [
        {
            "key": f"nhomcay:g{i}",
            "ten": f"Nhóm {i}",
            "sample_crop_nodes": [{"key": f"caytrong:c{i}_{j}", "ten": f"Cây {i}.{j}"} for j in range(3)],
        }
        for i in range(10)
    ]
    g_rels = exp.get_global_graph_relationships(communities=[], crop_groups=groups)
    assert len(g_rels) == 30


def test_v67_formatters_explain_ck92_d11_gel_grade() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer
    from wikicrop_kg.web.neo4j_explorer import format_fact_summary

    fact = {
        "fact_id": "obs:blk:731:000:43",
        "fact_type": "QuanSatTinhTrang",
        "subject_key": "giongcay:ck92_d11",
        "subject_name": "CK92-D11",
        "trait_name": "Độ bền gel",
        "raw_value": "cấp 1",
        "unit_raw": "cấp",
        "evidence": [{"unit_id": "u:731:0003", "quote": "dòng CK92-D11 độ bền gel cấp 1"}],
    }
    summ = format_fact_summary(fact)
    assert "gel rất mềm, cơm dẻo khi để nguội" in summ

    formatted = format_web_answer(
        "so sánh chất lượng các giống lúa",
        "",
        entities=[
            {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"},
            {"entity_key": "giongcay:ck92_d11", "label": "GiongCay", "ten": "CK92-D11"},
        ],
        facts=[fact],
        relationships=[
            {
                "src_key": "caytrong:lua",
                "src_name": "Lúa",
                "src_labels": ["CayTrong"],
                "rel_type": "BAO_GOM",
                "dst_key": "giongcay:ck92_d11",
                "dst_name": "CK92-D11",
                "dst_labels": ["GiongCay"],
            }
        ],
    )
    gel_specs = [s for s in formatted["key_specs"] if s.get("label") == "Độ bền gel"]
    assert gel_specs
    assert "gel rất mềm, cơm dẻo khi để nguội" in gel_specs[0]["value"]


def test_v67_api_ask_no_relationship_truncation_for_varieties_and_catalog() -> None:
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from wikicrop_kg.web.app import create_app

    class _MockEngine:
        def answer(self, q: str, **_kwargs):
            return {
                "mode_used": "local",
                "answer": "",
                "answer_points": [],
                "refused": False,
                "citations": [],
                "retrieved": {
                    "source": "neo4j",
                    "entities": [{"entity_key": "caytrong:lua", "nhan": ["CayTrong", "ThucTheCayTrong"], "ten": "Lúa", "cach_goi": []}],
                    "facts": [],
                    "relationships": [],
                    "text_units": [],
                    "communities": [],
                },
            }

    class _MockExplorer:
        def __init__(self):
            self.driver = None

        def find_query_entities(self, _q: str, limit: int = 10):
            return [{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": [], "exact_match": True}]

        def get_taxonomy_for_entities(self, _keys: list[str]):
            return []

        def get_material_usage(self, _keys: list[str]):
            return []

        def get_facts_for_entities(self, _keys: list[str], limit: int = 40):
            return []

        def get_crop_varieties_by_traits(self, _keys: list[str], _traits: list[str], limit: int = 2000):
            assert limit >= 2000
            return [
                {
                    "fact_id": f"obs:var:{i}",
                    "fact_type": "QuanSatTinhTrang",
                    "subject_key": f"giongcay:lua_v{i}",
                    "subject_name": f"Lúa V{i}",
                    "trait_name": "Độ bền gel",
                    "raw_value": "cấp 1",
                    "unit_raw": "cấp",
                    "trait_family": "pham_chat_cam_quan",
                    "evidence": [{"unit_id": f"u:{i}", "page_title": f"Lúa V{i}", "quote": f"Lúa V{i} độ bền gel cấp 1"}],
                }
                for i in range(35)
            ]

        def get_crop_varieties_overview(self, _crop_key: str):
            return {
                "crop_key": "caytrong:lua",
                "crop_name": "Lúa",
                "total_varieties": 30,
                "varieties_with_data": 30,
                "subgroups": [],
                "varieties": [
                    {
                        "variety_key": f"giongcay:lua_c{i}",
                        "variety_name": f"Lúa C{i}",
                        "fact_count": 2,
                        "duration": "95 ngày",
                        "yield_val": "7 tấn/ha",
                        "height": "",
                        "resistance": "",
                        "quality": "",
                        "other_traits": [],
                        "evidence": [{"unit_id": f"u:c:{i}", "page_title": f"Lúa C{i}", "quote": f"Lúa C{i}"}],
                    }
                    for i in range(30)
                ],
                "all_sample_names": [f"Lúa C{i}" for i in range(30)],
            }

        def enrich_source_excerpts(self, **_kwargs):
            return []

        def get_entity_detail(self, _ek: str):
            return None

    offline_ai = SimpleNamespace(available=False, loaded=False, model_name="")
    client = TestClient(create_app(engine=_MockEngine(), explorer=_MockExplorer(), local_ai_backend=offline_ai))

    resp_rec = client.post("/api/ask", json={"query": "so sánh chất lượng các giống lúa", "use_local_ai": False})
    assert resp_rec.status_code == 200
    body_rec = resp_rec.json()
    assert len(body_rec["relationships"]) == 35
    assert any("gel rất mềm, cơm dẻo khi để nguội" in str(sp.get("value") or "") for sp in body_rec["key_specs"])

    resp_cat = client.post("/api/ask", json={"query": "các giống lúa trong hệ thống", "use_local_ai": False})
    assert resp_cat.status_code == 200
    body_cat = resp_cat.json()
    assert len(body_cat["relationships"]) == 30
    assert len(body_cat["entities"]) == 31


def test_v67_semantic_router_and_hub_edge_pruning() -> None:
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from wikicrop_kg.graph.semantic_router import (
        detect_query_aspects_semantic,
        detect_recommendation_traits_semantic,
        select_relevant_rel_types_semantic,
    )
    from wikicrop_kg.web.app import create_app

    # 1. Paraphrased queries work without literal legacy keywords
    rot_aspects = {a for a, _s in detect_query_aspects_semantic("trồng xoay vòng sau vụ lúa nên chọn cây gì")}
    assert "cropping_system" in rot_aspects
    rot_rels = select_relevant_rel_types_semantic("trồng xoay vòng sau vụ lúa nên chọn cây gì")
    assert rot_rels is not None and "LUAN_CANH_VOI" in rot_rels

    qual_traits = detect_recommendation_traits_semantic("giống lúa nào cơm dẻo mềm ngon nhất")
    assert "pham_chat_cam_quan" in qual_traits
    qual_rels = select_relevant_rel_types_semantic(
        "giống lúa nào cơm dẻo mềm ngon nhất",
        wanted_traits=qual_traits,
        rec_mode=True,
    )
    assert qual_rels == {"BAO_GOM"}

    pest_rels = select_relevant_rel_types_semantic(
        "đạo ôn trên lúa phòng trừ bằng hoạt chất gì",
        has_pest_focus=True,
    )
    assert pest_rels is not None and {"BI_HAI_BOI", "DAC_TRI_CHO", "SU_DUNG_VAT_TU", "CHUA_HOAT_CHAT"}.issubset(pest_rels)

    # 2. Quality comparison prunes unrelated disease/country hub edges while keeping ALL 35 varieties
    noise_hub_rels = [
        {
            "src_key": "caytrong:lua",
            "src_name": "Lúa",
            "src_labels": ["CayTrong"],
            "rel_type": "BI_HAI_BOI",
            "dst_key": f"saubenh:b{i}",
            "dst_name": f"Bệnh {i}",
            "dst_labels": ["SauBenh"],
        }
        for i in range(15)
    ] + [
        {
            "src_key": "caytrong:lua",
            "src_name": "Lúa",
            "src_labels": ["CayTrong"],
            "rel_type": "THICH_NGHI_TAI",
            "dst_key": f"diadanh:d{i}",
            "dst_name": f"Địa danh {i}",
            "dst_labels": ["DiaDanh"],
        }
        for i in range(5)
    ]

    class _MockEngine:
        def answer(self, _q: str, **_kwargs):
            return {
                "mode_used": "local",
                "answer": "",
                "answer_points": [],
                "refused": False,
                "citations": [],
                "retrieved": {
                    "source": "neo4j",
                    "entities": [{"entity_key": "caytrong:lua", "nhan": ["CayTrong", "ThucTheCayTrong"], "ten": "Lúa", "cach_goi": []}],
                    "facts": [],
                    "relationships": noise_hub_rels,
                    "text_units": [],
                    "communities": [],
                },
            }

    class _MockExplorer:
        driver = None

        def find_query_entities(self, _q: str, limit: int = 10):
            return [{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": [], "exact_match": True}]

        def get_taxonomy_for_entities(self, _keys: list[str]):
            return []

        def get_material_usage(self, _keys: list[str]):
            return []

        def get_facts_for_entities(self, _keys: list[str], limit: int = 40):
            return []

        def get_crop_varieties_by_traits(self, _keys: list[str], _traits: list[str], limit: int = 2000):
            return [
                {
                    "fact_id": f"obs:var:{i}",
                    "fact_type": "QuanSatTinhTrang",
                    "subject_key": f"giongcay:lua_v{i}",
                    "subject_name": f"Lúa V{i}",
                    "trait_name": "Độ bền gel",
                    "raw_value": "cấp 1",
                    "unit_raw": "cấp",
                    "trait_family": "pham_chat_cam_quan",
                    "evidence": [{"unit_id": f"u:{i}", "page_title": f"Lúa V{i}", "quote": f"Lúa V{i} độ bền gel cấp 1"}],
                }
                for i in range(35)
            ]

        def enrich_source_excerpts(self, **_kwargs):
            return []

        def get_entity_detail(self, _ek: str):
            return None

    offline_ai = SimpleNamespace(available=False, loaded=False, model_name="")
    client = TestClient(create_app(engine=_MockEngine(), explorer=_MockExplorer(), local_ai_backend=offline_ai))
    resp = client.post("/api/ask", json={"query": "so sánh chất lượng các giống lúa", "use_local_ai": False})
    assert resp.status_code == 200
    body = resp.json()
    rels = body["relationships"]
    assert len(rels) == 35
    assert all(r["rel_type"] == "BAO_GOM" for r in rels)
    assert not any(r["dst_key"].startswith(("saubenh:", "diadanh:")) for r in rels)


def test_pha4_vi_lexicon_tone_invariance_and_code_protection() -> None:
    from wikicrop_kg.local_ai.vi_input_norm import (
        load_vi_normalization_lexicon,
        normalize_vi_tone_placement,
        normalize_vietnamese_input,
    )

    lex = load_vi_normalization_lexicon()
    assert lex.get("schema_version") == "wikicrop-vi-lexicon-v1"
    assert lex.get("core_domain_phrases")
    assert lex.get("relation_labels_vi")
    # Open-syllable tone normalization
    assert normalize_vi_tone_placement("độ hoá hồ và thuỷ lợi") == "độ hóa hồ và thủy lợi"
    # Closed syllables, diphthongs, 'qu' digraphs, and cultivar codes preserved
    assert normalize_vi_tone_placement("loại ngoài xoài quý hoạt toàn") == "loại ngoài xoài quý hoạt toàn"
    norm = normalize_vietnamese_input("độ hoá hồ giống ST24 ST25 ĐX14 CK92-D11")
    assert "hóa hồ" in norm
    for code in ("ST24", "ST25", "ĐX14", "CK92-D11"):
        assert code in norm


def test_pha4_fidelity_verifier_deterministic_invariants() -> None:
    from wikicrop_kg.local_ai.fidelity_verifier import verify_rewrite_fidelity

    src = "Giống Lúa ST24 chịu mặn 4‰ và kháng bệnh đạo ôn, không nên phun quá liều."
    ok_res = verify_rewrite_fidelity(src, src)
    assert ok_res.ok

    bad_unit = verify_rewrite_fidelity(src, "Giống Lúa ST24 chịu mặn 4% và kháng bệnh đạo ôn, không nên phun quá liều.")
    assert not bad_unit.ok

    bad_code = verify_rewrite_fidelity(src, "Giống Lúa ST25 chịu mặn 4‰ và kháng bệnh đạo ôn, không nên phun quá liều.")
    assert not bad_code.ok

    bad_pol = verify_rewrite_fidelity(src, "Giống Lúa ST24 chịu mặn 4‰ và nhiễm bệnh đạo ôn, không nên phun quá liều.")
    assert not bad_pol.ok

    bad_neg = verify_rewrite_fidelity(src, "Giống Lúa ST24 chịu mặn 4‰ và kháng bệnh đạo ôn, nên phun quá liều.")
    assert not bad_neg.ok


def test_pha5_bvtv_registry_and_fuzzy_typo_detection() -> None:
    from wikicrop_kg.verify.pesticide_safety_gate import (
        BANNED_OR_WITHDRAWN_VN_BVTV,
        detect_banned_bvtv_materials,
        get_banned_bvtv_metadata,
        load_bvtv_registry,
    )

    reg = load_bvtv_registry()
    assert reg.get("default_circular") == "75/2025/TT-BNNMT"
    assert len(BANNED_OR_WITHDRAWN_VN_BVTV) >= 75

    meta = get_banned_bvtv_metadata("paraquat")
    assert meta is not None
    assert meta["circular_id"] == "75/2025/TT-BNNMT"
    assert meta["status"] == "banned_or_withdrawn_vn"

    # Misspelled banned active ingredient caught via rapidfuzz
    assert "Chlorpyrifos" in detect_banned_bvtv_materials(["Clopyrifos 48EC"])
    # Permitted active ingredients must NOT trigger false positives
    for safe in ("Chlorantraniliprole", "Imidacloprid", "Azoxystrobin", "Tricyclazole", "Mancozeb", "Buprofezin"):
        assert detect_banned_bvtv_materials([safe]) == []


def test_pha5_unit_registry_and_physics_bounds() -> None:
    from wikicrop_kg.verify.physics_unit_gate import _PHYSICS_BOUNDS
    from wikicrop_kg.verify.unit_norm_v60 import normalize_observation_unit_v60
    from wikicrop_kg.verify.unit_registry import load_unit_registry

    reg = load_unit_registry()
    assert reg.get("schema_version") == "wikicrop-qudt-units-v1"
    assert "pH" in _PHYSICS_BOUNDS

    sao_obs = normalize_observation_unit_v60(
        {"trait_name": "Năng suất", "raw_value": "300 kg/sào", "unit_raw": "kg/sào", "gia_tri_min": 300, "gia_tri_max": 300}
    )
    assert sao_obs["unit_conversion_status"] == "unconverted"

    bad_ph = normalize_observation_unit_v60(
        {"trait_name": "Độ pH đất", "raw_value": "15", "unit_raw": "pH", "gia_tri_min": 15, "gia_tri_max": 15}
    )
    assert bad_ph["unit_anomaly"] is True
    assert bad_ph["unit_conversion_status"] == "physics_outlier"


def test_pha5_ontology_trait_families_seen_and_unseen() -> None:
    from wikicrop_kg.canonicalize.trait_families import assign_trait_family, load_trait_family_ontology

    assert load_trait_family_ontology().get("schema_version") == "wikicrop-trait-families-v1"
    assert assign_trait_family("Năng suất trung bình", "tấn/ha") == "nang_suat"
    assert assign_trait_family("Tăng năng suất", "%") == "ty_le_thanh_phan"
    assert assign_trait_family("hương vị khi ăn chín") == "pham_chat_cam_quan"
    assert assign_trait_family("xyz foo bar 999") == "khac"


def test_pha5_taxonomy_guard_ontology_loaded() -> None:
    from wikicrop_kg.canonicalize.taxonomy_guard import (
        _CONSERVED_FAMILY_MAP,
        load_botanical_taxonomy_rules,
        normalize_taxon_abbreviation,
    )

    rules = load_botanical_taxonomy_rules()
    assert rules.get("schema_version") == "wikicrop-botanical-taxonomy-v1"
    assert _CONSERVED_FAMILY_MAP["gramineae"] == "Poaceae"
    assert normalize_taxon_abbreviation("O. indica") == "Oryza sativa subsp. indica"


def test_pha6_grounding_neo4j_nhan_and_unprefixed_variety_code() -> None:
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG

    retrieved = {
        "entities": [
            {"entity_key": "giongcay:ck92_d11", "nhan": ["GiongCay", "ThucTheCayTrong"], "ten": "CK92-D11", "cach_goi": ["dòng CK92-D11"]},
            {"entity_key": "caytrong:lua", "nhan": ["CayTrong", "ThucTheCayTrong"], "ten": "Lúa", "cach_goi": []},
        ],
        "facts": [
            {"subject_name": "CK92-D11", "trait_name": "Độ bền gel", "raw_value": "cấp 1", "evidence": []},
            {"subject_name": "CK92-D11", "trait_name": "Độ trở hồ", "raw_value": "cấp 5", "evidence": []},
        ],
        "text_units": [],
        "communities": [],
    }
    assert WikiCropGraphRAG._has_grounding_evidence(
        retrieved, "độ hóa hồ và độ bền gel của giống lúa CK92-D11", "transformers"
    ) is True
    assert WikiCropGraphRAG._has_grounding_evidence(
        retrieved, "độ bền gel của giống lúa XYZ99999", "transformers"
    ) is False

