"""Regression tests for WikiCrop-KG v6.5.11 full-graph audit & QA contract remediation."""

from __future__ import annotations

import pytest

from wikicrop_kg.graph.schema_contract import is_domain_rel_allowed
from wikicrop_kg.local_ai.fidelity_verifier import verify_rewrite_fidelity
from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input
from wikicrop_kg.verify.pesticide_safety_gate import (
    assess_pesticide_regulatory_status,
    detect_banned_bvtv_materials,
)
from wikicrop_kg.web.answer_formatter import (
    _OCR_HEADING_PREFIX_RE,
    _ORPHAN_PEST_BIO_RE,
    _build_plant_scope,
    _clean_display_text,
    _clean_prose_sentence,
    _is_crop_key,
    _is_plantae_key,
    _is_variety_key,
    _sentence_has_foreign_plant,
    format_web_answer,
)
from wikicrop_kg.web.app import (
    _BVTV_LEGALITY_Q_RE,
    _VECTOR_TRANSMISSION_Q_RE,
    _check_kg_taxonomy_premise_contradiction,
    _format_pest_transmission_answer,
    _is_false_hybrid_refusal,
)


def test_pesticide_gate_catches_v6511_banned_aliases_without_dup_labels() -> None:
    cases = [
        ("Vifuran 3G", "Carbofuran (Vifuran)"),
        ("Basudine hạt", "Diazinon (Basudin)"),
        ("O fatox", "Trichlorfon (Ofatox)"),
        ("Carbenda Supper 50SC", "Carbendazim (Carbenda)"),
        ("Carbedazin", "Carbendazim"),
        ("Pedan 50EC", "Cartap (Padan)"),
        ("Badan 4H", "Cartap (Padan)"),
        ("Ganoi 95SP", "Cartap (Ganoi)"),
        ("Diptere 80WP", "Trichlorfon (Dipterex)"),
        ("Clorophos", "Trichlorfon (Clorophos)"),
        ("Surpacide 40ND", "Methidathion (Supracide)"),
        ("Bavistin", "Carbendazim (Bavistin)"),
        ("Benlate", "Benomyl (Benlat)"),
    ]
    for mat, expected in cases:
        found = detect_banned_bvtv_materials([mat])
        assert expected in found, f"{mat!r} -> {found!r}"
    # No duplicate Ofatox/O fatox badge
    ofatox_hits = detect_banned_bvtv_materials(["O fatox", "Ofatox 50EC"])
    assert ofatox_hits == ["Trichlorfon (Ofatox)"]


def test_pesticide_gate_skips_gm_trait_observation_false_positive() -> None:
    reg = assess_pesticide_regulatory_status({
        "fact_id": "obs:blk:91:000:17",
        "fact_type": "QuanSatTinhTrang",
        "materials": [],
        "summary": "  chống chịu",
        "quote": "Giống ngô biến đổi gen NK66 Bt/GT chống chịu thuốc trừ cỏ chứa Glyphosate.",
    })
    assert reg["regulatory_status"] == "standard"
    assert reg["banned_materials"] == []


def test_schema_contract_allows_valid_v6511_sigs_and_blocks_invalid() -> None:
    assert is_domain_rel_allowed("SU_DUNG_VAT_TU", "CayTrong", "SanPhamVatTu")
    assert is_domain_rel_allowed("SU_DUNG_VAT_TU", "GiongCay", "HoatChatDuongChat")
    assert is_domain_rel_allowed("DAC_TRI_CHO", "SanPhamVatTu", "SauBenh")
    assert is_domain_rel_allowed("CO_BO_PHAN", "CayTrong", "BoPhanCay")
    assert is_domain_rel_allowed("KHANG", "TaiNguyenGen", "SauBenh")
    assert is_domain_rel_allowed("NHAY_CAM_VOI", "SauBenh", "DieuKienMoiTruong")
    assert not is_domain_rel_allowed("SU_DUNG_VAT_TU", "BoPhanCay", "DiaDanh")


def test_vi_input_norm_m15_typos_and_units() -> None:
    out = normalize_vietnamese_input("trong lua baa lau thu hoach duoc may tan ha va dung thuoc ji?")
    assert "bao lâu" in out
    assert "tấn/ha" in out
    assert "thuốc gì" in out
    assert "tạ/ha" in normalize_vietnamese_input("nang suat 5 ta ha")
    assert "kg/ha" in normalize_vietnamese_input("luong giong 120 kg ha")


def test_fidelity_verifier_blocks_legal_ban_flip() -> None:
    src = "Regent (Fipronil) là thuốc BVTV đã bị cấm hoặc rút khỏi danh mục tại Việt Nam."
    cand = "Regent (Fipronil) là thuốc BVTV an toàn và phổ biến tại Việt Nam."
    res = verify_rewrite_fidelity(src, cand)
    assert not res.ok


def test_prefix_helpers_and_multihop_scope() -> None:
    assert _is_crop_key("caytrong:lua") and _is_crop_key("crop:lua")
    assert _is_variety_key("giongcay:lua_nep_phu_tan") and _is_variety_key("variety:st25")
    assert _is_plantae_key("phanloaisinhhoc:plantae") and _is_plantae_key("taxon:plantae")
    ents = [{"entity_key": "giongcay:lua_nep_phu_tan", "label": "GiongCay", "ten": "Lúa nếp Phú Tân"}]
    rels = [
        {"src_key": "caytrong:lua", "src_name": "Lúa", "src_labels": ["CayTrong"], "rel_type": "BAO_GOM", "dst_key": "phannhomgiong:lua_nep", "dst_name": "Lúa nếp", "dst_labels": ["PhanNhomGiong"]},
        {"src_key": "phannhomgiong:lua_nep", "src_name": "Lúa nếp", "src_labels": ["PhanNhomGiong"], "rel_type": "BAO_GOM", "dst_key": "giongcay:lua_nep_phu_tan", "dst_name": "Lúa nếp Phú Tân", "dst_labels": ["GiongCay"]},
    ]
    sc = _build_plant_scope("cách canh tác lúa nếp phú tân", ents, rels)
    assert "caytrong:lua" in sc["crop_keys"]
    assert "lúa" in sc["crop_surfaces"]


def test_noise_ocr_and_foreign_plant_filters_m05_m12_m19() -> None:
    assert _OCR_HEADING_PREFIX_RE.sub("", "10 Kỹ thuật trồng và chăm sóc cây chuối") == "Kỹ thuật trồng và chăm sóc cây chuối"
    assert _clean_display_text("10 Kỹ thuật trồng cây chuối") == "Kỹ thuật trồng cây chuối"
    assert _ORPHAN_PEST_BIO_RE.match("Một con cái thường đẻ được 70-80 trứng.")
    assert _clean_prose_sentence("Một con cái thường đẻ được 70-80 trứng.") == ""
    sc = {"is_cross_crop": False, "variety_surfaces": set(), "crop_surfaces": {"kiều mạch"}, "variety_codes": set()}
    assert _sentence_has_foreign_plant("Teosinte là tổ tiên của cây kiều mạch.", sc, set())


def test_per_facet_parent_fallback_when_obs_gt_zero_bct_eq_zero() -> None:
    ans = format_web_answer(
        "cách canh tác lúa nếp phú tân",
        "",
        entities=[
            {"entity_key": "giongcay:lua_nep_phu_tan", "label": "GiongCay", "ten": "Lúa nếp Phú Tân"},
            {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"},
        ],
        facts=[
            {"fact_id": "obs:1", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_nep_phu_tan", "subject_name": "Lúa nếp Phú Tân", "trait_name": "Năng suất", "raw_value": "Trên 7 tấn/ha"},
            {"fact_id": "step:1", "fact_type": "BuocCanhTac", "subject_key": "caytrong:lua", "subject_name": "Lúa", "phase": "Bón phân", "summary": "Bón phân cân đối NPK chia làm 3 đợt cho lúa."},
        ],
        relationships=[
            {"src_key": "caytrong:lua", "src_name": "Lúa", "src_labels": ["CayTrong"], "rel_type": "BAO_GOM", "dst_key": "giongcay:lua_nep_phu_tan", "dst_name": "Lúa nếp Phú Tân", "dst_labels": ["GiongCay"]},
        ],
        text_units=[],
    )
    joined = " ".join(ans["summary_paragraphs"])
    assert "hướng dẫn chung trên loài gốc Lúa" in joined
    assert "NPK" in joined


def test_bvtv_legality_regex_m18_and_taxonomy_premise_m19() -> None:
    assert _BVTV_LEGALITY_Q_RE.search("lúa bị đạo ôn có thể dùng carbendazim không")
    assert _BVTV_LEGALITY_Q_RE.search("phun regent trị rầy nâu được không")
    assert _BVTV_LEGALITY_Q_RE.search("có nên dùng 2,4-d diệt cỏ")

    class _FakeExp:
        def get_taxonomy_for_entities(self, keys: list[str]) -> list[dict]:
            return [{"entity_key": "caytrong:kieu_mach", "subject_name": "Kiều mạch", "taxa": [{"taxon_key": "phanloaisinhhoc:polygonaceae", "ten": "Polygonaceae", "rank": ""}]}]

    ents = [
        {"entity_key": "caytrong:kieu_mach", "label": "CayTrong", "ten": "Kiều mạch", "cach_goi": []},
        {"entity_key": "phanloaisinhhoc:poaceae", "label": "PhanLoaiSinhHoc", "ten": "Poaceae", "cach_goi": ["họ Lúa"]},
    ]
    msg = _check_kg_taxonomy_premise_contradiction("Kiều mạch được xếp vào họ Lúa Poaceae", ents, _FakeExp())
    assert msg is not None
    assert "Polygonaceae" in msg
    assert "Poaceae" in msg


def test_blocklist_raises_on_homonyms_and_concentration_traps() -> None:
    import sys
    sys.path.insert(0, "scripts")
    from fix_kg_v6511_p0_safety_and_identity import assert_not_blocked

    for a, b in [
        ("giongcay:dona", "giongcay:chom_chom_dona"),
        ("giongcay:hldn_29", "giongcay:omdn_29"),
        ("giongcay:om49006", "giongcay:lua_om4900"),
        ("giongcay:lua_nep_phu_tan", "giongcay:lua_ck92"),
        ("Karate 2.5EC", "Karate 25EC"),
    ]:
        with pytest.raises(ValueError):
            assert_not_blocked(a, b)


def test_n15_false_hybrid_refusal_guard() -> None:
    reason = "Cây trồng không nhân giống bằng phương pháp lai giữa dòng F1 của hai giống khác nhau như vậy."
    # Must override over-refusal when "lai f1" is just a cultivar name in a two-crop query
    assert _is_false_hybrid_refusal("ngo nep lai f1 hn68 voi mia f156 thi vu nao de lam, thuoc bvtv can gi?", reason)
    # Must NOT override genuine impossible cross-breeding questions
    assert not _is_false_hybrid_refusal("cách lai tạo giữa lúa và xoài", reason)
    assert not _is_false_hybrid_refusal("làm sao lai chéo ngô lai F1 với mía?", reason)


def test_p08_pest_transmission_answer_handler() -> None:
    q = "bệnh đạo ôn lá có do rầy nâu truyền không?"
    assert _VECTOR_TRANSMISSION_Q_RE.search(q)
    ents = [
        {"entity_key": "saubenh:dao_on_la", "label": "SauBenh", "ten": "đạo ôn lá"},
        {"entity_key": "saubenh:ray_nau", "label": "SauBenh", "ten": "Rầy nâu"},
    ]
    tx = {
        "vectors_of": {},
        "transmitted_by": {"saubenh:ray_nau": ["Bệnh vàng lùn", "Bệnh lùn xoắn lá", "Bệnh virut lúa cỏ"]},
        "causes_of": {},
    }
    ans = _format_pest_transmission_answer(q, ents, tx)
    assert ans is not None
    assert "không ghi nhận đạo ôn lá truyền bởi Rầy nâu" in ans
    assert "Bệnh vàng lùn" in ans
    assert "Bệnh lùn xoắn lá" in ans

    # Positive case
    tx_pos = {"vectors_of": {"saubenh:benh_vang_lun": ["Rầy nâu"]}, "transmitted_by": {"saubenh:ray_nau": ["Bệnh vàng lùn"]}, "causes_of": {}}
    ans_pos = _format_pest_transmission_answer(
        "bệnh vàng lùn có do rầy nâu truyền không?",
        [
            {"entity_key": "saubenh:benh_vang_lun", "label": "SauBenh", "ten": "Bệnh vàng lùn"},
            {"entity_key": "saubenh:ray_nau", "label": "SauBenh", "ten": "Rầy nâu"},
        ],
        tx_pos,
    )
    assert ans_pos is not None and "được ghi nhận truyền bởi Rầy nâu" in ans_pos


def test_p02_non_banned_material_legality_api() -> None:
    from fastapi.testclient import TestClient

    from wikicrop_kg.web.app import create_app

    class _MockEngine:
        def answer(self, query: str, *, mode: str = "auto", top_k: int = 6, include_context: bool = True, **kw) -> dict:
            return {
                "mode_used": "hybrid",
                "answer": "Dưa hấu thích hợp vụ Xuân.",
                "citations": [],
                "refused": False,
                "context": {
                    "entities": [
                        {"entity_key": "sanphamvattu:voi_bot", "label": "SanPhamVatTu", "ten": "vôi bột"},
                        {"entity_key": "caytrong:dua_hau", "label": "CayTrong", "ten": "Dưa hấu"},
                    ],
                    "facts": [],
                    "relationships": [],
                    "text_units": [],
                    "communities": [],
                },
            }

    class _MockExplorer:
        driver = object()
        database = "test"

        def find_query_entities(self, q: str, limit: int = 10) -> list[dict]:
            return []

        def enrich_source_excerpts(self, **kw) -> list[dict]:
            return []

        def get_material_active_ingredients(self, keys: list[str]) -> list[dict]:
            return [{"material_key": "sanphamvattu:voi_bot", "material_name": "vôi bột", "label": "SanPhamVatTu", "active_ingredients": []}]

        def get_banned_material_facts(self, banned: list[str], limit: int = 8) -> list[dict]:
            return []

    class _OffSLM:
        def is_available(self) -> bool:
            return False

    app = create_app(engine=_MockEngine(), explorer=_MockExplorer(), local_ai_backend=_OffSLM())
    with TestClient(app) as client:
        r = client.post("/api/ask", json={"query": "dưa hấu bón vôi bột có bị cấm không?", "use_local_ai": False})
    assert r.status_code == 200
    data = r.json()
    joined = " ".join(data["summary_paragraphs"])
    assert "không nằm trong danh sách hoạt chất bị cấm" in joined
    assert "vôi bột" in joined
    assert "Cảnh báo pháp lý" not in joined


def test_p02_trade_name_active_escalates_to_banned_api() -> None:
    from fastapi.testclient import TestClient

    from wikicrop_kg.web.app import create_app

    class _MockEngine:
        def answer(self, query: str, *, mode: str = "auto", top_k: int = 6, include_context: bool = True, **kw) -> dict:
            return {
                "mode_used": "hybrid",
                "answer": "Thuốc X dùng phòng trừ sâu.",
                "citations": [],
                "refused": False,
                "context": {
                    "entities": [{"entity_key": "sanphamvattu:thuoc_x", "label": "SanPhamVatTu", "ten": "Thuốc X"}],
                    "facts": [],
                    "relationships": [],
                    "text_units": [],
                    "communities": [],
                },
            }

    class _MockExplorer:
        driver = object()
        database = "test"

        def find_query_entities(self, q: str, limit: int = 10) -> list[dict]:
            return []

        def enrich_source_excerpts(self, **kw) -> list[dict]:
            return []

        def get_material_active_ingredients(self, keys: list[str]) -> list[dict]:
            return [{"material_key": "sanphamvattu:thuoc_x", "material_name": "Thuốc X", "label": "SanPhamVatTu", "active_ingredients": ["Carbofuran"]}]

        def get_banned_material_facts(self, banned: list[str], limit: int = 8) -> list[dict]:
            return [{"fact_id": "pg:test:1", "fact_type": "HuongDanDacTri", "subject_name": "Đậu tương", "summary": "Phòng trừ sâu xám", "regulatory_status": "banned_or_withdrawn_vn", "banned_materials": ["Carbofuran"], "evidence": []}]

    class _OffSLM:
        def is_available(self) -> bool:
            return False

    app = create_app(engine=_MockEngine(), explorer=_MockExplorer(), local_ai_backend=_OffSLM())
    with TestClient(app) as client:
        r = client.post("/api/ask", json={"query": "có thể dùng Thuốc X không?", "use_local_ai": False})
    assert r.status_code == 200
    joined = " ".join(r.json()["summary_paragraphs"])
    assert "Carbofuran" in joined
    assert "Cảnh báo pháp lý" in joined


def test_v6512_crop_varieties_overview_formatter_and_api() -> None:
    from fastapi.testclient import TestClient

    from wikicrop_kg.web.answer_formatter import _format_crop_varieties_overview
    from wikicrop_kg.web.app import create_app

    sample_vars = [
        {
            "variety_key": f"giongcay:lua_v{i}",
            "variety_name": f"Lúa V{i}",
            "fact_count": 30 - i,
            "duration": f"{90 + i}-{100 + i} ngày",
            "yield_val": f"{6 + i * 0.1:.1f}-{7 + i * 0.1:.1f} tấn/ha",
            "height": f"{95 + i} cm",
            "resistance": "Kháng đạo ôn, rầy nâu",
            "quality": "Hạt dài, cơm dẻo",
            "other_traits": [],
            "evidence": [{"unit_id": f"u:{i}:0001", "page_title": f"Lúa V{i}", "quote": "Thông số khảo nghiệm."}],
        }
        for i in range(25)
    ] + [
        {
            "variety_key": f"giongcay:lua_n{i}",
            "variety_name": f"Lúa N{i}",
            "fact_count": 0,
            "duration": "",
            "yield_val": "",
            "height": "",
            "resistance": "",
            "quality": "",
            "other_traits": [],
            "evidence": [],
        }
        for i in range(5)
    ]
    overview = {
        "crop_key": "caytrong:lua",
        "crop_name": "Lúa",
        "total_varieties": 30,
        "varieties_with_data": 25,
        "subgroups": [{"name": "Lúa nếp", "count": 12}, {"name": "Lúa thơm", "count": 8}],
        "varieties": sample_vars,
        "all_sample_names": [v["variety_name"] for v in sample_vars],
    }
    res = _format_crop_varieties_overview("so sánh các loại lúa trong hệ thống", overview)
    assert res is not None
    paras, specs = res
    assert "30 giống thuộc cây Lúa" in paras[0]
    assert "25 giống có thông số nông học chi tiết" in paras[0]
    assert "5 giống mới ghi nhận tên" in paras[0]
    assert "Lúa nếp" in paras[0]
    assert len(specs) == 26
    joined_paras = "\n".join(paras)
    for token in ("Lúa V0", "Lúa V14", "Lúa V15", "Lúa V24"):
        assert token in joined_paras
    for i in range(5):
        assert f"Lúa N{i}" in paras[-1]
        assert f"Lúa N{i}" in specs[-1]["value"]

    called = {"count": 0}

    class _MockEngine:
        def answer(self, query: str, *, mode: str = "auto", top_k: int = 6, include_context: bool = True, **kw) -> dict:
            if "ST25" in query:
                return {
                    "mode_used": "hybrid",
                    "answer": "Lúa ST25 và Lúa OM5451.",
                    "citations": [],
                    "refused": False,
                    "context": {
                        "entities": [
                            {"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25"},
                            {"entity_key": "giongcay:lua_om5451", "label": "GiongCay", "ten": "Lúa OM5451"},
                        ],
                        "facts": [],
                        "relationships": [],
                        "text_units": [],
                        "communities": [],
                    },
                }
            return {
                "mode_used": "hybrid",
                "answer": "Lúa là cây lương thực.",
                "citations": [],
                "refused": False,
                "context": {
                    "entities": [{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"}],
                    "facts": [],
                    "relationships": [],
                    "text_units": [],
                    "communities": [],
                },
            }

    class _MockExplorer:
        driver = object()
        database = "test"

        def find_query_entities(self, q: str, limit: int = 10) -> list[dict]:
            return []

        def enrich_source_excerpts(self, **kw) -> list[dict]:
            return []

        def get_crop_varieties_overview(self, crop_key: str, *, limit: int | None = None) -> dict:
            called["count"] += 1
            assert crop_key == "caytrong:lua"
            return overview

    class _OffSLM:
        def is_available(self) -> bool:
            return False

    app = create_app(engine=_MockEngine(), explorer=_MockExplorer(), local_ai_backend=_OffSLM())
    with TestClient(app) as client:
        r1 = client.post("/api/ask", json={"query": "so sánh các loại lúa trong hệ thống", "use_local_ai": False})
        assert r1.status_code == 200
        d1 = r1.json()
        assert called["count"] == 1
        assert len(d1["key_specs"]) == 26
        assert any(rel["rel_type"] == "BAO_GOM" for rel in d1["relationships"])
        assert "30 giống" in d1["summary_paragraphs"][0]

        # Must NOT trigger catalog overview when specific varieties are compared
        r2 = client.post("/api/ask", json={"query": "so sánh lúa ST25 và lúa OM5451", "use_local_ai": False})
        assert r2.status_code == 200
        assert called["count"] == 1


def test_v6514_uncapped_group_taxon_global_and_trait_overviews() -> None:
    from wikicrop_kg.web.answer_formatter import (
        _build_plant_scope,
        _build_variety_recommendation_answer,
        _format_crop_group_overview,
        _format_global_overview,
        _format_taxon_overview,
    )

    # 1. Crop group overview: 35 crops, 12 with varieties, first crop has 20 varieties
    grp_members = [
        {
            "group_key": "nhomcay:luong_thuc",
            "group_name": "Cây lương thực",
            "crop_key": f"caytrong:lt_{i}",
            "crop_name": f"CâyLT-{i}",
            "family_name": "Poaceae" if i == 0 else "",
            "variety_count": 20 if i == 0 else (2 if i < 12 else 0),
            "sample_varieties": [f"GiốngLT-{j}" for j in range(20)] if i == 0 else ([f"GL-{i}-A", f"GL-{i}-B"] if i < 12 else []),
        }
        for i in range(35)
    ]
    g_res = _format_crop_group_overview("cây lương thực có trong hệ thống", grp_members)
    assert g_res is not None
    g_paras, g_specs = g_res
    assert len(g_specs) == 35
    for i in range(35):
        assert f"CâyLT-{i}" in g_paras[0]
    for i in range(12):
        assert f"CâyLT-{i}" in g_paras[1]
    assert "Họ Poaceae" in g_specs[0]["value"]
    for j in range(20):
        assert f"GiốngLT-{j}" in g_specs[0]["value"]

    # 2. Taxon overview: 35 crops, 15 varieties on first crop, 12 pests
    tax_members = [
        {
            "taxon_key": "phanloaisinhhoc:poaceae",
            "taxon_name": "Poaceae",
            "taxon_rank": "ho",
            "taxon_aliases": ["họ Lúa"],
            "crop_key": f"caytrong:p_{i}",
            "crop_name": f"CâyPoa-{i}",
            "variety_count": 15 if i == 0 else 0,
            "sample_varieties": [f"GP-{j}" for j in range(15)] if i == 0 else [],
        }
        for i in range(35)
    ]
    tax_pests = [{"pest_name": f"Bệnh-{i}", "crop_count": 12 - i} for i in range(12)]
    t_res = _format_taxon_overview("các cây thuộc họ Poaceae", tax_members, taxon_pests=tax_pests)
    assert t_res is not None
    t_paras, t_specs = t_res
    assert len(t_specs) == 35
    assert "cây trồng khác" not in t_paras[0]
    for i in range(35):
        assert f"CâyPoa-{i}" in t_paras[0]
    for j in range(15):
        assert f"GP-{j}" in t_specs[0]["value"]
    for i in range(12):
        assert f"Bệnh-{i}" in t_paras[-1]

    # 3. Global overview: 15 crop groups, each with 10 crops
    all_groups = [
        {
            "key": f"nhomcay:g_{i}",
            "ten": f"Nhóm-{i}",
            "crop_count": 10,
            "variety_count": 30 - i,
            "sample_crops": [f"G{i}C{j}" for j in range(10)],
        }
        for i in range(15)
    ]
    gl_res = _format_global_overview("các nhóm cây trồng chính trong WikiCrop", [], all_groups, set(), [])
    assert gl_res is not None
    gl_paras, gl_specs = gl_res
    assert "nhóm khác" not in gl_paras[0]
    assert len(gl_specs) == 15
    for i in range(15):
        assert f"Nhóm-{i}" in gl_paras[0]
    for j in range(10):
        assert f"G0C{j}" in gl_specs[0]["value"]

    # 4. Trait recommendation: 22 matching varieties (no [:6] / [:16] cap)
    trait_facts = [
        {
            "subject_key": f"giongcay:r_{i}",
            "subject_name": f"LúaNS-{i}",
            "crop_name": "Lúa",
            "trait_family": "nang_suat",
            "trait_name": "Năng suất",
            "raw_value": f"{7.0 + i * 0.1:.1f} tấn/ha",
            "unit_raw": "",
            "season": "",
            "evidence_count": 1,
        }
        for i in range(22)
    ]
    scope = _build_plant_scope(
        "giống lúa nào năng suất cao?",
        [{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"}],
        [],
    )
    r_paras, r_specs = _build_variety_recommendation_answer(
        trait_facts,
        ["nang_suat"],
        scope,
        [],
        query="giống lúa nào năng suất cao?",
    )
    joined_r = "\n".join(r_paras)
    assert len(r_specs) == 22
    for i in range(22):
        assert f"LúaNS-{i}" in joined_r


def test_v6515_wild_adversarial_and_buoi_root_fixes() -> None:
    from fastapi.testclient import TestClient

    from wikicrop_kg.graph.graphrag_index import mask_vi_compound_homonyms
    from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input
    from wikicrop_kg.web.answer_formatter import (
        _build_plant_scope,
        _build_variety_recommendation_answer,
        format_web_answer,
    )
    from wikicrop_kg.web.app import _is_asking_if_banned, create_app

    # 1. Legality polarity (W15)
    assert _is_asking_if_banned("nếu vôi bột không bị cấm thì trộn vôi bột với carbendazim có hợp pháp không?") is False
    assert _is_asking_if_banned("carbendazim có bị cấm không?") is True
    assert _is_asking_if_banned("có thể dùng furadan không?") is False

    # 2. Homonym masking (W12, W14)
    masked_1 = mask_vi_compound_homonyms("đầu bếp 5 sao trên sao hỏa cá mập mít ướt dừa cạn")
    assert "sao" not in masked_1
    assert "mít" not in masked_1
    assert "dừa" not in masked_1
    assert "cá mập" not in masked_1
    masked_2 = mask_vi_compound_homonyms("cây mít và cây dừa")
    assert "mít" in masked_2 and "dừa" in masked_2

    # 3. Vietnamese normalization (buoi + bnhiu / z bn)
    n1 = normalize_vietnamese_input("ky thuat canh tac buoi da xanh")
    assert "kỹ thuật canh tác" in n1 and "bưởi da xanh" in n1
    n2 = normalize_vietnamese_input("lua st25 trong bnhiu ngay thu hoach z bn")
    assert "bao nhiêu" in n2
    assert "z bao nhiêu" not in n2

    # 4. Multi-crop recommendation label (W11)
    multi_facts = [
        {"subject_key": "giongcay:kl1", "subject_name": "Khoai lang KB1", "crop_name": "Khoai lang", "trait_family": "pham_chat_cam_quan", "trait_name": "Hương vị", "raw_value": "ngọt bở", "unit_raw": "", "season": "", "evidence": []},
        {"subject_key": "giongcay:sr1", "subject_name": "Sầu riêng Ri6", "crop_name": "Sầu riêng", "trait_family": "pham_chat_cam_quan", "trait_name": "Hương vị", "raw_value": "ngọt béo", "unit_raw": "", "season": "", "evidence": []},
    ]
    scope_m = _build_plant_scope(
        "so sánh sầu riêng và khoai lang cái nào ngon",
        [
            {"entity_key": "caytrong:khoai_lang", "label": "CayTrong", "ten": "Khoai lang"},
            {"entity_key": "caytrong:sau_rieng", "label": "CayTrong", "ten": "Sầu riêng"},
        ],
        [],
    )
    mp, ms = _build_variety_recommendation_answer(multi_facts, ["pham_chat_cam_quan"], scope_m, [], query="so sánh sầu riêng và khoai lang cái nào ngon")
    assert len(ms) == 2
    assert "Khoai lang" in mp[0] and "Sầu riêng" in mp[0]
    assert "Các giống Khoai lang đáp ứng" not in mp[0]

    # 5. Colloquial harvest duration pulls TGST into prose (W10)
    w10 = format_web_answer(
        "Có phải giống lúa OM5451 phải trồng 3 năm mới thu hoạch 1 lần không?",
        "Lúa OM5451 nhạy cảm với đất mặn.",
        mode_used="local",
        entities=[{"entity_key": "giongcay:lua_om5451", "label": "GiongCay", "ten": "Lúa OM5451"}],
        facts=[
            {"fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_om5451", "subject_name": "Lúa OM5451", "trait_name": "Thời gian sinh trưởng", "raw_value": "90-105 ngày", "unit_raw": "", "evidence": []},
        ],
    )
    assert "90-105 ngày" in " ".join(w10["summary_paragraphs"])

    # 6. API checks for W06 (Javel), W08 (cross-family grafting), W15 (polarity)
    class _StubEngine:
        def answer(self, query: str, *, mode: str = "auto", top_k: int = 6, include_context: bool = True, **kw) -> dict:
            ql = query.lower()
            if "javel" in ql:
                return {"mode_used": "local", "answer": "Bưởi bị rệp sáp.", "citations": [], "refused": False, "context": {"entities": [{"entity_key": "caytrong:buoi", "label": "CayTrong", "ten": "Bưởi"}], "facts": [], "relationships": [], "text_units": [], "communities": []}}
            if "ghép" in ql:
                return {"mode_used": "hybrid", "answer": "Lúa và Sầu riêng.", "citations": [], "refused": False, "context": {"entities": [{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"}, {"entity_key": "caytrong:sau_rieng", "label": "CayTrong", "ten": "Sầu riêng"}], "facts": [], "relationships": [], "text_units": [], "communities": []}}
            return {"mode_used": "local", "answer": "Dưa hấu xử lý đất.", "citations": [], "refused": False, "context": {"entities": [{"entity_key": "caytrong:dua_hau", "label": "CayTrong", "ten": "Dưa hấu"}, {"entity_key": "hoatchatduongchat:carbendazim", "label": "HoatChatDuongChat", "ten": "Carbendazim"}], "facts": [], "relationships": [], "text_units": [], "communities": []}}

    class _StubExplorer:
        driver = object()
        database = "test"

        def find_query_entities(self, q: str, limit: int = 10) -> list[dict]:
            return []

        def enrich_source_excerpts(self, **kw) -> list[dict]:
            return []

        def get_banned_material_facts(self, banned: list[str], limit: int = 8) -> list[dict]:
            return []

        def get_taxonomy_for_entities(self, keys: list[str]) -> list[dict]:
            return [
                {"entity_key": "caytrong:lua", "subject_name": "Lúa", "crop_name": "Lúa", "taxa": [{"taxon_key": "phanloaisinhhoc:poaceae", "ten": "Poaceae", "rank": "ho"}]},
                {"entity_key": "caytrong:sau_rieng", "subject_name": "Sầu riêng", "crop_name": "Sầu riêng", "taxa": [{"taxon_key": "phanloaisinhhoc:malvaceae", "ten": "Malvaceae", "rank": "ho"}]},
            ]

    class _OffSLM:
        def is_available(self) -> bool:
            return False

    app = create_app(engine=_StubEngine(), explorer=_StubExplorer(), local_ai_backend=_OffSLM())
    with TestClient(app) as client:
        r6 = client.post("/api/ask", json={"query": "Pha thuốc tẩy Javel với nước rửa chén phun lên cây bưởi trị rệp sáp được không?", "use_local_ai": False})
        assert r6.status_code == 200
        assert "hóa chất tẩy rửa gia dụng" in " ".join(r6.json()["summary_paragraphs"]).lower()

        r8 = client.post("/api/ask", json={"query": "Có ghép cây lúa lên gốc cây sầu riêng được không?", "use_local_ai": False})
        assert r8.status_code == 200
        j8 = " ".join(r8.json()["summary_paragraphs"])
        assert "Không thể ghép Lúa (họ Poaceae) lên gốc Sầu riêng (họ Malvaceae)" in j8

        r15 = client.post("/api/ask", json={"query": "Nếu vôi bột không bị cấm thì tôi trộn vôi bột với Carbendazim rải xuống ruộng dưa hấu có hợp pháp không?", "use_local_ai": False})
        assert r15.status_code == 200
        j15 = " ".join(r15.json()["summary_paragraphs"])
        assert "Không — Carbendazim không được phép sử dụng" in j15
        assert "Có — Carbendazim" not in j15


def test_v6516_typo_fuzzy_scope_and_fragment_guard() -> None:
    from wikicrop_kg.web.answer_formatter import (
        format_web_answer,
        fuzzy_match_entity_in_query,
    )

    # 1. Typo multi-word entity matches cleanly
    fz_ok = fuzzy_match_entity_in_query(
        "kỹ thuật canh tác bước da xanh",
        {"label": "GiongCay", "ten": "Bưởi da xanh", "cach_goi": []},
    )
    assert fz_ok is not None
    assert fz_ok[0] == "bước da xanh"
    assert fz_ok[2] == "bưởi da xanh"

    # 2. Strict digit guard blocks ST9999 -> ST25
    assert fuzzy_match_entity_in_query(
        "giống lúa ST9999 năng suất bao nhiêu",
        {"label": "GiongCay", "ten": "Lúa ST25", "cach_goi": []},
    ) is None

    # 3. Single-word / homonym-masked entities never fuzzy match
    assert fuzzy_match_entity_in_query(
        "cây mít ướt với cây dừa cạn",
        {"label": "CayTrong", "ten": "Mít", "cach_goi": []},
    ) is None

    # 4. format_web_answer scopes out Lúa OM7364 and dangling fragment on typo query
    res = format_web_answer(
        "kỹ thuật canh tác bước da xanh",
        "Kỹ thuật canh tác này cũng giúp né tránh sâu rầy và ốc bươu vàng. Đối với vùng đất cao.",
        mode_used="hybrid",
        entities=[
            {"entity_key": "giongcay:buoi_da_xanh", "label": "GiongCay", "ten": "Bưởi da xanh"},
            {"entity_key": "caytrong:buoi", "label": "CayTrong", "ten": "Bưởi"},
        ],
        facts=[
            {
                "fact_type": "BuocCanhTac",
                "subject_key": "giongcay:buoi_da_xanh",
                "subject_name": "Bưởi da xanh",
                "phase": "lam_dat",
                "summary": "Cải tạo địa hình bằng phẳng, đắp mô cao 20-30 cm cho đất trũng",
                "evidence": [],
            },
            {
                "fact_type": "BuocCanhTac",
                "subject_key": "giongcay:lua_om7364",
                "subject_name": "Lúa OM7364",
                "phase": "ky_thuat",
                "summary": "Kỹ thuật canh tác này cũng giúp né tránh sâu rầy và ốc bươu vàng",
                "evidence": [],
            },
        ],
    )
    joined = " ".join(res["summary_paragraphs"])
    assert "ốc bươu vàng" not in joined.lower()
    assert "đối với vùng đất cao" not in joined.lower()
    assert "Lúa OM7364" not in joined
    spec_subjs = {sp["subject"] for sp in res["key_specs"]}
    assert spec_subjs == {"Bưởi da xanh"}
