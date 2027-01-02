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
    from pathlib import Path

    archive_dir = str(Path(__file__).resolve().parents[1] / "scripts" / "archive")
    if archive_dir not in sys.path:
        sys.path.insert(0, archive_dir)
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
    assert "kỹ thuật canh tác" in n1 and "bưởi da xanh" in n1.lower()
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


def test_v6517_blocks_unattributed_foreign_unit_and_fact_prose_leak() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer

    ents = [
        {"entity_key": "giongcay:lua_nep_phu_tan", "label": "GiongCay", "ten": "Lúa nếp Phú Tân"},
        {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"},
    ]
    raw_answer = (
        "* Cây tơ trên đất lúa không nên bón nhiều đạm, tăng kali, lân và vi lượng. | "
        "Thiếu canxi làm trái nứt. | "
        "Trên đất ruộng, Viện Cây ăn quả miền Nam tính cho cây 3 năm tuổi 180 g N + 100 g P₂O₅ + 100 g K₂O/cây, tăng 10% mỗi năm, và 5-10 kg phân chuồng hoai mục/cây, 1-2 lần/năm, thường sau thu hoạch. | "
        "Lúa nếp Phú Tân — Năng suất: Trên 7 tấn/ha"
    )
    facts = [
        {
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "giongcay:lua_nep_phu_tan",
            "subject_name": "Lúa nếp Phú Tân",
            "trait_name": "Năng suất",
            "raw_value": "Trên 7",
            "unit_raw": "tấn/ha",
            "evidence": [],
        },
        {
            "fact_type": "BuocCanhTac",
            "subject_key": "caytrong:lua",
            "subject_name": "Lúa",
            "phase": "bon_phan",
            "summary": "Bón bổ sung bằng cách phun phân qua lá khi lúa trỗ đều nếu cần thiết",
            "evidence": [],
        },
        {
            "fact_type": "BuocCanhTac",
            "subject_key": "caytrong:cam",
            "subject_name": "cam",
            "phase": "bon_phan",
            "summary": "Cây tơ trên đất lúa không nên bón nhiều đạm, tăng kali, lân và vi lượng.",
            "quote": "Cây tơ trên đất lúa không nên bón nhiều đạm, tăng kali, lân và vi lượng.",
            "evidence": [],
        },
        {
            "fact_type": "BuocCanhTac",
            "subject_key": "caytrong:cam",
            "subject_name": "cam",
            "phase": "bon_phan",
            "summary": "180 g N + 100 g P₂O₅ + 100 g K₂O/cây",
            "quote": "Trên đất ruộng, Viện Cây ăn quả miền Nam tính cho cây 3 năm tuổi 180 g N + 100 g P₂O₅ + 100 g K₂O/cây, tăng 10% mỗi năm, và 5-10 kg phân chuồng hoai mục/cây, 1-2 lần/năm, thường sau thu hoạch.",
            "evidence": [],
        },
    ]
    rejected_units = [
        {
            "unit_id": "u:898:0024",
            "page_title": "Cam",
            "clean_text": (
                "Trên đất ruộng, Viện Cây ăn quả miền Nam tính cho cây 3 năm tuổi 180 g N + 100 g P₂O₅ + 100 g K₂O/cây, "
                "tăng 10% mỗi năm, và 5-10 kg phân chuồng hoai mục/cây, 1-2 lần/năm, thường sau thu hoạch. "
                "Cây tơ trên đất lúa không nên bón nhiều đạm, tăng kali, lân và vi lượng. "
                "Thiếu canxi làm trái nứt."
            ),
        }
    ]

    # 1. With rejected_units + out-of-scope facts
    res1 = format_web_answer(
        "cách canh tác lúa nếp phú tân",
        raw_answer,
        mode_used="hybrid",
        entities=ents,
        facts=facts,
        text_units=[],
        rejected_units=rejected_units,
    )
    joined1 = (" ".join(res1["summary_paragraphs"]) + " " + " ".join(res1["answer_points"])).lower()
    assert "cây tơ trên đất lúa" not in joined1
    assert "thiếu canxi làm trái nứt" not in joined1
    assert "viện cây ăn quả miền nam" not in joined1
    assert "180 g n" not in joined1
    assert any(sp["subject"] == "Lúa nếp Phú Tân" for sp in res1["key_specs"])
    assert any(sp["subject"] == "Lúa (hướng dẫn chung loài gốc)" for sp in res1["key_specs"])

    # 2. Without rejected_units (relying solely on out-of-scope facts)
    res2 = format_web_answer(
        "cách canh tác lúa nếp phú tân",
        raw_answer,
        mode_used="hybrid",
        entities=ents,
        facts=facts,
        text_units=[],
        rejected_units=None,
    )
    joined2 = (" ".join(res2["summary_paragraphs"]) + " " + " ".join(res2["answer_points"])).lower()
    assert "cây tơ trên đất lúa" not in joined2
    assert "viện cây ăn quả miền nam" not in joined2
    assert "180 g n" not in joined2

    # 3. No rejected_units and no out-of-scope facts -> keeps valid raw prose intact
    valid_prose = "Lúa nếp Phú Tân đã có mặt trên vùng đất Phú Tân từ trước năm 1975."
    res3 = format_web_answer(
        "cách canh tác lúa nếp phú tân",
        valid_prose,
        mode_used="hybrid",
        entities=ents,
        facts=facts[:2],
        text_units=[],
        rejected_units=None,
    )
    assert "phú tân từ trước năm 1975" in " ".join(res3["summary_paragraphs"]).lower()
    assert "phú tân từ trước năm 1975" in " ".join(res3["answer_points"]).lower()

    # 4. Neo4j hybrid-shaped units (chunk_id / trang_nguon / noi_dung, no page_title key)
    from wikicrop_kg.web.answer_formatter import filter_excerpts_by_plant_scope

    hybrid_units = [
        {
            "chunk_id": "u:275:0002",
            "trang_nguon": "Lúa nếp Phú Tân",
            "noi_dung": "Cây nếp đã có mặt trên vùng đất Phú Tân từ trước năm 1975.",
        },
        {
            "chunk_id": "u:898:0024",
            "trang_nguon": "Kỹ thuật trồng và chăm sóc cam",
            "noi_dung": (
                "Trên đất ruộng, Viện Cây ăn quả miền Nam tính cho cây 3 năm tuổi 180 g N + 100 g P₂O₅ + 100 g K₂O/cây, "
                "tăng 10% mỗi năm, và 5-10 kg phân chuồng hoai mục/cây, 1-2 lần/năm, thường sau thu hoạch. "
                "Cây tơ trên đất lúa không nên bón nhiều đạm, tăng kali, lân và vi lượng. "
                "Thiếu canxi làm trái nứt."
            ),
        },
    ]
    kept_hybrid = filter_excerpts_by_plant_scope("cách canh tác lúa nếp phú tân", hybrid_units, ents, [])
    kept_keys = {u["chunk_id"] for u in kept_hybrid}
    assert kept_keys == {"u:275:0002"}
    rej_hybrid = [u for u in hybrid_units if u["chunk_id"] not in kept_keys]
    res4 = format_web_answer(
        "cách canh tác lúa nếp phú tân",
        raw_answer,
        mode_used="hybrid",
        entities=ents,
        facts=facts[:2],
        text_units=kept_hybrid,
        rejected_units=rej_hybrid,
    )
    joined4 = (" ".join(res4["summary_paragraphs"]) + " " + " ".join(res4["answer_points"])).lower()
    assert "cây tơ trên đất lúa" not in joined4
    assert "thiếu canxi làm trái nứt" not in joined4
    assert "viện cây ăn quả miền nam" not in joined4
    assert "180 g n" not in joined4


def test_v6518_global_analytics_t34_t16_t36() -> None:
    from wikicrop_kg.graph.global_analytics import (
        classify_global_analytical_intent,
        execute_global_analytics_local,
    )

    class _FakeIndex:
        def __init__(self) -> None:
            self.entities = [
                {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"},
                {"entity_key": "caytrong:ngo", "label": "CayTrong", "ten": "Ngô"},
                {"entity_key": "giongcay:st25", "label": "GiongCay", "ten": "Lúa ST25"},
                {"entity_key": "giongcay:om5451", "label": "GiongCay", "ten": "Lúa OM5451"},
                {"entity_key": "giongcay:dk888", "label": "GiongCay", "ten": "DK-888"},
                {"entity_key": "phannhomgiong:lua_thom", "label": "PhanNhomGiong", "ten": "Lúa thơm"},
                {"entity_key": "phanloaisinhhoc:poaceae", "label": "PhanLoaiSinhHoc", "ten": "Poaceae", "rank": "ho", "is_plant": True},
                {"entity_key": "phanloaisinhhoc:lepidoptera", "label": "PhanLoaiSinhHoc", "ten": "Lepidoptera", "rank": "ho", "is_plant": False},
            ]
            self.relationships = [
                {"src_key": "caytrong:lua", "dst_key": "phanloaisinhhoc:poaceae", "rel_type": "THUOC_PHAN_LOAI", "src_label": "CayTrong", "src_name": "Lúa"},
                {"src_key": "caytrong:ngo", "dst_key": "phanloaisinhhoc:poaceae", "rel_type": "THUOC_PHAN_LOAI", "src_label": "CayTrong", "src_name": "Ngô"},
                {"src_key": "caytrong:lua", "dst_key": "phanloaisinhhoc:lepidoptera", "rel_type": "THUOC_PHAN_LOAI", "src_label": "CayTrong", "src_name": "Lúa"},
                {"src_key": "caytrong:lua", "dst_key": "phannhomgiong:lua_thom", "rel_type": "BAO_GOM", "src_label": "CayTrong", "dst_label": "PhanNhomGiong"},
                {"src_key": "phannhomgiong:lua_thom", "dst_key": "giongcay:st25", "rel_type": "BAO_GOM", "src_label": "PhanNhomGiong", "dst_label": "GiongCay"},
                {"src_key": "caytrong:lua", "dst_key": "giongcay:om5451", "rel_type": "BAO_GOM", "src_label": "CayTrong", "dst_label": "GiongCay"},
                {"src_key": "caytrong:ngo", "dst_key": "giongcay:dk888", "rel_type": "BAO_GOM", "src_label": "CayTrong", "dst_label": "GiongCay"},
            ]
            self.facts = [
                {
                    "fact_id": "f1",
                    "fact_type": "HuongDanDacTri",
                    "subject_key": "caytrong:xoai",
                    "subject_name": "Xoài",
                    "materials": ["Antracol", "Benomyl"],
                    "target_pests": ["Bệnh thán thư"],
                    "regulatory_status": "banned_or_withdrawn_vn",
                    "banned_materials": ["Benomyl"],
                    "evidence": [],
                },
                {
                    "fact_id": "f2",
                    "fact_type": "HuongDanDacTri",
                    "subject_key": "caytrong:lua",
                    "subject_name": "Lúa",
                    "materials": ["Anvil", "Fipronil"],
                    "target_pests": ["Sâu đục thân"],
                    "regulatory_status": "banned_or_withdrawn_vn",
                    "banned_materials": ["Fipronil"],
                    "evidence": [],
                },
            ]
            self.text_units = []

    idx = _FakeIndex()

    # T34: taxonomy_ranking matches rank="ho", is_plant=True and excludes Lepidoptera
    intent_t34 = classify_global_analytical_intent("họ thực vật nào có nhiều cây trồng nhất trong hệ thống")
    assert intent_t34.kind == "taxonomy_ranking"
    res_t34 = execute_global_analytics_local(idx, intent_t34, "họ thực vật nào có nhiều cây trồng nhất", limit=10)
    assert res_t34 is not None
    t34_subjs = [sp["subject"] for sp in res_t34["key_specs"]]
    assert any("Poaceae" in s for s in t34_subjs)
    assert all("Lepidoptera" not in s for s in t34_subjs)

    # T16: crop_variety_ranking
    intent_t16 = classify_global_analytical_intent("cây nào có nhiều giống nhất trong hệ thống")
    assert intent_t16.kind == "crop_variety_ranking"
    res_t16 = execute_global_analytics_local(idx, intent_t16, "cây nào có nhiều giống nhất", limit=10)
    assert res_t16 is not None
    assert "Lúa" in res_t16["key_specs"][0]["subject"]
    assert "2" in res_t16["key_specs"][0]["value"]

    # T36: legal materials do not inherit co-occurring banned warnings
    intent_t36 = classify_global_analytical_intent("những hoạt chất BVTV nào được sử dụng nhiều nhất trong kho tri thức")
    res_t36 = execute_global_analytics_local(idx, intent_t36, "những hoạt chất BVTV nào được sử dụng nhiều nhất", limit=10)
    assert res_t36 is not None
    spec_by_mat = {sp["subject"]: sp["value"] for sp in res_t36["key_specs"]}
    antracol_val = next(v for k, v in spec_by_mat.items() if "Antracol" in k)
    anvil_val = next(v for k, v in spec_by_mat.items() if "Anvil" in k)
    fip_val = next(v for k, v in spec_by_mat.items() if "Fipronil" in k)
    assert "Cảnh báo" not in antracol_val
    assert "Cảnh báo" not in anvil_val
    assert "Fipronil" in fip_val and "Cảnh báo" in fip_val


def test_v6518_traits_t13_t14_and_transmission_t21_and_norm_cleanup() -> None:
    from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input
    from wikicrop_kg.web.answer_formatter import (
        _build_plant_scope,
        _build_variety_recommendation_answer,
        detect_variety_recommendation_traits,
        format_web_answer,
    )
    from wikicrop_kg.web.app import _BVTV_LEGALITY_Q_RE, _format_pest_transmission_answer

    # T13 & T14: trait family split
    tf_t13 = detect_variety_recommendation_traits("giống lúa nào ngắn ngày và chịu phèn mặn tốt")
    assert "thoi_gian_sinh_truong" in tf_t13
    assert "chong_chiu_moi_truong" in tf_t13
    assert "khang_sau_benh" not in tf_t13

    tf_t14 = detect_variety_recommendation_traits("giống lúa nào kháng bệnh đạo ôn và rầy nâu tốt")
    assert "khang_sau_benh" in tf_t14

    ents_t13 = [
        {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"},
        {"entity_key": "phannhomgiong:ngan_ngay", "label": "PhanNhomGiong", "ten": "Ngắn ngày"},
    ]
    scope_t13 = _build_plant_scope("giống lúa nào ngắn ngày và chịu phèn mặn tốt", ents_t13, [])
    facts_t13 = [
        {"subject_key": "giongcay:om5451", "subject_name": "Lúa OM5451", "crop_name": "Lúa", "trait_family": "thoi_gian_sinh_truong", "trait_name": "Thời gian sinh trưởng", "raw_value": "90-95", "unit_raw": "ngày", "evidence": []},
        {"subject_key": "giongcay:om5451", "subject_name": "Lúa OM5451", "crop_name": "Lúa", "trait_family": "chong_chiu_moi_truong", "trait_name": "Khả năng chịu phèn mặn", "raw_value": "khá", "unit_raw": "", "evidence": []},
        {"subject_key": "giongcay:long1", "subject_name": "Lúa Dài Ngày", "crop_name": "Lúa", "trait_family": "thoi_gian_sinh_truong", "trait_name": "Thời gian sinh trưởng", "raw_value": "145-150", "unit_raw": "ngày", "evidence": []},
    ]
    sents_13, specs_13 = _build_variety_recommendation_answer(
        facts_t13, tf_t13, scope_t13, [], query="giống lúa nào ngắn ngày và chịu phèn mặn tốt"
    )
    assert sents_13 and any("OM5451" in sp["subject"] for sp in specs_13)
    assert all("Lúa Dài Ngày" not in sp["subject"] for sp in specs_13)

    scope_t14 = _build_plant_scope("giống lúa nào kháng bệnh đạo ôn và rầy nâu tốt", ents_t13[:1], [])
    facts_t14 = [
        {"subject_key": "giongcay:om5451", "subject_name": "Lúa OM5451", "crop_name": "Lúa", "trait_family": "khang_sau_benh", "trait_name": "Kháng đạo ôn", "raw_value": "kém", "unit_raw": "", "evidence": []},
        {"subject_key": "giongcay:om429", "subject_name": "Lúa OM429", "crop_name": "Lúa", "trait_family": "khang_sau_benh", "trait_name": "Chống chịu", "raw_value": "2-4", "unit_raw": "‰", "evidence": []},
        {"subject_key": "giongcay:gl25", "subject_name": "Lúa GL25 (TĐ25)", "crop_name": "Lúa", "trait_family": "khang_sau_benh", "trait_name": "Phản ứng kháng bệnh đạo ôn", "raw_value": "kháng (cấp 3/9)", "unit_raw": "", "evidence": []},
    ]
    sents_14, specs_14 = _build_variety_recommendation_answer(
        facts_t14, tf_t14, scope_t14, [], query="giống lúa nào kháng bệnh đạo ôn và rầy nâu tốt"
    )
    assert sents_14
    subjs_14 = {sp["subject"] for sp in specs_14}
    assert "Lúa GL25 (TĐ25)" in subjs_14
    assert "Lúa OM5451" not in subjs_14
    assert "Lúa OM429" not in subjs_14

    # T21: open WH with 2 diseases reports both vectors, never "không ghi nhận A truyền bởi B"
    tx_ans = _format_pest_transmission_answer(
        "bệnh vàng lùn và lùn xoắn lá trên lúa do con gì truyền",
        [
            {"entity_key": "saubenh:benh_vang_lun", "label": "SauBenh", "ten": "Bệnh vàng lùn"},
            {"entity_key": "saubenh:benh_lun_xoan_la", "label": "SauBenh", "ten": "Bệnh lùn xoắn lá"},
        ],
        {
            "vectors_of": {
                "saubenh:benh_vang_lun": ["Rầy nâu"],
                "saubenh:benh_lun_xoan_la": ["Rầy nâu"],
            },
            "transmitted_by": {},
            "causes_of": {},
        },
    )
    assert tx_ans is not None
    assert "không ghi nhận" not in tx_ans.lower()
    assert "bệnh vàng lùn" in tx_ans.lower() and "bệnh lùn xoắn lá" in tx_ans.lower()
    assert "rầy nâu" in tx_ans.lower()

    # T28: legality regex matches "có hợp pháp không"
    assert _BVTV_LEGALITY_Q_RE.search("trộn phân npk với thuốc basudin (diazinon) bón cho lúa có hợp pháp không")

    # T08/T06/T05: norm phrases
    n8 = normalize_vietnamese_input("benh dao on tren lua phun thuoc j hieu qua nhat").lower()
    assert "trên lúa" in n8 and "hiệu quả nhất" in n8
    n6 = normalize_vietnamese_input("xoaif cat hoa loc may nam co trai va nang suat bn").lower()
    assert "mấy năm" in n6 and "và năng suất" in n6
    n5 = normalize_vietnamese_input("ky thuat trong sau riên ri6 bi benh xi mu xu ly sao").lower()
    assert "sầu riêng" in n5 and "bệnh xì mủ" in n5

    # T24/T02/T07: drop punctuation-only paragraphs and SEO boilerplate
    cleaned_res = format_web_answer(
        "kỹ thuật trồng khoai lang KB1",
        "Trên đây là tổng hợp đầy đủ, chi tiết nhất về cách trồng khoai lang. | Tham khảo cách tưới nước cho khoai lang trong từng giai đoạn sau đây:. | . | Khoai lang KB1 có củ to và khá đồng đều.",
        mode_used="local",
        entities=[{"entity_key": "giongcay:khoai_lang_kb1", "label": "GiongCay", "ten": "Khoai lang KB1"}],
        facts=[],
    )
    assert all(p.strip() not in {".", "..", "...", ""} for p in cleaned_res["summary_paragraphs"])
    joined_cl = " ".join(cleaned_res["summary_paragraphs"]).lower()
    assert "trên đây là tổng hợp" not in joined_cl
    assert "tham khảo cách" not in joined_cl


def test_v6518_t27_dat_trong_lua_and_t06_fruiting_priority() -> None:
    from wikicrop_kg.graph.graphrag_index import mask_vi_compound_homonyms
    from wikicrop_kg.web.answer_formatter import format_web_answer

    # T27: "đất trồng lúa" remains unmasked so Lúa is matched, while "trên đất lúa" stays masked
    assert "lúa" in mask_vi_compound_homonyms("vôi bột bón cải tạo đất trồng lúa có bị cấm không").split()
    assert "lúa" not in mask_vi_compound_homonyms("kỹ thuật trồng cây cam trên đất lúa").split()

    # T06: fruiting-age & yield specs outrank history prose
    res = format_web_answer(
        "Xoài cát Hòa Lộc mấy năm có trái và năng suất bao nhiêu",
        (
            "Tháng 2 năm 2019, Công ty Cát Tường cung cấp xoài cát Hòa Lộc trên chuyến bay Vietnam Airlines. | "
            "Xoài cát Hòa Lộc được trồng đầu tiên vào năm 1930 tại Tiền Giang."
        ),
        mode_used="local",
        entities=[{"entity_key": "giongcay:xoai_cat_hoa_loc", "label": "GiongCay", "ten": "Xoài cát Hòa Lộc"}],
        facts=[
            {
                "fact_type": "QuanSatTinhTrang",
                "subject_key": "giongcay:xoai_cat_hoa_loc",
                "subject_name": "Xoài cát Hòa Lộc",
                "trait_name": "Thời gian từ trồng đến ra trái",
                "raw_value": "sau 24 tháng trồng",
                "unit_raw": "tháng",
                "evidence": [],
            },
            {
                "fact_type": "QuanSatTinhTrang",
                "subject_key": "giongcay:xoai_cat_hoa_loc",
                "subject_name": "Xoài cát Hòa Lộc",
                "trait_name": "Sản lượng thu hoạch",
                "raw_value": "53.246 tấn",
                "unit_raw": "tấn",
                "evidence": [],
            },
        ],
    )
    assert res["summary_paragraphs"]
    assert "sau 24 tháng trồng" in res["summary_paragraphs"][0].lower()


def test_v6519_dynamic_zero_hardcode_generalization() -> None:
    from wikicrop_kg.local_ai.rewriter import _polish_vn_punctuation_and_connectors
    from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input
    from wikicrop_kg.web.answer_formatter import (
        _build_plant_scope,
        _build_variety_recommendation_answer,
        _sentence_has_foreign_plant,
        detect_variety_recommendation_traits,
    )

    # 1. Dynamic non-rice pest recommendation (no hardcoded 4 rice pests)
    q_mango = "giống xoài nào kháng bệnh thán thư tốt"
    ents_mango = [
        {"entity_key": "caytrong:xoai", "label": "CayTrong", "ten": "Xoài"},
        {"entity_key": "saubenh:benh_than_thu", "label": "SauBenh", "ten": "Bệnh thán thư"},
    ]
    tf_m = detect_variety_recommendation_traits(q_mango, ents_mango)
    assert "khang_sau_benh" in tf_m
    scope_m = _build_plant_scope(q_mango, ents_mango, [])
    facts_m = [
        {"subject_key": "giongcay:xoai_a", "subject_name": "Xoài A", "crop_name": "Xoài", "trait_family": "khang_sau_benh", "trait_name": "Kháng bệnh thán thư", "raw_value": "tốt", "unit_raw": "", "evidence": []},
        {"subject_key": "giongcay:xoai_b", "subject_name": "Xoài B", "crop_name": "Xoài", "trait_family": "khang_sau_benh", "trait_name": "Kháng bệnh phấn trắng", "raw_value": "khá", "unit_raw": "", "evidence": []},
        {"subject_key": "giongcay:xoai_c", "subject_name": "Xoài C", "crop_name": "Xoài", "trait_family": "khang_sau_benh", "trait_name": "Kháng bệnh thán thư", "raw_value": "kém", "unit_raw": "", "evidence": []},
    ]
    sents_m, specs_m = _build_variety_recommendation_answer(
        facts_m, tf_m, scope_m, [], query=q_mango, pest_focus={"bệnh thán thư", "thán thư"}
    )
    assert sents_m and "thán thư" in sents_m[0].lower()
    subjs_m = {sp["subject"] for sp in specs_m}
    assert subjs_m == {"Xoài A"}

    # 2. Generic wild-ancestor filter (no hardcoded "teosinte")
    scope_bw = _build_plant_scope(
        "đặc điểm cây kiều mạch",
        [{"entity_key": "caytrong:kieu_mach", "label": "CayTrong", "ten": "Kiều mạch"}],
        [],
    )
    assert _sentence_has_foreign_plant("Aegilops là tổ tiên hoang dại của lúa mì.", scope_bw, set())
    assert not _sentence_has_foreign_plant("Kiều mạch hoang là tổ tiên hoang dại của kiều mạch.", scope_bw, set())

    # 3. Dynamic proper-noun & chemical protection in rewriter (no hardcoded list)
    pol = _polish_vn_punctuation_and_connectors(
        "Lúa có năng suất cao. Ngoài ra, Sóc Trăng có điều kiện phù hợp. Ngoài ra, Azoxystrobin hiệu quả tốt. Ngoài ra, Liều lượng cần cân đối."
    )
    assert "Ngoài ra, Sóc Trăng" in pol
    assert "Azoxystrobin" in pol
    assert "liều lượng" in pol

    # 4. Dynamic KG lexicon & context-aware 1-word crop & 1-edit multi-word fuzzy restore
    n_dyn1 = normalize_vietnamese_input("ky thuat trong sau rien bi benh than thu").lower()
    assert "sầu riêng" in n_dyn1 and "bệnh thán thư" in n_dyn1
    n_dyn2 = normalize_vietnamese_input("bon phan tren mia va cay xoai").lower()
    assert "trên mía" in n_dyn2 and "cây xoài" in n_dyn2
    n_dyn3 = normalize_vietnamese_input("ky thuat trong buoi da xanh").lower()
    assert "bưởi da xanh" in n_dyn3
