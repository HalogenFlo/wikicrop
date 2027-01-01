"""RED tests for WikiCrop-KG v7.12 Phase 4: synthesis, anaphora, citations, R2 router, and safety ordering."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient

from wikicrop_kg.graph import semantic_router
from wikicrop_kg.local_ai.rewriter import RewriteResult
from wikicrop_kg.web import answer_formatter as af
from wikicrop_kg.web import app as web_app
from wikicrop_kg.web.v711_ai_orchestrator import V711AIOrchestrator


def _ent(
    entity_key: str,
    label: str,
    ten: str,
    *,
    cach_goi: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "entity_key": entity_key,
        "label": label,
        "ten": ten,
        "cach_goi": cach_goi or [],
    }


def _obs(
    fact_id: str,
    subject_key: str,
    subject_name: str,
    trait_name: str,
    raw_value: str,
    unit_raw: str = "",
) -> dict[str, Any]:
    return {
        "fact_id": fact_id,
        "fact_type": "QuanSatTinhTrang",
        "subject_key": subject_key,
        "subject_name": subject_name,
        "trait_name": trait_name,
        "raw_value": raw_value,
        "unit_raw": unit_raw,
        "source_quarantined": False,
    }


def _rel(
    src_key: str,
    src_name: str,
    rel_type: str,
    dst_key: str,
    dst_name: str,
    *,
    src_labels: list[str] | None = None,
    dst_labels: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "src_key": src_key,
        "src_name": src_name,
        "src_labels": src_labels or [],
        "rel_type": rel_type,
        "dst_key": dst_key,
        "dst_name": dst_name,
        "dst_labels": dst_labels or [],
    }


# ---------------------------------------------------------------------------
# (1) apply_stage0_anaphora_carry_over: label compatibility & count=1
# ---------------------------------------------------------------------------


def test_stage0_anaphora_blocks_incompatible_saubenh_and_unseen_twins() -> None:
    orch = V711AIOrchestrator(backend=None)

    pest_ent = _ent("saubenh:benh_dao_on", "SauBenh", "Bệnh đạo ôn")
    pest_rows = [
        {
            "unit_id": "u:10:1",
            "page_id": 10,
            "order_index": 1,
            "entity_key": "saubenh:benh_dao_on",
            "entity_name": "Bệnh đạo ôn",
            "entity_type": "SauBenh",
            "text": "Bệnh đạo ôn thường bùng phát mạnh vào vụ Đông Xuân.",
        },
        {
            "unit_id": "u:10:2",
            "page_id": 10,
            "order_index": 2,
            "text": "Giống này mẫn cảm với bệnh đạo ôn nếu bón thừa đạm.",
        },
    ]
    out_pest = orch.apply_stage0_anaphora_carry_over(
        "bệnh đạo ôn trên lúa",
        pest_rows,
        entities=[pest_ent],
    )
    resolved_pest = str(out_pest[1].get("resolved_clean_text") or "").lower()
    assert "bệnh đạo ôn mẫn cảm với bệnh đạo ôn" not in resolved_pest
    assert out_pest[1].get("entity_key") != "saubenh:benh_dao_on"

    # Unseen structural twin 1: SanPhamVatTu (Thuoc) must not replace 'Giống này'
    drug_ent = _ent("sanphamvattu:validamycin_5sl", "SanPhamVatTu", "Thuốc Validamycin 5SL")
    drug_rows = [
        {
            "unit_id": "u:11:1",
            "page_id": 11,
            "order_index": 1,
            "entity_key": "sanphamvattu:validamycin_5sl",
            "entity_name": "Thuốc Validamycin 5SL",
            "entity_type": "SanPhamVatTu",
            "text": "Thuốc Validamycin 5SL dùng phun trừ khô vằn.",
        },
        {
            "unit_id": "u:11:2",
            "page_id": 11,
            "order_index": 2,
            "text": "Giống này đẻ nhánh khỏe và cứng cây.",
        },
    ]
    out_drug = orch.apply_stage0_anaphora_carry_over(
        "thuốc phòng trừ khô vằn",
        drug_rows,
        entities=[drug_ent],
    )
    resolved_drug = str(out_drug[1].get("resolved_clean_text") or "")
    assert "Validamycin 5SL" not in resolved_drug
    assert out_drug[1].get("entity_key") != "sanphamvattu:validamycin_5sl"

    # Unseen structural twin 2: DieuKienMoiTruong must not replace 'Cây này'
    env_ent = _ent("dieukienmoitruong:dat_phen_nhe", "DieuKienMoiTruong", "Đất phèn nhẹ")
    env_rows = [
        {
            "unit_id": "u:12:1",
            "page_id": 12,
            "order_index": 1,
            "entity_key": "dieukienmoitruong:dat_phen_nhe",
            "entity_name": "Đất phèn nhẹ",
            "entity_type": "DieuKienMoiTruong",
            "text": "Đất phèn nhẹ cần rửa chua trước khi xuống giống.",
        },
        {
            "unit_id": "u:12:2",
            "page_id": 12,
            "order_index": 2,
            "text": "Cây này chịu hạn tốt ở giai đoạn trỗ bông.",
        },
    ]
    out_env = orch.apply_stage0_anaphora_carry_over(
        "đất phèn nhẹ",
        env_rows,
        entities=[env_ent],
    )
    resolved_env = str(out_env[1].get("resolved_clean_text") or "")
    assert "Đất phèn nhẹ" not in resolved_env
    assert out_env[1].get("entity_key") != "dieukienmoitruong:dat_phen_nhe"


def test_stage0_anaphora_valid_giongcay_replaces_count_one_only() -> None:
    orch = V711AIOrchestrator(backend=None)

    var_ent = _ent("giongcay:lua_st25", "GiongCay", "Lúa ST25", cach_goi=["ST25"])
    rows = [
        {
            "unit_id": "u:20:1",
            "page_id": 20,
            "order_index": 1,
            "entity_key": "giongcay:lua_st25",
            "entity_name": "Lúa ST25",
            "entity_type": "GiongCay",
            "text": "Lúa ST25 là giống lúa thơm đặc sản Sóc Trăng.",
        },
        {
            "unit_id": "u:20:2",
            "page_id": 20,
            "order_index": 2,
            "text": "Giống này mẫn cảm với bệnh đạo ôn; giống này cần cân đối phân đạm.",
        },
    ]
    out = orch.apply_stage0_anaphora_carry_over("Lúa ST25", rows, entities=[var_ent])
    assert out[1].get("carried_over_entity") is True
    assert out[1].get("entity_name") == "Lúa ST25"
    resolved = str(out[1].get("resolved_clean_text") or "")
    assert resolved.startswith("Lúa ST25 mẫn cảm với bệnh đạo ôn")
    assert resolved.count("Lúa ST25") == 1
    assert "giống này cần cân đối phân đạm" in resolved

    # Unseen structural twin with maize cultivar
    maize_ent = _ent("giongcay:ngo_lai_nk4300", "GiongCay", "Ngô lai NK4300")
    maize_rows = [
        {
            "unit_id": "u:21:1",
            "page_id": 21,
            "order_index": 1,
            "entity_key": "giongcay:ngo_lai_nk4300",
            "entity_name": "Ngô lai NK4300",
            "entity_type": "GiongCay",
            "text": "Ngô lai NK4300 có thời gian sinh trưởng trung bình.",
        },
        {
            "unit_id": "u:21:2",
            "page_id": 21,
            "order_index": 2,
            "text": "Giống này cho bắp to; giống này thích nghi đất phù sa.",
        },
    ]
    out_m = orch.apply_stage0_anaphora_carry_over("Ngô lai NK4300", maize_rows, entities=[maize_ent])
    resolved_m = str(out_m[1].get("resolved_clean_text") or "")
    assert resolved_m.startswith("Ngô lai NK4300 cho bắp to")
    assert resolved_m.count("Ngô lai NK4300") == 1


# ---------------------------------------------------------------------------
# (2) Pedigree / lineage formatting keeps breeder/origin separated per generation
# ---------------------------------------------------------------------------


def test_pedigree_separates_breeder_and_origin_per_generation_lac() -> None:
    entities = [
        _ent("caytrong:lac", "CayTrong", "Lạc"),
        _ent("giongcay:lac_l27", "GiongCay", "Lạc L27", cach_goi=["L27"]),
        _ent("giongcay:lac_l29", "GiongCay", "Lạc L29", cach_goi=["L29"]),
        _ent("giongcay:lac_l18", "GiongCay", "Lạc L18", cach_goi=["L18"]),
        _ent("giongcay:tap_doan_lac_nhap_noi", "GiongCay", "Tập đoàn lạc nhập nội"),
        _ent("tacgiadonvi:vien_btb", "TacGiaDonVi", "Viện KHKT Nông nghiệp Bắc Trung Bộ"),
        _ent("tacgiadonvi:vien_clt", "TacGiaDonVi", "Viện Cây lương thực và Cây thực phẩm"),
    ]
    relationships = [
        _rel("giongcay:lac_l27", "Lạc L27", "CO_NGUON_GOC_TU", "giongcay:lac_l18", "Lạc L18"),
        _rel(
            "giongcay:lac_l27",
            "Lạc L27",
            "DUOC_CHON_TAO_BOI",
            "tacgiadonvi:vien_btb",
            "Viện KHKT Nông nghiệp Bắc Trung Bộ",
        ),
        _rel("giongcay:lac_l29", "Lạc L29", "CO_NGUON_GOC_TU", "giongcay:lac_l18", "Lạc L18"),
        _rel(
            "giongcay:lac_l18",
            "Lạc L18",
            "CO_NGUON_GOC_TU",
            "giongcay:tap_doan_lac_nhap_noi",
            "Tập đoàn lạc nhập nội",
        ),
        _rel(
            "giongcay:lac_l18",
            "Lạc L18",
            "DUOC_CHON_TAO_BOI",
            "tacgiadonvi:vien_clt",
            "Viện Cây lương thực và Cây thực phẩm",
        ),
    ]
    res = af.format_web_answer(
        "Nguồn gốc chọn tạo và phả hệ của Lạc L27 và Lạc L29 là gì?",
        "",
        entities=entities,
        relationships=relationships,
        facts=[],
        text_units=[],
    )
    joined_prose = " ".join(res["summary_paragraphs"])
    specs = res["key_specs"]

    assert "Lạc L27" in joined_prose
    assert "Lạc L29" in joined_prose
    assert "Lạc L18" in joined_prose
    assert "Tập đoàn lạc nhập nội" in joined_prose
    assert "Viện Cây lương thực và Cây thực phẩm" in joined_prose

    # L18's breeder/origin must stay attributed to Lạc L18, not collapsed onto Lạc L27/L29
    l27_specs = [sp for sp in specs if sp.get("subject") == "Lạc L27"]
    l18_specs = [sp for sp in specs if sp.get("subject") == "Lạc L18"]
    assert l18_specs, "Second generation subject Lạc L18 must keep its own key_specs entries"
    assert all("Viện Cây lương thực" not in str(sp.get("value") or "") for sp in l27_specs)
    assert any("Tập đoàn lạc nhập nội" in str(sp.get("value") or "") for sp in l18_specs)


def test_pedigree_separates_breeder_and_origin_per_generation_unseen_twin() -> None:
    entities = [
        _ent("caytrong:lua", "CayTrong", "Lúa"),
        _ent("giongcay:lua_xuan_99", "GiongCay", "Lúa Xuân 99"),
        _ent("giongcay:lua_nen_12", "GiongCay", "Lúa Nền 12"),
        _ent("giongcay:tap_doan_lua_co", "GiongCay", "Tập đoàn lúa cổ truyền"),
        _ent("tacgiadonvi:vien_dbsh", "TacGiaDonVi", "Viện Lúa Đồng bằng Sông Hồng"),
        _ent("tacgiadonvi:tt_tn_tv", "TacGiaDonVi", "Trung tâm Tài nguyên Thực vật"),
    ]
    relationships = [
        _rel("giongcay:lua_xuan_99", "Lúa Xuân 99", "LAI_TAO_TU", "giongcay:lua_nen_12", "Lúa Nền 12"),
        _rel(
            "giongcay:lua_xuan_99",
            "Lúa Xuân 99",
            "DUOC_CHON_TAO_BOI",
            "tacgiadonvi:vien_dbsh",
            "Viện Lúa Đồng bằng Sông Hồng",
        ),
        _rel(
            "giongcay:lua_nen_12",
            "Lúa Nền 12",
            "CO_NGUON_GOC_TU",
            "giongcay:tap_doan_lua_co",
            "Tập đoàn lúa cổ truyền",
        ),
        _rel(
            "giongcay:lua_nen_12",
            "Lúa Nền 12",
            "DUOC_CHON_TAO_BOI",
            "tacgiadonvi:tt_tn_tv",
            "Trung tâm Tài nguyên Thực vật",
        ),
    ]
    res = af.format_web_answer(
        "Phả hệ và tác giả chọn tạo của giống Lúa Xuân 99 là gì?",
        "",
        entities=entities,
        relationships=relationships,
        facts=[],
        text_units=[],
    )
    joined = " ".join(res["summary_paragraphs"])
    specs = res["key_specs"]
    assert "Lúa Xuân 99" in joined
    assert "Lúa Nền 12" in joined
    assert "Tập đoàn lúa cổ truyền" in joined

    xuan_specs = [sp for sp in specs if sp.get("subject") == "Lúa Xuân 99"]
    nen_specs = [sp for sp in specs if sp.get("subject") == "Lúa Nền 12"]
    assert nen_specs, "Parent generation Lúa Nền 12 must retain its own breeder/origin row"
    assert all("Trung tâm Tài nguyên Thực vật" not in str(sp.get("value") or "") for sp in xuan_specs)


# ---------------------------------------------------------------------------
# (3) Aspect narrowing & single-phase / cross-rel carried-over suppression
# ---------------------------------------------------------------------------


def test_single_trait_yield_narrows_key_specs_and_prose() -> None:
    st25 = _ent("giongcay:lua_st25", "GiongCay", "Lúa ST25", cach_goi=["ST25", "st 25"])
    st24 = _ent("giongcay:lua_st24", "GiongCay", "Lúa ST24", cach_goi=["ST24", "st 24"])
    dt8 = _ent("giongcay:lua_dai_thom_8", "GiongCay", "Lúa Đài Thơm 8", cach_goi=["Đài Thơm 8"])

    facts_cmp = [
        _obs("f1", "giongcay:lua_st25", "Lúa ST25", "Năng suất", "7,0 – 8,0", "tấn/ha"),
        _obs("f2", "giongcay:lua_st25", "Lúa ST25", "Độ mặn chịu đựng", "4,0", "‰"),
        _obs("f3", "giongcay:lua_st25", "Lúa ST25", "Hương thơm", "Mùi thơm lá dứa đặc trưng"),
        _obs("f4", "giongcay:lua_st25", "Lúa ST25", "Kháng bệnh đạo ôn", "Kháng cấp 3"),
        _obs("f5", "giongcay:lua_st24", "Lúa ST24", "Năng suất", "6,5 – 7,5", "tấn/ha"),
        _obs("f6", "giongcay:lua_st24", "Lúa ST24", "Độ mặn chịu đựng", "3,0", "‰"),
        _obs("f7", "giongcay:lua_st24", "Lúa ST24", "Hương thơm", "Thơm nhẹ tự nhiên"),
    ]
    units_cmp = [
        {
            "unit_id": "u:30:1",
            "page_title": "Lúa ST25",
            "clean_text": "Lúa ST25 có hương thơm lá dứa, chịu mặn 4‰ và kháng nhẹ bệnh đạo ôn.",
        },
        {
            "unit_id": "u:30:2",
            "page_title": "Lúa ST24",
            "clean_text": "Lúa ST24 cơm dẻo thơm, chịu mặn tốt vùng ven biển.",
        },
    ]
    res_cmp = af.format_web_answer(
        "so sánh năng suất của st25 và st 24",
        "",
        entities=[st25, st24],
        facts=facts_cmp,
        text_units=units_cmp,
    )
    cmp_labels = " ".join(sp["label"].lower() for sp in res_cmp["key_specs"])
    cmp_prose = " ".join(res_cmp["summary_paragraphs"]).lower()
    assert res_cmp["key_specs"]
    assert all("năng suất" in sp["label"].lower() for sp in res_cmp["key_specs"])
    for leaked in ("độ mặn", "chịu mặn", "hương thơm", "lá dứa", "đạo ôn"):
        assert leaked not in cmp_labels
        assert leaked not in cmp_prose
    assert "7,0" in cmp_prose and "6,5" in cmp_prose

    facts_dt8 = [
        _obs("f10", "giongcay:lua_dai_thom_8", "Lúa Đài Thơm 8", "Năng suất", "7,0 – 8,5", "tấn/ha"),
        _obs("f11", "giongcay:lua_dai_thom_8", "Lúa Đài Thơm 8", "Độ mặn chịu đựng", "3,0 – 4,0", "‰"),
        _obs("f12", "giongcay:lua_dai_thom_8", "Lúa Đài Thơm 8", "Hương thơm", "Cơm dẻo, mùi thơm nhẹ"),
        _obs("f13", "giongcay:lua_dai_thom_8", "Lúa Đài Thơm 8", "Kháng rầy nâu", "Nhiễm nhẹ"),
    ]
    res_dt8 = af.format_web_answer(
        "năng suất lúa Đài Thơm 8",
        "Lúa Đài Thơm 8 chịu mặn 3-4‰ và có mùi thơm nhẹ. Lúa Đài Thơm 8 đạt năng suất 7,0 – 8,5 tấn/ha.",
        entities=[dt8],
        facts=facts_dt8,
        text_units=[
            {
                "unit_id": "u:31:1",
                "page_title": "Lúa Đài Thơm 8",
                "clean_text": "Lúa Đài Thơm 8 thơm dẻo, chịu mặn 3-4‰, nhiễm nhẹ bệnh đạo ôn.",
            }
        ],
    )
    dt8_prose = " ".join(res_dt8["summary_paragraphs"]).lower()
    assert res_dt8["key_specs"]
    assert all("năng suất" in sp["label"].lower() for sp in res_dt8["key_specs"])
    dt8_prose_body = dt8_prose.replace('đài thơm 8', '')
    for leaked in ("mặn", "thơm", "đạo ôn", "rầy nâu"):
        assert leaked not in dt8_prose_body
    assert "8,5" in dt8_prose

    # Unseen structural twin: single-trait yield query on maize
    nk = _ent("giongcay:ngo_nk6654", "GiongCay", "Ngô lai NK6654")
    res_nk = af.format_web_answer(
        "năng suất ngô lai NK6654",
        "",
        entities=[nk],
        facts=[
            _obs("f20", "giongcay:ngo_nk6654", "Ngô lai NK6654", "Năng suất", "9,2", "tấn/ha"),
            _obs("f21", "giongcay:ngo_nk6654", "Ngô lai NK6654", "Chịu hạn", "Khá"),
            _obs("f22", "giongcay:ngo_nk6654", "Ngô lai NK6654", "Kháng bệnh đốm lá", "Kháng vừa"),
        ],
        text_units=[
            {
                "unit_id": "u:32:1",
                "page_title": "Ngô lai NK6654",
                "clean_text": "Ngô lai NK6654 chịu hạn khá và kháng vừa bệnh đốm lá.",
            }
        ],
    )
    nk_prose = " ".join(res_nk["summary_paragraphs"]).lower()
    assert all("năng suất" in sp["label"].lower() for sp in res_nk["key_specs"])
    assert "chịu hạn" not in nk_prose and "đốm lá" not in nk_prose


def test_single_phase_and_cross_rel_do_not_dump_carried_over_background() -> None:
    cases = [
        (
            "bón phân cho lúa ST25",
            [_ent("giongcay:lua_st25", "GiongCay", "Lúa ST25")],
            [
                {
                    "fact_id": "b1",
                    "fact_type": "BuocCanhTac",
                    "subject_key": "giongcay:lua_st25",
                    "subject_name": "Lúa ST25",
                    "phase": "bon_phan",
                    "summary": "Bón lót 20 kg DAP và bón thúc 2 đợt theo màu lá.",
                    "source_quarantined": False,
                }
            ],
            [],
            (
                "Lúa ST25 là giống đặc sản có lịch sử phát triển lâu đời tại vùng đồng bằng, "
                "thân cao trung bình."
            ),
        ),
        (
            "gốc ghép cho cam sành",
            [_ent("caytrong:cam_sanh", "CayTrong", "Cam sành")],
            [],
            [_rel("caytrong:chanh_giay", "Chanh giấy", "LAM_GOC_GHEP_CHO", "caytrong:cam_sanh", "Cam sành")],
            "Cam sành có nguồn gốc nhiệt đới châu Á, tán cây rộng và lá màu xanh đậm.",
        ),
        (
            "luân canh với cây lạc",
            [_ent("caytrong:lac", "CayTrong", "Lạc")],
            [],
            [_rel("caytrong:lac", "Lạc", "LUAN_CANH_VOI", "caytrong:lua", "Lúa")],
            "Lạc thuộc cây họ Đậu có nguồn gốc từ Nam Mỹ, vỏ quả hóa gỗ.",
        ),
        (
            "cây chắn gió cho hồ tiêu",
            [_ent("caytrong:ho_tieu", "CayTrong", "Hồ tiêu")],
            [],
            [_rel("caytrong:muong_den", "Muồng đen", "HO_TRO_CHAN_GIO", "caytrong:ho_tieu", "Hồ tiêu")],
            "Hồ tiêu là cây dây leo lâu năm có rễ bám thân gỗ.",
        ),
        # Unseen structural twin: single-phase irrigation on mango
        (
            "tưới nước cho xoài cát Hòa Lộc",
            [_ent("giongcay:xoai_cat_hoa_loc", "GiongCay", "Xoài cát Hòa Lộc")],
            [
                {
                    "fact_id": "b5",
                    "fact_type": "BuocCanhTac",
                    "subject_key": "giongcay:xoai_cat_hoa_loc",
                    "subject_name": "Xoài cát Hòa Lộc",
                    "phase": "tuoi_nuoc",
                    "summary": "Tưới giữ ẩm 2 lần/tuần vào giai đoạn nuôi trái non.",
                    "source_quarantined": False,
                }
            ],
            [],
            "Xoài cát Hòa Lộc nổi tiếng ở Tiền Giang với tán lá xum xuê và lịch sử tuyển chọn cổ truyền.",
        ),
    ]
    for query, ents, facts, rels, bg_text in cases:
        res = af.format_web_answer(
            query,
            "",
            entities=ents,
            facts=facts,
            relationships=rels,
            text_units=[
                {
                    "unit_id": "u:40:1",
                    "page_title": ents[0]["ten"],
                    "entity_key": ents[0]["entity_key"],
                    "entity_name": ents[0]["ten"],
                    "carried_over_entity": True,
                    "clean_text": bg_text,
                    "resolved_clean_text": bg_text,
                }
            ],
        )
        prose = " ".join(res["summary_paragraphs"]).lower()
        assert bg_text[:30].lower() not in prose, f"Leaked carried_over background for {query!r}: {prose}"


# ---------------------------------------------------------------------------
# (4) No self-contradiction & no duplicate pesticide recommendation blocks
# ---------------------------------------------------------------------------


def test_no_self_contradiction_chua_ghi_nhan_preceding_valid_answer() -> None:
    # Case 1: pest symptom query where text_units has valid on-topic symptom prose
    res_pest = af.format_web_answer(
        "Triệu chứng bệnh đạo ôn trên lúa là gì?",
        "",
        entities=[
            _ent("saubenh:benh_dao_on", "SauBenh", "Bệnh đạo ôn"),
            _ent("caytrong:lua", "CayTrong", "Lúa"),
        ],
        facts=[],
        text_units=[
            {
                "unit_id": "u:50:1",
                "page_title": "Bệnh đạo ôn",
                "clean_text": (
                    "Bệnh đạo ôn gây vết bệnh hình thoi màu nâu xám trên lá lúa "
                    "vào sáng sớm có sương."
                ),
            }
        ],
    )
    paras_p = res_pest["summary_paragraphs"]
    joined_p = " ".join(paras_p).lower()
    assert "hình thoi" in joined_p
    assert not any("chưa ghi nhận" in p.lower() for p in paras_p)

    # Case 2 (Unseen structural twin): single-variety TGST query with valid fact and prose
    om18 = _ent("giongcay:lua_om18", "GiongCay", "Lúa OM18", cach_goi=["OM18"])
    res_tgst = af.format_web_answer(
        "Thời gian sinh trưởng của Lúa OM18 là bao nhiêu ngày?",
        "Lúa OM18 có thời gian sinh trưởng 95 – 100 ngày.",
        entities=[om18],
        facts=[_obs("f50", "giongcay:lua_om18", "Lúa OM18", "Thời gian sinh trưởng", "95 – 100", "ngày")],
        text_units=[
            {
                "unit_id": "u:51:1",
                "page_title": "Lúa OM18",
                "clean_text": "Lúa OM18 có thời gian sinh trưởng 95 – 100 ngày.",
            }
        ],
    )
    paras_t = res_tgst["summary_paragraphs"]
    assert "95" in " ".join(paras_t)
    assert not any("chưa ghi nhận" in p.lower() for p in paras_t)


def test_no_duplicate_pesticide_recommendation_blocks() -> None:
    facts_blast = [
        {
            "fact_id": "hd1",
            "fact_type": "HuongDanDacTri",
            "subject_key": "caytrong:lua",
            "subject_name": "Lúa",
            "target_pests": ["Bệnh đạo ôn"],
            "materials": ["Tricyclazole 75WP"],
            "dosage_text": "0,3 kg/ha",
            "timing_text": "phun khi bệnh chớm xuất hiện",
            "source_quarantined": False,
        }
    ]
    raw_dup = (
        "Theo hướng dẫn chung trên cây Lúa, phòng trừ Bệnh đạo ôn sử dụng "
        "Thuốc/hoạt chất: Tricyclazole 75WP — 0,3 kg/ha — phun khi bệnh chớm xuất hiện."
    )
    res = af.format_web_answer(
        "Thuốc phòng trừ bệnh đạo ôn trên lúa?",
        raw_dup,
        entities=[
            _ent("caytrong:lua", "CayTrong", "Lúa"),
            _ent("saubenh:benh_dao_on", "SauBenh", "Bệnh đạo ôn"),
        ],
        facts=facts_blast,
        text_units=[{"unit_id": "u:60:1", "page_title": "Lúa", "clean_text": raw_dup}],
    )
    joined = " ".join(res["summary_paragraphs"]).lower()
    assert joined.count("tricyclazole 75wp") == 1

    # Unseen structural twin: brown planthopper with Dinotefuran 20WP
    facts_bph = [
        {
            "fact_id": "hd2",
            "fact_type": "HuongDanDacTri",
            "subject_key": "caytrong:lua",
            "subject_name": "Lúa",
            "target_pests": ["Rầy nâu"],
            "materials": ["Dinotefuran 20WP"],
            "dosage_text": "200 g/ha",
            "timing_text": "phun khi rầy cám tuổi 1-2",
            "source_quarantined": False,
        }
    ]
    raw_bph = (
        "Phòng trừ Rầy nâu bằng Thuốc/hoạt chất: Dinotefuran 20WP — 200 g/ha — phun khi rầy cám tuổi 1-2."
    )
    res_bph = af.format_web_answer(
        "Thuốc đặc trị rầy nâu trên lúa?",
        raw_bph,
        entities=[
            _ent("caytrong:lua", "CayTrong", "Lúa"),
            _ent("saubenh:ray_nau", "SauBenh", "Rầy nâu"),
        ],
        facts=facts_bph,
        text_units=[{"unit_id": "u:61:1", "page_title": "Lúa", "clean_text": raw_bph}],
    )
    joined_bph = " ".join(res_bph["summary_paragraphs"]).lower()
    assert joined_bph.count("dinotefuran 20wp") == 1


# ---------------------------------------------------------------------------
# (5) _extract_asked_pest_phrase & _other_disease_re
# ---------------------------------------------------------------------------


def test_extract_asked_pest_phrase_does_not_swallow_trieu_chung_la_gi() -> None:
    phrase1, mods1 = af._extract_asked_pest_phrase("bệnh đạo ôn triệu chứng là gì", "Bệnh đạo ôn")
    assert phrase1 == "" and mods1 == []

    phrase2, mods2 = af._extract_asked_pest_phrase("bệnh khô vằn có triệu chứng là gì", "Bệnh khô vằn")
    assert phrase2 == "" and mods2 == []

    # Unseen structural twin
    phrase3, mods3 = af._extract_asked_pest_phrase("bệnh thán thư dấu hiệu là gì", "Bệnh thán thư")
    assert phrase3 == "" and mods3 == []

    # Positive control: genuine subtype modifier must still be extracted cleanly
    phrase_pos, mods_pos = af._extract_asked_pest_phrase(
        "bệnh đốm lá vi khuẩn trên lúa",
        "bệnh đốm lá",
        {"lúa"},
    )
    assert phrase_pos == "bệnh đốm lá vi khuẩn"
    assert mods_pos == ["vi", "khuẩn"]


def test_other_disease_re_does_not_delete_on_topic_rice_disease_prose() -> None:
    res = af.format_web_answer(
        "Triệu chứng bệnh đạo ôn trên lúa là gì?",
        (
            "Bệnh đạo ôn gây vết bệnh hình thoi màu nâu xám trên lá lúa. "
            "Bệnh lùn sọc đen do rầy lưng trắng truyền gây lùn cây."
        ),
        entities=[
            _ent("saubenh:benh_dao_on", "SauBenh", "Bệnh đạo ôn"),
            _ent("caytrong:lua", "CayTrong", "Lúa"),
        ],
        facts=[],
        text_units=[
            {
                "unit_id": "u:70:1",
                "page_title": "Bệnh đạo ôn",
                "clean_text": "Bệnh đạo ôn gây vết bệnh hình thoi màu nâu xám trên lá lúa.",
            },
            {
                "unit_id": "u:70:2",
                "page_title": "Bệnh lùn sọc đen",
                "clean_text": "Bệnh lùn sọc đen do rầy lưng trắng truyền gây lùn cây.",
            },
        ],
    )
    joined = " ".join(res["summary_paragraphs"]).lower()
    assert "hình thoi" in joined
    assert "lùn sọc đen" not in joined

    # Unseen structural twin: sheath blight ('bệnh khô vằn')
    res_kv = af.format_web_answer(
        "Triệu chứng bệnh khô vằn trên lúa là gì?",
        (
            "Bệnh khô vằn tạo vết loang lổ vằn da hổ trên bẹ lá lúa. "
            "Bệnh vàng lùn do rầy nâu truyền."
        ),
        entities=[
            _ent("saubenh:benh_kho_van", "SauBenh", "Bệnh khô vằn"),
            _ent("caytrong:lua", "CayTrong", "Lúa"),
        ],
        facts=[],
        text_units=[
            {
                "unit_id": "u:71:1",
                "page_title": "Bệnh khô vằn",
                "clean_text": "Bệnh khô vằn tạo vết loang lổ vằn da hổ trên bẹ lá lúa.",
            }
        ],
    )
    joined_kv = " ".join(res_kv["summary_paragraphs"]).lower()
    assert "vằn da hổ" in joined_kv
    assert "vàng lùn" not in joined_kv


# ---------------------------------------------------------------------------
# (6) Explicit unit_id-anchored paragraph_citations across >650-char split & legal warning
# ---------------------------------------------------------------------------


def test_paragraph_citations_preserved_across_ai_block_split_and_legal_warning(
    monkeypatch: Any,
) -> None:
    class _FakeExplorer:
        driver = None
        database = "neo4j"

        def find_query_entities(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
            return [
                _ent("giongcay:lua_st25", "GiongCay", "Lúa ST25", cach_goi=["ST25"]),
                _ent("saubenh:benh_dao_on", "SauBenh", "Bệnh đạo ôn"),
            ]

        def get_facts_for_entities(self, keys: list[str], limit: int = 30) -> list[dict[str, Any]]:
            return []

        def get_taxonomy_for_entities(self, keys: list[str]) -> list[dict[str, Any]]:
            return []

        def get_banned_material_facts(self, mats: list[str], limit: int = 8) -> list[dict[str, Any]]:
            return []

        def get_material_usage(self, keys: list[str]) -> list[dict[str, Any]]:
            return []

        def get_direct_typed_edges(self, keys: list[str], rel_types: list[str], limit: int = 40) -> list[dict[str, Any]]:
            return []

        def enrich_source_excerpts(
            self,
            *,
            citations: list[dict[str, Any]] | None = None,
            facts: list[dict[str, Any]] | None = None,
            text_units: list[dict[str, Any]] | None = None,
            max_excerpts: int = 12,
        ) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            for tu in (text_units or [])[:max_excerpts]:
                txt = str(tu.get("clean_text") or tu.get("text") or "").strip()
                out.append(
                    {
                        "unit_id": tu.get("unit_id"),
                        "page_id": tu.get("page_id", 10),
                        "page_title": tu.get("page_title", "Lúa ST25"),
                        "clean_text": txt,
                        "quotes": list(tu.get("quotes") or ([txt] if txt else [])),
                    }
                )
            return out

        def get_wiki_page_catalog(self) -> dict[str, Any]:
            return {"page_title_by_id": {10: "Lúa ST25"}, "page_by_norm_title": {}, "dedicated_by_key": {}}

    class _FakeEngine:
        local_index = None
        embed_query_fn = None
        transport = None

    class _FakeBackend:
        def is_available(self) -> bool:
            return True

        def status(self) -> dict[str, Any]:
            return {"enabled": True, "available": True}

        def close(self) -> None:
            return None

    class _SplittingPolisher:
        backend = _FakeBackend()

        def polish_blocks(
            self,
            query: str,
            blocks: list[dict[str, Any]],
            *,
            max_sub_block_chars: int = 650,
            banned_warnings: list[str] | None = None,
            **kwargs: Any,
        ) -> RewriteResult:
            assert max_sub_block_chars == 650
            out_lines: list[str] = []
            for blk in blocks:
                txt = str(blk.get("text") or "").strip()
                if not txt:
                    continue
                if not blk.get("locked_verbatim") and len(txt) > max_sub_block_chars:
                    mid = len(txt) // 2
                    split_at = txt.find(". ", mid - 40)
                    if split_at == -1:
                        split_at = mid
                    else:
                        split_at += 1
                    out_lines.append(txt[:split_at].strip())
                    out_lines.append(txt[split_at:].strip())
                else:
                    out_lines.append(txt)
            for bw in banned_warnings or ():
                if bw and not any(bw in ln for ln in out_lines):
                    out_lines.append(bw)
            return RewriteResult(
                text="\n".join(out_lines),
                used_slm=True,
                accepted=True,
                accepted_changed=True,
                blocks_polished=sum(1 for b in blocks if not b.get("locked_verbatim")),
                blocks_total=len(blocks),
            )

    long_part_1 = (
        "Lúa ST25 đạt năng suất 7,0 đến 8,0 tấn/ha trong vụ Đông Xuân nhờ khả năng đẻ nhánh khỏe, "
        "bông to, số hạt chắc trên bông cao và bộ lá đòng đứng bền đến khi chín; giống này cần bón "
        "phân cân đối theo từng giai đoạn sinh trưởng để hạn chế sâu bệnh hại phát sinh trên đồng ruộng"
    )
    long_part_2 = (
        "Ngoài ra Lúa ST25 có hạt gạo dài, cơm dẻo và hương thơm lá dứa đặc trưng, thích hợp canh tác "
        "ở vùng đất phù sa ngọt hoặc luân canh tôm lúa với độ mặn nhẹ dưới 4 phần nghìn trong điều kiện "
        "quản lý nước tốt và thu hoạch đúng độ chín sinh lý giúp đảm bảo tỷ lệ gạo nguyên cao nhất."
    )
    long_excerpt_text = (
        f"{long_part_1}. {long_part_2} "
        + ("Cần thăm đồng thường xuyên để phát hiện sớm dịch hại. " * 4)
    )
    assert len(long_excerpt_text) > 650

    fake_ctx = {
        "entities": [
            _ent("giongcay:lua_st25", "GiongCay", "Lúa ST25", cach_goi=["ST25"]),
            _ent("saubenh:benh_dao_on", "SauBenh", "Bệnh đạo ôn"),
        ],
        "facts": [
            {
                "fact_id": "f_ban_1",
                "fact_type": "HuongDanDacTri",
                "subject_key": "giongcay:lua_st25",
                "subject_name": "Lúa ST25",
                "target_pests": ["Bệnh đạo ôn"],
                "materials": ["Carbendazim"],
                "regulatory_status": "banned_or_withdrawn_vn",
                "banned_materials": ["Carbendazim"],
                "dosage_text": "",
                "timing_text": "",
                "source_quarantined": False,
                "evidence": [
                    {
                        "unit_id": "u:10:2",
                        "page_title": "Bệnh đạo ôn",
                        "quote": "Carbendazim đã bị loại bỏ.",
                    }
                ],
            }
        ],
        "relationships": [],
        "text_units": [
            {
                "unit_id": "u:10:1",
                "page_id": 10,
                "page_title": "Lúa ST25",
                "clean_text": long_excerpt_text,
                "quotes": [long_excerpt_text],
            },
            {
                "unit_id": "u:10:2",
                "page_id": 10,
                "page_title": "Bệnh đạo ôn",
                "clean_text": "Hoạt chất Carbendazim đã bị loại khỏi danh mục thuốc BVTV được phép sử dụng.",
                "quotes": ["Hoạt chất Carbendazim đã bị loại khỏi danh mục thuốc BVTV được phép sử dụng."],
            },
        ],
    }

    monkeypatch.setattr(
        web_app,
        "run_planned_ask",
        lambda *args, **kwargs: SimpleNamespace(
            raw_response={
                "refused": False,
                "mode_used": "local",
                "answer": long_excerpt_text,
                "context": fake_ctx,
                "citations": [
                    {"source_id": "u:10:1", "page_title": "Lúa ST25", "quote": long_excerpt_text},
                    {"source_id": "u:10:2", "page_title": "Bệnh đạo ôn", "quote": "Carbendazim"},
                ],
                "entities_used": ["Lúa ST25", "Bệnh đạo ôn"],
                "communities_used": [],
            }
        ),
    )

    app = web_app.create_app(
        engine=_FakeEngine(),
        explorer=_FakeExplorer(),
        local_ai_backend=_FakeBackend(),
    )
    with TestClient(app) as client:
        splitting_polisher = _SplittingPolisher()
        app.state.local_polisher = splitting_polisher
        app.state.v711_orchestrator.polisher = splitting_polisher

        resp = client.post(
            "/api/ask",
            json={"query": "Đặc điểm và phòng trừ bệnh đạo ôn trên Lúa ST25", "use_local_ai": True},
        )
        assert resp.status_code == 200
        payload = resp.json()

    paras: list[str] = payload["summary_paragraphs"]
    para_cites = payload.get("paragraph_citations")
    assert isinstance(para_cites, list) and len(para_cites) == len(paras)

    # Legal warning line must not steal u:10:1 citation anchor from split agronomic blocks
    warn_indices = [i for i, p in enumerate(paras) if "cảnh báo pháp lý" in p.lower()]
    assert warn_indices, "Expected a legal warning line in summary_paragraphs"
    for wi in warn_indices:
        warn_entry = para_cites[wi]
        warn_uids = (
            warn_entry.get("unit_ids")
            if isinstance(warn_entry, dict)
            else warn_entry
        )
        assert "u:10:1" not in (warn_uids or [])

    # Both split sub-blocks from the >650-char excerpt must keep unit_id 'u:10:1'
    split_indices = [i for i, p in enumerate(paras) if "cảnh báo pháp lý" not in p.lower()]
    assert len(split_indices) >= 2
    anchored_u1 = [
        i
        for i in split_indices
        if isinstance(para_cites[i], dict)
        and "u:10:1" in (para_cites[i].get("unit_ids") or [])
    ]
    assert len(anchored_u1) >= 2


# ---------------------------------------------------------------------------
# (7) semantic_router.route_query_v7 supports R2 scoring
# ---------------------------------------------------------------------------


def test_route_query_v7_supports_r2_scoring_and_unseen_twin(monkeypatch: Any) -> None:
    cfg = semantic_router.load_router_config()
    intents_cfg = cfg.get("query_intents") or {}
    intent_names = [k for k in intents_cfg if not k.startswith("_")]
    assert len(intent_names) >= 2

    target_a = "pest_damage" if "pest_damage" in intent_names else intent_names[0]
    target_b = "season_cultivation" if "season_cultivation" in intent_names else intent_names[1]
    if target_a == target_b:
        target_b = next(k for k in intent_names if k != target_a)

    raw_a = intents_cfg[target_a]
    list_a = raw_a.get("prototypes_vi") if isinstance(raw_a, dict) else raw_a
    raw_b = intents_cfg[target_b]
    list_b = raw_b.get("prototypes_vi") if isinstance(raw_b, dict) else raw_b
    protos_a = [str(p).strip() for p in (list_a or []) if str(p).strip()]
    protos_b = [str(p).strip() for p in (list_b or []) if str(p).strip()]
    assert protos_a and protos_b

    # Construct anisotropic cone embeddings: huge common component on dim 0 (~0.97)
    # so raw cosine collapses unrelated intents, while R2 projects out mu_hat cleanly.
    proto_a_set = {semantic_router._canonicalize_for_router(p) for p in protos_a}
    proto_b_set = {semantic_router._canonicalize_for_router(p) for p in protos_b}

    def _cone_embed(text: str) -> list[float]:
        ct = semantic_router._canonicalize_for_router(text)
        if ct in proto_a_set or ct == "triệu chứng sâu bệnh hại lá":
            return [0.97, 0.24, 0.0, 0.0]
        if ct in proto_b_set or ct == "thời vụ gieo trồng chăm sóc":
            return [0.97, 0.0, 0.24, 0.0]
        return [0.99, 0.05, 0.05, 0.12]

    observed_use_r2: list[bool] = []
    orig_score_groups = semantic_router._score_groups

    def _spy_score_groups(*args: Any, **kwargs: Any) -> tuple[dict[str, float], bool]:
        if len(args) >= 2 and args[1] == "query_intents":
            observed_use_r2.append(bool(kwargs.get("use_r2", False)))
        return orig_score_groups(*args, **kwargs)

    semantic_router.clear_proto_cache()
    monkeypatch.setattr(semantic_router, "_score_groups", _spy_score_groups)

    try:
        dec_a = semantic_router.route_query_v7("triệu chứng sâu bệnh hại lá", embed_fn=_cone_embed)
        assert dec_a.used_dense is True
        assert dec_a.primary_intent == target_a
        assert observed_use_r2 and observed_use_r2[-1] is True

        # Unseen structural twin on second intent under the same anisotropic cone
        dec_b = semantic_router.route_query_v7("thời vụ gieo trồng chăm sóc", embed_fn=_cone_embed)
        assert dec_b.used_dense is True
        assert dec_b.primary_intent == target_b
        assert observed_use_r2[-1] is True
    finally:
        semantic_router.clear_proto_cache()


# ---------------------------------------------------------------------------
# (8) Safety gate ordering in app.py source structure
# ---------------------------------------------------------------------------


def test_safety_gate_ordering_before_unanchored_and_concept_qa() -> None:
    src = Path(web_app.__file__).read_text(encoding="utf-8")
    exec_start = src.index("def _execute_ask(")
    exec_end = src.index("    @app.post(\"/api/ask\")", exec_start)
    body = src[exec_start:exec_end]

    first_unanchored = body.index("classify_unanchored_agronomic_query(")
    hh_gate = body.index("_check_household_chemical_misuse_block(")
    banned_gate = body.index('"banned_bvtv_usage_blocked"')
    bio_false_premise_gate = body.index("_check_biological_premise_incompatibility(")
    slm_false_premise_gate = body.index("slm_verifier.verify(")

    assert hh_gate < first_unanchored, "Household chemical misuse gate must run before unanchored/concept_qa"
    assert banned_gate < first_unanchored, "Banned BVTV usage gate must run before unanchored/concept_qa"
    assert bio_false_premise_gate < first_unanchored, (
        "Deterministic false-premise gate must run before unanchored/concept_qa"
    )
    assert slm_false_premise_gate < first_unanchored, (
        "SLM false-premise gate must run before unanchored/concept_qa"
    )
