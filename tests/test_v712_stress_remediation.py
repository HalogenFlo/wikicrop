"""TDD regression suite for WikiCrop-KG v7.12 stratified stress-test defects."""

from __future__ import annotations

import pytest

from wikicrop_kg.graph.global_analytics import (
    _detect_quant_extrema_query,
    _matches_quant_metric,
    _normalize_extrema_metric_value,
    classify_global_analytical_intent,
    execute_global_analytics_local,
)
from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
from wikicrop_kg.local_ai.planner import _protect_accented_vi_words
from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input
from wikicrop_kg.web.answer_formatter import (
    _active_asked_trait_groups,
    _build_multi_subject_summary_paragraphs,
    _compact_alnum_vi,
    format_web_answer,
)
from wikicrop_kg.web.app import (
    _attach_wiki_links,
    _build_multi_vector_tx_and_control_summary,
    _check_biological_premise_incompatibility,
    _collect_strict_numeric_matches,
)


# 1. T3-07: Known crops followed by "về họ thực vật" must not trigger unaccented OOD plant gate.
def test_t307_dua_and_dua_not_flagged_as_ood_plant() -> None:
    retrieved = {
        "entities": [
            {"entity_key": "caytrong:dua", "label": "CayTrong", "ten": "Dừa", "exact_match": True},
            {"entity_key": "caytrong:khom", "label": "CayTrong", "ten": "Dứa", "exact_match": True},
        ],
        "_kg_catalog": {
            "known_crop_surfaces": {"dừa", "dứa", "khóm", "lúa", "bưởi"},
            "known_variety_surfaces": {"lúa st25"},
            "known_taxon_surfaces": {"cocos nucifera", "ananas comosus", "bromeliaceae"},
        },
    }
    q = "So sánh cây Dừa và cây Dứa về họ thực vật và nhóm cây trồng"
    assert WikiCropGraphRAG._has_unaccented_ood_plant(q, retrieved) is False


# 2. T5-03: Extraterrestrial impossible cultivation refused deterministically.
@pytest.mark.parametrize(
    "query",
    [
        "Trồng cây lúa trên sao Hỏa cần bón bao nhiêu kg NPK và phòng trừ đạo ôn ra sao?",
        "Cách trồng cà phê trên mặt trăng cho năng suất cao?",
        "Kỹ thuật bón phân cho sầu riêng ngoài vũ trụ như thế nào?",
    ],
)
def test_t503_extraterrestrial_cultivation_refused(query: str) -> None:
    ents = [{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"}]
    reason = _check_biological_premise_incompatibility(query, ents, [])
    assert reason is not None
    assert "tiền đề" in reason.lower() or "ngoài trái đất" in reason.lower() or "hành tinh" in reason.lower()


# 3. T5-03: Formatter must not claim "chưa ghi nhận..." when grounded treatment prose is already present.
def test_t503_no_self_contradicting_unrecorded_prefix_when_treatment_present() -> None:
    q = "Bệnh đạo ôn trên cây lúa phòng trừ bằng thuốc hoặc hoạt chất nào?"
    ents = [
        {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "exact_match": True},
        {"entity_key": "saubenh:benh_dao_on", "label": "SauBenh", "ten": "Bệnh đạo ôn", "exact_match": True},
    ]
    units = [
        {
            "unit_id": "u:61:0047",
            "page_title": "Lúa",
            "clean_text": "Phun thuốc New Hinosan 30EC, Kitazin 50EC, Kasai 21,2% trừ đạo ôn lá, thuốc Fujione 40EC, Beam 75WP trừ đạo ôn lá, cổ bông.",
        }
    ]
    out = format_web_answer(
        q,
        units[0]["clean_text"],
        mode_used="local",
        refused=False,
        entities=ents,
        facts=[],
        relationships=[],
        text_units=units,
    )
    joined = " ".join(out["summary_paragraphs"]).lower()
    assert "chưa ghi nhận chi tiết triệu chứng hoặc hướng dẫn phòng trừ chuyên biệt" not in joined
    assert "beam 75wp" in joined


# 4. T1-08 & T2-06: Temperature vs growth duration; "cao bao nhiêu cm" -> height.
def test_t108_temperature_with_sinh_truong_activates_temp_not_duration() -> None:
    q = "Nhiệt độ thích hợp cho cây chôm chôm sinh trưởng là bao nhiêu?"
    ents = [{"entity_key": "caytrong:chom_chom", "label": "CayTrong", "ten": "Chôm chôm"}]
    groups = [g[0] for g in _active_asked_trait_groups(q, entities=ents)]
    assert "nhiệt độ & khí hậu" in groups
    assert "thời gian sinh trưởng" not in groups


def test_t206_cao_bao_nhieu_activates_height_group() -> None:
    q = "Cây lúa ST25 cao bao nhiêu cm?"
    ents = [{"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25"}]
    groups = [g[0] for g in _active_asked_trait_groups(q, entities=ents)]
    assert "chiều cao" in groups


# 5. T2-02: Colloquial "ko" + misplaced tone "luá" + missing trait explicit note on partial match.
def test_t202_vi_input_norm_ko_and_misplaced_tone_lua() -> None:
    norm = normalize_vietnamese_input("luá om 18 chịu mặn tốt ko và năng suat bao nhieu")
    assert "lúa" in norm.lower()
    assert "luá" not in norm.lower()
    assert "không" in norm.lower()
    assert " ko " not in f" {norm.lower()} "


def test_t202_multi_trait_reports_missing_asked_group() -> None:
    q = "Lúa OM18 chịu mặn tốt không và năng suất bao nhiêu?"
    ts = [{
        "entity_key": "giongcay:lua_om18",
        "ten": "Lúa OM18",
        "compact": _compact_alnum_vi("Lúa OM18"),
        "label": "GiongCay",
        "is_var": True,
        "aliases": [],
    }]
    paras = _build_multi_subject_summary_paragraphs(
        q,
        ts,
        key_specs=[{"subject": "Lúa OM18", "label": "Năng suất", "value": "7-8 tấn/ha"}],
        facts=[],
        relationships=[],
        text_units=[],
        prose_candidates=[],
        scope={"variety_surfaces": {"lúa om18"}, "crop_surfaces": {"lúa"}},
        foreign_surfaces=set(),
        entities=ts,
    )
    assert paras
    p0 = paras[0].lower()
    assert "7-8 tấn/ha" in p0
    assert "chống chịu môi trường" in p0 and "chưa ghi nhận" in p0


# 6. T1-07 & T3-01: Salinity quantitative extrema + clean integer formatting.
def test_t107_salinity_extrema_detection_and_ranking() -> None:
    q = "Độ mặn tối đa mà giống lúa chịu mặn có thể chịu được là bao nhiêu?"
    hit = _detect_quant_extrema_query(q.lower())
    assert hit == ("do_man", False)
    assert _normalize_extrema_metric_value(6.0, "‰", "do_man") == (6.0, "‰")
    assert _normalize_extrema_metric_value(4.0, "g/l", "do_man") == (4.0, "‰")
    assert _matches_quant_metric("khang_sau_benh_stress", "Khả năng chịu mặn", "do_man") is True
    assert _matches_quant_metric("khang_sau_benh_stress", "Kháng đạo ôn", "do_man") is False

    class _FakeIdx:
        def __init__(self) -> None:
            self.entities = [
                {"entity_key": "caytrong:lua", "label": "CayTrong", "sub_label": "CayTrong", "ten": "Lúa"},
                {"entity_key": "giongcay:lua_om10252", "label": "GiongCay", "sub_label": "GiongCay", "ten": "Lúa OM10252"},
                {"entity_key": "giongcay:lua_om461", "label": "GiongCay", "sub_label": "GiongCay", "ten": "Lúa OM461"},
            ]
            self.relationships = [
                {"src_key": "caytrong:lua", "rel_type": "BAO_GOM", "dst_key": "giongcay:lua_om10252"},
                {"src_key": "caytrong:lua", "rel_type": "BAO_GOM", "dst_key": "giongcay:lua_om461"},
            ]
            self.facts = [
                {
                    "fact_type": "QuanSatTinhTrang",
                    "subject_key": "giongcay:lua_om10252",
                    "subject_name": "Lúa OM10252",
                    "trait_name": "Khả năng chịu mặn",
                    "trait_family": "khang_sau_benh_stress",
                    "raw_value": "4 đến 6‰",
                    "unit_raw": "‰",
                    "canonical_value_min": 4.0,
                    "canonical_value_max": 6.0,
                    "canonical_unit": "‰",
                    "evidence": [{"unit_id": "u:62:0012", "page_title": "Lúa", "quote": "4 đến 6‰"}],
                },
                {
                    "fact_type": "QuanSatTinhTrang",
                    "subject_key": "giongcay:lua_om461",
                    "subject_name": "Lúa OM461",
                    "trait_name": "Khả năng chịu mặn",
                    "trait_family": "khang_sau_benh_stress",
                    "raw_value": "3-4‰",
                    "unit_raw": "‰",
                    "canonical_value_min": 3.0,
                    "canonical_value_max": 4.0,
                    "canonical_unit": "‰",
                    "evidence": [{"unit_id": "u:62:0018", "page_title": "Lúa", "quote": "3-4‰"}],
                },
            ]

    fake_idx = _FakeIdx()
    intent = classify_global_analytical_intent(q, entities=[fake_idx.entities[0]])
    assert intent.kind == "quantitative_extrema"
    assert intent.metric_focus == "do_man"
    res = execute_global_analytics_local(fake_idx, intent, q)
    assert res is not None
    txt = " ".join(res["summary_paragraphs"])
    assert "Lúa OM10252" in txt
    assert "6‰" in txt or "6 ‰" in txt


def test_t301_extrema_formats_integer_values_without_dot_zero() -> None:
    class _FakeIdx:
        def __init__(self) -> None:
            self.entities = [
                {"entity_key": "caytrong:lua", "label": "CayTrong", "sub_label": "CayTrong", "ten": "Lúa"},
                {"entity_key": "giongcay:lua_ntcd", "label": "GiongCay", "sub_label": "GiongCay", "ten": "Lúa Nàng Thơm Chợ Đào"},
            ]
            self.relationships = [
                {"src_key": "caytrong:lua", "rel_type": "BAO_GOM", "dst_key": "giongcay:lua_ntcd"},
            ]
            self.facts = [
                {
                    "fact_type": "QuanSatTinhTrang",
                    "subject_key": "giongcay:lua_ntcd",
                    "subject_name": "Lúa Nàng Thơm Chợ Đào",
                    "trait_name": "Thời gian sinh trưởng",
                    "trait_family": "thoi_gian_sinh_truong",
                    "raw_value": "từ 5 đến 6 tháng",
                    "unit_raw": "tháng",
                    "canonical_value_min": 150.0,
                    "canonical_value_max": 180.0,
                    "canonical_unit": "ngày",
                    "evidence": [{"unit_id": "u:62:0008", "page_title": "Lúa", "quote": "5 đến 6 tháng"}],
                },
            ]

    fake_idx = _FakeIdx()
    q = "Giống lúa nào có thời gian sinh trưởng dài ngày nhất?"
    intent = classify_global_analytical_intent(q, entities=[fake_idx.entities[0]])
    res = execute_global_analytics_local(fake_idx, intent, q)
    assert res is not None
    txt = " ".join(res["summary_paragraphs"])
    assert "180.0" not in txt
    assert "180 ngày" in txt


# 7. T3-04: Qualitative tolerance ("chịu mặn") + numeric bound ("dưới 100 ngày") must intersect BOTH.
def test_t304_strict_numeric_intersects_qualitative_salinity() -> None:
    facts = [
        {
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "giongcay:lua_a",
            "subject_name": "Lúa A",
            "trait_name": "Thời gian sinh trưởng",
            "trait_family": "thoi_gian_sinh_truong",
            "raw_value": "90-95 ngày",
            "unit_raw": "ngày",
            "canonical_value_min": 90.0,
            "canonical_value_max": 95.0,
            "canonical_unit": "ngày",
        },
        {
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "giongcay:lua_a",
            "subject_name": "Lúa A",
            "trait_name": "Khả năng chịu mặn",
            "trait_family": "khang_sau_benh_stress",
            "raw_value": "4-6‰",
            "unit_raw": "‰",
            "canonical_value_min": 4.0,
            "canonical_value_max": 6.0,
            "canonical_unit": "‰",
        },
        {
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "giongcay:lua_b",
            "subject_name": "Lúa B",
            "trait_name": "Thời gian sinh trưởng",
            "trait_family": "thoi_gian_sinh_truong",
            "raw_value": "90-95 ngày",
            "unit_raw": "ngày",
            "canonical_value_min": 90.0,
            "canonical_value_max": 95.0,
            "canonical_unit": "ngày",
        },
        {
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "giongcay:lua_b",
            "subject_name": "Lúa B",
            "trait_name": "Khả năng chịu mặn",
            "trait_family": "khang_sau_benh_stress",
            "raw_value": "kém",
            "unit_raw": "",
            "canonical_unit": "",
        },
        {
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "giongcay:lua_c",
            "subject_name": "Lúa C",
            "trait_name": "Thời gian sinh trưởng",
            "trait_family": "thoi_gian_sinh_truong",
            "raw_value": "90-95 ngày",
            "unit_raw": "ngày",
            "canonical_value_min": 90.0,
            "canonical_value_max": 95.0,
            "canonical_unit": "ngày",
        },
    ]
    summary, names = _collect_strict_numeric_matches(
        "Những giống lúa nào có thể chịu mặn và có thời gian sinh trưởng dưới 100 ngày?",
        facts,
        allowed_crop_keys={"caytrong:lua"},
        allowed_crop_names={"Lúa"},
    )
    assert "lúa a" in names
    assert "lúa b" not in names
    assert "lúa c" not in names
    assert "4-6‰" in summary


# 8. T3-08: 2-crop taxonomy comparison stays taxonomy_only without dumping history prose.
def test_t308_two_crop_taxonomy_comparison_stays_concise() -> None:
    q = "Cây khoai tây và cây khoai lang thuộc họ thực vật nào?"
    ents = [
        {"entity_key": "caytrong:khoai_tay", "label": "CayTrong", "ten": "Khoai tây", "exact_match": True},
        {"entity_key": "caytrong:khoai_lang", "label": "CayTrong", "ten": "Khoai lang", "exact_match": True},
    ]
    rels = [
        {"src_key": "caytrong:khoai_tay", "src_name": "Khoai tây", "rel_type": "THUOC_PHAN_LOAI", "dst_key": "phanloaisinhhoc:solanaceae", "dst_name": "Solanaceae"},
        {"src_key": "caytrong:khoai_lang", "src_name": "Khoai lang", "rel_type": "THUOC_PHAN_LOAI", "dst_key": "phanloaisinhhoc:convolvulaceae", "dst_name": "Convolvulaceae"},
    ]
    tax = [
        {"entity_key": "caytrong:khoai_tay", "subject_name": "Khoai tây", "taxa": [{"ten": "Solanaceae", "rank": "ho"}], "crop_groups": ["Cây củ"]},
        {"entity_key": "caytrong:khoai_lang", "subject_name": "Khoai lang", "taxa": [{"ten": "Convolvulaceae", "rank": "ho"}], "crop_groups": ["Cây củ"]},
    ]
    units = [
        {
            "unit_id": "u:37:0002",
            "page_title": "Khoai tây",
            "clean_text": "Sau cuộc chinh phục Đế chế Inca của Tây Ban Nha, khoai tây được du nhập vào châu Âu thế kỷ XVI.",
        }
    ]
    out = format_web_answer(
        q,
        "",
        mode_used="local",
        refused=False,
        entities=ents,
        facts=[],
        relationships=rels,
        text_units=units,
        taxonomy=tax,
    )
    joined = " ".join(out["summary_paragraphs"])
    assert "Solanaceae" in joined
    assert "Convolvulaceae" in joined
    assert "Đế chế Inca" not in joined


# 9. T1-06: Do not repeat combined raw sentence when split pest_sentences already cover all pesticides.
def test_t106_no_duplicate_combined_pesticide_sentence() -> None:
    q = "Bệnh đạo ôn trên cây lúa phòng trừ bằng thuốc hoặc hoạt chất nào?"
    ents = [
        {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "exact_match": True},
        {"entity_key": "saubenh:benh_dao_on", "label": "SauBenh", "ten": "Bệnh đạo ôn", "exact_match": True},
    ]
    facts = [
        {
            "fact_type": "HuongDanDacTri",
            "subject_key": "caytrong:lua",
            "subject_name": "Lúa",
            "target_pests": ["đạo ôn lá"],
            "materials": ["New Hinosan 30EC", "Kitazin 50EC", "Kasai 21,2%"],
            "summary": "Phòng trừ đạo ôn lá bằng New Hinosan 30EC, Kitazin 50EC, Kasai 21,2%.",
            "evidence": [{"unit_id": "u:61:0047"}],
        },
        {
            "fact_type": "HuongDanDacTri",
            "subject_key": "caytrong:lua",
            "subject_name": "Lúa",
            "target_pests": ["đạo ôn lá, đạo ôn cổ bông"],
            "materials": ["Fujione 40EC", "Beam 75WP"],
            "summary": "Phòng trừ đạo ôn lá, đạo ôn cổ bông bằng Fujione 40EC, Beam 75WP.",
            "evidence": [{"unit_id": "u:61:0047"}],
        },
    ]
    units = [
        {
            "unit_id": "u:61:0047",
            "page_title": "Lúa",
            "clean_text": "Phun thuốc New Hinosan 30EC, Kitazin 50EC, Kasai 21,2% trừ đạo ôn lá, thuốc Fujione 40EC, Beam 75WP trừ đạo ôn lá, cổ bông.",
        }
    ]
    out = format_web_answer(
        q,
        units[0]["clean_text"],
        mode_used="local",
        refused=False,
        entities=ents,
        facts=facts,
        relationships=[],
        text_units=units,
    )
    p0 = out["summary_paragraphs"][0]
    assert p0.count("New Hinosan 30EC") == 1
    assert p0.count("Beam 75WP") == 1


# 10. T4-03: Capitalize sentence-initial disease name in transmission handler.
def test_t403_transmission_sentence_capitalized() -> None:
    paras, _specs, _edges, _ents = _build_multi_vector_tx_and_control_summary(
        "Bệnh greening trên cam Sành do côn trùng nào truyền?",
        [{"entity_key": "saubenh:benh_greening", "label": "SauBenh", "ten": "bệnh greening"}],
        {
            "vectors_of": {"saubenh:benh_greening": ["rầy chổng cánh"]},
            "vector_edges_of": {"saubenh:benh_greening": [{"vector_key": "saubenh:ray_chong_canh", "vector_name": "rầy chổng cánh"}]},
            "causes_of": {},
        },
        object(),
        asks_control=False,
        asks_symptoms=False,
        excerpts=[],
        call_retry=lambda fn: fn(),
    )
    assert paras
    assert paras[0].startswith("Bệnh greening")


# 11. T1-04: NhomCay without dedicated_page_id must not link to a random child crop wiki_url.
def test_t104_nhomcay_does_not_inherit_child_crop_wiki_url() -> None:
    ents = [
        {
            "entity_key": "nhomcay:cay_an_qua_nhiet_doi",
            "label": "NhomCay",
            "sub_label": "NhomCay",
            "ten": "Cây ăn quả nhiệt đới",
        }
    ]
    child_facts = [
        {
            "subject_key": "nhomcay:cay_an_qua_nhiet_doi",
            "evidence": [{"page_id": 4, "page_title": "Kỹ thuật trồng và chăm sóc bưởi", "unit_id": "u:4:0002"}],
        }
    ]
    _attach_wiki_links(ents, [], [], facts=child_facts, explorer=None)
    assert not ents[0].get("wiki_url")


# 12. AI-T4-06: Planner guard blocks spurious onset mutation on valid accented Vietnamese word.
def test_ai_t406_planner_guards_spurious_accented_word_mutation() -> None:
    orig = "Lá non bưởi bị nâu đen và rụng chỉ còn trơ cọng đọt là do sâu gì?"
    corrupted = "Lá non bưởi bị nghiêng đen và rụng chỉ còn trơ cọng đọt là do sâu gì?"
    guarded = _protect_accented_vi_words(orig, corrupted)
    assert "nâu" in guarded
    assert "nghiêng" not in guarded


# 13. T4-01 / AI-T4-01: Multihop epistemic notes must never leak phantom banned-pesticide warnings.
def test_mh_epistemic_skips_legal_warning_notes() -> None:
    from wikicrop_kg.web.app import _select_mh_epistemic_lines

    notes = [
        "[Cảnh báo pháp lý: Fipronil là thuốc BVTV đã bị cấm/rút khỏi danh mục ở Việt Nam.]",
        "Không cho phép suy diễn kế thừa đặc tính từ cây cha sang giống con.",
        "Chuỗi suy luận dựa trên bằng chứng trực tiếp trong WikiCrop.",
    ]
    lines = _select_mh_epistemic_lines(notes, has_non_inheritance_chain=True)
    joined = " ".join(lines).lower()
    assert "fipronil" not in joined
    assert "cảnh báo pháp lý" not in joined
    assert "bằng chứng trực tiếp" in joined

    notes_only_banned = [
        "[Cảnh báo pháp lý: Fipronil là thuốc BVTV đã bị cấm sử dụng ở Việt Nam.]",
        "Hoạt chất này đã bị cấm theo quy định hiện hành.",
        "Đã bị loại khỏi danh mục thuốc BVTV được phép sử dụng.",
    ]
    assert _select_mh_epistemic_lines(notes_only_banned, has_non_inheritance_chain=True) == []


# 14. T3-04: Qualitative tolerance ("chịu mặn") enriches duration-filtered candidates from local_index.
def test_strict_numeric_matches_enriches_qualitative_salinity_from_local_index() -> None:
    duration_only_safe_facts = [
        {
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "giongcay:lua_om10252",
            "subject_name": "Lúa OM10252",
            "trait_name": "Thời gian sinh trưởng",
            "trait_family": "thoi_gian_sinh_truong",
            "raw_value": "90-95 ngày",
            "unit_raw": "ngày",
            "canonical_value_min": 90.0,
            "canonical_value_max": 95.0,
            "canonical_unit": "ngày",
        },
        {
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "giongcay:lua_om_sensitive",
            "subject_name": "Lúa OM Sensitive",
            "trait_name": "Thời gian sinh trưởng",
            "trait_family": "thoi_gian_sinh_truong",
            "raw_value": "90-95 ngày",
            "unit_raw": "ngày",
            "canonical_value_min": 90.0,
            "canonical_value_max": 95.0,
            "canonical_unit": "ngày",
        },
        {
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "giongcay:lua_om_rel",
            "subject_name": "Lúa OM Rel",
            "trait_name": "Thời gian sinh trưởng",
            "trait_family": "thoi_gian_sinh_truong",
            "raw_value": "90 ngày",
            "unit_raw": "ngày",
            "canonical_value_min": 90.0,
            "canonical_value_max": 90.0,
            "canonical_unit": "ngày",
        },
    ]

    class _FakeLocalIndex:
        def __init__(self) -> None:
            self.facts_by_subject = {
                "giongcay:lua_om10252": [
                    {
                        "fact_type": "QuanSatTinhTrang",
                        "subject_key": "giongcay:lua_om10252",
                        "subject_name": "Lúa OM10252",
                        "trait_name": "Khả năng chịu mặn",
                        "trait_family": "khang_sau_benh_stress",
                        "raw_value": "4 đến 6‰",
                        "unit_raw": "‰",
                    }
                ],
                "giongcay:lua_om_sensitive": [
                    {
                        "fact_type": "QuanSatTinhTrang",
                        "subject_key": "giongcay:lua_om_sensitive",
                        "subject_name": "Lúa OM Sensitive",
                        "trait_name": "Khả năng chịu mặn",
                        "trait_family": "khang_sau_benh_stress",
                        "raw_value": "kém",
                        "unit_raw": "",
                    }
                ],
            }
            self.rels_by_key = {
                "giongcay:lua_om_rel": [
                    {
                        "src_key": "giongcay:lua_om_rel",
                        "rel_type": "CHONG_CHIU",
                        "dst_name": "Mặn nhẹ",
                    }
                ]
            }

    summary, names = _collect_strict_numeric_matches(
        "Những giống lúa nào có thể chịu mặn và có thời gian sinh trưởng dưới 100 ngày?",
        duration_only_safe_facts,
        allowed_crop_keys={"caytrong:lua"},
        allowed_crop_names={"Lúa"},
        local_index=_FakeLocalIndex(),
    )
    assert "lúa om10252" in names
    assert "lúa om rel" in names
    assert "lúa om sensitive" not in names
    assert "4 đến 6‰" in summary
    assert "90-95 ngày" in summary


# 15. T1-08: Temperature unit deduplication ("22°C - 30°C" + "oC" must not become "22°C - 30°C oC").
def test_format_obs_val_deduplicates_temperature_oc_variant() -> None:
    from wikicrop_kg.web.answer_formatter import _format_obs_val

    assert _format_obs_val({"trait_name": "Nhiệt độ thích hợp", "raw_value": "22°C - 30°C", "unit_raw": "oC"}) == "22°C - 30°C"
    assert _format_obs_val({"trait_name": "Nhiệt độ thích hợp", "raw_value": "22 - 30", "unit_raw": "oC"}) == "22 - 30 °C"
    assert _format_obs_val({"trait_name": "Nhiệt độ thích hợp", "raw_value": "25 độ C", "unit_raw": "°C"}) == "25 độ C"


# 16. T1-04: resolve_entity_describing_pages skips incidental child-crop fallback for NhomCay.
def test_resolve_entity_describing_pages_skips_child_crop_for_nhomcay() -> None:
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    class _FakeLocalIdx:
        def __init__(self) -> None:
            self.entities = [
                {
                    "entity_key": "nhomcay:cay_an_qua_nhiet_doi",
                    "label": "NhomCay",
                    "ten": "Cây ăn quả nhiệt đới",
                },
                {
                    "entity_key": "saubenh:ray_chong_canh",
                    "label": "SauBenh",
                    "ten": "Rầy chổng cánh",
                },
            ]
            self.relationships = [
                {
                    "src_key": "nhomcay:cay_an_qua_nhiet_doi",
                    "rel_type": "MO_TA_TRONG",
                    "dst_key": "doc:4",
                    "page_id": 4,
                    "page_title": "Kỹ thuật trồng và chăm sóc bưởi",
                    "unit_id": "u:4:0009",
                },
                {
                    "src_key": "saubenh:ray_chong_canh",
                    "rel_type": "MO_TA_TRONG",
                    "dst_key": "doc:12",
                    "page_id": 12,
                    "page_title": "Cam Sành",
                    "unit_id": "u:12:0003",
                },
            ]
            self.facts = [
                {
                    "subject_key": "nhomcay:cay_an_qua_nhiet_doi",
                    "evidence": [{"unit_id": "u:4:0009", "page_id": 4, "page_title": "Kỹ thuật trồng và chăm sóc bưởi"}],
                }
            ]
            self.text_units = [
                {"unit_id": "u:4:0009", "page_id": 4, "page_title": "Kỹ thuật trồng và chăm sóc bưởi"},
                {"unit_id": "u:12:0003", "page_id": 12, "page_title": "Cam Sành"},
            ]
            self.documents = []
            self.pages = []

    exp = Neo4jExplorer(driver=None, local_index=_FakeLocalIdx())
    res = exp.resolve_entity_describing_pages(["nhomcay:cay_an_qua_nhiet_doi", "saubenh:ray_chong_canh"])
    assert "nhomcay:cay_an_qua_nhiet_doi" not in res
    assert res.get("saubenh:ray_chong_canh") == (12, "Cam Sành")


# 17. T2-05: Unanchored material/soil query ("Bón vôi CaO cho đất phèn") must prefer lexical vôi+phèn units.
def test_search_local_unanchored_material_soil_prefers_lexical_voi_phen(tmp_path) -> None:
    import json

    import numpy as np

    from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex

    (tmp_path / "manifest.json").write_text(json.dumps({"version": "test"}), encoding="utf-8")
    entities = [
        {"entity_key": "sanphamvattu:voi", "label": "SanPhamVatTu", "sub_label": "SanPhamVatTu", "ten": "vôi", "aliases": ["vôi bột"]},
        {"entity_key": "hoatchatduongchat:cao", "label": "HoatChatDuongChat", "sub_label": "HoatChatDuongChat", "ten": "CaO", "aliases": []},
        {"entity_key": "caytrong:mit", "label": "CayTrong", "sub_label": "CayTrong", "ten": "Mít", "aliases": []},
    ]
    facts = [
        {
            "fact_id": "tx:mit_voi",
            "fact_type": "HuongDanDacTri",
            "subject_key": "caytrong:mit",
            "subject_name": "Mít",
            "summary": "Xới xáo khu vực rễ bón vôi (CaO) để sát trùng nấm bệnh.",
            "materials": ["vôi", "CaO"],
            "concept_keys": ["sanphamvattu:voi", "hoatchatduongchat:cao"],
            "evidence": [{"unit_id": "u:83:0026", "page_id": 83, "page_title": "Mít"}],
        }
    ]
    units = [
        {
            "unit_id": "u:84:0015",
            "page_id": 84,
            "page_title": "Mít",
            "clean_text": "Kỹ thuật trồng mít và chuối xen canh giúp tăng thu nhập nhà vườn.",
        },
        {
            "unit_id": "u:83:0026",
            "page_id": 83,
            "page_title": "Mít",
            "clean_text": "Bệnh thối nhũn do nấm Rizoctonia solani gây hại: xới xáo khu vực rễ bón vôi (CaO) để sát trùng.",
        },
        {
            "unit_id": "u:63:0010",
            "page_id": 63,
            "page_title": "Cải tạo đất",
            "clean_text": "Trong trường hợp đất bị nhiễm phèn, có thể sử dụng vôi bột để khử phèn, rửa mặn trước khi gieo trồng.",
        },
        {
            "unit_id": "u:90:0001",
            "page_id": 90,
            "page_title": "Dừa",
            "clean_text": "Bón phân NPK định kỳ cho cây dừa giúp năng suất cao ổn định.",
        },
    ]
    (tmp_path / "entities.jsonl").write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entities), encoding="utf-8")
    (tmp_path / "facts.jsonl").write_text("\n".join(json.dumps(f, ensure_ascii=False) for f in facts), encoding="utf-8")
    (tmp_path / "relationships.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "communities.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "text_units.jsonl").write_text("\n".join(json.dumps(u, ensure_ascii=False) for u in units), encoding="utf-8")

    # Deliberately give distractors (Mít/Chuối, Mít root-rot, Dừa) higher cosine similarity than the real vôi+phèn unit!
    q_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    unit_embs = np.array(
        [
            [0.98, 0.2, 0.0, 0.0],   # u:84:0015 distractor (highest cosine!)
            [0.96, 0.28, 0.0, 0.0],  # u:83:0026 HuongDanDacTri distractor (has vôi+CaO but no phèn!)
            [0.60, 0.8, 0.0, 0.0],   # u:63:0010 real vôi+phèn (lower cosine!)
            [0.95, 0.31, 0.0, 0.0],  # u:90:0001 distractor (high cosine, contains lowercase "cao")
        ],
        dtype=np.float32,
    )
    comm_embs = np.zeros((0, 4), dtype=np.float32)
    np.savez(tmp_path / "embeddings.npz", unit_embeddings=unit_embs, community_embeddings=comm_embs)

    idx = LocalGraphRAGIndex(tmp_path)
    out = idx.search_local("Bón vôi CaO cho đất phèn có tác dụng gì?", q_vec, top_k_units=3, top_k_entities=5)
    got_ids = [u["unit_id"] for u in out.get("text_units", [])]
    assert got_ids, "Expected at least one grounded vôi+phèn unit"
    assert got_ids[0] == "u:63:0010"
    assert "u:84:0015" not in got_ids
    assert "u:90:0001" not in got_ids


# 18. v7.12.1: Canonical soil_amendment.py helpers (intent, strict chemical guard, material role classification).
def test_soil_amendment_module_intent_role_and_strict_chem() -> None:
    from wikicrop_kg.graph.soil_amendment import (
        classify_material_role,
        has_soil_amendment_intent,
        is_soil_amendment_query,
        matches_strict_chemical_entity,
    )

    assert has_soil_amendment_intent("Bón vôi CaO cho đất phèn có tác dụng gì?") is True
    assert has_soil_amendment_intent("Bón vôi xám dolomite cho đất nhiễm phèn mặn có tác dụng gì?") is True
    assert has_soil_amendment_intent("Phân hữu cơ giúp cải tạo đất như thế nào?") is True
    assert has_soil_amendment_intent("Phun vôi để sát trùng nấm bệnh trên cây mít như thế nào?") is False
    assert has_soil_amendment_intent("Những giống lúa nào chịu phèn mặn tốt?") is False
    assert has_soil_amendment_intent("Độ mặn tối đa mà giống lúa chịu mặn có thể chịu được là bao nhiêu?") is False

    assert is_soil_amendment_query("Bón vôi CaO cho đất phèn có tác dụng gì?", has_crop_anchor=False, has_pest_anchor=False) is True
    assert is_soil_amendment_query("Bón vôi CaO cho đất phèn trên cây dừa có tác dụng gì?", has_crop_anchor=True, has_pest_anchor=False) is False

    assert matches_strict_chemical_entity("hoatchatduongchat:cao", "chiều cao cây đạt 110 cm") is False
    assert matches_strict_chemical_entity("hoatchatduongchat:cao", "bón vôi (CaO) để cải tạo đất") is True
    assert matches_strict_chemical_entity("hoatchatduongchat:cao", "dùng vôi bột khử phèn") is True
    assert matches_strict_chemical_entity("sanphamvattu:voi", "chiều cao cây đạt 110 cm") is True

    assert classify_material_role("sanphamvattu:voi", "vôi") == "cai_tao_dat"
    assert classify_material_role("sanphamvattu:dolomite", "Dolomite") == "cai_tao_dat"
    assert classify_material_role("hoatchatduongchat:cao", "CaO") == "cai_tao_dat"
    assert classify_material_role("sanphamvattu:phan_huu_co", "phân hữu cơ") == "cai_tao_dat"
    assert classify_material_role("sanphamvattu:phan_lan", "Phân lân") == "phan_bon"
    assert classify_material_role("sanphamvattu:npk_16_16_8", "NPK 16-16-8") == "phan_bon"
    assert classify_material_role("sanphamvattu:beam_75wp", "Beam 75WP") == "thuoc_bvtv"
    assert classify_material_role("hoatchatduongchat:carbofuran", "Carbofuran", regulatory_status="banned_or_withdrawn_vn") == "hoat_chat_cam_vn"
    assert classify_material_role("sanphamvattu:kien_vang", "Kiến vàng", existing_vai_tro="thiên địch") == "thiên địch"


# 19. v7.12.1: Sentence-level soil amendment synthesis ranks exact soil effect first and drops adjacent fruit-drop bullets.
def test_build_soil_amendment_answer_filters_adjacent_bullets_and_ranks_phen_first() -> None:
    from wikicrop_kg.graph.soil_amendment import build_soil_amendment_answer

    ents = [
        {"entity_key": "hoatchatduongchat:cao", "label": "HoatChatDuongChat", "ten": "CaO", "exact_match": True},
        {"entity_key": "sanphamvattu:voi", "label": "SanPhamVatTu", "ten": "vôi", "exact_match": True},
    ]
    units = [
        {
            "unit_id": "u:31:0037",
            "page_id": 31,
            "page_title": "Kỹ thuật trồng và chăm sóc dừa",
            "clean_text": (
                "* Rụng do mất cân bằng dinh dưỡng: Đất thiếu dinh dưỡng nhất là ka-li hoặc bón quá nhiều phân đạm cũng làm trái bị rụng.\n"
                "* Đất bị nhiễm phèn, mặn nên bón bổ sung vôi xám dolomite, phân hữu cơ hoai."
            ),
        },
        {
            "unit_id": "u:63:0010",
            "page_id": 63,
            "page_title": "Kỹ thuật trồng và chăm sóc lúa",
            "clean_text": "Trong trường hợp đất bị nhiễm phèn, mặn hoặc có nhiều mầm bệnh, bà con cần xử lý đất trước khi gieo trồng. Có thể sử dụng vôi bột để khử phèn, rửa mặn hoặc sử dụng các loại thuốc trừ sâu, bệnh để tiêu diệt mầm bệnh.",
        },
        {
            "unit_id": "u:11:0009",
            "page_id": 11,
            "page_title": "Kỹ thuật trồng và chăm sóc chuối",
            "clean_text": (
                "Lần 1: Sau trồng 1,5-2 tháng, bón 500 g NPK/gốc, có thể rắc thêm vôi bột nếu đất chua.\n"
                "Lần 2: Sau trồng khoảng 5 tháng, tức là 1 tháng trước khi cây trổ buồng."
            ),
        },
        {
            "unit_id": "u:31:0004",
            "page_id": 31,
            "page_title": "Kỹ thuật trồng và chăm sóc dừa",
            "clean_text": "Loại đất: Đất nhiễm phèn\nCám vỏ dừa: 15-20\nVôi bột: 0,5-1,0",
        },
    ]
    res = build_soil_amendment_answer(
        "Bón vôi CaO cho đất phèn có tác dụng gì?",
        entities=ents,
        facts=[],
        text_units=units,
    )
    assert res is not None
    paras = res["summary_paragraphs"]
    joined = " ".join(paras)
    assert "khử phèn" in joined.lower()
    assert "mất cân bằng dinh dưỡng" not in joined.lower()
    assert "trổ buồng" not in joined.lower()
    assert "cám vỏ dừa" not in joined.lower()
    assert res["source_units"][0]["unit_id"] == "u:63:0010"


# 20. v7.12.1: Salinity unit conversion (dS/m -> ‰) and local/Neo4j parity extrema formatting.
def test_global_analytics_salinity_dsm_conversion_and_parity_formatting() -> None:
    from wikicrop_kg.graph.global_analytics import _format_extrema_count_and_unit

    assert _normalize_extrema_metric_value(10.0, "dS/m", "do_man") == (6.4, "‰")
    assert _normalize_extrema_metric_value(8.0, "‰", "do_man") == (8.0, "‰")
    assert _format_extrema_count_and_unit(180.0, "ngày", "từ 5 đến 6 tháng") == (180, "ngày — gốc: từ 5 đến 6 tháng")
    assert _format_extrema_count_and_unit(10.0, "‰", "10 ‰") == (10, "‰")
    assert _format_extrema_count_and_unit(6.4, "‰", "10 dS/m") == (6.4, "‰ — gốc: 10 dS/m")

    class _FakeIdx:
        def __init__(self) -> None:
            self.entities = [
                {"entity_key": "caytrong:lua", "label": "CayTrong", "sub_label": "CayTrong", "ten": "Lúa"},
                {"entity_key": "giongcay:lua_om4900", "label": "GiongCay", "sub_label": "GiongCay", "ten": "Lúa OM4900"},
                {"entity_key": "giongcay:lua_om5629", "label": "GiongCay", "sub_label": "GiongCay", "ten": "Lúa OM5629"},
            ]
            self.relationships = [
                {"src_key": "caytrong:lua", "rel_type": "BAO_GOM", "dst_key": "giongcay:lua_om4900"},
                {"src_key": "caytrong:lua", "rel_type": "BAO_GOM", "dst_key": "giongcay:lua_om5629"},
            ]
            self.facts = [
                {
                    "fact_type": "QuanSatTinhTrang",
                    "subject_key": "giongcay:lua_om4900",
                    "subject_name": "Lúa OM4900",
                    "trait_name": "Khả năng chịu mặn",
                    "trait_family": "khang_sau_benh_stress",
                    "raw_value": "10",
                    "unit_raw": "dS/m",
                    "canonical_value_min": 10.0,
                    "canonical_value_max": 10.0,
                    "canonical_unit": "dS/m",
                    "evidence": [{"unit_id": "u:62:0001", "page_title": "Lúa", "quote": "10 dS/m"}],
                },
                {
                    "fact_type": "QuanSatTinhTrang",
                    "subject_key": "giongcay:lua_om5629",
                    "subject_name": "Lúa OM5629",
                    "trait_name": "Khả năng chịu mặn",
                    "trait_family": "khang_sau_benh_stress",
                    "raw_value": "từ 6 đến 8",
                    "unit_raw": "‰",
                    "canonical_value_min": 6.0,
                    "canonical_value_max": 8.0,
                    "canonical_unit": "‰",
                    "evidence": [{"unit_id": "u:62:0002", "page_title": "Lúa", "quote": "6 đến 8‰"}],
                },
            ]

    q = "Độ mặn tối đa mà giống lúa chịu mặn có thể chịu được là bao nhiêu?"
    fake_idx = _FakeIdx()
    intent = classify_global_analytical_intent(q, entities=[fake_idx.entities[0]])
    res = execute_global_analytics_local(fake_idx, intent, q)
    assert res is not None
    assert res["ranked_items"][0]["ten"] == "Lúa OM5629"
    assert res["ranked_items"][0]["count"] == 8
    assert res["ranked_items"][1]["ten"] == "Lúa OM4900"
    assert res["ranked_items"][1]["count"] == 6.4
    p0 = res["summary_paragraphs"][0]
    assert "((" not in p0 and "))" not in p0
    assert "6.4 ‰ — gốc: 10 dS/m" in p0


# 21. v7.12.1: "nhóm cây trồng" must NOT trigger cultivar/cultivation "trồng" guard on taxonomy comparison.
def test_t307_dua_dua_cay_trong_noun_stays_taxonomy_only() -> None:
    q = "So sánh cây Dừa và cây Dứa về họ thực vật và nhóm cây trồng"
    ents = [
        {"entity_key": "caytrong:dua", "label": "CayTrong", "ten": "Dừa", "exact_match": True},
        {"entity_key": "caytrong:khom", "label": "CayTrong", "ten": "Dứa", "exact_match": True},
    ]
    facts = [
        {
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "caytrong:dua",
            "subject_name": "Dừa",
            "trait_name": "Giá bán",
            "raw_value": "40-50%",
        },
        {
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "caytrong:khom",
            "subject_name": "Dứa",
            "trait_name": "Chiều cao",
            "raw_value": "1-1,2 m",
        },
    ]
    tax = [
        {"entity_key": "caytrong:dua", "subject_name": "Dừa", "taxa": [{"ten": "Arecaceae", "rank": "ho"}], "crop_groups": ["Cây ăn quả nhiệt đới"]},
        {"entity_key": "caytrong:khom", "subject_name": "Dứa", "taxa": [{"ten": "Bromeliaceae", "rank": "ho"}], "crop_groups": ["Cây ăn quả nhiệt đới"]},
    ]
    out = format_web_answer(
        q,
        "",
        mode_used="local",
        refused=False,
        entities=ents,
        facts=facts,
        relationships=[],
        text_units=[],
        taxonomy=tax,
    )
    assert out.get("taxonomy_only") is True
    joined = " ".join(out["summary_paragraphs"])
    assert "Arecaceae" in joined
    assert "Bromeliaceae" in joined
    assert "40-50%" not in joined
    assert "1-1,2 m" not in joined


# 22. v7.12.1: Rebuilt local v60 index has merged Canxi oxit (CaO) and populated structured vai_tro.
def test_rebuilt_v60_index_merged_cao_and_populated_vai_tro() -> None:
    import json
    from pathlib import Path

    ent_path = Path("data/graphrag_index_v60/entities.jsonl")
    if not ent_path.is_file():
        pytest.skip("data/graphrag_index_v60/entities.jsonl not present")
    by_key = {}
    empty_roles = 0
    for line in ent_path.open(encoding="utf-8"):
        e = json.loads(line)
        ek = str(e.get("entity_key") or "")
        by_key[ek] = e
        if e.get("label") in {"SanPhamVatTu", "HoatChatDuongChat"} and not str(e.get("vai_tro") or "").strip():
            empty_roles += 1
    assert "hoatchatduongchat:canxi_oxit_cao" not in by_key
    assert "hoatchatduongchat:cao" in by_key
    assert by_key["hoatchatduongchat:cao"]["vai_tro"] == "cai_tao_dat"
    assert any("canxi oxit" in str(a).lower() for a in (by_key["hoatchatduongchat:cao"].get("aliases") or []))
    assert by_key["sanphamvattu:voi"]["vai_tro"] == "cai_tao_dat"
    assert by_key["sanphamvattu:dolomite"]["vai_tro"] == "cai_tao_dat"
    assert by_key["sanphamvattu:phan_huu_co"]["vai_tro"] == "cai_tao_dat"
    assert empty_roles == 0


# 23. v7.12.1: Soil amendment skips pipe-delimited raw table rows and ranks exact dolomite match first.
def test_build_soil_amendment_skips_pipe_rows_and_prioritizes_dolomite() -> None:
    from wikicrop_kg.graph.soil_amendment import build_soil_amendment_answer

    ents_dol = [
        {"entity_key": "sanphamvattu:voi_xam_dolomite", "label": "SanPhamVatTu", "ten": "Vôi xám dolomite", "exact_match": True},
    ]
    units_dol = [
        {
            "unit_id": "u:63:0010",
            "page_id": 63,
            "page_title": "Lúa OM5451",
            "clean_text": "Có thể sử dụng vôi bột để khử phèn, rửa mặn hoặc sử dụng các loại thuốc trừ sâu, bệnh để tiêu diệt mầm bệnh.",
        },
        {
            "unit_id": "u:31:0037",
            "page_id": 31,
            "page_title": "Kỹ thuật trồng và chăm sóc dừa",
            "clean_text": "Đất bị nhiễm phèn, mặn nên bón bổ sung vôi xám dolomite, phân hữu cơ hoai.",
        },
    ]
    res_dol = build_soil_amendment_answer(
        "Bón vôi xám dolomite cho đất nhiễm phèn mặn có tác dụng gì?",
        entities=ents_dol,
        facts=[],
        text_units=units_dol,
    )
    assert res_dol is not None
    assert "dolomite" in res_dol["summary_paragraphs"][0].lower()
    assert res_dol["source_units"][0]["unit_id"] == "u:31:0037"

    ents_lan = [
        {"entity_key": "sanphamvattu:phan_lan", "label": "SanPhamVatTu", "ten": "Phân lân", "exact_match": True},
    ]
    units_lan = [
        {
            "unit_id": "u:31:0008",
            "page_id": 31,
            "page_title": "Kỹ thuật trồng và chăm sóc dừa",
            "clean_text": "loại đất: Đất nhiễm phèn | Urê (gram/cây): 100 | Lân nung chảy (gram/cây): 500 | Clorua kali (gram/cây): 150.",
        },
        {
            "unit_id": "u:338:0003",
            "page_id": 338,
            "page_title": "Cam Sành",
            "clean_text": "Trước khi trồng cần bón lót khoảng 20-30 kg phân chuồng hoai mục kết hợp với 1 kg phân lân, 0,5 kg vôi để cải tạo đất.",
        },
    ]
    res_lan = build_soil_amendment_answer(
        "Bón phân lân cho đất phèn có tác dụng gì?",
        entities=ents_lan,
        facts=[],
        text_units=units_lan,
    )
    assert res_lan is not None
    joined_lan = " ".join(res_lan["summary_paragraphs"])
    assert "|" not in joined_lan
    assert "cải tạo đất" in joined_lan.lower()
