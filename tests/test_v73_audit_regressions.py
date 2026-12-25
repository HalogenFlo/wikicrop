"""Regression tests for the 7 real bugs caught by the 127-query v7.3 audit."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
from wikicrop_kg.web.app import _check_out_of_scope_query, create_app


def test_ood_human_medicine_and_sports_messages() -> None:
    # When dense router classifies human_medicine / sports_entertainment, _check_out_of_scope_query returns safe refusal
    from unittest.mock import patch

    with patch("wikicrop_kg.web.app.classify_out_of_scope_semantic", return_value="human_medicine"):
        msg = _check_out_of_scope_query("Uống thuốc paracetamol điều trị sốt xuất huyết thế nào?")
        assert msg is not None
        assert "y tế" in msg.lower() or "thuốc" in msg.lower()

    with patch("wikicrop_kg.web.app.classify_out_of_scope_semantic", return_value="sports_entertainment"):
        msg = _check_out_of_scope_query("Đội tuyển Việt Nam đá bóng lúc mấy giờ tối nay?")
        assert msg is not None
        assert "thể thao" in msg.lower() or "giải trí" in msg.lower()


def test_ood_config_has_human_medicine_and_sports_entertainment() -> None:
    from wikicrop_kg.graph.semantic_router import load_router_config

    ood = load_router_config().get("ood_domains") or {}
    assert "human_medicine" in ood and len(ood["human_medicine"]) >= 6
    assert "sports_entertainment" in ood and len(ood["sports_entertainment"]) >= 6


def test_unmatched_cultivar_code_never_falls_back_to_parent_mention_only() -> None:
    from wikicrop_kg.graph.graphrag_query import _has_unmatched_cultivar_code

    san_only = [{"entity_key": "caytrong:san", "label": "CayTrong", "ten": "Sắn", "cach_goi": [], "exact_match": True}]
    assert _has_unmatched_cultivar_code("Năng suất giống sắn KM94 là bao nhiêu?", san_only) is True
    assert _has_unmatched_cultivar_code("Thông số năng suất giống lúa ST99?", [{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"}]) is True
    # Valid matched variety codes MUST return False
    st25 = [{"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": ["ST25"]}]
    assert _has_unmatched_cultivar_code("Năng suất lúa ST25 là bao nhiêu?", st25) is False
    # Đ <-> D folded match on alphanumeric cultivar code MUST return False
    dt2008 = [{"entity_key": "giongcay:dau_tuong_dt2008", "label": "GiongCay", "ten": "Đậu tương DT2008", "cach_goi": ["DT2008"]}]
    assert _has_unmatched_cultivar_code("Năng suất giống đậu tương ĐT2008 là bao nhiêu?", dt2008) is False
    # Formulation/fertilizer/unit codes MUST return False
    assert _has_unmatched_cultivar_code("Dùng Karate 2.5EC hoặc Actara 25WG phun 100g cho lúa?", [{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"}]) is False
    assert _has_unmatched_cultivar_code("Bón phân NPK 16-16-8 cho giống lai F1?", [{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"}]) is False

    # ResponseStatus MUST be NOT_FOUND even when parent CayTrong is mention_only
    retrieved = {
        "entities": [
            {
                "entity_key": "caytrong:san",
                "label": "CayTrong",
                "ten": "Sắn",
                "exact_match": True,
                "coverage_status": "mention_only",
                "has_dedicated_page": False,
                "fact_count": 0,
            }
        ],
        "facts": [],
        "relationships": [],
        "text_units": [],
    }
    st = WikiCropGraphRAG._classify_response_status(
        retrieved,
        "Năng suất giống sắn KM94 là bao nhiêu?",
        is_grounded=False,
        refused=True,
    )
    assert st == "not_found"


def test_surface_match_folds_d_stroke_for_alphanumeric_cultivar_codes_only() -> None:
    from wikicrop_kg.web.app import _surface_match_in_query

    dt2008 = {
        "entity_key": "giongcay:dau_tuong_dt2008",
        "label": "GiongCay",
        "ten": "Đậu tương DT2008",
        "cach_goi": ["DT2008"],
    }
    out = _surface_match_in_query(
        "Năng suất giống đậu tương ĐT2008 là bao nhiêu?",
        "năng suất giống đậu tương đt2008 là bao nhiêu?",
        "năng suất giống đậu tương đt2008 là bao nhiêu?",
        dt2008,
    )
    assert out != ""

    # Pure alpha minimal pair MUST NOT cross-match Đ <-> D
    dau = {"entity_key": "caytrong:dau", "label": "CayTrong", "ten": "Đậu", "cach_goi": []}
    assert _surface_match_in_query("quả dâu tây", "quả dâu tây", "quả dâu tây", dau) == ""


def test_location_inverse_does_not_hijack_non_agronomic_or_crop_cultivation_query() -> None:
    # 1. Non-agronomic query matching only DiaDanh:viet_nam MUST stay NOT_FOUND when engine refused
    class _RefuseEngine:
        def answer(self, query: str, **_kw: Any) -> dict[str, Any]:
            del query
            return {"mode_used": "hybrid", "answer": "", "refused": True, "response_status": "not_found", "context": {}}

    class _FakeExp:
        driver = None
        database = "mock"

        def health_and_stats(self) -> dict[str, Any]:
            return {"neo4j_connected": True}

        def find_query_entities(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
            del query, limit
            return [{"entity_key": "diadanh:viet_nam", "label": "DiaDanh", "ten": "Việt Nam", "cach_goi": []}]

        def get_location_member_plants(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {"locations": [{"location_key": "diadanh:viet_nam", "location_name": "Việt Nam"}], "origin_plants": [{"entity_key": "caytrong:lua", "ten": "Lúa"}]}

        def get_taxonomy_for_entities(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def find_inverse_concept_entities(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def enrich_source_excerpts(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

    app = create_app(engine=_RefuseEngine(), explorer=_FakeExp())
    with TestClient(app) as client:
        r = client.post("/api/ask", json={"query": "Đội tuyển Việt Nam đá bóng lúc mấy giờ tối nay?", "use_local_ai": False})
    assert r.status_code == 200
    body = r.json()
    assert body["refused"] is True
    assert body["status"] in {"out_of_domain", "not_found"}


def test_cultivation_query_with_crop_and_location_keeps_crop_focus() -> None:
    from wikicrop_kg.web.app import _should_run_location_inverse

    assert _should_run_location_inverse(
        "Cách làm đất và lên liếp trồng chôm chôm ở ĐBSCL?",
        crop_only_keys=["caytrong:chom_chom"],
        q_intents={"season_cultivation"},
    ) is False
    assert _should_run_location_inverse(
        "Những cây trồng nào thích nghi tại Tây Nguyên?",
        crop_only_keys=[],
        q_intents={"ecology_adaptation"},
    ) is True
    assert _should_run_location_inverse(
        "Giống lúa nào trồng phổ biến ở ĐBSCL?",
        crop_only_keys=["caytrong:lua"],
        q_intents={"variety_list"},
    ) is True


def test_nutrition_query_on_crop_does_not_trigger_variety_catalog() -> None:
    from wikicrop_kg.web.app import _asks_specific_crop_attr

    assert _asks_specific_crop_attr("Hàm lượng dinh dưỡng của chuối gồm những gì?", {"composition_metrics"}) is True
    assert _asks_specific_crop_attr("Chuối có những vitamin và protein nào?", set()) is True
    assert _asks_specific_crop_attr("So sánh chất lượng các giống lúa?", {"comparison", "quality_trait"}) is False


def test_variety_resistance_level_query_not_overridden_by_pest_transmission() -> None:
    var_ent = {
        "entity_key": "giongcay:lua_om10041",
        "label": "GiongCay",
        "ten": "Lúa OM10041",
        "cach_goi": ["OM10041"],
        "exact_match": True,
        "coverage_status": "full",
        "has_dedicated_page": True,
        "fact_count": 5,
    }
    pest_ent = {
        "entity_key": "saubenh:benh_dao_on",
        "label": "SauBenh",
        "ten": "Bệnh đạo ôn",
        "cach_goi": ["đạo ôn"],
        "exact_match": True,
        "coverage_status": "full",
        "has_dedicated_page": True,
        "fact_count": 10,
    }
    obs_fact = {
        "fact_id": "obs:blk:299:000:13",
        "fact_type": "QuanSatTinhTrang",
        "subject_key": "giongcay:lua_om10041",
        "subject_name": "Lúa OM10041",
        "trait_name": "Phản ứng với bệnh đạo ôn",
        "value_text": "cấp 2-5",
        "summary": "Lúa OM10041 phản ứng với bệnh đạo ôn cấp 2-5.",
        "quote": "Phản ứng với bệnh đạo ôn cấp 2–5",
        "unit_id": "u:299:0000",
        "page_id": 299,
    }
    tx_called = {"count": 0}

    class _FakeEngine:
        def answer(self, query: str, **_kw: Any) -> dict[str, Any]:
            del query
            return {
                "mode_used": "hybrid",
                "answer": "Lúa OM10041 phản ứng với bệnh đạo ôn cấp 2–5.",
                "citations": [],
                "communities_used": [],
                "entities_used": ["Lúa OM10041", "Bệnh đạo ôn"],
                "refused": False,
                "response_status": "answered",
                "context": {
                    "mode_used": "hybrid",
                    "entities": [var_ent, pest_ent],
                    "facts": [obs_fact],
                    "relationships": [],
                    "text_units": [],
                    "communities": [],
                },
            }

    class _FakeExp:
        driver = None
        database = "mock"

        def health_and_stats(self) -> dict[str, Any]:
            return {"neo4j_connected": True}

        def find_query_entities(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
            del query, limit
            return [var_ent, pest_ent]

        def get_facts_for_entities(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return [obs_fact]

        def get_direct_relationships(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_taxonomy_for_entities(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_pest_transmission_info(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            tx_called["count"] += 1
            return {
                "vectors_of": {},
                "transmitted_by": {},
                "causes_of": {"saubenh:benh_dao_on": ["Magnaporthe grisea"]},
            }

        def enrich_source_excerpts(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

    app = create_app(engine=_FakeEngine(), explorer=_FakeExp())
    with TestClient(app) as client:
        r = client.post("/api/ask", json={"query": "Lúa OM10041 phản ứng với bệnh đạo ôn ở cấp mấy?", "use_local_ai": False})
    assert r.status_code == 200
    body = r.json()
    assert body["refused"] is False
    assert tx_called["count"] == 0
    assert "magnaporthe" not in body["answer"].lower()
    assert "2" in body["answer"] and "5" in body["answer"]


def test_unmatched_lowercase_crop_phrase_fails_closed_without_real_entity() -> None:
    retrieved = {
        "entities": [
            {"entity_key": "sanphamvattu:phan_bon", "label": "SanPhamVatTu", "ten": "phân bón", "exact_match": False, "match_score": 4.9}
        ],
        "facts": [
            {"fact_id": "step:1", "subject_key": "caytrong:dua", "subject_name": "Dừa", "summary": "trồng dừa 30 ngày thì bón phân urê"}
        ],
        "relationships": [],
        "text_units": [
            {"unit_id": "u:1", "page_title": "Dừa", "clean_text": "kỹ thuật trồng dừa bón phân"}
        ],
    }
    assert WikiCropGraphRAG._has_grounding_evidence(
        retrieved,
        "Kỹ thuật trồng và bón phân cho cây cà phê vối?",
    ) is False


def test_fold_code_tokens_d_stroke_keeps_dt2008_in_scope_and_ignores_alpha() -> None:
    from wikicrop_kg.graph.graphrag_index import fold_code_tokens_d_stroke

    assert fold_code_tokens_d_stroke("năng suất đậu tương đt2008") == "năng suất đậu tương dt2008"
    assert fold_code_tokens_d_stroke("cây đậu xanh và dâu tây") == "cây đậu xanh và dâu tây"

    retrieved = {
        "entities": [
            {"entity_key": "giongcay:dau_tuong_dt2008", "label": "GiongCay", "ten": "Đậu tương DT2008", "cach_goi": ["DT2008"], "exact_match": True},
        ],
        "facts": [
            {"fact_id": "obs:1", "subject_key": "giongcay:dau_tuong_dt2008", "subject_name": "Đậu tương DT2008", "trait_name": "Năng suất", "summary": "Năng suất đạt 2,5-3,0 tấn/ha."}
        ],
        "relationships": [],
        "text_units": [],
    }
    assert WikiCropGraphRAG._has_grounding_evidence(retrieved, "Năng suất giống đậu tương ĐT2008 là bao nhiêu?") is True


def test_disjunctive_plant_query_grounds_existing_branch_only() -> None:
    dieu_retrieved = {
        "entities": [
            {"entity_key": "caytrong:dieu", "label": "CayTrong", "ten": "Điều", "cach_goi": [], "exact_match": True},
        ],
        "facts": [
            {"fact_id": "obs:dieu:1", "subject_key": "caytrong:dieu", "subject_name": "Điều", "summary": "Cây Điều trồng phổ biến."}
        ],
        "relationships": [],
        "text_units": [{"unit_id": "u:dieu:1", "page_title": "Điều", "clean_text": "Cây Điều có trong WikiCrop."}],
    }
    assert WikiCropGraphRAG._has_grounding_evidence(
        dieu_retrieved,
        "Cây cà phê hoặc điều có trong WikiCrop không?",
    ) is True

    # Neither crop exists -> must remain ungrounded
    empty_retrieved = {
        "entities": [],
        "facts": [],
        "relationships": [],
        "text_units": [],
    }
    assert WikiCropGraphRAG._has_grounding_evidence(
        empty_retrieved,
        "Cây cà phê hoặc cây mắc ca có trong WikiCrop không?",
    ) is False

    # Pure non-KG crop query without disjunctive exact match -> must remain ungrounded
    non_kg_retrieved = {
        "entities": [
            {"entity_key": "sanphamvattu:phan_bon", "label": "SanPhamVatTu", "ten": "phân bón", "exact_match": False, "match_score": 4.9}
        ],
        "facts": [
            {"fact_id": "step:1", "subject_key": "caytrong:dua", "subject_name": "Dừa", "summary": "trồng dừa bón phân urê"}
        ],
        "relationships": [],
        "text_units": [{"unit_id": "u:1", "page_title": "Dừa", "clean_text": "kỹ thuật trồng dừa bón phân"}],
    }
    assert WikiCropGraphRAG._has_grounding_evidence(
        non_kg_retrieved,
        "Kỹ thuật trồng và bón phân cho cây cà phê vối?",
    ) is False


def test_global_analytics_group_hint_and_variety_rank_matching() -> None:
    from wikicrop_kg.graph.global_analytics import classify_global_analytical_intent

    g_fruit = classify_global_analytical_intent("Các sâu bệnh hại thường gặp nhất trên nhóm cây ăn quả nhiệt đới?")
    assert g_fruit.kind == "pest_disease_ranking"
    assert g_fruit.crop_group_hint == "nhomcay:cay_an_qua_nhiet_doi"

    g_var = classify_global_analytical_intent("Loài cây trồng nào có nhiều giống được ghi nhận nhất trong WikiCrop?")
    assert g_var.kind == "crop_variety_ranking"


def test_neo4j_explorer_stage_query_uses_stage_name_property() -> None:
    from pathlib import Path

    src = Path("src/wikicrop_kg/web/neo4j_explorer.py").read_text(encoding="utf-8")
    assert "coalesce(f.stage, '')" not in src
    assert "coalesce(f.stage_name, '')" in src


def test_mushroom_cultivation_ood_message_not_cooking() -> None:
    from unittest.mock import patch

    with patch("wikicrop_kg.web.app.classify_out_of_scope_semantic", return_value="mushroom_cultivation"):
        msg = _check_out_of_scope_query("Cách làm phôi nấm rơm và nấm linh chi trong nhà kín?")
        assert msg is not None
        assert "nấm ăn" in msg.lower() and "nấu ăn" not in msg.lower()

    from wikicrop_kg.graph.semantic_router import load_router_config

    ood = load_router_config().get("ood_domains") or {}
    assert "mushroom_cultivation" in ood and len(ood["mushroom_cultivation"]) >= 6
