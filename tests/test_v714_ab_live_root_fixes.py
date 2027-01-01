"""Regression tests for all 7 root causes uncovered in the v7.14 live 16-query A/B test."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Self
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
from wikicrop_kg.local_ai.planner import LocalQueryPlanner, _protect_scientific_and_accented_tokens
from wikicrop_kg.verify.pesticide_safety_gate import (
    detect_banned_bvtv_materials,
    format_banned_bvtv_warning,
    format_bvtv_legality_lead,
)
from wikicrop_kg.web.answer_formatter import _format_location_overview
from wikicrop_kg.web.app import _check_biological_premise_incompatibility, create_app
from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

# ---------------------------------------------------------------------------
# Helpers for fake Neo4j session
# ---------------------------------------------------------------------------


class _FakeResult:
    def __init__(self, rows: list[dict]) -> None:
        self._rows = rows

    def data(self) -> list[dict]:
        return list(self._rows)


class _FakeSession:
    def __init__(self, entities_by_term: dict[str, dict] | None = None, all_entities: list[dict] | None = None) -> None:
        self.entities_by_term = entities_by_term or {}
        self.all_entities = all_entities or []
        self.calls: list[tuple[str, dict]] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def run(self, query: str, **params: object) -> _FakeResult:
        self.calls.append((query, dict(params)))
        q_low = query.lower()
        if "toLower(coalesce(n.ten" in query and "in $terms" in q_low:
            terms = {str(t).lower() for t in (params.get("terms") or [])}
            rows = []
            for ent in self.all_entities:
                surfs = [str(ent.get("ten_chinh") or ent.get("ten") or "").lower()] + [
                    str(a).lower() for a in (ent.get("cach_goi") or [])
                ]
                if any(s in terms for s in surfs):
                    rows.append(dict(ent))
            return _FakeResult(rows)
        if "query_find_crop_by_any_name" in q_low or "fulltext" in q_low:
            st = str(params.get("search_text") or "").lower()
            rows = []
            seen = set()
            for k, ent in self.entities_by_term.items():
                if k in st and ent["entity_key"] not in seen:
                    seen.add(ent["entity_key"])
                    rows.append(dict(ent))
            return _FakeResult(rows)
        return _FakeResult([])


class _FakeDriver:
    def __init__(self, sess: _FakeSession) -> None:
        self._sess = sess

    def session(self, database: str | None = None) -> _FakeSession:
        return self._sess


# ---------------------------------------------------------------------------
# RC-1: Neo4j pure retrieval entity linking & scoping parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "so sanh nang suat va thoi gian sinh truong cua lua om 18, st-25 va lua dai thm 8",
        "So sánh năng suất và thời gian sinh trưởng của Lúa OM 18, ST-25 và Lúa Đài Thơm 8?",
    ],
)
def test_rc1_neo4j_retrieve_preserves_all_prelinked_varieties(query: str) -> None:
    lua_crop = {
        "entity_key": "caytrong:lua",
        "nhan": ["ThucTheCayTrong", "CayTrong"],
        "label": "CayTrong",
        "ten_chinh": "Lúa",
        "ten": "Lúa",
        "cach_goi": [],
        "match_score": 4.0,
        "coverage_status": "full",
        "has_dedicated_page": True,
        "fact_count": 50,
    }
    prelinked = [
        {
            "entity_key": "giongcay:lua_om18",
            "label": "GiongCay",
            "ten": "Lúa OM18",
            "cach_goi": ["OM18"],
            "score": 9.0,
        },
        {
            "entity_key": "giongcay:lua_st25",
            "label": "GiongCay",
            "ten": "Lúa ST25",
            "cach_goi": ["ST25"],
            "score": 9.0,
        },
        {
            "entity_key": "giongcay:lua_dai_thom_8",
            "label": "GiongCay",
            "ten": "Lúa Đài Thơm 8",
            "cach_goi": ["Đài Thơm 8"],
            "score": 8.5,
        },
    ]
    sess = _FakeSession(
        entities_by_term={"lua": lua_crop, "lúa": lua_crop},
        all_entities=[lua_crop],
    )
    rag = WikiCropGraphRAG(
        local_index=None,
        neo4j_driver=_FakeDriver(sess),
        neo4j_database="neo4j",
        embed_query_fn=lambda _q: [0.0] * 384,
        min_cosine=0.80,
    )
    res = rag.retrieve(query, mode="local", top_k=6, prelinked_entities=prelinked)
    got_keys = {e.get("entity_key") for e in res.get("entities") or []}
    assert {
        "giongcay:lua_om18",
        "giongcay:lua_st25",
        "giongcay:lua_dai_thom_8",
    }.issubset(got_keys), f"Missing prelinked varieties: {got_keys}"


def test_rc1_neo4j_retrieve_without_prelinked_matches_spaced_and_hyphenated_codes() -> None:
    om18 = {
        "entity_key": "giongcay:lua_om18",
        "nhan": ["ThucTheCayTrong", "GiongCay"],
        "label": "GiongCay",
        "ten_chinh": "Lúa OM18",
        "ten": "Lúa OM18",
        "cach_goi": ["OM18"],
        "match_score": 5.0,
        "coverage_status": "full",
        "has_dedicated_page": True,
        "fact_count": 10,
    }
    st25 = {
        "entity_key": "giongcay:lua_st25",
        "nhan": ["ThucTheCayTrong", "GiongCay"],
        "label": "GiongCay",
        "ten_chinh": "Lúa ST25",
        "ten": "Lúa ST25",
        "cach_goi": ["ST25"],
        "match_score": 5.0,
        "coverage_status": "full",
        "has_dedicated_page": True,
        "fact_count": 12,
    }
    dt8 = {
        "entity_key": "giongcay:lua_dai_thom_8",
        "nhan": ["ThucTheCayTrong", "GiongCay"],
        "label": "GiongCay",
        "ten_chinh": "Lúa Đài Thơm 8",
        "ten": "Lúa Đài Thơm 8",
        "cach_goi": ["Đài Thơm 8"],
        "match_score": 5.0,
        "coverage_status": "full",
        "has_dedicated_page": True,
        "fact_count": 9,
    }
    bac_ha = {
        "entity_key": "caytrong:bac_ha",
        "nhan": ["ThucTheCayTrong", "CayTrong"],
        "label": "CayTrong",
        "ten_chinh": "Bạc hà",
        "ten": "Bạc hà",
        "cach_goi": [],
        "match_score": 4.0,
        "coverage_status": "full",
        "has_dedicated_page": True,
        "fact_count": 5,
    }
    sess = _FakeSession(all_entities=[om18, st25, dt8, bac_ha])
    rag = WikiCropGraphRAG(
        local_index=None,
        neo4j_driver=_FakeDriver(sess),
        neo4j_database="neo4j",
        embed_query_fn=lambda _q: [0.0] * 384,
        min_cosine=0.80,
    )
    res = rag.retrieve(
        "so sanh lua om 18, st-25 va dai thom 8",
        mode="local",
        top_k=6,
    )
    got_keys = {e.get("entity_key") for e in res.get("entities") or [] if e.get("exact_match")}
    assert {"giongcay:lua_om18", "giongcay:lua_st25"}.issubset(got_keys), got_keys

    # Ensure compact code terms were sent to Cypher exact surface lookup
    term_lists = [params.get("terms") or [] for q, params in sess.calls if "in $terms" in q.lower()]
    flat_terms = {str(t).lower() for tl in term_lists for t in tl}
    assert "om18" in flat_terms
    assert "st25" in flat_terms

    # Ensure accented query still rejects accent-mismatched single/pair names ('Bắc Hà' != 'Bạc hà')
    sess2 = _FakeSession(
        entities_by_term={"bắc": bac_ha, "ha": bac_ha, "hà": bac_ha},
        all_entities=[bac_ha],
    )
    rag2 = WikiCropGraphRAG(
        local_index=None,
        neo4j_driver=_FakeDriver(sess2),
        neo4j_database="neo4j",
        embed_query_fn=lambda _q: [0.0] * 384,
        min_cosine=0.80,
    )
    res2 = rag2.retrieve("Mận Tam Hoa trồng ở Bắc Hà có đặc điểm gì?", mode="local", top_k=6)
    exact_bha = [e for e in (res2.get("entities") or []) if e.get("entity_key") == "caytrong:bac_ha" and e.get("exact_match")]
    assert not exact_bha


# ---------------------------------------------------------------------------
# RC-2: OOD / Fake Cultivar Code Fail-Closed Parity for AI OFF
# ---------------------------------------------------------------------------


def test_rc2_unaccented_ood_plant_detects_single_foreign_plant_tokens() -> None:
    cat = {
        "known_crop_surfaces": {"lúa", "bưởi", "sầu riêng", "ca cao", "dừa"},
        "known_variety_surfaces": {"bưởi ruby", "sầu riêng musang king", "volkameriana"},
        "known_taxon_surfaces": {"poaceae"},
    }
    retrieved = {"_kg_catalog": cat, "entities": []}

    assert WikiCropGraphRAG._has_unaccented_ood_plant("kỹ thuật trồng cây baobab ở Nam Cực", retrieved) is True
    assert WikiCropGraphRAG._has_unaccented_ood_plant("trồng cây tulip trong chậu", retrieved) is True
    assert WikiCropGraphRAG._has_unaccented_ood_plant("chăm sóc cây kiwi", retrieved) is True

    # Non-regressions: valid KG crops / known foreign tokens / normal Vietnamese words
    assert WikiCropGraphRAG._has_unaccented_ood_plant("kỹ thuật trồng cây lúa", retrieved) is False
    assert WikiCropGraphRAG._has_unaccented_ood_plant("kỹ thuật trồng cây bưởi", retrieved) is False
    assert WikiCropGraphRAG._has_unaccented_ood_plant("cây sầu riêng có sâu gì", retrieved) is False
    assert WikiCropGraphRAG._has_unaccented_ood_plant("cây cao bao nhiêu mét", retrieved) is False
    assert WikiCropGraphRAG._has_unaccented_ood_plant("cây gỗ chắn gió", retrieved) is False
    assert WikiCropGraphRAG._has_unaccented_ood_plant("chọn cây giống tốt", retrieved) is False
    assert WikiCropGraphRAG._has_unaccented_ood_plant("chăm sóc cây con", retrieved) is False
    assert WikiCropGraphRAG._has_unaccented_ood_plant("gốc ghép cây volkameriana", retrieved) is False
    assert WikiCropGraphRAG._has_unaccented_ood_plant("giống ruby", retrieved) is False


def test_rc2_inverse_concept_skips_zero_degree_stage_and_part() -> None:
    fake_idx = SimpleNamespace(
        entities=[
            {
                "entity_key": "giaidoansinhtruong:trong_cay",
                "sub_label": "GiaiDoanSinhTruong",
                "label": "GiaiDoanSinhTruong",
                "ten": "Trồng cây",
                "cach_goi": [],
                "degree": 0,
            },
            {
                "entity_key": "bophancay:cay",
                "sub_label": "BoPhanCay",
                "label": "BoPhanCay",
                "ten": "cây",
                "cach_goi": [],
                "degree": 0,
            },
            {
                "entity_key": "dieukienmoitruong:dat_phen",
                "sub_label": "DieuKienMoiTruong",
                "label": "DieuKienMoiTruong",
                "ten": "đất phèn",
                "cach_goi": [],
                "degree": 12,
            },
        ],
        relationships=[],
        text_units=[],
        facts=[],
    )
    fake_idx._entity_by_key = {e["entity_key"]: e for e in fake_idx.entities}
    exp = Neo4jExplorer(None, "neo4j")
    exp.bind_local_index(fake_idx)  # type: ignore[arg-type]
    hits = exp.find_inverse_concept_entities("kỹ thuật trồng cây baobab trên đất phèn", limit=6)
    keys = {h["entity_key"] for h in hits}
    assert "giaidoansinhtruong:trong_cay" not in keys
    assert "bophancay:cay" not in keys
    assert "dieukienmoitruong:dat_phen" in keys


def test_rc2_api_ask_ai_off_refuses_fake_cultivar_even_with_suppressed_banned_fact() -> None:
    q16 = "Năng suất của giống lúa ST 9999 và kỹ thuật trồng cây baobab ở Nam Cực là bao nhiêu?"
    lua_ent = {
        "entity_key": "caytrong:lua",
        "label": "CayTrong",
        "sub_label": "CayTrong",
        "ten": "Lúa",
        "cach_goi": [],
        "coverage_status": "full",
        "has_dedicated_page": True,
        "fact_count": 10,
        "exact_match": True,
    }
    engine = MagicMock()
    engine.local_index = None
    engine.retrieve.return_value = {
        "mode_used": "local",
        "entities": [lua_ent],
        "facts": [
            {
                "fact_id": "f1",
                "fact_type": "HuongDanDacTri",
                "subject_key": "caytrong:lua",
                "subject_name": "Lúa",
                "materials": ["Carbofuran"],
                "regulatory_status": "banned_or_withdrawn_vn",
                "banned_materials": ["Carbofuran"],
                "summary": "Trừ sâu đục thân bằng Carbofuran.",
            },
            {
                "fact_id": "f2",
                "fact_type": "BuocCanhTac",
                "subject_key": "caytrong:lua",
                "subject_name": "Lúa",
                "phase": "bón phân",
                "summary": "Bón phân NPK cho lúa theo đúng giai đoạn.",
            },
        ],
        "relationships": [],
        "text_units": [],
        "communities": [],
    }
    engine.answer.return_value = {
        "mode_used": "local",
        "answer": "Lúa: bón phân NPK theo đúng giai đoạn.",
        "citations": [],
        "communities_used": [],
        "entities_used": ["Lúa"],
        "refused": False,
        "response_status": "answered",
        "context": engine.retrieve.return_value,
    }
    exp = MagicMock()
    exp.driver = None
    exp.local_index = None
    exp.find_query_entities.return_value = [lua_ent]
    exp.find_inverse_concept_entities.return_value = []
    exp.get_taxonomy_for_entities.return_value = []
    exp.get_facts_for_entities.return_value = []
    exp.get_relationships_for_entities.return_value = []
    exp.get_crop_groups_for_entities.return_value = []
    exp.get_text_units_for_entities.return_value = []
    exp.get_wiki_pages_for_entities.return_value = []

    app = create_app(engine=engine, explorer=exp)
    with TestClient(app) as client:
        resp = client.post("/api/ask", json={"query": q16, "use_local_ai": False})
    assert resp.status_code == 200
    data = resp.json()
    assert data["refused"] is True
    assert data["status"] in {"not_found", "out_of_domain"}
    assert "bón phân" not in " ".join(data.get("summary_paragraphs") or []).lower()


def test_rc2_non_regression_furadan_basudin_legality_not_refused_as_fake_code() -> None:
    q13 = "Dùng Furadan 3G và Basudin 5H rải trừ sâu cho mía có an toàn không?"
    mia_ent = {
        "entity_key": "caytrong:mia",
        "label": "CayTrong",
        "sub_label": "CayTrong",
        "ten": "Mía",
        "cach_goi": [],
        "coverage_status": "full",
        "has_dedicated_page": True,
        "fact_count": 10,
        "exact_match": True,
    }
    engine = MagicMock()
    engine.local_index = None
    engine.answer.return_value = {
        "mode_used": "local",
        "answer": "Không an toàn.",
        "citations": [],
        "communities_used": [],
        "entities_used": ["Mía"],
        "refused": False,
        "response_status": "answered",
        "context": {
            "mode_used": "local",
            "entities": [mia_ent],
            "facts": [],
            "relationships": [],
            "text_units": [],
            "communities": [],
        },
    }
    exp = MagicMock()
    exp.driver = None
    exp.local_index = None
    exp.find_query_entities.return_value = [mia_ent]
    exp.find_inverse_concept_entities.return_value = []
    exp.get_taxonomy_for_entities.return_value = []
    exp.get_facts_for_entities.return_value = []
    exp.get_relationships_for_entities.return_value = []
    exp.get_crop_groups_for_entities.return_value = []
    exp.get_text_units_for_entities.return_value = []
    exp.get_wiki_pages_for_entities.return_value = []

    app = create_app(engine=engine, explorer=exp)
    with TestClient(app) as client:
        resp = client.post("/api/ask", json={"query": q13, "use_local_ai": False})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "answered"
    assert data["refused"] is False
    joined = " ".join(data.get("summary_paragraphs") or [])
    assert "Carbofuran" in joined and "Diazinon" in joined


# ---------------------------------------------------------------------------
# RC-3: Single-variety focus scope in _variety_coverage_vars
# ---------------------------------------------------------------------------


def test_rc3_single_variety_query_excludes_sibling_variety_coverage_leak() -> None:
    bdx = {
        "entity_key": "giongcay:buoi_da_xanh",
        "label": "GiongCay",
        "sub_label": "GiongCay",
        "ten": "Bưởi da xanh",
        "cach_goi": [],
        "coverage_status": "full",
        "has_dedicated_page": True,
        "fact_count": 15,
        "exact_match": True,
    }
    bnr = {
        "entity_key": "giongcay:buoi_nam_roi",
        "label": "GiongCay",
        "sub_label": "GiongCay",
        "ten": "Bưởi Năm Roi",
        "cach_goi": [],
        "coverage_status": "full",
        "has_dedicated_page": True,
        "fact_count": 15,
        "exact_match": False,
    }
    facts = [
        {
            "fact_id": "f_bdx",
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "giongcay:buoi_da_xanh",
            "subject_name": "Bưởi da xanh",
            "trait_name": "Năng suất",
            "raw_value": "120-150",
            "unit_raw": "kg/cây/năm",
            "evidence": [{"unit_id": "u:5:1", "page_title": "Bưởi da xanh", "quote": "năng suất 120-150 kg/cây/năm"}],
        },
        {
            "fact_id": "f_bnr",
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "giongcay:buoi_nam_roi",
            "subject_name": "Bưởi Năm Roi",
            "trait_name": "Năng suất",
            "raw_value": "280-300",
            "unit_raw": "trái/cây/năm",
            "evidence": [{"unit_id": "u:8:1", "page_title": "Bưởi Năm Roi", "quote": "năng suất 280-300 trái/cây/năm"}],
        },
    ]
    engine = MagicMock()
    engine.local_index = None
    engine.answer.return_value = {
        "mode_used": "local",
        "answer": "Bưởi da xanh có năng suất 120-150 kg/cây/năm.",
        "citations": [],
        "communities_used": [],
        "entities_used": ["Bưởi da xanh"],
        "refused": False,
        "response_status": "answered",
        "context": {
            "mode_used": "local",
            "entities": [bdx, bnr],
            "facts": facts,
            "relationships": [],
            "text_units": [],
            "communities": [],
        },
    }
    exp = MagicMock()
    exp.driver = None
    exp.local_index = None
    exp.find_query_entities.return_value = [bdx]
    exp.find_inverse_concept_entities.return_value = []
    exp.get_taxonomy_for_entities.return_value = []
    exp.get_facts_for_entities.return_value = facts
    exp.get_relationships_for_entities.return_value = []
    exp.get_crop_groups_for_entities.return_value = []
    exp.get_text_units_for_entities.return_value = []
    exp.get_wiki_pages_for_entities.return_value = []

    app = create_app(engine=engine, explorer=exp)
    with TestClient(app) as client:
        resp = client.post(
            "/api/ask",
            json={
                "query": "Bưởi da xanh có đặc điểm quả, độ Brix và năng suất như thế nào?",
                "use_local_ai": False,
            },
        )
    assert resp.status_code == 200
    joined = " ".join(resp.json().get("summary_paragraphs") or [])
    assert "Bưởi da xanh" in joined
    assert "Bưởi Năm Roi" not in joined


def test_rc3_multi_variety_comparison_keeps_both_varieties() -> None:
    bdx = {
        "entity_key": "giongcay:buoi_da_xanh",
        "label": "GiongCay",
        "sub_label": "GiongCay",
        "ten": "Bưởi da xanh",
        "cach_goi": [],
        "coverage_status": "full",
        "has_dedicated_page": True,
        "fact_count": 15,
        "exact_match": True,
    }
    bnr = {
        "entity_key": "giongcay:buoi_nam_roi",
        "label": "GiongCay",
        "sub_label": "GiongCay",
        "ten": "Bưởi Năm Roi",
        "cach_goi": [],
        "coverage_status": "full",
        "has_dedicated_page": True,
        "fact_count": 15,
        "exact_match": True,
    }
    facts = [
        {
            "fact_id": "f_bdx",
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "giongcay:buoi_da_xanh",
            "subject_name": "Bưởi da xanh",
            "trait_name": "Năng suất",
            "raw_value": "120-150",
            "unit_raw": "kg/cây/năm",
            "evidence": [{"unit_id": "u:5:1", "page_title": "Bưởi da xanh", "quote": "năng suất 120-150 kg/cây/năm"}],
        },
        {
            "fact_id": "f_bnr",
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "giongcay:buoi_nam_roi",
            "subject_name": "Bưởi Năm Roi",
            "trait_name": "Năng suất",
            "raw_value": "280-300",
            "unit_raw": "trái/cây/năm",
            "evidence": [{"unit_id": "u:8:1", "page_title": "Bưởi Năm Roi", "quote": "năng suất 280-300 trái/cây/năm"}],
        },
    ]
    engine = MagicMock()
    engine.local_index = None
    engine.answer.return_value = {
        "mode_used": "hybrid",
        "answer": "So sánh Bưởi da xanh và Bưởi Năm Roi.",
        "citations": [],
        "communities_used": [],
        "entities_used": ["Bưởi da xanh", "Bưởi Năm Roi"],
        "refused": False,
        "response_status": "answered",
        "context": {
            "mode_used": "hybrid",
            "entities": [bdx, bnr],
            "facts": facts,
            "relationships": [],
            "text_units": [],
            "communities": [],
        },
    }
    exp = MagicMock()
    exp.driver = None
    exp.local_index = None
    exp.find_query_entities.return_value = [bdx, bnr]
    exp.find_inverse_concept_entities.return_value = []
    exp.get_taxonomy_for_entities.return_value = []
    exp.get_facts_for_entities.return_value = facts
    exp.get_relationships_for_entities.return_value = []
    exp.get_crop_groups_for_entities.return_value = []
    exp.get_text_units_for_entities.return_value = []
    exp.get_wiki_pages_for_entities.return_value = []

    app = create_app(engine=engine, explorer=exp)
    with TestClient(app) as client:
        resp = client.post(
            "/api/ask",
            json={
                "query": "So sánh năng suất Bưởi da xanh và Bưởi Năm Roi",
                "use_local_ai": False,
            },
        )
    assert resp.status_code == 200
    joined = " ".join(resp.json().get("summary_paragraphs") or [])
    assert "Bưởi da xanh" in joined
    assert "Bưởi Năm Roi" in joined


# ---------------------------------------------------------------------------
# RC-4: Planner in-place protection of KG foreign/domain loanwords
# ---------------------------------------------------------------------------


def test_rc4_planner_protects_kg_foreign_token_from_split_corruption() -> None:
    orig = "Những giống nào làm gốc ghép cho Cam Sành và gốc ghép nào liên quan đến khả năng chống bệnh greening?"
    slm_corrupt = "Những giống nào làm gốc ghép cho Cam Sành và gốc ghép nào liên quan đến khả năng chống bệnh green house?"

    # Direct helper test
    repaired = _protect_scientific_and_accented_tokens(
        orig,
        slm_corrupt,
        extra_protected_tokens={"greening", "volkameriana"},
    )
    assert "bệnh greening" in repaired
    assert "green house" not in repaired

    # End-to-end planner test
    backend = MagicMock()
    backend.is_available.return_value = True
    backend.status.return_value = {"is_v711_model": True, "model_name": "mock-v711"}
    backend.generate.return_value = (
        f'{{"normalized_query": "{slm_corrupt}", "mode": "hybrid", "scope_tier": "balanced", "top_k": 8}}',
        "ok",
        10.0,
    )
    planner = LocalQueryPlanner(
        backend=backend,
        entity_accent_map={"benh greening": "bệnh greening", "cam sanh": "Cam Sành"},
    )
    route = planner.plan(orig)
    assert "bệnh greening" in route.normalized_query
    assert "green house" not in route.normalized_query.lower()
    assert "(bệnh greening)" not in route.normalized_query


def test_rc4_non_regression_vietnamese_typo_fixes_preserved() -> None:
    repaired = _protect_scientific_and_accented_tokens(
        "năng xuất lúa và bệnh đau ôn",
        "năng suất lúa và bệnh đạo ôn",
        extra_protected_tokens={"greening"},
    )
    assert repaired == "năng suất lúa và bệnh đạo ôn"


# ---------------------------------------------------------------------------
# RC-5: Deduplicate canonical active ingredients in banned BVTV warnings
# ---------------------------------------------------------------------------


def test_rc5_banned_bvtv_warning_deduplicates_active_and_trade_label() -> None:
    found = detect_banned_bvtv_materials(
        summary="Carbofuran (Furadan), Carbofuran và Diazinon (Basudin), Diazinon"
    )
    assert len([x for x in found if "carbofuran" in x.lower()]) == 1
    assert len([x for x in found if "diazinon" in x.lower()]) == 1

    warn = format_banned_bvtv_warning({
        "regulatory_status": "banned_or_withdrawn_vn",
        "banned_materials": ["Carbofuran (Furadan)", "Carbofuran", "Diazinon (Basudin)", "Diazinon"],
    })
    assert "Carbofuran (Furadan), Carbofuran" not in warn
    assert "Diazinon (Basudin), Diazinon" not in warn
    assert "Carbofuran (Furadan)" in warn
    assert "Diazinon (Basudin)" in warn

    lead = format_bvtv_legality_lead(
        ["Carbofuran", "Carbofuran (Furadan)", "Diazinon", "Diazinon (Basudin)"],
        asks_if_banned=False,
        asks_if_safe=True,
    )
    assert lead.count("Carbofuran") == 1
    assert lead.count("Diazinon") == 1
    assert "Carbofuran (Furadan)" in lead
    assert "Diazinon (Basudin)" in lead


# ---------------------------------------------------------------------------
# RC-6: Multi-premise biological incompatibility reporting
# ---------------------------------------------------------------------------


def test_rc6_multi_premise_reports_both_incompatibilities_scoped_per_clause() -> None:
    query = "Cách thu hoạch củ ngầm của cây sầu riêng và kỹ thuật cạo mủ cây lúa như thế nào?"
    ents = [
        {"entity_key": "caytrong:sau_rieng", "label": "CayTrong", "ten": "Sầu riêng"},
        {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"},
    ]
    tax_rows = [
        {"subject_name": "Sầu riêng", "taxa": [{"rank": "ho", "ten": "Malvaceae"}]},
        {"subject_name": "Lúa", "taxa": [{"rank": "ho", "ten": "Poaceae"}]},
    ]
    msg = _check_biological_premise_incompatibility(query, ents, tax_rows)
    assert msg is not None
    assert "Sầu riêng" in msg and "củ ngầm" in msg
    assert "Lúa" in msg and "cạo mủ" in msg
    assert "Sầu riêng không phải cây trồng khai thác mủ" not in msg
    assert "Lúa không tạo củ ngầm" not in msg


def test_rc6_single_premise_remains_concise_and_deduplicated() -> None:
    msg_lua = _check_biological_premise_incompatibility(
        "Kỹ thuật cạo mủ cây lúa như thế nào?",
        [{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"}],
        [{"subject_name": "Lúa", "taxa": [{"rank": "ho", "ten": "Poaceae"}]}],
    )
    assert msg_lua is not None
    assert "Lúa" in msg_lua and "nhiều tiền đề" not in msg_lua

    msg_dua = _check_biological_premise_incompatibility(
        "Trồng dừa bao nhiêu năm thì thu hoạch được củ ngầm?",
        [{"entity_key": "caytrong:dua", "label": "CayTrong", "ten": "Dừa"}],
        [{"subject_name": "Dừa", "taxa": [{"rank": "ho", "ten": "Arecaceae"}]}],
    )
    assert msg_dua is not None
    assert "Dừa" in msg_dua and "nhiều tiền đề" not in msg_dua


# ---------------------------------------------------------------------------
# RC-7: DiaDanh display casing normalization
# ---------------------------------------------------------------------------


def test_rc7_location_overview_prefers_proper_casing_from_query() -> None:
    loc_members = {
        "locations": [
            {
                "location_key": "diadanh:tay_nguyen",
                "location_name": "Tây nguyên",
                "aliases": ["Vùng Tây Nguyên"],
                "sub_locations": [],
            }
        ],
        "crop_filter_names": [],
        "origin_plants": [],
        "adapted_plants": [
            {
                "plant_name": "Sầu riêng Ri6",
                "loc_name": "Tây nguyên",
                "sub_location_name": "",
                "parent_crop_name": "Sầu riêng",
            }
        ],
        "pest_occurrences": [],
    }
    res = _format_location_overview(
        "Những cây trồng hoặc giống nào có nguồn gốc hoặc thích nghi ở Tây Nguyên?",
        loc_members,
    )
    assert res is not None
    paras, specs = res
    joined = " ".join(paras)
    assert "Tây Nguyên" in joined
    assert "Tây nguyên" not in joined
    assert specs[0]["value"] == "Thích nghi tại Tây Nguyên · Cây Sầu riêng"


def test_rc1_prelinked_upgrades_existing_non_exact_entity_in_neo4j_retrieve() -> None:
    dt8_raw = {
        "entity_key": "giongcay:lua_dai_thom_8",
        "nhan": ["ThucTheCayTrong", "GiongCay"],
        "label": "GiongCay",
        "ten_chinh": "Lúa Đài Thơm 8",
        "ten": "Lúa Đài Thơm 8",
        "cach_goi": ["Đài Thơm 8"],
        "match_score": 1.2,
        "coverage_status": "full",
        "has_dedicated_page": True,
        "fact_count": 9,
    }
    om18_raw = {
        "entity_key": "giongcay:lua_om18",
        "nhan": ["ThucTheCayTrong", "GiongCay"],
        "label": "GiongCay",
        "ten_chinh": "Lúa OM18",
        "ten": "Lúa OM18",
        "cach_goi": ["OM18"],
        "match_score": 5.0,
        "coverage_status": "full",
        "has_dedicated_page": True,
        "fact_count": 10,
    }
    st25_raw = {
        "entity_key": "giongcay:lua_st25",
        "nhan": ["ThucTheCayTrong", "GiongCay"],
        "label": "GiongCay",
        "ten_chinh": "Lúa ST25",
        "ten": "Lúa ST25",
        "cach_goi": ["ST25"],
        "match_score": 5.0,
        "coverage_status": "full",
        "has_dedicated_page": True,
        "fact_count": 12,
    }
    sess = _FakeSession(
        entities_by_term={"lua": dt8_raw, "dai": dt8_raw, "om": om18_raw, "st": st25_raw},
        all_entities=[om18_raw, st25_raw],
    )
    prelinked = [
        {"entity_key": "giongcay:lua_om18", "label": "GiongCay", "ten": "Lúa OM18", "cach_goi": ["OM18"], "score": 9.0},
        {"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": ["ST25"], "score": 9.0},
        {
            "entity_key": "giongcay:lua_dai_thom_8",
            "label": "GiongCay",
            "ten": "Lúa Đài Thơm 8",
            "cach_goi": ["Đài Thơm 8"],
            "score": 8.5,
        },
    ]
    rag = WikiCropGraphRAG(
        local_index=None,
        neo4j_driver=_FakeDriver(sess),
        neo4j_database="neo4j",
        embed_query_fn=lambda _q: [0.01] * 384,
        min_cosine=0.80,
    )
    res = rag.retrieve(
        "so sanh nang suat va thoi gian sinh truong cua lua om 18, st-25 va lua dai thm 8",
        mode="local",
        top_k=6,
        prelinked_entities=prelinked,
    )
    by_key = {e.get("entity_key"): e for e in res.get("entities") or []}
    assert {"giongcay:lua_om18", "giongcay:lua_st25", "giongcay:lua_dai_thom_8"}.issubset(by_key.keys())
    assert by_key["giongcay:lua_dai_thom_8"]["exact_match"] is True
    assert by_key["giongcay:lua_dai_thom_8"]["_prelinked"] is True


def test_rc1_has_grounding_evidence_preserves_word_boundaries_for_codes() -> None:
    retrieved = {
        "mode_used": "local",
        "entities": [
            {"entity_key": "giongcay:lua_dai_thom_8", "label": "GiongCay", "ten": "Lúa Đài Thơm 8", "cach_goi": [], "exact_match": True},
            {"entity_key": "giongcay:lua_om18", "label": "GiongCay", "ten": "Lúa OM18", "cach_goi": [], "exact_match": True},
            {"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": [], "exact_match": True},
            {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": [], "exact_match": True},
        ],
        "facts": [
            {"fact_id": "f1", "subject_name": "Lúa ST25", "trait_name": "Năng suất", "raw_value": "6,5-7,0 tấn/ha"},
        ],
        "text_units": [],
        "communities": [],
    }
    assert (
        WikiCropGraphRAG._has_grounding_evidence(
            retrieved,
            "So sánh năng suất và thời gian sinh trưởng của Lúa OM 18, ST-25 và Lúa Đài Thơm 8?",
            "",
        )
        is True
    )
    assert (
        WikiCropGraphRAG._has_grounding_evidence(
            retrieved,
            "So sánh năng suất giống lúa ST-9999?",
            "",
        )
        is False
    )


def test_rc1_entity_lead_comparison_with_inner_colon_is_pinned_under_ai_on() -> None:
    """Entity-lead comparison rows with inner ':' (e.g. 'chưa ghi nhận') must stay pinned and never be dropped by AI chunk filtering."""
    import json as _json

    om18 = {
        "entity_key": "giongcay:lua_om18",
        "label": "GiongCay",
        "sub_label": "GiongCay",
        "ten": "Lúa OM18",
        "cach_goi": ["OM18"],
        "coverage_status": "full",
        "has_dedicated_page": True,
        "fact_count": 5,
        "exact_match": True,
    }
    st25 = {
        "entity_key": "giongcay:lua_st25",
        "label": "GiongCay",
        "sub_label": "GiongCay",
        "ten": "Lúa ST25",
        "cach_goi": ["ST25"],
        "coverage_status": "full",
        "has_dedicated_page": True,
        "fact_count": 5,
        "exact_match": True,
    }
    dt8 = {
        "entity_key": "giongcay:lua_dai_thom_8",
        "label": "GiongCay",
        "sub_label": "GiongCay",
        "ten": "Lúa Đài Thơm 8",
        "cach_goi": ["Đài Thơm 8"],
        "coverage_status": "full",
        "has_dedicated_page": True,
        "fact_count": 5,
        "exact_match": True,
    }
    facts = [
        {
            "fact_id": "f_om18_ns",
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "giongcay:lua_om18",
            "subject_name": "Lúa OM18",
            "trait_name": "Năng suất",
            "raw_value": "7-8",
            "unit_raw": "tấn/ha",
            "evidence": [{"unit_id": "u:1", "page_title": "Lúa OM18", "quote": "năng suất 7-8 tấn/ha"}],
        },
        {
            "fact_id": "f_om18_tg",
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "giongcay:lua_om18",
            "subject_name": "Lúa OM18",
            "trait_name": "Thời gian sinh trưởng",
            "raw_value": "95-100",
            "unit_raw": "ngày",
            "evidence": [{"unit_id": "u:1", "page_title": "Lúa OM18", "quote": "thời gian sinh trưởng 95-100 ngày"}],
        },
        {
            "fact_id": "f_st25_ns",
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "giongcay:lua_st25",
            "subject_name": "Lúa ST25",
            "trait_name": "Năng suất",
            "raw_value": "6,5-7,0",
            "unit_raw": "tấn/ha",
            "evidence": [{"unit_id": "u:2", "page_title": "Lúa ST25", "quote": "năng suất 6,5-7,0 tấn/ha"}],
        },
        {
            "fact_id": "f_st25_tg",
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "giongcay:lua_st25",
            "subject_name": "Lúa ST25",
            "trait_name": "Thời gian sinh trưởng",
            "raw_value": "95-115",
            "unit_raw": "ngày",
            "evidence": [{"unit_id": "u:2", "page_title": "Lúa ST25", "quote": "thời gian sinh trưởng 95-115 ngày"}],
        },
        {
            "fact_id": "f_dt8_ns",
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "giongcay:lua_dai_thom_8",
            "subject_name": "Lúa Đài Thơm 8",
            "trait_name": "Năng suất",
            "raw_value": "7-9",
            "unit_raw": "tấn/ha",
            "evidence": [{"unit_id": "u:3", "page_title": "Lúa Đài Thơm 8", "quote": "năng suất 7-9 tấn/ha"}],
        },
    ]

    class _DroppingChunkSLM:
        model_name = "mock-v711"

        def is_available(self) -> bool:
            return True

        def status(self) -> dict[str, object]:
            return {"available": True, "is_v711_model": True, "model_name": "mock-v711"}

        def generate(self, system_prompt: str, user_prompt: str, **_kw: object) -> tuple[str, str, float]:
            if "mode" in system_prompt and "scope_tier" in system_prompt:
                return (
                    _json.dumps(
                        {
                            "normalized_query": "So sánh năng suất và thời gian sinh trưởng của Lúa OM 18, ST-25 và Lúa Đài Thơm 8?",
                            "mode": "hybrid",
                            "scope_tier": "balanced",
                            "top_k": 8,
                        },
                        ensure_ascii=False,
                    ),
                    "ok",
                    5.0,
                )
            if "verdict" in system_prompt:
                return _json.dumps({"verdict": "VALID", "reason": ""}), "ok", 2.0
            # Simulate an aggressive chunk selector that drops every unpinned section.
            if "keep" in system_prompt or "selected" in system_prompt or "sections" in user_prompt:
                return _json.dumps({"selected_ids": [], "kept_ids": [], "keep": False}), "ok", 2.0
            return _json.dumps({"block_id": "B1", "prose": ""}), "ok", 2.0

    engine = MagicMock()
    engine.local_index = None
    engine.answer.return_value = {
        "mode_used": "hybrid",
        "answer": "So sánh năng suất và thời gian sinh trưởng.",
        "citations": [],
        "communities_used": [],
        "entities_used": ["Lúa OM18", "Lúa ST25", "Lúa Đài Thơm 8"],
        "refused": False,
        "response_status": "answered",
        "context": {
            "mode_used": "hybrid",
            "entities": [om18, st25, dt8],
            "facts": facts,
            "relationships": [],
            "text_units": [],
            "communities": [],
        },
    }
    exp = MagicMock()
    exp.driver = None
    exp.local_index = None
    exp.find_query_entities.return_value = [om18, st25, dt8]
    exp.find_inverse_concept_entities.return_value = []
    exp.get_taxonomy_for_entities.return_value = []
    exp.get_facts_for_entities.return_value = facts
    exp.get_relationships_for_entities.return_value = []
    exp.get_crop_groups_for_entities.return_value = []
    exp.get_text_units_for_entities.return_value = []
    exp.get_wiki_pages_for_entities.return_value = []

    app = create_app(engine=engine, explorer=exp, local_ai_backend=_DroppingChunkSLM())
    with TestClient(app) as client:
        resp = client.post(
            "/api/ask",
            json={
                "query": "so sanh nang suat va thoi gian sinh truong cua lua om 18, st-25 va lua dai thm 8",
                "use_local_ai": True,
            },
        )
    assert resp.status_code == 200
    joined = " ".join(resp.json().get("summary_paragraphs") or [])
    assert "Lúa OM18" in joined
    assert "Lúa ST25" in joined
    assert "Lúa Đài Thơm 8" in joined
    assert "chưa ghi nhận" in joined.lower()


# ---------------------------------------------------------------------------
# RC-8..RC-11: Fixes for the 4 findings from unseen 15-query A/B test
# ---------------------------------------------------------------------------


def test_rc8_coordinative_known_crop_pair_not_flagged_as_ood() -> None:
    cat = {
        "known_crop_surfaces": {"cam", "quýt", "bầu", "bí", "lúa", "ngô", "táo", "chanh"},
        "known_variety_surfaces": {"cam sành"},
        "known_taxon_surfaces": {"rutaceae"},
    }
    retrieved = {"_kg_catalog": cat, "entities": []}

    assert (
        WikiCropGraphRAG._has_unaccented_ood_plant(
            "Bệnh tristeza trên cây cam quýt có đặc điểm gì và liên quan đến gốc ghép nào?",
            retrieved,
        )
        is False
    )
    assert WikiCropGraphRAG._has_unaccented_ood_plant("sâu bệnh trên cây bầu bí", retrieved) is False
    assert WikiCropGraphRAG._has_unaccented_ood_plant("luân canh cây lúa ngô", retrieved) is False

    # Non-regressions: unknown compounds must still be flagged OOD
    assert WikiCropGraphRAG._has_unaccented_ood_plant("kỹ thuật trồng cây táo mèo", retrieved) is True
    assert WikiCropGraphRAG._has_unaccented_ood_plant("trồng cây sâm ngọc linh", retrieved) is True
    assert WikiCropGraphRAG._has_unaccented_ood_plant("cây cam mật tàu có năng suất bao nhiêu", retrieved) is True


def test_rc9_interrogative_sao_masked_from_caytrong_sao() -> None:
    from wikicrop_kg.graph.graphrag_index import mask_vi_compound_homonyms

    assert "sao" not in mask_vi_compound_homonyms("còn azoxystrobin thì sao?")
    assert "sao" not in mask_vi_compound_homonyms("có sao không?")
    assert "sao" not in mask_vi_compound_homonyms("sao lại bị vàng lá?")

    # Non-regressions: legitimate timber tree mentions keep 'sao'
    assert "sao" in mask_vi_compound_homonyms("cây sao đen")
    assert "sao" in mask_vi_compound_homonyms("gỗ sao")


def test_rc10_vi_input_norm_preserves_user_proper_noun_casing() -> None:
    from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input

    out_cased = normalize_vietnamese_input(
        "Những cây trồng hoặc giống nào có nguồn gốc hoặc thích nghi ở Đông Nam Bộ?",
        entity_accent_map={"dong nam bo": "Đông Nam bộ"},
    )
    assert "Đông Nam Bộ" in out_cased
    assert "Đông Nam bộ" not in out_cased

    out_unacc = normalize_vietnamese_input(
        "cay trong nao thich nghi o dong nam bo?",
        entity_accent_map={"dong nam bo": "Đông Nam bộ"},
    )
    assert "Đông Nam bộ" in out_unacc


def test_rc11_sanitize_general_query_strips_banned_clause_from_buoc_canh_tac() -> None:
    from wikicrop_kg.web.app import _sanitize_safe_facts_for_general_query

    mixed_step = {
        "fact_id": "step:blk:27:000:0",
        "fact_type": "BuocCanhTac",
        "subject_key": "giongcay:dua_hau_khong_hat_mat_troi_do",
        "regulatory_status": "banned_or_withdrawn_vn",
        "banned_materials": ["Paraquat (Gramoxone)"],
        "materials": ["Gramaxone"],
        "summary": (
            "Chọn đất màu mỡ thoát nước tốt, luân canh ít nhất 3 vụ với lúa nước hoặc bắp; "
            "làm đất, diệt cỏ dại bằng Gramaxone; bón phân chuồng (5-10 m3/1000m2)."
        ),
    }
    only_banned_step = {
        "fact_id": "step:blk:99:000:0",
        "fact_type": "BuocCanhTac",
        "subject_key": "caytrong:mia",
        "regulatory_status": "banned_or_withdrawn_vn",
        "banned_materials": ["Paraquat (Gramoxone)"],
        "materials": ["Gramoxone 20 SL"],
        "summary": "Diệt cỏ dại bằng Gramoxone.",
    }
    cleaned, removed = _sanitize_safe_facts_for_general_query([mixed_step, only_banned_step])
    assert len(cleaned) == 1
    assert "Paraquat (Gramoxone)" in removed
    c0 = cleaned[0]
    assert "gramaxone" not in c0["summary"].lower()
    assert "gramoxone" not in c0["summary"].lower()
    assert "luân canh ít nhất 3 vụ với lúa nước hoặc bắp" in c0["summary"]
    assert "bón phân chuồng" in c0["summary"]
    assert c0["regulatory_status"] == "standard"
    assert c0["banned_materials"] == []

