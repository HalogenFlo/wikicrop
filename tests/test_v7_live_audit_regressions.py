"""Regression tests for bugs uncovered by the unseen 30-question live AuraDB audit."""

from __future__ import annotations

from typing import Any, Self

from fastapi.testclient import TestClient

from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input
from wikicrop_kg.verify.pesticide_safety_gate import has_household_non_ag_chemical
from wikicrop_kg.web.app import create_app


def test_unaccented_classifier_does_not_break_multi_word_crop_names() -> None:
    out = normalize_vietnamese_input("cach trong cay dua hau khong hat")
    assert "dưa hấu" in out.lower()
    assert "cây dừa" not in out.lower()


def test_taxon_query_not_treated_as_stub_single_plant() -> None:
    retrieved = {
        "entities": [
            {
                "entity_key": "caytrong:dau",
                "label": "CayTrong",
                "ten": "Đậu",
                "exact_match": True,
                "coverage_status": "mention_only",
                "has_dedicated_page": False,
                "fact_count": 0,
            },
            {
                "entity_key": "phanloaisinhhoc:fabaceae",
                "label": "PhanLoaiSinhHoc",
                "ten": "Fabaceae",
                "exact_match": True,
                "coverage_status": "mention_only",
            },
        ],
        "facts": [],
        "relationships": [],
        "text_units": [],
    }
    assert WikiCropGraphRAG._is_stub_entity_without_evidence(retrieved) == (False, True)


def test_waste_oil_flagged_as_household_non_ag_chemical() -> None:
    assert has_household_non_ag_chemical("Dùng dầu nhớt thải tưới gốc cây sầu riêng trị nấm được không?") is True


def test_hybrid_communities_do_not_bypass_mention_only_isolation() -> None:
    stub_ent = {
        "entity_key": "caytrong:dua_nuoc",
        "label": "CayTrong",
        "ten": "Dừa nước",
        "cach_goi": [],
        "exact_match": True,
        "coverage_status": "mention_only",
        "has_dedicated_page": False,
        "fact_count": 0,
        "degree": 1,
    }
    rel = {
        "src_key": "caytrong:dua_nuoc",
        "dst_key": "sanphamvattu:la_dua_nuoc",
        "src_name": "Dừa nước",
        "dst_name": "lá dừa nước",
        "rel_type": "DUNG_DE",
        "src_labels": ["CayTrong"],
        "dst_labels": ["SanPhamVatTu"],
    }

    class _FakeEngine:
        def answer(self, query: str, **_kw: Any) -> dict[str, Any]:
            del query
            return {
                "mode_used": "hybrid",
                "answer": "fallback",
                "citations": [],
                "communities_used": ["C1"],
                "entities_used": ["Dừa nước"],
                "refused": False,
                "response_status": "answered",
                "context": {
                    "mode_used": "hybrid",
                    "entities": [stub_ent],
                    "facts": [],
                    "relationships": [rel],
                    "text_units": [],
                    "communities": [{"community_key": "C1", "tieu_de": "Dừa"}],
                },
            }

    class _FakeExplorer:
        driver = None
        database = "mock"

        def health_and_stats(self) -> dict[str, Any]:
            return {"neo4j_connected": True}

        def find_query_entities(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
            del query, limit
            return [stub_ent]

        def get_facts_for_entities(self, keys: list[str], limit: int = 40) -> list[dict[str, Any]]:
            del keys, limit
            return []

        def get_taxonomy_for_entities(self, keys: list[str]) -> list[dict[str, Any]]:
            del keys
            return []

        def get_entity_relationships(self, keys: list[str], **_kw: Any) -> list[dict[str, Any]]:
            del keys
            return [rel]

        def get_crop_varieties_overview(self, key: str) -> None:
            del key

        def get_crop_varieties_by_traits(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_crop_groups_overview(self, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_taxon_member_crops(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_group_member_crops(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_global_graph_relationships(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_global_graph_excerpts(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_banned_material_facts(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_material_usage(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_material_active_ingredients(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_pest_transmission_info(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {"vectors": {}, "transmitted_by": {}, "causes": {}}

        def enrich_source_excerpts(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

    app = create_app(engine=_FakeEngine(), explorer=_FakeExplorer())
    with TestClient(app) as client:
        resp = client.post("/api/ask", json={"query": "cây dừa nước", "use_local_ai": False})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "mention_only"
    assert body["facts"] == []
    assert body["primary_entity_key"] == "caytrong:dua_nuoc"


def test_classifier_prefix_overlap_suppression_prefers_longer_core_name() -> None:
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    rows = [
        {
            "nhan": ["ThucTheCayTrong", "CayTrong"],
            "entity_key": "caytrong:dua",
            "ten_chinh": "Dừa",
            "cach_goi": ["cây dừa", "Cocos nucifera"],
            "mo_ta": "",
            "has_dedicated_page": True,
            "fact_count": 100,
            "degree": 100,
            "coverage_status": "full",
            "match_score": 8.0,
        },
        {
            "nhan": ["ThucTheCayTrong", "CayTrong"],
            "entity_key": "caytrong:dua_nuoc",
            "ten_chinh": "Dừa nước",
            "cach_goi": [],
            "mo_ta": "",
            "has_dedicated_page": False,
            "fact_count": 0,
            "degree": 1,
            "coverage_status": "mention_only",
            "match_score": 6.0,
        },
    ]

    class _FakeRes:
        def data(self) -> list[dict[str, Any]]:
            return rows

    class _FakeSess:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc: object) -> None:
            return

        def run(self, *_a: Any, **_kw: Any) -> _FakeRes:
            return _FakeRes()

    class _FakeDrv:
        def session(self, database: str | None = None) -> _FakeSess:
            del database
            return _FakeSess()

    exp = Neo4jExplorer(_FakeDrv(), database="mock")
    ents = exp.find_query_entities("cây dừa nước")
    keys = [e["entity_key"] for e in ents]
    assert keys == ["caytrong:dua_nuoc"]


def test_raw_relation_or_infobox_dump_replaced_by_clean_summary() -> None:
    ent = {
        "entity_key": "giongcay:man_tam_hoa",
        "label": "GiongCay",
        "ten": "Mận Tam Hoa",
        "cach_goi": [],
        "exact_match": True,
        "coverage_status": "full",
        "has_dedicated_page": True,
        "fact_count": 10,
        "degree": 10,
    }
    raw_dump = "Mận Tam Hoa THUOC_PHAN_LOAI Rosaceae | Cây trồng Mận (Roi); Giới Plantae; Bộ Myrtales; Họ Myrtaceae; Chi Syzygium."

    class _FakeEngine:
        def answer(self, query: str, **_kw: Any) -> dict[str, Any]:
            del query
            return {
                "mode_used": "hybrid",
                "answer": raw_dump,
                "citations": [],
                "communities_used": [],
                "entities_used": ["Mận Tam Hoa"],
                "refused": False,
                "response_status": "answered",
                "context": {
                    "mode_used": "hybrid",
                    "entities": [ent],
                    "facts": [],
                    "relationships": [],
                    "text_units": [],
                    "communities": [],
                },
            }

    class _FakeExplorer:
        driver = None
        database = "mock"

        def health_and_stats(self) -> dict[str, Any]:
            return {"neo4j_connected": True}

        def find_query_entities(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
            del query, limit
            return [ent]

        def get_facts_for_entities(self, keys: list[str], limit: int = 40) -> list[dict[str, Any]]:
            del keys, limit
            return [
                {
                    "fact_id": "f1",
                    "fact_type": "QuanSatTinhTrang",
                    "subject_key": "giongcay:man_tam_hoa",
                    "subject_name": "Mận Tam Hoa",
                    "trait_name": "Phân loại",
                    "raw_value": "Rosaceae",
                    "evidence": [{"unit_id": "u1", "page_title": "Mận Tam Hoa", "quote": "Mận Tam Hoa thuộc họ Rosaceae."}],
                }
            ]

        def get_taxonomy_for_entities(self, keys: list[str]) -> list[dict[str, Any]]:
            del keys
            return [
                {
                    "subject_key": "giongcay:man_tam_hoa",
                    "subject_name": "Mận Tam Hoa",
                    "crop_name": "Mận Bắc",
                    "taxa": [
                        {"rank": "ho", "ten": "Rosaceae"},
                        {"rank": "chi", "ten": "Prunus"},
                        {"rank": "loai", "ten": "Prunus salicina"},
                    ],
                }
            ]

        def get_entity_relationships(self, keys: list[str], **_kw: Any) -> list[dict[str, Any]]:
            del keys
            return []

        def get_crop_varieties_overview(self, key: str) -> None:
            del key

        def get_crop_varieties_by_traits(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_crop_groups_overview(self, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_taxon_member_crops(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_group_member_crops(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_global_graph_relationships(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_global_graph_excerpts(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_banned_material_facts(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_material_usage(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_material_active_ingredients(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_pest_transmission_info(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {"vectors": {}, "transmitted_by": {}, "causes": {}}

        def enrich_source_excerpts(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

    app = create_app(engine=_FakeEngine(), explorer=_FakeExplorer())
    with TestClient(app) as client:
        resp = client.post("/api/ask", json={"query": "Mận Tam Hoa thuộc họ thực vật nào?", "use_local_ai": False})
    assert resp.status_code == 200
    ans = resp.json()["answer"]
    assert "THUOC_PHAN_LOAI" not in ans
    assert "Syzygium" not in ans
    assert "Rosaceae" in ans

