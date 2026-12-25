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


def test_saubenh_host_crop_and_treatment_lead_summary() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer

    ents = [
        {"entity_key": "saubenh:bo_dua", "label": "SauBenh", "ten": "Bọ dưa", "exact_match": True},
        {"entity_key": "saubenh:bo_dua_2a00", "label": "SauBenh", "ten": "bọ dừa", "exact_match": True},
    ]
    rels = [
        {"src_key": "caytrong:dua_hau", "dst_key": "saubenh:bo_dua", "src_name": "Dưa hấu", "dst_name": "Bọ dưa", "rel_type": "BI_HAI_BOI"},
        {"src_key": "hoatchatduongchat:cypermethrin", "dst_key": "saubenh:bo_dua", "src_name": "Cypermethrin", "dst_name": "Bọ dưa", "rel_type": "DAC_TRI_CHO"},
        {"src_key": "caytrong:dua", "dst_key": "saubenh:bo_dua_2a00", "src_name": "Dừa", "dst_name": "bọ dừa", "rel_type": "BI_HAI_BOI"},
        {"src_key": "hoatchatduongchat:nam_xanh", "dst_key": "saubenh:bo_dua_2a00", "src_name": "Nấm xanh", "dst_name": "bọ dừa", "rel_type": "DAC_TRI_CHO"},
    ]
    out = format_web_answer(
        "Bọ dưa hại cây gì và có khác bọ dừa không?",
        "Dừa ít bị bệnh nhưng bọ dừa phá hoại.",
        facts=[],
        entities=ents,
        relationships=rels,
        taxonomy=[],
        text_units=[],
    )
    joined = " ".join(out.get("summary_paragraphs") or [])
    assert "Dưa hấu" in joined
    assert "Dừa" in joined
    spec_vals = " ".join(str(s.get("value") or "") for s in (out.get("key_specs") or []))
    assert "Dưa hấu" in spec_vals
    assert "Dừa" in spec_vals


def test_empty_vector_transmission_does_not_override_non_primary_intent() -> None:
    pest_ent = {
        "entity_key": "saubenh:bo_dua",
        "label": "SauBenh",
        "ten": "Bọ dưa",
        "exact_match": True,
        "coverage_status": "full",
        "has_dedicated_page": True,
        "fact_count": 3,
    }

    class _FakeEngine:
        def answer(self, query: str, **_kw: Any) -> dict[str, Any]:
            del query
            return {
                "mode_used": "hybrid",
                "answer": "Bọ dưa hại dưa hấu.",
                "citations": [],
                "communities_used": [],
                "entities_used": ["Bọ dưa"],
                "refused": False,
                "response_status": "answered",
                "context": {
                    "mode_used": "hybrid",
                    "entities": [pest_ent],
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
            return [pest_ent]

        def get_facts_for_entities(self, keys: list[str], limit: int = 40) -> list[dict[str, Any]]:
            del keys, limit
            return [
                {
                    "fact_id": "f_bd",
                    "fact_type": "QuanSatTinhTrang",
                    "subject_key": "saubenh:bo_dua",
                    "subject_name": "Bọ dưa",
                    "trait_name": "Màu sắc",
                    "raw_value": "màu vàng nhạt",
                    "evidence": [{"unit_id": "u_bd", "page_title": "Bọ dưa", "quote": "Bọ dưa màu vàng nhạt hại dưa hấu."}],
                }
            ]

        def get_taxonomy_for_entities(self, keys: list[str]) -> list[dict[str, Any]]:
            del keys
            return []

        def get_entity_relationships(self, keys: list[str], **_kw: Any) -> list[dict[str, Any]]:
            del keys
            return [
                {"src_key": "caytrong:dua_hau", "dst_key": "saubenh:bo_dua", "src_name": "Dưa hấu", "dst_name": "Bọ dưa", "rel_type": "BI_HAI_BOI"},
            ]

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
            return {"vectors_of": {}, "transmitted_by": {}, "causes_of": {}}

        def enrich_source_excerpts(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

    app = create_app(engine=_FakeEngine(), explorer=_FakeExplorer())
    with TestClient(app) as client:
        resp = client.post(
            "/api/ask",
            json={"query": "Bọ dưa đẻ trứng trong lá đọt non chưa mở của cây dừa đúng không?", "use_local_ai": False},
        )
    assert resp.status_code == 200
    assert "chưa ghi nhận thông tin môi giới truyền bệnh" not in resp.json()["answer"]


def test_semantic_router_canonicalizes_casing_and_nfd_and_applies_r2() -> None:
    import math
    import unicodedata

    from wikicrop_kg.graph.semantic_router import (
        _canonicalize_for_router,
        _compute_unit_mean,
        _r2_project,
    )

    nfc_q = "So sánh chất lượng của các loại lúa"
    nfd_q = unicodedata.normalize("NFD", nfc_q.upper())
    assert _canonicalize_for_router(nfc_q) == _canonicalize_for_router(nfc_q.lower())
    assert _canonicalize_for_router(nfc_q) == _canonicalize_for_router(nfd_q)

    # Anisotropic cone: two nearly orthogonal signals sharing a huge common axis [10, 0, 0]
    v_a = [10.0, 1.0, 0.0]
    v_b = [10.0, 0.0, 1.0]
    raw_cos = sum(x * y for x, y in zip(v_a, v_b, strict=True)) / (
        math.sqrt(sum(x * x for x in v_a)) * math.sqrt(sum(y * y for y in v_b))
    )
    assert raw_cos > 0.98
    mu_hat = _compute_unit_mean([v_a, v_b])
    pa, pb = _r2_project(v_a, mu_hat), _r2_project(v_b, mu_hat)
    r2_cos = sum(x * y for x, y in zip(pa, pb, strict=True))
    assert r2_cos < 0.0


def test_mention_only_renders_accented_vietnamese_relation_label() -> None:
    stub_ent = {
        "entity_key": "caytrong:vu_sua",
        "label": "CayTrong",
        "ten": "Vú sữa",
        "cach_goi": [],
        "exact_match": True,
        "coverage_status": "mention_only",
        "has_dedicated_page": False,
        "fact_count": 0,
        "degree": 1,
    }
    rel = {
        "src_key": "nhomcay:cay_an_qua_nhiet_doi",
        "dst_key": "caytrong:vu_sua",
        "src_name": "Cây ăn quả nhiệt đới",
        "dst_name": "Vú sữa",
        "rel_type": "BAO_GOM",
        "src_labels": ["NhomCay"],
        "dst_labels": ["CayTrong"],
    }

    class _FakeEngine:
        def answer(self, query: str, **_kw: Any) -> dict[str, Any]:
            del query
            return {
                "mode_used": "hybrid",
                "answer": "fallback",
                "citations": [],
                "communities_used": [],
                "entities_used": ["Vú sữa"],
                "refused": False,
                "response_status": "answered",
                "context": {
                    "mode_used": "hybrid",
                    "entities": [stub_ent],
                    "facts": [],
                    "relationships": [rel],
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
            return [stub_ent]

        def get_facts_for_entities(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_taxonomy_for_entities(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_entity_relationships(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return [rel]

        def get_crop_varieties_overview(self, *_a: Any, **_kw: Any) -> None:
            return None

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
            return {"vectors_of": {}, "transmitted_by": {}, "causes_of": {}}

        def enrich_source_excerpts(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

    app = create_app(engine=_FakeEngine(), explorer=_FakeExplorer())
    with TestClient(app) as client:
        resp = client.post("/api/ask", json={"query": "cây vú sữa", "use_local_ai": False})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "mention_only"
    assert "(bao gồm)" in body["answer"]
    assert "(bao gom)" not in body["answer"]


def test_single_entity_ego_subgraph_blocks_2hop_superhub_leakage(monkeypatch: Any) -> None:
    cotton = {
        "entity_key": "caytrong:bong",
        "label": "CayTrong",
        "ten": "Bông",
        "cach_goi": ["bông vải"],
        "exact_match": True,
        "coverage_status": "full",
        "has_dedicated_page": True,
        "fact_count": 20,
        "degree": 62,
    }
    mustard = {
        "entity_key": "caytrong:cai_mu_tat_an_do",
        "label": "CayTrong",
        "ten": "Cải mù tạt Ấn Độ",
        "cach_goi": [],
        "exact_match": False,
    }
    rep = {"entity_key": "saubenh:rep", "label": "SauBenh", "ten": "rệp", "cach_goi": []}
    soy = {"entity_key": "caytrong:dau_tuong", "label": "CayTrong", "ten": "Đậu tương", "cach_goi": []}
    rels = [
        {
            "src_key": "caytrong:bong",
            "dst_key": "saubenh:rep",
            "src_name": "Bông",
            "dst_name": "rệp",
            "rel_type": "BI_HAI_BOI",
            "src_labels": ["CayTrong"],
            "dst_labels": ["SauBenh"],
        },
        {
            "src_key": "caytrong:bong",
            "dst_key": "caytrong:dau_tuong",
            "src_name": "Bông",
            "dst_name": "Đậu tương",
            "rel_type": "XEN_CANH_VOI",
            "src_labels": ["CayTrong"],
            "dst_labels": ["CayTrong"],
        },
        {
            "src_key": "caytrong:cai_mu_tat_an_do",
            "dst_key": "saubenh:rep",
            "src_name": "Cải mù tạt Ấn Độ",
            "dst_name": "rệp",
            "rel_type": "BI_HAI_BOI",
            "src_labels": ["CayTrong"],
            "dst_labels": ["SauBenh"],
        },
    ]

    # Force false-positive cross_crop_rel to prove Layer 3 structural ego-scoping still holds!
    monkeypatch.setattr(
        "wikicrop_kg.web.app.classify_query_intents_semantic",
        lambda *_a, **_kw: {"cross_crop_rel"},
    )

    class _FakeEngine:
        def answer(self, query: str, **_kw: Any) -> dict[str, Any]:
            del query
            return {
                "mode_used": "hybrid",
                "answer": "Cây bông là cây lấy sợi.",
                "citations": [],
                "communities_used": [],
                "entities_used": ["Bông"],
                "refused": False,
                "response_status": "answered",
                "context": {
                    "mode_used": "hybrid",
                    "entities": [cotton, mustard, rep, soy],
                    "facts": [
                        {
                            "fact_id": "f_b",
                            "fact_type": "QuanSatTinhTrang",
                            "subject_key": "caytrong:bong",
                            "subject_name": "Bông",
                            "trait_name": "Năng suất",
                            "raw_value": "2 tấn/ha",
                            "evidence": [{"unit_id": "u_b", "page_title": "Bông", "quote": "Bông đạt 2 tấn/ha."}],
                        }
                    ],
                    "relationships": rels,
                    "text_units": [{"unit_id": "u_b", "page_title": "Bông", "text": "Bông là cây lấy sợi."}],
                    "communities": [],
                },
            }

    class _FakeExplorer:
        driver = None
        database = "mock"

        def health_and_stats(self) -> dict[str, Any]:
            return {"neo4j_connected": True}

        def find_query_entities(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return [cotton]

        def get_facts_for_entities(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_taxonomy_for_entities(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

        def get_entity_relationships(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return rels

        def get_crop_varieties_overview(self, *_a: Any, **_kw: Any) -> None:
            return None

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
            return {"vectors_of": {}, "transmitted_by": {}, "causes_of": {}}

        def enrich_source_excerpts(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

    app = create_app(engine=_FakeEngine(), explorer=_FakeExplorer())
    with TestClient(app) as client:
        resp = client.post("/api/ask", json={"query": "cây bông", "use_local_ai": False})
    assert resp.status_code == 200
    body = resp.json()
    out_rels = body["relationships"]
    assert out_rels
    for r in out_rels:
        assert "caytrong:bong" in {r["src_key"], r["dst_key"]}
    out_keys = {e["entity_key"] for e in body["entities"]}
    assert "caytrong:cai_mu_tat_an_do" not in out_keys


def test_taxonomy_formatter_never_mixes_family_and_species_across_crops() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer

    res = format_web_answer(
        "tên các loại cây trồng trong hệ thống",
        "",
        mode_used="hybrid",
        entities=[],
        facts=[],
        relationships=[
            {
                "src_key": "caytrong:chuoi_hot",
                "src_name": "Chuối hột",
                "rel_type": "THUOC_PHAN_LOAI",
                "dst_key": "phanloaisinhhoc:musa_balbisiana",
                "dst_name": "Musa balbisiana",
            },
            {
                "src_key": "caytrong:bac_ha",
                "src_name": "Bạc hà",
                "rel_type": "THUOC_PHAN_LOAI",
                "dst_key": "phanloaisinhhoc:lamiaceae",
                "dst_name": "Lamiaceae",
            },
        ],
    )
    joined = " ".join(res["summary_paragraphs"])
    assert "Chuối hột thuộc họ Lamiaceae" not in joined


def test_global_crop_catalog_routes_to_crop_groups_overview() -> None:
    from wikicrop_kg.graph.global_analytics import classify_global_analytical_intent
    from wikicrop_kg.graph.semantic_router import clear_proto_cache, register_default_embed_fn

    def _catalog_embed(text: str) -> list[float]:
        # Deterministic dense stub mapping catalog queries to broad_overview (orthogonal to variety_list/pest_damage)
        t = text.casefold()
        if any(k in t for k in ("tên các loại cây trồng", "có những cây trồng", "liệt kê các loại cây trồng", "tổng quan các nhóm cây", "thống kê chung")):
            return [1.0, 0.0, 0.0]
        if any(k in t for k in ("đạo ôn", "sâu bệnh", "nấm bệnh")):
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]

    register_default_embed_fn(_catalog_embed)
    clear_proto_cache()
    try:
        for q in (
            "tên các loại cây trồng trong hệ thống",
            "hệ thống có những cây trồng nào",
            "liệt kê các loại cây trồng trong hệ thống",
        ):
            assert classify_global_analytical_intent(q).kind == "crop_groups_overview"
    finally:
        register_default_embed_fn(None)
        clear_proto_cache()


def test_build_plant_profile_text_supports_nested_taxonomy_rows() -> None:
    from wikicrop_kg.local_ai.premise_verifier import build_plant_profile_text

    ents = [{"entity_key": "caytrong:xoai", "label": "CayTrong", "ten": "Xoài"}]
    tax_rows = [
        {
            "entity_key": "caytrong:xoai",
            "subject_name": "Xoài",
            "crop_name": "Xoài",
            "taxa": [
                {"hop": 0, "rank": "ho", "ten": "Anacardiaceae"},
                {"hop": 0, "rank": "chi", "ten": "Mangifera"},
                {"hop": 0, "rank": "loai", "ten": "Mangifera indica"},
                {"hop": 0, "rank": "bo", "ten": "Sapindales"},
                {"hop": 0, "rank": "gioi", "ten": "Plantae"},
            ],
            "crop_groups": ["Cây ăn quả nhiệt đới"],
        }
    ]
    profile = build_plant_profile_text(ents, taxonomy_rows=tax_rows)
    assert "Hồ sơ tối giản" not in profile
    assert "nhóm: Cây ăn quả nhiệt đới" in profile
    assert "họ: Anacardiaceae" in profile
    assert "chi: Mangifera" in profile
    assert "loai: Mangifera indica" in profile
    assert "Plantae" not in profile


def test_neo4j_explorer_taxonomy_depth_at_least_8() -> None:
    from pathlib import Path

    src = Path("src/wikicrop_kg/web/neo4j_explorer.py").read_text(encoding="utf-8")
    assert "[:BAO_GOM*0..4]" not in src
    assert "[:BAO_GOM*0..8]" in src
    gq = Path("src/wikicrop_kg/graph/graphrag_query.py").read_text(encoding="utf-8")
    assert "[:BAO_GOM*0..4]" not in gq
    assert "[:BAO_GOM*0..8]" in gq


def test_answer_synced_without_raw_stt_pipe_table_dump() -> None:
    from fastapi.testclient import TestClient

    from wikicrop_kg.web.app import create_app

    crop_ent = {
        "entity_key": "caytrong:lua",
        "label": "CayTrong",
        "ten": "Lúa",
        "exact_match": True,
        "coverage_status": "full",
        "has_dedicated_page": True,
        "fact_count": 10,
    }

    class _FakeEngine:
        def answer(self, query: str, **_kw: Any) -> dict[str, Any]:
            del query
            return {
                "mode_used": "hybrid",
                "answer": "STT: 33 | Tên giống lúa: Lúa OM29 | Năng suất: 6,5 đến 9 tấn/ha",
                "citations": [],
                "communities_used": [],
                "entities_used": ["Lúa"],
                "refused": False,
                "response_status": "answered",
                "context": {
                    "mode_used": "hybrid",
                    "entities": [crop_ent],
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
            return [crop_ent]

        def get_facts_for_entities(self, keys: list[str], limit: int = 40) -> list[dict[str, Any]]:
            del keys, limit
            return []

        def get_taxonomy_for_entities(self, keys: list[str]) -> list[dict[str, Any]]:
            del keys
            return []

        def get_entity_relationships(self, keys: list[str], **_kw: Any) -> list[dict[str, Any]]:
            del keys
            return []

        def get_crop_varieties_overview(self, key: str) -> None:
            del key

        def get_crop_varieties_by_traits(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return [
                {
                    "entity_key": "giongcay:lua_st25",
                    "subject_name": "Lúa ST25",
                    "trait_family": "pham_chat_cam_quan",
                    "trait_name": "Chất lượng cơm",
                    "raw_value": "dẻo thơm ngon",
                },
                {
                    "entity_key": "giongcay:lua_om5451",
                    "subject_name": "Lúa OM5451",
                    "trait_family": "pham_chat_cam_quan",
                    "trait_name": "Chất lượng cơm",
                    "raw_value": "mềm dẻo",
                },
            ]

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
            return {"vectors_of": {}, "transmitted_by": {}, "causes": {}}

        def enrich_source_excerpts(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return []

    app = create_app(engine=_FakeEngine(), explorer=_FakeExplorer())
    with TestClient(app) as client:
        resp = client.post("/api/ask", json={"query": "so sánh chất lượng các giống lúa", "use_local_ai": False})
    assert resp.status_code == 200
    body = resp.json()
    assert "STT:" not in body["answer"]
    assert " | " not in body["answer"]
    assert body["summary_paragraphs"]
    assert body["answer"] == " ".join(body["summary_paragraphs"])


def test_kg_index_step5_hierarchy_and_active_invariants() -> None:
    import json
    from pathlib import Path

    idx = Path("data/graphrag_index_v60")
    if not (idx / "entities.jsonl").is_file():
        return
    ents = {
        e["entity_key"]: e
        for e in (json.loads(ln) for ln in (idx / "entities.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    rels = [json.loads(ln) for ln in (idx / "relationships.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    def _lbl(k: str) -> str:
        e = ents.get(k) or {}
        return str(e.get("sub_label") or e.get("label") or "")

    assert not [
        r for r in rels
        if r.get("rel_type") == "BAO_GOM"
        and _lbl(str(r.get("src_key") or "")) == "NhomCay"
        and _lbl(str(r.get("dst_key") or "")) in {"GiongCay", "PhanNhomGiong", "PhanLoaiSinhHoc"}
    ]
    assert not [
        r for r in rels
        if r.get("rel_type") == "CHUA_HOAT_CHAT"
        and r.get("src_key") == "hoatchatduongchat:benomyl"
        and r.get("dst_key") in {"hoatchatduongchat:carbendazim", "hoatchatduongchat:carbendazym"}
    ]
    assert not [
        r for r in rels
        if r.get("rel_type") == "CUNG_CAP_DUONG_CHAT"
        and r.get("src_key") == "hoatchatduongchat:kali"
        and r.get("dst_key") == "hoatchatduongchat:kali_k2o"
    ]
    nhom_dst = {
        str(r.get("dst_key") or "")
        for r in rels
        if r.get("rel_type") == "BAO_GOM" and _lbl(str(r.get("src_key") or "")) == "NhomCay"
    }
    missing_full = [
        k for k, e in ents.items()
        if _lbl(k) == "CayTrong" and e.get("coverage_status") == "full" and k not in nhom_dst
    ]
    assert missing_full == []


def test_tier2_tier3_6tier_audit_invariants() -> None:
    import json
    from collections import defaultdict
    from pathlib import Path

    idx = Path("data/graphrag_index_v60")
    if not (idx / "entities.jsonl").is_file():
        return
    ents = {
        e["entity_key"]: e
        for e in (json.loads(ln) for ln in (idx / "entities.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    rels = [json.loads(ln) for ln in (idx / "relationships.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    def _lbl(k: str) -> str:
        e = ents.get(k) or {}
        return str(e.get("sub_label") or e.get("label") or "")

    # 1. Zero disallowed CayTrong -> CayTrong BAO_GOM edges
    assert not [
        r for r in rels
        if r.get("rel_type") == "BAO_GOM"
        and _lbl(str(r.get("src_key") or "")) == "CayTrong"
        and _lbl(str(r.get("dst_key") or "")) == "CayTrong"
    ]

    # 2. PhanLoaiSinhHoc tree: no orphan non-gioi, no multi-parent
    tax_parents: dict[str, list[str]] = defaultdict(list)
    for r in rels:
        if r.get("rel_type") == "BAO_GOM" and _lbl(r["src_key"]) == "PhanLoaiSinhHoc" and _lbl(r["dst_key"]) == "PhanLoaiSinhHoc":
            tax_parents[r["dst_key"]].append(r["src_key"])
    for k, e in ents.items():
        if _lbl(k) == "PhanLoaiSinhHoc" and e.get("rank") != "gioi":
            assert len(tax_parents[k]) == 1, f"{k} parents={tax_parents[k]}"

    # 3. All 13 NhomCay populated (including nhomcay:rau_mau)
    group_kids: dict[str, int] = defaultdict(int)
    for r in rels:
        if r.get("rel_type") == "BAO_GOM" and _lbl(r["src_key"]) == "NhomCay" and _lbl(r["dst_key"]) == "CayTrong":
            group_kids[r["src_key"]] += 1
    assert len([k for k in ents if _lbl(k) == "NhomCay"]) == 13
    assert group_kids["nhomcay:rau_mau"] >= 10

    # 4. Ghost merges & Corchorus capsularis split
    for ghost in (
        "giongcay:sau_rieng_sua_hat_lep_chin_hoa",
        "giongcay:hoa_huong_duong_khong_lo",
        "giongcay:hoa_huong_duong_voi_ma_mut_nga",
        "giongcay:mu_tat_nau",
        "giongcay:chuoi_ngu",
        "giongcay:day_qua_tron",
    ):
        assert ghost not in ents
    assert "caytrong:day_qua_tron" in ents
    assert int(ents["caytrong:day_qua_tron"].get("fact_count") or 0) >= 10
    assert any(
        r["rel_type"] == "THUOC_PHAN_LOAI"
        and r["src_key"] == "caytrong:day_qua_tron"
        and r["dst_key"] == "phanloaisinhhoc:corchorus_capsularis"
        for r in rels
    )

    # 5. Zero orphan PhanNhomGiong and 100% PCR grounding on relationships
    sg_parents = {
        r["dst_key"]
        for r in rels
        if r["rel_type"] == "BAO_GOM" and _lbl(r["src_key"]) in {"CayTrong", "PhanNhomGiong"} and _lbl(r["dst_key"]) == "PhanNhomGiong"
    }
    orphan_sg = [k for k in ents if _lbl(k) == "PhanNhomGiong" and k not in sg_parents]
    assert orphan_sg == []
    ungrounded = [r for r in rels if not str(r.get("unit_id") or "").strip() or not str(r.get("quote") or "").strip()]
    assert ungrounded == []


def test_bvtv_3tier_registry_and_sft_plant_profile() -> None:
    from collections import Counter

    from wikicrop_kg.local_ai.premise_verifier import build_plant_profile_text
    from wikicrop_kg.verify.pesticide_safety_gate import (
        assess_pesticide_regulatory_status,
        format_banned_bvtv_warning,
        format_bvtv_legality_lead,
        load_bvtv_registry,
    )

    reg = load_bvtv_registry()
    tc = Counter(g.get("legal_tier") for g in (reg.get("banned_or_withdrawn") or []))
    assert tc["prohibited_annex2"] == 31
    assert tc["transitional_phase_out"] == 2
    assert tc["withdrawn_not_permitted"] == 16

    cap = assess_pesticide_regulatory_status({"fact_type": "HuongDanDacTri", "materials": ["Captan"]})
    assert cap["regulatory_status"] == "banned_or_withdrawn_vn"
    assert cap["legal_tier"] == "prohibited_annex2"
    assert "Phụ lục II" in format_banned_bvtv_warning(cap)
    assert "Phụ lục II" in format_bvtv_legality_lead(["Captan"], asks_if_banned=False)

    cb = assess_pesticide_regulatory_status({"fact_type": "HuongDanDacTri", "materials": ["Carbosulfan"]})
    assert cb["legal_tier"] == "transitional_phase_out"
    assert cb["phase_out_deadlines"].get("Carbosulfan") == "2028-02-10"
    assert "2028-02-10" in format_banned_bvtv_warning(cb)
    assert "lộ trình loại bỏ" in format_bvtv_legality_lead(["Carbosulfan"], asks_if_banned=True)
    assert "2028-02-10" in format_bvtv_legality_lead(["Carbosulfan"], asks_if_banned=True)
    assert "đã bị cấm hoặc rút" not in format_bvtv_legality_lead(["Carbosulfan"], asks_if_banned=True)

    # Zero false positives on soil/nutrient facts mentioning heavy metals in isolation
    soil_fact = {"fact_type": "QuanSatTinhTrang", "raw_value": "chứa selen và chì tự nhiên thấp", "materials": []}
    assert assess_pesticide_regulatory_status(soil_fact)["regulatory_status"] == "standard"

    # SFT-aligned single-line plant profile header
    prof = build_plant_profile_text(
        [{"entity_key": "caytrong:dua", "label": "CayTrong", "ten": "Dừa"}],
        taxonomy_rows=[
            {
                "subject_name": "Dừa",
                "crop_groups": ["Cây ăn quả nhiệt đới"],
                "taxa": [{"rank": "ho", "ten": "Arecaceae", "hop": 0}, {"rank": "loai", "ten": "Cocos nucifera", "hop": 0}],
            }
        ],
    )
    first_line = prof.splitlines()[0]
    assert first_line == "Dừa (CayTrong); họ: Arecaceae; nhóm: Cây ăn quả nhiệt đới"


def test_v71_typed_slot_delexicalization_natural_vietnamese() -> None:
    from wikicrop_kg.graph.semantic_router import delexicalize_query_with_entities

    cases = [
        ("các loại dưa hấu", [{"label": "CayTrong", "ten": "Dưa hấu"}], "các loại cây trồng này", True),
        ("các loại sầu riêng", [{"label": "CayTrong", "ten": "Sầu riêng"}], "các loại cây trồng này", True),
        ("các loại khoai lang", [{"label": "CayTrong", "ten": "Khoai lang"}], "các loại cây trồng này", True),
        ("kỹ thuật trồng dưa hấu", [{"label": "CayTrong", "ten": "Dưa hấu"}], "kỹ thuật trồng cây trồng này", True),
        ("đất trồng khoai lang", [{"label": "CayTrong", "ten": "Khoai lang"}], "đất trồng cây trồng này", True),
        ("bệnh trên cây dưa hấu", [{"label": "CayTrong", "ten": "Dưa hấu"}], "bệnh trên cây trồng này", True),
        ("cách nấu chè bưởi tại nhà", [{"label": "CayTrong", "ten": "Bưởi"}], "cách nấu chè cây trồng này tại nhà", True),
        ("tên các loại cây trồng trong hệ thống", [], "tên các loại cây trồng trong hệ thống", False),
    ]
    for q, ents, expected, exp_mask in cases:
        mq, did = delexicalize_query_with_entities(q, ents)
        assert did is exp_mask, f"{q!r}: expected did_mask={exp_mask}, got {did}"
        assert mq == expected, f"{q!r}: expected {expected!r}, got {mq!r}"
        assert "[" not in mq and "]" not in mq


def test_v71_shacl_rejects_abstract_labels_and_overloaded_bao_gom() -> None:
    from wikicrop_kg.verify.shacl_gate import validate_graph_shacl_v60

    ents = [
        {"entity_key": "caytrong:dua_hau", "label": "ThucTheCayTrong", "sub_label": "CayTrong", "ten": "Dưa hấu"},
        {"entity_key": "giaidoansinhtruong:nay_mam", "label": "GiaiDoanSinhTruong", "sub_label": "GiaiDoanSinhTruong", "ten": "Nảy mầm"},
    ]
    rels = [
        {
            "rel_type": "BAO_GOM",
            "src_key": "caytrong:dua_hau",
            "dst_key": "giaidoansinhtruong:nay_mam",
            "src_label": "CayTrong",
            "dst_label": "GiaiDoanSinhTruong",
            "quote": "Dưa hấu nảy mầm.",
            "char_start": 0,
            "char_end": 16,
        }
    ]
    res = validate_graph_shacl_v60(ents, [], rels, [])
    assert not res["passed"]
    codes = {v["code"] for v in res["violations"]}
    assert "ENTITY_LABEL_SUBLABEL_MISMATCH" in codes
    assert "DISALLOWED_EDGE_SIGNATURE" in codes


def test_v71_cap_open_profile_hub_edges_preserves_facets_and_caps_hairball() -> None:
    from wikicrop_kg.web.app import _cap_open_profile_hub_edges

    edges = [
        {"src_key": "caytrong:dua_hau", "rel_type": "THUOC_PHAN_LOAI", "dst_key": "phanloaisinhhoc:cucurbitaceae", "dst_labels": ["PhanLoaiSinhHoc"], "dst_name": "Cucurbitaceae"},
        *[
            {"src_key": "caytrong:dua_hau", "rel_type": "SU_DUNG_VAT_TU", "dst_key": f"sanphamvattu:m{i}", "dst_labels": ["SanPhamVatTu"], "dst_name": f"Vat tu {i}"}
            for i in range(50)
        ],
        *[
            {"src_key": "caytrong:dua_hau", "rel_type": "BI_HAI_BOI", "dst_key": f"saubenh:p{i}", "dst_labels": ["SauBenh"], "dst_name": f"Benh {i}"}
            for i in range(15)
        ],
        *[
            {"src_key": "caytrong:dua_hau", "rel_type": "BAO_GOM", "dst_key": f"giongcay:v{i}", "dst_labels": ["GiongCay"], "dst_name": f"Giong {i}"}
            for i in range(10)
        ],
    ]
    capped = _cap_open_profile_hub_edges(edges, "caytrong:dua_hau", max_per_facet=5, max_total=32)
    assert len(capped) <= 32
    assert any(r["rel_type"] == "THUOC_PHAN_LOAI" for r in capped)
    assert sum(1 for r in capped if r["rel_type"] == "SU_DUNG_VAT_TU") <= 3
    assert sum(1 for r in capped if r["rel_type"] == "BI_HAI_BOI") <= 6
    assert sum(1 for r in capped if r["rel_type"] == "BAO_GOM") <= 6


def test_v71_season_cultivation_prioritizes_buoc_canh_tac_nary_facts() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer

    ents = [{"entity_key": "caytrong:dua_hau", "label": "CayTrong", "ten": "Dưa hấu", "exact_match": True}]
    facts = [
        {
            "fact_id": "bct:1",
            "fact_type": "BuocCanhTac",
            "subject_key": "caytrong:dua_hau",
            "subject_name": "Dưa hấu",
            "phase": "lam_dat",
            "summary": "Đất trồng dưa hấu cần cày bừa kỹ, lên luống cao 25-30 cm và thoát nước tốt.",
            "evidence": [{"unit_id": "u1", "page_title": "Dưa hấu", "quote": "lên luống cao 25-30 cm"}],
        },
        {
            "fact_id": "bct:2",
            "fact_type": "BuocCanhTac",
            "subject_key": "caytrong:dua_hau",
            "subject_name": "Dưa hấu",
            "phase": "bon_phan",
            "summary": "Bón lót phân chuồng hoai mục kết hợp lân trước khi phủ màng nilon.",
            "evidence": [{"unit_id": "u2", "page_title": "Dưa hấu", "quote": "Bón lót phân chuồng hoai mục"}],
        },
    ]
    out = format_web_answer(
        "kỹ thuật trồng dưa hấu",
        "Nhiều giống dưa hấu có thể cho quả trưởng thành trong vòng 100 ngày.",
        facts=facts,
        entities=ents,
        relationships=[],
        text_units=[],
    )
    first_para = (out.get("summary_paragraphs") or [""])[0]
    assert "kỹ thuật canh tác Dưa hấu" in first_para
    assert "lên luống cao 25-30 cm" in first_para
    assert "phân chuồng hoai mục" in first_para


def test_v72_non_overlapping_longest_span_suppresses_cross_boundary_collision() -> None:
    from wikicrop_kg.web.app import _resolve_query_focus_entities

    # Exact user screenshot failure: "gốc đồng" straddles "nguồn [gốc đồng] bằng sông cửu long"
    ents = [
        {
            "entity_key": "hoatchatduongchat:goc_dong",
            "label": "HoatChatDuongChat",
            "ten": "Gốc đồng",
            "cach_goi": [],
        },
        {
            "entity_key": "diadanh:dong_bang_song_cuu_long",
            "label": "DiaDanh",
            "ten": "Đồng bằng sông Cửu Long",
            "cach_goi": ["ĐBSCL", "vùng ĐBSCL"],
        },
        {
            "entity_key": "sanphamvattu:giong",
            "label": "SanPhamVatTu",
            "ten": "giống",
            "cach_goi": [],
        },
    ]
    focus = _resolve_query_focus_entities("các giống cây có nguồn gốc đồng bằng sông cửu long", ents)
    assert focus["primary_entity_key"] == "diadanh:dong_bang_song_cuu_long"
    assert not focus["exact_mats"]
    assert "hoatchatduongchat:goc_dong" in focus["dropped_keys"]


def test_v72_non_overlapping_span_handles_family_and_institute() -> None:
    from wikicrop_kg.web.app import _resolve_query_focus_entities

    fam_ents = [
        {"entity_key": "phanloaisinhhoc:rutaceae", "label": "PhanLoaiSinhHoc", "ten": "Rutaceae", "cach_goi": ["họ Cam"]},
        {"entity_key": "caytrong:cam", "label": "CayTrong", "ten": "Cam", "cach_goi": []},
    ]
    focus_fam = _resolve_query_focus_entities("các cây trồng thuộc họ Cam", fam_ents)
    assert focus_fam["primary_entity_key"] == "phanloaisinhhoc:rutaceae"
    assert not focus_fam["exact_crops"]

    inst_ents = [
        {
            "entity_key": "tacgiadonvi:vien_lua_dong_bang_song_cuu_long",
            "label": "TacGiaDonVi",
            "ten": "Viện Lúa Đồng Bằng Sông Cửu Long",
            "cach_goi": ["Viện Lúa ĐBSCL", "CLRRI"],
        },
        {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": []},
        {"entity_key": "diadanh:dong_bang_song_cuu_long", "label": "DiaDanh", "ten": "Đồng bằng sông Cửu Long", "cach_goi": ["ĐBSCL"]},
    ]
    focus_inst = _resolve_query_focus_entities("các giống do Viện Lúa Đồng bằng sông Cửu Long chọn tạo", inst_ents)
    assert focus_inst["primary_entity_key"] == "tacgiadonvi:vien_lua_dong_bang_song_cuu_long"
    assert not focus_inst["exact_crops"]


def test_v72_delexicalize_supports_diadanh_and_tacgiadonvi() -> None:
    from wikicrop_kg.graph.semantic_router import delexicalize_query_with_entities

    q_loc, changed_loc = delexicalize_query_with_entities(
        "các giống cây có nguồn gốc vùng Đồng bằng sông Cửu Long",
        [{"label": "DiaDanh", "ten": "Đồng bằng sông Cửu Long", "cach_goi": ["ĐBSCL"]}],
    )
    assert changed_loc is True
    assert "địa phương này" in q_loc
    assert "đồng bằng sông cửu long" not in q_loc

    q_auth, changed_auth = delexicalize_query_with_entities(
        "các giống do Viện Lúa ĐBSCL chọn tạo",
        [{"label": "TacGiaDonVi", "ten": "Viện Lúa Đồng Bằng Sông Cửu Long", "cach_goi": ["Viện Lúa ĐBSCL"]}],
    )
    assert changed_auth is True
    assert "đơn vị tác giả này" in q_auth


def test_v72_relation_partitioned_inverse_formatters() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer

    loc_out = format_web_answer(
        "các giống cây có nguồn gốc đồng bằng sông cửu long",
        "",
        location_members={
            "locations": [{
                "location_key": "diadanh:dong_bang_song_cuu_long",
                "location_name": "Đồng bằng sông Cửu Long",
                "sub_locations": ["Sóc Trăng", "Bến Tre"],
            }],
            "crop_filter_names": [],
            "origin_plants": [
                {
                    "plant_key": "giongcay:lua_st25",
                    "plant_name": "Lúa ST25",
                    "plant_label": "GiongCay",
                    "parent_crop_name": "Lúa",
                    "loc_name": "Đồng bằng sông Cửu Long",
                    "sub_location_name": "Sóc Trăng",
                }
            ],
            "adapted_plants": [
                {
                    "plant_key": "giongcay:buoi_nam_roi",
                    "plant_name": "Bưởi Năm Roi",
                    "plant_label": "GiongCay",
                    "parent_crop_name": "Bưởi",
                    "loc_name": "Đồng bằng sông Cửu Long",
                    "sub_location_name": "Đồng bằng sông Cửu Long",
                }
            ],
            "pest_occurrences": [],
        },
    )
    assert "nguồn gốc / xuất xứ" in loc_out["summary_paragraphs"][0].lower()
    assert "Lúa ST25 (Sóc Trăng)" in loc_out["summary_paragraphs"][0]
    assert "thích nghi" in loc_out["summary_paragraphs"][1].lower()
    assert {sp["label"] for sp in loc_out["key_specs"]} == {"Nguồn gốc / Xuất xứ", "Thích nghi / Trồng phổ biến"}

    auth_out = format_web_answer(
        "các giống do Hồ Quang Cua chọn tạo",
        "",
        author_members={
            "authors": [{"author_key": "tacgiadonvi:ho_quang_cua", "author_name": "Hồ Quang Cua", "sub_authors": []}],
            "crop_filter_names": [],
            "bred_plants": [
                {"plant_key": "giongcay:lua_st25", "plant_name": "Lúa ST25", "plant_label": "GiongCay", "parent_crop_name": "Lúa", "author_name": "Hồ Quang Cua", "sub_author_name": "Hồ Quang Cua"},
            ],
        },
    )
    assert "Hồ Quang Cua" in auth_out["summary_paragraphs"][0]
    assert "Lúa ST25" in auth_out["summary_paragraphs"][0]

    tax_out = format_web_answer(
        "loài Musa × paradisiaca gồm những giống nào",
        "",
        taxon_members=[
            {
                "taxon_key": "phanloaisinhhoc:musa_paradisiaca",
                "taxon_name": "Musa × paradisiaca",
                "taxon_rank": "loai",
                "taxon_aliases": [],
                "crop_key": "",
                "crop_name": "",
                "variety_count": 1,
                "sample_varieties": ["Chuối xiêm"],
                "subtaxa": [],
                "direct_varieties": [{"variety_key": "giongcay:chuoi_xiem", "variety_name": "Chuối xiêm", "label": "GiongCay"}],
                "pest_members": [],
            }
        ],
    )
    assert "Chuối xiêm" in tax_out["summary_paragraphs"][0]

    env_out = format_web_answer(
        "cây trồng nào nhạy cảm với ngập úng",
        "",
        env_members={
            "conditions": [{"env_key": "dieukienmoitruong:ngap_ung", "env_name": "ngập úng"}],
            "suitable_plants": [{"plant_name": "Lúa", "plant_label": "CayTrong", "env_name": "ngập úng", "rel_type": "THICH_HOP_VOI"}],
            "sensitive_plants": [{"plant_name": "Đu đủ", "plant_label": "CayTrong", "env_name": "ngập úng", "rel_type": "NHAY_CAM_VOI"}],
        },
    )
    assert "nhạy cảm" in env_out["summary_paragraphs"][0].lower()
    assert "Đu đủ" in env_out["summary_paragraphs"][0]
    assert "Lúa" in env_out["summary_paragraphs"][1]

    use_out = format_web_answer(
        "cây trồng nào dùng để lấy dầu",
        "",
        use_members={
            "uses": [{"use_key": "congdungsanpham:lay_dau", "use_name": "Lấy dầu"}],
            "plants": [{"plant_name": "Lạc", "plant_label": "CayTrong", "use_name": "Lấy dầu"}],
        },
    )
    assert "Lạc" in use_out["summary_paragraphs"][0]

    sym_out = format_web_answer(
        "triệu chứng lá bị cháy là bệnh gì",
        "",
        symptom_members={
            "symptoms": [{"symptom_key": "trieuchung:la_bi_chay", "symptom_name": "Lá bị cháy"}],
            "linked_pests": [{"entity_name": "Bệnh cháy lá", "entity_label": "SauBenh", "symptom_name": "Lá bị cháy", "host_crops": ["Lúa"]}],
            "linked_plants": [],
        },
    )
    assert "Bệnh cháy lá" in sym_out["summary_paragraphs"][0]


def test_v72_rootstock_query_formats_rel_safe_filter() -> None:
    import inspect

    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    src = inspect.getsource(Neo4jExplorer.get_rootstock_relations_for_group_keys)
    assert 'f"""' in src


def test_v72_fuzzy_match_rejects_short_dissimilar_cultivar_code() -> None:
    from wikicrop_kg.web.answer_formatter import fuzzy_match_entity_in_query

    rvt = {"entity_key": "giongcay:lua_rvt", "label": "GiongCay", "ten": "Lúa RVT", "cach_goi": ["Giống lúa RVT", "RVT"]}
    assert fuzzy_match_entity_in_query("các giống lúa do Hồ Quang Cua chọn tạo", rvt) is None
    # Real 1-typo fuzzy match must still work
    buoi = {"entity_key": "giongcay:buoi_da_xanh", "label": "GiongCay", "ten": "Bưởi da xanh", "cach_goi": []}
    assert fuzzy_match_entity_in_query("kỹ thuật trồng bước da xanh", buoi) is not None


def test_v72_vi_input_norm_handles_hybrid_multiplication_sign() -> None:
    from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input

    res = normalize_vietnamese_input("loài Musa × paradisiaca gồm những giống nào", {"musa × paradisiaca": "Musa × paradisiaca"})
    assert "musa" in res.lower()


def test_v72_mask_vi_compound_homonyms_preserves_char_offsets() -> None:
    from wikicrop_kg.graph.graphrag_index import mask_vi_compound_homonyms

    s = "liệt kê các loại bệnh của lúa st25"
    masked = mask_vi_compound_homonyms(s)
    assert len(masked) == len(s)
    assert masked.index("lúa") == s.index("lúa")
    assert masked.index("st25") == s.index("st25")


def test_v72_trait_groups_typed_slot_symmetry_and_routing() -> None:
    from wikicrop_kg.graph.semantic_router import (
        detect_recommendation_traits_semantic,
        load_router_config,
    )

    cfg = load_router_config()
    tg = cfg.get("trait_groups") or {}
    for pos_group in ("pham_chat_cam_quan", "nang_suat", "thoi_gian_sinh_truong", "chong_chiu_moi_truong", "khang_sau_benh"):
        protos = [str(p) for p in (tg.get(pos_group) or [])]
        assert any("cây trồng này" in p for p in protos), f"{pos_group} missing typed-slot prototypes"
    assert "pham_chat_cam_quan" in detect_recommendation_traits_semantic(
        "so sánh chất lượng các loại lúa",
        entities=[{"label": "CayTrong", "ten": "Lúa"}],
    )
    assert "pham_chat_cam_quan" in detect_recommendation_traits_semantic(
        "giống lúa nào ngon nhất",
        entities=[{"label": "CayTrong", "ten": "Lúa"}],
    )
    multi = set(
        detect_recommendation_traits_semantic(
            "giống lúa ngắn ngày chịu mặn năng suất cao",
            entities=[{"label": "CayTrong", "ten": "Lúa"}],
        )
    )
    assert {"thoi_gian_sinh_truong", "chong_chiu_moi_truong", "nang_suat"}.issubset(multi)


def test_v722_fuzzy_exact_first_blocks_false_2word_matches() -> None:
    from wikicrop_kg.web.answer_formatter import fuzzy_match_entity_in_query
    from wikicrop_kg.web.app import _resolve_query_focus_entities

    xoai_tuong = {"entity_key": "giongcay:xoai_tuong", "label": "GiongCay", "ten": "Xoài tượng", "cach_goi": []}
    xoai = {"entity_key": "caytrong:xoai", "label": "CayTrong", "ten": "Xoài", "cach_goi": []}
    assert fuzzy_match_entity_in_query("các giống xoài trong hệ thống", xoai_tuong) is None
    f_xoai = _resolve_query_focus_entities("các giống xoài trong hệ thống", [xoai_tuong, xoai])
    assert [e["entity_key"] for e in f_xoai["exact_crops"]] == ["caytrong:xoai"]
    assert f_xoai["exact_vars"] == []

    buoi_chung = {"entity_key": "giongcay:buoi_chung", "label": "GiongCay", "ten": "Bưởi chưng", "cach_goi": []}
    buoi = {"entity_key": "caytrong:buoi", "label": "CayTrong", "ten": "Bưởi", "cach_goi": []}
    assert fuzzy_match_entity_in_query("bưởi cung cấp dưỡng chất gì", buoi_chung) is None
    f_buoi = _resolve_query_focus_entities("bưởi cung cấp dưỡng chất gì", [buoi_chung, buoi])
    assert [e["entity_key"] for e in f_buoi["exact_crops"]] == ["caytrong:buoi"]
    assert f_buoi["exact_vars"] == []


def test_v722_rare_and_forward_relation_emitters() -> None:
    from wikicrop_kg.web.answer_formatter import (
        _format_author_overview,
        _format_concept_overview,
        format_web_answer,
    )

    # PS-04: CO_TRIEU_CHUNG
    res_sym = format_web_answer(
        "sâu vẽ bùa có triệu chứng gì",
        "",
        mode_used="hybrid",
        entities=[{"entity_key": "saubenh:sau_ve_bua", "label": "SauBenh", "ten": "Sâu vẽ bùa"}],
        relationships=[
            {"src_key": "caytrong:buoi", "src_name": "Bưởi", "rel_type": "BI_HAI_BOI", "dst_key": "saubenh:sau_ve_bua", "dst_name": "Sâu vẽ bùa"},
            {"src_key": "saubenh:sau_ve_bua", "src_name": "Sâu vẽ bùa", "rel_type": "CO_TRIEU_CHUNG", "dst_key": "tc:1", "dst_name": "Đường hầm ngoằn ngoèo trên lá"},
        ],
    )
    assert "đường hầm ngoằn ngoèo" in " ".join(res_sym["summary_paragraphs"]).lower()

    # PS-07 / PS-08: CO_KY_CHU_PHU
    res_sec = format_web_answer(
        "bệnh lùn xoắn lá có ký chủ phụ nào",
        "",
        mode_used="hybrid",
        entities=[{"entity_key": "saubenh:benh_lun_xoan_la", "label": "SauBenh", "ten": "Bệnh lùn xoắn lá"}],
        relationships=[
            {"src_key": "saubenh:benh_lun_xoan_la", "src_name": "Bệnh lùn xoắn lá", "rel_type": "CO_KY_CHU_PHU", "dst_key": "caytrong:co_long_vuc", "dst_name": "Cỏ lồng vực"},
        ],
    )
    assert "cỏ lồng vực" in " ".join(res_sec["summary_paragraphs"]).lower()

    # PS-10: PHAT_SINH_TAI
    res_ps = format_web_answer(
        "sâu đục thân bướm hai chấm phát sinh tại vùng nào",
        "",
        mode_used="hybrid",
        entities=[{"entity_key": "saubenh:sdt", "label": "SauBenh", "ten": "Sâu đục thân bướm hai chấm"}],
        relationships=[
            {"src_key": "saubenh:sdt", "src_name": "Sâu đục thân bướm hai chấm", "rel_type": "PHAT_SINH_TAI", "dst_key": "diadanh:mien_nam", "dst_name": "Miền Nam"},
        ],
    )
    assert "miền nam" in " ".join(res_ps["summary_paragraphs"]).lower()

    # AG-07: HO_TRO_CHAN_GIO must NOT emit LAM_GOC_GHEP_CHO
    res_cg = format_web_answer(
        "cây nào hỗ trợ chắn gió cho bưởi",
        "",
        mode_used="local",
        entities=[{"entity_key": "caytrong:buoi", "label": "CayTrong", "ten": "Bưởi"}],
        relationships=[
            {"src_key": "giongcay:buoi_do", "src_name": "Bưởi Đỏ", "rel_type": "LAM_GOC_GHEP_CHO", "dst_key": "caytrong:buoi", "dst_name": "Bưởi"},
            {"src_key": "caytrong:binh_linh", "src_name": "Bình linh", "rel_type": "HO_TRO_CHAN_GIO", "dst_key": "caytrong:buoi", "dst_name": "Bưởi"},
        ],
    )
    txt_cg = " ".join(res_cg["summary_paragraphs"]).lower()
    assert "bình linh" in txt_cg and "gốc ghép" not in txt_cg

    # AG-08: DOI_CHUNG_VOI & AG-09: KE_NHIEM
    res_dc = format_web_answer(
        "bưởi da xanh đối chứng với giống bưởi nào",
        "",
        mode_used="hybrid",
        entities=[{"entity_key": "giongcay:buoi_da_xanh", "label": "GiongCay", "ten": "Bưởi da xanh"}],
        relationships=[
            {"src_key": "giongcay:buoi_da_xanh", "src_name": "Bưởi da xanh", "rel_type": "DOI_CHUNG_VOI", "dst_key": "giongcay:buoi_nam_roi", "dst_name": "Bưởi Năm Roi"},
        ],
    )
    assert "bưởi năm roi" in " ".join(res_dc["summary_paragraphs"]).lower()

    res_kn = format_web_answer(
        "giống lúa mì nào kế nhiệm Lúa mì Marquis",
        "",
        mode_used="local",
        entities=[{"entity_key": "giongcay:lua_mi_marquis", "label": "GiongCay", "ten": "Lúa mì Marquis"}],
        relationships=[
            {"src_key": "giongcay:thatcher", "src_name": "Thatcher", "rel_type": "KE_NHIEM", "dst_key": "giongcay:lua_mi_marquis", "dst_name": "Lúa mì Marquis"},
        ],
    )
    assert "thatcher" in " ".join(res_kn["summary_paragraphs"]).lower()

    # Forward attributes: NHAY_CAM_VOI, CO_TAI_NGUYEN_GEN, CO_BO_PHAN, CO_GIAI_DOAN, CUNG_CAP_DUONG_CHAT
    res_fwd = format_web_answer(
        "cây lúa có tài nguyên gen nào",
        "",
        mode_used="local",
        entities=[{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"}],
        relationships=[
            {"src_key": "caytrong:lua", "src_name": "Lúa", "rel_type": "CO_TAI_NGUYEN_GEN", "dst_key": "tainguyengen:sh4", "dst_name": "sh4"},
        ],
    )
    assert "sh4" in " ".join(res_fwd["summary_paragraphs"]).lower()

    # RL-07 concept overview
    co_res = _format_concept_overview(
        "giai đoạn khi cây ra hoa cần lưu ý gì",
        {
            "concepts": [{"concept_key": "giaidoansinhtruong:khi_cay_ra_hoa", "concept_label": "GiaiDoanSinhTruong", "concept_name": "Khi cây ra hoa"}],
            "linked_entities": [{"linked_key": "caytrong:dua_hau", "linked_name": "Dưa hấu", "concept_name": "Khi cây ra hoa"}],
            "stage_facts": [],
        },
    )
    assert co_res is not None and "dưa hấu" in " ".join(co_res[0]).lower()

    # MH-03 author x pest overview
    au_res = _format_author_overview(
        "các giống lúa của Viện Lúa ĐBSCL kháng đạo ôn",
        {
            "authors": [{"author_key": "a:1", "author_name": "Viện Lúa ĐBSCL"}],
            "crop_filter_names": ["Lúa"],
            "pest_filter_names": ["Bệnh đạo ôn"],
            "bred_plants": [{"plant_key": "v:1", "plant_name": "Lúa OM5451", "author_name": "Viện Lúa ĐBSCL", "sub_author_name": ""}],
            "resistant_plants": [{"plant_key": "v:1", "plant_name": "Lúa OM5451", "author_name": "Viện Lúa ĐBSCL", "sub_author_name": ""}],
            "susceptible_plants": [],
        },
    )
    assert au_res is not None and "om5451" in " ".join(au_res[0]).lower() and "đạo ôn" in " ".join(au_res[0]).lower()


def test_v722_vi_input_norm_no_fuzzy_ascii_on_accented_spans() -> None:
    from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input

    amap = {
        "xoai tuong": "Xoài tượng",
        "buoi chung": "Bưởi chưng",
        "xoai": "Xoài",
        "buoi": "Bưởi",
    }
    res_c06 = normalize_vietnamese_input("các giống xoài trong hệ thống", amap)
    assert "tượng" not in res_c06.lower()
    assert "xoài trong" in res_c06.lower()

    res_us04 = normalize_vietnamese_input("bưởi cung cấp dưỡng chất gì", amap)
    assert "chưng" not in res_us04.lower()
    assert "bưởi cung" in res_us04.lower()








