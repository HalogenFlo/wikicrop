"""Regression tests for v5.4 <-> v6.0/v7.0 schema-drift audit fixes (F-01 -> F-13)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from wikicrop_kg.cli import _cmd_ask
from wikicrop_kg.graph.global_analytics import (
    GlobalAnalyticalIntent,
    _extract_extrema_value_and_unit,
    execute_global_analytics_local,
)
from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex, resolve_manifest_embedding_config
from wikicrop_kg.graph.queries import QUERY_VARIETY_BY_TRAIT_RANGE
from wikicrop_kg.retrieval.engine import UnifiedRetrievalEngine, _fact_text
from wikicrop_kg.verify.pesticide_safety_gate import (
    assess_pesticide_regulatory_status,
    check_pesticide_safety,
)
from wikicrop_kg.verify.shacl_gate import validate_graph_shacl_v60
from wikicrop_kg.web.answer_formatter import _numeric_yield_score

_V60_DIR = Path("data/graphrag_index_v60")


def test_resolve_manifest_embedding_config_v60_and_v5x() -> None:
    v60_manifest = json.loads((_V60_DIR / "manifest.json").read_text(encoding="utf-8"))
    backend, model, dim = resolve_manifest_embedding_config(v60_manifest)
    assert backend.startswith("transformers:")
    assert "multilingual-e5-small" in model
    assert dim == 384

    v5_manifest = {
        "embedding_backend": "transformers:intfloat/multilingual-e5-small",
        "embedding_model": "intfloat/multilingual-e5-small",
        "embedding_dim": 384,
    }
    assert resolve_manifest_embedding_config(v5_manifest) == (
        "transformers:intfloat/multilingual-e5-small",
        "intfloat/multilingual-e5-small",
        384,
    )

    assert resolve_manifest_embedding_config({}, default_backend="hash", default_dim=256) == (
        "hash",
        "",
        256,
    )


def test_canonical_numeric_values_in_extrema_queries_and_yield_score() -> None:
    # 28 tuần -> 196 ngày; must prefer canonical_value_min/max over raw gia_tri_min/max
    obs_weeks = {
        "fact_id": "obs:1",
        "fact_type": "QuanSatTinhTrang",
        "subject_key": "giongcay:a",
        "subject_name": "Giống A",
        "trait_name": "Thời gian sinh trưởng",
        "trait_family": "thoi_gian_sinh_truong",
        "raw_value": "28-29",
        "unit_raw": "tuần",
        "gia_tri_min": 28.0,
        "gia_tri_max": 29.0,
        "canonical_value_min": 196.0,
        "canonical_value_max": 203.0,
        "canonical_unit": "ngày",
        "evidence": [{"unit_id": "u:1:0000", "page_title": "Giống A", "quote": "28-29 tuần"}],
    }
    obs_days = {
        "fact_id": "obs:2",
        "fact_type": "QuanSatTinhTrang",
        "subject_key": "giongcay:b",
        "subject_name": "Giống B",
        "trait_name": "Thời gian sinh trưởng",
        "trait_family": "thoi_gian_sinh_truong",
        "raw_value": "90",
        "unit_raw": "ngày",
        "gia_tri_min": 90.0,
        "gia_tri_max": 90.0,
        "canonical_value_min": 90.0,
        "canonical_value_max": 90.0,
        "canonical_unit": "ngày",
        "evidence": [{"unit_id": "u:2:0000", "page_title": "Giống B", "quote": "90 ngày"}],
    }
    assert _extract_extrema_value_and_unit(obs_weeks, want_min=True) == (196.0, "ngày")

    fake_idx = SimpleNamespace(
        entities=[],
        relationships=[],
        facts=[obs_weeks, obs_days],
        text_units=[],
    )

    res = execute_global_analytics_local(
        fake_idx,
        GlobalAnalyticalIntent(kind="quantitative_extrema", metric_focus="thoi_gian_sinh_truong"),
        "Giống nào có thời gian sinh trưởng ngắn nhất?",
        limit=2,
    )
    assert res["ranked_items"][0]["ten"] == "Giống B"
    assert res["ranked_items"][0]["count"] == 90.0
    assert res["ranked_items"][1]["ten"] == "Giống A"
    assert res["ranked_items"][1]["count"] == 196.0

    # Yield: 85 tạ/ha -> 8.5 tấn/ha (must NOT return 85.0 or 0.85)
    yield_ta = {
        "gia_tri_min": 80.0,
        "gia_tri_max": 85.0,
        "unit_raw": "tạ/ha",
        "raw_value": "80-85",
        "canonical_value_min": 8.0,
        "canonical_value_max": 8.5,
        "canonical_unit": "tấn/ha",
    }
    assert _numeric_yield_score(yield_ta) == 8.5
    assert "canonical_value_max" in QUERY_VARIETY_BY_TRAIT_RANGE
    assert "canonical_value_min" in QUERY_VARIETY_BY_TRAIT_RANGE


def test_global_analytics_local_reads_top_level_rel_provenance() -> None:
    fake_idx = SimpleNamespace(
        entities=[
            {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"},
            {"entity_key": "phanloaisinhhoc:poaceae", "label": "PhanLoaiSinhHoc", "ten": "Poaceae", "rank": "ho", "is_plant": True},
        ],
        relationships=[
            {
                "src_key": "caytrong:lua",
                "src_label": "CayTrong",
                "src_name": "Lúa",
                "rel_type": "THUOC_PHAN_LOAI",
                "dst_key": "phanloaisinhhoc:poaceae",
                "dst_label": "PhanLoaiSinhHoc",
                "dst_name": "Poaceae",
                "unit_id": "u:10:0000",
                "quote": "Lúa thuộc họ Poaceae",
            }
        ],
        facts=[],
        text_units=[],
    )

    res = execute_global_analytics_local(
        fake_idx,
        GlobalAnalyticalIntent(kind="taxonomy_ranking", sub_filter="ho"),
        "Họ thực vật nào có nhiều cây trồng nhất?",
        limit=5,
    )
    assert res["ranked_items"][0]["evidence"][0]["unit_id"] == "u:10:0000"


def test_shacl_gate_ignores_phanloaisinhhoc_plantae_bridge() -> None:
    entities = [
        {"entity_key": "phanloaisinhhoc:plantae", "sub_label": "PhanLoaiSinhHoc", "ten": "Plantae"},
        {"entity_key": "caytrong:a", "sub_label": "CayTrong", "ten": "Cây A"},
        {"entity_key": "caytrong:b", "sub_label": "CayTrong", "ten": "Cây B"},
    ]
    relationships = [
        {
            "src_key": "caytrong:a",
            "dst_key": "phanloaisinhhoc:plantae",
            "rel_type": "THUOC_PHAN_LOAI",
            "unit_id": "u:1:0000",
            "quote": "q",
            "char_start": 0,
            "char_end": 1,
        },
        {
            "src_key": "caytrong:b",
            "dst_key": "phanloaisinhhoc:plantae",
            "rel_type": "THUOC_PHAN_LOAI",
            "unit_id": "u:1:0000",
            "quote": "q",
            "char_start": 0,
            "char_end": 1,
        },
    ]
    communities = [
        {"community_key": "c:l1:0", "level": 1, "member_keys": ["caytrong:a", "caytrong:b"], "tieu_de": "Nhóm", "tom_tat": "Tóm tắt"},
    ]
    report = validate_graph_shacl_v60(
        entities=entities,
        relationships=relationships,
        facts=[],
        communities=communities,
    )
    assert any(
        v["code"] == "COMMUNITY_HIERARCHY_VIOLATION" and "internally disconnected" in v.get("message", "")
        for v in report["violations"]
    )


def test_unified_engine_v60_title_anchors_family_and_canonical_bm25() -> None:
    eng = UnifiedRetrievalEngine.from_index_dir(_V60_DIR, use_dense=False)
    ded_ents = [e for e in eng.entities if e.get("dedicated_page_id") is not None]
    assert len(ded_ents) >= 390
    matched = sum(
        1 for e in ded_ents if int(e["dedicated_page_id"]) in eng._title_page_ids.get(e["entity_key"], set())
    )
    assert matched == len(ded_ents)

    # Plant profile recovers v6.0 family via rank == "ho"
    buoi = eng.entity_by_key.get("giongcay:buoi_da_xanh")
    assert buoi is not None
    profile = eng._build_plant_profile_for_verifier([buoi])
    assert "Rutaceae" in profile

    # Canonical value + unit appear in BM25 fact text
    txt = _fact_text(
        {
            "fact_type": "QuanSatTinhTrang",
            "subject_name": "Ngô",
            "trait_name": "Thời gian thu hoạch",
            "raw_value": "28-29",
            "unit_raw": "tuần",
            "canonical_value_min": 196.0,
            "canonical_value_max": 203.0,
            "canonical_unit": "ngày",
        },
        {},
    )
    assert "196-203 ngày" in txt


def test_pesticide_safety_gate_accepts_v60_key_fields() -> None:
    fact = {
        "fact_type": "HuongDanDacTri",
        "target_pest_keys": ["saubenh:benh_kho_van"],
        "active_ingredient_keys": ["hoatchatduongchat:paraquat"],
        "materials": [],
        "concept_keys": [],
    }
    reg = assess_pesticide_regulatory_status(fact)
    assert reg["regulatory_status"] == "banned_or_withdrawn_vn"
    allowed, findings = check_pesticide_safety(fact)
    assert allowed is True
    assert any(f["code"] == "BANNED_OR_WITHDRAWN_VN_PESTICIDE" for f in findings)


def test_cli_ask_defaults_to_v60_index(monkeypatch: Any) -> None:
    import argparse

    captured: dict[str, Path] = {}

    class _DummyIndex(LocalGraphRAGIndex):
        def __init__(self, index_dir: Path) -> None:
            captured["index_dir"] = index_dir
            raise FileNotFoundError("stop_early")

    monkeypatch.setattr("wikicrop_kg.cli.LocalGraphRAGIndex", _DummyIndex)
    args = argparse.Namespace(
        query="Bưởi da xanh",
        source="local-index",
        index_dir=None,
        mode="auto",
        top_k=0,
        retrieval_only=True,
    )
    rc = _cmd_ask(args)
    assert rc == 1
    assert captured["index_dir"].name == "graphrag_index_v60"


def test_v60_index_passes_shacl_without_plantae_bridge() -> None:
    def _ld(name: str) -> list[dict[str, Any]]:
        return [json.loads(ln) for ln in (_V60_DIR / name).read_text(encoding="utf-8").splitlines() if ln.strip()]

    report = validate_graph_shacl_v60(
        entities=_ld("entities.jsonl"),
        facts=_ld("facts.jsonl"),
        relationships=_ld("relationships.jsonl"),
        communities=_ld("communities.jsonl"),
    )
    assert report["passed"] is True
    assert report["violations"] == []
