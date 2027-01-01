"""Regression tests for WikiCrop-KG v7.6 root-cause KG construction & query routing fixes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Self

import numpy as np
import pytest
from fastapi.testclient import TestClient

from wikicrop_kg.core.contracts_v7 import ResponseStatus
from wikicrop_kg.graph.embeddings import LocalTransformersEmbedder
from wikicrop_kg.graph.global_analytics import (
    GlobalAnalyticalIntent,
    classify_global_analytical_intent,
    execute_global_analytics_local,
)
from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex
from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG, _has_unmatched_cultivar_code
from wikicrop_kg.graph.semantic_router import (
    _canonicalize_for_router,
    clear_proto_cache,
    load_router_config,
    register_default_embed_fn,
)
from wikicrop_kg.graph.synthesizer import OfflineEvidenceSynthesizer
from wikicrop_kg.retrieval.engine import UnifiedRetrievalEngine
from wikicrop_kg.verify.shacl_gate import validate_graph_shacl_v60
from wikicrop_kg.web.answer_formatter import _extract_ordered_target_subjects, _is_subject_in_scope
from wikicrop_kg.web.app import _check_kg_taxonomy_premise_contradiction, create_app
from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

_V60_DIR = Path("data/graphrag_index_v60")


class _NullSLMBackend:
    def is_available(self) -> bool:
        return False

    def status(self) -> dict[str, Any]:
        return {"enabled": False, "available": False, "fallback_reason": "test_disabled"}

    def close(self) -> None:
        return None


@pytest.fixture(scope="module")
def v76_env() -> Any:
    if not (_V60_DIR / "manifest.json").is_file():
        pytest.skip("data/graphrag_index_v60 not available")
    embedder = LocalTransformersEmbedder("intfloat/multilingual-e5-small", local_files_only=True)
    cfg = load_router_config()
    protos: list[str] = []
    for sec in ("mode_prototypes", "relation_groups", "trait_groups", "ood_domains", "query_intents"):
        for val in (cfg.get(sec) or {}).values():
            items = val.get("prototypes_vi") if isinstance(val, dict) else val
            if isinstance(items, list):
                protos.extend(str(p).strip() for p in items if str(p).strip())
    emb_cache: dict[str, list[float]] = {}
    uniq_protos = list(dict.fromkeys(_canonicalize_for_router(p) for p in protos if p.strip()))
    p_vecs = embedder._encode([f"query: {p}" for p in uniq_protos], batch_size=128)
    for t, v in zip(uniq_protos, p_vecs, strict=True):
        emb_cache[t] = v

    def _cached_embed(text: str) -> list[float]:
        k = _canonicalize_for_router(text)
        vec = emb_cache.get(k)
        if vec is None:
            vec = embedder.embed_query(k)
            emb_cache[k] = vec
        return vec

    register_default_embed_fn(_cached_embed)
    clear_proto_cache()
    idx = LocalGraphRAGIndex(_V60_DIR)
    rag = WikiCropGraphRAG(
        local_index=idx,
        embed_query_fn=_cached_embed,
        transport=OfflineEvidenceSynthesizer(embed_fn=_cached_embed),
        min_cosine=0.80,
    )
    app = create_app(engine=rag, explorer=Neo4jExplorer(None), local_ai_backend=_NullSLMBackend())
    with TestClient(app) as client:
        yield client, idx, rag


def test_f_kg_01_and_02_on_disk_facts_communities_and_shacl() -> None:
    def _ld(name: str) -> list[dict[str, Any]]:
        return [json.loads(ln) for ln in (_V60_DIR / name).read_text(encoding="utf-8").splitlines() if ln.strip()]

    entities = _ld("entities.jsonl")
    facts = _ld("facts.jsonl")
    rels = _ld("relationships.jsonl")
    comms = _ld("communities.jsonl")

    all_pesticide_facts = [f for f in facts if f.get("fact_type") == "HuongDanDacTri"]
    pesticide_with_keys = [
        f for f in all_pesticide_facts
        if (f.get("target_pest_keys") or [])
    ]
    assert len(pesticide_with_keys) >= 340
    assert len(pesticide_with_keys) == len(all_pesticide_facts)
    assert all(bool(f.get("target_pests")) for f in pesticide_with_keys)
    assert all(bool(f.get("concept_keys")) for f in pesticide_with_keys)

    shell_comms = [c["community_key"] for c in comms if str(c.get("tom_tat") or "").startswith("Bao gồm ")]
    assert shell_comms == []

    with np.load(_V60_DIR / "embeddings.npz", allow_pickle=False) as npz:
        assert npz["community_embeddings"].shape[0] == len(comms)

    report = validate_graph_shacl_v60(entities=entities, facts=facts, relationships=rels, communities=comms)
    assert report["passed"] is True
    assert report["violations"] == []


def test_f_rt_14_iupac_chemical_formulas_not_flagged_as_cultivar_codes() -> None:
    for q in (
        "Bón phân K2SO4 hoặc MgSO4 cho cây sầu riêng có tác dụng gì?",
        "Phun dung dịch CuSO4 phòng bệnh cho cây cam như thế nào?",
        "Cây trồng nào giàu vitamin B12?",
        "Cây ngô ở giai đoạn V10 cần bón thúc bao nhiêu?",
        "Quy chuẩn QCVN01 về giống cây trồng là gì?",
    ):
        assert _has_unmatched_cultivar_code(q, []) is False, f"False cultivar code hit on {q!r}"

    # Genuine unknown cultivar codes MUST still be caught
    assert _has_unmatched_cultivar_code("Giống lúa ST999 có năng suất bao nhiêu?", []) is True
    assert _has_unmatched_cultivar_code("Giống sắn KM94", [{"label": "GiongCay", "ten": "Lúa ST25"}]) is True


def test_f_rt_11_sibling_crop_prefix_not_merged_in_scope() -> None:
    scope = {
        "is_cross_crop": False,
        "variety_surfaces": set(),
        "crop_surfaces": {"lúa"},
        "crop_keys": {"caytrong:lua"},
        "variety_keys": set(),
        "allowed_crop_slugs": {"lua"},
    }
    assert _is_subject_in_scope("Lúa mì", scope, subj_key="caytrong:lua_mi", relationships=[]) is False
    assert _is_subject_in_scope("Lúa mạch", scope, subj_key="caytrong:lua_mach", relationships=[]) is False
    assert _is_subject_in_scope("Lúa", scope, subj_key="caytrong:lua", relationships=[]) is True


def test_f_rt_03_05_global_analytics_entity_scoping_and_extrema(v76_env: Any) -> None:
    _client, idx, _rag = v76_env

    # Single crop quantitative extrema stays scoped to that crop
    ga_rice = classify_global_analytical_intent(
        "Giống lúa nào có năng suất cao nhất?",
        entities=[{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"}],
    )
    assert ga_rice.kind == "quantitative_extrema"
    assert ga_rice.target_crop_key == "caytrong:lua"
    res_rice = execute_global_analytics_local(idx, ga_rice, "Giống lúa nào có năng suất cao nhất?", limit=5)
    assert res_rice is not None and res_rice["ranked_items"]
    assert all("mía" not in item["ten"].lower() for item in res_rice["ranked_items"])

    # Height minimum must set want_min=True
    ga_h = classify_global_analytical_intent("Giống cây nào có chiều cao thấp nhất?")
    assert ga_h.kind == "quantitative_extrema"
    assert ga_h.metric_focus == "chieu_cao_cay"
    assert ga_h.want_min is True

    # Local pest_disease_ranking MUST honor crop_group_hint
    res_fruit = execute_global_analytics_local(
        idx,
        GlobalAnalyticalIntent(
            kind="pest_disease_ranking",
            sub_filter="disease_only",
            crop_group_hint="nhomcay:cay_an_qua_nhiet_doi",
        ),
        "Bệnh nào nguy hiểm nhất trên cây ăn quả?",
        limit=5,
    )
    assert res_fruit is not None
    fruit_names = [it["ten"].lower() for it in (res_fruit.get("ranked_items") or [])]
    assert all("đạo ôn" not in nm for nm in fruit_names)


def test_f_rt_13_clause_scoped_taxonomy_premise_check(v76_env: Any) -> None:
    _client, idx, _rag = v76_env
    ents_two = [
        {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": []},
        {"entity_key": "phanloaisinhhoc:poaceae", "label": "PhanLoaiSinhHoc", "ten": "Poaceae", "cach_goi": ["họ Hòa thảo"]},
        {"entity_key": "giongcay:buoi_da_xanh", "label": "GiongCay", "ten": "Bưởi da xanh", "cach_goi": []},
    ]
    # Truthful 2-clause query MUST NOT be falsely refused
    assert (
        _check_kg_taxonomy_premise_contradiction(
            "Cây lúa thuộc họ Hòa thảo còn cây bưởi da xanh cần đất gì?",
            ents_two,
            Neo4jExplorer(None),
            local_index=idx,
        )
        is None
    )
    # Genuine false premise MUST still be refused even when Neo4j is offline
    contra = _check_kg_taxonomy_premise_contradiction(
        "Vì sao cây bưởi da xanh thuộc họ Hòa thảo Poaceae lại ưa đất phù sa?",
        ents_two,
        Neo4jExplorer(None),
        local_index=idx,
    )
    assert contra is not None and "Rutaceae" in contra


def test_f_rt_01_02_04_offline_api_regression_queries(v76_env: Any) -> None:
    client, _idx, _rag = v76_env

    # Q07: Multi-clause entity query ending in "là gì?"
    r07 = client.post(
        "/api/ask",
        json={"query": "Bưởi da xanh thuộc họ thực vật nào và danh pháp khoa học là gì?", "use_local_ai": False},
    ).json()
    assert r07["status"] == "answered"
    assert r07["refused"] is False
    assert "rutaceae" in r07["answer"].lower()
    assert "citrus maxima" in r07["answer"].lower()
    assert len(r07.get("relationships") or []) >= 1

    # Q03, Q17, Q19: Attribute/concept queries WITH anchored entity MUST NOT be Tier-C NOT_FOUND
    for q in (
        "Danh pháp hai phần của cây bưởi da xanh là gì?",
        "Đơn vị chọn tạo của giống ngô HQ2000 là gì?",
        "Trồng xen canh trên vườn bưởi da xanh là gì?",
        "Thời gian cách ly khi phun thuốc trên lúa là gì?",
    ):
        r = client.post("/api/ask", json={"query": q, "use_local_ai": False}).json()
        assert r["refused"] is False, f"Unexpected refusal for {q!r}: {r['status']} / {r['answer'][:120]}"
        assert r["status"] != "not_found"

    # Q27, Q29, Q30: Inverse taxon, pest host, and crop group queries work offline
    for q in (
        "Họ Rutaceae gồm những cây trồng và giống nào trong hệ thống?",
        "Nhóm cây có múi gồm những cây nào?",
        "Bệnh đạo ôn gây hại trên những cây trồng nào?",
    ):
        r = client.post("/api/ask", json={"query": q, "use_local_ai": False}).json()
        assert r["refused"] is False, f"Unexpected refusal for {q!r}: {r['status']} / {r['answer'][:120]}"
        assert len(r.get("relationships") or []) >= 1, f"Expected graph edges for {q!r}"

    # Q32: True Tier-C out-of-corpus query MUST remain NOT_FOUND
    r32 = client.post("/api/ask", json={"query": "Trồng dưa lưới trong nhà màng là gì?", "use_local_ai": False}).json()
    assert r32["status"] == "not_found"
    assert r32["refused"] is True


def test_f_rt_15_unified_engine_homonym_mask_and_not_found_status() -> None:
    eng = UnifiedRetrievalEngine.from_index_dir(_V60_DIR, use_dense=False)
    linked = eng.link_entities("Điều kiện tiêu chuẩn khi trồng cây bưởi và danh pháp khoa học?")
    linked_keys = {e["entity_key"] for e in linked}
    assert "caytrong:dieu" not in linked_keys
    assert "caytrong:tieu" not in linked_keys
    assert "diadanh:phap" not in linked_keys

    res_absent = eng.ask("Giống lúa ST999 có năng suất bao nhiêu?")
    assert res_absent["refused"] is True
    assert res_absent["response_status"] == ResponseStatus.NOT_FOUND.value


def test_neo4j_global_mode_recovers_target_crop_key_for_extrema(monkeypatch: pytest.MonkeyPatch) -> None:
    import wikicrop_kg.graph.graphrag_query as gq_mod

    captured: dict[str, Any] = {}

    class _FakeResult:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        def data(self) -> list[dict[str, Any]]:
            return self._rows

        def single(self) -> dict[str, Any] | None:
            return self._rows[0] if self._rows else None

    class _FakeSession:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def run(self, cypher: str, **kwargs: Any) -> _FakeResult:
            if "n:CayTrong OR n:NhomCay" in cypher:
                return _FakeResult([
                    {
                        "entity_key": "caytrong:lua",
                        "nhan": ["ThucTheCayTrong", "CayTrong"],
                        "ten_chinh": "Lúa",
                        "cach_goi": ["cây lúa", "lúa nước"],
                    }
                ])
            if "wikicrop_vietnamese_ft" in cypher:
                # Reproduces AuraDB crowding: 24 variety/trait hits without caytrong:lua
                return _FakeResult([
                    {
                        "entity_key": "tinhtrang:nang_suat_mia_cay",
                        "nhan": ["KhaiNiemMien", "TinhTrang"],
                        "ten_chinh": "Năng suất mía",
                        "cach_goi": [],
                        "match_score": 17.7,
                    },
                    *[
                        {
                            "entity_key": f"giongcay:lua_v{i}",
                            "nhan": ["ThucTheCayTrong", "GiongCay"],
                            "ten_chinh": f"Lúa V{i}",
                            "cach_goi": [],
                            "match_score": 8.0,
                        }
                        for i in range(23)
                    ],
                ])
            return _FakeResult([])

    class _FakeDriver:
        def session(self, database: str | None = None) -> _FakeSession:
            return _FakeSession()

    def _fake_exec_neo4j(_driver: Any, _db: Any, intent: Any, _q: str, limit: int = 10) -> dict[str, Any]:
        captured["intent"] = intent
        return {
            "entities": [{"entity_key": "giongcay:lua_vt404", "label": "GiongCay", "ten": "Lúa VT404"}],
            "facts": [],
            "relationships": [],
            "source_unit_ids": [],
            "answer_summary": "Lúa VT404",
        }

    monkeypatch.setattr(gq_mod, "execute_global_analytics_neo4j", _fake_exec_neo4j)
    rag = WikiCropGraphRAG(
        neo4j_driver=_FakeDriver(),
        neo4j_database="neo4j",
        local_index=None,
        embed_query_fn=lambda _q: [0.0] * 384,
    )
    ctx = rag.retrieve("Giống lúa nào có năng suất cao nhất?", mode="global", top_k=10)
    assert ctx["source"] == "neo4j"
    intent = captured.get("intent")
    assert intent is not None
    assert intent.kind == "quantitative_extrema"
    assert intent.target_crop_key == "caytrong:lua"


def test_l6_target_subjects_matches_slash_variety_and_drops_subgroup_prefix() -> None:
    query = (
        "Thuốc bảo vệ thực vật Anvil 5SC trừ sâu bệnh gì trên "
        "Ngô lai đơn F1 biến đổi gen NK66 Bt GT, và trên Lạc MD9?"
    )
    entities = [
        {"entity_key": "phannhomgiong:ngo_lai_don", "label": "PhanNhomGiong", "ten": "Ngô lai đơn", "cach_goi": []},
        {
            "entity_key": "giongcay:ngo_lai_don_f1_bien_doi_gen_nk66_bt_gt",
            "label": "GiongCay",
            "ten": "Ngô lai đơn F1 biến đổi gen NK66 Bt/GT",
            "cach_goi": [],
        },
        {"entity_key": "giongcay:lac_md9", "label": "GiongCay", "ten": "Lạc MD9", "cach_goi": []},
        {"entity_key": "caytrong:ngo", "label": "CayTrong", "ten": "Ngô", "cach_goi": []},
        {"entity_key": "caytrong:lac", "label": "CayTrong", "ten": "Lạc", "cach_goi": []},
    ]
    targets = _extract_ordered_target_subjects(query, entities, {"parent_crop_noise": {"ngô", "lạc"}})
    assert [t["entity_key"] for t in targets] == [
        "giongcay:ngo_lai_don_f1_bien_doi_gen_nk66_bt_gt",
        "giongcay:lac_md9",
    ]
