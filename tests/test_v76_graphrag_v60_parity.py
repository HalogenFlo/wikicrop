"""Regression tests for WikiCrop-KG v7.0 GraphRAG parity fixes on data/graphrag_index_v60 (RC-1..RC-8)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from scripts.archive.eval_benchmark_200 import _get_or_build_query_vectors

from wikicrop_kg.graph import semantic_router
from wikicrop_kg.graph.embeddings import build_query_embedder
from wikicrop_kg.graph.graphrag_index import (
    _MEGA_PLANTAE_KEYS,
    LocalGraphRAGIndex,
    _get_taxon_rank,
    score_aux_intents_clause_max,
)
from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG, _has_global_synthesis_intent
from wikicrop_kg.graph.synthesizer import (
    OfflineEvidenceSynthesizer,
    _compact_community_excerpt,
    _split_table_aware_units,
)


@pytest.fixture(scope="module")
def v60_rag_env() -> dict[str, Any]:
    idx_dir = Path("data/graphrag_index_v60")
    qvec_path = Path("data/runs/eval_qvecs_300_v2_1_e5.npz")
    bench_path = Path("data/benchmark/wikicrop_benchmark_300_v2_1.jsonl")
    if not (idx_dir / "manifest.json").is_file() or not bench_path.is_file():
        pytest.skip("data/graphrag_index_v60 or benchmark v2.1 not available")

    bench_items = [json.loads(ln) for ln in bench_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    bench = {it["id"]: it for it in bench_items}
    q_vecs, _ = _get_or_build_query_vectors(
        [it["query"] for it in bench_items],
        "transformers:intfloat/multilingual-e5-small",
        "intfloat/multilingual-e5-small",
        384,
        qvec_path,
    )
    e5_fn, _ = build_query_embedder(model_name="intfloat/multilingual-e5-small", dim=384)
    semantic_router.register_default_embed_fn(e5_fn)

    def _emb(q: str) -> list[float]:
        return q_vecs[q] if q in q_vecs else e5_fn(q)

    idx = LocalGraphRAGIndex(idx_dir)
    rag = WikiCropGraphRAG(
        local_index=idx,
        embed_query_fn=_emb,
        transport=OfflineEvidenceSynthesizer(embed_fn=_emb),
    )
    rag._backend_name = "transformers:intfloat/multilingual-e5-small"
    return {"idx": idx, "rag": rag, "bench": bench, "embed_fn": _emb}


def test_rc1_v60_fact_hydration_and_target_pests(v60_rag_env: dict[str, Any]) -> None:
    idx: LocalGraphRAGIndex = v60_rag_env["idx"]
    assert len(idx.facts_by_concept) >= 4000, f"Expected hydrated facts_by_concept, got {len(idx.facts_by_concept)}"

    hddt = [f for f in idx.facts if f.get("fact_type") == "HuongDanDacTri"]
    assert hddt
    assert all(f.get("target_pests") for f in hddt), "All HuongDanDacTri facts must hydrate target_pests from target_pest_keys"

    anvil_nk66 = next((f for f in hddt if f.get("fact_id") == "pg:blk:91:001:4"), None)
    assert anvil_nk66 is not None
    tp_blob = " ".join(anvil_nk66.get("target_pests") or []).lower()
    assert "vằn" in tp_blob


def test_rc2_taxon_prefix_and_rank_helpers(v60_rag_env: dict[str, Any]) -> None:
    idx: LocalGraphRAGIndex = v60_rag_env["idx"]
    assert "phanloaisinhhoc:plantae" in _MEGA_PLANTAE_KEYS
    assert "taxon:plantae" in _MEGA_PLANTAE_KEYS
    assert _get_taxon_rank("taxon:ho:rutaceae") == "ho"

    citrus = idx._entity_by_key.get("phanloaisinhhoc:citrus_maxima")
    assert citrus is not None
    assert _get_taxon_rank("phanloaisinhhoc:citrus_maxima", citrus) == "loai"


def test_rc4_dedicated_page_aliases_and_metadata_subgroups(v60_rag_env: dict[str, Any]) -> None:
    idx: LocalGraphRAGIndex = v60_rag_env["idx"]
    hq2000 = idx._entity_by_key["giongcay:giong_ngo_lai_hq2000"]
    assert "Giống ngô HQ2000" in (hq2000.get("cach_goi") or [])

    nk7328 = idx._entity_by_key["giongcay:giong_ngo_nk7328_bt_gt"]
    assert "Giống ngô NK7328 BT GT" in (nk7328.get("cach_goi") or [])

    assert "phannhomgiong:lai_tao" not in idx._entity_by_key
    assert {
        "phannhomgiong:giong_lai",
        "phannhomgiong:giong_lai_f1",
        "phannhomgiong:lai_f1",
    } <= idx._generic_metadata_subgroup_keys


def test_rc3_clause_max_r2_preserves_decimals_and_multihop_intents(v60_rag_env: dict[str, Any]) -> None:
    from wikicrop_kg.graph.graphrag_index import _load_ontology_json

    emb = v60_rag_env["embed_fn"]
    bench = v60_rag_env["bench"]
    protos = {
        str(k): tuple(str(p) for p in (v.get("prototypes_vi") or ()) if str(p).strip())
        for k, v in (_load_ontology_json("agronomic_concepts.json").get("aux_intent_prototypes") or {}).items()
        if isinstance(v, dict)
    }
    sc_142, dense = score_aux_intents_clause_max(
        bench["WC300V21_142"]["query"],
        protos,
        cache_namespace="test_v76_aux",
        embed_fn=emb,
    )
    assert dense is True
    assert sc_142.get("pest_damage_or_control", 0.0) >= 0.25

    sc_201, _ = score_aux_intents_clause_max(
        bench["WC300V21_201"]["query"],
        protos,
        cache_namespace="test_v76_aux",
        embed_fn=emb,
    )
    assert sc_201.get("pest_damage_or_control", 0.0) >= 0.20
    assert sc_201.get("taxonomy_lookup", 0.0) >= 0.20

    # Ensure decimal commas do not crash or split absurdly
    sc_dec, _ = score_aux_intents_clause_max(
        "Liều lượng 0,5 kg vôi bột và năng suất 6,5-7,0 tấn/ha là bao nhiêu?",
        protos,
        cache_namespace="test_v76_aux",
        embed_fn=emb,
    )
    assert isinstance(sc_dec, dict)


def test_rc5_ood_compound_plants_refused_while_dua_nuoc_preserved(v60_rag_env: dict[str, Any]) -> None:
    rag: WikiCropGraphRAG = v60_rag_env["rag"]
    bench = v60_rag_env["bench"]
    for iid in ("WC300V21_287", "WC300V21_289", "WC300V21_292"):
        res = rag.answer(bench[iid]["query"], mode="hybrid", top_k=8)
        assert res["refused"] is True, f"Expected refused=True for {iid}, got: {res['answer'][:140]}"

    dn = rag.answer("cây dừa nước là gì", mode="hybrid", top_k=8)
    assert dn["refused"] is False
    assert dn["response_status"] in {"mention_only", "answered"}


def test_rc6_taxonomy_no_topo_header_and_table_row_isolation(v60_rag_env: dict[str, Any]) -> None:
    rag: WikiCropGraphRAG = v60_rag_env["rag"]
    bench = v60_rag_env["bench"]

    assert _has_global_synthesis_intent(bench["WC300V21_041"]["query"]) is False
    ans_041 = rag.answer(bench["WC300V21_041"]["query"], mode="hybrid", top_k=8)
    assert not ans_041["answer"].startswith("Bao gồm ")
    assert "Citrus maxima" in ans_041["answer"]
    assert "Rutaceae" in ans_041["answer"]

    assert _compact_community_excerpt(
        "bưởi da xanh",
        "Bao gồm 119 nút liên kết quanh: Bưởi. Quan hệ chính: BAO_GOM (10).",
    ) == ""

    raw_tbl = (
        "STT: 6 | Tên giống đậu tương: Đậu tương Đ2101 | Năng suất: 22-26 tạ/ha | "
        "STT: 18 | Tên giống đậu tương: Đậu tương ĐT22 | Năng suất: 18-27 tạ/ha"
    )
    rows = _split_table_aware_units(raw_tbl)
    assert len(rows) == 2
    assert "đ2101" in rows[0][0]
    assert "đt22" in rows[1][0]


def test_rc4_hq2000_and_nk7328_retrieval_recovery(v60_rag_env: dict[str, Any]) -> None:
    rag: WikiCropGraphRAG = v60_rag_env["rag"]
    bench = v60_rag_env["bench"]

    ans_023 = rag.answer(bench["WC300V21_023"]["query"], mode="hybrid", top_k=8)
    assert ans_023["refused"] is False
    assert "Viện Nghiên cứu ngô" in ans_023["answer"]

    ans_109 = rag.answer(bench["WC300V21_109"]["query"], mode="hybrid", top_k=8)
    assert ans_109["refused"] is False

    ans_140 = rag.answer(bench["WC300V21_140"]["query"], mode="hybrid", top_k=8)
    assert "khô vằn" in ans_140["answer"].lower() or "đốm vằn" in ans_140["answer"].lower()
    assert "gỉ sắt" in ans_140["answer"].lower()
