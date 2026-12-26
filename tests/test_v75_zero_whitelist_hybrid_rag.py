"""TDD & Falsification-Regression suite for WikiCrop-KG v7.5 Zero-Whitelist Hybrid GraphRAG (`rev-3`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from wikicrop_kg.graph.embeddings import LocalTransformersEmbedder
from wikicrop_kg.graph.graphrag_index import (
    LocalGraphRAGIndex,
    evaluate_fact_constraints_strict,
    parse_numeric_constraints,
)
from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
from wikicrop_kg.graph.semantic_router import (
    _canonicalize_for_router,
    clear_proto_cache,
    load_router_config,
    register_default_embed_fn,
)
from wikicrop_kg.graph.synthesizer import OfflineEvidenceSynthesizer
from wikicrop_kg.local_ai.vi_input_norm import (
    normalize_vietnamese_input,
    parse_vi_syllable_5slot,
)
from wikicrop_kg.web.app import create_app
from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer


class _NullSLMBackend:
    def is_available(self) -> bool:
        return False

    def status(self) -> dict[str, Any]:
        return {"enabled": False, "available": False, "fallback_reason": "test_disabled"}

    def close(self) -> None:
        return None


class _TrapSLMBackend:
    """Fails if SLM is invoked on Tier C NOT_FOUND queries (`F-08` / `F-13`)."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def is_available(self) -> bool:
        return True

    def generate(self, prompt: str, **_kwargs: Any) -> str:
        self.calls.append(prompt[:120])
        raise AssertionError("SLM must NOT be called for Tier C NOT_FOUND queries!")

    def status(self) -> dict[str, Any]:
        return {"enabled": True, "available": True, "backend": "trap_slm"}

    def close(self) -> None:
        return None


@pytest.fixture(scope="module")
def v60_env() -> Any:
    idx_dir = Path("data/graphrag_index_v60")
    if not (idx_dir / "manifest.json").is_file():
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
    idx = LocalGraphRAGIndex(idx_dir)
    rag = WikiCropGraphRAG(
        local_index=idx,
        embed_query_fn=_cached_embed,
        transport=OfflineEvidenceSynthesizer(embed_fn=_cached_embed),
        min_cosine=0.80,
    )
    app = create_app(engine=rag, explorer=Neo4jExplorer(None), local_ai_backend=_NullSLMBackend())
    with TestClient(app) as client:
        yield client, idx, rag


def test_parse_vi_syllable_5slot_edge_cases() -> None:
    # F-09: gi, qu, đ, double-horn ươ, tone placement invariance, ccc=220 trap, Latin rejection
    assert parse_vi_syllable_5slot("gì") == ("gi", "i", ("",), "\u0300", "")
    assert parse_vi_syllable_5slot("gìn") == ("gi", "i", ("",), "\u0300", "n")
    assert parse_vi_syllable_5slot("giống") == ("gi", "o", ("\u0302",), "\u0301", "ng")
    assert parse_vi_syllable_5slot("quý") == ("qu", "y", ("",), "\u0301", "")
    assert parse_vi_syllable_5slot("thúy") == ("th", "uy", ("", ""), "\u0301", "")
    assert parse_vi_syllable_5slot("quốc") == ("qu", "o", ("\u0302",), "\u0301", "c")
    assert parse_vi_syllable_5slot("đất") == ("đ", "a", ("\u0302",), "\u0301", "t")
    assert parse_vi_syllable_5slot("hoà") == parse_vi_syllable_5slot("hòa")
    assert parse_vi_syllable_5slot("tươn") != parse_vi_syllable_5slot("tuơn")
    assert parse_vi_syllable_5slot("tươn")[:4] == parse_vi_syllable_5slot("tương")[:4]
    assert parse_vi_syllable_5slot("mặn")[:3] == parse_vi_syllable_5slot("mắn")[:3]
    assert parse_vi_syllable_5slot("mặn")[3] != parse_vi_syllable_5slot("mắn")[3]
    assert parse_vi_syllable_5slot("phèn")[1] != parse_vi_syllable_5slot("phấn")[1]
    assert parse_vi_syllable_5slot("mặn")[1] != parse_vi_syllable_5slot("mùn")[1]
    # Foreign / scientific names must return None
    for foreign in ("Trichoderma", "biochar", "Brix", "gel", "amylose", "cadimi", "Paraquat"):
        assert parse_vi_syllable_5slot(foreign) is None, f"Expected None for {foreign!r}"


def test_normalize_vi_preserves_valid_and_fixes_real_typos() -> None:
    # F-02: never corrupt valid accented phrases
    assert normalize_vietnamese_input("đất phèn là gì") == "đất phèn là gì"
    assert normalize_vietnamese_input("đất mặn là gì") == "đất mặn là gì"
    assert normalize_vietnamese_input("cây thanh trà là gì") == "cây thanh trà là gì"
    assert "cà phê vối" in normalize_vietnamese_input("kỹ thuật trồng cà phê vối").lower()
    # F-02: must still fix genuine 1-char coda typos even when unigram is common
    assert "khoai lang" in normalize_vietnamese_input("kỹ thuật trồng khoai lan").lower()
    assert "măng cụt" in normalize_vietnamese_input("kỹ thuật trồng măng cụ").lower()
    assert "đậu tương" in normalize_vietnamese_input("năng suất đậu tươn").lower()
    assert "bưởi da xanh" in normalize_vietnamese_input("kỹ thuật trồng bưởi da xan").lower()
    # F-11: Two-tier accent map preserves Tier 1 primary keys AND restores Tier 2 self-accent
    assert "lâm đồng" in normalize_vietnamese_input("trong ca phe o lam dong").lower()
    assert "mè" in normalize_vietnamese_input("ky thuat trong cay me").lower()
    assert "rụng trái non" in normalize_vietnamese_input("rung trai non la gi").lower()
    assert "khi cây ra hoa" not in normalize_vietnamese_input("ky thuat xu ly xoai ra hoa trai vu").lower()


def test_query_dimension_scales_multi_constraint_and_no_bare_c() -> None:
    # F-01 & F-10: multi-constraint query with different dimensions stays isolated
    cs = parse_numeric_constraints("giống lúa nào có năng suất trên 7 tấn/ha và thời gian sinh trưởng dưới 95 ngày?")
    assert len(cs) == 2
    by_op = {c["op"]: c for c in cs}
    assert by_op[">"]["metric_hint"] == "nang_suat"
    assert by_op["<"]["metric_hint"] == "thoi_gian_sinh_truong"

    # Cross-unit transitivity preserved (kg/ha <-> tấn/ha, g <-> kg)
    c_kg_ha = parse_numeric_constraints("năng suất trên 7000 kg/ha")
    assert (
        evaluate_fact_constraints_strict(
            {"fact_type": "QuanSatTinhTrang", "trait_name": "Năng suất", "canonical_value_min": 7.5, "canonical_value_max": 8.5, "canonical_unit": "tấn/ha"},
            c_kg_ha,
        )
        == "contained"
    )
    c_kg = parse_numeric_constraints("khối lượng quả trên 1,5 kg")
    assert (
        evaluate_fact_constraints_strict(
            {"fact_type": "QuanSatTinhTrang", "trait_name": "Khối lượng quả", "gia_tri_min": 1600.0, "gia_tri_max": 2000.0, "unit_raw": "g"},
            c_kg,
        )
        == "contained"
    )
    # Bare 'C' never parsed as °C
    c_vit = parse_numeric_constraints("vitamin C trên 50 mg/100g")
    assert c_vit and c_vit[0]["unit"] == "mg/100g"
    assert all(c["unit"] == "" for c in parse_numeric_constraints("trên 50 C"))


def test_entity_df_gate_preserves_rare_terms_and_gel(v60_env: Any) -> None:
    _client, idx, rag = v60_env
    # F-05 & F-12: rare single scientific/metric tokens survive on 2..3-word entities
    for q, expect_substr in (
        ("amylose là gì", "amylose"),
        ("Brix là gì", "brix"),
        ("cadimi trong đất", "cadimi"),
        ("nấm Colletotrichum hại cây gì", "colletotrichum"),
        ("Nilaparvata là gì", "nilaparvata"),
        ("gel là gì", "gel"),
    ):
        qvec = rag.embed_query_fn(q)
        res = idx.search_local(q, qvec, top_k_entities=8)
        names = " | ".join(
            f"{e.get('ten') or ''} {' '.join(str(a) for a in (e.get('aliases') or e.get('cach_goi') or []))}".lower()
            for e in res.get("entities") or []
        )
        assert expect_substr in names, f"Expected {expect_substr!r} in entities for {q!r}, got: {names}"


def test_dat_phen_definition_vs_polarity_enumeration(v60_env: Any) -> None:
    client, _idx, _rag = v60_env
    # Tier B definition query: no 'đất phấn', no 'Hướng dương', no OCR 'Giống: Đất phèn'
    r_def = client.post("/api/ask", json={"query": "đất phèn là gì", "use_local_ai": False}).json()
    assert r_def["normalized_query"] == "đất phèn là gì"
    assert r_def["refused"] is False
    ans_low = r_def["answer"].lower()
    assert "đất phấn" not in ans_low
    assert "hướng dương voi ma mút nga" not in ans_low
    assert "giống: đất phèn" not in ans_low
    assert "đất phèn" in ans_low
    assert "chưa có mục định nghĩa" in ans_low or "chưa có bài định nghĩa" in ans_low
    assert len(r_def.get("source_excerpts") or []) >= 1

    # F-04: positive tolerance enumeration MUST exclude NHAY_CAM_VOI plants
    r_tol = client.post("/api/ask", json={"query": "cây nào chịu được đất phèn?", "use_local_ai": False}).json()
    assert r_tol["refused"] is False
    tol_ans = r_tol["answer"].lower()
    assert "sầu riêng ri6" not in tol_ans
    assert "xoài tím thái lan" not in tol_ans
    assert any(c in tol_ans for c in ("om6976", "một bụi đỏ", "khóm cầu đúc", "dứa"))


def test_biochar_trichoderma_and_rung_trai_non(v60_env: Any) -> None:
    client, _idx, _rag = v60_env
    # Biochar mention-only: Tier B, NEVER 'quét vôi' / 'Fosetyl-aluminium'
    r_bio = client.post("/api/ask", json={"query": "biochar là gì", "use_local_ai": False}).json()
    assert r_bio["refused"] is False
    bio_low = r_bio["answer"].lower()
    assert "quét vôi" not in bio_low
    assert "fosetyl-aluminium" not in bio_low
    assert "biochar" in bio_low or "than sinh học" in bio_low
    assert "chưa có mục định nghĩa" in bio_low or "chưa có bài định nghĩa" in bio_low

    # F-06: Biocontrol fungus NOT blocked by mushroom_cultivation OOD
    for q_tri in ("nấm Trichoderma là gì", "ủ phân bằng nấm Trichoderma như thế nào"):
        r_tri = client.post("/api/ask", json={"query": q_tri, "use_local_ai": False}).json()
        assert r_tri["refused"] is False, f"Trichoderma wrongly refused for {q_tri!r}: {r_tri}"
        assert "trichoderma" in r_tri["answer"].lower()

    # Open symptom phenomenon routed via Hybrid GraphRAG Tier 1 + KG
    r_rtn = client.post("/api/ask", json={"query": "hiện tượng rụng trái non là gì", "use_local_ai": False}).json()
    assert r_rtn["refused"] is False
    assert "rụng trái non" in r_rtn["answer"].lower() or "rụng quả non" in r_rtn["answer"].lower()
    assert len(r_rtn.get("source_excerpts") or []) >= 1


def test_tier_c_hard_gate_before_slm_and_bvtv_and_anchored_preserved(v60_env: Any) -> None:
    client, _idx, rag = v60_env
    # F-08 & F-13: Tier C NOT_FOUND with slm_used == False even when use_local_ai == True
    trap = _TrapSLMBackend()
    trap_app = create_app(engine=rag, explorer=Neo4jExplorer(None), local_ai_backend=trap)
    with TestClient(trap_app) as tc:
        for q in (
            "thủy canh là gì",
            "nhà màng là gì",
            "trồng dưa lưới trong nhà màng là gì",
        ):
            r = tc.post("/api/ask", json={"query": q, "use_local_ai": True}).json()
            assert r["status"] == "not_found", f"Expected not_found for {q!r}, got {r['status']} / {r['answer'][:120]}"
            assert r["refused"] is True
            assert r["slm_used"] is False
    assert trap.calls == []

    # F-13: Banned BVTV active with 0 text_units still returns Circular 75/2025 warning
    for q_ban in ("Paraquat là gì?", "Chlorpyrifos Ethyl là gì?"):
        r_b = client.post("/api/ask", json={"query": q_ban, "use_local_ai": False}).json()
        assert r_b["refused"] is False, f"Banned BVTV wrongly refused for {q_ban!r}"
        assert "cấm" in r_b["answer"].lower() or "loại bỏ" in r_b["answer"].lower()
        assert "75/2025" in r_b["answer"]

    # F-13: Anchored GraphRAG mention_only preserved for 'cây dừa nước là gì'
    r_dn = client.post("/api/ask", json={"query": "cây dừa nước là gì", "use_local_ai": False}).json()
    assert r_dn["status"] in {"mention_only", "answered"}
    assert r_dn["refused"] is False
