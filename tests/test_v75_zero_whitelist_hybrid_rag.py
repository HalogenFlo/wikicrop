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


def test_dat_man_tier_b_and_dat_phen_canonical_label(v60_env: Any) -> None:
    client, _idx, _rag = v60_env
    # Bug A: "Tuy nhiên, ... giống sầu riêng này." must NOT be promoted to Tier A
    r_dm = client.post("/api/ask", json={"query": "đất mặn là gì", "use_local_ai": False}).json()
    assert r_dm["refused"] is False
    assert r_dm["status"] == "partial", f"Expected Tier B partial for 'đất mặn là gì', got {r_dm['status']}: {r_dm['answer']}"
    dm_low = r_dm["answer"].lower()
    assert "chưa có mục định nghĩa" in dm_low
    assert "đất mặn" in dm_low

    # Bug B: "cây nào chịu được đất phèn?" must display canonical "Đất phèn", not alias-matched "Vùng phèn"
    r_tol = client.post("/api/ask", json={"query": "cây nào chịu được đất phèn?", "use_local_ai": False}).json()
    assert r_tol["refused"] is False
    assert "đất phèn" in r_tol["answer"].lower()
    assert "vùng phèn" not in r_tol["answer"].lower()


def test_pure_neo4j_explorer_parity_without_local_index() -> None:
    from wikicrop_kg.web.concept_qa import (
        _collect_edges,
        _run_environment_polarity_enum,
        _run_open_concept_hybrid_rag,
    )

    class _FakeResult:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        def data(self) -> list[dict[str, Any]]:
            return self._rows

    class _FakeSession:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def run(self, _cypher: str, **_params: Any) -> _FakeResult:
            return _FakeResult(self._rows)

    class _FakeDriver:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        def session(self, **_kwargs: Any) -> _FakeSession:
            return _FakeSession(self._rows)

    class _FakeExplorer:
        def __init__(self) -> None:
            self.database = "neo4j"
            self.received_target_keys: list[str] | set[str] | None = None
            self.enrich_calls = 0
            self.driver = _FakeDriver([
                {
                    "unit_id": "u_wb_bad",
                    "page_id": 1,
                    "page_title": "Noise",
                    "heading_path": "Noise",
                    "order_index": 1,
                    "clean_text": "Đoạn này chứa chữ đất phènh không đúng ranh giới từ.",
                    "embedding": None,
                },
                {
                    "unit_id": "u_wb_good",
                    "page_id": 2,
                    "page_title": "Kỹ thuật lúa",
                    "heading_path": "Đặc điểm > Đất phèn",
                    "order_index": 2,
                    "clean_text": "Đất phèn là loại đất chua có hàm lượng lưu huỳnh và sắt cao ở vùng trũng.",
                    "embedding": None,
                },
            ])

        def find_concept_nodes_by_aliases(
            self,
            aliases: list[str],
            *,
            labels: tuple[str, ...] = (),
            limit: int = 24,
        ) -> list[dict[str, Any]]:
            _ = (labels, limit)
            if any("đất phèn" in a for a in aliases):
                return [
                    {
                        "entity_key": "dieukienmoitruong:dat_phen",
                        "label": "DieuKienMoiTruong",
                        "ten": "Đất phèn",
                        "cach_goi": [],
                        "has_dedicated_page": False,
                    },
                    {
                        "entity_key": "dieukienmoitruong:dat_phen_nang",
                        "label": "DieuKienMoiTruong",
                        "ten": "Đất phèn nặng",
                        "cach_goi": [],
                        "has_dedicated_page": False,
                    },
                ]
            return []

        def get_edges_by_rel_types(
            self,
            rel_types: list[str],
            *,
            target_filter: str = "",
            target_keys: list[str] | set[str] | None = None,
            limit: int = 80,
        ) -> list[dict[str, Any]]:
            _ = (rel_types, target_filter, limit)
            self.received_target_keys = set(target_keys) if target_keys is not None else None
            # Intentionally return an edge from an unrelated environment to verify Python target_keys guard too
            return [
                {
                    "src_key": "giongcay:om6976",
                    "src_name": "OM6976",
                    "src_labels": ["GiongCay"],
                    "rel_type": "THICH_HOP_VOI",
                    "dst_key": "dieukienmoitruong:dat_phen",
                    "dst_name": "Đất phèn",
                    "dst_labels": ["DieuKienMoiTruong"],
                    "unit_id": "u_edge_1",
                    "quote": "OM6976 chịu đất phèn.",
                },
                {
                    "src_key": "giongcay:other_crop",
                    "src_name": "Cây Môi Trường Khác",
                    "src_labels": ["GiongCay"],
                    "rel_type": "THICH_HOP_VOI",
                    "dst_key": "dieukienmoitruong:dat_cat_ven_bien",
                    "dst_name": "Đất cát ven biển",
                    "dst_labels": ["DieuKienMoiTruong"],
                    "unit_id": "u_edge_2",
                    "quote": "Không liên quan.",
                },
                {
                    "src_key": "giongcay:sau_rieng_ri6",
                    "src_name": "Sầu riêng Ri6",
                    "src_labels": ["GiongCay"],
                    "rel_type": "NHAY_CAM_VOI",
                    "dst_key": "dieukienmoitruong:dat_phen",
                    "dst_name": "Đất phèn",
                    "dst_labels": ["DieuKienMoiTruong"],
                    "unit_id": "u_edge_3",
                    "quote": "Ri6 nhạy cảm đất phèn.",
                },
            ]

        def enrich_source_excerpts(
            self,
            citations: list[dict[str, Any]],
            facts: list[dict[str, Any]],
            units: list[dict[str, Any]],
            max_excerpts: int = 8,
        ) -> list[dict[str, Any]]:
            _ = (facts, units, max_excerpts)
            self.enrich_calls += 1
            return [
                {
                    "unit_id": c["source_id"],
                    "page_title": "Trang nguồn Neo4j",
                    "quotes": ["OM6976 chịu đất phèn."],
                    "full_text": "OM6976 thích hợp vùng đất phèn.",
                }
                for c in citations[:2]
            ]

    exp = _FakeExplorer()
    edges = _collect_edges(
        ["THICH_HOP_VOI"],
        target_keys={"dieukienmoitruong:dat_phen"},
        explorer=exp,
        local_index=None,
    )
    assert exp.received_target_keys == {"dieukienmoitruong:dat_phen"}
    assert all(e["dst_key"] == "dieukienmoitruong:dat_phen" for e in edges)

    env_res = _run_environment_polarity_enum(
        {
            "env_entities": [{"entity_key": "dieukienmoitruong:dat_phen", "ten": "Đất phèn", "label": "DieuKienMoiTruong"}],
            "polarity": "positive_tolerance",
        },
        explorer=exp,
        local_index=None,
    )
    assert env_res is not None
    assert "OM6976" in env_res["answer"]
    assert "Cây Môi Trường Khác" not in env_res["answer"]
    assert "Sầu riêng Ri6" not in env_res["answer"]
    assert exp.enrich_calls == 1
    assert len(env_res["source_excerpts"]) >= 1

    rag_res = _run_open_concept_hybrid_rag(
        {"subjects": ["đất phèn"]},
        "đất phèn là gì",
        explorer=exp,
        local_index=None,
    )
    assert rag_res["refused"] is False
    assert "OM6976" in rag_res["answer"]
    assert "Sầu riêng Ri6" in rag_res["answer"]
    assert "Cây Môi Trường Khác" not in rag_res["answer"]
    assert "đất phènh" not in rag_res["answer"].lower()
    assert len(rag_res["source_excerpts"]) == 1
    assert rag_res["source_excerpts"][0]["unit_id"] == "u_wb_good"


def test_singular_and_plural_crop_location_variety_parity(v60_env: Any) -> None:
    from wikicrop_kg.graph.semantic_router import classify_query_intents_semantic
    from wikicrop_kg.web.app import _should_run_location_inverse

    _client, _idx, rag = v60_env
    ents_lua_vn = [
        {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"},
        {"entity_key": "diadanh:viet_nam", "label": "DiaDanh", "ten": "Việt Nam"},
    ]
    ents_xoai_dt = [
        {"entity_key": "caytrong:xoai", "label": "CayTrong", "ten": "Xoài"},
        {"entity_key": "diadanh:dong_thap", "label": "DiaDanh", "ten": "Đồng Tháp"},
    ]
    for q, ents, ck in (
        ("giống lúa việt nam", ents_lua_vn, ["caytrong:lua"]),
        ("giống lúa ở việt nam", ents_lua_vn, ["caytrong:lua"]),
        ("các giống lúa việt nam", ents_lua_vn, ["caytrong:lua"]),
        ("giống xoài đồng tháp", ents_xoai_dt, ["caytrong:xoai"]),
        ("giống lúa", [{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"}], ["caytrong:lua"]),
    ):
        intents = classify_query_intents_semantic(q, entities=ents, embed_fn=rag.embed_query_fn)
        assert "variety_list" in intents, f"Expected 'variety_list' for {q!r}, got {intents}"
        assert _should_run_location_inverse(q, crop_only_keys=ck, q_intents=intents) is True

    # Cultivation queries must still stay anchored to crop cultivation, not location inverse
    assert _should_run_location_inverse(
        "Cách làm đất và lên liếp trồng chôm chôm ở ĐBSCL?",
        crop_only_keys=["caytrong:chom_chom"],
        q_intents={"season_cultivation"},
    ) is False
    assert _should_run_location_inverse(
        "Kỹ thuật trồng lúa ở Việt Nam?",
        crop_only_keys=["caytrong:lua"],
        q_intents={"season_cultivation"},
    ) is False
    assert _should_run_location_inverse(
        "Kỹ thuật trồng lúa ở Việt Nam?",
        crop_only_keys=["caytrong:lua"],
        q_intents=set(),
    ) is False


def test_cultivation_queries_with_crop_not_hijacked_by_open_concept_rag(v60_env: Any) -> None:
    from wikicrop_kg.web.concept_qa import classify_unanchored_agronomic_query

    client, idx, rag = v60_env
    ents = [
        {"entity_key": "giongcay:ngo_nep", "label": "GiongCay", "ten": "Ngô nếp", "cach_goi": ["bắp nếp", "ngô sáp"]},
        {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": []},
    ]
    for q in (
        "kỹ thuật canh tác ngô nếp",
        "quy trình canh tác lúa",
        "kỹ thuật canh tác ngô nếp là gì",
    ):
        assert (
            classify_unanchored_agronomic_query(
                q,
                mentioned_entities=ents,
                local_index=idx,
                embed_fn=rag.embed_query_fn,
            )
            is None
        ), f"Expected Anchored GraphRAG (None) for {q!r}"

    r_nn = client.post("/api/ask", json={"query": "kỹ thuật canh tác ngô nếp", "use_local_ai": False}).json()
    assert r_nn["refused"] is False
    ans_nn = r_nn["answer"].lower()
    assert "chưa có mục định nghĩa khái niệm riêng về «canh tác»" not in ans_nn
    assert "ngô nếp" in ans_nn

    # F-06 guardrail must remain intact for out-of-corpus residual concepts
    r_nm = client.post("/api/ask", json={"query": "trồng dưa lưới trong nhà màng là gì", "use_local_ai": False}).json()
    assert r_nm["status"] == "not_found"
    assert r_nm["refused"] is True


def test_multi_clause_anchored_entity_la_gi_not_hijacked_by_concept_qa(v60_env: Any) -> None:
    from wikicrop_kg.web.concept_qa import classify_unanchored_agronomic_query

    client, idx, rag = v60_env
    for q in (
        "Bưởi da xanh thuộc họ thực vật nào và danh pháp khoa học là gì?",
        "Giống ngô HQ2000 do cơ quan nào chọn tạo và đặc điểm là gì?",
        "Độ Brix của bưởi da xanh là gì?",
    ):
        assert (
            classify_unanchored_agronomic_query(
                q,
                local_index=idx,
                embed_fn=rag.embed_query_fn,
            )
            is None
        ), f"Expected Anchored GraphRAG (None) for {q!r}"

    r_buoi = client.post(
        "/api/ask",
        json={"query": "Bưởi da xanh thuộc họ thực vật nào và danh pháp khoa học là gì?", "use_local_ai": False},
    ).json()
    assert r_buoi["status"] == "answered"
    assert r_buoi["refused"] is False
    ans_buoi = r_buoi["answer"].lower()
    assert "chưa có mục định nghĩa" not in ans_buoi
    assert "rutaceae" in ans_buoi
    assert "citrus maxima" in ans_buoi
    assert len(r_buoi.get("relationships") or []) >= 1
    assert r_buoi.get("graph_mode") != "empty"

    r_hq = client.post(
        "/api/ask",
        json={"query": "Giống ngô HQ2000 do cơ quan nào chọn tạo và đặc điểm là gì?", "use_local_ai": False},
    ).json()
    assert r_hq["refused"] is False
    ans_hq = r_hq["answer"].lower()
    assert "hq2000" in ans_hq
    assert "chưa có mục định nghĩa" not in ans_hq

    # F-06 guardrail must remain intact for out-of-corpus residual concepts
    r_nm = client.post("/api/ask", json={"query": "trồng dưa lưới trong nhà màng là gì", "use_local_ai": False}).json()
    assert r_nm["status"] == "not_found"
    assert r_nm["refused"] is True
