"""TDD suite for WikiCrop-KG v7.4 Query Coverage & Entity Hygiene (`specs/v7_4_query_coverage/`)."""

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
from wikicrop_kg.graph.synthesizer import (
    OfflineEvidenceSynthesizer,
    _extract_query_pest_phrases,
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


@pytest.fixture(scope="module")
def v60_client() -> Any:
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
        transport=OfflineEvidenceSynthesizer(),
        min_cosine=0.80,
    )
    app = create_app(engine=rag, explorer=Neo4jExplorer(None), local_ai_backend=_NullSLMBackend())
    with TestClient(app) as client:
        yield client


def test_local_index_hydrates_relationship_names_and_masks_compounds() -> None:
    idx_dir = Path("data/graphrag_index_v60")
    if not (idx_dir / "manifest.json").is_file():
        pytest.skip("data/graphrag_index_v60 not available")
    idx = LocalGraphRAGIndex(idx_dir)
    xc = [r for r in idx.relationships if r.get("rel_type") == "XEN_CANH_VOI"]
    assert xc, "Expected XEN_CANH_VOI edges in v60 index"
    assert all(r.get("src_name") and r.get("dst_name") for r in xc[:10])
    assert all(r.get("src_labels") and r.get("dst_labels") for r in xc[:10])

    # Numeric constraints support Brix and wider pH context
    ph_c = parse_numeric_constraints("cây trồng nào thích hợp đất có độ pH từ 5.5 đến 6.5?")
    assert ph_c and ph_c[0]["op"] == "between" and ph_c[0]["unit"] == "ph"
    assert ph_c[0]["min_val"] == pytest.approx(5.5) and ph_c[0]["max_val"] == pytest.approx(6.5)

    brix_c = parse_numeric_constraints("giống nào có độ Brix trên 12?")
    assert brix_c and brix_c[0]["op"] == ">" and brix_c[0]["unit"] == "brix"

    # Strict evaluation distinguishes contained vs overlap vs mismatch
    assert (
        evaluate_fact_constraints_strict(
            {"fact_type": "QuanSatTinhTrang", "trait_name": "Năng suất", "gia_tri_min": 6.0, "gia_tri_max": 8.0, "canonical_unit": "tấn/ha"},
            parse_numeric_constraints("năng suất trên 8 tấn/ha"),
        )
        == "mismatch"
    )
    assert (
        evaluate_fact_constraints_strict(
            {"fact_type": "QuanSatTinhTrang", "trait_name": "Năng suất", "gia_tri_min": 8.5, "gia_tri_max": 9.5, "canonical_unit": "tấn/ha"},
            parse_numeric_constraints("năng suất trên 8 tấn/ha"),
        )
        == "contained"
    )
    assert (
        evaluate_fact_constraints_strict(
            {"fact_type": "QuanSatTinhTrang", "trait_name": "Thời gian sinh trưởng", "gia_tri_min": 95.0, "gia_tri_max": 100.0, "canonical_unit": "ngày"},
            parse_numeric_constraints("thời gian sinh trưởng dưới 95 ngày"),
        )
        == "mismatch"
    )

    # Pest phrase cleaner strips trailing interrogatives
    cleaned_phrases = _extract_query_pest_phrases("Lúa ST25 có kháng bệnh đạo ôn không?")
    assert all("không" not in p for p in cleaned_phrases)


def test_concept_definition_xen_canh_no_spurious_cam_canh(v60_client: Any) -> None:
    r = v60_client.post("/api/ask", json={"query": "xen canh là gì", "use_local_ai": False}).json()
    assert r["status"] == "answered"
    assert r["refused"] is False
    ent_names = {str(e.get("ten") or "") for e in (r.get("entities") or [])}
    assert "Cam Canh" not in ent_names
    assert "Cải bẹ xanh" not in ent_names
    rel_types = {str(rel.get("rel_type") or "") for rel in (r.get("relationships") or [])}
    assert "XEN_CANH_VOI" in rel_types
    # Every entity shown must genuinely participate in an XEN_CANH_VOI edge
    edge_keys = {
        k
        for rel in (r.get("relationships") or [])
        if rel.get("rel_type") == "XEN_CANH_VOI"
        for k in (rel.get("src_key"), rel.get("dst_key"))
    }
    assert all(e.get("entity_key") in edge_keys for e in (r.get("entities") or []))
    assert "xen canh" in r["answer"].lower()


def test_metric_and_practice_definitions_brix_ph_rootstock_ipm_fertilizer(v60_client: Any) -> None:
    for q in (
        "gốc ghép là gì",
        "độ Brix là gì",
        "độ pH đất là gì",
        "độ bền gel là gì",
        "luân canh là gì",
        "thời gian cách ly là gì",
        "quản lý dịch hại tổng hợp IPM là gì",
        "bón lót và bón thúc khác nhau thế nào",
    ):
        r = v60_client.post("/api/ask", json={"query": q, "use_local_ai": False}).json()
        assert r["refused"] is False, f"Expected answered/partial for {q!r}, got {r}"
        assert r["summary_paragraphs"], f"Missing summary_paragraphs for {q!r}"
        ent_names = {str(e.get("ten") or "").lower() for e in (r.get("entities") or [])}
        assert "cam canh" not in ent_names, f"Spurious Cam Canh in {q!r}"
        assert "phân tổng hợp" not in ent_names, f"Spurious phân tổng hợp in {q!r}"
        assert "nhóm cúc tổng hợp" not in ent_names, f"Spurious Nhóm Cúc tổng hợp in {q!r}"

    r_gel = v60_client.post("/api/ask", json={"query": "độ bền gel là gì", "use_local_ai": False}).json()
    assert "irri" in r_gel["answer"].lower() or "gel" in r_gel["answer"].lower()

    r_fert = v60_client.post("/api/ask", json={"query": "bón lót và bón thúc khác nhau thế nào", "use_local_ai": False}).json()
    subjects = {str(sp.get("subject") or "").lower() for sp in (r_fert.get("key_specs") or [])}
    assert any("bón lót" in s for s in subjects) and any("bón thúc" in s for s in subjects)


def test_relation_centric_corpus_queries(v60_client: Any) -> None:
    cases = [
        ("những cây nào trồng xen canh với nhau?", "XEN_CANH_VOI"),
        ("những cây nào thường luân canh với nhau?", "LUAN_CANH_VOI"),
        ("cây nào dùng làm gốc ghép?", "LAM_GOC_GHEP_CHO"),
        ("cây nào trồng để hỗ trợ chắn gió?", "HO_TRO_CHAN_GIO"),
        ("những côn trùng nào là môi giới truyền bệnh trên cây trồng?", "TRUYEN_BOI"),
        ("sâu bệnh nào có ký chủ phụ là cỏ dại?", "CO_KY_CHU_PHU"),
        ("giống nào kế nhiệm hoặc thay thế giống cũ?", "KE_NHIEM"),
    ]
    for q, expected_rt in cases:
        r = v60_client.post("/api/ask", json={"query": q, "use_local_ai": False}).json()
        assert r["status"] == "answered", f"Failed status for {q!r}: {r['status']} / {r['answer'][:120]}"
        assert r["refused"] is False
        rts = {str(rel.get("rel_type") or "") for rel in (r.get("relationships") or [])}
        assert expected_rt in rts, f"Expected {expected_rt} for {q!r}, got {rts}"
        ent_names = {str(e.get("ten") or "") for e in (r.get("entities") or [])}
        assert "Dừa thường" not in ent_names
        assert "Mít thường" not in ent_names
        if expected_rt == "CO_KY_CHU_PHU":
            assert "cỏ lồng vực" in r["answer"].lower() or "cỏ đuôi phượng" in r["answer"].lower() or "cỏ môi" in r["answer"].lower()
            assert "gorop" not in r["answer"].lower()


def test_numeric_and_range_constraints(v60_client: Any) -> None:
    # 1) Yield > 8 t/ha: OM5451 (6-8 t/ha) must NOT appear as meeting > 8
    r_y = v60_client.post("/api/ask", json={"query": "giống lúa nào có năng suất trên 8 tấn/ha?", "use_local_ai": False}).json()
    assert r_y["refused"] is False
    for sp in r_y.get("key_specs") or []:
        if "om5451" in str(sp.get("subject") or "").lower():
            pytest.fail(f"OM5451 (6-8 tấn/ha) should not pass > 8 tấn/ha filter: {sp}")

    # 2) Extreme impossible threshold -> honest refusal/explanation, no false match
    r_ext = v60_client.post("/api/ask", json={"query": "giống lúa nào có năng suất trên 50 tấn/ha?", "use_local_ai": False}).json()
    assert r_ext["refused"] is False
    assert "không có" in r_ext["answer"].lower() or "chưa ghi nhận" in r_ext["answer"].lower()

    # 3) Duration < 95 days: OM9921 (95-100) must NOT appear as meeting < 95
    r_d = v60_client.post("/api/ask", json={"query": "giống lúa nào có thời gian sinh trưởng dưới 95 ngày?", "use_local_ai": False}).json()
    assert r_d["refused"] is False
    for sp in r_d.get("key_specs") or []:
        if "om9921" in str(sp.get("subject") or "").lower():
            pytest.fail(f"OM9921 (95-100 ngày) should not pass < 95 ngày filter: {sp}")

    # 4) Unanchored pH range 5.5-6.5
    r_ph = v60_client.post("/api/ask", json={"query": "cây trồng nào thích hợp đất có độ pH từ 5.5 đến 6.5?", "use_local_ai": False}).json()
    assert r_ph["refused"] is False
    assert r_ph["key_specs"]


def test_global_banned_bvtv_catalog_and_nutrient_season_inverse(v60_client: Any) -> None:
    r_ban = v60_client.post("/api/ask", json={"query": "danh sách các hoạt chất thuốc BVTV bị cấm ở Việt Nam?", "use_local_ai": False}).json()
    assert r_ban["refused"] is False
    ans_low = r_ban["answer"].lower()
    assert "paraquat" in ans_low
    assert "fipronil" in ans_low
    assert "chlorpyrifos" in ans_low
    assert "spinetoram" not in ans_low
    assert all(str(e.get("ten") or "") != "Việt Nam" for e in (r_ban.get("entities") or []))

    r_vit = v60_client.post("/api/ask", json={"query": "những cây trồng nào giàu vitamin C?", "use_local_ai": False}).json()
    assert r_vit["refused"] is False
    assert r_vit["key_specs"]
    assert "vitamin c" in r_vit["answer"].lower()

    r_sea = v60_client.post("/api/ask", json={"query": "những cây nào gieo trồng vào vụ Đông Xuân?", "use_local_ai": False}).json()
    assert r_sea["refused"] is False
    ent_names_sea = {str(e.get("ten") or "").lower() for e in (r_sea.get("entities") or [])}
    assert "lúc gieo" not in ent_names_sea
    assert "giống gieo vào mùa thu" not in ent_names_sea
    assert r_sea["key_specs"]
    assert all(str(sp.get("subject") or "").strip() for sp in r_sea["key_specs"])


def test_yes_no_verification_cross_crop_and_pest_resistance(v60_client: Any) -> None:
    r_xc = v60_client.post("/api/ask", json={"query": "Chôm chôm có trồng xen canh với cây họ Đậu được không?", "use_local_ai": False}).json()
    assert r_xc["refused"] is False
    first_para = (r_xc["summary_paragraphs"][0] if r_xc.get("summary_paragraphs") else r_xc["answer"]).lower()
    assert first_para.startswith("có")
    assert "chôm chôm" in first_para and "họ đậu" in first_para
    assert "cây dừa" not in first_para

    r_res = v60_client.post("/api/ask", json={"query": "Lúa ST25 có kháng bệnh đạo ôn không?", "use_local_ai": False}).json()
    assert r_res["refused"] is False
    assert "đạo ôn không" not in r_res["answer"].lower()
    assert "các giống ghi nhận khả năng kháng" not in r_res["answer"].lower()
    assert "st25" in r_res["answer"].lower()


def test_ood_and_non_kg_crop_guards_preserved(v60_client: Any) -> None:
    for q in (
        "cách nấu chè bưởi ngon tại nhà?",
        "Kỹ thuật trồng và bón phân cho cây cà phê vối?",
        "Năng suất giống sắn KM94 là bao nhiêu?",
    ):
        r = v60_client.post("/api/ask", json={"query": q, "use_local_ai": False}).json()
        assert r["refused"] is True, f"Expected refused=True for {q!r}, got {r}"
