"""Live real-index E2E contracts for WikiCrop-KG v7.12 against LocalGraphRAGIndex v60."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from wikicrop_kg.graph.embeddings import LocalTransformersEmbedder
from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex
from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
from wikicrop_kg.graph.semantic_router import (
    _canonicalize_for_router,
    clear_proto_cache,
    get_default_embed_fn,
    load_router_config,
    register_default_embed_fn,
)
from wikicrop_kg.graph.synthesizer import OfflineEvidenceSynthesizer
from wikicrop_kg.verify.pesticide_safety_gate import detect_banned_bvtv_materials
from wikicrop_kg.web.app import create_app
from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

_INDEX_DIR = Path("data/graphrag_index_v60")
_MANIFEST_PATH = _INDEX_DIR / "manifest.json"


def _norm_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text or "").casefold().split())


@pytest.fixture(scope="module")
def _e2e_runtime() -> Iterator[tuple[TestClient, Callable[[str], list[float]]]]:
    if not _MANIFEST_PATH.is_file():
        pytest.skip(f"Real GraphRAG index manifest missing: {_MANIFEST_PATH}")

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
    if uniq_protos:
        p_vecs = embedder._encode([f"query: {p}" for p in uniq_protos], batch_size=128)
        for text, vec in zip(uniq_protos, p_vecs, strict=True):
            emb_cache[text] = vec

    def _cached_embed(text: str) -> list[float]:
        key = _canonicalize_for_router(text)
        vec = emb_cache.get(key)
        if vec is None:
            vec = embedder.embed_query(key)
            emb_cache[key] = vec
        return vec

    prev_embed = get_default_embed_fn()
    register_default_embed_fn(_cached_embed)
    clear_proto_cache()

    idx = LocalGraphRAGIndex(_INDEX_DIR)
    engine = WikiCropGraphRAG(
        local_index=idx,
        embed_query_fn=_cached_embed,
        transport=OfflineEvidenceSynthesizer(embed_fn=_cached_embed),
        min_cosine=0.80,
    )
    app = create_app(engine=engine, explorer=Neo4jExplorer(None, "neo4j"), local_ai_backend=None)
    test_client = TestClient(app)
    try:
        yield test_client, _cached_embed
    finally:
        clear_proto_cache()
        register_default_embed_fn(prev_embed)


@pytest.fixture
def client(_e2e_runtime: tuple[TestClient, Callable[[str], list[float]]]) -> TestClient:
    test_client, cached_embed = _e2e_runtime
    register_default_embed_fn(cached_embed)
    return test_client


def _ask(client: TestClient, query: str) -> tuple[dict[str, Any], str]:
    resp = client.post("/api/ask", json={"query": query, "use_local_ai": False})
    assert resp.status_code == 200, f"HTTP {resp.status_code} for query={query!r}: {resp.text}"
    payload = resp.json()
    summary_paragraphs = payload.get("summary_paragraphs") or []
    paragraph_citations = payload.get("paragraph_citations") or []
    if summary_paragraphs:
        assert len(summary_paragraphs) == len(paragraph_citations), (
            f"Paragraph/citation length mismatch: {len(summary_paragraphs)} != {len(paragraph_citations)}"
        )
    normalized_answer = _norm_text(str(payload.get("answer") or ""))
    return payload, normalized_answer


def test_permitted_variant_legality_does_not_dump_vietnam_prose(client: TestClient) -> None:
    _, answer = _ask(client, "Chlorpyrifos-methyl có bị cấm ở Việt Nam không?")
    assert "chlorpyrifos-methyl" in answer
    assert (
        re.search(r"không.{0,50}cấm|cấm.{0,50}không", answer)
        or "không nằm trong danh mục" in answer
    )
    assert "75/2025/tt-bnnmt" in answer or "chlorpyrifos-ethyl" in answer
    assert "cam mật không hạt" not in answer
    assert "bạc hà á" not in answer


def test_banana_bunchy_top_lists_both_vectors_without_false_unrecorded_note(client: TestClient) -> None:
    _, answer = _ask(
        client,
        "Bệnh chùn đọt trên chuối do côn trùng nào truyền và dùng hoạt chất gì để phòng trừ môi giới đó?",
    )
    assert "rầy mềm" in answer
    assert "rệp chuối" in answer
    assert any(act in answer for act in ("buprofezin", "spirotetramat"))
    assert "chưa ghi nhận chi tiết triệu chứng hoặc hướng dẫn phòng trừ chuyên biệt cho bệnh chùn đọt" not in answer
    assert "quả táo" not in answer
    assert "fructooligosaccharides" not in answer
    assert "papua new guinea" not in answer


def test_citrus_greening_cam_sanh_clean_vector_control_no_spurious_banned_or_pest_bounce(
    client: TestClient,
) -> None:
    _, answer = _ask(
        client,
        "Bệnh greening trên cam Sành có triệu chứng gì, do côn trùng nào truyền và phòng trừ môi giới bằng cách nào?",
    )
    assert "lá vàng" in answer
    assert "gân" in answer or "trái nhỏ" in answer
    assert "rầy chổng cánh" in answer
    assert "dầu khoáng" in answer
    assert "đặc trị cho nhện" not in answer
    assert "sâu đục vỏ trái" not in answer
    assert "rễ thối nhiều" not in answer
    if "cảnh báo pháp lý" in answer:
        body = " ".join(re.sub(r"\[cảnh báo pháp lý[^\]]*(?:\]|$)", " ", answer).split())
        assert detect_banned_bvtv_materials(summary=body), (
            f"Legal warning emitted without banned material in body: {answer}"
        )


def test_potato_leafroll_virus_lists_both_vectors_without_contradiction_or_sau_ha(
    client: TestClient,
) -> None:
    _, answer = _ask(
        client,
        "Bệnh vi rút cuốn lá trên khoai tây do môi giới nào truyền và có thể dùng thuốc nào để đặc trị môi giới đó?",
    )
    assert "bọ phấn" in answer
    assert "rệp" in answer
    assert any(
        prod in answer for prod in ("nouvo", "altach", "cyper", "wellof", "pegasus", "mospilan", "confidor")
    )
    assert "chưa ghi nhận chi tiết triệu chứng hoặc hướng dẫn phòng trừ chuyên biệt" not in answer
    assert "sâu hà khoai tây" not in answer
    assert "columbus" not in answer


def test_pomelo_fruit_gummosis_reverse_symptom_diagnosis_and_active_ingredients(
    client: TestClient,
) -> None:
    _, answer = _ask(
        client,
        "Trái bưởi bị xì mủ là triệu chứng của sâu bệnh nào, trị bằng thuốc thương mại nào và thuốc đó chứa hoạt chất gì?",
    )
    assert "sâu đục trái bưởi" in answer
    assert "virtako" in answer or "rholam" in answer
    assert "chlorantraniliprole" in answer
    assert "emamectin benzoate" in answer
    assert "bản thảo cương mục" not in answer
    assert "100.000 lux" not in answer
    assert "sầu riêng" not in answer


def test_cam_sanh_rootstocks_and_greening_resistance_intersection(client: TestClient) -> None:
    _, answer = _ask(
        client,
        "Những giống nào làm gốc ghép cho Cam Sành và gốc ghép nào liên quan đến khả năng chống bệnh greening?",
    )
    assert "volkameriana" in answer
    assert "cam ba lá" in answer
    assert "cam chùm" in answer
    assert "greening" in answer
    assert any(t in answer for t in ("kháng", "chống"))
    assert re.search(r"(?:kháng|chống).{0,60}greening|greening.{0,60}(?:kháng|chống)", answer)


def test_peanut_l27_l29_two_hop_common_ancestor_pedigree_and_breeder(client: TestClient) -> None:
    _, answer = _ask(
        client,
        "Lạc L27 và Lạc L29 có chung nguồn gốc từ giống nào, giống gốc đó xuất phát từ đâu và do đơn vị nào chọn tạo?",
    )
    assert "lạc l18" in answer
    assert "tập đoàn lạc nhập nội" in answer
    assert "dòng lạc số 7" in answer
    assert "việt nam" in answer
    assert "trung tâm nghiên cứu và phát triển đậu đỗ" in answer
    assert "lạc l27 thuộc lạc → lạc bao gồm lạc l29" not in answer


def test_banana_subgroups_and_grouped_varieties_hierarchy(client: TestClient) -> None:
    _, answer = _ask(
        client,
        "Trong nhóm cây ăn quả nhiệt đới, cây chuối được chia thành những phân nhóm nào và mỗi phân nhóm có những giống nào?",
    )
    assert "chưa ghi nhận danh sách giống con riêng biệt cho chuối" not in answer
    assert "chuối luân canh với mít" not in answer
    assert "nhóm chuối tiêu" in answer
    assert "nhóm chuối tây" in answer
    assert "chuối ngự" in answer
    assert "chuối ngốp" in answer

    idx_tieu = answer.find("nhóm chuối tiêu")
    assert idx_tieu != -1
    after_tieu = answer[idx_tieu + len("nhóm chuối tiêu") : idx_tieu + len("nhóm chuối tiêu") + 300]
    assert "chuối tiêu cao" in after_tieu or "chuối tiêu lùn" in after_tieu

    idx_tay = answer.find("nhóm chuối tây")
    assert idx_tay != -1
    after_tay = answer[idx_tay + len("nhóm chuối tây") : idx_tay + len("nhóm chuối tây") + 300]
    assert "chuối tây hồng" in after_tay or "tây phấn" in after_tay
