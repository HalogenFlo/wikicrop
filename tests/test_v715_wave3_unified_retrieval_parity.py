"""Wave 3 TDD behavioral tests for unified retrieval parity across local, graph, and Neo4j-offline paths."""

from __future__ import annotations

import contextlib
import importlib
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from tests.fakes_v715 import (
    CanonicalFakeExplorer,
    CanonicalFakeLocalIndex,
    CanonicalFakeTransport,
    make_canonical_entity,
    make_canonical_fact,
)


def _import_safety_filters() -> Any:
    """Import safety_filters from whichever wikicrop_kg subpackage exports it."""
    candidates = (
        "wikicrop_kg.graph.safety_filters",
        "wikicrop_kg.retrieval.safety_filters",
        "wikicrop_kg.core.safety_filters",
        "wikicrop_kg.verify.safety_filters",
    )
    for mod_name in candidates:
        try:
            return importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
    raise ModuleNotFoundError(
        f"Could not import safety_filters from any of: {', '.join(candidates)}"
    )


def _assert_balanced_cypher(expr: str) -> None:
    """Verify parentheses, square brackets, and single quotes are balanced in a Cypher predicate."""
    assert isinstance(expr, str) and expr.strip()
    paren_depth = 0
    bracket_depth = 0
    in_quote = False
    prev = ""
    for ch in expr:
        if ch == "'" and prev != "\\":
            in_quote = not in_quote
        elif not in_quote:
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                paren_depth -= 1
                assert paren_depth >= 0, f"Unbalanced ')' in Cypher predicate: {expr}"
            elif ch == "[":
                bracket_depth += 1
            elif ch == "]":
                bracket_depth -= 1
                assert bracket_depth >= 0, f"Unbalanced ']' in Cypher predicate: {expr}"
        prev = ch
    assert not in_quote, f"Unclosed single quote in Cypher predicate: {expr}"
    assert paren_depth == 0, f"Unbalanced parentheses in Cypher predicate: {expr}"
    assert bracket_depth == 0, f"Unbalanced brackets in Cypher predicate: {expr}"


def _extract_cypher_predicate(mod: Any, names: tuple[str, ...], *call_args: str) -> str:
    """Resolve a Cypher predicate helper function or string constant from safety_filters."""
    for name in names:
        obj = getattr(mod, name, None)
        if obj is None:
            continue
        if isinstance(obj, str):
            return obj
        if callable(obj):
            try:
                res = obj(*call_args) if call_args else obj()
            except TypeError:
                res = obj()
            if isinstance(res, str):
                return res
    raise AssertionError(f"Expected one of {names} in {mod.__name__}")


# ---------------------------------------------------------------------------
# 1. safety_filters.py
# ---------------------------------------------------------------------------


def test_safety_filters_python_predicates_reject_unsafe_rows() -> None:
    sf = _import_safety_filters()

    # is_safe_doc
    assert sf.is_safe_doc({"page_id": 101, "title": "Lúa", "page_type": "article"}) is True
    for bad_type in ("main_page", "list", "variety_list", "LIST", "Variety_List"):
        assert sf.is_safe_doc({"page_id": 1, "title": "Danh sách", "page_type": bad_type}) is False
    assert sf.is_safe_doc({"page_id": 1, "title": "Main Page"}) is False
    assert sf.is_safe_doc({"page_id": 1, "title": "Lúa", "source_quarantined": True}) is False
    assert sf.is_safe_doc({"page_id": 1, "title": "Lúa", "exclude_from_retrieval": True}) is False

    # is_safe_text_unit
    assert sf.is_safe_text_unit({
        "unit_id": "u:101:1",
        "page_title": "Lúa",
        "heading_path": "Lúa > Kỹ thuật canh tác",
        "clean_text": "Làm đất kỹ trước khi gieo sạ.",
    }) is True
    for bad_type in ("main_page", "list", "variety_list"):
        assert sf.is_safe_text_unit({
            "unit_id": "u:1:1",
            "page_type": bad_type,
            "clean_text": "Nội dung danh sách.",
        }) is False
    assert sf.is_safe_text_unit({"unit_id": "u:1:2", "clean_text": "ok", "source_quarantined": True}) is False
    assert sf.is_safe_text_unit({"unit_id": "u:1:3", "clean_text": "ok", "exclude_from_retrieval": True}) is False
    assert sf.is_safe_text_unit({"unit_id": "u:1:4", "clean_text": "ok", "is_reference_section": True}) is False
    assert sf.is_safe_text_unit({
        "unit_id": "u:1:5",
        "heading_path": "Lúa > Tài liệu tham khảo",
        "clean_text": "Tài liệu đọc thêm.",
    }) is False
    assert sf.is_safe_text_unit({
        "unit_id": "u:1:6",
        "section_path": "Tham khảo",
        "clean_text": "Nguồn trích dẫn.",
    }) is False
    assert sf.is_safe_text_unit({
        "unit_id": "u:1:7",
        "clean_text": "Nguồn Wikipedia, truy cập ngày 14/02/2025.",
    }) is False
    assert sf.is_safe_text_unit({
        "unit_id": "u:1:8",
        "clean_text": "Nguồn Wikipedia, Truy cập ngày 14/02/2025.",
    }) is False

    # is_safe_rel
    assert sf.is_safe_rel({"src_key": "crop:lua", "dst_key": "var:om18", "rel_type": "BAO_GOM"}) is True
    assert sf.is_safe_rel({"src_key": "a", "dst_key": "b", "source_quarantined": True}) is False
    assert sf.is_safe_rel({"src_key": "a", "dst_key": "b", "inferred_page_context": True}) is False

    # is_safe_fact
    assert sf.is_safe_fact({"fact_id": "obs:1", "subject_key": "var:om18"}) is True
    assert sf.is_safe_fact({"fact_id": "obs:2", "source_quarantined": True}) is False
    assert sf.is_safe_fact({"fact_id": "obs:3", "exclude_from_retrieval": True}) is False
    assert sf.is_safe_fact({"fact_id": "obs:4", "unit_anomaly": True}) is False

    # is_safe_entity
    assert sf.is_safe_entity({"entity_key": "crop:lua", "ten": "Lúa"}) is True
    assert sf.is_safe_entity({"entity_key": "crop:bad", "source_quarantined": True}) is False
    assert sf.is_safe_entity({"entity_key": "crop:exc", "exclude_from_retrieval": True}) is False


def test_safety_filters_cypher_helpers_are_balanced_and_cover_v7_predicates() -> None:
    sf = _import_safety_filters()

    doc_pred = _extract_cypher_predicate(
        sf,
        ("doc_safe_cypher", "doc_safe_filter", "cypher_doc_safe_filter", "DOC_SAFE_FILTER"),
        "doc",
    )
    unit_pred = _extract_cypher_predicate(
        sf,
        ("unit_safe_cypher", "unit_safe_filter", "cypher_unit_safe_filter", "UNIT_SAFE_FILTER"),
        "u",
    )
    rel_pred = _extract_cypher_predicate(
        sf,
        ("rel_safe_cypher", "rel_safe_filter", "cypher_rel_safe_filter", "REL_SAFE_FILTER"),
        "r",
    )

    for pred in (doc_pred, unit_pred, rel_pred):
        _assert_balanced_cypher(pred)

    assert "list" in doc_pred.lower()
    assert "variety_list" in doc_pred.lower()
    assert "main_page" in doc_pred.lower()
    assert "toLower" in unit_pred
    assert "tham khảo" in unit_pred.lower()
    assert "truy cập ngày" in unit_pred.lower()
    assert "inferred_page_context" in rel_pred


# ---------------------------------------------------------------------------
# 2. cross_encoder.py
# ---------------------------------------------------------------------------


def test_cross_encoder_reuses_single_executor_and_closes_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    import wikicrop_kg.retrieval.cross_encoder as ce_mod

    created_pools: list[Any] = []
    orig_pool_cls = ce_mod.ThreadPoolExecutor

    class SpyThreadPoolExecutor:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._inner = orig_pool_cls(*args, **kwargs)
            self.shutdown_calls: list[dict[str, Any]] = []
            created_pools.append(self)

        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            return self._inner.submit(fn, *args, **kwargs)

        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            self.shutdown_calls.append({"wait": wait, "cancel_futures": cancel_futures})
            self._inner.shutdown(wait=wait, cancel_futures=cancel_futures)

    class FakeTensor:
        def __init__(self, rows: list[list[float]]) -> None:
            self._rows = rows
            self.ndim = 2
            self.shape = (len(rows), len(rows[0]) if rows else 0)

        def squeeze(self, _dim: int) -> FakeTensor:
            return self

        def tolist(self) -> list[float]:
            return [r[0] for r in self._rows]

    fake_torch = SimpleNamespace(no_grad=contextlib.nullcontext)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(ce_mod, "ThreadPoolExecutor", SpyThreadPoolExecutor)

    reranker = ce_mod.LocalCrossEncoderReranker(model_name="fake/local-ce", timeout_s=2.0)
    monkeypatch.setattr(reranker, "_try_lazy_load", lambda: True)
    reranker._tokenizer = lambda pairs, **_kw: {"pairs": pairs}
    reranker._model = lambda **kw: SimpleNamespace(
        logits=FakeTensor([[0.1 + 0.3 * i] for i in range(len(kw["pairs"]))])
    )

    docs = [
        {"id": "d1", "text": "Cây tiêu trồng ở Tây Nguyên."},
        {"id": "d2", "text": "Giống lúa OM 18 chịu mặn khá."},
    ]
    for _ in range(3):
        out = reranker.rerank("OM 18 chịu mặn", docs, top_k=2)
        assert len(out) == 2

    assert len(created_pools) == 1
    assert created_pools[0].shutdown_calls == []

    reranker.close()
    assert len(created_pools[0].shutdown_calls) == 1
    reranker.close()

    # Fallback mode without neural model should still close cleanly
    fallback_reranker = ce_mod.LocalCrossEncoderReranker(model_name=None)
    res_fb = fallback_reranker.rerank("OM 18", docs)
    assert res_fb[0]["id"] == "d2"
    fallback_reranker.close()


# ---------------------------------------------------------------------------
# 3. graphrag_index.py
# ---------------------------------------------------------------------------


def _load_local_graphrag_index(idx_cls: Any, index_dir: Path) -> Any:
    """Load LocalGraphRAGIndex using whichever factory/constructor signature it exposes."""
    for factory_name in ("from_index_dir", "from_dir", "load"):
        factory = getattr(idx_cls, factory_name, None)
        if callable(factory):
            return factory(index_dir)
    return idx_cls(index_dir)


def test_graphrag_index_empty_unit_embeddings_no_index_error(tmp_path: Path) -> None:
    import wikicrop_kg.graph.graphrag_index as gi_mod

    abbrev_re = gi_mod._CASE_SENSITIVE_ABBREV_FIND_RE
    assert abbrev_re.search("Bón vôi CaO cải tạo đất chua phèn cho lúa") is not None
    assert abbrev_re.search("Giống lúa nào có năng suất cao và ổn định?") is None

    for name in ("entities.jsonl", "relationships.jsonl", "facts.jsonl", "text_units.jsonl", "communities.jsonl"):
        (tmp_path / name).write_text("", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(
        json.dumps({"embedding_backend": "hash", "embedding_model": "hash-8", "embedding_dim": 8}),
        encoding="utf-8",
    )

    # 1) 2D empty matrix (0, 8)
    np.savez(
        tmp_path / "embeddings.npz",
        unit_embeddings=np.empty((0, 8), dtype=np.float32),
        unit_ids=np.array([], dtype=str),
        community_embeddings=np.empty((0, 8), dtype=np.float32),
        community_keys=np.array([], dtype=str),
    )

    idx_cls = gi_mod.LocalGraphRAGIndex
    idx_2d = _load_local_graphrag_index(idx_cls, tmp_path)
    res_2d = idx_2d.search_local("lúa", [0.1] * 8, top_k_units=5, top_k_entities=5)
    assert isinstance(res_2d, dict)

    # 2) 1D empty array (0,) must also not raise IndexError
    np.savez(
        tmp_path / "embeddings.npz",
        unit_embeddings=np.array([], dtype=np.float32),
        unit_ids=np.array([], dtype=str),
        community_embeddings=np.array([], dtype=np.float32),
        community_keys=np.array([], dtype=str),
    )
    idx_1d = _load_local_graphrag_index(idx_cls, tmp_path)
    res_1d = idx_1d.search_local("lúa", [0.1] * 8, top_k_units=5, top_k_entities=5)
    assert isinstance(res_1d, dict)


# ---------------------------------------------------------------------------
# 4. UnifiedRetrievalEngine
# ---------------------------------------------------------------------------


def _build_engine_for_parity() -> Any:
    from wikicrop_kg.retrieval.engine import UnifiedRetrievalEngine

    entities = [
        make_canonical_entity(
            entity_key="crop:lua",
            ten="Lúa",
            label="CayTrong",
            cach_goi=["cây lúa", "Oryza sativa"],
            dedicated_page_id=101,
            fact_count=2,
            degree=5,
        ),
        make_canonical_entity(
            entity_key="var:om18",
            ten="OM 18",
            label="GiongCay",
            cach_goi=["OM18", "giống lúa OM 18"],
            dedicated_page_id=102,
            fact_count=2,
            degree=4,
        ),
        make_canonical_entity(
            entity_key="pest:dao_on",
            ten="Bệnh đạo ôn",
            label="SauBenh",
            cach_goi=["đạo ôn"],
            dedicated_page_id=103,
            fact_count=1,
            degree=3,
        ),
        make_canonical_entity(
            entity_key="crop:cai",
            ten="Cải",
            label="CayTrong",
            has_dedicated_page=False,
            fact_count=0,
            degree=1,
        ),
        make_canonical_entity(
            entity_key="crop:hanh",
            ten="Hành",
            label="CayTrong",
            has_dedicated_page=False,
            fact_count=0,
            degree=1,
        ),
        make_canonical_entity(
            entity_key="crop:nghe",
            ten="Nghệ",
            label="CayTrong",
            has_dedicated_page=False,
            fact_count=0,
            degree=1,
        ),
    ]
    relationships = [
        {"src_key": "crop:lua", "dst_key": "var:om18", "rel_type": "BAO_GOM", "unit_id": "u:102:1"},
        {"src_key": "crop:lua", "dst_key": "pest:dao_on", "rel_type": "BI_HAI_BOI", "unit_id": "u:103:1"},
    ]
    facts = [
        make_canonical_fact(
            fact_id="obs:om18_yield_q34",
            fact_type="QuanSatTinhTrang",
            subject_key="var:om18",
            subject_name="OM 18",
            trait_name="Năng suất",
            raw_value="6.5-8.0 tấn/ha",
            unit_raw="tấn/ha",
            summary="",
            evidence=[{"unit_id": "u:102:1", "page_title": "OM 18", "quote": "Năng suất đạt 6.5-8.0 tấn/ha."}],
        ),
        make_canonical_fact(
            fact_id="step:lua_bon_phan",
            fact_type="BuocCanhTac",
            subject_key="crop:lua",
            subject_name="Lúa",
            summary="Bón phân cân đối và cải tạo đất phèn trước khi gieo sạ lúa.",
            evidence=[{"unit_id": "u:101:1", "page_title": "Lúa", "quote": "Bón phân cân đối giúp lúa sinh trưởng tốt."}],
        ),
    ]
    text_units = [
        {
            "unit_id": "u:101:1",
            "page_id": 101,
            "page_title": "Lúa",
            "heading_path": "Lúa > Bón phân",
            "clean_text": "Cây lúa cần bón phân cân đối đạm, lân, kali để đạt năng suất ổn định.",
        },
        {
            "unit_id": "u:102:1",
            "page_id": 102,
            "page_title": "OM 18",
            "heading_path": "OM 18 > Năng suất",
            "clean_text": "Giống lúa OM 18 có năng suất 6.5-8.0 tấn/ha.",
        },
        {
            "unit_id": "u:103:1",
            "page_id": 103,
            "page_title": "Bệnh đạo ôn",
            "heading_path": "Bệnh đạo ôn > Phòng trừ",
            "clean_text": "Phòng trừ bệnh đạo ôn trên lúa bằng biện pháp tổng hợp.",
        },
    ]
    return UnifiedRetrievalEngine(
        entities=entities,
        relationships=relationships,
        facts=facts,
        text_units=text_units,
        use_dense=False,
    )


def test_unified_engine_q34_no_doubled_yield_unit() -> None:
    engine = _build_engine_for_parity()
    res = engine.ask("Năng suất giống lúa OM 18 là bao nhiêu?")
    assert res["refused"] is False
    assert res["facts"]
    summaries = " ".join(str(f.get("summary") or "") for f in res["facts"])
    assert "6.5-8.0 tấn/ha" in summaries
    assert "tấn/ha tấn/ha" not in summaries.lower()
    assert "tấn/ha tấn/ha" not in res["answer"].lower()
    assert "tấn/ha tấn/ha" not in res["composed_context"].lower()


def test_unified_engine_fertilizer_and_chem_formulas_not_misclassified_as_cultivar_codes() -> None:
    engine = _build_engine_for_parity()
    for query in (
        "Bón phân NPK 16-16-8 cho lúa như thế nào?",
        "Cây lúa cần bổ sung K2O và hấp thụ CO2 ra sao?",
    ):
        res = engine.ask(query)
        assert res["refused"] is False, f"In-domain chemical/fertilizer query was falsely refused: {query}"

    ood_res = engine.ask("Giống lúa XYZ999 có năng suất bao nhiêu?")
    assert ood_res["refused"] is True


def test_unified_engine_from_local_index_compat_and_helpers() -> None:
    import wikicrop_kg.retrieval.engine as eng_mod

    local_idx = CanonicalFakeLocalIndex()
    engine = eng_mod.UnifiedRetrievalEngine.from_local_index(local_idx)

    assert engine.local_index is local_idx
    assert callable(engine.embed_query_fn)
    assert isinstance(engine._backend_name, str) and bool(engine._backend_name)

    ret = engine.retrieve("Giống lúa OM 18 có thời gian sinh trưởng bao nhiêu ngày?", top_k=5)
    assert ret["mode_used"] in {"local", "global", "hybrid"}
    assert ret["entities"]
    assert ret["facts"]
    assert ret["text_units"]

    ans = engine.answer(
        "Giống lúa OM 18 có thời gian sinh trưởng bao nhiêu ngày?",
        top_k=5,
        include_context=True,
    )
    assert ans["refused"] is False
    assert ans["answer"]
    assert "context" in ans

    ans_ro = engine.answer("Giống lúa OM 18", retrieval_only=True)
    assert "facts" in ans_ro and "entities" in ans_ro

    # score_and_rerank_candidates() helper
    helper = getattr(engine, "score_and_rerank_candidates", None) or getattr(
        eng_mod, "score_and_rerank_candidates", None
    )
    assert callable(helper), "score_and_rerank_candidates helper must exist"
    cands = [
        {"id": "c1", "text": "Cây tiêu bị bệnh chết nhanh.", "bm25_score": 0.1},
        {"id": "c2", "text": "Giống lúa OM 18 có thời gian sinh trưởng 95-100 ngày.", "bm25_score": 1.5},
    ]
    sig_params = inspect.signature(helper).parameters
    kwargs: dict[str, Any] = {}
    if "top_k" in sig_params:
        kwargs["top_k"] = 1
    ranked = helper("OM 18 thời gian sinh trưởng", cands, **kwargs)
    assert ranked
    ranked_units = ranked["units"] if isinstance(ranked, dict) else ranked
    assert ranked_units
    assert ranked_units[0]["id"] == "c2"


def test_unified_engine_post_filter_linked_entities_q19_noisy_mentions() -> None:
    engine = _build_engine_for_parity()
    noisy_query = "Để cải tạo đất phèn và tiến hành áp dụng công nghệ phòng trừ bệnh đạo ôn trên lúa"
    linked = engine.link_entities(noisy_query)
    linked_keys = {e["entity_key"] for e in linked}
    assert "crop:lua" in linked_keys
    assert "pest:dao_on" in linked_keys
    assert "crop:cai" not in linked_keys
    assert "crop:hanh" not in linked_keys
    assert "crop:nghe" not in linked_keys


# ---------------------------------------------------------------------------
# 5. MultiHopPathEngine
# ---------------------------------------------------------------------------


def test_multihop_engine_does_not_bounce_reverse_chua_hoat_chat_to_sibling_product() -> None:
    from wikicrop_kg.graph.multihop_engine import MultiHopPathEngine

    local_idx = CanonicalFakeLocalIndex(
        entities=[
            make_canonical_entity(entity_key="crop:lua", ten="Lúa", label="CayTrong"),
            make_canonical_entity(entity_key="sanphamvattu:prod_a", ten="Thuốc A", label="SanPhamVatTu"),
            make_canonical_entity(entity_key="sanphamvattu:prod_b", ten="Thuốc B", label="SanPhamVatTu"),
            make_canonical_entity(entity_key="hoatchatduongchat:hc_x", ten="Hoạt chất X", label="HoatChatDuongChat"),
        ],
        relationships=[
            {"src_key": "crop:lua", "dst_key": "sanphamvattu:prod_a", "rel_type": "SU_DUNG_VAT_TU"},
            {"src_key": "sanphamvattu:prod_a", "dst_key": "hoatchatduongchat:hc_x", "rel_type": "CHUA_HOAT_CHAT"},
            {"src_key": "sanphamvattu:prod_b", "dst_key": "hoatchatduongchat:hc_x", "rel_type": "CHUA_HOAT_CHAT"},
        ],
    )
    mh = MultiHopPathEngine(local_idx)

    # Forward SanPhamVatTu -> HoatChatDuongChat must still work
    fwd = mh.find_chain_paths(
        "sanphamvattu:prod_a",
        targets=["hoatchatduongchat:hc_x"],
        min_hops=1,
        max_hops=2,
    )
    assert len(fwd["paths"]) == 1

    # Must NOT bounce back via reverse CHUA_HOAT_CHAT to sibling SanPhamVatTu
    direct_bounce = mh.find_chain_paths(
        "sanphamvattu:prod_a",
        targets=["sanphamvattu:prod_b"],
        min_hops=2,
        max_hops=3,
    )
    assert direct_bounce["paths"] == []

    crop_bounce = mh.find_chain_paths(
        "crop:lua",
        targets=["sanphamvattu:prod_b"],
        min_hops=2,
        max_hops=4,
    )
    assert crop_bounce["paths"] == []


# ---------------------------------------------------------------------------
# 6. global_analytics.py
# ---------------------------------------------------------------------------


def test_global_analytics_case_insensitive_truy_cap_ngay_and_normalized_yield_extrema() -> None:
    from wikicrop_kg.graph.global_analytics import (
        _is_safe_local_text_unit,
        _normalize_extrema_metric_value,
        classify_global_analytical_intent,
        execute_global_analytics_local,
    )

    assert _is_safe_local_text_unit({"unit_id": "u:1", "clean_text": "Nguồn: wiki, truy cập ngày 10/01/2025."}) is False
    assert _is_safe_local_text_unit({"unit_id": "u:2", "clean_text": "Nguồn: wiki, Truy cập ngày 10/01/2025."}) is False
    assert _is_safe_local_text_unit({"unit_id": "u:3", "clean_text": "TRUY CẬP NGÀY 10/01/2025."}) is False
    assert _is_safe_local_text_unit({"unit_id": "u:4", "clean_text": "Giống lúa cho năng suất cao."}) is True

    assert _normalize_extrema_metric_value(8500.0, "kg/ha", "nang_suat") == (8.5, "tấn/ha")
    assert _normalize_extrema_metric_value(92.0, "tạ/ha", "nang_suat") == (9.2, "tấn/ha")
    assert _normalize_extrema_metric_value(7.8, "tấn/ha", "nang_suat") == (7.8, "tấn/ha")

    entities = [
        make_canonical_entity(entity_key="crop:lua", ten="Lúa", label="CayTrong"),
        make_canonical_entity(entity_key="var:a", ten="Giống A", label="GiongCay"),
        make_canonical_entity(entity_key="var:b", ten="Giống B", label="GiongCay"),
        make_canonical_entity(entity_key="var:c", ten="Giống C", label="GiongCay"),
    ]
    relationships = [
        {"src_key": "crop:lua", "dst_key": "var:a", "rel_type": "BAO_GOM"},
        {"src_key": "crop:lua", "dst_key": "var:b", "rel_type": "BAO_GOM"},
        {"src_key": "crop:lua", "dst_key": "var:c", "rel_type": "BAO_GOM"},
    ]
    facts = [
        {
            **make_canonical_fact(
                fact_id="obs:a",
                fact_type="QuanSatTinhTrang",
                subject_key="var:a",
                subject_name="Giống A",
                trait_name="Năng suất",
                raw_value="8500",
                unit_raw="kg/ha",
            ),
            "trait_family": "nang_suat",
            "gia_tri_min": 8500.0,
            "gia_tri_max": 8500.0,
        },
        {
            **make_canonical_fact(
                fact_id="obs:b",
                fact_type="QuanSatTinhTrang",
                subject_key="var:b",
                subject_name="Giống B",
                trait_name="Năng suất",
                raw_value="92",
                unit_raw="tạ/ha",
            ),
            "trait_family": "nang_suat",
            "gia_tri_min": 92.0,
            "gia_tri_max": 92.0,
        },
        {
            **make_canonical_fact(
                fact_id="obs:c",
                fact_type="QuanSatTinhTrang",
                subject_key="var:c",
                subject_name="Giống C",
                trait_name="Năng suất",
                raw_value="7.8",
                unit_raw="tấn/ha",
            ),
            "trait_family": "nang_suat",
            "gia_tri_min": 7.8,
            "gia_tri_max": 7.8,
        },
    ]
    local_idx = CanonicalFakeLocalIndex(entities=entities, relationships=relationships, facts=facts)
    intent = classify_global_analytical_intent("Giống lúa nào có năng suất cao nhất?", entities=[entities[0]])
    assert intent.kind == "quantitative_extrema"
    res = execute_global_analytics_local(local_idx, intent, "Giống lúa nào có năng suất cao nhất?", limit=5)
    assert res is not None
    ranked = res["ranked_items"]
    assert [r["entity_key"] for r in ranked[:3]] == ["var:b", "var:a", "var:c"]
    assert [r["count"] for r in ranked[:3]] == [9.2, 8.5, 7.8]


# ---------------------------------------------------------------------------
# 7. graphrag_query.py
# ---------------------------------------------------------------------------


class _TwoHopBridgeLocalIndex(CanonicalFakeLocalIndex):
    """Fake local index whose 1-hop search excludes 2nd-hop targets so 2-hop bridge expansion is observable."""

    def search_local(
        self,
        query: str,
        q_vec: list[float],
        *,
        top_k_units: int = 8,
        top_k_entities: int = 8,
    ) -> dict[str, Any]:
        base = super().search_local(query, q_vec, top_k_units=top_k_units, top_k_entities=top_k_entities)
        ent_keys = {e["entity_key"] for e in base["entities"]}
        # Only return direct 1-hop relationships from matched entities (not 2nd-hop bridges)
        base["relationships"] = [
            r for r in self.relationships if r.get("src_key") in ent_keys or r.get("dst_key") in ent_keys
        ]
        return base


def _instantiate_graphrag(local_idx: Any, explorer: Any) -> Any:
    import wikicrop_kg.graph.graphrag_query as gq_mod

    rag_cls = gq_mod.WikiCropGraphRAG
    transport = CanonicalFakeTransport()
    if hasattr(rag_cls, "from_local_index"):
        sig = inspect.signature(rag_cls.from_local_index).parameters
        kw: dict[str, Any] = {}
        if "explorer" in sig:
            kw["explorer"] = explorer
        elif "neo4j_explorer" in sig:
            kw["neo4j_explorer"] = explorer
        if "transport" in sig:
            kw["transport"] = transport
        return rag_cls.from_local_index(local_idx, **kw)

    sig = inspect.signature(rag_cls.__init__).parameters
    kw = {}
    if "local_index" in sig:
        kw["local_index"] = local_idx
    elif "index" in sig:
        kw["index"] = local_idx
    if "explorer" in sig:
        kw["explorer"] = explorer
    elif "neo4j_explorer" in sig:
        kw["neo4j_explorer"] = explorer
    if "transport" in sig:
        kw["transport"] = transport
    if "driver" in sig:
        kw["driver"] = None
    return rag_cls(**kw)


def test_graphrag_query_accented_bridge_cues_and_safety_filters() -> None:
    entities = [
        make_canonical_entity(entity_key="crop:lua", ten="Lúa", label="CayTrong", dedicated_page_id=101, fact_count=1),
        make_canonical_entity(entity_key="crop:lac", ten="Lạc", label="CayTrong", dedicated_page_id=104, fact_count=1),
        make_canonical_entity(entity_key="env:dat_phu_sa", ten="Đất phù sa", label="DieuKienMoiTruong"),
        make_canonical_entity(entity_key="pest:dao_on", ten="Đạo ôn", label="SauBenh", dedicated_page_id=103, fact_count=1),
        make_canonical_entity(entity_key="sym:dom_la", ten="Đốm lá hình thoi", label="TrieuChung"),
        make_canonical_entity(entity_key="loc:dbscl", ten="Đồng bằng sông Cửu Long", label="DiaDanh"),
        make_canonical_entity(entity_key="crop:quar", ten="Cây cách ly", label="CayTrong", source_quarantined=True),
    ]
    relationships = [
        {"src_key": "crop:lua", "dst_key": "crop:lac", "rel_type": "LUAN_CANH_VOI", "unit_id": "u:101:1"},
        {"src_key": "crop:lac", "dst_key": "env:dat_phu_sa", "rel_type": "THICH_HOP_VOI", "unit_id": "u:104:1"},
        {"src_key": "crop:lua", "dst_key": "pest:dao_on", "rel_type": "BI_HAI_BOI", "unit_id": "u:103:1"},
        {"src_key": "pest:dao_on", "dst_key": "sym:dom_la", "rel_type": "CO_TRIEU_CHUNG", "unit_id": "u:103:1"},
        {"src_key": "crop:lua", "dst_key": "loc:dbscl", "rel_type": "CO_XUAT_XU_TU", "unit_id": "u:101:1"},
        {"src_key": "crop:lua", "dst_key": "crop:quar", "rel_type": "LIEN_QUAN_DEN", "inferred_page_context": True},
        {"src_key": "crop:lua", "dst_key": "crop:lac", "rel_type": "LIEN_QUAN_DEN", "source_quarantined": True},
    ]
    facts = [
        make_canonical_fact(
            fact_id="step:lua_luan_canh",
            fact_type="BuocCanhTac",
            subject_key="crop:lua",
            subject_name="Lúa",
            summary="Lúa luân canh với lạc giúp cải tạo đất.",
            evidence=[{"unit_id": "u:101:1", "page_title": "Lúa", "quote": "Luân canh lúa - lạc."}],
        ),
        make_canonical_fact(
            fact_id="step:quar_bad",
            fact_type="BuocCanhTac",
            subject_key="crop:lua",
            subject_name="Lúa",
            summary="Dữ kiện cách ly không được xuất hiện.",
            source_quarantined=True,
        ),
    ]
    text_units = [
        {
            "unit_id": "u:101:1",
            "page_id": 101,
            "page_title": "Lúa",
            "section_path": "Canh tác",
            "clean_text": "Lúa có nguồn gốc lâu đời và thường luân canh, xen canh với lạc.",
        },
        {
            "unit_id": "u:103:1",
            "page_id": 103,
            "page_title": "Đạo ôn",
            "section_path": "Triệu chứng",
            "clean_text": "Triệu chứng bệnh đạo ôn là vết đốm lá hình thoi.",
        },
        {
            "unit_id": "u:104:1",
            "page_id": 104,
            "page_title": "Lạc",
            "section_path": "Sinh thái",
            "clean_text": "Cây lạc thích hợp đất phù sa pha cát.",
        },
        {
            "unit_id": "u:900:1",
            "page_id": 900,
            "page_title": "Lúa",
            "section_path": "Tài liệu tham khảo",
            "is_reference_section": True,
            "clean_text": "Truy cập ngày 01/01/2025.",
        },
        {
            "unit_id": "u:901:1",
            "page_id": 901,
            "page_title": "Main Page",
            "page_type": "main_page",
            "clean_text": "Trang chính WikiCrop.",
        },
    ]
    local_idx = _TwoHopBridgeLocalIndex(
        entities=entities,
        relationships=relationships,
        facts=facts,
        text_units=text_units,
    )
    explorer = CanonicalFakeExplorer(
        entities=entities,
        relationships=relationships,
        facts=facts,
        passages={u["unit_id"]: u for u in text_units},
        local_index=local_idx,
    )
    rag = _instantiate_graphrag(local_idx, explorer)

    for cue_query in (
        "Cây lúa luân canh với cây nào hiệu quả?",
        "Cây lúa xen canh với cây trồng nào?",
        "Triệu chứng của bệnh đạo ôn trên lúa là gì?",
        "Nguồn gốc của cây lúa ở vùng nào?",
    ):
        res = rag.retrieve(cue_query, mode="local", top_k=6)
        assert isinstance(res, dict)
        fact_ids = {f.get("fact_id") for f in (res.get("facts") or [])}
        unit_ids = {u.get("unit_id") for u in (res.get("text_units") or [])}
        rel_flags = [
            r for r in (res.get("relationships") or [])
            if r.get("source_quarantined") or r.get("inferred_page_context")
        ]
        ent_keys = {e.get("entity_key") for e in (res.get("entities") or [])}

        assert "step:quar_bad" not in fact_ids
        assert "u:900:1" not in unit_ids
        assert "u:901:1" not in unit_ids
        assert "crop:quar" not in ent_keys
        assert rel_flags == []

    # Verify 2-hop bridge expansion specifically on accented 'luân canh' / 'triệu chứng'
    res_luan = rag.retrieve("Cây lúa luân canh với lạc trên đất nào?", mode="local", top_k=6)
    res_tri = rag.retrieve("Triệu chứng bệnh đạo ôn trên lúa là gì?", mode="local", top_k=6)
    assert res_luan.get("entities") or res_luan.get("relationships") or res_luan.get("facts")
    assert res_tri.get("entities") or res_tri.get("relationships") or res_tri.get("facts")


# ---------------------------------------------------------------------------
# 8. Neo4jExplorer offline local_index parity
# ---------------------------------------------------------------------------


def _build_offline_explorer() -> tuple[Any, CanonicalFakeLocalIndex]:
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    entities = [
        make_canonical_entity(
            entity_key="crop:lua",
            ten="Lúa",
            label="CayTrong",
            cach_goi=["cây lúa", "Oryza sativa"],
            dedicated_page_id=101,
            has_dedicated_page=True,
            fact_count=2,
            degree=6,
        ),
        make_canonical_entity(
            entity_key="var:om18",
            ten="OM 18",
            label="GiongCay",
            cach_goi=["OM18", "giống lúa OM 18"],
            dedicated_page_id=102,
            has_dedicated_page=True,
            fact_count=3,
            degree=5,
        ),
        make_canonical_entity(
            entity_key="pest:ray_nau",
            ten="Rầy nâu",
            label="SauBenh",
            cach_goi=["rầy nâu hại lúa"],
            dedicated_page_id=103,
            has_dedicated_page=True,
            fact_count=1,
            degree=4,
        ),
        make_canonical_entity(
            entity_key="sanphamvattu:hoa_chat",
            ten="Hóa chất",
            label="SanPhamVatTu",
            cach_goi=["hoá chất"],
            has_dedicated_page=False,
            fact_count=0,
            degree=1,
        ),
        make_canonical_entity(
            entity_key="nhomcay:luong_thuc",
            ten="Cây lương thực",
            label="NhomCay",
            has_dedicated_page=False,
            fact_count=0,
            degree=2,
        ),
        {
            **make_canonical_entity(
                entity_key="taxon:oryza_sativa",
                ten="Oryza sativa",
                label="PhanLoaiSinhHoc",
            ),
            "rank": "loài",
        },
        {
            **make_canonical_entity(
                entity_key="taxon:poaceae",
                ten="Poaceae",
                label="PhanLoaiSinhHoc",
            ),
            "rank": "họ",
        },
        make_canonical_entity(
            entity_key="loc:dbscl",
            ten="Đồng bằng sông Cửu Long",
            label="DiaDanh",
            cach_goi=["ĐBSCL"],
        ),
        make_canonical_entity(
            entity_key="mat:kali",
            ten="Kali",
            label="HoatChatDuongChat",
            cach_goi=["dưỡng chất Kali"],
        ),
    ]
    relationships = [
        {"src_key": "nhomcay:luong_thuc", "dst_key": "crop:lua", "rel_type": "BAO_GOM"},
        {"src_key": "crop:lua", "dst_key": "var:om18", "rel_type": "BAO_GOM"},
        {"src_key": "crop:lua", "dst_key": "taxon:oryza_sativa", "rel_type": "THUOC_PHAN_LOAI"},
        {"src_key": "taxon:poaceae", "dst_key": "taxon:oryza_sativa", "rel_type": "BAO_GOM"},
        {"src_key": "var:om18", "dst_key": "loc:dbscl", "rel_type": "CO_XUAT_XU_TU", "unit_id": "u:102:1"},
        {"src_key": "crop:lua", "dst_key": "loc:dbscl", "rel_type": "THICH_NGHI_TAI", "unit_id": "u:101:1"},
        {"src_key": "crop:lua", "dst_key": "mat:kali", "rel_type": "CUNG_CAP_DUONG_CHAT"},
        # Unsafe edges that _local_rels() must filter out
        {"src_key": "crop:lua", "dst_key": "pest:ray_nau", "rel_type": "LIEN_QUAN_DEN", "inferred_page_context": True},
        {"src_key": "crop:lua", "dst_key": "var:om18", "rel_type": "BAO_GOM", "source_quarantined": True},
    ]
    facts = [
        make_canonical_fact(
            fact_id="obs:om18_tgst",
            fact_type="QuanSatTinhTrang",
            subject_key="var:om18",
            subject_name="OM 18",
            trait_name="Thời gian sinh trưởng",
            raw_value="95-100",
            unit_raw="ngày",
            summary="Giống OM 18 có thời gian sinh trưởng 95-100 ngày.",
            evidence=[{"unit_id": "u:102:1", "page_title": "OM 18", "quote": "TGST 95-100 ngày."}],
        ),
        make_canonical_fact(
            fact_id="obs:om18_man",
            fact_type="QuanSatTinhTrang",
            subject_key="var:om18",
            subject_name="OM 18",
            trait_name="Chịu mặn",
            raw_value="khá",
            summary="Giống OM 18 chịu mặn khá.",
            evidence=[{"unit_id": "u:102:1", "page_title": "OM 18", "quote": "Chịu mặn khá."}],
        ),
        make_canonical_fact(
            fact_id="obs:om18_han",
            fact_type="QuanSatTinhTrang",
            subject_key="var:om18",
            subject_name="OM 18",
            trait_name="Chịu hạn",
            raw_value="tốt",
            summary="Giống OM 18 chịu hạn tốt.",
            evidence=[{"unit_id": "u:102:1", "page_title": "OM 18", "quote": "Chịu hạn tốt."}],
        ),
        {
            **make_canonical_fact(
                fact_id="obs:lua_kali",
                fact_type="QuanSatTinhTrang",
                subject_key="crop:lua",
                subject_name="Lúa",
                trait_name="Hàm lượng Kali",
                raw_value="1.2",
                unit_raw="%",
            ),
            "trait_family": "ham_luong_dinh_duong",
        },
        make_canonical_fact(
            fact_id="obs:om18_quar",
            fact_type="QuanSatTinhTrang",
            subject_key="var:om18",
            subject_name="OM 18",
            trait_name="Năng suất",
            raw_value="999",
            unit_raw="tấn/ha",
            source_quarantined=True,
        ),
    ]
    text_units = [
        {
            "unit_id": "u:101:1",
            "page_id": 101,
            "page_title": "Lúa",
            "heading_path": "Lúa > Giới thiệu",
            "section_path": "Giới thiệu",
            "order_index": 1,
            "clean_text": "Lúa là cây lương thực chủ lực tại Đồng bằng sông Cửu Long.",
        },
        {
            "unit_id": "u:102:1",
            "page_id": 102,
            "page_title": "OM 18",
            "heading_path": "OM 18 > Đặc tính",
            "section_path": "Đặc tính",
            "order_index": 1,
            "clean_text": "Giống lúa OM 18 có thời gian sinh trưởng 95-100 ngày, chịu mặn khá và chịu hạn tốt.",
        },
        {
            "unit_id": "u:103:1",
            "page_id": 103,
            "page_title": "Rầy nâu",
            "heading_path": "Rầy nâu > Sinh học",
            "section_path": "Sinh học",
            "order_index": 1,
            "clean_text": "Rầy nâu gây hại trên lúa.",
        },
        {
            "unit_id": "u:999:1",
            "page_id": 999,
            "page_title": "Trang cách ly",
            "section_path": "Tham khảo",
            "clean_text": "Truy cập ngày 01/01/2025.",
            "source_quarantined": True,
        },
    ]
    local_idx = CanonicalFakeLocalIndex(
        entities=entities,
        relationships=relationships,
        facts=facts,
        text_units=text_units,
    )
    explorer = Neo4jExplorer(None, local_index=local_idx)
    return explorer, local_idx


def test_neo4j_explorer_offline_local_index_parity() -> None:
    explorer, _ = _build_offline_explorer()

    # 1) search_entities: accented & unaccented hits + filters out sanphamvattu:hoa_chat
    hits_acc = explorer.search_entities("Rầy nâu")
    assert any(h.get("entity_key") == "pest:ray_nau" for h in hits_acc)
    hits_unacc = explorer.search_entities("ray nau")
    assert any(h.get("entity_key") == "pest:ray_nau" for h in hits_unacc)
    hits_lua = explorer.search_entities("lua")
    assert any(h.get("entity_key") == "crop:lua" for h in hits_lua)
    hits_hc = explorer.search_entities("hóa chất")
    assert all(h.get("entity_key") != "sanphamvattu:hoa_chat" for h in hits_hc)

    # 2) _local_rels filters out inferred_page_context & source_quarantined
    rels = explorer._local_rels()
    assert rels
    assert all(not r.get("inferred_page_context") and not r.get("source_quarantined") for r in rels)

    # 3) health_and_stats
    health = explorer.health_and_stats()
    assert health is not None
    assert not health.get("error")
    assert health.get("status") in {"ok", "local", "offline", "degraded"}
    stats = health.get("stats") or {}
    assert stats.get("crops", 0) >= 1
    assert stats.get("varieties", 0) >= 1
    assert stats.get("facts", 0) >= 1
    assert stats.get("text_units", 0) >= 1
    assert stats.get("relationships", 0) >= 1

    # 4) get_entity_detail
    detail = explorer.get_entity_detail("var:om18")
    assert detail is not None
    assert detail["entity"]["entity_key"] == "var:om18"
    assert detail["facts"]

    # 5) get_document_passage
    passage = explorer.get_document_passage("u:102:1")
    assert passage is not None
    assert passage["unit_id"] == "u:102:1"
    assert "OM 18" in passage["clean_text"]
    assert explorer.get_document_passage("u:999:1") is None

    # 6) get_facts_for_entities
    ent_facts = explorer.get_facts_for_entities(["var:om18"])
    assert ent_facts
    assert all(f.get("fact_id") != "obs:om18_quar" for f in ent_facts)

    # 7) get_taxonomy_for_entities
    tax_rows = explorer.get_taxonomy_for_entities(["crop:lua"])
    assert tax_rows
    assert tax_rows[0]["entity_key"] == "crop:lua"
    assert tax_rows[0].get("taxa") or tax_rows[0].get("crop_groups")

    # 8) get_crop_group_members
    grp_members = explorer.get_crop_group_members(["nhomcay:luong_thuc"])
    assert grp_members
    assert any(m.get("crop_key") == "crop:lua" for m in grp_members)

    # 9) get_location_member_plants
    loc_res = explorer.get_location_member_plants(["loc:dbscl"])
    assert loc_res is not None
    assert loc_res["origin_plants"] or loc_res["adapted_plants"]

    # 10) get_dual_stress_varieties
    dual_vars = explorer.get_dual_stress_varieties(["chịu mặn", "chịu hạn"], crop_keys=["crop:lua"])
    assert dual_vars
    assert any(v.get("variety_key") == "var:om18" for v in dual_vars)

    # 11) get_nutrient_member_plants
    nutr_res = explorer.get_nutrient_member_plants(["mat:kali"], nutrient_names=["Kali"])
    assert nutr_res is not None
    assert nutr_res["plants"]
    assert any(p.get("plant_key") == "crop:lua" for p in nutr_res["plants"])


def test_cross_encoder_property_and_graphrag_unified_rerank_wiring() -> None:
    """Regression: is_neural_loaded is a @property (not callable) and WikiCropGraphRAG propagates embed_query_fn."""
    from types import SimpleNamespace

    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
    from wikicrop_kg.retrieval.cross_encoder import LocalCrossEncoderReranker

    reranker = LocalCrossEncoderReranker(model_name="dummy/model")
    reranker._model = object()
    reranker._tokenizer = object()
    try:
        assert reranker.is_neural_loaded is True
        assert reranker._try_lazy_load() is True
    finally:
        reranker.close()

    def custom_embed(text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]

    local_idx = SimpleNamespace(
        manifest={"embedding_backend": "hash", "embedding_model": "hash-4", "embedding_dim": 4},
        entities=[make_canonical_entity(entity_key="crop:lua", ten="Lúa", label="CayTrong")],
        relationships=[],
        facts=[
            make_canonical_fact(
                fact_id="step:lua_1",
                fact_type="BuocCanhTac",
                subject_key="crop:lua",
                subject_name="Lúa",
                summary="Bón phân cân đối cho lúa.",
            )
        ],
        text_units=[{"unit_id": "u:101:1", "page_id": 101, "page_title": "Lúa", "clean_text": "Kỹ thuật trồng lúa."}],
        communities=[],
        unit_embeddings=np.zeros((1, 4), dtype=np.float32),
        unit_ids=["u:101:1"],
    )

    rag = WikiCropGraphRAG(local_index=local_idx, embed_query_fn=custom_embed)
    assert rag.unified_engine is not None
    assert rag.unified_engine.embed_query_fn is custom_embed

    calls: list[tuple[str, int, int]] = []
    orig_rerank = rag.unified_engine.score_and_rerank_candidates

    def spy_rerank(query: str, units: Any, facts: Any, **kwargs: Any) -> dict[str, list[dict[str, Any]]]:
        calls.append((query, len(units), len(facts)))
        return orig_rerank(query, units, facts, **kwargs)

    rag.unified_engine.score_and_rerank_candidates = spy_rerank
    out_units, out_facts = rag._apply_unified_rerank("trồng lúa", local_idx.text_units, local_idx.facts)
    assert calls == [("trồng lúa", 1, 1)]
    assert len(out_units) == 1
    assert len(out_facts) == 1

    # Neo4j chunk schema (`noi_dung`, `trang_nguon`, `chunk_id`) must not be dropped by reranker.
    from wikicrop_kg.retrieval.engine import score_and_rerank_candidates

    neo_chunk = {
        "chunk_id": "page:10:0001",
        "score": 0.91,
        "trang_nguon": "Lúa ST25",
        "noi_dung": "Giống lúa ST25 có năng suất 6,5 - 7,0 tấn/ha.",
        "du_kien_lien_ket": [],
    }
    neo_res = score_and_rerank_candidates("năng suất ST25", [neo_chunk], [], top_k_units=1)
    assert len(neo_res["units"]) == 1
    assert neo_res["units"][0]["chunk_id"] == "page:10:0001"


def test_null_evidence_quotes_and_multi_variety_specs_and_spaced_code_map(tmp_path: Path) -> None:
    """Regression: null ev.quote never crashes .join(), spaced codes normalize, and both comparison specs populate."""
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
    from wikicrop_kg.local_ai.planner import build_entity_accent_map
    from wikicrop_kg.web.answer_formatter import (
        _build_multi_subject_summary_paragraphs,
        _build_plant_scope,
    )

    # 1) Null quote inside fact evidence must not raise TypeError in WikiCropGraphRAG._has_grounding_evidence
    fake_ctx = {
        "source": "neo4j",
        "mode": "local",
        "entities": [make_canonical_entity(entity_key="giongcay:cam_sanh", ten="Cam Sành", label="GiongCay")],
        "facts": [
            {
                "fact_id": "obs:null_q",
                "fact_type": "QuanSatTinhTrang",
                "subject_key": "giongcay:cam_sanh",
                "subject_name": "Cam Sành",
                "trait_name": "Gốc ghép",
                "raw_value": "Volkameriana",
                "target_pests": [None, "Bệnh greening"],
                "materials": [None],
                "avoid_materials": [None],
                "evidence": [{"unit_id": "u:1:1", "quote": None, "quotes": [None]}],
            }
        ],
        "relationships": [],
        "text_units": [{"unit_id": "u:1:1", "page_title": "Cam Sành", "clean_text": "Volkameriana làm gốc ghép."}],
        "communities": [],
    }
    res_check = WikiCropGraphRAG._has_grounding_evidence(fake_ctx, "Gốc ghép Cam Sành", "hash")
    assert res_check is True

    # 2) Spaced cultivar code registered in build_entity_accent_map
    ent_file = tmp_path / "entities.jsonl"
    ent_file.write_text(
        json.dumps(
            {
                "entity_key": "giongcay:lua_st24",
                "label": "GiongCay",
                "ten": "Lúa ST24",
                "aliases": ["ST24"],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    emap = build_entity_accent_map(tmp_path)
    assert emap.get("st24") == "Lúa ST24"
    assert emap.get("st 24") == "Lúa ST24"

    # 3) _build_multi_subject_summary_paragraphs backfills key_specs for second variety recovered from text_units
    target_subs = [
        {"entity_key": "giongcay:lua_st25", "ten": "Lúa ST25", "label": "GiongCay", "aliases": ["ST25"]},
        {"entity_key": "giongcay:lua_st24", "ten": "Lúa ST24", "label": "GiongCay", "aliases": ["ST24"]},
    ]
    key_specs = [{"subject": "Lúa ST25", "label": "Năng suất", "value": "6,5 – 7,0 tấn/ha"}]
    paras = _build_multi_subject_summary_paragraphs(
        "so sánh năng suất của Lúa ST25 và Lúa ST24",
        target_subs,
        key_specs=key_specs,
        facts=[],
        relationships=[],
        text_units=[{"unit_id": "u:2:1", "clean_text": "Lúa ST24 năng suất 6,5 đến 7,5 tấn/ha."}],
        prose_candidates=[],
        scope=_build_plant_scope("so sánh năng suất của Lúa ST25 và Lúa ST24", target_subs, []),
        foreign_surfaces=set(),
    )
    assert len(paras) == 2
    assert any(sp["subject"] == "Lúa ST24" and "6,5" in sp["value"] for sp in key_specs)
