"""Regression tests for Wave C-1 (retrieval, entity linker, analytics, multihop, router, synthesizer, extract)."""

from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import MagicMock

from wikicrop_kg.extract.checkpoint_store import CheckpointStore
from wikicrop_kg.extract.parallel_runner import BlockExtractorV60, ParallelExtractionRunner
from wikicrop_kg.extract.schemas_v60 import (
    BlockExtractionV60,
    validate_block_extraction_v60,
)
from wikicrop_kg.graph.entity_linker_v712 import (
    is_chemical_legality_query,
    should_block_ambiguous_short_entity,
)
from wikicrop_kg.graph.global_analytics import (
    _detect_quant_extrema_query,
    _normalize_extrema_metric_value,
)
from wikicrop_kg.graph.graphrag_index import parse_numeric_constraints
from wikicrop_kg.graph.graphrag_query import (
    _BRIDGE_EXPANDED_REL_TYPES,
    _has_unmatched_cultivar_code,
)
from wikicrop_kg.graph.multihop_engine import MultiHopPathEngine
from wikicrop_kg.graph.semantic_router import delexicalize_query_with_entities
from wikicrop_kg.graph.soil_amendment import has_soil_amendment_intent
from wikicrop_kg.graph.synthesizer import _concrete_label


def test_c1_entity_linker_legality_and_chemical_symbols() -> None:
    assert is_chemical_legality_query("Hoạt chất carbofuran có bị cấm không?")
    assert is_chemical_legality_query("2,4-D có còn được phép sử dụng?")
    assert is_chemical_legality_query("Paraquat bị cấm theo thông tư nào?")

    bo_ent = {"entity_key": "hoatchatduongchat:bo", "sub_label": "HoatChatDuongChat", "ten": "Bo"}
    cu_ent = {"entity_key": "hoatchatduongchat:cu", "sub_label": "HoatChatDuongChat", "ten": "Cu"}
    assert should_block_ambiguous_short_entity(bo_ent, "Bò ăn cỏ ngoài đồng")
    assert not should_block_ambiguous_short_entity(bo_ent, "Bón phân bổ sung Bo cho cây")
    assert should_block_ambiguous_short_entity(cu_ent, "Củ khoai lang có nhiều tinh bột")
    assert not should_block_ambiguous_short_entity(cu_ent, "Phun bổ sung vi lượng cu cho lúa")


def test_c1_parse_numeric_constraints_unaccented_and_bare_range() -> None:
    c1 = parse_numeric_constraints("giong lua 90-100 ngày")
    assert any(c["op"] == "between" and c["min_val"] == 90.0 and c["max_val"] == 100.0 for c in c1)

    c2 = parse_numeric_constraints("lua co nang suat tu 6 den 8 tan/ha")
    assert any(c["op"] == "between" and c["min_val"] == 6.0 and c["max_val"] == 8.0 for c in c2)

    c3 = parse_numeric_constraints("khong duoi 5 tan/ha va khong vuot qua 10 tan/ha")
    ops = {c["op"] for c in c3}
    assert ">=" in ops and "<=" in ops


def test_c1_cultivar_code_isomer_and_unaccented_surface() -> None:
    assert not _has_unmatched_cultivar_code("Hoạt chất 2,4-D có bị cấm?", [])
    ents = [{"ten": "Lúa Đài Thơm 8", "cach_goi": ["Đài Thơm 8"]}]
    assert not _has_unmatched_cultivar_code("Nang suat Dai Thom 8?", ents)
    assert {"XEN_CANH_VOI", "LAM_GOC_GHEP_CHO", "HO_TRO_CHAN_GIO", "TRUYEN_BOI", "LAI_TAO_TU"} <= _BRIDGE_EXPANDED_REL_TYPES


def test_c1_soil_amendment_allows_tillage_depth_and_new_materials() -> None:
    assert has_soil_amendment_intent("Cày sâu và bón thạch cao để cải tạo đất phèn")
    assert has_soil_amendment_intent("Bón tro trấu cho đất chua có tác dụng gì?")
    assert has_soil_amendment_intent("Bón phân chuồng và phân xanh cho đất mặn")


def test_c1_global_analytics_multi_metric_polarity_and_units() -> None:
    assert _detect_quant_extrema_query("giống lúa nào năng suất cao có thời gian sinh trưởng ngắn nhất") == (
        "thoi_gian_sinh_truong",
        True,
    )
    assert _detect_quant_extrema_query("quả nào ít ngọt nhất") == ("do_ngot", True)

    val_ocr, u_ocr = _normalize_extrema_metric_value(
        0.5, "%", "do_man", unit_conversion_status="ocr_permille_symbol"
    )
    assert val_ocr == 0.5 and u_ocr == "‰"
    assert _normalize_extrema_metric_value(20.0, "%", "do_ngot", prefer_brix_only=True) == (None, "")
    assert _normalize_extrema_metric_value(20.0, "°Brix", "do_ngot", prefer_brix_only=True) == (20.0, "°Brix")


def test_c1_multihop_excludes_zero_degree_from_hub_cap_and_propagates_coattr() -> None:
    class _FakeIdx:
        def __init__(self) -> None:
            self.nodes = {
                "a": {"ten": "A"},
                "b": {"ten": "B"},
                "c": {"ten": "C"},
                **{f"iso_{i}": {"ten": f"ISO {i}"} for i in range(200)},
            }
            self.edges = [
                {"src": "a", "dst": "b", "rel": "LUAN_CANH_VOI"},
                {"src": "b", "dst": "c", "rel": "XEN_CANH_VOI"},
            ]

    eng = MultiHopPathEngine(_FakeIdx())
    assert eng._degree_limit({"a", "c"}) >= 2
    res = eng.find_bridge_paths(["a", "c"], coattr_penalty=5.0)
    assert len(res["paths"]) >= 1


def test_c1_semantic_router_unaccented_delexicalize_and_synthesizer_label() -> None:
    masked, changed = delexicalize_query_with_entities(
        "nang suat cay dua hau la bao nhieu",
        [{"ten": "Dưa hấu", "label": "CayTrong"}],
    )
    assert changed and "cây trồng này" in masked
    assert _concrete_label({"label": "ThucTheCayTrong", "nhan": ["ThucTheCayTrong", "CayTrong"]}) == "CayTrong"


def test_c1_extract_checkpoint_busy_timeout_runner_prompt_hash_and_schema(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "ckpt.sqlite")
    try:
        row = store._conn.execute("PRAGMA busy_timeout;").fetchone()
        assert row is not None and int(row[0]) >= 30000
    finally:
        store.close()

    from wikicrop_kg.core.json_utils import content_hash
    from wikicrop_kg.extract.prompts_v60 import (
        CRITIQUE_PROMPT_VERSION_V60,
        KNOWLEDGE_PROMPT_VERSION_V60,
        SYSTEM_CRITIQUE_V60,
        SYSTEM_EXTRACT_V60,
        SYSTEM_GLEAN_REVISE_V60,
        SYSTEM_REPAIR_V60,
    )

    e0 = BlockExtractorV60(transport=MagicMock(), checkpoint_store=None, max_critique_rounds=0)
    expected_ph = content_hash([
        KNOWLEDGE_PROMPT_VERSION_V60,
        SYSTEM_EXTRACT_V60,
        SYSTEM_REPAIR_V60,
        SYSTEM_GLEAN_REVISE_V60,
        CRITIQUE_PROMPT_VERSION_V60,
        SYSTEM_CRITIQUE_V60,
    ])
    assert e0.prompt_hash == expected_ph

    runner = ParallelExtractionRunner(transport=MagicMock(), db_path=tmp_path / "r.sqlite", workers=2)
    cancel_ev = threading.Event()
    cancel_ev.set()
    summary = runner.run([{"block_id": "b1", "page_id": 1, "chunks": []}], resume=False, cancel_event=cancel_ev)
    assert summary["ok"] == 0

    ext = BlockExtractionV60(block_id="blk:wrong", page_id=99)
    issues = validate_block_extraction_v60(ext, {"block_id": "blk:expected", "page_id": 1, "chunks": []})
    codes = {i.code for i in issues}
    assert "BLOCK_ID_MISMATCH" in codes
    assert "PAGE_ID_MISMATCH" in codes
