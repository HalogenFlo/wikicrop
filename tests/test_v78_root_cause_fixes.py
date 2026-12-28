"""Regression tests for v7.8 systemic root-cause fixes (F-02..F-13 & polisher truncation)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient

from wikicrop_kg.graph.global_analytics import (
    GlobalAnalyticalIntent,
    _is_relative_delta_obs,
    _matches_quant_metric,
    _normalize_extrema_metric_value,
    execute_global_analytics_local,
)
from wikicrop_kg.graph.semantic_router import (
    classify_out_of_scope_semantic,
    is_asking_if_banned_semantic,
    load_router_config,
)
from wikicrop_kg.local_ai.planner import LocalQueryPlanner
from wikicrop_kg.local_ai.rewriter import ShortSummaryPolisher
from wikicrop_kg.web.answer_formatter import _collect_key_specs, format_web_answer
from wikicrop_kg.web.app import _find_query_entities_local, _should_run_location_inverse, create_app
from wikicrop_kg.web.concept_qa import classify_unanchored_agronomic_query
from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

ROOT = Path(__file__).resolve().parents[1]


def test_f02_local_stub_shadowing_promotes_canonical_variety() -> None:
    """Zero-fact GiongCay stub ('NK66') must promote canonical sibling ('NK66 Bt/GT')."""
    fake_idx = SimpleNamespace(
        entities=[
            {
                "entity_key": "giongcay:nk66",
                "sub_label": "GiongCay",
                "label": "GiongCay",
                "ten": "NK66",
                "cach_goi": [],
                "fact_count": 0,
                "has_dedicated_page": False,
            },
            {
                "entity_key": "giongcay:ngo_lai_don_f1_bien_doi_gen_nk66_bt_gt",
                "sub_label": "GiongCay",
                "label": "GiongCay",
                "ten": "Ngô lai đơn F1 biến đổi gen NK66 Bt/GT",
                "cach_goi": ["NK66 Bt/GT", "NK66Bt/GT"],
                "fact_count": 45,
                "has_dedicated_page": True,
            },
        ]
    )
    matched = _find_query_entities_local(
        fake_idx, "Thuốc Anvil 5SC dùng để phòng trừ bệnh gì trên ngô NK66?"
    )
    assert [e["entity_key"] for e in matched] == ["giongcay:ngo_lai_don_f1_bien_doi_gen_nk66_bt_gt"]


def test_f03_bvtv_legality_polarity_and_clean_prototypes() -> None:
    """Corrupted prototypes in bvtv_ask_if_banned must stay repaired, and 'còn được phép' must not invert."""
    cfg = load_router_config()
    ban_protos = (cfg.get("query_intents") or {}).get("bvtv_ask_if_banned") or []
    assert all("cây trồng này o viet nam" not in p for p in ban_protos)
    assert all("cây trồng này luu hanh" not in p for p in ban_protos)
    assert is_asking_if_banned_semantic("Hoạt chất Chlorpyrifos có còn được phép sử dụng trong nông nghiệp Việt Nam không?") is False
    assert is_asking_if_banned_semantic("Hoạt chất Chlorpyrifos có bị cấm ở Việt Nam không?") is True


def test_f04_named_non_banned_material_skips_banned_catalog() -> None:
    """Concrete named non-banned materials (Validamycin, vôi bột) must not fall into banned_bvtv_catalog."""
    ents = [
        {"entity_key": "hoatchatduongchat:validamycin", "label": "HoatChatDuongChat", "ten": "Validamycin", "cach_goi": []},
        {"entity_key": "sanphamvattu:voi_bot", "label": "SanPhamVatTu", "ten": "vôi bột", "cach_goi": []},
    ]
    res = classify_unanchored_agronomic_query(
        "Thuốc Validamycin hoặc vôi bột có bị cấm sử dụng tại Việt Nam không?",
        mentioned_entities=ents,
    )
    assert res is None


def test_f05a_extrema_rejects_relative_deltas_and_substage_windows() -> None:
    """Relative growth-duration deltas and sub-25-day durations must never win shortest-cycle extrema."""
    assert _is_relative_delta_obs({"comparison_type": "relative_delta", "trait_name": "Thời gian sinh trưởng", "raw_value": "3-5 ngày"}) is True
    assert _is_relative_delta_obs({"comparison_type": "absolute", "trait_name": "Mức rút ngắn thời gian sinh trưởng", "raw_value": "7 đến 10"}) is True
    assert _is_relative_delta_obs({"comparison_type": "absolute", "trait_name": "Thời gian sinh trưởng", "raw_value": "rút ngắn 3-5 ngày"}) is True
    assert _is_relative_delta_obs({"comparison_type": "absolute", "trait_name": "Thời gian sinh trưởng", "raw_value": "95-100 ngày"}) is False
    assert _matches_quant_metric("thoi_gian_sinh_truong", "Thời gian thu hoạch", "thoi_gian_sinh_truong") is False
    assert _matches_quant_metric("thoi_gian_sinh_truong", "Thời gian sinh trưởng", "thoi_gian_sinh_truong") is True
    assert _normalize_extrema_metric_value(3.0, "ngày", "thoi_gian_sinh_truong") == (None, "")
    assert _normalize_extrema_metric_value(85.0, "ngày", "thoi_gian_sinh_truong") == (85.0, "ngày")


def test_f05b_and_q12_planner_preserves_superlative_and_phonetic_entity() -> None:
    """SLM planner must keep 'nhất' and restore phonetic typos ('trùng đọt' -> 'chùn đọt') in place."""

    class _FakeSLM:
        model_name = "fake"

        def is_available(self) -> bool:
            return True

        def status(self) -> dict[str, Any]:
            return {"available": True}

        def generate(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> tuple[str, str, float]:
            if "ngắn ngày nhất" in user_prompt.lower():
                return ('{"normalized_query":"Giống lúa nào có thời gian sinh trưởng Ngắn ngày?","mode":"hybrid","scope_tier":"balanced"}', "ok", 1.0)
            return ('{"normalized_query":"Bệnh trùng đọt chuối lây truyền qua môi giới nào?","mode":"hybrid","scope_tier":"balanced"}', "ok", 1.0)

    planner = LocalQueryPlanner(_FakeSLM(), entity_accent_map={"benh chun dot": "Bệnh chùn đọt"})
    r_sup = planner.plan("Giống lúa nào có thời gian sinh trưởng ngắn ngày nhất?")
    assert "nhất" in r_sup.normalized_query.lower()

    r_ph = planner.plan("Bệnh chùn đọt chuối lây truyền qua môi giới nào?")
    assert "Bệnh chùn đọt" in r_ph.normalized_query
    assert "(Bệnh chùn đọt)" not in r_ph.normalized_query


def test_f06_crop_groups_overview_local_compound_question() -> None:
    """execute_global_analytics_local must answer crop_groups_overview + compound variety ranking."""
    fake_idx = SimpleNamespace(
        entities=[
            {"entity_key": "nhomcay:ngu_coc", "sub_label": "NhomCay", "label": "NhomCay", "ten": "Ngũ cốc"},
            {"entity_key": "caytrong:lua", "sub_label": "CayTrong", "label": "CayTrong", "ten": "Lúa"},
            {"entity_key": "giongcay:lua_st25", "sub_label": "GiongCay", "label": "GiongCay", "ten": "Lúa ST25"},
            {"entity_key": "giongcay:lua_om5451", "sub_label": "GiongCay", "label": "GiongCay", "ten": "Lúa OM5451"},
        ],
        relationships=[
            {"src_key": "nhomcay:ngu_coc", "rel_type": "BAO_GOM", "dst_key": "caytrong:lua"},
            {"src_key": "caytrong:lua", "rel_type": "BAO_GOM", "dst_key": "giongcay:lua_st25"},
            {"src_key": "caytrong:lua", "rel_type": "BAO_GOM", "dst_key": "giongcay:lua_om5451"},
        ],
        facts=[],
    )
    res = execute_global_analytics_local(
        fake_idx,
        GlobalAnalyticalIntent(kind="crop_groups_overview"),
        "Trong toàn kho WikiCrop có những nhóm cây trồng chính nào và loài nào có nhiều giống nhất?",
        limit=10,
    )
    assert res is not None
    joined = " ".join(res["summary_paragraphs"])
    assert "Ngũ cốc" in joined
    assert "Lúa" in joined
    assert "2 giống" in joined


def test_f07_impossible_riddle_refused_before_unanchored_env() -> None:
    """Impossible biological riddle must return NOT_FOUND even when environment entities appear."""

    class _DummyEngine:
        def answer(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            raise AssertionError("Should be refused before calling engine.answer")

    app = create_app(engine=_DummyEngine(), explorer=Neo4jExplorer(None, "neo4j"), local_ai_backend=False)
    with TestClient(app) as client:
        r = client.post(
            "/api/ask",
            json={
                "query": "Có giống cây trồng nào không cần ánh sáng, không cần nước và không cần đất vẫn sống không?",
                "mode": "auto",
                "top_k": 0,
                "use_local_ai": False,
            },
        )
    assert r.status_code == 200
    body = r.json()
    assert body["refused"] is True
    assert body["status"] == "not_found"
    assert body["slm_fallback_reason"] == "impossible_riddle"


def test_f08_foreign_fruit_not_misclassified_as_mushroom() -> None:
    """Foreign fruit cultivation query must NOT be classified as mushroom_cultivation."""
    assert classify_out_of_scope_semantic("Kỹ thuật trồng cây nho Mẫu Đơn Shine Muscat ở Nhật Bản như thế nào?") != "mushroom_cultivation"


def test_f10_dangling_negation_fragment_filtered_from_single_variety_prose() -> None:
    """Cross-row fragment 'Không phải một giống riêng.' must not attach to Sầu riêng Ri6."""
    formatted = format_web_answer(
        "Độ ngọt Brix và đặc điểm quả của sầu riêng Ri6 như thế nào?",
        "Không phải một giống riêng. Sầu riêng Ri6 có cơm vàng, thịt dày, vị ngọt béo đậm đà.",
        mode_used="local",
        refused=False,
        entities=[{"entity_key": "giongcay:sau_rieng_ri6", "label": "GiongCay", "ten": "Sầu riêng Ri6", "cach_goi": ["Ri6"]}],
        facts=[],
        relationships=[],
        text_units=[
            {
                "unit_id": "u:888:0004",
                "page_title": "Sầu riêng Ri6",
                "clean_text": "Không phải một giống riêng. Sầu riêng Ri6 có cơm vàng, thịt dày, vị ngọt béo đậm đà.",
            }
        ],
    )
    joined = " ".join(formatted["summary_paragraphs"])
    assert "Không phải một giống riêng" not in joined
    assert "Sầu riêng Ri6" in joined


def test_f12_multirow_table_points_never_leak_across_varieties() -> None:
    """Flattened multi-row table line must split on STT / Tên giống so OM5451 never leaks under Lúa ST25."""
    specs = _collect_key_specs(
        facts=[],
        table_points=[
            (
                "STT: 1 — Tên giống lúa: Lúa OM5451 — Năng suất: 6-8 tấn/ha — Khả năng chịu mặn: kém — "
                "STT: 4 — Tên giống lúa: Lúa ST25 — Năng suất: 6,5-7,0 tấn/ha — Khả năng chịu mặn: rất tốt"
            )
        ],
        variety_surfaces={"lua st25", "st25", "lua om5451", "om5451"},
        parent_crop_noise=set(),
        target_subjects=[
            {"ten": "Lúa ST25", "entity_key": "giongcay:lua_st25", "label": "GiongCay"},
            {"ten": "Lúa OM5451", "entity_key": "giongcay:lua_om5451", "label": "GiongCay"},
        ],
        query="So sánh giống lúa ST25 và lúa OM5451 về năng suất",
    )
    st25_vals = " ".join(sp["value"] for sp in specs if "ST25" in sp["subject"])
    om_vals = " ".join(sp["value"] for sp in specs if "OM5451" in sp["subject"])
    assert "rất tốt" in st25_vals
    assert "kém" not in st25_vals
    assert "kém" in om_vals
    assert "rất tốt" not in om_vals


def test_polisher_never_silently_truncates_bullets_past_max_bullets() -> None:
    """ShortSummaryPolisher must return full deterministic body when bullets exceed MAX_BULLETS."""

    class _FailIfCalledSLM:
        model_name = "never"

        def is_available(self) -> bool:
            return True

        def status(self) -> dict[str, Any]:
            return {"available": True}

        def generate(self, *args: Any, **kwargs: Any) -> tuple[str, str, float]:
            raise AssertionError("Should skip SLM polishing cleanly when bullet count > MAX_BULLETS")

    polisher = ShortSummaryPolisher(_FailIfCalledSLM())
    bullets = [f"Ý kiểm tra số {i} mô tả triệu chứng nông học quan trọng." for i in range(1, polisher.MAX_BULLETS + 3)]
    res = polisher.polish("Câu hỏi kiểm tra?", bullets)
    assert res.accepted is False
    assert res.fallback_reason == "too_many_bullets"
    for b in bullets:
        assert b.rstrip(".") in res.text


def test_q04_quant_metric_requires_numeric_unit_in_prose() -> None:
    """Mentioning bare word 'năng suất' without tấn/ha must trigger structured summary inclusion."""
    formatted = format_web_answer(
        "Năng suất và thời gian sinh trưởng của lúa ST25 là bao nhiêu?",
        "Giống lúa ST25 cho chất lượng năng suất ổn định. Thời gian sinh trưởng 105 – 115 ngày.",
        mode_used="local",
        refused=False,
        entities=[{"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": ["ST25"]}],
        facts=[
            {
                "fact_id": "obs:st25:ns",
                "fact_type": "QuanSatTinhTrang",
                "subject_key": "giongcay:lua_st25",
                "subject_name": "Lúa ST25",
                "trait_name": "Năng suất",
                "raw_value": "6,5-7,0",
                "unit_raw": "tấn/ha",
            },
            {
                "fact_id": "obs:st25:tgst",
                "fact_type": "QuanSatTinhTrang",
                "subject_key": "giongcay:lua_st25",
                "subject_name": "Lúa ST25",
                "trait_name": "Thời gian sinh trưởng",
                "raw_value": "105-115",
                "unit_raw": "ngày",
            },
        ],
        relationships=[],
        text_units=[],
    )
    joined = " ".join(formatted["summary_paragraphs"])
    assert "6,5-7,0" in joined
    assert "tấn/ha" in joined


def test_q48_location_inverse_skips_unindexed_specific_crop_cultivation() -> None:
    """Specific unindexed crop cultivation query must NOT fall back to country crop listing."""
    assert _should_run_location_inverse(
        "Kỹ thuật trồng cây nho Mẫu Đơn Shine Muscat ở Nhật Bản như thế nào?",
        crop_only_keys=[],
    ) is False
    # Genuine location inverse queries must keep working.
    assert _should_run_location_inverse(
        "Ở tỉnh Bến Tre trồng những cây trồng đặc sản nào?",
        crop_only_keys=[],
    ) is True

