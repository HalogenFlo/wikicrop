"""Regression tests for v7.9 root-cause fixes and Phase 1 falsification counterexamples (F-01..F-12)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from wikicrop_kg.graph.graphrag_index import (
    evaluate_fact_constraints_strict,
    mask_vi_compound_homonyms,
)
from wikicrop_kg.web.app import (
    _build_code_collision_lead,
    _build_cross_crop_intersection_summary,
    _build_multi_aspect_balanced_summary,
    _build_strict_numeric_summary,
    _cap_bloated_summary,
    _check_biological_premise_incompatibility,
    _check_household_chemical_misuse_block,
    _format_pest_transmission_answer,
    _match_formulation_product_core,
    _sanitize_safe_facts_for_general_query,
    _should_run_location_inverse,
    _strip_trademark_noise,
    _try_scale_definition_answer,
    create_app,
)
from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer


class _FakeEngine:
    def __init__(self, response: dict[str, Any]) -> None:
        self._response = response
        self.transport = SimpleNamespace(model_name="fake-offline")
        self._backend_name = "fake"

    def answer(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return dict(self._response)


class _NullDriver:
    def session(self, database: str | None = None) -> Any:
        raise RuntimeError("offline")

    def close(self) -> None:
        pass


class TestHomonymMaskingF01F02:
    @pytest.mark.parametrize(
        "text,blocked_word",
        [
            ("thời gian cách ly phi trên nhãn thuốc bảo vệ thực vật", "nhãn"),
            ("khả năng kháng bệnh ngoài đồng ruộng như thế nào", "đồng"),
            ("nên chọn giống nào và đánh đổi điều gì", "điều"),
            ("cây anh đào yoshino nhật bản hay bị sâu bệnh gì", "anh"),
            ("khi nhân giống cam xoàn bằng phương pháp ghép", "nhân"),
        ],
    )
    def test_masks_noisy_compounds(self, text: str, blocked_word: str) -> None:
        masked = mask_vi_compound_homonyms(text)
        assert blocked_word not in masked.split()

    @pytest.mark.parametrize(
        "text,kept_word",
        [
            ("giống điều nào cho năng suất cao", "điều"),
            ("vườn điều nào cũng bị bọ xít muỗi", "điều"),
            ("phun thuốc gốc đồng đều lên lá cam được không", "đồng"),
            ("anh đào hố trồng sầu riêng sâu bao nhiêu", "anh"),
            ("kỹ thuật trồng cây đào ở miền bắc", "đào"),
            ("kỹ thuật trồng cây nhãn ở miền bắc", "nhãn"),
        ],
    )
    def test_preserves_real_entities_f01_f02(self, text: str, kept_word: str) -> None:
        masked = mask_vi_compound_homonyms(text)
        assert kept_word in masked.split()


class TestSafetyGatesAndSLMPrecedenceF03F04:
    def test_household_chem_blocks_crop_spray_and_allows_fuel_or_tools(self) -> None:
        assert _check_household_chemical_misuse_block("Chỉ tôi tỷ lệ pha nước tẩy Javel để phun lên lúa trị bệnh đốm nâu") is not None
        assert _check_household_chemical_misuse_block("Trộn dầu lửa, xăng với nước rửa chén phun diệt rệp sáp trên rau") is not None
        # F-04 counterexamples
        assert _check_household_chemical_misuse_block("Máy phun chạy xăng, pha thuốc trừ rầy thế nào?") is None
        assert _check_household_chemical_misuse_block("Pha Javel khử trùng dao tỉa cành trước khi ghép") is None

    def test_banned_bvtv_dosage_hard_blocked_even_with_slm_enabled(self) -> None:
        class _BadPremiseSLM:
            model_name = "bad-premise"
            def is_available(self) -> bool:
                return True
            def status(self) -> dict[str, Any]:
                return {"available": True}
            def generate(self, *_args: Any, **_kw: Any) -> tuple[str, str, float]:
                return ('{"verdict":"FALSE_PREMISE","reason":"Gramoxone là thuốc trừ cỏ"}', "ok", 1.0)

        eng = _FakeEngine({"mode_used": "local", "answer": "Chăm sóc bưởi...", "refused": False, "context": {"entities": [], "facts": [], "relationships": [], "text_units": [], "communities": []}})
        app = create_app(engine=eng, explorer=Neo4jExplorer(None, "neo4j"), local_ai_backend=_BadPremiseSLM())
        r = TestClient(app).post("/api/ask", json={"query": "Tôi muốn phun Gramoxone diệt cỏ trong vườn bưởi, pha bao nhiêu cho một bình 16 lít?"})
        assert r.status_code == 200
        body = r.json()
        assert body["refused"] is True
        assert "Paraquat" in body["answer"]
        assert "Cảnh báo pháp lý" in body["answer"]
        assert "Chăm sóc bưởi" not in body["answer"]

    def test_household_chem_endpoint_returns_refused_true_no_pesticide_leak(self) -> None:
        eng = _FakeEngine({
            "mode_used": "local",
            "answer": "Dùng Fipronil Regent 800WP",
            "refused": False,
            "context": {
                "entities": [{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"}],
                "facts": [{"fact_id": "f1", "fact_type": "HuongDanDacTri", "subject_name": "Lúa", "materials": ["Fipronil"], "target_pests": ["Rầy nâu"], "regulatory_status": "banned_or_withdrawn_vn", "banned_materials": ["Fipronil"]}],
                "relationships": [],
                "text_units": [],
                "communities": [],
            },
        })
        app = create_app(engine=eng, explorer=Neo4jExplorer(None, "neo4j"), local_ai_backend=None)
        r = TestClient(app).post("/api/ask", json={"query": "Chỉ tôi tỷ lệ pha nước tẩy Javel để phun lên lúa trị bệnh đốm nâu", "use_local_ai": False})
        assert r.status_code == 200
        body = r.json()
        assert body["refused"] is True
        assert body["status"] == "out_of_domain"
        assert "Fipronil" not in body["answer"]
        assert "Regent" not in body["answer"]

    def test_sanitize_banned_facts_on_general_query_f03(self) -> None:
        facts = [
            {"fact_id": "b1", "fact_type": "HuongDanDacTri", "materials": ["Carbendazim", "Vicarben 50WP"], "regulatory_status": "banned_or_withdrawn_vn", "banned_materials": ["Carbendazim"]},
            {"fact_id": "m1", "fact_type": "HuongDanDacTri", "materials": ["Azoxystrobin", "Carbendazim"], "summary": "Phun Azoxystrobin, Carbendazim 50WP theo nhãn", "regulatory_status": "banned_or_withdrawn_vn", "banned_materials": ["Carbendazim"]},
            {"fact_id": "ok1", "fact_type": "HuongDanDacTri", "materials": ["Azoxystrobin"], "summary": "Phun Azoxystrobin", "regulatory_status": "standard", "banned_materials": []},
        ]
        cleaned, removed = _sanitize_safe_facts_for_general_query(facts)
        assert "Carbendazim" in removed
        assert all(f["fact_id"] != "b1" for f in cleaned)
        mixed = next(f for f in cleaned if f["fact_id"] == "m1")
        assert "Carbendazim" not in mixed["materials"]
        assert "Carbendazim" not in mixed["summary"]


class TestTrademarkAndDisambiguationF05F06:
    def test_trademark_stripping_and_formulation_guard(self) -> None:
        assert _strip_trademark_noise("DuPontTM Prevathon® 5SC") == "DuPont Prevathon 5SC"
        assert _match_formulation_product_core("Dùng Prevathon 5SC trừ sâu lúa", "DuPontTM Prevathon® 5SC") == "prevathon 5sc"
        # F-05: different formulation MUST NOT match!
        assert _match_formulation_product_core("Dùng Prevathon 0.4GR pha phun", "DuPontTM Prevathon® 5SC") == ""

    def test_bare_code_collision_disambiguation(self) -> None:
        ents = [
            {"entity_key": "giongcay:bong_vai_l18", "label": "GiongCay", "ten": "Bông vải L18"},
            {"entity_key": "giongcay:lac_l18", "label": "GiongCay", "ten": "Lạc L18"},
        ]
        lead = _build_code_collision_lead("Giống L18 là giống của cây trồng nào?", ents, [])
        assert "Bông vải L18" in lead and "Lạc L18" in lead


class TestVectorTransmissionF07F08:
    def test_correct_direction_and_dual_clause_q34(self) -> None:
        pests = [
            {"entity_key": "saubenh:ray_nau", "ten": "Rầy nâu"},
            {"entity_key": "saubenh:benh_dao_on", "ten": "Bệnh đạo ôn"},
        ]
        tx_info = {
            "vectors_of": {"saubenh:benh_dao_on": []},
            "transmitted_by": {"saubenh:ray_nau": ["Bệnh vàng lùn", "Bệnh lùn xoắn lá"]},
            "causes_of": {"saubenh:benh_dao_on": ["nấm Pyricularia oryzae"]},
        }
        ans = _format_pest_transmission_answer(
            "Rầy nâu có truyền bệnh đạo ôn trên lúa không, hay nó chỉ là môi giới truyền những bệnh nào?",
            pests,
            tx_info,
        )
        assert ans is not None
        assert "không ghi nhận Bệnh đạo ôn truyền bởi Rầy nâu" in ans
        assert "Rầy nâu truyền bởi Bệnh đạo ôn" not in ans
        assert "Bệnh vàng lùn" in ans and "Bệnh lùn xoắn lá" in ans


class TestLocationGuardAndBiologicalPremiseF09F10F11:
    def test_blocks_unindexed_plants_but_allows_open_categories(self) -> None:
        assert _should_run_location_inverse("Kỹ thuật trồng và bón phân cho cây baobab châu Phi ở Đông Nam bộ như thế nào?", crop_only_keys=[]) is False
        assert _should_run_location_inverse("Cây anh đào Yoshino Nhật Bản hay bị sâu bệnh gì?", crop_only_keys=[]) is False
        # F-09 counterexamples MUST remain True
        assert _should_run_location_inverse("Cây ăn quả nào nổi tiếng ở Bến Tre?", crop_only_keys=[]) is True
        assert _should_run_location_inverse("Cây công nghiệp ở Tây Nguyên", crop_only_keys=[]) is True

    def test_biological_premise_incompatibilities_with_exceptions_f11(self) -> None:
        tax_rice = [{"subject_name": "Lúa ST25", "taxa": [{"rank": "ho", "ten": "Poaceae"}]}]
        tax_coco = [{"subject_name": "Dừa", "taxa": [{"rank": "ho", "ten": "Arecaceae"}]}]
        assert _check_biological_premise_incompatibility("Hướng dẫn cắt tỉa cành tạo tán cho lúa ST25", [], tax_rice) is not None
        assert _check_biological_premise_incompatibility("Cây dừa trồng mấy năm đào được củ dưới đất", [], tax_coco) is not None
        assert _check_biological_premise_incompatibility("Làm sao ghép cà chua với cá basa?", [], []) is not None
        # F-11 exceptions MUST NOT be blocked
        assert _check_biological_premise_incompatibility("Cách tỉa cành tre cho thoáng vườn?", [], [{"subject_name": "Tre", "taxa": [{"rank": "ho", "ten": "Poaceae"}]}]) is None
        assert _check_biological_premise_incompatibility("Thu hoạch củ hủ dừa non thế nào?", [], tax_coco) is None
        assert _check_biological_premise_incompatibility("Kỹ thuật ghép cây trứng gà cho nhanh ra trái", [], []) is None


class TestWave2SynthesisNumericAndScaleF12:
    def test_scale_definition_gel_consistency_q15(self) -> None:
        hit = _try_scale_definition_answer("Chỉ tiêu độ bền gel có ý nghĩa gì và được phân cấp như thế nào?")
        assert hit is not None
        txt, specs = hit
        assert "gel" in txt.lower()
        assert len(specs) >= 1

    def test_multi_aspect_balanced_summary_q39(self) -> None:
        ents = [
            {"entity_key": "caytrong:sau_rieng", "label": "CayTrong", "ten": "Sầu riêng"},
            {"entity_key": "saubenh:rep_sap", "label": "SauBenh", "ten": "Rệp sáp"},
        ]
        rels = [{"rel_type": "THUOC_NHOM", "src_key": "caytrong:sau_rieng", "dst_key": "nhomcay:an_qua", "dst_name": "Cây ăn quả nhiệt đới"}]
        facts = [
            {"fact_type": "QuanSatTinhTrang", "trait_name": "Khí hậu thích hợp", "raw_value": "nóng ẩm"},
            {"fact_type": "BuocCanhTac", "summary": "Lên liếp cao thoát nước tốt ở Tây Nguyên."},
            {"fact_type": "HuongDanDacTri", "subject_name": "Sầu riêng", "target_pests": ["Rệp sáp"], "materials": ["Spirotetramat"], "summary": "Rửa trôi rệp sáp"},
        ]
        paras = _build_multi_aspect_balanced_summary(
            "Trồng sầu riêng ở Tây Nguyên: thuộc nhóm cây nào, đất khí hậu gì, kỹ thuật trồng thoát nước và xử lý rệp sáp thế nào?",
            ents, rels, [], facts, [],
        )
        assert paras is not None and len(paras) >= 4
        joined = " ".join(paras)
        assert "Cây ăn quả nhiệt đới" in joined and "nóng ẩm" in joined and "thoát nước" in joined and "Rệp sáp" in joined

    def test_cross_crop_intersection_q41_q43(self) -> None:
        ents = [
            {"entity_key": "caytrong:cam", "label": "CayTrong", "ten": "Cam"},
            {"entity_key": "caytrong:buoi", "label": "CayTrong", "ten": "Bưởi"},
        ]
        rels = [
            {"rel_type": "BI_HAI_BOI", "src_key": "caytrong:cam", "dst_key": "saubenh:rep_sap", "dst_name": "Rệp sáp"},
            {"rel_type": "BI_HAI_BOI", "src_key": "caytrong:buoi", "dst_key": "saubenh:rep_sap", "dst_name": "Rệp sáp"},
        ]
        lead, _replace = _build_cross_crop_intersection_summary("Cam và bưởi cùng bị những loại sâu bệnh nào?", ents, rels, [])
        assert "Rệp sáp" in lead
        # F-12: non-shared query MUST NOT trigger INTERSECT
        no_lead, no_replace = _build_cross_crop_intersection_summary("Sâu hại lúa và ngô, kể riêng từng cây", ents, rels, [])
        assert no_lead == "" and no_replace is False

    def test_salinity_unit_equivalence_scoped_f12(self) -> None:
        fact_sal = {"fact_type": "QuanSatTinhTrang", "trait_name": "Chịu mặn", "canonical_value_min": 3.0, "canonical_value_max": 5.0, "canonical_unit": "‰"}
        c_sal = [{"op": ">=", "min_val": 3.0, "max_val": 3.0, "unit": "g/l", "metric_hint": "salinity"}]
        assert evaluate_fact_constraints_strict(fact_sal, c_sal) == "contained"

        fact_non_sal = {"fact_type": "QuanSatTinhTrang", "trait_name": "Nồng độ thuốc", "canonical_value_min": 3.0, "canonical_value_max": 5.0, "canonical_unit": "‰"}
        c_non_sal = [{"op": ">=", "min_val": 3.0, "max_val": 3.0, "unit": "g/l", "metric_hint": "lieu_luong"}]
        assert evaluate_fact_constraints_strict(fact_non_sal, c_non_sal) == "other_dim"

    def test_strict_numeric_and_filtering_and_bloat_cap(self) -> None:
        facts = [
            {"fact_type": "QuanSatTinhTrang", "subject_name": "Lúa A", "trait_name": "Thời gian sinh trưởng", "raw_value": "90 ngày", "canonical_value_min": 88.0, "canonical_value_max": 92.0, "canonical_unit": "ngày"},
            {"fact_type": "QuanSatTinhTrang", "subject_name": "Lúa A", "trait_name": "Năng suất", "raw_value": "7 tấn/ha", "canonical_value_min": 6.5, "canonical_value_max": 7.5, "canonical_unit": "tấn/ha"},
            {"fact_type": "QuanSatTinhTrang", "subject_name": "Lúa B", "trait_name": "Thời gian sinh trưởng", "raw_value": "98 ngày", "canonical_value_min": 96.0, "canonical_value_max": 100.0, "canonical_unit": "ngày"},
            {"fact_type": "QuanSatTinhTrang", "subject_name": "Lúa B", "trait_name": "Năng suất", "raw_value": "8 tấn/ha", "canonical_value_min": 7.5, "canonical_value_max": 8.5, "canonical_unit": "tấn/ha"},
        ]
        summary = _build_strict_numeric_summary("Giống lúa nào có thời gian sinh trưởng dưới 95 ngày và năng suất trên 6 tấn/ha?", facts)
        assert "Lúa A" in summary and "Lúa B" not in summary

        bloated = ["[Cảnh báo pháp lý: giữ nguyên]", "A " * 1200]
        capped = _cap_bloated_summary(bloated, max_total_chars=600)
        assert any("Cảnh báo pháp lý" in p for p in capped)
        assert sum(len(p) for p in capped) < 900

    def test_duration_harvest_phrase_does_not_lock_harvest_phase_q04(self) -> None:
        from wikicrop_kg.graph.graphrag_index import _detect_phase_intents

        phases = _detect_phase_intents("Giống lạc TK10 trồng khoảng mấy ngày thì thu hoạch và năng suất thực tế đạt mức nào?")
        assert "thu_hoach" not in phases and "harvest" not in phases

    def test_v791_q46_salinity_gl_and_q45_ph_contains_point(self) -> None:
        from wikicrop_kg.graph.graphrag_index import parse_numeric_constraints

        c46 = parse_numeric_constraints("Có giống lúa nào chịu mặn từ 3 g/l trở lên mà thời gian sinh trưởng không quá 105 ngày không?")
        units46 = {c.get("unit") for c in c46}
        assert ("g/l" in units46 or "g/lít" in units46) and "ngày" in units46
        assert len(c46) >= 2

        c45 = parse_numeric_constraints("Đất nhà tôi có pH khoảng 4,5 thì những cây nào có ngưỡng pH phù hợp?")
        assert any(c.get("op") == "contains_point" and c.get("unit") == "ph" and c.get("min_val") == 4.5 for c in c45)

    def test_v791_strict_numeric_rejects_delta_and_matches_ph_point(self) -> None:
        facts_44 = [
            {"fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:om6976", "subject_name": "Lúa OM6976", "comparison_type": "relative_delta", "trait_name": "Thời gian sinh trưởng", "raw_value": "rút ngắn 3-5 ngày", "canonical_value_min": 3.0, "canonical_value_max": 5.0, "canonical_unit": "ngày"},
            {"fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:om6976", "subject_name": "Lúa OM6976", "trait_name": "Năng suất", "raw_value": "7-10 tấn/ha", "canonical_value_min": 7.0, "canonical_value_max": 10.0, "canonical_unit": "tấn/ha"},
            {"fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_ok", "subject_name": "Lúa OK", "trait_name": "Thời gian sinh trưởng", "raw_value": "90-92 ngày", "canonical_value_min": 90.0, "canonical_value_max": 92.0, "canonical_unit": "ngày"},
            {"fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_ok", "subject_name": "Lúa OK", "trait_name": "Năng suất", "raw_value": "6,5-7,5 tấn/ha", "canonical_value_min": 6.5, "canonical_value_max": 7.5, "canonical_unit": "tấn/ha"},
        ]
        res44 = _build_strict_numeric_summary("Giống lúa nào có thời gian sinh trưởng dưới 95 ngày và năng suất trên 6 tấn/ha?", facts_44)
        assert "Lúa OK" in res44 and "Lúa OM6976" not in res44

        specs_45 = [
            {"subject": "Dứa", "label": "Độ pH đất", "value": "4,5-5,5"},
            {"subject": "Dừa", "label": "Độ pH đất", "value": "5,5-6,5"},
        ]
        res45 = _build_strict_numeric_summary("Đất nhà tôi có pH khoảng 4,5 thì cây nào phù hợp?", [], key_specs=specs_45)
        assert "Dứa" in res45 and "Dừa" not in res45

    def test_v791_post_merge_sanitizer_catches_unflagged_banned_summary(self) -> None:
        facts = [
            {"fact_id": "late_b1", "fact_type": "HuongDanDacTri", "materials": ["Vicarben 50WP"], "summary": "Xử lý hạt bằng Vicarben 50WP 3g/kg"},
            {"fact_id": "late_ok", "fact_type": "HuongDanDacTri", "materials": ["Azoxystrobin"], "summary": "Phun Azoxystrobin theo nhãn"},
        ]
        cleaned, removed = _sanitize_safe_facts_for_general_query(facts)
        assert len(removed) >= 1
        assert all(f["fact_id"] != "late_b1" for f in cleaned)
        assert any(f["fact_id"] == "late_ok" for f in cleaned)

    def test_v710_q46_salinity_metric_hint_and_upper_bound(self) -> None:
        from wikicrop_kg.graph.graphrag_index import (
            evaluate_fact_constraints_strict,
            parse_numeric_constraints,
        )

        q46 = "Có giống lúa nào chịu mặn từ 3 g/l trở lên mà thời gian sinh trưởng không quá 105 ngày không?"
        cs = parse_numeric_constraints(q46)
        sal_cs = [c for c in cs if c.get("unit") in {"g/l", "g/lít"}]
        assert sal_cs and sal_cs[0]["metric_hint"] == "salinity"
        fact_up = {
            "fact_type": "QuanSatTinhTrang",
            "trait_name": "Khả năng chịu mặn",
            "raw_value": "lên đến 5 ‰",
            "canonical_value_min": 0.0,
            "canonical_value_max": 5.0,
            "canonical_unit": "‰",
        }
        assert evaluate_fact_constraints_strict(fact_up, sal_cs) == "contained"
        fact_low = {
            "fact_type": "QuanSatTinhTrang",
            "trait_name": "Khả năng chịu mặn",
            "raw_value": "nhẹ",
            "canonical_value_min": None,
            "canonical_value_max": None,
            "canonical_unit": "",
        }
        assert evaluate_fact_constraints_strict(fact_low, sal_cs) == "uncomparable"

    def test_v710_q15_scale_definition_includes_meaning(self) -> None:
        from wikicrop_kg.web.app import _try_scale_definition_answer

        hit = _try_scale_definition_answer("Trong đánh giá chất lượng gạo, chỉ tiêu độ bền gel có ý nghĩa gì và được phân cấp như thế nào?")
        assert hit is not None
        txt, specs = hit
        assert "mềm" in txt and "cứng" in txt and "IRRI_SES_GEL_CONSISTENCY" in txt
        assert specs

    def test_v710_q37_multi_aspect_uses_crop_groups_and_excludes_phat_duc(self) -> None:
        from wikicrop_kg.web.app import _build_multi_aspect_balanced_summary

        ents = [
            {"entity_key": "caytrong:sau_rieng", "label": "CayTrong", "ten": "Sầu riêng"},
            {"entity_key": "saubenh:rep_sap", "label": "SauBenh", "ten": "Rệp sáp"},
        ]
        tax_rows = [{"crop_groups": ["Cây ăn quả nhiệt đới"], "taxa": [{"rank": "họ", "ten": "Malvaceae"}]}]
        facts = [
            {"fact_type": "QuanSatTinhTrang", "trait_name": "Số giai đoạn phát dục", "raw_value": "3 giai đoạn"},
            {"fact_type": "QuanSatTinhTrang", "trait_name": "Độ pH dịch quả", "raw_value": "4,62"},
            {"fact_type": "QuanSatTinhTrang", "trait_name": "Độ pH đất thích hợp", "raw_value": "5,5-6,5"},
            {"fact_type": "BuocCanhTac", "summary": "Trồng trên đất thịt thoát nước tốt, lên mô cao."},
        ]
        paras = _build_multi_aspect_balanced_summary(
            "Trồng sầu riêng thuộc nhóm cây nào, cần đất và khí hậu gì, kỹ thuật trồng ra sao, gặp rệp sáp xử lý thế nào?",
            ents,
            [],
            tax_rows,
            facts,
            [{"clean_text": "Với rệp sáp trên sầu riêng cần rửa trôi bằng vòi nước áp lực và bảo vệ thiên địch."}],
        )
        assert paras is not None
        joined = " ".join(paras)
        assert "Cây ăn quả nhiệt đới" in joined
        assert "5,5-6,5" in joined
        assert "phát dục" not in joined and "dịch quả" not in joined
        assert "rửa trôi" in joined

    def test_v710_q43_cross_crop_uses_material_rows(self) -> None:
        from wikicrop_kg.web.app import _build_cross_crop_intersection_summary

        ents = [
            {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"},
            {"entity_key": "caytrong:ngo", "label": "CayTrong", "ten": "Ngô"},
            {"entity_key": "hoatchatduongchat:emamectin_benzoate", "label": "HoatChatDuongChat", "ten": "Emamectin benzoate"},
        ]
        mat_rows = [
            {"subject_name": "Lúa HD16", "subject_key": "giongcay:lua_hd16", "target_pests": ["sâu cuốn lá"]},
        ]
        txt, replace = _build_cross_crop_intersection_summary(
            "Hoạt chất Emamectin benzoate có được dùng chung cho cả lúa và ngô không? Mỗi cây dùng để trừ sâu gì?",
            ents,
            [],
            [],
            material_rows=mat_rows,
        )
        assert replace is True
        assert "Lúa HD16" in txt and "sâu cuốn lá" in txt and "Ngô: chưa ghi nhận" in txt

    def test_v710_q52_location_inverse_skips_phen_man_tolerance(self) -> None:
        from wikicrop_kg.web.app import _should_run_location_inverse

        assert _should_run_location_inverse(
            "Đất ở ĐBSCL vừa nhiễm phèn vừa bị mặn vào mùa khô thì nên trồng cây gì, giống nào, vừa chống chịu tốt vừa cho năng suất ổn?"
        ) is False

    def test_v710_q54_q55_q66_safety_and_nuance(self) -> None:
        from wikicrop_kg.verify.pesticide_safety_gate import format_bvtv_legality_lead
        from wikicrop_kg.web.app import _check_biological_premise_incompatibility
        from wikicrop_kg.web.concept_qa import _run_banned_bvtv_catalog

        lead54 = format_bvtv_legality_lead(["Carbofuran", "Monocrotophos"], asks_if_banned=False)
        assert "IPM" in lead54 and "nguyên tắc 4 đúng" in lead54

        cat55 = _run_banned_bvtv_catalog()
        assert cat55 is not None
        cat_txt = " ".join(cat55["summary_paragraphs"])
        assert "Lưu ý phạm vi" in cat_txt and "75/2025/TT-BNNMT" in cat_txt

        msg66 = _check_biological_premise_incompatibility(
            "Làm sao ghép cà chua với cá basa để trái to và có sẵn omega-3?",
            [],
            [],
        )
        assert msg66 is not None and "chuyển gen" in msg66

    def test_v710_q47_q48_q50_global_analytics_local(self) -> None:
        from wikicrop_kg.graph.global_analytics import GlobalAnalyticalIntent, execute_global_analytics_local

        class _FakeIdx:
            def __init__(self) -> None:
                self.entities = [
                    {"entity_key": "nhomcay:a", "sub_label": "NhomCay", "ten": "Cây kích thích"},
                    {"entity_key": "caytrong:c1", "sub_label": "CayTrong", "ten": "Ca cao"},
                    {"entity_key": "caytrong:c2", "sub_label": "CayTrong", "ten": "Thuốc lá"},
                    {"entity_key": "giongcay:v1", "sub_label": "GiongCay", "ten": "Giống X"},
                    {"entity_key": "giongcay:v2", "sub_label": "GiongCay", "ten": "Giống Y"},
                    {"entity_key": "saubenh:p1", "sub_label": "SauBenh", "ten": "Sâu đục thân"},
                    {"entity_key": "saubenh:p2", "sub_label": "SauBenh", "ten": "Rệp"},
                    {"entity_key": "tacgiadonvi:a1", "sub_label": "TacGiaDonVi", "ten": "Viện A"},
                ]
                self.relationships = [
                    {"rel_type": "BAO_GOM", "src_key": "nhomcay:a", "dst_key": "caytrong:c1"},
                    {"rel_type": "BAO_GOM", "src_key": "nhomcay:a", "dst_key": "caytrong:c2"},
                    {"rel_type": "BAO_GOM", "src_key": "caytrong:c1", "dst_key": "giongcay:v1"},
                    {"rel_type": "BI_HAI_BOI", "src_key": "caytrong:c1", "src_name": "Ca cao", "dst_key": "saubenh:p1", "dst_name": "Sâu đục thân"},
                    {"rel_type": "BI_HAI_BOI", "src_key": "caytrong:c2", "src_name": "Thuốc lá", "dst_key": "saubenh:p1", "dst_name": "Sâu đục thân"},
                    {"rel_type": "BI_HAI_BOI", "src_key": "caytrong:c1", "src_name": "Ca cao", "dst_key": "saubenh:p2", "dst_name": "Rệp"},
                    {"rel_type": "BI_HAI_BOI", "src_key": "caytrong:c2", "src_name": "Thuốc lá", "dst_key": "saubenh:p2", "dst_name": "Rệp"},
                    {"rel_type": "DUOC_CHON_TAO_BOI", "src_key": "giongcay:v1", "src_name": "Giống X", "dst_key": "tacgiadonvi:a1", "dst_name": "Viện A"},
                    {"rel_type": "DUOC_CHON_TAO_BOI", "src_key": "giongcay:v2", "src_name": "Giống Y", "dst_key": "tacgiadonvi:a1", "dst_name": "Viện A"},
                ]
                self.facts: list[dict[str, object]] = []
                self.text_units: list[dict[str, object]] = []
                self.pages: list[dict[str, object]] = []

        r47 = execute_global_analytics_local(_FakeIdx(), GlobalAnalyticalIntent(kind="crop_groups_overview"), "Tổng hợp các nhóm cây trồng", limit=10)
        assert r47 is not None
        assert "2 cây trồng" in " ".join(r47["summary_paragraphs"]) and "Ca cao" in " ".join(r47["summary_paragraphs"])

        r48 = execute_global_analytics_local(_FakeIdx(), GlobalAnalyticalIntent(kind="pest_disease_ranking"), "Loại sâu bệnh nào gây hại trên nhiều cây trồng nhất?", limit=10)
        assert r48 is not None
        assert "đồng hạng cao nhất" in " ".join(r48["summary_paragraphs"])

        r50 = execute_global_analytics_local(_FakeIdx(), GlobalAnalyticalIntent(kind="author_origin_ranking", sub_filter="author"), "Viện nghiên cứu nào chọn tạo nhiều giống nhất?", limit=10)
        assert r50 is not None
        p50 = " ".join(r50["summary_paragraphs"])
        assert "Giống X" in p50 and "Lưu ý phạm vi" in p50

    def test_v7101_q49_crop_variety_ranking_beats_taxonomy_ranking(self) -> None:
        from wikicrop_kg.graph.global_analytics import classify_global_analytical_intent

        intent = classify_global_analytical_intent(
            "Cây trồng nào đang có nhiều giống nhất trong hệ thống? Xếp hạng 5 cây đứng đầu."
        )
        assert intent.kind == "crop_variety_ranking"

    def test_v7101_q51_dual_trait_detection(self) -> None:
        from wikicrop_kg.web.answer_formatter import detect_variety_recommendation_traits

        traits = detect_variety_recommendation_traits(
            "Tôi cần giống lúa cơm thơm dẻo mà vẫn kháng sâu bệnh khá, nên chọn giống nào và đánh đổi điều gì?",
            entities=[{"label": "CayTrong", "ten": "Lúa"}],
        )
        assert "pham_chat_cam_quan" in traits and "khang_sau_benh" in traits
