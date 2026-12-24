"""Kiểm thử LocalPremiseVerifier không regex, xóa sạch bảng regex cũ & chống rò rỉ cây ngoại lai."""

from __future__ import annotations

import wikicrop_kg.retrieval.engine as eng_mod
from wikicrop_kg.local_ai.premise_verifier import (
    LocalPremiseVerifier,
    build_plant_profile_text,
    parse_premise_verdict_json,
)
from wikicrop_kg.web.answer_formatter import (
    _build_plant_scope,
    _collect_foreign_plant_surfaces,
    format_web_answer,
)


class _StubSLMBackend:
    model_name = "stub-qwen3-v65"

    def __init__(self, responses: list[str | None]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def is_available(self) -> bool:
        return True

    def status(self) -> dict[str, object]:
        return {"enabled": True, "available": True}

    def generate(self, system_prompt: str, user_prompt: str, **kwargs):
        self.calls.append((system_prompt, user_prompt))
        ans = self._responses.pop(0) if self._responses else '{"verdict":"VALID"}'
        return ans, "ok" if ans is not None else "timeout", 12.0


def test_no_hardcoded_morph_regex_tables_remain():
    assert not hasattr(eng_mod, "_MORPH_GROUP_PATTERNS")
    assert not hasattr(eng_mod, "_MORPH_FALSE_PREMISE_RULES")
    assert not hasattr(eng_mod, "has_morphological_false_premise")


def test_parse_premise_verdict_json_variants():
    assert parse_premise_verdict_json('{"verdict":"VALID"}') == ("VALID", "", True)
    assert parse_premise_verdict_json('<think>abc</think>\n{"verdict":"FALSE_PREMISE","reason":"Sai sinh học"}') == (
        "FALSE_PREMISE",
        "Sai sinh học",
        True,
    )
    assert parse_premise_verdict_json("not valid json at all") == ("VALID", "", False)
    assert parse_premise_verdict_json(None) == ("VALID", "", False)


def test_premise_verifier_caching_and_no_backend_graceful():
    v_none = LocalPremiseVerifier(None)
    assert v_none.is_available() is False
    r_skip = v_none.verify("Kỹ thuật cạo mủ trên cây Đậu Hà Lan?")
    assert r_skip.verdict == "SKIPPED"
    assert r_skip.is_false_premise is False

    stub = _StubSLMBackend(['{"verdict":"FALSE_PREMISE","reason":"Đậu Hà Lan không phải cây lấy mủ."}'])
    v = LocalPremiseVerifier(stub)
    prof = build_plant_profile_text(
        [{"ten": "Đậu Hà Lan", "label": "CayTrong"}],
        taxonomy_rows=[{"rank": "Họ", "ten": "Fabaceae"}],
    )
    assert "Đậu Hà Lan" in prof and "Fabaceae" in prof

    r1 = v.verify("Kỹ thuật rạch vỏ cạo mủ trên cây Đậu Hà Lan?", plant_profile=prof)
    r2 = v.verify("Kỹ thuật rạch vỏ cạo mủ trên cây Đậu Hà Lan?", plant_profile=prof)
    assert r1.is_false_premise is True
    assert r2.is_false_premise is True
    assert r2.cache_hit is True
    assert len(stub.calls) == 1


def test_engine_uses_premise_verifier_without_regex():
    stub = _StubSLMBackend(['{"verdict":"FALSE_PREMISE","reason":"Ngô lai không dùng để nuôi tằm."}'])
    eng = eng_mod.UnifiedRetrievalEngine(
        entities=[{"entity_key": "crop:ngo", "sub_label": "CayTrong", "ten": "Ngô"}],
        facts=[
            {
                "fact_id": "f1",
                "fact_type": "QuanSatTinhTrang",
                "subject_key": "crop:ngo",
                "subject_name": "Ngô",
                "trait_name": "Thời gian sinh trưởng",
                "raw_value": "100 ngày",
                "page_id": 1,
                "unit_id": "u:1:0000",
            }
        ],
        text_units=[{"unit_id": "u:1:0000", "page_id": 1, "page_title": "Ngô", "clean_text": "Ngô là cây lương thực."}],
        use_dense=False,
        premise_verifier=LocalPremiseVerifier(stub),
    )
    res = eng.ask("Kỹ thuật nuôi tằm trên lá cây ngô?")
    assert res["refused"] is True
    assert res["refusal_reason"] == "agronomic_false_premise"


def test_foreign_plant_detection_strips_cultivation_guide_prefix():
    entities = [{"entity_key": "crop:dau_ha_lan", "label": "CayTrong", "ten": "Đậu Hà Lan", "cach_goi": []}]
    text_units = [
        {"unit_id": "u:10:0000", "page_title": "Đậu Hà Lan", "clean_text": "Đậu Hà Lan là cây một năm."},
        {
            "unit_id": "u:20:0003",
            "page_title": "Kỹ thuật trồng đậu tương",
            "clean_text": "Đậu tương trồng vụ Xuân và vụ Hè: rạch thành hàng để gieo đậu.",
        },
    ]
    scope = _build_plant_scope("Kỹ thuật gieo trồng đậu Hà Lan?", entities, [])
    foreign = _collect_foreign_plant_surfaces(entities, [], [], text_units, scope)
    assert "đậu tương" in foreign

    fmt = format_web_answer(
        "Kỹ thuật gieo trồng đậu Hà Lan?",
        "Đậu Hà Lan là cây một năm.",
        mode_used="local",
        refused=False,
        entities=entities,
        facts=[],
        relationships=[],
        text_units=text_units,
    )
    joined = " ".join(fmt["summary_paragraphs"]).lower()
    assert "đậu tương" not in joined


def test_parse_premise_verdict_json_strict_no_substring_false_reject() -> None:
    assert parse_premise_verdict_json("không phải false_premise đâu nhé") == ("VALID", "", False)
    assert parse_premise_verdict_json('{"verdict": "VALID", "note": "không phải FALSE_PREMISE"}') == ("VALID", "", True)
    assert parse_premise_verdict_json("{bad json false_premise}") == ("VALID", "", False)
