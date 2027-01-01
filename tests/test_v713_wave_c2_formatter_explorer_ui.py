"""Regression tests for Wave C-2 (answer_formatter, neo4j_explorer parity, app.py, concept_qa, frontend)."""

from __future__ import annotations

from pathlib import Path

from wikicrop_kg.web import answer_formatter as af
from wikicrop_kg.web import concept_qa, neo4j_explorer

ROOT = Path(__file__).resolve().parents[1]


def test_c2_answer_formatter_diacritic_units_and_compound_traps() -> None:
    # Diacritic / crop-prefix isolation
    scope = {
        "crop_surfaces": {"dừa"},
        "variety_surfaces": set(),
        "crop_keys": {"caytrong:dua"},
        "variety_keys": set(),
        "allowed_crop_slugs": {"dua"},
        "is_cross_crop": False,
    }
    assert not af._is_subject_in_scope("Dưa hấu", scope, subj_key="giongcay:dua_hau", relationships=[])

    # Compound-word traps
    assert not af._is_negative_resistance_val("Kháng chủ yếu rầy nâu")
    assert af._is_negative_resistance_val("Kháng yếu rầy nâu")

    # Double-unit & wikitext cleanup
    assert af._clean_spec_value("7 tấn tấn/ha") == "7 tấn/ha"
    assert af._clean_spec_value("120 kg kg/ha") == "120 kg/ha"
    assert af._clean_spec_value("10 ngày ngày") == "10 ngày"
    assert af._clean_spec_value("'''[[Lúa ST25|ST25]]''' đạt 7 tấn/ha") == "ST25 đạt 7 tấn/ha"


def test_c2_neo4j_explorer_parity_cypher_and_local_excerpts() -> None:
    captured: list[str] = []

    class _FakeRes:
        def data(self):
            return []

    class _FakeSess:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, cypher, **kwargs):
            captured.append(cypher)
            return _FakeRes()

    class _FakeDriver:
        def session(self, **kwargs):
            return _FakeSess()

    exp = neo4j_explorer.Neo4jExplorer.__new__(neo4j_explorer.Neo4jExplorer)
    exp.driver = _FakeDriver()
    exp.database = "neo4j"
    exp.local_index = None

    exp.get_crop_group_members(["nhomcay:cay_an_qua_nhiet_doi"])
    assert captured and "BAO_GOM*0..8" in captured[-1]

    captured.clear()
    exp.get_facts_for_entities(["caytrong:lua"])
    assert captured
    assert "unit_anomaly" in captured[-1]
    assert "exclude_from_retrieval" in captured[-1]

    class _LocalIdx:
        def __init__(self) -> None:
            self.text_units = [
                {"unit_id": "u:ok", "clean_text": "Hợp lệ", "page_title": "Lúa"},
                {"unit_id": "u:excl", "clean_text": "Bị loại", "page_title": "Lúa", "exclude_from_retrieval": True},
                {"unit_id": "u:ref", "clean_text": "Tài liệu tham khảo", "page_title": "Lúa", "is_reference_section": True},
            ]

    exp_loc = neo4j_explorer.Neo4jExplorer(None, local_index=_LocalIdx())
    excerpts = exp_loc.enrich_source_excerpts(
        [],
        [],
        [
            {"unit_id": "u:ok", "clean_text": "Hợp lệ"},
            {"unit_id": "u:excl", "clean_text": "Bị loại"},
            {"unit_id": "u:ref", "clean_text": "Tài liệu tham khảo"},
        ],
    )
    uids = [e["unit_id"] for e in excerpts]
    assert "u:ok" in uids
    assert "u:excl" not in uids
    assert "u:ref" not in uids


def test_c2_concept_qa_diadanh_does_not_suppress_anchored_profile() -> None:
    assert "DiaDanh" not in concept_qa._ANCHORED_PROFILE_LABELS


def test_c2_app_and_frontend_hardening() -> None:
    app_src = (ROOT / "src" / "wikicrop_kg" / "web" / "app.py").read_text(encoding="utf-8")
    assert '"subject_key": _mk_c' in app_src or '_row_c["subject_key"] = _mk_c' in app_src
    assert "if _sent[0].islower() and not re.match(" in app_src

    html = (ROOT / "src" / "wikicrop_kg" / "web" / "static" / "index.html").read_text(encoding="utf-8")
    assert "/static/styles.css?v=17" in html
    assert "/static/app.js?v=26" in html

    js = (ROOT / "src" / "wikicrop_kg" / "web" / "static" / "app.js").read_text(encoding="utf-8")
    assert 'ev.key === "Escape"' in js
    assert 'data.status === "mention_only"' in js
    assert "healthReqSeq" in js and "exploreSearchSeq" in js and "exploreDetailSeq" in js
    assert "explore-graph-ctrl" in js and 'querySelectorAll(".explore-graph-ctrl")' in js
    assert "/api/ask/cancel/" in js
    assert "badges.join(\" \")" in js
