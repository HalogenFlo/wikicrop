"""TDD tests for root-cause fixes: flexible codes, unaccented/typo linking, foreign-crop symptom isolation, and range dedup."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Self

from wikicrop_kg.graph import entity_linker_v712 as el
from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex
from wikicrop_kg.web import answer_formatter as af
from wikicrop_kg.web import app as web_app
from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = ROOT / "data" / "graphrag_index_v60"


def _mock_local_index() -> LocalGraphRAGIndex:
    return LocalGraphRAGIndex(INDEX_DIR)


# ---------------------------------------------------------------------------
# 1. Flexible alphanumeric code matching + strict digit-lock + real spans
# ---------------------------------------------------------------------------


def test_flexible_alnum_code_primitives_and_digit_lock() -> None:
    # Spaced, hyphenated, and đ/d stroke variants
    assert el.match_flexible_alnum_code("lúa st24", "so sánh năng suất của st25 và st 24") is None
    m1 = el.match_flexible_alnum_code("st24", "so sánh năng suất của st25 và st 24")
    m2 = el.match_flexible_alnum_code("st25", "so sánh năng suất của st25 và st 24")
    assert m1 is not None and m2 is not None
    assert m1 != m2
    assert "st 24" == "so sánh năng suất của st25 và st 24"[m1[0]:m1[1]]
    assert "st25" == "so sánh năng suất của st25 và st 24"[m2[0]:m2[1]]

    # OM, L, ĐT, formulation codes
    assert el.match_flexible_alnum_code("om5451", "so sánh om 5451 và om-18") == (8, 15)
    assert el.match_flexible_alnum_code("om18", "so sánh om 5451 và om-18") == (19, 24)
    assert el.match_flexible_alnum_code("l27", "giống lạc l 27 và l-29") == (10, 14)
    assert el.match_flexible_alnum_code("l29", "giống lạc l 27 và l-29") == (18, 22)
    assert el.match_flexible_alnum_code("đt12", "giống đậu tương dt 12 và đt 2008") == (16, 21)
    assert el.match_flexible_alnum_code("đt2008", "giống đậu tương dt 12 và đt 2008") == (25, 32)
    assert el.match_flexible_alnum_code("radiant 60ec", "thuốc radiant 60 ec trị sâu gì") == (6, 19)

    # Strict digit-lock negatives
    assert el.match_flexible_alnum_code("st25", "năng suất st 24") is None
    assert el.match_flexible_alnum_code("st25", "năng suất st 9999") is None
    assert el.match_flexible_alnum_code("om5451", "năng suất om 545") is None

    # Joined code tokens for O(1) index lookup
    assert "st24" in el.extract_joined_code_tokens("so sánh st25 và st 24")
    assert "om5451" in el.extract_joined_code_tokens("om-5451 và om 18")
    assert "om18" in el.extract_joined_code_tokens("om-5451 và om 18")
    assert "dt12" in el.extract_joined_code_tokens("đt 12")


def test_resolve_focus_entities_keeps_both_spaced_and_exact_codes() -> None:
    ents = [
        {"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": ["ST25", "Giống lúa ST25"]},
        {"entity_key": "giongcay:lua_st24", "label": "GiongCay", "ten": "Lúa ST24", "cach_goi": ["ST24", "Giống lúa ST24"]},
    ]
    cases = [
        ("so sánh năng suất của Lúa ST25 và st 24", {"giongcay:lua_st25", "giongcay:lua_st24"}),
        ("so sánh năng suất của st25 và st 24", {"giongcay:lua_st25", "giongcay:lua_st24"}),
    ]
    for q, expected in cases:
        focus = web_app._resolve_query_focus_entities(q, ents)
        got = {e["entity_key"] for e in focus["exact_vars"]}
        assert got == expected, f"{q!r}: expected {expected}, got {got}"

    # Verify non-identical real spans in _surface_match_with_span
    q = "so sánh năng suất của Lúa ST25 và st 24"
    qn = web_app.norm_vi_key(q)
    qm = web_app.mask_vi_compound_homonyms(qn)
    s25, sp25, fz25 = web_app._surface_match_with_span(q, qn, qm, ents[0])
    s24, sp24, fz24 = web_app._surface_match_with_span(q, qn, qm, ents[1])
    assert s25 and s24
    assert sp25 is not None and sp24 is not None
    assert sp25 != sp24
    assert fz25 is False and fz24 is False

    # OM, L, ĐT, Radiant flexible focus resolution
    ents2 = [
        {"entity_key": "giongcay:lua_om5451", "label": "GiongCay", "ten": "Lúa OM5451", "cach_goi": ["OM5451"]},
        {"entity_key": "giongcay:lua_om18", "label": "GiongCay", "ten": "Lúa OM18", "cach_goi": ["OM18"]},
    ]
    f2 = web_app._resolve_query_focus_entities("so sánh om 5451 và om-18", ents2)
    assert {e["entity_key"] for e in f2["exact_vars"]} == {"giongcay:lua_om5451", "giongcay:lua_om18"}

    ents3 = [
        {"entity_key": "giongcay:lac_l27", "label": "GiongCay", "ten": "Lạc L27", "cach_goi": ["L27"]},
        {"entity_key": "giongcay:lac_l29", "label": "GiongCay", "ten": "Lạc L29", "cach_goi": ["L29"]},
    ]
    f3 = web_app._resolve_query_focus_entities("giống lạc l 27 và l-29", ents3)
    assert {e["entity_key"] for e in f3["exact_vars"]} == {"giongcay:lac_l27", "giongcay:lac_l29"}

    ents4 = [
        {"entity_key": "giongcay:dau_tuong_dt12", "label": "GiongCay", "ten": "Đậu tương ĐT12", "cach_goi": ["ĐT12"]},
        {"entity_key": "giongcay:dau_tuong_dt2008", "label": "GiongCay", "ten": "Đậu tương ĐT2008", "cach_goi": ["ĐT2008"]},
    ]
    f4 = web_app._resolve_query_focus_entities("giống đậu tương dt 12 và đt 2008", ents4)
    assert {e["entity_key"] for e in f4["exact_vars"]} == {"giongcay:dau_tuong_dt12", "giongcay:dau_tuong_dt2008"}

    ents5 = [
        {"entity_key": "sanphamvattu:radiant_60ec", "label": "SanPhamVatTu", "ten": "Radiant 60EC", "cach_goi": []},
    ]
    f5 = web_app._resolve_query_focus_entities("thuốc radiant 60 ec trị sâu gì", ents5)
    assert {e["entity_key"] for e in f5["exact_mats"]} == {"sanphamvattu:radiant_60ec"}


# ---------------------------------------------------------------------------
# 2. Per-window unaccented matching & general typo recovery + FP guards
# ---------------------------------------------------------------------------


def test_unaccented_window_and_mixed_diacritic_matching() -> None:
    m_b = el.match_unaccented_window("bưởi da xanh", "so sánh lúa st25 và buoi da xanh")
    assert m_b is not None
    assert "so sánh lúa st25 và buoi da xanh"[m_b[0]:m_b[1]] == "buoi da xanh"

    m_s = el.match_unaccented_window("sầu riêng", "kỹ thuật trồng sau rieng và cam sanh")
    assert m_s is not None
    assert "kỹ thuật trồng sau rieng và cam sanh"[m_s[0]:m_s[1]] == "sau rieng"

    # Diacritic isolation MUST hold when query has explicit Vietnamese diacritics
    assert el.match_unaccented_window("dừa", "bệnh trên dứa") is None
    assert el.match_unaccented_window("dứa", "cây dừa") is None
    assert el.match_unaccented_window("dưa hấu", "cây dừa nước") is None


def test_typo_recovery_and_false_positive_guards_on_real_index() -> None:
    idx = _mock_local_index()
    exp = Neo4jExplorer(None, "neo4j")
    exp.bind_local_index(idx)

    # Mixed accented + unaccented
    keys_mix1 = {e["entity_key"] for e in exp.find_query_entities("so sánh lúa ST25 và buoi da xanh", limit=10)}
    assert "giongcay:lua_st25" in keys_mix1
    assert any("buoi_da_xanh" in k for k in keys_mix1), f"missing buoi da xanh in {keys_mix1}"

    keys_mix2 = {e["entity_key"] for e in exp.find_query_entities("kỹ thuật trồng sau rieng và cam sanh", limit=10)}
    assert any("sau_rieng" in k for k in keys_mix2), f"missing sau rieng in {keys_mix2}"
    assert any("cam_sanh" in k for k in keys_mix2), f"missing cam sanh in {keys_mix2}"

    # Multi-word typos (accented & unaccented)
    def _keys(q: str) -> set[str]:
        return {e["entity_key"] for e in exp.find_query_entities(q, limit=10)}

    assert any("dai_thom_8" in k for k in _keys("năng suất lúa đài thm 8"))
    assert any("buoi_da_xanh" in k for k in _keys("đặc điểm buoi da xah"))
    assert any("dao_on" in k for k in _keys("bệnh đạo ôm trên lúa"))
    assert any("sau_rieng" in k for k in _keys("kỹ thuật trồng sầu rêng"))
    assert any("cat_chu" in k for k in _keys("giống xoài cát chuu"))

    # Long single-word typos (edit distance <= 1)
    assert any("buprofezin" in k for k in _keys("hoạt chất buprofezn trừ rầy gì"))
    assert any("spinetoram" in k for k in _keys("thuốc chứa spinetorm"))

    # Anti-false-positive guards
    dua_keys = _keys("bệnh trên dứa")
    assert not any(k == "caytrong:dua" for k in dua_keys)

    xoai_keys = _keys("xoài trong vườn")
    assert not any("xoai_tuong" in k for k in xoai_keys)

    buoi_keys = _keys("bưởi cung cấp vitamin")
    assert not any("buoi_chung" in k for k in buoi_keys)

    st9999_keys = _keys("lúa ST9999")
    assert not any("lua_st25" in k or "lua_st24" in k for k in st9999_keys)

    baobab_keys = _keys("cây baobab châu Phi")
    assert not any(not k.startswith("diadanh:") for k in baobab_keys), baobab_keys
    assert not _keys("cá hồi")

    # Unit checks for single-word fuzzy & damerau_levenshtein
    assert el.damerau_levenshtein("rieng", "reing") == 1
    assert el.damerau_levenshtein("buprofezn", "buprofezin") == 1
    ent_bup = {"entity_key": "hoatchatduongchat:buprofezin", "label": "HoatChatDuongChat", "ten": "Buprofezin", "cach_goi": []}
    assert el.fuzzy_match_single_word_entity("hoạt chất buprofezn trừ rầy gì", ent_bup) is not None
    assert el.fuzzy_match_single_word_entity("cây bưởi", ent_bup) is None


# ---------------------------------------------------------------------------
# 3. Foreign-crop symptom isolation (Local & Neo4j paths)
# ---------------------------------------------------------------------------


def test_symptom_linked_entities_isolates_foreign_crop_local_and_neo4j() -> None:
    idx = _mock_local_index()
    exp_local = Neo4jExplorer(None, "neo4j")
    exp_local.bind_local_index(idx)
    res_local = exp_local.get_symptom_linked_entities(
        ["trieuchung:trai_bi_xi_mu", "trieuchung:day_trai_dua_co_mu"],
        crop_keys=["caytrong:buoi"],
    )
    assert res_local is not None
    sym_names = [s["symptom_name"] for s in res_local["symptoms"]]
    assert "Trái bị xì mủ" in sym_names
    assert "Đáy trái dừa có mủ" not in sym_names

    # Synthetic cross-crop symptom with shared generalist pest
    class _FakeRes:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        def data(self) -> list[dict[str, Any]]:
            return self._rows

    class _FakeSess:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def run(self, cypher: str, **params: Any) -> _FakeRes:
            if "MATCH (s:TrieuChung)" in cypher and "CO_TRIEU_CHUNG" not in cypher:
                return _FakeRes([
                    {"symptom_key": "trieuchung:la_lua_chay_bia", "symptom_name": "Lá lúa cháy bìa"},
                    {"symptom_key": "trieuchung:la_xoai_dom_den", "symptom_name": "Lá xoài đốm đen"},
                ])
            if "MATCH (c:CayTrong)" in cypher and "CO_TRIEU_CHUNG" not in cypher:
                return _FakeRes([
                    {"crop_key": "caytrong:lua", "ten": "Lúa"},
                    {"crop_key": "caytrong:xoai", "ten": "Xoài"},
                ])
            if "CO_TRIEU_CHUNG" in cypher:
                return _FakeRes([
                    {
                        "symptom_key": "trieuchung:la_lua_chay_bia",
                        "symptom_name": "Lá lúa cháy bìa",
                        "entity_key": "saubenh:sau_chung",
                        "entity_name": "Sâu ăn lá chung",
                        "entity_label": "SauBenh",
                        "host_crops": ["Lúa", "Xoài"],
                    },
                    {
                        "symptom_key": "trieuchung:la_xoai_dom_den",
                        "symptom_name": "Lá xoài đốm đen",
                        "entity_key": "saubenh:nam_xoai",
                        "entity_name": "Nấm đốm đen",
                        "entity_label": "SauBenh",
                        "host_crops": ["Xoài"],
                    },
                ])
            return _FakeRes([])

    class _FakeDriver:
        def session(self, **_kwargs: Any) -> _FakeSess:
            return _FakeSess()

    exp_neo = Neo4jExplorer(_FakeDriver(), "neo4j")
    res_neo = exp_neo.get_symptom_linked_entities(
        ["trieuchung:la_lua_chay_bia", "trieuchung:la_xoai_dom_den"],
        crop_keys=["caytrong:xoai"],
    )
    assert res_neo is not None
    assert [s["symptom_name"] for s in res_neo["symptoms"]] == ["Lá xoài đốm đen"]
    assert [p["entity_name"] for p in res_neo["linked_pests"]] == ["Nấm đốm đen"]


# ---------------------------------------------------------------------------
# 4. Canonical numeric range deduplication
# ---------------------------------------------------------------------------


def test_canonical_spec_value_dedup_equivalent_ranges() -> None:
    sigs = [
        af._canonical_spec_value_sig("6,5 đến 7,5 tấn/ha"),
        af._canonical_spec_value_sig("6,5 tới 7,5 tấn/ha"),
        af._canonical_spec_value_sig("6,5-7,5 tấn/ha"),
        af._canonical_spec_value_sig("6.5 – 7.5 tấn/ha"),
        af._canonical_spec_value_sig("từ 6,5 đến 7,5 tấn/ha"),
    ]
    assert len(set(sigs)) == 1

    # Different traits / units
    bucket: list[str] = []
    af._add_canonical_spec_value(bucket, "6,5 đến 7,5 tấn/ha")
    af._add_canonical_spec_value(bucket, "6,5-7,5 tấn/ha")
    af._add_canonical_spec_value(bucket, "8,0-9,0 tấn/ha")
    assert bucket == ["6,5 đến 7,5 tấn/ha", "8,0-9,0 tấn/ha"]

    b_days: list[str] = []
    af._add_canonical_spec_value(b_days, "95 đến 105 ngày")
    af._add_canonical_spec_value(b_days, "95-105 ngày")
    assert b_days == ["95 đến 105 ngày"]

    b_ph: list[str] = []
    af._add_canonical_spec_value(b_ph, "5,5 đến 6,5")
    af._add_canonical_spec_value(b_ph, "5.5-6.5")
    assert b_ph == ["5,5 đến 6,5"]

    b_temp: list[str] = []
    af._add_canonical_spec_value(b_temp, "25 tới 30 °C")
    af._add_canonical_spec_value(b_temp, "25-30 °C")
    assert b_temp == ["25 tới 30 °C"]


def test_unmatched_cultivar_code_and_fuzzy_pest_focus() -> None:
    from wikicrop_kg.graph.graphrag_query import _has_unmatched_cultivar_code

    # Fix 1 (N1): fuzzy-matched cultivar name with matching digits must NOT be falsely rejected
    ents_om_dt = [
        {"entity_key": "giongcay:lua_om5451", "label": "GiongCay", "ten": "Lúa OM5451", "cach_goi": ["OM5451"]},
        {"entity_key": "giongcay:lua_dai_thom_8", "label": "GiongCay", "ten": "Lúa Đài Thơm 8", "cach_goi": ["Đài Thơm 8"]},
    ]
    assert _has_unmatched_cultivar_code("so sánh năng suất om 5451 và lúa đài thm 8", ents_om_dt) is False

    # Fix 3 (N6): nonexistent spaced cultivar code MUST still be flagged as unmatched and preserved by vi_input_norm
    from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input

    norm_st9999 = normalize_vietnamese_input("năng suất lúa st 9999")
    assert "st 9999" in norm_st9999.lower()
    ents_lua = [{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": []}]
    assert _has_unmatched_cultivar_code("năng suất lúa st 9999", ents_lua) is True
    assert _has_unmatched_cultivar_code(norm_st9999, ents_lua) is True

    # Fix 2 (N3): fuzzy-linked SauBenh replaces misspelled surface in pest_focus
    ents_dao_on = [{"entity_key": "saubenh:benh_dao_on", "label": "SauBenh", "ten": "Bệnh đạo ôn", "cach_goi": ["Đạo ôn"]}]
    pf = af._extract_pest_focus("bệnh đạo ôm trên lúa trị bằng thuốc gì", ents_dao_on)
    assert "bệnh đạo ôn" in pf or "đạo ôn" in pf
    assert "đạo ôm" not in pf
    assert "bệnh đạo ôm" not in pf
