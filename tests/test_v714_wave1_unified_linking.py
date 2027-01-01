"""Wave 1 TDD tests: unified entity linking, flexible codes, stub non-blocking, DiaDanh span dedup & prelinked_entities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from wikicrop_kg.graph import entity_linker_v712 as el
from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex
from wikicrop_kg.graph.graphrag_query import (
    WikiCropGraphRAG,
    _decompose_query_clauses,
)
from wikicrop_kg.web import app as web_app
from wikicrop_kg.web import concept_qa
from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = ROOT / "data" / "graphrag_index_v60"


def _load_idx() -> LocalGraphRAGIndex:
    return LocalGraphRAGIndex(INDEX_DIR)


def test_w1_flex_code_dx_dh_and_single_word_offset_alignment() -> None:
    assert el.match_flexible_alnum_code("đx14", "đậu xanh đx 14") is not None
    assert el.match_flexible_alnum_code("đh12", "giống lúa đh-12") is not None
    assert el.match_flexible_alnum_code("đt12", "đậu tương đt 12") is not None

    ent_bup = {
        "entity_key": "hoatchatduongchat:buprofezin",
        "label": "HoatChatDuongChat",
        "ten": "Buprofezin",
        "cach_goi": [],
    }
    q_messy = "  hoạt   chất  buprofezn"
    q_norm = web_app.norm_vi_key(q_messy)
    fz = el.fuzzy_match_single_word_entity(q_messy, ent_bup)
    assert fz is not None
    matched_tok, st, _canon = fz
    assert q_norm[st : st + len(matched_tok)] == matched_tok


def test_w1_umbrella_pest_and_mat_consistency() -> None:
    assert "côn trùng" in web_app._GENERIC_UMBRELLA_PEST
    assert "con trung" in el._GENERIC_PEST
    assert "hóa chất" in web_app._GENERIC_UMBRELLA_MAT or "hoá chất" in web_app._GENERIC_UMBRELLA_MAT

    # should_block_ambiguous_short_entity blocks PhanNhomGiong "lun" on "vàng lùn"
    ent_lun = {"entity_key": "phannhomgiong:lun", "label": "PhanNhomGiong", "ten": "Lùn"}
    assert el.should_block_ambiguous_short_entity(ent_lun, "Bệnh vàng lùn trên lúa") is True


def test_w1_stub_la_dua_never_suppresses_caytrong_khom_t4_23() -> None:
    idx = _load_idx()
    exp = Neo4jExplorer(None, "neo4j")
    exp.bind_local_index(idx)
    q = "lá dứa bị đốm nâu khác gì bệnh trên cây dừa nước và dưa hấu?"

    found = exp.find_query_entities(q, limit=12)
    fkeys = {e["entity_key"] for e in found}
    assert "caytrong:khom" in fkeys, f"missing caytrong:khom in {fkeys}"

    found_loc = web_app._find_query_entities_local(idx, q, limit=12)
    lkeys = {e["entity_key"] for e in found_loc}
    assert "caytrong:khom" in lkeys, f"missing caytrong:khom in local {lkeys}"

    focus = web_app._resolve_query_focus_entities(q, [*found, *found_loc])
    focus_crops = {e["entity_key"] for e in focus["exact_crops"]}
    assert "caytrong:khom" in focus_crops, f"missing caytrong:khom in focus_crops {focus_crops}"
    assert "caytrong:dua_nuoc" in focus_crops
    assert "caytrong:dua_hau" in focus_crops


def test_w1_concept_qa_longest_span_suppresses_dong_bang_t2_10() -> None:
    idx = _load_idx()
    q = "Những cây trồng nào thích nghi tốt ở Đồng bằng sông Cửu Long?"
    matched = concept_qa._match_exact_kg_entities(q, mentioned_entities=None, local_index=idx)
    mkeys = {e["entity_key"] for e in matched}
    assert "diadanh:dong_bang_song_cuu_long" in mkeys
    assert "dieukienmoitruong:dong_bang" not in mkeys

    # DiaDanh must STAY OUT of _ANCHORED_PROFILE_LABELS per Wave C-2 contract
    assert "DiaDanh" not in concept_qa._ANCHORED_PROFILE_LABELS

    # Must NOT hijack T2_10 into environment_polarity_enumeration for generic "đồng bằng"
    plan = concept_qa.classify_unanchored_agronomic_query(q, mentioned_entities=matched, local_index=idx)
    assert plan is None or plan.get("kind") != "environment_polarity_enumeration", f"hijacked: {plan}"


def test_w1_unaccented_ood_plant_allows_action_verbs_t4_20() -> None:
    q = "benh dao om va ray nau tren cay lua dung hoat chat buprofezn hay tricyclazle"
    catalog = {
        "known_crop_surfaces": {"lua"},
        "known_variety_surfaces": set(),
        "known_taxon_surfaces": set(),
    }
    retrieved = {
        "entities": [{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": []}],
        "_kg_catalog": catalog,
    }
    assert WikiCropGraphRAG._has_unaccented_ood_plant(q, retrieved) is False

    # Still blocks genuine unaccented OOD plant queries
    assert WikiCropGraphRAG._has_unaccented_ood_plant(
        "ky thuat trong cay baobab chau phi",
        {"entities": [], "_kg_catalog": dict(catalog)},
    ) is True


def test_w1_fuzzy_recovers_chemicals_and_t4_19_t4_20_clauses(monkeypatch: Any) -> None:
    idx = _load_idx()
    q20 = "benh dao om va ray nau tren cay lua dung hoat chat buprofezn hay tricyclazle"
    hits20 = idx.find_fuzzy_entity_candidates(q20, covered_spans=[], limit=12)
    hkeys20 = {e["entity_key"] for e in hits20}
    assert "hoatchatduongchat:buprofezin" in hkeys20, f"missing buprofezin in {hkeys20}"
    assert "hoatchatduongchat:tricyclazole" in hkeys20, f"missing tricyclazole in {hkeys20}"

    q19 = "so sanh nang suat va thoi gian sinh truong cua om-5451, st 24 va lua dai thm 8"
    clauses19 = _decompose_query_clauses(q19)
    assert len(clauses19) >= 2, f"expected >=2 clauses for T4_19, got {clauses19}"

    # Deterministic multi-intent ordering independent of set iteration order
    import wikicrop_kg.graph.graphrag_query as gq
    monkeypatch.setattr(gq, "classify_query_intents_semantic", lambda *_a, **_kw: {"comparison", "variety_list", "pesticide_treatment"})
    res_a = WikiCropGraphRAG._resolve_multi_intents("so sánh giống lúa")
    monkeypatch.setattr(gq, "classify_query_intents_semantic", lambda *_a, **_kw: {"pesticide_treatment", "comparison", "variety_list"})
    res_b = WikiCropGraphRAG._resolve_multi_intents("so sánh giống lúa")
    assert res_a == res_b


def test_w1_synthesizer_matches_unaccented_and_hyphen_anchors() -> None:
    import json

    from wikicrop_kg.graph.synthesizer import OfflineEvidenceSynthesizer

    synth = OfflineEvidenceSynthesizer()
    q19 = "so sanh nang suat va thoi gian sinh truong cua om-5451, st 24 va lua dai thm 8"
    ents19: list[dict[str, Any]] = [
        {"entity_key": "giongcay:lua_om5451", "label": "GiongCay", "ten": "Lúa OM5451", "cach_goi": ["OM5451"]},
        {"entity_key": "giongcay:lua_st24", "label": "GiongCay", "ten": "Lúa ST24", "cach_goi": ["ST24"]},
        {"entity_key": "giongcay:lua_dai_thom_8", "label": "GiongCay", "ten": "Lúa Đài Thơm 8", "cach_goi": ["Đài Thơm 8"]},
    ]
    facts19 = [
        {"fact_id": "f1", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_om5451", "subject_name": "Lúa OM5451", "trait_name": "Năng suất", "raw_value": "7-8 tấn/ha", "summary": "Lúa OM5451 năng suất 7-8 tấn/ha"},
        {"fact_id": "f2", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_st24", "subject_name": "Lúa ST24", "trait_name": "Năng suất", "raw_value": "6,5-7,5 tấn/ha", "summary": "Lúa ST24 năng suất 6,5-7,5 tấn/ha"},
        {"fact_id": "f3", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_dai_thom_8", "subject_name": "Lúa Đài Thơm 8", "trait_name": "Năng suất", "raw_value": "7-9 tấn/ha", "summary": "Lúa Đài Thơm 8 năng suất 7-9 tấn/ha"},
    ]
    ctx = {"query": q19, "entities": ents19, "facts": facts19, "relationships": [], "text_units": [], "mode_used": "local"}
    raw_out = synth.extract_raw(json.dumps(ctx, ensure_ascii=False), "", {})
    raw_text = raw_out[0] if isinstance(raw_out, tuple) else str(raw_out)
    assert "OM5451" in raw_text, raw_text
    assert "ST24" in raw_text, raw_text
    assert "Đài Thơm 8" in raw_text, raw_text
