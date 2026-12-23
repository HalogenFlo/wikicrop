"""Regression tests for WikiCrop-KG v6.6 root-cause pipeline remediations (Stages 1-4)."""

from __future__ import annotations

from wikicrop_kg.canonicalize.edc_v60 import (
    _clean_entity_aliases,
    can_merge_entities_v60,
    canonicalize_bundle_v60,
)
from wikicrop_kg.extract.parallel_runner import _extraction_item_count, _is_substantive_content_block
from wikicrop_kg.extract.prompts_v60 import SYSTEM_EXTRACT_V60, SYSTEM_GLEAN_REVISE_V60
from wikicrop_kg.extract.schemas_v60 import (
    BlockExtractionV60,
    validate_block_extraction_v60,
)
from wikicrop_kg.graph.build_v60 import _extract_bundle_from_blocks, _materialize_banned_actives_v60
from wikicrop_kg.graph.neo4j_loader_v60 import build_neo4j_load_plan_v60
from wikicrop_kg.graph.projection_v60 import annotate_banned_bvtv_v60, materialize_binary_edges_v60
from wikicrop_kg.ingest.stage1_v60 import clean_infobox_summary_v60, fix_broken_order_from_family
from wikicrop_kg.ingest.wikitext_cleaner import clean_wikitext_fragment
from wikicrop_kg.verify.unit_norm_v60 import normalize_observation_unit_v60


def test_v66_stage1_ref_self_closing_preserves_intervening_prose() -> None:
    raw = (
        "Cụm hoa dạng bông dài 5-30 cm.<ref name=\"wiki\" /> "
        "Mỗi bông nhỏ có hai hoa và cho quả chắc.<ref>Nguồn phụ</ref>"
    )
    cleaned = clean_wikitext_fragment(raw)
    assert "Mỗi bông nhỏ có hai hoa" in cleaned
    assert "<ref" not in cleaned.lower()

    # Block HTML tags must insert whitespace/newline instead of gluing adjacent words
    html_raw = "<p>Lúa thơm</p><p>chịu mặn nhẹ</p>"
    html_cleaned = clean_wikitext_fragment(html_raw)
    assert "thơmchịu" not in html_cleaned
    assert "Lúa thơm" in html_cleaned and "chịu mặn nhẹ" in html_cleaned


def test_v66_stage1_infobox_keeps_subject_and_fixes_order_from_family() -> None:
    fixed, changed = fix_broken_order_from_family({"Bo": "Poaceae", "Ho": "Poaceae", "Chi": "Oryza"})
    assert changed is True
    assert fixed["Bo"] == "Poales"

    summary = clean_infobox_summary_v60(
        {"TenCayTrong": "Lúa", "TenGiong": "Lúa ST25", "MaGiong": "ST25", "Bo": "Poales", "Ho": "Poaceae"},
        "",
    )
    assert "Cây trồng Lúa" in summary
    assert "Giống Lúa ST25" in summary
    assert "Mã giống ST25" in summary


def test_v66_stage2_prompts_and_validators_fix_false_positives_and_restore_checks() -> None:
    # Prompts cover key missing predicates & gleaning preservation rule
    assert "DUNG_DE" in SYSTEM_EXTRACT_V60
    assert "LAM_GOC_GHEP_CHO" in SYSTEM_EXTRACT_V60
    assert "TRUYEN_BOI" in SYSTEM_EXTRACT_V60
    assert "GIỮ NGUYÊN 100%" in SYSTEM_GLEAN_REVISE_V60

    block = {
        "block_id": "blk:test:000",
        "page_id": 999,
        "page_title": "Lúa Jasmine 85",
        "chunks": [
            {
                "chunk_id": "u:999:0000",
                "clean_text": (
                    "Lúa Jasmine 85 không kháng rầy nâu. "
                    "Cây thích hợp đất thịt nhẹ nhưng không chịu được ngập úng. "
                    "Dùng rơm rạ lót trái."
                ),
            }
        ],
    }
    valid_ext = BlockExtractionV60.model_validate(
        {
            "entities": [
                {"local_id": "e_v", "sub_label": "GiongCay", "ten": "Lúa Jasmine 85", "evidence": [{"chunk_id": "u:999:0000", "quote": "Lúa Jasmine 85"}]},
                {"local_id": "e_p", "sub_label": "SauBenh", "ten": "rầy nâu", "evidence": [{"chunk_id": "u:999:0000", "quote": "rầy nâu"}]},
                {"local_id": "e_env", "sub_label": "DieuKienMoiTruong", "ten": "đất thịt nhẹ", "evidence": [{"chunk_id": "u:999:0000", "quote": "đất thịt nhẹ"}]},
            ],
            "trait_observations": [],
            "pesticide_guidances": [],
            "cultivation_steps": [
                {
                    "local_id": "cs1",
                    "subject_local_id": "e_v",
                    "phase": "cham_soc",
                    "summary": "Lót trái để tránh tiếp xúc đất",
                    "input_names": ["rơm rạ"],
                    "avoid_input_names": [],
                    "evidence": [{"chunk_id": "u:999:0000", "quote": "Dùng rơm rạ lót trái."}],
                }
            ],
            "direct_relations": [
                {
                    "local_id": "r1",
                    "source_local_id": "e_v",
                    "rel_type": "BI_HAI_BOI",
                    "target_local_id": "e_p",
                    "evidence": [{"chunk_id": "u:999:0000", "quote": "Lúa Jasmine 85 không kháng rầy nâu."}],
                },
                {
                    "local_id": "r2",
                    "source_local_id": "e_v",
                    "rel_type": "THICH_HOP_VOI",
                    "target_local_id": "e_env",
                    "evidence": [{"chunk_id": "u:999:0000", "quote": "Cây thích hợp đất thịt nhẹ nhưng không chịu được ngập úng."}],
                },
            ],
            "coverage": [{"chunk_id": "u:999:0000", "status": "EXTRACTED"}],
            "unresolved": [],
        }
    )
    issues = validate_block_extraction_v60(valid_ext, block)
    codes = {i.code for i in issues}
    assert "POLARITY_INVERSION" not in codes
    assert "AVOIDED_MATERIAL_IN_INPUTS" not in codes
    assert _extraction_item_count(valid_ext) == 6
    assert _is_substantive_content_block({"chunks": [{"clean_text": "x" * 250}]}) is True

    # Restored structural validators catch invalid taxonomy target & duplicate local_id
    bad_ext = BlockExtractionV60.model_validate(
        {
            "entities": [
                {"local_id": "e_dup", "sub_label": "CayTrong", "ten": "Lúa", "evidence": [{"chunk_id": "u:999:0000", "quote": "Lúa"}]},
                {"local_id": "e_dup", "sub_label": "DiaDanh", "ten": "Cần Thơ", "evidence": [{"chunk_id": "u:999:0000", "quote": "Lúa"}]},
            ],
            "trait_observations": [],
            "pesticide_guidances": [],
            "cultivation_steps": [],
            "direct_relations": [
                {
                    "local_id": "r_tax",
                    "source_local_id": "e_dup",
                    "rel_type": "THUOC_PHAN_LOAI",
                    "target_local_id": "e_dup",
                    "evidence": [{"chunk_id": "u:999:0000", "quote": "Lúa"}],
                }
            ],
            "coverage": [],
            "unresolved": [],
        }
    )
    bad_codes = {i.code for i in validate_block_extraction_v60(bad_ext, block)}
    assert "DUPLICATE_LOCAL_ID" in bad_codes


def test_v66_stage3_diacritic_collision_blocklist_chem_and_alias_hygiene() -> None:
    # Diacritic collisions MUST stay distinct
    assert can_merge_entities_v60({"sub_label": "CayTrong", "ten": "Dừa"}, {"sub_label": "CayTrong", "ten": "Dứa"}) is False
    assert can_merge_entities_v60({"sub_label": "CayTrong", "ten": "Tràm"}, {"sub_label": "CayTrong", "ten": "Trâm"}) is False
    assert can_merge_entities_v60({"sub_label": "SauBenh", "ten": "Bọ dưa"}, {"sub_label": "SauBenh", "ten": "Bọ dừa"}) is False
    assert can_merge_entities_v60({"sub_label": "SauBenh", "ten": "Bọ ve"}, {"sub_label": "SauBenh", "ten": "Bọ vẽ"}) is False
    assert can_merge_entities_v60({"sub_label": "TinhTrang", "ten": "Đặc điểm cành"}, {"sub_label": "TinhTrang", "ten": "Đặc điểm cánh"}) is False
    # v6.7 lexical synonym merge: Hình dáng -> Hình dạng
    assert can_merge_entities_v60({"sub_label": "TinhTrang", "ten": "Hình dạng"}, {"sub_label": "TinhTrang", "ten": "Hình dáng"}) is True

    # DO_NOT_MERGE_BLOCKLIST enforced
    assert can_merge_entities_v60(
        {"entity_key": "giongcay:lua_nep_phu_tan", "sub_label": "GiongCay", "ten": "Lúa nếp Phú Tân"},
        {"entity_key": "giongcay:lua_ck92", "sub_label": "GiongCay", "ten": "Lúa CK92"},
    ) is False

    # Parenthetical element symbols merge while keeping oxide separate (F-78)
    assert can_merge_entities_v60(
        {"sub_label": "HoatChatDuongChat", "ten": "Lân (P)"},
        {"sub_label": "HoatChatDuongChat", "ten": "Lân"},
    ) is True
    assert can_merge_entities_v60(
        {"sub_label": "HoatChatDuongChat", "ten": "Lân"},
        {"sub_label": "HoatChatDuongChat", "ten": "P2O5"},
    ) is False

    # Alias hygiene strips ST25 garble, processed product aliases, generic words
    cleaned = _clean_entity_aliases(
        "GiongCay",
        "Lúa ST25",
        ["ST25", "Trà thơm Sóc Trăng", "Bình ST25", "Gạo ST25", "lúa", "Sóc Trăng 25"],
    )
    assert "ST25" in cleaned
    assert "Sóc Trăng 25" in cleaned
    assert "Trà thơm Sóc Trăng" not in cleaned
    assert "Bình ST25" not in cleaned
    assert "Gạo ST25" not in cleaned
    assert "lúa" not in cleaned

    # Build key disambiguation keeps Dừa and Dứa separate end-to-end
    ents, _facts, _rels = _extract_bundle_from_blocks([
        {
            "block_id": "blk:test:col",
            "page_id": 1,
            "result": {
                "entities": [
                    {"local_id": "e1", "sub_label": "CayTrong", "ten": "Dừa", "aliases": []},
                    {"local_id": "e2", "sub_label": "CayTrong", "ten": "Dứa", "aliases": []},
                ],
                "trait_observations": [
                    {
                        "local_id": "o1",
                        "subject_local_id": "e1",
                        "attribute_canonical": "Năng suất",
                        "raw_value": "12 tấn/ha",
                        "unit_raw": "tấn/ha",
                        "gia_tri_min": 12.0,
                        "gia_tri_max": 12.0,
                        "evidence": [{"chunk_id": "u:1:0001", "quote": "Dừa năng suất 12 tấn/ha"}],
                    }
                ],
            },
        }
    ])
    names = {e["ten"] for e in ents if e["sub_label"] == "CayTrong"}
    assert names == {"Dừa", "Dứa"}
    keys = [e["entity_key"] for e in ents if e["sub_label"] == "CayTrong"]
    assert len(set(keys)) == 2
    assert _facts[0]["trait_family"] == "nang_suat"

    # P2O5 preferred over P205 OCR typo
    bundle = canonicalize_bundle_v60(
        [
            {"entity_key": "hoatchatduongchat:p205", "sub_label": "HoatChatDuongChat", "ten": "P205", "aliases": []},
            {"entity_key": "hoatchatduongchat:p2o5", "sub_label": "HoatChatDuongChat", "ten": "P2O5", "aliases": []},
        ],
        [],
        [],
    )
    assert len(bundle["entities"]) == 1
    assert bundle["entities"][0]["ten"] == "P2O5"


def test_v66_unit_norm_safety_and_disjunctive_chua_hoat_chat_guard() -> None:
    ocr = normalize_observation_unit_v60(
        {"trait_name": "Nhiệt độ ngừng sinh trưởng", "raw_value": "130 C", "unit_raw": "C", "gia_tri_min": 130.0, "gia_tri_max": 130.0}
    )
    assert ocr["ocr_temp_suspect"] is True
    assert ocr["unit_conversion_status"] == "suspect_ocr"
    assert ocr["unit_anomaly"] is True

    # Herbicide tolerance QuanSatTinhTrang must NOT be flagged banned BVTV
    facts = annotate_banned_bvtv_v60([
        {
            "fact_id": "obs:gt",
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "giongcay:ngo_nk66_bt_gt",
            "trait_name": "Chống chịu thuốc trừ cỏ",
            "raw_value": "chịu glyphosate",
            "quote": "Giống NK66 Bt/GT chống chịu thuốc trừ cỏ glyphosate.",
            "materials": [],
        }
    ])
    assert facts[0]["regulatory_status"] == "standard"
    assert facts[0]["banned_materials"] == []

    # Disjunctive "Rovral 50WP hoặc Carbendazim" MUST NOT poison Rovral 50WP -> Carbendazim
    ents = [
        {"entity_key": "caytrong:lac", "sub_label": "CayTrong", "ten": "Lạc", "aliases": []},
        {"entity_key": "sanphamvattu:rovral_50wp", "sub_label": "SanPhamVatTu", "ten": "Rovral 50WP", "aliases": []},
        {"entity_key": "saubenh:than_thu", "sub_label": "SauBenh", "ten": "Thán thư", "aliases": []},
    ]
    pg_facts = annotate_banned_bvtv_v60([
        {
            "fact_id": "pg:rovral",
            "fact_type": "HuongDanDacTri",
            "subject_key": "caytrong:lac",
            "target_pest_keys": ["saubenh:than_thu"],
            "product_keys": ["sanphamvattu:rovral_50wp"],
            "active_ingredient_keys": [],
            "materials": ["Rovral 50WP"],
            "quote": "Phun Rovral 50WP hoặc Carbendazim để trừ thán thư.",
            "unit_id": "u:10:0001",
            "char_start": 0,
            "char_end": 50,
        }
    ])
    rels: list[dict] = []
    _materialize_banned_actives_v60(ents, pg_facts, rels)
    projected = materialize_binary_edges_v60(pg_facts, rels, entities=ents)
    chua_edges = [r for r in projected if r["rel_type"] == "CHUA_HOAT_CHAT"]
    assert chua_edges == []


def test_v66_normalize_taxon_rank_handles_vi_and_mixed_inputs() -> None:
    from wikicrop_kg.graph.build_v60 import normalize_taxon_rank

    assert normalize_taxon_rank("Họ") == "ho"
    assert normalize_taxon_rank("Ho") == "ho"
    assert normalize_taxon_rank("family") == "ho"
    assert normalize_taxon_rank("Loài") == "loai"
    assert normalize_taxon_rank("Loai") == "loai"
    assert normalize_taxon_rank("Bộ") == "bo"
    assert normalize_taxon_rank("Bo") == "bo"
    assert normalize_taxon_rank("Chi") == "chi"
    assert normalize_taxon_rank("Phân họ") == "phan_ho"
    assert normalize_taxon_rank("PhanHo") == "phan_ho"
    assert normalize_taxon_rank("variety") == "duoi_loai"
    assert normalize_taxon_rank("subspecies") == "duoi_loai"
    assert normalize_taxon_rank("Thứ") == "duoi_loai"
    assert normalize_taxon_rank("Tông") == "tong"


def test_v66_neo4j_loader_sets_concept_key_ref_flag_and_blocks_bad_material_edge(tmp_path) -> None:
    import json

    (tmp_path / "entities.jsonl").write_text(
        "\n".join([
            json.dumps({"entity_key": "caytrong:lua", "sub_label": "CayTrong", "ten": "Lúa"}, ensure_ascii=False),
            json.dumps({"entity_key": "nhomcay:cay_ho_dau", "sub_label": "NhomCay", "ten": "Cây họ đậu"}, ensure_ascii=False),
            json.dumps({"entity_key": "sanphamvattu:ure", "sub_label": "SanPhamVatTu", "ten": "Urê"}, ensure_ascii=False),
        ])
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "facts.jsonl").write_text(
        json.dumps(
            {
                "fact_id": "step:1",
                "fact_type": "BuocCanhTac",
                "page_id": 10,
                "subject_key": "caytrong:lua",
                "product_keys": ["sanphamvattu:ure", "nhomcay:cay_ho_dau"],
                "active_ingredient_keys": [],
                "unit_id": "u:10:0001",
                "evidence": [
                    {"unit_id": "u:10:0001", "quote": "Bón urê.", "char_start": 0, "char_end": 8},
                    {"unit_id": "u:10:0002", "quote": "Bón lần 2.", "char_start": 0, "char_end": 10},
                ],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "relationships.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "communities.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "text_units.jsonl").write_text(
        "\n".join([
            json.dumps({"unit_id": "u:10:0001", "page_id": 10, "order_index": 0, "chunk_kind": "prose_section", "clean_text": "Bón urê."}, ensure_ascii=False),
            json.dumps({"unit_id": "u:10:0002", "page_id": 10, "order_index": 1, "chunk_kind": "reference_section", "clean_text": "Tham khảo."}, ensure_ascii=False),
        ])
        + "\n",
        encoding="utf-8",
    )
    plan = build_neo4j_load_plan_v60(tmp_path, stage1_dir=None, run_id="test-v66")

    # KhaiNiemMien has both `concept_key` AND `key`
    prod_rows = plan["entities_by_spec"][("KhaiNiemMien:SanPhamVatTu", "concept_key")]
    assert prod_rows[0]["key"] == "sanphamvattu:ure"

    # DoanVanBan has is_reference_section set accurately
    u_map = {u["unit_id"]: u for u in plan["text_units"]}
    assert u_map["u:10:0001"]["is_reference_section"] is False
    assert u_map["u:10:0002"]["is_reference_section"] is True

    # Invalid SU_DUNG_VAT_TU -> NhomCay is blocked; multi-evidence CHUNG_MINH_BOI preserved
    su_dung_dsts = [
        r["d"]
        for (rt, _sl, _sk, _dl, _dk), rows in plan["grouped_edges"].items()
        if rt == "SU_DUNG_VAT_TU"
        for r in rows
    ]
    assert su_dung_dsts == ["sanphamvattu:ure"]
    ev_dsts = {
        r["d"]
        for (rt, _sl, _sk, _dl, _dk), rows in plan["grouped_edges"].items()
        if rt == "CHUNG_MINH_BOI"
        for r in rows
    }
    assert ev_dsts == {"u:10:0001", "u:10:0002"}


def test_v661_head_anchored_accent_safe_plant_scope() -> None:
    from wikicrop_kg.web.answer_formatter import (
        _build_plant_scope,
        _is_subject_in_scope,
        filter_excerpts_by_plant_scope,
    )

    # 1. Pineapple (Dứa) MUST NOT match Coconut (Dừa) or coconut variety "Dừa Dứa"
    dua_ents = [{"label": "CayTrong", "entity_key": "caytrong:dua_b760", "ten": "Dứa", "cach_goi": []}]
    sc_dua = _build_plant_scope("kỹ thuật trồng dứa", dua_ents, [])
    assert _is_subject_in_scope("Dứa", sc_dua, subj_key="caytrong:dua_b760") is True
    assert _is_subject_in_scope("Dứa Queen", sc_dua) is True
    assert _is_subject_in_scope("Dứa Victoria", sc_dua) is True
    assert _is_subject_in_scope("Giống dứa MD2", sc_dua) is True
    assert _is_subject_in_scope("Dừa", sc_dua, subj_key="caytrong:dua") is False
    assert _is_subject_in_scope("Dừa Dứa", sc_dua, subj_key="giongcay:dua_dua") is False
    assert _is_subject_in_scope("Dừa lửa", sc_dua) is False

    excerpts = [
        {"page_title": "Kỹ thuật trồng và chăm sóc dứa", "text": "Dứa Queen nhân giống bằng chồi nách."},
        {"page_title": "Dừa dứa", "text": "Dừa Dứa trưởng thành ra trái khoảng 15 buồng/năm."},
        {"page_title": "Dừa", "text": "Kỹ thuật trồng dừa trên đất phù sa."},
    ]
    kept = filter_excerpts_by_plant_scope("kỹ thuật trồng dứa", excerpts, dua_ents, [])
    assert [e["page_title"] for e in kept] == ["Kỹ thuật trồng và chăm sóc dứa"]

    # 2. Pomelo (Bưởi) MUST NOT match mango variety "Xoài bưởi"
    buoi_ents = [{"label": "CayTrong", "entity_key": "caytrong:buoi", "ten": "Bưởi", "cach_goi": []}]
    sc_buoi = _build_plant_scope("kỹ thuật trồng bưởi", buoi_ents, [])
    assert _is_subject_in_scope("Bưởi da xanh", sc_buoi) is True
    assert _is_subject_in_scope("Xoài bưởi", sc_buoi) is False

    # 3. Orange (Cam) MUST NOT match pomelo variety "Bưởi đường lá cam"
    cam_ents = [{"label": "CayTrong", "entity_key": "caytrong:cam", "ten": "Cam", "cach_goi": []}]
    sc_cam = _build_plant_scope("kỹ thuật trồng cam", cam_ents, [])
    assert _is_subject_in_scope("Cam sành", sc_cam) is True
    assert _is_subject_in_scope("Cam mật không hạt", sc_cam) is True
    assert _is_subject_in_scope("Bưởi đường lá cam", sc_cam) is False


def test_v662_score_and_filter_facts_prioritizes_v66_giongcay_over_caytrong() -> None:
    from wikicrop_kg.graph.graphrag_index import score_and_filter_facts

    entities = [
        {
            "entity_key": "giongcay:lua_nep_phu_tan",
            "label": "GiongCay",
            "nhan": ["ThucTheCayTrong", "GiongCay"],
            "ten": "Lúa nếp Phú Tân",
            "exact_match": True,
            "match_score": 1.0,
        },
        {
            "entity_key": "caytrong:lua",
            "label": "CayTrong",
            "nhan": ["ThucTheCayTrong", "CayTrong"],
            "ten": "Lúa",
            "exact_match": True,
            "match_score": 0.9,
        },
    ]
    facts = [
        {
            "fact_id": "step:parent:1",
            "fact_type": "BuocCanhTac",
            "subject_key": "caytrong:lua",
            "subject_name": "Lúa",
            "phase": "bon_phan",
            "summary": "Bón phân chung cho cây lúa theo 3 đợt.",
            "evidence": [],
        },
        {
            "fact_id": "step:var:1",
            "fact_type": "BuocCanhTac",
            "subject_key": "giongcay:lua_nep_phu_tan",
            "subject_name": "Lúa nếp Phú Tân",
            "phase": "bon_phan",
            "summary": "Áp dụng công thức phân bón 100-46-60 cho giống Nếp AG.",
            "evidence": [],
        },
    ]
    ranked = score_and_filter_facts("cách canh tác lúa nếp phú tân", facts, entities, [], top_k_facts=10)
    assert ranked[0]["fact_id"] == "step:var:1"


def test_v662_api_fetches_direct_variety_steps_even_with_three_plus_obs() -> None:
    from fastapi.testclient import TestClient

    from wikicrop_kg.web.app import create_app

    class _FakeEngine:
        def answer(self, query: str, mode: str = "auto", top_k: int = 8, **_kw):
            return {
                "query": query,
                "mode_used": "local",
                "answer": "stub",
                "citations": [],
                "context": {
                    "entities": [
                        {
                            "entity_key": "giongcay:lua_nep_phu_tan",
                            "label": "GiongCay",
                            "ten": "Lúa nếp Phú Tân",
                            "cach_goi": ["Nếp Phú Tân"],
                        },
                        {
                            "entity_key": "caytrong:lua",
                            "label": "CayTrong",
                            "ten": "Lúa",
                            "cach_goi": [],
                        },
                    ],
                    "facts": [
                        {
                            "fact_id": f"obs:blk:62:012:{i}",
                            "fact_type": "QuanSatTinhTrang",
                            "subject_key": "giongcay:lua_nep_phu_tan",
                            "subject_name": "Lúa nếp Phú Tân",
                            "trait_name": trait,
                            "raw_value": val,
                            "unit_raw": "",
                            "evidence": [{"unit_id": "u:62:0025", "page_title": "Lúa", "quote": f"{trait}: {val}"}],
                        }
                        for i, (trait, val) in enumerate([
                            ("Thời gian sinh trưởng", "Ngắn"),
                            ("Năng suất", "Trên 7 tấn/ha"),
                            ("Chất lượng hạt", "dẻo và thơm đặc trưng"),
                            ("Độ thuần", "98–99 %"),
                        ])
                    ],
                    "relationships": [
                        {
                            "src_key": "caytrong:lua",
                            "src_name": "Lúa",
                            "src_labels": ["CayTrong", "ThucTheCayTrong"],
                            "rel_type": "BAO_GOM",
                            "dst_key": "giongcay:lua_nep_phu_tan",
                            "dst_name": "Lúa nếp Phú Tân",
                            "dst_labels": ["GiongCay", "ThucTheCayTrong"],
                        }
                    ],
                    "text_units": [],
                    "communities": [],
                },
            }

    class _FakeExplorer:
        driver = None
        database = ""

        def __init__(self) -> None:
            self.fetched_keys: list[list[str]] = []

        def find_query_entities(self, _query: str, limit: int = 10):
            return [
                {
                    "entity_key": "giongcay:lua_nep_phu_tan",
                    "label": "GiongCay",
                    "ten": "Lúa nếp Phú Tân",
                    "cach_goi": ["Nếp Phú Tân"],
                }
            ]

        def get_facts_for_entities(self, entity_keys: list[str], *, limit: int = 40):
            self.fetched_keys.append(list(entity_keys))
            if "giongcay:lua_nep_phu_tan" in entity_keys:
                return [
                    {
                        "fact_id": "step:blk:275:000:0",
                        "fact_type": "BuocCanhTac",
                        "subject_key": "giongcay:lua_nep_phu_tan",
                        "subject_name": "Lúa nếp Phú Tân",
                        "phase": "mat_do",
                        "summary": "Sạ với lượng giống 120 kg/ha (giống Nếp AG).",
                        "materials": ["Giống Nếp AG"],
                        "avoid_materials": [],
                        "evidence": [{"unit_id": "u:275:0008", "page_title": "Lúa nếp Phú Tân", "quote": "lượng giống sạ 120 kg/ha"}],
                    },
                    {
                        "fact_id": "step:blk:275:000:1",
                        "fact_type": "BuocCanhTac",
                        "subject_key": "giongcay:lua_nep_phu_tan",
                        "subject_name": "Lúa nếp Phú Tân",
                        "phase": "bon_phan",
                        "summary": "Áp dụng công thức phân bón 100-46-60, chia làm 3 đợt bón.",
                        "materials": ["Phân bón công thức 100-46-60"],
                        "avoid_materials": [],
                        "evidence": [{"unit_id": "u:275:0009", "page_title": "Lúa nếp Phú Tân", "quote": "công thức phân bón 100-46-60"}],
                    },
                ]
            if "caytrong:lua" in entity_keys:
                return [
                    {
                        "fact_id": "step:parent:lua:0",
                        "fact_type": "BuocCanhTac",
                        "subject_key": "caytrong:lua",
                        "subject_name": "Lúa",
                        "phase": "bon_phan",
                        "summary": "Bón phân chung cho lúa.",
                        "evidence": [],
                    }
                ]
            return []

        def enrich_source_excerpts(self, citations, facts, text_units, max_excerpts=8):
            return []

        def get_taxonomy_for_entities(self, _keys):
            return []

    fake_exp = _FakeExplorer()
    app = create_app(engine=_FakeEngine(), explorer=fake_exp, local_ai_backend=False)
    with TestClient(app) as client:
        resp = client.post("/api/ask", json={"query": "cách canh tác lúa nếp phú tân", "use_local_ai": False})
    assert resp.status_code == 200
    data = resp.json()
    assert ["giongcay:lua_nep_phu_tan"] in fake_exp.fetched_keys
    spec_blob = " ".join(f"{sp.get('subject', '')} {sp.get('value', '')}" for sp in (data.get("key_specs") or []))
    assert "Bón phân chung cho lúa" not in spec_blob
    assert "Bón phân chung cho lúa" not in " ".join(data.get("summary_paragraphs") or [])
    fids = {f["fact_id"] for f in data["facts"]}
    assert {"step:blk:275:000:0", "step:blk:275:000:1"} <= fids
    summary_txt = " ".join(data.get("summary_paragraphs") or [])
    assert "chưa ghi nhận quy trình riêng" not in summary_txt.lower()
    assert "120 kg/ha" in summary_txt or "100-46-60" in summary_txt

