"""Test-First (RED) cho Pha 4 WikiCrop-KG v6.0: UnifiedRetrievalEngine, Option B Local AI & UI Graph Fidelity."""

from __future__ import annotations

import json
from pathlib import Path


def test_bm25_ppr_and_cross_encoder_offline_fallback() -> None:
    from wikicrop_kg.retrieval.bm25 import VietnameseBM25Plus
    from wikicrop_kg.retrieval.cross_encoder import LocalCrossEncoderReranker
    from wikicrop_kg.retrieval.ppr import personalized_pagerank_scores

    docs = [
        {"id": "d1", "text": "Lúa ST25 kháng bệnh bạc lá và cho năng suất 7-8 tấn/ha"},
        {"id": "d2", "text": "Bưởi da xanh thích hợp đất phù sa vùng Bến Tre"},
        {"id": "d3", "text": "Thuốc Azoxystrobin phòng trừ bệnh đạo ôn hại lúa"},
    ]
    bm25 = VietnameseBM25Plus(docs)
    top = bm25.search("năng suất lúa ST25", top_k=2)
    assert top[0]["id"] == "d1"

    reranker = LocalCrossEncoderReranker(model_name=None)
    reranked = reranker.rerank("thuốc trị đạo ôn hại lúa", docs, top_k=3)
    assert reranked[0]["id"] == "d3"

    edges = [
        ("crop:lua", "variety:lua:st25", 1.0),
        ("variety:lua:st25", "pest:bac_la", 1.0),
        ("crop:buoi", "loc:ben_tre", 1.0),
    ]
    scores = personalized_pagerank_scores(edges, seeds={"variety:lua:st25": 1.0})
    assert scores["pest:bac_la"] > scores["loc:ben_tre"]


def test_unified_retrieval_engine_no_1800_cap_and_3hop_pesticide_inheritance() -> None:
    from wikicrop_kg.retrieval.engine import UnifiedRetrievalEngine

    entities = [
        {"entity_key": "crop:lua", "sub_label": "CayTrong", "ten": "Lúa", "aliases": []},
        {"entity_key": "variety:lua:st25", "sub_label": "GiongCay", "ten": "Lúa ST25", "aliases": ["ST25"]},
        {"entity_key": "pest:dao_on", "sub_label": "SauBenh", "ten": "Bệnh đạo ôn", "aliases": []},
        {"entity_key": "act:azoxystrobin", "sub_label": "HoatChatDuongChat", "ten": "Azoxystrobin", "aliases": []},
    ]
    relationships = [
        {"rel_type": "BAO_GOM", "src_key": "crop:lua", "dst_key": "variety:lua:st25", "quote": "Lúa ST25 là giống lúa"},
        {"rel_type": "BI_HAI_BOI", "src_key": "crop:lua", "dst_key": "pest:dao_on", "quote": "Lúa bị bệnh đạo ôn"},
        {"rel_type": "DAC_TRI_CHO", "src_key": "act:azoxystrobin", "dst_key": "pest:dao_on", "quote": "Azoxystrobin trị đạo ôn"},
    ]
    long_text = " ".join([f"Thông tin kỹ thuật số {i} của giống lúa ST25 về năng suất và phòng trừ sâu bệnh." for i in range(1, 60)])
    facts = [
        {
            "fact_id": "pg1",
            "fact_type": "HuongDanDacTri",
            "subject_key": "crop:lua",
            "target_pest_keys": ["pest:dao_on"],
            "active_ingredient_keys": ["act:azoxystrobin"],
            "materials": ["Azoxystrobin"],
            "summary": "Dùng Azoxystrobin phòng trừ bệnh đạo ôn trên lúa.",
            "regulatory_status": "allowed",
            "evidence": [{"unit_id": "u:1:0001", "quote": "Dùng Azoxystrobin phòng trừ bệnh đạo ôn."}],
        },
        {
            "fact_id": "obs_long",
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "variety:lua:st25",
            "summary": long_text,
            "evidence": [{"unit_id": "u:1:0002", "quote": long_text[:120]}],
        },
    ]
    text_units = [
        {"unit_id": "u:1:0001", "page_id": 1, "clean_text": "Dùng Azoxystrobin phòng trừ bệnh đạo ôn trên lúa ST25."},
        {"unit_id": "u:1:0002", "page_id": 1, "clean_text": long_text},
    ]

    engine = UnifiedRetrievalEngine(
        entities=entities,
        relationships=relationships,
        facts=facts,
        text_units=text_units,
        communities=[],
    )
    res = engine.ask("thuốc hoạt chất nào trị bệnh đạo ôn trên lúa ST25", top_k=10)
    assert res["refused"] is False
    # F-69: No 1,800-char truncation cap!
    assert len(res["composed_context"]) > 1800
    # 3-hop inheritance: species pest + HuongDanDacTri must be retained
    assert "Azoxystrobin" in res["answer"]
    assert res["primary_entity_key"] == "variety:lua:st25"
    # UI Graph focus check (Primary Hub = 100%, Spurious Edge = 0%)
    graph_nodes = {n["key"] for n in res["graph"]["nodes"]}
    assert "variety:lua:st25" in graph_nodes
    assert all(e["src"] in graph_nodes and e["dst"] in graph_nodes for e in res["graph"]["edges"])

    # Dual OOD guard on unaccented query
    ood = engine.ask("ky thuat trong ca phe arabica o tay nguyen", top_k=8)
    assert ood["refused"] is True


def test_option_b_short_summary_polisher_and_fidelity_lock(tmp_path: Path) -> None:
    from wikicrop_kg.local_ai.gguf_runner import detect_model_family
    from wikicrop_kg.local_ai.rewriter import SYSTEM_POLISH_SHORT_SUMMARY, ShortSummaryPolisher

    assert "POLISH_SHORT_SUMMARY" in SYSTEM_POLISH_SHORT_SUMMARY

    class _GoodSLM:
        def is_available(self) -> bool:
            return True

        def generate(self, system_prompt: str, user_prompt: str, **_kw) -> tuple[str, float]:
            return "Lúa ST25 cho năng suất 7-8 tấn/ha, không nhiễm bệnh bạc lá.", 120.0

    class _BadNumberSLM:
        def is_available(self) -> bool:
            return True

        def generate(self, system_prompt: str, user_prompt: str, **_kw) -> tuple[str, float]:
            return "Lúa ST25 cho năng suất 9-10 tấn/ha, kháng bệnh bạc lá.", 120.0

    bullets = ["Lúa ST25 có năng suất 7-8 tấn/ha", "không nhiễm bệnh bạc lá"]
    banned = ["Cảnh báo pháp lý: Paraquat đã bị cấm sử dụng tại Việt Nam."]

    good_res = ShortSummaryPolisher(_GoodSLM()).polish(
        "Năng suất ST25?",
        bullets,
        banned_warnings=banned,
    )
    assert good_res.used_slm is True
    assert good_res.accepted is True
    assert "7-8 tấn/ha" in good_res.text
    assert "Paraquat" in good_res.text

    bad_res = ShortSummaryPolisher(_BadNumberSLM()).polish(
        "Năng suất ST25?",
        bullets,
        banned_warnings=banned,
    )
    assert bad_res.accepted is False
    assert "7-8 tấn/ha" in bad_res.text
    assert "9-10" not in bad_res.text
    assert "Paraquat" in bad_res.text

    # detect_model_family via manifest_sha256.json when renamed to wikicrop_slm_active.gguf
    fake_gguf = tmp_path / "wikicrop_slm_active.gguf"
    payload = b"GGUF" + b"test-v60-model"
    fake_gguf.write_bytes(payload)
    import hashlib

    sha = hashlib.sha256(payload).hexdigest()
    (tmp_path / "manifest_sha256.json").write_text(
        json.dumps(
            {
                "models": {
                    "qwen3-1.7b-nothink-v60": {
                        "path": str(fake_gguf),
                        "sha256": sha,
                        "size_bytes": len(payload),
                        "family": "qwen3",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    assert detect_model_family(fake_gguf) == "qwen3"


def test_unified_retrieval_engine_v60_schema_and_from_index_dir(tmp_path: Path) -> None:
    from wikicrop_kg.retrieval.engine import UnifiedRetrievalEngine

    idx = tmp_path / "idx_v60"
    idx.mkdir()

    def _dump(name: str, rows: list[dict]) -> None:
        (idx / name).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )

    _dump(
        "entities.jsonl",
        [
            {"entity_key": "caytrong:buoi", "sub_label": "CayTrong", "ten": "Bưởi", "aliases": []},
            {"entity_key": "saubenh:con_trung", "sub_label": "SauBenh", "ten": "Côn trùng", "aliases": []},
            {"entity_key": "sanphamvattu:regent", "sub_label": "SanPhamVatTu", "ten": "Regent", "aliases": []},
        ],
    )
    _dump(
        "relationships.jsonl",
        [
            {"rel_type": "BI_HAI_BOI", "src_key": "caytrong:buoi", "dst_key": "saubenh:con_trung", "quote": "gây hại bộ rễ bưởi"},
        ],
    )
    _dump(
        "facts.jsonl",
        [
            {
                "fact_id": "obs:1",
                "fact_type": "QuanSatTinhTrang",
                "subject_key": "caytrong:buoi",
                "subject_name": "Bưởi",
                "trait_name": "Màu sắc quả",
                "raw_value": "xanh lục nhạt đến vàng",
                "unit_raw": "",
                "qualifier_context": "khi chín",
                "regulatory_status": "standard",
                "evidence": [{"unit_id": "u:2:0001", "quote": "màu xanh lục nhạt cho tới vàng khi chín"}],
            },
            {
                "fact_id": "pg:1",
                "fact_type": "HuongDanDacTri",
                "subject_key": "caytrong:buoi",
                "subject_name": "Bưởi",
                "target_pest_keys": ["saubenh:con_trung"],
                "product_keys": ["sanphamvattu:regent"],
                "active_ingredient_keys": [],
                "materials": ["Regent"],
                "summary": "liều lượng theo khuyến cáo",
                "dosage_text": "liều lượng theo khuyến cáo",
                "timing_text": "khi trồng",
                "regulatory_status": "banned_or_withdrawn_vn",
                "banned_materials": ["Fipronil (Regent)"],
                "evidence": [{"unit_id": "u:4:0002", "quote": "dùng thuốc Regent trị côn trùng"}],
            },
        ],
    )
    _dump(
        "text_units.jsonl",
        [
            {"unit_id": "u:2:0001", "page_id": 2, "clean_text": "Quả bưởi màu xanh lục nhạt cho tới vàng khi chín."},
            {"unit_id": "u:4:0002", "page_id": 4, "clean_text": "Dùng thuốc Regent xử lý côn trùng bộ rễ bưởi."},
        ],
    )
    _dump("communities.jsonl", [])

    engine = UnifiedRetrievalEngine.from_index_dir(idx)
    res_color = engine.ask("màu sắc quả bưởi khi chín", top_k=5)
    assert res_color["refused"] is False
    assert "Màu sắc quả: xanh lục nhạt đến vàng" in res_color["composed_context"]

    res_pest = engine.ask("thuốc trị côn trùng hại bưởi", top_k=5)
    assert res_pest["refused"] is False
    assert "Regent" in res_pest["answer"]
    assert "Fipronil (Regent)" in " ".join(res_pest["banned_warnings"])
    assert any("cấm" in w.lower() for w in res_pest["banned_warnings"])
    assert "liều lượng theo khuyến cáo" in res_pest["answer"]
    assert "Côn trùng" in res_pest["answer"]


def test_unified_retrieval_engine_ood_and_hub_regressions() -> None:
    from wikicrop_kg.retrieval.engine import UnifiedRetrievalEngine

    entities = [
        {"entity_key": "caytrong:lua", "sub_label": "CayTrong", "ten": "Lúa", "aliases": ["lúa nước"]},
        {"entity_key": "giongcay:lua_st25", "sub_label": "GiongCay", "ten": "Lúa ST25", "aliases": ["ST25"]},
        {"entity_key": "saubenh:sau_benh_hai", "sub_label": "SauBenh", "ten": "sâu bệnh hại", "aliases": []},
        {"entity_key": "giongcay:106", "sub_label": "GiongCay", "ten": "106", "aliases": []},
    ]
    relationships = [
        {"rel_type": "BAO_GOM", "src_key": "caytrong:lua", "dst_key": "giongcay:lua_st25", "quote": "Lúa gồm giống ST25"},
    ]
    text_units = [
        {"unit_id": "u:10:0001", "page_id": 10, "clean_text": "Thời vụ gieo trồng lúa vào vụ Đông Xuân và Hè Thu, năng suất ST25 đạt 7-8 tấn/ha."},
    ]
    from wikicrop_kg.local_ai.premise_verifier import PremiseCheckResult

    class _StubVer:
        def is_available(self) -> bool:
            return True

        def verify(self, query: str, *, plant_profile: str = "không xác định") -> PremiseCheckResult:
            bad = "tạo tán" in query.lower() and "st25" in query.lower()
            return PremiseCheckResult(bad, "FALSE_PREMISE" if bad else "VALID", "stub" if bad else "", used_slm=True)

    engine = UnifiedRetrievalEngine(
        entities=entities,
        relationships=relationships,
        facts=[],
        text_units=text_units,
        communities=[],
        use_dense=False,
        premise_verifier=_StubVer(),
    )

    # (a) Accented prose with 'trong' / 'cây lúa' must NOT be falsely refused
    ok = engine.ask("Ở mục thời vụ gieo trồng của hướng dẫn kỹ thuật cây lúa, người trồng cần thực hiện định mức hay thời điểm nào?")
    assert ok["refused"] is False
    assert ok["primary_entity_key"] == "caytrong:lua"

    # (b) Zero-hit code & morphological false premise must be refused
    ood_code = engine.ask("Giống Cao su RRIV 106 cho sản lượng mủ khô bao nhiêu tấn/ha?")
    assert ood_code["refused"] is True
    fp_woody = engine.ask("Kỹ thuật tỉa cành tạo tán hình mâm xôi cho cây Lúa ST25 ở năm thứ hai là gì?")
    assert fp_woody["refused"] is True

    # (c) Generic 'sâu bệnh hại' must NOT hijack primary hub from 'Lúa'
    hub = engine.ask("lúa có những sâu bệnh hại chính nào?")
    assert hub["refused"] is False
    assert hub["primary_entity_key"] == "caytrong:lua"

    # (d) Accented prose phrases like 'chiều cao cây và hàm lượng' or 'cây trồng gốc khuyến cáo' must NOT false-refuse
    ok_st25 = engine.ask('Tài liệu kỹ thuật ghi nhận giá trị định lượng cho chiều cao cây và hàm lượng gạo nguyên ở "Lúa ST25" như thế nào?')
    assert ok_st25["refused"] is False
    ok_prose = engine.ask('Giống "Lúa ST25" có sâu bệnh nào và hướng dẫn kỹ thuật của cây trồng gốc khuyến cáo thuốc gì?')
    assert ok_prose["refused"] is False

    # (e) Contiguous 0-hit named crop must be refused cleanly
    ood_contig = engine.ask("Cây Hoa hồi Lạng Sơn bắt đầu cho quả ở năm thứ mấy?")
    assert ood_contig["refused"] is True


def test_primary_entity_page_anchoring_and_accent_guard() -> None:
    from wikicrop_kg.retrieval.engine import UnifiedRetrievalEngine

    entities = [
        {"entity_key": "caytrong:lua", "sub_label": "CayTrong", "ten": "Lúa", "aliases": []},
        {"entity_key": "caytrong:me", "sub_label": "CayTrong", "ten": "Mè", "aliases": []},
        {"entity_key": "caytrong:dua", "sub_label": "CayTrong", "ten": "Dừa", "aliases": []},
        {"entity_key": "caytrong:dua_hau", "sub_label": "CayTrong", "ten": "Dưa hấu", "aliases": []},
    ]
    facts = [
        {
            "fact_id": "obs:lua:1",
            "fact_type": "QuanSatTinhTrang",
            "page_id": 62,
            "subject_key": "caytrong:lua",
            "subject_name": "Lúa",
            "trait_name": "Nguồn gốc",
            "raw_value": "Châu Á",
            "unit_id": "u:62:0000",
        },
    ]
    text_units = [
        {"unit_id": "u:62:0000", "page_id": 62, "clean_text": "Loài cây lương thực chủ lực ở Việt Nam."},
        {"unit_id": "u:62:0001", "page_id": 62, "clean_text": "Xuất xứ từ vùng Đông Nam Á và Nam Á nhiệt đới."},
        {"unit_id": "u:99:0001", "page_id": 99, "clean_text": "Mô tả vùng địa danh và nguồn gốc xuất xứ tổng quát của mè."},
    ]
    engine = UnifiedRetrievalEngine(
        entities=entities,
        relationships=[],
        facts=facts,
        text_units=text_units,
        communities=[],
        use_dense=False,
    )
    res = engine.ask('Tài liệu mô tả xuất xứ của "Lúa" nhắc đến những vùng hoặc địa danh nào?', top_k=2)
    assert res["refused"] is False
    linked_keys = {e["entity_key"] for e in res["linked_entities"]}
    assert "caytrong:lua" in linked_keys
    assert "caytrong:me" not in linked_keys
    ret_uids = [u["unit_id"] for u in res["source_excerpts"]]
    assert "u:62:0001" in ret_uids


def test_v61_telex_norm_anti_repetition_and_calibrated_ood() -> None:
    from wikicrop_kg.local_ai.rewriter import _polish_vn_punctuation_and_connectors
    from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input
    from wikicrop_kg.retrieval.engine import UnifiedRetrievalEngine

    # 1. Deterministic Vietnamese Telex + domain-lexicon diacritic restoration
    lex = {"benh dao on": "bệnh đạo ôn", "buoi da xanh": "bưởi da xanh"}
    telex_out = normalize_vietnamese_input("beenhj ddao oon treen luua OM5451 phung thuoc gi", lex)
    assert "bệnh" in telex_out.lower()
    assert "đạo ôn" in telex_out.lower()
    assert "OM5451" in telex_out
    assert "lúa" in telex_out.lower()

    cam_out = normalize_vietnamese_input("hoat chat paraquat co bi cam o viet nam khong", lex)
    assert "hoạt chất" in cam_out.lower()
    assert "có bị cấm" in cam_out.lower()
    assert "paraquat" in cam_out.lower()

    # Keep codes & scientific Latin names intact
    sci_out = normalize_vietnamese_input("Azoxystrobin 50EC VND95-20 Citrus maxima Rutaceae", lex)
    assert "Azoxystrobin" in sci_out
    assert "50EC" in sci_out
    assert "VND95-20" in sci_out
    assert "Citrus maxima" in sci_out

    # 2. Anti-repetition & Vietnamese connector capitalization polish
    raw_pol = "Lúa ST25 năng suất 7-8 tấn/ha. Ngoài ra, Liều lượng theo khuyến cáo. Ngoài ra, Chịu mặn 4‰."
    clean_pol = _polish_vn_punctuation_and_connectors(raw_pol, required_entities=["ST25"])
    assert "Ngoài ra, liều lượng" in clean_pol
    assert clean_pol.count("Ngoài ra,") == 1
    assert "7-8 tấn/ha" in clean_pol
    assert "4‰" in clean_pol

    # 3. Calibrated OOD: block "ra sao" -> "sao", block non-prefixed OOD crops & unknown capitalized epithets
    entities = [
        {"entity_key": "caytrong:sao", "sub_label": "CayTrong", "ten": "sao", "aliases": []},
        {"entity_key": "caytrong:tao", "sub_label": "CayTrong", "ten": "Táo", "aliases": []},
        {"entity_key": "caytrong:sup_lo", "sub_label": "CayTrong", "ten": "Súp lơ", "aliases": []},
        {"entity_key": "caytrong:lan", "sub_label": "CayTrong", "ten": "Lan", "aliases": []},
        {"entity_key": "tinhtrang:mat_do_trong", "sub_label": "TinhTrang", "ten": "Mật độ trồng", "aliases": []},
    ]
    units = [
        {"unit_id": "u:1:0000", "page_id": 1, "clean_text": "Táo tây chịu khí hậu ôn đới. Súp lơ xanh trồng vụ đông."},
    ]
    eng = UnifiedRetrievalEngine(entities=entities, relationships=[], facts=[], text_units=units, communities=[], use_dense=False)
    for ood_q in [
        "Khoảng cách trồng và độ pH đất lý tưởng cho ruộng Măng tây xanh đạt năng suất cao là bao nhiêu?",
        "Thời điểm cắt cành tạo tán cho vườn Nho Ninh Thuận vào hai vụ chính diễn ra ra sao?",
        "Cây Táo mèo Sơn La chịu lạnh ở ngưỡng nào và kỹ thuật đốn tỉa sau thu hoạch ra sao?",
        "Giống Súp lơ trắng Baby cần bón bo liều lượng bao nhiêu để tránh thối ruột hoa?",
        "Hoa lan hồ điệp cần chênh lệch nhiệt độ ngày đêm bao nhiêu °C để phân hóa ngồng hoa?",
    ]:
        r = eng.ask(ood_q, top_k=5)
        assert r["refused"] is True, f"Should refuse OOD: {ood_q} -> linked={r.get('linked_entities')}"


def test_v62_paraquat_direct_hub_priority_ood_and_title_anchoring() -> None:
    from wikicrop_kg.retrieval.engine import UnifiedRetrievalEngine

    entities = [
        {"entity_key": "caytrong:lua", "sub_label": "CayTrong", "ten": "Lúa", "aliases": []},
        {"entity_key": "caytrong:buoi", "sub_label": "CayTrong", "ten": "Bưởi", "aliases": []},
        {"entity_key": "giongcay:buoi_da_xanh", "sub_label": "GiongCay", "ten": "Bưởi da xanh", "aliases": []},
        {"entity_key": "caytrong:sau_rieng", "sub_label": "CayTrong", "ten": "Sầu riêng", "aliases": []},
        {"entity_key": "caytrong:san", "sub_label": "CayTrong", "ten": "Sắn", "aliases": []},
        {"entity_key": "giongcay:san_km94", "sub_label": "GiongCay", "ten": "Sắn KM94", "aliases": ["KM94"]},
        {"entity_key": "giongcay:ngo_hq2000", "sub_label": "GiongCay", "ten": "Giống ngô lai HQ2000", "aliases": ["HQ2000"]},
        {"entity_key": "saubenh:benh_dao_on", "sub_label": "SauBenh", "ten": "Bệnh đạo ôn", "aliases": []},
        {"entity_key": "saubenh:benh_nut_than", "sub_label": "SauBenh", "ten": "bệnh nứt thân", "aliases": []},
        {"entity_key": "diadanh:viet_nam", "sub_label": "DiaDanh", "ten": "Việt Nam", "aliases": []},
    ]
    facts = [
        {
            "fact_id": "pg:paraquat",
            "fact_type": "HuongDanDacTri",
            "page_id": 80,
            "subject_key": "caytrong:lua",
            "subject_name": "Lúa",
            "materials": ["Gramoxone 20 SL"],
            "banned_materials": ["Paraquat (Gramoxone)"],
            "regulatory_status": "banned_or_withdrawn_vn",
            "summary": "Gramoxone 20 SL (Paraquat) trừ cỏ dại.",
            "evidence": [{"unit_id": "u:80:0001", "quote": "Gramoxone 20 SL"}],
        },
        {
            "fact_id": "obs:buoi",
            "fact_type": "QuanSatTinhTrang",
            "page_id": 2,
            "subject_key": "giongcay:buoi_da_xanh",
            "subject_name": "Bưởi da xanh",
            "trait_name": "Ghi chú",
            "raw_value": "tham khảo",
            "evidence": [{"unit_id": "u:2:0000", "quote": "tham khảo"}],
        },
        {
            "fact_id": "obs:unrelated",
            "fact_type": "QuanSatTinhTrang",
            "page_id": 99,
            "subject_key": "caytrong:buoi",
            "subject_name": "Bưởi",
            "trait_name": "Phổ biến",
            "raw_value": "phổ biến tại Việt Nam",
            "evidence": [{"unit_id": "u:99:0001", "quote": "phổ biến tại Việt Nam"}],
        },
    ]
    text_units = [
        {"unit_id": "u:2:0000", "page_id": 2, "heading_path": "Bưởi", "clean_text": "Cây bưởi có nhiều giống như Bưởi da xanh."},
        {"unit_id": "u:5:0000", "page_id": 5, "heading_path": "Bưởi da xanh > Phân loại", "clean_text": "Bưởi da xanh thuộc họ Rutaceae, loài Citrus maxima."},
        {"unit_id": "u:80:0001", "page_id": 80, "heading_path": "Thuốc cỏ", "clean_text": "Gramoxone 20 SL chứa Paraquat."},
        {"unit_id": "u:99:0001", "page_id": 99, "heading_path": "Tổng quan", "clean_text": "Bưởi phổ biến tại Việt Nam."},
        {"unit_id": "u:234:0002", "page_id": 234, "heading_path": "Giống ngô lai HQ2000", "clean_text": "HQ2000 do Viện Nghiên cứu Ngô phát triển."},
    ]
    from wikicrop_kg.local_ai.premise_verifier import PremiseCheckResult

    class _StubVerV62:
        def is_available(self) -> bool:
            return True

        def verify(self, query: str, *, plant_profile: str = "không xác định") -> PremiseCheckResult:
            bad = "trái non" in query.lower() and "sắn" in query.lower()
            return PremiseCheckResult(bad, "FALSE_PREMISE" if bad else "VALID", "stub" if bad else "", used_slm=True)

    eng = UnifiedRetrievalEngine(
        entities=entities,
        relationships=[],
        facts=facts,
        text_units=text_units,
        communities=[],
        use_dense=False,
        premise_verifier=_StubVerV62(),
    )

    # 1. Direct Paraquat query pins banned fact & warning instead of unrelated Việt Nam fact
    pq = eng.ask("Hoạt chất Paraquat có bị cấm ở Việt Nam không?", top_k=5)
    assert pq["refused"] is False
    assert any("Paraquat" in w for w in pq["banned_warnings"])
    assert pq["facts"][0]["fact_id"] == "pg:paraquat"

    # 2. Host crop beats pest for primary_entity_key
    r1 = eng.ask("thuốc hoạt chất nào phòng trừ bệnh đạo ôn trên lúa", top_k=5)
    assert r1["primary_entity_key"] == "caytrong:lua"
    r2 = eng.ask("sầu riêng bị bệnh nứt thân xì mủ xử lý ra sao", top_k=5)
    assert r2["primary_entity_key"] == "caytrong:sau_rieng"

    # 3. Exact title-page anchoring beats parent mention page
    bx = eng.ask('Trong hệ thống phân loại, "Bưởi da xanh" được xếp vào bộ và họ nào, cùng tên loài ra sao?', top_k=2)
    assert any(ex["unit_id"] == "u:5:0000" for ex in bx["source_excerpts"])

    # 4. Zero-FRR on confirmed code HQ2000 & TRR on KM140 + accented OOD + root_tuber fruit thinning FP
    hq = eng.ask('Theo hồ sơ lai tạo, "Giống ngô HQ2000" do đơn vị nào phát triển?', top_k=3)
    assert hq["refused"] is False
    assert eng.ask("Giống Sắn KM140 đạt hàm lượng tinh bột bao nhiêu %?", top_k=3)["refused"] is True
    assert eng.ask("Giống Thanh long ruột đỏ Long Định 1 cần chong đèn bao nhiêu đêm?", top_k=3)["refused"] is True
    assert eng.ask("Tỉ lệ bao nhiêu trái non cần tỉa bỏ cho giống Sắn KM94 trong mỗi vụ?", top_k=3)["refused"] is True


def test_v64_ood_homograph_guard_active_hub_global_5hop_and_local_ai_speed() -> None:
    import json as _json

    from wikicrop_kg.local_ai.planner import LocalQueryPlanner, _restore_dropped_accents
    from wikicrop_kg.local_ai.rewriter import ShortSummaryPolisher
    from wikicrop_kg.retrieval.engine import UnifiedRetrievalEngine

    # 1. Retrieval: accented multi-word homograph guard, 'nguồn gốc' mask, 3 OOD fixes, active hub, 5-hop global
    entities = [
        {"entity_key": "caytrong:bac_ha", "sub_label": "CayTrong", "ten": "Bạc hà", "aliases": []},
        {"entity_key": "giongcay:hung_lui", "sub_label": "GiongCay", "ten": "Húng lủi", "aliases": ["Bạc hà"]},
        {"entity_key": "giongcay:man_tam_hoa", "sub_label": "GiongCay", "ten": "Mận Tam Hoa", "aliases": []},
        {"entity_key": "bophancay:goc", "sub_label": "BoPhanCay", "ten": "gốc", "aliases": []},
        {"entity_key": "giaidoansinhtruong:ra_hoa", "sub_label": "GiaiDoanSinhTruong", "ten": "Giai đoạn ra hoa", "aliases": ["ra hoa"]},
        {"entity_key": "hoatchat:fipronil", "sub_label": "HoatChatDuongChat", "ten": "Fipronil", "aliases": []},
        {"entity_key": "hoatchat:paraquat", "sub_label": "HoatChatDuongChat", "ten": "Paraquat", "aliases": []},
        {"entity_key": "saubenh:co_dai", "sub_label": "SauBenh", "ten": "cỏ dại", "aliases": []},
        {"entity_key": "taxon:poaceae", "sub_label": "PhanLoaiSinhHoc", "ten": "Poaceae", "aliases": []},
        {"entity_key": "taxon:oryza", "sub_label": "PhanLoaiSinhHoc", "ten": "Oryza", "aliases": []},
        {"entity_key": "taxon:oryza_sativa", "sub_label": "PhanLoaiSinhHoc", "ten": "Oryza sativa", "aliases": []},
        {"entity_key": "caytrong:ngo", "sub_label": "CayTrong", "ten": "Ngô", "aliases": ["bắp"]},
        {"entity_key": "caytrong:lua", "sub_label": "CayTrong", "ten": "Lúa", "aliases": []},
        {"entity_key": "giongcay:lua_st25", "sub_label": "GiongCay", "ten": "Lúa ST25", "aliases": ["ST25"]},
    ]
    rels = [
        {"rel_type": "THUOC_PHAN_LOAI", "src_key": "taxon:oryza", "dst_key": "taxon:poaceae", "quote": "Oryza thuộc Poaceae", "unit_id": "u:10:0000"},
        {"rel_type": "THUOC_PHAN_LOAI", "src_key": "taxon:oryza_sativa", "dst_key": "taxon:oryza", "quote": "Oryza sativa thuộc Oryza", "unit_id": "u:10:0000"},
        {"rel_type": "THUOC_PHAN_LOAI", "src_key": "caytrong:lua", "dst_key": "taxon:oryza_sativa", "quote": "Lúa thuộc Oryza sativa", "unit_id": "u:10:0000"},
        {"rel_type": "BAO_GOM", "src_key": "caytrong:lua", "dst_key": "giongcay:lua_st25", "quote": "Lúa gồm ST25", "unit_id": "u:11:0000"},
    ]
    units = [
        {"unit_id": "u:10:0000", "page_id": 10, "heading_path": "Lúa", "clean_text": "Lúa (Oryza sativa) thuộc họ Poaceae."},
        {"unit_id": "u:11:0000", "page_id": 11, "heading_path": "Lúa ST25", "clean_text": "Lúa ST25 đạt năng suất 7,5 tấn/ha."},
        {"unit_id": "u:20:0000", "page_id": 20, "heading_path": "Ngô (bắp)", "clean_text": "Ngô (Zea mays) là cây lương thực."},
        {"unit_id": "u:30:0000", "page_id": 30, "heading_path": "Mận Tam Hoa", "clean_text": "Mận Tam Hoa là giống cây ăn quả."},
    ]
    eng = UnifiedRetrievalEngine(entities=entities, relationships=rels, facts=[], text_units=units, communities=[], use_dense=False)

    # Accented homograph guard: 'Bắc Hà' must NOT link 'Bạc hà' or 'Húng lủi'
    linked_mth = {e["entity_key"] for e in eng.link_entities("Giống Mận tam hoa Bắc Hà thường ra hoa vào tháng mấy?")}
    assert "caytrong:bac_ha" not in linked_mth
    assert "giongcay:hung_lui" not in linked_mth
    assert "bophancay:goc" not in {e["entity_key"] for e in eng.link_entities("Giống Hồ tiêu Vĩnh Linh có nguồn gốc từ đâu?")}

    # All 3 previously missed true_ood queries now refused
    assert eng.ask("Giống Mận tam hoa Bắc Hà thường ra hoa vào tháng mấy và kỹ thuật tỉa quả non tiến hành ra sao?", top_k=5)["refused"] is True
    assert eng.ask("Giống Thanh long ruột đỏ Long Định 1 cần chong đèn bao nhiêu đêm để ra hoa nghịch vụ?", top_k=5)["refused"] is True
    assert eng.ask("Giống Hồ tiêu Vĩnh Linh có nguồn gốc từ địa phương nào và thích hợp với đất có độ pH bao nhiêu?", top_k=5)["refused"] is True

    # Pure active-ingredient queries anchor to the active ingredient
    assert eng.ask("hoạt chất Fipronil có trong thuốc nào và có bị cấm không", top_k=5)["primary_entity_key"] == "hoatchat:fipronil"
    assert eng.ask("dùng Paraquat phòng trừ cỏ dại như thế nào", top_k=5)["primary_entity_key"] == "hoatchat:paraquat"

    # Global 5-hop taxonomy reaches Lúa + Lúa ST25; relaxed quoted "ngô bắp" reaches Ngô (bắp)
    gl_poa = eng.ask('Tổng hợp các loài và giống thuộc họ thực vật "Poaceae": tên loài và chỉ tiêu?', top_k=5)
    assert "u:10:0000" in {u["unit_id"] for u in gl_poa["source_excerpts"]}
    gl_ngo = eng.ask('Tổng hợp bức tranh đa trang về cây "ngô bắp": các giống tiêu biểu?', top_k=5)
    assert "u:20:0000" in {u["unit_id"] for u in gl_ngo["source_excerpts"]}

    # 2. Local AI accent restoration, LRU caching & zero formulaic "Ngoài ra,"
    assert _restore_dropped_accents("Bệnh nứt thân xì mủ trên sầu riêng", "Bệnh nứt thân xi mủ trên sầu riêng") == "Bệnh nứt thân xì mủ trên sầu riêng"
    assert _restore_dropped_accents("Tổng quan các nhóm cây trồng chính trong WikiCrop-KG", "Tổng quan các nhóm cây trồng chính trong WikiCrop-KG") == "Tổng quan các nhóm cây trồng chính trong WikiCrop-KG"
    # Regression: 'rừng' before 'cây' & 'thuộc họ thực vật' must NOT bypass OOD gate
    assert eng.ask("Điều kiện độ cao và tán rừng thích hợp để phát triển cây Sâm Ngọc Linh là bao nhiêu mét?", top_k=5)["refused"] is True
    assert eng.ask("Cây Bạch đậu khấu thuộc họ thực vật nào và thích hợp với chế độ che bóng bao nhiêu phần trăm?", top_k=5)["refused"] is True

    class _CountingSLM:
        model_name = "mock"
        def __init__(self) -> None:
            self.calls = 0
        def is_available(self) -> bool:
            return True
        def status(self) -> dict:
            return {"available": True}
        def generate(self, system_prompt: str, user_prompt: str, **_kw: object) -> tuple[str | None, str, float]:
            self.calls += 1
            if "NORMALIZE_AND_ROUTE" in system_prompt:
                return _json.dumps({"normalized_query": "Bệnh nứt thân xi mủ trên sầu riêng xử lý sao?", "mode": "hybrid", "scope_tier": "balanced", "top_k": 12}, ensure_ascii=False), "ok", 5.0
            return "Lúa ST25 đạt năng suất 7-8 tấn/ha. Ngoài ra, giống này chịu mặn đến 4‰.", "ok", 5.0

    mock_b = _CountingSLM()
    planner = LocalQueryPlanner(mock_b)
    r1 = planner.plan("bệnh nứt thân xì mủ trên sầu rieg xử lí sao")
    r2 = planner.plan("bệnh nứt thân xì mủ trên sầu rieg xử lí sao")
    assert "xì mủ" in r1.normalized_query
    assert mock_b.calls == 1
    assert r2.normalized_query == r1.normalized_query

    pol = ShortSummaryPolisher(mock_b)
    p1 = pol.polish("Lúa ST25?", ["Lúa ST25 đạt năng suất 7-8 tấn/ha", "Giống này chịu mặn đến 4‰"])
    p2 = pol.polish("Lúa ST25?", ["Lúa ST25 đạt năng suất 7-8 tấn/ha", "Giống này chịu mặn đến 4‰"])
    assert p1.accepted is True
    assert "Ngoài ra," not in p1.text
    assert "7-8 tấn/ha" in p1.text and "4‰" in p1.text
    assert mock_b.calls == 2
    assert p2.text == p1.text


def test_v7_ppr_excludes_plantae_and_inferred_and_rrf_has_no_zero_score_floor() -> None:
    from wikicrop_kg.retrieval.engine import UnifiedRetrievalEngine
    from wikicrop_kg.retrieval.ppr import PersonalizedPageRankIndex

    # 1. PersonalizedPageRankIndex skips mega-hub taxon:plantae and inferred_page_context=True edges
    ppr = PersonalizedPageRankIndex(
        [
            {"src_key": "crop:lua", "dst_key": "taxon:plantae", "weight": 1.0, "rel_type": "THUOC_PHAN_LOAI"},
            {"src_key": "taxon:plantae", "dst_key": "crop:ca_phe", "weight": 1.0, "rel_type": "THUOC_PHAN_LOAI"},
            {"src_key": "crop:lua", "dst_key": "pest:dao_on", "weight": 1.0, "rel_type": "BI_HAI_BOI"},
            {"src_key": "crop:lua", "dst_key": "crop:dau", "weight": 1.0, "rel_type": "LIEN_QUAN_DEN", "inferred_page_context": True},
        ],
        degree_beta=0.25,
    )
    assert "taxon:plantae" not in ppr.node_to_idx
    scores = ppr.score({"crop:lua": 1.0, "taxon:plantae": 0.65})
    assert "taxon:plantae" not in scores
    assert scores.get("crop:ca_phe", 0.0) == 0.0
    assert scores.get("crop:dau", 0.0) == 0.0
    assert scores.get("pest:dao_on", 0.0) > 0.0

    # Intent edge masking amplifies remedy edges over taxonomy edges
    masked_scores = ppr.score(
        {"crop:lua": 1.0},
        intent_mask={"BI_HAI_BOI": 2.0, "THUOC_PHAN_LOAI": 0.0, "*": 0.5},
    )
    assert masked_scores.get("pest:dao_on", 0.0) > 0.0

    # 2. UnifiedRetrievalEngine excludes Main Page/quarantined/ref units from _corpus_norm_text & never returns zero-score RRF items
    entities = [
        {"entity_key": "crop:vu_sua", "sub_label": "CayTrong", "ten": "Vú sữa", "aliases": []},
        {"entity_key": "crop:lua", "sub_label": "CayTrong", "ten": "Lúa", "aliases": []},
        {"entity_key": "taxon:plantae", "sub_label": "PhanLoaiSinhHoc", "ten": "Plantae", "aliases": []},
        {"entity_key": "crop:dau", "sub_label": "CayTrong", "ten": "Dâu Hạ Châu", "aliases": []},
    ]
    relationships = [
        {"rel_type": "THUOC_PHAN_LOAI", "src_key": "crop:vu_sua", "dst_key": "taxon:plantae"},
        {"rel_type": "THUOC_PHAN_LOAI", "src_key": "crop:lua", "dst_key": "taxon:plantae"},
        {"rel_type": "LIEN_QUAN_DEN", "src_key": "crop:vu_sua", "dst_key": "crop:dau", "inferred_page_context": True},
    ]
    facts = [
        {
            "fact_id": "f:lua:1",
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "crop:lua",
            "summary": "Lúa ST25 cho năng suất 8 tấn/ha ở đồng bằng sông Cửu Long.",
            "evidence": [{"unit_id": "u:lua:1", "quote": "8 tấn/ha"}],
        },
        {
            "fact_id": "f:dau:1",
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "crop:dau",
            "summary": "Dâu Hạ Châu ngọt thanh, trồng nhiều tại Phong Điền.",
            "evidence": [{"unit_id": "u:dau:1", "quote": "Dâu Hạ Châu"}],
        },
    ]
    text_units = [
        {"unit_id": "u:mp:1", "page_id": 1, "page_type": "main_page", "page_title": "Main Page", "clean_text": "Danh sách gồm cây ngoại lai Sầu Riêng Thử Nghiệm."},
        {"unit_id": "u:q:1", "page_id": 2, "source_quarantined": True, "page_title": "Bị cách ly", "clean_text": "Đoạn bị cách ly không được phép xuất hiện."},
        {"unit_id": "u:ref:1", "page_id": 3, "is_reference_section": True, "page_title": "Tham khảo", "clean_text": "Tài liệu tham khảo ngoại lai."},
        {"unit_id": "u:excl:1", "page_id": 4, "exclude_from_retrieval": True, "page_title": "Loại trừ", "clean_text": "Đoạn bị loại trừ khỏi truy xuất."},
        {"unit_id": "u:lua:1", "page_id": 10, "page_type": "crop", "page_title": "Lúa", "clean_text": "Lúa ST25 cho năng suất cao."},
        {"unit_id": "u:dau:1", "page_id": 20, "page_type": "crop", "page_title": "Dâu Hạ Châu", "clean_text": "Dâu Hạ Châu ngọt thanh."},
    ]
    eng = UnifiedRetrievalEngine(
        entities=entities,
        relationships=relationships,
        facts=facts,
        text_units=text_units,
        communities=[],
        use_dense=False,
    )
    assert "taxon:plantae" not in eng._parents_by_key.get("crop:vu_sua", set())
    assert "crop:dau" not in eng._parents_by_key.get("crop:vu_sua", set())
    assert "sầu riêng thử nghiệm" not in eng._corpus_norm_text
    assert "đoạn bị cách ly" not in eng._corpus_norm_text
    assert "tham khảo ngoại lai" not in eng._corpus_norm_text
    assert "đoạn bị loại trừ" not in eng._corpus_norm_text

    res = eng.ask("cây vú sữa", top_k=8)
    assert res["facts"] == []
    assert res["source_excerpts"] == []
    assert res["response_status"] in {"stub_empty", "mention_only", "out_of_domain"}

