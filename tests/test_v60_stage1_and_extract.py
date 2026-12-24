"""Test-First (RED) cho Pha 1 WikiCrop-KG v6.0: Stage 1 sạch, Schema-First v6.0 và Prompt v6.0."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError


def test_stage1_v60_strips_raw_infobox_keys_and_preserves_unit_id_parity(tmp_path: Path) -> None:
    from wikicrop_kg.ingest.stage1_v60 import (
        build_stage1_v60_unit_text,
        clean_infobox_summary_v60,
        detect_true_ocr_zero_c,
        export_stage1_v60,
    )

    infobox = {
        "TenCayTrong": "Bưởi",
        "TenGiong": "ST25",
        "MaGiong": "ST25",
        "Hinh": "Buoi.png",
        "MoTaHinh": "Quả bưởi",
        "Gioi": "Plantae",
        "KhongPhanLoai1": "Angiospermae",
        "Bo": "Sapindales",
        "Ho": "Rutaceae",
        "Chi": "Citrus",
        "XuatXu": "Sóc Trăng",
    }
    raw_text = (
        "TenCayTrong: Bưởi\n"
        "TenGiong: ST25\n"
        "Hinh: Buoi.png\n"
        "MoTaHinh: Quả bưởi\n"
        "KhongPhanLoai1: Angiospermae\n"
        "Bo: Sapindales\n"
        "Ho: Rutaceae\n"
        "Chi: Citrus\n"
        "XuatXu: Sóc Trăng"
    )
    cleaned = clean_infobox_summary_v60(infobox, raw_text)
    for forbidden in ("TenCayTrong:", "TenGiong:", "MaGiong:", "Hinh:", "MoTaHinh:", "KhongPhanLoai1:", "Buoi.png"):
        assert forbidden not in cleaned
    assert "Sapindales" in cleaned
    assert "Rutaceae" in cleaned
    assert "Citrus" in cleaned
    assert "Sóc Trăng" in cleaned

    # OCR 0°C detection: true positives vs zero false positives on 20°C / 30°C
    assert detect_true_ocr_zero_c("Cây chết ở nhiệt độ 0°C") is True
    assert detect_true_ocr_zero_c("Bảo quản 0oC trong 2 ngày") is True
    assert detect_true_ocr_zero_c("Mức 0ºC hoặc 0 C") is True
    assert detect_true_ocr_zero_c("Lúa ST24 thích hợp 22-30°C") is False
    assert detect_true_ocr_zero_c("Ủ hạt ở nhiệt độ 28oC - 30oC") is False
    assert detect_true_ocr_zero_c("Nhiệt độ tối ưu 20°C") is False

    unit = {
        "unit_id": "u:2:0000",
        "page_id": 2,
        "order_index": 0,
        "chunk_kind": "infobox_summary",
        "heading_path": "Tổng quan",
        "clean_text": raw_text,
    }
    out_unit = build_stage1_v60_unit_text(unit, infobox=infobox)
    assert out_unit["unit_id"] == "u:2:0000"
    assert "TenGiong:" not in out_unit["clean_text"]
    assert out_unit["ocr_zero_c_flag"] is False
    assert len(out_unit["content_hash"]) == 64

    # Export parity test
    src_dir = tmp_path / "stage1"
    dst_dir = tmp_path / "stage1_v60"
    src_dir.mkdir()
    (src_dir / "pages.jsonl").write_text(
        json.dumps({"page_id": 2, "title": "Bưởi", "infobox": infobox}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (src_dir / "text_units.jsonl").write_text(
        json.dumps(unit, ensure_ascii=False) + "\n"
        + json.dumps(
            {
                "unit_id": "u:2:0001",
                "page_id": 2,
                "order_index": 1,
                "chunk_kind": "prose_section",
                "heading_path": "Khí hậu",
                "clean_text": "Nhiệt độ thích hợp 22-30°C, không chịu được 0°C.",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (src_dir / "extraction_blocks.jsonl").write_text(
        json.dumps(
            {
                "block_id": "blk:2:000",
                "page_id": 2,
                "page_title": "Bưởi",
                "context_card": {"page_title": "Bưởi"},
                "unit_ids": ["u:2:0000", "u:2:0001"],
                "chunks": [
                    {"chunk_id": "u:2:0000", "chunk_kind": "infobox_summary", "heading_path": "Tổng quan", "clean_text": raw_text},
                    {"chunk_id": "u:2:0001", "chunk_kind": "prose_section", "heading_path": "Khí hậu", "clean_text": "Nhiệt độ thích hợp 22-30°C, không chịu được 0°C."},
                ],
                "rendered_prompt_text": raw_text,
                "total_chars": len(raw_text),
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    summary = export_stage1_v60(src_dir, dst_dir)
    assert summary["unit_count"] == 2
    assert summary["ocr_zero_c_flagged"] == 1
    out_units = [json.loads(ln) for ln in (dst_dir / "text_units.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [u["unit_id"] for u in out_units] == ["u:2:0000", "u:2:0001"]
    assert "Hinh:" not in out_units[0]["clean_text"]
    assert out_units[1]["ocr_zero_c_flag"] is True
    assert (dst_dir / "unit_id_map.json").is_file()


def test_schemas_v60_trait_canonical_and_qualifiers() -> None:
    from wikicrop_kg.extract.schemas_v60 import ExtractedTraitObservationV60

    ev = [{"chunk_id": "u:1:0000", "quote": "Hàm lượng vitamin C trong quả chín đạt 45 mg/100g"}]
    obs = ExtractedTraitObservationV60(
        local_id="o1",
        subject_local_id="e1",
        attribute_canonical="Hàm lượng vitamin C",
        qualifier_part="quả",
        qualifier_context="trái chín",
        trait_category="biochemical_nutritional",
        raw_value="45",
        unit_raw="mg/100g",
        gia_tri_min=45.0,
        gia_tri_max=45.0,
        evidence=ev,
    )
    assert obs.attribute_canonical == "Hàm lượng vitamin C"
    assert obs.trait_name == "Hàm lượng vitamin C"
    assert obs.qualifier_part == "quả"

    # F-75: Valid 6-7 word Vietnamese agronomic trait MUST be ALLOWED (no hard <= 5-6 word cutoff!)
    valid_long = ExtractedTraitObservationV60(
        local_id="o_long_ok",
        subject_local_id="e1",
        attribute_canonical="Tỷ lệ gạo nguyên sau xay xát",
        trait_category="yield_quality",
        raw_value="65",
        unit_raw="%",
        gia_tri_min=65.0,
        gia_tri_max=65.0,
        evidence=[{"chunk_id": "u:1:0000", "quote": "Tỷ lệ gạo nguyên sau xay xát đạt 65%"}],
    )
    assert valid_long.attribute_canonical == "Tỷ lệ gạo nguyên sau xay xát"

    # Embedded unit/sample clause inside attribute_canonical must fail
    with pytest.raises(ValidationError):
        ExtractedTraitObservationV60(
            local_id="o2",
            subject_local_id="e1",
            attribute_canonical="Hàm lượng vitamin C trong 100g thịt quả tươi chín mùa hè",
            raw_value="45",
            unit_raw="mg/100g",
            gia_tri_min=45.0,
            gia_tri_max=45.0,
            evidence=ev,
        )

    with pytest.raises(ValidationError):
        ExtractedTraitObservationV60(
            local_id="o3",
            subject_local_id="e1",
            attribute_canonical="Vitamin C trong 100g",
            raw_value="45",
            unit_raw="mg/100g",
            gia_tri_min=45.0,
            gia_tri_max=45.0,
            evidence=ev,
        )

    with pytest.raises(ValidationError):
        ExtractedTraitObservationV60(
            local_id="o3b",
            subject_local_id="e1",
            attribute_canonical="Năng suất tấn/ha",
            raw_value="7",
            unit_raw="tấn/ha",
            gia_tri_min=7.0,
            gia_tri_max=7.0,
            evidence=ev,
        )

    # Long conditional clause / multi-item list inside attribute_canonical must fail
    with pytest.raises(ValidationError):
        ExtractedTraitObservationV60(
            local_id="o3c",
            subject_local_id="e1",
            attribute_canonical="nếu cây được trồng từ hạt vào mùa mưa thì phát triển nhanh",
            raw_value="nhanh",
            evidence=ev,
        )

    # min > max must fail
    with pytest.raises(ValidationError):
        ExtractedTraitObservationV60(
            local_id="o4",
            subject_local_id="e1",
            attribute_canonical="Năng suất",
            raw_value="8-6",
            unit_raw="tấn/ha",
            gia_tri_min=8.0,
            gia_tri_max=6.0,
            evidence=ev,
        )


def test_schemas_v60_blocks_dirty_aliases_and_preserves_cultivar_codes() -> None:
    from wikicrop_kg.extract.schemas_v60 import ExtractedEntityV60

    ev = [{"chunk_id": "u:1:0000", "quote": "Mè trắng"}]
    e1 = ExtractedEntityV60(
        local_id="e1",
        sub_label="GiongCay",
        ten="Mè trắng",
        aliases=["Trắng", "Mè trắng", "bố", "sù", "Giống mè trắng"],
        evidence=ev,
    )
    assert e1.aliases == ["Giống mè trắng"]

    e2 = ExtractedEntityV60(
        local_id="e2",
        sub_label="GiongCay",
        ten="Lúa ST25",
        aliases=["ST25", "Đ8", "V6", "OM5451", "IR64", "K84-200", "Lúa"],
        evidence=[{"chunk_id": "u:1:0000", "quote": "Lúa ST25"}],
    )
    for code in ("ST25", "Đ8", "V6", "OM5451", "IR64", "K84-200"):
        assert code in e2.aliases
    assert "Lúa" not in e2.aliases

    e3 = ExtractedEntityV60(
        local_id="e3",
        sub_label="CayTrong",
        ten="Khóm",
        aliases=["Thơm", "Dứa"],
        evidence=[{"chunk_id": "u:1:0000", "quote": "Khóm"}],
    )
    assert "Thơm" not in e3.aliases
    assert "Dứa" in e3.aliases


def test_schemas_v60_blocks_verb_and_ocr0c_in_dieukienmoitruong() -> None:
    from wikicrop_kg.extract.schemas_v60 import ExtractedEntityV60

    ev = [{"chunk_id": "u:1:0000", "quote": "đất phù sa"}]
    with pytest.raises(ValidationError):
        ExtractedEntityV60(
            local_id="d1",
            sub_label="DieuKienMoiTruong",
            ten="Nhiệt độ 0°C",
            evidence=ev,
        )

    with pytest.raises(ValidationError):
        ExtractedEntityV60(
            local_id="d2",
            sub_label="DieuKienMoiTruong",
            ten="tưới nước đầy đủ sau khi bón phân",
            evidence=ev,
        )

    ok = ExtractedEntityV60(
        local_id="d3",
        sub_label="DieuKienMoiTruong",
        ten="đất phù sa",
        evidence=ev,
    )
    assert ok.ten == "đất phù sa"


def test_prompts_v60_contract_and_version() -> None:
    from wikicrop_kg.extract.prompts_v60 import (
        KNOWLEDGE_PROMPT_VERSION_V60,
        SYSTEM_EXTRACT_V60,
    )

    assert KNOWLEDGE_PROMPT_VERSION_V60.startswith("wikicrop-v6.0")
    assert "attribute_canonical" in SYSTEM_EXTRACT_V60
    assert "qualifier_part" in SYSTEM_EXTRACT_V60
    assert "qualifier_context" in SYSTEM_EXTRACT_V60
    assert "0°C" in SYSTEM_EXTRACT_V60 or "0oC" in SYSTEM_EXTRACT_V60


def test_stage1_v60_fixes_6_infobox_tenloai_and_reanchors_3_copypaste_pages() -> None:
    from wikicrop_kg.ingest.stage1_v60 import (
        COPY_PASTE_PAGE_REANCHOR,
        FIXED_INFOBOX_TAXON_BY_PAGE_ID,
        detect_extended_ocr_temp,
        fix_known_source_anomalies_v60,
    )

    expected_fixes = {
        863: "Camelina sativa",
        864: "Sinapis alba",
        323: "Mentha × piperita",
        324: "Mentha spicata",
        374: "Artocarpus integer",
        391: "Vigna unguiculata",
    }
    for pid, species in expected_fixes.items():
        assert FIXED_INFOBOX_TAXON_BY_PAGE_ID[pid]["TenLoai"] == species
        unit = {
            "unit_id": f"u:{pid}:0000",
            "page_id": pid,
            "chunk_kind": "infobox_summary",
            "clean_text": "TenLoai: Brassica napus\nChi: Test",
        }
        fixed = fix_known_source_anomalies_v60(unit, infobox={"TenLoai": "Brassica napus", "Chi": "Test"})
        assert fixed["source_fixed_flag"] is True
        assert fixed["source_quarantined"] is False
        assert species in fixed["clean_text"]
        assert fixed["infobox_override"]["TenLoai"] == species

    # 351 Mận Tam Hoa disambiguation
    u351 = {
        "unit_id": "u:351:0000",
        "page_id": 351,
        "chunk_kind": "infobox_summary",
        "clean_text": "TenLoai: Syzygium samarangense\nHo: Myrtaceae",
    }
    f351 = fix_known_source_anomalies_v60(u351, infobox={"TenLoai": "Syzygium samarangense", "Ho": "Myrtaceae"})
    assert f351["source_fixed_flag"] is True
    assert f351["infobox_override"]["TenLoai"] == "Prunus salicina"
    assert f351["infobox_override"]["Ho"] == "Rosaceae"

    # 3 copy-pasted pages re-anchor to canonical page without polluting wrong title
    assert COPY_PASTE_PAGE_REANCHOR[245]["canonical_page_id"] == 244
    assert COPY_PASTE_PAGE_REANCHOR[331]["canonical_page_id"] == 330
    assert COPY_PASTE_PAGE_REANCHOR[382]["canonical_page_id"] == 380
    u245 = {
        "unit_id": "u:245:0001",
        "page_id": 245,
        "chunk_kind": "prose_section",
        "clean_text": "ROC27 là giống mía có nguồn gốc từ Đài Loan.",
    }
    f245 = fix_known_source_anomalies_v60(u245)
    assert f245["reanchor_to_page_id"] == 244
    assert f245["reanchor_to_title"] == "Mía ROC27"

    # Main Page u:1:0004 fix
    u_main = {
        "unit_id": "u:1:0004",
        "page_id": 1,
        "chunk_kind": "prose_section",
        "clean_text": "* Đậu đen (Vigna mungo)",
    }
    f_main = fix_known_source_anomalies_v60(u_main)
    assert "Vigna unguiculata" in f_main["clean_text"]

    # Extended OCR temp detection (true positives vs zero false positives)
    assert detect_extended_ocr_temp("Nhiệt độ sấy 260C") is True
    assert detect_extended_ocr_temp("Bảo quản 5-25oC") is True
    assert detect_extended_ocr_temp("Ngâm hạt 54oC trong 15 phút") is True
    assert detect_extended_ocr_temp("Rụng hoa trên 400 C") is True
    assert detect_extended_ocr_temp("Nhiệt độ 0°C") is True
    assert detect_extended_ocr_temp("Độ ngọt 180 đến 240 độ Brix") is True
    assert detect_extended_ocr_temp("Lúa thích hợp 22-30°C") is False
    assert detect_extended_ocr_temp("Nhiệt độ tối ưu 20°C") is False
    assert detect_extended_ocr_temp("Thu hoạch sau 12 tuần") is False
    assert detect_extended_ocr_temp("Độ ẩm đạt 80%") is False


def test_schemas_v60_f74_direction_polarity_and_f77_anaphora_guards() -> None:
    from wikicrop_kg.extract.schemas_v60 import (
        BlockExtractionV60,
        ExtractedDirectRelationV60,
        ExtractedEntityV60,
        validate_block_extraction_v60,
    )

    ev = [{"chunk_id": "u:10:0000", "quote": "Lúa ST25 bị đạo ôn gây hại nhưng không chứa cholesterol."}]
    # Auto-normalization of legacy symmetric/duplicate predicates
    r_conv1 = ExtractedDirectRelationV60(
        local_id="rc1", source_local_id="e_crop", rel_type="GAY_HAI_TREN", target_local_id="e_pest", evidence=ev
    )
    assert r_conv1.rel_type == "BI_HAI_BOI"
    r_conv2 = ExtractedDirectRelationV60(
        local_id="rc2", source_local_id="e_var", rel_type="TRUC_THUOC", target_local_id="e_crop", evidence=ev
    )
    assert r_conv2.rel_type == "BAO_GOM"
    r_conv3 = ExtractedDirectRelationV60(
        local_id="rc3", source_local_id="e_crop", rel_type="NHIEM", target_local_id="e_pest", evidence=ev
    )
    assert r_conv3.rel_type == "BI_HAI_BOI"

    # F-77: Reject anaphora entity names
    with pytest.raises(ValidationError):
        ExtractedEntityV60(local_id="ea", sub_label="GiongCay", ten="giống này", evidence=ev)
    with pytest.raises(ValidationError):
        ExtractedEntityV60(local_id="eb", sub_label="CayTrong", ten="cây này", evidence=ev)

    block = {
        "block_id": "blk:10:000",
        "page_id": 10,
        "page_title": "Lúa ST25",
        "chunks": [
            {
                "chunk_id": "u:10:0000",
                "clean_text": (
                    "Không áp dụng trong vụ Đông gieo trên nền đất ướt. "
                    "Lúa nhiễm rầy nâu cấp 7. Chuối không chứa nhiều canxi. "
                    "Cây tiết chất ức chế nấm gây bệnh. Tránh phun thuốc Paraquat."
                ),
            }
        ],
    }
    extraction = BlockExtractionV60.model_validate(
        {
            "entities": [
                {"local_id": "e_crop", "sub_label": "CayTrong", "ten": "Lúa", "evidence": [{"chunk_id": "u:10:0000", "quote": "Lúa"}]},
                {"local_id": "e_pest", "sub_label": "SauBenh", "ten": "rầy nâu", "evidence": [{"chunk_id": "u:10:0000", "quote": "rầy nâu"}]},
                {"local_id": "e_prod", "sub_label": "SanPhamVatTu", "ten": "Azoxystrobin 25SC", "evidence": [{"chunk_id": "u:10:0000", "quote": "Lúa"}]},
                {"local_id": "e_act", "sub_label": "HoatChatDuongChat", "ten": "canxi", "evidence": [{"chunk_id": "u:10:0000", "quote": "canxi"}]},
                {"local_id": "e_env", "sub_label": "DieuKienMoiTruong", "ten": "vụ Đông đất ướt", "evidence": [{"chunk_id": "u:10:0000", "quote": "vụ Đông gieo trên nền đất ướt"}]},
                {"local_id": "e_part", "sub_label": "BoPhanCay", "ten": "Lá", "evidence": [{"chunk_id": "u:10:0000", "quote": "Lúa"}]},
                {"local_id": "e_tax_loai", "sub_label": "PhanLoaiSinhHoc", "ten": "Oryza sativa", "attributes": {"bac": "Loai"}, "evidence": [{"chunk_id": "u:10:0000", "quote": "Lúa"}]},
                {"local_id": "e_tax_ho", "sub_label": "PhanLoaiSinhHoc", "ten": "Poaceae", "attributes": {"bac": "Ho"}, "evidence": [{"chunk_id": "u:10:0000", "quote": "Lúa"}]},
            ],
            "trait_observations": [
                {
                    "local_id": "o_part",
                    "subject_local_id": "e_part",
                    "attribute_canonical": "Chiều dài",
                    "raw_value": "20",
                    "unit_raw": "cm",
                    "evidence": [{"chunk_id": "u:10:0000", "quote": "Lúa"}],
                }
            ],
            "pesticide_guidances": [],
            "cultivation_steps": [
                {
                    "local_id": "cs1",
                    "subject_local_id": "e_crop",
                    "phase": "cham_soc",
                    "summary": "Tránh phun thuốc Paraquat",
                    "input_names": ["Paraquat"],
                    "avoid_input_names": [],
                    "evidence": [{"chunk_id": "u:10:0000", "quote": "Tránh phun thuốc Paraquat."}],
                }
            ],
            "direct_relations": [
                # Cross-label reversed directions
                {"local_id": "r1", "source_local_id": "e_pest", "rel_type": "BI_HAI_BOI", "target_local_id": "e_crop", "evidence": [{"chunk_id": "u:10:0000", "quote": "Lúa nhiễm rầy nâu cấp 7."}]},
                {"local_id": "r2", "source_local_id": "e_act", "rel_type": "CHUA_HOAT_CHAT", "target_local_id": "e_prod", "evidence": [{"chunk_id": "u:10:0000", "quote": "Chuối không chứa nhiều canxi."}]},
                # Taxon rank inversion
                {"local_id": "r3", "source_local_id": "e_tax_loai", "rel_type": "BAO_GOM", "target_local_id": "e_tax_ho", "evidence": [{"chunk_id": "u:10:0000", "quote": "Lúa"}]},
                # Same-label self-loop
                {"local_id": "r4", "source_local_id": "e_crop", "rel_type": "CO_NGUON_GOC_TU", "target_local_id": "e_crop", "evidence": [{"chunk_id": "u:10:0000", "quote": "Lúa"}]},
                # Polarity inversions
                {"local_id": "r5", "source_local_id": "e_crop", "rel_type": "THICH_HOP_VOI", "target_local_id": "e_env", "evidence": [{"chunk_id": "u:10:0000", "quote": "Không áp dụng trong vụ Đông gieo trên nền đất ướt."}]},
                {"local_id": "r6", "source_local_id": "e_crop", "rel_type": "KHANG", "target_local_id": "e_pest", "evidence": [{"chunk_id": "u:10:0000", "quote": "Lúa nhiễm rầy nâu cấp 7."}]},
                {"local_id": "r7", "source_local_id": "e_crop", "rel_type": "CHUA_HOAT_CHAT", "target_local_id": "e_act", "evidence": [{"chunk_id": "u:10:0000", "quote": "Chuối không chứa nhiều canxi."}]},
                {"local_id": "r8", "source_local_id": "e_crop", "rel_type": "BI_HAI_BOI", "target_local_id": "e_pest", "evidence": [{"chunk_id": "u:10:0000", "quote": "Cây tiết chất ức chế nấm gây bệnh."}]},
            ],
            "coverage": [{"chunk_id": "u:10:0000", "status": "EXTRACTED"}],
            "unresolved": [],
        }
    )
    issues = validate_block_extraction_v60(extraction, block)
    codes = {i.code for i in issues}
    assert "REVERSED_EDGE_DIRECTION" in codes
    assert "TAXON_RANK_INVERSION" in codes
    assert "SELF_LOOP_RELATION" in codes
    assert "POLARITY_INVERSION" in codes
    assert "AVOIDED_MATERIAL_IN_INPUTS" in codes
    assert "GENERIC_PART_AS_TRAIT_SUBJECT" in codes


def test_v7_text_unit_exclusion_flags_redlinks_and_no_ref_fallback(tmp_path: Path) -> None:
    from wikicrop_kg.ingest.block_builder import build_stage1_artifacts
    from wikicrop_kg.ingest.sql_mcr_reader import RawWikiPage, WikiCorpus
    from wikicrop_kg.ingest.stage1_v60 import export_stage1_v60

    corpus = WikiCorpus(
        pages=[
            RawWikiPage(
                page_id=1,
                title_db="Main_Page",
                title="Main Page",
                is_redirect_flag=False,
                page_latest=1,
                wikitext="== Nhóm cây trồng ==\n* Vú sữa (Chrysophyllum cainito)\n* Đậu đen (Vigna mungo)",
                wiki_approval_status="approved_current",
                unresolved_redlinks=["Vú sữa"],
            ),
            RawWikiPage(
                page_id=50,
                title_db="Cay_tham_khao",
                title="Cây tham khảo",
                is_redirect_flag=False,
                page_latest=2,
                wikitext=(
                    "== Tài liệu tham khảo ==\n"
                    "Nguồn 1.\n"
                    "{| class=\"wikitable\"\n! STT !! Nguồn\n|-\n| 1 || Sách A\n|}\n"
                ),
                wiki_approval_status="pending",
                unresolved_redlinks=["Giống chưa có trang"],
            ),
        ],
        plantdb_map={},
        non_empty_categories={},
        stats={},
    )

    s1_dir = tmp_path / "stage1"
    out = build_stage1_artifacts(corpus, output_dir=s1_dir)

    main_units = [u for u in out.text_units if u.page_id == 1]
    assert main_units
    assert all(u.page_type == "main_page" for u in main_units)
    assert all(u.exclude_from_retrieval is True for u in main_units)

    ref_units = [u for u in out.text_units if u.page_id == 50]
    assert ref_units
    # Table inside _REF_HEADINGS must NOT emit table_row_batch
    assert all(u.chunk_kind != "table_row_batch" for u in ref_units)
    assert all(u.is_reference_section is True for u in ref_units)
    assert all(u.exclude_from_retrieval is True for u in ref_units)

    # No page_units[:1] fallback for reference-only page
    assert not any(b.page_id == 50 for b in out.extraction_blocks)

    # unresolved_redlinks preserved in base_context_card
    main_blk = next(b for b in out.extraction_blocks if b.page_id == 1)
    assert main_blk.context_card["unresolved_redlinks"] == ["Vú sữa"]

    # stage1_v60 propagation & u:1:0004 excluded
    s1_v60_dir = tmp_path / "stage1_v60"
    with (s1_dir / "text_units.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "unit_id": "u:1:0004",
                    "page_id": 1,
                    "order_index": 4,
                    "chunk_kind": "prose_section",
                    "heading_path": "Nhóm cây trồng",
                    "clean_text": "* Đậu đen (Vigna mungo)",
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    export_stage1_v60(s1_dir, s1_v60_dir)
    out_units = [
        json.loads(ln)
        for ln in (s1_v60_dir / "text_units.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    u10004 = next(u for u in out_units if u["unit_id"] == "u:1:0004")
    assert u10004["page_type"] == "main_page"
    assert u10004["exclude_from_retrieval"] is True
    assert "Vigna unguiculata" in u10004["clean_text"]
    u50 = [u for u in out_units if u["page_id"] == 50]
    assert u50 and all(u["is_reference_section"] is True and u["exclude_from_retrieval"] is True for u in u50)


def test_v7_shared_polarity_regexes_single_source_of_truth() -> None:
    from wikicrop_kg.extract import schemas_v60, validation

    assert schemas_v60._NEG_SUITABILITY_RE is validation.NEG_SUITABILITY_RE
    assert schemas_v60._CONTRAST_CLAUSE_RE is validation.CONTRAST_CLAUSE_RE
    assert schemas_v60._SUSCEPTIBLE_RE is validation.SUSCEPTIBLE_RE
    assert schemas_v60._RESISTANCE_POS_RE is validation.RESISTANCE_POS_RE
    assert schemas_v60._NEG_RESISTANCE_RE is validation.NEG_RESISTANCE_RE
    assert schemas_v60._NEG_CONTAINS_RE is validation.NEG_CONTAINS_RE
    assert schemas_v60._PEST_INHIBIT_RE is validation.PEST_INHIBIT_RE
    assert schemas_v60._AVOID_CUE_RE is validation.AVOID_CUE_RE


def test_v7_parallel_runner_propagates_exclusions_and_filters_passing_stubs() -> None:
    from wikicrop_kg.extract.parallel_runner import BlockExtractorV60

    class _StubTransport:
        def __init__(self, payload: str) -> None:
            self.payload = payload

        def extract_raw(self, **_kwargs: object) -> tuple[str, int, int, str]:
            return self.payload, 10, 10, "stub-model"

    ext_json = json.dumps(
        {
            "block_id": "blk:99:000",
            "page_id": 99,
            "entities": [
                {
                    "local_id": "e_stub",
                    "sub_label": "CayTrong",
                    "ten": "Vú sữa",
                    "evidence": [{"chunk_id": "u:99:0000", "quote": "Vú sữa"}],
                },
                {
                    "local_id": "e_var",
                    "sub_label": "GiongCay",
                    "ten": "Lúa ST25",
                    "evidence": [{"chunk_id": "u:99:0000", "quote": "Lúa ST25"}],
                },
            ],
            "trait_observations": [],
            "pesticide_guidances": [],
            "cultivation_steps": [],
            "direct_relations": [],
            "coverage": [{"chunk_id": "u:99:0000", "status": "EXTRACTED"}],
            "unresolved": [],
        },
        ensure_ascii=False,
    )
    extractor = BlockExtractorV60(transport=_StubTransport(ext_json))
    block = {
        "block_id": "blk:99:000",
        "page_id": 99,
        "page_title": "Danh sách giống lúa",
        "context_card": {"page_type": "variety_list", "entity_scope": "list"},
        "chunks": [
            {
                "chunk_id": "u:99:0000",
                "chunk_kind": "prose_section",
                "clean_text": "Lúa ST25 trồng gần vườn Vú sữa.",
            }
        ],
    }
    res, trace = extractor.extract_block(block, resume=False)
    assert trace["page_type"] == "variety_list"
    assert trace["exclude_from_retrieval"] is False
    assert trace["filtered_stub_entities"] == ["Vú sữa"]
    assert [e.ten for e in res.entities] == ["Lúa ST25"]

    ref_block = {
        "block_id": "blk:50:000",
        "page_id": 50,
        "page_title": "Ref",
        "context_card": {"page_type": "taxon_or_crop"},
        "chunks": [
            {
                "chunk_id": "u:50:0000",
                "chunk_kind": "reference_section",
                "is_reference_section": True,
                "clean_text": "Tài liệu tham khảo",
            }
        ],
    }
    _res_ref, trace_ref = extractor.extract_block(ref_block, resume=False)
    assert trace_ref["is_reference_section"] is True
    assert trace_ref["exclude_from_retrieval"] is True
    assert trace_ref["skipped_non_domain"] is True
