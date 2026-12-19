from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_kg_index import run_audit

from wikicrop_kg.canonicalize.curation_rules import load_curation_v56
from wikicrop_kg.canonicalize.edc_canonicalizer import normalize_concept_surface
from wikicrop_kg.canonicalize.trait_families import assign_trait_family
from wikicrop_kg.graph.community_builder import _OCR_0OC_RE, detect_graph_communities
from wikicrop_kg.graph.graphrag_query import _filter_quarantined_facts
from wikicrop_kg.graph.neo4j_loader import GraphBundle
from wikicrop_kg.graph.synthesizer import OfflineEvidenceSynthesizer
from wikicrop_kg.graph.v53_remediation import (
    extract_baseline_subject_name,
    is_negated_relation_quote,
    reclassify_v56_semantic_edge,
)
from wikicrop_kg.verify.pesticide_safety_gate import (
    BANNED_OR_WITHDRAWN_VN_BVTV,
    assess_pesticide_regulatory_status,
    check_pesticide_safety,
    detect_banned_bvtv_materials,
    is_non_material_phrase,
)
from wikicrop_kg.verify.physics_unit_gate import (
    has_ocr_degree_artifact,
    validate_observation_physics_and_units,
)
from wikicrop_kg.web.answer_formatter import format_web_answer
from wikicrop_kg.web.neo4j_explorer import format_fact_summary


def test_v56_curation_loader_present() -> None:
    cur = load_curation_v56()
    assert cur["version"] == "5.6"
    assert {245, 331, 382, 863, 864}.issubset(set(cur["quarantined_pages"]))
    assert cur.get("banned_bvtv_active_keys")


def test_v56_banned_bvtv_detected_visible_and_warned() -> None:
    assert "paraquat" in BANNED_OR_WITHDRAWN_VN_BVTV
    detected = detect_banned_bvtv_materials(
        ["phunGramoxone", "Carbendazim"],
        summary="Phun Gramoxone 20SL và Carbendazim 50WP",
        quote="Có thể dùng Carbendazim hoặc Gramoxone trừ cỏ.",
    )
    assert any("Paraquat" in x or "Gramoxone" in x for x in detected)
    assert any("Carbendazim" in x for x in detected)

    pest_row = {
        "fact_id": "pest:blk:80:004:pg6",
        "subject_key": "crop:ngo",
        "target_pests": ["Sâu đục thân"],
        "materials": ["Carbofuran", "Fipronil"],
        "summary": "Rải Furadan 3G hoặc Regent 800WG.",
        "quote": "Dùng Furadan 3G (Carbofuran) hoặc Regent (Fipronil).",
    }
    allow_specific, findings = check_pesticide_safety(pest_row)
    reg = assess_pesticide_regulatory_status(pest_row)
    assert allow_specific is True
    assert any(f.get("code") == "BANNED_OR_WITHDRAWN_VN_PESTICIDE" for f in findings)
    assert reg["regulatory_status"] == "banned_or_withdrawn_vn"
    assert reg["banned_materials"]
    assert not reg.get("source_quarantined", False)

    # Banned facts remain retrievable (NOT filtered out as quarantined)
    kept = _filter_quarantined_facts([pest_row | reg])
    assert len(kept) == 1
    assert kept[0]["regulatory_status"] == "banned_or_withdrawn_vn"


def test_v56_non_material_phrase_blocks_false_materials() -> None:
    for term in ("che mát quả", "tránh trời mưa", "phân khác ngoài đạm", "cà chua thối"):
        assert is_non_material_phrase(term) is True


def test_v56_banned_bvtv_warning_rendered_without_new_numbers() -> None:
    banned_fact = {
        "fact_id": "pest:blk:80:004:pg6",
        "fact_type": "HuongDanDacTri",
        "subject_name": "Ngô",
        "target_pests": ["Sâu đục thân"],
        "materials": ["Carbofuran"],
        "summary": "Dùng Carbofuran để xử lý sâu đục thân.",
        "quote": "Dùng Carbofuran để xử lý sâu đục thân.",
        "regulatory_status": "banned_or_withdrawn_vn",
        "banned_materials": ["Carbofuran"],
        "source_title": "Ngô",
        "page_id": 80,
    }
    summary_txt = format_fact_summary(banned_fact)
    assert "cấm" in summary_txt.lower()
    assert "carbofuran" in summary_txt.lower()

    synth = OfflineEvidenceSynthesizer()
    answer = synth.synthesize("Trị sâu đục thân trên ngô", [banned_fact])
    assert "cấm" in answer.lower()
    assert "việt nam" in answer.lower()
    # Warning text must not inject extra numbers like decree/year numbers outside the fact
    assert "2017" not in answer and "2019" not in answer and "2020" not in answer

    formatted = format_web_answer(
        "Trị sâu đục thân trên ngô",
        answer,
        facts=[banned_fact],
    )
    joined = json.dumps(formatted, ensure_ascii=False).lower()
    assert "cấm" in joined


def test_v56_ocr_degree_detection_preserves_raw_values_and_normalizes_oxides() -> None:
    for sample in ("260C", "5-25oC", "54OC", "54oC", "350C", "330C", "140C", "40C", "80c", "120c"):
        assert has_ocr_degree_artifact(sample) is True
        assert _OCR_0OC_RE.search(sample) is not None

    obs_temp = {
        "fact_id": "obs:blk:4:007:t3",
        "subject_key": "crop:lua",
        "trait_key": "nhiet_do_say",
        "trait_name": "Nhiệt độ",
        "raw_value": "160-200 °C",
        "gia_tri_min": 160.0,
        "gia_tri_max": 200.0,
        "canonical_unit": "°C",
        "quote": "Nhiệt độ thích hợp khoảng 160-200 °C.",
    }
    checked = validate_observation_physics_and_units(obs_temp, "°C")
    assert checked.get("ocr_temp_suspect") is True
    # Decision: NEVER divide raw value by 10
    assert checked["canonical_min"] == 160.0
    assert checked["canonical_max"] == 200.0

    obs_brix = {
        "fact_id": "obs:blk:87:000:obs_do_ngot_brix",
        "subject_key": "crop:dua_hau",
        "trait_key": "do_ngot",
        "trait_name": "Độ ngọt",
        "raw_value": "180-240 °Brix",
        "gia_tri_min": 180.0,
        "gia_tri_max": 240.0,
        "canonical_unit": "°Brix",
        "quote": "Độ ngọt đạt 180-240 °Brix.",
    }
    checked_brix = validate_observation_physics_and_units(obs_brix, "°Brix")
    assert checked_brix.get("ocr_temp_suspect") is True
    assert checked_brix["canonical_min"] == 180.0

    assert normalize_concept_surface("TinhTrang", "Hàm lượng P205 và K20") == "Hàm lượng P2O5 và K2O"
    assert normalize_concept_surface("HoatChatDuongChat", "P205") == "P2O5"


def test_v56_calendar_months_clock_hours_and_salinity_units() -> None:
    obs_month = {
        "fact_id": "obs:month:1",
        "subject_key": "crop:vai",
        "trait_key": "thoi_gian_thu_hoach",
        "trait_name": "Thời gian thu hoạch",
        "raw_value": "tháng 6-7",
        "canonical_unit": "ngày",
        "gia_tri_min": 182.0,
        "gia_tri_max": 213.0,
        "quote": "Thu hoạch vào tháng 6-7 dương lịch.",
    }
    res_month = validate_observation_physics_and_units(obs_month, "ngày")
    assert res_month["canonical_unit"] == "calendar_month"
    assert res_month["canonical_min"] == 6.0
    assert res_month["canonical_max"] == 7.0

    obs_sal = {
        "fact_id": "obs:blk:209:000:obs:1",
        "subject_key": "var:lua_om2517",
        "trait_key": "chiu_man",
        "trait_name": "Độ chịu mặn",
        "raw_value": "3-4%",
        "unit_raw": "%",
        "canonical_unit": "%",
        "gia_tri_min": 3.0,
        "gia_tri_max": 4.0,
        "quote": "Chịu phèn, mặn khá (3-4%).",
    }
    res_sal = validate_observation_physics_and_units(obs_sal, "%")
    assert res_sal["canonical_unit"] == "‰"

    assert assign_trait_family("nang_suat", "tấn/ha") != assign_trait_family("nang_suat", "%")


def test_v56_quarantine_community_exclusion() -> None:
    bundle = GraphBundle(schema_version="wikicrop-v5.6-graphrag")
    bundle.pages = [
        {"page_id": 1, "title": "Lúa", "source_quarantined": False},
        {"page_id": 864, "title": "Mù tạt trắng", "source_quarantined": True},
    ]
    bundle.crops = [
        {"crop_key": "crop:lua", "ten": "Lúa"},
        {"crop_key": "crop:mu_tat_trang:sinapis", "ten": "Mù tạt trắng"},
    ]
    bundle.taxa = [
        {"taxon_key": "taxon:oryza", "ten": "Oryza"},
        {"taxon_key": "taxon:sinapis", "ten": "Sinapis"},
    ]
    bundle.edges = [
        {
            "rel_type": "MO_TA_TRONG",
            "src_label": "CayTrong",
            "src_key": "crop:lua",
            "dst_label": "TaiLieuNguon",
            "dst_key": "1",
            "props": {},
        },
        {
            "rel_type": "THUOC_PHAN_LOAI",
            "src_label": "CayTrong",
            "src_key": "crop:lua",
            "dst_label": "PhanLoaiSinhHoc",
            "dst_key": "taxon:oryza",
            "props": {"source_page_id": 1},
        },
        {
            "rel_type": "MO_TA_TRONG",
            "src_label": "CayTrong",
            "src_key": "crop:mu_tat_trang:sinapis",
            "dst_label": "TaiLieuNguon",
            "dst_key": "864",
            "props": {"source_quarantined": True},
        },
        # taxonomy_backbone edge WITHOUT source_quarantined must NOT rescue Mù tạt trắng!
        {
            "rel_type": "THUOC_PHAN_LOAI",
            "src_label": "CayTrong",
            "src_key": "crop:mu_tat_trang:sinapis",
            "dst_label": "PhanLoaiSinhHoc",
            "dst_key": "taxon:sinapis",
            "props": {"provenance": "taxonomy_backbone"},
        },
    ]

    communities = detect_graph_communities(bundle)
    all_targets = " ".join(
        str(c.get("tieu_de", "")) + " " + str(c.get("tom_tat", "")) + " " + json.dumps(c.get("target_entities", []), ensure_ascii=False)
        for c in communities
    )
    assert "Mù tạt trắng" not in all_targets
    assert "sinapis" not in all_targets.lower()


def test_v56_negation_polarity_predicate_and_baseline_extraction() -> None:
    assert is_negated_relation_quote(
        "THUOC_PHAN_LOAI",
        "không có quan hệ họ hàng với cây lanh thuộc họ Linaceae.",
    )
    assert is_negated_relation_quote(
        "BI_HAI_BOI",
        "Cải dầu Hè tiết chất ức chế nấm gây bệnh trong đất.",
    )
    assert is_negated_relation_quote(
        "KHANG",
        "Giống bị nhiễm rầy nâu cấp 7, bạc lá cấp 5.",
    )
    assert is_negated_relation_quote(
        "THICH_HOP_VOI",
        "Không áp dụng trong vụ Đông gieo trên nền đất ướt.",
    )

    assert reclassify_v56_semantic_edge(
        "THICH_HOP_VOI",
        src_label="CayTrong",
        dst_label="DieuKienMoiTruong",
        dst_name="đất nhiễm mặn",
        quote="Giống chịu được đất nhiễm mặn 3-4‰.",
    ) == "CHIU_DUOC"
    assert reclassify_v56_semantic_edge(
        "CUNG_CAP_DUONG_CHAT",
        src_label="CayTrong",
        dst_label="HoatChatDuongChat",
        dst_name="Vitamin C",
        quote="Quả giàu Vitamin C tốt cho sức khỏe.",
    ) == "CHUA_HOAT_CHAT"
    assert reclassify_v56_semantic_edge(
        "NHIEM",
        src_label="GiongCay",
        dst_label="SauBenh",
        dst_name="Bệnh khảm vàng",
        quote="Giống nhiễm Bệnh khảm vàng.",
    ) == "BI_HAI_BOI"

    assert extract_baseline_subject_name(
        "Năng suất cao hơn giống đối chứng OM4900 khoảng 10-15%.",
        "cao hơn 10-15%",
    ) in {"OM4900", "giống đối chứng OM4900"}


def test_v56_audit_deep_checks_flags_ocr_banned_and_quarantine(tmp_path: Path) -> None:
    idx_dir = tmp_path / "idx"
    idx_dir.mkdir()
    triage_path = tmp_path / "triage.json"
    triage_path.write_text(json.dumps({"quarantined_pages": [864], "tier3_blocking": []}), encoding="utf-8")

    (idx_dir / "manifest.json").write_text(
        json.dumps({"schema_version": "wikicrop-v5.6-graphrag"}), encoding="utf-8"
    )
    (idx_dir / "text_units.jsonl").write_text(
        json.dumps({"unit_id": "u:1:0000", "page_id": 1, "clean_text": "Phun Paraquat trừ cỏ."}) + "\n",
        encoding="utf-8",
    )
    (idx_dir / "entities.jsonl").write_text(
        json.dumps({"label": "CayTrong", "entity_key": "crop:lua", "ten": "Lúa"}) + "\n",
        encoding="utf-8",
    )
    (idx_dir / "relationships.jsonl").write_text(
        json.dumps(
            {
                "rel_type": "LIEN_QUAN_DEN",
                "src_label": "CayTrong",
                "src_key": "crop:lua",
                "dst_label": "CayTrong",
                "dst_key": "crop:lua",
                "props": {"provenance": "page_context_bridge", "quote": "", "unit_id": "u:1:0000"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (idx_dir / "facts.jsonl").write_text(
        json.dumps(
            {
                "fact_id": "pest:bad:1",
                "fact_type": "HuongDanDacTri",
                "subject_key": "crop:lua",
                "materials": ["Paraquat"],
                "summary": "Phun Paraquat trừ cỏ.",
                "evidence": [{"unit_id": "u:1:0000", "quote": "Phun Paraquat trừ cỏ."}],
                "source_page_id": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (idx_dir / "communities.jsonl").write_text(
        json.dumps(
            {
                "community_key": "comm:L0:000",
                "level": 0,
                "tieu_de": "Lúa",
                "tom_tat": "Nhiệt độ 260C và 5-25oC",
                "target_entities": ["Lúa"],
                "diem_noi_bat": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    report = run_audit(
        index_dir=idx_dir,
        triage_path=triage_path,
        waiver_path=None,
        schema_version="wikicrop-v5.6-graphrag",
    )
    assert report["community_0oc_leaks"] >= 1
    assert report["v56_deep_checks"]["unlabelled_banned_bvtv_facts"] >= 1
    assert report["v56_deep_checks"]["ungrounded_page_context_bridge_edges"] >= 1
