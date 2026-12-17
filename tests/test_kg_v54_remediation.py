"""TDD (Red -> Green -> Refactor) cho các yêu cầu WikiCrop-KG v5.4."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

from wikicrop_kg.canonicalize.edc_canonicalizer import EdcCanonicalizer
from wikicrop_kg.canonicalize.trait_families import assign_trait_family
from wikicrop_kg.graph.community_builder import build_and_attach_communities
from wikicrop_kg.graph.graphrag_index import export_graphrag_index
from wikicrop_kg.graph.neo4j_loader import assemble_graph_bundle


def _base_page(pid: int, title: str, infobox: dict, *, infobox_type: str = "InfoPlant1", plantdb_id: str | None = None) -> dict:
    return {
        "page_id": pid,
        "title": title,
        "page_type": "taxon_or_crop",
        "wiki_approval_status": "approved_current",
        "infobox_type": infobox_type,
        "infobox": infobox,
        "categories": ["Cây ăn quả"],
        "resolved_links": [],
        "unresolved_redlinks": [],
        "ncbi_txids": [],
        "morphology_ids": [],
        "plantdb_id": plantdb_id,
        "page_hash": f"h{pid}",
    }


def _unit(pid: int, idx: int, text: str, kind: str = "prose_section") -> dict:
    return {
        "unit_id": f"u:{pid}:{idx:04d}",
        "page_id": pid,
        "order_index": idx,
        "chunk_kind": kind,
        "heading_path": "Infobox" if idx == 0 else "Đặc điểm",
        "clean_text": text,
        "char_start": 0,
        "char_end": len(text),
        "span_hash": f"s_{pid}_{idx}",
    }


def test_v54_quarantine_marks_all_facts_and_strips_0000_contamination():
    pages_meta = [
        _base_page(377, "Ổi", {"Bo": "Myrtales", "Ho": "Myrtaceae", "Chi": "Psidium", "TenLoai": "Psidium guajava"}),
        _base_page(
            382,
            "Ổi ruột đỏ",
            {
                "TenCayTrong": "Ổi Đài Loan (Ổi Lê)",
                "TenGiong": "Psidium",
                "Bo": "Myrtales",
                "Ho": "Myrtaceae",
                "Chi": "Psidium",
                "TenLoai": "Psidium guajava",
                "XuatXu": "Đài Loan",
            },
            infobox_type="InfoCropPlant",
        ),
    ]
    text_units = [
        _unit(377, 0, "Bo: Myrtales\nHo: Myrtaceae\nChi: Psidium\nTenLoai: Psidium guajava", kind="infobox"),
        _unit(382, 0, "TenCayTrong: Ổi Đài Loan (Ổi Lê)\nTenGiong: Psidium\nXuatXu: Đài Loan\nTenLoai: Psidium guajava", kind="infobox"),
        _unit(382, 1, "Ổi ruột đỏ cho năng suất 40 tấn/ha. Phun thuốc Actara 25WG trừ rệp sáp. Bón phân NPK định kỳ."),
    ]
    extracted_records = [
        {
            "block_id": "blk:382:000",
            "page_id": 382,
            "result": {
                "block_id": "blk:382:000",
                "page_id": 382,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "v_oi", "sub_label": "GiongCay", "ten": "Ổi ruột đỏ", "aliases": ["Taiwan Guava", "Ổi Đài Loan"], "evidence": [{"chunk_id": "u:382:0000", "quote": "Ổi Đài Loan (Ổi Lê)"}]},
                    {"local_id": "loc_dl", "sub_label": "DiaDanh", "ten": "Đài Loan", "evidence": [{"chunk_id": "u:382:0000", "quote": "XuatXu: Đài Loan"}]},
                ],
                "direct_relations": [
                    {"local_id": "r_xx", "source_local_id": "v_oi", "rel_type": "CO_XUAT_XU_TU", "target_local_id": "loc_dl", "evidence": [{"chunk_id": "u:382:0000", "quote": "XuatXu: Đài Loan"}]},
                ],
            },
        },
        {
            "block_id": "blk:382:001",
            "page_id": 382,
            "result": {
                "block_id": "blk:382:001",
                "page_id": 382,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "p_rs", "sub_label": "SauBenh", "ten": "rệp sáp", "evidence": [{"chunk_id": "u:382:0001", "quote": "rệp sáp"}]},
                    {"local_id": "m_act", "sub_label": "SanPhamVatTu", "ten": "Actara 25WG", "evidence": [{"chunk_id": "u:382:0001", "quote": "Actara 25WG"}]},
                    {"local_id": "m_npk", "sub_label": "SanPhamVatTu", "ten": "NPK", "evidence": [{"chunk_id": "u:382:0001", "quote": "NPK"}]},
                ],
                "trait_observations": [
                    {"local_id": "o1", "subject_local_id": "PAGE_SUBJECT", "trait_name": "Năng suất", "raw_value": "40", "unit_raw": "tấn/ha", "evidence": [{"chunk_id": "u:382:0001", "quote": "năng suất 40 tấn/ha"}]},
                ],
                "pesticide_guidances": [
                    {"local_id": "pg1", "subject_local_id": "PAGE_SUBJECT", "target_pest_names": ["rệp sáp"], "product_names": ["Actara 25WG"], "active_ingredient_names": [], "evidence": [{"chunk_id": "u:382:0001", "quote": "Phun thuốc Actara 25WG trừ rệp sáp"}]},
                ],
                "cultivation_steps": [
                    {"local_id": "cs1", "subject_local_id": "PAGE_SUBJECT", "phase": "bon_phan", "step_order": 1, "summary": "Bón phân NPK định kỳ", "material_names": ["NPK"], "evidence": [{"chunk_id": "u:382:0001", "quote": "Bón phân NPK định kỳ"}]},
                ],
            },
        },
    ]

    bundle = assemble_graph_bundle(pages_meta, text_units, extracted_records)
    assert len(bundle.observations) == 1
    assert len(bundle.pesticide_guidances) == 1
    assert len(bundle.cultivation_steps) == 1
    assert all(o.get("source_quarantined") is True for o in bundle.observations)
    assert all(p.get("source_quarantined") is True for p in bundle.pesticide_guidances)
    assert all(s.get("source_quarantined") is True for s in bundle.cultivation_steps)

    oi_var = next(v for v in bundle.varieties if v["variety_key"] == "variety:oi:oi_ruot_do")
    bad_aliases = {"Taiwan Guava", "Ổi Lê", "Ổi Đài Loan", "Ổi Đài Loan (Ổi Lê)"}
    assert not (bad_aliases & set(oi_var.get("cach_goi", [])))
    assert not any(
        e["rel_type"] == "CO_XUAT_XU_TU" and e["src_key"] == "variety:oi:oi_ruot_do" and e["dst_key"] == "diadanh:dai_loan"
        for e in bundle.edges
    )


def test_v54_audit_waiver_gate_rejects_unverified_quarantine_and_flags_issues(tmp_path: Path):
    from scripts.audit_kg_index import audit_index_dir

    idx_dir = tmp_path / "idx"
    idx_dir.mkdir()
    (idx_dir / "text_units.jsonl").write_text(
        json.dumps({"unit_id": "u:382:0001", "page_id": 382, "clean_text": "Ổi ruột đỏ đối mặt biến đổi khí hậu."}) + "\n",
        encoding="utf-8",
    )
    (idx_dir / "entities.jsonl").write_text(
        "\n".join([
            json.dumps({"entity_key": "taxon:plantae", "label": "PhanLoaiSinhHoc", "ten": "Plantae (Thực vật)", "cach_goi": []}),
            json.dumps({"entity_key": "taxon:chi:cajaninae", "label": "PhanLoaiSinhHoc", "ten": "Cajaninae", "cach_goi": []}),
            json.dumps({"entity_key": "variety:oi:oi_ruot_do", "label": "GiongCay", "ten": "Ổi ruột đỏ", "cach_goi": ["Ổi Lê"]}),
            json.dumps({"entity_key": "sanphamvattu:karate_2_5ec", "label": "SanPhamVatTu", "ten": "Karate 2.5EC", "cach_goi": []}),
            json.dumps({"entity_key": "sanphamvattu:karate_25ec", "label": "SanPhamVatTu", "ten": "Karate 25EC", "cach_goi": []}),
            json.dumps({"entity_key": "dieukienmoitruong:bien_doi_khi_hau", "label": "DieuKienMoiTruong", "ten": "biến đổi khí hậu", "cach_goi": []}),
            json.dumps({"entity_key": "crop:isolated:extracted", "label": "CayTrong", "ten": "IsolatedCrop", "cach_goi": []}),
        ]) + "\n",
        encoding="utf-8",
    )
    (idx_dir / "facts.jsonl").write_text(
        json.dumps({
            "fact_id": "obs:blk:382:001:o1",
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "variety:oi:oi_ruot_do",
            "source_quarantined": False,
            "evidence": [{"unit_id": "u:382:0001", "quote": "Ổi ruột đỏ"}],
        }) + "\n",
        encoding="utf-8",
    )
    (idx_dir / "relationships.jsonl").write_text(
        "\n".join([
            json.dumps({"rel_type": "THICH_HOP_VOI", "src_label": "GiongCay", "src_key": "variety:oi:oi_ruot_do", "src_name": "Ổi ruột đỏ", "dst_label": "DieuKienMoiTruong", "dst_key": "dieukienmoitruong:bien_doi_khi_hau", "dst_name": "biến đổi khí hậu", "props": {"unit_id": "u:382:0001", "quote": "Ổi ruột đỏ đối mặt biến đổi khí hậu."}}),
            json.dumps({"rel_type": "THUOC_PHAN_LOAI", "src_label": "GiongCay", "src_key": "variety:oi:oi_ruot_do", "src_name": "Ổi ruột đỏ", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:plantae", "dst_name": "Plantae", "props": {"provenance": "taxonomy_backbone"}}),
            json.dumps({"rel_type": "THUOC_PHAN_LOAI", "src_label": "GiongCay", "src_key": "variety:oi:oi_ruot_do", "src_name": "Ổi ruột đỏ", "dst_label": "PhanLoaiSinhHoc", "dst_key": "taxon:chi:cajaninae", "dst_name": "Cajaninae", "props": {"provenance": "taxonomy_backbone"}}),
        ]) + "\n",
        encoding="utf-8",
    )
    (idx_dir / "communities.jsonl").write_text("", encoding="utf-8")

    triage_p = tmp_path / "triage.json"
    triage_p.write_text(
        json.dumps({"tier3_blocking": [{"tier": "tier3_blocking", "code": "INFOBOX_TITLE_MISMATCH", "page_id": 382}]}),
        encoding="utf-8",
    )
    waivers_p = tmp_path / "waivers.json"
    waivers_p.write_text(
        json.dumps({"tier3_waivers": [{"code": "INFOBOX_TITLE_MISMATCH", "page_id": 382}]}),
        encoding="utf-8",
    )

    rep = audit_index_dir(idx_dir, triage_path=triage_p, waivers_path=waivers_p)
    # Blocker waiver không được cấp vì facts pid=382 vẫn source_quarantined=False và còn alias 'Ổi Lê'
    assert rep["gates"]["tier3_quarantined_waived"] == 0
    assert rep["gates"]["unwaived_tier3_blocking"] == 1
    assert rep["entities"]["near_duplicate_same_label"] >= 1
    assert rep["taxonomy"]["subtribe_rank_violations"] >= 1
    assert rep["taxonomy"]["redundant_plantae_links"] >= 1
    assert rep["schema_and_grounding"]["adverse_thich_hop_voi_inversions"] >= 1
    assert rep["connectivity"]["flat_lcc_ratio_excl_plantae"] < 1.0


def test_v54_near_duplicate_canonicalization_and_preserves_age_ranges():
    edc = EdcCanonicalizer()
    k1 = edc.canonicalize_domain_concept("SanPhamVatTu", "Karate 2.5EC")
    k2 = edc.canonicalize_domain_concept("SanPhamVatTu", "Karate 2,5EC")
    k3 = edc.canonicalize_domain_concept("SanPhamVatTu", "Karate 25EC")
    assert k1 == k2 == k3
    assert {"Karate 2.5EC", "Karate 2,5EC", "Karate 25EC"} <= (edc.concepts[k1].aliases | {edc.concepts[k1].ten})

    cx1 = edc.canonicalize_domain_concept("HoatChatDuongChat", "Canxi")
    cx2 = edc.canonicalize_domain_concept("HoatChatDuongChat", "Can xi")
    assert cx1 == cx2

    hue1 = edc.canonicalize_domain_concept("DiaDanh", "Thừa Thiên - Huế")
    hue2 = edc.canonicalize_domain_concept("DiaDanh", "Thừa Thiên Huế")
    assert hue1 == hue2

    # Tuyệt đối không gộp nhầm 'cây 1-2 năm tuổi' với 'cây 12 năm tuổi'
    age_1_2 = edc.canonicalize_domain_concept("GiaiDoanSinhTruong", "cây 1-2 năm tuổi")
    age_12 = edc.canonicalize_domain_concept("GiaiDoanSinhTruong", "cây 12 năm tuổi")
    assert age_1_2 != age_12


def test_v54_curation_merges_vietnamizes_and_taxonomy_cleanup():
    pages_meta = [
        _base_page(10, "Lúa", {"Bo": "Poales", "Ho": "Poaceae", "Chi": "Oryza", "TenLoai": "Oryza sativa"}),
        _base_page(11, "Đậu Bambara", {"Bo": "Fabales", "Ho": "Fabaceae", "Chi": "Vigna", "TenLoai": "Vigna subterranea"}),
        _base_page(12, "Cải bẹ xanh", {"Bo": "Brassicales", "Ho": "Brassicaceae", "Chi": "Brassica", "TenLoai": "Brassica juncea"}),
        _base_page(13, "Ngô", {"Bo": "Poales", "Ho": "Poaceae", "Chi": "Zea", "TenLoai": "Zea mays"}),
    ]
    text_units = [
        _unit(10, 0, "Lúa Oryza sativa và Oryza indica. Đối mặt với biến đổi khí hậu và xâm nhập mặn."),
        _unit(10, 1, "Giống lúa này chịu được xâm nhập mặn tốt. Cỏ lồng vực hại lúa."),
        _unit(11, 0, "Đậu phộng Bambara (Vigna subterranea). Phân tông Cajaninae và Phaseolinae."),
        _unit(12, 0, "Cải Mù tạt (Brassica juncea)."),
        _unit(13, 0, "Teosinte là tổ tiên hoang dại của ngô. Echinochloa colona là cỏ dại."),
    ]
    extracted_records = [
        {
            "block_id": "blk:10:000",
            "page_id": 10,
            "result": {
                "block_id": "blk:10:000",
                "page_id": 10,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "tx_ind", "sub_label": "PhanLoaiSinhHoc", "ten": "Oryza indica", "attributes": {"rank": "loai"}, "evidence": [{"chunk_id": "u:10:0000", "quote": "Oryza indica"}]},
                    {"local_id": "env_bdkh", "sub_label": "DieuKienMoiTruong", "ten": "biến đổi khí hậu", "evidence": [{"chunk_id": "u:10:0000", "quote": "biến đổi khí hậu"}]},
                    {"local_id": "env_xnm", "sub_label": "DieuKienMoiTruong", "ten": "xâm nhập mặn", "evidence": [{"chunk_id": "u:10:0000", "quote": "xâm nhập mặn"}]},
                ],
                "direct_relations": [
                    {"local_id": "r_adv", "source_local_id": "PAGE_SUBJECT", "rel_type": "THICH_HOP_VOI", "target_local_id": "env_bdkh", "evidence": [{"chunk_id": "u:10:0000", "quote": "Đối mặt với biến đổi khí hậu và xâm nhập mặn."}]},
                    {"local_id": "r_ok", "source_local_id": "PAGE_SUBJECT", "rel_type": "THICH_HOP_VOI", "target_local_id": "env_xnm", "evidence": [{"chunk_id": "u:10:0001", "quote": "Giống lúa này chịu được xâm nhập mặn tốt."}]},
                ],
            },
        },
        {
            "block_id": "blk:11:000",
            "page_id": 11,
            "result": {
                "block_id": "blk:11:000",
                "page_id": 11,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "c_bam2", "sub_label": "CayTrong", "ten": "Đậu phộng Bambara", "evidence": [{"chunk_id": "u:11:0000", "quote": "Đậu phộng Bambara"}]},
                    {"local_id": "tx_sub", "sub_label": "PhanLoaiSinhHoc", "ten": "Cajaninae", "attributes": {"rank": "chi"}, "evidence": [{"chunk_id": "u:11:0000", "quote": "Cajaninae"}]},
                ],
            },
        },
        {
            "block_id": "blk:12:000",
            "page_id": 12,
            "result": {
                "block_id": "blk:12:000",
                "page_id": 12,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "c_mutat", "sub_label": "CayTrong", "ten": "Cải Mù tạt", "evidence": [{"chunk_id": "u:12:0000", "quote": "Cải Mù tạt"}]},
                ],
            },
        },
        {
            "block_id": "blk:13:000",
            "page_id": 13,
            "result": {
                "block_id": "blk:13:000",
                "page_id": 13,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "c_teo", "sub_label": "CayTrong", "ten": "Teosinte", "evidence": [{"chunk_id": "u:13:0000", "quote": "Teosinte"}]},
                    {"local_id": "c_echo", "sub_label": "CayTrong", "ten": "Echinochloa colona", "evidence": [{"chunk_id": "u:13:0000", "quote": "Echinochloa colona"}]},
                ],
            },
        },
    ]

    bundle = assemble_graph_bundle(pages_meta, text_units, extracted_records)
    crop_names = {c["ten"] for c in bundle.crops}
    assert "Đậu phộng Bambara" not in crop_names
    assert "Cải Mù tạt" not in crop_names
    assert "Echinochloa colona" not in crop_names
    assert "Teosinte" not in crop_names

    tkeys = {t["taxon_key"] for t in bundle.taxa}
    assert "taxon:chi:cajaninae" not in tkeys

    # Oryza indica phải nối vào taxon:chi:oryza chứ không nối trực tiếp vào taxon:plantae
    assert any(
        e["rel_type"] == "BAO_GOM" and e["src_key"] == "taxon:chi:oryza" and e["dst_key"] == "taxon:loai:oryza_indica"
        for e in bundle.edges
    )
    assert not any(
        e["rel_type"] == "THUOC_PHAN_LOAI" and e["dst_key"] == "taxon:plantae" and e["src_key"] == "crop:lua:oryza_sativa"
        for e in bundle.edges
    )

    # Đảo cực THICH_HOP_VOI cho biến đổi khí hậu (thách thức) -> NHAY_CAM_VOI, giữ nguyên chịu xâm nhập mặn
    assert not any(
        e["rel_type"] == "THICH_HOP_VOI" and e["dst_key"] == "dieukienmoitruong:bien_doi_khi_hau"
        for e in bundle.edges
    )
    assert any(
        e["rel_type"] == "THICH_HOP_VOI" and e["dst_key"] == "dieukienmoitruong:xam_nhap_man"
        for e in bundle.edges
    )


def test_v54_trait_families_coverage_new_patterns():
    cases = [
        ("Phản ứng với rầy nâu", "", "khang_sau_benh_stress"),
        ("Phản ứng với bệnh đạo ôn", "", "khang_sau_benh_stress"),
        ("Độ trở hồ", "", "pham_chat_cam_quan"),
        ("Nhiệt độ hóa hồ", "°C", "pham_chat_cam_quan"),
        ("Diện tích trồng", "ha", "dien_tich_kinh_te"),
        ("Giá bán", "đồng/kg", "dien_tich_kinh_te"),
        ("Doanh thu", "triệu đồng/ha", "dien_tich_kinh_te"),
        ("Số nải trên buồng", "", "kha_nang_sinh_san_ra_hoa"),
        ("Số gióng", "", "hinh_dang_cau_truc"),
        ("Số chồi trên bụi", "", "kha_nang_sinh_san_ra_hoa"),
        ("Mức bội thể", "", "di_truyen_te_bao"),
    ]
    for name, unit, _expected in cases:
        fam = assign_trait_family(name, unit)
        assert fam != "khac", f"Trait '{name}' vẫn rơi vào 'khac'"


def test_v54_communities_manifest_and_flat_lcc_100pct(tmp_path: Path):
    pages_meta = [
        _base_page(62, "Lúa", {"Bo": "Poales", "Ho": "Poaceae", "Chi": "Oryza", "TenLoai": "Oryza sativa"}),
        _base_page(66, "Lúa ST25", {"TenCayTrong": "Lúa", "TenGiong": "ST25", "Bo": "Poales", "Ho": "Poaceae", "Chi": "Oryza", "TenLoai": "Oryza sativa"}, infobox_type="InfoCropPlant", plantdb_id="p66"),
        _base_page(382, "Ổi ruột đỏ", {"TenCayTrong": "Ổi Đài Loan", "TenGiong": "Psidium", "Bo": "Myrtales", "Ho": "Myrtaceae", "Chi": "Psidium", "TenLoai": "Psidium guajava"}, infobox_type="InfoCropPlant"),
    ]
    text_units = [
        _unit(62, 0, "Lúa Oryza sativa."),
        _unit(66, 0, "Giống Lúa ST25 có năng suất đạt 7 tấn/ha, thời gian sinh trưởng 105 ngày, kháng bệnh đạo ôn."),
        _unit(382, 0, "TenGiong: Psidium"),
        _unit(382, 1, "Ổi ruột đỏ năng suất 999 tấn/ha."),
    ]
    extracted_records = [
        {
            "block_id": "blk:66:000",
            "page_id": 66,
            "result": {
                "block_id": "blk:66:000",
                "page_id": 66,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "p_do", "sub_label": "SauBenh", "ten": "bệnh đạo ôn", "evidence": [{"chunk_id": "u:66:0000", "quote": "bệnh đạo ôn"}]},
                    {"local_id": "c_comp", "sub_label": "CayTrong", "ten": "Kê proso", "evidence": [{"chunk_id": "u:66:0000", "quote": "Lúa ST25"}]},
                ],
                "trait_observations": [
                    {"local_id": "o1", "subject_local_id": "PAGE_SUBJECT", "trait_name": "Năng suất", "raw_value": "7", "unit_raw": "tấn/ha", "evidence": [{"chunk_id": "u:66:0000", "quote": "năng suất đạt 7 tấn/ha"}]},
                    {"local_id": "o2", "subject_local_id": "PAGE_SUBJECT", "trait_name": "Thời gian sinh trưởng", "raw_value": "105", "unit_raw": "ngày", "evidence": [{"chunk_id": "u:66:0000", "quote": "thời gian sinh trưởng 105 ngày"}]},
                ],
                "direct_relations": [
                    {"local_id": "r1", "source_local_id": "PAGE_SUBJECT", "rel_type": "KHANG", "target_local_id": "p_do", "evidence": [{"chunk_id": "u:66:0000", "quote": "kháng bệnh đạo ôn"}]},
                ],
            },
        },
        {
            "block_id": "blk:382:001",
            "page_id": 382,
            "result": {
                "block_id": "blk:382:001",
                "page_id": 382,
                "schema_version": "wikicrop-v5.1",
                "trait_observations": [
                    {"local_id": "o_q", "subject_local_id": "PAGE_SUBJECT", "trait_name": "Năng suất", "raw_value": "999", "unit_raw": "tấn/ha", "evidence": [{"chunk_id": "u:382:0001", "quote": "năng suất 999 tấn/ha"}]},
                ],
            },
        },
    ]

    from wikicrop_kg.graph.neo4j_loader import enrich_communities_v54

    bundle = assemble_graph_bundle(pages_meta, text_units, extracted_records)
    build_and_attach_communities(bundle, embedding_dim=64, use_ai_summary=False)
    enrich_communities_v54(bundle, embedding_dim=64)

    lua_comms = [c for c in bundle.communities if "Lúa ST25" in c.get("tom_tat", "")]
    assert lua_comms, "Phải có cộng đồng chứa Lúa ST25"
    assert any("7" in c["tom_tat"] and "tấn/ha" in c["tom_tat"] for c in lua_comms)
    assert all("999" not in c["tom_tat"] for c in bundle.communities)

    out_dir = tmp_path / "idx_v54"
    manifest = export_graphrag_index(bundle, out_dir, embedding_backend="hash", embedding_dim=64)
    assert manifest["schema_version"] == "wikicrop-v5.4-graphrag"

    # Kiểm tra LCC trên file phẳng JSONL (entities + relationships + facts) = 100%
    ents = [json.loads(ln) for ln in (out_dir / "entities.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    rels = [json.loads(ln) for ln in (out_dir / "relationships.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    facts = [json.loads(ln) for ln in (out_dir / "facts.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    dom = {e["entity_key"] for e in ents if e["entity_key"] != "taxon:plantae"}
    adj: dict[str, set[str]] = {k: set() for k in dom}
    for r in rels:
        u, v = r["src_key"], r["dst_key"]
        if u in adj and v in adj:
            adj[u].add(v)
            adj[v].add(u)
    for f in facts:
        sk = f.get("subject_key")
        if sk in adj:
            for ck in f.get("concept_keys", []):
                if ck in adj:
                    adj[sk].add(ck)
                    adj[ck].add(sk)
    vis: set[str] = set()
    max_comp = 0
    for k in dom:
        if k in vis:
            continue
        q = deque([k])
        vis.add(k)
        cnt = 0
        while q:
            cur = q.popleft()
            cnt += 1
            for nxt in adj[cur]:
                if nxt not in vis:
                    vis.add(nxt)
                    q.append(nxt)
        max_comp = max(max_comp, cnt)
    assert max_comp == len(dom)


def test_v54_boundary_cross_label_cleanup_and_manga_typo():
    pages_meta = [
        _base_page(70, "Lạc", {"Bo": "Fabales", "Ho": "Fabaceae", "Chi": "Arachis", "TenLoai": "Arachis hypogaea"}),
        _base_page(13, "Chuối", {"Bo": "Zingiberales", "Ho": "Musaceae", "Chi": "Musa", "TenLoai": "Musa acuminata"}),
        _base_page(130, "Chuối tá quạ", {"TenCayTrong": "Chuối", "TenGiong": "Chuối tá quạ", "Bo": "Zingiberales", "Ho": "Musaceae", "Chi": "Musa", "TenLoai": "Musa acuminata"}, infobox_type="InfoCropPlant"),
    ]
    text_units = [
        _unit(70, 0, "Lạc chứa khoáng chất manga và mangan."),
        _unit(13, 0, "Chuối trồng vụ xuân, không tưới nước mặn."),
        _unit(130, 0, "Chuối tá quạ khi luộc rất dẻo."),
    ]
    extracted_records = [
        {
            "block_id": "blk:70:000",
            "page_id": 70,
            "result": {
                "block_id": "blk:70:000",
                "page_id": 70,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "hc_manga", "sub_label": "HoatChatDuongChat", "ten": "Manga", "evidence": [{"chunk_id": "u:70:0000", "quote": "manga"}]},
                    {"local_id": "hc_mangan", "sub_label": "HoatChatDuongChat", "ten": "Mangan", "evidence": [{"chunk_id": "u:70:0000", "quote": "mangan"}]},
                ],
                "direct_relations": [
                    {"local_id": "r_m", "source_local_id": "PAGE_SUBJECT", "rel_type": "CHUA_HOAT_CHAT", "target_local_id": "hc_manga", "evidence": [{"chunk_id": "u:70:0000", "quote": "Lạc chứa khoáng chất manga"}]},
                ],
            },
        },
        {
            "block_id": "blk:13:000",
            "page_id": 13,
            "result": {
                "block_id": "blk:13:000",
                "page_id": 13,
                "schema_version": "wikicrop-v5.1",
                "cultivation_steps": [
                    {
                        "local_id": "s1",
                        "subject_local_id": "PAGE_SUBJECT",
                        "phase": "cham_soc",
                        "summary": "Chuối trồng vụ xuân, không tưới nước mặn.",
                        "stage_name": "vụ Xuân",
                        "avoid_input_names": ["nước mặn"],
                        "evidence": [{"chunk_id": "u:13:0000", "quote": "Chuối trồng vụ xuân, không tưới nước mặn."}],
                    }
                ],
            },
        },
        {
            "block_id": "blk:130:000",
            "page_id": 130,
            "result": {
                "block_id": "blk:130:000",
                "page_id": 130,
                "schema_version": "wikicrop-v5.1",
                "trait_observations": [
                    {
                        "local_id": "o_luoc",
                        "subject_local_id": "PAGE_SUBJECT",
                        "trait_name": "Độ dẻo",
                        "raw_value": "dẻo thơm",
                        "condition_names": ["luộc"],
                        "evidence": [{"chunk_id": "u:130:0000", "quote": "Chuối tá quạ khi luộc rất dẻo."}],
                    }
                ],
            },
        },
    ]

    bundle = assemble_graph_bundle(pages_meta, text_units, extracted_records)
    ckeys = {c["concept_key"]: c for c in bundle.concepts}
    assert "hoatchatduongchat:manga" not in ckeys
    assert "hoatchatduongchat:mangan" in ckeys
    assert any(a.lower() == "manga" for a in ckeys["hoatchatduongchat:mangan"].get("cach_goi", []))
    assert "dieukienmoitruong:luoc" not in ckeys
    assert "congdungsanpham:luoc" in ckeys
    assert "giaidoansinhtruong:vu_xuan" not in ckeys
    assert "dieukienmoitruong:vu_xuan" in ckeys
    assert "sanphamvattu:nuoc_man" not in ckeys
    assert "dieukienmoitruong:nuoc_man" in ckeys
    assert any(
        e["rel_type"] == "TRONG_DIEU_KIEN" and e["src_key"] == "step:blk:13:000:s1" and e["dst_key"] == "dieukienmoitruong:vu_xuan"
        for e in bundle.edges
    )


def test_v54_specific_stage_and_symptom_relations_replace_generic_lien_quan_den():
    pages_meta = [
        _base_page(10, "Bưởi", {"Bo": "Sapindales", "Ho": "Rutaceae", "Chi": "Citrus", "TenLoai": "Citrus maxima"}),
    ]
    text_units = [
        _unit(10, 0, "Cây bưởi giai đoạn ra hoa dễ gặp rụng trái non."),
    ]
    extracted_records = [
        {
            "block_id": "blk:10:000",
            "page_id": 10,
            "result": {
                "block_id": "blk:10:000",
                "page_id": 10,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "st_rh", "sub_label": "GiaiDoanSinhTruong", "ten": "ra hoa", "evidence": [{"chunk_id": "u:10:0000", "quote": "ra hoa"}]},
                    {"local_id": "tc_rtn", "sub_label": "TrieuChung", "ten": "rụng trái non", "evidence": [{"chunk_id": "u:10:0000", "quote": "rụng trái non"}]},
                ],
            },
        }
    ]

    bundle = assemble_graph_bundle(pages_meta, text_units, extracted_records)
    assert any(
        e["rel_type"] == "CO_GIAI_DOAN" and e["src_key"] == "crop:buoi:citrus_maxima" and e["dst_key"] == "giaidoansinhtruong:ra_hoa"
        for e in bundle.edges
    )
    assert any(
        e["rel_type"] == "CO_TRIEU_CHUNG" and e["src_key"] == "crop:buoi:citrus_maxima" and e["dst_key"] == "trieuchung:rung_trai_non"
        for e in bundle.edges
    )
    assert not any(
        e["rel_type"] == "LIEN_QUAN_DEN" and e["dst_label"] in {"GiaiDoanSinhTruong", "TrieuChung"}
        for e in bundle.edges
    )

    # Kiểm chứng thêm hàm hậu xử lý tự nâng cấp cạnh LIEN_QUAN_DEN có sẵn sang CO_GIAI_DOAN / CO_TRIEU_CHUNG
    from wikicrop_kg.canonicalize.edc_canonicalizer import EdcCanonicalizer
    from wikicrop_kg.graph.v53_remediation import repair_schema_and_attach_provenance

    edc = EdcCanonicalizer()
    edc.canonicalize_domain_concept("GiaiDoanSinhTruong", "đậu trái")
    edc.canonicalize_domain_concept("TrieuChung", "vàng lá")
    legacy_edges = [
        {
            "rel_type": "LIEN_QUAN_DEN",
            "src_label": "CayTrong",
            "src_key_field": "crop_key",
            "src_key": "crop:buoi:citrus_maxima",
            "dst_label": "GiaiDoanSinhTruong",
            "dst_key_field": "concept_key",
            "dst_key": "giaidoansinhtruong:dau_trai",
            "props": {"unit_id": "u:10:0000", "quote": "ra hoa"},
        },
        {
            "rel_type": "LIEN_QUAN_DEN",
            "src_label": "CayTrong",
            "src_key_field": "crop_key",
            "src_key": "crop:buoi:citrus_maxima",
            "dst_label": "TrieuChung",
            "dst_key_field": "concept_key",
            "dst_key": "trieuchung:vang_la",
            "props": {"unit_id": "u:10:0000", "quote": "rụng trái non"},
        },
    ]
    repair_schema_and_attach_provenance(
        edges=legacy_edges,
        pesticide_guidances=[],
        edc=edc,
        page_primary_subject={},
        units_by_pid={},
        units_by_id={},
        crop_first_pid={},
        variety_first_pid={},
        group_first_pid={},
        subgroup_first_pid={},
        taxon_first_pid={},
        concept_first_pid={},
        run_id="test",
        triage=[],
    )
    assert {e["rel_type"] for e in legacy_edges} == {"CO_GIAI_DOAN", "CO_TRIEU_CHUNG"}


def test_v54_pesticide_guidance_bridges_verified_active_ingredients():
    pages_meta = [
        _base_page(62, "Lúa", {"Bo": "Poales", "Ho": "Poaceae", "Chi": "Oryza", "TenLoai": "Oryza sativa"}),
        _base_page(63, "Khoai lang", {"Bo": "Solanales", "Ho": "Convolvulaceae", "Chi": "Ipomoea", "TenLoai": "Ipomoea batatas"}),
        _base_page(382, "Ổi ruột đỏ", {"TenCayTrong": "Ổi", "TenGiong": "Ổi ruột đỏ", "Bo": "Myrtales", "Ho": "Myrtaceae", "Chi": "Psidium", "TenLoai": "Psidium guajava"}, infobox_type="InfoCropPlant"),
    ]
    text_units = [
        _unit(62, 0, "Dùng Actara 25WG chứa hoạt chất Thiamethoxam trừ rầy nâu."),
        _unit(63, 0, "Phun Actara trừ bọ phấn trắng. Dùng Score 250EC trừ bệnh đốm lá."),
        _unit(63, 1, "Hoạt chất của Score là Difenoconazole."),
        _unit(382, 1, "Phun Actara trừ rệp sáp."),
    ]
    extracted_records = [
        {
            "block_id": "blk:62:000",
            "page_id": 62,
            "result": {
                "block_id": "blk:62:000",
                "page_id": 62,
                "schema_version": "wikicrop-v5.1",
                "pesticide_guidances": [
                    {
                        "local_id": "pg1",
                        "subject_local_id": "PAGE_SUBJECT",
                        "target_pest_names": ["rầy nâu"],
                        "product_names": ["Actara 25WG"],
                        "active_ingredient_names": ["Thiamethoxam"],
                        "evidence": [{"chunk_id": "u:62:0000", "quote": "Dùng Actara 25WG chứa hoạt chất Thiamethoxam trừ rầy nâu."}],
                    }
                ],
            },
        },
        {
            "block_id": "blk:63:000",
            "page_id": 63,
            "result": {
                "block_id": "blk:63:000",
                "page_id": 63,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "p_score", "sub_label": "SanPhamVatTu", "ten": "Score 250EC", "evidence": [{"chunk_id": "u:63:0001", "quote": "Score"}]},
                    {"local_id": "hc_dif", "sub_label": "HoatChatDuongChat", "ten": "Difenoconazole", "evidence": [{"chunk_id": "u:63:0001", "quote": "Difenoconazole"}]},
                ],
                "direct_relations": [
                    {"local_id": "r_sc", "source_local_id": "p_score", "rel_type": "CHUA_HOAT_CHAT", "target_local_id": "hc_dif", "evidence": [{"chunk_id": "u:63:0001", "quote": "Hoạt chất của Score là Difenoconazole."}]},
                ],
                "pesticide_guidances": [
                    {
                        "local_id": "pg2",
                        "subject_local_id": "PAGE_SUBJECT",
                        "target_pest_names": ["bọ phấn trắng"],
                        "product_names": ["Actara"],
                        "active_ingredient_names": [],
                        "evidence": [{"chunk_id": "u:63:0000", "quote": "Phun Actara trừ bọ phấn trắng."}],
                    }
                ],
            },
        },
        {
            "block_id": "blk:382:001",
            "page_id": 382,
            "result": {
                "block_id": "blk:382:001",
                "page_id": 382,
                "schema_version": "wikicrop-v5.1",
                "pesticide_guidances": [
                    {
                        "local_id": "pg_q",
                        "subject_local_id": "PAGE_SUBJECT",
                        "target_pest_names": ["rệp sáp"],
                        "product_names": ["Actara"],
                        "active_ingredient_names": [],
                        "evidence": [{"chunk_id": "u:382:0001", "quote": "Phun Actara trừ rệp sáp."}],
                    }
                ],
            },
        },
    ]

    bundle = assemble_graph_bundle(pages_meta, text_units, extracted_records)
    # Stem matching: Actara -> Thiamethoxam (từ Actara 25WG)
    assert any(
        e["rel_type"] == "SU_DUNG_VAT_TU"
        and e["src_key"] == "pest:blk:63:000:pg2"
        and e["dst_key"] == "hoatchatduongchat:thiamethoxam"
        for e in bundle.edges
    )
    # Fact trên trang cách ly 382 KHÔNG được bắc cầu thêm hoạt chất
    assert not any(
        e["rel_type"] == "SU_DUNG_VAT_TU"
        and e["src_key"] == "pest:blk:382:001:pg_q"
        and e["dst_key"] == "hoatchatduongchat:thiamethoxam"
        for e in bundle.edges
    )
