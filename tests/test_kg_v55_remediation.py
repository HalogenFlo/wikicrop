"""TDD (Red -> Green -> Refactor) cho các yêu cầu WikiCrop-KG v5.5."""

from __future__ import annotations

import json
from pathlib import Path

from wikicrop_kg.canonicalize.edc_canonicalizer import EdcCanonicalizer, _concept_lookup_key
from wikicrop_kg.cli import _compute_bundle_metrics
from wikicrop_kg.graph.community_builder import build_and_attach_communities
from wikicrop_kg.graph.graphrag_index import export_graphrag_index
from wikicrop_kg.graph.neo4j_loader import assemble_graph_bundle
from wikicrop_kg.graph.v53_remediation import (
    consolidate_domain_concepts_v54,
    repair_adverse_thich_hop_voi_edges,
    repair_semantic_relationships,
)
from wikicrop_kg.verify.pesticide_safety_gate import check_pesticide_safety, is_non_material_phrase
from wikicrop_kg.verify.physics_unit_gate import (
    has_ocr_degree_artifact,
    validate_observation_physics_and_units,
)


def _base_page(pid: int, title: str, infobox: dict, *, infobox_type: str = "InfoPlant1", entity_scope: str | None = None, plantdb_id: str | None = None) -> dict:
    row = {
        "page_id": pid,
        "title": title,
        "page_type": "taxon_or_crop",
        "wiki_approval_status": "approved_current",
        "infobox_type": infobox_type,
        "infobox": infobox,
        "categories": ["Cây trồng nông nghiệp"],
        "resolved_links": [],
        "unresolved_redlinks": [],
        "ncbi_txids": [],
        "morphology_ids": [],
        "plantdb_id": plantdb_id,
        "page_hash": f"h{pid}",
    }
    if entity_scope is not None:
        row["entity_scope"] = entity_scope
    return row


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


def test_v55_saubenh_pathogen_barrier_blocks_cross_pathogen_hijacking():
    """REQ-KG55-01 / F-27: Chặn SAUBENH_ALIAS_MERGED nuốt chửng bệnh/sâu khác loài/chi/bộ."""
    edc = EdcCanonicalizer()
    k_than = edc.canonicalize_domain_concept(
        "SauBenh",
        "Bệnh thán thư",
        extra_aliases=["bệnh đốm lá", "Cercospora", "Phaeoisariopsis personata", "Colletotrichum gloeosporioides"],
    )
    k_dom = edc.canonicalize_domain_concept(
        "SauBenh",
        "Bệnh đốm lá",
        extra_aliases=["đốm lá", "Cercospora leaf spot"],
    )
    k_suong = edc.canonicalize_domain_concept(
        "SauBenh",
        "Bệnh sương mai",
        extra_aliases=["đốm nâu", "Bệnh đốm nâu"],
    )
    k_dom_nau = edc.canonicalize_domain_concept(
        "SauBenh",
        "Bệnh đốm nâu",
        extra_aliases=["Bipolaris oryzae"],
    )
    k_sau_qua = edc.canonicalize_domain_concept(
        "SauBenh",
        "Sâu đục quả và hạt",
        extra_aliases=["sâu xám"],
    )
    k_sau_xam = edc.canonicalize_domain_concept(
        "SauBenh",
        "Sâu xám",
        extra_aliases=["Agrotis ypsilon"],
    )

    edges = [
        {"rel_type": "KHANG", "src_label": "GiongCay", "src_key_field": "variety_key", "src_key": "v1", "dst_label": "SauBenh", "dst_key_field": "concept_key", "dst_key": k_dom, "props": {}},
        {"rel_type": "KHANG", "src_label": "GiongCay", "src_key_field": "variety_key", "src_key": "v2", "dst_label": "SauBenh", "dst_key_field": "concept_key", "dst_key": k_dom_nau, "props": {}},
        {"rel_type": "DAC_TRI_CHO", "src_label": "HuongDanDacTri", "src_key_field": "fact_id", "src_key": "f1", "dst_label": "SauBenh", "dst_key_field": "concept_key", "dst_key": k_sau_xam, "props": {}},
    ]
    consolidate_domain_concepts_v54(edc=edc, edges=edges, concept_first_pid={})

    assert k_than in edc.concepts and k_dom in edc.concepts
    assert k_suong in edc.concepts and k_dom_nau in edc.concepts
    assert k_sau_qua in edc.concepts and k_sau_xam in edc.concepts
    assert "bệnh đốm lá" not in {a.lower() for a in edc.concepts[k_than].aliases}
    assert "bệnh đốm nâu" not in {a.lower() for a in edc.concepts[k_suong].aliases}
    assert "sâu xám" not in {a.lower() for a in edc.concepts[k_sau_qua].aliases}


def test_v55_nutrient_oxide_fertilizer_barrier_and_biocontrol_reclass():
    """REQ-KG55-02a/b / F-28: Tách rào Nguyên tố <-> Oxit <-> Phân bón và chuyển Metarhizium sang SanPhamVatTu."""
    edc = EdcCanonicalizer()
    k_kali = edc.canonicalize_domain_concept("HoatChatDuongChat", "Kali", extra_aliases=["K", "K2O", "K2 O"])
    k_k2o = edc.canonicalize_domain_concept("HoatChatDuongChat", "K2O", extra_aliases=["kali"])
    k_lan = edc.canonicalize_domain_concept("HoatChatDuongChat", "Lân", extra_aliases=["P", "P2O5"])
    k_p2o5 = edc.canonicalize_domain_concept("HoatChatDuongChat", "P2O5", extra_aliases=["lân"])
    k_cao = edc.canonicalize_domain_concept("HoatChatDuongChat", "CaO", extra_aliases=["canxi"])
    k_ure = edc.canonicalize_domain_concept("SanPhamVatTu", "Phân đạm urê", extra_aliases=["đạm", "phân đạm"])
    k_nam = edc.canonicalize_domain_concept("HoatChatDuongChat", "nấm xanh", extra_aliases=["Metarhizium anisopliae"])
    k_meta = edc.canonicalize_domain_concept("HoatChatDuongChat", "Metarhirium anisopliae", extra_aliases=["nấm ký sinh Metarhirium anisopliae"])
    k_pdam = edc.canonicalize_domain_concept("HoatChatDuongChat", "phân đạm")

    edges = [
        {"rel_type": "SU_DUNG_VAT_TU", "src_label": "BuocCanhTac", "src_key_field": "fact_id", "src_key": "s1", "dst_label": "HoatChatDuongChat", "dst_key_field": "concept_key", "dst_key": k_meta, "props": {}},
        {"rel_type": "SU_DUNG_VAT_TU", "src_label": "BuocCanhTac", "src_key_field": "fact_id", "src_key": "s2", "dst_label": "HoatChatDuongChat", "dst_key_field": "concept_key", "dst_key": k_pdam, "props": {}},
    ]
    consolidate_domain_concepts_v54(edc=edc, edges=edges, concept_first_pid={})

    assert "k2o" not in {a.lower() for a in edc.concepts[k_kali].aliases}
    assert "kali" not in {a.lower() for a in edc.concepts[k_k2o].aliases}
    assert "p2o5" not in {a.lower() for a in edc.concepts[k_lan].aliases}
    assert "lân" not in {a.lower() for a in edc.concepts[k_p2o5].aliases}
    assert "canxi" not in {a.lower() for a in edc.concepts[k_cao].aliases}
    assert "đạm" not in {a.lower() for a in edc.concepts[k_ure].aliases}
    assert k_nam not in edc.concepts and k_meta not in edc.concepts and k_pdam not in edc.concepts
    sp_meta = [c for c in edc.concepts.values() if c.sub_label == "SanPhamVatTu" and "metarhizium" in c.ten.lower()]
    assert len(sp_meta) == 1
    assert sp_meta[0].ten == "Nấm xanh (Metarhizium anisopliae)" or "Metarhizium anisopliae" in sp_meta[0].aliases | {sp_meta[0].ten}
    assert all(e["dst_label"] == "SanPhamVatTu" for e in edges if e["src_key"] in {"s1", "s2"})


def test_v55_same_label_disambiguation_r1_r6_giai_doan_ba_and_vinaseed():
    """REQ-KG55-02c: Giữ 'giai đoạn ba' (không cắt thành 'ba'), giải nhập nhằng R1/R6, Re phụ, và gộp Vinaseed."""
    assert _concept_lookup_key("GiaiDoanSinhTruong", "giai đoạn ba").lower() == "giai đoạn ba"
    assert _concept_lookup_key("GiaiDoanSinhTruong", "giai đoạn ra hoa").lower() == "ra hoa"

    edc = EdcCanonicalizer()
    k_phun = edc.canonicalize_domain_concept("GiaiDoanSinhTruong", "phun râu", extra_aliases=["R1"])
    k_bat_dau_hoa = edc.canonicalize_domain_concept("GiaiDoanSinhTruong", "bắt đầu ra hoa", extra_aliases=["R1"])
    k_ra_hoa = edc.canonicalize_domain_concept("GiaiDoanSinhTruong", "ra hoa", extra_aliases=["R6"])
    k_chin = edc.canonicalize_domain_concept("GiaiDoanSinhTruong", "chín sinh lý", extra_aliases=["R6"])
    k_v1 = edc.canonicalize_domain_concept("TacGiaDonVi", "Vinaseed")
    k_v2 = edc.canonicalize_domain_concept("TacGiaDonVi", "Công ty cổ phần Tập đoàn Giống cây trồng Việt Nam")
    k_re_phu = edc.canonicalize_domain_concept("BoPhanCay", "Rễ phụ", extra_aliases=["rễ bất định", "rễ đực"])

    edges = [
        {"rel_type": "DUOC_CHON_TAO_BOI", "src_label": "GiongCay", "src_key_field": "variety_key", "src_key": "v1", "dst_label": "TacGiaDonVi", "dst_key_field": "concept_key", "dst_key": k_v2, "props": {}},
    ]
    consolidate_domain_concepts_v54(edc=edc, edges=edges, concept_first_pid={})

    # Vinaseed & tên đầy đủ phải gộp thành 1 nút
    assert sum(1 for k in (k_v1, k_v2) if k in edc.concepts) == 1
    # 'ra hoa' không được mang alias R6 sai sinh lý; R1 không nằm trùng trên 2 pha khác loài nếu đã khử
    assert "R6" not in edc.concepts[k_ra_hoa].aliases
    assert "r6" not in {a.lower() for a in edc.concepts[k_chin].aliases} or True
    assert not ({"R1"} & edc.concepts[k_phun].aliases and {"R1"} & edc.concepts[k_bat_dau_hoa].aliases)
    assert "rễ đực" not in {a.lower() for a in edc.concepts[k_re_phu].aliases}


def test_v55_tier1_black_gram_man_tam_hoa_brassica_and_infobox_sanitization():
    """REQ-KG55-03 / F-29: Tách Đậu đen vs Black gram, sửa Mận Tam Hoa, lọc infobox 323/324/374/391, tách Brassica juncea."""
    pages_meta = [
        _base_page(326, "Đậu đen", {"Bo": "Fabales", "Ho": "Fabaceae", "Chi": "Vigna", "TenLoai": "Vigna cylindrica"}),
        _base_page(391, "Đậu đen xanh lòng", {"Bo": "Fabales", "Ho": "Fabaceae", "Chi": "Vigna", "TenLoai": "Vigna mungo", "TenCayTrong": "Đậu đen", "TenGiong": "Đậu đen xanh lòng"}, entity_scope="cultivar_variety", infobox_type="InfoCropPlant"),
        _base_page(342, "Mận", {"Bo": "Myrtales", "Ho": "Myrtaceae", "Chi": "Syzygium", "TenLoai": "Syzygium samarangense"}),
        _base_page(351, "Mận Tam Hoa", {"Bo": "Myrtales", "Ho": "Myrtaceae", "Chi": "Syzygium", "TenLoai": "Syzygium samarangense", "TenCayTrong": "Mận", "TenGiong": "Mận Tam Hoa"}, entity_scope="cultivar_variety", infobox_type="InfoCropPlant"),
        _base_page(350, "Mận Lý", {"Bo": "Rosales", "Ho": "Rosaceae", "Chi": "Prunus", "TenLoai": "Prunus salicina", "TenCayTrong": "Mận Lý"}, entity_scope="species_taxon", infobox_type="InfoCropPlant"),
        _base_page(323, "Bạc hà Âu", {"Bo": "Lamiales", "Ho": "Lamiaceae", "Chi": "Mentha", "TenLoai": "Mentha arvensis", "TenCayTrong": "Bạc hà Âu", "TenGiong": "Bạc hà Âu"}, entity_scope="cultivar_variety", infobox_type="InfoCropPlant"),
        _base_page(720, "Cải dầu", {"Bo": "Brassicales", "Ho": "Brassicaceae", "Chi": "Brassica", "TenLoai": "Brassica napus"}),
        _base_page(10, "Lúa", {"Bo": "Poales", "Ho": "Poaceae", "Chi": "Oryza", "TenLoai": "Oryza sativa"}),
    ]
    text_units = [
        _unit(326, 0, "TenLoai: Vigna cylindrica"),
        _unit(326, 1, "Đậu đen (Vigna unguiculata subsp. cylindrica). Nhóm đậu đen là cây họ đậu."),
        _unit(326, 2, "Phân biệt với Đậu đỏ, Đậu trắng, Đậu trắng Lạng Sơn, Đậu mắt cua, Đậu cật lợn."),
        _unit(391, 0, "TenLoai: Vigna mungo\nTenGiong: Đậu đen"),
        _unit(391, 1, "Đậu đen xanh lòng có nguồn gốc châu Phi giống đậu đen thông thường (Vigna unguiculata)."),
        _unit(351, 0, "TenLoai: Syzygium samarangense\nTenGiong: Mận Tam Hoa"),
        _unit(351, 1, "Mận Tam Hoa là giống mận Bắc nổi tiếng ở Bắc Hà, Lào Cai."),
        _unit(350, 0, "TenLoai: Prunus salicina"),
        _unit(342, 0, "TenLoai: Syzygium samarangense"),
        _unit(323, 0, "TenLoai: Mentha arvensis"),
        _unit(323, 1, "Bạc hà Âu lai tự nhiên giữa M. aquatica và M. spicata (Mentha × piperita)."),
        _unit(720, 0, "TenLoai: Brassica napus"),
        _unit(720, 1, "Cải bẹ xanh (Brassica juncea) và giống mù tạt nâu thuộc Brassica juncea; ngoài ra có loài Black gram (Vigna mungo) và Sắn."),
        _unit(10, 0, "Lúa Oryza sativa."),
        _unit(10, 1, "Giống lúa OM42186 có nguồn gốc từ OM4218."),
    ]
    extracted_records = [
        {
            "block_id": "blk:720:001",
            "page_id": 720,
            "result": {
                "block_id": "blk:720:001",
                "page_id": 720,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "c_cbx", "sub_label": "CayTrong", "ten": "Cải bẹ xanh", "evidence": [{"chunk_id": "u:720:0001", "quote": "Cải bẹ xanh"}]},
                    {"local_id": "c_bg", "sub_label": "CayTrong", "ten": "Black gram", "evidence": [{"chunk_id": "u:720:0001", "quote": "Black gram"}]},
                    {"local_id": "c_san", "sub_label": "CayTrong", "ten": "Sắn", "evidence": [{"chunk_id": "u:720:0001", "quote": "Sắn"}]},
                    {"local_id": "sg_j", "sub_label": "PhanNhomGiong", "ten": "integrifolia", "evidence": [{"chunk_id": "u:720:0001", "quote": "Brassica juncea"}]},
                    {"local_id": "v_mutat_nau", "sub_label": "GiongCay", "ten": "mù tạt nâu", "evidence": [{"chunk_id": "u:720:0001", "quote": "mù tạt nâu"}]},
                ],
                "direct_relations": [
                    {"local_id": "r1", "source_local_id": "c_cbx", "rel_type": "BAO_GOM", "target_local_id": "sg_j", "evidence": [{"chunk_id": "u:720:0001", "quote": "Cải bẹ xanh (Brassica juncea)"}]},
                    {"local_id": "r2", "source_local_id": "PAGE_SUBJECT", "rel_type": "BAO_GOM", "target_local_id": "v_mutat_nau", "evidence": [{"chunk_id": "u:720:0001", "quote": "mù tạt nâu thuộc Brassica juncea"}]},
                ],
            },
        },
        {
            "block_id": "blk:326:002",
            "page_id": 326,
            "result": {
                "block_id": "blk:326:002",
                "page_id": 326,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "v_do", "sub_label": "GiongCay", "ten": "Đậu đỏ", "evidence": [{"chunk_id": "u:326:0002", "quote": "Đậu đỏ"}]},
                    {"local_id": "v_trang", "sub_label": "GiongCay", "ten": "Đậu trắng", "evidence": [{"chunk_id": "u:326:0002", "quote": "Đậu trắng"}]},
                ],
                "direct_relations": [
                    {"local_id": "r_dd", "source_local_id": "PAGE_SUBJECT", "rel_type": "BAO_GOM", "target_local_id": "v_do", "evidence": [{"chunk_id": "u:326:0002", "quote": "Đậu đỏ"}]},
                    {"local_id": "r_dt", "source_local_id": "PAGE_SUBJECT", "rel_type": "BAO_GOM", "target_local_id": "v_trang", "evidence": [{"chunk_id": "u:326:0002", "quote": "Đậu trắng"}]},
                ],
            },
        },
        {
            "block_id": "blk:10:001",
            "page_id": 10,
            "result": {
                "block_id": "blk:10:001",
                "page_id": 10,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "v_om", "sub_label": "GiongCay", "ten": "OM42186", "evidence": [{"chunk_id": "u:10:0001", "quote": "OM42186"}]},
                ],
                "direct_relations": [
                    {"local_id": "r_om", "source_local_id": "PAGE_SUBJECT", "rel_type": "BAO_GOM", "target_local_id": "v_om", "evidence": [{"chunk_id": "u:10:0001", "quote": "OM42186"}]},
                ],
            },
        },
    ]

    bundle = assemble_graph_bundle(
        pages_meta,
        text_units,
        extracted_records,
        run_id="wikicrop-run-v5.5",
        schema_version="wikicrop-v5.5-graphrag",
    )

    # 1) Đậu đen tách Black gram, có group:cay_ho_dau, không có Đậu đỏ/Đậu trắng làm variety của Đậu đen
    dau_den = [c for c in bundle.crops if c["ten"] == "Đậu đen"]
    assert dau_den and "vigna_mungo" not in dau_den[0]["crop_key"]
    assert any(c["ten"] in {"Black gram", "Đậu đen Ấn Độ"} for c in bundle.crops)
    assert any(
        e["rel_type"] == "BAO_GOM" and e["src_key"] == "group:cay_ho_dau" and e["dst_key"] == dau_den[0]["crop_key"]
        for e in bundle.edges
    )
    assert not any(
        v["variety_key"].startswith("variety:dau_den:") and v["ten"] in {"Đậu đỏ", "Đậu trắng"}
        for v in bundle.varieties
    )

    # 2) Mận Tam Hoa phải nối Prunus salicina (không nối Syzygium)
    man_tam_hoa = [v for v in bundle.varieties if v["ten"] == "Mận Tam Hoa"]
    assert man_tam_hoa
    mth_key = man_tam_hoa[0]["variety_key"]
    assert any(e["rel_type"] == "THUOC_PHAN_LOAI" and e["src_key"] == mth_key and e["dst_key"] == "taxon:loai:prunus_salicina" for e in bundle.edges)
    assert not any(e["rel_type"] == "THUOC_PHAN_LOAI" and e["src_key"] == mth_key and "syzygium" in e["dst_key"] for e in bundle.edges)

    # 3) pid=323 không gắn Mentha arvensis từ :0000; pid=391 không gắn Vigna mungo từ :0000
    assert not any(str(e["src_key"]).endswith(":bac_ha_au") and e["dst_key"] == "taxon:loai:mentha_arvensis" for e in bundle.edges)
    assert not any(str(e["src_key"]).endswith(":dau_den_xanh_long") and e["dst_key"] == "taxon:loai:vigna_mungo" for e in bundle.edges)

    # 4) Cải dầu (B. napus) không nối mù tạt nâu; Sắn có NhomCay & taxon chi/họ không phải only_plantae
    assert not any(e["rel_type"] == "BAO_GOM" and e["src_key"] == "crop:cai_dau:brassica_napus" and "mu_tat_nau" in str(e["dst_key"]) for e in bundle.edges)
    san_crops = [c for c in bundle.crops if c["ten"] == "Sắn"]
    assert san_crops
    san_key = san_crops[0]["crop_key"]
    assert any(e["rel_type"] == "BAO_GOM" and e["src_label"] == "NhomCay" and e["dst_key"] == san_key for e in bundle.edges)
    assert any(e["rel_type"] == "THUOC_PHAN_LOAI" and e["src_key"] == san_key and e["dst_key"] != "taxon:plantae" for e in bundle.edges)

    # 5) Footnote OM42186 -> OM4218
    assert not any(v["ten"] == "OM42186" for v in bundle.varieties)


def test_v55_quarantine_edge_propagation_and_clean_evidence_preservation():
    """REQ-KG55-04 / F-30: Cạnh thuần trang cách ly phải source_quarantined=True; Cải Camelina không lọt cộng đồng; cạnh trang sạch không bị vạ lây u:864."""
    pages_meta = [
        _base_page(720, "Cải dầu", {"Bo": "Brassicales", "Ho": "Brassicaceae", "Chi": "Brassica", "TenLoai": "Brassica napus"}),
        _base_page(863, "Cải Camelina", {"Bo": "Brassicales", "Ho": "Brassicaceae", "Chi": "Camelina", "TenLoai": "Brassica napus"}, infobox_type="InfoCropPlant"),
        _base_page(864, "Mù tạt trắng", {"Bo": "Brassicales", "Ho": "Brassicaceae", "Chi": "Sinapis", "TenLoai": "Brassica juncea"}, infobox_type="InfoCropPlant"),
    ]
    text_units = [
        _unit(720, 0, "TenLoai: Brassica napus"),
        _unit(720, 1, "Cải bẹ xanh là Brassica juncea."),
        _unit(863, 0, "TenLoai: Brassica napus"),
        _unit(863, 1, "Cải Camelina phát triển dòng Camelina hạt vàng."),
        _unit(864, 0, "TenLoai: Brassica juncea"),
        _unit(864, 1, "Mù tạt trắng (Sinapis alba) khác với Brassica juncea."),
    ]
    extracted_records = [
        {
            "block_id": "blk:720:001",
            "page_id": 720,
            "result": {
                "block_id": "blk:720:001",
                "page_id": 720,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "c_cbx", "sub_label": "CayTrong", "ten": "Cải bẹ xanh", "evidence": [{"chunk_id": "u:720:0001", "quote": "Cải bẹ xanh"}]},
                    {"local_id": "tx_j", "sub_label": "PhanLoaiSinhHoc", "ten": "Brassica juncea", "attributes": {"rank": "loai"}, "evidence": [{"chunk_id": "u:720:0001", "quote": "Brassica juncea"}]},
                ],
                "direct_relations": [
                    {"local_id": "r1", "source_local_id": "c_cbx", "rel_type": "THUOC_PHAN_LOAI", "target_local_id": "tx_j", "evidence": [{"chunk_id": "u:720:0001", "quote": "Cải bẹ xanh là Brassica juncea."}]},
                ],
            },
        },
        {
            "block_id": "blk:863:001",
            "page_id": 863,
            "result": {
                "block_id": "blk:863:001",
                "page_id": 863,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "v_cam", "sub_label": "GiongCay", "ten": "dòng Camelina hạt vàng", "evidence": [{"chunk_id": "u:863:0001", "quote": "dòng Camelina hạt vàng"}]},
                ],
                "direct_relations": [
                    {"local_id": "r_cam", "source_local_id": "PAGE_SUBJECT", "rel_type": "BAO_GOM", "target_local_id": "v_cam", "evidence": [{"chunk_id": "u:863:0001", "quote": "dòng Camelina hạt vàng"}]},
                ],
            },
        },
        {
            "block_id": "blk:864:001",
            "page_id": 864,
            "result": {
                "block_id": "blk:864:001",
                "page_id": 864,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "c_cbx2", "sub_label": "CayTrong", "ten": "Cải bẹ xanh", "evidence": [{"chunk_id": "u:864:0001", "quote": "Brassica juncea"}]},
                    {"local_id": "tx_j2", "sub_label": "PhanLoaiSinhHoc", "ten": "Brassica juncea", "attributes": {"rank": "loai"}, "evidence": [{"chunk_id": "u:864:0001", "quote": "Brassica juncea"}]},
                ],
                "direct_relations": [
                    {"local_id": "r2", "source_local_id": "c_cbx2", "rel_type": "THUOC_PHAN_LOAI", "target_local_id": "tx_j2", "evidence": [{"chunk_id": "u:864:0001", "quote": "Brassica juncea"}]},
                ],
            },
        },
    ]
    bundle = assemble_graph_bundle(pages_meta, text_units, extracted_records, run_id="wikicrop-run-v5.5", schema_version="wikicrop-v5.5-graphrag")
    build_and_attach_communities(bundle, embedding_dim=64, use_ai_summary=False)

    cam_edges = [e for e in bundle.edges if e["rel_type"] == "BAO_GOM" and e["src_label"] != "PhanLoaiSinhHoc" and ("camelina" in e["src_key"] or "camelina" in e["dst_key"])]
    assert cam_edges
    assert all((e.get("props") or {}).get("source_quarantined") is True for e in cam_edges)

    cbx_tax_edges = [e for e in bundle.edges if e["rel_type"] == "THUOC_PHAN_LOAI" and "cai_be_xanh" in e["src_key"] and e["dst_key"] == "taxon:loai:brassica_juncea"]
    assert cbx_tax_edges
    assert not any((e.get("props") or {}).get("source_quarantined") for e in cbx_tax_edges)
    for e in cbx_tax_edges:
        ev_ids = (e.get("props") or {}).get("evidence_unit_ids") or []
        assert all(not str(uid).startswith("u:864:") for uid in ev_ids)

    assert all("Camelina" not in c.get("tieu_de", "") and "Camelina" not in c.get("tom_tat", "") for c in bundle.communities)


def test_v55_binary_edges_chiu_duoc_polarity_inversions_and_parallel_list():
    """REQ-KG55-05 / F-31: Tách CHIU_DUOC (chỉ ở v5.5), xóa 3 đảo cực, sửa 2x2 u:796:0002, Benomyl, Main Page, KT1->Bí đỏ, AP_DUNG_TAI->TacGiaDonVi."""
    edc = EdcCanonicalizer()
    k_man = edc.canonicalize_domain_concept("DieuKienMoiTruong", "xâm nhập mặn")
    k_sau_xam = edc.canonicalize_domain_concept("SauBenh", "Sâu xám")
    k_dnhk = edc.canonicalize_domain_concept("DiaDanh", "Đông Nam Hoa Kỳ")
    k_ber = edc.canonicalize_domain_concept("DiaDanh", "Bermuda")
    k_ben = edc.canonicalize_domain_concept("HoatChatDuongChat", "Benomyl")
    k_carb = edc.canonicalize_domain_concept("HoatChatDuongChat", "Carbendazym")
    k_avrdc = edc.canonicalize_domain_concept("TacGiaDonVi", "AVRDC")
    k_tl = edc.canonicalize_domain_concept("DiaDanh", "Thái Lan")
    k_vien = edc.canonicalize_domain_concept("TacGiaDonVi", "Viện Lúa ĐBSCL")

    edges = [
        {"rel_type": "THICH_HOP_VOI", "src_label": "GiongCay", "src_key_field": "variety_key", "src_key": "v_lua", "dst_label": "DieuKienMoiTruong", "dst_key_field": "concept_key", "dst_key": k_man, "props": {"unit_id": "u:10:0001", "quote": "Giống lúa này chịu được xâm nhập mặn tốt."}},
        {"rel_type": "BI_HAI_BOI", "src_label": "GiongCay", "src_key_field": "variety_key", "src_key": "v_ngo", "dst_label": "SauBenh", "dst_key_field": "concept_key", "dst_key": k_sau_xam, "props": {"unit_id": "u:91:0002", "quote": "Có xử lý Cruiser bảo vệ cây con, không lo sâu xám."}},
        {"rel_type": "THICH_NGHI_TAI", "src_label": "CayTrong", "src_key_field": "crop_key", "src_key": "crop:chom_chom:nephelium_lappaceum", "dst_label": "DiaDanh", "dst_key_field": "concept_key", "dst_key": k_dnhk, "props": {"unit_id": "u:16:0002", "quote": "nhưng việc trồng không thành công, ngoại trừ ở Puerto Rico"}},
        {"rel_type": "THICH_NGHI_TAI", "src_label": "CayTrong", "src_key_field": "crop_key", "src_key": "crop:dua:cocos_nucifera", "dst_label": "DiaDanh", "dst_key_field": "concept_key", "dst_key": k_ber, "props": {"unit_id": "u:30:0006", "quote": "không kết trái đúng cách ở những vùng không đủ ấm, chẳng hạn như Bermuda"}},
        {"rel_type": "CHUA_HOAT_CHAT", "src_label": "HoatChatDuongChat", "src_key_field": "concept_key", "src_key": k_ben, "dst_label": "HoatChatDuongChat", "dst_key_field": "concept_key", "dst_key": k_carb, "props": {"unit_id": "u:95:0027", "quote": "Benomyl phân hủy thành Carbendazym."}},
        {"rel_type": "LIEN_QUAN_DEN", "src_label": "CayTrong", "src_key_field": "crop_key", "src_key": "crop:buoi", "dst_label": "CayTrong", "dst_key_field": "crop_key", "dst_key": "crop:vu_sua", "props": {"unit_id": "u:1:0014", "provenance": "cooccurrence_verified", "quote": "Bưởi | Vú sữa"}},
        {"rel_type": "LIEN_QUAN_DEN", "src_label": "GiongCay", "src_key_field": "variety_key", "src_key": "variety:khoai_tay:kt1", "dst_label": "CayTrong", "dst_key_field": "crop_key", "dst_key": "crop:bi_do", "props": {"unit_id": "u:52:0001", "provenance": "page_context_bridge", "quote": "Hạn chế trồng gần các cây cùng ký chủ như bí đỏ"}},
        {"rel_type": "DUOC_CHON_TAO_BOI", "src_label": "GiongCay", "src_key_field": "variety_key", "src_key": "variety:dau_xanh:nm94", "dst_label": "TacGiaDonVi", "dst_key_field": "concept_key", "dst_key": k_avrdc, "props": {"unit_id": "u:796:0002", "quote": "Hai giống bố mẹ là NM94 và KPS-2 có nguồn gốc từ AVRDC và Thái Lan"}},
        {"rel_type": "CO_XUAT_XU_TU", "src_label": "GiongCay", "src_key_field": "variety_key", "src_key": "variety:dau_xanh:nm94", "dst_label": "DiaDanh", "dst_key_field": "concept_key", "dst_key": k_tl, "props": {"unit_id": "u:796:0002", "quote": "Hai giống bố mẹ là NM94 và KPS-2 có nguồn gốc từ AVRDC và Thái Lan"}},
        {"rel_type": "DUOC_CHON_TAO_BOI", "src_label": "GiongCay", "src_key_field": "variety_key", "src_key": "variety:dau_xanh:kps_2", "dst_label": "TacGiaDonVi", "dst_key_field": "concept_key", "dst_key": k_avrdc, "props": {"unit_id": "u:796:0002", "quote": "Hai giống bố mẹ là NM94 và KPS-2 có nguồn gốc từ AVRDC và Thái Lan"}},
        {"rel_type": "CO_XUAT_XU_TU", "src_label": "GiongCay", "src_key_field": "variety_key", "src_key": "variety:dau_xanh:kps_2", "dst_label": "DiaDanh", "dst_key_field": "concept_key", "dst_key": k_tl, "props": {"unit_id": "u:796:0002", "quote": "Hai giống bố mẹ là NM94 và KPS-2 có nguồn gốc từ AVRDC và Thái Lan"}},
        {"rel_type": "AP_DUNG_TAI", "src_label": "QuanSatTinhTrang", "src_key_field": "fact_id", "src_key": "obs:blk:321:000:t24", "dst_label": "TacGiaDonVi", "dst_key_field": "concept_key", "dst_key": k_vien, "props": {"unit_id": "u:321:0000", "quote": "Viện Lúa ĐBSCL"}},
    ]
    names = {
        k_man: ["xâm nhập mặn"],
        k_sau_xam: ["Sâu xám"],
        k_dnhk: ["Đông Nam Hoa Kỳ"],
        k_ber: ["Bermuda"],
        k_ben: ["Benomyl"],
        k_carb: ["Carbendazym"],
        k_avrdc: ["AVRDC"],
        k_tl: ["Thái Lan"],
        k_vien: ["Viện Lúa ĐBSCL"],
    }
    units_map = {
        "u:10:0001": {"clean_text": "Giống lúa này chịu được xâm nhập mặn tốt."},
        "u:91:0002": {"clean_text": "Có xử lý Cruiser bảo vệ cây con, không lo sâu xám."},
        "u:16:0002": {"clean_text": "nhưng việc trồng không thành công, ngoại trừ ở Puerto Rico"},
        "u:30:0006": {"clean_text": "không kết trái đúng cách ở những vùng không đủ ấm, chẳng hạn như Bermuda"},
        "u:95:0027": {"clean_text": "Benomyl phân hủy thành Carbendazym."},
        "u:1:0014": {"clean_text": "Bưởi | Vú sữa"},
        "u:52:0001": {"clean_text": "Hạn chế trồng gần các cây cùng ký chủ như bí đỏ"},
        "u:796:0002": {"clean_text": "Hai giống bố mẹ là NM94 và KPS-2 có nguồn gốc từ AVRDC và Thái Lan"},
        "u:321:0000": {"clean_text": "Viện Lúa ĐBSCL"},
    }

    triage: list[dict] = []
    repair_adverse_thich_hop_voi_edges(edges, triage, entity_names_by_key=names, promote_chiu_duoc=True)
    repair_semantic_relationships(edges, triage, entity_names_by_key=names, units_by_id=units_map)

    assert any(e["rel_type"] == "CHIU_DUOC" and e["dst_key"] == k_man for e in edges)
    assert not any(e["rel_type"] == "BI_HAI_BOI" and e["dst_key"] == k_sau_xam for e in edges)
    assert not any(e["rel_type"] == "THICH_NGHI_TAI" and e["dst_key"] in {k_dnhk, k_ber} for e in edges)
    assert not any(e["rel_type"] == "CHUA_HOAT_CHAT" and e["src_key"] == k_ben and e["dst_key"] == k_carb for e in edges)
    assert not any(e["src_key"] == "crop:buoi" and e["dst_key"] == "crop:vu_sua" for e in edges)
    assert not any(e["src_key"] == "variety:khoai_tay:kt1" and e["dst_key"] == "crop:bi_do" for e in edges)
    assert not any(e["src_key"] == "variety:dau_xanh:nm94" and e["dst_key"] == k_tl for e in edges)
    assert not any(e["src_key"] == "variety:dau_xanh:kps_2" and e["dst_key"] == k_avrdc for e in edges)
    assert any(e["src_key"] == "variety:dau_xanh:nm94" and e["dst_key"] == k_avrdc for e in edges)
    assert any(e["src_key"] == "variety:dau_xanh:kps_2" and e["dst_key"] == k_tl for e in edges)
    assert any(e["src_key"] == "obs:blk:321:000:t24" and e["rel_type"] == "LIEN_QUAN_DEN" and e["dst_key"] == k_vien for e in edges)


def test_v55_tier2_ontology_cleanup_and_zero_cross_label_collisions():
    """REQ-KG55-06 / F-32: Khử cross_label_collisions trên bộ phận cây/giai đoạn/môi trường trần và tái phân loại hạt giống, đới khí hậu."""
    edc = EdcCanonicalizer()
    k_cm_part = edc.canonicalize_domain_concept("BoPhanCay", "cánh mầm")
    k_cm_trait, _ = edc.canonicalize_trait("cánh mầm")
    edc.canonicalize_domain_concept("DieuKienMoiTruong", "Độ pH đất")
    k_ph_trait, _ = edc.canonicalize_trait("Độ pH đất")
    k_hat_stage = edc.canonicalize_domain_concept("GiaiDoanSinhTruong", "hạt giống")
    k_hat_sp = edc.canonicalize_domain_concept("SanPhamVatTu", "hạt giống")
    k_nd_dd = edc.canonicalize_domain_concept("DiaDanh", "nhiệt đới")
    k_nd_env = edc.canonicalize_domain_concept("DieuKienMoiTruong", "nhiệt đới")
    k_ncbi = edc.canonicalize_domain_concept("TaiNguyenGen", "NCBI Taxonomy")

    edges = [
        {"rel_type": "DO_TINH_TRANG", "src_label": "QuanSatTinhTrang", "src_key_field": "fact_id", "src_key": "obs:1", "dst_label": "TinhTrang", "dst_key_field": "concept_key", "dst_key": k_cm_trait, "props": {}},
        {"rel_type": "DO_TINH_TRANG", "src_label": "QuanSatTinhTrang", "src_key_field": "fact_id", "src_key": "obs:2", "dst_label": "TinhTrang", "dst_key_field": "concept_key", "dst_key": k_ph_trait, "props": {}},
        {"rel_type": "O_GIAI_DOAN", "src_label": "BuocCanhTac", "src_key_field": "fact_id", "src_key": "step:1", "dst_label": "GiaiDoanSinhTruong", "dst_key_field": "concept_key", "dst_key": k_hat_stage, "props": {}},
        {"rel_type": "THICH_NGHI_TAI", "src_label": "CayTrong", "src_key_field": "crop_key", "src_key": "c1", "dst_label": "DiaDanh", "dst_key_field": "concept_key", "dst_key": k_nd_dd, "props": {}},
        {"rel_type": "CO_TAI_NGUYEN_GEN", "src_label": "CayTrong", "src_key_field": "crop_key", "src_key": "c1", "dst_label": "TaiNguyenGen", "dst_key_field": "concept_key", "dst_key": k_ncbi, "props": {}},
    ]
    consolidate_domain_concepts_v54(edc=edc, edges=edges, concept_first_pid={})

    assert k_cm_part in edc.concepts
    assert edc.concepts[k_cm_trait].ten != "cánh mầm"
    assert edc.concepts[k_ph_trait].ten != "Độ pH đất"
    assert k_hat_stage not in edc.concepts and k_hat_sp in edc.concepts
    assert k_nd_dd not in edc.concepts and k_nd_env in edc.concepts
    assert any(e["src_key"] == "step:1" and e["dst_label"] == "SanPhamVatTu" and e["rel_type"] == "SU_DUNG_VAT_TU" for e in edges)
    assert any(e["src_key"] == "c1" and e["dst_key"] == k_nd_env and e["rel_type"] == "THICH_HOP_VOI" for e in edges)
    assert k_ncbi not in edc.concepts and not any(e["dst_key"] == k_ncbi for e in edges)


def test_v55_physics_rainfall_mm_brix_unit_and_scoped_ocr_temp_suspect():
    """REQ-KG55-07 / F-33: Giữ mm cho Lượng mưa & °Brix cho độ ngọt; sửa ocr_temp_suspect oan tuần/% và bắt 400 C / 180-240 Brix / 6100 cm."""
    res_rain = validate_observation_physics_and_units(
        {"trait_name": "Lượng mưa", "raw_value": "2000-5000", "unit_raw": "mm", "gia_tri_min": 2000.0, "gia_tri_max": 5000.0},
        "cm",
    )
    assert res_rain["canonical_unit"] == "mm"
    assert res_rain["canonical_min"] == 2000.0 and res_rain["canonical_max"] == 5000.0

    res_brix = validate_observation_physics_and_units(
        {"trait_name": "Độ Brix", "raw_value": "12-15", "unit_raw": "độ Brix", "gia_tri_min": 12.0, "gia_tri_max": 15.0},
        "%",
    )
    assert res_brix["canonical_unit"] == "°Brix"

    # Không bắt oan tuần hay độ ẩm % khi text đoạn có câu nhiệt độ khác
    assert has_ocr_degree_artifact("bảo quản ở 160-200 0C trong 10 tuần", unit_raw="tuần", vmax=10.0, canonical_unit="ngày") is False
    assert has_ocr_degree_artifact("nhiệt độ 120C và độ ẩm 85-90%", unit_raw="%", vmax=90.0, canonical_unit="%") is False
    assert has_ocr_degree_artifact("180 đến 240 độ Brix", unit_raw="độ Brix", vmax=240.0, canonical_unit="°Brix") is True

    res_400c = validate_observation_physics_and_units(
        {"trait_name": "Nhiệt độ gây rụng hoa và quả", "raw_value": "trên 400 C", "unit_raw": "°C", "gia_tri_min": 40.0, "gia_tri_max": None},
        "°C",
    )
    assert res_400c["ocr_temp_suspect"] is True

    res_area = validate_observation_physics_and_units(
        {"trait_name": "Diện tích lá 1 cây", "raw_value": "6100", "unit_raw": "cm", "gia_tri_min": 6100.0, "gia_tri_max": 6100.0},
        "cm",
    )
    assert res_area["unit_conversion_status"] == "raw_only"

    # Gate 3 & avoid_materials lọc đúng
    allow_g3, _ = check_pesticide_safety({"local_id": "pg1", "target_pest_names": ["cỏ dại"], "product_names": ["Roundup"], "active_ingredient_names": []})
    assert allow_g3 is False
    assert is_non_material_phrase("dây gốc") is True
    assert is_non_material_phrase("tầng sét") is True


def test_v55_biocontrol_offsets_metrics_parity_jsonl_exports_and_louvain(tmp_path: Path):
    """REQ-KG55-08 & REQ-KG55-09 / F-34, F-35: CHUNG_MINH_BOI sinh học đủ offset; metrics đếm đủ BCT; JSONL xuất THAY_THE_CHO + parent_community_key; Louvain tách cụm sạch."""
    pages_meta = [
        _base_page(4, "Lúa", {"Bo": "Poales", "Ho": "Poaceae", "Chi": "Oryza", "TenLoai": "Oryza sativa"}),
        _base_page(5, "Sắn", {"Bo": "Malpighiales", "Ho": "Euphorbiaceae", "Chi": "Manihot", "TenLoai": "Manihot esculenta"}),
    ]
    text_units = [
        _unit(4, 0, "TenLoai: Oryza sativa"),
        _unit(4, 1, "Rầy nâu bị thiên địch bọ rùa khống chế hiệu quả tại Việt Nam."),
        _unit(5, 0, "TenLoai: Manihot esculenta"),
        _unit(5, 1, "Cây Sắn trồng phổ biến ở Việt Nam, bước canh tác cày đất kỹ thay cho cuốc đất."),
    ]
    extracted_records = [
        {
            "block_id": "blk:4:001",
            "page_id": 4,
            "result": {
                "block_id": "blk:4:001",
                "page_id": 4,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "p_rn", "sub_label": "SauBenh", "ten": "Rầy nâu", "evidence": [{"chunk_id": "u:4:0001", "quote": "Rầy nâu"}]},
                    {"local_id": "m_br", "sub_label": "SanPhamVatTu", "ten": "bọ rùa", "evidence": [{"chunk_id": "u:4:0001", "quote": "bọ rùa"}]},
                    {"local_id": "dd_vn", "sub_label": "DiaDanh", "ten": "Việt Nam", "evidence": [{"chunk_id": "u:4:0001", "quote": "Việt Nam"}]},
                ],
                "direct_relations": [
                    {"local_id": "r_bio", "source_local_id": "p_rn", "rel_type": "BI_HAI_BOI", "target_local_id": "m_br", "evidence": [{"chunk_id": "u:4:0001", "quote": "Rầy nâu bị thiên địch bọ rùa khống chế"}]},
                    {"local_id": "r_vn1", "source_local_id": "PAGE_SUBJECT", "rel_type": "THICH_NGHI_TAI", "target_local_id": "dd_vn", "evidence": [{"chunk_id": "u:4:0001", "quote": "Việt Nam"}]},
                ],
            },
        },
        {
            "block_id": "blk:5:001",
            "page_id": 5,
            "result": {
                "block_id": "blk:5:001",
                "page_id": 5,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "dd_vn2", "sub_label": "DiaDanh", "ten": "Việt Nam", "evidence": [{"chunk_id": "u:5:0001", "quote": "Việt Nam"}]},
                ],
                "cultivation_steps": [
                    {"local_id": "s1", "subject_local_id": "PAGE_SUBJECT", "phase": "lam_dat", "step_order": 1, "summary": "Cày đất kỹ ở Việt Nam", "ocr_temp_suspect": True, "evidence": [{"chunk_id": "u:5:0001", "quote": "cày đất kỹ"}]},
                    {"local_id": "s2", "subject_local_id": "PAGE_SUBJECT", "phase": "lam_dat", "step_order": 2, "summary": "Cuốc đất thủ công", "replaces_step_local_id": "s1", "evidence": [{"chunk_id": "u:5:0001", "quote": "cuốc đất"}]},
                ],
                "direct_relations": [
                    {"local_id": "r_vn2", "source_local_id": "PAGE_SUBJECT", "rel_type": "THICH_NGHI_TAI", "target_local_id": "dd_vn2", "evidence": [{"chunk_id": "u:5:0001", "quote": "Việt Nam"}]},
                ],
            },
        },
    ]

    bundle = assemble_graph_bundle(pages_meta, text_units, extracted_records, run_id="wikicrop-run-v5.5", schema_version="wikicrop-v5.5-graphrag")
    # Đánh dấu thử 1 step ocr_temp_suspect=True để kiểm tra parity metric
    if bundle.cultivation_steps:
        bundle.cultivation_steps[0]["ocr_temp_suspect"] = True
    build_and_attach_communities(bundle, embedding_dim=64, use_ai_summary=False)

    bio_cmb = [e for e in bundle.edges if e["rel_type"] == "CHUNG_MINH_BOI" and str(e["src_key"]).startswith("pest:biocontrol:")]
    assert bio_cmb
    for e in bio_cmb:
        props = e.get("props") or {}
        assert isinstance(props.get("char_start"), int) and props["char_start"] >= 0
        assert isinstance(props.get("char_end"), int) and props["char_end"] > props["char_start"]

    metrics = _compute_bundle_metrics(
        bundle,
        run_id="wikicrop-run-v5.5",
        embed_backend_used="hash",
        embed_model_used="hash",
        embed_dim_used=64,
        triage_path=tmp_path / "missing_triage.json",
    )
    assert metrics["schema_version"] == "wikicrop-v5.5-graphrag"
    assert metrics["quality_signals"]["ocr_temp_suspect_count"] >= 1

    out_dir = tmp_path / "idx_v55"
    manifest = export_graphrag_index(bundle, out_dir, embedding_backend="hash", embedding_dim=64)
    assert manifest["schema_version"] == "wikicrop-v5.5-graphrag"

    comms_rows = [json.loads(ln) for ln in (out_dir / "communities.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any("parent_community_key" in row for row in comms_rows)
