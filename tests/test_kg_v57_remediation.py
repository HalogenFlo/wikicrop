"""Kiểm thử TDD cho bản vá kiểm toán WikiCrop-KG v5.7 (từ CDP Research Orchestrator)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from wikicrop_kg.canonicalize.curation_rules import load_curation_v57
from wikicrop_kg.graph.v53_remediation import apply_curation_v57


@dataclass
class _FakeConcept:
    concept_key: str
    ten: str
    label: str
    aliases: set[str] = field(default_factory=set)
    properties: dict[str, Any] = field(default_factory=dict)


class _FakeEdc:
    def __init__(self, concepts: dict[str, _FakeConcept]) -> None:
        self.concepts = concepts


class _FakeBundle:
    def __init__(self, edges: list[dict[str, Any]]) -> None:
        self.edges = edges


def test_v57_curation_loader_and_fixes() -> None:
    cur = load_curation_v57()
    assert cur["version"] == "5.7"
    assert "dieukienmoitruong:nhiet_do_0oc" in cur["entity_renames"]
    assert len(cur["edge_remaps"]) == 1

    edc = _FakeEdc({
        "dieukienmoitruong:nhiet_do_0oc": _FakeConcept("dieukienmoitruong:nhiet_do_0oc", "Nhiệt độ 0oC", "DieuKienMoiTruong"),
        "dieukienmoitruong:nhiet_do_5_25oc": _FakeConcept("dieukienmoitruong:nhiet_do_5_25oc", "Nhiệt độ 5-25oC", "DieuKienMoiTruong"),
        "saubenh:nam_oomycete_infestans_phytophthora": _FakeConcept("saubenh:nam_oomycete_infestans_phytophthora", "nấm oomycete infestans Phytophthora", "SauBenh"),
        "saubenh:benh_kham_vang": _FakeConcept("saubenh:benh_kham_vang", "Bệnh khảm vàng", "SauBenh"),
        "saubenh:benh_vang_la": _FakeConcept("saubenh:benh_vang_la", "Bệnh vàng lá", "SauBenh"),
        "tacgiadonvi:bo_mon_nghien_cuu_dau_do": _FakeConcept("tacgiadonvi:bo_mon_nghien_cuu_dau_do", "Bộ môn Nghiên cứu Đậu đỗ", "TacGiaDonVi"),
        "tacgiadonvi:trung_tam_nghien_cuu_va_phat_trien_dau_do": _FakeConcept("tacgiadonvi:trung_tam_nghien_cuu_va_phat_trien_dau_do", "Trung tâm Nghiên cứu và Phát triển Đậu đỗ", "TacGiaDonVi"),
    })
    subgroups = {
        "subgroup:ke_nho:robusta": {"ten": "Robusta", "cach_goi": []},
        "subgroup:barnyard_millet:robusta": {"ten": "Robusta", "cach_goi": []},
    }
    edges = [
        {"rel_type": "NHIEM", "src_label": "GiongCay", "src_key": "variety:dau_xanh:dau_xanh_v94_208", "dst_label": "SauBenh", "dst_key": "saubenh:benh_vang_la", "props": {}},
        {"rel_type": "DOI_CHUNG_VOI", "src_label": "GiongCay", "src_key": "v:a", "dst_label": "GiongCay", "dst_key": "v:b", "props": {}},
        {"rel_type": "DOI_CHUNG_VOI", "src_label": "QuanSatTinhTrang", "src_key": "obs:1", "dst_label": "GiongCay", "dst_key": "v:b", "props": {}},
        {"rel_type": "CO_DIEU_KIEN", "src_label": "CayTrong", "src_key": "c:1", "dst_label": "DieuKienMoiTruong", "dst_key": "dieukienmoitruong:nhiet_do_0oc", "props": {}},
        {"rel_type": "CO_DIEU_KIEN", "src_label": "CayTrong", "src_key": "c:1", "dst_label": "DieuKienMoiTruong", "dst_key": "dieukienmoitruong:nhiet_do_5_25oc", "props": {}},
        {"rel_type": "CO_NGUON_GOC_TU", "src_label": "SauBenh", "src_key": "saubenh:benh_rung_la", "dst_label": "SauBenh", "dst_key": "saubenh:nam_oomycete_infestans_phytophthora", "props": {}},
        {"rel_type": "DUOC_CHON_TAO_BOI", "src_label": "GiongCay", "src_key": "v:a", "dst_label": "TacGiaDonVi", "dst_key": "tacgiadonvi:bo_mon_nghien_cuu_dau_do", "props": {}},
    ]
    bundle = _FakeBundle(edges)
    triage: list[dict[str, Any]] = []
    apply_curation_v57(
        bundle=bundle,
        edc=edc,
        taxa_map={},
        crops_map={},
        varieties_map={"variety:dau_xanh:dau_xanh_v94_208": {"ten": "Đậu xanh V94-208"}},
        variety_subgroups_map=subgroups,
        crop_aliases_map={},
        variety_aliases_map={},
        page_primary_subject={},
        curation=cur,
        triage=triage,
    )

    assert edc.concepts["dieukienmoitruong:nhiet_do_0oc"].ten == "Nhiệt độ 0°C"
    assert edc.concepts["dieukienmoitruong:nhiet_do_5_25oc"].ten == "Nhiệt độ 5–25°C"
    assert edc.concepts["saubenh:nam_oomycete_infestans_phytophthora"].ten == "Phytophthora infestans"
    assert subgroups["subgroup:ke_nho:robusta"]["ten"] == "Robusta (Kê nhỏ)"
    assert subgroups["subgroup:barnyard_millet:robusta"]["ten"] == "Robusta (Barnyard millet)"

    remapped = [e for e in bundle.edges if e["src_key"] == "variety:dau_xanh:dau_xanh_v94_208"]
    assert remapped[0]["rel_type"] == "BI_HAI_BOI"
    assert remapped[0]["dst_key"] == "saubenh:benh_kham_vang"

    scopes = {e["src_label"]: e["props"]["relation_scope"] for e in bundle.edges if e["rel_type"] == "DOI_CHUNG_VOI"}
    assert scopes == {"GiongCay": "variety", "QuanSatTinhTrang": "observation"}

    assert any(
        e["rel_type"] == "TRUC_THUOC"
        and e["src_key"] == "tacgiadonvi:bo_mon_nghien_cuu_dau_do"
        and e["dst_key"] == "tacgiadonvi:trung_tam_nghien_cuu_va_phat_trien_dau_do"
        for e in bundle.edges
    )


def test_v57_post_semantic_lqd_decomposition_and_plant_age() -> None:
    from wikicrop_kg.graph.v53_remediation import apply_v57_post_semantic_edges

    edc = _FakeEdc({
        "dieukienmoitruong:cay_tren_15_nam_tuoi": _FakeConcept("dieukienmoitruong:cay_tren_15_nam_tuoi", "cây trên 15 năm tuổi", "DieuKienMoiTruong"),
        "saubenh:benh_kham": _FakeConcept("saubenh:benh_kham", "Bệnh khảm", "SauBenh"),
        "dieukienmoitruong:dat_bi_nen_de": _FakeConcept("dieukienmoitruong:dat_bi_nen_de", "đất bị nén dẽ", "DieuKienMoiTruong"),
        "hoatchatduongchat:dam": _FakeConcept("hoatchatduongchat:dam", "Đạm", "HoatChatDuongChat"),
        "tacgiadonvi:loc_troi": _FakeConcept("tacgiadonvi:loc_troi", "Tập đoàn Lộc Trời", "TacGiaDonVi"),
    })
    bundle = _FakeBundle([])
    triage: list[dict[str, Any]] = []
    apply_curation_v57(
        bundle=bundle,
        edc=edc,
        taxa_map={},
        crops_map={},
        varieties_map={},
        crop_aliases_map={},
        variety_aliases_map={},
        curation=load_curation_v57(),
        triage=triage,
    )
    assert "dieukienmoitruong:cay_tren_15_nam_tuoi" not in edc.concepts

    edges = [
        {"rel_type": "LIEN_QUAN_DEN", "src_label": "CayTrong", "src_key": "crop:mia", "dst_label": "SauBenh", "dst_key": "saubenh:benh_kham", "props": {}},
        {"rel_type": "LIEN_QUAN_DEN", "src_label": "CayTrong", "src_key": "crop:mit", "dst_label": "DieuKienMoiTruong", "dst_key": "dieukienmoitruong:dat_bi_nen_de", "props": {}},
        {"rel_type": "LIEN_QUAN_DEN", "src_label": "CayTrong", "src_key": "crop:chuoi", "dst_label": "HoatChatDuongChat", "dst_key": "hoatchatduongchat:dam", "props": {"quote": "chuối rất cần chất khoáng như N, P, K"}},
        {"rel_type": "LIEN_QUAN_DEN", "src_label": "GiongCay", "src_key": "var:dua", "dst_label": "TacGiaDonVi", "dst_key": "tacgiadonvi:loc_troi", "props": {"quote": "Giống do AGPPS độc quyền phân phối"}},
        {"rel_type": "LIEN_QUAN_DEN", "src_label": "CayTrong", "src_key": "crop:mu_tat_trang", "dst_label": "NhomCay", "dst_key": "group:cay_phan_xanh", "props": {}},
    ]
    apply_v57_post_semantic_edges(
        edges,
        load_curation_v57(),
        edc,
        {"crop:mia": {"ten": "Mía"}, "crop:mit": {"ten": "Mít"}, "crop:chuoi": {"ten": "Chuối"}, "crop:mu_tat_trang": {"ten": "Mù tạt trắng"}},
        {"var:dua": {"ten": "Dưa hấu"}},
        triage,
        entity_names_by_key={"dieukienmoitruong:dat_bi_nen_de": "đất bị nén dẽ"},
    )
    by_dst = {e["dst_key"]: e for e in edges}
    assert by_dst["saubenh:benh_kham"]["rel_type"] == "BI_HAI_BOI"
    assert by_dst["dieukienmoitruong:dat_bi_nen_de"]["rel_type"] == "NHAY_CAM_VOI"
    assert by_dst["hoatchatduongchat:dam"]["props"]["relation_subtype"] == "nhu_cau_dinh_duong"
    assert by_dst["tacgiadonvi:loc_troi"]["props"]["relation_subtype"] == "phan_phoi_boi"
    inv = [e for e in edges if e["rel_type"] == "BAO_GOM"]
    assert len(inv) == 1 and inv[0]["src_key"] == "group:cay_phan_xanh" and inv[0]["dst_key"] == "crop:mu_tat_trang"
