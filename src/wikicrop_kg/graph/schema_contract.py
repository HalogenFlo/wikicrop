"""Hợp đồng Schema quan hệ miền và bộ tự sửa trước khi xuất GraphBundle v5.3."""

from __future__ import annotations

from typing import Any

_CROP_SUBJ = ("CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong", "PhanLoaiSinhHoc", "TaiNguyenGen")

ALLOWED_DOMAIN_REL_SIGNATURES: frozenset[tuple[str, str, str]] = frozenset(
    {
        ("BAO_GOM", "NhomCay", "CayTrong"),
        ("BAO_GOM", "NhomCay", "PhanNhomGiong"),
        ("BAO_GOM", "NhomCay", "GiongCay"),
        ("BAO_GOM", "NhomCay", "PhanLoaiSinhHoc"),
        ("BAO_GOM", "CayTrong", "PhanNhomGiong"),
        ("BAO_GOM", "CayTrong", "GiongCay"),
        ("BAO_GOM", "CayTrong", "BoPhanCay"),
        ("BAO_GOM", "CayTrong", "GiaiDoanSinhTruong"),
        ("BAO_GOM", "PhanNhomGiong", "PhanNhomGiong"),
        ("BAO_GOM", "PhanNhomGiong", "GiongCay"),
        ("BAO_GOM", "GiongCay", "GiongCay"),
        ("BAO_GOM", "GiongCay", "BoPhanCay"),
        ("BAO_GOM", "PhanLoaiSinhHoc", "PhanLoaiSinhHoc"),
        ("BAO_GOM", "PhanLoaiSinhHoc", "PhanNhomGiong"),
        ("BAO_GOM", "PhanLoaiSinhHoc", "GiongCay"),
        ("BAO_GOM", "BoPhanCay", "BoPhanCay"),
        ("BAO_GOM", "DiaDanh", "DiaDanh"),
        ("BAO_GOM", "DieuKienMoiTruong", "DieuKienMoiTruong"),
        ("BAO_GOM", "GiaiDoanSinhTruong", "GiaiDoanSinhTruong"),
        ("BAO_GOM", "HoatChatDuongChat", "HoatChatDuongChat"),
        ("BAO_GOM", "SauBenh", "SauBenh"),
        ("BAO_GOM", "TacGiaDonVi", "TacGiaDonVi"),
        ("CO_BO_PHAN", "CayTrong", "BoPhanCay"),
        ("CO_BO_PHAN", "GiongCay", "BoPhanCay"),
        ("CO_BO_PHAN", "NhomCay", "BoPhanCay"),
        ("CO_BO_PHAN", "PhanNhomGiong", "BoPhanCay"),
        ("DAC_TRI_CHO", "SanPhamVatTu", "SauBenh"),
        ("DAC_TRI_CHO", "HoatChatDuongChat", "SauBenh"),
        ("THUOC_PHAN_LOAI", "CayTrong", "PhanLoaiSinhHoc"),
        ("THUOC_PHAN_LOAI", "GiongCay", "PhanLoaiSinhHoc"),
        ("THUOC_PHAN_LOAI", "NhomCay", "PhanLoaiSinhHoc"),
        ("THUOC_PHAN_LOAI", "PhanNhomGiong", "PhanLoaiSinhHoc"),
        ("THUOC_PHAN_LOAI", "SauBenh", "PhanLoaiSinhHoc"),
        ("TRUYEN_BOI", "SauBenh", "SauBenh"),
        ("CO_KY_CHU_PHU", "SauBenh", "CayTrong"),
        ("CO_KY_CHU_PHU", "SauBenh", "GiongCay"),
        ("CO_TRIEU_CHUNG", "SauBenh", "TrieuChung"),
        ("CO_TRIEU_CHUNG", "CayTrong", "TrieuChung"),
        ("CO_TRIEU_CHUNG", "GiongCay", "TrieuChung"),
        ("CO_TRIEU_CHUNG", "PhanNhomGiong", "TrieuChung"),
        ("GAY_HAI_TREN", "SauBenh", "BoPhanCay"),
        ("CHUA_HOAT_CHAT", "SanPhamVatTu", "HoatChatDuongChat"),
        ("CHUA_HOAT_CHAT", "CayTrong", "HoatChatDuongChat"),
        ("CHUA_HOAT_CHAT", "GiongCay", "HoatChatDuongChat"),
        ("CHUA_HOAT_CHAT", "PhanNhomGiong", "HoatChatDuongChat"),
        ("CHUA_HOAT_CHAT", "HoatChatDuongChat", "HoatChatDuongChat"),
        ("CUNG_CAP_DUONG_CHAT", "SanPhamVatTu", "HoatChatDuongChat"),
        ("CUNG_CAP_DUONG_CHAT", "HoatChatDuongChat", "HoatChatDuongChat"),
        ("CUNG_CAP_DUONG_CHAT", "CayTrong", "HoatChatDuongChat"),
        ("CUNG_CAP_DUONG_CHAT", "GiongCay", "HoatChatDuongChat"),
        ("CUNG_CAP_DUONG_CHAT", "PhanNhomGiong", "HoatChatDuongChat"),
        ("CUNG_CAP_DUONG_CHAT", "BoPhanCay", "HoatChatDuongChat"),
        ("CO_NGUON_GOC_TU", "HoatChatDuongChat", "HoatChatDuongChat"),
        ("TRUC_THUOC", "TacGiaDonVi", "TacGiaDonVi"),
        ("TRUC_THUOC", "DiaDanh", "DiaDanh"),
        ("KE_NHIEM", "GiongCay", "GiongCay"),
        ("KE_NHIEM", "CayTrong", "CayTrong"),
        ("LAM_GOC_GHEP_CHO", "CayTrong", "CayTrong"),
        ("LAM_GOC_GHEP_CHO", "CayTrong", "GiongCay"),
        ("LAM_GOC_GHEP_CHO", "GiongCay", "CayTrong"),
        ("LAM_GOC_GHEP_CHO", "GiongCay", "GiongCay"),
        ("LAM_GOC_GHEP_CHO", "GiongCay", "PhanNhomGiong"),
        ("HO_TRO_CHAN_GIO", "CayTrong", "CayTrong"),
        ("HO_TRO_CHAN_GIO", "GiongCay", "CayTrong"),
        ("HO_TRO_CHAN_GIO", "CayTrong", "GiongCay"),
        ("HO_TRO_CHAN_GIO", "GiongCay", "GiongCay"),
    }
    | {("CO_XUAT_XU_TU", s, "DiaDanh") for s in _CROP_SUBJ}
    | {("THICH_NGHI_TAI", s, "DiaDanh") for s in (*_CROP_SUBJ, "SauBenh")}
    | {("PHAT_SINH_TAI", "SauBenh", "DiaDanh")}
    | {("DUOC_CHON_TAO_BOI", s, "TacGiaDonVi") for s in ("CayTrong", "GiongCay", "PhanNhomGiong", "TaiNguyenGen")}
    | {("CO_TAI_NGUYEN_GEN", s, "TaiNguyenGen") for s in ("CayTrong", "GiongCay", "PhanNhomGiong", "PhanLoaiSinhHoc")}
    | {("CO_TAI_NGUYEN_GEN", "CayTrong", "PhanLoaiSinhHoc")}
    | {("DUNG_DE", s, "CongDungSanPham") for s in ("CayTrong", "GiongCay", "PhanNhomGiong", "PhanLoaiSinhHoc", "BoPhanCay", "HoatChatDuongChat", "SanPhamVatTu")}
    | {("KHANG", s, "SauBenh") for s in ("CayTrong", "GiongCay", "PhanNhomGiong", "PhanLoaiSinhHoc", "TaiNguyenGen")}
    | {("SU_DUNG_VAT_TU", s, d) for s in ("CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong") for d in ("SanPhamVatTu", "HoatChatDuongChat")}
    | {("NHIEM", s, "SauBenh") for s in ("CayTrong", "GiongCay", "PhanNhomGiong", "PhanLoaiSinhHoc")}
    | {("CHONG_CHIU", s, "SauBenh") for s in ("CayTrong", "GiongCay", "PhanNhomGiong", "PhanLoaiSinhHoc")}
    | {("BI_HAI_BOI", s, "SauBenh") for s in ("CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong", "PhanLoaiSinhHoc")}
    | {("THICH_HOP_VOI", s, "DieuKienMoiTruong") for s in ("CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong", "PhanLoaiSinhHoc", "SauBenh")}
    | {("THICH_HOP_VOI", "SauBenh", "GiaiDoanSinhTruong")}
    | {("CHIU_DUOC", s, "DieuKienMoiTruong") for s in ("CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong")}
    | {("NHAY_CAM_VOI", s, "DieuKienMoiTruong") for s in ("CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong", "SauBenh")}
    | {("CO_NGUON_GOC_TU", s, d) for s in _CROP_SUBJ for d in ("CayTrong", "GiongCay", "PhanNhomGiong", "PhanLoaiSinhHoc", "TaiNguyenGen")}
    | {("CO_NGUON_GOC_TU", "SauBenh", d) for d in ("SauBenh", "PhanLoaiSinhHoc")}
    | {("TIEN_HOA_TU", s, d) for s in _CROP_SUBJ for d in _CROP_SUBJ}
    | {("LAI_TAO_TU", s, d) for s in ("GiongCay", "CayTrong") for d in ("GiongCay", "CayTrong", "PhanNhomGiong", "PhanLoaiSinhHoc")}
    | {("CHON_LOC_TU", s, d) for s in ("GiongCay", "CayTrong") for d in ("GiongCay", "CayTrong", "PhanNhomGiong", "TaiNguyenGen")}
    | {("LUAN_CANH_VOI", s, d) for s in ("CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong") for d in ("CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong")}
    | {("XEN_CANH_VOI", s, d) for s in ("CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong") for d in ("CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong")}
    | {("DOI_CHUNG_VOI", s, d) for s in ("GiongCay", "CayTrong", "PhanNhomGiong") for d in ("GiongCay", "CayTrong", "PhanNhomGiong")}
    | {("DOI_CHUNG_VOI", "PhanLoaiSinhHoc", "PhanLoaiSinhHoc")}
    | {("CO_GIAI_DOAN", s, "GiaiDoanSinhTruong") for s in ("CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong")}
    | {("LIEN_QUAN_DEN", "HoatChatDuongChat", "HoatChatDuongChat")}
)

_LIEN_QUAN_ALLOWED_DST: frozenset[str] = frozenset({
    "CayTrong",
    "GiongCay",
    "NhomCay",
    "PhanNhomGiong",
    "PhanLoaiSinhHoc",
    "GiaiDoanSinhTruong",
    "DieuKienMoiTruong",
    "BoPhanCay",
    "HoatChatDuongChat",
    "SanPhamVatTu",
    "TrieuChung",
    "TinhTrang",
    "SauBenh",
    "DiaDanh",
    "CongDungSanPham",
    "TaiNguyenGen",
    "TacGiaDonVi",
})

_NON_DOMAIN_LABELS: frozenset[str] = frozenset({
    "TaiLieuNguon",
    "DoanVanBan",
    "TheLoaiWiki",
    "PhienChay",
    "QuanSatTinhTrang",
    "HuongDanDacTri",
    "BuocCanhTac",
    "CongDong",
})


def is_domain_rel_allowed(rel_type: str, src_label: str, dst_label: str) -> bool:
    """Kiểm tra cặp (rel_type, src_label, dst_label) cho cạnh giữa thực thể miền có hợp đồng hay không."""
    if src_label in _NON_DOMAIN_LABELS or dst_label in _NON_DOMAIN_LABELS:
        return True
    if (rel_type, src_label, dst_label) in ALLOWED_DOMAIN_REL_SIGNATURES:
        return True
    if rel_type == "LIEN_QUAN_DEN" and src_label in _CROP_SUBJ and dst_label in _LIEN_QUAN_ALLOWED_DST:
        return True
    if rel_type == "LIEN_QUAN_DEN" and src_label == "SauBenh" and dst_label in {"HoatChatDuongChat", "SanPhamVatTu", "BoPhanCay", "TrieuChung"}:
        return True
    return bool(rel_type == "LIEN_QUAN_DEN" and src_label == "PhanLoaiSinhHoc" and dst_label in {"BoPhanCay", "HoatChatDuongChat"})


def validate_bundle_edge_signatures(edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Trả về danh sách các cạnh miền vi phạm schema contract."""
    bad: list[dict[str, Any]] = []
    for e in edges:
        if not is_domain_rel_allowed(e["rel_type"], e["src_label"], e["dst_label"]):
            bad.append(e)
    return bad
