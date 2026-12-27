"""Capture authentic high-DPI Neo4j Browser screenshots from AuraDB for paper Figures 2 & 3."""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Any

from neo4j import GraphDatabase
from PIL import Image
from playwright.sync_api import Page, sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = REPO_ROOT / "paper" / "figures"
CREDS_FILE = REPO_ROOT / "Neo4j-99ccf254-Created-2026-12-14.txt"

VIEWPORT_W = 1400
VIEWPORT_H = 820
DPR = 3

PRIORITY_ORDER = [
    "QuanSatTinhTrang",
    "BuocCanhTac",
    "HuongDanDacTri",
    "GiongCay",
    "CayTrong",
    "PhanLoaiSinhHoc",
    "NhomCay",
    "PhanNhomGiong",
    "CongDong",
    "SauBenh",
    "TacGiaDonVi",
    "DiaDanh",
    "DieuKienMoiTruong",
    "SanPhamVatTu",
    "HoatChatDuongChat",
    "TinhTrang",
    "CongDungSanPham",
    "GiaiDoanSinhTruong",
    "TrieuChung",
    "BoPhanCay",
    "TaiNguyenGen",
    "DoanVanBan",
    "TaiLieuNguon",
    "PhienChay",
    "TheLoaiWiki",
    "DuKienNongHoc",
    "KhaiNiemMien",
    "ThucTheCayTrong",
    "BacGioi",
    "BacNganh",
    "BacLop",
    "BacBo",
    "BacHo",
    "BacPhanHo",
    "BacChi",
    "BacLoai",
    "BacDuoiLoai",
    "V_NhomCay",
    "V_CayTrong",
    "V_PhanNhom",
    "V_GiongCay",
    "V_DuKien",
    "V_SauBenh",
    "V_MoiTruong",
    "V_DiaDanh",
    "V_DoanVan",
    "V_BaiViet",
]


def _style(color: str, caption_prop: str, size: int = 37) -> dict[str, Any]:
    return {
        "color": color,
        "size": size,
        "captions": [{"type": "property", "captionKey": caption_prop}],
    }


REL_TYPES = [
    "BAO_GOM",
    "THUOC_PHAN_LOAI",
    "PHAN_LOAI_CAY",
    "TOM_TAT",
    "KHANG",
    "DUOC_CHON_TAO_BOI",
    "CO_XUAT_XU_TU",
    "THICH_HOP_VOI",
    "CO_QUAN_SAT",
    "CO_HUONG_DAN_DAC_TRI",
    "CO_BUOC_CANH_TAC",
    "CHUNG_MINH_BOI",
    "CO_DOAN_VAN",
    "THUOC_BAI_VIET",
    "TAO_BOI",
]

REL_STYLES: dict[str, dict[str, Any]] = {
    rel: {"color": "#334155", "width": 2, "captions": [{"type": "type"}]}
    for rel in REL_TYPES
}

NODE_STYLES: dict[str, dict[str, Any]] = {
    "QuanSatTinhTrang": _style("#FDE047", "trait_name", 34),
    "BuocCanhTac": _style("#FDBA74", "stage_name", 33),
    "HuongDanDacTri": _style("#FCA5A5", "fact_id", 33),
    "GiongCay": _style("#7DD3FC", "ten", 36),
    "CayTrong": _style("#6EE7B7", "ten", 36),
    "PhanLoaiSinhHoc": _style("#99F6E4", "ten", 34),
    "NhomCay": _style("#BFDBFE", "ten", 33),
    "PhanNhomGiong": _style("#C7D2FE", "ten", 33),
    "CongDong": _style("#DDD6FE", "ten", 34),
    "SauBenh": _style("#FDA4AF", "ten", 33),
    "TacGiaDonVi": _style("#C4B5FD", "ten", 33),
    "DiaDanh": _style("#A5F3FC", "ten", 33),
    "DieuKienMoiTruong": _style("#BEF264", "ten", 33),
    "SanPhamVatTu": _style("#E9D5FF", "ten", 33),
    "HoatChatDuongChat": _style("#BAE6FD", "ten", 33),
    "TinhTrang": _style("#FDE68A", "ten", 33),
    "CongDungSanPham": _style("#A7F3D0", "ten", 33),
    "GiaiDoanSinhTruong": _style("#FEF08A", "ten", 33),
    "TrieuChung": _style("#FECDD3", "ten", 33),
    "BoPhanCay": _style("#BBF7D0", "ten", 33),
    "TaiNguyenGen": _style("#DDD6FE", "ten", 33),
    "DoanVanBan": _style("#CBD5E1", "unit_id", 33),
    "TaiLieuNguon": _style("#FDBA74", "title", 34),
    "PhienChay": _style("#E2E8F0", "run_id", 33),
    "TheLoaiWiki": _style("#BFDBFE", "ten", 33),
    "DuKienNongHoc": _style("#FDE68A", "fact_id", 33),
    "KhaiNiemMien": _style("#BAE6FD", "ten", 33),
    "ThucTheCayTrong": _style("#A7F3D0", "ten", 34),
    "BacGioi": _style("#2563EB", "hien_thi", 88),
    "BacNganh": _style("#60A5FA", "hien_thi", 84),
    "BacLop": _style("#93C5FD", "hien_thi", 84),
    "BacBo": _style("#2DD4BF", "hien_thi", 80),
    "BacHo": _style("#5EEAD4", "hien_thi", 80),
    "BacPhanHo": _style("#99F6E4", "hien_thi", 80),
    "BacChi": _style("#A7F3D0", "hien_thi", 80),
    "BacLoai": _style("#FDE68A", "hien_thi", 80),
    "BacDuoiLoai": _style("#FED7AA", "hien_thi", 80),
    "V_NhomCay": _style("#60A5FA", "hien_thi", 84),
    "V_CayTrong": _style("#6EE7B7", "hien_thi", 82),
    "V_PhanNhom": _style("#C7D2FE", "hien_thi", 82),
    "V_GiongCay": _style("#7DD3FC", "hien_thi", 80),
    "V_DuKien": _style("#FDE047", "hien_thi", 84),
    "V_SauBenh": _style("#FDA4AF", "hien_thi", 80),
    "V_MoiTruong": _style("#BEF264", "hien_thi", 80),
    "V_DiaDanh": _style("#A5F3FC", "hien_thi", 80),
    "V_DoanVan": _style("#CBD5E1", "hien_thi", 80),
    "V_BaiViet": _style("#FDBA74", "hien_thi", 80),
}

QUERIES: list[dict[str, Any]] = [
    {
        "name": "shot_1_architecture_overview",
        "layout": "force",
        "open_nang_suat_details": False,
        "cypher": (
            "MATCH p1=(com:CongDong)-[:TOM_TAT]->(v:GiongCay {ten: 'Lúa ST25'})"
            "<-[:BAO_GOM]-(c:CayTrong {ten: 'Lúa'})-[:THUOC_PHAN_LOAI]->"
            "(sp:PhanLoaiSinhHoc {ten: 'Oryza sativa'}) "
            "WITH p1, v LIMIT 1 "
            "MATCH p2=(v)-[:KHANG]->(:SauBenh {ten: 'Bệnh đạo ôn'}), "
            "p3=(v)-[:DUOC_CHON_TAO_BOI]->(:TacGiaDonVi {ten: 'Hồ Quang Cua'}), "
            "p4=(v)-[:CO_XUAT_XU_TU]->(:DiaDanh {ten: 'Sóc Trăng'}) "
            "MATCH p5=(v)-[:CO_QUAN_SAT]->(obs:QuanSatTinhTrang {trait_name: 'Năng suất'})"
            "-[:CHUNG_MINH_BOI]->(:DoanVanBan {unit_id: 'u:62:0019'})<-[:CO_DOAN_VAN]-(:TaiLieuNguon), "
            "p6=(obs)-[:TAO_BOI]->(:PhienChay) "
            "MATCH p7=(v)-[:CO_HUONG_DAN_DAC_TRI]->(:HuongDanDacTri) "
            "RETURN p1, p2, p3, p4, p5, p6, p7 LIMIT 1"
        ),
    },
    {
        "name": "shot_2_upper_taxonomy_tree",
        "layout": "force",
        "open_nang_suat_details": False,
        "cypher": (
            "MATCH p=(:PhanLoaiSinhHoc {taxon_key: 'taxon:plantae'})"
            "-[:BAO_GOM]->(b:PhanLoaiSinhHoc {rank: 'Bo'})"
            "-[:BAO_GOM]->(:PhanLoaiSinhHoc {rank: 'Ho'})"
            "-[:BAO_GOM]->(:PhanLoaiSinhHoc {rank: 'Chi'})"
            "-[:BAO_GOM]->(sp:PhanLoaiSinhHoc {rank: 'Loai'})"
            "<-[:THUOC_PHAN_LOAI]-(c:CayTrong)-[:BAO_GOM]->(v:GiongCay) "
            "WHERE (b.ten = 'Poales' AND sp.ten = 'Oryza sativa' AND c.ten = 'Lúa' "
            "AND v.ten IN ['Lúa ST25', 'Nếp Tú Lệ']) "
            "OR (b.ten = 'Fabales' AND sp.ten = 'Glycine max' AND c.ten = 'Đậu tương' AND v.ten = 'DT99') "
            "RETURN p"
        ),
    },
    {
        "name": "shot_3_lower_variety_st25",
        "layout": "force",
        "open_nang_suat_details": True,
        "cypher": (
            "MATCH (v:GiongCay {ten: 'Lúa ST25'}) "
            "MATCH p1=(v)-[:DUOC_CHON_TAO_BOI|KHANG|CO_XUAT_XU_TU]->(m) "
            "MATCH p2=(v)-[:THICH_HOP_VOI]->(env:DieuKienMoiTruong) "
            "WHERE env.ten IN ['mặn', 'phèn'] "
            "MATCH p3=(v)-[:CO_QUAN_SAT]->(f:QuanSatTinhTrang)"
            "-[:CHUNG_MINH_BOI]->(u:DoanVanBan {unit_id: 'u:62:0019'})"
            "<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon) "
            "WHERE f.trait_name IN ['Thời gian sinh trưởng', 'Chiều cao cây', 'Năng suất'] "
            "RETURN p1, p2, p3"
        ),
    },
    {
        "name": "shot_4_taxonomy_hierarchy",
        "layout": "hierarchical",
        "open_nang_suat_details": False,
        "cypher": (
            "MATCH (g:PhanLoaiSinhHoc {rank: 'gioi', ten: 'Plantae'}) "
            "MATCH (g)-[:BAO_GOM]->(ng:PhanLoaiSinhHoc {rank: 'nganh', ten: 'Magnoliophyta'})"
            "-[:BAO_GOM]->(lp:PhanLoaiSinhHoc {rank: 'lop', ten: 'Dicotyledonae'})"
            "<-[:THUOC_PHAN_LOAI]-(kl:CayTrong {ten: 'Khoai lang'}) "
            "MATCH (g)-[:BAO_GOM]->(b1:PhanLoaiSinhHoc {rank: 'bo', ten: 'Solanales'})"
            "-[:BAO_GOM]->(h1:PhanLoaiSinhHoc {rank: 'ho', ten: 'Convolvulaceae'})"
            "-[:BAO_GOM]->(c1:PhanLoaiSinhHoc {rank: 'chi', ten: 'Ipomoea'})"
            "-[:BAO_GOM]->(sp1:PhanLoaiSinhHoc {rank: 'loai', ten: 'Ipomoea batatas'})"
            "<-[:THUOC_PHAN_LOAI]-(kl) "
            "MATCH (g)-[:BAO_GOM]->(b2:PhanLoaiSinhHoc {rank: 'bo', ten: 'Poales'})"
            "-[:BAO_GOM]->(h2:PhanLoaiSinhHoc {rank: 'ho', ten: 'Poaceae'})"
            "-[:BAO_GOM]->(c2:PhanLoaiSinhHoc {rank: 'chi', ten: 'Oryza'})"
            "-[:BAO_GOM]->(sp2:PhanLoaiSinhHoc {rank: 'loai', ten: 'Oryza sativa'})"
            "-[:BAO_GOM]->(dl2:PhanLoaiSinhHoc {rank: 'duoi_loai', ten: 'Oryza sativa subsp. indica'}) "
            "MATCH (lua:CayTrong {ten: 'Lúa'})-[:THUOC_PHAN_LOAI]->(sp2) "
            "MATCH (g)-[:BAO_GOM]->(b3:PhanLoaiSinhHoc {rank: 'bo', ten: 'Fabales'})"
            "-[:BAO_GOM]->(h3:PhanLoaiSinhHoc {rank: 'ho', ten: 'Fabaceae'})"
            "-[:BAO_GOM]->(ph3:PhanLoaiSinhHoc {rank: 'phan_ho', ten: 'Faboideae'})"
            "-[:BAO_GOM]->(c3:PhanLoaiSinhHoc {rank: 'chi', ten: 'Arachis'})"
            "-[:BAO_GOM]->(sp3:PhanLoaiSinhHoc {rank: 'loai', ten: 'Arachis hypogaea'})"
            "<-[:THUOC_PHAN_LOAI]-(lac:CayTrong {ten: 'Lạc'}) "
            "WITH g, ng, lp, kl, b1, h1, c1, sp1, b2, h2, c2, sp2, dl2, lua, b3, h3, ph3, c3, sp3, lac LIMIT 1 "
            "WITH apoc.create.vNode(['BacGioi'], {hien_thi: 'Giới: Plantae'}) AS vg, "
            "apoc.create.vNode(['BacNganh'], {hien_thi: 'Ngành: Ngọc lan'}) AS vng, "
            "apoc.create.vNode(['BacLop'], {hien_thi: 'Lớp: 2 lá mầm'}) AS vlp, "
            "apoc.create.vNode(['BacBo'], {hien_thi: 'Bộ: Solanales'}) AS vb1, "
            "apoc.create.vNode(['BacHo'], {hien_thi: 'Họ: Bìm bìm'}) AS vh1, "
            "apoc.create.vNode(['BacChi'], {hien_thi: 'Chi: Ipomoea'}) AS vc1, "
            "apoc.create.vNode(['BacLoai'], {hien_thi: 'Loài: I. batatas'}) AS vsp1, "
            "apoc.create.vNode(['V_CayTrong'], {hien_thi: 'Cây: Khoai lang'}) AS vkl, "
            "apoc.create.vNode(['BacBo'], {hien_thi: 'Bộ: Poales'}) AS vb2, "
            "apoc.create.vNode(['BacHo'], {hien_thi: 'Họ: Poaceae'}) AS vh2, "
            "apoc.create.vNode(['BacChi'], {hien_thi: 'Chi: Oryza'}) AS vc2, "
            "apoc.create.vNode(['BacLoai'], {hien_thi: 'Loài: O. sativa'}) AS vsp2, "
            "apoc.create.vNode(['BacDuoiLoai'], {hien_thi: 'Dưới loài: indica'}) AS vdl2, "
            "apoc.create.vNode(['V_CayTrong'], {hien_thi: 'Cây: Lúa'}) AS vlua, "
            "apoc.create.vNode(['BacBo'], {hien_thi: 'Bộ: Fabales'}) AS vb3, "
            "apoc.create.vNode(['BacHo'], {hien_thi: 'Họ: Fabaceae'}) AS vh3, "
            "apoc.create.vNode(['BacPhanHo'], {hien_thi: 'Phân họ: Faboideae'}) AS vph3, "
            "apoc.create.vNode(['BacChi'], {hien_thi: 'Chi: Arachis'}) AS vc3, "
            "apoc.create.vNode(['BacLoai'], {hien_thi: 'Loài: A. hypogaea'}) AS vsp3, "
            "apoc.create.vNode(['V_CayTrong'], {hien_thi: 'Cây: Lạc'}) AS vlac "
            "RETURN [vg, vng, vlp, vb1, vh1, vc1, vsp1, vkl, vb2, vh2, vc2, vsp2, vdl2, vlua, vb3, vh3, vph3, vc3, vsp3, vlac] AS nodes, "
            "[apoc.create.vRelationship(vg,'BAO_GOM',{},vng), apoc.create.vRelationship(vng,'BAO_GOM',{},vlp), "
            "apoc.create.vRelationship(vlp,'PHAN_LOAI_CAY',{},vkl), "
            "apoc.create.vRelationship(vg,'BAO_GOM',{},vb1), apoc.create.vRelationship(vb1,'BAO_GOM',{},vh1), "
            "apoc.create.vRelationship(vh1,'BAO_GOM',{},vc1), apoc.create.vRelationship(vc1,'BAO_GOM',{},vsp1), "
            "apoc.create.vRelationship(vsp1,'PHAN_LOAI_CAY',{},vkl), "
            "apoc.create.vRelationship(vg,'BAO_GOM',{},vb2), apoc.create.vRelationship(vb2,'BAO_GOM',{},vh2), "
            "apoc.create.vRelationship(vh2,'BAO_GOM',{},vc2), apoc.create.vRelationship(vc2,'BAO_GOM',{},vsp2), "
            "apoc.create.vRelationship(vsp2,'BAO_GOM',{},vdl2), apoc.create.vRelationship(vsp2,'PHAN_LOAI_CAY',{},vlua), "
            "apoc.create.vRelationship(vg,'BAO_GOM',{},vb3), apoc.create.vRelationship(vb3,'BAO_GOM',{},vh3), "
            "apoc.create.vRelationship(vh3,'BAO_GOM',{},vph3), apoc.create.vRelationship(vph3,'BAO_GOM',{},vc3), "
            "apoc.create.vRelationship(vc3,'BAO_GOM',{},vsp3), apoc.create.vRelationship(vsp3,'PHAN_LOAI_CAY',{},vlac)] AS rels"
        ),
    },
    {
        "name": "shot_5_agronomic_hierarchy",
        "layout": "hierarchical",
        "open_nang_suat_details": False,
        "cypher": (
            "MATCH (nhom:NhomCay {ten: 'Ngũ cốc'})-[:BAO_GOM]->(lua:CayTrong {ten: 'Lúa'}) "
            "MATCH (lua)-[:BAO_GOM]->(pn:PhanNhomGiong {ten: 'bộ giống lúa quốc gia'})-[:BAO_GOM]->(st24:GiongCay {ten: 'Lúa ST24'}) "
            "MATCH (lua)-[:BAO_GOM]->(st25:GiongCay {ten: 'Lúa ST25'}) "
            "MATCH (lua)-[:BAO_GOM]->(om:GiongCay {ten: 'Lúa OM5451'}) "
            "MATCH (st25)-[:KHANG]->(sb:SauBenh {ten: 'Bệnh đạo ôn'}) "
            "MATCH (st25)-[:THICH_HOP_VOI]->(env:DieuKienMoiTruong {ten: 'Mặn'}) "
            "MATCH (st25)-[:CO_XUAT_XU_TU]->(dd:DiaDanh {ten: 'Sóc Trăng'}) "
            "MATCH (st25)-[:CO_QUAN_SAT]->(obs:QuanSatTinhTrang {trait_name: 'Năng suất'})"
            "-[:CHUNG_MINH_BOI]->(u:DoanVanBan {unit_id: 'u:62:0019'})<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon {title: 'Lúa'}) "
            "WITH nhom, lua, pn, st24, st25, om, sb, env, dd, obs, u, doc LIMIT 1 "
            "WITH apoc.create.vNode(['V_NhomCay'], {hien_thi: 'Nhóm: Ngũ cốc'}) AS vnhom, "
            "apoc.create.vNode(['V_CayTrong'], {hien_thi: 'Cây: Lúa'}) AS vlua, "
            "apoc.create.vNode(['V_PhanNhom'], {hien_thi: 'Phân nhóm: QG'}) AS vpn, "
            "apoc.create.vNode(['V_GiongCay'], {hien_thi: 'Giống: ST24'}) AS vst24, "
            "apoc.create.vNode(['V_GiongCay'], {hien_thi: 'Giống: ST25'}) AS vst25, "
            "apoc.create.vNode(['V_GiongCay'], {hien_thi: 'Giống: OM5451'}) AS vom, "
            "apoc.create.vNode(['V_SauBenh'], {hien_thi: 'Bệnh: Đạo ôn'}) AS vsb, "
            "apoc.create.vNode(['V_MoiTruong'], {hien_thi: 'Đất: Mặn'}) AS venv, "
            "apoc.create.vNode(['V_DiaDanh'], {hien_thi: 'Sóc Trăng'}) AS vdd, "
            "apoc.create.vNode(['V_DuKien'], {hien_thi: '6,5-7,0 tấn/ha'}) AS vobs, "
            "apoc.create.vNode(['V_DoanVan'], {hien_thi: 'Đoạn trích gốc'}) AS vu, "
            "apoc.create.vNode(['V_BaiViet'], {hien_thi: 'Bài: Lúa'}) AS vdoc "
            "RETURN [vnhom, vlua, vpn, vst24, vst25, vom, vsb, venv, vdd, vobs, vu, vdoc] AS nodes, "
            "[apoc.create.vRelationship(vnhom,'BAO_GOM',{},vlua), "
            "apoc.create.vRelationship(vlua,'BAO_GOM',{},vpn), "
            "apoc.create.vRelationship(vpn,'BAO_GOM',{},vst24), "
            "apoc.create.vRelationship(vlua,'BAO_GOM',{},vst25), "
            "apoc.create.vRelationship(vlua,'BAO_GOM',{},vom), "
            "apoc.create.vRelationship(vst25,'KHANG',{},vsb), "
            "apoc.create.vRelationship(vst25,'THICH_HOP_VOI',{},venv), "
            "apoc.create.vRelationship(vst25,'CO_XUAT_XU_TU',{},vdd), "
            "apoc.create.vRelationship(vst25,'CO_QUAN_SAT',{},vobs), "
            "apoc.create.vRelationship(vobs,'CHUNG_MINH_BOI',{},vu), "
            "apoc.create.vRelationship(vu,'THUOC_BAI_VIET',{},vdoc)] AS rels"
        ),
    },
]


def load_neo4j_credentials() -> tuple[str, str, str, str]:
    """Read Neo4j AuraDB credentials from root .txt file or fallback Settings."""
    if CREDS_FILE.exists():
        cfg: dict[str, str] = {}
        for line in CREDS_FILE.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip()
        return (
            cfg["NEO4J_URI"],
            cfg["NEO4J_USERNAME"],
            cfg["NEO4J_PASSWORD"],
            cfg.get("NEO4J_DATABASE", "neo4j"),
        )
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from wikicrop_kg.config import Settings

    s = Settings()
    return s.neo4j_uri, s.neo4j_user, s.neo4j_password, s.neo4j_database


def _collect_graph_ids(val: Any, node_ids: set[str], rel_ids: set[str]) -> None:
    if val is None:
        return
    if isinstance(val, (list, tuple)):
        for sub in val:
            _collect_graph_ids(sub, node_ids, rel_ids)
        return
    if hasattr(val, "nodes") and hasattr(val, "relationships"):
        for n in val.nodes:
            node_ids.add(str(n.element_id))
        for r in val.relationships:
            rel_ids.add(str(r.element_id))
        return
    if hasattr(val, "labels"):
        node_ids.add(str(val.element_id))
    elif hasattr(val, "type") and hasattr(val, "element_id"):
        rel_ids.add(str(val.element_id))


def preverify_queries(uri: str, user: str, pwd: str, db: str, *, only: str = "") -> None:
    """Confirm each Cypher query returns expected non-empty subgraphs."""
    allowed = {x.strip() for x in only.split(",") if x.strip()} if only else set()
    driver = GraphDatabase.driver(uri, auth=(user, pwd))
    try:
        for item in QUERIES:
            if allowed and item["name"] not in allowed:
                continue
            res = driver.execute_query(item["cypher"], database_=db)
            node_ids: set[str] = set()
            rel_ids: set[str] = set()
            for rec in res.records:
                for val in rec.values():
                    _collect_graph_ids(val, node_ids, rel_ids)
            print(
                f"[preverify] {item['name']}: rows={len(res.records)}, "
                f"nodes={len(node_ids)}, rels={len(rel_ids)}"
            )
            if not node_ids:
                raise RuntimeError(f"Query returned 0 nodes: {item['name']}")
    finally:
        driver.close()


def _dismiss_spotlights(page: Page) -> None:
    for _ in range(5):
        if page.locator(".ndl-spotlight").count() > 0:
            btn = page.locator(".ndl-spotlight button").last
            if btn.count() > 0 and btn.is_visible():
                btn.click()
            else:
                page.keyboard.press("Escape")
            page.wait_for_timeout(300)


def _collapse_all_left_sidebars(page: Page) -> None:
    for lbl in ("Database overview", "Queries"):
        btn = page.locator(f'button[aria-label="{lbl}"]').first
        if btn.count() > 0 and btn.is_visible() and btn.get_attribute("aria-selected") == "true":
            btn.click()
            page.wait_for_timeout(250)


def _clear_frames(page: Page) -> None:
    while page.locator('button[aria-label="Remove frame"]').count() > 0:
        page.locator('button[aria-label="Remove frame"]').first.click()
        page.wait_for_timeout(250)


def _select_graph_layout(page: Page, layout_mode: str) -> None:
    layout_btn = page.locator('button[aria-label="Select layout"]').first
    if layout_btn.count() == 0 or not layout_btn.is_visible():
        return
    layout_btn.click()
    page.wait_for_timeout(350)
    label = "Hierarchical layout" if layout_mode == "hierarchical" else "Force-based layout"
    opt = page.get_by_text(label, exact=True).first
    if opt.count() > 0 and opt.is_visible():
        opt.click()
        page.wait_for_timeout(2000)
    else:
        page.keyboard.press("Escape")


def _connect_modal(page: Page, host: str, user: str, pwd: str) -> None:
    page.locator('input[name="hostname"]').fill(host)
    page.locator('input[name="username"]').fill(user)
    page.locator('input[name="password"]').fill(pwd)
    page.locator('button[data-testid="connection-form-submit"]').click()
    page.locator(".ndl-modal-root").wait_for(state="detached", timeout=20000)
    page.wait_for_timeout(1800)


def _open_nang_suat_node_details(page: Page) -> bool:
    """Locate the yellow 'Năng suất' node via search highlight, un-dim, and click it."""
    sbox = page.locator('input[placeholder*="Search graph"]').first
    if sbox.count() == 0:
        return False
    sbox.fill("6,5-7,0")
    page.wait_for_timeout(850)

    raw_png = page.screenshot()
    img = Image.open(io.BytesIO(raw_png)).convert("RGB")
    w, h = img.size
    pix = img.load()
    xs: list[int] = []
    ys: list[int] = []
    # Scan only inside graph canvas pane (left 58% of screen, below Graph tab bar)
    for py in range(int(h * 0.24), int(h * 0.90), 3):
        for px in range(int(w * 0.04), int(w * 0.58), 3):
            r, g, b = pix[px, py]
            if r > 235 and g > 205 and b < 115:
                xs.append(px)
                ys.append(py)

    # Clear search input WITHOUT pressing Escape (Escape exits fullscreen!)
    sbox.fill("")
    overview_hdr = page.get_by_text("Results overview").first
    if overview_hdr.count() > 0 and overview_hdr.is_visible():
        overview_hdr.click()
    page.wait_for_timeout(700)

    if not xs:
        print("[details] no yellow pixels found for Năng suất")
        return False

    cx = (sum(xs) / len(xs)) / float(DPR)
    cy = (sum(ys) / len(ys)) / float(DPR)
    print(f"[details] clicking Năng suất at ({cx:.1f}, {cy:.1f}) from {len(xs)} pixels")
    page.mouse.click(cx, cy)
    page.wait_for_timeout(1000)
    # Scroll Node details panel down so quantitative N-ary properties (gia_tri_min/max, raw_value, trait_name) are visible
    page.mouse.move(VIEWPORT_W * 0.80, VIEWPORT_H * 0.65)
    page.mouse.wheel(0, 260)
    page.wait_for_timeout(400)
    return page.get_by_text("trait_name").count() > 0


def _build_styling_payload() -> str:
    return json.dumps({
        "nodeStyles": json.dumps(NODE_STYLES),
        "relStyles": json.dumps(REL_STYLES),
        "stylingPriorityOrder": json.dumps(PRIORITY_ORDER),
        "_persist": json.dumps({"version": 1, "rehydrated": True}),
    })


def capture_screenshots(uri: str, user: str, pwd: str, *, only: str = "") -> None:
    """Drive Neo4j Browser via Playwright and save high-DPI PNG figures."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    host = uri.split("://", 1)[-1]
    styling_json = _build_styling_payload()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": VIEWPORT_W, "height": VIEWPORT_H},
            device_scale_factor=DPR,
            color_scheme="light",
        )
        context.add_init_script(
            f"""
            if (!sessionStorage.getItem('wikicrop_style_seeded')) {{
                localStorage.setItem('queryStylingSpotlightShown', 'true');
                localStorage.setItem('queryPinnedTabsTourShown', 'true');
                localStorage.setItem('nx.v1.nx.graphStyling', {json.dumps(styling_json)});
                sessionStorage.setItem('wikicrop_style_seeded', '1');
            }}
            """
        )
        page = context.new_page()
        page.goto("https://browser.neo4j.io/", wait_until="domcontentloaded", timeout=30000)
        page.wait_for_timeout(2800)

        _connect_modal(page, host, user, pwd)
        _dismiss_spotlights(page)

        # Persist full styling + priority order after AuraDB schema discovery, then reload cleanly
        page.evaluate(f"localStorage.setItem('nx.v1.nx.graphStyling', {json.dumps(styling_json)});")
        page.reload(wait_until="domcontentloaded", timeout=30000)
        page.wait_for_timeout(2800)
        if page.locator('input[name="password"]').count() > 0:
            _connect_modal(page, host, user, pwd)
        _dismiss_spotlights(page)
        _collapse_all_left_sidebars(page)

        allowed = {x.strip() for x in only.split(",") if x.strip()} if only else set()
        for item in QUERIES:
            if allowed and item["name"] not in allowed:
                continue
            _clear_frames(page)
            editor = page.locator(".cm-content").first
            editor.wait_for(state="visible", timeout=15000)
            editor.click()
            page.keyboard.press("Control+A")
            page.keyboard.press("Backspace")
            page.keyboard.insert_text(item["cypher"])
            page.wait_for_timeout(300)
            run_btn = page.locator('button[data-testid="run-button"]').first
            if run_btn.is_enabled():
                run_btn.click()
            else:
                page.keyboard.press("Control+Enter")

            page.locator("canvas").first.wait_for(state="visible", timeout=25000)
            page.wait_for_timeout(6800)

            _select_graph_layout(page, item["layout"])

            # For pure tree shots, collapse the right-hand Results overview panel ONLY if it is currently visible
            if item["name"] in ("shot_4_taxonomy_hierarchy", "shot_5_agronomic_hierarchy"):
                if page.get_by_text("Results overview").count() > 0 and page.get_by_text("Results overview").first.is_visible():
                    b = page.locator('button[aria-label="Toggle graph details panel"]').first
                    if b.count() > 0 and b.is_visible():
                        b.click()
                        page.wait_for_timeout(500)

            fs_btn = page.locator('button[aria-label="Enter full screen"]').first
            used_fullscreen = False
            if fs_btn.count() > 0 and fs_btn.is_visible():
                fs_btn.click()
                page.wait_for_timeout(700)
                used_fullscreen = True

            # Dump aria-labels inside frame only once for diagnostics if panel still open
            if item["name"] in ("shot_4_taxonomy_hierarchy", "shot_5_agronomic_hierarchy"):
                try:
                    labels = page.evaluate(
                        "Array.from(document.querySelectorAll('button[aria-label]')).map(b => b.getAttribute('aria-label'))"
                    )
                    print(f"[ui] buttons: {labels[:30]}")
                except Exception:
                    pass

            fit_btn = page.locator('button[aria-label="Zoom to fit"]').first
            if fit_btn.count() > 0 and fit_btn.is_visible():
                fit_btn.click()
                page.wait_for_timeout(1600)

            if item["name"] in ("shot_2_upper_taxonomy_tree",):
                zin_btn = page.locator('button[aria-label="Zoom in"]').first
                if zin_btn.count() > 0 and zin_btn.is_visible():
                    zin_btn.click()
                    page.wait_for_timeout(600)

            if item.get("open_nang_suat_details"):
                opened = _open_nang_suat_node_details(page)
                print(f"[details] {item['name']} opened={opened}")

            page.mouse.move(5, 5)
            page.wait_for_timeout(300)

            out_path = FIG_DIR / f"{item['name']}.png"
            page.screenshot(path=str(out_path))
            print(f"[captured] {out_path}")

            if used_fullscreen:
                exit_fs = page.locator('button[aria-label="Exit full screen"]').first
                if exit_fs.count() > 0 and exit_fs.is_visible():
                    exit_fs.click()
                    page.wait_for_timeout(400)

        browser.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-capture", action="store_true", help="Only verify AuraDB queries without Playwright")
    parser.add_argument("--only", default="", help="Optional query name filter")
    args = parser.parse_args()

    uri, user, pwd, db = load_neo4j_credentials()
    preverify_queries(uri, user, pwd, db, only=args.only)
    if not args.skip_capture:
        capture_screenshots(uri, user, pwd, only=args.only)


if __name__ == "__main__":
    main()
