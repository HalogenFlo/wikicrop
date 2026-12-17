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

VIEWPORT_W = 1200
VIEWPORT_H = 740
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


def preverify_queries(uri: str, user: str, pwd: str, db: str) -> None:
    """Confirm each Cypher query returns expected non-empty subgraphs."""
    driver = GraphDatabase.driver(uri, auth=(user, pwd))
    try:
        for item in QUERIES:
            res = driver.execute_query(item["cypher"], database_=db)
            node_ids: set[str] = set()
            rel_ids: set[str] = set()
            for rec in res.records:
                for val in rec.values():
                    if val is None:
                        continue
                    for n in getattr(val, "nodes", []):
                        node_ids.add(n.element_id)
                    for r in getattr(val, "relationships", []):
                        rel_ids.add(r.element_id)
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

        for item in QUERIES:
            if only and item["name"] != only:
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

            fs_btn = page.locator('button[aria-label="Enter full screen"]').first
            used_fullscreen = False
            if fs_btn.count() > 0 and fs_btn.is_visible():
                fs_btn.click()
                page.wait_for_timeout(700)
                used_fullscreen = True

            fit_btn = page.locator('button[aria-label="Zoom to fit"]').first
            if fit_btn.count() > 0 and fit_btn.is_visible():
                fit_btn.click()
                page.wait_for_timeout(1600)

            if item["name"] == "shot_2_upper_taxonomy_tree":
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
    preverify_queries(uri, user, pwd, db)
    if not args.skip_capture:
        capture_screenshots(uri, user, pwd, only=args.only)


if __name__ == "__main__":
    main()
