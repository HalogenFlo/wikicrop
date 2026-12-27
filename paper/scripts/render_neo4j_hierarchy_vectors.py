"""Render crisp vector PDF (and 300 DPI PNG) hierarchy trees verified directly against Neo4j AuraDB."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from neo4j import GraphDatabase

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
FIG_DIR = REPO_ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CREDS_FILE = REPO_ROOT / "Neo4j-99ccf254-Created-2026-12-14.txt"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

TAXONOMY_CYPHER = (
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
    "RETURN count(*) AS ok"
)

AGRONOMIC_CYPHER = (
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
    "RETURN count(*) AS ok"
)


def load_neo4j_credentials() -> tuple[str, str, str, str]:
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


def verify_neo4j_subgraphs() -> None:
    uri, user, pwd, db = load_neo4j_credentials()
    driver = GraphDatabase.driver(uri, auth=(user, pwd))
    try:
        for name, cypher in [
            ("shot_4_taxonomy_hierarchy", TAXONOMY_CYPHER),
            ("shot_5_agronomic_hierarchy", AGRONOMIC_CYPHER),
        ]:
            res = driver.execute_query(cypher, database_=db)
            ok = int(res.records[0]["ok"]) if res.records else 0
            print(f"[verify] {name}: ok={ok}")
            if ok < 1:
                raise RuntimeError(f"Neo4j verification returned empty subgraph for {name}")
    finally:
        driver.close()


def _darken(hex_color: str, factor: float = 0.75) -> tuple[float, float, float]:
    r, g, b = mcolors.to_rgb(hex_color)
    return (r * factor, g * factor, b * factor)


def _draw_graph(
    nodes: dict[str, dict[str, Any]],
    edges: list[tuple[str, str]],
    *,
    radius: float,
    figsize: tuple[float, float],
    default_fontsize: float,
    out_stem: str,
) -> None:
    xs = [n["x"] for n in nodes.values()]
    ys = [n["y"] for n in nodes.values()]
    pad = radius + 0.14

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    for src, dst in edges:
        n1, n2 = nodes[src], nodes[dst]
        x1, y1 = n1["x"], n1["y"]
        x2, y2 = n2["x"], n2["y"]
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy)
        if dist <= 2 * radius:
            continue
        ux, uy = dx / dist, dy / dist
        start = (x1 + ux * (radius + 0.012), y1 + uy * (radius + 0.012))
        end = (x2 - ux * (radius + 0.018), y2 - uy * (radius + 0.018))
        arrow = FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=11.5,
            linewidth=1.18,
            color="#334155",
            shrinkA=0,
            shrinkB=0,
            zorder=2,
        )
        ax.add_patch(arrow)

    for info in nodes.values():
        color = info["color"]
        circle = Circle(
            (info["x"], info["y"]),
            radius=radius,
            facecolor=color,
            edgecolor=_darken(color, 0.72),
            linewidth=1.15,
            zorder=3,
        )
        ax.add_patch(circle)
        ax.text(
            info["x"],
            info["y"],
            info["label"],
            ha="center",
            va="center",
            fontsize=info.get("fontsize", default_fontsize),
            fontweight="semibold",
            color=info.get("text_color", "#0F172A"),
            linespacing=1.16,
            zorder=4,
        )

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    fig.savefig(FIG_DIR / f"{out_stem}.pdf", facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG_DIR / f"{out_stem}.png", dpi=300, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[saved] {out_stem}.pdf & {out_stem}.png")


def render_taxonomy_tree() -> None:
    nodes: dict[str, dict[str, Any]] = {
        "g": {"x": 2.00, "y": 6.60, "label": "Giới:\nPlantae", "color": "#2563EB", "text_color": "#FFFFFF", "fontsize": 8.6},
        "b_fab": {"x": 0.00, "y": 5.50, "label": "Bộ:\nFabales", "color": "#14B8A6", "text_color": "#FFFFFF"},
        "b_poa": {"x": 1.48, "y": 5.50, "label": "Bộ:\nPoales", "color": "#14B8A6", "text_color": "#FFFFFF"},
        "b_sol": {"x": 2.96, "y": 5.50, "label": "Bộ:\nSolanales", "color": "#14B8A6", "text_color": "#FFFFFF"},
        "ng": {"x": 4.24, "y": 5.50, "label": "Ngành:\nNgọc lan", "color": "#60A5FA"},
        "h_fab": {"x": 0.00, "y": 4.40, "label": "Họ:\nFabaceae", "color": "#2DD4BF"},
        "h_poa": {"x": 1.48, "y": 4.40, "label": "Họ:\nPoaceae", "color": "#2DD4BF"},
        "h_bim": {"x": 2.96, "y": 4.40, "label": "Họ:\nBìm bìm", "color": "#2DD4BF"},
        "lp": {"x": 4.24, "y": 4.40, "label": "Lớp:\n2 lá mầm", "color": "#93C5FD"},
        "ph_fab": {"x": 0.00, "y": 3.30, "label": "Phân họ:\nFaboideae", "color": "#99F6E4", "fontsize": 7.1},
        "c_ory": {"x": 1.48, "y": 3.30, "label": "Chi:\nOryza", "color": "#A7F3D0"},
        "c_ipo": {"x": 2.96, "y": 3.30, "label": "Chi:\nIpomoea", "color": "#A7F3D0"},
        "kl_top": {"x": 4.24, "y": 3.30, "label": "Cây:\nKhoai lang", "color": "#6EE7B7", "fontsize": 7.3},
        "c_ara": {"x": 0.00, "y": 2.20, "label": "Chi:\nArachis", "color": "#A7F3D0"},
        "sp_ory": {"x": 1.48, "y": 2.20, "label": "Loài:\nO. sativa", "color": "#FDE68A"},
        "sp_ipo": {"x": 2.96, "y": 2.20, "label": "Loài:\nI. batatas", "color": "#FDE68A"},
        "sp_ara": {"x": 0.00, "y": 1.10, "label": "Loài:\nA. hypogaea", "color": "#FDE68A", "fontsize": 6.8},
        "lua": {"x": 1.00, "y": 1.10, "label": "Cây:\nLúa", "color": "#6EE7B7"},
        "dl_ind": {"x": 1.98, "y": 1.10, "label": "Dưới loài:\nindica", "color": "#FED7AA", "fontsize": 7.1},
        "kl_bot": {"x": 2.96, "y": 1.10, "label": "Cây:\nKhoai lang", "color": "#6EE7B7", "fontsize": 7.3},
        "lac": {"x": 0.00, "y": 0.00, "label": "Cây:\nLạc", "color": "#6EE7B7"},
    }
    edges = [
        ("g", "b_fab"),
        ("g", "b_poa"),
        ("g", "b_sol"),
        ("g", "ng"),
        ("ng", "lp"),
        ("lp", "kl_top"),
        ("b_fab", "h_fab"),
        ("h_fab", "ph_fab"),
        ("ph_fab", "c_ara"),
        ("c_ara", "sp_ara"),
        ("sp_ara", "lac"),
        ("b_poa", "h_poa"),
        ("h_poa", "c_ory"),
        ("c_ory", "sp_ory"),
        ("sp_ory", "lua"),
        ("sp_ory", "dl_ind"),
        ("b_sol", "h_bim"),
        ("h_bim", "c_ipo"),
        ("c_ipo", "sp_ipo"),
        ("sp_ipo", "kl_bot"),
    ]
    _draw_graph(
        nodes,
        edges,
        radius=0.45,
        figsize=(5.5, 7.1),
        default_fontsize=7.9,
        out_stem="fig_neo4j_taxonomy_hierarchy",
    )


def render_agronomic_tree() -> None:
    nodes: dict[str, dict[str, Any]] = {
        "nhom": {"x": 2.20, "y": 6.20, "label": "Nhóm:\nNgũ cốc", "color": "#60A5FA"},
        "lua": {"x": 2.20, "y": 4.96, "label": "Cây:\nLúa", "color": "#6EE7B7"},
        "om": {"x": 0.96, "y": 3.72, "label": "Giống:\nOM5451", "color": "#7DD3FC"},
        "st25": {"x": 2.20, "y": 3.72, "label": "Giống:\nST25", "color": "#7DD3FC"},
        "pn": {"x": 4.48, "y": 3.72, "label": "Phân nhóm:\nQG", "color": "#C7D2FE", "fontsize": 7.6},
        "obs": {"x": 0.00, "y": 2.48, "label": "6,5–7,0\ntấn/ha", "color": "#FDE047"},
        "dd": {"x": 1.12, "y": 2.48, "label": "Sóc\nTrăng", "color": "#A5F3FC"},
        "env": {"x": 2.24, "y": 2.48, "label": "Đất:\nMặn", "color": "#BEF264"},
        "sb": {"x": 3.36, "y": 2.48, "label": "Bệnh:\nĐạo ôn", "color": "#FDA4AF"},
        "st24": {"x": 4.48, "y": 2.48, "label": "Giống:\nST24", "color": "#7DD3FC"},
        "u": {"x": 0.00, "y": 1.24, "label": "Đoạn trích\ngốc", "color": "#CBD5E1"},
        "doc": {"x": 0.00, "y": 0.00, "label": "Bài:\nLúa", "color": "#FDBA74"},
    }
    edges = [
        ("nhom", "lua"),
        ("lua", "om"),
        ("lua", "st25"),
        ("lua", "pn"),
        ("pn", "st24"),
        ("st25", "obs"),
        ("st25", "dd"),
        ("st25", "env"),
        ("st25", "sb"),
        ("obs", "u"),
        ("u", "doc"),
    ]
    _draw_graph(
        nodes,
        edges,
        radius=0.49,
        figsize=(5.6, 7.1),
        default_fontsize=8.3,
        out_stem="fig_neo4j_agronomic_hierarchy",
    )


def main() -> None:
    verify_neo4j_subgraphs()
    render_taxonomy_tree()
    render_agronomic_tree()


if __name__ == "__main__":
    main()
