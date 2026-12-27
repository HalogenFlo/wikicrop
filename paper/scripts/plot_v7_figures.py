"""Generate publication-grade Times New Roman vector PDF + 300 DPI PNG figures from verified WikiCrop-KG logs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SCRATCH = Path(r"C:\Users\Admin\.gemini\antigravity\brain\7242ee3e-b375-432f-bf3f-084db54efece\scratch")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.75,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Cohesive academic palette matching CTUJS TikZ architecture diagram
C_NAVY = "#1B365D"
C_TEAL = "#0F766E"
C_FOREST = "#15803D"
C_AMBER = "#D97706"
C_CORAL = "#C2410C"
C_SLATE = "#94A3B8"
C_DARK = "#334155"


def _fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def _fmt_pct(v: float, dec: int = 1) -> str:
    return f"{v:.{dec}f}%".replace(".", ",")


def plot_fig1_v7_graph_coverage() -> None:
    idx_dir = ROOT / "data" / "graphrag_index_v60"
    ents = [json.loads(ln) for ln in (idx_dir / "entities.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    facts = [json.loads(ln) for ln in (idx_dir / "facts.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    lbl_counts = Counter(e.get("sub_label") or e.get("label") for e in ents)
    top_labels = lbl_counts.most_common()
    labels_vi = {
        "TinhTrang": "Tính trạng",
        "GiaiDoanSinhTruong": "Giai đoạn sinh trưởng",
        "DieuKienMoiTruong": "Điều kiện môi trường",
        "SanPhamVatTu": "Vật tư BVTV / phân bón",
        "CongDungSanPham": "Công dụng sản phẩm",
        "GiongCay": "Giống cây",
        "DiaDanh": "Địa danh",
        "SauBenh": "Sâu bệnh",
        "BoPhanCay": "Bộ phận cây",
        "HoatChatDuongChat": "Hoạt chất / dưỡng chất",
        "PhanLoaiSinhHoc": "Phân loại sinh học",
        "PhanNhomGiong": "Phân nhóm giống",
        "TrieuChung": "Triệu chứng",
        "TacGiaDonVi": "Tác giả / đơn vị",
        "CayTrong": "Cây trồng",
        "TaiNguyenGen": "Tài nguyên gen",
        "NhomCay": "Nhóm cây",
    }
    tier23 = {"CayTrong", "GiongCay", "PhanNhomGiong", "NhomCay", "PhanLoaiSinhHoc"}

    cov_counts = Counter(e.get("coverage_status") for e in ents)
    fact_counts = Counter(f.get("fact_type") for f in facts)

    fig = plt.figure(figsize=(10.6, 4.65))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.42, 1.0], wspace=0.28)

    # Panel (a): 17 entity labels
    ax1 = fig.add_subplot(gs[0, 0])
    names = [labels_vi.get(k, k) for k, _ in reversed(top_labels)]
    vals = [v for _, v in reversed(top_labels)]
    colors = [C_NAVY if k in tier23 else C_TEAL for k, _ in reversed(top_labels)]
    bars = ax1.barh(names, vals, color=colors, edgecolor="none", height=0.70, zorder=3)
    ax1.set_title("(a) Phân bố 9.603 khái niệm theo 17 nhóm", pad=8)
    ax1.set_xlabel("Số lượng nút")
    ax1.set_xlim(0, max(vals) * 1.20)
    for b, v in zip(bars, vals, strict=True):
        ax1.text(v + 38, b.get_y() + b.get_height() / 2, _fmt_int(v), va="center", fontsize=8.0, color="#0F172A")
    ax1.grid(axis="x", linestyle="--", alpha=0.35, color=C_SLATE, zorder=0)
    ax1.legend(
        handles=[
            Patch(facecolor=C_NAVY, label="Phân loại & cây trồng (Tầng 2–3)"),
            Patch(facecolor=C_TEAL, label="Khái niệm chuyên ngành (Tầng 4)"),
        ],
        frameon=False,
        loc="lower right",
        fontsize=7.9,
    )

    # Panel (b) & (c): right stacked column
    gs_right = gs[0, 1].subgridspec(2, 1, hspace=0.52)

    ax2 = fig.add_subplot(gs_right[0, 0])
    cov_labels = ["Đủ dữ liệu", "Chỉ nhắc tên", "Nút rỗng"]
    cov_vals = [cov_counts["full"], cov_counts["mention_only"], cov_counts["stub_empty"]]
    b2 = ax2.bar(cov_labels, cov_vals, color=[C_FOREST, C_AMBER, C_SLATE], width=0.56, zorder=3)
    ax2.set_title("(b) Mức độ đầy đủ dữ liệu (9.603 khái niệm)", pad=7)
    ax2.set_ylabel("Số nút")
    ax2.set_ylim(0, max(cov_vals) * 1.28)
    total_e = sum(cov_vals)
    for b, v in zip(b2, cov_vals, strict=True):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v + 150,
            f"{_fmt_int(v)} ({_fmt_pct(v / total_e * 100)})",
            ha="center",
            fontsize=8.0,
            color="#0F172A",
        )
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color=C_SLATE, zorder=0)

    ax3 = fig.add_subplot(gs_right[1, 0])
    f_labels = ["Quan sát\ntính trạng", "Bước\ncanh tác", "Hướng dẫn\nđặc trị"]
    f_vals = [fact_counts["QuanSatTinhTrang"], fact_counts["BuocCanhTac"], fact_counts["HuongDanDacTri"]]
    total_f = sum(f_vals)
    b3 = ax3.bar(f_labels, f_vals, color=[C_NAVY, C_TEAL, C_CORAL], width=0.56, zorder=3)
    ax3.set_title("(c) Phân bố 14.204 dữ kiện có ngữ cảnh", pad=7)
    ax3.set_ylabel("Số dữ kiện")
    ax3.set_ylim(0, max(f_vals) * 1.28)
    for b, v in zip(b3, f_vals, strict=True):
        ax3.text(
            b.get_x() + b.get_width() / 2,
            v + 320,
            f"{_fmt_int(v)} ({_fmt_pct(v / total_f * 100)})",
            ha="center",
            fontsize=8.0,
            color="#0F172A",
        )
    ax3.grid(axis="y", linestyle="--", alpha=0.35, color=C_SLATE, zorder=0)

    fig.subplots_adjust(left=0.19, right=0.985, top=0.91, bottom=0.115)
    fig.savefig(FIG_DIR / "fig1_v7_graph_coverage.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(FIG_DIR / "fig1_v7_graph_coverage.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def crop_neo4j_screenshots() -> None:
    # Crop shot_2_upper_taxonomy_tree.png: keep 14-node dual-species taxonomy graph, drop browser chrome & zoom toolbar
    s2_path = FIG_DIR / "shot_2_upper_taxonomy_tree.png"
    if s2_path.is_file():
        im2 = Image.open(s2_path).convert("RGB")
        # Crop cleanly inside the pure canvas (y=725..2130 avoids top gray rule & bottom white footer bar)
        bg2 = im2.getpixel((100, 900))
        crop2 = im2.crop((180, 725, 2240, 2130))
        d2 = ImageDraw.Draw(crop2)
        # Mask small bottom-right zoom toolbar inside cropped coordinates
        d2.rectangle((1640, 1255, 2060, 1405), fill=bg2)
        crop2.save(FIG_DIR / "fig_neo4j_taxonomy_crop.png", dpi=(300, 300))

    # Crop shot_3_lower_variety_st25.png: keep 13-node Lúa ST25 graph + right property inspector table
    s3_path = FIG_DIR / "shot_3_lower_variety_st25.png"
    if s3_path.is_file():
        im3 = Image.open(s3_path).convert("RGB")
        bg3 = im3.getpixel((700, 900))
        crop3 = im3.crop((640, 725, 3555, 2090))
        d3 = ImageDraw.Draw(crop3)
        # Mask small bottom-right zoom toolbar + tiny bottom checkmark inside graph pane
        d3.rectangle((1180, 1255, 1740, 1365), fill=bg3)
        crop3.save(FIG_DIR / "fig_neo4j_st25_fact_crop.png", dpi=(300, 300))


def plot_fig2_v7_retrieval_benchmark() -> None:
    eval_blind = json.loads((ROOT / "data" / "runs" / "eval_v70_benchmark_v2_1_codex_judge.json").read_text(encoding="utf-8"))
    sealed = json.loads((ROOT / "tests" / "eval_v7" / "sealed_eval_report.json").read_text(encoding="utf-8"))
    post = json.loads((ROOT / "data" / "runs" / "eval_v70_postpatch_620.json").read_text(encoding="utf-8"))

    # Panel (a): Blind cross-model evaluation (n = 120) including overall total
    held = eval_blind.get("v70_held_out_test_120") or eval_blind.get("held_out_summary") or {}
    vec_sec = held.get("vector_only", {})
    hyb_sec = held.get("hybrid", {})
    vec_h = vec_sec.get("by_hop", {})
    hyb_h = hyb_sec.get("by_hop", {})

    hops = ["1-hop", "2-hop", "3-hop", "adversarial"]
    hop_labels = ["1 bước\n(n=35)", "2 bước\n(n=30)", "3 bước\n(n=30)", "Câu bẫy\n(n=15)", "Toàn tập\n(n=120)"]
    vec_vals = [float(vec_h[h]["judge_pass_rate"]) * 100 for h in hops] + [float(vec_sec["judge_pass_rate_ci"]["mean"]) * 100]
    hyb_vals = [float(hyb_h[h]["judge_pass_rate"]) * 100 for h in hops] + [float(hyb_sec["judge_pass_rate_ci"]["mean"]) * 100]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1), gridspec_kw={"width_ratios": [1.08, 1.0]})

    x = np.arange(len(hop_labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, vec_vals, w, label="Thuần vector", color=C_SLATE, zorder=3)
    b2 = ax1.bar(x + w / 2, hyb_vals, w, label="Truy xuất lai (đồ thị + vector)", color=C_NAVY, zorder=3)
    ax1.axvline(3.5, color=C_DARK, linestyle=":", linewidth=0.9, alpha=0.65, zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(hop_labels, fontsize=8.3)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Tỷ lệ trả lời đạt (%)")
    ax1.set_title("(a) Tỷ lệ trả lời đạt chấm mù (n = 120)", pad=20)
    ax1.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.00),
        ncol=2,
        fontsize=8.0,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color=C_SLATE, zorder=0)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax1.text(
            b.get_x() + b.get_width() / 2,
            h + 1.8,
            _fmt_pct(h, 1),
            ha="center",
            va="bottom",
            fontsize=6.9,
            color="#0F172A",
        )

    # Panel (b): Horizontal grouped bar chart for sealed 2-layer gate (n = 620)
    l1 = sealed["sealed_test_layer1_e5_only"]
    full = sealed["sealed_test_full_two_layer_gate"]
    pf = post["sealed_test_full_two_layer_gate"]
    thr = post.get("thresholds_read_only", {})
    ood_min = str(thr.get("ood_min_e5", 0.86)).replace(".", ",")
    ood_margin = str(thr.get("ood_contrast_margin_e5", 0.005)).replace(".", ",")

    # Order bottom-to-top so "Tổng ngoài miền" sits at the top
    cats_h = [
        "Từ chối nhầm\n(n=310)",
        "Xa ngoài miền\n(n=74)",
        "Cận ngoài miền\n(n=236)",
        "Tổng ngoài miền\n(n=310)",
    ]
    l1_vals = [l1["id_frr"] * 100, 43 / 74 * 100, 180 / 236 * 100, l1["ood_trr"] * 100]
    full_vals = [full["id_frr"] * 100, full["far_ood_trr"] * 100, full["near_ood_trr"] * 100, full["ood_trr"] * 100]
    post_vals = [pf["id_frr"] * 100, pf["far_ood_trr"] * 100, pf["near_ood_trr"] * 100, pf["ood_trr"] * 100]

    y = np.arange(len(cats_h))
    bh = 0.255
    hb1 = ax2.barh(y + bh, l1_vals, bh, label="Bước 1 ban đầu (0,85 / 0,0)", color=C_AMBER, zorder=3)
    hb2 = ax2.barh(y, full_vals, bh, label="Hai bước ban đầu (0,85 / 0,0)", color=C_TEAL, zorder=3)
    hb3 = ax2.barh(y - bh, post_vals, bh, label=f"Hai bước + chiếu R2 ({ood_min} / {ood_margin})", color=C_NAVY, zorder=3)
    ax2.set_yticks(y)
    ax2.set_yticklabels(cats_h, fontsize=8.3)
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Tỷ lệ (%)")
    ax2.set_title("(b) Cổng từ chối hai bước trên tập niêm phong (n = 620)", pad=28)
    ax2.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.46, 1.00),
        ncol=2,
        fontsize=7.3,
        columnspacing=0.9,
        handlelength=1.4,
    )
    ax2.grid(axis="x", linestyle="--", alpha=0.35, color=C_SLATE, zorder=0)
    for b in list(hb1) + list(hb2) + list(hb3):
        val = b.get_width()
        fmt = _fmt_pct(val, 2) if val < 5 else _fmt_pct(val, 1)
        ax2.text(
            val + 1.3,
            b.get_y() + b.get_height() / 2,
            fmt,
            va="center",
            ha="left",
            fontsize=7.5,
            color="#0F172A",
        )

    fig.tight_layout(w_pad=2.5)
    fig.savefig(FIG_DIR / "fig2_v7_retrieval_benchmark.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(FIG_DIR / "fig2_v7_retrieval_benchmark.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def plot_fig3_v7_qa_convergence() -> None:
    rounds = [1, 2, 3, 4, 5]
    passed: list[int] = []
    p50: list[float] = []
    p95: list[float] = []
    for r in rounds:
        d = json.loads((SCRATCH / f"qa_loop_round_{r}.json").read_text(encoding="utf-8"))
        passed.append(int(d["passed"]))
        p50.append(float(d["latency_p50_ms"]) / 1000.0)
        p95.append(float(d["latency_p95_ms"]) / 1000.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.65))

    x = np.arange(len(rounds))
    bar_colors = [C_AMBER, C_TEAL, C_FOREST, C_FOREST, C_FOREST]
    bars = ax1.bar(x, [p / 40.0 * 100 for p in passed], width=0.52, color=bar_colors, zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Vòng {r}" if r < 5 else "Vòng 5\n(kiểm chứng)" for r in rounds], fontsize=8.4)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Tỷ lệ đạt (%)")
    ax1.set_title("(a) Hội tụ kiểm thử tự do 40 câu (12 tình huống)", pad=8)
    ax1.axhline(100, color=C_DARK, linestyle=":", linewidth=0.9, alpha=0.7, zorder=2)
    for b, cnt in zip(bars, passed, strict=True):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 2.2,
            f"{cnt}/40\n({_fmt_pct(cnt / 40.0 * 100)})",
            ha="center",
            va="bottom",
            fontsize=7.9,
            color="#0F172A",
        )
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color=C_SLATE, zorder=0)

    ax2.fill_between(rounds, p50, p95, color=C_NAVY, alpha=0.08, zorder=1, label="Khoảng phân vị p50–p95")
    ax2.plot(rounds, p50, marker="o", linewidth=2.0, markersize=5.5, color=C_NAVY, label="Độ trễ trung vị (p50)", zorder=3)
    ax2.plot(rounds, p95, marker="s", linewidth=2.0, markersize=5.5, linestyle="--", color=C_CORAL, label="Độ trễ phân vị 95 (p95)", zorder=3)
    for r, v50, v95 in zip(rounds, p50, p95, strict=True):
        ax2.text(
            r,
            v50 - 0.55,
            f"{v50:.2f} s".replace(".", ","),
            ha="center",
            va="center",
            fontsize=7.7,
            color=C_NAVY,
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
        )
        ax2.text(
            r,
            v95 + 0.42,
            f"{v95:.2f} s".replace(".", ","),
            ha="center",
            va="center",
            fontsize=7.7,
            color=C_CORAL,
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
        )
    ax2.set_xticks(rounds)
    ax2.set_xticklabels([f"Vòng {r}" if r < 5 else "Vòng 5\n(kiểm chứng)" for r in rounds], fontsize=8.4)
    ax2.set_ylim(0, 7.2)
    ax2.set_ylabel("Thời gian phản hồi (giây)")
    ax2.set_title("(b) Độ trễ phản hồi trên CPU", pad=8)
    ax2.legend(frameon=False, loc="upper left", fontsize=7.8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color=C_SLATE, zorder=0)

    fig.tight_layout(w_pad=2.5)
    fig.savefig(FIG_DIR / "fig3_v7_qa_convergence.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(FIG_DIR / "fig3_v7_qa_convergence.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate publication-grade CTUJS figures for WikiCrop-KG.")
    parser.add_argument("--only", choices=["all", "fig1", "crop", "fig2", "fig3"], default="all")
    args = parser.parse_args()
    if args.only in ("all", "fig1"):
        plot_fig1_v7_graph_coverage()
    if args.only in ("all", "crop"):
        crop_neo4j_screenshots()
    if args.only in ("all", "fig2"):
        plot_fig2_v7_retrieval_benchmark()
    if args.only in ("all", "fig3"):
        plot_fig3_v7_qa_convergence()
    print(f"Generated figures ({args.only}) successfully.")
