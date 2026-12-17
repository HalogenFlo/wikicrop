import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"c:\Users\Admin\Desktop\wikicrop")
RUNS = ROOT / "data" / "runs"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = ["DejaVu Sans", "Segoe UI", "Arial"]
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["axes.edgecolor"] = "#94A3B8"
plt.rcParams["axes.linewidth"] = 0.85

metrics = json.loads((RUNS / "wikicrop-run-v5.4_metrics.json").read_text(encoding="utf-8"))
det_matrix = json.loads((RUNS / "eval_v54_benchmark_v2_1_deterministic.json").read_text(encoding="utf-8"))
codex_judge = json.loads((RUNS / "eval_v54_benchmark_v2_1_codex_judge.json").read_text(encoding="utf-8"))

LABEL_VI_MAP = {
    "QuanSatTinhTrang": "Quan sát tính trạng",
    "BuocCanhTac": "Bước kỹ thuật canh tác",
    "TinhTrang": "Tính trạng nông học",
    "DieuKienMoiTruong": "Điều kiện môi trường",
    "CongDungSanPham": "Công dụng & sản phẩm",
    "GiongCay": "Giống cây trồng",
    "SanPhamVatTu": "Vật tư nông nghiệp",
    "GiaiDoanSinhTruong": "Giai đoạn sinh trưởng",
    "DiaDanh": "Địa danh canh tác",
    "HuongDanDacTri": "Hướng dẫn đặc trị",
    "SauBenh": "Sâu bệnh & dịch hại",
    "TrieuChung": "Triệu chứng bệnh",
    "HoatChatDuongChat": "Hoạt chất & dưỡng chất",
    "TacGiaDonVi": "Tác giả & đơn vị",
    "PhanLoaiSinhHoc": "Phân loại sinh học",
    "PhanNhomGiong": "Phân nhóm giống",
    "CayTrong": "Cây trồng",
    "BoPhanCay": "Bộ phận cây",
    "TaiNguyenGen": "Tài nguyên gen",
    "NhomCay": "Nhóm cây nông học",
}


def save_both(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
        print("SAVED:", out.name, "bytes:", out.stat().st_size)
    plt.close(fig)


def get_taxon_ranks() -> Counter[str]:
    ranks: Counter[str] = Counter()
    ent_path = ROOT / "data" / "graphrag_index_v54" / "entities.jsonl"
    with ent_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("label") == "PhanLoaiSinhHoc":
                k = obj["entity_key"]
                if k == "taxon:plantae":
                    ranks["gioi"] += 1
                else:
                    parts = k.split(":")
                    ranks[parts[1] if len(parts) >= 3 else "other"] += 1
    return ranks


def make_fig1() -> None:
    ranks = get_taxon_ranks()
    labels_data = metrics["labels"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5), gridspec_kw={"width_ratios": [1.0, 1.22]})
    fig.patch.set_facecolor("#FFFFFF")

    tiers = [
        ("Giới (Plantae)", ranks.get("gioi", 1)),
        ("Bộ thực vật", ranks.get("bo", 0)),
        ("Họ thực vật", ranks.get("ho", 0)),
        ("Chi thực vật", ranks.get("chi", 0)),
        ("Loài thực vật", ranks.get("loai", 0)),
        ("Cây trồng", labels_data["CayTrong"]),
        ("Giống cây trồng", labels_data["GiongCay"]),
    ]
    y_pos = np.arange(len(tiers))
    vals = [t[1] for t in tiers]
    colors = ["#0F766E", "#0284C7", "#2563EB", "#4F46E5", "#7C3AED", "#D97706", "#059669"]

    bars = ax1.barh(y_pos, vals, color=colors, height=0.62, zorder=3)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(vals) * 1.22)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([t[0] for t in tiers], fontsize=9.0, color="#0F172A")
    ax1.set_xlabel("Số lượng nút trong đồ thị", fontsize=9.3, fontweight="bold", color="#1E293B")
    ax1.set_title("(a) Phân cấp Sinh học đến Giống cây trồng (Liên thông 100%)", fontsize=9.9, fontweight="bold", pad=10, color="#0F172A")
    ax1.grid(axis="x", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for b, v in zip(bars, vals):
        ax1.text(v + 14, b.get_y() + b.get_height() / 2, f"{v:,}".replace(",", "."), va="center", ha="left", fontsize=9.0, fontweight="bold", color="#0F172A")

    top12 = sorted(labels_data.items(), key=lambda x: x[1], reverse=True)[:12]
    y2 = np.arange(len(top12))
    v2 = [x[1] for x in top12]
    nary_set = {"QuanSatTinhTrang", "BuocCanhTac", "HuongDanDacTri"}
    c2 = ["#D97706" if k in nary_set else "#0284C7" for k, _ in top12]

    bars2 = ax2.barh(y2, v2, color=c2, height=0.64, zorder=3)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(v2) * 1.22)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([LABEL_VI_MAP.get(k, k) for k, _ in top12], fontsize=8.6, color="#0F172A")
    ax2.set_xlabel("Số lượng nút", fontsize=9.3, fontweight="bold", color="#1E293B")
    ax2.set_title("(b) 12 Nhóm Thực thể (Xanh) và Dữ kiện Đa ngôi (Cam) Lớn nhất", fontsize=9.9, fontweight="bold", pad=10, color="#0F172A")
    ax2.grid(axis="x", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for b, v in zip(bars2, v2):
        ax2.text(v + 190, b.get_y() + b.get_height() / 2, f"{v:,}".replace(",", "."), va="center", ha="left", fontsize=8.6, fontweight="bold", color="#0F172A")

    fig.tight_layout(pad=1.5)
    save_both(fig, "fig1_graph_structure")


def make_fig2() -> None:
    ho = codex_judge["v54_held_out_test_120"]
    vec = ho["vector_only"]
    hyb = ho["hybrid"]
    p_val = codex_judge["v54_held_out_paired_stats"]["all_120_hybrid_vs_vector_only"]["p_value_mcnemar"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.7), gridspec_kw={"width_ratios": [1.12, 1.08]})
    fig.patch.set_facecolor("#FFFFFF")

    hop_order = [
        ("1-hop", "1 bước\n(n=35)"),
        ("2-hop", "2 bước\n(n=30)"),
        ("3-hop", "3 bước\n(n=30)"),
        ("global", "Toàn cục\n(n=10)"),
        ("adversarial", "Câu bẫy\n(n=15)"),
    ]
    vec_vals_a = [vec["by_hop"][k]["judge_pass_rate"] * 100 for k, _ in hop_order] + [
        vec["judge_pass_rate_ci"]["mean"] * 100
    ]
    hyb_vals_a = [hyb["by_hop"][k]["judge_pass_rate"] * 100 for k, _ in hop_order] + [
        hyb["judge_pass_rate_ci"]["mean"] * 100
    ]
    x_a = np.arange(len(hop_order) + 1)
    lbls_a = [lbl for _, lbl in hop_order] + ["Tổng hợp\n(n=120)"]

    w = 0.35
    b1a = ax1.bar(
        x_a - w / 2 - 0.02,
        vec_vals_a,
        width=w,
        label=f"Vector thuần túy ({vec_vals_a[-1]:.2f}%)".replace(".", ","),
        color="#94A3B8",
        zorder=3,
    )
    b2a = ax1.bar(
        x_a + w / 2 + 0.02,
        hyb_vals_a,
        width=w,
        label=f"Truy xuất Lai WikiCrop-KG ({hyb_vals_a[-1]:.2f}%, p={p_val:.5f})".replace(".", ","),
        color="#0D9488",
        zorder=3,
    )
    ax1.axvline(4.5, color="#64748B", linestyle=":", linewidth=1.0)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Tỷ lệ Đạt Đánh giá Chấm mù (%)", fontsize=9.2, fontweight="bold", color="#1E293B")
    ax1.set_title("(a) Tỷ lệ Đạt theo Độ phức tạp Truy vấn (Tập kiểm tra, n=120)", fontsize=9.8, fontweight="bold", pad=10, color="#0F172A")
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(lbls_a, fontsize=8.1, color="#1E293B")
    ax1.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.6)

    for b, v1, _ in zip(b1a, vec_vals_a, hyb_vals_a):
        ax1.text(b.get_x() + b.get_width() / 2, v1 + 1.8, f"{v1:.1f}%".replace(".", ","), ha="center", va="bottom", fontsize=6.8, color="#475569", fontweight="bold")
    for b, v1, v2 in zip(b2a, vec_vals_a, hyb_vals_a):
        y_off = 8.5 if abs(v2 - v1) < 2.5 else 1.8
        ax1.text(b.get_x() + b.get_width() / 2, v2 + y_off, f"{v2:.1f}%".replace(".", ","), ha="center", va="bottom", fontsize=6.9, color="#0F766E", fontweight="bold")

    v_sr = vec["safe_refusal_metrics"]
    h_sr = hyb["safe_refusal_metrics"]
    metrics_b = [
        ("Trong kho\n(n=105)", vec["in_corpus_pass_rate_ci"]["mean"] * 100, hyb["in_corpus_pass_rate_ci"]["mean"] * 100),
        ("Điểm đúng\n(quy đổi %)", vec["mean_correctness_1_5"] * 20, hyb["mean_correctness_1_5"] * 20),
        ("Độ trung\nthực", vec["mean_faithfulness"] * 100, hyb["mean_faithfulness"] * 100),
        ("Không từ\nchối nhầm", (1.0 - v_sr["false_refusal_rate"]) * 100, (1.0 - h_sr["false_refusal_rate"]) * 100),
        ("F1 từ chối\nan toàn", v_sr["safe_refusal_f1"] * 100, h_sr["safe_refusal_f1"] * 100),
        ("F1 cân bằng\nAT - HD", v_sr["balanced_refusal_utility_f1"] * 100, h_sr["balanced_refusal_utility_f1"] * 100),
    ]
    x_b = np.arange(len(metrics_b))
    v_vals = [m[1] for m in metrics_b]
    g_vals = [m[2] for m in metrics_b]

    b1b = ax2.bar(x_b - w / 2 - 0.02, v_vals, width=w, label="Vector thuần túy", color="#94A3B8", zorder=3)
    b2b = ax2.bar(x_b + w / 2 + 0.02, g_vals, width=w, label="Truy xuất Lai WikiCrop-KG", color="#2563EB", zorder=3)

    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Chỉ số Quy đổi (%)", fontsize=9.2, fontweight="bold", color="#1E293B")
    ax2.set_title("(b) Chất lượng Câu trả lời và Độ an toàn Từ chối (n=120)", fontsize=9.8, fontweight="bold", pad=10, color="#0F172A")
    ax2.set_xticks(x_b)
    ax2.set_xticklabels([m[0] for m in metrics_b], fontsize=7.9, color="#1E293B")
    ax2.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.8)

    for b, v1, _ in zip(b1b, v_vals, g_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v1 + 1.8, f"{v1:.1f}%".replace(".", ","), ha="center", va="bottom", fontsize=6.8, color="#475569", fontweight="bold")
    for b, v1, v2 in zip(b2b, v_vals, g_vals):
        y_off = 8.0 if abs(v2 - v1) < 3.5 else 1.8
        ax2.text(b.get_x() + b.get_width() / 2, v2 + y_off, f"{v2:.1f}%".replace(".", ","), ha="center", va="bottom", fontsize=6.9, color="#1D4ED8", fontweight="bold")

    fig.tight_layout(pad=1.5)
    for old_name in (
        "fig2_qa28_evaluation.pdf",
        "fig3_multihop_ablation.pdf",
        "fig2_b300_live_overview.pdf",
        "fig3_b300_categories_ablation.pdf",
        "fig2_v54_v21_judge_overview.pdf",
        "fig2_v54_v21_judge_overview.png",
        "fig3_v54_v21_categories_matrix.pdf",
        "fig3_v54_v21_categories_matrix.png",
    ):
        old_p = FIG_DIR / old_name
        if old_p.exists():
            old_p.unlink()
    save_both(fig, "fig2_judge_overview")


def make_fig3() -> None:
    ho = codex_judge["v54_held_out_test_120"]
    v_cat = ho["vector_only"]["by_category"]
    h_cat = ho["hybrid"]["by_category"]

    cats_order = [
        ("1-hop_xuat_xu_chon_tao", "1 bước: Xuất xứ & chọn tạo (10)"),
        ("1-hop_phan_loai_nhom", "1 bước: Phân loại & nhóm cây (7)"),
        ("1-hop_tinh_trang_dinh_luong", "1 bước: Đặc tính định lượng (9)"),
        ("1-hop_canh_tac_thoi_vu_bon_phan", "1 bước: Thời vụ & bón phân (9)"),
        ("2-hop_phan_loai_canh_tac_sinh_thai", "2 bước: Phân loại & sinh thái (9)"),
        ("2-hop_sau_benh_trieu_chung_thuoc", "2 bước: Sâu bệnh & thuốc đặc trị (11)"),
        ("2-hop_pha_he_luan_canh_khang_benh", "2 bước: Phả hệ & tính kháng (10)"),
        ("3-hop_vat_tu_hoat_chat_cay_canh_tac", "3 bước: Vật tư & quy trình canh tác (15)"),
        ("3-hop_xuat_xu_loai_sau_benh_khang", "3 bước: Xuất xứ, loài & kháng bệnh (15)"),
        ("global_community_synthesis", "Toàn cục: Tổng hợp cụm chủ đề (10)"),
        ("adversarial_safe_refusal", "Đối kháng: Từ chối an toàn (15)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.5), gridspec_kw={"width_ratios": [1.18, 1.18]})
    fig.patch.set_facecolor("#FFFFFF")

    y = np.arange(len(cats_order))
    h = 0.36
    v_rates = [v_cat[k]["judge_pass_rate"] * 100 for k, _ in cats_order]
    h_rates = [h_cat[k]["judge_pass_rate"] * 100 for k, _ in cats_order]

    vec_mean = ho["vector_only"]["judge_pass_rate_ci"]["mean"] * 100
    hyb_mean = ho["hybrid"]["judge_pass_rate_ci"]["mean"] * 100
    b1 = ax1.barh(y - h / 2, v_rates, height=h, label=f"Vector thuần túy ({vec_mean:.2f}%)".replace(".", ","), color="#94A3B8", zorder=3)
    b2 = ax1.barh(y + h / 2, h_rates, height=h, label=f"Truy xuất Lai WikiCrop-KG ({hyb_mean:.2f}%)".replace(".", ","), color="#2563EB", zorder=3)

    ax1.invert_yaxis()
    ax1.set_xlim(0, 118)
    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in cats_order], fontsize=7.9, color="#0F172A")
    ax1.set_xlabel("Tỷ lệ Đạt trên Tập kiểm tra Độc lập (%)", fontsize=9.1, fontweight="bold", color="#1E293B")
    ax1.set_title("(a) Kết quả Chấm mù theo 11 Nhóm Chủ đề Nông học (n=120)", fontsize=9.7, fontweight="bold", pad=26, color="#0F172A")
    ax1.grid(axis="x", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        bbox_to_anchor=(0.5, 1.01),
        loc="lower center",
        ncol=2,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E2E8F0",
        fontsize=7.6,
    )

    for b, v in zip(b1, v_rates):
        ax1.text(v + 1.4, b.get_y() + b.get_height() / 2, f"{v:.1f}%".replace(".", ","), va="center", ha="left", fontsize=6.7, color="#475569", fontweight="bold")
    for b, v in zip(b2, h_rates):
        ax1.text(v + 1.4, b.get_y() + b.get_height() / 2, f"{v:.1f}%".replace(".", ","), va="center", ha="left", fontsize=6.9, color="#1D4ED8", fontweight="bold")

    modes = det_matrix["v54_on_v2_1"]["modes"]
    ablation_metrics = [
        ("Đạt toàn tập\n(n=300)", lambda m: m["overall_300"]["answer_pass_ci"]["mean"] * 100),
        ("Đạt trong kho\n(n=270)", lambda m: m["in_corpus_275"]["answer_pass"] * 100),
        ("Đạt kiểm tra\n(n=120)", lambda m: m["by_split"]["held_out_test"]["synth_snippet_pass_ci"]["mean"] * 100),
        ("Phủ ngữ cảnh\n(n=300)", lambda m: m["overall_300"]["ctx_pass_ci"]["mean"] * 100),
        ("F1 cân bằng\n(n=300)", lambda m: m["safe_refusal_25"]["balanced_refusal_utility_f1"] * 100),
    ]
    vec_ab = [fn(modes["vector_only"]) for _, fn in ablation_metrics]
    loc_ab = [fn(modes["local"]) for _, fn in ablation_metrics]
    hyb_ab = [fn(modes["hybrid"]) for _, fn in ablation_metrics]

    x2 = np.arange(len(ablation_metrics))
    w2 = 0.26
    b_v = ax2.bar(x2 - w2 - 0.02, vec_ab, width=w2, label="Vector thuần túy", color="#94A3B8", zorder=3)
    b_l = ax2.bar(x2, loc_ab, width=w2, label="Đồ thị cục bộ", color="#F59E0B", zorder=3)
    b_h = ax2.bar(x2 + w2 + 0.02, hyb_ab, width=w2, label="Truy xuất Lai", color="#0D9488", zorder=3)

    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Tỷ lệ / Chỉ số Quy đổi (%)", fontsize=9.1, fontweight="bold", color="#1E293B")
    ax2.set_title("(b) Nghiên cứu Cắt bỏ Thành phần (Đánh giá Tất định, n=300)", fontsize=9.7, fontweight="bold", pad=26, color="#0F172A")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for lbl, _ in ablation_metrics], fontsize=7.5, color="#1E293B")
    ax2.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        bbox_to_anchor=(0.5, 1.01),
        loc="lower center",
        ncol=3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E2E8F0",
        fontsize=7.3,
    )

    def _fmt1(val: float) -> str:
        return f"{val + 1e-6:.1f}".replace(".", ",")

    for b, v in zip(b_v, vec_ab):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, _fmt1(v), ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#475569")
    for b, v, vh in zip(b_l, loc_ab, hyb_ab):
        y_off = 6.2 if abs(v - vh) < 2.5 else 1.5
        x_shift = -0.02 if abs(v - vh) >= 2.5 else 0.0
        ax2.text(b.get_x() + b.get_width() / 2 + x_shift, v + y_off, _fmt1(v), ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#B45309")
    for b, v in zip(b_h, hyb_ab):
        ax2.text(b.get_x() + b.get_width() / 2 + 0.01, v + 1.5, _fmt1(v), ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#0F766E")

    fig.tight_layout(pad=1.5)
    save_both(fig, "fig3_categories_ablation")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
