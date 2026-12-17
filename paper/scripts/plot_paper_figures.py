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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.4), gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.patch.set_facecolor("#FFFFFF")

    tiers = [
        ("Giới (Plantae)", ranks.get("gioi", 1)),
        ("Bộ (Order)", ranks.get("bo", 0)),
        ("Họ (Family)", ranks.get("ho", 0)),
        ("Chi (Genus)", ranks.get("chi", 0)),
        ("Loài (Species)", ranks.get("loai", 0)),
        ("Cây trồng (CayTrong)", labels_data["CayTrong"]),
        ("Giống cây (GiongCay)", labels_data["GiongCay"]),
    ]
    y_pos = np.arange(len(tiers))
    vals = [t[1] for t in tiers]
    colors = ["#0F766E", "#0284C7", "#2563EB", "#4F46E5", "#7C3AED", "#D97706", "#059669"]

    bars = ax1.barh(y_pos, vals, color=colors, height=0.62, zorder=3)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(vals) * 1.22)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([t[0] for t in tiers], fontsize=9.0, color="#0F172A")
    ax1.set_xlabel("Số lượng nút trong đồ thị v5.4", fontsize=9.3, fontweight="bold", color="#1E293B")
    ax1.set_title("(a) Phễu Phân tầng Sinh học → Giống (LCC = 100%)", fontsize=10.2, fontweight="bold", pad=10, color="#0F172A")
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
    ax2.set_yticklabels([k for k, _ in top12], fontsize=8.6, color="#0F172A")
    ax2.set_xlabel("Số lượng nút (nút)", fontsize=9.3, fontweight="bold", color="#1E293B")
    ax2.set_title("(b) Top 12 Nhãn Thực thể (Xanh) & Dữ kiện N-ary (Cam)", fontsize=10.2, fontweight="bold", pad=10, color="#0F172A")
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), gridspec_kw={"width_ratios": [1.12, 1.08]})
    fig.patch.set_facecolor("#FFFFFF")

    hop_order = [
        ("1-hop", "1-hop\n(n=35)"),
        ("2-hop", "2-hop\n(n=30)"),
        ("3-hop", "3-hop\n(n=30)"),
        ("global", "Global\n(n=10)"),
        ("adversarial", "Từ chối AT\n(n=15)"),
    ]
    vec_vals_a = [vec["by_hop"][k]["judge_pass_rate"] * 100 for k, _ in hop_order] + [
        vec["judge_pass_rate_ci"]["mean"] * 100
    ]
    hyb_vals_a = [hyb["by_hop"][k]["judge_pass_rate"] * 100 for k, _ in hop_order] + [
        hyb["judge_pass_rate_ci"]["mean"] * 100
    ]
    x_a = np.arange(len(hop_order) + 1)
    lbls_a = [lbl for _, lbl in hop_order] + ["Held-Out\n(n=120)"]

    w = 0.35
    b1a = ax1.bar(
        x_a - w / 2 - 0.02,
        vec_vals_a,
        width=w,
        label=f"Vector-Only v5.4 ({vec_vals_a[-1]:.2f}%)",
        color="#94A3B8",
        zorder=3,
    )
    b2a = ax1.bar(
        x_a + w / 2 + 0.02,
        hyb_vals_a,
        width=w,
        label=f"Hybrid v5.4 ({hyb_vals_a[-1]:.2f}%, p={p_val:.6f})",
        color="#0D9488",
        zorder=3,
    )
    ax1.axvline(4.5, color="#64748B", linestyle=":", linewidth=1.0)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Tỷ lệ Đạt Giám khảo Mù (%)", fontsize=9.3, fontweight="bold", color="#1E293B")
    ax1.set_title("(a) Chấm Mù gpt-6-luna theo Tầng (v2.1 Held-Out, n=120)", fontsize=10.0, fontweight="bold", pad=10, color="#0F172A")
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(lbls_a, fontsize=8.2, color="#1E293B")
    ax1.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.8)

    for b, v1, v2 in zip(b1a, vec_vals_a, hyb_vals_a):
        ax1.text(b.get_x() + b.get_width() / 2, v1 + 1.8, f"{v1:.1f}%", ha="center", va="bottom", fontsize=6.8, color="#475569", fontweight="bold")
    for b, v1, v2 in zip(b2a, vec_vals_a, hyb_vals_a):
        y_off = 8.0 if abs(v2 - v1) < 2.5 else 1.8
        ax1.text(b.get_x() + b.get_width() / 2, v2 + y_off, f"{v2:.1f}%", ha="center", va="bottom", fontsize=6.9, color="#0F766E", fontweight="bold")

    v_sr = vec["safe_refusal_metrics"]
    h_sr = hyb["safe_refusal_metrics"]
    metrics_b = [
        ("In-Corpus\n(n=105)", vec["in_corpus_pass_rate_ci"]["mean"] * 100, hyb["in_corpus_pass_rate_ci"]["mean"] * 100),
        ("Correct.\n(÷5)", vec["mean_correctness_1_5"] * 20, hyb["mean_correctness_1_5"] * 20),
        ("Faith-\nfulness", vec["mean_faithfulness"] * 100, hyb["mean_faithfulness"] * 100),
        ("Non-False\nRefusal", (1.0 - v_sr["false_refusal_rate"]) * 100, (1.0 - h_sr["false_refusal_rate"]) * 100),
        ("Refusal\nF1", v_sr["safe_refusal_f1"] * 100, h_sr["safe_refusal_f1"] * 100),
        ("Bal. Util.\nF1", v_sr["balanced_refusal_utility_f1"] * 100, h_sr["balanced_refusal_utility_f1"] * 100),
    ]
    x_b = np.arange(len(metrics_b))
    v_vals = [m[1] for m in metrics_b]
    g_vals = [m[2] for m in metrics_b]

    b1b = ax2.bar(x_b - w / 2 - 0.02, v_vals, width=w, label="Vector-Only v5.4", color="#94A3B8", zorder=3)
    b2b = ax2.bar(x_b + w / 2 + 0.02, g_vals, width=w, label="Hybrid v5.4", color="#2563EB", zorder=3)

    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Chỉ số Quy đổi (%)", fontsize=9.3, fontweight="bold", color="#1E293B")
    ax2.set_title("(b) Chất lượng, Trung thực & An toàn Từ chối (n=120)", fontsize=10.0, fontweight="bold", pad=10, color="#0F172A")
    ax2.set_xticks(x_b)
    ax2.set_xticklabels([m[0] for m in metrics_b], fontsize=8.0, color="#1E293B")
    ax2.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.9)

    for b, v1, v2 in zip(b1b, v_vals, g_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v1 + 1.8, f"{v1:.1f}%", ha="center", va="bottom", fontsize=6.8, color="#475569", fontweight="bold")
    for b, v1, v2 in zip(b2b, v_vals, g_vals):
        y_off = 8.0 if abs(v2 - v1) < 3.5 else 1.8
        ax2.text(b.get_x() + b.get_width() / 2, v2 + y_off, f"{v2:.1f}%", ha="center", va="bottom", fontsize=6.9, color="#1D4ED8", fontweight="bold")

    fig.tight_layout(pad=1.5)
    for old_name in ("fig2_qa28_evaluation.pdf", "fig3_multihop_ablation.pdf", "fig2_b300_live_overview.pdf", "fig3_b300_categories_ablation.pdf"):
        old_p = FIG_DIR / old_name
        if old_p.exists():
            old_p.unlink()
    save_both(fig, "fig2_v54_v21_judge_overview")


def make_fig3() -> None:
    ho = codex_judge["v54_held_out_test_120"]
    v_cat = ho["vector_only"]["by_category"]
    h_cat = ho["hybrid"]["by_category"]

    cats_order = [
        ("1-hop_xuat_xu_chon_tao", "1-hop Xuất xứ & Chọn tạo (10)"),
        ("1-hop_phan_loai_nhom", "1-hop Phân loại & Nhóm (7)"),
        ("1-hop_tinh_trang_dinh_luong", "1-hop Định lượng (9)"),
        ("1-hop_canh_tac_thoi_vu_bon_phan", "1-hop Thời vụ & Bón phân (9)"),
        ("2-hop_phan_loai_canh_tac_sinh_thai", "2-hop Họ → Canh tác (9)"),
        ("2-hop_sau_benh_trieu_chung_thuoc", "2-hop Sâu bệnh → Thuốc (11)"),
        ("2-hop_pha_he_luan_canh_khang_benh", "2-hop Phả hệ & Kháng (10)"),
        ("3-hop_vat_tu_hoat_chat_cay_canh_tac", "3-hop Vật tư → Canh tác (15)"),
        ("3-hop_xuat_xu_loai_sau_benh_khang", "3-hop Xuất xứ & Kháng (15)"),
        ("global_community_synthesis", "Global Cộng đồng (10)"),
        ("adversarial_safe_refusal", "Từ chối An toàn (15)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.4), gridspec_kw={"width_ratios": [1.28, 1.02]})
    fig.patch.set_facecolor("#FFFFFF")

    y = np.arange(len(cats_order))
    h = 0.36
    v_rates = [v_cat[k]["judge_pass_rate"] * 100 for k, _ in cats_order]
    h_rates = [h_cat[k]["judge_pass_rate"] * 100 for k, _ in cats_order]

    b1 = ax1.barh(y - h / 2, v_rates, height=h, label=f"Vector-Only v5.4 ({ho['vector_only']['judge_pass_rate_ci']['mean']*100:.2f}%)", color="#94A3B8", zorder=3)
    b2 = ax1.barh(y + h / 2, h_rates, height=h, label=f"Hybrid v5.4 ({ho['hybrid']['judge_pass_rate_ci']['mean']*100:.2f}%)", color="#2563EB", zorder=3)

    ax1.invert_yaxis()
    ax1.set_xlim(0, 118)
    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in cats_order], fontsize=8.0, color="#0F172A")
    ax1.set_xlabel("Tỷ lệ Đạt Giám khảo Mù gpt-6-luna (%)", fontsize=9.1, fontweight="bold", color="#1E293B")
    ax1.set_title("(a) 11 Nhóm Chuyên biệt (v2.1 Held-Out, n=120)", fontsize=10.0, fontweight="bold", pad=26, color="#0F172A")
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
        fontsize=7.7,
    )

    for b, v in zip(b1, v_rates):
        ax1.text(v + 1.4, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=6.7, color="#475569", fontweight="bold")
    for b, v in zip(b2, h_rates):
        ax1.text(v + 1.4, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=6.9, color="#1D4ED8", fontweight="bold")

    v54_v21 = det_matrix["v54_on_v2_1"]["modes"]
    v53_v21 = det_matrix["v53_on_v2_1"]["modes"]
    v52_v21 = det_matrix["v52_on_v2_1"]["modes"]
    v54_v2 = det_matrix["v54_on_v2"]["modes"]
    v54_v1 = det_matrix["v54_on_v1"]["modes"]

    cmp_labels = [
        "Vec\nv5.4/v2.1",
        "Loc\nv5.4/v2.1",
        "Hyb\nv5.4/v2.1",
        "Hyb\nv5.3/v2.1",
        "Hyb\nv5.2/v2.1",
        "Hyb\nv5.4/v2",
        "Vec\nv5.4/v1*",
        "Hyb\nv5.4/v1*",
    ]
    ans_vals = [
        v54_v21["vector_only"]["overall_300"]["answer_pass_ci"]["mean"] * 100,
        v54_v21["local"]["overall_300"]["answer_pass_ci"]["mean"] * 100,
        v54_v21["hybrid"]["overall_300"]["answer_pass_ci"]["mean"] * 100,
        v53_v21["hybrid"]["overall_300"]["answer_pass_ci"]["mean"] * 100,
        v52_v21["hybrid"]["overall_300"]["answer_pass_ci"]["mean"] * 100,
        v54_v2["hybrid"]["overall_300"]["answer_pass_ci"]["mean"] * 100,
        v54_v1["vector_only"]["overall_300"]["answer_pass_ci"]["mean"] * 100,
        v54_v1["hybrid"]["overall_300"]["answer_pass_ci"]["mean"] * 100,
    ]
    ctx_vals = [
        v54_v21["vector_only"]["overall_300"]["ctx_pass_ci"]["mean"] * 100,
        v54_v21["local"]["overall_300"]["ctx_pass_ci"]["mean"] * 100,
        v54_v21["hybrid"]["overall_300"]["ctx_pass_ci"]["mean"] * 100,
        v53_v21["hybrid"]["overall_300"]["ctx_pass_ci"]["mean"] * 100,
        v52_v21["hybrid"]["overall_300"]["ctx_pass_ci"]["mean"] * 100,
        v54_v2["hybrid"]["overall_300"]["ctx_pass_ci"]["mean"] * 100,
        v54_v1["vector_only"]["overall_300"]["ctx_pass_ci"]["mean"] * 100,
        v54_v1["hybrid"]["overall_300"]["ctx_pass_ci"]["mean"] * 100,
    ]

    x2 = np.arange(len(cmp_labels))
    w2 = 0.36
    b_ans = ax2.bar(x2 - w2 / 2 - 0.01, ans_vals, width=w2, label="Answer Pass (300)", color="#0D9488", zorder=3)
    b_ctx = ax2.bar(x2 + w2 / 2 + 0.01, ctx_vals, width=w2, label="Context Recall (300)", color="#93C5FD", zorder=3)

    ax2.axvline(5.5, color="#DC2626", linestyle="--", linewidth=1.1)
    ax2.text(6.5, 108, "Legacy v1*", ha="center", va="bottom", fontsize=7.6, color="#DC2626", fontweight="bold")
    ax2.set_ylim(0, 120)
    ax2.set_ylabel("Tỷ lệ Đạt Tất định (%)", fontsize=9.1, fontweight="bold", color="#1E293B")
    ax2.set_title("(b) Ma trận Tất định Offline (v2.1 Primary vs v2 & v1*)", fontsize=10.0, fontweight="bold", pad=26, color="#0F172A")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cmp_labels, fontsize=7.5, rotation=22, ha="right", rotation_mode="anchor", color="#1E293B")
    ax2.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        bbox_to_anchor=(0.5, 1.01),
        loc="lower center",
        ncol=2,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E2E8F0",
        fontsize=7.7,
    )

    for b, v in zip(b_ans, ans_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#0F766E")
    for b, v in zip(b_ctx, ctx_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#1D4ED8")

    fig.tight_layout(pad=1.5)
    save_both(fig, "fig3_v54_v21_categories_matrix")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
