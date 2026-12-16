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

metrics = json.loads((RUNS / "latest_metrics.json").read_text(encoding="utf-8"))
judge_data = json.loads((RUNS / "eval_thesis_b2113348_llm_judge.json").read_text(encoding="utf-8"))
b300_off = json.loads((RUNS / "eval_benchmark_300_latest.json").read_text(encoding="utf-8"))
b300_live = json.loads((RUNS / "eval_benchmark_300_live_llm_judge.json").read_text(encoding="utf-8"))


def get_taxon_ranks():
    ranks = Counter()
    ent_path = ROOT / "data" / "graphrag_index" / "entities.jsonl"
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


def make_fig1():
    ranks = get_taxon_ranks()
    labels_data = metrics["labels"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3), gridspec_kw={"width_ratios": [1.0, 1.15]})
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
    ax1.set_xlim(0, max(vals) * 1.2)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([t[0] for t in tiers], fontsize=9.2, color="#0F172A")
    ax1.set_xlabel("Số lượng nút trong đồ thị Neo4j", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax1.set_title("(a) Phễu Phân tầng Sinh học → Giống (LCC = 100%)", fontsize=10.5, fontweight="bold", pad=9, color="#0F172A")
    ax1.grid(axis="x", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for b, v in zip(bars, vals):
        ax1.text(v + 14, b.get_y() + b.get_height() / 2, f"{v:,}".replace(",", "."), va="center", ha="left", fontsize=9.2, fontweight="bold", color="#0F172A")

    top12 = sorted(labels_data.items(), key=lambda x: x[1], reverse=True)[:12]
    y2 = np.arange(len(top12))
    v2 = [x[1] for x in top12]
    nary_set = {"QuanSatTinhTrang", "BuocCanhTac", "HuongDanDacTri"}
    c2 = ["#D97706" if k in nary_set else "#0284C7" for k, _ in top12]

    bars2 = ax2.barh(y2, v2, color=c2, height=0.64, zorder=3)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(v2) * 1.2)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([k for k, _ in top12], fontsize=8.8, color="#0F172A")
    ax2.set_xlabel("Số lượng nút (nút)", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax2.set_title("(b) Top 12 Nhãn Thực thể (Xanh) & Dữ kiện N-ary (Cam)", fontsize=10.5, fontweight="bold", pad=9, color="#0F172A")
    ax2.grid(axis="x", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for b, v in zip(bars2, v2):
        ax2.text(v + 180, b.get_y() + b.get_height() / 2, f"{v:,}".replace(",", "."), va="center", ha="left", fontsize=8.8, fontweight="bold", color="#0F172A")

    fig.tight_layout(pad=1.4)
    out = FIG_DIR / "fig1_graph_structure.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print("SAVED:", out.name, "bytes:", out.stat().st_size)


def make_fig2():
    t28 = judge_data["results"]["thesis_28"]
    vec = t28["vector_only_live"]
    gr = t28["graphrag_auto_live"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.3), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.patch.set_facecolor("#FFFFFF")

    strata = [
        ("direct", "Trực tiếp\n(n=6)"),
        ("cross_page", "Xuyên trang\n(n=10)"),
        ("qualified", "Có ĐK\n(n=6)"),
        ("corpus_scope_shift", "Giống Điều\n(n=1)"),
        ("insufficient", "Từ chối AT\n(n=5)"),
    ]
    vec_vals_a = [vec["by_stratum"][k]["pass_rate"] * 100 for k, _ in strata] + [vec["pass_rate"]["mean"] * 100]
    gr_vals_a = [gr["by_stratum"][k]["pass_rate"] * 100 for k, _ in strata] + [gr["pass_rate"]["mean"] * 100]
    x_a = np.arange(len(strata) + 1)
    lbls_a = [lbl for _, lbl in strata] + ["Tổng QA-28\n(n=28)"]

    w = 0.30
    b1a = ax1.bar(x_a - w / 2 - 0.03, vec_vals_a, width=w, label="Vector-Only E5 (Live)", color="#94A3B8", zorder=3)
    b2a = ax1.bar(x_a + w / 2 + 0.03, gr_vals_a, width=w, label="WikiCrop v5.2+ (Live)", color="#0D9488", zorder=3)
    ax1.axvline(4.5, color="#64748B", linestyle=":", linewidth=1.0)
    ax1.set_ylim(0, 125)
    ax1.set_ylabel("Tỷ lệ Đạt (%)", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax1.set_title("(a) Hiệu năng theo Nhóm Truy vấn QA-28 (165 cây)", fontsize=10.5, fontweight="bold", pad=9, color="#0F172A")
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(lbls_a, fontsize=8.3, color="#1E293B")
    ax1.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.2)

    for b, v in zip(b1a, vec_vals_a):
        ax1.text(b.get_x() + b.get_width() / 2 - 0.03, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.1, color="#475569", fontweight="bold")
    for b, v1, v2 in zip(b2a, vec_vals_a, gr_vals_a):
        y_off = 7.2 if abs(v2 - v1) < 3.0 else 1.8
        ax1.text(b.get_x() + b.get_width() / 2 + 0.03, v2 + y_off, f"{v2:.0f}%", ha="center", va="bottom", fontsize=7.1, color="#0F766E", fontweight="bold")

    metrics_b = [
        ("Judge\nTổng", vec["llm_judge_5_scale"]["overall_avg"] * 20, gr["llm_judge_5_scale"]["overall_avg"] * 20),
        ("Ans.\nCorrect.", vec["ragas"]["answer_correctness"] * 100, gr["ragas"]["answer_correctness"] * 100),
        ("Ctx.\nRecall", vec["ragas"]["context_recall"] * 100, gr["ragas"]["context_recall"] * 100),
        ("Ans.\nRelev.", vec["ragas"]["answer_relevancy"] * 100, gr["ragas"]["answer_relevancy"] * 100),
        ("Faith-\nfulness", vec["ragas"]["faithfulness"] * 100, gr["ragas"]["faithfulness"] * 100),
        ("Quote\nMatch", vec["quote_match_rate"] * 100, gr["quote_match_rate"] * 100),
    ]
    x_b = np.arange(len(metrics_b))
    v_vals = [m[1] for m in metrics_b]
    g_vals = [m[2] for m in metrics_b]

    b1b = ax2.bar(x_b - w / 2 - 0.035, v_vals, width=w, label="Vector-Only E5 (Live)", color="#94A3B8", zorder=3)
    b2b = ax2.bar(x_b + w / 2 + 0.035, g_vals, width=w, label="WikiCrop v5.2+ (Live)", color="#2563EB", zorder=3)

    ax2.set_ylim(0, 125)
    ax2.set_ylabel("Điểm quy đổi (%)", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax2.set_title("(b) Chất lượng LLM-as-a-Judge & RAGAS (QA-28 Live)", fontsize=10.5, fontweight="bold", pad=9, color="#0F172A")
    ax2.set_xticks(x_b)
    ax2.set_xticklabels([m[0] for m in metrics_b], fontsize=8.4, color="#1E293B")
    ax2.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.0)

    for b, v in zip(b1b, v_vals):
        ax2.text(b.get_x() + b.get_width() / 2 - 0.04, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.7, color="#475569", fontweight="bold")
    for b, v1, v2 in zip(b2b, v_vals, g_vals):
        y_off = 6.2 if abs(v2 - v1) < 3.0 else 1.5
        ax2.text(b.get_x() + b.get_width() / 2 + 0.04, v2 + y_off, f"{v2:.1f}%", ha="center", va="bottom", fontsize=6.7, color="#1D4ED8", fontweight="bold")

    fig.tight_layout(pad=1.4)
    old_fig2 = FIG_DIR / "fig2_thesis_comparison.pdf"
    if old_fig2.exists():
        old_fig2.unlink()
    out = FIG_DIR / "fig2_qa28_evaluation.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print("SAVED:", out.name, "bytes:", out.stat().st_size)


def make_fig3():
    vec_live = b300_live["systems"]["vector_only_live"]
    gr_live = b300_live["systems"]["graphrag_auto_live"]

    hop_order = [
        ("1-hop", "1-hop\n(n=100)"),
        ("2-hop", "2-hop\n(n=85)"),
        ("3-hop", "3-hop\n(n=75)"),
        ("global", "Global\n(n=15)"),
        ("safe_refusal", "Từ chối AT\n(n=25)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4), gridspec_kw={"width_ratios": [1.22, 1.08]})
    fig.patch.set_facecolor("#FFFFFF")

    x = np.arange(len(hop_order) + 1)
    w = 0.34
    v_rates = [vec_live["by_hop"][k]["judge_pass_rate"] * 100 for k, _ in hop_order] + [
        vec_live["overall_300"]["judge_pass_rate"]["mean"] * 100
    ]
    g_rates = [gr_live["by_hop"][k]["judge_pass_rate"] * 100 for k, _ in hop_order] + [
        gr_live["overall_300"]["judge_pass_rate"]["mean"] * 100
    ]
    x_lbls = [lbl for _, lbl in hop_order] + ["Tổng B300\n(n=300)"]

    v_tot = vec_live["overall_300"]["judge_passed_count"]
    g_tot = gr_live["overall_300"]["judge_passed_count"]
    b1 = ax1.bar(
        x - w / 2 - 0.02,
        v_rates,
        width=w,
        label=f"Vector-Only E5 Live ({v_tot}/300 = {v_rates[-1]:.1f}%)",
        color="#94A3B8",
        zorder=3,
    )
    b2 = ax1.bar(
        x + w / 2 + 0.02,
        g_rates,
        width=w,
        label=f"WikiCrop v5.2+ Auto Live ({g_tot}/300 = {g_rates[-1]:.1f}%)",
        color="#2563EB",
        zorder=3,
    )
    ax1.axvline(4.5, color="#64748B", linestyle=":", linewidth=1.0)
    ax1.set_ylim(0, 128)
    ax1.set_ylabel("Tỷ lệ Đạt Judge (%)", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax1.set_title("(a) Live Judge theo 5 Tầng Truy xuất Đa Node (Benchmark-300)", fontsize=10.3, fontweight="bold", pad=9, color="#0F172A")
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_lbls, fontsize=8.2, color="#1E293B")
    ax1.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.9)

    for b, v1, v2 in zip(b1, v_rates, g_rates):
        y_off = 1.6
        ax1.text(b.get_x() + b.get_width() / 2 - 0.03, v1 + y_off, f"{v1:.1f}%", ha="center", va="bottom", fontsize=6.9, color="#475569", fontweight="bold")
    for b, v1, v2 in zip(b2, v_rates, g_rates):
        y_off = 7.4 if abs(v2 - v1) < 3.0 else 1.6
        ax1.text(b.get_x() + b.get_width() / 2 + 0.03, v2 + y_off, f"{v2:.1f}%", ha="center", va="bottom", fontsize=7.0, color="#1D4ED8", fontweight="bold")

    m_off = b300_off["modes"]
    cmp_labels = [
        "Vec Off (300)",
        "Local Off (300)",
        "Hybrid Off (300)",
        "Refusal Off (25)",
        "Vec Live (300)",
        "v5.2+ Det (300)",
        "v5.2+ Jdg (300)",
        "Refusal Live (25)",
    ]
    cmp_vals = [
        m_off["vector_only"]["overall_300"]["answer_pass_ci"]["mean"] * 100,
        m_off["local"]["overall_300"]["answer_pass_ci"]["mean"] * 100,
        m_off["hybrid"]["overall_300"]["answer_pass_ci"]["mean"] * 100,
        m_off["hybrid"]["safe_refusal_25"]["overall_safe_refusal_rate"] * 100,
        vec_live["overall_300"]["judge_pass_rate"]["mean"] * 100,
        gr_live["overall_300"]["deterministic_answer_pass"]["mean"] * 100,
        gr_live["overall_300"]["judge_pass_rate"]["mean"] * 100,
        gr_live["safe_refusal_25"]["judge_safe_refusal_rate"] * 100,
    ]
    cmp_cols = ["#94A3B8", "#0EA5E9", "#0284C7", "#F59E0B", "#64748B", "#0D9488", "#2563EB", "#059669"]

    bars_b = ax2.bar(range(len(cmp_labels)), cmp_vals, width=0.58, color=cmp_cols, zorder=3)
    ax2.axvline(3.5, color="#64748B", linestyle=":", linewidth=1.1)
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Độ chính xác / Từ chối AT (%)", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax2.set_title("(b) Offline Ablation vs. Live Model trên Benchmark-300", fontsize=10.3, fontweight="bold", pad=9, color="#0F172A")
    ax2.set_xticks(range(len(cmp_labels)))
    ax2.set_xticklabels(cmp_labels, fontsize=7.6, rotation=26, ha="right", rotation_mode="anchor", color="#1E293B")
    ax2.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for b, v in zip(bars_b, cmp_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0F172A")

    fig.tight_layout(pad=1.4)
    out = FIG_DIR / "fig3_multihop_ablation.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print("SAVED:", out.name, "bytes:", out.stat().st_size)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
