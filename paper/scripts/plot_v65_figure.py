"""Generate paper/figures/fig4_v65_convergence.pdf/.png from verified v6.7 + v6.5 JSON outputs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"c:\Users\Admin\Desktop\wikicrop")
CONV_PATH = ROOT / "data/runs/eval_v67_ontology_convergence.json"
if not CONV_PATH.is_file():
    CONV_PATH = ROOT / "data/runs/eval_v67_convergence.json"
if not CONV_PATH.is_file():
    CONV_PATH = ROOT / "data/runs/eval_v662_convergence.json"
if not CONV_PATH.is_file():
    CONV_PATH = ROOT / "data/runs/eval_v60_convergence.json"
CONV = json.loads(CONV_PATH.read_text(encoding="utf-8"))
SLM = json.loads((ROOT / "data/runs/eval_v65_local_ai_cpu.json").read_text(encoding="utf-8"))
OUT_DIR = ROOT / "paper/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = ["DejaVu Sans", "Segoe UI", "Arial"]
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["axes.edgecolor"] = "#94A3B8"
plt.rcParams["axes.linewidth"] = 0.85

p1_57 = CONV["pillar_1_kg_comparison"]["v5_7"]
p1_curr = CONV["pillar_1_kg_comparison"]["v6_0"]
p2_b300 = CONV["pillar_2_retrieval_and_ood"]["v6_0_benchmark_300_v2_1"]
p2_u60 = CONV["pillar_2_retrieval_and_ood"]["v6_0_unseen_60_regression"]
p2_ood = CONV["pillar_2_retrieval_and_ood"]["v6_0_unseen_ood_v60"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.55), gridspec_kw={"width_ratios": [1.08, 1.05]})
fig.patch.set_facecolor("#FFFFFF")

# Panel (a): Retrieval & KG Quality v5.7/v6.4 -> v6.7
labels_a = [
    "Chuẩn hóa\nđơn vị",
    "Phủ ngữ cảnh\nBench300",
    "Phủ ngữ cảnh\nToàn cục",
    "Chặn bẫy\nBench300",
    "Chặn bẫy\nOOD mới",
    "Chặn bẫy\nUnseen60",
]
v_ref = [
    p1_57["quant_obs_normalized_ratio"] * 100,
    82.33,
    45.00,
    70.00,
]
v_curr = [
    p1_curr["quant_obs_normalized_ratio"] * 100,
    p2_b300["ctx_recall_pass"] * 100,
    p2_b300["by_hop"]["global"]["ctx_recall_pass"] * 100,
    p2_b300["safe_refusal"]["true_refusal_rate"] * 100,
    p2_ood["safe_refusal"]["true_refusal_rate"] * 100,
    p2_u60["safe_refusal"]["true_refusal_rate"] * 100,
]

x_a = np.arange(len(labels_a))
w = 0.36
b_prev = ax1.bar(x_a[:4] - w / 2 - 0.015, v_ref, width=w, color="#94A3B8", label="Mốc trước (v5.7 / v6.4)", zorder=3)
curr_x = np.concatenate([x_a[:4] + w / 2 + 0.015, x_a[4:]])
b_curr = ax1.bar(curr_x, v_curr, width=w, color="#0F6B58", label="WikiCrop-KG v6.7 (không regex)", zorder=3)

ax1.set_ylim(0, 118)
ax1.set_xticks(x_a)
ax1.set_xticklabels(labels_a, fontsize=7.6, color="#0F172A")
ax1.set_ylabel("Tỷ lệ (%)", fontsize=9.2, fontweight="bold", color="#1E293B")
ax1.set_title("(a) Chất lượng KG, Truy xuất & Chặn bẫy (v6.7)", fontsize=9.8, fontweight="bold", pad=24, color="#0F172A")
ax1.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.4)

for b, val in zip(b_prev, v_ref):
    ax1.text(b.get_x() + b.get_width() / 2, val + 1.8, f"{val:.1f}".replace(".", ","), ha="center", va="bottom", fontsize=6.8, color="#475569", fontweight="bold")
for b, val in zip(b_curr, v_curr):
    ax1.text(b.get_x() + b.get_width() / 2, val + 1.8, f"{val:.1f}".replace(".", ","), ha="center", va="bottom", fontsize=6.9, color="#0F6B58", fontweight="bold")

# Panel (b): Qwen3-1.7B v6.5 3-Task CPU Evaluation
pv = SLM["premise_verifier_summary"]
bg = pv["by_group"]
labels_b = [
    "Task 1\nPlanner\n(12)",
    "Task 2\nPolish\n(8)",
    "Task 3\nHợp lệ\n(12)",
    "Task 3\nBench-300\n(15)",
    "Task 3\nunseen_ood\n(20)",
    "Task 3\nunseen_60\n(20)",
    "Task 3\nBẫy mới\n(12)",
]
vals_b = [
    SLM["planner_summary"]["anchor_preserved_rate"] * 100,
    SLM["polish_summary"]["fidelity_accepted_rate"] * 100,
    bg["valid_controls_12"]["rate"] * 100,
    bg["bench300_fp"]["rate"] * 100,
    bg["unseen_ood_v60_fp"]["rate"] * 100,
    bg["unseen_60_fp"]["rate"] * 100,
    bg["unseen_traps_12"]["rate"] * 100,
]
colors_b = ["#2563EB", "#7C3AED", "#059669", "#0F6B58", "#0F6B58", "#D97706", "#D97706"]
x_b = np.arange(len(labels_b))
bars_b = ax2.bar(x_b, vals_b, width=0.58, color=colors_b, zorder=3)
ax2.set_ylim(0, 118)
ax2.set_xticks(x_b)
ax2.set_xticklabels(labels_b, fontsize=7.3, color="#0F172A")
ax2.set_ylabel("Độ chính xác / Tỷ lệ đạt (%)", fontsize=9.2, fontweight="bold", color="#1E293B")
ax2.set_title("(b) Đánh giá Qwen3-1.7B v6.5 3 Tác vụ (CPU 6 luồng)", fontsize=9.8, fontweight="bold", pad=10, color="#0F172A")
ax2.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
for b, val in zip(bars_b, vals_b):
    ax2.text(b.get_x() + b.get_width() / 2, val + 1.8, f"{val:.1f}%".replace(".", ","), ha="center", va="bottom", fontsize=6.9, color="#0F172A", fontweight="bold")

fig.tight_layout(pad=1.6)
for ext in ("pdf", "png"):
    out = OUT_DIR / f"fig4_v65_convergence.{ext}"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    print("SAVED:", out, out.stat().st_size)
plt.close(fig)
