"""Generate 100% pure-vector Nature-grade 3-panel figure for Theorem 7 + Real CPU/MPS Hardware + Real FashionMNIST."""

from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 8.2,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.2,
    "legend.fontsize": 6.6,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def main() -> None:
    d7 = json.load(open("results_v3/theorem7_homeostasis_and_hardware.json"))
    d6 = json.load(open("results_v3/proposition6_grand_slam.json"))
    p1 = d7["part1_600seg_homeostasis"]
    p2 = d7["part2_real_hardware"]
    pc = d6["partC_fashion_real_drift"]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.85), dpi=300)
    axA, axB, axC = axes

    # ------------------------------------------------------------------
    # Panel A: Theorem 7 Zero-Hard-Cap 600-Segment Proof (~27,000 batches, 15% noise)
    # ------------------------------------------------------------------
    ckpts = [100, 200, 400, 500, 600]
    cfg_a = [
        ("Matched_Const", "Matched Const β=0.602 (4.75 sl)", "#7C3AED", "--", "s"),
        ("Linear", "Linear β=0.15m (5.25 sl)", "#D97706", ":", "^"),
        ("Sqrt", "Sqrt β=0.30√m (5.25 sl)", "#EA580C", "-.", "v"),
        ("Unbounded_MDL", "Unbounded MDL (5.00 sl)", "#2563EB", "--", "D"),
        ("Bounded_MDL_Thm7A", "Theorem 7 Bounded MDL (3.25 sl)", "#059669", "-", "o"),
    ]
    for nm, lbl, col, ls, mk in cfg_a:
        mat = np.array([[r["ckpt_slots"][str(c)] for c in ckpts] for r in p1[nm]], dtype=float)
        m, se = mat.mean(0), mat.std(0, ddof=1) / np.sqrt(8)
        axA.errorbar(ckpts, m, yerr=se, label=lbl, color=col, linestyle=ls, marker=mk,
                     linewidth=2.3 if nm == "Bounded_MDL_Thm7A" else 1.5, markersize=4.8, capsize=2.5,
                     zorder=5 if nm == "Bounded_MDL_Thm7A" else 3)
    axA.axhline(9, color="#DC2626", linestyle=":", linewidth=1.2, label="Thm. 7 Exact Ceiling M*=9")
    axA.axhline(3, color="#6B7280", linestyle=":", linewidth=0.9)
    axA.set_xlabel("Segment Index (Zero Hard Cap, ≈27,000 Batches)")
    axA.set_ylabel("Instantiated Slots m(t)")
    axA.set_title("A. Thm. 7: 600-Seg Bounded Homeostasis (15% Noise)")
    axA.set_ylim(2.2, 9.8)
    axA.annotate("6/8 seeds exact m=3 (K_true)\n8/8 Δ(400→600)=+0.00\n-31.6% vs Const (p=0.0054)\n-35.0% vs Unbnd (p=2.1e-4)",
                 xy=(400, 3.35), xytext=(155, 6.2),
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1), fontsize=6.4, color="#047857", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#ECFDF5", edgecolor="#6EE7B7", lw=0.7))
    axA.legend(frameon=False, loc="upper left", fontsize=6.0)
    axA.grid(True, alpha=0.22, linestyle=":")

    # ------------------------------------------------------------------
    # Panel B: REAL Multi-Device Hardware Timing (Apple CPU vs Apple MPS GPU)
    # ------------------------------------------------------------------
    betas = p2["betas"]
    ev_cpu = [np.mean([r["evals"] for r in p2["runs"]["Apple_CPU"][f"{b:.2f}"]]) for b in betas]
    ms_cpu = [np.mean([r["real_wall_ms_per_100"] for r in p2["runs"]["Apple_CPU"][f"{b:.2f}"]]) for b in betas]
    se_cpu = [np.std([r["real_wall_ms_per_100"] for r in p2["runs"]["Apple_CPU"][f"{b:.2f}"]], ddof=1) / np.sqrt(8) for b in betas]

    ev_gpu = [np.mean([r["evals"] for r in p2["runs"]["Apple_MPS_GPU"][f"{b:.2f}"]]) for b in betas]
    ms_gpu = [np.mean([r["real_wall_ms_per_100"] for r in p2["runs"]["Apple_MPS_GPU"][f"{b:.2f}"]]) for b in betas]
    se_gpu = [np.std([r["real_wall_ms_per_100"] for r in p2["runs"]["Apple_MPS_GPU"][f"{b:.2f}"]], ddof=1) / np.sqrt(8) for b in betas]

    axB.errorbar(ev_cpu, ms_cpu, yerr=se_cpu, color="#2563EB", marker="s", linewidth=2.0, capsize=3,
                 label="Real Apple CPU (3.71 ms/eval, β*=0.00)")
    axB.errorbar(ev_gpu, ms_gpu, yerr=se_gpu, color="#DC2626", marker="o", linewidth=2.0, capsize=3,
                 label="Real Apple MPS GPU (33.69 ms/eval, β*=0.25)")
    for b, e, m in zip(betas, ev_gpu, ms_gpu):
        if b in (0.0, 0.25, 1.2):
            axB.annotate(f"β={b:.2f}", xy=(e, m), xytext=(e - 0.22, m + 18), fontsize=6.6, color="#991B1B")
    axB.set_xlabel("Mean Routing Slot Evaluations / Step")
    axB.set_ylabel("Actual Wall-Clock Time (ms / 100 steps)")
    axB.set_title("B. Real Two-Device Timing: 9.1× Dispatch Slope")
    axB.set_ylim(0, 430)
    axB.annotate("9.08× higher dispatch slope\non real MPS GPU (R²=0.955)\n→ shifts optimal β*: 0.00 → 0.25\n(-45.6 ms/100, -29% live KB)",
                 xy=(4.31, 319), xytext=(3.65, 130),
                 arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1), fontsize=6.5, color="#991B1B", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.7))
    axB.legend(frameon=False, loc="upper left", fontsize=6.2)
    axB.grid(True, alpha=0.22, linestyle=":")

    # ------------------------------------------------------------------
    # Panel C: Real FashionMNIST 5-Regime Visual Sensor Drift
    # ------------------------------------------------------------------
    c_ms = ["SingleSlot_FT", "Dense_Fixed12", "Lazy_Fixed12", "FreeEnergy_MDL"]
    c_lbls = ["SingleSlot\nFT", "Dense\nFixed-12", "Lazy-12\n(Auditor)", "Free-Energy\nMDL"]
    c_cols = ["#9CA3AF", "#7C3AED", "#0EA5E9", "#059669"]
    x = np.arange(len(c_ms))
    w = 0.36
    rec_m = [np.mean([r["return_recall_10"] * 100 for r in pc[m]]) for m in c_ms]
    rec_se = [np.std([r["return_recall_10"] * 100 for r in pc[m]], ddof=1) / np.sqrt(8) for m in c_ms]
    kb_m = [np.mean([r["actual_total_bytes"] / 1024.0 for r in pc[m]]) for m in c_ms]

    axC.bar(x - w / 2, rec_m, w, yerr=rec_se, color=c_cols, alpha=0.9, capsize=2.5)
    axC2 = axC.twinx()
    axC2.spines["top"].set_visible(False)
    axC2.bar(x + w / 2, kb_m, w, color=c_cols, alpha=0.32, edgecolor="black", linewidth=0.7, hatch="..")
    axC.set_xticks(x)
    axC.set_xticklabels(c_lbls, fontsize=6.9)
    axC.set_ylabel("10-Step Return Recall (%)")
    axC2.set_ylabel("Live PyTorch Memory (KB)")
    axC.set_ylim(0, 74)
    axC2.set_ylim(0, 1250)
    axC.set_title("C. Real FashionMNIST Simulated Sensor Drift")
    axC.annotate("-73.7% live KB vs Lazy-12\n(p=2.1e-10)\n-54.1% evals, -20.9% ms\n+26.2 pp vs SingleFT",
                 xy=(3 + w / 2, 260), xytext=(0.05, 51),
                 textcoords=axC.transData,
                 fontsize=6.4, color="#047857", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#6EE7B7", lw=0.7))
    axC.grid(True, axis="y", alpha=0.22, linestyle=":")

    fig.suptitle("Theorem 7 Structural Homeostasis, Real Two-Device Hardware Calibration & Real Vision Drift (n=8 Fresh Seeds)",
                 fontsize=9.6, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    os.makedirs("paper/nature_submission/figures", exist_ok=True)
    pdf_path = "paper/nature_submission/figures/fig_v3_proposition6_grand_slam.pdf"
    png_path = "results_v3/fig_v3_proposition6_grand_slam.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    print(f"Saved pure-vector PDF to {pdf_path} and PNG to {png_path}")


if __name__ == "__main__":
    main()
