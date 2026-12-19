"""Generate 100% pure-vector Nature-grade 4-panel figure for Confirmatory Unknown-K Nonlinear Benchmark."""

from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.2,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def main() -> None:
    d = json.load(open("results_v3/confirmatory_dynamic_vs_fixed_nonlinear.json"))
    s = d["summary"]
    ks = [3, 6, 12]
    k_keys = ["K3", "K6", "K12"]

    colors = {
        "M1_Modular_Diag": "#8C8C8C",
        "M2_Fixed3_CE": "#D97706",
        "M3_Fixed6_CE": "#2563EB",
        "M4_Fixed12_CE": "#7C3AED",
        "M5_Dynamic_MP3": "#059669",
    }
    labels = {
        "M1_Modular_Diag": "512-Form Modular Diag",
        "M2_Fixed3_CE": "Fixed-3 CE",
        "M3_Fixed6_CE": "Fixed-6 CE",
        "M4_Fixed12_CE": "Fixed-12 CE",
        "M5_Dynamic_MP3": "Virtual-Spine Dynamic MP3",
    }
    markers = {
        "M1_Modular_Diag": "x",
        "M2_Fixed3_CE": "s",
        "M3_Fixed6_CE": "^",
        "M4_Fixed12_CE": "D",
        "M5_Dynamic_MP3": "o",
    }

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.8), dpi=300)
    axA, axB, axC, axD = axes.ravel()

    # Panel A: Batch-weighted online accuracy vs K
    for pol in ["M1_Modular_Diag", "M2_Fixed3_CE", "M3_Fixed6_CE", "M4_Fixed12_CE", "M5_Dynamic_MP3"]:
        means = [np.mean([r["batch_acc"] * 100 for r in d["multi_k"][kk][pol]]) for kk in k_keys]
        sems = [np.std([r["batch_acc"] * 100 for r in d["multi_k"][kk][pol]], ddof=1) / np.sqrt(8) for kk in k_keys]
        ls = "--" if pol == "M4_Fixed12_CE" else "-"
        lw = 2.4 if pol == "M5_Dynamic_MP3" else 1.6
        axA.errorbar(ks, means, yerr=sems, label=labels[pol], color=colors[pol], marker=markers[pol],
                     linestyle=ls, linewidth=lw, markersize=5.5, capsize=3, zorder=5 if pol == "M5_Dynamic_MP3" else 3)
    axA.set_xticks(ks)
    axA.set_xlabel("Unknown Number of Nonlinear Rules (K)")
    axA.set_ylabel("Batch-Weighted Online Acc (%)")
    axA.set_title("A. Online Accuracy Across Unknown K (n=8 Fresh Seeds)")
    axA.set_ylim(54, 91)
    axA.grid(True, alpha=0.22, linestyle=":")
    axA.legend(frameon=False, loc="lower left")

    # Panel B: 10-step return recall vs K
    for pol in ["M1_Modular_Diag", "M2_Fixed3_CE", "M3_Fixed6_CE", "M4_Fixed12_CE", "M5_Dynamic_MP3"]:
        means = [np.mean([r["return_recall_10"] * 100 for r in d["multi_k"][kk][pol]]) for kk in k_keys]
        sems = [np.std([r["return_recall_10"] * 100 for r in d["multi_k"][kk][pol]], ddof=1) / np.sqrt(8) for kk in k_keys]
        ls = "--" if pol == "M4_Fixed12_CE" else "-"
        lw = 2.4 if pol == "M5_Dynamic_MP3" else 1.6
        axB.errorbar(ks, means, yerr=sems, label=labels[pol], color=colors[pol], marker=markers[pol],
                     linestyle=ls, linewidth=lw, markersize=5.5, capsize=3, zorder=5 if pol == "M5_Dynamic_MP3" else 3)
    axB.set_xticks(ks)
    axB.set_xlabel("Unknown Number of Nonlinear Rules (K)")
    axB.set_ylabel("Immediate 10-Step Return Recall (%)")
    axB.set_title("B. Zero-Overlap Return Recall (Fixed-3/6 Overflow)")
    axB.set_ylim(25, 95)
    axB.annotate("Fixed-3 overflow\n(-31.6 pp, p=8.8e-8)", xy=(12, 32.8), xytext=(7.2, 33),
                 arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.0), fontsize=7.3, color="#B45309")
    axB.grid(True, alpha=0.22, linestyle=":")

    # Panel C: Pareto Frontier (Unknown-K Avg Return Recall vs Routing FLOPs/Step)
    for pol in ["M2_Fixed3_CE", "M3_Fixed6_CE", "M4_Fixed12_CE", "M5_Dynamic_MP3"]:
        u = s["unknown_K_avg"][pol]
        sz = 140 if pol == "M5_Dynamic_MP3" else 85
        axC.scatter(u["evals"], u["return_recall_10"] * 100, s=sz, color=colors[pol], marker=markers[pol],
                    edgecolors="black" if pol == "M5_Dynamic_MP3" else "none", linewidth=1.2, zorder=5)
        offset = (-0.3, 2.3) if pol == "M5_Dynamic_MP3" else (0.35, -1.0)
        if pol == "M4_Fixed12_CE":
            offset = (-3.7, -3.5)
        elif pol == "M3_Fixed6_CE":
            offset = (0.35, -2.5)
        axC.annotate(
            f"{labels[pol]}\n({u['evals']:.2f} evals, {u['latency_ms']:.1f} ms)",
            xy=(u["evals"], u["return_recall_10"] * 100),
            xytext=(u["evals"] + offset[0], u["return_recall_10"] * 100 + offset[1]),
            fontsize=7.2,
            color=colors[pol],
            fontweight="bold" if pol == "M5_Dynamic_MP3" else "normal",
        )
    axC.annotate("", xy=(5.45, 76.83), xytext=(11.75, 76.83),
                 arrowprops=dict(arrowstyle="<->", color="#059669", lw=1.4, ls="--"))
    axC.text(8.6, 77.7, "-56.1% FLOPs\n-31.9% Latency\n(p=5.1e-11)", ha="center", fontsize=7.2, color="#047857", fontweight="bold")
    axC.set_xlim(1.8, 13.5)
    axC.set_ylim(56, 83)
    axC.set_xlabel("Mean Routing Slot Evaluations / Step (FLOPs Proxy)")
    axC.set_ylabel("Unknown-K Mean Return Recall (%)")
    axC.set_title("C. Pareto Dominance Over Fixed Expert Banks")
    axC.grid(True, alpha=0.22, linestyle=":")

    # Panel D: Single-sample (b=1) online feedback on nonlinear K=3
    b1_pols = ["M6_SingleSlot_FT", "M2_Fixed3_CE", "M4_Fixed12_CE", "M5_Dynamic_MP3"]
    b1_names = ["SingleSlot\nFT", "Fixed-3\nCE", "Fixed-12\nCE", "Virtual-Spine\nDynamic MP3"]
    b1_cols = ["#9CA3AF", "#D97706", "#7C3AED", "#059669"]
    x = np.arange(len(b1_pols))
    w = 0.36
    b1_acc = [np.mean([r["batch_acc"] * 100 for r in d["b1_single_sample"][p]]) for p in b1_pols]
    b1_rec = [np.mean([r["return_recall_10"] * 100 for r in d["b1_single_sample"][p]]) for p in b1_pols]
    b1_acc_se = [np.std([r["batch_acc"] * 100 for r in d["b1_single_sample"][p]], ddof=1) / np.sqrt(8) for p in b1_pols]
    b1_rec_se = [np.std([r["return_recall_10"] * 100 for r in d["b1_single_sample"][p]], ddof=1) / np.sqrt(8) for p in b1_pols]

    axD.bar(x - w/2, b1_acc, w, yerr=b1_acc_se, color=b1_cols, alpha=0.65, capsize=2.5, label="Online Acc (%)")
    axD.bar(x + w/2, b1_rec, w, yerr=b1_rec_se, color=b1_cols, alpha=1.0, edgecolor="black", linewidth=0.7, capsize=2.5, label="Return Recall (%)")
    axD.set_xticks(x)
    axD.set_xticklabels(b1_names, fontsize=7.5)
    axD.set_ylim(30, 76)
    axD.set_ylabel("Accuracy / Return Recall (%)")
    axD.set_title("D. Single-Sample Online Feedback (b=1, Nonlinear K=3)")
    axD.annotate("+18.3 pp recall vs SingleSlot\n(8/8 seeds, p=2.2e-5)\n-43.2% evals vs Fixed-12",
                 xy=(3 + w/2, 62.5), xytext=(0.45, 67.5),
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1), fontsize=7.2, color="#047857", fontweight="bold")
    axD.legend(frameon=False, loc="lower right")
    axD.grid(True, axis="y", alpha=0.22, linestyle=":")

    fig.suptitle("Confirmatory Unknown-K Nonlinear Benchmark: Zero-Hyperparameter Virtual-Spine Dynamic Expansion",
                 fontsize=10.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])

    os.makedirs("paper/nature_submission/figures", exist_ok=True)
    pdf_path = "paper/nature_submission/figures/fig_v3_confirmatory_dynamic_vs_fixed.pdf"
    png_path = "results_v3/fig_v3_confirmatory_dynamic_vs_fixed.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    print(f"Saved pure-vector PDF to {pdf_path} and PNG to {png_path}")


if __name__ == "__main__":
    main()
