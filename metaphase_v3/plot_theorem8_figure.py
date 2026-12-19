"""Generate 100% pure-vector 3-panel Nature-grade figure for Theorem 8 + Blind Effective Functional Complexity."""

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
    "font.size": 8.2,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.2,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def main() -> None:
    d8 = json.load(open("results_v3/theorem8_complexity_recovery.json"))
    dl = json.load(open("results_v3/final_lifecycle_closure.json"))
    ks = d8["Ks"]
    k_effs = dl["K_effs"]

    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(11.4, 3.8), dpi=300)

    # Panel A: Complexity tracking across K in {2,4,6,8,10}
    cfg = [
        ("BelowBand_b0", "Below-Band β=0 (MAE=2.35)", "#DC2626", "--", "s"),
        ("InsideBand_Thm8", "Inside-Band (r=0.984, MAE=0.70)", "#059669", "-", "o"),
        ("AboveBand_b26", "Above-Band β=2.6 (MAE=1.13)", "#D97706", "-.", "^"),
    ]
    axA.plot([1.5, 10.5], [1.5, 10.5], color="#6B7280", linestyle=":", linewidth=1.1, label="Unit slope (m=K)")
    for reg, lbl, col, ls, mk in cfg:
        ms = [np.mean([r["n_slots_final"] for r in d8["results"][reg][f"K{K}"]]) for K in ks]
        se = [np.std([r["n_slots_final"] for r in d8["results"][reg][f"K{K}"]], ddof=1) / np.sqrt(8) for K in ks]
        axA.errorbar(ks, ms, yerr=se, label=lbl, color=col, linestyle=ls, marker=mk,
                     linewidth=2.2 if reg == "InsideBand_Thm8" else 1.5, markersize=5, capsize=2.5)
    axA.set_xticks(ks)
    axA.set_xlabel("True Latent Regimes (K)")
    axA.set_ylabel("Instantiated Slots (m_∞)")
    axA.set_title("A. Complexity Tracking & Compression")
    axA.set_ylim(1.2, 12.8)
    axA.legend(frameon=False, loc="upper left", fontsize=6.1)
    axA.grid(True, alpha=0.22, linestyle=":")

    # Panel B: Double-sided band falsification
    reg_names = ["Below\n(β=0)", "Inside\n(Thm. 8)", "Above\n(β=2.6)"]
    reg_keys = ["BelowBand_b0", "InsideBand_Thm8", "AboveBand_b26"]
    cols = ["#DC2626", "#059669", "#D97706"]
    x = np.arange(3)
    w = 0.35
    nmi_m = [np.mean([np.mean([d8["results"][rk][f"K{K}"][i]["nmi"] for K in ks]) for i in range(8)]) * 100 for rk in reg_keys]
    nmi_se = [np.std([np.mean([d8["results"][rk][f"K{K}"][i]["nmi"] for K in ks]) for i in range(8)], ddof=1) / np.sqrt(8) * 100 for rk in reg_keys]
    acc_m = [np.mean([np.mean([d8["results"][rk][f"K{K}"][i]["batch_acc"] for K in ks]) for i in range(8)]) * 100 for rk in reg_keys]
    acc_se = [np.std([np.mean([d8["results"][rk][f"K{K}"][i]["batch_acc"] for K in ks]) for i in range(8)], ddof=1) / np.sqrt(8) * 100 for rk in reg_keys]

    axB.bar(x - w / 2, nmi_m, w, yerr=nmi_se, color=cols, alpha=0.9, capsize=2.5, label="Post-Feedback NMI (×100)")
    axB.bar(x + w / 2, acc_m, w, yerr=acc_se, color=cols, alpha=0.45, edgecolor="black", linewidth=0.7, hatch="//", capsize=2.5, label="Online Acc (%)")
    axB.set_xticks(x)
    axB.set_xticklabels(reg_names)
    axB.set_ylabel("NMI (×100) / Online Acc (%)")
    axB.set_title("B. Double-Sided Band Falsification")
    axB.set_ylim(68, 102)
    axB.legend(frameon=False, loc="lower left", fontsize=6.4)
    axB.grid(True, axis="y", alpha=0.22, linestyle=":")

    # Panel C: Fixed 15 switches, Fixed K_nom=8, Fixed T=960 — Filopodia Pruning Lifecycle Closure!
    m_no = [np.mean([r["m_final"] for r in dl["NoPrune"][f"Keff{ke}"]]) for ke in k_effs]
    se_no = [np.std([r["m_final"] for r in dl["NoPrune"][f"Keff{ke}"]], ddof=1) / np.sqrt(8) for ke in k_effs]
    m_pr = [np.mean([r["m_final"] for r in dl["WithPrune"][f"Keff{ke}"]]) for ke in k_effs]
    se_pr = [np.std([r["m_final"] for r in dl["WithPrune"][f"Keff{ke}"]], ddof=1) / np.sqrt(8) for ke in k_effs]

    axC.axhline(8, color="#9CA3AF", linestyle="--", linewidth=1.1, label="Fixed Nominal K_nom = 8")
    axC.plot([1.5, 8.5], [1.5, 8.5], color="#6B7280", linestyle=":", linewidth=1.1, label="Ideal (m = K_eff)")
    axC.errorbar(k_effs, m_no, yerr=se_no, color="#0EA5E9", linestyle="--", marker="s", linewidth=1.7, markersize=5, capsize=2.5,
                 label="No Pruning (MAE=1.19, r=0.944)")
    axC.errorbar(k_effs, m_pr, yerr=se_pr, color="#059669", linestyle="-", marker="o", linewidth=2.3, markersize=6, capsize=3,
                 label="Filopodia Pruning (MAE=0.50, r=0.971)")
    axC.set_xticks(k_effs)
    axC.set_xlabel("Effective Complexity K_eff (Fixed 15 Switches, T=960)")
    axC.set_ylabel("Final Consolidated Slots (m_final)")
    axC.set_title("C. Lifecycle Closure: Filopodia Pruning")
    axC.set_ylim(1.2, 11.4)
    axC.annotate("MAE -57.9% (w_p=0.0078)\nExact: 56.2% (K=2: 8/8!)\nLive KB -14.5%, Evals -10.7%\nΔAcc = -0.001 pp (p=0.988)",
                 xy=(4, 4.38), xytext=(1.7, 8.3),
                 fontsize=6.2, color="#047857", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#6EE7B7", lw=0.7))
    axC.legend(frameon=False, loc="lower right", fontsize=5.8)
    axC.grid(True, alpha=0.22, linestyle=":")

    fig.suptitle("Theorem 8: Effective Functional Complexity Recovery Under Fixed Budget & Blind Band Calibration (n=8 Fresh Seeds)",
                 fontsize=9.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    os.makedirs("paper/nature_submission/figures", exist_ok=True)
    pdf_path = "paper/nature_submission/figures/fig_v3_theorem8_complexity_recovery.pdf"
    png_path = "results_v3/fig_v3_theorem8_complexity_recovery.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    print(f"Saved pure-vector PDF to {pdf_path} and PNG to {png_path}")


if __name__ == "__main__":
    main()
