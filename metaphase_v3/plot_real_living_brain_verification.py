"""100% Pure-Vector Publication Figure: Strict Zero-Leakage 39-Session (10 Independent Mice, 33,958 Neurons)
Living Brain Verification + OOS Mechanistic SHAP + Cross-Species Connectomes.
"""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    d39 = json.load(open("results_v3/real_living_brain_39sessions_strict.json"))
    d_mac = json.load(open("results_v3/macaque_reciprocal_breakdown_prediction.json"))
    d_cel = json.load(open("results_v3/celegans_neuron_only_reciprocity.json"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.8), dpi=230)
    fig.patch.set_facecolor("white")

    # --- Panel A: Animal-Level (n=10 Mice, 39 Sessions) Post-Error State Gating ---
    ax = axes[0, 0]
    tb = d39["test_B_post_error_gating"]
    vals_a = [tb["animal_rew_mean"], tb["animal_err_mean"]]
    bars_a = ax.bar([0, 1], vals_a, color=["#D97706", "#059669"], edgecolor="#111827", linewidth=0.9, width=0.46)
    for br, v in zip(bars_a, vals_a):
        ax.text(br.get_x() + br.get_width() / 2, v + 0.0012, f"{v:.4f}", ha="center", va="bottom", fontsize=10.2, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["After Reward\n(feedback = +1)", "After Error\n(feedback = −1)"], fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Normalized Next-Trial State Jump  ||Δr|| / √N", fontsize=9.6)
    ax.set_ylim(0, max(vals_a) * 1.25)
    ax.set_title(
        f"A. In Vivo Post-Error State Gating (33,958 Living Neurons)\n"
        f"Animal-Level: {tb['animal_lower_count']}/10 Mice (p={tb['animal_t_p']:.4f}, W_p={tb['animal_wilcoxon_p']:.4f}) | "
        f"Session: {tb['session_lower_count']}/39 (p={tb['session_t_p']:.1e})",
        fontsize=9.2, fontweight="bold", pad=8,
    )

    # --- Panel B: 100% Zero-Leakage Strict Prequential Benchmark (39 Sessions / 10 Mice) ---
    ax = axes[0, 1]
    tc = d39["test_C_zero_leakage_benchmark"]
    au = tc["session_utility_means"]
    st = tc["session_paired_tests"]
    at = tc["animal_paired_tests"]
    items = [
        ("Naive\nDale", au["P3_Naive_BioMimic_Dale"], "#9CA3AF"),
        ("Pure Silicon\n(BP)", au["P1_Pure_Silicon_BP"], "#2563EB"),
        ("Pure Biology\n(Local)", au["P2_Pure_Bio_Local"], "#D97706"),
        ("Unified\nMP3", au["P4_Unified_SelfLearn"], "#059669"),
    ]
    ref_bp = au["P1_Pure_Silicon_BP"]
    rels = [it[1] - ref_bp for it in items]
    bars_b = ax.bar(range(4), rels, color=[it[2] for it in items], edgecolor="#111827", linewidth=0.9, width=0.55)
    ax.axhline(0.0, color="#111827", linewidth=1.0)
    for br, rm, (_, am, _) in zip(bars_b, rels, items):
        y_t = rm + (0.012 if rm >= 0 else -0.015)
        ax.text(br.get_x() + br.get_width() / 2, y_t, f"{rm:+.3f}\n(U={am:.3f})",
                ha="center", va="bottom" if rm >= 0 else "top", fontsize=8.8, fontweight="bold")
    ax.set_xticks(range(4))
    ax.set_xticklabels([it[0] for it in items], fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Zero-Leakage Utility Gain vs. Pure BP (ΔU) ↑", fontsize=9.6)
    ax.set_ylim(min(rels) - 0.11, max(rels) + 0.11)
    ax.set_title(
        f"B. Zero-Leakage Online Learning on 39 Real Mouse Sessions (10 Mice)\n"
        f"vs BP: 10/10 Mice (p={at['vs_Pure_Silicon_BP']['t_p']:.1e}) | vs Bio: 30/39 Sess (p={st['vs_Pure_Bio_Local']['t_p']:.1e}), 8/10 Mice (p={at['vs_Pure_Bio_Local']['t_p']:.3f})",
        fontsize=8.9, fontweight="bold", pad=8,
    )

    # --- Panel C: 5-Fold OOS Mechanistic TreeSHAP on 468 Zero-Leakage Living-Mouse Runs ---
    ax = axes[1, 0]
    sh = d39["mechanistic_oos_shap_468runs"]
    sorted_sh = sorted(sh["mean_abs_shap"].items(), key=lambda kv: kv[1], reverse=True)
    fy = np.arange(len(sorted_sh))
    f_vals = [kv[1] for kv in sorted_sh]
    f_cols = ["#1F2937", "#D97706", "#059669", "#2563EB", "#7C3AED", "#6B7280"]
    bars_c = ax.barh(fy, f_vals, color=f_cols[:len(sorted_sh)], edgecolor="#111827", linewidth=0.85, height=0.58)
    for br, v in zip(bars_c, f_vals):
        ax.text(v + 0.0025, br.get_y() + br.get_height() / 2, f"{v:.4f}", va="center", ha="left", fontsize=8.8, fontweight="bold")
    ax.set_yticks(fy)
    ax.set_yticklabels([kv[0] for kv in sorted_sh], fontsize=9.0, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Out-of-Sample Mean |TreeSHAP| (5-Fold CV, Zero Paradigm IDs)", fontsize=9.3)
    ax.set_xlim(0, max(f_vals) * 1.24)
    ax.set_title(
        f"C. Mechanistic OOS TreeSHAP on 468 Real-Mouse Runs\n"
        f"(Continuous Physical/Adaptive Observables Only, 5-Fold CV R² = {sh['oos_cv_r2']:.4f})",
        fontsize=9.8, fontweight="bold", pad=8,
    )

    # --- Panel D: Cross-Species Neuron-Only Connectome Reciprocity ---
    ax = axes[1, 1]
    rec_m = d_mac["reciprocal_vs_distance"]
    sp_labels = [
        "Macaque Short\n(<20 mm)",
        "Macaque Long\n(>35 mm)",
        "C. elegans Short\n(277 Neurons, Q1)",
        "C. elegans Long\n(277 Neurons, Q4)",
    ]
    sp_vals = [
        rec_m["short_lt20mm_rate"] * 100.0,
        rec_m["long_gt35mm_rate"] * 100.0,
        d_cel["short_q25_rate"] * 100.0,
        d_cel["long_q75_rate"] * 100.0,
    ]
    sp_cols = ["#2563EB", "#1D4ED8", "#D97706", "#B45309"]
    bars_d = ax.bar(range(4), sp_vals, color=sp_cols, edgecolor="#111827", linewidth=0.9, width=0.55)
    for br, v in zip(bars_d, sp_vals):
        ax.text(br.get_x() + br.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.6, fontweight="bold")
    ax.set_xticks(range(4))
    ax.set_xticklabels(sp_labels, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Reciprocal Bidirectional Pathway Rate (%) ↓", fontsize=9.6)
    ax.set_ylim(0, 112)
    ax.set_title(
        f"D. Cross-Species Neuron-Only Reciprocity (Corollary 5)\n"
        f"Macaque (perm p=0.0002) | C. elegans (Zero Muscles: ρ={d_cel['spearman_rho']:+.3f}, p=7e-5)",
        fontsize=9.4, fontweight="bold", pad=8,
    )

    fig.suptitle(
        "Zero-Leakage Verification Across 39 Living Mouse Sessions (10 Mice, 33,958 Neurons) & Cross-Species Connectomes",
        fontsize=12.4, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_png = "results_v3/fig_v3_real_living_brain_verification.png"
    out_pdf = "results_v3/fig_v3_real_living_brain_verification.pdf"
    plt.savefig(out_png, dpi=230)
    plt.savefig(out_pdf)
    plt.close()
    print(f"Saved -> {out_png} & {out_pdf}")


if __name__ == "__main__":
    main()
