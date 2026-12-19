"""Plot publication-grade Pillar 3 Figure: First-Principles Physical Phase Diagram of 'Why the Brain Does Not Use Backprop'."""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_figure(
    json_path: str = "results_v3/why_brain_no_bp_firstprinciples.json",
    out_path: str = "results_v3/fig_v3_why_brain_no_bp.png",
) -> None:
    data = json.load(open(json_path))
    taus = data["meta"]["tau_grid"]
    lams = data["meta"]["lam_grid"]
    grid = data["grid"]

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=220)

    # Panel A: 2D Continuous Physical Phase Diagram (Delta U = Best_Local - Exact_BP)
    diff_mat = np.zeros((len(taus), len(lams)))
    win_mat = data["summary"]["winners_grid"]
    for ti, tau in enumerate(taus):
        for li, lam in enumerate(lams):
            c = grid[f"tau{tau}_lam{lam}"]
            best_loc = max(c["R2_Fast_Delta"]["u_mean"], c["R3_Three_Factor"]["u_mean"])
            diff_mat[ti, li] = best_loc - c["R1_Exact_BP"]["u_mean"]

    ax = axes[0]
    vmax = max(abs(diff_mat.min()), abs(diff_mat.max()), 0.2)
    im = ax.imshow(diff_mat, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(lams)))
    ax.set_xticklabels([f"{l:.1f}" for l in lams])
    ax.set_yticks(range(len(taus)))
    ax.set_yticklabels([f"{t}" for t in taus])
    ax.set_xlabel("3D Physical Wiring & Tape Cost λ_phys")
    ax.set_ylabel("Backward Conduction Delay τ_bp (steps)")
    ax.set_title("A. Physical Phase Diagram (Local − Exact BP)", fontweight="bold", loc="left")
    for ti in range(len(taus)):
        for li in range(len(lams)):
            w_short = "BP" if win_mat[ti][li] == "R1_Exact_BP" else ("FD" if win_mat[ti][li] == "R2_Fast_Delta" else "3F")
            val = diff_mat[ti, li]
            txt_col = "white" if abs(val) > 0.45 * vmax else "#111111"
            ax.text(li, ti, f"{w_short}\n{val:+.2f}", ha="center", va="center", fontsize=7.2, color=txt_col, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("ΔU (Local − Exact BP)", fontsize=8.0)

    # Panel B: Pure Asynchronous Conduction Staleness (lambda_phys = 0.0 -> ZERO wiring cost!)
    ax = axes[1]
    rule_specs = [
        ("R1_Exact_BP", "#2563EB", "s-", "R1 Exact Backprop"),
        ("R4_Feedback_Align", "#F59E0B", "^--", "R4 Feedback Alignment (Lillicrap '16)"),
        ("R2_Fast_Delta", "#0F766E", "o-", "R2 Local Fast-Delta (Zero Delay Lock)"),
        ("R3_Three_Factor", "#8B5CF6", "v:", "R3 Local Three-Factor"),
        ("R5_Zero_Order", "#94A3B8", "x:", "R5 Zero-Order Perturbation"),
    ]
    for r, col, mk, lb in rule_specs:
        ys = [grid[f"tau{t}_lam0.0"][r]["u_mean"] for t in taus]
        se = [grid[f"tau{t}_lam0.0"][r]["u_std"] / np.sqrt(15.0) for t in taus]
        ax.errorbar(taus, ys, yerr=se, fmt=mk, color=col, linewidth=2.1, markersize=5.5, capsize=2.5, label=lb)
    ax.set_xlabel("Backward Conduction Delay τ_bp (steps)")
    ax.set_ylabel("Net Utility U (λ_phys = 0, Zero Wiring Cost!)")
    ax.set_title("B. Pure Conduction Staleness Kills BP Even at λ=0", fontweight="bold", loc="left")
    ax.legend(fontsize=7.3, loc="lower left", frameon=True, framealpha=0.92)

    # Panel C: Silicon Corner (tau=0, lam=0) vs. Biological Corner (tau=4, lam=1.0)
    ax = axes[2]
    comp_rules = ["R1_Exact_BP", "R4_Feedback_Align", "R2_Fast_Delta", "R3_Three_Factor", "R6_BrainSilicon_Hybrid"]
    comp_labels = ["Exact\nBP", "Feedback\nAlign", "Fast\nDelta", "Three-\nFactor", "Brain-Silicon\nHybrid"]
    sil_u = [grid["tau0_lam0.0"][r]["u_mean"] for r in comp_rules]
    bio_u = [grid["tau4_lam1.0"][r]["u_mean"] for r in comp_rules]
    x = np.arange(len(comp_rules))
    ax.bar(x - 0.18, sil_u, 0.34, color="#2563EB", alpha=0.88, label="Silicon Corner (τ=0, λ=0)")
    ax.bar(x + 0.18, bio_u, 0.34, color="#0F766E", alpha=0.88, label="Biological Corner (τ=4, λ=1.0)")
    ax.set_xticks(x)
    ax.set_xticklabels(comp_labels, fontsize=8.0)
    ax.set_ylabel("Net Utility U (higher is better)")
    ax.set_title("C. Substrate Flip: Silicon vs. Biology", fontweight="bold", loc="left")
    ax.legend(fontsize=7.8, loc="lower left", frameon=True)

    fig.suptitle(
        "First-Principles Derivation of Why the Brain Does Not Use Backprop (Zero Hardcoded Penalty, n=15 Pre-Registered Seeds)",
        fontsize=11.3, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    make_figure()
