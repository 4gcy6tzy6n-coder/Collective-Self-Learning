"""Plot publication-grade Figure 6: Prior-Free Physical 3D Wiring (H10) & Real Silicon Hardware Calibration."""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_figure(
    h10_path: str = "results_v3/h10_priorfree.json",
    h10_td_path: str = "results_v3/h10_taskdriven_priorfree.json",
    hw_path: str = "results_v3/silicon_hw_calibration.json",
    out_path: str = "results_v3/fig_v3_h10_priorfree_and_hw.png",
) -> None:
    d1 = json.load(open(h10_path))
    d2 = json.load(open(h10_td_path))
    hw = json.load(open(hw_path))

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7), dpi=220)

    # Panel A: Prior-Free Exponential Distance Rule (EDR) R^2 (2 independent experiments x 10 seeds)
    ax = axes[0]
    cats = ["Single-Task\n3D Slab (n=10)", "Hierarchical\nDual-Task (n=10)"]
    bio_edr = [d1["summary"]["bio_edr_r2_mean"], d2["summary"]["bio_edr_mean"]]
    sil_edr = [d1["summary"]["sil_edr_r2_mean"], d2["summary"]["sil_edr_mean"]]
    x = np.arange(2)
    ax.bar(x - 0.18, bio_edr, 0.34, color="#0F766E", label="Wiring + activity costs")
    ax.bar(x + 0.18, sil_edr, 0.34, color="#64748B", label="Dense control")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Directional log-linear fit score")
    ax.set_title("A. Distance fit without exponential kernels", fontweight="bold", loc="left")
    ax.text(0, 0.99, f"p = {d1['summary']['edr_t_p']:.3g}", ha="center", fontsize=8.2, fontweight="bold", color="#0F766E")
    ax.text(1, 0.95, f"p = {d2['summary']['edr_t_p']:.3g}", ha="center", fontsize=8.2, fontweight="bold", color="#0F766E")
    ax.legend(fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)

    # Panel B: Causal Dissociation (EDR Emerges, Murray Timescale Gradient Does NOT From Wiring Alone, Accuracy Trade-Off)
    ax = axes[1]
    metrics = ["EDR Fit\n(R²)", "Recall Acc\n(Fraction)", "Timescale ρ\n(depth)"]
    bio_m = [d1["summary"]["bio_edr_r2_mean"], d1["summary"]["bio_acc_mean"], d1["summary"]["bio_rho_mean"]]
    sil_m = [d1["summary"]["sil_edr_r2_mean"], d1["summary"]["sil_acc_mean"], d1["summary"]["sil_rho_mean"]]
    x2 = np.arange(3)
    ax.bar(x2 - 0.18, bio_m, 0.34, color="#0F766E", label="Wiring + activity costs")
    ax.bar(x2 + 0.18, sil_m, 0.34, color="#2563EB", label="Silicon Dense")
    ax.axhline(0.0, color="#111111", linewidth=0.9)
    ax.set_xticks(x2)
    ax.set_xticklabels(metrics)
    ax.set_ylim(-0.75, 1.1)
    ax.set_ylabel("Metric Value")
    ax.set_title("B. Single-task results", fontweight="bold", loc="left")
    ax.text(1, 0.89, f"{100*(bio_m[1]-sil_m[1]):+.1f} pp\np = {d1['summary']['acc_t_p']:.3f}", ha="center", fontsize=7.6, color="#DC2626", fontweight="bold")
    ax.text(2, 0.12, f"p = {d1['summary']['rho_t_p']:.3f}", ha="center", fontsize=7.4, color="#475569")
    ax.legend(fontsize=8.0, loc="lower left", frameon=True)

    # Panel C: Real Silicon Hardware Cost Calibration (R1..R5 wall-clock overhead relative to R5_frozen)
    ax = axes[2]
    rules = ["R5_frozen", "R2_fast_delta", "R1_backprop", "R4_zero_order", "R3_three_factor"]
    r_labels = ["R5\nFrozen", "R2\nFast-Delta", "R1\nBackprop", "R4\nZero-Order", "R3\nLocal 3F"]
    r_colors = ["#64748B", "#0F766E", "#2563EB", "#F59E0B", "#DC2626"]
    vals_512 = [hw["measurements"]["512"][r]["rel_to_frozen"] for r in rules]
    bars = ax.bar(np.arange(len(rules)), vals_512, color=r_colors, alpha=0.9)
    ax.axhline(1.0, color="#111111", linewidth=0.8, linestyle=":")
    ax.set_xticks(np.arange(len(rules)))
    ax.set_xticklabels(r_labels, fontsize=8.2)
    ax.set_ylabel("Measured Step Latency Relative to Frozen (×)")
    ax.set_ylim(0, 4.35)
    ax.set_title("C. Step latency on MPS (width 512)", fontweight="bold", loc="left")
    for b, v in zip(bars, vals_512):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}×", ha="center", fontsize=8.0, fontweight="bold")

    fig.suptitle(
        "Simulated wiring constraints and measured MPS latency",
        fontsize=11.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    make_figure()
