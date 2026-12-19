"""Plot publication-grade Figure 4: Pre-Registered 15-Seed 2x2 Causal Factorial & Bio Baselines (B1)."""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REGIMES = [
    "F00_Coupled_MP2",
    "F10_Decoupled_Only",
    "F01_EIGate_Only",
    "F11_MP3_Full",
    "Bio_DualCompartment",
    "Bio_NaiveDale",
]

SHORT = {
    "F00_Coupled_MP2": "F00\nMP2\nCoupled",
    "F10_Decoupled_Only": "F10\nDecouple\nOnly",
    "F01_EIGate_Only": "F01\nE/I Gate\nOnly",
    "F11_MP3_Full": "F11\nMP3 Full\n(Ours)",
    "Bio_DualCompartment": "Dual-comp.\nproxy",
    "Bio_NaiveDale": "Naive\nDale's Law",
}

COLORS = {
    "F00_Coupled_MP2": "#64748B",
    "F10_Decoupled_Only": "#3B82F6",
    "F01_EIGate_Only": "#F59E0B",
    "F11_MP3_Full": "#0F766E",
    "Bio_DualCompartment": "#8B5CF6",
    "Bio_NaiveDale": "#DC2626",
}


def make_figure(
    json_path: str = "results_v3/h8_factorial_prereg.json",
    out_path: str = "results_v3/fig_v3_h8_factorial.png",
) -> None:
    with open(json_path) as f:
        data = json.load(f)

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=220)
    widths = ["64", "128", "256"]

    # Archived SD uses ddof=0, so divide by sqrt(n-1) for sample SEM.
    ax = axes[0]
    x = np.arange(len(widths))
    w = 0.13
    for i, reg in enumerate(REGIMES):
        vals = [data["summary"][d]["regimes"][reg]["I24_mean"] for d in widths]
        sems = [data["summary"][d]["regimes"][reg]["I24_std"] / np.sqrt(data["summary"][d]["n_seeds"] - 1) for d in widths]
        ax.bar(x + (i - 2.5) * w, vals, w, yerr=sems, capsize=2, color=COLORS[reg], label=SHORT[reg].replace("\n", " "), alpha=0.92)
    ax.axhline(0.0, color="#111111", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"d={d}\n(n=15)" for d in widths])
    ax.set_ylabel("Pairwise Synergy I₂₄ = U₁₁ − U₁₀ − U₀₁ + U₀₀")
    ax.set_title("A. Mean module interaction (± SEM)", fontweight="bold", loc="left")
    ax.legend(fontsize=7.1, ncol=2, loc="lower left", frameon=True, framealpha=0.9)

    # Panel B: d=256 (3.86M params, n=15) Head-to-Head M2+M4 & All-6 Utility
    ax = axes[1]
    s256 = data["summary"]["256"]["regimes"]
    x2 = np.arange(len(REGIMES))
    m24 = [s256[r]["M24_U_mean"] for r in REGIMES]
    m24_se = [s256[r]["M24_U_std"] / np.sqrt(data["summary"]["256"]["n_seeds"] - 1) for r in REGIMES]
    all6 = [s256[r]["All6_U_mean"] for r in REGIMES]
    all6_se = [s256[r]["All6_U_std"] / np.sqrt(data["summary"]["256"]["n_seeds"] - 1) for r in REGIMES]
    ax.bar(x2 - 0.18, m24, 0.34, yerr=m24_se, capsize=2.5, color="#0F766E", alpha=0.88, label="M2+M4 Pair U")
    ax.bar(x2 + 0.18, all6, 0.34, yerr=all6_se, capsize=2.5, color="#2563EB", alpha=0.82, label="All-6 Collective U")
    ax.set_xticks(x2)
    ax.set_xticklabels([SHORT[r] for r in REGIMES], fontsize=7.6)
    ax.set_ylabel("Held-Out Test Utility U (higher is better)")
    ax.set_ylim(-0.53, -0.34)
    ax.set_title("B. Test utility at d=256 (± SEM)", fontweight="bold", loc="left")
    ax.legend(fontsize=8.0, loc="lower right", frameon=True)

    # Panel C: Paired Delta vs F00_Coupled_MP2 on M2+M4 & All-6 across widths for F11_MP3_Full vs Bio_NaiveDale
    ax = axes[2]
    f11_m24 = [data["summary"][d]["paired_vs_F00"]["F11_MP3_Full_M24"]["delta"] for d in widths]
    f11_all6 = [data["summary"][d]["paired_vs_F00"]["F11_MP3_Full_All6"]["delta"] for d in widths]
    dale_all6 = [data["summary"][d]["paired_vs_F00"]["Bio_NaiveDale_All6"]["delta"] for d in widths]
    x3 = np.arange(len(widths))
    ax.plot(x3, f11_m24, "o-", color="#0F766E", linewidth=2.4, markersize=7, label="F11 (M2+M4)")
    ax.plot(x3, f11_all6, "s-", color="#2563EB", linewidth=2.2, markersize=6.5, label="F11 (All-6)")
    ax.plot(x3, dale_all6, "x--", color="#DC2626", linewidth=2.0, markersize=7, label="Dale constraint (All-6)")
    ax.axhline(0.0, color="#111111", linewidth=0.9, linestyle=":")
    ax.set_xticks(x3)
    ax.set_xticklabels([f"d={d}" for d in widths])
    ax.set_ylabel("Paired Utility Gain ΔU over 2.0 Coupled Baseline")
    ax.set_title("C. Changes relative to F00", fontweight="bold", loc="left")
    ax.legend(fontsize=7.6, loc="upper left", frameon=True)

    fig.suptitle(
        "MQAR   |   Optimizer separation and gating across three widths (15 paired seeds)",
        fontsize=11.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    make_figure()
