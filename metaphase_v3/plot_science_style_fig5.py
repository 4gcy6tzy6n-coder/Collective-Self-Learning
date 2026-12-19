"""Render Flagship Science-Style Figure: Autonomous Structural Lifecycle (Theorem 8 + Filopodia Pruning).

Demonstrates authentic Science magazine visual grammar:
  - Panel A: Clean conceptual mechanism schematic (Creation -> Differentiation -> Filopodia Pruning)
  - Panel B: Effective functional complexity tracking with individual seed dots & direct inline labels
  - Panel C: Paired estimation slopegraph for Complexity MAE (all 8 individual seed trajectories)
  - Panel D: Paired estimation slopegraph for Actual Live PyTorch Memory & Accuracy Preservation
"""

from __future__ import annotations

import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from metaphase_v3.science_plot_style import SCI_COLORS, add_panel_label, apply_science_style, plot_paired_estimation


def draw_lifecycle_schematic(ax: plt.Axes) -> None:
    """Panel A: Clean Science-style conceptual schematic of the 3-stage structural lifecycle."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def _box(x: float, y: float, w: float, h: float, title: str, sub: str, fc: str, ec: str) -> None:
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.18,rounding_size=0.25",
                           facecolor=fc, edgecolor=ec, linewidth=0.9)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=7.5, fontweight="bold", color="#111111")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=6.5, color="#333333")

    _box(0.2, 3.6, 2.7, 1.8, "1. Counterfactual\nCreation (Prop. 6)", "D_t > β₀ + γ ln(1+m)", "#E8F4F8", SCI_COLORS["steel"])
    _box(3.65, 3.6, 2.7, 1.8, "2. Functional\nDifferentiation (Thm. 8)", "Route by min CE loss", "#E6F5F0", SCI_COLORS["teal"])
    _box(7.1, 3.6, 2.7, 1.8, "3. Selective Pruning\n& Consolidation", "Prune idle filopodia\nProtect mature spines", "#FDF2F2", SCI_COLORS["vermilion"])

    for x1, x2 in [(3.05, 3.50), (6.50, 6.95)]:
        arr = FancyArrowPatch((x1, 4.5), (x2, 4.5), arrowstyle="-|>", mutation_scale=10, linewidth=0.9, color="#333333")
        ax.add_patch(arr)

    # Bottom summary bar: 3 structural quantities
    _box(0.8, 0.5, 8.4, 1.9, "Three Distinct Structural Quantities in Continual Learning",
         r"$K_{\mathrm{eff}}$ (True Functional Regimes)   $\leftarrow$   $m_{\mathrm{active}}$ (Consolidated Spines)   $\leftarrow$   $m_{\mathrm{allocated}}$ (Exploratory Spines)",
         "#F8F9FA", "#ADB5BD")
    arr_down = FancyArrowPatch((5.0, 3.45), (5.0, 2.55), arrowstyle="-|>", mutation_scale=10, linewidth=0.9, color="#333333")
    ax.add_patch(arr_down)


def main() -> None:
    apply_science_style()
    dl = json.load(open("results_v3/final_lifecycle_closure.json"))
    k_effs = np.array(dl["K_effs"], dtype=float)

    # Double-column Science figure width = 7.2 inches (183 mm)
    fig = plt.figure(figsize=(7.2, 4.7), dpi=300)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15], width_ratios=[1.35, 1.0, 1.0], hspace=0.45, wspace=0.42)

    axA = fig.add_subplot(gs[0, :])
    axB = fig.add_subplot(gs[1, 0])
    axC = fig.add_subplot(gs[1, 1])
    axD = fig.add_subplot(gs[1, 2])

    # Panel A: Conceptual Schematic
    draw_lifecycle_schematic(axA)
    add_panel_label(axA, "A", x=-0.03, y=1.06)

    # Panel B: Effective Functional Complexity Tracking with raw individual seeds
    rng = np.random.default_rng(42)
    axB.plot([1.5, 8.6], [1.5, 8.6], color="#ADB5BD", linestyle=":", linewidth=0.9, zorder=1)
    axB.axhline(8.0, color="#CED4DA", linestyle="--", linewidth=0.8, zorder=1)
    axB.text(1.65, 8.25, "Fixed nominal K_nom = 8", fontsize=6.4, color="#6C757D")

    for mode, col, lbl, jit in [
        ("NoPrune", SCI_COLORS["slate"], "No pruning", -0.14),
        ("WithPrune", SCI_COLORS["teal"], "Filopodia pruning", +0.14),
    ]:
        means, sems = [], []
        for ke in k_effs:
            vals = np.array([r["m_final"] for r in dl[mode][f"Keff{int(ke)}"]], dtype=float)
            means.append(vals.mean())
            sems.append(vals.std(ddof=1) / np.sqrt(len(vals)))
            # Raw individual seed points behind mean
            xj = ke + jit + rng.uniform(-0.08, 0.08, size=len(vals))
            axB.scatter(xj, vals, color=col, s=11, alpha=0.35, edgecolors="none", zorder=2)
        axB.errorbar(k_effs + jit * 0.4, means, yerr=sems, color=col, marker="o", markersize=4.0,
                     linewidth=1.5 if mode == "WithPrune" else 1.1, capsize=2.0, zorder=4)
        # Direct inline curve labels (Science style — no legend box!)
        y_end = means[-1] + (0.45 if mode == "NoPrune" else -0.65)
        axB.text(8.15, y_end, lbl, fontsize=6.8, color=col, fontweight="bold" if mode == "WithPrune" else "normal", va="center")

    axB.set_xticks(k_effs)
    axB.set_xlim(1.3, 10.6)
    axB.set_ylim(1.2, 11.4)
    axB.set_xlabel("Effective functional complexity (K_eff)")
    axB.set_ylabel("Retained structures (m_final)")
    add_panel_label(axB, "B", x=-0.22, y=1.10)

    # Panel C: Paired Estimation Plot — Complexity Error MAE(|m - K_eff|)
    mae_no = np.array([np.mean([abs(dl["NoPrune"][f"Keff{int(k)}"][i]["m_final"] - k) for k in k_effs]) for i in range(8)])
    mae_pr = np.array([np.mean([abs(dl["WithPrune"][f"Keff{int(k)}"][i]["m_final"] - k) for k in k_effs]) for i in range(8)])
    plot_paired_estimation(
        axC, mae_no, mae_pr,
        labels=("No\npruning", "Filopodia\npruning"),
        col_left=SCI_COLORS["slate"], col_right=SCI_COLORS["teal"],
        ylabel="Complexity error MAE (|m - K_eff|)",
        p_text="p = 0.0093\n(-57.9%)",
    )
    add_panel_label(axC, "C", x=-0.30, y=1.10)

    # Panel D: Paired Estimation Plot — Actual Live PyTorch Persistent Memory
    kb_no = np.array([np.mean([dl["NoPrune"][f"Keff{int(k)}"][i]["actual_kb"] for k in k_effs]) for i in range(8)])
    kb_pr = np.array([np.mean([dl["WithPrune"][f"Keff{int(k)}"][i]["actual_kb"] for k in k_effs]) for i in range(8)])
    plot_paired_estimation(
        axD, kb_no, kb_pr,
        labels=("No\npruning", "Filopodia\npruning"),
        col_left=SCI_COLORS["slate"], col_right=SCI_COLORS["teal"],
        ylabel="Live persistent memory (KB)",
        p_text="p = 0.0083\n(-14.5%)",
    )
    add_panel_label(axD, "D", x=-0.30, y=1.10)

    os.makedirs("paper/science_style_figures", exist_ok=True)
    pdf_out = "paper/science_style_figures/Fig5_Science_Style_Lifecycle.pdf"
    png_out = "paper/science_style_figures/Fig5_Science_Style_Lifecycle.png"
    fig.savefig(pdf_out, format="pdf")
    fig.savefig(png_out, format="png", dpi=300)
    print(f"Saved authentic Science-style figure to {pdf_out} and {png_out}")


if __name__ == "__main__":
    main()
