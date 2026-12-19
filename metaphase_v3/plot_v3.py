"""Publication-grade Figure Builder for MetaPhase 3.0 (H7 Dual-Substrate Phase Diagrams & H9 Lifelong Switching)."""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from metaphase_v3.substrates import RULE_NAMES

RULE_SHORT = ["R1\nBackprop", "R2\nDelta-FW", "R3\n3-Factor", "R4\nZero-Ord", "R5\nFrozen"]
RULE_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#7f7f7f"]


def plot_h7_phase_diagrams(json_path: str, out_path: str) -> None:
    d = json.load(open(json_path))
    nu_grid = d["nu_grid"]
    sigma_grid = d["sigma_grid"]
    cmap = ListedColormap(RULE_COLORS)

    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=180)
    fig.suptitle(
        f"MetaPhase 3.0 (H7) — Substrate-Conditioned Learning-Rule Phase Diagrams "
        f"(Bio vs. Silicon Mismatch: {d['substrate_mismatch_cells']}/25 = {d['substrate_mismatch_rate']*100:.0f}%)",
        fontsize=11.5,
        fontweight="bold",
    )

    for ax, sub_key, title in [
        (axes[0], "silicon", "(a) Silicon cost model"),
        (axes[1], "bio", "(b) Biological cost model"),
    ]:
        grid = d["substrates"][sub_key]["grid_winners"]
        mat = np.array([[RULE_NAMES.index(r) for r in row] for row in grid])
        ax.imshow(mat, cmap=cmap, vmin=0, vmax=4, origin="lower", aspect="auto")
        ax.set_xticks(range(len(sigma_grid)))
        ax.set_xticklabels([f"{s:.2f}" for s in sigma_grid])
        ax.set_yticks(range(len(nu_grid)))
        ax.set_yticklabels([f"{n:.2f}" for n in nu_grid])
        ax.set_xlabel("Feedback Sparsity / Non-Differentiability (sigma)")
        ax.set_ylabel("Non-Stationarity Drift Rate (nu)")
        ax.set_title(title, fontsize=10)
        for i in range(len(nu_grid)):
            for j in range(len(sigma_grid)):
                short = RULE_SHORT[mat[i, j]].replace("\n", "\n")
                ax.text(j, i, short, ha="center", va="center", color="white", fontsize=6.8, fontweight="bold")

    # Panel C: Mean Regret Across All 25 Regimes (Adaptive vs Fixed Rules)
    ax = axes[2]
    labels = ["MetaPhase 3.0\n(Adaptive)", "R1\nBackprop", "R2\nDelta-FW", "R3\n3-Factor", "R4\nZero-Ord", "R5\nFrozen"]
    sil_vals = [d["substrates"]["silicon"]["mean_regret_adaptive"]] + [
        d["substrates"]["silicon"]["mean_regret_fixed"][r] for r in RULE_NAMES
    ]
    bio_vals = [d["substrates"]["bio"]["mean_regret_adaptive"]] + [
        d["substrates"]["bio"]["mean_regret_fixed"][r] for r in RULE_NAMES
    ]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, sil_vals, width=w, color="#1f77b4", alpha=0.88, label="Silicon cost model")
    ax.bar(x + w / 2, bio_vals, width=w, color="#2ca02c", alpha=0.88, label="Bio Substrate")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Mean Regret vs. Oracle (lower is better)")
    ax.set_title("(c) All-Regime Regret: Adaptive vs. Fixed Rules")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, frameon=False)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_h9_lifelong(json_path: str, out_path: str) -> None:
    d = json.load(open(json_path))
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.6), dpi=180)
    fig.suptitle("MetaPhase 3.0 (H9) — Prior-guided Learning-Rule Switching in 4-Stage Lifelong Arena", fontsize=12, fontweight="bold")

    steps_x = np.arange(80) * 10 + 5
    cmap = ListedColormap(RULE_COLORS)

    for col, sub_key, sub_title in [(0, "silicon", "Silicon cost model"), (1, "bio", "Biological cost model")]:
        sub_d = d["substrates"][sub_key]

        # Top row: System Utility Trajectory across 4 regimes
        ax = axes[0, col]
        for m, col_c, lw, ls in [
            ("MetaPhase3_Adaptive", "#d62728", 2.4, "-"),
            ("R1_backprop", "#1f77b4", 1.5, "--"),
            ("R2_fast_delta", "#ff7f0e", 1.5, "--"),
            ("R3_three_factor", "#2ca02c", 1.5, ":"),
            ("R4_zero_order", "#9467bd", 1.2, "-."),
            ("R5_frozen", "#7f7f7f", 1.2, ":"),
        ]:
            ax.plot(steps_x, sub_d[m]["u_curve_binned"], color=col_c, lw=lw, ls=ls, label=f"{m.replace('MetaPhase3_', 'MP3 ')} ({sub_d[m]['mean_utility']:.3f})")
        for x_b in (200, 400, 600):
            ax.axvline(x_b, color="black", ls="--", lw=0.9, alpha=0.5)
        ax.set_title(f"({ 'a' if col==0 else 'b' }) {sub_title}: Utility Across Regime Shifts")
        ax.set_ylabel("System Utility U(t)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.3, frameon=False, loc="lower left", ncol=2)
        bottom, top = ax.get_ylim()
        ax.set_ylim(bottom - 0.25 * (top - bottom), top)

        # Bottom row: Autonomous Rule Selection Strip (Seed 0)
        ax2 = axes[1, col]
        traj = np.array(sub_d["MetaPhase3_Adaptive"]["rule_traj_seed0"]).reshape(1, -1)
        ax2.imshow(traj, cmap=cmap, vmin=0, vmax=4, aspect="auto", extent=[0, 800, 0, 1])
        for x_b in (200, 400, 600):
            ax2.axvline(x_b, color="white", ls="--", lw=1.4)
        for st in d["stages"]:
            mid = 0.5 * (st["start"] + st["end"])
            ax2.text(mid, 1.015, st["name"], ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax2.set_yticks([])
        ax2.set_xlabel("Lifetime Step (t)")
        ax2.set_title(f"({ 'c' if col==0 else 'd' }) {sub_title}: Selected rules (first seed)", pad=28)

    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c, label=r.replace("\n", " ")) for c, r in zip(RULE_COLORS, RULE_SHORT)],
               loc="lower center", ncol=5, frameon=False)
    plt.tight_layout(rect=[0, 0.055, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    plot_h7_phase_diagrams("results_v3/phase_diagram_h7.json", "results_v3/fig_v3_phase_diagrams.png")
    plot_h9_lifelong("results_v3/lifelong_arena_h9.json", "results_v3/fig_v3_lifelong_switching.png")
