"""Figure Builder for H6: Capacity-Gated Collective Plasticity & Synergy Scaling.

Generates a 3-panel publication figure from merged `results_v2_h6/h6_{task}_merged.json`:
  (a) Test Utility U(k) vs. Active Module Count k across scales d in {32, 64, 128, 256}
  (b) Optimal k*(N) & All-6 vs. Fixed Gain Delta_U(N) vs. Parameter Count (log scale)
  (c) Pairwise Synergy I_ij(N) Transition vs. Parameter Count (log scale)
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np


def plot_h6(json_path: str, out_path: str) -> None:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    scales = data["scales"]
    dims = sorted([int(k) for k in scales.keys()])
    params = [scales[str(d)]["n_params"] for d in dims]
    task = data["task"].upper()

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=180)
    fig.suptitle(f"MetaPhase 2.0 (H6) — Module participation across widths ({task})", fontsize=12, fontweight="bold")

    # Panel A: U_max(k) across model widths
    ax = axes[0]
    palette = ["#9ecae1", "#4292c6", "#2171b5", "#08306b"]
    for idx, d in enumerate(dims):
        sc = scales[str(d)]
        ks = sorted([int(k) for k in sc["k_curve"].keys()])
        max_u = [sc["k_curve"][str(k)]["max_u"] for k in ks]
        lbl = f"d={d} ({sc['n_params']/1e3:.0f}K, k*={sc['best_k']})"
        ax.plot(ks, max_u, "o-", lw=2.0, color=palette[idx % len(palette)], label=lbl)
    ax.set_xticks(range(7))
    ax.set_xlabel("Active Self-Learning Modules (k)")
    ax.set_ylabel("Best Held-out Test Utility U_test(k)")
    ax.set_title("(a) Participation Curves Across Model Scale")
    ax.legend(fontsize=8, frameon=False)

    # Panel B: Optimal k*(N) & All-6 vs Fixed Gain vs Parameter Count
    ax = axes[1]
    best_ks = [scales[str(d)]["best_k"] for d in dims]
    adp_ks = [scales[str(d)]["adaptive"]["mean_k"] for d in dims]
    all6_gain = [scales[str(d)]["all6_minus_fixed"] for d in dims]

    ax.set_xscale("log")
    l1 = ax.plot(params, best_ks, "o-", color="#1f77b4", lw=2.2, label="Best observed k")
    l2 = ax.plot(params, adp_ks, "s--", color="#b279a2", lw=1.8, label="Adaptive Discovered k(N)")
    ax.set_ylim(0, 6.5)
    ax.set_xlabel("Model Parameters N (log scale)")
    ax.set_ylabel("Active modules", color="#1f77b4")
    ax.set_title("(b) Module counts and all-six gain")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3 = ax2.plot(params, all6_gain, "^-", color="#e45756", lw=2.0, label="All-6 vs Fixed (Delta U)")
    ax2.axhline(0.0, color="#e45756", ls=":", lw=1.0, alpha=0.7)
    ax2.set_ylabel("U(All-6) - U(Fixed)", color="#e45756")

    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], fontsize=7.8, loc="lower left", frameon=True, framealpha=0.94)

    # Panel C: Pairwise Synergy I_ij(N) vs Parameter Count
    ax = axes[2]
    ax.set_xscale("log")
    mean_syn = [scales[str(d)]["mean_pair_synergy"] for d in dims]
    ax.plot(params, mean_syn, "o-", color="#2ca02c", lw=2.4, label="Mean of six selected pairs")
    for pair_key, col, ls in [
        ("M4_optim+M6_compute", "#1f77b4", "--"),
        ("M2_arch+M4_optim", "#d62728", "--"),
        ("M1_data+M2_arch", "#ff7f0e", ":"),
    ]:
        vals = [scales[str(d)]["pair_synergies"].get(pair_key, np.nan) for d in dims]
        if not all(np.isnan(vals)):
            ax.plot(params, vals, "s", linestyle=ls, color=col, lw=1.5, alpha=0.85, label=pair_key)
    ax.axhline(0.0, color="black", lw=0.9, ls="--", alpha=0.6)
    ax.set_xlabel("Model Parameters N (log scale)")
    ax.set_ylabel("Pairwise Synergy I_ij ( >0 Coop, <0 Interf )")
    ax.set_title("(c) Pair interactions across widths")
    ax.legend(fontsize=7.5, frameon=False)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved H6 scaling figure to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--out", type=str, default="results_v2_h6/fig_h6_scaling.png")
    args = parser.parse_args()
    plot_h6(args.input, args.out)


if __name__ == "__main__":
    main()
