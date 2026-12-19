"""Figure Builder for MetaPhase 3.0 Phase 3.4 (H10): Quantitative Neuroscience Alignment."""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np


def plot_h10(json_path: str = "results_v3/h10_bio_alignment.json", out_path: str = "results_v3/fig_v3_h10_bio_alignment.png") -> None:
    d = json.load(open(json_path))
    bio = d["substrates"]["bio"]
    sil = d["substrates"]["silicon"]
    murray_tau = np.array(d["murray_2014_tau_ms"], dtype=np.float64)
    murray_norm = murray_tau / murray_tau.max()

    layers = np.arange(1, 6)
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5), dpi=180)
    fig.suptitle("MetaPhase 3.0 (H10) — Layer profiles under two simulated cost models", fontsize=11.5, fontweight="bold")

    # Panel A: Intrinsic Timescale Hierarchy vs. Murray et al. (Nat. Neurosci. 2014)
    ax = axes[0]
    bio_t = np.array(bio["mean_layer_taus"])
    sil_t = np.array(sil["mean_layer_taus"])
    ax.plot(layers, murray_norm, "k--o", lw=2.2, label="Prespecified increasing reference")
    ax.plot(layers, bio_t / max(bio_t.max(), 1e-6), "o-", color="#2ca02c", lw=2.2, label=f"MetaPhase 3.0 C_bio (rho={bio['rho_murray_2014_mean_curve']:+.2f})")
    ax.plot(layers, sil_t / max(sil_t.max(), 1e-6), "s:", color="#1f77b4", lw=1.8, label=f"MetaPhase 3.0 C_silicon (rho={sil['rho_murray_2014_mean_curve']:+.2f})")
    ax.set_xticks(layers)
    ax.set_xticklabels(["L1", "L2", "L3\nMid", "L4", "L5"], fontsize=8)
    ax.set_ylabel("Normalized effective timescale (tau / tau_max)")
    ax.set_title("(a) H10-A: Layer timescales")
    ax.legend(fontsize=7.6, frameon=False)

    # Panel B: Exponential Distance Rule (Markov et al., Science 2013)
    ax = axes[1]
    dists = np.array(bio["edr_dists"])
    ax.semilogy(dists, bio["mean_edr_profile"], "o-", color="#2ca02c", lw=2.2, label=f"C_bio Wiring (EDR R^2={bio['edr_r2_mean']:.2f})")
    ax.semilogy(dists, sil["mean_edr_profile"], "s:", color="#1f77b4", lw=1.8, label=f"C_silicon Wiring (EDR R^2={sil['edr_r2_mean']:.2f})")
    # Reference exponential decay line
    ref = 0.35 * np.exp(-0.28 * (dists - 1))
    ax.semilogy(dists, ref / ref.sum(), "k--", lw=1.3, alpha=0.65, label="Illustrative exponential decay")
    ax.set_xlabel("Token distance (d)")
    ax.set_ylabel("Modeled density (log scale)")
    ax.set_title("(b) H10-B: Exponential Distance Rule (EDR)")
    ax.legend(fontsize=7.6, frameon=False)

    # Panel C: Critical-Period Myelination (Bottom-Up Plasticity Closure)
    ax = axes[2]
    bio_p = np.array(bio["mean_late_plasticity"])
    sil_p = np.array(sil["mean_late_plasticity"])
    ax.plot(layers, bio_p / max(bio_p.mean(), 1e-6), "o-", color="#2ca02c", lw=2.2, label=f"C_bio Late Plasticity (rho={bio['rho_critical_period_mean_curve']:+.2f})")
    ax.plot(layers, sil_p / max(sil_p.mean(), 1e-6), "s:", color="#1f77b4", lw=1.8, label=f"C_silicon Late Plasticity (rho={sil['rho_critical_period_mean_curve']:+.2f})")
    ax.set_xticks(layers)
    ax.set_xticklabels(["L1\nEarly", "L2", "L3", "L4", "L5\nUpper"], fontsize=8)
    ax.set_ylabel("Relative Late-Stage Plasticity ||dW|| / ||W||")
    ax.set_title("(c) H10-C: Late plasticity by depth")
    ax.legend(fontsize=7.6, frameon=False)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved H10 figure to {out_path}")


if __name__ == "__main__":
    plot_h10()
