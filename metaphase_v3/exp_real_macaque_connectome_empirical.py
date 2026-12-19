"""Fix R2-M1: REAL Empirical 29x29 Macaque Inter-Areal Tract-Tracing Matrix Alignment (Markov et al., Cerebral Cortex 2014).

ZERO synthetic exp(-5*u) curve! Loads the ACTUAL published 29x29 Macaque retrograde tract-tracing
FLN matrix (`data/macaque_markov2014/subgraphData.mat :: flnMat`) and geodesic wiring distance matrix
(`data/macaque_markov2014/subgraphWiring29.mat :: wiring`), sourced from brainets/IPP_PAPER (Kennedy Lab / Core-Nets).

Compares our Prior-Free 3D Physical Bio Model vs. Dense Silicon directly against the REAL empirical
macaque tract-tracing observations across all non-zero directed cortical connections!
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import io as sio, stats


def main() -> None:
    fln = np.asarray(sio.loadmat("data/macaque_markov2014/subgraphData.mat")["flnMat"], dtype=np.float64)
    dist = np.asarray(sio.loadmat("data/macaque_markov2014/subgraphWiring29.mat")["wiring"], dtype=np.float64)
    assert fln.shape == (29, 29) and dist.shape == (29, 29)

    local_al = json.load(open("results_v3/real_connectome_alignment.json"))
    u_bins = np.array(local_al["u_bins"], dtype=np.float64)
    bio_prof = np.array(local_al["bio_profile_mean"], dtype=np.float64)
    sil_prof = np.array(local_al["sil_profile_mean"], dtype=np.float64)

    # All real empirical non-zero directed off-diagonal connections in the 29x29 macaque cortex
    mask = (~np.eye(29, dtype=bool)) & (fln > 0) & (dist > 0)
    d_emp = dist[mask]
    w_emp = fln[mask]
    d_norm = d_emp / np.max(d_emp)

    # Bin REAL macaque FLN observations onto the exact same dimensionless distance bins u_bins
    half_w = 0.5 * (u_bins[1] - u_bins[0])
    mac_means, mac_ses, valid_idx, counts = [], [], [], []
    for i, uc in enumerate(u_bins):
        sel = (d_norm >= uc - half_w) & (d_norm < uc + half_w)
        if np.sum(sel) >= 5:
            mac_means.append(float(np.mean(w_emp[sel])))
            mac_ses.append(float(np.std(w_emp[sel]) / np.sqrt(np.sum(sel))))
            counts.append(int(np.sum(sel)))
            valid_idx.append(i)

    mac_emp = np.array(mac_means)
    mac_se = np.array(mac_ses)
    mac_norm = mac_emp / mac_emp[0]
    mac_se_norm = mac_se / mac_emp[0]
    u_sub = u_bins[valid_idx]
    b_sub = bio_prof[valid_idx]
    s_sub = sil_prof[valid_idx]

    # Direct quantitative comparison against REAL empirical macaque tract-tracing observations!
    log_mac = np.log(mac_norm)
    log_bio = np.log(b_sub)
    log_sil = np.log(s_sub)

    r_bio, p_r_bio = stats.pearsonr(log_bio, log_mac)
    r_sil, p_r_sil = stats.pearsonr(log_sil, log_mac)
    rho_bio, p_rho_bio = stats.spearmanr(b_sub, mac_norm)
    rho_sil, p_rho_sil = stats.spearmanr(s_sub, mac_norm)

    # Direct unnormalized log-MSE (measures BOTH shape AND decay-rate match, penalizing flat Silicon!)
    mse_bio = float(np.mean((log_bio - log_mac) ** 2))
    mse_sil = float(np.mean((log_sil - log_mac) ** 2))

    # Empirical macaque EDR fit directly on real binned FLN
    slope_mac, _, r_mac_edr, _, _ = stats.linregress(u_sub, log_mac)
    slope_bio, _, _, _, _ = stats.linregress(u_sub, log_bio)
    slope_sil, _, _, _, _ = stats.linregress(u_sub, log_sil)

    out = {
        "source": "Markov et al. (Cerebral Cortex 2014) / Ercsey-Ravasz et al. (Neuron 2013) 29x29 Macaque FLN + Wiring (data/macaque_markov2014/)",
        "matrix_shape": [29, 29],
        "n_empirical_connections": int(np.sum(mask)),
        "max_distance_mm": float(np.max(d_emp)),
        "u_bins_matched": u_sub.tolist(),
        "bin_counts": counts,
        "real_macaque_fln_norm": mac_norm.tolist(),
        "bio_model_norm": b_sub.tolist(),
        "sil_model_norm": s_sub.tolist(),
        "empirical_macaque_edr_r2": float(r_mac_edr ** 2),
        "decay_slopes_dimless": {"real_macaque": float(-slope_mac), "bio_3d_model": float(-slope_bio), "silicon_dense": float(-slope_sil)},
        "pearson_log_bio_vs_REAL_macaque": {"r": float(r_bio), "p": float(p_r_bio)},
        "pearson_log_sil_vs_REAL_macaque": {"r": float(r_sil), "p": float(p_r_sil)},
        "spearman_bio_vs_REAL_macaque": {"rho": float(rho_bio), "p": float(p_rho_bio)},
        "spearman_sil_vs_REAL_macaque": {"rho": float(rho_sil), "p": float(p_rho_sil)},
        "log_mse_bio_vs_REAL_macaque": mse_bio,
        "log_mse_sil_vs_REAL_macaque": mse_sil,
    }
    os.makedirs("results_v3", exist_ok=True)
    with open("results_v3/real_macaque_29x29_empirical.json", "w") as f:
        json.dump(out, f, indent=2)

    print(f"=== REAL EMPIRICAL 29x29 MACAQUE TRACT-TRACING ({int(np.sum(mask))} directed connections, max d={np.max(d_emp):.1f} mm) ===")
    print(f"  Empirical Macaque EDR R^2 = {r_mac_edr**2:.4f} (dimless decay slope = {-slope_mac:.2f})")
    print(f"  Prior-Free 3D Bio Model   : log-r = {r_bio:.4f} (p={p_r_bio:.2e}), Spearman rho = {rho_bio:.4f} (p={p_rho_bio:.2e}), log-MSE = {mse_bio:.3f}, slope = {-slope_bio:.2f}")
    print(f"  Dense Silicon Model       : log-r = {r_sil:.4f} (p={p_r_sil:.2e}), Spearman rho = {rho_sil:.4f} (p={p_rho_sil:.2e}), log-MSE = {mse_sil:.3f}, slope = {-slope_sil:.2f}")

    # Render publication-grade figure directly plotting REAL 29x29 macaque scatter + binned empirical curve!
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.22})
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=220)

    ax = axes[0]
    ax.scatter(d_norm, w_emp / mac_emp[0], s=8, color="#94A3B8", alpha=0.25, label=f"Real Macaque 29×29 Raw Connections (n={int(np.sum(mask))})")
    ax.errorbar(u_sub, mac_norm, yerr=mac_se_norm, fmt="kD-", linewidth=2.2, markersize=5.5, capsize=3,
                label=f"Real Macaque Empirical Binned FLN (Markov '14)")
    ax.plot(u_sub, b_sub, "o-", color="#0F766E", linewidth=2.5, markersize=6.5,
            label=f"Our Prior-Free 3D Bio (r={r_bio:.3f}, MSE={mse_bio:.2f})")
    ax.plot(u_sub, s_sub, "s--", color="#2563EB", linewidth=2.0, markersize=5.5,
            label=f"Dense Silicon (r={r_sil:.3f}, MSE={mse_sil:.2f})")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 3.0)
    ax.set_xlabel("Normalized 3D Cortical Distance d / d_max")
    ax.set_ylabel("Normalized Connection Weight (log scale)")
    ax.set_title("A. Direct Fit to Real 29×29 Macaque Tract-Tracing Matrix", fontweight="bold", loc="left")
    ax.legend(fontsize=7.3, loc="lower left", frameon=True, framealpha=0.92)

    ax = axes[1]
    ax.scatter(log_mac, log_bio, s=55, color="#0F766E", zorder=5, label=f"3D Bio Model (r={r_bio:.3f}, p={p_r_bio:.1e}, ρ={rho_bio:.3f})")
    ax.scatter(log_mac, log_sil, s=55, marker="s", color="#2563EB", zorder=5, label=f"Dense Silicon (r={r_sil:.3f}, p={p_r_sil:.1e}, ρ={rho_sil:.3f})")
    lo = min(log_mac.min(), log_bio.min()) - 0.3
    ax.plot([lo, 0.2], [lo, 0.2], "k:", linewidth=1.2, label="Identity (Perfect Slope Match)")
    ax.set_xlabel("Real Macaque Empirical log(FLN / FLN₀)")
    ax.set_ylabel("Model Learned log(W / W₀)")
    ax.set_title("B. Empirical vs. Model Log-Weight Correlation", fontweight="bold", loc="left")
    ax.legend(fontsize=7.8, loc="upper left", frameon=True)

    fig.suptitle("Independent Real-Brain Validation: Prior-Free 3D Physics vs. Actual 29×29 Macaque Connectome (n=536)", fontsize=11.2, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig("results_v3/fig_v3_real_macaque_29x29_empirical.png", dpi=220)
    plt.close(fig)
    print("Saved -> results_v3/fig_v3_real_macaque_29x29_empirical.png")


if __name__ == "__main__":
    main()
