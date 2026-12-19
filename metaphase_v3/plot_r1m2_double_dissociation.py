"""Publication-grade 4-panel figure for R1-M2 Symmetric 2x2 Mechanistic Double-Dissociation & Additivity Proof."""

from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    in_path = "results_v3/r1m2_orthogonal_dissociation.json"
    out_path = "results_v3/fig_v3_r1m2_double_dissociation.png"
    with open(in_path, "r") as f:
        data = json.load(f)

    s = data["summary"]
    ch = s["channels"]
    u_fresh = s["test_utility"]
    u_pool = s.get("pooled_n30_utility", u_fresh)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), dpi=220)
    fig.patch.set_facecolor("white")

    colors = ["#7B8794", "#2B6CB0", "#D97706", "#059669"]
    labels = ["F00\n(Coupled)", "F10\n(Decouple)", "F01\n(E/I Gate)", "F11\n(Both)"]
    keys = ["F00", "F10", "F01", "F11"]
    x = np.arange(4)

    # --- Panel A: Channel 1 (M4 -> Arch LR Leakage & Grad Cosine) ---
    ax = axes[0, 0]
    c1_leak = ch["C1_arch_lr_m4_leakage"]
    vals_a = [c1_leak["cell_means"][k] for k in keys]
    errs_a = [c1_leak["cell_stds"][k] / np.sqrt(c1_leak["n"]) for k in keys]
    bars = ax.bar(x, vals_a, yerr=errs_a, capsize=4, color=colors, edgecolor="#1F2937", linewidth=0.9, width=0.58)
    for b, v in zip(bars, vals_a):
        ax.text(b.get_x() + b.get_width() / 2, v + max(errs_a) * 0.35 + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("M4 → Arch LR Leakage  (|lr - lr₀| / lr₀) ↓", fontsize=10)
    ax.set_title(
        f"A. Channel 1: Optimizer-State Coupling\n"
        f"Decouple Δ={c1_leak['main_decouple']['mean']:+.3f} (p={c1_leak['main_decouple']['t_p']:.1e}) | "
        f"E/I Gate Δ={c1_leak['main_ei_gate']['mean']:+.3f}",
        fontsize=10.5, fontweight="bold", pad=10,
    )
    ax.set_ylim(0, max(vals_a) * 1.28 + 0.05)

    # --- Panel B: Channel 2 (Weight LR Turbulence) ---
    ax = axes[0, 1]
    c2_wlr = ch["C2_weight_lr_rel_swing"]
    vals_b = [c2_wlr["cell_means"][k] for k in keys]
    errs_b = [c2_wlr["cell_stds"][k] / np.sqrt(c2_wlr["n"]) for k in keys]
    bars = ax.bar(x, vals_b, yerr=errs_b, capsize=4, color=colors, edgecolor="#1F2937", linewidth=0.9, width=0.58)
    for b, v in zip(bars, vals_b):
        ax.text(b.get_x() + b.get_width() / 2, v + max(errs_b) * 0.35 + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Stage-1 Weight LR Turbulence  (|lr - lr₀| / lr₀) ↓", fontsize=10)
    ax.set_title(
        f"B. Channel 2: Stage-1 Plasticity Turbulence\n"
        f"E/I Gate Δ={c2_wlr['main_ei_gate']['mean']:+.3f} (p={c2_wlr['main_ei_gate']['t_p']:.1e}) | "
        f"Decouple Δ={c2_wlr['main_decouple']['mean']:+.3f} (p={c2_wlr['main_decouple']['t_p']:.2f})",
        fontsize=10.5, fontweight="bold", pad=10,
    )
    ax.set_ylim(0, max(vals_b) * 1.28 + 0.05)

    # --- Panel C: 2x2 Mechanistic Double-Dissociation Matrix (|Cohen's d| capped at 5 for visual clarity) ---
    ax = axes[1, 0]
    metrics = [
        ("C1_arch_lr_m4_leakage", "C1: Arch-LR\nLeakage"),
        ("C1_arch_grad_cosine", "C1: Arch-Grad\nAlignment"),
        ("C2_weight_lr_rel_swing", "C2: Weight-LR\nTurbulence"),
        ("C2_weight_wd_excess", "C2: Weight-WD\nShock"),
    ]
    raw_d = np.zeros((2, len(metrics)))
    disp_d = np.zeros((2, len(metrics)))
    p_mat = np.ones((2, len(metrics)))
    for j, (mk, _) in enumerate(metrics):
        d_dec = abs(ch[mk]["main_decouple"]["cohen_d"])
        d_ei = abs(ch[mk]["main_ei_gate"]["cohen_d"])
        raw_d[0, j] = d_dec
        raw_d[1, j] = d_ei
        disp_d[0, j] = min(d_dec, 4.0)
        disp_d[1, j] = min(d_ei, 4.0)
        p_mat[0, j] = ch[mk]["main_decouple"]["t_p"]
        p_mat[1, j] = ch[mk]["main_ei_gate"]["t_p"]

    im = ax.imshow(disp_d, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=4.0)
    ax.grid(False)
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels([m[1] for m in metrics], fontsize=9)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Decouple\nMain Effect", "E/I Gate\nMain Effect"], fontsize=10, fontweight="bold")
    for i in range(2):
        for j in range(len(metrics)):
            val = raw_d[i, j]
            pv = p_mat[i, j]
            stars = "***" if pv < 1e-3 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else "ns"))
            txt_c = "white" if disp_d[i, j] > 2.0 else "#111827"
            ax.text(j, i, f"|d|={val:.2f}\n({stars})", ha="center", va="center", color=txt_c, fontsize=9, fontweight="bold")
    ax.axvline(1.5, color="#DC2626", linestyle="--", linewidth=1.8)
    ax.set_title("C. Mechanistic 2×2 Double-Dissociation Matrix (|Cohen's d|)", fontsize=10.5, fontweight="bold", pad=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("|Cohen's d| (capped at 4.0)", fontsize=8.5)

    # --- Panel D: Formal Utility Additivity Proof (Pooled n=30: Main Effects + TOST + JZS BF01) ---
    ax = axes[1, 1]
    eff_names = ["Decouple\nMain Effect", "E/I Gate\nMain Effect", "Joint Gain\n(F11 - F00)", "2×2 Interaction\n(I_2x2)"]
    eff_objs = [u_pool["main_decouple"], u_pool["main_ei_gate"], u_pool["joint_gain"], u_pool["interaction"]]
    eff_colors = ["#2B6CB0", "#D97706", "#059669", "#6B7280"]
    y_pos = np.arange(len(eff_names))
    means = [o["mean"] for o in eff_objs]
    ci_lo = [o["mean"] - o["ci95_lo"] for o in eff_objs]
    ci_hi = [o["ci95_hi"] - o["mean"] for o in eff_objs]

    # Shade TOST equivalence zone for interaction
    delta_eq = 0.030
    ax.axvspan(-delta_eq, delta_eq, color="#DCFCE7", alpha=0.65, label=f"TOST Equiv. Zone [±{delta_eq:.3f}]")
    ax.axvline(0.0, color="#111827", linestyle="-", linewidth=1.0)
    ax.axvline(-delta_eq, color="#15803D", linestyle=":", linewidth=1.2)
    ax.axvline(delta_eq, color="#15803D", linestyle=":", linewidth=1.2)

    for idx_e in range(len(eff_names)):
        ax.errorbar(
            means[idx_e], y_pos[idx_e],
            xerr=[[ci_lo[idx_e]], [ci_hi[idx_e]]],
            fmt="o", color=eff_colors[idx_e], ecolor=eff_colors[idx_e],
            elinewidth=2.4, capsize=5, markersize=8,
        )
        p_txt = f"p={eff_objs[idx_e]['t_p']:.4f}"
        ax.text(
            eff_objs[idx_e]["ci95_hi"] + 0.003, y_pos[idx_e],
            f"{means[idx_e]:+.4f} ({p_txt})",
            va="center", ha="left", fontsize=9, fontweight="bold", color=eff_colors[idx_e],
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(eff_names, fontsize=9.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Held-Out Test Utility Effect (95% CI)", fontsize=10)
    bf01 = u_pool["jzs_bf01_interaction"]
    p_tost30 = u_pool["tost_030"]["p_tost"]
    ax.set_title(
        f"D. Utility Additivity Proof (Pooled n={u_pool['n']}, d=256)\n"
        f"JZS BF₀₁ = {bf01:.2f} | TOST(±0.030) p = {p_tost30:.4f}",
        fontsize=10.2, fontweight="bold", pad=10,
    )
    ax.set_xlim(-0.045, max(o["ci95_hi"] for o in eff_objs) + 0.055)
    ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.16), fontsize=8.5, frameon=True)

    fig.suptitle(
        "R1-M2 Resolution: Mechanistic 2×2 Double-Dissociation & Statistical Additivity of Optimizer Decoupling vs. E/I Gating",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close()
    print(f"Saved figure -> {out_path}")


if __name__ == "__main__":
    main()
