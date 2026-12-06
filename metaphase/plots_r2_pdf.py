"""Generate Round-2 Supplementary vector PDF figures (figS17.pdf and figS18.pdf) from real RTX 4080 SUPER & R2-1 data."""

from __future__ import annotations

import json
import os
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.gridspec import GridSpec
import numpy as np


PALETTE = {
    "cobalt": ("#3B5374", "#9BB4D0", "#E3ECF5"),
    "sage": ("#4A755E", "#9ABFA9", "#E6F1EA"),
    "ochre": ("#B28A3E", "#DEC285", "#F8F1DF"),
    "terracotta": ("#A85846", "#D99B8A", "#F7E8E3"),
    "plum": ("#5F5A7B", "#ABA6C4", "#EEEBF5"),
    "slate": ("#525860", "#BAC0C8", "#F1F3F5"),
}

OPS4 = ["local_kernel", "ssm_linear", "fast_weight_ttt", "global_attn"]
OP_COLOR = {"local_kernel": "plum", "ssm_linear": "sage", "fast_weight_ttt": "ochre", "global_attn": "cobalt"}
OP_LABEL = {"local_kernel": "Local Kernel", "ssm_linear": "Gated SSM", "fast_weight_ttt": "Fast-Weight TTT", "global_attn": "Global Attention"}
OP_SHORT = {"local_kernel": "Local", "ssm_linear": "SSM", "fast_weight_ttt": "TTT", "global_attn": "Attn"}


def setup_science_style() -> None:
    font_dir = "/System/Library/Fonts/Supplemental"
    for fn in ["Times New Roman.ttf", "Times New Roman Bold.ttf", "Times New Roman Italic.ttf", "Times New Roman Bold Italic.ttf"]:
        fp = os.path.join(font_dir, fn)
        if os.path.exists(fp):
            fm.fontManager.addfont(fp)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.titlesize": 8.2,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 6.9,
        "ytick.labelsize": 6.9,
        "legend.fontsize": 6.3,
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "axes.edgecolor": "#333840",
        "axes.linewidth": 0.65,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def despine(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, linestyle=":", linewidth=0.45, color="#D8DCE2", alpha=0.8)


def tag_panel(ax: plt.Axes, letter: str, x: float = -0.17, y: float = 1.09) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9.8, fontweight="bold", va="top", ha="left", color="#1A1E24")


def save_supp(fig: plt.Figure, name: str) -> None:
    out_dir = os.environ.get("METAPHASE_FIG_DIR", "figures")
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, name), format="pdf", dpi=300)
    plt.close(fig)


def build_figS17(r2: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(11.0, 6.3))
    gs_top = GridSpec(1, 3, figure=fig, left=0.065, right=0.975, top=0.92, bottom=0.56, wspace=0.32)
    gs_bot = GridSpec(1, 3, figure=fig, left=0.065, right=0.975, top=0.43, bottom=0.09, wspace=0.54)

    r22 = r2["r2_2_length"]
    r23 = r2["r2_3_theory_nas"]
    r24 = r2["r2_4_cross_task"]

    # Panel A: Anchor-normalized hardware cost scaling N in {48, 96, 192, 384} (d=128)
    ax = fig.add_subplot(gs_top[0, 0])
    despine(ax, "y")
    lens = [48, 96, 192, 384]
    for op in OPS4:
        ck = OP_COLOR[op]
        edge, fill, _ = PALETTE[ck]
        meas = [
            r22["calibration_n48_n96"]["128"]["48"]["hw_costs"][op],
            r22["calibration_n48_n96"]["128"]["96"]["hw_costs"][op],
            r22["ood_evaluation"]["128"]["192"]["gt_hw_costs"][op],
            r22["ood_evaluation"]["128"]["384"]["gt_hw_costs"][op],
        ]
        pred = [
            r22["calibration_n48_n96"]["128"]["96"]["hw_costs"][op],
            r22["frozen_predictions"]["128"]["192"]["pred_costs"][op],
            r22["frozen_predictions"]["128"]["384"]["pred_costs"][op],
        ]
        ax.plot(lens, meas, "-o", color=edge, mfc=fill, mec=edge, ms=4.8, lw=1.4, label=OP_SHORT[op])
        ax.plot([96, 192, 384], pred, "--", color=edge, lw=1.0, alpha=0.72)
    ax.axvspan(140, 415, color=PALETTE["cobalt"][2], alpha=0.45, zorder=0)
    ax.axvline(140, color="#64748B", ls=":", lw=0.8)
    ax.text(275, 2.38, "OOD forecast\n(frozen @ N=48,96)", fontsize=6.4, color="#334155", ha="center", va="top")
    ax.set_xticks(lens)
    ax.set_xlabel("Sequence length N")
    ax.set_ylabel(r"Anchor-scaled energy $C_k(N,d)$")
    ax.set_ylim(0.0, 2.55)
    ax.legend(loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.4, fontsize=6.1)
    tag_panel(ax, "A")

    # Panel B: R2-2 OOD accuracy & Spearman alignment vs uncalibrated baseline
    ax = fig.add_subplot(gs_top[0, 1])
    despine(ax, "y")
    labels_b = ["d=64\nN=192", "d=64\nN=384", "d=128\nN=192", "d=128\nN=384"]
    keys_b = [("64", "192"), ("64", "384"), ("128", "192"), ("128", "384")]
    xb = np.arange(len(keys_b))
    accs = [100.0 * r22["ood_evaluation"][dm][nl]["pred_vs_gt_acc"] for dm, nl in keys_b]
    cell_rs = [100.0 * r22["ood_evaluation"][dm][nl]["alignment_stats"]["mean_within_cell_spearman_r"] for dm, nl in keys_b]
    pool_rs = [100.0 * r22["ood_evaluation"][dm][nl]["alignment_stats"]["pooled_spearman_r"] for dm, nl in keys_b]
    w = 0.25
    ax.bar(xb - w, accs, width=w, color=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], lw=0.85, label="Grid Match (%)")
    ax.bar(xb, cell_rs, width=w, color=PALETTE["sage"][1], edgecolor=PALETTE["sage"][0], lw=0.85, label=r"Cell $r \times 100$")
    ax.bar(xb + w, pool_rs, width=w, color=PALETTE["plum"][1], edgecolor=PALETTE["plum"][0], lw=0.85, label=r"Pooled $r \times 100$")
    ax.axhline(37.5, color=PALETTE["terracotta"][0], ls="--", lw=1.0, label="Prior N=192 (37.5%)")
    for idx_i, val in enumerate(accs):
        ax.text(xb[idx_i] - w, val + 1.8, f"{val:.0f}%", ha="center", va="bottom", fontsize=6.1, color=PALETTE["cobalt"][0])
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b)
    ax.set_ylim(0, 134)
    ax.set_ylabel("Out-of-distribution score (%)")
    ax.legend(loc="upper center", ncol=2, columnspacing=0.8, fontsize=5.8)
    tag_panel(ax, "B")

    # Panel C: R2-3 Multi-layer NAS Regret across 2L/3L/4L
    ax = fig.add_subplot(gs_top[0, 2])
    despine(ax, "y")
    spaces = ["2L_space16", "3L_space64", "4L_space256"]
    sp_labels = ["2L (16)", "3L (64)", "4L (256)"]
    methods_c = [
        ("FairNAS_Full", "FairNAS (960)", "terracotta"),
        ("SPOS_Full", "SPOS (960)", "ochre"),
        ("TheoryFairNAS_50pct", "TheoryFairNAS (480)", "cobalt"),
        ("TheoryFairNAS_25pct", "TheoryFairNAS (240)", "sage"),
    ]
    xc = np.arange(len(spaces))
    w_c = 0.19
    for mi, (mk, mlbl, ck) in enumerate(methods_c):
        vals = [r23["spaces"][sp]["methods"][mk]["mean_regret"] for sp in spaces]
        pos = xc + (mi - 1.5) * w_c
        ax.bar(pos, vals, width=w_c, color=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.8, label=mlbl)
        for p_x, v in zip(pos, vals):
            if v < 0.02:
                ax.text(p_x, v + 0.022, f"{v:.4f}" if v > 0 else "0", ha="center", va="bottom", fontsize=5.2, color=PALETTE[ck][0])
    ax.set_xticks(xc)
    ax.set_xticklabels(sp_labels)
    ax.set_ylabel(r"Standalone free-energy regret $\Delta\mathcal{F}$")
    ax.set_ylim(0, 1.24)
    ax.legend(loc="upper left", ncol=1, fontsize=5.8)
    tag_panel(ax, "C")

    # Panel D: R2-3 Search Energy (J) vs Standalone Free Energy Frontier
    ax = fig.add_subplot(gs_bot[0, 0])
    despine(ax, "both")
    markers_sp = {"2L_space16": "o", "3L_space64": "s", "4L_space256": "^"}
    for mk, mlbl, ck in methods_c:
        es = [r23["spaces"][sp]["methods"][mk]["mean_search_energy_j"] for sp in spaces]
        fes = [r23["spaces"][sp]["methods"][mk]["mean_true_fe"] for sp in spaces]
        ax.plot(es, fes, "-", color=PALETTE[ck][0], lw=1.1, alpha=0.75)
        for sp, e_v, fe_v in zip(spaces, es, fes):
            ax.scatter([e_v], [fe_v], marker=markers_sp[sp], s=36, color=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=1.0, zorder=4)
    ax.annotate("", xy=(900, 0.34), xytext=(3100, 1.04), arrowprops=dict(arrowstyle="->", color=PALETTE["cobalt"][0], lw=1.0, connectionstyle="arc3,rad=-0.20"))
    ax.text(2950, 0.52, "Pareto gain:\n2.5-5.5x less energy", fontsize=6.2, color=PALETTE["cobalt"][0], ha="center")
    for sp, mk_s in markers_sp.items():
        ax.scatter([], [], marker=mk_s, s=26, color="#FFFFFF", edgecolor="#334155", label=sp.replace("_space", " (") + ")")
    for mk, mlbl, ck in methods_c:
        ax.plot([], [], "-o", color=PALETTE[ck][0], mfc=PALETTE[ck][1], ms=4.4, lw=1.2, label=mlbl)
    ax.set_xlabel("GPU search energy on RTX 4080 SUPER (J)")
    ax.set_ylabel(r"Selected architecture $\mathcal{F}_{\mathrm{standalone}}$")
    ax.set_ylim(0.05, 1.44)
    ax.set_xlim(150, 4450)
    ax.legend(loc="upper left", ncol=1, fontsize=5.3)
    tag_panel(ax, "D")

    # Panel E: R2-1 Theorem 3 SGD vs AdamW Two-Regime Empirical Check (verified task-1696)
    ax = fig.add_subplot(gs_bot[0, 1])
    despine(ax, "y")
    ratios = np.array([1, 10, 30, 100])
    x_r = np.arange(len(ratios))
    sgd_dtheta = [0.126, 0.947, 1.904, 3.446]
    adam_dtheta = [0.005, -0.094, 0.190, 8.810]
    sgd_disp_norm = [x / 0.157 for x in [0.157, 0.134, 0.112, 0.084]]
    adam_disp_norm = [x / 60.956 for x in [60.956, 58.397, 59.485, 25.811]]

    ax.plot(x_r, sgd_dtheta, "-o", color=PALETTE["cobalt"][0], mfc=PALETTE["cobalt"][1], lw=1.5, ms=4.8, label=r"SGD $\Delta\theta$ (L)")
    ax.plot(x_r, adam_dtheta, "-s", color=PALETTE["terracotta"][0], mfc=PALETTE["terracotta"][1], lw=1.5, ms=4.8, label=r"AdamW $\Delta\theta$ (L)")
    ax.set_ylabel(r"Logit gap $\Delta\theta$")
    ax.set_ylim(-0.8, 11.2)
    ax.set_xticks(x_r)
    ax.set_xticklabels([f"r={r}" for r in ratios])
    ax.set_xlabel(r"Timescale ratio $r = \eta_\theta / \eta_w$")

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.plot(x_r, sgd_disp_norm, "--o", color=PALETTE["sage"][0], mfc="#FFFFFF", lw=1.2, ms=4.0, label="SGD disp. (R)")
    ax_r.plot(x_r, adam_disp_norm, "--s", color=PALETTE["ochre"][0], mfc="#FFFFFF", lw=1.2, ms=4.0, label="AdamW disp. (R)")
    ax_r.set_ylabel("Norm. slow disp.", fontsize=7.6)
    ax_r.set_ylim(0.0, 1.38)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, columnspacing=0.6, fontsize=5.3)
    tag_panel(ax, "E")

    # Panel F: R2-4 Cross-Task 60-Step Early Probe vs 360-Step Ground Truth
    ax = fig.add_subplot(gs_bot[0, 2])
    despine(ax, "x")
    items_f = [
        ("Wave: Local", r24["families"]["wave_oscillator"]["local_damped"]),
        ("Code: L64 λ=.8", r24["families"]["python_code_lm"]["L64_lam0.8"]),
        ("Code: L512 λ=.8", r24["families"]["python_code_lm"]["L512_lam0.8"]),
        ("Graph: 1-hop", r24["families"]["graph_hop_routing"]["local_1hop"]),
        ("Wave: Harmonic", r24["families"]["wave_oscillator"]["long_harmonic"]),
        ("Code: L64 λ=0", r24["families"]["python_code_lm"]["L64_lam0.0"]),
        ("Graph: 2-hop", r24["families"]["graph_hop_routing"]["multihop_2hop"]),
    ]
    y_f = np.arange(len(items_f))[::-1]
    for yi, (lbl_f, rec_f) in zip(y_f, items_f):
        pred_op = rec_f["probe_pred"]
        gt_op = rec_f["gt_winner"]
        gap = max(0.0, rec_f["gt_fe"][pred_op] - rec_f["gt_fe"][gt_op])
        is_hit = bool(rec_f["match"])
        ck = "cobalt" if is_hit else "terracotta"
        ax.hlines(yi, 0.0, max(gap, 0.006), color=PALETTE[ck][0], lw=1.8)
        ax.scatter([gap], [yi], s=44, color=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=1.0, zorder=4)
        status_txt = f"Hit ({OP_SHORT[pred_op]})" if is_hit else f"{OP_SHORT[pred_op]} vs {OP_SHORT[gt_op]} (+{gap:.2f})"
        ax.text(gap + 0.014, yi, status_txt, va="center", ha="left", fontsize=5.8, color=PALETTE[ck][0])
    ax.axvline(0.0, color="#475569", lw=0.8, ls="--")
    ax.set_yticks(y_f)
    ax.set_yticklabels([x[0] for x in items_f], fontsize=6.3)
    ax.set_xlabel(r"Full-horizon FE regret ($\Delta\mathcal{F}$)")
    ax.set_xlim(-0.02, 0.48)
    ax.text(0.35, 5.2, "4/4 local/\npenalized hits", fontsize=6.1, color=PALETTE["cobalt"][0], ha="center")
    ax.text(0.36, 1.9, "0/3 un-equilibrated\nslow induction", fontsize=6.1, color=PALETTE["terracotta"][0], ha="center")
    tag_panel(ax, "F", x=-0.28)

    save_supp(fig, "figS17.pdf")


def build_figS18(r2: Dict[str, Any], audit_r21: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(10.5, 6.2))
    gs = GridSpec(2, 3, figure=fig, left=0.070, right=0.975, top=0.92, bottom=0.10, wspace=0.35, hspace=0.42)

    r25 = r2["r2_5_pde_pareto"]["models"]
    r26 = r2["r2_6_noneq"]
    hw = r26["cross_hardware_energy_transfer"]

    # Panel A: R2-6C Cross-Hardware Total vs Idle-Subtracted Dynamic Energy Transfer
    ax = fig.add_subplot(gs[0, 0])
    despine(ax, "y")
    c4090_tot = audit_r21["e5_dynamic_vs_total"]["c_tot_norm"]
    c4090_dyn = audit_r21["e5_dynamic_vs_total"]["c_dyn_norm"]
    c4080_tot = hw["c_energy_tot_norm"]
    c4080_dyn = hw["c_energy_dyn_norm"]

    xa = np.arange(len(OPS4))
    wa = 0.19
    ax.bar(xa - 1.5 * wa, [c4090_tot[o] for o in OPS4], width=wa, color=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], lw=0.8, label=r"4090 $C_E^{\mathrm{tot}}$")
    ax.bar(xa - 0.5 * wa, [c4080_tot[o] for o in OPS4], width=wa, color=PALETTE["terracotta"][1], edgecolor=PALETTE["terracotta"][0], lw=0.8, label=r"4080S $C_E^{\mathrm{tot}}$ (42.9W idle)")
    ax.bar(xa + 0.5 * wa, [c4090_dyn[o] for o in OPS4], width=wa, color=PALETTE["sage"][1], edgecolor=PALETTE["sage"][0], lw=0.8, label=r"4090 $C_E^{\mathrm{dyn}}$")
    ax.bar(xa + 1.5 * wa, [c4080_dyn[o] for o in OPS4], width=wa, color=PALETTE["plum"][1], edgecolor=PALETTE["plum"][0], lw=0.8, label=r"4080S $C_E^{\mathrm{dyn}}$")
    ax.set_xticks(xa)
    ax.set_xticklabels([OP_SHORT[o] for o in OPS4])
    ax.set_ylabel(r"Normalized Joules cost ($L=1024$)")
    ax.set_ylim(0, 1.08)
    ax.text(2.45, 0.90, "Idle-sub.\nrestores order", fontsize=6.0, color=PALETTE["plum"][0], ha="center")
    ax.legend(loc="upper left", ncol=1, fontsize=5.6)
    tag_panel(ax, "A")

    # Panel B: R2-6A Multi-Scale Temperature Susceptibility chi_max(T)
    ax = fig.add_subplot(gs[0, 1])
    despine(ax, "both")
    scales_b = [
        ("1L_d32", "1L, d=32 (emp)", "cobalt", "-o"),
        ("2L_d64", "2L, d=64 (emp)", "sage", "-s"),
        ("4L_d128", "4L, d=128 (emp)", "terracotta", "-^"),
    ]
    ts = sorted(r26["temp_by_scale"]["1L_d32"].keys(), key=float)
    t_vals = np.array([float(t) for t in ts])
    for sk, slbl, ck, fmt in scales_b:
        chis = [r26["temp_by_scale"][sk][t]["chi_max_emp"] for t in ts]
        ax.plot(t_vals, chis, fmt, color=PALETTE[ck][0], mfc=PALETTE[ck][1], lw=1.4, ms=4.5, label=slbl)
    fdt_1l = [r26["temp_by_scale"]["1L_d32"][t]["chi_max_fdt"] for t in ts]
    ax.plot(t_vals, fdt_1l, "--", color="#1E293B", lw=1.1, label=r"1L FDT $\mathrm{Var}/T$")
    ax.set_xscale("log")
    ax.set_xlabel("Exploration temperature T")
    ax.set_ylabel(r"Peak susceptibility $\chi_{\max}$")
    ax.set_ylim(-0.05, 2.35)
    ax.legend(loc="upper right", fontsize=5.8)
    tag_panel(ax, "B")

    # Panel C: R2-6B Multi-Rate Hysteresis Summary + Forward/Reverse Loop
    ax = fig.add_subplot(gs[0, 2])
    despine(ax, "y")
    hyst = r26["hysteresis_by_rate"]
    # Plot forward & reverse curves for fast vs slow (mean across 2 seeds)
    lams_h = np.array(hyst["fast"]["lambdas"])
    ax.plot(lams_h, hyst["fast"]["fwd_compute_mean"], "-o", color=PALETTE["cobalt"][0], mfc=PALETTE["cobalt"][1], lw=1.3, ms=3.8, label="Fast (40/lam) fwd")
    ax.plot(lams_h, hyst["fast"]["rev_compute_mean"], "--o", color=PALETTE["cobalt"][0], mfc="#FFFFFF", lw=1.1, ms=3.8, label="Fast rev (area 0.091)")
    ax.plot(lams_h, hyst["slow"]["fwd_compute_mean"], "-s", color=PALETTE["terracotta"][0], mfc=PALETTE["terracotta"][1], lw=1.3, ms=3.8, label="Slow (360/lam) fwd")
    ax.plot(lams_h, hyst["slow"]["rev_compute_mean"], "--s", color=PALETTE["terracotta"][0], mfc="#FFFFFF", lw=1.1, ms=3.8, label="Slow rev (area 0.533)")
    ax.fill_between(lams_h, hyst["slow"]["fwd_compute_mean"], hyst["slow"]["rev_compute_mean"], color=PALETTE["terracotta"][1], alpha=0.18)
    ax.set_xlabel(r"Metabolic compute price $\lambda$")
    ax.set_ylabel(r"Expected compute $\langle C \rangle$")
    ax.set_ylim(0.15, 0.88)
    ax.legend(loc="upper right", fontsize=5.7)
    tag_panel(ax, "C")

    # Panel D: R2-5 32x32 PDE 10-step & 20-step Rollout MSE (ID & OOD)
    ax = fig.add_subplot(gs[1, 0])
    despine(ax, "y")
    pde_models = [
        ("MetaPhase_d128", "MetaPhase d128", "cobalt"),
        ("MetaPhase_d64", "MetaPhase d64", "sage"),
        ("FNO2D", "FNO2D", "ochre"),
        ("UNet2D", "UNet2D (periodic)", "plum"),
        ("DeepONet2D", "DeepONet2D", "terracotta"),
    ]
    xd = np.arange(3)  # ID-20, OOD1-20, OOD2-20
    wd = 0.15
    for mi, (mk, mlbl, ck) in enumerate(pde_models):
        vals = [r25[mk]["id_mse_20_mean"], r25[mk]["ood1_mse_20_mean"], r25[mk]["ood2_mse_20_mean"]]
        ax.bar(xd + (mi - 2.0) * wd, vals, width=wd, color=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.8, label=mlbl)
    ax.set_yscale("log")
    ax.set_xticks(xd)
    ax.set_xticklabels(["ID (20-step)", "OOD low-(f,k)", "OOD high-(f,k)"])
    ax.set_ylabel("32x32 PDE 20-step rollout MSE")
    ax.set_ylim(4e-5, 8e-3)
    ax.legend(loc="upper left", ncol=2, fontsize=5.3, columnspacing=0.6)
    tag_panel(ax, "D")

    # Panel E: R2-5 Accuracy vs Energy Bubble Pareto Frontier
    ax = fig.add_subplot(gs[1, 1])
    despine(ax, "both")
    offsets_e = {
        "MetaPhase_d128": (0.85, 0.72),
        "MetaPhase_d64": (0.95, 1.18),
        "FNO2D": (1.15, 1.18),
        "UNet2D": (1.22, 1.12),
        "DeepONet2D": (1.22, 0.90),
    }
    for mk, mlbl, ck in pde_models:
        e_v = r25[mk]["energy_tot_mj_mean"]
        mse_v = r25[mk]["id_mse_20_mean"]
        prm = r25[mk]["params"] / 1e3
        sz = 45 + 0.14 * prm
        ax.scatter([e_v], [mse_v], s=sz, color=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=1.1, alpha=0.85, zorder=4)
        fx, fy = offsets_e[mk]
        ax.text(e_v * fx, mse_v * fy, mlbl.replace(" (periodic)", ""), fontsize=6.1, color=PALETTE[ck][0], ha="center" if fx < 1.05 else "left", va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(25, 2500)
    ax.set_ylim(5e-5, 6e-3)
    ax.set_xlabel("RTX 4080 SUPER inference energy (mJ/step)")
    ax.set_ylabel("32x32 ID 20-step MSE")
    tag_panel(ax, "E")

    # Panel F: R2-5 OOD Generalization Ratio (OOD_20 / ID_20)
    ax = fig.add_subplot(gs[1, 2])
    despine(ax, "x")
    yf = np.arange(len(pde_models))[::-1]
    for yi, (mk, mlbl, ck) in zip(yf, pde_models):
        r1 = r25[mk]["ood1_mse_20_mean"] / r25[mk]["id_mse_20_mean"]
        r2_ratio = r25[mk]["ood2_mse_20_mean"] / r25[mk]["id_mse_20_mean"]
        ax.plot([r1, r2_ratio], [yi, yi], "-", color="#94A3B8", lw=1.4, zorder=2)
        ax.scatter([r1], [yi], marker="o", s=38, color=PALETTE["sage"][1], edgecolor=PALETTE["sage"][0], lw=1.0, zorder=4, label="OOD low-(f,k)/ID" if yi == yf[0] else "")
        ax.scatter([r2_ratio], [yi], marker="D", s=34, color=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], lw=1.0, zorder=4, label="OOD high-(f,k)/ID" if yi == yf[0] else "")
    ax.axvline(1.0, color="#475569", ls="--", lw=0.9)
    ax.set_yticks(yf)
    ax.set_yticklabels([x[1].replace(" (periodic)", "") for x in pde_models], fontsize=6.6)
    ax.set_xlabel("OOD / ID 20-step error ratio (1.0 = invariant)")
    ax.set_xlim(0.88, 1.20)
    ax.legend(loc="lower right", fontsize=5.8)
    tag_panel(ax, "F")

    save_supp(fig, "figS18.pdf")


def main() -> None:
    setup_science_style()
    r2 = json.load(open("results_gpu/science_r2_results.json", "r", encoding="utf-8"))
    audit = json.load(open("results_gpu/r2_1_theory_and_e5_audit.json", "r", encoding="utf-8"))
    build_figS17(r2)
    build_figS18(r2, audit)
    out_dir = os.environ.get("METAPHASE_FIG_DIR", "figures")
    print(f"Generated {out_dir}/figS17.pdf and figS18.pdf")


if __name__ == "__main__":
    main()
