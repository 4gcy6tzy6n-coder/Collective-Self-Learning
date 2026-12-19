"""Generate 6 ICML-2027 native-font figures (fig2-fig7):
- Five 2x2 single-column figures (3.25 x 3.65 in): fig2.pdf .. fig6.pdf
- One 2x4 double-column figure (6.75 x 3.75 in): fig7.pdf
Matches ICML 2027 Times 9-10pt typography at 1:1 print scale with locked two-layer pastel styling.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.lines as mlines
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.gridspec import GridSpec
import numpy as np
from scipy import stats


REPO_ROOT = "/Users/yyl/Desktop/workshop/selflearning"
OUT_PDF_DIR = "/Users/yyl/Desktop/workshop/selflearning/paper/icml2027/figures"
OUT_PNG_DIR = "/Users/yyl/.gemini/antigravity/brain/961fc8dc-fac6-4f7c-8d64-9ebd98ed1550/scratch/vis_icml_figs"

# Locked ICML award duo-tone palette: (stroke, fill, soft_tint)
PALETTE = {
    "cobalt": ("#255C8A", "#8AB8D9", "#EBF4FA"),      # MetaPhase / Global Attn / Decoupled
    "seafoam": ("#1E7F74", "#84CFC6", "#E8F6F4"),     # Gated SSM / PureSSM / FairNAS
    "terracotta": ("#C8553D", "#EE9E89", "#FDEEE9"),  # Transformer / Coupled / Shift
    "ochre": ("#C68B2C", "#F2CA85", "#FDF6E7"),       # Fast-Weight TTT / PureTTT
    "plum": ("#6B5B95", "#B5A8D5", "#F2EFF9"),        # Local Kernel / Conv
    "slate": ("#475569", "#CBD5E1", "#F8FAFC"),       # Identity / Static / Naive
}

OP_ORDER = ["local_kernel", "ssm_linear", "fast_weight_ttt", "global_attn", "identity"]
OP_COLOR_KEY = {
    "local_kernel": "plum",
    "ssm_linear": "seafoam",
    "fast_weight_ttt": "ochre",
    "global_attn": "cobalt",
    "identity": "slate",
}
OP_SHORT = {
    "local_kernel": "Local",
    "ssm_linear": "SSM",
    "fast_weight_ttt": "TTT",
    "global_attn": "Attn",
    "identity": "Id",
}
OP_CODE = {"local_kernel": "L", "ssm_linear": "S", "fast_weight_ttt": "T", "global_attn": "A", "identity": "I"}


def setup_icml_fonts() -> None:
    font_dir = "/System/Library/Fonts/Supplemental"
    for fn in [
        "Times New Roman.ttf",
        "Times New Roman Bold.ttf",
        "Times New Roman Italic.ttf",
        "Times New Roman Bold Italic.ttf",
    ]:
        fp = os.path.join(font_dir, fn)
        if os.path.exists(fp):
            fm.fontManager.addfont(fp)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 9.0,
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.65,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.color": "#1E293B",
            "ytick.color": "#1E293B",
            "text.color": "#1E293B",
            "axes.labelcolor": "#1E293B",
            "legend.frameon": False,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def despine(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, linestyle=":", linewidth=0.5, color="#E5E7EB", alpha=0.85)
    else:
        ax.grid(False)


def panel_tag(ax: plt.Axes, tag: str, x: float = -0.34, y: float = 1.24) -> None:
    ax.text(
        x, y, f"({tag})",
        transform=ax.transAxes,
        fontsize=10.0,
        fontweight="bold",
        va="top",
        ha="left",
        color="#1E293B",
    )


def save_fig(fig: plt.Figure, name: str) -> None:
    os.makedirs(OUT_PDF_DIR, exist_ok=True)
    os.makedirs(OUT_PNG_DIR, exist_ok=True)
    fig.savefig(os.path.join(OUT_PDF_DIR, f"{name}.pdf"), format="pdf", dpi=300)
    fig.savefig(os.path.join(OUT_PNG_DIR, f"{name}.png"), format="png", dpi=300)
    plt.close(fig)


def _draw_phase_matrix(
    ax: plt.Axes,
    pred_grid: List[List[str]],
    ref_grid: List[List[str]],
    rhos: List[float],
    lambdas: List[float],
    ops4: List[str],
    xlabel: str,
    ylabel: str,
) -> None:
    cmap_grid = ListedColormap([PALETTE[OP_COLOR_KEY[op]][1] for op in ops4])
    mat = np.array([[ops4.index(op) for op in row] for row in pred_grid])
    nr, nc = mat.shape
    ax.imshow(mat, cmap=cmap_grid, vmin=0, vmax=3, aspect="auto", origin="lower")
    for xg in np.arange(-0.5, nc + 0.5, 1.0):
        ax.axvline(xg, color="#FFFFFF", lw=1.1)
    for yg in np.arange(-0.5, nr + 0.5, 1.0):
        ax.axhline(yg, color="#FFFFFF", lw=1.1)
    for i in range(nr):
        for j in range(nc):
            ax.text(j, i, OP_CODE[pred_grid[i][j]], ha="center", va="center", fontsize=8.5, color="#1E293B")
            if pred_grid[i][j] != ref_grid[i][j]:
                rect = patches.Rectangle(
                    (j - 0.44, i - 0.44), 0.88, 0.88,
                    fill=False, edgecolor=PALETTE["terracotta"][0], linewidth=1.1, linestyle="--",
                )
                ax.add_patch(rect)
    # Sparse crisp ticks to prevent 9pt overlap on 3.25 in single column
    if nc == 5:
        ax.set_xticks([0, 2, 4])
        ax.set_xticklabels([f"{lambdas[0]:.1f}", f"{lambdas[2]:.1f}", f"{lambdas[4]:.1f}"])
    else:
        ax.set_xticks([0, 2, 5])
        ax.set_xticklabels(["0", f"{lambdas[2]:.1f}", f"{lambdas[5]:.1f}"])
    if nr == 4:
        ax.set_yticks([0, 3])
        ax.set_yticklabels([f"{rhos[0]:.2f}", f"{rhos[3]:.2f}"])
    else:
        ax.set_yticks([0, 2, 4])
        ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_xlabel(xlabel, labelpad=2)
    ax.set_ylabel(ylabel, labelpad=2)


# ==============================================================================
# FIG 2 (Single-Col 3.25 x 3.65 in, 2x2): Free-Energy Envelopes & Phase Maps
# ==============================================================================
def build_fig2(gpu: Dict[str, Any], p0: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(3.25, 3.65))
    gs = GridSpec(2, 2, figure=fig, left=0.17, right=0.97, top=0.89, bottom=0.13, wspace=0.46, hspace=0.52)

    pd = gpu["phase_diagram_gpu"]
    ops4 = pd["ops4"]
    rhos = pd["rhos"]
    costs4 = pd["costs4"]
    pl = pd["pure_losses"]
    ls_map = {"local_kernel": "-", "ssm_linear": "--", "fast_weight_ttt": "-.", "global_attn": ":"}

    # (a) Analytical F_k(lam) branches at rho=0.50
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a, "y")
    lam_dense = np.linspace(0.0, 3.2, 120)
    fe_curves = []
    for op in ops4:
        ck = OP_COLOR_KEY[op]
        ys = np.array([pl[op]["0.5"] + l * costs4[op] for l in lam_dense])
        fe_curves.append(ys)
        ax_a.plot(lam_dense, ys, linestyle=ls_map[op], color=PALETTE[ck][0], lw=1.35, label=OP_SHORT[op])
    env = np.min(np.vstack(fe_curves), axis=0)
    ax_a.plot(lam_dense, env, color="#1E293B", lw=2.2, alpha=0.28, zorder=1)
    lam_at = (pl["fast_weight_ttt"]["0.5"] - pl["global_attn"]["0.5"]) / (costs4["global_attn"] - costs4["fast_weight_ttt"])
    ax_a.axvline(lam_at, color="#94A3B8", linestyle=":", lw=0.8)
    ax_a.scatter([lam_at], [pl["global_attn"]["0.5"] + lam_at * costs4["global_attn"]], s=24, color="#1E293B", zorder=5)
    ax_a.set_xlim(0.0, 3.2)
    ax_a.set_ylim(-0.05, 2.95)
    ax_a.set_xticks([0, 1.6, 3.2])
    ax_a.set_xticklabels(["0", "1.6", "3.2"])
    ax_a.set_yticks([0, 1, 2])
    ax_a.set_xlabel(r"Price $\lambda$", labelpad=2)
    ax_a.set_ylabel(r"$\mathcal{F}_k(\lambda)$", labelpad=2)
    ax_a.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.03), ncol=1, fontsize=8.0, handlelength=0.85, labelspacing=0.18, handletextpad=0.25)
    panel_tag(ax_a, "a", -0.36, 1.18)

    # (b) Centered logits vs negative free energy
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b, "both")
    nfe = np.array(pd["nfe_centered"]).ravel()
    lg_d = np.array(pd["logits_centered_discrete"]).ravel()
    lg_c = np.array(pd["logits_centered_coupled"]).ravel()
    ax_b.scatter(nfe, lg_c, s=11, color=PALETTE["terracotta"][1], edgecolors=PALETTE["terracotta"][0], lw=0.45, alpha=0.72, label="Coup.")
    ax_b.scatter(nfe, lg_d, s=13, color=PALETTE["cobalt"][1], edgecolors=PALETTE["cobalt"][0], lw=0.5, alpha=0.92, label="Dec.")
    xl = np.linspace(float(nfe.min()), float(nfe.max()), 40)
    md, bd = np.polyfit(nfe, lg_d, 1)
    mc, bc = np.polyfit(nfe, lg_c, 1)
    ax_b.plot(xl, md * xl + bd, "-", color=PALETTE["cobalt"][0], lw=1.35)
    ax_b.plot(xl, mc * xl + bc, "--", color=PALETTE["terracotta"][0], lw=1.05)
    ax_b.set_xlim(-1.95, 1.95)
    ax_b.set_ylim(-4.6, 4.6)
    ax_b.set_xticks([-1.5, 0, 1.5])
    ax_b.set_yticks([-4, 0, 4])
    ax_b.set_xlabel(r"$-(\mathcal{F}_k-\bar{\mathcal{F}})$", labelpad=2)
    ax_b.set_ylabel(r"$\theta_k-\bar{\theta}$", labelpad=1)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.54, 1.22), ncol=2, fontsize=8.5, handletextpad=0.15, columnspacing=0.45)
    panel_tag(ax_b, "b", -0.32, 1.18)

    # (c) E1A OOD 3-anchor phase diagram
    ax_c = fig.add_subplot(gs[1, 0])
    e1a = p0["e1_prospective_ood"]["test_1a_unseen_grid"]
    _draw_phase_matrix(
        ax_c, e1a["pred_3anchor_grid"], e1a["ind_gt_grid"],
        e1a["unseen_rhos"], e1a["unseen_lambdas"], ops4,
        xlabel=r"Unseen $\lambda$", ylabel=r"Unseen $\rho$",
    )
    panel_tag(ax_c, "c", -0.36, 1.15)

    # (d) E5 RTX 4090 NVML energy phase diagram
    ax_d = fig.add_subplot(gs[1, 1])
    e5p = p0["e5_hardware_energy_phase"]["energy_phase_diagram"]
    _draw_phase_matrix(
        ax_d, e5p["metaphase_grid"], e5p["theory_grid"],
        rhos, pd["lambdas"], ops4,
        xlabel=r"$\lambda$ (4090 J)", ylabel=r"$\rho$",
    )
    panel_tag(ax_d, "d", -0.32, 1.15)

    save_fig(fig, "fig2")


# ==============================================================================
# FIG 3 (Single-Col 3.25 x 3.65 in, 2x2): Energy Scaling & Hybrid Structure
# ==============================================================================
def build_fig3(p0: Dict[str, Any], r2: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(3.25, 3.65))
    gs = GridSpec(2, 2, figure=fig, left=0.17, right=0.97, top=0.88, bottom=0.14, wspace=0.48, hspace=0.58)

    # (a) NVML dynamic energy scaling across L
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a, "y")
    prof6 = p0["e5_hardware_energy_phase"]["profiles"]["scale_6l_d192"]
    Ls_e5 = [48, 256, 512, 1024]
    for op, mk in [("global_attn", "*"), ("fast_weight_ttt", "d"), ("ssm_linear", "^"), ("local_kernel", "o")]:
        ck = OP_COLOR_KEY[op]
        ys_j = [prof6[str(L)][op]["energy_dyn_mj"] / 1e3 for L in Ls_e5]
        ax_a.plot(Ls_e5, ys_j, "-", color=PALETTE[ck][0], lw=1.35)
        ax_a.scatter(Ls_e5, ys_j, s=34 if op == "global_attn" else 22, marker=mk, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.8, label=OP_SHORT[op])
    ax_a.set_yscale("log")
    ax_a.set_xticks([48, 512, 1024])
    ax_a.set_xticklabels(["48", "512", "1k"])
    ax_a.set_ylim(1.3, 110)
    ax_a.set_xlabel("Length $L$", labelpad=2)
    ax_a.set_ylabel("Energy / Batch (J)", labelpad=2)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.56, 1.24), ncol=2, fontsize=8.0, handletextpad=0.15, columnspacing=0.35, labelspacing=0.15)
    panel_tag(ax_a, "a", -0.36, 1.25)

    # (b) Cross-HW normalized energy cost shift (4090 vs 4080S tot vs 4080S dyn)
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b, "y")
    chw = r2["r2_6_noneq"]["cross_hardware_energy_transfer"]
    ops4_c = ["local_kernel", "ssm_linear", "fast_weight_ttt", "global_attn"]
    c4090 = [chw["vs_rtx4090"]["c_4090_tot"][o] for o in ops4_c]
    c4080t = [chw["c_energy_tot_norm"][o] for o in ops4_c]
    c4080d = [chw["c_energy_dyn_norm"][o] for o in ops4_c]
    xb = np.arange(4)
    wb = 0.25
    ax_b.bar(xb - wb, c4090, width=wb, facecolor=PALETTE["plum"][1], edgecolor=PALETTE["plum"][0], lw=0.75, label="90")
    ax_b.bar(xb, c4080t, width=wb, facecolor=PALETTE["terracotta"][1], edgecolor=PALETTE["terracotta"][0], lw=0.75, label="80T")
    ax_b.bar(xb + wb, c4080d, width=wb, facecolor=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], lw=0.75, label="80D")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(["L", "S", "T", "A"])
    ax_b.set_yticks([0, 0.5, 1.0])
    ax_b.set_ylim(0, 1.08)
    ax_b.set_xlabel("Operator", labelpad=2)
    ax_b.set_ylabel(r"Norm. $C_k$", labelpad=2)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.56, 1.24), ncol=3, fontsize=8.0, handlelength=0.65, columnspacing=0.35, handletextpad=0.15)
    panel_tag(ax_b, "b", -0.32, 1.25)

    # (c) Equal 960-step frontier: wall time vs agreement
    ax_c = fig.add_subplot(gs[1, 0])
    despine(ax_c, "both")
    e3m = p0["e3_nas_baselines"]["methods"]
    ax_c.axhline(25, color="#94A3B8", ls=":", lw=0.8)
    specs_c = [
        ("fairnas", "seafoam", "o", "Fair", (0, 5), "center"),
        ("spos", "plum", "^", "SPOS", (4, -10), "left"),
        ("random_search", "slate", "s", "Rand", (-3, -11), "center"),
        ("metaphase", "cobalt", "*", "MP", (6, -1), "left"),
        ("darts960", "terracotta", "D", "DARTS", (-4, 8), "center"),
    ]
    for mk, ck, sym, lbl, off, ha in specs_c:
        wt = e3m[mk]["wall_time_s"]
        ag = e3m[mk]["agreement"] * 100.0
        ax_c.scatter([wt], [ag], s=56 if mk == "metaphase" else 30, marker=sym, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.9, zorder=4)
        ax_c.annotate(lbl, xy=(wt, ag), xytext=off, textcoords="offset points", fontsize=8.5, color=PALETTE[ck][0], ha=ha)
    ax_c.set_xscale("log")
    ax_c.set_xlim(240, 5200)
    ax_c.set_xticks([400, 1000, 3000])
    ax_c.set_xticklabels(["400", "1k", "3k"])
    ax_c.set_ylim(20, 114)
    ax_c.set_yticks([25, 60, 100])
    ax_c.set_xlabel("Wall Time (s)", labelpad=2)
    ax_c.set_ylabel("Agree. (%)", labelpad=2)
    panel_tag(ax_c, "c", -0.36, 1.18)

    # (d) Exhaustive 4^2 / 4^3 layer-stack free energy
    ax_d = fig.add_subplot(gs[1, 1])
    despine(ax_d, "y")
    e2a = p0["e2_exhaustive_enumeration"]["e2a_2layer_16"]
    e2b = p0["e2_exhaustive_enumeration"]["e2b_3layer_64"]
    regs = [
        ("2L.5", e2a["rho=0.5_lam=0.6"]),
        ("2L1", e2a["rho=1.0_lam=0.0"]),
        ("2L1.2", e2a["rho=1.0_lam=1.2"]),
        ("3L.2", e2b["rho=0.75_lam=0.25"]),
        ("3L.6", e2b["rho=0.75_lam=0.6"]),
    ]
    xr = np.arange(len(regs))
    homo = [v["best_homo_fe"] for _, v in regs]
    mp = [v["metaphase_mean_exact_fe"] for _, v in regs]
    opt = [v["global_opt_fe"] for _, v in regs]
    ax_d.plot(xr, homo, "--s", ms=4.0, color=PALETTE["ochre"][0], lw=1.1, label="Hom")
    ax_d.plot(xr, mp, "-^", ms=4.2, color=PALETTE["cobalt"][0], lw=1.3, label="MP")
    ax_d.plot(xr, opt, "-*", ms=5.5, color=PALETTE["seafoam"][0], lw=1.3, label="Opt")
    ax_d.set_xticks([0, 2, 4])
    ax_d.set_xticklabels(["2L(.5)", "2L(1)", "3L(.6)"])
    ax_d.set_yticks([0.0, 0.6, 1.2])
    ax_d.set_ylim(-0.06, 1.38)
    ax_d.set_xlabel("Regime", labelpad=2)
    ax_d.set_ylabel(r"Exact $\mathcal{F}$", labelpad=2)
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.56, 1.24), ncol=3, fontsize=8.0, handlelength=0.65, columnspacing=0.3, handletextpad=0.15)
    panel_tag(ax_d, "d", -0.32, 1.20)

    save_fig(fig, "fig3")


# ==============================================================================
# FIG 4 (Single-Col 3.25 x 3.65 in, 2x2): Kinetic Trapping & Theorem 3
# ==============================================================================
def build_fig4(p0: Dict[str, Any], audit_r21: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(3.25, 3.65))
    gs = GridSpec(2, 2, figure=fig, left=0.155, right=0.965, top=0.89, bottom=0.14, wspace=0.88, hspace=0.56)

    # (a) Timescale ratio bifurcation
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a, "y")
    e4a = p0["e4_causal_trapping"]["e4a_timescale_sweep"]
    ratios = [0.25, 1.0, 4.0, 10.0, 30.0, 100.0]
    losses = [e4a[str(r)]["mean_val_loss"] for r in ratios]
    pa = [e4a[str(r)]["mean_p_attn"] for r in ratios]
    ax_a.plot(ratios, losses, "-o", ms=3.8, color=PALETTE["terracotta"][0], lw=1.35, label="Loss")
    ax_a.set_xscale("log")
    ax_a.set_xticks([0.25, 4, 100])
    ax_a.set_xticklabels(["0.25", "4", "100"])
    ax_a.set_yticks([0.0, 0.2, 0.4])
    ax_a.set_ylim(-0.02, 0.41)
    ax_a.set_xlabel(r"$\eta_\theta/\eta_w$", labelpad=2)
    ax_a.set_ylabel("Loss", labelpad=1.5, color=PALETTE["terracotta"][0])
    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.plot(ratios, pa, "--s", ms=3.4, color=PALETTE["cobalt"][0], lw=1.1, label=r"$p_{\mathrm{a}}$")
    ax_a2.set_ylim(0, 0.56)
    ax_a2.set_yticks([0, 0.5])
    ax_a2.set_ylabel(r"$p_{\mathrm{a}}$", color=PALETTE["cobalt"][0], labelpad=0.5)
    ax_a2.tick_params(axis="y", pad=1.5)
    h1, l1 = ax_a.get_legend_handles_labels()
    h2, l2 = ax_a2.get_legend_handles_labels()
    ax_a.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.56, 1.24), ncol=2, fontsize=8.0, handlelength=0.85, columnspacing=0.4)
    panel_tag(ax_a, "a", -0.40, 1.22)

    # (b) Causal rescue vs attenuation
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b, "y")
    e4b = p0["e4_causal_trapping"]["e4b_causal_rescue"]
    e4c = p0["e4_causal_trapping"]["e4c_causal_induce"]
    base_v = [e4b["30.0"]["baseline_val_loss"], e4b["100.0"]["baseline_val_loss"], e4c["1.0"]["mean_val_loss"]]
    int_v = [e4b["30.0"]["rescued_val_loss"], e4b["100.0"]["rescued_val_loss"], e4c["0.05"]["mean_val_loss"]]
    xb = np.arange(3)
    ax_b.bar(xb - 0.17, base_v, width=0.32, facecolor=PALETTE["slate"][1], edgecolor=PALETTE["slate"][0], lw=0.75, label="Base")
    ax_b.bar(xb + 0.17, int_v, width=0.32, facecolor=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], lw=0.75, label="Int.")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(["r30", "r100", "Dec"])
    ax_b.set_yticks([0.0, 0.3, 0.6])
    ax_b.set_ylim(0, 0.70)
    ax_b.set_xlabel("Regime", labelpad=2)
    ax_b.set_ylabel("Loss", labelpad=1.5)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.56, 1.24), ncol=2, fontsize=8.0, handlelength=0.75, columnspacing=0.4, handletextpad=0.2)
    panel_tag(ax_b, "b", -0.34, 1.22)

    # (c) Theorem 3 autograd verification
    ax_c = fig.add_subplot(gs[1, 0])
    despine(ax_c, "y")
    ag = audit_r21["autograd_eq_s8"]
    th_e = ag["theta_errors"]
    wt_e = ag["weight_errors"]
    th_x = np.arange(len(th_e), dtype=float)
    wt_x = np.arange(len(th_e), len(th_e) + len(wt_e), dtype=float)
    ax_c.axhline(1e-7, color=PALETTE["seafoam"][0], ls="--", lw=0.8)
    for xi, val in zip(th_x, th_e):
        ax_c.plot([xi, xi], [2e-10, max(val, 2e-10)], color=PALETTE["cobalt"][0], lw=1.4)
    for xi, val in zip(wt_x, wt_e):
        ax_c.plot([xi, xi], [2e-10, max(val, 2e-10)], color=PALETTE["plum"][0], lw=1.1)
    ax_c.scatter(th_x, np.maximum(th_e, 2e-10), s=24, marker="o", facecolor=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], lw=0.8, label=r"$\nabla_\theta$")
    ax_c.scatter(wt_x, np.maximum(wt_e, 2e-10), s=18, marker="s", facecolor=PALETTE["plum"][1], edgecolor=PALETTE["plum"][0], lw=0.75, label=r"$\nabla_W$")
    ax_c.set_yscale("log")
    ax_c.set_ylim(2e-10, 4e-7)
    ax_c.set_xticks([1.0, 8.5])
    ax_c.set_xticklabels([r"$\theta$", r"$W_k$"])
    ax_c.set_xlabel("Check Group", labelpad=2)
    ax_c.set_ylabel("Eq.(S8) Err", labelpad=1.5)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.56, 1.22), ncol=2, fontsize=8.2, handletextpad=0.15, columnspacing=0.4)
    panel_tag(ax_c, "c", -0.40, 1.18)

    # (d) SGD vs AdamW two-regime logit drift
    ax_d = fig.add_subplot(gs[1, 1])
    despine(ax_d, "y")
    ratios_d = np.arange(4)
    sgd_dtheta = [0.126, 0.947, 1.904, 3.446]
    adam_dtheta = [0.005, -0.094, 0.190, 8.810]
    ax_d.plot(ratios_d, sgd_dtheta, "-o", color=PALETTE["cobalt"][0], mfc=PALETTE["cobalt"][1], lw=1.35, ms=4.2, label="SGD")
    ax_d.plot(ratios_d, adam_dtheta, "-s", color=PALETTE["terracotta"][0], mfc=PALETTE["terracotta"][1], lw=1.35, ms=4.2, label="Adam")
    ax_d.axhline(0, color="#CBD5E1", lw=0.6)
    ax_d.set_xticks(ratios_d)
    ax_d.set_xticklabels(["1", "10", "30", "100"])
    ax_d.set_yticks([0, 4, 8])
    ax_d.set_ylim(-0.8, 10.0)
    ax_d.set_xlabel("Ratio $r$", labelpad=2)
    ax_d.set_ylabel(r"Logit $\Delta\theta$", labelpad=1.5)
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.56, 1.22), ncol=2, fontsize=8.0, handlelength=0.8, columnspacing=0.35, handletextpad=0.2)
    panel_tag(ax_d, "d", -0.34, 1.18)

    save_fig(fig, "fig4")


# ==============================================================================
# FIG 5 (Single-Col 3.25 x 3.65 in, 2x2): Thermodynamics & Compilation Tax
# ==============================================================================
def build_fig5(p0: Dict[str, Any], r2: Dict[str, Any], p1_exp: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(3.25, 3.65))
    gs = GridSpec(2, 2, figure=fig, left=0.155, right=0.960, top=0.89, bottom=0.14, wspace=0.90, hspace=0.56)

    # (a) Temperature sweep entropy & susceptibility
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a, "y")
    e6a = p0["e6_thermo_hysteresis"]["e6a_temp_sweep"]
    Ts = e6a["temps"]
    emp_H = [float(np.mean(e6a["by_T"][str(t)]["emp_entropy_curve"])) for t in Ts]
    th_H = [float(np.mean(e6a["by_T"][str(t)]["theo_entropy_curve"])) for t in Ts]
    chi_m = [e6a["by_T"][str(t)]["chi_max"] for t in Ts]
    ax_a.plot(Ts, th_H, "--", color="#1E293B", lw=1.0, label="Th")
    ax_a.plot(Ts, emp_H, "-o", ms=3.4, color=PALETTE["cobalt"][0], lw=1.35, label=r"$\mathcal{H}$")
    ax_a.set_xscale("log")
    ax_a.set_xticks([0.03, 0.3, 1.5])
    ax_a.set_xticklabels([".03", ".3", "1.5"])
    ax_a.set_yticks([0, 0.7, 1.4])
    ax_a.set_ylim(-0.05, 1.48)
    ax_a.set_xlabel("Temp. $T$", labelpad=2)
    ax_a.set_ylabel(r"$\mathcal{H}(p)$", labelpad=1.5)
    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.plot(Ts, chi_m, "-^", ms=3.4, color=PALETTE["seafoam"][0], lw=1.15, label=r"$\chi$")
    ax_a2.set_ylim(0, 1.25)
    ax_a2.set_yticks([0, 1.0])
    ax_a2.set_ylabel(r"$\chi_{\max}$", color=PALETTE["seafoam"][0], labelpad=0.5)
    ax_a2.tick_params(axis="y", pad=1.5)
    h1, l1 = ax_a.get_legend_handles_labels()
    h2, l2 = ax_a2.get_legend_handles_labels()
    ax_a.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.56, 1.24), ncol=3, fontsize=8.0, handlelength=0.65, columnspacing=0.3, handletextpad=0.15)
    panel_tag(ax_a, "a", -0.40, 1.22)

    # (b) Multi-scale FDT collapse
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b, "both")
    tbs = r2["r2_6_noneq"]["temp_by_scale"]
    sc_styles = [("1L_d32", "1L", "plum", "o"), ("2L_d64", "2L", "cobalt", "D"), ("4L_d128", "4L", "seafoam", "^")]
    all_f, all_e = [], []
    for sk, slbl, ck, mk in sc_styles:
        xs_s = [tbs[sk][t]["chi_max_fdt"] for t in tbs[sk]]
        ys_s = [tbs[sk][t]["chi_max_emp"] for t in tbs[sk]]
        all_f.extend(xs_s)
        all_e.extend(ys_s)
        ax_b.scatter(xs_s, ys_s, s=18, marker=mk, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.75, alpha=0.88, label=slbl)
    lo = min(min(all_f), min(all_e)) * 0.7
    hi = max(max(all_f), max(all_e)) * 1.4
    ax_b.plot([lo, hi], [lo, hi], "--", color="#1E293B", lw=0.9)
    ax_b.fill_between([lo, hi], [lo * 0.5, hi * 0.5], [lo * 2.0, hi * 2.0], color=PALETTE["cobalt"][2], alpha=0.5, zorder=0)
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(lo, hi)
    ax_b.set_ylim(lo, hi)
    ax_b.set_xticks([0.1, 1.0])
    ax_b.set_yticks([0.1, 1.0])
    ax_b.set_xlabel(r"$\mathrm{Var}(C)/T$", labelpad=2)
    ax_b.set_ylabel(r"$\chi_{\mathrm{emp}}$", labelpad=1.5)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.42, 1.24), ncol=3, fontsize=7.8, handletextpad=0.05, columnspacing=0.22)
    panel_tag(ax_b, "b", -0.34, 1.22)

    # (c) Hysteresis loops
    ax_c = fig.add_subplot(gs[1, 0])
    despine(ax_c, "y")
    e6b = p0["e6_thermo_hysteresis"]["e6b_hysteresis"]
    lams_h = e6b["lambdas_fwd"]
    for mk, mlbl, ck in [("decoupled_T0.04", ".04", "cobalt"), ("decoupled_T0.20", ".20", "seafoam"), ("coupled_darts", "DRT", "terracotta")]:
        fwd = np.array(e6b[mk]["mean_fwd"])
        rev = np.array(e6b[mk]["mean_rev"])
        ax_c.plot(lams_h, fwd, "-", color=PALETTE[ck][0], lw=1.25, label=mlbl)
        ax_c.plot(lams_h, rev, "--", color=PALETTE[ck][0], lw=1.0)
        if mk == "decoupled_T0.04":
            ax_c.fill_between(lams_h, fwd, rev, color=PALETTE[ck][1], alpha=0.28)
    ax_c.set_xlim(0.0, 3.2)
    ax_c.set_ylim(0.15, 1.04)
    ax_c.set_xticks([0, 1.6, 3.2])
    ax_c.set_xticklabels(["0", "1.6", "3.2"])
    ax_c.set_yticks([0.2, 0.6, 1.0])
    ax_c.set_xlabel(r"Price $\lambda$", labelpad=2)
    ax_c.set_ylabel(r"Compute $\langle C \rangle$", labelpad=1.5)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.58, 1.22), ncol=3, fontsize=7.8, handlelength=0.6, columnspacing=0.25, handletextpad=0.15)
    panel_tag(ax_c, "c", -0.40, 1.18)

    # (d) Meta-flexibility tax latency
    ax_d = fig.add_subplot(gs[1, 1])
    despine(ax_d, "y")
    sc_tax = p1_exp["exp2_scaling"]
    Ls_tax = [64, 128, 256, 512, 1024, 2048]
    for m, lbl, ck, ls, mk in [
        ("AllLearnableDense", "Dns", "terracotta", "--", "o"),
        ("SelfEvolvingPruned", "Cmp", "cobalt", "-", "*"),
        ("StandardTransformer", "Trf", "slate", ":", "s"),
    ]:
        ys = [sc_tax[m][str(L)]["latency_ms"] for L in Ls_tax]
        ax_d.plot(Ls_tax, ys, linestyle=ls, marker=mk, ms=3.8, color=PALETTE[ck][0], lw=1.4 if m == "SelfEvolvingPruned" else 1.1, label=lbl)
    ax_d.set_xscale("log", base=2)
    ax_d.set_yscale("log")
    ax_d.set_xticks([64, 512, 2048])
    ax_d.set_xticklabels(["64", "512", "2k"])
    ax_d.set_xlabel("Length $L$", labelpad=2)
    ax_d.set_ylabel("Latency (ms)", labelpad=1.5)
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.56, 1.22), ncol=3, fontsize=7.8, handlelength=0.65, columnspacing=0.25, handletextpad=0.15)
    panel_tag(ax_d, "d", -0.34, 1.18)

    save_fig(fig, "fig5")


# ==============================================================================
# FIG 6 (Single-Col 3.25 x 3.65 in, 2x2): Prospective Scaling, Pruning & E9
# ==============================================================================
def build_fig6(r2: Dict[str, Any], r3: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(3.25, 3.65))
    gs = GridSpec(2, 2, figure=fig, left=0.18, right=0.97, top=0.89, bottom=0.14, wspace=0.50, hspace=0.56)

    # (a) Frozen OOD loss parity (64 unseen points)
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a, "both")
    r22 = r2["r2_2_length"]["ood_evaluation"]
    frz_p = r2["r2_2_length"]["frozen_predictions"]
    cond_keys = [("64", "192"), ("64", "384"), ("128", "192"), ("128", "384")]
    ops4_c = ["local_kernel", "ssm_linear", "fast_weight_ttt", "global_attn"]
    all_px, all_gy = [], []
    for op in ops4_c:
        ck = OP_COLOR_KEY[op]
        xs_o, ys_o = [], []
        for dm, nl in cond_keys:
            for rho_k in r22[dm][nl]["gt_losses"]:
                xs_o.append(float(frz_p[dm][nl]["pred_losses"][rho_k][op]))
                ys_o.append(float(r22[dm][nl]["gt_losses"][rho_k][op]))
        all_px.extend(xs_o)
        all_gy.extend(ys_o)
        ax_a.scatter(xs_o, ys_o, s=16, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.6, alpha=0.88, label=OP_SHORT[op])
    lim_hi = max(max(all_px), max(all_gy)) * 1.08
    ax_a.plot([0, lim_hi], [0, lim_hi], "--", color="#1E293B", lw=0.9)
    ax_a.set_xlim(0, lim_hi)
    ax_a.set_ylim(0, lim_hi)
    ax_a.set_xticks([0, 2, 4])
    ax_a.set_yticks([0, 2, 4])
    ax_a.set_xlabel(r"Pred. $\widehat{\mathcal{L}}_k$", labelpad=2)
    ax_a.set_ylabel(r"Meas. $\mathcal{L}_k$", labelpad=2)
    ax_a.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.03), ncol=1, fontsize=7.8, handletextpad=0.05, labelspacing=0.14)
    panel_tag(ax_a, "a", -0.36, 1.18)

    # (b) E10 Pareto frontier (3-space time vs regret)
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b, "both")
    e10_sp = r3["e10_nas_ablations"]["spaces"]
    sp_list = ["2L_space16", "3L_space64", "4L_space256"]
    m_specs = [
        ("FairNAS_Full_960", "Full", "slate", "s", (0, -11), "center"),
        ("Random2_FairNAS_480", "R2", "ochre", "^", (-11, -9), "center"),
        ("LossTop2_FairNAS_480", "L2", "plum", "v", (2, -11), "center"),
        ("ParetoAll_FairNAS_480", "PA", "terracotta", "o", (-2, 7), "center"),
        ("TheoryFairNAS_240", "Th240", "seafoam", "D", (0, 6), "center"),
        ("TheoryFairNAS_480", "Th480", "cobalt", "*", (5, 4), "left"),
    ]
    for mk, lbl, ck, mkr, off, ha in m_specs:
        st = sum(e10_sp[sp]["methods"][mk]["mean_search_time_s"] for sp in sp_list)
        e2 = sum(e10_sp[sp]["methods"][mk]["end_to_end_3space_amort_time_s"] for sp in sp_list)
        rg = float(np.mean([e10_sp[sp]["methods"][mk]["mean_regret"] for sp in sp_list]))
        edge, fill, _ = PALETTE[ck]
        if e2 > st + 1e-4:
            ax_b.plot([st, e2], [rg, rg], "-" if mk.startswith("Theory") else "--", color=edge, lw=1.2)
        ax_b.scatter([st], [rg], s=16, facecolor="#FFFFFF", edgecolor=edge, lw=0.8)
        ax_b.scatter([e2], [rg], s=52 if mk == "TheoryFairNAS_480" else 24, marker=mkr, facecolor=fill, edgecolor=edge, lw=0.85, zorder=4)
        ax_b.annotate(lbl, xy=(e2, rg), xytext=off, textcoords="offset points", fontsize=8.0, color=edge, ha=ha)
    ax_b.set_xlim(15, 175)
    ax_b.set_ylim(-0.08, 1.15)
    ax_b.set_xticks([50, 100, 150])
    ax_b.set_yticks([0.0, 0.5, 1.0])
    ax_b.set_xlabel("3-Space Time (s)", labelpad=2)
    ax_b.set_ylabel(r"Regret $\Delta\mathcal{F}$", labelpad=2)
    panel_tag(ax_b, "b", -0.34, 1.18)

    # (c) E9 early trajectory curves
    ax_c = fig.add_subplot(gs[1, 0])
    despine(ax_c, "y")
    e9_agg = r3["e9_cross_task_traj"]["aggregate"]
    raw_k = sorted([k for k in e9_agg if k.startswith("Raw_t")], key=lambda s: int(s.split("_t")[1]))
    jnt_k = sorted([k for k in e9_agg if k.startswith("CurveGradJoint_t")], key=lambda s: int(s.split("_t")[1]))
    xr = [100.0 * e9_agg[k]["compute_fraction_vs_480"] for k in raw_k]
    yr_nl = [100.0 * e9_agg[k]["nonlocal_acc"] for k in raw_k]
    xj = [100.0 * e9_agg[k]["compute_fraction_vs_480"] for k in jnt_k]
    yj_nl = [100.0 * e9_agg[k]["nonlocal_acc"] for k in jnt_k]
    yj_all = [100.0 * e9_agg[k]["overall_acc"] for k in jnt_k]
    ax_c.plot(xr, yr_nl, ":o", color=PALETTE["slate"][0], ms=3.5, lw=1.1, label="Raw")
    ax_c.plot(xj, yj_nl, "-D", color=PALETTE["cobalt"][0], ms=3.8, lw=1.3, label="J-NL")
    ax_c.plot(xj, yj_all, "-^", color=PALETTE["seafoam"][0], ms=3.8, lw=1.15, label="J-All")
    ad = e9_agg["AdaptiveConv"]
    ax_c.scatter([100.0 * ad["compute_fraction_vs_480"]], [100.0 * ad["nonlocal_acc"]], marker="*", s=64, facecolor=PALETTE["terracotta"][1], edgecolor=PALETTE["terracotta"][0], lw=0.85, zorder=6, label="Adp")
    ax_c.set_xlim(0, 106)
    ax_c.set_ylim(-5, 112)
    ax_c.set_xticks([0, 50, 100])
    ax_c.set_yticks([0, 50, 100])
    ax_c.set_xlabel("Budget (%)", labelpad=2)
    ax_c.set_ylabel("Accuracy (%)", labelpad=2)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.56, 1.24), ncol=2, fontsize=8.0, handlelength=0.75, columnspacing=0.35, labelspacing=0.14, handletextpad=0.2)
    panel_tag(ax_c, "c", -0.36, 1.24)

    # (d) E9 8-regime cross-task accuracy heatmap
    ax_d = fig.add_subplot(gs[1, 1])
    cond_dict = r3["e9_cross_task_traj"]["conditions"]
    c_rows = [
        ("wave_local_damped", "W1"),
        ("wave_long_harmonic", "W2"),
        ("wave_long_cost", "W3"),
        ("code_L64_lam0.0", "C1"),
        ("code_L64_lam0.8", "C2"),
        ("code_L512_lam0.8", "C3"),
        ("graph_1hop", "G1"),
        ("graph_2hop", "G2"),
    ]
    c_cols = [("Raw_t60", "60"), ("Raw_t180", "180"), ("CurveGradJoint_t180", "Jnt"), ("AdaptiveConv", "Adp")]
    mat_h = np.zeros((len(c_rows), len(c_cols)))
    for ri, (rk, _) in enumerate(c_rows):
        ps = cond_dict[rk]["predictor_summary"]
        for ci, (ck_m, _) in enumerate(c_cols):
            mat_h[ri, ci] = 100.0 * ps[ck_m]["acc"]
    cmap_h = LinearSegmentedColormap.from_list("e9_pastel", [PALETTE["terracotta"][2], PALETTE["ochre"][2], PALETTE["cobalt"][1]])
    ax_d.imshow(mat_h, cmap=cmap_h, vmin=0, vmax=100, aspect="auto")
    for ri in range(len(c_rows)):
        for ci in range(len(c_cols)):
            ax_d.add_patch(patches.Rectangle((ci - 0.5, ri - 0.5), 1, 1, fill=False, edgecolor="#FFFFFF", lw=1.2))
            val = mat_h[ri, ci]
            ax_d.text(ci, ri, f"{val:.0f}", ha="center", va="center", fontsize=7.8, color="#1E293B")
    ax_d.set_xticks(range(len(c_cols)))
    ax_d.set_xticklabels([x[1] for x in c_cols])
    ax_d.set_yticks(range(len(c_rows)))
    ax_d.set_yticklabels([x[1] for x in c_rows], fontsize=8.0)
    ax_d.tick_params(length=0)
    for spn in ax_d.spines.values():
        spn.set_visible(False)
    ax_d.set_xlabel("Predictor", labelpad=2)
    ax_d.set_ylabel("Regime", labelpad=1)
    panel_tag(ax_d, "d", -0.34, 1.15)

    save_fig(fig, "fig6")


# ==============================================================================
# FIG 7 (Double-Col 6.75 x 3.80 in, 2x4): Structural Emergence, Fields & Plasticity
# ==============================================================================
def build_fig7(gpu: Dict[str, Any], loc: Dict[str, Any], e8: Dict[str, Any], r2: Dict[str, Any], r3: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(6.75, 3.80))
    gs = GridSpec(2, 4, figure=fig, left=0.068, right=0.975, top=0.89, bottom=0.12, wspace=0.48, hspace=0.54)

    # (a) MQAR associative recall learning ribbons (steps 150-900)
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a, "y")
    mq = gpu["mqar_gpu"]["models"]
    ax_a.axvspan(660, 900, color=PALETTE["cobalt"][2], alpha=0.8, zorder=0)
    for k, lbl, ck, ls in [
        ("MetaPhase_Law34", "MP", "cobalt", "-"),
        ("StandardTransformer", "Trf", "terracotta", "--"),
        ("PureTTT", "TTT", "ochre", "-."),
        ("NaivePruned_NoLaw4", "Nv", "slate", ":"),
    ]:
        c = mq[k]["curve"]
        xs = [pt["step"] for pt in c]
        mu = np.array([pt["mqar_acc"]["mean"] * 100.0 for pt in c])
        sd = np.array([pt["mqar_acc"]["std"] * 100.0 for pt in c])
        ax_a.plot(xs, mu, ls=ls, color=PALETTE[ck][0], lw=1.4 if k == "MetaPhase_Law34" else 1.05, label=lbl)
        ax_a.fill_between(xs, np.clip(mu - sd, 0, 100), np.clip(mu + sd, 0, 100), color=PALETTE[ck][1], alpha=0.22)
    ax_a.set_xlim(150, 900)
    ax_a.set_ylim(-3, 106)
    ax_a.set_xticks([150, 660, 900])
    ax_a.set_yticks([0, 50, 100])
    ax_a.set_xlabel("Step", labelpad=2)
    ax_a.set_ylabel("MQAR (%)", labelpad=2)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.56, 1.24), ncol=4, fontsize=7.6, handlelength=0.65, columnspacing=0.22, handletextpad=0.12)
    panel_tag(ax_a, "a", -0.34, 1.24)

    # (b) Emergent CIFAR-10 / CIFAR-100 layer-wise operator weights (%)
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b, "y")
    l_vis = gpu["cifar10"]["_metaphase_arch"]["layers"] + gpu["cifar100"]["_metaphase_arch"]["layers"]
    xs_v = np.array([0, 1, 2, 3, 4, 5, 6.8, 7.8, 8.8, 9.8, 10.8, 11.8])
    bottoms = np.zeros(len(l_vis))
    for k, op in enumerate(OP_ORDER):
        heights = np.array([float(l["op_probs"][k]) * 100.0 for l in l_vis])
        ck = OP_COLOR_KEY[op]
        ax_b.bar(xs_v, heights, bottom=bottoms, width=0.78, facecolor=PALETTE[ck][1], edgecolor="#FFFFFF", lw=0.65, label=OP_CODE[op])
        for xi, bot, hv in zip(xs_v, bottoms, heights):
            if hv >= 35.0:
                ax_b.text(xi, bot + 0.5 * hv, OP_CODE[op], ha="center", va="center", fontsize=7.5, color="#1E293B")
        bottoms += heights
    ax_b.axvline(5.9, color="#64748B", ls="--", lw=0.8)
    ax_b.set_xlim(-0.7, 12.5)
    ax_b.set_ylim(0, 105)
    ax_b.set_xticks([2.5, 9.3])
    ax_b.set_xticklabels(["C10", "C100"])
    ax_b.set_yticks([0, 50, 100])
    ax_b.set_xlabel("Depth (L0-L5)", labelpad=2)
    ax_b.set_ylabel("Op. Wt (%)", labelpad=2)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.56, 1.24), ncol=5, fontsize=7.6, handlelength=0.55, columnspacing=0.22, handletextpad=0.1)
    panel_tag(ax_b, "b", -0.34, 1.24)

    # (c) Learned cross-layer residual routing matrix (CIFAR-100)
    ax_c = fig.add_subplot(gs[0, 2])
    c100_layers = gpu["cifar100"]["_metaphase_arch"]["layers"]
    nL = len(c100_layers)
    rmat = np.full((nL, nL), np.nan)
    for li, lrec in enumerate(c100_layers):
        for si, wv in enumerate(lrec["router_weights"]):
            rmat[li, si] = float(wv)
    cmap_r = LinearSegmentedColormap.from_list("router_cobalt", ["#FFFFFF", PALETTE["cobalt"][2], PALETTE["cobalt"][1], PALETTE["cobalt"][0]])
    ax_c.imshow(rmat, cmap=cmap_r, vmin=0.0, vmax=1.0, aspect="auto")
    for li in range(nL):
        for si in range(li + 1):
            val = rmat[li, si]
            ax_c.add_patch(patches.Rectangle((si - 0.5, li - 0.5), 1, 1, fill=False, edgecolor="#FFFFFF", lw=1.0))
            ax_c.text(si, li, f"{val:.1f}" if val < 0.99 else "1.0", ha="center", va="center", fontsize=7.5, color="#FFFFFF" if val > 0.65 else "#1E293B")
    ax_c.set_xticks([0, 2, 5])
    ax_c.set_xticklabels(["S0", "S2", "S5"])
    ax_c.set_yticks([0, 2, 5])
    ax_c.set_yticklabels(["L0", "L2", "L5"])
    for spn in ax_c.spines.values():
        spn.set_visible(False)
    ax_c.tick_params(length=0)
    ax_c.set_xlabel("Source", labelpad=2)
    ax_c.set_ylabel("Layer", labelpad=2)
    panel_tag(ax_c, "c", -0.32, 1.24)

    # (d) Code LM trajectory (L=1024 -> L=2048 BPB vs throughput)
    ax_d = fig.add_subplot(gs[0, 3])
    despine(ax_d, "both")
    lm_long = e8["e8a_long_context_lm"]
    for mk, lbl, ck, mkr in [
        ("MetaPhase", "MP", "cobalt", "*"),
        ("PureSSM", "S", "seafoam", "^"),
        ("PureTTT", "T", "ochre", "d"),
        ("StandardTransformer", "Trf", "terracotta", "s"),
    ]:
        x1 = lm_long["1024"]["models"][mk]["tokens_per_sec_bs4"] / 1e3
        y1 = lm_long["1024"]["models"][mk]["bpb"]
        x2 = lm_long["2048"]["models"][mk]["tokens_per_sec_bs4"] / 1e3
        y2 = lm_long["2048"]["models"][mk]["bpb"]
        ax_d.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.1, color=PALETTE[ck][0], shrinkA=3, shrinkB=3))
        ax_d.scatter([x1], [y1], s=42 if mk == "MetaPhase" else 22, marker=mkr, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.85, label=lbl)
        ax_d.scatter([x2], [y2], s=30 if mk == "MetaPhase" else 18, marker=mkr, facecolor="#FFFFFF", edgecolor=PALETTE[ck][0], lw=0.95)
    ax_d.set_xlim(110, 380)
    ax_d.set_ylim(1.55, 3.60)
    ax_d.set_xticks([150, 250, 350])
    ax_d.set_yticks([1.8, 2.6, 3.4])
    ax_d.set_xlabel("k tok/s", labelpad=2)
    ax_d.set_ylabel("Val BPB", labelpad=2)
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.56, 1.24), ncol=4, fontsize=7.6, handletextpad=0.02, columnspacing=0.18)
    panel_tag(ax_d, "d", -0.34, 1.24)

    # (e) 2D Gray-Scott 16x16 GT vs MP Turing concentration field v(T)
    ax_e_host = fig.add_subplot(gs[1, 0])
    ax_e_host.axis("off")
    gs_e = gs[1, 0].subgridspec(1, 2, wspace=0.08)
    tv = np.array(gpu["pde2d"]["true_final_v"], dtype=float)
    pv = np.array(gpu["pde2d"]["pred_final_v"]["MetaPhase"], dtype=float)
    vmax_f = float(max(tv.max(), pv.max()))
    cmap_f = LinearSegmentedColormap.from_list("gs_cobalt", ["#FFFFFF", PALETTE["cobalt"][2], PALETTE["cobalt"][1], PALETTE["cobalt"][0]])
    ax_e1 = fig.add_subplot(gs_e[0, 0])
    ax_e2 = fig.add_subplot(gs_e[0, 1])
    ax_e1.imshow(tv, cmap=cmap_f, vmin=0.0, vmax=vmax_f, interpolation="bicubic")
    ax_e2.imshow(pv, cmap=cmap_f, vmin=0.0, vmax=vmax_f, interpolation="bicubic")
    for axx, ttl in [(ax_e1, "GT $v$"), (ax_e2, r"MP $\hat{v}$")]:
        axx.set_xticks([])
        axx.set_yticks([])
        axx.set_title(ttl, fontsize=9.0, pad=3)
        for spn in axx.spines.values():
            spn.set_edgecolor("#CBD5E1")
            spn.set_linewidth(0.65)
    ax_e_host.text(0.5, -0.14, r"Field MSE $= 5.68\times 10^{-5}$", transform=ax_e_host.transAxes, ha="center", va="top", fontsize=8.5, color=PALETTE["cobalt"][0])
    panel_tag(ax_e_host, "e", -0.22, 1.22)

    # (f) 32x32 PDE 6-op ID -> OOD-1 -> OOD-2 MSE profile
    ax_f = fig.add_subplot(gs[1, 1])
    despine(ax_f, "y")
    e11_m = r3["e11_expanded_bank"]["models"]
    r25_m = r2["r2_5_pde_pareto"]["models"]
    xe = np.array([0, 1, 2])
    for lbl, md, ck, mk, ls in [
        ("MP6", e11_m["MetaPhase_Expanded_d128"], "cobalt", "*", "-"),
        ("UN", e11_m["UNet2D"], "ochre", "d", "-."),
        ("MP5", r25_m["MetaPhase_d128"], "plum", "s", "--"),
        ("FNO", e11_m["FNO2D"], "seafoam", "^", ":"),
    ]:
        ys = [md["id_mse_20_mean"], md["ood1_mse_20_mean"], md["ood2_mse_20_mean"]]
        ax_f.plot(xe, ys, linestyle=ls, color=PALETTE[ck][0], lw=1.45 if lbl == "MP6" else 1.1, label=lbl)
        ax_f.scatter(xe, ys, s=38 if lbl == "MP6" else 20, marker=mk, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.8)
    ax_f.set_yscale("log")
    ax_f.set_xlim(-0.25, 2.25)
    ax_f.set_ylim(5e-5, 3e-3)
    ax_f.set_xticks([0, 1, 2])
    ax_f.set_xticklabels(["ID", "OOD1", "OOD2"])
    ax_f.set_xlabel("32×32 PDE", labelpad=2)
    ax_f.set_ylabel("20-St. MSE", labelpad=1.5)
    ax_f.legend(loc="upper center", bbox_to_anchor=(0.56, 1.24), ncol=4, fontsize=7.6, handlelength=0.65, columnspacing=0.18, handletextpad=0.12)
    panel_tag(ax_f, "f", -0.34, 1.24)

    # (g) 1D Burgers 5-step rollout RMSE trajectory (from real saved sample trajectories)
    ax_g = fig.add_subplot(gs[1, 2])
    despine(ax_g, "y")
    true_b = np.array(loc["benchmark_4_pde"]["sample_true_traj"], dtype=float)
    pred_b = loc["benchmark_4_pde"]["sample_pred_trajs"]
    steps_b = np.arange(1, 6)
    for mk, lbl, ck, mkr, ls in [
        ("MetaPhase", "MP", "cobalt", "*", "-"),
        ("FixedConv1D", "C1D", "plum", "o", "--"),
        ("PureSSM", "S", "seafoam", "^", "-."),
        ("StandardTransformer", "Trf", "terracotta", "s", ":"),
    ]:
        arr = np.array(pred_b[mk], dtype=float)
        rmse_t = np.sqrt(np.mean((arr - true_b) ** 2, axis=1))
        ax_g.plot(steps_b, rmse_t, linestyle=ls, marker=mkr, ms=3.8, color=PALETTE[ck][0], lw=1.4 if mk == "MetaPhase" else 1.05, label=lbl)
    ax_g.set_yscale("log")
    ax_g.set_xticks([1, 3, 5])
    ax_g.set_ylim(8e-4, 8e-2)
    ax_g.set_xlabel("Rollout Step", labelpad=2)
    ax_g.set_ylabel("Sample RMSE", labelpad=1.5)
    ax_g.legend(loc="upper center", bbox_to_anchor=(0.56, 1.24), ncol=4, fontsize=7.6, handlelength=0.65, columnspacing=0.18, handletextpad=0.12)
    panel_tag(ax_g, "g", -0.34, 1.24)

    # (h) Online fast-weight plasticity Frobenius norm ||W_t||_F over 72 reversal trials
    ax_h = fig.add_subplot(gs[1, 3])
    despine(ax_h, "y")
    rl_ctx = loc["benchmark_6_rl"]["contextual_reversals"]
    trials = np.arange(1, 73)
    ax_h.axvspan(18, 36, color=PALETTE["cobalt"][2], alpha=0.85, zorder=0)
    ax_h.axvspan(54, 72, color=PALETTE["cobalt"][2], alpha=0.85, zorder=0)
    for mk, lbl, ck, ls in [
        ("MetaPhaseRL", "MP", "cobalt", "-"),
        ("RecurrentRL_GRU", "GRU", "seafoam", "--"),
        ("RecurrentRL_LSTM", "LSTM", "ochre", ":"),
    ]:
        norms = np.array(rl_ctx[mk]["mean_state_norms"], dtype=float)
        ax_h.plot(trials, norms, ls=ls, color=PALETTE[ck][0], lw=1.4 if mk == "MetaPhaseRL" else 1.05, label=lbl)
    ax_h.set_xlim(1, 72)
    ax_h.set_xticks([1, 36, 72])
    ax_h.set_xlabel("Trial Step", labelpad=2)
    ax_h.set_ylabel(r"$\|W_t\|_F$", labelpad=1.5)
    ax_h.legend(loc="upper center", bbox_to_anchor=(0.56, 1.24), ncol=3, fontsize=7.6, handlelength=0.75, columnspacing=0.25, handletextpad=0.15)
    panel_tag(ax_h, "h", -0.34, 1.24)

    save_fig(fig, "fig7")


def main() -> None:
    setup_icml_fonts()
    gpu = json.load(open(os.path.join(REPO_ROOT, "results_gpu/gpu_results.json"), encoding="utf-8"))
    p0 = json.load(open(os.path.join(REPO_ROOT, "results_gpu/science_p0_results.json"), encoding="utf-8"))
    r21 = json.load(open(os.path.join(REPO_ROOT, "results_gpu/r2_1_theory_and_e5_audit.json"), encoding="utf-8"))
    r2 = json.load(open(os.path.join(REPO_ROOT, "results_gpu/science_r2_results.json"), encoding="utf-8"))
    r3 = json.load(open(os.path.join(REPO_ROOT, "results_gpu/science_r3_results.json"), encoding="utf-8"))
    e8 = json.load(open(os.path.join(REPO_ROOT, "results_gpu/p1_e8.json"), encoding="utf-8"))
    p1_exp = json.load(open(os.path.join(REPO_ROOT, "results/experiment_results.json"), encoding="utf-8"))
    loc = json.load(open(os.path.join(REPO_ROOT, "results_metaphase/suite_results.json"), encoding="utf-8"))

    build_fig2(gpu, p0)
    build_fig3(p0, r2)
    build_fig4(p0, r21)
    build_fig5(p0, r2, p1_exp)
    build_fig6(r2, r3)
    build_fig7(gpu, loc, e8, r2, r3)
    print("Generated fig2-fig7 PDFs and 300-DPI PNGs cleanly.")


if __name__ == "__main__":
    main()
