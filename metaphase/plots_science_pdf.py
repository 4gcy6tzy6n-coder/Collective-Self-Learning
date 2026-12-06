"""Generate 5 Science-format vector PDF figures (fig1.pdf - fig5.pdf) from real experimental JSONs."""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Tuple

import pymupdf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.gridspec import GridSpec
import numpy as np
from scipy import stats


# Locked Muted Earth-Slate Two-Layer Palette: (dark_stroke, pastel_fill, ultra_soft_tint)
PALETTE = {
    "cobalt": ("#3B5374", "#9BB4D0", "#E3ECF5"),      # MetaPhase / Global Attn / Decoupled Eq.
    "sage": ("#4A755E", "#9ABFA9", "#E6F1EA"),        # Gated SSM / PureSSM
    "ochre": ("#B28A3E", "#DEC285", "#F8F1DF"),       # Fast-Weight TTT / PureTTT
    "terracotta": ("#A85846", "#D99B8A", "#F7E8E3"),  # Transformer / Coupled Glass
    "plum": ("#5F5A7B", "#ABA6C4", "#EEEBF5"),        # Local Kernel / CNN
    "slate": ("#525860", "#BAC0C8", "#F1F3F5"),       # Identity / Static / Naive
}

OP_ORDER = ["local_kernel", "ssm_linear", "fast_weight_ttt", "global_attn", "identity"]
OP_COLOR_KEY = {
    "local_kernel": "plum",
    "ssm_linear": "sage",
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


def setup_science_style() -> None:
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
            "font.size": 8.0,
            "axes.titlesize": 8.2,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.5,
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "axes.edgecolor": "#333840",
            "axes.linewidth": 0.65,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "legend.frameon": False,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.45, color="#D8DCE2", alpha=0.75)


def tag_panel(ax: plt.Axes, letter: str, x: float = -0.18, y: float = 1.07) -> None:
    ax.text(
        x, y, letter, transform=ax.transAxes,
        fontsize=9.5, fontweight="bold", va="top", ha="left", color="#1A1E24",
    )


ACT_ORDER = ["gelu", "silu", "relu", "tanh", "identity"]
ACT_SHORT = {"gelu": "GELU", "silu": "SiLU", "relu": "ReLU", "tanh": "Tanh", "identity": "Id"}
ACT_COLOR_KEY = {"gelu": "cobalt", "silu": "sage", "relu": "ochre", "tanh": "terracotta", "identity": "slate"}


def save_both(fig: plt.Figure, name: str) -> None:
    out_dir = os.environ.get("METAPHASE_FIG_DIR", "figures")
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, name), format="pdf", dpi=300)
    plt.close(fig)


# ==============================================================================
# FIG 1: 3x2 — Evolution Ribbons + Paired Drifts (Ref Fig. 1 Topology)
# ==============================================================================


def build_fig1(gpu: Dict[str, Any], loc: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(7.2, 4.65))
    gs = GridSpec(2, 3, figure=fig, left=0.08, right=0.985, top=0.935, bottom=0.10, wspace=0.33, hspace=0.36)

    mq = gpu["mqar_gpu"]["models"]
    mq_list = [
        ("MetaPhase_Law34", "MetaPhase", PALETTE["cobalt"][0], PALETTE["cobalt"][1], "-"),
        ("StandardTransformer", "Transf.", PALETTE["terracotta"][0], PALETTE["terracotta"][1], "--"),
        ("PureTTT", "TTT", PALETTE["ochre"][0], PALETTE["ochre"][1], "-."),
        ("PureSSM", "SSM", PALETTE["sage"][0], PALETTE["sage"][1], ":"),
        ("NaivePruned_NoLaw4", "Naive", PALETTE["slate"][0], PALETTE["slate"][1], "--"),
    ]

    # (a) MQAR Recall Evolution
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a)
    ax_a.axvspan(660, 900, color="#DDE6F2", alpha=0.55, zorder=0)
    for k, lbl, lc, fc, ls in mq_list:
        c = mq[k]["curve"]
        xs = [pt["step"] for pt in c]
        mu = np.array([pt["mqar_acc"]["mean"] * 100.0 for pt in c])
        sd = np.array([pt["mqar_acc"]["std"] * 100.0 for pt in c])
        ax_a.plot(xs, mu, linestyle=ls, color=lc, lw=1.35 if k == "MetaPhase_Law34" else 1.0, label=lbl)
        ax_a.fill_between(xs, np.clip(mu - sd, 0, 100), np.clip(mu + sd, 0, 100), color=fc, alpha=0.28)
    ax_a.set_xlim(150, 900)
    ax_a.set_ylim(-2, 105)
    ax_a.set_xticks([150, 400, 660, 900])
    ax_a.set_xlabel("Step")
    ax_a.set_ylabel("MQAR Recall (%)")
    ax_a.legend(loc="center right", bbox_to_anchor=(0.99, 0.60), ncol=2, handlelength=1.4, columnspacing=0.8, fontsize=6.0)
    tag_panel(ax_a, "a", -0.22, 1.09)

    # (b) MQAR Local Swap Evolution
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b)
    ax_b.axvspan(660, 900, color="#DDE6F2", alpha=0.55, zorder=0)
    for k, lbl, lc, fc, ls in mq_list:
        c = mq[k]["curve"]
        xs = [pt["step"] for pt in c]
        mu = np.array([pt["local_acc"]["mean"] * 100.0 for pt in c])
        sd = np.array([pt["local_acc"]["std"] * 100.0 for pt in c])
        ax_b.plot(xs, mu, linestyle=ls, color=lc, lw=1.35 if k == "MetaPhase_Law34" else 1.0, label=lbl)
        ax_b.fill_between(xs, np.clip(mu - sd, 0, 105), np.clip(mu + sd, 0, 105), color=fc, alpha=0.28)
    ax_b.set_xlim(150, 900)
    ax_b.set_ylim(20, 105)
    ax_b.set_xticks([150, 400, 660, 900])
    ax_b.set_xlabel("Step")
    ax_b.set_ylabel("Local Accuracy (%)")
    ax_b.legend(loc="center left", bbox_to_anchor=(0.01, 0.56), ncol=2, handlelength=1.4, columnspacing=0.8, fontsize=6.0)
    tag_panel(ax_b, "b", -0.22, 1.09)

    # (c) Contextual Reversal RL Step Reward Trajectory
    ax_c = fig.add_subplot(gs[0, 2])
    despine(ax_c)
    ax_c.axvspan(18, 36, color="#DDE6F2", alpha=0.55, zorder=0)
    ax_c.axvspan(54, 72, color="#DDE6F2", alpha=0.55, zorder=0)
    rl_ctx = loc["benchmark_6_rl"]["contextual_reversals"]
    rl_curves = [
        ("MetaPhaseRL", "MetaPhaseRL", PALETTE["cobalt"][0], "-"),
        ("RecurrentRL_GRU", "GRU", PALETTE["sage"][0], "--"),
        ("RecurrentRL_LSTM", "LSTM", PALETTE["ochre"][0], "-."),
        ("StaticPolicyRL", "Static", PALETTE["slate"][0], ":"),
    ]
    steps_rl = np.arange(1, len(rl_ctx["MetaPhaseRL"]["mean_step_rewards"]) + 1)
    for k, lbl, lc, ls in rl_curves:
        vals = np.array(rl_ctx[k]["mean_step_rewards"]) * 100.0
        ax_c.plot(steps_rl, vals, linestyle=ls, color=lc, lw=1.35 if k == "MetaPhaseRL" else 0.95, label=lbl)
    ax_c.set_xlim(1, 72)
    ax_c.set_ylim(10, 102)
    ax_c.set_xticks([1, 18, 36, 54, 72])
    ax_c.set_xlabel("Trial Step")
    ax_c.set_ylabel("Reward (%)")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4, handlelength=1.1, columnspacing=0.6, fontsize=5.8)
    tag_panel(ax_c, "c", -0.22, 1.09)

    # (d) Paired Drift: Coupled -> Decoupled optimal-phase logit across 30 (rho, lam) points
    ax_d = fig.add_subplot(gs[1, 0])
    despine(ax_d)
    pd = gpu["phase_diagram_gpu"]
    lg_d = np.array(pd["logits_centered_discrete"]).reshape(5, 6, 4)
    lg_c = np.array(pd["logits_centered_coupled"]).reshape(5, 6, 4)
    ops4 = pd["ops4"]
    tgrid = pd["theory_grid"]
    for i in range(5):
        for j in range(6):
            k_opt = ops4.index(tgrid[i][j])
            c_val = lg_c[i, j, k_opt]
            d_val = lg_d[i, j, k_opt]
            ck = OP_COLOR_KEY[tgrid[i][j]]
            ax_d.plot([0, 1], [c_val, d_val], color=PALETTE[ck][1], lw=0.85, alpha=0.85, zorder=2)
            ax_d.scatter([0, 1], [c_val, d_val], color=PALETTE[ck][0], s=14, linewidths=0.4, edgecolors="#FFFFFF", zorder=3)
    ax_d.set_xlim(-0.25, 1.25)
    ax_d.set_xticks([0, 1])
    ax_d.set_xticklabels(["Coupled", "Decoupled"])
    ax_d.set_ylabel(r"Optimal-Phase Logit ($\theta_{k^*}-\bar{\theta}$)")
    tag_panel(ax_d, "d", -0.22, 1.09)

    # (e) Paired Drift: MQAR 3-seed Closure (NaivePruned vs MetaPhase_Law34, StandardTransformer vs MetaPhase_Law34)
    ax_e = fig.add_subplot(gs[1, 1])
    despine(ax_e)
    nv_vals = np.array(mq["NaivePruned_NoLaw4"]["mqar_acc"]["values"]) * 100.0
    mp_vals = np.array(mq["MetaPhase_Law34"]["mqar_acc"]["values"]) * 100.0
    tr_vals = np.array(mq["StandardTransformer"]["mqar_acc"]["values"]) * 100.0
    for s_idx in range(3):
        ax_e.plot([0, 1], [nv_vals[s_idx], mp_vals[s_idx]], color=PALETTE["cobalt"][0], lw=1.1, zorder=3)
        ax_e.scatter([0, 1], [nv_vals[s_idx], mp_vals[s_idx]], color=[PALETTE["slate"][0], PALETTE["cobalt"][0]], s=22, zorder=4)
        ax_e.plot([0, 1], [tr_vals[s_idx], mp_vals[s_idx]], color=PALETTE["terracotta"][0], linestyle="--", lw=1.0, zorder=2)
        ax_e.scatter([0], [tr_vals[s_idx]], color=PALETTE["terracotta"][0], s=20, zorder=4)
    ax_e.set_xlim(-0.25, 1.25)
    ax_e.set_ylim(-5, 108)
    ax_e.set_xticks([0, 1])
    ax_e.set_xticklabels(["Baselines", "MetaPhase"])
    ax_e.set_ylabel("MQAR Recall (%)")
    tag_panel(ax_e, "e", -0.22, 1.09)

    # (f) Paired Drift: CartPole-120 Polarity Flip 3-seed Episode Length
    ax_f = fig.add_subplot(gs[1, 2])
    despine(ax_f)
    rl_m = gpu["rl_dual_gpu"]["models"]
    st_v = rl_m["StaticPolicyRL"]["mean_ep_len"]["values"]
    gr_v = rl_m["RecurrentRL_GRU"]["mean_ep_len"]["values"]
    du_v = rl_m["MetaPhaseRL_Dual"]["mean_ep_len"]["values"]
    for s_idx in range(3):
        ax_f.plot([0, 1], [st_v[s_idx], du_v[s_idx]], color=PALETTE["cobalt"][0], lw=1.1, zorder=3)
        ax_f.scatter([0, 1], [st_v[s_idx], du_v[s_idx]], color=[PALETTE["slate"][0], PALETTE["cobalt"][0]], s=22, zorder=4)
        ax_f.plot([0, 1], [gr_v[s_idx], du_v[s_idx]], color=PALETTE["sage"][0], linestyle="--", lw=1.0, zorder=2)
        ax_f.scatter([0], [gr_v[s_idx]], color=PALETTE["sage"][0], s=20, zorder=4)
    ax_f.axhline(40, color=PALETTE["terracotta"][0], linestyle=":", lw=0.9)
    ax_f.set_xlim(-0.25, 1.25)
    ax_f.set_ylim(10, 128)
    ax_f.set_xticks([0, 1])
    ax_f.set_xticklabels(["Static / GRU", "MetaPhaseRL"])
    ax_f.set_ylabel("Mean Episode Length")
    tag_panel(ax_f, "f", -0.22, 1.09)

    save_both(fig, "fig1.pdf")


# ==============================================================================
# FIG 2: 3x2 — Predictive & Physical Free-Energy Phase Diagrams (Envelopes, E1A, E5, Scatter, E3, E2)
# ==============================================================================


def _draw_phase_grid(
    ax: plt.Axes,
    pred_grid: List[List[str]],
    ref_grid: List[List[str]],
    rhos: List[float],
    lambdas: List[float],
    ops4: List[str],
    xlabel: str,
    ylabel: str = r"$\rho$",
) -> None:
    cmap_grid = ListedColormap([PALETTE[OP_COLOR_KEY[op]][1] for op in ops4])
    mat = np.array([[ops4.index(op) for op in row] for row in pred_grid])
    nr, nc = mat.shape
    ax.imshow(mat, cmap=cmap_grid, vmin=0, vmax=3, aspect="auto", origin="lower")
    for xg in np.arange(-0.5, nc + 0.5, 1.0):
        ax.axvline(xg, color="#FFFFFF", lw=1.0)
    for yg in np.arange(-0.5, nr + 0.5, 1.0):
        ax.axhline(yg, color="#FFFFFF", lw=1.0)
    for i in range(nr):
        for j in range(nc):
            ax.text(j, i, OP_CODE[pred_grid[i][j]], ha="center", va="center", fontsize=6.4, fontweight="bold", color="#1A1E24")
            if pred_grid[i][j] != ref_grid[i][j]:
                rect = patches.Rectangle((j - 0.44, i - 0.44), 0.88, 0.88, fill=False, edgecolor="#A85846", linewidth=1.1, linestyle="--")
                ax.add_patch(rect)
    ax.set_xticks(range(nc))
    lam_labels = [("0" if abs(l) < 1e-6 else (f"{l:.2f}" if abs(l * 10 - round(l * 10)) > 1e-3 else f"{l:.1f}")) for l in lambdas]
    ax.set_xticklabels(lam_labels, fontsize=5.8)
    ax.set_yticks(range(nr))
    ax.set_yticklabels([f"{r:.3g}" for r in rhos], fontsize=5.8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def build_fig2(gpu: Dict[str, Any], p0: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(7.2, 4.80))
    gs = GridSpec(2, 3, figure=fig, left=0.075, right=0.985, top=0.945, bottom=0.095, wspace=0.35, hspace=0.39)

    pd = gpu["phase_diagram_gpu"]
    ops4 = pd["ops4"]
    rhos = pd["rhos"]
    costs4 = pd["costs4"]
    pl = pd["pure_losses"]
    ls_map = {"local_kernel": "-", "ssm_linear": "--", "fast_weight_ttt": "-.", "global_attn": ":"}

    # (a) Helmholtz Free-Energy Envelopes F_k(lam) at rho=0.50
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a)
    lam_dense = np.linspace(0.0, 3.2, 160)
    fe_curves = []
    for op in ops4:
        ck = OP_COLOR_KEY[op]
        ys = np.array([pl[op]["0.5"] + l * costs4[op] for l in lam_dense])
        fe_curves.append(ys)
        ax_a.plot(lam_dense, ys, linestyle=ls_map[op], color=PALETTE[ck][0], lw=1.1, label=OP_SHORT[op])
    env = np.min(np.vstack(fe_curves), axis=0)
    ax_a.plot(lam_dense, env, color="#1A1E24", lw=2.0, alpha=0.35, zorder=1, label="Env.")
    lam_at = (pl["fast_weight_ttt"]["0.5"] - pl["global_attn"]["0.5"]) / (costs4["global_attn"] - costs4["fast_weight_ttt"])
    ax_a.axvline(lam_at, color="#64748B", linestyle=":", lw=0.8)
    ax_a.scatter([lam_at], [pl["global_attn"]["0.5"] + lam_at * costs4["global_attn"]], s=22, color="#1A1E24", zorder=5)
    ax_a.set_xlim(0.0, 3.2)
    ax_a.set_ylim(-0.08, 2.95)
    ax_a.set_xticks([0, 0.8, 1.6, 2.4, 3.2])
    ax_a.set_xlabel(r"Metabolic Price $\lambda$ ($\rho=0.50$)")
    ax_a.set_ylabel(r"Free Energy $\mathcal{F}_k(\lambda)$")
    ax_a.legend(loc="upper left", ncol=2, handlelength=1.1, columnspacing=0.5, fontsize=5.6)
    tag_panel(ax_a, "a", -0.24, 1.09)

    # (b) E1A Prospective OOD Prediction Matrix (Unseen rho & lambda, Frozen 3-Anchor vs IndGT 19/20 = 95.0%)
    ax_b = fig.add_subplot(gs[0, 1])
    e1a = p0["e1_prospective_ood"]["test_1a_unseen_grid"]
    _draw_phase_grid(
        ax_b,
        e1a["pred_3anchor_grid"],
        e1a["ind_gt_grid"],
        e1a["unseen_rhos"],
        e1a["unseen_lambdas"],
        ops4,
        xlabel=r"Unseen $\lambda$ (Frozen vs GT: 95%)",
        ylabel=r"Unseen $\rho$",
    )
    tag_panel(ax_b, "b", -0.24, 1.09)

    # (c) E5 Real Measured RTX 4090 GPU Energy Phase Diagram (28/30 = 93.3%)
    ax_c = fig.add_subplot(gs[0, 2])
    e5p = p0["e5_hardware_energy_phase"]["energy_phase_diagram"]
    _draw_phase_grid(
        ax_c,
        e5p["metaphase_grid"],
        e5p["theory_grid"],
        rhos,
        pd["lambdas"],
        ops4,
        xlabel=r"$\lambda$ (GPU Energy: 93.3%)",
        ylabel=r"$\rho$",
    )
    tag_panel(ax_c, "c", -0.24, 1.09)

    # (d) Centered Empirical Logits vs Negative Free Energy (Decoupled vs Coupled)
    ax_d = fig.add_subplot(gs[1, 0])
    despine(ax_d)
    ax_d.grid(True, linestyle=":", linewidth=0.45, color="#D8DCE2", alpha=0.75)
    nfe = np.array(pd["nfe_centered"]).ravel()
    lg_d = np.array(pd["logits_centered_discrete"]).ravel()
    lg_c = np.array(pd["logits_centered_coupled"]).ravel()
    ax_d.scatter(nfe, lg_c, s=11, color=PALETTE["terracotta"][1], edgecolors=PALETTE["terracotta"][0], linewidths=0.45, alpha=0.75, label="Coupled", zorder=2)
    ax_d.scatter(nfe, lg_d, s=14, color=PALETTE["cobalt"][1], edgecolors=PALETTE["cobalt"][0], linewidths=0.5, alpha=0.9, label="Decoupled", zorder=3)
    xl = np.linspace(float(nfe.min()), float(nfe.max()), 50)
    md, bd = np.polyfit(nfe, lg_d, 1)
    mc, bc = np.polyfit(nfe, lg_c, 1)
    ax_d.plot(xl, md * xl + bd, "-", color=PALETTE["cobalt"][0], lw=1.15, zorder=4)
    ax_d.plot(xl, mc * xl + bc, "--", color=PALETTE["terracotta"][0], lw=1.0, zorder=4)
    ax_d.axhline(0, color="#CBD5E1", lw=0.55)
    ax_d.axvline(0, color="#CBD5E1", lw=0.55)
    ax_d.set_xlim(-1.95, 1.95)
    ax_d.set_ylim(-4.6, 4.6)
    ax_d.set_xlabel(r"$-(\mathcal{F}_k - \bar{\mathcal{F}})$")
    ax_d.set_ylabel(r"Empirical Logit ($\theta_k - \bar{\theta}$)")
    ax_d.legend(loc="upper left", handletextpad=0.3, fontsize=5.6)
    tag_panel(ax_d, "d", -0.24, 1.09)

    # (e) E3 Equal 960-Step NAS Comparison: 2D Agreement vs Wall-Time Frontier
    ax_e = fig.add_subplot(gs[1, 1])
    despine(ax_e)
    ax_e.grid(True, linestyle=":", linewidth=0.45, color="#D8DCE2", alpha=0.75)
    e3m = p0["e3_nas_baselines"]["methods"]
    ax_e.axhline(25, color="#94A3B8", linestyle=":", lw=0.75, zorder=1)
    ax_e.axhspan(85, 107, xmin=0.0, xmax=0.52, color=PALETTE["cobalt"][2], alpha=0.35, zorder=0)
    nas_specs = [
        ("fairnas", "sage", "o"),
        ("spos", "plum", "^"),
        ("random_search", "slate", "s"),
        ("metaphase", "cobalt", "*"),
        ("darts960", "terracotta", "D"),
    ]
    for mk, ck, sym in nas_specs:
        wt = e3m[mk]["wall_time_s"]
        ag = e3m[mk]["agreement"] * 100.0
        if mk == "metaphase":
            ax_e.scatter([wt], [ag], s=165, marker="o", facecolor=PALETTE["cobalt"][1], edgecolor="none", alpha=0.25, zorder=2)
        ax_e.scatter(
            [wt],
            [ag],
            s=72 if mk == "metaphase" else 38,
            marker=sym,
            facecolor=PALETTE[ck][1],
            edgecolor=PALETTE[ck][0],
            linewidths=0.95,
            zorder=4,
        )
    wt_mp, ag_mp = e3m["metaphase"]["wall_time_s"], e3m["metaphase"]["agreement"] * 100.0
    wt_da, ag_da = e3m["darts960"]["wall_time_s"], e3m["darts960"]["agreement"] * 100.0
    ax_e.annotate(
        "",
        xy=(wt_mp * 1.12, ag_mp - 4.0),
        xytext=(wt_da * 0.89, ag_da + 4.8),
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.22", lw=1.0, color=PALETTE["cobalt"][0]),
        zorder=3,
    )
    ax_e.text(1420, 59.5, "+46.7 pp\n3.8× faster", ha="center", va="center", fontsize=5.3, style="italic", color=PALETTE["cobalt"][0])
    ax_e.text(e3m["fairnas"]["wall_time_s"] * 1.09, 100.8, "FairNAS", ha="left", va="center", fontsize=5.5, color=PALETTE["sage"][0])
    ax_e.text(wt_mp * 1.14, 94.5, "MetaPhase", ha="left", va="center", fontsize=5.7, fontweight="bold", color=PALETTE["cobalt"][0])
    ax_e.annotate(
        "Random",
        xy=(e3m["random_search"]["wall_time_s"], 88.2),
        xytext=(340, 74.5),
        ha="center",
        va="center",
        fontsize=5.4,
        color=PALETTE["slate"][0],
        arrowprops=dict(arrowstyle="-", lw=0.45, color="#94A3B8", shrinkA=1, shrinkB=2),
    )
    ax_e.annotate(
        "SPOS",
        xy=(e3m["spos"]["wall_time_s"], 88.2),
        xytext=(610, 74.5),
        ha="center",
        va="center",
        fontsize=5.4,
        color=PALETTE["plum"][0],
        arrowprops=dict(arrowstyle="-", lw=0.45, color="#94A3B8", shrinkA=1, shrinkB=2),
    )
    ax_e.text(wt_da, 33.0, "DARTS-960", ha="center", va="center", fontsize=5.5, color=PALETTE["terracotta"][0])
    ax_e.set_xscale("log")
    ax_e.set_xlim(260, 4800)
    ax_e.set_xticks([400, 1000, 3000])
    ax_e.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_e.set_ylim(20, 107)
    ax_e.set_yticks([25, 50, 75, 100])
    ax_e.set_xlabel("30-Cell Wall Time (s)")
    ax_e.set_ylabel("Phase Agreement (%)")
    tag_panel(ax_e, "e", -0.25, 1.09)

    # (f) E2 Exhaustive Enumeration (4^2=16 & 4^3=64): Global Hybrid Opt vs Best Homo vs MetaPhase
    ax_f = fig.add_subplot(gs[1, 2])
    despine(ax_f)
    e2a = p0["e2_exhaustive_enumeration"]["e2a_2layer_16"]
    e2b = p0["e2_exhaustive_enumeration"]["e2b_3layer_64"]
    regs_e2 = [
        ("2L (.5,.6)", e2a["rho=0.5_lam=0.6"]),
        ("2L (1,0)", e2a["rho=1.0_lam=0.0"]),
        ("2L (1,1.2)", e2a["rho=1.0_lam=1.2"]),
        ("3L (.75,.25)", e2b["rho=0.75_lam=0.25"]),
        ("3L (.75,.6)", e2b["rho=0.75_lam=0.6"]),
    ]
    xr = np.arange(len(regs_e2))
    opt_fe = [v["global_opt_fe"] for _, v in regs_e2]
    homo_fe = [v["best_homo_fe"] for _, v in regs_e2]
    mp_fe = [v["metaphase_mean_exact_fe"] for _, v in regs_e2]
    ax_f.plot(xr, homo_fe, "--s", markersize=4.0, color=PALETTE["ochre"][0], lw=1.0, label="Best Homo.")
    ax_f.plot(xr, mp_fe, "-^", markersize=4.2, color=PALETTE["cobalt"][0], lw=1.15, label="MetaPhase")
    ax_f.plot(xr, opt_fe, "-*", markersize=6.0, color=PALETTE["sage"][0], lw=1.2, label="Global Opt.")
    for xi in xr:
        ax_f.plot([xi, xi], [opt_fe[xi], homo_fe[xi]], color="#CBD5E1", lw=0.8, zorder=1)
    ax_f.set_xticks(xr)
    ax_f.set_xticklabels([k for k, _ in regs_e2], fontsize=5.2, rotation=18, ha="right")
    ax_f.set_ylim(-0.05, 1.32)
    ax_f.set_ylabel(r"Exact Free Energy $\mathcal{F}$")
    ax_f.legend(loc="upper left", ncol=1, handlelength=1.1, fontsize=5.5)
    tag_panel(ax_f, "f", -0.24, 1.09)

    save_both(fig, "fig2.pdf")


# ==============================================================================
# FIG 3: 3x2 — Kinetic Trapping, Causal Interventions, Finite-T Mechanics & Capacity
# ==============================================================================


def build_fig3(p0: Dict[str, Any], p1_exp: Dict[str, Any], e8: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(7.2, 4.80))
    gs = GridSpec(2, 3, figure=fig, left=0.075, right=0.94, top=0.945, bottom=0.105, wspace=0.44, hspace=0.40)

    # (a) E4A Timescale Ratio Sweep (eta_theta / eta_w)
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a)
    e4a = p0["e4_causal_trapping"]["e4a_timescale_sweep"]
    ratios = [0.25, 1.0, 4.0, 10.0, 30.0, 100.0]
    losses_4a = [e4a[str(r)]["mean_val_loss"] for r in ratios]
    pa_4a = [e4a[str(r)]["mean_p_attn"] for r in ratios]
    ax_a.plot(ratios, losses_4a, "-o", markersize=3.8, color=PALETTE["terracotta"][0], lw=1.25, label="Val Loss")
    ax_a.set_xscale("log")
    ax_a.set_xticks([0.25, 1, 4, 10, 30, 100])
    ax_a.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_a.set_ylim(-0.02, 0.38)
    ax_a.set_xlabel(r"Timescale Ratio $\eta_\theta / \eta_w$")
    ax_a.set_ylabel("Validation Loss", color=PALETTE["terracotta"][0])
    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.plot(ratios, pa_4a, "--s", markersize=3.4, color=PALETTE["cobalt"][0], lw=1.1, label=r"$p_{\mathrm{attn}}$")
    ax_a2.set_ylim(0.0, 0.55)
    ax_a2.set_ylabel(r"$p_{\mathrm{attn}}$", color=PALETTE["cobalt"][0], fontsize=7.0)
    ax_a2.tick_params(axis="y", labelsize=6.2, colors=PALETTE["cobalt"][0])
    h1, l1 = ax_a.get_legend_handles_labels()
    h2, l2 = ax_a2.get_legend_handles_labels()
    ax_a.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=5.5, handlelength=1.1)
    tag_panel(ax_a, "a", -0.25, 1.09)

    # (b) E4B Causal Rescue & E4C Decoupled Attenuation
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b)
    e4b = p0["e4_causal_trapping"]["e4b_causal_rescue"]
    e4c = p0["e4_causal_trapping"]["e4c_causal_induce"]
    # Plot paired Baseline vs Rescue at ratio=30 and ratio=100 plus Decoupled scale=0.05
    cats = ["r=30\nCoup.", "r=100\nCoup.", "Dec.\n(s=0.05)"]
    base_v = [e4b["30.0"]["baseline_val_loss"], e4b["100.0"]["baseline_val_loss"], e4c["1.0"]["mean_val_loss"]]
    int_v = [e4b["30.0"]["rescued_val_loss"], e4b["100.0"]["rescued_val_loss"], e4c["0.05"]["mean_val_loss"]]
    xb = np.arange(3)
    ax_b.bar(xb - 0.17, base_v, width=0.33, facecolor=PALETTE["slate"][1], edgecolor=PALETTE["slate"][0], lw=0.75, label="Baseline")
    ax_b.bar(xb + 0.17, int_v, width=0.33, facecolor=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], lw=0.75, label="Interv.")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(cats, fontsize=6.0)
    ax_b.set_ylim(0, 0.70)
    ax_b.set_ylabel("Validation Loss")
    ax_b.legend(loc="upper left", ncol=2, handlelength=1.0, columnspacing=0.5, fontsize=5.5)
    tag_panel(ax_b, "b", -0.25, 1.09)

    # (c) E6A Temperature Sweep: Empirical vs Theoretical Entropy & Susceptibility Peak
    ax_c = fig.add_subplot(gs[0, 2])
    despine(ax_c)
    e6a = p0["e6_thermo_hysteresis"]["e6a_temp_sweep"]
    Ts = e6a["temps"]
    emp_H = [float(np.mean(e6a["by_T"][str(t)]["emp_entropy_curve"])) for t in Ts]
    th_H = [float(np.mean(e6a["by_T"][str(t)]["theo_entropy_curve"])) for t in Ts]
    chi_m = [e6a["by_T"][str(t)]["chi_max"] for t in Ts]
    ax_c.plot(Ts, th_H, "--", color="#1A1E24", lw=1.0, label=r"Th. $\mathcal{H}$")
    ax_c.plot(Ts, emp_H, "-o", markersize=3.5, color=PALETTE["cobalt"][0], lw=1.2, label=r"Emp. $\mathcal{H}$")
    ax_c.set_xscale("log")
    ax_c.set_xticks([0.03, 0.1, 0.3, 1.5])
    ax_c.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_c.set_ylim(-0.05, 1.48)
    ax_c.set_xlabel("Temperature $T$")
    ax_c.set_ylabel(r"Entropy $\mathcal{H}(p)$")
    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    ax_c2.plot(Ts, chi_m, "-^", markersize=3.4, color=PALETTE["sage"][0], lw=1.1, label=r"$\chi_{\max}$")
    ax_c2.set_ylim(0, 1.20)
    ax_c2.set_ylabel(r"$\chi_{\max}$", color=PALETTE["sage"][0], fontsize=7.0)
    ax_c2.tick_params(axis="y", labelsize=6.2, colors=PALETTE["sage"][0])
    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(h1 + h2, l1 + l2, loc="center right", fontsize=5.3, handlelength=1.0)
    tag_panel(ax_c, "c", -0.25, 1.09)

    # (d) E6B Forward vs Reverse lambda Hysteresis Loops
    ax_d = fig.add_subplot(gs[1, 0])
    despine(ax_d)
    e6b = p0["e6_thermo_hysteresis"]["e6b_hysteresis"]
    lams_h = e6b["lambdas_fwd"]
    for mk, mlbl, ck in [("decoupled_T0.04", "Dec. T=.04", "cobalt"), ("decoupled_T0.20", "Dec. T=.20", "sage"), ("coupled_darts", "Coupled", "terracotta")]:
        fwd = np.array(e6b[mk]["mean_fwd"])
        rev = np.array(e6b[mk]["mean_rev"])
        ax_d.plot(lams_h, fwd, "-", color=PALETTE[ck][0], lw=1.2, label=mlbl)
        ax_d.plot(lams_h, rev, "--", color=PALETTE[ck][0], lw=1.0)
        if mk == "decoupled_T0.04":
            ax_d.fill_between(lams_h, fwd, rev, color=PALETTE[ck][1], alpha=0.28)
    ax_d.set_xlim(0.0, 3.2)
    ax_d.set_ylim(0.15, 1.03)
    ax_d.set_xticks([0, 0.8, 1.6, 2.4, 3.2])
    ax_d.set_xlabel(r"Annealed Price $\lambda$ ($\rho=0.75$)")
    ax_d.set_ylabel(r"Compute $\langle C \rangle$")
    ax_d.legend(loc="upper right", fontsize=5.4, handlelength=1.1)
    tag_panel(ax_d, "d", -0.25, 1.09)

    # (e) E8B Controlled MQAR Capacity Ablation on RTX 4090 (Shaded-Ribbon Curves)
    ax_e = fig.add_subplot(gs[1, 1])
    despine(ax_e)
    mq_d = e8["e8b_mqar_depth_ablation"]
    cfgs = ["2L_d64", "2L_d128", "3L_d128"]
    xc = np.arange(len(cfgs), dtype=float)
    ax_e.axvspan(-0.25, 0.5, color="#F8FAFC", zorder=0)
    ax_e.axvline(0.5, color="#CBD5E1", linestyle="--", lw=0.75, zorder=1)
    for m_name, mlbl, ck, ls, mk in [
        ("MetaPhase_Law34", "MetaPhase", "cobalt", "-", "*"),
        ("StandardTransformer", "Transf.", "terracotta", "--", "s"),
        ("PureTTT", "PureTTT", "ochre", "-.", "d"),
    ]:
        means = np.array([mq_d[c][m_name]["mqar_acc"]["mean"] * 100.0 for c in cfgs])
        stds = np.array([mq_d[c][m_name]["mqar_acc"]["std"] * 100.0 for c in cfgs])
        ax_e.fill_between(
            xc,
            np.clip(means - stds, 0.0, 100.0),
            np.clip(means + stds, 0.0, 100.0),
            color=PALETTE[ck][1],
            alpha=0.16,
            lw=0,
            zorder=1,
        )
        ax_e.plot(
            xc,
            means,
            linestyle=ls,
            color=PALETTE[ck][0],
            lw=1.75 if m_name == "MetaPhase_Law34" else 1.25,
            zorder=3,
        )
        ax_e.scatter(
            xc,
            means,
            s=54 if m_name == "MetaPhase_Law34" else 26,
            marker=mk,
            facecolor=PALETTE[ck][1],
            edgecolor=PALETTE[ck][0],
            linewidths=0.85,
            label=mlbl,
            zorder=4,
        )
    ax_e.set_xlim(-0.25, 2.25)
    ax_e.set_xticks(xc)
    ax_e.set_xticklabels(["2L, d=64", "2L, d=128", "3L, d=128"], fontsize=5.8)
    ax_e.set_ylim(-4, 108)
    ax_e.set_yticks([0, 25, 50, 75, 100])
    ax_e.set_ylabel("MQAR Recall (%)")
    ax_e.legend(loc="lower right", fontsize=5.4, handletextpad=0.25)
    tag_panel(ax_e, "e", -0.25, 1.09)

    # (f) Meta-Flexibility Tax (Dense unpruned vs Compiled Top-1)
    ax_f = fig.add_subplot(gs[1, 2])
    despine(ax_f)
    sc_tax = p1_exp["exp2_scaling"]
    Ls_tax = [64, 128, 256, 512, 1024, 2048]
    tax_styles = [
        ("AllLearnableDense", "Dense (Unpruned)", PALETTE["terracotta"][0], "--", "o"),
        ("SelfEvolvingPruned", "Compiled", PALETTE["cobalt"][0], "-", "*"),
        ("StandardTransformer", "Transf.", PALETTE["slate"][0], ":", "s"),
        ("PureTTTDelta", "TTT", PALETTE["ochre"][0], "-.", "d"),
    ]
    for m, lbl, lc, ls, mk in tax_styles:
        ys = [sc_tax[m][str(L)]["latency_ms"] for L in Ls_tax]
        ax_f.plot(Ls_tax, ys, linestyle=ls, marker=mk, markersize=3.6, color=lc, lw=1.3 if "Compiled" in lbl else 1.0, label=lbl)
    ax_f.set_xscale("log", base=2)
    ax_f.set_yscale("log")
    ax_f.set_xticks([64, 256, 1024, 2048])
    ax_f.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_f.set_xlabel("Sequence Length L")
    ax_f.set_ylabel("Latency (ms)")
    ax_f.legend(loc="upper left", ncol=1, handlelength=1.2, fontsize=5.4)
    tag_panel(ax_f, "f", -0.25, 1.09)

    save_both(fig, "fig3.pdf")


# ==============================================================================
# FIG 4: Migration + User Fig 4B | 4-Row KDE Bands | Margin & Mean Compute (8 Subplots)
# ==============================================================================


def _softmax_last(x: np.ndarray) -> np.ndarray:
    z = x - x.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def build_fig4(gpu: Dict[str, Any], r2: Dict[str, Any], r3: Dict[str, Any]) -> None:
    """Redesigned 5-panel Fig. 4: R2-2/E12 length extrap, fig4b schematic, R2-6C cross-HW, E10 NAS, E9 traj."""
    fig = plt.figure(figsize=(7.2, 5.25))
    gs = GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[1.02, 1.38],
        left=0.088,
        right=0.985,
        top=0.955,
        bottom=0.095,
        hspace=0.33,
    )
    gs_top = gs[0].subgridspec(1, 2, width_ratios=[1.04, 2.06], wspace=0.14)
    gs_bot = gs[1].subgridspec(1, 3, width_ratios=[1.02, 1.15, 0.98], wspace=0.41)

    # (a) Frozen Length Extrapolation (R2-2 + E12 Fresh Seeds) vs Prior N=192
    ax_a = fig.add_subplot(gs_top[0, 0])
    despine(ax_a)
    r22 = r2["r2_2_length"]["ood_evaluation"]
    e12r = r3.get("e12_fresh_r22", {})
    cond_keys = [("64", "192"), ("64", "384"), ("128", "192"), ("128", "384")]
    x_a = np.arange(len(cond_keys) + (1 if "fresh_acc" in e12r else 0))
    lbls_a = ["d64\n192", "d64\n384", "d128\n192", "d128\n384"]
    accs_a = [100.0 * r22[dm][nl]["pred_vs_gt_acc"] for dm, nl in cond_keys]
    rs_a = [100.0 * r22[dm][nl]["alignment_stats"]["mean_within_cell_spearman_r"] for dm, nl in cond_keys]
    if "fresh_acc" in e12r:
        lbls_a.append("Fresh\n777+")
        accs_a.append(100.0 * e12r["fresh_acc"])
        rs_a.append(100.0 * max(0.0, e12r.get("alignment_stats", {}).get("mean_within_cell_spearman_r", 0.0)))

    w_a = 0.34
    ax_a.bar(x_a - w_a / 2, accs_a, width=w_a, color=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], lw=0.8, label="Match (%)")
    ax_a.bar(x_a + w_a / 2, rs_a, width=w_a, color=PALETTE["sage"][1], edgecolor=PALETTE["sage"][0], lw=0.8, label=r"Cell $\bar{r}\times 100$")
    ax_a.axhline(37.5, color=PALETTE["terracotta"][0], ls="--", lw=0.95, label="Prior (37.5%)")
    for xi, av in zip(x_a, accs_a):
        ax_a.text(xi - w_a / 2, av + 2.0, f"{av:.0f}", ha="center", va="bottom", fontsize=5.2, color=PALETTE["cobalt"][0])
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(lbls_a, fontsize=6.0)
    ax_a.set_ylim(0, 134)
    ax_a.set_ylabel("Frozen OOD score (%)")
    ax_a.legend(loc="upper right", ncol=2, fontsize=5.1, columnspacing=0.5, handlelength=1.0)
    tag_panel(ax_a, "a", -0.25, 1.07)

    # (b) Container for user-supplied vector schematic PDF
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(0, 1)
    ax_b.axis("off")
    tag_panel(ax_b, "b", -0.02, 1.07)

    # (c) Cross-Hardware Physical Energy Transfer (RTX 4090 vs 4080 SUPER Total & Dynamic)
    ax_c = fig.add_subplot(gs_bot[0, 0])
    despine(ax_c)
    chw = r2["r2_6_noneq"]["cross_hardware_energy_transfer"]
    ops4 = ["local_kernel", "ssm_linear", "fast_weight_ttt", "global_attn"]
    c_4090 = [chw["vs_rtx4090"]["c_4090_tot"][o] for o in ops4]
    c_4080t = [chw["c_energy_tot_norm"][o] for o in ops4]
    c_4080d = [chw["c_energy_dyn_norm"][o] for o in ops4]
    x_c = np.arange(4)
    w_c = 0.25
    ax_c.bar(x_c - w_c, c_4090, width=w_c, color=PALETTE["plum"][1], edgecolor=PALETTE["plum"][0], lw=0.75, label="4090 Total")
    ax_c.bar(x_c, c_4080t, width=w_c, color=PALETTE["terracotta"][1], edgecolor=PALETTE["terracotta"][0], lw=0.75, label="4080S Total")
    ax_c.bar(x_c + w_c, c_4080d, width=w_c, color=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], lw=0.75, label="4080S Dyn.")
    m_tot = 100.0 * chw["vs_rtx4090"]["matches_tot_vs_emp"] / 30.0
    m_dyn = 100.0 * chw["vs_rtx4090"]["matches_dyn_vs_emp"] / 30.0
    m_th = 100.0 * chw["vs_rtx4090"]["matches_tot_vs_4090_theory"] / 30.0
    ax_c.text(
        0.03, 0.96,
        f"Emp: {m_tot:.1f}% tot / {m_dyn:.1f}% dyn\nTheory transfer: {m_th:.1f}%",
        transform=ax_c.transAxes, fontsize=5.3, va="top", ha="left", color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.2", fc=PALETTE["cobalt"][2], ec="none", alpha=0.85),
    )
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([OP_SHORT[o] for o in ops4], fontsize=6.4)
    ax_c.set_ylim(0, 1.12)
    ax_c.set_ylabel(r"Normalized Energy Cost $C_k$")
    ax_c.legend(loc="upper left", bbox_to_anchor=(0.0, 0.77), ncol=1, fontsize=5.1, handlelength=1.0)
    tag_panel(ax_c, "c", -0.25, 1.07)

    # (d) E10 Theory-Guided NAS Ablations: 2D Efficiency-Regret Pareto Frontier (3 spaces)
    ax_d = fig.add_subplot(gs_bot[0, 1])
    despine(ax_d)
    ax_d.grid(True, linestyle=":", linewidth=0.45, color="#D8DCE2", alpha=0.75)
    e10_sp = r3.get("e10_nas_ablations", {}).get("spaces", {})
    sp_list = ["2L_space16", "3L_space64", "4L_space256"]
    m_specs = [
        ("FairNAS_Full_960", "Full 960", "slate", "s", 28, (3, 7), "right", "bottom"),
        ("Random2_FairNAS_480", "Rand-2 480", "ochre", "^", 30, (-6, 0), "right", "center"),
        ("LossTop2_FairNAS_480", "Loss-2 480", "plum", "v", 30, (0, -8), "center", "top"),
        ("ParetoAll_FairNAS_480", "Pareto 480", "terracotta", "o", 28, (-16, 7), "center", "bottom"),
        ("TheoryFairNAS_240", "Theory 240", "sage", "D", 32, (-22, 8), "left", "bottom"),
        ("TheoryFairNAS_480", "Theory 480", "cobalt", "*", 76, (5, 7), "left", "bottom"),
    ]
    max_t = 155.0
    if e10_sp:
        s_times, e2e_times, regs = [], [], []
        for mk, *_ in m_specs:
            st_sum = sum(e10_sp[sp]["methods"][mk]["mean_search_time_s"] for sp in sp_list)
            e2e_sum = sum(e10_sp[sp]["methods"][mk]["end_to_end_3space_amort_time_s"] for sp in sp_list)
            reg_m = float(np.mean([e10_sp[sp]["methods"][mk]["mean_regret"] for sp in sp_list]))
            s_times.append(st_sum)
            e2e_times.append(e2e_sum)
            regs.append(reg_m)
        max_t = max(max(e2e_times), max(s_times))

        # Background regimes: bottom-left Pareto optimal zone vs. top high-regret baseline plateau
        pareto_box = patches.FancyBboxPatch(
            (4, -0.055),
            112.0,
            0.29,
            boxstyle="round,pad=0.015,rounding_size=0.04",
            facecolor=PALETTE["cobalt"][2],
            edgecolor=PALETTE["cobalt"][0],
            linewidth=0.55,
            linestyle="--",
            alpha=0.35,
            zorder=1,
        )
        ax_d.add_patch(pareto_box)
        ax_d.axhspan(0.81, 1.07, facecolor="#F5ECE8", alpha=0.55, zorder=0)
        ax_d.text(10, 0.20, "Pareto frontier", fontsize=5.1, fontweight="bold", color=PALETTE["cobalt"][0], zorder=2)

        for st_v, e2_v, rg_v, (mk, lbl, ck, mkr, msz, off, ha, va) in zip(s_times, e2e_times, regs, m_specs):
            edge, fill, _ = PALETTE[ck]
            is_th = mk.startswith("Theory")
            if e2_v > st_v + 1e-4:
                ax_d.plot(
                    [st_v, e2_v],
                    [rg_v, rg_v],
                    "-" if is_th else "--",
                    color=edge,
                    lw=1.35 if is_th else 1.0,
                    alpha=0.88,
                    zorder=3,
                )
            ax_d.scatter([st_v], [rg_v], s=22, facecolor="#FFFFFF", edgecolor=edge, lw=0.95, zorder=4)
            ax_d.scatter([e2_v], [rg_v], s=msz, marker=mkr, facecolor=fill, edgecolor=edge, lw=0.85, zorder=5)
            txt = f"{lbl} ({rg_v:.3f})" if is_th else lbl
            ax_d.annotate(
                txt,
                xy=(e2_v, rg_v),
                xytext=off,
                textcoords="offset points",
                fontsize=5.15,
                fontweight="bold" if mk == "TheoryFairNAS_480" else "normal",
                color=edge,
                ha=ha,
                va=va,
                zorder=6,
            )

        ax_d.annotate(
            "-99.9%\nregret",
            xy=(106.6, 0.04),
            xytext=(124.0, 0.50),
            fontsize=5.2,
            fontweight="bold",
            color=PALETTE["cobalt"][0],
            ha="center",
            va="center",
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["cobalt"][0], lw=0.95, connectionstyle="arc3,rad=-0.22"),
            zorder=6,
        )
        h_s = ax_d.scatter([], [], s=22, facecolor="#FFFFFF", edgecolor="#333840", lw=0.9, label="Search only")
        h_e = ax_d.scatter([], [], s=24, facecolor="#BAC0C8", edgecolor="#333840", lw=0.9, label="+Calib (3sp)")
        ax_d.legend(handles=[h_s, h_e], loc="center left", bbox_to_anchor=(0.01, 0.51), fontsize=5.1, handletextpad=0.25)

    ax_d.set_xlim(0, max_t * 1.14)
    ax_d.set_ylim(-0.08, 1.09)
    ax_d.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_d.set_xlabel("3-Space Wall Time (s)")
    ax_d.set_ylabel("Mean Regret $\\Delta\\mathcal{F}$", labelpad=2.5)
    tag_panel(ax_d, "d", -0.25, 1.07)

    # (e) E9 Cross-Task Trajectory Prediction Accuracy (Overall vs Non-Local)
    ax_e = fig.add_subplot(gs_bot[0, 2])
    despine(ax_e)
    e9_agg = r3.get("e9_cross_task_traj", {}).get("aggregate", {})
    if e9_agg:
        raw_keys = [k for k in e9_agg.keys() if k.startswith("Raw_t")]
        raw_keys.sort(key=lambda s: int(s.split("_t")[1]))
        ext_keys = [k for k in e9_agg.keys() if k.startswith("CurveExtrap_t")]
        ext_keys.sort(key=lambda s: int(s.split("_t")[1]))
        jnt_keys = [k for k in e9_agg.keys() if k.startswith("CurveGradJoint_t")]
        jnt_keys.sort(key=lambda s: int(s.split("_t")[1]))

        def _xy(keys_l: List[str], field: str) -> Tuple[List[float], List[float]]:
            return (
                [100.0 * e9_agg[k]["compute_fraction_vs_480"] for k in keys_l],
                [100.0 * e9_agg[k][field] for k in keys_l],
            )

        xr, yr_nl = _xy(raw_keys, "nonlocal_acc")
        xe, ye_nl = _xy(ext_keys, "nonlocal_acc")
        xj, yj_nl = _xy(jnt_keys, "nonlocal_acc")
        _, yj_all = _xy(jnt_keys, "overall_acc")
        ax_e.plot(xr, yr_nl, ":o", color=PALETTE["slate"][0], ms=3.5, lw=1.05, label="Raw (Non-loc)")
        ax_e.plot(xe, ye_nl, "--s", color=PALETTE["ochre"][0], ms=3.5, lw=1.1, label="Extrap (Non-loc)")
        ax_e.plot(xj, yj_nl, "-D", color=PALETTE["cobalt"][0], ms=3.8, lw=1.25, label="Joint (Non-loc)")
        ax_e.plot(xj, yj_all, "-^", color=PALETTE["sage"][0], ms=3.8, lw=1.15, alpha=0.85, label="Joint (All 8)")
        if "AdaptiveConv" in e9_agg:
            ad = e9_agg["AdaptiveConv"]
            ax_e.scatter([100.0 * ad["compute_fraction_vs_480"]], [100.0 * ad["nonlocal_acc"]], marker="*", s=78, facecolor=PALETTE["terracotta"][1], edgecolor=PALETTE["terracotta"][0], lw=0.9, zorder=6, label="Adapt (Non-loc)")
            ax_e.scatter([100.0 * ad["compute_fraction_vs_480"]], [100.0 * ad["overall_acc"]], marker="*", s=58, facecolor="#FFFFFF", edgecolor=PALETTE["terracotta"][0], lw=0.9, zorder=5)
    ax_e.set_ylim(-5, 115)
    ax_e.set_xlim(0, 108)
    ax_e.set_xlabel("Early Budget (% of 480 steps)")
    ax_e.set_ylabel("Winner Accuracy (%)")
    ax_e.legend(loc="lower right", ncol=1, fontsize=4.9, handlelength=1.1)
    tag_panel(ax_e, "e", -0.25, 1.07)

    fig.canvas.draw()
    bbox_b = ax_b.get_position()
    tmp_path = "/tmp/fig4_base.pdf"
    fig.savefig(tmp_path, format="pdf", dpi=300)
    plt.close(fig)

    out_dir = os.environ.get("METAPHASE_FIG_DIR", "figures")
    os.makedirs(out_dir, exist_ok=True)
    base_doc = pymupdf.open(tmp_path)
    src_doc = pymupdf.open(os.path.join(os.path.dirname(__file__), "fig4b_user.pdf"))
    page = base_doc[0]
    W_pt, H_pt = page.rect.width, page.rect.height
    rect_b = pymupdf.Rect(bbox_b.x0 * W_pt, (1.0 - bbox_b.y1) * H_pt, bbox_b.x1 * W_pt, (1.0 - bbox_b.y0) * H_pt)
    page.show_pdf_page(rect_b, src_doc, 0, keep_proportion=True)
    base_doc.save(os.path.join(out_dir, "fig4.pdf"), deflate=True, garbage=3)
    src_doc.close()
    base_doc.close()
    if os.path.exists(tmp_path):
        os.remove(tmp_path)


# ==============================================================================
# FIG 5: 3x2 — Cross-Domain Generalization & Neural-Operator / Long-Context Benchmarks
# ==============================================================================


def build_fig5(gpu: Dict[str, Any], loc: Dict[str, Any], e7: Dict[str, Any], e8: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(7.2, 4.95))
    gs = GridSpec(2, 3, figure=fig, left=0.075, right=0.985, top=0.90, bottom=0.095, wspace=0.38, hspace=0.48)

    l_vis = gpu["cifar10"]["_metaphase_arch"]["layers"] + gpu["cifar100"]["_metaphase_arch"]["layers"]
    xl_vis = [f"{i}" for i in range(6)] + [f"{i}" for i in range(6)]

    # (a) Grouped Emergent Stacked Operator Strips (CIFAR-10 & CIFAR-100)
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a)
    xs_v = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.7, 7.7, 8.7, 9.7, 10.7, 11.7])
    bottoms = np.zeros(len(l_vis))
    for k, key_name in enumerate(OP_ORDER):
        heights = np.array([float(l["op_probs"][k]) * 100.0 for l in l_vis])
        ck = OP_COLOR_KEY[key_name]
        ax_a.bar(
            xs_v,
            heights,
            bottom=bottoms,
            width=0.74,
            facecolor=PALETTE[ck][1],
            edgecolor="#FFFFFF",
            linewidth=0.65,
            label=OP_SHORT[key_name],
            zorder=3,
        )
        for xi, bot, h_val in zip(xs_v, bottoms, heights):
            if h_val >= 30.0:
                ax_a.text(
                    xi,
                    bot + 0.5 * h_val,
                    OP_CODE[key_name],
                    ha="center",
                    va="center",
                    fontsize=5.5,
                    color="#1A1E24",
                    zorder=4,
                )
        bottoms += heights
    ax_a.axvline(5.85, color="#64748B", linestyle="--", lw=0.75, zorder=2)
    ax_a.plot([-0.35, 5.35], [102.2, 102.2], color="#333840", lw=0.65)
    ax_a.plot([6.35, 12.05], [102.2, 102.2], color="#333840", lw=0.65)
    ax_a.text(2.5, 104.2, "CIFAR-10", ha="center", va="bottom", fontsize=6.0, color="#1A1E24")
    ax_a.text(9.2, 104.2, "CIFAR-100", ha="center", va="bottom", fontsize=6.0, color="#1A1E24")
    ax_a.set_xlim(-0.65, 12.35)
    ax_a.set_ylim(0, 113)
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_xticks(xs_v)
    ax_a.set_xticklabels(xl_vis, fontsize=5.6)
    ax_a.set_xlabel("Layer Depth")
    ax_a.set_ylabel("Operator Weight (%)")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, 1.19), ncol=5, handlelength=0.8, columnspacing=0.45, fontsize=5.4)
    tag_panel(ax_a, "a", -0.24, 1.15)

    # (b) E8A Long-Context Code LM Connected Trajectory Frontier (L=1024 -> L=2048)
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b)
    ax_b.grid(True, linestyle=":", linewidth=0.45, color="#D8DCE2", alpha=0.75)
    lm_long = e8["e8a_long_context_lm"]
    lm_specs = [
        ("MetaPhase", "MetaPhase", "cobalt", "*"),
        ("PureSSM", "PureSSM", "sage", "^"),
        ("PureTTT", "PureTTT", "ochre", "d"),
        ("StandardTransformer", "Transformer", "terracotta", "s"),
    ]
    x_mp, y_mp = lm_long["1024"]["models"]["MetaPhase"]["tokens_per_sec_bs4"] / 1e3, lm_long["1024"]["models"]["MetaPhase"]["bpb"]
    x_ss, y_ss = lm_long["1024"]["models"]["PureSSM"]["tokens_per_sec_bs4"] / 1e3, lm_long["1024"]["models"]["PureSSM"]["bpb"]
    ax_b.plot([x_ss, x_mp], [y_ss, y_mp], linestyle="--", color="#94A3B8", lw=0.85, zorder=1)
    ax_b.text(372, 1.61, r"Better $\searrow$", ha="right", va="bottom", fontsize=5.7, style="italic", color="#64748B")
    for m_k, mlbl, ck, mk in lm_specs:
        x1 = lm_long["1024"]["models"][m_k]["tokens_per_sec_bs4"] / 1e3
        y1 = lm_long["1024"]["models"][m_k]["bpb"]
        x2 = lm_long["2048"]["models"][m_k]["tokens_per_sec_bs4"] / 1e3
        y2 = lm_long["2048"]["models"][m_k]["bpb"]
        ax_b.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", lw=1.05, color=PALETTE[ck][0], shrinkA=4, shrinkB=4),
            zorder=2,
        )
        ax_b.scatter([x1], [y1], s=54 if m_k == "MetaPhase" else 28, marker=mk, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.9, zorder=4)
        ax_b.scatter([x2], [y2], s=42 if m_k == "MetaPhase" else 22, marker=mk, facecolor="#FFFFFF", edgecolor=PALETTE[ck][0], lw=1.0, zorder=4)
    ax_b.text(324, 2.26, "MetaPhase", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=PALETTE["cobalt"][0])
    ax_b.text(230, 1.66, "PureSSM", ha="right", va="center", fontsize=5.8, color=PALETTE["sage"][0])
    ax_b.text(152, 2.61, "PureTTT", ha="left", va="center", fontsize=5.8, color=PALETTE["ochre"][0])
    ax_b.text(242, 3.16, "Transformer", ha="left", va="center", fontsize=5.8, color=PALETTE["terracotta"][0])
    h_key = [
        matplotlib.lines.Line2D([], [], marker="o", linestyle="none", markersize=4.2, markerfacecolor="#64748B", markeredgecolor="#333840", label=r"$L=1024$"),
        matplotlib.lines.Line2D([], [], marker="o", linestyle="none", markersize=4.2, markerfacecolor="#FFFFFF", markeredgecolor="#333840", label=r"$L=2048$"),
    ]
    ax_b.legend(handles=h_key, loc="upper left", fontsize=5.6, handletextpad=0.25)
    ax_b.set_xlim(110, 380)
    ax_b.set_ylim(1.55, 3.60)
    ax_b.set_xlabel("Throughput (k tok/s)")
    ax_b.set_ylabel("Validation BPB")
    tag_panel(ax_b, "b", -0.24, 1.15)

    # (c) E7 Multi-Resolution 2D Gray-Scott PDE: Smooth Shaded-Ribbon Profile Curves
    ax_c = fig.add_subplot(gs[0, 2])
    despine(ax_c)
    e7_m = e7["models_16_and_transfer"]
    e7_n32 = e7["native_32"]
    ax_c.axvspan(0.5, 1.5, color="#F8FAFC", zorder=0)
    cats_p = [r"$16{\times}16$", r"$16{\to}32$ ZS", r"$32{\times}32$"]
    xp = np.arange(3, dtype=float)
    y_floor = 2.0e-5
    p_specs = [
        ("MetaPhase", "MetaPhase", "cobalt", "*", "-"),
        ("FNO2D", "FNO2D", "sage", "^", ":"),
        ("UNet2D", "UNet2D", "ochre", "d", "-."),
        ("FixedCNN2D_Matched", "CNN2D-M", "terracotta", "s", "--"),
    ]
    for m_k, mlbl, ck, mk, ls in p_specs:
        ys = np.array([
            e7_m[m_k]["mse10_16"]["mean"],
            e7_m[m_k]["mse10_32_zeroshot"]["mean"],
            e7_n32[m_k]["mse10"],
        ], dtype=float)
        sds = np.array([
            e7_m[m_k]["mse10_16"]["std"],
            e7_m[m_k]["mse10_32_zeroshot"]["std"],
            0.0,
        ], dtype=float)
        ax_c.fill_between(
            xp[:2],
            np.maximum(ys[:2] - sds[:2], y_floor * 1.08),
            ys[:2] + sds[:2],
            color=PALETTE[ck][1],
            alpha=0.18,
            lw=0,
            zorder=1,
        )
        ax_c.plot(
            xp,
            ys,
            linestyle=ls,
            color=PALETTE[ck][0],
            lw=1.7 if m_k == "MetaPhase" else 1.2,
            zorder=3,
        )
        ax_c.scatter(
            xp,
            ys,
            s=48 if m_k == "MetaPhase" else 24,
            marker=mk,
            facecolor=PALETTE[ck][1],
            edgecolor=PALETTE[ck][0],
            lw=0.85,
            label=mlbl,
            zorder=4,
        )
    ax_c.set_yscale("log")
    ax_c.set_xlim(-0.28, 2.28)
    ax_c.set_xticks(xp)
    ax_c.set_xticklabels(cats_p, fontsize=5.8)
    ax_c.set_ylim(y_floor, 5.0e-2)
    ax_c.set_ylabel("10-Step Rollout MSE")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, 1.19), ncol=2, fontsize=5.4, handletextpad=0.2, columnspacing=0.6)
    tag_panel(ax_c, "c", -0.26, 1.15)

    # (d) CIFAR-10 -> CIFAR-100 Paired Slopegraph
    ax_d = fig.add_subplot(gs[1, 0])
    despine(ax_d)
    ax_d.grid(False, axis="y")
    ax_d.axvline(0.0, color="#CBD5E1", lw=0.75, zorder=1)
    ax_d.axvline(1.0, color="#CBD5E1", lw=0.75, zorder=1)
    m_slope = [
        ("FixedCNN_ConvNeXt", "ConvNeXt", "plum", "-", "o", 1.3),
        ("MetaPhase", "MetaPhase", "cobalt", "-", "*", 0.5),
        ("PureSSM", "SSM", "sage", "-", "^", -0.5),
        ("MLPMixer", "Mixer", "slate", "-", "s", -0.9),
        ("PureTTT", "TTT", "ochre", "-", "d", -1.2),
        ("FixedViT", "ViT", "terracotta", "--", "v", -3.3),
    ]
    for m_k, short_lbl, ck, ls, mk, y_off in m_slope:
        v10 = gpu["cifar10"]["models"][m_k]["test_acc"] * 100.0
        v100 = gpu["cifar100"]["models"][m_k]["test_acc"] * 100.0
        is_mp = m_k == "MetaPhase"
        ax_d.plot(
            [0.0, 1.0],
            [v10, v100],
            linestyle=ls,
            color=PALETTE[ck][0],
            lw=2.1 if is_mp else 1.15,
            alpha=1.0 if is_mp else 0.85,
            zorder=4 if is_mp else 2,
        )
        ax_d.scatter([0.0, 1.0], [v10, v100], s=48 if is_mp else 20, marker=mk, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.85, zorder=5 if is_mp else 3)
        if abs(y_off) > 1.0:
            ax_d.plot([-0.025, -0.06], [v10, v10 + y_off], color="#CBD5E1", lw=0.55, zorder=1)
        ax_d.text(
            -0.075,
            v10 + y_off,
            f"{v10:.1f}",
            ha="right",
            va="center",
            fontsize=5.3,
            fontweight="bold" if is_mp else "normal",
            color=PALETTE[ck][0] if is_mp else "#1A1E24",
        )
        ax_d.text(
            1.06,
            v100,
            f"{short_lbl} {v100:.1f}",
            ha="left",
            va="center",
            fontsize=5.3,
            fontweight="bold" if is_mp else "normal",
            color=PALETTE[ck][0] if is_mp else "#1A1E24",
        )
    ax_d.set_xlim(-0.38, 1.68)
    ax_d.set_ylim(34, 92)
    ax_d.set_xticks([0.0, 1.0])
    ax_d.set_xticklabels(["CIFAR-10", "CIFAR-100"], fontsize=6.2)
    ax_d.set_ylabel("Test Top-1 Accuracy (%)")
    tag_panel(ax_d, "d", -0.24, 1.13)

    # (e) BA+WS Graphs: Two-Layer Pastel Bubble Frontier
    ax_e = fig.add_subplot(gs[1, 1])
    despine(ax_e)
    ax_e.grid(True, linestyle=":", linewidth=0.45, color="#D8DCE2", alpha=0.75)
    g5 = loc["benchmark_5_graph"]["models"]
    mx_mp, my_mp = g5["MetaPhase"]["latency_ms"]["mean"], g5["MetaPhase"]["val_acc"]["mean"] * 100.0
    mx_mx, my_mx = g5["MLPMixer"]["latency_ms"]["mean"], g5["MLPMixer"]["val_acc"]["mean"] * 100.0
    mx_gc, my_gc = g5["FixedGCN"]["latency_ms"]["mean"], g5["FixedGCN"]["val_acc"]["mean"] * 100.0
    ax_e.plot([mx_mx, mx_mp], [my_mx, my_mp], linestyle=":", color="#CBD5E1", lw=0.95, zorder=1)
    ax_e.annotate(
        "",
        xy=(mx_mp, my_mp),
        xytext=(mx_gc, my_gc),
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.24", lw=1.05, color=PALETTE["cobalt"][0], shrinkA=12, shrinkB=12),
        zorder=3,
    )
    ax_e.text(10.8, 102.0, r"$1.65\times$ faster", ha="center", va="bottom", fontsize=5.5, style="italic", color=PALETTE["cobalt"][0])
    g_specs = [
        ("MetaPhase", "MetaPhase", "cobalt", -1.15, 0.0, "right"),
        ("FixedGCN", "GCN", "plum", 0.0, -4.6, "center"),
        ("FixedGraphTransformer", "GraphTrf", "terracotta", 0.0, 3.8, "center"),
        ("PureSSM", "PureSSM", "sage", 1.15, 0.0, "left"),
        ("MLPMixer", "Mixer", "slate", 0.0, 3.4, "center"),
    ]
    for m, lbl, ck, dx, dy, ha_al in g_specs:
        xm = g5[m]["latency_ms"]["mean"]
        ym = g5[m]["val_acc"]["mean"] * 100.0
        bsize = g5[m]["params"] / 520.0
        ax_e.scatter([xm], [ym], s=bsize, marker="o", facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], linewidths=1.05, alpha=0.72, zorder=4)
        if m == "MetaPhase":
            ax_e.scatter([xm], [ym], s=44, marker="*", facecolor=PALETTE["cobalt"][0], edgecolor="#FFFFFF", linewidths=0.45, zorder=5)
        ax_e.text(xm + dx, ym + dy, lbl, fontsize=5.7, fontweight="bold" if m == "MetaPhase" else "normal", color=PALETTE[ck][0], ha=ha_al, va="center", zorder=6)
    ax_e.text(14.9, 71.0, r"Size $\propto$ params", ha="right", va="bottom", fontsize=5.2, style="italic", color="#64748B")
    ax_e.set_xlim(1.6, 15.3)
    ax_e.set_ylim(70, 105.5)
    ax_e.set_xlabel("Latency (ms)")
    ax_e.set_ylabel("Graph Acc (%)")
    tag_panel(ax_e, "e", -0.24, 1.13)

    # (f) CartPole-v1 Polarity Reversal: 2D Survival-Horizon Phase Plane
    ax_f = fig.add_subplot(gs[1, 2])
    despine(ax_f)
    ax_f.grid(True, linestyle=":", linewidth=0.45, color="#D8DCE2", alpha=0.75)
    rl_m = gpu["rl_dual_gpu"]["models"]
    ax_f.axvspan(40, 132, color=PALETTE["cobalt"][2], alpha=0.36, zorder=0)
    ax_f.axvline(40, color=PALETTE["terracotta"][0], linestyle="--", lw=0.9, zorder=1)
    ax_f.text(42.5, 100.0, "Flip (t=40)", ha="left", va="center", fontsize=5.5, style="italic", color=PALETTE["terracotta"][0])

    mp_rl = rl_m["MetaPhaseRL_Dual"]
    mp_x, mp_y = mp_rl["mean_ep_len"]["mean"], mp_rl["post_flip_survival"]["mean"] * 100.0
    mp_sx, mp_sy = mp_rl["mean_ep_len"]["std"], mp_rl["post_flip_survival"]["std"] * 100.0
    ax_f.add_patch(
        patches.Ellipse(
            (mp_x, mp_y),
            width=2.0 * mp_sx,
            height=2.0 * mp_sy,
            facecolor=PALETTE["cobalt"][1],
            edgecolor=PALETTE["cobalt"][0],
            linestyle="--",
            lw=0.65,
            alpha=0.22,
            zorder=1,
        )
    )
    for vx, vy in zip(mp_rl["mean_ep_len"]["values"], mp_rl["post_flip_survival"]["values"]):
        ax_f.plot([mp_x, vx], [mp_y, vy * 100.0], color=PALETTE["cobalt"][1], lw=0.75, alpha=0.85, zorder=2)
        ax_f.scatter([vx], [vy * 100.0], s=18, facecolor=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], lw=0.65, alpha=0.85, zorder=3)
    ax_f.scatter([mp_x], [mp_y], s=58, marker="*", facecolor=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], lw=0.9, zorder=5)

    base_rl = [
        ("StaticPolicyRL", "Static", "slate", "o", 51.5, 6.0, "left"),
        ("RecurrentRL_GRU", "GRU", "sage", "^", 31.0, 12.5, "center"),
        ("RecurrentRL_LSTM", "LSTM", "plum", "d", 23.0, -5.8, "center"),
    ]
    for m_k, mlbl, ck, mk, lx, ly, ha_al in base_rl:
        bm = rl_m[m_k]
        bx, by = bm["mean_ep_len"]["mean"], bm["post_flip_survival"]["mean"] * 100.0
        for vx, vy in zip(bm["mean_ep_len"]["values"], bm["post_flip_survival"]["values"]):
            ax_f.scatter([vx], [vy * 100.0], s=12, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.5, alpha=0.45, zorder=2)
        ax_f.scatter([bx], [by], s=28, marker=mk, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.85, zorder=4)
        ax_f.text(lx, ly, mlbl, fontsize=5.6, color=PALETTE[ck][0], ha=ha_al, va="center", zorder=6)

    ax_f.annotate(
        "",
        xy=(mp_x - 8.5, mp_y - 6.5),
        xytext=(48.5, 9.5),
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.22", lw=0.95, color=PALETTE["cobalt"][0]),
        zorder=3,
    )
    ax_f.text(65.5, 45.0, "+65 pp", ha="center", va="center", fontsize=5.5, style="italic", color=PALETTE["cobalt"][0])
    ax_f.text(85.0, 82.0, "MP-RL", ha="center", va="center", fontsize=6.0, fontweight="bold", color=PALETTE["cobalt"][0])
    ax_f.set_xlim(12, 132)
    ax_f.set_ylim(-10, 108)
    ax_f.set_xticks([20, 40, 80, 120])
    ax_f.set_yticks([0, 25, 50, 75, 100])
    ax_f.set_xlabel("Episode Length (Steps)")
    ax_f.set_ylabel("Post-Flip Survival (%)")
    tag_panel(ax_f, "f", -0.26, 1.13)

    save_both(fig, "fig5.pdf")


def main() -> None:
    setup_science_style()
    r3_path = "results_gpu/science_r3_results.json"
    if "--r3" in sys.argv:
        idx = sys.argv.index("--r3")
        if idx + 1 < len(sys.argv):
            r3_path = sys.argv[idx + 1]

    gpu = json.load(open("results_gpu/gpu_results.json", "r", encoding="utf-8"))
    if "--fig4-only" in sys.argv:
        r2 = json.load(open("results_gpu/science_r2_results.json", "r", encoding="utf-8"))
        r3 = json.load(open(r3_path, "r", encoding="utf-8")) if os.path.exists(r3_path) else {}
        build_fig4(gpu, r2, r3)
        out_dir = os.environ.get("METAPHASE_FIG_DIR", "figures")
        print(f"Regenerated fig4.pdf in {out_dir}/ (using {r3_path})")
        return

    loc = json.load(open("results_metaphase/suite_results.json", "r", encoding="utf-8"))
    p1_exp = json.load(open("results/experiment_results.json", "r", encoding="utf-8"))
    p0 = json.load(open("results_gpu/science_p0_results.json", "r", encoding="utf-8"))
    e7 = json.load(open("results_gpu/p1_e7.json", "r", encoding="utf-8"))
    e8 = json.load(open("results_gpu/p1_e8.json", "r", encoding="utf-8"))

    if "--fig5-only" in sys.argv:
        build_fig5(gpu, loc, e7, e8)
        out_dir = os.environ.get("METAPHASE_FIG_DIR", "figures")
        print(f"Regenerated fig5.pdf in {out_dir}/ (fig1-fig4 preserved)!")
        return

    if "--fig23-only" in sys.argv:
        build_fig2(gpu, p0)
        build_fig3(p0, p1_exp, e8)
        out_dir = os.environ.get("METAPHASE_FIG_DIR", "figures")
        print(f"Regenerated fig2.pdf and fig3.pdf in {out_dir}/ (fig1, fig4, fig5 preserved)!")
        return

    # Keep fig1.pdf and fig4.pdf untouched unless requested
    build_fig2(gpu, p0)
    build_fig3(p0, p1_exp, e8)
    build_fig5(gpu, loc, e7, e8)
    out_dir = os.environ.get("METAPHASE_FIG_DIR", "figures")
    print(f"Regenerated fig2.pdf, fig3.pdf, and fig5.pdf in {out_dir}/ (fig1 & fig4 preserved)!")


if __name__ == "__main__":
    main()
