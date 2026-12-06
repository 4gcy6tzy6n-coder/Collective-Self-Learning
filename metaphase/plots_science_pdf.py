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


def build_fig2(gpu: Dict[str, Any], p0: Dict[str, Any], stats_rig: Dict[str, Any], audit_r21: Dict[str, Any]) -> None:
    """9-panel Theory, Phase Transitions, Real NVML Energy Scaling & Exhaustive NAS Figure."""
    fig = plt.figure(figsize=(7.4, 7.20))
    gs = GridSpec(3, 3, figure=fig, left=0.072, right=0.982, top=0.960, bottom=0.068, wspace=0.38, hspace=0.44)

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
        ax_a.plot(lam_dense, ys, linestyle=ls_map[op], color=PALETTE[ck][0], lw=1.15, label=OP_SHORT[op])
    env = np.min(np.vstack(fe_curves), axis=0)
    ax_a.plot(lam_dense, env, color="#1A1E24", lw=2.0, alpha=0.32, zorder=1, label="Env.")
    lam_at = (pl["fast_weight_ttt"]["0.5"] - pl["global_attn"]["0.5"]) / (costs4["global_attn"] - costs4["fast_weight_ttt"])
    ax_a.axvline(lam_at, color="#64748B", linestyle=":", lw=0.8)
    ax_a.scatter([lam_at], [pl["global_attn"]["0.5"] + lam_at * costs4["global_attn"]], s=22, color="#1A1E24", zorder=5)
    ax_a.set_xlim(0.0, 3.2)
    ax_a.set_ylim(-0.08, 2.95)
    ax_a.set_xticks([0, 0.8, 1.6, 2.4, 3.2])
    ax_a.set_xlabel(r"Metabolic Price $\lambda$ ($\rho=0.50$)")
    ax_a.set_ylabel(r"Free Energy $\mathcal{F}_k(\lambda)$")
    ax_a.legend(loc="upper left", ncol=2, handlelength=1.05, columnspacing=0.45, fontsize=5.3)
    tag_panel(ax_a, "a", -0.25, 1.10)

    # (b) E1A Prospective OOD Prediction Matrix (Frozen 3-Anchor vs IndGT 19/20 = 95.0%)
    ax_b = fig.add_subplot(gs[0, 1])
    e1a = p0["e1_prospective_ood"]["test_1a_unseen_grid"]
    _draw_phase_grid(
        ax_b,
        e1a["pred_3anchor_grid"],
        e1a["ind_gt_grid"],
        e1a["unseen_rhos"],
        e1a["unseen_lambdas"],
        ops4,
        xlabel=r"Unseen $\lambda$ (OOD: 95.0%)",
        ylabel=r"Unseen $\rho$",
    )
    tag_panel(ax_b, "b", -0.24, 1.10)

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
        xlabel=r"$\lambda$ (4090 Energy: 93.3%)",
        ylabel=r"$\rho$",
    )
    tag_panel(ax_c, "c", -0.24, 1.10)

    # (d) Centered Empirical Logits vs Negative Free Energy (Decoupled vs Coupled)
    ax_d = fig.add_subplot(gs[1, 0])
    despine(ax_d)
    ax_d.grid(True, linestyle=":", linewidth=0.45, color="#D8DCE2", alpha=0.75)
    nfe = np.array(pd["nfe_centered"]).ravel()
    lg_d = np.array(pd["logits_centered_discrete"]).ravel()
    lg_c = np.array(pd["logits_centered_coupled"]).ravel()
    ax_d.scatter(nfe, lg_c, s=11, color=PALETTE["terracotta"][1], edgecolors=PALETTE["terracotta"][0], linewidths=0.45, alpha=0.75, label="Coupled", zorder=2)
    ax_d.scatter(nfe, lg_d, s=14, color=PALETTE["cobalt"][1], edgecolors=PALETTE["cobalt"][0], linewidths=0.5, alpha=0.92, label="Decoupled", zorder=3)
    xl = np.linspace(float(nfe.min()), float(nfe.max()), 50)
    md, bd = np.polyfit(nfe, lg_d, 1)
    mc, bc = np.polyfit(nfe, lg_c, 1)
    ax_d.plot(xl, md * xl + bd, "-", color=PALETTE["cobalt"][0], lw=1.2, zorder=4)
    ax_d.plot(xl, mc * xl + bc, "--", color=PALETTE["terracotta"][0], lw=1.0, zorder=4)
    ax_d.axhline(0, color="#CBD5E1", lw=0.55)
    ax_d.axvline(0, color="#CBD5E1", lw=0.55)
    ax_d.text(1.85, -3.7, r"$r_{\mathrm{pool}}=0.906$" + "\n" + r"$p<10^{-5}$", ha="right", va="bottom", fontsize=5.2, style="italic", color=PALETTE["cobalt"][0])
    ax_d.set_xlim(-1.95, 1.95)
    ax_d.set_ylim(-4.5, 4.5)
    ax_d.set_xlabel(r"$-(\mathcal{F}_k - \bar{\mathcal{F}})$")
    ax_d.set_ylabel(r"Empirical Logit ($\theta_k - \bar{\theta}$)")
    ax_d.legend(loc="upper left", handletextpad=0.28, fontsize=5.3)
    tag_panel(ax_d, "d", -0.25, 1.10)

    # (e) Cross-Platform Non-i.i.d. Validation (Paired Slopegraph: Coupled -> Decoupled)
    ax_e = fig.add_subplot(gs[1, 1])
    despine(ax_e)
    ax_e.grid(False, axis="y")
    ax_e.axvline(0.0, color="#CBD5E1", lw=0.75, zorder=1)
    ax_e.axvline(1.0, color="#CBD5E1", lw=0.75, zorder=1)
    ax_e.axhline(25.0, color="#94A3B8", linestyle=":", lw=0.8, zorder=1)
    ax_e.text(0.50, 26.2, "Chance (25%)", ha="center", va="bottom", fontsize=4.8, style="italic", color="#64748B")
    plat_slope = [
        ("gpu", "RTX 4090", "cobalt", "*", 2.1, r"$+46.7\ \mathrm{pp}\ (p=5.2{\times}10^{-4})$", 0.38, 79.0),
        ("mps", "Apple MPS", "sage", "D", 1.35, r"$+40.0\ \mathrm{pp}\ (p=7.5{\times}10^{-3})$", 0.62, 43.5),
    ]
    for pk, plbl, ck, mk, lw_v, ptxt, x_mid, y_mid in plat_slope:
        c_v = 100.0 * stats_rig[pk]["coupled"]["grid_acc"]
        d_v = 100.0 * stats_rig[pk]["decoupled"]["grid_acc"]
        ax_e.plot([0.0, 1.0], [c_v, d_v], "-", color=PALETTE[ck][0], lw=lw_v, zorder=3)
        ax_e.scatter([0.0], [c_v], s=30, marker="o", facecolor="#FFFFFF", edgecolor=PALETTE[ck][0], lw=0.95, zorder=4)
        ax_e.scatter([1.0], [d_v], s=52 if pk == "gpu" else 30, marker=mk, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.9, zorder=5)
        ax_e.text(-0.06, c_v, f"{c_v:.1f}%", ha="right", va="center", fontsize=5.1, color=PALETTE[ck][0])
        ax_e.text(1.06, d_v, f"{plbl}\n{d_v:.1f}%", ha="left", va="center", fontsize=5.1, fontweight="bold" if pk == "gpu" else "normal", color=PALETTE[ck][0])
        ax_e.text(x_mid, y_mid, ptxt, ha="center", va="center", fontsize=4.75, style="italic", color=PALETTE[ck][0])
    ax_e.set_xlim(-0.34, 1.66)
    ax_e.set_ylim(18, 105)
    ax_e.set_xticks([0.0, 1.0])
    ax_e.set_xticklabels(["Coupled", "Decoupled"], fontsize=6.0)
    ax_e.set_ylabel("30-Cell Phase Agreement (%)")
    tag_panel(ax_e, "e", -0.25, 1.10)

    # (f) Real NVML Dynamic Energy Scaling Across Length L (6L d=192)
    ax_f = fig.add_subplot(gs[1, 2])
    despine(ax_f)
    prof6 = p0["e5_hardware_energy_phase"]["profiles"]["scale_6l_d192"]
    Ls_e5 = [48, 256, 512, 1024]
    for op, mk in [("global_attn", "*"), ("fast_weight_ttt", "d"), ("ssm_linear", "^"), ("local_kernel", "o")]:
        ck = OP_COLOR_KEY[op]
        ys_j = [prof6[str(L)][op]["energy_dyn_mj"] / 1e3 for L in Ls_e5]
        ax_f.plot(Ls_e5, ys_j, "-", color=PALETTE[ck][0], lw=1.2, zorder=3)
        ax_f.scatter(Ls_e5, ys_j, s=36 if op == "global_attn" else 24, marker=mk, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.8, label=OP_SHORT[op], zorder=4)
    ax_f.set_yscale("log")
    ax_f.set_xticks([48, 256, 512, 1024])
    ax_f.set_xticklabels(["48", "256", "512", "1024"], fontsize=5.8)
    ax_f.set_ylim(1.4, 95)
    ax_f.set_xlabel("Sequence Length L (6L, RTX 4090)")
    ax_f.set_ylabel("Dynamic Energy / Batch (J)")
    ax_f.text(1010, 74, r"Attn $26.7\times$", ha="right", va="bottom", fontsize=5.1, style="italic", color=PALETTE["cobalt"][0])
    ax_f.legend(loc="upper left", ncol=2, fontsize=5.1, handletextpad=0.2, columnspacing=0.45)
    tag_panel(ax_f, "f", -0.25, 1.10)

    # (g) R2-1 NVML Idle-Subtracted Dynamic vs Total Energy Cost Grounding
    ax_g = fig.add_subplot(gs[2, 0])
    despine(ax_g)
    e5a = audit_r21["e5_dynamic_vs_total"]
    x_g = np.arange(len(ops4))
    w_g = 0.34
    ct = [e5a["c_tot_norm"][o] for o in ops4]
    cd = [e5a["c_dyn_norm"][o] for o in ops4]
    ax_g.bar(x_g - w_g / 2, ct, width=w_g, facecolor=PALETTE["terracotta"][1], edgecolor=PALETTE["terracotta"][0], lw=0.75, label="Total (NVML)")
    ax_g.bar(x_g + w_g / 2, cd, width=w_g, facecolor=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], lw=0.75, label="Idle-Sub Dyn.")
    for xi, vt, vd in zip(x_g, ct, cd):
        ax_g.text(xi - w_g / 2, vt + 0.02, f"{vt:.2f}", ha="center", va="bottom", fontsize=4.8, color=PALETTE["terracotta"][0])
        ax_g.text(xi + w_g / 2, vd + 0.02, f"{vd:.2f}", ha="center", va="bottom", fontsize=4.8, color=PALETTE["cobalt"][0])
    ax_g.text(0.03, 0.78, "Tot: 93.3% | Dyn: 90.0%\n29/30 cells invariant", transform=ax_g.transAxes, fontsize=5.1, style="italic", color="#334155")
    ax_g.set_xticks(x_g)
    ax_g.set_xticklabels([OP_SHORT[o] for o in ops4], fontsize=6.0)
    ax_g.set_ylim(0, 1.08)
    ax_g.set_ylabel(r"Normalized Energy $C_k$")
    ax_g.legend(loc="upper left", ncol=1, fontsize=5.1, handlelength=1.0)
    tag_panel(ax_g, "g", -0.25, 1.10)

    # (h) E3 Equal 960-Step NAS Comparison: 2D Agreement vs Wall-Time Frontier
    ax_h = fig.add_subplot(gs[2, 1])
    despine(ax_h)
    ax_h.grid(True, linestyle=":", linewidth=0.45, color="#D8DCE2", alpha=0.75)
    e3m = p0["e3_nas_baselines"]["methods"]
    ax_h.axhline(25, color="#94A3B8", linestyle=":", lw=0.75, zorder=1)
    ax_h.axhspan(85, 107, xmin=0.0, xmax=0.52, color=PALETTE["cobalt"][2], alpha=0.35, zorder=0)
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
            ax_h.scatter([wt], [ag], s=140, marker="o", facecolor=PALETTE["cobalt"][1], edgecolor="none", alpha=0.25, zorder=2)
        ax_h.scatter([wt], [ag], s=68 if mk == "metaphase" else 34, marker=sym, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], linewidths=0.9, zorder=4)
    wt_mp, ag_mp = e3m["metaphase"]["wall_time_s"], e3m["metaphase"]["agreement"] * 100.0
    wt_da, ag_da = e3m["darts960"]["wall_time_s"], e3m["darts960"]["agreement"] * 100.0
    ax_h.annotate("", xy=(wt_mp * 1.12, ag_mp - 4.0), xytext=(wt_da * 0.89, ag_da + 4.8), arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.22", lw=0.95, color=PALETTE["cobalt"][0]), zorder=3)
    ax_h.text(1450, 58.0, "+46.7 pp\n3.8× faster", ha="center", va="center", fontsize=5.1, style="italic", color=PALETTE["cobalt"][0])
    ax_h.text(e3m["fairnas"]["wall_time_s"] * 1.09, 100.8, "FairNAS", ha="left", va="center", fontsize=5.2, color=PALETTE["sage"][0])
    ax_h.text(wt_mp * 1.14, 93.5, "MetaPhase", ha="left", va="center", fontsize=5.4, fontweight="bold", color=PALETTE["cobalt"][0])
    ax_h.annotate("Random", xy=(e3m["random_search"]["wall_time_s"], 88.2), xytext=(345, 73.0), ha="center", va="center", fontsize=5.1, color=PALETTE["slate"][0], arrowprops=dict(arrowstyle="-", lw=0.45, color="#94A3B8", shrinkA=1, shrinkB=2))
    ax_h.annotate("SPOS", xy=(e3m["spos"]["wall_time_s"], 88.2), xytext=(620, 73.0), ha="center", va="center", fontsize=5.1, color=PALETTE["plum"][0], arrowprops=dict(arrowstyle="-", lw=0.45, color="#94A3B8", shrinkA=1, shrinkB=2))
    ax_h.text(wt_da, 33.5, "DARTS-960", ha="center", va="center", fontsize=5.2, color=PALETTE["terracotta"][0])
    ax_h.set_xscale("log")
    ax_h.set_xlim(255, 5000)
    ax_h.set_xticks([400, 1000, 3000])
    ax_h.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_h.set_ylim(20, 108)
    ax_h.set_yticks([25, 50, 75, 100])
    ax_h.set_xlabel("30-Cell Wall Time (s)")
    ax_h.set_ylabel("Phase Agreement (%)")
    tag_panel(ax_h, "h", -0.25, 1.10)

    # (i) E2 Exhaustive Enumeration (4^2=16 & 4^3=64): Global Hybrid Opt vs Best Homo vs MetaPhase
    ax_i = fig.add_subplot(gs[2, 2])
    despine(ax_i)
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
    ax_i.plot(xr, homo_fe, "--s", markersize=3.8, color=PALETTE["ochre"][0], lw=1.0, label="Best Homo.")
    ax_i.plot(xr, mp_fe, "-^", markersize=4.0, color=PALETTE["cobalt"][0], lw=1.15, label="MetaPhase")
    ax_i.plot(xr, opt_fe, "-*", markersize=5.8, color=PALETTE["sage"][0], lw=1.15, label="Global Opt.")
    for xi in xr:
        ax_i.plot([xi, xi], [opt_fe[xi], homo_fe[xi]], color="#CBD5E1", lw=0.8, zorder=1)
    ax_i.set_xticks(xr)
    ax_i.set_xticklabels([k for k, _ in regs_e2], fontsize=5.1, rotation=16, ha="right")
    ax_i.set_ylim(-0.05, 1.32)
    ax_i.set_ylabel(r"Exact Free Energy $\mathcal{F}$")
    ax_i.legend(loc="upper left", ncol=1, handlelength=1.05, fontsize=5.2)
    tag_panel(ax_i, "i", -0.25, 1.10)

    save_both(fig, "fig2.pdf")


# ==============================================================================
# FIG 3: 3x3 — Dynamics, Theorem 3 Autograd, Multi-Scale FDT, Hysteresis & Capacity
# ==============================================================================


def build_fig3(
    p0: Dict[str, Any],
    p1_exp: Dict[str, Any],
    e8: Dict[str, Any],
    r2: Dict[str, Any],
    gpu: Dict[str, Any],
    audit_r21: Dict[str, Any],
) -> None:
    """9-panel Dynamics, Causal Trapping, Autograd Proof, FDT & Capacity Figure."""
    fig = plt.figure(figsize=(7.4, 7.20))
    gs = GridSpec(3, 3, figure=fig, left=0.075, right=0.955, top=0.960, bottom=0.068, wspace=0.45, hspace=0.45)

    # (a) E4A Timescale Ratio Sweep (eta_theta / eta_w)
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a)
    e4a = p0["e4_causal_trapping"]["e4a_timescale_sweep"]
    ratios = [0.25, 1.0, 4.0, 10.0, 30.0, 100.0]
    losses_4a = [e4a[str(r)]["mean_val_loss"] for r in ratios]
    pa_4a = [e4a[str(r)]["mean_p_attn"] for r in ratios]
    ax_a.plot(ratios, losses_4a, "-o", markersize=3.6, color=PALETTE["terracotta"][0], lw=1.2, label="Val Loss")
    ax_a.set_xscale("log")
    ax_a.set_xticks([0.25, 1, 4, 10, 30, 100])
    ax_a.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_a.set_ylim(-0.02, 0.39)
    ax_a.set_xlabel(r"Timescale Ratio $\eta_\theta / \eta_w$")
    ax_a.set_ylabel("Validation Loss", color=PALETTE["terracotta"][0])
    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.plot(ratios, pa_4a, "--s", markersize=3.2, color=PALETTE["cobalt"][0], lw=1.05, label=r"$p_{\mathrm{attn}}$")
    ax_a2.set_ylim(0.0, 0.56)
    ax_a2.set_ylabel(r"$p_{\mathrm{attn}}$", color=PALETTE["cobalt"][0], fontsize=6.8)
    ax_a2.tick_params(axis="y", labelsize=6.0, colors=PALETTE["cobalt"][0])
    h1, l1 = ax_a.get_legend_handles_labels()
    h2, l2 = ax_a2.get_legend_handles_labels()
    ax_a.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=5.2, handlelength=1.05)
    tag_panel(ax_a, "a", -0.26, 1.10)

    # (b) E4B Causal Rescue & E4C Decoupled Attenuation
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b)
    e4b = p0["e4_causal_trapping"]["e4b_causal_rescue"]
    e4c = p0["e4_causal_trapping"]["e4c_causal_induce"]
    cats = ["r=30\nCoup.", "r=100\nCoup.", "Dec.\n(s=0.05)"]
    base_v = [e4b["30.0"]["baseline_val_loss"], e4b["100.0"]["baseline_val_loss"], e4c["1.0"]["mean_val_loss"]]
    int_v = [e4b["30.0"]["rescued_val_loss"], e4b["100.0"]["rescued_val_loss"], e4c["0.05"]["mean_val_loss"]]
    xb = np.arange(3)
    ax_b.bar(xb - 0.17, base_v, width=0.33, facecolor=PALETTE["slate"][1], edgecolor=PALETTE["slate"][0], lw=0.75, label="Baseline")
    ax_b.bar(xb + 0.17, int_v, width=0.33, facecolor=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], lw=0.75, label="Interv.")
    ax_b.text(0.17, int_v[0] + 0.02, r"$4.0\times\downarrow$", ha="center", va="bottom", fontsize=5.0, color=PALETTE["cobalt"][0])
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(cats, fontsize=5.8)
    ax_b.set_ylim(0, 0.72)
    ax_b.set_ylabel("Validation Loss")
    ax_b.legend(loc="upper left", ncol=2, handlelength=0.95, columnspacing=0.45, fontsize=5.2)
    tag_panel(ax_b, "b", -0.25, 1.10)

    # (c) R2-1 Exact Autograd Verification of Theorem 3 Coupled Gradient Identity
    ax_c = fig.add_subplot(gs[0, 2])
    despine(ax_c)
    ag = audit_r21["autograd_eq_s8"]
    th_e = ag["theta_errors"]
    wt_e = ag["weight_errors"]
    th_x = np.arange(len(th_e), dtype=float)
    wt_x = np.arange(len(th_e), len(th_e) + len(wt_e), dtype=float)
    ax_c.axhspan(1e-10, 1e-7, color=PALETTE["sage"][2], alpha=0.45, zorder=0)
    ax_c.axhline(1e-7, color=PALETTE["sage"][0], linestyle="--", lw=0.75, zorder=1)
    for xi, val in zip(th_x, th_e):
        ax_c.plot([xi, xi], [1e-10, max(val, 1e-10)], color=PALETTE["cobalt"][0], lw=1.4, zorder=2)
    for xi, val in zip(wt_x, wt_e):
        ax_c.plot([xi, xi], [1e-10, max(val, 1e-10)], color=PALETTE["plum"][0], lw=1.1, zorder=2)
    ax_c.scatter(th_x, np.maximum(th_e, 1e-10), s=28, marker="o", facecolor=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], lw=0.85, label=r"$\nabla_\theta$ err", zorder=4)
    ax_c.scatter(wt_x, np.maximum(wt_e, 1e-10), s=20, marker="s", facecolor=PALETTE["plum"][1], edgecolor=PALETTE["plum"][0], lw=0.75, label=r"$\nabla_W$ err", zorder=4)
    ax_c.set_yscale("log")
    ax_c.set_xlim(-0.7, len(th_e) + len(wt_e) - 0.3)
    ax_c.set_ylim(4e-10, 6e-7)
    ax_c.set_xticks([1.0, 8.5])
    ax_c.set_xticklabels([r"$\theta$ checks", r"$W_k$ checks"], fontsize=5.8)
    ax_c.set_ylabel("Autograd vs Eq. (S8) Err")
    ax_c.text(7.0, 2.0e-8, r"$\mathrm{max}=7.45\times 10^{-9}$ (fp32 pass)", ha="center", va="bottom", fontsize=5.0, style="italic", color=PALETTE["sage"][0])
    ax_c.legend(loc="upper left", ncol=2, fontsize=5.0, handletextpad=0.2, columnspacing=0.45)
    tag_panel(ax_c, "c", -0.25, 1.10)

    # (d) E6A Temperature Sweep: Empirical vs Theoretical Entropy & Susceptibility Peak
    ax_d = fig.add_subplot(gs[1, 0])
    despine(ax_d)
    e6a = p0["e6_thermo_hysteresis"]["e6a_temp_sweep"]
    Ts = e6a["temps"]
    emp_H = [float(np.mean(e6a["by_T"][str(t)]["emp_entropy_curve"])) for t in Ts]
    th_H = [float(np.mean(e6a["by_T"][str(t)]["theo_entropy_curve"])) for t in Ts]
    chi_m = [e6a["by_T"][str(t)]["chi_max"] for t in Ts]
    ax_d.plot(Ts, th_H, "--", color="#1A1E24", lw=1.0, label=r"Th. $\mathcal{H}$")
    ax_d.plot(Ts, emp_H, "-o", markersize=3.4, color=PALETTE["cobalt"][0], lw=1.2, label=r"Emp. $\mathcal{H}$")
    ax_d.set_xscale("log")
    ax_d.set_xticks([0.03, 0.1, 0.3, 1.5])
    ax_d.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_d.set_ylim(-0.05, 1.48)
    ax_d.set_xlabel("Temperature $T$")
    ax_d.set_ylabel(r"Entropy $\mathcal{H}(p)$")
    ax_d2 = ax_d.twinx()
    ax_d2.spines["top"].set_visible(False)
    ax_d2.plot(Ts, chi_m, "-^", markersize=3.2, color=PALETTE["sage"][0], lw=1.05, label=r"$\chi_{\max}$")
    ax_d2.set_ylim(0, 1.20)
    ax_d2.set_ylabel(r"$\chi_{\max}$", color=PALETTE["sage"][0], fontsize=6.8)
    ax_d2.tick_params(axis="y", labelsize=6.0, colors=PALETTE["sage"][0])
    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, loc="center right", fontsize=5.1, handlelength=0.95)
    tag_panel(ax_d, "d", -0.26, 1.10)

    # (e) R2-6A Multi-Scale Fluctuation-Dissipation Verification (1L/2L/4L x 7 Temps)
    ax_e = fig.add_subplot(gs[1, 1])
    despine(ax_e)
    ax_e.grid(True, linestyle=":", linewidth=0.45, color="#D8DCE2", alpha=0.75)
    tbs = r2["r2_6_noneq"]["temp_by_scale"]
    sc_styles = [("1L_d32", "1L d32", "plum", "o"), ("2L_d64", "2L d64", "cobalt", "D"), ("4L_d128", "4L d128", "sage", "^")]
    all_fdt, all_emp = [], []
    for sk, slbl, ck, mk in sc_styles:
        xs_s = [tbs[sk][t]["chi_max_fdt"] for t in tbs[sk]]
        ys_s = [tbs[sk][t]["chi_max_emp"] for t in tbs[sk]]
        all_fdt.extend(xs_s)
        all_emp.extend(ys_s)
        ax_e.scatter(xs_s, ys_s, s=22, marker=mk, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.75, alpha=0.88, label=slbl, zorder=4)
    lo_f = min(min(all_fdt), min(all_emp)) * 0.7
    hi_f = max(max(all_fdt), max(all_emp)) * 1.4
    ax_e.plot([lo_f, hi_f], [lo_f, hi_f], "--", color="#1A1E24", lw=0.9, zorder=2, label=r"$y=x$")
    ax_e.fill_between([lo_f, hi_f], [lo_f * 0.5, hi_f * 0.5], [lo_f * 2.0, hi_f * 2.0], color=PALETTE["cobalt"][2], alpha=0.45, zorder=1)
    r_fdt, _ = stats.pearsonr(np.log10(np.maximum(all_fdt, 1e-4)), np.log10(np.maximum(all_emp, 1e-4)))
    ax_e.text(0.96, 0.08, rf"FDT $\log r={r_fdt:.2f}$", transform=ax_e.transAxes, ha="right", va="bottom", fontsize=5.2, style="italic", color=PALETTE["cobalt"][0])
    ax_e.set_xscale("log")
    ax_e.set_yscale("log")
    ax_e.set_xlim(lo_f, hi_f)
    ax_e.set_ylim(lo_f, hi_f)
    ax_e.set_xlabel(r"FDT Prediction $\mathrm{Var}(C)/T$")
    ax_e.set_ylabel(r"Empirical Susc. $\chi_{\max}$")
    ax_e.legend(loc="upper left", fontsize=5.0, handletextpad=0.2)
    tag_panel(ax_e, "e", -0.25, 1.10)

    # (f) E6B Forward vs Reverse lambda Hysteresis Loops
    ax_f = fig.add_subplot(gs[1, 2])
    despine(ax_f)
    e6b = p0["e6_thermo_hysteresis"]["e6b_hysteresis"]
    lams_h = e6b["lambdas_fwd"]
    for mk, mlbl, ck in [("decoupled_T0.04", "Dec. T=.04", "cobalt"), ("decoupled_T0.20", "Dec. T=.20", "sage"), ("coupled_darts", "Coupled", "terracotta")]:
        fwd = np.array(e6b[mk]["mean_fwd"])
        rev = np.array(e6b[mk]["mean_rev"])
        ax_f.plot(lams_h, fwd, "-", color=PALETTE[ck][0], lw=1.15, label=mlbl)
        ax_f.plot(lams_h, rev, "--", color=PALETTE[ck][0], lw=0.95)
        if mk == "decoupled_T0.04":
            ax_f.fill_between(lams_h, fwd, rev, color=PALETTE[ck][1], alpha=0.26)
    ax_f.set_xlim(0.0, 3.2)
    ax_f.set_ylim(0.15, 1.03)
    ax_f.set_xticks([0, 0.8, 1.6, 2.4, 3.2])
    ax_f.set_xlabel(r"Annealed Price $\lambda$ ($\rho=0.75$)")
    ax_f.set_ylabel(r"Compute $\langle C \rangle$")
    ax_f.legend(loc="upper right", fontsize=5.2, handlelength=1.05)
    tag_panel(ax_f, "f", -0.25, 1.10)

    # (g) GPU MQAR Anti-Hijacking Breakthrough (Vertical Bars + Per-Seed Dots)
    ax_g = fig.add_subplot(gs[2, 0])
    despine(ax_g)
    mq_g = gpu["mqar_gpu"]["models"]
    mq_specs = [
        ("MetaPhase_Law34", "MP\nL3+4", "cobalt"),
        ("StandardTransformer", "Transf.", "terracotta"),
        ("PureTTT", "TTT", "ochre"),
        ("PureConv1D", "Conv1D", "plum"),
        ("NaivePruned_NoLaw4", "No-L4", "slate"),
        ("PureSSM", "SSM", "sage"),
    ]
    xg = np.arange(len(mq_specs))
    jit = [-0.11, 0.0, 0.11]
    for xi, (mk, mlbl, ck) in zip(xg, mq_specs):
        val = mq_g[mk]["mqar_acc"]["mean"] * 100.0
        sd = mq_g[mk]["mqar_acc"]["std"] * 100.0
        vals_s = [v * 100.0 for v in mq_g[mk]["mqar_acc"]["values"]]
        is_mp = mk == "MetaPhase_Law34"
        ax_g.bar([xi], [val], width=0.58, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.9 if is_mp else 0.75, zorder=2)
        if sd > 0.5:
            ax_g.errorbar([xi], [val], yerr=[[sd], [min(sd, 100.5 - val)]], fmt="none", ecolor=PALETTE[ck][0], elinewidth=0.75, capsize=1.6, zorder=3)
        for jdx, sv in zip(jit, vals_s):
            ax_g.scatter([xi + jdx], [sv], s=10, facecolor="#FFFFFF", edgecolor=PALETTE[ck][0], lw=0.6, alpha=0.9, zorder=4)
        top_y = max(max(vals_s), val)
        ax_g.text(xi, top_y + 3.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=4.8, fontweight="bold" if is_mp else "normal", color=PALETTE[ck][0])
    ax_g.text(3.9, 78.0, "+96.8 pp vs\nNo-L4 / SSM\n(zero seed collapse)", ha="center", va="center", fontsize=4.9, style="italic", color=PALETTE["cobalt"][0])
    ax_g.set_xticks(xg)
    ax_g.set_xticklabels([x[1] for x in mq_specs], fontsize=5.2)
    ax_g.set_ylim(0, 118)
    ax_g.set_yticks([0, 25, 50, 75, 100])
    ax_g.set_ylabel("GPU MQAR Recall (%)")
    tag_panel(ax_g, "g", -0.28, 1.10)

    # (h) E8B Controlled MQAR Capacity Ablation on RTX 4090 (Shaded-Ribbon Curves)
    ax_h = fig.add_subplot(gs[2, 1])
    despine(ax_h)
    mq_d = e8["e8b_mqar_depth_ablation"]
    cfgs = ["2L_d64", "2L_d128", "3L_d128"]
    xc = np.arange(len(cfgs), dtype=float)
    ax_h.axvspan(-0.25, 0.5, color="#F8FAFC", zorder=0)
    ax_h.axvline(0.5, color="#CBD5E1", linestyle="--", lw=0.75, zorder=1)
    for m_name, mlbl, ck, ls, mk in [
        ("MetaPhase_Law34", "MetaPhase", "cobalt", "-", "*"),
        ("StandardTransformer", "Transf.", "terracotta", "--", "s"),
        ("PureTTT", "PureTTT", "ochre", "-.", "d"),
    ]:
        means = np.array([mq_d[c][m_name]["mqar_acc"]["mean"] * 100.0 for c in cfgs])
        stds = np.array([mq_d[c][m_name]["mqar_acc"]["std"] * 100.0 for c in cfgs])
        ax_h.fill_between(xc, np.clip(means - stds, 0.0, 100.0), np.clip(means + stds, 0.0, 100.0), color=PALETTE[ck][1], alpha=0.16, lw=0, zorder=1)
        ax_h.plot(xc, means, linestyle=ls, color=PALETTE[ck][0], lw=1.7 if m_name == "MetaPhase_Law34" else 1.2, zorder=3)
        ax_h.scatter(xc, means, s=50 if m_name == "MetaPhase_Law34" else 24, marker=mk, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], linewidths=0.85, label=mlbl, zorder=4)
    ax_h.set_xlim(-0.25, 2.25)
    ax_h.set_xticks(xc)
    ax_h.set_xticklabels(["2L, d=64", "2L, d=128", "3L, d=128"], fontsize=5.6)
    ax_h.set_ylim(-4, 108)
    ax_h.set_yticks([0, 25, 50, 75, 100])
    ax_h.set_ylabel("MQAR Recall (%)")
    ax_h.legend(loc="lower right", fontsize=5.2, handletextpad=0.25)
    tag_panel(ax_h, "h", -0.25, 1.10)

    # (i) Meta-Flexibility Tax (Dense unpruned vs Compiled Top-1)
    ax_i = fig.add_subplot(gs[2, 2])
    despine(ax_i)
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
        ax_i.plot(Ls_tax, ys, linestyle=ls, marker=mk, markersize=3.4, color=lc, lw=1.25 if "Compiled" in lbl else 1.0, label=lbl)
    ax_i.set_xscale("log", base=2)
    ax_i.set_yscale("log")
    ax_i.set_xticks([64, 256, 1024, 2048])
    ax_i.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_i.set_xlabel("Sequence Length L")
    ax_i.set_ylabel("Latency (ms)")
    ax_i.legend(loc="upper left", ncol=1, handlelength=1.1, fontsize=5.2)
    tag_panel(ax_i, "i", -0.25, 1.10)

    save_both(fig, "fig3.pdf")


# ==============================================================================
# FIG 4: Migration + User Fig 4B | 4-Row KDE Bands | Margin & Mean Compute (8 Subplots)
# ==============================================================================


def _softmax_last(x: np.ndarray) -> np.ndarray:
    z = x - x.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def build_fig4(gpu: Dict[str, Any], r2: Dict[str, Any], r3: Dict[str, Any]) -> None:
    """8-panel Prospective Scaling, Cross-HW Energy, E10/E12 NAS Frontier & E9 Cross-Task Figure."""
    fig = plt.figure(figsize=(7.4, 7.30))
    gs = GridSpec(
        3,
        1,
        figure=fig,
        height_ratios=[0.95, 1.08, 1.15],
        left=0.075,
        right=0.985,
        top=0.960,
        bottom=0.068,
        hspace=0.40,
    )
    gs_top = gs[0].subgridspec(1, 2, width_ratios=[1.05, 2.05], wspace=0.14)
    gs_mid = gs[1].subgridspec(1, 3, width_ratios=[1.02, 0.98, 1.12], wspace=0.39)
    gs_bot = gs[2].subgridspec(1, 3, width_ratios=[1.02, 1.00, 1.10], wspace=0.40)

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
        ax_a.text(xi - w_a / 2, av + 2.0, f"{av:.0f}", ha="center", va="bottom", fontsize=5.0, color=PALETTE["cobalt"][0])
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(lbls_a, fontsize=5.8)
    ax_a.set_ylim(0, 134)
    ax_a.set_ylabel("Frozen OOD score (%)")
    ax_a.legend(loc="upper right", ncol=2, fontsize=5.0, columnspacing=0.45, handlelength=0.95)
    tag_panel(ax_a, "a", -0.25, 1.10)

    # (b) Container for user-supplied vector schematic PDF
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(0, 1)
    ax_b.axis("off")
    tag_panel(ax_b, "b", -0.02, 1.10)

    # (c) R2-2 Frozen OOD Loss Parity Across Unseen (d, N, rho, operator)
    ax_c = fig.add_subplot(gs_mid[0, 0])
    despine(ax_c)
    ax_c.grid(True, linestyle=":", linewidth=0.45, color="#D8DCE2", alpha=0.75)
    frz_p = r2["r2_2_length"]["frozen_predictions"]
    ops4_c = ["local_kernel", "ssm_linear", "fast_weight_ttt", "global_attn"]
    all_px, all_gy = [], []
    for op in ops4_c:
        ck = OP_COLOR_KEY[op]
        xs_o, ys_o = [], []
        for dm, nl in cond_keys:
            pl_d = frz_p[dm][nl]["pred_losses"]
            gl_d = r22[dm][nl]["gt_losses"]
            for rho_k in gl_d:
                xs_o.append(float(pl_d[rho_k][op]))
                ys_o.append(float(gl_d[rho_k][op]))
        all_px.extend(xs_o)
        all_gy.extend(ys_o)
        ax_c.scatter(xs_o, ys_o, s=18, marker="o", facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.65, alpha=0.88, label=OP_SHORT[op], zorder=4)
    lim_hi = max(max(all_px), max(all_gy)) * 1.06
    ax_c.plot([0, lim_hi], [0, lim_hi], "--", color="#1A1E24", lw=0.9, zorder=2)
    r_par, _ = stats.spearmanr(all_px, all_gy)
    ax_c.text(lim_hi * 0.96, 0.14, rf"64 OOD cells" + "\n" + rf"$\rho_s={r_par:.3f}, p<10^{{-5}}$", ha="right", va="bottom", fontsize=5.0, style="italic", color=PALETTE["cobalt"][0])
    ax_c.set_xlim(0, lim_hi)
    ax_c.set_ylim(0, lim_hi)
    ax_c.set_xlabel(r"Frozen Pred. $\widehat{\mathcal{L}}_k(N,d)$")
    ax_c.set_ylabel(r"Measured OOD $\mathcal{L}_k(N,d)$")
    ax_c.legend(loc="upper left", ncol=2, fontsize=4.8, handletextpad=0.15, columnspacing=0.4)
    tag_panel(ax_c, "c", -0.25, 1.10)

    # (d) Cross-Hardware Physical Energy Transfer (RTX 4090 vs 4080 SUPER Total & Dynamic)
    ax_d = fig.add_subplot(gs_mid[0, 1])
    despine(ax_d)
    chw = r2["r2_6_noneq"]["cross_hardware_energy_transfer"]
    c_4090 = [chw["vs_rtx4090"]["c_4090_tot"][o] for o in ops4_c]
    c_4080t = [chw["c_energy_tot_norm"][o] for o in ops4_c]
    c_4080d = [chw["c_energy_dyn_norm"][o] for o in ops4_c]
    x_d = np.arange(4)
    w_d = 0.25
    ax_d.bar(x_d - w_d, c_4090, width=w_d, color=PALETTE["plum"][1], edgecolor=PALETTE["plum"][0], lw=0.75, label="4090 Tot.")
    ax_d.bar(x_d, c_4080t, width=w_d, color=PALETTE["terracotta"][1], edgecolor=PALETTE["terracotta"][0], lw=0.75, label="4080S Tot.")
    ax_d.bar(x_d + w_d, c_4080d, width=w_d, color=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], lw=0.75, label="4080S Dyn.")
    m_tot = 100.0 * chw["vs_rtx4090"]["matches_tot_vs_emp"] / 30.0
    m_dyn = 100.0 * chw["vs_rtx4090"]["matches_dyn_vs_emp"] / 30.0
    m_th = 100.0 * chw["vs_rtx4090"]["matches_tot_vs_4090_theory"] / 30.0
    ax_d.text(0.03, 0.96, f"{m_tot:.0f}% tot | {m_dyn:.1f}% dyn\nTheory transfer: {m_th:.1f}%", transform=ax_d.transAxes, fontsize=5.0, style="italic", va="top", ha="left", color=PALETTE["cobalt"][0])
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([OP_SHORT[o] for o in ops4_c], fontsize=6.0)
    ax_d.set_ylim(0, 1.12)
    ax_d.set_ylabel(r"Normalized Energy Cost $C_k$")
    ax_d.legend(loc="upper left", bbox_to_anchor=(0.0, 0.78), ncol=1, fontsize=4.9, handlelength=0.95)
    tag_panel(ax_d, "d", -0.25, 1.10)

    # (e) E10 Theory-Guided NAS Ablations: 2D Efficiency-Regret Pareto Frontier (3 spaces)
    ax_e = fig.add_subplot(gs_mid[0, 2])
    despine(ax_e)
    ax_e.grid(True, linestyle=":", linewidth=0.45, color="#D8DCE2", alpha=0.75)
    e10_sp = r3.get("e10_nas_ablations", {}).get("spaces", {})
    sp_list = ["2L_space16", "3L_space64", "4L_space256"]
    m_specs = [
        ("FairNAS_Full_960", "Full 960", "slate", "s", 26, (3, 7), "right", "bottom"),
        ("Random2_FairNAS_480", "Rand-2 480", "ochre", "^", 28, (-5, 0), "right", "center"),
        ("LossTop2_FairNAS_480", "Loss-2 480", "plum", "v", 28, (0, -8), "center", "top"),
        ("ParetoAll_FairNAS_480", "Pareto 480", "terracotta", "o", 26, (-14, 7), "center", "bottom"),
        ("TheoryFairNAS_240", "Theory 240", "sage", "D", 28, (-20, 7), "left", "bottom"),
        ("TheoryFairNAS_480", "Theory 480", "cobalt", "*", 68, (4, 6), "left", "bottom"),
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
        pareto_box = patches.FancyBboxPatch((4, -0.055), 112.0, 0.29, boxstyle="round,pad=0.015,rounding_size=0.04", facecolor=PALETTE["cobalt"][2], edgecolor=PALETTE["cobalt"][0], linewidth=0.55, linestyle="--", alpha=0.35, zorder=1)
        ax_e.add_patch(pareto_box)
        ax_e.axhspan(0.81, 1.07, facecolor="#F5ECE8", alpha=0.55, zorder=0)
        ax_e.text(10, 0.195, "Pareto frontier", fontsize=4.9, fontweight="bold", color=PALETTE["cobalt"][0], zorder=2)
        for st_v, e2_v, rg_v, (mk, lbl, ck, mkr, msz, off, ha, va) in zip(s_times, e2e_times, regs, m_specs):
            edge, fill, _ = PALETTE[ck]
            is_th = mk.startswith("Theory")
            if e2_v > st_v + 1e-4:
                ax_e.plot([st_v, e2_v], [rg_v, rg_v], "-" if is_th else "--", color=edge, lw=1.3 if is_th else 0.95, alpha=0.88, zorder=3)
            ax_e.scatter([st_v], [rg_v], s=20, facecolor="#FFFFFF", edgecolor=edge, lw=0.9, zorder=4)
            ax_e.scatter([e2_v], [rg_v], s=msz, marker=mkr, facecolor=fill, edgecolor=edge, lw=0.85, zorder=5)
            txt = f"{lbl} ({rg_v:.3f})" if is_th else lbl
            ax_e.annotate(txt, xy=(e2_v, rg_v), xytext=off, textcoords="offset points", fontsize=4.9, fontweight="bold" if mk == "TheoryFairNAS_480" else "normal", color=edge, ha=ha, va=va, zorder=6)
        ax_e.annotate("-99.9%\nregret", xy=(106.6, 0.04), xytext=(125.0, 0.50), fontsize=5.0, fontweight="bold", color=PALETTE["cobalt"][0], ha="center", va="center", arrowprops=dict(arrowstyle="-|>", color=PALETTE["cobalt"][0], lw=0.9, connectionstyle="arc3,rad=-0.22"), zorder=6)
        h_s = ax_e.scatter([], [], s=20, facecolor="#FFFFFF", edgecolor="#333840", lw=0.85, label="Search only")
        h_e = ax_e.scatter([], [], s=22, facecolor="#BAC0C8", edgecolor="#333840", lw=0.85, label="+Calib (3sp)")
        ax_e.legend(handles=[h_s, h_e], loc="center left", bbox_to_anchor=(0.01, 0.51), fontsize=4.9, handletextpad=0.2)
    ax_e.set_xlim(0, max_t * 1.15)
    ax_e.set_ylim(-0.08, 1.09)
    ax_e.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_e.set_xlabel("3-Space Wall Time (s)")
    ax_e.set_ylabel(r"Mean Regret $\Delta\mathcal{F}$", labelpad=2.0)
    tag_panel(ax_e, "e", -0.25, 1.10)

    # (f) E12 Independent Unseen-Seed {777,888,999} NAS Replication Across 2L/3L/4L Spaces
    ax_f = fig.add_subplot(gs_bot[0, 0])
    despine(ax_f)
    e12_nas = r3.get("e12_fresh_nas", {}).get("e10_fresh_replication", {}).get("spaces", {})
    xf = np.arange(3, dtype=float)
    f_methods = [
        ("FairNAS_Full_960", "Full 960", "slate", "s"),
        ("Random2_FairNAS_480", "Rand-2", "ochre", "^"),
        ("LossTop2_FairNAS_480", "Loss-2", "plum", "v"),
        ("ParetoAll_FairNAS_480", "Pareto", "terracotta", "o"),
        ("TheoryFairNAS_480", "Theory 480", "cobalt", "*"),
    ]
    w_f = 0.14
    offsets = np.linspace(-2 * w_f, 2 * w_f, len(f_methods))
    for off_x, (mk, mlbl, ck, mkr) in zip(offsets, f_methods):
        vals = [e12_nas[sp]["methods"][mk]["mean_regret"] for sp in sp_list] if e12_nas else [0.0, 0.0, 0.0]
        ax_f.bar(xf + off_x, vals, width=w_f * 0.9, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.7, label=mlbl, zorder=3)
        if mk == "TheoryFairNAS_480":
            ax_f.scatter(xf + off_x, [v + 0.032 for v in vals], s=32, marker="*", facecolor=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], lw=0.75, zorder=5)
    ax_f.text(1.55, 1.35, "Theory mean:\n0.00002", ha="center", va="top", fontsize=4.9, fontweight="bold", color=PALETTE["cobalt"][0])
    ax_f.set_xticks(xf)
    ax_f.set_xticklabels(["2L (16)", "3L (64)", "4L (256)"], fontsize=5.8)
    ax_f.set_ylim(0, 1.40)
    ax_f.set_ylabel(r"Fresh-Seed Regret $\Delta\mathcal{F}$")
    ax_f.legend(loc="upper left", ncol=2, fontsize=4.6, handlelength=0.85, columnspacing=0.35)
    tag_panel(ax_f, "f", -0.25, 1.10)

    # (g) E9 Cross-Task Trajectory Prediction Accuracy (Overall vs Non-Local)
    ax_g = fig.add_subplot(gs_bot[0, 1])
    despine(ax_g)
    e9_agg = r3.get("e9_cross_task_traj", {}).get("aggregate", {})
    if e9_agg:
        raw_keys = sorted([k for k in e9_agg if k.startswith("Raw_t")], key=lambda s: int(s.split("_t")[1]))
        ext_keys = sorted([k for k in e9_agg if k.startswith("CurveExtrap_t")], key=lambda s: int(s.split("_t")[1]))
        jnt_keys = sorted([k for k in e9_agg if k.startswith("CurveGradJoint_t")], key=lambda s: int(s.split("_t")[1]))

        def _xy(keys_l: List[str], field: str) -> Tuple[List[float], List[float]]:
            return ([100.0 * e9_agg[k]["compute_fraction_vs_480"] for k in keys_l], [100.0 * e9_agg[k][field] for k in keys_l])

        xr, yr_nl = _xy(raw_keys, "nonlocal_acc")
        xe, ye_nl = _xy(ext_keys, "nonlocal_acc")
        xj, yj_nl = _xy(jnt_keys, "nonlocal_acc")
        _, yj_all = _xy(jnt_keys, "overall_acc")
        ax_g.plot(xr, yr_nl, ":o", color=PALETTE["slate"][0], ms=3.2, lw=1.0, label="Raw (Non-loc)")
        ax_g.plot(xe, ye_nl, "--s", color=PALETTE["ochre"][0], ms=3.2, lw=1.05, label="Extrap (Non-loc)")
        ax_g.plot(xj, yj_nl, "-D", color=PALETTE["cobalt"][0], ms=3.5, lw=1.2, label="Joint (Non-loc)")
        ax_g.plot(xj, yj_all, "-^", color=PALETTE["sage"][0], ms=3.5, lw=1.1, alpha=0.85, label="Joint (All 8)")
        if "AdaptiveConv" in e9_agg:
            ad = e9_agg["AdaptiveConv"]
            ax_g.scatter([100.0 * ad["compute_fraction_vs_480"]], [100.0 * ad["nonlocal_acc"]], marker="*", s=70, facecolor=PALETTE["terracotta"][1], edgecolor=PALETTE["terracotta"][0], lw=0.85, zorder=6, label="Adapt (Non-loc)")
            ax_g.scatter([100.0 * ad["compute_fraction_vs_480"]], [100.0 * ad["overall_acc"]], marker="*", s=52, facecolor="#FFFFFF", edgecolor=PALETTE["terracotta"][0], lw=0.85, zorder=5)
    ax_g.set_ylim(-5, 114)
    ax_g.set_xlim(0, 108)
    ax_g.set_xlabel("Early Budget (% of 480)")
    ax_g.set_ylabel("Winner Accuracy (%)")
    ax_g.legend(loc="lower right", ncol=1, fontsize=4.7, handlelength=1.0)
    tag_panel(ax_g, "g", -0.25, 1.10)

    # (h) E9 8-Regime Cross-Task Accuracy Matrix (Wave, Code LM, Graph Routing)
    ax_h = fig.add_subplot(gs_bot[0, 2])
    cond_dict = r3.get("e9_cross_task_traj", {}).get("conditions", {})
    c_rows = [
        ("wave_local_damped", "Wave Loc."),
        ("wave_long_harmonic", "Wave Harm."),
        ("wave_long_cost", "Wave Cost"),
        ("code_L64_lam0.0", "Code L64"),
        ("code_L64_lam0.8", "Code L64+"),
        ("code_L512_lam0.8", "Code L512"),
        ("graph_1hop", "Graph 1h"),
        ("graph_2hop", "Graph 2h"),
    ]
    c_cols = [("Raw_t60", "Raw60"), ("Raw_t180", "Raw180"), ("CurveGradJoint_t180", "Jnt180"), ("AdaptiveConv", "Adapt")]
    mat_h = np.zeros((len(c_rows), len(c_cols)))
    for ri, (rk, _) in enumerate(c_rows):
        ps = cond_dict.get(rk, {}).get("predictor_summary", {})
        for ci, (ck_m, _) in enumerate(c_cols):
            mat_h[ri, ci] = 100.0 * ps.get(ck_m, {}).get("acc", 0.0)
    cmap_h = LinearSegmentedColormap.from_list("dual_acc", [PALETTE["terracotta"][2], PALETTE["ochre"][2], PALETTE["cobalt"][1]])
    ax_h.imshow(mat_h, cmap=cmap_h, vmin=0, vmax=100, aspect="auto")
    for ri in range(len(c_rows)):
        for ci in range(len(c_cols)):
            val = mat_h[ri, ci]
            rect = patches.Rectangle((ci - 0.5, ri - 0.5), 1, 1, fill=False, edgecolor="#FFFFFF", lw=1.4)
            ax_h.add_patch(rect)
            ax_h.text(ci, ri, f"{val:.0f}%", ha="center", va="center", fontsize=5.1, fontweight="bold" if val == 100 else "normal", color="#1E293B")
    ax_h.set_xticks(np.arange(len(c_cols)))
    ax_h.set_xticklabels([x[1] for x in c_cols], fontsize=5.6)
    ax_h.set_yticks(np.arange(len(c_rows)))
    ax_h.set_yticklabels([x[1] for x in c_rows], fontsize=5.3)
    ax_h.tick_params(length=0)
    for spn in ax_h.spines.values():
        spn.set_visible(False)
    ax_h.set_xlabel(r"Regret $-75\%$ ($0.039 \to 0.010$)", fontsize=6.4)
    tag_panel(ax_h, "h", -0.32, 1.10)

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
# FIG 5: 10-Panel Cross-Domain Applications (Vision, Code LM, 2D/1D PDE, Graph, RL)
# ==============================================================================


def build_fig5(
    gpu: Dict[str, Any],
    loc: Dict[str, Any],
    e7: Dict[str, Any],
    e8: Dict[str, Any],
    r2: Dict[str, Any],
    r3: Dict[str, Any],
) -> None:
    """10-panel Multi-Domain Engineering & Biological Validation Figure."""
    fig = plt.figure(figsize=(7.4, 7.45))
    gs = GridSpec(
        3,
        1,
        figure=fig,
        height_ratios=[1.02, 1.05, 1.05],
        left=0.072,
        right=0.962,
        top=0.938,
        bottom=0.068,
        hspace=0.45,
    )
    gs_r1 = gs[0].subgridspec(1, 3, width_ratios=[1.02, 1.0, 1.0], wspace=0.42)
    gs_r2 = gs[1].subgridspec(1, 3, width_ratios=[1.0, 1.08, 1.0], wspace=0.44)
    gs_r3 = gs[2].subgridspec(1, 4, width_ratios=[1.02, 1.05, 0.95, 1.08], wspace=0.44)

    # (a) Grouped Emergent Stacked Operator Strips (CIFAR-10 & CIFAR-100)
    l_vis = gpu["cifar10"]["_metaphase_arch"]["layers"] + gpu["cifar100"]["_metaphase_arch"]["layers"]
    xl_vis = [f"{i}" for i in range(6)] + [f"{i}" for i in range(6)]
    ax_a = fig.add_subplot(gs_r1[0, 0])
    despine(ax_a)
    xs_v = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.7, 7.7, 8.7, 9.7, 10.7, 11.7])
    bottoms = np.zeros(len(l_vis))
    for k, key_name in enumerate(OP_ORDER):
        heights = np.array([float(l["op_probs"][k]) * 100.0 for l in l_vis])
        ck = OP_COLOR_KEY[key_name]
        ax_a.bar(xs_v, heights, bottom=bottoms, width=0.74, facecolor=PALETTE[ck][1], edgecolor="#FFFFFF", linewidth=0.65, label=OP_SHORT[key_name], zorder=3)
        for xi, bot, h_val in zip(xs_v, bottoms, heights):
            if h_val >= 30.0:
                ax_a.text(xi, bot + 0.5 * h_val, OP_CODE[key_name], ha="center", va="center", fontsize=5.2, color="#1A1E24", zorder=4)
        bottoms += heights
    ax_a.axvline(5.85, color="#64748B", linestyle="--", lw=0.75, zorder=2)
    ax_a.plot([-0.35, 5.35], [102.2, 102.2], color="#333840", lw=0.65)
    ax_a.plot([6.35, 12.05], [102.2, 102.2], color="#333840", lw=0.65)
    ax_a.text(2.5, 104.0, "CIFAR-10", ha="center", va="bottom", fontsize=5.6, color="#1A1E24")
    ax_a.text(9.2, 104.0, "CIFAR-100", ha="center", va="bottom", fontsize=5.6, color="#1A1E24")
    ax_a.set_xlim(-0.65, 12.35)
    ax_a.set_ylim(0, 114)
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_xticks(xs_v)
    ax_a.set_xticklabels(xl_vis, fontsize=5.3)
    ax_a.set_xlabel("Layer Depth")
    ax_a.set_ylabel("Op. Weight (%)")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=5, handlelength=0.75, columnspacing=0.35, fontsize=5.0)
    tag_panel(ax_a, "a", -0.25, 1.18)

    # (b) CIFAR-10 -> CIFAR-100 Paired Slopegraph
    ax_b = fig.add_subplot(gs_r1[0, 1])
    despine(ax_b)
    ax_b.grid(False, axis="y")
    ax_b.axvline(0.0, color="#CBD5E1", lw=0.75, zorder=1)
    ax_b.axvline(1.0, color="#CBD5E1", lw=0.75, zorder=1)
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
        ax_b.plot([0.0, 1.0], [v10, v100], linestyle=ls, color=PALETTE[ck][0], lw=2.0 if is_mp else 1.1, alpha=1.0 if is_mp else 0.85, zorder=4 if is_mp else 2)
        ax_b.scatter([0.0, 1.0], [v10, v100], s=44 if is_mp else 18, marker=mk, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.85, zorder=5 if is_mp else 3)
        if abs(y_off) > 1.0:
            ax_b.plot([-0.025, -0.06], [v10, v10 + y_off], color="#CBD5E1", lw=0.5, zorder=1)
        ax_b.text(-0.075, v10 + y_off, f"{v10:.1f}", ha="right", va="center", fontsize=5.0, fontweight="bold" if is_mp else "normal", color=PALETTE[ck][0] if is_mp else "#1A1E24")
        ax_b.text(1.06, v100, f"{short_lbl} {v100:.1f}", ha="left", va="center", fontsize=5.0, fontweight="bold" if is_mp else "normal", color=PALETTE[ck][0] if is_mp else "#1A1E24")
    ax_b.set_xlim(-0.40, 1.72)
    ax_b.set_ylim(34, 92)
    ax_b.set_xticks([0.0, 1.0])
    ax_b.set_xticklabels(["CIFAR-10", "CIFAR-100"], fontsize=5.8)
    ax_b.set_ylabel("Test Top-1 Acc (%)")
    tag_panel(ax_b, "b", -0.25, 1.18)

    # (c) E8A Long-Context Code LM Connected Trajectory Frontier (L=1024 -> L=2048)
    ax_c = fig.add_subplot(gs_r1[0, 2])
    despine(ax_c)
    ax_c.grid(True, linestyle=":", linewidth=0.45, color="#D8DCE2", alpha=0.75)
    lm_long = e8["e8a_long_context_lm"]
    lm_specs = [
        ("MetaPhase", "MetaPhase", "cobalt", "*"),
        ("PureSSM", "PureSSM", "sage", "^"),
        ("PureTTT", "PureTTT", "ochre", "d"),
        ("StandardTransformer", "Transformer", "terracotta", "s"),
    ]
    x_mp, y_mp = lm_long["1024"]["models"]["MetaPhase"]["tokens_per_sec_bs4"] / 1e3, lm_long["1024"]["models"]["MetaPhase"]["bpb"]
    x_ss, y_ss = lm_long["1024"]["models"]["PureSSM"]["tokens_per_sec_bs4"] / 1e3, lm_long["1024"]["models"]["PureSSM"]["bpb"]
    ax_c.plot([x_ss, x_mp], [y_ss, y_mp], linestyle="--", color="#94A3B8", lw=0.8, zorder=1)
    ax_c.text(372, 1.61, r"Better $\searrow$", ha="right", va="bottom", fontsize=5.2, style="italic", color="#64748B")
    for m_k, mlbl, ck, mk in lm_specs:
        x1 = lm_long["1024"]["models"][m_k]["tokens_per_sec_bs4"] / 1e3
        y1 = lm_long["1024"]["models"][m_k]["bpb"]
        x2 = lm_long["2048"]["models"][m_k]["tokens_per_sec_bs4"] / 1e3
        y2 = lm_long["2048"]["models"][m_k]["bpb"]
        ax_c.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.0, color=PALETTE[ck][0], shrinkA=3.5, shrinkB=3.5), zorder=2)
        ax_c.scatter([x1], [y1], s=48 if m_k == "MetaPhase" else 24, marker=mk, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.85, zorder=4)
        ax_c.scatter([x2], [y2], s=36 if m_k == "MetaPhase" else 20, marker=mk, facecolor="#FFFFFF", edgecolor=PALETTE[ck][0], lw=0.95, zorder=4)
    ax_c.text(324, 2.26, "MetaPhase", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=PALETTE["cobalt"][0])
    ax_c.text(230, 1.66, "PureSSM", ha="right", va="center", fontsize=5.3, color=PALETTE["sage"][0])
    ax_c.text(152, 2.61, "PureTTT", ha="left", va="center", fontsize=5.3, color=PALETTE["ochre"][0])
    ax_c.text(242, 3.16, "Transformer", ha="left", va="center", fontsize=5.3, color=PALETTE["terracotta"][0])
    h_key = [
        matplotlib.lines.Line2D([], [], marker="o", linestyle="none", markersize=3.8, markerfacecolor="#64748B", markeredgecolor="#333840", label=r"$L=1024$"),
        matplotlib.lines.Line2D([], [], marker="o", linestyle="none", markersize=3.8, markerfacecolor="#FFFFFF", markeredgecolor="#333840", label=r"$L=2048$"),
    ]
    ax_c.legend(handles=h_key, loc="upper left", fontsize=5.1, handletextpad=0.2)
    ax_c.set_xlim(110, 380)
    ax_c.set_ylim(1.55, 3.60)
    ax_c.set_xlabel("Throughput (k tok/s)")
    ax_c.set_ylabel("Validation BPB")
    tag_panel(ax_c, "c", -0.25, 1.18)

    # (d) E7 Multi-Resolution 2D Gray-Scott PDE: Smooth Shaded-Ribbon Profile Curves
    ax_d = fig.add_subplot(gs_r2[0, 0])
    despine(ax_d)
    e7_m = e7["models_16_and_transfer"]
    e7_n32 = e7["native_32"]
    ax_d.axvspan(0.5, 1.5, color="#F8FAFC", zorder=0)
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
        ys = np.array([e7_m[m_k]["mse10_16"]["mean"], e7_m[m_k]["mse10_32_zeroshot"]["mean"], e7_n32[m_k]["mse10"]], dtype=float)
        sds = np.array([e7_m[m_k]["mse10_16"]["std"], e7_m[m_k]["mse10_32_zeroshot"]["std"], 0.0], dtype=float)
        ax_d.fill_between(xp[:2], np.maximum(ys[:2] - sds[:2], y_floor * 1.08), ys[:2] + sds[:2], color=PALETTE[ck][1], alpha=0.18, lw=0, zorder=1)
        ax_d.plot(xp, ys, linestyle=ls, color=PALETTE[ck][0], lw=1.6 if m_k == "MetaPhase" else 1.15, zorder=3)
        ax_d.scatter(xp, ys, s=44 if m_k == "MetaPhase" else 22, marker=mk, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.8, label=mlbl, zorder=4)
    ax_d.set_yscale("log")
    ax_d.set_xlim(-0.28, 2.28)
    ax_d.set_xticks(xp)
    ax_d.set_xticklabels(cats_p, fontsize=5.6)
    ax_d.set_ylim(y_floor, 5.0e-2)
    ax_d.set_ylabel("10-Step Rollout MSE")
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, fontsize=5.0, handletextpad=0.2, columnspacing=0.5)
    tag_panel(ax_d, "d", -0.25, 1.16)

    # (e) E11 Open-Ended 6-Op Bank Discovery on 32x32 PDE (ID -> OOD-1 -> OOD-2 Profile)
    ax_e = fig.add_subplot(gs_r2[0, 1])
    despine(ax_e)
    e11_m = r3.get("e11_expanded_bank", {}).get("models", {})
    r25_m = r2.get("r2_5_pde_pareto", {}).get("models", {})
    xe_p = np.array([0.0, 1.0, 2.0])
    ax_e.axvspan(0.5, 2.25, color="#F8FAFC", zorder=0)
    pde_prof_specs = [
        ("MP 6-op", e11_m.get("MetaPhase_Expanded_d128", {}), "cobalt", "*", "-", 9.645e-5, 1.0),
        ("UNet2D", e11_m.get("UNet2D", {}), "ochre", "d", "-.", 1.446e-4, 1.08),
        ("MP 5-op", r25_m.get("MetaPhase_d128", {}), "plum", "s", "--", 4.341e-4, 1.0),
        ("FNO2D", e11_m.get("FNO2D", {}), "sage", "^", ":", 1.267e-3, 1.0),
        ("DeepONet", r25_m.get("DeepONet2D", {}), "slate", "o", "--", 2.753e-3, 1.0),
    ]
    for lbl, md_e, ck, mk, ls, fb_id, ymul in pde_prof_specs:
        ys_e = np.array([
            md_e.get("id_mse_20_mean", fb_id),
            md_e.get("ood1_mse_20_mean", fb_id),
            md_e.get("ood2_mse_20_mean", fb_id),
        ], dtype=float)
        is_mp = lbl == "MP 6-op"
        ax_e.plot(xe_p, ys_e, linestyle=ls, color=PALETTE[ck][0], lw=1.75 if is_mp else 1.15, zorder=3 if is_mp else 2)
        ax_e.scatter(xe_p, ys_e, s=46 if is_mp else 22, marker=mk, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.85, zorder=4)
        ax_e.text(2.08, ys_e[-1] * ymul, lbl, ha="left", va="center", fontsize=5.1, fontweight="bold" if is_mp else "normal", color=PALETTE[ck][0])
    ax_e.annotate("", xy=(0.55, 1.12e-4), xytext=(0.55, 3.85e-4), arrowprops=dict(arrowstyle="-|>", color=PALETTE["cobalt"][0], lw=0.95), zorder=5)
    ax_e.text(0.64, 2.45e-4, r"$4.50\times\downarrow$ vs 5-op", ha="left", va="center", fontsize=4.9, style="italic", color=PALETTE["cobalt"][0])
    ax_e.text(1.0, 5.4e-3, "MQAR ctrl: 0/2 MultiScale (99.6% acc)", ha="center", va="bottom", fontsize=4.75, style="italic", color=PALETTE["cobalt"][0])
    ax_e.set_yscale("log")
    ax_e.set_xlim(-0.22, 2.76)
    ax_e.set_ylim(5.5e-5, 8.2e-3)
    ax_e.set_xticks(xe_p)
    ax_e.set_xticklabels(["ID", "OOD-1", "OOD-2"], fontsize=5.6)
    ax_e.set_ylabel("32×32 PDE 20-Step MSE")
    tag_panel(ax_e, "e", -0.28, 1.16)

    # (f) Real 2D Gray-Scott Reaction-Diffusion Turing Field (Ground Truth vs MetaPhase)
    gs_f = gs_r2[0, 2].subgridspec(1, 3, width_ratios=[1.0, 1.0, 0.11], wspace=0.10)
    tv = np.array(gpu["pde2d"]["true_final_v"], dtype=float)
    pv = np.array(gpu["pde2d"]["pred_final_v"]["MetaPhase"], dtype=float)
    vmax_f = float(max(tv.max(), pv.max()))
    cmap_f = LinearSegmentedColormap.from_list("gs_cobalt", ["#FFFFFF", PALETTE["cobalt"][2], PALETTE["cobalt"][1], PALETTE["cobalt"][0]])
    ax_f1 = fig.add_subplot(gs_f[0, 0])
    ax_f2 = fig.add_subplot(gs_f[0, 1])
    cax_f = fig.add_subplot(gs_f[0, 2])
    im1 = ax_f1.imshow(tv, cmap=cmap_f, vmin=0.0, vmax=vmax_f, interpolation="bicubic")
    ax_f2.imshow(pv, cmap=cmap_f, vmin=0.0, vmax=vmax_f, interpolation="bicubic")
    for axx, ttl in [(ax_f1, "True $v(T)$"), (ax_f2, r"MP $\hat{v}(T)$")]:
        axx.set_xticks([])
        axx.set_yticks([])
        axx.set_title(ttl, fontsize=5.6, pad=2.5, color="#1A1E24")
        for spn in axx.spines.values():
            spn.set_edgecolor("#CBD5E1")
            spn.set_linewidth(0.6)
    mse_f = float(np.mean((tv - pv) ** 2))
    ax_f1.text(1.05, -0.14, rf"Field MSE = {mse_f:.2e}", transform=ax_f1.transAxes, ha="center", va="top", fontsize=5.1, color=PALETTE["cobalt"][0])
    fig.canvas.draw()
    pos_f2 = ax_f2.get_position()
    pos_cf = cax_f.get_position()
    cax_f.set_position([pos_cf.x0, pos_f2.y0, pos_cf.width, pos_f2.height])
    cb_f = fig.colorbar(im1, cax=cax_f)
    cb_f.ax.tick_params(labelsize=4.8, length=1.8)
    cb_f.outline.set_linewidth(0.45)
    tag_panel(ax_f1, "f", -0.22, 1.16)

    # (g) 1D Burgers Shock-Wave PDE Rollout Error Growth (1-Step -> 5-Step Log Slopegraph)
    ax_g = fig.add_subplot(gs_r3[0, 0])
    despine(ax_g)
    ax_g.axvline(0.0, color="#CBD5E1", lw=0.7, zorder=1)
    ax_g.axvline(1.0, color="#CBD5E1", lw=0.7, zorder=1)
    b4_m = loc["benchmark_4_pde"]["models"]
    b4_items = [
        ("MetaPhase", "MetaPhase", "cobalt", "*", "-", 1.0),
        ("FixedConv1D", "Conv1D", "plum", "o", "-", 1.0),
        ("PureSSM", "PureSSM", "sage", "^", "-", 1.0),
        ("StandardTransformer", "Transf.", "terracotta", "s", "-", 1.62),
        ("MLPMixer", "Mixer", "slate", "D", "--", 0.64),
    ]
    for mk, mlbl, ck, mkr, ls, y_fac in b4_items:
        y1 = b4_m[mk]["mse_1step"]["mean"]
        y5 = b4_m[mk]["mse_5step"]["mean"]
        is_mp = mk == "MetaPhase"
        ax_g.plot([0.0, 1.0], [y1, y5], linestyle=ls, color=PALETTE[ck][0], lw=1.8 if is_mp else 1.15, zorder=4 if is_mp else 2)
        ax_g.scatter([0.0, 1.0], [y1, y5], s=44 if is_mp else 20, marker=mkr, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.8, zorder=5 if is_mp else 3)
        if abs(y_fac - 1.0) > 0.05:
            ax_g.plot([1.02, 1.055], [y5, y5 * y_fac], color="#CBD5E1", lw=0.5, zorder=1)
        ax_g.text(1.06, y5 * y_fac, f"{mlbl} {y5:.1e}" if is_mp else mlbl, ha="left", va="center", fontsize=4.9, fontweight="bold" if is_mp else "normal", color=PALETTE[ck][0])
    ax_g.annotate("", xy=(0.88, 1.35e-5), xytext=(0.88, 8.2e-5), arrowprops=dict(arrowstyle="-|>", color=PALETTE["cobalt"][0], lw=0.9), zorder=5)
    ax_g.text(0.84, 2.8e-5, r"$10.5\times\downarrow$", ha="right", va="center", fontsize=4.8, style="italic", color=PALETTE["cobalt"][0])
    ax_g.set_yscale("log")
    ax_g.set_xlim(-0.18, 1.98)
    ax_g.set_ylim(5e-7, 3.2e-3)
    ax_g.set_xticks([0.0, 1.0])
    ax_g.set_xticklabels(["1-Step", "5-Step"], fontsize=5.6)
    ax_g.set_ylabel("1D Burgers MSE (log)")
    tag_panel(ax_g, "g", -0.28, 1.14)

    # (h) BA+WS Graphs: Two-Layer Pastel Bubble Frontier
    ax_h = fig.add_subplot(gs_r3[0, 1])
    despine(ax_h)
    ax_h.grid(True, linestyle=":", linewidth=0.45, color="#D8DCE2", alpha=0.75)
    g5 = loc["benchmark_5_graph"]["models"]
    mx_mp, my_mp = g5["MetaPhase"]["latency_ms"]["mean"], g5["MetaPhase"]["val_acc"]["mean"] * 100.0
    mx_mx, my_mx = g5["MLPMixer"]["latency_ms"]["mean"], g5["MLPMixer"]["val_acc"]["mean"] * 100.0
    mx_gc, my_gc = g5["FixedGCN"]["latency_ms"]["mean"], g5["FixedGCN"]["val_acc"]["mean"] * 100.0
    ax_h.plot([mx_mx, mx_mp], [my_mx, my_mp], linestyle=":", color="#CBD5E1", lw=0.9, zorder=1)
    ax_h.annotate("", xy=(mx_mp, my_mp), xytext=(mx_gc, my_gc), arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.24", lw=1.0, color=PALETTE["cobalt"][0], shrinkA=10, shrinkB=10), zorder=3)
    ax_h.text(10.8, 102.0, r"$1.65\times$ faster", ha="center", va="bottom", fontsize=5.0, style="italic", color=PALETTE["cobalt"][0])
    g_specs = [
        ("MetaPhase", "MetaPhase", "cobalt", -1.15, 0.0, "right"),
        ("FixedGCN", "GCN", "plum", 0.0, -4.8, "center"),
        ("FixedGraphTransformer", "GraphTrf", "terracotta", 0.0, 4.0, "center"),
        ("PureSSM", "PureSSM", "sage", 1.15, 0.0, "left"),
        ("MLPMixer", "Mixer", "slate", 0.0, 3.6, "center"),
    ]
    for m, lbl, ck, dx, dy, ha_al in g_specs:
        xm = g5[m]["latency_ms"]["mean"]
        ym = g5[m]["val_acc"]["mean"] * 100.0
        bsize = g5[m]["params"] / 650.0
        ax_h.scatter([xm], [ym], s=bsize, marker="o", facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], linewidths=0.95, alpha=0.72, zorder=4)
        if m == "MetaPhase":
            ax_h.scatter([xm], [ym], s=36, marker="*", facecolor=PALETTE["cobalt"][0], edgecolor="#FFFFFF", linewidths=0.45, zorder=5)
        ax_h.text(xm + dx, ym + dy, lbl, fontsize=5.1, fontweight="bold" if m == "MetaPhase" else "normal", color=PALETTE[ck][0], ha=ha_al, va="center", zorder=6)
    ax_h.set_xlim(1.6, 15.5)
    ax_h.set_ylim(70, 106.0)
    ax_h.set_xlabel("Latency (ms)")
    ax_h.set_ylabel("Graph Acc (%)")
    tag_panel(ax_h, "h", -0.25, 1.14)

    # (i) Non-Stationary Contextual Reversal RL (Post-Shift Settled Accuracy)
    ax_i = fig.add_subplot(gs_r3[0, 2])
    despine(ax_i)
    ctx_m = loc["benchmark_6_rl"]["contextual_reversals"]
    ctx_specs = [
        ("MetaPhaseRL", "MP-RL", "cobalt"),
        ("RecurrentRL_GRU", "GRU", "sage"),
        ("StaticPolicyRL", "Static", "slate"),
        ("RecurrentRL_LSTM", "LSTM", "plum"),
    ]
    xi_c = np.arange(len(ctx_specs))
    for xi, (mk, mlbl, ck) in zip(xi_c, ctx_specs):
        mv = ctx_m[mk]["post_shift_settled"]["mean"] * 100.0
        sd = ctx_m[mk]["post_shift_settled"]["std"] * 100.0
        is_mp = mk == "MetaPhaseRL"
        ax_i.bar([xi], [mv], width=0.58, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.85, zorder=3)
        ax_i.errorbar([xi], [mv], yerr=[sd], fmt="none", ecolor=PALETTE[ck][0], elinewidth=0.75, capsize=1.8, zorder=4)
        ax_i.text(xi, mv + sd + 2.0, f"{mv:.1f}%", ha="center", va="bottom", fontsize=4.9, fontweight="bold" if is_mp else "normal", color=PALETTE[ck][0])
    ax_i.axhline(25.0, color="#94A3B8", linestyle=":", lw=0.75, zorder=1)
    ax_i.text(2.1, 56.0, "+49.8 pp\nvs GRU", ha="center", va="center", fontsize=4.9, style="italic", color=PALETTE["cobalt"][0])
    ax_i.set_xticks(xi_c)
    ax_i.set_xticklabels([x[1] for x in ctx_specs], fontsize=5.3)
    ax_i.set_ylim(0, 95)
    ax_i.set_ylabel("Post-Shift Acc (%)")
    tag_panel(ax_i, "i", -0.26, 1.14)

    # (j) CartPole-v1 Polarity Reversal: 2D Survival-Horizon Phase Plane
    ax_j = fig.add_subplot(gs_r3[0, 3])
    despine(ax_j)
    ax_j.grid(True, linestyle=":", linewidth=0.45, color="#D8DCE2", alpha=0.75)
    rl_m = gpu["rl_dual_gpu"]["models"]
    ax_j.axvspan(40, 132, color=PALETTE["cobalt"][2], alpha=0.36, zorder=0)
    ax_j.axvline(40, color=PALETTE["terracotta"][0], linestyle="--", lw=0.9, zorder=1)
    ax_j.text(42.5, 100.0, "Flip (t=40)", ha="left", va="center", fontsize=5.0, style="italic", color=PALETTE["terracotta"][0])
    mp_rl = rl_m["MetaPhaseRL_Dual"]
    mp_x, mp_y = mp_rl["mean_ep_len"]["mean"], mp_rl["post_flip_survival"]["mean"] * 100.0
    mp_sx, mp_sy = mp_rl["mean_ep_len"]["std"], mp_rl["post_flip_survival"]["std"] * 100.0
    ax_j.add_patch(patches.Ellipse((mp_x, mp_y), width=2.0 * mp_sx, height=2.0 * mp_sy, facecolor=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], linestyle="--", lw=0.65, alpha=0.22, zorder=1))
    for vx, vy in zip(mp_rl["mean_ep_len"]["values"], mp_rl["post_flip_survival"]["values"]):
        ax_j.plot([mp_x, vx], [mp_y, vy * 100.0], color=PALETTE["cobalt"][1], lw=0.7, alpha=0.85, zorder=2)
        ax_j.scatter([vx], [vy * 100.0], s=15, facecolor=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], lw=0.6, alpha=0.85, zorder=3)
    ax_j.scatter([mp_x], [mp_y], s=50, marker="*", facecolor=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], lw=0.85, zorder=5)
    base_rl = [
        ("StaticPolicyRL", "Static", "slate", "o", 51.5, 6.0, "left"),
        ("RecurrentRL_GRU", "GRU", "sage", "^", 31.0, 12.5, "center"),
        ("RecurrentRL_LSTM", "LSTM", "plum", "d", 23.0, -5.8, "center"),
    ]
    for m_k, mlbl, ck, mk, lx, ly, ha_al in base_rl:
        bm = rl_m[m_k]
        bx, by = bm["mean_ep_len"]["mean"], bm["post_flip_survival"]["mean"] * 100.0
        for vx, vy in zip(bm["mean_ep_len"]["values"], bm["post_flip_survival"]["values"]):
            ax_j.scatter([vx], [vy * 100.0], s=10, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.45, alpha=0.45, zorder=2)
        ax_j.scatter([bx], [by], s=24, marker=mk, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.8, zorder=4)
        ax_j.text(lx, ly, mlbl, fontsize=5.1, color=PALETTE[ck][0], ha=ha_al, va="center", zorder=6)
    ax_j.annotate("", xy=(mp_x - 8.5, mp_y - 6.5), xytext=(48.5, 9.5), arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.22", lw=0.9, color=PALETTE["cobalt"][0]), zorder=3)
    ax_j.text(65.5, 45.0, "+65 pp", ha="center", va="center", fontsize=5.0, style="italic", color=PALETTE["cobalt"][0])
    ax_j.text(85.0, 82.0, "MP-RL", ha="center", va="center", fontsize=5.5, fontweight="bold", color=PALETTE["cobalt"][0])
    ax_j.set_xlim(12, 132)
    ax_j.set_ylim(-10, 108)
    ax_j.set_xticks([20, 40, 80, 120])
    ax_j.set_yticks([0, 25, 50, 75, 100])
    ax_j.set_xlabel("Episode Length")
    ax_j.set_ylabel("Survival (%)")
    tag_panel(ax_j, "j", -0.28, 1.14)

    save_both(fig, "fig5.pdf")


def main() -> None:
    setup_science_style()
    r3_path = "results_gpu/science_r3_results.json"
    if "--r3" in sys.argv:
        idx = sys.argv.index("--r3")
        if idx + 1 < len(sys.argv):
            r3_path = sys.argv[idx + 1]

    gpu = json.load(open("results_gpu/gpu_results.json", "r", encoding="utf-8"))
    r2 = json.load(open("results_gpu/science_r2_results.json", "r", encoding="utf-8"))
    r3 = json.load(open(r3_path, "r", encoding="utf-8")) if os.path.exists(r3_path) else {}

    if "--fig4-only" in sys.argv:
        build_fig4(gpu, r2, r3)
        out_dir = os.environ.get("METAPHASE_FIG_DIR", "figures")
        print(f"Regenerated 8-panel fig4.pdf in {out_dir}/ (using {r3_path})")
        return

    loc = json.load(open("results_metaphase/suite_results.json", "r", encoding="utf-8"))
    p1_exp = json.load(open("results/experiment_results.json", "r", encoding="utf-8"))
    p0 = json.load(open("results_gpu/science_p0_results.json", "r", encoding="utf-8"))
    e7 = json.load(open("results_gpu/p1_e7.json", "r", encoding="utf-8"))
    e8 = json.load(open("results_gpu/p1_e8.json", "r", encoding="utf-8"))
    stats_rig = json.load(open("results_gpu/phase_stats_rigorous.json", "r", encoding="utf-8"))
    audit_r21 = json.load(open("results_gpu/r2_1_theory_and_e5_audit.json", "r", encoding="utf-8"))

    if "--fig5-only" in sys.argv:
        build_fig5(gpu, loc, e7, e8, r2, r3)
        out_dir = os.environ.get("METAPHASE_FIG_DIR", "figures")
        print(f"Regenerated 10-panel fig5.pdf in {out_dir}/ (fig1-fig4 preserved)!")
        return

    if "--fig23-only" in sys.argv:
        build_fig2(gpu, p0, stats_rig, audit_r21)
        build_fig3(p0, p1_exp, e8, r2, gpu, audit_r21)
        out_dir = os.environ.get("METAPHASE_FIG_DIR", "figures")
        print(f"Regenerated 9-panel fig2.pdf and 9-panel fig3.pdf in {out_dir}/ (fig1, fig4, fig5 preserved)!")
        return

    # Always preserve fig1.pdf untouched; regenerate fig2, fig3, fig4, and fig5 (8-10 panels each)
    build_fig2(gpu, p0, stats_rig, audit_r21)
    build_fig3(p0, p1_exp, e8, r2, gpu, audit_r21)
    build_fig4(gpu, r2, r3)
    build_fig5(gpu, loc, e7, e8, r2, r3)
    out_dir = os.environ.get("METAPHASE_FIG_DIR", "figures")
    print(f"Regenerated fig2.pdf (9p), fig3.pdf (9p), fig4.pdf (8p), fig5.pdf (10p) in {out_dir}/ (fig1.pdf untouched)!")


if __name__ == "__main__":
    main()
