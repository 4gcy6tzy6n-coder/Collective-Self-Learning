"""Generate 5 Science-grade publication figures from RTX 4090 gpu_results.json."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


OP_COLORS = {
    "local_kernel": "#0072B2",     # Blue
    "ssm_linear": "#009E73",       # Teal/Green
    "fast_weight_ttt": "#E69F00",  # Amber/Orange
    "global_attn": "#D55E00",      # Vermilion/Red
    "identity": "#999999",         # Gray
}

OP_LABELS = {
    "local_kernel": "Local Kernel (CNN)",
    "ssm_linear": "Gated SSM",
    "fast_weight_ttt": "Fast-Weight TTT",
    "global_attn": "Global Attention",
    "identity": "Identity (Pruned)",
}

OP_IDS = ["local_kernel", "ssm_linear", "fast_weight_ttt", "global_attn", "identity"]


def set_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def fig1_vision_and_pde2d(data: Dict[str, Any], out_dir: str) -> None:
    fig = plt.figure(figsize=(14.5, 8.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0])

    # Panel a & b: CIFAR-10 & CIFAR-100 Accuracy vs Latency Pareto
    vision_cfgs = [
        (0, "cifar10", "a  CIFAR-10 RGB Vision (50K/10K, 6L, 40 ep)", (74, 88.5), (0.8, 15.2)),
        (1, "cifar100", "b  CIFAR-100 RGB Vision (AutoDL Public, 6L, 40 ep)", (35, 64.0), (0.8, 15.2)),
    ]
    model_colors = {
        "FixedCNN_ConvNeXt": "#0072B2",
        "MLPMixer": "#56B4E9",
        "FixedViT": "#D55E00",
        "PureSSM": "#009E73",
        "PureTTT": "#E69F00",
        "MetaPhase": "#CC79A7",
    }
    short_names = {
        "FixedCNN_ConvNeXt": "FixedCNN-2D",
        "MLPMixer": "MLP-Mixer",
        "FixedViT": "FixedViT",
        "PureSSM": "PureSSM",
        "PureTTT": "PureTTT",
        "MetaPhase": "MetaPhase\n(Hybrid)",
    }
    label_offsets = {
        "cifar10": {
            "FixedCNN_ConvNeXt": (0.45, -0.35),
            "MLPMixer": (0.45, 0.35),
            "FixedViT": (0.45, -0.65),
            "PureSSM": (0.45, 0.40),
            "PureTTT": (-2.4, 0.70),
            "MetaPhase": (0.45, 0.30),
        },
        "cifar100": {
            "FixedCNN_ConvNeXt": (0.45, -0.8),
            "MLPMixer": (0.45, 0.7),
            "FixedViT": (0.45, 0.5),
            "PureSSM": (0.45, 0.6),
            "PureTTT": (-2.4, 1.3),
            "MetaPhase": (0.45, 0.5),
        },
    }

    for col_idx, key, title, ylim, xlim in vision_cfgs:
        ax = fig.add_subplot(gs[0, col_idx])
        models = data[key]["models"]
        for mname, r in models.items():
            lat = r["latency_ms"]
            acc = r["test_acc"] * 100.0
            is_mp = mname == "MetaPhase"
            ax.scatter(
                lat,
                acc,
                s=180 if is_mp else 95,
                marker="*" if is_mp else "o",
                color=model_colors[mname],
                edgecolors="black",
                linewidths=1.0 if is_mp else 0.7,
                zorder=5 if is_mp else 3,
            )
            dx, dy = label_offsets[key][mname]
            ax.annotate(
                f"{short_names[mname]} ({acc:.1f}%)",
                (lat, acc),
                xytext=(lat + dx, acc + dy),
                fontsize=7.8,
                fontweight="bold" if is_mp else "normal",
                color="#222222",
            )
        ax.set_title(title, loc="left")
        ax.set_xlabel("Inference Latency per 256 Images (ms)")
        ax.set_ylabel("Test Top-1 Accuracy (%)")
        ax.set_ylim(*ylim)
        ax.set_xlim(*xlim)
        ax.grid(True, linestyle=":", alpha=0.45)

    # Panel c: 2D PDE 10-step rollout MSE bar chart (log scale)
    ax_bar = fig.add_subplot(gs[0, 2])
    pde = data["pde2d"]
    m_order = ["MetaPhase", "FixedCNN2D", "PureSSM", "FixedTransformer", "MLPMixer"]
    m_disp = ["MetaPhase\n(TTT+SSM)", "FixedCNN2D", "PureSSM", "FixedTransf.", "MLP-Mixer"]
    means = [pde["models"][m]["mse_10step"]["mean"] for m in m_order]
    stds = [pde["models"][m]["mse_10step"]["std"] for m in m_order]
    colors_pde = ["#CC79A7", "#0072B2", "#009E73", "#D55E00", "#56B4E9"]
    bars = ax_bar.bar(range(len(m_order)), means, color=colors_pde, edgecolor="black", linewidth=0.8)
    # Only draw upper error bar on log scale so lower never goes <= 0
    ax_bar.errorbar(
        range(len(m_order)), means, yerr=[np.zeros_like(stds), stds],
        fmt="none", ecolor="black", elinewidth=1.0, capsize=3
    )
    ax_bar.set_yscale("log")
    ax_bar.set_ylim(2e-5, 8e-2)
    ax_bar.set_xticks(range(len(m_order)))
    ax_bar.set_xticklabels(m_disp, fontsize=8.0)
    ax_bar.set_ylabel("10-Step Rollout MSE (log scale)")
    ax_bar.set_title("c  2D Reaction-Diffusion PDE (16x16, 3 Seeds)", loc="left")
    ax_bar.grid(True, axis="y", linestyle=":", alpha=0.45)
    for bar, val in zip(bars, means):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            val * 1.45,
            f"{val:.1e}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
        )

    # Panels d, e, f: 2D PDE ground truth vs MetaPhase vs FixedTransformer
    true_v = np.array(pde["true_final_v"])
    mp_v = np.array(pde["pred_final_v"]["MetaPhase"])
    tr_v = np.array(pde["pred_final_v"]["FixedTransformer"])
    vmin = float(min(true_v.min(), mp_v.min(), tr_v.min()))
    vmax = float(max(true_v.max(), mp_v.max(), tr_v.max()))

    heat_cfgs = [
        (0, true_v, "d  2D Gray-Scott Ground Truth v(x,y,t10)"),
        (1, mp_v, f"e  MetaPhase Prediction (MSE={pde['models']['MetaPhase']['mse_10step']['mean']:.1e})"),
        (2, tr_v, f"f  FixedTransformer Prediction (MSE={pde['models']['FixedTransformer']['mse_10step']['mean']:.1e})"),
    ]
    ims = []
    for c_idx, mat, htitle in heat_cfgs:
        ax_h = fig.add_subplot(gs[1, c_idx])
        im = ax_h.imshow(mat, cmap="viridis", vmin=vmin, vmax=vmax, origin="lower", aspect="equal")
        ims.append(im)
        ax_h.set_title(htitle, loc="left")
        ax_h.set_xlabel("Grid X")
        ax_h.set_ylabel("Grid Y")
    cbar = fig.colorbar(ims[-1], ax=fig.axes[-3:], shrink=0.85, pad=0.02)
    cbar.set_label("Concentration v", fontsize=8.5)

    out_path = os.path.join(out_dir, "gpu_fig1_vision_and_pde2d.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def fig2_llm_scaling_law(data: Dict[str, Any], out_dir: str) -> None:
    lm = data["lm_scaling"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), constrained_layout=True)

    scales = ["Small_2.5M", "Medium_9M", "Large_26M"]
    models = ["StandardTransformer", "PureSSM", "PureTTT", "MetaPhase"]
    styles = {
        "StandardTransformer": ("#D55E00", "s-", "StandardTransformer (O(L^2))"),
        "PureSSM": ("#009E73", "^--", "PureSSM (O(L))"),
        "PureTTT": ("#E69F00", "d:", "PureTTT (O(L))"),
        "MetaPhase": ("#CC79A7", "*-", "MetaPhase (Evolved Hybrid)"),
    }

    # Panel a: Neural Scaling Law
    for m in models:
        c, fmt, lbl = styles[m]
        xs = [lm["scales"][s][m]["params"] / 1e6 for s in scales]
        ys = [lm["scales"][s][m]["bpb"] for s in scales]
        ms = 11 if m == "MetaPhase" else 7
        lw = 2.5 if m == "MetaPhase" else 1.8
        ax1.plot(xs, ys, fmt, color=c, label=lbl, markersize=ms, linewidth=lw)
        if m == "MetaPhase":
            offsets = [(-2, 8), (-4, 8), (-12, -15)]
            for x, y, off in zip(xs, ys, offsets):
                ax1.annotate(f"{y:.3f}", (x, y), xytext=off, textcoords="offset points", ha="center", fontsize=8.0, fontweight="bold", color=c)
        elif m == "StandardTransformer":
            offsets = [(0, -13), (0, -13), (-8, 10)]
            for x, y, off in zip(xs, ys, offsets):
                ax1.annotate(f"{y:.3f}", (x, y), xytext=off, textcoords="offset points", ha="center", fontsize=8.0, color=c)

    ax1.set_xscale("log")
    ax1.set_xticks([3, 9, 26])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("Active Parameters (Millions, log scale)")
    ax1.set_ylabel("Validation Bits-per-Byte (BPB, lower is better)")
    ax1.set_title("a  Real Code Corpus LM Scaling Law (2.5M -> 9M -> 26M)", loc="left")
    ax1.set_ylim(1.42, 1.98)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right")

    # Panel b: RTX 4090 Throughput Scaling at L=128..4096 on Large_26M
    ls = lm["length_scaling"]
    Ls = [128, 256, 512, 1024, 2048, 4096]
    for m in models:
        c, fmt, lbl = styles[m]
        toks = [ls[m][str(L)]["tokens_per_sec"] / 1e3 for L in Ls]
        ms = 11 if m == "MetaPhase" else 7
        lw = 2.5 if m == "MetaPhase" else 1.8
        ax2.plot(Ls, toks, fmt, color=c, label=lbl, markersize=ms, linewidth=lw)

    # Annotate L=4096 speedup
    mp_4096 = ls["MetaPhase"]["4096"]["tokens_per_sec"] / 1e3
    tr_4096 = ls["StandardTransformer"]["4096"]["tokens_per_sec"] / 1e3
    ax2.annotate(
        f"L=4096: {mp_4096/tr_4096:.2f}x faster\n({mp_4096:.1f}k vs {tr_4096:.1f}k tok/s)",
        xy=(4096, mp_4096),
        xytext=(1100, 385),
        arrowprops=dict(arrowstyle="->", color="#CC79A7", lw=1.4),
        fontsize=8.3,
        fontweight="bold",
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF5FA", edgecolor="#CC79A7"),
    )
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(Ls)
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel("Context Sequence Length L (tokens)")
    ax2.set_ylabel("RTX 4090 Throughput (k tokens / sec)")
    ax2.set_title("b  Large (26M) Sequence Throughput Scaling (L=128..4096)", loc="left")
    ax2.set_ylim(20, 520)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower left")

    out_path = os.path.join(out_dir, "gpu_fig2_llm_scaling_law.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def fig3_equilibrium_phase_diagram(data: Dict[str, Any], out_dir: str) -> None:
    pd = data["phase_diagram_gpu"]
    rhos = pd["rhos"]
    lambdas = pd["lambdas"]

    def to_mat(grid: List[List[str]]) -> np.ndarray:
        return np.array([[OP_IDS.index(op) for op in row] for row in grid])

    cmap = matplotlib.colors.ListedColormap([OP_COLORS[op] for op in OP_IDS[:4]])
    short_op = {"local_kernel": "Local", "ssm_linear": "SSM", "fast_weight_ttt": "TTT", "global_attn": "Attn"}

    fig = plt.figure(figsize=(15.0, 5.2), constrained_layout=True)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 1.0, 1.0, 1.25])

    grids = [
        (0, pd["theory_grid"], "a  Law 2 Analytical Theory\nmin_k [L_calib(k; rho) + lam C_k]"),
        (1, pd["discrete_grid"], f"b  Decoupled Boltzmann Sampling\nMatch: {pd['discrete_agreement']*100:.1f}% (27/30)"),
        (2, pd["coupled_grid"], f"c  Coupled Kinetic Glass (DARTS)\nMatch: {pd['coupled_agreement']*100:.1f}% (13/30)"),
    ]
    for idx, grid, title in grids:
        ax = fig.add_subplot(gs[0, idx])
        mat = to_mat(grid)
        ax.imshow(mat, cmap=cmap, vmin=0, vmax=3, aspect="auto", origin="lower")
        for i in range(len(rhos)):
            for j in range(len(lambdas)):
                op = grid[i][j]
                ax.text(j, i, short_op[op], ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
        ax.set_xticks(range(len(lambdas)))
        ax.set_xticklabels([f"{l:.2f}" for l in lambdas], fontsize=8.0)
        ax.set_yticks(range(len(rhos)))
        ax.set_yticklabels([f"{r:.2f}" for r in rhos], fontsize=8.0)
        ax.set_xlabel("Metabolic Price lambda")
        if idx == 0:
            ax.set_ylabel("Non-Local Memory Mix rho")
        ax.set_title(title, loc="left", fontsize=9.5)

    # Panel d: Centered Boltzmann Logits vs Centered Negative Free Energy
    ax_s = fig.add_subplot(gs[0, 3])
    nfe = np.array(pd["nfe_centered"])
    lg_d = np.array(pd["logits_centered_discrete"])
    lg_c = np.array(pd["logits_centered_coupled"])

    ax_s.scatter(nfe, lg_c, alpha=0.35, s=26, color="#888888", marker="x", label=f"Coupled Glass (r={pd['coupled_spearman_r']:.3f})")
    ax_s.scatter(nfe, lg_d, alpha=0.80, s=34, color="#0072B2", edgecolors="white", linewidths=0.4, label=f"Discrete Eq. (r={pd['discrete_spearman_r']:.3f})")

    m, b = np.polyfit(nfe, lg_d, 1)
    xs_line = np.linspace(float(nfe.min()), float(nfe.max()), 100)
    ax_s.plot(xs_line, m * xs_line + b, "--", color="#D55E00", lw=1.8, label=f"Linear Fit (R={pd['discrete_pearson_r']:.3f})")
    ax_s.axhline(0, color="#CCCCCC", lw=0.8)
    ax_s.axvline(0, color="#CCCCCC", lw=0.8)
    ax_s.set_xlabel("Centered -Free Energy -(F_k - F_bar)")
    ax_s.set_ylabel("Centered Empirical Logit (theta_k - theta_bar)")
    ax_s.set_title(f"d  Boltzmann Law Verification\nSpearman p = {pd['discrete_spearman_p']:.2e}", loc="left", fontsize=9.5)
    ax_s.grid(True, linestyle=":", alpha=0.4)
    ax_s.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper left", fontsize=7.6)

    out_path = os.path.join(out_dir, "gpu_fig3_equilibrium_phase_diagram.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def fig4_mqar_and_rl_closures(data: Dict[str, Any], out_dir: str) -> None:
    mq = data["mqar_gpu"]
    rl = data["rl_dual_gpu"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.8), constrained_layout=True)

    # Panel a: MQAR 3-seed Learning Curves
    m_styles = [
        ("MetaPhase_Law34", "#CC79A7", "*-", "MetaPhase (Law 3+4)"),
        ("StandardTransformer", "#D55E00", "s--", "StandardTransformer"),
        ("PureTTT", "#E69F00", "d-", "PureTTT"),
        ("PureSSM", "#009E73", "^:", "PureSSM"),
        ("PureConv1D", "#0072B2", "o:", "PureConv1D"),
        ("NaivePruned_NoLaw4", "#7F7F7F", "x--", "NaivePruned (No Law 4)"),
    ]
    for m, c, fmt, lbl in m_styles:
        curve = mq["models"][m]["curve"]
        steps = [pt["step"] for pt in curve]
        means = np.array([pt["mqar_acc"]["mean"] * 100.0 for pt in curve])
        stds = np.array([pt["mqar_acc"]["std"] * 100.0 for pt in curve])
        ax1.plot(steps, means, fmt, color=c, label=f"{lbl} ({means[-1]:.1f}%)", lw=2.1 if "MetaPhase" in m else 1.5, markersize=8 if "MetaPhase" in m else 5)
        ax1.fill_between(steps, np.clip(means - stds, 0, 100), np.clip(means + stds, 0, 100), color=c, alpha=0.14)

    tt = mq["ttest_law34_vs_naive"]
    ax1.axvline(660, color="#CC79A7", linestyle=":", lw=1.2)
    ax1.text(650, 14, "Compile\n(step 660)", fontsize=7.5, color="#CC79A7", fontweight="bold", ha="right")
    ax1.set_title(f"a  MQAR Selection Closure (3 Seeds)\np={tt['p_value']:.2e} vs NaivePruned", loc="left")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("MQAR Recall Accuracy (%)")
    ax1.set_ylim(-3, 107)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.59), fontsize=7.1, frameon=True, framealpha=0.94)

    # Panel b: MQAR Length Scaling L=128..4096
    Ls = [128, 256, 512, 1024, 2048, 4096]
    sc = mq["scaling"]
    for m, c, fmt, lbl in m_styles:
        ys = [sc[m][str(L)] for L in Ls]
        ax2.plot(Ls, ys, fmt, color=c, label=lbl, lw=2.0 if "MetaPhase" in m else 1.5, markersize=8 if "MetaPhase" in m else 5)
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks(Ls)
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel("Sequence Length L (tokens)")
    ax2.set_ylabel("Forward Latency (ms, log scale)")
    ax2.set_title("b  Compiled MQAR Latency Scaling (RTX 4090)", loc="left")
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.92)

    # Panel c: Dual-Path MetaPhaseRL on Polarity-Flipped CartPole-v1
    rl_order = ["MetaPhaseRL_Dual", "StaticPolicyRL", "RecurrentRL_GRU", "RecurrentRL_LSTM"]
    rl_disp = ["MetaPhaseRL\n(Dual-Path)", "StaticPolicyRL\n(No Plasticity)", "RecurrentRL\n(GRU)", "RecurrentRL\n(LSTM)"]
    rl_cols = ["#CC79A7", "#999999", "#009E73", "#0072B2"]
    x = np.arange(len(rl_order))
    lens = [rl["models"][m]["mean_ep_len"]["mean"] for m in rl_order]
    lens_sd = [rl["models"][m]["mean_ep_len"]["std"] for m in rl_order]
    survs = [rl["models"][m]["post_flip_survival"]["mean"] * 100.0 for m in rl_order]

    bars = ax3.bar(x, lens, yerr=lens_sd, capsize=4, color=rl_cols, edgecolor="black", linewidth=0.8)
    ax3.axhline(40, color="#D55E00", linestyle="--", lw=1.3, label="Polarity Flip Time (t=40)")
    ax3.axhline(120, color="#444444", linestyle=":", lw=1.0, label="Max Horizon (120)")
    for b, m_len, sd, sv in zip(bars, lens, lens_sd, survs):
        y_txt = max(m_len + sd + 3.0, 44.0 if abs(m_len + sd - 40.0) < 6.0 else m_len + sd + 3.0)
        ax3.text(b.get_x() + b.get_width() / 2.0, y_txt, f"{m_len:.1f}\n({sv:.0f}% surv)", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    tt_s = rl["ttest_vs_static"]["p_value"]
    tt_g = rl["ttest_vs_gru"]["p_value"]
    ax3.set_xticks(x)
    ax3.set_xticklabels(rl_disp, fontsize=8.0)
    ax3.set_ylim(0, 152)
    ax3.set_ylabel("Mean Episode Length (Gymnasium eval)")
    ax3.set_title(f"c  CartPole Polarity Flip (Zero Test Backprop)\np={tt_s:.3f} vs Static, p={tt_g:.3f} vs GRU", loc="left")
    ax3.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax3.legend(loc="upper right", fontsize=7.3, frameon=True, framealpha=0.92)

    out_path = os.path.join(out_dir, "gpu_fig4_mqar_and_rl_closures.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def fig5_cortical_hierarchy(data: Dict[str, Any], out_dir: str) -> None:
    ca = data["cortical_alignment"]
    fig, axes = plt.subplots(3, 1, figsize=(12.8, 7.6), constrained_layout=True)

    panels = [
        (axes[0], "a  CIFAR-10 Vision Backbone (6 Layers, Compiled 83.99%)", data["cifar10"]["_metaphase_arch"]["layers"], ca["cifar10_6L"]),
        (axes[1], "b  CIFAR-100 Vision Backbone (6 Layers, Compiled 57.60% — 3-Phase Hybrid)", data["cifar100"]["_metaphase_arch"]["layers"], ca["cifar100_6L"]),
        (axes[2], "c  Real Code LM Large Backbone (10 Layers, 25.6M Params, 1.767 BPB)", data["lm_scaling"]["scales"]["Large_26M"]["MetaPhase"]["arch"]["layers"], ca["lm_large_10L"]),
    ]

    for ax, title, layers, cinfo in panels:
        n_l = len(layers)
        xs = np.arange(n_l)
        spans = cinfo["expected_spans"]
        winners = [l["op_winner"] for l in layers]
        acts = [l["act_winner"] for l in layers]
        colors = [OP_COLORS[w] for w in winners]

        bars = ax.bar(xs, spans, color=colors, edgecolor="black", linewidth=0.9, width=0.62)
        ax.plot(xs, spans, "o--", color="#222222", lw=1.1, markersize=4.5, alpha=0.7)
        for b, w, a, sp in zip(bars, winners, acts, spans):
            short_w = {"local_kernel": "Conv/Loc", "ssm_linear": "SSM", "fast_weight_ttt": "TTT", "global_attn": "Attn", "identity": "Id"}[w]
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                sp + 0.035,
                f"{short_w}\n({a})",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
            )
        ax.set_xticks(xs)
        ax.set_xticklabels([f"L{i}" for i in range(n_l)], fontsize=8.5)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Effective Temporal Span")
        ax.set_title(title, loc="left")
        ax.grid(True, axis="y", linestyle=":", alpha=0.45)

    handles = [mpatches.Patch(color=OP_COLORS[op], label=OP_LABELS[op]) for op in OP_IDS[:4]]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=True, facecolor="white", bbox_to_anchor=(0.5, 1.03))

    out_path = os.path.join(out_dir, "gpu_fig5_cortical_hierarchy.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    set_pub_style()
    with open("results_gpu/gpu_results.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    out_dir = "results_gpu"
    os.makedirs(out_dir, exist_ok=True)
    fig1_vision_and_pde2d(data, out_dir)
    fig2_llm_scaling_law(data, out_dir)
    fig3_equilibrium_phase_diagram(data, out_dir)
    fig4_mqar_and_rl_closures(data, out_dir)
    fig5_cortical_hierarchy(data, out_dir)
    print("Generated all 5 Science figures in results_gpu/!")


if __name__ == "__main__":
    main()
