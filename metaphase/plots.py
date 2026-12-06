"""Generate 6 Science-grade figures from results_metaphase/suite_results.json."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 180,
        }
    )


def _bar_with_err(ax, labels: List[str], means: List[float], stds: List[float], colors: List[str], ylabel: str, title: str, fmt: str = "{:.1f}", ylim_top: float = None):
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, capsize=3.5, width=0.56, color=colors, edgecolor="white", error_kw={"elinewidth": 1.2})
    top = max([m + s for m, s in zip(means, stds)] + [1e-6])
    for b, m, s in zip(bars, means, stds):
        ax.text(b.get_x() + b.get_width() / 2, m + s + top * 0.03, fmt.format(m), ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.2)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim_top is not None:
        ax.set_ylim(0, ylim_top)
    else:
        ax.set_ylim(0, top * 1.24)


def plot_fig1_unified_overview(data: Dict[str, Any], out_dir: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))

    # 1. Real Vision
    vis = data["benchmark_1_vision"]["models"]
    vm = ["FixedCNN2D", "MLPMixer", "FixedViT", "PureSSM", "PureTTT", "MetaPhase"]
    v_col = ["#4C72B0", "#937860", "#DD8452", "#64B5CD", "#8172B3", "#55A868"]
    _bar_with_err(
        axes[0, 0],
        vm,
        [vis[m]["val_acc"]["mean"] * 100 for m in vm],
        [vis[m]["val_acc"]["std"] * 100 for m in vm],
        v_col,
        "Accuracy (%)",
        f"A. Real Vision ({data['benchmark_1_vision']['dataset']})",
        ylim_top=110,
    )

    # 2. Real Python Code LM (BPC, lower is better)
    clm = data["benchmark_2_code_lm"]["models"]
    cm = ["StandardTransformer", "PureConv1D", "PureSSM", "PureTTT", "MetaPhase"]
    c_col = ["#4C72B0", "#66C2A5", "#64B5CD", "#8172B3", "#55A868"]
    _bar_with_err(
        axes[0, 1],
        ["Transformer", "Conv1D", "SSM", "TTT", "MetaPhase"],
        [clm[m]["bpc"]["mean"] for m in cm],
        [clm[m]["bpc"]["std"] for m in cm],
        c_col,
        "Bits per Char (lower=better)",
        "B. Real Python Code LM (L=128)",
        fmt="{:.2f}",
    )

    # 3. Algorithmic Sequence MQAR
    seq = data["benchmark_3_sequence"]["models"]
    sm = ["StandardTransformer", "PureConv1D", "PureSSM", "PureTTT", "NaivePruned_NoLaw4", "MetaPhase_Law34"]
    s_col = ["#4C72B0", "#66C2A5", "#64B5CD", "#8172B3", "#C44E52", "#55A868"]
    _bar_with_err(
        axes[0, 2],
        ["Transformer", "Conv1D", "SSM", "TTT", "NaivePruned", "MetaPhase(L34)"],
        [seq[m]["mqar_acc"]["mean"] * 100 for m in sm],
        [seq[m]["mqar_acc"]["std"] * 100 for m in sm],
        s_col,
        "MQAR Recall Acc (%)",
        "C. Sequence MQAR (Law 4 Anti-Hijacking)",
        ylim_top=115,
    )

    # 4. Physics Burgers PDE (5-step MSE, lower is better)
    pde = data["benchmark_4_pde"]["models"]
    pm = ["FixedConv1D", "MLPMixer", "PureSSM", "StandardTransformer", "MetaPhase"]
    p_col = ["#4C72B0", "#937860", "#64B5CD", "#DD8452", "#55A868"]
    _bar_with_err(
        axes[1, 0],
        ["Conv1D", "MLPMixer", "PureSSM", "Transformer", "MetaPhase"],
        [pde[m]["mse_5step"]["mean"] * 1000 for m in pm],
        [pde[m]["mse_5step"]["std"] * 1000 for m in pm],
        p_col,
        "5-Step Rollout MSE (x1e-3, lower=better)",
        "D. Physics 1D Burgers PDE Forecasting",
        fmt="{:.2f}",
    )

    # 5. NetworkX Graph
    gr = data["benchmark_5_graph"]["models"]
    gm = ["FixedGCN", "MLPMixer", "FixedGraphTransformer", "PureSSM", "MetaPhase"]
    g_col = ["#4C72B0", "#937860", "#DD8452", "#64B5CD", "#55A868"]
    _bar_with_err(
        axes[1, 1],
        ["FixedGCN", "MLPMixer", "GraphTrans", "PureSSM", "MetaPhase"],
        [gr[m]["val_acc"]["mean"] * 100 for m in gm],
        [gr[m]["val_acc"]["std"] * 100 for m in gm],
        g_col,
        "Node Accuracy (%)",
        "E. NetworkX Scale-Free & Small-World Graphs",
        ylim_top=115,
    )

    # 6. Non-Stationary RL Post-Shift Settled Accuracy
    rl_a = data["benchmark_6_rl"]["contextual_reversals"]
    rm = ["StaticPolicyRL", "RecurrentRL_GRU", "RecurrentRL_LSTM", "MetaPhaseRL"]
    r_col = ["#999999", "#DD8452", "#E5AE38", "#55A868"]
    _bar_with_err(
        axes[1, 2],
        ["StaticPolicy", "GRU", "LSTM", "MetaPhaseRL"],
        [rl_a[m]["post_shift_settled"]["mean"] * 100 for m in rm],
        [rl_a[m]["post_shift_settled"]["std"] * 100 for m in rm],
        r_col,
        "Post-Shift Acc (%, ZERO Backprop)",
        "F. Non-Stationary RL Online Self-Healing",
        ylim_top=115,
    )

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_unified_overview.png"), bbox_inches="tight")
    plt.close(fig)


def plot_fig2_phase_diagram(data: Dict[str, Any], out_dir: str) -> None:
    pd = data["benchmark_7_phase_diagram"]
    pd_c = data.get("benchmark_7_phase_diagram_coupled")
    rhos = pd["rhos"]
    lambdas = pd["lambdas"]
    th_grid = pd["theory_grid"]
    emp_grid = pd["empirical_grid"]
    agreement = pd["theory_agreement"]
    sr = pd["spearman_r"]
    sp = pd["spearman_p"]

    op_to_int = {"local_kernel": 0, "ssm_linear": 1, "fast_weight_ttt": 2, "global_attn": 3}
    op_short = {"local_kernel": "Local", "ssm_linear": "SSM", "fast_weight_ttt": "TTT", "global_attn": "Attn"}
    cmap_colors = ["#66C2A5", "#64B5CD", "#8DA0CB", "#FC8D62"]
    cmap = ListedColormap(cmap_colors)

    if pd_c is not None:
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
        panels = [
            (axes[0, 0], th_grid, "A. Theorem 2 Variational Equilibrium Prediction"),
            (axes[0, 1], pd_c["empirical_grid"], f"B. Coupled DARTS (Kinetic Glass: Match={pd_c['theory_agreement']*100:.1f}%, r={pd_c['spearman_r']:.2f})"),
            (axes[1, 0], emp_grid, f"C. Decoupled Discrete Sampling (Match={agreement*100:.1f}%, r={sr:.2f})"),
        ]
        ax_scat = axes[1, 1]
    else:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
        panels = [
            (axes[0], th_grid, "A. Theorem 2 Variational Prediction"),
            (axes[1], emp_grid, f"B. Empirical Phase Map (Match = {agreement*100:.1f}%)"),
        ]
        ax_scat = axes[2]

    for ax, grid, title in panels:
        mat = np.array([[op_to_int[c] for c in row] for row in grid])
        ax.imshow(mat, cmap=cmap, vmin=0, vmax=3, aspect="auto", origin="lower")
        ax.set_xticks(range(len(lambdas)))
        ax.set_xticklabels([f"{l:.2f}" for l in lambdas])
        ax.set_yticks(range(len(rhos)))
        ax.set_yticklabels([f"{r:.2f}" for r in rhos])
        ax.set_xlabel(r"Metabolic Cost Penalty $\lambda$")
        ax.set_ylabel(r"Non-Local Demand $\rho$")
        ax.set_title(title)
        for i in range(len(rhos)):
            for j in range(len(lambdas)):
                lbl = op_short[grid[i][j]]
                mark = "" if grid is th_grid or (grid[i][j] == th_grid[i][j]) else "*"
                ax.text(j, i, f"{lbl}{mark}", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1A1A1A")

    # Scatter: Negative Free Energy vs Empirical Operator Probability
    if pd_c is not None:
        nfe_c = np.array(pd_c["neg_free_energies_flat"])
        ep_c = np.array(pd_c["emp_probs_flat"])
        ax_scat.scatter(nfe_c, ep_c, alpha=0.35, s=26, color="#999999", label=f"Coupled DARTS (r={pd_c['spearman_r']:.3f}, p={pd_c['spearman_p']:.1e})")

    nfe = np.array(pd["neg_free_energies_flat"])
    ep = np.array(pd["emp_probs_flat"])
    ax_scat.scatter(nfe, ep, alpha=0.72, s=36, color="#4C72B0", edgecolors="white", linewidth=0.4, label=f"Decoupled Discrete (r={sr:.3f}, p={sp:.1e})")
    if len(nfe) > 2:
        z = np.polyfit(nfe, ep, 1)
        xs = np.linspace(nfe.min(), nfe.max(), 50)
        ax_scat.plot(xs, np.polyval(z, xs), color="#C44E52", linewidth=2.2, linestyle="--")
    ax_scat.set_xlabel(r"Theorem 2 Score $-\mathcal{F}(\mathrm{op}; \rho, \lambda)$")
    ax_scat.set_ylabel("Empirical Operator Probability")
    ax_scat.set_title(f"D. Free Energy Predicts Phase (r={sr:.3f}, p={sp:.1e})")
    ax_scat.legend(frameon=False, fontsize=8.2, loc="upper left")

    patches = [
        mpatches.Patch(color=cmap_colors[0], label="Local Kernel (CNN / Conv)"),
        mpatches.Patch(color=cmap_colors[1], label="Gated Diagonal SSM (O(N))"),
        mpatches.Patch(color=cmap_colors[2], label="Fast-Weight TTT (O(N))"),
        mpatches.Patch(color=cmap_colors[3], label="Global Attention (O(N^2))"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(os.path.join(out_dir, "fig2_phase_diagram_theory.png"), bbox_inches="tight")
    plt.close(fig)


def plot_fig3_vision_and_pde(data: Dict[str, Any], out_dir: str) -> None:
    vis = data["benchmark_1_vision"]["models"]
    pde = data["benchmark_4_pde"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # Panel A: Vision Accuracy vs Latency Pareto
    ax = axes[0]
    v_styles = {
        "FixedCNN2D": ("#4C72B0", "o"),
        "MLPMixer": ("#937860", "s"),
        "FixedViT": ("#DD8452", "^"),
        "PureSSM": ("#64B5CD", "v"),
        "PureTTT": ("#8172B3", "P"),
        "MetaPhase": ("#55A868", "*"),
    }
    for m, (col, mk) in v_styles.items():
        lat = vis[m]["latency_ms"]["mean"]
        acc = vis[m]["val_acc"]["mean"] * 100.0
        sz = 240 if m == "MetaPhase" else 130
        ax.scatter(lat, acc, s=sz, color=col, marker=mk, edgecolors="black", linewidths=0.7, zorder=4)
        offs = {"PureSSM": (6, 6), "MetaPhase": (-6, -12)}.get(m, (5, 4))
        ha = "right" if m == "MetaPhase" else "left"
        ax.annotate(f"{m} ({acc:.1f}%)", (lat, acc), xytext=offs, textcoords="offset points", ha=ha, fontsize=8.0)
    ax.set_xlabel("Inference Latency (ms / 128 images)")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_title("A. Real Vision Accuracy-Efficiency Pareto")
    ax.set_xlim(left=0, right=max(vis[m]["latency_ms"]["mean"] for m in v_styles) * 1.35)

    # Panel B: Emergent Spatial Receptive Field
    ax2 = axes[1]
    sp = vis["MetaPhase"]["last_spatial_profile"]
    if sp:
        labels = ["r=0\n(Self)", "r=1\n(4-Nbr)", "r=sqrt(2)\n(Diag)", "r>=2\n(Distant)"]
        vals = [sp["r=0"], sp["r=1"], sp["r=1.41"], sp["r>=2"]]
    else:
        labels = ["r=0", "r=1", "r=1.41", "r>=2"]
        vals = [0.0, 0.0, 0.0, 0.0]
    bars = ax2.bar(range(4), vals, width=0.5, color=["#2E7D32", "#43A047", "#81C784", "#CFD8DC"], edgecolor="white")
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + max(vals + [0.01]) * 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(range(4))
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, max(vals + [0.1]) * 1.25)
    ax2.set_ylabel("Mean Kernel Weight")
    ax2.set_title("B. Emergent Spatial Kernel Decay (Vision)")

    # Panel C: 1D Burgers PDE Final Step (t=5) Shock-Wave Profile
    ax3 = axes[2]
    true_final = np.array(pde["sample_true_traj"][-1])
    x_grid = np.linspace(0, 2 * np.pi, len(true_final), endpoint=False)
    ax3.plot(x_grid, true_final, color="black", linewidth=2.5, label="Exact PDE (t=5)")
    for m, col, ls in [
        ("MetaPhase", "#55A868", "--"),
        ("StandardTransformer", "#DD8452", ":"),
        ("FixedConv1D", "#4C72B0", "-."),
    ]:
        pred_final = np.array(pde["sample_pred_trajs"][m][-1])
        ax3.plot(x_grid, pred_final, color=col, linestyle=ls, linewidth=1.8, label=m)
    ax3.set_xlabel("Spatial Coordinate x")
    ax3.set_ylabel("u(x, t=5)")
    ax3.set_title("C. Burgers PDE 5-Step Autoregressive Rollout")
    ax3.legend(frameon=False, fontsize=8.0)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_real_vision_and_pde.png"), bbox_inches="tight")
    plt.close(fig)


def plot_fig4_sequence(data: Dict[str, Any], out_dir: str) -> None:
    seq = data["benchmark_3_sequence"]["models"]
    scaling = data["benchmark_3_sequence"]["scaling"]
    clm = data["benchmark_2_code_lm"]["models"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # Panel A: Law 4 Multi-Seed MQAR Curves
    ax = axes[0]
    styles = {
        "StandardTransformer": ("#4C72B0", "-", "o"),
        "MetaPhase_Law34": ("#55A868", "-", "s"),
        "NaivePruned_NoLaw4": ("#C44E52", "--", "x"),
        "PureTTT": ("#8172B3", "-.", "^"),
        "PureSSM": ("#64B5CD", ":", "v"),
    }
    for m, (col, ls, mk) in styles.items():
        curve = seq[m]["curve"]
        st = [c["step"] for c in curve]
        mn = np.array([c["mqar_acc"]["mean"] * 100.0 for c in curve])
        sd = np.array([c["mqar_acc"]["std"] * 100.0 for c in curve])
        ax.plot(st, mn, color=col, linestyle=ls, marker=mk, linewidth=2.0, label=m)
        ax.fill_between(st, np.clip(mn - sd, 0, 100), np.clip(mn + sd, 0, 100), color=col, alpha=0.14)
    ax.axvline(450, color="gray", linestyle=":", linewidth=1.2)
    ax.text(456, 12, "Compile (t=450)", fontsize=8.0, color="#444444")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("MQAR Recall Accuracy (%)")
    ax.set_ylim(-2, 108)
    ax.set_title("A. Law 4 Anti-Hijacking Learning Curves (3 Seeds)")
    ax.legend(frameon=False, fontsize=7.8, loc="upper left")

    # Panel B: Law 3 Scaling L=64..2048
    ax2 = axes[1]
    lengths = sorted(int(k) for k in scaling["StandardTransformer"].keys())
    for m, (col, ls, mk) in styles.items():
        lats = [scaling[m][str(L)] for L in lengths]
        mq = seq[m]["mqar_acc"]["mean"] * 100.0
        ax2.plot(lengths, lats, color=col, linestyle=ls, marker=mk, linewidth=2.0, label=f"{m} ({mq:.0f}%)")
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks(lengths)
    ax2.set_xticklabels([str(L) for L in lengths])
    ax2.set_xlabel("Sequence Length N (batch=8)")
    ax2.set_ylabel("Forward Latency (ms, log)")
    ax2.set_title("B. Law 3 Full Compilation Scaling (L=64..2048)")
    ax2.legend(frameon=False, fontsize=7.5, loc="upper left")

    # Panel C: Real Python Code LM BPC vs Latency
    ax3 = axes[2]
    cm = ["StandardTransformer", "PureConv1D", "PureSSM", "PureTTT", "MetaPhase"]
    cc = ["#4C72B0", "#66C2A5", "#64B5CD", "#8172B3", "#55A868"]
    for m, col in zip(cm, cc):
        lat = clm[m]["latency_ms"]["mean"]
        bpc = clm[m]["bpc"]["mean"]
        ax3.scatter(lat, bpc, s=180 if m == "MetaPhase" else 130, color=col, edgecolors="black", linewidths=0.7, zorder=4)
        ax3.annotate(f"{m}\n({bpc:.2f} bpc)", (lat, bpc), xytext=(5, 3), textcoords="offset points", fontsize=8.0)
    ax3.set_xlabel("Latency (ms / 64 seqs, lower=faster)")
    ax3.set_ylabel("Bits per Character (lower=better)")
    ax3.set_title("C. Real Python Code LM Trade-off")
    ax3.set_xlim(left=0, right=max(clm[m]["latency_ms"]["mean"] for m in cm) * 1.38)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig4_sequence_law3_law4.png"), bbox_inches="tight")
    plt.close(fig)


def plot_fig5_graph_and_emergence(data: Dict[str, Any], out_dir: str) -> None:
    gr = data["benchmark_5_graph"]["models"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))

    # Panel A: Graph Accuracy vs Latency
    ax = axes[0]
    gm = ["FixedGCN", "MLPMixer", "FixedGraphTransformer", "PureSSM", "MetaPhase"]
    gc = ["#4C72B0", "#937860", "#DD8452", "#64B5CD", "#55A868"]
    for m, col in zip(gm, gc):
        lat = gr[m]["latency_ms"]["mean"]
        acc = gr[m]["val_acc"]["mean"] * 100.0
        ax.scatter(lat, acc, s=200 if m == "MetaPhase" else 140, color=col, edgecolors="black", linewidths=0.7, zorder=4)
        offs = {"FixedGraphTransformer": (0, 10), "MLPMixer": (0, -14), "PureSSM": (6, -12), "MetaPhase": (6, -10)}.get(m, (5, 4))
        ha = "center" if m in ("FixedGraphTransformer", "MLPMixer") else "left"
        ax.annotate(f"{m} ({acc:.1f}%)", (lat, acc), xytext=offs, textcoords="offset points", ha=ha, fontsize=8.2)
    ax.set_xlabel("Inference Latency (ms / 128 graphs)")
    ax.set_ylabel("Node Classification Accuracy (%)")
    ax.set_title("A. NetworkX BA+WS Graph: Local + Global Hub")
    ax.set_xlim(left=0, right=max(gr[m]["latency_ms"]["mean"] for m in gm) * 1.38)
    ax.set_ylim(40, 108)

    # Panel B: Cross-Domain Discovered Architecture Summary Matrix
    ax2 = axes[1]
    domains = [
        ("Vision (Real)", data["benchmark_1_vision"]["models"]["MetaPhase"]["last_arch"]["layers"]),
        ("Code LM (Real)", data["benchmark_2_code_lm"]["models"]["MetaPhase"]["last_arch"]["layers"]),
        ("MQAR Sequence", data["benchmark_3_sequence"]["models"]["MetaPhase_Law34"]["last_arch"]["layers"]),
        ("Burgers PDE", data["benchmark_4_pde"]["models"]["MetaPhase"]["last_arch"]["layers"]),
        ("NetworkX Graph", data["benchmark_5_graph"]["models"]["MetaPhase"]["last_arch"]["layers"]),
    ]
    op_map = {"local_kernel": 0, "ssm_linear": 1, "fast_weight_ttt": 2, "global_attn": 3, "identity": 4}
    short_op = {"local_kernel": "Local", "ssm_linear": "SSM", "fast_weight_ttt": "TTT", "global_attn": "Attn", "identity": "Id"}
    short_act = {"gelu": "G", "silu": "S", "relu": "R", "tanh": "T", "identity": "I"}
    cmap_d = ListedColormap(["#66C2A5", "#64B5CD", "#8DA0CB", "#FC8D62", "#E5C494"])

    mat = np.zeros((len(domains), 3))
    for i, (_, layers) in enumerate(domains):
        for j in range(3):
            mat[i, j] = op_map[layers[j]["op_winner"]]

    ax2.imshow(mat, cmap=cmap_d, vmin=0, vmax=4, aspect="auto")
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(["Layer 0", "Layer 1", "Layer 2"])
    ax2.set_yticks(range(len(domains)))
    ax2.set_yticklabels([d[0] for d in domains])
    ax2.set_title("B. Self-Selected Operators & Activations Across 5 Domains")
    for i, (_, layers) in enumerate(domains):
        for j in range(3):
            op = short_op[layers[j]["op_winner"]]
            act = short_act[layers[j]["act_winner"]]
            n1 = layers[j]["norm1_winner"][:3].upper()
            ax2.text(j, i, f"{op}\n({act}/{n1})", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1A1A1A")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig5_graph_and_emergence.png"), bbox_inches="tight")
    plt.close(fig)


def plot_fig6_rl(data: Dict[str, Any], out_dir: str) -> None:
    rl_a = data["benchmark_6_rl"]["contextual_reversals"]
    rl_b = data["benchmark_6_rl"]["cartpole_polarity_flip"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # Panel A: Contextual Reversals (3 seeds mean +/- std)
    ax = axes[0]
    t = np.arange(72)
    styles = {
        "StaticPolicyRL": "#999999",
        "RecurrentRL_GRU": "#DD8452",
        "RecurrentRL_LSTM": "#E5AE38",
        "MetaPhaseRL": "#55A868",
    }
    for m, col in styles.items():
        mn = np.array(rl_a[m]["mean_step_rewards"]) * 100.0
        sd = np.array(rl_a[m]["std_step_rewards"]) * 100.0
        ax.plot(t, mn, color=col, linewidth=2.0, label=f"{m} ({rl_a[m]['mean_reward']['mean']*100:.1f}%)")
        ax.fill_between(t, np.clip(mn - sd, 0, 100), np.clip(mn + sd, 0, 100), color=col, alpha=0.14)
    ax.axvline(24, color="#C44E52", linestyle="--", linewidth=1.2)
    ax.axvline(48, color="#C44E52", linestyle="--", linewidth=1.2)
    ax.text(24.7, 94, "Shift 1", color="#C44E52", fontsize=8.0, fontweight="bold")
    ax.text(48.7, 94, "Shift 2", color="#C44E52", fontsize=8.0, fontweight="bold")
    ax.axhline(25, color="gray", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Step (ZERO Backprop at Test Time)")
    ax.set_ylabel("Step Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("A. Non-Stationary RL Self-Healing (3 Seeds)")
    ax.legend(frameon=False, fontsize=7.6, loc="lower right")

    # Panel B: Plastic Weight Norm Trajectory
    ax2 = axes[1]
    ax2.plot(t, rl_a["MetaPhaseRL"]["mean_state_norms"], color="#55A868", linewidth=2.2, label="MetaPhaseRL ||W_t||_F")
    ax2.plot(t, rl_a["RecurrentRL_GRU"]["mean_state_norms"], color="#DD8452", linewidth=1.8, linestyle="--", label="GRU ||h_t||_2")
    ax2.plot(t, rl_a["RecurrentRL_LSTM"]["mean_state_norms"], color="#E5AE38", linewidth=1.8, linestyle=":", label="LSTM ||h_t||_2")
    ax2.axvline(24, color="#C44E52", linestyle="--", linewidth=1.2)
    ax2.axvline(48, color="#C44E52", linestyle="--", linewidth=1.2)
    ax2.set_xlabel("Environment Step")
    ax2.set_ylabel("Internal State / Fast-Weight Norm")
    ax2.set_title("B. Online Plasticity Norm Dynamics")
    ax2.legend(frameon=False, fontsize=8.0, loc="lower right")

    # Panel C: Real Gymnasium CartPole Polarity Flip
    ax3 = axes[2]
    bm = ["StaticPolicyRL", "RecurrentRL_GRU", "MetaPhaseRL"]
    bc = ["#999999", "#DD8452", "#55A868"]
    lens = [rl_b[m]["mean_ep_len"]["mean"] for m in bm]
    lens_sd = [rl_b[m]["mean_ep_len"]["std"] for m in bm]
    _bar_with_err(
        ax3,
        ["StaticPolicy", "GRU", "MetaPhaseRL"],
        lens,
        lens_sd,
        bc,
        "Mean Episode Length (max=80)",
        "C. Gymnasium CartPole-v1 Polarity Flip",
        fmt="{:.1f}",
        ylim_top=92,
    )

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig6_rl_online_plasticity.png"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_style()
    out_dir = "results_metaphase"
    with open(os.path.join(out_dir, "suite_results.json"), "r", encoding="utf-8") as f:
        data = json.load(f)
    plot_fig1_unified_overview(data, out_dir)
    plot_fig2_phase_diagram(data, out_dir)
    plot_fig3_vision_and_pde(data, out_dir)
    plot_fig4_sequence(data, out_dir)
    plot_fig5_graph_and_emergence(data, out_dir)
    plot_fig6_rl(data, out_dir)
    print("Generated 6 Science-grade figures in results_metaphase/")


if __name__ == "__main__":
    main()
