"""Generate 6 Science-format Supplementary vector PDF figures (figS1.pdf - figS6.pdf) from real JSON suites."""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patches as patches
import matplotlib.ticker as ticker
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
NORM_ORDER = ["rmsnorm", "layernorm", "dyntanh", "identity"]
NORM_SHORT = {"rmsnorm": "RMS", "layernorm": "LN", "dyntanh": "DynT", "identity": "Id"}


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
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.2,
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
        }
    )


def despine(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, linestyle=":", linewidth=0.45, color="#D8DCE2", alpha=0.75)


def tag_panel(ax: plt.Axes, letter: str, x: float = -0.18, y: float = 1.08) -> None:
    ax.text(
        x, y, letter, transform=ax.transAxes,
        fontsize=9.5, fontweight="bold", va="top", ha="left", color="#1A1E24",
    )


def save_supp(fig: plt.Figure, name: str) -> None:
    out_dir = os.environ.get("METAPHASE_FIG_DIR", "figures")
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, name), format="pdf", dpi=300)
    plt.close(fig)


# ==============================================================================
# FIG S1 (2x3): All 5 rho Helmholtz Envelopes + Cross-Hardware Replication
# ==============================================================================


def build_figS1(gpu: Dict[str, Any], loc: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(7.2, 4.75))
    gs = GridSpec(2, 3, figure=fig, left=0.08, right=0.985, top=0.935, bottom=0.10, wspace=0.33, hspace=0.38)

    pd = gpu["phase_diagram_gpu"]
    ops4 = pd["ops4"]
    costs = pd["costs4"]
    pure = pd["pure_losses"]
    rhos = pd["rhos"]
    lam_grid = np.linspace(0.0, 3.25, 220)
    letters = ["a", "b", "c", "d", "e"]

    for idx_r, rho in enumerate(rhos):
        r, c = divmod(idx_r, 3)
        ax = fig.add_subplot(gs[r, c])
        despine(ax)
        r_str = str(rho)
        branches = []
        for op in ops4:
            L0 = float(pure[op][r_str])
            Ck = float(costs[op])
            F_vals = L0 + lam_grid * Ck
            branches.append(F_vals)
            ck = OP_COLOR_KEY[op]
            ax.plot(lam_grid, F_vals, color=PALETTE[ck][0], lw=1.15, label=OP_SHORT[op] if idx_r == 0 else None, zorder=3)

        F_mat = np.array(branches)
        F_env = F_mat.min(axis=0)
        winners = np.argmin(F_mat, axis=0)
        ax.plot(lam_grid, F_env, color="#1A1E24", lw=2.3, alpha=0.28, label="Envelope" if idx_r == 0 else None, zorder=2)

        # Mark first-order crossover points where winning operator changes
        cross_idxs = np.where(winners[1:] != winners[:-1])[0]
        for ci in cross_idxs:
            ax.axvline(float(lam_grid[ci]), color="#64748B", linestyle=":", lw=0.75, zorder=1)

        ymax = min(4.2, max(2.2, float(F_env.max()) * 1.38))
        ax.set_xlim(0.0, 3.25)
        ax.set_ylim(-0.08, ymax)
        ax.set_xticks([0, 0.8, 1.6, 2.4, 3.2])
        if idx_r == 0:
            ax.text(0.96, 0.92, rf"$\rho={rho:.2f}$", transform=ax.transAxes, ha="right", va="top", fontsize=7.0, style="italic", color="#333840")
        elif idx_r in (1, 2):
            ax.text(0.05, 0.93, rf"$\rho={rho:.2f}$", transform=ax.transAxes, ha="left", va="top", fontsize=7.0, style="italic", color="#333840")
        else:
            ax.text(0.96, 0.07, rf"$\rho={rho:.2f}$", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.0, style="italic", color="#333840")
        if r == 1:
            ax.set_xlabel(r"Metabolic Price $\lambda$")
        if c == 0:
            ax.set_ylabel(r"Free Energy $\mathcal{F}_k(\lambda)$")
        if idx_r == 0:
            ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.99), handlelength=1.0, fontsize=5.4, ncol=2, columnspacing=0.5)
        tag_panel(ax, letters[idx_r], -0.22, 1.09)

    # (f) Cross-Hardware Replication Dumbbell/Migration (RTX 4090 GPU vs Apple Silicon MPS)
    ax_f = fig.add_subplot(gs[1, 2])
    despine(ax_f, grid_axis="x")
    loc_d = loc["benchmark_7_phase_diagram"]
    loc_c = loc["benchmark_7_phase_diagram_coupled"]

    items = [
        ("MPS (r×100)", loc_c["spearman_r"] * 100.0, loc_d["spearman_r"] * 100.0, "sage"),
        ("GPU (r×100)", pd["coupled_spearman_r"] * 100.0, pd["discrete_spearman_r"] * 100.0, "cobalt"),
        ("MPS Agree.", loc_c["theory_agreement"] * 100.0, loc_d["theory_agreement"] * 100.0, "plum"),
        ("GPU Agree.", pd["coupled_agreement"] * 100.0, pd["discrete_agreement"] * 100.0, "terracotta"),
    ]
    for row_i, (lbl, x_c, x_d, ck) in enumerate(items):
        if row_i % 2 == 1:
            ax_f.axhspan(row_i - 0.44, row_i + 0.44, color="#F8FAFC", zorder=0)
        col = PALETTE[ck][0]
        ax_f.scatter([x_c], [row_i], facecolors="#FFFFFF", edgecolors=col, s=24, lw=1.0, zorder=4)
        ax_f.scatter([x_d], [row_i], facecolors=col, edgecolors=col, s=26, lw=1.0, zorder=4)
        ax_f.annotate("", xy=(x_d, row_i), xytext=(x_c, row_i), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.1, shrinkA=3.2, shrinkB=3.2), zorder=3)
        ax_f.text(x_d + 2.5, row_i, f"{x_d:.1f}", fontsize=5.8, va="center", color=col)

    h_c = ax_f.scatter([], [], facecolors="#FFFFFF", edgecolors="#333840", s=20, lw=0.9, label="Coupled")
    h_d = ax_f.scatter([], [], facecolors="#333840", edgecolors="#333840", s=20, lw=0.9, label="Decoupled")
    ax_f.legend(handles=[h_c, h_d], loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, handletextpad=0.3, columnspacing=0.6, fontsize=5.5)
    ax_f.set_xlim(5, 114)
    ax_f.set_ylim(-0.6, 3.6)
    ax_f.set_yticks(range(4))
    ax_f.set_yticklabels([it[0] for it in items], fontsize=6.2)
    ax_f.set_xlabel("Metric (%)")
    tag_panel(ax_f, "f", -0.32, 1.09)

    save_supp(fig, "figS1.pdf")


# ==============================================================================
# FIG S2 (2x6): 2D Gray-Scott Final Fields + Error Heatmaps + 1->10 Step Slopegraph
# ==============================================================================


def build_figS2(gpu: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(7.2, 4.35))
    gs = GridSpec(2, 6, figure=fig, left=0.055, right=0.935, top=0.915, bottom=0.11, wspace=0.22, hspace=0.40)

    pde = gpu["pde2d"]
    true_v = np.array(pde["true_final_v"], dtype=float)
    preds = pde["pred_final_v"]
    models = ["MetaPhase", "FixedCNN2D", "PureSSM", "FixedTransformer", "MLPMixer"]
    m_short = {"MetaPhase": "MetaPhase", "FixedCNN2D": "Conv2D", "PureSSM": "SSM", "FixedTransformer": "Transf.", "MLPMixer": "MLP-Mix"}

    all_fields = [true_v] + [np.array(preds[m], dtype=float) for m in models]
    vmin = float(min(f.min() for f in all_fields))
    vmax = float(max(f.max() for f in all_fields))
    errs = [np.abs(np.array(preds[m], dtype=float) - true_v) for m in models]
    emax = float(max(e.max() for e in errs))

    cmap_field = LinearSegmentedColormap.from_list("earth_field", ["#2E4057", "#6B8E9B", "#B8C99A", "#E5C17B"])
    cmap_err = LinearSegmentedColormap.from_list("earth_err", ["#F8FAFC", "#DEC285", "#D99B8A", "#A85846"])

    top_tags = ["a", "b", "c", "d", "e", "f"]
    top_names = ["Ground Truth", "MetaPhase", "Conv2D", "SSM", "Transf.", "MLP-Mix"]
    im_top = None
    for j in range(6):
        ax = fig.add_subplot(gs[0, j])
        im_top = ax.imshow(all_fields[j], cmap=cmap_field, vmin=vmin, vmax=vmax, origin="lower", aspect="equal")
        ax.set_xticks([0, 8, 15])
        ax.set_yticks([0, 8, 15] if j == 0 else [])
        ax.set_xlabel(top_names[j], fontsize=6.6)
        if j == 0:
            ax.set_ylabel("Y")
        tag_panel(ax, top_tags[j], -0.22 if j == 0 else -0.06, 1.18)

    # Colorbar for row 0
    cax0 = fig.add_axes([0.948, 0.56, 0.011, 0.34])
    cb0 = fig.colorbar(im_top, cax=cax0)
    cb0.ax.tick_params(labelsize=5.8)

    # Row 1: 5 error heatmaps (g..k) cleanly separated on left, colorbar at 0.728, slopegraph (l) on right at 0.855
    gs_err = GridSpec(1, 5, figure=fig, left=0.055, right=0.715, top=0.455, bottom=0.11, wspace=0.16)
    err_tags = ["g", "h", "i", "j", "k"]
    im_err = None
    for j in range(5):
        ax = fig.add_subplot(gs_err[0, j])
        im_err = ax.imshow(errs[j], cmap=cmap_err, vmin=0.0, vmax=emax, origin="lower", aspect="equal")
        ax.set_xticks([0, 8, 15])
        ax.set_yticks([0, 8, 15] if j == 0 else [])
        ax.set_xlabel(rf"$|\Delta v|$ {m_short[models[j]]}", fontsize=6.0)
        if j == 0:
            ax.set_ylabel("Y")
        tag_panel(ax, err_tags[j], -0.24 if j == 0 else -0.06, 1.18)

    cax1 = fig.add_axes([0.728, 0.145, 0.009, 0.275])
    cb1 = fig.colorbar(im_err, cax=cax1)
    cb1.ax.tick_params(labelsize=5.4)

    ax_l = fig.add_axes([0.848, 0.115, 0.135, 0.335])
    despine(ax_l)
    m_styles = [
        ("MetaPhase", "MP", "cobalt", "-*"),
        ("FixedCNN2D", "CNN", "plum", "-o"),
        ("PureSSM", "SSM", "sage", "--s"),
        ("FixedTransformer", "Trf", "terracotta", ":^"),
        ("MLPMixer", "Mix", "slate", "-.d"),
    ]
    for m, short, ck, fmt in m_styles:
        y1 = float(pde["models"][m]["mse_1step"]["mean"])
        y10 = float(pde["models"][m]["mse_10step"]["mean"])
        ax_l.plot([0, 1], [y1, y10], fmt, color=PALETTE[ck][0], markersize=4.5 if m == "MetaPhase" else 3.2, lw=1.25 if m == "MetaPhase" else 0.95, label=short)
    ax_l.set_yscale("log")
    ax_l.set_xlim(-0.18, 1.18)
    ax_l.set_ylim(2e-6, 9e-2)
    ax_l.set_xticks([0, 1])
    ax_l.set_xticklabels(["1s", "10s"], fontsize=6.5)
    ax_l.set_ylabel("MSE", labelpad=1)
    ax_l.legend(loc="upper left", handlelength=1.0, fontsize=5.1, borderpad=0.1)
    tag_panel(ax_l, "l", -0.36, 1.16)

    save_supp(fig, "figS2.pdf")


# ==============================================================================
# FIG S3 (2x3): Code LM PPL Scaling, Speedup Ratio vs L, & Cortical Depth-Span
# ==============================================================================


def build_figS3(gpu: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(7.2, 4.95))
    gs = GridSpec(2, 3, figure=fig, left=0.085, right=0.985, top=0.94, bottom=0.10, wspace=0.34, hspace=0.38)

    lm = gpu["lm_scaling"]
    scales_dict = lm["scales"]
    scale_order = ["Small_2.5M", "Medium_9M", "Large_26M"]
    lm_styles = [
        ("MetaPhase", "MetaPhase", "cobalt", "-", "*"),
        ("StandardTransformer", "Transformer", "terracotta", "--", "s"),
        ("PureSSM", "PureSSM", "sage", "-.", "^"),
        ("PureTTT", "PureTTT", "ochre", ":", "o"),
    ]

    # (a) Validation Perplexity vs Parameter Scale
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a)
    for m, lbl, ck, ls, mk in lm_styles:
        xs = [scales_dict[s][m]["params"] / 1e6 for s in scale_order]
        ys = [scales_dict[s][m]["ppl"] for s in scale_order]
        ax_a.plot(xs, ys, linestyle=ls, marker=mk, markersize=4.8 if m == "MetaPhase" else 3.6, color=PALETTE[ck][0], lw=1.3 if m == "MetaPhase" else 1.0, label=lbl)
    ax_a.set_xscale("log")
    ax_a.set_xticks([3, 9, 26])
    ax_a.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    ax_a.set_ylim(2.6, 4.0)
    ax_a.set_xlabel("Parameters (M)")
    ax_a.set_ylabel("Validation PPL")
    ax_a.legend(loc="upper right", handlelength=1.15, fontsize=5.6)
    tag_panel(ax_a, "a", -0.24, 1.09)

    # (b) 26M Forward Latency (ms) across L=128..4096
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b)
    Ls = [128, 256, 512, 1024, 2048, 4096]
    ls_lm = lm["length_scaling"]
    for m, lbl, ck, ls, mk in lm_styles:
        ys = [ls_lm[m][str(L)]["latency_ms"] for L in Ls]
        ax_b.plot(Ls, ys, linestyle=ls, marker=mk, markersize=4.5 if m == "MetaPhase" else 3.4, color=PALETTE[ck][0], lw=1.3 if m == "MetaPhase" else 1.0, label=lbl)
    ax_b.set_xscale("log", base=2)
    ax_b.set_yscale("log")
    ax_b.set_xticks([128, 512, 2048, 4096])
    ax_b.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    ax_b.set_xlabel("Context Length L")
    ax_b.set_ylabel("Forward Latency (ms)")
    tag_panel(ax_b, "b", -0.24, 1.09)

    # (c) Speedup over StandardTransformer vs Context Length L
    ax_c = fig.add_subplot(gs[0, 2])
    despine(ax_c)
    ax_c.axhline(1.0, color="#64748B", linestyle="--", lw=0.8, zorder=1)
    for m, lbl, ck, ls, mk in lm_styles:
        if m == "StandardTransformer":
            continue
        ys = [ls_lm["StandardTransformer"][str(L)]["latency_ms"] / ls_lm[m][str(L)]["latency_ms"] for L in Ls]
        ax_c.plot(Ls, ys, linestyle=ls, marker=mk, markersize=4.8 if m == "MetaPhase" else 3.4, color=PALETTE[ck][0], lw=1.35 if m == "MetaPhase" else 1.0, label=lbl, zorder=4 if m == "MetaPhase" else 3)
    ax_c.set_xscale("log", base=2)
    ax_c.set_xticks([128, 512, 2048, 4096])
    ax_c.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    ax_c.set_ylim(0.1, 3.25)
    ax_c.text(4096, 2.95, "2.85x", ha="right", va="bottom", fontsize=6.2, color=PALETTE["cobalt"][0])
    ax_c.set_xlabel("Context Length L")
    ax_c.set_ylabel("Speedup vs. Transf.")
    ax_c.legend(loc="upper left", handlelength=1.15, fontsize=5.6)
    tag_panel(ax_c, "c", -0.24, 1.09)

    # (d, e, f) Cortical Alignment: Expected Receptive-Field Span across Depth z
    ca = gpu["cortical_alignment"]
    specs_ca = [
        ("cifar10_6L", "d", "CIFAR-10 (6L)"),
        ("cifar100_6L", "e", "CIFAR-100 (6L)"),
        ("lm_large_10L", "f", "Code LM (10L)"),
    ]
    for col_i, (key, tag, tag_txt) in enumerate(specs_ca):
        ax = fig.add_subplot(gs[1, col_i])
        despine(ax)
        d = ca[key]
        zs = np.array(d["depths"], dtype=float)
        spans = np.array(d["expected_spans"], dtype=float)
        wins = d["winners"]
        ax.plot(zs, spans, color="#94A3B8", lw=1.0, zorder=2)
        for z_i, sp_i, w_i in zip(zs, spans, wins):
            ck = OP_COLOR_KEY[w_i]
            ax.scatter([z_i], [sp_i], s=42, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], linewidths=0.9, zorder=4)
            ax.text(z_i, sp_i + 0.036, OP_CODE[w_i], ha="center", va="bottom", fontsize=5.8, color=PALETTE[ck][0])
        ax.set_xlim(-0.08, 1.08)
        ax.set_ylim(0.20, 0.85)
        ax.set_xlabel("Normalized Depth z")
        if col_i == 0:
            ax.set_ylabel("Expected Span")
        ax.text(0.04, 0.94, f"{tag_txt}\n" + rf"$r={d['spearman_depth_r']:.2f}$", transform=ax.transAxes, ha="left", va="top", fontsize=6.2, color="#333840")
        tag_panel(ax, tag, -0.24 if col_i == 0 else -0.20, 1.09)

    save_supp(fig, "figS3.pdf")


# ==============================================================================
# FIG S4 (2x3): Cross-Domain Layer Weights, Cross-Layer Routers, Norm Asymmetry
# ==============================================================================


def build_figS4(gpu: Dict[str, Any], loc: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(7.2, 5.05))
    gs = GridSpec(2, 3, figure=fig, left=0.08, right=0.985, top=0.925, bottom=0.10, wspace=0.33, hspace=0.40)

    def plot_stream(ax: plt.Axes, layers: List[Dict[str, Any]], x_labels: List[str], add_legend: bool = False) -> None:
        despine(ax)
        xs = np.arange(len(layers))
        stacks = np.array([[float(l["op_probs"][k]) * 100.0 for l in layers] for k in range(len(OP_ORDER))])
        ax.stackplot(
            xs, stacks,
            colors=[PALETTE[OP_COLOR_KEY[op]][1] for op in OP_ORDER],
            edgecolor="#FFFFFF", linewidth=0.7,
            labels=[OP_SHORT[op] for op in OP_ORDER] if add_legend else [],
        )
        ax.set_xlim(0, len(layers) - 1)
        ax.set_ylim(0, 100)
        ax.set_xticks(xs)
        ax.set_xticklabels(x_labels, fontsize=6.0)

    # (a) 2D Gray-Scott PDE (4L) operator stream
    ax_a = fig.add_subplot(gs[0, 0])
    l_pde = gpu["pde2d"]["models"]["MetaPhase"]["last_arch"]["layers"]
    plot_stream(ax_a, l_pde, [f"L{i}" for i in range(4)], add_legend=True)
    ax_a.set_ylabel("Op Wt (%)")
    ax_a.legend(loc="upper center", bbox_to_anchor=(1.15, 1.24), ncol=5, handlelength=0.9, columnspacing=0.6, fontsize=5.8)
    ax_a.text(0.5, 0.14, "2D Gray-Scott", transform=ax_a.transAxes, ha="center", va="center", fontsize=6.2, style="italic", color="#1A1E24")
    tag_panel(ax_a, "a", -0.24, 1.12)

    # (b) NetworkX BA+WS Graph (3L) operator stream highlighting L0 Identity pruning
    ax_b = fig.add_subplot(gs[0, 1])
    l_gr = loc["benchmark_5_graph"]["models"]["MetaPhase"]["last_arch"]["layers"]
    plot_stream(ax_b, l_gr, [f"L{i}" for i in range(3)])
    ax_b.text(0.08, 0.55, "87.3% Id", transform=ax_b.transAxes, fontsize=5.8, color="#1A1E24")
    ax_b.text(0.5, 0.92, "BA+WS Graph", transform=ax_b.transAxes, ha="center", va="top", fontsize=6.2, style="italic", color="#1A1E24")
    tag_panel(ax_b, "b", -0.20, 1.12)

    # (c) Small_2.5M (6L) & Medium_9M (8L) LM operator probability streams stacked cleanly via subgridspec
    gs_c = gs[0, 2].subgridspec(2, 1, hspace=0.28)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    l_sm = gpu["lm_scaling"]["scales"]["Small_2.5M"]["MetaPhase"]["arch"]["layers"]
    plot_stream(ax_c1, l_sm, [f"L{i}" for i in range(6)])
    ax_c1.set_yticks([0, 50, 100])
    ax_c1.text(0.96, 0.88, "LM 2.8M", transform=ax_c1.transAxes, ha="right", va="top", fontsize=5.8, style="italic")
    tag_panel(ax_c1, "c", -0.22, 1.24)

    ax_c2 = fig.add_subplot(gs_c[1, 0])
    l_md = gpu["lm_scaling"]["scales"]["Medium_9M"]["MetaPhase"]["arch"]["layers"]
    plot_stream(ax_c2, l_md, [f"L{i}" for i in range(8)])
    ax_c2.set_yticks([0, 50, 100])
    ax_c2.text(0.96, 0.88, "LM 8.7M", transform=ax_c2.transAxes, ha="right", va="top", fontsize=5.8, style="italic")

    # Helper to draw lower-triangular router matrix
    cmap_rt = LinearSegmentedColormap.from_list("router_blue", ["#F8FAFC", "#C9DAEA", "#7A9DC2", "#3B5374"])

    def plot_router(ax: plt.Axes, layers: List[Dict[str, Any]], tag: str, font_sz: float) -> None:
        nL = len(layers)
        mat = np.full((nL, nL), np.nan)
        for i, l in enumerate(layers):
            rw = l["router_weights"]
            for j, val in enumerate(rw):
                mat[i, j] = float(val)
        ax.imshow(mat, cmap=cmap_rt, vmin=0.0, vmax=1.0, aspect="equal", origin="upper")
        for g in np.arange(-0.5, nL + 0.5, 1.0):
            ax.axvline(g, color="#FFFFFF", lw=0.7)
            ax.axhline(g, color="#FFFFFF", lw=0.7)
        for i in range(nL):
            for j in range(i + 1):
                val = mat[i, j]
                txt_col = "#FFFFFF" if val >= 0.55 else "#1A1E24"
                ax.text(j, i, f"{val:.2f}".lstrip("0") if val < 1.0 else "1.0", ha="center", va="center", fontsize=font_sz, color=txt_col)
        ax.set_xticks(range(nL))
        ax.set_yticks(range(nL))
        ax.set_xticklabels([f"S{j}" for j in range(nL)], fontsize=5.4)
        ax.set_yticklabels([f"L{i}" for i in range(nL)], fontsize=5.4)
        ax.set_xlabel("Source Stream")
        ax.set_ylabel("Target Layer")
        tag_panel(ax, tag, -0.24, 1.09)

    # (d) CIFAR-100 6x6 Residual Router Matrix
    ax_d = fig.add_subplot(gs[1, 0])
    plot_router(ax_d, gpu["cifar100"]["_metaphase_arch"]["layers"], "d", 5.2)

    # (e) Large_26M LM 10x10 Residual Router Matrix
    ax_e = fig.add_subplot(gs[1, 1])
    plot_router(ax_e, gpu["lm_scaling"]["scales"]["Large_26M"]["MetaPhase"]["arch"]["layers"], "e", 4.1)

    # (f) Normalization Specialization Matrix (Pre-Mixer norm1 vs Pre-FFN norm2 across 5 domains)
    ax_f = fig.add_subplot(gs[1, 2])
    despine(ax_f, grid_axis="none")
    doms = [
        ("C10 (6L)", gpu["cifar10"]["_metaphase_arch"]["layers"]),
        ("C100 (6L)", gpu["cifar100"]["_metaphase_arch"]["layers"]),
        ("LM26M (10L)", gpu["lm_scaling"]["scales"]["Large_26M"]["MetaPhase"]["arch"]["layers"]),
        ("PDE2D (4L)", gpu["pde2d"]["models"]["MetaPhase"]["last_arch"]["layers"]),
        ("Graph (3L)", loc["benchmark_5_graph"]["models"]["MetaPhase"]["last_arch"]["layers"]),
    ]
    # 5 rows x 8 cols (4 norms for norm1 | 4 norms for norm2)
    mat_n = np.zeros((len(doms), 8), dtype=int)
    for r_i, (_, lays) in enumerate(doms):
        for l in lays:
            mat_n[r_i, NORM_ORDER.index(l["norm1_winner"])] += 1
            mat_n[r_i, 4 + NORM_ORDER.index(l["norm2_winner"])] += 1
    cmap_n = LinearSegmentedColormap.from_list("norm_sage", ["#F8FAFC", "#CBE0D3", "#7AA68D", "#3B5374"])
    ax_f.imshow(mat_n, cmap=cmap_n, vmin=0, vmax=9, aspect="auto", origin="upper")
    for xg in np.arange(-0.5, 8.5, 1.0):
        ax_f.axvline(xg, color="#FFFFFF", lw=1.0)
    for yg in np.arange(-0.5, 5.5, 1.0):
        ax_f.axhline(yg, color="#FFFFFF", lw=1.0)
    ax_f.axvline(3.5, color="#1A1E24", lw=1.1, linestyle="--")
    for r_i in range(len(doms)):
        for c_i in range(8):
            val = mat_n[r_i, c_i]
            if val > 0:
                ax_f.text(c_i, r_i, str(val), ha="center", va="center", fontsize=6.0, color="#FFFFFF" if val >= 6 else "#1A1E24")
    ax_f.set_xticks(range(8))
    ax_f.set_xticklabels(["RMS", "LN", "DT", "Id"] * 2, fontsize=5.3)
    ax_f.set_yticks(range(len(doms)))
    ax_f.set_yticklabels([d[0] for d in doms], fontsize=5.8)
    ax_f.text(1.5, -0.78, "Pre-Mixer (norm1)", ha="center", va="bottom", fontsize=6.0, color="#333840")
    ax_f.text(5.5, -0.78, "Pre-FFN (norm2)", ha="center", va="bottom", fontsize=6.0, color="#333840")
    tag_panel(ax_f, "f", -0.26, 1.12)

    save_supp(fig, "figS4.pdf")


# ==============================================================================
# FIG S5 (2x3): Phase 1 Ablation, Seq2Seq Matrix, MQAR Seeds, Wall-Time, Patch Vision, 1D PDE
# ==============================================================================


def build_figS5(gpu: Dict[str, Any], loc: Dict[str, Any], p1: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(7.2, 4.95))
    gs = GridSpec(2, 3, figure=fig, left=0.085, right=0.985, top=0.935, bottom=0.10, wspace=0.35, hspace=0.40)

    # (a) Phase 1 Component Ablation: Params (k) vs Val Loss
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a, grid_axis="both")
    ab = p1["exp3_ablation"]
    ab_list = [
        ("FixedBaseline", "Fixed", "slate", (6, 4)),
        ("+LearnableAct", "+Act", "ochre", (7, -6)),
        ("+LearnableNorm", "+Norm", "sage", (6, -5)),
        ("+LearnableTopo", "+Topo", "plum", (6, 4)),
        ("+DenseMixer", "+Dense", "terracotta", (-6, -9)),
        ("+SelfEvolvingPruned", "Pruned", "cobalt", (6, 5)),
    ]
    for m, lbl, ck, (dx, dy) in ab_list:
        px = ab[m]["total_params"] / 1e3
        ly = ab[m]["val_loss"]
        ax_a.scatter([px], [ly], s=42 if "Pruned" in m else 24, marker="*" if "Pruned" in m else "o", facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], linewidths=0.9, zorder=4)
        ax_a.annotate(lbl, (px, ly), xytext=(dx, dy), textcoords="offset points", fontsize=5.6, color=PALETTE[ck][0])
    ax_a.set_xlim(490, 865)
    ax_a.set_ylim(1.4958, 1.5003)
    ax_a.set_xlabel("Parameters (k)")
    ax_a.set_ylabel("Validation Loss")
    tag_panel(ax_a, "a", -0.26, 1.09)

    # (b) Multi-Skill Seq2Seq Accuracy Matrix
    ax_b = fig.add_subplot(gs[0, 1])
    s2s = p1["exp1_seq2seq"]
    mods_s = ["StandardTransformer", "AllLearnableDense", "SelfEvolvingPruned", "PureTTTDelta"]
    m_lbls = ["Transf.", "Dense", "Pruned", "PureTTT"]
    skills = ["COPY", "REVERSE", "LOCAL_SWAP", "KV_LOOKUP"]
    sk_lbls = ["Copy", "Rev.", "Swap", "KV"]
    mat_s = np.array([[s2s[m]["per_skill"][sk]["token_acc"] * 100.0 for sk in skills] for m in mods_s])
    cmap_s = LinearSegmentedColormap.from_list("seq_tint", ["#F7E8E3", "#DEC285", "#9ABFA9", "#3B5374"])
    ax_b.imshow(mat_s, cmap=cmap_s, vmin=0.0, vmax=100.0, aspect="auto", origin="upper")
    for xg in np.arange(-0.5, 4.5, 1.0):
        ax_b.axvline(xg, color="#FFFFFF", lw=1.0)
    for yg in np.arange(-0.5, 4.5, 1.0):
        ax_b.axhline(yg, color="#FFFFFF", lw=1.0)
    for i in range(4):
        for j in range(4):
            val = mat_s[i, j]
            ax_b.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=6.0, color="#FFFFFF" if val >= 80 else "#1A1E24")
    ax_b.set_xticks(range(4))
    ax_b.set_xticklabels(sk_lbls, fontsize=6.2)
    ax_b.set_yticks(range(4))
    ax_b.set_yticklabels(m_lbls, fontsize=6.0)
    ax_b.set_xlabel("Seq2Seq Skill Accuracy (%)")
    tag_panel(ax_b, "b", -0.26, 1.09)

    # (c) Multi-Seed MQAR Individual Seed Stability Strip
    ax_c = fig.add_subplot(gs[0, 2])
    despine(ax_c, grid_axis="x")
    mq = gpu["mqar_gpu"]["models"]
    mq_mods = ["MetaPhase_Law34", "StandardTransformer", "PureTTT", "PureConv1D", "PureSSM", "NaivePruned_NoLaw4"]
    mq_lbls = ["MP-L34", "Transf.", "TTT", "Conv1D", "SSM", "Naive"]
    mq_cols = ["cobalt", "terracotta", "ochre", "plum", "sage", "slate"]
    for row_i, (m, ck) in enumerate(zip(reversed(mq_mods), reversed(mq_cols))):
        if row_i % 2 == 1:
            ax_c.axhspan(row_i - 0.44, row_i + 0.44, color="#F8FAFC", zorder=0)
        mu = mq[m]["mqar_acc"]["mean"] * 100.0
        sd = mq[m]["mqar_acc"]["std"] * 100.0
        vals = [v * 100.0 for v in mq[m]["mqar_acc"]["values"]]
        ax_c.errorbar([mu], [row_i], xerr=[sd], fmt="none", ecolor="#333840", elinewidth=0.85, capsize=2.0, zorder=3)
        ax_c.scatter([mu], [row_i], s=42 if m == "MetaPhase_Law34" else 22, marker="*" if m == "MetaPhase_Law34" else "o", facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], linewidths=0.85, zorder=4)
        ax_c.scatter(vals, [row_i - 0.16, row_i, row_i + 0.16][:len(vals)], s=7, color="#1A1E24", alpha=0.55, zorder=5)
    ax_c.set_xlim(-5, 112)
    ax_c.set_ylim(-0.6, 5.6)
    ax_c.set_yticks(range(6))
    ax_c.set_yticklabels(list(reversed(mq_lbls)), fontsize=5.8)
    ax_c.set_xlabel("MQAR Recall (%)")
    tag_panel(ax_c, "c", -0.26, 1.09)

    # (d) CIFAR-10 (filled) & CIFAR-100 (open) Wall-Clock Training Time vs Accuracy
    ax_d = fig.add_subplot(gs[1, 0])
    despine(ax_d, grid_axis="both")
    vis_m = [
        ("MetaPhase", "MP", "cobalt", -14, 4),
        ("FixedCNN_ConvNeXt", "CNN", "plum", 6, -4),
        ("MLPMixer", "Mix", "slate", 8, 2),
        ("PureSSM", "SSM", "sage", 7, -6),
        ("PureTTT", "TTT", "ochre", -14, 5),
        ("FixedViT", "ViT", "terracotta", 8, 0),
    ]
    c10, c100 = gpu["cifar10"]["models"], gpu["cifar100"]["models"]
    for m, short, ck, dx, dy in vis_m:
        t10, a10 = c10[m]["train_time_s"], c10[m]["test_acc"] * 100.0
        t100, a100 = c100[m]["train_time_s"], c100[m]["test_acc"] * 100.0
        ax_d.plot([t10, t100], [a10, a100], color=PALETTE[ck][1], lw=0.9, zorder=2)
        ax_d.scatter([t10], [a10], s=36 if m == "MetaPhase" else 20, marker="*" if m == "MetaPhase" else "o", color=PALETTE[ck][0], zorder=4)
        ax_d.scatter([t100], [a100], s=26 if m == "MetaPhase" else 18, marker="*" if m == "MetaPhase" else "o", facecolors="#FFFFFF", edgecolors=PALETTE[ck][0], linewidths=1.0, zorder=4)
        ax_d.annotate(short, (t10, a10), xytext=(dx, dy), textcoords="offset points", fontsize=5.6, color=PALETTE[ck][0])
    ax_d.set_xlim(50, 560)
    ax_d.set_ylim(34, 92)
    ax_d.set_xlabel("Train Wall Time (s)")
    ax_d.set_ylabel("Test Accuracy (%)")
    tag_panel(ax_d, "d", -0.26, 1.09)

    # (e) Patch Vision Benchmark (MPS) Accuracy vs Latency Frontier
    ax_e = fig.add_subplot(gs[1, 1])
    despine(ax_e, grid_axis="both")
    v1 = loc["benchmark_1_vision"]["models"]
    v1_specs = [
        ("MetaPhase", "MP", "cobalt", -0.8, 1.3),
        ("FixedCNN2D", "CNN", "plum", 0.9, 0.2),
        ("MLPMixer", "Mix", "slate", 0.9, 0.2),
        ("FixedViT", "ViT", "terracotta", 0.9, -0.3),
        ("PureSSM", "SSM", "sage", 0.9, 0.4),
        ("PureTTT", "TTT", "ochre", -1.2, -1.8),
    ]
    for m, short, ck, dx, dy in v1_specs:
        xm, xs_e = v1[m]["latency_ms"]["mean"], v1[m]["latency_ms"]["std"]
        ym, ys_e = v1[m]["val_acc"]["mean"] * 100.0, v1[m]["val_acc"]["std"] * 100.0
        ax_e.errorbar([xm], [ym], xerr=[xs_e], yerr=[ys_e], fmt="none", ecolor="#64748B", elinewidth=0.65, capsize=1.4, zorder=2)
        ax_e.scatter([xm], [ym], s=42 if m == "MetaPhase" else 22, marker="*" if m == "MetaPhase" else "o", facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], linewidths=0.85, zorder=4)
        ax_e.text(xm + dx, ym + dy, short, fontsize=5.6, color=PALETTE[ck][0], ha="center" if dx < 0 else "left", va="center")
    ax_e.set_xlim(0.5, 35.5)
    ax_e.set_ylim(75, 84.5)
    ax_e.set_xlabel("Latency (ms)")
    ax_e.set_ylabel("Patch Val Acc (%)")
    tag_panel(ax_e, "e", -0.26, 1.09)

    # (f) 1D Viscous Burgers PDE 1-Step to 5-Step MSE Growth Slopegraph
    ax_f = fig.add_subplot(gs[1, 2])
    despine(ax_f)
    pde1 = loc["benchmark_4_pde"]["models"]
    p1_specs = [
        ("MetaPhase", "MP", "cobalt", "-*"),
        ("FixedConv1D", "Conv1D", "plum", "-o"),
        ("PureSSM", "SSM", "sage", "--s"),
        ("StandardTransformer", "Transf.", "terracotta", ":^"),
        ("MLPMixer", "Mix", "slate", "-.d"),
    ]
    for m, lbl, ck, fmt in p1_specs:
        y1 = max(2e-6, float(pde1[m]["mse_1step"]["mean"]))
        y5 = float(pde1[m]["mse_5step"]["mean"])
        ax_f.plot([0, 1], [y1, y5], fmt, color=PALETTE[ck][0], markersize=4.5 if m == "MetaPhase" else 3.2, lw=1.25 if m == "MetaPhase" else 0.95, label=lbl)
    ax_f.set_yscale("log")
    ax_f.set_xlim(-0.22, 1.22)
    ax_f.set_ylim(1.5e-6, 4.5e-3)
    ax_f.set_xticks([0, 1])
    ax_f.set_xticklabels(["1-Step", "5-Step"], fontsize=6.5)
    ax_f.set_ylabel("1D Burgers MSE")
    ax_f.legend(loc="upper left", handlelength=1.0, fontsize=5.3)
    tag_panel(ax_f, "f", -0.26, 1.09)

    save_supp(fig, "figS5.pdf")


# ==============================================================================
# FIG S6 (2x2): Fast Plasticity RL State Norms, Per-Seed Polarity Flip, & Efference Ablation
# ==============================================================================


def build_figS6(gpu: Dict[str, Any], loc: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(7.2, 4.55))
    gs = GridSpec(2, 2, figure=fig, left=0.085, right=0.985, top=0.935, bottom=0.105, wspace=0.30, hspace=0.38)

    cr = loc["benchmark_6_rl"]["contextual_reversals"]
    trials = np.arange(1, len(cr["MetaPhaseRL"]["mean_step_rewards"]) + 1)
    rl_styles = [
        ("MetaPhaseRL", "MetaPhaseRL", "cobalt", "-"),
        ("RecurrentRL_GRU", "GRU", "sage", "--"),
        ("RecurrentRL_LSTM", "LSTM", "plum", ":"),
        ("StaticPolicyRL", "Static", "slate", "-."),
    ]

    # (a) 72-Trial Contextual Reversal Accuracy Curves with Reversal Bands
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a)
    for t0, t1 in [(18, 36), (54, 72)]:
        ax_a.axvspan(t0, t1, color="#EEF2F6", alpha=0.85, zorder=0)
    for m, lbl, ck, ls in rl_styles:
        mu = np.array(cr[m]["mean_step_rewards"]) * 100.0
        sd = np.array(cr[m]["std_step_rewards"]) * 100.0
        ax_a.plot(trials, mu, linestyle=ls, color=PALETTE[ck][0], lw=1.3 if m == "MetaPhaseRL" else 0.95, label=lbl, zorder=3)
        ax_a.fill_between(trials, np.clip(mu - sd, 0, 100), np.clip(mu + sd, 0, 100), color=PALETTE[ck][1], alpha=0.22, zorder=2)
    ax_a.set_xlim(1, 72)
    ax_a.set_ylim(0, 108)
    ax_a.set_xticks([1, 18, 36, 54, 72])
    ax_a.set_xlabel("Trial Index")
    ax_a.set_ylabel("Accuracy (%)")
    ax_a.legend(loc="upper left", ncol=2, handlelength=1.1, fontsize=5.6)
    tag_panel(ax_a, "a", -0.18, 1.09)

    # (b) Online Plasticity Weight / Hidden State Norm ||W_t||_F over 72 Trials
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b)
    for t0, t1 in [(18, 36), (54, 72)]:
        ax_b.axvspan(t0, t1, color="#EEF2F6", alpha=0.85, zorder=0)
    for m, lbl, ck, ls in rl_styles:
        sn = np.array(cr[m]["mean_state_norms"])
        ax_b.plot(trials, sn, linestyle=ls, color=PALETTE[ck][0], lw=1.3 if m == "MetaPhaseRL" else 1.0, label=lbl, zorder=3)
    ax_b.set_xlim(1, 72)
    ax_b.set_ylim(-0.3, 8.6)
    ax_b.set_xticks([1, 18, 36, 54, 72])
    ax_b.set_xlabel("Trial Index")
    ax_b.set_ylabel(r"State / Fast-Weight Norm $\|W_t\|_F$")
    tag_panel(ax_b, "b", -0.18, 1.09)

    # (c) CartPole-v1 Polarity Flip: Per-Seed Episode Length vs Post-Flip Survival (%)
    ax_c = fig.add_subplot(gs[1, 0])
    despine(ax_c, grid_axis="both")
    ax_c.axvline(40.0, color=PALETTE["terracotta"][0], linestyle="--", lw=0.85, zorder=1)
    ax_c.add_patch(patches.Rectangle((40, 0), 86, 108, facecolor=PALETTE["cobalt"][2], edgecolor="none", alpha=0.35, zorder=0))
    rl_m = gpu["rl_dual_gpu"]["models"]
    c_specs = [
        ("MetaPhaseRL_Dual", "MetaPhaseRL_Dual", "cobalt", "*"),
        ("StaticPolicyRL", "StaticPolicyRL", "slate", "o"),
        ("RecurrentRL_GRU", "RecurrentRL_GRU", "sage", "s"),
        ("RecurrentRL_LSTM", "RecurrentRL_LSTM", "plum", "^"),
    ]
    for m, lbl, ck, mk in c_specs:
        lens = rl_m[m]["mean_ep_len"]["values"]
        survs = [s * 100.0 for s in rl_m[m]["post_flip_survival"]["values"]]
        ax_c.scatter(lens, survs, s=48 if "Dual" in m else 24, marker=mk, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], linewidths=0.9, label=lbl.replace("RecurrentRL_", "").replace("PolicyRL", ""), zorder=4)
    ax_c.set_xlim(18, 126)
    ax_c.set_ylim(-5, 108)
    ax_c.set_xlabel("Mean Episode Length")
    ax_c.set_ylabel("Post-Flip Survival (%)")
    ax_c.legend(loc="upper left", bbox_to_anchor=(0.25, 0.99), handlelength=1.0, fontsize=5.6)
    tag_panel(ax_c, "c", -0.18, 1.09)

    # (d) Efference-Copy Ablation on CartPole-v1 Polarity Reversal (MPS Single-Path vs GPU Dual)
    ax_d = fig.add_subplot(gs[1, 1])
    despine(ax_d, grid_axis="x")
    loc_cp = loc["benchmark_6_rl"]["cartpole_polarity_flip"]
    rows_d = [
        ("GRU (MPS)", loc_cp["RecurrentRL_GRU"]["mean_ep_len"]["mean"], loc_cp["RecurrentRL_GRU"]["mean_ep_len"]["std"], loc_cp["RecurrentRL_GRU"]["mean_ep_len"]["values"], "sage"),
        ("No Efference (MP-RL)", loc_cp["MetaPhaseRL"]["mean_ep_len"]["mean"], loc_cp["MetaPhaseRL"]["mean_ep_len"]["std"], loc_cp["MetaPhaseRL"]["mean_ep_len"]["values"], "ochre"),
        ("GRU (Gym)", rl_m["RecurrentRL_GRU"]["mean_ep_len"]["mean"], rl_m["RecurrentRL_GRU"]["mean_ep_len"]["std"], rl_m["RecurrentRL_GRU"]["mean_ep_len"]["values"], "sage"),
        ("Static (Gym)", rl_m["StaticPolicyRL"]["mean_ep_len"]["mean"], rl_m["StaticPolicyRL"]["mean_ep_len"]["std"], rl_m["StaticPolicyRL"]["mean_ep_len"]["values"], "slate"),
        ("Dual + Efference", rl_m["MetaPhaseRL_Dual"]["mean_ep_len"]["mean"], rl_m["MetaPhaseRL_Dual"]["mean_ep_len"]["std"], rl_m["MetaPhaseRL_Dual"]["mean_ep_len"]["values"], "cobalt"),
    ]
    ax_d.axvline(40.0, color=PALETTE["terracotta"][0], linestyle="--", lw=0.85, zorder=1)
    for row_i, (lbl, mu_v, sd_v, vals, ck) in enumerate(rows_d):
        if row_i % 2 == 1:
            ax_d.axhspan(row_i - 0.42, row_i + 0.42, color="#F8FAFC", zorder=0)
        ax_d.errorbar([mu_v], [row_i], xerr=[sd_v], fmt="none", ecolor="#333840", elinewidth=0.9, capsize=2.0, zorder=3)
        ax_d.scatter([mu_v], [row_i], s=44 if "Dual" in lbl else 24, marker="*" if "Dual" in lbl else "o", facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], linewidths=0.85, zorder=4)
        ax_d.scatter(vals, [row_i - 0.14, row_i, row_i + 0.14][:len(vals)], s=7, color="#1A1E24", alpha=0.55, zorder=5)
    ax_d.set_xlim(10, 128)
    ax_d.set_ylim(-0.6, 4.6)
    ax_d.set_yticks(range(len(rows_d)))
    ax_d.set_yticklabels([r[0] for r in rows_d], fontsize=6.0)
    ax_d.set_xlabel("Episode Length (t = 40 Flip)")
    tag_panel(ax_d, "d", -0.28, 1.09)

    save_supp(fig, "figS6.pdf")


# ==============================================================================
# FIG S7 (12 panels a-l): 1D Viscous Burgers Space-Time Evolution & Error Heatmaps
# ==============================================================================


def build_figS7(loc: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(7.2, 4.35))
    gs_top = GridSpec(1, 6, figure=fig, left=0.055, right=0.925, top=0.915, bottom=0.555, wspace=0.16)

    b4 = loc["benchmark_4_pde"]
    true_u = np.array(b4["sample_true_traj"], dtype=float)
    preds = b4["sample_pred_trajs"]
    mods = ["MetaPhase", "FixedConv1D", "PureSSM", "StandardTransformer", "MLPMixer"]
    short = {"MetaPhase": "MetaPhase", "FixedConv1D": "Conv1D", "PureSSM": "SSM", "StandardTransformer": "Transf.", "MLPMixer": "MLP-Mix"}

    all_u = [true_u] + [np.array(preds[m], dtype=float) for m in mods]
    vmin, vmax = float(min(a.min() for a in all_u)), float(max(a.max() for a in all_u))
    errs = [np.abs(np.array(preds[m], dtype=float) - true_u) for m in mods]
    emax = float(max(e.max() for e in errs))

    cmap_field = LinearSegmentedColormap.from_list("earth_1d", ["#2E4057", "#6B8E9B", "#B8C99A", "#E5C17B"])
    cmap_err = LinearSegmentedColormap.from_list("err_1d", ["#F8FAFC", "#DEC285", "#D99B8A", "#A85846"])

    top_tags = ["a", "b", "c", "d", "e", "f"]
    top_names = ["Exact GT", "MetaPhase", "Conv1D", "SSM", "Transf.", "MLP-Mix"]
    im0 = None
    for j in range(6):
        ax = fig.add_subplot(gs_top[0, j])
        im0 = ax.imshow(all_u[j], cmap=cmap_field, vmin=vmin, vmax=vmax, origin="lower", aspect="auto")
        ax.set_xticks([0, 15, 31])
        ax.set_yticks([0, 2, 4] if j == 0 else [])
        if j == 0:
            ax.set_yticklabels(["t1", "t3", "t5"], fontsize=6.0)
            ax.set_ylabel("Step")
        ax.set_xlabel(top_names[j], fontsize=6.2)
        tag_panel(ax, top_tags[j], -0.22 if j == 0 else -0.06, 1.18)

    cax0 = fig.add_axes([0.938, 0.555, 0.011, 0.36])
    cb0 = fig.colorbar(im0, cax=cax0)
    cb0.ax.tick_params(labelsize=5.5)

    gs_bot = GridSpec(1, 5, figure=fig, left=0.055, right=0.715, top=0.455, bottom=0.115, wspace=0.16)
    err_tags = ["g", "h", "i", "j", "k"]
    im1 = None
    for j in range(5):
        ax = fig.add_subplot(gs_bot[0, j])
        im1 = ax.imshow(errs[j], cmap=cmap_err, vmin=0.0, vmax=emax, origin="lower", aspect="auto")
        ax.set_xticks([0, 15, 31])
        ax.set_yticks([0, 2, 4] if j == 0 else [])
        if j == 0:
            ax.set_yticklabels(["t1", "t3", "t5"], fontsize=6.0)
            ax.set_ylabel("Step")
        ax.set_xlabel(rf"$|\Delta u|$ {short[mods[j]]}", fontsize=5.8)
        tag_panel(ax, err_tags[j], -0.24 if j == 0 else -0.06, 1.18)

    cax1 = fig.add_axes([0.728, 0.145, 0.009, 0.28])
    cb1 = fig.colorbar(im1, cax=cax1)
    cb1.ax.tick_params(labelsize=5.2)

    # (l) Stepwise RMSE curve over rollout t=1..5
    ax_l = fig.add_axes([0.848, 0.115, 0.138, 0.34])
    despine(ax_l)
    st_styles = [
        ("MetaPhase", "MP", "cobalt", "-*"),
        ("FixedConv1D", "Conv", "plum", "-o"),
        ("PureSSM", "SSM", "sage", "--s"),
        ("StandardTransformer", "Trf", "terracotta", ":^"),
        ("MLPMixer", "Mix", "slate", "-.d"),
    ]
    ts = np.arange(1, 6)
    for m, lbl, ck, fmt in st_styles:
        rmse = np.sqrt(np.mean((np.array(preds[m], dtype=float) - true_u) ** 2, axis=1))
        ax_l.plot(ts, rmse, fmt, color=PALETTE[ck][0], markersize=4.0 if m == "MetaPhase" else 2.8, lw=1.25 if m == "MetaPhase" else 0.9, label=lbl)
    ax_l.set_yscale("log")
    ax_l.set_xlim(0.7, 5.3)
    ax_l.set_ylim(3e-4, 8e-2)
    ax_l.set_xticks([1, 3, 5])
    ax_l.set_xlabel("Rollout Step")
    ax_l.set_ylabel("RMSE", labelpad=1)
    ax_l.legend(loc="lower right", handlelength=1.0, fontsize=5.0, borderpad=0.1)
    tag_panel(ax_l, "l", -0.36, 1.18)

    save_supp(fig, "figS7.pdf")


# ==============================================================================
# FIG S8 (2x5 a-j): Per-Operator 5x6 Logit Surfaces & Regret Maps (RTX 4090)
# ==============================================================================


def build_figS8(gpu: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(7.2, 4.45))
    gs = GridSpec(2, 5, figure=fig, left=0.065, right=0.935, top=0.92, bottom=0.12, wspace=0.14, hspace=0.34)

    pd = gpu["phase_diagram_gpu"]
    ops4 = pd["ops4"]
    rhos = pd["rhos"]
    lambdas = pd["lambdas"]
    lg_d = np.array(pd["logits_centered_discrete"]).reshape(5, 6, 4)
    lg_c = np.array(pd["logits_centered_coupled"]).reshape(5, 6, 4)

    costs_vec = np.array([pd["costs4"][op] for op in ops4], dtype=float)
    L_mat = np.array([[pd["pure_losses"][op][str(r)] for op in ops4] for r in rhos], dtype=float)
    lams = np.array(lambdas, dtype=float)
    F_mat = L_mat[:, None, :] + lams[None, :, None] * costs_vec[None, None, :]
    F_opt = F_mat.min(axis=-1)
    reg_d = np.array([[F_mat[i, j, ops4.index(pd["discrete_grid"][i][j])] - F_opt[i, j] for j in range(6)] for i in range(5)])
    reg_c = np.array([[F_mat[i, j, ops4.index(pd["coupled_grid"][i][j])] - F_opt[i, j] for j in range(6)] for i in range(5)])

    cmap_lg = LinearSegmentedColormap.from_list("logit_div", ["#A85846", "#E8C9BD", "#F8FAFC", "#9BB4D0", "#3B5374"])
    cmap_reg = LinearSegmentedColormap.from_list("reg_warm", ["#F8FAFC", "#DEC285", "#D99B8A", "#A85846"])
    lam_labels = [("0" if l == 0 else (".25" if abs(l - 0.25) < 1e-6 else f"{l:.1f}")) for l in lambdas]

    def draw_mat(ax: plt.Axes, mat: np.ndarray, cmap: Any, vmin: float, vmax: float, row_i: int, col_i: int, tag: str, xlbl: str, reg_mode: bool = False) -> Any:
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", origin="lower")
        for x_g in np.arange(-0.5, 6.5, 1.0):
            ax.axvline(x_g, color="#FFFFFF", lw=0.7)
        for y_g in np.arange(-0.5, 5.5, 1.0):
            ax.axhline(y_g, color="#FFFFFF", lw=0.7)
        for i in range(5):
            for j in range(6):
                v = float(mat[i, j])
                dark_bg = (v > 1.2) if reg_mode else (abs(v) > 1.8)
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=4.3, color="#FFFFFF" if dark_bg else "#1A1E24")
        ax.set_xticks(range(6))
        ax.set_xticklabels(lam_labels if row_i == 1 else [], fontsize=5.0)
        ax.set_yticks(range(5))
        if col_i == 0:
            ax.set_yticklabels([f"{r:.2f}" for r in rhos], fontsize=5.2)
            ax.set_ylabel(r"$\rho$ (Dec.)" if row_i == 0 else r"$\rho$ (Coup.)")
        else:
            ax.set_yticklabels([])
        if row_i == 1:
            ax.set_xlabel(xlbl, fontsize=6.2)
        else:
            ax.text(0.5, 1.06, xlbl, transform=ax.transAxes, ha="center", va="bottom", fontsize=6.4, color="#1A1E24")
        tag_panel(ax, tag, -0.26 if col_i == 0 else -0.06, 1.16)
        return im

    im_lg = None
    top_names = ["Local Logit", "SSM Logit", "TTT Logit", "Attn Logit"]
    top_tags = ["a", "b", "c", "d"]
    bot_tags = ["f", "g", "h", "i"]
    for k in range(4):
        im_lg = draw_mat(fig.add_subplot(gs[0, k]), lg_d[:, :, k], cmap_lg, -3.5, 3.5, 0, k, top_tags[k], top_names[k])
        draw_mat(fig.add_subplot(gs[1, k]), lg_c[:, :, k], cmap_lg, -3.5, 3.5, 1, k, bot_tags[k], r"$\lambda$ (" + OP_SHORT[ops4[k]] + ")")

    draw_mat(fig.add_subplot(gs[0, 4]), reg_d, cmap_reg, 0.0, 2.2, 0, 4, "e", r"Regret $\Delta\mathcal{F}$", reg_mode=True)
    im_rg = draw_mat(fig.add_subplot(gs[1, 4]), reg_c, cmap_reg, 0.0, 2.2, 1, 4, "j", r"$\lambda$ (Regret)", reg_mode=True)

    cax_top = fig.add_axes([0.946, 0.56, 0.010, 0.34])
    cb_t = fig.colorbar(im_lg, cax=cax_top)
    cb_t.ax.tick_params(labelsize=5.2)

    cax_bot = fig.add_axes([0.946, 0.13, 0.010, 0.34])
    cb_b = fig.colorbar(im_rg, cax=cax_bot)
    cb_b.ax.tick_params(labelsize=5.2)

    save_supp(fig, "figS8.pdf")


# ==============================================================================
# FIG S9 (2x3 a-f): Apple Silicon MPS Cross-Hardware Phase Diagram Replication
# ==============================================================================


def build_figS9(loc: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(7.2, 4.85))
    gs = GridSpec(2, 3, figure=fig, left=0.085, right=0.985, top=0.935, bottom=0.105, wspace=0.30, hspace=0.38)

    bd = loc["benchmark_7_phase_diagram"]
    bc = loc["benchmark_7_phase_diagram_coupled"]
    rhos, lambdas, ops4 = bd["rhos"], bd["lambdas"], bd["ops4"]
    cmap_grid = ListedColormap([PALETTE[OP_COLOR_KEY[op]][1] for op in ops4])
    lam_labels = [("0" if l == 0 else (".25" if abs(l - 0.25) < 1e-6 else f"{l:.1f}")) for l in lambdas]

    # Top row (a, b, c): MPS 5x6 Phase Grids
    for col_i, (grid, tag, title_txt) in enumerate([
        (bd["theory_grid"], "a", "MPS Theory"),
        (bd["empirical_grid"], "b", "MPS Decoupled (76.7%)"),
        (bc["empirical_grid"], "c", "MPS Coupled (36.7%)"),
    ]):
        ax_m = fig.add_subplot(gs[0, col_i])
        mat = np.array([[ops4.index(op) for op in row] for row in grid])
        ax_m.imshow(mat, cmap=cmap_grid, vmin=0, vmax=3, aspect="auto", origin="lower")
        for x_g in np.arange(-0.5, 6.5, 1.0):
            ax_m.axvline(x_g, color="#FFFFFF", lw=1.0)
        for y_g in np.arange(-0.5, 5.5, 1.0):
            ax_m.axhline(y_g, color="#FFFFFF", lw=1.0)
        for i in range(5):
            for j in range(6):
                ax_m.text(j, i, OP_CODE[grid[i][j]], ha="center", va="center", fontsize=6.4, color="#1A1E24")
        ax_m.set_xticks(range(6))
        ax_m.set_xticklabels(lam_labels, fontsize=5.6)
        ax_m.set_yticks(range(5))
        if col_i == 0:
            ax_m.set_yticklabels([f"{r:.2f}" for r in rhos], fontsize=6.0)
            ax_m.set_ylabel(r"$\rho$")
        else:
            ax_m.set_yticklabels([])
        ax_m.set_xlabel(title_txt, fontsize=6.8)
        tag_panel(ax_m, tag, -0.26 if col_i == 0 else -0.10, 1.11)

    # (d) MPS Calibrated Pure Losses across rho
    ax_d = fig.add_subplot(gs[1, 0])
    despine(ax_d)
    pure = bd["pure_losses"]
    for op in ops4:
        ck = OP_COLOR_KEY[op]
        ys = [float(pure[op][str(r)]) for r in rhos]
        ax_d.plot(rhos, ys, "-o", markersize=3.5, color=PALETTE[ck][0], lw=1.2, label=OP_SHORT[op])
    ax_d.set_xticks(rhos)
    ax_d.set_xticklabels([f"{r:.2f}" for r in rhos], fontsize=5.8)
    ax_d.set_xlabel(r"Non-Local Fraction $\rho$")
    ax_d.set_ylabel(r"MPS Loss $\mathcal{L}_{\mathrm{calib}}$")
    ax_d.legend(loc="upper left", handlelength=1.0, fontsize=5.5)
    tag_panel(ax_d, "d", -0.26, 1.10)

    # (e) MPS Decoupled empirical probability vs negative free energy
    ax_e = fig.add_subplot(gs[1, 1])
    despine(ax_e, grid_axis="both")
    nfe_d = np.array(bd["neg_free_energies_flat"], dtype=float)
    pr_d = np.array(bd["emp_probs_flat"], dtype=float)
    ax_e.scatter(nfe_d, pr_d, s=11, facecolor=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], lw=0.45, alpha=0.82)
    ax_e.text(0.05, 0.93, rf"Decoupled" + "\n" + rf"$r={bd['spearman_r']:.3f}$" + "\n" + r"$p=2.97\times 10^{-6}$", transform=ax_e.transAxes, va="top", fontsize=6.0, color="#1A1E24")
    ax_e.set_ylim(-0.04, 1.05)
    ax_e.set_xlabel(r"Neg. Free Energy $-\mathcal{F}_k$")
    ax_e.set_ylabel("Emp. Probability")
    tag_panel(ax_e, "e", -0.24, 1.10)

    # (f) MPS Coupled empirical probability vs negative free energy
    ax_f = fig.add_subplot(gs[1, 2])
    despine(ax_f, grid_axis="both")
    nfe_c = np.array(bc["neg_free_energies_flat"], dtype=float)
    pr_c = np.array(bc["emp_probs_flat"], dtype=float)
    ax_f.scatter(nfe_c, pr_c, s=11, facecolor=PALETTE["terracotta"][1], edgecolor=PALETTE["terracotta"][0], lw=0.45, alpha=0.82)
    ax_f.text(0.05, 0.93, rf"Coupled" + "\n" + rf"$r={bc['spearman_r']:.3f}$" + "\n" + rf"$p={bc['spearman_p']:.3f}$", transform=ax_f.transAxes, va="top", fontsize=6.0, color="#1A1E24")
    ax_f.set_ylim(-0.04, 1.05)
    ax_f.set_xlabel(r"Neg. Free Energy $-\mathcal{F}_k$")
    tag_panel(ax_f, "f", -0.18, 1.10)

    save_supp(fig, "figS9.pdf")


# ==============================================================================
# FIG S10 (2x3 a-f): Individual-Seed MQAR Dynamics, Phase Plane & MPS Scaling
# ==============================================================================


def build_figS10(gpu: Dict[str, Any], loc: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(7.2, 4.95))
    gs = GridSpec(2, 3, figure=fig, left=0.085, right=0.985, top=0.935, bottom=0.10, wspace=0.34, hspace=0.40)

    mq = gpu["mqar_gpu"]["models"]
    seed_styles = [("Seed 42", "cobalt", "-"), ("Seed 101", "sage", "--"), ("Seed 202", "terracotta", ":")]

    for col_i, (m, tag, lbl) in enumerate([
        ("MetaPhase_Law34", "a", "MetaPhase_Law34"),
        ("StandardTransformer", "b", "Transformer"),
        ("NaivePruned_NoLaw4", "c", "NaivePruned"),
    ]):
        ax = fig.add_subplot(gs[0, col_i])
        despine(ax)
        ax.axvline(660, color="#64748B", linestyle="--", lw=0.8, zorder=1)
        ax.axvspan(660, 920, color=PALETTE["cobalt"][2], alpha=0.35, zorder=0)
        steps = [pt["step"] for pt in mq[m]["curve"]]
        for s_i, (s_lbl, ck, ls) in enumerate(seed_styles):
            ys = [pt["mqar_acc"]["values"][s_i] * 100.0 for pt in mq[m]["curve"]]
            ax.plot(steps, ys, linestyle=ls, marker="o", markersize=2.8, color=PALETTE[ck][0], lw=1.15, label=s_lbl if col_i == 0 else None)
        if col_i == 2:
            # Also plot Seed 42 local acc collapse on NaivePruned as slate dotted curve
            ys_loc = [pt["local_acc"]["values"][0] * 100.0 for pt in mq[m]["curve"]]
            ax.plot(steps, ys_loc, "-.^", markersize=2.6, color=PALETTE["slate"][0], lw=0.95, label="Local S42")
            ax.legend(loc="center right", handlelength=1.0, fontsize=5.2)
        ax.set_xlim(130, 920)
        ax.set_ylim(-5, 108)
        ax.set_xticks([150, 450, 660, 900])
        ax.set_xlabel("Training Step")
        if col_i == 0:
            ax.set_ylabel("MQAR Recall (%)")
            ax.legend(loc="lower right", handlelength=1.0, fontsize=5.4)
        txt_pos = {"a": (0.05, 0.94, "left", "top"), "b": (0.96, 0.08, "right", "bottom"), "c": (0.96, 0.94, "right", "top")}[tag]
        ax.text(txt_pos[0], txt_pos[1], lbl, transform=ax.transAxes, ha=txt_pos[2], va=txt_pos[3], fontsize=6.2, style="italic", color="#1A1E24")
        tag_panel(ax, tag, -0.24 if col_i == 0 else -0.18, 1.09)

    # (d) Phase-Plane Trajectories (Local Swap vs MQAR Recall across steps 150->900)
    ax_d = fig.add_subplot(gs[1, 0])
    despine(ax_d, grid_axis="both")
    pp_specs = [
        ("MetaPhase_Law34", "MP-L34", "cobalt", "-"),
        ("StandardTransformer", "Transf.", "terracotta", "--"),
        ("PureTTT", "TTT", "ochre", "-."),
        ("PureConv1D", "Conv", "plum", ":"),
        ("NaivePruned_NoLaw4", "Naive", "slate", "-"),
    ]
    for m, lbl, ck, ls in pp_specs:
        xs = [pt["local_acc"]["mean"] * 100.0 for pt in mq[m]["curve"]]
        ys = [pt["mqar_acc"]["mean"] * 100.0 for pt in mq[m]["curve"]]
        ax_d.plot(xs, ys, linestyle=ls, color=PALETTE[ck][0], lw=1.15, label=lbl)
        ax_d.scatter([xs[0]], [ys[0]], s=18, facecolors="#FFFFFF", edgecolors=PALETTE[ck][0], lw=0.8, zorder=4)
        ax_d.scatter([xs[-1]], [ys[-1]], s=34 if "Law34" in m else 20, marker="*" if "Law34" in m else "o", color=PALETTE[ck][0], zorder=5)
    ax_d.set_xlim(42, 105)
    ax_d.set_ylim(-5, 108)
    ax_d.set_xlabel("Local Swap Acc (%)")
    ax_d.set_ylabel("MQAR Recall (%)")
    ax_d.legend(loc="center left", handlelength=1.0, fontsize=5.4)
    tag_panel(ax_d, "d", -0.24, 1.09)

    # (e) Apple Silicon MPS 2-layer MQAR Latency Scaling L=64..2048
    ax_e = fig.add_subplot(gs[1, 1])
    despine(ax_e)
    sc_mps = loc["benchmark_3_sequence"]["scaling"]
    Ls_m = [64, 128, 256, 512, 1024, 2048]
    for m, lbl, ck, ls, mk in [
        ("MetaPhase_Law34", "MP-L34", "cobalt", "-", "*"),
        ("StandardTransformer", "Transf.", "terracotta", "--", "s"),
        ("PureTTT", "TTT", "ochre", ":", "o"),
        ("PureSSM", "SSM", "sage", "-.", "^"),
        ("PureConv1D", "Conv1D", "plum", "-", "d"),
        ("NaivePruned_NoLaw4", "Naive", "slate", ":", "v"),
    ]:
        ys = [sc_mps[m][str(L)] for L in Ls_m]
        ax_e.plot(Ls_m, ys, linestyle=ls, marker=mk, markersize=3.8 if "Law34" in m else 2.8, color=PALETTE[ck][0], lw=1.2 if "Law34" in m else 0.9, label=lbl)
    ax_e.set_xscale("log", base=2)
    ax_e.set_yscale("log")
    ax_e.set_xticks([64, 256, 1024, 2048])
    ax_e.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    ax_e.set_xlabel("Sequence Length L (MPS)")
    ax_e.set_ylabel("Latency (ms)")
    ax_e.legend(loc="upper left", ncol=2, handlelength=1.0, columnspacing=0.45, fontsize=5.0)
    tag_panel(ax_e, "e", -0.24, 1.09)

    # (f) Cross-Platform MQAR Recall Dumbbell (2L MPS vs 3L RTX 4090)
    ax_f = fig.add_subplot(gs[1, 2])
    despine(ax_f, grid_axis="x")
    m3 = loc["benchmark_3_sequence"]["models"]
    ord_m = ["MetaPhase_Law34", "StandardTransformer", "PureTTT", "PureConv1D", "PureSSM", "NaivePruned_NoLaw4"]
    lbls_f = ["MP-L34", "Transf.", "TTT", "Conv1D", "SSM", "Naive"]
    for row_i, m in enumerate(reversed(ord_m)):
        if row_i % 2 == 1:
            ax_f.axhspan(row_i - 0.44, row_i + 0.44, color="#F8FAFC", zorder=0)
        x_mps = m3[m]["mqar_acc"]["mean"] * 100.0
        x_gpu = mq[m]["mqar_acc"]["mean"] * 100.0
        ax_f.plot([x_mps, x_gpu], [row_i, row_i], color=PALETTE["slate"][1], lw=1.6, zorder=2)
        ax_f.scatter([x_mps], [row_i], s=20, facecolors="#FFFFFF", edgecolor=PALETTE["ochre"][0], lw=1.0, zorder=4)
        ax_f.scatter([x_gpu], [row_i], s=36 if "Law34" in m else 22, marker="*" if "Law34" in m else "o", color=PALETTE["cobalt"][0], zorder=4)
    hm = ax_f.scatter([], [], s=18, facecolors="#FFFFFF", edgecolor=PALETTE["ochre"][0], lw=0.9, label="MPS (2L)")
    hg = ax_f.scatter([], [], s=18, color=PALETTE["cobalt"][0], label="GPU (3L)")
    ax_f.legend(handles=[hm, hg], loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, handletextpad=0.3, columnspacing=0.5, fontsize=5.4)
    ax_f.set_xlim(-5, 110)
    ax_f.set_ylim(-0.6, 5.6)
    ax_f.set_yticks(range(6))
    ax_f.set_yticklabels(list(reversed(lbls_f)), fontsize=5.8)
    ax_f.set_xlabel("MQAR Recall (%)")
    tag_panel(ax_f, "f", -0.26, 1.09)

    save_supp(fig, "figS10.pdf")


# ==============================================================================
# FIG S11 (2x3 a-f): Remaining Router Matrices, Baseline Act Divergence, Spatial Kernel & Phase-1 Seq2Seq
# ==============================================================================


def build_figS11(gpu: Dict[str, Any], loc: Dict[str, Any], p1: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(7.2, 5.05))
    gs = GridSpec(2, 3, figure=fig, left=0.085, right=0.985, top=0.935, bottom=0.10, wspace=0.35, hspace=0.40)

    cmap_rt = LinearSegmentedColormap.from_list("router_blue2", ["#F8FAFC", "#C9DAEA", "#7A9DC2", "#3B5374"])

    def draw_rt(ax: plt.Axes, layers: List[Dict[str, Any]], tag: str, title_s: str, fsz: float) -> None:
        nL = len(layers)
        mat = np.full((nL, nL), np.nan)
        for i, l in enumerate(layers):
            for j, val in enumerate(l["router_weights"]):
                mat[i, j] = float(val)
        ax.imshow(mat, cmap=cmap_rt, vmin=0.0, vmax=1.0, aspect="equal", origin="upper")
        for g in np.arange(-0.5, nL + 0.5, 1.0):
            ax.axvline(g, color="#FFFFFF", lw=0.8)
            ax.axhline(g, color="#FFFFFF", lw=0.8)
        for i in range(nL):
            for j in range(i + 1):
                v = mat[i, j]
                ax.text(j, i, f"{v:.2f}".lstrip("0") if v < 1.0 else "1.0", ha="center", va="center", fontsize=fsz, color="#FFFFFF" if v >= 0.55 else "#1A1E24")
        ax.set_xticks(range(nL))
        ax.set_yticks(range(nL))
        ax.set_xticklabels([f"S{j}" for j in range(nL)], fontsize=5.8)
        ax.set_yticklabels([f"L{i}" for i in range(nL)], fontsize=5.8)
        ax.set_xlabel(f"Source ({title_s})")
        ax.set_ylabel("Target Layer")
        tag_panel(ax, tag, -0.26, 1.09)

    # (a) CIFAR-10 6x6 Router
    draw_rt(fig.add_subplot(gs[0, 0]), gpu["cifar10"]["_metaphase_arch"]["layers"], "a", "CIFAR-10", 5.0)
    # (b) 2D PDE 4x4 Router
    draw_rt(fig.add_subplot(gs[0, 1]), gpu["pde2d"]["models"]["MetaPhase"]["last_arch"]["layers"], "b", "2D PDE", 6.0)
    # (c) BA+WS Graph 3x3 Router
    draw_rt(fig.add_subplot(gs[0, 2]), loc["benchmark_5_graph"]["models"]["MetaPhase"]["last_arch"]["layers"], "c", "BA+WS Graph", 6.5)

    # (d) Cross-Baseline Mean Activation Basis Probabilities on CIFAR-100 (4 models x 5 acts)
    ax_d = fig.add_subplot(gs[1, 0])
    acts_ord = ["GELU", "SiLU", "ReLU", "Tanh", "Id"]
    c100_mods = [("MetaPhase", "MP"), ("FixedViT", "ViT"), ("PureSSM", "SSM"), ("PureTTT", "TTT")]
    mat_act = np.zeros((4, 5), dtype=float)
    for r_i, (m, _) in enumerate(c100_mods):
        lays = gpu["cifar100"]["models"][m]["arch"]["layers"]
        mat_act[r_i] = np.mean([l["act_probs"] for l in lays], axis=0) * 100.0
    cmap_act = LinearSegmentedColormap.from_list("act_sage", ["#F8FAFC", "#CBE0D3", "#7AA68D", "#3B5374"])
    ax_d.imshow(mat_act, cmap=cmap_act, vmin=0, vmax=100, aspect="auto", origin="upper")
    for xg in np.arange(-0.5, 5.5, 1.0):
        ax_d.axvline(xg, color="#FFFFFF", lw=0.9)
    for yg in np.arange(-0.5, 4.5, 1.0):
        ax_d.axhline(yg, color="#FFFFFF", lw=0.9)
    for i in range(4):
        for j in range(5):
            v = mat_act[i, j]
            ax_d.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=5.8, color="#FFFFFF" if v >= 55 else "#1A1E24")
    ax_d.set_xticks(range(5))
    ax_d.set_xticklabels(acts_ord, fontsize=5.8)
    ax_d.set_yticks(range(4))
    ax_d.set_yticklabels([x[1] for x in c100_mods], fontsize=6.0)
    ax_d.set_xlabel("CIFAR-100 Mean Act (%)")
    tag_panel(ax_d, "d", -0.26, 1.09)

    # (e) Emergent 2D Radial Kernel Weight Profile (Patch Vision)
    ax_e = fig.add_subplot(gs[1, 1])
    despine(ax_e)
    sp = loc["benchmark_1_vision"]["models"]["MetaPhase"]["last_spatial_profile"]
    rk = ["r=0", "r=1", "r=1.41", "r>=2"]
    vals_r = [float(sp[k]) for k in rk]
    ax_e.vlines(range(4), 0.0, vals_r, color=PALETTE["plum"][0], lw=1.8, zorder=2)
    ax_e.scatter(range(4), vals_r, s=42, facecolor=PALETTE["plum"][1], edgecolor=PALETTE["plum"][0], lw=1.0, zorder=4)
    ax_e.plot(range(4), vals_r, color=PALETTE["plum"][0], lw=0.9, alpha=0.6, zorder=3)
    for idx_r, v in enumerate(vals_r):
        ax_e.text(idx_r, v + 0.022, f"{v:.3f}", ha="center", va="bottom", fontsize=5.6, color="#1A1E24")
    ax_e.set_xlim(-0.4, 3.4)
    ax_e.set_ylim(0.0, 0.34)
    ax_e.set_xticks(range(4))
    ax_e.set_xticklabels([r"$r{=}0$", r"$r{=}1$", r"$r{=}\sqrt{2}$", r"$r{\geq}2$"], fontsize=5.8)
    ax_e.set_xlabel("2D Moore Distance Bin")
    ax_e.set_ylabel("Normalized Weight")
    tag_panel(ax_e, "e", -0.26, 1.09)

    # (f) Phase 1 Seq2Seq Encoder-Decoder Pre-Compile Operator Probabilities ([Attn, TTT, Conv, Id])
    ax_f = fig.add_subplot(gs[1, 2])
    s2s_d = p1["exp1_seq2seq"]["AllLearnableDense"]["arch_summary"]
    s2s_p = p1["exp1_seq2seq"]["SelfEvolvingPruned"]["arch_summary"]
    rows_s2s = [
        ("D:Enc0", s2s_d["encoder"][0]["pre_compile_probs"]),
        ("D:Enc1", s2s_d["encoder"][1]["pre_compile_probs"]),
        ("D:Dec0", s2s_d["decoder"][0]["pre_compile_probs"]),
        ("D:Dec1", s2s_d["decoder"][1]["pre_compile_probs"]),
        ("P:Enc0", s2s_p["encoder"][0]["pre_compile_probs"]),
        ("P:Enc1", s2s_p["encoder"][1]["pre_compile_probs"]),
        ("P:Dec0", s2s_p["decoder"][0]["pre_compile_probs"]),
        ("P:Dec1", s2s_p["decoder"][1]["pre_compile_probs"]),
    ]
    mat_s2s = np.array([r[1] for r in rows_s2s], dtype=float) * 100.0
    cmap_s2s = LinearSegmentedColormap.from_list("s2s_blue", ["#F8FAFC", "#DEC285", "#9BB4D0", "#3B5374"])
    ax_f.imshow(mat_s2s, cmap=cmap_s2s, vmin=0, vmax=80, aspect="auto", origin="upper")
    for xg in np.arange(-0.5, 4.5, 1.0):
        ax_f.axvline(xg, color="#FFFFFF", lw=0.8)
    for yg in np.arange(-0.5, 8.5, 1.0):
        ax_f.axhline(yg, color="#FFFFFF", lw=0.8)
    ax_f.axhline(3.5, color="#1A1E24", lw=1.0, linestyle="--")
    for i in range(8):
        for j in range(4):
            v = mat_s2s[i, j]
            ax_f.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=5.2, color="#FFFFFF" if v >= 48 else "#1A1E24")
    ax_f.set_xticks(range(4))
    ax_f.set_xticklabels(["Attn", "TTT", "Conv", "Id"], fontsize=5.8)
    ax_f.set_yticks(range(8))
    ax_f.set_yticklabels([r[0] for r in rows_s2s], fontsize=5.4)
    ax_f.set_xlabel("Seq2Seq Pre-Compile (%)")
    tag_panel(ax_f, "f", -0.26, 1.09)

    save_supp(fig, "figS11.pdf")


# ==============================================================================
# FIG S12 (2x3 a-f): Local Code LM, Phase-1 Throughput Tax, Seq2Seq Exact & Cross-Domain Matrix
# ==============================================================================


def build_figS12(gpu: Dict[str, Any], loc: Dict[str, Any], p1: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(7.2, 4.95))
    gs = GridSpec(2, 3, figure=fig, left=0.085, right=0.985, top=0.935, bottom=0.10, wspace=0.35, hspace=0.40)

    b2 = loc["benchmark_2_code_lm"]["models"]
    b2_specs = [
        ("MetaPhase", "MP", "cobalt", 1.1, 0.03),
        ("PureSSM", "SSM", "sage", 1.1, 0.02),
        ("PureConv1D", "Conv", "plum", 1.1, 0.02),
        ("StandardTransformer", "Transf.", "terracotta", -1.2, -0.05),
        ("PureTTT", "TTT", "ochre", -4.5, -0.05),
    ]

    # (a) Local Code LM BPC vs Latency
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a, grid_axis="both")
    for m, lbl, ck, dx, dy in b2_specs:
        xm, xsd = b2[m]["latency_ms"]["mean"], b2[m]["latency_ms"]["std"]
        ym, ysd = b2[m]["bpc"]["mean"], b2[m]["bpc"]["std"]
        ax_a.errorbar([xm], [ym], xerr=[xsd], yerr=[ysd], fmt="none", ecolor="#64748B", elinewidth=0.65, capsize=1.4, zorder=2)
        ax_a.scatter([xm], [ym], s=42 if m == "MetaPhase" else 22, marker="*" if m == "MetaPhase" else "o", facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.85, zorder=4)
        ax_a.text(xm + dx, ym + dy, lbl, fontsize=5.6, color=PALETTE[ck][0], ha="right" if dx < 0 else "left", va="center")
    ax_a.set_xlim(29, 57)
    ax_a.set_ylim(2.86, 3.42)
    ax_a.set_xlabel("Latency (ms, MPS)")
    ax_a.set_ylabel("Validation BPC")
    tag_panel(ax_a, "a", -0.26, 1.09)

    # (b) Local Code LM Character Accuracy vs Parameter Count (k)
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b, grid_axis="both")
    b2_b_off = {"MetaPhase": (1.5, -0.8), "PureSSM": (1.5, 0.5), "PureConv1D": (1.5, 0.4), "StandardTransformer": (1.5, -0.4), "PureTTT": (-2.0, 0.9)}
    for m, lbl, ck, _, _ in b2_specs:
        px = b2[m]["params"] / 1e3
        ym, ysd = b2[m]["char_acc"]["mean"] * 100.0, b2[m]["char_acc"]["std"] * 100.0
        ax_b.errorbar([px], [ym], yerr=[ysd], fmt="none", ecolor="#64748B", elinewidth=0.65, capsize=1.4, zorder=2)
        ax_b.scatter([px], [ym], s=42 if m == "MetaPhase" else 22, marker="*" if m == "MetaPhase" else "o", facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.85, zorder=4)
        dx, dy = b2_b_off[m]
        ax_b.text(px + dx, ym + dy, lbl, fontsize=5.6, color=PALETTE[ck][0], ha="right" if dx < 0 else "left", va="center")
    ax_b.set_xlim(276, 326)
    ax_b.set_ylim(42.0, 53.5)
    ax_b.set_xlabel("Parameters (k)")
    ax_b.set_ylabel("Char Acc (%)")
    tag_panel(ax_b, "b", -0.26, 1.09)

    # (c) Phase 1 Throughput Scaling Tax L=64..2048
    ax_c = fig.add_subplot(gs[0, 2])
    despine(ax_c)
    ex_sc = p1["exp2_scaling"]
    Ls_p1 = [64, 128, 256, 512, 1024, 2048]
    for m, lbl, ck, ls, mk in [
        ("SelfEvolvingPruned", "Pruned", "cobalt", "-", "*"),
        ("StandardTransformer", "Transf.", "terracotta", "--", "s"),
        ("AllLearnableDense", "Dense (Tax)", "plum", "-.", "d"),
        ("PureTTTDelta", "PureTTT", "ochre", ":", "o"),
    ]:
        ys = [ex_sc[m][str(L)]["tokens_per_sec"] / 1e3 for L in Ls_p1]
        ax_c.plot(Ls_p1, ys, linestyle=ls, marker=mk, markersize=3.8 if "Pruned" in m else 2.8, color=PALETTE[ck][0], lw=1.25 if "Pruned" in m else 0.95, label=lbl)
    ax_c.set_xscale("log", base=2)
    ax_c.set_xticks([64, 256, 1024, 2048])
    ax_c.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    ax_c.set_xlabel("Context Length L (Ph.1)")
    ax_c.set_ylabel("Throughput (k tok/s)")
    ax_c.legend(loc="upper right", handlelength=1.0, fontsize=5.3)
    tag_panel(ax_c, "c", -0.26, 1.09)

    # (d) Phase 1 Multi-Skill Seq2Seq Exact-Match Accuracy (%)
    ax_d = fig.add_subplot(gs[1, 0])
    s2s = p1["exp1_seq2seq"]
    mods_s = ["StandardTransformer", "AllLearnableDense", "SelfEvolvingPruned", "PureTTTDelta"]
    m_lbls = ["Transf.", "Dense", "Pruned", "PureTTT"]
    skills = ["COPY", "REVERSE", "LOCAL_SWAP", "KV_LOOKUP"]
    mat_ex = np.array([[s2s[m]["per_skill"][sk]["exact_acc"] * 100.0 for sk in skills] for m in mods_s])
    cmap_ex = LinearSegmentedColormap.from_list("ex_tint", ["#F7E8E3", "#DEC285", "#9ABFA9", "#3B5374"])
    ax_d.imshow(mat_ex, cmap=cmap_ex, vmin=0, vmax=100, aspect="auto", origin="upper")
    for xg in np.arange(-0.5, 4.5, 1.0):
        ax_d.axvline(xg, color="#FFFFFF", lw=1.0)
    for yg in np.arange(-0.5, 4.5, 1.0):
        ax_d.axhline(yg, color="#FFFFFF", lw=1.0)
    for i in range(4):
        for j in range(4):
            v = mat_ex[i, j]
            ax_d.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=5.8, color="#FFFFFF" if v >= 80 else "#1A1E24")
    ax_d.set_xticks(range(4))
    ax_d.set_xticklabels(["Copy", "Rev.", "Swap", "KV"], fontsize=6.0)
    ax_d.set_yticks(range(4))
    ax_d.set_yticklabels(m_lbls, fontsize=5.8)
    ax_d.set_xlabel("Seq2Seq Exact Match (%)")
    tag_panel(ax_d, "d", -0.26, 1.09)

    # (e) Phase 1 Incremental Component Ablation: Inference Latency vs Train Wall Time
    ax_e = fig.add_subplot(gs[1, 1])
    despine(ax_e, grid_axis="both")
    ab = p1["exp3_ablation"]
    ab_specs = [
        ("FixedBaseline", "Fixed", "slate", 5, -6),
        ("+LearnableAct", "+Act", "ochre", 5, 3),
        ("+LearnableNorm", "+Norm", "sage", 5, -6),
        ("+LearnableTopo", "+Topo", "plum", 5, 3),
        ("+DenseMixer", "+Dense", "terracotta", 5, -5),
        ("+SelfEvolvingPruned", "Pruned", "cobalt", -14, -9),
    ]
    for m, lbl, ck, dx, dy in ab_specs:
        xt, ylat = ab[m]["train_time_s"], ab[m]["latency_ms"]
        ax_e.scatter([xt], [ylat], s=42 if "Pruned" in m else 22, marker="*" if "Pruned" in m else "o", facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.85, zorder=4)
        ax_e.annotate(lbl, (xt, ylat), xytext=(dx, dy), textcoords="offset points", fontsize=5.5, color=PALETTE[ck][0])
    ax_e.set_xlim(32, 205)
    ax_e.set_ylim(68, 245)
    ax_e.set_xlabel("Train Wall Time (s)")
    ax_e.set_ylabel("Batch Latency (ms)")
    tag_panel(ax_e, "e", -0.26, 1.09)

    # (f) Master Cross-Domain Normalized Score Matrix (% of Best Architecture per Task)
    ax_f = fig.add_subplot(gs[1, 2])
    # Rows: 7 multi-family benchmarks; Cols: MetaPhase, CNN/Conv, SSM, TTT, Transf.
    # Exact scores computed directly from JSONs (score/best*100 for higher-better; best/err*100 for error)
    c100_m = gpu["cifar100"]["models"]
    c100_best = max(c100_m[k]["test_acc"] for k in ["MetaPhase", "FixedCNN_ConvNeXt", "PureSSM", "PureTTT", "FixedViT"])
    pde2_m = gpu["pde2d"]["models"]
    pde2_best = pde2_m["MetaPhase"]["mse_10step"]["mean"]
    pde1_m = loc["benchmark_4_pde"]["models"]
    pde1_best = pde1_m["MetaPhase"]["mse_5step"]["mean"]
    gr_m = loc["benchmark_5_graph"]["models"]
    gr_best = gr_m["MetaPhase"]["val_acc"]["mean"]
    mq_m = gpu["mqar_gpu"]["models"]
    mq_best = mq_m["MetaPhase_Law34"]["mqar_acc"]["mean"]
    tp_m = gpu["lm_scaling"]["length_scaling"]
    tp_best = tp_m["MetaPhase"]["4096"]["tokens_per_sec"]
    rl_m = gpu["rl_dual_gpu"]["models"]
    rl_best = rl_m["MetaPhaseRL_Dual"]["mean_ep_len"]["mean"]

    def pct_inv(v: float, best: float) -> float:
        return min(100.0, best / max(v, 1e-12) * 100.0)

    def pct_dir(v: float, best: float) -> float:
        return min(100.0, v / best * 100.0)

    # Cols: MP, CNN/Conv, SSM, TTT, Transf/Stat
    mat_master = np.array([
        [pct_dir(mq_m["MetaPhase_Law34"]["mqar_acc"]["mean"], mq_best), pct_dir(mq_m["PureConv1D"]["mqar_acc"]["mean"], mq_best), pct_dir(mq_m["PureSSM"]["mqar_acc"]["mean"], mq_best), pct_dir(mq_m["PureTTT"]["mqar_acc"]["mean"], mq_best), pct_dir(mq_m["StandardTransformer"]["mqar_acc"]["mean"], mq_best)],
        [pct_inv(pde2_m["MetaPhase"]["mse_10step"]["mean"], pde2_best), pct_inv(pde2_m["FixedCNN2D"]["mse_10step"]["mean"], pde2_best), pct_inv(pde2_m["PureSSM"]["mse_10step"]["mean"], pde2_best), np.nan, pct_inv(pde2_m["FixedTransformer"]["mse_10step"]["mean"], pde2_best)],
        [pct_inv(pde1_m["MetaPhase"]["mse_5step"]["mean"], pde1_best), pct_inv(pde1_m["FixedConv1D"]["mse_5step"]["mean"], pde1_best), pct_inv(pde1_m["PureSSM"]["mse_5step"]["mean"], pde1_best), np.nan, pct_inv(pde1_m["StandardTransformer"]["mse_5step"]["mean"], pde1_best)],
        [pct_dir(gr_m["MetaPhase"]["val_acc"]["mean"], gr_best), pct_dir(gr_m["FixedGCN"]["val_acc"]["mean"], gr_best), pct_dir(gr_m["PureSSM"]["val_acc"]["mean"], gr_best), np.nan, pct_dir(gr_m["FixedGraphTransformer"]["val_acc"]["mean"], gr_best)],
        [pct_dir(tp_m["MetaPhase"]["4096"]["tokens_per_sec"], tp_best), np.nan, pct_dir(tp_m["PureSSM"]["4096"]["tokens_per_sec"], tp_best), pct_dir(tp_m["PureTTT"]["4096"]["tokens_per_sec"], tp_best), pct_dir(tp_m["StandardTransformer"]["4096"]["tokens_per_sec"], tp_best)],
        [pct_dir(c100_m["MetaPhase"]["test_acc"], c100_best), pct_dir(c100_m["FixedCNN_ConvNeXt"]["test_acc"], c100_best), pct_dir(c100_m["PureSSM"]["test_acc"], c100_best), pct_dir(c100_m["PureTTT"]["test_acc"], c100_best), pct_dir(c100_m["FixedViT"]["test_acc"], c100_best)],
        [pct_dir(rl_m["MetaPhaseRL_Dual"]["mean_ep_len"]["mean"], rl_best), np.nan, np.nan, np.nan, pct_dir(rl_m["StaticPolicyRL"]["mean_ep_len"]["mean"], rl_best)],
    ], dtype=float)
    cmap_ms = LinearSegmentedColormap.from_list("ms_tint", ["#F7E8E3", "#DEC285", "#9BB4D0", "#3B5374"])
    cmap_ms.set_bad(color="#F1F3F5")
    ax_f.imshow(mat_master, cmap=cmap_ms, vmin=0, vmax=100, aspect="auto", origin="upper")
    for xg in np.arange(-0.5, 5.5, 1.0):
        ax_f.axvline(xg, color="#FFFFFF", lw=0.9)
    for yg in np.arange(-0.5, 7.5, 1.0):
        ax_f.axhline(yg, color="#FFFFFF", lw=0.9)
    for i in range(7):
        for j in range(5):
            v = mat_master[i, j]
            if np.isnan(v):
                ax_f.text(j, i, "--", ha="center", va="center", fontsize=5.2, color="#94A3B8")
            else:
                txt = f"{v:.0f}" if v >= 1.0 else "<1"
                ax_f.text(j, i, txt, ha="center", va="center", fontsize=5.0, color="#FFFFFF" if v >= 75 else "#1A1E24")
    ax_f.set_xticks(range(5))
    ax_f.set_xticklabels(["MP", "Conv", "SSM", "TTT", "Trf/St"], fontsize=5.2)
    ax_f.set_yticks(range(7))
    ax_f.set_yticklabels(["MQAR", "2D PDE", "1D PDE", "Graph", "LM 4K", "C100", "CartP."], fontsize=5.4)
    ax_f.set_xlabel("Relative Task Score (%)")
    tag_panel(ax_f, "f", -0.28, 1.09)

    save_supp(fig, "figS12.pdf")


# ==============================================================================
# FIG S13 (2x3 a-f): E1A/E1B Prospective OOD Phase Grids & N=192 Horizon Sweep
# ==============================================================================


def _supp_grid(
    ax: plt.Axes,
    grid: List[List[str]],
    ref_grid: Optional[List[List[str]]],
    rhos: List[float],
    lambdas: List[float],
    ops4: List[str],
    xlbl: str,
    ylbl: str = r"$\rho$",
) -> None:
    cmap_grid = ListedColormap([PALETTE[OP_COLOR_KEY[op]][1] for op in ops4])
    mat = np.array([[ops4.index(op) for op in row] for row in grid])
    nr, nc = mat.shape
    ax.imshow(mat, cmap=cmap_grid, vmin=0, vmax=3, aspect="auto", origin="lower")
    for xg in np.arange(-0.5, nc + 0.5, 1.0):
        ax.axvline(xg, color="#FFFFFF", lw=0.9)
    for yg in np.arange(-0.5, nr + 0.5, 1.0):
        ax.axhline(yg, color="#FFFFFF", lw=0.9)
    for i in range(nr):
        for j in range(nc):
            ax.text(j, i, OP_CODE[grid[i][j]], ha="center", va="center", fontsize=6.0, fontweight="bold", color="#1A1E24")
            if ref_grid is not None and grid[i][j] != ref_grid[i][j]:
                ax.add_patch(patches.Rectangle((j - 0.44, i - 0.44), 0.88, 0.88, fill=False, edgecolor="#A85846", lw=1.0, ls="--"))
    ax.set_xticks(range(nc))
    ax.set_xticklabels([f"{l:.2g}" for l in lambdas], fontsize=5.6)
    ax.set_yticks(range(nr))
    ax.set_yticklabels([f"{r:.3g}" for r in rhos], fontsize=5.6)
    ax.set_xlabel(xlbl)
    ax.set_ylabel(ylbl)


def build_figS13(p0: Dict[str, Any], e1b_conv: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(7.2, 4.75))
    gs = GridSpec(2, 3, figure=fig, left=0.08, right=0.98, top=0.935, bottom=0.10, wspace=0.50, hspace=0.40)
    ops4 = ["local_kernel", "ssm_linear", "fast_weight_ttt", "global_attn"]
    e1a = p0["e1_prospective_ood"]["test_1a_unseen_grid"]
    ur, ul = e1a["unseen_rhos"], e1a["unseen_lambdas"]

    _supp_grid(fig.add_subplot(gs[0, 0]), e1a["pred_3anchor_grid"], None, ur, ul, ops4, r"Unseen $\lambda$ (Frozen 3-Anchor)")
    tag_panel(fig.axes[-1], "a", -0.24, 1.10)
    _supp_grid(fig.add_subplot(gs[0, 1]), e1a["ind_gt_grid"], e1a["pred_3anchor_grid"], ur, ul, ops4, r"Unseen $\lambda$ (Ind. GT: 95.0%)")
    tag_panel(fig.axes[-1], "b", -0.24, 1.10)
    _supp_grid(fig.add_subplot(gs[0, 2]), e1a["ind_meta_grid"], e1a["pred_3anchor_grid"], ur, ul, ops4, r"Unseen $\lambda$ (Ind. Meta: 80.0%)")
    tag_panel(fig.axes[-1], "c", -0.24, 1.10)

    e96 = p0["e1_prospective_ood"]["test_1b_unseen_lengths"]["96"]
    _supp_grid(fig.add_subplot(gs[1, 0]), e96["ind_gt_grid"], e96["pred_grid"], e96["rhos"], e96["lambdas"], ops4, r"$\lambda$ ($N=96$ GT vs $N=48$ Pred: 75%)")
    tag_panel(fig.axes[-1], "d", -0.24, 1.10)

    # (e) N=192 Horizon Convergence: Attn loss & agreement
    ax_e = fig.add_subplot(gs[1, 1])
    despine(ax_e)
    hz = e1b_conv["horizons"]
    hs = sorted([int(k) for k in hz.keys()])
    attn_ls = [hz[str(h)]["ind_gt_losses"]["1.0"]["global_attn"] for h in hs]
    ttt_ls = [hz[str(h)]["ind_gt_losses"]["1.0"]["fast_weight_ttt"] for h in hs]
    accs = [hz[str(h)]["pred_vs_gt_acc"] * 100.0 for h in hs]
    ax_e.plot(hs, attn_ls, "-s", markersize=3.8, color=PALETTE["cobalt"][0], lw=1.2, label=r"Attn $\mathcal{L}$")
    ax_e.plot(hs, ttt_ls, "--d", markersize=3.5, color=PALETTE["ochre"][0], lw=1.05, label=r"TTT $\mathcal{L}$")
    ax_e.set_xticks(hs)
    ax_e.set_xlabel("Training Steps (N=192)")
    ax_e.set_ylabel(r"Pure Loss ($\rho=1.0$)")
    ax_e2 = ax_e.twinx()
    ax_e2.spines["top"].set_visible(False)
    ax_e2.plot(hs, accs, "-^", markersize=4.0, color=PALETTE["sage"][0], lw=1.15, label="Match %")
    ax_e2.set_ylim(0, 105)
    ax_e2.set_ylabel("Match (%)", color=PALETTE["sage"][0], fontsize=6.5, labelpad=2)
    ax_e2.tick_params(axis="y", labelsize=6.0, colors=PALETTE["sage"][0])
    h1, l1 = ax_e.get_legend_handles_labels()
    h2, l2 = ax_e2.get_legend_handles_labels()
    ax_e.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=5.2, handlelength=1.0)
    tag_panel(ax_e, "e", -0.24, 1.10)

    # (f) Summary Prospective Accuracy across OOD Conditions
    ax_f = fig.add_subplot(gs[1, 2])
    despine(ax_f)
    cats_s = ["1A 3-Anc\nvs GT", "1A 3-Anc\nvs Meta", "1A 2-Anc\nvs GT", "1B N=96\nvs GT", f"1B N=192\nH={hs[-1]}"]
    vals_s = [
        e1a["pred3_vs_gt_acc"] * 100.0,
        e1a["pred3_vs_meta_acc"] * 100.0,
        e1a["pred2_vs_gt_acc"] * 100.0,
        e96["pred_vs_gt_acc"] * 100.0,
        hz[str(hs[-1])]["pred_vs_gt_acc"] * 100.0,
    ]
    cols_s = [PALETTE["cobalt"][1], PALETTE["sage"][1], PALETTE["plum"][1], PALETTE["ochre"][1], PALETTE["terracotta"][1]]
    ed_s = [PALETTE["cobalt"][0], PALETTE["sage"][0], PALETTE["plum"][0], PALETTE["ochre"][0], PALETTE["terracotta"][0]]
    xs_f = np.arange(len(cats_s))
    ax_f.bar(xs_f, vals_s, width=0.56, facecolor=cols_s, edgecolor=ed_s, lw=0.8)
    ax_f.axhline(25, color="#94A3B8", ls=":", lw=0.75)
    for xi, vi in zip(xs_f, vals_s):
        ax_f.text(xi, vi + 2.5, f"{vi:.1f}%", ha="center", va="bottom", fontsize=5.5, color="#1A1E24")
    ax_f.set_xticks(xs_f)
    ax_f.set_xticklabels(cats_s, fontsize=5.3)
    ax_f.set_ylim(0, 114)
    ax_f.set_ylabel("OOD Match (%)")
    tag_panel(ax_f, "f", -0.24, 1.10)

    save_supp(fig, "figS13.pdf")


# ==============================================================================
# FIG S14 (2x2 a-d): E2 Exhaustive Combinatorial Rankings & E3 5-Method Grids
# ==============================================================================


def build_figS14(p0: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(7.2, 4.95))
    gs = GridSpec(2, 2, figure=fig, left=0.14, right=0.985, top=0.94, bottom=0.095, wspace=0.38, hspace=0.36)

    e2a = p0["e2_exhaustive_enumeration"]["e2a_2layer_16"]
    e2b = p0["e2_exhaustive_enumeration"]["e2b_3layer_64"]

    # (a) All 16 2-layer architectures ranked at (0.5, 0.6)
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a, grid_axis="x")
    r16 = e2a["rho=0.5_lam=0.6"]["ranked_all_16"]
    names16 = ["-".join(OP_CODE[p] for p in k.split("-")) for k, _ in reversed(r16)]
    vals16 = [v for _, v in reversed(r16)]
    is_homo = [len(set(k.split("-"))) == 1 for k, _ in reversed(r16)]
    y16 = np.arange(16)
    for yi, val, hm in zip(y16, vals16, is_homo):
        ck = "ochre" if hm else "cobalt"
        ax_a.plot([0, val], [yi, yi], color=PALETTE[ck][1], lw=1.6)
        ax_a.scatter([val], [yi], s=22, marker="s" if hm else "o", facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.75, zorder=4)
    ax_a.set_yticks(y16)
    ax_a.set_yticklabels(names16, fontsize=5.0)
    ax_a.set_xlabel(r"2-Layer Free Energy ($\rho=0.5, \lambda=0.6$)")
    tag_panel(ax_a, "a", -0.34, 1.07)

    # (b) Top-16 of 64 3-layer architectures at (0.75, 0.25) plus Best Homogeneous marker
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b, grid_axis="x")
    reg_b = e2b["rho=0.75_lam=0.25"]
    top10 = reg_b["top10_of_64"]
    b_homo_name = "-".join(OP_CODE[p] for p in reg_b["best_homo_arch"].split("-")) + " (Homo)"
    items = list(reversed(top10)) + [(reg_b["best_homo_arch"], reg_b["best_homo_fe"])]
    lbls_b = [b_homo_name] + ["-".join(OP_CODE[p] for p in k.split("-")) for k, _ in reversed(top10)]
    lbls_b_clean = ["-".join(OP_CODE[p] for p in k.split("-")) for k, _ in reversed(top10)] + [b_homo_name]
    vals_b = [v for _, v in items]
    yb = np.arange(len(items))
    for yi, val in zip(yb, vals_b):
        hm = yi == len(items) - 1
        ck = "ochre" if hm else "sage"
        ax_b.plot([0, val], [yi, yi], color=PALETTE[ck][1], lw=1.8)
        ax_b.scatter([val], [yi], s=26, marker="s" if hm else "o", facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.8, zorder=4)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(lbls_b_clean, fontsize=5.2)
    ax_b.set_xlabel(r"3-Layer Free Energy ($\rho=0.75, \lambda=0.25$; Top 10 / 64)")
    tag_panel(ax_b, "b", -0.34, 1.07)

    # (c) E3 Mean Regret vs Wall-Clock Time across 5 Equal-960-Step Methods
    ax_c = fig.add_subplot(gs[1, 0])
    despine(ax_c, grid_axis="both")
    e3m = p0["e3_nas_baselines"]["methods"]
    specs_e3 = [
        ("fairnas", "FairNAS (96.7%)", "sage", "o", 1250, 0.045, "left"),
        ("metaphase", "MetaPhase (90.0%)", "cobalt", "*", 1250, 0.135, "left"),
        ("spos", "SPOS (90.0%)", "plum", "^", 1250, 0.225, "left"),
        ("random_search", "Random (90.0%)", "slate", "s", 1250, 0.315, "left"),
        ("darts960", "DARTS-960 (43.3%)", "terracotta", "D", 2300, 0.450, "right"),
    ]
    for mk, lbl, ck, sym, tx, ty, ha in specs_e3:
        wt = e3m[mk]["wall_time_s"]
        rg = e3m[mk]["mean_regret"]
        ax_c.scatter([wt], [rg], s=55 if mk == "metaphase" else 30, marker=sym, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.9, zorder=4)
        ax_c.annotate(
            lbl,
            xy=(wt, rg),
            xytext=(tx, ty),
            fontsize=5.2,
            color=PALETTE[ck][0],
            ha=ha,
            va="center",
            arrowprops=dict(arrowstyle="-", lw=0.45, color="#94A3B8", shrinkA=0, shrinkB=2),
        )
    ax_c.set_xlim(150, 3350)
    ax_c.set_ylim(-0.04, 0.62)
    ax_c.set_xlabel("Total 30-Cell Wall Time (s)")
    ax_c.set_ylabel(r"Mean Free-Energy Regret $\Delta\mathcal{F}$")
    tag_panel(ax_c, "c", -0.26, 1.09)

    # (d) E3 Within-Cell Rank Correlation (mean r_cell) vs Pooled Spearman r
    ax_d = fig.add_subplot(gs[1, 1])
    despine(ax_d)
    m_list = [("fairnas", "FairNAS", "sage"), ("spos", "SPOS", "plum"), ("metaphase", "MetaPhase", "cobalt"), ("darts960", "DARTS-960", "terracotta")]
    xd = np.arange(len(m_list))
    rc_v = [e3m[m]["alignment_stats"]["mean_within_cell_spearman_r"] for m, _, _ in m_list]
    rp_v = [e3m[m]["alignment_stats"]["pooled_spearman_r"] for m, _, _ in m_list]
    ax_d.bar(xd - 0.17, rc_v, width=0.33, facecolor=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], lw=0.75, label=r"Within-Cell $\bar{r}_{\mathrm{cell}}$")
    ax_d.bar(xd + 0.17, rp_v, width=0.33, facecolor=PALETTE["sage"][1], edgecolor=PALETTE["sage"][0], lw=0.75, label=r"Pooled $r$")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([l for _, l, _ in m_list], fontsize=5.8)
    ax_d.set_ylim(0, 1.15)
    ax_d.set_ylabel("Rank Alignment")
    ax_d.legend(loc="upper right", fontsize=5.5, handlelength=1.0)
    tag_panel(ax_d, "d", -0.24, 1.09)

    save_supp(fig, "figS14.pdf")


# ==============================================================================
# FIG S15 (2x3 a-f): E5 GPU Energy Scaling & E6 Finite-T Statistical Mechanics
# ==============================================================================


def build_figS15(p0: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(7.2, 4.75))
    gs = GridSpec(2, 3, figure=fig, left=0.08, right=0.985, top=0.935, bottom=0.10, wspace=0.36, hspace=0.40)
    ops4 = ["local_kernel", "ssm_linear", "fast_weight_ttt", "global_attn"]
    prof = p0["e5_hardware_energy_phase"]["profiles"]["scale_6l_d192"]
    Ls = [48, 256, 512, 1024]

    # (a) Latency (ms), (b) Power (W), (c) Physical Energy (J/step) across L=48..1024
    for col_i, (metric, ylbl, tag, use_log) in enumerate([
        ("lat_ms", "Step Latency (ms)", "a", False),
        ("power_w", "RTX 4090 Power (W)", "b", False),
        ("energy_tot_mj", "Total Energy (J/step)", "c", True),
    ]):
        ax = fig.add_subplot(gs[0, col_i])
        despine(ax)
        for op in ops4:
            ck = OP_COLOR_KEY[op]
            ys = [prof[str(L)][op][metric] / (1000.0 if metric == "energy_tot_mj" else 1.0) for L in Ls]
            ax.plot(Ls, ys, "-o", markersize=3.5, color=PALETTE[ck][0], lw=1.15, label=OP_SHORT[op])
        if use_log:
            ax.set_yscale("log")
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ls)
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("Sequence Length L (6L, d=192)")
        ax.set_ylabel(ylbl)
        if col_i == 0:
            ax.legend(loc="upper left", ncol=2, fontsize=5.2, handlelength=1.0, columnspacing=0.45)
        tag_panel(ax, tag, -0.24, 1.10)

    # (d) E6A Logit Slope vs 1/T (finite-step saturation)
    e6a = p0["e6_thermo_hysteresis"]["e6a_temp_sweep"]
    Ts = e6a["temps"]
    invT = [1.0 / t for t in Ts]
    slopes = [e6a["by_T"][str(t)]["fitted_logit_slope"] for t in Ts]
    ax_d = fig.add_subplot(gs[1, 0])
    despine(ax_d)
    ax_d.plot(invT, invT, ":", color="#64748B", lw=0.9, label="Ideal 1/T")
    ax_d.plot(invT, slopes, "-o", markersize=3.8, color=PALETTE["cobalt"][0], lw=1.25, label="Empirical")
    ax_d.set_xscale("log")
    ax_d.set_ylim(0, 4.2)
    ax_d.set_xlabel(r"Inverse Temperature $1/T$")
    ax_d.set_ylabel("Fitted Logit Slope")
    ax_d.legend(loc="upper left", fontsize=5.4, handlelength=1.1)
    tag_panel(ax_d, "d", -0.24, 1.10)

    # (e) E6A Entropy H(p) vs lambda across selected temperatures
    ax_e = fig.add_subplot(gs[1, 1])
    despine(ax_e)
    lams = e6a["lambdas"]
    for t_val, ck, ls in [(0.03, "cobalt", "-"), (0.15, "sage", "--"), (0.60, "ochre", "-."), (1.50, "terracotta", ":")]:
        ax_e.plot(lams, e6a["by_T"][str(t_val)]["emp_entropy_curve"], ls=ls, marker="o", markersize=2.6, color=PALETTE[ck][0], lw=1.1, label=f"T={t_val}")
    ax_e.set_ylim(0, 1.48)
    ax_e.set_xlabel(r"Metabolic Price $\lambda$")
    ax_e.set_ylabel(r"Policy Entropy $\mathcal{H}(p)$")
    ax_e.legend(loc="lower right", ncol=2, fontsize=5.2, handlelength=1.0, columnspacing=0.45)
    tag_panel(ax_e, "e", -0.24, 1.10)

    # (f) E6B Hysteresis Loop Area (Mean +/- SD)
    ax_f = fig.add_subplot(gs[1, 2])
    despine(ax_f)
    e6b = p0["e6_thermo_hysteresis"]["e6b_hysteresis"]
    hm_list = [("decoupled_T0.04", "Dec. T=0.04", "cobalt"), ("decoupled_T0.20", "Dec. T=0.20", "sage"), ("coupled_darts", "Coupled DARTS", "terracotta")]
    xf = np.arange(3)
    mu_a = [e6b[m]["mean_area"] for m, _, _ in hm_list]
    sd_a = [e6b[m]["std_area"] for m, _, _ in hm_list]
    ax_f.bar(xf, mu_a, yerr=sd_a, capsize=3, width=0.52, facecolor=[PALETTE[c][1] for _, _, c in hm_list], edgecolor=[PALETTE[c][0] for _, _, c in hm_list], lw=0.85, error_kw={"lw": 0.9, "ecolor": "#333840"})
    ax_f.set_xticks(xf)
    ax_f.set_xticklabels([l for _, l, _ in hm_list], fontsize=5.6)
    ax_f.set_ylabel(r"Hysteresis Area $\oint \langle C \rangle d\lambda$")
    tag_panel(ax_f, "f", -0.24, 1.10)

    save_supp(fig, "figS15.pdf")


# ==============================================================================
# FIG S16 (2x3 a-f): E7 PDE Transfer/Latency & E8 Long-Context / MQAR Ablation
# ==============================================================================


def build_figS16(p0: Dict[str, Any], e7: Dict[str, Any], e8: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(7.2, 4.75))
    gs = GridSpec(2, 3, figure=fig, left=0.08, right=0.925, top=0.935, bottom=0.10, wspace=0.40, hspace=0.40)

    # (a) E7 Accuracy vs Latency Frontier on 16x16 2D Gray-Scott
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a, grid_axis="both")
    m7 = e7["models_16_and_transfer"]
    p_specs = [("MetaPhase", "MP", "cobalt", "*", 0, 1.5), ("FNO2D", "FNO", "sage", "^", 1.8, 0), ("UNet2D", "UNet", "ochre", "d", -1.5, -1.8), ("FixedCNN2D_Matched", "CNN-M", "terracotta", "s", 0, -1.8)]
    for mk, lbl, ck, sym, dx, dy in p_specs:
        xl = m7[mk]["latency_ms_16"]["mean"]
        ym = m7[mk]["mse10_16"]["mean"]
        ax_a.scatter([xl], [ym], s=48 if mk == "MetaPhase" else 26, marker=sym, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.85, zorder=4)
        ax_a.text(xl + dx, ym * (1.35 if dy > 0 else (0.58 if dy < 0 else 1.0)), lbl, fontsize=5.5, color=PALETTE[ck][0], ha="center" if dx == 0 else "left")
    ax_a.set_yscale("log")
    ax_a.set_xlim(0, 20)
    ax_a.set_ylim(2e-5, 2e-2)
    ax_a.set_xlabel("16x16 Batch Latency (ms)")
    ax_a.set_ylabel("10-Step MSE")
    tag_panel(ax_a, "a", -0.24, 1.10)

    # (b) E7 Individual 3-Seed Rollout Errors (16x16 & 16->32 Zero-Shot)
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b)
    x_pos = np.arange(4)
    mods7 = [("MetaPhase", "MP", "cobalt"), ("FNO2D", "FNO", "sage"), ("UNet2D", "UNet", "ochre"), ("FixedCNN2D_Matched", "CNN-M", "terracotta")]
    for i, (mk, lbl, ck) in enumerate(mods7):
        v16 = m7[mk]["mse10_16"]["values"]
        v32 = m7[mk]["mse10_32_zeroshot"]["values"]
        ax_b.scatter([i - 0.14] * len(v16), v16, s=16, facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.7, label="16x16" if i == 0 else None, zorder=4)
        ax_b.scatter([i + 0.14] * len(v32), v32, s=16, marker="^", facecolor="#FFFFFF", edgecolor=PALETTE[ck][0], lw=0.8, label="16->32 ZS" if i == 0 else None, zorder=4)
    ax_b.set_yscale("log")
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels([l for _, l, _ in mods7], fontsize=5.8)
    ax_b.set_ylim(1e-5, 2e-2)
    ax_b.set_ylabel("Per-Seed 10-Step MSE")
    ax_b.legend(loc="upper left", fontsize=5.3, handletextpad=0.25)
    tag_panel(ax_b, "b", -0.24, 1.10)

    # (c) E8A Long-Context Code LM Validation PPL (L=1024 vs L=2048)
    ax_c = fig.add_subplot(gs[0, 2])
    despine(ax_c)
    lm_l = e8["e8a_long_context_lm"]
    lm_mods = [("MetaPhase", "MP", "cobalt"), ("PureSSM", "SSM", "sage"), ("PureTTT", "TTT", "ochre"), ("StandardTransformer", "Trf", "terracotta")]
    xc = np.arange(4)
    p1024 = [lm_l["1024"]["models"][m]["ppl"] for m, _, _ in lm_mods]
    p2048 = [lm_l["2048"]["models"][m]["ppl"] for m, _, _ in lm_mods]
    ax_c.bar(xc - 0.17, p1024, width=0.33, facecolor=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], lw=0.75, label="L=1024")
    ax_c.bar(xc + 0.17, p2048, width=0.33, facecolor=PALETTE["plum"][1], edgecolor=PALETTE["plum"][0], lw=0.75, label="L=2048")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([l for _, l, _ in lm_mods], fontsize=5.8)
    ax_c.set_ylim(0, 12.0)
    ax_c.set_ylabel("Validation Perplexity")
    ax_c.legend(loc="upper left", fontsize=5.3, handlelength=1.0)
    tag_panel(ax_c, "c", -0.24, 1.10)

    # (d) E8A Long-Context Code LM Throughput (k tok/s at L=1024 and L=2048)
    ax_d = fig.add_subplot(gs[1, 0])
    despine(ax_d)
    t1024 = [lm_l["1024"]["models"][m]["tokens_per_sec_bs4"] / 1e3 for m, _, _ in lm_mods]
    t2048 = [lm_l["2048"]["models"][m]["tokens_per_sec_bs4"] / 1e3 for m, _, _ in lm_mods]
    ax_d.bar(xc - 0.17, t1024, width=0.33, facecolor=PALETTE["sage"][1], edgecolor=PALETTE["sage"][0], lw=0.75, label="L=1024")
    ax_d.bar(xc + 0.17, t2048, width=0.33, facecolor=PALETTE["ochre"][1], edgecolor=PALETTE["ochre"][0], lw=0.75, label="L=2048")
    ax_d.set_xticks(xc)
    ax_d.set_xticklabels([l for _, l, _ in lm_mods], fontsize=5.8)
    ax_d.set_ylim(0, 390)
    ax_d.set_ylabel("Throughput (k tok/s)")
    ax_d.legend(loc="upper right", fontsize=5.3, handlelength=1.0)
    tag_panel(ax_d, "d", -0.24, 1.10)

    # (e) E8B Individual-Seed MQAR Recall across 2L_d64, 2L_d128, 3L_d128
    ax_e = fig.add_subplot(gs[1, 1])
    despine(ax_e)
    mq_d = e8["e8b_mqar_depth_ablation"]
    cfgs = ["2L_d64", "2L_d128", "3L_d128"]
    xe = np.arange(3)
    for m_k, mlbl, ck, off in [("MetaPhase_Law34", "MP", "cobalt", -0.2), ("StandardTransformer", "Trf", "terracotta", 0.0), ("PureTTT", "TTT", "ochre", 0.2)]:
        for ci, c in enumerate(cfgs):
            vals = [v * 100.0 for v in mq_d[c][m_k]["mqar_acc"]["values"]]
            ax_e.scatter([ci + off] * len(vals), vals, s=22 if m_k == "MetaPhase_Law34" else 16, marker="*" if m_k == "MetaPhase_Law34" else "o", facecolor=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.75, label=mlbl if ci == 0 else None, zorder=4)
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels(["2L, d=64", "2L, d=128", "3L, d=128"], fontsize=5.6)
    ax_e.set_ylim(-5, 108)
    ax_e.set_ylabel("Per-Seed MQAR Recall (%)")
    ax_e.legend(loc="lower right", fontsize=5.3, handletextpad=0.25)
    tag_panel(ax_e, "e", -0.24, 1.10)

    # (f) E4A Global-Attn Gradient Norm & p_attn Across LR Ratios
    ax_f = fig.add_subplot(gs[1, 2])
    despine(ax_f)
    e4a = p0["e4_causal_trapping"]["e4a_timescale_sweep"]
    ratios = [0.25, 1.0, 4.0, 10.0, 30.0, 100.0]
    gn = [e4a[str(r)]["mean_grad_norm"] for r in ratios]
    lt_r = [e4a[str(r)]["loss_trap_rate"] * 100.0 for r in ratios]
    ax_f.plot(ratios, gn, "-o", markersize=3.6, color=PALETTE["cobalt"][0], lw=1.15, label=r"$\|\nabla W_{\mathrm{attn}}\|$")
    ax_f.set_xscale("log")
    ax_f.set_xticks([0.25, 1, 4, 10, 30, 100])
    ax_f.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_f.set_xlabel(r"Timescale Ratio $\eta_\theta/\eta_w$")
    ax_f.set_ylabel("Late Attn Grad Norm")
    ax_f2 = ax_f.twinx()
    ax_f2.spines["top"].set_visible(False)
    ax_f2.plot(ratios, lt_r, "--s", markersize=3.4, color=PALETTE["terracotta"][0], lw=1.05, label="Collapse %")
    ax_f2.set_ylim(-5, 75)
    ax_f2.set_ylabel("Collapse (%)", color=PALETTE["terracotta"][0], fontsize=6.5)
    ax_f2.tick_params(axis="y", labelsize=5.8, colors=PALETTE["terracotta"][0])
    h1, l1 = ax_f.get_legend_handles_labels()
    h2, l2 = ax_f2.get_legend_handles_labels()
    ax_f.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=5.1, handlelength=1.0)
    tag_panel(ax_f, "f", -0.24, 1.10)

    save_supp(fig, "figS16.pdf")


def main() -> None:
    setup_science_style()
    gpu = json.load(open("results_gpu/gpu_results.json", "r", encoding="utf-8"))
    loc = json.load(open("results_metaphase/suite_results.json", "r", encoding="utf-8"))
    p1 = json.load(open("results/experiment_results.json", "r", encoding="utf-8"))
    if "--s13-16-only" in sys.argv:
        p0 = json.load(open("results_gpu/science_p0_results.json", "r", encoding="utf-8"))
        e7 = json.load(open("results_gpu/p1_e7.json", "r", encoding="utf-8"))
        e8 = json.load(open("results_gpu/p1_e8.json", "r", encoding="utf-8"))
        e1b_fp = "results_gpu/p1_e1b_conv.json"
        if os.path.exists(e1b_fp):
            e1b_conv = json.load(open(e1b_fp, "r", encoding="utf-8"))
        else:
            e1b_conv = {"horizons": {"450": p0["e1_prospective_ood"]["test_1b_unseen_lengths"]["192"]}}
        build_figS13(p0, e1b_conv)
        build_figS14(p0)
        build_figS15(p0)
        build_figS16(p0, e7, e8)
        out_dir = os.environ.get("METAPHASE_FIG_DIR", "figures")
        print(f"Generated Supplementary vector PDFs (figS13.pdf - figS16.pdf) in {out_dir}/!")
        return
    if "--s7-12-only" in sys.argv:
        build_figS7(loc)
        build_figS8(gpu)
        build_figS9(loc)
        build_figS10(gpu, loc)
        build_figS11(gpu, loc, p1)
        build_figS12(gpu, loc, p1)
        out_dir = os.environ.get("METAPHASE_FIG_DIR", "figures")
        print(f"Generated Supplementary vector PDFs (figS7.pdf - figS12.pdf) in {out_dir}/!")
        return
    build_figS1(gpu, loc)
    build_figS2(gpu)
    build_figS3(gpu)
    build_figS4(gpu, loc)
    build_figS5(gpu, loc, p1)
    build_figS6(gpu, loc)
    build_figS7(loc)
    build_figS8(gpu)
    build_figS9(loc)
    build_figS10(gpu, loc)
    build_figS11(gpu, loc, p1)
    build_figS12(gpu, loc, p1)
    out_dir = os.environ.get("METAPHASE_FIG_DIR", "figures")
    print(f"Generated all 12 Supplementary vector PDFs (figS1.pdf - figS12.pdf) in {out_dir}/!")


if __name__ == "__main__":
    main()
