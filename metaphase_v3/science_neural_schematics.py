#!/usr/bin/env python3
"""
1:1 Nature-Cloned Pure-Vector Neural Architecture & Brain Circuit Schematics (Panel A of Fig. 1-5).
Zero outer grey frames — all schematics float cleanly on pure white paper, cloned directly from:
  - Nature 2021 P-NET (s41586-021-03922-4 Fig. 1): vertical pastel layer pills, crisp nodes,
    clean grey forward arrows, dashed #0072B2 feedback arrows.
  - Nature 2021 AlphaFold (s41586-021-03819-2 Fig. 1e): pale neutral #ECEEF2 modules, miniature
    2D tensor heatmaps, colored token beads, `+` junctions, bottom #D2E3F0 recycling bar.
  - Nature 2019 Steinmetz (s41586-019-1787-x Fig. 1h-j): clean sagittal mouse brain silhouette,
    multi-colored Neuropixels tracks, event-aligned spike raster.
Unified strictly to Nature 2024 (Dohare et al.) 5-color Okabe-Ito palette.
Zero raster objects (100% pure vector).
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import (
    FancyBboxPatch,
    FancyArrowPatch,
    Circle,
    Polygon,
    Rectangle,
)

# =============================================================================
# Strictly Unified Nature 2024 (Dohare et al.) Editorial Palette
# =============================================================================
N_BLUE   = "#0072B2"  # Hero: MetaPhase 3.0 / Unified MP3 / Free-Energy
N_ORANGE = "#D55E00"  # Baseline / Collapse / Pure BP / Hard Dale
N_AMBER  = "#E69F00"  # Intermediate / Ablation / Lazy / Control
N_PINK   = "#CC79A7"  # Biological Local / Pure Bio / Secondary
N_GREEN  = "#009E73"  # Auxiliary 5th / Excitatory / Positive
N_SKY    = "#82C8E5"  # AlphaFold Fig. 1a neutral comparison bar
N_INK    = "#111111"  # Primary ink
N_GREY   = "#555555"  # Secondary text / arrows
N_PALE   = "#ECEEF2"  # AlphaFold pale neutral block fill
N_RECYC  = "#D4E4F0"  # AlphaFold bottom recycling bar fill


def _setup(ax: plt.Axes) -> None:
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")


def _box(ax, x, y, w, h, fc=N_PALE, ec="#444444", lw=0.55, r=0.018, z=2, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.005,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z
    )
    ax.add_patch(p)
    return p


def _arr(ax, p0, p1, color="#555555", lw=0.85, rad=0.0, ls="-", ms=6.0, style="-|>", z=6):
    a = FancyArrowPatch(
        p0, p1, connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style, mutation_scale=ms,
        color=color, linewidth=lw, linestyle=ls, zorder=z, shrinkA=1.5, shrinkB=1.5
    )
    ax.add_patch(a)
    return a


def _mini_mat(ax, x, y, w, h, mat, cmap_fn, ec="#666666", z=4):
    nr, nc = mat.shape
    cw, ch = w / nc, h / nr
    for i in range(nr):
        for j in range(nc):
            ax.add_patch(Rectangle(
                (x + j * cw, y + (nr - 1 - i) * ch), cw, ch,
                facecolor=cmap_fn(mat[i, j]), edgecolor="white", linewidth=0.22, zorder=z
            ))
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=ec, linewidth=0.5, zorder=z + 1))


def _plus(ax, x, y, r=0.017, z=7):
    ax.add_patch(Circle((x, y), r, facecolor="white", edgecolor=N_INK, linewidth=0.65, zorder=z))
    ax.text(x, y, "+", ha="center", va="center", fontsize=6.2, fontweight="bold", color=N_INK, zorder=z + 1)


def _beads(ax, x0, y0, n=5, dx=0.020, z=6):
    cols = [N_BLUE, N_ORANGE, N_AMBER, N_PINK, N_GREEN]
    for i in range(n):
        cx = x0 + i * dx
        ax.plot([cx, cx], [y0 - 0.020, y0 + 0.014], color=cols[i % 5], lw=0.85, zorder=z)
        ax.add_patch(Circle((cx, y0 + 0.017), 0.0075, facecolor=cols[i % 5], edgecolor="none", zorder=z + 1))


# =============================================================================
# FIG 1A: 1:1 Clone of Nature 2021 P-NET Biologically-Informed Neural Network
# (Pure white paper, vertical soft pastel pills, black-ring nodes, dashed blue feedback)
# =============================================================================
def draw_schematic_fig1(ax: plt.Axes) -> None:
    _setup(ax)

    # Left input stack (clean grey blocks like P-NET Fig. 1!)
    inputs = [(0.74, "C1: Arch-Opt", "#ECEEF2"),
              (0.57, "C2: Weight LR", "#ECEEF2"),
              (0.40, "C2: WD Shock", "#DFE3E8"),
              (0.22, "Delay Conflict", "#CFD5DD")]
    for yi, lbl, fc in inputs:
        _box(ax, 0.02, yi, 0.165, 0.11, fc=fc, ec=N_INK, lw=0.6, r=0.012, z=3)
        ax.text(0.102, yi + 0.055, lbl, ha="center", va="center", fontsize=5.4, color=N_INK, zorder=4)

    # Vertical soft translucent pastel layer pills (EXACT P-NET Fig. 1 aesthetic!)
    layers = [
        (0.255, "Representation\n(Rank r)", "#FDE3D2", [0.80, 0.66, 0.52, 0.38, 0.24], ["r1", "r2", "r3", "r4", "r5"]),
        (0.455, "Decoupled\nSubspaces",   "#D9E8F6", [0.73, 0.52, 0.31],             ["S1", "S2", "S3"]),
        (0.655, "E/I Cortical\nGating",    "#FEF2CC", [0.70, 0.52, 0.34],             ["E1", "PV-", "E2"]),
    ]
    node_pos = []
    for lx, title, pill_fc, ys, lbls in layers:
        ax.add_patch(FancyBboxPatch(
            (lx - 0.048, 0.16), 0.096, 0.72,
            boxstyle="round,pad=0.005,rounding_size=0.022",
            facecolor=pill_fc, edgecolor="none", zorder=1
        ))
        ax.text(lx, 0.96, title, ha="center", va="top", fontsize=5.7, color=N_INK, fontweight="bold")
        pts = []
        for idx, (y, lb) in enumerate(zip(ys, lbls)):
            is_hi = (lb in ["r1", "S3", "PV-"])
            fc = "#F4A582" if lb == "r1" else ("#7FAFD4" if lb == "S3" else (N_AMBER if lb == "PV-" else "white"))
            ax.add_patch(Circle((lx, y), 0.036, facecolor=fc, edgecolor=N_INK,
                                linewidth=1.3 if is_hi else 0.7, zorder=5))
            ax.text(lx, y, lb, ha="center", va="center", fontsize=5.3,
                    fontweight="bold" if is_hi else "normal", color=N_INK, zorder=6)
            pts.append((lx, y))
        node_pos.append(pts)

    # Output collective synergy node (P-NET green outcome node!)
    out_p = (0.86, 0.52)
    ax.add_patch(Circle(out_p, 0.046, facecolor="#9AD18B", edgecolor=N_INK, lw=1.3, zorder=5))
    ax.text(out_p[0], out_p[1], "MP3", ha="center", va="center", fontsize=5.6, fontweight="bold", color=N_INK, zorder=6)
    ax.text(0.86, 0.64, "Collective\nsynergy", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=N_INK)
    _arr(ax, (0.91, 0.52), (0.975, 0.52), color="#666666", lw=1.0)

    # Clean grey forward connections (sparse biologically-informed wiring!)
    for yi, _, _ in inputs:
        for _, ny in node_pos[0]:
            if abs((yi + 0.055) - ny) < 0.25:
                _arr(ax, (0.19, yi + 0.055), (0.215, ny), color="#999999", lw=0.65, ms=4.5, z=3)
    for (x1, y1) in node_pos[0]:
        for (x2, y2) in node_pos[1]:
            if abs(y1 - y2) < 0.24:
                _arr(ax, (x1 + 0.038, y1), (x2 - 0.038, y2), color="#999999", lw=0.7, ms=4.8, z=3)
    for (x1, y1) in node_pos[1]:
        for (x2, y2) in node_pos[2]:
            if abs(y1 - y2) < 0.24:
                _arr(ax, (x1 + 0.038, y1), (x2 - 0.038, y2), color="#999999", lw=0.7, ms=4.8, z=3)
    for (x1, y1) in node_pos[2]:
        _arr(ax, (x1 + 0.038, y1), (out_p[0] - 0.048, out_p[1]), color="#888888", lw=0.8, ms=5.2, z=3)

    # Signature P-NET dashed blue feedback arrows (#0072B2)!
    _arr(ax, (0.85, 0.57), (0.295, 0.81), color=N_BLUE, lw=1.25, ls="--", rad=0.26, ms=6.5, z=7)
    _arr(ax, (0.84, 0.47), (0.495, 0.30), color=N_BLUE, lw=1.15, ls="--", rad=-0.22, ms=6.2, z=7)
    _arr(ax, (0.84, 0.48), (0.695, 0.51), color=N_BLUE, lw=1.15, ls="--", rad=-0.15, ms=6.2, z=7)

    # Clean bottom pipeline caption (P-NET Fig. 1 bottom flow!)
    ax.text(0.50, 0.05, "Interference channels   ->   High-rank representation   ->   Decoupled subspaces   ->   E/I veto   ->   Synergy",
            ha="center", va="center", fontsize=5.5, fontweight="bold", color=N_INK)


# =============================================================================
# FIG 2A: 1:1 Clone of Nature 2021 AlphaFold Fig. 1e (Bio-Silicon Continuum)
# =============================================================================
def draw_schematic_fig2(ax: plt.Axes) -> None:
    _setup(ax)

    # Input token beads + physical substrate
    _beads(ax, 0.025, 0.56, n=4, dx=0.019)
    ax.text(0.055, 0.46, "Input x_t\nSubstrate (τ, λ)", ha="center", va="top", fontsize=5.4, color=N_INK)

    # Split to Silicon BP branch (top) & Biological 3-Factor branch (bottom)
    _arr(ax, (0.115, 0.57), (0.185, 0.74), color=N_BLUE, lw=0.95, rad=-0.12)
    _arr(ax, (0.115, 0.53), (0.185, 0.36), color=N_BLUE, lw=0.95, rad=0.12)

    # Upper: Silicon Global BP miniature tensor matrix
    mat_bp = np.array([[0.88, 0.65, 0.72, 0.55], [0.60, 0.92, 0.48, 0.70], [0.65, 0.52, 0.90, 0.62], [0.72, 0.48, 0.60, 0.94]])
    _mini_mat(ax, 0.195, 0.63, 0.12, 0.22, mat_bp, lambda v: plt.cm.Oranges(0.15 + 0.72 * v), ec=N_ORANGE, z=4)
    ax.text(0.255, 0.88, "Silicon BP (τ=0, λ=0)", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=N_ORANGE)
    ax.text(0.255, 0.60, "Dense global tape", ha="center", va="top", fontsize=5.1, color=N_GREY)

    # Lower: Biological 3-Factor sparse banded tensor matrix
    mat_bio = np.array([[0.94, 0.48, 0.02, 0.01], [0.48, 0.92, 0.45, 0.02], [0.02, 0.45, 0.91, 0.42], [0.01, 0.02, 0.42, 0.95]])
    _mini_mat(ax, 0.195, 0.25, 0.12, 0.22, mat_bio, lambda v: plt.cm.PuBu(0.10 + 0.78 * v), ec=N_BLUE, z=4)
    ax.text(0.255, 0.50, "Bio local (τ>0, λ>0)", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=N_PINK)
    ax.text(0.255, 0.22, r"Local $e_t \odot \delta_t$", ha="center", va="top", fontsize=5.1, color=N_GREY)

    # `+` junction -> Tall AlphaFold Evoformer-style Arbiter Block
    _plus(ax, 0.39, 0.55)
    _arr(ax, (0.325, 0.74), (0.378, 0.57), color=N_GREY, lw=0.85)
    _arr(ax, (0.325, 0.36), (0.378, 0.53), color=N_GREY, lw=0.85)
    _arr(ax, (0.410, 0.55), (0.465, 0.55), color=N_INK, lw=0.95)

    # Tall pale grey AlphaFold module block!
    _box(ax, 0.47, 0.22, 0.22, 0.68, fc=N_PALE, ec="#444444", lw=0.6, r=0.02, z=3)
    ax.text(0.58, 0.64, "Variational\nFree-Energy\nArbiter", ha="center", va="center",
            fontsize=6.1, fontweight="bold", color=N_INK, zorder=4)
    ax.text(0.58, 0.40, r"$\pi^* = \arg\min\ \mathcal{F}_{\mathrm{sys}}$",
            ha="center", va="center", fontsize=5.8, color=N_BLUE, zorder=4)

    # Output unified policy block (Structure-module style!)
    _arr(ax, (0.695, 0.55), (0.745, 0.55), color=N_INK, lw=0.95)
    _box(ax, 0.75, 0.28, 0.22, 0.56, fc=N_PALE, ec="#444444", lw=0.6, r=0.02, z=3)
    ax.text(0.86, 0.71, "Unified Policy\n(MP3)", ha="center", va="center", fontsize=5.9, fontweight="bold", color=N_BLUE, zorder=4)
    # Minimal blend bar
    ax.add_patch(Rectangle((0.78, 0.51), 0.16, 0.06, facecolor=N_BLUE, edgecolor="none", zorder=4))
    ax.add_patch(Rectangle((0.86, 0.51), 0.08, 0.06, facecolor=N_PINK, edgecolor="none", zorder=4))
    ax.text(0.86, 0.46, "Mix w_bio(τ, λ)", ha="center", va="top", fontsize=5.1, color=N_GREY, zorder=4)
    ax.text(0.86, 0.34, "-68.6% cost", ha="center", va="center", fontsize=5.4, fontweight="bold", color=N_BLUE, zorder=4)

    # Signature AlphaFold pale-blue bottom Recycling bar!
    _box(ax, 0.39, 0.05, 0.58, 0.085, fc=N_RECYC, ec="#5D7D9A", lw=0.55, r=0.012, z=3)
    ax.text(0.68, 0.092, r"$\leftarrow$ Online counterfactual probe recycling",
            ha="center", va="center", fontsize=5.4, color=N_INK, zorder=4)
    _arr(ax, (0.86, 0.275), (0.86, 0.145), color="#5D7D9A", lw=0.85, ms=5.5)
    _arr(ax, (0.39, 0.092), (0.39, 0.525), color="#5D7D9A", lw=0.85, ms=5.5)


# =============================================================================
# FIG 3A: 1:1 Clone of Nature 2021 AlphaFold Fig. 1e (Virtual-Spine Transformer)
# =============================================================================
def draw_schematic_fig3(ax: plt.Axes) -> None:
    _setup(ax)

    # Input token beads
    _beads(ax, 0.02, 0.58, n=5, dx=0.018)
    ax.text(0.058, 0.48, "Stream (x_t, y_t)\nZero task ID", ha="center", va="top", fontsize=5.3, color=N_INK)
    _arr(ax, (0.115, 0.58), (0.165, 0.58), color=N_INK, lw=0.9)

    # Tall AlphaFold-style Frozen Slow Transformer block + miniature causal attention mask
    _box(ax, 0.17, 0.24, 0.23, 0.68, fc=N_PALE, ec="#444444", lw=0.6, r=0.02, z=3)
    ax.text(0.285, 0.87, "Slow Transformer", ha="center", va="top", fontsize=5.8, fontweight="bold", color=N_INK, zorder=4)
    mat_ca = np.tril(np.array([[0.9,0,0,0,0],[0.4,0.8,0,0,0],[0.2,0.5,0.9,0,0],[0.1,0.3,0.4,0.85,0],[0.2,0.2,0.3,0.6,0.95]]))
    _mini_mat(ax, 0.215, 0.46, 0.14, 0.30, mat_ca, lambda v: "#FFFFFF" if v == 0 else plt.cm.Blues(0.25 + 0.65 * v), ec=N_BLUE, z=4)
    ax.text(0.285, 0.41, "Causal Attn + Conv\nFrozen f_slow(x)", ha="center", va="top", fontsize=5.1, color=N_GREY, zorder=4)

    # Middle: Active Fast-Weight Residual Tiles + Virtual Spine (0 Bytes)
    _arr(ax, (0.405, 0.66), (0.465, 0.66), color=N_INK, lw=0.9)
    _arr(ax, (0.405, 0.34), (0.465, 0.34), color=N_AMBER, lw=0.9, ls="--")

    for ys, col, lbl in [(0.74, N_BLUE, "Slot 1 (ΔW_1)"),
                         (0.58, N_PINK, "Slot 2 (ΔW_2)"),
                         (0.42, N_GREEN, "Slot m (ΔW_m)")]:
        _box(ax, 0.47, ys, 0.21, 0.11, fc="white", ec=col, lw=0.75, r=0.014, z=4)
        ax.text(0.575, ys + 0.055, lbl, ha="center", va="center", fontsize=5.3, fontweight="bold", color=col, zorder=5)

    _box(ax, 0.47, 0.24, 0.21, 0.13, fc="#FEF6E0", ec=N_AMBER, lw=0.8, ls="--", r=0.014, z=4)
    ax.text(0.575, 0.325, "Virtual Spine (∞)", ha="center", va="center", fontsize=5.3, fontweight="bold", color="#9C6B0E", zorder=5)
    ax.text(0.575, 0.27, r"$\Delta_{\mathrm{unused}} \equiv 0$ (0 B)", ha="center", va="center", fontsize=5.0, color=N_INK, zorder=5)

    # Right: Tall Free-Energy Router block
    _arr(ax, (0.685, 0.58), (0.745, 0.58), color=N_INK, lw=0.95)
    _box(ax, 0.75, 0.24, 0.22, 0.68, fc=N_PALE, ec="#444444", lw=0.6, r=0.02, z=3)
    ax.text(0.86, 0.85, "Free-Energy\nRouter", ha="center", va="top", fontsize=5.9, fontweight="bold", color=N_INK, zorder=4)
    ax.text(0.86, 0.56, r"$\mathcal{L}_{\mathrm{virt}} + \beta$" + "\n<\n" + r"$\min_s \mathcal{L}_s$",
            ha="center", va="center", fontsize=5.8, color=N_BLUE, zorder=4)
    ax.text(0.86, 0.33, "Spawn vs.\nReuse", ha="center", va="center", fontsize=5.4, fontweight="bold", color=N_ORANGE, zorder=4)

    # Bottom AlphaFold recycling bar
    _box(ax, 0.17, 0.05, 0.80, 0.085, fc=N_RECYC, ec="#5D7D9A", lw=0.55, r=0.012, z=3)
    ax.text(0.57, 0.092, r"$\leftarrow$ Strict prequential recycling: Predict $\rightarrow$ Reveal $y_t$ $\rightarrow$ Route / Spawn $\rightarrow$ Update active slot",
            ha="center", va="center", fontsize=5.2, color=N_INK, zorder=4)


# =============================================================================
# FIG 4A: Clean White-Paper Dendritic Filopodia Lifecycle & Hardware Bifurcation
# =============================================================================
def draw_schematic_fig4(ax: plt.Axes) -> None:
    _setup(ax)

    # Smooth curved dendrite shaft floating cleanly on pure white paper!
    xs = np.linspace(0.04, 0.96, 80)
    y_mid = 0.30 + 0.020 * np.sin(2.0 * np.pi * (xs - 0.04) / 0.92)
    thick = 0.032 * (1.12 - 0.20 * (xs - 0.04))
    ax.fill_between(xs, y_mid - thick, y_mid + thick, color="#D4E4F0", edgecolor=N_BLUE, lw=0.75, zorder=3)
    ax.text(0.50, 0.30, "Frozen Slow-Weight Dendritic Shaft", ha="center", va="center",
            fontsize=5.4, fontweight="bold", color=N_BLUE, zorder=4)

    # 3 clean pastel stage zones (P-NET pill aesthetic, zero outer borders!)
    stages = [
        (0.04, "#FEF2CC", "1. Exploratory birth",     r"$\min(D_t,B) > h(m_t)$" + "\nCap M* = 9",      N_AMBER),
        (0.37, "#D9E8F6", "2. Mature consolidation",  "Repeated regime recall\nTracks K_eff (r=0.97)",  N_BLUE),
        (0.70, "#FDE3D2", "3. Selective pruning",     "Silent slots pruned\n-57.9% MAE, -14.5% KB",     N_ORANGE),
    ]
    for sx, pfc, title, desc, col in stages:
        ax.add_patch(FancyBboxPatch((sx, 0.58), 0.26, 0.32, boxstyle="round,pad=0.005,rounding_size=0.02",
                                    facecolor=pfc, edgecolor="none", zorder=1))
        ax.text(sx + 0.13, 0.87, title, ha="center", va="top", fontsize=5.8, fontweight="bold", color=col, zorder=4)
        ax.text(sx + 0.13, 0.74, desc, ha="center", va="top", fontsize=5.2, color=N_INK, zorder=4)

    # Sprouting filopodia / mushroom spines / pruned spines
    for fx in [0.11, 0.17, 0.23]:
        yb = 0.30 + 0.020 * np.sin(2.0 * np.pi * (fx - 0.04) / 0.92) + 0.028
        ax.plot([fx, fx + 0.006], [yb, 0.54], color=N_AMBER, lw=1.2, zorder=5)
        ax.add_patch(Circle((fx + 0.006, 0.545), 0.012, facecolor=N_AMBER, edgecolor=N_INK, lw=0.5, zorder=6))
    for fx in [0.44, 0.50, 0.56]:
        yb = 0.30 + 0.020 * np.sin(2.0 * np.pi * (fx - 0.04) / 0.92) + 0.026
        ax.plot([fx, fx], [yb, 0.525], color=N_BLUE, lw=2.0, zorder=5)
        ax.add_patch(Circle((fx, 0.54), 0.020, facecolor=N_BLUE, edgecolor=N_INK, lw=0.6, zorder=6))
    for fx in [0.78, 0.88]:
        yb = 0.30 + 0.020 * np.sin(2.0 * np.pi * (fx - 0.04) / 0.92) + 0.024
        ax.plot([fx, fx], [yb, 0.53], color=N_ORANGE, lw=0.95, ls=":", zorder=5)
        ax.scatter([fx], [0.545], marker="x", s=22, color=N_ORANGE, lw=1.2, zorder=6)

    _arr(ax, (0.308, 0.74), (0.362, 0.74), color=N_INK, lw=1.0)
    _arr(ax, (0.638, 0.74), (0.692, 0.74), color=N_INK, lw=1.0)

    # Bottom hardware coupling recycling bar (AlphaFold style)
    _box(ax, 0.04, 0.05, 0.92, 0.09, fc=N_RECYC, ec="#5D7D9A", lw=0.55, r=0.012, z=3)
    ax.text(0.50, 0.095, "Real Hardware Bifurcation:  Apple CPU (3.71 ms/ev, β*=0.00)  vs.  Apple MPS GPU (33.69 ms/ev, β*=0.25, 9.09x)",
            ha="center", va="center", fontsize=5.1, color=N_INK, zorder=4)


# =============================================================================
# FIG 5A: 1:1 Clone of Nature 2019 Steinmetz Fig. 1h-j + Macaque Cortical Law
# =============================================================================
def draw_schematic_fig5(ax: plt.Axes) -> None:
    _setup(ax)

    # Left: Macaque Cortical Hierarchy + 29x29 FLN Matrix (Pure white paper!)
    ax.text(0.22, 0.95, "Primate & C. elegans Wiring Law", ha="center", va="top",
            fontsize=6.0, fontweight="bold", color=N_INK)
    for ax_x, lbl in [(0.06, "V1"), (0.18, "V4"), (0.30, "PFC")]:
        _box(ax, ax_x - 0.036, 0.36, 0.072, 0.38, fc="white", ec=N_INK, lw=0.65, r=0.010, z=3)
        ax.text(ax_x, 0.71, lbl, ha="center", va="top", fontsize=5.5, fontweight="bold", color=N_INK, zorder=4)
        ax.add_patch(Rectangle((ax_x - 0.026, 0.52), 0.052, 0.085, facecolor="#D9E8F6", edgecolor="none", zorder=4))
        ax.text(ax_x, 0.562, "L2/3", ha="center", va="center", fontsize=4.6, color=N_BLUE, zorder=5)
        ax.add_patch(Rectangle((ax_x - 0.026, 0.40), 0.052, 0.085, facecolor="#F5DFEB", edgecolor="none", zorder=4))
        ax.text(ax_x, 0.442, "L5/6", ha="center", va="center", fontsize=4.6, color=N_PINK, zorder=5)

    _arr(ax, (0.095, 0.58), (0.145, 0.58), color=N_BLUE, lw=1.2, rad=-0.20, ms=5.5)
    _arr(ax, (0.145, 0.44), (0.095, 0.44), color=N_PINK, lw=1.2, rad=-0.20, ms=5.5)
    _arr(ax, (0.08, 0.76), (0.29, 0.76), color=N_ORANGE, lw=0.95, ls="--", rad=-0.18, ms=5.5)
    ax.text(0.185, 0.84, "Long d: Reciprocity 91.8% -> 48.0%", ha="center", va="center",
            fontsize=5.0, color=N_ORANGE, fontweight="bold")

    mat_fln = np.exp(-0.75 * np.abs(np.subtract.outer(np.arange(5), np.arange(5))))
    _mini_mat(ax, 0.365, 0.40, 0.085, 0.30, mat_fln, lambda v: plt.cm.PuBu(0.12 + 0.8 * v), ec=N_INK, z=4)
    ax.text(0.407, 0.36, "29x29 FLN", ha="center", va="top", fontsize=4.8, color=N_GREY)
    ax.text(0.22, 0.16, "Macaque p=0.0002 | C. elegans p=0.0010", ha="center", va="center", fontsize=5.2, color=N_GREY)

    # Right: Steinmetz Fig. 1h Sagittal Mouse Brain + Multi-color Neuropixels Tracks + Fig. 1j Raster
    ax.text(0.73, 0.95, "Living Mouse Neuropixels (39 Sessions, 10 Mice)", ha="center", va="top",
            fontsize=6.0, fontweight="bold", color=N_INK)
    verts = [(0.50, 0.44), (0.52, 0.55), (0.57, 0.66), (0.64, 0.71), (0.72, 0.72),
             (0.78, 0.67), (0.81, 0.59), (0.83, 0.50), (0.80, 0.38), (0.74, 0.33),
             (0.66, 0.31), (0.58, 0.33), (0.53, 0.38)]
    ax.add_patch(Polygon(verts, closed=True, facecolor="white", edgecolor=N_INK, lw=0.9, zorder=3))
    for p0, p1, col in [
        ((0.58, 0.74), (0.60, 0.43), N_BLUE),
        ((0.63, 0.76), (0.64, 0.40), N_ORANGE),
        ((0.68, 0.75), (0.66, 0.44), N_AMBER),
        ((0.72, 0.73), (0.70, 0.46), N_PINK),
        ((0.76, 0.70), (0.74, 0.47), N_GREEN),
    ]:
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=col, lw=1.25, zorder=5, solid_capstyle="round")
    ax.text(0.66, 0.80, "Sagittal tracks (33,958 neurons)", ha="center", va="bottom", fontsize=5.0, color=N_GREY)

    # Crisp borderless Spike Raster (Steinmetz Fig. 1j aesthetic!)
    rng = np.random.default_rng(42)
    for row_i in range(16):
        ry = 0.33 + row_i * 0.026
        spks = rng.uniform(0.86, 0.98, size=rng.integers(4, 10))
        ax.scatter(spks, [ry]*len(spks), s=1.8, color=N_BLUE if row_i % 2 == 0 else "#4A89B8", marker="|", lw=0.65, zorder=5)
    ax.plot([0.905, 0.905], [0.32, 0.76], color=N_INK, lw=0.6, zorder=6)
    ax.text(0.905, 0.78, "Feedback", ha="center", va="bottom", fontsize=4.9, color=N_INK)
    ax.text(0.73, 0.16, "Zero-leakage LOMO R²=0.954 | Error brake -7.71% | 10-ms adj p=0.024",
            ha="center", va="center", fontsize=5.1, color=N_BLUE, fontweight="bold")
