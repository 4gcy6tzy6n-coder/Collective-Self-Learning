"""Authentic Science Magazine Data-Figure Visual Grammar (Matplotlib Style + Helpers).

Distilled directly from 2024-2025 Science Open-Access Research Articles (PMC7616439, PMC7618349, PMC12614222)
and AAAS Science Art Department specifications:
  1. Sans-serif typography (Helvetica/Arial/DejaVu Sans), 7-8 pt labels, 10.5 pt bold outer panel letters (A, B, C...).
  2. Clean 0.6 pt bottom/left spines only, top/right spines OFF, outward 3 pt ticks, ZERO background gridlines.
  3. Colorblind-safe muted editorial palette (Deep Teal, Vermilion, Slate, Ochre, Steel Blue).
  4. Always plot raw individual replicates (seeds/mice) or paired slope lines behind mean +/- SEM.
  5. Direct inline curve labels & estimation plots instead of cluttered legend boxes or text callout boxes.
  6. 100% pure-vector CID TrueType PDF output (pdf.fonttype = 42, zero raster objects, zero Type 3 fonts).
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# AAAS Science-inspired colorblind-safe muted editorial palette
SCI_COLORS = {
    "teal":      "#00798C",  # Primary / Our method
    "vermilion": "#D1495B",  # Secondary highlight / Alert / Unregularized
    "ochre":     "#EDAE49",  # Baseline / Warm accent
    "navy":      "#1D3557",  # Dark structural / Oracle
    "steel":     "#457B9D",  # Neutral comparison
    "slate":     "#6C757D",  # Muted baseline
    "lightgrey": "#CED4DA",  # Reference / Subtle divider
}


def apply_science_style() -> None:
    """Apply authentic Science magazine rcParams globally."""
    mpl.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.titleweight": "normal",
        "axes.labelsize": 8.0,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": 7.0,
        "lines.linewidth": 1.4,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
    })


def add_panel_label(ax: plt.Axes, letter: str, x: float = -0.14, y: float = 1.07) -> None:
    """Place bold uppercase panel letter cleanly OUTSIDE the top-left of the axes (Science house style)."""
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=11.0,
        fontweight="bold",
        va="top",
        ha="left",
        color="#111111",
    )


def plot_paired_estimation(
    ax: plt.Axes,
    y_left: np.ndarray,
    y_right: np.ndarray,
    labels: tuple[str, str],
    col_left: str,
    col_right: str,
    ylabel: str,
    p_text: str,
) -> None:
    """Science-style paired slopegraph + mean +/- SEM bars (no naked bar charts!)."""
    x0, x1 = 0.0, 1.0
    # Individual paired seed lines (translucent)
    for a, b in zip(y_left, y_right):
        ax.plot([x0, x1], [a, b], color="#ADB5BD", linewidth=0.75, alpha=0.75, zorder=1)
    # Individual seed dots
    ax.scatter(np.full_like(y_left, x0), y_left, color=col_left, s=22, alpha=0.65, edgecolors="white", linewidth=0.4, zorder=3)
    ax.scatter(np.full_like(y_right, x1), y_right, color=col_right, s=22, alpha=0.65, edgecolors="white", linewidth=0.4, zorder=3)
    # Offset mean +/- SEM markers cleanly beside raw points
    m0, se0 = float(np.mean(y_left)), float(np.std(y_left, ddof=1) / np.sqrt(len(y_left)))
    m1, se1 = float(np.mean(y_right)), float(np.std(y_right, ddof=1) / np.sqrt(len(y_right)))
    ax.errorbar([x0 - 0.18], [m0], yerr=[se0], fmt="o", color=col_left, markersize=5.0, elinewidth=1.3, capsize=2.5, zorder=5)
    ax.errorbar([x1 + 0.18], [m1], yerr=[se1], fmt="o", color=col_right, markersize=5.0, elinewidth=1.3, capsize=2.5, zorder=5)
    # Crisp significance bracket
    ymax = max(float(np.max(y_left)), float(np.max(y_right)))
    ymin = min(float(np.min(y_left)), float(np.min(y_right)))
    span = max(1e-6, ymax - ymin)
    by = ymax + 0.10 * span
    ax.plot([x0, x0, x1, x1], [by - 0.03 * span, by, by, by - 0.03 * span], color="#222222", linewidth=0.75)
    ax.text(0.5, by + 0.03 * span, p_text, ha="center", va="bottom", fontsize=7.0, color="#111111")

    ax.set_xlim(-0.42, 1.42)
    ax.set_ylim(ymin - 0.12 * span, by + 0.18 * span)
    ax.set_xticks([x0, x1])
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
