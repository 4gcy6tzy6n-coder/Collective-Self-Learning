"""Plot publication-grade Figure 3: 5-Scale (68K -> 15.3M) x 3-Domain Capacity & Effective-Rank Phase Transition."""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_figure(
    json_path: str = "results_v2/crossdomain_scaling_5scales_merged.json",
    out_path: str = "results_v2/fig_v2_crossdomain_scaling_5scales.png",
) -> None:
    with open(json_path) as f:
        data = json.load(f)

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), dpi=220)
    widths = ["32", "64", "128", "256", "512"]
    x = np.arange(len(widths))

    dom_specs = [
        ("code_lm", "A. Python Code LM (72K → 15.35M params)", axes[0, 0]),
        ("mqar", "B. MQAR Long-Range Memory (68K → 15.29M params)", axes[0, 1]),
        ("vision", "C. Vision (66K → 15.24M params)", axes[1, 0]),
    ]

    for dom, title, ax in dom_specs:
        s = data["summary"][dom]
        fix = [s[w]["Fixed"]["u_mean"] for w in widths]
        one = [s[w]["BestSingle_ValSel"]["u_mean"] for w in widths]
        m24_3 = [s[w]["M24_MP3"]["u_mean"] for w in widths]
        a6_2 = [s[w]["All6_MP2"]["u_mean"] for w in widths]
        dale = [s[w]["All6_NaiveDale"]["u_mean"] for w in widths]
        a6_3 = [s[w]["All6_MP3"]["u_mean"] for w in widths]

        ax.plot(x, fix, "s--", color="#64748B", linewidth=1.7, label="Fixed (000000)")
        ax.plot(x, one, "D-", color="#3B82F6", linewidth=1.9, label="Best Single (Meta-Val selected)")
        ax.plot(x, [s[w]["M24_MP2"]["u_mean"] for w in widths], "^:", color="#9054a0", label="M2+M4 (MP2)")
        ax.plot(x, m24_3, "^-", color="#14B8A6", linewidth=1.8, alpha=0.85, label="M2+M4 (MP3 E/I)")
        ax.plot(x, a6_2, "v:", color="#F59E0B", linewidth=1.8, label="All-6 (MP2 Coupled)")
        ax.plot(x, dale, "x--", color="#DC2626", linewidth=1.8, label="All-6 (Naive Dale's Law)")
        ax.plot(x, a6_3, "o-", color="#0F766E", linewidth=2.6, markersize=6.5, label="All-6 (MP3 Brain-Silicon)")

        ax.set_xticks(x)
        ax.set_xticklabels([f"d={w}" for w in widths])
        ax.set_ylabel("Held-Out Test Utility U (higher is better)")
        ax.set_title(title, fontweight="bold", loc="left")
        if dom == "code_lm":
            ax.legend(fontsize=7.6, loc="lower left", frameon=True, framealpha=0.92)

    # Panel D: Geometric Mechanism — Effective Representation Rank vs. Collective Gain (All6_MP3 - 1Mod)
    ax = axes[1, 1]
    dom_colors = {"code_lm": "#0F766E", "mqar": "#2563EB", "vision": "#DC2626"}
    dom_labels = {"code_lm": "Python Code LM", "mqar": "MQAR Memory", "vision": "Vision"}
    for dom in ["code_lm", "mqar", "vision"]:
        s = data["summary"][dom]
        ranks = [s[w]["All6_MP3"]["eff_rank_mean"] for w in widths]
        gains = [s[w]["All6_MP3"]["u_mean"] - s[w]["BestSingle_ValSel"]["u_mean"] for w in widths]
        ax.plot(ranks, gains, "o-", color=dom_colors[dom], linewidth=2.2, markersize=6.5, label=dom_labels[dom])
        for w, r, g in zip(widths, ranks, gains):
            if w in ("32", "256", "512"):
                ax.annotate(f"d={w}", (r, g), textcoords="offset points", xytext=(5, 4), fontsize=7.5, color=dom_colors[dom])
    ax.axhline(0.0, color="#111111", linewidth=1.0, linestyle="--")
    ax.set_xlabel("Effective Representation Rank (SVD Entropy of Hidden States)")
    ax.set_ylabel("Collective Advantage: U(All-6 MP3) − U(Best Single)")
    ax.set_title("D. Effective rank and all-six gain over one module", fontweight="bold", loc="left")
    ax.legend(fontsize=8.2, loc="lower right", frameon=True)

    fig.suptitle(
        "Test utility by width and task   |   65,744 to 15,349,240 parameters, five seeds",
        fontsize=11.8, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    make_figure()
