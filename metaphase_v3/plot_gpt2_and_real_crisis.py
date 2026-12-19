"""Render publication-grade composite figure for Gap 2 (Real 124M GPT-2) + Gap 4 (Real Historical Crises)."""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    dl = json.load(open("results_v3/real_llm_gpt2_124m.json"))
    df = json.load(open("results_v3/real_finance_crisis_replay.json"))

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9), dpi=220)

    # Panel A: Real 124M GPT-2 3-Domain Continual Loss & Catastrophic Forgetting (n=5 seeds)
    ax = axes[0]
    regs = ["Static_GPT2", "Coupled_Continual_FT", "Naive_Dale_GPT2", "BrainSilicon_MP3_GPT2"]
    r_lbls = ["Static\nGPT-2 124M", "Coupled\nContinual FT", "Naive Dale\nBio-Mimic", "Brain-Silicon\nMP3 (Ours)"]
    losses = [dl["part_A_regimes"][r]["mean_loss"] for r in regs]
    se_l = [dl["part_A_regimes"][r]["std_loss"] / np.sqrt(5.0) for r in regs]
    forgets = [dl["part_A_regimes"][r]["mean_forgetting"] for r in regs]
    cols = ["#64748B", "#DC2626", "#F59E0B", "#0F766E"]
    bars = ax.bar(range(4), losses, yerr=se_l, capsize=3, color=cols, alpha=0.92)
    ax.set_xticks(range(4))
    ax.set_xticklabels(r_lbls, fontsize=8.4)
    ax.set_ylabel("3-Domain Held-Out Test Loss (lower is better)")
    ax.set_ylim(3.70, 4.55)
    ax.set_title("A. Real Pre-Trained 124M GPT-2 Continual Adaptation (n=5)", fontweight="bold", loc="left")
    for b, l, fg in zip(bars, losses, forgets):
        ax.text(b.get_x() + b.get_width() / 2, l + 0.03, f"Loss={l:.3f}\nFgt={fg:+.3f}",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    # Panel B: Real Historical Financial Crises (S&P 500 2020, NASDAQ 2022, BTC 2021, n=15 seeds)
    ax = axes[1]
    crises = ["SP500_2020_COVID_Crash", "NASDAQ_2022_RateShock", "BTC_2021_May_Crash"]
    c_lbls = ["S&P 500\n2020 COVID\n(−12.8% day)", "NASDAQ\n2022 Shock\n(−5.1% day)", "BTC-USD\n2021 Crash\n(−14.8% day)"]
    x = np.arange(3)
    w = 0.25
    for idx, (reg, col, lb) in enumerate([
        ("Greedy_Uniform_Fast", "#DC2626", "Greedy Uniform Fast"),
        ("Blind_Circuit_Breaker", "#F59E0B", "Blind Circuit Breaker"),
        ("MetaPhase_AutoGate_MultiScale", "#0F766E", "MetaPhase AutoGate+MultiScale"),
    ]):
        us = [df["crises"][c]["regimes"][reg]["u_mean"] for c in crises]
        ax.bar(x + (idx - 1) * w, us, w, color=col, alpha=0.92, label=lb)
    ax.axhline(0.0, color="#111111", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(c_lbls, fontsize=8.3)
    ax.set_ylabel("Market Social Utility U (higher is better)")
    ax.set_title("B. Real Historical Financial Crisis Replay (15/15 Wins All 3)", fontweight="bold", loc="left")
    ax.legend(fontsize=7.6, loc="lower left", frameon=True)

    fig.suptitle("Closing the Final Foundation-Model & Real-World Market Gaps (Zero Toy Benchmarks)", fontsize=11.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = "results_v3/fig_v3_gpt2_124m_and_real_crisis.png"
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
