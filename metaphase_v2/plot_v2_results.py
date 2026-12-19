"""Publication-grade MetaPhase 2.0 Diagnostic Figure Builder (H1-H5).

Generates a 4-panel figure per task from `results_v2/{task}_enum64.json`, `{task}_controls8.json`,
and `{task}_summary.json`:
  (a) H3 Participation Curve: Test Utility (raw & net) vs. active module count k = 0..6
  (b) Synergy Matrix I_ij (6x6 heatmap of marginalized pairwise module interactions)
  (c) 8-Control Paradigm Comparison (Fixed, Orig MetaPhase, Independent, Global, CF, Multi-TS, Adaptive, Oracle)
  (d) H2 Functional Sacrifice: Local Metric Delta vs. Global Utility Gain
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np


SHORT_MOD = ["M1\nData", "M2\nArch", "M3\nLoss", "M4\nOpt", "M5\nMem", "M6\nComp"]


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_task_summary(task: str, res_dir: str = "results_v2", out_dir: str = "results_v2") -> str:
    enum_data = load_json(os.path.join(res_dir, f"{task}_enum64.json"))
    ctrl_data = load_json(os.path.join(res_dir, f"{task}_controls8.json"))
    summ_data = load_json(os.path.join(res_dir, f"{task}_summary.json"))

    plt.rcParams.update({
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6), dpi=180)
    fig.suptitle(f"MetaPhase 2.0 — Collective Self-Learning Analysis ({task.upper()})", fontsize=12, fontweight="bold")

    # Panel A: H3 Participation Curve (k = 0..6)
    ax = axes[0, 0]
    curve = summ_data["hypotheses"]["H3_participation_curve"]
    ks = list(range(7))
    mean_u = [curve[str(k)]["mean_u"] for k in ks]
    max_u = [curve[str(k)]["max_u"] for k in ks]
    mean_net = [curve[str(k)]["mean_u_net"] for k in ks]
    ax.plot(ks, max_u, "o-", color="#1f77b4", lw=2.0, label="Best Mask U_test (k)")
    ax.plot(ks, mean_u, "s--", color="#4c78a8", lw=1.5, label="Mean Mask U_test (k)")
    ax.plot(ks, mean_net, "^:", color="#e45756", lw=1.6, label="Mean Net Utility (incl. adapt cost)")
    ax.set_xticks(ks)
    ax.set_xlabel("Number of Active Self-Learning Modules (k)")
    ax.set_ylabel("Held-out Test System Utility U(z)")
    ax.set_title("(a) H3: Adaptive Participation Curve (2^6 = 64 Masks)")
    ax.legend(fontsize=8, frameon=False)

    # Panel B: 6x6 Pairwise Synergy Matrix I_ij
    ax = axes[0, 1]
    syn = np.array(enum_data["synergy"]["avg_synergy_matrix"], dtype=np.float64)
    vmax = max(float(np.max(np.abs(syn))), 1e-4)
    im = ax.imshow(syn, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.set_xticklabels(SHORT_MOD, fontsize=8)
    ax.set_yticklabels(SHORT_MOD, fontsize=8)
    ax.grid(False)
    for i in range(6):
        for j in range(6):
            if i != j:
                ax.text(j, i, f"{syn[i, j]:+.3f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Synergy I_ij")
    ax.set_title("(b) Marginalized Pairwise Synergy Matrix I_ij")

    # Panel C: 8-Control Paradigm Comparison
    ax = axes[1, 0]
    order = [
        ("fixed", "Fixed"),
        ("orig_metaphase", "MetaPhase 1.0"),
        ("independent", "Independent"),
        ("global_reward", "Global Rew"),
        ("counterfactual", "Counterfact."),
        ("multi_timescale", "Multi-TS"),
        ("adaptive_participation", "Adaptive m"),
        ("oracle", "Oracle (64)"),
    ]
    labels, means, stds = [], [], []
    for key, label in order:
        if key in ctrl_data:
            labels.append(label)
            means.append(ctrl_data[key]["summary"]["test_utility"]["mean"])
            stds.append(ctrl_data[key]["summary"]["test_utility"]["std"])
    y_pos = np.arange(len(labels))
    colors = ["#888888", "#6baed6", "#e45756", "#f58518", "#72b7b2", "#54a24b", "#b279a2", "#2b5c8f"]
    ax.barh(y_pos, means, xerr=stds, color=colors[: len(labels)], alpha=0.88, capsize=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Held-out Test Utility U_test (higher is better)")
    ax.set_title("(c) H1/H4: 8-Control Paradigm Comparison")

    # Panel D: H2 Functional Sacrifice + Shapley Attribution
    ax = axes[1, 1]
    h2 = summ_data["hypotheses"].get("H2_functional_sacrifice", {}).get("per_module", {})
    shap = enum_data.get("shapley_values", {})
    mod_keys = list(shap.keys())
    x = np.arange(len(mod_keys))
    shap_vals = [shap[k] for k in mod_keys]
    loc_deltas = [h2[k]["local_delta"] if k in h2 else 0.0 for k in mod_keys]
    w = 0.36
    ax.bar(x - w / 2, shap_vals, width=w, color="#2b5c8f", label="Shapley Global Credit (phi_i)")
    ax.bar(x + w / 2, loc_deltas, width=w, color="#e45756", alpha=0.85, label="Local Metric Delta (Global - Indep)")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT_MOD, fontsize=8)
    ax.set_ylabel("Attribution / Local Delta")
    ax.set_title("(d) H2: Functional Sacrifice vs. Shapley Credit")
    ax.legend(fontsize=8, frameon=False)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = os.path.join(out_dir, f"fig_v2_{task}_analysis.png")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--res-dir", type=str, default="results_v2")
    args = parser.parse_args()
    plot_task_summary(args.task, res_dir=args.res_dir, out_dir=args.res_dir)


if __name__ == "__main__":
    main()
