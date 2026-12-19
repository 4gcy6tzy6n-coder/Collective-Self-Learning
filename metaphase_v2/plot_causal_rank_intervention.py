"""Plot publication-grade Causal Effective-Rank Intervention Figure (d=256 FIXED, Code LM, n=5 pre-registered seeds)."""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


def make_figure(
    causal_path: str = "results_v2/causal_rank_intervention.json",
    merged_path: str = "results_v2/crossdomain_scaling_5scales_merged.json",
    out_path: str = "results_v2/fig_v2_causal_rank_intervention.png",
) -> None:
    dc = json.load(open(causal_path))
    dm = json.load(open(merged_path))

    # Collect causal ranks from causal_rank_intervention.json + full-rank r=256 from identical d=256 run
    ranks = sorted([int(k) for k in dc["runs"]["code_lm"].keys() if len(dc["runs"]["code_lm"][k]) >= 3])
    pts = []
    for r in ranks:
        r_str = str(r)
        seeds = sorted(dc["runs"]["code_lm"][r_str].keys(), key=int)
        fix = [dc["runs"]["code_lm"][r_str][s]["Fixed"]["test_utility"] for s in seeds]
        one = [dc["runs"]["code_lm"][r_str][s]["BestSingle_ValSel"]["test_utility"] for s in seeds]
        a6_2 = [dc["runs"]["code_lm"][r_str][s]["All6_MP2"]["test_utility"] for s in seeds]
        a6_3 = [dc["runs"]["code_lm"][r_str][s]["All6_MP3"]["test_utility"] for s in seeds]
        mr = [dc["runs"]["code_lm"][r_str][s]["All6_MP3"]["measured_eff_rank"] for s in seeds]
        adv = np.array(a6_3) - np.array(one)
        pts.append({
            "r": r, "n": len(seeds), "meas_rank": float(np.mean(mr)),
            "fix": float(np.mean(fix)), "one": float(np.mean(one)),
            "a6_2": float(np.mean(a6_2)), "a6_3": float(np.mean(a6_3)),
            "adv_mean": float(np.mean(adv)), "adv_se": float(np.std(adv) / np.sqrt(len(adv))),
            "per_seed_adv": adv.tolist(),
        })

    # Append exact full-rank r=256 (identical task, d_model=256, seeds 100..104, steps=240)
    if 256 not in ranks:
        seeds = sorted(dm["runs"]["code_lm"]["256"].keys(), key=int)
        fix = [dm["runs"]["code_lm"]["256"][s]["Fixed"]["test_utility"] for s in seeds]
        one = [dm["runs"]["code_lm"]["256"][s]["BestSingle_ValSel"]["test_utility"] for s in seeds]
        a6_2 = [dm["runs"]["code_lm"]["256"][s]["All6_MP2"]["test_utility"] for s in seeds]
        a6_3 = [dm["runs"]["code_lm"]["256"][s]["All6_MP3"]["test_utility"] for s in seeds]
        mr = [dm["runs"]["code_lm"]["256"][s]["All6_MP3"]["eff_rank"] for s in seeds]
        adv = np.array(a6_3) - np.array(one)
        pts.append({
            "r": 256, "n": len(seeds), "meas_rank": float(np.mean(mr)),
            "fix": float(np.mean(fix)), "one": float(np.mean(one)),
            "a6_2": float(np.mean(a6_2)), "a6_3": float(np.mean(a6_3)),
            "adv_mean": float(np.mean(adv)), "adv_se": float(np.std(adv) / np.sqrt(len(adv))),
            "per_seed_adv": adv.tolist(),
        })

    # Compute paired causal shift: Full-Rank (r=256) vs Low-Rank (r=8)
    adv_low = np.array(pts[0]["per_seed_adv"])
    adv_high = np.array(pts[-1]["per_seed_adv"])
    n_pair = min(len(adv_low), len(adv_high))
    t_shift, p_shift = stats.ttest_rel(adv_high[:n_pair], adv_low[:n_pair])
    print(f"Causal Shift (r=256 vs r=8, fixed d=256, n={n_pair}): delta_Adv = {np.mean(adv_high[:n_pair]-adv_low[:n_pair]):+.4f}, t={t_shift:.3f}, p={p_shift:.4g}")
    for p in pts:
        print(f"  r={p['r']:3d} (MeasRank={p['meas_rank']:5.1f}, n={p['n']}) | Fix={p['fix']:+.4f} | 1Mod={p['one']:+.4f} | All6_MP2={p['a6_2']:+.4f} | All6_MP3={p['a6_3']:+.4f} | CollAdv={p['adv_mean']:+.4f}")

    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.22})
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=220)

    xs = [p["meas_rank"] for p in pts]
    ax = axes[0]
    ax.plot(xs, [p["fix"] for p in pts], "s--", color="#64748B", linewidth=1.8, label="Fixed (000000)")
    ax.plot(xs, [p["one"] for p in pts], "D-", color="#3B82F6", linewidth=2.1, label="Best Single (Meta-Val selected)")
    ax.plot(xs, [p["a6_2"] for p in pts], "v:", color="#F59E0B", linewidth=1.9, label="All-6 (MP2 Coupled)")
    ax.plot(xs, [p["a6_3"] for p in pts], "o-", color="#0F766E", linewidth=2.6, markersize=6.5, label="All-6 (MP3 Brain-Silicon)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Measured Effective Representation Rank (log₂ scale)")
    ax.set_ylabel("Held-Out Test Utility U (higher is better)")
    ax.set_title("A. Fixed 3.89M Model (d=256): Rank Intervention", fontweight="bold", loc="left")
    ax.legend(fontsize=8.0, loc="lower left", frameon=True)

    ax = axes[1]
    advs = [p["adv_mean"] for p in pts]
    ses = [p["adv_se"] for p in pts]
    ax.errorbar(xs, advs, yerr=ses, fmt="o-", color="#0F766E", linewidth=2.5, markersize=7, capsize=3.5, label="U(All-6 MP3) − U(Best Single)")
    ax.axhline(0.0, color="#111111", linestyle="--", linewidth=1.1)
    ax.fill_between(xs, 0, [max(0, a) for a in advs], color="#0F766E", alpha=0.12)
    ax.fill_between(xs, [min(0, a) for a in advs], 0, color="#DC2626", alpha=0.10)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Measured Effective Representation Rank (log₂ scale)")
    ax.set_ylabel("Collective Advantage: U(All-6 MP3) − U(Best Single)")
    ax.set_title(f"B. Causal Phase Flip (r=8 → 256: Δ={np.mean(adv_high[:n_pair]-adv_low[:n_pair]):+.3f}, p={p_shift:.3f})", fontweight="bold", loc="left")
    ax.text(8.5, -0.15, "Low Causal Rank:\nSingle-Module Wins", color="#DC2626", fontsize=8.0, fontweight="bold")
    ax.text(65, 0.055, "High Causal Rank:\nCollective All-6 Wins", color="#0F766E", fontsize=8.0, fontweight="bold")

    fig.suptitle(
        "Causal Proof of Pillar 1: Effective Representation Rank Controls Collective Self-Evolution (Fixed Task & 3.89M Params)",
        fontsize=11.3, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    make_figure()
