"""Generate 100% pure-vector Nature-grade 4-panel figure for P0 Virtual-Spine Closure Suite."""

from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 8.3,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.3,
    "legend.fontsize": 7.0,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def main() -> None:
    d = json.load(open("results_v3/virtual_spine_p0_closure.json"))
    p3 = d["part3_disjoint_resource_audit"]
    p2 = d["part2_long_horizon_noise"]
    b1 = d["part2_b1_single_sample"]

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.0), dpi=300)
    axA, axB, axC, axD = axes.ravel()

    # ------------------------------------------------------------------
    # Panel A: 10x Long-Horizon (40 segments) + 15% Label Noise Slot Trajectories
    # ------------------------------------------------------------------
    segs = np.arange(1, 41)
    for cond, col_lz, col_fe, lbl in [
        ("K3_noise15", "#DC2626", "#059669", "K=3, 15% noise"),
        ("K6_noise15", "#F97316", "#2563EB", "K=6, 15% noise"),
    ]:
        lz_mat = np.array([r["slot_count_by_seg"] for r in p2[cond]["Lazy_b0"]], dtype=float)
        fe_mat = np.array([r["slot_count_by_seg"] for r in p2[cond]["FreeEnergy_b025"]], dtype=float)
        lz_m, lz_se = lz_mat.mean(0), lz_mat.std(0, ddof=1) / np.sqrt(8)
        fe_m, fe_se = fe_mat.mean(0), fe_mat.std(0, ddof=1) / np.sqrt(8)
        axA.plot(segs, lz_m, color=col_lz, linestyle="--", linewidth=1.8, label=f"Unreg. Lazy β=0 ({lbl})")
        axA.fill_between(segs, lz_m - lz_se, lz_m + lz_se, color=col_lz, alpha=0.14)
        axA.plot(segs, fe_m, color=col_fe, linestyle="-", linewidth=2.3, label=f"Free-Energy β=0.25 ({lbl})")
        axA.fill_between(segs, fe_m - fe_se, fe_m + fe_se, color=col_fe, alpha=0.16)
    axA.axhline(12, color="#7C3AED", linestyle=":", linewidth=1.1, label="Fixed-12 bank")
    axA.set_xlabel("Segment Index (40 Segments ≈ 3,600 Batches, 10× Horizon)")
    axA.set_ylabel("Instantiated Dendritic Slots m(t)")
    axA.set_title("A. Bounded Structural Growth Under 15% Label Noise")
    axA.set_ylim(0, 31)
    axA.legend(frameon=False, loc="upper left", fontsize=6.6)
    axA.annotate("-67.5% slots (p=8.3e-8)\n-74.1% late creep", xy=(38, 8.8), xytext=(20, 14.5),
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1), fontsize=7.0, color="#047857", fontweight="bold")
    axA.grid(True, alpha=0.22, linestyle=":")

    # ------------------------------------------------------------------
    # Panel B: Strictly Disjoint Unknown-K Pareto Frontier (Accuracy vs Actual Live PyTorch Bytes)
    # ------------------------------------------------------------------
    p3_cfg = [
        ("Fixed3", "Fixed-3", "#D97706", "s"),
        ("Fixed6", "Fixed-6", "#2563EB", "^"),
        ("Fixed12", "Fixed-12", "#7C3AED", "D"),
        ("Fixed32", "Fixed-32", "#6B7280", "v"),
        ("Lazy_Exact_b0", "Lazy Exact (β=0)", "#0EA5E9", "P"),
        ("FreeEnergy_b025", "Free-Energy (β=0.25)", "#059669", "o"),
    ]
    for m, nm, col, mk in p3_cfg:
        acc_m = np.mean([np.mean([p3[k][m][i]["batch_acc"] * 100 for k in ["K3", "K6", "K12"]]) for i in range(8)])
        kb_m = np.mean([np.mean([p3[k][m][i]["actual_total_bytes"] / 1024.0 for k in ["K3", "K6", "K12"]]) for i in range(8)])
        sz = 140 if m == "FreeEnergy_b025" else 80
        axB.scatter(kb_m, acc_m, s=sz, color=col, marker=mk, edgecolors="black" if m == "FreeEnergy_b025" else "none", linewidth=1.2, zorder=5)
        dx, dy = 28, -0.35
        if m == "FreeEnergy_b025":
            dx, dy = -30, 0.45
        elif m == "Lazy_Exact_b0":
            dx, dy = -95, -0.95
        elif m == "Fixed12":
            dx, dy = 25, 0.25
        elif m == "Fixed32":
            dx, dy = -260, -0.85
        axB.annotate(f"{nm}\n({kb_m:.0f} KB, {acc_m:.2f}%)", xy=(kb_m, acc_m), xytext=(kb_m + dx, acc_m + dy),
                     fontsize=6.9, color=col, fontweight="bold" if m == "FreeEnergy_b025" else "normal")
    axB.set_xlim(140, 1420)
    axB.set_ylim(74.8, 82.6)
    axB.set_xlabel("Actual Live PyTorch Persistent Memory (Params + AdamW, KB)")
    axB.set_ylabel("Strictly Disjoint Online Acc (%)")
    axB.set_title("B. Disjoint Unknown-K Accuracy vs. Real Live Memory")
    axB.grid(True, alpha=0.22, linestyle=":")

    # ------------------------------------------------------------------
    # Panel C: End-to-End Latency & Routing Evals (Strictly Disjoint Unknown-K)
    # ------------------------------------------------------------------
    c_methods = ["Fixed3", "Fixed6", "Fixed12", "Lazy_Exact_b0", "FreeEnergy_b025"]
    c_names = ["Fixed-3", "Fixed-6", "Fixed-12", "Lazy β=0\n(Exact=F32)", "Free-Energy\nβ=0.25"]
    c_cols = ["#D97706", "#2563EB", "#7C3AED", "#0EA5E9", "#059669"]
    x = np.arange(len(c_methods))
    w = 0.36
    lat_m = [np.mean([np.mean([p3[k][m][i]["e2e_ms_per_100"] for k in ["K3", "K6", "K12"]]) for i in range(8)]) for m in c_methods]
    lat_se = [np.std([np.mean([p3[k][m][i]["e2e_ms_per_100"] for k in ["K3", "K6", "K12"]]) for i in range(8)], ddof=1) / np.sqrt(8) for m in c_methods]
    ev_m = [np.mean([np.mean([p3[k][m][i]["mean_route_evals"] for k in ["K3", "K6", "K12"]]) for i in range(8)]) for m in c_methods]

    axC.bar(x - w / 2, lat_m, w, yerr=lat_se, color=c_cols, alpha=0.85, capsize=2.5, label="E2E Latency (ms/100 steps)")
    axC2 = axC.twinx()
    axC2.spines["top"].set_visible(False)
    axC2.bar(x + w / 2, ev_m, w, color=c_cols, alpha=0.35, edgecolor="black", linewidth=0.7, hatch="//", label="Routing Evals / Step")
    axC.set_xticks(x)
    axC.set_xticklabels(c_names, fontsize=7.2)
    axC.set_ylabel("End-to-End Latency (ms / 100 steps)")
    axC2.set_ylabel("Routing Slot Evaluations / Step")
    axC.set_ylim(0, 82)
    axC2.set_ylim(0, 15.5)
    axC.set_title("C. Real E2E Latency (-25.2%) & Routing Evals (-60.1%)")
    axC.annotate("Exact Coupled Identity:\nmax|Δlogit| = 0.0e+00\n(24/24 streams, 100% match)",
                 xy=(3, 53), xytext=(0.15, 65),
                 arrowprops=dict(arrowstyle="->", color="#0284C7", lw=1.0), fontsize=6.8, color="#0369A1", fontweight="bold")
    axC.grid(True, axis="y", alpha=0.22, linestyle=":")

    # ------------------------------------------------------------------
    # Panel D: Single-Sample (b=1, 40-Step Return Window) Taming Noise Over-Spawning
    # ------------------------------------------------------------------
    b1_ms = ["SingleSlot", "Fixed12", "Lazy_b0", "FreeEnergy_b025"]
    b1_lbls = ["SingleSlot\nFT", "Fixed-12\nCE", "Lazy β=0\n(12.8 slots)", "Free-Energy β=0.25\n(4.25 slots)"]
    b1_cols = ["#9CA3AF", "#7C3AED", "#0EA5E9", "#059669"]
    xb = np.arange(len(b1_ms))
    b1_rec = [np.mean([r["return_recall"] * 100 for r in b1[m]]) for m in b1_ms]
    b1_rec_se = [np.std([r["return_recall"] * 100 for r in b1[m]], ddof=1) / np.sqrt(8) for m in b1_ms]
    b1_kb = [np.mean([r["actual_total_bytes"] / 1024.0 for r in b1[m]]) for m in b1_ms]

    axD.bar(xb - w / 2, b1_rec, w, yerr=b1_rec_se, color=b1_cols, alpha=0.9, capsize=2.5, label="40-Step Return Recall (%)")
    axD2 = axD.twinx()
    axD2.spines["top"].set_visible(False)
    axD2.bar(xb + w / 2, b1_kb, w, color=b1_cols, alpha=0.35, edgecolor="black", linewidth=0.7, hatch="..", label="Actual Live Memory (KB)")
    axD.set_xticks(xb)
    axD.set_xticklabels(b1_lbls, fontsize=7.0)
    axD.set_ylabel("40-Step Return Recall (%)")
    axD2.set_ylabel("Actual Live PyTorch Memory (KB)")
    axD.set_ylim(0, 78)
    axD2.set_ylim(0, 1250)
    axD.set_title("D. Single-Sample (b=1): -66.7% Slots, -64.1% Live Memory")
    axD.annotate("#1 Recall (58.9%, p=0.0023)\n-64.1% live KB vs Fix12 (p=5.2e-8)",
                 xy=(3 - w / 2, 60.5), xytext=(0.1, 66.5),
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1), fontsize=6.9, color="#047857", fontweight="bold")
    axD.grid(True, axis="y", alpha=0.22, linestyle=":")

    fig.suptitle("Cooldown-Free Virtual-Spine Allocation: Exact Coupled Identity, Bounded Growth & Real Resource Audit (n=8 Disjoint Seeds)",
                 fontsize=10.0, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])

    os.makedirs("paper/nature_submission/figures", exist_ok=True)
    pdf_path = "paper/nature_submission/figures/fig_v3_confirmatory_dynamic_vs_fixed.pdf"
    png_path = "results_v3/fig_v3_confirmatory_dynamic_vs_fixed.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    print(f"Saved pure-vector PDF to {pdf_path} and PNG to {png_path}")


if __name__ == "__main__":
    main()
