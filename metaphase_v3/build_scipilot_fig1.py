#!/usr/bin/env python3
"""
Fig. 1 (Result 1 — Theorems 1 & 2) optimized under the STRICT ONE-IDIOM-PER-PANEL RULE:
  - Panel A: Clean reserved blank frame for author's own framework diagram.
  - Panel B: Line curve (ONLY line chart) — Fixed 3.89M Rank Phase Reversal.
  - Panel C: 2D pure-vector heatmap (ONLY heatmap) — 64-Mask x 4-Scale Capacity Landscape.
  - Panel D: Paired-delta vertical bars (ONLY bar chart) — 2x2 Causal Dissociation.
  - Panel E: Horizontal probability density bands (ONLY density chart) — Pooled n=30 Effects + TOST.
  - Panel F: 6-axis Radar chart (ONLY radar chart) — 6-Module Shapley Attribution (d=256 vs d=32).
  - Panel G: Step-area survival plot (ONLY step-area chart) — Delayed CartPole Conflict Phase Transition.
  - Panel H: Paired-seed slopegraph (ONLY slopegraph) — 2008 Lehman Real Financial Crisis (n=15 seeds).
ZERO repeated chart styles, ZERO boxplots, ZERO dumbbells, ZERO raster objects, ZERO Type 3 fonts.
"""
from __future__ import annotations

import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, "/Users/yyl/.gemini/config/skills/scipilot-figure-skill/scripts")
from setup_style import setup_style
import visual_qa

OUT_PDF = "paper/science_figures/fig1.pdf"
QA_PNG  = "/Users/yyl/.gemini/antigravity/brain/8edaf689-823d-4c46-9c5b-df2c57fc35b7/scratch/fig_qa/fig1_scipilot.png"
os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
os.makedirs(os.path.dirname(QA_PNG), exist_ok=True)

# Unified Colorblind-Safe Palette (100% locked across fig1..fig5)
C_HERO  = "#1B3D6E"  # Deep Navy
C_BASE  = "#A8C8E8"  # Soft Steel Blue
C_MID   = "#4A7BB7"  # Mid Cobalt
C_GREEN = "#2E7D5B"  # Forest Emerald
C_DELTA = "#CC2200"  # Crisp Vermilion
C_AMBER = "#D98A1C"  # Warm Amber
C_GRAY  = "#7F8C99"  # Neutral Gray
C_INK   = "#1A1F24"  # Ink

CMAP_DIV = LinearSegmentedColormap.from_list("sp_div", ["#B8291A", "#E8998D", "#FAF9F7", "#8FB6D9", "#1B3D6E"], N=256)


def ptag(ax: plt.Axes, letter: str, x: float = -0.22, y: float = 1.07) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.0, fontweight="bold",
            va="bottom", ha="left", color=C_INK)


def build_scipilot_fig1() -> None:
    setup_style(journal="science", lang="en", use_sciplots=False)
    plt.rcParams.update({
        "figure.constrained_layout.use": False,
        "font.size": 6.6,
        "axes.labelsize": 6.8,
        "axes.titlesize": 7.0,
        "xtick.labelsize": 5.9,
        "ytick.labelsize": 5.9,
        "legend.fontsize": 5.4,
        "axes.linewidth": 0.65,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
    })

    d_h6 = json.load(open("results_v2_h6/h6_mqar_full64_merged.json"))
    d_r1 = json.load(open("results_v3/r1m2_orthogonal_dissociation.json"))
    d_ag = json.load(open("results_v3/autogate_phase_boundary.json"))
    d_fn = json.load(open("results_v3/prospective_finance_crises_2008_2011.json"))

    fig = plt.figure(figsize=(7.2, 7.3), dpi=300, facecolor="white")
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1.12, 1.0, 1.0],
                  hspace=0.46, wspace=0.44, left=0.08, right=0.97, top=0.95, bottom=0.06)

    axA = fig.add_subplot(gs[0, 0:2])
    axB = fig.add_subplot(gs[0, 2])
    axC = fig.add_subplot(gs[1, 0])
    axD = fig.add_subplot(gs[1, 1])
    axE = fig.add_subplot(gs[1, 2])
    axF = fig.add_subplot(gs[2, 0], polar=True)  # 6-Module Shapley Radar!
    axG = fig.add_subplot(gs[2, 1])
    axH = fig.add_subplot(gs[2, 2])

    # =========================================================================
    # PANEL A: Reserved Blank Frame for Author's Own Framework Schematic
    # =========================================================================
    axA.set_xlim(0, 1); axA.set_ylim(0, 1); axA.axis("off")
    axA.add_patch(Rectangle((0.01, 0.02), 0.98, 0.96, facecolor="white",
                            edgecolor="#CBD5E1", lw=0.75, ls="--"))
    axA.text(0.50, 0.50, "Panel A — Framework Schematic\n(Reserved for author artwork)",
             ha="center", va="center", fontsize=7.5, color="#94A3B8", style="italic")
    ptag(axA, "A", x=-0.05, y=1.02)

    # =========================================================================
    # PANEL B [1/7: LINE CURVE]: Fixed 3.89M Rank Phase Reversal
    # =========================================================================
    r_eff = np.array([7.0, 24.6, 78.9, 147.8])
    mp3   = np.array([-0.1216, -0.0032, 0.0893, 0.1027])
    mp2   = np.array([-0.1880, -0.0420, 0.0539, 0.0853])
    axB.axhline(0.0, color=C_GRAY, ls="--", lw=0.8, zorder=1)
    axB.axvline(26.5, color=C_HERO, ls="--", lw=0.8, alpha=0.8, zorder=1)
    axB.plot(r_eff, mp3, color=C_HERO, lw=1.65, marker="o", ms=3.8, label="MetaPhase 3.0", zorder=4)
    axB.plot(r_eff, mp2, color=C_MID,  lw=1.35, ls="--", marker="s", ms=3.4, label="MetaPhase 2.0", zorder=3)
    axB.text(32, -0.075, "r_crit ≈ 26", fontsize=5.6, color=C_HERO, fontweight="bold")
    axB.set_xlim(0, 160); axB.set_ylim(-0.21, 0.135)
    axB.set_title("Rank Phase Reversal (3.89M)")
    axB.set_xlabel("Effective rank"); axB.set_ylabel("All-module vs. best single")
    legB = axB.legend(loc="lower right"); legB.get_texts()[0].set_fontweight("bold")
    ptag(axB, "B")

    # =========================================================================
    # PANEL C [2/7: 2D HEATMAP]: Full 64-Mask x 4-Scale Combinatorial Landscape
    # =========================================================================
    masks_64 = sorted(d_h6["scales"]["256"]["masks"].keys(),
                      key=lambda m: (m.count("1"), d_h6["scales"]["256"]["masks"][m]["test_utility"]["mean"]))
    scales_4 = ["32", "64", "128", "256"]
    mat64 = np.zeros((64, 4))
    for j, sc in enumerate(scales_4):
        f0 = d_h6["scales"][sc]["fixed_u"]
        vals = np.array([d_h6["scales"][sc]["masks"][m]["test_utility"]["mean"] - f0 for m in masks_64])
        mat64[:, j] = vals
    vmax = float(np.percentile(np.abs(mat64), 98))
    pcm = axC.pcolormesh(np.arange(5), np.arange(65), mat64[::-1, :], cmap=CMAP_DIV,
                         vmin=-vmax, vmax=vmax, edgecolors="none", rasterized=False)
    for sp in axC.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.6)
    axC.set_xticks(np.arange(4) + 0.5); axC.set_xticklabels(["32", "64", "128", "256"])
    axC.set_yticks([63, 48, 32, 16, 1]); axC.set_yticklabels(["k=0", "k=2", "k=3", "k=4", "k=6"], fontsize=5.3)
    axC.set_title("64-Mask Capacity Heatmap")
    axC.set_xlabel("Hidden dimension (d)"); axC.set_ylabel("64 module combinations")
    cb = fig.colorbar(pcm, ax=axC, fraction=0.052, pad=0.04)
    cb.solids.set_rasterized(False); cb.solids.set_edgecolor("face"); cb.ax.tick_params(labelsize=5.2)
    ptag(axC, "C")

    # =========================================================================
    # PANEL D [3/7: PAIRED-DELTA VERTICAL BARS]: 2x2 Double Causal Dissociation
    # =========================================================================
    groups_d = ["C1 leak\n(Decoup)", "C2 turb\n(E/I)", "C2 WD\n(E/I)"]
    xd = np.arange(3); bw, gap = 0.32, 0.04
    bv_d, mv_d, dl_d = [100.0, 100.0, 100.0], [0.0, 36.5, 0.0], ["-100%", "-63.5%", "-100%"]
    axD.bar(xd - bw/2 - gap/2, bv_d, width=bw, color=C_BASE, edgecolor=C_INK, lw=0.6, label="Coupled", zorder=3)
    axD.bar(xd + bw/2 + gap/2, mv_d, width=bw, color=C_HERO, edgecolor=C_INK, lw=0.6, label="Intervened", zorder=3)
    for i, (bv, mv, dl) in enumerate(zip(bv_d, mv_d, dl_d)):
        xb, xm = xd[i] - bw/2 - gap/2, xd[i] + bw/2 + gap/2
        axD.plot([xb - bw*0.45, xm + bw*0.45], [bv, bv], color=C_INK, ls="--", lw=0.6, alpha=0.65, zorder=4)
        axD.annotate("", xy=(xm, mv), xytext=(xm, bv),
                     arrowprops=dict(arrowstyle="-|>", color=C_DELTA, lw=1.0, mutation_scale=7.5), zorder=6)
        axD.text(xm, bv + 5.0, dl, ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_DELTA, zorder=7)
    axD.set_xticks(xd); axD.set_xticklabels(groups_d, fontsize=5.6)
    axD.set_ylim(0, 142); axD.set_title("2x2 Causal Dissociation")
    axD.set_ylabel("Residual interference (%)")
    axD.legend(loc="upper center", ncol=2, fontsize=5.3)
    ptag(axD, "D")

    # =========================================================================
    # PANEL E [4/7: HORIZONTAL DENSITY / RIDGE BANDS]: Pooled n=30 Effects + TOST
    # =========================================================================
    p30 = d_r1["summary"]["pooled_n30_utility"]
    e_items = [("Joint",    p30["joint_gain"],    C_HERO),
               ("Decoup",   p30["main_decouple"], C_GREEN),
               ("E/I gate", p30["main_ei_gate"],  C_MID),
               ("2x2 Int.", p30["interaction"],   C_DELTA)]
    axE.axvspan(-0.03, 0.03, color="#EEF3F8", zorder=0)
    axE.axvline(0.0, color=C_INK, ls="--", lw=0.7, zorder=1)
    xs_pdf = np.linspace(-0.048, 0.092, 220)
    for idx, (lbl, obj, col) in enumerate(e_items):
        y0 = 3 - idx
        m = obj["mean"]
        sd = (obj["ci95_hi"] - obj["ci95_lo"]) / (2.0 * 1.96)
        dens = np.exp(-0.5 * ((xs_pdf - m) / sd) ** 2)
        h_out = 0.34 * dens
        h_in  = 0.16 * dens
        axE.fill_between(xs_pdf, y0 - h_out, y0 + h_out, color=col, alpha=0.28, edgecolor="none", zorder=2)
        axE.fill_between(xs_pdf, y0 - h_in,  y0 + h_in,  color=col, alpha=0.55, edgecolor="none", zorder=3)
        axE.plot(xs_pdf, y0 + h_out, color=col, lw=0.7, zorder=4)
        axE.plot(xs_pdf, y0 - h_out, color=col, lw=0.7, zorder=4)
        axE.plot([m, m], [y0 - 0.34, y0 + 0.34], color=C_INK, lw=1.1, zorder=5)
        axE.text(0.090, y0 + 0.14, f"{m:+.3f}", ha="right", va="bottom", fontsize=5.3, color=col, fontweight="bold")
    axE.text(0.0, 3.48, "TOST ±0.03", ha="center", fontsize=5.2, color=C_MID, fontweight="bold")
    axE.set_yticks([3, 2, 1, 0]); axE.set_yticklabels([x[0] for x in e_items], fontsize=5.6)
    axE.set_xlim(-0.048, 0.094); axE.set_ylim(-0.52, 3.68)
    axE.set_title("Pooled Effect Densities (n=30)")
    axE.set_xlabel("Utility change distribution")
    ptag(axE, "E")

    # =========================================================================
    # PANEL F [5/7: 6-AXIS RADAR CHART]: 6-Module Shapley Attribution (d=256 vs d=32)
    # =========================================================================
    mod_keys = ["M1_data", "M2_arch", "M3_loss", "M4_optim", "M5_memory", "M6_compute"]
    mod_lbls = ["M1\nData", "M2\nArch", "M3\nLoss", "M4\nOpt", "M5\nMem", "M6\nComp"]
    sh256 = np.array([abs(d_h6["scales"]["256"]["shapley_values"][k]) for k in mod_keys])
    sh32  = np.array([abs(d_h6["scales"]["32"]["shapley_values"][k])  for k in mod_keys])
    rmax = max(sh256.max(), sh32.max()) * 1.12
    v256 = (sh256 / rmax).tolist(); v256 += v256[:1]
    v32  = (sh32  / rmax).tolist(); v32  += v32[:1]
    ang = np.linspace(0, 2*np.pi, 6, endpoint=False).tolist(); ang += ang[:1]
    axF.set_theta_offset(np.pi / 2); axF.set_theta_direction(-1)
    axF.plot(ang, v256, color=C_HERO, lw=1.6, label="d = 256")
    axF.fill(ang, v256, color=C_HERO, alpha=0.18)
    axF.plot(ang, v32, color=C_DELTA, lw=1.25, ls="--", label="d = 32")
    axF.fill(ang, v32, color=C_DELTA, alpha=0.08)
    axF.set_xticks(ang[:-1]); axF.set_xticklabels(mod_lbls, fontsize=5.2)
    axF.set_ylim(0, 1.05); axF.set_yticks([0.33, 0.66, 1.0]); axF.set_yticklabels(["", "", ""])
    axF.grid(color="#D5DCE3", lw=0.5); axF.spines["polar"].set_color("#B8C4D0"); axF.spines["polar"].set_linewidth(0.6)
    axF.set_title("Module |Shapley| Radar", pad=12, y=1.10)
    axF.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=2, fontsize=5.2)
    ptag(axF, "F", x=-0.26, y=1.12)

    # =========================================================================
    # PANEL G [6/7: STEP-AREA SURVIVAL PLOT]: Delayed CartPole Conflict Phase Transition
    # =========================================================================
    alphas = np.array(d_ag["alphas"])
    s_un = np.array([d_ag["cartpole_phase"]["C5_Ungated"][str(a)]["surv"] * 100 for a in alphas])
    s_ag = np.array([d_ag["cartpole_phase"]["C6_AutoGate"][str(a)]["surv"] * 100 for a in alphas])
    axG.axvline(0.75, color=C_DELTA, ls="--", lw=0.85, alpha=0.85, zorder=2)
    axG.fill_between(alphas, 0, s_ag, step="mid", color=C_BASE, alpha=0.28, zorder=1)
    axG.fill_between(alphas, 0, s_un, step="mid", color=C_DELTA, alpha=0.22, zorder=2)
    axG.step(alphas, s_ag, where="mid", color=C_HERO,  lw=1.7, label="AutoGate E/I", zorder=4)
    axG.step(alphas, s_un, where="mid", color=C_DELTA, lw=1.4, ls="--", label="Ungated", zorder=4)
    axG.text(0.68, 56, "α_crit = 0.75", ha="right", fontsize=5.5, color=C_DELTA, fontweight="bold")
    axG.set_xlim(-0.52, 1.58); axG.set_ylim(0, 114)
    axG.set_title("CartPole Survival Area")
    axG.set_xlabel("Conflict coefficient (α)"); axG.set_ylabel("Survival rate (%)")
    legG = axG.legend(loc="lower left"); legG.get_texts()[0].set_fontweight("bold")
    ptag(axG, "G")

    # =========================================================================
    # PANEL H [7/7: PAIRED-SEED SLOPEGRAPH]: 2008 Lehman Real Financial Crisis (n=15)
    # =========================================================================
    c08 = d_fn["crises"]["PROSPECTIVE_SP500_2008_Lehman"]["regimes"]
    s_gr = np.array(c08["Greedy_Uniform_Fast"]["per_seed_track_err"]) * 100
    s_cb = np.array(c08["Blind_Circuit_Breaker"]["per_seed_track_err"]) * 100
    s_mp = np.array(c08["MetaPhase_AutoGate_MultiScale"]["per_seed_track_err"]) * 100
    xh = np.array([0, 1, 2])
    for i in range(len(s_gr)):
        axH.plot(xh, [s_gr[i], s_cb[i], s_mp[i]], color=C_MID, lw=0.7, alpha=0.35, marker="o", ms=2.2, zorder=2)
    axH.plot(xh, [s_gr.mean(), s_cb.mean(), s_mp.mean()], color=C_HERO, lw=1.8, marker="o", ms=3.8,
             label="15-seed mean", zorder=5)
    axH.text(0.45, 2.2, "-90.6%\np < 1e-25", ha="center", fontsize=5.5, color=C_DELTA, fontweight="bold")
    axH.set_xticks(xh); axH.set_xticklabels(["Greedy", "Blind CB", "AutoGate"])
    axH.set_xlim(-0.2, 2.2); axH.set_ylim(0, 13.0)
    axH.set_title("2008 Crisis Slopegraph (n=15)")
    axH.set_xlabel("Market adaptive policy"); axH.set_ylabel("Tracking error (%)")
    axH.legend(loc="upper right")
    ptag(axH, "H")

    # SciPilot visual_qa audit
    issues = visual_qa.audit_layout(fig)
    print("SciPilot visual_qa.audit_layout issues:", len(issues))
    for iss in issues:
        print("  ISSUE:", iss)

    fig.savefig(OUT_PDF, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(QA_PNG, format="png", dpi=240, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved 7-unique-idiom pure-vector {OUT_PDF}")


if __name__ == "__main__":
    build_scipilot_fig1()
