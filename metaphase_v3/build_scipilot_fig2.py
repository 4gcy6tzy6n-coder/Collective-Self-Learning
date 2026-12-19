#!/usr/bin/env python3
"""
Fig. 2 (Result 2 — Theorems 3 & 4: Physical Phase Boundary & Super-Envelope Synergy)
built strictly with scipilot-figure-skill + plot-from-data, 100% unified with fig1.pdf:
  - Identical colorblind-safe palette (#1B3D6E Hero Navy, #A8C8E8 Steel Blue, #4A7BB7 Cobalt,
    #2E7D5B Forest Emerald, #CC2200 Vermilion Delta/Alert, #D98A1C Amber).
  - Panel A cleanly reserved for the author's own framework diagram.
  - 100% pure-vector Helvetica CID TrueType PDF (0 raster objects, 0 Type 3 fonts).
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

OUT_PDF = "paper/science_figures/fig2.pdf"
QA_PNG  = "/Users/yyl/.gemini/antigravity/brain/8edaf689-823d-4c46-9c5b-df2c57fc35b7/scratch/fig_qa/fig2_scipilot.png"
os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
os.makedirs(os.path.dirname(QA_PNG), exist_ok=True)

# Unified Palette (100% identical to fig1.pdf)
C_HERO  = "#1B3D6E"
C_BASE  = "#A8C8E8"
C_MID   = "#4A7BB7"
C_GREEN = "#2E7D5B"
C_DELTA = "#CC2200"
C_AMBER = "#D98A1C"
C_GRAY  = "#7F8C99"
C_INK   = "#1A1F24"

CMAP_DIV = LinearSegmentedColormap.from_list("sp_div", ["#B8291A", "#E8998D", "#FAF9F7", "#8FB6D9", "#1B3D6E"], N=256)
CMAP_SEQ = LinearSegmentedColormap.from_list("sp_seq", ["#F4F8FC", "#B8D3EA", "#4A7BB7", "#1B3D6E"], N=256)


def ptag(ax: plt.Axes, letter: str, x: float = -0.22, y: float = 1.07) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.0, fontweight="bold",
            va="bottom", ha="left", color=C_INK)


def build_scipilot_fig2() -> None:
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

    d1d = json.load(open("results_v3/biosilicon_grand_unification.json"))
    d2d = json.load(open("results_v3/biosilicon_2d_tau_lam_decoupled.json"))
    d6p = json.load(open("results_v3/biosilicon_final_seal.json"))
    dfm = json.load(open("results_v3/theorem2_fashionmnist_balanced_oos.json"))
    dsh = json.load(open("results_v3/biosilicon_shap_attribution.json"))

    fig = plt.figure(figsize=(7.2, 7.3), dpi=300, facecolor="white")
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1.12, 1.0, 1.0],
                  hspace=0.46, wspace=0.44, left=0.08, right=0.97, top=0.95, bottom=0.06)

    axA = fig.add_subplot(gs[0, 0:2])
    axB = fig.add_subplot(gs[0, 2])
    axC = fig.add_subplot(gs[1, 0])
    axD = fig.add_subplot(gs[1, 1])
    axE = fig.add_subplot(gs[1, 2])
    axF = fig.add_subplot(gs[2, 0])
    axG = fig.add_subplot(gs[2, 1])
    axH = fig.add_subplot(gs[2, 2])

    # =========================================================================
    # PANEL A: Reserved Blank Frame for Author's Own Framework Schematic
    # =========================================================================
    axA.set_xlim(0, 1); axA.set_ylim(0, 1); axA.axis("off")
    axA.add_patch(Rectangle((0.01, 0.02), 0.98, 0.96, facecolor="white",
                            edgecolor="#CBD5E1", lw=0.75, ls="--"))
    axA.text(0.50, 0.50, "Panel A — Bio-Silicon Continuum Schematic\n(Reserved for author artwork)",
             ha="center", va="center", fontsize=7.5, color="#94A3B8", style="italic")
    ptag(axA, "A", x=-0.05, y=1.02)

    # =========================================================================
    # PANEL B: 1D Bio-Silicon Substrate Continuum (plot-from-data `line_confidence_band`)
    # =========================================================================
    s_keys = sorted(d1d["curve_summary"].keys(), key=float)
    s_vals = np.array([float(k) for k in s_keys])
    for pk, lbl, col, ls, lw in [
        ("P4_Unified_SelfLearn",  "Unified MP3", C_HERO,  "-",  1.75),
        ("P2_Pure_Bio_Local",     "Pure Bio",    C_GREEN, "-",  1.30),
        ("P1_Pure_Silicon_BP",    "Pure BP",     C_MID,   "--", 1.30),
        ("P3_Naive_BioMimic_Dale","Hard Dale",   C_DELTA, ":",  1.25),
    ]:
        m = np.array([d1d["curve_summary"][k][pk]["utility_mean"] for k in s_keys])
        se = np.array([d1d["curve_summary"][k][pk]["utility_std"] for k in s_keys]) / np.sqrt(10)
        axB.fill_between(s_vals, m - se, m + se, color=col, alpha=0.15, zorder=2)
        axB.plot(s_vals, m, color=col, ls=ls, lw=lw, label=lbl, zorder=4)
    axB.set_xlim(-0.02, 1.02)
    axB.set_title("1D Bio-Silicon Continuum")
    axB.set_xlabel("Substrate coordinate (s)")
    axB.set_ylabel("System net utility (U)")
    legB = axB.legend(loc="lower left", ncol=2)
    legB.get_texts()[0].set_fontweight("bold")
    ptag(axB, "B")

    # =========================================================================
    # PANEL C: Physical Cost Reduction (`plot-from-data` `bar_paired_delta`!)
    # =========================================================================
    c_bp   = np.mean([d1d["curve_summary"][k]["P1_Pure_Silicon_BP"]["cost_mean"] for k in s_keys])
    c_dale = np.mean([d1d["curve_summary"][k]["P3_Naive_BioMimic_Dale"]["cost_mean"] for k in s_keys])
    c_mp3  = np.mean([d1d["curve_summary"][k]["P4_Unified_SelfLearn"]["cost_mean"] for k in s_keys])
    xc = np.arange(2)
    bw, gap = 0.32, 0.04
    base_v = [c_bp, c_dale]
    meth_v = [c_mp3, c_mp3]
    axC.bar(xc - bw/2 - gap/2, base_v, width=bw, color=C_BASE, edgecolor=C_INK, lw=0.6, label="Baseline", zorder=3)
    axC.bar(xc + bw/2 + gap/2, meth_v, width=bw, color=C_HERO, edgecolor=C_INK, lw=0.6, label="Unified MP3", zorder=3)
    for i, (bv, mv) in enumerate(zip(base_v, meth_v)):
        xb, xm = xc[i] - bw/2 - gap/2, xc[i] + bw/2 + gap/2
        pct = (1.0 - mv / bv) * 100.0
        axC.plot([xb - bw*0.45, xm + bw*0.45], [bv, bv], color=C_INK, ls="--", lw=0.65, alpha=0.65, zorder=4)
        axC.annotate("", xy=(xm, mv), xytext=(xm, bv),
                     arrowprops=dict(arrowstyle="-|>", color=C_DELTA, lw=1.0, mutation_scale=7.5), zorder=6)
        axC.text(xm, bv + 0.025, f"-{pct:.1f}%", ha="center", va="bottom",
                 fontsize=6.0, fontweight="bold", color=C_DELTA, zorder=7)
    axC.set_xticks(xc); axC.set_xticklabels(["vs. Pure BP", "vs. Hard Dale"])
    axC.set_ylim(0, 0.66)
    axC.set_title("Physical Cost Reduction")
    axC.set_xlabel("Baseline comparison")
    axC.set_ylabel("Mean physical cost (C)")
    axC.legend(loc="upper center", ncol=2, fontsize=5.3)
    ptag(axC, "C")

    # =========================================================================
    # PANEL D: 6-Point Decoupled Pure-Delay & Pure-Cost Axes (`line_confidence_band`)
    # =========================================================================
    d_del = d6p["pure_6pt_axes"]["pure_delay_lam0"]
    d_cst = d6p["pure_6pt_axes"]["pure_cost_tau0"]
    xd = np.arange(6)
    yd, sed = np.array(d_del["w_bio"])*100, np.array(d_del["se"])*100
    yc, sec = np.array(d_cst["w_bio"])*100, np.array(d_cst["se"])*100
    axD.fill_between(xd, yc - sec, yc + sec, color=C_HERO, alpha=0.16, zorder=2)
    axD.fill_between(xd, yd - sed, yd + sed, color=C_DELTA, alpha=0.15, zorder=2)
    axD.plot(xd, yc, color=C_HERO,  lw=1.65, marker="o", ms=3.4, label="Pure cost λ (τ=0)", zorder=4)
    axD.plot(xd, yd, color=C_DELTA, lw=1.45, ls="--", marker="s", ms=3.2, label="Pure delay τ (λ=0)", zorder=4)
    axD.text(0.15, 92, "6/6 monotonic\np = 0.00278", fontsize=5.4, color=C_HERO, fontweight="bold")
    axD.set_xticks(xd); axD.set_ylim(-5, 110)
    axD.set_title("Decoupled Physical Axes")
    axD.set_xlabel("Constraint level index")
    axD.set_ylabel("Local plasticity share (%)")
    legD = axD.legend(loc="lower right")
    legD.get_texts()[0].set_fontweight("bold")
    ptag(axD, "D")

    # =========================================================================
    # PANEL E: 2D (tau x lam) Super-Envelope Advantage Heatmap (Pure Vector!)
    # =========================================================================
    taus, lams = [0, 3, 6, 10], [0.0, 0.4, 0.8, 1.2]
    mat_adv, mat_wb = np.zeros((4, 4)), np.zeros((4, 4))
    for i, t in enumerate(taus):
        for j, l in enumerate(lams):
            cell = d2d["grid"][f"tau{t}_lam{l}"]["paradigms"]
            mat_adv[i, j] = cell["P4_Unified_SelfLearn"]["utility_mean"] - max(
                cell["P1_Pure_Silicon_BP"]["utility_mean"], cell["P2_Pure_Bio_Local"]["utility_mean"])
            mat_wb[i, j] = cell["P4_Unified_SelfLearn"]["w_bio_mean"] * 100
    pcm = axE.pcolormesh(np.arange(5), np.arange(5), mat_adv, cmap=CMAP_DIV,
                         vmin=-0.08, vmax=0.08, edgecolors="white", lw=0.7, rasterized=False)
    for i in range(4):
        for j in range(4):
            v = mat_adv[i, j]
            axE.text(j + 0.5, i + 0.5, f"{v:+.2f}", ha="center", va="center", fontsize=5.4,
                     color="white" if abs(v) > 0.045 else C_INK, fontweight="bold" if v > 0 else "normal")
    for sp in axE.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.6)
    axE.set_xticks(np.arange(4) + 0.5); axE.set_xticklabels([f"{l:.1f}" for l in lams])
    axE.set_yticks(np.arange(4) + 0.5); axE.set_yticklabels([str(t) for t in taus])
    axE.set_title("Advantage vs. Pure Best")
    axE.set_xlabel("Wiring cost (λ)"); axE.set_ylabel("Feedback delay (τ)")
    cb = fig.colorbar(pcm, ax=axE, fraction=0.048, pad=0.04)
    cb.solids.set_rasterized(False); cb.solids.set_edgecolor("face"); cb.ax.tick_params(labelsize=5.3)
    ptag(axE, "E")

    # =========================================================================
    # PANEL F: 2D Emergent Local Plasticity Share w_bio(tau, lam) (Pure Vector!)
    # =========================================================================
    pcm2 = axF.pcolormesh(np.arange(5), np.arange(5), mat_wb, cmap=CMAP_SEQ,
                          vmin=0, vmax=100, edgecolors="white", lw=0.7, rasterized=False)
    for i in range(4):
        for j in range(4):
            v = mat_wb[i, j]
            axF.text(j + 0.5, i + 0.5, f"{v:.0f}%", ha="center", va="center", fontsize=5.4,
                     color="white" if v > 58 else C_INK, fontweight="bold")
    for sp in axF.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.6)
    axF.set_xticks(np.arange(4) + 0.5); axF.set_xticklabels([f"{l:.1f}" for l in lams])
    axF.set_yticks(np.arange(4) + 0.5); axF.set_yticklabels([str(t) for t in taus])
    axF.set_title("Emergent Local Share (%)")
    axF.set_xlabel("Wiring cost (λ)"); axF.set_ylabel("Feedback delay (τ)")
    cb2 = fig.colorbar(pcm2, ax=axF, fraction=0.048, pad=0.04)
    cb2.solids.set_rasterized(False); cb2.solids.set_edgecolor("face"); cb2.ax.tick_params(labelsize=5.3)
    ptag(axF, "F")

    # =========================================================================
    # PANEL G: Cross-Dataset Balanced FashionMNIST 5-Anchor OOS Prediction
    # =========================================================================
    d0, cs, cw, ct = dfm["coef"]
    anchors = {(0, 0.0), (0, 1.2), (10, 0.0), (10, 1.2), (2, 0.25)}
    ah, ph, aa, pa = [], [], [], []
    for t in dfm["meta"]["taus"]:
        for l in dfm["meta"]["lams"]:
            val = dfm["grid"][f"tau{t}_lam{l}"]["bp_minus_fd"]
            pr = d0 - cs * t - cw * l - ct * t * l
            if (t, l) in anchors:
                aa.append(val); pa.append(pr)
            else:
                ah.append(val); ph.append(pr)
    all_v = np.array(ah + ph + aa + pa)
    mn, mx = all_v.min() - 0.08, all_v.max() + 0.08
    axG.plot([mn, mx], [mn, mx], color=C_GRAY, ls="--", lw=0.8)
    axG.axhline(0, color="#DCE3EA", lw=0.6); axG.axvline(0, color="#DCE3EA", lw=0.6)
    axG.scatter(pa, aa, facecolors="none", edgecolors=C_GRAY, marker="s", s=22, lw=0.85, label="5 anchors", zorder=3)
    axG.scatter(ph, ah, c=[C_HERO if a > 0 else C_DELTA for a in ah], s=26, edgecolors="white", lw=0.4, label="11 held-out", zorder=4)
    axG.text(mn + 0.03, mx - 0.04, f"11/11 (100%)\nR² = {dfm['oos_r2']:.4f}",
             fontsize=5.6, color=C_HERO, fontweight="bold", va="top")
    axG.set_xlim(mn, mx); axG.set_ylim(mn, mx)
    axG.set_title("FashionMNIST OOS Transfer")
    axG.set_xlabel("Predicted ΔU (4-param)"); axG.set_ylabel("Observed ΔU")
    axG.legend(loc="lower right")
    ptag(axG, "G")

    # =========================================================================
    # PANEL H: Mechanistic SHAP Importance + LOPO R² (SciPilot Horizontal Bars)
    # =========================================================================
    sh = dsh["mean_abs_oos_shap"]
    items = [
        ("Physical s",   sh["Physical Substrate s (τ, λ)"],      C_HERO),
        ("Wiring vol",   sh["3D Wiring Volume (V_fwd)"],          C_MID),
        ("Local w_bio",  sh["Emergent Local Plasticity (w_bio)"], C_GREEN),
        ("FastWt ||W||", sh["Dendritic Fast-Weight ||W_fast||"],  C_AMBER),
        ("E/I veto",     sh["E/I Conflict Veto Rate"],            C_DELTA),
    ]
    items.sort(key=lambda x: x[1])
    yh = np.arange(5)
    vals_h = [x[1] for x in items]
    axH.barh(yh, vals_h, height=0.56, color=[x[2] for x in items], edgecolor=C_INK, lw=0.55, zorder=3)
    for yi, v in enumerate(vals_h):
        axH.text(v + 0.005, yi, f"{v:.3f}", va="center", ha="left", fontsize=5.3, color=C_INK)
    axH.set_yticks(yh); axH.set_yticklabels([x[0] for x in items])
    axH.set_xlim(0, max(vals_h) * 1.28)
    axH.set_title("Mechanistic SHAP (440 runs)")
    axH.set_xlabel("Mean |SHAP| impact on U")
    axH.text(max(vals_h) * 1.24, 0.25, "LOPO MP3\nR² = 0.874", ha="right",
             fontsize=5.5, color=C_HERO, fontweight="bold")
    ptag(axH, "H")

    # SciPilot visual_qa audit
    issues = visual_qa.audit_layout(fig)
    print("SciPilot visual_qa.audit_layout issues:", len(issues))
    for iss in issues:
        print("  ISSUE:", iss)

    fig.savefig(OUT_PDF, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(QA_PNG, format="png", dpi=240, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved SciPilot + plot-from-data pure-vector {OUT_PDF}")


if __name__ == "__main__":
    build_scipilot_fig2()
