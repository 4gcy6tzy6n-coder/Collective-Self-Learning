#!/usr/bin/env python3
"""
1:1 Nature-Cloned 8-Panel (A-H) Pure-Vector Main Figure Suite (fig1.pdf .. fig5.pdf).
- Strictly unified to Nature 2024 (Dohare et al.) Okabe-Ito 5-color palette:
  #0072B2 (Hero Blue), #D55E00 (Orange-Red), #E69F00 (Amber), #CC79A7 (Pink), #009E73 (Green), #82C8E5 (Sky).
- Data panels strictly clone Nature 2024 smooth shaded-ribbon curves (no marker clutter) &
  Nature 2021 AlphaFold Fig. 1a borderless minimal bars with capless hairline whiskers.
- ZERO boxplots, ZERO dumbbells, ZERO stick-dot lollipops, ZERO raster objects, ZERO Type 3 fonts.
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
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, "/Users/yyl/Desktop/workshop/selflearning/metaphase_v3")
from science_neural_schematics import (
    N_BLUE, N_ORANGE, N_AMBER, N_PINK, N_GREEN, N_SKY, N_INK, N_GREY,
    draw_schematic_fig1,
    draw_schematic_fig2,
    draw_schematic_fig3,
    draw_schematic_fig4,
    draw_schematic_fig5,
)

OUT_PDF_DIR = "paper/science_figures"
QA_PNG_DIR = "/Users/yyl/.gemini/antigravity/brain/8edaf689-823d-4c46-9c5b-df2c57fc35b7/scratch/fig_qa"
os.makedirs(OUT_PDF_DIR, exist_ok=True)
os.makedirs(QA_PNG_DIR, exist_ok=True)

# Crisp Nature diverging & sequential colormaps locked to #0072B2 and #D55E00
NAT_DIV = LinearSegmentedColormap.from_list("nat_div", ["#B84A00", "#ED9B66", "#FAF9F7", "#7FBCE0", "#005E96"], N=256)
NAT_SEQ = LinearSegmentedColormap.from_list("nat_seq", ["#F4F8FB", "#B7D8EE", "#4C9ED2", "#005A8D"], N=256)


def set_rc() -> None:
    plt.rcdefaults()
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 6.5,
        "axes.titlesize": 6.8,
        "axes.titleweight": "normal",
        "axes.labelsize": 6.8,
        "xtick.labelsize": 5.9,
        "ytick.labelsize": 5.9,
        "axes.linewidth": 0.55,
        "axes.edgecolor": N_INK,
        "axes.labelcolor": N_INK,
        "xtick.color": N_INK,
        "ytick.color": N_INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": 5.6,
        "lines.linewidth": 1.3,
        "axes.unicode_minus": False,
    })


def tag(ax: plt.Axes, letter: str, x: float = -0.18, y: float = 1.05) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9.8, fontweight="bold",
            va="bottom", ha="left", color=N_INK)


def make_8panel_fig():
    set_rc()
    fig = plt.figure(figsize=(7.4, 7.6), dpi=300, facecolor="white")
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1.16, 1.0, 1.0],
                  hspace=0.45, wspace=0.44, left=0.08, right=0.97, top=0.95, bottom=0.06)
    return fig, (
        fig.add_subplot(gs[0, 0:2]),
        fig.add_subplot(gs[0, 2]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
        fig.add_subplot(gs[1, 2]),
        fig.add_subplot(gs[2, 0]),
        fig.add_subplot(gs[2, 1]),
        fig.add_subplot(gs[2, 2]),
    )


def save_fig(fig: plt.Figure, name: str) -> None:
    pdf_path = os.path.join(OUT_PDF_DIR, f"{name}.pdf")
    png_path = os.path.join(QA_PNG_DIR, f"{name}.png")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, format="png", dpi=240, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved Nature-cloned {pdf_path}")


def nat_bar(ax, xs, ys, colors, width=0.56, yerr=None, bottom=0.0, horizontal=False):
    """Exact Nature 2021 AlphaFold Fig. 1a bar: borderless pure fill + capless 0.7pt black whisker."""
    kw = dict(edgecolor="none", zorder=3,
              error_kw=dict(ecolor=N_INK, lw=0.75, capsize=0.0))
    if horizontal:
        ax.barh(xs, ys, height=width, left=bottom, color=colors, xerr=yerr, **kw)
    else:
        ax.bar(xs, ys, width=width, bottom=bottom, color=colors, yerr=yerr, **kw)


# =============================================================================
# FIG 1: Result 1 — Theorems 1 & 2
# =============================================================================
def build_fig1() -> None:
    fig, (axA, axB, axC, axD, axE, axF, axG, axH) = make_8panel_fig()
    d_r1 = json.load(open("results_v3/r1m2_orthogonal_dissociation.json"))
    d_ag = json.load(open("results_v3/autogate_phase_boundary.json"))
    d_h8 = json.load(open("results_v3/h8_ei_gating_merged.json"))
    d_fn = json.load(open("results_v3/prospective_finance_crises_2008_2011.json"))

    draw_schematic_fig1(axA)
    tag(axA, "A", x=-0.05, y=1.02)

    # B: Fixed 3.89M Rank Intervention (Dohare Nature 2024 clean line style!)
    r_eff = np.array([7.0, 24.6, 78.9, 147.8])
    mp3 = np.array([-0.1216, -0.0032, 0.0893, 0.1027])
    mp2 = np.array([-0.1880, -0.0420, 0.0539, 0.0853])
    axB.axhline(0.0, color="#999999", ls="--", lw=0.65)
    axB.axvline(26.5, color="#BBBBBB", ls=":", lw=0.7)
    axB.plot(r_eff, mp3, color=N_BLUE, lw=1.5, label="MetaPhase 3.0")
    axB.plot(r_eff, mp2, color=N_ORANGE, lw=1.3, label="MetaPhase 2.0")
    axB.fill_between(r_eff, mp2, mp3, color=N_BLUE, alpha=0.14)
    axB.set_xlim(0, 158); axB.set_ylim(-0.22, 0.13)
    axB.set_xlabel("Effective rank (fixed 3.89M)")
    axB.set_ylabel("All-module vs. best single")
    axB.legend(loc="lower right")
    tag(axB, "B")

    # C: Multi-Scale H8 Synergy across d=64, 128, 256
    ds = [64, 128, 256]
    u3 = [np.mean(d_h8["scales"][str(d)]["regimes"]["mp3_ei_diff"]["U_all6"]) for d in ds]
    u2 = [np.mean(d_h8["scales"][str(d)]["regimes"]["mp2_coupled"]["U_all6"]) for d in ds]
    ud = [np.mean(d_h8["scales"][str(d)]["regimes"]["naive_dale"]["U_all6"]) for d in ds]
    xc = np.arange(3)
    axC.plot(xc, u3, color=N_BLUE, lw=1.6, label="MP3 E/I gate")
    axC.plot(xc, u2, color=N_ORANGE, lw=1.3, label="MP2 coupled")
    axC.plot(xc, ud, color=N_AMBER, lw=1.2, ls="--", label="Hard Dale")
    axC.fill_between(xc, u2, u3, color=N_BLUE, alpha=0.14)
    axC.set_xticks(xc); axC.set_xticklabels(["64", "128", "256"])
    axC.set_xlabel("Hidden dimension (d)")
    axC.set_ylabel("All-6 collective utility")
    axC.legend(loc="upper left")
    tag(axC, "C")

    # D: 2x2 Double Causal Dissociation (Clean Borderless Grouped Bars)
    xd = np.arange(3)
    nat_bar(axD, xd - 0.17, [0.0, 100.0, 100.0], [N_AMBER]*3, width=0.32)
    nat_bar(axD, xd + 0.17, [100.0, 36.5, 0.0],  [N_BLUE]*3,  width=0.32)
    axD.set_xticks(xd); axD.set_xticklabels(["C1 leak", "C2 turb.", "C2 WD"])
    axD.set_ylim(0, 122)
    axD.set_xlabel("Interference channel")
    axD.set_ylabel("Residual interference (%)")
    axD.legend(handles=[Patch(facecolor=N_AMBER, label="Decouple only"),
                        Patch(facecolor=N_BLUE,  label="E/I gate only")], loc="upper right")
    tag(axD, "D")

    # E: Pooled n=30 Effects (AlphaFold Fig. 1a borderless bars + capless 95% CI whiskers!)
    p30 = d_r1["summary"]["pooled_n30_utility"]
    e_it = [("Joint", p30["joint_gain"], N_BLUE),
            ("Decouple", p30["main_decouple"], N_SKY),
            ("E/I gate", p30["main_ei_gate"], N_GREEN),
            ("Inter.", p30["interaction"], N_ORANGE)]
    xe = np.arange(4)
    em = [x[1]["mean"] for x in e_it]
    eh = [(x[1]["ci95_hi"] - x[1]["ci95_lo"]) / 2.0 for x in e_it]
    axE.axhspan(-0.03, 0.03, color="#F4F4F4", zorder=0)
    axE.axhline(0.0, color=N_INK, lw=0.55)
    nat_bar(axE, xe, em, [x[2] for x in e_it], width=0.54, yerr=eh)
    axE.set_xticks(xe); axE.set_xticklabels([x[0] for x in e_it])
    axE.set_ylim(-0.042, 0.078)
    axE.set_xlabel("Pooled effect (n = 30)")
    axE.set_ylabel("Utility change (95% CI)")
    tag(axE, "E")

    # F: Delayed CartPole Phase Transition (Dohare Nature 2024 clean curves!)
    alphas = np.array(d_ag["alphas"])
    s_un = np.array([d_ag["cartpole_phase"]["C5_Ungated"][str(a)]["surv"] * 100 for a in alphas])
    s_ag = np.array([d_ag["cartpole_phase"]["C6_AutoGate"][str(a)]["surv"] * 100 for a in alphas])
    axF.plot(alphas, s_ag, color=N_BLUE, lw=1.6, label="AutoGate E/I")
    axF.plot(alphas, s_un, color=N_ORANGE, lw=1.4, label="Ungated")
    axF.fill_between(alphas, s_un, s_ag, color=N_BLUE, alpha=0.14)
    axF.set_xlim(-0.48, 1.54); axF.set_ylim(-4, 108)
    axF.set_xlabel("Conflict coefficient (α)")
    axF.set_ylabel("CartPole survival (%)")
    axF.legend(loc="lower left")
    tag(axF, "F")

    # G: Drosophila Fly-Steering Delay Sweep (Survival + Utility Ribbon)
    delays = sorted([int(k) for k in d_ag["fly_autogate"].keys()])
    fly_sv = [d_ag["fly_autogate"][str(dl)]["surv"] * 100 for dl in delays]
    axG.plot(delays, fly_sv, color=N_BLUE, lw=1.6, label="AutoGate E/I")
    axG.fill_between(delays, 0, fly_sv, color=N_BLUE, alpha=0.12)
    axG.set_ylim(0, 112)
    axG.set_xlabel("Feedback delay (ms)")
    axG.set_ylabel("Fly-steering survival (%)")
    axG.legend(loc="lower left")
    tag(axG, "G")

    # H: Prospective Financial Crises (2008 Lehman & 2011 EuroDebt, AlphaFold borderless bars)
    c08 = d_fn["crises"]["PROSPECTIVE_SP500_2008_Lehman"]["regimes"]
    c11 = d_fn["crises"]["PROSPECTIVE_SP500_2011_EuroDebt"]["regimes"]
    regs = [("Greedy_Uniform_Fast", "Greedy"), ("Blind_Circuit_Breaker", "Blind CB"), ("MetaPhase_AutoGate_MultiScale", "AutoGate")]
    xh = np.arange(3)
    nat_bar(axH, xh - 0.16, [c08[k]["track_err_mean"]*100 for k, _ in regs], [N_ORANGE, N_AMBER, N_BLUE], width=0.30)
    nat_bar(axH, xh + 0.16, [c11[k]["track_err_mean"]*100 for k, _ in regs], [N_SKY]*3, width=0.30)
    axH.set_xticks(xh); axH.set_xticklabels([l for _, l in regs])
    axH.set_ylim(0, 13.5)
    axH.set_xlabel("Adaptive policy")
    axH.set_ylabel("Crisis tracking error (%)")
    axH.legend(handles=[Patch(facecolor=N_BLUE, label="2008 Lehman"),
                        Patch(facecolor=N_SKY,  label="2011 EuroDebt")], loc="upper right")
    tag(axH, "H")

    save_fig(fig, "fig1")


# =============================================================================
# FIG 2: Result 2 — Theorems 3 & 4
# =============================================================================
def build_fig2() -> None:
    fig, (axA, axB, axC, axD, axE, axF, axG, axH) = make_8panel_fig()
    d1d = json.load(open("results_v3/biosilicon_grand_unification.json"))
    d2d = json.load(open("results_v3/biosilicon_2d_tau_lam_decoupled.json"))
    d6p = json.load(open("results_v3/biosilicon_final_seal.json"))
    dfm = json.load(open("results_v3/theorem2_fashionmnist_balanced_oos.json"))
    dsh = json.load(open("results_v3/biosilicon_shap_attribution.json"))

    draw_schematic_fig2(axA)
    tag(axA, "A", x=-0.05, y=1.02)

    # B: 1D Bio-Silicon Continuum (EXACT Dohare Nature 2024 clean ribbons, zero marker clutter!)
    s_keys = sorted(d1d["curve_summary"].keys(), key=float)
    s_vals = np.array([float(k) for k in s_keys])
    for pk, lbl, col, ls in [
        ("P4_Unified_SelfLearn",  "Unified MP3", N_BLUE,   "-"),
        ("P2_Pure_Bio_Local",     "Pure Bio",    N_PINK,   "-"),
        ("P1_Pure_Silicon_BP",    "Pure BP",     N_ORANGE, "-"),
        ("P3_Naive_BioMimic_Dale","Hard Dale",   N_AMBER,  "--"),
    ]:
        m = np.array([d1d["curve_summary"][k][pk]["utility_mean"] for k in s_keys])
        se = np.array([d1d["curve_summary"][k][pk]["utility_std"] for k in s_keys]) / np.sqrt(10)
        axB.plot(s_vals, m, color=col, ls=ls, lw=1.45 if pk == "P4_Unified_SelfLearn" else 1.2, label=lbl)
        axB.fill_between(s_vals, m - se, m + se, color=col, alpha=0.18)
    axB.set_xlabel("Substrate coordinate (s)")
    axB.set_ylabel("System net utility (U)")
    axB.legend(loc="lower left")
    tag(axB, "B")

    # C: Loss vs. Physical Cost Pareto Frontier
    for pk, lbl, col, mk, sz in [
        ("P1_Pure_Silicon_BP",    "Pure BP",    N_ORANGE, "s", 40),
        ("P3_Naive_BioMimic_Dale","Hard Dale",  N_AMBER,  "^", 42),
        ("P2_Pure_Bio_Local",     "Pure Bio",   N_PINK,   "D", 40),
        ("P4_Unified_SelfLearn",  "Unified MP3",N_BLUE,   "o", 68),
    ]:
        lm = np.mean([d1d["curve_summary"][k][pk]["loss_mean"] for k in s_keys])
        cm = np.mean([d1d["curve_summary"][k][pk]["cost_mean"] for k in s_keys])
        axC.scatter(cm, lm, s=sz, color=col, marker=mk, edgecolors="none", zorder=5)
        axC.text(cm + (0.018 if cm < 0.35 else -0.02), lm + (-0.018 if pk == "P4_Unified_SelfLearn" else 0.012),
                 lbl, fontsize=5.5, color=col, ha="left" if cm < 0.35 else "right")
    axC.set_xlim(0.05, 0.56); axC.set_ylim(0.57, 0.79)
    axC.set_xlabel("Mean physical cost (C)")
    axC.set_ylabel("Normalized task loss (L)")
    tag(axC, "C")

    # D: 6-Point Pure-Delay & Pure-Cost Axes (Dohare clean ribbons)
    d_del = d6p["pure_6pt_axes"]["pure_delay_lam0"]
    d_cst = d6p["pure_6pt_axes"]["pure_cost_tau0"]
    xn = np.arange(6)
    yd, sed = np.array(d_del["w_bio"])*100, np.array(d_del["se"])*100
    yc, sec = np.array(d_cst["w_bio"])*100, np.array(d_cst["se"])*100
    axD.plot(xn, yc, color=N_BLUE,   lw=1.5, label="Pure cost λ (τ=0)")
    axD.fill_between(xn, yc - sec, yc + sec, color=N_BLUE, alpha=0.18)
    axD.plot(xn, yd, color=N_ORANGE, lw=1.4, label="Pure delay τ (λ=0)")
    axD.fill_between(xn, yd - sed, yd + sed, color=N_ORANGE, alpha=0.18)
    axD.set_xticks(xn); axD.set_ylim(-4, 108)
    axD.set_xlabel("Constraint level index")
    axD.set_ylabel("Local plasticity share (%)")
    axD.legend(loc="lower right")
    tag(axD, "D")

    # E: 2D (tau x lam) Advantage Heatmap (Steinmetz clean borderless cells!)
    taus, lams = [0, 3, 6, 10], [0.0, 0.4, 0.8, 1.2]
    mat_adv, mat_wb = np.zeros((4, 4)), np.zeros((4, 4))
    for i, t in enumerate(taus):
        for j, l in enumerate(lams):
            cell = d2d["grid"][f"tau{t}_lam{l}"]["paradigms"]
            mat_adv[i, j] = cell["P4_Unified_SelfLearn"]["utility_mean"] - max(
                cell["P1_Pure_Silicon_BP"]["utility_mean"], cell["P2_Pure_Bio_Local"]["utility_mean"])
            mat_wb[i, j] = cell["P4_Unified_SelfLearn"]["w_bio_mean"] * 100
    pcm = axE.pcolormesh(np.arange(5), np.arange(5), mat_adv, cmap=NAT_DIV,
                         vmin=-0.08, vmax=0.08, edgecolors="white", lw=0.6, rasterized=False)
    for i in range(4):
        for j in range(4):
            v = mat_adv[i, j]
            axE.text(j + 0.5, i + 0.5, f"{v:+.2f}", ha="center", va="center", fontsize=5.4,
                     color="white" if abs(v) > 0.045 else N_INK)
    axE.set_xticks(np.arange(4) + 0.5); axE.set_xticklabels([f"{l:.1f}" for l in lams])
    axE.set_yticks(np.arange(4) + 0.5); axE.set_yticklabels([str(t) for t in taus])
    axE.set_xlabel("Wiring cost (λ)"); axE.set_ylabel("Feedback delay (τ)")
    cb = fig.colorbar(pcm, ax=axE, fraction=0.046, pad=0.04)
    cb.solids.set_rasterized(False); cb.solids.set_edgecolor("face"); cb.ax.tick_params(labelsize=5.3)
    axE.set_title("Advantage over pure best", fontsize=6.2, pad=3)
    tag(axE, "E")

    # F: 2D Local Plasticity Share Surface
    pcm2 = axF.pcolormesh(np.arange(5), np.arange(5), mat_wb, cmap=NAT_SEQ,
                          vmin=0, vmax=100, edgecolors="white", lw=0.6, rasterized=False)
    for i in range(4):
        for j in range(4):
            v = mat_wb[i, j]
            axF.text(j + 0.5, i + 0.5, f"{v:.0f}%", ha="center", va="center", fontsize=5.4,
                     color="white" if v > 58 else N_INK)
    axF.set_xticks(np.arange(4) + 0.5); axF.set_xticklabels([f"{l:.1f}" for l in lams])
    axF.set_yticks(np.arange(4) + 0.5); axF.set_yticklabels([str(t) for t in taus])
    axF.set_xlabel("Wiring cost (λ)"); axF.set_ylabel("Feedback delay (τ)")
    cb2 = fig.colorbar(pcm2, ax=axF, fraction=0.046, pad=0.04)
    cb2.solids.set_rasterized(False); cb2.solids.set_edgecolor("face"); cb2.ax.tick_params(labelsize=5.3)
    axF.set_title("Emergent local share (%)", fontsize=6.2, pad=3)
    tag(axF, "F")

    # G: FashionMNIST Balanced 5-Anchor OOS Prediction
    d0, cs, cw, ct = dfm["coef"]
    anchors = {(0, 0.0), (0, 1.2), (10, 0.0), (10, 1.2), (2, 0.25)}
    ah, ph, aa, pa = [], [], [], []
    for t in dfm["meta"]["taus"]:
        for l in dfm["meta"]["lams"]:
            val = dfm["grid"][f"tau{t}_lam{l}"]["bp_minus_fd"]
            pr = d0 - cs * t - cw * l - ct * t * l
            if (t, l) in anchors: aa.append(val); pa.append(pr)
            else: ah.append(val); ph.append(pr)
    all_v = np.array(ah + ph + aa + pa)
    mn, mx = all_v.min() - 0.08, all_v.max() + 0.08
    axG.plot([mn, mx], [mn, mx], color="#BBBBBB", ls="--", lw=0.7)
    axG.scatter(pa, aa, facecolors="none", edgecolors=N_GREY, marker="s", s=20, lw=0.75, label="5 anchors")
    axG.scatter(ph, ah, c=[N_BLUE if a > 0 else N_ORANGE for a in ah], s=22, edgecolors="none", label="11 held-out")
    axG.set_xlim(mn, mx); axG.set_ylim(mn, mx)
    axG.set_xlabel("Predicted ΔU (4-param)"); axG.set_ylabel("Observed ΔU (FashionMNIST)")
    axG.legend(loc="lower right")
    tag(axG, "G")

    # H: Mechanistic SHAP Importance (AlphaFold borderless horizontal bars)
    sh = dsh["mean_abs_oos_shap"]
    items = [("Physical s", sh["Physical Substrate s (τ, λ)"], N_BLUE),
             ("Wiring vol", sh["3D Wiring Volume (V_fwd)"], N_SKY),
             ("Local w_bio", sh["Emergent Local Plasticity (w_bio)"], N_PINK),
             ("FastWt ||W||", sh["Dendritic Fast-Weight ||W_fast||"], N_AMBER),
             ("E/I veto", sh["E/I Conflict Veto Rate"], N_ORANGE)]
    items.sort(key=lambda x: x[1])
    yh = np.arange(5)
    nat_bar(axH, yh, [x[1] for x in items], [x[2] for x in items], width=0.56, horizontal=True)
    axH.set_yticks(yh); axH.set_yticklabels([x[0] for x in items])
    axH.set_xlabel("Mean |SHAP| impact on U")
    tag(axH, "H")

    save_fig(fig, "fig2")


# =============================================================================
# FIG 3: Result 3 — Proposition 6
# =============================================================================
def build_fig3() -> None:
    fig, (axA, axB, axC, axD, axE, axF, axG, axH) = make_8panel_fig()
    d_rel = json.load(open("results_v3/relational_hidden_rule_knockout.json"))
    d_p0  = json.load(open("results_v3/virtual_spine_p0_closure.json"))
    d_p6  = json.load(open("results_v3/proposition6_grand_slam.json"))

    draw_schematic_fig3(axA)
    tag(axA, "A", x=-0.05, y=1.02)

    # B: Zero-Task-Token Relational Switching (AlphaFold borderless bars!)
    m_ord = [("R1_Static_Pretrained", "Static"), ("R2_LastBatch_OutputMap", "OutMap"),
             ("R4_ByteMatched_uint8_Replay", "Replay"), ("R3_Continual_FT", "Cont. FT"),
             ("R5_AutoMP3_NoSurprise", "NoSurp."), ("R6_Cooldown_Surprise_MP3", "Cool MP3")]
    yb = np.arange(6)
    onl = [d_rel["summary"][k]["post_pretrain_mean_acc"]["mean"]*100 for k, _ in m_ord]
    rec = [d_rel["summary"][k]["return_10step_mean"]["mean"]*100 for k, _ in m_ord]
    nat_bar(axB, yb + 0.17, onl, [N_SKY]*5 + [N_BLUE], width=0.32, horizontal=True)
    nat_bar(axB, yb - 0.17, rec, ["#D9D9D9"]*5 + [N_ORANGE], width=0.32, horizontal=True)
    axB.set_yticks(yb); axB.set_yticklabels([n for _, n in m_ord])
    axB.set_xlim(0, 100); axB.set_xlabel("Strict prequential accuracy (%)")
    axB.legend(handles=[Patch(facecolor=N_BLUE, label="Online"), Patch(facecolor=N_ORANGE, label="10-step recall")],
               loc="lower right")
    tag(axB, "B")

    # C: Balanced Per-Rule Recall (Clean Nature lines)
    xc = np.arange(3)
    for k, lbl, col in [("R6_Cooldown_Surprise_MP3", "Cool MP3", N_BLUE),
                        ("R4_ByteMatched_uint8_Replay", "5k Replay", N_AMBER),
                        ("R2_LastBatch_OutputMap", "OutMap", N_ORANGE)]:
        axC.plot(xc, [d_rel["summary"][k][f"return_10step_{r}"]["mean"]*100 for r in ["A", "B", "C"]],
                 color=col, lw=1.5, label=lbl)
    axC.set_xticks(xc); axC.set_xticklabels(["Rule A", "Rule B", "Rule C"])
    axC.set_ylim(0, 102); axC.set_xlabel("Hidden rule"); axC.set_ylabel("10-step recall (%)")
    axC.legend(loc="lower left")
    tag(axC, "C")

    # D: Coupled-Init Exact Identity (Borderless bars)
    eq = d_p0["part1_exact_equivalence"]
    ev_p = np.mean([r["lazy_evals"] for r in eq]) / 32.0 * 100
    kb_p = np.mean([r["lazy_bytes"] for r in eq]) / np.mean([r["fixed32_bytes"] for r in eq]) * 100
    xd = np.arange(2)
    nat_bar(axD, xd - 0.17, [100.0, 100.0], [N_SKY, N_SKY], width=0.32)
    nat_bar(axD, xd + 0.17, [ev_p, kb_p],   [N_BLUE, N_BLUE], width=0.32)
    axD.set_xticks(xd); axD.set_xticklabels(["Routing evals", "Live memory"])
    axD.set_ylim(0, 118); axD.set_ylabel("Cost (% of Fixed-32)")
    axD.legend(handles=[Patch(facecolor=N_SKY, label="Fixed-32"), Patch(facecolor=N_BLUE, label="Lazy β=0")], loc="upper right")
    tag(axD, "D")

    # E: Disjoint Unknown-K Pareto Frontier (Visually replaces Table 1)
    p3 = d_p0["part3_disjoint_resource_audit"]
    for m, nm, col, mk, sz in [
        ("Fixed3", "Fix-3", N_AMBER, "s", 36), ("Fixed6", "Fix-6", N_SKY, "^", 40),
        ("Fixed12", "Fix-12", N_ORANGE, "D", 44), ("Fixed32", "Fix-32", N_GREY, "v", 38),
        ("Lazy_Exact_b0", "Lazy β=0", N_PINK, "P", 44), ("FreeEnergy_b025", "FE β=0.25", N_BLUE, "o", 72),
    ]:
        acc = np.mean([np.mean([p3[k][m][i]["batch_acc"]*100 for k in ["K3","K6","K12"]]) for i in range(8)])
        kb  = np.mean([np.mean([p3[k][m][i]["actual_total_bytes"]/1024 for k in ["K3","K6","K12"]]) for i in range(8)])
        axE.scatter(kb, acc, s=sz, color=col, marker=mk, edgecolors="none", zorder=5)
        dx, dy = (35, -0.35)
        if m == "FreeEnergy_b025": dx, dy = -60, 0.45
        elif m == "Lazy_Exact_b0": dx, dy = -120, -0.82
        elif m == "Fixed12": dx, dy = 35, 0.28
        elif m == "Fixed32": dx, dy = -250, -0.75
        axE.text(kb + dx, acc + dy, nm, fontsize=5.4, color=col)
    axE.set_xlim(140, 1450); axE.set_ylim(75.0, 82.6)
    axE.set_xlabel("Actual live memory (KB)"); axE.set_ylabel("Disjoint accuracy (%)")
    tag(axE, "E")

    # F: Unknown-K Routing Scaling (Clean Nature curves)
    xf = np.arange(3)
    for m, lbl, col, ls in [("Fixed12", "Fixed-12", N_ORANGE, "--"),
                            ("Lazy_Exact_b0", "Lazy β=0", N_AMBER, "-."),
                            ("FreeEnergy_b025", "FE β=0.25", N_BLUE, "-")]:
        axF.plot(xf, [np.mean([r["mean_route_evals"] for r in p3[f"K{k}"][m]]) for k in [3,6,12]],
                 color=col, lw=1.5, ls=ls, label=lbl)
    axF.set_xticks(xf); axF.set_xticklabels(["3", "6", "12"])
    axF.set_ylim(0, 13.5); axF.set_xlabel("True rule count (K)"); axF.set_ylabel("Routing evals / step")
    axF.legend(loc="center left")
    tag(axF, "F")

    # G: Single-Sample (batch=1) Return Recall (AlphaFold borderless bars + capless whiskers)
    b1 = d_p0["part2_b1_single_sample"]
    b1_ms = [("SingleSlot", "Single", N_SKY), ("Fixed12", "Fix-12", N_ORANGE),
             ("Lazy_b0", "Lazy β=0", N_AMBER), ("FreeEnergy_b025", "FE β=0.25", N_BLUE)]
    xg = np.arange(4)
    bv = [np.mean([r["return_recall"]*100 for r in b1[k]]) for k, _, _ in b1_ms]
    bse = [np.std([r["return_recall"]*100 for r in b1[k]], ddof=1)/np.sqrt(8) for k, _, _ in b1_ms]
    nat_bar(axG, xg, bv, [c for _, _, c in b1_ms], width=0.52, yerr=bse)
    axG.set_xticks(xg); axG.set_xticklabels([l for _, l, _ in b1_ms])
    axG.set_ylim(0, 76); axG.set_xlabel("Policy (batch = 1)"); axG.set_ylabel("40-step recall (%)")
    tag(axG, "G")

    # H: FashionMNIST 5-Regime Sensor Drift Pareto
    pc = d_p6["partC_fashion_real_drift"]
    for m, nm, col in [("SingleSlot_FT", "Single", N_GREY), ("Dense_Fixed12", "Dense-12", N_ORANGE),
                       ("Lazy_Fixed12", "Lazy-12", N_AMBER), ("FreeEnergy_MDL", "FE MDL", N_BLUE)]:
        rc = np.mean([r["return_recall_10"]*100 for r in pc[m]])
        kb = np.mean([r["actual_total_bytes"]/1024 for r in pc[m]])
        axH.scatter(kb, rc, s=68 if m == "FreeEnergy_MDL" else 40, color=col, edgecolors="none", zorder=5)
        axH.text(kb + (35 if kb < 700 else -180), rc + (2.5 if m != "Dense_Fixed12" else -5.0), nm, fontsize=5.4, color=col)
    axH.set_xlim(20, 1080); axH.set_ylim(20, 64)
    axH.set_xlabel("FashionMNIST memory (KB)"); axH.set_ylabel("10-step recall (%)")
    tag(axH, "H")

    save_fig(fig, "fig3")


# =============================================================================
# FIG 4: Result 4 — Theorems 7 & 8
# =============================================================================
def build_fig4() -> None:
    fig, (axA, axB, axC, axD, axE, axF, axG, axH) = make_8panel_fig()
    d7 = json.load(open("results_v3/theorem7_homeostasis_and_hardware.json"))
    d6 = json.load(open("results_v3/proposition6_grand_slam.json"))
    d8 = json.load(open("results_v3/theorem8_complexity_recovery.json"))
    dl = json.load(open("results_v3/final_lifecycle_closure.json"))

    draw_schematic_fig4(axA)
    tag(axA, "A", x=-0.05, y=1.02)

    # B: 600-Segment Bounded Homeostasis (Dohare Nature 2024 clean ribbons!)
    p1 = d7["part1_600seg_homeostasis"]
    ckpts = [100, 200, 400, 500, 600]
    for nm, lbl, col, ls in [("Bounded_MDL_Thm7A", "Thm. 7 MDL", N_BLUE, "-"),
                             ("Matched_Const", "Const 0.60", N_AMBER, "-"),
                             ("Unbounded_MDL", "Unbnd MDL", N_ORANGE, "-"),
                             ("Linear", "Linear", N_PINK, "--")]:
        mat = np.array([[r["ckpt_slots"][str(c)] for c in ckpts] for r in p1[nm]], dtype=float)
        m, se = mat.mean(0), mat.std(0, ddof=1)/np.sqrt(8)
        axB.plot(ckpts, m, color=col, ls=ls, lw=1.5 if nm == "Bounded_MDL_Thm7A" else 1.15, label=lbl)
        axB.fill_between(ckpts, m - se, m + se, color=col, alpha=0.16)
    axB.axhline(9, color="#888888", ls=":", lw=0.75)
    axB.text(105, 9.2, "M* = 9", fontsize=5.4, color=N_GREY)
    axB.set_ylim(2.2, 9.9); axB.set_xlabel("Segment (zero cap)"); axB.set_ylabel("Instantiated slots m(t)")
    axB.legend(loc="center right", bbox_to_anchor=(1.0, 0.72))
    tag(axB, "B")

    # C: Creation Penalty beta Trade-Off
    pb = d6["partB_beta_calibration"]
    bs = [float(b) for b in pb["betas"]]
    acc_b = [np.mean([r["acc"]*100 for r in pb["by_beta"][f"{b:.2f}"]]) for b in bs]
    kb_b  = [np.mean([r["actual_kb"] for r in pb["by_beta"][f"{b:.2f}"]]) for b in bs]
    axC.plot(bs, acc_b, color=N_BLUE, lw=1.5)
    axC2 = axC.twinx()
    axC2.spines["top"].set_visible(False); axC2.spines["right"].set_linewidth(0.55)
    axC2.plot(bs, kb_b, color=N_PINK, lw=1.3, ls="--")
    axC.axvline(0.25, color="#BBBBBB", ls=":", lw=0.75)
    axC.set_xlabel("Creation penalty (β)")
    axC.set_ylabel("Online accuracy (%)", color=N_BLUE)
    axC2.set_ylabel("Live memory (KB)", color=N_PINK, fontsize=6.0, labelpad=2)
    axC2.tick_params(labelsize=5.4, colors=N_PINK)
    tag(axC, "C")

    # D: Real Apple CPU vs MPS GPU Timing
    p2 = d7["part2_real_hardware"]
    betas = p2["betas"]
    ev_c = [np.mean([r["evals"] for r in p2["runs"]["Apple_CPU"][f"{b:.2f}"]]) for b in betas]
    ms_c = [np.mean([r["real_wall_ms_per_100"] for r in p2["runs"]["Apple_CPU"][f"{b:.2f}"]]) for b in betas]
    ev_g = [np.mean([r["evals"] for r in p2["runs"]["Apple_MPS_GPU"][f"{b:.2f}"]]) for b in betas]
    ms_g = [np.mean([r["real_wall_ms_per_100"] for r in p2["runs"]["Apple_MPS_GPU"][f"{b:.2f}"]]) for b in betas]
    axD.plot(ev_g, ms_g, color=N_ORANGE, lw=1.5, label="Apple MPS (33.7 ms/ev)")
    axD.plot(ev_c, ms_c, color=N_BLUE,   lw=1.5, label="Apple CPU (3.7 ms/ev)")
    axD.set_ylim(0, 430); axD.set_xlabel("Routing evals / step"); axD.set_ylabel("Wall-clock (ms/100 st)")
    axD.legend(loc="upper left")
    tag(axD, "D")

    # E: Real Hardware Bifurcation Utility
    lam_mid = 2.0e-4
    u_cpu = [np.mean([r["acc"] - lam_mid*r["real_wall_ms_per_100"] for r in p2["runs"]["Apple_CPU"][f"{b:.2f}"]]) for b in betas]
    u_gpu = [np.mean([r["acc"] - lam_mid*r["real_wall_ms_per_100"] for r in p2["runs"]["Apple_MPS_GPU"][f"{b:.2f}"]]) for b in betas]
    axE.plot(betas, u_cpu, color=N_BLUE,   lw=1.5, label="CPU (β* = 0.00)")
    axE.plot(betas, u_gpu, color=N_ORANGE, lw=1.5, label="MPS (β* = 0.25)")
    axE.scatter([betas[np.argmax(u_cpu)]], [max(u_cpu)], s=32, color=N_BLUE, zorder=6)
    axE.scatter([betas[np.argmax(u_gpu)]], [max(u_gpu)], s=32, color=N_ORANGE, zorder=6)
    axE.set_xlabel("Creation penalty (β)"); axE.set_ylabel("Hardware net utility")
    axE.legend(loc="center right")
    tag(axE, "E")

    # F: Theorem 8 Complexity Recovery across K = 2..10
    ks8 = np.array(d8["Ks"], dtype=float)
    axF.plot([1.5, 10.5], [1.5, 10.5], color="#CCCCCC", ls=":", lw=0.8)
    for reg, lbl, col in [("InsideBand_Thm8", "Inside band", N_BLUE),
                          ("BelowBand_b0", "Below (β=0)", N_ORANGE),
                          ("AboveBand_b26", "Above (β=2.6)", N_AMBER)]:
        ms = np.array([np.mean([r["n_slots_final"] for r in d8["results"][reg][f"K{int(k)}"]]) for k in ks8])
        se = np.array([np.std([r["n_slots_final"] for r in d8["results"][reg][f"K{int(k)}"]], ddof=1)/np.sqrt(8) for k in ks8])
        axF.plot(ks8, ms, color=col, lw=1.45, label=lbl)
        axF.fill_between(ks8, ms - se, ms + se, color=col, alpha=0.16)
    axF.set_xticks(ks8); axF.set_xlabel("True rule count (K)"); axF.set_ylabel("Discovered slots")
    axF.legend(loc="upper left")
    tag(axF, "F")

    # G: Fixed-15-Switch Effective Complexity Tracking (NoPrune vs Filopodia Pruning)
    keffs = np.array(dl["K_effs"], dtype=float)
    axG.plot([1.5, 8.6], [1.5, 8.6], color="#CCCCCC", ls=":", lw=0.8)
    for mode, col, lbl in [("NoPrune", N_ORANGE, "No pruning"), ("WithPrune", N_BLUE, "Filopodia prune")]:
        ms = np.array([np.mean([r["m_final"] for r in dl[mode][f"Keff{int(k)}"]]) for k in keffs])
        se = np.array([np.std([r["m_final"] for r in dl[mode][f"Keff{int(k)}"]], ddof=1)/np.sqrt(8) for k in keffs])
        axG.plot(keffs, ms, color=col, lw=1.5, label=lbl)
        axG.fill_between(keffs, ms - se, ms + se, color=col, alpha=0.18)
    axG.set_xticks(keffs); axG.set_ylim(1.2, 10.8)
    axG.set_xlabel("Effective K_eff (15 switches)"); axG.set_ylabel("Retained structures")
    axG.legend(loc="upper left")
    tag(axG, "G")

    # H: Exploratory-Consolidation Synergy (AlphaFold borderless bars — replaces Table 2)
    metrics = [("Cum. created", lambda r, k: r["m_allocated_cum"], N_GREEN),
               ("Final MAE",    lambda r, k: abs(r["m_final"] - k), N_BLUE),
               ("Live memory",  lambda r, k: r["actual_kb"], N_SKY),
               ("Route evals",  lambda r, k: r["mean_evals"], N_PINK),
               ("Online acc",   lambda r, k: r["batch_acc"]*100, N_GREY)]
    yh = np.arange(5)[::-1]
    pcts = []
    for _, fn, _ in metrics:
        v_no = np.array([np.mean([fn(dl["NoPrune"][f"Keff{int(k)}"][i], k) for k in keffs]) for i in range(8)])
        v_pr = np.array([np.mean([fn(dl["WithPrune"][f"Keff{int(k)}"][i], k) for k in keffs]) for i in range(8)])
        pcts.append(((v_pr - v_no) / np.maximum(1e-9, v_no) * 100.0).mean())
    axH.axvline(0.0, color=N_INK, lw=0.55)
    nat_bar(axH, yh, pcts, [m[2] for m in metrics], width=0.56, horizontal=True)
    axH.set_yticks(yh); axH.set_yticklabels([m[0] for m in metrics])
    axH.set_xlim(-72, 18); axH.set_xlabel("Pruning effect (%)")
    tag(axH, "H")

    save_fig(fig, "fig4")


# =============================================================================
# FIG 5: Result 5 — Corollary 5
# =============================================================================
def build_fig5() -> None:
    fig, (axA, axB, axC, axD, axE, axF, axG, axH) = make_8panel_fig()
    d_mfl = json.load(open("results_v3/real_macaque_29x29_empirical.json"))
    d_msw = json.load(open("results_v3/real_macaque_slope_sweep.json"))
    d_mrc = json.load(open("results_v3/macaque_reciprocal_breakdown_prediction.json"))
    d_cel = json.load(open("results_v3/celegans_neuron_only_reciprocity.json"))
    d_mus = json.load(open("results_v3/real_living_brain_39sessions_strict.json"))
    d_cor = json.load(open("results_v3/real_cortical_ei_controlled_coupling.json"))

    draw_schematic_fig5(axA)
    tag(axA, "A", x=-0.05, y=1.02)

    # B: Macaque 29x29 FLN Exponential Distance Decay (Clean Nature curves)
    u_b = np.array(d_mfl["u_bins_matched"])
    axB.semilogy(u_b, d_mfl["real_macaque_fln_norm"], color=N_INK, lw=1.6, label="Real macaque")
    axB.semilogy(u_b, d_mfl["bio_model_norm"], color=N_BLUE, lw=1.4, label="Bio model")
    axB.semilogy(u_b, d_mfl["sil_model_norm"], color=N_ORANGE, lw=1.2, ls="--", label="Silicon ctrl")
    axB.set_xlabel("Normalized cortical distance"); axB.set_ylabel("Normalized FLN weight")
    axB.legend(loc="lower left")
    tag(axB, "B")

    # C: Macaque Wiring-Pressure Sweep
    lams_s = [0.0, 0.85, 3.0, 8.0, 16.0]
    xc = np.arange(5)
    axC.plot(xc, [d_msw[str(l)]["decay_slope"] for l in lams_s], color=N_BLUE, lw=1.5)
    axC.axhline(6.986, color="#888888", ls=":", lw=0.75)
    axC2 = axC.twinx()
    axC2.spines["top"].set_visible(False); axC2.spines["right"].set_linewidth(0.55)
    axC2.plot(xc, [d_msw[str(l)]["task_acc"]*100 for l in lams_s], color=N_ORANGE, lw=1.3, ls="--")
    axC.set_xticks(xc); axC.set_xticklabels([str(l) for l in lams_s])
    axC.set_ylim(0, 8.0); axC2.set_ylim(0, 108)
    axC.set_xlabel("Wiring pressure (λ)")
    axC.set_ylabel("Decay slope", color=N_BLUE)
    axC2.set_ylabel("Task accuracy (%)", color=N_ORANGE, fontsize=6.0, labelpad=2)
    axC2.tick_params(labelsize=5.4, colors=N_ORANGE)
    tag(axC, "C")

    # D: Macaque Reciprocity vs Distance (Clean Shaded Ribbon)
    bins = d_mrc["bins"]
    dist = np.array(bins["centers_mm"])
    rec, rse = np.array(bins["recip_rate"])*100, np.array(bins["recip_se"])*100
    axD.plot(dist, rec, color=N_BLUE, lw=1.5)
    axD.fill_between(dist, np.clip(rec - rse, 0, 100), np.clip(rec + rse, 0, 100), color=N_BLUE, alpha=0.18)
    axD.set_ylim(0, 108); axD.set_xlabel("Cortical distance (mm)"); axD.set_ylabel("Reciprocal pairs (%)")
    tag(axD, "D")

    # E: C. elegans 277-Neuron Reciprocity (AlphaFold borderless bars)
    xe = np.arange(3)
    ce_v = [d_cel["short_q25_rate"]*100, d_cel["overall_reciprocity"]*100, d_cel["long_q75_rate"]*100]
    nat_bar(axE, xe, ce_v, [N_BLUE, N_SKY, N_ORANGE], width=0.52)
    axE.set_xticks(xe); axE.set_xticklabels(["Short Q25", "All pairs", "Long Q75"])
    axE.set_ylim(0, 38); axE.set_xlabel("C. elegans distance"); axE.set_ylabel("Reciprocity (%)")
    tag(axE, "E")

    # F: 39-Session / 10-Mouse Zero-Leakage Utility (AlphaFold borderless bars)
    am = d_mus["test_C_zero_leakage_benchmark"]["animal_utility_means"]
    pl = [("P3_Naive_BioMimic_Dale", "Dale", N_ORANGE), ("P1_Pure_Silicon_BP", "BP", N_AMBER),
          ("P2_Pure_Bio_Local", "Bio", N_PINK), ("P4_Unified_SelfLearn", "MP3", N_BLUE)]
    xf = np.arange(4); base_y = -1.36
    nat_bar(axF, xf, [am[k] - base_y for k, _, _ in pl], [c for _, _, c in pl], width=0.54, bottom=base_y)
    axF.set_xticks(xf); axF.set_xticklabels([l for _, l, _ in pl])
    axF.set_ylim(base_y, -0.88); axF.set_xlabel("Learning rule (10 mice)"); axF.set_ylabel("Zero-leakage utility")
    tag(axF, "F")

    # G: Post-Error State-Jump Suppression (Borderless bars)
    tb = d_mus["test_B_post_error_gating"]
    xg = np.array([0, 1]); mg = [tb["animal_rew_mean"], tb["animal_err_mean"]]
    nat_bar(axG, xg, [m - 0.040 for m in mg], [N_SKY, N_BLUE], width=0.46, bottom=0.040)
    axG.set_xticks(xg); axG.set_xticklabels(["After reward", "After error"])
    axG.set_xlim(-0.55, 1.55); axG.set_ylim(0.040, 0.062)
    axG.set_ylabel(r"State jump $\|\Delta \mathbf{r}\|_2/\sqrt{N}$")
    tag(axG, "G")

    # H: 10-ms Cortical Lagged Coupling (AlphaFold borderless bars + capless 95% CI whiskers!)
    c_un  = d_cor["unadjusted_10ms_ie_coupling"]
    c_adj = d_cor["adjusted_10ms_ie_coupling"]
    c_lp  = d_cor["matched_lick_present_10ms_coupling"]
    c_la  = d_cor["matched_lick_absent_10ms_coupling"]
    f_it = [("Unadj.", c_un["mouse_mean"], (c_un["mouse_ci95"][1]-c_un["mouse_ci95"][0])/2, N_SKY),
            ("Full adj.", c_adj["mouse_mean"], (c_adj["mouse_ci95"][1]-c_adj["mouse_ci95"][0])/2, N_BLUE),
            ("Lick+", c_lp["mouse_mean"], (c_lp["mouse_ci95"][1]-c_lp["mouse_ci95"][0])/2, N_GREEN),
            ("Lick-", c_la["mouse_mean"], (c_la["mouse_ci95"][1]-c_la["mouse_ci95"][0])/2, N_AMBER)]
    xh = np.arange(4)
    axH.axhline(0.0, color=N_INK, lw=0.55)
    nat_bar(axH, xh, [i[1] for i in f_it], [i[3] for i in f_it], width=0.52, yerr=[i[2] for i in f_it])
    axH.set_xticks(xh); axH.set_xticklabels([i[0] for i in f_it])
    axH.set_ylim(-0.18, 0.13); axH.set_xlabel("Control stratum"); axH.set_ylabel("Δ10-ms coupling (95% CI)")
    tag(axH, "H")

    save_fig(fig, "fig5")


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    print("ALL 5 NATURE-CLONED PURE-VECTOR FIGURES (fig1.pdf .. fig5.pdf) GENERATED!")
