#!/usr/bin/env python3
"""
Figs. 3, 4, 5 built strictly with scipilot-figure-skill + plot-from-data,
100% unified in palette, typography, and layout with fig1.pdf & fig2.pdf:
  - Panel A cleanly reserved for the author's own framework diagram.
  - Zero boxplots, zero dumbbells, zero dual-Y-axis pitfalls, zero raster objects, zero Type 3 fonts.
  - Single embedded Helvetica CID TrueType font matching Science body text.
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
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

sys.path.insert(0, "/Users/yyl/.gemini/config/skills/scipilot-figure-skill/scripts")
from setup_style import setup_style
import visual_qa

OUT_DIR = "paper/science_figures"
QA_DIR  = "/Users/yyl/.gemini/antigravity/brain/8edaf689-823d-4c46-9c5b-df2c57fc35b7/scratch/fig_qa"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(QA_DIR, exist_ok=True)

# Unified Palette (100% identical across fig1.pdf .. fig5.pdf)
C_HERO  = "#1B3D6E"
C_BASE  = "#A8C8E8"
C_MID   = "#4A7BB7"
C_GREEN = "#2E7D5B"
C_DELTA = "#CC2200"
C_AMBER = "#D98A1C"
C_GRAY  = "#7F8C99"
C_INK   = "#1A1F24"


def init_rc() -> None:
    setup_style(journal="science", lang="en", use_sciplots=False)
    plt.rcParams.update({
        "figure.constrained_layout.use": False,
        "font.size": 6.6,
        "axes.labelsize": 6.8,
        "axes.titlesize": 7.0,
        "xtick.labelsize": 5.9,
        "ytick.labelsize": 5.9,
        "legend.fontsize": 5.3,
        "axes.linewidth": 0.65,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
    })


def ptag(ax: plt.Axes, letter: str, x: float = -0.22, y: float = 1.07) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.0, fontweight="bold",
            va="bottom", ha="left", color=C_INK)


def reserve_panel_a(ax: plt.Axes, title: str) -> None:
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(Rectangle((0.01, 0.02), 0.98, 0.96, facecolor="white",
                           edgecolor="#CBD5E1", lw=0.75, ls="--"))
    ax.text(0.50, 0.50, f"Panel A — {title}\n(Reserved for author artwork)",
            ha="center", va="center", fontsize=7.5, color="#94A3B8", style="italic")
    ptag(ax, "A", x=-0.05, y=1.02)


def paired_delta(ax, groups, base_v, meth_v, deltas, ylabel, ylim,
                 base_lbl="Baseline", meth_lbl="MetaPhase", seed_b=None, seed_m=None,
                 bottom=0.0):
    x = np.arange(len(groups))
    bw, gap = 0.32, 0.04
    ax.bar(x - bw/2 - gap/2, [v - bottom for v in base_v], width=bw, bottom=bottom,
           color=C_BASE, edgecolor=C_INK, lw=0.6, label=base_lbl, zorder=3)
    ax.bar(x + bw/2 + gap/2, [v - bottom for v in meth_v], width=bw, bottom=bottom,
           color=C_HERO, edgecolor=C_INK, lw=0.6, label=meth_lbl, zorder=3)
    rng = np.random.default_rng(13)
    span = ylim[1] - ylim[0]
    for i, (bv, mv, dl) in enumerate(zip(base_v, meth_v, deltas)):
        xb, xm = x[i] - bw/2 - gap/2, x[i] + bw/2 + gap/2
        ax.plot([xb - bw*0.45, xm + bw*0.45], [bv, bv], color=C_INK, ls="--", lw=0.6, alpha=0.65, zorder=4)
        if abs(bv - mv) > span * 0.06:
            ax.annotate("", xy=(xm, mv), xytext=(xm, bv),
                        arrowprops=dict(arrowstyle="-|>", color=C_DELTA, lw=1.0, mutation_scale=7.2), zorder=6)
        ax.text(xm, max(bv, mv) + span * 0.035, dl, ha="center", va="bottom",
                fontsize=5.8, fontweight="bold", color=C_DELTA, zorder=7)
        if seed_b is not None:
            ax.scatter(xb + rng.uniform(-0.07, 0.07, len(seed_b[i])), seed_b[i],
                       s=7, color=C_INK, alpha=0.35, edgecolors="none", zorder=5)
        if seed_m is not None:
            ax.scatter(xm + rng.uniform(-0.07, 0.07, len(seed_m[i])), seed_m[i],
                       s=7, color="white", edgecolors=C_INK, lw=0.35, alpha=0.85, zorder=5)
    ax.set_xticks(x); ax.set_xticklabels(groups)
    ax.set_ylim(ylim); ax.set_ylabel(ylabel)


def finalize_and_save(fig: plt.Figure, name: str) -> None:
    issues = visual_qa.audit_layout(fig)
    print(f"[{name}] SciPilot visual_qa issues: {len(issues)}")
    for iss in issues:
        print("  ", iss)
    pdf_p = os.path.join(OUT_DIR, f"{name}.pdf")
    png_p = os.path.join(QA_DIR, f"{name}_scipilot.png")
    fig.savefig(pdf_p, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_p, format="png", dpi=240, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved pure-vector {pdf_p}")


# =============================================================================
# FIG 3: Result 3 — Proposition 6 (Virtual-Spine Dynamic Transformer & Audit)
# =============================================================================
def build_fig3() -> None:
    init_rc()
    d_rel = json.load(open("results_v3/relational_hidden_rule_knockout.json"))
    d_p0  = json.load(open("results_v3/virtual_spine_p0_closure.json"))
    d_p6  = json.load(open("results_v3/proposition6_grand_slam.json"))

    fig = plt.figure(figsize=(7.2, 7.3), dpi=300, facecolor="white")
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1.12, 1.0, 1.0],
                  hspace=0.46, wspace=0.42, left=0.08, right=0.97, top=0.95, bottom=0.06)
    axA = fig.add_subplot(gs[0, 0:2])
    axB = fig.add_subplot(gs[0, 2])
    axC = fig.add_subplot(gs[1, 0])
    axD = fig.add_subplot(gs[1, 1])
    axE = fig.add_subplot(gs[1, 2], polar=True)  # plot-from-data `radar_dual_series`!
    axF = fig.add_subplot(gs[2, 0])
    axG = fig.add_subplot(gs[2, 1])
    axH = fig.add_subplot(gs[2, 2])

    reserve_panel_a(axA, "Virtual-Spine Transformer Schematic")

    # B: Zero-Task-Token Relational Switching (`plot-from-data` `bar_grouped_hatch`!)
    m_ord = [("R1_Static_Pretrained", "Static"), ("R2_LastBatch_OutputMap", "OutMap"),
             ("R4_ByteMatched_uint8_Replay", "Replay"), ("R3_Continual_FT", "Cont.FT"),
             ("R5_AutoMP3_NoSurprise", "NoSurp"), ("R6_Cooldown_Surprise_MP3", "Cool MP3")]
    yb = np.arange(6)
    onl = [d_rel["summary"][k]["post_pretrain_mean_acc"]["mean"]*100 for k, _ in m_ord]
    rec = [d_rel["summary"][k]["return_10step_mean"]["mean"]*100 for k, _ in m_ord]
    axB.barh(yb + 0.17, onl, height=0.32, color=[C_BASE]*5 + [C_HERO], edgecolor=C_INK, lw=0.5, label="Online")
    bars_r = axB.barh(yb - 0.17, rec, height=0.32, color=["#DCE6F0"]*5 + [C_MID], edgecolor=C_INK, lw=0.5, label="10-st rec.")
    bars_r[-1].set_hatch("///")
    axB.set_yticks(yb); axB.set_yticklabels([n for _, n in m_ord], fontsize=5.6)
    axB.set_xlim(0, 102); axB.set_title("Zero-Token Rule Switching")
    axB.set_xlabel("Strict prequential acc (%)")
    axB.legend(loc="lower right", fontsize=5.2)
    ptag(axB, "B")

    # C: Balanced Per-Rule Recall (`line_confidence_band`)
    xc = np.arange(3)
    for k, lbl, col, ls, mk in [
        ("R6_Cooldown_Surprise_MP3", "Cool MP3", C_HERO, "-", "o"),
        ("R4_ByteMatched_uint8_Replay", "5k Replay", C_MID, "--", "s"),
        ("R2_LastBatch_OutputMap", "OutMap", C_DELTA, ":", "^"),
    ]:
        vs = [d_rel["summary"][k][f"return_10step_{r}"]["mean"]*100 for r in ["A", "B", "C"]]
        axC.plot(xc, vs, color=col, ls=ls, lw=1.6 if k == "R6_Cooldown_Surprise_MP3" else 1.25, marker=mk, ms=3.5, label=lbl)
    axC.set_xticks(xc); axC.set_xticklabels(["Rule A", "Rule B", "Rule C"])
    axC.set_ylim(0, 105); axC.set_title("Per-Rule 10-Step Recall")
    axC.set_xlabel("Hidden relational rule"); axC.set_ylabel("Return recall (%)")
    legC = axC.legend(loc="lower left"); legC.get_texts()[0].set_fontweight("bold")
    ptag(axC, "C")

    # D: Coupled-Init Exact Identity (`bar_paired_delta`)
    eq = d_p0["part1_exact_equivalence"]
    ev_p = np.mean([r["lazy_evals"] for r in eq]) / 32.0 * 100
    kb_p = np.mean([r["lazy_bytes"] for r in eq]) / np.mean([r["fixed32_bytes"] for r in eq]) * 100
    paired_delta(axD, ["Routing\nevals", "Live\nmemory"], [100.0, 100.0], [ev_p, kb_p],
                 [f"-{100-ev_p:.1f}%", f"-{100-kb_p:.1f}%"],
                 ylabel="Cost (% of Fixed-32)", ylim=(0, 140), base_lbl="Fixed-32", meth_lbl="Lazy β=0")
    axD.set_title("Exact Identity (Δlogit=0)")
    axD.legend(loc="upper center", ncol=2, fontsize=5.2)
    ptag(axD, "D")

    # E: 5-Axis Multi-Metric Radar (`plot-from-data` `radar_dual_series` — replaces Table 1!)
    p3 = d_p0["part3_disjoint_resource_audit"]
    def agg_m(mname):
        acc = np.mean([np.mean([p3[k][mname][i]["batch_acc"] for k in ["K3","K6","K12"]]) for i in range(8)])
        rec = np.mean([np.mean([p3[k][mname][i]["return_recall"] for k in ["K3","K6","K12"]]) for i in range(8)])
        ev  = np.mean([np.mean([p3[k][mname][i]["mean_route_evals"] for k in ["K3","K6","K12"]]) for i in range(8)])
        kb  = np.mean([np.mean([p3[k][mname][i]["actual_total_bytes"]/1024 for k in ["K3","K6","K12"]]) for i in range(8)])
        ms  = np.mean([np.mean([p3[k][mname][i]["e2e_ms_per_100"] for k in ["K3","K6","K12"]]) for i in range(8)])
        return acc, rec, ev, kb, ms
    a_f, r_f, e_f, k_f, t_f = agg_m("Fixed12")
    a_m, r_m, e_m, k_m, t_m = agg_m("FreeEnergy_b025")
    # Normalize each axis to [0, 1] where 1.0 = best (higher accuracy/recall, lower evals/mem/time)
    vals_mp3 = [a_m / 0.85, r_m / 0.85, 1.0 - e_m / 14.0, 1.0 - k_m / 950.0, 1.0 - t_m / 85.0]
    vals_f12 = [a_f / 0.85, r_f / 0.85, 1.0 - e_f / 14.0, 1.0 - k_f / 950.0, 1.0 - t_f / 85.0]
    rad_lbls = ["Acc", "Recall", "Eval\neff.", "Mem\neff.", "Speed"]
    ang = np.linspace(0, 2*np.pi, len(rad_lbls), endpoint=False).tolist()
    ang += ang[:1]; vals_mp3 += vals_mp3[:1]; vals_f12 += vals_f12[:1]
    axE.set_theta_offset(np.pi / 2); axE.set_theta_direction(-1)
    axE.plot(ang, vals_mp3, color=C_HERO, lw=1.6, label="FE β=0.25")
    axE.fill(ang, vals_mp3, color=C_HERO, alpha=0.18)
    axE.plot(ang, vals_f12, color=C_DELTA, lw=1.25, ls="--", label="Fixed-12")
    axE.fill(ang, vals_f12, color=C_DELTA, alpha=0.08)
    axE.set_xticks(ang[:-1]); axE.set_xticklabels(rad_lbls, fontsize=5.3)
    axE.set_ylim(0, 1.05); axE.set_yticks([0.4, 0.7, 1.0]); axE.set_yticklabels(["", "", ""], fontsize=4.5)
    axE.grid(color="#D5DCE3", lw=0.5); axE.spines["polar"].set_color("#B8C4D0"); axE.spines["polar"].set_linewidth(0.6)
    axE.set_title("Efficiency Radar", pad=12, y=1.11)
    axE.legend(loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=2, fontsize=5.1)
    ptag(axE, "E", x=-0.26, y=1.12)

    # F: Unknown-K Routing Scaling (`line_confidence_band` Type B + seeds)
    xf = np.arange(3); ks = [3, 6, 12]
    rng = np.random.default_rng(19)
    for m, lbl, col, ls, mk in [("FreeEnergy_b025", "FE β=0.25", C_HERO, "-", "o"),
                                ("Lazy_Exact_b0", "Lazy β=0", C_MID, "--", "^"),
                                ("Fixed12", "Fixed-12", C_DELTA, ":", "s")]:
        arr = [[r["mean_route_evals"] for r in p3[f"K{k}"][m]] for k in ks]
        ms = np.array([np.mean(a) for a in arr])
        se = np.array([np.std(a, ddof=1)/np.sqrt(len(a)) for a in arr])
        axF.fill_between(xf, ms - se, ms + se, color=col, alpha=0.15)
        axF.plot(xf, ms, color=col, ls=ls, lw=1.6 if m == "FreeEnergy_b025" else 1.25, marker=mk, ms=3.4, label=lbl)
        if m == "FreeEnergy_b025":
            for xi, a in enumerate(arr):
                axF.scatter(xi + rng.uniform(-0.06, 0.06, len(a)), a, s=7, color=col, alpha=0.45, edgecolors="none")
    axF.set_xticks(xf); axF.set_xticklabels(["K=3", "K=6", "K=12"])
    axF.set_ylim(0, 14.0); axF.set_title("Unknown-K Scaling")
    axF.set_xlabel("Unknown rule count (K)"); axF.set_ylabel("Routing evals / step")
    legF = axF.legend(loc="center left"); legF.get_texts()[0].set_fontweight("bold")
    ptag(axF, "F")

    # G: Single-Sample (batch=1) Return Recall (`bar_paired_delta` + 8 seed dots!)
    b1 = d_p0["part2_b1_single_sample"]
    s_sg = [r["return_recall"]*100 for r in b1["SingleSlot"]]
    s_f12 = [r["return_recall"]*100 for r in b1["Fixed12"]]
    s_fe = [r["return_recall"]*100 for r in b1["FreeEnergy_b025"]]
    paired_delta(axG, ["vs. Single", "vs. Fixed-12"],
                 [np.mean(s_sg), np.mean(s_f12)], [np.mean(s_fe), np.mean(s_fe)],
                 [f"+{np.mean(s_fe)-np.mean(s_sg):.1f}pp", f"+{np.mean(s_fe)-np.mean(s_f12):.1f}pp"],
                 ylabel="40-step recall (%)", ylim=(0, 82), base_lbl="Baseline", meth_lbl="FE β=0.25",
                 seed_b=[s_sg, s_f12], seed_m=[s_fe, s_fe])
    axG.set_title("Single-Sample (batch=1)")
    axG.legend(loc="upper center", ncol=2, fontsize=5.2)
    ptag(axG, "G")

    # H: Real FashionMNIST 5-Regime Drift Memory (`bar_paired_delta` + 8 seed dots!)
    pc = d_p6["partC_fashion_real_drift"]
    kb_dn = [r["actual_total_bytes"]/1024 for r in pc["Dense_Fixed12"]]
    kb_lz = [r["actual_total_bytes"]/1024 for r in pc["Lazy_Fixed12"]]
    kb_fe = [r["actual_total_bytes"]/1024 for r in pc["FreeEnergy_MDL"]]
    paired_delta(axH, ["vs. Dense-12", "vs. Lazy-12"],
                 [np.mean(kb_dn), np.mean(kb_lz)], [np.mean(kb_fe), np.mean(kb_fe)],
                 [f"-{(1-np.mean(kb_fe)/np.mean(kb_dn))*100:.1f}%",
                  f"-{(1-np.mean(kb_fe)/np.mean(kb_lz))*100:.1f}%"],
                 ylabel="Live PyTorch mem (KB)", ylim=(0, 1280), base_lbl="Fixed-12", meth_lbl="FE MDL",
                 seed_b=[kb_dn, kb_lz], seed_m=[kb_fe, kb_fe])
    axH.set_title("FashionMNIST Drift (n=8)")
    axH.legend(loc="upper center", ncol=2, fontsize=5.2)
    ptag(axH, "H")

    finalize_and_save(fig, "fig3")


# =============================================================================
# FIG 4: Result 4 — Theorems 7 & 8 (600-Seg Bound, Real CPU/GPU, Filopodia Pruning)
# =============================================================================
def build_fig4() -> None:
    init_rc()
    d7 = json.load(open("results_v3/theorem7_homeostasis_and_hardware.json"))
    d6 = json.load(open("results_v3/proposition6_grand_slam.json"))
    d8 = json.load(open("results_v3/theorem8_complexity_recovery.json"))
    dl = json.load(open("results_v3/final_lifecycle_closure.json"))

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

    reserve_panel_a(axA, "Filopodia Lifecycle & Hardware Schematic")

    # B: Zero-Hard-Cap 600-Segment Bounded Homeostasis (`line_loss_with_inset`!)
    p1 = d7["part1_600seg_homeostasis"]
    ckpts = np.array([100, 200, 400, 500, 600])
    for nm, lbl, col, ls in [("Bounded_MDL_Thm7A", "Thm.7 MDL", C_HERO, "-"),
                             ("Matched_Const", "Const 0.60", C_MID, "--"),
                             ("Unbounded_MDL", "Unbnd MDL", C_DELTA, "-."),
                             ("Linear", "Linear", C_AMBER, ":")]:
        mat = np.array([[r["ckpt_slots"][str(c)] for c in ckpts] for r in p1[nm]], dtype=float)
        m, se = mat.mean(0), mat.std(0, ddof=1)/np.sqrt(8)
        axB.fill_between(ckpts, m - se, m + se, color=col, alpha=0.14)
        axB.plot(ckpts, m, color=col, ls=ls, lw=1.6 if nm == "Bounded_MDL_Thm7A" else 1.15, marker="o", ms=2.6, label=lbl)
    axB.axhline(9, color=C_DELTA, ls="--", lw=0.85)
    axB.text(105, 9.2, "Ceiling M* = 9", fontsize=5.4, color=C_DELTA, fontweight="bold")
    axB.set_ylim(2.2, 10.1); axB.set_title("600-Seg Homeostasis")
    axB.set_xlabel("Segment (zero cap)"); axB.set_ylabel("Instantiated slots m(t)")
    legB = axB.legend(loc="center right", bbox_to_anchor=(1.0, 0.72), fontsize=5.0)
    legB.get_texts()[0].set_fontweight("bold")
    ptag(axB, "B")

    # C: Creation Penalty beta Live Memory Calibration (NO dual Y-axis pitfall!)
    pb = d6["partB_beta_calibration"]
    bs = np.array([float(b) for b in pb["betas"]])
    kb_m = np.array([np.mean([r["actual_kb"] for r in pb["by_beta"][f"{b:.2f}"]]) for b in bs])
    kb_s = np.array([np.std([r["actual_kb"] for r in pb["by_beta"][f"{b:.2f}"]], ddof=1)/np.sqrt(8) for b in bs])
    axC.axvline(0.25, color=C_DELTA, ls="--", lw=0.85)
    axC.fill_between(bs, kb_m - kb_s, kb_m + kb_s, color=C_HERO, alpha=0.15)
    axC.plot(bs, kb_m, color=C_HERO, lw=1.6, marker="o", ms=3.4)
    axC.text(0.30, 680, "β = 0.25\nPeak acc\n80.88%", fontsize=5.4, color=C_DELTA, fontweight="bold")
    axC.set_title("Penalty β Memory Curve")
    axC.set_xlabel("Creation penalty (β)"); axC.set_ylabel("Live memory (KB)")
    ptag(axC, "C")

    # D: Real Two-Device Wall-Clock Timing (Apple CPU vs Apple MPS GPU)
    p2 = d7["part2_real_hardware"]
    betas = p2["betas"]
    ev_c = np.array([np.mean([r["evals"] for r in p2["runs"]["Apple_CPU"][f"{b:.2f}"]]) for b in betas])
    ms_c = np.array([np.mean([r["real_wall_ms_per_100"] for r in p2["runs"]["Apple_CPU"][f"{b:.2f}"]]) for b in betas])
    se_c = np.array([np.std([r["real_wall_ms_per_100"] for r in p2["runs"]["Apple_CPU"][f"{b:.2f}"]], ddof=1)/np.sqrt(8) for b in betas])
    ev_g = np.array([np.mean([r["evals"] for r in p2["runs"]["Apple_MPS_GPU"][f"{b:.2f}"]]) for b in betas])
    ms_g = np.array([np.mean([r["real_wall_ms_per_100"] for r in p2["runs"]["Apple_MPS_GPU"][f"{b:.2f}"]]) for b in betas])
    se_g = np.array([np.std([r["real_wall_ms_per_100"] for r in p2["runs"]["Apple_MPS_GPU"][f"{b:.2f}"]], ddof=1)/np.sqrt(8) for b in betas])
    axD.fill_between(ev_g, ms_g - se_g, ms_g + se_g, color=C_DELTA, alpha=0.15)
    axD.fill_between(ev_c, ms_c - se_c, ms_c + se_c, color=C_HERO, alpha=0.15)
    axD.plot(ev_g, ms_g, color=C_DELTA, lw=1.6, marker="o", ms=3.5, label="Apple MPS (33.7 ms/ev)")
    axD.plot(ev_c, ms_c, color=C_HERO,  lw=1.5, ls="--", marker="s", ms=3.3, label="Apple CPU (3.7 ms/ev)")
    axD.text(4.55, 195, "9.09x slope\nMPS -45.5 ms", ha="center", fontsize=5.5, color=C_DELTA, fontweight="bold")
    axD.set_ylim(0, 445); axD.set_title("Real Hardware Timing")
    axD.set_xlabel("Routing evals / step"); axD.set_ylabel("Wall-clock (ms/100 st)")
    axD.legend(loc="upper left", fontsize=5.0)
    ptag(axD, "D")

    # E: Real Hardware Net-Utility Bifurcation across beta
    lam_mid = 2.0e-4
    u_cpu = [np.mean([r["acc"] - lam_mid*r["real_wall_ms_per_100"] for r in p2["runs"]["Apple_CPU"][f"{b:.2f}"]]) for b in betas]
    u_gpu = [np.mean([r["acc"] - lam_mid*r["real_wall_ms_per_100"] for r in p2["runs"]["Apple_MPS_GPU"][f"{b:.2f}"]]) for b in betas]
    axE.axvline(0.0, color=C_HERO, ls=":", lw=0.8); axE.axvline(0.25, color=C_DELTA, ls=":", lw=0.8)
    axE.plot(betas, u_cpu, color=C_HERO,  lw=1.55, marker="s", ms=3.3, label="CPU (β*=0.00)")
    axE.plot(betas, u_gpu, color=C_DELTA, lw=1.55, marker="o", ms=3.5, label="MPS (β*=0.25)")
    axE.scatter([0.0], [max(u_cpu)], s=55, facecolors="none", edgecolors=C_HERO, lw=1.2, zorder=6)
    axE.scatter([0.25], [max(u_gpu)], s=55, facecolors="none", edgecolors=C_DELTA, lw=1.2, zorder=6)
    axE.set_title("Hardware Bifurcation")
    axE.set_xlabel("Creation penalty (β)"); axE.set_ylabel("Hardware net utility")
    axE.legend(loc="center right")
    ptag(axE, "E")

    # F: Theorem 8 Rule-Count Complexity Recovery (`line_confidence_band`)
    ks8 = np.array(d8["Ks"], dtype=float)
    axF.plot([1.5, 10.5], [1.5, 10.5], color=C_GRAY, ls=":", lw=0.8)
    for reg, lbl, col, ls in [("InsideBand_Thm8", "Inside band", C_HERO, "-"),
                              ("BelowBand_b0", "Below (β=0)", C_DELTA, "--"),
                              ("AboveBand_b26", "Above (β=2.6)", C_MID, "-.")]:
        ms = np.array([np.mean([r["n_slots_final"] for r in d8["results"][reg][f"K{int(k)}"]]) for k in ks8])
        se = np.array([np.std([r["n_slots_final"] for r in d8["results"][reg][f"K{int(k)}"]], ddof=1)/np.sqrt(8) for k in ks8])
        axF.fill_between(ks8, ms - se, ms + se, color=col, alpha=0.14)
        axF.plot(ks8, ms, color=col, ls=ls, lw=1.6 if reg == "InsideBand_Thm8" else 1.2, marker="o", ms=3.0, label=lbl)
    axF.text(7.2, 2.5, "r = 0.984", fontsize=5.6, color=C_HERO, fontweight="bold")
    axF.set_xticks(ks8); axF.set_title("Rule Complexity Tracking")
    axF.set_xlabel("True rule count (K)"); axF.set_ylabel("Discovered slots")
    legF = axF.legend(loc="upper left", fontsize=5.0); legF.get_texts()[0].set_fontweight("bold")
    ptag(axF, "F")

    # G: Fixed-15-Switch Effective Complexity Tracking (NoPrune vs Filopodia Pruning + seeds)
    keffs = np.array(dl["K_effs"], dtype=float)
    rng = np.random.default_rng(7)
    axG.plot([1.5, 8.6], [1.5, 8.6], color=C_GRAY, ls=":", lw=0.8)
    for mode, col, lbl, jit in [("WithPrune", C_HERO, "Filopodia prune", +0.14), ("NoPrune", C_MID, "No pruning", -0.14)]:
        ms, ses = [], []
        for ke in keffs:
            vs = np.array([r["m_final"] for r in dl[mode][f"Keff{int(ke)}"]], dtype=float)
            ms.append(vs.mean()); ses.append(vs.std(ddof=1)/np.sqrt(8))
            axG.scatter(ke + jit + rng.uniform(-0.06, 0.06, 8), vs, color=col, s=8, alpha=0.35, edgecolors="none")
        ms, ses = np.array(ms), np.array(ses)
        axG.fill_between(keffs, ms - ses, ms + ses, color=col, alpha=0.15)
        axG.plot(keffs, ms, color=col, lw=1.6 if mode == "WithPrune" else 1.25, marker="o", ms=3.4, label=lbl)
    axG.text(5.3, 2.3, "r = 0.971\nK=2: 8/8", fontsize=5.5, color=C_HERO, fontweight="bold")
    axG.set_xticks(keffs); axG.set_ylim(1.2, 11.4); axG.set_title("Effective K_eff Tracking")
    axG.set_xlabel("Effective K_eff (15 sw)"); axG.set_ylabel("Retained structures")
    legG = axG.legend(loc="upper left"); legG.get_texts()[0].set_fontweight("bold")
    ptag(axG, "G")

    # H: Exploratory-Consolidation Synergy (`bar_paired_delta` — replaces Table 2!)
    def keff_means(mode, fn):
        return [np.mean([fn(dl[mode][f"Keff{int(k)}"][i], k) for k in keffs]) for i in range(8)]
    mae_n = keff_means("NoPrune",   lambda r, k: abs(r["m_final"] - k))
    mae_p = keff_means("WithPrune", lambda r, k: abs(r["m_final"] - k))
    kb_n  = [v / 100.0 for v in keff_means("NoPrune",   lambda r, k: r["actual_kb"])]
    kb_p  = [v / 100.0 for v in keff_means("WithPrune", lambda r, k: r["actual_kb"])]
    ev_n  = keff_means("NoPrune",   lambda r, k: r["mean_evals"])
    ev_p  = keff_means("WithPrune", lambda r, k: r["mean_evals"])
    paired_delta(axH, ["MAE\n(slots)", "Live KB\n(x100)", "Route\nevals"],
                 [np.mean(mae_n), np.mean(kb_n), np.mean(ev_n)],
                 [np.mean(mae_p), np.mean(kb_p), np.mean(ev_p)],
                 ["-57.9%", "-14.5%", "-10.7%"],
                 ylabel="Lifecycle metric", ylim=(0, 7.2), base_lbl="NoPrune", meth_lbl="Pruned")
    axH.set_title("Filopodia Pruning Gain")
    axH.legend(loc="upper left", ncol=2, fontsize=5.0)
    ptag(axH, "H")

    finalize_and_save(fig, "fig4")


# =============================================================================
# FIG 5: Result 5 — Corollary 5 (Cross-Species Connectomes & 39-Session Mouse Brain)
# =============================================================================
def build_fig5() -> None:
    init_rc()
    d_mfl = json.load(open("results_v3/real_macaque_29x29_empirical.json"))
    d_msw = json.load(open("results_v3/real_macaque_slope_sweep.json"))
    d_mrc = json.load(open("results_v3/macaque_reciprocal_breakdown_prediction.json"))
    d_cel = json.load(open("results_v3/celegans_neuron_only_reciprocity.json"))
    d_mus = json.load(open("results_v3/real_living_brain_39sessions_strict.json"))
    d_cor = json.load(open("results_v3/real_cortical_ei_controlled_coupling.json"))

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

    reserve_panel_a(axA, "Connectome & Neuropixels Schematic")

    # B: Macaque 29x29 Empirical FLN Distance Decay
    u_b = np.array(d_mfl["u_bins_matched"])
    axB.semilogy(u_b, d_mfl["real_macaque_fln_norm"], color=C_INK,  lw=1.6, marker="o", ms=3.2, label="Real macaque")
    axB.semilogy(u_b, d_mfl["bio_model_norm"],        color=C_HERO, lw=1.5, ls="--", marker="^", ms=3.4, label="Bio (r=0.97)")
    axB.semilogy(u_b, d_mfl["sil_model_norm"],        color=C_MID,  lw=1.2, ls=":",  marker="s", ms=3.0, label="Silicon ctrl")
    axB.set_title("Macaque 29x29 FLN Decay")
    axB.set_xlabel("Normalized distance"); axB.set_ylabel("Normalized FLN (log)")
    axB.legend(loc="lower left", fontsize=5.1)
    ptag(axB, "B")

    # C: Macaque Wiring-Pressure Slope Sweep (NO dual Y-axis pitfall!)
    lams_s = [0.0, 0.85, 3.0, 8.0, 16.0]
    slp_s  = [d_msw[str(l)]["decay_slope"] for l in lams_s]
    xc = np.arange(len(lams_s))
    axC.axhline(6.986, color=C_DELTA, ls="--", lw=0.85)
    axC.plot(xc, slp_s, color=C_HERO, lw=1.65, marker="o", ms=3.8)
    axC.text(0.1, 7.22, "Real macaque (6.99)", fontsize=5.4, color=C_DELTA, fontweight="bold")
    axC.text(2.05, 5.4, "87.8% match\nat λ=8", ha="center", fontsize=5.3, color=C_HERO, fontweight="bold")
    axC.set_xticks(xc); axC.set_xticklabels([str(l) for l in lams_s])
    axC.set_ylim(0, 8.2); axC.set_title("Wiring-Pressure Sweep")
    axC.set_xlabel("Wiring pressure (λ)"); axC.set_ylabel("Distance-decay slope")
    ptag(axC, "C")

    # D: Macaque Cortical Reciprocity Breakdown vs Distance (`line_confidence_band`)
    bins = d_mrc["bins"]
    dist = np.array(bins["centers_mm"])
    rec, rse = np.array(bins["recip_rate"])*100, np.array(bins["recip_se"])*100
    axD.fill_between(dist, np.clip(rec - rse, 0, 100), np.clip(rec + rse, 0, 100), color=C_HERO, alpha=0.16)
    axD.plot(dist, rec, color=C_HERO, lw=1.65, marker="o", ms=3.5)
    axD.text(28, 86, "91.8% to 48.0%\n5k-perm p=0.0002", ha="center", fontsize=5.4, color=C_HERO, fontweight="bold")
    axD.set_ylim(0, 112); axD.set_title("Macaque Reciprocity Decay")
    axD.set_xlabel("Cortical distance (mm)"); axD.set_ylabel("Reciprocal pairs (%)")
    ptag(axD, "D")

    # E: C. elegans 277-Neuron Reciprocity (`bar_paired_delta`)
    sq25 = d_cel["short_q25_rate"] * 100
    lq75 = d_cel["long_q75_rate"] * 100
    paired_delta(axE, ["C. elegans\n(277 neurons)"], [sq25], [lq75],
                 [f"-{(1 - lq75/sq25)*100:.1f}%"],
                 ylabel="Reciprocity (%)", ylim=(0, 48), base_lbl="Short Q25", meth_lbl="Long Q75")
    axE.text(0.0, 38.0, "Spearman perm p=0.0010", ha="center", fontsize=5.2, color=C_HERO, fontweight="bold")
    axE.set_title("C. elegans Connectome")
    axE.legend(loc="upper center", ncol=2, fontsize=5.0)
    ptag(axE, "E")

    # F: 39-Session / 10-Mouse Zero-Leakage Online Learning (`bar_paired_delta`)
    am = d_mus["test_C_zero_leakage_benchmark"]["animal_utility_means"]
    u_mp = am["P4_Unified_SelfLearn"]
    paired_delta(axF, ["vs. Dale", "vs. BP", "vs. Bio"],
                 [am["P3_Naive_BioMimic_Dale"], am["P1_Pure_Silicon_BP"], am["P2_Pure_Bio_Local"]],
                 [u_mp, u_mp, u_mp],
                 [f"+{u_mp-am['P3_Naive_BioMimic_Dale']:.2f}",
                  f"+{u_mp-am['P1_Pure_Silicon_BP']:.2f}",
                  f"+{u_mp-am['P2_Pure_Bio_Local']:.2f}"],
                 ylabel="Zero-leakage utility", ylim=(-1.38, -0.78),
                 base_lbl="Baseline", meth_lbl="Unified MP3", bottom=-1.38)
    axF.set_title("Living Mouse Online (n=10)")
    axF.legend(loc="upper center", ncol=2, fontsize=5.0)
    ptag(axF, "F")

    # G: Post-Error State-Jump Suppression (`bar_paired_delta`)
    tb = d_mus["test_B_post_error_gating"]
    rew, err = tb["animal_rew_mean"], tb["animal_err_mean"]
    paired_delta(axG, ["10 Mice\n(39 sessions)"], [rew], [err],
                 ["-7.71%"], ylabel=r"State jump $\|\Delta\mathbf{r}\|_2/\sqrt{N}$",
                 ylim=(0.040, 0.068), base_lbl="After reward", meth_lbl="After error", bottom=0.040)
    axG.text(0.0, 0.0608, "p=0.0020 | DiD p=0.013", ha="center", fontsize=5.2, color=C_HERO, fontweight="bold")
    axG.set_title("Post-Error State Brake")
    axG.legend(loc="upper center", ncol=2, fontsize=4.9)
    ptag(axG, "G")

    # H: Covariate-Adjusted 10-ms Cortical Lagged Coupling (SciPilot Mean + 95% CI Bars)
    c_un  = d_cor["unadjusted_10ms_ie_coupling"]
    c_adj = d_cor["adjusted_10ms_ie_coupling"]
    c_lp  = d_cor["matched_lick_present_10ms_coupling"]
    c_la  = d_cor["matched_lick_absent_10ms_coupling"]
    f_it = [("Unadj.",    c_un["mouse_mean"],  (c_un["mouse_ci95"][1]-c_un["mouse_ci95"][0])/2,  C_MID),
            ("Full adj.", c_adj["mouse_mean"], (c_adj["mouse_ci95"][1]-c_adj["mouse_ci95"][0])/2, C_HERO),
            ("Lick+",     c_lp["mouse_mean"],  (c_lp["mouse_ci95"][1]-c_lp["mouse_ci95"][0])/2,  C_GREEN),
            ("Lick-",     c_la["mouse_mean"],  (c_la["mouse_ci95"][1]-c_la["mouse_ci95"][0])/2,  C_AMBER)]
    xh = np.arange(4)
    axH.axhline(0.0, color=C_INK, lw=0.65)
    axH.bar(xh, [i[1] for i in f_it], width=0.52, color=[i[3] for i in f_it], edgecolor=C_INK, lw=0.55,
            yerr=[i[2] for i in f_it], error_kw=dict(ecolor=C_INK, lw=0.85, capsize=2.0), zorder=3)
    axH.text(1.0, 0.088, "Full adj p=0.024\nLick+ p=0.010", ha="center", fontsize=5.3, color=C_HERO, fontweight="bold")
    axH.set_xticks(xh); axH.set_xticklabels([i[0] for i in f_it], fontsize=5.6)
    axH.set_ylim(-0.18, 0.13); axH.set_title("10-ms Cortical Coupling")
    axH.set_xlabel("Control stratum"); axH.set_ylabel("Δ10-ms coupling (95% CI)")
    ptag(axH, "H")

    finalize_and_save(fig, "fig5")


if __name__ == "__main__":
    build_fig3()
    build_fig4()
    build_fig5()
    print("ALL 3 SCIPILOT + PLOT-FROM-DATA FIGURES (fig3.pdf, fig4.pdf, fig5.pdf) GENERATED!")
