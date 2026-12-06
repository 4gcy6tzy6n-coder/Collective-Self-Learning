"""Generate Round-3 Supplementary vector PDF figure (figS19.pdf) from E9-E12 & legacy Fig.4 summary."""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.gridspec import GridSpec
import numpy as np
from scipy import stats


PALETTE = {
    "cobalt": ("#3B5374", "#9BB4D0", "#E3ECF5"),
    "sage": ("#4A755E", "#9ABFA9", "#E6F1EA"),
    "ochre": ("#B28A3E", "#DEC285", "#F8F1DF"),
    "terracotta": ("#A85846", "#D99B8A", "#F7E8E3"),
    "plum": ("#5F5A7B", "#ABA6C4", "#EEEBF5"),
    "slate": ("#525860", "#BAC0C8", "#F1F3F5"),
}

OPS4 = ["local_kernel", "ssm_linear", "fast_weight_ttt", "global_attn"]
OP_COLOR = {
    "local_kernel": "plum",
    "ssm_linear": "sage",
    "fast_weight_ttt": "ochre",
    "global_attn": "cobalt",
    "multiscale_spatial": "terracotta",
}
OP_SHORT = {
    "local_kernel": "Local",
    "ssm_linear": "SSM",
    "fast_weight_ttt": "TTT",
    "global_attn": "Attn",
    "multiscale_spatial": "MultiScale",
}


def setup_science_style() -> None:
    font_dir = "/System/Library/Fonts/Supplemental"
    for fn in ["Times New Roman.ttf", "Times New Roman Bold.ttf", "Times New Roman Italic.ttf", "Times New Roman Bold Italic.ttf"]:
        fp = os.path.join(font_dir, fn)
        if os.path.exists(fp):
            fm.fontManager.addfont(fp)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.titlesize": 8.2,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.0,
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "axes.edgecolor": "#333840",
        "axes.linewidth": 0.65,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def despine(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, linestyle=":", linewidth=0.45, color="#D8DCE2", alpha=0.8)


def tag_panel(ax: plt.Axes, letter: str, x: float = -0.17, y: float = 1.09) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9.8, fontweight="bold", va="top", ha="left", color="#1A1E24")


def _softmax_last(x: np.ndarray) -> np.ndarray:
    z = x - x.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def build_figS19(r3: Dict[str, Any], r2: Dict[str, Any], gpu: Dict[str, Any], out_path: str) -> None:
    fig = plt.figure(figsize=(11.2, 6.45))
    gs = GridSpec(2, 3, figure=fig, left=0.062, right=0.98, top=0.93, bottom=0.09, wspace=0.33, hspace=0.38)

    # Panel A: E9 Non-Local Relaxation Crossover Trajectory (graph_2hop)
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a, "y")
    conds = r3["e9_cross_task_traj"]["conditions"]
    ck_key = "graph_2hop" if "graph_2hop" in conds else list(conds.keys())[0]
    recs = conds[ck_key]["seed_records"]
    t_keys = sorted(recs[0]["trajectory"]["local_kernel"].keys(), key=int)
    t_vals = [int(k) for k in t_keys]
    for op in OPS4:
        ck = OP_COLOR[op]
        edge, fill, _ = PALETTE[ck]
        mat = np.array([[r["trajectory"][op][tk]["loss"] for tk in t_keys] for r in recs], dtype=float)
        mu = mat.mean(axis=0)
        sd = mat.std(axis=0, ddof=1) if len(recs) > 1 else np.zeros_like(mu)
        ax_a.plot(t_vals, mu, "-o", color=edge, mfc=fill, ms=3.8, lw=1.3, label=OP_SHORT[op])
        if len(recs) > 1:
            ax_a.fill_between(t_vals, mu - sd, mu + sd, color=fill, alpha=0.22)
    ax_a.axvline(60, color="#64748B", ls=":", lw=0.9)
    ax_a.set_xlabel(f"Training step ({ck_key})")
    ax_a.set_ylabel(r"Normalized loss $\tilde{\mathcal{L}}_k(t)$")
    ax_a.legend(loc="upper left", ncol=2, fontsize=5.6)
    tag_panel(ax_a, "A")

    # Panel B: E10 Equal-Space & Equal-Budget NAS Regret Across 2L/3L/4L
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b, "y")
    e10_sp = r3["e10_nas_ablations"]["spaces"]
    spaces = ["2L_space16", "3L_space64", "4L_space256"]
    sp_lbls = ["2L (16)", "3L (64)", "4L (256)"]
    m_b = [
        ("FairNAS_Full_960", "Full (960)", "slate"),
        ("Random2_FairNAS_480", "Random-2 (480)", "ochre"),
        ("LossTop2_FairNAS_480", "Loss-Top2 (480)", "plum"),
        ("ParetoAll_FairNAS_480", "Pareto-All (480)", "terracotta"),
        ("TheoryFairNAS_480", "TheoryFair (480)", "cobalt"),
        ("TheoryFairNAS_240", "TheoryFair (240)", "sage"),
    ]
    xb = np.arange(len(spaces))
    wb = 0.13
    max_reg_b = 0.0
    for mi, (mk, mlbl, ck) in enumerate(m_b):
        vals = [e10_sp[sp]["methods"][mk]["mean_regret"] for sp in spaces]
        max_reg_b = max(max_reg_b, max(vals))
        pos = xb + (mi - 2.5) * wb
        ax_b.bar(pos, vals, width=wb, color=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=0.7, label=mlbl)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(sp_lbls)
    ax_b.set_ylim(0, max(max_reg_b * 1.35, 0.05))
    ax_b.set_ylabel(r"Standalone regret $\Delta\mathcal{F}$")
    ax_b.legend(loc="upper right", ncol=2, fontsize=5.2, columnspacing=0.6)
    tag_panel(ax_b, "B")

    # Panel C: E11 Expanded 6-Op Bank on 32x32 PDE: Energy vs 20-Step MSE Pareto Frontier
    ax_c = fig.add_subplot(gs[0, 2])
    despine(ax_c, "both")
    e11 = r3["e11_expanded_bank"]
    mods_c = [
        ("MetaPhase_Expanded_d96", "MP-Exp d96", "cobalt", "D"),
        ("MetaPhase_Expanded_d128", "MP-Exp d128", "sage", "o"),
        ("UNet2D", "UNet2D", "plum", "s"),
        ("FNO2D", "FNO2D", "ochre", "^"),
    ]
    all_e, all_m = [], []
    for mk, mlbl, ck, mrk in mods_c:
        md = e11["models"][mk]
        ev = max(float(md["energy_tot_mj_mean"]), 1.0)
        mv = max(float(md.get("id_mse_20_mean") or md["id_mse_10_mean"]), 1e-6)
        all_e.append(ev); all_m.append(mv)
        sz = 42 + 0.08 * (md["params"] / 1e3)
        ax_c.scatter([ev], [mv], s=sz, marker=mrk, color=PALETTE[ck][1], edgecolor=PALETTE[ck][0], lw=1.0, zorder=4)
        ax_c.annotate(mlbl, (ev, mv), xytext=(4, 4), textcoords="offset points", fontsize=5.8, color=PALETTE[ck][0])
    # Overlay prior R2-5 MetaPhase_d128 without MultiScaleSpatialOp for direct comparison if present
    r25 = r2.get("r2_5_pde_pareto", {}).get("models", {})
    if "MetaPhase_d128" in r25:
        ev0 = max(float(r25["MetaPhase_d128"]["energy_tot_mj_mean"]), 1.0)
        mv0 = max(float(r25["MetaPhase_d128"]["id_mse_20_mean"]), 1e-6)
        all_e.append(ev0); all_m.append(mv0)
        ax_c.scatter([ev0], [mv0], s=60, marker="x", color=PALETTE["terracotta"][0], lw=1.4, zorder=3)
        ax_c.annotate("Prior 5-op d128", (ev0, mv0), xytext=(-6, 6), textcoords="offset points", ha="right", fontsize=5.5, color=PALETTE["terracotta"][0])
        ev1 = max(float(e11["models"]["MetaPhase_Expanded_d128"]["energy_tot_mj_mean"]), 1.0)
        mv1 = max(float(e11["models"]["MetaPhase_Expanded_d128"]["id_mse_20_mean"]), 1e-6)
        ax_c.annotate("", xy=(ev1, mv1), xytext=(ev0, mv0), arrowprops=dict(arrowstyle="->", color=PALETTE["sage"][0], lw=1.1, ls="--"))
    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xlim(max(0.5, min(all_e) * 0.4), max(all_e) * 3.0)
    ax_c.set_ylim(min(all_m) * 0.45, max(all_m) * 2.5)
    ax_c.set_xlabel("RTX 4080 SUPER energy (mJ/step)")
    ax_c.set_ylabel("32x32 PDE 20-step MSE")
    tag_panel(ax_c, "C")

    # Panel D: E11 Operator Selection Rate (32x32 PDE vs MQAR N=48 Selectivity Control)
    ax_d = fig.add_subplot(gs[1, 0])
    despine(ax_d, "y")
    ops5 = ["local_kernel", "ssm_linear", "fast_weight_ttt", "global_attn", "multiscale_spatial"]
    # Count compiled frequencies across MetaPhase_Expanded d96+d128 on PDE vs MQAR control
    pde_layers: List[str] = []
    for mk in ("MetaPhase_Expanded_d96", "MetaPhase_Expanded_d128"):
        for run_ops in e11["models"][mk]["compiled_ops"]:
            if run_ops:
                pde_layers.extend(run_ops)
    mqar_layers: List[str] = []
    for sr in e11.get("mqar_selectivity_control", {}).get("seed_runs", []):
        mqar_layers.extend(sr.get("winners", []))
    xd = np.arange(len(ops5))
    wd = 0.34
    pde_pct = [100.0 * sum(1 for x in pde_layers if x == o) / max(len(pde_layers), 1) for o in ops5]
    mqar_pct = [100.0 * sum(1 for x in mqar_layers if x == o) / max(len(mqar_layers), 1) for o in ops5]
    ax_d.bar(xd - wd / 2, pde_pct, width=wd, color=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], lw=0.8, label="32x32 PDE (Spatial)")
    ax_d.bar(xd + wd / 2, mqar_pct, width=wd, color=PALETTE["ochre"][1], edgecolor=PALETTE["ochre"][0], lw=0.8, label="MQAR N=48 (Recall)")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([OP_SHORT[o] for o in ops5], fontsize=6.3)
    ax_d.set_ylim(0, 112)
    ax_d.set_ylabel("Selected layer share (%)")
    ax_d.legend(loc="upper left", fontsize=5.8)
    tag_panel(ax_d, "D")

    # Panel E: E12 Fresh-Seed [777,888,999] Replication vs Original [42,101,202]
    ax_e = fig.add_subplot(gs[1, 1])
    despine(ax_e, "y")
    e12r = r3["e12_fresh_r22"]
    e12n = r3["e12_fresh_nas"]["e10_fresh_replication"]["spaces"]
    r22_orig = r2["r2_2_length"]["ood_evaluation"]["64"]["192"]
    metrics_lbl = ["R2-2 Match\n(%)", "R2-2 Cell r\n(x100)", "4L Full\nRegret x100", "4L Theory\nRegret x100"]
    orig_vals = [
        100.0 * r22_orig["pred_vs_gt_acc"],
        100.0 * r22_orig["alignment_stats"]["mean_within_cell_spearman_r"],
        100.0 * e10_sp["4L_space256"]["methods"]["FairNAS_Full_960"]["mean_regret"],
        100.0 * e10_sp["4L_space256"]["methods"]["TheoryFairNAS_480"]["mean_regret"],
    ]
    fresh_vals = [
        100.0 * e12r.get("fresh_acc", 0.0),
        100.0 * max(0.0, e12r.get("alignment_stats", {}).get("mean_within_cell_spearman_r", 0.0)),
        100.0 * e12n["4L_space256"]["methods"]["FairNAS_Full_960"]["mean_regret"],
        100.0 * e12n["4L_space256"]["methods"]["TheoryFairNAS_480"]["mean_regret"],
    ]
    xe = np.arange(len(metrics_lbl))
    we = 0.34
    ax_e.bar(xe - we / 2, orig_vals, width=we, color=PALETTE["cobalt"][1], edgecolor=PALETTE["cobalt"][0], lw=0.8, label="Orig [42,101,202]")
    ax_e.bar(xe + we / 2, fresh_vals, width=we, color=PALETTE["sage"][1], edgecolor=PALETTE["sage"][0], lw=0.8, label="Fresh [777,888,999]")
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels(metrics_lbl, fontsize=6.0)
    ax_e.set_ylim(0, 122)
    ax_e.set_ylabel("Scaled metric (%)")
    ax_e.legend(loc="upper right", fontsize=5.6)
    tag_panel(ax_e, "E")

    # Panel F: Archived Fig. 4A/4H Summary (Equilibrium Compute & Margin vs lambda)
    ax_f = fig.add_subplot(gs[1, 2])
    despine(ax_f, "y")
    pd = gpu["phase_diagram_gpu"]
    ops4_f = pd["ops4"]
    lambdas = pd["lambdas"]
    costs_vec = np.array([pd["costs4"][op] for op in ops4_f], dtype=float)
    lg_d = np.array(pd["logits_centered_discrete"]).reshape(5, 6, 4)
    lg_c = np.array(pd["logits_centered_coupled"]).reshape(5, 6, 4)
    tgrid = pd["theory_grid"]
    p_d = _softmax_last(lg_d)
    p_c = _softmax_last(lg_c)
    C_d = (p_d * costs_vec).sum(axis=-1)
    C_c = (p_c * costs_vec).sum(axis=-1)
    C_th = np.array([[costs_vec[ops4_f.index(tgrid[i][j])] for j in range(6)] for i in range(5)], dtype=float)
    mu_th = C_th.mean(axis=0)
    mu_cd, se_cd = C_d.mean(axis=0), C_d.std(axis=0, ddof=1) / np.sqrt(5.0)
    mu_cc, se_cc = C_c.mean(axis=0), C_c.std(axis=0, ddof=1) / np.sqrt(5.0)
    ax_f.plot(lambdas, mu_th, ":D", ms=3.5, color="#1A1E24", lw=1.3, label="Law 2 Theory")
    ax_f.plot(lambdas, mu_cd, "-o", ms=4.0, color=PALETTE["cobalt"][0], lw=1.3, label="Decoupled Eq.")
    ax_f.fill_between(lambdas, mu_cd - se_cd, mu_cd + se_cd, color=PALETTE["cobalt"][1], alpha=0.25)
    ax_f.plot(lambdas, mu_cc, "--s", ms=3.8, color=PALETTE["terracotta"][0], lw=1.1, label="Coupled Glass")
    ax_f.fill_between(lambdas, mu_cc - se_cc, mu_cc + se_cc, color=PALETTE["terracotta"][1], alpha=0.20)
    ax_f.set_xticks([0, 0.6, 1.2, 2.0, 3.2])
    ax_f.set_xlabel(r"Metabolic price $\lambda$")
    ax_f.set_ylabel(r"Mean compute $\langle C \rangle$")
    ax_f.set_ylim(0.12, 0.90)
    ax_f.legend(loc="upper right", fontsize=5.6)
    tag_panel(ax_f, "F")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, format="pdf", dpi=300)
    plt.close(fig)


def main() -> None:
    setup_science_style()
    r3_path = sys.argv[1] if len(sys.argv) > 1 else "results_gpu/science_r3_results.json"
    out_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.environ.get("METAPHASE_FIG_DIR", "figures"), "figS19.pdf")
    r3 = json.load(open(r3_path, "r", encoding="utf-8"))
    r2 = json.load(open("results_gpu/science_r2_results.json", "r", encoding="utf-8"))
    gpu = json.load(open("results_gpu/gpu_results.json", "r", encoding="utf-8"))
    build_figS19(r3, r2, gpu, out_path)
    print(f"Generated {out_path} from {r3_path}")


if __name__ == "__main__":
    main()
