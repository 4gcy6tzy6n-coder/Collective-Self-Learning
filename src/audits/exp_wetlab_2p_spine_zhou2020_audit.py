#!/usr/bin/env python3
"""
Wet-Lab Causal Audit 2: In Vivo Two-Photon Dendritic Spine Formation & Selective Pruning
Dataset: Zhou et al. (Nature Communications 2020, doi:10.1038/s41467-020-18592-5), Source Data Excel.
Computes exact animal-level statistics for:
  1. Paired Learning vs Unpaired Control (Fig 3b,c): exploratory formation & selective pruning surge
     while bounding net spine capacity (Exploratory-Consolidation Law, Theorem 8).
  2. Sensory Plasticity (Monocular Deprivation MD) vs Control (Fig 1b,c): selective spine pruning surge.
  3. Causal Consolidation Blockade (Sleep Deprivation SD vs Sleep, Fig 3f): selective pruning collapses.
"""
import os, json
import openpyxl
import numpy as np
from scipy import stats

XLSX = "/Users/yyl/Desktop/workshop/selflearning/data/real_bio/zhou2020_2p_spine/41467_2020_18592_MOESM11_ESM.xlsx"
OUT = "/Users/yyl/Desktop/workshop/selflearning/results_v3/wetlab_causal/exp_wetlab_2p_spine_zhou2020.json"


def parse_block(ws, start_row, n_mice):
    """Extracts per-mouse (spines_0h, spines_4h, elim_4h, form_4h) from Zhou 2020 Source Data."""
    rows = []
    for r in range(start_row, start_row + n_mice):
        vals = [ws.cell(r, c).value for c in range(2, 9)]
        # vals = [mouse_id, n_dend, s0, s4, elim4, form4, ...]
        if vals[2] is None or vals[4] == '-' or vals[5] == '-' or vals[4] is None or vals[5] is None:
            continue
        s0 = float(vals[2])
        s4 = float(vals[3])
        e4 = float(vals[4])
        f4 = float(vals[5])
        rows.append({
            "mouse": str(vals[0]),
            "n_dendrites": int(vals[1]),
            "s0": s0, "s4": s4, "elim4": e4, "form4": f4,
            "elim_pct": 100.0 * e4 / s0,
            "form_pct": 100.0 * f4 / s0,
            "turnover_pct": 100.0 * (e4 + f4) / s0,
            "net_change_pct": 100.0 * (s4 - s0) / s0,
        })
    return rows


def compare_groups(g_a, g_b, metric):
    a = np.array([x[metric] for x in g_a])
    b = np.array([x[metric] for x in g_b])
    t_stat, p_t = stats.ttest_ind(a, b, equal_var=False)
    u_stat, p_u = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "n_a": len(a), "n_b": len(b),
        "mean_a": round(float(a.mean()), 3), "se_a": round(float(a.std(ddof=1)/np.sqrt(len(a))), 3),
        "mean_b": round(float(b.mean()), 3), "se_b": round(float(b.std(ddof=1)/np.sqrt(len(b))), 3),
        "ratio_a_over_b": round(float(a.mean() / (b.mean() + 1e-12)), 2),
        "p_welch_t": float(p_t),
        "p_mannwhitney": float(p_u),
    }


def main():
    wb = openpyxl.load_workbook(XLSX, data_only=True)

    # Figure 3: Paired Conditioning (Learning) vs Unpaired Control (0h -> 4h)
    ws3 = wb["Figure 3"]
    unpaired = parse_block(ws3, 2, 9)   # R01..R09 -> Excel rows 2..10
    paired = parse_block(ws3, 14, 9)    # R13..R21 -> Excel rows 14..22
    sleep_3f = parse_block(ws3, 27, 5)  # R26..R30 -> Excel rows 27..31
    sd_3f = parse_block(ws3, 35, 5)     # R34..R38 -> Excel rows 35..39

    # Figure 1: Monocular Deprivation (Sensory Remodeling) vs Control (0h -> 4h)
    ws1 = wb["Figure 1"]
    ctrl_1 = parse_block(ws1, 2, 8)     # Excel rows 2..9 (note mouse #003 has '-' at 4h, auto-skipped -> n=7)
    md_1 = parse_block(ws1, 14, 8)      # Excel rows 14..21 (n=8)

    res = {
        "dataset": "Zhou et al. (Nature Communications 2020, doi:10.1038/s41467-020-18592-5), Source Data",
        "paired_learning_vs_unpaired_4h": {
            "total_spines_paired": int(sum(x["s0"] for x in paired)),
            "total_spines_unpaired": int(sum(x["s0"] for x in unpaired)),
            "formation_pct": compare_groups(paired, unpaired, "form_pct"),
            "elimination_pruning_pct": compare_groups(paired, unpaired, "elim_pct"),
            "total_turnover_pct": compare_groups(paired, unpaired, "turnover_pct"),
            "net_capacity_change_pct": compare_groups(paired, unpaired, "net_change_pct"),
        },
        "sleep_consolidation_vs_sleep_deprivation_4h": {
            "total_spines_sleep": int(sum(x["s0"] for x in sleep_3f)),
            "total_spines_sd": int(sum(x["s0"] for x in sd_3f)),
            "elimination_pruning_pct": compare_groups(sleep_3f, sd_3f, "elim_pct"),
            "formation_pct": compare_groups(sleep_3f, sd_3f, "form_pct"),
            "net_capacity_change_pct": compare_groups(sleep_3f, sd_3f, "net_change_pct"),
        },
        "sensory_md_vs_control_4h": {
            "total_spines_md": int(sum(x["s0"] for x in md_1)),
            "total_spines_ctrl": int(sum(x["s0"] for x in ctrl_1)),
            "elimination_pruning_pct": compare_groups(md_1, ctrl_1, "elim_pct"),
            "formation_pct": compare_groups(md_1, ctrl_1, "form_pct"),
            "net_capacity_change_pct": compare_groups(md_1, ctrl_1, "net_change_pct"),
        },
    }
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
