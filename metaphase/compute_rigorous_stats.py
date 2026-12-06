"""Rigorous non-i.i.d. statistical tests for MetaPhase 5x6 phase diagrams.

Computes:
1. Within-cell block-permutation tests (B = 100,000 permutations, seed=42)
   preserving the 30 (rho, lambda) cell structure and softmax sum-to-zero dependence.
2. Mean within-cell Spearman rank correlation across the 30 conditions.
3. Exact binomial test against random baseline (p0 = 0.25) over M = 30 cells.
4. Exact paired two-sided McNemar test comparing Decoupled vs Coupled winners
   across the 30 matched (rho, lambda) conditions.
"""

from __future__ import annotations

import json
import os
import numpy as np
from scipy import stats


def rank_within_cells(mat: np.ndarray) -> np.ndarray:
    """Average-tie rank along axis=1 for shape (30, 4)."""
    out = np.zeros_like(mat, dtype=np.float64)
    for i in range(mat.shape[0]):
        out[i] = stats.rankdata(mat[i], method="average")
    return out


def analyze_platform(
    name: str,
    x_flat: np.ndarray,
    y_dec_flat: np.ndarray,
    y_coup_flat: np.ndarray,
    th_grid: list,
    dec_grid: list,
    coup_grid: list,
    n_perm: int = 100_000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    n_cells = 30
    k_ops = 4
    x_mat = x_flat.reshape(n_cells, k_ops)
    y_dec = y_dec_flat.reshape(n_cells, k_ops)
    y_coup = y_coup_flat.reshape(n_cells, k_ops)

    # Pooled descriptive correlations (as reported previously for effect size)
    sr_dec = stats.spearmanr(x_flat, y_dec_flat)
    pr_dec = stats.pearsonr(x_flat, y_dec_flat)
    sr_coup = stats.spearmanr(x_flat, y_coup_flat)
    pr_coup = stats.pearsonr(x_flat, y_coup_flat)

    # Mean within-cell Spearman r across 30 independent cells
    cell_r_dec = []
    cell_r_coup = []
    for i in range(n_cells):
        r_d = stats.spearmanr(x_mat[i], y_dec[i]).statistic
        r_c = stats.spearmanr(x_mat[i], y_coup[i]).statistic
        cell_r_dec.append(0.0 if np.isnan(r_d) else float(r_d))
        cell_r_coup.append(0.0 if np.isnan(r_c) else float(r_c))
    mean_cell_r_dec = float(np.mean(cell_r_dec))
    mean_cell_r_coup = float(np.mean(cell_r_coup))

    # Precompute global ranks for fast exact vectorized Spearman on block-permuted pooled vectors
    rx_pool = stats.rankdata(x_flat, method="average")
    ry_dec_pool_mat = stats.rankdata(y_dec_flat, method="average").reshape(n_cells, k_ops)
    ry_coup_pool_mat = stats.rankdata(y_coup_flat, method="average").reshape(n_cells, k_ops)
    rx_pool_c = rx_pool - rx_pool.mean()
    rx_pool_norm = np.linalg.norm(rx_pool_c)

    # Also precompute within-cell ranks for mean-cell-Spearman permutation test
    rx_cell = rank_within_cells(x_mat) - 2.5
    ry_dec_cell = rank_within_cells(y_dec) - 2.5
    ry_coup_cell = rank_within_cells(y_coup) - 2.5
    # Denominators per cell for exact Pearson of cell ranks
    denom_dec = np.linalg.norm(rx_cell, axis=1) * np.linalg.norm(ry_dec_cell, axis=1)
    denom_dec = np.where(denom_dec == 0, 1.0, denom_dec)
    denom_coup = np.linalg.norm(rx_cell, axis=1) * np.linalg.norm(ry_coup_cell, axis=1)
    denom_coup = np.where(denom_coup == 0, 1.0, denom_coup)

    # Generate all 24 permutations of 4 ops
    import itertools
    all_perms = np.array(list(itertools.permutations(range(k_ops))), dtype=np.int64)  # (24, 4)

    batch_size = 5000
    ge_pool_dec = 0
    ge_abs_pool_dec = 0
    ge_cell_dec = 0
    ge_pool_coup = 0
    ge_abs_pool_coup = 0
    ge_cell_coup = 0

    obs_pool_dec = float(sr_dec.statistic)
    obs_pool_coup = float(sr_coup.statistic)

    ry_dec_pool_c = ry_dec_pool_mat - ry_dec_pool_mat.mean()
    ry_dec_pool_norm = np.linalg.norm(ry_dec_pool_c)
    ry_coup_pool_c = ry_coup_pool_mat - ry_coup_pool_mat.mean()
    ry_coup_pool_norm = np.linalg.norm(ry_coup_pool_c)

    for start in range(0, n_perm, batch_size):
        bs = min(batch_size, n_perm - start)
        p_idx = rng.integers(0, 24, size=(bs, n_cells))
        perms = all_perms[p_idx]  # (bs, 30, 4)

        # Gather permuted y within each cell
        cell_arange = np.arange(n_cells)[None, :, None]
        y_dec_p_pool = ry_dec_pool_c[cell_arange, perms].reshape(bs, -1)
        y_coup_p_pool = ry_coup_pool_c[cell_arange, perms].reshape(bs, -1)

        r_p_dec = (y_dec_p_pool @ rx_pool_c) / (ry_dec_pool_norm * rx_pool_norm)
        r_p_coup = (y_coup_p_pool @ rx_pool_c) / (ry_coup_pool_norm * rx_pool_norm)

        ge_pool_dec += int(np.sum(r_p_dec >= obs_pool_dec - 1e-12))
        ge_abs_pool_dec += int(np.sum(np.abs(r_p_dec) >= abs(obs_pool_dec) - 1e-12))
        ge_pool_coup += int(np.sum(r_p_coup >= obs_pool_coup - 1e-12))
        ge_abs_pool_coup += int(np.sum(np.abs(r_p_coup) >= abs(obs_pool_coup) - 1e-12))

        # Within-cell mean Spearman under permutation
        yd_c = ry_dec_cell[cell_arange, perms]  # (bs, 30, 4)
        yc_c = ry_coup_cell[cell_arange, perms]
        mc_dec = np.mean(np.sum(yd_c * rx_cell[None, :, :], axis=2) / denom_dec[None, :], axis=1)
        mc_coup = np.mean(np.sum(yc_c * rx_cell[None, :, :], axis=2) / denom_coup[None, :], axis=1)
        ge_cell_dec += int(np.sum(mc_dec >= mean_cell_r_dec - 1e-12))
        ge_cell_coup += int(np.sum(mc_coup >= mean_cell_r_coup - 1e-12))

    # Exact grid accuracy tests (M = 30)
    th_flat = [x for row in th_grid for x in row]
    dec_flat = [x for row in dec_grid for x in row]
    coup_flat = [x for row in coup_grid for x in row]
    d_ok = np.array([d == t for d, t in zip(dec_flat, th_flat)], dtype=bool)
    c_ok = np.array([c == t for c, t in zip(coup_flat, th_flat)], dtype=bool)

    n_d = int(d_ok.sum())
    n_c = int(c_ok.sum())
    binom_d = float(stats.binomtest(n_d, n_cells, p=0.25, alternative="greater").pvalue)
    binom_c = float(stats.binomtest(n_c, n_cells, p=0.25, alternative="greater").pvalue)

    both_ok = int(np.sum(d_ok & c_ok))
    d_only = int(np.sum(d_ok & (~c_ok)))
    c_only = int(np.sum((~d_ok) & c_ok))
    neither = int(np.sum((~d_ok) & (~c_ok)))
    n_disc = d_only + c_only
    mcnemar_exact_p = float(stats.binomtest(d_only, n_disc, p=0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0

    # Also within-cell Wilcoxon signed-rank on exact matched-rank score
    return {
        "platform": name,
        "n_cells": n_cells,
        "n_measurements": n_cells * k_ops,
        "n_permutations": n_perm,
        "decoupled": {
            "pooled_spearman_r": obs_pool_dec,
            "pooled_pearson_r": float(pr_dec.statistic),
            "mean_within_cell_spearman_r": mean_cell_r_dec,
            "block_perm_p_pooled_onesided": float((ge_pool_dec + 1) / (n_perm + 1)),
            "block_perm_p_pooled_twosided": float((ge_abs_pool_dec + 1) / (n_perm + 1)),
            "block_perm_p_cellmean_onesided": float((ge_cell_dec + 1) / (n_perm + 1)),
            "exceedances_pooled_onesided": ge_pool_dec,
            "exceedances_cellmean_onesided": ge_cell_dec,
            "grid_matches": n_d,
            "grid_acc": n_d / n_cells,
            "binom_vs_chance_p": binom_d,
        },
        "coupled": {
            "pooled_spearman_r": obs_pool_coup,
            "pooled_pearson_r": float(pr_coup.statistic),
            "mean_within_cell_spearman_r": mean_cell_r_coup,
            "block_perm_p_pooled_onesided": float((ge_pool_coup + 1) / (n_perm + 1)),
            "block_perm_p_pooled_twosided": float((ge_abs_pool_coup + 1) / (n_perm + 1)),
            "block_perm_p_cellmean_onesided": float((ge_cell_coup + 1) / (n_perm + 1)),
            "exceedances_pooled_onesided": ge_pool_coup,
            "exceedances_cellmean_onesided": ge_cell_coup,
            "grid_matches": n_c,
            "grid_acc": n_c / n_cells,
            "binom_vs_chance_p": binom_c,
        },
        "mcnemar_paired_30cells": {
            "both_correct": both_ok,
            "decoupled_only": d_only,
            "coupled_only": c_only,
            "neither": neither,
            "exact_twosided_p": mcnemar_exact_p,
        },
    }


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "results_gpu/gpu_results.json")) as f:
        gpu = json.load(f)["phase_diagram_gpu"]
    with open(os.path.join(root, "results_metaphase/suite_results.json")) as f:
        suite = json.load(f)

    res_gpu = analyze_platform(
        "RTX_4090_GPU",
        np.array(gpu["nfe_centered"], dtype=np.float64),
        np.array(gpu["logits_centered_discrete"], dtype=np.float64),
        np.array(gpu["logits_centered_coupled"], dtype=np.float64),
        gpu["theory_grid"],
        gpu["discrete_grid"],
        gpu["coupled_grid"],
    )

    mps_d = suite["benchmark_7_phase_diagram"]
    mps_c = suite["benchmark_7_phase_diagram_coupled"]
    res_mps = analyze_platform(
        "Apple_Silicon_MPS",
        np.array(mps_d["neg_free_energies_flat"], dtype=np.float64),
        np.array(mps_d["emp_probs_flat"], dtype=np.float64),
        np.array(mps_c["emp_probs_flat"], dtype=np.float64),
        mps_d["theory_grid"],
        mps_d["empirical_grid"],
        mps_c["empirical_grid"],
    )

    out = {"gpu": res_gpu, "mps": res_mps}
    out_path = os.path.join(root, "results_gpu/phase_stats_rigorous.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
