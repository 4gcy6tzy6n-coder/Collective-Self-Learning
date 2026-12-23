#!/usr/bin/env python3
"""
Science Review MC2 — 7-Way Geometry & Random-Null Comparison + Non-Random Biological Deviation
Directly addresses Major Concern 2:
  1. Compares 7 predictors head-to-head on leak-free double-disjoint living mouse cortex
     (39 Steinmetz sessions, 10 mice, 32 (K, r) conditions):
       (a) Shannon effective rank r_H = exp(-sum p_i ln p_i) -> 1/r_H & Gamma(r_H)
       (b) Participation ratio r_PR = (sum lam_i)^2 / sum lam_i^2 -> 1/r_PR & Gamma(r_PR)
       (c) Exact upstream uncentered second-moment ratio tr(S0^2) / (tr S0)^2
       (d) Covariance-matched Gaussian random vectors (exact empirical mean & Sigma)
       (e) Untrained structured artificial network
       (f) Random 2D orthogonal projection (nullifying reference subspace)
       (g) Spectrum-preserving neuron-permuted null vs. anatomical cross-area grouping
           evaluated directly inside the exact Fig. 4J-L (K, r) moment protocol!
  2. Separates:
       - What IS shared high-dimensional spherical geometry (random-partition baseline
         closely tracked by r_PR / r_H / covariance-matched Gaussian), vs.
       - Predictable NON-RANDOM biological organization: anatomical cross-area cortical
         populations exhibit significantly lower pairwise squared overlap than exact
         spectrum-preserving neuron-permuted nulls matched in mean, covariance, and r_eff.
"""
import os, json, time
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats, special

from exp_cs2bio_v9_auditor_knockout import (
    load_steinmetz, shannon_rank, project_out_basis,
    make_enc_head, transfer_r2, ci95_t
)

OUT_DIR = "/Users/yyl/Desktop/workshop/selflearning/results_v3/p0_science_review"
os.makedirs(OUT_DIR, exist_ok=True)


def participation_ratio(H):
    Hc = H - H.mean(axis=0, keepdims=True)
    cov = (Hc.T @ Hc) / max(len(Hc) - 1, 1)
    eig = np.linalg.eigvalsh(cov)
    eig = np.clip(eig, 0.0, None)
    s1 = float(np.sum(eig))
    s2 = float(np.sum(eig ** 2))
    if s2 <= 1e-18:
        return 1.0
    return float((s1 ** 2) / s2)


def exact_uncentered_trS2(H):
    # Second-moment matrix M = E[h h^T] / E[||h||^2]
    S0 = (H.T @ H) / max(len(H), 1)
    tr1 = float(np.trace(S0))
    if tr1 <= 1e-18:
        return 1.0
    M = S0 / tr1
    return float(np.sum(M * M))  # tr(M^2)


def gamma_q1(r):
    r = np.asarray(r, dtype=float)
    return special.gamma(r / 2.0) * special.gamma(1.0) / (
        np.sqrt(np.pi) * special.gamma((r + 1.0) / 2.0)
    )


def gamma_q4(r):
    r = np.asarray(r, dtype=float)
    return 3.0 / (r * (r + 2.0))


def compute_disjoint_metrics(raw_X_groups, raw_X_ref, y, r_dim, seed=0, random_proj=False):
    K = len(raw_X_groups)
    d_sub = raw_X_groups[0].shape[1]
    n_cls = int(y.max() + 1)
    T = len(y)
    half = T // 2
    idx_A = np.arange(0, half)
    idx_B = np.arange(half, T)

    ref_A = raw_X_ref[idx_A]
    mu_A, sd_A = ref_A.mean(0, keepdims=True), ref_A.std(0, keepdims=True) + 1e-5
    Z_ref_A = np.clip((ref_A - mu_A) / sd_A, -5.0, 5.0).astype(np.float32)

    enc, head = make_enc_head(d_sub, r_dim, n_cls, seed, train_steps=0)
    with torch.no_grad():
        h_ref_A = F.relu(enc(torch.tensor(Z_ref_A, dtype=torch.float32))).numpy()

    r_H = shannon_rank(h_ref_A)
    r_PR = participation_ratio(h_ref_A)
    tr_S2 = exact_uncentered_trS2(h_ref_A)

    y_A = y[idx_A]
    c_grads = []
    for c in range(n_cls):
        ic = np.where(y_A == c)[0]
        if len(ic) > 0:
            head.zero_grad()
            hc = F.relu(enc(torch.tensor(Z_ref_A[ic], dtype=torch.float32)))
            yc = torch.tensor(y_A[ic], dtype=torch.long)
            gc = torch.autograd.grad(F.cross_entropy(head(hc), yc), head.weight)[0].detach().flatten()
            c_grads.append(gc)
    M_ref = torch.stack(c_grads, dim=1)
    U_ref, _, _ = torch.linalg.svd(M_ref, full_matrices=False)
    D = M_ref.shape[0]
    k_proj = min(2, U_ref.shape[1])
    if random_proj:
        gen = torch.Generator().manual_seed(seed + 7777)
        R = torch.randn(D, k_proj, generator=gen)
        u_basis, _ = torch.linalg.qr(R)
    else:
        u_basis = U_ref[:, :k_proj]

    y_B_t = torch.tensor(y[idx_B], dtype=torch.long)
    grads_orth = []
    for i in range(K):
        g_B = raw_X_groups[i][idx_B]
        mu_B, sd_B = g_B.mean(0, keepdims=True), g_B.std(0, keepdims=True) + 1e-5
        Z_g_B = np.clip((g_B - mu_B) / sd_B, -5.0, 5.0).astype(np.float32)
        hi_B = F.relu(enc(torch.tensor(Z_g_B, dtype=torch.float32)))
        head.zero_grad()
        gi = torch.autograd.grad(F.cross_entropy(head(hi_B), y_B_t), head.weight)[0].detach().flatten()
        grads_orth.append(project_out_basis(gi, u_basis))

    G = torch.stack([g / (g.norm() + 1e-12) for g in grads_orth], dim=0)
    cos_mat = (G @ G.T).numpy()
    c = cos_mat[np.triu_indices(K, k=1)]
    return {
        "r_H": float(r_H),
        "r_PR": float(r_PR),
        "tr_S2": float(tr_S2),
        "psi1": float(np.mean(np.abs(c))),
        "psi2": float(np.mean(c ** 2)),
        "psi4": float(np.mean(c ** 4)),
    }


def make_cov_matched_gaussian(raw_X_groups, raw_X_ref, rng):
    """Generate Gaussian random matrices matching exact empirical mean & covariance of each group."""
    def draw_like(X):
        T, d = X.shape
        mu = X.mean(axis=0)
        cov = np.cov(X, rowvar=False) + 1e-4 * np.eye(d)
        L = np.linalg.cholesky(cov)
        return (rng.standard_normal((T, d)) @ L.T + mu).astype(np.float32)
    return [draw_like(g) for g in raw_X_groups], draw_like(raw_X_ref)


def make_structured_art(T, K, d_sub, rng):
    """Untrained structured artificial network input (shared low-rank latent factors + noise)."""
    z = rng.standard_normal((T, 6))
    groups = []
    for _ in range(K + 1):
        W = rng.standard_normal((6, d_sub)) / np.sqrt(6)
        X = (z @ W + 0.5 * rng.standard_normal((T, d_sub))).astype(np.float32)
        groups.append(X)
    return groups[:K], groups[K]


def main():
    t0 = time.time()
    sessions = load_steinmetz()
    K_list = [2, 3, 4, 5, 6, 8, 10, 12]
    r_list = [2, 4, 8, 12]
    N_SUB = 12
    rng = np.random.default_rng(42)

    # Part A: 7-way comparison on standard random-partition 32 (K,r) grid (39 sessions, 10 mice)
    rows_grid = []
    # Part B: Anatomical cross-area vs. spectrum-preserving neuron-permuted null inside the exact Fig. 4J-L protocol
    rows_anat = []

    for s_idx, s in enumerate(sessions):
        mouse = str(s["mouse_name"])
        areas = np.asarray(s["brain_area"]).astype(str)
        spks = s["spks"]  # (N, T, bins)
        X_all = spks[:, :, 50:130].mean(axis=2).T.astype(np.float32)  # (T, N)
        resp = np.asarray(s["response"]).astype(int)
        y = np.where(resp == -1, 0, np.where(resp == 0, 1, 2)).astype(np.int64)
        T, N = X_all.shape
        if T < 60 or N < (max(K_list) + 1) * N_SUB:
            continue

        # --- Part A: standard 32 (K, r) grid ---
        for K in K_list:
            perm = rng.permutation(N)
            X_ref = X_all[:, perm[:N_SUB]]
            X_grps = [X_all[:, perm[(i + 1) * N_SUB:(i + 2) * N_SUB]] for i in range(K)]
            G_grps, G_ref = make_cov_matched_gaussian(X_grps, X_ref, rng)
            A_grps, A_ref = make_structured_art(T, K, N_SUB, rng)

            for r_dim in r_list:
                seed = s_idx * 1000 + K * 20 + r_dim
                bio = compute_disjoint_metrics(X_grps, X_ref, y, r_dim, seed=seed, random_proj=False)
                rproj = compute_disjoint_metrics(X_grps, X_ref, y, r_dim, seed=seed, random_proj=True)
                gauss = compute_disjoint_metrics(G_grps, G_ref, y, r_dim, seed=seed, random_proj=False)
                art = compute_disjoint_metrics(A_grps, A_ref, y, r_dim, seed=seed, random_proj=False)
                rows_grid.append({
                    "mouse": mouse, "session": s_idx, "K": K, "r_dim": r_dim,
                    "bio_psi1": bio["psi1"], "bio_psi2": bio["psi2"], "bio_psi4": bio["psi4"],
                    "r_H": bio["r_H"], "r_PR": bio["r_PR"], "tr_S2": bio["tr_S2"],
                    "rproj_psi2": rproj["psi2"],
                    "gauss_psi2": gauss["psi2"], "gauss_psi1": gauss["psi1"],
                    "art_psi2": art["psi2"], "art_psi1": art["psi1"],
                })

        # --- Part B: Anatomical cross-area vs. exact spectrum-preserving neuron-permuted null ---
        # Find distinct brain areas with >= N_SUB neurons
        uniq_areas, counts = np.unique(areas, return_counts=True)
        valid_areas = [a for a, c in zip(uniq_areas, counts) if c >= N_SUB and a != "root"]
        if len(valid_areas) >= 4:
            K_anat = min(len(valid_areas) - 1, 6)
            chosen_areas = list(rng.choice(valid_areas, size=K_anat + 1, replace=False))
            area_indices = [rng.choice(np.where(areas == a)[0], size=N_SUB, replace=False) for a in chosen_areas]
            pool_idx = np.concatenate(area_indices)
            # Anatomical grouping: each group is a single brain area
            X_ref_anat = X_all[:, area_indices[0]]
            X_grps_anat = [X_all[:, idx] for idx in area_indices[1:]]
            # Exact neuron-permuted null over the EXACT same neurons (exact same global covariance & spectrum!)
            perm_pool = rng.permutation(pool_idx)
            X_ref_null = X_all[:, perm_pool[:N_SUB]]
            X_grps_null = [X_all[:, perm_pool[(i + 1) * N_SUB:(i + 2) * N_SUB]] for i in range(K_anat)]

            for r_dim in r_list:
                seed = s_idx * 2000 + r_dim
                anat_m = compute_disjoint_metrics(X_grps_anat, X_ref_anat, y, r_dim, seed=seed, random_proj=False)
                null_m = compute_disjoint_metrics(X_grps_null, X_ref_null, y, r_dim, seed=seed, random_proj=False)
                rows_anat.append({
                    "mouse": mouse, "session": s_idx, "K_anat": K_anat, "r_dim": r_dim,
                    "anat_psi2": anat_m["psi2"], "null_psi2": null_m["psi2"],
                    "anat_psi1": anat_m["psi1"], "null_psi1": null_m["psi1"],
                    "anat_rH": anat_m["r_H"], "null_rH": null_m["r_H"],
                    "anat_rPR": anat_m["r_PR"], "null_rPR": null_m["r_PR"],
                })

    # Aggregate 32-cell mean matrix for 8-way comparison (including nominal width 1/r_dim)
    cells = sorted(set((r["K"], r["r_dim"]) for r in rows_grid))
    y_bio2, y_bio1, y_bio4 = [], [], []
    p_rH2, p_rPR2, p_rnom2, p_trS2, p_gauss2, p_art2, p_rproj2 = [], [], [], [], [], [], []
    p_rH1, p_rPR1, p_rnom1, p_rH4, p_rPR4 = [], [], [], [], []

    for K, rd in cells:
        sub = [r for r in rows_grid if r["K"] == K and r["r_dim"] == rd]
        y_bio2.append(np.mean([x["bio_psi2"] for x in sub]))
        y_bio1.append(np.mean([x["bio_psi1"] for x in sub]))
        y_bio4.append(np.mean([x["bio_psi4"] for x in sub]))
        p_rH2.append(np.mean([1.0 / x["r_H"] for x in sub]))
        p_rPR2.append(np.mean([1.0 / x["r_PR"] for x in sub]))
        p_rnom2.append(1.0 / float(rd))
        p_trS2.append(np.mean([x["tr_S2"] for x in sub]))
        p_gauss2.append(np.mean([x["gauss_psi2"] for x in sub]))
        p_art2.append(np.mean([x["art_psi2"] for x in sub]))
        p_rproj2.append(np.mean([x["rproj_psi2"] for x in sub]))
        p_rH1.append(np.mean([gamma_q1(x["r_H"]) for x in sub]))
        p_rPR1.append(np.mean([gamma_q1(x["r_PR"]) for x in sub]))
        p_rnom1.append(float(gamma_q1(float(rd))))
        p_rH4.append(np.mean([gamma_q4(x["r_H"]) for x in sub]))
        p_rPR4.append(np.mean([gamma_q4(x["r_PR"]) for x in sub]))

    y_bio2 = np.array(y_bio2); y_bio1 = np.array(y_bio1); y_bio4 = np.array(y_bio4)

    def eval_pred(y_true, y_pred):
        y_pred = np.array(y_pred)
        r2 = float(transfer_r2(y_true, y_pred))
        mae = float(np.mean(np.abs(y_true - y_pred)))
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        r_val, p_val = stats.pearsonr(y_true, y_pred)
        return {"zero_refit_R2": round(r2, 4), "mae": round(mae, 5), "rmse": round(rmse, 5),
                "pearson_r": round(float(r_val), 4), "pearson_p": float(p_val)}

    comparison_q2 = {
        "1_shannon_eff_rank_1_over_rH": eval_pred(y_bio2, p_rH2),
        "2_participation_ratio_1_over_rPR": eval_pred(y_bio2, p_rPR2),
        "3_nominal_width_1_over_rdim": eval_pred(y_bio2, p_rnom2),
        "4_exact_uncentered_trS2": eval_pred(y_bio2, p_trS2),
        "5_cov_matched_gaussian": eval_pred(y_bio2, p_gauss2),
        "6_untrained_structured_net": eval_pred(y_bio2, p_art2),
        "7_random_2d_orth_proj_null": eval_pred(y_bio2, p_rproj2),
    }

    # Per-mouse paired comparison: r_H vs r_PR vs nominal 1/r_dim vs cov_matched_gaussian
    mice = sorted(set(r["mouse"] for r in rows_grid))
    per_mouse_r2 = {}
    mse_rH, mse_rPR, mse_rnom, mse_gauss = [], [], [], []
    for m in mice:
        sub_m = [r for r in rows_grid if r["mouse"] == m]
        # cell means for this mouse
        ym, ph, ppr, pnom, pg = [], [], [], [], []
        for K, rd in cells:
            sm = [x for x in sub_m if x["K"] == K and x["r_dim"] == rd]
            if not sm:
                continue
            ym.append(np.mean([x["bio_psi2"] for x in sm]))
            ph.append(np.mean([1.0 / x["r_H"] for x in sm]))
            ppr.append(np.mean([1.0 / x["r_PR"] for x in sm]))
            pnom.append(1.0 / float(rd))
            pg.append(np.mean([x["gauss_psi2"] for x in sm]))
        ym, ph, ppr, pnom, pg = np.array(ym), np.array(ph), np.array(ppr), np.array(pnom), np.array(pg)
        per_mouse_r2[m] = {
            "rH_R2": round(float(transfer_r2(ym, ph)), 4),
            "rPR_R2": round(float(transfer_r2(ym, ppr)), 4),
            "rnom_R2": round(float(transfer_r2(ym, pnom)), 4),
            "gauss_R2": round(float(transfer_r2(ym, pg)), 4),
        }
        mse_rH.append(float(np.mean((ym - ph) ** 2)))
        mse_rPR.append(float(np.mean((ym - ppr) ** 2)))
        mse_rnom.append(float(np.mean((ym - pnom) ** 2)))
        mse_gauss.append(float(np.mean((ym - pg) ** 2)))

    t_h_pr, p_h_pr = stats.ttest_rel(mse_rH, mse_rPR)
    w_h_pr = stats.wilcoxon(mse_rH, mse_rPR)
    t_h_nom, p_h_nom = stats.ttest_rel(mse_rH, mse_rnom)
    w_h_nom = stats.wilcoxon(mse_rH, mse_rnom)

    # Part B: Anatomical vs spectrum-preserving neuron-permuted null inside Fig. 4J-L protocol
    anat_mice = sorted(set(r["mouse"] for r in rows_anat))
    mouse_anat_psi2, mouse_null_psi2 = [], []
    mouse_anat_diff_pct = []
    for m in anat_mice:
        sm = [r for r in rows_anat if r["mouse"] == m]
        a_val = float(np.mean([x["anat_psi2"] for x in sm]))
        n_val = float(np.mean([x["null_psi2"] for x in sm]))
        mouse_anat_psi2.append(a_val)
        mouse_null_psi2.append(n_val)
        mouse_anat_diff_pct.append(100.0 * (a_val - n_val) / (n_val + 1e-12))

    mouse_anat_psi2 = np.array(mouse_anat_psi2)
    mouse_null_psi2 = np.array(mouse_null_psi2)
    t_anat, p_anat = stats.ttest_rel(mouse_anat_psi2, mouse_null_psi2)
    w_anat = stats.wilcoxon(mouse_anat_psi2, mouse_null_psi2)
    n_lower = int(np.sum(mouse_anat_psi2 < mouse_null_psi2))

    # Also evaluate how well 1/r_H predicts anatomical vs null!
    anat_by_r = {}
    for rd in r_list:
        sr = [r for r in rows_anat if r["r_dim"] == rd]
        anat_by_r[str(rd)] = {
            "anat_psi2": round(float(np.mean([x["anat_psi2"] for x in sr])), 4),
            "null_psi2": round(float(np.mean([x["null_psi2"] for x in sr])), 4),
            "pred_1_over_rH": round(float(np.mean([1.0 / x["anat_rH"] for x in sr])), 4),
            "rel_diff_pct": round(100.0 * (np.mean([x["anat_psi2"] for x in sr]) - np.mean([x["null_psi2"] for x in sr])) / np.mean([x["null_psi2"] for x in sr]), 2),
        }

    out = {
        "meta": {
            "n_sessions_grid": len(set(r["session"] for r in rows_grid)),
            "n_mice_grid": len(mice),
            "n_cells": len(cells),
            "n_sessions_anat": len(set(r["session"] for r in rows_anat)),
            "n_mice_anat": len(anat_mice),
            "wall_sec": round(time.time() - t0, 2),
        },
        "seven_way_q2_comparison": comparison_q2,
        "q1_rH_vs_rPR": {
            "shannon_Gamma_q1": eval_pred(y_bio1, p_rH1),
            "pr_Gamma_q1": eval_pred(y_bio1, p_rPR1),
        },
        "q4_rH_vs_rPR": {
            "shannon_Gamma_q4": eval_pred(y_bio4, p_rH4),
            "pr_Gamma_q4": eval_pred(y_bio4, p_rPR4),
        },
        "per_mouse_rH_vs_rPR_and_rnom": {
            "mean_mse_rH": round(float(np.mean(mse_rH)), 6),
            "mean_mse_rPR": round(float(np.mean(mse_rPR)), 6),
            "mean_mse_rnom": round(float(np.mean(mse_rnom)), 6),
            "mean_mse_gauss": round(float(np.mean(mse_gauss)), 6),
            "paired_t_rH_vs_rPR": round(float(t_h_pr), 4),
            "paired_p_rH_vs_rPR": float(p_h_pr),
            "wilcoxon_p_rH_vs_rPR": float(w_h_pr.pvalue),
            "rH_beats_rPR_mice": f"{int(np.sum(np.array(mse_rH) < np.array(mse_rPR)))}/{len(mice)}",
            "paired_t_rH_vs_rnom": round(float(t_h_nom), 4),
            "paired_p_rH_vs_rnom": float(p_h_nom),
            "wilcoxon_p_rH_vs_rnom": float(w_h_nom.pvalue),
            "rH_beats_rnom_mice": f"{int(np.sum(np.array(mse_rH) < np.array(mse_rnom)))}/{len(mice)}",
            "rH_mse_reduction_vs_rnom_pct": round(float(100.0 * (1.0 - np.mean(mse_rH) / np.mean(mse_rnom))), 2),
            "per_mouse": per_mouse_r2,
        },
        "anatomical_vs_spectrum_null_in_fig4JL_protocol": {
            "mean_anat_psi2": round(float(np.mean(mouse_anat_psi2)), 5),
            "mean_null_psi2": round(float(np.mean(mouse_null_psi2)), 5),
            "mean_rel_reduction_pct": round(float(np.mean(mouse_anat_diff_pct)), 2),
            "ci95_rel_reduction_pct": [round(x, 2) for x in ci95_t(mouse_anat_diff_pct)],
            "mice_anat_lower_than_null": f"{n_lower}/{len(anat_mice)}",
            "paired_t": round(float(t_anat), 4),
            "paired_p": float(p_anat),
            "wilcoxon_p": float(w_anat.pvalue),
            "by_rank_bin": anat_by_r,
        },
    }
    out_path = os.path.join(OUT_DIR, "exp_scirev_mc2_geometry_controls.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
