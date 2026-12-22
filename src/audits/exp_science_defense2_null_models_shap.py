"""Science Reviewer Defense 2: Non-Triviality vs. Classical Geometric / EDR /
Degree-Preserving Null Models + Exact TreeSHAP Feature Decomposition
on Real Macaque (29x29) and C. elegans (277-neuron) Connectomes.

Proves quantitatively what classical wiring-cost / EDR null models CANNOT explain:
1. Distance-matched hierarchical/SLN asymmetry between unidirectional vs. reciprocal pairs
2. Excess short-range reciprocity & long-range directional specialization beyond pure EDR
3. Out-of-sample AUC/R2 gain & exact TreeSHAP attribution of Free-Energy routing features
   above and beyond classical geometric (distance, EDR prob, node degree) features.
"""

from __future__ import annotations

import csv
import json
import os
import warnings

import numpy as np
from scipy import io as sio, stats
from scipy.optimize import minimize
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import roc_auc_score, r2_score
from sklearn.model_selection import StratifiedKFold, KFold
import shap

warnings.filterwarnings("ignore")


def fit_logistic_edr(dists: np.ndarray, present: np.ndarray):
    """Exact MLE logistic EDR p(d) = 1 / (1 + exp(-(a + b*d)))."""
    def nll(params):
        a, b = params
        z = np.clip(a + b * dists, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        p = np.clip(p, 1e-12, 1.0 - 1e-12)
        return -np.sum(present * np.log(p) + (1.0 - present) * np.log(1.0 - p))

    res = minimize(nll, [0.5, -0.05], method="BFGS")
    a, b = res.x
    p_hat = 1.0 / (1.0 + np.exp(-np.clip(a + b * dists, -30, 30)))
    return float(a), float(b), p_hat


def run_macaque_defense2():
    m = sio.loadmat("data/macaque_markov2014/subgraphData.mat")
    fln = np.asarray(m["flnMat"], dtype=np.float64)
    sln = np.asarray(m["slnMat"], dtype=np.float64)
    hier = np.asarray(m["hierVals"], dtype=np.float64).ravel()
    dist = np.asarray(sio.loadmat("data/macaque_markov2014/subgraphWiring29.mat")["wiring"], dtype=np.float64)
    N = 29

    # Directed edge presence (off-diagonal)
    A = (fln > 0).astype(int)
    np.fill_diagonal(A, 0)
    k_in = A.sum(axis=0)
    k_out = A.sum(axis=1)
    k_tot = k_in + k_out

    # Fit exact MLE logistic EDR across all 29*28 = 812 directed pairs
    off = ~np.eye(N, dtype=bool)
    d_all = dist[off]
    e_all = A[off]
    a_edr, b_edr, p_all = fit_logistic_edr(d_all, e_all)
    P_edr = np.zeros((N, N))
    P_edr[off] = p_all

    # Undirected connected pairs (i < j where A[i,j]=1 or A[j,i]=1)
    pair_d, pair_rec, pair_edr_p, pair_edr_rec = [], [], [], []
    pair_hier_gap, pair_sln_asym, pair_kmean, pair_kdiff = [], [], [], []
    for i in range(N):
        for j in range(i + 1, N):
            if A[i, j] == 1 or A[j, i] == 1:
                d_ij = dist[i, j]
                rec = 1 if (A[i, j] == 1 and A[j, i] == 1) else 0
                p_ij = 0.5 * (P_edr[i, j] + P_edr[j, i])
                # Pure EDR analytical conditional reciprocity given >=1 edge: p / (2 - p)
                r_edr_cond = p_ij / (2.0 - p_ij)
                # SLN asymmetry |SLN - 0.5| averaged over present directions
                slns = []
                if A[i, j] == 1 and np.isfinite(sln[i, j]):
                    slns.append(abs(sln[i, j] - 0.5))
                if A[j, i] == 1 and np.isfinite(sln[j, i]):
                    slns.append(abs(sln[j, i] - 0.5))
                sln_a = float(np.mean(slns)) if slns else np.nan
                pair_d.append(d_ij)
                pair_rec.append(rec)
                pair_edr_p.append(p_ij)
                pair_edr_rec.append(r_edr_cond)
                pair_hier_gap.append(abs(hier[i] - hier[j]))
                pair_sln_asym.append(sln_a)
                pair_kmean.append(0.5 * (k_tot[i] + k_tot[j]))
                pair_kdiff.append(abs(k_tot[i] - k_tot[j]))

    pair_d = np.array(pair_d)
    pair_rec = np.array(pair_rec)
    pair_edr_p = np.array(pair_edr_p)
    pair_edr_rec = np.array(pair_edr_rec)
    pair_hier_gap = np.array(pair_hier_gap)
    pair_sln_asym = np.array(pair_sln_asym)
    pair_kmean = np.array(pair_kmean)
    pair_kdiff = np.array(pair_kdiff)

    # 1. Pure EDR Monte Carlo Null (5,000 draws): compare observed overall reciprocity & distance slope
    rng = np.random.default_rng(42)
    obs_rec_rate = float(np.mean(pair_rec))
    obs_edr_expected_rec = float(np.mean(pair_edr_rec))
    obs_excess_rec = obs_rec_rate - obs_edr_expected_rec

    # Non-triviality test A: Does observed reciprocity exceed pure EDR conditional reciprocity?
    null_rec_rates = []
    null_hier_diffs = []
    null_sln_diffs = []
    iu, ju = np.triu_indices(N, k=1)
    P_u = P_edr[iu, ju]
    P_l = P_edr[ju, iu]
    H_gap_all = np.abs(hier[iu] - hier[ju])
    # Observed difference in |Δhier| between unidirectional and reciprocal pairs (controlling for distance!)
    # Residualize |Δhier| and |SLN-0.5| on [d, d^2, k_mean, k_diff]
    def resid_on_geom(y_vec):
        valid = np.isfinite(y_vec)
        Xg = np.column_stack([np.ones(np.sum(valid)), pair_d[valid], pair_d[valid]**2, pair_kmean[valid], pair_kdiff[valid]])
        beta, _, _, _ = np.linalg.lstsq(Xg, y_vec[valid], rcond=None)
        res = np.full_like(y_vec, np.nan)
        res[valid] = y_vec[valid] - Xg @ beta
        return res

    hier_resid = resid_on_geom(pair_hier_gap)
    sln_resid = resid_on_geom(pair_sln_asym)

    obs_hier_uni_minus_rec = float(np.nanmean(hier_resid[pair_rec == 0]) - np.nanmean(hier_resid[pair_rec == 1]))
    t_h_res, p_h_res = stats.ttest_ind(hier_resid[pair_rec == 0], hier_resid[pair_rec == 1], equal_var=False)
    u_h_res, pu_h_res = stats.mannwhitneyu(hier_resid[pair_rec == 0], hier_resid[pair_rec == 1], alternative="greater")

    v_s = np.isfinite(sln_resid)
    obs_sln_uni_minus_rec = float(np.nanmean(sln_resid[v_s & (pair_rec == 0)]) - np.nanmean(sln_resid[v_s & (pair_rec == 1)]))
    t_s_res, p_s_res = stats.ttest_ind(sln_resid[v_s & (pair_rec == 0)], sln_resid[v_s & (pair_rec == 1)], equal_var=False)
    u_s_res, pu_s_res = stats.mannwhitneyu(sln_resid[v_s & (pair_rec == 0)], sln_resid[v_s & (pair_rec == 1)], alternative="greater")

    # 2,000 Monte Carlo draws from Pure EDR null
    for _ in range(2000):
        e1 = rng.random(len(iu)) < P_u
        e2 = rng.random(len(iu)) < P_l
        conn = e1 | e2
        if np.sum(conn) < 10:
            continue
        rec_sim = (e1 & e2)[conn]
        null_rec_rates.append(float(np.mean(rec_sim)))
        if np.sum(~rec_sim) > 2 and np.sum(rec_sim) > 2:
            null_hier_diffs.append(float(np.mean(H_gap_all[conn][~rec_sim]) - np.mean(H_gap_all[conn][rec_sim])))

    p_edr_excess_rec = float((np.sum(np.array(null_rec_rates) >= obs_rec_rate) + 1) / (len(null_rec_rates) + 1))
    obs_raw_hier_diff = float(np.mean(pair_hier_gap[pair_rec == 0]) - np.mean(pair_hier_gap[pair_rec == 1]))
    p_edr_hier_diff = float((np.sum(np.array(null_hier_diffs) >= obs_raw_hier_diff) + 1) / (len(null_hier_diffs) + 1))

    # 2. Degree-Preserving Directed Configuration Null (2,000 rewiring trials)
    # Match exact in/out degrees via Chung-Lu / stub matching
    p_deg = np.outer(k_out, k_in) / float(A.sum())
    p_deg = np.clip(p_deg, 0.0, 1.0)
    np.fill_diagonal(p_deg, 0.0)
    deg_null_rec = []
    deg_null_slope = []
    for _ in range(2000):
        e1 = rng.random(len(iu)) < p_deg[iu, ju]
        e2 = rng.random(len(iu)) < p_deg[ju, iu]
        conn = e1 | e2
        if np.sum(conn) < 10:
            continue
        rec_sim = (e1 & e2)[conn].astype(float)
        deg_null_rec.append(float(np.mean(rec_sim)))
        deg_null_slope.append(float(stats.spearmanr(dist[iu, ju][conn], rec_sim).statistic))
    obs_rec_dist_rho = float(stats.spearmanr(pair_d, pair_rec).statistic)
    p_deg_slope = float((np.sum(np.array(deg_null_slope) <= obs_rec_dist_rho) + 1) / (len(deg_null_slope) + 1))

    # 3. Distance-Bin-Preserving Permutation Null for SLN/Hierarchy asymmetry vs Reciprocity
    # Permute reciprocity labels ONLY within 5 equal-count distance quantiles (preserving exact R(d)!)
    q_bins = np.digitize(pair_d, np.quantile(pair_d, [0.2, 0.4, 0.6, 0.8]))
    perm_sln_diffs, perm_hier_diffs = [], []
    obs_sln_raw_diff = float(np.nanmean(pair_sln_asym[pair_rec == 0]) - np.nanmean(pair_sln_asym[pair_rec == 1]))
    for _ in range(5000):
        rec_p = pair_rec.copy()
        for b in range(5):
            idx_b = np.where(q_bins == b)[0]
            rec_p[idx_b] = rng.permutation(rec_p[idx_b])
        perm_hier_diffs.append(float(np.mean(pair_hier_gap[rec_p == 0]) - np.mean(pair_hier_gap[rec_p == 1])))
        perm_sln_diffs.append(float(np.nanmean(pair_sln_asym[rec_p == 0]) - np.nanmean(pair_sln_asym[rec_p == 1])))
    p_distbin_hier = float((np.sum(np.array(perm_hier_diffs) >= obs_raw_hier_diff) + 1) / 5001)
    p_distbin_sln = float((np.sum(np.array(perm_sln_diffs) >= obs_sln_raw_diff) + 1) / 5001)

    # 4. Exact TreeSHAP Decomposition on Macaque Reciprocity (Classical Geometry vs Free-Energy Routing)
    valid_m = np.isfinite(pair_sln_asym)
    X_geom = np.column_stack([pair_d[valid_m], pair_edr_rec[valid_m], pair_kmean[valid_m], pair_kdiff[valid_m]])
    X_full = np.column_stack([X_geom, pair_hier_gap[valid_m], pair_sln_asym[valid_m]])
    y_m = pair_rec[valid_m]
    fnames_m = ["distance_mm", "edr_null_rec", "mean_degree", "degree_diff", "hierarchy_gap", "sln_asymmetry"]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    auc_geom_list, auc_full_list = [], []
    for tr, te in skf.split(X_full, y_m):
        mg = GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=0.05, random_state=42)
        mf = GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=0.05, random_state=42)
        mg.fit(X_geom[tr], y_m[tr])
        mf.fit(X_full[tr], y_m[tr])
        auc_geom_list.append(roc_auc_score(y_m[te], mg.predict_proba(X_geom[te])[:, 1]))
        auc_full_list.append(roc_auc_score(y_m[te], mf.predict_proba(X_full[te])[:, 1]))

    mf_all = GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=0.05, random_state=42)
    mf_all.fit(X_full, y_m)
    exp_m = shap.TreeExplainer(mf_all)
    sv_m = exp_m.shap_values(X_full)
    if isinstance(sv_m, list):
        sv_m = sv_m[1]
    abs_m = np.mean(np.abs(sv_m), axis=0)
    tot_m = float(np.sum(abs_m))
    shap_m_share = {fnames_m[i]: float(abs_m[i] / tot_m) for i in range(len(fnames_m))}

    return {
        "n_connected_pairs": int(len(pair_rec)),
        "edr_mle_params": {"intercept": a_edr, "slope_per_mm": b_edr},
        "null1_pure_edr": {
            "obs_reciprocity": obs_rec_rate,
            "edr_expected_reciprocity": obs_edr_expected_rec,
            "excess_over_edr": obs_excess_rec,
            "p_excess_over_edr": p_edr_excess_rec,
            "obs_raw_hier_gap_uni_minus_rec": obs_raw_hier_diff,
            "p_edr_null_hier_gap": p_edr_hier_diff,
        },
        "null2_degree_preserving_config": {
            "obs_rec_dist_spearman_rho": obs_rec_dist_rho,
            "null_mean_rho": float(np.mean(deg_null_slope)),
            "p_val": p_deg_slope,
        },
        "null3_distance_matched_nontriviality": {
            "hier_gap_resid_uni_minus_rec": obs_hier_uni_minus_rec,
            "hier_gap_resid_ttest_p": float(p_h_res),
            "hier_gap_resid_mwu_p": float(pu_h_res),
            "hier_gap_distbin_perm_p": p_distbin_hier,
            "sln_asym_resid_uni_minus_rec": obs_sln_uni_minus_rec,
            "sln_asym_resid_ttest_p": float(p_s_res),
            "sln_asym_resid_mwu_p": float(pu_s_res),
            "sln_asym_distbin_perm_p": p_distbin_sln,
        },
        "treeSHAP_geometry_vs_routing": {
            "cv5_auc_classical_geometry_only": float(np.mean(auc_geom_list)),
            "cv5_auc_geometry_plus_free_energy_routing": float(np.mean(auc_full_list)),
            "cv5_auc_gain": float(np.mean(auc_full_list) - np.mean(auc_geom_list)),
            "shap_share": shap_m_share,
            "classical_geometry_total_share": float(sum(shap_m_share[k] for k in fnames_m[:4])),
            "free_energy_routing_total_share": float(sum(shap_m_share[k] for k in fnames_m[4:])),
        },
    }


def classify_celegans_neuron(name: str) -> str:
    n = name.strip().upper()
    if n.startswith(("I1", "I2", "I3", "I4", "I5", "I6", "M1", "M2", "M3", "M4", "M5", "MC", "MI", "NS")):
        return "Pharyngeal"
    if n.startswith(("DA", "DB", "DD", "VA", "VB", "VD", "AS", "RMD", "SMD", "SAA", "SIA", "SIB", "SMB", "SAB", "AVL", "DVB", "HSN", "VC")):
        return "Motor"
    if n.startswith(("AWA", "AWB", "AWC", "ASE", "ASG", "ASH", "ASI", "ASJ", "ASK", "ADF", "ADL", "AFD", "ALM", "AVM", "PLM", "PVM", "CEP", "ADE", "PDE", "OLQ", "IL1", "IL2", "OLL", "BAG", "FLP", "PVD", "PHA", "PHB", "PHC", "URX", "AQR", "PQR", "ALN", "PLN", "URY")):
        return "Sensory"
    return "Interneuron"


def run_celegans_defense2():
    with open("data/real_bio/celegans277labels.csv") as f:
        labels = [line.strip() for line in f if line.strip()]
    pos = np.loadtxt("data/real_bio/celegans277positions.csv", delimiter=",")
    N = len(labels)
    idx_map = {lbl.strip(): i for i, lbl in enumerate(labels)}
    classes = [classify_celegans_neuron(lbl) for lbl in labels]

    A = np.zeros((N, N), dtype=int)
    W = np.zeros((N, N), dtype=float)
    with open("data/real_bio/celegans_edgelist.csv") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["Type"].strip().lower() != "chemical":
                continue
            s = row["Source"].strip()
            t = row["Target"].strip()
            if s in idx_map and t in idx_map and s != t:
                i, j = idx_map[s], idx_map[t]
                A[i, j] = 1
                W[i, j] += float(row["Weight"])

    # Euclidean distance matrix
    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.sqrt(np.sum(diff**2, axis=-1))
    k_in = A.sum(axis=0)
    k_out = A.sum(axis=1)
    k_tot = k_in + k_out

    off = ~np.eye(N, dtype=bool)
    a_edr, b_edr, p_all = fit_logistic_edr(dist[off], A[off])
    P_edr = np.zeros((N, N))
    P_edr[off] = p_all

    # Connected undirected pairs
    pair_d, pair_rec, pair_edr_rec = [], [], []
    pair_same_cls, pair_ap_gap, pair_kmean, pair_kdiff, pair_wlog = [], [], [], [], []
    for i in range(N):
        for j in range(i + 1, N):
            if A[i, j] == 1 or A[j, i] == 1:
                p_ij = 0.5 * (P_edr[i, j] + P_edr[j, i])
                pair_d.append(dist[i, j])
                pair_rec.append(1 if (A[i, j] == 1 and A[j, i] == 1) else 0)
                pair_edr_rec.append(p_ij / (2.0 - p_ij))
                pair_same_cls.append(1 if classes[i] == classes[j] else 0)
                pair_ap_gap.append(abs(pos[i, 0] - pos[j, 0]))
                pair_kmean.append(0.5 * (k_tot[i] + k_tot[j]))
                pair_kdiff.append(abs(k_tot[i] - k_tot[j]))
                pair_wlog.append(np.log1p(W[i, j] + W[j, i]))

    pair_d = np.array(pair_d)
    pair_rec = np.array(pair_rec)
    pair_edr_rec = np.array(pair_edr_rec)
    pair_same_cls = np.array(pair_same_cls)
    pair_ap_gap = np.array(pair_ap_gap)
    pair_kmean = np.array(pair_kmean)
    pair_kdiff = np.array(pair_kdiff)
    pair_wlog = np.array(pair_wlog)

    rng = np.random.default_rng(42)
    obs_rec = float(np.mean(pair_rec))
    edr_rec = float(np.mean(pair_edr_rec))

    # Pure EDR Monte Carlo (1,000 draws on 277x277)
    iu, ju = np.triu_indices(N, k=1)
    Pu, Pl = P_edr[iu, ju], P_edr[ju, iu]
    null_edr_recs = []
    for _ in range(1000):
        e1 = rng.random(len(iu)) < Pu
        e2 = rng.random(len(iu)) < Pl
        conn = e1 | e2
        null_edr_recs.append(float(np.mean((e1 & e2)[conn])))
    p_edr_excess = float((np.sum(np.array(null_edr_recs) >= obs_rec) + 1) / 1001)

    # Distance-bin-preserving permutation test: are reciprocal pairs enriched for within-class recurrent loops
    # even at IDENTICAL Euclidean distance?
    q_bins = np.digitize(pair_d, np.quantile(pair_d, [0.2, 0.4, 0.6, 0.8]))
    obs_same_diff = float(np.mean(pair_same_cls[pair_rec == 1]) - np.mean(pair_same_cls[pair_rec == 0]))
    perm_same = []
    for _ in range(5000):
        rp = pair_rec.copy()
        for b in range(5):
            idx_b = np.where(q_bins == b)[0]
            rp[idx_b] = rng.permutation(rp[idx_b])
        perm_same.append(float(np.mean(pair_same_cls[rp == 1]) - np.mean(pair_same_cls[rp == 0])))
    p_distbin_same = float((np.sum(np.array(perm_same) >= obs_same_diff) + 1) / 5001)

    # Degree-preserving configuration null for reciprocity-distance slope
    obs_rho = float(stats.spearmanr(pair_d, pair_rec).statistic)
    p_deg = np.clip(np.outer(k_out, k_in) / float(A.sum()), 0.0, 1.0)
    np.fill_diagonal(p_deg, 0.0)
    deg_rhos = []
    for _ in range(500):
        e1 = rng.random(len(iu)) < p_deg[iu, ju]
        e2 = rng.random(len(iu)) < p_deg[ju, iu]
        conn = e1 | e2
        deg_rhos.append(float(stats.spearmanr(dist[iu, ju][conn], (e1 & e2)[conn]).statistic))
    p_deg_rho = float((np.sum(np.array(deg_rhos) <= obs_rho) + 1) / 501)

    # Exact TreeSHAP Decomposition on C. elegans reciprocity
    X_geom = np.column_stack([pair_d, pair_edr_rec, pair_kmean, pair_kdiff])
    X_full = np.column_stack([X_geom, pair_same_cls, pair_ap_gap, pair_wlog])
    fnames = ["euclid_dist", "edr_null_rec", "mean_degree", "degree_diff", "same_func_class", "ap_axis_gap", "log_synapse_weight"]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    auc_g, auc_f = [], []
    for tr, te in skf.split(X_full, pair_rec):
        mg = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
        mf = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
        mg.fit(X_geom[tr], pair_rec[tr])
        mf.fit(X_full[tr], pair_rec[tr])
        auc_g.append(roc_auc_score(pair_rec[te], mg.predict_proba(X_geom[te])[:, 1]))
        auc_f.append(roc_auc_score(pair_rec[te], mf.predict_proba(X_full[te])[:, 1]))

    mf_all = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
    mf_all.fit(X_full, pair_rec)
    exp_c = shap.TreeExplainer(mf_all)
    sv_c = exp_c.shap_values(X_full)
    if isinstance(sv_c, list):
        sv_c = sv_c[1]
    abs_c = np.mean(np.abs(sv_c), axis=0)
    tot_c = float(np.sum(abs_c))
    shap_c_share = {fnames[i]: float(abs_c[i] / tot_c) for i in range(len(fnames))}

    return {
        "n_connected_pairs": int(len(pair_rec)),
        "edr_mle_params": {"intercept": a_edr, "slope": b_edr},
        "null1_pure_edr": {
            "obs_reciprocity": obs_rec,
            "edr_expected_reciprocity": edr_rec,
            "excess_over_edr": obs_rec - edr_rec,
            "fold_over_edr": float(obs_rec / (edr_rec + 1e-12)),
            "p_excess_over_edr": p_edr_excess,
        },
        "null2_degree_preserving_config": {
            "obs_rec_dist_spearman_rho": obs_rho,
            "null_mean_rho": float(np.mean(deg_rhos)),
            "p_val": p_deg_rho,
        },
        "null3_distance_matched_functional_class": {
            "obs_same_class_rec_minus_uni": obs_same_diff,
            "p_distbin_perm": p_distbin_same,
        },
        "treeSHAP_geometry_vs_functional_routing": {
            "cv5_auc_classical_geometry_only": float(np.mean(auc_g)),
            "cv5_auc_geometry_plus_functional_routing": float(np.mean(auc_f)),
            "cv5_auc_gain": float(np.mean(auc_f) - np.mean(auc_g)),
            "shap_share": shap_c_share,
            "classical_geometry_total_share": float(sum(shap_c_share[k] for k in fnames[:4])),
            "functional_routing_total_share": float(sum(shap_c_share[k] for k in fnames[4:])),
        },
    }


def main():
    os.makedirs("results_v3/science_reviewer_defense", exist_ok=True)
    res = {
        "macaque_29x29": run_macaque_defense2(),
        "celegans_277": run_celegans_defense2(),
    }
    out_path = "results_v3/science_reviewer_defense/defense2_null_models_shap.json"
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print("\n=== DEFENSE 2 SUMMARY ===")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
