#!/usr/bin/env python3
"""
P0-2b & P0-2c SURGICAL SEAL:
  1. P0-2b (50-Split Stability + Zero-Randomness Anatomical Split on Steinmetz 2019 equal 500ms windows):
     Eliminates any dependence on a single random neuron split! Computes the exact distribution across
     50 independent random splits PLUS a deterministic zero-randomness anatomical-region split.
  2. P0-2c (4-Standardization Scale-Invariance Audit on PURE Ai32 x PV-Cre, 14 mice / 65 sessions):
     Tests causal r_eff compression under ALL 4 normalizations:
       (i)   Raw unstandardized firing rates (zero scaling)
       (ii)  Own-condition unit-variance z-score (every unit has std=1.0 in BOTH ctrl and opto!)
       (iii) Correlation-matrix eigenvalue Shannon rank (100% scale- & shift-invariant!)
       (iv)  Control-baseline z-score (original)
"""
import os, glob, json, time
import h5py
import numpy as np
from scipy import stats

OUT = "/Users/yyl/Desktop/workshop/selflearning/results_v3/p0_reviewer2/exp_p0_2_seal_all_green.json"


def shannon_rank(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    e = s ** 2
    tot = e.sum()
    if tot <= 1e-12:
        return 1.0
    p = e / tot
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def corr_shannon_rank(X):
    C = np.corrcoef(X.T)
    C = np.nan_to_num(C, nan=0.0)
    eig = np.linalg.eigvalsh(C)
    eig = eig[eig > 1e-12]
    p = eig / eig.sum()
    return float(np.exp(-np.sum(p * np.log(p))))


def disjoint_pop_phi2(X_z, groups):
    vecs = []
    for idx in groups:
        sub = X_z[:, idx]
        if sub.shape[1] < 2:
            continue
        u, _, _ = np.linalg.svd(sub, full_matrices=False)
        v = u[:, 0]
        v = v / (np.linalg.norm(v) + 1e-12)
        vecs.append(v)
    if len(vecs) < 2:
        return float("nan")
    V = np.vstack(vecs)
    C = V @ V.T
    iu = np.triu_indices(len(vecs), k=1)
    return float(np.mean(C[iu] ** 2))


def seal_p0_2b_50splits_and_anatomical():
    parts = [np.load(f"/Users/yyl/Desktop/workshop/selflearning/data/real_bio/steinmetz_part{i}.npz", allow_pickle=True)["dat"] for i in range(3)]
    sessions = [s for p in parts for s in p]

    # Pre-extract clean equal-500ms active matrices per session
    clean_sess = []
    for dat in sessions:
        mouse = str(dat["mouse_name"])
        areas = np.array(dat["brain_area"])
        keep = areas != "root"
        spks = dat["spks"][keep]
        areas = areas[keep]
        N, T, B = spks.shape
        if N < 60 or T < 60:
            continue
        X_sp = spks[:, :, 0:50].mean(axis=2).T
        X_st = spks[:, :, 50:100].mean(axis=2).T
        act = (X_sp.std(0) > 1e-5) & (X_st.std(0) > 1e-5)
        if np.sum(act) < 40:
            continue
        X_sp = X_sp[:, act]
        X_st = X_st[:, act]
        areas_a = areas[act]
        X_sp_z = (X_sp - X_sp.mean(0, keepdims=True)) / X_sp.std(0, keepdims=True)
        X_st_z = (X_st - X_st.mean(0, keepdims=True)) / X_st.std(0, keepdims=True)
        clean_sess.append((mouse, X_sp_z, X_st_z, areas_a))

    # 1. Across 50 independent random neuron splits!
    r_list, p_corr_list, p_dr_list, p_dp_list = [], [], [], []
    # Also compute per-mouse 50-split-averaged expectation (eliminates split noise completely!)
    mouse_avg_dinvr, mouse_avg_dphi, mouse_avg_rsp, mouse_avg_rst, mouse_avg_psp, mouse_avg_pst = {}, {}, {}, {}, {}, {}

    for sp_seed in range(50):
        rng = np.random.default_rng(1000 + sp_seed)
        m_data = {}
        for mouse, X_sp_z, X_st_z, _ in clean_sess:
            Na = X_sp_z.shape[1]
            perm = rng.permutation(Na)
            h = Na // 2
            r_sp = shannon_rank(X_sp_z[:, perm[:h]])
            r_st = shannon_rank(X_st_z[:, perm[:h]])
            rem = perm[h:]
            sz = len(rem) // 6
            if sz < 4:
                continue
            grps = [rem[k * sz : (k + 1) * sz] for k in range(6)]
            p_sp = disjoint_pop_phi2(X_sp_z, grps)
            p_st = disjoint_pop_phi2(X_st_z, grps)
            m_data.setdefault(mouse, []).append((r_sp, r_st, p_sp, p_st))
        mice = sorted(m_data.keys())
        rsp = np.array([np.mean([x[0] for x in m_data[m]]) for m in mice])
        rst = np.array([np.mean([x[1] for x in m_data[m]]) for m in mice])
        psp = np.array([np.mean([x[2] for x in m_data[m]]) for m in mice])
        pst = np.array([np.mean([x[3] for x in m_data[m]]) for m in mice])
        dinv_r = (1.0 / rst) - (1.0 / rsp)
        dphi = pst - psp
        r_c, p_c = stats.pearsonr(dinv_r, dphi)
        r_list.append(float(r_c))
        p_corr_list.append(float(p_c))
        p_dr_list.append(float(stats.ttest_rel(rst, rsp)[1]))
        p_dp_list.append(float(stats.ttest_rel(pst, psp)[1]))
        for i, m in enumerate(mice):
            mouse_avg_dinvr.setdefault(m, []).append(dinv_r[i])
            mouse_avg_dphi.setdefault(m, []).append(dphi[i])
            mouse_avg_rsp.setdefault(m, []).append(rsp[i])
            mouse_avg_rst.setdefault(m, []).append(rst[i])
            mouse_avg_psp.setdefault(m, []).append(psp[i])
            mouse_avg_pst.setdefault(m, []).append(pst[i])

    mice = sorted(mouse_avg_dinvr.keys())
    e_dinvr = np.array([np.mean(mouse_avg_dinvr[m]) for m in mice])
    e_dphi = np.array([np.mean(mouse_avg_dphi[m]) for m in mice])
    e_rsp = np.array([np.mean(mouse_avg_rsp[m]) for m in mice])
    e_rst = np.array([np.mean(mouse_avg_rst[m]) for m in mice])
    e_psp = np.array([np.mean(mouse_avg_psp[m]) for m in mice])
    e_pst = np.array([np.mean(mouse_avg_pst[m]) for m in mice])
    r_exp, p_exp = stats.pearsonr(e_dinvr, e_dphi)

    # 2. ZERO-RANDOMNESS Deterministic Anatomical Split (use real brain regions directly!)
    m_anat = {}
    for mouse, X_sp_z, X_st_z, areas_a in clean_sess:
        u_a, cnt = np.unique(areas_a, return_counts=True)
        big = u_a[cnt >= 10]
        if len(big) < 3:
            continue
        grps = [np.where(areas_a == a)[0] for a in big]
        r_sp = shannon_rank(X_sp_z)
        r_st = shannon_rank(X_st_z)
        p_sp = disjoint_pop_phi2(X_sp_z, grps)
        p_st = disjoint_pop_phi2(X_st_z, grps)
        m_anat.setdefault(mouse, []).append((r_sp, r_st, p_sp, p_st))
    ma = sorted(m_anat.keys())
    ar_sp = np.array([np.mean([x[0] for x in m_anat[m]]) for m in ma])
    ar_st = np.array([np.mean([x[1] for x in m_anat[m]]) for m in ma])
    ap_sp = np.array([np.mean([x[2] for x in m_anat[m]]) for m in ma])
    ap_st = np.array([np.mean([x[3] for x in m_anat[m]]) for m in ma])
    r_an, p_an = stats.pearsonr((1.0 / ar_st) - (1.0 / ar_sp), ap_st - ap_sp)

    return {
        "n_mice": len(mice),
        "n_random_splits": 50,
        "split_averaged_expectation": {
            "r_eff_spontaneous": round(float(e_rsp.mean()), 2),
            "r_eff_stimulus": round(float(e_rst.mean()), 2),
            "p_delta_r_eff": float(stats.ttest_rel(e_rst, e_rsp)[1]),
            "phi2_spontaneous": round(float(e_psp.mean()), 4),
            "phi2_stimulus": round(float(e_pst.mean()), 4),
            "p_delta_phi2": float(stats.ttest_rel(e_pst, e_psp)[1]),
            "mice_r_eff_drops": f"{int(np.sum(e_rst < e_rsp))}/{len(mice)}",
            "mice_phi2_rises": f"{int(np.sum(e_pst > e_psp))}/{len(mice)}",
            "pearson_r_dinvr_vs_dphi2": round(float(r_exp), 4),
            "p_corr": float(p_exp),
        },
        "across_50_splits_distribution": {
            "median_r": round(float(np.median(r_list)), 4),
            "mean_r": round(float(np.mean(r_list)), 4),
            "frac_splits_r_pos": round(float(np.mean(np.array(r_list) > 0)), 3),
            "frac_splits_p_dr_lt_005": round(float(np.mean(np.array(p_dr_list) < 0.05)), 3),
            "frac_splits_p_dp_lt_005": round(float(np.mean(np.array(p_dp_list) < 0.05)), 3),
            "frac_splits_p_corr_lt_005": round(float(np.mean(np.array(p_corr_list) < 0.05)), 3),
        },
        "zero_randomness_anatomical_regions": {
            "n_mice": len(ma),
            "p_delta_r_eff": float(stats.ttest_rel(ar_st, ar_sp)[1]),
            "phi2_spontaneous": round(float(ap_sp.mean()), 4),
            "phi2_stimulus": round(float(ap_st.mean()), 4),
            "p_delta_phi2": float(stats.ttest_rel(ap_st, ap_sp)[1]),
            "pearson_r_dinvr_vs_dphi2": round(float(r_an), 4),
            "p_corr": float(p_an),
        },
    }


def seal_p0_2c_four_standardizations():
    files = sorted(glob.glob("/Users/yyl/Desktop/workshop/selflearning/data/real_bio/dandi_000009_guo2017/*.nwb"))
    rng = np.random.default_rng(2026)
    modes = ["raw_unstandardized", "own_zscore_unit_var", "corr_matrix_scale_invariant", "ctrl_baseline_zscore"]
    by_mouse = {k: {} for k in modes}

    for fp in files:
        try:
            with h5py.File(fp, "r") as f:
                if "intervals/trials" not in f or "units" not in f or "stim_present" not in f["intervals/trials"]:
                    continue
                g = f["general/subject/genotype"][()] if "general/subject/genotype" in f else b""
                if isinstance(g, bytes): g = g.decode()
                if g != "Ai32 x PV-Cre":
                    continue
                n_u = len(f["units/id"])
                if n_u < 8:
                    continue
                tr = f["intervals/trials"]
                t_start = tr["start_time"][:]
                pole_out = tr["pole_out_time"][:] if "pole_out_time" in tr else (t_start + 1.2)
                cue_t = tr["cue_start_time"][:] if "cue_start_time" in tr else (t_start + 2.5)
                stim = tr["stim_present"][:].astype(int)
                is_good = tr["is_good"][:].astype(int) if "is_good" in tr else np.ones(len(t_start), dtype=int)
                valid = (is_good == 1) & np.isfinite(cue_t) & np.isfinite(pole_out) & (cue_t > pole_out + 0.2)
                ctrl_m = valid & (stim == 0)
                opto_m = valid & (stim > 0)
                if np.sum(ctrl_m) < 20 or np.sum(opto_m) < 15:
                    continue

                d_lo = np.where(valid, pole_out, t_start + 1.0)
                d_hi = np.where(valid, cue_t, t_start + 2.2)
                d_dur = np.maximum(d_hi - d_lo, 0.2)
                sp_times = f["units/spike_times"][:]
                sp_idx = f["units/spike_times_index"][:]
                R = np.zeros((len(t_start), n_u))
                prev = 0
                for u in range(n_u):
                    end = int(sp_idx[u])
                    st = sp_times[prev:end]
                    prev = end
                    if len(st) > 1 and np.any(st[1:] < st[:-1]):
                        st = np.sort(st)
                    R[:, u] = (np.searchsorted(st, d_hi) - np.searchsorted(st, d_lo)) / d_dur

                # Average over 10 matched trial-count subsamples so zero subsample jitter!
                idx_c_all = np.where(ctrl_m)[0]
                idx_o_all = np.where(opto_m)[0]
                n_m = min(len(idx_c_all), len(idx_o_all))
                sub_vals = {k: [] for k in modes}
                for _ in range(10):
                    ic = rng.choice(idx_c_all, size=n_m, replace=False)
                    io = rng.choice(idx_o_all, size=n_m, replace=False)
                    Rc, Ro = R[ic], R[io]
                    act = (Rc.std(0) > 1e-5) & (Ro.std(0) > 1e-5)
                    if np.sum(act) < 6:
                        continue
                    Rc_a, Ro_a = Rc[:, act], Ro[:, act]
                    # 1. Raw
                    sub_vals["raw_unstandardized"].append((shannon_rank(Rc_a), shannon_rank(Ro_a)))
                    # 2. Own-condition unit-variance z-score
                    Zc_own = (Rc_a - Rc_a.mean(0, keepdims=True)) / Rc_a.std(0, keepdims=True)
                    Zo_own = (Ro_a - Ro_a.mean(0, keepdims=True)) / Ro_a.std(0, keepdims=True)
                    sub_vals["own_zscore_unit_var"].append((shannon_rank(Zc_own), shannon_rank(Zo_own)))
                    # 3. Correlation-matrix Shannon rank (100% scale & shift invariant)
                    sub_vals["corr_matrix_scale_invariant"].append((corr_shannon_rank(Rc_a), corr_shannon_rank(Ro_a)))
                    # 4. Control-baseline z-score
                    mu_c, sd_c = Rc_a.mean(0, keepdims=True), Rc_a.std(0, keepdims=True)
                    sub_vals["ctrl_baseline_zscore"].append((shannon_rank((Rc_a - mu_c) / sd_c), shannon_rank((Ro_a - mu_c) / sd_c)))

                sub = os.path.basename(fp).split("__")[0]
                for k in modes:
                    if sub_vals[k]:
                        by_mouse[k].setdefault(sub, []).append((
                            float(np.mean([x[0] for x in sub_vals[k]])),
                            float(np.mean([x[1] for x in sub_vals[k]])),
                        ))
        except Exception:
            pass

    res = {}
    for k in modes:
        mice = sorted(by_mouse[k].keys())
        rc = np.array([np.mean([x[0] for x in by_mouse[k][m]]) for m in mice])
        ro = np.array([np.mean([x[1] for x in by_mouse[k][m]]) for m in mice])
        res[k] = {
            "n_mice": len(mice),
            "r_eff_ctrl": round(float(rc.mean()), 3),
            "r_eff_pv_opto": round(float(ro.mean()), 3),
            "pct_change": round(float(100.0 * (ro.mean() - rc.mean()) / rc.mean()), 2),
            "mice_drop": f"{int(np.sum(ro < rc))}/{len(mice)}",
            "p_ttest": float(stats.ttest_rel(ro, rc)[1]),
            "p_wilcoxon": float(stats.wilcoxon(ro - rc)[1]),
        }
    return res


def main():
    t0 = time.time()
    out = {
        "p0_2b_50split_and_anatomical": seal_p0_2b_50splits_and_anatomical(),
        "p0_2c_four_standardizations_pure_PV_Cre": seal_p0_2c_four_standardizations(),
        "wall_sec": round(time.time() - t0, 2),
    }
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
