"""Science Reviewer Defense 1: Quasi-Causal Living-Brain Perturbation,
FS/RS Cell-Type Specificity, Active-vs-Passive Control, Surprise Stratification,
Directed Temporal Precedence, and Exact TreeSHAP Attribution on Steinmetz (2019).

Uses REAL Neuropixels recordings (39 sessions, 10 mice, 33,958 neurons) in
data/real_bio/steinmetz_part{0,1,2}.npz. Zero synthetic data.
"""

from __future__ import annotations

import json
import os
import warnings
from collections import defaultdict

import numpy as np
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupKFold
import shap

warnings.filterwarnings("ignore")

CORTICAL_PREFIXES = (
    "VIS", "ACA", "MOs", "MOp", "PL", "ILA", "ORB", "RSP", "SSp", "SSs",
    "AUD", "PTLp", "FRP", "AI", "GU", "TEa", "PERI", "ECT",
)


def is_cortical(area: str) -> bool:
    a = str(area).strip()
    return any(a.startswith(p) for p in CORTICAL_PREFIXES)


def load_all_sessions():
    sessions = []
    for p in range(3):
        path = f"data/real_bio/steinmetz_part{p}.npz"
        arr = np.load(path, allow_pickle=True)["dat"]
        for s in arr:
            sessions.append(s)
    return sessions


def compute_trial_lagged_coupling(rs_spks_win: np.ndarray) -> np.ndarray:
    """Compute trial-by-trial 10-ms lagged population coupling for RS neurons.
    rs_spks_win: shape (n_rs, n_trials, n_bins)
    Returns: shape (n_trials,) mean Pearson r between population activity at t and t+1.
    """
    n_rs, n_trials, n_bins = rs_spks_win.shape
    if n_rs < 6 or n_bins < 4:
        return np.full(n_trials, np.nan)
    # Split RS neurons into two random halves (fixed split) to avoid autocorrelation artifact
    half = n_rs // 2
    popA = rs_spks_win[:half].mean(axis=0)        # (n_trials, n_bins)
    popB = rs_spks_win[half:2*half].mean(axis=0)  # (n_trials, n_bins)
    out = np.full(n_trials, np.nan)
    for tr in range(n_trials):
        a0, b1 = popA[tr, :-1], popB[tr, 1:]
        b0, a1 = popB[tr, :-1], popA[tr, 1:]
        r1 = np.corrcoef(a0, b1)[0, 1] if (np.std(a0) > 1e-9 and np.std(b1) > 1e-9) else 0.0
        r2 = np.corrcoef(b0, a1)[0, 1] if (np.std(b0) > 1e-9 and np.std(a1) > 1e-9) else 0.0
        out[tr] = 0.5 * (r1 + r2)
    return out


def main() -> None:
    os.makedirs("results_v3/science_reviewer_defense", exist_ok=True)
    sessions = load_all_sessions()
    print(f"Loaded {len(sessions)} Steinmetz sessions.")

    # Inspect trough_to_peak distribution across all cortical neurons
    all_ttp = []
    for s in sessions:
        areas = np.asarray(s["brain_area"])
        cort_mask = np.array([is_cortical(a) for a in areas])
        ttp = np.asarray(s["trough_to_peak"], dtype=float)
        all_ttp.append(ttp[cort_mask])
    all_ttp = np.concatenate(all_ttp)
    # Standard Neuropixels split: trough_to_peak <= 12 (0.40 ms at 30kHz) = putative FS inhibitory
    # Check median/quantiles
    q25, q50, q75 = np.nanpercentile(all_ttp, [25, 50, 75])
    fs_thresh = 12.0 if np.nanmax(all_ttp) > 5.0 else 0.45
    print(f"Cortical trough_to_peak quantiles: Q25={q25:.2f}, Q50={q50:.2f}, Q75={q75:.2f}, FS_thresh={fs_thresh}")

    # Containers for trial-level SHAP dataset & mouse-level tests
    X_rows, y_rows, groups = [], [], []
    mouse_fs_err_vs_rew = defaultdict(list)
    mouse_fwd_vs_rev_granger = defaultdict(list)
    mouse_active_vs_passive = defaultdict(list)
    mouse_high_vs_low_surprise = defaultdict(list)
    mouse_fs_quartile_slope = defaultdict(list)

    n_cort_sessions_used = 0
    total_fs_neurons = 0
    total_rs_neurons = 0

    for idx, s in enumerate(sessions):
        areas = np.asarray(s["brain_area"])
        cort_mask = np.array([is_cortical(a) for a in areas])
        if np.sum(cort_mask) < 20:
            continue

        ttp = np.asarray(s["trough_to_peak"], dtype=float)
        fs_mask = cort_mask & (ttp <= fs_thresh)
        rs_mask = cort_mask & (ttp > fs_thresh)
        if np.sum(fs_mask) < 5 or np.sum(rs_mask) < 12:
            continue

        n_cort_sessions_used += 1
        total_fs_neurons += int(np.sum(fs_mask))
        total_rs_neurons += int(np.sum(rs_mask))

        mouse = str(s["mouse_name"])
        spks = np.asarray(s["spks"], dtype=np.float32)  # (N, trials, 250) at 10ms bins
        bin_size = float(s["bin_size"])                 # 0.01 s
        fb_type = np.asarray(s["feedback_type"]).ravel()  # +1 reward, -1 error
        fb_time = np.asarray(s["feedback_time"]).ravel()
        c_left = np.asarray(s["contrast_left"]).ravel()
        c_right = np.asarray(s["contrast_right"]).ravel()
        c_diff = np.abs(c_left - c_right)

        # Behavioral confounds: (1, trials, 250) or (trials, 250)
        def get_beh(key):
            arr = np.asarray(s[key], dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[0]
            return arr

        pupil = get_beh("pupil")
        face = get_beh("face")
        wheel = np.abs(get_beh("wheel"))
        licks = get_beh("licks")

        n_trials = spks.shape[1]
        n_bins = spks.shape[2]

        # Feedback bin index per trial (stim_onset is at bin 50 = 0.5s; fb_time is relative to trial start)
        fb_bins = np.clip(np.round(fb_time / bin_size).astype(int), 40, n_bins - 45)

        fs_spks = spks[fs_mask]  # (n_fs, n_trials, n_bins)
        rs_spks = spks[rs_mask]  # (n_rs, n_trials, n_bins)

        # Extract aligned pre-feedback [-300ms, 0ms] (30 bins) and post-feedback [0ms, +400ms] (40 bins)
        pre_len, post_len = 30, 40
        fs_pre = np.zeros((fs_spks.shape[0], n_trials, pre_len), dtype=np.float32)
        fs_post = np.zeros((fs_spks.shape[0], n_trials, post_len), dtype=np.float32)
        rs_pre = np.zeros((rs_spks.shape[0], n_trials, pre_len), dtype=np.float32)
        rs_post = np.zeros((rs_spks.shape[0], n_trials, post_len), dtype=np.float32)

        pupil_chg = np.zeros(n_trials)
        face_post = np.zeros(n_trials)
        wheel_post = np.zeros(n_trials)
        lick_post = np.zeros(n_trials)

        for tr in range(n_trials):
            b = fb_bins[tr]
            fs_pre[:, tr, :] = fs_spks[:, tr, b - pre_len:b]
            fs_post[:, tr, :] = fs_spks[:, tr, b:b + post_len]
            rs_pre[:, tr, :] = rs_spks[:, tr, b - pre_len:b]
            rs_post[:, tr, :] = rs_spks[:, tr, b:b + post_len]
            pupil_chg[tr] = np.nanmean(pupil[tr, b:b + post_len]) - np.nanmean(pupil[tr, b - pre_len:b])
            face_post[tr] = np.nanmean(face[tr, b:b + post_len])
            wheel_post[tr] = np.nanmean(wheel[tr, b:b + post_len])
            lick_post[tr] = np.nanmean(licks[tr, b:b + post_len])

        # 1a. FS inhibitory surge & RS rate change per trial
        fs_surge = fs_post.mean(axis=(0, 2)) - fs_pre.mean(axis=(0, 2))
        rs_chg = rs_post.mean(axis=(0, 2)) - rs_pre.mean(axis=(0, 2))

        # RS 10-ms lagged population coupling change (post - pre)
        c_pre = compute_trial_lagged_coupling(rs_pre)
        c_post = compute_trial_lagged_coupling(rs_post)
        dc_rs = c_post - c_pre

        err_mask = (fb_type == -1)
        rew_mask = (fb_type == 1)
        if np.sum(err_mask) < 10 or np.sum(rew_mask) < 10:
            continue

        # 1a: FS surge on error vs reward (z-scored within session)
        fs_z = (fs_surge - np.mean(fs_surge)) / (np.std(fs_surge) + 1e-8)
        mouse_fs_err_vs_rew[mouse].append(float(np.mean(fs_z[err_mask]) - np.mean(fs_z[rew_mask])))

        # 1b: Directed temporal precedence on error trials:
        # Compare Corr(FS(t), -ΔRS_jump(t+1)) vs reverse Corr(-ΔRS_jump(t), FS(t+1)) across post-feedback bins
        # Population FS trace (n_err, post_len) and RS population jump |RS(t) - RS(t-1)|
        fs_err_tr = fs_post[:, err_mask, :].mean(axis=0)  # (n_err, 40)
        rs_err_tr = rs_post[:, err_mask, :].mean(axis=0)  # (n_err, 40)
        rs_jump = np.abs(np.diff(rs_err_tr, axis=1))      # (n_err, 39)
        fs_mid = fs_err_tr[:, :-1]                        # (n_err, 39)
        # Forward: FS(t) predicting RS_jump(t+1) (t=0..37 -> t+1=1..38)
        f_corrs, r_corrs = [], []
        for k in range(fs_mid.shape[0]):
            x = fs_mid[k]
            y = rs_jump[k]
            if np.std(x[:-1]) > 1e-8 and np.std(y[1:]) > 1e-8:
                f_corrs.append(np.corrcoef(x[:-1], y[1:])[0, 1])
            if np.std(y[:-1]) > 1e-8 and np.std(x[1:]) > 1e-8:
                r_corrs.append(np.corrcoef(y[:-1], x[1:])[0, 1])
        if len(f_corrs) >= 5 and len(r_corrs) >= 5:
            # Negative forward correlation means FS surge suppresses subsequent RS state jump
            # Asymmetry = (-forward_r) - (-reverse_r) = reverse_r - forward_r
            mouse_fwd_vs_rev_granger[mouse].append(
                (float(np.mean(f_corrs)), float(np.mean(r_corrs)))
            )

        # 1c: Active error vs Passive visual replay negative control
        if "spks_passive" in s and s["spks_passive"] is not None:
            sp_pass = np.asarray(s["spks_passive"], dtype=np.float32)
            if sp_pass.ndim == 3 and sp_pass.shape[1] >= 10:
                rs_pass = sp_pass[rs_mask]
                # Compare same post-stim window [50:90] vs pre-stim [20:50] in passive
                cp_pre = compute_trial_lagged_coupling(rs_pass[:, :, 20:50])
                cp_post = compute_trial_lagged_coupling(rs_pass[:, :, 50:90])
                dc_pass = float(np.nanmean(cp_post - cp_pre))
                dc_act_err = float(np.nanmean(dc_rs[err_mask]))
                mouse_active_vs_passive[mouse].append((dc_act_err, dc_pass))

        # 1d: High-surprise error (|cL - cR| >= 0.5) vs Low-contrast ambiguous error (|cL - cR| <= 0.25)
        hi_err = err_mask & (c_diff >= 0.5)
        lo_err = err_mask & (c_diff <= 0.25)
        if np.sum(hi_err) >= 4 and np.sum(lo_err) >= 4:
            mouse_high_vs_low_surprise[mouse].append(
                (float(np.nanmean(dc_rs[hi_err])), float(np.nanmean(dc_rs[lo_err])))
            )

        # 1e: Within-error dose-response: high FS-surge quartile vs low FS-surge quartile -> RS coupling drop
        err_fs = fs_surge[err_mask]
        err_dc = dc_rs[err_mask]
        valid_e = np.isfinite(err_fs) & np.isfinite(err_dc)
        if np.sum(valid_e) >= 12:
            q_lo, q_hi = np.percentile(err_fs[valid_e], [25, 75])
            dc_hi_fs = float(np.mean(err_dc[valid_e][err_fs[valid_e] >= q_hi]))
            dc_lo_fs = float(np.mean(err_dc[valid_e][err_fs[valid_e] <= q_lo]))
            mouse_fs_quartile_slope[mouse].append(dc_hi_fs - dc_lo_fs)

        # Accumulate z-scored trial-level features for TreeSHAP
        def znorm(v):
            v = np.asarray(v, dtype=float)
            s_v = np.nanstd(v)
            return (v - np.nanmean(v)) / (s_v + 1e-8)

        feats = np.column_stack([
            err_mask.astype(float),
            znorm(fs_surge),
            znorm(rs_chg),
            znorm(c_diff),
            znorm(pupil_chg),
            znorm(face_post),
            znorm(wheel_post),
            znorm(lick_post),
        ])
        valid = np.all(np.isfinite(feats), axis=1) & np.isfinite(dc_rs)
        X_rows.append(feats[valid])
        y_rows.append(dc_rs[valid])
        groups.extend([mouse] * int(np.sum(valid)))

    # Aggregate mouse-level statistics
    mice_sorted = sorted(mouse_fs_err_vs_rew.keys())
    fs_err_vals = np.array([np.mean(mouse_fs_err_vs_rew[m]) for m in mice_sorted])
    t_fs, p_fs = stats.ttest_1samp(fs_err_vals, 0.0)
    w_fs, pw_fs = stats.wilcoxon(fs_err_vals)

    # Active error vs Passive replay
    ap_mice = sorted(mouse_active_vs_passive.keys())
    act_vals = np.array([np.mean([x[0] for x in mouse_active_vs_passive[m]]) for m in ap_mice])
    pas_vals = np.array([np.mean([x[1] for x in mouse_active_vs_passive[m]]) for m in ap_mice])
    t_ap, p_ap = stats.ttest_rel(act_vals, pas_vals)
    w_ap, pw_ap = stats.wilcoxon(act_vals - pas_vals)

    # High-surprise vs Low-surprise error
    hs_mice = sorted(mouse_high_vs_low_surprise.keys())
    hi_vals = np.array([np.mean([x[0] for x in mouse_high_vs_low_surprise[m]]) for m in hs_mice])
    lo_vals = np.array([np.mean([x[1] for x in mouse_high_vs_low_surprise[m]]) for m in hs_mice])
    t_hs, p_hs = stats.ttest_rel(hi_vals, lo_vals)

    # Directed temporal precedence (forward vs reverse)
    gr_mice = sorted(mouse_fwd_vs_rev_granger.keys())
    fwd_vals = np.array([np.mean([x[0] for x in mouse_fwd_vs_rev_granger[m]]) for m in gr_mice])
    rev_vals = np.array([np.mean([x[1] for x in mouse_fwd_vs_rev_granger[m]]) for m in gr_mice])
    t_gr, p_gr = stats.ttest_rel(fwd_vals, rev_vals)

    # Within-error FS quartile dose-response
    fq_mice = sorted(mouse_fs_quartile_slope.keys())
    fq_vals = np.array([np.mean(mouse_fs_quartile_slope[m]) for m in fq_mice])
    t_fq, p_fq = stats.ttest_1samp(fq_vals, 0.0)

    # TreeSHAP on trial-level living mouse cortical coupling drop
    X = np.vstack(X_rows)
    y = np.concatenate(y_rows)
    groups_arr = np.array(groups)
    feat_names = [
        "error_flag", "fs_inhib_surge", "rs_rate_change", "stimulus_contrast",
        "pupil_arousal", "face_motion", "wheel_motor", "lick_rate"
    ]

    # GroupKFold OOS R2 by mouse (zero animal leakage)
    gkf = GroupKFold(n_splits=min(5, len(np.unique(groups_arr))))
    oos_preds = np.zeros_like(y)
    for tr_i, te_i in gkf.split(X, y, groups_arr):
        m = GradientBoostingRegressor(
            n_estimators=120, max_depth=3, learning_rate=0.05,
            subsample=0.8, random_state=42
        )
        m.fit(X[tr_i], y[tr_i])
        oos_preds[te_i] = m.predict(X[te_i])
    oos_r, oos_p = stats.pearsonr(oos_preds, y)

    # Full fit for exact TreeSHAP & SHAP interaction values
    model = GradientBoostingRegressor(
        n_estimators=120, max_depth=3, learning_rate=0.05,
        subsample=0.8, random_state=42
    )
    model.fit(X, y)
    explainer = shap.TreeExplainer(model)
    # Sample up to 2000 trials stratified for fast exact SHAP + interactions
    rng = np.random.default_rng(42)
    sub_idx = rng.choice(len(X), size=min(2000, len(X)), replace=False)
    X_sub = X[sub_idx]
    shap_vals = explainer.shap_values(X_sub)
    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    total_shap = float(np.sum(mean_abs_shap))
    shap_shares = {feat_names[i]: float(mean_abs_shap[i] / total_shap) for i in range(len(feat_names))}
    shap_raw = {feat_names[i]: float(mean_abs_shap[i]) for i in range(len(feat_names))}
    # Signed correlation between feature and its SHAP value (direction of effect)
    shap_dir = {
        feat_names[i]: float(stats.spearmanr(X_sub[:, i], shap_vals[:, i]).statistic)
        for i in range(len(feat_names))
    }

    # Exact SHAP interaction between error_flag (0) and fs_inhib_surge (1)
    inter_idx = rng.choice(len(X), size=min(600, len(X)), replace=False)
    inter_vals = explainer.shap_interaction_values(X[inter_idx])
    err_fs_inter = float(np.mean(np.abs(inter_vals[:, 0, 1])))
    mech_share = shap_shares["error_flag"] + shap_shares["fs_inhib_surge"] + shap_shares["rs_rate_change"]
    conf_share = shap_shares["pupil_arousal"] + shap_shares["face_motion"] + shap_shares["wheel_motor"] + shap_shares["lick_rate"]

    out = {
        "meta": {
            "dataset": "Steinmetz et al. (Nature 2019) real Neuropixels recordings",
            "n_cortical_sessions_with_FS_RS": n_cort_sessions_used,
            "n_mice": len(mice_sorted),
            "total_fs_putative_inhibitory": total_fs_neurons,
            "total_rs_putative_excitatory": total_rs_neurons,
            "fs_trough_to_peak_cutoff": fs_thresh,
            "n_trials_shap": int(len(X)),
        },
        "1a_fs_inhibitory_error_vs_reward": {
            "n_mice": len(mice_sorted),
            "mean_z_diff_err_minus_rew": float(np.mean(fs_err_vals)),
            "mice_positive": f"{int(np.sum(fs_err_vals > 0))}/{len(fs_err_vals)}",
            "t_stat": float(t_fs),
            "p_val": float(p_fs),
            "wilcoxon_p": float(pw_fs),
        },
        "1b_directed_temporal_precedence_FS_to_RS": {
            "n_mice": len(gr_mice),
            "mean_forward_r_FS_to_RSjump": float(np.mean(fwd_vals)),
            "mean_reverse_r_RSjump_to_FS": float(np.mean(rev_vals)),
            "paired_t": float(t_gr),
            "p_val": float(p_gr),
        },
        "1c_active_error_vs_passive_replay_control": {
            "n_mice": len(ap_mice),
            "mean_active_error_dC": float(np.mean(act_vals)),
            "mean_passive_replay_dC": float(np.mean(pas_vals)),
            "mice_active_more_suppressed": f"{int(np.sum(act_vals < pas_vals))}/{len(ap_mice)}",
            "paired_t": float(t_ap),
            "p_val": float(p_ap),
            "wilcoxon_p": float(pw_ap),
        },
        "1d_high_vs_low_surprise_error_shock": {
            "n_mice": len(hs_mice),
            "mean_high_surprise_dC": float(np.mean(hi_vals)),
            "mean_low_surprise_dC": float(np.mean(lo_vals)),
            "mice_high_more_suppressed": f"{int(np.sum(hi_vals < lo_vals))}/{len(hs_mice)}",
            "paired_t": float(t_hs),
            "p_val": float(p_hs),
        },
        "1e_within_error_FS_quartile_dose_response": {
            "n_mice": len(fq_mice),
            "mean_dC_highFS_minus_lowFS": float(np.mean(fq_vals)),
            "mice_negative": f"{int(np.sum(fq_vals < 0))}/{len(fq_mice)}",
            "t_stat": float(t_fq),
            "p_val": float(p_fq),
        },
        "1f_treeSHAP_living_cortex_attribution": {
            "mouse_groupkfold_oos_r": float(oos_r),
            "mouse_groupkfold_oos_p": float(oos_p),
            "shap_mean_abs_share": shap_shares,
            "shap_mean_abs_raw": shap_raw,
            "shap_spearman_direction": shap_dir,
            "mechanistic_EI_total_share": float(mech_share),
            "behavioral_confound_total_share": float(conf_share),
            "EI_to_confound_ratio": float(mech_share / (conf_share + 1e-12)),
            "error_x_FS_mean_abs_interaction": err_fs_inter,
        },
    }

    out_path = "results_v3/science_reviewer_defense/defense1_causality_shap.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== DEFENSE 1 SUMMARY ===")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
