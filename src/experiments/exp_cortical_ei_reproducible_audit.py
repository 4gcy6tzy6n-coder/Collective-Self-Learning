"""Reproducible Cortical E/I Feedback Audit + Matched-Lick Stratified Analysis (Steinmetz Nature 2019).

Archives 100% reproducible code and per-session records for:
  1. Unadjusted & Covariate-Adjusted (licks, wheel, pupil, pre-baseline, firing rates)
     analyses of cortical fast-spiking inhibitory fraction I/(I+E) and 10-ms lagged
     I(t) -> E(t+10ms) coupling across 21 cortical sessions (8 independent mice).
  2. Matched-Lick Stratified Comparison (Error vs Reward strictly within Lick-Present trials
     and strictly within Lick-Absent trials), testing feedback effects under matched licking!
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression

ALL_CTX = (
    "ACA", "PL", "ILA", "ORB", "MO", "VIS", "SS", "AUD",
    "RSP", "PTL", "FRP", "AI", "GU", "TEa", "PERI", "ECT",
)


def summarize_vec(sess_vals: List[float], mouse_dict: Dict[str, List[float]]) -> Dict[str, Any]:
    s_arr = np.array(sess_vals, dtype=float)
    m_arr = np.array([np.mean(v) for v in mouse_dict.values()], dtype=float)
    _, ps = stats.ttest_1samp(s_arr, 0.0) if len(s_arr) > 1 else (0.0, 1.0)
    _, pm = stats.ttest_1samp(m_arr, 0.0) if len(m_arr) > 1 else (0.0, 1.0)
    try:
        _, wm = stats.wilcoxon(m_arr) if len(m_arr) > 1 else (0.0, 1.0)
    except ValueError:
        wm = 1.0
    se_m = float(np.std(m_arr, ddof=1) / np.sqrt(len(m_arr))) if len(m_arr) > 1 else 0.0
    ci95 = stats.t.interval(0.95, len(m_arr) - 1, loc=float(m_arr.mean()), scale=se_m) if se_m > 1e-12 else (float(m_arr.mean()), float(m_arr.mean()))
    return {
        "n_sessions": int(len(s_arr)),
        "n_mice": int(len(m_arr)),
        "session_mean": float(s_arr.mean()) if len(s_arr) else float("nan"),
        "session_p": float(ps),
        "mouse_mean": float(m_arr.mean()) if len(m_arr) else float("nan"),
        "mouse_ci95": [float(ci95[0]), float(ci95[1])],
        "mouse_p": float(pm),
        "mouse_wilcoxon_p": float(wm),
        "mice_positive": int((m_arr > 0).sum()),
        "mice_negative": int((m_arr < 0).sum()),
    }


def main() -> None:
    all_dat = []
    for fn in ["steinmetz_part0.npz", "steinmetz_part1.npz", "steinmetz_part2.npz"]:
        all_dat.extend(list(np.load(f"data/real_bio/{fn}", allow_pickle=True)["dat"]))

    per_session: List[Dict[str, Any]] = []
    # Collectors
    unadj_rat_s, unadj_rat_m = [], defaultdict(list)
    adj_rat_s, adj_rat_m = [], defaultdict(list)
    unadj_lag_s, unadj_lag_m = [], defaultdict(list)
    adj_lag_s, adj_lag_m = [], defaultdict(list)
    # Matched-lick stratified collectors (Lick-Present & Lick-Absent)
    lick1_rat_s, lick1_rat_m = [], defaultdict(list)
    lick0_rat_s, lick0_rat_m = [], defaultdict(list)
    lick1_lag_s, lick1_lag_m = [], defaultdict(list)
    lick0_lag_s, lick0_lag_m = [], defaultdict(list)

    for si, s in enumerate(all_dat):
        spks = s["spks"].astype(np.float32)
        areas = np.array([str(a) for a in s["brain_area"]])
        fb = s["feedback_type"].astype(float)
        fb_t = np.array(s["feedback_time"]).reshape(-1).astype(float)
        ttp = s["trough_to_peak"].astype(float)
        wheel = np.abs(s["wheel"].astype(np.float32)).reshape(spks.shape[1], spks.shape[2])
        licks = s["licks"].astype(np.float32).reshape(spks.shape[1], spks.shape[2])
        pupil = s["pupil"].astype(np.float32)[0] if s["pupil"].ndim == 3 else s["pupil"].astype(np.float32)
        mname = str(s["mouse_name"])

        idx = np.where([any(a.startswith(p) for p in ALL_CTX) for a in areas])[0]
        i_idx = idx[ttp[idx] <= 12]
        e_idx = idx[ttp[idx] >= 16]
        if len(i_idx) < 5 or len(e_idx) < 15:
            continue

        n_tr = spks.shape[1]
        stim_onset = float(s["stim_onset"])
        bin_size = float(s["bin_size"])
        X_rat, y_rat = [], []
        X_lag, y_lag = [], []
        err_rats, rew_rats, err_lags, rew_lags = [], [], [], []
        # Matched-lick buckets: (is_err, has_lick)
        strat_rat = {(1, 1): [], (0, 1): [], (1, 0): [], (0, 0): []}
        strat_lag = {(1, 1): [], (0, 1): [], (1, 0): [], (0, 0): []}

        for t in range(n_tr):
            # Exact Steinmetz time coordinate: spks starts at -stim_onset (-0.5s); fb_t is relative to stim_onset!
            b0 = int(np.ceil((fb_t[t] + stim_onset) / bin_size))
            if b0 < 40 or b0 + 40 > spks.shape[2]:
                continue
            i_pre_ts = spks[i_idx, t, b0 - 40 : b0].mean(axis=0)
            e_pre_ts = spks[e_idx, t, b0 - 40 : b0].mean(axis=0)
            i_post_ts = spks[i_idx, t, b0 : b0 + 40].mean(axis=0)
            e_post_ts = spks[e_idx, t, b0 : b0 + 40].mean(axis=0)

            ip, ep = float(i_post_ts.mean()), float(e_post_ts.mean())
            ipre, epre = float(i_pre_ts.mean()), float(e_pre_ts.mean())
            if ip + ep < 1e-6 or ipre + epre < 1e-6:
                continue

            is_err = 1 if fb[t] < 0 else 0
            l_sum = float(licks[t, b0 : b0 + 40].sum())
            has_lick = 1 if l_sum > 0 else 0
            l_mean = float(licks[t, b0 : b0 + 40].mean())
            w_mean = float(wheel[t, b0 : b0 + 40].mean())
            p_mean = float(pupil[t, b0 : b0 + 40].mean()) if pupil.shape == (n_tr, spks.shape[2]) else 0.0

            rat_post = ip / (ip + ep + 1e-8)
            rat_pre = ipre / (ipre + epre + 1e-8)
            X_rat.append([float(is_err), rat_pre, l_mean, w_mean, p_mean])
            y_rat.append(rat_post)
            (err_rats if is_err else rew_rats).append(rat_post)
            strat_rat[(is_err, has_lick)].append(rat_post)

            if i_pre_ts[:-1].std() >= 1e-6 and e_pre_ts[1:].std() >= 1e-6 and i_post_ts[:-1].std() >= 1e-6 and e_post_ts[1:].std() >= 1e-6:
                c_pre = float(np.corrcoef(i_pre_ts[:-1], e_pre_ts[1:])[0, 1])
                c_post = float(np.corrcoef(i_post_ts[:-1], e_post_ts[1:])[0, 1])
                X_lag.append([float(is_err), c_pre, ip, ep, l_mean, w_mean, p_mean, float(e_pre_ts.std())])
                y_lag.append(c_post)
                (err_lags if is_err else rew_lags).append(c_post)
                strat_lag[(is_err, has_lick)].append(c_post)

        if len(X_rat) < 40 or len(X_lag) < 40 or len(err_rats) < 10 or len(rew_rats) < 10:
            continue

        def _fit_beta0(Xr: List[List[float]], yr: List[float]) -> float:
            X = np.array(Xr, dtype=float)
            for c in range(1, X.shape[1]):
                if X[:, c].std() > 1e-8:
                    X[:, c] = (X[:, c] - X[:, c].mean()) / X[:, c].std()
            return float(LinearRegression().fit(X, np.array(yr, dtype=float)).coef_[0])

        u_rat_d = float(np.mean(err_rats) - np.mean(rew_rats))
        a_rat_b = _fit_beta0(X_rat, y_rat)
        u_lag_d = float(np.mean(err_lags) - np.mean(rew_lags))
        a_lag_b = _fit_beta0(X_lag, y_lag)

        unadj_rat_s.append(u_rat_d); unadj_rat_m[mname].append(u_rat_d)
        adj_rat_s.append(a_rat_b); adj_rat_m[mname].append(a_rat_b)
        unadj_lag_s.append(u_lag_d); unadj_lag_m[mname].append(u_lag_d)
        adj_lag_s.append(a_lag_b); adj_lag_m[mname].append(a_lag_b)

        rec_sess: Dict[str, Any] = {
            "session_idx": int(si), "mouse": mname, "n_fs_i": int(len(i_idx)), "n_rs_e": int(len(e_idx)),
            "n_valid_trials": int(len(X_rat)),
            "unadj_i_over_ie_diff": u_rat_d, "adj_i_over_ie_beta": a_rat_b,
            "unadj_10ms_ie_lag_diff": u_lag_d, "adj_10ms_ie_lag_beta": a_lag_b,
        }
        # Matched-lick strata (require >= 5 trials per cell)
        if len(strat_rat[(1, 1)]) >= 5 and len(strat_rat[(0, 1)]) >= 5:
            d1 = float(np.mean(strat_rat[(1, 1)]) - np.mean(strat_rat[(0, 1)]))
            lick1_rat_s.append(d1); lick1_rat_m[mname].append(d1)
            rec_sess["matched_lick1_i_over_ie_diff"] = d1
        if len(strat_rat[(1, 0)]) >= 5 and len(strat_rat[(0, 0)]) >= 5:
            d0 = float(np.mean(strat_rat[(1, 0)]) - np.mean(strat_rat[(0, 0)]))
            lick0_rat_s.append(d0); lick0_rat_m[mname].append(d0)
            rec_sess["matched_lick0_i_over_ie_diff"] = d0
        if len(strat_lag[(1, 1)]) >= 5 and len(strat_lag[(0, 1)]) >= 5:
            dl1 = float(np.mean(strat_lag[(1, 1)]) - np.mean(strat_lag[(0, 1)]))
            lick1_lag_s.append(dl1); lick1_lag_m[mname].append(dl1)
            rec_sess["matched_lick1_10ms_lag_diff"] = dl1
        if len(strat_lag[(1, 0)]) >= 5 and len(strat_lag[(0, 0)]) >= 5:
            dl0 = float(np.mean(strat_lag[(1, 0)]) - np.mean(strat_lag[(0, 0)]))
            lick0_lag_s.append(dl0); lick0_lag_m[mname].append(dl0)
            rec_sess["matched_lick0_10ms_lag_diff"] = dl0

        per_session.append(rec_sess)

    # Formal lick-stratum interaction test on sessions with BOTH strata
    inter_s, inter_m = [], defaultdict(list)
    for r in per_session:
        if "matched_lick1_10ms_lag_diff" in r and "matched_lick0_10ms_lag_diff" in r:
            d_int = float(r["matched_lick1_10ms_lag_diff"] - r["matched_lick0_10ms_lag_diff"])
            inter_s.append(d_int); inter_m[r["mouse"]].append(d_int)

    out = {
        "script": "metaphase_v3/exp_cortical_ei_reproducible_audit.py",
        "window_ms": "0 to +400 ms strictly aligned to (feedback_time + stim_onset) / bin_size",
        "unadjusted_i_over_ie": summarize_vec(unadj_rat_s, unadj_rat_m),
        "adjusted_i_over_ie": summarize_vec(adj_rat_s, adj_rat_m),
        "unadjusted_10ms_ie_coupling": summarize_vec(unadj_lag_s, unadj_lag_m),
        "adjusted_10ms_ie_coupling": summarize_vec(adj_lag_s, adj_lag_m),
        "matched_lick_present_i_over_ie": summarize_vec(lick1_rat_s, lick1_rat_m),
        "matched_lick_absent_i_over_ie": summarize_vec(lick0_rat_s, lick0_rat_m),
        "matched_lick_present_10ms_coupling": summarize_vec(lick1_lag_s, lick1_lag_m),
        "matched_lick_absent_10ms_coupling": summarize_vec(lick0_lag_s, lick0_lag_m),
        "lick_stratum_interaction_10ms_coupling": summarize_vec(inter_s, inter_m),
        "per_session_records": per_session,
    }
    os.makedirs("results_v3", exist_ok=True)
    out_path = "results_v3/real_cortical_ei_controlled_coupling.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"Saved complete reproducible cortical E/I audit -> {out_path}")
    for k in [
        "unadjusted_i_over_ie", "adjusted_i_over_ie",
        "unadjusted_10ms_ie_coupling", "adjusted_10ms_ie_coupling",
        "matched_lick_present_i_over_ie", "matched_lick_absent_i_over_ie",
        "matched_lick_present_10ms_coupling", "matched_lick_absent_10ms_coupling",
    ]:
        v = out[k]
        print(f"  {k:36s}: n_s={v['n_sessions']:2d} n_m={v['n_mice']} | sess={v['session_mean']:+.4f} (p={v['session_p']:.4f}) | mouse={v['mouse_mean']:+.4f} (p={v['mouse_p']:.4f})")


if __name__ == "__main__":
    main()
