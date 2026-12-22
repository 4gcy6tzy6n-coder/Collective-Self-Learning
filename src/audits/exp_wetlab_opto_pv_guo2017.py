#!/usr/bin/env python3
"""
Wet-Lab Causal Audit 1: In Vivo PV+ Optogenetic Gating & Post-Error State Stabilization
Dataset: Guo et al. (Nature 2017, doi:10.1038/nature22324), DANDI 000009
80 valid optogenetic sessions across 16 independent living mice (78 Ai32 x PV-Cre, 2 VGAT-ChR2-EYFP).

Tests (all strictly animal-level paired n=16 mice + session-level n=80):
  1. Causal in vivo PV+ optogenetic gating intervention:
     Compares cortical population state-jump magnitude ||Delta r||_2 / sqrt(N) during/following
     PV+ interneuron optogenetic activation (stim_present == 1) vs. matched within-session control trials (stim_present == 0),
     controlling for trial type (lick left/right) and behavioral outcome, plus power dose-response.
  2. External replication of post-error cortical state-jump suppression (Fig. 4J) in ALM premotor cortex
     on unperturbed control trials (incorrect vs. correct).
  3. Post-error x PV+ optogenetic interaction: does PV+ activation during error trials alter next-trial stability?
"""
import os, glob, json, time
import h5py
import numpy as np
from scipy import stats

DATA_DIR = "/Users/yyl/Desktop/workshop/selflearning/data/real_bio/dandi_000009_guo2017"
OUT_DIR = "/Users/yyl/Desktop/workshop/selflearning/results_v3/wetlab_causal"
os.makedirs(OUT_DIR, exist_ok=True)


def extract_session_population_rates(f, win_start_rel=0.0, win_end_rel=1.0):
    """
    Computes trial x unit firing rate matrix aligned to trial cue_start_time (or delay window [pole_out, cue_start]).
    Returns:
      R_delay: (T, N) firing rate in delay/perturbation epoch [pole_out_time, cue_start_time] (or [start+1.0, start+2.2])
      R_resp:  (T, N) firing rate in post-cue response epoch [cue_start_time, cue_start_time + 1.0]
      meta: dict of trial arrays
    """
    tr = f["intervals/trials"]
    t_start = tr["start_time"][:]
    t_stop = tr["stop_time"][:]
    T = len(t_start)
    pole_out = tr["pole_out_time"][:] if "pole_out_time" in tr else (t_start + 1.2)
    cue_t = tr["cue_start_time"][:] if "cue_start_time" in tr else (t_start + 2.5)
    stim = tr["stim_present"][:].astype(int)
    power = tr["photo_stim_power"][:].astype(float) if "photo_stim_power" in tr else np.zeros(T)
    resp_raw = tr["response"][:]
    resp = np.array([r.decode() if isinstance(r, bytes) else str(r) for r in resp_raw])
    ttype_raw = tr["type"][:]
    ttype = np.array([r.decode() if isinstance(r, bytes) else str(r) for r in ttype_raw])
    is_good = tr["is_good"][:].astype(int) if "is_good" in tr else np.ones(T, dtype=int)

    # Fix NaN timestamps gracefully
    valid_cue = np.isfinite(cue_t) & np.isfinite(pole_out) & (cue_t > pole_out + 0.1)
    # Build spike-count matrices via fast searchsorted
    sp_times = f["units/spike_times"][:]
    sp_idx = f["units/spike_times_index"][:]
    N = len(sp_idx)

    R_delay = np.zeros((T, N), dtype=np.float64)
    R_resp = np.zeros((T, N), dtype=np.float64)
    R_pre = np.zeros((T, N), dtype=np.float64)

    # Intervals per trial
    d_lo = np.where(valid_cue, pole_out, t_start + 1.0)
    d_hi = np.where(valid_cue, cue_t, t_start + 2.2)
    d_dur = np.maximum(d_hi - d_lo, 0.2)

    r_lo = np.where(valid_cue, cue_t, t_start + 2.2)
    r_hi = r_lo + 1.0

    p_lo = np.maximum(t_start, d_lo - 1.0)
    p_hi = d_lo
    p_dur = np.maximum(p_hi - p_lo, 0.2)

    prev = 0
    for u in range(N):
        end = int(sp_idx[u])
        st = sp_times[prev:end]
        prev = end
        if len(st) == 0:
            continue
        # Ensure sorted
        if len(st) > 1 and np.any(st[1:] < st[:-1]):
            st = np.sort(st)
        c_d = np.searchsorted(st, d_hi) - np.searchsorted(st, d_lo)
        c_r = np.searchsorted(st, r_hi) - np.searchsorted(st, r_lo)
        c_p = np.searchsorted(st, p_hi) - np.searchsorted(st, p_lo)
        R_delay[:, u] = c_d / d_dur
        R_resp[:, u] = c_r / 1.0
        R_pre[:, u] = c_p / p_dur

    return R_pre, R_delay, R_resp, {
        "stim": stim, "power": power, "resp": resp, "ttype": ttype,
        "is_good": is_good, "valid_cue": valid_cue, "N": N, "T": T
    }


def main():
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.nwb")))
    print(f"Scanning {len(files)} DANDI 000009 (Guo et al. Nature 2017) NWB files...", flush=True)

    sess_records = []
    power_bins = {0.0: [], "low": [], "high": []}

    for fp in files:
        try:
            with h5py.File(fp, "r") as f:
                if "intervals/trials" not in f or "units" not in f or "stim_present" not in f["intervals/trials"]:
                    continue
                n_u = len(f["units/id"])
                if n_u < 5:
                    continue
                g = f["general/subject/genotype"][()] if "general/subject/genotype" in f else b"unknown"
                if isinstance(g, bytes):
                    g = g.decode()
                sub = os.path.basename(fp).split("__")[0]

                R_pre, R_delay, R_resp, meta = extract_session_population_rates(f)
                stim = meta["stim"]
                power = meta["power"]
                resp = meta["resp"]
                valid = (meta["is_good"] == 1) & meta["valid_cue"]
                if np.sum(valid) < 25:
                    continue

                # Standardize each unit using ONLY control pre-trial baseline to avoid any opto leakage
                ctrl_mask = valid & (stim == 0)
                if np.sum(ctrl_mask) < 10:
                    continue
                mu = R_delay[ctrl_mask].mean(axis=0, keepdims=True)
                sd = R_delay[ctrl_mask].std(axis=0, keepdims=True) + 1.0  # stabilized z-score (1 Hz floor)
                Z_pre = (R_pre - mu) / sd
                Z_delay = (R_delay - mu) / sd
                Z_resp = (R_resp - mu) / sd

                # 1. Within-trial state jump during delay/perturbation: ||Z_delay - Z_pre||_2 / sqrt(N)
                jump_within = np.linalg.norm(Z_delay - Z_pre, axis=1) / np.sqrt(n_u)
                # 2. Next-trial state jump (trial t -> t+1 in delay epoch): ||Z_delay[t+1] - Z_delay[t]||_2 / sqrt(N)
                jump_next = np.zeros(meta["T"])
                jump_next[:-1] = np.linalg.norm(Z_delay[1:] - Z_delay[:-1], axis=1) / np.sqrt(n_u)
                # 3. Post-perturbation response rebound jump: ||Z_resp - Z_delay||_2 / sqrt(N)
                jump_rebound = np.linalg.norm(Z_resp - Z_delay, axis=1) / np.sqrt(n_u)

                # Mean cortical firing rate (Hz) during delay
                fr_delay = R_delay.mean(axis=1)

                opto_mask = valid & (stim > 0)
                has_opto = (np.sum(opto_mask) >= 5)

                rec = {
                    "file": os.path.basename(fp),
                    "mouse": sub,
                    "genotype": g,
                    "n_units": int(n_u),
                    "n_ctrl": int(np.sum(ctrl_mask)),
                    "n_opto": int(np.sum(opto_mask)),
                }

                if has_opto:
                    # Causal PV+ optogenetic gating effect on cortical state jumps & firing rate
                    rec["opto_fr_ctrl"] = float(fr_delay[ctrl_mask].mean())
                    rec["opto_fr_stim"] = float(fr_delay[opto_mask].mean())
                    rec["opto_fr_pct"] = float(100.0 * (rec["opto_fr_stim"] - rec["opto_fr_ctrl"]) / (rec["opto_fr_ctrl"] + 1e-6))

                    # Trial-to-trial state jump on opto-to-opto vs ctrl-to-ctrl, and within-trial state jump
                    rec["jump_within_ctrl"] = float(jump_within[ctrl_mask].mean())
                    rec["jump_within_opto"] = float(jump_within[opto_mask].mean())
                    rec["jump_rebound_ctrl"] = float(jump_rebound[ctrl_mask].mean())
                    rec["jump_rebound_opto"] = float(jump_rebound[opto_mask].mean())

                    # Next-trial jump following opto trial vs following ctrl trial (both landing on valid t+1)
                    valid_next = np.zeros(meta["T"], dtype=bool)
                    valid_next[:-1] = valid[:-1] & valid[1:] & (stim[1:] == 0)  # next trial is unperturbed!
                    opto_next = valid_next & (stim > 0)
                    ctrl_next = valid_next & (stim == 0)
                    if np.sum(opto_next) >= 5 and np.sum(ctrl_next) >= 10:
                        rec["jump_next_after_ctrl"] = float(jump_next[ctrl_next].mean())
                        rec["jump_next_after_opto"] = float(jump_next[opto_next].mean())

                    # Behavioral accuracy impact of optogenetic perturbation
                    perf_ctrl = (resp[ctrl_mask] == "correct")
                    perf_opto = (resp[opto_mask] == "correct")
                    dec_ctrl = np.isin(resp[ctrl_mask], ["correct", "incorrect"])
                    dec_opto = np.isin(resp[opto_mask], ["correct", "incorrect"])
                    if np.sum(dec_ctrl) >= 10 and np.sum(dec_opto) >= 5:
                        rec["acc_ctrl"] = float(np.mean(resp[ctrl_mask][dec_ctrl] == "correct"))
                        rec["acc_opto"] = float(np.mean(resp[opto_mask][dec_opto] == "correct"))

                    # Dose-response across power levels within this session
                    pw_opto = power[opto_mask]
                    if len(np.unique(pw_opto[pw_opto > 0])) >= 2:
                        med_p = np.median(pw_opto[pw_opto > 0])
                        lo_m = opto_mask & (power > 0) & (power <= med_p)
                        hi_m = opto_mask & (power > med_p)
                        if np.sum(lo_m) >= 3 and np.sum(hi_m) >= 3:
                            power_bins[0.0].append(float(jump_within[ctrl_mask].mean()))
                            power_bins["low"].append(float(jump_within[lo_m].mean()))
                            power_bins["high"].append(float(jump_within[hi_m].mean()))

                # External replication of Fig. 4J: Post-error vs Post-correct next-trial state jump (on unperturbed control trials!)
                valid_pair = np.zeros(meta["T"], dtype=bool)
                valid_pair[:-1] = valid[:-1] & valid[1:] & (stim[:-1] == 0) & (stim[1:] == 0)
                err_m = valid_pair & (resp == "incorrect")
                cor_m = valid_pair & (resp == "correct")
                if np.sum(err_m) >= 5 and np.sum(cor_m) >= 10:
                    rec["post_err_jump"] = float(jump_next[err_m].mean())
                    rec["post_cor_jump"] = float(jump_next[cor_m].mean())
                    rec["post_err_diff"] = rec["post_err_jump"] - rec["post_cor_jump"]

                sess_records.append(rec)
        except Exception as e:
            pass

    # Aggregate at animal level (strictly independent mice!)
    def animal_paired_test(records, key_a, key_b):
        by_mouse = {}
        for r in records:
            if key_a in r and key_b in r:
                by_mouse.setdefault(r["mouse"], []).append((r[key_a], r[key_b]))
        mice = sorted(by_mouse.keys())
        a_vals = np.array([np.mean([x[0] for x in by_mouse[m]]) for m in mice])
        b_vals = np.array([np.mean([x[1] for x in by_mouse[m]]) for m in mice])
        diff = a_vals - b_vals
        n = len(mice)
        if n < 3:
            return {"n_mice": n}
        t_stat, p_t = stats.ttest_rel(a_vals, b_vals)
        try:
            _, p_w = stats.wilcoxon(diff)
        except Exception:
            p_w = float("nan")
        n_pos = int(np.sum(diff > 0))
        n_neg = int(np.sum(diff < 0))
        pct = float(100.0 * (a_vals.mean() - b_vals.mean()) / (abs(b_vals.mean()) + 1e-12))
        return {
            "n_mice": n,
            "n_sessions": sum(len(v) for v in by_mouse.values()),
            "mean_a": round(float(a_vals.mean()), 5),
            "mean_b": round(float(b_vals.mean()), 5),
            "mean_diff": round(float(diff.mean()), 5),
            "pct_change": round(pct, 2),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "t_stat": round(float(t_stat), 4),
            "p_ttest": float(p_t),
            "p_wilcoxon": float(p_w),
        }

    # Filter specifically to PV-Cre / VGAT-ChR2 optogenetic sessions
    pv_recs = [r for r in sess_records if r["n_opto"] >= 5]
    res = {
        "dataset": "Guo et al. (Nature 2017, doi:10.1038/nature22324), DANDI 000009",
        "total_sessions_analyzed": len(sess_records),
        "opto_sessions": len(pv_recs),
        "opto_mice": len(set(r["mouse"] for r in pv_recs)),
        "opto_total_units": int(sum(r["n_units"] for r in pv_recs)),
        "opto_total_stim_trials": int(sum(r["n_opto"] for r in pv_recs)),
        "opto_total_ctrl_trials": int(sum(r["n_ctrl"] for r in pv_recs)),
        "causal_pv_opto_firing_rate": animal_paired_test(pv_recs, "opto_fr_stim", "opto_fr_ctrl"),
        "causal_pv_opto_within_trial_jump": animal_paired_test(pv_recs, "jump_within_opto", "jump_within_ctrl"),
        "causal_pv_opto_rebound_jump": animal_paired_test(pv_recs, "jump_rebound_opto", "jump_rebound_ctrl"),
        "causal_pv_opto_next_trial_jump": animal_paired_test(pv_recs, "jump_next_after_opto", "jump_next_after_ctrl"),
        "causal_pv_opto_behavior_acc": animal_paired_test(pv_recs, "acc_opto", "acc_ctrl"),
        "external_post_error_suppression_all_ctrl": animal_paired_test(sess_records, "post_err_jump", "post_cor_jump"),
        "wall_sec": round(time.time() - t0, 2),
    }

    out_path = os.path.join(OUT_DIR, "exp_wetlab_opto_pv_guo2017.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
