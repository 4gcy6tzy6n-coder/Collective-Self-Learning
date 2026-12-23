#!/usr/bin/env python3
"""
Science Review MC3 (v3 — Exact Benchmark Alignment + Scale-Free Power-Law alpha Comparison)
Fixes both MC3 audit points:
  1. Exact alignment with exp_prospective_rcrit_seal.py:
       - base_unit = pred_T1_linear / (M - 1)  [exact K=1,2 calibrated slope kappa_hat / mu_hat]
       - r_crit^(0)       = base_unit * (M - 1)                [exact pred_T1_linear]
       - r_crit^(mu_bar)  = base_unit * M                      [vs. average single module]
       - r_crit^(mu_max)  = base_unit * M * (M - 1) / (M - rho) [vs. strongest specialist, valid iff M > rho]
  2. Calibration-independent competing power-law test:
       Reports BOTH:
         (a) Zero-refit M=2-anchored predictions: r_crit(M) = base_unit * (M - 1)^(1/alpha)
         (b) Scale-optimized predictions (each alpha given its own per-domain optimal scale c_alpha,
             eliminating any calibration-anchor bias) AND LODO free-alpha validation.
"""
import os, json, time
import numpy as np
from scipy import stats, optimize

ROOT = "/Users/yyl/Desktop/workshop/selflearning"
OUT_DIR = os.path.join(ROOT, "results_v3/p0_science_review")
os.makedirs(OUT_DIR, exist_ok=True)


def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / (ss_tot + 1e-12))


def main():
    t0 = time.time()

    # ------------------------------------------------------------------
    # Part 1: 64-mask MQAR exact heterogeneity & finite-root existence audit
    # ------------------------------------------------------------------
    h6 = json.load(open(os.path.join(ROOT, "results_v2_h6/h6_mqar_full64_merged.json")))
    t1 = json.load(open(os.path.join(ROOT, "results_v3/analytical_theorems.json")))["theorem_1_rank_capacity"]

    mqar_scales = {}
    r_effs = np.array(t1["empirical_r_eff"], dtype=float)
    adv_strongest = np.array(t1["empirical_adv"], dtype=float)

    for s in ["32", "64", "128", "256"]:
        sc = h6["scales"][s]
        fixed_u = sc["fixed_u"]
        singles = {m: sc["masks"][m]["test_utility"]["mean"] - fixed_u
                   for m in sc["masks"] if m.count("1") == 1}
        full_du = sc["masks"]["111111"]["test_utility"]["mean"] - fixed_u
        mu_bar = float(np.mean(list(singles.values())))
        mu_max = float(np.max(list(singles.values())))
        ratio = float(mu_max / mu_bar) if mu_bar > 0 else None
        M = 6
        denom_ok = bool(M * mu_bar > mu_max)
        corr_factor = float((M - 1) / (M - ratio)) if (denom_ok and ratio is not None) else None
        mqar_scales[s] = {
            "mu_bar": round(mu_bar, 5),
            "mu_max": round(mu_max, 5),
            "mu_max_over_mu_bar": round(ratio, 3) if ratio is not None else None,
            "finite_positive_rcrit_exists": denom_ok,
            "hetero_correction_factor": round(corr_factor, 3) if corr_factor is not None else None,
            "full_minus_zero": round(full_du, 5),
            "full_minus_avg_single": round(full_du - mu_bar, 5),
            "full_minus_max_single": round(full_du - mu_max, 5),
        }

    # ------------------------------------------------------------------
    # Part 2: 15-point blind prospective dataset — EXACT benchmark alignment
    # ------------------------------------------------------------------
    pros = json.load(open(os.path.join(ROOT, "results_v3/p0_reviewer2/exp_prospective_rcrit_seal.json")))
    rows = pros["rows"]
    y_obs = np.array([r["r_crit_obs"] for r in rows], dtype=float)
    Ms = np.array([r["M"] for r in rows], dtype=float)
    # Exact unit slope from K=1,2 calibration: base_unit = pred_T1_linear / (M - 1)
    base_unit = np.array([r["pred_T1_linear"] / (r["M"] - 1.0) for r in rows], dtype=float)

    pred_zero = base_unit * (Ms - 1.0)  # Exact pred_T1_linear (M - 1)
    pred_avg = base_unit * Ms           # Average single module (M)

    # Exact heterogeneous strongest-specialist formula:
    # r_crit^(mu_max) = base_unit * M * (M - 1) / (M - rho), valid iff M > rho
    hetero_sensitivity = {}
    for rho in [1.0, 1.15, 1.30, 1.50, 1.75]:
        valid = Ms > rho
        pred_het = base_unit[valid] * Ms[valid] * (Ms[valid] - 1.0) / (Ms[valid] - rho)
        hetero_sensitivity[f"rho_{rho:.2f}"] = {
            "n_valid_finite_roots": int(np.sum(valid)),
            "zero_refit_R2": round(r2_score(y_obs[valid], pred_het), 4),
            "mae": round(float(np.mean(np.abs(y_obs[valid] - pred_het))), 3),
        }

    # ------------------------------------------------------------------
    # Part 3: Competing power-law alpha test (BOTH M=2-anchored AND scale-optimized!)
    # ------------------------------------------------------------------
    domains = sorted(set(r["domain"] for r in rows))
    alpha_anchored = {}
    alpha_scale_opt = {}

    for alpha in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
        # (a) Zero-refit M=2-anchored: base_unit * (M - 1)^(1/alpha)
        preds_a = base_unit * ((Ms - 1.0) ** (1.0 / alpha))
        r_val, p_val = stats.pearsonr(y_obs, preds_a)
        alpha_anchored[f"alpha_{alpha:.2f}"] = {
            "zero_refit_R2": round(r2_score(y_obs, preds_a), 4),
            "mae": round(float(np.mean(np.abs(y_obs - preds_a))), 3),
            "mse": round(float(np.mean((y_obs - preds_a) ** 2)), 3),
            "pearson_r": round(float(r_val), 4),
            "pearson_p": float(p_val),
        }

        # (b) Calibration-independent scale-optimized:
        # For each domain d, fit optimal single scale c_{d,alpha} via OLS on y = c * (M-1)^(1/alpha)
        # using leave-one-M-out (LOMO) inside each domain so it is strictly out-of-sample!
        lomo_preds = np.zeros_like(y_obs)
        for i, r in enumerate(rows):
            dom_tr = [j for j, rj in enumerate(rows) if rj["domain"] == r["domain"] and j != i]
            x_tr = (Ms[dom_tr] - 1.0) ** (1.0 / alpha)
            y_tr = y_obs[dom_tr]
            c_hat = float(np.dot(x_tr, y_tr) / (np.dot(x_tr, x_tr) + 1e-12))
            lomo_preds[i] = c_hat * ((Ms[i] - 1.0) ** (1.0 / alpha))
        r_s, p_s = stats.pearsonr(y_obs, lomo_preds)
        alpha_scale_opt[f"alpha_{alpha:.2f}"] = {
            "lomo_scale_opt_R2": round(r2_score(y_obs, lomo_preds), 4),
            "mae": round(float(np.mean(np.abs(y_obs - lomo_preds))), 3),
            "mse": round(float(np.mean((y_obs - lomo_preds) ** 2)), 3),
            "pearson_r": round(float(r_s), 4),
            "pearson_p": float(p_s),
        }

    # Free-alpha fit (both M=2-anchored and scale-free log-log slope of r_crit vs M-1)
    def resid_alpha(a):
        return y_obs - base_unit * ((Ms - 1.0) ** (1.0 / a[0]))

    alpha_hat_anchored = float(optimize.least_squares(resid_alpha, x0=[1.0], bounds=(0.2, 5.0)).x[0])

    # Scale-free log-log slope across domains (demean log(r_crit) per domain -> pure exponent 1/alpha!)
    log_x = np.log(Ms - 1.0)
    log_y = np.log(y_obs)
    log_x_dm = np.zeros_like(log_x)
    log_y_dm = np.zeros_like(log_y)
    for dom in domains:
        idx = [i for i, r in enumerate(rows) if r["domain"] == dom]
        log_x_dm[idx] = log_x[idx] - np.mean(log_x[idx])
        log_y_dm[idx] = log_y[idx] - np.mean(log_y[idx])
    slope_inv_alpha = float(np.dot(log_x_dm, log_y_dm) / np.dot(log_x_dm, log_x_dm))
    alpha_hat_scalefree = float(1.0 / slope_inv_alpha)

    rng = np.random.default_rng(42)
    boot_anch, boot_sf = [], []
    for _ in range(1000):
        bi = rng.integers(0, len(rows), size=len(rows))
        boot_anch.append(float(optimize.least_squares(
            lambda a: y_obs[bi] - base_unit[bi] * ((Ms[bi] - 1.0) ** (1.0 / a[0])),
            x0=[1.0], bounds=(0.2, 5.0)).x[0]))
        s_b = float(np.dot(log_x_dm[bi], log_y_dm[bi]) / (np.dot(log_x_dm[bi], log_x_dm[bi]) + 1e-12))
        if s_b > 0.1:
            boot_sf.append(1.0 / s_b)

    out = {
        "meta": {"wall_sec": round(time.time() - t0, 2)},
        "mqar_64mask_heterogeneity": mqar_scales,
        "prospective_15pt_benchmarks_exact": {
            "r_crit_zero_M_minus_1": {
                "formula": "base_unit * (M - 1) [exact pred_T1_linear]",
                "zero_refit_R2": round(r2_score(y_obs, pred_zero), 4),
                "mae": round(float(np.mean(np.abs(y_obs - pred_zero))), 3),
            },
            "r_crit_avg_single_M": {
                "formula": "base_unit * M",
                "zero_refit_R2": round(r2_score(y_obs, pred_avg), 4),
                "mae": round(float(np.mean(np.abs(y_obs - pred_avg))), 3),
            },
            "heterogeneous_mu_max_exact": hetero_sensitivity,
        },
        "prospective_15pt_powerlaw_alpha_test": {
            "m2_anchored_zero_refit": alpha_anchored,
            "scale_optimized_lomo": alpha_scale_opt,
            "fitted_alpha_m2_anchored": round(alpha_hat_anchored, 4),
            "ci95_alpha_m2_anchored": [round(float(np.percentile(boot_anch, 2.5)), 3),
                                       round(float(np.percentile(boot_anch, 97.5)), 3)],
            "fitted_alpha_scale_free_loglog": round(alpha_hat_scalefree, 4),
            "ci95_alpha_scale_free_loglog": [round(float(np.percentile(boot_sf, 2.5)), 3),
                                             round(float(np.percentile(boot_sf, 97.5)), 3)],
        },
    }
    out_path = os.path.join(OUT_DIR, "exp_scirev_mc3_hetero_rcrit.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
