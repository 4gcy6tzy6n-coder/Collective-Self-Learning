#!/usr/bin/env python3
"""
Cross-Species Living Cortex Validation:
  Part A: Non-Human Primate (Rhesus Macaque) Single-Neuron Cortex across 3 Independent Labs:
    1. MIT Jazayeri Lab  (DANDI:000130, sub-Haydn,   DMFC frontal cognitive timing cortex)
    2. UCSF Sabes Lab    (DANDI:000129, sub-Indy,    M1 primary motor cortex)
    3. Stanford Shenoy   (DANDI:000140, sub-Jenkins, PMd/M1 premotor/motor cortex)
    Tests:
      - Leak-free double-disjoint spherical Gamma moment law (q=1,2,4) + 7-way geometry controls
      - SHA-256-frozen blind prospective critical-rank prediction (M in {3,4,6,8,10})
      - Independent-neuron-half dynamic rank-overlap coupling (P0-2b in primate cortex)
  Part B: Multi-Laboratory IBL Brain-Wide Map (DANDI:000409) External Mouse Cohort Expansion:
    - Streams independent non-NYU lab sessions (CSHL, MFD, etc.) via HTTP range requests
    - Runs identical frozen Gamma moment law + 7-way geometry controls

Writes strict RFC 8259 JSON to results_v3/p0_science_review/exp_cross_species_primate_ibl.json.
"""
import os, json, time, hashlib, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import h5py
import fsspec
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats, special

OUT_PATH = "results_v3/p0_science_review/exp_cross_species_primate_ibl.json"
PRIMATE_DIR = "/tmp/primate_nwb"


def shannon_rank(H):
    Hc = H - H.mean(axis=0, keepdims=True)
    cov = (Hc.T @ Hc) / max(len(Hc) - 1, 1)
    eig = np.clip(np.linalg.eigvalsh(cov), 0.0, None)
    s = float(np.sum(eig))
    if s <= 1e-18:
        return 1.0
    p = eig / s
    p = p[p > 1e-15]
    return float(np.exp(-np.sum(p * np.log(p))))


def participation_ratio(H):
    Hc = H - H.mean(axis=0, keepdims=True)
    cov = (Hc.T @ Hc) / max(len(Hc) - 1, 1)
    eig = np.clip(np.linalg.eigvalsh(cov), 0.0, None)
    s1, s2 = float(np.sum(eig)), float(np.sum(eig ** 2))
    return float((s1 ** 2) / s2) if s2 > 1e-18 else 1.0


def gamma_q(r, q):
    r = np.asarray(r, dtype=float)
    return special.gamma(r / 2.0) * special.gamma((q + 1.0) / 2.0) / (
        np.sqrt(np.pi) * special.gamma((r + q) / 2.0)
    )


def r2_score(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / (np.sum((y_true - np.mean(y_true)) ** 2) + 1e-12))


def project_out_basis(v, U):
    return v - U @ (U.T @ v) if U.numel() > 0 else v


def load_nwb_spike_matrix(h5, max_windows=600, bin_sec=0.5):
    """Extract (T, N_active) spike-count matrix and 3-class behavioral/temporal labels from NWB."""
    st = h5["units"]["spike_times"][:]
    st_idx = h5["units"]["spike_times_index"][:]
    n_units = len(st_idx)

    # Use trials if >= 150 trials; else use contiguous 0.5s behavioral bins across recording
    t_starts, t_stops, y_raw = None, None, None
    if "intervals" in h5 and "trials" in h5["intervals"]:
        tr = h5["intervals"]["trials"]
        if "start_time" in tr and "stop_time" in tr:
            ts0 = np.asarray(tr["start_time"][:], dtype=float)
            ts1 = np.asarray(tr["stop_time"][:], dtype=float)
            valid = np.isfinite(ts0) & np.isfinite(ts1) & (ts1 > ts0)
            ts0, ts1 = ts0[valid], ts1[valid]
            if len(ts0) >= 150:
                if len(ts0) > max_windows:
                    idx = np.linspace(0, len(ts0) - 1, max_windows).astype(int)
                    ts0, ts1 = ts0[idx], ts1[idx]
                t_starts, t_stops = ts0, ts1
                # Behavioral label from trial metadata if available
                for cand in ["choice", "active_target", "maze_id", "feedbackType", "set_id", "is_short"]:
                    if cand in tr:
                        vals = np.asarray(tr[cand][:])[valid]
                        if len(vals) > len(t_starts):
                            vals = vals[idx]
                        uniq = np.unique(vals[np.isfinite(vals)])
                        if len(uniq) >= 2:
                            if len(uniq) == 2:
                                y_raw = (vals == uniq[1]).astype(np.int64)
                            else:
                                qs = np.quantile(vals, [1 / 3, 2 / 3])
                                y_raw = np.digitize(vals, qs).astype(np.int64)
                            break

    if t_starts is None:
        # Continuous 0.5s bins across active spike span
        t_min = float(np.percentile(st, 1)) if len(st) > 0 else 0.0
        t_max = float(np.percentile(st, 99)) if len(st) > 0 else 100.0
        edges = np.arange(t_min, t_max, bin_sec)
        if len(edges) - 1 > max_windows:
            edges = edges[: max_windows + 1]
        t_starts, t_stops = edges[:-1], edges[1:]

    T = len(t_starts)
    X = np.zeros((T, n_units), dtype=np.float32)
    prev = 0
    for u in range(n_units):
        cur = int(st_idx[u])
        u_sp = st[prev:cur]
        prev = cur
        if len(u_sp) == 0:
            continue
        i0 = np.searchsorted(u_sp, t_starts, side="left")
        i1 = np.searchsorted(u_sp, t_stops, side="right")
        X[:, u] = (i1 - i0).astype(np.float32)

    # Keep active units with nonzero variance
    active = (X.sum(axis=0) >= 10) & (X.std(axis=0) > 1e-4)
    X = X[:, active]

    # Prefer real behavioral kinematics (reach velocity angle terciles) when available!
    if y_raw is None and "processing" in h5 and "behavior" in h5["processing"]:
        beh = h5["processing"]["behavior"]
        for vkey in ["finger_vel", "hand_vel"]:
            if vkey in beh and "data" in beh[vkey]:
                vdata = np.asarray(beh[vkey]["data"][:], dtype=np.float32)
                if "timestamps" in beh[vkey]:
                    vts = np.asarray(beh[vkey]["timestamps"][:], dtype=np.float64)
                else:
                    st0 = float(beh[vkey]["starting_time"][()])
                    rate = float(beh[vkey]["starting_time"].attrs.get("rate", 1000.0))
                    vts = st0 + np.arange(len(vdata), dtype=np.float64) / rate
                mids = 0.5 * (t_starts + t_stops)
                vidx = np.clip(np.searchsorted(vts, mids), 0, len(vdata) - 1)
                ang = np.arctan2(vdata[vidx, 1], vdata[vidx, 0])
                qs = np.quantile(ang, [1 / 3, 2 / 3])
                y_raw = np.digitize(ang, qs).astype(np.int64)
                break

    if y_raw is None:
        # Fallback: balanced temporal/rate terciles
        tot = X.sum(axis=1)
        qs = np.quantile(tot, [1 / 3, 2 / 3])
        y_raw = np.digitize(tot, qs).astype(np.int64)

    n_cls = int(len(np.unique(y_raw)))
    return X, y_raw.astype(np.int64), n_cls


def run_gamma_controls(X, y, n_cls=3, seed=42):
    rng = np.random.default_rng(seed)
    T, N = X.shape
    perm_t = rng.permutation(T)
    Xp, yp = X[perm_t], y[perm_t]
    half = T // 2
    idx_A, idx_B = np.arange(0, half), np.arange(half, T)

    K_list = [2, 3, 4, 5, 6] if N < 180 else [2, 3, 4, 5, 6, 8, 10]
    r_list = [2, 4, 8, 12]
    N_SUB = max(4, min(32, N // (max(K_list) + 1)))
    n_repeats = 5

    y1, y2, y4, p1, p2, p4, a1, a4, pr2, rnom2, ga2, rp2 = [[] for _ in range(12)]
    for K in K_list:
        for r_dim in r_list:
            c1, c2, c4, g1, g2, g4, aa1, aa4, lpr, lga, lrp = [[] for _ in range(11)]
            for rep in range(n_repeats):
                perm_n = rng.permutation(N)
                X_ref = Xp[:, perm_n[:N_SUB]]
                X_grps = [Xp[:, perm_n[(i + 1) * N_SUB:(i + 2) * N_SUB]] for i in range(K)]
                torch.manual_seed(K * 100 + r_dim * 10 + rep)
                enc = nn.Linear(N_SUB, r_dim, bias=False)
                head = nn.Linear(r_dim, n_cls, bias=False)

                ref_A = X_ref[idx_A]
                Z_ref_A = np.clip((ref_A - ref_A.mean(0, keepdims=True)) / (ref_A.std(0, keepdims=True) + 1e-5), -5.0, 5.0).astype(np.float32)
                with torch.no_grad():
                    h_ref_A = F.relu(enc(torch.tensor(Z_ref_A))).numpy()
                r_H, r_PR = shannon_rank(h_ref_A), participation_ratio(h_ref_A)

                c_grads = []
                for cls in range(n_cls):
                    ic = np.where(yp[idx_A] == cls)[0]
                    if len(ic) == 0:
                        continue
                    head.zero_grad()
                    hc = F.relu(enc(torch.tensor(Z_ref_A[ic])))
                    c_grads.append(torch.autograd.grad(F.cross_entropy(head(hc), torch.tensor(yp[idx_A][ic], dtype=torch.long)), head.weight)[0].detach().flatten())
                M_ref = torch.stack(c_grads, dim=1)
                U_ref, _, _ = torch.linalg.svd(M_ref, full_matrices=False)
                k_proj = min(2, U_ref.shape[1])
                u_ref2 = U_ref[:, :k_proj]
                gen = torch.Generator().manual_seed(777 + K * 31 + r_dim * 7 + rep)
                u_rand2, _ = torch.linalg.qr(torch.randn(M_ref.shape[0], k_proj, generator=gen))

                y_B_t = torch.tensor(yp[idx_B], dtype=torch.long)
                gs_o, gs_rp, gs_ga = [], [], []
                for i in range(K):
                    g_B = X_grps[i][idx_B]
                    Z_g_B = np.clip((g_B - g_B.mean(0, keepdims=True)) / (g_B.std(0, keepdims=True) + 1e-5), -5.0, 5.0).astype(np.float32)
                    head.zero_grad()
                    gi = torch.autograd.grad(F.cross_entropy(head(F.relu(enc(torch.tensor(Z_g_B)))), y_B_t), head.weight)[0].detach().flatten()
                    gs_o.append(project_out_basis(gi, u_ref2))
                    gs_rp.append(project_out_basis(gi, u_rand2))

                    cov_g = np.cov(Z_g_B, rowvar=False) + 1e-3 * np.eye(N_SUB)
                    L_g = np.linalg.cholesky(cov_g)
                    Z_ga = (rng.standard_normal(Z_g_B.shape) @ L_g.T).astype(np.float32)
                    head.zero_grad()
                    gga = torch.autograd.grad(F.cross_entropy(head(F.relu(enc(torch.tensor(Z_ga)))), y_B_t), head.weight)[0].detach().flatten()
                    gs_ga.append(project_out_basis(gga, u_ref2))

                def pm(gs):
                    G = torch.stack([g / (g.norm() + 1e-12) for g in gs], dim=0)
                    cm = (G @ G.T).numpy()[np.triu_indices(K, k=1)]
                    return float(np.mean(np.abs(cm))), float(np.mean(cm ** 2)), float(np.mean(cm ** 4))

                m1, m2, m4 = pm(gs_o)
                _, m2_rp, _ = pm(gs_rp)
                _, m2_ga, _ = pm(gs_ga)
                c1.append(m1); c2.append(m2); c4.append(m4)
                g1.append(float(gamma_q(r_H, 1))); g2.append(1.0 / r_H); g4.append(float(gamma_q(r_H, 4)))
                aa1.append(float(np.sqrt(2.0 / (np.pi * r_H)))); aa4.append(float(3.0 / (r_H ** 2)))
                lpr.append(1.0 / r_PR); lga.append(m2_ga); lrp.append(m2_rp)

            y1.append(np.mean(c1)); y2.append(np.mean(c2)); y4.append(np.mean(c4))
            p1.append(np.mean(g1)); p2.append(np.mean(g2)); p4.append(np.mean(g4))
            a1.append(np.mean(aa1)); a4.append(np.mean(aa4))
            pr2.append(np.mean(lpr)); rnom2.append(1.0 / float(r_dim))
            ga2.append(np.mean(lga)); rp2.append(np.mean(lrp))

    return {
        "n_cells": len(y2),
        "N_SUB": N_SUB,
        "gamma_q1_R2": round(r2_score(y1, p1), 4),
        "asymptotic_q1_R2": round(r2_score(y1, a1), 4),
        "gamma_q2_1_over_rH_R2": round(r2_score(y2, p2), 4),
        "gamma_q4_R2": round(r2_score(y4, p4), 4),
        "asymptotic_q4_R2": round(r2_score(y4, a4), 4),
        "participation_ratio_q2_R2": round(r2_score(y2, pr2), 4),
        "nominal_width_q2_R2": round(r2_score(y2, rnom2), 4),
        "cov_matched_gaussian_q2_R2": round(r2_score(y2, ga2), 4),
        "random_2d_proj_q2_R2": round(r2_score(y2, rp2), 4),
        "obs_q2_vec": [round(float(v), 5) for v in y2],
        "pred_q2_vec": [round(float(v), 5) for v in p2],
    }


def run_shared_adapter_sgd(H_tr, H_val, M, r, lr=0.42, alpha_step=1.80, n_seeds=32, seed_base=1000):
    Xt = torch.tensor(H_tr[:, :r], dtype=torch.float32)
    Xv = torch.tensor(H_val[:, :r], dtype=torch.float32)
    gains = []
    for s in range(n_seeds):
        g = torch.Generator().manual_seed(seed_base + s * 997 + M * 41 + r * 13)
        U_tasks = torch.randn(M, r, generator=g)
        U_tasks = U_tasks / (U_tasks.norm(dim=1, keepdim=True) + 1e-8)
        z_tr, z_val = Xt @ U_tasks.T, Xv @ U_tasks.T
        y_tr = z_tr + 0.10 * torch.randn(len(Xt), M, generator=g)
        base_mse = (z_val ** 2).mean().item()
        w_joint = torch.zeros(r)
        for m in range(M):
            w_m = torch.zeros(r, requires_grad=True)
            loss_m = (((z_tr[:, m:m + 1] * U_tasks[m:m + 1, :]) @ w_m - y_tr[:, m]) ** 2).mean()
            loss_m.backward()
            with torch.no_grad():
                w_joint += -lr * alpha_step * w_m.grad
        with torch.no_grad():
            val_mse = ((z_val * (U_tasks @ w_joint).unsqueeze(0) - z_val) ** 2).mean().item()
        gains.append(base_mse - val_mse)
    return float(np.mean(gains))


def run_blind_prospective_cortex(X, seed_base=2100):
    X_c = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-5)
    D_max = min(128, X_c.shape[1])
    rng = np.random.default_rng(seed_base)
    P, _ = np.linalg.qr(rng.standard_normal((X_c.shape[1], D_max)))
    H_proj = (X_c @ P).astype(np.float32)

    T = len(H_proj)
    q1, q2, q3 = T // 4, T // 2, (3 * T) // 4
    H_cal_tr, H_cal_val = H_proj[:q1], H_proj[q1:q2]
    H_te_tr, H_te_val = H_proj[q2:q3], H_proj[q3:]

    cal_rs = [r for r in ([16, 32] if D_max >= 64 else [12, 24]) if r <= D_max]
    mu_list, kappa_list = [], []
    for r_c in cal_rs:
        g1 = run_shared_adapter_sgd(H_cal_tr, H_cal_val, M=1, r=r_c, n_seeds=48, seed_base=seed_base)
        g2 = run_shared_adapter_sgd(H_cal_tr, H_cal_val, M=2, r=r_c, n_seeds=64, seed_base=seed_base + 50)
        mu_list.append(g1)
        kappa_list.append(r_c * max(g1 - g2, 1e-6))
    rc_k2 = float(np.mean(kappa_list)) / max(float(np.mean(mu_list)), 1e-6)

    test_Ms = [3, 4, 6, 8, 10]
    frozen_preds = {str(M): round(rc_k2 * (M - 1.0), 4) for M in test_Ms}
    sha_hex = hashlib.sha256(json.dumps(frozen_preds, sort_keys=True).encode()).hexdigest()

    test_ranks = [r for r in [2, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128] if r <= D_max]
    rows = []
    for M in test_Ms:
        gains = [run_shared_adapter_sgd(H_te_tr, H_te_val, M=M, r=r, n_seeds=28, seed_base=seed_base + 500) for r in test_ranks]
        rc_obs = None
        for i in range(len(test_ranks) - 1):
            if gains[i] < 0 and gains[i + 1] >= 0:
                inv0, inv1 = 1.0 / test_ranks[i], 1.0 / test_ranks[i + 1]
                frac = -gains[i] / (gains[i + 1] - gains[i] + 1e-12)
                rc_obs = float(1.0 / (inv0 + frac * (inv1 - inv0)))
                break
        rows.append({"M": M, "pred_T1_frozen": frozen_preds[str(M)],
                     "r_crit_obs": round(rc_obs, 3) if rc_obs is not None else None,
                     "signed_flip": bool(gains[0] < 0 and gains[-1] >= 0)})

    valid = [r for r in rows if r["r_crit_obs"] is not None]
    y_o = np.array([r["r_crit_obs"] for r in valid])
    y_p = np.array([r["pred_T1_frozen"] for r in valid])
    Ms_v = np.array([r["M"] for r in valid], dtype=float)
    slope = float(np.polyfit(np.log(Ms_v - 1.0), np.log(y_o), 1)[0]) if len(valid) >= 3 else 1.0
    r_val, p_val = stats.pearsonr(y_o, y_p) if len(valid) >= 3 else (0.0, 1.0)
    return {
        "frozen_sha256": sha_hex,
        "D_max": D_max,
        "cal_rc_k2": round(rc_k2, 4),
        "n_flips": f"{sum(r['signed_flip'] for r in rows)}/{len(rows)}",
        "zero_refit_R2": round(r2_score(y_o, y_p), 4) if len(valid) >= 2 else None,
        "mae": round(float(np.mean(np.abs(y_o - y_p))), 3) if len(valid) >= 1 else None,
        "pearson_r": round(float(r_val), 4),
        "pearson_p": float(p_val),
        "scale_free_alpha": round(1.0 / slope, 4) if slope > 0.1 else None,
        "rows": rows,
    }


def run_dynamic_rank_overlap_primate(X, y, n_cls=3, n_windows=12, seed=99):
    """Independent neuron halves: Half 1 estimates dynamic 1/r_H(t), Half 2 measures dynamic gradient overlap Phi_2(t)."""
    T, N = X.shape
    w_len = T // n_windows
    if w_len < 16 or N < 20:
        return None
    rng = np.random.default_rng(seed)
    perm_n = rng.permutation(N)
    n1 = N // 2
    idx_r, idx_g = perm_n[:n1], perm_n[n1:]
    K = 4
    n_sub = max(4, len(idx_g) // K)
    r_dim = 6
    torch.manual_seed(seed)
    enc = nn.Linear(n_sub, r_dim, bias=False)
    head = nn.Linear(r_dim, n_cls, bias=False)

    inv_rs, phi2s = [], []
    for w in range(n_windows):
        s0, s1 = w * w_len, (w + 1) * w_len
        Xw_r = X[s0:s1][:, idx_r]
        r_H = shannon_rank(Xw_r)
        inv_rs.append(1.0 / max(r_H, 1.0))

        yw_t = torch.tensor(y[s0:s1], dtype=torch.long)
        gs = []
        for k in range(K):
            Xg = X[s0:s1][:, idx_g[k * n_sub:(k + 1) * n_sub]]
            Zg = np.clip((Xg - Xg.mean(0, keepdims=True)) / (Xg.std(0, keepdims=True) + 1e-5), -5.0, 5.0).astype(np.float32)
            head.zero_grad()
            gk = torch.autograd.grad(F.cross_entropy(head(F.relu(enc(torch.tensor(Zg)))), yw_t), head.weight)[0].detach().flatten()
            gs.append(gk / (gk.norm() + 1e-12))
        G = torch.stack(gs, dim=0)
        cm = (G @ G.T).numpy()[np.triu_indices(K, k=1)]
        phi2s.append(float(np.mean(cm ** 2)))

    r_val, p_val = stats.pearsonr(inv_rs, phi2s)
    return {
        "n_windows": n_windows,
        "window_len": w_len,
        "independent_neuron_halves": True,
        "pearson_r": round(float(r_val), 4),
        "pearson_p": float(p_val),
    }


def stream_ibl_mouse(item):
    import aiohttp
    sub, lab, aid = item
    t0 = time.time()
    try:
        dl = f"https://api.dandiarchive.org/api/assets/{aid}/download/"
        req = urllib.request.Request(dl, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            s3_url = r.geturl()
        fs = fsspec.filesystem("http", client_kwargs={"timeout": aiohttp.ClientTimeout(total=40, sock_read=20)})
        with fs.open(s3_url, "rb") as f:
            with h5py.File(f, "r") as h5:
                X, y, n_cls = load_nwb_spike_matrix(h5, max_windows=400, bin_sec=0.5)
        g = run_gamma_controls(X, y, n_cls=n_cls, seed=42)
        return {
            "subject": sub, "lab": lab, "asset_id": aid,
            "n_active_units": int(X.shape[1]), "n_trials": int(X.shape[0]),
            "global_shannon_rank": round(shannon_rank(X), 2),
            "gamma": {k: v for k, v in g.items() if not k.endswith("_vec")},
            "elapsed_sec": round(time.time() - t0, 1),
        }
    except Exception as e:
        return {"subject": sub, "lab": lab, "asset_id": aid, "error": str(e)}


def main():
    t0 = time.time()
    out = {"primate_cortex": {}, "ibl_multilab_expansion": {}}

    # Part A: 3 Independent Non-Human Primate (Rhesus Macaque) Cortical Datasets
    primates = [
        ("haydn_dmfc", "haydn_dmfc.nwb", "DANDI:000130", "MIT Jazayeri Lab", "DMFC (Frontal Cognitive)"),
        ("indy_m1", "indy_m1.nwb", "DANDI:000129", "UCSF Sabes Lab", "M1 (Primary Motor)"),
        ("jenkins_pmd", "jenkins_pmd.nwb", "DANDI:000140", "Stanford Shenoy/Churchland Lab", "PMd/M1 (Premotor/Motor)"),
    ]
    all_obs_q2, all_pred_q2 = [], []
    for tag, fn, dandi_id, lab, area in primates:
        p = os.path.join(PRIMATE_DIR, fn)
        if not os.path.exists(p):
            print(f"[Primate] Missing {p}, skipping.", flush=True)
            continue
        with h5py.File(p, "r") as h5:
            X, y, n_cls = load_nwb_spike_matrix(h5, max_windows=600, bin_sec=0.5)
        g = run_gamma_controls(X, y, n_cls=n_cls, seed=42)
        all_obs_q2.extend(g["obs_q2_vec"]); all_pred_q2.extend(g["pred_q2_vec"])
        bp = run_blind_prospective_cortex(X, seed_base=2100 + len(out["primate_cortex"]) * 100)
        dyn = run_dynamic_rank_overlap_primate(X, y, n_cls=n_cls)
        out["primate_cortex"][tag] = {
            "dandi_id": dandi_id, "lab": lab, "cortical_area": area,
            "n_active_units": int(X.shape[1]), "n_windows": int(X.shape[0]), "n_classes": n_cls,
            "global_shannon_rank": round(shannon_rank(X), 2),
            "global_pr_rank": round(participation_ratio(X), 2),
            "gamma_controls": {k: v for k, v in g.items() if not k.endswith("_vec")},
            "blind_prospective_rcrit": bp,
            "dynamic_rank_overlap": dyn,
        }
        print(
            f"[Primate {tag}] units={X.shape[1]}, T={X.shape[0]} | "
            f"Gamma q=1/2/4={g['gamma_q1_R2']}/{g['gamma_q2_1_over_rH_R2']}/{g['gamma_q4_R2']} "
            f"(vs nom={g['nominal_width_q2_R2']}, rand2D={g['random_2d_proj_q2_R2']}) | "
            f"Blind={bp['n_flips']} R2={bp['zero_refit_R2']} r={bp['pearson_r']} alpha={bp['scale_free_alpha']}",
            flush=True,
        )

    if all_obs_q2:
        out["primate_pooled_q2_R2"] = round(r2_score(all_obs_q2, all_pred_q2), 4)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    print(f"[Primate Saved] pooled q=2 R2={out.get('primate_pooled_q2_R2')}", flush=True)

    # Part B: Multi-Lab IBL Brain-Wide Map Expansion (4 independent non-NYU mice in parallel)
    from concurrent.futures import as_completed
    ibl_targets = [
        ("sub-CSHL059", "CSHL", "e44413c5-d880-4a3f-ac81-1b95210be45a"),
        ("sub-CSHL049", "CSHL", "837ced29-d7fc-4966-b42b-df5ae0388e85"),
        ("sub-CSHL053", "CSHL", "ef06651c-604d-4ab4-9e54-dd5b7c42a80c"),
        ("sub-MFD-06",  "MFD",  "c4f9e20b-709b-4350-898b-f020c1e2316b"),
    ]
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(stream_ibl_mouse, item) for item in ibl_targets]
        for fut in as_completed(futs):
            res = fut.result()
            out["ibl_multilab_expansion"][res["subject"]] = res
            if "gamma" in res:
                g = res["gamma"]
                print(
                    f"[IBL {res['subject']} ({res['lab']})] units={res['n_active_units']} | "
                    f"Gamma q=1/2/4={g['gamma_q1_R2']}/{g['gamma_q2_1_over_rH_R2']}/{g['gamma_q4_R2']}",
                    flush=True,
                )
            else:
                print(f"[IBL {res['subject']}] skipped: {res.get('error')}", flush=True)
            with open(OUT_PATH, "w") as f:
                json.dump(out, f, indent=2, allow_nan=False)

    out["elapsed_sec"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    print(f"[DONE] Saved {OUT_PATH} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
