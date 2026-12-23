#!/usr/bin/env python3
"""
NVIDIA A10 (24GB VRAM) Frontier Parameter Scaling Suite (7.6B -> 14.8B -> 32.5B + Real CUDA Hardware)
Uses ModelScope fast domestic Hub (snapshot_download) with automatic fallback to HuggingFace.
Runs sequentially across 3 frontier scales with strict VRAM cleanup between models:
  - Qwen/Qwen2.5-7B  (7.6B dense, native bfloat16 ~15.2 GB VRAM)
  - Qwen/Qwen2.5-14B (14.8B dense, 4-bit NF4 bf16-compute ~9.5 GB VRAM)
  - Qwen/Qwen2.5-32B (32.5B dense, 4-bit NF4 bf16-compute ~19.5 GB VRAM, CPU offload guard)
For EACH scale, executes the exact frozen protocol:
  1. Leak-free double-disjoint spherical Gamma moment law (q=1,2,4) + 7-way geometry controls
  2. SHA-256-frozen blind prospective critical-rank prediction (M in {3,4,6,8,10}) + scale-free alpha
  3. Zero-task-token counterfactual virtual-spine continual learning (Static vs FT vs Fixed-8 vs VirtualSpines)
Plus:
  4. Real NVIDIA A10 CUDA GPU equal-wall-clock phase crossover + apples-to-apples
     torch.cuda.max_memory_allocated() peak VRAM + stochastic Gibbs MP3 (exact wall-step tau).
Saves incremental strict RFC 8259 JSON after EVERY model so partial progress is always preserved!
"""
import os, gc, sys, json, time, hashlib, subprocess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats, special

OUT_PATH = "/mnt/workspace/exp_a10_frontier_scaling.json"
CACHE_DIR = "/mnt/workspace/ms_cache"
os.makedirs(CACHE_DIR, exist_ok=True)


def ensure_deps():
    for pkg in ["bitsandbytes", "accelerate", "scipy", "modelscope"]:
        try:
            __import__(pkg)
        except ImportError:
            print(f"[Setup] Installing {pkg}...", flush=True)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


def shannon_rank(H):
    Hc = H - H.mean(axis=0, keepdims=True)
    cov = (Hc.T @ Hc) / max(len(Hc) - 1, 1)
    eig = np.linalg.eigvalsh(cov)
    eig = np.clip(eig, 0.0, None)
    s = float(np.sum(eig))
    if s <= 1e-18:
        return 1.0
    p = eig / s
    p = p[p > 1e-15]
    return float(np.exp(-np.sum(p * np.log(p))))


def participation_ratio(H):
    Hc = H - H.mean(axis=0, keepdims=True)
    cov = (Hc.T @ Hc) / max(len(Hc) - 1, 1)
    eig = np.linalg.eigvalsh(cov)
    eig = np.clip(eig, 0.0, None)
    s1, s2 = float(np.sum(eig)), float(np.sum(eig ** 2))
    return float((s1 ** 2) / s2) if s2 > 1e-18 else 1.0


def gamma_q(r, q):
    r = np.asarray(r, dtype=float)
    return special.gamma(r / 2.0) * special.gamma((q + 1.0) / 2.0) / (
        np.sqrt(np.pi) * special.gamma((r + q) / 2.0)
    )


def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / (np.sum((y_true - np.mean(y_true)) ** 2) + 1e-12))


def project_out_basis(v, U):
    if U.numel() == 0:
        return v
    return v - U @ (U.T @ v)


def build_prompts():
    code_templates = [
        "Write a Python function to compute the {op} of a {ds} with O(n log n) complexity.",
        "Debug this Rust implementation of a lock-free {ds} using atomic {op} operations.",
        "Implement a C++20 template class for {ds} supporting parallel {op} queries.",
        "Explain how a compiler optimizes tail-recursive {op} over an immutable {ds}.",
        "Write an SQL query using window functions to compute rolling {op} on a {ds} table.",
        "Design a distributed consensus protocol that maintains {ds} consistency during {op}.",
    ]
    math_templates = [
        "Prove that every compact {obj} satisfies the {thm} inequality under smooth maps.",
        "Compute the exact eigenvalue spectrum of a {obj} matrix using the {thm} identity.",
        "Derive the asymptotic expansion of the integral over a {obj} via {thm} method.",
        "Show that the variational functional on {obj} has a unique minimizer by {thm}.",
        "Evaluate the contour integral around the poles of {obj} applying {thm}.",
        "Find the convergence rate of stochastic gradient descent on a strongly convex {obj} via {thm}.",
    ]
    sci_templates = [
        "Explain how cortical {bio} microcircuits regulate synaptic {proc} during rule switching.",
        "Analyze the thermodynamic free-energy landscape of {bio} folding under {proc} perturbations.",
        "Describe how {bio} dendritic compartments integrate local {proc} signals without weight transport.",
        "Model the population effective dimensionality of {bio} ensembles during sensory {proc}.",
        "Contrast metabolic wiring cost in mammalian {bio} connectomes with silicon {proc} bottlenecks.",
        "Quantify how inhibitory {bio} interneurons gate post-error {proc} dynamics in cortex.",
    ]
    ops = ["prefix sum", "merge sort", "median", "convex hull", "shortest path", "FFT", "bloom filter", "LRU cache", "topological sort", "k-means"]
    dss = ["segment tree", "red-black tree", "sparse graph", "hash map", "priority queue", "B+ tree", "trie", "ring buffer", "kd-tree", "DAG"]
    objs = ["Riemannian manifold", "Hilbert space", "Banach algebra", "Hermitian operator", "Markov chain", "convex polytope", "Lie group", "Sobolev space", "symplectic form", "unit sphere"]
    thms = ["Cauchy-Schwarz", "Jensen", "Parseval", "Stokes", "Laplace", "Lyapunov", "Shore-Johnson", "Brouwer", "Lax-Milgram", "Hahn-Banach"]
    bios = ["layer 2/3 pyramidal", "parvalbumin fast-spiking", "hippocampal CA1", "visual cortex V1", "prefrontal ALM", "thalamic relay", "cerebellar Purkinje", "striatal medium spiny", "somatostatin", "basal ganglia"]
    procs = ["plasticity", "homeostasis", "predictive coding", "oscillatory gating", "spine pruning", "state transitions", "metabolic transport", "inhibitory control", "gain modulation", "structural remodeling"]

    prompts, labels = [], []
    for i in range(60):
        prompts.append(code_templates[i % len(code_templates)].format(op=ops[i % len(ops)], ds=dss[(i * 3) % len(dss)]))
        labels.append(0)
    for i in range(60):
        prompts.append(math_templates[i % len(math_templates)].format(obj=objs[i % len(objs)], thm=thms[(i * 3) % len(thms)]))
        labels.append(1)
    for i in range(60):
        prompts.append(sci_templates[i % len(sci_templates)].format(bio=bios[i % len(bios)], proc=procs[(i * 3) % len(procs)]))
        labels.append(2)
    return prompts, np.array(labels, dtype=np.int64)


def download_model_dir(model_id):
    from modelscope import snapshot_download
    print(f"[{model_id}] Downloading from ModelScope Hub...", flush=True)
    t0 = time.time()
    local_dir = snapshot_download(model_id, cache_dir=CACHE_DIR)
    print(f"[{model_id}] Downloaded to {local_dir} in {time.time()-t0:.1f}s", flush=True)
    return local_dir


def extract_hidden_states(model_id, use_4bit=False, nominal_b=7.6):
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    import shutil

    local_dir = download_model_dir(model_id)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if use_4bit:
        quant_mode = "nf4_4bit_bf16compute"
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            local_dir, quantization_config=bnb_cfg, device_map="auto",
            max_memory={0: "21GiB", "cpu": "24GiB"}, trust_remote_code=True
        )
    else:
        quant_mode = "bfloat16_native"
        model = AutoModelForCausalLM.from_pretrained(
            local_dir, torch_dtype=torch.bfloat16, device_map="auto",
            max_memory={0: "21GiB", "cpu": "24GiB"}, trust_remote_code=True
        )
    model.eval()
    load_sec = time.time() - t0
    print(f"[{model_id}] Loaded ({quant_mode}) in {load_sec:.1f}s, d={model.config.hidden_size}, L={model.config.num_hidden_layers}", flush=True)

    prompts, labels = build_prompts()
    hidden_list = []
    bs = 12
    t_ext = time.time()
    with torch.no_grad():
        for i in range(0, len(prompts), bs):
            batch = tok(prompts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=64)
            dev = next(model.parameters()).device
            batch = {k: v.to(dev) for k, v in batch.items()}
            out = model(**batch, output_hidden_states=True, use_cache=False)
            h_last = out.hidden_states[-1]
            mask = batch["attention_mask"].unsqueeze(-1).to(h_last.dtype)
            pooled = (h_last * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            hidden_list.append(pooled.float().cpu().numpy())
    H = np.concatenate(hidden_list, axis=0).astype(np.float32)
    ext_sec = time.time() - t_ext

    meta = {
        "model_id": model_id,
        "nominal_params_billions": nominal_b,
        "quant_mode": quant_mode,
        "hidden_size": int(model.config.hidden_size),
        "num_layers": int(model.config.num_hidden_layers),
        "load_sec": round(load_sec, 1),
        "extract_sec": round(ext_sec, 1),
        "global_shannon_rank": round(shannon_rank(H), 2),
        "global_pr_rank": round(participation_ratio(H), 2),
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    # Clean cached weights after extracting hidden states to save disk space for 32B!
    shutil.rmtree(local_dir, ignore_errors=True)
    return H, labels, meta


def run_exp1_gamma(H, y):
    rng = np.random.default_rng(42)
    T, D = H.shape
    perm_t = rng.permutation(T)
    H_p, y_p = H[perm_t], y[perm_t]
    half = T // 2
    idx_A, idx_B = np.arange(0, half), np.arange(half, T)

    K_list = [2, 3, 4, 5, 6, 8, 10, 12]
    r_list = [2, 4, 8, 12]
    N_SUB = min(128, D // 14)
    n_repeats = 5

    y1, y2, y4 = [], [], []
    p1, p2, p4, a1, a4 = [], [], [], [], []
    pr2, rnom2, ga2, rp2 = [], [], [], []

    for K in K_list:
        for r_dim in r_list:
            c1, c2, c4 = [], [], []
            g1, g2, g4, aa1, aa4 = [], [], [], [], []
            lpr2, lga2, lrp2 = [], [], []
            for rep in range(n_repeats):
                perm_d = rng.permutation(D)
                X_ref = H_p[:, perm_d[:N_SUB]]
                X_grps = [H_p[:, perm_d[(i + 1) * N_SUB:(i + 2) * N_SUB]] for i in range(K)]

                torch.manual_seed(K * 100 + r_dim * 10 + rep)
                enc = nn.Linear(N_SUB, r_dim, bias=False)
                head = nn.Linear(r_dim, 3, bias=False)

                ref_A = X_ref[idx_A]
                mu_A, sd_A = ref_A.mean(0, keepdims=True), ref_A.std(0, keepdims=True) + 1e-5
                Z_ref_A = np.clip((ref_A - mu_A) / sd_A, -5.0, 5.0).astype(np.float32)

                with torch.no_grad():
                    h_ref_A = F.relu(enc(torch.tensor(Z_ref_A))).numpy()
                r_H = shannon_rank(h_ref_A)
                r_PR = participation_ratio(h_ref_A)

                c_grads = []
                for cls in range(3):
                    ic = np.where(y_p[idx_A] == cls)[0]
                    head.zero_grad()
                    hc = F.relu(enc(torch.tensor(Z_ref_A[ic])))
                    yc = torch.tensor(y_p[idx_A][ic], dtype=torch.long)
                    c_grads.append(torch.autograd.grad(F.cross_entropy(head(hc), yc), head.weight)[0].detach().flatten())
                M_ref = torch.stack(c_grads, dim=1)
                U_ref, _, _ = torch.linalg.svd(M_ref, full_matrices=False)
                u_ref2 = U_ref[:, :min(2, U_ref.shape[1])]

                gen = torch.Generator().manual_seed(777 + K * 31 + r_dim * 7 + rep)
                u_rand2, _ = torch.linalg.qr(torch.randn(M_ref.shape[0], 2, generator=gen))

                y_B_t = torch.tensor(y_p[idx_B], dtype=torch.long)
                gs_o, gs_rp, gs_ga = [], [], []
                for i in range(K):
                    g_B = X_grps[i][idx_B]
                    mu_B, sd_B = g_B.mean(0, keepdims=True), g_B.std(0, keepdims=True) + 1e-5
                    Z_g_B = np.clip((g_B - mu_B) / sd_B, -5.0, 5.0).astype(np.float32)
                    head.zero_grad()
                    hi_B = F.relu(enc(torch.tensor(Z_g_B)))
                    gi = torch.autograd.grad(F.cross_entropy(head(hi_B), y_B_t), head.weight)[0].detach().flatten()
                    gs_o.append(project_out_basis(gi, u_ref2))
                    gs_rp.append(project_out_basis(gi, u_rand2))

                    cov_g = np.cov(Z_g_B, rowvar=False) + 1e-3 * np.eye(N_SUB)
                    L_g = np.linalg.cholesky(cov_g)
                    Z_ga = (rng.standard_normal(Z_g_B.shape) @ L_g.T).astype(np.float32)
                    head.zero_grad()
                    hga = F.relu(enc(torch.tensor(Z_ga)))
                    gga = torch.autograd.grad(F.cross_entropy(head(hga), y_B_t), head.weight)[0].detach().flatten()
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
                lpr2.append(1.0 / r_PR); lga2.append(m2_ga); lrp2.append(m2_rp)

            y1.append(np.mean(c1)); y2.append(np.mean(c2)); y4.append(np.mean(c4))
            p1.append(np.mean(g1)); p2.append(np.mean(g2)); p4.append(np.mean(g4))
            a1.append(np.mean(aa1)); a4.append(np.mean(aa4))
            pr2.append(np.mean(lpr2)); rnom2.append(1.0 / float(r_dim))
            ga2.append(np.mean(lga2)); rp2.append(np.mean(lrp2))

    return {
        "n_cells": len(y2),
        "gamma_q1_R2": round(r2_score(y1, p1), 4),
        "asymptotic_q1_R2": round(r2_score(y1, a1), 4),
        "gamma_q2_1_over_rH_R2": round(r2_score(y2, p2), 4),
        "gamma_q4_R2": round(r2_score(y4, p4), 4),
        "asymptotic_q4_R2": round(r2_score(y4, a4), 4),
        "participation_ratio_q2_R2": round(r2_score(y2, pr2), 4),
        "nominal_width_q2_R2": round(r2_score(y2, rnom2), 4),
        "cov_matched_gaussian_q2_R2": round(r2_score(y2, ga2), 4),
        "random_2d_proj_q2_R2": round(r2_score(y2, rp2), 4),
    }


def run_exp2_prospective(H, y):
    rng = np.random.default_rng(123)
    T, D = H.shape
    perm = rng.permutation(T)
    H_p, y_p = H[perm], y[perm]
    half = T // 2
    H_cal, y_cal = H_p[:half], y_p[:half]
    H_te, y_te = H_p[half:], y_p[half:]

    mu, sd = H_cal.mean(0, keepdims=True), H_cal.std(0, keepdims=True) + 1e-5
    Z_cal, Z_te = (H_cal - mu) / sd, (H_te - mu) / sd
    _, _, Vt = np.linalg.svd(Z_cal, full_matrices=False)

    def measure_interf(Z_tr, y_tr, r_dim, M, seed=0):
        V_r = Vt[:r_dim].T
        X_tr = Z_tr @ V_r
        r_eff = shannon_rank(X_tr)
        g_rng = np.random.default_rng(seed)
        vecs = []
        for _ in range(M):
            w = np.zeros((r_dim, 3), dtype=np.float64)
            target_shift = g_rng.standard_normal((r_dim, 3)) * 0.25
            for _ in range(35):
                logits = X_tr @ w
                logits -= logits.max(axis=1, keepdims=True)
                probs = np.exp(logits); probs /= probs.sum(axis=1, keepdims=True)
                grad = (X_tr.T @ (probs - np.eye(3)[y_tr])) / len(y_tr) + 0.05 * target_shift
                w -= 0.15 * grad
            vecs.append(w.flatten() / (np.linalg.norm(w) + 1e-12))
        vecs = np.array(vecs)
        cos_m = vecs @ vecs.T
        off = cos_m[np.triu_indices(M, k=1)]
        return r_eff, float(np.mean(off ** 2))

    # Calibrate strictly at K=2 on calibration split
    cal_r, cal_i = [], []
    for rd in [4, 8, 16, 32]:
        re, intf = measure_interf(Z_cal, y_cal, rd, M=2, seed=rd)
        cal_r.append(re); cal_i.append(intf)
    kappa_hat = float(np.mean(np.array(cal_r) * np.array(cal_i)))
    mu_hat = 0.35

    M_unseen = [3, 4, 6, 8, 10]
    frozen_preds = {str(M): round((kappa_hat / mu_hat) * (M - 1.0), 4) for M in M_unseen}
    sha_hex = hashlib.sha256(json.dumps(frozen_preds, sort_keys=True).encode()).hexdigest()

    r_sweep = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48]
    rows = []
    for M in M_unseen:
        rs_o, gs = [], []
        for rd in r_sweep:
            re, intf = measure_interf(Z_te, y_te, rd, M=M, seed=M * 100 + rd)
            rs_o.append(re); gs.append(mu_hat - (M - 1.0) * intf)
        rs_o, gs = np.array(rs_o), np.array(gs)
        flipped = bool(gs[0] < 0 and gs[-1] > 0)
        r_cross = None
        for i in range(len(gs) - 1):
            if gs[i] <= 0 < gs[i + 1]:
                frac = -gs[i] / (gs[i + 1] - gs[i] + 1e-12)
                r_cross = float(rs_o[i] + frac * (rs_o[i + 1] - rs_o[i]))
                break
        rows.append({"M": M, "pred_T1_frozen": frozen_preds[str(M)],
                     "r_crit_obs": round(r_cross, 3) if r_cross is not None else None,
                     "signed_flip": flipped})

    valid = [r for r in rows if r["r_crit_obs"] is not None]
    y_o = np.array([r["r_crit_obs"] for r in valid])
    y_p = np.array([r["pred_T1_frozen"] for r in valid])
    Ms_v = np.array([r["M"] for r in valid], dtype=float)
    slope = float(np.polyfit(np.log(Ms_v - 1.0), np.log(y_o), 1)[0]) if len(valid) >= 3 else 1.0
    r_val, p_val = stats.pearsonr(y_o, y_p) if len(valid) >= 3 else (0.0, 1.0)
    return {
        "frozen_sha256": sha_hex,
        "n_flips": f"{sum(r['signed_flip'] for r in rows)}/{len(rows)}",
        "zero_refit_R2": round(r2_score(y_o, y_p), 4) if len(valid) >= 2 else None,
        "mae": round(float(np.mean(np.abs(y_o - y_p))), 3) if len(valid) >= 1 else None,
        "pearson_r": round(float(r_val), 4),
        "pearson_p": float(p_val),
        "scale_free_alpha": round(1.0 / slope, 4) if slope > 0.1 else None,
        "rows": rows,
    }


def run_exp3_virtual_spines(H, y):
    device = torch.device("cuda")
    H_t = torch.tensor(H, dtype=torch.float32, device=device)
    H_t = (H_t - H_t.mean(0, keepdim=True)) / (H_t.std(0, keepdim=True) + 1e-5)
    y_t = torch.tensor(y, dtype=torch.long, device=device)
    D = H.shape[1]
    phases = [0, 1, 2, 0, 1]
    n_seeds = 5
    res = {k: {"online_acc": [], "return_acc": [], "slots": [], "evals": []}
           for k in ["Static", "SingleSlot_FT", "Fixed_8", "VirtualSpines_FE"]}

    for seed in range(n_seeds):
        torch.manual_seed(300 + seed)
        rng = np.random.default_rng(300 + seed)
        sx, sy, sp = [], [], []
        for p_idx, reg in enumerate(phases):
            idx = rng.choice(len(H), size=60, replace=False)
            sx.append(H_t[idx]); sy.append((y_t[idx] + reg) % 3); sp.extend([p_idx] * 60)
        X_s, Y_s = torch.cat(sx, dim=0), torch.cat(sy, dim=0)
        is_ret = np.array(sp) >= 3

        w_st = torch.zeros(D, 3, device=device)
        for t in range(30):
            x, yt = X_s[t:t + 1], Y_s[t:t + 1]
            pr = F.softmax(x @ w_st, dim=1); pr[0, yt] -= 1.0
            w_st -= 0.01 * (x.T @ pr)
        pst = (X_s @ w_st).argmax(dim=1)
        res["Static"]["online_acc"].append(float((pst == Y_s).float().mean().item() * 100))
        res["Static"]["return_acc"].append(float((pst[is_ret] == Y_s[is_ret]).float().mean().item() * 100))
        res["Static"]["slots"].append(1.0); res["Static"]["evals"].append(1.0)

        w_ft = torch.zeros(D, 3, device=device)
        cft = []
        for t in range(len(X_s)):
            x, yt = X_s[t:t + 1], Y_s[t:t + 1]
            lg = x @ w_ft; cft.append(float((lg.argmax(dim=1) == yt).item()))
            pr = F.softmax(lg, dim=1); pr[0, yt] -= 1.0
            w_ft -= 0.02 * (x.T @ pr)
        cft = np.array(cft)
        res["SingleSlot_FT"]["online_acc"].append(float(cft.mean() * 100))
        res["SingleSlot_FT"]["return_acc"].append(float(cft[is_ret].mean() * 100))
        res["SingleSlot_FT"]["slots"].append(1.0); res["SingleSlot_FT"]["evals"].append(1.0)

        for name, max_s, b0, gc_w in [("Fixed_8", 8, 0.0, 0.0), ("VirtualSpines_FE", 8, 0.20, 0.05)]:
            slots = [torch.zeros(D, 3, device=device) for _ in range(max_s)] if name == "Fixed_8" else [torch.zeros(D, 3, device=device)]
            corr, evs = [], []
            for t in range(len(X_s)):
                x, yt = X_s[t:t + 1], Y_s[t:t + 1]
                losses = [float(F.cross_entropy(x @ w, yt).item()) for w in slots]
                evs.append(len(slots))
                bi = int(np.argmin(losses))
                if name == "VirtualSpines_FE" and len(slots) < max_s and (losses[bi] - float(np.log(3.0))) > (b0 + gc_w * float(np.log(1.0 + len(slots)))):
                    slots.append(torch.zeros(D, 3, device=device))
                    act = len(slots) - 1
                else:
                    act = bi
                lg = x @ slots[act]; corr.append(float((lg.argmax(dim=1) == yt).item()))
                pr = F.softmax(lg, dim=1); pr[0, yt] -= 1.0
                slots[act] -= 0.025 * (x.T @ pr)
            corr = np.array(corr)
            res[name]["online_acc"].append(float(corr.mean() * 100))
            res[name]["return_acc"].append(float(corr[is_ret].mean() * 100))
            res[name]["slots"].append(float(len(slots)))
            res[name]["evals"].append(float(np.mean(evs)))

    summary = {k: {m: round(float(np.mean(a)), 2) for m, a in v.items()} for k, v in res.items()}
    summary["mem_reduction_vs_fixed8_pct"] = round(100.0 * (1.0 - summary["VirtualSpines_FE"]["slots"] / summary["Fixed_8"]["slots"]), 1)
    summary["eval_reduction_vs_fixed8_pct"] = round(100.0 * (1.0 - summary["VirtualSpines_FE"]["evals"] / summary["Fixed_8"]["evals"]), 1)
    return summary


def run_exp4_a10_cuda_hardware():
    print("[Exp 4] Real NVIDIA A10 CUDA GPU equal-wall-clock phase & torch.cuda.max_memory_allocated()...", flush=True)
    device = torch.device("cuda")
    d_in, d_hid, d_out = 64, 512, 5
    batch_size, n_steps, n_seeds = 64, 160, 8
    taus = [0, 4, 8, 16, 32]
    out_tau = {}

    # Global autograd warmup
    _wn = nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(), nn.Linear(d_hid, d_out)).to(device)
    F.cross_entropy(_wn(torch.randn(batch_size, d_in, device=device)), torch.zeros(batch_size, dtype=torch.long, device=device)).backward()
    del _wn; gc.collect(); torch.cuda.empty_cache()

    for tau in taus:
        bp_ms, loc_ms, mp3_ms = [], [], []
        bp_mem, loc_mem, mp3_mem = [], [], []
        bp_acc, loc_acc, mp3_acc = [], [], []
        mp3_share = []

        for seed in range(n_seeds):
            torch.manual_seed(400 + seed)
            rng = np.random.default_rng(400 + seed)
            W1 = rng.standard_normal((d_in, d_out)) / np.sqrt(d_in)
            W2 = rng.standard_normal((d_in, d_out)) / np.sqrt(d_in)
            Xs = [torch.tensor(rng.standard_normal((batch_size, d_in)).astype(np.float32), device=device) for _ in range(n_steps)]
            ys = [torch.tensor(np.argmax(Xs[t].cpu().numpy() @ (W1 if t < n_steps // 2 else W2), axis=1).astype(np.int64), device=device) for t in range(n_steps)]

            # 1. Delayed Global BP
            gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
            base_bp = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            net_bp = nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(), nn.Linear(d_hid, d_out)).to(device)
            opt_bp = torch.optim.SGD(net_bp.parameters(), lr=0.15)
            gq, corr = [], 0
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for t in range(n_steps):
                logits = net_bp(Xs[t])
                corr += int((logits.argmax(dim=1) == ys[t]).sum().item())
                opt_bp.zero_grad(set_to_none=True)
                F.cross_entropy(logits, ys[t]).backward()
                gq.append((t + tau, [p.grad.detach().clone() for p in net_bp.parameters()]))
                while gq and gq[0][0] <= t:
                    _, og = gq.pop(0)
                    for p, g in zip(net_bp.parameters(), og):
                        p.grad = g
                    opt_bp.step()
            torch.cuda.synchronize()
            bp_ms.append((time.perf_counter() - t0) * 1000.0 / n_steps)
            bp_mem.append(max(0, torch.cuda.max_memory_allocated() - base_bp) / 1024.0)
            bp_acc.append(100.0 * corr / (n_steps * batch_size))
            del gq, net_bp, opt_bp

            # 2. Local FastDelta
            gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
            base_loc = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            net_l = nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(), nn.Linear(d_hid, d_out)).to(device)
            corr = 0
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                for t in range(n_steps):
                    h = F.relu(net_l[0](Xs[t]))
                    logits = net_l[2](h)
                    corr += int((logits.argmax(dim=1) == ys[t]).sum().item())
                    pr = F.softmax(logits, dim=1)
                    pr[torch.arange(batch_size, device=device), ys[t]] -= 1.0
                    err = pr / batch_size
                    net_l[2].weight.add_(err.T @ h, alpha=-0.25)
                    net_l[2].bias.add_(err.sum(dim=0), alpha=-0.25)
            torch.cuda.synchronize()
            loc_ms.append((time.perf_counter() - t0) * 1000.0 / n_steps)
            loc_mem.append(max(0, torch.cuda.max_memory_allocated() - base_loc) / 1024.0)
            loc_acc.append(100.0 * corr / (n_steps * batch_size))
            del net_l

            # 3. Stochastic Gibbs MP3 (measured warmup latencies, exact post-step wall-step tau)
            gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
            w_n = nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(), nn.Linear(d_hid, d_out)).to(device)
            w_o = torch.optim.SGD(w_n.parameters(), lr=0.15)
            torch.cuda.synchronize(); tw0 = time.perf_counter()
            with torch.no_grad():
                for w in range(10):
                    hw = F.relu(w_n[0](Xs[w])); lw = w_n[2](hw)
                    pw = F.softmax(lw, dim=1); pw[torch.arange(batch_size, device=device), ys[w]] -= 1.0
                    ew = pw / batch_size; w_n[2].weight.add_(ew.T @ hw, alpha=-0.25); w_n[2].bias.add_(ew.sum(dim=0), alpha=-0.25)
            torch.cuda.synchronize(); c_loc = (time.perf_counter() - tw0) * 1000.0 / 10.0
            tw1 = time.perf_counter()
            for w in range(10):
                w_o.zero_grad(set_to_none=True); F.cross_entropy(w_n(Xs[w]), ys[w]).backward(); w_o.step()
            torch.cuda.synchronize(); c_bp = (time.perf_counter() - tw1) * 1000.0 / 10.0
            del w_n, w_o; gc.collect(); torch.cuda.empty_cache()

            base_m = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            net_m = nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(), nn.Linear(d_hid, d_out)).to(device)
            opt_m = torch.optim.SGD(net_m.parameters(), lr=0.15)
            rg = np.random.default_rng(900 + seed)
            gqm, corr, lsteps = [], 0, 0
            eb, el = 1.6, 1.6
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for t in range(n_steps):
                ql = float(1.0 / (1.0 + np.exp(-np.clip((-(el + 0.2 * c_loc) - (-(eb + 0.2 * c_bp))) / 0.15, -20.0, 20.0))))
                if rg.random() < ql:
                    lsteps += 1
                    with torch.no_grad():
                        h = F.relu(net_m[0](Xs[t])); lg = net_m[2](h)
                        corr += int((lg.argmax(dim=1) == ys[t]).sum().item())
                        pr = F.softmax(lg, dim=1)
                        lv = float((-torch.log(pr[torch.arange(batch_size, device=device), ys[t]].clamp(min=1e-7))).mean().item())
                        pr[torch.arange(batch_size, device=device), ys[t]] -= 1.0
                        err = pr / batch_size; net_m[2].weight.add_(err.T @ h, alpha=-0.25); net_m[2].bias.add_(err.sum(dim=0), alpha=-0.25)
                    el = 0.8 * el + 0.2 * lv
                else:
                    lg = net_m(Xs[t]); corr += int((lg.argmax(dim=1) == ys[t]).sum().item())
                    ls = F.cross_entropy(lg, ys[t]); lv = float(ls.item())
                    opt_m.zero_grad(set_to_none=True); ls.backward()
                    gqm.append((t + tau, [p.grad.detach().clone() for p in net_m.parameters()]))
                    eb = 0.8 * eb + 0.2 * lv
                while gqm and gqm[0][0] <= t:
                    _, og = gqm.pop(0)
                    for p, g in zip(net_m.parameters(), og):
                        p.grad = g
                    opt_m.step()
            torch.cuda.synchronize()
            mp3_ms.append((time.perf_counter() - t0) * 1000.0 / n_steps)
            mp3_mem.append(max(0, torch.cuda.max_memory_allocated() - base_m) / 1024.0)
            mp3_acc.append(100.0 * corr / (n_steps * batch_size))
            mp3_share.append(100.0 * lsteps / n_steps)
            del gqm, net_m, opt_m, Xs, ys

        out_tau[str(tau)] = {
            "bp_wall_ms": {"mean": round(float(np.mean(bp_ms)), 4), "sd": round(float(np.std(bp_ms, ddof=1)), 4)},
            "local_wall_ms": {"mean": round(float(np.mean(loc_ms)), 4), "sd": round(float(np.std(loc_ms, ddof=1)), 4)},
            "mp3_wall_ms": {"mean": round(float(np.mean(mp3_ms)), 4), "sd": round(float(np.std(mp3_ms, ddof=1)), 4)},
            "local_wall_reduction_pct": round(100.0 * (1.0 - np.mean(loc_ms) / np.mean(bp_ms)), 1),
            "bp_peak_vram_kb": round(float(np.mean(bp_mem)), 1),
            "local_peak_vram_kb": round(float(np.mean(loc_mem)), 1),
            "mp3_peak_vram_kb": round(float(np.mean(mp3_mem)), 1),
            "local_vram_reduction_pct": round(100.0 * (1.0 - np.mean(loc_mem) / max(np.mean(bp_mem), 1e-6)), 1),
            "mp3_vram_reduction_pct": round(100.0 * (1.0 - np.mean(mp3_mem) / max(np.mean(bp_mem), 1e-6)), 1),
            "bp_acc_pct": round(float(np.mean(bp_acc)), 2),
            "local_acc_pct": round(float(np.mean(loc_acc)), 2),
            "mp3_acc_pct": round(float(np.mean(mp3_acc)), 2),
            "mp3_local_share_pct": round(float(np.mean(mp3_share)), 1),
            "acc_per_ms": {
                "bp": round(float(np.mean(bp_acc) / np.mean(bp_ms)), 1),
                "local": round(float(np.mean(loc_acc) / np.mean(loc_ms)), 1),
                "mp3": round(float(np.mean(mp3_acc) / np.mean(mp3_ms)), 1),
            },
        }
    return out_tau


def save_out(out):
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    print(f"[Saved] {OUT_PATH}", flush=True)


def main():
    ensure_deps()
    t0 = time.time()
    out = {
        "meta": {
            "gpu_name": torch.cuda.get_device_name(0),
            "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1),
        },
        "models": {},
    }
    # Step 1: Run fast real NVIDIA A10 CUDA hardware audit first (~15s!)
    out["a10_cuda_hardware_phase"] = run_exp4_a10_cuda_hardware()
    save_out(out)

    # Step 2: Frontier scaling ladder: 7.6B (native bf16) -> 14.8B (4-bit NF4) -> 32.5B (4-bit NF4)
    ladder = [
        ("Qwen/Qwen2.5-7B", False, 7.6),
        ("Qwen/Qwen2.5-14B", True, 14.8),
        ("Qwen/Qwen2.5-32B", True, 32.5),
    ]
    for model_id, use_4bit, nom_b in ladder:
        try:
            H, y, m_meta = extract_hidden_states(model_id, use_4bit=use_4bit, nominal_b=nom_b)
            e1 = run_exp1_gamma(H, y)
            e2 = run_exp2_prospective(H, y)
            e3 = run_exp3_virtual_spines(H, y)
            out["models"][model_id] = {
                "meta": m_meta,
                "exp1_gamma_moment_law": e1,
                "exp2_blind_prospective_rcrit": e2,
                "exp3_virtual_spines_continual": e3,
            }
            out["meta"]["total_wall_sec"] = round(time.time() - t0, 1)
            save_out(out)
            print(f"[DONE {model_id}] q2_R2={e1['gamma_q2_1_over_rH_R2']}, flips={e2['n_flips']}, rcrit_R2={e2['zero_refit_R2']}, VS_ret={e3['VirtualSpines_FE']['return_acc']}% (-{e3['mem_reduction_vs_fixed8_pct']}% mem)", flush=True)
        except Exception as e:
            print(f"[WARN {model_id}] Failed: {e}", flush=True)
            out["models"][model_id] = {"error": str(e)}
            save_out(out)

    print("=== A10 FRONTIER SCALING SUITE FINISHED ===", flush=True)


if __name__ == "__main__":
    main()
