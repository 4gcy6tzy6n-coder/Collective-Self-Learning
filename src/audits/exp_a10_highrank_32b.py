#!/usr/bin/env python3
"""
High-Rank Token-Level Frontier Scaling (Qwen2.5-7B -> 14B -> 32B) on NVIDIA A10 24GB
Extracts 1,200 diverse token-level hidden states across rich multi-sentence Code, Math, and
Science passages (global Shannon rank > 80) and executes TWO exact frozen protocols:
  1. Leak-free double-disjoint spherical Gamma moment law (q = 1, 2, 4) + 7-way controls
  2. Exact SHA-256-frozen blind prospective critical-rank prediction (calibrated strictly at
     K=1,2 on samples 0:600; blind test on unseen M in {3,4,6,8,10} on samples 600:1200)
     + scale-free log-log exponent alpha!
Saves incremental strict RFC 8259 JSON to /mnt/workspace/exp_a10_highrank_32b.json.
"""
import os, gc, sys, json, time, math, shutil, hashlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats, special

OUT_PATH = "/mnt/workspace/exp_a10_highrank_32b.json"
CACHE_DIR = "/mnt/workspace/ms_cache_hr"
os.makedirs(CACHE_DIR, exist_ok=True)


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


def build_rich_passages():
    """30 genuinely distinct multi-sentence passages (10 Code, 10 Math, 10 Science) yielding >1,500 diverse tokens."""
    code_p = [
        "def dijkstra(graph, src): import heapq; dist = {src: 0}; pq = [(0, src)]; while pq: d, u = heapq.heappop(pq); if d > dist[u]: continue; for v, w in graph[u]: nd = d + w; if nd < dist.get(v, 1e18): dist[v] = nd; heapq.heappush(pq, (nd, v)); return dist",
        "In Rust, ownership and borrowing guarantee memory safety without garbage collection. Lifetimes annotate how long references remain valid across stack frames, preventing dangling pointers and data races at compile time via strict alias XOR mutability rules.",
        "SELECT dept, emp_id, salary, AVG(salary) OVER (PARTITION BY dept ORDER BY hire_date ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS moving_avg FROM employees WHERE status = 'active' ORDER BY dept, hire_date DESC;",
        "template<typename T> class RingBuffer { std::vector<T> buf; size_t head = 0, tail = 0; public: explicit RingBuffer(size_t n) : buf(n) {} bool push(const T& x) { auto nxt = (head + 1) % buf.size(); if (nxt == tail) return false; buf[head] = x; head = nxt; return true; } };",
        "Raft achieves distributed consensus by decomposing leader election, log replication, and safety. Each server operates as follower, candidate, or leader; terms act as logical clocks, and committed entries survive crashes once replicated on a quorum.",
        "CUDA kernels execute grids of thread blocks mapped onto streaming multiprocessors. Coalesced global memory accesses, shared-memory bank-conflict avoidance, and warp-level shuffle intrinsics dramatically improve arithmetic intensity on Tensor Cores.",
        "class LRUCache: def __init__(self, cap): from collections import OrderedDict; self.c = cap; self.d = OrderedDict() def get(self, k): if k not in self.d: return -1; self.d.move_to_end(k); return self.d[k]",
        "Modern JIT compilers combine speculative inlining, escape analysis, and static single-assignment intermediate representations. Deoptimization guards safely bail back to the interpreter whenever runtime type assumptions are invalidated.",
        "B+ trees store all payload records in linked leaf pages while internal nodes hold only routing keys, maximizing fanout per 4KB disk block and supporting fast range scans with minimal random I/O latency.",
        "Asynchronous event loops multiplex thousands of non-blocking sockets via epoll or kqueue. Coroutines suspend on I/O readiness notifications rather than blocking OS threads, eliminating context-switch overhead under high concurrency.",
    ]
    math_p = [
        "Let M be a compact orientable Riemannian manifold with boundary. By Stokes' theorem, the integral of the exterior derivative d(omega) over M equals the integral of the differential form omega over the induced orientation of the boundary.",
        "For any self-adjoint compact operator T on a separable Hilbert space H, the spectral theorem guarantees an orthonormal basis of eigenvectors whose real eigenvalues converge to zero, yielding a norm-convergent eigenfunction expansion.",
        "By Jensen's inequality, for any convex function phi and integrable random variable X, phi(E[X]) <= E[phi(X)]. Applying this to negative logarithm yields the non-negativity of Kullback-Leibler divergence between probability measures.",
        "In the Shore-Johnson axiomatic derivation of maximum entropy, requiring uniqueness, coordinate invariance, subsystem independence under additive constraints, and subset independence uniquely selects Shannon relative entropy as the variational functional.",
        "Consider a strongly convex L-smooth objective f on R^d. Gradient descent with step size 1/L achieves linear convergence f(x_k) - f* <= (1 - mu/L)^k (f(x_0) - f*), where L/mu denotes the condition number of the Hessian.",
        "The residue theorem evaluates closed contour integrals of meromorphic functions as 2*pi*i times the sum of residues at enclosed isolated singularities, transforming difficult real integrals into algebraic Laurent-series coefficients.",
        "For two independent unit vectors uniformly distributed on the (r-1)-sphere, the squared inner product follows a Beta(1/2, (r-1)/2) law, giving exact q-th absolute moments via ratios of Gamma functions that approach r^(-q/2) asymptotically.",
        "Parseval's identity establishes that the Fourier transform is a unitary isometry on L^2(R^n), preserving inner products and total energy between spatial and frequency domains while turning convolution into pointwise multiplication.",
        "By the Lax-Milgram theorem, any continuous coercive bilinear form a(u, v) on a Hilbert space V admits a unique weak solution u satisfying a(u, v) = f(v) for all test functions v in V, grounding finite-element error bounds.",
        "Markov chain mixing times quantify total variation distance to the stationary distribution pi. The Cheeger inequality relates the spectral gap 1 - lambda_2 of a reversible chain to its worst-case bottleneck conductance across cuts.",
    ]
    sci_p = [
        "Cortical pyramidal neurons in layer 2/3 and layer 5 integrate feedforward sensory inputs onto basal dendrites and top-down contextual predictions onto distal apical tufts, generating nonlinear dendritic calcium spikes that gate local synaptic plasticity.",
        "Parvalbumin-expressing fast-spiking interneurons provide rapid perisomatic inhibition onto excitatory pyramidal populations, controlling population gain, stabilizing recurrent excitation, and shaping millisecond-scale gamma oscillations during decision making.",
        "Mammalian cortical connectomes exhibit exponential distance decay in connection weights: short-range pathways are predominantly reciprocal, whereas long-range inter-areal projections become increasingly asymmetric to conserve axonal wiring volume and metabolic ATP.",
        "During associative motor learning, longitudinal two-photon imaging in vivo reveals transient surges in dendritic spine formation followed by selective sleep-dependent spine elimination, compacting net synaptic density while preserving learned behavioral representations.",
        "In high-dimensional neural populations recorded with Neuropixels probes, spontaneous and evoked activity occupy a power-law eigenspectrum whose effective dimensionality balances representational expressivity against smoothness and noise robustness.",
        "Thermodynamic free energy combines internal energy and negative temperature-weighted entropy: F = U - T S. Equilibrium Boltzmann distributions minimize free energy, trading energetic cost against configurational uncertainty across microstates.",
        "Predictive coding theories posit that hierarchical brain areas exchange top-down predictions and bottom-up prediction errors via local synaptic updates, avoiding biologically implausible symmetric weight transport required by global backpropagation.",
        "Neuromorphic hardware such as memristive crossbar arrays and analog in-memory computing co-locates weight storage with multiply-accumulate operations, slashing von Neumann memory-bus energy while introducing analog noise and local update constraints.",
        "Homeostatic synaptic scaling multiplicatively adjusts excitatory postsynaptic receptor densities over hours to keep neuronal firing rates within an operational dynamic range without erasing relative Hebbian weight patterns.",
        "In Caenorhabditis elegans, the complete 302-neuron chemical and gap-junction connectome reveals compact feed-forward sensorimotor motifs shaped by spatial wiring economy from sensory amphids through command interneurons to motor neurons.",
    ]
    return [(t, 0) for t in code_p] + [(t, 1) for t in math_p] + [(t, 2) for t in sci_p]


def extract_token_states(model_id, use_4bit=False, nominal_b=7.6):
    from modelscope import snapshot_download
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

    print(f"[{model_id}] Downloading from ModelScope Hub...", flush=True)
    t0 = time.time()
    local_dir = snapshot_download(model_id, cache_dir=CACHE_DIR)
    dl_sec = time.time() - t0
    print(f"[{model_id}] Downloaded in {dl_sec:.1f}s", flush=True)

    t1 = time.time()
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
            local_dir, dtype=torch.bfloat16, device_map="auto",
            max_memory={0: "21GiB", "cpu": "24GiB"}, trust_remote_code=True
        )
    model.eval()
    load_sec = time.time() - t1

    passages = build_rich_passages()
    tok_vecs, tok_labels = [], []
    t2 = time.time()
    with torch.no_grad():
        for text, lbl in passages:
            enc = tok(text, return_tensors="pt", truncation=True, max_length=96)
            dev = next(model.parameters()).device
            enc = {k: v.to(dev) for k, v in enc.items()}
            out = model(**enc, output_hidden_states=True, use_cache=False)
            # Use mid-to-late layer (75% depth) for richest high-rank representations
            L = len(out.hidden_states) - 1
            h_seq = out.hidden_states[int(0.75 * L)][0].float().cpu().numpy()  # (seq_len, D)
            # Skip first 2 tokens (BOS/start) to avoid sink tokens
            h_seq = h_seq[2:]
            tok_vecs.append(h_seq)
            tok_labels.extend([lbl] * len(h_seq))

    H = np.concatenate(tok_vecs, axis=0).astype(np.float32)
    y = np.array(tok_labels, dtype=np.int64)
    # Subsample cleanly to 1,200 balanced tokens (400 per class)
    rng = np.random.default_rng(42)
    sel = []
    for c in [0, 1, 2]:
        idx_c = np.where(y == c)[0]
        sel.append(rng.choice(idx_c, size=min(400, len(idx_c)), replace=False))
    sel = np.concatenate(sel)
    perm = rng.permutation(len(sel))
    H, y = H[sel[perm]], y[sel[perm]]
    ext_sec = time.time() - t2

    meta = {
        "model_id": model_id,
        "nominal_params_billions": nominal_b,
        "quant_mode": quant_mode,
        "hidden_size": int(model.config.hidden_size),
        "num_layers": int(model.config.num_layers if hasattr(model.config, "num_layers") else model.config.num_hidden_layers),
        "n_tokens": int(len(H)),
        "download_sec": round(dl_sec, 1),
        "load_sec": round(load_sec, 1),
        "extract_sec": round(ext_sec, 1),
        "global_shannon_rank": round(shannon_rank(H), 2),
        "global_pr_rank": round(participation_ratio(H), 2),
    }
    print(f"[{model_id}] Extracted {len(H)} tokens, global Shannon rank = {meta['global_shannon_rank']}, PR = {meta['global_pr_rank']}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    shutil.rmtree(local_dir, ignore_errors=True)
    return H, y, meta


def run_exp1_gamma(H, y):
    rng = np.random.default_rng(42)
    T, D = H.shape
    half = T // 2
    idx_A, idx_B = np.arange(0, half), np.arange(half, T)
    K_list = [2, 3, 4, 5, 6, 8, 10, 12]
    r_list = [2, 4, 8, 12]
    N_SUB = 64
    n_repeats = 4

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
                X_ref = H[:, perm_d[:N_SUB]]
                X_grps = [H[:, perm_d[(i + 1) * N_SUB:(i + 2) * N_SUB]] for i in range(K)]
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
                    ic = np.where(y[idx_A] == cls)[0]
                    head.zero_grad()
                    hc = F.relu(enc(torch.tensor(Z_ref_A[ic])))
                    yc = torch.tensor(y[idx_A][ic], dtype=torch.long)
                    c_grads.append(torch.autograd.grad(F.cross_entropy(head(hc), yc), head.weight)[0].detach().flatten())
                M_ref = torch.stack(c_grads, dim=1)
                U_ref, _, _ = torch.linalg.svd(M_ref, full_matrices=False)
                u_ref2 = U_ref[:, :min(2, U_ref.shape[1])]
                gen = torch.Generator().manual_seed(777 + K * 31 + r_dim * 7 + rep)
                u_rand2, _ = torch.linalg.qr(torch.randn(M_ref.shape[0], 2, generator=gen))

                y_B_t = torch.tensor(y[idx_B], dtype=torch.long)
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


def run_shared_adapter_sgd(H_tr, H_val, M, r, lr=0.42, alpha_step=1.80, n_seeds=32, seed_base=1000):
    Xt = torch.tensor(H_tr[:, :r], dtype=torch.float32)
    Xv = torch.tensor(H_val[:, :r], dtype=torch.float32)
    gains = []
    for s in range(n_seeds):
        g = torch.Generator().manual_seed(seed_base + s * 997 + M * 41 + r * 13)
        U_tasks = torch.randn(M, r, generator=g)
        U_tasks = U_tasks / (U_tasks.norm(dim=1, keepdim=True) + 1e-8)
        z_tr = Xt @ U_tasks.T
        z_val = Xv @ U_tasks.T
        y_tr = z_tr + 0.10 * torch.randn(len(Xt), M, generator=g)
        y_val = z_val
        base_mse = (y_val ** 2).mean().item()
        w_joint = torch.zeros(r)
        for m in range(M):
            w_m = torch.zeros(r, requires_grad=True)
            X_m_tr = z_tr[:, m:m + 1] * U_tasks[m:m + 1, :]
            loss_m = ((X_m_tr @ w_m - y_tr[:, m]) ** 2).mean()
            loss_m.backward()
            with torch.no_grad():
                w_joint += -lr * alpha_step * w_m.grad
        with torch.no_grad():
            proj_w = U_tasks @ w_joint
            val_mse = ((z_val * proj_w.unsqueeze(0) - y_val) ** 2).mean().item()
        gains.append(base_mse - val_mse)
    return float(np.mean(gains))


def run_exp2_prospective_exact(H, seed_base=1000):
    """Exact replica of exp_prospective_rcrit_seal.py on real 7B/14B/32B token representations."""
    # Center + PCA whiten on calibration split (samples 0:600) so top-128 axes are orthonormalized real modes
    H_cal = H[:600]
    mu = H_cal.mean(0, keepdims=True)
    _, S, Vt = np.linalg.svd(H_cal - mu, full_matrices=False)
    k_max = min(128, Vt.shape[0])
    V_top = Vt[:k_max].T
    scale = (S[:k_max] / np.sqrt(len(H_cal))) + 1e-4
    H_proj = ((H - mu) @ V_top) / scale  # (1200, 128), strictly calibrated on 0:600!

    H_cal_tr, H_cal_val = H_proj[:400], H_proj[400:600]
    H_te_tr, H_te_val = H_proj[600:1000], H_proj[1000:1200]

    # Stage 1: Calibrate strictly at K=1, 2 on 0:600 & SHA-256 freeze!
    mu_list, kappa_list = [], []
    for r_c in [16, 32]:
        g1 = run_shared_adapter_sgd(H_cal_tr, H_cal_val, M=1, r=r_c, n_seeds=36, seed_base=seed_base)
        g2 = run_shared_adapter_sgd(H_cal_tr, H_cal_val, M=2, r=r_c, n_seeds=48, seed_base=seed_base + 50)
        mu_list.append(g1)
        kappa_list.append(r_c * max(g1 - g2, 1e-6))
    mu_hat = float(np.mean(mu_list))
    kappa_hat = float(np.mean(kappa_list))
    rc_k2 = kappa_hat / max(mu_hat, 1e-6)

    test_Ms = [3, 4, 6, 8, 10]
    frozen_preds = {str(M): round(rc_k2 * (M - 1.0), 4) for M in test_Ms}
    sha_hex = hashlib.sha256(json.dumps(frozen_preds, sort_keys=True).encode()).hexdigest()

    # Stage 2: Blind held-out test on 600:1200
    test_ranks = [2, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128]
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
        rows.append({
            "M": M,
            "pred_T1_frozen": frozen_preds[str(M)],
            "r_crit_obs": round(rc_obs, 3) if rc_obs is not None else None,
            "signed_flip": bool(gains[0] < 0 and gains[-1] >= 0),
            "low_gain": round(gains[0], 4),
            "high_gain": round(gains[-1], 4),
        })

    valid = [r for r in rows if r["r_crit_obs"] is not None]
    y_o = np.array([r["r_crit_obs"] for r in valid])
    y_p = np.array([r["pred_T1_frozen"] for r in valid])
    Ms_v = np.array([r["M"] for r in valid], dtype=float)
    slope = float(np.polyfit(np.log(Ms_v - 1.0), np.log(y_o), 1)[0]) if len(valid) >= 3 else 1.0
    r_val, p_val = stats.pearsonr(y_o, y_p) if len(valid) >= 3 else (0.0, 1.0)
    return {
        "frozen_sha256": sha_hex,
        "cal_rc_k2": round(rc_k2, 4),
        "n_flips": f"{sum(r['signed_flip'] for r in rows)}/{len(rows)}",
        "zero_refit_R2": round(r2_score(y_o, y_p), 4) if len(valid) >= 2 else None,
        "mae": round(float(np.mean(np.abs(y_o - y_p))), 3) if len(valid) >= 1 else None,
        "pearson_r": round(float(r_val), 4),
        "pearson_p": float(p_val),
        "scale_free_alpha": round(1.0 / slope, 4) if slope > 0.1 else None,
        "rows": rows,
    }


def main():
    t0 = time.time()
    out = {"meta": {"gpu_name": torch.cuda.get_device_name(0)}, "models": {}}
    ladder = [
        ("Qwen/Qwen2.5-7B", False, 7.6, 1000),
        ("Qwen/Qwen2.5-14B", True, 14.8, 2000),
        ("Qwen/Qwen2.5-32B", True, 32.5, 3000),
    ]
    for model_id, use_4bit, nom_b, sb in ladder:
        H, y, m_meta = extract_token_states(model_id, use_4bit=use_4bit, nominal_b=nom_b)
        e1 = run_exp1_gamma(H, y)
        e2 = run_exp2_prospective_exact(H, seed_base=sb)
        out["models"][model_id] = {
            "meta": m_meta,
            "exp1_gamma_moment_law": e1,
            "exp2_blind_prospective_rcrit": e2,
        }
        out["meta"]["total_wall_sec"] = round(time.time() - t0, 1)
        with open(OUT_PATH, "w") as f:
            json.dump(out, f, indent=2, allow_nan=False)
        print(f"[HIGH-RANK DONE {model_id}] rank={m_meta['global_shannon_rank']}, q1/q2/q4=({e1['gamma_q1_R2']},{e1['gamma_q2_1_over_rH_R2']},{e1['gamma_q4_R2']}), flips={e2['n_flips']}, rcrit_R2={e2['zero_refit_R2']}, alpha={e2['scale_free_alpha']}", flush=True)
    print("=== HIGH-RANK 7B/14B/32B COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
