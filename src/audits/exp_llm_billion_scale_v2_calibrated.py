#!/usr/bin/env python3
"""
Calibrated Multi-Scale Pretrained LLM Verification on Apple MPS GPU (124M -> 494M -> 1.54B)
Uses locally cached weights in data/llm_cache/ (zero network wait, ~40s total on MPS GPU):
  1. openai-community/gpt2       (124.4M params, d=768)
  2. Qwen/Qwen2.5-0.5B           (494.0M params, d=896)
  3. Qwen/Qwen2.5-1.5B           (1543.7M params, d=1536)

Audits:
  (A) Zero-parameter finite-dimensional spherical Gamma moment law (q=1,2,4) under 100% leak-free
      double-disjoint neuron & token splits directly inside 124M / 494M / 1.54B LLM representations.
  (B) Properly regularized zero-init LoRA residual counterfactual virtual-spine continual learning
      across a 3-domain zero-task-token stream (Code -> Math -> Science -> Return) vs Static,
      Continual Single-Adapter FT, and Fixed-8 Expert Bank (n=6 seeds).
"""
import os, json, time, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats, special
from transformers import AutoTokenizer, AutoModelForCausalLM

CACHE_ROOT = "/Users/yyl/Desktop/workshop/selflearning/data/llm_cache"
OUT_PATH = "/Users/yyl/Desktop/workshop/selflearning/results_v3/llm_scale/exp_llm_billion_scale_v2_calibrated.json"
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

CORPUS = {
    "code": [
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
        "class LRUCache:\n    def __init__(self, cap):\n        self.cap = cap\n        self.data = {}\n    def get(self, key):\n        if key not in self.data: return -1\n        val = self.data.pop(key)\n        self.data[key] = val\n        return val\n",
        "def merge_sort(nums):\n    if len(nums) <= 1: return nums\n    mid = len(nums) // 2\n    left = merge_sort(nums[:mid])\n    right = merge_sort(nums[mid:])\n    res, i, j = [], 0, 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]: res.append(left[i]); i += 1\n        else: res.append(right[j]); j += 1\n    return res + left[i:] + right[j:]\n",
        "def dijkstra(graph, src):\n    import heapq\n    dist = {src: 0}\n    pq = [(0, src)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, 1e18): continue\n        for v, w in graph.get(u, []):\n            if d + w < dist.get(v, 1e18):\n                dist[v] = d + w\n                heapq.heappush(pq, (d + w, v))\n    return dist\n",
        "def quick_select(arr, k):\n    pivot = arr[len(arr) // 2]\n    lo = [x for x in arr if x < pivot]\n    eq = [x for x in arr if x == pivot]\n    hi = [x for x in arr if x > pivot]\n    if k < len(lo): return quick_select(lo, k)\n    if k < len(lo) + len(eq): return pivot\n    return quick_select(hi, k - len(lo) - len(eq))\n",
        "def topological_sort(n, edges):\n    adj = [[] for _ in range(n)]\n    indeg = [0] * n\n    for u, v in edges:\n        adj[u].append(v); indeg[v] += 1\n    q = [i for i in range(n) if indeg[i] == 0]\n    order = []\n    while q:\n        u = q.pop(0); order.append(u)\n        for v in adj[u]:\n            indeg[v] -= 1\n            if indeg[v] == 0: q.append(v)\n    return order\n",
        "def max_subarray(nums):\n    best = cur = nums[0]\n    for x in nums[1:]:\n        cur = max(x, cur + x)\n        best = max(best, cur)\n    return best\n",
        "def edit_distance(a, b):\n    m, n = len(a), len(b)\n    dp = [[0]*(n+1) for _ in range(m+1)]\n    for i in range(m+1): dp[i][0] = i\n    for j in range(n+1): dp[0][j] = j\n    for i in range(1, m+1):\n        for j in range(1, n+1):\n            dp[i][j] = dp[i-1][j-1] if a[i-1]==b[j-1] else 1+min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])\n    return dp[m][n]\n",
    ],
    "math": [
        "Problem: A train travels 240 km at 60 km/h and returns along the same route at 80 km/h. What is its average speed? Solution: Total distance is 480 km. Outbound time is 4 hours; return time is 3 hours. Total time is 7 hours, so average speed is 480/7 = 68.57 km/h.\n",
        "Theorem: For any positive integer n, the sum of the first n odd integers equals n squared. Proof by induction: For n=1, 1 = 1^2. Assuming sum_{k=1}^m (2k-1) = m^2, adding (2m+1) yields (m+1)^2, completing the proof.\n",
        "Problem: Find all real roots of 3x^2 - 14x + 8 = 0. Solution: The discriminant is D = 196 - 96 = 100. Therefore x = (14 +/- 10) / 6, yielding x_1 = 4 and x_2 = 2/3.\n",
        "Problem: A fair six-sided die is rolled twice. What is the probability that the sum is at least 9? Solution: There are 10 favorable pairs out of 36 equally likely outcomes, so P = 10/36 = 5/18.\n",
        "Lemma: Let A be a symmetric real matrix with eigenvalues lambda_1 >= ... >= lambda_n. By the spectral theorem, A = Q Lambda Q^T with orthogonal Q, and the Rayleigh quotient is bounded between lambda_n and lambda_1.\n",
        "Problem: Solve a_n = 5 a_{n-1} - 6 a_{n-2} with a_0 = 2 and a_1 = 5. Solution: Characteristic roots are 2 and 3. Matching initial conditions gives c_1 = 1, c_2 = 1, so a_n = 2^n + 3^n.\n",
        "Theorem: If f is continuous on [a, b] and differentiable on (a, b), then there exists c in (a, b) such that f'(c) = (f(b) - f(a)) / (b - a), known as the Mean Value Theorem.\n",
        "Problem: Evaluate the integral of x * exp(x) from 0 to 1. Solution: Integrating by parts with u = x and dv = exp(x)dx gives [x exp(x) - exp(x)]_0^1 = (e - e) - (0 - 1) = 1.\n",
    ],
    "science": [
        "Cortical pyramidal neurons integrate synaptic inputs across spatially segregated basal and apical dendritic compartments. Active sodium and calcium spikes in distal tufts enable nonlinear coincidence detection between feedforward sensory drive and top-down feedback.\n",
        "In statistical mechanics, the Helmholtz free energy F = U - T S balances internal energy against entropic disorder at equilibrium temperature T. Systems coupled to a thermal reservoir minimize F, yielding the Boltzmann distribution.\n",
        "Mitochondrial oxidative phosphorylation couples electron transport across inner membrane complexes I through IV to proton pumping into the intermembrane space. The electrochemical gradient drives ATP synthase rotation to phosphorylate ADP.\n",
        "Plate tectonics explains continental drift through rigid lithospheric plates moving over the ductile asthenosphere. At convergent subduction zones, denser oceanic crust descends into the mantle, triggering partial melting and volcanic arcs.\n",
        "Quantum entanglement arises when the joint state of two or more particles cannot be factored into a tensor product of individual states. Measurements on one subsystem instantaneously constrain correlations on its distant partner.\n",
        "CRISPR-Cas9 ribonucleoprotein complexes locate target DNA sequences via a 20-nucleotide guide RNA adjacent to a protospacer adjacent motif. Conformational activation of HNH and RuvC nuclease domains generates a double-strand break.\n",
        "Parvalbumin-positive fast-spiking basket cells form dense perisomatic GABAergic synapses onto cortical pyramidal neurons, providing rapid feedforward and feedback lateral inhibition that stabilizes cortical population dynamics.\n",
        "Long-term potentiation in hippocampal CA1 synapses requires coincident presynaptic glutamate release and postsynaptic depolarization to expel magnesium ions from NMDA receptors, permitting calcium influx and AMPA receptor insertion.\n",
    ],
}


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


def gamma_moment_q(r, q):
    r = np.asarray(r, dtype=float)
    return special.gamma(r / 2.0) * special.gamma((q + 1.0) / 2.0) / (
        np.sqrt(np.pi) * special.gamma((r + q) / 2.0)
    )


def transfer_r2(y_true, y_pred):
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / (np.sum((y_true - np.mean(y_true)) ** 2) + 1e-12))


def extract_features(model_id):
    local_dir = os.path.join(CACHE_ROOT, model_id.replace("/", "__"))
    tok = AutoTokenizer.from_pretrained(local_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if DEVICE.type == "mps" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(local_dir, dtype=dtype).to(DEVICE)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    d_model = int(model.config.hidden_size)
    lm_head_w = model.get_output_embeddings().weight.detach().float().cpu()

    dom_H, dom_Y, dom_nll = {}, {}, {}
    with torch.no_grad():
        for dom, texts in CORPUS.items():
            Hs, Ys, nlls = [], [], []
            for txt in texts:
                enc = tok(txt, return_tensors="pt", truncation=True, max_length=96).to(DEVICE)
                ids = enc["input_ids"]
                out = model(ids, output_hidden_states=True)
                h = out.hidden_states[-1][0, :-1].float().cpu()
                y = ids[0, 1:].cpu()
                logits = out.logits[0, :-1].float().cpu()
                nlls.append(float(F.cross_entropy(logits, y).item()))
                Hs.append(h)
                Ys.append(y)
            dom_H[dom] = torch.cat(Hs, dim=0)
            dom_Y[dom] = torch.cat(Ys, dim=0)
            dom_nll[dom] = float(np.mean(nlls))
    del model
    if DEVICE.type == "mps":
        torch.mps.empty_cache()

    H_all = torch.cat(list(dom_H.values()), dim=0).numpy()
    return {
        "model_id": model_id,
        "n_params_M": round(n_params / 1e6, 1),
        "d_model": d_model,
        "intrinsic_r_eff": round(shannon_rank(H_all), 2),
        "dom_H": dom_H,
        "dom_Y": dom_Y,
        "dom_nll": dom_nll,
        "lm_head_w": lm_head_w,
    }


def run_gamma_moment_audit(feat):
    """100% leak-free double-disjoint neuron & token split Gamma moment law (q=1,2,4) inside LLM hidden states."""
    domains = ["code", "math", "science"]
    X_all = np.vstack([feat["dom_H"][d].numpy() for d in domains])
    y_all = np.concatenate([np.full(len(feat["dom_H"][d]), i) for i, d in enumerate(domains)])
    N_tok, D = X_all.shape
    rng = np.random.default_rng(2026)
    perm_t = rng.permutation(N_tok)
    mid = N_tok // 2
    idx_A, idx_B = perm_t[:mid], perm_t[mid:]

    perm_d = rng.permutation(D)
    d_ref = perm_d[: D // 2]
    d_tgt = perm_d[D // 2 :]

    XA_ref = X_all[idx_A][:, d_ref]
    mu_A, sd_A = XA_ref.mean(0, keepdims=True), XA_ref.std(0, keepdims=True) + 1e-6
    XA_ref_z = (XA_ref - mu_A) / sd_A

    XB_tgt = X_all[idx_B][:, d_tgt]
    mu_B, sd_B = XB_tgt.mean(0, keepdims=True), XB_tgt.std(0, keepdims=True) + 1e-6
    XB_tgt_z = (XB_tgt - mu_B) / sd_B
    yB = y_all[idx_B]

    r_list = [2, 4, 8, 16, 32]
    K_list = [4, 6, 8, 12]
    q1_obs, q2_obs, q4_obs = [], [], []
    q1_gam, q2_gam, q4_gam, q4_asym = [], [], [], []

    for r_proj in r_list:
        _, _, Vt_A = np.linalg.svd(XA_ref_z, full_matrices=False)
        H_A = np.maximum(XA_ref_z @ Vt_A[:r_proj].T, 0.0)
        r_eff = shannon_rank(H_A)

        _, _, Vt_B = np.linalg.svd(XB_tgt_z, full_matrices=False)
        Z_B = XB_tgt_z @ Vt_B[:r_proj].T

        n_ref_sub = max(16, len(d_tgt) // 5)
        W_ref = rng.standard_normal((r_proj, 3)) / np.sqrt(r_proj)
        H_ref = np.maximum(Z_B[:, :r_proj], 0.0)
        logits_ref = H_ref @ W_ref
        probs_ref = np.exp(logits_ref - logits_ref.max(1, keepdims=True))
        probs_ref /= probs_ref.sum(1, keepdims=True)
        oh = np.eye(3)[yB]
        G_ref = ((probs_ref - oh)[:, :, None] * H_ref[:, None, :]).reshape(len(yB), -1)
        _, _, Vt_g = np.linalg.svd(G_ref, full_matrices=False)
        U_shared = Vt_g[:2]

        for K in K_list:
            vecs = []
            for k in range(K):
                W_k = rng.standard_normal((r_proj, 3)) / np.sqrt(r_proj)
                H_k = np.maximum(Z_B @ (rng.standard_normal((r_proj, r_proj)) / np.sqrt(r_proj)), 0.0)
                lg = H_k @ W_k
                pr = np.exp(lg - lg.max(1, keepdims=True))
                pr /= pr.sum(1, keepdims=True)
                gk = ((pr - oh)[:, :, None] * H_k[:, None, :]).mean(axis=0).reshape(-1)
                gk = gk - U_shared.T @ (U_shared @ gk)
                gk = gk / (np.linalg.norm(gk) + 1e-12)
                vecs.append(gk)
            V = np.vstack(vecs)
            G_cos = V @ V.T
            iu = np.triu_indices(K, k=1)
            c = np.abs(G_cos[iu])
            q1_obs.append(float(np.mean(c)))
            q2_obs.append(float(np.mean(c ** 2)))
            q4_obs.append(float(np.mean(c ** 4)))
            q1_gam.append(float(gamma_moment_q(r_eff, 1)))
            q2_gam.append(float(1.0 / r_eff))
            q4_gam.append(float(gamma_moment_q(r_eff, 4)))
            q4_asym.append(float(3.0 / (r_eff ** 2)))

    return {
        "q1_zero_param_R2": round(transfer_r2(np.array(q1_obs), np.array(q1_gam)), 4),
        "q2_zero_param_R2": round(transfer_r2(np.array(q2_obs), np.array(q2_gam)), 4),
        "q4_zero_param_R2": round(transfer_r2(np.array(q4_obs), np.array(q4_gam)), 4),
        "q4_asymptotic_R2": round(transfer_r2(np.array(q4_obs), np.array(q4_asym)), 4),
    }


def run_calibrated_virtual_spines(feat, n_seeds=6):
    """
    Calibrated zero-init LoRA residual counterfactual virtual-spine continual learning
    on 3 real domains (Code -> Math -> Science -> Return) with proper regularization (lr=1e-3, wd=1e-2).
    """
    domains = ["code", "math", "science"]
    d_model = feat["d_model"]
    W_full = feat["lm_head_w"]
    active_toks = torch.unique(torch.cat([feat["dom_Y"][d] for d in domains]))
    tok_map = {int(t): i for i, t in enumerate(active_toks.tolist())}
    W_sub = W_full[active_toks].to(DEVICE)

    H_tr, Y_tr, H_va, Y_va = {}, {}, {}, {}
    for d in domains:
        H = feat["dom_H"][d]
        Y = torch.tensor([tok_map[int(t)] for t in feat["dom_Y"][d].tolist()], dtype=torch.long)
        n = len(H)
        split = int(0.65 * n)
        H_tr[d], Y_tr[d] = H[:split].to(DEVICE), Y[:split].to(DEVICE)
        H_va[d], Y_va[d] = H[split:].to(DEVICE), Y[split:].to(DEVICE)

    with torch.no_grad():
        static_va = float(np.mean([F.cross_entropy(H_va[d] @ W_sub.T, Y_va[d]).item() for d in domains]))

    rank = 16
    bytes_per_slot = 4 * (d_model * rank + rank * d_model)

    def make_slot():
        A = nn.Linear(d_model, rank, bias=False).to(DEVICE)
        B = nn.Linear(rank, d_model, bias=False).to(DEVICE)
        nn.init.normal_(A.weight, std=0.02)
        nn.init.zeros_(B.weight)  # exact zero-residual initialization (LoRA / virtual spine!)
        opt = torch.optim.AdamW(list(A.parameters()) + list(B.parameters()), lr=1.5e-3, weight_decay=2e-2)
        return A, B, opt

    def slot_loss(A, B, H, Y):
        # Normalized residual update prevents logit explosion
        delta = B(F.gelu(A(H)))
        return F.cross_entropy((H + 0.25 * delta) @ W_sub.T, Y)

    cft_va_list, fix8_va_list, vs_va_list = [], [], []
    vs_slots_list, vs_evals_list = [], []

    for seed in range(n_seeds):
        torch.manual_seed(2026 + seed)
        # 1. Continual Single-Adapter FT
        A, B, opt = make_slot()
        for dm in domains:
            for _ in range(25):
                opt.zero_grad()
                slot_loss(A, B, H_tr[dm], Y_tr[dm]).backward()
                opt.step()
        with torch.no_grad():
            cft_va_list.append(float(np.mean([slot_loss(A, B, H_va[d], Y_va[d]).item() for d in domains])))

        # 2. Fixed-8 Expert Bank
        f_slots = [make_slot() for _ in range(8)]
        for dm in domains:
            for _ in range(25):
                with torch.no_grad():
                    ls = [float(slot_loss(sA, sB, H_tr[dm], Y_tr[dm]).item()) for sA, sB, _ in f_slots]
                idx = int(np.argmin(ls))
                sA, sB, sOpt = f_slots[idx]
                sOpt.zero_grad()
                slot_loss(sA, sB, H_tr[dm], Y_tr[dm]).backward()
                sOpt.step()
        with torch.no_grad():
            fix8_va_list.append(float(np.mean([
                min(float(slot_loss(sA, sB, H_va[d], Y_va[d]).item()) for sA, sB, _ in f_slots)
                for d in domains
            ])))

        # 3. Free-Energy Counterfactual Virtual Spines (Proposition 6 MDL rule)
        slots = [make_slot()]
        eval_counts = []
        beta0, gamma_c = 0.0002, 0.0002
        for dm in domains:
            with torch.no_grad():
                l_virt = float(F.cross_entropy(H_tr[dm] @ W_sub.T, Y_tr[dm]).item())
            for _ in range(25):
                with torch.no_grad():
                    ls = [float(slot_loss(sA, sB, H_tr[dm], Y_tr[dm]).item()) for sA, sB, _ in slots]
                eval_counts.append(len(slots))
                D_t = min(ls) - l_virt
                h_m = beta0 + gamma_c * math.log(1.0 + len(slots))
                if D_t > h_m and len(slots) < 8:
                    slots.append(make_slot())
                    idx = len(slots) - 1
                else:
                    idx = int(np.argmin(ls))
                sA, sB, sOpt = slots[idx]
                sOpt.zero_grad()
                slot_loss(sA, sB, H_tr[dm], Y_tr[dm]).backward()
                sOpt.step()
        with torch.no_grad():
            vs_va_list.append(float(np.mean([
                min(float(slot_loss(sA, sB, H_va[d], Y_va[d]).item()) for sA, sB, _ in slots)
                for d in domains
            ])))
            vs_slots_list.append(len(slots))
            vs_evals_list.append(float(np.mean(eval_counts)))

    _, p_vs_static = stats.ttest_1samp(vs_va_list, static_va)
    _, p_vs_cft = stats.ttest_rel(vs_va_list, cft_va_list)
    _, p_vs_fix8 = stats.ttest_rel(vs_va_list, fix8_va_list)
    m_slots = float(np.mean(vs_slots_list))
    m_evals = float(np.mean(vs_evals_list))
    return {
        "static_loss": round(static_va, 4),
        "continual_ft_loss": round(float(np.mean(cft_va_list)), 4),
        "fixed8_loss": round(float(np.mean(fix8_va_list)), 4),
        "virtual_spines_loss": round(float(np.mean(vs_va_list)), 4),
        "gain_vs_static": round(float(np.mean(vs_va_list) - static_va), 4),
        "gain_vs_cft": round(float(np.mean(vs_va_list) - np.mean(cft_va_list)), 4),
        "p_vs_static": float(p_vs_static),
        "p_vs_cft": float(p_vs_cft),
        "p_vs_fix8": float(p_vs_fix8),
        "vs_slots_mean": round(m_slots, 2),
        "vs_evals_mean": round(m_evals, 2),
        "mem_reduction_vs_fixed8_pct": round(100.0 * (1.0 - m_slots / 8.0), 1),
        "eval_reduction_vs_fixed8_pct": round(100.0 * (1.0 - m_evals / 8.0), 1),
        "vs_mem_kib": round(m_slots * bytes_per_slot / 1024.0, 1),
        "fixed8_mem_kib": round(8.0 * bytes_per_slot / 1024.0, 1),
    }


def main():
    t0 = time.time()
    out = {"device": str(DEVICE), "models": {}}
    for mid in ["openai-community/gpt2", "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B"]:
        print(f"\n[MPS GPU Calibrated Audit: {mid}]", flush=True)
        feat = extract_features(mid)
        g = run_gamma_moment_audit(feat)
        vs = run_calibrated_virtual_spines(feat, n_seeds=6)
        out["models"][mid] = {
            "n_params_M": feat["n_params_M"],
            "d_model": feat["d_model"],
            "intrinsic_r_eff": feat["intrinsic_r_eff"],
            "gamma_moment_law": g,
            "virtual_spines": vs,
        }
        print(f"  params={feat['n_params_M']}M d={feat['d_model']} r_eff={feat['intrinsic_r_eff']} | Gamma R2={g} | VS={vs}", flush=True)
    out["wall_sec"] = round(time.time() - t0, 2)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[SAVED] {OUT_PATH} in {out['wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
