#!/usr/bin/env python3
"""
192GB AMD GPU (ROCm/HIP) Multi-Step Parallel Frontier Validation Suite
Native bfloat16 (ZERO quantization!) across:
  - Stage 0 (15s uncontended): Real 192GB AMD GPU (ROCm) Hardware Phase Audit
      (torch.cuda.max_memory_allocated(), tau in {0,4,8,16,32}, n=8 seeds)
  - Stage 1 (Multi-process Parallel on 192GB VRAM):
      1. Meta Llama-3.1 family:  LLM-Research/Meta-Llama-3.1-8B  (8.0B dense, bf16)
      2. Mistral family:         LLM-Research/Mistral-7B-v0.3    (7.2B dense, bf16)
      3. Google Gemma-2 family:  LLM-Research/gemma-2-9b         (9.2B dense, bf16)
      4. Qwen3 MoE family:       Qwen/Qwen3-30B-A3B              (30.5B sparse MoE, bf16)
  - Stage 2 (Single-Card 192GB Native bf16 Flagship):
      5. Qwen2.5-72B:            Qwen/Qwen2.5-72B                (72.7B dense, ~146GB bf16!)

Worker modes:
  --mode rocm_hw
  --mode model --model_id <ID> --family <NAME> --params_b <FLOAT> --tag <TAG> [--seed_base 1000]
  --mode merge
"""
import os, gc, sys, glob, json, time, shutil, hashlib, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats, special

WORK_DIR = "/mnt/workspace"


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


def build_rich_passages():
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


def run_rocm_hardware_phase():
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1)
    print(f"[ROCm HW] Running real AMD hardware phase audit on {gpu_name} ({vram_gb} GB)...", flush=True)
    d_in, d_hid, d_out = 64, 512, 5
    batch_size, n_steps, n_seeds = 64, 160, 8
    taus = [0, 4, 8, 16, 32]
    out_tau = {}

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
            torch.cuda.synchronize(); t0 = time.perf_counter()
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
            torch.cuda.synchronize(); t0 = time.perf_counter()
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

            # 3. Stochastic Gibbs MP3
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
            "mp3_wall_reduction_pct": round(100.0 * (1.0 - np.mean(mp3_ms) / np.mean(bp_ms)), 1),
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
    res = {
        "meta": {"gpu_name": gpu_name, "vram_gb": vram_gb, "rocm_version": getattr(torch.version, "hip", "unknown")},
        "rocm_hardware_phase": out_tau,
    }
    out_path = os.path.join(WORK_DIR, "exp_192g_rocm_hardware.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2, allow_nan=False)
    print(f"[ROCm HW] DONE -> {out_path} | tau=32: BP={out_tau['32']['bp_acc_pct']}%, MP3={out_tau['32']['mp3_acc_pct']}% (-{out_tau['32']['mp3_wall_reduction_pct']}% wall, -{out_tau['32']['mp3_vram_reduction_pct']}% VRAM), Local={out_tau['32']['local_acc_pct']}% (-{out_tau['32']['local_wall_reduction_pct']}% wall, -{out_tau['32']['local_vram_reduction_pct']}% VRAM)", flush=True)


def extract_token_states(model_id, family_name, nominal_b, tag):
    npz_path = os.path.join(WORK_DIR, f"extracted_{tag}.npz")
    meta_path = os.path.join(WORK_DIR, f"extracted_{tag}_meta.json")
    if os.path.exists(npz_path) and os.path.exists(meta_path):
        d = np.load(npz_path)
        with open(meta_path) as f:
            meta = json.load(f)
        print(f"[{tag}] Reusing cached hidden states {npz_path} (rank={meta['global_shannon_rank']})", flush=True)
        return d["H"], d["y"], meta

    from modelscope import snapshot_download
    from transformers import AutoTokenizer, AutoModelForCausalLM

    cache_dir = os.path.join(WORK_DIR, f"ms_cache_{tag}")
    os.makedirs(cache_dir, exist_ok=True)
    print(f"[{tag}] Downloading {model_id} from ModelScope Hub...", flush=True)
    t0 = time.time()
    local_dir = snapshot_download(model_id, cache_dir=cache_dir)
    dl_sec = time.time() - t0
    print(f"[{tag}] Downloaded in {dl_sec:.1f}s -> loading native bfloat16 onto GPU...", flush=True)

    t1 = time.time()
    tok = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        local_dir, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True
    )
    model.eval()
    load_sec = time.time() - t1
    peak_vram_gb = round(torch.cuda.memory_allocated() / (1024 ** 3), 2)
    print(f"[{tag}] Loaded native bf16 in {load_sec:.1f}s (VRAM={peak_vram_gb} GB)", flush=True)

    passages = build_rich_passages()
    tok_vecs, tok_labels = [], []
    t2 = time.time()
    with torch.no_grad():
        for text, lbl in passages:
            enc = tok(text, return_tensors="pt", truncation=True, max_length=96)
            enc = {k: v.to("cuda:0") for k, v in enc.items()}
            out = model(**enc, output_hidden_states=True, use_cache=False)
            L = len(out.hidden_states) - 1
            h_seq = out.hidden_states[int(0.75 * L)][0].float().cpu().numpy()[2:]
            tok_vecs.append(h_seq)
            tok_labels.extend([lbl] * len(h_seq))

    H = np.concatenate(tok_vecs, axis=0).astype(np.float32)
    y = np.array(tok_labels, dtype=np.int64)
    rng = np.random.default_rng(42)
    sel = np.concatenate([rng.choice(np.where(y == c)[0], size=min(400, int(np.sum(y == c))), replace=False) for c in [0, 1, 2]])
    perm = rng.permutation(len(sel))
    H, y = H[sel[perm]], y[sel[perm]]
    ext_sec = time.time() - t2

    meta = {
        "tag": tag,
        "family": family_name,
        "model_id": model_id,
        "nominal_params_billions": nominal_b,
        "quant_mode": "bfloat16_native",
        "hidden_size": int(model.config.hidden_size),
        "num_layers": int(getattr(model.config, "num_hidden_layers", getattr(model.config, "num_layers", 0))),
        "model_vram_gb": peak_vram_gb,
        "n_tokens": int(len(H)),
        "download_sec": round(dl_sec, 1),
        "load_sec": round(load_sec, 1),
        "extract_sec": round(ext_sec, 1),
        "global_shannon_rank": round(shannon_rank(H), 2),
        "global_pr_rank": round(participation_ratio(H), 2),
    }
    np.savez_compressed(npz_path, H=H, y=y)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, allow_nan=False)
    print(f"[{tag}] Extracted {len(H)} tokens (d={meta['hidden_size']}), rank={meta['global_shannon_rank']}, PR={meta['global_pr_rank']}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    shutil.rmtree(cache_dir, ignore_errors=True)
    print(f"[{tag}] Cleaned VRAM & disk cache.", flush=True)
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

    y1, y2, y4, p1, p2, p4, a1, a4, pr2, rnom2, ga2, rp2 = [[] for _ in range(12)]
    for K in K_list:
        for r_dim in r_list:
            c1, c2, c4, g1, g2, g4, aa1, aa4, lpr, lga, lrp = [[] for _ in range(11)]
            for rep in range(n_repeats):
                perm_d = rng.permutation(D)
                X_ref = H[:, perm_d[:N_SUB]]
                X_grps = [H[:, perm_d[(i + 1) * N_SUB:(i + 2) * N_SUB]] for i in range(K)]
                torch.manual_seed(K * 100 + r_dim * 10 + rep)
                enc = nn.Linear(N_SUB, r_dim, bias=False)
                head = nn.Linear(r_dim, 3, bias=False)

                ref_A = X_ref[idx_A]
                Z_ref_A = np.clip((ref_A - ref_A.mean(0, keepdims=True)) / (ref_A.std(0, keepdims=True) + 1e-5), -5.0, 5.0).astype(np.float32)
                with torch.no_grad():
                    h_ref_A = F.relu(enc(torch.tensor(Z_ref_A))).numpy()
                r_H, r_PR = shannon_rank(h_ref_A), participation_ratio(h_ref_A)

                c_grads = []
                for cls in range(3):
                    ic = np.where(y[idx_A] == cls)[0]
                    head.zero_grad()
                    hc = F.relu(enc(torch.tensor(Z_ref_A[ic])))
                    c_grads.append(torch.autograd.grad(F.cross_entropy(head(hc), torch.tensor(y[idx_A][ic], dtype=torch.long)), head.weight)[0].detach().flatten())
                M_ref = torch.stack(c_grads, dim=1)
                U_np, _, _ = np.linalg.svd(M_ref.numpy(), full_matrices=False)
                u_ref2 = torch.tensor(U_np[:, :min(2, U_np.shape[1])].copy(), dtype=torch.float32)
                rng_qr = np.random.default_rng(777 + K * 31 + r_dim * 7 + rep)
                Q_np, _ = np.linalg.qr(rng_qr.standard_normal((M_ref.shape[0], 2)))
                u_rand2 = torch.tensor(Q_np.copy(), dtype=torch.float32)

                y_B_t = torch.tensor(y[idx_B], dtype=torch.long)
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


def run_exp2_prospective(H, seed_base=1000):
    H_c = (H - H.mean(0, keepdims=True)) / (H.std(0, keepdims=True) + 1e-5)
    rng = np.random.default_rng(seed_base)
    P, _ = np.linalg.qr(rng.standard_normal((H_c.shape[1], 128)))
    H_proj = (H_c @ P).astype(np.float32)

    H_cal_tr, H_cal_val = H_proj[:400], H_proj[400:600]
    H_te_tr, H_te_val = H_proj[600:1000], H_proj[1000:1200]

    mu_list, kappa_list = [], []
    for r_c in [16, 32]:
        g1 = run_shared_adapter_sgd(H_cal_tr, H_cal_val, M=1, r=r_c, n_seeds=36, seed_base=seed_base)
        g2 = run_shared_adapter_sgd(H_cal_tr, H_cal_val, M=2, r=r_c, n_seeds=48, seed_base=seed_base + 50)
        mu_list.append(g1)
        kappa_list.append(r_c * max(g1 - g2, 1e-6))
    rc_k2 = float(np.mean(kappa_list)) / max(float(np.mean(mu_list)), 1e-6)

    test_Ms = [3, 4, 6, 8, 10]
    frozen_preds = {str(M): round(rc_k2 * (M - 1.0), 4) for M in test_Ms}
    sha_hex = hashlib.sha256(json.dumps(frozen_preds, sort_keys=True).encode()).hexdigest()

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
        "cal_rc_k2": round(rc_k2, 4),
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
    res = {k: {"online_acc": [], "return_acc": [], "slots": [], "evals": []}
           for k in ["Static", "SingleSlot_FT", "Fixed_8", "VirtualSpines_FE"]}

    for seed in range(5):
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


def run_model_worker(args):
    t0 = time.time()
    out_path = os.path.join(WORK_DIR, f"exp_192g_{args.tag}.json")
    try:
        H, y, meta = extract_token_states(args.model_id, args.family, args.params_b, args.tag)
        e1 = run_exp1_gamma(H, y)
        e2 = run_exp2_prospective(H, seed_base=args.seed_base)
        e3 = run_exp3_virtual_spines(H, y)
        res = {
            "meta": meta,
            "exp1_highrank_gamma": e1,
            "exp2_blind_prospective": e2,
            "exp3_virtual_spines": e3,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        with open(out_path, "w") as f:
            json.dump(res, f, indent=2, allow_nan=False)
        print(
            f"[{args.tag}] COMPLETE ({res['elapsed_sec']}s) | "
            f"Gamma q=1/2/4={e1['gamma_q1_R2']}/{e1['gamma_q2_1_over_rH_R2']}/{e1['gamma_q4_R2']} | "
            f"Blind={e2['n_flips']} R2={e2['zero_refit_R2']} r={e2['pearson_r']} alpha={e2['scale_free_alpha']} | "
            f"VS ret={e3['VirtualSpines_FE']['return_acc']}% (-{e3['mem_reduction_vs_fixed8_pct']}% mem)",
            flush=True,
        )
    except Exception as ex:
        err = {"tag": args.tag, "model_id": args.model_id, "error": str(ex)}
        with open(out_path, "w") as f:
            json.dump(err, f, indent=2, allow_nan=False)
        print(f"[{args.tag}] FAILED: {ex}", flush=True)
        sys.exit(1)


def run_merge():
    merged = {
        "meta": {
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown",
            "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1) if torch.cuda.is_available() else 0.0,
        },
        "rocm_hardware_phase": None,
        "models": {},
    }
    hw_path = os.path.join(WORK_DIR, "exp_192g_rocm_hardware.json")
    if os.path.exists(hw_path):
        with open(hw_path) as f:
            hw = json.load(f)
        merged["rocm_hardware_phase"] = hw.get("rocm_hardware_phase")
        merged["meta"]["rocm_version"] = hw.get("meta", {}).get("rocm_version")

    for p in sorted(glob.glob(os.path.join(WORK_DIR, "exp_192g_*.json"))):
        bn = os.path.basename(p)
        if bn in ("exp_192g_rocm_hardware.json", "exp_192g_frontier_all.json"):
            continue
        with open(p) as f:
            d = json.load(f)
        tag = bn.replace("exp_192g_", "").replace(".json", "")
        merged["models"][tag] = d

    out_path = os.path.join(WORK_DIR, "exp_192g_frontier_all.json")
    with open(out_path, "w") as f:
        json.dump(merged, f, indent=2, allow_nan=False)
    print(f"[MERGE] Saved {out_path} ({len(merged['models'])} models)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["rocm_hw", "model", "merge"])
    ap.add_argument("--model_id", default="")
    ap.add_argument("--family", default="")
    ap.add_argument("--params_b", type=float, default=0.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed_base", type=int, default=1000)
    args = ap.parse_args()

    if args.mode == "rocm_hw":
        run_rocm_hardware_phase()
    elif args.mode == "model":
        run_model_worker(args)
    elif args.mode == "merge":
        run_merge()


if __name__ == "__main__":
    main()
