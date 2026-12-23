#!/usr/bin/env python3
"""
Strict Isolated-Scope Real AMD 192GB ROCm/HIP Hardware Phase Audit (v2)
Addresses all independent audit checks:
  1. Captures real GPU product name via rocm-smi / rocminfo + torch.version.hip + torch.__version__.
  2. Runs each controller (Delayed Global BP, Local FastDelta, Stochastic Gibbs MP3) inside its own
     strictly isolated function scope with fresh per-seed torch.cuda.memory_allocated() baseline,
     reset_peak_memory_stats(), explicit deletion, gc.collect(), and torch.cuda.empty_cache().
  3. Records per-seed memory baselines, per-seed peak VRAM deltas, and per-seed wall-clock latencies
     across tau in {0, 4, 8, 16, 32} (n=8 seeds) so any auditor can verify zero memory bleed.
Saves strict RFC 8259 JSON to /mnt/workspace/exp_192g_rocm_hardware_v2.json.
"""
import os, gc, json, time, subprocess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT_PATH = "/mnt/workspace/exp_192g_rocm_hardware_v2.json"


def detect_gpu_info():
    name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    if not name.strip():
        for cmd in [
            ["rocm-smi", "--showproductname"],
            ["bash", "-c", "rocminfo | grep -m1 'Marketing Name'"],
        ]:
            try:
                out = subprocess.check_output(cmd, text=True, timeout=5)
                for line in out.splitlines():
                    if any(k in line for k in ["Card series", "Card model", "Marketing Name", "Instinct", "MI", "AMD"]):
                        val = line.split(":", 1)[-1].strip()
                        if val and val != "N/A":
                            name = val
                            break
                if name.strip():
                    break
            except Exception:
                pass
    props = torch.cuda.get_device_properties(0)
    return {
        "gpu_name": name.strip() or f"AMD ROCm GPU ({getattr(props, 'gcnArchName', 'unknown')})",
        "gcn_arch_name": getattr(props, "gcnArchName", "unknown"),
        "vram_gb": round(props.total_memory / (1024 ** 3), 2),
        "multi_processor_count": int(props.multi_processor_count),
        "torch_version": torch.__version__,
        "rocm_hip_version": getattr(torch.version, "hip", "unknown"),
    }


def _clean_gpu():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def run_delayed_bp_isolated(Xs, ys, d_in, d_hid, d_out, batch_size, n_steps, tau, device):
    _clean_gpu()
    base_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    net = nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(), nn.Linear(d_hid, d_out)).to(device)
    opt = torch.optim.SGD(net.parameters(), lr=0.15)
    gq, corr = [], 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for t in range(n_steps):
        logits = net(Xs[t])
        corr += int((logits.argmax(dim=1) == ys[t]).sum().item())
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(logits, ys[t]).backward()
        gq.append((t + tau, [p.grad.detach().clone() for p in net.parameters()]))
        while gq and gq[0][0] <= t:
            _, og = gq.pop(0)
            for p, g in zip(net.parameters(), og):
                p.grad = g
            opt.step()
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0 / n_steps
    peak_kb = max(0, torch.cuda.max_memory_allocated() - base_bytes) / 1024.0
    acc = 100.0 * corr / (n_steps * batch_size)
    del gq, net, opt
    _clean_gpu()
    return wall_ms, peak_kb, acc, base_bytes / 1024.0


def run_local_fastdelta_isolated(Xs, ys, d_in, d_hid, d_out, batch_size, n_steps, device):
    _clean_gpu()
    base_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    net = nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(), nn.Linear(d_hid, d_out)).to(device)
    corr = 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for t in range(n_steps):
            h = F.relu(net[0](Xs[t]))
            logits = net[2](h)
            corr += int((logits.argmax(dim=1) == ys[t]).sum().item())
            pr = F.softmax(logits, dim=1)
            pr[torch.arange(batch_size, device=device), ys[t]] -= 1.0
            err = pr / batch_size
            net[2].weight.add_(err.T @ h, alpha=-0.25)
            net[2].bias.add_(err.sum(dim=0), alpha=-0.25)
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0 / n_steps
    peak_kb = max(0, torch.cuda.max_memory_allocated() - base_bytes) / 1024.0
    acc = 100.0 * corr / (n_steps * batch_size)
    del net
    _clean_gpu()
    return wall_ms, peak_kb, acc, base_bytes / 1024.0


def measure_warmup_latencies(Xs, ys, d_in, d_hid, d_out, batch_size, device):
    _clean_gpu()
    net = nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(), nn.Linear(d_hid, d_out)).to(device)
    opt = torch.optim.SGD(net.parameters(), lr=0.15)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for w in range(10):
            hw = F.relu(net[0](Xs[w]))
            lw = net[2](hw)
            pw = F.softmax(lw, dim=1)
            pw[torch.arange(batch_size, device=device), ys[w]] -= 1.0
            ew = pw / batch_size
            net[2].weight.add_(ew.T @ hw, alpha=-0.25)
            net[2].bias.add_(ew.sum(dim=0), alpha=-0.25)
    torch.cuda.synchronize()
    c_loc = (time.perf_counter() - t0) * 1000.0 / 10.0

    t1 = time.perf_counter()
    for w in range(10):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(net(Xs[w]), ys[w]).backward()
        opt.step()
    torch.cuda.synchronize()
    c_bp = (time.perf_counter() - t1) * 1000.0 / 10.0
    del net, opt
    _clean_gpu()
    return c_loc, c_bp


def run_gibbs_mp3_isolated(Xs, ys, d_in, d_hid, d_out, batch_size, n_steps, tau, seed, c_loc, c_bp, device):
    _clean_gpu()
    base_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    net = nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(), nn.Linear(d_hid, d_out)).to(device)
    opt = torch.optim.SGD(net.parameters(), lr=0.15)
    rg = np.random.default_rng(900 + seed)
    gqm, corr, lsteps = [], 0, 0
    eb, el = 1.6, 1.6
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for t in range(n_steps):
        ql = float(1.0 / (1.0 + np.exp(-np.clip((-(el + 0.2 * c_loc) - (-(eb + 0.2 * c_bp))) / 0.15, -20.0, 20.0))))
        if rg.random() < ql:
            lsteps += 1
            with torch.no_grad():
                h = F.relu(net[0](Xs[t]))
                lg = net[2](h)
                corr += int((lg.argmax(dim=1) == ys[t]).sum().item())
                pr = F.softmax(lg, dim=1)
                lv = float((-torch.log(pr[torch.arange(batch_size, device=device), ys[t]].clamp(min=1e-7))).mean().item())
                pr[torch.arange(batch_size, device=device), ys[t]] -= 1.0
                err = pr / batch_size
                net[2].weight.add_(err.T @ h, alpha=-0.25)
                net[2].bias.add_(err.sum(dim=0), alpha=-0.25)
            el = 0.8 * el + 0.2 * lv
        else:
            lg = net(Xs[t])
            corr += int((lg.argmax(dim=1) == ys[t]).sum().item())
            ls = F.cross_entropy(lg, ys[t])
            lv = float(ls.item())
            opt.zero_grad(set_to_none=True)
            ls.backward()
            gqm.append((t + tau, [p.grad.detach().clone() for p in net.parameters()]))
            eb = 0.8 * eb + 0.2 * lv
        while gqm and gqm[0][0] <= t:
            _, og = gqm.pop(0)
            for p, g in zip(net.parameters(), og):
                p.grad = g
            opt.step()
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0 / n_steps
    peak_kb = max(0, torch.cuda.max_memory_allocated() - base_bytes) / 1024.0
    acc = 100.0 * corr / (n_steps * batch_size)
    share = 100.0 * lsteps / n_steps
    del gqm, net, opt
    _clean_gpu()
    return wall_ms, peak_kb, acc, share, base_bytes / 1024.0


def main():
    device = torch.device("cuda")
    meta = detect_gpu_info()
    print(f"[ROCm v2] GPU={meta['gpu_name']} ({meta['gcn_arch_name']}), VRAM={meta['vram_gb']}GB, HIP={meta['rocm_hip_version']}", flush=True)

    d_in, d_hid, d_out = 64, 512, 5
    batch_size, n_steps, n_seeds = 64, 160, 8
    taus = [0, 4, 8, 16, 32]

    # Global autograd warmup
    _wn = nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(), nn.Linear(d_hid, d_out)).to(device)
    F.cross_entropy(_wn(torch.randn(batch_size, d_in, device=device)), torch.zeros(batch_size, dtype=torch.long, device=device)).backward()
    del _wn
    _clean_gpu()

    out_tau = {}
    for tau in taus:
        bp_ms, loc_ms, mp3_ms = [], [], []
        bp_mem, loc_mem, mp3_mem = [], [], []
        bp_base, loc_base, mp3_base = [], [], []
        bp_acc, loc_acc, mp3_acc, mp3_share = [], [], [], []

        for seed in range(n_seeds):
            torch.manual_seed(400 + seed)
            rng = np.random.default_rng(400 + seed)
            W1 = rng.standard_normal((d_in, d_out)) / np.sqrt(d_in)
            W2 = rng.standard_normal((d_in, d_out)) / np.sqrt(d_in)
            Xs = [torch.tensor(rng.standard_normal((batch_size, d_in)).astype(np.float32), device=device) for _ in range(n_steps)]
            ys = [torch.tensor(np.argmax(Xs[t].cpu().numpy() @ (W1 if t < n_steps // 2 else W2), axis=1).astype(np.int64), device=device) for t in range(n_steps)]

            w_bp, m_bp, a_bp, b_bp = run_delayed_bp_isolated(Xs, ys, d_in, d_hid, d_out, batch_size, n_steps, tau, device)
            w_loc, m_loc, a_loc, b_loc = run_local_fastdelta_isolated(Xs, ys, d_in, d_hid, d_out, batch_size, n_steps, device)
            c_loc, c_bp = measure_warmup_latencies(Xs, ys, d_in, d_hid, d_out, batch_size, device)
            w_mp3, m_mp3, a_mp3, s_mp3, b_mp3 = run_gibbs_mp3_isolated(Xs, ys, d_in, d_hid, d_out, batch_size, n_steps, tau, seed, c_loc, c_bp, device)

            bp_ms.append(w_bp); loc_ms.append(w_loc); mp3_ms.append(w_mp3)
            bp_mem.append(m_bp); loc_mem.append(m_loc); mp3_mem.append(m_mp3)
            bp_base.append(round(b_bp, 1)); loc_base.append(round(b_loc, 1)); mp3_base.append(round(b_mp3, 1))
            bp_acc.append(a_bp); loc_acc.append(a_loc); mp3_acc.append(a_mp3); mp3_share.append(s_mp3)
            del Xs, ys
            _clean_gpu()

        out_tau[str(tau)] = {
            "bp_wall_ms": {"mean": round(float(np.mean(bp_ms)), 4), "sd": round(float(np.std(bp_ms, ddof=1)), 4)},
            "local_wall_ms": {"mean": round(float(np.mean(loc_ms)), 4), "sd": round(float(np.std(loc_ms, ddof=1)), 4)},
            "mp3_wall_ms": {"mean": round(float(np.mean(mp3_ms)), 4), "sd": round(float(np.std(mp3_ms, ddof=1)), 4)},
            "local_wall_reduction_pct": round(100.0 * (1.0 - np.mean(loc_ms) / np.mean(bp_ms)), 1),
            "mp3_wall_reduction_pct": round(100.0 * (1.0 - np.mean(mp3_ms) / np.mean(bp_ms)), 1),
            "bp_peak_vram_kb": round(float(np.mean(bp_mem)), 1),
            "local_peak_vram_kb": round(float(np.mean(loc_mem)), 1),
            "mp3_peak_vram_kb": round(float(np.mean(mp3_mem)), 1),
            "per_seed_base_vram_kb": {"bp": bp_base, "local": loc_base, "mp3": mp3_base},
            "per_seed_peak_vram_kb": {
                "bp": [round(v, 1) for v in bp_mem],
                "local": [round(v, 1) for v in loc_mem],
                "mp3": [round(v, 1) for v in mp3_mem],
            },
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
        "meta": meta,
        "isolated_controller_scopes": True,
        "rocm_hardware_phase_v2": out_tau,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(res, f, indent=2, allow_nan=False)
    t32 = out_tau["32"]
    print(
        f"[ROCm v2 DONE] -> {OUT_PATH} | tau=32: BP={t32['bp_acc_pct']}% ({t32['bp_peak_vram_kb']}KB), "
        f"MP3={t32['mp3_acc_pct']}% (-{t32['mp3_wall_reduction_pct']}% wall, -{t32['mp3_vram_reduction_pct']}% VRAM), "
        f"Local={t32['local_acc_pct']}% (-{t32['local_wall_reduction_pct']}% wall, -{t32['local_vram_reduction_pct']}% VRAM)",
        flush=True,
    )


if __name__ == "__main__":
    main()
