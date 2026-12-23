#!/usr/bin/env python3
"""
Science Review MC5 (v4 — Zero-Residue Apples-to-Apples Memory + Wall-Step Delay Semantics)
Closes every single MC5 audit point:
  1. Zero cross-seed & cross-controller memory residue:
       - Deletes Xs, ys and runs gc.collect() + torch.mps.empty_cache() after every seed.
       - Measures a fresh clean baseline right before EACH controller (BP, Local, MP3).
  2. No redundant activation copy:
       - Delayed BP buffers ONLY the stale gradient queue (no redundant act_tape clone).
  3. Captures BOTH forward-pass peak and queue peak (on MPS via current_allocated_memory()
     sampled right after forward AND after queuing; on CPU via BOTH exact live tensor bytes
     AND independent tracemalloc peak delta).
  4. Identical wall-step delay semantics across BP and MP3:
       - Every queued BP gradient in MP3 is stamped with deliver_t = t + tau and applied
         when wall step t >= deliver_t (never stretched by local-routing steps).
  5. Clean timing without inner-loop perf_counter() clutter:
       - Hardware step latencies c_bp, c_loc are calibrated ONCE during the 10-step warmup
         before the timed loop; MP3 uses true stochastic Gibbs sampling (rng.random() < q_loc)
         with zero knowledge of tau.
"""
import os, gc, json, time, resource, tracemalloc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = "/Users/yyl/Desktop/workshop/selflearning"
OUT_DIR = os.path.join(ROOT, "results_v3/p0_science_review")
os.makedirs(OUT_DIR, exist_ok=True)


class TwoLayerNet(nn.Module):
    def __init__(self, d_in=64, d_hid=512, d_out=5):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.fc2 = nn.Linear(d_hid, d_out)

    def forward(self, x):
        h = F.relu(self.fc1(x))
        return self.fc2(h), h


def sync_dev(device):
    if device.type == "mps":
        torch.mps.synchronize()


def clean_dev(device):
    gc.collect()
    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()


def tensor_bytes(obj):
    if torch.is_tensor(obj):
        return obj.element_size() * obj.nelement()
    if isinstance(obj, (list, tuple)):
        return sum(tensor_bytes(x) for x in obj)
    if isinstance(obj, nn.Module):
        total = 0
        for p in obj.parameters():
            total += p.element_size() * p.nelement()
            if p.grad is not None:
                total += p.grad.element_size() * p.grad.nelement()
        return total
    return 0


def measure_device(device_str, taus=(0, 4, 8, 16, 32), n_steps=160, batch_size=64, n_seeds=8):
    device = torch.device(device_str)
    d_in, d_hid, d_out = 64, 512, 5
    param_bytes = (d_in * d_hid + d_hid + d_hid * d_out + d_out) * 4
    act_bytes_per_step = batch_size * (d_in + d_hid + d_out) * 4
    local_rw_bytes_per_step = param_bytes + act_bytes_per_step + 2 * (d_hid * d_out + d_out) * 4

    results_by_tau = {}
    # One-time global autograd warmup before any timed/traced measurement to eliminate lazy-init spikes
    _w_net = TwoLayerNet(d_in, d_hid, d_out).to(device)
    _w_x = torch.randn(batch_size, d_in, device=device)
    _w_y = torch.zeros(batch_size, dtype=torch.long, device=device)
    F.cross_entropy(_w_net(_w_x)[0], _w_y).backward()
    del _w_net, _w_x, _w_y
    clean_dev(device)

    for tau in taus:
        bp_ms, loc_ms, mp3_ms = [], [], []
        bp_cpu, loc_cpu, mp3_cpu = [], [], []
        bp_mem, loc_mem, mp3_mem = [], [], []
        bp_tm, loc_tm, mp3_tm = [], [], []
        bp_acc, loc_acc, mp3_acc = [], [], []
        mp3_share = []

        bp_rw_bytes_per_step = 3 * param_bytes + (2 + (1 if tau > 0 else 0)) * act_bytes_per_step

        for seed in range(n_seeds):
            clean_dev(device)
            torch.manual_seed(200 + seed)
            rng = np.random.default_rng(200 + seed)
            W1_true = rng.standard_normal((d_in, d_out)) / np.sqrt(d_in)
            W2_true = rng.standard_normal((d_in, d_out)) / np.sqrt(d_in)
            Xs, ys = [], []
            for t in range(n_steps):
                X_b = rng.standard_normal((batch_size, d_in)).astype(np.float32)
                W_t = W1_true if t < n_steps // 2 else W2_true
                y_b = np.argmax(X_b @ W_t, axis=1).astype(np.int64)
                Xs.append(torch.tensor(X_b, device=device))
                ys.append(torch.tensor(y_b, device=device))

            # ==============================================================
            # 1. Delayed Global BP (buffers ONLY stale gradient queue, exact wall-step tau)
            # ==============================================================
            clean_dev(device)
            base_bp = torch.mps.current_allocated_memory() if device.type == "mps" else 0
            if device.type == "cpu":
                tracemalloc.start()
            net_bp = TwoLayerNet(d_in, d_hid, d_out).to(device)
            opt_bp = torch.optim.SGD(net_bp.parameters(), lr=0.15)
            for w in range(10):
                with torch.no_grad():
                    _ = net_bp(Xs[w % len(Xs)])
            sync_dev(device)

            peak_bp = 0
            grad_queue = []  # list of (deliver_t, [grad tensors])
            correct_bp = 0
            r0 = resource.getrusage(resource.RUSAGE_SELF)
            t0 = time.perf_counter()
            for t in range(n_steps):
                logits, h_act = net_bp(Xs[t])
                correct_bp += int((logits.argmax(dim=1) == ys[t]).sum().item())
                loss = F.cross_entropy(logits, ys[t])
                # Sample forward+autograd peak before backward frees graph
                if device.type == "mps":
                    cur_fwd = max(0, torch.mps.current_allocated_memory() - base_bp)
                    if cur_fwd > peak_bp:
                        peak_bp = cur_fwd
                opt_bp.zero_grad(set_to_none=True)
                loss.backward()
                grad_queue.append((t + tau, [p.grad.detach().clone() for p in net_bp.parameters()]))
                if device.type == "mps":
                    cur_q = max(0, torch.mps.current_allocated_memory() - base_bp)
                else:
                    cur_q = tensor_bytes(net_bp) + tensor_bytes([logits, h_act]) + sum(tensor_bytes(g) for _, g in grad_queue)
                if cur_q > peak_bp:
                    peak_bp = cur_q
                while grad_queue and grad_queue[0][0] <= t:
                    _, old_g = grad_queue.pop(0)
                    for p, g in zip(net_bp.parameters(), old_g):
                        p.grad = g
                    opt_bp.step()
            sync_dev(device)
            bp_ms.append((time.perf_counter() - t0) * 1000.0 / n_steps)
            r1 = resource.getrusage(resource.RUSAGE_SELF)
            bp_cpu.append(((r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)) * 1000.0 / n_steps)
            bp_acc.append(100.0 * correct_bp / (n_steps * batch_size))
            bp_mem.append(peak_bp / 1024.0)
            if device.type == "cpu":
                _, tm_peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                bp_tm.append(tm_peak / 1024.0)
            del grad_queue, net_bp, opt_bp

            # ==============================================================
            # 2. Local FastDelta (zero backward graph, zero gradient queue)
            # ==============================================================
            clean_dev(device)
            base_loc = torch.mps.current_allocated_memory() if device.type == "mps" else 0
            if device.type == "cpu":
                tracemalloc.start()
            net_loc = TwoLayerNet(d_in, d_hid, d_out).to(device)
            for w in range(10):
                with torch.no_grad():
                    _ = net_loc(Xs[w % len(Xs)])
            sync_dev(device)

            peak_loc = 0
            correct_loc = 0
            lr_loc = 0.25
            r0 = resource.getrusage(resource.RUSAGE_SELF)
            t0 = time.perf_counter()
            with torch.no_grad():
                for t in range(n_steps):
                    logits, h = net_loc(Xs[t])
                    correct_loc += int((logits.argmax(dim=1) == ys[t]).sum().item())
                    probs = F.softmax(logits, dim=1)
                    probs[torch.arange(batch_size, device=device), ys[t]] -= 1.0
                    err = probs / batch_size
                    if device.type == "mps":
                        cur = max(0, torch.mps.current_allocated_memory() - base_loc)
                    else:
                        cur = tensor_bytes(net_loc) + tensor_bytes([logits, h, probs, err])
                    if cur > peak_loc:
                        peak_loc = cur
                    net_loc.fc2.weight.add_(err.T @ h, alpha=-lr_loc)
                    net_loc.fc2.bias.add_(err.sum(dim=0), alpha=-lr_loc)
            sync_dev(device)
            loc_ms.append((time.perf_counter() - t0) * 1000.0 / n_steps)
            r1 = resource.getrusage(resource.RUSAGE_SELF)
            loc_cpu.append(((r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)) * 1000.0 / n_steps)
            loc_acc.append(100.0 * correct_loc / (n_steps * batch_size))
            loc_mem.append(peak_loc / 1024.0)
            if device.type == "cpu":
                _, tm_peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                loc_tm.append(tm_peak / 1024.0)
            del net_loc

            # ==============================================================
            # 3. True Stochastic Online Gibbs MP3 (exact wall-step tau, warmup-calibrated latency, zero tau knowledge)
            # ==============================================================
            clean_dev(device)
            base_mp3 = torch.mps.current_allocated_memory() if device.type == "mps" else 0
            if device.type == "cpu":
                tracemalloc.start()
            net_m = TwoLayerNet(d_in, d_hid, d_out).to(device)
            opt_m = torch.optim.SGD(net_m.parameters(), lr=0.15)
            # Calibrate BOTH c_loc_ms AND c_bp_ms directly during warmup on a temporary copy (zero hardcoded multiplier!)
            w_net = TwoLayerNet(d_in, d_hid, d_out).to(device)
            w_opt = torch.optim.SGD(w_net.parameters(), lr=0.15)
            sync_dev(device)
            tw0 = time.perf_counter()
            with torch.no_grad():
                for w in range(10):
                    lw, hw = w_net(Xs[w % len(Xs)])
                    pw = F.softmax(lw, dim=1)
                    pw[torch.arange(batch_size, device=device), ys[w % len(ys)]] -= 1.0
                    ew = pw / batch_size
                    w_net.fc2.weight.add_(ew.T @ hw, alpha=-lr_loc)
                    w_net.fc2.bias.add_(ew.sum(dim=0), alpha=-lr_loc)
            sync_dev(device)
            c_loc_ms = (time.perf_counter() - tw0) * 1000.0 / 10.0

            tw1 = time.perf_counter()
            for w in range(10):
                lw, _ = w_net(Xs[w % len(Xs)])
                w_opt.zero_grad(set_to_none=True)
                F.cross_entropy(lw, ys[w % len(ys)]).backward()
                w_opt.step()
            sync_dev(device)
            c_bp_ms = (time.perf_counter() - tw1) * 1000.0 / 10.0
            del w_net, w_opt
            clean_dev(device)
            base_mp3 = torch.mps.current_allocated_memory() if device.type == "mps" else 0

            rng_gate = np.random.default_rng(900 + seed)
            peak_mp3 = 0
            grad_queue_m = []  # list of (deliver_t, [grad tensors]) -> IDENTICAL wall-step delay & apply order as BP!
            correct_mp3 = 0
            ema_loss_bp, ema_loss_loc = 1.6, 1.6
            T_gibbs = 0.15
            lam_lat = 0.20
            local_steps = 0
            r0 = resource.getrusage(resource.RUSAGE_SELF)
            t0 = time.perf_counter()
            for t in range(n_steps):
                u_bp = -(ema_loss_bp + lam_lat * c_bp_ms)
                u_loc = -(ema_loss_loc + lam_lat * c_loc_ms)
                q_loc = float(1.0 / (1.0 + np.exp(-np.clip((u_loc - u_bp) / T_gibbs, -20.0, 20.0))))
                choose_local = bool(rng_gate.random() < q_loc)

                if choose_local:
                    local_steps += 1
                    with torch.no_grad():
                        logits, h = net_m(Xs[t])
                        correct_mp3 += int((logits.argmax(dim=1) == ys[t]).sum().item())
                        probs = F.softmax(logits, dim=1)
                        p_true = probs[torch.arange(batch_size, device=device), ys[t]].clamp(min=1e-7)
                        loss_val = float((-torch.log(p_true)).mean().item())
                        probs[torch.arange(batch_size, device=device), ys[t]] -= 1.0
                        err = probs / batch_size
                        net_m.fc2.weight.add_(err.T @ h, alpha=-lr_loc)
                        net_m.fc2.bias.add_(err.sum(dim=0), alpha=-lr_loc)
                    if device.type == "mps":
                        cur = max(0, torch.mps.current_allocated_memory() - base_mp3)
                    else:
                        cur = tensor_bytes(net_m) + tensor_bytes([logits, h, probs, err]) + sum(tensor_bytes(g) for _, g in grad_queue_m)
                    ema_loss_loc = 0.80 * ema_loss_loc + 0.20 * loss_val
                else:
                    logits, h_act = net_m(Xs[t])
                    correct_mp3 += int((logits.argmax(dim=1) == ys[t]).sum().item())
                    loss = F.cross_entropy(logits, ys[t])
                    loss_val = float(loss.item())
                    if device.type == "mps":
                        cur_f = max(0, torch.mps.current_allocated_memory() - base_mp3)
                        if cur_f > peak_mp3:
                            peak_mp3 = cur_f
                    opt_m.zero_grad(set_to_none=True)
                    loss.backward()
                    grad_queue_m.append((t + tau, [p.grad.detach().clone() for p in net_m.parameters()]))
                    if device.type == "mps":
                        cur = max(0, torch.mps.current_allocated_memory() - base_mp3)
                    else:
                        cur = tensor_bytes(net_m) + tensor_bytes([logits, h_act]) + sum(tensor_bytes(g) for _, g in grad_queue_m)
                    ema_loss_bp = 0.80 * ema_loss_bp + 0.20 * loss_val

                if cur > peak_mp3:
                    peak_mp3 = cur

                # Apply queued BP gradients AFTER step (exact same execution order as Delayed Global BP!)
                while grad_queue_m and grad_queue_m[0][0] <= t:
                    _, old_g = grad_queue_m.pop(0)
                    for p, g in zip(net_m.parameters(), old_g):
                        p.grad = g
                    opt_m.step()

            sync_dev(device)
            mp3_ms.append((time.perf_counter() - t0) * 1000.0 / n_steps)
            r1 = resource.getrusage(resource.RUSAGE_SELF)
            mp3_cpu.append(((r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)) * 1000.0 / n_steps)
            mp3_acc.append(100.0 * correct_mp3 / (n_steps * batch_size))
            mp3_mem.append(peak_mp3 / 1024.0)
            mp3_share.append(100.0 * local_steps / n_steps)
            if device.type == "cpu":
                _, tm_peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                mp3_tm.append(tm_peak / 1024.0)
            del grad_queue_m, net_m, opt_m, Xs, ys
            clean_dev(device)

        def ms_sd(arr):
            return {"mean": round(float(np.mean(arr)), 4), "sd": round(float(np.std(arr, ddof=1)), 4)}

        bp_m, loc_m, mp3_m = float(np.mean(bp_ms)), float(np.mean(loc_ms)), float(np.mean(mp3_ms))
        bp_pm, loc_pm, mp3_pm = float(np.mean(bp_mem)), float(np.mean(loc_mem)), float(np.mean(mp3_mem))
        bp_a, loc_a, mp3_a = float(np.mean(bp_acc)), float(np.mean(loc_acc)), float(np.mean(mp3_acc))

        entry = {
            "wall_ms_per_step": {
                "bp": ms_sd(bp_ms),
                "local": ms_sd(loc_ms),
                "mp3_stochastic_gibbs": ms_sd(mp3_ms),
                "local_wall_reduction_pct": round(100.0 * (1.0 - loc_m / max(bp_m, 1e-6)), 1),
                "mp3_wall_reduction_pct": round(100.0 * (1.0 - mp3_m / max(bp_m, 1e-6)), 1),
            },
            "cpu_time_ms_per_step": {
                "bp": round(float(np.mean(bp_cpu)), 4),
                "local": round(float(np.mean(loc_cpu)), 4),
                "mp3_stochastic_gibbs": round(float(np.mean(mp3_cpu)), 4),
            },
            "measured_live_peak_memory_kb": {
                "method": "per_controller_baseline_torch_mps_current_allocated_memory_fwd_and_queue" if device.type == "mps" else "per_controller_apples_to_apples_total_live_tensor_bytes_no_act_dup",
                "bp": round(bp_pm, 2),
                "local": round(loc_pm, 2),
                "mp3_stochastic_gibbs": round(mp3_pm, 2),
                "local_mem_reduction_pct": round(100.0 * (1.0 - loc_pm / max(bp_pm, 1e-6)), 1),
                "mp3_mem_reduction_pct": round(100.0 * (1.0 - mp3_pm / max(bp_pm, 1e-6)), 1),
            },
            "analytical_rw_traffic_kb_per_step": {
                "bp": round(bp_rw_bytes_per_step / 1024.0, 2),
                "local": round(local_rw_bytes_per_step / 1024.0, 2),
                "rw_reduction_pct": round(100.0 * (1.0 - local_rw_bytes_per_step / bp_rw_bytes_per_step), 1),
            },
            "mp3_stochastic_local_share_pct": round(float(np.mean(mp3_share)), 1),
            "online_accuracy_pct": {
                "bp": round(bp_a, 2),
                "local": round(loc_a, 2),
                "mp3_stochastic_gibbs": round(mp3_a, 2),
            },
            "acc_per_ms": {
                "bp": round(bp_a / max(bp_m, 1e-6), 1),
                "local": round(loc_a / max(loc_m, 1e-6), 1),
                "mp3_stochastic_gibbs": round(mp3_a / max(mp3_m, 1e-6), 1),
            },
        }
        if device.type == "cpu":
            entry["cpu_tracemalloc_peak_kb"] = {
                "bp": round(float(np.mean(bp_tm)), 2),
                "local": round(float(np.mean(loc_tm)), 2),
                "mp3_stochastic_gibbs": round(float(np.mean(mp3_tm)), 2),
            }
        results_by_tau[str(tau)] = entry
    return results_by_tau


def main():
    t0 = time.time()
    out = {
        "meta": {
            "n_seeds": 8, "n_steps": 160, "batch_size": 64, "d_hid": 512,
            "mp3_routing": "stochastic_gibbs_exact_wallstep_tau_measured_warmup_latencies",
            "memory_accounting": "per_controller_baseline_subtracted_after_cache_clear_no_redundant_act_clone",
        }
    }
    out["apple_cpu"] = measure_device("cpu")
    if torch.backends.mps.is_available():
        out["apple_mps_gpu"] = measure_device("mps")
    out["meta"]["wall_sec"] = round(time.time() - t0, 2)

    out_path = os.path.join(OUT_DIR, "exp_scirev_mc5_real_hardware_cost.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
