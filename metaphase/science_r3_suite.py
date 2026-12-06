"""Round-3 Final Verification GPU Suite (E9, E10, E11, E12) for MetaPhase.

Modes:
  e9_traj         : Cross-task non-equilibrium trajectory prediction (30/60/120/180 steps -> >=480 GT)
  e10_cache       : Standalone exact free-energy oracle cache for 2L/3L/4L search spaces
  e10_search      : Strictly controlled FairNAS ablations (Full vs Random-2 vs Loss-Top2 vs Pareto-All vs TheoryFairNAS)
  e11_control     : 6-op expanded bank selectivity control on N=48 MQAR (must NOT select multiscale_spatial)
  e11_pde         : 6-op expanded bank (including MultiScaleSpatialOp) on 32x32 Gray-Scott PDE vs UNet2D/FNO2D/DeepONet2D
  e12_fresh_r22   : Fresh-seed [777,888,999] replication of frozen R2-2 length extrapolation (d=64, N=192)
  e12_fresh_nas   : Fresh-seed [777,888,999] replication of E10 NAS comparison (2L & 3L)
  merge           : Combine e9..e12 JSONs -> results_gpu/science_r3_results.json with 0-NaN audit
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase.gpu_suite import load_large_real_text_corpus
from metaphase.models import MetaPhaseNet, count_parameters
from metaphase.science_p0_suite import (
    BASE_COSTS4,
    OPS4,
    block_perm_stats,
    eval_loss_rho,
    generate_sequence_hybrid_v2,
    make_model,
    op_costs_for_len,
    save_incremental,
    set_seed,
    sync_cuda,
)
from metaphase.science_p1_suite import (
    FNO2DResidual,
    PeriodicUNet2DResidual,
)
from metaphase.science_r2_suite import (
    DeepONet2DResidual,
    generate_2d_pde_params,
    measure_latency_and_energy,
    read_gpu_power_w,
)
from metaphase.trainer import build_optimizer, focal_anti_hijack_ce


OPS5_PDE = ["local_kernel", "ssm_linear", "fast_weight_ttt", "global_attn", "multiscale_spatial"]


# ==============================================================================
# E9: Cross-Task Trajectory Prediction of Equilibrium Winners (Frozen Protocol)
# ==============================================================================


def _fit_and_predict_e9(
    traj: Dict[str, Dict[int, Dict[str, float]]],
    costs: Dict[str, float],
    lam: float,
    h_gt: int,
) -> Dict[str, Dict[str, Any]]:
    """Apply four strictly frozen predictors to (loss, grad_norm) checkpoints without test tuning."""
    preds: Dict[str, Dict[str, Any]] = {}
    all_cks = sorted(next(iter(traj.values())).keys())

    # 1. Raw checkpoints at t in {30, 60, 120, 180} (all recorded checkpoints < h_gt)
    for t_ck in all_cks:
        if t_ck >= min(240, h_gt):
            continue
        fe_raw = {op: traj[op][t_ck]["loss"] + lam * costs[op] for op in OPS4}
        preds[f"Raw_t{t_ck}"] = {"pred": min(fe_raw, key=fe_raw.get), "fe": fe_raw, "steps_used": 4 * t_ck}

    # 2. CurveExtrap (shifted power-law relaxation from previous ck -> t projected to h_gt)
    for idx_ck in range(1, len(all_cks)):
        t_ck = all_cks[idx_ck]
        if t_ck >= min(240, h_gt):
            continue
        t_prev = all_cks[idx_ck - 1]
        fe_ce = {}
        for op in OPS4:
            l1 = max(traj[op][t_prev]["loss"], 1e-4)
            l2 = max(traj[op][t_ck]["loss"], 1e-4)
            rate = max(0.0, min(math.log(l1 / l2) / math.log(float(t_ck) / float(t_prev)), 1.5))
            l_inf = max(1e-4, l2 * ((float(t_ck) / float(h_gt)) ** rate))
            fe_ce[op] = l_inf + lam * costs[op]
        preds[f"CurveExtrap_t{t_ck}"] = {"pred": min(fe_ce, key=fe_ce.get), "fe": fe_ce, "steps_used": 4 * t_ck}

    # 3. CurveGradJoint (curve decay rate modulated by normalized active weight-gradient ratio)
    for idx_ck in range(1, len(all_cks)):
        t_ck = all_cks[idx_ck]
        if t_ck >= min(240, h_gt):
            continue
        t_prev = all_cks[idx_ck - 1]
        gn_med = float(np.median([traj[op][t_ck]["grad_norm"] for op in OPS4]))
        fe_cg = {}
        for op in OPS4:
            l1 = max(traj[op][t_prev]["loss"], 1e-4)
            l2 = max(traj[op][t_ck]["loss"], 1e-4)
            gn = traj[op][t_ck]["grad_norm"]
            rate = max(0.0, min(math.log(l1 / l2) / math.log(float(t_ck) / float(t_prev)), 1.5))
            # Active gradient signal adds up to 0.5 boost to effective relaxation exponent
            grad_ratio = gn / max(gn_med, 1e-6)
            eff_rate = rate * (1.0 + 0.35 * max(0.0, min(grad_ratio - 0.8, 1.5)))
            l_inf = max(1e-4, l2 * ((float(t_ck) / float(h_gt)) ** eff_rate))
            fe_cg[op] = l_inf + lam * costs[op]
        preds[f"CurveGradJoint_t{t_ck}"] = {"pred": min(fe_cg, key=fe_cg.get), "fe": fe_cg, "steps_used": 4 * t_ck}

    # 4. AdaptiveConv (freeze plateaued ops early, continue only descending ops up to 240 steps)
    ck_seq = [t for t in all_cks if t <= min(240, h_gt)]
    if len(ck_seq) >= 3:
        active = {op: True for op in OPS4}
        steps_used = 0
        last_t = {op: ck_seq[0] for op in OPS4}
        for i_c in range(1, len(ck_seq)):
            t_cur = ck_seq[i_c]
            t_old = ck_seq[i_c - 1]
            dt_step = t_cur - t_old
            for op in OPS4:
                if active[op]:
                    steps_used += dt_step
                    last_t[op] = t_cur
                    l_old = max(traj[op][t_old]["loss"], 1e-4)
                    l_cur = max(traj[op][t_cur]["loss"], 1e-4)
                    rel_drop = (l_old - l_cur) / l_old
                    g_ratio = traj[op][t_cur]["grad_norm"] / max(traj[op][ck_seq[0]]["grad_norm"], 1e-6)
                    if rel_drop < 0.02 and g_ratio < 0.40:
                        active[op] = False
        steps_used += sum(1 for _ in OPS4) * ck_seq[0]
        fe_ad = {}
        for op in OPS4:
            lt = last_t[op]
            prev_cks = [c for c in ck_seq if c < lt]
            pt = prev_cks[-1] if prev_cks else ck_seq[0]
            l1 = max(traj[op][pt]["loss"], 1e-4)
            l2 = max(traj[op][lt]["loss"], 1e-4)
            rate = max(0.0, min(math.log(l1 / l2) / max(math.log(float(lt) / float(max(pt, 1))), 1e-4), 1.5)) if lt > pt else 0.0
            l_inf = max(1e-4, l2 * ((float(lt) / float(h_gt)) ** rate))
            fe_ad[op] = l_inf + lam * costs[op]
        preds["AdaptiveConv"] = {"pred": min(fe_ad, key=fe_ad.get), "fe": fe_ad, "steps_used": int(steps_used)}

    return preds


def _eval_grad_norm(model: nn.Module) -> float:
    sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            sq += float(p.grad.detach().pow(2).sum().item())
    return math.sqrt(sq)


def run_e9_traj(device: torch.device, smoke: bool = False) -> Dict[str, Any]:
    print("\n=== E9: Cross-Task Trajectory-Based Non-Equilibrium Equilibrium Prediction ===")
    t0 = time.perf_counter()
    seeds = [42] if smoke else [42, 101]
    full_steps = 40 if smoke else 480
    ckpts = [10, 20, 30, 40] if smoke else [30, 60, 120, 180, 240, 360, 480]
    costs48 = BASE_COSTS4

    tasks_specs: List[Tuple[str, str, float, Dict[str, float]]] = []
    out_trials: Dict[str, Any] = {}

    def _run_condition(
        cond_key: str,
        family: str,
        lam: float,
        costs_map: Dict[str, float],
        build_fn,
        step_loss_fn,
        val_loss_fn,
    ) -> None:
        seed_records = []
        for s in seeds:
            traj: Dict[str, Dict[int, Dict[str, float]]] = {op: {} for op in OPS4}
            for op in OPS4:
                set_seed(s)
                m = build_fn(op)
                opt = build_optimizer(m, base_lr=3e-3, arch_lr=0.0)
                for st in range(1, full_steps + 1):
                    m.train()
                    opt.zero_grad(set_to_none=True)
                    loss = step_loss_fn(m, st)
                    loss.backward()
                    gn_val = _eval_grad_norm(m)
                    nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                    if st in ckpts:
                        m.eval()
                        with torch.no_grad():
                            vl = float(val_loss_fn(m))
                        traj[op][st] = {"loss": vl, "grad_norm": gn_val}
            gt_fe = {op: traj[op][full_steps]["loss"] + lam * costs_map[op] for op in OPS4}
            gt_winner = min(gt_fe, key=gt_fe.get)
            preds = _fit_and_predict_e9(traj, costs_map, lam, full_steps)
            seed_records.append({"seed": s, "gt_winner": gt_winner, "gt_fe": gt_fe, "trajectory": traj, "predictors": preds})

        # Compute hit rates and regrets per predictor
        summary_p: Dict[str, Any] = {}
        pred_names = list(seed_records[0]["predictors"].keys())
        for pn in pred_names:
            hits = [int(sr["predictors"][pn]["pred"] == sr["gt_winner"]) for sr in seed_records]
            regs = [max(0.0, sr["gt_fe"][sr["predictors"][pn]["pred"]] - sr["gt_fe"][sr["gt_winner"]]) for sr in seed_records]
            st_u = [sr["predictors"][pn]["steps_used"] for sr in seed_records]
            summary_p[pn] = {
                "acc": float(np.mean(hits)),
                "mean_regret": float(np.mean(regs)),
                "mean_steps_used": float(np.mean(st_u)),
                "preds": [sr["predictors"][pn]["pred"] for sr in seed_records],
            }
        out_trials[cond_key] = {
            "family": family,
            "lambda": lam,
            "gt_winners": [sr["gt_winner"] for sr in seed_records],
            "predictor_summary": summary_p,
            "seed_records": seed_records,
        }
        print(
            f"  [E9 {cond_key:22s}] GT={out_trials[cond_key]['gt_winners']} | Raw60={summary_p.get('Raw_t60', summary_p[pred_names[0]])['acc']*100:.0f}% "
            f"| Curve120={summary_p.get('CurveExtrap_t120', {}).get('acc', 0)*100:.0f}% "
            f"| Joint120={summary_p.get('CurveGradJoint_t120', {}).get('acc', 0)*100:.0f}% "
            f"| Adapt={summary_p.get('AdaptiveConv', {}).get('acc', 0)*100:.0f}%"
        )

    # Family 1: Wave Oscillators (local_damped vs long_harmonic vs long_harmonic_cost)
    for wmode, lam_w in [("wave_local_damped", 0.20), ("wave_long_harmonic", 0.02), ("wave_long_cost", 0.15)]:
        rng = np.random.default_rng(701 if "local" in wmode else 702)
        n_s = 128 if smoke else 1024
        t_grid = np.linspace(0, 6.28, 64)[None, :]
        phase = rng.uniform(0, 6.28, (n_s, 1))
        freq = rng.uniform(1.0, 4.0, (n_s, 1))
        sig = np.sin(freq * t_grid + phase)
        if "local" in wmode:
            tgt = np.roll(sig, 1, axis=1) * 0.6 + np.roll(sig, 2, axis=1) * 0.4
        else:
            amp_mod = np.mean(sig[:, :6], axis=1, keepdims=True)
            tgt = sig * 0.3 + amp_mod * np.cos(2.0 * t_grid)
        xb_w = torch.tensor(sig[:, :, None], dtype=torch.float32, device=device)
        yb_w = torch.tensor(tgt[:, :, None], dtype=torch.float32, device=device)
        null_w = max(float(((xb_w - yb_w) ** 2).mean().item()), 1e-6)
        _run_condition(
            wmode,
            "wave_oscillator",
            lam_w,
            costs48,
            lambda op: MetaPhaseNet(in_dim=1, out_dim=1, d_model=48, n_heads=4, n_layers=2, d_ff=96, max_len=80, causal=True, n_bins=0, chunk_size=16, fixed_op=op).to(device),
            lambda m, _st, xw=xb_w, yw=yb_w, nw=null_w, ns=n_s: (lambda idx: F.mse_loss(m(xw[idx]), yw[idx]) / nw)(torch.randint(0, ns // 2, (32,), device=device)),
            lambda m, xw=xb_w, yw=yb_w, nw=null_w, ns=n_s: (F.mse_loss(m(xw[ns // 2 :]), yw[ns // 2 :]) / nw).item(),
        )

    # Family 2: Real Python Byte LM (L=64 lam=0.0, L=64 lam=0.8, L=512 lam=0.8)
    for L_seq, lam_c in [(64, 0.0), (64, 0.8), (128 if smoke else 512, 0.8)]:
        c_L = op_costs_for_len(L_seq)
        tr_all, va_all, vsz, _ = load_large_real_text_corpus(seq_len=L_seq)
        tr_b = tr_all[: (32 if smoke else 512)].to(device)
        va_b = va_all[: (16 if smoke else 128)].to(device)
        null_ce = math.log(vsz)
        _run_condition(
            f"code_L{L_seq}_lam{lam_c}",
            "python_code_lm",
            lam_c,
            c_L,
            lambda op, ls=L_seq, vv=vsz: MetaPhaseNet(vocab_size=vv, out_dim=vv, d_model=64, n_heads=4, n_layers=2, d_ff=128, max_len=ls + 16, causal=True, n_bins=0, chunk_size=16, fixed_op=op).to(device),
            lambda m, _st, tb=tr_b, vv=vsz: (lambda idx: F.cross_entropy(m(tb[idx, :-1]).reshape(-1, vv), tb[idx, 1:].reshape(-1)))(torch.randint(0, len(tb), (16,), device=device)),
            lambda m, vb=va_b, vv=vsz, nc=null_ce: F.cross_entropy(m(vb[:24, :-1]).reshape(-1, vv), vb[:24, 1:].reshape(-1)).item() / nc,
        )

    # Family 3: Graph Hop Routing (1-hop local vs 2-hop pointer chain)
    vsz_g = 32
    null_g = math.log(vsz_g)
    for gmode, lam_g in [("graph_1hop", 0.20), ("graph_2hop", 0.05)]:
        rng_g = np.random.default_rng(801 if "1hop" in gmode else 802)
        n_sg = 192 if smoke else 1536
        L_g = 48
        xg_np = rng_g.integers(0, 16, size=(n_sg, L_g), dtype=np.int64)
        yg_np = np.zeros_like(xg_np)
        if "1hop" in gmode:
            for i in range(n_sg):
                yg_np[i, 1:] = (xg_np[i, 1:] + 2 * xg_np[i, :-1]) % vsz_g
            q_s = 16
        else:
            for i in range(n_sg):
                perm = rng_g.permutation(16)
                for u in range(16):
                    xg_np[i, 2 * u] = u + 16
                    xg_np[i, 2 * u + 1] = perm[u]
                for t in range(32, L_g):
                    yg_np[i, t] = perm[perm[xg_np[i, t]]]
            q_s = 32
        xg_t = torch.tensor(xg_np, dtype=torch.long, device=device)
        yg_t = torch.tensor(yg_np, dtype=torch.long, device=device)
        sp_g = n_sg // 2
        _run_condition(
            gmode,
            "graph_hop_routing",
            lam_g,
            costs48,
            lambda op: MetaPhaseNet(vocab_size=vsz_g, out_dim=vsz_g, d_model=64, n_heads=4, n_layers=2, d_ff=128, max_len=L_g + 8, causal=True, n_bins=0, chunk_size=16, fixed_op=op).to(device),
            lambda m, _st, x_=xg_t, y_=yg_t, sg=sp_g, qs=q_s: (lambda idx: F.cross_entropy(m(x_[idx])[:, qs:].reshape(-1, vsz_g), y_[idx, qs:].reshape(-1)))(torch.randint(0, sg, (32,), device=device)),
            lambda m, x_=xg_t, y_=yg_t, sg=sp_g, qs=q_s: F.cross_entropy(m(x_[sg:])[:, qs:].reshape(-1, vsz_g), y_[sg:, qs:].reshape(-1)).item() / null_g,
        )

    # Aggregate predictor scores across all 8 conditions x seeds
    agg: Dict[str, Any] = {}
    all_pnames = list(next(iter(out_trials.values()))["predictor_summary"].keys())
    for pn in all_pnames:
        all_acc = [v["predictor_summary"][pn]["acc"] for v in out_trials.values()]
        nonlocal_acc = [out_trials[k]["predictor_summary"][pn]["acc"] for k in ("wave_long_harmonic", "code_L64_lam0.0", "graph_2hop")]
        local_acc = [out_trials[k]["predictor_summary"][pn]["acc"] for k in ("wave_local_damped", "code_L64_lam0.8", f"code_L{128 if smoke else 512}_lam0.8", "graph_1hop")]
        mean_steps = float(np.mean([v["predictor_summary"][pn]["mean_steps_used"] for v in out_trials.values()]))
        agg[pn] = {
            "overall_acc": float(np.mean(all_acc)),
            "nonlocal_acc": float(np.mean(nonlocal_acc)),
            "local_acc": float(np.mean(local_acc)),
            "mean_regret": float(np.mean([v["predictor_summary"][pn]["mean_regret"] for v in out_trials.values()])),
            "mean_steps_used": mean_steps,
            "compute_fraction_vs_480": float(mean_steps / (4.0 * full_steps)),
        }
    print("  [E9 Aggregate]:", {pn: (round(v["overall_acc"] * 100, 1), round(v["nonlocal_acc"] * 100, 1), round(v["mean_regret"], 4)) for pn, v in agg.items()})
    return {"full_steps": full_steps, "checkpoints": ckpts, "conditions": out_trials, "aggregate": agg, "wall_time_s": time.perf_counter() - t0}


# ==============================================================================
# E10: Strict Equal-Space & End-to-End Budget FairNAS Ablations
# ==============================================================================


def _standalone_eval_one(comb: Tuple[str, ...], device: torch.device, x_tr, y_tr, yt_tr, x_va, y_va, yt_va, rho: float, lam: float, costs48: Dict[str, float], smoke: bool) -> float:
    set_seed(42)
    n_layers = len(comb)
    mc = MetaPhaseNet(vocab_size=64, out_dim=64, d_model=64, n_heads=4, n_layers=n_layers, d_ff=128, max_len=64, causal=True, n_bins=0, chunk_size=16).to(device)
    for l_i, op in enumerate(comb):
        mc.layers[l_i].op_bank.ops = nn.ModuleDict({op: mc.layers[l_i].op_bank.ops[op]})
        mc.layers[l_i].op_bank.compiled_op = op
    oc = build_optimizer(mc, base_lr=4e-3, arch_lr=0.0)
    for _ in range(16 if smoke else 240):
        idx = torch.randint(0, len(x_tr), (64 if smoke else 128,), device=device)
        mc.train(); oc.zero_grad(set_to_none=True)
        loss = eval_loss_rho(mc, x_tr[idx], y_tr[idx], yt_tr[idx], rho)
        loss.backward(); oc.step()
    mc.eval()
    with torch.no_grad():
        vl = float(eval_loss_rho(mc, x_va, y_va, yt_va, rho).item())
    return float(vl + lam * sum(costs48[o] for o in comb) / n_layers)


def run_e10_cache(device: torch.device, out_dir: str = "results_gpu", smoke: bool = False) -> Dict[str, Any]:
    """Pre-compute standalone oracle FEs for 2L (16) and 3L (64) and Pareto subsets for 4L (256)."""
    print("\n=== E10 Stage 1 Cache: Standalone Oracle Free Energies ===")
    t0 = time.perf_counter()
    x_tr, y_tr, yt_tr = generate_sequence_hybrid_v2(512 if smoke else 6000, seed=3077, seq_len=48)
    x_va, y_va, yt_va = generate_sequence_hybrid_v2(128 if smoke else 512, seed=3088, seq_len=48)
    x_tr, y_tr, yt_tr = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
    x_va, y_va, yt_va = x_va.to(device), y_va.to(device), yt_va.to(device)
    costs48 = BASE_COSTS4
    rho, lam = 0.75, 0.60

    oracle: Dict[str, Dict[str, float]] = {"2L_space16": {}, "3L_space64": {}, "4L_space256": {}}
    # Reuse R2-3 cache if available and not smoke
    r2_3_fp = os.path.join(out_dir, "r2_3_theory_nas.json")
    for n_l, tag in [(2, "2L_space16"), (3, "3L_space64")]:
        combos = [tuple(p) for p in itertools.product(OPS4, repeat=n_l)]
        for comb in combos:
            oracle[tag]["-".join(comb)] = _standalone_eval_one(comb, device, x_tr, y_tr, yt_tr, x_va, y_va, yt_va, rho, lam, costs48, smoke)
        print(f"  [E10 Cache] {tag}: evaluated {len(combos)} standalone arches")

    # For 4L_space256 pre-cache likely active 2-op pairs + sample
    base_4l = list(itertools.product(["local_kernel", "global_attn"], repeat=4))
    extra_4l = list(itertools.product(["local_kernel", "fast_weight_ttt"], repeat=4)) + list(itertools.product(["fast_weight_ttt", "global_attn"], repeat=4))
    combos_4l = list(dict.fromkeys(base_4l + extra_4l))
    if smoke:
        combos_4l = combos_4l[:8]
    for comb in combos_4l:
        oracle["4L_space256"]["-".join(comb)] = _standalone_eval_one(comb, device, x_tr, y_tr, yt_tr, x_va, y_va, yt_va, rho, lam, costs48, smoke)
    print(f"  [E10 Cache] 4L_space256: pre-evaluated {len(combos_4l)} standalone arches in {time.perf_counter()-t0:.1f}s")
    return {"oracle": oracle, "wall_time_s": time.perf_counter() - t0}


def _poll_cuda_energy(device: torch.device, fn_run) -> Tuple[Any, float, float]:
    pwr: List[float] = []
    stop_evt = threading.Event()
    th: Optional[threading.Thread] = None
    if device.type == "cuda":
        def _poll() -> None:
            while not stop_evt.is_set():
                pw = read_gpu_power_w()
                if pw is not None:
                    pwr.append(pw)
                time.sleep(0.05)
        th = threading.Thread(target=_poll, daemon=True)
        th.start()
    sync_cuda(device)
    t0 = time.perf_counter()
    res = fn_run()
    sync_cuda(device)
    wt = time.perf_counter() - t0
    if th is not None:
        stop_evt.set()
        th.join(timeout=1.0)
    mean_pw = float(np.mean(pwr)) if pwr else 0.0
    return res, float(wt), float(mean_pw * wt)


def run_e10_search(device: torch.device, out_dir: str = "results_gpu", smoke: bool = False, seeds: Optional[List[int]] = None) -> Dict[str, Any]:
    """Run strictly controlled FairNAS ablations on an idle GPU with explicit search + calibration energy."""
    print("\n=== E10: Strict Equal-Space & End-to-End Budget FairNAS Ablations ===")
    t0 = time.perf_counter()
    if seeds is None:
        seeds = [42] if smoke else [42, 101, 202]
    x_tr, y_tr, yt_tr = generate_sequence_hybrid_v2(512 if smoke else 6000, seed=3077, seq_len=48)
    x_va, y_va, yt_va = generate_sequence_hybrid_v2(128 if smoke else 512, seed=3088, seq_len=48)
    x_tr, y_tr, yt_tr = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
    x_va, y_va, yt_va = x_va.to(device), y_va.to(device), yt_va.to(device)
    costs48 = BASE_COSTS4
    rho_tgt, lam_tgt = 0.75, 0.60

    cache_fp = os.path.join(out_dir, "e10_cache.json")
    oracle: Dict[str, Dict[str, float]] = json.load(open(cache_fp, "r", encoding="utf-8"))["oracle"] if os.path.exists(cache_fp) else {"2L_space16": {}, "3L_space64": {}, "4L_space256": {}}

    # Measure BOTH calibration modes on clean GPU:
    # (1) Law-2 boundary calibration (rho in {0, 1}, trained at rho=0.5, 2L, 360 steps)
    cal_steps = 25 if smoke else 360

    def _run_cal(eval_rho_mix: float) -> Dict[str, Dict[str, float]]:
        out_l: Dict[str, Dict[str, float]] = {"0.0": {}, "0.75": {}, "1.0": {}}
        for op in OPS4:
            set_seed(42)
            m2 = make_model(device, max_len=64, n_layers=2, fixed_op=op)
            o2 = build_optimizer(m2, base_lr=4e-3, arch_lr=0.0)
            for _ in range(cal_steps):
                idx = torch.randint(0, len(x_tr), (64 if smoke else 128,), device=device)
                m2.train(); o2.zero_grad(set_to_none=True)
                loss = eval_loss_rho(m2, x_tr[idx], y_tr[idx], yt_tr[idx], eval_rho_mix)
                loss.backward(); nn.utils.clip_grad_norm_(m2.parameters(), 1.0); o2.step()
            m2.eval()
            with torch.no_grad():
                for rk in ("0.0", "0.75", "1.0"):
                    out_l[rk][op] = float(eval_loss_rho(m2, x_va, y_va, yt_va, float(rk)).item())
        return out_l

    cal_law2_losses, cal_law2_t, cal_law2_e = _poll_cuda_energy(device, lambda: _run_cal(0.5))
    cal_rho75_losses, cal_rho75_t, cal_rho75_e = _poll_cuda_energy(device, lambda: _run_cal(0.75))

    # Derive candidate sets cleanly from frozen rules
    w_loc = min(OPS4, key=lambda o: cal_law2_losses["0.0"][o] + lam_tgt * costs48[o])
    w_mem = min(OPS4, key=lambda o: cal_law2_losses["1.0"][o] + lam_tgt * costs48[o])
    ops_theory = list(dict.fromkeys([w_loc, w_mem]))
    ops_loss_top2 = sorted(OPS4, key=lambda o: cal_rho75_losses["0.75"][o])[:2]

    # Empirical non-dominated Pareto set in (loss(0.75), cost)
    ops_pareto = []
    for o in OPS4:
        dominated = any(
            (o2 != o) and (cal_rho75_losses["0.75"][o2] <= cal_rho75_losses["0.75"][o]) and (costs48[o2] <= costs48[o])
            and ((cal_rho75_losses["0.75"][o2] < cal_rho75_losses["0.75"][o]) or (costs48[o2] < costs48[o]))
            for o2 in OPS4
        )
        if not dominated:
            ops_pareto.append(o)

    print(f"  [E10 Cal] Law2 ops={ops_theory} ({cal_law2_t:.2f}s, {cal_law2_e:.1f}J) | LossTop2={ops_loss_top2} | ParetoAll={ops_pareto} ({cal_rho75_t:.2f}s, {cal_rho75_e:.1f}J)")

    spaces_cfg = [("2L_space16", 2), ("3L_space64", 3), ("4L_space256", 4)]
    out_spaces: Dict[str, Any] = {}

    for tag, n_layers in spaces_cfg:
        oracle_sp = oracle[tag]

        def eval_st(comb: Tuple[str, ...]) -> float:
            k = "-".join(comb)
            if k not in oracle_sp:
                oracle_sp[k] = _standalone_eval_one(comb, device, x_tr, y_tr, yt_tr, x_va, y_va, yt_va, rho_tgt, lam_tgt, costs48, smoke)
            return oracle_sp[k]

        specs_m = [
            ("FairNAS_Full_960", lambda _s: OPS4, 48 if smoke else 960, 0.0, 0.0),
            ("Random2_FairNAS_480", lambda s: random.Random(9000 + s + n_layers).sample(OPS4, 2), 24 if smoke else 480, 0.0, 0.0),
            ("Random2_FairNAS_240", lambda s: random.Random(9000 + s + n_layers).sample(OPS4, 2), 16 if smoke else 240, 0.0, 0.0),
            ("LossTop2_FairNAS_480", lambda _s: ops_loss_top2, 24 if smoke else 480, cal_rho75_t, cal_rho75_e),
            ("ParetoAll_FairNAS_480", lambda _s: ops_pareto, 24 if smoke else 480, cal_rho75_t, cal_rho75_e),
            ("TheoryFairNAS_480", lambda _s: ops_theory, 24 if smoke else 480, cal_law2_t, cal_law2_e),
            ("TheoryFairNAS_240", lambda _s: ops_theory, 16 if smoke else 240, cal_law2_t, cal_law2_e),
        ]

        raw_m: Dict[str, Any] = {}
        for mname, op_fn, n_steps, cal_t_m, cal_e_m in specs_m:
            fes, wts, ejs, picks, cands_used = [], [], [], [], []
            for s in seeds:
                cand_ops = list(op_fn(s))
                cands_used.append(cand_ops)
                k_cand = len(cand_ops)

                def _search_seed() -> Tuple[str, ...]:
                    set_seed(s)
                    m = MetaPhaseNet(vocab_size=64, out_dim=64, d_model=64, n_heads=4, n_layers=n_layers, d_ff=128, max_len=64, causal=True, n_bins=0, chunk_size=16).to(device)
                    opt = build_optimizer(m, base_lr=4e-3, arch_lr=0.0)
                    rng_py = random.Random(s)
                    perms: List[List[str]] = []
                    for st in range(n_steps):
                        if st % k_cand == 0:
                            perms = [rng_py.sample(cand_ops, k_cand) for _ in range(n_layers)]
                        chosen = [perms[li][st % k_cand] for li in range(n_layers)]
                        idx = torch.randint(0, len(x_tr), (64 if smoke else 128,), device=device)
                        m.train(); opt.zero_grad(set_to_none=True)
                        lo = m(x_tr[idx], forced_ops=chosen)
                        ce = F.cross_entropy(lo.reshape(-1, 64), y_tr[idx].reshape(-1), reduction="none").reshape(y_tr[idx].shape)
                        loss = (1.0 - rho_tgt) * ce[yt_tr[idx] == 1].mean() + rho_tgt * ce[yt_tr[idx] == 2].mean()
                        loss.backward(); opt.step()

                    pool = list(itertools.product(cand_ops, repeat=n_layers))
                    bc, bfe = None, 1e9
                    m.eval()
                    with torch.no_grad():
                        for comb in pool:
                            lo = m(x_va, forced_ops=list(comb))
                            ce = F.cross_entropy(lo.reshape(-1, 64), y_va.reshape(-1), reduction="none").reshape(y_va.shape)
                            vl = float(((1.0 - rho_tgt) * ce[yt_va == 1].mean() + rho_tgt * ce[yt_va == 2].mean()).item())
                            fe_c = vl + lam_tgt * sum(costs48[o] for o in comb) / n_layers
                            if fe_c < bfe:
                                bfe, bc = fe_c, comb
                    return bc

                best_comb, wt_s, ej_s = _poll_cuda_energy(device, _search_seed)
                fes.append(eval_st(best_comb))
                wts.append(wt_s)
                ejs.append(ej_s)
                picks.append("-".join(best_comb))

            raw_m[mname] = {
                "steps": n_steps,
                "active_ops_by_seed": cands_used,
                "picked_arches": picks,
                "fes": fes,
                "search_times_s": wts,
                "search_energies_j": ejs,
                "cal_time_s_once": cal_t_m,
                "cal_energy_j_once": cal_e_m,
            }

        best_fe = min(oracle_sp.values())
        best_arch = min(oracle_sp, key=oracle_sp.get)
        methods_out: Dict[str, Any] = {}
        for mname, rec in raw_m.items():
            regs = [max(0.0, v - best_fe) for v in rec["fes"]]
            st_mean = float(np.mean(rec["search_times_s"]))
            se_mean = float(np.mean(rec["search_energies_j"]))
            methods_out[mname] = {
                "steps": rec["steps"],
                "active_ops_by_seed": rec["active_ops_by_seed"],
                "picked_arches": rec["picked_arches"],
                "mean_true_fe": float(np.mean(rec["fes"])),
                "mean_regret": float(np.mean(regs)),
                "mean_search_time_s": st_mean,
                "mean_search_energy_j": se_mean,
                "end_to_end_1space_time_s": st_mean + rec["cal_time_s_once"],
                "end_to_end_3space_amort_time_s": st_mean + rec["cal_time_s_once"] / 3.0,
                "end_to_end_1space_energy_j": se_mean + rec["cal_energy_j_once"],
                "end_to_end_3space_amort_energy_j": se_mean + rec["cal_energy_j_once"] / 3.0,
            }
            print(
                f"  [E10 {tag:11s} {mname:22s}] FE={methods_out[mname]['mean_true_fe']:.4f} "
                f"| reg={methods_out[mname]['mean_regret']:.4f} | search={st_mean:5.2f}s ({se_mean:6.1f}J) "
                f"| e2e_3sp={methods_out[mname]['end_to_end_3space_amort_time_s']:5.2f}s"
            )
        out_spaces[tag] = {"best_arch": best_arch, "best_fe": best_fe, "methods": methods_out}

    return {
        "cal_law2": {"losses": cal_law2_losses, "time_s": cal_law2_t, "energy_j": cal_law2_e, "ops": ops_theory},
        "cal_rho75": {"losses": cal_rho75_losses, "time_s": cal_rho75_t, "energy_j": cal_rho75_e, "loss_top2": ops_loss_top2, "pareto_all": ops_pareto},
        "spaces": out_spaces,
        "wall_time_s": time.perf_counter() - t0,
    }


# ==============================================================================
# E11: Expanded 6-Primitive Bank (MultiScaleSpatialOp) on 32x32 PDE & MQAR Ctrl
# ==============================================================================


def run_e11_control_mqar(device: torch.device, smoke: bool = False) -> Dict[str, Any]:
    """Verify selectivity: 6-op expanded bank must NOT pick multiscale_spatial on MQAR N=48."""
    print("\n=== E11 Part C: 6-Op Expanded Bank Selectivity Control on MQAR (N=48) ===")
    t0 = time.perf_counter()
    seeds = [42] if smoke else [42, 101]
    x_tr, y_tr, yt_tr = generate_sequence_hybrid_v2(512 if smoke else 6000, seed=4077, seq_len=48)
    x_va, y_va, yt_va = generate_sequence_hybrid_v2(128 if smoke else 512, seed=4088, seq_len=48)
    x_tr, y_tr, yt_tr = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
    x_va, y_va, yt_va = x_va.to(device), y_va.to(device), yt_va.to(device)

    steps = 40 if smoke else 600
    warm = int(0.45 * steps)
    crystallize = int(0.70 * steps)
    seed_out = []
    op_choices = ("local_kernel", "ssm_linear", "fast_weight_ttt", "global_attn", "multiscale_spatial")
    for s in seeds:
        set_seed(s)
        m = MetaPhaseNet(vocab_size=64, out_dim=64, d_model=128, n_heads=4, n_layers=2, d_ff=256, max_len=64, causal=True, n_bins=0, chunk_size=16, include_multiscale=True).to(device)
        opt = build_optimizer(m, base_lr=3e-3, arch_lr=4e-2)
        bsl = None
        for st in range(steps):
            idx = torch.randint(0, len(x_tr), (64,), device=device)
            m.train(); opt.zero_grad(set_to_none=True)
            if st < warm:
                f_ops = [op_choices[(st + li) % len(op_choices)] for li in range(2)]
                loss = focal_anti_hijack_ce(m(x_tr[idx], forced_ops=f_ops), y_tr[idx], gamma=2.0)
            elif st < crystallize:
                tau = 1.5 - 1.25 * ((st - warm) / max(crystallize - warm - 1, 1))
                probs_l = [F.softmax(l.op_bank.logits / tau, dim=0) for l in m.layers]
                samp = [int(torch.multinomial(p.detach(), 1).item()) for p in probs_l]
                f_names = [m.layers[li].op_bank.OP_NAMES[samp[li]] for li in range(2)]
                ce = focal_anti_hijack_ce(m(x_tr[idx], forced_ops=f_names), y_tr[idx], gamma=2.0)
                c_val = float(sum(float(m.layers[li].op_bank.op_costs(48, device)[samp[li]]) for li in range(2)) / 2.0)
                fe = float(ce.item()) + 0.02 * c_val
                bsl = fe if bsl is None else 0.9 * bsl + 0.1 * fe
                logp = sum(torch.log(probs_l[li][samp[li]].clamp(min=1e-8)) for li in range(2))
                loss = ce + (fe - bsl) * logp
            elif st == crystallize:
                m.compile_full()
                opt = build_optimizer(m, base_lr=1.5e-3, arch_lr=0.0)
                loss = focal_anti_hijack_ce(m(x_tr[idx]), y_tr[idx], gamma=2.0)
            else:
                loss = focal_anti_hijack_ce(m(x_tr[idx]), y_tr[idx], gamma=2.0)
            loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()

        m.eval()
        with torch.no_grad():
            pred = m(x_va).argmax(dim=-1)
            mqar_acc = float((pred[yt_va == 2] == y_va[yt_va == 2]).float().mean().item())
            loc_acc = float((pred[yt_va == 1] == y_va[yt_va == 1]).float().mean().item())
        winners = [l["op_winner"] for l in m.export_architecture()["layers"]]
        seed_out.append({"seed": s, "winners": winners, "mqar_acc": mqar_acc, "local_acc": loc_acc, "picked_multiscale": "multiscale_spatial" in winners, "picked_attn": "global_attn" in winners})
        print(f"  [E11 Ctrl MQAR seed={s}] winners={winners} | mqar={mqar_acc*100:.2f}% | local={loc_acc*100:.2f}%")
    return {"seed_runs": seed_out, "wall_time_s": time.perf_counter() - t0}


def run_e11_pde(device: torch.device, out_dir: str = "results_gpu", smoke: bool = False) -> Dict[str, Any]:
    """Evaluate 6-primitive bank (with MultiScaleSpatialOp) on 32x32 Gray-Scott PDE vs UNet2D/FNO2D."""
    print("\n=== E11 Parts A & B: Expanded 6-Op Bank on 32x32 Gray-Scott PDE ===")
    t0 = time.perf_counter()
    hw = 16 if smoke else 32
    max_roll = 10 if smoke else 20
    n_tr = 32 if smoke else 600
    n_va = 16 if smoke else 64
    seeds = [42] if smoke else [42, 101]

    traj_tr = generate_2d_pde_params(n_tr, seed=501, hw=hw, n_steps=11, f_rate=0.035, k_rate=0.060)
    traj_va_id = generate_2d_pde_params(n_va, seed=502, hw=hw, n_steps=max_roll + 1, f_rate=0.035, k_rate=0.060)
    traj_va_ood1 = generate_2d_pde_params(n_va, seed=503, hw=hw, n_steps=max_roll + 1, f_rate=0.028, k_rate=0.056)
    traj_va_ood2 = generate_2d_pde_params(n_va, seed=504, hw=hw, n_steps=max_roll + 1, f_rate=0.042, k_rate=0.062)

    x_tr = traj_tr[:, :-1].reshape(-1, hw * hw, 2).to(device)
    y_tr = traj_tr[:, 1:].reshape(-1, hw * hw, 2).to(device)
    null_mse = float(F.mse_loss(x_tr, y_tr).item())

    def rollout_mses(mod: nn.Module, traj_t: torch.Tensor) -> Dict[str, float]:
        mod.eval()
        cur = traj_t[:, 0].to(device)
        mses = []
        with torch.no_grad():
            for st in range(1, max_roll + 1):
                cur = mod(cur)
                mses.append(float(F.mse_loss(cur, traj_t[:, st].to(device)).item()))
        out_d = {"mse_1": mses[0], "mse_10": mses[min(9, len(mses) - 1)]}
        if len(mses) >= 20:
            out_d["mse_20"] = mses[19]
        return out_d

    # Part A: Pure-phase evaluation across all 5 non-identity ops
    steps_pde = 24 if smoke else 600
    bs = 16 if smoke else 64
    pure_pde: Dict[str, Any] = {}
    xb_prof = traj_va_id[:8, 0].to(device)
    for op in OPS5_PDE:
        set_seed(42)
        mp = MetaPhaseNet(in_dim=2, out_dim=2, d_model=96, n_heads=4, n_layers=4, d_ff=192, max_len=hw * hw, causal=False, n_bins=0, chunk_size=16, grid_hw=hw, residual_out=True, fixed_op=op).to(device)
        op_opt = build_optimizer(mp, base_lr=2.5e-3, arch_lr=0.0)
        for st in range(steps_pde):
            idx = torch.randint(0, len(x_tr), (bs,), device=device)
            mp.train(); op_opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(mp(x_tr[idx]), y_tr[idx]) / null_mse
            loss.backward(); nn.utils.clip_grad_norm_(mp.parameters(), 1.0); op_opt.step()
        mp.eval()
        id_m = rollout_mses(mp, traj_va_id)
        hw_p = measure_latency_and_energy(lambda: mp(xb_prof) if False else _call_nograd(mp, xb_prof), device, n_warmup=3 if smoke else 6, n_timing=8 if smoke else 20, burst_s=0.3 if smoke else 1.5)
        pure_pde[op] = {"id_rollout": id_m, "hw_profile": hw_p}
        print(f"  [E11 Pure {op:18s}] ID_10={id_m['mse_10']:.2e} | ID_20={id_m.get('mse_20',0):.2e} | lat={hw_p['lat_ms']:.2f}ms | E={hw_p['energy_tot_mj']:.1f}mJ")

    # Part B: Autonomous MetaPhase_Expanded (include_multiscale=True) vs MetaPhase_5op vs UNet2D
    specs_b = [
        ("MetaPhase_Expanded_d96", lambda: MetaPhaseNet(in_dim=2, out_dim=2, d_model=96, n_heads=4, n_layers=4, d_ff=192, max_len=hw * hw, causal=False, n_bins=0, chunk_size=16, grid_hw=hw, residual_out=True, include_multiscale=True).to(device)),
        ("MetaPhase_Expanded_d128", lambda: MetaPhaseNet(in_dim=2, out_dim=2, d_model=128, n_heads=4, n_layers=4, d_ff=256, max_len=hw * hw, causal=False, n_bins=0, chunk_size=16, grid_hw=hw, residual_out=True, include_multiscale=True).to(device)),
        ("UNet2D", lambda: PeriodicUNet2DResidual(in_ch=2, base_ch=52).to(device)),
        ("FNO2D", lambda: FNO2DResidual(in_ch=2, width=44, modes=6, n_layers=4).to(device)),
    ]
    warm_end = int(0.35 * steps_pde)
    search_end = int(0.60 * steps_pde)
    models_b: Dict[str, Any] = {}
    for mname, ctor in specs_b:
        runs_s = []
        is_mp = mname.startswith("MetaPhase")
        for s in seeds:
            set_seed(s)
            m = ctor()
            opt = build_optimizer(m, base_lr=2.5e-3, arch_lr=4e-2 if is_mp else 0.0)
            bsl = None
            for st in range(steps_pde):
                idx = torch.randint(0, len(x_tr), (bs,), device=device)
                m.train(); opt.zero_grad(set_to_none=True)
                if is_mp and st < warm_end:
                    loss = F.mse_loss(m(x_tr[idx], forced_op=OPS5_PDE[st % len(OPS5_PDE)]), y_tr[idx]) / null_mse
                elif is_mp and st < search_end:
                    tau = 1.5 - 1.25 * ((st - warm_end) / max(search_end - warm_end - 1, 1))
                    probs_l = [F.softmax(l.op_bank.logits / tau, dim=0) for l in m.layers]
                    samp = [int(torch.multinomial(p.detach(), 1).item()) for p in probs_l]
                    f_ops = [m.layers[li].op_bank.OP_NAMES[samp[li]] for li in range(len(m.layers))]
                    dim_l = F.mse_loss(m(x_tr[idx], forced_ops=f_ops), y_tr[idx]) / null_mse
                    c_val = float(sum(float(m.layers[li].op_bank.op_costs(hw * hw, device)[samp[li]]) for li in range(len(m.layers))) / len(m.layers))
                    fe = float(dim_l.item()) + 0.03 * c_val
                    bsl = fe if bsl is None else 0.9 * bsl + 0.1 * fe
                    logp = sum(torch.log(probs_l[li][samp[li]].clamp(min=1e-8)) for li in range(len(m.layers)))
                    loss = dim_l + (fe - bsl) * logp
                elif is_mp and st == search_end:
                    m.compile_full()
                    opt = build_optimizer(m, base_lr=2.0e-3, arch_lr=0.0)
                    loss = F.mse_loss(m(x_tr[idx]), y_tr[idx]) / null_mse
                else:
                    loss = F.mse_loss(m(x_tr[idx]), y_tr[idx]) / null_mse
                loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            m.eval()
            id_m = rollout_mses(m, traj_va_id)
            ood1_m = rollout_mses(m, traj_va_ood1)
            ood2_m = rollout_mses(m, traj_va_ood2)
            hw_p = measure_latency_and_energy(lambda: _call_nograd(m, xb_prof), device, n_warmup=3 if smoke else 6, n_timing=10 if smoke else 25, burst_s=0.3 if smoke else 1.5)
            runs_s.append({
                "seed": s,
                "params": count_parameters(m),
                "compiled_ops": [l["op_winner"] for l in m.export_architecture()["layers"]] if is_mp else None,
                "id_rollout": id_m,
                "ood1_rollout": ood1_m,
                "ood2_rollout": ood2_m,
                "hw_profile": hw_p,
            })
        models_b[mname] = {
            "params": runs_s[0]["params"],
            "compiled_ops": [r["compiled_ops"] for r in runs_s] if is_mp else None,
            "id_mse_10_mean": float(np.mean([r["id_rollout"]["mse_10"] for r in runs_s])),
            "id_mse_20_mean": float(np.mean([r["id_rollout"].get("mse_20", r["id_rollout"]["mse_10"]) for r in runs_s])),
            "ood1_mse_20_mean": float(np.mean([r["ood1_rollout"].get("mse_20", r["ood1_rollout"]["mse_10"]) for r in runs_s])),
            "ood2_mse_20_mean": float(np.mean([r["ood2_rollout"].get("mse_20", r["ood2_rollout"]["mse_10"]) for r in runs_s])),
            "lat_ms_mean": float(np.mean([r["hw_profile"]["lat_ms"] for r in runs_s])),
            "energy_tot_mj_mean": float(np.mean([r["hw_profile"]["energy_tot_mj"] for r in runs_s])),
            "seed_runs": runs_s,
        }
        print(
            f"  [E11 {mname:24s}] lat={models_b[mname]['lat_ms_mean']:5.2f}ms | E={models_b[mname]['energy_tot_mj_mean']:6.1f}mJ "
            f"| ID_10={models_b[mname]['id_mse_10_mean']:.2e} | ID_20={models_b[mname]['id_mse_20_mean']:.2e} | ops={models_b[mname]['compiled_ops']}"
        )

    ctrl_fp = os.path.join(out_dir, "e11_control.json")
    ctrl_res = json.load(open(ctrl_fp, "r", encoding="utf-8")) if os.path.exists(ctrl_fp) else {}
    return {"hw": hw, "pure_5op": pure_pde, "models": models_b, "mqar_selectivity_control": ctrl_res, "wall_time_s": time.perf_counter() - t0}


def _call_nograd(mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return mod(x)


# ==============================================================================
# E12: Independent Fresh-Seed Replication [777, 888, 999]
# ==============================================================================


def run_e12_fresh_r22(device: torch.device, smoke: bool = False) -> Dict[str, Any]:
    """Fresh unseen seeds [777, 888, 999] testing frozen R2-2 predictor at d=64, N=192."""
    print("\n=== E12 Part A: Fresh-Seed Replication of Frozen R2-2 (d=64, N=192) ===")
    t0 = time.perf_counter()
    seeds = [777] if smoke else [777, 888, 999]
    rhos = [0.25, 0.50, 0.75, 1.00]
    lams = [0.00, 0.25, 0.60, 1.20]
    steps = 30 if smoke else 1200
    n_tr = 512 if smoke else 4096
    n_va = 128 if smoke else 512
    x_tr, y_tr, yt_tr = generate_sequence_hybrid_v2(n_tr, seed=1077 + 192, seq_len=192)
    x_va, y_va, yt_va = generate_sequence_hybrid_v2(n_va, seed=1088 + 192, seq_len=192)
    x_tr, y_tr, yt_tr = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
    x_va, y_va, yt_va = x_va.to(device), y_va.to(device), yt_va.to(device)

    gt_losses: Dict[str, Dict[str, float]] = {str(r): {} for r in rhos}
    for op in OPS4:
        per_r = {str(r): [] for r in rhos}
        for s in seeds:
            set_seed(s)
            m = make_model(device, max_len=420, d_model=64, n_heads=4, d_ff=128, fixed_op=op)
            opt = build_optimizer(m, base_lr=3.5e-3, arch_lr=0.0)
            for _ in range(steps):
                idx = torch.randint(0, len(x_tr), (32,), device=device)
                m.train(); opt.zero_grad(set_to_none=True)
                loss = eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], 0.5)
                loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            m.eval()
            with torch.no_grad():
                for r in rhos:
                    per_r[str(r)].append(float(eval_loss_rho(m, x_va, y_va, yt_va, r).item()))
        for r in rhos:
            gt_losses[str(r)][op] = float(np.mean(per_r[str(r)]))

    r2_fp = "results_gpu/science_r2_results.json"
    out_r22: Dict[str, Any] = {"seeds": seeds, "gt_losses_fresh": gt_losses}
    if os.path.exists(r2_fp):
        r2d = json.load(open(r2_fp, "r", encoding="utf-8"))["r2_2_length"]
        fp = r2d["frozen_predictions"]["64"]["192"]
        gt_hw = r2d["ood_evaluation"]["64"]["192"]["gt_hw_costs"]
        pred_fe = np.zeros((4, 4, 4), dtype=np.float64)
        gt_fe = np.zeros((4, 4, 4), dtype=np.float64)
        matches = 0
        for i, r in enumerate(rhos):
            for j, lam in enumerate(lams):
                fp_v = [fp["pred_losses"][str(r)][op] + lam * fp["pred_costs"][op] for op in OPS4]
                fg_v = [gt_losses[str(r)][op] + lam * gt_hw[op] for op in OPS4]
                pred_fe[i, j, :] = fp_v
                gt_fe[i, j, :] = fg_v
                if OPS4[int(np.argmin(fp_v))] == OPS4[int(np.argmin(fg_v))]:
                    matches += 1
        st_f = block_perm_stats((-pred_fe).ravel().tolist(), (-gt_fe).ravel().tolist(), n_cells=16, k_ops=4, n_perm=1000 if smoke else 50000, seed=777)
        out_r22.update({"fresh_matches": matches, "fresh_total": 16, "fresh_acc": matches / 16.0, "alignment_stats": st_f})
        print(f"  [E12 Fresh R2-2 d=64 N=192 seeds={seeds}] Match={matches}/16 ({matches/16.0*100:.1f}%) | cell_r={st_f['mean_within_cell_spearman_r']:.3f} | pooled_r={st_f['pooled_spearman_r']:.3f} | p={st_f['block_perm_p_onesided']:.2e}")
    out_r22["wall_time_s"] = time.perf_counter() - t0
    return out_r22


def run_e12_fresh_nas(device: torch.device, out_dir: str = "results_gpu", smoke: bool = False) -> Dict[str, Any]:
    """Fresh unseen seeds [777, 888, 999] testing E10 NAS ablations."""
    print("\n=== E12 Part B: Fresh-Seed Replication of E10 NAS Ablations ===")
    res = run_e10_search(device, out_dir=out_dir, smoke=smoke, seeds=[777] if smoke else [777, 888, 999])
    # Drop 4L if only quick check? Keep all spaces or verify consistently
    return {"fresh_seeds": [777] if smoke else [777, 888, 999], "e10_fresh_replication": res}


def merge_and_audit(out_dir: str = "results_gpu") -> None:
    keys_map = {
        "e9_cross_task_traj": "r3_e9_traj.json",
        "e10_nas_ablations": "r3_e10_search.json",
        "e11_expanded_bank": "r3_e11_pde.json",
        "e12_fresh_r22": "r3_e12_r22.json",
        "e12_fresh_nas": "r3_e12_nas.json",
    }
    merged: Dict[str, Any] = {}
    for k, fn in keys_map.items():
        fp = os.path.join(out_dir, fn)
        if os.path.exists(fp):
            merged[k] = json.load(open(fp, "r", encoding="utf-8"))

    def _cnt_nan(obj: Any) -> int:
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return 1
        if isinstance(obj, dict):
            return sum(_cnt_nan(v) for v in obj.values())
        if isinstance(obj, list):
            return sum(_cnt_nan(v) for v in obj)
        return 0

    nans = _cnt_nan(merged)
    assert nans == 0, f"Found {nans} NaN/Inf values in R3 results!"
    out_fp = os.path.join(out_dir, "science_r3_results.json")
    save_incremental(merged, out_fp)
    print(f"Merged {list(merged.keys())} -> {out_fp} (NaN/Inf count: {nans})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["all", "e9_traj", "e10_cache", "e10_search", "e11_control", "e11_pde", "e12_fresh_r22", "e12_fresh_nas", "merge"],
    )
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    out_dir = "results_gpu/smoke_r3" if args.smoke_test else "results_gpu"
    os.makedirs(out_dir, exist_ok=True)
    print(f"Running R3 Suite mode={args.mode} smoke={args.smoke_test} on device={device}")

    if args.mode == "merge":
        merge_and_audit(out_dir)
        return

    dispatch = {
        "e9_traj": (lambda: run_e9_traj(device, smoke=args.smoke_test), "r3_e9_traj.json"),
        "e10_cache": (lambda: run_e10_cache(device, out_dir=out_dir, smoke=args.smoke_test), "e10_cache.json"),
        "e10_search": (lambda: run_e10_search(device, out_dir=out_dir, smoke=args.smoke_test), "r3_e10_search.json"),
        "e11_control": (lambda: run_e11_control_mqar(device, smoke=args.smoke_test), "e11_control.json"),
        "e11_pde": (lambda: run_e11_pde(device, out_dir=out_dir, smoke=args.smoke_test), "r3_e11_pde.json"),
        "e12_fresh_r22": (lambda: run_e12_fresh_r22(device, smoke=args.smoke_test), "r3_e12_r22.json"),
        "e12_fresh_nas": (lambda: run_e12_fresh_nas(device, out_dir=out_dir, smoke=args.smoke_test), "r3_e12_nas.json"),
    }

    if args.mode != "all":
        fn, default_fn = dispatch[args.mode]
        res = fn()
        out_fp = args.out or os.path.join(out_dir, default_fn)
        save_incremental(res, out_fp)
        print(f"Saved {out_fp}")
        return

    for k in ("e9_traj", "e10_cache", "e10_search", "e11_control", "e11_pde", "e12_fresh_r22", "e12_fresh_nas"):
        fn, default_fn = dispatch[k]
        res = fn()
        save_incremental(res, os.path.join(out_dir, default_fn))
    merge_and_audit(out_dir)


if __name__ == "__main__":
    main()
