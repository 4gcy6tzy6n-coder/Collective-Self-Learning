"""Round-2 Revision GPU Suite (R2-2 through R2-6) for MetaPhase.

Pre-registered, zero-circularity experiments:
  r2_2_length     : Joint loss L(rho, N, d) + cost C(N, d, H) frozen at N={48,96} -> OOD N={192,384}
  r2_3_theory_nas : Original FairNAS vs Theory-Guided FairNAS across 4^2, 4^3, 4^4 spaces (budget/J saved)
  r2_4_cross_task : Zero-shot frozen predictions on 3 independent task families (waves, graph hops, Python code)
  r2_5_pde_pareto : 2D Gray-Scott long-horizon (10/20/40 steps), OOD (f,k), & Pareto vs FNO2D/UNet2D/DeepONet
  r2_6_noneq      : Multi-scale T-sweep, multi-rate lambda hysteresis annealing, & cross-hardware energy profiles
  merge           : Combine mode JSONs into results_gpu/science_r2_results.json with 0-NaN audit

Pass `--smoke-test` for fast local CPU/MPS verification of every pipeline before cloud GPU launch.
"""

from __future__ import annotations

import argparse
import copy
import glob
import itertools
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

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
    PeriodicConvNeXt2DMatched,
    PeriodicUNet2DResidual,
    adapt_metaphase_grid,
    generate_2d_pde_res,
)
from metaphase.trainer import build_optimizer, dimensionless_loss, focal_anti_hijack_ce, measure_latency_ms


# ==============================================================================
# Shared NVML Hardware Power / Energy Helper
# ==============================================================================


def read_gpu_power_w() -> Optional[float]:
    if not torch.cuda.is_available():
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0]
        return float(out)
    except Exception:
        return None


def measure_latency_and_energy(
    step_fn,
    device: torch.device,
    n_warmup: int = 8,
    n_timing: int = 30,
    burst_s: float = 1.8,
    idle_w: float = 27.4,
) -> Dict[str, float]:
    for _ in range(n_warmup):
        step_fn()
    sync_cuda(device)

    if device.type == "cuda":
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(n_timing):
            step_fn()
        ev1.record()
        sync_cuda(device)
        lat_ms = float(ev0.elapsed_time(ev1)) / n_timing
    else:
        t0 = time.perf_counter()
        for _ in range(n_timing):
            step_fn()
        if device.type == "mps":
            torch.mps.synchronize()
        lat_ms = 1000.0 * (time.perf_counter() - t0) / n_timing

    p_mean = p_dyn = e_tot_mj = e_dyn_mj = 0.0
    n_samples = 0
    if device.type == "cuda":
        samples: List[float] = []
        stop_evt = threading.Event()

        def _poll() -> None:
            while not stop_evt.is_set():
                pw = read_gpu_power_w()
                if pw is not None:
                    samples.append(pw)
                time.sleep(0.025)

        th = threading.Thread(target=_poll, daemon=True)
        th.start()
        t_b = time.perf_counter()
        while time.perf_counter() - t_b < burst_s:
            step_fn()
        sync_cuda(device)
        stop_evt.set()
        th.join(timeout=1.0)
        n_samples = len(samples)
        p_mean = float(np.mean(samples)) if samples else idle_w
        p_dyn = max(p_mean - idle_w, 0.0)
        e_tot_mj = p_mean * lat_ms
        e_dyn_mj = p_dyn * lat_ms

    return {
        "lat_ms": float(lat_ms),
        "power_tot_w": float(p_mean),
        "power_dyn_w": float(p_dyn),
        "energy_tot_mj": float(e_tot_mj),
        "energy_dyn_mj": float(e_dyn_mj),
        "n_power_samples": n_samples,
    }


def reinforce_update(
    model: MetaPhaseNet,
    opt: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    yt: torch.Tensor,
    rho: float,
    lam: float,
    costs: Dict[str, float],
    T_ent: float,
    baseline: float,
    seq_len: int,
    step_idx: int,
) -> float:
    """Single discrete uniform-sample / REINFORCE step restricting logits to OPS4."""
    idx_op = step_idx % 4
    probs_layer = [F.softmax(l.op_bank.logits[:4], dim=0) for l in model.layers]
    sampled = [int(torch.multinomial(p.detach(), 1).item()) for p in probs_layer]
    op_names_sampled = [OPS4[k] for k in sampled]

    model.train()
    opt.zero_grad(set_to_none=True)
    logits_out = model(x, forced_ops=op_names_sampled)
    ce = F.cross_entropy(logits_out.reshape(-1, 64), y.reshape(-1), reduction="none").reshape(y.shape)
    m1 = yt == 1
    m2 = yt == 2
    l1 = ce[m1].mean() if m1.any() else ce.new_zeros(())
    l2 = ce[m2].mean() if m2.any() else ce.new_zeros(())
    loss_task = (1.0 - rho) * l1 + rho * l2

    cost_val = sum(costs[OPS4[k]] for k in sampled) / len(model.layers)
    fe_val = float(loss_task.item()) + lam * cost_val
    adv = fe_val - baseline
    logp = sum(torch.log(probs_layer[li][sampled[li]].clamp(min=1e-8)) for li in range(len(model.layers)))
    ent = sum(-(p * torch.log(p.clamp(min=1e-8))).sum() for p in probs_layer)
    loss_arch = adv * logp - T_ent * ent
    (loss_task + loss_arch).backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return 0.9 * baseline + 0.1 * fe_val


# ==============================================================================
# R2-2: Joint Scaling Law L(rho, N, d) & Cost C(N, d, H) -> Unseen N={192, 384}
# ==============================================================================


def _r2_2_steps_for_len(seq_len: int, smoke: bool) -> int:
    if smoke:
        return {48: 16, 96: 24, 192: 30, 384: 36}[seq_len]
    return {48: 400, 96: 640, 192: 1200, 384: 1400}[seq_len]


def train_r2_2_shard(device: torch.device, d_model: int, seq_len: int, smoke: bool = False) -> Dict[str, Any]:
    """Pure multi-seed pure-phase loss calibration for one (d_model, seq_len) shard (no NVML calls)."""
    t0 = time.perf_counter()
    seeds = [42] if smoke else [42, 101, 202]
    rhos = [0.25, 0.50, 0.75, 1.00]
    steps = _r2_2_steps_for_len(seq_len, smoke)
    n_tr = 512 if smoke else 4096
    n_va = 128 if smoke else 512
    bs = 32 if seq_len >= 192 else 64
    x_tr, y_tr, yt_tr = generate_sequence_hybrid_v2(n_tr, seed=1077 + seq_len, seq_len=seq_len)
    x_va, y_va, yt_va = generate_sequence_hybrid_v2(n_va, seed=1088 + seq_len, seq_len=seq_len)
    x_tr, y_tr, yt_tr = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
    x_va, y_va, yt_va = x_va.to(device), y_va.to(device), yt_va.to(device)

    losses: Dict[str, Dict[str, float]] = {str(r): {} for r in rhos}
    for op in OPS4:
        per_rho = {str(r): [] for r in rhos}
        for s in seeds:
            set_seed(s)
            m = make_model(device, max_len=max(seq_len + 16, 420), d_model=d_model, n_heads=max(4, d_model // 32), d_ff=2 * d_model, fixed_op=op)
            opt = build_optimizer(m, base_lr=3.5e-3, arch_lr=0.0)
            for _ in range(steps):
                idx = torch.randint(0, len(x_tr), (bs,), device=device)
                m.train()
                opt.zero_grad(set_to_none=True)
                loss = eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], 0.5)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            m.eval()
            with torch.no_grad():
                for r in rhos:
                    per_rho[str(r)].append(float(eval_loss_rho(m, x_va, y_va, yt_va, r).item()))
        for r in rhos:
            losses[str(r)][op] = float(np.mean(per_rho[str(r)]))
    dt = time.perf_counter() - t0
    print(f"  [R2-2 Shard Done] d={d_model:3d} N={seq_len:3d} H={steps:4d} | loss(rho=1.0,attn)={losses['1.0']['global_attn']:.4f} | time={dt:.1f}s")
    return {"d_model": d_model, "seq_len": seq_len, "steps": steps, "losses": losses, "wall_time_s": dt}


def eval_r2_2_from_shards(device: torch.device, out_dir: str = "results_gpu", smoke: bool = False) -> Dict[str, Any]:
    """Measure clean GPU hardware energy on shared N=48 scale and evaluate pre-registered OOD length scaling."""
    print("\n=== R2-2: Pre-Registered Joint Length-Capacity Scaling Extrapolation ===")
    t0 = time.perf_counter()
    cal_lens = [48, 96]
    test_lens = [192] if smoke else [192, 384]
    all_lens = cal_lens + test_lens
    rhos = [0.25, 0.50, 0.75, 1.00]
    lams = [0.00, 0.25, 0.60, 1.20]
    widths = [64, 128]

    # Measure hardware runtime/energy on an otherwise idle GPU for consistent unit scaling across all N
    raw_hw: Dict[int, Dict[int, Dict[str, float]]] = {d_m: {} for d_m in widths}
    for d_m in widths:
        for seq_len in all_lens:
            bs = 32 if seq_len >= 192 else 64
            xb = torch.randint(0, 64, (bs, seq_len), device=device)
            yb = torch.randint(0, 64, (bs, seq_len), device=device)
            raw_hw[d_m][seq_len] = {}
            for op in OPS4:
                m_prof = make_model(device, max_len=max(seq_len + 16, 420), d_model=d_m, n_heads=max(4, d_m // 32), d_ff=2 * d_m, fixed_op=op)
                opt_p = build_optimizer(m_prof, base_lr=3e-3, arch_lr=0.0)

                def _step() -> None:
                    opt_p.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(m_prof(xb).reshape(-1, 64), yb.reshape(-1))
                    loss.backward()
                    opt_p.step()

                hw_stat = measure_latency_and_energy(_step, device, n_warmup=3 if smoke else 6, n_timing=8 if smoke else 18, burst_s=0.3 if smoke else 1.5)
                raw_hw[d_m][seq_len][op] = float(hw_stat["energy_tot_mj"] if (device.type == "cuda" and hw_stat["energy_tot_mj"] > 0) else hw_stat["lat_ms"])

    norm_hw: Dict[int, Dict[int, Dict[str, float]]] = {}
    for d_m in widths:
        ref48_max = max(raw_hw[d_m][48].values())
        norm_hw[d_m] = {
            seq_len: {op: float(0.85 * raw_hw[d_m][seq_len][op] / max(ref48_max, 1e-8)) for op in OPS4}
            for seq_len in all_lens
        }

    cal_data: Dict[str, Any] = {}
    all_losses: Dict[int, Dict[int, Dict[str, Dict[str, float]]]] = {d_m: {} for d_m in widths}
    for d_m in widths:
        cal_data[str(d_m)] = {}
        for seq_len in all_lens:
            shard_fp = os.path.join(out_dir, f"r2_2_shard_d{d_m}_N{seq_len}.json")
            if os.path.exists(shard_fp):
                sd = json.load(open(shard_fp, "r", encoding="utf-8"))
            else:
                sd = train_r2_2_shard(device, d_m, seq_len, smoke=smoke)
                save_incremental(sd, shard_fp)
            all_losses[d_m][seq_len] = sd["losses"]
            if seq_len in cal_lens:
                cal_data[str(d_m)][str(seq_len)] = {"losses": sd["losses"], "hw_costs": norm_hw[d_m][seq_len], "steps": sd["steps"]}

    frozen_predictions: Dict[str, Any] = {}
    eval_results: Dict[str, Any] = {}
    for d_m in widths:
        frozen_predictions[str(d_m)] = {}
        eval_results[str(d_m)] = {}
        l48 = all_losses[d_m][48]
        l96 = all_losses[d_m][96]
        c48 = norm_hw[d_m][48]
        c96 = norm_hw[d_m][96]
        for N_test in test_lens:
            ratio_N = N_test / 96.0
            pred_losses: Dict[str, Dict[str, float]] = {str(r): {} for r in rhos}
            pred_costs: Dict[str, float] = {}
            for op in OPS4:
                slope_c = math.log(max(c96[op], 1e-4) / max(c48[op], 1e-4)) / math.log(2.0)
                slope_c = max(0.0, min(slope_c, 2.2))
                pred_costs[op] = float(c96[op] * (ratio_N ** slope_c))
                for r in rhos:
                    v48 = max(l48[str(r)][op], 1e-3)
                    v96 = max(l96[str(r)][op], 1e-3)
                    alpha = 0.5 * (math.log(v96 / v48) / math.log(2.0))
                    alpha = max(-0.8, min(alpha, 0.5))
                    pred_losses[str(r)][op] = float(max(1e-3, v96 * (ratio_N ** alpha)))

            gt_losses = all_losses[d_m][N_test]
            gt_hw_costs = norm_hw[d_m][N_test]
            pred_fe = np.zeros((len(rhos), len(lams), 4), dtype=np.float64)
            pred_fe_iso = np.zeros((len(rhos), len(lams), 4), dtype=np.float64)
            gt_fe = np.zeros((len(rhos), len(lams), 4), dtype=np.float64)
            pred_grid, pred_iso_grid, gt_grid = [], [], []
            matches = matches_iso = 0
            for i, r in enumerate(rhos):
                row_p, row_pi, row_g = [], [], []
                for j, lam in enumerate(lams):
                    fp_vec = [pred_losses[str(r)][op] + lam * pred_costs[op] for op in OPS4]
                    fpi_vec = [pred_losses[str(r)][op] + lam * gt_hw_costs[op] for op in OPS4]
                    fg_vec = [gt_losses[str(r)][op] + lam * gt_hw_costs[op] for op in OPS4]
                    pred_fe[i, j, :] = fp_vec
                    pred_fe_iso[i, j, :] = fpi_vec
                    gt_fe[i, j, :] = fg_vec
                    wp = OPS4[int(np.argmin(fp_vec))]
                    wpi = OPS4[int(np.argmin(fpi_vec))]
                    wg = OPS4[int(np.argmin(fg_vec))]
                    row_p.append(wp); row_pi.append(wpi); row_g.append(wg)
                    if wp == wg:
                        matches += 1
                    if wpi == wg:
                        matches_iso += 1
                pred_grid.append(row_p); pred_iso_grid.append(row_pi); gt_grid.append(row_g)

            frozen_predictions[str(d_m)][str(N_test)] = {
                "pred_losses": pred_losses,
                "pred_costs": pred_costs,
                "pred_grid": pred_grid,
            }
            stats_n = block_perm_stats(
                (-pred_fe).ravel().tolist(),
                (-gt_fe).ravel().tolist(),
                n_cells=len(rhos) * len(lams),
                k_ops=4,
                n_perm=1000 if smoke else 50000,
                seed=77 + N_test + d_m,
            )
            eval_results[str(d_m)][str(N_test)] = {
                "steps_eq": _r2_2_steps_for_len(N_test, smoke),
                "gt_losses": gt_losses,
                "gt_hw_costs": gt_hw_costs,
                "gt_grid": gt_grid,
                "pred_vs_gt_matches": matches,
                "pred_iso_cost_matches": matches_iso,
                "pred_vs_gt_total": len(rhos) * len(lams),
                "pred_vs_gt_acc": matches / float(len(rhos) * len(lams)),
                "pred_iso_cost_acc": matches_iso / float(len(rhos) * len(lams)),
                "alignment_stats": stats_n,
            }
            print(
                f"  [R2-2 d={d_m:3d} N={N_test:3d} H={_r2_2_steps_for_len(N_test, smoke)}] OOD Match={matches}/16 "
                f"({matches/16.0*100:.1f}%, iso_cost={matches_iso}/16) | cell_r={stats_n['mean_within_cell_spearman_r']:.3f} "
                f"| pooled_r={stats_n['pooled_spearman_r']:.3f} | p={stats_n['block_perm_p_onesided']:.2e}"
            )

    return {
        "calibration_n48_n96": cal_data,
        "frozen_predictions": frozen_predictions,
        "ood_evaluation": eval_results,
        "wall_time_s": time.perf_counter() - t0,
    }


def run_r2_2_length(device: torch.device, smoke: bool = False) -> Dict[str, Any]:
    out_dir = "results_gpu/smoke_r2" if smoke else "results_gpu"
    widths = [64, 128]
    all_lens = [48, 96, 192] if smoke else [48, 96, 192, 384]
    for d_m in widths:
        for seq_len in all_lens:
            sd = train_r2_2_shard(device, d_m, seq_len, smoke=smoke)
            save_incremental(sd, os.path.join(out_dir, f"r2_2_shard_d{d_m}_N{seq_len}.json"))
    return eval_r2_2_from_shards(device, out_dir=out_dir, smoke=smoke)


# ==============================================================================
# R2-3: Theory-Guided FairNAS vs Original FairNAS (4^2, 4^3, 4^4 Spaces)
# ==============================================================================


def run_r2_3_theory_nas(device: torch.device, smoke: bool = False) -> Dict[str, Any]:
    print("\n=== R2-3: Theory-Guided FairNAS vs Original FairNAS Across Multi-Layer Spaces ===")
    t0 = time.perf_counter()
    seeds = [42] if smoke else [42, 101, 202]
    x_tr, y_tr, yt_tr = generate_sequence_hybrid_v2(512 if smoke else 6000, seed=3077, seq_len=48)
    x_va, y_va, yt_va = generate_sequence_hybrid_v2(128 if smoke else 512, seed=3088, seq_len=48)
    x_tr, y_tr, yt_tr = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
    x_va, y_va, yt_va = x_va.to(device), y_va.to(device), yt_va.to(device)
    costs48 = BASE_COSTS4

    # Theorem 2 Boundary-Anchor Calibration (2-layer equilibrated pure phases at rho=0.0 and rho=1.0)
    t_cal0 = time.perf_counter()
    anchor_losses: Dict[str, Dict[str, float]] = {"0.0": {}, "1.0": {}}
    anchor_steps = 25 if smoke else 360
    for op in OPS4:
        set_seed(42)
        m2 = make_model(device, max_len=64, n_layers=2, fixed_op=op)
        o2 = build_optimizer(m2, base_lr=4e-3, arch_lr=0.0)
        for _ in range(anchor_steps):
            idx = torch.randint(0, len(x_tr), (64 if smoke else 128,), device=device)
            m2.train(); o2.zero_grad(set_to_none=True)
            loss = eval_loss_rho(m2, x_tr[idx], y_tr[idx], yt_tr[idx], 0.5)
            loss.backward(); nn.utils.clip_grad_norm_(m2.parameters(), 1.0); o2.step()
        m2.eval()
        with torch.no_grad():
            anchor_losses["0.0"][op] = float(eval_loss_rho(m2, x_va, y_va, yt_va, 0.0).item())
            anchor_losses["1.0"][op] = float(eval_loss_rho(m2, x_va, y_va, yt_va, 1.0).item())
    cal_time_s = time.perf_counter() - t_cal0

    configs = [
        ("2L_space16", 2, 0.75, 0.60),
        ("3L_space64", 3, 0.75, 0.60),
        ("4L_space256", 4, 0.75, 0.60),
    ]
    out: Dict[str, Any] = {
        "law2_boundary_anchor_losses": anchor_losses,
        "boundary_calibration_time_s": float(cal_time_s),
        "spaces": {},
    }

    for tag, n_layers, rho, lam in configs:
        # Pareto boundary candidate set A_Law2 = {local boundary winner, non-local memory boundary winner}
        w_loc = min(OPS4, key=lambda op: anchor_losses["0.0"][op] + lam * costs48[op])
        w_mem = min(OPS4, key=lambda op: anchor_losses["1.0"][op] + lam * costs48[op])
        active_ops = list(dict.fromkeys([w_loc, w_mem]))
        if len(active_ops) < 2:
            ranked_joint = sorted(
                OPS4,
                key=lambda op: anchor_losses["0.0"][op] + anchor_losses["1.0"][op] + 2.0 * lam * costs48[op],
            )
            for op in ranked_joint:
                if op not in active_ops:
                    active_ops.append(op)
                    if len(active_ops) == 2:
                        break

        all_combos = [tuple(p) for p in itertools.product(OPS4, repeat=n_layers)]
        if n_layers == 4 and smoke:
            eval_combos = all_combos[:8]
        else:
            eval_combos = list(itertools.product(active_ops, repeat=n_layers)) if n_layers == 4 else all_combos

        exact_fe_map: Dict[str, float] = {}

        def eval_standalone(comb: Tuple[str, ...]) -> float:
            key = "-".join(comb)
            if key in exact_fe_map:
                return exact_fe_map[key]
            set_seed(42)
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
            exact_fe_map[key] = float(vl + lam * sum(costs48[o] for o in comb) / n_layers)
            return exact_fe_map[key]

        for comb in eval_combos:
            eval_standalone(comb)

        raw_methods: Dict[str, Dict[str, Any]] = {}
        runs_spec = [
            ("FairNAS_Full", OPS4, 48 if smoke else 960),
            ("SPOS_Full", OPS4, 48 if smoke else 960),
            ("TheoryFairNAS_50pct", active_ops, 24 if smoke else 480),
            ("TheoryFairNAS_25pct", active_ops, 16 if smoke else 240),
        ]
        for mname, cand_ops, n_steps in runs_spec:
            fes_found, wall_times, energy_js, picked_arches = [], [], [], []
            k_cand = len(cand_ops)
            for s in seeds:
                set_seed(s)
                pwr_samples: List[float] = []
                stop_evt = threading.Event()
                th: Optional[threading.Thread] = None
                if device.type == "cuda":
                    def _poll_search() -> None:
                        while not stop_evt.is_set():
                            pw = read_gpu_power_w()
                            if pw is not None:
                                pwr_samples.append(pw)
                            time.sleep(0.05)
                    th = threading.Thread(target=_poll_search, daemon=True)
                    th.start()

                sync_cuda(device)
                t_m0 = time.perf_counter()
                m = MetaPhaseNet(vocab_size=64, out_dim=64, d_model=64, n_heads=4, n_layers=n_layers, d_ff=128, max_len=64, causal=True, n_bins=0, chunk_size=16).to(device)
                opt = build_optimizer(m, base_lr=4e-3, arch_lr=0.0)
                rng_py = random.Random(s)
                perms: List[List[str]] = []
                for st in range(n_steps):
                    if "SPOS" in mname:
                        chosen = [rng_py.choice(cand_ops) for _ in range(n_layers)]
                    else:
                        if st % k_cand == 0:
                            perms = [rng_py.sample(cand_ops, k_cand) for _ in range(n_layers)]
                        chosen = [perms[li][st % k_cand] for li in range(n_layers)]
                    idx = torch.randint(0, len(x_tr), (64 if smoke else 128,), device=device)
                    m.train(); opt.zero_grad(set_to_none=True)
                    logits_out = m(x_tr[idx], forced_ops=chosen)
                    ce = F.cross_entropy(logits_out.reshape(-1, 64), y_tr[idx].reshape(-1), reduction="none").reshape(y_tr[idx].shape)
                    l1 = ce[yt_tr[idx] == 1].mean()
                    l2 = ce[yt_tr[idx] == 2].mean()
                    loss = (1.0 - rho) * l1 + rho * l2
                    loss.backward(); opt.step()

                pool = list(itertools.product(cand_ops, repeat=n_layers))
                best_cand, best_cand_fe = None, 1e9
                m.eval()
                with torch.no_grad():
                    for comb in pool:
                        lo = m(x_va, forced_ops=list(comb))
                        ce = F.cross_entropy(lo.reshape(-1, 64), y_va.reshape(-1), reduction="none").reshape(y_va.shape)
                        vl = float(((1.0 - rho) * ce[yt_va == 1].mean() + rho * ce[yt_va == 2].mean()).item())
                        fe_c = vl + lam * sum(costs48[o] for o in comb) / n_layers
                        if fe_c < best_cand_fe:
                            best_cand_fe, best_cand = fe_c, comb
                sync_cuda(device)
                wt = time.perf_counter() - t_m0
                if th is not None:
                    stop_evt.set()
                    th.join(timeout=1.0)
                mean_pw = float(np.mean(pwr_samples)) if pwr_samples else 0.0
                energy_js.append(float(mean_pw * wt))
                wall_times.append(wt)
                true_fe = eval_standalone(best_cand)
                fes_found.append(true_fe)
                picked_arches.append("-".join(best_cand))
            raw_methods[mname] = {
                "steps": n_steps,
                "active_ops": list(cand_ops),
                "picked_arches": picked_arches,
                "fes_found": fes_found,
                "wall_times": wall_times,
                "energy_js": energy_js,
            }

        best_arch = min(exact_fe_map, key=exact_fe_map.get)
        best_fe = exact_fe_map[best_arch]
        top5 = sorted(exact_fe_map.items(), key=lambda kv: kv[1])[:5]
        methods_out: Dict[str, Any] = {}
        for mname, rec in raw_methods.items():
            regrets = [max(0.0, fe_val - best_fe) for fe_val in rec["fes_found"]]
            methods_out[mname] = {
                "steps": rec["steps"],
                "active_ops": rec["active_ops"],
                "picked_arches": rec["picked_arches"],
                "mean_true_fe": float(np.mean(rec["fes_found"])),
                "mean_regret": float(np.mean(regrets)),
                "mean_wall_time_s": float(np.mean(rec["wall_times"])),
                "mean_search_energy_j": float(np.mean(rec["energy_js"])),
            }
            print(
                f"  [R2-3 {tag:11s} {mname:20s}] steps={rec['steps']:3d} | true_fe={methods_out[mname]['mean_true_fe']:.4f} "
                f"| regret={methods_out[mname]['mean_regret']:.4f} | time={methods_out[mname]['mean_wall_time_s']:.2f}s "
                f"| energy={methods_out[mname]['mean_search_energy_j']:.1f}J"
            )
        out["spaces"][tag] = {
            "law2_pareto_ops": active_ops,
            "best_arch": best_arch,
            "best_fe": best_fe,
            "exact_fe_top5": [[k, float(v)] for k, v in top5],
            "n_standalone_eval": len(exact_fe_map),
            "methods": methods_out,
        }

    out["wall_time_s"] = time.perf_counter() - t0
    return out


# ==============================================================================
# R2-4: Independent Cross-Task Zero-Shot Structure Prediction (3 Task Families)
# ==============================================================================


def run_r2_4_cross_task(device: torch.device, smoke: bool = False) -> Dict[str, Any]:
    print("\n=== R2-4: Zero-Shot Cross-Task Structural Prediction (3 Independent Families) ===")
    t0 = time.perf_counter()
    # Family 1: Multi-frequency Wave Oscillator regression across coupling range tau_horizon in {local_k3, long_resonant}
    # Family 2: BA/WS Graph Shortest-Path Distance classification (1-hop vs 3-hop)
    # Family 3: Real Python Byte LM at L=64 and L=512 across lambda in {0.0, 0.8}
    costs = BASE_COSTS4
    tasks_out: Dict[str, Any] = {}
    probe_steps = 12 if smoke else 60
    full_steps = 30 if smoke else 360

    # --- Task Family 1: Coupled Wave Oscillators (continuous MSE) ---
    wave_res: Dict[str, Any] = {}
    for wmode in ("local_damped", "long_harmonic"):
        rng = np.random.default_rng(701 if wmode == "local_damped" else 702)
        n_s = 128 if smoke else 1024
        T_len = 64
        t_grid = np.linspace(0, 6.28, T_len)[None, :]
        phase = rng.uniform(0, 6.28, (n_s, 1))
        freq = rng.uniform(1.0, 4.0, (n_s, 1))
        sig = np.sin(freq * t_grid + phase)
        if wmode == "local_damped":
            tgt = np.roll(sig, 1, axis=1) * 0.6 + np.roll(sig, 2, axis=1) * 0.4
        else:
            # Long-range non-local phase correlation between initial window (t=0..7) and final steps
            amp_mod = np.mean(sig[:, :6], axis=1, keepdims=True)
            tgt = sig * 0.3 + amp_mod * np.cos(2.0 * t_grid)
        xb = torch.tensor(sig[:, :, None], dtype=torch.float32, device=device)
        yb = torch.tensor(tgt[:, :, None], dtype=torch.float32, device=device)
        null_w = float(((xb - yb) ** 2).mean().item())

        probe_fe, gt_fe = {}, {}
        for op in OPS4:
            set_seed(42)
            mw = MetaPhaseNet(in_dim=1, out_dim=1, d_model=48, n_heads=4, n_layers=2, d_ff=96, max_len=80, causal=True, n_bins=0, chunk_size=16, fixed_op=op).to(device)
            ow = build_optimizer(mw, base_lr=3e-3, arch_lr=0.0)
            for st in range(full_steps):
                idx = torch.randint(0, n_s // 2, (32,), device=device)
                mw.train(); ow.zero_grad(set_to_none=True)
                loss = F.mse_loss(mw(xb[idx]), yb[idx]) / max(null_w, 1e-6)
                loss.backward(); ow.step()
                if st == probe_steps - 1:
                    mw.eval()
                    with torch.no_grad():
                        probe_fe[op] = float((F.mse_loss(mw(xb[n_s // 2 :]), yb[n_s // 2 :]) / max(null_w, 1e-6)).item()) + 0.1 * costs[op]
            mw.eval()
            with torch.no_grad():
                gt_fe[op] = float((F.mse_loss(mw(xb[n_s // 2 :]), yb[n_s // 2 :]) / max(null_w, 1e-6)).item()) + 0.1 * costs[op]
        pred_op = min(probe_fe, key=probe_fe.get)
        gt_op = min(gt_fe, key=gt_fe.get)
        wave_res[wmode] = {"probe_pred": pred_op, "gt_winner": gt_op, "match": int(pred_op == gt_op), "probe_fe": probe_fe, "gt_fe": gt_fe}
        print(f"  [R2-4 Wave {wmode:13s}] Pred={pred_op:15s} | GT={gt_op:15s} | Match={pred_op==gt_op}")
    tasks_out["wave_oscillator"] = wave_res

    # --- Task Family 2: Real Python Code Byte LM (L=64 vs L=512 across lambda={0.0, 0.8}) ---
    code_res: Dict[str, Any] = {}
    for L_seq, lam_c in [(64, 0.0), (64, 0.8), (128 if smoke else 512, 0.8)]:
        key_c = f"L{L_seq}_lam{lam_c}"
        c_L = op_costs_for_len(L_seq)
        tr_b_all, va_b_all, vsz, _ = load_large_real_text_corpus(seq_len=L_seq)
        tr_b = tr_b_all[: (32 if smoke else 512)].to(device)
        va_b = va_b_all[: (16 if smoke else 128)].to(device)
        null_ce = math.log(vsz)
        probe_fe, gt_fe = {}, {}
        for op in OPS4:
            set_seed(42)
            mc = MetaPhaseNet(vocab_size=vsz, out_dim=vsz, d_model=64, n_heads=4, n_layers=2, d_ff=128, max_len=L_seq + 16, causal=True, n_bins=0, chunk_size=16, fixed_op=op).to(device)
            oc = build_optimizer(mc, base_lr=3e-3, arch_lr=0.0)
            for st in range(full_steps):
                idx = torch.randint(0, len(tr_b), (16,), device=device)
                xb, yb = tr_b[idx, :-1], tr_b[idx, 1:]
                mc.train(); oc.zero_grad(set_to_none=True)
                loss = F.cross_entropy(mc(xb).reshape(-1, vsz), yb.reshape(-1))
                loss.backward(); oc.step()
                if st == probe_steps - 1:
                    mc.eval()
                    with torch.no_grad():
                        vl = float(F.cross_entropy(mc(va_b[:16, :-1]).reshape(-1, vsz), va_b[:16, 1:].reshape(-1)).item()) / null_ce
                        probe_fe[op] = vl + lam_c * c_L[op]
            mc.eval()
            with torch.no_grad():
                vl = float(F.cross_entropy(mc(va_b[:16, :-1]).reshape(-1, vsz), va_b[:16, 1:].reshape(-1)).item()) / null_ce
                gt_fe[op] = vl + lam_c * c_L[op]
        pred_op = min(probe_fe, key=probe_fe.get)
        gt_op = min(gt_fe, key=gt_fe.get)
        code_res[key_c] = {"probe_pred": pred_op, "gt_winner": gt_op, "match": int(pred_op == gt_op), "probe_fe": probe_fe, "gt_fe": gt_fe}
        print(f"  [R2-4 Code {key_c:13s}] Pred={pred_op:15s} | GT={gt_op:15s} | Match={pred_op==gt_op}")
    tasks_out["python_code_lm"] = code_res

    # --- Task Family 3: Random-Graph Hop Routing (1-hop local neighbor vs 2-hop pointer chain) ---
    graph_res: Dict[str, Any] = {}
    vsz_g = 32
    null_g = math.log(vsz_g)
    for gmode, lam_g in [("local_1hop", 0.20), ("multihop_2hop", 0.05)]:
        rng_g = np.random.default_rng(801 if gmode == "local_1hop" else 802)
        n_sg = 192 if smoke else 1536
        L_g = 48
        xg_np = rng_g.integers(0, 16, size=(n_sg, L_g), dtype=np.int64)
        yg_np = np.zeros_like(xg_np)
        if gmode == "local_1hop":
            for i in range(n_sg):
                yg_np[i, 1:] = (xg_np[i, 1:] + 2 * xg_np[i, :-1]) % vsz_g
            q_start = 16
        else:
            for i in range(n_sg):
                perm = rng_g.permutation(16)
                for u in range(16):
                    xg_np[i, 2 * u] = u + 16
                    xg_np[i, 2 * u + 1] = perm[u]
                for t in range(32, L_g):
                    q_node = xg_np[i, t]
                    yg_np[i, t] = perm[perm[q_node]]
            q_start = 32
        xg_t = torch.tensor(xg_np, dtype=torch.long, device=device)
        yg_t = torch.tensor(yg_np, dtype=torch.long, device=device)
        split_g = n_sg // 2
        probe_fe, gt_fe = {}, {}
        for op in OPS4:
            set_seed(42)
            mg = MetaPhaseNet(vocab_size=vsz_g, out_dim=vsz_g, d_model=64, n_heads=4, n_layers=2, d_ff=128, max_len=L_g + 8, causal=True, n_bins=0, chunk_size=16, fixed_op=op).to(device)
            og = build_optimizer(mg, base_lr=3e-3, arch_lr=0.0)
            for st in range(full_steps):
                idx = torch.randint(0, split_g, (32,), device=device)
                mg.train(); og.zero_grad(set_to_none=True)
                lo = mg(xg_t[idx])[:, q_start:]
                loss = F.cross_entropy(lo.reshape(-1, vsz_g), yg_t[idx, q_start:].reshape(-1))
                loss.backward(); og.step()
                if st == probe_steps - 1:
                    mg.eval()
                    with torch.no_grad():
                        vl = float(F.cross_entropy(mg(xg_t[split_g:])[:, q_start:].reshape(-1, vsz_g), yg_t[split_g:, q_start:].reshape(-1)).item()) / null_g
                        probe_fe[op] = vl + lam_g * costs[op]
            mg.eval()
            with torch.no_grad():
                vl = float(F.cross_entropy(mg(xg_t[split_g:])[:, q_start:].reshape(-1, vsz_g), yg_t[split_g:, q_start:].reshape(-1)).item()) / null_g
                gt_fe[op] = vl + lam_g * costs[op]
        pred_op = min(probe_fe, key=probe_fe.get)
        gt_op = min(gt_fe, key=gt_fe.get)
        graph_res[gmode] = {"probe_pred": pred_op, "gt_winner": gt_op, "match": int(pred_op == gt_op), "probe_fe": probe_fe, "gt_fe": gt_fe}
        print(f"  [R2-4 Graph {gmode:12s}] Pred={pred_op:15s} | GT={gt_op:15s} | Match={pred_op==gt_op}")
    tasks_out["graph_hop_routing"] = graph_res

    all_matches = [v["match"] for fam in tasks_out.values() for v in fam.values()]
    return {
        "families": tasks_out,
        "overall_matches": int(sum(all_matches)),
        "overall_total": len(all_matches),
        "overall_accuracy": float(np.mean(all_matches)),
        "wall_time_s": time.perf_counter() - t0,
    }


# ==============================================================================
# R2-5: Flagship SciML Benchmark (DeepONet + FNO2D + UNet2D + Compiled MetaPhase)
# ==============================================================================


class DeepONet2DResidual(nn.Module):
    """Residual 2D DeepONet (branch network over grid states + Fourier coordinate trunk)."""

    def __init__(self, in_ch: int = 2, hw: int = 32, p_basis: int = 96, width: int = 192) -> None:
        super().__init__()
        self.hw = hw
        self.in_ch = in_ch
        self.p_basis = p_basis
        self.branch = nn.Sequential(
            nn.Conv2d(in_ch, 48, 3, padding=1, padding_mode="circular"),
            nn.GELU(),
            nn.AvgPool2d(2),
            nn.Conv2d(48, 96, 3, padding=1, padding_mode="circular"),
            nn.GELU(),
            nn.AvgPool2d(2),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(96 * 16, width),
            nn.GELU(),
            nn.Linear(width, in_ch * p_basis),
        )
        self.trunk = nn.Sequential(
            nn.Linear(4, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, in_ch * p_basis),
        )
        self.bias = nn.Parameter(torch.zeros(in_ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        hw = int(math.isqrt(n))
        coords = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / hw), hw, device=x.device, dtype=x.dtype)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        pe = torch.stack([torch.cos(xx), torch.sin(xx), torch.cos(yy), torch.sin(yy)], dim=-1).reshape(n, 4)
        h_img = x.view(b, hw, hw, c).permute(0, 3, 1, 2).contiguous()
        br = self.branch(h_img).view(b, c, self.p_basis)
        tr = self.trunk(pe).view(n, c, self.p_basis)
        delta = torch.einsum("bcp,ncp->bnc", br, tr) / math.sqrt(self.p_basis) + self.bias.view(1, 1, c)
        return x + delta


def generate_2d_pde_params(n_samples: int, seed: int, hw: int = 32, n_steps: int = 21, f_rate: float = 0.035, k_rate: float = 0.060) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 2 * np.pi, hw, endpoint=False)
    yy, xx = np.meshgrid(x, x, indexing="ij")
    dx = 2 * np.pi / hw
    sub_steps = 24 if hw >= 32 else 12
    dt = (12 * 0.012) / sub_steps
    nu_u, nu_v = 0.04, 0.02

    u = np.ones((n_samples, hw, hw), dtype=np.float64)
    v = np.zeros((n_samples, hw, hw), dtype=np.float64)
    for i in range(n_samples):
        for _ in range(3):
            cy, cx = rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)
            blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / 0.6))
            u[i] -= 0.5 * blob
            v[i] += 0.35 * blob
        u[i] += 0.05 * np.sin(xx + rng.uniform(0, 6.28))

    traj = np.zeros((n_samples, n_steps, hw * hw, 2), dtype=np.float32)
    traj[:, 0, :, 0] = u.reshape(n_samples, -1).astype(np.float32)
    traj[:, 0, :, 1] = v.reshape(n_samples, -1).astype(np.float32)
    for s in range(1, n_steps):
        for _ in range(sub_steps):
            lap_u = (np.roll(u, 1, 1) + np.roll(u, -1, 1) + np.roll(u, 1, 2) + np.roll(u, -1, 2) - 4 * u) / (dx * dx)
            lap_v = (np.roll(v, 1, 1) + np.roll(v, -1, 1) + np.roll(v, 1, 2) + np.roll(v, -1, 2) - 4 * v) / (dx * dx)
            adv_u = 0.25 * (u - np.roll(u, 1, 2)) / dx
            adv_v = 0.25 * (v - np.roll(v, 1, 2)) / dx
            uvv = u * v * v
            du = nu_u * lap_u - adv_u - uvv + f_rate * (1.0 - u)
            dv = nu_v * lap_v - adv_v + uvv - (f_rate + k_rate) * v
            u = np.clip(u + dt * du, 0.0, 1.5)
            v = np.clip(v + dt * dv, 0.0, 1.5)
        traj[:, s, :, 0] = u.reshape(n_samples, -1).astype(np.float32)
        traj[:, s, :, 1] = v.reshape(n_samples, -1).astype(np.float32)
    return torch.from_numpy(traj)


def run_r2_5_pde_pareto(device: torch.device, smoke: bool = False) -> Dict[str, Any]:
    print("\n=== R2-5: 32x32 PDE Long-Horizon Rollout, OOD (f,k) Generalization, & Pareto Frontier ===")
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

    specs = [
        ("MetaPhase_d64", lambda: MetaPhaseNet(in_dim=2, out_dim=2, d_model=64, n_heads=4, n_layers=4, d_ff=128, max_len=hw * hw, causal=False, n_bins=0, chunk_size=16, grid_hw=hw, residual_out=True).to(device)),
        ("MetaPhase_d128", lambda: MetaPhaseNet(in_dim=2, out_dim=2, d_model=128, n_heads=4, n_layers=4, d_ff=256, max_len=hw * hw, causal=False, n_bins=0, chunk_size=16, grid_hw=hw, residual_out=True).to(device)),
        ("FNO2D", lambda: FNO2DResidual(in_ch=2, width=44, modes=6, n_layers=4).to(device)),
        ("UNet2D", lambda: PeriodicUNet2DResidual(in_ch=2, base_ch=52).to(device)),
        ("DeepONet2D", lambda: DeepONet2DResidual(in_ch=2, hw=hw, p_basis=96, width=192).to(device)),
    ]

    steps_pde = 24 if smoke else 600
    warm_end = int(0.40 * steps_pde)
    search_end = int(0.65 * steps_pde)
    bs = 16 if smoke else 64
    costs_pde = op_costs_for_len(hw * hw)
    models_out: Dict[str, Any] = {}
    for mname, ctor in specs:
        seed_runs: List[Dict[str, Any]] = []
        for s in seeds:
            set_seed(s)
            m = ctor()
            is_mp = mname.startswith("MetaPhase")
            opt = build_optimizer(m, base_lr=2.5e-3, arch_lr=3e-2 if is_mp else 0.0)
            baseline_fe: Optional[float] = None
            for st in range(steps_pde):
                idx = torch.randint(0, len(x_tr), (bs,), device=device)
                m.train(); opt.zero_grad(set_to_none=True)
                if is_mp and st < warm_end:
                    loss = F.mse_loss(m(x_tr[idx], forced_op=OPS4[st % 4]), y_tr[idx]) / null_mse
                elif is_mp and st < search_end:
                    tau = 1.5 - 1.25 * ((st - warm_end) / max(search_end - warm_end - 1, 1))
                    probs_l = [F.softmax(l.op_bank.logits[:4] / tau, dim=0) for l in m.layers]
                    samp = [int(torch.multinomial(p.detach(), 1).item()) for p in probs_l]
                    f_ops = [OPS4[k] for k in samp]
                    dim_l = F.mse_loss(m(x_tr[idx], forced_ops=f_ops), y_tr[idx]) / null_mse
                    fe = float(dim_l.item()) + 0.04 * (sum(costs_pde[o] for o in f_ops) / len(m.layers))
                    baseline_fe = fe if baseline_fe is None else (0.9 * baseline_fe + 0.1 * fe)
                    logp = sum(torch.log(probs_l[li][samp[li]].clamp(min=1e-8)) for li in range(len(m.layers)))
                    loss = dim_l + (fe - baseline_fe) * logp
                elif is_mp and st == search_end:
                    m.compile_full()
                    opt = build_optimizer(m, base_lr=1.5e-3, arch_lr=0.0)
                    loss = F.mse_loss(m(x_tr[idx]), y_tr[idx]) / null_mse
                else:
                    loss = F.mse_loss(m(x_tr[idx]), y_tr[idx]) / null_mse
                loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()

            eval_m = m
            xb_prof = traj_va_id[:8, 0].to(device)
            if device.type == "cuda" and not smoke:
                try:
                    cm = torch.compile(m)
                    with torch.no_grad():
                        _ = cm(xb_prof)
                    eval_m = cm
                except Exception:
                    eval_m = m

            eval_m.eval()

            def _infer() -> None:
                with torch.no_grad():
                    _ = eval_m(xb_prof)

            id_mse = rollout_mses(eval_m, traj_va_id)
            ood1_mse = rollout_mses(eval_m, traj_va_ood1)
            ood2_mse = rollout_mses(eval_m, traj_va_ood2)
            hw_prof = measure_latency_and_energy(_infer, device, n_warmup=3 if smoke else 6, n_timing=10 if smoke else 25, burst_s=0.3 if smoke else 1.5)
            seed_runs.append({
                "seed": s,
                "params": count_parameters(m),
                "compiled_ops": m.export_architecture() if is_mp else None,
                "id_rollout": id_mse,
                "ood_lowfk_rollout": ood1_mse,
                "ood_highfk_rollout": ood2_mse,
                "hw_profile": hw_prof,
            })

        # Summarize across seeds cleanly
        id10 = [r["id_rollout"]["mse_10"] for r in seed_runs]
        ood1_10 = [r["ood_lowfk_rollout"]["mse_10"] for r in seed_runs]
        ood2_10 = [r["ood_highfk_rollout"]["mse_10"] for r in seed_runs]
        lats = [r["hw_profile"]["lat_ms"] for r in seed_runs]
        e_tots = [r["hw_profile"]["energy_tot_mj"] for r in seed_runs]
        summary_m: Dict[str, Any] = {
            "params": seed_runs[0]["params"],
            "compiled_ops": [r["compiled_ops"] for r in seed_runs] if mname.startswith("MetaPhase") else None,
            "id_mse_10_mean": float(np.mean(id10)),
            "id_mse_10_std": float(np.std(id10)),
            "ood1_mse_10_mean": float(np.mean(ood1_10)),
            "ood2_mse_10_mean": float(np.mean(ood2_10)),
            "lat_ms_mean": float(np.mean(lats)),
            "energy_tot_mj_mean": float(np.mean(e_tots)),
            "energy_dyn_mj_mean": float(np.mean([r["hw_profile"]["energy_dyn_mj"] for r in seed_runs])),
            "seed_runs": seed_runs,
        }
        if "mse_20" in seed_runs[0]["id_rollout"]:
            summary_m["id_mse_20_mean"] = float(np.mean([r["id_rollout"]["mse_20"] for r in seed_runs]))
            summary_m["ood1_mse_20_mean"] = float(np.mean([r["ood_lowfk_rollout"]["mse_20"] for r in seed_runs]))
            summary_m["ood2_mse_20_mean"] = float(np.mean([r["ood_highfk_rollout"]["mse_20"] for r in seed_runs]))
        models_out[mname] = summary_m
        print(
            f"  [R2-5 {mname:15s}] params={summary_m['params']:7d} | lat={summary_m['lat_ms_mean']:5.2f}ms "
            f"| ID_10={summary_m['id_mse_10_mean']:.2e} | OOD1_10={summary_m['ood1_mse_10_mean']:.2e} | E_tot={summary_m['energy_tot_mj_mean']:.1f}mJ"
            + (f" | arch={seed_runs[0]['compiled_ops']}" if mname.startswith("MetaPhase") else "")
        )
    return {"hw": hw, "max_rollout": max_roll, "models": models_out, "wall_time_s": time.perf_counter() - t0}


# ==============================================================================
# R2-6: Non-Equilibrium Dynamics (Multi-Scale T & Multi-Rate Hysteresis)
# ==============================================================================


def run_r2_6_ab(device: torch.device, smoke: bool = False) -> Dict[str, Any]:
    print("\n=== R2-6: Multi-Scale T-Scaling & Multi-Rate Non-Equilibrium Hysteresis ===")
    t0 = time.perf_counter()
    x_tr, y_tr, yt_tr = generate_sequence_hybrid_v2(512 if smoke else 4096, seed=6077, seq_len=48)
    x_tr, y_tr, yt_tr = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
    costs48 = BASE_COSTS4
    cost_vec = np.array([costs48[op] for op in OPS4])

    # Part A: Multi-scale finite-temperature susceptibility peak (d=32, 1L vs d=64, 2L vs d=128, 4L)
    Ts = [0.04, 0.15, 0.60] if smoke else [0.03, 0.06, 0.10, 0.15, 0.30, 0.60, 1.50]
    lams = [0.0, 0.8, 1.6, 3.2] if smoke else [0.0, 0.3, 0.6, 1.0, 1.4, 2.0, 2.6, 3.2]
    scales_out: Dict[str, Any] = {}
    for stag, (n_l, d_m) in ([("1L_d32", (1, 32)), ("2L_d64", (2, 64))] if smoke else [("1L_d32", (1, 32)), ("2L_d64", (2, 64)), ("4L_d128", (4, 128))]):
        set_seed(42)
        m_w = make_model(device, max_len=64, n_layers=n_l, d_model=d_m, n_heads=max(4, d_m // 32), d_ff=2 * d_m)
        ow = build_optimizer(m_w, base_lr=3.5e-3, arch_lr=0.0)
        for st in range(40 if smoke else 480):
            idx = torch.randint(0, len(x_tr), (64,), device=device)
            m_w.train(); ow.zero_grad(set_to_none=True)
            loss = eval_loss_rho(m_w, x_tr[idx], y_tr[idx], yt_tr[idx], 0.75, forced_op=OPS4[st % 4])
            loss.backward(); ow.step()
        warm_sd = copy.deepcopy(m_w.state_dict())

        by_T: Dict[str, Any] = {}
        for T_val in Ts:
            emp_cs, theo_vars, emp_hs = [], [], []
            for lam in lams:
                m = copy.deepcopy(m_w)
                m.load_state_dict(warm_sd)
                o = torch.optim.AdamW([l.op_bank.logits for l in m.layers], lr=0.08)
                bsl = 0.5
                for st in range(20 if smoke else 160):
                    idx = torch.randint(0, len(x_tr), (64,), device=device)
                    bsl = reinforce_update(m, o, x_tr[idx], y_tr[idx], yt_tr[idx], 0.75, lam, costs48, T_val, bsl, 48, st)
                with torch.no_grad():
                    ps = np.mean([F.softmax(l.op_bank.logits[:4], dim=0).cpu().numpy() for l in m.layers], axis=0)
                    c_mean = float(np.dot(ps, cost_vec))
                    c_var = float(np.dot(ps, (cost_vec - c_mean) ** 2))
                    emp_cs.append(c_mean)
                    theo_vars.append(c_var / T_val)
                    emp_hs.append(float(-(ps * np.log(np.clip(ps, 1e-12, 1.0))).sum()))
            chi_emp = float(np.max(np.abs(np.gradient(np.array(emp_cs), np.array(lams)))))
            chi_fdt_max = float(np.max(theo_vars))
            by_T[str(T_val)] = {"emp_c_curve": emp_cs, "fdt_var_over_T": theo_vars, "chi_max_emp": chi_emp, "chi_max_fdt": chi_fdt_max, "mean_entropy": float(np.mean(emp_hs))}
        scales_out[stag] = by_T
        print(f"  [R2-6 Temp Scale {stag:7s}] chi_max(lowT)={by_T[str(Ts[0])]['chi_max_emp']:.3f} vs highT={by_T[str(Ts[-1])]['chi_max_emp']:.3f}")

    # Part B: Multi-rate lambda annealing hysteresis sweep (fast vs medium vs slow)
    m_base = make_model(device, max_len=64, n_layers=2, d_model=64)
    ob = build_optimizer(m_base, base_lr=3.5e-3, arch_lr=0.0)
    for st in range(40 if smoke else 480):
        idx = torch.randint(0, len(x_tr), (64,), device=device)
        m_base.train(); ob.zero_grad(set_to_none=True)
        eval_loss_rho(m_base, x_tr[idx], y_tr[idx], yt_tr[idx], 0.75, forced_op=OPS4[st % 4]).backward()
        ob.step()
    base_sd = copy.deepcopy(m_base.state_dict())

    hyst_rates: Dict[str, Any] = {}
    lams_h = [0.0, 0.8, 1.6, 2.4, 3.2] if smoke else [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2]
    rates = [("fast", 15 if smoke else 40), ("medium", 30 if smoke else 120), ("slow", 60 if smoke else 360)]
    h_seeds = [42] if smoke else [42, 101]
    for rtag, steps_per_lam in rates:
        areas_s, fwd_all, rev_all = [], [], []
        for hs in h_seeds:
            set_seed(hs)
            m = copy.deepcopy(m_base)
            m.load_state_dict(base_sd)
            o = torch.optim.AdamW([l.op_bank.logits for l in m.layers], lr=0.06)
            bsl = 0.5
            fwd_c, rev_c = [], []
            for lam in lams_h:
                for st in range(steps_per_lam):
                    idx = torch.randint(0, len(x_tr), (64,), device=device)
                    bsl = reinforce_update(m, o, x_tr[idx], y_tr[idx], yt_tr[idx], 0.75, lam, costs48, 0.04, bsl, 48, st)
                with torch.no_grad():
                    ps = np.mean([F.softmax(l.op_bank.logits[:4], dim=0).cpu().numpy() for l in m.layers], axis=0)
                    fwd_c.append(float(np.dot(ps, cost_vec)))
            for lam in reversed(lams_h):
                for st in range(steps_per_lam):
                    idx = torch.randint(0, len(x_tr), (64,), device=device)
                    bsl = reinforce_update(m, o, x_tr[idx], y_tr[idx], yt_tr[idx], 0.75, lam, costs48, 0.04, bsl, 48, st)
                with torch.no_grad():
                    ps = np.mean([F.softmax(l.op_bank.logits[:4], dim=0).cpu().numpy() for l in m.layers], axis=0)
                    rev_c.append(float(np.dot(ps, cost_vec)))
            rev_aligned = list(reversed(rev_c))
            areas_s.append(float(np.trapezoid(np.abs(np.array(fwd_c) - np.array(rev_aligned)), lams_h)))
            fwd_all.append(fwd_c)
            rev_all.append(rev_aligned)
        mean_area = float(np.mean(areas_s))
        std_area = float(np.std(areas_s))
        hyst_rates[rtag] = {
            "steps_per_lambda": steps_per_lam,
            "lambdas": lams_h,
            "fwd_compute_mean": np.mean(fwd_all, axis=0).tolist(),
            "rev_compute_mean": np.mean(rev_all, axis=0).tolist(),
            "areas_per_seed": areas_s,
            "hysteresis_area_mean": mean_area,
            "hysteresis_area_std": std_area,
        }
        print(f"  [R2-6 Hysteresis {rtag:6s} ({steps_per_lam:3d} steps/lam)] area={mean_area:.4f} +/- {std_area:.4f}")

    return {"temp_by_scale": scales_out, "hysteresis_by_rate": hyst_rates, "wall_time_s": time.perf_counter() - t0}


def run_r2_6_hw(device: torch.device, out_dir: str = "results_gpu", smoke: bool = False) -> Dict[str, Any]:
    """Part C: Cross-hardware NVML GPU energy transfer (6L, d=192, L=1024) on an otherwise idle GPU."""
    t0 = time.perf_counter()
    hw_transfer: Dict[str, Any] = {}
    if device.type == "cuda":
        idle_samples = []
        t_idle = time.perf_counter()
        while time.perf_counter() - t_idle < (0.3 if smoke else 1.2):
            pw = read_gpu_power_w()
            if pw is not None:
                idle_samples.append(pw)
            time.sleep(0.05)
        idle_w = float(np.mean(idle_samples)) if idle_samples else 27.4
        prof_ops: Dict[str, Any] = {}
        x_e5 = torch.randint(0, 64, (8, 1024), device=device)
        y_e5 = torch.randint(0, 64, (8, 1024), device=device)
        for op in OPS4:
            set_seed(42)
            me5 = MetaPhaseNet(vocab_size=64, out_dim=64, d_model=192, n_heads=6, n_layers=6, d_ff=384, max_len=1056, causal=True, n_bins=0, chunk_size=16, fixed_op=op).to(device)
            oe5 = build_optimizer(me5, base_lr=3e-3, arch_lr=0.0)

            def _e5_step():
                oe5.zero_grad(set_to_none=True)
                loss = F.cross_entropy(me5(x_e5).reshape(-1, 64), y_e5.reshape(-1))
                loss.backward()
                oe5.step()

            prof_ops[op] = measure_latency_and_energy(_e5_step, device, n_warmup=3 if smoke else 6, n_timing=8 if smoke else 18, burst_s=0.4 if smoke else 2.2, idle_w=idle_w)

        max_tot = max(prof_ops[op]["energy_tot_mj"] for op in OPS4)
        max_dyn = max(prof_ops[op]["energy_dyn_mj"] for op in OPS4)
        c_tot_hw = {op: float(0.85 * prof_ops[op]["energy_tot_mj"] / max_tot) for op in OPS4}
        c_dyn_hw = {op: float(0.85 * prof_ops[op]["energy_dyn_mj"] / max_dyn) for op in OPS4}
        hw_transfer = {
            "gpu_name": torch.cuda.get_device_name(0),
            "idle_power_w": idle_w,
            "profiles_6l_d192_l1024": prof_ops,
            "c_energy_tot_norm": c_tot_hw,
            "c_energy_dyn_norm": c_dyn_hw,
        }
        p0_fp = os.path.join(out_dir, "science_p0_results.json") if os.path.exists(os.path.join(out_dir, "science_p0_results.json")) else "results_gpu/science_p0_results.json"
        gpu_fp = os.path.join(out_dir, "gpu_results.json") if os.path.exists(os.path.join(out_dir, "gpu_results.json")) else "results_gpu/gpu_results.json"
        if os.path.exists(p0_fp) and os.path.exists(gpu_fp):
            p0_d = json.load(open(p0_fp, "r", encoding="utf-8"))
            gpu_d = json.load(open(gpu_fp, "r", encoding="utf-8"))
            c4090 = p0_d["e5_hardware_energy_phase"]["c_energy_norm"]
            emp_grid = p0_d["e5_hardware_energy_phase"]["energy_phase_diagram"]["metaphase_grid"]
            theo4090_grid = p0_d["e5_hardware_energy_phase"]["energy_phase_diagram"]["theory_grid"]
            pl = gpu_d["phase_diagram_gpu"]["pure_losses"]
            rhos_g = [float(r) for r in gpu_d["phase_diagram_gpu"]["rhos"]]
            lams_g = [float(l) for l in gpu_d["phase_diagram_gpu"]["lambdas"]]
            m_tot = m_dyn = m_4090 = 0
            for i_g, r_g in enumerate(rhos_g):
                for j_g, l_g in enumerate(lams_g):
                    op_t = OPS4[int(np.argmin([pl[o][str(r_g)] + l_g * c_tot_hw[o] for o in OPS4]))]
                    op_d = OPS4[int(np.argmin([pl[o][str(r_g)] + l_g * c_dyn_hw[o] for o in OPS4]))]
                    if op_t == emp_grid[i_g][j_g]:
                        m_tot += 1
                    if op_d == emp_grid[i_g][j_g]:
                        m_dyn += 1
                    if op_t == theo4090_grid[i_g][j_g]:
                        m_4090 += 1
            hw_transfer["vs_rtx4090"] = {
                "c_4090_tot": c4090,
                "max_abs_cost_diff_tot": float(max(abs(c_tot_hw[o] - c4090[o]) for o in OPS4)),
                "matches_tot_vs_emp": m_tot,
                "matches_dyn_vs_emp": m_dyn,
                "matches_tot_vs_4090_theory": m_4090,
            }
        print(f"  [R2-6 Cross-HW {hw_transfer['gpu_name']}] c_tot={ {k: round(v,3) for k,v in c_tot_hw.items()} }")

    ab_fp = os.path.join(out_dir, "r2_6_ab.json")
    ab_res = json.load(open(ab_fp, "r", encoding="utf-8")) if os.path.exists(ab_fp) else {"temp_by_scale": {}, "hysteresis_by_rate": {}, "wall_time_s": 0.0}
    return {
        "temp_by_scale": ab_res.get("temp_by_scale", {}),
        "hysteresis_by_rate": ab_res.get("hysteresis_by_rate", {}),
        "cross_hardware_energy_transfer": hw_transfer,
        "wall_time_s": float(ab_res.get("wall_time_s", 0.0)) + (time.perf_counter() - t0),
    }


def run_r2_6_noneq(device: torch.device, smoke: bool = False) -> Dict[str, Any]:
    out_dir = "results_gpu/smoke_r2" if smoke else "results_gpu"
    ab = run_r2_6_ab(device, smoke=smoke)
    save_incremental(ab, os.path.join(out_dir, "r2_6_ab.json"))
    return run_r2_6_hw(device, out_dir=out_dir, smoke=smoke)


def merge_and_audit(out_dir: str = "results_gpu") -> None:
    keys_map = {
        "r2_2_length": "r2_2_length.json",
        "r2_3_theory_nas": "r2_3_theory_nas.json",
        "r2_4_cross_task": "r2_4_cross_task.json",
        "r2_5_pde_pareto": "r2_5_pde_pareto.json",
        "r2_6_noneq": "r2_6_noneq.json",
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
    assert nans == 0, f"Found {nans} NaN/Inf values in merged R2 results!"
    out_fp = os.path.join(out_dir, "science_r2_results.json")
    save_incremental(merged, out_fp)
    print(f"Merged {list(merged.keys())} -> {out_fp} (NaN/Inf count: {nans})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["all", "r2_2_length", "r2_2_shard", "r2_2_eval", "r2_3_theory_nas", "r2_4_cross_task", "r2_5_pde_pareto", "r2_6_noneq", "r2_6_ab", "r2_6_hw", "merge"],
    )
    parser.add_argument("--shard", type=str, default="64:48", help="d_model:seq_len for r2_2_shard")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    out_dir = "results_gpu/smoke_r2" if args.smoke_test else "results_gpu"
    print(f"Running R2 Suite mode={args.mode} smoke={args.smoke_test} on device={device}")

    if args.mode == "merge":
        merge_and_audit(out_dir)
        return
    if args.mode == "r2_2_shard":
        d_s, n_s = [int(x) for x in args.shard.split(":")]
        res = train_r2_2_shard(device, d_s, n_s, smoke=args.smoke_test)
        out_fp = args.out or os.path.join(out_dir, f"r2_2_shard_d{d_s}_N{n_s}.json")
        save_incremental(res, out_fp)
        print(f"Saved {out_fp}")
        return
    if args.mode == "r2_2_eval":
        res = eval_r2_2_from_shards(device, out_dir=out_dir, smoke=args.smoke_test)
        out_fp = args.out or os.path.join(out_dir, "r2_2_length.json")
        save_incremental(res, out_fp)
        print(f"Saved {out_fp}")
        return
    if args.mode == "r2_6_ab":
        res = run_r2_6_ab(device, smoke=args.smoke_test)
        out_fp = args.out or os.path.join(out_dir, "r2_6_ab.json")
        save_incremental(res, out_fp)
        print(f"Saved {out_fp}")
        return
    if args.mode == "r2_6_hw":
        res = run_r2_6_hw(device, out_dir=out_dir, smoke=args.smoke_test)
        out_fp = args.out or os.path.join(out_dir, "r2_6_noneq.json")
        save_incremental(res, out_fp)
        print(f"Saved {out_fp}")
        return

    runners = {
        "r2_2_length": run_r2_2_length,
        "r2_3_theory_nas": run_r2_3_theory_nas,
        "r2_4_cross_task": run_r2_4_cross_task,
        "r2_5_pde_pareto": run_r2_5_pde_pareto,
        "r2_6_noneq": run_r2_6_noneq,
    }
    if args.mode != "all":
        res = runners[args.mode](device, smoke=args.smoke_test)
        out_fp = args.out or os.path.join(out_dir, f"{args.mode}.json")
        save_incremental(res, out_fp)
        print(f"Saved {out_fp}")
        return

    for k, fn_run in runners.items():
        res = fn_run(device, smoke=args.smoke_test)
        save_incremental(res, os.path.join(out_dir, f"{k}.json"))
    merge_and_audit(out_dir)


if __name__ == "__main__":
    main()
