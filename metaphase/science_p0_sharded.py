"""Sharded P0 Science Runner for 208-CPU / 48 GB RTX 4090 Parallel Execution.

Modes:
  e4       : Fixed causal interventions (E4A lr-ratio sweep, E4B hook rescue, E4C induce)
  e6       : Temperature scaling (slope vs 1/T) & forward/reverse lambda hysteresis loops
  e3_row   : One rho row of 5-method equal-960-step NAS comparison
  e2a_rho  : One rho slice of 4^2=16 exhaustive 2-layer enumeration
  e2b_half : Half (32/64) of 4^3=64 exhaustive 3-layer enumeration at rho=0.75
  merge    : Merge all P0 shards (e1..e6) into results_gpu/science_p0_results.json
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
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase.trainer import adiabatic_schedule, build_optimizer
from metaphase.science_p0_suite import (
    OPS4,
    block_perm_stats,
    eval_loss_rho,
    generate_sequence_hybrid_v2,
    make_model,
    op_costs_for_len,
    run_e6_thermo_hysteresis,
    run_per_layer_metaphase,
    save_incremental,
    set_seed,
    sync_cuda,
)


def run_e4_fixed(device: torch.device, seeds: List[int] = [42, 101, 202, 303, 404]) -> Dict[str, Any]:
    print("\n=== E4 (Fixed): Causal Interventions on Kinetic Glass Trapping (5 Seeds) ===")
    t_start = time.perf_counter()
    x_tr, y_tr, yt_tr = generate_sequence_hybrid_v2(6000, seed=4077, seq_len=48)
    x_va, y_va, yt_va = generate_sequence_hybrid_v2(512, seed=4088, seq_len=48)
    x_tr, y_tr, yt_tr = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
    x_va, y_va, yt_va = x_va.to(device), y_va.to(device), yt_va.to(device)
    rho, lam = 1.0, 0.0

    def run_coupled_trial(lr_ratio: float, seed: int, rescue_attn_grad: bool = False) -> Dict[str, Any]:
        set_seed(seed)
        m = make_model(device, max_len=64, n_layers=2)
        with torch.no_grad():
            for l in m.layers:
                l.op_bank.logits[4] = -100.0
        for l in m.layers:
            l.op_bank.logits.register_hook(lambda g: torch.cat([g[:4], torch.zeros(1, device=g.device, dtype=g.dtype)]))

        base_lr = 4e-3
        arch_lr = base_lr * lr_ratio
        opt = build_optimizer(m, base_lr=base_lr, arch_lr=arch_lr)

        if rescue_attn_grad:
            def make_rescue_hook(layer_ref):
                def _hook(g):
                    with torch.no_grad():
                        tau_cur = float(getattr(layer_ref.op_bank, "tau", 1.0))
                        p_a = float(F.softmax(layer_ref.op_bank.logits[:4] / max(tau_cur, 0.1), dim=0)[3].item())
                    return g * (1.0 / max(p_a, 0.05))
                return _hook
            for l in m.layers:
                for p in l.op_bank.ops["global_attn"].parameters():
                    p.register_hook(make_rescue_hook(l))

        attn_grad_norms = []
        for st in range(480):
            idx = torch.randint(0, len(x_tr), (128,), device=device)
            m.train()
            opt.zero_grad(set_to_none=True)
            loss = eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], rho)
            tau_c, _ = adiabatic_schedule(st, 480, target_lambda=lam, warmup_frac=0.50)
            m.set_temperature(tau_c)
            loss.backward()
            if st >= 380:
                gn = math.sqrt(sum(
                    float(p.grad.detach().pow(2).sum().item())
                    for l in m.layers for p in l.op_bank.ops["global_attn"].parameters() if p.grad is not None
                ))
                attn_grad_norms.append(gn)
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()

        m.eval()
        with torch.no_grad():
            val_loss = float(eval_loss_rho(m, x_va, y_va, yt_va, rho).item())
            p_attns = [float(F.softmax(l.op_bank.logits[:4], dim=0)[3].item()) for l in m.layers]
            winners = [OPS4[int(torch.argmax(l.op_bank.logits[:4]).item())] for l in m.layers]
        mean_pa = float(np.mean(p_attns))
        loss_trapped = int(val_loss > 0.05)
        arch_trapped = int(not all(w == "global_attn" for w in winners))
        return {
            "p_attn": mean_pa,
            "winners": winners,
            "loss_trapped": loss_trapped,
            "arch_trapped": arch_trapped,
            "mean_attn_grad_norm": float(np.mean(attn_grad_norms)) if attn_grad_norms else 0.0,
            "val_loss": val_loss,
        }

    # E4A: Timescale-ratio sweep
    ratios = [0.0, 0.25, 1.0, 4.0, 10.0, 30.0, 100.0]
    e4a = {}
    for ratio in ratios:
        trials = [run_coupled_trial(ratio, s, rescue_attn_grad=False) for s in seeds]
        e4a[str(ratio)] = {
            "lr_ratio": ratio,
            "loss_trap_rate": float(np.mean([t["loss_trapped"] for t in trials])),
            "arch_trap_rate": float(np.mean([t["arch_trapped"] for t in trials])),
            "mean_p_attn": float(np.mean([t["p_attn"] for t in trials])),
            "mean_grad_norm": float(np.mean([t["mean_attn_grad_norm"] for t in trials])),
            "mean_val_loss": float(np.mean([t["val_loss"] for t in trials])),
            "trials": trials,
        }
        print(
            f"  [E4A ratio={ratio:5.2f}] loss_trap={e4a[str(ratio)]['loss_trap_rate']*100:5.1f}% | "
            f"arch_trap={e4a[str(ratio)]['arch_trap_rate']*100:5.1f}% | p_attn={e4a[str(ratio)]['mean_p_attn']:.3f} | "
            f"val_loss={e4a[str(ratio)]['mean_val_loss']:.4f}"
        )

    # E4B: Causal Rescue at fast-search trapped regimes (ratio=30.0 and 100.0)
    e4b = {}
    for ratio in (30.0, 100.0):
        base_trials = e4a[str(ratio)]["trials"]
        rescue_trials = [run_coupled_trial(ratio, s, rescue_attn_grad=True) for s in seeds]
        e4b[str(ratio)] = {
            "ratio": ratio,
            "baseline_loss_trap_rate": float(np.mean([t["loss_trapped"] for t in base_trials])),
            "baseline_arch_trap_rate": float(np.mean([t["arch_trapped"] for t in base_trials])),
            "baseline_p_attn": float(np.mean([t["p_attn"] for t in base_trials])),
            "baseline_val_loss": float(np.mean([t["val_loss"] for t in base_trials])),
            "rescued_loss_trap_rate": float(np.mean([t["loss_trapped"] for t in rescue_trials])),
            "rescued_arch_trap_rate": float(np.mean([t["arch_trapped"] for t in rescue_trials])),
            "rescued_p_attn": float(np.mean([t["p_attn"] for t in rescue_trials])),
            "rescued_val_loss": float(np.mean([t["val_loss"] for t in rescue_trials])),
            "rescued_trials": rescue_trials,
        }
        print(
            f"  [E4B Rescue ratio={ratio:5.1f}] loss_trap: {e4b[str(ratio)]['baseline_loss_trap_rate']*100:.0f}%->{e4b[str(ratio)]['rescued_loss_trap_rate']*100:.0f}% | "
            f"p_attn: {e4b[str(ratio)]['baseline_p_attn']:.3f}->{e4b[str(ratio)]['rescued_p_attn']:.3f} | "
            f"loss: {e4b[str(ratio)]['baseline_val_loss']:.4f}->{e4b[str(ratio)]['rescued_val_loss']:.4f}"
        )

    # E4C: Causal Induce in Decoupled MetaPhase
    scales = [1.0, 0.5, 0.2, 0.05]
    e4c = {}
    for scale in scales:
        trials = []
        for s in seeds:
            set_seed(s)
            m = make_model(device, max_len=64, n_layers=2)
            if scale < 1.0:
                for l in m.layers:
                    for p in l.op_bank.ops["global_attn"].parameters():
                        p.register_hook(lambda g, sc=scale: g * sc)
            opt = build_optimizer(m, base_lr=4e-3, arch_lr=0.0)
            for st in range(720):
                idx = torch.randint(0, len(x_tr), (128,), device=device)
                m.train()
                opt.zero_grad(set_to_none=True)
                loss = eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], rho, forced_op=OPS4[st % 4])
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()

            m.eval()
            logits = torch.zeros(4, device=device, requires_grad=True)
            a_opt = torch.optim.Adam([logits], lr=0.12)
            baseline = None
            for _ in range(240):
                probs = F.softmax(logits, dim=0)
                k = int(torch.distributions.Categorical(probs).sample().item())
                idx = torch.randint(0, len(x_tr), (128,), device=device)
                with torch.no_grad():
                    fe_val = float(eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], rho, forced_op=OPS4[k]).item())
                baseline = fe_val if baseline is None else 0.85 * baseline + 0.15 * fe_val
                a_opt.zero_grad(set_to_none=True)
                ent = -(probs * torch.log(probs + 1e-8)).sum()
                ((fe_val - baseline) * torch.log(probs[k] + 1e-8) - 0.15 * ent).backward()
                a_opt.step()
            probs_f = F.softmax(logits.detach(), dim=0)
            win = OPS4[int(torch.argmax(probs_f).item())]
            with torch.no_grad():
                vl = float(eval_loss_rho(m, x_va, y_va, yt_va, rho, forced_op=win).item())
            trials.append({
                "p_attn": float(probs_f[3].item()),
                "winner": win,
                "loss_trapped": int(vl > 0.05),
                "arch_trapped": int(win != "global_attn"),
                "val_loss": vl,
            })
        e4c[str(scale)] = {
            "grad_scale": scale,
            "loss_trap_rate": float(np.mean([t["loss_trapped"] for t in trials])),
            "arch_trap_rate": float(np.mean([t["arch_trapped"] for t in trials])),
            "mean_p_attn": float(np.mean([t["p_attn"] for t in trials])),
            "mean_val_loss": float(np.mean([t["val_loss"] for t in trials])),
            "trials": trials,
        }
        print(f"  [E4C Induce scale={scale:.2f}] arch_trap={e4c[str(scale)]['arch_trap_rate']*100:.0f}% | loss_trap={e4c[str(scale)]['loss_trap_rate']*100:.0f}% | p_attn={e4c[str(scale)]['mean_p_attn']:.3f} | loss={e4c[str(scale)]['mean_val_loss']:.4f}")

    return {"e4a_timescale_sweep": e4a, "e4b_causal_rescue": e4b, "e4c_causal_induce": e4c, "wall_time_s": time.perf_counter() - t_start}


def run_e3_row(device: torch.device, rho: float, seeds: List[int] = [42, 101, 202]) -> Dict[str, Any]:
    print(f"\n=== E3 Row Shard rho={rho:.2f} (Equal 960 Steps x 5 Methods) ===")
    t_start = time.perf_counter()
    x_tr, y_tr, yt_tr = generate_sequence_hybrid_v2(6000, seed=77, seq_len=48)
    x_va, y_va, yt_va = generate_sequence_hybrid_v2(512, seed=88, seq_len=48)
    x_tr, y_tr, yt_tr = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
    x_va, y_va, yt_va = x_va.to(device), y_va.to(device), yt_va.to(device)

    lambdas = [0.0, 0.25, 0.60, 1.20, 2.00, 3.20]
    costs = op_costs_for_len(48)
    m_tmpl = make_model(device, max_len=64, n_layers=2)

    spos_ckpts, fair_ckpts = {}, {}
    calib_acc = {op: [] for op in OPS4}
    rs_acc = {op: [] for op in OPS4}
    warmup_times = {"spos": 0.0, "fair": 0.0, "random": 0.0}

    for s in seeds:
        # SPOS random single-path 720 steps
        t0 = time.perf_counter()
        set_seed(s)
        ms = copy.deepcopy(m_tmpl)
        opts = build_optimizer(ms, base_lr=4e-3, arch_lr=0.0)
        for _ in range(720):
            idx = torch.randint(0, len(x_tr), (128,), device=device)
            ms.train(); opts.zero_grad(set_to_none=True)
            loss = eval_loss_rho(ms, x_tr[idx], y_tr[idx], yt_tr[idx], rho, forced_op=OPS4[random.randrange(4)])
            loss.backward(); nn.utils.clip_grad_norm_(ms.parameters(), 1.0); opts.step()
        sync_cuda(device)
        warmup_times["spos"] += time.perf_counter() - t0
        spos_ckpts[s] = copy.deepcopy(ms.state_dict())

        # FairNAS / MetaPhase strict cyclic single-path 720 steps
        t0 = time.perf_counter()
        set_seed(s)
        mf = copy.deepcopy(m_tmpl)
        optf = build_optimizer(mf, base_lr=4e-3, arch_lr=0.0)
        for st in range(720):
            idx = torch.randint(0, len(x_tr), (128,), device=device)
            mf.train(); optf.zero_grad(set_to_none=True)
            loss = eval_loss_rho(mf, x_tr[idx], y_tr[idx], yt_tr[idx], rho, forced_op=OPS4[st % 4])
            loss.backward(); nn.utils.clip_grad_norm_(mf.parameters(), 1.0); optf.step()
        sync_cuda(device)
        warmup_times["fair"] += time.perf_counter() - t0
        fair_ckpts[s] = copy.deepcopy(mf.state_dict())

        mf.eval()
        with torch.no_grad():
            for op in OPS4:
                calib_acc[op].append(float(eval_loss_rho(mf, x_va, y_va, yt_va, rho, forced_op=op).item()))

        # Random Search budget-matched: 4 ops x 240 steps = 960 total steps
        t0 = time.perf_counter()
        for op in OPS4:
            set_seed(s)
            mr = make_model(device, max_len=64, fixed_op=op)
            optr = build_optimizer(mr, base_lr=4e-3, arch_lr=0.0)
            for _ in range(240):
                idx = torch.randint(0, len(x_tr), (128,), device=device)
                mr.train(); optr.zero_grad(set_to_none=True)
                loss = eval_loss_rho(mr, x_tr[idx], y_tr[idx], yt_tr[idx], rho)
                loss.backward(); nn.utils.clip_grad_norm_(mr.parameters(), 1.0); optr.step()
            mr.eval()
            with torch.no_grad():
                rs_acc[op].append(float(eval_loss_rho(mr, x_va, y_va, yt_va, rho).item()))
        sync_cuda(device)
        warmup_times["random"] += time.perf_counter() - t0

    pure_l = {op: float(np.mean(calib_acc[op])) for op in OPS4}
    rs_l = {op: float(np.mean(rs_acc[op])) for op in OPS4}

    methods = ("metaphase", "fairnas", "spos", "darts960", "random_search")
    row_winners: Dict[str, List[str]] = {m: [] for m in methods}
    row_fes: Dict[str, List[float]] = {m: [] for m in methods}
    row_times = {"metaphase": warmup_times["fair"], "fairnas": warmup_times["fair"], "spos": warmup_times["spos"], "darts960": 0.0, "random_search": warmup_times["random"]}
    row_scores = {m: [] for m in ("metaphase", "fairnas", "spos", "darts960")}
    row_nfe: List[float] = []
    th_row: List[str] = []
    opt_fe_row: List[float] = []

    for lam in lambdas:
        fe_vec = np.array([pure_l[op] + lam * costs[op] for op in OPS4])
        th_w = OPS4[int(np.argmin(fe_vec))]
        th_row.append(th_w)
        opt_fe_row.append(float(np.min(fe_vec)))
        row_nfe.extend(((-fe_vec) - np.mean(-fe_vec)).tolist())
        fe_map = {op: float(fe_vec[i]) for i, op in enumerate(OPS4)}

        # MetaPhase
        t0 = time.perf_counter()
        mp_lgs = []
        for s in seeds:
            set_seed(s + 700)
            m = copy.deepcopy(m_tmpl); m.load_state_dict(fair_ckpts[s]); m.eval()
            logits = torch.zeros(4, device=device, requires_grad=True)
            a_opt = torch.optim.Adam([logits], lr=0.12)
            baseline = None
            for _ in range(240):
                probs = F.softmax(logits, dim=0)
                k = int(torch.distributions.Categorical(probs).sample().item())
                idx = torch.randint(0, len(x_tr), (128,), device=device)
                with torch.no_grad():
                    tv = float(eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], rho, forced_op=OPS4[k]).item())
                    fe_val = tv + lam * costs[OPS4[k]]
                baseline = fe_val if baseline is None else 0.85 * baseline + 0.15 * fe_val
                a_opt.zero_grad(set_to_none=True)
                ent = -(probs * torch.log(probs + 1e-8)).sum()
                ((fe_val - baseline) * torch.log(probs[k] + 1e-8) - 0.15 * ent).backward()
                a_opt.step()
            lg = logits.detach().cpu().numpy()
            mp_lgs.append(lg - np.mean(lg))
        sync_cuda(device)
        row_times["metaphase"] += time.perf_counter() - t0
        mean_mp = np.mean(mp_lgs, axis=0)
        row_scores["metaphase"].extend(mean_mp.tolist())

        # FairNAS
        t0 = time.perf_counter()
        fn_scores = []
        for s in seeds:
            m = copy.deepcopy(m_tmpl); m.load_state_dict(fair_ckpts[s]); m.eval()
            acc = np.zeros(4, dtype=np.float64)
            with torch.no_grad():
                for st in range(240):
                    k = st % 4
                    idx = torch.randint(0, len(x_tr), (128,), device=device)
                    tv = float(eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], rho, forced_op=OPS4[k]).item())
                    acc[k] += -(tv + lam * costs[OPS4[k]])
            acc /= 60.0
            fn_scores.append(acc - np.mean(acc))
        sync_cuda(device)
        row_times["fairnas"] += time.perf_counter() - t0
        mean_fn = np.mean(fn_scores, axis=0)
        row_scores["fairnas"].extend(mean_fn.tolist())

        # SPOS
        t0 = time.perf_counter()
        sp_scores = []
        for s in seeds:
            set_seed(s + 600)
            m = copy.deepcopy(m_tmpl); m.load_state_dict(spos_ckpts[s]); m.eval()
            acc = np.zeros(4, dtype=np.float64)
            cnt = np.zeros(4, dtype=np.float64)
            with torch.no_grad():
                for _ in range(240):
                    k = random.randrange(4)
                    idx = torch.randint(0, len(x_tr), (128,), device=device)
                    tv = float(eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], rho, forced_op=OPS4[k]).item())
                    acc[k] += -(tv + lam * costs[OPS4[k]])
                    cnt[k] += 1.0
            sc = acc / np.maximum(cnt, 1.0)
            sp_scores.append(sc - np.mean(sc))
        sync_cuda(device)
        row_times["spos"] += time.perf_counter() - t0
        mean_sp = np.mean(sp_scores, axis=0)
        row_scores["spos"].extend(mean_sp.tolist())

        # DARTS960 (strict equal 960 steps)
        t0 = time.perf_counter()
        da_lgs = []
        for s in seeds[:2]:
            set_seed(s)
            mc = copy.deepcopy(m_tmpl)
            with torch.no_grad():
                for l in mc.layers:
                    l.op_bank.logits[4] = -100.0
            for l in mc.layers:
                l.op_bank.logits.register_hook(lambda g: torch.cat([g[:4], torch.zeros(1, device=g.device, dtype=g.dtype)]))
            opt_c = build_optimizer(mc, base_lr=4e-3, arch_lr=4e-2)
            for st in range(960):
                idx = torch.randint(0, len(x_tr), (128,), device=device)
                mc.train(); opt_c.zero_grad(set_to_none=True)
                tl = eval_loss_rho(mc, x_tr[idx], y_tr[idx], yt_tr[idx], rho)
                tau_c, lam_c = adiabatic_schedule(st, 960, target_lambda=lam, warmup_frac=0.50)
                mc.set_temperature(tau_c)
                loss_c = tl + (lam_c * mc.expected_metabolic_cost(48) if lam_c > 0 else 0.0)
                loss_c.backward(); nn.utils.clip_grad_norm_(mc.parameters(), 1.0); opt_c.step()
            lg_c = mc.layers[-1].op_bank.logits[:4].detach().cpu().numpy()
            da_lgs.append(lg_c - np.mean(lg_c))
        sync_cuda(device)
        row_times["darts960"] += time.perf_counter() - t0
        mean_da = np.mean(da_lgs, axis=0)
        row_scores["darts960"].extend(mean_da.tolist())

        # Random Search
        fe_rs = np.array([rs_l[op] + lam * costs[op] for op in OPS4])
        w_map = {
            "metaphase": OPS4[int(np.argmax(mean_mp))],
            "fairnas": OPS4[int(np.argmax(mean_fn))],
            "spos": OPS4[int(np.argmax(mean_sp))],
            "darts960": OPS4[int(np.argmax(mean_da))],
            "random_search": OPS4[int(np.argmin(fe_rs))],
        }
        for mname, win in w_map.items():
            row_winners[mname].append(win)
            row_fes[mname].append(fe_map[win])

    print(f"  [E3 rho={rho:.2f} Done in {time.perf_counter()-t_start:.1f}s] Th={th_row} | MP={row_winners['metaphase']} | DARTS960={row_winners['darts960']}")
    return {
        "rho": rho,
        "lambdas": lambdas,
        "pure_losses": pure_l,
        "theory_row": th_row,
        "opt_fe_row": opt_fe_row,
        "row_nfe": row_nfe,
        "row_winners": row_winners,
        "row_fes": row_fes,
        "row_scores": row_scores,
        "row_times_s": row_times,
        "wall_time_s": time.perf_counter() - t_start,
    }


def run_e2a_rho(device: torch.device, rho: float) -> Dict[str, Any]:
    print(f"\n=== E2A Shard rho={rho:.2f} (All 16 2-Layer Architectures x 3 Seeds) ===")
    t_start = time.perf_counter()
    x_tr, y_tr, yt_tr = generate_sequence_hybrid_v2(6000, seed=2077, seq_len=48)
    x_va, y_va, yt_va = generate_sequence_hybrid_v2(512, seed=2088, seq_len=48)
    x_tr, y_tr, yt_tr = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
    x_va, y_va, yt_va = x_va.to(device), y_va.to(device), yt_va.to(device)
    costs = op_costs_for_len(48)

    combos2 = list(itertools.product(OPS4, repeat=2))
    seeds3 = [42, 101, 202]
    val_losses = {}
    for arch in combos2:
        key = "-".join(arch)
        s_vals = []
        for s in seeds3:
            set_seed(s)
            m = make_model(device, max_len=64, n_layers=2)
            with torch.no_grad():
                for l, op in zip(m.layers, arch):
                    l.op_bank.logits.fill_(-50.0)
                    l.op_bank.logits[OPS4.index(op)] = 50.0
            m.compile_full()
            opt = build_optimizer(m, base_lr=4e-3, arch_lr=0.0)
            for _ in range(480):
                idx = torch.randint(0, len(x_tr), (128,), device=device)
                m.train(); opt.zero_grad(set_to_none=True)
                loss = eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], rho)
                loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            m.eval()
            with torch.no_grad():
                s_vals.append(float(eval_loss_rho(m, x_va, y_va, yt_va, rho).item()))
        val_losses[key] = float(np.mean(s_vals))

    lam_map = {0.0: [0.0], 0.5: [0.6], 1.0: [0.0, 1.2]}
    regimes = {}
    for lam in lam_map[rho]:
        fe_table = {k: val_losses[k] + lam * float(np.mean([costs[op] for op in k.split("-")])) for k in val_losses}
        ranked = sorted(fe_table.items(), key=lambda kv: kv[1])
        best_arch, best_fe = ranked[0]
        homo_ranked = [(k, v) for k, v in ranked if k.split("-")[0] == k.split("-")[1]]
        best_homo_arch, best_homo_fe = homo_ranked[0]

        mp_runs = [run_per_layer_metaphase(device, x_tr, y_tr, yt_tr, x_va, y_va, yt_va, rho, lam, n_layers=2, seed=s) for s in seeds3]
        mp_archs = ["-".join(run["winners"]) for run in mp_runs]
        mp_fes = [fe_table[a] for a in mp_archs]
        mp_ranks = [next(i + 1 for i, (k, _) in enumerate(ranked) if k == a) for a in mp_archs]

        darts_archs = []
        for s in seeds3:
            set_seed(s)
            mc = make_model(device, max_len=64, n_layers=2)
            with torch.no_grad():
                for l in mc.layers:
                    l.op_bank.logits[4] = -100.0
            for l in mc.layers:
                l.op_bank.logits.register_hook(lambda g: torch.cat([g[:4], torch.zeros(1, device=g.device, dtype=g.dtype)]))
            opt_c = build_optimizer(mc, base_lr=4e-3, arch_lr=4e-2)
            for st in range(900):
                idx = torch.randint(0, len(x_tr), (128,), device=device)
                mc.train(); opt_c.zero_grad(set_to_none=True)
                tl = eval_loss_rho(mc, x_tr[idx], y_tr[idx], yt_tr[idx], rho)
                tau_c, lam_c = adiabatic_schedule(st, 900, target_lambda=lam, warmup_frac=0.50)
                mc.set_temperature(tau_c)
                loss_c = tl + (lam_c * mc.expected_metabolic_cost(48) if lam_c > 0 else 0.0)
                loss_c.backward(); nn.utils.clip_grad_norm_(mc.parameters(), 1.0); opt_c.step()
            darts_archs.append("-".join(OPS4[int(torch.argmax(l.op_bank.logits[:4]).item())] for l in mc.layers))
        d_fes = [fe_table[a] for a in darts_archs]
        d_ranks = [next(i + 1 for i, (k, _) in enumerate(ranked) if k == a) for a in darts_archs]

        reg_key = f"rho={rho}_lam={lam}"
        regimes[reg_key] = {
            "global_opt_arch": best_arch, "global_opt_fe": best_fe,
            "best_homo_arch": best_homo_arch, "best_homo_fe": best_homo_fe,
            "hybrid_beats_homo": best_fe < best_homo_fe - 1e-6,
            "ranked_all_16": ranked,
            "metaphase_archs": mp_archs, "metaphase_mean_exact_fe": float(np.mean(mp_fes)),
            "metaphase_mean_regret": float(np.mean(mp_fes) - best_fe), "metaphase_mean_rank": float(np.mean(mp_ranks)),
            "darts900_archs": darts_archs, "darts900_mean_exact_fe": float(np.mean(d_fes)),
            "darts900_mean_regret": float(np.mean(d_fes) - best_fe), "darts900_mean_rank": float(np.mean(d_ranks)),
        }
        print(f"  [E2A {reg_key}] Opt={best_arch} | MP rank={np.mean(mp_ranks):.1f}/16 regret={np.mean(mp_fes)-best_fe:.4f} | DARTS rank={np.mean(d_ranks):.1f}/16")
    return {"rho": rho, "val_losses_2l": val_losses, "regimes": regimes, "wall_time_s": time.perf_counter() - t_start}


def run_e2b_half(device: torch.device, half: int) -> Dict[str, Any]:
    print(f"\n=== E2B Half Shard half={half} (32 of 64 3-Layer Architectures at rho=0.75) ===")
    t_start = time.perf_counter()
    x_tr, y_tr, yt_tr = generate_sequence_hybrid_v2(6000, seed=2077, seq_len=48)
    x_va, y_va, yt_va = generate_sequence_hybrid_v2(512, seed=2088, seq_len=48)
    x_tr, y_tr, yt_tr = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
    x_va, y_va, yt_va = x_va.to(device), y_va.to(device), yt_va.to(device)

    combos3 = list(itertools.product(OPS4, repeat=3))
    slice_c = combos3[:32] if half == 0 else combos3[32:]
    rho = 0.75
    seeds2 = [42, 101]
    val_losses = {}
    for arch in slice_c:
        key = "-".join(arch)
        s_vals = []
        for s in seeds2:
            set_seed(s)
            m = make_model(device, max_len=64, n_layers=3)
            with torch.no_grad():
                for l, op in zip(m.layers, arch):
                    l.op_bank.logits.fill_(-50.0)
                    l.op_bank.logits[OPS4.index(op)] = 50.0
            m.compile_full()
            opt = build_optimizer(m, base_lr=4e-3, arch_lr=0.0)
            for _ in range(400):
                idx = torch.randint(0, len(x_tr), (128,), device=device)
                m.train(); opt.zero_grad(set_to_none=True)
                loss = eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], rho)
                loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            m.eval()
            with torch.no_grad():
                s_vals.append(float(eval_loss_rho(m, x_va, y_va, yt_va, rho).item()))
        val_losses[key] = float(np.mean(s_vals))

    mp_discovered = {}
    if half == 0:
        for lam in (0.25, 0.60):
            mp_runs = [
                run_per_layer_metaphase(device, x_tr, y_tr, yt_tr, x_va, y_va, yt_va, rho, lam, n_layers=3, seed=s, warmup_steps=450, search_steps=200, ft_steps=150)
                for s in seeds2
            ]
            mp_discovered[f"rho=0.75_lam={lam}"] = ["-".join(run["winners"]) for run in mp_runs]
    print(f"  [E2B half={half} Done in {time.perf_counter()-t_start:.1f}s]")
    return {"half": half, "val_losses_3l": val_losses, "mp_discovered": mp_discovered, "wall_time_s": time.perf_counter() - t_start}


def merge_all_shards(out_dir: str, out_path: str) -> None:
    res: Dict[str, Any] = {}
    # E1, E4, E5, E6
    for key, fname in [
        ("e1_prospective_ood", "p0_e1.json"),
        ("e4_causal_trapping", "p0_e4.json"),
        ("e5_hardware_energy_phase", "p0_e5.json"),
        ("e6_thermo_hysteresis", "p0_e6.json"),
    ]:
        fp = os.path.join(out_dir, fname)
        if os.path.exists(fp):
            with open(fp) as f:
                d = json.load(f)
            res[key] = d[key] if key in d else d

    # Merge E2 (e2a_rho0.0, 0.5, 1.0 + e2b_h0, h1)
    costs = op_costs_for_len(48)
    e2a = {}
    for r_str in ("0.0", "0.5", "1.0"):
        fp = os.path.join(out_dir, f"p0_e2a_rho{r_str}.json")
        if os.path.exists(fp):
            with open(fp) as f:
                e2a.update(json.load(f)["regimes"])
    h0_fp = os.path.join(out_dir, "p0_e2b_h0.json")
    h1_fp = os.path.join(out_dir, "p0_e2b_h1.json")
    e2b = {}
    if os.path.exists(h0_fp) and os.path.exists(h1_fp):
        with open(h0_fp) as f0, open(h1_fp) as f1:
            d0, d1 = json.load(f0), json.load(f1)
        all_3l = {}
        all_3l.update(d0["val_losses_3l"])
        all_3l.update(d1["val_losses_3l"])
        for reg_key, mp_archs in d0["mp_discovered"].items():
            lam = float(reg_key.split("lam=")[1])
            fe_table = {k: all_3l[k] + lam * float(np.mean([costs[op] for op in k.split("-")])) for k in all_3l}
            ranked = sorted(fe_table.items(), key=lambda kv: kv[1])
            best_arch, best_fe = ranked[0]
            homo_best_arch, homo_best_fe = next((k, v) for k, v in ranked if len(set(k.split("-"))) == 1)
            mp_fes = [fe_table[a] for a in mp_archs]
            mp_ranks = [next(i + 1 for i, (k, _) in enumerate(ranked) if k == a) for a in mp_archs]
            e2b[reg_key] = {
                "global_opt_arch": best_arch, "global_opt_fe": best_fe,
                "best_homo_arch": homo_best_arch, "best_homo_fe": homo_best_fe,
                "hybrid_beats_homo": best_fe < homo_best_fe - 1e-6,
                "top10_of_64": ranked[:10],
                "metaphase_archs": mp_archs, "metaphase_mean_exact_fe": float(np.mean(mp_fes)),
                "metaphase_mean_regret": float(np.mean(mp_fes) - best_fe), "metaphase_mean_rank": float(np.mean(mp_ranks)),
            }
    res["e2_exhaustive_enumeration"] = {"e2a_2layer_16": e2a, "e2b_3layer_64": e2b}

    # Merge E3 (5 rho shards)
    rhos = [0.0, 0.25, 0.5, 0.75, 1.0]
    e3_shards = []
    for r in rhos:
        fp = os.path.join(out_dir, f"p0_e3_rho{r}.json")
        if os.path.exists(fp):
            with open(fp) as f:
                e3_shards.append(json.load(f))
    if len(e3_shards) == 5:
        methods = ("metaphase", "fairnas", "spos", "darts960", "random_search")
        theory_grid = [sh["theory_row"] for sh in e3_shards]
        opt_fes = [v for sh in e3_shards for v in sh["opt_fe_row"]]
        nfe_flat = [v for sh in e3_shards for v in sh["row_nfe"]]
        m_summary = {}
        for mname in methods:
            grid = [sh["row_winners"][mname] for sh in e3_shards]
            fes = [v for sh in e3_shards for v in sh["row_fes"][mname]]
            matches = sum(int(w == t) for gr, tr in zip(grid, theory_grid) for w, t in zip(gr, tr))
            w_time = sum(sh["row_times_s"][mname] for sh in e3_shards)
            st_m = None
            if mname != "random_search":
                sc_flat = [v for sh in e3_shards for v in sh["row_scores"][mname]]
                st_m = block_perm_stats(nfe_flat, sc_flat, 30, n_perm=50000)
            m_summary[mname] = {
                "grid": grid,
                "matches": matches,
                "agreement": matches / 30.0,
                "mean_equilibrium_fe": float(np.mean(fes)),
                "mean_regret": float(np.mean(fes) - np.mean(opt_fes)),
                "wall_time_s": w_time,
                "alignment_stats": st_m,
            }
        res["e3_nas_baselines"] = {"theory_grid": theory_grid, "methods": m_summary}

    save_incremental(res, out_path)
    print(f"[Merged] Saved complete P0 results to {out_path} with keys={list(res.keys())}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["e4", "e6", "e3_row", "e2a_rho", "e2b_half", "merge"])
    parser.add_argument("--rho", type=float, default=0.0)
    parser.add_argument("--half", type=int, default=0)
    parser.add_argument("--out", type=str, default="results_gpu/shard_out.json")
    parser.add_argument("--out_dir", type=str, default="results_gpu")
    args = parser.parse_args()

    if args.mode == "merge":
        merge_all_shards(args.out_dir, args.out)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "e4":
        save_incremental({"e4_causal_trapping": run_e4_fixed(device)}, args.out)
    elif args.mode == "e6":
        save_incremental({"e6_thermo_hysteresis": run_e6_thermo_hysteresis(device)}, args.out)
    elif args.mode == "e3_row":
        save_incremental(run_e3_row(device, args.rho), args.out)
    elif args.mode == "e2a_rho":
        save_incremental(run_e2a_rho(device, args.rho), args.out)
    elif args.mode == "e2b_half":
        save_incremental(run_e2b_half(device, args.half), args.out)


if __name__ == "__main__":
    main()
