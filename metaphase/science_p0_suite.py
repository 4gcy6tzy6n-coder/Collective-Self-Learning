"""Science Main-Journal P0 Experimental Suite (E1-E6) for MetaPhase on RTX 4090.

Experiments:
  e1 : Prospective OOD phase diagram prediction (unseen rho/lambda & unseen N=96,192)
  e2 : Exhaustive discrete architecture enumeration (4^2=16 and 4^3=64 ground truth)
  e3 : Fair budget-matched NAS baselines (960-step DARTS, SPOS, FairNAS, Random, MetaPhase)
  e4 : Causal interventions on kinetic glass trapping (timescale sweep, rescue, induce)
  e5 : Measured physical CUDA latency & GPU power/energy (mJ/step) phase diagram
  e6 : Statistical mechanics validation (temperature scaling 1/T & lambda hysteresis loops)

Incremental JSON checkpointing after every completed experiment to `results_gpu/science_p0_results.json`.
"""

from __future__ import annotations

import argparse
import copy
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

from metaphase.models import MetaPhaseNet
from metaphase.trainer import adiabatic_schedule, build_optimizer


OPS4 = ("local_kernel", "ssm_linear", "fast_weight_ttt", "global_attn")
BASE_COSTS4 = {"local_kernel": 0.12, "ssm_linear": 0.22, "fast_weight_ttt": 0.35, "global_attn": 0.85}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def op_costs_for_len(seq_len: int, base_costs: Dict[str, float] = BASE_COSTS4) -> Dict[str, float]:
    attn_c = max(base_costs["global_attn"], (seq_len / 48.0) ** 1.15 * (base_costs["global_attn"] / 0.85))
    return {
        "local_kernel": base_costs["local_kernel"],
        "ssm_linear": base_costs["ssm_linear"],
        "fast_weight_ttt": base_costs["fast_weight_ttt"],
        "global_attn": float(attn_c),
    }


def generate_sequence_hybrid_v2(
    n_samples: int,
    seed: int,
    seq_len: int = 48,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Parameterized hybrid COPY/AR sequence generator preserving seq_len=48 layout exactly.

    Tokens:
      0       : PAD
      1       : BOS
      2       : DICT_SEP
      3       : QUERY_TOK
      4..31   : 28 possible keys
      32..63  : 32 possible values (also local arithmetic progression tokens)
    y_types:
      1 = local arithmetic tokens (short-range dependency)
      2 = key-value associative query target positions
    """
    cfg = {
        48: (6, 17),
        96: (12, 35),
        192: (20, 91),
    }
    if seq_len in cfg:
        n_kv, n_local = cfg[seq_len]
    else:
        n_kv = max(4, min(26, seq_len // 8))
        n_local = (seq_len + 1) - 2 - 5 * n_kv
        assert n_local >= 4, f"seq_len={seq_len} incompatible with n_kv={n_kv}"

    total = seq_len + 1
    assert 1 + 2 * n_kv + 1 + n_local + 3 * n_kv == total, (
        f"Length mismatch: 1+2*{n_kv}+1+{n_local}+3*{n_kv} != {total}"
    )

    rng = np.random.default_rng(seed)
    seqs = np.zeros((n_samples, total), dtype=np.int64)
    y_types = np.zeros((n_samples, seq_len), dtype=np.int64)

    for i in range(n_samples):
        seq = np.zeros(total, dtype=np.int64)
        yt = np.zeros(seq_len, dtype=np.int64)
        p = 0
        seq[p] = 1
        p += 1
        keys = rng.choice(np.arange(4, 32), size=n_kv, replace=False)
        vals = rng.integers(32, 64, size=n_kv)
        for k, v in zip(keys, vals):
            seq[p] = k
            seq[p + 1] = v
            p += 2
        seq[p] = 2
        p += 1

        s0 = int(rng.integers(32, 64))
        delta = int(rng.integers(1, 5))
        for j in range(n_local):
            seq[p] = 32 + ((s0 - 32 + j * delta) % 32)
            if j >= 2:
                yt[p - 1] = 1
            p += 1

        q_order = rng.permutation(n_kv)
        for q_idx in q_order:
            seq[p] = 3
            seq[p + 1] = keys[q_idx]
            seq[p + 2] = vals[q_idx]
            yt[p + 1] = 2
            p += 3
        assert p == total
        seqs[i] = seq
        y_types[i] = yt

    return torch.from_numpy(seqs[:, :-1]), torch.from_numpy(seqs[:, 1:]), torch.from_numpy(y_types)


def make_model(device: torch.device, max_len: int = 64, n_layers: int = 2, d_model: int = 64, n_heads: int = 4, d_ff: int = 128, fixed_op: Optional[str] = None) -> MetaPhaseNet:
    return MetaPhaseNet(
        vocab_size=64,
        out_dim=64,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        max_len=max_len,
        causal=True,
        n_bins=0,
        chunk_size=16,
        fixed_op=fixed_op,
        compile_fixed_submodules=True,
    ).to(device)


def eval_loss_rho(
    model: nn.Module,
    xb: torch.Tensor,
    yb: torch.Tensor,
    ytb: torch.Tensor,
    rho: float,
    forced_op: Optional[str] = None,
    forced_ops: Optional[List[Optional[str]]] = None,
) -> torch.Tensor:
    if forced_ops is not None:
        logits = model(xb, forced_ops=forced_ops).view(-1, 64)
    elif forced_op is not None:
        logits = model(xb, forced_op=forced_op).view(-1, 64)
    else:
        logits = model(xb).view(-1, 64)
    fy, ft = yb.view(-1), ytb.view(-1)
    ce = F.cross_entropy(logits, fy, reduction="none")
    m1 = (ft == 1).to(ce.dtype)
    m2 = (ft == 2).to(ce.dtype)
    loss_loc = (ce * m1).sum() / m1.sum().clamp(min=1.0)
    loss_mem = (ce * m2).sum() / m2.sum().clamp(min=1.0)
    return (1.0 - rho) * loss_loc + rho * loss_mem


def eval_pure_losses_split(
    model: nn.Module,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    yt_va: torch.Tensor,
    forced_op: Optional[str] = None,
    forced_ops: Optional[List[Optional[str]]] = None,
) -> Tuple[float, float]:
    """Return (loss_loc, loss_mem) separately without combining."""
    model.eval()
    with torch.no_grad():
        if forced_ops is not None:
            logits = model(x_va, forced_ops=forced_ops).view(-1, 64)
        elif forced_op is not None:
            logits = model(x_va, forced_op=forced_op).view(-1, 64)
        else:
            logits = model(x_va).view(-1, 64)
        fy, ft = y_va.view(-1), yt_va.view(-1)
        l_loc = float(F.cross_entropy(logits[ft == 1], fy[ft == 1]).item())
        l_mem = float(F.cross_entropy(logits[ft == 2], fy[ft == 2]).item())
    return l_loc, l_mem


def block_perm_stats(
    nfe_flat: List[float],
    score_flat: List[float],
    n_cells: int,
    k_ops: int = 4,
    n_perm: int = 25000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Within-cell block-permutation p-value and mean within-cell Spearman r."""
    x = np.asarray(nfe_flat, dtype=np.float64)
    y = np.asarray(score_flat, dtype=np.float64)
    x_mat = x.reshape(n_cells, k_ops)
    y_mat = y.reshape(n_cells, k_ops)

    sr = stats.spearmanr(x, y)
    pr = stats.pearsonr(x, y)

    cell_rs = []
    for i in range(n_cells):
        r = stats.spearmanr(x_mat[i], y_mat[i]).statistic
        cell_rs.append(0.0 if np.isnan(r) else float(r))
    mean_cell_r = float(np.mean(cell_rs))

    rx = np.apply_along_axis(lambda a: stats.rankdata(a, method="average"), 1, x_mat) - (k_ops + 1) / 2.0
    ry = np.apply_along_axis(lambda a: stats.rankdata(a, method="average"), 1, y_mat) - (k_ops + 1) / 2.0
    denom = np.linalg.norm(rx, axis=1) * np.linalg.norm(ry, axis=1)
    denom = np.where(denom == 0, 1.0, denom)

    all_perms = np.array(list(itertools.permutations(range(k_ops))), dtype=np.int64)
    rng = np.random.default_rng(seed)
    ge = 0
    bs = 5000
    cell_idx = np.arange(n_cells)[None, :, None]
    for st in range(0, n_perm, bs):
        cur = min(bs, n_perm - st)
        perms = all_perms[rng.integers(0, len(all_perms), size=(cur, n_cells))]
        ry_p = ry[cell_idx, perms]
        mc = np.mean(np.sum(ry_p * rx[None, :, :], axis=2) / denom[None, :], axis=1)
        ge += int(np.sum(mc >= mean_cell_r - 1e-12))

    return {
        "pooled_spearman_r": float(sr.statistic),
        "pooled_pearson_r": float(pr.statistic),
        "mean_within_cell_spearman_r": mean_cell_r,
        "block_perm_p_onesided": float((ge + 1) / (n_perm + 1)),
        "exceedances": ge,
        "n_perm": n_perm,
        "n_cells": n_cells,
    }


def save_incremental(results: Dict[str, Any], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


# ==============================================================================
# E1: PROSPECTIVE OUT-OF-DISTRIBUTION PHASE PREDICTION (ZERO CIRCULARITY)
# ==============================================================================


def run_e1_prospective_ood(device: torch.device, seeds: List[int] = [42, 101, 202]) -> Dict[str, Any]:
    print("\n=== E1: Prospective OOD Phase Diagram Prediction (Zero Circularity) ===")
    t_start = time.perf_counter()

    # Anchor dataset ONLY for calibration at rho in {0.0, 0.5, 1.0}, N=48
    x_cal_tr, y_cal_tr, yt_cal_tr = generate_sequence_hybrid_v2(6000, seed=1077, seq_len=48)
    x_cal_va, y_cal_va, yt_cal_va = generate_sequence_hybrid_v2(512, seed=1088, seq_len=48)
    x_cal_tr, y_cal_tr, yt_cal_tr = x_cal_tr.to(device), y_cal_tr.to(device), yt_cal_tr.to(device)
    x_cal_va, y_cal_va, yt_cal_va = x_cal_va.to(device), y_cal_va.to(device), yt_cal_va.to(device)

    anchor_rhos = [0.0, 0.5, 1.0]
    anchor_losses: Dict[float, Dict[str, float]] = {r: {} for r in anchor_rhos}
    for r in anchor_rhos:
        for op in OPS4:
            vals = []
            for s in seeds:
                set_seed(s)
                m = make_model(device, max_len=64, fixed_op=op)
                opt = build_optimizer(m, base_lr=4e-3, arch_lr=0.0)
                for _ in range(450):
                    idx = torch.randint(0, len(x_cal_tr), (128,), device=device)
                    m.train()
                    opt.zero_grad(set_to_none=True)
                    loss = eval_loss_rho(m, x_cal_tr[idx], y_cal_tr[idx], yt_cal_tr[idx], r)
                    loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                m.eval()
                with torch.no_grad():
                    vl = float(eval_loss_rho(m, x_cal_va, y_cal_va, yt_cal_va, r).item())
                vals.append(vl)
            anchor_losses[r][op] = float(np.mean(vals))
        print(f"  [E1 Anchor Calib N=48 rho={r:.2f}] " + " | ".join(f"{op}={anchor_losses[r][op]:.4f}" for op in OPS4))

    def predict_loss_2anchor(rho: float, op: str) -> float:
        return (1.0 - rho) * anchor_losses[0.0][op] + rho * anchor_losses[1.0][op]

    def predict_loss_3anchor(rho: float, op: str) -> float:
        if rho <= 0.5:
            w = rho / 0.5
            return (1.0 - w) * anchor_losses[0.0][op] + w * anchor_losses[0.5][op]
        w = (rho - 0.5) / 0.5
        return (1.0 - w) * anchor_losses[0.5][op] + w * anchor_losses[1.0][op]

    # Test 1A: Unseen (rho, lambda) grid at N=48 on brand-new independent datasets (seeds 5077/5088)
    unseen_rhos = [0.125, 0.375, 0.625, 0.875]
    unseen_lambdas = [0.10, 0.40, 0.90, 1.60, 2.50]
    x_un_tr, y_un_tr, yt_un_tr = generate_sequence_hybrid_v2(6000, seed=5077, seq_len=48)
    x_un_va, y_un_va, yt_un_va = generate_sequence_hybrid_v2(512, seed=5088, seq_len=48)
    x_un_tr, y_un_tr, yt_un_tr = x_un_tr.to(device), y_un_tr.to(device), yt_un_tr.to(device)
    x_un_va, y_un_va, yt_un_va = x_un_va.to(device), y_un_va.to(device), yt_un_va.to(device)

    costs48 = op_costs_for_len(48)
    ind_gt_losses_48: Dict[str, Dict[str, float]] = {str(r): {} for r in unseen_rhos}
    warmup_unseen: Dict[Tuple[float, int], Dict[str, Any]] = {}
    m_tmpl48 = make_model(device, max_len=64)

    for r in unseen_rhos:
        # Independent ground-truth pure models from scratch
        for op in OPS4:
            vals = []
            for s in seeds:
                set_seed(s + 200)
                m = make_model(device, max_len=64, fixed_op=op)
                opt = build_optimizer(m, base_lr=4e-3, arch_lr=0.0)
                for _ in range(450):
                    idx = torch.randint(0, len(x_un_tr), (128,), device=device)
                    m.train()
                    opt.zero_grad(set_to_none=True)
                    loss = eval_loss_rho(m, x_un_tr[idx], y_un_tr[idx], yt_un_tr[idx], r)
                    loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                m.eval()
                with torch.no_grad():
                    vals.append(float(eval_loss_rho(m, x_un_va, y_un_va, yt_un_va, r).item()))
            ind_gt_losses_48[str(r)][op] = float(np.mean(vals))

        # Independent MetaPhase decoupled training from scratch on unseen dataset
        for s in seeds:
            set_seed(s + 300)
            m = copy.deepcopy(m_tmpl48)
            opt = build_optimizer(m, base_lr=4e-3, arch_lr=0.0)
            for st in range(720):
                idx = torch.randint(0, len(x_un_tr), (128,), device=device)
                m.train()
                opt.zero_grad(set_to_none=True)
                loss = eval_loss_rho(m, x_un_tr[idx], y_un_tr[idx], yt_un_tr[idx], r, forced_op=OPS4[st % 4])
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            warmup_unseen[(r, s)] = copy.deepcopy(m.state_dict())

    pred2_grid, pred3_grid, gt_grid, meta_grid = [], [], [], []
    nfe_pred2_flat, nfe_pred3_flat, gt_nfe_flat, meta_logits_flat = [], [], [], []
    match_p2_gt = match_p3_gt = match_p2_meta = match_p3_meta = match_meta_gt = 0
    total_1a = len(unseen_rhos) * len(unseen_lambdas)

    for r in unseen_rhos:
        row_p2, row_p3, row_gt, row_m = [], [], [], []
        for lam in unseen_lambdas:
            fe_p2 = np.array([predict_loss_2anchor(r, op) + lam * costs48[op] for op in OPS4])
            fe_p3 = np.array([predict_loss_3anchor(r, op) + lam * costs48[op] for op in OPS4])
            fe_gt = np.array([ind_gt_losses_48[str(r)][op] + lam * costs48[op] for op in OPS4])
            w_p2 = OPS4[int(np.argmin(fe_p2))]
            w_p3 = OPS4[int(np.argmin(fe_p3))]
            w_gt = OPS4[int(np.argmin(fe_gt))]

            seed_logits = []
            for s in seeds:
                set_seed(s + 900)
                m = copy.deepcopy(m_tmpl48)
                m.load_state_dict(warmup_unseen[(r, s)])
                m.eval()
                logits = torch.zeros(4, device=device, requires_grad=True)
                a_opt = torch.optim.Adam([logits], lr=0.12)
                baseline = None
                T_ent = 0.15
                for _ in range(240):
                    probs = F.softmax(logits, dim=0)
                    k = int(torch.distributions.Categorical(probs).sample().item())
                    idx = torch.randint(0, len(x_un_tr), (128,), device=device)
                    with torch.no_grad():
                        tv = float(eval_loss_rho(m, x_un_tr[idx], y_un_tr[idx], yt_un_tr[idx], r, forced_op=OPS4[k]).item())
                        fe_val = tv + lam * costs48[OPS4[k]]
                    baseline = fe_val if baseline is None else 0.85 * baseline + 0.15 * fe_val
                    a_opt.zero_grad(set_to_none=True)
                    ent = -(probs * torch.log(probs + 1e-8)).sum()
                    ((fe_val - baseline) * torch.log(probs[k] + 1e-8) - T_ent * ent).backward()
                    a_opt.step()
                lg = logits.detach().cpu().numpy()
                seed_logits.append(lg - np.mean(lg))
            mean_lg = np.mean(seed_logits, axis=0)
            w_meta = OPS4[int(np.argmax(mean_lg))]

            row_p2.append(w_p2)
            row_p3.append(w_p3)
            row_gt.append(w_gt)
            row_m.append(w_meta)
            match_p2_gt += int(w_p2 == w_gt)
            match_p3_gt += int(w_p3 == w_gt)
            match_p2_meta += int(w_p2 == w_meta)
            match_p3_meta += int(w_p3 == w_meta)
            match_meta_gt += int(w_meta == w_gt)

            nfe_pred2_flat.extend(((-fe_p2) - np.mean(-fe_p2)).tolist())
            nfe_pred3_flat.extend(((-fe_p3) - np.mean(-fe_p3)).tolist())
            gt_nfe_flat.extend(((-fe_gt) - np.mean(-fe_gt)).tolist())
            meta_logits_flat.extend(mean_lg.tolist())

        pred2_grid.append(row_p2)
        pred3_grid.append(row_p3)
        gt_grid.append(row_gt)
        meta_grid.append(row_m)
        print(f"  [E1A unseen rho={r:.3f}] Frozen3={row_p3} | IndGT={row_gt} | IndMeta={row_m}")

    stats_p3_meta = block_perm_stats(nfe_pred3_flat, meta_logits_flat, total_1a, n_perm=50000)
    stats_p3_gt = block_perm_stats(nfe_pred3_flat, gt_nfe_flat, total_1a, n_perm=50000)
    print(f"  [E1A Summary] Frozen3 vs IndGT={match_p3_gt}/{total_1a} ({match_p3_gt/total_1a*100:.1f}%) | Frozen3 vs IndMeta={match_p3_meta}/{total_1a} ({match_p3_meta/total_1a*100:.1f}%) | cell_r={stats_p3_meta['mean_within_cell_spearman_r']:.3f}, p_perm={stats_p3_meta['block_perm_p_onesided']:.2e}")

    # Test 1B: Zero-Shot Sequence Length Extrapolation to unseen N=96 and N=192
    len_rhos = [0.25, 0.50, 0.75, 1.00]
    len_lambdas = [0.0, 0.25, 0.60, 1.20]
    len_results: Dict[str, Any] = {}

    for seq_len in (96, 192):
        costsN = op_costs_for_len(seq_len)
        x_ntr, y_ntr, yt_ntr = generate_sequence_hybrid_v2(4000, seed=7000 + seq_len, seq_len=seq_len)
        x_nva, y_nva, yt_nva = generate_sequence_hybrid_v2(512, seed=8000 + seq_len, seq_len=seq_len)
        x_ntr, y_ntr, yt_ntr = x_ntr.to(device), y_ntr.to(device), yt_ntr.to(device)
        x_nva, y_nva, yt_nva = x_nva.to(device), y_nva.to(device), yt_nva.to(device)
        bs_n = 96 if seq_len == 96 else 64

        ind_losses_N: Dict[str, Dict[str, float]] = {str(r): {} for r in len_rhos}
        warmup_N: Dict[Tuple[float, int], Dict[str, Any]] = {}
        m_tmplN = make_model(device, max_len=256)

        for r in len_rhos:
            for op in OPS4:
                vals = []
                for s in seeds[:2]:
                    set_seed(s + seq_len)
                    m = make_model(device, max_len=256, fixed_op=op)
                    opt = build_optimizer(m, base_lr=4e-3, arch_lr=0.0)
                    for _ in range(450):
                        idx = torch.randint(0, len(x_ntr), (bs_n,), device=device)
                        m.train()
                        opt.zero_grad(set_to_none=True)
                        loss = eval_loss_rho(m, x_ntr[idx], y_ntr[idx], yt_ntr[idx], r)
                        loss.backward()
                        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                        opt.step()
                    m.eval()
                    with torch.no_grad():
                        vals.append(float(eval_loss_rho(m, x_nva, y_nva, yt_nva, r).item()))
                ind_losses_N[str(r)][op] = float(np.mean(vals))

            for s in seeds[:2]:
                set_seed(s + seq_len + 100)
                m = copy.deepcopy(m_tmplN)
                opt = build_optimizer(m, base_lr=4e-3, arch_lr=0.0)
                for st in range(500):
                    idx = torch.randint(0, len(x_ntr), (bs_n,), device=device)
                    m.train()
                    opt.zero_grad(set_to_none=True)
                    loss = eval_loss_rho(m, x_ntr[idx], y_ntr[idx], yt_ntr[idx], r, forced_op=OPS4[st % 4])
                    loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                warmup_N[(r, s)] = copy.deepcopy(m.state_dict())

        p_grid, gt_n_grid, meta_n_grid = [], [], []
        nfe_p_flat, lg_m_flat = [], []
        m_p_gt = m_p_meta = 0
        totN = len(len_rhos) * len(len_lambdas)
        for r in len_rhos:
            rp, rg, rm = [], [], []
            for lam in len_lambdas:
                fe_pred = np.array([predict_loss_3anchor(r, op) + lam * costsN[op] for op in OPS4])
                fe_gtn = np.array([ind_losses_N[str(r)][op] + lam * costsN[op] for op in OPS4])
                wp = OPS4[int(np.argmin(fe_pred))]
                wg = OPS4[int(np.argmin(fe_gtn))]

                s_lgs = []
                for s in seeds[:2]:
                    set_seed(s + 950)
                    m = copy.deepcopy(m_tmplN)
                    m.load_state_dict(warmup_N[(r, s)])
                    m.eval()
                    logits = torch.zeros(4, device=device, requires_grad=True)
                    a_opt = torch.optim.Adam([logits], lr=0.12)
                    baseline = None
                    for _ in range(180):
                        probs = F.softmax(logits, dim=0)
                        k = int(torch.distributions.Categorical(probs).sample().item())
                        idx = torch.randint(0, len(x_ntr), (bs_n,), device=device)
                        with torch.no_grad():
                            tv = float(eval_loss_rho(m, x_ntr[idx], y_ntr[idx], yt_ntr[idx], r, forced_op=OPS4[k]).item())
                            fe_val = tv + lam * costsN[OPS4[k]]
                        baseline = fe_val if baseline is None else 0.85 * baseline + 0.15 * fe_val
                        a_opt.zero_grad(set_to_none=True)
                        ent = -(probs * torch.log(probs + 1e-8)).sum()
                        ((fe_val - baseline) * torch.log(probs[k] + 1e-8) - 0.15 * ent).backward()
                        a_opt.step()
                    lg = logits.detach().cpu().numpy()
                    s_lgs.append(lg - np.mean(lg))
                mlg = np.mean(s_lgs, axis=0)
                wm = OPS4[int(np.argmax(mlg))]
                rp.append(wp); rg.append(wg); rm.append(wm)
                m_p_gt += int(wp == wg)
                m_p_meta += int(wp == wm)
                nfe_p_flat.extend(((-fe_pred) - np.mean(-fe_pred)).tolist())
                lg_m_flat.extend(mlg.tolist())
            p_grid.append(rp); gt_n_grid.append(rg); meta_n_grid.append(rm)
            print(f"  [E1B N={seq_len} rho={r:.2f}] PredFrom48={rp} | IndGT={rg} | Meta={rm}")

        stN = block_perm_stats(nfe_p_flat, lg_m_flat, totN, n_perm=50000)
        print(f"  [E1B N={seq_len} Summary] PredFrom48 vs IndGT={m_p_gt}/{totN} ({m_p_gt/totN*100:.1f}%) | vs Meta={m_p_meta}/{totN} ({m_p_meta/totN*100:.1f}%) | cell_r={stN['mean_within_cell_spearman_r']:.3f}")
        len_results[str(seq_len)] = {
            "seq_len": seq_len,
            "costs": costsN,
            "rhos": len_rhos,
            "lambdas": len_lambdas,
            "ind_gt_losses": ind_losses_N,
            "pred_grid": p_grid,
            "ind_gt_grid": gt_n_grid,
            "ind_meta_grid": meta_n_grid,
            "pred_vs_gt_acc": m_p_gt / totN,
            "pred_vs_meta_acc": m_p_meta / totN,
            "stats_pred_vs_meta": stN,
        }

    return {
        "anchor_losses_n48": anchor_losses,
        "test_1a_unseen_grid": {
            "unseen_rhos": unseen_rhos,
            "unseen_lambdas": unseen_lambdas,
            "ind_gt_losses": ind_gt_losses_48,
            "pred_2anchor_grid": pred2_grid,
            "pred_3anchor_grid": pred3_grid,
            "ind_gt_grid": gt_grid,
            "ind_meta_grid": meta_grid,
            "pred2_vs_gt_acc": match_p2_gt / total_1a,
            "pred3_vs_gt_acc": match_p3_gt / total_1a,
            "pred2_vs_meta_acc": match_p2_meta / total_1a,
            "pred3_vs_meta_acc": match_p3_meta / total_1a,
            "meta_vs_gt_acc": match_meta_gt / total_1a,
            "stats_pred3_vs_meta": stats_p3_meta,
            "stats_pred3_vs_gt": stats_p3_gt,
        },
        "test_1b_unseen_lengths": len_results,
        "wall_time_s": time.perf_counter() - t_start,
    }


# ==============================================================================
# E2: EXHAUSTIVE ARCHITECTURE-SPACE ENUMERATION (4^2=16 AND 4^3=64)
# ==============================================================================


def run_per_layer_metaphase(
    device: torch.device,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    yt_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    yt_va: torch.Tensor,
    rho: float,
    lam: float,
    n_layers: int,
    seed: int,
    warmup_steps: int = 480,
    search_steps: int = 240,
    ft_steps: int = 180,
) -> Dict[str, Any]:
    set_seed(seed)
    costs = op_costs_for_len(48)
    c_list = [costs[op] for op in OPS4]
    m = make_model(device, max_len=64, n_layers=n_layers)
    opt = build_optimizer(m, base_lr=4e-3, arch_lr=0.0)

    # Stage 1: Uniform per-layer path warmup
    for st in range(warmup_steps):
        idx = torch.randint(0, len(x_tr), (128,), device=device)
        f_ops = [OPS4[(st + l) % 4] for l in range(n_layers)]
        m.train()
        opt.zero_grad(set_to_none=True)
        loss = eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], rho, forced_ops=f_ops)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

    # Stage 2: Per-layer discrete REINFORCE holding warmup weights adiabatic or light co-adaptation
    arch_logits = [torch.zeros(4, device=device, requires_grad=True) for _ in range(n_layers)]
    a_opt = torch.optim.Adam(arch_logits, lr=0.14)
    baseline = None
    m.eval()
    for s in range(search_steps):
        tau = 0.6 - 0.45 * (s / max(search_steps - 1, 1))
        chosen_idx = []
        chosen_ops = []
        log_probs = []
        ents = []
        for l in range(n_layers):
            probs = F.softmax(arch_logits[l] / max(tau, 0.1), dim=0)
            dist = torch.distributions.Categorical(probs)
            k = dist.sample()
            ki = int(k.item())
            chosen_idx.append(ki)
            chosen_ops.append(OPS4[ki])
            log_probs.append(dist.log_prob(k))
            ents.append(-(probs * torch.log(probs + 1e-8)).sum())

        idx = torch.randint(0, len(x_tr), (128,), device=device)
        with torch.no_grad():
            lv = float(eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], rho, forced_ops=chosen_ops).item())
            cv = float(np.mean([c_list[i] for i in chosen_idx]))
            fe = lv + lam * cv
        baseline = fe if baseline is None else 0.85 * baseline + 0.15 * fe
        a_opt.zero_grad(set_to_none=True)
        loss_a = (fe - baseline) * torch.stack(log_probs).sum() - 0.12 * torch.stack(ents).mean()
        loss_a.backward()
        a_opt.step()

    winners = [OPS4[int(torch.argmax(lg).item())] for lg in arch_logits]

    # Stage 3: Compile & fine-tune chosen discrete winners
    with torch.no_grad():
        for l, w in zip(m.layers, winners):
            op_idx = OPS4.index(w)
            l.op_bank.logits.fill_(-50.0)
            l.op_bank.logits[op_idx] = 50.0
    m.compile_full()
    opt_ft = build_optimizer(m, base_lr=2.5e-3, arch_lr=0.0)
    for _ in range(ft_steps):
        idx = torch.randint(0, len(x_tr), (128,), device=device)
        m.train()
        opt_ft.zero_grad(set_to_none=True)
        loss = eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], rho)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt_ft.step()

    m.eval()
    with torch.no_grad():
        val_loss = float(eval_loss_rho(m, x_va, y_va, yt_va, rho).item())
    mean_cost = float(np.mean([costs[w] for w in winners]))
    return {"winners": winners, "val_loss": val_loss, "cost": mean_cost, "free_energy": val_loss + lam * mean_cost}


def run_e2_exhaustive_enumeration(device: torch.device) -> Dict[str, Any]:
    print("\n=== E2: Exhaustive Discrete Architecture Enumeration (4^2=16 and 4^3=64) ===")
    t_start = time.perf_counter()
    x_tr, y_tr, yt_tr = generate_sequence_hybrid_v2(6000, seed=2077, seq_len=48)
    x_va, y_va, yt_va = generate_sequence_hybrid_v2(512, seed=2088, seq_len=48)
    x_tr, y_tr, yt_tr = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
    x_va, y_va, yt_va = x_va.to(device), y_va.to(device), yt_va.to(device)
    costs = op_costs_for_len(48)

    # --- E2A: All 4^2 = 16 combinations across 4 regimes (3 seeds) ---
    combos2 = list(itertools.product(OPS4, repeat=2))
    rhos2 = [0.0, 0.5, 1.0]
    seeds3 = [42, 101, 202]
    val_losses_2l: Dict[str, Dict[str, float]] = {str(r): {} for r in rhos2}

    for r in rhos2:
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
                    m.train()
                    opt.zero_grad(set_to_none=True)
                    loss = eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], r)
                    loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                m.eval()
                with torch.no_grad():
                    s_vals.append(float(eval_loss_rho(m, x_va, y_va, yt_va, r).item()))
            val_losses_2l[str(r)][key] = float(np.mean(s_vals))
        print(f"  [E2A 16-arch exhaust rho={r:.1f}] best_raw_loss={min(val_losses_2l[str(r)].values()):.4f}")

    regimes2 = [(0.0, 0.0), (0.5, 0.6), (1.0, 0.0), (1.0, 1.2)]
    e2a_summary = {}
    for r, lam in regimes2:
        fe_table = {}
        for arch in combos2:
            key = "-".join(arch)
            c_arch = float(np.mean([costs[op] for op in arch]))
            fe_table[key] = val_losses_2l[str(r)][key] + lam * c_arch
        ranked = sorted(fe_table.items(), key=lambda kv: kv[1])
        best_arch, best_fe = ranked[0]
        homo_ranked = [(k, v) for k, v in ranked if k.split("-")[0] == k.split("-")[1]]
        best_homo_arch, best_homo_fe = homo_ranked[0]

        # Run per-layer MetaPhase (3 seeds)
        mp_runs = [
            run_per_layer_metaphase(device, x_tr, y_tr, yt_tr, x_va, y_va, yt_va, r, lam, n_layers=2, seed=s)
            for s in seeds3
        ]
        mp_archs = ["-".join(run["winners"]) for run in mp_runs]
        mp_exact_fes = [fe_table[a] for a in mp_archs]
        mp_ranks = [next(i + 1 for i, (k, _) in enumerate(ranked) if k == a) for a in mp_archs]

        # Run Coupled DARTS (900 steps, 3 seeds)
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
                mc.train()
                opt_c.zero_grad(set_to_none=True)
                tl = eval_loss_rho(mc, x_tr[idx], y_tr[idx], yt_tr[idx], r)
                tau_c, lam_c = adiabatic_schedule(st, 900, target_lambda=lam, warmup_frac=0.50)
                mc.set_temperature(tau_c)
                loss_c = tl + (lam_c * mc.expected_metabolic_cost(48) if lam_c > 0 else 0.0)
                loss_c.backward()
                nn.utils.clip_grad_norm_(mc.parameters(), 1.0)
                opt_c.step()
            da = "-".join(OPS4[int(torch.argmax(l.op_bank.logits[:4]).item())] for l in mc.layers)
            darts_archs.append(da)
        darts_exact_fes = [fe_table[a] for a in darts_archs]
        darts_ranks = [next(i + 1 for i, (k, _) in enumerate(ranked) if k == a) for a in darts_archs]

        reg_key = f"rho={r}_lam={lam}"
        e2a_summary[reg_key] = {
            "global_opt_arch": best_arch,
            "global_opt_fe": best_fe,
            "best_homo_arch": best_homo_arch,
            "best_homo_fe": best_homo_fe,
            "hybrid_beats_homo": best_fe < best_homo_fe - 1e-6,
            "ranked_all_16": ranked,
            "metaphase_archs": mp_archs,
            "metaphase_mean_exact_fe": float(np.mean(mp_exact_fes)),
            "metaphase_mean_regret": float(np.mean(mp_exact_fes) - best_fe),
            "metaphase_mean_rank": float(np.mean(mp_ranks)),
            "darts900_archs": darts_archs,
            "darts900_mean_exact_fe": float(np.mean(darts_exact_fes)),
            "darts900_mean_regret": float(np.mean(darts_exact_fes) - best_fe),
            "darts900_mean_rank": float(np.mean(darts_ranks)),
        }
        print(
            f"  [E2A {reg_key}] GlobalOpt={best_arch} ({best_fe:.4f}) | "
            f"MetaPhase rank={np.mean(mp_ranks):.1f}/16 regret={np.mean(mp_exact_fes)-best_fe:.4f} ({mp_archs}) | "
            f"DARTS900 rank={np.mean(darts_ranks):.1f}/16 regret={np.mean(darts_exact_fes)-best_fe:.4f}"
        )

    # --- E2B: All 4^3 = 64 combinations (3 layers, 2 seeds, 400 steps) on multi-skill rho = 0.75 ---
    combos3 = list(itertools.product(OPS4, repeat=3))
    rhos3 = [0.75]
    seeds2 = [42, 101]
    val_losses_3l: Dict[str, Dict[str, float]] = {str(r): {} for r in rhos3}

    for r in rhos3:
        for arch in combos3:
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
                    m.train()
                    opt.zero_grad(set_to_none=True)
                    loss = eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], r)
                    loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                m.eval()
                with torch.no_grad():
                    s_vals.append(float(eval_loss_rho(m, x_va, y_va, yt_va, r).item()))
            val_losses_3l[str(r)][key] = float(np.mean(s_vals))
        print(f"  [E2B 64-arch exhaust rho={r:.2f}] best_raw_loss={min(val_losses_3l[str(r)].values()):.4f}")

    regimes3 = [(0.75, 0.25), (0.75, 0.60)]
    e2b_summary = {}
    for r, lam in regimes3:
        fe_table = {
            "-".join(arch): val_losses_3l[str(r)]["-".join(arch)] + lam * float(np.mean([costs[op] for op in arch]))
            for arch in combos3
        }
        ranked = sorted(fe_table.items(), key=lambda kv: kv[1])
        best_arch, best_fe = ranked[0]
        homo_best_arch, homo_best_fe = next((k, v) for k, v in ranked if len(set(k.split("-"))) == 1)
        mp_runs = [
            run_per_layer_metaphase(device, x_tr, y_tr, yt_tr, x_va, y_va, yt_va, r, lam, n_layers=3, seed=s, warmup_steps=450, search_steps=200, ft_steps=150)
            for s in seeds2
        ]
        mp_archs = ["-".join(run["winners"]) for run in mp_runs]
        mp_fes = [fe_table[a] for a in mp_archs]
        mp_ranks = [next(i + 1 for i, (k, _) in enumerate(ranked) if k == a) for a in mp_archs]

        reg_key = f"rho={r}_lam={lam}"
        e2b_summary[reg_key] = {
            "global_opt_arch": best_arch,
            "global_opt_fe": best_fe,
            "best_homo_arch": homo_best_arch,
            "best_homo_fe": homo_best_fe,
            "hybrid_beats_homo": best_fe < homo_best_fe - 1e-6,
            "top10_of_64": ranked[:10],
            "metaphase_archs": mp_archs,
            "metaphase_mean_exact_fe": float(np.mean(mp_fes)),
            "metaphase_mean_regret": float(np.mean(mp_fes) - best_fe),
            "metaphase_mean_rank": float(np.mean(mp_ranks)),
        }
        print(f"  [E2B {reg_key}] GlobalOpt64={best_arch} ({best_fe:.4f}, best_homo={homo_best_arch}:{homo_best_fe:.4f}) | MetaPhase rank={np.mean(mp_ranks):.1f}/64 ({mp_archs})")

    return {"e2a_2layer_16": e2a_summary, "e2b_3layer_64": e2b_summary, "wall_time_s": time.perf_counter() - t_start}


# ==============================================================================
# E3: FAIR BUDGET-MATCHED NAS BASELINES (EQUAL 960 STEPS)
# ==============================================================================


def run_e3_nas_baselines(device: torch.device, seeds: List[int] = [42, 101, 202]) -> Dict[str, Any]:
    print("\n=== E3: Fair Budget-Matched 960-Step NAS Comparison on 5x6 Phase Grid ===")
    t_start = time.perf_counter()
    x_tr, y_tr, yt_tr = generate_sequence_hybrid_v2(6000, seed=77, seq_len=48)
    x_va, y_va, yt_va = generate_sequence_hybrid_v2(512, seed=88, seq_len=48)
    x_tr, y_tr, yt_tr = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
    x_va, y_va, yt_va = x_va.to(device), y_va.to(device), yt_va.to(device)

    rhos = [0.0, 0.25, 0.50, 0.75, 1.0]
    lambdas = [0.0, 0.25, 0.60, 1.20, 2.00, 3.20]
    costs = op_costs_for_len(48)
    m_tmpl = make_model(device, max_len=64, n_layers=2)

    # Pre-train SPOS (random uniform single-path 720 steps) and FairNAS/MetaPhase (strict cyclic 720 steps) per rho & seed
    spos_ckpts: Dict[Tuple[float, int], Dict[str, Any]] = {}
    fair_ckpts: Dict[Tuple[float, int], Dict[str, Any]] = {}
    pure_losses: Dict[str, Dict[str, float]] = {op: {} for op in OPS4}
    random_search_losses: Dict[float, Dict[str, float]] = {r: {} for r in rhos}

    warmup_times = {"spos": 0.0, "fair": 0.0, "random": 0.0}

    for r in rhos:
        calib_acc = {op: [] for op in OPS4}
        rs_acc = {op: [] for op in OPS4}
        for s in seeds:
            # SPOS random single-path 720 steps
            t0 = time.perf_counter()
            set_seed(s)
            ms = copy.deepcopy(m_tmpl)
            opts = build_optimizer(ms, base_lr=4e-3, arch_lr=0.0)
            for _ in range(720):
                idx = torch.randint(0, len(x_tr), (128,), device=device)
                ms.train(); opts.zero_grad(set_to_none=True)
                op = OPS4[random.randrange(4)]
                loss = eval_loss_rho(ms, x_tr[idx], y_tr[idx], yt_tr[idx], r, forced_op=op)
                loss.backward(); nn.utils.clip_grad_norm_(ms.parameters(), 1.0); opts.step()
            sync_cuda(device)
            warmup_times["spos"] += time.perf_counter() - t0
            spos_ckpts[(r, s)] = copy.deepcopy(ms.state_dict())

            # FairNAS / MetaPhase strict cyclic single-path 720 steps
            t0 = time.perf_counter()
            set_seed(s)
            mf = copy.deepcopy(m_tmpl)
            optf = build_optimizer(mf, base_lr=4e-3, arch_lr=0.0)
            for st in range(720):
                idx = torch.randint(0, len(x_tr), (128,), device=device)
                mf.train(); optf.zero_grad(set_to_none=True)
                loss = eval_loss_rho(mf, x_tr[idx], y_tr[idx], yt_tr[idx], r, forced_op=OPS4[st % 4])
                loss.backward(); nn.utils.clip_grad_norm_(mf.parameters(), 1.0); optf.step()
            sync_cuda(device)
            warmup_times["fair"] += time.perf_counter() - t0
            fair_ckpts[(r, s)] = copy.deepcopy(mf.state_dict())

            mf.eval()
            with torch.no_grad():
                for op in OPS4:
                    calib_acc[op].append(float(eval_loss_rho(mf, x_va, y_va, yt_va, r, forced_op=op).item()))

            # Random Search budget-matched: 4 ops x 240 steps = 960 total steps per seed
            t0 = time.perf_counter()
            for op in OPS4:
                set_seed(s)
                mr = make_model(device, max_len=64, fixed_op=op)
                optr = build_optimizer(mr, base_lr=4e-3, arch_lr=0.0)
                for _ in range(240):
                    idx = torch.randint(0, len(x_tr), (128,), device=device)
                    mr.train(); optr.zero_grad(set_to_none=True)
                    loss = eval_loss_rho(mr, x_tr[idx], y_tr[idx], yt_tr[idx], r)
                    loss.backward(); nn.utils.clip_grad_norm_(mr.parameters(), 1.0); optr.step()
                mr.eval()
                with torch.no_grad():
                    rs_acc[op].append(float(eval_loss_rho(mr, x_va, y_va, yt_va, r).item()))
            sync_cuda(device)
            warmup_times["random"] += time.perf_counter() - t0

        for op in OPS4:
            pure_losses[op][str(r)] = float(np.mean(calib_acc[op]))
            random_search_losses[r][op] = float(np.mean(rs_acc[op]))

    # Evaluate all 5 methods across 30 cells
    methods = ("metaphase", "fairnas", "spos", "darts960", "random_search")
    grids: Dict[str, List[List[str]]] = {m: [] for m in methods}
    theory_grid: List[List[str]] = []
    matches = {m: 0 for m in methods}
    fe_totals = {m: [] for m in methods}
    method_times = {"metaphase": warmup_times["fair"], "fairnas": warmup_times["fair"], "spos": warmup_times["spos"], "darts960": 0.0, "random_search": warmup_times["random"]}
    scores_flat = {m: [] for m in ("metaphase", "fairnas", "spos", "darts960")}
    nfe_flat: List[float] = []

    for r in rhos:
        t_row = []
        m_rows = {m: [] for m in methods}
        for lam in lambdas:
            fe_vec = np.array([pure_losses[op][str(r)] + lam * costs[op] for op in OPS4])
            th_win = OPS4[int(np.argmin(fe_vec))]
            t_row.append(th_win)
            nfe_c = ((-fe_vec) - np.mean(-fe_vec)).tolist()
            nfe_flat.extend(nfe_c)
            fe_map = {op: float(fe_vec[i]) for i, op in enumerate(OPS4)}

            # 1) MetaPhase (240 REINFORCE steps)
            t0 = time.perf_counter()
            mp_lgs = []
            for s in seeds:
                set_seed(s + 700)
                m = copy.deepcopy(m_tmpl); m.load_state_dict(fair_ckpts[(r, s)]); m.eval()
                logits = torch.zeros(4, device=device, requires_grad=True)
                a_opt = torch.optim.Adam([logits], lr=0.12)
                baseline = None
                for _ in range(240):
                    probs = F.softmax(logits, dim=0)
                    k = int(torch.distributions.Categorical(probs).sample().item())
                    idx = torch.randint(0, len(x_tr), (128,), device=device)
                    with torch.no_grad():
                        tv = float(eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], r, forced_op=OPS4[k]).item())
                        fe_val = tv + lam * costs[OPS4[k]]
                    baseline = fe_val if baseline is None else 0.85 * baseline + 0.15 * fe_val
                    a_opt.zero_grad(set_to_none=True)
                    ent = -(probs * torch.log(probs + 1e-8)).sum()
                    ((fe_val - baseline) * torch.log(probs[k] + 1e-8) - 0.15 * ent).backward()
                    a_opt.step()
                lg = logits.detach().cpu().numpy()
                mp_lgs.append(lg - np.mean(lg))
            sync_cuda(device)
            method_times["metaphase"] += time.perf_counter() - t0
            mean_mp = np.mean(mp_lgs, axis=0)
            w_mp = OPS4[int(np.argmax(mean_mp))]
            scores_flat["metaphase"].extend(mean_mp.tolist())

            # 2) FairNAS (240 cyclic validation evaluations = 60 cycles x 4 ops)
            t0 = time.perf_counter()
            fn_scores = []
            for s in seeds:
                m = copy.deepcopy(m_tmpl); m.load_state_dict(fair_ckpts[(r, s)]); m.eval()
                acc = np.zeros(4, dtype=np.float64)
                with torch.no_grad():
                    for st in range(240):
                        k = st % 4
                        idx = torch.randint(0, len(x_tr), (128,), device=device)
                        tv = float(eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], r, forced_op=OPS4[k]).item())
                        acc[k] += -(tv + lam * costs[OPS4[k]])
                acc /= 60.0
                fn_scores.append(acc - np.mean(acc))
            sync_cuda(device)
            method_times["fairnas"] += time.perf_counter() - t0
            mean_fn = np.mean(fn_scores, axis=0)
            w_fn = OPS4[int(np.argmax(mean_fn))]
            scores_flat["fairnas"].extend(mean_fn.tolist())

            # 3) SPOS (240 random validation evaluations)
            t0 = time.perf_counter()
            sp_scores = []
            for s in seeds:
                set_seed(s + 600)
                m = copy.deepcopy(m_tmpl); m.load_state_dict(spos_ckpts[(r, s)]); m.eval()
                acc = np.zeros(4, dtype=np.float64)
                cnt = np.zeros(4, dtype=np.float64)
                with torch.no_grad():
                    for _ in range(240):
                        k = random.randrange(4)
                        idx = torch.randint(0, len(x_tr), (128,), device=device)
                        tv = float(eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], r, forced_op=OPS4[k]).item())
                        acc[k] += -(tv + lam * costs[OPS4[k]])
                        cnt[k] += 1.0
                sc = acc / np.maximum(cnt, 1.0)
                sp_scores.append(sc - np.mean(sc))
            sync_cuda(device)
            method_times["spos"] += time.perf_counter() - t0
            mean_sp = np.mean(sp_scores, axis=0)
            w_sp = OPS4[int(np.argmax(mean_sp))]
            scores_flat["spos"].extend(mean_sp.tolist())

            # 4) Coupled DARTS 960 steps (strictly equal step budget!)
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
                    tl = eval_loss_rho(mc, x_tr[idx], y_tr[idx], yt_tr[idx], r)
                    tau_c, lam_c = adiabatic_schedule(st, 960, target_lambda=lam, warmup_frac=0.50)
                    mc.set_temperature(tau_c)
                    loss_c = tl + (lam_c * mc.expected_metabolic_cost(48) if lam_c > 0 else 0.0)
                    loss_c.backward(); nn.utils.clip_grad_norm_(mc.parameters(), 1.0); opt_c.step()
                lg_c = mc.layers[-1].op_bank.logits[:4].detach().cpu().numpy()
                da_lgs.append(lg_c - np.mean(lg_c))
            sync_cuda(device)
            method_times["darts960"] += time.perf_counter() - t0
            mean_da = np.mean(da_lgs, axis=0)
            w_da = OPS4[int(np.argmax(mean_da))]
            scores_flat["darts960"].extend(mean_da.tolist())

            # 5) Random Search (960 total steps: 240/op)
            fe_rs = np.array([random_search_losses[r][op] + lam * costs[op] for op in OPS4])
            w_rs = OPS4[int(np.argmin(fe_rs))]

            winners_map = {"metaphase": w_mp, "fairnas": w_fn, "spos": w_sp, "darts960": w_da, "random_search": w_rs}
            for meth, win in winners_map.items():
                m_rows[meth].append(win)
                matches[meth] += int(win == th_win)
                fe_totals[meth].append(fe_map[win])

        theory_grid.append(t_row)
        for meth in methods:
            grids[meth].append(m_rows[meth])
        print(f"  [E3 rho={r:.2f}] Th={t_row} | MP={m_rows['metaphase']} | FairNAS={m_rows['fairnas']} | DARTS960={m_rows['darts960']}")

    summary = {}
    for meth in methods:
        st_m = block_perm_stats(nfe_flat, scores_flat[meth], 30, n_perm=50000) if meth in scores_flat else None
        summary[meth] = {
            "grid": grids[meth],
            "agreement": matches[meth] / 30.0,
            "matches": matches[meth],
            "mean_equilibrium_fe": float(np.mean(fe_totals[meth])),
            "mean_regret": float(np.mean(fe_totals[meth]) - np.mean([min(pure_losses[op][str(r)] + lam * costs[op] for op in OPS4) for r in rhos for lam in lambdas])),
            "wall_time_s": method_times[meth],
            "alignment_stats": st_m,
        }
        print(f"  [E3 {meth:14s}] Agree={matches[meth]}/30 ({matches[meth]/30*100:.1f}%) | MeanFE={summary[meth]['mean_equilibrium_fe']:.4f} | Regret={summary[meth]['mean_regret']:.4f} | Time={method_times[meth]:.1f}s")

    return {"theory_grid": theory_grid, "methods": summary, "wall_time_s": time.perf_counter() - t_start}


# ==============================================================================
# E4: CAUSAL INTERVENTIONS ON KINETIC GLASS TRAPPING (5 SEEDS)
# ==============================================================================


def run_e4_causal_trapping(device: torch.device, seeds: List[int] = [42, 101, 202, 303, 404]) -> Dict[str, Any]:
    print("\n=== E4: Causal Interventions on Kinetic Glass Trapping (5 Seeds) ===")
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
                        p_a = float(F.softmax(layer_ref.op_bank.logits[:4] / layer_ref.op_bank.temperature, dim=0)[3].item())
                    return g * (1.0 / max(p_a, 0.05))
                return _hook
            for l in m.layers:
                for p in l.op_bank.ops["global_attn"].parameters():
                    p.register_hook(make_rescue_hook(l))

        attn_grad_norms = []
        for st in range(480):
            idx = torch.randint(0, len(x_tr), (128,), device=device)
            m.train(); opt.zero_grad(set_to_none=True)
            loss = eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], rho)
            tau_c, _ = adiabatic_schedule(st, 480, target_lambda=lam, warmup_frac=0.50)
            m.set_temperature(tau_c)
            loss.backward()
            if st >= 380:
                gn = math.sqrt(sum(float(p.grad.detach().pow(2).sum().item()) for l in m.layers for p in l.op_bank.ops["global_attn"].parameters() if p.grad is not None))
                attn_grad_norms.append(gn)
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()

        m.eval()
        with torch.no_grad():
            val_loss = float(eval_loss_rho(m, x_va, y_va, yt_va, rho).item())
            p_attns = [float(F.softmax(l.op_bank.logits[:4], dim=0)[3].item()) for l in m.layers]
            winners = [OPS4[int(torch.argmax(l.op_bank.logits[:4]).item())] for l in m.layers]
        mean_pa = float(np.mean(p_attns))
        trapped = int(not all(w == "global_attn" for w in winners) or mean_pa < 0.25)
        return {
            "p_attn": mean_pa,
            "winners": winners,
            "trapped": trapped,
            "mean_attn_grad_norm": float(np.mean(attn_grad_norms)) if attn_grad_norms else 0.0,
            "val_loss": val_loss,
        }

    # E4A: Timescale ratio sweep
    ratios = [0.0, 0.25, 1.0, 4.0, 10.0, 30.0, 100.0]
    e4a = {}
    for ratio in ratios:
        trials = [run_coupled_trial(ratio, s, rescue_attn_grad=False) for s in seeds]
        e4a[str(ratio)] = {
            "lr_ratio": ratio,
            "trap_rate": float(np.mean([t["trapped"] for t in trials])),
            "mean_p_attn": float(np.mean([t["p_attn"] for t in trials])),
            "mean_grad_norm": float(np.mean([t["mean_attn_grad_norm"] for t in trials])),
            "mean_val_loss": float(np.mean([t["val_loss"] for t in trials])),
            "trials": trials,
        }
        print(f"  [E4A ratio={ratio:5.2f}] trap={e4a[str(ratio)]['trap_rate']*100:5.1f}% | p_attn={e4a[str(ratio)]['mean_p_attn']:.3f} | gnorm={e4a[str(ratio)]['mean_grad_norm']:.4f} | val_loss={e4a[str(ratio)]['mean_val_loss']:.4f}")

    # E4B: Causal Rescue at ratio=30.0 and ratio=10.0
    e4b = {}
    for ratio in (10.0, 30.0):
        base_trials = e4a[str(ratio)]["trials"]
        rescue_trials = [run_coupled_trial(ratio, s, rescue_attn_grad=True) for s in seeds]
        e4b[str(ratio)] = {
            "ratio": ratio,
            "baseline_trap_rate": float(np.mean([t["trapped"] for t in base_trials])),
            "baseline_p_attn": float(np.mean([t["p_attn"] for t in base_trials])),
            "baseline_val_loss": float(np.mean([t["val_loss"] for t in base_trials])),
            "rescued_trap_rate": float(np.mean([t["trapped"] for t in rescue_trials])),
            "rescued_p_attn": float(np.mean([t["p_attn"] for t in rescue_trials])),
            "rescued_val_loss": float(np.mean([t["val_loss"] for t in rescue_trials])),
            "rescued_trials": rescue_trials,
        }
        print(f"  [E4B Rescue ratio={ratio:.1f}] Trap: {e4b[str(ratio)]['baseline_trap_rate']*100:.0f}%->{e4b[str(ratio)]['rescued_trap_rate']*100:.0f}% | p_attn: {e4b[str(ratio)]['baseline_p_attn']:.3f}->{e4b[str(ratio)]['rescued_p_attn']:.3f} | loss: {e4b[str(ratio)]['baseline_val_loss']:.3f}->{e4b[str(ratio)]['rescued_val_loss']:.3f}")

    # E4C: Causal Induce Intervention in Decoupled MetaPhase (attenuate global_attn grad during warmup)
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
                m.train(); opt.zero_grad(set_to_none=True)
                loss = eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], rho, forced_op=OPS4[st % 4])
                loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()

            # Remove hooks before REINFORCE search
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
            trials.append({"p_attn": float(probs_f[3].item()), "winner": win, "trapped": int(win != "global_attn"), "val_loss": vl})
        e4c[str(scale)] = {
            "grad_scale": scale,
            "trap_rate": float(np.mean([t["trapped"] for t in trials])),
            "mean_p_attn": float(np.mean([t["p_attn"] for t in trials])),
            "mean_val_loss": float(np.mean([t["val_loss"] for t in trials])),
            "trials": trials,
        }
        print(f"  [E4C Induce grad_scale={scale:.2f}] trap={e4c[str(scale)]['trap_rate']*100:.0f}% | p_attn={e4c[str(scale)]['mean_p_attn']:.3f} | loss={e4c[str(scale)]['mean_val_loss']:.4f}")

    return {"e4a_timescale_sweep": e4a, "e4b_causal_rescue": e4b, "e4c_causal_induce": e4c, "wall_time_s": time.perf_counter() - t_start}


# ==============================================================================
# E5: PHYSICAL CUDA LATENCY & MEASURED GPU ENERGY PHASE DIAGRAM
# ==============================================================================


def _read_gpu_power_w() -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    return float(out)


def run_e5_hardware_energy_phase(device: torch.device, seeds: List[int] = [42, 101, 202]) -> Dict[str, Any]:
    print("\n=== E5: Measured RTX 4090 Latency (ms) & Energy (mJ/step) Phase Diagram ===")
    t_start = time.perf_counter()

    # Measure idle GPU baseline power
    idle_samples = []
    for _ in range(12):
        idle_samples.append(_read_gpu_power_w())
        time.sleep(0.05)
    p_idle = float(np.mean(idle_samples))
    print(f"  [E5 Idle Power] {p_idle:.2f} W")

    def profile_op(op: str, seq_len: int, d_model: int, n_layers: int, batch_size: int) -> Dict[str, float]:
        m = MetaPhaseNet(
            vocab_size=64, out_dim=64, d_model=d_model, n_heads=max(4, d_model // 32),
            n_layers=n_layers, d_ff=2 * d_model, max_len=max(1024, seq_len + 16),
            causal=True, n_bins=0, chunk_size=16, fixed_op=op, compile_fixed_submodules=True,
        ).to(device)
        opt = build_optimizer(m, base_lr=1e-3, arch_lr=0.0)
        xb = torch.randint(0, 64, (batch_size, seq_len), device=device)
        yb = torch.randint(0, 64, (batch_size, seq_len), device=device)

        def step_fn():
            opt.zero_grad(set_to_none=True)
            out = m(xb)
            loss = F.cross_entropy(out.view(-1, 64), yb.view(-1))
            loss.backward()
            opt.step()

        for _ in range(15):
            step_fn()
        sync_cuda(device)

        # Accurate CUDA events for ms/step
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        n_iters = 60 if seq_len <= 512 else 30
        ev_start.record()
        for _ in range(n_iters):
            step_fn()
        ev_end.record()
        sync_cuda(device)
        lat_ms = float(ev_start.elapsed_time(ev_end)) / n_iters

        # Sustained steady-state burst (>= 2.2s) polling nvidia-smi power.draw
        pw_samples: List[float] = []
        stop_evt = threading.Event()

        def poll_loop():
            while not stop_evt.is_set():
                try:
                    pw_samples.append(_read_gpu_power_w())
                except Exception:
                    pass
                time.sleep(0.025)

        th = threading.Thread(target=poll_loop, daemon=True)
        th.start()
        t_burst0 = time.perf_counter()
        while time.perf_counter() - t_burst0 < 2.2:
            step_fn()
        sync_cuda(device)
        stop_evt.set()
        th.join(timeout=1.0)

        p_mean = float(np.mean(pw_samples)) if pw_samples else p_idle
        p_dyn = max(p_mean - p_idle, 0.0)
        e_tot_mj = p_mean * lat_ms  # W * ms = mJ
        e_dyn_mj = p_dyn * lat_ms
        return {"lat_ms": lat_ms, "power_w": p_mean, "dyn_power_w": p_dyn, "energy_tot_mj": e_tot_mj, "energy_dyn_mj": e_dyn_mj, "n_power_samples": len(pw_samples)}

    # Profile realistic workload (d=192, 6L, batch=32) across N in [48, 256, 512, 1024] + small N=48 (d=64, 2L, batch=128)
    profiles: Dict[str, Any] = {}
    for tag, (d_m, n_l, bs, lens) in [
        ("small_2l_d64", (64, 2, 128, [48, 256])),
        ("scale_6l_d192", (192, 6, 32, [48, 256, 512, 1024])),
    ]:
        profiles[tag] = {}
        for L in lens:
            profiles[tag][str(L)] = {}
            for op in OPS4:
                res = profile_op(op, L, d_m, n_l, bs)
                profiles[tag][str(L)][op] = res
                print(f"  [E5 Profile {tag} L={L:4d} {op:15s}] {res['lat_ms']:6.2f} ms | {res['power_w']:5.1f} W | E_tot={res['energy_tot_mj']:7.1f} mJ | E_dyn={res['energy_dyn_mj']:6.1f} mJ")

    # Derive physical normalized energy cost vector from 6L d=192 L=512 (or L=1024) where O(N^2) clearly separates:
    ref = profiles["scale_6l_d192"]["1024"]
    max_e = max(ref[op]["energy_tot_mj"] for op in OPS4)
    min_e = min(ref[op]["energy_tot_mj"] for op in OPS4)
    # Linear normalization preserving true hardware ratios while matching heuristic scale (max_e -> 0.85)
    c_energy = {op: float(ref[op]["energy_tot_mj"] / max_e * 0.85) for op in OPS4}
    ref_lat = {op: float(ref[op]["lat_ms"]) for op in OPS4}
    max_l = max(ref_lat.values())
    c_latency = {op: float(ref_lat[op] / max_l * 0.85) for op in OPS4}
    print(f"  [E5 Physical Cost Vector C^energy (L=1024)] { {k: round(v, 3) for k, v in c_energy.items()} }")
    print(f"  [E5 Physical Cost Vector C^lat    (L=1024)] { {k: round(v, 3) for k, v in c_latency.items()} }")

    # Run full 5x6 phase diagram replacing heuristic C with measured C^energy!
    x_tr, y_tr, yt_tr = generate_sequence_hybrid_v2(6000, seed=5077, seq_len=48)
    x_va, y_va, yt_va = generate_sequence_hybrid_v2(512, seed=5088, seq_len=48)
    x_tr, y_tr, yt_tr = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
    x_va, y_va, yt_va = x_va.to(device), y_va.to(device), yt_va.to(device)

    rhos = [0.0, 0.25, 0.50, 0.75, 1.0]
    lambdas = [0.0, 0.25, 0.60, 1.20, 2.00, 3.20]
    m_tmpl = make_model(device, max_len=64, n_layers=2)
    warmups: Dict[Tuple[float, int], Dict[str, Any]] = {}
    pure_losses: Dict[str, Dict[str, float]] = {op: {} for op in OPS4}

    for r in rhos:
        cacc = {op: [] for op in OPS4}
        for s in seeds:
            set_seed(s)
            m = copy.deepcopy(m_tmpl)
            opt = build_optimizer(m, base_lr=4e-3, arch_lr=0.0)
            for st in range(720):
                idx = torch.randint(0, len(x_tr), (128,), device=device)
                m.train(); opt.zero_grad(set_to_none=True)
                loss = eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], r, forced_op=OPS4[st % 4])
                loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            warmups[(r, s)] = copy.deepcopy(m.state_dict())
            m.eval()
            with torch.no_grad():
                for op in OPS4:
                    cacc[op].append(float(eval_loss_rho(m, x_va, y_va, yt_va, r, forced_op=op).item()))
        for op in OPS4:
            pure_losses[op][str(r)] = float(np.mean(cacc[op]))

    th_grid, mp_grid = [], []
    matches = 0
    nfe_flat, lg_flat = [], []
    for r in rhos:
        tr_r, mp_r = [], []
        for lam in lambdas:
            fe_vec = np.array([pure_losses[op][str(r)] + lam * c_energy[op] for op in OPS4])
            th_w = OPS4[int(np.argmin(fe_vec))]
            tr_r.append(th_w)
            nfe_flat.extend(((-fe_vec) - np.mean(-fe_vec)).tolist())

            lgs = []
            for s in seeds:
                set_seed(s + 700)
                m = copy.deepcopy(m_tmpl); m.load_state_dict(warmups[(r, s)]); m.eval()
                logits = torch.zeros(4, device=device, requires_grad=True)
                a_opt = torch.optim.Adam([logits], lr=0.12)
                baseline = None
                for _ in range(240):
                    probs = F.softmax(logits, dim=0)
                    k = int(torch.distributions.Categorical(probs).sample().item())
                    idx = torch.randint(0, len(x_tr), (128,), device=device)
                    with torch.no_grad():
                        tv = float(eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], r, forced_op=OPS4[k]).item())
                        fe_val = tv + lam * c_energy[OPS4[k]]
                    baseline = fe_val if baseline is None else 0.85 * baseline + 0.15 * fe_val
                    a_opt.zero_grad(set_to_none=True)
                    ent = -(probs * torch.log(probs + 1e-8)).sum()
                    ((fe_val - baseline) * torch.log(probs[k] + 1e-8) - 0.15 * ent).backward()
                    a_opt.step()
                lg = logits.detach().cpu().numpy()
                lgs.append(lg - np.mean(lg))
            mlg = np.mean(lgs, axis=0)
            mp_w = OPS4[int(np.argmax(mlg))]
            mp_r.append(mp_w)
            matches += int(mp_w == th_w)
            lg_flat.extend(mlg.tolist())
        th_grid.append(tr_r); mp_grid.append(mp_r)
        print(f"  [E5 Energy-Phase rho={r:.2f}] Theory={tr_r} | MetaPhase={mp_r}")

    st_e = block_perm_stats(nfe_flat, lg_flat, 30, n_perm=50000)
    print(f"  [E5 Summary] Energy Phase Match={matches}/30 ({matches/30*100:.1f}%) | cell_r={st_e['mean_within_cell_spearman_r']:.3f} | pooled_r={st_e['pooled_spearman_r']:.3f} | p_perm={st_e['block_perm_p_onesided']:.2e}")

    return {
        "idle_power_w": p_idle,
        "profiles": profiles,
        "c_energy_norm": c_energy,
        "c_latency_norm": c_latency,
        "energy_phase_diagram": {
            "theory_grid": th_grid,
            "metaphase_grid": mp_grid,
            "matches": matches,
            "agreement": matches / 30.0,
            "stats": st_e,
        },
        "wall_time_s": time.perf_counter() - t_start,
    }


# ==============================================================================
# E6: TEMPERATURE SWEEP (SLOPE vs 1/T) & FORWARD/REVERSE HYSTERESIS LOOPS
# ==============================================================================


def run_e6_thermo_hysteresis(device: torch.device, seeds: List[int] = [42, 101, 202]) -> Dict[str, Any]:
    print("\n=== E6: Statistical Mechanics Validation (T Sweep & Hysteresis Loops) ===")
    t_start = time.perf_counter()
    x_tr, y_tr, yt_tr = generate_sequence_hybrid_v2(6000, seed=77, seq_len=48)
    x_va, y_va, yt_va = generate_sequence_hybrid_v2(512, seed=88, seq_len=48)
    x_tr, y_tr, yt_tr = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
    x_va, y_va, yt_va = x_va.to(device), y_va.to(device), yt_va.to(device)

    rho = 0.75
    costs = op_costs_for_len(48)
    c_arr = np.array([costs[op] for op in OPS4])
    m_tmpl = make_model(device, max_len=64, n_layers=2)
    warmups = {}
    calib_acc = {op: [] for op in OPS4}

    for s in seeds:
        set_seed(s)
        m = copy.deepcopy(m_tmpl)
        opt = build_optimizer(m, base_lr=4e-3, arch_lr=0.0)
        for st in range(720):
            idx = torch.randint(0, len(x_tr), (128,), device=device)
            m.train(); opt.zero_grad(set_to_none=True)
            loss = eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], rho, forced_op=OPS4[st % 4])
            loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        warmups[s] = copy.deepcopy(m.state_dict())
        m.eval()
        with torch.no_grad():
            for op in OPS4:
                calib_acc[op].append(float(eval_loss_rho(m, x_va, y_va, yt_va, rho, forced_op=op).item()))
    pure_l = np.array([float(np.mean(calib_acc[op])) for op in OPS4])

    # E6A: Temperature Sweep T in {0.03, 0.06, 0.10, 0.15, 0.30, 0.60, 1.50} across dense lambdas
    temps = [0.03, 0.06, 0.10, 0.15, 0.30, 0.60, 1.50]
    lam_grid = [0.0, 0.6, 1.2, 1.8, 2.2, 2.6, 3.2, 4.0]
    e6a: Dict[str, Any] = {"temps": temps, "lambdas": lam_grid, "by_T": {}}

    emp_slopes, inv_temps = [], []
    for T in temps:
        nfe_c_list, lg_c_list, mean_C_curve, theo_H_list, emp_H_list = [], [], [], [], []
        for lam in lam_grid:
            fe_vec = pure_l + lam * c_arr
            nfe_c = (-fe_vec) - np.mean(-fe_vec)
            # Theoretical Boltzmann at temperature T
            logits_th = -fe_vec / T
            logits_th -= np.max(logits_th)
            p_th = np.exp(logits_th) / np.sum(np.exp(logits_th))
            theo_H_list.append(float(-np.sum(p_th * np.log(p_th + 1e-12))))

            lgs, hs, cs = [], [], []
            for s in seeds:
                set_seed(s + 700)
                m = copy.deepcopy(m_tmpl); m.load_state_dict(warmups[s]); m.eval()
                logits = torch.zeros(4, device=device, requires_grad=True)
                a_opt = torch.optim.Adam([logits], lr=0.10)
                baseline = None
                for _ in range(320):
                    probs = F.softmax(logits, dim=0)
                    k = int(torch.distributions.Categorical(probs).sample().item())
                    idx = torch.randint(0, len(x_tr), (128,), device=device)
                    with torch.no_grad():
                        tv = float(eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], rho, forced_op=OPS4[k]).item())
                        fe_val = tv + lam * float(c_arr[k])
                    baseline = fe_val if baseline is None else 0.85 * baseline + 0.15 * fe_val
                    a_opt.zero_grad(set_to_none=True)
                    ent = -(probs * torch.log(probs + 1e-8)).sum()
                    ((fe_val - baseline) * torch.log(probs[k] + 1e-8) - T * ent).backward()
                    a_opt.step()
                p_f = F.softmax(logits.detach(), dim=0).cpu().numpy()
                lg_np = logits.detach().cpu().numpy()
                lgs.append(lg_np - np.mean(lg_np))
                hs.append(float(-np.sum(p_f * np.log(p_f + 1e-12))))
                cs.append(float(np.dot(p_f, c_arr)))

            mean_lg = np.mean(lgs, axis=0)
            nfe_c_list.extend(nfe_c.tolist())
            lg_c_list.extend(mean_lg.tolist())
            emp_H_list.append(float(np.mean(hs)))
            mean_C_curve.append(float(np.mean(cs)))

        slope, intercept, r_val, _, _ = stats.linregress(nfe_c_list, lg_c_list)
        # Finite-difference susceptibility chi = -d<C>/d(lam) peak
        chis = [-(mean_C_curve[i + 1] - mean_C_curve[i]) / (lam_grid[i + 1] - lam_grid[i]) for i in range(len(lam_grid) - 1)]
        emp_slopes.append(float(slope))
        inv_temps.append(1.0 / T)
        e6a["by_T"][str(T)] = {
            "T": T,
            "inv_T": 1.0 / T,
            "fitted_logit_slope": float(slope),
            "slope_r2": float(r_val ** 2),
            "mean_C_curve": mean_C_curve,
            "emp_entropy_curve": emp_H_list,
            "theo_entropy_curve": theo_H_list,
            "chi_max": float(max(chis)),
        }
        print(f"  [E6A T={T:.2f} (1/T={1/T:5.2f})] fitted_slope={slope:6.2f} (R^2={r_val**2:.3f}) | mean_H={np.mean(emp_H_list):.3f} (th={np.mean(theo_H_list):.3f}) | chi_max={max(chis):.3f}")

    # Test proportionality of fitted slope vs 1/T across all temperatures
    s_slope, _, s_r, _, _ = stats.linregress(inv_temps, emp_slopes)
    e6a["slope_vs_invT_r2"] = float(s_r ** 2)
    e6a["slope_vs_invT_gain"] = float(s_slope)
    print(f"  [E6A Summary] Empirical logit slope vs 1/T R^2 = {s_r**2:.4f} (gain={s_slope:.3f})")

    # E6B: Forward (0 -> 3.2) vs Reverse (3.2 -> 0) continuous hysteresis loops
    hyst_lams = np.linspace(0.0, 3.2, 11).tolist()
    e6b: Dict[str, Any] = {"lambdas_fwd": hyst_lams}

    for mode in ("coupled_darts", "decoupled_T0.04", "decoupled_T0.20"):
        fwd_seeds, rev_seeds, areas = [], [], []
        for s in seeds:
            set_seed(s + 800)
            if mode == "coupled_darts":
                mc = copy.deepcopy(m_tmpl)
                with torch.no_grad():
                    for l in mc.layers:
                        l.op_bank.logits[4] = -100.0
                for l in mc.layers:
                    l.op_bank.logits.register_hook(lambda g: torch.cat([g[:4], torch.zeros(1, device=g.device, dtype=g.dtype)]))
                # Brief initial warmup at lam=0 so weights are non-degenerate, or direct continuous loop:
                opt_c = build_optimizer(mc, base_lr=4e-3, arch_lr=4e-2)
                mc.set_temperature(0.25)

                def run_plateau(lam_val: float) -> float:
                    for _ in range(50):
                        idx = torch.randint(0, len(x_tr), (128,), device=device)
                        mc.train(); opt_c.zero_grad(set_to_none=True)
                        tl = eval_loss_rho(mc, x_tr[idx], y_tr[idx], yt_tr[idx], rho)
                        c_exp = torch.sum(F.softmax(mc.layers[-1].op_bank.logits[:4] / 0.25, dim=0) * torch.tensor(c_arr, device=device, dtype=tl.dtype))
                        (tl + lam_val * c_exp).backward()
                        nn.utils.clip_grad_norm_(mc.parameters(), 1.0); opt_c.step()
                    p_f = F.softmax(mc.layers[-1].op_bank.logits[:4].detach(), dim=0).cpu().numpy()
                    return float(np.dot(p_f, c_arr))

                c_fwd = [run_plateau(l) for l in hyst_lams]
                c_rev = [run_plateau(l) for l in reversed(hyst_lams)][::-1]
            else:
                T_h = 0.04 if mode == "decoupled_T0.04" else 0.20
                m = copy.deepcopy(m_tmpl); m.load_state_dict(warmups[s]); m.eval()
                logits = torch.zeros(4, device=device, requires_grad=True)
                a_opt = torch.optim.Adam([logits], lr=0.10)
                baseline = None

                def run_plateau_d(lam_val: float) -> float:
                    nonlocal baseline
                    for _ in range(50):
                        probs = F.softmax(logits, dim=0)
                        k = int(torch.distributions.Categorical(probs).sample().item())
                        idx = torch.randint(0, len(x_tr), (128,), device=device)
                        with torch.no_grad():
                            tv = float(eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], rho, forced_op=OPS4[k]).item())
                            fe_val = tv + lam_val * float(c_arr[k])
                        baseline = fe_val if baseline is None else 0.85 * baseline + 0.15 * fe_val
                        a_opt.zero_grad(set_to_none=True)
                        ent = -(probs * torch.log(probs + 1e-8)).sum()
                        ((fe_val - baseline) * torch.log(probs[k] + 1e-8) - T_h * ent).backward()
                        a_opt.step()
                    p_f = F.softmax(logits.detach(), dim=0).cpu().numpy()
                    return float(np.dot(p_f, c_arr))

                c_fwd = [run_plateau_d(l) for l in hyst_lams]
                c_rev = [run_plateau_d(l) for l in reversed(hyst_lams)][::-1]

            fwd_seeds.append(c_fwd)
            rev_seeds.append(c_rev)
            _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
            area = float(_trapz(np.abs(np.array(c_fwd) - np.array(c_rev)), hyst_lams))
            areas.append(area)

        e6b[mode] = {
            "mean_fwd": np.mean(fwd_seeds, axis=0).tolist(),
            "mean_rev": np.mean(rev_seeds, axis=0).tolist(),
            "mean_area": float(np.mean(areas)),
            "std_area": float(np.std(areas, ddof=1)),
        }
        print(f"  [E6B Hysteresis {mode:16s}] area = {np.mean(areas):.4f} +/- {np.std(areas, ddof=1):.4f} | fwd[0,-1]={e6b[mode]['mean_fwd'][0]:.3f}->{e6b[mode]['mean_fwd'][-1]:.3f} | rev[0,-1]={e6b[mode]['mean_rev'][0]:.3f}->{e6b[mode]['mean_rev'][-1]:.3f}")

    return {"e6a_temp_sweep": e6a, "e6b_hysteresis": e6b, "wall_time_s": time.perf_counter() - t_start}


# ==============================================================================
# CLI ENTRYPOINT
# ==============================================================================


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=str, default="all", help="Comma-separated: e1,e2,e3,e4,e5,e6 or all")
    parser.add_argument("--out", type=str, default="results_gpu/science_p0_results.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Science P0 Suite] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})")

    selected = {"e1", "e2", "e3", "e4", "e5", "e6"} if args.tasks == "all" else {t.strip().lower() for t in args.tasks.split(",")}

    results: Dict[str, Any] = {}
    if os.path.exists(args.out):
        try:
            with open(args.out, "r", encoding="utf-8") as f:
                results = json.load(f)
        except Exception:
            results = {}

    if "e1" in selected:
        results["e1_prospective_ood"] = run_e1_prospective_ood(device)
        save_incremental(results, args.out)
    if "e4" in selected:
        results["e4_causal_trapping"] = run_e4_causal_trapping(device)
        save_incremental(results, args.out)
    if "e5" in selected:
        results["e5_hardware_energy_phase"] = run_e5_hardware_energy_phase(device)
        save_incremental(results, args.out)
    if "e6" in selected:
        results["e6_thermo_hysteresis"] = run_e6_thermo_hysteresis(device)
        save_incremental(results, args.out)
    if "e2" in selected:
        results["e2_exhaustive_enumeration"] = run_e2_exhaustive_enumeration(device)
        save_incremental(results, args.out)
    if "e3" in selected:
        results["e3_nas_baselines"] = run_e3_nas_baselines(device)
        save_incremental(results, args.out)

    print(f"\n[Done] Saved P0 results to {args.out}")


if __name__ == "__main__":
    main()
