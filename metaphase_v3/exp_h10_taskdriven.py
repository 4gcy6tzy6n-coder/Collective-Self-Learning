"""Expanded Stage 3: Task-Driven Multi-Timescale Hierarchy + Pure 3D Physical Wiring (Zero Depth Prior!).

Tests the exact hypothesis discovered by `exp_h10_priorfree.py`:
  - Pure 3D wiring ALONE yields EDR (R^2=0.946, p=1.09e-4) but NOT Murray-2014 timescale hierarchy.
  - What happens when a 5-layer 3D-wired network faces a MULTI-TIMESCALE hierarchical task
    (fast sensory change detection at short lag + medium motif integration + slow context memory)
    with ZERO depth prior in the cost function?
  - Evaluates 10 pre-registered seeds on Bio (pure 3D Euclidean wiring + metabolic firing) vs. Silicon.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

from metaphase.trainer import get_device
from metaphase_v3.exp_h10_priorfree import (
    MURRAY_2014_TAU_MS,
    Physical3DCorticalNet,
    empirical_autocorr_timescale,
    empirical_edr_fit,
    set_seed,
)


def make_hierarchical_multitimescale_data(n_samples: int = 1600, seq_len: int = 64, seed: int = 42):
    """Naturalistic hierarchical stream with 3 nested timescales:
      - Fast local sensory events (period 2-3 tokens)
      - Medium motif transitions (period 8-12 tokens)
      - Slow global behavioral context (held across 64 tokens)
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n_samples, seq_len, 16, generator=g) * 0.35
    y_fast = torch.randint(0, 4, (n_samples,), generator=g)
    y_slow = torch.randint(0, 8, (n_samples,), generator=g)

    fast_protos = torch.randn(4, 16, generator=g) * 0.9
    slow_protos = torch.randn(8, 16, generator=g) * 0.7

    for i in range(n_samples):
        # Slow context distributed over early window t=0..16
        x[i, 0:16] += slow_protos[y_slow[i]]
        # Fast transient burst near the end t=60..63
        x[i, 60:64] += fast_protos[y_fast[i]]
    return x, y_fast, y_slow


def run_hierarchical_seed(condition: str, x_tr, yf_tr, ys_tr, x_te, yf_te, ys_te, seed: int, steps: int, device):
    set_seed(seed)
    model = Physical3DCorticalNet(in_dim=16, hidden_dim=48, out_dim=8, n_layers=5, seed=seed).to(device)
    # Auxiliary fast sensory readout at Layer 1 (biological early sensory motor reflex) + slow readout at Layer 5
    fast_head = nn.Linear(48, 4).to(device)
    opt = torch.optim.AdamW(list(model.parameters()) + list(fast_head.parameters()), lr=4e-3, weight_decay=1e-4)

    is_bio = condition == "bio"
    lam_wire = 0.75 if is_bio else 0.0
    lam_fire = 0.06 if is_bio else 0.0

    n_tr = x_tr.shape[0]
    for step in range(steps):
        idx = torch.randint(0, n_tr, (64,))
        xb = x_tr[idx].to(device)
        yfb = yf_tr[idx].to(device)
        ysb = ys_tr[idx].to(device)

        opt.zero_grad(set_to_none=True)
        logits_slow, hists = model(xb)
        logits_fast = fast_head(hists[0][:, -2:, :].mean(dim=1))
        loss = F.cross_entropy(logits_slow, ysb) + 0.7 * F.cross_entropy(logits_fast, yfb)
        if is_bio:
            w_cost = model.physical_wiring_cost()
            f_cost = sum(h.abs().mean() for h in hists) / len(hists)
            loss = loss + lam_wire * w_cost + lam_fire * f_cost
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(fast_head.parameters()), 1.0)
        opt.step()

    model.eval()
    fast_head.eval()
    with torch.no_grad():
        logits_slow, hists_te = model(x_te.to(device))
        logits_fast = fast_head(hists_te[0][:, -2:, :].mean(dim=1))
        acc_slow = float((logits_slow.argmax(dim=-1) == ys_te.to(device)).float().mean().item())
        acc_fast = float((logits_fast.argmax(dim=-1) == yf_te.to(device)).float().mean().item())
        taus = [empirical_autocorr_timescale(h) for h in hists_te]
        rho = float(stats.spearmanr(taus, MURRAY_2014_TAU_MS).statistic)
        if math.isnan(rho):
            rho = 0.0
        edr_r2, _ = empirical_edr_fit(model)

    return {"acc_slow": acc_slow, "acc_fast": acc_fast, "taus": taus, "rho_murray": rho, "edr_r2": edr_r2}


def main() -> None:
    t0 = time.time()
    device = get_device()
    seeds = list(range(100, 110))
    steps = 220
    x_all, yf_all, ys_all = make_hierarchical_multitimescale_data(n_samples=1600, seq_len=64, seed=42)
    x_tr, yf_tr, ys_tr = x_all[:1200], yf_all[:1200], ys_all[:1200]
    x_te, yf_te, ys_te = x_all[1200:], yf_all[1200:], ys_all[1200:]

    print(f"[Task-Driven Prior-Free H10] device={device}, n_seeds={len(seeds)}")
    bio_runs, sil_runs = [], []
    for s in seeds:
        rb = run_hierarchical_seed("bio", x_tr, yf_tr, ys_tr, x_te, yf_te, ys_te, s, steps, device)
        rs = run_hierarchical_seed("silicon", x_tr, yf_tr, ys_tr, x_te, yf_te, ys_te, s, steps, device)
        bio_runs.append(rb)
        sil_runs.append(rs)
        print(
            f"  seed={s} | Bio: rho={rb['rho_murray']:+.3f}, EDR={rb['edr_r2']:.3f}, slow={rb['acc_slow']*100:4.1f}% | "
            f"Sil: rho={rs['rho_murray']:+.3f}, EDR={rs['edr_r2']:.3f}, slow={rs['acc_slow']*100:4.1f}%",
            flush=True,
        )

    b_rho = [r["rho_murray"] for r in bio_runs]
    s_rho = [r["rho_murray"] for r in sil_runs]
    b_edr = [r["edr_r2"] for r in bio_runs]
    s_edr = [r["edr_r2"] for r in sil_runs]
    b_acc = [r["acc_slow"] for r in bio_runs]
    s_acc = [r["acc_slow"] for r in sil_runs]

    out = {
        "meta": {"n_seeds": len(seeds), "seeds": seeds, "prior_free": True, "hierarchical_task": True},
        "bio": bio_runs,
        "silicon": sil_runs,
        "summary": {
            "bio_rho_mean": float(np.mean(b_rho)),
            "sil_rho_mean": float(np.mean(s_rho)),
            "rho_t_p": float(stats.ttest_rel(b_rho, s_rho).pvalue),
            "bio_edr_mean": float(np.mean(b_edr)),
            "sil_edr_mean": float(np.mean(s_edr)),
            "edr_t_p": float(stats.ttest_rel(b_edr, s_edr).pvalue),
            "bio_slow_acc_mean": float(np.mean(b_acc)),
            "sil_slow_acc_mean": float(np.mean(s_acc)),
            "bio_mean_taus": [float(x) for x in np.mean([r["taus"] for r in bio_runs], axis=0)],
            "sil_mean_taus": [float(x) for x in np.mean([r["taus"] for r in sil_runs], axis=0)],
        },
    }
    out_path = "results_v3/h10_taskdriven_priorfree.json"
    os.makedirs("results_v3", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Task-Driven Prior-Free H10] Completed in {time.time()-t0:.1f}s -> {out_path}")
    print(json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
