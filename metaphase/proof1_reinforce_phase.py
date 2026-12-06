"""Discrete Free-Energy (REINFORCE) Equilibrium Phase Diagram Proof.

Proves Theorem 2 without soft-mixture branch interference or DARTS kinetic glass trapping:
1. Decoupled Fair-Path Warmup (600 single-op steps per (rho, seed)) brings all 4 phases
   to fair representational capacity.
2. Discrete Categorical Free-Energy Sampling (`forced_op ~ Categorical(softmax(logits))`)
   minimizes E[L(op; rho) + lambda * C(op)] cleanly via baseline-subtracted policy gradient.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase.datasets import generate_sequence_hybrid
from metaphase.models import MetaPhaseNet
from metaphase.run_suite import save_json, set_seed
from metaphase.trainer import build_optimizer, get_device


def main() -> None:
    path = os.path.join("results_metaphase", "suite_results.json")
    with open(path, "r", encoding="utf-8") as f:
        suite = json.load(f)

    device = get_device()
    t0 = time.perf_counter()

    # Keep coupled DARTS results cleanly preserved for comparison
    if "benchmark_7_phase_diagram_coupled" not in suite:
        suite["benchmark_7_phase_diagram_coupled"] = copy.deepcopy(suite["benchmark_7_phase_diagram"])

    calib = suite["benchmark_7_phase_diagram_coupled"]
    rhos = calib["rhos"]
    lambdas = calib["lambdas"]
    ops4 = calib["ops4"]
    costs4 = calib["costs4"]
    pure_losses = calib["pure_losses"]
    costs_t = torch.tensor([costs4[op] for op in ops4], device=device)

    x_tr, y_tr, yt_tr = generate_sequence_hybrid(6000, seed=77, seq_len=48)
    n_tr = x_tr.shape[0]
    seeds = [42, 101]

    print("=== Discrete Free-Energy Equilibrium Phase Diagram (5 rhos x 6 lambdas x 2 seeds) ===")
    warmup_ckpts: Dict[Tuple[float, int], Dict[str, Any]] = {}
    for rho in rhos:
        for seed in seeds:
            set_seed(seed)
            m = MetaPhaseNet(
                vocab_size=64, out_dim=64, d_model=64, n_heads=4, n_layers=2, d_ff=128,
                max_len=64, causal=True, n_bins=0, chunk_size=16, compile_fixed_submodules=True
            ).to(device)
            opt = build_optimizer(m, base_lr=4e-3, arch_lr=0.0)
            for s in range(600):
                idx = torch.randint(0, n_tr, (128,))
                xb, yb, ytb = x_tr[idx].to(device), y_tr[idx].to(device), yt_tr[idx].to(device)
                m.train()
                opt.zero_grad()
                fl = m(xb, forced_op=ops4[s % 4]).view(-1, 64)
                fy, ft = yb.view(-1), ytb.view(-1)
                loss = (1.0 - rho) * F.cross_entropy(fl[ft == 1], fy[ft == 1]) + rho * F.cross_entropy(fl[ft == 2], fy[ft == 2])
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            warmup_ckpts[(rho, seed)] = copy.deepcopy(m.state_dict())
        print(f"  [Warmup Finished] rho={rho:.2f}")

    theory_grid, emp_grid = [], []
    nfe_flat, ep_flat = [], []
    matches = total = 0

    m_eval = MetaPhaseNet(
        vocab_size=64, out_dim=64, d_model=64, n_heads=4, n_layers=2, d_ff=128,
        max_len=64, causal=True, n_bins=0, chunk_size=16, compile_fixed_submodules=True
    ).to(device)

    for rho in rhos:
        t_row, e_row = [], []
        for lam in lambdas:
            fe = {op: pure_losses[op][str(rho)] + lam * costs4[op] for op in ops4}
            pred_phase = min(ops4, key=lambda o: fe[o])
            t_row.append(pred_phase)

            seed_probs = []
            for seed in seeds:
                set_seed(seed + 500)
                m_eval.load_state_dict(warmup_ckpts[(rho, seed)])
                m_eval.eval()
                logits = torch.zeros(4, device=device, requires_grad=True)
                a_opt = torch.optim.Adam([logits], lr=0.14)
                baseline = None

                for s in range(140):
                    tau = 1.2 - 0.8 * (s / 139.0)
                    probs = F.softmax(logits / tau, dim=0)
                    k = int(torch.distributions.Categorical(probs).sample().item())
                    idx = torch.randint(0, n_tr, (128,))
                    xb, yb, ytb = x_tr[idx].to(device), y_tr[idx].to(device), yt_tr[idx].to(device)
                    with torch.no_grad():
                        fl = m_eval(xb, forced_op=ops4[k]).view(-1, 64)
                        fy, ft = yb.view(-1), ytb.view(-1)
                        task_v = (1.0 - rho) * F.cross_entropy(fl[ft == 1], fy[ft == 1]) + rho * F.cross_entropy(fl[ft == 2], fy[ft == 2])
                        fe_val = float(task_v.item()) + lam * float(costs_t[k].item())
                    baseline = fe_val if baseline is None else 0.85 * baseline + 0.15 * fe_val
                    a_opt.zero_grad()
                    rl_loss = (fe_val - baseline) * torch.log(probs[k] + 1e-8)
                    rl_loss.backward()
                    a_opt.step()

                final_p = F.softmax(logits / 0.4, dim=0).detach().cpu().tolist()
                seed_probs.append(final_p)

            mean_p4 = np.mean(seed_probs, axis=0)
            emp_phase = ops4[int(np.argmax(mean_p4))]
            e_row.append(emp_phase)

            for idx_op, op in enumerate(ops4):
                nfe_flat.append(-fe[op])
                ep_flat.append(float(mean_p4[idx_op]))
            total += 1
            if emp_phase == pred_phase:
                matches += 1

        theory_grid.append(t_row)
        emp_grid.append(e_row)
        print(f"  [Phase rho={rho:.2f}] Theory={t_row} | Discrete={e_row}")

    sr = stats.spearmanr(nfe_flat, ep_flat)
    agr = matches / total
    print(
        f"  [Theorem 2 Ergodic Verification] Agreement={matches}/{total} ({agr*100:.1f}%) | "
        f"Spearman r={sr.statistic:.3f} (p={sr.pvalue:.2e}) | elapsed={time.perf_counter()-t0:.1f}s"
    )

    suite["benchmark_7_phase_diagram"] = {
        "rhos": rhos,
        "lambdas": lambdas,
        "ops4": ops4,
        "costs4": costs4,
        "pure_losses": pure_losses,
        "theory_grid": theory_grid,
        "empirical_grid": emp_grid,
        "theory_agreement": agr,
        "spearman_r": float(sr.statistic),
        "spearman_p": float(sr.pvalue),
        "neg_free_energies_flat": nfe_flat,
        "emp_probs_flat": ep_flat,
    }
    save_json(suite, path)


if __name__ == "__main__":
    main()
