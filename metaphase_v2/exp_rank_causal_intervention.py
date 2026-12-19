"""CAUSAL INTERVENTION ON EFFECTIVE RANK (Kills the 'width & task confound rank' referee critique!).

Holds BOTH task (Python Code LM & MQAR) AND outer model width (d_model = 256, 3.89M params) 100% CONSTANT,
and directly intervenes on effective representation rank via a fixed orthonormal subspace bottleneck
projection P_r P_r^T with causal rank r in {8, 16, 32, 64, 128, 256}!

Compares Fixed, BestSingle (strictly Meta-Val selected), All6_MP2, All6_NaiveDale, and All6_MP3
across 5 pre-registered seeds (100..104) at EVERY causal rank r.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase.trainer import get_device
from metaphase_v2.benchmarks import load_code_lm_3split, load_mqar_3split
from metaphase_v2.coordinator import RunConfig
from metaphase_v2.exp_64_enum import save_json
from metaphase_v2.exp_crossdomain_scaling import SINGLE_MASKS, measure_effective_rank
from metaphase_v3.exp_h8_ei_gating import set_seed
from metaphase_v3.exp_h8_factorial_prereg import FactorialCoordinator


def attach_causal_rank_bottleneck(backbone: nn.Module, rank: int, d_model: int, seed: int, device: torch.device):
    """Attach fixed orthonormal projection P_r P_r^T (rank r) to every transformer layer output.
    If rank >= d_model, no projection is applied (full rank control).
    """
    if rank >= d_model:
        return []
    g = torch.Generator().manual_seed(seed + 777)
    handles = []
    for layer in backbone.net.layers:
        mat = torch.randn(d_model, rank, generator=g)
        q, _ = torch.linalg.qr(mat)  # [d_model, rank] orthonormal columns
        proj = (q @ q.T).to(device)  # [d_model, d_model] exact rank-r orthogonal projector

        def _make_hook(P):
            def _hook(_mod, _inp, out):
                if isinstance(out, tuple):
                    return (out[0] @ P,) + out[1:]
                return out @ P
            return _hook

        handles.append(layer.register_forward_hook(_make_hook(proj)))
    return handles


def run_at_causal_rank(task, rank: int, d_model: int, mask: Tuple[int, ...], regime: str, steps: int, seed: int, device: torch.device) -> Dict[str, Any]:
    set_seed(seed)
    backbone = task.build_backbone(device)
    handles = attach_causal_rank_bottleneck(backbone, rank, d_model, seed, device)
    try:
        cfg = RunConfig(
            mode="multi_timescale",
            participation_mask=mask,
            steps=steps,
            batch_size=64,
            eval_every=max(steps // 5, 10),
            seed=seed,
        )
        coord = FactorialCoordinator(
            backbone=backbone,
            utility_spec=task.utility_spec,
            config=cfg,
            regime=regime,
            task_type=task.task_type,
            device=device,
        )
        rel_b = task.rel_bins.to(device) if task.rel_bins is not None else None
        loc_m = task.local_mask.to(device) if task.local_mask is not None else None
        out = coord.train_and_evaluate(
            task.x_tr, task.y_tr, task.x_val, task.y_val, task.x_te, task.y_te,
            extra_metric_fn=task.extra_metric_fn, rel_bins=rel_b, local_mask=loc_m,
        )
        out["measured_eff_rank"] = measure_effective_rank(backbone, task.x_val, rel_b, loc_m, device)
    finally:
        for h in handles:
            h.remove()
    return out


def summarize(data: Dict[str, Any]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for dom, dblock in data["runs"].items():
        summary[dom] = {}
        for r_str, rblock in dblock.items():
            seeds = sorted(rblock.keys(), key=int)
            if not seeds:
                continue
            keys = ["Fixed", "BestSingle_ValSel", "All6_MP2", "All6_NaiveDale", "All6_MP3"]
            s_out: Dict[str, Any] = {"n_seeds": len(seeds)}
            for k in keys:
                us = [rblock[s][k]["test_utility"] for s in seeds]
                s_out[k] = {"u_mean": float(np.mean(us)), "u_std": float(np.std(us))}
            s_out["measured_rank_mean"] = float(np.mean([rblock[s]["All6_MP3"]["measured_eff_rank"] for s in seeds]))
            # Key causal metric: Collective Advantage = All6_MP3 - BestSingle_ValSel
            a6 = np.array([rblock[s]["All6_MP3"]["test_utility"] for s in seeds])
            one = np.array([rblock[s]["BestSingle_ValSel"]["test_utility"] for s in seeds])
            diff = a6 - one
            _, tp = stats.ttest_rel(a6, one)
            s_out["collective_advantage"] = {"mean": float(np.mean(diff)), "std": float(np.std(diff)), "t_p": float(tp)}
            summary[dom][r_str] = s_out
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", type=str, default="code_lm,mqar")
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--ranks", type=str, default="8,16,32,64,128,256")
    parser.add_argument("--seeds", type=str, default="100,101,102,103,104")
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--out", type=str, default="results_v2/causal_rank_intervention.json")
    args = parser.parse_args()

    domains = [x.strip() for x in args.domains.split(",") if x.strip()]
    ranks = [int(x) for x in args.ranks.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    device = get_device()
    print(f"[Causal Rank Intervention] device={device}, d_model={args.d_model} FIXED, domains={domains}, ranks={ranks}, seeds={seeds}")

    if os.path.exists(args.out):
        data = json.load(open(args.out))
    else:
        data = {"meta": {"d_model": args.d_model, "domains": domains, "ranks": ranks, "seeds": seeds, "steps": args.steps}, "runs": {}}

    t0 = time.time()
    for dom in domains:
        data["runs"].setdefault(dom, {})
        if dom == "code_lm":
            task = load_code_lm_3split(seq_len=96, d_model=args.d_model, n_layers=3, n_heads=4, d_ff=2 * args.d_model, max_train=2048, max_val_each=256, seed=42)
        else:
            task = load_mqar_3split(n_train=3000, n_val=500, n_test=500, d_model=args.d_model, n_layers=3, n_heads=4, d_ff=2 * args.d_model, seed=42)

        for r in ranks:
            r_str = str(r)
            data["runs"][dom].setdefault(r_str, {})
            print(f"\n=== {dom.upper()} | FIXED d={args.d_model} | Causal Rank r={r} ===", flush=True)
            for seed in seeds:
                s_str = str(seed)
                if s_str in data["runs"][dom][r_str]:
                    continue
                ts = time.time()
                rec: Dict[str, Any] = {}
                rec["Fixed"] = run_at_causal_rank(task, r, args.d_model, (0, 0, 0, 0, 0, 0), "F00_Coupled_MP2", args.steps, seed, device)
                singles = []
                for sm in SINGLE_MASKS:
                    res = run_at_causal_rank(task, r, args.d_model, sm, "F00_Coupled_MP2", args.steps, seed, device)
                    res["mask"] = "".join(str(b) for b in sm)
                    singles.append(res)
                rec["BestSingle_ValSel"] = max(singles, key=lambda x: x["val_utility_final"])
                rec["All6_MP2"] = run_at_causal_rank(task, r, args.d_model, (1, 1, 1, 1, 1, 1), "F00_Coupled_MP2", args.steps, seed, device)
                rec["All6_NaiveDale"] = run_at_causal_rank(task, r, args.d_model, (1, 1, 1, 1, 1, 1), "Bio_NaiveDale", args.steps, seed, device)
                rec["All6_MP3"] = run_at_causal_rank(task, r, args.d_model, (1, 1, 1, 1, 1, 1), "F11_MP3_Full", args.steps, seed, device)

                data["runs"][dom][r_str][s_str] = rec
                data["summary"] = summarize(data)
                save_json(data, args.out)
                adv = rec["All6_MP3"]["test_utility"] - rec["BestSingle_ValSel"]["test_utility"]
                print(
                    f"  {dom} r={r:3d} seed={seed} ({time.time()-ts:.1f}s) | "
                    f"MeasRank={rec['All6_MP3']['measured_eff_rank']:5.1f} | "
                    f"Fix={rec['Fixed']['test_utility']:+.4f} | 1Mod={rec['BestSingle_ValSel']['test_utility']:+.4f} | "
                    f"All6_MP3={rec['All6_MP3']['test_utility']:+.4f} | Adv={adv:+.4f}",
                    flush=True,
                )

    print(f"\n[Causal Rank Intervention] Completed in {(time.time()-t0)/60:.1f} min -> {args.out}")


if __name__ == "__main__":
    main()
