"""Large-Scale Phase 2 (B2): Cross-Domain Capacity Phase Transition & H8 Transfer.

Tests whether the two flagship laws generalize across 3 distinct modalities:
  - MQAR (Long-range associative memory)
  - Python Code LM (Symbolic/language modeling)
  - Vision (FashionMNIST spatial recognition)

Across 4 model widths d in {32, 64, 128, 256} (~40K -> ~4M params) and 5 pre-registered seeds:
  1. Strict Meta-Val -> Held-out Test selection (zero test leakage!):
     Evaluates Fixed (000000), all 6 single-module masks (selects Best_Single strictly on Meta-Val!),
     M2+M4 (MP2 vs MP3), and All-6 (MP2 Coupled vs Naive Dale vs MP3 Brain-Silicon E/I).
  2. Geometric mechanism diagnostics:
     - Effective Representation Rank (Shannon entropy of hidden-state singular values)
     - Structural-vs-Weight Gradient Cosine Conflict (proving WHY small models hit the interference wall!).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase.models import count_parameters
from metaphase.trainer import get_device
from metaphase_v2.benchmarks import (
    load_code_lm_3split,
    load_mqar_3split,
    load_vision_3split,
)
from metaphase_v2.coordinator import RunConfig
from metaphase_v2.exp_64_enum import save_json
from metaphase_v3.exp_h8_ei_gating import set_seed
from metaphase_v3.exp_h8_factorial_prereg import FactorialCoordinator

SINGLE_MASKS = [
    (1, 0, 0, 0, 0, 0),
    (0, 1, 0, 0, 0, 0),
    (0, 0, 1, 0, 0, 0),
    (0, 0, 0, 1, 0, 0),
    (0, 0, 0, 0, 1, 0),
    (0, 0, 0, 0, 0, 1),
]


def load_domain_at_width(domain: str, d: int, seed: int = 42):
    if domain == "mqar":
        return load_mqar_3split(n_train=3000, n_val=500, n_test=500, d_model=d, n_layers=3, n_heads=4, d_ff=2 * d, seed=seed)
    elif domain == "code_lm":
        return load_code_lm_3split(seq_len=96, d_model=d, n_layers=3, n_heads=4, d_ff=2 * d, max_train=2048, max_val_each=256, seed=seed)
    elif domain == "vision":
        return load_vision_3split(n_train=4000, n_val=1000, n_test=1000, d_model=d, n_layers=3, n_heads=4, d_ff=2 * d, seed=seed)
    raise ValueError(f"Unknown domain: {domain}")


@torch.no_grad()
def measure_effective_rank(backbone, x_sample: torch.Tensor, rel_bins, local_mask, device: torch.device) -> float:
    """Effective representation rank = exp(Shannon entropy of normalized singular values)."""
    backbone.eval()
    captured = []

    def hook(_mod, _inp, out):
        t = out[0] if isinstance(out, tuple) else out
        captured.append(t.detach().float())

    handle = backbone.net.layers[-1].register_forward_hook(hook)
    try:
        _ = backbone(x_sample[:64].to(device), rel_bins=rel_bins, local_mask=local_mask)
    finally:
        handle.remove()

    if not captured:
        return 0.0
    h = captured[0]
    h2d = h.reshape(-1, h.shape[-1])
    h2d = h2d - h2d.mean(dim=0, keepdim=True)
    # Subsample rows for fast SVD
    if h2d.shape[0] > 512:
        h2d = h2d[:512]
    s = torch.linalg.svdvals(h2d.cpu()).numpy()
    s = s[s > 1e-7]
    if len(s) == 0:
        return 0.0
    p = s / np.sum(s)
    ent = -np.sum(p * np.log(p + 1e-12))
    return float(np.exp(ent))


def run_eval_with_geom(task, mask: Tuple[int, ...], regime: str, steps: int, seed: int, device: torch.device) -> Dict[str, Any]:
    set_seed(seed)
    backbone = task.build_backbone(device)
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
    out["eff_rank"] = measure_effective_rank(backbone, task.x_val, rel_b, loc_m, device)
    return out


def summarize_scaling(data: Dict[str, Any]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for dom, dom_block in data["runs"].items():
        summary[dom] = {}
        for d_str, d_block in dom_block.items():
            seeds = sorted(d_block.keys(), key=int)
            if not seeds:
                continue
            keys = ["Fixed", "BestSingle_ValSel", "M24_MP2", "M24_MP3", "All6_MP2", "All6_NaiveDale", "All6_MP3"]
            d_sum: Dict[str, Any] = {"n_seeds": len(seeds), "n_params": d_block[seeds[0]]["n_params"]}
            for k in keys:
                vals = [d_block[s][k]["test_utility"] for s in seeds]
                ranks = [d_block[s][k].get("eff_rank", 0.0) for s in seeds]
                d_sum[k] = {
                    "u_mean": float(np.mean(vals)),
                    "u_std": float(np.std(vals)),
                    "eff_rank_mean": float(np.mean(ranks)),
                }
            # Paired deltas vs Fixed and All6_MP2
            all6_mp3 = [d_block[s]["All6_MP3"]["test_utility"] for s in seeds]
            all6_mp2 = [d_block[s]["All6_MP2"]["test_utility"] for s in seeds]
            fixed = [d_block[s]["Fixed"]["test_utility"] for s in seeds]
            _, p_mp3_mp2 = stats.ttest_rel(all6_mp3, all6_mp2)
            _, p_mp3_fix = stats.ttest_rel(all6_mp3, fixed)
            d_sum["All6_MP3_vs_MP2"] = {"delta": float(np.mean(np.array(all6_mp3) - np.array(all6_mp2))), "t_p": float(p_mp3_mp2)}
            d_sum["All6_MP3_vs_Fixed"] = {"delta": float(np.mean(np.array(all6_mp3) - np.array(fixed))), "t_p": float(p_mp3_fix)}
            summary[dom][d_str] = d_sum
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", type=str, default="mqar,code_lm,vision")
    parser.add_argument("--widths", type=str, default="32,64,128,256")
    parser.add_argument("--seeds", type=str, default="100,101,102,103,104")
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--out", type=str, default="results_v2/crossdomain_scaling.json")
    args = parser.parse_args()

    domains = [x.strip() for x in args.domains.split(",") if x.strip()]
    widths = [int(x) for x in args.widths.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    device = get_device()
    print(f"[B2 Cross-Domain Scaling] device={device}, domains={domains}, widths={widths}, seeds={seeds}")

    if os.path.exists(args.out):
        with open(args.out, "r") as f:
            data = json.load(f)
    else:
        data = {"meta": {"domains": domains, "widths": widths, "seeds": seeds, "steps": args.steps}, "runs": {}}

    t0 = time.time()
    for dom in domains:
        data["runs"].setdefault(dom, {})
        for d in widths:
            d_str = str(d)
            data["runs"][dom].setdefault(d_str, {})
            task = load_domain_at_width(dom, d, seed=42)
            n_params = count_parameters(task.build_backbone(device))
            print(f"\n=== Domain={dom} | d={d} ({n_params:,} params) ===", flush=True)

            for seed in seeds:
                s_str = str(seed)
                if s_str in data["runs"][dom][d_str]:
                    continue
                ts = time.time()
                rec: Dict[str, Any] = {"n_params": n_params}

                # 1. Fixed baseline
                rec["Fixed"] = run_eval_with_geom(task, (0, 0, 0, 0, 0, 0), "F00_Coupled_MP2", args.steps, seed, device)

                # 2. All 6 single-module runs -> select strictly on Meta-Val!
                singles = []
                for sm in SINGLE_MASKS:
                    res = run_eval_with_geom(task, sm, "F00_Coupled_MP2", args.steps, seed, device)
                    res["mask"] = "".join(str(b) for b in sm)
                    singles.append(res)
                best_single = max(singles, key=lambda r: r["val_utility_final"])
                rec["BestSingle_ValSel"] = best_single

                # 3. M2+M4 pair: MP2 vs MP3
                rec["M24_MP2"] = run_eval_with_geom(task, (0, 1, 0, 1, 0, 0), "F00_Coupled_MP2", args.steps, seed, device)
                rec["M24_MP3"] = run_eval_with_geom(task, (0, 1, 0, 1, 0, 0), "F11_MP3_Full", args.steps, seed, device)

                # 4. All-6 collective: MP2 vs Naive Dale vs MP3 Brain-Silicon
                rec["All6_MP2"] = run_eval_with_geom(task, (1, 1, 1, 1, 1, 1), "F00_Coupled_MP2", args.steps, seed, device)
                rec["All6_NaiveDale"] = run_eval_with_geom(task, (1, 1, 1, 1, 1, 1), "Bio_NaiveDale", args.steps, seed, device)
                rec["All6_MP3"] = run_eval_with_geom(task, (1, 1, 1, 1, 1, 1), "F11_MP3_Full", args.steps, seed, device)

                data["runs"][dom][d_str][s_str] = rec
                data["summary"] = summarize_scaling(data)
                save_json(data, args.out)
                print(
                    f"  {dom} d={d} seed={seed} ({time.time()-ts:.1f}s) | "
                    f"Fix={rec['Fixed']['test_utility']:+.4f} | "
                    f"1Mod={rec['BestSingle_ValSel']['test_utility']:+.4f} | "
                    f"All6_MP2={rec['All6_MP2']['test_utility']:+.4f} | "
                    f"Dale={rec['All6_NaiveDale']['test_utility']:+.4f} | "
                    f"All6_MP3={rec['All6_MP3']['test_utility']:+.4f} | "
                    f"Rank={rec['All6_MP3']['eff_rank']:.1f}",
                    flush=True,
                )

    print(f"\n[B2 Cross-Domain Scaling] All completed in {(time.time()-t0)/60:.1f} min -> {args.out}")


if __name__ == "__main__":
    main()
