"""MetaPhase 2.0 Experiment H6: Capacity-Gated Collective Plasticity & Synergy Scaling.

Tests whether scaling model parameter capacity (d_model in {32, 64, 128, 256}) shifts:
  1. Optimal active module count k*(N) from narrow specialization (k* ~ 1-2) toward collective adaptation
  2. All-6 vs. Fixed utility gap Delta_U_all6(N) = U(111111) - U(000000)
  3. Pairwise module synergy I_ij(N) from negative interference (I_ij < 0) toward positive cooperation (I_ij > 0)
  4. Online adaptive_participation discovered sparsity k_adapt(N)

Supports sharding by `--dims 32,64` (local MPS) and `--dims 128,256` (Colab T4) and merging.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase.models import count_parameters
from metaphase.trainer import get_device, summarize_seeds
from metaphase_v2.benchmarks import load_code_lm_3split, load_mqar_3split
from metaphase_v2.exp_64_enum import run_single, save_json
from metaphase_v2.protocol import MODULE_NAMES, mask_to_bitstring

# Structured 19-mask lattice covering k=0..6 + all 6 singletons + 6 key pairs for exact base I_ij
H6_MASKS: List[Tuple[int, ...]] = [
    # k = 0
    (0, 0, 0, 0, 0, 0),
    # k = 1 (all 6 singletons -> enables exact base-context I_ij = U_11 - U_10 - U_01 + U_00)
    (1, 0, 0, 0, 0, 0),
    (0, 1, 0, 0, 0, 0),
    (0, 0, 1, 0, 0, 0),
    (0, 0, 0, 1, 0, 0),
    (0, 0, 0, 0, 1, 0),
    (0, 0, 0, 0, 0, 1),
    # k = 2 (6 canonical pairs spanning synergy & interference regimes)
    (0, 0, 0, 1, 0, 1),  # M4+M6 (MQAR small-scale oracle)
    (1, 1, 0, 0, 0, 0),  # M1+M2 (Burgers oracle)
    (0, 1, 1, 0, 0, 0),  # M2+M3 (Code LM net oracle)
    (0, 1, 0, 1, 0, 0),  # M2+M4 (Arch+Optim classic interference pair)
    (0, 0, 1, 1, 0, 0),  # M3+M4 (Loss+Optim)
    (0, 1, 0, 0, 0, 1),  # M2+M6 (Arch+Compute)
    # k = 3
    (0, 0, 1, 1, 0, 1),  # M3+M4+M6
    (1, 0, 1, 0, 0, 1),  # M1+M3+M6
    # k = 4
    (0, 1, 0, 1, 1, 1),  # Vision oracle
    (1, 0, 1, 1, 0, 1),  # M1+M3+M4+M6
    # k = 5
    (1, 1, 0, 1, 1, 1),  # Code LM oracle
    # k = 6
    (1, 1, 1, 1, 1, 1),  # All 6 active
]

KEY_PAIRS: List[Tuple[int, int, str]] = [
    (3, 5, "M4_optim+M6_compute"),
    (0, 1, "M1_data+M2_arch"),
    (1, 2, "M2_arch+M3_loss"),
    (1, 3, "M2_arch+M4_optim"),
    (2, 3, "M3_loss+M4_optim"),
    (1, 5, "M2_arch+M6_compute"),
]


def build_scaled_task(task_name: str, d_model: int, smoke_test: bool = False):
    n_heads = 4 if d_model >= 32 else 2
    d_ff = d_model * 2
    if task_name == "mqar":
        if smoke_test:
            return load_mqar_3split(n_train=256, n_val=96, n_test=96, d_model=d_model, n_layers=3, n_heads=n_heads, d_ff=d_ff, seed=42)
        return load_mqar_3split(n_train=2048, n_val=512, n_test=512, d_model=d_model, n_layers=3, n_heads=n_heads, d_ff=d_ff, seed=42)
    if task_name == "code_lm":
        if smoke_test:
            return load_code_lm_3split(seq_len=64, max_train=256, max_val_each=64, d_model=d_model, n_layers=3, n_heads=n_heads, d_ff=d_ff, seed=42)
        return load_code_lm_3split(seq_len=96, max_train=2048, max_val_each=256, d_model=d_model, n_layers=3, n_heads=n_heads, d_ff=d_ff, seed=42)
    raise ValueError(f"Unsupported H6 task: {task_name}")


def run_scale(
    task_name: str,
    d_model: int,
    seeds: List[int],
    steps: int,
    device: torch.device,
    smoke_test: bool = False,
    full_64: bool = False,
    resume_masks: Optional[Dict[str, Any]] = None,
    ckpt_path: Optional[str] = None,
) -> Dict[str, Any]:
    import itertools
    task = build_scaled_task(task_name, d_model=d_model, smoke_test=smoke_test)
    probe_net = task.build_backbone(torch.device("cpu"))
    n_params = count_parameters(probe_net)
    del probe_net

    if smoke_test:
        masks_to_run = H6_MASKS[:8] + [H6_MASKS[-1]]
    elif full_64:
        masks_to_run = list(itertools.product([0, 1], repeat=len(MODULE_NAMES)))
    else:
        masks_to_run = H6_MASKS
    print(f"\n=== [H6 Scaling] task={task_name} d_model={d_model} (params={n_params:,}) | {len(masks_to_run)} masks + adaptive x {len(seeds)} seeds on {device} ===", flush=True)

    masks_data: Dict[str, Any] = dict(resume_masks) if resume_masks else {}
    u_map: Dict[str, float] = {b: v["test_utility"]["mean"] for b, v in masks_data.items()}
    u_net_map: Dict[str, float] = {b: v["test_utility_net"]["mean"] for b, v in masks_data.items()}

    for idx, mask in enumerate(masks_to_run, 1):
        bits = mask_to_bitstring(mask)
        if bits in masks_data:
            continue
        mode = "fixed" if sum(mask) == 0 else "multi_timescale"
        runs = [run_single(task, mode=mode, mask=mask, steps=steps, seed=s, device=device) for s in seeds]
        u_vals = [r["test"]["utility"] for r in runs]
        u_net_vals = [r["test"]["utility_net"] for r in runs]
        loss_vals = [r["test"]["loss"] for r in runs]
        cost_vals = [r["test"]["cost"] for r in runs]

        u_mean = float(np.mean(u_vals))
        u_net_mean = float(np.mean(u_net_vals))
        u_map[bits] = u_mean
        u_net_map[bits] = u_net_mean
        masks_data[bits] = {
            "mask": list(mask),
            "n_active": sum(mask),
            "test_utility": summarize_seeds(u_vals),
            "test_utility_net": summarize_seeds(u_net_vals),
            "test_loss": summarize_seeds(loss_vals),
            "test_cost": summarize_seeds(cost_vals),
        }
        print(
            f"  [d={d_model:3d} {len(masks_data):02d}/{len(masks_to_run):02d}] mask={bits} (k={sum(mask)}) | "
            f"loss={np.mean(loss_vals):.4f} cost={np.mean(cost_vals):.3f} U={u_mean:.4f} U_net={u_net_mean:.4f}",
            flush=True,
        )
        if ckpt_path and len(masks_data) % 8 == 0:
            save_json({"d_model": d_model, "n_params": n_params, "completed": len(masks_data), "masks": masks_data}, ckpt_path)

    # Also run adaptive_participation at this scale
    adp_runs = [
        run_single(task, mode="adaptive_participation", mask=(1, 1, 1, 1, 1, 1), steps=steps, seed=s, device=device)
        for s in seeds
    ]
    adp_summary = {
        "discovered_masks": [r["final_mask"] for r in adp_runs],
        "mean_k": float(np.mean([r["n_active"] for r in adp_runs])),
        "test_utility": summarize_seeds([r["test"]["utility"] for r in adp_runs]),
        "test_utility_net": summarize_seeds([r["test"]["utility_net"] for r in adp_runs]),
        "test_loss": summarize_seeds([r["test"]["loss"] for r in adp_runs]),
        "test_cost": summarize_seeds([r["test"]["cost"] for r in adp_runs]),
    }
    print(
        f"  [d={d_model:3d} ADAPT] masks={adp_summary['discovered_masks']} (mean_k={adp_summary['mean_k']:.2f}) | "
        f"loss={adp_summary['test_loss']['mean']:.4f} U={adp_summary['test_utility']['mean']:.4f} U_net={adp_summary['test_utility_net']['mean']:.4f}",
        flush=True,
    )

    # Compute exact base-context pairwise synergies I_ij = U_11 - U_10 - U_01 + U_00
    pair_synergies: Dict[str, float] = {}
    u00 = u_map["000000"]
    for i, j, label in KEY_PAIRS:
        b10 = ["0"] * 6
        b10[i] = "1"
        b01 = ["0"] * 6
        b01[j] = "1"
        b11 = ["0"] * 6
        b11[i] = "1"
        b11[j] = "1"
        k10, k01, k11 = "".join(b10), "".join(b01), "".join(b11)
        if k10 in u_map and k01 in u_map and k11 in u_map:
            pair_synergies[label] = float(u_map[k11] - u_map[k10] - u_map[k01] + u00)

    # Compute U_max(k) curve and optimal k*(N)
    by_k: Dict[int, List[float]] = {}
    for bits, u in u_map.items():
        by_k.setdefault(bits.count("1"), []).append(u)
    k_curve = {
        str(k): {"mean_u": float(np.mean(vs)), "max_u": float(np.max(vs)), "count": len(vs)}
        for k, vs in sorted(by_k.items())
    }
    best_bits = max(u_map, key=lambda b: u_map[b])
    best_net_bits = max(u_net_map, key=lambda b: u_net_map[b])

    return {
        "d_model": d_model,
        "n_params": n_params,
        "best_mask": best_bits,
        "best_k": best_bits.count("1"),
        "best_u": u_map[best_bits],
        "best_net_mask": best_net_bits,
        "best_net_k": best_net_bits.count("1"),
        "best_net_u": u_net_map[best_net_bits],
        "fixed_u": u00,
        "all6_u": u_map["111111"],
        "all6_minus_fixed": float(u_map["111111"] - u00),
        "mean_pair_synergy": float(np.mean(list(pair_synergies.values()))) if pair_synergies else 0.0,
        "pair_synergies": pair_synergies,
        "k_curve": k_curve,
        "adaptive": adp_summary,
        "masks": masks_data,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MetaPhase 2.0 H6 Capacity-Synergy Scaling Experiment")
    parser.add_argument("--task", type=str, default="mqar", choices=["mqar", "code_lm"])
    parser.add_argument("--dims", type=str, default="32,64,128,256")
    parser.add_argument("--seeds", type=str, default="42,101,202")
    parser.add_argument("--steps", type=int, default=260)
    parser.add_argument("--out-dir", type=str, default="results_v2_h6")
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--full-64", action="store_true")
    parser.add_argument("--resume-from", type=str, default="")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    device = get_device()
    dims = [int(x.strip()) for x in args.dims.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    steps = 30 if args.smoke_test else args.steps
    if args.smoke_test:
        seeds = [42]
        dims = [32, 64]

    resume_data = {}
    if args.resume_from and os.path.exists(args.resume_from):
        rd = json.load(open(args.resume_from))
        resume_data = rd.get("scales", {})

    t0 = time.perf_counter()
    scales: Dict[str, Any] = {}
    suffix = f"_{args.tag}" if args.tag else ""
    out_path = os.path.join(args.out_dir, f"h6_{args.task}{suffix}.json")

    for d in dims:
        prev_masks = resume_data.get(str(d), {}).get("masks", {})
        ckpt_p = os.path.join(args.out_dir, f"h6_{args.task}_d{d}_ckpt.json")
        scales[str(d)] = run_scale(
            args.task,
            d_model=d,
            seeds=seeds,
            steps=steps,
            device=device,
            smoke_test=args.smoke_test,
            full_64=args.full_64,
            resume_masks=prev_masks,
            ckpt_path=ckpt_p,
        )
        save_json(
            {
                "task": args.task,
                "device": str(device),
                "seeds": seeds,
                "steps": steps,
                "wall_sec": round(time.perf_counter() - t0, 2),
                "scales": scales,
            },
            out_path,
        )
    print(f"\nSaved H6 scaling results to {out_path} ({time.perf_counter() - t0:.1f}s).", flush=True)


if __name__ == "__main__":
    main()
