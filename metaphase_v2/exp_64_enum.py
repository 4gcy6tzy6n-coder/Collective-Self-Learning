"""MetaPhase 2.0 Stage-1 Runner: 2^6=64 Participation Enumeration + 8 Control Groups + H1-H5 Analysis.

Designed to run seamlessly on both local MPS/CPU (smoke-test) and Google Colab GPU (full multi-seed).

Examples:
  # Local quick smoke test (~10-20s)
  python3 -u metaphase_v2/exp_64_enum.py --task mqar --mode all --smoke-test

  # Full Colab GPU run (64 masks + 8 controls x 3 seeds)
  python3 -u metaphase_v2/exp_64_enum.py --task mqar --mode all --seeds 42,101,202 --steps 300
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase.trainer import get_device, summarize_seeds
from metaphase_v2.benchmarks import TaskBundle, load_task
from metaphase_v2.coordinator import MetaPhaseV2Coordinator, RunConfig
from metaphase_v2.protocol import (
    MODULE_NAMES,
    compute_pairwise_synergy,
    compute_shapley_values,
    mask_to_bitstring,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(data: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def run_single(
    task: TaskBundle,
    mode: str,
    mask: Tuple[int, ...],
    steps: int,
    seed: int,
    device: torch.device,
    batch_size: int = 64,
) -> Dict[str, Any]:
    set_seed(seed)
    backbone = task.build_backbone(device)
    cfg = RunConfig(
        mode=mode,
        participation_mask=mask,
        steps=steps,
        batch_size=batch_size,
        eval_every=max(steps // 5, 10),
        seed=seed,
    )
    coord = MetaPhaseV2Coordinator(
        backbone=backbone,
        utility_spec=task.utility_spec,
        config=cfg,
        task_type=task.task_type,
        device=device,
    )
    return coord.train_and_evaluate(
        task.x_tr,
        task.y_tr,
        task.x_val,
        task.y_val,
        task.x_te,
        task.y_te,
        extra_metric_fn=task.extra_metric_fn,
        rel_bins=task.rel_bins.to(device) if task.rel_bins is not None else None,
        local_mask=task.local_mask.to(device) if task.local_mask is not None else None,
    )


def analyze_hypotheses(
    enum_results: Optional[Dict[str, Any]],
    control_results: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute quantitative H1-H5 diagnostic metrics from experiment logs."""
    report: Dict[str, Any] = {}

    if control_results:
        # H1: Global Coordination (multi_timescale) vs Independent Local Optimization
        ind = control_results.get("independent", {}).get("summary", {})
        mts = control_results.get("multi_timescale", {}).get("summary", {})
        grew = control_results.get("global_reward", {}).get("summary", {})
        cf = control_results.get("counterfactual", {}).get("summary", {})
        adp = control_results.get("adaptive_participation", {}).get("summary", {})

        if ind and mts:
            report["H1_global_vs_independent"] = {
                "independent_test_u": ind["test_utility"]["mean"],
                "multi_timescale_test_u": mts["test_utility"]["mean"],
                "delta_u": mts["test_utility"]["mean"] - ind["test_utility"]["mean"],
                "supported": bool(mts["test_utility"]["mean"] > ind["test_utility"]["mean"]),
            }

            # H2: Functional Sacrifice — local metric drops while global test utility rises
            sacrifices = {}
            ind_runs = control_results["independent"]["runs"]
            mts_runs = control_results["multi_timescale"]["runs"]
            for m in MODULE_NAMES:
                ind_loc = float(np.mean([r["local_metrics"][m] for r in ind_runs]))
                mts_loc = float(np.mean([r["local_metrics"][m] for r in mts_runs]))
                sacrificed = (mts_loc < ind_loc) and (mts["test_utility"]["mean"] > ind["test_utility"]["mean"])
                sacrifices[m] = {
                    "independent_local": ind_loc,
                    "global_local": mts_loc,
                    "local_delta": mts_loc - ind_loc,
                    "functional_sacrifice": bool(sacrificed),
                }
            report["H2_functional_sacrifice"] = {
                "per_module": sacrifices,
                "n_sacrificing_modules": sum(1 for v in sacrifices.values() if v["functional_sacrifice"]),
            }

        if cf and mts:
            report["H4_timescale_separation"] = {
                "single_timescale_cf_test_u": cf["test_utility"]["mean"],
                "multi_timescale_test_u": mts["test_utility"]["mean"],
                "delta_u": mts["test_utility"]["mean"] - cf["test_utility"]["mean"],
                "single_ts_risk": cf["test_risk"]["mean"],
                "multi_ts_risk": mts["test_risk"]["mean"],
            }

        if adp and grew:
            report["H3_H5_adaptive_participation"] = {
                "adaptive_test_u_net": adp["test_utility_net"]["mean"],
                "all_active_global_u_net": grew["test_utility_net"]["mean"],
                "discovered_masks": [r["final_mask"] for r in control_results["adaptive_participation"]["runs"]],
            }

    if enum_results:
        # H3: Utility vs number of active modules k = 0..6
        by_k: Dict[int, List[float]] = {k: [] for k in range(len(MODULE_NAMES) + 1)}
        by_k_net: Dict[int, List[float]] = {k: [] for k in range(len(MODULE_NAMES) + 1)}
        for bits, entry in enum_results["masks"].items():
            k = bits.count("1")
            by_k[k].append(entry["test_utility_mean"])
            by_k_net[k].append(entry["test_utility_net_mean"])

        curve = {
            str(k): {
                "count": len(by_k[k]),
                "mean_u": float(np.mean(by_k[k])) if by_k[k] else None,
                "max_u": float(np.max(by_k[k])) if by_k[k] else None,
                "mean_u_net": float(np.mean(by_k_net[k])) if by_k_net[k] else None,
                "max_u_net": float(np.max(by_k_net[k])) if by_k_net[k] else None,
            }
            for k in range(len(MODULE_NAMES) + 1)
        }
        report["H3_participation_curve"] = curve
        report["oracle_mask"] = enum_results["oracle_mask"]
        report["oracle_mask_net"] = enum_results["oracle_mask_net"]
        report["shapley_values"] = enum_results["shapley_values"]

    return report


def run_enum64(
    task: TaskBundle,
    seeds: List[int],
    steps: int,
    device: torch.device,
    out_path: str,
    smoke_test: bool = False,
    mask_start: int = 0,
    mask_end: int = 64,
) -> Dict[str, Any]:
    all_masks = list(itertools.product([0, 1], repeat=len(MODULE_NAMES)))
    if smoke_test:
        # In smoke-test mode, run a structured 10-mask subset covering k=0,1,2,3,6 + pairs for synergy
        all_masks = [
            (0, 0, 0, 0, 0, 0),
            (1, 0, 0, 0, 0, 0),
            (0, 1, 0, 0, 0, 0),
            (0, 0, 1, 0, 0, 0),
            (0, 0, 0, 1, 0, 0),
            (1, 1, 0, 0, 0, 0),
            (0, 1, 1, 0, 0, 0),
            (1, 0, 1, 0, 0, 0),
            (0, 1, 1, 0, 1, 1),
            (1, 1, 1, 1, 1, 1),
        ]
    else:
        all_masks = all_masks[mask_start:mask_end]

    print(f"\n=== [MetaPhase 2.0] Enumeration ({len(all_masks)} masks x {len(seeds)} seeds, task={task.name}, device={device}) ===")
    masks_data: Dict[str, Any] = {}
    u_test_map: Dict[str, float] = {}
    u_net_map: Dict[str, float] = {}

    for idx, mask in enumerate(all_masks, start=1):
        bits = mask_to_bitstring(mask)
        runs = []
        for s in seeds:
            mode = "fixed" if sum(mask) == 0 else "multi_timescale"
            res = run_single(task, mode=mode, mask=mask, steps=steps, seed=s, device=device)
            runs.append(res)

        u_vals = [r["test"]["utility"] for r in runs]
        u_net_vals = [r["test"]["utility_net"] for r in runs]
        loss_vals = [r["test"]["loss"] for r in runs]
        cost_vals = [r["test"]["cost"] for r in runs]

        u_mean = float(np.mean(u_vals))
        u_net_mean = float(np.mean(u_net_vals))
        u_test_map[bits] = u_mean
        u_net_map[bits] = u_net_mean

        masks_data[bits] = {
            "mask": list(mask),
            "n_active": sum(mask),
            "test_utility_mean": u_mean,
            "test_utility_std": float(np.std(u_vals, ddof=1)) if len(u_vals) > 1 else 0.0,
            "test_utility_net_mean": u_net_mean,
            "test_loss_mean": float(np.mean(loss_vals)),
            "test_cost_mean": float(np.mean(cost_vals)),
            "runs": runs,
        }
        print(
            f"  [{idx:02d}/{len(all_masks):02d}] mask={bits} (k={sum(mask)}) | "
            f"test_loss={np.mean(loss_vals):.4f} cost={np.mean(cost_vals):.3f} "
            f"U_test={u_mean:.4f} U_net={u_net_mean:.4f}"
        )
        if idx % 8 == 0:
            save_json({"task": task.name, "completed": idx, "total": len(all_masks), "masks": masks_data}, out_path)

    oracle_mask = max(u_test_map, key=lambda k: u_test_map[k])
    oracle_mask_net = max(u_net_map, key=lambda k: u_net_map[k])
    synergy = compute_pairwise_synergy(u_test_map, MODULE_NAMES)
    shapley = compute_shapley_values(u_test_map, MODULE_NAMES)

    out = {
        "task": task.name,
        "is_full_64": len(all_masks) == 64,
        "seeds": seeds,
        "steps": steps,
        "oracle_mask": oracle_mask,
        "oracle_utility": u_test_map[oracle_mask],
        "oracle_mask_net": oracle_mask_net,
        "oracle_utility_net": u_net_map[oracle_mask_net],
        "synergy": synergy,
        "shapley_values": shapley,
        "masks": masks_data,
    }
    save_json(out, out_path)
    return out


def run_8_controls(
    task: TaskBundle,
    seeds: List[int],
    steps: int,
    device: torch.device,
    oracle_mask_bits: str,
    out_path: str,
) -> Dict[str, Any]:
    oracle_tuple = tuple(1 if c == "1" else 0 for c in oracle_mask_bits)
    control_specs = [
        ("fixed", (0, 0, 0, 0, 0, 0)),
        ("orig_metaphase", (0, 1, 0, 0, 0, 0)),
        ("independent", (1, 1, 1, 1, 1, 1)),
        ("global_reward", (1, 1, 1, 1, 1, 1)),
        ("counterfactual", (1, 1, 1, 1, 1, 1)),
        ("multi_timescale", (1, 1, 1, 1, 1, 1)),
        ("adaptive_participation", (1, 1, 1, 1, 1, 1)),
        ("oracle", oracle_tuple),
    ]

    print(f"\n=== [MetaPhase 2.0] 8 Control Groups ({len(seeds)} seeds, task={task.name}, oracle={oracle_mask_bits}) ===")
    results: Dict[str, Any] = {}
    for mode, mask in control_specs:
        runs = [run_single(task, mode=mode, mask=mask, steps=steps, seed=s, device=device) for s in seeds]
        summary = {
            "test_loss": summarize_seeds([r["test"]["loss"] for r in runs]),
            "test_cost": summarize_seeds([r["test"]["cost"] for r in runs]),
            "test_risk": summarize_seeds([r["test"]["risk"] for r in runs]),
            "test_utility": summarize_seeds([r["test"]["utility"] for r in runs]),
            "test_utility_net": summarize_seeds([r["test"]["utility_net"] for r in runs]),
            "wall_time_sec": summarize_seeds([r["wall_time_sec"] for r in runs]),
        }
        results[mode] = {"runs": runs, "summary": summary}
        print(
            f"  {mode:23s} | mask={runs[0]['final_mask']} | "
            f"loss={summary['test_loss']['mean']:.4f} "
            f"cost={summary['test_cost']['mean']:.3f} "
            f"U_test={summary['test_utility']['mean']:.4f} "
            f"U_net={summary['test_utility_net']['mean']:.4f} "
            f"({summary['wall_time_sec']['mean']:.1f}s)"
        )

    save_json(results, out_path)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="MetaPhase 2.0 Stage-1 Experiment Runner")
    parser.add_argument("--task", type=str, default="mqar", choices=["mqar", "burgers", "vision", "code_lm"])
    parser.add_argument("--mode", type=str, default="all", choices=["enum64", "controls", "all"])
    parser.add_argument("--seeds", type=str, default="42,101,202")
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--out-dir", type=str, default="results_v2")
    parser.add_argument("--mask-start", type=int, default=0)
    parser.add_argument("--mask-end", type=int, default=64)
    parser.add_argument("--oracle-mask", type=str, default="011011")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    device = get_device()
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if args.smoke_test:
        seeds = [42]
        steps = 40
    else:
        steps = args.steps

    task = load_task(args.task, seed=42, smoke_test=args.smoke_test)
    t0 = time.perf_counter()

    enum_res = None
    ctrl_res = None
    oracle_bits = args.oracle_mask

    if args.mode in ("enum64", "all"):
        is_shard = (not args.smoke_test) and (args.mask_start != 0 or args.mask_end != 64)
        suffix = f"_shard_{args.mask_start}_{args.mask_end}" if is_shard else ""
        enum_path = os.path.join(args.out_dir, f"{args.task}_enum64{suffix}.json")
        enum_res = run_enum64(
            task,
            seeds=seeds,
            steps=steps,
            device=device,
            out_path=enum_path,
            smoke_test=args.smoke_test,
            mask_start=args.mask_start,
            mask_end=args.mask_end,
        )
        oracle_bits = enum_res["oracle_mask"]

    if args.mode in ("controls", "all"):
        ctrl_path = os.path.join(args.out_dir, f"{args.task}_controls8.json")
        ctrl_res = run_8_controls(task, seeds=seeds, steps=steps, device=device, oracle_mask_bits=oracle_bits, out_path=ctrl_path)

    hypotheses = analyze_hypotheses(enum_res, ctrl_res)
    summary_path = os.path.join(args.out_dir, f"{args.task}_summary.json")
    save_json(
        {
            "task": args.task,
            "device": str(device),
            "smoke_test": args.smoke_test,
            "total_wall_sec": round(time.perf_counter() - t0, 2),
            "hypotheses": hypotheses,
        },
        summary_path,
    )
    print(f"\nSaved MetaPhase 2.0 summary to {summary_path} (total {time.perf_counter() - t0:.1f}s).")


if __name__ == "__main__":
    main()
