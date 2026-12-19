"""MetaPhase 3.0 Experiments:
  - Phase 3.1 (H7): Dual-Substrate (C_silicon vs C_bio) 5x5 Learning-Rule Phase Diagram
  - Phase 3.3 (H9): 4-Stage Regime-Shifting Lifelong Arena
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase_v3.environments import LifelongRegimeArena, RegimeEnvironment
from metaphase_v3.plasticity import LearningRuleEngine, MetaPhase3AdaptiveAgent, PlasticCircuit
from metaphase_v3.substrates import RULE_NAMES, BioSubstrate, SiliconSubstrate, SubstrateBase

NU_GRID = [0.0, 0.01, 0.04, 0.10, 0.25]
SIGMA_GRID = [0.0, 0.25, 0.50, 0.75, 1.0]


def save_json(data: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def eval_fixed_rule_on_cell(
    rule_name: str,
    nu: float,
    sigma: float,
    substrate: SubstrateBase,
    steps: int,
    lambda_cost: float,
    seed: int,
) -> Dict[str, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = RegimeEnvironment(nu=nu, sigma=sigma, seed=seed)
    model = PlasticCircuit(in_dim=16, hidden_dim=48, out_dim=6, seed=seed)
    engine = LearningRuleEngine(model)

    # For R5_frozen: pre-train 40 stationary steps first (crystallized skill), then freeze!
    if rule_name == "R5_frozen":
        pre_env = RegimeEnvironment(nu=0.0, sigma=0.0, seed=seed)
        for s in range(40):
            xp, yp, _ = pre_env.sample_step(s)
            engine.step("R1_backprop", xp, yp, is_sparse_reward=False, substrate=substrate)

    accs, costs, utils = [], [], []
    burn_in = steps // 5
    for s in range(steps):
        x, y, is_sparse = env.sample_step(s)
        res = engine.step(rule_name, x, y, is_sparse_reward=is_sparse, substrate=substrate)
        u = -(1.0 - res["acc"]) - lambda_cost * res["cost"]
        if s >= burn_in:
            accs.append(res["acc"])
            costs.append(res["cost"])
            utils.append(u)
    return {
        "acc": float(np.mean(accs)),
        "cost": float(np.mean(costs)),
        "utility": float(np.mean(utils)),
    }


def eval_adaptive_on_cell(
    nu: float,
    sigma: float,
    substrate: SubstrateBase,
    steps: int,
    lambda_cost: float,
    seed: int,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = RegimeEnvironment(nu=nu, sigma=sigma, seed=seed)
    agent = MetaPhase3AdaptiveAgent(
        in_dim=16, hidden_dim=48, out_dim=6, substrate=substrate, lambda_cost=lambda_cost, seed=seed
    )
    accs, costs, utils = [], [], []
    rule_counts = {r: 0 for r in RULE_NAMES}
    burn_in = steps // 5
    for s in range(steps):
        x, y, is_sparse = env.sample_step(s)
        res = agent.step(x, y, is_sparse_reward=is_sparse)
        if s >= burn_in:
            accs.append(res["acc"])
            costs.append(res["cost"])
            utils.append(res["utility"])
            rule_counts[res["rule"]] += 1
    dominant = max(rule_counts, key=lambda k: rule_counts[k])
    return {
        "acc": float(np.mean(accs)),
        "cost": float(np.mean(costs)),
        "utility": float(np.mean(utils)),
        "dominant_rule": dominant,
    }


def run_h7_phase_diagram(seeds: List[int], steps: int, lambda_cost: float, out_path: str) -> Dict[str, Any]:
    print(f"\n=== [MetaPhase 3.0 — H7] Dual-Substrate 5x5 Learning-Rule Phase Diagram ({len(seeds)} seeds, {steps} steps) ===")
    substrates: Dict[str, SubstrateBase] = {
        "silicon": SiliconSubstrate(),
        "bio": BioSubstrate(),
    }
    results: Dict[str, Any] = {"nu_grid": NU_GRID, "sigma_grid": SIGMA_GRID, "seeds": seeds, "substrates": {}}

    for sub_name, sub in substrates.items():
        grid_winners = []
        grid_adaptive_winners = []
        cells = {}
        regrets_adaptive = []
        regrets_fixed = {r: [] for r in RULE_NAMES}

        for i, nu in enumerate(NU_GRID):
            row_w, row_aw = [], []
            for j, sigma in enumerate(SIGMA_GRID):
                cell_rules = {}
                for r in RULE_NAMES:
                    runs = [eval_fixed_rule_on_cell(r, nu, sigma, sub, steps, lambda_cost, s) for s in seeds]
                    cell_rules[r] = {
                        "acc": float(np.mean([x["acc"] for x in runs])),
                        "cost": float(np.mean([x["cost"] for x in runs])),
                        "utility": float(np.mean([x["utility"] for x in runs])),
                    }
                adp_runs = [eval_adaptive_on_cell(nu, sigma, sub, steps, lambda_cost, s) for s in seeds]
                adp_u = float(np.mean([x["utility"] for x in adp_runs]))
                adp_acc = float(np.mean([x["acc"] for x in adp_runs]))
                # Majority dominant rule across seeds
                dom_votes = [x["dominant_rule"] for x in adp_runs]
                adp_dom = max(set(dom_votes), key=dom_votes.count)

                winner = max(RULE_NAMES, key=lambda r: cell_rules[r]["utility"])
                oracle_u = cell_rules[winner]["utility"]

                regrets_adaptive.append(max(0.0, oracle_u - adp_u))
                for r in RULE_NAMES:
                    regrets_fixed[r].append(max(0.0, oracle_u - cell_rules[r]["utility"]))

                row_w.append(winner)
                row_aw.append(adp_dom)
                cells[f"{i}_{j}"] = {
                    "nu": nu,
                    "sigma": sigma,
                    "winner": winner,
                    "oracle_u": oracle_u,
                    "rules": cell_rules,
                    "adaptive": {"acc": adp_acc, "utility": adp_u, "dominant_rule": adp_dom},
                }
            grid_winners.append(row_w)
            grid_adaptive_winners.append(row_aw)

        # Phase counts
        phase_counts = {r: sum(row.count(r) for row in grid_winners) for r in RULE_NAMES}
        mean_regret_fixed = {r: float(np.mean(v)) for r, v in regrets_fixed.items()}
        mean_regret_adp = float(np.mean(regrets_adaptive))
        best_single_regret = min(mean_regret_fixed.values())
        print(f"  [{sub_name.upper():7s}] Phase counts: {phase_counts}")
        print(f"           Mean Regret -> Adaptive: {mean_regret_adp:.4f} | Best Single Fixed: {best_single_regret:.4f} | Per-rule: { {k: round(v,4) for k,v in mean_regret_fixed.items()} }")

        results["substrates"][sub_name] = {
            "grid_winners": grid_winners,
            "grid_adaptive_winners": grid_adaptive_winners,
            "phase_counts": phase_counts,
            "mean_regret_adaptive": mean_regret_adp,
            "mean_regret_fixed": mean_regret_fixed,
            "cells": cells,
        }

    # Compute Substrate Mismatch Rate (% of 25 cells where Bio winner != Silicon winner)
    sil_w = results["substrates"]["silicon"]["grid_winners"]
    bio_w = results["substrates"]["bio"]["grid_winners"]
    mismatch = sum(
        1 for i in range(len(NU_GRID)) for j in range(len(SIGMA_GRID)) if sil_w[i][j] != bio_w[i][j]
    )
    mismatch_rate = mismatch / (len(NU_GRID) * len(SIGMA_GRID))
    results["substrate_mismatch_cells"] = mismatch
    results["substrate_mismatch_rate"] = mismatch_rate
    print(f"\n  >>> SUBSTRATE MISMATCH LAW: {mismatch}/25 cells ({mismatch_rate*100:.1f}%) have DIFFERENT optimal learning rules between Bio and Silicon!")
    save_json(results, out_path)
    return results


def run_h9_lifelong_arena(seeds: List[int], out_path: str) -> Dict[str, Any]:
    print(f"\n=== [MetaPhase 3.0 — H9] 4-Stage Regime-Shifting Lifelong Arena ({len(seeds)} seeds, 800 steps) ===")
    substrates: Dict[str, SubstrateBase] = {
        "silicon": SiliconSubstrate(),
        "bio": BioSubstrate(),
    }
    out: Dict[str, Any] = {"stages": list(LifelongRegimeArena.STAGES), "seeds": seeds, "substrates": {}}

    for sub_name, sub in substrates.items():
        methods = list(RULE_NAMES) + ["MetaPhase3_Adaptive"]
        method_res: Dict[str, Any] = {}
        for m in methods:
            all_u_curves, all_acc_curves = [], []
            stage_utils = {0: [], 1: [], 2: [], 3: []}
            rule_traj_seeds = []

            for seed in seeds:
                torch.manual_seed(seed)
                np.random.seed(seed)
                arena = LifelongRegimeArena(seed=seed)
                if m == "MetaPhase3_Adaptive":
                    agent = MetaPhase3AdaptiveAgent(16, 48, 6, substrate=sub, lambda_cost=0.35, seed=seed)
                else:
                    model = PlasticCircuit(16, 48, 6, seed=seed)
                    engine = LearningRuleEngine(model)
                    # Fair comparison: ALL methods start from the exact same scratch initialization!
                    # (No free oracle pre-training for R5_frozen in the lifelong arena.)

                u_curve, acc_curve, r_traj = [], [], []
                for step in range(800):
                    x, y, is_sparse, lam, st_idx = arena.sample_step(step)
                    if m == "MetaPhase3_Adaptive":
                        res = agent.step(x, y, is_sparse_reward=is_sparse, lambda_override=lam)
                        u = res["utility"]
                        r_traj.append(res["rule_idx"])
                    else:
                        res = engine.step(m, x, y, is_sparse_reward=is_sparse, substrate=sub)
                        u = -(1.0 - res["acc"]) - lam * res["cost"]
                        r_traj.append(RULE_NAMES.index(m))
                    u_curve.append(u)
                    acc_curve.append(res["acc"])
                    stage_utils[st_idx].append(u)

                all_u_curves.append(u_curve)
                all_acc_curves.append(acc_curve)
                rule_traj_seeds.append(r_traj)

            mean_u = float(np.mean(all_u_curves))
            mean_acc = float(np.mean(all_acc_curves))
            per_stage = {f"S{k+1}": float(np.mean(v)) for k, v in stage_utils.items()}
            print(f"  [{sub_name:7s}] {m:20s} | mean_acc={mean_acc:.3f} | mean_U={mean_u:.4f} | stages={ {k: round(v,3) for k,v in per_stage.items()} }")

            # Downsample trajectories to 10-step bins (80 points) for compact JSON & clean plots
            u_arr = np.mean(all_u_curves, axis=0).reshape(80, 10).mean(axis=1).tolist()
            acc_arr = np.mean(all_acc_curves, axis=0).reshape(80, 10).mean(axis=1).tolist()
            method_res[m] = {
                "mean_acc": mean_acc,
                "mean_utility": mean_u,
                "per_stage_utility": per_stage,
                "u_curve_binned": u_arr,
                "acc_curve_binned": acc_arr,
                "rule_traj_seed0": rule_traj_seeds[0] if m == "MetaPhase3_Adaptive" else [],
            }
        out["substrates"][sub_name] = method_res

    save_json(out, out_path)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="MetaPhase 3.0 Phase 3.1 (H7) + Phase 3.3 (H9) Runner")
    parser.add_argument("--seeds", type=str, default="42,101,202,303,404")
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--lambda-cost", type=float, default=0.35)
    parser.add_argument("--out-dir", type=str, default="results_v3")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    seeds = [42] if args.smoke_test else [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    steps = 40 if args.smoke_test else args.steps
    t0 = time.perf_counter()

    run_h7_phase_diagram(seeds, steps, args.lambda_cost, os.path.join(args.out_dir, "phase_diagram_h7.json"))
    run_h9_lifelong_arena(seeds, os.path.join(args.out_dir, "lifelong_arena_h9.json"))
    print(f"\nMetaPhase 3.0 experiments finished in {time.perf_counter() - t0:.1f}s!")


if __name__ == "__main__":
    main()
