"""Unit tests for MetaPhase 2.0 (protocol math, M1-M6 modules, 3-split benchmarks, 8 control modes)."""

from __future__ import annotations

import itertools
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase_v2.benchmarks import load_task
from metaphase_v2.coordinator import MetaPhaseV2Coordinator, RunConfig
from metaphase_v2.protocol import (
    MODULE_NAMES,
    compute_pairwise_synergy,
    compute_shapley_values,
    mask_to_bitstring,
)


def test_synergy_and_shapley_exact() -> None:
    """Verify exact Shapley efficiency (sum phi_i = U(1..1) - U(0..0)) and I_ij sign."""
    # Construct synthetic game: U(m) = 0.2*m0 + 0.3*m1 + 0.5*m0*m1 - 0.1*m2*m3
    u_map = {}
    for mask in itertools.product([0, 1], repeat=6):
        val = 1.0 + 0.2 * mask[0] + 0.3 * mask[1] + 0.5 * mask[0] * mask[1] - 0.1 * mask[2] * mask[3]
        u_map[mask_to_bitstring(mask)] = val

    syn = compute_pairwise_synergy(u_map, MODULE_NAMES)
    base_I = np.array(syn["base_synergy_matrix"])
    avg_I = np.array(syn["avg_synergy_matrix"])
    assert abs(base_I[0, 1] - 0.5) < 1e-9, f"Expected I_01=0.5, got {base_I[0, 1]}"
    assert abs(base_I[2, 3] - (-0.1)) < 1e-9, f"Expected I_23=-0.1, got {base_I[2, 3]}"
    assert abs(avg_I[0, 1] - 0.5) < 1e-9
    assert abs(avg_I[2, 3] - (-0.1)) < 1e-9

    shap = compute_shapley_values(u_map, MODULE_NAMES)
    total_shap = sum(shap.values())
    expected_delta = u_map["111111"] - u_map["000000"]
    assert abs(total_shap - expected_delta) < 1e-9, f"Shapley efficiency failed: {total_shap} != {expected_delta}"
    print("[PASS] test_synergy_and_shapley_exact")


def test_m6_compute_cost_reduction() -> None:
    """Verify M6 layer pruning physically reduces reported compute cost."""
    task = load_task("mqar", seed=42, smoke_test=True)
    device = torch.device("cpu")
    backbone = task.build_backbone(device)
    x = task.x_tr[:8].to(device)
    _, cost_full = backbone(x, layer_gates=[1.0, 1.0])
    _, cost_pruned = backbone(x, layer_gates=[1.0, 0.0])
    assert float(cost_pruned.item()) < float(cost_full.item()), "Pruned layer must reduce compute cost"
    print("[PASS] test_m6_compute_cost_reduction")


def test_all_8_modes_run_cleanly() -> None:
    """Verify all 8 experimental modes execute end-to-end with finite metrics."""
    device = torch.device("cpu")
    for task_name in ("mqar", "burgers", "vision", "code_lm"):
        task = load_task(task_name, seed=42, smoke_test=True)
        for mode in (
            "fixed",
            "orig_metaphase",
            "independent",
            "global_reward",
            "counterfactual",
            "multi_timescale",
            "adaptive_participation",
            "oracle",
        ):
            backbone = task.build_backbone(device)
            cfg = RunConfig(mode=mode, steps=12, batch_size=32, eval_every=6, seed=42)
            coord = MetaPhaseV2Coordinator(backbone, task.utility_spec, cfg, task_type=task.task_type, device=device)
            res = coord.train_and_evaluate(
                task.x_tr,
                task.y_tr,
                task.x_val,
                task.y_val,
                task.x_te,
                task.y_te,
                extra_metric_fn=task.extra_metric_fn,
                rel_bins=task.rel_bins,
                local_mask=task.local_mask,
            )
            assert np.isfinite(res["test"]["loss"]), f"{task_name}/{mode} produced non-finite test loss"
            assert np.isfinite(res["test"]["utility"]), f"{task_name}/{mode} produced non-finite test utility"
    print("[PASS] test_all_8_modes_run_cleanly (mqar + burgers + vision + code_lm x 8 modes)")


if __name__ == "__main__":
    test_synergy_and_shapley_exact()
    test_m6_compute_cost_reduction()
    test_all_8_modes_run_cleanly()
    print("\nAll MetaPhase 2.0 unit tests passed!")
