"""High-Power 15-Seed Statistical Significance Extension for MetaPhase 3.0 H8 (d=64, 128).

Appends 10 fresh independent seeds [505..1414] to the existing 5-seed rebuttal runs [42..404]
on the exact co-active masks (010100 M2+M4 and 111111 All-6), yielding n=15 paired seeds
for exact paired t-test, Wilcoxon signed-rank test, and 95% confidence intervals.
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
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase.trainer import get_device
from metaphase_v2.benchmarks import load_mqar_3split
from metaphase_v2.coordinator import RunConfig
from metaphase_v2.exp_64_enum import save_json
from metaphase_v3.exp_h8_ei_gating import MetaPhase3EICoordinator, set_seed

EXTRA_SEEDS = [505, 606, 707, 808, 909, 1010, 1111, 1212, 1313, 1414]


def run_highpower_for_dim(d_model: int, existing_json: str, steps: int = 260) -> Dict[str, Any]:
    device = get_device()
    base_data = json.load(open(existing_json))
    sc = base_data["scales"][str(d_model)]

    task = load_mqar_3split(
        n_train=2048, n_val=512, n_test=512,
        d_model=d_model, n_layers=3, n_heads=4, d_ff=d_model * 2, seed=42,
    )

    out_masks: Dict[str, Any] = {}
    for bits, mask in [("010100", (0, 1, 0, 1, 0, 0)), ("111111", (1, 1, 1, 1, 1, 1))]:
        v2_base = list(sc["regimes"]["mp2_coupled"]["masks"][bits]["utility"]["values"])
        v3_base = list(sc["regimes"]["mp3_ei_diff"]["masks"][bits]["utility"]["values"])

        print(f"\n=== [H8 15-Seed High-Power] d={d_model} mask={bits} (+10 fresh seeds on {device}) ===", flush=True)
        v2_ext, v3_ext = [], []
        for s in EXTRA_SEEDS:
            for regime, dst in [("mp2_coupled", v2_ext), ("mp3_ei_diff", v3_ext)]:
                set_seed(s)
                bb = task.build_backbone(device)
                cfg = RunConfig(mode="multi_timescale", participation_mask=mask, steps=steps, eval_every=65, seed=s)
                coord = MetaPhase3EICoordinator(bb, task.utility_spec, cfg, regime=regime, task_type=task.task_type, device=device)
                res = coord.train_and_evaluate(task.x_tr, task.y_tr, task.x_val, task.y_val, task.x_te, task.y_te, task.extra_metric_fn)
                dst.append(float(res["test"]["utility"]))
            print(f"  seed={s:4d} | mp2={v2_ext[-1]:.4f} | mp3={v3_ext[-1]:.4f} | delta={v3_ext[-1]-v2_ext[-1]:+.4f}", flush=True)

        v2_all = np.array(v2_base + v2_ext, dtype=np.float64)
        v3_all = np.array(v3_base + v3_ext, dtype=np.float64)
        diff = v3_all - v2_all
        t_stat, p_two = stats.ttest_rel(v3_all, v2_all)
        p_one = float(p_two / 2.0) if t_stat > 0 else float(1.0 - p_two / 2.0)
        try:
            w_stat, p_wilc = stats.wilcoxon(diff, alternative="greater")
        except Exception:
            w_stat, p_wilc = 0.0, 1.0

        mean_d = float(np.mean(diff))
        se_d = float(np.std(diff, ddof=1) / np.sqrt(len(diff)))
        ci95 = [mean_d - 2.145 * se_d, mean_d + 2.145 * se_d]
        win_rate = float(np.mean(diff > 0))

        print(
            f"  >>> [d={d_model} mask={bits} n={len(diff)}] MP2={v2_all.mean():.4f} -> MP3={v3_all.mean():.4f} | "
            f"delta={mean_d:+.4f} (95% CI [{ci95[0]:+.4f}, {ci95[1]:+.4f}]) | "
            f"win={int(np.sum(diff>0))}/{len(diff)} | t={t_stat:.3f}, p_two={p_two:.4f}, p_one={p_one:.4f}, p_wilc={p_wilc:.4f}",
            flush=True,
        )
        out_masks[bits] = {
            "n_seeds": len(diff),
            "seeds": [42, 101, 202, 303, 404] + EXTRA_SEEDS,
            "mp2_mean": float(v2_all.mean()),
            "mp3_mean": float(v3_all.mean()),
            "delta_mean": mean_d,
            "ci95": ci95,
            "win_rate": win_rate,
            "t_stat": float(t_stat),
            "p_two_sided": float(p_two),
            "p_one_sided": p_one,
            "p_wilcoxon_greater": float(p_wilc),
            "mp2_values": v2_all.tolist(),
            "mp3_values": v3_all.tolist(),
        }

    return {"d_model": d_model, "masks": out_masks}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dims", type=str, default="64,128")
    parser.add_argument("--out", type=str, default="results_v3/h8_highpower_15seeds.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    dims = [int(x.strip()) for x in args.dims.split(",") if x.strip()]
    res = {"scales": {}}
    for d in dims:
        res["scales"][str(d)] = run_highpower_for_dim(d, f"results_v3/h8_ei_gating_rebuttal_d{d}.json")
        save_json(res, args.out)
    print(f"\nSaved 15-seed H8 significance results to {args.out} ({time.perf_counter() - t0:.1f}s).", flush=True)


if __name__ == "__main__":
    main()
