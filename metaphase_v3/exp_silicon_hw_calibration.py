"""Hardware Cost Calibration (Fig. 1c): Empirically measure wall-clock latency & throughput for R1..R5.

Replaces hand-crafted silicon cost assumptions with real empirical wall-clock & memory measurements
on actual compute hardware (MPS/CUDA/CPU) across widths d in {64, 128, 256, 512}.
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List

import numpy as np
import torch

from metaphase.trainer import get_device
from metaphase_v3.plasticity import LearningRuleEngine, PlasticCircuit
from metaphase_v3.substrates import RULE_NAMES, SiliconSubstrate


def benchmark_rule(rule_name: str, hidden_dim: int, device: torch.device, n_warmup: int = 10, n_iters: int = 80) -> Dict[str, float]:
    model = PlasticCircuit(in_dim=32, hidden_dim=hidden_dim, out_dim=8, seed=42).to(device)
    engine = LearningRuleEngine(model)
    substrate = SiliconSubstrate()
    x = torch.randn(128, 32, device=device)
    y = torch.randint(0, 8, (128,), device=device)

    for _ in range(n_warmup):
        engine.step(rule_name, x, y, is_sparse_reward=False, substrate=substrate)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_iters):
        engine.step(rule_name, x, y, is_sparse_reward=False, substrate=substrate)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
    return {"ms_per_step": float(dt_ms)}


def main() -> None:
    device = get_device()
    widths = [64, 128, 256, 512]
    out: Dict[str, Dict] = {"device": str(device), "widths": widths, "measurements": {}}
    print(f"[Hardware Cost Calibration] device={device}")

    for h in widths:
        out["measurements"][str(h)] = {}
        raw = {}
        for r in RULE_NAMES:
            m = benchmark_rule(r, h, device)
            raw[r] = m["ms_per_step"]
            out["measurements"][str(h)][r] = m
        # Normalize relative to R5_frozen = 1.0x
        base = max(raw["R5_frozen"], 1e-6)
        for r in RULE_NAMES:
            out["measurements"][str(h)][r]["rel_to_frozen"] = float(raw[r] / base)
        print(
            f"  H={h:3d} | "
            + " | ".join(f"{r.split('_')[0]}={raw[r]:.3f}ms ({raw[r]/base:.2f}x)" for r in RULE_NAMES)
        )

    out_path = "results_v3/silicon_hw_calibration.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
