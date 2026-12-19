"""Unified Adiabatic Trainer, Law 4 Anti-Hijacking Loss, Profiler, and Statistical Helpers."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def dimensionless_loss(loss: torch.Tensor, null_loss: float) -> torch.Tensor:
    """Normalize task loss by empirical null/identity baseline so lambda is scale-invariant."""
    return loss / max(float(null_loss), 1e-8)


def focal_anti_hijack_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Law 4 Anti-Hijacking Focal CE: focuses structural gradient on unsolved slow modes."""
    vocab = logits.shape[-1]
    flat_logits = logits.reshape(-1, vocab)
    flat_targets = targets.reshape(-1)
    valid = flat_targets != ignore_index
    if not valid.any():
        return flat_logits.sum() * 0.0

    v_logits = flat_logits[valid]
    v_targets = flat_targets[valid]
    ce = F.cross_entropy(v_logits, v_targets, reduction="none")
    with torch.no_grad():
        p_t = torch.exp(-ce).clamp(max=0.9999)
        weight = (1.0 - p_t) ** gamma
        weight = weight / weight.mean().clamp(min=1e-4)
    return (weight * ce).mean()


def adiabatic_schedule(
    step: int,
    stage1_steps: int,
    target_lambda: float,
    warmup_frac: float = 0.45,
) -> Tuple[float, float]:
    """Law 4 Adiabatic Schedule: holds metabolic penalty=0 during warmup before annealing."""
    tau = 2.0 - 1.75 * (step / max(stage1_steps - 1, 1))
    warmup_steps = int(stage1_steps * warmup_frac)
    if step < warmup_steps:
        lam = 0.0
    else:
        frac = (step - warmup_steps) / max(stage1_steps - warmup_steps, 1)
        lam = target_lambda * frac
    return tau, lam


def build_optimizer(
    model: nn.Module,
    base_lr: float = 3e-3,
    arch_lr: float = 2.5e-2,
) -> torch.optim.Optimizer:
    arch_p, decay_p, nodecay_p = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith(".logits") or "log_temp" in name or "dyt_alpha" in name:
            arch_p.append(p)
        elif p.ndim <= 1 or "W0" in name or "pos_scale" in name or "bin_kernel" in name:
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    groups = []
    if decay_p:
        groups.append({"params": decay_p, "lr": base_lr, "weight_decay": 0.01})
    if nodecay_p:
        groups.append({"params": nodecay_p, "lr": base_lr, "weight_decay": 0.0})
    if arch_p:
        groups.append({"params": arch_p, "lr": arch_lr, "weight_decay": 0.0})
    return torch.optim.AdamW(groups)


@torch.no_grad()
def measure_latency_ms(
    model: nn.Module,
    x: torch.Tensor,
    device: torch.device,
    rel_bins: Optional[torch.Tensor] = None,
    local_mask: Optional[torch.Tensor] = None,
    warmup: int = 4,
    iters: int = 20,
) -> float:
    model.eval()
    for _ in range(warmup):
        if rel_bins is not None:
            _ = model(x, rel_bins=rel_bins, local_mask=local_mask)
        else:
            _ = model(x)
    sync_device(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        if rel_bins is not None:
            _ = model(x, rel_bins=rel_bins, local_mask=local_mask)
        else:
            _ = model(x)
    sync_device(device)
    return (time.perf_counter() - t0) / iters * 1000.0


def summarize_seeds(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "values": [float(v) for v in arr],
    }


def paired_ttest(a: List[float], b: List[float]) -> Dict[str, float]:
    if len(a) < 2 or len(a) != len(b):
        return {"t_stat": 0.0, "p_value": 1.0}
    res = stats.ttest_rel(a, b)
    return {"t_stat": float(res.statistic), "p_value": float(res.pvalue)}
