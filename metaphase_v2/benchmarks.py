"""Strict Train / Meta-Val / Held-out Test Benchmarks for MetaPhase 2.0.

Prevents meta-overfitting by separating:
  - Train split:    gradient updates for model weights
  - Meta-Val split: global utility U(z), counterfactual credit D_i, and mask discovery
  - Test split:     strictly held-out final evaluation (never seen by coordinator)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import torch

from metaphase.datasets import (
    generate_burgers_pde_dataset,
    generate_sequence_hybrid,
    load_real_code_lm_dataset,
    load_real_vision_dataset,
    make_grid_geometry,
)
from metaphase.models import MetaPhaseNet
from metaphase_v2.modules import MetaPhaseV2Backbone
from metaphase_v2.protocol import SystemUtilitySpec


@dataclass
class TaskBundle:
    name: str
    task_type: str  # "seq_cls" or "regression"
    x_tr: torch.Tensor
    y_tr: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_te: torch.Tensor
    y_te: torch.Tensor
    utility_spec: SystemUtilitySpec
    extra_metric_fn: Callable[[torch.Tensor, torch.Tensor], Dict[str, float]]
    build_backbone: Callable[[torch.device], MetaPhaseV2Backbone]
    rel_bins: Optional[torch.Tensor] = None
    local_mask: Optional[torch.Tensor] = None


def load_mqar_3split(
    n_train: int = 2048,
    n_val: int = 512,
    n_test: int = 512,
    seq_len: int = 48,
    d_model: int = 64,
    n_layers: int = 3,
    n_heads: int = 4,
    d_ff: int = 128,
    seed: int = 42,
) -> TaskBundle:
    """Hybrid MQAR + Local Sequence Task with strict Train / Meta-Val / Test splits."""
    x_tr, y_tr, _ = generate_sequence_hybrid(n_train, seed=seed, seq_len=seq_len)
    x_val, y_val, yt_val = generate_sequence_hybrid(n_val, seed=seed + 1000, seq_len=seq_len)
    x_te, y_te, yt_te = generate_sequence_hybrid(n_test, seed=seed + 2000, seq_len=seq_len)

    # Mask non-target tokens with -100 on val/test or keep full sequence?
    # Keep full sequence for standard LM CE, and report dedicated local vs. MQAR recall accuracy!
    yt_map = {id(y_val): yt_val, id(y_te): yt_te}

    def extra_metrics(logits: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
        preds = logits.argmax(dim=-1)
        overall_acc = float((preds == y).float().mean().item())
        out = {"overall_acc": overall_acc}
        yt = yt_map.get(id(y))
        if yt is not None and yt.shape == y.shape:
            local_m = yt == 1
            mqar_m = yt == 2
            if local_m.any():
                out["local_acc"] = float((preds[local_m] == y[local_m]).float().mean().item())
            if mqar_m.any():
                out["mqar_acc"] = float((preds[mqar_m] == y[mqar_m]).float().mean().item())
        return out

    def build_backbone(device: torch.device) -> MetaPhaseV2Backbone:
        net = MetaPhaseNet(
            vocab_size=64,
            out_dim=64,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            max_len=seq_len,
            causal=True,
            n_bins=0,
            pooling="none",
        ).to(device)
        return MetaPhaseV2Backbone(net)

    spec = SystemUtilitySpec(
        lambda_cost=0.18,
        beta_risk=0.08,
        gamma_adapt=0.012,
        null_loss=math.log(64.0),
    )
    return TaskBundle(
        name="mqar",
        task_type="seq_cls",
        x_tr=x_tr,
        y_tr=y_tr,
        x_val=x_val,
        y_val=y_val,
        x_te=x_te,
        y_te=y_te,
        utility_spec=spec,
        extra_metric_fn=extra_metrics,
        build_backbone=build_backbone,
    )


def load_burgers_3split(
    n_train: int = 1024,
    n_val: int = 256,
    n_test: int = 256,
    nx: int = 32,
    d_model: int = 64,
    n_layers: int = 3,
    n_heads: int = 4,
    d_ff: int = 128,
    seed: int = 42,
) -> TaskBundle:
    """1D Viscous Burgers PDE with strict Train / Meta-Val / Test splits."""
    tr_traj = generate_burgers_pde_dataset(n_train, seed=seed, nx=nx)
    va_traj = generate_burgers_pde_dataset(n_val, seed=seed + 1000, nx=nx)
    te_traj = generate_burgers_pde_dataset(n_test, seed=seed + 2000, nx=nx)
    x_tr, y_tr = tr_traj[:, 0], tr_traj[:, -1]
    x_val, y_val = va_traj[:, 0], va_traj[:, -1]
    x_te, y_te = te_traj[:, 0], te_traj[:, -1]

    null_mse = float((y_val ** 2).mean().item())

    def extra_metrics(preds: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
        mse = float(((preds - y) ** 2).mean().item())
        rel_l2 = float(torch.linalg.norm(preds - y) / (torch.linalg.norm(y) + 1e-8))
        return {"mse": mse, "rel_l2": rel_l2}

    def build_backbone(device: torch.device) -> MetaPhaseV2Backbone:
        net = MetaPhaseNet(
            in_dim=x_tr.shape[-1],
            out_dim=y_tr.shape[-1],
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            max_len=nx,
            causal=False,
            n_bins=0,
            circular_1d=True,
            pooling="none",
            residual_out=True,
        ).to(device)
        return MetaPhaseV2Backbone(net)

    spec = SystemUtilitySpec(
        lambda_cost=0.15,
        beta_risk=0.08,
        gamma_adapt=0.012,
        null_loss=max(null_mse, 1e-4),
    )
    return TaskBundle(
        name="burgers",
        task_type="regression",
        x_tr=x_tr,
        y_tr=y_tr,
        x_val=x_val,
        y_val=y_val,
        x_te=x_te,
        y_te=y_te,
        utility_spec=spec,
        extra_metric_fn=extra_metrics,
        build_backbone=build_backbone,
    )


def load_vision_3split(
    n_train: int = 4000,
    n_val: int = 1000,
    n_test: int = 1000,
    d_model: int = 64,
    n_layers: int = 3,
    n_heads: int = 4,
    d_ff: int = 128,
    seed: int = 42,
) -> TaskBundle:
    """Real Vision (FashionMNIST 7x7 patches) with strict Train / Meta-Val / Test splits."""
    vis = load_real_vision_dataset(data_dir="data", max_train=n_train, max_val=n_val + n_test, seed=seed)
    hw = int(vis["grid_hw"])
    in_dim = int(vis["in_dim"])
    out_dim = int(vis["out_dim"])
    x_tr, y_tr = vis["x_tr"], vis["y_tr"]
    x_va_all, y_va_all = vis["x_va"], vis["y_va"]
    split = min(n_val, x_va_all.shape[0] // 2)
    x_val, y_val = x_va_all[:split], y_va_all[:split]
    x_te, y_te = x_va_all[split : split + n_test], y_va_all[split : split + n_test]

    rel_bins, local_mask, _ = make_grid_geometry(hw, hw)

    def extra_metrics(logits: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
        acc = float((logits.argmax(dim=-1) == y).float().mean().item())
        return {"acc": acc}

    def build_backbone(device: torch.device) -> MetaPhaseV2Backbone:
        net = MetaPhaseNet(
            in_dim=in_dim,
            out_dim=out_dim,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            max_len=hw * hw,
            causal=False,
            grid_hw=hw,
            pooling="mean",
        ).to(device)
        return MetaPhaseV2Backbone(net)

    spec = SystemUtilitySpec(
        lambda_cost=0.18,
        beta_risk=0.08,
        gamma_adapt=0.012,
        null_loss=math.log(float(out_dim)),
    )
    return TaskBundle(
        name="vision",
        task_type="cls",
        x_tr=x_tr,
        y_tr=y_tr,
        x_val=x_val,
        y_val=y_val,
        x_te=x_te,
        y_te=y_te,
        utility_spec=spec,
        extra_metric_fn=extra_metrics,
        build_backbone=build_backbone,
        rel_bins=rel_bins,
        local_mask=local_mask,
    )


def load_code_lm_3split(
    seq_len: int = 96,
    d_model: int = 64,
    n_layers: int = 3,
    n_heads: int = 4,
    d_ff: int = 128,
    max_train: int = 2048,
    max_val_each: int = 256,
    seed: int = 42,
) -> TaskBundle:
    """Real Python Stdlib Character LM with strict contiguous Train / Meta-Val / Test splits."""
    ds = load_real_code_lm_dataset(seq_len=seq_len)
    vocab_size = int(ds["vocab_size"])
    x_tr, y_tr = ds["x_tr"][:max_train], ds["y_tr"][:max_train]
    x_va_all, y_va_all = ds["x_va"], ds["y_va"]
    half = x_va_all.shape[0] // 2
    x_val, y_val = x_va_all[: min(half, max_val_each)], y_va_all[: min(half, max_val_each)]
    x_te, y_te = x_va_all[half : half + max_val_each], y_va_all[half : half + max_val_each]

    def extra_metrics(logits: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
        acc = float((logits.argmax(dim=-1) == y).float().mean().item())
        return {"char_acc": acc}

    def build_backbone(device: torch.device) -> MetaPhaseV2Backbone:
        net = MetaPhaseNet(
            vocab_size=vocab_size,
            out_dim=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            max_len=seq_len,
            causal=True,
            n_bins=0,
            pooling="none",
        ).to(device)
        return MetaPhaseV2Backbone(net)

    spec = SystemUtilitySpec(
        lambda_cost=0.16,
        beta_risk=0.08,
        gamma_adapt=0.012,
        null_loss=math.log(float(vocab_size)),
    )
    return TaskBundle(
        name="code_lm",
        task_type="seq_cls",
        x_tr=x_tr,
        y_tr=y_tr,
        x_val=x_val,
        y_val=y_val,
        x_te=x_te,
        y_te=y_te,
        utility_spec=spec,
        extra_metric_fn=extra_metrics,
        build_backbone=build_backbone,
    )


def load_task(task: str, seed: int = 42, smoke_test: bool = False) -> TaskBundle:
    if task == "mqar":
        if smoke_test:
            return load_mqar_3split(n_train=256, n_val=96, n_test=96, d_model=32, n_layers=2, n_heads=2, d_ff=64, seed=seed)
        return load_mqar_3split(seed=seed)
    if task == "burgers":
        if smoke_test:
            return load_burgers_3split(n_train=192, n_val=64, n_test=64, d_model=32, n_layers=2, n_heads=2, d_ff=64, seed=seed)
        return load_burgers_3split(seed=seed)
    if task == "vision":
        if smoke_test:
            return load_vision_3split(n_train=256, n_val=96, n_test=96, d_model=32, n_layers=2, n_heads=2, d_ff=64, seed=seed)
        return load_vision_3split(seed=seed)
    if task == "code_lm":
        if smoke_test:
            return load_code_lm_3split(seq_len=64, max_train=256, max_val_each=64, d_model=32, n_layers=2, n_heads=2, d_ff=64, seed=seed)
        return load_code_lm_3split(seed=seed)
    raise ValueError(f"Unknown task: {task}. Choose from ['mqar', 'burgers', 'vision', 'code_lm'].")
