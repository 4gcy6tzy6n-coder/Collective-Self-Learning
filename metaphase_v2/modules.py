"""Six P0/P1 Adaptive Modules (M1..M6) and the MetaPhase 2.0 Backbone Wrapper.

Modules:
  - M1_data:    DataSamplingModule (curriculum / hard-mining sample reweighting)
  - M2_arch:    ArchOperatorModule (UniversalOperatorBank phase & cost-aware routing)
  - M3_loss:    LossFunctionModule (standard CE vs. focal anti-hijacking vs. smoothing)
  - M4_optim:   OptimizerModule (LR scale & weight-decay regime modulation)
  - M5_memory:  MemoryPlasticityModule (SSM/TTT retention bias & forgetting control)
  - M6_compute: ComputeAllocationModule (dynamic layer depth / early-exit budget)

Each module exposes:
  - A discrete action space with action 0 = fixed reference z_i^ref
  - An explicit local proxy metric L_i^local to test H2 (Functional Sacrifice)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from metaphase.models import MetaPhaseNet
from metaphase.operators import GatedDiagonalSSM, OnlineFastWeightTTT
from metaphase_v2.protocol import DEFAULT_TIMESCALES, AdaptiveModuleBase


class DataSamplingModule(AdaptiveModuleBase):
    """M1: Learns sample difficulty weighting / curriculum over each training batch."""

    ACTION_NAMES = ("uniform_ref", "easy_curriculum", "hard_mining", "mid_difficulty")

    def __init__(self, active: bool = True, update_every: int = DEFAULT_TIMESCALES["M1_data"]) -> None:
        super().__init__(
            name="M1_data",
            n_actions=len(self.ACTION_NAMES),
            ref_action=0,
            update_every=update_every,
            active=active,
        )

    def describe_action(self, action: Optional[int] = None) -> str:
        idx = self.current_action if action is None else action
        return self.ACTION_NAMES[idx]

    def compute_sample_weights(self, per_sample_loss: torch.Tensor) -> torch.Tensor:
        """Return unit-mean non-negative weights (B,) given detached per-sample losses."""
        with torch.no_grad():
            loss_det = per_sample_loss.detach()
            z = (loss_det - loss_det.mean()) / (loss_det.std() + 1e-6)
            if self.current_action == 0:
                w = torch.ones_like(loss_det)
            elif self.current_action == 1:
                # Easy curriculum: prioritize low-loss samples (maximizes local training ease)
                w = torch.exp(-0.8 * z.clamp(-3.0, 3.0))
            elif self.current_action == 2:
                # Hard mining: prioritize high-loss samples (sacrifices train loss for generalization)
                w = torch.exp(0.8 * z.clamp(-3.0, 3.0))
            else:
                # Mid-difficulty focus: Gaussian around z = 0.25
                w = torch.exp(-0.5 * ((z - 0.25) ** 2))
            w = w / w.mean().clamp(min=1e-6)
            # Local metric: negative weighted training loss (selfish M1 prefers easy samples)
            self.last_local_metric = float(-(w * loss_det).mean().item())
            self.local_metric_history.append(self.last_local_metric)
        return w


class ArchOperatorModule(AdaptiveModuleBase):
    """M2: Controls MetaPhaseNet operator selection regime and temperature."""

    ACTION_NAMES = ("fixed_ref", "low_cost_local_ssm", "balanced_adiabatic", "high_capacity_nonlocal")

    def __init__(self, active: bool = True, update_every: int = DEFAULT_TIMESCALES["M2_arch"]) -> None:
        super().__init__(
            name="M2_arch",
            n_actions=len(self.ACTION_NAMES),
            ref_action=0,
            update_every=update_every,
            active=active,
        )

    def describe_action(self, action: Optional[int] = None) -> str:
        idx = self.current_action if action is None else action
        return self.ACTION_NAMES[idx]

    def apply_to_model(self, model: MetaPhaseNet, step_frac: float) -> float:
        """Apply operator temperature / structural prior; returns architecture lambda multiplier."""
        if model.is_compiled:
            return 0.0
        tau = max(0.25, 2.0 - 1.6 * step_frac)
        model.set_temperature(tau)

        if self.current_action == 0:
            # Fixed reference: freeze architecture logits at uniform/initial
            for layer in model.layers:
                layer.op_bank.logits.requires_grad_(False)
            return 0.0
        else:
            for layer in model.layers:
                layer.op_bank.logits.requires_grad_(True)
            if self.current_action == 1:
                # Strong metabolic pressure -> favors Local/SSM
                return 1.8
            elif self.current_action == 2:
                # Balanced adiabatic search
                return 1.0
            else:
                # Low metabolic pressure -> allows Global Attention / TTT
                return 0.25


class LossFunctionModule(AdaptiveModuleBase):
    """M3: Adapts loss shaping (standard CE vs. focal anti-hijacking vs. label smoothing)."""

    ACTION_NAMES = ("standard_ref", "focal_1.5", "focal_2.5_antihijack", "label_smooth_0.1")

    def __init__(self, active: bool = True, update_every: int = DEFAULT_TIMESCALES["M3_loss"]) -> None:
        super().__init__(
            name="M3_loss",
            n_actions=len(self.ACTION_NAMES),
            ref_action=0,
            update_every=update_every,
            active=active,
        )

    def describe_action(self, action: Optional[int] = None) -> str:
        idx = self.current_action if action is None else action
        return self.ACTION_NAMES[idx]

    def compute_per_sample_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        task_type: str = "seq_cls",
    ) -> Tuple[torch.Tensor, float]:
        """Compute shaped per-sample loss (B,) and raw unshaped scalar loss."""
        if task_type == "regression":
            # Regression tasks (e.g., PDE): Huber / L2 / L1-weighted variants
            raw_elem = (logits - targets) ** 2
            per_sample_raw = raw_elem.reshape(logits.shape[0], -1).mean(dim=1)
            raw_scalar = float(per_sample_raw.mean().item())
            if self.current_action == 0:
                shaped = per_sample_raw
            elif self.current_action == 1:
                # Focus on high-error spatial points (anti-hijacking for sharp shocks)
                with torch.no_grad():
                    w = (raw_elem.detach().sqrt() + 1e-3)
                    w = w / w.mean().clamp(min=1e-6)
                shaped = (w * raw_elem).reshape(logits.shape[0], -1).mean(dim=1)
            elif self.current_action == 2:
                shaped = F.smooth_l1_loss(logits, targets, reduction="none").reshape(logits.shape[0], -1).mean(dim=1)
            else:
                # Log-cosh-like tail-damped loss
                shaped = torch.log1p(raw_elem).reshape(logits.shape[0], -1).mean(dim=1)
            self.last_local_metric = -raw_scalar
            self.local_metric_history.append(self.last_local_metric)
            return shaped, raw_scalar

        # Classification / Sequence LM
        if logits.ndim == 3:
            b, t, v = logits.shape
            raw_ce = F.cross_entropy(
                logits.reshape(b * t, v), targets.reshape(b * t), reduction="none", ignore_index=-100
            ).reshape(b, t)
            valid = (targets != -100).float()
            denom = valid.sum(dim=1).clamp(min=1.0)
            raw_per_sample = (raw_ce * valid).sum(dim=1) / denom
            raw_scalar = float(raw_per_sample.mean().item())

            if self.current_action == 0:
                shaped = raw_per_sample
            elif self.current_action in (1, 2):
                gamma = 1.5 if self.current_action == 1 else 2.5
                with torch.no_grad():
                    p_t = torch.exp(-raw_ce.detach()).clamp(max=0.9999)
                    w = ((1.0 - p_t) ** gamma) * valid
                    w_mean = w.sum() / valid.sum().clamp(min=1.0)
                    w = w / w_mean.clamp(min=1e-4)
                shaped = (w * raw_ce).sum(dim=1) / denom
            else:
                ls_ce = F.cross_entropy(
                    logits.reshape(b * t, v),
                    targets.reshape(b * t),
                    reduction="none",
                    ignore_index=-100,
                    label_smoothing=0.1,
                ).reshape(b, t)
                shaped = (ls_ce * valid).sum(dim=1) / denom
        else:
            raw_per_sample = F.cross_entropy(logits, targets, reduction="none")
            raw_scalar = float(raw_per_sample.mean().item())
            if self.current_action == 0:
                shaped = raw_per_sample
            elif self.current_action in (1, 2):
                gamma = 1.5 if self.current_action == 1 else 2.5
                with torch.no_grad():
                    p_t = torch.exp(-raw_per_sample.detach()).clamp(max=0.9999)
                    w = (1.0 - p_t) ** gamma
                    w = w / w.mean().clamp(min=1e-4)
                shaped = w * raw_per_sample
            else:
                shaped = F.cross_entropy(logits, targets, reduction="none", label_smoothing=0.1)

        # Local metric: negative raw training CE (selfish M3 minimizes standard train CE)
        self.last_local_metric = -raw_scalar
        self.local_metric_history.append(self.last_local_metric)
        return shaped, raw_scalar


class OptimizerModule(AdaptiveModuleBase):
    """M4: Dynamically adjusts learning rate multiplier and weight decay."""

    ACTION_NAMES = ("standard_1.0x", "aggressive_1.8x", "conservative_0.5x", "regularized_wd5x")

    def __init__(
        self,
        base_lr: float = 3e-3,
        arch_lr: float = 2.5e-2,
        base_wd: float = 0.01,
        active: bool = True,
        update_every: int = DEFAULT_TIMESCALES["M4_optim"],
    ) -> None:
        super().__init__(
            name="M4_optim",
            n_actions=len(self.ACTION_NAMES),
            ref_action=0,
            update_every=update_every,
            active=active,
        )
        self.base_lr = base_lr
        self.arch_lr = arch_lr
        self.base_wd = base_wd
        self._prev_train_loss: Optional[float] = None

    def describe_action(self, action: Optional[int] = None) -> str:
        idx = self.current_action if action is None else action
        return self.ACTION_NAMES[idx]

    def apply_to_optimizer(self, optimizer: torch.optim.Optimizer) -> None:
        if self.current_action == 0:
            lr_mult, wd_mult = 1.0, 1.0
        elif self.current_action == 1:
            lr_mult, wd_mult = 1.8, 0.5
        elif self.current_action == 2:
            lr_mult, wd_mult = 0.5, 1.0
        else:
            lr_mult, wd_mult = 0.9, 5.0

        for idx, group in enumerate(optimizer.param_groups):
            is_arch = group.get("is_arch", False)
            target_lr = (self.arch_lr if is_arch else self.base_lr) * lr_mult
            group["lr"] = target_lr
            if group.get("has_decay", idx == 0):
                group["weight_decay"] = self.base_wd * wd_mult

    def record_step_drop(self, current_train_loss: float) -> None:
        """Local metric: immediate 1-step training loss decrease."""
        if self._prev_train_loss is None:
            drop = 0.0
        else:
            drop = self._prev_train_loss - float(current_train_loss)
        self._prev_train_loss = float(current_train_loss)
        self.last_local_metric = float(drop)
        self.local_metric_history.append(self.last_local_metric)


class MemoryPlasticityModule(AdaptiveModuleBase):
    """M5: Modulates SSM/TTT memory retention (forgetting bias) & fast-weight gain."""

    ACTION_NAMES = ("default_ref", "long_retention", "selective_forget", "high_plasticity")

    def __init__(self, active: bool = True, update_every: int = DEFAULT_TIMESCALES["M5_memory"]) -> None:
        super().__init__(
            name="M5_memory",
            n_actions=len(self.ACTION_NAMES),
            ref_action=0,
            update_every=update_every,
            active=active,
        )

    def describe_action(self, action: Optional[int] = None) -> str:
        idx = self.current_action if action is None else action
        return self.ACTION_NAMES[idx]

    def get_memory_controls(self) -> Tuple[float, float]:
        """Returns (decay_scale, plasticity_scale) applied to SSM/TTT primitives."""
        if self.current_action == 0:
            return 1.0, 1.0
        elif self.current_action == 1:
            # Slower decay -> longer memory retention
            return 0.5, 0.85
        elif self.current_action == 2:
            # Faster decay -> active forgetting of noisy/stale states
            return 1.8, 1.0
        else:
            # High online fast-weight plasticity
            return 1.0, 1.6

    @torch.no_grad()
    def apply_to_model(self, model: MetaPhaseNet) -> None:
        """Apply memory modulation to SSM a_proj.bias and TTT alpha_proj/eta_proj biases."""
        decay_scale, plast_scale = self.get_memory_controls()
        decay_delta = math.log(decay_scale)
        plast_delta = math.log(plast_scale)
        for module in model.modules():
            if isinstance(module, GatedDiagonalSSM):
                if not hasattr(module, "_base_a_bias"):
                    module._base_a_bias = module.a_proj.bias.data.clone()
                module.a_proj.bias.data.copy_(
                    (module._base_a_bias + decay_delta).clamp(-4.0, 2.0)
                )
            elif isinstance(module, OnlineFastWeightTTT):
                if not hasattr(module, "_base_eta_bias"):
                    module._base_eta_bias = module.eta_proj.bias.data.clone()
                if not hasattr(module, "_base_alpha_bias"):
                    module._base_alpha_bias = module.alpha_proj.bias.data.clone()
                module.eta_proj.bias.data.copy_(
                    (module._base_eta_bias + plast_delta).clamp(-2.0, 3.0)
                )
                module.alpha_proj.bias.data.copy_(
                    (module._base_alpha_bias - decay_delta).clamp(-2.0, 4.0)
                )

    def record_local_metric(self, short_range_loss: float) -> None:
        """Local metric: negative short-range / local continuity loss."""
        self.last_local_metric = -float(short_range_loss)
        self.local_metric_history.append(self.last_local_metric)


class ComputeAllocationModule(AdaptiveModuleBase):
    """M6: Controls active layer depth / dynamic early-exit compute budget."""

    ACTION_NAMES = ("full_depth_ref", "prune_late_25pct", "prune_mid_33pct", "adaptive_exit")

    def __init__(self, active: bool = True, update_every: int = DEFAULT_TIMESCALES["M6_compute"]) -> None:
        super().__init__(
            name="M6_compute",
            n_actions=len(self.ACTION_NAMES),
            ref_action=0,
            update_every=update_every,
            active=active,
        )

    def describe_action(self, action: Optional[int] = None) -> str:
        idx = self.current_action if action is None else action
        return self.ACTION_NAMES[idx]

    def get_layer_gates(self, n_layers: int) -> List[float]:
        """Return per-layer execution multipliers in {0.0, 0.5, 1.0}."""
        if n_layers <= 1 or self.current_action == 0:
            return [1.0] * n_layers
        if self.current_action == 1:
            # Skip / dampen final layer to save compute
            gates = [1.0] * n_layers
            gates[-1] = 0.0 if n_layers >= 3 else 0.5
            return gates
        if self.current_action == 2:
            # Prune middle layer (front-loaded feature extraction + final readout)
            gates = [1.0] * n_layers
            mid = n_layers // 2
            gates[mid] = 0.0 if n_layers >= 3 else 0.5
            return gates
        # Action 3: soft tapered compute budget across layers
        return [1.0 if i == 0 else (0.7 if i < n_layers - 1 else 0.5) for i in range(n_layers)]

    def record_local_metric(self, full_depth_train_loss: float) -> None:
        """Local metric: negative task loss ignoring compute savings (prefers full depth)."""
        self.last_local_metric = -float(full_depth_train_loss)
        self.local_metric_history.append(self.last_local_metric)


class MetaPhaseV2Backbone(nn.Module):
    """Wraps MetaPhaseNet with M6 layer compute gating and normalized cost reporting."""

    def __init__(self, net: MetaPhaseNet) -> None:
        super().__init__()
        self.net = net

    def forward(
        self,
        x: torch.Tensor,
        layer_gates: Optional[List[float]] = None,
        rel_bins: Optional[torch.Tensor] = None,
        local_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass supporting M6 dynamic layer gating.

        Returns:
            logits: Model predictions
            compute_cost: Scalar tensor representing normalized compute cost C(z)
        """
        n_layers = len(self.net.layers)
        if layer_gates is None:
            layer_gates = [1.0] * n_layers

        seq_len = x.shape[1]
        pos = torch.arange(seq_len, device=x.device).unsqueeze(0)
        if self.net.tok_emb is not None:
            h = self.net.tok_emb(x) + self.net.pos_scale * self.net.pos_emb(pos)
        else:
            h = self.net.in_proj(x) + self.net.pos_scale * self.net.pos_emb(pos)

        states = [h]
        total_cost = torch.tensor(0.0, device=x.device, dtype=torch.float32)

        for idx, layer in enumerate(self.net.layers):
            g = float(layer_gates[idx])
            if g <= 0.0:
                # Physically skip layer execution (0 compute cost for this layer)
                states.append(states[-1])
                continue
            h_next = layer(states, rel_bins=rel_bins, local_mask=local_mask)
            if g < 1.0:
                h_next = states[-1] + g * (h_next - states[-1])
            states.append(h_next)
            layer_cost = layer.op_bank.expected_cost(seq_len)
            total_cost = total_cost + g * layer_cost

        h_final = self.net.out_norm(states[-1])
        if self.net.pooling == "mean":
            h_final = h_final.mean(dim=1)
        logits = self.net.head(h_final)
        if self.net.residual_out and self.net.tok_emb is None and logits.shape == x.shape:
            logits = x + logits
        norm_cost = total_cost / max(n_layers, 1)
        return logits, norm_cost


def build_v2_optimizer(
    model: MetaPhaseV2Backbone,
    base_lr: float = 3e-3,
    arch_lr: float = 2.5e-2,
    base_wd: float = 0.01,
) -> torch.optim.Optimizer:
    """Build AdamW optimizer with tagged parameter groups for M4 modulation."""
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
        groups.append({"params": decay_p, "lr": base_lr, "weight_decay": base_wd, "has_decay": True, "is_arch": False})
    if nodecay_p:
        groups.append({"params": nodecay_p, "lr": base_lr, "weight_decay": 0.0, "has_decay": False, "is_arch": False})
    if arch_p:
        groups.append({"params": arch_p, "lr": arch_lr, "weight_decay": 0.0, "has_decay": False, "is_arch": True})
    return torch.optim.AdamW(groups)
