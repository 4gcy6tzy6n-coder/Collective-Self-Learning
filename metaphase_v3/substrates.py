"""Physical Computing Substrates for MetaPhase 3.0: C_silicon vs. C_bio.

Formalizes the Substrate Mismatch Law:
  - SiliconSubstrate: Dense GEMM FLOPs + activation-tape HBM memory (Backprop is cheap;
    irregular sparsity is penalized).
  - BioSubstrate: 3D Euclidean axonal wiring length + spike/firing activity + strict
    physical locality penalty against global weight-transport Backprop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch

RULE_NAMES = (
    "R1_backprop",
    "R2_fast_delta",
    "R3_three_factor",
    "R4_zero_order",
    "R5_frozen",
)


@dataclass
class SubstrateMetrics:
    compute_cost: float
    wiring_or_mem_cost: float
    locality_penalty: float
    total_cost: float


class SubstrateBase:
    name: str = "base"

    def evaluate_cost(
        self,
        rule_name: str,
        weight_matrix: torch.Tensor,
        hidden_act: torch.Tensor,
        dist_matrix_3d: torch.Tensor,
    ) -> SubstrateMetrics:
        raise NotImplementedError


class SiliconSubstrate(SubstrateBase):
    """GPU / TPU silicon substrate: favors dense GEMM & exact autograd; penalizes 2x forward ZO."""

    name = "silicon"

    # Relative hardware energy/latency multipliers per learning rule on GPU
    RULE_OVERHEAD: Dict[str, float] = {
        "R1_backprop": 0.42,      # Forward + backward + activation tape (highly optimized on GPU)
        "R2_fast_delta": 0.28,    # Forward + rank-1 fast-weight outer product (no backward tape)
        "R3_three_factor": 0.24,  # Forward + local eligibility trace
        "R4_zero_order": 0.55,    # Requires 2 perturbed forward passes per step
        "R5_frozen": 0.12,        # Pure inference (myelinated)
    }

    def evaluate_cost(
        self,
        rule_name: str,
        weight_matrix: torch.Tensor,
        hidden_act: torch.Tensor,
        dist_matrix_3d: torch.Tensor,
    ) -> SubstrateMetrics:
        base = self.RULE_OVERHEAD[rule_name]
        # Silicon HBM tape scales modestly with active hidden width
        mem_tape = 0.15 if rule_name == "R1_backprop" else 0.04
        # Dense GPU does NOT care about 3D wiring length
        total = base + mem_tape
        return SubstrateMetrics(
            compute_cost=base,
            wiring_or_mem_cost=mem_tape,
            locality_penalty=0.0,
            total_cost=float(total),
        )


class BioSubstrate(SubstrateBase):
    """Biological 20W cortical substrate: penalizes 3D wiring, firing rate, and non-local Backprop."""

    name = "bio"

    RULE_BASE_METABOLIC: Dict[str, float] = {
        "R1_backprop": 0.35,      # Plus massive non-locality weight-transport penalty below
        "R2_fast_delta": 0.22,    # Local dendritic error-driven fast plasticity
        "R3_three_factor": 0.16,  # Local STDP eligibility trace + diffuse neuromodulator
        "R4_zero_order": 0.30,    # Requires noisy synaptic exploration trials
        "R5_frozen": 0.05,        # Myelinated low-energy conduction
    }

    def __init__(
        self,
        wiring_weight: float = 0.18,
        firing_weight: float = 0.20,
        nonlocal_bp_penalty: float = 0.85,
    ) -> None:
        self.wiring_weight = wiring_weight
        self.firing_weight = firing_weight
        self.nonlocal_bp_penalty = nonlocal_bp_penalty

    @torch.no_grad()
    def evaluate_cost(
        self,
        rule_name: str,
        weight_matrix: torch.Tensor,
        hidden_act: torch.Tensor,
        dist_matrix_3d: torch.Tensor,
    ) -> SubstrateMetrics:
        base = self.RULE_BASE_METABOLIC[rule_name]
        # 3D Euclidean wiring cost: mean(d_3D * |W|)
        w_abs = weight_matrix.detach().abs()
        d_mat = dist_matrix_3d.to(w_abs.device)
        if d_mat.shape != w_abs.shape:
            # Broadcast or match shape safely
            wiring = float(w_abs.mean().item())
        else:
            wiring = float((d_mat * w_abs).mean().item())

        # Firing activity energy (L1 activity density)
        firing = float(hidden_act.detach().abs().mean().clamp(max=2.0).item())
        wiring_and_fire = self.wiring_weight * wiring + self.firing_weight * firing

        # Non-locality / weight-transport biophysical penalty for exact global Backprop
        loc_pen = self.nonlocal_bp_penalty if rule_name == "R1_backprop" else 0.0
        total = base + wiring_and_fire + loc_pen
        return SubstrateMetrics(
            compute_cost=base,
            wiring_or_mem_cost=wiring_and_fire,
            locality_penalty=loc_pen,
            total_cost=float(total),
        )
