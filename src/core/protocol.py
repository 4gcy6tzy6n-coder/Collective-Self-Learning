"""Core mathematical protocol for MetaPhase 2.0 ("Everything Can Self-Learn").

Implements:
  - System utility U(z) = -L_val(z) - lambda * C(z) - beta * R(z)
  - Variational system free energy F_sys(q) = E[-U(z)] - T * H(q)
  - Exact Shapley attribution and pairwise synergy I_ij = U_11 - U_10 - U_01 + U_00
  - Unified AdaptiveModuleBase protocol with:
      * participation mask m_i in {0, 1}
      * multi-timescale update period & adaptive gate g_i^t
      * local proxy metric L_i^local (for testing H2: Functional Sacrifice)
      * reference state z_i^ref (for counterfactual credit assignment D_i)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODULE_NAMES: Tuple[str, ...] = (
    "M1_data",
    "M2_arch",
    "M3_loss",
    "M4_optim",
    "M5_memory",
    "M6_compute",
)

# Default multi-timescale update periods (in training steps)
DEFAULT_TIMESCALES: Dict[str, int] = {
    "M5_memory": 5,     # Fast (online forgetting/plasticity meta-modulation; state itself updates per token)
    "M1_data": 15,      # Medium (sample difficulty / curriculum reweighting)
    "M3_loss": 20,      # Medium (focal gamma & local/long-range loss balance)
    "M4_optim": 30,     # Medium-slow (LR scale & momentum modulation)
    "M2_arch": 50,      # Slow (operator bank & cross-layer routing)
    "M6_compute": 60,   # Slow (per-layer compute budget / early-exit gating)
}


@dataclass
class SystemUtilitySpec:
    """Global system utility U(z) = -L_val_norm - lambda_cost * C - beta_risk * R."""

    lambda_cost: float = 0.15
    beta_risk: float = 0.08
    gamma_adapt: float = 0.015  # Adaptation cost per active self-learning module (for H3)
    null_loss: float = 1.0      # Scale-invariant normalization denominator


def compute_system_utility(
    val_loss: float,
    compute_cost: float,
    instability_risk: float,
    spec: SystemUtilitySpec,
    n_active_modules: int = 0,
    include_adapt_cost: bool = False,
) -> float:
    """Compute scalar global system utility U(z) (higher is better)."""
    l_norm = float(val_loss) / max(float(spec.null_loss), 1e-8)
    u = -l_norm - spec.lambda_cost * float(compute_cost) - spec.beta_risk * float(instability_risk)
    if include_adapt_cost:
        u -= spec.gamma_adapt * float(n_active_modules)
    return float(u)


@dataclass
class ModuleSnapshot:
    """Snapshot of a module's state, local proxy metric, and counterfactual credit."""

    name: str
    active: bool
    timescale: int
    local_metric: float          # Higher = better local performance (e.g., -local_loss or local_acc)
    meta_params: Dict[str, Any] = field(default_factory=dict)
    credit_D: float = 0.0        # Counterfactual contribution D_i = U(z) - U(z_-i, z_i^ref)
    gate_prob: float = 1.0       # Adaptive update gate g_i^t in [0, 1]


class AdaptiveModuleBase(nn.Module):
    """Unified interface for every self-learning component M1..M6.

    Each module has:
      - A discrete or continuous meta-parameter vector `meta_logits` (or `meta_params`)
      - A fixed reference configuration `z_i^ref` used when `active=False` or during counterfactual probes
      - A local proxy objective `last_local_metric` to quantitatively test H2 (Functional Sacrifice)
      - A timescale period `update_every` and learnable update gate logit `gate_logit`
    """

    def __init__(
        self,
        name: str,
        n_actions: int,
        ref_action: int = 0,
        update_every: int = 20,
        active: bool = True,
    ) -> None:
        super().__init__()
        self.name = name
        self.n_actions = n_actions
        self.ref_action = ref_action
        self.update_every = max(int(update_every), 1)
        self.active = bool(active)

        # Categorical policy over discrete configurations of this module
        self.meta_logits = nn.Parameter(torch.zeros(n_actions, dtype=torch.float32))
        self.current_action: int = ref_action
        self.temperature: float = 1.0
        self.ema_baseline: float = 0.0
        self.ema_initialized: bool = False

        # Adaptive timescale gate g_i^t = sigmoid(gate_logit)
        self.gate_logit = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        # Tracking for H2 (local metric) and credit assignment D_i
        self.last_local_metric: float = 0.0
        self.last_credit_D: float = 0.0
        self.credit_history: List[float] = []
        self.action_history: List[int] = []
        self.local_metric_history: List[float] = []

    def get_probs(self) -> torch.Tensor:
        return F.softmax(self.meta_logits / max(self.temperature, 0.1), dim=0)

    def get_entropy(self) -> torch.Tensor:
        p = self.get_probs()
        return -(p * torch.log(p.clamp(min=1e-8))).sum()

    def get_gate_prob(self) -> float:
        return float(torch.sigmoid(self.gate_logit).item())

    def sample_action(self, deterministic: bool = False) -> Tuple[int, torch.Tensor]:
        """Sample a configuration action (or return reference action if inactive)."""
        if not self.active:
            self.current_action = self.ref_action
            return self.ref_action, torch.tensor(0.0, device=self.meta_logits.device)

        probs = self.get_probs()
        if deterministic:
            action = int(torch.argmax(probs).item())
        else:
            action = int(torch.multinomial(probs, num_samples=1).item())
        log_prob = torch.log(probs[action].clamp(min=1e-8))
        self.current_action = action
        return action, log_prob

    def set_reference(self) -> int:
        """Temporarily switch to reference configuration z_i^ref; returns previous action."""
        prev = self.current_action
        self.current_action = self.ref_action
        return prev

    def restore_action(self, action: int) -> None:
        self.current_action = int(action)

    def update_from_reward(
        self,
        reward: float,
        action: int,
        lr: float = 0.15,
        entropy_temp: float = 0.02,
        ema_decay: float = 0.85,
    ) -> float:
        """REINFORCE + entropy regularization update for module meta_logits.

        Returns the advantage (reward - baseline).
        """
        if not self.active:
            return 0.0

        if not self.ema_initialized:
            self.ema_baseline = float(reward)
            self.ema_initialized = True
        advantage = float(reward) - self.ema_baseline
        self.ema_baseline = ema_decay * self.ema_baseline + (1.0 - ema_decay) * float(reward)

        # Analytical gradient of: advantage * log p(a) + T * H(p)
        with torch.no_grad():
            probs = self.get_probs()
            one_hot = torch.zeros_like(probs)
            one_hot[action] = 1.0
            grad_logp = (one_hot - probs) / max(self.temperature, 0.1)

            log_p = torch.log(probs.clamp(min=1e-8))
            entropy = -(probs * log_p).sum()
            # dH/dlogits = -p * (log p + H) / tau
            grad_ent = -probs * (log_p + entropy) / max(self.temperature, 0.1)

            gate = float(torch.sigmoid(self.gate_logit).item())
            step_vec = gate * lr * (advantage * grad_logp + entropy_temp * grad_ent)
            self.meta_logits.add_(step_vec.clamp(-0.5, 0.5))
            self.meta_logits.clamp_(-4.0, 4.0)

        self.last_credit_D = float(reward)
        self.credit_history.append(float(reward))
        self.action_history.append(int(action))
        return advantage

    def describe_action(self, action: Optional[int] = None) -> str:
        idx = self.current_action if action is None else action
        return f"action_{idx}"

    def snapshot(self) -> ModuleSnapshot:
        return ModuleSnapshot(
            name=self.name,
            active=self.active,
            timescale=self.update_every,
            local_metric=float(self.last_local_metric),
            meta_params={
                "action": int(self.current_action),
                "action_desc": self.describe_action(),
                "probs": [round(float(x), 4) for x in self.get_probs().detach().cpu().tolist()],
            },
            credit_D=float(self.last_credit_D),
            gate_prob=self.get_gate_prob(),
        )


def mask_to_bitstring(mask: Sequence[int]) -> str:
    return "".join("1" if int(m) else "0" for m in mask)


def bitstring_to_mask(bits: str) -> Tuple[int, ...]:
    return tuple(1 if ch == "1" else 0 for ch in bits)


def compute_pairwise_synergy(
    utilities_by_mask: Dict[str, float],
    module_names: Sequence[str] = MODULE_NAMES,
) -> Dict[str, Any]:
    """Compute exact pairwise synergy matrix I_ij = U_11 - U_10 - U_01 + U_00.

    Supports both:
      - Base-context synergy (evaluated around all-zero baseline 000000)
      - Expected marginal synergy (averaged over all 2^(M-2) background masks S)
    """
    m = len(module_names)
    base_I = np.zeros((m, m), dtype=np.float64)
    avg_I = np.zeros((m, m), dtype=np.float64)
    zeros = "0" * m

    for i in range(m):
        for j in range(i + 1, m):
            # 1. Base-context synergy at S = empty
            if zeros in utilities_by_mask:
                b00 = list(zeros)
                b10 = list(zeros)
                b10[i] = "1"
                b01 = list(zeros)
                b01[j] = "1"
                b11 = list(zeros)
                b11[i] = "1"
                b11[j] = "1"
                keys = ("".join(b00), "".join(b10), "".join(b01), "".join(b11))
                if all(k in utilities_by_mask for k in keys):
                    val = (
                        utilities_by_mask[keys[3]]
                        - utilities_by_mask[keys[1]]
                        - utilities_by_mask[keys[2]]
                        + utilities_by_mask[keys[0]]
                    )
                    base_I[i, j] = base_I[j, i] = val

            # 2. Marginalized synergy over all available background subsets
            vals = []
            for bits, u00 in utilities_by_mask.items():
                if len(bits) != m or bits[i] != "0" or bits[j] != "0":
                    continue
                b10 = bits[:i] + "1" + bits[i + 1 :]
                b01 = bits[:j] + "1" + bits[j + 1 :]
                b11 = list(bits)
                b11[i] = "1"
                b11[j] = "1"
                b11_s = "".join(b11)
                if b10 in utilities_by_mask and b01 in utilities_by_mask and b11_s in utilities_by_mask:
                    vals.append(
                        utilities_by_mask[b11_s]
                        - utilities_by_mask[b10]
                        - utilities_by_mask[b01]
                        + u00
                    )
            if vals:
                avg_I[i, j] = avg_I[j, i] = float(np.mean(vals))

    return {
        "module_names": list(module_names),
        "base_synergy_matrix": base_I.tolist(),
        "avg_synergy_matrix": avg_I.tolist(),
    }


def compute_shapley_values(
    utilities_by_mask: Dict[str, float],
    module_names: Sequence[str] = MODULE_NAMES,
) -> Dict[str, float]:
    """Compute exact Shapley values phi_i over the 2^M participation lattice."""
    m = len(module_names)
    fact = [math.factorial(k) for k in range(m + 1)]
    shapley: Dict[str, float] = {}

    for i, name in enumerate(module_names):
        total = 0.0
        weight_sum = 0.0
        for bits, u_s in utilities_by_mask.items():
            if len(bits) != m or bits[i] != "0":
                continue
            b_with_i = bits[:i] + "1" + bits[i + 1 :]
            if b_with_i not in utilities_by_mask:
                continue
            s_size = bits.count("1")
            w = fact[s_size] * fact[m - s_size - 1] / fact[m]
            total += w * (utilities_by_mask[b_with_i] - u_s)
            weight_sum += w
        shapley[name] = float(total / weight_sum) if weight_sum > 0 else 0.0
    return shapley
