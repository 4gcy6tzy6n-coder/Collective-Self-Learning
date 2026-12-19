"""Universal Plasticity Bank (R1-R5) + Autonomous MetaPhase 3.0 Rule-Switching Controller.

All 5 learning rules operate on the EXACT SAME neural architecture `PlasticCircuit`:
  - R1_backprop:     Exact autograd + AdamW on slow weights (needs differentiable targets)
  - R2_fast_delta:   Online rank-1 Delta-Rule fast weights (zero backprop, rapid drift adaptation)
  - R3_three_factor: Local eligibility trace E_t gated by global scalar reward modulator m_t
  - R4_zero_order:   Two-point SPSA / MeZO perturbation gradient estimate (works on non-diff loss)
  - R5_frozen:       Myelinated frozen weights (zero plasticity cost, zero forgetting)

Plus `MetaPhase3Controller`: online free-energy meta-learner that detects environmental regime shifts
(non-stationarity, feedback sparsity, substrate energy pressure) and autonomously switches R1..R5.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from metaphase_v3.substrates import RULE_NAMES, SubstrateBase


class PlasticCircuit(nn.Module):
    """Unified 2-layer plastic circuit supporting slow weights, fast Delta weights, and 3D coordinates."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, seed: int = 42) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim

        g = torch.Generator().manual_seed(seed)
        self.W1 = nn.Parameter(torch.randn(hidden_dim, in_dim, generator=g) / math.sqrt(in_dim))
        self.b1 = nn.Parameter(torch.zeros(hidden_dim))
        self.W2 = nn.Parameter(torch.randn(out_dim, hidden_dim, generator=g) / math.sqrt(hidden_dim))
        self.b2 = nn.Parameter(torch.zeros(out_dim))

        # Online fast-weight associative matrix (for R2_fast_delta)
        self.register_buffer("W_fast", torch.zeros(out_dim, hidden_dim))
        # Local eligibility trace (for R3_three_factor)
        self.register_buffer("E_trace", torch.zeros(out_dim, hidden_dim))
        self.register_buffer("E_trace_in", torch.zeros(hidden_dim, in_dim))

        # 3D cortical coordinates for biological wiring-length cost C_bio
        pos_in = torch.linspace(0.0, 1.0, in_dim).unsqueeze(1).repeat(1, 3)
        pos_h = torch.rand(hidden_dim, 3, generator=g)
        pos_out = torch.linspace(0.0, 1.0, out_dim).unsqueeze(1).repeat(1, 3) + 0.5
        self.register_buffer("dist_W1", torch.cdist(pos_h, pos_in))      # [H, in]
        self.register_buffer("dist_W2", torch.cdist(pos_out, pos_h))     # [out, H]

    def reset_fast_states(self) -> None:
        self.W_fast.zero_()
        self.E_trace.zero_()
        self.E_trace_in.zero_()

    def forward_with_hidden(self, x: torch.Tensor, use_fast: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(F.linear(x, self.W1, self.b1))
        # Normalize hidden features for stable fast-weight / eligibility updates
        h_norm = h / (h.norm(dim=-1, keepdim=True) + 1e-4)
        logits = F.linear(h_norm, self.W2, self.b2)
        if use_fast:
            logits = logits + F.linear(h_norm, self.W_fast)
        return logits, h_norm


class LearningRuleEngine:
    """Executes any of R1..R5 on a PlasticCircuit given a step's observation & feedback."""

    def __init__(
        self,
        model: PlasticCircuit,
        lr_bp: float = 2.5e-2,
        lr_delta: float = 0.65,
        delta_decay: float = 0.90,
        lr_3f: float = 0.25,
        trace_decay: float = 0.55,
        lr_zo: float = 0.08,
        zo_mu: float = 0.05,
    ) -> None:
        self.model = model
        self.opt_bp = torch.optim.AdamW(model.parameters(), lr=lr_bp, weight_decay=1e-4)
        self.lr_delta = lr_delta
        self.delta_decay = delta_decay
        self.lr_3f = lr_3f
        self.trace_decay = trace_decay
        self.lr_zo = lr_zo
        self.zo_mu = zo_mu
        self.reward_ema: float = 0.0
        self._ema_init: bool = False

    def step(
        self,
        rule_name: str,
        x: torch.Tensor,
        y: torch.Tensor,
        is_sparse_reward: bool,
        substrate: SubstrateBase,
    ) -> Dict[str, Any]:
        """Execute one environment step (evaluate BEFORE updating -> strict online prequential protocol!)."""
        use_fast = rule_name == "R2_fast_delta"

        # 1. Prequential evaluation BEFORE seeing feedback (zero leakage!)
        with torch.no_grad():
            logits_eval, h_eval = self.model.forward_with_hidden(x, use_fast=use_fast)
            preds = logits_eval.argmax(dim=-1)
            acc = float((preds == y).float().mean().item())
            ce_loss = float(F.cross_entropy(logits_eval, y).item())
            sub_metrics = substrate.evaluate_cost(rule_name, self.model.W2, h_eval, self.model.dist_W2)

        # 2. Apply chosen learning rule
        if rule_name == "R5_frozen":
            pass

        elif rule_name == "R1_backprop":
            # Backprop requires differentiable supervision! Under pure sparse scalar reward,
            # standard BP has no target gradient. Does NOT destroy W_fast when switching!
            if not is_sparse_reward:
                logits, _ = self.model.forward_with_hidden(x, use_fast=False)
                loss = F.cross_entropy(logits, y)
                self.opt_bp.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                self.opt_bp.step()

        elif rule_name == "R2_fast_delta":
            with torch.no_grad():
                logits, h = self.model.forward_with_hidden(x, use_fast=True)
                probs = F.softmax(logits, dim=-1)
                if not is_sparse_reward:
                    target_oh = F.one_hot(y, num_classes=self.model.out_dim).float()
                    err = target_oh - probs  # [B, out]
                    delta_w = torch.matmul(err.t(), h) / max(x.shape[0], 1)
                    self.model.W_fast.mul_(self.delta_decay).add_(self.lr_delta * delta_w)
                    self.model.W_fast.clamp_(-3.5, 3.5)
                else:
                    # Pure Delta-Rule requires a target vector; under pure scalar reward without targets,
                    # its error signal degrades (only weak decay) — highlighting R3 Three-Factor's niche!
                    self.model.W_fast.mul_(0.98)

        elif rule_name == "R3_three_factor":
            # Bio-plausible three-factor local plasticity: works identically on dense OR sparse scalar reward!
            with torch.no_grad():
                logits, h = self.model.forward_with_hidden(x, use_fast=False)
                probs = F.softmax(logits, dim=-1)
                sampled = torch.distributions.Categorical(probs=probs).sample()
                rew_vec = (sampled == y).float()  # Scalar binary reward per sample (no target vector needed!)
                mean_r = float(rew_vec.mean().item())
                if not self._ema_init:
                    self.reward_ema = mean_r
                    self._ema_init = True
                modulator = rew_vec - self.reward_ema  # Dopamine-like RPE m_t
                self.reward_ema = 0.88 * self.reward_ema + 0.12 * mean_r

                act_oh = F.one_hot(sampled, num_classes=self.model.out_dim).float()
                post_dev = act_oh - probs  # Local postsynaptic surprise
                local_corr = torch.matmul((modulator.unsqueeze(-1) * post_dev).t(), h) / max(x.shape[0], 1)
                self.model.E_trace.mul_(self.trace_decay).add_(local_corr)
                self.model.W2.data.add_(self.lr_3f * 1.4 * self.model.E_trace)
                self.model.W2.data.clamp_(-3.5, 3.5)

                # Local input-layer plasticity modulated by scalar RPE
                in_corr = torch.matmul((modulator.unsqueeze(-1) * h).t(), x) / max(x.shape[0], 1)
                self.model.E_trace_in.mul_(self.trace_decay).add_(in_corr)
                self.model.W1.data.add_(0.25 * self.lr_3f * self.model.E_trace_in)
                self.model.W1.data.clamp_(-3.0, 3.0)

        elif rule_name == "R4_zero_order":
            # Two-point SPSA / MeZO perturbation gradient estimate (works on scalar reward or CE loss!)
            with torch.no_grad():
                eps_w2 = torch.randn_like(self.model.W2)
                eps_b2 = torch.randn_like(self.model.b2)

                def eval_obj() -> float:
                    lg, _ = self.model.forward_with_hidden(x, use_fast=False)
                    if not is_sparse_reward:
                        return float(F.cross_entropy(lg, y).item())
                    # Non-differentiable 0-1 error (1 - accuracy)
                    pr = F.softmax(lg, dim=-1)
                    # Expected reward under policy (or sampled accuracy)
                    act = lg.argmax(dim=-1)
                    return float(1.0 - (act == y).float().mean().item() + 0.25 * (1.0 - pr.gather(1, y.unsqueeze(1)).mean().item()))

                self.model.W2.data.add_(self.zo_mu * eps_w2)
                self.model.b2.data.add_(self.zo_mu * eps_b2)
                l_plus = eval_obj()

                self.model.W2.data.sub_(2.0 * self.zo_mu * eps_w2)
                self.model.b2.data.sub_(2.0 * self.zo_mu * eps_b2)
                l_minus = eval_obj()

                # Restore
                self.model.W2.data.add_(self.zo_mu * eps_w2)
                self.model.b2.data.add_(self.zo_mu * eps_b2)

                g_est = max(-10.0, min(10.0, (l_plus - l_minus) / (2.0 * self.zo_mu)))
                self.model.W2.data.sub_(self.lr_zo * g_est * eps_w2)
                self.model.b2.data.sub_(self.lr_zo * g_est * eps_b2)
                self.model.W2.data.clamp_(-3.5, 3.5)

        else:
            raise ValueError(f"Unknown rule: {rule_name}")

        return {
            "acc": acc,
            "ce_loss": ce_loss,
            "cost": sub_metrics.total_cost,
            "compute_cost": sub_metrics.compute_cost,
            "wiring_or_mem": sub_metrics.wiring_or_mem_cost,
            "locality_penalty": sub_metrics.locality_penalty,
        }


class MetaPhase3AdaptiveAgent:
    """Autonomous Meta-Plasticity Controller: maintains discounted free-energy estimates over R1..R5
    and switches learning rules online when environmental regimes or energy budgets shift."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        substrate: SubstrateBase,
        lambda_cost: float = 0.35,
        temp: float = 0.08,
        discount: float = 0.88,
        seed: int = 42,
    ) -> None:
        self.model = PlasticCircuit(in_dim, hidden_dim, out_dim, seed=seed)
        self.engine = LearningRuleEngine(self.model)
        self.substrate = substrate
        self.lambda_cost = lambda_cost
        self.temp = temp
        self.discount = discount
        self.null_loss = math.log(float(out_dim))

        # Discounted sliding free-energy Q-values per rule (adapts rapidly on regime change!)
        self.rule_values = np.zeros(len(RULE_NAMES), dtype=np.float64)
        self.rule_counts = np.zeros(len(RULE_NAMES), dtype=np.float64)
        self.rng = np.random.default_rng(seed)
        self.current_rule_idx: int = 0
        self.switch_every: int = 8
        self.step_count: int = 0
        self._recent_err_ema: float = 0.5
        self._recent_sparse_ema: float = 0.0

    def _select_rule(self, lambda_override: Optional[float] = None) -> str:
        # Warm-start: evaluate each rule briefly
        for i in range(len(RULE_NAMES)):
            if self.rule_counts[i] < 1:
                self.current_rule_idx = i
                return RULE_NAMES[i]

        # Regime-aware free-energy prior:
        # - Under sparse non-differentiable reward, R1/R2 lose direct gradient signal -> boost R3/R4
        # - Under high metabolic lambda & low error -> boost R5_frozen (myelination)
        lam = self.lambda_cost if lambda_override is None else lambda_override
        prior = np.zeros(len(RULE_NAMES), dtype=np.float64)
        if self._recent_sparse_ema > 0.6:
            prior[0] -= 0.25  # R1_backprop lacks gradients
            prior[1] -= 0.15  # R2_fast_delta lacks target vector
            prior[2] += 0.15  # R3_three_factor thrives on scalar RPE
        if lam > 1.0 and self._recent_err_ema < 0.25:
            prior[4] += 0.25  # R5_frozen myelination saves metabolic energy

        scores = self.rule_values + prior
        logits = scores / max(self.temp, 1e-3)
        logits = logits - np.max(logits)
        probs = np.exp(logits)
        probs = probs / np.sum(probs)
        probs = 0.94 * probs + 0.06 / len(RULE_NAMES)
        self.current_rule_idx = int(self.rng.choice(len(RULE_NAMES), p=probs))
        return RULE_NAMES[self.current_rule_idx]

    def step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        is_sparse_reward: bool,
        lambda_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        lam = self.lambda_cost if lambda_override is None else lambda_override
        self._recent_sparse_ema = 0.85 * self._recent_sparse_ema + 0.15 * float(is_sparse_reward)
        if self.step_count % self.switch_every == 0:
            rule_name = self._select_rule(lam)
        else:
            rule_name = RULE_NAMES[self.current_rule_idx]

        res = self.engine.step(rule_name, x, y, is_sparse_reward=is_sparse_reward, substrate=self.substrate)
        norm_err = 1.0 - res["acc"]
        self._recent_err_ema = 0.85 * self._recent_err_ema + 0.15 * norm_err
        utility = -norm_err - lam * res["cost"]

        # Discounted value update (forgets stale regime values when environment shifts!)
        idx = self.current_rule_idx
        if self.rule_counts[idx] == 0:
            self.rule_values[idx] = utility
        else:
            self.rule_values[idx] = self.discount * self.rule_values[idx] + (1.0 - self.discount) * utility
        self.rule_counts[idx] += 1
        self.step_count += 1

        res["rule"] = rule_name
        res["rule_idx"] = idx
        res["utility"] = utility
        return res
