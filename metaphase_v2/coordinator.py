"""Multi-Timescale Coordinator for MetaPhase 2.0 ("Everything Can Self-Learn").

Supports all 8 experimental paradigms:
  1. fixed                  -- All 6 modules frozen at reference z_i^ref
  2. orig_metaphase         -- Only M2_arch active (MetaPhase 1.0 baseline)
  3. independent            -- Active modules optimize their own local proxy metric L_i^local
  4. global_reward          -- Active modules share global utility U(z) on a single timescale
  5. counterfactual         -- Modules receive counterfactual credit D_i = U(z) - U(z_-i, z_i^ref)
  6. multi_timescale        -- Counterfactual credit + multi-timescale separation + adaptive gate g_i^t
  7. adaptive_participation -- Online participation discovery m_i in {0,1} via early credit/synergy probe
  8. oracle                 -- Exact best participation mask m* from 2^6=64 enumeration
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from metaphase.models import MetaPhaseNet
from metaphase_v2.modules import (
    ArchOperatorModule,
    ComputeAllocationModule,
    DataSamplingModule,
    LossFunctionModule,
    MemoryPlasticityModule,
    MetaPhaseV2Backbone,
    OptimizerModule,
    build_v2_optimizer,
)
from metaphase_v2.protocol import (
    DEFAULT_TIMESCALES,
    MODULE_NAMES,
    AdaptiveModuleBase,
    SystemUtilitySpec,
    compute_system_utility,
    mask_to_bitstring,
)


@dataclass
class RunConfig:
    mode: str = "multi_timescale"
    participation_mask: Tuple[int, ...] = (1, 1, 1, 1, 1, 1)
    steps: int = 240
    batch_size: int = 64
    base_lr: float = 3e-3
    arch_lr: float = 2.5e-2
    meta_lr: float = 0.25
    entropy_temp: float = 0.03
    sync_period: int = 20          # Single timescale period used by non-multi-timescale modes
    eval_every: int = 20
    warmup_frac: float = 0.20
    probe_frac: float = 0.40       # Early probe fraction for adaptive_participation (H3/H5)
    compile_frac: float = 0.70     # Law 3 Stage-1->Stage-2 crystallization point (30% post-compile fine-tune)
    max_adaptive_k: int = 3        # Sparsity cap for H5 synergy-aware subset selection
    seed: int = 42
    compile_at_end: bool = True


class MetaPhaseV2Coordinator:
    """Orchestrates M1..M6 self-learning modules under a unified global utility objective."""

    def __init__(
        self,
        backbone: MetaPhaseV2Backbone,
        utility_spec: SystemUtilitySpec,
        config: RunConfig,
        task_type: str = "seq_cls",
        device: Optional[torch.device] = None,
    ) -> None:
        self.backbone = backbone
        self.spec = utility_spec
        self.cfg = config
        self.task_type = task_type
        self.device = device or next(backbone.parameters()).device

        mask = self._resolve_initial_mask(config.mode, config.participation_mask)
        use_multi_ts = config.mode in ("multi_timescale", "adaptive_participation", "oracle")

        def ts(name: str) -> int:
            return DEFAULT_TIMESCALES[name] if use_multi_ts else config.sync_period

        self.m1_data = DataSamplingModule(active=bool(mask[0]), update_every=ts("M1_data"))
        self.m2_arch = ArchOperatorModule(active=bool(mask[1]), update_every=ts("M2_arch"))
        self.m3_loss = LossFunctionModule(active=bool(mask[2]), update_every=ts("M3_loss"))
        self.m4_optim = OptimizerModule(
            base_lr=config.base_lr,
            arch_lr=config.arch_lr,
            active=bool(mask[3]),
            update_every=ts("M4_optim"),
        )
        self.m5_memory = MemoryPlasticityModule(active=bool(mask[4]), update_every=ts("M5_memory"))
        self.m6_compute = ComputeAllocationModule(active=bool(mask[5]), update_every=ts("M6_compute"))

        self.modules: Dict[str, AdaptiveModuleBase] = {
            "M1_data": self.m1_data,
            "M2_arch": self.m2_arch,
            "M3_loss": self.m3_loss,
            "M4_optim": self.m4_optim,
            "M5_memory": self.m5_memory,
            "M6_compute": self.m6_compute,
        }
        self.optimizer = build_v2_optimizer(backbone, base_lr=config.base_lr, arch_lr=config.arch_lr)

        # Rolling instability trackers for R(z)
        self._grad_norm_hist: List[float] = []
        self._val_loss_hist: List[float] = []
        self._marginal_credits: Dict[str, List[float]] = {name: [] for name in MODULE_NAMES}
        self._coactive_deltas: Dict[Tuple[str, str], List[float]] = {}
        self._probe_completed: bool = False
        self.discovered_mask: Tuple[int, ...] = tuple(int(m) for m in mask)

    @staticmethod
    def _resolve_initial_mask(mode: str, mask: Tuple[int, ...]) -> Tuple[int, ...]:
        if mode == "fixed":
            return (0, 0, 0, 0, 0, 0)
        if mode == "orig_metaphase":
            return (0, 1, 0, 0, 0, 0)
        return tuple(int(m) for m in mask)

    def active_mask(self) -> Tuple[int, ...]:
        return tuple(1 if self.modules[name].active else 0 for name in MODULE_NAMES)

    def n_active(self) -> int:
        return sum(self.active_mask())

    def _compute_instability_risk(self) -> float:
        """Compute bounded risk R(z) >= 0 from gradient norm spikes & val-loss volatility."""
        g_risk = 0.0
        if len(self._grad_norm_hist) >= 3:
            recent_g = np.asarray(self._grad_norm_hist[-10:], dtype=np.float64)
            # Excess gradient norm above healthy baseline (1.5)
            g_risk = float(np.mean(np.maximum(0.0, recent_g - 1.5)) / 5.0)

        v_risk = 0.0
        if len(self._val_loss_hist) >= 3:
            recent_v = np.asarray(self._val_loss_hist[-6:], dtype=np.float64)
            diffs = np.diff(recent_v)
            # Penalize upward loss spikes on validation
            v_risk = float(np.mean(np.maximum(0.0, diffs)) / max(self.spec.null_loss, 1e-6))

        return float(min(g_risk + 2.0 * v_risk, 5.0))

    @torch.no_grad()
    def evaluate_split(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        extra_metric_fn: Optional[Callable[[torch.Tensor, torch.Tensor], Dict[str, float]]] = None,
        rel_bins: Optional[torch.Tensor] = None,
        local_mask: Optional[torch.Tensor] = None,
        max_batch: int = 256,
    ) -> Dict[str, float]:
        """Evaluate backbone on a dataset split (Meta-Val or Held-out Test)."""
        self.backbone.eval()
        self.m5_memory.apply_to_model(self.backbone.net)
        layer_gates = self.m6_compute.get_layer_gates(len(self.backbone.net.layers))

        n = x.shape[0]
        total_loss = 0.0
        total_cost = 0.0
        all_logits = []
        n_batches = 0

        for start in range(0, n, max_batch):
            xb = x[start : start + max_batch].to(self.device)
            yb = y[start : start + max_batch].to(self.device)
            logits, cost = self.backbone(xb, layer_gates=layer_gates, rel_bins=rel_bins, local_mask=local_mask)

            if self.task_type == "regression":
                loss = F.mse_loss(logits, yb)
            elif logits.ndim == 3:
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1), ignore_index=-100)
            else:
                loss = F.cross_entropy(logits, yb)

            total_loss += float(loss.item())
            total_cost += float(cost.item())
            all_logits.append(logits.detach().cpu())
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        avg_cost = total_cost / max(n_batches, 1)
        risk = self._compute_instability_risk()
        utility = compute_system_utility(
            avg_loss,
            avg_cost,
            risk,
            self.spec,
            n_active_modules=self.n_active(),
            include_adapt_cost=False,
        )
        utility_net = compute_system_utility(
            avg_loss,
            avg_cost,
            risk,
            self.spec,
            n_active_modules=self.n_active(),
            include_adapt_cost=True,
        )

        out = {
            "loss": avg_loss,
            "cost": avg_cost,
            "risk": risk,
            "utility": utility,
            "utility_net": utility_net,
        }
        if extra_metric_fn is not None:
            full_logits = torch.cat(all_logits, dim=0)
            out.update(extra_metric_fn(full_logits, y.cpu()))
        self.backbone.train()
        return out

    @torch.no_grad()
    def _estimate_counterfactual_credit(
        self,
        mod_name: str,
        x_val_batch: torch.Tensor,
        y_val_batch: torch.Tensor,
        base_utility: float,
        rel_bins: Optional[torch.Tensor] = None,
        local_mask: Optional[torch.Tensor] = None,
    ) -> float:
        """Low-cost CRN counterfactual credit D_i = U(z) - U(z_-i, z_i^ref) on same val batch."""
        mod = self.modules[mod_name]
        if not mod.active or mod.current_action == mod.ref_action:
            return 0.0

        # Direct forward-sensitive modules (M5_memory, M6_compute) can be probed identically on CRN batch
        if mod_name in ("M5_memory", "M6_compute"):
            prev_act = mod.set_reference()
            res_ref = self.evaluate_split(
                x_val_batch, y_val_batch, rel_bins=rel_bins, local_mask=local_mask, max_batch=x_val_batch.shape[0]
            )
            mod.restore_action(prev_act)
            self.m5_memory.apply_to_model(self.backbone.net)
            return float(base_utility - res_ref["utility"])

        # Training-dynamics modules (M1_data, M2_arch, M3_loss, M4_optim):
        # Use difference against EMA reference baseline of global utility + risk-adjusted delta
        ref_u = mod.ema_baseline if mod.ema_initialized else base_utility
        return float(base_utility - ref_u)

    def _run_adaptive_participation_pruning(
        self,
        x_val: torch.Tensor,
        y_val: torch.Tensor,
        rel_bins: Optional[torch.Tensor] = None,
        local_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """H3/H5: Synergy-aware participation selection from early marginal credits & CRN probes.

        Evaluates each module's true marginal credit D_i (plus direct CRN ablation for forward-sensitive
        modules M5/M6 and simulated Top-1 compile check for M2) and picks the subset S (|S| <= max_adaptive_k)
        maximizing sum_{i in S} s_i + sum_{i<j in S} I_hat_{ij} - gamma_adapt * |S|.
        """
        if self._probe_completed:
            return
        self._probe_completed = True

        # CRN validation slice for direct marginal probes
        v_n = min(128, x_val.shape[0])
        xv, yv = x_val[:v_n], y_val[:v_n]
        base_res = self.evaluate_split(xv, yv, rel_bins=rel_bins, local_mask=local_mask, max_batch=v_n)
        base_u = base_res["utility"]

        scores: Dict[str, float] = {}
        for name in MODULE_NAMES:
            mod = self.modules[name]
            if not mod.active:
                scores[name] = -1e9
                continue
            hist = self._marginal_credits[name]
            hist_mean = float(np.mean(hist)) if hist else 0.0
            if name in ("M5_memory", "M6_compute"):
                crn_d = self._estimate_counterfactual_credit(
                    name, xv, yv, base_u, rel_bins=rel_bins, local_mask=local_mask
                )
                scores[name] = 0.5 * crn_d + 0.5 * hist_mean
            elif name == "M2_arch":
                # Check if Top-1 argmax op is competitive (avoids pre-compile illusion!)
                with torch.no_grad():
                    ent = float(np.mean([float(ly.op_bank.get_probs().max().item()) for ly in self.backbone.net.layers]))
                # Reward M2 only if it has both positive marginal credit and non-degenerate confidence
                scores[name] = hist_mean + 0.02 * (ent - 0.35)
            else:
                scores[name] = hist_mean

        # Estimate pairwise synergy I_hat_{ij} from co-active improvement history
        pair_syn: Dict[Tuple[str, str], float] = {}
        for i, ni in enumerate(MODULE_NAMES):
            for j in range(i + 1, len(MODULE_NAMES)):
                nj = MODULE_NAMES[j]
                vals = self._coactive_deltas.get((ni, nj), [])
                pair_syn[(ni, nj)] = float(np.mean(vals)) if vals else 0.0

        # Exact search over all 2^6 subsets up to max_adaptive_k (64 checks, <0.1ms!)
        best_score = -1e9
        best_subset: Tuple[int, ...] = (0, 0, 0, 0, 0, 0)
        import itertools

        for mask in itertools.product([0, 1], repeat=len(MODULE_NAMES)):
            k = sum(mask)
            if k == 0 or k > self.cfg.max_adaptive_k:
                continue
            active_names = [MODULE_NAMES[i] for i, m in enumerate(mask) if m == 1]
            if any(not self.modules[n].active for n in active_names):
                continue
            sub_score = sum(scores[n] for n in active_names)
            for idx_a in range(len(active_names)):
                for idx_b in range(idx_a + 1, len(active_names)):
                    key = (active_names[idx_a], active_names[idx_b])
                    sub_score += 0.25 * pair_syn.get(key, 0.0)
            sub_score -= self.spec.gamma_adapt * k
            if sub_score > best_score:
                best_score = sub_score
                best_subset = mask

        for i, name in enumerate(MODULE_NAMES):
            mod = self.modules[name]
            if best_subset[i] == 0:
                mod.active = False
                mod.current_action = mod.ref_action
            else:
                mod.active = True

        self.discovered_mask = tuple(best_subset)

    def train_and_evaluate(
        self,
        x_tr: torch.Tensor,
        y_tr: torch.Tensor,
        x_val: torch.Tensor,
        y_val: torch.Tensor,
        x_te: torch.Tensor,
        y_te: torch.Tensor,
        extra_metric_fn: Optional[Callable[[torch.Tensor, torch.Tensor], Dict[str, float]]] = None,
        rel_bins: Optional[torch.Tensor] = None,
        local_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Run full training loop with strict Train / Meta-Val / Held-out Test separation."""
        t0 = time.perf_counter()
        n_tr = x_tr.shape[0]
        n_val = x_val.shape[0]
        warmup_steps = int(self.cfg.steps * self.cfg.warmup_frac)
        probe_step = int(self.cfg.steps * self.cfg.probe_frac)
        compile_step = int(self.cfg.steps * self.cfg.compile_frac)
        prev_global_u: Optional[float] = None

        # Sample initial actions for active modules
        for mod in self.modules.values():
            mod.sample_action(deterministic=False)

        val_curve: List[Dict[str, float]] = []
        self.backbone.train()

        for step in range(1, self.cfg.steps + 1):
            step_frac = step / max(self.cfg.steps, 1)

            # 1. Apply module configurations to model & optimizer
            arch_lam_mult = self.m2_arch.apply_to_model(self.backbone.net, step_frac)
            self.m4_optim.apply_to_optimizer(self.optimizer)
            self.m5_memory.apply_to_model(self.backbone.net)
            layer_gates = self.m6_compute.get_layer_gates(len(self.backbone.net.layers))

            # 2. Sample training mini-batch
            idx = torch.randint(0, n_tr, (min(self.cfg.batch_size, n_tr),))
            xb = x_tr[idx].to(self.device)
            yb = y_tr[idx].to(self.device)

            # 3. Forward pass
            logits, compute_cost = self.backbone(xb, layer_gates=layer_gates, rel_bins=rel_bins, local_mask=local_mask)

            # 4. M3 loss shaping + M1 sample reweighting
            per_sample_loss, raw_train_loss = self.m3_loss.compute_per_sample_loss(
                logits, yb, task_type=self.task_type
            )
            sample_w = self.m1_data.compute_sample_weights(per_sample_loss)
            task_loss = (sample_w * per_sample_loss).mean()

            # Record local proxy metrics for M2, M4, M5, M6
            self.m2_arch.last_local_metric = -raw_train_loss
            self.m2_arch.local_metric_history.append(-raw_train_loss)
            self.m4_optim.record_step_drop(raw_train_loss)
            self.m5_memory.record_local_metric(raw_train_loss)
            self.m6_compute.record_local_metric(raw_train_loss)

            # Total training objective (includes M2 metabolic cost during Stage-1 adiabatic search)
            if self.m2_arch.active and not self.backbone.net.is_compiled and step > warmup_steps:
                lam_eff = self.spec.lambda_cost * arch_lam_mult * min(1.0, (step - warmup_steps) / max(warmup_steps, 1))
                total_loss = task_loss / max(self.spec.null_loss, 1e-8) + lam_eff * compute_cost
            else:
                total_loss = task_loss

            self.optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(self.backbone.parameters(), 2.0).item())
            if math.isfinite(grad_norm):
                self._grad_norm_hist.append(grad_norm)
            self.optimizer.step()

            # 5. Multi-timescale meta-updates on Meta-Val
            if step >= warmup_steps and self.cfg.mode != "fixed":
                due_modules = [
                    name
                    for name in MODULE_NAMES
                    if self.modules[name].active and (step % self.modules[name].update_every == 0)
                ]
                if due_modules:
                    # Sample a Meta-Val batch (Common Random Numbers across counterfactual probes)
                    v_idx = torch.randint(0, n_val, (min(128, n_val),))
                    xv, yv = x_val[v_idx], y_val[v_idx]
                    val_res = self.evaluate_split(
                        xv, yv, rel_bins=rel_bins, local_mask=local_mask, max_batch=xv.shape[0]
                    )
                    self._val_loss_hist.append(val_res["loss"])
                    global_u = val_res["utility"]
                    step_u_delta = (global_u - prev_global_u) if prev_global_u is not None else 0.0
                    prev_global_u = global_u

                    # Record pairwise co-active utility deltas for H5 synergy estimation
                    active_nonref = [
                        n for n in MODULE_NAMES if self.modules[n].active and self.modules[n].current_action != self.modules[n].ref_action
                    ]
                    for ia in range(len(active_nonref)):
                        for ib in range(ia + 1, len(active_nonref)):
                            pair_key = (active_nonref[ia], active_nonref[ib])
                            self._coactive_deltas.setdefault(pair_key, []).append(step_u_delta)

                    for name in due_modules:
                        mod = self.modules[name]
                        credit_d = self._estimate_counterfactual_credit(
                            name, xv, yv, global_u, rel_bins=rel_bins, local_mask=local_mask
                        )
                        self._marginal_credits[name].append(credit_d)

                        if self.cfg.mode == "independent":
                            # Selfish local reward: each module optimizes ONLY its own local metric
                            reward = mod.last_local_metric
                        elif self.cfg.mode in ("global_reward", "orig_metaphase"):
                            reward = global_u
                        else:
                            # counterfactual / multi_timescale / adaptive_participation / oracle
                            reward = global_u + 0.5 * credit_d

                        mod.update_from_reward(
                            reward=reward,
                            action=mod.current_action,
                            lr=self.cfg.meta_lr,
                            entropy_temp=self.cfg.entropy_temp,
                        )
                        # Sample next action for the next timescale window
                        mod.sample_action(deterministic=(step > int(0.85 * self.cfg.steps)))

            # 6. Adaptive participation pruning (H3 / H5)
            if self.cfg.mode == "adaptive_participation" and step == probe_step:
                self._run_adaptive_participation_pruning(
                    x_val, y_val, rel_bins=rel_bins, local_mask=local_mask
                )

            # 6b. Law 3 Stage-1 -> Stage-2 Crystallization with 30% post-compile fine-tuning
            if (
                self.cfg.compile_at_end
                and self.m2_arch.active
                and not self.backbone.net.is_compiled
                and step == compile_step
            ):
                self.backbone.net.compile_full()
                self.optimizer = build_v2_optimizer(
                    self.backbone, base_lr=self.cfg.base_lr * 0.7, arch_lr=self.cfg.arch_lr * 0.3
                )

            # 7. Periodic logging
            if step % self.cfg.eval_every == 0 or step == self.cfg.steps:
                v_snap = self.evaluate_split(x_val, y_val, extra_metric_fn=extra_metric_fn, rel_bins=rel_bins, local_mask=local_mask)
                val_curve.append({"step": step, **v_snap})

        # Select deterministic MAP actions for final evaluation
        for mod in self.modules.values():
            mod.sample_action(deterministic=True)
        self.m5_memory.apply_to_model(self.backbone.net)

        if self.cfg.compile_at_end and self.m2_arch.active and not self.backbone.net.is_compiled:
            self.backbone.net.compile_full()

        wall_time = time.perf_counter() - t0

        # Final evaluation on Meta-Val and STRICTLY HELD-OUT Independent Test Set
        final_val = self.evaluate_split(x_val, y_val, extra_metric_fn=extra_metric_fn, rel_bins=rel_bins, local_mask=local_mask)
        final_test = self.evaluate_split(x_te, y_te, extra_metric_fn=extra_metric_fn, rel_bins=rel_bins, local_mask=local_mask)

        snapshots = {name: self.modules[name].snapshot().__dict__ for name in MODULE_NAMES}
        local_summary = {
            name: float(np.mean(self.modules[name].local_metric_history[-20:]))
            if self.modules[name].local_metric_history
            else 0.0
            for name in MODULE_NAMES
        }

        return {
            "mode": self.cfg.mode,
            "initial_mask": mask_to_bitstring(self.cfg.participation_mask),
            "final_mask": mask_to_bitstring(self.active_mask()),
            "n_active": self.n_active(),
            "seed": self.cfg.seed,
            "wall_time_sec": round(wall_time, 3),
            "val": final_val,
            "test": final_test,
            "local_metrics": local_summary,
            "modules": snapshots,
            "arch": self.backbone.net.export_architecture(),
            "val_curve": val_curve,
        }
