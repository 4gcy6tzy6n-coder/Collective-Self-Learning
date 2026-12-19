"""MetaPhase 3.0 Phase 3.2 (H8): Testing M2–M4 interactions.

Directly targets the negative synergy I_24 = -0.0762 between M2_arch and M4_optim discovered in
MetaPhase 2.0 H6 at d_model=256. Tests widths 64, 128 and 256 on MQAR (strict Train / Meta-Val / Held-out Test).

Compares 3 regimes head-to-head on identical masks {000000, 010000, 000100, 010100, 111111}:
  1. mp2_coupled:  MetaPhase 2.0 baseline (shared coupled AdamW across weights & arch)
  2. naive_dale:   Biological negative control (blindly imposing Dale's Law sign constraints)
  3. mp3_ei_diff:  MetaPhase 3.0 (Rule Differentiation + Bio E/I Disinhibitory Subspace Gating)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase.models import count_parameters
from metaphase.trainer import get_device, summarize_seeds
from metaphase_v2.benchmarks import load_mqar_3split
from metaphase_v2.coordinator import MetaPhaseV2Coordinator, RunConfig
from metaphase_v2.exp_64_enum import save_json
from metaphase_v2.modules import MetaPhaseV2Backbone, build_v2_optimizer
from metaphase_v2.protocol import MODULE_NAMES, SystemUtilitySpec, mask_to_bitstring

H8_MASKS: List[Tuple[int, ...]] = [
    (0, 0, 0, 0, 0, 0),  # Fixed (U_00)
    (0, 1, 0, 0, 0, 0),  # M2_arch only (U_10)
    (0, 0, 0, 1, 0, 0),  # M4_optim only (U_01)
    (0, 1, 0, 1, 0, 0),  # M2 + M4 pair (U_11 -> exact I_24 = U_11 - U_10 - U_01 + U_00)
    (1, 1, 1, 1, 1, 1),  # All 6 active (tests whether collective ceiling rises!)
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def enforce_naive_dales_law(model: nn.Module, exc_frac: float = 0.8) -> None:
    """Biological negative control: clamp 2D linear weights so 80% columns are excitatory (+), 20% inhibitory (-)."""
    for name, p in model.named_parameters():
        if p.ndim == 2 and p.requires_grad and "emb" not in name and "head" not in name:
            n_in = p.shape[1]
            n_exc = int(n_in * exc_frac)
            p.data[:, :n_exc].clamp_(min=0.0)
            p.data[:, n_exc:].clamp_(max=0.0)


class MetaPhase3EICoordinator(MetaPhaseV2Coordinator):
    """MetaPhase 3.0 Coordinator with Rule Differentiation + Bio E/I Disinhibitory Gating.

    Key mechanisms (H8):
      1. Rule Differentiation: Decouples slow weights (R1 AdamW, modulated by M4_optim) from
         structural architecture logits (isolated SGD/ZO-like structural optimizer immune to M4 jerks).
      2. Bio E/I Lateral Inhibition & Disinhibition:
         - During Stage-1 structural plasticity (M2 active & uncompiled), lateral inhibition Gamma_{2->4}
           damps M4_optim's aggressive LR/WD swings to prevent gradient turbulence from hijacking M2.
         - When gradient norm spikes, lateral inhibition Gamma_{4->2} freezes structural updates.
         - Upon Stage-2 myelination (compile_full at 70%), SST/VIP-like disinhibition releases M4_optim
           to full expressive fine-tuning capacity!
    """

    def __init__(
        self,
        backbone: MetaPhaseV2Backbone,
        utility_spec: SystemUtilitySpec,
        config: RunConfig,
        regime: str = "mp3_ei_diff",
        task_type: str = "seq_cls",
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__(backbone, utility_spec, config, task_type=task_type, device=device)
        self.regime = regime
        self.arch_optimizer: Optional[torch.optim.Optimizer] = None
        # Biologically, lateral E/I inhibition Gamma_{2<->4} fires ONLY when competing modules co-activate!
        # Single-module baselines (000000, 010000, 000100) use the mp2_coupled code path. Check numeric agreement per seed.
        self.ei_coactive: bool = bool(self.regime == "mp3_ei_diff" and self.m2_arch.active and self.m4_optim.active)

        if self.ei_coactive:
            # Decouple weight optimizer (R1) from structural optimizer (isolated SGD with gentle momentum)
            w_decay, w_nodecay, arch_p = [], [], []
            for name, p in backbone.named_parameters():
                if not p.requires_grad:
                    continue
                if name.endswith(".logits") or "log_temp" in name or "dyt_alpha" in name:
                    arch_p.append(p)
                elif p.ndim <= 1 or "W0" in name or "pos_scale" in name or "bin_kernel" in name:
                    w_nodecay.append(p)
                else:
                    w_decay.append(p)
            w_groups = []
            if w_decay:
                w_groups.append({"params": w_decay, "lr": config.base_lr, "weight_decay": 0.01, "has_decay": True, "is_arch": False})
            if w_nodecay:
                w_groups.append({"params": w_nodecay, "lr": config.base_lr, "weight_decay": 0.0, "has_decay": False, "is_arch": False})
            self.optimizer = torch.optim.AdamW(w_groups)
            if arch_p:
                # Completely independent structural optimizer (no shared AdamW second-moment coupling!)
                self.arch_optimizer = torch.optim.SGD(arch_p, lr=config.arch_lr * 1.4, momentum=0.5)

    def _apply_ei_gated_m4(self, is_m2_plastic: bool) -> None:
        """Apply M4_optim with bio E/I lateral inhibition when M2_arch is actively reorganizing."""
        self.m4_optim.apply_to_optimizer(self.optimizer)
        if self.ei_coactive and is_m2_plastic:
            # Lateral inhibition Gamma_{2->4}: damp aggressive LR/WD swings while topology is fluid
            for grp in self.optimizer.param_groups:
                raw_lr = grp["lr"]
                damped_lr = 0.55 * self.cfg.base_lr + 0.45 * raw_lr
                grp["lr"] = max(0.75 * self.cfg.base_lr, min(1.25 * self.cfg.base_lr, damped_lr))
                if grp.get("has_decay", False):
                    grp["weight_decay"] = min(grp["weight_decay"], 0.02)

    def train_and_evaluate(
        self,
        x_tr: torch.Tensor,
        y_tr: torch.Tensor,
        x_val: torch.Tensor,
        y_val: torch.Tensor,
        x_te: torch.Tensor,
        y_te: torch.Tensor,
        extra_metric_fn=None,
        rel_bins=None,
        local_mask=None,
    ) -> Dict[str, Any]:
        if self.regime == "mp2_coupled" or (self.regime == "mp3_ei_diff" and not self.ei_coactive):
            return super().train_and_evaluate(
                x_tr, y_tr, x_val, y_val, x_te, y_te, extra_metric_fn, rel_bins, local_mask
            )

        t0 = time.perf_counter()
        n_tr = x_tr.shape[0]
        n_val = x_val.shape[0]
        warmup_steps = int(self.cfg.steps * self.cfg.warmup_frac)
        compile_step = int(self.cfg.steps * self.cfg.compile_frac)

        for mod in self.modules.values():
            mod.sample_action(deterministic=False)

        if self.regime == "naive_dale":
            enforce_naive_dales_law(self.backbone.net)

        self.backbone.train()
        for step in range(1, self.cfg.steps + 1):
            step_frac = step / max(self.cfg.steps, 1)
            is_m2_plastic = self.m2_arch.active and (not self.backbone.net.is_compiled)

            arch_lam_mult = self.m2_arch.apply_to_model(self.backbone.net, step_frac)
            self._apply_ei_gated_m4(is_m2_plastic)
            self.m5_memory.apply_to_model(self.backbone.net)
            layer_gates = self.m6_compute.get_layer_gates(len(self.backbone.net.layers))

            idx = torch.randint(0, n_tr, (min(self.cfg.batch_size, n_tr),))
            xb = x_tr[idx].to(self.device)
            yb = y_tr[idx].to(self.device)

            logits, compute_cost = self.backbone(xb, layer_gates=layer_gates, rel_bins=rel_bins, local_mask=local_mask)
            per_sample_loss, raw_train_loss = self.m3_loss.compute_per_sample_loss(logits, yb, task_type=self.task_type)
            sample_w = self.m1_data.compute_sample_weights(per_sample_loss)
            task_loss = (sample_w * per_sample_loss).mean()

            self.m2_arch.last_local_metric = -raw_train_loss
            self.m4_optim.record_step_drop(raw_train_loss)
            self.m5_memory.record_local_metric(raw_train_loss)
            self.m6_compute.record_local_metric(raw_train_loss)

            if is_m2_plastic and step > warmup_steps:
                lam_eff = self.spec.lambda_cost * arch_lam_mult * min(1.0, (step - warmup_steps) / max(warmup_steps, 1))
                total_loss = task_loss / max(self.spec.null_loss, 1e-8) + lam_eff * compute_cost
            else:
                total_loss = task_loss

            self.optimizer.zero_grad(set_to_none=True)
            if self.arch_optimizer is not None:
                self.arch_optimizer.zero_grad(set_to_none=True)
            total_loss.backward()

            grad_norm = float(torch.nn.utils.clip_grad_norm_(self.backbone.parameters(), 2.0).item())
            if math.isfinite(grad_norm):
                self._grad_norm_hist.append(grad_norm)

            self.optimizer.step()
            # Lateral inhibition Gamma_{4->2}: only step structural optimizer when gradient flow is non-turbulent
            if self.arch_optimizer is not None and is_m2_plastic and step > warmup_steps and grad_norm < 1.6:
                self.arch_optimizer.step()

            if self.regime == "naive_dale":
                enforce_naive_dales_law(self.backbone.net)

            # Multi-timescale meta-updates on Meta-Val
            if step >= warmup_steps and self.cfg.mode != "fixed":
                due_modules = [
                    name
                    for name in MODULE_NAMES
                    if self.modules[name].active and (step % self.modules[name].update_every == 0)
                ]
                if due_modules:
                    v_idx = torch.randint(0, n_val, (min(128, n_val),))
                    xv, yv = x_val[v_idx], y_val[v_idx]
                    val_res = self.evaluate_split(xv, yv, rel_bins=rel_bins, local_mask=local_mask, max_batch=xv.shape[0])
                    self._val_loss_hist.append(val_res["loss"])
                    global_u = val_res["utility"]
                    for name in due_modules:
                        mod = self.modules[name]
                        credit_d = self._estimate_counterfactual_credit(name, xv, yv, global_u, rel_bins, local_mask)
                        mod.update_from_reward(
                            reward=global_u + 0.5 * credit_d,
                            action=mod.current_action,
                            lr=self.cfg.meta_lr,
                            entropy_temp=self.cfg.entropy_temp,
                        )
                        mod.sample_action(deterministic=(step > int(0.85 * self.cfg.steps)))

            # Stage-2 Myelination (compile_full at 70%) -> Disinhibits M4_optim!
            if self.cfg.compile_at_end and is_m2_plastic and step == compile_step:
                self.backbone.net.compile_full()
                self.arch_optimizer = None
                self.optimizer = build_v2_optimizer(
                    self.backbone, base_lr=self.cfg.base_lr * 0.75, arch_lr=self.cfg.arch_lr * 0.2
                )

        for mod in self.modules.values():
            mod.sample_action(deterministic=True)
        self.m5_memory.apply_to_model(self.backbone.net)

        final_test = self.evaluate_split(x_te, y_te, extra_metric_fn=extra_metric_fn, rel_bins=rel_bins, local_mask=local_mask)
        return {
            "regime": self.regime,
            "mask": mask_to_bitstring(self.cfg.participation_mask),
            "wall_time_sec": round(time.perf_counter() - t0, 3),
            "test": final_test,
        }


def run_h8_scale(d_model: int, seeds: List[int], steps: int, device: torch.device, smoke_test: bool = False) -> Dict[str, Any]:
    task = load_mqar_3split(
        n_train=256 if smoke_test else 2048,
        n_val=96 if smoke_test else 512,
        n_test=96 if smoke_test else 512,
        d_model=d_model,
        n_layers=3,
        n_heads=4,
        d_ff=d_model * 2,
        seed=42,
    )
    n_params = count_parameters(task.build_backbone(torch.device("cpu")))
    print(f"\n=== [MetaPhase 3.0 — H8] MQAR d={d_model} (params={n_params:,}, {len(seeds)} seeds, {steps} steps, {device}) ===", flush=True)

    regimes_out: Dict[str, Any] = {}
    for regime in ("mp2_coupled", "naive_dale", "mp3_ei_diff"):
        u_by_mask: Dict[str, float] = {}
        mask_details: Dict[str, Any] = {}
        for mask in H8_MASKS:
            bits = mask_to_bitstring(mask)
            mode = "fixed" if sum(mask) == 0 else "multi_timescale"
            runs = []
            for s in seeds:
                set_seed(s)
                backbone = task.build_backbone(device)
                cfg = RunConfig(mode=mode, participation_mask=mask, steps=steps, eval_every=max(steps // 4, 10), seed=s)
                coord = MetaPhase3EICoordinator(backbone, task.utility_spec, cfg, regime=regime, task_type=task.task_type, device=device)
                runs.append(coord.train_and_evaluate(task.x_tr, task.y_tr, task.x_val, task.y_val, task.x_te, task.y_te, task.extra_metric_fn))
            u_vals = [r["test"]["utility"] for r in runs]
            l_vals = [r["test"]["loss"] for r in runs]
            u_by_mask[bits] = float(np.mean(u_vals))
            mask_details[bits] = {"utility": summarize_seeds(u_vals), "loss": summarize_seeds(l_vals)}

        # Exact pairwise synergy I_24 = U(010100) - U(010000) - U(000100) + U(000000)
        i24 = u_by_mask["010100"] - u_by_mask["010000"] - u_by_mask["000100"] + u_by_mask["000000"]
        all6_u = u_by_mask["111111"]
        pair_u = u_by_mask["010100"]
        regimes_out[regime] = {
            "I_24": float(i24),
            "U_fixed": u_by_mask["000000"],
            "U_M2_M4_pair": pair_u,
            "U_all6": all6_u,
            "masks": mask_details,
        }
        print(
            f"  [d={d_model:3d}] {regime:12s} | Fixed={u_by_mask['000000']:.4f} | M2+M4={pair_u:.4f} | "
            f"All-6={all6_u:.4f} | I_24={i24:+.4f}",
            flush=True,
        )

    return {"d_model": d_model, "n_params": n_params, "regimes": regimes_out}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dims", type=str, default="64,128,256")
    parser.add_argument("--seeds", type=str, default="42,101,202")
    parser.add_argument("--steps", type=int, default=260)
    parser.add_argument("--out-dir", type=str, default="results_v3")
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    device = get_device()
    dims = [64] if args.smoke_test else [int(x.strip()) for x in args.dims.split(",") if x.strip()]
    seeds = [42] if args.smoke_test else [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    steps = 30 if args.smoke_test else args.steps

    t0 = time.perf_counter()
    scales = {}
    suffix = f"_{args.tag}" if args.tag else ""
    out_path = os.path.join(args.out_dir, f"h8_ei_gating{suffix}.json")

    for d in dims:
        scales[str(d)] = run_h8_scale(d, seeds, steps, device, smoke_test=args.smoke_test)
        save_json({"task": "mqar", "seeds": seeds, "steps": steps, "wall_sec": round(time.perf_counter() - t0, 2), "scales": scales}, out_path)
    print(f"\nSaved H8 results to {out_path} ({time.perf_counter() - t0:.1f}s).", flush=True)


if __name__ == "__main__":
    main()
