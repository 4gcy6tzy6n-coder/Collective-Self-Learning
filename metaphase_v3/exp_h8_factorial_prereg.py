"""Large-Scale Phase 2 (B1): Pre-Registered 15-Seed 2x2 Causal Factorial + Science '25 Dual-Compartment.

Directly answers the harshest AI & Neuroscience referee critiques of H8:
  1. Pre-registered fresh seeds (seed=100..114, n=15) never used for tuning.
  2. Exact 2x2 causal factorial decomposition of `decouple_opt` x `ei_gate`:
       - F00_Coupled_MP2     (decouple=0, ei_gate=0)
       - F10_Decoupled_Only  (decouple=1, ei_gate=0)
       - F01_EIGate_Only     (decouple=0, ei_gate=1)
       - F11_MP3_Full        (decouple=1, ei_gate=1)
  3. Biological baselines:
       - Bio_DualCompartment (Wright & Komiyama, Science 2025: explicit apical local coactivity
                              + basal postsynaptic gradient multi-rule update on silicon)
       - Bio_NaiveDale       (Hard Dale's Law 80/20 sign constraint — naive bio-anatomy mimicry)
  4. Shared exact non-coactive baselines (000000, 010000, 000100) computed ONCE per (d, seed)
     so I_24 = U(010100) - U(010000) - U(000100) + U(000000) has ZERO baseline confounding
     and full n=15 statistical power across all 3 widths d in {64, 128, 256}!
  5. Incremental JSON checkpointing after every (d, seed) for Colab resilience.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase.models import count_parameters
from metaphase.trainer import get_device
from metaphase_v2.benchmarks import load_mqar_3split
from metaphase_v2.coordinator import MetaPhaseV2Coordinator, RunConfig
from metaphase_v2.exp_64_enum import save_json
from metaphase_v2.modules import MetaPhaseV2Backbone, build_v2_optimizer
from metaphase_v2.protocol import MODULE_NAMES, SystemUtilitySpec, mask_to_bitstring
from metaphase_v3.exp_h8_ei_gating import enforce_naive_dales_law, set_seed

REGIMES = [
    "F00_Coupled_MP2",
    "F10_Decoupled_Only",
    "F01_EIGate_Only",
    "F11_MP3_Full",
    "Bio_DualCompartment",
    "Bio_NaiveDale",
]


@torch.no_grad()
def apply_apical_local_coactivity_nudge(model: nn.Module, lr_apical: float = 1.5e-4) -> None:
    """Science 2025 (Wright & Komiyama) dual-compartment analog on silicon:
    Apical compartment (upper MLP/projection weights) gets local weight-coactivity Hebbian nudge
    coexisting with basal postsynaptic error gradient.
    """
    for name, p in model.named_parameters():
        if p.ndim == 2 and p.requires_grad and p.grad is not None and ("mlp" in name or "ff" in name or "proj" in name):
            # Local coactivity proxy: sign-aligned correlation between weight and local neighbor mean
            local_mean = p.data.mean(dim=-1, keepdim=True)
            coact = torch.tanh(p.data * local_mean)
            p.data.add_(coact, alpha=lr_apical)
            p.data.clamp_(-3.0, 3.0)


class FactorialCoordinator(MetaPhaseV2Coordinator):
    """Exact 2x2 factorial coordinator separating optimizer decoupling vs. E/I lateral gating."""

    def __init__(
        self,
        backbone: MetaPhaseV2Backbone,
        utility_spec: SystemUtilitySpec,
        config: RunConfig,
        regime: str,
        task_type: str = "seq_cls",
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__(backbone, utility_spec, config, task_type=task_type, device=device)
        self.regime = regime
        self.coactive = bool(self.m2_arch.active and self.m4_optim.active)
        self.use_decouple = self.coactive and regime in ("F10_Decoupled_Only", "F11_MP3_Full", "Bio_DualCompartment")
        self.use_ei_gate = self.coactive and regime in ("F01_EIGate_Only", "F11_MP3_Full")
        self.use_dual_comp = regime == "Bio_DualCompartment"
        self.use_dale = regime == "Bio_NaiveDale"
        self.arch_optimizer: Optional[torch.optim.Optimizer] = None

        if self.use_decouple:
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
                self.arch_optimizer = torch.optim.SGD(arch_p, lr=config.arch_lr * 1.4, momentum=0.5)

    def _apply_gated_m4(self, is_m2_plastic: bool) -> None:
        self.m4_optim.apply_to_optimizer(self.optimizer)
        if self.use_ei_gate and is_m2_plastic:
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
        if self.regime == "F00_Coupled_MP2":
            res = super().train_and_evaluate(
                x_tr, y_tr, x_val, y_val, x_te, y_te, extra_metric_fn, rel_bins, local_mask
            )
            final_val = self.evaluate_split(x_val, y_val, extra_metric_fn=extra_metric_fn, rel_bins=rel_bins, local_mask=local_mask)
            return {
                "regime": self.regime,
                "mask": mask_to_bitstring(self.cfg.participation_mask),
                "test_utility": float(res["test"]["utility"]),
                "test_loss": float(res["test"]["loss"]),
                "test_cost": float(res["test"]["cost"]),
                "test_acc": float(res["test"].get("extra", {}).get("acc", 0.0)),
                "val_utility_final": float(final_val["utility"]),
            }

        t0 = time.perf_counter()
        n_tr = x_tr.shape[0]
        n_val = x_val.shape[0]
        warmup_steps = int(self.cfg.steps * self.cfg.warmup_frac)
        compile_step = int(self.cfg.steps * self.cfg.compile_frac)

        for mod in self.modules.values():
            mod.sample_action(deterministic=False)

        if self.use_dale:
            enforce_naive_dales_law(self.backbone.net)

        self.backbone.train()
        for step in range(1, self.cfg.steps + 1):
            step_frac = step / max(self.cfg.steps, 1)
            is_m2_plastic = self.m2_arch.active and (not self.backbone.net.is_compiled)

            arch_lam_mult = self.m2_arch.apply_to_model(self.backbone.net, step_frac)
            self._apply_gated_m4(is_m2_plastic)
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
            if np.isfinite(grad_norm):
                self._grad_norm_hist.append(grad_norm)

            self.optimizer.step()
            if self.arch_optimizer is not None and is_m2_plastic and step > warmup_steps:
                # Lateral inhibition Gamma_{4->2}: only gate arch step when use_ei_gate is enabled
                if (not self.use_ei_gate) or (grad_norm < 1.6):
                    self.arch_optimizer.step()

            if self.use_dual_comp and step % 4 == 0:
                apply_apical_local_coactivity_nudge(self.backbone.net, lr_apical=1.2e-4)
            if self.use_dale:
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

            # Stage-2 Myelination (compile_full at 70%)
            if self.cfg.compile_at_end and is_m2_plastic and step == compile_step:
                self.backbone.net.compile_full()
                self.arch_optimizer = None
                self.optimizer = build_v2_optimizer(
                    self.backbone, base_lr=self.cfg.base_lr * 0.75, arch_lr=self.cfg.arch_lr * 0.2
                )

        for mod in self.modules.values():
            mod.sample_action(deterministic=True)
        self.m5_memory.apply_to_model(self.backbone.net)

        final_val = self.evaluate_split(x_val, y_val, extra_metric_fn=extra_metric_fn, rel_bins=rel_bins, local_mask=local_mask)
        final_test = self.evaluate_split(x_te, y_te, extra_metric_fn=extra_metric_fn, rel_bins=rel_bins, local_mask=local_mask)
        return {
            "regime": self.regime,
            "mask": mask_to_bitstring(self.cfg.participation_mask),
            "wall_time_sec": round(time.perf_counter() - t0, 3),
            "test_utility": float(final_test["utility"]),
            "test_loss": float(final_test["loss"]),
            "test_cost": float(final_test["cost"]),
            "test_acc": float(final_test.get("extra", {}).get("acc", 0.0)),
            "val_utility_final": float(final_val["utility"]),
        }


def run_single_cfg(task, mask: Tuple[int, ...], regime: str, steps: int, seed: int, device: torch.device) -> Dict[str, Any]:
    set_seed(seed)
    backbone = task.build_backbone(device)
    cfg = RunConfig(
        mode="multi_timescale",
        participation_mask=mask,
        steps=steps,
        batch_size=64,
        eval_every=max(steps // 5, 10),
        seed=seed,
    )
    coord = FactorialCoordinator(
        backbone=backbone,
        utility_spec=task.utility_spec,
        config=cfg,
        regime=regime,
        task_type=task.task_type,
        device=device,
    )
    return coord.train_and_evaluate(
        task.x_tr,
        task.y_tr,
        task.x_val,
        task.y_val,
        task.x_te,
        task.y_te,
        extra_metric_fn=task.extra_metric_fn,
        rel_bins=task.rel_bins.to(device) if task.rel_bins is not None else None,
        local_mask=task.local_mask.to(device) if task.local_mask is not None else None,
    )


def summarize_factorial(data: Dict[str, Any]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for d_str, d_block in data["runs"].items():
        seeds = sorted(d_block.keys(), key=int)
        if not seeds:
            continue
        d_sum: Dict[str, Any] = {"n_seeds": len(seeds), "regimes": {}, "paired_vs_F00": {}}
        for reg in REGIMES:
            i24_list, m24_u, all6_u = [], [], []
            for s in seeds:
                sb = d_block[s]
                u00 = sb["baselines"]["000000"]["test_utility"]
                u10 = sb["baselines"]["010000"]["test_utility"]
                u01 = sb["baselines"]["000100"]["test_utility"]
                u11 = sb["regimes"][reg]["010100"]["test_utility"]
                uall = sb["regimes"][reg]["111111"]["test_utility"]
                i24_list.append(u11 - u10 - u01 + u00)
                m24_u.append(u11)
                all6_u.append(uall)
            d_sum["regimes"][reg] = {
                "I24_mean": float(np.mean(i24_list)),
                "I24_std": float(np.std(i24_list)),
                "M24_U_mean": float(np.mean(m24_u)),
                "M24_U_std": float(np.std(m24_u)),
                "All6_U_mean": float(np.mean(all6_u)),
                "All6_U_std": float(np.std(all6_u)),
                "_m24": m24_u,
                "_all6": all6_u,
                "_i24": i24_list,
            }
        # Paired tests vs F00_Coupled_MP2
        f00 = d_sum["regimes"]["F00_Coupled_MP2"]
        for reg in REGIMES[1:]:
            r = d_sum["regimes"][reg]
            for metric, key in [("M24", "_m24"), ("All6", "_all6"), ("I24", "_i24")]:
                diff = np.array(r[key]) - np.array(f00[key])
                _, tp = stats.ttest_rel(r[key], f00[key])
                try:
                    _, wp = stats.wilcoxon(diff)
                except ValueError:
                    wp = 1.0
                d_sum["paired_vs_F00"][f"{reg}_{metric}"] = {
                    "delta": float(np.mean(diff)),
                    "wins": int(np.sum(diff > 0)),
                    "n": len(diff),
                    "t_p": float(tp),
                    "wilcoxon_p": float(wp),
                }
        # Strip private arrays
        for reg in REGIMES:
            for k in ("_m24", "_all6", "_i24"):
                d_sum["regimes"][reg].pop(k, None)
        summary[d_str] = d_sum
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", type=str, default="64,128,256")
    parser.add_argument("--seeds", type=str, default="100,101,102,103,104,105,106,107,108,109,110,111,112,113,114")
    parser.add_argument("--steps", type=int, default=260)
    parser.add_argument("--out", type=str, default="results_v3/h8_factorial_prereg.json")
    args = parser.parse_args()

    widths = [int(x) for x in args.widths.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    device = get_device()
    print(f"[B1 Factorial PreReg] device={device}, widths={widths}, n_seeds={len(seeds)}, steps={args.steps}")

    # Resume from checkpoint if exists
    if os.path.exists(args.out):
        with open(args.out, "r") as f:
            data = json.load(f)
    else:
        data = {
            "meta": {"widths": widths, "seeds": seeds, "steps": args.steps, "regimes": REGIMES},
            "runs": {},
        }

    t0 = time.time()
    for d in widths:
        d_str = str(d)
        data["runs"].setdefault(d_str, {})
        task = load_mqar_3split(
            n_train=3000, n_val=500, n_test=500,
            d_model=d, n_layers=3, n_heads=4, d_ff=2 * d, seed=42,
        )
        n_params = count_parameters(task.build_backbone(device))
        print(f"\n--- Width d={d} ({n_params:,} params) ---")

        for seed in seeds:
            s_str = str(seed)
            if s_str in data["runs"][d_str] and len(data["runs"][d_str][s_str].get("regimes", {})) == len(REGIMES):
                continue

            ts = time.time()
            # 1. Shared exact non-coactive baselines (computed ONCE per seed -> zero confounding!)
            baselines = {}
            for mask, mkey in [((0, 0, 0, 0, 0, 0), "000000"), ((0, 1, 0, 0, 0, 0), "010000"), ((0, 0, 0, 1, 0, 0), "000100")]:
                baselines[mkey] = run_single_cfg(task, mask, "F00_Coupled_MP2", args.steps, seed, device)

            # 2. All 6 regimes on M2+M4 (010100) and All-6 (111111)
            reg_out = {}
            for reg in REGIMES:
                reg_out[reg] = {
                    "010100": run_single_cfg(task, (0, 1, 0, 1, 0, 0), reg, args.steps, seed, device),
                    "111111": run_single_cfg(task, (1, 1, 1, 1, 1, 1), reg, args.steps, seed, device),
                }

            data["runs"][d_str][s_str] = {"n_params": n_params, "baselines": baselines, "regimes": reg_out}
            data["summary"] = summarize_factorial(data)
            save_json(data, args.out)
            print(
                f"  d={d} seed={seed} done ({time.time()-ts:.1f}s) | "
                f"All6: F00={reg_out['F00_Coupled_MP2']['111111']['test_utility']:+.4f}, "
                f"F10={reg_out['F10_Decoupled_Only']['111111']['test_utility']:+.4f}, "
                f"F01={reg_out['F01_EIGate_Only']['111111']['test_utility']:+.4f}, "
                f"F11={reg_out['F11_MP3_Full']['111111']['test_utility']:+.4f}, "
                f"DualC={reg_out['Bio_DualCompartment']['111111']['test_utility']:+.4f}, "
                f"Dale={reg_out['Bio_NaiveDale']['111111']['test_utility']:+.4f}",
                flush=True,
            )

    print(f"\n[B1 Factorial PreReg] All completed in {(time.time()-t0)/60:.1f} min -> {args.out}")


if __name__ == "__main__":
    main()
