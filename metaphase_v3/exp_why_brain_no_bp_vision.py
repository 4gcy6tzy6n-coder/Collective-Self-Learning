"""Real Vision (FashionMNIST Continual Class-Shift) Validation of Pillar 3: Why the Brain Does Not Use Backprop.

ZERO hardcoded anti-BP penalty! Evaluates 6 learning rules (Exact BP, Feedback Alignment, Fast-Delta,
Three-Factor, Zero-Order, Brain-Silicon Hybrid) on REAL FashionMNIST images under abrupt class-permutation
regime shifts across 3 physical regimes (n=10 pre-registered seeds):
  1. Silicon Corner       (tau_bp = 0, lam_phys = 0.0)
  2. Pure Conduction Lag  (tau_bp = 8, lam_phys = 0.0 — ZERO wiring/energy cost!)
  3. Biological Corner    (tau_bp = 4, lam_phys = 1.0 — axonal lag + 2x symmetric wiring + tape energy)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import deque
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase.datasets import load_real_vision_dataset
from metaphase.trainer import get_device
from metaphase_v3.exp_why_brain_no_bp import (
    RULES,
    Physical3LayerNet,
    compute_physical_cost,
    set_seed,
)


def run_fashion_continual(
    rule: str,
    tau_bp: int,
    lambda_phys: float,
    x_flat: torch.Tensor,
    y_raw: torch.Tensor,
    seed: int,
    n_steps: int = 240,
    drift_every: int = 60,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    set_seed(seed)
    in_dim = x_flat.shape[1]
    out_dim = 10
    model = Physical3LayerNet(in_dim, 64, out_dim, seed=seed).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.08, momentum=0.5)
    grad_queue: deque = deque(maxlen=max(1, tau_bp + 1))

    rng = np.random.default_rng(seed + 900)
    perm = torch.arange(out_dim, device=device)
    n_samples = x_flat.shape[0]
    acc_hist, loss_hist, cost_hist = [], [], []
    reward_ema = 0.1

    for step in range(n_steps):
        if step > 0 and step % drift_every == 0:
            # Abrupt continual label-mapping shift on real FashionMNIST!
            perm = torch.tensor(rng.permutation(out_dim), dtype=torch.long, device=device)

        idx = torch.randint(0, n_samples, (48,))
        x = x_flat[idx].to(device)
        y = perm[y_raw[idx].to(device)]

        eff_rule = rule
        if rule == "R6_BrainSilicon_Hybrid":
            eff_rule = "R1_Exact_BP" if (tau_bp == 0 and lambda_phys < 0.25) else "R2_Fast_Delta"
        use_fast = (eff_rule == "R2_Fast_Delta") or (rule == "R6_BrainSilicon_Hybrid")

        with torch.no_grad():
            logits_ev, _ = model.forward_cache(x, use_fast=use_fast)
            acc = float((logits_ev.argmax(dim=-1) == y).float().mean().item())
            ce = float(F.cross_entropy(logits_ev, y).item())
            pc = compute_physical_cost(rule, model, tau_bp, lambda_phys)
            acc_hist.append(acc)
            loss_hist.append(ce)
            cost_hist.append(pc)

        if eff_rule == "R1_Exact_BP":
            opt.zero_grad(set_to_none=True)
            logits, _ = model.forward_cache(x, use_fast=use_fast)
            loss = F.cross_entropy(logits, y)
            if lambda_phys > 0.0:
                loss = loss + 0.12 * lambda_phys * (
                    (model.d1 * model.W1.abs()).mean()
                    + (model.d2 * model.W2.abs()).mean()
                    + (model.d3 * model.W3.abs()).mean()
                )
            loss.backward()
            cur_g = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in model.parameters()]
            grad_queue.append(cur_g)
            if len(grad_queue) > tau_bp:
                for p, g in zip(model.parameters(), grad_queue[0]):
                    p.grad = g.clamp(-2.0, 2.0)
                opt.step()

        elif eff_rule == "R4_Feedback_Align":
            with torch.no_grad():
                logits, (xc, h1, h2, h2_n) = model.forward_cache(x, use_fast=False)
                probs = F.softmax(logits, dim=-1)
                e3 = probs - F.one_hot(y, out_dim).float()
                dW3 = (e3.T @ h2_n) / x.shape[0]
                db3 = e3.mean(dim=0)
                e2 = (e3 @ model.B3.T) * (1.0 - h2 * h2)
                dW2 = (e2.T @ h1) / x.shape[0]
                db2 = e2.mean(dim=0)
                e1 = (e2 @ model.B2.T) * (1.0 - h1 * h1)
                dW1 = (e1.T @ xc) / x.shape[0]
                db1 = e1.mean(dim=0)
                grad_queue.append([dW1, db1, dW2, db2, dW3, db3])
                if len(grad_queue) > tau_bp:
                    for p, g in zip(model.parameters(), grad_queue[0]):
                        p.data.add_(g.clamp(-2.0, 2.0), alpha=-0.08)

        elif eff_rule == "R2_Fast_Delta":
            with torch.no_grad():
                logits, (_, _, _, h2_n) = model.forward_cache(x, use_fast=True)
                probs = F.softmax(logits, dim=-1)
                err = F.one_hot(y, out_dim).float() - probs
                delta = (err.T @ h2_n) / x.shape[0]
                model.W_fast.mul_(0.96).add_(delta, alpha=1.4)
                model.W_fast.clamp_(-3.5, 3.5)
                model.W3.data.mul_(0.995).add_(delta, alpha=0.08)

        elif eff_rule == "R3_Three_Factor":
            with torch.no_grad():
                logits, (_, _, _, h2_n) = model.forward_cache(x, use_fast=False)
                probs = F.softmax(logits, dim=-1)
                sampled = torch.distributions.Categorical(probs=probs).sample()
                rew = (sampled == y).float()
                adv = rew - reward_ema
                reward_ema = 0.9 * reward_ema + 0.1 * float(rew.mean().item())
                e3_b = ((F.one_hot(sampled, out_dim).float() - probs) * adv.unsqueeze(-1)).T @ h2_n / x.shape[0]
                model.E3.mul_(0.55).add_(e3_b, alpha=0.45)
                model.W3.data.add_(model.E3, alpha=0.35)
                model.W3.data.clamp_(-3.0, 3.0)

        elif eff_rule == "R5_Zero_Order":
            with torch.no_grad():
                mu = 0.04
                eps = torch.randn_like(model.W3)
                model.W3.data.add_(eps, alpha=mu)
                lp = F.cross_entropy(model.forward_cache(x, use_fast=False)[0], y).item()
                model.W3.data.add_(eps, alpha=-2.0 * mu)
                lm = F.cross_entropy(model.forward_cache(x, use_fast=False)[0], y).item()
                model.W3.data.add_(eps, alpha=mu)
                ge = (lp - lm) / (2.0 * mu)
                model.W3.data.add_(eps, alpha=-0.02 * max(-5.0, min(5.0, ge)))

    norm_loss = float(np.mean(loss_hist)) / math.log(float(out_dim))
    mean_cost = float(np.mean(cost_hist))
    return {"acc": float(np.mean(acc_hist)), "utility": float(-norm_loss - mean_cost)}


def main() -> None:
    t0 = time.time()
    device = get_device()
    vis = load_real_vision_dataset(data_dir="data", max_train=4000, max_val=1000, seed=42)
    # Flatten 7x7 patches [N, 49, 16] -> pooled 49-dim or downsampled 64-dim real image vector
    x_raw = vis["x_tr"].float()
    # Global average over patch dim -> [N, 49] real spatial patch intensity vector (clean & fast!)
    x_flat = x_raw.mean(dim=-1)
    x_flat = (x_flat - x_flat.mean(dim=0, keepdim=True)) / (x_flat.std(dim=0, keepdim=True) + 1e-5)
    y_raw = vis["y_tr"].long()

    seeds = list(range(100, 110))  # 10 pre-registered seeds
    regimes = [
        ("silicon_tau0_lam0", 0, 0.0),
        ("pure_delay_tau8_lam0", 8, 0.0),
        ("bio_tau4_lam1", 4, 1.0),
    ]
    out: Dict[str, Any] = {"meta": {"dataset": "FashionMNIST_ContinualShift", "n_seeds": len(seeds), "hardcoded_bp_penalty": 0.0}, "results": {}, "stats": {}}

    print(f"[Real FashionMNIST Why-Brain-No-BP] device={device}, n_seeds={len(seeds)}")
    for rname, tau, lam in regimes:
        out["results"][rname] = {}
        print(f"\n--- Regime: {rname} (tau_bp={tau}, lam_phys={lam}) ---")
        for r in RULES:
            runs = [run_fashion_continual(r, tau, lam, x_flat, y_raw, s, device=device) for s in seeds]
            us = [x["utility"] for x in runs]
            accs = [x["acc"] for x in runs]
            out["results"][rname][r] = {"u_mean": float(np.mean(us)), "u_std": float(np.std(us)), "acc_mean": float(np.mean(accs)), "per_seed_u": us}
            print(f"  {r:24s} | U={np.mean(us):+.4f} +/- {np.std(us):.4f} | Acc={np.mean(accs)*100:5.1f}%", flush=True)

    # Paired stats
    s0 = out["results"]["silicon_tau0_lam0"]
    sd = out["results"]["pure_delay_tau8_lam0"]
    sb = out["results"]["bio_tau4_lam1"]
    out["stats"] = {
        "silicon_BP_vs_FastDelta": {"delta": float(s0["R1_Exact_BP"]["u_mean"] - s0["R2_Fast_Delta"]["u_mean"]), "t_p": float(stats.ttest_rel(s0["R1_Exact_BP"]["per_seed_u"], s0["R2_Fast_Delta"]["per_seed_u"]).pvalue)},
        "pure_delay_FastDelta_vs_BP": {"delta": float(sd["R2_Fast_Delta"]["u_mean"] - sd["R1_Exact_BP"]["u_mean"]), "t_p": float(stats.ttest_rel(sd["R2_Fast_Delta"]["per_seed_u"], sd["R1_Exact_BP"]["per_seed_u"]).pvalue)},
        "bio_FastDelta_vs_BP": {"delta": float(sb["R2_Fast_Delta"]["u_mean"] - sb["R1_Exact_BP"]["u_mean"]), "t_p": float(stats.ttest_rel(sb["R2_Fast_Delta"]["per_seed_u"], sb["R1_Exact_BP"]["per_seed_u"]).pvalue)},
        "bio_FastDelta_vs_FA": {"delta": float(sb["R2_Fast_Delta"]["u_mean"] - sb["R4_Feedback_Align"]["u_mean"]), "t_p": float(stats.ttest_rel(sb["R2_Fast_Delta"]["per_seed_u"], sb["R4_Feedback_Align"]["per_seed_u"]).pvalue)},
        "bio_3F_vs_BP": {"delta": float(sb["R3_Three_Factor"]["u_mean"] - sb["R1_Exact_BP"]["u_mean"]), "t_p": float(stats.ttest_rel(sb["R3_Three_Factor"]["per_seed_u"], sb["R1_Exact_BP"]["per_seed_u"]).pvalue)},
    }

    os.makedirs("results_v3", exist_ok=True)
    with open("results_v3/why_brain_no_bp_fashionmnist.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[Real FashionMNIST Why-Brain-No-BP] Done in {time.time()-t0:.1f}s")
    print(json.dumps(out["stats"], indent=2))


if __name__ == "__main__":
    main()
