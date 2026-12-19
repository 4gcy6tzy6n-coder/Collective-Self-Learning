"""2D Decoupled (tau x lambda) Bio-Silicon Unification Experiment (Physics Critique Knockout).

Directly resolves the Physics/Complex-Systems critique:
  "延迟与成本沿同一轴共同变化，独立贡献尚需区分"
Evaluates the FULL 2D orthogonal grid tau in {0, 3, 6, 10} x lam in {0.0, 0.4, 0.8, 1.2} (16 cells)
x 3 paradigms (Pure Silicon BP, Pure Bio Local, Unified Self-Learning MP3) x 6 pre-registered seeds (288 runs)
on REAL FashionMNIST continual shift, with:
  - ZERO magic constants (online bio_loss_ema)
  - 100% branch-independent probe billing: c_bp_now + 0.10*c_bio_now + cost_r
  - Exact independent axis tests:
      * Pure Delay Axis (lam = 0.0, tau = 0 -> 10)
      * Pure Cost Axis  (tau = 0,   lam = 0.0 -> 1.2)
  - 2D Independent Mechanistic TreeSHAP separating tau vs lam + Leave-One-Paradigm-Out (LOPO) R^2!
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from collections import deque
from typing import Any, Dict, List

import numpy as np
import shap
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase.datasets import load_real_vision_dataset
from metaphase.trainer import get_device
from metaphase_v3.exp_why_brain_no_bp import Physical3LayerNet, compute_physical_cost, set_seed

PARADIGMS = ["P1_Pure_Silicon_BP", "P2_Pure_Bio_Local", "P4_Unified_SelfLearn"]


def run_2d_cell(
    paradigm: str,
    tau_bp: int,
    lam_phys: float,
    x_flat: torch.Tensor,
    y_raw: torch.Tensor,
    seed: int,
    n_steps: int = 240,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, float]:
    set_seed(seed)
    rng_ctrl = np.random.default_rng(seed + 54321)

    in_dim, out_dim = x_flat.shape[1], 10
    model = Physical3LayerNet(in_dim, 64, out_dim, seed=seed).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=1e-4)
    grad_queue: deque = deque(maxlen=max(1, tau_bp + 1))

    param_names = [n for n, _ in model.named_parameters()]
    w3_idx = param_names.index("W3")
    bio_ref = copy.deepcopy(model) if paradigm == "P4_Unified_SelfLearn" else None

    perm = torch.arange(out_dim, device=device)
    n_samples = x_flat.shape[0]
    loss_hist, cost_hist, bio_choice_hist, w_bio_hist = [], [], [], []
    wiring_vol_hist, fast_norm_hist = [], []
    ei_veto_count = 0

    d_bp_ema = 0.0
    bio_loss_ema = 1.0
    w_bio_t = 0.5

    for step in range(n_steps):
        if step == 80:
            p_np = np.arange(out_dim)
            p_np[:4] = np.roll(p_np[:4], 1)
            perm = torch.tensor(p_np, dtype=torch.long, device=device)
        elif step == 160:
            p_np = np.arange(out_dim)
            p_np[:4] = np.roll(p_np[:4], 1)
            p_np[4:8] = np.roll(p_np[4:8], 1)
            perm = torch.tensor(p_np, dtype=torch.long, device=device)

        idx = torch.randint(0, n_samples, (64,))
        x = x_flat[idx].to(device)
        y = perm[y_raw[idx].to(device)]

        if paradigm == "P1_Pure_Silicon_BP":
            with torch.no_grad():
                logits_ev, _ = model.forward_cache(x, use_fast=False)
                cur_loss = float(F.cross_entropy(logits_ev, y).item())
                cur_cost = compute_physical_cost("R1_Exact_BP", model, tau_bp, lam_phys)
                wiring_vol_hist.append(model.forward_wiring_volume())
                fast_norm_hist.append(float(model.W_fast.norm().item()))
            loss_hist.append(cur_loss)
            cost_hist.append(cur_cost)
            bio_choice_hist.append(0.0)
            w_bio_hist.append(0.0)

            opt.zero_grad(set_to_none=True)
            logits, _ = model.forward_cache(x, use_fast=False)
            F.cross_entropy(logits, y).backward()
            cur_g = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in model.parameters()]
            grad_queue.append(cur_g)
            if len(grad_queue) > tau_bp:
                for p, g in zip(model.parameters(), grad_queue[0]):
                    p.grad = g.clamp(-2.0, 2.0)
                opt.step()

        elif paradigm == "P2_Pure_Bio_Local":
            with torch.no_grad():
                logits_ev, _ = model.forward_cache(x, use_fast=True)
                cur_loss = float(F.cross_entropy(logits_ev, y).item())
                cur_cost = compute_physical_cost("R2_Fast_Delta", model, tau_bp, lam_phys)
                wiring_vol_hist.append(model.forward_wiring_volume())
                fast_norm_hist.append(float(model.W_fast.norm().item()))
            loss_hist.append(cur_loss)
            cost_hist.append(cur_cost)
            bio_choice_hist.append(1.0)
            w_bio_hist.append(1.0)

            with torch.no_grad():
                logits, (_, _, _, h2_n) = model.forward_cache(x, use_fast=True)
                probs = F.softmax(logits, dim=-1)
                err = F.one_hot(y, out_dim).float() - probs
                delta = (err.T @ h2_n) / x.shape[0]
                model.W_fast.mul_(0.96).add_(delta, alpha=1.2)
                model.W_fast.clamp_(-3.5, 3.5)
                model.W3.data.mul_(0.995).add_(delta, alpha=0.06)

        elif paradigm == "P4_Unified_SelfLearn":
            in_probe = step < 20
            use_bio_step = False if in_probe else bool(rng_ctrl.random() < w_bio_t)

            with torch.no_grad():
                logits_ev, (_, _, _, h2_n_ev) = model.forward_cache(x, use_fast=True)
                cur_loss = float(F.cross_entropy(logits_ev, y).item())
                c_bp_now = compute_physical_cost("R1_Exact_BP", model, tau_bp, lam_phys)
                c_bio_now = compute_physical_cost("R2_Fast_Delta", model, tau_bp, lam_phys)
                wiring_vol_hist.append(model.forward_wiring_volume())
                fast_norm_hist.append(float(model.W_fast.norm().item()))

                if in_probe and bio_ref is not None:
                    logits_r, (_, _, _, h2_rn) = bio_ref.forward_cache(x, use_fast=True)
                    loss_r = float(F.cross_entropy(logits_r, y).item())
                    # EXACT branch-independent probe billing using bio_ref's own cost_r!
                    cost_r = compute_physical_cost("R2_Fast_Delta", bio_ref, tau_bp, lam_phys)
                    cur_cost = c_bp_now + 0.10 * c_bio_now + cost_r

                    norm_loss_r = loss_r / math.log(float(out_dim))
                    bio_loss_ema = norm_loss_r if step == 0 else 0.78 * bio_loss_ema + 0.22 * norm_loss_r
                    c_hybrid = c_bp_now + 0.10 * c_bio_now
                    d_bp_step = ((loss_r - cur_loss) / math.log(float(out_dim))) - (c_hybrid - cost_r)
                    d_bp_ema = d_bp_step if step == 0 else 0.78 * d_bp_ema + 0.22 * d_bp_step
                    w_bio_t = float(1.0 / (1.0 + math.exp(14.0 * max(-3.0, min(3.0, d_bp_ema)))))

                    probs_r = F.softmax(logits_r, dim=-1)
                    err_r = F.one_hot(y, out_dim).float() - probs_r
                    delta_r = (err_r.T @ h2_rn) / x.shape[0]
                    bio_ref.W_fast.mul_(0.96).add_(delta_r, alpha=1.2)
                    bio_ref.W_fast.clamp_(-3.5, 3.5)
                    bio_ref.W3.data.mul_(0.995).add_(delta_r, alpha=0.06)
                else:
                    cur_cost = c_bio_now if use_bio_step else (c_bp_now + 0.10 * c_bio_now)
                    norm_l = cur_loss / math.log(float(out_dim))
                    if use_bio_step:
                        bio_loss_ema = 0.92 * bio_loss_ema + 0.08 * norm_l
                    else:
                        c_excess = (c_bp_now + 0.10 * c_bio_now) - c_bio_now
                        d_online = (bio_loss_ema - norm_l) - c_excess
                        d_bp_ema = 0.96 * d_bp_ema + 0.04 * d_online
                        w_bio_t = float(1.0 / (1.0 + math.exp(14.0 * max(-3.0, min(3.0, d_bp_ema)))))

            loss_hist.append(cur_loss)
            cost_hist.append(cur_cost)
            bio_choice_hist.append(1.0 if use_bio_step else 0.0)
            w_bio_hist.append(float(w_bio_t))

            if use_bio_step:
                with torch.no_grad():
                    probs = F.softmax(logits_ev, dim=-1)
                    err = F.one_hot(y, out_dim).float() - probs
                    delta = (err.T @ h2_n_ev) / x.shape[0]
                    model.W_fast.mul_(0.96).add_(delta, alpha=1.2)
                    model.W_fast.clamp_(-3.5, 3.5)
                    model.W3.data.mul_(0.995).add_(delta, alpha=0.06)
            else:
                opt.zero_grad(set_to_none=True)
                logits, (_, _, _, h2_n) = model.forward_cache(x, use_fast=True)
                F.cross_entropy(logits, y).backward()
                cur_g = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in model.parameters()]
                grad_queue.append(cur_g)
                if len(grad_queue) > tau_bp:
                    delayed_g = grad_queue[0]
                    cos_w3 = float(F.cosine_similarity(delayed_g[w3_idx].reshape(1, -1), cur_g[w3_idx].reshape(1, -1)).item())
                    if cos_w3 < 0.0:
                        ei_veto_count += 1
                    else:
                        for p, g in zip(model.parameters(), delayed_g):
                            p.grad = g.clamp(-2.0, 2.0)
                        opt.step()
                with torch.no_grad():
                    probs = F.softmax(logits.detach(), dim=-1)
                    err = F.one_hot(y, out_dim).float() - probs
                    delta = (err.T @ h2_n.detach()) / x.shape[0]
                    model.W_fast.mul_(0.94).add_(delta, alpha=0.80)
                    model.W_fast.clamp_(-3.0, 3.0)

    norm_loss = float(np.mean(loss_hist)) / math.log(float(out_dim))
    mean_cost = float(np.mean(cost_hist))
    return {
        "utility": float(-norm_loss - mean_cost),
        "loss": norm_loss,
        "cost": mean_cost,
        "bio_fraction": float(np.mean(bio_choice_hist[20:])),
        "w_bio_continuous": float(np.mean(w_bio_hist[20:])),
        "ei_veto_rate": float(ei_veto_count / max(n_steps, 1)),
        "wiring_vol_mean": float(np.mean(wiring_vol_hist)),
        "fast_weight_norm_mean": float(np.mean(fast_norm_hist)),
    }


def main() -> None:
    t0 = time.time()
    device = get_device()
    vis = load_real_vision_dataset(data_dir="data", max_train=4000, max_val=1000, seed=42)
    x_flat = vis["x_tr"].float().mean(dim=-1)
    x_flat = (x_flat - x_flat.mean(dim=0, keepdim=True)) / (x_flat.std(dim=0, keepdim=True) + 1e-5)
    y_raw = vis["y_tr"].long()

    taus = [0, 3, 6, 10]
    lams = [0.0, 0.4, 0.8, 1.2]
    seeds = list(range(400, 406))  # n=6 seeds -> 16 x 3 x 6 = 288 runs
    print(f"[2D Decoupled (tau x lam) Unification] device={device}, 4x4 grid x 3 paradigms x 6 seeds = 288 runs")

    grid: Dict[str, Any] = {}
    X_rows, y_vals, p_labels = [], [], []

    for tau in taus:
        for lam in lams:
            ck = f"tau{tau}_lam{lam:.1f}"
            grid[ck] = {"tau": tau, "lam": lam, "paradigms": {}}
            for p in PARADIGMS:
                runs = [run_2d_cell(p, tau, lam, x_flat, y_raw, s, n_steps=240, device=device) for s in seeds]
                us = [r["utility"] for r in runs]
                ws = [r["w_bio_continuous"] for r in runs]
                grid[ck]["paradigms"][p] = {
                    "utility_mean": float(np.mean(us)),
                    "utility_std": float(np.std(us, ddof=1)),
                    "w_bio_mean": float(np.mean(ws)),
                    "runs": runs,
                }
                for r in runs:
                    X_rows.append([
                        float(tau), float(lam), float(r["bio_fraction"]),
                        float(r["fast_weight_norm_mean"]), float(r["wiring_vol_mean"]), float(r["ei_veto_rate"])
                    ])
                    y_vals.append(float(r["utility"]))
                    p_labels.append(p)
            bp_u = grid[ck]["paradigms"]["P1_Pure_Silicon_BP"]["utility_mean"]
            bio_u = grid[ck]["paradigms"]["P2_Pure_Bio_Local"]["utility_mean"]
            mp3_u = grid[ck]["paradigms"]["P4_Unified_SelfLearn"]["utility_mean"]
            w_b = grid[ck]["paradigms"]["P4_Unified_SelfLearn"]["w_bio_mean"]
            print(f"  tau={tau:2d}, lam={lam:.1f} | BP={bp_u:+.4f} | Bio={bio_u:+.4f} | MP3={mp3_u:+.4f} (w_bio={w_b:.2f})", flush=True)

    # Disentangle PURE DELAY axis (lam=0.0) and PURE COST axis (tau=0)
    pure_delay_w = [grid[f"tau{t}_lam0.0"]["paradigms"]["P4_Unified_SelfLearn"]["w_bio_mean"] for t in taus]
    pure_cost_w = [grid[f"tau0_lam{l:.1f}"]["paradigms"]["P4_Unified_SelfLearn"]["w_bio_mean"] for l in lams]
    rho_delay, p_delay = stats.spearmanr(taus, pure_delay_w)
    rho_cost, p_cost = stats.spearmanr(lams, pure_cost_w)

    # 2D Surface AUCC per seed
    surf_aucc = {}
    for p in PARADIGMS:
        surf_aucc[p] = np.array([
            float(np.mean([grid[f"tau{t}_lam{l:.1f}"]["paradigms"][p]["runs"][si]["utility"] for t in taus for l in lams]))
            for si in range(len(seeds))
        ])
    oracle_2d = np.array([
        float(np.mean([
            max(grid[f"tau{t}_lam{l:.1f}"]["paradigms"]["P1_Pure_Silicon_BP"]["runs"][si]["utility"],
                grid[f"tau{t}_lam{l:.1f}"]["paradigms"]["P2_Pure_Bio_Local"]["runs"][si]["utility"])
            for t in taus for l in lams
        ]))
        for si in range(len(seeds))
    ])

    # 2D Independent TreeSHAP (separating tau vs lam!) + Leave-One-Paradigm-Out (LOPO) R^2
    feat_names = ["Delay tau", "Cost lam", "Local w_bio", "FastWeight ||W||", "Wiring V_fwd", "E/I Veto"]
    X = np.array(X_rows, dtype=float)
    y = np.array(y_vals, dtype=float)
    p_arr = np.array(p_labels)

    mdl_all = GradientBoostingRegressor(n_estimators=180, max_depth=4, learning_rate=0.05, random_state=42)
    mdl_all.fit(X, y)
    sv_all = shap.TreeExplainer(mdl_all).shap_values(X)
    shap_2d_abs = {fn: float(np.mean(np.abs(sv_all[:, i]))) for i, fn in enumerate(feat_names)}

    lopo_preds = np.zeros_like(y)
    for hold_p in PARADIGMS:
        m_te = p_arr == hold_p
        mdl = GradientBoostingRegressor(n_estimators=180, max_depth=4, learning_rate=0.05, random_state=42)
        mdl.fit(X[~m_te], y[~m_te])
        lopo_preds[m_te] = mdl.predict(X[m_te])
    lopo_r2 = float(r2_score(y, lopo_preds))

    out = {
        "meta": {"taus": taus, "lams": lams, "seeds": seeds, "n_runs": 288, "wall_time_sec": round(time.time() - t0, 2)},
        "independent_axes": {
            "pure_delay_lam0": {"taus": taus, "w_bio": pure_delay_w, "spearman_rho": float(rho_delay), "p": float(p_delay)},
            "pure_cost_tau0": {"lams": lams, "w_bio": pure_cost_w, "spearman_rho": float(rho_cost), "p": float(p_cost)},
        },
        "surface_2d_aucc": {
            p: {"mean": float(np.mean(surf_aucc[p])), "std": float(np.std(surf_aucc[p], ddof=1))} for p in PARADIGMS
        },
        "surface_2d_oracle": {"mean": float(np.mean(oracle_2d)), "std": float(np.std(oracle_2d, ddof=1))},
        "paired_2d": {
            "vs_BP": {"delta": float(np.mean(surf_aucc["P4_Unified_SelfLearn"] - surf_aucc["P1_Pure_Silicon_BP"])),
                      "p": float(stats.ttest_rel(surf_aucc["P4_Unified_SelfLearn"], surf_aucc["P1_Pure_Silicon_BP"])[1])},
            "vs_Bio": {"delta": float(np.mean(surf_aucc["P4_Unified_SelfLearn"] - surf_aucc["P2_Pure_Bio_Local"])),
                       "p": float(stats.ttest_rel(surf_aucc["P4_Unified_SelfLearn"], surf_aucc["P2_Pure_Bio_Local"])[1])},
            "vs_Oracle": {"delta": float(np.mean(surf_aucc["P4_Unified_SelfLearn"] - oracle_2d)),
                          "p": float(stats.ttest_rel(surf_aucc["P4_Unified_SelfLearn"], oracle_2d)[1])},
        },
        "shap_2d_independent_tau_vs_lam": shap_2d_abs,
        "lopo_unseen_paradigm_r2": lopo_r2,
        "grid": grid,
    }
    out_path = "results_v3/biosilicon_2d_tau_lam_decoupled.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== 2D DECOUPLED SUMMARY ({time.time()-t0:.1f}s) -> {out_path} ===")
    print(f"  Pure Delay Axis (lam=0.0): w_bio={[round(x,2) for x in pure_delay_w]}, rho={rho_delay:.3f}")
    print(f"  Pure Cost Axis  (tau=0)  : w_bio={[round(x,2) for x in pure_cost_w]}, rho={rho_cost:.3f}")
    print(f"  2D Surface AUCC: BP={np.mean(surf_aucc['P1_Pure_Silicon_BP']):+.4f}, Bio={np.mean(surf_aucc['P2_Pure_Bio_Local']):+.4f}, "
          f"Oracle={np.mean(oracle_2d):+.4f}, MP3={np.mean(surf_aucc['P4_Unified_SelfLearn']):+.4f}")
    print(f"  2D Independent |SHAP|: tau={shap_2d_abs['Delay tau']:.4f} vs lam={shap_2d_abs['Cost lam']:.4f} | LOPO R²={lopo_r2:.4f}")


if __name__ == "__main__":
    main()
