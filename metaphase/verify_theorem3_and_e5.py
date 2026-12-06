"""R2-1 Verification Script: Theorem 3 Autograd Consistency, SGD vs Adam Trapping, and E5 Energy Audit."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase.operators import UniversalOperatorBank
from metaphase.science_p0_suite import (
    OPS4,
    block_perm_stats,
    eval_loss_rho,
    generate_sequence_hybrid_v2,
    make_model,
    set_seed,
)
from metaphase.trainer import adiabatic_schedule


def verify_eq_s8_autograd() -> Dict[str, Any]:
    """Verify Eq. (S8) exact analytical derivatives match PyTorch autograd."""
    torch.manual_seed(7)
    bank = UniversalOperatorBank(d_model=32, n_heads=4, causal=True, n_bins=0, chunk_size=16)
    bank.set_temperature(1.0)
    x = torch.randn(4, 16, 32)
    target = torch.randn(4, 16, 32)
    costs = torch.tensor([0.12, 0.22, 0.35, 0.85, 0.01], dtype=torch.float32)

    theta_errors: List[float] = []
    weight_errors: List[float] = []

    for lam, init_logits in [
        (0.0, [0.15, 0.15, 0.15, 0.15, -0.60]),
        (0.6, [0.80, 0.20, -0.10, -0.50, -1.20]),
        (1.6, [-0.30, 1.10, 0.40, -1.40, 0.20]),
    ]:
        with torch.no_grad():
            bank.logits.copy_(torch.tensor(init_logits, dtype=torch.float32))
        bank.zero_grad()

        probs = bank.get_probs()
        f_outs = [bank.ops[name](x) for name in bank.OP_NAMES]
        y = sum(probs[j] * f_outs[j] for j in range(len(bank.OP_NAMES)))
        y.retain_grad()

        loss = 0.5 * ((y - target) ** 2).mean()
        J = loss + lam * (probs * costs).sum()
        J.backward()

        grad_y = y.grad.detach()
        probs_det = probs.detach()
        y_det = y.detach()
        c_bar = float((probs_det * costs).sum().item())

        # Analytical dJ/dtheta_k = p_k * (<grad_y, f_k - y> + lam * (C_k - c_bar))
        ana_theta_grad = []
        for k in range(len(bank.OP_NAMES)):
            fk_det = f_outs[k].detach()
            inner = float((grad_y * (fk_det - y_det)).sum().item())
            gk = float(probs_det[k].item()) * (inner + lam * (float(costs[k].item()) - c_bar))
            ana_theta_grad.append(gk)
        ana_theta_t = torch.tensor(ana_theta_grad, dtype=torch.float32)
        theta_err = float((bank.logits.grad.detach() - ana_theta_t).abs().max().item())
        theta_errors.append(theta_err)

        saved_actual_grads = {
            op_name: [p.grad.detach().clone() for p in bank.ops[op_name].parameters() if p.grad is not None]
            for op_name in ("local_kernel", "ssm_linear", "fast_weight_ttt", "global_attn")
        }

        # Analytical dJ/dw_k = p_k * d/dw_k <grad_y, f_k>
        for op_name, actual_grads in saved_actual_grads.items():
            k_idx = bank.OP_NAMES.index(op_name)
            p_k = float(probs_det[k_idx].item())
            bank.zero_grad()
            fk_clean = bank.ops[op_name](x)
            (fk_clean * grad_y).sum().backward()
            pure_grads = [p.grad.detach().clone() for p in bank.ops[op_name].parameters() if p.grad is not None]
            assert len(actual_grads) == len(pure_grads) and len(actual_grads) > 0
            max_w_err = max(float((ag - p_k * pg).abs().max().item()) for ag, pg in zip(actual_grads, pure_grads))
            weight_errors.append(max_w_err)

    return {
        "max_theta_grad_abs_err": float(max(theta_errors)),
        "max_weight_grad_abs_err": float(max(weight_errors)),
        "theta_errors": theta_errors,
        "weight_errors": weight_errors,
        "passed": bool(max(theta_errors) < 1e-5 and max(weight_errors) < 1e-5),
    }


def run_sgd_vs_adam_check() -> Dict[str, Any]:
    """Compare coupled SGD (algebraic starvation) vs coupled AdamW (adaptive normalized gap growth)."""
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    x_tr, y_tr, yt_tr = generate_sequence_hybrid_v2(2048, seed=4077, seq_len=48)
    x_va, y_va, yt_va = generate_sequence_hybrid_v2(512, seed=4088, seq_len=48)
    x_tr, y_tr, yt_tr = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
    x_va, y_va, yt_va = x_va.to(device), y_va.to(device), yt_va.to(device)

    results: Dict[str, Any] = {}
    for opt_kind in ("sgd", "adamw"):
        results[opt_kind] = {}
        for lr_ratio in (1.0, 10.0, 30.0, 100.0):
            seed_runs = []
            for seed in (42, 101):
                set_seed(seed)
                m = make_model(device, max_len=64, n_layers=2)
                with torch.no_grad():
                    for l in m.layers:
                        l.op_bank.logits[4] = -100.0
                for l in m.layers:
                    l.op_bank.logits.register_hook(
                        lambda g: torch.cat([g[:4], torch.zeros(1, device=g.device, dtype=g.dtype)])
                    )

                base_w_lr = 0.05 if opt_kind == "sgd" else 4e-3
                arch_lr = base_w_lr * lr_ratio
                arch_p = [p for n, p in m.named_parameters() if p.requires_grad and n.endswith(".logits")]
                w_p = [p for n, p in m.named_parameters() if p.requires_grad and not n.endswith(".logits")]
                if opt_kind == "sgd":
                    opt = torch.optim.SGD([
                        {"params": w_p, "lr": base_w_lr, "momentum": 0.0},
                        {"params": arch_p, "lr": arch_lr, "momentum": 0.0},
                    ])
                else:
                    opt = torch.optim.AdamW([
                        {"params": w_p, "lr": base_w_lr, "weight_decay": 0.01},
                        {"params": arch_p, "lr": arch_lr, "weight_decay": 0.0},
                    ])

                slow_params = [l.op_bank.ops["global_attn"].parameters() for l in m.layers]
                flat_slow = [p for grp in slow_params for p in grp]
                prev_slow = [p.detach().clone() for p in flat_slow]
                cum_disp = 0.0
                p_attn_curve: List[float] = []
                dtheta_curve: List[float] = []

                n_steps = 220
                for st in range(n_steps):
                    idx = torch.randint(0, len(x_tr), (128,), device=device)
                    m.train()
                    opt.zero_grad(set_to_none=True)
                    loss = eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], rho=1.0)
                    tau_c, _ = adiabatic_schedule(st, n_steps, target_lambda=0.0, warmup_frac=0.50)
                    m.set_temperature(tau_c)
                    loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()

                    with torch.no_grad():
                        step_disp = math.sqrt(
                            sum(float((p.detach() - prv).pow(2).sum().item()) for p, prv in zip(flat_slow, prev_slow))
                        )
                        cum_disp += step_disp
                        prev_slow = [p.detach().clone() for p in flat_slow]
                        if st % 40 == 39 or st == n_steps - 1:
                            p_attns = [float(F.softmax(l.op_bank.logits[:4], dim=0)[3].item()) for l in m.layers]
                            dths = [
                                float((l.op_bank.logits[:3].max() - l.op_bank.logits[3]).item())
                                for l in m.layers
                            ]
                            p_attn_curve.append(float(np.mean(p_attns)))
                            dtheta_curve.append(float(np.mean(dths)))

                m.eval()
                with torch.no_grad():
                    val_loss = float(eval_loss_rho(m, x_va, y_va, yt_va, rho=1.0).item())
                    p_attn_f = float(np.mean([float(F.softmax(l.op_bank.logits[:4], dim=0)[3].item()) for l in m.layers]))
                seed_runs.append({
                    "final_val_loss": val_loss,
                    "final_p_attn": p_attn_f,
                    "cum_slow_disp": cum_disp,
                    "p_attn_curve": p_attn_curve,
                    "dtheta_curve": dtheta_curve,
                })

            results[opt_kind][str(lr_ratio)] = {
                "mean_val_loss": float(np.mean([r["final_val_loss"] for r in seed_runs])),
                "mean_p_attn": float(np.mean([r["final_p_attn"] for r in seed_runs])),
                "mean_cum_slow_disp": float(np.mean([r["cum_slow_disp"] for r in seed_runs])),
                "mean_final_dtheta": float(np.mean([r["dtheta_curve"][-1] for r in seed_runs])),
                "runs": seed_runs,
            }
            print(
                f"  [{opt_kind.upper():5s} r={lr_ratio:5.1f}] loss={results[opt_kind][str(lr_ratio)]['mean_val_loss']:.4f} "
                f"| p_attn={results[opt_kind][str(lr_ratio)]['mean_p_attn']:.3f} "
                f"| dtheta={results[opt_kind][str(lr_ratio)]['mean_final_dtheta']:+.3f} "
                f"| slow_disp={results[opt_kind][str(lr_ratio)]['mean_cum_slow_disp']:.3f}"
            )
    return results


def audit_e5_dynamic_vs_total() -> Dict[str, Any]:
    """Compute exact dynamic (idle-subtracted) vs total energy costs and 30-cell phase agreement."""
    p0 = json.load(open("results_gpu/science_p0_results.json", "r", encoding="utf-8"))
    gpu = json.load(open("results_gpu/gpu_results.json", "r", encoding="utf-8"))
    e5 = p0["e5_hardware_energy_phase"]
    prof_6l = e5["profiles"]["scale_6l_d192"]["1024"]
    idle_w = float(e5["idle_power_w"])

    max_dyn = max(prof_6l[op]["energy_dyn_mj"] for op in OPS4)
    c_dyn = {op: float(0.85 * prof_6l[op]["energy_dyn_mj"] / max_dyn) for op in OPS4}
    c_tot = {op: float(e5["c_energy_norm"][op]) for op in OPS4}

    pl = gpu["phase_diagram_gpu"]["pure_losses"]
    rhos = [float(r) for r in gpu["phase_diagram_gpu"]["rhos"]]
    lams = [float(l) for l in gpu["phase_diagram_gpu"]["lambdas"]]
    emp_grid = e5["energy_phase_diagram"]["metaphase_grid"]
    tot_theory_grid = e5["energy_phase_diagram"]["theory_grid"]

    dyn_theory_grid: List[List[str]] = []
    matches_dyn_vs_emp = 0
    matches_dyn_vs_tot = 0
    for i, rho in enumerate(rhos):
        row = []
        for j, lam in enumerate(lams):
            fes = [pl[op][str(rho)] + lam * c_dyn[op] for op in OPS4]
            th_op = OPS4[int(np.argmin(fes))]
            row.append(th_op)
            if th_op == emp_grid[i][j]:
                matches_dyn_vs_emp += 1
            if th_op == tot_theory_grid[i][j]:
                matches_dyn_vs_tot += 1
        dyn_theory_grid.append(row)

    per_len_summary: Dict[str, Any] = {}
    for L_str, L_prof in e5["profiles"]["scale_6l_d192"].items():
        per_len_summary[L_str] = {}
        for op in OPS4:
            rec = L_prof[op]
            n_samples = int(rec.get("n_power_samples", 0))
            lat_ms = float(rec["lat_ms"])
            burst_s = max(2.2, 0.001 * lat_ms)
            per_len_summary[L_str][op] = {
                "n_samples": n_samples,
                "eff_poll_hz": n_samples / burst_s,
                "power_board_w": float(rec["power_w"]),
                "power_dyn_w": float(rec["dyn_power_w"]),
                "energy_tot_j": 0.001 * float(rec["energy_tot_mj"]),
                "energy_dyn_j": 0.001 * float(rec["energy_dyn_mj"]),
            }

    return {
        "idle_power_w": idle_w,
        "burst_duration_s_min": 2.2,
        "sample_poll_interval_target_ms": 25.0,
        "c_tot_norm": c_tot,
        "c_dyn_norm": c_dyn,
        "max_cost_diff": float(max(abs(c_tot[op] - c_dyn[op]) for op in OPS4)),
        "theory_tot_vs_dyn_cell_matches": matches_dyn_vs_tot,
        "dyn_energy_vs_emp_matches": matches_dyn_vs_emp,
        "dyn_energy_vs_emp_agreement": matches_dyn_vs_emp / 30.0,
        "tot_energy_vs_emp_matches": int(e5["energy_phase_diagram"]["matches"]),
        "tot_energy_vs_emp_agreement": float(e5["energy_phase_diagram"]["agreement"]),
        "tot_energy_stats": e5["energy_phase_diagram"]["stats"],
        "per_len_6l_d192": per_len_summary,
    }


def main() -> None:
    print("=== R2-1 Local Verification Suite ===")
    t0 = time.perf_counter()
    grad_check = verify_eq_s8_autograd()
    print("Check 1 (Eq S8 Autograd):", grad_check)
    opt_check = run_sgd_vs_adam_check()
    e5_audit = audit_e5_dynamic_vs_total()
    print(
        f"Check 3 (E5 Dyn vs Tot): c_dyn={ {k: round(v,3) for k,v in e5_audit['c_dyn_norm'].items()} } "
        f"| dyn_match={e5_audit['dyn_energy_vs_emp_matches']}/30 ({e5_audit['dyn_energy_vs_emp_agreement']*100:.1f}%) "
        f"| tot_vs_dyn_theory={e5_audit['theory_tot_vs_dyn_cell_matches']}/30"
    )

    out = {
        "autograd_eq_s8": grad_check,
        "sgd_vs_adam": opt_check,
        "e5_dynamic_vs_total": e5_audit,
        "wall_time_s": time.perf_counter() - t0,
    }
    os.makedirs("results_gpu", exist_ok=True)
    with open("results_gpu/r2_1_theory_and_e5_audit.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Saved results_gpu/r2_1_theory_and_e5_audit.json!")


if __name__ == "__main__":
    main()
