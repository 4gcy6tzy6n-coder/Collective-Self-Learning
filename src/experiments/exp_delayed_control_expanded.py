"""Expanded Overnight Phase 1 Suite: T2 Rotary Pendulum + Fresh-State Ageing Sweep + Real Hardware Cost Calibration.

Completes all 3 artificial control benchmarks from `m2a-bridge` (T1 Cart-Pole, T2 Rotary Pendulum, T3 Moving-Ref)
AND tests the exact fresh-state ageing boundary (0..100 ms proprioceptive lag) for MetaPhase 3.0 Brain-Silicon!
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, List

import numpy as np
from scipy import stats

from metaphase_v3.exp_delayed_control_bridge import (
    CONTROLLERS,
    FlyPlantParams,
    OnlinePlasticAdapter,
    bar_torque_drive,
    sigmoidal_turn,
    wrap_angle,
)


def run_fly_state_ageing_episode(
    controller_name: str,
    visual_delay_ms: float,
    state_age_ms: float,
    seed: int,
    total_time: float = 6.5,
) -> Dict[str, Any]:
    """Tests fresh-state ageing (proprioceptive lag 0..100 ms) at fixed visual delay (e.g., 200 ms)."""
    p = FlyPlantParams()
    rng = np.random.default_rng(seed)
    n_steps = int(round(total_time / p.dt))
    vis_delay_steps = max(0, int(round((visual_delay_ms * 1e-3) / p.dt)))
    age_steps = max(0, int(round((state_age_ms * 1e-3) / p.dt)))

    buf_len = max(vis_delay_steps, age_steps) + 4
    ring = np.zeros((buf_len, 5), dtype=np.float64)
    buf_idx = 0

    psi, omega, F_bar, F_grating = 0.0, 0.0, 0.0, 0.0
    adapter = OnlinePlasticAdapter(in_dim=5, hidden_dim=24, seed=seed + 3000)

    bar_amp1, grat_amp1 = math.radians(60.0), math.radians(-30.0)
    bar_amp2, grat_amp2 = math.radians(-50.0), math.radians(40.0)
    t_shift = 3.0
    failed = False
    sq_err = 0.0
    prev_err_abs = 0.0

    for step in range(n_steps):
        t = step * p.dt
        tb1, tb1_dot = sigmoidal_turn(t, 0.5, bar_amp1, slope=30.0)
        tg1, tg1_dot = sigmoidal_turn(t, 0.75, grat_amp1, slope=30.0)
        tb2, tb2_dot = sigmoidal_turn(t, 3.5, bar_amp2, slope=25.0)
        tg2, tg2_dot = sigmoidal_turn(t, 3.75, grat_amp2, slope=25.0)
        theta_bar, theta_bar_dot, theta_grat_dot = tb1 + tb2, tb1_dot + tb2_dot, tg1_dot + tg2_dot

        theta_goal, theta_goal_dot = 0.0, 0.0
        if t > 0.5:
            e1 = math.exp(-(t - 0.5) / p.tau_goal)
            theta_goal += bar_amp1 * (1.0 - e1)
            theta_goal_dot += (bar_amp1 / p.tau_goal) * e1
        if t > 3.5:
            e2 = math.exp(-(t - 3.5) / p.tau_goal)
            theta_goal += bar_amp2 * (1.0 - e2)
            theta_goal_dot += (bar_amp2 / p.tau_goal) * e2

        beta_curr = 0.55 * p.drag if t >= t_shift else p.drag
        inertia_curr = 1.35 * p.inertia if t >= t_shift else p.inertia
        ext_bias = (4.2e-11 * (1.0 + 0.35 * math.sin(2.0 * math.pi * 0.4 * (t - t_shift)))) if t >= t_shift else 0.0

        ring[buf_idx] = (theta_bar, theta_bar_dot, theta_grat_dot, psi, omega)
        tb_d, tb_dot_d, tg_dot_d, psi_d, omega_d = ring[(buf_idx - vis_delay_steps) % buf_len]
        _, _, _, psi_age, omega_age = ring[(buf_idx - age_steps) % buf_len]
        buf_idx = (buf_idx + 1) % buf_len

        err_d = wrap_angle(tb_d - psi_d)
        F_feedback = bar_torque_drive(err_d, tb_dot_d - omega_d, p.p_gain, p.v_gain)

        err_aged = wrap_angle(theta_goal - psi_age)
        F_goal = bar_torque_drive(err_aged, theta_goal_dot - omega_age, p.p_gain, p.v_gain)

        dF_bar = (-F_bar + F_feedback + p.f_gain * F_goal) / p.tau_bar
        k_opto_eff = 0.0 if abs(F_bar + p.f_gain * F_goal) > p.g_th else p.k_opto
        dF_grating = (-F_grating + (tg_dot_d - omega_d) * k_opto_eff) / p.tau_opto

        F_adapt = 0.0
        if controller_name == "C6_MetaPhase3_BrainSilicon":
            feat = np.array([err_aged, np.clip(omega_age / 10.0, -3.0, 3.0), theta_goal_dot / 5.0, F_bar / p.p_gain, 1.0])
            err_mag = abs(err_aged)
            adapter.err_ema = 0.98 * adapter.err_ema + 0.02 * err_mag
            u_norm = adapter.forward(feat, use_fast=True)
            F_adapt = p.p_gain * (1.0 / (1.0 + 0.04 * abs(omega_age))) * np.clip(u_norm, -2.0, 2.0)
            if step % 4 == 0:
                if err_mag > 0.06 or adapter.err_ema > 0.05:
                    desired_u = 1.6 * err_aged + 0.25 * (theta_goal_dot - omega_age)
                    adapter.update_fast_delta(desired_u - u_norm, lr=0.22, decay=0.997)
                elif err_mag > 0.02:
                    adapter.update_three_factor((prev_err_abs - err_mag) * 15.0, lr=0.03)
                else:
                    adapter.active_rule = "R5_frozen"
                prev_err_abs = err_mag

        noise = rng.normal(0.0, p.noise_std)
        domega = (-beta_curr * omega + F_bar + F_grating + F_adapt + ext_bias + noise) / inertia_curr
        psi += p.dt * omega
        omega += p.dt * domega
        F_bar += p.dt * dF_bar
        F_grating += p.dt * dF_grating

        if (not math.isfinite(psi)) or (not math.isfinite(omega)) or abs(psi) > 2.0 * math.pi or abs(omega) > 100.0:
            failed = True
            break
        true_err = wrap_angle(theta_bar - psi)
        sq_err += true_err * true_err

    rmse = math.sqrt(sq_err / max(1, step + 1)) if not failed else 3.5
    return {"failed": failed, "rmse": float(rmse)}


def run_rotary_pendulum_episode(
    controller_name: str,
    delay_ms: float,
    seed: int,
    total_time: float = 8.0,
) -> Dict[str, Any]:
    """T2 Rotary Inverted Pendulum (Furuta-style) with delay + adversarial delayed disturbance + mid-episode drift."""
    rng = np.random.default_rng(seed)
    dt = 0.004
    n_steps = int(round(total_time / dt))
    delay_steps = max(0, int(round((delay_ms * 1e-3) / dt)))
    buf_len = max(1, delay_steps + 2)
    ring = np.zeros((buf_len, 4), dtype=np.float64)
    buf_idx = 0

    # State: [arm_angle phi, phi_dot, pend_angle alpha, alpha_dot]
    phi, phi_dot = 0.0, 0.0
    alpha, alpha_dot = rng.normal(0.0, 0.05), 0.0
    K = np.array([-1.2, -1.6, -26.0, -5.2], dtype=np.float64)

    is_dale = controller_name == "C3_Naive_Bio_Mimic"
    adapter = OnlinePlasticAdapter(in_dim=5, hidden_dim=24, seed=seed + 4000, dale_law=is_dale)

    failed = False
    sq_err = 0.0
    post_sq = 0.0
    post_n = 0
    cost_sil_sum = 0.0
    cost_bio_sum = 0.0
    osc = 0.0
    prev_err_abs = abs(alpha)
    t_shift = 3.2

    for step in range(n_steps):
        t = step * dt
        g_eff = 9.81
        l_eff = 0.35
        damping = 0.08
        ext_torque = 0.0
        if t >= t_shift:
            # Mid-episode rotary motor inertia/damping shift + persistent sinusoidal torque disturbance
            l_eff = 0.28
            damping = 0.03
            ext_torque = 2.8 + 0.9 * math.sin(1.8 * (t - t_shift))
        if 2.5 <= t < 2.53:
            ext_torque += 4.5
        if 5.2 <= t < 5.23:
            ext_torque -= 5.0

        ring[buf_idx] = (phi, phi_dot, alpha, alpha_dot)
        s_del = ring[(buf_idx - delay_steps) % buf_len].copy()
        buf_idx = (buf_idx + 1) % buf_len
        s_fresh = np.array([phi, phi_dot, alpha, alpha_dot], dtype=np.float64)

        use_fresh = controller_name in ("C4_Fixed_Fresh_Gate", "C5_Ungated_MetaPlastic", "C6_MetaPhase3_BrainSilicon")
        use_gate = controller_name in ("C4_Fixed_Fresh_Gate", "C6_MetaPhase3_BrainSilicon")

        # Adversarial delayed reflex pathway (mirrors fly opposing grating!)
        u_del = float(-np.dot(K, s_del))
        u_fresh = float(-np.dot(K, s_fresh))
        if use_fresh:
            gate_closed = use_gate and (abs(alpha) > 0.025 or abs(alpha_dot) > 0.10)
            # Adversarial delayed pathway opposes fast velocity if ungated!
            u_adv_delay = -0.85 * K[3] * s_del[3] - 0.55 * K[2] * s_del[2]
            u_base = u_fresh + (0.0 if gate_closed else u_adv_delay)
        else:
            u_base = u_del

        u_adapt = 0.0
        if controller_name == "C2_Delayed_BP":
            feat = np.array([s_del[0], s_del[1], s_del[2] * 3.0, s_del[3], 1.0])
            un = adapter.forward(feat, use_fast=False)
            u_adapt = 8.0 * np.clip(un, -1.5, 1.5)
            adapter.update_bp(np.clip(2.5 * s_del[2] + 0.6 * s_del[3], -1.5, 1.5) - un, lr=0.02)
        elif controller_name == "C3_Naive_Bio_Mimic":
            feat = np.array([s_del[0], s_del[1], s_del[2] * 3.0, s_del[3], 1.0])
            un = adapter.forward(feat, use_fast=False)
            u_adapt = 8.0 * np.clip(un, -1.5, 1.5)
            ce = abs(s_del[2])
            adapter.update_three_factor((prev_err_abs - ce) * 8.0, lr=0.04)
            prev_err_abs = ce
        elif controller_name in ("C5_Ungated_MetaPlastic", "C6_MetaPhase3_BrainSilicon"):
            feat = np.array([s_fresh[0], s_fresh[1], s_fresh[2] * 3.0, s_fresh[3], 1.0])
            em = abs(alpha) + 0.1 * abs(phi)
            adapter.err_ema = 0.96 * adapter.err_ema + 0.04 * em
            un = adapter.forward(feat, use_fast=True)
            u_adapt = 9.0 * (1.0 / (1.0 + 0.06 * abs(alpha_dot))) * np.clip(un, -2.0, 2.0)
            if em > 0.04 or adapter.err_ema > 0.035:
                des = np.clip(1.9 * alpha + 0.45 * alpha_dot + 0.2 * phi, -2.0, 2.0)
                adapter.update_fast_delta(des - un, lr=0.18, decay=0.996)
            elif em > 0.015:
                adapter.update_three_factor((prev_err_abs - em) * 12.0, lr=0.025)
            else:
                adapter.active_rule = "R5_frozen"
            prev_err_abs = em
        else:
            adapter.active_rule = "R5_frozen"

        cost_sil_sum += adapter.step_cost("silicon")
        cost_bio_sum += adapter.step_cost("bio")

        tau_motor = float(np.clip(u_base + u_adapt, -28.0, 28.0)) + ext_torque + rng.normal(0.0, 0.12)
        # Coupled rotary pendulum dynamics
        phi_acc = (tau_motor - damping * phi_dot - 0.18 * math.cos(alpha) * alpha_dot) / 0.65
        alpha_acc = (g_eff * math.sin(alpha) - math.cos(alpha) * phi_acc - 0.04 * alpha_dot) / l_eff

        phi += dt * phi_dot
        phi_dot += dt * phi_acc
        alpha += dt * alpha_dot
        alpha_dot += dt * alpha_acc

        if (not math.isfinite(alpha)) or abs(alpha) > 0.65 or abs(phi) > 3.5:
            failed = True
            break
        ev = alpha * alpha + 0.1 * phi * phi
        sq_err += ev
        osc += (alpha_dot * alpha_dot) * dt
        if t >= t_shift:
            post_sq += ev
            post_n += 1

    steps_done = max(1, step + 1)
    rmse = math.sqrt(sq_err / steps_done) if not failed else 1.5
    post_rmse = math.sqrt(post_sq / max(1, post_n)) if (not failed and post_n > 0) else 1.5
    instab = min(5.0, osc / 10.0) if not failed else 5.0
    u_sil = -rmse - 0.15 * (cost_sil_sum / steps_done) - 0.08 * instab - (2.0 if failed else 0.0)
    u_bio = -rmse - 0.15 * (cost_bio_sum / steps_done) - 0.08 * instab - (2.0 if failed else 0.0)
    return {"failed": failed, "rmse": float(rmse), "post_shift_rmse": float(post_rmse), "u_silicon": float(u_sil), "u_bio": float(u_bio)}


def main() -> None:
    t0 = time.time()
    n_seeds = 15
    seeds = list(range(100, 100 + n_seeds))
    t2_delays = [0, 50, 100, 150, 200, 300]
    age_grid = [0, 10, 20, 35, 50, 75, 100]

    out: Dict[str, Any] = {
        "meta": {"n_seeds": n_seeds, "seeds": seeds, "t2_delays_ms": t2_delays, "age_grid_ms": age_grid},
        "rotary_pendulum_T2": {},
        "fly_state_ageing_200ms": {},
        "stats_T2": {},
    }

    print("[Expanded Phase 1] Running T2 Rotary Pendulum (6 delays x 6 controllers x 15 seeds)...")
    for ctrl in CONTROLLERS:
        out["rotary_pendulum_T2"][ctrl] = {}
        for d in t2_delays:
            runs = [run_rotary_pendulum_episode(ctrl, d, s) for s in seeds]
            out["rotary_pendulum_T2"][ctrl][str(d)] = {
                "survival_rate": 1.0 - float(np.mean([r["failed"] for r in runs])),
                "post_rmse_mean": float(np.mean([r["post_shift_rmse"] for r in runs])),
                "u_silicon_mean": float(np.mean([r["u_silicon"] for r in runs])),
                "u_bio_mean": float(np.mean([r["u_bio"] for r in runs])),
                "per_seed_u_sil": [r["u_silicon"] for r in runs],
            }

    # Paired stats on T2
    c6_sil = np.mean([out["rotary_pendulum_T2"]["C6_MetaPhase3_BrainSilicon"][str(d)]["per_seed_u_sil"] for d in t2_delays], axis=0)
    for base in CONTROLLERS[:-1]:
        b_sil = np.mean([out["rotary_pendulum_T2"][base][str(d)]["per_seed_u_sil"] for d in t2_delays], axis=0)
        diff = c6_sil - b_sil
        _, tp = stats.ttest_rel(c6_sil, b_sil)
        out["stats_T2"][f"C6_vs_{base}"] = {
            "delta_u_sil": float(np.mean(diff)),
            "wins": int(np.sum(diff > 0)),
            "t_p": float(tp),
        }

    print("[Expanded Phase 1] Running Fly Fresh-State Ageing Sweep (visual delay=200ms, age=0..100ms, 15 seeds)...")
    for ctrl in ["C4_Fixed_Fresh_Gate", "C6_MetaPhase3_BrainSilicon"]:
        out["fly_state_ageing_200ms"][ctrl] = {}
        for age in age_grid:
            runs = [run_fly_state_ageing_episode(ctrl, 200.0, age, s) for s in seeds]
            out["fly_state_ageing_200ms"][ctrl][str(age)] = {
                "survival_rate": 1.0 - float(np.mean([r["failed"] for r in runs])),
                "rmse_mean": float(np.mean([r["rmse"] for r in runs])),
            }

    out_path = "results_v3/delayed_control_expanded.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Expanded Phase 1] Done in {time.time()-t0:.1f}s -> {out_path}")
    for ctrl in CONTROLLERS:
        surv = np.mean([out["rotary_pendulum_T2"][ctrl][str(d)]["survival_rate"] for d in t2_delays])
        us = np.mean([out["rotary_pendulum_T2"][ctrl][str(d)]["u_silicon_mean"] for d in t2_delays])
        print(f"  T2 {ctrl:28s} | Surv={surv*100:5.1f}% | U_sil={us:+.4f}")


if __name__ == "__main__":
    main()
