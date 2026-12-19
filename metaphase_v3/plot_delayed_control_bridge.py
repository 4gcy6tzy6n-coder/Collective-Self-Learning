"""Plot publication-grade Figure 5 for Phase 1 (m2a-bridge Delayed Control x MetaPhase 3.0)."""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metaphase_v3.exp_delayed_control_bridge import (
    CONTROLLERS,
    FlyPlantParams,
    OnlinePlasticAdapter,
    bar_torque_drive,
    sigmoidal_turn,
    wrap_angle,
)


LABELS = {
    "C1_Static_Connectome": "C1 Static Connectome",
    "C2_Delayed_BP": "C2 Delayed + Online BP",
    "C3_Naive_Bio_Mimic": "C3 Naive Bio-Mimic (Dale + 3F)",
    "C4_Fixed_Fresh_Gate": "C4 Fixed Fresh-Gate (m2a-bridge)",
    "C5_Ungated_MetaPlastic": "C5 Ungated Meta-Plastic (Ablation)",
    "C6_MetaPhase3_BrainSilicon": "C6 MetaPhase 3.0 Brain-Silicon (Ours)",
}

COLORS = {
    "C1_Static_Connectome": "#7F8C8D",
    "C2_Delayed_BP": "#E67E22",
    "C3_Naive_Bio_Mimic": "#9B59B6",
    "C4_Fixed_Fresh_Gate": "#3498DB",
    "C5_Ungated_MetaPlastic": "#E74C3C",
    "C6_MetaPhase3_BrainSilicon": "#0F766E",
}

MARKERS = {
    "C1_Static_Connectome": "s",
    "C2_Delayed_BP": "^",
    "C3_Naive_Bio_Mimic": "v",
    "C4_Fixed_Fresh_Gate": "D",
    "C5_Ungated_MetaPlastic": "x",
    "C6_MetaPhase3_BrainSilicon": "o",
}


def simulate_fly_trace(controller_name: str, delay_ms: float = 300.0, seed: int = 100, total_time: float = 7.5):
    """Capture full time-series trajectory for Panel D visualization."""
    p = FlyPlantParams()
    rng = np.random.default_rng(seed)
    n_steps = int(round(total_time / p.dt))
    delay_steps = max(0, int(round((delay_ms * 1e-3) / p.dt)))
    buf_len = max(1, delay_steps + 2)
    ring = np.zeros((buf_len, 5), dtype=np.float64)
    buf_idx = 0

    psi, omega, F_bar, F_grating = 0.0, 0.0, 0.0, 0.0
    adapter = OnlinePlasticAdapter(in_dim=5, hidden_dim=24, seed=seed + 1000, dale_law=(controller_name == "C3_Naive_Bio_Mimic"))
    bar_amp1, grat_amp1 = math.radians(60.0), math.radians(-30.0)
    bar_amp2, grat_amp2 = math.radians(-50.0), math.radians(40.0)
    prev_err_abs = 0.0
    t_shift = 3.0

    ts, psis, targets, rules = [], [], [], []
    rule_id_map = {"R5_frozen": 0, "R3_three_factor": 1, "R2_fast_delta": 2, "R1_backprop": 3}

    for step in range(n_steps):
        t = step * p.dt
        tb1, tb1_dot = sigmoidal_turn(t, 0.5, bar_amp1, slope=30.0)
        tg1, tg1_dot = sigmoidal_turn(t, 0.75, grat_amp1, slope=30.0)
        tb2, tb2_dot = sigmoidal_turn(t, 3.5, bar_amp2, slope=25.0)
        tg2, tg2_dot = sigmoidal_turn(t, 3.75, grat_amp2, slope=25.0)
        theta_bar = tb1 + tb2
        theta_bar_dot = tb1_dot + tb2_dot
        theta_grat_dot = tg1_dot + tg2_dot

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
        if 5.0 <= t < 5.08:
            ext_bias += 6.5e-11

        ring[buf_idx] = (theta_bar, theta_bar_dot, theta_grat_dot, psi, omega)
        tb_d, tb_dot_d, tg_dot_d, psi_d, omega_d = ring[(buf_idx - delay_steps) % buf_len]
        buf_idx = (buf_idx + 1) % buf_len

        err_d = wrap_angle(tb_d - psi_d)
        F_feedback = bar_torque_drive(err_d, tb_dot_d - omega_d, p.p_gain, p.v_gain)
        err_fresh = wrap_angle(theta_goal - psi)
        F_goal = bar_torque_drive(err_fresh, theta_goal_dot - omega, p.p_gain, p.v_gain)

        use_fresh = controller_name in ("C4_Fixed_Fresh_Gate", "C5_Ungated_MetaPlastic", "C6_MetaPhase3_BrainSilicon")
        use_gate = controller_name in ("C4_Fixed_Fresh_Gate", "C6_MetaPhase3_BrainSilicon")

        dF_bar = (-F_bar + F_feedback + (p.f_gain * F_goal if use_fresh else 0.0)) / p.tau_bar
        k_opto_eff = 0.0 if (use_gate and abs(F_bar + p.f_gain * F_goal) > p.g_th) else p.k_opto
        dF_grating = (-F_grating + (tg_dot_d - omega_d) * k_opto_eff) / p.tau_opto

        F_adapt = 0.0
        if controller_name in ("C5_Ungated_MetaPlastic", "C6_MetaPhase3_BrainSilicon"):
            feat = np.array([err_fresh, np.clip(omega / 10.0, -3.0, 3.0), theta_goal_dot / 5.0, F_bar / p.p_gain, 1.0])
            err_mag = abs(err_fresh)
            adapter.err_ema = 0.98 * adapter.err_ema + 0.02 * err_mag
            u_norm = adapter.forward(feat, use_fast=True)
            F_adapt = p.p_gain * (1.0 / (1.0 + 0.04 * abs(omega))) * np.clip(u_norm, -2.0, 2.0)
            if step % 4 == 0:
                if err_mag > 0.06 or adapter.err_ema > 0.05:
                    desired_u = 1.6 * err_fresh + 0.25 * (theta_goal_dot - omega)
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

        if step % 20 == 0:
            ts.append(t)
            psis.append(math.degrees(psi))
            targets.append(math.degrees(theta_bar))
            rules.append(rule_id_map.get(adapter.active_rule, 0))
        if abs(psi) > 2.0 * math.pi or abs(omega) > 100.0:
            break

    return np.array(ts), np.array(psis), np.array(targets), np.array(rules)


def make_figure(
    json_path: str = "results_v3/delayed_control_bridge.json",
    out_path: str = "results_v3/fig_v3_delayed_control_bridge.png",
) -> None:
    with open(json_path) as f:
        data = json.load(f)

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=220)
    fly_delays = data["meta"]["fly_delays_ms"]
    cp_delays = data["meta"]["cartpole_delays_ms"]

    # Panel A: Fly Steering Survival Rate vs Visual Delay
    ax = axes[0, 0]
    for ctrl in CONTROLLERS:
        ys = [data["fly"][ctrl][str(d)]["survival_rate"] * 100.0 for d in fly_delays]
        lw = 2.6 if ctrl == "C6_MetaPhase3_BrainSilicon" else 1.7
        ax.plot(fly_delays, ys, marker=MARKERS[ctrl], color=COLORS[ctrl], linewidth=lw, markersize=5.5, label=LABELS[ctrl])
    ax.set_title("A. Non-Stationary Fly Steering: Stability vs. Visual Delay", fontweight="bold", loc="left")
    ax.set_xlabel("Visual Transport Delay (ms)")
    ax.set_ylabel("Closed-Loop Survival Rate (%)")
    ax.set_ylim(-5, 108)

    # Panel B: Delayed Cart-Pole Survival Rate vs Sensory Delay
    ax = axes[0, 1]
    for ctrl in CONTROLLERS:
        ys = [data["cartpole"][ctrl][str(d)]["survival_rate"] * 100.0 for d in cp_delays]
        lw = 2.6 if ctrl == "C6_MetaPhase3_BrainSilicon" else 1.7
        ax.plot(cp_delays, ys, marker=MARKERS[ctrl], color=COLORS[ctrl], linewidth=lw, markersize=5.5, label=LABELS[ctrl])
    ax.set_title("B. Non-Stationary Cart-Pole (T1/T3): Stability vs. Delay", fontweight="bold", loc="left")
    ax.set_xlabel("Observation Delay (ms)")
    ax.set_ylabel("Closed-Loop Survival Rate (%)")
    ax.set_ylim(-5, 108)
    ax.legend(fontsize=7.8, loc="lower left", frameon=True, framealpha=0.92)

    # Panel C: Post-Shift System Utility (Silicon vs Bio) averaged over all delays
    ax = axes[1, 0]
    short_names = ["C1\nStatic", "C2\nDel-BP", "C3\nBioMimic", "C4\nFreshGate", "C5\nUngated", "C6\nMP3 (Ours)"]
    x = np.arange(len(CONTROLLERS))
    w = 0.36
    fly_sil = [np.mean([data["fly"][c][str(d)]["u_silicon_mean"] for d in fly_delays]) for c in CONTROLLERS]
    cp_sil = [np.mean([data["cartpole"][c][str(d)]["u_silicon_mean"] for d in cp_delays]) for c in CONTROLLERS]
    bars1 = ax.bar(x - w / 2, fly_sil, w, label="Fly Steering (Silicon U)", color="#0F766E", alpha=0.88)
    bars2 = ax.bar(x + w / 2, cp_sil, w, label="Cart-Pole T1/T3 (Silicon U)", color="#2563EB", alpha=0.85)
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.5)
    ax.set_ylabel("Mean System Utility U (higher is better)")
    ax.set_ylim(-5.95, 0.25)
    ax.set_title("C. Unified Utility Across Both Embodied Domains (n=15 seeds)", fontweight="bold", loc="left")
    ax.legend(fontsize=8.2, frameon=True)
    for b in list(bars1) + list(bars2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h - 0.16 if h < 0 else h + 0.05, f"{h:.2f}",
                ha="center", va="top" if h < 0 else "bottom", fontsize=7.0)

    # Panel D: Closed-Loop Flight Trajectory at 300 ms Delay under Aerodynamic Damage (t >= 3.0s)
    ax = axes[1, 1]
    t6, psi6, targ6, _ = simulate_fly_trace("C6_MetaPhase3_BrainSilicon", delay_ms=300.0, seed=100)
    t4, psi4, _, _ = simulate_fly_trace("C4_Fixed_Fresh_Gate", delay_ms=300.0, seed=100)
    t5, psi5, _, _ = simulate_fly_trace("C5_Ungated_MetaPlastic", delay_ms=300.0, seed=100)
    ax.plot(t6, targ6, "k--", linewidth=1.6, label="Target Bar Heading", alpha=0.85)
    ax.plot(t4, psi4, color=COLORS["C4_Fixed_Fresh_Gate"], linewidth=1.8, label="C4 Fixed Fresh-Gate (drifts after damage)")
    ax.plot(t5, psi5, color=COLORS["C5_Ungated_MetaPlastic"], linewidth=1.6, alpha=0.85, label="C5 Ungated Meta-Plastic (diverges)")
    ax.plot(t6, psi6, color=COLORS["C6_MetaPhase3_BrainSilicon"], linewidth=2.4, label="C6 MetaPhase 3.0 Brain-Silicon (tracks)")
    ax.axvline(3.0, color="#DC2626", linestyle=":", linewidth=1.4)
    ax.text(3.08, 72, "Aerodynamic damage\n+ crosswind bias (t=3s)", color="#DC2626", fontsize=7.8)
    ax.axvline(5.0, color="#D97706", linestyle=":", linewidth=1.2)
    ax.text(5.08, 66, "Wind gust\n(t=5s)", color="#D97706", fontsize=7.8)
    ax.set_title("D. Illustrative steering trace at 300 ms (seed 100)", fontweight="bold", loc="left")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Heading Angle ψ (deg)")
    ax.set_ylim(-45, 95)
    ax.legend(fontsize=7.6, loc="lower right", frameon=True, framealpha=0.92)

    fig.suptitle(
        "Simulated delayed control   |   Steering and cart-pole tasks",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved figure -> {out_path}")


if __name__ == "__main__":
    make_figure()
