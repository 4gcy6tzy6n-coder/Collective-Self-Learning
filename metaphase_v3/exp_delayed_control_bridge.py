"""Phase 1 (Route A): Embodied Delayed Feedback Control x MetaPhase 3.0 Bridge.

Unifies:
  - `m2a-bridge` (Yao & Xu): Fly visuomotor steering (Canelo et al. 2025) +
    Delayed Cart-Pole (T1/T3) with transport delay ring buffer, fresh-state
    proprioception, and interference-triggered conditional gating.
  - `MetaPhase 3.0`: Substrate-conditioned meta-plasticity (R1_backprop,
    R2_fast_delta, R3_three_factor, R5_frozen) + E/I disinhibitory gating.

Compares 6 controllers across 15 independent seeds and full delay grids under
NON-STATIONARY mid-episode plant perturbations (aerodynamic/mass shift + external
disturbance + delay stress):
  1. C1_Static_Connectome    (Lappalainen/Shiu Nature 2024: static open/delayed weights)
  2. C2_Delayed_BP           (Dohare Nature 2024: delayed obs + online backprop)
  3. C3_Naive_Bio_Mimic      (Kudithipudi Nature 2025: Dale's Law + local 3-factor, no silicon fast-delta)
  4. C4_Fixed_Fresh_Gate     (m2a-bridge static best: fresh state + conditional gate, frozen weights)
  5. C5_Ungated_MetaPlastic  (Ablation: online meta-plasticity WITHOUT interference gating)
  6. C6_MetaPhase3_BrainSilicon (Unified: fresh-state + interference gating + autonomous meta-plasticity)
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# 1. Exact Fly Visuomotor Steering Physics (m2a-bridge Equations 1-10)
# ---------------------------------------------------------------------------

def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def sigmoidal_turn(t: float, t_onset: float, amplitude_rad: float, slope: float = 30.0) -> Tuple[float, float]:
    """Deterministic sigmoidal stimulus angle and angular velocity."""
    x = slope * (t - t_onset)
    x = max(-40.0, min(40.0, x))
    s = 1.0 / (1.0 + math.exp(-x))
    theta = amplitude_rad * s
    theta_dot = amplitude_rad * slope * s * (1.0 - s)
    return theta, theta_dot


def bar_torque_drive(error: float, theta_dot_rel: float, p_gain: float, v_gain: float) -> float:
    """Equations (4)-(5): P(error) + (theta_bar_dot - omega) * V(error), clip mode."""
    p_term = p_gain * math.sin(error)
    fv = max(0.0, 20.0 - 2.0 * (error * error))
    v_term = v_gain * fv * theta_dot_rel
    return p_term + v_term


@dataclass
class FlyPlantParams:
    inertia: float = 5.0e-13        # I (kg m^2)
    drag: float = 1.0e-11           # beta (N m s)
    p_gain: float = 10.0e-11        # 1e-10 N m
    v_gain: float = 1.0e-12         # N m s
    k_opto: float = 5.0e-11         # N m s
    tau_bar: float = 0.02           # s
    tau_opto: float = 0.02          # s
    g_th: float = 1.5e-11           # 0.15 * p_gain
    f_gain: float = 1.0             # fresh-state goal gain
    tau_goal: float = 0.06          # s
    noise_std: float = 1.0e-13      # N m
    dt: float = 5.0e-4              # 0.5 ms integration step (stable & fast)


class OnlinePlasticAdapter:
    """Lightweight neural residual controller supporting R1_BP, R2_FastDelta, R3_3Factor, NaiveDale, and MetaPhase3."""

    def __init__(self, in_dim: int, hidden_dim: int, seed: int, dale_law: bool = False) -> None:
        rng = np.random.default_rng(seed)
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.dale_law = dale_law

        # Fixed random/connectome input projection (or slow layer)
        self.W1 = rng.normal(0.0, 1.0 / math.sqrt(in_dim), size=(hidden_dim, in_dim))
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        # Slow output weights
        self.W2 = rng.normal(0.0, 0.05 / math.sqrt(hidden_dim), size=(hidden_dim,))
        # Fast-weight associative residual (R2_fast_delta)
        self.W_fast = np.zeros(hidden_dim, dtype=np.float64)
        # Local eligibility trace (R3_three_factor)
        self.E_trace = np.zeros(hidden_dim, dtype=np.float64)

        # Dale's Law signs: 80% excitatory (+1), 20% inhibitory (-1)
        self.dale_signs = np.ones(hidden_dim, dtype=np.float64)
        self.dale_signs[int(0.8 * hidden_dim):] = -1.0
        if self.dale_law:
            self.W2 = np.abs(self.W2) * self.dale_signs

        # 3D cortical coordinates for bio wiring cost
        self.dist_3d = rng.uniform(0.1, 1.5, size=(hidden_dim,))
        self.last_h = np.zeros(hidden_dim, dtype=np.float64)
        self.last_u = 0.0
        self.err_ema = 0.0
        self.active_rule = "R5_frozen"

    def forward(self, x: np.ndarray, use_fast: bool = True) -> float:
        z = self.W1 @ x + self.b1
        h = np.tanh(z)
        h_norm = h / (np.linalg.norm(h) + 1e-6)
        self.last_h = h_norm
        w_eff = self.W2 + (self.W_fast if use_fast else 0.0)
        if self.dale_law:
            # Hard Dale's Law projection destroys flexible sign flips on silicon
            w_eff = np.maximum(0.0, w_eff * self.dale_signs) * self.dale_signs
        u = float(np.dot(w_eff, h_norm))
        self.last_u = u
        return u

    def update_bp(self, error_signal: float, lr: float = 0.03) -> None:
        """Online gradient descent on slow weights W2 (and W1 via backprop)."""
        # error_signal = desired_u - u_applied (bounded for stability)
        e = float(np.clip(error_signal, -2.0, 2.0))
        self.W2 += lr * e * self.last_h - 1e-4 * self.W2
        self.W2 = np.clip(self.W2, -3.0, 3.0)
        self.active_rule = "R1_backprop"

    def update_fast_delta(self, error_signal: float, lr: float = 0.18, decay: float = 0.996) -> None:
        """Online rank-1 Delta-Rule fast weights (rapid drift & torque compensation)."""
        e = float(np.clip(error_signal, -2.5, 2.5))
        self.W_fast = decay * self.W_fast + lr * e * self.last_h
        self.W_fast = np.clip(self.W_fast, -4.0, 4.0)
        self.active_rule = "R2_fast_delta"

    def update_three_factor(self, reward_mod: float, lr: float = 0.04, trace_decay: float = 0.92) -> None:
        """Local Hebbian eligibility trace gated by scalar neuromodulator."""
        self.E_trace = trace_decay * self.E_trace + (1.0 - trace_decay) * (self.last_u * self.last_h)
        m = float(np.clip(reward_mod, -1.5, 1.5))
        self.W2 += lr * m * self.E_trace - 1e-4 * self.W2
        if self.dale_law:
            self.W2 = np.maximum(0.0, self.W2 * self.dale_signs) * self.dale_signs
        self.W2 = np.clip(self.W2, -3.0, 3.0)
        self.active_rule = "R3_three_factor"

    def step_cost(self, substrate: str) -> float:
        """Compute per-step silicon or biological plasticity cost."""
        if substrate == "silicon":
            costs = {
                "R1_backprop": 0.42,
                "R2_fast_delta": 0.28,
                "R3_three_factor": 0.24,
                "R5_frozen": 0.12,
            }
            return costs[self.active_rule]
        else:
            base = {
                "R1_backprop": 1.20,  # 0.35 metabolic + 0.85 non-local weight-transport penalty
                "R2_fast_delta": 0.22,
                "R3_three_factor": 0.16,
                "R5_frozen": 0.05,
            }[self.active_rule]
            w_eff = np.abs(self.W2 + self.W_fast)
            wiring = 0.18 * float(np.mean(self.dist_3d * w_eff))
            firing = 0.10 * float(np.mean(np.abs(self.last_h)))
            return base + wiring + firing


def run_fly_episode(
    controller_name: str,
    delay_ms: float,
    seed: int,
    nonstationary: bool = True,
    total_time: float = 7.5,
) -> Dict[str, Any]:
    """Run one closed-loop fly steering episode under delay + optional mid-flight plant shift."""
    p = FlyPlantParams()
    rng = np.random.default_rng(seed)
    n_steps = int(round(total_time / p.dt))
    delay_steps = max(0, int(round((delay_ms * 1e-3) / p.dt)))

    # Ring buffer for delayed visual variables: (theta_bar, theta_bar_dot, theta_grat_dot, psi, omega)
    buf_len = max(1, delay_steps + 2)
    ring = np.zeros((buf_len, 5), dtype=np.float64)
    buf_idx = 0

    psi = 0.0
    omega = 0.0
    F_bar = 0.0
    F_grating = 0.0

    # Neural adapter (for adaptive controllers)
    is_dale = controller_name == "C3_Naive_Bio_Mimic"
    adapter = OnlinePlasticAdapter(in_dim=5, hidden_dim=24, seed=seed + 1000, dale_law=is_dale)

    failed = False
    fail_time = total_time
    sq_err_sum = 0.0
    post_shift_sq_err = 0.0
    post_shift_count = 0
    osc_energy = 0.0
    cost_silicon_sum = 0.0
    cost_bio_sum = 0.0
    rule_counts = {"R1_backprop": 0, "R2_fast_delta": 0, "R3_three_factor": 0, "R5_frozen": 0}
    gate_active_steps = 0

    # Stimulus events (exact m2a-bridge 60 deg bar + -30 deg grating, plus Stage 2 & 3 shifts)
    bar_amp1 = math.radians(60.0)
    grat_amp1 = math.radians(-30.0)
    bar_amp2 = math.radians(-50.0)  # Stage 2 reversal at t=3.0s
    grat_amp2 = math.radians(40.0)

    prev_err_abs = 0.0
    t_shift = 3.0

    for step in range(n_steps):
        t = step * p.dt

        # Target & grating trajectories
        tb1, tb1_dot = sigmoidal_turn(t, 0.5, bar_amp1, slope=30.0)
        tg1, tg1_dot = sigmoidal_turn(t, 0.75, grat_amp1, slope=30.0)
        if nonstationary:
            tb2, tb2_dot = sigmoidal_turn(t, 3.5, bar_amp2, slope=25.0)
            tg2, tg2_dot = sigmoidal_turn(t, 3.75, grat_amp2, slope=25.0)
            theta_bar = tb1 + tb2
            theta_bar_dot = tb1_dot + tb2_dot
            theta_grat_dot = tg1_dot + tg2_dot
        else:
            theta_bar, theta_bar_dot, theta_grat_dot = tb1, tb1_dot, tg1_dot

        # Fresh-state instructed goal trajectory (Eq. 8)
        theta_goal = 0.0
        theta_goal_dot = 0.0
        if t > 0.5:
            e1 = math.exp(-(t - 0.5) / p.tau_goal)
            theta_goal += bar_amp1 * (1.0 - e1)
            theta_goal_dot += (bar_amp1 / p.tau_goal) * e1
        if nonstationary and t > 3.5:
            e2 = math.exp(-(t - 3.5) / p.tau_goal)
            theta_goal += bar_amp2 * (1.0 - e2)
            theta_goal_dot += (bar_amp2 / p.tau_goal) * e2

        # Mid-flight non-stationary plant damage / aerodynamic perturbation at t >= 3.0s
        beta_curr = p.drag
        inertia_curr = p.inertia
        ext_bias_torque = 0.0
        if nonstationary and t >= t_shift:
            # Aerodynamic drag drops 45% (underdamped!) + persistent crosswind torque bias
            beta_curr = 0.55 * p.drag
            inertia_curr = 1.35 * p.inertia
            ext_bias_torque = 4.2e-11 * (1.0 + 0.35 * math.sin(2.0 * math.pi * 0.4 * (t - t_shift)))
            # Wind gust impulse at t=5.0s
            if 5.0 <= t < 5.08:
                ext_bias_torque += 6.5e-11

        # Store current visual state in ring buffer and read delayed state
        ring[buf_idx] = (theta_bar, theta_bar_dot, theta_grat_dot, psi, omega)
        read_idx = (buf_idx - delay_steps) % buf_len
        tb_d, tb_dot_d, tg_dot_d, psi_d, omega_d = ring[read_idx]
        buf_idx = (buf_idx + 1) % buf_len

        # Delayed bar feedback (Eqs. 3-6)
        err_d = wrap_angle(tb_d - psi_d)
        F_feedback = bar_torque_drive(err_d, tb_dot_d - omega_d, p.p_gain, p.v_gain)

        # Fresh-state goal torque (Eq. 9)
        err_fresh = wrap_angle(theta_goal - psi)
        F_goal = bar_torque_drive(err_fresh, theta_goal_dot - omega, p.p_gain, p.v_gain)

        # Controller-specific pathways, gating, and online plasticity
        use_fresh = controller_name in (
            "C4_Fixed_Fresh_Gate",
            "C5_Ungated_MetaPlastic",
            "C6_MetaPhase3_BrainSilicon",
        )
        use_gate = controller_name in (
            "C4_Fixed_Fresh_Gate",
            "C6_MetaPhase3_BrainSilicon",
        )

        # Bar torque ODE (Eq. 10)
        bar_drive_total = F_feedback + (p.f_gain * F_goal if use_fresh else 0.0)
        dF_bar = (-F_bar + bar_drive_total) / p.tau_bar

        # Interference-triggered conditional gate: suppress delayed grating when bar+goal active
        gate_closed = False
        if use_gate and abs(F_bar + p.f_gain * F_goal) > p.g_th:
            gate_closed = True
            gate_active_steps += 1
        k_opto_eff = 0.0 if gate_closed else p.k_opto

        # Delayed grating pathway (Eq. 7)
        dF_grating = (-F_grating + (tg_dot_d - omega_d) * k_opto_eff) / p.tau_opto

        # Neural adaptive residual torque F_adapt (scaled to p.p_gain = 1e-10 N m)
        F_adapt = 0.0
        if controller_name == "C1_Static_Connectome":
            adapter.active_rule = "R5_frozen"
            F_adapt = 0.0

        elif controller_name == "C2_Delayed_BP":
            # Delayed observations only + online BP (updated every 4 steps = 2 ms)
            feat = np.array([
                err_d,
                np.clip(omega_d / 10.0, -3.0, 3.0),
                tb_dot_d / 5.0,
                F_bar / p.p_gain,
                1.0,
            ])
            u_norm = adapter.forward(feat, use_fast=False)
            F_adapt = p.p_gain * np.clip(u_norm, -1.5, 1.5)
            if step % 4 == 0:
                # Target torque signal from delayed error + delayed damping
                target_u = 1.2 * err_d - 0.15 * omega_d
                adapter.update_bp(target_u - u_norm, lr=0.025)

        elif controller_name == "C3_Naive_Bio_Mimic":
            # Naive bio mimicry: Dale's Law + local 3-factor on delayed sensory input (no silicon fast-delta, no fresh gate)
            feat = np.array([
                err_d,
                np.clip(omega_d / 10.0, -3.0, 3.0),
                tb_dot_d / 5.0,
                F_bar / p.p_gain,
                1.0,
            ])
            u_norm = adapter.forward(feat, use_fast=False)
            F_adapt = p.p_gain * np.clip(u_norm, -1.5, 1.5)
            if step % 4 == 0:
                curr_err_abs = abs(err_d)
                reward_mod = (prev_err_abs - curr_err_abs) * 10.0 - 0.1 * curr_err_abs
                adapter.update_three_factor(reward_mod, lr=0.05)
                prev_err_abs = curr_err_abs

        elif controller_name == "C4_Fixed_Fresh_Gate":
            adapter.active_rule = "R5_frozen"
            F_adapt = 0.0

        elif controller_name in ("C5_Ungated_MetaPlastic", "C6_MetaPhase3_BrainSilicon"):
            # Fresh proprioceptive feature vector
            feat = np.array([
                err_fresh,
                np.clip(omega / 10.0, -3.0, 3.0),
                theta_goal_dot / 5.0,
                F_bar / p.p_gain,
                1.0,
            ])
            # Autonomous MetaPhase 3.0 rule switching based on online free-energy / error surprise
            err_mag = abs(err_fresh)
            adapter.err_ema = 0.98 * adapter.err_ema + 0.02 * err_mag

            # Compute output using fast weights + slow weights
            u_norm = adapter.forward(feat, use_fast=True)
            # E/I disinhibitory gain control: damp residual if angular velocity spikes
            ei_gain = 1.0 / (1.0 + 0.04 * abs(omega))
            F_adapt = p.p_gain * ei_gain * np.clip(u_norm, -2.0, 2.0)

            if step % 4 == 0:
                # Autonomous rule selection:
                #   High error / drift -> R2_fast_delta (rapid torque/bias cancellation)
                #   Moderate residual -> R3_three_factor (low-energy consolidation)
                #   Settled (< 0.03 rad) -> R5_frozen (zero plasticity cost, zero drift)
                if err_mag > 0.06 or adapter.err_ema > 0.05:
                    # Residual torque needed to cancel plant mismatch & bias
                    desired_u = 1.6 * err_fresh + 0.25 * (theta_goal_dot - omega)
                    adapter.update_fast_delta(desired_u - u_norm, lr=0.22, decay=0.997)
                elif err_mag > 0.02:
                    reward_mod = (prev_err_abs - err_mag) * 15.0
                    adapter.update_three_factor(reward_mod, lr=0.03)
                else:
                    adapter.active_rule = "R5_frozen"
                prev_err_abs = err_mag

        # Track costs & rule usage
        rule_counts[adapter.active_rule] += 1
        cost_silicon_sum += adapter.step_cost("silicon")
        cost_bio_sum += adapter.step_cost("bio")

        # Integrate plant (forward Euler)
        noise = rng.normal(0.0, p.noise_std)
        domega = (-beta_curr * omega + F_bar + F_grating + F_adapt + ext_bias_torque + noise) / inertia_curr
        psi = psi + p.dt * omega
        omega = omega + p.dt * domega
        F_bar = F_bar + p.dt * dF_bar
        F_grating = F_grating + p.dt * dF_grating

        # Exact m2a-bridge failure criterion: |psi| > 2*pi or |omega| > 100 rad/s or non-finite
        if (not math.isfinite(psi)) or (not math.isfinite(omega)) or abs(psi) > 2.0 * math.pi or abs(omega) > 100.0:
            failed = True
            fail_time = t
            break

        true_err = wrap_angle(theta_bar - psi)
        sq_err_sum += true_err * true_err
        osc_energy += (omega * omega) * p.dt
        if t >= t_shift:
            post_shift_sq_err += true_err * true_err
            post_shift_count += 1

    steps_done = max(1, step + 1)
    rmse = math.sqrt(sq_err_sum / steps_done) if not failed else 3.5
    post_rmse = math.sqrt(post_shift_sq_err / max(1, post_shift_count)) if (not failed and post_shift_count > 0) else 3.5
    mean_c_sil = cost_silicon_sum / steps_done
    mean_c_bio = cost_bio_sum / steps_done
    instab = min(5.0, osc_energy / 50.0) if not failed else 5.0

    # Unified system utility U = -normalized_error - 0.15 * C_S - 0.08 * R_instab - 2.0 * I(failed)
    u_silicon = -rmse - 0.15 * mean_c_sil - 0.08 * instab - (2.0 if failed else 0.0)
    u_bio = -rmse - 0.15 * mean_c_bio - 0.08 * instab - (2.0 if failed else 0.0)

    return {
        "failed": failed,
        "fail_time": fail_time,
        "rmse": float(rmse),
        "post_shift_rmse": float(post_rmse),
        "instab": float(instab),
        "u_silicon": float(u_silicon),
        "u_bio": float(u_bio),
        "gate_frac": float(gate_active_steps / steps_done),
        "rule_fracs": {k: v / steps_done for k, v in rule_counts.items()},
    }


# ---------------------------------------------------------------------------
# 2. Non-Stationary Delayed Cart-Pole (m2a-bridge T1/T3)
# ---------------------------------------------------------------------------

def run_cartpole_episode(
    controller_name: str,
    delay_ms: float,
    seed: int,
    nonstationary: bool = True,
    total_time: float = 8.0,
) -> Dict[str, Any]:
    """Nonlinear cart-pole with sensory delay, mid-episode mass/gravity shift, and impulse at t=2.5s."""
    rng = np.random.default_rng(seed)
    dt = 0.005  # 5 ms step
    n_steps = int(round(total_time / dt))
    delay_steps = max(0, int(round((delay_ms * 1e-3) / dt)))

    buf_len = max(1, delay_steps + 2)
    ring = np.zeros((buf_len, 4), dtype=np.float64)
    buf_idx = 0

    # State: [x, x_dot, theta, theta_dot]
    x = 0.0
    x_dot = 0.0
    theta = rng.normal(0.0, 0.04)
    theta_dot = 0.0

    # LQR-like baseline gains for nominal plant (m_c=1.0, m_p=0.1, l=0.5, g=9.81)
    K_lqr = np.array([-1.0, -1.8, -28.0, -6.5], dtype=np.float64)

    is_dale = controller_name == "C3_Naive_Bio_Mimic"
    adapter = OnlinePlasticAdapter(in_dim=5, hidden_dim=24, seed=seed + 2000, dale_law=is_dale)

    failed = False
    fail_time = total_time
    sq_err_sum = 0.0
    post_shift_sq_err = 0.0
    post_shift_count = 0
    osc_energy = 0.0
    cost_sil_sum = 0.0
    cost_bio_sum = 0.0
    prev_err_abs = abs(theta)
    t_shift = 3.5

    for step in range(n_steps):
        t = step * dt

        # Non-stationary moving reference (T3) + mid-episode plant shift
        x_ref = 0.35 * math.sin(0.6 * t) if nonstationary else 0.0
        m_c = 1.0
        m_p = 0.1
        l_pole = 0.5
        g = 9.81
        wind_force = 0.0
        if nonstationary and t >= t_shift:
            # Pole becomes heavier & shorter (faster instability) + persistent lateral wind force
            m_p = 0.22
            l_pole = 0.38
            wind_force = 2.6 + 0.8 * math.sin(1.5 * (t - t_shift))

        # Fixed impulse at 2.5s (m2a-bridge protocol) and 5.5s
        if 2.5 <= t < 2.53:
            wind_force += 5.5
        if nonstationary and 5.5 <= t < 5.53:
            wind_force -= 6.0

        # Push current state into delay ring buffer
        ring[buf_idx] = (x - x_ref, x_dot, theta, theta_dot)
        read_idx = (buf_idx - delay_steps) % buf_len
        s_delayed = ring[read_idx].copy()
        buf_idx = (buf_idx + 1) % buf_len

        s_fresh = np.array([x - x_ref, x_dot, theta, theta_dot], dtype=np.float64)

        # Base LQR + delayed-pathway disturbance term (mirrors m2a-bridge F+ ungated delayed pathway)
        u_delayed_path = float(-np.dot(K_lqr, s_delayed))
        u_fresh_path = float(-np.dot(K_lqr, s_fresh))

        use_fresh = controller_name in (
            "C4_Fixed_Fresh_Gate",
            "C5_Ungated_MetaPlastic",
            "C6_MetaPhase3_BrainSilicon",
        )
        use_gate = controller_name in (
            "C4_Fixed_Fresh_Gate",
            "C6_MetaPhase3_BrainSilicon",
        )

        # Interference-triggered conditional gate: when fresh pole error or velocity is active, gate out delayed path
        if use_fresh:
            gate_closed = use_gate and (abs(theta) > 0.025 or abs(theta_dot) > 0.08)
            # Without gate (C5), delayed pathway leaks into actuator (m2a-bridge F+ interference)
            u_base = u_fresh_path + (0.0 if gate_closed else 0.45 * u_delayed_path)
        else:
            u_base = u_delayed_path

        u_adapt = 0.0
        if controller_name == "C1_Static_Connectome":
            adapter.active_rule = "R5_frozen"

        elif controller_name == "C2_Delayed_BP":
            feat = np.array([s_delayed[0], s_delayed[1], s_delayed[2] * 3.0, s_delayed[3], 1.0])
            u_norm = adapter.forward(feat, use_fast=False)
            u_adapt = 8.0 * np.clip(u_norm, -1.5, 1.5)
            target_u = np.clip((3.0 * s_delayed[2] + 0.8 * s_delayed[3]), -1.5, 1.5)
            adapter.update_bp(target_u - u_norm, lr=0.02)

        elif controller_name == "C3_Naive_Bio_Mimic":
            feat = np.array([s_delayed[0], s_delayed[1], s_delayed[2] * 3.0, s_delayed[3], 1.0])
            u_norm = adapter.forward(feat, use_fast=False)
            u_adapt = 8.0 * np.clip(u_norm, -1.5, 1.5)
            curr_err = abs(s_delayed[2]) + 0.1 * abs(s_delayed[0])
            adapter.update_three_factor((prev_err_abs - curr_err) * 8.0, lr=0.04)
            prev_err_abs = curr_err

        elif controller_name == "C4_Fixed_Fresh_Gate":
            adapter.active_rule = "R5_frozen"

        elif controller_name in ("C5_Ungated_MetaPlastic", "C6_MetaPhase3_BrainSilicon"):
            feat = np.array([s_fresh[0], s_fresh[1], s_fresh[2] * 3.0, s_fresh[3], 1.0])
            err_mag = abs(theta) + 0.15 * abs(x - x_ref)
            adapter.err_ema = 0.96 * adapter.err_ema + 0.04 * err_mag
            u_norm = adapter.forward(feat, use_fast=True)
            ei_gain = 1.0 / (1.0 + 0.08 * abs(theta_dot))
            u_adapt = 10.0 * ei_gain * np.clip(u_norm, -2.0, 2.0)

            if err_mag > 0.045 or adapter.err_ema > 0.04:
                # Fast-delta cancels unknown lateral wind force & pole mass shift
                desired_u = np.clip(1.8 * theta + 0.45 * theta_dot + 0.25 * (x - x_ref) + 0.2 * x_dot, -2.0, 2.0)
                adapter.update_fast_delta(desired_u - u_norm, lr=0.18, decay=0.996)
            elif err_mag > 0.018:
                adapter.update_three_factor((prev_err_abs - err_mag) * 12.0, lr=0.025)
            else:
                adapter.active_rule = "R5_frozen"
            prev_err_abs = err_mag

        cost_sil_sum += adapter.step_cost("silicon")
        cost_bio_sum += adapter.step_cost("bio")

        force = float(np.clip(u_base + u_adapt, -30.0, 30.0)) + wind_force + rng.normal(0.0, 0.15)

        # Standard nonlinear cart-pole ODE
        sin_t = math.sin(theta)
        cos_t = math.cos(theta)
        total_m = m_c + m_p
        temp = (force + m_p * l_pole * theta_dot * theta_dot * sin_t) / total_m
        theta_acc = (g * sin_t - cos_t * temp) / (l_pole * (4.0 / 3.0 - m_p * cos_t * cos_t / total_m))
        x_acc = temp - m_p * l_pole * theta_acc * cos_t / total_m

        x += dt * x_dot
        x_dot += dt * x_acc
        theta += dt * theta_dot
        theta_dot += dt * theta_acc

        if (not math.isfinite(theta)) or abs(theta) > 0.65 or abs(x) > 3.0:
            failed = True
            fail_time = t
            break

        err_val = theta * theta + 0.15 * (x - x_ref) ** 2
        sq_err_sum += err_val
        osc_energy += (theta_dot * theta_dot) * dt
        if t >= t_shift:
            post_shift_sq_err += err_val
            post_shift_count += 1

    steps_done = max(1, step + 1)
    rmse = math.sqrt(sq_err_sum / steps_done) if not failed else 1.5
    post_rmse = math.sqrt(post_shift_sq_err / max(1, post_shift_count)) if (not failed and post_shift_count > 0) else 1.5
    mean_c_sil = cost_sil_sum / steps_done
    mean_c_bio = cost_bio_sum / steps_done
    instab = min(5.0, osc_energy / 10.0) if not failed else 5.0

    u_silicon = -rmse - 0.15 * mean_c_sil - 0.08 * instab - (2.0 if failed else 0.0)
    u_bio = -rmse - 0.15 * mean_c_bio - 0.08 * instab - (2.0 if failed else 0.0)

    return {
        "failed": failed,
        "fail_time": fail_time,
        "rmse": float(rmse),
        "post_shift_rmse": float(post_rmse),
        "instab": float(instab),
        "u_silicon": float(u_silicon),
        "u_bio": float(u_bio),
    }


CONTROLLERS = [
    "C1_Static_Connectome",
    "C2_Delayed_BP",
    "C3_Naive_Bio_Mimic",
    "C4_Fixed_Fresh_Gate",
    "C5_Ungated_MetaPlastic",
    "C6_MetaPhase3_BrainSilicon",
]


def run_benchmark_suite(n_seeds: int = 15, out_path: str = "results_v3/delayed_control_bridge.json") -> Dict[str, Any]:
    t0 = time.time()
    fly_delays = [0, 50, 100, 150, 200, 300, 400, 500]
    cp_delays = [0, 50, 100, 150, 200, 300]
    seeds = list(range(100, 100 + n_seeds))  # Fresh pre-registered seeds

    results: Dict[str, Any] = {
        "meta": {
            "n_seeds": n_seeds,
            "seeds": seeds,
            "fly_delays_ms": fly_delays,
            "cartpole_delays_ms": cp_delays,
            "controllers": CONTROLLERS,
        },
        "fly": {},
        "cartpole": {},
        "stats": {},
    }

    print(f"[Phase 1] Running Fly Steering ({len(fly_delays)} delays x {len(CONTROLLERS)} controllers x {n_seeds} seeds)...")
    for ctrl in CONTROLLERS:
        results["fly"][ctrl] = {}
        for d in fly_delays:
            runs = [run_fly_episode(ctrl, d, s, nonstationary=True) for s in seeds]
            surv = 1.0 - float(np.mean([r["failed"] for r in runs]))
            results["fly"][ctrl][str(d)] = {
                "survival_rate": surv,
                "rmse_mean": float(np.mean([r["rmse"] for r in runs])),
                "rmse_std": float(np.std([r["rmse"] for r in runs])),
                "post_rmse_mean": float(np.mean([r["post_shift_rmse"] for r in runs])),
                "u_silicon_mean": float(np.mean([r["u_silicon"] for r in runs])),
                "u_bio_mean": float(np.mean([r["u_bio"] for r in runs])),
                "per_seed_u_sil": [r["u_silicon"] for r in runs],
                "per_seed_u_bio": [r["u_bio"] for r in runs],
                "per_seed_post_rmse": [r["post_shift_rmse"] for r in runs],
                "per_seed_failed": [int(r["failed"]) for r in runs],
            }

    print(f"[Phase 1] Running Delayed Cart-Pole ({len(cp_delays)} delays x {len(CONTROLLERS)} controllers x {n_seeds} seeds)...")
    for ctrl in CONTROLLERS:
        results["cartpole"][ctrl] = {}
        for d in cp_delays:
            runs = [run_cartpole_episode(ctrl, d, s, nonstationary=True) for s in seeds]
            surv = 1.0 - float(np.mean([r["failed"] for r in runs]))
            results["cartpole"][ctrl][str(d)] = {
                "survival_rate": surv,
                "rmse_mean": float(np.mean([r["rmse"] for r in runs])),
                "rmse_std": float(np.std([r["rmse"] for r in runs])),
                "post_rmse_mean": float(np.mean([r["post_shift_rmse"] for r in runs])),
                "u_silicon_mean": float(np.mean([r["u_silicon"] for r in runs])),
                "u_bio_mean": float(np.mean([r["u_bio"] for r in runs])),
                "per_seed_u_sil": [r["u_silicon"] for r in runs],
                "per_seed_u_bio": [r["u_bio"] for r in runs],
                "per_seed_post_rmse": [r["post_shift_rmse"] for r in runs],
                "per_seed_failed": [int(r["failed"]) for r in runs],
            }

    # Paired statistical tests across all delays (seed-averaged across the delay grid)
    for env_key, d_list in [("fly", fly_delays), ("cartpole", cp_delays)]:
        env_stats = {}
        c6_sil = np.mean([results[env_key]["C6_MetaPhase3_BrainSilicon"][str(d)]["per_seed_u_sil"] for d in d_list], axis=0)
        c6_bio = np.mean([results[env_key]["C6_MetaPhase3_BrainSilicon"][str(d)]["per_seed_u_bio"] for d in d_list], axis=0)
        c6_prmse = np.mean([results[env_key]["C6_MetaPhase3_BrainSilicon"][str(d)]["per_seed_post_rmse"] for d in d_list], axis=0)

        pvals_raw = []
        comp_keys = []
        for base_ctrl in CONTROLLERS[:-1]:
            b_sil = np.mean([results[env_key][base_ctrl][str(d)]["per_seed_u_sil"] for d in d_list], axis=0)
            b_bio = np.mean([results[env_key][base_ctrl][str(d)]["per_seed_u_bio"] for d in d_list], axis=0)
            b_prmse = np.mean([results[env_key][base_ctrl][str(d)]["per_seed_post_rmse"] for d in d_list], axis=0)

            diff_sil = c6_sil - b_sil
            diff_bio = c6_bio - b_bio
            t_sil, p_sil = stats.ttest_rel(c6_sil, b_sil)
            t_bio, p_bio = stats.ttest_rel(c6_bio, b_bio)
            try:
                _, w_sil = stats.wilcoxon(diff_sil)
            except ValueError:
                w_sil = 1.0
            try:
                _, w_bio = stats.wilcoxon(diff_bio)
            except ValueError:
                w_bio = 1.0

            env_stats[f"C6_vs_{base_ctrl}"] = {
                "delta_u_silicon": float(np.mean(diff_sil)),
                "wins_silicon": int(np.sum(diff_sil > 0)),
                "t_p_silicon": float(p_sil),
                "wilcoxon_p_silicon": float(w_sil),
                "delta_u_bio": float(np.mean(diff_bio)),
                "wins_bio": int(np.sum(diff_bio > 0)),
                "t_p_bio": float(p_bio),
                "wilcoxon_p_bio": float(w_bio),
                "post_rmse_reduction": float(np.mean(b_prmse - c6_prmse)),
            }
            pvals_raw.append(p_sil)
            comp_keys.append(f"C6_vs_{base_ctrl}")

        # Holm-Bonferroni correction across the 5 silicon comparisons
        order = np.argsort(pvals_raw)
        m = len(pvals_raw)
        holm = np.zeros(m)
        running_max = 0.0
        for rank, idx in enumerate(order):
            adj = min(1.0, pvals_raw[idx] * (m - rank))
            running_max = max(running_max, adj)
            holm[idx] = running_max
        for idx, k in enumerate(comp_keys):
            env_stats[k]["holm_p_silicon"] = float(holm[idx])

        results["stats"][env_key] = env_stats

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    elapsed = time.time() - t0
    print(f"[Phase 1] Completed in {elapsed:.1f}s -> saved to {out_path}")

    # Concise summary printout
    for env_key, d_list in [("fly", fly_delays), ("cartpole", cp_delays)]:
        print(f"\n=== {env_key.upper()} SUMMARY (mean across {len(d_list)} delays, n={n_seeds} seeds) ===")
        for ctrl in CONTROLLERS:
            surv = np.mean([results[env_key][ctrl][str(d)]["survival_rate"] for d in d_list])
            prmse = np.mean([results[env_key][ctrl][str(d)]["post_rmse_mean"] for d in d_list])
            usil = np.mean([results[env_key][ctrl][str(d)]["u_silicon_mean"] for d in d_list])
            ubio = np.mean([results[env_key][ctrl][str(d)]["u_bio_mean"] for d in d_list])
            print(f"  {ctrl:28s} | Surv={surv*100:5.1f}% | PostShift-RMSE={prmse:.4f} | U_sil={usil:+.4f} | U_bio={ubio:+.4f}")
        print("  Paired Tests (C6_MetaPhase3_BrainSilicon vs baselines):")
        for k, v in results["stats"][env_key].items():
            print(f"    {k:34s} | dU_sil={v['delta_u_silicon']:+.4f} ({v['wins_silicon']}/{n_seeds}, Holm p={v['holm_p_silicon']:.2e}) | dU_bio={v['delta_u_bio']:+.4f} (p={v['t_p_bio']:.2e})")

    return results


if __name__ == "__main__":
    run_benchmark_suite(n_seeds=15)
