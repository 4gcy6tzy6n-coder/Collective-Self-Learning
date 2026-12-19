"""Resumable Head-to-Head Evaluation of 2024-2026 Frontier Baselines across All Remaining Suites.

Stages (`--stage rl | pde16 | pde32 | code_lm_speed | all`):
  - rl     : Contextual Bandit Reversal (600 eps x 3 seeds, CPU) + CartPole-v1 Polarity Flip (500 eps x 3 seeds, CPU)
  - pde16  : 2D Gray-Scott Reaction-Diffusion-Advection 16x16 (500 steps x 3 seeds, 10-step rollout)
  - pde32  : 2D Gray-Scott 32x32 ID + OOD1/OOD2 (600 steps x 2 seeds, 20-step rollout)
  - code_lm_speed : CUDA-only throughput benchmark (not mixed with MPS timings)

Saves atomically after every completed model into `results_gpu/frontier_2024_2026_baselines.json`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase.gpu_suite import (
    generate_2d_reaction_diffusion_pde,
    rollout_cartpole_dual,
    verify_vectorized_cartpole,
)
from metaphase.models import count_parameters
from metaphase.operators import RMSNorm
from metaphase.run_suite import rollout_contextual_rl
from metaphase.science_r2_suite import generate_2d_pde_params
from metaphase.trainer import (
    build_optimizer,
    get_device,
    measure_latency_ms,
    summarize_seeds,
    sync_device,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(ROOT_DIR, "results_gpu/frontier_2024_2026_baselines.json")
FRONTIER_FAMILIES = ["xLSTM", "Mamba2", "GatedDeltaNet", "DyT_Transformer", "MesaNet"]


def load_results() -> Dict[str, Any]:
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"seeds": [42, 101, 202]}


def save_results(data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    tmp = OUT_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, OUT_PATH)


# ==============================================================================
# PART 1: SPLIT-HEAD BIDIRECTIONAL SEQUENCE/SPATIAL BACKBONES FOR PDE 16x16 & 32x32
# ==============================================================================
class DynamicTanh(nn.Module):
    def __init__(self, d_model: int, init_alpha: float = 0.5) -> None:
        super().__init__()
        self.dyt_alpha = nn.Parameter(torch.ones(1) * init_alpha)
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * torch.tanh(self.dyt_alpha * x) + self.bias


class ShortConv1d(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 4, causal: bool = True) -> None:
        super().__init__()
        self.causal = causal
        self.k = kernel_size
        self.conv = nn.Conv1d(d_model, d_model, kernel_size, groups=d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        if self.causal:
            xt = F.pad(xt, (self.k - 1, 0))
        else:
            pl = (self.k - 1) // 2
            pr = self.k - 1 - pl
            xt = F.pad(xt, (pl, pr))
        return F.silu(self.conv(xt).transpose(1, 2))


def _causal_chunked_scan_split(fn, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, p1: torch.Tensor, p2: Optional[torch.Tensor], causal: bool) -> torch.Tensor:
    """For non-causal 2D PDEs, split heads equally (H//2 forward, H//2 flipped) matching MetaPhase operators."""
    if causal:
        return fn(q, k, v, p1) if p2 is None else fn(q, k, v, p1, p2)
    h2 = q.shape[1] // 2
    if p2 is None:
        yf = fn(q[:, :h2], k[:, :h2], v[:, :h2], p1[:, :h2])
        yb = fn(q[:, h2:].flip(2), k[:, h2:].flip(2), v[:, h2:].flip(2), p1[:, h2:].flip(2)).flip(2)
    else:
        yf = fn(q[:, :h2], k[:, :h2], v[:, :h2], p1[:, :h2], p2[:, :h2])
        yb = fn(q[:, h2:].flip(2), k[:, h2:].flip(2), v[:, h2:].flip(2), p1[:, h2:].flip(2), p2[:, h2:].flip(2)).flip(2)
    return torch.cat([yf, yb], dim=1)


class xLSTMSplitMixer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, causal: bool = True) -> None:
        super().__init__()
        self.d_model, self.n_heads, self.d_head, self.causal = d_model, n_heads, d_model // n_heads, causal
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.conv_k = ShortConv1d(d_model, causal=causal)
        self.igate = nn.Linear(d_model, n_heads)
        self.fgate = nn.Linear(d_model, n_heads)
        nn.init.constant_(self.fgate.bias, 2.0)
        self.ogate = nn.Linear(d_model, d_model)
        self.out_norm = RMSNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def _mlstm_parallel(self, q_: torch.Tensor, k_: torch.Tensor, v_: torch.Tensor, il_: torch.Tensor, fl_: torch.Tensor) -> torch.Tensor:
        b, h, t, d_h = q_.shape
        if t > 256 and t % 64 == 0:
            c = 64
            n_chunks = t // c
            qc_all = q_.view(b, h, n_chunks, c, d_h)
            kc_all = k_.view(b, h, n_chunks, c, d_h)
            vc_all = v_.view(b, h, n_chunks, c, d_h)
            il_all = il_.view(b, h, n_chunks, c)
            fl_all = fl_.view(b, h, n_chunks, c)
            tril = torch.tril(torch.ones(c, c, device=q_.device, dtype=torch.bool))
            C_st = torch.zeros(b, h, d_h, d_h, device=q_.device, dtype=q_.dtype)
            n_st = torch.zeros(b, h, d_h, device=q_.device, dtype=q_.dtype)
            m_st = torch.zeros(b, h, 1, device=q_.device, dtype=q_.dtype)
            outs: List[torch.Tensor] = []
            for idx in range(n_chunks):
                qc, kc, vc = qc_all[:, :, idx], kc_all[:, :, idx], vc_all[:, :, idx]
                ilc, flc = il_all[:, :, idx], fl_all[:, :, idx]
                f_cum = torch.cumsum(flc, dim=-1)
                log_d_masked = (f_cum.unsqueeze(-1) - f_cum.unsqueeze(-2) + ilc.unsqueeze(-2)).masked_fill(~tril, -1e9)
                m_intra = log_d_masked.max(dim=-1, keepdim=True).values
                if idx == 0:
                    m_t = m_intra.clamp(min=0.0)
                    scale_inter = torch.zeros_like(m_t)
                else:
                    m_inter = (f_cum + m_st).unsqueeze(-1)
                    m_t = torch.maximum(m_intra, m_inter).clamp(min=0.0)
                    scale_inter = torch.exp((m_inter - m_t).clamp(-60.0, 0.0))
                d_intra = torch.exp((log_d_masked - m_t).clamp(-60.0, 0.0)) * tril.to(q_.dtype)
                C_w = d_intra * torch.matmul(qc, kc.transpose(-1, -2))
                num = torch.matmul(C_w, vc) + scale_inter * torch.matmul(qc, C_st.transpose(-1, -2))
                den_dot = C_w.sum(dim=-1, keepdim=True) + scale_inter * torch.matmul(qc, n_st.unsqueeze(-1))
                den = torch.maximum(den_dot.abs(), torch.exp((-m_t).clamp(min=-60.0))).clamp(min=1e-3)
                outs.append(num / den)

                f_end = f_cum[:, :, -1:]
                log_d_end = f_end - f_cum + ilc
                m_end_intra = log_d_end.max(dim=-1, keepdim=True).values
                m_end_inter = m_st + f_end
                m_new = m_end_intra if idx == 0 else torch.maximum(m_end_intra, m_end_inter)
                w_chunk = torch.exp((log_d_end - m_new).clamp(-60.0, 0.0)).unsqueeze(-1)
                C_add = torch.matmul((w_chunk * vc).transpose(-1, -2), kc)
                n_add = (w_chunk * kc).sum(dim=2)
                if idx == 0:
                    C_st, n_st, m_st = C_add, n_add, m_new
                else:
                    dec_prev = torch.exp((m_end_inter - m_new).clamp(-60.0, 0.0))
                    C_st = dec_prev.unsqueeze(-1) * C_st + C_add
                    n_st = dec_prev * n_st + n_add
                    m_st = m_new
            return torch.cat(outs, dim=2)

        f_cum = torch.cumsum(fl_, dim=-1)
        log_d = f_cum.unsqueeze(-1) - f_cum.unsqueeze(-2) + il_.unsqueeze(-2)
        mask = torch.tril(torch.ones(t, t, device=q_.device, dtype=torch.bool))
        log_d_masked = log_d.masked_fill(~mask, -1e9)
        m_t = log_d_masked.max(dim=-1, keepdim=True).values.clamp(min=0.0)
        d_tilde = torch.exp((log_d_masked - m_t).clamp(max=0.0)) * mask.to(q_.dtype)
        C_w = d_tilde * torch.matmul(q_, k_.transpose(-1, -2))
        num = torch.matmul(C_w, v_)
        den = torch.maximum(C_w.sum(dim=-1, keepdim=True).abs(), torch.exp(-m_t)).clamp(min=1e-3)
        return num / den

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        k = self.conv_k(k)
        q_h = q.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        k_h = k.view(b, t, self.n_heads, self.d_head).transpose(1, 2) / math.sqrt(self.d_head)
        v_h = v.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        i_log = self.igate(x).transpose(1, 2).clamp(-10.0, 10.0)
        f_log = -F.softplus(-self.fgate(x).transpose(1, 2))
        y_h = _causal_chunked_scan_split(self._mlstm_parallel, q_h, k_h, v_h, i_log, f_log, self.causal)
        return self.out_proj(self.out_norm(y_h.transpose(1, 2).contiguous().view(b, t, d)) * torch.sigmoid(self.ogate(x)))


class Mamba2SplitMixer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, causal: bool = True) -> None:
        super().__init__()
        self.d_model, self.n_heads, self.d_head, self.causal = d_model, n_heads, d_model // n_heads, causal
        self.in_proj = nn.Linear(d_model, d_model * 4, bias=False)
        self.conv_x = ShortConv1d(d_model, causal=causal)
        self.conv_b = ShortConv1d(d_model, causal=causal)
        self.conv_c = ShortConv1d(d_model, causal=causal)
        self.dt_proj = nn.Linear(d_model, n_heads)
        self.A_log = nn.Parameter(torch.zeros(n_heads))
        self.D = nn.Parameter(torch.ones(n_heads))
        nn.init.constant_(self.dt_proj.bias, -1.5)
        self.out_norm = RMSNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def _ssd_dir(self, C_: torch.Tensor, B_: torch.Tensor, V_: torch.Tensor, a_: torch.Tensor) -> torch.Tensor:
        b, h, t, d_h = C_.shape
        scale = 1.0 / math.sqrt(self.d_head)
        if t > 256 and t % 64 == 0:
            c = 64
            n_chunks = t // c
            cc_all = C_.view(b, h, n_chunks, c, d_h)
            bc_all = B_.view(b, h, n_chunks, c, d_h)
            vc_all = V_.view(b, h, n_chunks, c, d_h)
            ac_all = a_.view(b, h, n_chunks, c)
            tril = torch.tril(torch.ones(c, c, device=C_.device, dtype=torch.bool))
            S = torch.zeros(b, h, d_h, d_h, device=C_.device, dtype=C_.dtype)
            outs: List[torch.Tensor] = []
            for idx in range(n_chunks):
                cc, bc, vc, ac = cc_all[:, :, idx], bc_all[:, :, idx], vc_all[:, :, idx], ac_all[:, :, idx]
                a_cum = torch.cumsum(ac, dim=-1)
                diff = a_cum.unsqueeze(-1) - a_cum.unsqueeze(-2)
                L_mat = torch.exp(diff.masked_fill(~tril, -1e9)) * tril.to(C_.dtype)
                y_intra = torch.matmul((torch.matmul(cc, bc.transpose(-1, -2)) * scale) * L_mat, vc)
                y_inter = (torch.exp(a_cum).unsqueeze(-1) * torch.matmul(cc, S.transpose(-1, -2))) * scale
                outs.append(y_intra + y_inter)
                end_dec = torch.exp(a_cum[:, :, -1:] - a_cum).unsqueeze(-1)
                S = torch.exp(a_cum[:, :, -1]).view(b, h, 1, 1) * S + torch.matmul((end_dec * vc).transpose(-1, -2), bc)
            return torch.cat(outs, dim=2)

        a_cum = torch.cumsum(a_, dim=-1)
        diff = a_cum.unsqueeze(-1) - a_cum.unsqueeze(-2)
        mask = torch.tril(torch.ones(t, t, device=C_.device, dtype=torch.bool))
        L_mat = torch.exp(diff.masked_fill(~mask, -1e9)) * mask.to(C_.dtype)
        return torch.matmul((torch.matmul(C_, B_.transpose(-1, -2)) * scale) * L_mat, V_)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        x_in, z, B_raw, C_raw = self.in_proj(x).chunk(4, dim=-1)
        x_c = self.conv_x(x_in).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        B_h = self.conv_b(B_raw).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        C_h = self.conv_c(C_raw).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        dt = F.softplus(self.dt_proj(x)).transpose(1, 2)
        a_step = -torch.exp(self.A_log).view(1, self.n_heads, 1) * dt
        y_h = _causal_chunked_scan_split(self._ssd_dir, C_h, B_h, x_c * dt.unsqueeze(-1), a_step, None, self.causal)
        y_h = y_h + self.D.view(1, self.n_heads, 1, 1) * x_c
        return self.out_proj(self.out_norm(y_h.transpose(1, 2).contiguous().view(b, t, d)) * F.silu(z))


class GatedDeltaNetSplitMixer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, causal: bool = True) -> None:
        super().__init__()
        self.d_model, self.n_heads, self.d_head, self.causal = d_model, n_heads, d_model // n_heads, causal
        self.qkvg = nn.Linear(d_model, d_model * 4, bias=False)
        self.conv_q = ShortConv1d(d_model, causal=causal)
        self.conv_k = ShortConv1d(d_model, causal=causal)
        self.alpha_proj = nn.Linear(d_model, n_heads)
        self.beta_proj = nn.Linear(d_model, n_heads)
        nn.init.constant_(self.alpha_proj.bias, 1.5)
        self.out_norm = RMSNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def _delta_scan(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        b, h, t, d_h = q.shape
        c = 16 if t % 16 == 0 else (8 if t % 8 == 0 else (4 if t % 4 == 0 else t))
        n_chunks = t // c
        q_c = q.view(b, h, n_chunks, c, d_h)
        k_c = k.view(b, h, n_chunks, c, d_h)
        v_c = v.view(b, h, n_chunks, c, d_h)
        a_c = alpha.view(b, h, n_chunks, c, 1)
        b_c = beta.view(b, h, n_chunks, c, 1)
        tril = torch.tril(torch.ones(c, c, device=q.device, dtype=torch.bool), diagonal=0)
        tril_strict = torch.tril(torch.ones(c, c, device=q.device, dtype=torch.bool), diagonal=-1)
        eye_c = torch.eye(c, device=q.device, dtype=q.dtype).view(1, 1, c, c)

        S = torch.zeros(b, h, d_h, d_h, device=q.device, dtype=q.dtype)
        outs: List[torch.Tensor] = []
        for idx in range(n_chunks):
            qc, kc, vc = q_c[:, :, idx], k_c[:, :, idx], v_c[:, :, idx]
            ac, bc = a_c[:, :, idx], b_c[:, :, idx]
            log_a = torch.log(ac.squeeze(-1).clamp(min=1e-4))
            g_cum = torch.cumsum(log_a, dim=-1)
            decay = torch.exp((g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).masked_fill(~tril, -1e9)) * tril.to(q.dtype)
            kb = bc * kc
            kk = torch.matmul(kb, kc.transpose(-1, -2)) * decay
            K = kk.masked_fill(~tril_strict, 0.0)
            K2 = torch.matmul(K, K)
            K4 = torch.matmul(K2, K2)
            T_inv = torch.matmul(torch.matmul(eye_c - K, eye_c + K2), eye_c + K4)
            if c > 8:
                T_inv = torch.matmul(T_inv, eye_c + torch.matmul(K4, K4))
            kS = torch.matmul(kc, S.transpose(-1, -2))
            w_eff = torch.matmul(T_inv, bc * vc - bc * (torch.exp(g_cum).unsqueeze(-1) * kS))
            y_inter = torch.exp(g_cum).unsqueeze(-1) * torch.matmul(qc, S.transpose(-1, -2))
            y_intra = torch.matmul(torch.matmul(qc, kc.transpose(-1, -2)) * decay, w_eff)
            outs.append(y_inter + y_intra)
            end_decay = torch.exp(g_cum[:, :, -1:] - g_cum).unsqueeze(-1)
            S = torch.exp(g_cum[:, :, -1]).view(b, h, 1, 1) * S + torch.matmul((end_decay * w_eff).transpose(-1, -2), kc)
        return torch.cat(outs, dim=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v, g = self.qkvg(x).chunk(4, dim=-1)
        q_h = F.normalize(self.conv_q(q).view(b, t, self.n_heads, self.d_head).transpose(1, 2), dim=-1)
        k_h = F.normalize(self.conv_k(k).view(b, t, self.n_heads, self.d_head).transpose(1, 2), dim=-1)
        v_h = v.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        alpha = torch.sigmoid(self.alpha_proj(x).transpose(1, 2))
        beta = torch.sigmoid(self.beta_proj(x).transpose(1, 2))
        y_h = _causal_chunked_scan_split(self._delta_scan, q_h, k_h, v_h, alpha, beta, self.causal)
        return self.out_proj(self.out_norm(y_h.transpose(1, 2).contiguous().view(b, t, d)) * F.silu(g))


class DyTAttentionMixer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, causal: bool = True) -> None:
        super().__init__()
        self.d_model, self.n_heads, self.d_head, self.causal = d_model, n_heads, d_model // n_heads, causal
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        return self.out_proj(y.transpose(1, 2).contiguous().view(b, t, d))


class MesaNetSplitMixer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, causal: bool = True) -> None:
        super().__init__()
        self.d_model, self.n_heads, self.d_head, self.causal = d_model, n_heads, d_model // n_heads, causal
        self.qkvg = nn.Linear(d_model, d_model * 4, bias=False)
        self.conv_q = ShortConv1d(d_model, causal=causal)
        self.conv_k = ShortConv1d(d_model, causal=causal)
        self.lam_proj = nn.Linear(d_model, n_heads)
        self.gam_proj = nn.Linear(d_model, n_heads)
        nn.init.constant_(self.lam_proj.bias, 2.0)
        nn.init.constant_(self.gam_proj.bias, 0.5)
        self.out_norm = RMSNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def _mesa_scan(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, lam: torch.Tensor, gam: torch.Tensor) -> torch.Tensor:
        b, h, t, d_h = q.shape
        c = 64 if (t >= 256 and t % 64 == 0) else (16 if t % 16 == 0 else (8 if t % 8 == 0 else (4 if t % 4 == 0 else t)))
        n_chunks = t // c
        H = torch.zeros(b, h, d_h, d_h, device=q.device, dtype=q.dtype)
        M = torch.zeros(b, h, d_h, d_h, device=q.device, dtype=q.dtype)
        tril = torch.tril(torch.ones(c, c, device=q.device, dtype=torch.bool), diagonal=0)
        q_c = q.view(b, h, n_chunks, c, d_h)
        k_c = k.view(b, h, n_chunks, c, d_h)
        v_c = v.view(b, h, n_chunks, c, d_h)
        l_c = lam.view(b, h, n_chunks, c)
        g_c = gam.view(b, h, n_chunks, c)
        outs: List[torch.Tensor] = []

        for idx in range(n_chunks):
            qc, kc, vc = q_c[:, :, idx], k_c[:, :, idx], v_c[:, :, idx]
            lc, gc = l_c[:, :, idx], g_c[:, :, idx]
            l_cum = torch.cumsum(torch.log(lc.clamp(min=1e-4)), dim=-1)
            d_pref = torch.exp(l_cum).unsqueeze(-1)
            decay = torch.exp((l_cum.unsqueeze(-1) - l_cum.unsqueeze(-2)).masked_fill(~tril, -1e9)) * tril.to(q.dtype)
            H_diag = H.diagonal(dim1=-2, dim2=-1).unsqueeze(2)
            inv_diag = 1.0 / (d_pref * H_diag + torch.matmul(decay, kc * kc) + gc.unsqueeze(-1)).clamp(min=1e-4)

            def _apply_A(P: torch.Tensor) -> torch.Tensor:
                base_p = d_pref * torch.matmul(P, H.transpose(-1, -2))
                kp = torch.matmul(P, kc.transpose(-1, -2)) * decay
                return base_p + torch.matmul(kp, kc) + gc.unsqueeze(-1) * P

            w = qc * inv_diag
            r = qc - _apply_A(w)
            z = r * inv_diag
            p = z
            rz = (r * z).sum(dim=-1, keepdim=True)
            for _ in range(3):
                Ap = _apply_A(p)
                al = rz / (p * Ap).sum(dim=-1, keepdim=True).clamp(min=1e-6)
                w = w + al * p
                r = r - al * Ap
                z = r * inv_diag
                rz_new = (r * z).sum(dim=-1, keepdim=True)
                p = z + (rz_new / rz.clamp(min=1e-6)) * p
                rz = rz_new

            kw = torch.matmul(w, kc.transpose(-1, -2)) * decay
            outs.append(d_pref * torch.matmul(w, M.transpose(-1, -2)) + torch.matmul(kw, vc))
            end_dec = torch.exp(l_cum[:, :, -1:] - l_cum).unsqueeze(-1)
            H = torch.exp(l_cum[:, :, -1]).view(b, h, 1, 1) * H + torch.matmul((end_dec * kc).transpose(-1, -2), kc)
            M = torch.exp(l_cum[:, :, -1]).view(b, h, 1, 1) * M + torch.matmul((end_dec * vc).transpose(-1, -2), kc)
        return torch.cat(outs, dim=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v, g = self.qkvg(x).chunk(4, dim=-1)
        q_h = F.normalize(self.conv_q(q).view(b, t, self.n_heads, self.d_head).transpose(1, 2), dim=-1)
        k_h = F.normalize(self.conv_k(k).view(b, t, self.n_heads, self.d_head).transpose(1, 2), dim=-1)
        v_h = v.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        lam = torch.sigmoid(self.lam_proj(x).transpose(1, 2))
        gam = F.softplus(self.gam_proj(x).transpose(1, 2)) + 0.05
        y_h = _causal_chunked_scan_split(self._mesa_scan, q_h, k_h, v_h, lam, gam, self.causal)
        return self.out_proj(self.out_norm(y_h.transpose(1, 2).contiguous().view(b, t, d)) * F.silu(g))


class FrontierLayerSplit(nn.Module):
    def __init__(self, family: str, d_model: int, n_heads: int, d_ff: int, causal: bool) -> None:
        super().__init__()
        norm_cls = DynamicTanh if family == "DyT_Transformer" else RMSNorm
        self.norm1 = norm_cls(d_model)
        cls_map = {
            "xLSTM": xLSTMSplitMixer,
            "Mamba2": Mamba2SplitMixer,
            "GatedDeltaNet": GatedDeltaNetSplitMixer,
            "DyT_Transformer": DyTAttentionMixer,
            "MesaNet": MesaNetSplitMixer,
        }
        self.mixer = cls_map[family](d_model, n_heads, causal=causal)
        self.norm2 = norm_cls(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.act = nn.GELU()
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.mixer(self.norm1(x))
        return h + self.w2(self.act(self.w1(self.norm2(h))))


class FrontierBackboneSplit(nn.Module):
    def __init__(
        self,
        family: str,
        in_dim: int,
        out_dim: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int,
        max_len: int,
        causal: bool = False,
        residual_out: bool = True,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.pos_scale = nn.Parameter(torch.ones(1))
        self.residual_out = residual_out
        self.layers = nn.ModuleList([FrontierLayerSplit(family, d_model, n_heads, d_ff, causal) for _ in range(n_layers)])
        self.out_norm = DynamicTanh(d_model) if family == "DyT_Transformer" else RMSNorm(d_model)
        self.head = nn.Linear(d_model, out_dim, bias=False)

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        t = x.shape[1]
        pe = self.pos_emb(torch.arange(t, device=x.device)).unsqueeze(0) * self.pos_scale
        h = self.in_proj(x) + pe
        for layer in self.layers:
            h = layer(h)
        out = self.head(self.out_norm(h))
        if self.residual_out and out.shape == x.shape:
            out = x + out
        return out


# ==============================================================================
# PART 2: STEP-BY-STEP FRONTIER RL AGENTS (d_hidden=48, 4 heads x d_h=12)
# ==============================================================================
class FrontierStepRLAgent(nn.Module):
    """Exact matched step_forward(obs, state, prev_phi, prev_oh, prev_rew, prev_prob) interface."""

    def __init__(self, family: str, obs_dim: int, act_dim: int, d_hidden: int = 48, n_heads: int = 4) -> None:
        super().__init__()
        self.family = family
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.d_hidden = d_hidden
        self.n_heads = n_heads
        self.d_head = d_hidden // n_heads
        in_d = obs_dim + act_dim + 1
        self.enc = nn.Linear(in_d, d_hidden)
        self.norm = DynamicTanh(d_hidden) if family == "DyT_Transformer" else RMSNorm(d_hidden)
        self.qkvg = nn.Linear(d_hidden, d_hidden * 4, bias=False)
        self.gate1 = nn.Linear(d_hidden, n_heads)
        self.gate2 = nn.Linear(d_hidden, n_heads)
        nn.init.constant_(self.gate1.bias, 1.5)
        nn.init.constant_(self.gate2.bias, 0.5)
        self.A_log = nn.Parameter(torch.zeros(n_heads))
        self.D = nn.Parameter(torch.ones(n_heads))
        self.out_proj = nn.Linear(d_hidden, d_hidden, bias=False)
        self.pi = nn.Linear(d_hidden, act_dim)
        self.v = nn.Linear(d_hidden, 1)

    def init_state(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, ...]:
        h, d_h = self.n_heads, self.d_head
        if self.family == "xLSTM":
            return (
                torch.zeros(batch_size, h, d_h, d_h, device=device),  # C
                torch.zeros(batch_size, h, d_h, 1, device=device),    # n
                torch.zeros(batch_size, h, 1, 1, device=device),      # m
            )
        if self.family == "Mamba2":
            return (torch.zeros(batch_size, h, d_h, d_h, device=device),)
        if self.family == "GatedDeltaNet":
            return (torch.zeros(batch_size, h, d_h, d_h, device=device),)
        if self.family == "DyT_Transformer":
            return (
                torch.zeros(batch_size, 0, self.d_hidden, device=device),  # k_hist placeholder overwritten dynamically
                torch.zeros(batch_size, 0, self.d_hidden, device=device),  # v_hist
            )
        if self.family == "MesaNet":
            return (
                torch.zeros(batch_size, h, d_h, d_h, device=device),  # H
                torch.zeros(batch_size, h, d_h, d_h, device=device),  # M
            )
        raise ValueError(self.family)

    def step_forward(
        self,
        obs: torch.Tensor,
        state: Tuple[torch.Tensor, ...],
        prev_phi=None,
        prev_oh: Optional[torch.Tensor] = None,
        prev_rew: Optional[torch.Tensor] = None,
        prev_prob=None,
        extra_feedback=None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, ...], torch.Tensor]:
        b = obs.shape[0]
        p_oh = prev_oh if prev_oh is not None else torch.zeros(b, self.act_dim, device=obs.device)
        p_rw = prev_rew if prev_rew is not None else torch.zeros(b, 1, device=obs.device)
        h_in = self.norm(F.gelu(self.enc(torch.cat([obs, p_oh, p_rw], dim=-1))))
        q, k, v, g = self.qkvg(h_in).chunk(4, dim=-1)
        H, d_h = self.n_heads, self.d_head

        if self.family == "DyT_Transformer":
            k_hist, v_hist = state
            k_new = torch.cat([k_hist, k.unsqueeze(1)], dim=1)  # [B, T, D]
            v_new = torch.cat([v_hist, v.unsqueeze(1)], dim=1)
            qh = q.view(b, 1, H, d_h).transpose(1, 2)
            kh = k_new.view(b, -1, H, d_h).transpose(1, 2)
            vh = v_new.view(b, -1, H, d_h).transpose(1, 2)
            w = F.softmax(torch.matmul(qh, kh.transpose(-1, -2)) / math.sqrt(d_h), dim=-1)
            y = torch.matmul(w, vh).transpose(1, 2).contiguous().view(b, self.d_hidden)
            next_state = (k_new, v_new)
        else:
            qh = q.view(b, H, d_h)
            kh = k.view(b, H, d_h)
            vh = v.view(b, H, d_h)
            if self.family == "xLSTM":
                C, n, m = state
                it = self.gate2(h_in).clamp(-10.0, 10.0).view(b, H, 1, 1)
                ft = (-F.softplus(-self.gate1(h_in))).view(b, H, 1, 1)
                m_next = torch.maximum(ft + m, it)
                ip = torch.exp((it - m_next).clamp(max=0.0))
                fp = torch.exp((ft + m - m_next).clamp(max=0.0))
                ks = (kh / math.sqrt(d_h)).unsqueeze(-1)
                C = fp * C + ip * torch.matmul(vh.unsqueeze(-1), ks.transpose(-1, -2))
                n = fp * n + ip * ks
                num = torch.matmul(C, qh.unsqueeze(-1)).squeeze(-1)
                den = torch.maximum(torch.matmul(qh.unsqueeze(-2), n).squeeze(-1).abs(), torch.exp(-m_next.squeeze(-1))).clamp(min=1e-3)
                y = (num / den) * torch.sigmoid(g.view(b, H, d_h))
                next_state = (C, n, m_next)
            elif self.family == "Mamba2":
                (S,) = state
                dt = F.softplus(self.gate1(h_in) - 3.0)  # [B, H]
                a = torch.exp(-torch.exp(self.A_log).unsqueeze(0) * dt).view(b, H, 1, 1)
                S = a * S + torch.matmul((vh * dt.unsqueeze(-1)).unsqueeze(-1), kh.unsqueeze(-2))
                y = (torch.matmul(S, qh.unsqueeze(-1)).squeeze(-1) / math.sqrt(d_h) + self.D.view(1, H, 1) * vh) * F.silu(g.view(b, H, d_h))
                next_state = (S,)
            elif self.family == "GatedDeltaNet":
                (S,) = state
                qn = F.normalize(qh, dim=-1)
                kn = F.normalize(kh, dim=-1)
                al = torch.sigmoid(self.gate1(h_in)).view(b, H, 1, 1)
                bt = torch.sigmoid(self.gate2(h_in)).view(b, H, 1, 1)
                S = al * S
                Sk = torch.matmul(S, kn.unsqueeze(-1))
                S = S + bt * torch.matmul(vh.unsqueeze(-1) - Sk, kn.unsqueeze(-2))
                y = torch.matmul(S, qn.unsqueeze(-1)).squeeze(-1) * F.silu(g.view(b, H, d_h))
                next_state = (S,)
            elif self.family == "MesaNet":
                Hm, Mm = state
                qn = F.normalize(qh, dim=-1).unsqueeze(-1)
                kn = F.normalize(kh, dim=-1).unsqueeze(-1)
                lt = torch.sigmoid(self.gate1(h_in)).view(b, H, 1, 1)
                gt = (F.softplus(self.gate2(h_in)) + 0.05).view(b, H, 1, 1)
                Hm = lt * Hm + torch.matmul(kn, kn.transpose(-1, -2))
                Mm = lt * Mm + torch.matmul(vh.unsqueeze(-1), kn.transpose(-1, -2))
                eye = torch.eye(d_h, device=obs.device, dtype=obs.dtype).view(1, 1, d_h, d_h)
                A = Hm + gt * eye
                inv_d = 1.0 / A.diagonal(dim1=-2, dim2=-1).unsqueeze(-1).clamp(min=1e-4)
                w = qn * inv_d
                r = qn - torch.matmul(A, w)
                z = r * inv_d
                p = z
                rz = (r * z).sum(dim=-2, keepdim=True)
                for _ in range(3):
                    Ap = torch.matmul(A, p)
                    al = rz / (p * Ap).sum(dim=-2, keepdim=True).clamp(min=1e-6)
                    w = w + al * p
                    r = r - al * Ap
                    z = r * inv_d
                    rz_n = (r * z).sum(dim=-2, keepdim=True)
                    p = z + (rz_n / rz.clamp(min=1e-6)) * p
                    rz = rz_n
                y = torch.matmul(Mm, w).squeeze(-1) * F.silu(g.view(b, H, d_h))
                next_state = (Hm, Mm)
            y = y.reshape(b, self.d_hidden)

        feat = h_in + self.out_proj(y)
        return self.pi(feat), self.v(feat).squeeze(-1), next_state, feat


# ==============================================================================
# PART 3: STAGE RUNNERS
# ==============================================================================
def run_stage_rl(res: Dict[str, Any]) -> None:
    print("\n=== Stage RL: Contextual Bandit Reversal + CartPole-v1 Polarity Flip (CPU, 3 Seeds) ===")
    dev = torch.device("cpu")
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    seeds = [42, 101, 202]

    bandit = res.setdefault("bandit_reversal", {})
    for fam in FRONTIER_FAMILIES:
        if fam in bandit:
            print(f"  [Bandit skip] {fam} already done: {bandit[fam]['post_shift_settled']['mean']*100:.1f}%")
            continue
        runs = []
        for seed in seeds:
            set_seed(seed)
            ag = FrontierStepRLAgent(fam, 4, 4, 48).to(dev)
            opt = torch.optim.AdamW(ag.parameters(), lr=4e-3)
            ag.train()
            for ep in range(600):
                opt.zero_grad()
                ent = 0.03 * (1.0 - 0.8 * (ep / 600.0))
                loss, _, _ = rollout_contextual_rl(ag, batch_size=128, device=dev, train=True, ent_coef=ent)
                assert loss is not None
                loss.backward()
                nn.utils.clip_grad_norm_(ag.parameters(), 1.0)
                opt.step()
            ag.eval()
            with torch.no_grad():
                _, step_rew, _ = rollout_contextual_rl(ag, batch_size=512, device=dev, train=False, seed=999 + seed)
            settled = float(np.mean(step_rew[36:48] + step_rew[60:72]))
            runs.append({"mean_reward": float(np.mean(step_rew)), "post_shift_settled": settled, "params": count_parameters(ag)})
            print(f"  [Bandit s={seed} {fam:16s}] mean={np.mean(step_rew)*100:.1f}% | post={settled*100:.1f}%")
        bandit[fam] = {
            "mean_reward": summarize_seeds([r["mean_reward"] for r in runs]),
            "post_shift_settled": summarize_seeds([r["post_shift_settled"] for r in runs]),
            "params": runs[0]["params"],
        }
        save_results(res)

    torch.set_num_threads(1)
    verify_vectorized_cartpole()
    cart = res.setdefault("cartpole_flip", {})
    eval_envs = gym.vector.SyncVectorEnv([lambda: gym.make("CartPole-v1") for _ in range(128)])
    try:
        for fam in FRONTIER_FAMILIES:
            if fam in cart:
                print(f"  [CartPole skip] {fam} already done: {cart[fam]['post_flip_survival']['mean']*100:.1f}%")
                continue
            runs = []
            for seed in seeds:
                set_seed(seed)
                ag = FrontierStepRLAgent(fam, 8, 2, 48).to(dev)
                opt = torch.optim.AdamW(ag.parameters(), lr=3.5e-3)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=500, eta_min=3e-4)
                best_len, best_st = -1.0, None
                for ep in range(500):
                    ag.train(); opt.zero_grad()
                    loss, _, _ = rollout_cartpole_dual(ag, n_envs=64, max_steps=120, train=True, seed=seed * 1000 + ep, use_feedback=False)
                    assert loss is not None
                    loss.backward(); nn.utils.clip_grad_norm_(ag.parameters(), 1.0); opt.step(); sched.step()
                    if ep >= 350 and (ep + 1) % 25 == 0:
                        ag.eval()
                        with torch.no_grad():
                            _, v_len, _ = rollout_cartpole_dual(ag, n_envs=64, max_steps=120, train=False, seed=7777, use_feedback=False)
                        if v_len >= best_len:
                            best_len, best_st = v_len, copy.deepcopy(ag.state_dict())
                if best_st is not None:
                    ag.load_state_dict(best_st)
                ag.eval()
                with torch.no_grad():
                    _, m_len, surv = rollout_cartpole_dual(ag, n_envs=128, max_steps=120, train=False, seed=8888 + seed, use_feedback=False, persistent_gym_envs=eval_envs)
                runs.append({"mean_ep_len": m_len, "post_flip_survival": surv, "params": count_parameters(ag)})
                print(f"  [CartPole s={seed} {fam:16s}] len={m_len:.1f}/120 | surv={surv*100:.1f}%")
            cart[fam] = {
                "mean_ep_len": summarize_seeds([r["mean_ep_len"] for r in runs]),
                "post_flip_survival": summarize_seeds([r["post_flip_survival"] for r in runs]),
                "params": runs[0]["params"],
            }
            save_results(res)
    finally:
        eval_envs.close()
        torch.set_num_threads(prev_threads)


def run_stage_pde16(res: Dict[str, Any], device: torch.device) -> None:
    print(f"\n=== Stage PDE16: 2D Gray-Scott 16x16 (500 steps, bs=128 via 2x64 accum, 3 Seeds) on {device} ===")
    traj_tr = generate_2d_reaction_diffusion_pde(1200, seed=11, hw=16, n_steps=11)
    traj_va = generate_2d_reaction_diffusion_pde(256, seed=22, hw=16, n_steps=11)
    x_tr = traj_tr[:, :-1].reshape(-1, 256, 2).to(device)
    y_tr = traj_tr[:, 1:].reshape(-1, 256, 2).to(device)
    null_loss = float(F.mse_loss(x_tr, y_tr).item())
    va_t = traj_va.to(device)
    seeds = [42, 101, 202]
    pde16 = res.setdefault("pde_16", {})

    for fam in FRONTIER_FAMILIES:
        if fam in pde16:
            print(f"  [PDE16 skip] {fam} already done: 10st={pde16[fam]['mse_10step']['mean']:.2e}")
            continue
        runs = []
        for seed in seeds:
            set_seed(seed)
            m = FrontierBackboneSplit(fam, 2, 2, 128, 4, 4, 320, 256, causal=False, residual_out=True).to(device)
            opt = build_optimizer(m, base_lr=3e-3, arch_lr=0.0)
            for s in range(500):
                m.train(); opt.zero_grad()
                for _ in range(2):
                    idx = torch.randint(0, len(x_tr), (64,), device=device)
                    loss = 0.5 * (F.mse_loss(m(x_tr[idx]), y_tr[idx]) / null_loss)
                    loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            m.eval()
            with torch.no_grad():
                curr = va_t[:, 0]
                roll = []
                for _ in range(10):
                    curr = m(curr); roll.append(curr)
                rt = torch.stack(roll, dim=1)
                mse1 = float(F.mse_loss(rt[:, 0], va_t[:, 1]).item())
                mse10 = float(F.mse_loss(rt, va_t[:, 1:]).item())
            lat = measure_latency_ms(m, va_t[:64, 0], device)
            runs.append({"mse_1step": mse1, "mse_10step": mse10, "latency_ms": lat, "params": count_parameters(m)})
            print(f"  [PDE16 s={seed} {fam:16s}] 1st={mse1:.2e} | 10st={mse10:.2e} | lat={lat:.2f}ms")
        pde16[fam] = {
            "mse_1step": summarize_seeds([r["mse_1step"] for r in runs]),
            "mse_10step": summarize_seeds([r["mse_10step"] for r in runs]),
            "latency_ms": summarize_seeds([r["latency_ms"] for r in runs]),
            "params": runs[0]["params"],
        }
        save_results(res)


def run_stage_pde32(res: Dict[str, Any], device: torch.device) -> None:
    print(f"\n=== Stage PDE32: 2D Gray-Scott 32x32 ID+OOD1+OOD2 (600 steps, bs=64 via 2x32 accum, 2 Seeds) on {device} ===")
    hw, max_roll = 32, 20
    traj_tr = generate_2d_pde_params(600, seed=501, hw=hw, n_steps=11, f_rate=0.035, k_rate=0.060)
    traj_va_id = generate_2d_pde_params(64, seed=502, hw=hw, n_steps=max_roll + 1, f_rate=0.035, k_rate=0.060)
    traj_va_o1 = generate_2d_pde_params(64, seed=503, hw=hw, n_steps=max_roll + 1, f_rate=0.028, k_rate=0.056)
    traj_va_o2 = generate_2d_pde_params(64, seed=504, hw=hw, n_steps=max_roll + 1, f_rate=0.042, k_rate=0.062)
    x_tr = traj_tr[:, :-1].reshape(-1, hw * hw, 2).to(device)
    y_tr = traj_tr[:, 1:].reshape(-1, hw * hw, 2).to(device)
    null_mse = float(F.mse_loss(x_tr, y_tr).item())

    def _roll(mod: nn.Module, tr_t: torch.Tensor) -> float:
        mod.eval()
        cur = tr_t[:, 0].to(device)
        with torch.no_grad():
            for st in range(1, max_roll + 1):
                cur = mod(cur)
                if st == max_roll:
                    return float(F.mse_loss(cur, tr_t[:, st].to(device)).item())
        return float("nan")

    seeds = [42, 101]
    pde32 = res.setdefault("pde_32", {})
    for fam in FRONTIER_FAMILIES:
        if fam in pde32:
            print(f"  [PDE32 skip] {fam} already done: ID={pde32[fam]['id_mse_20']['mean']:.2e}")
            continue
        runs = []
        for s in seeds:
            set_seed(s)
            m = FrontierBackboneSplit(fam, 2, 2, 128, 4, 4, 256, hw * hw, causal=False, residual_out=True).to(device)
            opt = build_optimizer(m, base_lr=2.5e-3, arch_lr=0.0)
            for st in range(600):
                m.train(); opt.zero_grad(set_to_none=True)
                for _ in range(2):
                    idx = torch.randint(0, len(x_tr), (32,), device=device)
                    loss = 0.5 * (F.mse_loss(m(x_tr[idx]), y_tr[idx]) / null_mse)
                    loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            id20 = _roll(m, traj_va_id)
            o1_20 = _roll(m, traj_va_o1)
            o2_20 = _roll(m, traj_va_o2)
            runs.append({"id_mse_20": id20, "ood1_mse_20": o1_20, "ood2_mse_20": o2_20, "params": count_parameters(m)})
            print(f"  [PDE32 s={s} {fam:16s}] ID20={id20:.2e} | OOD1={o1_20:.2e} | OOD2={o2_20:.2e}")
        pde32[fam] = {
            "id_mse_20": summarize_seeds([r["id_mse_20"] for r in runs]),
            "ood1_mse_20": summarize_seeds([r["ood1_mse_20"] for r in runs]),
            "ood2_mse_20": summarize_seeds([r["ood2_mse_20"] for r in runs]),
            "params": runs[0]["params"],
        }
        save_results(res)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["rl", "pde16", "pde32", "all"], default="rl")
    args = parser.parse_args()
    res = load_results()
    dev = get_device()
    if args.stage in ("rl", "all"):
        run_stage_rl(res)
    if args.stage in ("pde16", "all"):
        run_stage_pde16(res, dev)
    if args.stage in ("pde32", "all"):
        run_stage_pde32(res, dev)
    print("\nCompleted stage:", args.stage)


if __name__ == "__main__":
    main()
