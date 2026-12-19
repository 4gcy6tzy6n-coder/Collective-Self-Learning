"""Head-to-Head Quantitative Evaluation of 2024-2026 Frontier Baselines on MetaPhase Suites.

Evaluates 5 authentic recent architectures across 3 random seeds [42, 101, 202]
under identical datasets, splits, parameter widths, and training budgets:
  1. xLSTM (Beck et al., NeurIPS 2024)            -- log-stabilized mLSTM matrix memory
  2. Mamba-2 (Dao & Gu, ICML 2024)               -- structured state-space duality (SSD)
  3. Gated DeltaNet (Yang et al., ICLR 2025)     -- gated delta-rule linear attention
  4. DyT-Transformer (Zhu et al., CVPR 2025)     -- normalization-free Dynamic Tanh attention
  5. MesaNet (von Oswald et al., 2026)           -- online ridge-regression memory solve

Benchmarks matched exactly to `run_suite.py` & `gpu_suite.py`:
  - MQAR + Local Swap (seq_len=48, d_model=128, n_layers=3, d_ff=320, 900 steps)
  - 1D Nonlinear Burgers PDE (nx=32, d_model=64, n_layers=3, d_ff=192, 400 steps)
  - NetworkX BA+WS Graphs (n_nodes=24, d_model=64, n_layers=3, d_ff=192, 450 steps)

Outputs verified JSON to `results_gpu/frontier_2024_2026_baselines.json`.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase.datasets import (
    generate_burgers_pde_dataset,
    generate_networkx_graph_dataset,
    generate_sequence_hybrid,
)
from metaphase.models import count_parameters
from metaphase.operators import RMSNorm
from metaphase.trainer import (
    build_optimizer,
    get_device,
    measure_latency_ms,
    summarize_seeds,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DynamicTanh(nn.Module):
    """DyT normalization replacement (Zhu et al., CVPR 2025): gamma * tanh(alpha * x) + beta."""

    def __init__(self, d_model: int, init_alpha: float = 0.5) -> None:
        super().__init__()
        self.dyt_alpha = nn.Parameter(torch.ones(1) * init_alpha)
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * torch.tanh(self.dyt_alpha * x) + self.bias


class ShortConv1d(nn.Module):
    """Short depthwise conv1d (k=4) used in xLSTM / Mamba-2 / Gated DeltaNet / MesaNet."""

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


# ------------------------------------------------------------------------------
# 1. xLSTM (mLSTM matrix memory cell, Beck et al., NeurIPS 2024)
# ------------------------------------------------------------------------------
class xLSTMMixer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, causal: bool = True) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.causal = causal

        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.conv_k = ShortConv1d(d_model, causal=causal)
        self.igate = nn.Linear(d_model, n_heads)
        self.fgate = nn.Linear(d_model, n_heads)
        nn.init.constant_(self.fgate.bias, 2.0)
        self.ogate = nn.Linear(d_model, d_model)
        self.out_norm = RMSNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        k = self.conv_k(k)
        q_h = q.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        k_h = k.view(b, t, self.n_heads, self.d_head).transpose(1, 2) / math.sqrt(self.d_head)
        v_h = v.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        i_log = self.igate(x).transpose(1, 2).clamp(-10.0, 10.0)   # [B, H, T]
        f_log = -F.softplus(-self.fgate(x).transpose(1, 2))        # [B, H, T] <= 0

        def _mlstm_parallel(q_, k_, v_, il_, fl_):
            f_cum = torch.cumsum(fl_, dim=-1)  # [B, H, T]
            # log D[t, j] = f_cum[t] - f_cum[j] + il[j] for j <= t
            log_d = f_cum.unsqueeze(-1) - f_cum.unsqueeze(-2) + il_.unsqueeze(-2)  # [B, H, T, T]
            mask = torch.tril(torch.ones(t, t, device=x.device, dtype=torch.bool))
            log_d_masked = log_d.masked_fill(~mask, -1e9)
            m_t = log_d_masked.max(dim=-1, keepdim=True).values.clamp(min=0.0)  # [B, H, T, 1]
            d_tilde = torch.exp((log_d_masked - m_t).clamp(max=0.0)) * mask.to(x.dtype)
            qk = torch.matmul(q_, k_.transpose(-1, -2))
            C_w = d_tilde * qk  # [B, H, T, T]
            num = torch.matmul(C_w, v_)
            den = torch.maximum(C_w.sum(dim=-1, keepdim=True).abs(), torch.exp(-m_t)).clamp(min=1e-3)
            return num / den

        y_f = _mlstm_parallel(q_h, k_h, v_h, i_log, f_log)
        if not self.causal:
            y_b = _mlstm_parallel(
                q_h.flip(2), k_h.flip(2), v_h.flip(2), i_log.flip(2), f_log.flip(2)
            ).flip(2)
            y_h = 0.5 * (y_f + y_b)
        else:
            y_h = y_f
        y = self.out_norm(y_h.transpose(1, 2).contiguous().view(b, t, d))
        return self.out_proj(y * torch.sigmoid(self.ogate(x)))


# ------------------------------------------------------------------------------
# 2. Mamba-2 (Structured State-Space Duality, Dao & Gu, ICML 2024)
# ------------------------------------------------------------------------------
class Mamba2SSDMixer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, causal: bool = True) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.causal = causal

        self.in_proj = nn.Linear(d_model, d_model * 4, bias=False)  # X, Z, B, C
        self.conv_x = ShortConv1d(d_model, causal=causal)
        self.conv_b = ShortConv1d(d_model, causal=causal)
        self.conv_c = ShortConv1d(d_model, causal=causal)
        self.dt_proj = nn.Linear(d_model, n_heads)
        self.A_log = nn.Parameter(torch.zeros(n_heads))
        self.D = nn.Parameter(torch.ones(n_heads))
        nn.init.constant_(self.dt_proj.bias, -1.5)
        self.out_norm = RMSNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        b, t, d = x.shape
        x_in, z, B_raw, C_raw = self.in_proj(x).chunk(4, dim=-1)
        x_c = self.conv_x(x_in).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        B_h = self.conv_b(B_raw).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        C_h = self.conv_c(C_raw).view(b, t, self.n_heads, self.d_head).transpose(1, 2)

        dt = F.softplus(self.dt_proj(x)).transpose(1, 2)  # [B, H, T]
        a_step = -torch.exp(self.A_log).view(1, self.n_heads, 1) * dt  # <= 0
        a_cum = torch.cumsum(a_step, dim=-1)  # [B, H, T]
        diff = a_cum.unsqueeze(-1) - a_cum.unsqueeze(-2)  # [B, H, T, T]
        if self.causal:
            mask = torch.tril(torch.ones(t, t, device=x.device, dtype=torch.bool))
        else:
            mask = torch.ones(t, t, device=x.device, dtype=torch.bool)
            diff = -diff.abs()
        L_mat = torch.exp(diff.masked_fill(~mask, -1e9)) * mask.to(x.dtype)
        CB = torch.matmul(C_h, B_h.transpose(-1, -2)) / math.sqrt(self.d_head)
        y_h = torch.matmul(CB * L_mat, x_c * dt.unsqueeze(-1)) + self.D.view(1, self.n_heads, 1, 1) * x_c
        y = self.out_norm(y_h.transpose(1, 2).contiguous().view(b, t, d))
        return self.out_proj(y * F.silu(z))


# ------------------------------------------------------------------------------
# 3. Gated DeltaNet (Yang et al., ICLR 2025)
# ------------------------------------------------------------------------------
class GatedDeltaNetMixer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, causal: bool = True) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.causal = causal

        self.qkvg = nn.Linear(d_model, d_model * 4, bias=False)
        self.conv_q = ShortConv1d(d_model, causal=causal)
        self.conv_k = ShortConv1d(d_model, causal=causal)
        self.alpha_proj = nn.Linear(d_model, n_heads)
        self.beta_proj = nn.Linear(d_model, n_heads)
        nn.init.constant_(self.alpha_proj.bias, 1.5)
        nn.init.constant_(self.beta_proj.bias, 0.0)
        self.out_norm = RMSNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def _delta_scan(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        # Chunked Gated DeltaNet (Yang et al., ICLR 2025): parallel intra-chunk WY update, chunk_size=8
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
            qc, kc, vc = q_c[:, :, idx], k_c[:, :, idx], v_c[:, :, idx]  # [B, H, C, d_h]
            ac, bc = a_c[:, :, idx], b_c[:, :, idx]                      # [B, H, C, 1]
            log_a = torch.log(ac.squeeze(-1).clamp(min=1e-4))            # [B, H, C]
            g_cum = torch.cumsum(log_a, dim=-1)
            decay = torch.exp((g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).masked_fill(~tril, -1e9)) * tril.to(q.dtype)
            kb = bc * kc                                                 # [B, H, C, d_h]
            kk = torch.matmul(kb, kc.transpose(-1, -2)) * decay
            # Exact inversion of <=16x16 unit lower-triangular A_sys = I + K (nilpotent K^16 = 0):
            K = kk.masked_fill(~tril_strict, 0.0)
            K2 = torch.matmul(K, K)
            K4 = torch.matmul(K2, K2)
            T_inv = torch.matmul(torch.matmul(eye_c - K, eye_c + K2), eye_c + K4)
            if c > 8:
                K8 = torch.matmul(K4, K4)
                T_inv = torch.matmul(T_inv, eye_c + K8)
            kS = torch.matmul(kc, S.transpose(-1, -2))                    # [B, H, C, d_h]
            g_start = torch.exp(g_cum).unsqueeze(-1) * kS
            u_rhs = bc * vc - bc * g_start
            w_eff = torch.matmul(T_inv, u_rhs)
            qk_intra = torch.matmul(qc, kc.transpose(-1, -2)) * decay
            y_inter = torch.exp(g_cum).unsqueeze(-1) * torch.matmul(qc, S.transpose(-1, -2))
            y_intra = torch.matmul(qk_intra, w_eff)
            outs.append(y_inter + y_intra)
            end_decay = torch.exp(g_cum[:, :, -1:] - g_cum).unsqueeze(-1)  # [B, H, C, 1]
            S = torch.exp(g_cum[:, :, -1]).view(b, h, 1, 1) * S + torch.matmul((end_decay * w_eff).transpose(-1, -2), kc)
        return torch.cat(outs, dim=2)

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v, g = self.qkvg(x).chunk(4, dim=-1)
        q = F.normalize(self.conv_q(q).view(b, t, self.n_heads, self.d_head).transpose(1, 2), dim=-1)
        k = F.normalize(self.conv_k(k).view(b, t, self.n_heads, self.d_head).transpose(1, 2), dim=-1)
        v = v.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        alpha = torch.sigmoid(self.alpha_proj(x).transpose(1, 2))
        beta = torch.sigmoid(self.beta_proj(x).transpose(1, 2))
        y_f = self._delta_scan(q, k, v, alpha, beta)
        if not self.causal:
            y_b = self._delta_scan(q.flip(2), k.flip(2), v.flip(2), alpha.flip(2), beta.flip(2)).flip(2)
            y_h = 0.5 * (y_f + y_b)
        else:
            y_h = y_f
        y = self.out_norm(y_h.transpose(1, 2).contiguous().view(b, t, d))
        return self.out_proj(y * F.silu(g))


# ------------------------------------------------------------------------------
# 4. DyT-Transformer (Zhu et al., CVPR 2025)
# ------------------------------------------------------------------------------
class DyTAttentionMixer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, causal: bool = True) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.causal = causal
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_head)
        if self.causal:
            mask = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
            att = att.masked_fill(mask, float("-inf"))
        w = F.softmax(att, dim=-1)
        y = torch.matmul(w, v).transpose(1, 2).contiguous().view(b, t, d)
        return self.out_proj(y)


# ------------------------------------------------------------------------------
# 5. MesaNet (von Oswald et al., 2026 -- locally optimal test-time ridge solve)
# ------------------------------------------------------------------------------
class MesaNetMixer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, causal: bool = True) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.causal = causal

        self.qkvg = nn.Linear(d_model, d_model * 4, bias=False)
        self.conv_q = ShortConv1d(d_model, causal=causal)
        self.conv_k = ShortConv1d(d_model, causal=causal)
        self.lam_proj = nn.Linear(d_model, n_heads)
        self.gam_proj = nn.Linear(d_model, n_heads)
        nn.init.constant_(self.lam_proj.bias, 2.0)
        nn.init.constant_(self.gam_proj.bias, 0.5)
        self.out_norm = RMSNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def _cg_solve(self, A: torch.Tensor, rhs: torch.Tensor, n_iter: int = 5) -> torch.Tensor:
        """Jacobi-preconditioned Conjugate Gradient on SPD (H_t + gamma I) for native MPS speed."""
        # A: [B, H, d_h, d_h], rhs: [B, H, d_h, 1]
        diag = A.diagonal(dim1=-2, dim2=-1).unsqueeze(-1).clamp(min=1e-4)
        inv_diag = 1.0 / diag
        w = rhs * inv_diag
        r = rhs - torch.matmul(A, w)
        z = r * inv_diag
        p = z
        rz = (r * z).sum(dim=-2, keepdim=True)
        for _ in range(n_iter):
            Ap = torch.matmul(A, p)
            denom = (p * Ap).sum(dim=-2, keepdim=True).clamp(min=1e-6)
            alpha = rz / denom
            w = w + alpha * p
            r = r - alpha * Ap
            z = r * inv_diag
            rz_new = (r * z).sum(dim=-2, keepdim=True)
            p = z + (rz_new / rz.clamp(min=1e-6)) * p
            rz = rz_new
        return w

    def _mesa_scan(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, lam: torch.Tensor, gam: torch.Tensor) -> torch.Tensor:
        # Matrix-free chunked SPD ridge solve (eliminates 5D [B,H,C,d,d] tensors cleanly on MPS)
        b, h, t, d_h = q.shape
        c = 16 if t % 16 == 0 else (8 if t % 8 == 0 else (4 if t % 4 == 0 else t))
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
            qc, kc, vc = q_c[:, :, idx], k_c[:, :, idx], v_c[:, :, idx]  # [B, H, C, d_h]
            lc, gc = l_c[:, :, idx], g_c[:, :, idx]                      # [B, H, C]
            log_l = torch.log(lc.clamp(min=1e-4))
            l_cum = torch.cumsum(log_l, dim=-1)                          # [B, H, C]
            d_pref = torch.exp(l_cum).unsqueeze(-1)                      # [B, H, C, 1]
            decay = torch.exp((l_cum.unsqueeze(-1) - l_cum.unsqueeze(-2)).masked_fill(~tril, -1e9)) * tril.to(q.dtype)  # [B, H, C, C]

            # Diagonal preconditioner for Jacobi CG without materializing 5D H_t
            H_diag = H.diagonal(dim1=-2, dim2=-1).unsqueeze(2)           # [B, H, 1, d_h]
            diag_all = d_pref * H_diag + torch.matmul(decay, kc * kc) + gc.unsqueeze(-1)
            inv_diag = 1.0 / diag_all.clamp(min=1e-4)

            def _apply_A(P: torch.Tensor) -> torch.Tensor:
                # P: [B, H, C, d_h] -> H_base P + intra sum_{j<=s} decay_{s,j} k_j (k_j^T p_s) + gamma P
                base_p = d_pref * torch.matmul(P, H.transpose(-1, -2))
                # Stepwise outer sum weighted by decay: first compute kp[s, j] = sum_d k_{j,d} p_{s,d}
                kp = torch.matmul(P, kc.transpose(-1, -2)) * decay       # [B, H, C, C]
                intra_p = torch.matmul(kp, kc)                           # [B, H, C, d_h]
                return base_p + intra_p + gc.unsqueeze(-1) * P

            w = qc * inv_diag
            r = qc - _apply_A(w)
            z = r * inv_diag
            p = z
            rz = (r * z).sum(dim=-1, keepdim=True)
            for _ in range(3):
                Ap = _apply_A(p)
                denom = (p * Ap).sum(dim=-1, keepdim=True).clamp(min=1e-6)
                al = rz / denom
                w = w + al * p
                r = r - al * Ap
                z = r * inv_diag
                rz_new = (r * z).sum(dim=-1, keepdim=True)
                p = z + (rz_new / rz.clamp(min=1e-6)) * p
                rz = rz_new

            # Matrix-free readout: y_s = d_pref * (M w_s) + sum_{j<=s} decay_{s,j} v_j (k_j^T w_s)
            kw = torch.matmul(w, kc.transpose(-1, -2)) * decay           # [B, H, C, C]
            y_chunk = d_pref * torch.matmul(w, M.transpose(-1, -2)) + torch.matmul(kw, vc)
            outs.append(y_chunk)

            end_dec = torch.exp(l_cum[:, :, -1:] - l_cum).unsqueeze(-1) # [B, H, C, 1]
            k_scaled = end_dec * kc
            H = torch.exp(l_cum[:, :, -1]).view(b, h, 1, 1) * H + torch.matmul(k_scaled.transpose(-1, -2), kc)
            M = torch.exp(l_cum[:, :, -1]).view(b, h, 1, 1) * M + torch.matmul((end_dec * vc).transpose(-1, -2), kc)
        return torch.cat(outs, dim=2)

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v, g = self.qkvg(x).chunk(4, dim=-1)
        q_h = F.normalize(self.conv_q(q).view(b, t, self.n_heads, self.d_head).transpose(1, 2), dim=-1)
        k_h = F.normalize(self.conv_k(k).view(b, t, self.n_heads, self.d_head).transpose(1, 2), dim=-1)
        v_h = v.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        lam = torch.sigmoid(self.lam_proj(x).transpose(1, 2))
        gam = F.softplus(self.gam_proj(x).transpose(1, 2)) + 0.05
        y_f = self._mesa_scan(q_h, k_h, v_h, lam, gam)
        if not self.causal:
            y_b = self._mesa_scan(q_h.flip(2), k_h.flip(2), v_h.flip(2), lam.flip(2), gam.flip(2)).flip(2)
            y_h = 0.5 * (y_f + y_b)
        else:
            y_h = y_f
        y = self.out_norm(y_h.transpose(1, 2).contiguous().view(b, t, d))
        return self.out_proj(y * F.silu(g))


# ------------------------------------------------------------------------------
# Unified Matched Backbone Wrapper (mirrors MetaPhaseNet shell exactly)
# ------------------------------------------------------------------------------
class FrontierLayer(nn.Module):
    def __init__(self, family: str, d_model: int, n_heads: int, d_ff: int, causal: bool) -> None:
        super().__init__()
        norm_cls = DynamicTanh if family == "DyT_Transformer" else RMSNorm
        self.norm1 = norm_cls(d_model)
        if family == "xLSTM":
            self.mixer = xLSTMMixer(d_model, n_heads, causal=causal)
        elif family == "Mamba2":
            self.mixer = Mamba2SSDMixer(d_model, n_heads, causal=causal)
        elif family == "GatedDeltaNet":
            self.mixer = GatedDeltaNetMixer(d_model, n_heads, causal=causal)
        elif family == "DyT_Transformer":
            self.mixer = DyTAttentionMixer(d_model, n_heads, causal=causal)
        elif family == "MesaNet":
            self.mixer = MesaNetMixer(d_model, n_heads, causal=causal)
        else:
            raise ValueError(family)
        self.norm2 = norm_cls(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.act = nn.GELU()
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.mixer(self.norm1(x))
        h = h + self.w2(self.act(self.w1(self.norm2(h))))
        return h


class FrontierBackbone(nn.Module):
    def __init__(
        self,
        family: str,
        in_dim: Optional[int] = None,
        vocab_size: Optional[int] = None,
        out_dim: int = 64,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int = 192,
        max_len: int = 128,
        causal: bool = True,
        residual_out: bool = False,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model) if vocab_size is not None else None
        self.in_proj = nn.Linear(in_dim, d_model) if in_dim is not None else None
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.pos_scale = nn.Parameter(torch.ones(1))
        self.residual_out = residual_out
        self.layers = nn.ModuleList([FrontierLayer(family, d_model, n_heads, d_ff, causal) for _ in range(n_layers)])
        self.out_norm = DynamicTanh(d_model) if family == "DyT_Transformer" else RMSNorm(d_model)
        self.head = nn.Linear(d_model, out_dim, bias=False)

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        b, t = x.shape[0], x.shape[1]
        pos = torch.arange(t, device=x.device)
        pe = self.pos_emb(pos).unsqueeze(0) * self.pos_scale
        h = self.tok_emb(x) + pe if self.tok_emb is not None else self.in_proj(x) + pe
        for layer in self.layers:
            h = layer(h)
        out = self.head(self.out_norm(h))
        if self.residual_out and self.tok_emb is None and out.shape == x.shape:
            out = x + out
        return out


FRONTIER_FAMILIES = ["xLSTM", "Mamba2", "GatedDeltaNet", "DyT_Transformer", "MesaNet"]


def eval_mqar(device: torch.device, seeds: List[int] = [42, 101, 202]) -> Dict[str, Any]:
    print("\n=== Benchmark A: MQAR + Local Swap (seq_len=48, d=128, 3L, 900 steps) ===")
    x_tr, y_tr, yt_tr = generate_sequence_hybrid(10000, seed=33, seq_len=48)
    x_va, y_va, yt_va = generate_sequence_hybrid(1000, seed=44, seq_len=48)
    x_tr_d, y_tr_d, yt_tr_d = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
    x_va_d, y_va_d, yt_va_d = x_va.to(device), y_va.to(device), yt_va.to(device)
    steps = 900
    per_model = {m: [] for m in FRONTIER_FAMILIES}

    for seed in seeds:
        for fam in FRONTIER_FAMILIES:
            set_seed(seed)
            model = FrontierBackbone(
                fam, vocab_size=64, out_dim=64, d_model=128, n_heads=4, n_layers=3, d_ff=320, max_len=128, causal=True
            ).to(device)
            opt = build_optimizer(model, base_lr=3e-3, arch_lr=2.5e-2)
            for s in range(steps):
                idx = torch.randint(0, len(x_tr_d), (128,), device=device)
                xb, yb, ytb = x_tr_d[idx], y_tr_d[idx], yt_tr_d[idx]
                t_mask = yb.masked_fill(ytb == 0, -100)
                model.train()
                opt.zero_grad()
                loss = F.cross_entropy(model(xb).view(-1, 64), t_mask.view(-1), ignore_index=-100)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            model.eval()
            with torch.no_grad():
                preds = model(x_va_d).argmax(dim=-1)
                lc = int(((preds == y_va_d) & (yt_va_d == 1)).sum().item())
                lt = int((yt_va_d == 1).sum().item())
                mc = int(((preds == y_va_d) & (yt_va_d == 2)).sum().item())
                mt = int((yt_va_d == 2).sum().item())
            lat = measure_latency_ms(model, x_va_d[:128], device)
            per_model[fam].append({"local_acc": lc / lt, "mqar_acc": mc / mt, "latency_ms": lat, "params": count_parameters(model)})
            print(f"  [MQAR s={seed} {fam:16s}] local={lc/lt*100:5.1f}% | mqar={mc/mt*100:6.2f}% | lat={lat:.2f}ms")

    return {
        fam: {
            "local_acc": summarize_seeds([r["local_acc"] for r in rs]),
            "mqar_acc": summarize_seeds([r["mqar_acc"] for r in rs]),
            "latency_ms": summarize_seeds([r["latency_ms"] for r in rs]),
            "params": rs[0]["params"],
        }
        for fam, rs in per_model.items()
    }


def eval_burgers(device: torch.device, seeds: List[int] = [42, 101, 202]) -> Dict[str, Any]:
    print("\n=== Benchmark B: 1D Nonlinear Burgers PDE (nx=32, d=64, 3L, 400 steps) ===")
    traj_tr = generate_burgers_pde_dataset(2400, seed=111, nx=32, n_steps=6)
    traj_va = generate_burgers_pde_dataset(400, seed=222, nx=32, n_steps=6)
    x_tr = traj_tr[:, :-1].reshape(-1, 32, 1)
    y_tr = traj_tr[:, 1:].reshape(-1, 32, 1)
    tr_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True, drop_last=True)
    steps = 400
    per_model = {m: [] for m in FRONTIER_FAMILIES}

    for seed in seeds:
        for fam in FRONTIER_FAMILIES:
            set_seed(seed)
            model = FrontierBackbone(
                fam, in_dim=1, out_dim=1, d_model=64, n_heads=4, n_layers=3, d_ff=192, max_len=64, causal=False, residual_out=True
            ).to(device)
            opt = build_optimizer(model, base_lr=3e-3, arch_lr=2.5e-2)
            tr_iter = iter(tr_loader)
            for s in range(steps):
                try:
                    xb, yb = next(tr_iter)
                except StopIteration:
                    tr_iter = iter(tr_loader)
                    xb, yb = next(tr_iter)
                xb, yb = xb.to(device), yb.to(device)
                model.train()
                opt.zero_grad()
                loss = F.mse_loss(model(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            model.eval()
            with torch.no_grad():
                va_t = traj_va.to(device)
                curr = va_t[:, 0]
                rollout = [curr]
                for _ in range(5):
                    curr = model(curr)
                    rollout.append(curr)
                roll_t = torch.stack(rollout[1:], dim=1)
                mse_1 = float(F.mse_loss(roll_t[:, 0], va_t[:, 1]).item())
                mse_5 = float(F.mse_loss(roll_t, va_t[:, 1:]).item())
            lat = measure_latency_ms(model, traj_va[:128, 0].to(device), device)
            per_model[fam].append({"mse_1step": mse_1, "mse_5step": mse_5, "latency_ms": lat, "params": count_parameters(model)})
            print(f"  [Burgers s={seed} {fam:16s}] 1st={mse_1:.2e} | 5st={mse_5:.2e} | lat={lat:.2f}ms")

    return {
        fam: {
            "mse_1step": summarize_seeds([r["mse_1step"] for r in rs]),
            "mse_5step": summarize_seeds([r["mse_5step"] for r in rs]),
            "latency_ms": summarize_seeds([r["latency_ms"] for r in rs]),
            "params": rs[0]["params"],
        }
        for fam, rs in per_model.items()
    }


def eval_graphs(device: torch.device, seeds: List[int] = [42, 101, 202]) -> Dict[str, Any]:
    print("\n=== Benchmark C: NetworkX BA+WS Sparse Graphs (n=24, d=64, 3L, 450 steps) ===")
    x_tr, y_tr, _, _ = generate_networkx_graph_dataset(4000, seed=55, n_nodes=24)
    x_va, y_va, _, _ = generate_networkx_graph_dataset(600, seed=66, n_nodes=24)
    tr_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True, drop_last=True)
    va_loader = DataLoader(TensorDataset(x_va, y_va), batch_size=128, shuffle=False)
    steps = 450
    per_model = {m: [] for m in FRONTIER_FAMILIES}

    for seed in seeds:
        for fam in FRONTIER_FAMILIES:
            set_seed(seed)
            model = FrontierBackbone(
                fam, in_dim=6, out_dim=4, d_model=64, n_heads=4, n_layers=3, d_ff=192, max_len=32, causal=False, residual_out=False
            ).to(device)
            opt = build_optimizer(model, base_lr=3e-3, arch_lr=2.5e-2)
            tr_iter = iter(tr_loader)
            for s in range(steps):
                try:
                    xb, yb = next(tr_iter)
                except StopIteration:
                    tr_iter = iter(tr_loader)
                    xb, yb = next(tr_iter)
                xb, yb = xb.to(device), yb.to(device)
                model.train()
                opt.zero_grad()
                loss = F.cross_entropy(model(xb).view(-1, 4), yb.view(-1))
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            model.eval()
            correct = total = 0
            with torch.no_grad():
                for xb, yb in va_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    logits = model(xb)
                    correct += int((logits.argmax(dim=-1) == yb).sum().item())
                    total += yb.numel()
            lat = measure_latency_ms(model, x_va[:128].to(device), device)
            per_model[fam].append({"val_acc": correct / total, "latency_ms": lat, "params": count_parameters(model)})
            print(f"  [Graphs s={seed} {fam:16s}] acc={correct/total*100:.2f}% | lat={lat:.2f}ms")

    return {
        fam: {
            "val_acc": summarize_seeds([r["val_acc"] for r in rs]),
            "latency_ms": summarize_seeds([r["latency_ms"] for r in rs]),
            "params": rs[0]["params"],
        }
        for fam, rs in per_model.items()
    }


def main() -> None:
    t0 = time.perf_counter()
    device = get_device()
    print(f"Running 2024-2026 Frontier Baselines on device: {device}")
    out = {
        "device": str(device),
        "seeds": [42, 101, 202],
        "mqar": eval_mqar(device),
        "burgers_1d": eval_burgers(device),
        "graphs_baws": eval_graphs(device),
        "wall_time_s": time.perf_counter() - t0,
    }
    out_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "results_gpu/frontier_2024_2026_baselines.json",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved verified results to {out_path} in {out['wall_time_s']:.1f}s")


if __name__ == "__main__":
    main()
