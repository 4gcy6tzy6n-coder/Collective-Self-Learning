"""Unified 5-Primitive Primal-Dual Operator Bank and Compilable Sub-Modules.

Primitives spanned by UniversalOperatorBank:
  1. GeometricLocalKernel (CNN / 1D Conv / GNN localized mixing, O(N))
  2. GatedDiagonalSSM     (Mamba/LRU-style gated exponential-decay scan, O(N))
  3. OnlineFastWeightTTT  (Primal Delta-Rule test-time fast-weight learner, O(N))
  4. GlobalAttentionOp    (Dual RKHS non-parametric content attention, O(N^2))
  5. IdentityOp           (Metabolic depth-pruning bypass, O(1))

Plus CompilableActivation, CompilableNorm, and LearnableCrossLayerRouter.
"""

from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt() * self.weight


class CompilableActivation(nn.Module):
    """Differentiable mixture over {GELU, SiLU, ReLU, Tanh, Identity} with Top-1 compile."""

    BASIS_NAMES = ("gelu", "silu", "relu", "tanh", "identity")

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.logits = nn.Parameter(torch.tensor([0.5, 0.0, 0.0, 0.0, -0.5]))
        self.scale = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.compiled_name: Optional[str] = None
        self.pre_compile_probs: Optional[List[float]] = None

    def get_weights(self) -> torch.Tensor:
        return F.softmax(self.logits, dim=0)

    def compile_top1(self) -> str:
        with torch.no_grad():
            self.pre_compile_probs = self.get_weights().detach().cpu().tolist()
            winner = self.BASIS_NAMES[int(torch.argmax(self.logits).item())]
        self.compiled_name = winner
        self.logits.requires_grad_(False)
        return winner

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.compiled_name is not None:
            if self.compiled_name == "gelu":
                y = F.gelu(x)
            elif self.compiled_name == "silu":
                y = F.silu(x)
            elif self.compiled_name == "relu":
                y = F.relu(x)
            elif self.compiled_name == "tanh":
                y = torch.tanh(x)
            else:
                y = x
            return y * self.scale + self.bias

        w = self.get_weights()
        stacked = torch.stack([F.gelu(x), F.silu(x), F.relu(x), torch.tanh(x), x], dim=0)
        view_shape = (5,) + (1,) * x.ndim
        return (w.view(view_shape) * stacked).sum(dim=0) * self.scale + self.bias


class CompilableNorm(nn.Module):
    """Differentiable mixture over {RMSNorm, LayerNorm, DynamicTanh, Identity} with Top-1 compile."""

    BASIS_NAMES = ("rmsnorm", "layernorm", "dyntanh", "identity")

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.logits = nn.Parameter(torch.tensor([0.5, 0.2, 0.0, -0.5]))
        self.ln_weight = nn.Parameter(torch.ones(d_model))
        self.ln_bias = nn.Parameter(torch.zeros(d_model))
        self.rms_weight = nn.Parameter(torch.ones(d_model))
        self.dyt_alpha = nn.Parameter(torch.tensor(0.5))
        self.dyt_gamma = nn.Parameter(torch.ones(d_model))
        self.dyt_beta = nn.Parameter(torch.zeros(d_model))
        self.out_weight = nn.Parameter(torch.ones(d_model))
        self.compiled_name: Optional[str] = None
        self.pre_compile_probs: Optional[List[float]] = None

    def get_weights(self) -> torch.Tensor:
        return F.softmax(self.logits, dim=0)

    def compile_top1(self) -> str:
        with torch.no_grad():
            self.pre_compile_probs = self.get_weights().detach().cpu().tolist()
            winner = self.BASIS_NAMES[int(torch.argmax(self.logits).item())]
        self.compiled_name = winner
        self.logits.requires_grad_(False)
        return winner

    def _apply_one(self, x: torch.Tensor, name: str) -> torch.Tensor:
        if name == "rmsnorm":
            return x * x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt() * self.rms_weight
        if name == "layernorm":
            return F.layer_norm(x, (self.d_model,), self.ln_weight, self.ln_bias, self.eps)
        if name == "dyntanh":
            return torch.tanh(self.dyt_alpha * x) * self.dyt_gamma + self.dyt_beta
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.compiled_name is not None:
            return self._apply_one(x, self.compiled_name) * self.out_weight

        w = self.get_weights()
        stacked = torch.stack(
            [
                self._apply_one(x, "rmsnorm"),
                self._apply_one(x, "layernorm"),
                self._apply_one(x, "dyntanh"),
                x,
            ],
            dim=0,
        )
        view_shape = (4,) + (1,) * x.ndim
        return (w.view(view_shape) * stacked).sum(dim=0) * self.out_weight


class LearnableCrossLayerRouter(nn.Module):
    def __init__(self, num_sources: int) -> None:
        super().__init__()
        init = torch.full((num_sources,), -2.0)
        init[-1] = 2.0
        self.logits = nn.Parameter(init)

    def get_weights(self) -> torch.Tensor:
        return F.softmax(self.logits, dim=0)

    def forward(self, states: List[torch.Tensor]) -> torch.Tensor:
        w = self.get_weights()
        stacked = torch.stack(states, dim=0)
        view_shape = (len(states),) + (1,) * states[0].ndim
        return (w.view(view_shape) * stacked).sum(dim=0)


class GeometricLocalKernel(nn.Module):
    """Domain-agnostic local geometric/neighborhood operator (CNN / 1D Conv / GNN)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_bins: int = 10,
        kernel_size_1d: int = 5,
        causal: bool = False,
        circular_1d: bool = False,
        grid_hw: Optional[int] = None,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.n_bins = n_bins
        self.kernel_size_1d = kernel_size_1d
        self.causal = causal
        self.circular_1d = circular_1d
        self.grid_hw = grid_hw

        self.in_proj = nn.Linear(d_model, d_model * 2, bias=False)
        if grid_hw is not None:
            self.dw_conv2d = nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, groups=d_model, bias=True)
        elif n_bins > 0:
            self.bin_kernel = nn.Parameter(torch.randn(d_model, n_bins) * (1.0 / math.sqrt(n_bins)))
        else:
            self.dw_conv1d = nn.Conv1d(d_model, d_model, kernel_size=kernel_size_1d, groups=d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        rel_bins: Optional[torch.Tensor] = None,
        local_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        v, gate = self.in_proj(x).chunk(2, dim=-1)
        if self.grid_hw is not None:
            b, n, d = v.shape
            hw = self.grid_hw
            v2d = v.view(b, hw, hw, d).permute(0, 3, 1, 2).contiguous()
            local_out = self.dw_conv2d(v2d).permute(0, 2, 3, 1).contiguous().view(b, n, d)
        elif rel_bins is None:
            vt = v.transpose(1, 2)
            if self.causal:
                vt = F.pad(vt, (self.kernel_size_1d - 1, 0))
            else:
                pl = (self.kernel_size_1d - 1) // 2
                pr = self.kernel_size_1d - 1 - pl
                mode = "circular" if self.circular_1d else "constant"
                vt = F.pad(vt, (pl, pr), mode=mode)
            local_out = self.dw_conv1d(vt).transpose(1, 2)
        else:
            if rel_bins.ndim == 2:
                onehot = F.one_hot(rel_bins, num_classes=self.n_bins).to(v.dtype)
                if local_mask is not None:
                    onehot = onehot * local_mask.unsqueeze(-1).to(v.dtype)
                spatial_w = torch.matmul(onehot, self.bin_kernel.t())
                local_out = torch.einsum("ijd,bjd->bid", spatial_w, v)
            else:
                onehot = F.one_hot(rel_bins, num_classes=self.n_bins).to(v.dtype)
                if local_mask is not None:
                    onehot = onehot * local_mask.unsqueeze(-1).to(v.dtype)
                spatial_w = torch.matmul(onehot, self.bin_kernel.t())
                local_out = torch.einsum("bijd,bjd->bid", spatial_w, v)
        return self.out_proj(local_out * F.silu(gate))


class GatedDiagonalSSM(nn.Module):
    """O(N) Mamba/LRU-style Gated Diagonal State-Space Recurrence via exact chunked scan."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        chunk_size: int = 16,
        causal: bool = True,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.chunk_size = chunk_size
        self.causal = causal

        self.in_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.a_proj = nn.Linear(d_model, n_heads)
        self.b_proj = nn.Linear(d_model, d_model)
        nn.init.constant_(self.a_proj.bias, -1.5)  # exp(-softplus(-1.5)) ~ 0.82 retention
        self.out_norm = RMSNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def _chunk_scan(
        self,
        u: torch.Tensor,
        log_a: torch.Tensor,
        b_gate: torch.Tensor,
    ) -> torch.Tensor:
        # u, b_gate: [B, H, T, d_h]; log_a: [B, H, T, 1] <= 0 (Mamba-2 SSD scalar-A form)
        b, h, t, d_h = u.shape
        c = self.chunk_size if t <= 256 else max(self.chunk_size, 32)
        pad_len = (c - (t % c)) % c
        if pad_len > 0:
            u = F.pad(u, (0, 0, 0, pad_len))
            log_a = F.pad(log_a, (0, 0, 0, pad_len), value=0.0)
            b_gate = F.pad(b_gate, (0, 0, 0, pad_len), value=0.0)

        n_chunks = u.shape[2] // c
        bu = (b_gate * u).view(b, h, n_chunks, c, d_h)
        la = log_a.view(b, h, n_chunks, c, 1)
        tril = torch.tril(torch.ones(c, c, device=u.device, dtype=torch.bool), diagonal=0)

        h_state = torch.zeros(b, h, d_h, device=u.device, dtype=u.dtype)
        outs: List[torch.Tensor] = []
        for idx in range(n_chunks):
            la_c = la[:, :, idx]  # [B, H, C, 1] <= 0
            bu_c = bu[:, :, idx]  # [B, H, C, d_h]
            p_c = torch.cumsum(la_c, dim=2)  # [B, H, C, 1] <= 0
            # Mask upper triangle BEFORE exp so exp never sees positive exponents (avoids inf * 0 = NaN)
            diff = (p_c - p_c.transpose(-2, -1)).masked_fill(~tril.view(1, 1, c, c), -30.0).clamp(-30.0, 0.0)
            decay_mat = torch.exp(diff) * tril.view(1, 1, c, c).to(u.dtype)  # [B, H, C, C]
            y_intra = torch.matmul(decay_mat, bu_c)  # [B, H, C, d_h]
            y_inter = torch.exp(p_c.clamp(min=-30.0)) * h_state.unsqueeze(2)
            y_c = y_intra + y_inter
            outs.append(y_c)
            h_state = y_c[:, :, -1, :]

        return torch.cat(outs, dim=2)[:, :, :t, :]

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        b, t, _ = x.shape
        u, z = self.in_proj(x).chunk(2, dim=-1)
        u = u.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        log_a = -F.softplus(self.a_proj(x)).transpose(1, 2).unsqueeze(-1)  # [B, H, T, 1]
        b_gate = torch.sigmoid(self.b_proj(x)).view(b, t, self.n_heads, self.d_head).transpose(1, 2)

        if self.causal:
            y = self._chunk_scan(u, log_a, b_gate)
        else:
            half = self.n_heads // 2
            yf = self._chunk_scan(u[:, :half], log_a[:, :half], b_gate[:, :half])
            yb = self._chunk_scan(
                u[:, half:].flip(2), log_a[:, half:].flip(2), b_gate[:, half:].flip(2)
            ).flip(2)
            y = torch.cat([yf, yb], dim=1)

        y = y.transpose(1, 2).contiguous().view(b, t, self.d_model)
        y = self.out_norm(y) * F.silu(z)
        return self.out_proj(y)


class OnlineFastWeightTTT(nn.Module):
    """O(N) Online Self-Learning Fast-Weight / Delta-Rule Test-Time Training Mixer."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        chunk_size: int = 16,
        causal: bool = True,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.chunk_size = chunk_size
        self.causal = causal

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.eta_proj = nn.Linear(d_model, n_heads)
        self.alpha_proj = nn.Linear(d_model, n_heads)
        nn.init.constant_(self.eta_proj.bias, 0.5)
        nn.init.constant_(self.alpha_proj.bias, 2.0)

        self.W0 = nn.Parameter(torch.randn(1, n_heads, self.d_head, self.d_head) * 0.02)
        self.out_norm = RMSNorm(self.d_head)

    def _run_directional(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        eta: torch.Tensor,
        alpha: torch.Tensor,
        W_init: torch.Tensor,
    ) -> torch.Tensor:
        b, h, t, d_h = q.shape
        c = self.chunk_size if t <= 256 else max(self.chunk_size, 32)
        pad_len = (c - (t % c)) % c
        if pad_len > 0:
            q = F.pad(q, (0, 0, 0, pad_len))
            k = F.pad(k, (0, 0, 0, pad_len))
            v = F.pad(v, (0, 0, 0, pad_len))
            eta = F.pad(eta, (0, 0, 0, pad_len))
            alpha = F.pad(alpha, (0, 0, 0, pad_len), value=1.0)

        n_chunks = q.shape[2] // c
        q_c = q.view(b, h, n_chunks, c, d_h)
        k_c = k.view(b, h, n_chunks, c, d_h)
        v_c = v.view(b, h, n_chunks, c, d_h)
        eta_c = eta.view(b, h, n_chunks, c, 1) * (1.0 / math.sqrt(c))
        alpha_c = alpha.view(b, h, n_chunks, c, 1)
        tril = torch.tril(torch.ones(c, c, device=q.device, dtype=torch.bool), diagonal=0)

        W = W_init
        outs: List[torch.Tensor] = []
        for idx in range(n_chunks):
            qc = q_c[:, :, idx]
            kc = k_c[:, :, idx]
            vc = v_c[:, :, idx]
            etac = eta_c[:, :, idx]
            alphac = alpha_c[:, :, idx].mean(dim=2, keepdim=True)

            err = torch.matmul(kc, W) - vc
            w_err = etac * err
            y_prev = torch.matmul(qc, W)
            intra = torch.matmul(qc, kc.transpose(-2, -1)).masked_fill(~tril.view(1, 1, c, c), 0.0)
            outs.append(y_prev - torch.matmul(intra, w_err))

            grad_W = torch.matmul(kc.transpose(-2, -1), w_err)
            W = alphac * W - grad_W
            w_norm = W.norm(dim=(-2, -1), keepdim=True)
            W = W * torch.clamp(6.0 / (w_norm + 1e-6), max=1.0)

        return torch.cat(outs, dim=2)[:, :, :t, :]

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        b, t, _ = x.shape
        q = F.normalize(self.q_proj(x).view(b, t, self.n_heads, self.d_head).transpose(1, 2), dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(x).view(b, t, self.n_heads, self.d_head).transpose(1, 2), dim=-1, eps=1e-6)
        v = self.v_proj(x).view(b, t, self.n_heads, self.d_head).transpose(1, 2)

        eta = torch.sigmoid(self.eta_proj(x)).transpose(1, 2).unsqueeze(-1) * 1.5
        alpha = 0.5 + 0.5 * torch.sigmoid(self.alpha_proj(x)).transpose(1, 2).unsqueeze(-1)
        W_init = self.W0.expand(b, -1, -1, -1)

        if self.causal:
            out = self._run_directional(q, k, v, eta, alpha, W_init)
        else:
            half = self.n_heads // 2
            out_f = self._run_directional(q[:, :half], k[:, :half], v[:, :half], eta[:, :half], alpha[:, :half], W_init[:, :half])
            out_b = self._run_directional(
                q[:, half:].flip(2), k[:, half:].flip(2), v[:, half:].flip(2),
                eta[:, half:].flip(2), alpha[:, half:].flip(2), W_init[:, half:]
            ).flip(2)
            out = torch.cat([out_f, out_b], dim=1)

        out = self.out_norm(out).transpose(1, 2).contiguous().view(b, t, self.d_model)
        return self.o_proj(out)


class GlobalAttentionOp(nn.Module):
    """O(N^2) Dual RKHS Global Content-Based Attention."""

    def __init__(self, d_model: int, n_heads: int, causal: bool = False, fixed_std: bool = False) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.causal = causal
        self.fixed_std = fixed_std

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        if not fixed_std:
            self.log_temp = nn.Parameter(torch.full((1, n_heads, 1, 1), -0.5 * math.log(self.d_head)))

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        b, n, _ = x.shape
        q = self.q_proj(x).view(b, n, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(b, n, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(b, n, self.n_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1))
        if self.fixed_std:
            scores = scores / math.sqrt(self.d_head)
        else:
            scores = scores * torch.exp(torch.clamp(self.log_temp, min=-4.0, max=2.0))

        if self.causal:
            mask = torch.triu(torch.ones(n, n, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask.view(1, 1, n, n), -1e9)

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, n, self.d_model)
        return self.o_proj(out)


class IdentityOp(nn.Module):
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return torch.zeros_like(x)


class MultiScaleSpatialOp(nn.Module):
    """Domain-agnostic two-scale hierarchical spatial/sequence residual primitive (fine + 2x pooled coarse)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        causal: bool = False,
        circular_1d: bool = False,
        grid_hw: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.causal = causal
        self.circular_1d = circular_1d
        self.grid_hw = grid_hw
        self.in_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.fine_1d = nn.Conv1d(d_model, d_model, kernel_size=3, groups=d_model, bias=True)
        self.coarse_1d = nn.Conv1d(d_model, d_model, kernel_size=3, groups=d_model, bias=True)
        self.fine_2d = nn.Conv2d(d_model, d_model, kernel_size=3, groups=d_model, bias=True)
        self.coarse_2d = nn.Conv2d(d_model, d_model, kernel_size=3, groups=d_model, bias=True)
        self.coarse_mix = nn.Conv2d(d_model, d_model, kernel_size=1, bias=False)
        self.coarse_mix_1d = nn.Conv1d(d_model, d_model, kernel_size=1, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def _conv2d_pad(self, x2d: torch.Tensor, conv: nn.Conv2d) -> torch.Tensor:
        mode = "circular" if not self.causal else "constant"
        return conv(F.pad(x2d, (1, 1, 1, 1), mode=mode))

    def _conv1d_pad(self, x1d: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        if self.causal:
            return conv(F.pad(x1d, (2, 0)))
        mode = "circular" if self.circular_1d else "constant"
        return conv(F.pad(x1d, (1, 1), mode=mode))

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        b, n, d = x.shape
        v, g = self.in_proj(x).chunk(2, dim=-1)
        if self.grid_hw is not None and (self.grid_hw * self.grid_hw == n) and self.grid_hw >= 4:
            h_img = w_img = self.grid_hw
            v2d = v.transpose(1, 2).contiguous().view(b, d, h_img, w_img)
            fine = self._conv2d_pad(v2d, self.fine_2d)
            c_in = F.avg_pool2d(v2d, kernel_size=2, stride=2)
            c_feat = self.coarse_mix(F.silu(self._conv2d_pad(c_in, self.coarse_2d)))
            coarse = F.interpolate(c_feat, size=(h_img, w_img), mode="bilinear", align_corners=False)
            y = (fine + coarse).view(b, d, n).transpose(1, 2)
        else:
            v1d = v.transpose(1, 2)
            fine = self._conv1d_pad(v1d, self.fine_1d)
            if not self.causal and n >= 4:
                c_in = F.avg_pool1d(v1d, kernel_size=2, stride=2)
                c_feat = self.coarse_mix_1d(F.silu(self._conv1d_pad(c_in, self.coarse_1d)))
                coarse = F.interpolate(c_feat, size=n, mode="linear", align_corners=False)
            else:
                coarse = self.coarse_mix_1d(F.silu(self._conv1d_pad(v1d, self.coarse_1d)))
            y = (fine + coarse).transpose(1, 2)
        return self.o_proj(y * F.silu(g))


class UniversalOperatorBank(nn.Module):
    """5-Primitive (or optional 6-Primitive with MultiScaleSpatialOp) Differentiable Operator Selector."""

    OP_NAMES = ("local_kernel", "ssm_linear", "fast_weight_ttt", "global_attn", "identity")

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        causal: bool = False,
        n_bins: int = 10,
        chunk_size: int = 16,
        circular_1d: bool = False,
        grid_hw: Optional[int] = None,
        include_multiscale: bool = False,
    ) -> None:
        super().__init__()
        self.tau = 1.0
        self.include_multiscale = include_multiscale
        ops_dict = {
            "local_kernel": GeometricLocalKernel(
                d_model, n_heads, n_bins=n_bins, causal=causal, circular_1d=circular_1d, grid_hw=grid_hw
            ),
            "ssm_linear": GatedDiagonalSSM(d_model, n_heads, chunk_size=chunk_size, causal=causal),
            "fast_weight_ttt": OnlineFastWeightTTT(d_model, n_heads, chunk_size=chunk_size, causal=causal),
            "global_attn": GlobalAttentionOp(d_model, n_heads, causal=causal),
            "identity": IdentityOp(),
        }
        init_logits = [0.15, 0.15, 0.15, 0.15, -0.6]
        if include_multiscale:
            ops_dict["multiscale_spatial"] = MultiScaleSpatialOp(
                d_model, n_heads, causal=causal, circular_1d=circular_1d, grid_hw=grid_hw
            )
            self.OP_NAMES = self.OP_NAMES + ("multiscale_spatial",)
            init_logits.append(0.15)
        self.ops = nn.ModuleDict(ops_dict)
        self.logits = nn.Parameter(torch.tensor(init_logits, dtype=torch.float32))
        self.compiled_op: Optional[str] = None
        self.pre_compile_probs: Optional[List[float]] = None

    def set_temperature(self, tau: float) -> None:
        self.tau = max(float(tau), 0.1)

    def get_probs(self) -> torch.Tensor:
        return F.softmax(self.logits / self.tau, dim=0)

    def op_costs(self, seq_len: int, device: torch.device) -> torch.Tensor:
        attn_cost = max(0.85, (seq_len / 48.0) ** 1.15)
        vals = [0.12, 0.22, 0.35, attn_cost, 0.01]
        if self.include_multiscale:
            vals.append(0.18)
        return torch.tensor(vals, device=device, dtype=torch.float32)

    def expected_cost(self, seq_len: int) -> torch.Tensor:
        costs = self.op_costs(seq_len, self.logits.device)
        if self.compiled_op is not None:
            return costs[self.OP_NAMES.index(self.compiled_op)]
        return (self.get_probs() * costs).sum()

    def compile_top1(self) -> str:
        with torch.no_grad():
            self.pre_compile_probs = self.get_probs().detach().cpu().tolist()
            winner = self.OP_NAMES[int(torch.argmax(self.logits).item())]
        self.compiled_op = winner
        self.ops = nn.ModuleDict({winner: self.ops[winner]})
        self.logits.requires_grad_(False)
        return winner

    def forward(
        self,
        x: torch.Tensor,
        rel_bins: Optional[torch.Tensor] = None,
        local_mask: Optional[torch.Tensor] = None,
        forced_op: Optional[str] = None,
    ) -> torch.Tensor:
        if self.compiled_op is not None:
            return self.ops[self.compiled_op](x, rel_bins=rel_bins, local_mask=local_mask)
        if forced_op is not None:
            return self.ops[forced_op](x, rel_bins=rel_bins, local_mask=local_mask)

        probs = self.get_probs()
        outs = [
            self.ops[name](x, rel_bins=rel_bins, local_mask=local_mask)
            for name in self.OP_NAMES
        ]
        stacked = torch.stack(outs, dim=0)
        view_shape = (len(self.OP_NAMES),) + (1,) * x.ndim
        return (probs.view(view_shape) * stacked).sum(dim=0)
