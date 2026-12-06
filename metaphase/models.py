"""Unified Model Families for MetaPhase (Vision, Sequence, Graph, PDE, RL)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from metaphase.operators import (
    CompilableActivation,
    CompilableNorm,
    GatedDiagonalSSM,
    GeometricLocalKernel,
    GlobalAttentionOp,
    LearnableCrossLayerRouter,
    MultiScaleSpatialOp,
    OnlineFastWeightTTT,
    RMSNorm,
    UniversalOperatorBank,
)


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


class MetaPhaseLayer(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        causal: bool = False,
        n_bins: int = 10,
        chunk_size: int = 16,
        circular_1d: bool = False,
        grid_hw: Optional[int] = None,
        fixed_op: Optional[str] = None,
        include_multiscale: bool = False,
    ) -> None:
        super().__init__()
        self.router = LearnableCrossLayerRouter(layer_idx + 1)
        self.norm1 = CompilableNorm(d_model)
        self.fixed_op = fixed_op
        if fixed_op is None:
            self.op_bank = UniversalOperatorBank(
                d_model, n_heads, causal=causal, n_bins=n_bins, chunk_size=chunk_size, circular_1d=circular_1d, grid_hw=grid_hw, include_multiscale=include_multiscale
            )
        elif fixed_op == "local_kernel":
            self.op_bank = GeometricLocalKernel(
                d_model, n_heads, n_bins=n_bins, causal=causal, circular_1d=circular_1d, grid_hw=grid_hw
            )
        elif fixed_op == "ssm_linear":
            self.op_bank = GatedDiagonalSSM(d_model, n_heads, chunk_size=chunk_size, causal=causal)
        elif fixed_op == "fast_weight_ttt":
            self.op_bank = OnlineFastWeightTTT(d_model, n_heads, chunk_size=chunk_size, causal=causal)
        elif fixed_op == "global_attn":
            self.op_bank = GlobalAttentionOp(d_model, n_heads, causal=causal)
        elif fixed_op == "multiscale_spatial":
            self.op_bank = MultiScaleSpatialOp(
                d_model, n_heads, causal=causal, circular_1d=circular_1d, grid_hw=grid_hw
            )
        else:
            raise ValueError(f"Unknown fixed_op: {fixed_op}")

        self.norm2 = CompilableNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.act = CompilableActivation(d_ff)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(
        self,
        states: List[torch.Tensor],
        rel_bins: Optional[torch.Tensor] = None,
        local_mask: Optional[torch.Tensor] = None,
        forced_op: Optional[str] = None,
    ) -> torch.Tensor:
        base = self.router(states)
        if self.fixed_op is None:
            h = base + self.op_bank(self.norm1(base), rel_bins=rel_bins, local_mask=local_mask, forced_op=forced_op)
        else:
            h = base + self.op_bank(self.norm1(base), rel_bins=rel_bins, local_mask=local_mask)
        h = h + self.w2(self.act(self.w1(self.norm2(h))))
        return h


class MetaPhaseNet(nn.Module):
    """Unified backbone supporting Vision, Sequence/Text, Physics PDEs, and Graphs."""

    def __init__(
        self,
        in_dim: Optional[int] = None,
        vocab_size: Optional[int] = None,
        out_dim: int = 64,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int = 192,
        max_len: int = 2048,
        causal: bool = False,
        n_bins: int = 10,
        chunk_size: int = 16,
        circular_1d: bool = False,
        grid_hw: Optional[int] = None,
        pooling: str = "none",  # "none", "mean"
        residual_out: bool = False,
        fixed_op: Optional[str] = None,
        compile_fixed_submodules: bool = False,
        include_multiscale: bool = False,
    ) -> None:
        super().__init__()
        self.pooling = pooling
        self.residual_out = residual_out
        self.fixed_op = fixed_op

        self.tok_emb = nn.Embedding(vocab_size, d_model) if vocab_size is not None else None
        self.in_proj = nn.Linear(in_dim, d_model) if in_dim is not None else None
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.pos_scale = nn.Parameter(torch.ones(1))

        self.layers = nn.ModuleList(
            [
                MetaPhaseLayer(
                    i,
                    d_model,
                    n_heads,
                    d_ff,
                    causal=causal,
                    n_bins=n_bins,
                    chunk_size=chunk_size,
                    circular_1d=circular_1d,
                    grid_hw=grid_hw,
                    fixed_op=fixed_op,
                    include_multiscale=include_multiscale,
                )
                for i in range(n_layers)
            ]
        )
        self.out_norm = CompilableNorm(d_model)
        self.head = nn.Linear(d_model, out_dim, bias=False)
        self.is_compiled = False

        if compile_fixed_submodules:
            for l in self.layers:
                l.norm1.compiled_name = "rmsnorm"
                l.norm2.compiled_name = "rmsnorm"
                l.act.compiled_name = "gelu"
                l.norm1.logits.requires_grad_(False)
                l.norm2.logits.requires_grad_(False)
                l.act.logits.requires_grad_(False)
                l.router.logits.requires_grad_(False)
            self.out_norm.compiled_name = "rmsnorm"
            self.out_norm.logits.requires_grad_(False)

    def set_temperature(self, tau: float) -> None:
        if self.fixed_op is not None:
            return
        for l in self.layers:
            l.op_bank.set_temperature(tau)

    def expected_metabolic_cost(self, seq_len: int) -> torch.Tensor:
        if self.fixed_op is not None:
            return torch.tensor(0.0, device=self.pos_scale.device)
        return torch.stack([l.op_bank.expected_cost(seq_len) for l in self.layers]).mean()

    def compile_layer(self, layer_idx: int) -> Dict[str, Any]:
        """Progressive staged crystallization (biological myelination) for one layer."""
        l = self.layers[layer_idx]
        op_w = l.op_bank.compile_top1() if self.fixed_op is None else self.fixed_op
        act_w = l.act.compile_top1()
        n1_w = l.norm1.compile_top1()
        n2_w = l.norm2.compile_top1()
        if all((self.fixed_op is not None or ly.op_bank.compiled_op is not None) for ly in self.layers):
            self.out_norm.compile_top1()
            self.is_compiled = True
        return {"op": op_w, "act": act_w, "norms": (n1_w, n2_w)}

    def compile_full(self) -> Dict[str, Any]:
        ops, acts, norms = [], [], []
        for idx in range(len(self.layers)):
            res = self.compile_layer(idx)
            if self.fixed_op is None:
                ops.append(res["op"])
            acts.append(res["act"])
            norms.append(res["norms"])
        out_n = self.out_norm.compiled_name or self.out_norm.compile_top1()
        self.is_compiled = True
        return {"ops": ops, "acts": acts, "norms": norms, "out_norm": out_n}

    def export_architecture(self) -> Dict[str, Any]:
        info = []
        for l in self.layers:
            entry: Dict[str, Any] = {
                "act_winner": l.act.compiled_name or l.act.BASIS_NAMES[int(torch.argmax(l.act.logits).item())],
                "act_probs": l.act.pre_compile_probs or l.act.get_weights().detach().cpu().tolist(),
                "norm1_winner": l.norm1.compiled_name or l.norm1.BASIS_NAMES[int(torch.argmax(l.norm1.logits).item())],
                "norm2_winner": l.norm2.compiled_name or l.norm2.BASIS_NAMES[int(torch.argmax(l.norm2.logits).item())],
                "router_weights": l.router.get_weights().detach().cpu().tolist(),
            }
            if self.fixed_op is None:
                entry["op_winner"] = l.op_bank.compiled_op or l.op_bank.OP_NAMES[int(torch.argmax(l.op_bank.logits).item())]
                entry["op_probs"] = l.op_bank.pre_compile_probs or l.op_bank.get_probs().detach().cpu().tolist()
            else:
                entry["op_winner"] = self.fixed_op
            info.append(entry)
        return {"layers": info}

    def forward(
        self,
        x: torch.Tensor,
        rel_bins: Optional[torch.Tensor] = None,
        local_mask: Optional[torch.Tensor] = None,
        forced_op: Optional[str] = None,
        forced_ops: Optional[List[Optional[str]]] = None,
    ) -> torch.Tensor:
        n = x.shape[1]
        pos = torch.arange(n, device=x.device).unsqueeze(0)
        if self.tok_emb is not None:
            h0 = self.tok_emb(x) + self.pos_scale * self.pos_emb(pos)
        else:
            h0 = self.in_proj(x) + self.pos_scale * self.pos_emb(pos)

        states = [h0]
        for idx, l in enumerate(self.layers):
            f_op = forced_ops[idx] if forced_ops is not None else forced_op
            states.append(l(states, rel_bins=rel_bins, local_mask=local_mask, forced_op=f_op))
        h = self.out_norm(states[-1])
        if self.pooling == "mean":
            h = h.mean(dim=1)
        out = self.head(h)
        if self.residual_out and self.tok_emb is None and out.shape == x.shape:
            out = x + out
        return out


class FixedCNN2D(nn.Module):
    """Standard 2D Convolutional Neural Network baseline for Vision."""

    def __init__(self, grid_hw: int = 8, in_ch: int = 1, d_model: int = 64, n_layers: int = 3, out_dim: int = 10) -> None:
        super().__init__()
        self.grid_hw = grid_hw
        self.in_ch = in_ch
        self.stem = nn.Conv2d(in_ch, d_model, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(d_model, d_model, kernel_size=3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(d_model, d_model, kernel_size=1),
                )
                for _ in range(n_layers)
            ]
        )
        self.norms = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
        self.head = nn.Linear(d_model, out_dim)

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        b = x.shape[0]
        h = F.gelu(self.stem(x.view(b, self.grid_hw, self.grid_hw, self.in_ch).permute(0, 3, 1, 2)))
        for blk, nrm in zip(self.blocks, self.norms):
            h_n = nrm(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            h = h + blk(h_n)
        return self.head(h.mean(dim=(2, 3)))


class MLPMixerBlock(nn.Module):
    def __init__(self, n_tokens: int, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.tok_mlp = nn.Sequential(
            nn.Linear(n_tokens, n_tokens * 2),
            nn.GELU(),
            nn.Linear(n_tokens * 2, n_tokens),
        )
        self.norm2 = RMSNorm(d_model)
        self.ch_mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.tok_mlp(self.norm1(x).transpose(1, 2)).transpose(1, 2)
        x = x + self.ch_mlp(self.norm2(x))
        return x


class MLPMixer(nn.Module):
    """All-MLP Token-Mixing + Channel-Mixing baseline (Vision, Graph, PDE)."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        n_tokens: int,
        d_model: int = 64,
        n_layers: int = 3,
        d_ff: int = 192,
        pooling: str = "none",
        residual_out: bool = False,
    ) -> None:
        super().__init__()
        self.pooling = pooling
        self.residual_out = residual_out
        self.in_proj = nn.Linear(in_dim, d_model)
        self.blocks = nn.ModuleList([MLPMixerBlock(n_tokens, d_model, d_ff) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, out_dim)

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        if self.pooling == "mean":
            h = h.mean(dim=1)
        out = self.head(h)
        if self.residual_out and out.shape == x.shape:
            out = x + out
        return out


# ==============================================================================
# REINFORCEMENT LEARNING AGENTS
# ==============================================================================


class StaticPolicyRL(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, d_hidden: int = 48) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, d_hidden), nn.GELU(), nn.Linear(d_hidden, act_dim))
        self.val = nn.Sequential(nn.Linear(obs_dim, d_hidden), nn.GELU(), nn.Linear(d_hidden, 1))

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, 1, device=device)

    def step_forward(self, obs, state, prev_phi=None, prev_oh=None, prev_rew=None, prev_prob=None):
        return self.net(obs), self.val(obs).squeeze(-1), state, obs


class RecurrentRL_GRU(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, d_hidden: int = 48) -> None:
        super().__init__()
        self.gru = nn.GRUCell(obs_dim + act_dim + 1, d_hidden)
        self.pi = nn.Linear(d_hidden, act_dim)
        self.v = nn.Linear(d_hidden, 1)
        self.d_hidden = d_hidden
        self.act_dim = act_dim

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.d_hidden, device=device)

    def step_forward(self, obs, state, prev_phi=None, prev_oh=None, prev_rew=None, prev_prob=None):
        b = obs.shape[0]
        p_oh = prev_oh if prev_oh is not None else torch.zeros(b, self.act_dim, device=obs.device)
        p_rw = prev_rew if prev_rew is not None else torch.zeros(b, 1, device=obs.device)
        h = self.gru(torch.cat([obs, p_oh, p_rw], dim=-1), state)
        return self.pi(h), self.v(h).squeeze(-1), h, h


class RecurrentRL_LSTM(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, d_hidden: int = 48) -> None:
        super().__init__()
        self.lstm = nn.LSTMCell(obs_dim + act_dim + 1, d_hidden)
        self.pi = nn.Linear(d_hidden, act_dim)
        self.v = nn.Linear(d_hidden, 1)
        self.d_hidden = d_hidden
        self.act_dim = act_dim

    def init_state(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.zeros(batch_size, self.d_hidden, device=device),
            torch.zeros(batch_size, self.d_hidden, device=device),
        )

    def step_forward(self, obs, state, prev_phi=None, prev_oh=None, prev_rew=None, prev_prob=None):
        b = obs.shape[0]
        p_oh = prev_oh if prev_oh is not None else torch.zeros(b, self.act_dim, device=obs.device)
        p_rw = prev_rew if prev_rew is not None else torch.zeros(b, 1, device=obs.device)
        h, c = self.lstm(torch.cat([obs, p_oh, p_rw], dim=-1), state)
        return self.pi(h), self.v(h).squeeze(-1), (h, c), h


class MetaPhaseRLAgent(nn.Module):
    """RL agent whose policy weights W_t self-modify online via 3-factor reward + sensorimotor plasticity."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        d_hidden: int = 48,
        feedback_dim: int = 0,
        dual_path: bool = False,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.d_hidden = d_hidden
        self.feedback_dim = feedback_dim
        self.dual_path = dual_path

        self.obs_enc = nn.Linear(obs_dim, d_hidden)
        self.norm = CompilableNorm(d_hidden)
        self.act_fn = CompilableActivation(d_hidden)

        mod_in_dim = 2 + feedback_dim + (act_dim if (dual_path and feedback_dim > 0) else 0)
        self.mod_net = nn.Sequential(nn.Linear(mod_in_dim, 32), nn.Tanh(), nn.Linear(32, 2))
        self.eta_scale = nn.Parameter(torch.tensor(0.8))
        self.W0 = nn.Parameter(torch.zeros(1, d_hidden, act_dim))
        self.value_head = nn.Linear(d_hidden + 1, 1)

        if dual_path:
            self.slow_head = nn.Linear(d_hidden, act_dim)
            if feedback_dim > 0:
                self.fb_enc = nn.Linear(feedback_dim, d_hidden)
                self.eta_fb = nn.Parameter(torch.tensor(0.8))

    def compile_full(self) -> None:
        self.norm.compile_top1()
        self.act_fn.compile_top1()

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return self.W0.expand(batch_size, -1, -1).clone()

    def step_forward(
        self,
        obs: torch.Tensor,
        W: torch.Tensor,
        prev_phi: Optional[torch.Tensor] = None,
        prev_act_oh: Optional[torch.Tensor] = None,
        prev_rew: Optional[torch.Tensor] = None,
        prev_prob: Optional[torch.Tensor] = None,
        extra_feedback: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if prev_phi is not None and prev_act_oh is not None and prev_rew is not None and prev_prob is not None:
            parts = [prev_rew, prev_prob]
            if self.feedback_dim > 0:
                if extra_feedback is None:
                    extra_feedback = torch.zeros(obs.shape[0], self.feedback_dim, device=obs.device)
                if self.dual_path:
                    parts.append(prev_act_oh)
                parts.append(extra_feedback)
            mod_out = self.mod_net(torch.cat(parts, dim=-1))
            signed_mod = torch.tanh(mod_out[:, 0:1]).unsqueeze(-1)
            alpha = torch.sigmoid(mod_out[:, 1:2] + 2.0).unsqueeze(-1)
            eta = F.softplus(self.eta_scale)
            hebb = torch.bmm(prev_phi.unsqueeze(2), prev_act_oh.unsqueeze(1))
            delta_W = eta * signed_mod * hebb
            if self.dual_path and self.feedback_dim > 0 and extra_feedback is not None:
                fb_feat = F.normalize(torch.tanh(self.fb_enc(extra_feedback)), dim=-1, eps=1e-6)
                delta_W = delta_W + F.softplus(self.eta_fb) * torch.bmm(fb_feat.unsqueeze(2), prev_act_oh.unsqueeze(1))
            W = alpha * W + delta_W
            w_norm = W.norm(dim=(-2, -1), keepdim=True)
            W = W * torch.clamp(8.0 / (w_norm + 1e-6), max=1.0)

        phi = F.normalize(self.act_fn(self.norm(self.obs_enc(obs))), dim=-1, eps=1e-6)
        logits = torch.bmm(phi.unsqueeze(1), W).squeeze(1)
        if self.dual_path:
            logits = logits + self.slow_head(phi)
        rew_feat = prev_rew if prev_rew is not None else torch.zeros(obs.shape[0], 1, device=obs.device)
        val = self.value_head(torch.cat([phi, rew_feat], dim=-1)).squeeze(-1)
        return logits, val, W, phi
