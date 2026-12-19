"""Resumable Table 1 Panel (b) Supplement Runner (NAS 4^L, Classic Seq/Graph/PDE, & Classic RL).

Stages:
  - nas4l         : E10 4^L regret for DARTS_Full_960 and SPOS_Full_960 across 2L/3L/4L
  - classic_light : MQAR (CausalMLPMixer, LSTM, GRU) + 1D Burgers (TTT, LSTM, GRU) + Graphs (TTT, Conv1D, LSTM, GRU)
  - classic_rl    : Bandit Reversal + CartPole Flip (Transformer, SSM, TTT, Conv1D, MLPMixer)
  - classic_pde16 : GS-16^2 10-step MSE (TTT, LSTM, GRU)
  - classic_pde32_a : GS-32^2 ID+OOD1+OOD2 20-step MSE (Transformer, SSM, Conv1D, MLPMixer)
  - classic_pde32_b : GS-32^2 ID+OOD1+OOD2 20-step MSE (TTT, LSTM, GRU)
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import os
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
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
from metaphase.gpu_suite import (
    generate_2d_reaction_diffusion_pde,
    rollout_cartpole_dual,
    verify_vectorized_cartpole,
)
from metaphase.models import MetaPhaseNet, count_parameters
from metaphase.operators import RMSNorm
from metaphase.run_suite import rollout_contextual_rl
from metaphase.science_p0_suite import (
    BASE_COSTS4,
    OPS4,
    eval_loss_rho,
    generate_sequence_hybrid_v2,
)
from metaphase.science_r2_suite import generate_2d_pde_params
from metaphase.science_r3_suite import _standalone_eval_one
from metaphase.trainer import adiabatic_schedule, build_optimizer, measure_latency_ms, summarize_seeds

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_json(path: str) -> Dict[str, Any]:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"seeds": [42, 101, 202]}


def save_json(data: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


# ==============================================================================
# MODELS: CausalMLPMixer, Bidirectional/Causal RNNs, Bottlenecked 2D Mixer
# ==============================================================================
class CausalMLPMixerSeq(nn.Module):
    """Strictly causal 2x-expanded token-mixing + channel-mixing MLP for discrete MQAR."""

    def __init__(self, vocab_size: int, out_dim: int, d_model: int, n_layers: int, d_ff: int, seq_len: int) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len + 16, d_model)
        self.blocks = nn.ModuleList([_CausalMixerBlock(seq_len, d_model, d_ff) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        h = self.tok_emb(x) + self.pos_emb(torch.arange(t, device=x.device)).unsqueeze(0)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h))


class _CausalMixerBlock(nn.Module):
    def __init__(self, n_tokens: int, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.w1 = nn.Parameter(torch.randn(n_tokens * 2, n_tokens) * (1.0 / math.sqrt(n_tokens)))
        self.b1 = nn.Parameter(torch.zeros(n_tokens * 2))
        self.w2 = nn.Parameter(torch.randn(n_tokens, n_tokens * 2) * (1.0 / math.sqrt(n_tokens * 2)))
        self.b2 = nn.Parameter(torch.zeros(n_tokens))
        idx_t = torch.arange(n_tokens)
        idx_h = torch.arange(n_tokens * 2) // 2
        self.register_buffer("m1", (idx_h.unsqueeze(1) >= idx_t.unsqueeze(0)).float())
        self.register_buffer("m2", (idx_t.unsqueeze(1) >= idx_h.unsqueeze(0)).float())
        self.norm2 = RMSNorm(d_model)
        self.ch_mlp = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        h = self.norm1(x).transpose(1, 2)
        z = F.gelu(F.linear(h, self.w1[: 2 * t, :t] * self.m1[: 2 * t, :t], self.b1[: 2 * t]))
        x = x + F.linear(z, self.w2[:t, : 2 * t] * self.m2[:t, : 2 * t], self.b2[:t]).transpose(1, 2)
        return x + self.ch_mlp(self.norm2(x))


def verify_causal_mixer() -> None:
    m = CausalMLPMixerSeq(64, 64, 32, 3, 64, 48).eval()
    x1 = torch.randint(0, 64, (2, 48))
    x2 = x1.clone()
    x2[:, 24:] = (x2[:, 24:] + 7) % 64
    with torch.no_grad():
        diff = float((m(x1)[:, :24] - m(x2)[:, :24]).abs().max().item())
    assert diff == 0.0, f"CausalMLPMixer leaked future tokens: max_diff={diff}"


class RecurrentBackbone(nn.Module):
    """Parameter-matched LSTM/GRU wrapper for discrete (causal) or continuous (bidirectional) tasks."""

    def __init__(
        self,
        cell_type: str,
        in_dim: Optional[int] = None,
        vocab_size: Optional[int] = None,
        out_dim: int = 64,
        d_model: int = 64,
        n_layers: int = 3,
        max_len: int = 128,
        bidirectional: bool = False,
        residual_out: bool = False,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model) if vocab_size is not None else None
        self.in_proj = nn.Linear(in_dim, d_model) if in_dim is not None else None
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.pos_scale = nn.Parameter(torch.ones(1))
        self.residual_out = residual_out
        hid = d_model // 2 if bidirectional else d_model
        rnn_cls = nn.LSTM if cell_type == "LSTM" else nn.GRU
        self.rnn = rnn_cls(d_model, hid, num_layers=n_layers, batch_first=True, bidirectional=bidirectional)
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        pe = self.pos_emb(torch.arange(t, device=x.device)).unsqueeze(0) * self.pos_scale
        h = self.tok_emb(x) + pe if self.tok_emb is not None else self.in_proj(x) + pe
        y, _ = self.rnn(h)
        out = self.head(self.norm(y))
        if self.residual_out and self.tok_emb is None and out.shape == x.shape:
            out = x + out
        return out


class BottleneckMLPMixerPDE(nn.Module):
    """Token+channel MLPMixer with tok_hidden=256 so GS-32^2 (1024 tokens) stays ~1.2M params."""

    def __init__(self, in_dim: int, out_dim: int, n_tokens: int, d_model: int, n_layers: int, d_ff: int, tok_hidden: int = 256, residual_out: bool = True) -> None:
        super().__init__()
        self.residual_out = residual_out
        self.in_proj = nn.Linear(in_dim, d_model)
        self.pos_emb = nn.Embedding(n_tokens, d_model)
        self.blocks = nn.ModuleList([
            nn.ModuleList([
                RMSNorm(d_model),
                nn.Sequential(nn.Linear(n_tokens, tok_hidden), nn.GELU(), nn.Linear(tok_hidden, n_tokens)),
                RMSNorm(d_model),
                nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model)),
            ])
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        h = self.in_proj(x) + self.pos_emb(torch.arange(t, device=x.device)).unsqueeze(0)
        for n1, tok_mlp, n2, ch_mlp in self.blocks:
            h = h + tok_mlp(n1(h).transpose(1, 2)).transpose(1, 2)
            h = h + ch_mlp(n2(h))
        out = self.head(self.norm(h))
        return x + out if self.residual_out else out


# ==============================================================================
# STAGE 1: NAS 4^L REGRET FOR DARTS & SPOS (E10 MATCHED PROTOCOL)
# ==============================================================================
def run_stage_nas4l(res: Dict[str, Any], out_path: str, device: torch.device) -> None:
    print(f"\n=== Stage NAS4L: E10 4^L Regret for DARTS & SPOS (960 steps, 3 Seeds) on {device} ===")
    x_tr, y_tr, yt_tr = generate_sequence_hybrid_v2(6000, seed=3077, seq_len=48)
    x_va, y_va, yt_va = generate_sequence_hybrid_v2(512, seed=3088, seq_len=48)
    x_tr, y_tr, yt_tr = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
    x_va, y_va, yt_va = x_va.to(device), y_va.to(device), yt_va.to(device)
    costs48 = BASE_COSTS4
    rho_tgt, lam_tgt = 0.75, 0.60
    seeds = [42, 101, 202]

    spaces_cfg = [
        ("2L_space16", 2, ("local_kernel", "global_attn")),
        ("3L_space64", 3, ("local_kernel", "global_attn", "local_kernel")),
        ("4L_space256", 4, ("local_kernel", "local_kernel", "global_attn", "local_kernel")),
    ]
    out_nas = res.setdefault("nas4l", {})

    for tag, n_layers, best_arch in spaces_cfg:
        if tag in out_nas and "DARTS_Full_960" in out_nas[tag] and "SPOS_Full_960" in out_nas[tag]:
            print(f"  [NAS4L skip] {tag} already done")
            continue
        cache: Dict[str, float] = {}

        def eval_st(comb: Tuple[str, ...]) -> float:
            k = "-".join(comb)
            if k not in cache:
                cache[k] = _standalone_eval_one(comb, device, x_tr, y_tr, yt_tr, x_va, y_va, yt_va, rho_tgt, lam_tgt, costs48, smoke=False)
            return cache[k]

        best_fe = eval_st(best_arch)
        sp_res: Dict[str, Any] = {"best_arch": "-".join(best_arch), "best_fe": best_fe}

        for mname in ("SPOS_Full_960", "DARTS_Full_960"):
            fes, regs, picks = [], [], []
            for s in seeds:
                set_seed(s)
                m = MetaPhaseNet(vocab_size=64, out_dim=64, d_model=64, n_heads=4, n_layers=n_layers, d_ff=128, max_len=64, causal=True, n_bins=0, chunk_size=16).to(device)
                if mname == "SPOS_Full_960":
                    opt = build_optimizer(m, base_lr=4e-3, arch_lr=0.0)
                    rng_py = random.Random(s)
                    for _ in range(960):
                        chosen = [rng_py.choice(OPS4) for _ in range(n_layers)]
                        idx = torch.randint(0, len(x_tr), (128,), device=device)
                        m.train(); opt.zero_grad(set_to_none=True)
                        lo = m(x_tr[idx], forced_ops=chosen)
                        ce = F.cross_entropy(lo.reshape(-1, 64), y_tr[idx].reshape(-1), reduction="none").reshape(y_tr[idx].shape)
                        loss = (1.0 - rho_tgt) * ce[yt_tr[idx] == 1].mean() + rho_tgt * ce[yt_tr[idx] == 2].mean()
                        loss.backward(); opt.step()
                    pool = list(itertools.product(OPS4, repeat=n_layers))
                    bc, bfe = None, 1e9
                    m.eval()
                    with torch.no_grad():
                        for comb in pool:
                            lo = m(x_va, forced_ops=list(comb))
                            ce = F.cross_entropy(lo.reshape(-1, 64), y_va.reshape(-1), reduction="none").reshape(y_va.shape)
                            vl = float(((1.0 - rho_tgt) * ce[yt_va == 1].mean() + rho_tgt * ce[yt_va == 2].mean()).item())
                            fe_c = vl + lam_tgt * sum(costs48[o] for o in comb) / n_layers
                            if fe_c < bfe:
                                bfe, bc = fe_c, comb
                else:
                    with torch.no_grad():
                        for l in m.layers:
                            l.op_bank.logits[4] = -100.0
                    for l in m.layers:
                        l.op_bank.logits.register_hook(lambda g: torch.cat([g[:4], torch.zeros(1, device=g.device, dtype=g.dtype)]))
                    opt = build_optimizer(m, base_lr=4e-3, arch_lr=4e-2)
                    for st in range(960):
                        idx = torch.randint(0, len(x_tr), (128,), device=device)
                        m.train(); opt.zero_grad(set_to_none=True)
                        tl = eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], rho_tgt)
                        tau_c, lam_c = adiabatic_schedule(st, 960, target_lambda=lam_tgt, warmup_frac=0.50)
                        m.set_temperature(tau_c)
                        loss = tl + (lam_c * m.expected_metabolic_cost(48) if lam_c > 0 else 0.0)
                        loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                    bc = tuple(OPS4[int(l.op_bank.logits[:4].argmax().item())] for l in m.layers)

                fe_p = eval_st(bc)
                fes.append(fe_p)
                regs.append(max(0.0, fe_p - best_fe))
                picks.append("-".join(bc))

            sp_res[mname] = {
                "picked_arches": picks,
                "fes": fes,
                "mean_true_fe": float(np.mean(fes)),
                "mean_regret": float(np.mean(regs)),
                "regret_std": float(np.std(regs, ddof=1)),
            }
            print(f"  [NAS4L {tag:11s} {mname:15s}] FE={np.mean(fes):.4f} | mean_regret={np.mean(regs):.4f} | picks={picks}")
        out_nas[tag] = sp_res
        save_json(res, out_path)

    agg: Dict[str, float] = {}
    for mname in ("SPOS_Full_960", "DARTS_Full_960"):
        agg[mname] = float(np.mean([out_nas[t][mname]["mean_regret"] for t, _, _ in spaces_cfg]))
    out_nas["overall_mean_regret"] = agg
    save_json(res, out_path)
    print(f"  [NAS4L OVERALL 3-SPACE MEAN REGRET] SPOS={agg['SPOS_Full_960']:.4f} | DARTS={agg['DARTS_Full_960']:.4f}")


# ==============================================================================
# STAGE 2: CLASSIC LIGHTWEIGHT SEQ / BURGERS / GRAPH COMPLEMENTS
# ==============================================================================
def run_stage_classic_light(res: Dict[str, Any], out_path: str, device: torch.device) -> None:
    print(f"\n=== Stage Classic Light: MQAR + Burgers + Graphs Complements on {device} ===")
    seeds = [42, 101, 202]
    verify_causal_mixer()

    # 1) MQAR: CausalMLPMixer, LSTM, GRU
    mqar = res.setdefault("classic_mqar", {})
    todo_mqar = [m for m in ("CausalMLPMixer", "LSTM", "GRU") if m not in mqar]
    if todo_mqar:
        x_tr, y_tr, yt_tr = generate_sequence_hybrid(10000, seed=33, seq_len=48)
        x_va, y_va, yt_va = generate_sequence_hybrid(1000, seed=44, seq_len=48)
        x_tr, y_tr, yt_tr = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
        x_va, y_va, yt_va = x_va.to(device), y_va.to(device), yt_va.to(device)
        for mname in todo_mqar:
            runs = []
            for s in seeds:
                set_seed(s)
                if mname == "CausalMLPMixer":
                    m = CausalMLPMixerSeq(64, 64, 128, 3, 320, 48).to(device)
                else:
                    m = RecurrentBackbone(mname, vocab_size=64, out_dim=64, d_model=128, n_layers=3, max_len=128, bidirectional=False).to(device)
                opt = build_optimizer(m, base_lr=3e-3, arch_lr=0.0)
                for _ in range(900):
                    idx = torch.randint(0, len(x_tr), (128,), device=device)
                    xb, yb, ytb = x_tr[idx], y_tr[idx], yt_tr[idx]
                    m.train(); opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(m(xb).view(-1, 64), yb.masked_fill(ytb == 0, -100).view(-1), ignore_index=-100)
                    loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                m.eval()
                with torch.no_grad():
                    pr = m(x_va).argmax(dim=-1)
                    lc = float(((pr == y_va) & (yt_va == 1)).sum().item() / max(int((yt_va == 1).sum().item()), 1))
                    mc = float(((pr == y_va) & (yt_va == 2)).sum().item() / max(int((yt_va == 2).sum().item()), 1))
                runs.append({"local_acc": lc, "mqar_acc": mc, "params": count_parameters(m)})
                print(f"  [MQAR s={s} {mname:15s}] local={lc*100:5.1f}% | mqar={mc*100:6.2f}%")
            mqar[mname] = {"local_acc": summarize_seeds([r["local_acc"] for r in runs]), "mqar_acc": summarize_seeds([r["mqar_acc"] for r in runs]), "params": runs[0]["params"]}
            save_json(res, out_path)

    # 2) 1D Burgers: TTT, LSTM, GRU
    burg = res.setdefault("classic_burgers", {})
    todo_burg = [m for m in ("TTT", "LSTM", "GRU") if m not in burg]
    if todo_burg:
        traj_tr = generate_burgers_pde_dataset(2400, seed=111, nx=32, n_steps=6)
        traj_va = generate_burgers_pde_dataset(400, seed=222, nx=32, n_steps=6)
        x_tr = traj_tr[:, :-1].reshape(-1, 32, 1)
        y_tr = traj_tr[:, 1:].reshape(-1, 32, 1)
        va_t = traj_va.to(device)
        for mname in todo_burg:
            runs = []
            for s in seeds:
                set_seed(s)
                tr_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True, drop_last=True)
                tr_iter = iter(tr_loader)
                if mname == "TTT":
                    m = MetaPhaseNet(in_dim=1, out_dim=1, d_model=64, n_heads=4, n_layers=3, d_ff=192, max_len=64, causal=False, n_bins=0, chunk_size=16, residual_out=True, fixed_op="fast_weight_ttt", compile_fixed_submodules=True).to(device)
                else:
                    m = RecurrentBackbone(mname, in_dim=1, out_dim=1, d_model=64, n_layers=3, max_len=64, bidirectional=True, residual_out=True).to(device)
                opt = build_optimizer(m, base_lr=3e-3, arch_lr=0.0)
                for _ in range(400):
                    try:
                        xb, yb = next(tr_iter)
                    except StopIteration:
                        tr_iter = iter(tr_loader); xb, yb = next(tr_iter)
                    xb, yb = xb.to(device), yb.to(device)
                    m.train(); opt.zero_grad(set_to_none=True)
                    loss = F.mse_loss(m(xb), yb)
                    loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                m.eval()
                with torch.no_grad():
                    cur = va_t[:, 0]
                    roll = []
                    for _ in range(5):
                        cur = m(cur); roll.append(cur)
                    rt = torch.stack(roll, dim=1)
                    m1 = float(F.mse_loss(rt[:, 0], va_t[:, 1]).item())
                    m5 = float(F.mse_loss(rt, va_t[:, 1:]).item())
                runs.append({"mse_1step": m1, "mse_5step": m5, "params": count_parameters(m)})
                print(f"  [Burgers s={s} {mname:10s}] 1st={m1:.2e} | 5st={m5:.2e}")
            burg[mname] = {"mse_1step": summarize_seeds([r["mse_1step"] for r in runs]), "mse_5step": summarize_seeds([r["mse_5step"] for r in runs]), "params": runs[0]["params"]}
            save_json(res, out_path)

    # 3) BA+WS Graphs: TTT, Conv1D, LSTM, GRU
    grph = res.setdefault("classic_graphs", {})
    todo_grph = [m for m in ("TTT", "Conv1D", "LSTM", "GRU") if m not in grph]
    if todo_grph:
        x_tr, y_tr, _, _ = generate_networkx_graph_dataset(4000, seed=55, n_nodes=24)
        x_va, y_va, _, _ = generate_networkx_graph_dataset(600, seed=66, n_nodes=24)
        for mname in todo_grph:
            runs = []
            for s in seeds:
                set_seed(s)
                tr_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True, drop_last=True)
                va_loader = DataLoader(TensorDataset(x_va, y_va), batch_size=128, shuffle=False)
                tr_iter = iter(tr_loader)
                if mname in ("TTT", "Conv1D"):
                    op = "fast_weight_ttt" if mname == "TTT" else "local_kernel"
                    m = MetaPhaseNet(in_dim=6, out_dim=4, d_model=64, n_heads=4, n_layers=3, d_ff=192, max_len=32, causal=False, n_bins=0, chunk_size=16, residual_out=False, fixed_op=op, compile_fixed_submodules=True).to(device)
                else:
                    m = RecurrentBackbone(mname, in_dim=6, out_dim=4, d_model=64, n_layers=3, max_len=32, bidirectional=True, residual_out=False).to(device)
                opt = build_optimizer(m, base_lr=3e-3, arch_lr=0.0)
                for _ in range(450):
                    try:
                        xb, yb = next(tr_iter)
                    except StopIteration:
                        tr_iter = iter(tr_loader); xb, yb = next(tr_iter)
                    xb, yb = xb.to(device), yb.to(device)
                    m.train(); opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(m(xb).view(-1, 4), yb.view(-1))
                    loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                m.eval()
                cor = tot = 0
                with torch.no_grad():
                    for xb, yb in va_loader:
                        xb, yb = xb.to(device), yb.to(device)
                        cor += int((m(xb).argmax(dim=-1) == yb).sum().item())
                        tot += yb.numel()
                runs.append({"val_acc": cor / tot, "params": count_parameters(m)})
                print(f"  [Graphs s={s} {mname:10s}] acc={cor/tot*100:.2f}%")
            grph[mname] = {"val_acc": summarize_seeds([r["val_acc"] for r in runs]), "params": runs[0]["params"]}
            save_json(res, out_path)


# ==============================================================================
# STAGE 3: CLASSIC STEP-BY-STEP RL AGENTS (Bandit + CartPole)
# ==============================================================================
class ClassicStepRLAgent(nn.Module):
    """Parameter-matched step-by-step RL baselines (Transformer, SSM, TTT, Conv1D, MLPMixer)."""

    def __init__(self, family: str, obs_dim: int, act_dim: int, d_hidden: int = 48) -> None:
        super().__init__()
        self.family = family
        self.d_hidden = d_hidden
        in_dim = obs_dim + act_dim + 1
        self.enc = nn.Sequential(nn.Linear(in_dim, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_hidden))
        self.in_norm = RMSNorm(d_hidden)
        if family == "Transformer":
            self.n_heads, self.d_head = 4, d_hidden // 4
            self.qkv = nn.Linear(d_hidden, d_hidden * 3, bias=False)
            self.mix_norm = RMSNorm(d_hidden)
        elif family == "SSM":
            self.a_proj = nn.Linear(d_hidden, d_hidden)
            self.b_proj = nn.Linear(d_hidden, d_hidden)
            self.c_proj = nn.Linear(d_hidden, d_hidden)
        elif family == "TTT":
            self.k_proj = nn.Linear(d_hidden, d_hidden)
            self.v_proj = nn.Linear(d_hidden, d_hidden)
            self.q_proj = nn.Linear(d_hidden, d_hidden)
            self.eta_proj = nn.Linear(d_hidden, 1)
            self.lam_proj = nn.Linear(d_hidden, 1)
            nn.init.constant_(self.lam_proj.bias, 1.5)
        elif family == "Conv1D":
            self.k = 4
            self.dw_conv = nn.Linear(d_hidden * self.k, d_hidden)
            self.act_proj = nn.Linear(d_hidden, d_hidden)
        elif family == "MLPMixer":
            self.k = 8
            self.tok_mlp = nn.Sequential(nn.Linear(self.k, self.k * 2), nn.GELU(), nn.Linear(self.k * 2, 1))
            self.ch_mlp = nn.Sequential(nn.Linear(d_hidden, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_hidden))
        else:
            raise ValueError(f"Unknown RL family {family}")
        self.out_proj = nn.Linear(d_hidden, d_hidden, bias=False)
        self.pi = nn.Linear(d_hidden, act_dim)
        self.v = nn.Linear(d_hidden, 1)

    def init_state(self, batch_size: int, device: torch.device) -> Any:
        if self.family == "Transformer":
            return (
                torch.zeros(batch_size, 0, self.n_heads, self.d_head, device=device),
                torch.zeros(batch_size, 0, self.n_heads, self.d_head, device=device),
            )
        if self.family == "SSM":
            return torch.zeros(batch_size, self.d_hidden, device=device)
        if self.family == "TTT":
            return torch.zeros(batch_size, self.d_hidden, self.d_hidden, device=device)
        k = 4 if self.family == "Conv1D" else 8
        return torch.zeros(batch_size, k, self.d_hidden, device=device)

    def step_forward(self, obs, state, prev_phi=None, prev_oh=None, prev_rew=None, prev_prob=None):
        b = obs.shape[0]
        if prev_oh is None:
            prev_oh = torch.zeros(b, self.pi.out_features, device=obs.device)
        if prev_rew is None:
            prev_rew = torch.zeros(b, 1, device=obs.device)
        h_in = self.enc(torch.cat([obs, prev_oh, prev_rew], dim=-1))
        hn = self.in_norm(h_in)

        if self.family == "Transformer":
            kh, vh = state
            q, k, v = self.qkv(hn).chunk(3, dim=-1)
            q_ = q.view(b, self.n_heads, self.d_head)
            k_ = k.view(b, 1, self.n_heads, self.d_head)
            v_ = v.view(b, 1, self.n_heads, self.d_head)
            k_cat = torch.cat([kh, k_], dim=1)
            v_cat = torch.cat([vh, v_], dim=1)
            att = torch.einsum("bhd,bthd->bht", q_, k_cat) / math.sqrt(self.d_head)
            y = torch.einsum("bht,bthd->bhd", F.softmax(att, dim=-1), v_cat).reshape(b, self.d_hidden)
            y = self.mix_norm(y)
            next_state = (k_cat, v_cat)
        elif self.family == "SSM":
            a = torch.sigmoid(self.a_proj(hn))
            next_state = a * state + self.b_proj(hn) * hn
            y = self.c_proj(next_state)
        elif self.family == "TTT":
            W = state
            k = F.normalize(self.k_proj(hn), dim=-1)
            v = self.v_proj(hn)
            q = F.normalize(self.q_proj(hn), dim=-1)
            eta = torch.sigmoid(self.eta_proj(hn)).unsqueeze(-1) * 0.5
            lam = torch.sigmoid(self.lam_proj(hn)).unsqueeze(-1)
            err = torch.bmm(W, k.unsqueeze(-1)).squeeze(-1) - v
            W_new = lam * W - eta * torch.bmm(err.unsqueeze(-1), k.unsqueeze(1))
            y = torch.bmm(W_new, q.unsqueeze(-1)).squeeze(-1)
            next_state = W_new
        elif self.family == "Conv1D":
            buf = torch.cat([state[:, 1:, :], hn.unsqueeze(1)], dim=1)
            y = F.silu(self.dw_conv(buf.reshape(b, self.k * self.d_hidden))) + self.act_proj(hn)
            next_state = buf
        else:  # MLPMixer causal window k=8
            buf = torch.cat([state[:, 1:, :], hn.unsqueeze(1)], dim=1)  # [B, k, D]
            tok = self.tok_mlp(buf.transpose(1, 2)).squeeze(-1)  # [B, D]
            y = self.ch_mlp(tok)
            next_state = buf

        feat = h_in + self.out_proj(y)
        return self.pi(feat), self.v(feat).squeeze(-1), next_state, feat


def run_stage_classic_rl(res: Dict[str, Any], out_path: str, families: List[str]) -> None:
    print(f"\n=== Stage Classic RL ({families}) on CPU ===")
    dev = torch.device("cpu")
    prev_th = torch.get_num_threads()
    seeds = [42, 101, 202]

    torch.set_num_threads(4)
    bandit = res.setdefault("classic_bandit", {})
    for fam in families:
        if fam in bandit:
            print(f"  [Bandit skip] {fam}")
            continue
        runs = []
        for s in seeds:
            set_seed(s)
            ag = ClassicStepRLAgent(fam, 4, 4, 48).to(dev)
            opt = torch.optim.AdamW(ag.parameters(), lr=4e-3)
            ag.train()
            for ep in range(600):
                opt.zero_grad()
                loss, _, _ = rollout_contextual_rl(ag, batch_size=128, device=dev, train=True, ent_coef=0.03 * (1.0 - 0.8 * (ep / 600.0)))
                assert loss is not None
                loss.backward(); nn.utils.clip_grad_norm_(ag.parameters(), 1.0); opt.step()
            ag.eval()
            with torch.no_grad():
                _, step_rew, _ = rollout_contextual_rl(ag, batch_size=512, device=dev, train=False, seed=999 + s)
            settled = float(np.mean(step_rew[36:48] + step_rew[60:72]))
            runs.append({"mean_reward": float(np.mean(step_rew)), "post_shift_settled": settled, "params": count_parameters(ag)})
            print(f"  [Bandit s={s} {fam:12s}] post={settled*100:.1f}%")
        bandit[fam] = {"mean_reward": summarize_seeds([r["mean_reward"] for r in runs]), "post_shift_settled": summarize_seeds([r["post_shift_settled"] for r in runs]), "params": runs[0]["params"]}
        save_json(res, out_path)

    torch.set_num_threads(1)
    verify_vectorized_cartpole()
    cart = res.setdefault("classic_cartpole", {})
    eval_envs = gym.vector.SyncVectorEnv([lambda: gym.make("CartPole-v1") for _ in range(128)])
    try:
        for fam in families:
            if fam in cart:
                print(f"  [CartPole skip] {fam}")
                continue
            runs = []
            for s in seeds:
                set_seed(s)
                ag = ClassicStepRLAgent(fam, 8, 2, 48).to(dev)
                opt = torch.optim.AdamW(ag.parameters(), lr=3.5e-3)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=500, eta_min=3e-4)
                best_len, best_st = -1.0, None
                for ep in range(500):
                    ag.train(); opt.zero_grad()
                    loss, _, _ = rollout_cartpole_dual(ag, n_envs=64, max_steps=120, train=True, seed=s * 1000 + ep, use_feedback=False)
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
                    _, m_len, surv = rollout_cartpole_dual(ag, n_envs=128, max_steps=120, train=False, seed=8888 + s, use_feedback=False, persistent_gym_envs=eval_envs)
                runs.append({"mean_ep_len": m_len, "post_flip_survival": surv, "params": count_parameters(ag)})
                print(f"  [CartPole s={s} {fam:12s}] len={m_len:.1f}/120 | surv={surv*100:.1f}%")
            cart[fam] = {"mean_ep_len": summarize_seeds([r["mean_ep_len"] for r in runs]), "post_flip_survival": summarize_seeds([r["post_flip_survival"] for r in runs]), "params": runs[0]["params"]}
            save_json(res, out_path)
    finally:
        eval_envs.close()
        torch.set_num_threads(prev_th)


# ==============================================================================
# STAGE 4: CLASSIC 2D PDE 16x16 & 32x32 COMPLEMENTS
# ==============================================================================
def run_stage_classic_pde16(res: Dict[str, Any], out_path: str, device: torch.device) -> None:
    print(f"\n=== Stage Classic PDE16: GS-16^2 (TTT, LSTM, GRU, 500 steps, bs=128, 3 Seeds) on {device} ===")
    traj_tr = generate_2d_reaction_diffusion_pde(1200, seed=11, hw=16, n_steps=11)
    traj_va = generate_2d_reaction_diffusion_pde(256, seed=22, hw=16, n_steps=11)
    x_tr = traj_tr[:, :-1].reshape(-1, 256, 2).to(device)
    y_tr = traj_tr[:, 1:].reshape(-1, 256, 2).to(device)
    null_loss = float(F.mse_loss(x_tr, y_tr).item())
    va_t = traj_va.to(device)
    seeds = [42, 101, 202]
    p16 = res.setdefault("classic_pde16", {})

    for mname in ("TTT", "LSTM", "GRU"):
        if mname in p16:
            print(f"  [PDE16 skip] {mname}")
            continue
        runs = []
        for s in seeds:
            set_seed(s)
            if mname == "TTT":
                m = MetaPhaseNet(in_dim=2, out_dim=2, d_model=128, n_heads=4, n_layers=4, d_ff=320, max_len=256, causal=False, n_bins=0, chunk_size=16, grid_hw=16, residual_out=True, fixed_op="fast_weight_ttt", compile_fixed_submodules=True).to(device)
            else:
                m = RecurrentBackbone(mname, in_dim=2, out_dim=2, d_model=128, n_layers=4, max_len=256, bidirectional=True, residual_out=True).to(device)
            opt = build_optimizer(m, base_lr=3e-3, arch_lr=0.0)
            for _ in range(500):
                m.train(); opt.zero_grad(set_to_none=True)
                for _ in range(2):
                    idx = torch.randint(0, len(x_tr), (64,), device=device)
                    loss = 0.5 * (F.mse_loss(m(x_tr[idx]), y_tr[idx]) / null_loss)
                    loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            m.eval()
            with torch.no_grad():
                cur = va_t[:, 0]
                roll = []
                for _ in range(10):
                    cur = m(cur); roll.append(cur)
                rt = torch.stack(roll, dim=1)
                m1 = float(F.mse_loss(rt[:, 0], va_t[:, 1]).item())
                m10 = float(F.mse_loss(rt, va_t[:, 1:]).item())
            runs.append({"mse_1step": m1, "mse_10step": m10, "params": count_parameters(m)})
            print(f"  [PDE16 s={s} {mname:6s}] 1st={m1:.2e} | 10st={m10:.2e}")
        p16[mname] = {"mse_1step": summarize_seeds([r["mse_1step"] for r in runs]), "mse_10step": summarize_seeds([r["mse_10step"] for r in runs]), "params": runs[0]["params"]}
        save_json(res, out_path)


def run_stage_classic_pde32(res: Dict[str, Any], out_path: str, device: torch.device, models: List[str]) -> None:
    print(f"\n=== Stage Classic PDE32 ({models}): GS-32^2 ID+OOD1+OOD2 (600 steps, bs=64, 2 Seeds) on {device} ===")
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
    p32 = res.setdefault("classic_pde32", {})
    op_map = {"Transformer": "global_attn", "SSM": "ssm_linear", "TTT": "fast_weight_ttt", "Conv1D": "local_kernel"}

    for mname in models:
        if mname in p32:
            print(f"  [PDE32 skip] {mname}")
            continue
        runs = []
        for s in seeds:
            set_seed(s)
            if mname in op_map:
                m = MetaPhaseNet(in_dim=2, out_dim=2, d_model=96, n_heads=4, n_layers=4, d_ff=192, max_len=hw * hw, causal=False, n_bins=0, chunk_size=16, grid_hw=hw, residual_out=True, fixed_op=op_map[mname], compile_fixed_submodules=True).to(device)
            elif mname == "MLPMixer":
                m = BottleneckMLPMixerPDE(in_dim=2, out_dim=2, n_tokens=hw * hw, d_model=96, n_layers=4, d_ff=192, tok_hidden=256, residual_out=True).to(device)
            else:
                m = RecurrentBackbone(mname, in_dim=2, out_dim=2, d_model=96, n_layers=4, max_len=hw * hw, bidirectional=True, residual_out=True).to(device)
            opt = build_optimizer(m, base_lr=2.5e-3, arch_lr=0.0)
            for _ in range(600):
                m.train(); opt.zero_grad(set_to_none=True)
                for _ in range(2):
                    idx = torch.randint(0, len(x_tr), (32,), device=device)
                    loss = 0.5 * (F.mse_loss(m(x_tr[idx]), y_tr[idx]) / null_mse)
                    loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            id20 = _roll(m, traj_va_id)
            o1_20 = _roll(m, traj_va_o1)
            o2_20 = _roll(m, traj_va_o2)
            runs.append({"id_mse_20": id20, "ood1_mse_20": o1_20, "ood2_mse_20": o2_20, "params": count_parameters(m)})
            print(f"  [PDE32 s={s} {mname:12s}] ID20={id20:.2e} | OOD1={o1_20:.2e} | OOD2={o2_20:.2e}")
        p32[mname] = {
            "id_mse_20": summarize_seeds([r["id_mse_20"] for r in runs]),
            "ood1_mse_20": summarize_seeds([r["ood1_mse_20"] for r in runs]),
            "ood2_mse_20": summarize_seeds([r["ood2_mse_20"] for r in runs]),
            "params": runs[0]["params"],
        }
        save_json(res, out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["nas4l", "classic_light", "classic_rl", "classic_pde16", "classic_pde32_a", "classic_pde32_b", "all"], required=True)
    parser.add_argument("--rl-family", default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--out", default=os.path.join(ROOT_DIR, "results_gpu/local_table1_fill.json"))
    args = parser.parse_args()

    if args.device == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(args.device)

    res = load_json(args.out)
    if args.stage in ("nas4l", "all"):
        run_stage_nas4l(res, args.out, dev)
    if args.stage in ("classic_light", "all"):
        run_stage_classic_light(res, args.out, dev)
    if args.stage in ("classic_rl", "all"):
        fams = [args.rl_family] if args.rl_family else ["Transformer", "SSM", "TTT", "Conv1D", "MLPMixer"]
        run_stage_classic_rl(res, args.out, fams)
    if args.stage in ("classic_pde16", "all"):
        run_stage_classic_pde16(res, args.out, dev)
    if args.stage in ("classic_pde32_a", "all"):
        run_stage_classic_pde32(res, args.out, dev, ["Transformer", "SSM", "Conv1D", "MLPMixer"])
    if args.stage in ("classic_pde32_b", "all"):
        run_stage_classic_pde32(res, args.out, dev, ["TTT", "LSTM", "GRU"])
    print("\nCompleted stage:", args.stage)


if __name__ == "__main__":
    main()
