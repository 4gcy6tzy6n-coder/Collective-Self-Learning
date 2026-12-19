"""Fill remaining scientifically applicable rows of Table 1 Panel (b) on GPU:
  - NAS (DARTS, SPOS, FairNAS) on MQAR, Burgers 1D, Graphs, GS-16^2, GS-32^2 ID+OOD
  - UNet1D, FNO1D, GCN on Burgers 1D (matching periodic physics operators)
  - Periodic 2D Grid-GCN on GS-16^2 and GS-32^2 ID+OOD
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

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
from metaphase.gpu_suite import generate_2d_reaction_diffusion_pde
from metaphase.models import MetaPhaseNet, count_parameters
from metaphase.operators import RMSNorm
from metaphase.science_p0_suite import BASE_COSTS4, OPS4
from metaphase.science_r2_suite import generate_2d_pde_params
from metaphase.trainer import adiabatic_schedule, build_optimizer, summarize_seeds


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
# PERIODIC PHYSICS BASELINES: UNet1D, FNO1D, Ring/Grid-GCN
# ==============================================================================
class PeriodicUNet1DResidual(nn.Module):
    def __init__(self, in_ch: int = 1, base_ch: int = 44) -> None:
        super().__init__()
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 3

        def blk(ci: int, co: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv1d(ci, co, 3, padding=1, padding_mode="circular"),
                nn.GELU(),
                nn.Conv1d(co, co, 3, padding=1, padding_mode="circular"),
                nn.GELU(),
            )

        self.enc1 = blk(in_ch, c1)
        self.pool1 = nn.AvgPool1d(2)
        self.enc2 = blk(c1, c2)
        self.pool2 = nn.AvgPool1d(2)
        self.bot = nn.Sequential(
            nn.Conv1d(c2, c3, 3, padding=1, padding_mode="circular"),
            nn.GELU(),
            nn.Conv1d(c3, c2, 3, padding=1, padding_mode="circular"),
            nn.GELU(),
        )
        self.dec2 = blk(c2 + c2, c1)
        self.dec1 = blk(c1 + c1, c1)
        self.head = nn.Conv1d(c1, in_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = x.transpose(1, 2).contiguous()
        e1 = self.enc1(h0)
        e2 = self.enc2(self.pool1(e1))
        bt = self.bot(self.pool2(e2))
        u2 = F.interpolate(bt, size=e2.shape[-1], mode="linear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-1], mode="linear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        return x + self.head(d1).transpose(1, 2).contiguous()


class SpectralConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, modes: int) -> None:
        super().__init__()
        self.in_ch, self.out_ch, self.modes = in_ch, out_ch, modes
        scale = 1.0 / (in_ch * out_ch)
        self.w_r = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes))
        self.w_i = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, n = x.shape
        x_ft = torch.fft.rfft(x, norm="ortho")
        out_ft = torch.zeros(b, self.out_ch, n // 2 + 1, dtype=torch.cfloat, device=x.device)
        m = min(self.modes, n // 2 + 1)
        w = torch.complex(self.w_r[:, :, :m], self.w_i[:, :, :m])
        out_ft[:, :, :m] = torch.einsum("bin,ion->bon", x_ft[:, :, :m], w)
        return torch.fft.irfft(out_ft, n=n, norm="ortho")


class FNO1DResidual(nn.Module):
    def __init__(self, in_ch: int = 1, width: int = 44, modes: int = 12, n_layers: int = 4) -> None:
        super().__init__()
        self.lift = nn.Conv1d(in_ch + 2, width, 1)
        self.spec = nn.ModuleList([SpectralConv1d(width, width, modes) for _ in range(n_layers)])
        self.skip = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(n_layers)])
        self.proj = nn.Sequential(nn.Conv1d(width, width * 2, 1), nn.GELU(), nn.Conv1d(width * 2, in_ch, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        coords = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / n), n, device=x.device, dtype=x.dtype)
        pe = torch.stack([torch.cos(coords), torch.sin(coords)], dim=0).unsqueeze(0).expand(b, -1, -1)
        h = self.lift(torch.cat([x.transpose(1, 2), pe], dim=1))
        for sp, sk in zip(self.spec, self.skip):
            h = F.gelu(sp(h) + sk(h))
        return x + self.proj(h).transpose(1, 2).contiguous()


class RegularGridGCNResidual(nn.Module):
    """Symmetric-normalized multi-hop graph convolution over a 1D ring (ndim=1) or 2D torus (ndim=2)."""

    def __init__(self, in_dim: int, out_dim: int, d_model: int, n_layers: int, d_ff: int, n_nodes: int, ndim: int = 1) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_model)
        self.pos_emb = nn.Embedding(n_nodes, d_model)
        adj = torch.eye(n_nodes)
        if ndim == 1:
            for i in range(n_nodes):
                adj[i, (i - 1) % n_nodes] = 1.0
                adj[i, (i + 1) % n_nodes] = 1.0
        else:
            hw = int(math.isqrt(n_nodes))
            for r in range(hw):
                for c in range(hw):
                    u = r * hw + c
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        v = ((r + dr) % hw) * hw + ((c + dc) % hw)
                        adj[u, v] = 1.0
        deg_inv_sqrt = adj.sum(dim=-1).pow(-0.5)
        norm_adj = deg_inv_sqrt.unsqueeze(1) * adj * deg_inv_sqrt.unsqueeze(0)
        self.register_buffer("adj", norm_adj)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "n1": RMSNorm(d_model),
                "gcn": nn.Linear(d_model, d_model, bias=False),
                "self_lin": nn.Linear(d_model, d_model, bias=False),
                "n2": RMSNorm(d_model),
                "ffn": nn.Sequential(nn.Linear(d_model, d_ff, bias=False), nn.GELU(), nn.Linear(d_ff, d_model, bias=False)),
            })
            for _ in range(n_layers)
        ])
        self.out_norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        h = self.in_proj(x) + self.pos_emb(torch.arange(t, device=x.device)).unsqueeze(0)
        adj = self.adj.to(h.dtype)
        for ly in self.layers:
            hn = ly["n1"](h)
            agg = torch.matmul(adj, ly["gcn"](hn)) + ly["self_lin"](hn)
            h = h + agg
            h = h + ly["ffn"](ly["n2"](h))
        return x + self.head(self.out_norm(h))


# ==============================================================================
# HELPER: SHARED NAS SEARCH TRAINER (DARTS / SPOS / FairNAS) FOR META-PHASE NET
# ==============================================================================
def _freeze_darts_argmax(model: MetaPhaseNet) -> None:
    for ly in model.layers:
        win_idx = int(ly.op_bank.logits[:4].argmax().item())
        ly.op_bank.logits.data.fill_(-50.0)
        ly.op_bank.logits.data[win_idx] = 50.0
    model.compile_full()


def _freeze_singlepath_scan(
    model: MetaPhaseNet,
    val_loss_fn,
    n_layers: int,
    lam: float,
    costs: Dict[str, float],
    ops: Tuple[str, ...] = OPS4,
) -> None:
    """Select best compiled op combination from a trained SPOS / FairNAS supernet."""
    pool = list(itertools.product(ops, repeat=n_layers))
    best_comb, best_fe = None, 1e18
    model.eval()
    with torch.no_grad():
        for comb in pool:
            vl = float(val_loss_fn(list(comb)))
            fe = vl + lam * sum(costs[o] for o in comb) / n_layers
            if fe < best_fe:
                best_fe, best_comb = fe, comb
    assert best_comb is not None
    for li, op in enumerate(best_comb):
        ly = model.layers[li]
        ly.op_bank.logits.data.fill_(-50.0)
        ly.op_bank.logits.data[list(ly.op_bank.OP_NAMES).index(op)] = 50.0
    model.compile_full()


def _disable_identity_for_darts(model: MetaPhaseNet) -> None:
    with torch.no_grad():
        for ly in model.layers:
            if len(ly.op_bank.logits) > 4:
                ly.op_bank.logits[4] = -100.0
    for ly in model.layers:
        if len(ly.op_bank.logits) > 4:
            ly.op_bank.logits.register_hook(
                lambda g: torch.cat([g[:4], torch.zeros(len(g) - 4, device=g.device, dtype=g.dtype)])
            )


# ==============================================================================
# STAGE: EXTRA_LIGHT (MQAR + 1D Burgers + BA+WS Graphs)
# ==============================================================================
def run_extra_light(res: Dict[str, Any], out_path: str, device: torch.device) -> None:
    print(f"\n=== Stage Extra Light (NAS on MQAR/Burgers/Graphs + UNet1D/FNO1D/GCN on Burgers) on {device} ===")
    seeds = [42, 101, 202]
    costs48 = {o: BASE_COSTS4[o] for o in OPS4}

    # --- 1) MQAR: DARTS, SPOS, FairNAS ---
    mqar = res.setdefault("nas_mqar", {})
    todo_mqar = [m for m in ("DARTS", "SPOS", "FairNAS") if m not in mqar]
    if todo_mqar:
        x_tr, y_tr, yt_tr = generate_sequence_hybrid(10000, seed=33, seq_len=48)
        x_va, y_va, yt_va = generate_sequence_hybrid(1000, seed=44, seq_len=48)
        x_tr, y_tr, yt_tr = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
        x_va, y_va, yt_va = x_va.to(device), y_va.to(device), yt_va.to(device)
        x_va_sub, y_va_sub, yt_va_sub = x_va[:256], y_va[:256], yt_va[:256]
        steps, compile_step = 900, 660
        for meth in todo_mqar:
            runs = []
            for s in seeds:
                set_seed(s)
                rng = random.Random(s)
                m = MetaPhaseNet(vocab_size=64, out_dim=64, d_model=128, n_heads=4, n_layers=3, d_ff=320, max_len=128, causal=True, n_bins=0, chunk_size=16).to(device)
                if meth == "DARTS":
                    _disable_identity_for_darts(m)
                    opt = build_optimizer(m, base_lr=3e-3, arch_lr=4e-2)
                else:
                    opt = build_optimizer(m, base_lr=3e-3, arch_lr=0.0)
                perms: List[List[str]] = []
                for st in range(steps):
                    if st == compile_step:
                        if meth == "DARTS":
                            _freeze_darts_argmax(m)
                        else:
                            _freeze_singlepath_scan(
                                m,
                                lambda fops: F.cross_entropy(
                                    m(x_va_sub, forced_ops=fops).view(-1, 64),
                                    y_va_sub.masked_fill(yt_va_sub == 0, -100).view(-1),
                                    ignore_index=-100,
                                ).item(),
                                3, 0.02, costs48,
                            )
                        opt = build_optimizer(m, base_lr=1.5e-3, arch_lr=0.0)
                    idx = torch.randint(0, len(x_tr), (128,), device=device)
                    xb, yb, ytb = x_tr[idx], y_tr[idx], yt_tr[idx]
                    t_mask = yb.masked_fill(ytb == 0, -100)
                    m.train(); opt.zero_grad(set_to_none=True)
                    if st < compile_step:
                        if meth == "DARTS":
                            tau, lam_c = adiabatic_schedule(st, compile_step, target_lambda=0.02, warmup_frac=0.50)
                            m.set_temperature(tau)
                            loss = F.cross_entropy(m(xb).view(-1, 64), t_mask.view(-1), ignore_index=-100) + lam_c * m.expected_metabolic_cost(48)
                        elif meth == "SPOS":
                            fops = [rng.choice(OPS4) for _ in range(3)]
                            loss = F.cross_entropy(m(xb, forced_ops=fops).view(-1, 64), t_mask.view(-1), ignore_index=-100)
                        else:
                            if st % 4 == 0:
                                perms = [rng.sample(OPS4, 4) for _ in range(3)]
                            fops = [perms[li][st % 4] for li in range(3)]
                            loss = F.cross_entropy(m(xb, forced_ops=fops).view(-1, 64), t_mask.view(-1), ignore_index=-100)
                    else:
                        loss = F.cross_entropy(m(xb).view(-1, 64), t_mask.view(-1), ignore_index=-100)
                    loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                m.eval()
                with torch.no_grad():
                    pr = m(x_va).argmax(dim=-1)
                    lc = float(((pr == y_va) & (yt_va == 1)).sum().item() / max(int((yt_va == 1).sum().item()), 1))
                    mc = float(((pr == y_va) & (yt_va == 2)).sum().item() / max(int((yt_va == 2).sum().item()), 1))
                runs.append({"local_acc": lc, "mqar_acc": mc, "ops": [l["op_winner"] for l in m.export_architecture()["layers"]]})
                print(f"  [NAS MQAR s={s} {meth:8s}] mqar={mc*100:6.2f}% | local={lc*100:5.1f}% | ops={runs[-1]['ops']}")
            mqar[meth] = {"mqar_acc": summarize_seeds([r["mqar_acc"] for r in runs]), "local_acc": summarize_seeds([r["local_acc"] for r in runs]), "ops": [r["ops"] for r in runs]}
            save_json(res, out_path)

    # --- 2) 1D Burgers: DARTS, SPOS, FairNAS, UNet1D, FNO1D, GCN ---
    burg = res.setdefault("extra_burgers", {})
    todo_burg = [m for m in ("DARTS", "SPOS", "FairNAS", "UNet1D", "FNO1D", "GCN") if m not in burg]
    if todo_burg:
        traj_tr = generate_burgers_pde_dataset(2400, seed=111, nx=32, n_steps=6)
        traj_va = generate_burgers_pde_dataset(400, seed=222, nx=32, n_steps=6)
        x_tr = traj_tr[:, :-1].reshape(-1, 32, 1)
        y_tr = traj_tr[:, 1:].reshape(-1, 32, 1)
        va_t = traj_va.to(device)
        x_va_sub, y_va_sub = va_t[:256, 0], va_t[:256, 1]
        steps, compile_step = 400, 260
        for mname in todo_burg:
            runs = []
            for s in seeds:
                set_seed(s)
                rng = random.Random(s)
                tr_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True, drop_last=True)
                tr_iter = iter(tr_loader)
                is_nas = mname in ("DARTS", "SPOS", "FairNAS")
                if is_nas:
                    m = MetaPhaseNet(in_dim=1, out_dim=1, d_model=64, n_heads=4, n_layers=3, d_ff=192, max_len=64, causal=False, n_bins=0, chunk_size=16, residual_out=True).to(device)
                    if mname == "DARTS":
                        _disable_identity_for_darts(m)
                        opt = build_optimizer(m, base_lr=3e-3, arch_lr=4e-2)
                    else:
                        opt = build_optimizer(m, base_lr=3e-3, arch_lr=0.0)
                elif mname == "UNet1D":
                    m = PeriodicUNet1DResidual(in_ch=1, base_ch=32).to(device)
                    opt = build_optimizer(m, base_lr=3e-3, arch_lr=0.0)
                elif mname == "FNO1D":
                    m = FNO1DResidual(in_ch=1, width=38, modes=12, n_layers=4).to(device)
                    opt = build_optimizer(m, base_lr=3e-3, arch_lr=0.0)
                else:
                    m = RegularGridGCNResidual(in_dim=1, out_dim=1, d_model=64, n_layers=3, d_ff=192, n_nodes=32, ndim=1).to(device)
                    opt = build_optimizer(m, base_lr=3e-3, arch_lr=0.0)

                perms: List[List[str]] = []
                for st in range(steps):
                    if is_nas and st == compile_step:
                        if mname == "DARTS":
                            _freeze_darts_argmax(m)
                        else:
                            _freeze_singlepath_scan(m, lambda fops: F.mse_loss(m(x_va_sub, forced_ops=fops), y_va_sub).item(), 3, 0.02, costs48)
                        opt = build_optimizer(m, base_lr=1.5e-3, arch_lr=0.0)
                    try:
                        xb, yb = next(tr_iter)
                    except StopIteration:
                        tr_iter = iter(tr_loader); xb, yb = next(tr_iter)
                    xb, yb = xb.to(device), yb.to(device)
                    m.train(); opt.zero_grad(set_to_none=True)
                    if is_nas and st < compile_step:
                        if mname == "DARTS":
                            tau, lam_c = adiabatic_schedule(st, compile_step, target_lambda=0.02, warmup_frac=0.50)
                            m.set_temperature(tau)
                            loss = F.mse_loss(m(xb), yb) + lam_c * m.expected_metabolic_cost(32)
                        elif mname == "SPOS":
                            fops = [rng.choice(OPS4) for _ in range(3)]
                            loss = F.mse_loss(m(xb, forced_ops=fops), yb)
                        else:
                            if st % 4 == 0:
                                perms = [rng.sample(OPS4, 4) for _ in range(3)]
                            fops = [perms[li][st % 4] for li in range(3)]
                            loss = F.mse_loss(m(xb, forced_ops=fops), yb)
                    else:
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
                print(f"  [Extra Burgers s={s} {mname:8s}] 1st={m1:.2e} | 5st={m5:.2e} | p={runs[-1]['params']:,}")
            burg[mname] = {"mse_1step": summarize_seeds([r["mse_1step"] for r in runs]), "mse_5step": summarize_seeds([r["mse_5step"] for r in runs]), "params": runs[0]["params"]}
            save_json(res, out_path)

    # --- 3) BA+WS Graphs: DARTS, SPOS, FairNAS ---
    grph = res.setdefault("nas_graphs", {})
    todo_grph = [m for m in ("DARTS", "SPOS", "FairNAS") if m not in grph]
    if todo_grph:
        x_tr, y_tr, b_tr, m_tr = generate_networkx_graph_dataset(4000, seed=55, n_nodes=24)
        x_va, y_va, b_va, m_va = generate_networkx_graph_dataset(600, seed=66, n_nodes=24)
        x_vs, y_vs, b_vs, m_vs = x_va[:256].to(device), y_va[:256].to(device), b_va[:256].to(device), m_va[:256].to(device)
        steps, compile_step = 450, 270
        for meth in todo_grph:
            runs = []
            for s in seeds:
                set_seed(s)
                rng = random.Random(s)
                tr_loader = DataLoader(TensorDataset(x_tr, y_tr, b_tr, m_tr), batch_size=64, shuffle=True, drop_last=True)
                va_loader = DataLoader(TensorDataset(x_va, y_va, b_va, m_va), batch_size=128, shuffle=False)
                tr_iter = iter(tr_loader)
                m = MetaPhaseNet(in_dim=6, out_dim=4, d_model=64, n_heads=4, n_layers=3, d_ff=192, max_len=32, causal=False, n_bins=4, pooling="none").to(device)
                if meth == "DARTS":
                    _disable_identity_for_darts(m)
                    opt = build_optimizer(m, base_lr=3e-3, arch_lr=3e-2)
                else:
                    opt = build_optimizer(m, base_lr=3e-3, arch_lr=0.0)
                perms: List[List[str]] = []
                for st in range(steps):
                    if st == compile_step:
                        if meth == "DARTS":
                            _freeze_darts_argmax(m)
                        else:
                            _freeze_singlepath_scan(
                                m,
                                lambda fops: F.cross_entropy(m(x_vs, rel_bins=b_vs, local_mask=m_vs, forced_ops=fops).view(-1, 4), y_vs.view(-1)).item(),
                                3, 0.15, costs48,
                            )
                        opt = build_optimizer(m, base_lr=2e-3, arch_lr=0.0)
                    try:
                        xb, yb, bb, mb = next(tr_iter)
                    except StopIteration:
                        tr_iter = iter(tr_loader); xb, yb, bb, mb = next(tr_iter)
                    xb, yb, bb, mb = xb.to(device), yb.to(device), bb.to(device), mb.to(device)
                    m.train(); opt.zero_grad(set_to_none=True)
                    if st < compile_step:
                        if meth == "DARTS":
                            tau, lam_c = adiabatic_schedule(st, compile_step, target_lambda=0.15, warmup_frac=0.40)
                            m.set_temperature(tau)
                            loss = F.cross_entropy(m(xb, rel_bins=bb, local_mask=mb).view(-1, 4), yb.view(-1)) + lam_c * m.expected_metabolic_cost(24)
                        elif meth == "SPOS":
                            fops = [rng.choice(OPS4) for _ in range(3)]
                            loss = F.cross_entropy(m(xb, rel_bins=bb, local_mask=mb, forced_ops=fops).view(-1, 4), yb.view(-1))
                        else:
                            if st % 4 == 0:
                                perms = [rng.sample(OPS4, 4) for _ in range(3)]
                            fops = [perms[li][st % 4] for li in range(3)]
                            loss = F.cross_entropy(m(xb, rel_bins=bb, local_mask=mb, forced_ops=fops).view(-1, 4), yb.view(-1))
                    else:
                        loss = F.cross_entropy(m(xb, rel_bins=bb, local_mask=mb).view(-1, 4), yb.view(-1))
                    loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                m.eval()
                cor = tot = 0
                with torch.no_grad():
                    for xb, yb, bb, mb in va_loader:
                        xb, yb, bb, mb = xb.to(device), yb.to(device), bb.to(device), mb.to(device)
                        cor += int((m(xb, rel_bins=bb, local_mask=mb).argmax(dim=-1) == yb).sum().item())
                        tot += yb.numel()
                runs.append({"val_acc": cor / tot, "ops": [l["op_winner"] for l in m.export_architecture()["layers"]]})
                print(f"  [NAS Graphs s={s} {meth:8s}] acc={cor/tot*100:.2f}% | ops={runs[-1]['ops']}")
            grph[meth] = {"val_acc": summarize_seeds([r["val_acc"] for r in runs]), "ops": [r["ops"] for r in runs]}
            save_json(res, out_path)


# ==============================================================================
# STAGE: EXTRA_PDE16 (DARTS, SPOS, FairNAS, Grid-GCN on GS-16^2)
# ==============================================================================
def run_extra_pde16(res: Dict[str, Any], out_path: str, device: torch.device) -> None:
    print(f"\n=== Stage Extra PDE16 (DARTS, SPOS, FairNAS, Grid-GCN on GS-16^2, 3 Seeds) on {device} ===")
    traj_tr = generate_2d_reaction_diffusion_pde(1200, seed=11, hw=16, n_steps=11)
    traj_va = generate_2d_reaction_diffusion_pde(256, seed=22, hw=16, n_steps=11)
    x_tr = traj_tr[:, :-1].reshape(-1, 256, 2).to(device)
    y_tr = traj_tr[:, 1:].reshape(-1, 256, 2).to(device)
    null_loss = float(F.mse_loss(x_tr, y_tr).item())
    va_t = traj_va.to(device)
    x_vs, y_vs = va_t[:64, 0], va_t[:64, 1]
    seeds = [42, 101, 202]
    costs = {o: BASE_COSTS4[o] for o in OPS4}
    out_d = res.setdefault("extra_pde16", {})
    steps, compile_step = 500, 340

    for mname in ("DARTS", "SPOS", "FairNAS", "GCN"):
        if mname in out_d:
            print(f"  [Extra PDE16 skip] {mname}")
            continue
        runs = []
        is_nas = mname in ("DARTS", "SPOS", "FairNAS")
        for s in seeds:
            set_seed(s)
            rng = random.Random(s)
            if is_nas:
                m = MetaPhaseNet(in_dim=2, out_dim=2, d_model=128, n_heads=4, n_layers=4, d_ff=320, max_len=256, causal=False, n_bins=0, chunk_size=16, grid_hw=16, residual_out=True).to(device)
                if mname == "DARTS":
                    _disable_identity_for_darts(m)
                    opt = build_optimizer(m, base_lr=3e-3, arch_lr=4e-2)
                else:
                    opt = build_optimizer(m, base_lr=3e-3, arch_lr=0.0)
            else:
                m = RegularGridGCNResidual(in_dim=2, out_dim=2, d_model=128, n_layers=4, d_ff=320, n_nodes=256, ndim=2).to(device)
                opt = build_optimizer(m, base_lr=3e-3, arch_lr=0.0)

            perms: List[List[str]] = []
            for st in range(steps):
                if is_nas and st == compile_step:
                    if mname == "DARTS":
                        _freeze_darts_argmax(m)
                    else:
                        _freeze_singlepath_scan(m, lambda fops: F.mse_loss(m(x_vs, forced_ops=fops), y_vs).item() / null_loss, 4, 0.04, costs)
                    opt = build_optimizer(m, base_lr=1.5e-3, arch_lr=0.0)
                idx = torch.randint(0, len(x_tr), (128,), device=device)
                xb, yb = x_tr[idx], y_tr[idx]
                m.train(); opt.zero_grad(set_to_none=True)
                if is_nas and st < compile_step:
                    if mname == "DARTS":
                        tau, lam_c = adiabatic_schedule(st, compile_step, target_lambda=0.04, warmup_frac=0.50)
                        m.set_temperature(tau)
                        loss = F.mse_loss(m(xb), yb) / null_loss + lam_c * m.expected_metabolic_cost(256)
                    elif mname == "SPOS":
                        fops = [rng.choice(OPS4) for _ in range(4)]
                        loss = F.mse_loss(m(xb, forced_ops=fops), yb) / null_loss
                    else:
                        if st % 4 == 0:
                            perms = [rng.sample(OPS4, 4) for _ in range(4)]
                        fops = [perms[li][st % 4] for li in range(4)]
                        loss = F.mse_loss(m(xb, forced_ops=fops), yb) / null_loss
                else:
                    loss = F.mse_loss(m(xb), yb) / null_loss
                loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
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
            print(f"  [Extra PDE16 s={s} {mname:8s}] 1st={m1:.2e} | 10st={m10:.2e}")
        out_d[mname] = {"mse_1step": summarize_seeds([r["mse_1step"] for r in runs]), "mse_10step": summarize_seeds([r["mse_10step"] for r in runs]), "params": runs[0]["params"]}
        save_json(res, out_path)


# ==============================================================================
# STAGE: EXTRA_PDE32 (DARTS, SPOS, FairNAS, Grid-GCN on GS-32^2 ID+OOD)
# ==============================================================================
def run_extra_pde32(res: Dict[str, Any], out_path: str, device: torch.device) -> None:
    print(f"\n=== Stage Extra PDE32 (DARTS, SPOS, FairNAS, Grid-GCN on GS-32^2 ID+OOD, 2 Seeds) on {device} ===")
    hw, max_roll = 32, 20
    traj_tr = generate_2d_pde_params(600, seed=501, hw=hw, n_steps=11, f_rate=0.035, k_rate=0.060)
    traj_va_id = generate_2d_pde_params(64, seed=502, hw=hw, n_steps=max_roll + 1, f_rate=0.035, k_rate=0.060)
    traj_va_o1 = generate_2d_pde_params(64, seed=503, hw=hw, n_steps=max_roll + 1, f_rate=0.028, k_rate=0.056)
    traj_va_o2 = generate_2d_pde_params(64, seed=504, hw=hw, n_steps=max_roll + 1, f_rate=0.042, k_rate=0.062)
    x_tr = traj_tr[:, :-1].reshape(-1, hw * hw, 2).to(device)
    y_tr = traj_tr[:, 1:].reshape(-1, hw * hw, 2).to(device)
    null_mse = float(F.mse_loss(x_tr, y_tr).item())
    x_vs, y_vs = traj_va_id[:16, 0].to(device), traj_va_id[:16, 1].to(device)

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
    costs = {o: BASE_COSTS4[o] for o in OPS4}
    out_d = res.setdefault("extra_pde32", {})
    steps, compile_step = 600, 360

    for mname in ("DARTS", "SPOS", "FairNAS", "GCN"):
        if mname in out_d:
            print(f"  [Extra PDE32 skip] {mname}")
            continue
        runs = []
        is_nas = mname in ("DARTS", "SPOS", "FairNAS")
        for s in seeds:
            set_seed(s)
            rng = random.Random(s)
            if is_nas:
                m = MetaPhaseNet(in_dim=2, out_dim=2, d_model=96, n_heads=4, n_layers=4, d_ff=192, max_len=hw * hw, causal=False, n_bins=0, chunk_size=16, grid_hw=hw, residual_out=True).to(device)
                if mname == "DARTS":
                    _disable_identity_for_darts(m)
                    opt = build_optimizer(m, base_lr=2.5e-3, arch_lr=4e-2)
                else:
                    opt = build_optimizer(m, base_lr=2.5e-3, arch_lr=0.0)
            else:
                m = RegularGridGCNResidual(in_dim=2, out_dim=2, d_model=96, n_layers=4, d_ff=192, n_nodes=hw * hw, ndim=2).to(device)
                opt = build_optimizer(m, base_lr=2.5e-3, arch_lr=0.0)

            perms: List[List[str]] = []
            for st in range(steps):
                if is_nas and st == compile_step:
                    if mname == "DARTS":
                        _freeze_darts_argmax(m)
                    else:
                        _freeze_singlepath_scan(m, lambda fops: F.mse_loss(m(x_vs, forced_ops=fops), y_vs).item() / null_mse, 4, 0.03, costs)
                    opt = build_optimizer(m, base_lr=2.0e-3, arch_lr=0.0)
                idx = torch.randint(0, len(x_tr), (64,), device=device)
                xb, yb = x_tr[idx], y_tr[idx]
                m.train(); opt.zero_grad(set_to_none=True)
                if is_nas and st < compile_step:
                    if mname == "DARTS":
                        tau, lam_c = adiabatic_schedule(st, compile_step, target_lambda=0.03, warmup_frac=0.50)
                        m.set_temperature(tau)
                        loss = F.mse_loss(m(xb), yb) / null_mse + lam_c * m.expected_metabolic_cost(hw * hw)
                    elif mname == "SPOS":
                        fops = [rng.choice(OPS4) for _ in range(4)]
                        loss = F.mse_loss(m(xb, forced_ops=fops), yb) / null_mse
                    else:
                        if st % 4 == 0:
                            perms = [rng.sample(OPS4, 4) for _ in range(4)]
                        fops = [perms[li][st % 4] for li in range(4)]
                        loss = F.mse_loss(m(xb, forced_ops=fops), yb) / null_mse
                else:
                    loss = F.mse_loss(m(xb), yb) / null_mse
                loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            id20 = _roll(m, traj_va_id)
            o1_20 = _roll(m, traj_va_o1)
            o2_20 = _roll(m, traj_va_o2)
            runs.append({"id_mse_20": id20, "ood1_mse_20": o1_20, "ood2_mse_20": o2_20, "params": count_parameters(m)})
            print(f"  [Extra PDE32 s={s} {mname:8s}] ID20={id20:.2e} | OOD1={o1_20:.2e} | OOD2={o2_20:.2e}")
        out_d[mname] = {
            "id_mse_20": summarize_seeds([r["id_mse_20"] for r in runs]),
            "ood1_mse_20": summarize_seeds([r["ood1_mse_20"] for r in runs]),
            "ood2_mse_20": summarize_seeds([r["ood2_mse_20"] for r in runs]),
            "params": runs[0]["params"],
        }
        save_json(res, out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["extra_light", "extra_pde16", "extra_pde32", "all"], required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        dev = torch.device(args.device)

    res = load_json(args.out)
    if args.stage in ("extra_light", "all"):
        run_extra_light(res, args.out, dev)
    if args.stage in ("extra_pde16", "all"):
        run_extra_pde16(res, args.out, dev)
    if args.stage in ("extra_pde32", "all"):
        run_extra_pde32(res, args.out, dev)
    print("\nCompleted stage:", args.stage)


if __name__ == "__main__":
    main()
