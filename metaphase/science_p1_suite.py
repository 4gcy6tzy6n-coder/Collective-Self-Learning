"""Science Main-Journal P1 Experimental Suite (E7, E8, E1B-Convergence) on RTX 4090.

Modes:
  e7       : Standard 2D PDE baselines (FNO2D, UNet2D, FixedCNN2D_Matched, MetaPhase) + 16x16->32x32 transfer & native 32x32
  e8       : True long-context Code LM perplexity (L=1024, L=2048) + controlled 2L vs 3L MQAR depth ablation on RTX 4090
  e1b_conv : Unseen N=192 convergence horizon sweep (450, 900, 1800 steps)
  merge    : Merge p1_e7.json, p1_e8.json, p1_e1b_conv.json into results_gpu/science_p1_results.json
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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase.datasets import generate_sequence_hybrid
from metaphase.gpu_suite import (
    compute_sampled_cost,
    generate_2d_reaction_diffusion_pde,
    hard_freeze_winners_from_logits,
    load_large_real_text_corpus,
    sample_per_layer_ops,
)
from metaphase.models import MetaPhaseNet, count_parameters
from metaphase.operators import RMSNorm
from metaphase.science_p0_suite import (
    OPS4,
    block_perm_stats,
    eval_loss_rho,
    generate_sequence_hybrid_v2,
    make_model,
    op_costs_for_len,
    set_seed,
    sync_cuda,
)
from metaphase.trainer import build_optimizer, dimensionless_loss, focal_anti_hijack_ce, measure_latency_ms, summarize_seeds


def save_json(data: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# ==============================================================================
# E7: FNO2D, PERIODIC UNET2D, MATCHED CONVNEXT2D + CROSS-RESOLUTION TRANSFER
# ==============================================================================


class SpectralConv2d(nn.Module):
    """2D Fourier neural operator spectral convolution layer (real-valued conjugate parameterization)."""

    def __init__(self, in_ch: int, out_ch: int, modes1: int, modes2: int) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1.0 / (in_ch * out_ch)
        self.w1_r = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2))
        self.w1_i = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2))
        self.w2_r = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2))
        self.w2_i = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2))

    @staticmethod
    def _compl_mul2d(a: torch.Tensor, wr: torch.Tensor, wi: torch.Tensor) -> torch.Tensor:
        w = torch.complex(wr, wi)
        return torch.einsum("bixy,ioxy->boxy", a, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")
        out_ft = torch.zeros(b, self.out_ch, h, w // 2 + 1, dtype=torch.cfloat, device=x.device)
        m1 = min(self.modes1, h // 2)
        m2 = min(self.modes2, w // 2 + 1)
        out_ft[:, :, :m1, :m2] = self._compl_mul2d(
            x_ft[:, :, :m1, :m2], self.w1_r[:, :, :m1, :m2], self.w1_i[:, :, :m1, :m2]
        )
        out_ft[:, :, -m1:, :m2] = self._compl_mul2d(
            x_ft[:, :, -m1:, :m2], self.w2_r[:, :, :m1, :m2], self.w2_i[:, :, :m1, :m2]
        )
        return torch.fft.irfft2(out_ft, s=(h, w), norm="ortho")


class FNO2DResidual(nn.Module):
    """Periodic, resolution-invariant 4-layer 2D Fourier Neural Operator predicting delta state."""

    def __init__(self, in_ch: int = 2, width: int = 44, modes: int = 6, n_layers: int = 4) -> None:
        super().__init__()
        self.width = width
        # Include normalized periodic spatial coordinates [cos(x), sin(x), cos(y), sin(y)] -> 6 input channels
        self.lift = nn.Conv2d(in_ch + 4, width, kernel_size=1)
        self.spec = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(n_layers)])
        self.skip = nn.ModuleList([nn.Conv2d(width, width, kernel_size=1) for _ in range(n_layers)])
        self.proj = nn.Sequential(
            nn.Conv2d(width, width * 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(width * 2, in_ch, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        hw = int(math.isqrt(n))
        coords = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / hw), hw, device=x.device, dtype=x.dtype)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        pe = torch.stack([torch.cos(xx), torch.sin(xx), torch.cos(yy), torch.sin(yy)], dim=0).unsqueeze(0).expand(b, -1, -1, -1)
        h_in = x.view(b, hw, hw, c).permute(0, 3, 1, 2).contiguous()
        h = self.lift(torch.cat([h_in, pe], dim=1))
        for sp, sk in zip(self.spec, self.skip):
            h = F.gelu(sp(h) + sk(h))
        delta = self.proj(h).permute(0, 2, 3, 1).contiguous().view(b, n, c)
        return x + delta


class PeriodicUNet2DResidual(nn.Module):
    """2-level Periodic Encoder-Decoder UNet2D (~640k params) for periodic 2D PDE rollouts."""

    def __init__(self, in_ch: int = 2, base_ch: int = 56) -> None:
        super().__init__()
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 3

        def conv_blk(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, padding_mode="circular"),
                nn.GELU(),
                nn.Conv2d(cout, cout, 3, padding=1, padding_mode="circular"),
                nn.GELU(),
            )

        self.enc1 = conv_blk(in_ch, c1)
        self.pool1 = nn.AvgPool2d(2)
        self.enc2 = conv_blk(c1, c2)
        self.pool2 = nn.AvgPool2d(2)
        self.bot = nn.Sequential(
            nn.Conv2d(c2, c3, 3, padding=1, padding_mode="circular"),
            nn.GELU(),
            nn.Conv2d(c3, c2, 3, padding=1, padding_mode="circular"),
            nn.GELU(),
        )
        self.dec2 = conv_blk(c2 + c2, c1)
        self.dec1 = conv_blk(c1 + c1, c1)
        self.head = nn.Conv2d(c1, in_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        hw = int(math.isqrt(n))
        h0 = x.view(b, hw, hw, c).permute(0, 3, 1, 2).contiguous()
        e1 = self.enc1(h0)
        e2 = self.enc2(self.pool1(e1))
        bt = self.bot(self.pool2(e2))
        u2 = F.interpolate(bt, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        delta = self.head(d1).permute(0, 2, 3, 1).contiguous().view(b, n, c)
        return x + delta


class PeriodicConvNeXt2DMatched(nn.Module):
    """Parameter-matched periodic ConvNeXt2D (~640k params, resolution-invariant circular padding)."""

    def __init__(self, in_ch: int = 2, d_model: int = 160, n_layers: int = 4, d_ff: int = 480) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_ch + 4, d_model)
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "n1": RMSNorm(d_model),
                        "dw": nn.Conv2d(d_model, d_model, 3, padding=1, padding_mode="circular", groups=d_model),
                        "pw1": nn.Linear(d_model, d_ff, bias=False),
                        "pw2": nn.Linear(d_ff, d_model, bias=False),
                    }
                )
                for _ in range(n_layers)
            ]
        )
        self.out_norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, in_ch, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        hw = int(math.isqrt(n))
        coords = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / hw), hw, device=x.device, dtype=x.dtype)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        pe = torch.stack([torch.cos(xx), torch.sin(xx), torch.cos(yy), torch.sin(yy)], dim=-1).reshape(1, n, 4).expand(b, -1, -1)
        h = self.in_proj(torch.cat([x, pe], dim=-1))
        for blk in self.blocks:
            hn = blk["n1"](h).view(b, hw, hw, -1).permute(0, 3, 1, 2).contiguous()
            hc = blk["dw"](hn).permute(0, 2, 3, 1).contiguous().view(b, n, -1)
            h = h + blk["pw2"](F.gelu(blk["pw1"](hc)))
        return x + self.head(self.out_norm(h))


def generate_2d_pde_res(n_samples: int, seed: int, hw: int = 32, n_steps: int = 11) -> torch.Tensor:
    """Exact Gray-Scott + advection solver scaled cleanly in spatial resolution hw (identical macro dt=0.144/frame)."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 2 * np.pi, hw, endpoint=False)
    yy, xx = np.meshgrid(x, x, indexing="ij")
    dx = 2 * np.pi / hw
    sub_steps = 48 if hw >= 32 else 12
    dt = (12 * 0.012) / sub_steps
    nu_u, nu_v = 0.04, 0.02
    f_rate, k_rate = 0.035, 0.060

    u = np.ones((n_samples, hw, hw), dtype=np.float64)
    v = np.zeros((n_samples, hw, hw), dtype=np.float64)
    for i in range(n_samples):
        for _ in range(3):
            cy, cx = rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)
            blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / 0.6))
            u[i] -= 0.5 * blob
            v[i] += 0.35 * blob
        u[i] += 0.05 * np.sin(xx + rng.uniform(0, 6.28))

    traj = np.zeros((n_samples, n_steps, hw * hw, 2), dtype=np.float32)
    traj[:, 0, :, 0] = u.reshape(n_samples, -1).astype(np.float32)
    traj[:, 0, :, 1] = v.reshape(n_samples, -1).astype(np.float32)
    for s in range(1, n_steps):
        for _ in range(sub_steps):
            lap_u = (np.roll(u, 1, 1) + np.roll(u, -1, 1) + np.roll(u, 1, 2) + np.roll(u, -1, 2) - 4 * u) / (dx * dx)
            lap_v = (np.roll(v, 1, 1) + np.roll(v, -1, 1) + np.roll(v, 1, 2) + np.roll(v, -1, 2) - 4 * v) / (dx * dx)
            adv_u = 0.25 * (u - np.roll(u, 1, 2)) / dx
            adv_v = 0.25 * (v - np.roll(v, 1, 2)) / dx
            uvv = u * v * v
            du = nu_u * lap_u - adv_u - uvv + f_rate * (1.0 - u)
            dv = nu_v * lap_v - adv_v + uvv - (f_rate + k_rate) * v
            u = np.clip(u + dt * du, 0.0, 1.5)
            v = np.clip(v + dt * dv, 0.0, 1.5)
        traj[:, s, :, 0] = u.reshape(n_samples, -1).astype(np.float32)
        traj[:, s, :, 1] = v.reshape(n_samples, -1).astype(np.float32)
    return torch.from_numpy(traj)


def adapt_metaphase_grid(model: MetaPhaseNet, new_hw: int, device: torch.device) -> MetaPhaseNet:
    """Create evaluation copy with bilinearly upsampled 2D pos_emb and updated grid_hw for zero-shot transfer."""
    m = copy.deepcopy(model)
    old_n, d = m.pos_emb.weight.shape
    old_hw = int(math.isqrt(old_n))
    with torch.no_grad():
        w2d = m.pos_emb.weight.detach().view(1, old_hw, old_hw, d).permute(0, 3, 1, 2)
        w_up = F.interpolate(w2d, size=(new_hw, new_hw), mode="bilinear", align_corners=False)
        new_emb = nn.Embedding(new_hw * new_hw, d).to(device)
        new_emb.weight.copy_(w_up.permute(0, 2, 3, 1).contiguous().view(new_hw * new_hw, d))
    m.pos_emb = new_emb
    for mod in m.modules():
        if hasattr(mod, "grid_hw") and getattr(mod, "grid_hw") is not None:
            setattr(mod, "grid_hw", new_hw)
    return m


def run_e7_pde_baselines(device: torch.device, seeds: List[int] = [42, 101, 202]) -> Dict[str, Any]:
    print("\n=== E7: Standard PDE Baselines (FNO2D, UNet2D, MatchedCNN2D) + 16x16->32x32 Transfer ===")
    t0 = time.perf_counter()
    traj_tr16 = generate_2d_reaction_diffusion_pde(1200, seed=11, hw=16, n_steps=11)
    traj_va16 = generate_2d_reaction_diffusion_pde(256, seed=22, hw=16, n_steps=11)
    traj_va32 = generate_2d_pde_res(128, seed=222, hw=32, n_steps=11)

    x_tr16 = traj_tr16[:, :-1].reshape(-1, 256, 2).to(device)
    y_tr16 = traj_tr16[:, 1:].reshape(-1, 256, 2).to(device)
    null_loss = float(F.mse_loss(x_tr16, y_tr16).item())
    va16_t = traj_va16.to(device)
    va32_t = traj_va32.to(device)

    model_names = ["FNO2D", "UNet2D", "FixedCNN2D_Matched", "MetaPhase"]
    per_model: Dict[str, List[Dict[str, Any]]] = {m: [] for m in model_names}

    def build_pde_model(mname: str) -> nn.Module:
        if mname == "FNO2D":
            return FNO2DResidual(in_ch=2, width=44, modes=6, n_layers=4).to(device)
        if mname == "UNet2D":
            return PeriodicUNet2DResidual(in_ch=2, base_ch=52).to(device)
        if mname == "FixedCNN2D_Matched":
            return PeriodicConvNeXt2DMatched(in_ch=2, d_model=160, n_layers=4, d_ff=480).to(device)
        return MetaPhaseNet(
            in_dim=2, out_dim=2, d_model=128, n_heads=4, n_layers=4, d_ff=320,
            max_len=256, causal=False, n_bins=0, grid_hw=16, pooling="none", residual_out=True,
            fixed_op=None, compile_fixed_submodules=False,
        ).to(device)

    for mname in model_names:
        tmp = build_pde_model(mname)
        print(f"  [E7 Param Check] {mname}: {count_parameters(tmp):,} params")
        del tmp

    steps = 500
    for seed in seeds:
        for mname in model_names:
            set_seed(seed)
            evolving = mname == "MetaPhase"
            model = build_pde_model(mname)
            opt = build_optimizer(model, base_lr=3e-3, arch_lr=4e-2 if evolving else 0.0)
            baseline_fe = None

            for s in range(steps):
                if evolving and s == 340:
                    hard_freeze_winners_from_logits(model, allow_identity=True)
                    opt = build_optimizer(model, base_lr=1.5e-3, arch_lr=0.0)
                idx = torch.randint(0, len(x_tr16), (128,), device=device)
                xb, yb = x_tr16[idx], y_tr16[idx]
                model.train()
                opt.zero_grad(set_to_none=True)
                if evolving and s < 200:
                    loss = dimensionless_loss(F.mse_loss(model(xb, forced_op=OPS4[s % 4]), yb), null_loss)
                elif evolving and s < 340:
                    tau = 1.5 - 1.25 * ((s - 200) / 139.0)
                    f_ops, f_idx, sum_lp = sample_per_layer_ops(model, tau=tau, allow_identity=True)
                    dim_l = dimensionless_loss(F.mse_loss(model(xb, forced_ops=f_ops), yb), null_loss)
                    fe = float(dim_l.item()) + 0.04 * compute_sampled_cost(f_idx, 256, device)
                    baseline_fe = fe if baseline_fe is None else 0.9 * baseline_fe + 0.1 * fe
                    loss = dim_l + (fe - baseline_fe) * sum_lp
                else:
                    loss = dimensionless_loss(F.mse_loss(model(xb), yb), null_loss)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            model.eval()
            with torch.no_grad():
                c16 = va16_t[:, 0]
                r16 = []
                for _ in range(10):
                    c16 = model(c16)
                    r16.append(c16)
                r16_t = torch.stack(r16, dim=1)
                mse1_16 = float(F.mse_loss(r16_t[:, 0], va16_t[:, 1]).item())
                mse10_16 = float(F.mse_loss(r16_t, va16_t[:, 1:]).item())

                m32 = adapt_metaphase_grid(model, 32, device) if evolving else model
                m32.eval()
                c32 = va32_t[:, 0]
                r32 = []
                for _ in range(10):
                    c32 = m32(c32)
                    r32.append(c32)
                r32_t = torch.stack(r32, dim=1)
                mse1_32 = float(F.mse_loss(r32_t[:, 0], va32_t[:, 1]).item())
                mse10_32 = float(F.mse_loss(r32_t, va32_t[:, 1:]).item())

            lat16 = measure_latency_ms(model, va16_t[:128, 0], device)
            entry: Dict[str, Any] = {
                "mse1_16": mse1_16, "mse10_16": mse10_16,
                "mse1_32_zeroshot": mse1_32, "mse10_32_zeroshot": mse10_32,
                "latency_ms_16": lat16, "params": count_parameters(model),
            }
            if evolving:
                entry["ops"] = [l["op_winner"] for l in model.export_architecture()["layers"]]
            per_model[mname].append(entry)
            print(f"  [E7 16->32 s={seed} {mname:18s}] 16x16 10step={mse10_16:.6f} | 32x32_zs 10step={mse10_32:.6f} | lat={lat16:.2f}ms")

    # Native 32x32 training (1 seed=42, 400 steps, 400 train / 128 val trajectories)
    traj_tr32 = generate_2d_pde_res(400, seed=111, hw=32, n_steps=11)
    x_tr32 = traj_tr32[:, :-1].reshape(-1, 1024, 2).to(device)
    y_tr32 = traj_tr32[:, 1:].reshape(-1, 1024, 2).to(device)
    null32 = float(F.mse_loss(x_tr32, y_tr32).item())
    native32: Dict[str, Any] = {}

    for mname in model_names:
        set_seed(42)
        evolving = mname == "MetaPhase"
        if mname == "MetaPhase":
            mod = MetaPhaseNet(
                in_dim=2, out_dim=2, d_model=128, n_heads=4, n_layers=4, d_ff=320,
                max_len=1024, causal=False, n_bins=0, grid_hw=32, pooling="none", residual_out=True,
                fixed_op=None, compile_fixed_submodules=False,
            ).to(device)
        else:
            mod = build_pde_model(mname)
        opt = build_optimizer(mod, base_lr=3e-3, arch_lr=4e-2 if evolving else 0.0)
        baseline_fe = None
        for s in range(400):
            if evolving and s == 270:
                hard_freeze_winners_from_logits(mod, allow_identity=True)
                opt = build_optimizer(mod, base_lr=1.5e-3, arch_lr=0.0)
            idx = torch.randint(0, len(x_tr32), (64,), device=device)
            xb, yb = x_tr32[idx], y_tr32[idx]
            mod.train(); opt.zero_grad(set_to_none=True)
            if evolving and s < 160:
                loss = dimensionless_loss(F.mse_loss(mod(xb, forced_op=OPS4[s % 4]), yb), null32)
            elif evolving and s < 270:
                tau = 1.5 - 1.25 * ((s - 160) / 109.0)
                f_ops, f_idx, sum_lp = sample_per_layer_ops(mod, tau=tau, allow_identity=True)
                dim_l = dimensionless_loss(F.mse_loss(mod(xb, forced_ops=f_ops), yb), null32)
                fe = float(dim_l.item()) + 0.04 * compute_sampled_cost(f_idx, 1024, device)
                baseline_fe = fe if baseline_fe is None else 0.9 * baseline_fe + 0.1 * fe
                loss = dim_l + (fe - baseline_fe) * sum_lp
            else:
                loss = dimensionless_loss(F.mse_loss(mod(xb), yb), null32)
            loss.backward(); nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt.step()

        mod.eval()
        with torch.no_grad():
            c32 = va32_t[:, 0]; r32 = []
            for _ in range(10):
                c32 = mod(c32); r32.append(c32)
            r32_t = torch.stack(r32, dim=1)
            m1 = float(F.mse_loss(r32_t[:, 0], va32_t[:, 1]).item())
            m10 = float(F.mse_loss(r32_t, va32_t[:, 1:]).item())
        lat32 = measure_latency_ms(mod, va32_t[:64, 0], device)
        native32[mname] = {
            "mse1": m1, "mse10": m10, "latency_ms": lat32, "params": count_parameters(mod),
            "ops": [l["op_winner"] for l in mod.export_architecture()["layers"]] if evolving else None,
        }
        print(f"  [E7 Native 32x32 {mname:18s}] 10step={m10:.6f} | lat={lat32:.2f}ms")

    summary = {
        m: {
            "params": per_model[m][0]["params"],
            "mse1_16": summarize_seeds([r["mse1_16"] for r in per_model[m]]),
            "mse10_16": summarize_seeds([r["mse10_16"] for r in per_model[m]]),
            "mse1_32_zeroshot": summarize_seeds([r["mse1_32_zeroshot"] for r in per_model[m]]),
            "mse10_32_zeroshot": summarize_seeds([r["mse10_32_zeroshot"] for r in per_model[m]]),
            "latency_ms_16": summarize_seeds([r["latency_ms_16"] for r in per_model[m]]),
            "ops_seeds": [r.get("ops") for r in per_model[m]],
        }
        for m in model_names
    }
    return {"null_mse_16": null_loss, "models_16_and_transfer": summary, "native_32": native32, "wall_time_s": time.perf_counter() - t0}


# ==============================================================================
# E8: TRUE LONG-CONTEXT CODE LM (L=1024, 2048) + 2L vs 3L MQAR DEPTH ABLATION
# ==============================================================================


def run_e8_lm_and_mqar(device: torch.device) -> Dict[str, Any]:
    print("\n=== E8: Long-Context Code LM Validation (L=1024, 2048) & Controlled 2L vs 3L MQAR ===")
    t0 = time.perf_counter()

    # E8A: Native L=1024 and L=2048 training & BPB/PPL evaluation on file-disjoint Python corpus
    lm_long: Dict[str, Any] = {}
    for seq_len, d_m, nh, nl, dff, bs, steps in [
        (1024, 256, 8, 6, 640, 16, 750),
        (2048, 192, 6, 6, 512, 8, 550),
    ]:
        tr_blk, va_blk, vocab, src_name = load_large_real_text_corpus(seq_len=seq_len)
        tr_g = tr_blk.to(device)
        va_g = va_blk[:512].to(device)
        lm_long[str(seq_len)] = {"dataset": src_name, "n_train_blocks": len(tr_blk), "n_val_blocks": len(va_g), "models": {}}
        model_names = ["StandardTransformer", "PureSSM", "PureTTT", "MetaPhase"]

        for mname in model_names:
            set_seed(42)
            evolving = mname == "MetaPhase"
            fixed_op = {"StandardTransformer": "global_attn", "PureSSM": "ssm_linear", "PureTTT": "fast_weight_ttt", "MetaPhase": None}[mname]
            mod = MetaPhaseNet(
                vocab_size=vocab, out_dim=vocab, d_model=d_m, n_heads=nh, n_layers=nl,
                d_ff=dff, max_len=seq_len + 16, causal=True, n_bins=0, chunk_size=64,
                fixed_op=fixed_op, compile_fixed_submodules=(not evolving),
            ).to(device)
            opt = build_optimizer(mod, base_lr=2e-3, arch_lr=4e-2 if evolving else 0.0)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
            w_end, sel_end = int(steps * 0.40), int(steps * 0.65)
            baseline_fe = None
            t_tr = time.perf_counter()

            for s in range(steps):
                if evolving and s == sel_end:
                    hard_freeze_winners_from_logits(mod, allow_identity=True)
                    opt = build_optimizer(mod, base_lr=1e-3, arch_lr=0.0)
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps - sel_end, eta_min=5e-5)
                idx = torch.randint(0, len(tr_g), (bs,), device=device)
                blk = tr_g[idx]; xb, yb = blk[:, :-1], blk[:, 1:]
                mod.train(); opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if evolving and s < w_end:
                        loss = F.cross_entropy(mod(xb, forced_op=OPS4[s % 4]).reshape(-1, vocab), yb.reshape(-1))
                    elif evolving and s < sel_end:
                        tau = 1.5 - 1.25 * ((s - w_end) / max(sel_end - w_end - 1, 1))
                        f_ops, f_idx, sum_lp = sample_per_layer_ops(mod, tau=tau, allow_identity=True)
                        ce = F.cross_entropy(mod(xb, forced_ops=f_ops).reshape(-1, vocab), yb.reshape(-1))
                        fe = float(ce.item()) + 0.06 * compute_sampled_cost(f_idx, seq_len, device)
                        baseline_fe = fe if baseline_fe is None else 0.9 * baseline_fe + 0.1 * fe
                        loss = ce + (fe - baseline_fe) * sum_lp
                    else:
                        loss = F.cross_entropy(mod(xb).reshape(-1, vocab), yb.reshape(-1))
                loss.backward(); nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt.step(); sched.step()

            sync_cuda(device)
            train_s = time.perf_counter() - t_tr
            mod.eval()
            vloss, vtok = 0.0, 0
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for i in range(0, len(va_g), bs):
                    blk = va_g[i : i + bs]
                    logits = mod(blk[:, :-1])
                    vloss += float(F.cross_entropy(logits.reshape(-1, vocab), blk[:, 1:].reshape(-1), reduction="sum").item())
                    vtok += blk[:, 1:].numel()
            ce_val = vloss / vtok
            bpb = ce_val / math.log(2.0)

            sx = va_g[:4, :-1]
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(3): _ = mod(sx)
                sync_cuda(device)
                t_inf = time.perf_counter()
                for _ in range(10): _ = mod(sx)
                sync_cuda(device)
            lat_ms = (time.perf_counter() - t_inf) / 10.0 * 1000.0
            tok_s = (4 * seq_len) / (lat_ms / 1000.0)
            ops = [l["op_winner"] for l in mod.export_architecture()["layers"]]
            lm_long[str(seq_len)]["models"][mname] = {
                "params": count_parameters(mod), "val_ce": ce_val, "bpb": bpb, "ppl": math.exp(min(ce_val, 20.0)),
                "latency_ms_bs4": lat_ms, "tokens_per_sec_bs4": tok_s, "train_time_s": train_s, "ops": ops,
            }
            print(f"  [E8A L={seq_len} {mname:19s}] params={count_parameters(mod):,} | BPB={bpb:.3f} | PPL={math.exp(min(ce_val,20)):.2f} | {tok_s/1e3:.1f}k tok/s | ops={ops}")
            del mod; torch.cuda.empty_cache()

    # E8B: Controlled 2L vs 3L MQAR depth ablation on the exact same GPU
    x_tr, y_tr, yt_tr = generate_sequence_hybrid(10000, seed=33, seq_len=48)
    x_va, y_va, yt_va = generate_sequence_hybrid(1000, seed=44, seq_len=48)
    x_tr_g, y_tr_g, yt_tr_g = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
    x_va_g, y_va_g, yt_va_g = x_va.to(device), y_va.to(device), yt_va.to(device)

    seeds3 = [42, 101, 202]
    mqar_depth: Dict[str, Any] = {}
    for cfg_name, nl, dm, dff in [("2L_d64", 2, 64, 128), ("2L_d128", 2, 128, 320), ("3L_d128", 3, 128, 320)]:
        mqar_depth[cfg_name] = {}
        for mname in ["StandardTransformer", "PureTTT", "MetaPhase_Law34"]:
            runs = []
            for seed in seeds3:
                set_seed(seed)
                evolving = mname == "MetaPhase_Law34"
                fixed_op = {"StandardTransformer": "global_attn", "PureTTT": "fast_weight_ttt", "MetaPhase_Law34": None}[mname]
                mod = MetaPhaseNet(
                    vocab_size=64, out_dim=64, d_model=dm, n_heads=4, n_layers=nl, d_ff=dff,
                    max_len=128, causal=True, n_bins=0, chunk_size=16,
                    fixed_op=fixed_op, compile_fixed_submodules=(not evolving),
                ).to(device)
                opt = build_optimizer(mod, base_lr=3e-3, arch_lr=4e-2 if evolving else 0.0)
                baseline_fe = None
                for s in range(900):
                    if evolving and s == 660:
                        hard_freeze_winners_from_logits(mod, allow_identity=True)
                        opt = build_optimizer(mod, base_lr=1.5e-3, arch_lr=0.0)
                    idx = torch.randint(0, len(x_tr_g), (128,), device=device)
                    xb, yb, ytb = x_tr_g[idx], y_tr_g[idx], yt_tr_g[idx]
                    t_mask = yb.masked_fill(ytb == 0, -100)
                    mod.train(); opt.zero_grad(set_to_none=True)
                    if evolving and s < 480:
                        f_ops = [OPS4[s % 4]] * nl if (s % 5 != 4) else [OPS4[random.randint(0, 3)] for _ in range(nl)]
                        loss = focal_anti_hijack_ce(mod(xb, forced_ops=f_ops), t_mask, gamma=2.0, ignore_index=-100)
                    elif evolving and s < 660:
                        tau = 1.5 - 1.25 * ((s - 480) / 179.0)
                        f_ops, f_idx, sum_lp = sample_per_layer_ops(mod, tau=tau, allow_identity=True)
                        ce = focal_anti_hijack_ce(mod(xb, forced_ops=f_ops), t_mask, gamma=2.0, ignore_index=-100)
                        fe = float(ce.item()) + 0.06 * compute_sampled_cost(f_idx, 48, device)
                        baseline_fe = fe if baseline_fe is None else 0.9 * baseline_fe + 0.1 * fe
                        loss = ce + (fe - baseline_fe) * sum_lp
                    else:
                        loss = F.cross_entropy(mod(xb).view(-1, 64), t_mask.view(-1), ignore_index=-100)
                    loss.backward(); nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt.step()
                mod.eval()
                with torch.no_grad():
                    preds = mod(x_va_g).argmax(dim=-1)
                    lc = int(((preds == y_va_g) & (yt_va_g == 1)).sum().item()) / int((yt_va_g == 1).sum().item())
                    mc = int(((preds == y_va_g) & (yt_va_g == 2)).sum().item()) / int((yt_va_g == 2).sum().item())
                ops = [l["op_winner"] for l in mod.export_architecture()["layers"]]
                runs.append({"seed": seed, "local_acc": lc, "mqar_acc": mc, "ops": ops})
            mqar_depth[cfg_name][mname] = {
                "local_acc": summarize_seeds([r["local_acc"] for r in runs]),
                "mqar_acc": summarize_seeds([r["mqar_acc"] for r in runs]),
                "ops_per_seed": [r["ops"] for r in runs],
            }
            print(f"  [E8B {cfg_name} {mname:19s}] mqar={mqar_depth[cfg_name][mname]['mqar_acc']['mean']*100:.2f}+/-{mqar_depth[cfg_name][mname]['mqar_acc']['std']*100:.2f}% | ops={mqar_depth[cfg_name][mname]['ops_per_seed']}")

    return {"e8a_long_context_lm": lm_long, "e8b_mqar_depth_ablation": mqar_depth, "wall_time_s": time.perf_counter() - t0}


# ==============================================================================
# E1B-CONV: N=192 CONVERGENCE HORIZON SWEEP (450, 900, 1800 STEPS)
# ==============================================================================


def run_e1b_convergence(device: torch.device) -> Dict[str, Any]:
    print("\n=== E1B Convergence Horizon Sweep at Unseen N=192 (450 -> 900 -> 1800 Steps) ===")
    t0 = time.perf_counter()

    # Load frozen N=48 anchor calibration from E1
    e1_fp = "results_gpu/p0_e1.json"
    if not os.path.exists(e1_fp):
        e1_fp = "results_gpu/science_p0_results.json"
    with open(e1_fp) as f:
        d = json.load(f)
    anc = d["e1_prospective_ood"]["anchor_losses_n48"]

    def pred3(rho: float, op: str) -> float:
        a0, a5, a1 = anc["0.0"][op], anc["0.5"][op], anc["1.0"][op]
        return (1.0 - rho / 0.5) * a0 + (rho / 0.5) * a5 if rho <= 0.5 else (1.0 - (rho - 0.5) / 0.5) * a5 + ((rho - 0.5) / 0.5) * a1

    x_tr, y_tr, yt_tr = generate_sequence_hybrid_v2(4000, seed=7192, seq_len=192)
    x_va, y_va, yt_va = generate_sequence_hybrid_v2(512, seed=8192, seq_len=192)
    x_tr, y_tr, yt_tr = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
    x_va, y_va, yt_va = x_va.to(device), y_va.to(device), yt_va.to(device)

    rhos = [0.25, 0.50, 0.75, 1.00]
    lambdas = [0.0, 0.25, 0.60, 1.20]
    costs192 = op_costs_for_len(192)
    seeds2 = [42, 101]
    horizons = [450, 900, 1800]
    res_by_h: Dict[str, Any] = {}

    for H in horizons:
        ind_losses = {str(r): {} for r in rhos}
        for r in rhos:
            for op in OPS4:
                vals = []
                for s in seeds2:
                    set_seed(s + 192)
                    m = make_model(device, max_len=256, fixed_op=op)
                    opt = build_optimizer(m, base_lr=4e-3, arch_lr=0.0)
                    for _ in range(H):
                        idx = torch.randint(0, len(x_tr), (64,), device=device)
                        m.train(); opt.zero_grad(set_to_none=True)
                        loss = eval_loss_rho(m, x_tr[idx], y_tr[idx], yt_tr[idx], r)
                        loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                    m.eval()
                    with torch.no_grad():
                        vals.append(float(eval_loss_rho(m, x_va, y_va, yt_va, r).item()))
                ind_losses[str(r)][op] = float(np.mean(vals))

        # Compare frozen N=48 prediction vs IndGT at horizon H
        matches = 0
        pred_g, gt_g = [], []
        nfe_p, nfe_g = [], []
        for r in rhos:
            rp, rg = [], []
            for lam in lambdas:
                fp = np.array([pred3(r, op) + lam * costs192[op] for op in OPS4])
                fg = np.array([ind_losses[str(r)][op] + lam * costs192[op] for op in OPS4])
                wp, wg = OPS4[int(np.argmin(fp))], OPS4[int(np.argmin(fg))]
                rp.append(wp); rg.append(wg); matches += int(wp == wg)
                nfe_p.extend(((-fp) - np.mean(-fp)).tolist())
                nfe_g.extend(((-fg) - np.mean(-fg)).tolist())
            pred_g.append(rp); gt_g.append(rg)

        st = block_perm_stats(nfe_p, nfe_g, 16, n_perm=25000)
        res_by_h[str(H)] = {
            "steps": H, "ind_gt_losses": ind_losses, "pred_grid": pred_g, "ind_gt_grid": gt_g,
            "pred_vs_gt_acc": matches / 16.0, "matches": matches, "stats": st,
        }
        print(f"  [E1B_Conv H={H:4d}] Attn@rho=1.0 loss={ind_losses['1.0']['global_attn']:.4f} | PredFrom48 vs IndGT={matches}/16 ({matches/16*100:.1f}%) | cell_r={st['mean_within_cell_spearman_r']:.3f}")

    return {"horizons": res_by_h, "costs192": costs192, "wall_time_s": time.perf_counter() - t0}


def merge_p1(out_dir: str, out_path: str) -> None:
    res: Dict[str, Any] = {}
    for k, fn in [("e7_pde_baselines", "p1_e7.json"), ("e8_lm_and_mqar", "p1_e8.json"), ("e1b_convergence", "p1_e1b_conv.json")]:
        fp = os.path.join(out_dir, fn)
        if os.path.exists(fp):
            with open(fp) as f:
                res[k] = json.load(f)
    save_json(res, out_path)
    print(f"[Merged P1] Saved {out_path} with keys={list(res.keys())}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["e7", "e8", "e1b_conv", "merge"])
    parser.add_argument("--out", type=str, default="results_gpu/p1_out.json")
    parser.add_argument("--out_dir", type=str, default="results_gpu")
    args = parser.parse_args()

    if args.mode == "merge":
        merge_p1(args.out_dir, args.out)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "e7":
        save_json(run_e7_pde_baselines(device), args.out)
    elif args.mode == "e8":
        save_json(run_e8_lm_and_mqar(device), args.out)
    elif args.mode == "e1b_conv":
        save_json(run_e1b_convergence(device), args.out)


if __name__ == "__main__":
    main()
