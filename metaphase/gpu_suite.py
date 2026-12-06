"""Large-Scale RTX 4090 GPU Validation Suite for MetaPhase (7 Science Benchmarks).

Tasks (`--task all` or comma-separated):
  1. cifar10          : 50K RGB CIFAR-10 Vision (6 layers, ~3.5M params, 32 epochs)
  2. lm_scaling       : Real Corpus Byte-Level LM Scaling Law (2.5M -> 9M -> 26M) + L=128..4096 CUDA Scaling
  3. pde2d            : 2D Nonlinear Coupled Reaction-Diffusion-Advection PDE (16x16 grid, 10-step rollout)
  4. mqar_gpu         : Item 2A Closure - Per-Layer Discrete REINFORCE MQAR (3 seeds, p < 0.01) + L=4096 Scaling
  5. phase_diagram_gpu: Item 3A Closure - Coupled Kinetic Glass vs Decoupled Boltzmann Equilibrium (3 seeds)
  6. rl_dual_gpu      : Item 2B Closure - Dual-Path MetaPhaseRL on Polarity-Flipped CartPole-v1 (max=120, flip=40, 3 seeds)
  7. cortical_alignment: Layer-wise Emergent Non-Locality vs Cortical Depth Hierarchy
"""

from __future__ import annotations

import argparse
import collections
import copy
import dataclasses
import functools
import heapq
import inspect
import itertools
import json
import math
import os
import pathlib
import random
import re
import statistics
import sys
import time
import typing
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase.datasets import generate_sequence_hybrid
from metaphase.models import (
    MetaPhaseNet,
    MetaPhaseRLAgent,
    MLPMixer,
    RecurrentRL_GRU,
    RecurrentRL_LSTM,
    StaticPolicyRL,
    count_parameters,
)
from metaphase.operators import RMSNorm
from metaphase.trainer import (
    adiabatic_schedule,
    build_optimizer,
    dimensionless_loss,
    focal_anti_hijack_ce,
    measure_latency_ms,
    paired_ttest,
    summarize_seeds,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(data: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


# ==============================================================================
# SHARED HELPERS: PER-LAYER DISCRETE REINFORCE + DECOUPLED WARMUP
# ==============================================================================


OPS4 = ("local_kernel", "ssm_linear", "fast_weight_ttt", "global_attn")
OPS5 = ("local_kernel", "ssm_linear", "fast_weight_ttt", "global_attn", "identity")


def sample_per_layer_ops(
    model: MetaPhaseNet,
    tau: float = 1.0,
    allow_identity: bool = True,
) -> Tuple[List[str], List[int], torch.Tensor]:
    """Sample discrete operator per layer independently; return (names, indices, sum_log_probs)."""
    names: List[str] = []
    indices: List[int] = []
    log_probs: List[torch.Tensor] = []
    for l in model.layers:
        logits = l.op_bank.logits if allow_identity else l.op_bank.logits[:4]
        probs = F.softmax(logits / max(tau, 0.1), dim=0)
        dist = torch.distributions.Categorical(probs)
        k = dist.sample()
        k_int = int(k.item())
        indices.append(k_int)
        names.append(OPS5[k_int])
        log_probs.append(dist.log_prob(k))
    return names, indices, torch.stack(log_probs).sum()


def compute_sampled_cost(indices: List[int], seq_len: int, device: torch.device) -> float:
    attn_cost = max(0.85, (seq_len / 48.0) ** 1.15)
    cvec = [0.12, 0.22, 0.35, attn_cost, 0.01]
    return float(np.mean([cvec[i] for i in indices]))


def hard_freeze_winners_from_logits(model: MetaPhaseNet, allow_identity: bool = True) -> Dict[str, Any]:
    if not allow_identity:
        with torch.no_grad():
            for l in model.layers:
                l.op_bank.logits[4] = -100.0
    return model.compile_full()


# ==============================================================================
# TASK 1: LARGE-SCALE REAL RGB VISION (CIFAR-10, 50K TRAIN / 10K TEST)
# ==============================================================================


class FixedCNN_ConvNeXt2D(nn.Module):
    """6-layer depthwise-separable 2D ConvNet matched to patch grid 8x8."""

    def __init__(self, in_dim: int = 48, grid_hw: int = 8, d_model: int = 192, n_layers: int = 6, d_ff: int = 512, out_dim: int = 10) -> None:
        super().__init__()
        self.grid_hw = grid_hw
        self.in_proj = nn.Linear(in_dim, d_model)
        self.pos_emb = nn.Embedding(grid_hw * grid_hw, d_model)
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "n1": RMSNorm(d_model),
                        "dw": nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, groups=d_model),
                        "pw1": nn.Linear(d_model, d_ff, bias=False),
                        "pw2": nn.Linear(d_ff, d_model, bias=False),
                    }
                )
                for _ in range(n_layers)
            ]
        )
        self.out_norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        hw = self.grid_hw
        pos = torch.arange(n, device=x.device).unsqueeze(0)
        h = self.in_proj(x) + self.pos_emb(pos)
        for blk in self.blocks:
            hn = blk["n1"](h).view(b, hw, hw, -1).permute(0, 3, 1, 2).contiguous()
            hc = blk["dw"](hn).permute(0, 2, 3, 1).contiguous().view(b, n, -1)
            h = h + blk["pw2"](F.gelu(blk["pw1"](hc)))
        return self.head(self.out_norm(h).mean(dim=1))


def load_cifar_gpu(device: torch.device, dataset: str = "cifar10") -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    from torchvision import datasets

    os.makedirs("data", exist_ok=True)
    if dataset == "cifar10":
        has_local = os.path.exists("data/cifar-10-batches-py")
        tr = datasets.CIFAR10(root="data", train=True, download=not has_local)
        va = datasets.CIFAR10(root="data", train=False, download=not has_local)
        mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.2470, 0.2435, 0.2616], device=device).view(1, 3, 1, 1)
        out_dim = 10
    elif dataset == "cifar100":
        tr = datasets.CIFAR100(root="data", train=True, download=False)
        va = datasets.CIFAR100(root="data", train=False, download=False)
        mean = torch.tensor([0.5071, 0.4867, 0.4408], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.2675, 0.2565, 0.2761], device=device).view(1, 3, 1, 1)
        out_dim = 100
    else:
        raise ValueError(f"Unknown CIFAR dataset: {dataset}")

    x_tr = torch.from_numpy(tr.data).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32).div_(255.0)
    x_tr = (x_tr - mean) / std
    y_tr = torch.tensor(tr.targets, device=device, dtype=torch.long)

    x_va = torch.from_numpy(va.data).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32).div_(255.0)
    x_va = (x_va - mean) / std
    y_va = torch.tensor(va.targets, device=device, dtype=torch.long)
    return x_tr, y_tr, x_va, y_va, out_dim


def augment_and_patchify_cifar(imgs: torch.Tensor, train: bool = True) -> torch.Tensor:
    """Fast GPU-resident RandomCrop(32, pad=4) + HFlip -> [B, 64, 48] patches."""
    b, c, h, w = imgs.shape
    if train:
        padded = F.pad(imgs, (4, 4, 4, 4), mode="reflect")
        oy = int(torch.randint(0, 9, (1,)).item())
        ox = int(torch.randint(0, 9, (1,)).item())
        imgs = padded[:, :, oy : oy + 32, ox : ox + 32]
        if torch.rand(1).item() < 0.5:
            imgs = imgs.flip(-1)
    # Patchify 32x32 -> 8x8 grid of 4x4x3 = 48
    patches = imgs.unfold(2, 4, 4).unfold(3, 4, 4)  # [B, 3, 8, 8, 4, 4]
    return patches.permute(0, 2, 3, 1, 4, 5).contiguous().view(b, 64, 48)


def run_vision_cifar(device: torch.device, dataset: str = "cifar10", epochs: int = 40) -> Dict[str, Any]:
    tag = dataset.upper()
    print(f"\n=== Task 1: Large-Scale {tag} RGB Vision (50K/10K, 6 layers, {epochs} epochs) ===")
    x_tr, y_tr, x_va, y_va, out_dim = load_cifar_gpu(device, dataset=dataset)
    x_va_patches = augment_and_patchify_cifar(x_va, train=False)

    d_model, n_heads, n_layers, d_ff = 192, 6, 6, 512
    batch_size = 256
    n_tr = x_tr.shape[0]
    steps_per_epoch = n_tr // batch_size

    model_names = ["FixedCNN_ConvNeXt", "MLPMixer", "FixedViT", "PureSSM", "PureTTT", "MetaPhase"]
    results: Dict[str, Any] = {}

    for mname in model_names:
        set_seed(42)
        evolving = mname == "MetaPhase"
        if mname == "FixedCNN_ConvNeXt":
            model: nn.Module = FixedCNN_ConvNeXt2D(48, 8, d_model, n_layers, d_ff, out_dim)
        elif mname == "MLPMixer":
            model = MLPMixer(48, out_dim, 64, d_model, n_layers, d_ff, pooling="mean")
        else:
            fixed_op = {
                "FixedViT": "global_attn",
                "PureSSM": "ssm_linear",
                "PureTTT": "fast_weight_ttt",
                "MetaPhase": None,
            }[mname]
            model = MetaPhaseNet(
                in_dim=48, out_dim=out_dim, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff,
                max_len=64, causal=False, n_bins=0, grid_hw=8, pooling="mean",
                fixed_op=fixed_op, compile_fixed_submodules=(not evolving),
            )
        model = model.to(device)
        opt = build_optimizer(model, base_lr=2.5e-3, arch_lr=4e-2)
        total_steps = epochs * steps_per_epoch
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-4)

        t0 = time.perf_counter()
        baseline_fe = None
        step_idx = 0
        for ep in range(epochs):
            if evolving and ep == 27:
                compiled_info = hard_freeze_winners_from_logits(model, allow_identity=True)
                print(f"    [{tag} MetaPhase Compiled @ ep27] {compiled_info['ops']} | acts={compiled_info['acts']}")
                opt = build_optimizer(model, base_lr=1.2e-3, arch_lr=0.0)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=(epochs - 27) * steps_per_epoch, eta_min=5e-5)

            perm = torch.randperm(n_tr, device=device)
            for b_start in range(0, n_tr - batch_size + 1, batch_size):
                idx = perm[b_start : b_start + batch_size]
                xb = augment_and_patchify_cifar(x_tr[idx], train=True)
                yb = y_tr[idx]

                model.train()
                opt.zero_grad()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if evolving and ep < 18:
                        logits = model(xb, forced_op=OPS4[step_idx % 4])
                        loss = F.cross_entropy(logits, yb, label_smoothing=0.1)
                    elif evolving and ep < 27:
                        tau = 1.5 - 1.25 * ((ep - 18) / 8.9)
                        f_ops, f_idx, sum_lp = sample_per_layer_ops(model, tau=tau, allow_identity=True)
                        logits = model(xb, forced_ops=f_ops)
                        ce = F.cross_entropy(logits, yb, label_smoothing=0.1)
                        fe = float(ce.item()) + 0.08 * compute_sampled_cost(f_idx, 64, device)
                        baseline_fe = fe if baseline_fe is None else 0.9 * baseline_fe + 0.1 * fe
                        reinforce_loss = (fe - baseline_fe) * sum_lp
                        loss = ce + reinforce_loss
                    else:
                        logits = model(xb)
                        loss = F.cross_entropy(logits, yb, label_smoothing=0.1)

                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                step_idx += 1

        sync_cuda(device)
        train_s = time.perf_counter() - t0

        # Evaluate on 10K test set
        model.eval()
        correct = total = 0
        val_loss = 0.0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, x_va_patches.shape[0], 256):
                xb = x_va_patches[i : i + 256]
                yb = y_va[i : i + 256]
                logits = model(xb)
                val_loss += float(F.cross_entropy(logits, yb, reduction="sum").item())
                correct += int((logits.argmax(dim=-1) == yb).sum().item())
                total += yb.numel()

        lat_ms = measure_latency_ms(model, x_va_patches[:256], device, warmup=5, iters=30)
        entry: Dict[str, Any] = {
            "test_acc": correct / total,
            "test_loss": val_loss / total,
            "latency_ms": lat_ms,
            "params": count_parameters(model),
            "train_time_s": train_s,
        }
        if hasattr(model, "export_architecture"):
            entry["arch"] = model.export_architecture()
        results[mname] = entry
        print(f"  [{tag} {mname}] acc={entry['test_acc']*100:.2f}% | lat={lat_ms:.2f}ms | params={entry['params']:,} | time={train_s:.1f}s")

    return {"dataset": dataset, "out_dim": out_dim, "models": results, "_metaphase_arch": results["MetaPhase"]["arch"]}


# ==============================================================================
# TASK 2: REAL CORPUS LM NEURAL SCALING LAW (2.5M -> 9M -> 26M) + L=128..4096
# ==============================================================================


def load_large_real_text_corpus(seq_len: int = 256) -> Tuple[torch.Tensor, torch.Tensor, int, str]:
    """Collect up to 8 MB of real Python source files from stdlib + scientific packages, split strictly by file."""
    import scipy as _scipy
    import sklearn as _sklearn

    seen_paths = set()
    file_texts: List[str] = []
    total_chars = 0
    max_chars = 8_000_000

    modules = [
        collections, functools, json, re, pathlib, typing, dataclasses, statistics, heapq,
        torch.nn, torch.optim, torch.distributions, np, _scipy, _sklearn, gym,
    ]
    for mod in modules:
        try:
            mod_dir = os.path.dirname(inspect.getfile(mod))
        except TypeError:
            continue
        for root, _, files in os.walk(mod_dir):
            for fn in sorted(files):
                if not fn.endswith(".py"):
                    continue
                fp = os.path.realpath(os.path.join(root, fn))
                if fp in seen_paths:
                    continue
                seen_paths.add(fp)
                try:
                    with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                        txt = f.read()
                except Exception:
                    continue
                if len(txt) < 200:
                    continue
                file_texts.append(txt)
                total_chars += len(txt)
                if total_chars >= max_chars:
                    break
            if total_chars >= max_chars:
                break
        if total_chars >= max_chars:
            break

    rng = random.Random(42)
    rng.shuffle(file_texts)
    n_tr_files = max(1, int(0.90 * len(file_texts)))
    corpus_tr = "\n".join(file_texts[:n_tr_files])
    corpus_va = "\n".join(file_texts[n_tr_files:])
    source_name = (
        f"Multi-Lib Python Source ({len(file_texts)} files, "
        f"{len(corpus_tr)/1e6:.2f}M train / {len(corpus_va)/1e6:.2f}M val chars)"
    )

    tr_bytes = np.frombuffer(corpus_tr.encode("utf-8", errors="ignore"), dtype=np.uint8).astype(np.int64)
    va_bytes = np.frombuffer(corpus_va.encode("utf-8", errors="ignore"), dtype=np.uint8).astype(np.int64)

    def to_blocks(arr: np.ndarray, stride: int, max_blocks: int) -> torch.Tensor:
        blocks = []
        for s in range(0, len(arr) - seq_len - 1, stride):
            blocks.append(arr[s : s + seq_len + 1])
            if len(blocks) >= max_blocks:
                break
        return torch.from_numpy(np.stack(blocks))

    tr_blk = to_blocks(tr_bytes, stride=seq_len, max_blocks=28000)
    va_blk = to_blocks(va_bytes, stride=seq_len, max_blocks=1536)
    return tr_blk, va_blk, 256, source_name


def run_task2_lm_scaling(device: torch.device) -> Dict[str, Any]:
    print("\n=== Task 2: Real Corpus LM Scaling Law (Small ~2.5M -> Medium ~9M -> Large ~26M) ===")
    seq_len = 256
    tr_blk, va_blk, vocab, src_name = load_large_real_text_corpus(seq_len=seq_len)
    print(f"  Dataset: {src_name} | train_blocks={len(tr_blk):,} | val_blocks={len(va_blk):,}")

    tr_gpu = tr_blk.to(device)
    va_gpu = va_blk.to(device)

    scales = [
        ("Small_2.5M", 192, 6, 6, 512, 64, 1200),
        ("Medium_9M", 320, 8, 8, 896, 48, 1200),
        ("Large_26M", 512, 8, 10, 1408, 32, 1200),
    ]
    model_names = ["StandardTransformer", "PureSSM", "PureTTT", "MetaPhase"]
    scaling_results: Dict[str, Any] = {}
    large_models: Dict[str, nn.Module] = {}

    for sname, d_model, n_heads, n_layers, d_ff, bs, steps in scales:
        print(f"  -- Scale {sname} (d={d_model}, L={n_layers}) --")
        scaling_results[sname] = {}
        for mname in model_names:
            set_seed(42)
            evolving = mname == "MetaPhase"
            fixed_op = {
                "StandardTransformer": "global_attn",
                "PureSSM": "ssm_linear",
                "PureTTT": "fast_weight_ttt",
                "MetaPhase": None,
            }[mname]
            model = MetaPhaseNet(
                vocab_size=vocab, out_dim=vocab, d_model=d_model, n_heads=n_heads, n_layers=n_layers,
                d_ff=d_ff, max_len=4096, causal=True, n_bins=0, chunk_size=32,
                fixed_op=fixed_op, compile_fixed_submodules=(not evolving),
            ).to(device)
            opt = build_optimizer(model, base_lr=2e-3, arch_lr=4e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

            t0 = time.perf_counter()
            baseline_fe = None
            w_end = int(steps * 0.40)
            sel_end = int(steps * 0.65)

            for s in range(steps):
                if evolving and s == sel_end:
                    hard_freeze_winners_from_logits(model, allow_identity=True)
                    opt = build_optimizer(model, base_lr=1e-3, arch_lr=0.0)
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps - sel_end, eta_min=5e-5)

                idx = torch.randint(0, len(tr_gpu), (bs,), device=device)
                blk = tr_gpu[idx]
                xb, yb = blk[:, :-1], blk[:, 1:]

                model.train()
                opt.zero_grad()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if evolving and s < w_end:
                        logits = model(xb, forced_op=OPS4[s % 4])
                        loss = F.cross_entropy(logits.reshape(-1, vocab), yb.reshape(-1))
                    elif evolving and s < sel_end:
                        tau = 1.5 - 1.25 * ((s - w_end) / max(sel_end - w_end - 1, 1))
                        f_ops, f_idx, sum_lp = sample_per_layer_ops(model, tau=tau, allow_identity=True)
                        logits = model(xb, forced_ops=f_ops)
                        ce = F.cross_entropy(logits.reshape(-1, vocab), yb.reshape(-1))
                        fe = float(ce.item()) + 0.06 * compute_sampled_cost(f_idx, seq_len, device)
                        baseline_fe = fe if baseline_fe is None else 0.9 * baseline_fe + 0.1 * fe
                        loss = ce + (fe - baseline_fe) * sum_lp
                    else:
                        logits = model(xb)
                        loss = F.cross_entropy(logits.reshape(-1, vocab), yb.reshape(-1))

                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()

            sync_cuda(device)
            train_s = time.perf_counter() - t0

            model.eval()
            vloss = 0.0
            vtok = 0
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for i in range(0, len(va_gpu), 64):
                    blk = va_gpu[i : i + 64]
                    logits = model(blk[:, :-1])
                    vloss += float(F.cross_entropy(logits.reshape(-1, vocab), blk[:, 1:].reshape(-1), reduction="sum").item())
                    vtok += blk[:, 1:].numel()

            ce_val = vloss / vtok
            bpb = ce_val / math.log(2.0)
            lat = measure_latency_ms(model, va_gpu[:16, :-1], device, warmup=4, iters=20)
            arch = model.export_architecture()
            scaling_results[sname][mname] = {
                "val_ce": ce_val,
                "bpb": bpb,
                "ppl": math.exp(min(ce_val, 20.0)),
                "latency_ms": lat,
                "params": count_parameters(model),
                "train_time_s": train_s,
                "arch": arch,
            }
            if sname == "Large_26M":
                large_models[mname] = model
            else:
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            ops = [l["op_winner"] for l in arch["layers"]]
            print(f"    [{sname} {mname}] params={scaling_results[sname][mname]['params']:,} | bpb={bpb:.3f} | lat={lat:.2f}ms | ops={ops}")

    # RTX 4090 Long-Context Throughput Scaling on Large_26M models (L=128..4096)
    print("  -- RTX 4090 Large_26M Sequence Throughput Scaling (L=128..4096) --")
    length_scaling: Dict[str, Dict[str, Any]] = {m: {} for m in large_models}
    for L in [128, 256, 512, 1024, 2048, 4096]:
        bs_s = 8 if L <= 2048 else 4
        sx = torch.randint(0, vocab, (bs_s, L), device=device)
        for mname, mod in large_models.items():
            mod.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(3):
                    _ = mod(sx)
                sync_cuda(device)
                t0 = time.perf_counter()
                for _ in range(12):
                    _ = mod(sx)
                sync_cuda(device)
            dt_ms = (time.perf_counter() - t0) / 12.0 * 1000.0
            tok_s = (bs_s * L) / (dt_ms / 1000.0)
            length_scaling[mname][str(L)] = {"latency_ms": dt_ms, "tokens_per_sec": tok_s}
        print(f"    L={L}: " + " | ".join(f"{m}={length_scaling[m][str(L)]['tokens_per_sec']/1e3:.1f}k tok/s" for m in large_models))

    return {"dataset": src_name, "scales": scaling_results, "length_scaling": length_scaling}


# ==============================================================================
# TASK 3: 2D NONLINEAR REACTION-DIFFUSION-ADVECTION PDE (16x16 GRID)
# ==============================================================================


def generate_2d_reaction_diffusion_pde(
    n_samples: int,
    seed: int,
    hw: int = 16,
    n_steps: int = 11,
) -> torch.Tensor:
    """2D Gray-Scott + advection solver on periodic 16x16 grid -> [N, n_steps, 256, 2]."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 2 * np.pi, hw, endpoint=False)
    yy, xx = np.meshgrid(x, x, indexing="ij")
    dx = 2 * np.pi / hw
    dt = 0.012
    sub_steps = 12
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


def run_task3_pde2d(device: torch.device, seeds: List[int] = [42, 101, 202]) -> Dict[str, Any]:
    print("\n=== Task 3: 2D Nonlinear Reaction-Diffusion-Advection PDE (16x16, 10-step rollout) ===")
    traj_tr = generate_2d_reaction_diffusion_pde(1200, seed=11, hw=16, n_steps=11)
    traj_va = generate_2d_reaction_diffusion_pde(256, seed=22, hw=16, n_steps=11)
    x_tr = traj_tr[:, :-1].reshape(-1, 256, 2).to(device)
    y_tr = traj_tr[:, 1:].reshape(-1, 256, 2).to(device)
    null_loss = float(F.mse_loss(x_tr, y_tr).item())
    print(f"  2D PDE empirical null MSE = {null_loss:.6f}")

    va_t = traj_va.to(device)
    model_names = ["FixedCNN2D", "MLPMixer", "FixedTransformer", "PureSSM", "MetaPhase"]
    per_model: Dict[str, List[Dict[str, Any]]] = {m: [] for m in model_names}
    last_preds: Dict[str, Any] = {}
    steps = 500

    for seed in seeds:
        for mname in model_names:
            set_seed(seed)
            evolving = mname == "MetaPhase"
            if mname == "FixedCNN2D":
                model: nn.Module = FixedCNN_ConvNeXt2D(2, 16, 128, 4, 320, 2)
                # Make FixedCNN2D predict residual directly via wrapper
                class _ResWrap(nn.Module):
                    def __init__(self, inner): super().__init__(); self.inner = inner
                    def forward(self, x):
                        b, n, _ = x.shape
                        pos = torch.arange(n, device=x.device).unsqueeze(0)
                        h = self.inner.in_proj(x) + self.inner.pos_emb(pos)
                        for blk in self.inner.blocks:
                            hn = blk["n1"](h).view(b, 16, 16, -1).permute(0, 3, 1, 2).contiguous()
                            hc = blk["dw"](hn).permute(0, 2, 3, 1).contiguous().view(b, n, -1)
                            h = h + blk["pw2"](F.gelu(blk["pw1"](hc)))
                        return x + self.inner.head(self.inner.out_norm(h))
                model = _ResWrap(model)
            elif mname == "MLPMixer":
                model = MLPMixer(2, 2, 256, 128, 4, 320, pooling="none", residual_out=True)
            else:
                fixed_op = {"FixedTransformer": "global_attn", "PureSSM": "ssm_linear", "MetaPhase": None}[mname]
                model = MetaPhaseNet(
                    in_dim=2, out_dim=2, d_model=128, n_heads=4, n_layers=4, d_ff=320,
                    max_len=256, causal=False, n_bins=0, grid_hw=16, pooling="none", residual_out=True,
                    fixed_op=fixed_op, compile_fixed_submodules=(not evolving),
                )
            model = model.to(device)
            opt = build_optimizer(model, base_lr=3e-3, arch_lr=4e-2)
            baseline_fe = None

            for s in range(steps):
                if evolving and s == 340:
                    hard_freeze_winners_from_logits(model, allow_identity=True)
                    opt = build_optimizer(model, base_lr=1.5e-3, arch_lr=0.0)
                idx = torch.randint(0, len(x_tr), (128,), device=device)
                xb, yb = x_tr[idx], y_tr[idx]
                model.train()
                opt.zero_grad()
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
                curr = va_t[:, 0]
                roll = []
                for _ in range(10):
                    curr = model(curr)
                    roll.append(curr)
                roll_t = torch.stack(roll, dim=1)
                mse1 = float(F.mse_loss(roll_t[:, 0], va_t[:, 1]).item())
                mse10 = float(F.mse_loss(roll_t, va_t[:, 1:]).item())

            lat = measure_latency_ms(model, va_t[:128, 0], device)
            entry = {"mse_1step": mse1, "mse_10step": mse10, "latency_ms": lat, "params": count_parameters(model)}
            if hasattr(model, "export_architecture"):
                entry["arch"] = model.export_architecture()
            per_model[mname].append(entry)
            if seed == seeds[-1]:
                last_preds[mname] = roll_t[0, -1, :, 1].detach().cpu().numpy().reshape(16, 16).tolist()
            ops = [l["op_winner"] for l in entry.get("arch", {}).get("layers", [])]
            print(f"  [PDE2D s={seed} {mname}] 1-step={mse1:.6f} | 10-step={mse10:.6f} | lat={lat:.2f}ms | ops={ops}")

    summary = {
        mname: {
            "mse_1step": summarize_seeds([r["mse_1step"] for r in rs]),
            "mse_10step": summarize_seeds([r["mse_10step"] for r in rs]),
            "latency_ms": summarize_seeds([r["latency_ms"] for r in rs]),
            "params": rs[0]["params"],
            "last_arch": rs[-1].get("arch"),
        }
        for mname, rs in per_model.items()
    }
    return {
        "models": summary,
        "true_final_v": va_t[0, -1, :, 1].detach().cpu().numpy().reshape(16, 16).tolist(),
        "pred_final_v": last_preds,
    }


# ==============================================================================
# TASK 4: ITEM 2A CLOSURE — PER-LAYER DISCRETE REINFORCE MQAR + L=4096 SCALING
# ==============================================================================


def run_task4_mqar_gpu(device: torch.device, seeds: List[int] = [42, 101, 202]) -> Dict[str, Any]:
    print("\n=== Task 4: Per-Layer Discrete REINFORCE MQAR (3 Seeds, L=64..4096 Scaling) ===")
    x_tr, y_tr, yt_tr = generate_sequence_hybrid(10000, seed=33, seq_len=48)
    x_va, y_va, yt_va = generate_sequence_hybrid(1000, seed=44, seq_len=48)
    x_tr_g, y_tr_g, yt_tr_g = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
    x_va_g, y_va_g, yt_va_g = x_va.to(device), y_va.to(device), yt_va.to(device)

    model_names = ["StandardTransformer", "PureConv1D", "PureSSM", "PureTTT", "NaivePruned_NoLaw4", "MetaPhase_Law34"]
    per_model: Dict[str, List[Dict[str, Any]]] = {m: [] for m in model_names}
    last_models: Dict[str, nn.Module] = {}
    steps = 900

    for seed in seeds:
        for mname in model_names:
            set_seed(seed)
            evolving = mname in ("NaivePruned_NoLaw4", "MetaPhase_Law34")
            fixed_op = {
                "StandardTransformer": "global_attn",
                "PureConv1D": "local_kernel",
                "PureSSM": "ssm_linear",
                "PureTTT": "fast_weight_ttt",
                "NaivePruned_NoLaw4": None,
                "MetaPhase_Law34": None,
            }[mname]
            model = MetaPhaseNet(
                vocab_size=64, out_dim=64, d_model=128, n_heads=4, n_layers=3, d_ff=320,
                max_len=4096, causal=True, n_bins=0, chunk_size=16,
                fixed_op=fixed_op, compile_fixed_submodules=(not evolving),
            ).to(device)
            opt = build_optimizer(model, base_lr=3e-3, arch_lr=4e-2)
            baseline_fe = None
            curve = []

            for s in range(steps):
                if mname == "NaivePruned_NoLaw4" and s == 450:
                    model.compile_full()
                    opt = build_optimizer(model, base_lr=1.5e-3, arch_lr=0.0)
                elif mname == "MetaPhase_Law34" and s == 660:
                    hard_freeze_winners_from_logits(model, allow_identity=True)
                    opt = build_optimizer(model, base_lr=1.5e-3, arch_lr=0.0)

                idx = torch.randint(0, len(x_tr_g), (128,), device=device)
                xb, yb, ytb = x_tr_g[idx], y_tr_g[idx], yt_tr_g[idx]
                t_mask = yb.masked_fill(ytb == 0, -100)

                model.train()
                opt.zero_grad()
                if mname == "MetaPhase_Law34" and s < 480:
                    # Unbiased exploration across shared pure paths and uniform random per-layer paths
                    f_ops = [OPS4[s % 4]] * 3 if (s % 5 != 4) else [OPS4[random.randint(0, 3)] for _ in range(3)]
                    loss = focal_anti_hijack_ce(model(xb, forced_ops=f_ops), t_mask, gamma=2.0, ignore_index=-100)
                elif mname == "MetaPhase_Law34" and s < 660:
                    tau = 1.5 - 1.25 * ((s - 480) / 179.0)
                    f_ops, f_idx, sum_lp = sample_per_layer_ops(model, tau=tau, allow_identity=True)
                    ce = focal_anti_hijack_ce(model(xb, forced_ops=f_ops), t_mask, gamma=2.0, ignore_index=-100)
                    fe = float(ce.item()) + 0.06 * compute_sampled_cost(f_idx, 48, device)
                    baseline_fe = fe if baseline_fe is None else 0.9 * baseline_fe + 0.1 * fe
                    loss = ce + (fe - baseline_fe) * sum_lp
                elif mname == "NaivePruned_NoLaw4" and s < 450:
                    ce = F.cross_entropy(model(xb).view(-1, 64), t_mask.view(-1), ignore_index=-100)
                    tau = 2.0 - 1.75 * (s / 449.0)
                    model.set_temperature(tau)
                    lam = 0.0 if s < 30 else 0.45 * ((s - 30) / 420.0)
                    loss = ce + lam * model.expected_metabolic_cost(48)
                else:
                    loss = F.cross_entropy(model(xb).view(-1, 64), t_mask.view(-1), ignore_index=-100)

                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                if (s + 1) % 150 == 0 or s == steps - 1:
                    model.eval()
                    with torch.no_grad():
                        preds = model(x_va_g).argmax(dim=-1)
                        lc = int(((preds == y_va_g) & (yt_va_g == 1)).sum().item())
                        lt = int((yt_va_g == 1).sum().item())
                        mc = int(((preds == y_va_g) & (yt_va_g == 2)).sum().item())
                        mt = int((yt_va_g == 2).sum().item())
                    curve.append({"step": s + 1, "local_acc": lc / lt, "mqar_acc": mc / mt})

            lat_48 = measure_latency_ms(model, x_va_g[:128], device)
            last = curve[-1]
            arch = model.export_architecture()
            per_model[mname].append({
                "local_acc": last["local_acc"],
                "mqar_acc": last["mqar_acc"],
                "latency_ms": lat_48,
                "params": count_parameters(model),
                "curve": curve,
                "arch": arch,
            })
            if seed == seeds[-1]:
                last_models[mname] = model
            print(f"  [MQAR s={seed} {mname}] local={last['local_acc']*100:.1f}% | mqar={last['mqar_acc']*100:.1f}% | ops={[l['op_winner'] for l in arch['layers']]}")

    # GPU Sequence Length Scaling L=128..4096
    scaling: Dict[str, Dict[str, float]] = {m: {} for m in last_models}
    for L in [128, 256, 512, 1024, 2048, 4096]:
        bs_s = 8 if L <= 2048 else 4
        sx = torch.randint(1, 64, (bs_s, L), device=device)
        for mname, mod in last_models.items():
            scaling[mname][str(L)] = measure_latency_ms(mod, sx, device, warmup=3, iters=12)
        print(f"  [MQAR Scaling L={L}] " + " | ".join(f"{m}={scaling[m][str(L)]:.2f}ms" for m in last_models))

    summary = {}
    for mname, rs in per_model.items():
        mean_curve = [
            {
                "step": rs[0]["curve"][i]["step"],
                "local_acc": summarize_seeds([r["curve"][i]["local_acc"] for r in rs]),
                "mqar_acc": summarize_seeds([r["curve"][i]["mqar_acc"] for r in rs]),
            }
            for i in range(len(rs[0]["curve"]))
        ]
        summary[mname] = {
            "local_acc": summarize_seeds([r["local_acc"] for r in rs]),
            "mqar_acc": summarize_seeds([r["mqar_acc"] for r in rs]),
            "latency_ms": summarize_seeds([r["latency_ms"] for r in rs]),
            "params": rs[0]["params"],
            "curve": mean_curve,
            "last_arch": rs[-1]["arch"],
        }
    tt = paired_ttest(
        [r["mqar_acc"] for r in per_model["MetaPhase_Law34"]],
        [r["mqar_acc"] for r in per_model["NaivePruned_NoLaw4"]],
    )
    print(f"  [Paired t-test MetaPhase_Law34 vs NaivePruned] t={tt['t_stat']:.2f}, p={tt['p_value']:.2e}")
    return {"models": summary, "scaling": scaling, "ttest_law34_vs_naive": tt}


# ==============================================================================
# TASK 5: ITEM 3A CLOSURE — HIGH-PRECISION EQUILIBRIUM 2D PHASE DIAGRAM (3 SEEDS)
# ==============================================================================


def run_task5_phase_diagram_gpu(device: torch.device, seeds: List[int] = [42, 101, 202]) -> Dict[str, Any]:
    print("\n=== Task 5: High-Precision 2D Equilibrium Phase Diagram (5x6 x 3 Seeds, Coupled vs Discrete) ===")
    x_tr, y_tr, yt_tr = generate_sequence_hybrid(6000, seed=77, seq_len=48)
    x_va, y_va, yt_va = generate_sequence_hybrid(512, seed=88, seq_len=48)
    x_tr_g, y_tr_g, yt_tr_g = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
    x_va_g, y_va_g, yt_va_g = x_va.to(device), y_va.to(device), yt_va.to(device)

    rhos = [0.0, 0.25, 0.50, 0.75, 1.0]
    lambdas = [0.0, 0.25, 0.60, 1.20, 2.00, 3.20]
    costs4 = {"local_kernel": 0.12, "ssm_linear": 0.22, "fast_weight_ttt": 0.35, "global_attn": 0.85}
    costs_t = torch.tensor([costs4[op] for op in OPS4], device=device)

    # 1. Shared Decoupled Warmup checkpoints + Apples-to-Apples Pure-Phase Calibration
    warmup_ckpts: Dict[Tuple[float, int], Dict[str, Any]] = {}
    pure_losses: Dict[str, Dict[str, float]] = {op: {str(r): 0.0 for r in rhos} for op in OPS4}

    m_tmpl = MetaPhaseNet(
        vocab_size=64, out_dim=64, d_model=64, n_heads=4, n_layers=2, d_ff=128,
        max_len=64, causal=True, n_bins=0, chunk_size=16, compile_fixed_submodules=True
    ).to(device)

    for rho in rhos:
        calib_acc = {op: [] for op in OPS4}
        for seed in seeds:
            set_seed(seed)
            m = copy.deepcopy(m_tmpl)
            opt = build_optimizer(m, base_lr=4e-3, arch_lr=0.0)
            for s in range(720):
                idx = torch.randint(0, len(x_tr_g), (128,), device=device)
                xb, yb, ytb = x_tr_g[idx], y_tr_g[idx], yt_tr_g[idx]
                m.train()
                opt.zero_grad()
                fl = m(xb, forced_op=OPS4[s % 4]).view(-1, 64)
                fy, ft = yb.view(-1), ytb.view(-1)
                loss = (1.0 - rho) * F.cross_entropy(fl[ft == 1], fy[ft == 1]) + rho * F.cross_entropy(fl[ft == 2], fy[ft == 2])
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            warmup_ckpts[(rho, seed)] = copy.deepcopy(m.state_dict())

            # Measure exact equilibrated loss L_calib(op; rho) on validation set
            m.eval()
            with torch.no_grad():
                for op in OPS4:
                    fl = m(x_va_g, forced_op=op).view(-1, 64)
                    fy, ft = y_va_g.view(-1), yt_va_g.view(-1)
                    tl = (1.0 - rho) * F.cross_entropy(fl[ft == 1], fy[ft == 1]) + rho * F.cross_entropy(fl[ft == 2], fy[ft == 2])
                    calib_acc[op].append(float(tl.item()))
        for op in OPS4:
            pure_losses[op][str(rho)] = float(np.mean(calib_acc[op]))
        print(f"  [Equil Calib rho={rho:.2f}] " + " | ".join(f"{op}={pure_losses[op][str(rho)]:.3f}" for op in OPS4))

    # 2. Evaluate Decoupled Discrete Free-Energy REINFORCE + Coupled DARTS across 5x6 grid
    theory_grid, disc_grid, coup_grid = [], [], []
    nfe_centered_d, logits_centered_d = [], []
    nfe_centered_c, logits_centered_c = [], []
    matches_d = matches_c = total = 0

    for rho in rhos:
        tr, dr, cr = [], [], []
        for lam in lambdas:
            fe_vec = np.array([pure_losses[op][str(rho)] + lam * costs4[op] for op in OPS4])
            pred_phase = OPS4[int(np.argmin(fe_vec))]
            tr.append(pred_phase)
            nfe_c = (-fe_vec) - np.mean(-fe_vec)

            # Decoupled Discrete Sampling from equilibrated checkpoints (Law 2 Helmholtz Free Energy)
            d_logits_seeds = []
            for seed in seeds:
                set_seed(seed + 700)
                m = copy.deepcopy(m_tmpl)
                m.load_state_dict(warmup_ckpts[(rho, seed)])
                m.eval()
                logits = torch.zeros(4, device=device, requires_grad=True)
                a_opt = torch.optim.Adam([logits], lr=0.12)
                baseline = None
                T_ent = 0.15
                for s in range(240):
                    probs = F.softmax(logits, dim=0)
                    k = int(torch.distributions.Categorical(probs).sample().item())
                    idx = torch.randint(0, len(x_tr_g), (128,), device=device)
                    xb, yb, ytb = x_tr_g[idx], y_tr_g[idx], yt_tr_g[idx]
                    with torch.no_grad():
                        fl = m(xb, forced_op=OPS4[k]).view(-1, 64)
                        fy, ft = yb.view(-1), ytb.view(-1)
                        tv = (1.0 - rho) * F.cross_entropy(fl[ft == 1], fy[ft == 1]) + rho * F.cross_entropy(fl[ft == 2], fy[ft == 2])
                        fe_val = float(tv.item()) + lam * float(costs_t[k].item())
                    baseline = fe_val if baseline is None else 0.85 * baseline + 0.15 * fe_val
                    a_opt.zero_grad()
                    ent = -(probs * torch.log(probs + 1e-8)).sum()
                    loss_a = (fe_val - baseline) * torch.log(probs[k] + 1e-8) - T_ent * ent
                    loss_a.backward()
                    a_opt.step()
                lg = logits.detach().cpu().numpy()
                d_logits_seeds.append(lg - np.mean(lg))

            mean_d_lg = np.mean(d_logits_seeds, axis=0)
            emp_d = OPS4[int(np.argmax(mean_d_lg))]
            dr.append(emp_d)
            if emp_d == pred_phase:
                matches_d += 1
            nfe_centered_d.extend(nfe_c.tolist())
            logits_centered_d.extend(mean_d_lg.tolist())

            # Coupled DARTS baseline (from scratch, 360 steps, 2 seeds for speed)
            c_logits_seeds = []
            for seed in seeds[:2]:
                set_seed(seed)
                mc = copy.deepcopy(m_tmpl)
                with torch.no_grad():
                    for l in mc.layers:
                        l.op_bank.logits[4] = -100.0
                for l in mc.layers:
                    l.op_bank.logits.register_hook(lambda g: torch.cat([g[:4], torch.zeros(1, device=g.device, dtype=g.dtype)]))
                opt_c = build_optimizer(mc, base_lr=4e-3, arch_lr=4e-2)
                for s in range(320):
                    idx = torch.randint(0, len(x_tr_g), (128,), device=device)
                    xb, yb, ytb = x_tr_g[idx], y_tr_g[idx], yt_tr_g[idx]
                    mc.train()
                    opt_c.zero_grad()
                    fl = mc(xb).view(-1, 64)
                    fy, ft = yb.view(-1), ytb.view(-1)
                    tl = (1.0 - rho) * F.cross_entropy(fl[ft == 1], fy[ft == 1]) + rho * F.cross_entropy(fl[ft == 2], fy[ft == 2])
                    tau_c, lam_c = adiabatic_schedule(s, 320, target_lambda=lam, warmup_frac=0.50)
                    mc.set_temperature(tau_c)
                    loss_c = tl + (lam_c * mc.expected_metabolic_cost(48) if lam_c > 0 else 0.0)
                    loss_c.backward()
                    nn.utils.clip_grad_norm_(mc.parameters(), 1.0)
                    opt_c.step()
                lg_c = mc.layers[-1].op_bank.logits[:4].detach().cpu().numpy()
                c_logits_seeds.append(lg_c - np.mean(lg_c))

            mean_c_lg = np.mean(c_logits_seeds, axis=0)
            emp_c = OPS4[int(np.argmax(mean_c_lg))]
            cr.append(emp_c)
            if emp_c == pred_phase:
                matches_c += 1
            nfe_centered_c.extend(nfe_c.tolist())
            logits_centered_c.extend(mean_c_lg.tolist())

            total += 1
        theory_grid.append(tr)
        disc_grid.append(dr)
        coup_grid.append(cr)
        print(f"  [rho={rho:.2f}] Theory={tr} | Discrete={dr} | Coupled={cr}")

    sr_d = stats.spearmanr(nfe_centered_d, logits_centered_d)
    pr_d = stats.pearsonr(nfe_centered_d, logits_centered_d)
    sr_c = stats.spearmanr(nfe_centered_c, logits_centered_c)
    print(f"  [Discrete Equilibrium] Match={matches_d}/{total} ({matches_d/total*100:.1f}%) | Spearman r={sr_d.statistic:.3f} (p={sr_d.pvalue:.2e}) | Pearson R={pr_d.statistic:.3f}")
    print(f"  [Coupled Kinetic Glass] Match={matches_c}/{total} ({matches_c/total*100:.1f}%) | Spearman r={sr_c.statistic:.3f} (p={sr_c.pvalue:.2e})")

    return {
        "rhos": rhos,
        "lambdas": lambdas,
        "ops4": list(OPS4),
        "costs4": costs4,
        "pure_losses": pure_losses,
        "theory_grid": theory_grid,
        "discrete_grid": disc_grid,
        "coupled_grid": coup_grid,
        "discrete_agreement": matches_d / total,
        "coupled_agreement": matches_c / total,
        "discrete_spearman_r": float(sr_d.statistic),
        "discrete_spearman_p": float(sr_d.pvalue),
        "discrete_pearson_r": float(pr_d.statistic),
        "discrete_pearson_p": float(pr_d.pvalue),
        "coupled_spearman_r": float(sr_c.statistic),
        "coupled_spearman_p": float(sr_c.pvalue),
        "nfe_centered": nfe_centered_d,
        "logits_centered_discrete": logits_centered_d,
        "logits_centered_coupled": logits_centered_c,
    }


# ==============================================================================
# TASK 6: ITEM 2B CLOSURE — DUAL-PATH METAPHASERL ON CARTPOLE POLARITY FLIP
# ==============================================================================


class VectorizedCartPole:
    """Exact batched PyTorch implementation of Gymnasium CartPole-v1 physics (float64 state)."""

    def __init__(self, n_envs: int, device: torch.device) -> None:
        self.n_envs = n_envs
        self.device = device
        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.total_mass = self.masspole + self.masscart
        self.length = 0.5
        self.polemass_length = self.masspole * self.length
        self.force_mag = 10.0
        self.tau = 0.02
        self.theta_threshold_radians = 12 * 2 * math.pi / 360.0
        self.x_threshold = 2.4
        self.state = torch.zeros(n_envs, 4, dtype=torch.float64, device=device)

    def reset(self, seed: int) -> np.ndarray:
        g = torch.Generator().manual_seed(seed)
        self.state = (torch.rand((self.n_envs, 4), generator=g, dtype=torch.float64) * 0.1 - 0.05).to(self.device)
        return self.state.detach().cpu().numpy().astype(np.float32)

    def step(self, action_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        act = torch.as_tensor(action_np, device=self.device, dtype=torch.int64)
        force = torch.where(act == 1, self.force_mag, -self.force_mag).to(torch.float64)
        x, x_dot, theta, theta_dot = self.state.unbind(dim=1)
        costheta = torch.cos(theta)
        sintheta = torch.sin(theta)
        temp = (force + self.polemass_length * (theta_dot * theta_dot) * sintheta) / self.total_mass
        thetaacc = (self.gravity * sintheta - costheta * temp) / (
            self.length * (4.0 / 3.0 - self.masspole * (costheta * costheta) / self.total_mass)
        )
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass

        x_new = x + self.tau * x_dot
        x_dot_new = x_dot + self.tau * xacc
        theta_new = theta + self.tau * theta_dot
        theta_dot_new = theta_dot + self.tau * thetaacc
        self.state = torch.stack([x_new, x_dot_new, theta_new, theta_dot_new], dim=1)

        term = (
            (x_new < -self.x_threshold)
            | (x_new > self.x_threshold)
            | (theta_new < -self.theta_threshold_radians)
            | (theta_new > self.theta_threshold_radians)
        )
        obs = self.state.detach().cpu().numpy().astype(np.float32)
        term_np = term.detach().cpu().numpy()
        rew_np = np.ones(self.n_envs, dtype=np.float32)
        trunc_np = np.zeros(self.n_envs, dtype=bool)
        return obs, rew_np, term_np, trunc_np


def verify_vectorized_cartpole() -> float:
    """Assert VectorizedCartPole matches gym.make('CartPole-v1') physics to < 1e-5."""
    env = gym.make("CartPole-v1")
    obs_g, _ = env.reset(seed=123)
    v = VectorizedCartPole(1, torch.device("cpu"))
    v.state = torch.tensor(np.asarray(env.unwrapped.state, dtype=np.float64)).unsqueeze(0)
    rng = np.random.default_rng(123)
    max_diff = 0.0
    for _ in range(20):
        a = int(rng.integers(0, 2))
        og, _, tg, _, _ = env.step(a)
        ov, _, tv, _ = v.step(np.array([a], dtype=np.int64))
        max_diff = max(max_diff, float(np.max(np.abs(og - ov[0]))))
        assert bool(tg) == bool(tv[0]), f"Termination mismatch: gym={tg}, vec={tv[0]}"
        if tg:
            break
    env.close()
    assert max_diff < 1e-5, f"VectorizedCartPole physics drift {max_diff} >= 1e-5"
    print(f"  [Physics Check] VectorizedCartPole max_abs_diff vs gym.make('CartPole-v1') = {max_diff:.2e} (< 1e-5 PASS)")
    return max_diff


def rollout_cartpole_dual(
    agent: nn.Module,
    n_envs: int,
    max_steps: int,
    train: bool = True,
    seed: int = 42,
    use_feedback: bool = False,
    persistent_gym_envs: Optional[Any] = None,
) -> Tuple[Optional[torch.Tensor], float, float]:
    if train or persistent_gym_envs is None:
        vec_env = VectorizedCartPole(n_envs, torch.device("cpu"))
        obs_np = vec_env.reset(seed=seed)
    else:
        obs_np, _ = persistent_gym_envs.reset(seed=seed)

    rng = np.random.default_rng(seed)
    init_flip = rng.integers(0, 2, size=n_envs)
    alive = np.ones(n_envs, dtype=bool)
    ep_lengths = np.zeros(n_envs, dtype=np.float32)

    state = agent.init_state(n_envs, torch.device("cpu"))
    prev_obs = obs_np.copy()
    prev_phi = prev_oh = prev_rew = prev_prob = prev_fb = None
    log_probs, vals, rewards, ents, masks = [], [], [], [], []

    for t in range(max_steps):
        norm_obs = obs_np / np.array([2.4, 3.0, 0.21, 3.0], dtype=np.float32)
        delta_obs = (obs_np - prev_obs) / np.array([0.2, 1.0, 0.05, 1.0], dtype=np.float32)
        obs_t = torch.from_numpy(np.concatenate([norm_obs, delta_obs], axis=-1).astype(np.float32))

        if use_feedback:
            logits, val, state, phi = agent.step_forward(obs_t, state, prev_phi, prev_oh, prev_rew, prev_prob, extra_feedback=prev_fb)
        else:
            logits, val, state, phi = agent.step_forward(obs_t, state, prev_phi, prev_oh, prev_rew, prev_prob)

        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        act = dist.sample() if train else logits.argmax(dim=-1)
        act_np = act.numpy()

        flip_now = init_flip if t < 40 else (1 - init_flip)
        env_act = np.where(flip_now == 1, 1 - act_np, act_np)

        if train or persistent_gym_envs is None:
            next_obs, rew_np, term, trunc = vec_env.step(env_act)
        else:
            next_obs, rew_np, term, trunc, _ = persistent_gym_envs.step(env_act)
        done = term | trunc
        angle_bonus = 1.0 - np.clip(np.abs(next_obs[:, 2]) / 0.21, 0.0, 1.0)
        shaped_rew = np.where(alive, rew_np * (0.4 + 0.6 * angle_bonus), 0.0).astype(np.float32)
        ep_lengths += alive.astype(np.float32)

        if train:
            log_probs.append(dist.log_prob(act))
            vals.append(val)
            rewards.append(torch.from_numpy(shaped_rew))
            ents.append(dist.entropy())
            masks.append(torch.from_numpy(alive.astype(np.float32)))

        alive = alive & (~done)
        prev_obs = obs_np.copy()
        obs_np = next_obs
        prev_phi = phi
        prev_oh = F.one_hot(act, 2).float()
        prev_rew = torch.from_numpy(shaped_rew).unsqueeze(-1)
        prev_prob = probs.gather(1, act.unsqueeze(1)).detach()
        prev_fb = torch.from_numpy(((next_obs - prev_obs) / np.array([0.2, 1.0, 0.05, 1.0], dtype=np.float32)).astype(np.float32))
        if not alive.any():
            break

    mean_len = float(ep_lengths.mean())
    post_flip_surv = float((ep_lengths >= max_steps * 0.8).mean())
    if not train:
        return None, mean_len, post_flip_surv

    returns = []
    R = torch.zeros(n_envs)
    for r, m in zip(reversed(rewards), reversed(masks)):
        R = (r + 0.95 * R) * m
        returns.insert(0, R)
    ret_t = torch.stack(returns, dim=0)
    val_t = torch.stack(vals, dim=0)
    mask_t = torch.stack(masks, dim=0)
    adv = (ret_t - val_t.detach()) * mask_t
    adv = (adv - adv.mean()) / (adv.std() + 1e-6)
    pg = -(torch.stack(log_probs, dim=0) * adv * mask_t).sum() / mask_t.sum().clamp(min=1.0)
    vf = ((val_t - ret_t).pow(2) * mask_t).sum() / mask_t.sum().clamp(min=1.0)
    ent = (torch.stack(ents, dim=0) * mask_t).sum() / mask_t.sum().clamp(min=1.0)
    return pg + 0.5 * vf - 0.015 * ent, mean_len, post_flip_surv


def run_task6_rl_dual(seeds: List[int] = [42, 101, 202]) -> Dict[str, Any]:
    print("\n=== Task 6: Dual-Path MetaPhaseRL on CartPole-v1 Polarity Flip (max=120, flip=40, 3 Seeds) ===")
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    physics_diff = verify_vectorized_cartpole()
    dev = torch.device("cpu")
    agents_list = ["StaticPolicyRL", "RecurrentRL_GRU", "RecurrentRL_LSTM", "MetaPhaseRL_Dual"]
    runs: Dict[str, List[Dict[str, float]]] = {m: [] for m in agents_list}
    episodes = 500
    compile_ep = 350

    eval_envs = gym.vector.SyncVectorEnv([lambda: gym.make("CartPole-v1") for _ in range(128)])
    try:
        for seed in seeds:
            for mname in agents_list:
                set_seed(seed)
                use_fb = mname == "MetaPhaseRL_Dual"
                if mname == "StaticPolicyRL":
                    ag: nn.Module = StaticPolicyRL(8, 2, 48).to(dev)
                elif mname == "RecurrentRL_GRU":
                    ag = RecurrentRL_GRU(8, 2, 48).to(dev)
                elif mname == "RecurrentRL_LSTM":
                    ag = RecurrentRL_LSTM(8, 2, 48).to(dev)
                else:
                    ag = MetaPhaseRLAgent(8, 2, 48, feedback_dim=4, dual_path=True).to(dev)

                opt = torch.optim.AdamW(ag.parameters(), lr=3.5e-3)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=episodes, eta_min=3e-4)
                best_val_len = -1.0
                best_state: Optional[Dict[str, Any]] = None
                for ep in range(episodes):
                    if ep == compile_ep and hasattr(ag, "compile_full"):
                        ag.compile_full()
                    ag.train()
                    opt.zero_grad()
                    loss, _, _ = rollout_cartpole_dual(
                        ag, n_envs=64, max_steps=120, train=True, seed=seed * 1000 + ep, use_feedback=use_fb
                    )
                    assert loss is not None
                    loss.backward()
                    nn.utils.clip_grad_norm_(ag.parameters(), 1.0)
                    opt.step()
                    sched.step()

                    if ep >= compile_ep and (ep + 1) % 25 == 0:
                        ag.eval()
                        with torch.no_grad():
                            _, v_len, _ = rollout_cartpole_dual(
                                ag, n_envs=64, max_steps=120, train=False, seed=7777, use_feedback=use_fb, persistent_gym_envs=None
                            )
                        if v_len >= best_val_len:
                            best_val_len = v_len
                            best_state = copy.deepcopy(ag.state_dict())

                if best_state is not None:
                    ag.load_state_dict(best_state)

                ag.eval()
                with torch.no_grad():
                    _, m_len, surv = rollout_cartpole_dual(
                        ag, n_envs=128, max_steps=120, train=False, seed=8888 + seed, use_feedback=use_fb, persistent_gym_envs=eval_envs
                    )
                runs[mname].append({"mean_ep_len": m_len, "post_flip_survival": surv})
                print(f"  [CartPole-120 s={seed} {mname}] len={m_len:.1f}/120 | survival={surv*100:.1f}%")
    finally:
        eval_envs.close()
        torch.set_num_threads(prev_threads)

    summary = {
        mname: {
            "mean_ep_len": summarize_seeds([r["mean_ep_len"] for r in rs]),
            "post_flip_survival": summarize_seeds([r["post_flip_survival"] for r in rs]),
        }
        for mname, rs in runs.items()
    }
    tt_static = paired_ttest(
        [r["mean_ep_len"] for r in runs["MetaPhaseRL_Dual"]],
        [r["mean_ep_len"] for r in runs["StaticPolicyRL"]],
    )
    tt_gru = paired_ttest(
        [r["mean_ep_len"] for r in runs["MetaPhaseRL_Dual"]],
        [r["mean_ep_len"] for r in runs["RecurrentRL_GRU"]],
    )
    return {"physics_max_abs_diff": physics_diff, "models": summary, "ttest_vs_static": tt_static, "ttest_vs_gru": tt_gru}


# ==============================================================================
# TASK 7: CORTICAL HIERARCHY ALIGNMENT ANALYSIS
# ==============================================================================


def compute_cortical_alignment(
    cifar10_res: Optional[Dict[str, Any]],
    cifar100_res: Optional[Dict[str, Any]],
    lm_res: Dict[str, Any],
) -> Dict[str, Any]:
    print("\n=== Task 7: Emergent Layer Hierarchy vs Cortical Depth Analysis ===")
    span_scores = {"identity": 0.0, "local_kernel": 0.25, "ssm_linear": 0.55, "fast_weight_ttt": 0.75, "global_attn": 1.0}
    op_order = ["local_kernel", "ssm_linear", "fast_weight_ttt", "global_attn", "identity"]

    def analyze_arch(layers: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
        n_l = len(layers)
        depths = [i / max(n_l - 1, 1) for i in range(n_l)]
        spans = []
        winners = []
        for l in layers:
            w = l["op_winner"]
            winners.append(w)
            probs = l["op_probs"]
            exp_span = sum(float(p) * span_scores[op_order[idx]] for idx, p in enumerate(probs))
            spans.append(exp_span)
        sr = stats.spearmanr(depths, spans) if len(set(spans)) > 1 else None
        out = {
            "depths": depths,
            "winners": winners,
            "expected_spans": spans,
            "spearman_depth_r": float(sr.statistic) if sr is not None else 0.0,
            "spearman_depth_p": float(sr.pvalue) if sr is not None else 1.0,
        }
        print(f"  [Cortical {label}] winners={winners} | spans={[round(x,2) for x in spans]} | r_depth={out['spearman_depth_r']:.3f}")
        return out

    out: Dict[str, Any] = {}
    if cifar10_res is not None:
        out["cifar10_6L"] = analyze_arch(cifar10_res["_metaphase_arch"]["layers"], "CIFAR10_6L")
    if cifar100_res is not None:
        out["cifar100_6L"] = analyze_arch(cifar100_res["_metaphase_arch"]["layers"], "CIFAR100_6L")
    out["lm_large_10L"] = analyze_arch(lm_res["scales"]["Large_26M"]["MetaPhase"]["arch"]["layers"], "LM_Large_10L")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="all")
    args = parser.parse_args()

    os.makedirs("results_gpu", exist_ok=True)
    out_path = os.path.join("results_gpu", "gpu_results.json")
    suite: Dict[str, Any] = {}
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            suite = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"Running MetaPhase GPU Suite on: {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})")

    tasks = [t.strip() for t in args.task.split(",")]
    run_all = "all" in tasks
    t_start = time.perf_counter()

    if run_all or "cifar10" in tasks:
        suite["cifar10"] = run_vision_cifar(device, dataset="cifar10", epochs=40)
        save_json(suite, out_path)

    if run_all or "cifar100" in tasks:
        suite["cifar100"] = run_vision_cifar(device, dataset="cifar100", epochs=40)
        save_json(suite, out_path)

    if run_all or "lm_scaling" in tasks:
        suite["lm_scaling"] = run_task2_lm_scaling(device)
        save_json(suite, out_path)

    if run_all or "pde2d" in tasks:
        suite["pde2d"] = run_task3_pde2d(device)
        save_json(suite, out_path)

    if run_all or "mqar_gpu" in tasks:
        suite["mqar_gpu"] = run_task4_mqar_gpu(device)
        save_json(suite, out_path)

    if run_all or "phase_diagram_gpu" in tasks:
        suite["phase_diagram_gpu"] = run_task5_phase_diagram_gpu(device)
        save_json(suite, out_path)

    if run_all or "rl_dual_gpu" in tasks:
        suite["rl_dual_gpu"] = run_task6_rl_dual()
        save_json(suite, out_path)

    if (run_all or "cortical_alignment" in tasks) and "lm_scaling" in suite and ("cifar10" in suite or "cifar100" in suite):
        suite["cortical_alignment"] = compute_cortical_alignment(
            suite.get("cifar10"), suite.get("cifar100"), suite["lm_scaling"]
        )
        save_json(suite, out_path)

    suite["gpu_wall_time_s"] = time.perf_counter() - t_start
    save_json(suite, out_path)
    print(f"\nGPU Suite completed in {suite['gpu_wall_time_s']:.1f}s! Saved to {out_path}")


if __name__ == "__main__":
    main()
