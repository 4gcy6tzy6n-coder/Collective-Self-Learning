"""Master Multi-Seed Benchmark Suite for MetaPhase (7 Benchmarks x 8 Paradigms).

Saves incremental JSON results to `results_metaphase/suite_results.json` after each benchmark.
"""

from __future__ import annotations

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
from scipy import stats
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase.datasets import (
    generate_burgers_pde_dataset,
    generate_networkx_graph_dataset,
    generate_sequence_hybrid,
    load_real_code_lm_dataset,
    load_real_vision_dataset,
    make_grid_geometry,
)
from metaphase.models import (
    FixedCNN2D,
    MLPMixer,
    MetaPhaseNet,
    MetaPhaseRLAgent,
    RecurrentRL_GRU,
    RecurrentRL_LSTM,
    StaticPolicyRL,
    count_parameters,
)
from metaphase.trainer import (
    adiabatic_schedule,
    build_optimizer,
    focal_anti_hijack_ce,
    get_device,
    measure_latency_ms,
    paired_ttest,
    summarize_seeds,
    sync_device,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_json(data: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# ==============================================================================
# BENCHMARK 1: REAL VISION (FashionMNIST / Digits)
# ==============================================================================


def run_benchmark_1_vision(device: torch.device, seeds: List[int] = [42, 101, 202]) -> Dict[str, Any]:
    print("\n=== Benchmark 1: Real Vision (Multi-Seed) ===")
    vis = load_real_vision_dataset(data_dir="data", max_train=12000, max_val=2000, seed=42)
    hw = vis["grid_hw"]
    in_dim = vis["in_dim"]
    out_dim = vis["out_dim"]
    n_tok = hw * hw
    rel_bins, local_mask, _ = make_grid_geometry(hw, hw)
    rel_bins, local_mask = rel_bins.to(device), local_mask.to(device)

    tr_loader = DataLoader(TensorDataset(vis["x_tr"], vis["y_tr"]), batch_size=64, shuffle=True, drop_last=True)
    va_loader = DataLoader(TensorDataset(vis["x_va"], vis["y_va"]), batch_size=128, shuffle=False)

    model_names = ["FixedCNN2D", "MLPMixer", "FixedViT", "PureSSM", "PureTTT", "MetaPhase"]
    per_model_runs: Dict[str, List[Dict[str, Any]]] = {m: [] for m in model_names}
    steps = 450
    stage1 = 270

    for seed in seeds:
        for mname in model_names:
            set_seed(seed)
            evolving = mname == "MetaPhase"
            if mname == "FixedCNN2D":
                model = FixedCNN2D(grid_hw=hw, in_ch=in_dim, d_model=64, n_layers=3, out_dim=out_dim)
            elif mname == "MLPMixer":
                model = MLPMixer(in_dim=in_dim, out_dim=out_dim, n_tokens=n_tok, d_model=64, n_layers=3, d_ff=192, pooling="mean")
            else:
                fixed_op = {
                    "FixedViT": "global_attn",
                    "PureSSM": "ssm_linear",
                    "PureTTT": "fast_weight_ttt",
                    "MetaPhase": None,
                }[mname]
                model = MetaPhaseNet(
                    in_dim=in_dim, out_dim=out_dim, d_model=64, n_heads=4, n_layers=3, d_ff=192,
                    causal=False, n_bins=10, pooling="mean", fixed_op=fixed_op, compile_fixed_submodules=(not evolving)
                )
            model = model.to(device)
            opt = build_optimizer(model, base_lr=3e-3, arch_lr=3e-2)
            tr_iter = iter(tr_loader)

            for s in range(steps):
                if evolving and s == stage1:
                    model.compile_full()
                    opt = build_optimizer(model, base_lr=2e-3, arch_lr=1e-2)
                try:
                    xb, yb = next(tr_iter)
                except StopIteration:
                    tr_iter = iter(tr_loader)
                    xb, yb = next(tr_iter)
                xb, yb = xb.to(device), yb.to(device)

                model.train()
                opt.zero_grad()
                logits = model(xb, rel_bins=rel_bins, local_mask=local_mask)
                loss = F.cross_entropy(logits, yb)
                if evolving and s < stage1:
                    tau, lam = adiabatic_schedule(s, stage1, target_lambda=0.30, warmup_frac=0.35)
                    model.set_temperature(tau)
                    if lam > 0:
                        loss = loss + lam * model.expected_metabolic_cost(n_tok)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            model.eval()
            correct = total = 0
            vloss = 0.0
            with torch.no_grad():
                for xb, yb in va_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    logits = model(xb, rel_bins=rel_bins, local_mask=local_mask)
                    vloss += F.cross_entropy(logits, yb, reduction="sum").item()
                    correct += int((logits.argmax(dim=-1) == yb).sum().item())
                    total += yb.numel()

            lat_ms = measure_latency_ms(
                model, vis["x_va"][:128].to(device), device, rel_bins=rel_bins, local_mask=local_mask
            )
            run_entry: Dict[str, Any] = {
                "val_acc": correct / total,
                "val_loss": vloss / total,
                "latency_ms": lat_ms,
                "params": count_parameters(model),
            }
            if hasattr(model, "export_architecture"):
                run_entry["arch"] = model.export_architecture()
            if mname == "MetaPhase":
                radii: Dict[str, List[float]] = {"r=0": [], "r=1": [], "r=1.41": [], "r>=2": []}
                for l in model.layers:
                    if l.op_bank.compiled_op == "local_kernel":
                        bk = l.op_bank.ops["local_kernel"].bin_kernel.detach().abs().mean(dim=0).cpu().tolist()
                        radii["r=0"].append(bk[4])
                        radii["r=1"].append(float(np.mean([bk[1], bk[3], bk[5], bk[7]])))
                        radii["r=1.41"].append(float(np.mean([bk[0], bk[2], bk[6], bk[8]])))
                        radii["r>=2"].append(0.0)
                run_entry["spatial_profile"] = {k: (float(np.mean(v)) if v else 0.0) for k, v in radii.items()}
            per_model_runs[mname].append(run_entry)
            print(f"  [Vision s={seed} {mname}] acc={run_entry['val_acc']*100:.1f}% | lat={lat_ms:.2f}ms")

    summary = {}
    for mname, runs in per_model_runs.items():
        summary[mname] = {
            "val_acc": summarize_seeds([r["val_acc"] for r in runs]),
            "val_loss": summarize_seeds([r["val_loss"] for r in runs]),
            "latency_ms": summarize_seeds([r["latency_ms"] for r in runs]),
            "params": runs[0]["params"],
            "last_arch": runs[-1].get("arch"),
            "last_spatial_profile": runs[-1].get("spatial_profile"),
        }
    return {"dataset": vis["name"], "models": summary}


# ==============================================================================
# BENCHMARK 2: REAL PYTHON CODE CHARACTER LM
# ==============================================================================


def run_benchmark_2_code_lm(device: torch.device, seeds: List[int] = [42, 101]) -> Dict[str, Any]:
    print("\n=== Benchmark 2: Real Python Code Character LM (L=128) ===")
    ds = load_real_code_lm_dataset(seq_len=128)
    vocab = ds["vocab_size"]
    tr_loader = DataLoader(TensorDataset(ds["x_tr"], ds["y_tr"]), batch_size=64, shuffle=True, drop_last=True)
    va_loader = DataLoader(TensorDataset(ds["x_va"], ds["y_va"]), batch_size=128, shuffle=False)

    model_names = ["StandardTransformer", "PureConv1D", "PureSSM", "PureTTT", "MetaPhase"]
    per_model_runs: Dict[str, List[Dict[str, Any]]] = {m: [] for m in model_names}
    steps = 500
    stage1 = 300

    for seed in seeds:
        for mname in model_names:
            set_seed(seed)
            evolving = mname == "MetaPhase"
            fixed_op = {
                "StandardTransformer": "global_attn",
                "PureConv1D": "local_kernel",
                "PureSSM": "ssm_linear",
                "PureTTT": "fast_weight_ttt",
                "MetaPhase": None,
            }[mname]
            model = MetaPhaseNet(
                vocab_size=vocab, out_dim=vocab, d_model=96, n_heads=4, n_layers=3, d_ff=256,
                max_len=256, causal=True, n_bins=0, chunk_size=16, fixed_op=fixed_op,
                compile_fixed_submodules=(not evolving)
            ).to(device)
            opt = build_optimizer(model, base_lr=3e-3, arch_lr=2.5e-2)
            tr_iter = iter(tr_loader)

            for s in range(steps):
                if evolving and s == stage1:
                    model.compile_full()
                    opt = build_optimizer(model, base_lr=2e-3, arch_lr=1e-2)
                try:
                    xb, yb = next(tr_iter)
                except StopIteration:
                    tr_iter = iter(tr_loader)
                    xb, yb = next(tr_iter)
                xb, yb = xb.to(device), yb.to(device)

                model.train()
                opt.zero_grad()
                logits = model(xb)
                loss = F.cross_entropy(logits.view(-1, vocab), yb.view(-1))
                if evolving and s < stage1:
                    tau, lam = adiabatic_schedule(s, stage1, target_lambda=0.08, warmup_frac=0.4)
                    model.set_temperature(tau)
                    if lam > 0:
                        loss = loss + lam * model.expected_metabolic_cost(128)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            model.eval()
            vloss = 0.0
            vtok = 0
            vcorrect = 0
            with torch.no_grad():
                for xb, yb in va_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    logits = model(xb)
                    vloss += F.cross_entropy(logits.view(-1, vocab), yb.view(-1), reduction="sum").item()
                    vcorrect += int((logits.argmax(dim=-1) == yb).sum().item())
                    vtok += yb.numel()

            ce = vloss / vtok
            bpc = ce / math.log(2.0)
            lat_ms = measure_latency_ms(model, ds["x_va"][:64].to(device), device)
            per_model_runs[mname].append({
                "val_loss": ce,
                "bpc": bpc,
                "char_acc": vcorrect / vtok,
                "latency_ms": lat_ms,
                "params": count_parameters(model),
                "arch": model.export_architecture(),
            })
            ops = [l["op_winner"] for l in per_model_runs[mname][-1]["arch"]["layers"]]
            print(f"  [CodeLM s={seed} {mname}] bpc={bpc:.3f} | acc={vcorrect/vtok*100:.1f}% | lat={lat_ms:.2f}ms | ops={ops}")

    summary = {}
    for mname, runs in per_model_runs.items():
        summary[mname] = {
            "bpc": summarize_seeds([r["bpc"] for r in runs]),
            "char_acc": summarize_seeds([r["char_acc"] for r in runs]),
            "latency_ms": summarize_seeds([r["latency_ms"] for r in runs]),
            "params": runs[0]["params"],
            "last_arch": runs[-1]["arch"],
        }
    return {"corpus_chars": ds["corpus_chars"], "vocab_size": vocab, "models": summary}


# ==============================================================================
# BENCHMARK 3: HYBRID MQAR SEQUENCE (LAW 4 ANTI-HIJACKING + L=64..2048 SCALING)
# ==============================================================================


def run_benchmark_3_sequence(device: torch.device, seeds: List[int] = [42, 101, 202]) -> Dict[str, Any]:
    print("\n=== Benchmark 3: Hybrid Sequence MQAR (Multi-Seed + Law 3/4 + Scaling) ===")
    x_tr, y_tr, yt_tr = generate_sequence_hybrid(10000, seed=33, seq_len=48)
    x_va, y_va, yt_va = generate_sequence_hybrid(1000, seed=44, seq_len=48)
    tr_loader = DataLoader(TensorDataset(x_tr, y_tr, yt_tr), batch_size=64, shuffle=True, drop_last=True)
    va_loader = DataLoader(TensorDataset(x_va, y_va, yt_va), batch_size=128, shuffle=False)

    model_names = [
        "StandardTransformer",
        "PureConv1D",
        "PureSSM",
        "PureTTT",
        "NaivePruned_NoLaw4",
        "MetaPhase_Law34",
    ]
    per_model_runs: Dict[str, List[Dict[str, Any]]] = {m: [] for m in model_names}
    last_trained: Dict[str, nn.Module] = {}
    steps = 750
    stage1 = 450

    for seed in seeds:
        for mname in model_names:
            set_seed(seed)
            evolving = mname in ("NaivePruned_NoLaw4", "MetaPhase_Law34")
            use_law4 = mname == "MetaPhase_Law34"
            fixed_op = {
                "StandardTransformer": "global_attn",
                "PureConv1D": "local_kernel",
                "PureSSM": "ssm_linear",
                "PureTTT": "fast_weight_ttt",
                "NaivePruned_NoLaw4": None,
                "MetaPhase_Law34": None,
            }[mname]

            model = MetaPhaseNet(
                vocab_size=64, out_dim=64, d_model=96, n_heads=4, n_layers=3, d_ff=256,
                max_len=2048, causal=True, n_bins=0, chunk_size=16, fixed_op=fixed_op,
                compile_fixed_submodules=(not evolving)
            ).to(device)
            opt = build_optimizer(model, base_lr=3e-3, arch_lr=2.5e-2)
            tr_iter = iter(tr_loader)
            curve = []

            for s in range(steps):
                if evolving and s == stage1:
                    model.compile_full()
                    opt = build_optimizer(model, base_lr=2e-3, arch_lr=1e-2)
                try:
                    xb, yb, ytb = next(tr_iter)
                except StopIteration:
                    tr_iter = iter(tr_loader)
                    xb, yb, ytb = next(tr_iter)
                xb, yb, ytb = xb.to(device), yb.to(device), ytb.to(device)
                t_mask = yb.masked_fill(ytb == 0, -100)

                model.train()
                opt.zero_grad()
                logits = model(xb)
                if evolving and s < stage1 and use_law4:
                    ce = focal_anti_hijack_ce(logits, t_mask, gamma=2.0, ignore_index=-100)
                    tau, lam = adiabatic_schedule(s, stage1, target_lambda=0.14, warmup_frac=0.45)
                    model.set_temperature(tau)
                    loss = ce + (lam * model.expected_metabolic_cost(48) if lam > 0 else 0.0)
                elif evolving and s < stage1:
                    ce = F.cross_entropy(logits.view(-1, 64), t_mask.view(-1), ignore_index=-100)
                    tau = 2.0 - 1.75 * (s / max(stage1 - 1, 1))
                    model.set_temperature(tau)
                    lam = 0.0 if s < 30 else 0.45 * ((s - 30) / max(stage1 - 30, 1))
                    loss = ce + lam * model.expected_metabolic_cost(48)
                else:
                    loss = F.cross_entropy(logits.view(-1, 64), t_mask.view(-1), ignore_index=-100)

                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                if (s + 1) % 150 == 0 or s == steps - 1:
                    model.eval()
                    lc = lt = mc = mt = 0
                    with torch.no_grad():
                        for vx, vy, vyt in va_loader:
                            vx, vy, vyt = vx.to(device), vy.to(device), vyt.to(device)
                            preds = model(vx).argmax(dim=-1)
                            lc += int(((preds == vy) & (vyt == 1)).sum().item())
                            lt += int((vyt == 1).sum().item())
                            mc += int(((preds == vy) & (vyt == 2)).sum().item())
                            mt += int((vyt == 2).sum().item())
                    curve.append({"step": s + 1, "local_acc": lc / lt, "mqar_acc": mc / mt})

            lat_48 = measure_latency_ms(model, x_va[:128].to(device), device)
            last = curve[-1]
            per_model_runs[mname].append({
                "local_acc": last["local_acc"],
                "mqar_acc": last["mqar_acc"],
                "latency_ms": lat_48,
                "params": count_parameters(model),
                "curve": curve,
                "arch": model.export_architecture(),
            })
            if seed == seeds[-1]:
                last_trained[mname] = model
            ops = [l["op_winner"] for l in per_model_runs[mname][-1]["arch"]["layers"]]
            print(f"  [Seq s={seed} {mname}] local={last['local_acc']*100:.1f}% | mqar={last['mqar_acc']*100:.1f}% | lat={lat_48:.2f}ms | ops={ops}")

    # Scaling L=64..2048 on last seed's models
    print("  [Seq Scaling L=64..2048]")
    scaling: Dict[str, Dict[str, float]] = {m: {} for m in last_trained}
    for L in [64, 128, 256, 512, 1024, 2048]:
        sx = torch.randint(1, 64, (8, L), device=device)
        for mname, mod in last_trained.items():
            scaling[mname][str(L)] = measure_latency_ms(mod, sx, device, warmup=3, iters=10)
        print(f"    L={L}: " + " | ".join(f"{m}={scaling[m][str(L)]:.2f}ms" for m in last_trained))

    summary = {}
    for mname, runs in per_model_runs.items():
        # Mean curve across seeds
        n_pts = len(runs[0]["curve"])
        mean_curve = []
        for idx in range(n_pts):
            mean_curve.append({
                "step": runs[0]["curve"][idx]["step"],
                "local_acc": summarize_seeds([r["curve"][idx]["local_acc"] for r in runs]),
                "mqar_acc": summarize_seeds([r["curve"][idx]["mqar_acc"] for r in runs]),
            })
        summary[mname] = {
            "local_acc": summarize_seeds([r["local_acc"] for r in runs]),
            "mqar_acc": summarize_seeds([r["mqar_acc"] for r in runs]),
            "latency_ms": summarize_seeds([r["latency_ms"] for r in runs]),
            "params": runs[0]["params"],
            "curve": mean_curve,
            "last_arch": runs[-1]["arch"],
        }

    p_law4_vs_naive = paired_ttest(
        [r["mqar_acc"] for r in per_model_runs["MetaPhase_Law34"]],
        [r["mqar_acc"] for r in per_model_runs["NaivePruned_NoLaw4"]],
    )
    return {"models": summary, "scaling": scaling, "ttest_law4_vs_naive_mqar": p_law4_vs_naive}


# ==============================================================================
# BENCHMARK 4: PHYSICS PDE (1D NONLINEAR VISCOUS BURGERS' EQUATION)
# ==============================================================================


def run_benchmark_4_pde(device: torch.device, seeds: List[int] = [42, 101, 202]) -> Dict[str, Any]:
    print("\n=== Benchmark 4: 1D Nonlinear Burgers' PDE Forecasting (Multi-Seed) ===")
    traj_tr = generate_burgers_pde_dataset(2400, seed=111, nx=32, n_steps=6)
    traj_va = generate_burgers_pde_dataset(400, seed=222, nx=32, n_steps=6)
    # 1-step training pairs (u_t -> u_{t+1})
    x_tr = traj_tr[:, :-1].reshape(-1, 32, 1)
    y_tr = traj_tr[:, 1:].reshape(-1, 32, 1)
    tr_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True, drop_last=True)

    model_names = ["FixedConv1D", "MLPMixer", "PureSSM", "StandardTransformer", "MetaPhase"]
    per_model_runs: Dict[str, List[Dict[str, Any]]] = {m: [] for m in model_names}
    last_preds: Dict[str, Any] = {}
    steps = 400
    stage1 = 240

    for seed in seeds:
        for mname in model_names:
            set_seed(seed)
            evolving = mname == "MetaPhase"
            if mname == "MLPMixer":
                model = MLPMixer(in_dim=1, out_dim=1, n_tokens=32, d_model=64, n_layers=3, d_ff=192, pooling="none", residual_out=True)
            else:
                fixed_op = {
                    "FixedConv1D": "local_kernel",
                    "PureSSM": "ssm_linear",
                    "StandardTransformer": "global_attn",
                    "MetaPhase": None,
                }[mname]
                model = MetaPhaseNet(
                    in_dim=1, out_dim=1, d_model=64, n_heads=4, n_layers=3, d_ff=192,
                    max_len=64, causal=False, n_bins=0, circular_1d=True, residual_out=True,
                    fixed_op=fixed_op, compile_fixed_submodules=(not evolving)
                )
            model = model.to(device)
            opt = build_optimizer(model, base_lr=3e-3, arch_lr=2.5e-2)
            tr_iter = iter(tr_loader)

            for s in range(steps):
                if evolving and s == stage1:
                    model.compile_full()
                    opt = build_optimizer(model, base_lr=2e-3, arch_lr=1e-2)
                try:
                    xb, yb = next(tr_iter)
                except StopIteration:
                    tr_iter = iter(tr_loader)
                    xb, yb = next(tr_iter)
                xb, yb = xb.to(device), yb.to(device)

                model.train()
                opt.zero_grad()
                pred = model(xb)
                loss = F.mse_loss(pred, yb)
                if evolving and s < stage1:
                    tau, lam = adiabatic_schedule(s, stage1, target_lambda=0.03, warmup_frac=0.35)
                    model.set_temperature(tau)
                    if lam > 0:
                        loss = loss + lam * model.expected_metabolic_cost(32)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            # Evaluate 1-step MSE and 5-step autoregressive rollout MSE
            model.eval()
            with torch.no_grad():
                va_t = traj_va.to(device)
                u0 = va_t[:, 0]
                rollout = [u0]
                curr = u0
                for _ in range(5):
                    curr = model(curr)
                    rollout.append(curr)
                roll_t = torch.stack(rollout[1:], dim=1)  # [N, 5, 32, 1]
                mse_1step = float(F.mse_loss(roll_t[:, 0], va_t[:, 1]).item())
                mse_5step = float(F.mse_loss(roll_t, va_t[:, 1:]).item())

            lat_ms = measure_latency_ms(model, traj_va[:128, 0].to(device), device)
            entry: Dict[str, Any] = {
                "mse_1step": mse_1step,
                "mse_5step": mse_5step,
                "latency_ms": lat_ms,
                "params": count_parameters(model),
            }
            if hasattr(model, "export_architecture"):
                entry["arch"] = model.export_architecture()
            per_model_runs[mname].append(entry)
            if seed == seeds[-1]:
                last_preds[mname] = roll_t[0, :, :, 0].detach().cpu().tolist()
            print(f"  [PDE s={seed} {mname}] 1-step={mse_1step:.5f} | 5-step={mse_5step:.5f} | lat={lat_ms:.2f}ms")

    summary = {}
    for mname, runs in per_model_runs.items():
        summary[mname] = {
            "mse_1step": summarize_seeds([r["mse_1step"] for r in runs]),
            "mse_5step": summarize_seeds([r["mse_5step"] for r in runs]),
            "latency_ms": summarize_seeds([r["latency_ms"] for r in runs]),
            "params": runs[0]["params"],
            "last_arch": runs[-1].get("arch"),
        }
    return {
        "models": summary,
        "sample_true_traj": traj_va[0, 1:, :, 0].tolist(),
        "sample_pred_trajs": last_preds,
    }


# ==============================================================================
# BENCHMARK 5: NETWORKX SCALE-FREE & SMALL-WORLD GRAPHS
# ==============================================================================


def run_benchmark_5_graph(device: torch.device, seeds: List[int] = [42, 101, 202]) -> Dict[str, Any]:
    print("\n=== Benchmark 5: NetworkX BA+WS Graphs (Multi-Seed) ===")
    x_tr, y_tr, b_tr, m_tr = generate_networkx_graph_dataset(4000, seed=55, n_nodes=24)
    x_va, y_va, b_va, m_va = generate_networkx_graph_dataset(600, seed=66, n_nodes=24)
    tr_loader = DataLoader(TensorDataset(x_tr, y_tr, b_tr, m_tr), batch_size=64, shuffle=True, drop_last=True)
    va_loader = DataLoader(TensorDataset(x_va, y_va, b_va, m_va), batch_size=128, shuffle=False)

    model_names = ["FixedGCN", "MLPMixer", "FixedGraphTransformer", "PureSSM", "MetaPhase"]
    per_model_runs: Dict[str, List[Dict[str, Any]]] = {m: [] for m in model_names}
    steps = 450
    stage1 = 270

    for seed in seeds:
        for mname in model_names:
            set_seed(seed)
            evolving = mname == "MetaPhase"
            if mname == "MLPMixer":
                model = MLPMixer(in_dim=6, out_dim=4, n_tokens=24, d_model=64, n_layers=3, d_ff=192, pooling="none")
            else:
                fixed_op = {
                    "FixedGCN": "local_kernel",
                    "FixedGraphTransformer": "global_attn",
                    "PureSSM": "ssm_linear",
                    "MetaPhase": None,
                }[mname]
                model = MetaPhaseNet(
                    in_dim=6, out_dim=4, d_model=64, n_heads=4, n_layers=3, d_ff=192,
                    max_len=32, causal=False, n_bins=4, pooling="none", fixed_op=fixed_op,
                    compile_fixed_submodules=(not evolving)
                )
            model = model.to(device)
            opt = build_optimizer(model, base_lr=3e-3, arch_lr=3e-2)
            tr_iter = iter(tr_loader)

            for s in range(steps):
                if evolving and s == stage1:
                    model.compile_full()
                    opt = build_optimizer(model, base_lr=2e-3, arch_lr=1e-2)
                try:
                    xb, yb, bb, mb = next(tr_iter)
                except StopIteration:
                    tr_iter = iter(tr_loader)
                    xb, yb, bb, mb = next(tr_iter)
                xb, yb, bb, mb = xb.to(device), yb.to(device), bb.to(device), mb.to(device)

                model.train()
                opt.zero_grad()
                logits = model(xb, rel_bins=bb, local_mask=mb)
                loss = F.cross_entropy(logits.view(-1, 4), yb.view(-1))
                if evolving and s < stage1:
                    tau, lam = adiabatic_schedule(s, stage1, target_lambda=0.15, warmup_frac=0.4)
                    model.set_temperature(tau)
                    if lam > 0:
                        loss = loss + lam * model.expected_metabolic_cost(24)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            model.eval()
            correct = total = 0
            with torch.no_grad():
                for xb, yb, bb, mb in va_loader:
                    xb, yb, bb, mb = xb.to(device), yb.to(device), bb.to(device), mb.to(device)
                    logits = model(xb, rel_bins=bb, local_mask=mb)
                    correct += int((logits.argmax(dim=-1) == yb).sum().item())
                    total += yb.numel()

            lat_ms = measure_latency_ms(
                model, x_va[:128].to(device), device, rel_bins=b_va[:128].to(device), local_mask=m_va[:128].to(device)
            )
            entry: Dict[str, Any] = {
                "val_acc": correct / total,
                "latency_ms": lat_ms,
                "params": count_parameters(model),
            }
            if hasattr(model, "export_architecture"):
                entry["arch"] = model.export_architecture()
            per_model_runs[mname].append(entry)
            ops = [l["op_winner"] for l in entry.get("arch", {}).get("layers", [])]
            print(f"  [Graph s={seed} {mname}] acc={correct/total*100:.1f}% | lat={lat_ms:.2f}ms | ops={ops}")

    summary = {}
    for mname, runs in per_model_runs.items():
        summary[mname] = {
            "val_acc": summarize_seeds([r["val_acc"] for r in runs]),
            "latency_ms": summarize_seeds([r["latency_ms"] for r in runs]),
            "params": runs[0]["params"],
            "last_arch": runs[-1].get("arch"),
        }
    return {"models": summary}


# ==============================================================================
# BENCHMARK 6: NON-STATIONARY RL (CONTEXTUAL REVERSALS + GYMNASIUM CARTPOLE FLIP)
# ==============================================================================


def rollout_contextual_rl(
    agent: nn.Module,
    batch_size: int,
    device: torch.device,
    train: bool = True,
    ent_coef: float = 0.02,
    seed: Optional[int] = None,
) -> Tuple[Optional[torch.Tensor], List[float], List[float]]:
    """72-step episodes over 4 contexts -> 4 actions with reversals at t=24 and t=48."""
    gen = torch.Generator(device="cpu").manual_seed(seed) if seed is not None else None
    base = torch.randint(0, 4, (batch_size, 4), generator=gen)
    s1 = torch.randint(1, 4, (batch_size, 4), generator=gen)
    s2 = torch.randint(1, 4, (batch_size, 4), generator=gen)
    maps = torch.stack([base, (base + s1) % 4, (base + s1 + s2) % 4], dim=1).to(device)
    ctx_seq = torch.randint(0, 4, (batch_size, 72), generator=gen).to(device)

    state = agent.init_state(batch_size, device)
    prev_phi = prev_oh = prev_rew = prev_prob = None
    log_probs, vals, rewards, ents = [], [], [], []
    step_rew, w_norms = [], []

    for t in range(72):
        regime = 0 if t < 24 else (1 if t < 48 else 2)
        ctx = ctx_seq[:, t]
        obs = F.one_hot(ctx, 4).float()
        logits, val, state, phi = agent.step_forward(obs, state, prev_phi, prev_oh, prev_rew, prev_prob)
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        act = dist.sample() if train else logits.argmax(dim=-1)
        target = maps[:, regime, :].gather(1, ctx.unsqueeze(1)).squeeze(1)
        rew = (act == target).float()

        step_rew.append(float(rew.mean().item()))
        if isinstance(state, tuple):
            w_norms.append(float(state[0].norm(dim=-1).mean().item()))
        elif state.ndim == 3:
            w_norms.append(float(state.norm(dim=(-2, -1)).mean().item()))
        else:
            w_norms.append(float(state.norm(dim=-1).mean().item()))

        if train:
            log_probs.append(dist.log_prob(act))
            vals.append(val)
            rewards.append(rew)
            ents.append(dist.entropy())

        prev_phi = phi
        prev_oh = F.one_hot(act, 4).float()
        prev_rew = rew.unsqueeze(-1)
        prev_prob = probs.gather(1, act.unsqueeze(1)).detach()

    if not train:
        return None, step_rew, w_norms

    returns = []
    R = torch.zeros(batch_size, device=device)
    for r in reversed(rewards):
        R = r + 0.90 * R
        returns.insert(0, R)
    ret_t = torch.stack(returns, dim=0)
    val_t = torch.stack(vals, dim=0)
    adv = ret_t - val_t.detach()
    adv = (adv - adv.mean()) / (adv.std() + 1e-6)
    loss = -(torch.stack(log_probs, dim=0) * adv).mean() + 0.5 * F.mse_loss(val_t, ret_t) - ent_coef * torch.stack(ents, dim=0).mean()
    return loss, step_rew, w_norms


def rollout_cartpole_flip(
    agent: nn.Module,
    n_envs: int,
    max_steps: int,
    train: bool = True,
    seed: int = 42,
) -> Tuple[Optional[torch.Tensor], float, float]:
    """Real Gymnasium CartPole-v1 where actuator polarity flips (a -> 1-a) in second half / random episodes."""
    envs = gym.vector.SyncVectorEnv([lambda: gym.make("CartPole-v1") for _ in range(n_envs)])
    obs_np, _ = envs.reset(seed=seed)
    # Random per-env initial polarity (+1 or -1) that ALSO flips at t=max_steps//2!
    rng = np.random.default_rng(seed)
    init_flip = rng.integers(0, 2, size=n_envs)
    alive = np.ones(n_envs, dtype=bool)
    ep_lengths = np.zeros(n_envs, dtype=np.float32)

    state = agent.init_state(n_envs, torch.device("cpu"))
    prev_obs = obs_np.copy()
    prev_phi = prev_oh = prev_rew = prev_prob = None
    log_probs, vals, rewards, ents, masks = [], [], [], [], []

    for t in range(max_steps):
        # Obs = normalized CartPole state (4) + delta state (4) -> lets agent infer physical polarity online!
        norm_obs = obs_np / np.array([2.4, 3.0, 0.21, 3.0], dtype=np.float32)
        delta_obs = (obs_np - prev_obs) / np.array([0.2, 1.0, 0.05, 1.0], dtype=np.float32)
        obs_t = torch.from_numpy(np.concatenate([norm_obs, delta_obs], axis=-1).astype(np.float32))

        logits, val, state, phi = agent.step_forward(obs_t, state, prev_phi, prev_oh, prev_rew, prev_prob)
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        act = dist.sample() if train else logits.argmax(dim=-1)
        act_np = act.numpy()

        # Apply polarity flip: regime 0 uses init_flip, regime 1 (t >= max_steps//2) inverts it!
        flip_now = init_flip if t < (max_steps // 2) else (1 - init_flip)
        env_act = np.where(flip_now == 1, 1 - act_np, act_np)

        next_obs, rew_np, term, trunc, _ = envs.step(env_act)
        done = term | trunc
        # Dense angle+alive reward so online plasticity gets crisp feedback every step
        angle_bonus = 1.0 - np.clip(np.abs(next_obs[:, 2]) / 0.21, 0.0, 1.0)
        shaped_rew = np.where(alive, rew_np * (0.5 + 0.5 * angle_bonus), 0.0).astype(np.float32)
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

        if not alive.any():
            break

    envs.close()
    mean_len = float(ep_lengths.mean())
    survival_rate = float((ep_lengths >= max_steps * 0.8).mean())
    if not train:
        return None, mean_len, survival_rate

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
    return pg + 0.5 * vf - 0.02 * ent, mean_len, survival_rate


def run_benchmark_6_rl(seeds: List[int] = [42, 101, 202]) -> Dict[str, Any]:
    print("\n=== Benchmark 6: Non-Stationary RL (Contextual + Real Gymnasium CartPole) ===")
    dev = torch.device("cpu")

    # RL-A: 4-Context Reversals (Multi-seed)
    rl_a_names = ["StaticPolicyRL", "RecurrentRL_GRU", "RecurrentRL_LSTM", "MetaPhaseRL"]
    rl_a_runs: Dict[str, List[Dict[str, Any]]] = {m: [] for m in rl_a_names}

    for seed in seeds:
        for mname in rl_a_names:
            set_seed(seed)
            cls = {
                "StaticPolicyRL": StaticPolicyRL,
                "RecurrentRL_GRU": RecurrentRL_GRU,
                "RecurrentRL_LSTM": RecurrentRL_LSTM,
                "MetaPhaseRL": MetaPhaseRLAgent,
            }[mname]
            agent = cls(4, 4, 48).to(dev)
            opt = torch.optim.AdamW(agent.parameters(), lr=4e-3)
            agent.train()
            for ep in range(600):
                opt.zero_grad()
                ent = 0.03 * (1.0 - 0.8 * (ep / 600.0))
                loss, _, _ = rollout_contextual_rl(agent, batch_size=128, device=dev, train=True, ent_coef=ent)
                assert loss is not None
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
                opt.step()

            if mname == "MetaPhaseRL":
                agent.compile_full()

            agent.eval()
            with torch.no_grad():
                _, step_rew, w_norms = rollout_contextual_rl(agent, batch_size=512, device=dev, train=False, seed=999 + seed)

            settled = float(np.mean(step_rew[36:48] + step_rew[60:72]))
            rl_a_runs[mname].append({
                "mean_reward": float(np.mean(step_rew)),
                "post_shift_settled": settled,
                "step_rewards": step_rew,
                "state_norms": w_norms,
                "params": count_parameters(agent),
            })
            print(f"  [RL-A s={seed} {mname}] mean={np.mean(step_rew)*100:.1f}% | settled_post_shift={settled*100:.1f}%")

    rl_a_summary = {}
    for mname, runs in rl_a_runs.items():
        rl_a_summary[mname] = {
            "mean_reward": summarize_seeds([r["mean_reward"] for r in runs]),
            "post_shift_settled": summarize_seeds([r["post_shift_settled"] for r in runs]),
            "mean_step_rewards": np.mean([r["step_rewards"] for r in runs], axis=0).tolist(),
            "std_step_rewards": np.std([r["step_rewards"] for r in runs], axis=0).tolist(),
            "mean_state_norms": np.mean([r["state_norms"] for r in runs], axis=0).tolist(),
            "params": runs[0]["params"],
        }

    # RL-B: Real Gymnasium CartPole-v1 with Polarity Inversion (2 seeds)
    rl_b_names = ["StaticPolicyRL", "RecurrentRL_GRU", "MetaPhaseRL"]
    rl_b_runs: Dict[str, List[Dict[str, Any]]] = {m: [] for m in rl_b_names}
    for seed in seeds[:2]:
        for mname in rl_b_names:
            set_seed(seed)
            cls = {"StaticPolicyRL": StaticPolicyRL, "RecurrentRL_GRU": RecurrentRL_GRU, "MetaPhaseRL": MetaPhaseRLAgent}[mname]
            agent = cls(8, 2, 48).to(dev)
            opt = torch.optim.AdamW(agent.parameters(), lr=4e-3)
            agent.train()
            for ep in range(220):
                opt.zero_grad()
                loss, _, _ = rollout_cartpole_flip(agent, n_envs=16, max_steps=80, train=True, seed=seed * 1000 + ep)
                assert loss is not None
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
                opt.step()

            if mname == "MetaPhaseRL":
                agent.compile_full()

            agent.eval()
            with torch.no_grad():
                _, mean_len, surv = rollout_cartpole_flip(agent, n_envs=64, max_steps=80, train=False, seed=8888 + seed)
            rl_b_runs[mname].append({"mean_ep_len": mean_len, "survival_rate": surv})
            print(f"  [RL-B CartPole-Flip s={seed} {mname}] mean_len={mean_len:.1f}/80 | survival={surv*100:.1f}%")

    rl_b_summary = {
        mname: {
            "mean_ep_len": summarize_seeds([r["mean_ep_len"] for r in runs]),
            "survival_rate": summarize_seeds([r["survival_rate"] for r in runs]),
        }
        for mname, runs in rl_b_runs.items()
    }
    return {"contextual_reversals": rl_a_summary, "cartpole_polarity_flip": rl_b_summary}


# ==============================================================================
# BENCHMARK 7: MULTI-SEED 2D PHASE DIAGRAM + QUANTITATIVE THEOREM 2 PROOF
# ==============================================================================


def run_phase_point(
    x_tr: torch.Tensor, y_tr: torch.Tensor, yt_tr: torch.Tensor,
    x_va: torch.Tensor, y_va: torch.Tensor, yt_va: torch.Tensor,
    rho: float, lam: float, device: torch.device, seed: int,
    fixed_op: Optional[str] = None, steps: int = 240,
) -> Dict[str, Any]:
    set_seed(seed)
    model = MetaPhaseNet(
        vocab_size=64, out_dim=64, d_model=64, n_heads=4, n_layers=2, d_ff=128,
        max_len=64, causal=True, n_bins=0, chunk_size=16, fixed_op=fixed_op,
        compile_fixed_submodules=True
    ).to(device)

    opt = build_optimizer(model, base_lr=4e-3, arch_lr=4e-2)
    n_tr = x_tr.shape[0]
    bs = 128

    for s in range(steps):
        idx = torch.randint(0, n_tr, (bs,))
        xb, yb, ytb = x_tr[idx].to(device), y_tr[idx].to(device), yt_tr[idx].to(device)
        model.train()
        opt.zero_grad()
        fl = model(xb).view(-1, 64)
        fy = yb.view(-1)
        ft = ytb.view(-1)
        task_l = (1.0 - rho) * F.cross_entropy(fl[ft == 1], fy[ft == 1]) + rho * F.cross_entropy(fl[ft == 2], fy[ft == 2])
        if fixed_op is None:
            tau, lam_eff = adiabatic_schedule(s, steps, target_lambda=lam, warmup_frac=0.35)
            model.set_temperature(tau)
            loss = task_l + (lam_eff * model.expected_metabolic_cost(48) if lam_eff > 0 else 0.0)
        else:
            loss = task_l
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    with torch.no_grad():
        vl = model(x_va.to(device)).view(-1, 64)
        vy = y_va.to(device).view(-1)
        vt = yt_va.to(device).view(-1)
        l_loc = float(F.cross_entropy(vl[vt == 1], vy[vt == 1]).item())
        l_mq = float(F.cross_entropy(vl[vt == 2], vy[vt == 2]).item())
        task_loss = (1.0 - rho) * l_loc + rho * l_mq

    if fixed_op is not None:
        return {"task_loss": task_loss}

    arch = model.export_architecture()
    # Focus on functional phase distribution across the 4 functional operators
    probs_layer1 = arch["layers"][-1]["op_probs"][:4]
    probs_layer0 = arch["layers"][0]["op_probs"][:4]
    probs_mean4 = (0.5 * (np.array(probs_layer0) + np.array(probs_layer1))).tolist()
    op4 = ["local_kernel", "ssm_linear", "fast_weight_ttt", "global_attn"]
    dom_phase = op4[int(np.argmax(probs_layer1))] if arch["layers"][-1]["op_winner"] != "identity" else op4[int(np.argmax(probs_layer0))]
    return {"task_loss": task_loss, "dom_phase": dom_phase, "probs4": probs_mean4}


def run_benchmark_7_phase_diagram(device: torch.device, seeds: List[int] = [42, 101]) -> Dict[str, Any]:
    print("\n=== Benchmark 7: Multi-Seed 2D Phase Diagram & Theorem 2 Proof ===")
    x_tr, y_tr, yt_tr = generate_sequence_hybrid(6000, seed=77, seq_len=48)
    x_va, y_va, yt_va = generate_sequence_hybrid(512, seed=88, seq_len=48)

    rhos = [0.0, 0.25, 0.50, 0.75, 1.0]
    lambdas = [0.0, 0.15, 0.40, 0.80, 1.40, 2.20]
    ops4 = ["local_kernel", "ssm_linear", "fast_weight_ttt", "global_attn"]
    costs4 = {"local_kernel": 0.12, "ssm_linear": 0.22, "fast_weight_ttt": 0.35, "global_attn": 0.85}

    pure_losses: Dict[str, Dict[str, float]] = {op: {} for op in ops4}
    for rho in rhos:
        for op in ops4:
            vals = [run_phase_point(x_tr, y_tr, yt_tr, x_va, y_va, yt_va, rho, 0.0, device, s, fixed_op=op, steps=220)["task_loss"] for s in seeds]
            pure_losses[op][str(rho)] = float(np.mean(vals))
        print(f"  [Calib rho={rho:.2f}] " + " | ".join(f"{op}={pure_losses[op][str(rho)]:.3f}" for op in ops4))

    theory_grid: List[List[str]] = []
    emp_grid: List[List[str]] = []
    free_energies_flat: List[float] = []
    emp_probs_flat: List[float] = []
    matches = 0
    total = 0

    for rho in rhos:
        t_row, e_row = [], []
        for lam in lambdas:
            fe = {op: pure_losses[op][str(rho)] + lam * costs4[op] for op in ops4}
            pred_phase = min(ops4, key=lambda o: fe[o])
            t_row.append(pred_phase)

            runs = [run_phase_point(x_tr, y_tr, yt_tr, x_va, y_va, yt_va, rho, lam, device, s, fixed_op=None, steps=240) for s in seeds]
            mean_probs4 = np.mean([r["probs4"] for r in runs], axis=0)
            emp_phase = ops4[int(np.argmax(mean_probs4))]
            e_row.append(emp_phase)

            for idx_op, op in enumerate(ops4):
                free_energies_flat.append(-fe[op])  # higher (-F) predicts higher probability
                emp_probs_flat.append(float(mean_probs4[idx_op]))

            total += 1
            if emp_phase == pred_phase:
                matches += 1
        theory_grid.append(t_row)
        emp_grid.append(e_row)
        print(f"  [Phase rho={rho:.2f}] Theory={t_row} | Emp={e_row}")

    spearman_res = stats.spearmanr(free_energies_flat, emp_probs_flat)
    agreement = matches / total
    print(f"  [Theorem 2 Proof] Discrete Agreement = {matches}/{total} ({agreement*100:.1f}%) | Spearman r = {spearman_res.statistic:.3f} (p={spearman_res.pvalue:.2e})")

    return {
        "rhos": rhos,
        "lambdas": lambdas,
        "ops4": ops4,
        "costs4": costs4,
        "pure_losses": pure_losses,
        "theory_grid": theory_grid,
        "empirical_grid": emp_grid,
        "theory_agreement": agreement,
        "spearman_r": float(spearman_res.statistic),
        "spearman_p": float(spearman_res.pvalue),
        "neg_free_energies_flat": free_energies_flat,
        "emp_probs_flat": emp_probs_flat,
    }


def main() -> None:
    os.makedirs("results_metaphase", exist_ok=True)
    out_path = os.path.join("results_metaphase", "suite_results.json")
    device = get_device()
    print(f"Running MetaPhase 7-Benchmark Multi-Seed Suite on device: {device}")
    t_start = time.perf_counter()

    suite: Dict[str, Any] = {"device": str(device)}

    suite["benchmark_1_vision"] = run_benchmark_1_vision(device)
    save_json(suite, out_path)

    suite["benchmark_2_code_lm"] = run_benchmark_2_code_lm(device)
    save_json(suite, out_path)

    suite["benchmark_3_sequence"] = run_benchmark_3_sequence(device)
    save_json(suite, out_path)

    suite["benchmark_4_pde"] = run_benchmark_4_pde(device)
    save_json(suite, out_path)

    suite["benchmark_5_graph"] = run_benchmark_5_graph(device)
    save_json(suite, out_path)

    suite["benchmark_6_rl"] = run_benchmark_6_rl()
    save_json(suite, out_path)

    suite["benchmark_7_phase_diagram"] = run_benchmark_7_phase_diagram(device)
    suite["total_wall_time_s"] = time.perf_counter() - t_start
    save_json(suite, out_path)
    print(f"\nMetaPhase full suite completed in {suite['total_wall_time_s']:.1f}s! Saved to {out_path}")


if __name__ == "__main__":
    main()
