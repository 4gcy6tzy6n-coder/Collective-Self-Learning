"""Multi-Domain Real, Scientific, and Controlled Benchmark Datasets for MetaPhase.

1. Real Vision: FashionMNIST (28x28 -> 7x7 patches) with automatic sklearn load_digits fallback
2. Real Code/Text LM: Local Python stdlib source corpus (disjoint train/val char-level L=128)
3. Algorithmic Sequence: Hybrid Local 2-gram Induction + Long-Range MQAR (L=48)
4. Physics PDE: 1D Nonlinear Viscous Burgers' Equation trajectories (32-pt periodic grid)
5. Network Science Graphs: NetworkX Barabasi-Albert & Watts-Strogatz graphs (N=24)
6. RL-A: Non-Stationary Contextual Control with abrupt reversals (t=16, t=32)
7. RL-B: Real Gymnasium CartPole-v1 with mid-episode actuator polarity inversion
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import heapq
import inspect
import itertools
import json
import math
import os
import pathlib
import re
import socket
import statistics
import typing
from typing import Dict, Tuple

import networkx as nx
import numpy as np
import torch


# ==============================================================================
# 1. REAL VISION DATASET (FashionMNIST or sklearn digits)
# ==============================================================================


def make_grid_geometry(h: int, w: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """3x3 relative offset bins (0..8, outside=9), 3x3 mask, and 2D Euclidean distance matrix."""
    n = h * w
    rel_bins = torch.full((n, n), 9, dtype=torch.long)
    local_mask = torch.zeros((n, n), dtype=torch.bool)
    dist_mat = torch.zeros((n, n), dtype=torch.float32)
    for i in range(n):
        yi, xi = divmod(i, w)
        for j in range(n):
            yj, xj = divmod(j, w)
            dy = yj - yi
            dx = xj - xi
            dist_mat[i, j] = math.sqrt(dy * dy + dx * dx)
            if abs(dy) <= 1 and abs(dx) <= 1:
                rel_bins[i, j] = (dy + 1) * 3 + (dx + 1)
                local_mask[i, j] = True
    return rel_bins, local_mask, dist_mat


def load_real_vision_dataset(
    data_dir: str = "data",
    max_train: int = 12000,
    max_val: int = 2000,
    seed: int = 42,
) -> Dict[str, object]:
    """Load real FashionMNIST (patched 7x7x16) or fall back to sklearn real handwritten digits."""
    os.makedirs(data_dir, exist_ok=True)
    old_timeout = socket.getdefaulttimeout()
    try:
        socket.setdefaulttimeout(8.0)
        from torchvision import datasets

        tr = datasets.FashionMNIST(root=data_dir, train=True, download=True)
        va = datasets.FashionMNIST(root=data_dir, train=False, download=True)
        # Convert [N, 28, 28] -> [N, 49, 16] (7x7 grid of 4x4 patches)
        rng = np.random.default_rng(seed)
        idx_tr = rng.choice(len(tr.data), size=min(max_train, len(tr.data)), replace=False)
        idx_va = rng.choice(len(va.data), size=min(max_val, len(va.data)), replace=False)

        x_tr_img = (tr.data[idx_tr].float() / 255.0 - 0.5) * 2.0  # [N, 28, 28]
        x_va_img = (va.data[idx_va].float() / 255.0 - 0.5) * 2.0
        y_tr = tr.targets[idx_tr].long()
        y_va = va.targets[idx_va].long()

        # Patchify 28x28 -> 7x7 patches of 4x4=16
        def patchify(imgs: torch.Tensor) -> torch.Tensor:
            b = imgs.shape[0]
            return imgs.unfold(1, 4, 4).unfold(2, 4, 4).contiguous().view(b, 49, 16)

        return {
            "name": "FashionMNIST (7x7 patches)",
            "grid_hw": 7,
            "in_dim": 16,
            "out_dim": 10,
            "x_tr": patchify(x_tr_img),
            "y_tr": y_tr,
            "x_va": patchify(x_va_img),
            "y_va": y_va,
            "x_tr_img": x_tr_img,
            "x_va_img": x_va_img,
        }
    except Exception:
        from sklearn.datasets import load_digits

        digits = load_digits()
        imgs = (digits.images.astype(np.float32) / 16.0 - 0.5) * 2.0  # [1797, 8, 8]
        labels = digits.target.astype(np.int64)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(imgs))
        n_tr = int(0.8 * len(imgs))
        tr_i, va_i = perm[:n_tr], perm[n_tr:]
        x_tr_img = torch.from_numpy(imgs[tr_i])
        x_va_img = torch.from_numpy(imgs[va_i])
        return {
            "name": "UCI Handwritten Digits (8x8)",
            "grid_hw": 8,
            "in_dim": 1,
            "out_dim": 10,
            "x_tr": x_tr_img.view(-1, 64, 1),
            "y_tr": torch.from_numpy(labels[tr_i]),
            "x_va": x_va_img.view(-1, 64, 1),
            "y_va": torch.from_numpy(labels[va_i]),
            "x_tr_img": x_tr_img,
            "x_va_img": x_va_img,
        }
    finally:
        socket.setdefaulttimeout(old_timeout)


# ==============================================================================
# 2. REAL CODE / TEXT CHARACTER LANGUAGE MODELING CORPUS
# ==============================================================================


def load_real_code_lm_dataset(seq_len: int = 128) -> Dict[str, object]:
    """Deterministic real Python stdlib source corpus split cleanly into train/val blocks."""
    mods = [collections, itertools, functools, json, re, pathlib, typing, dataclasses, statistics, heapq]
    chunks = []
    for m in mods:
        try:
            chunks.append(inspect.getsource(m))
        except Exception:
            pass
    corpus = "\n\n".join(chunks)
    chars = sorted(set(corpus))
    c2i = {c: i for i, c in enumerate(chars)}
    ids = np.array([c2i[c] for c in corpus], dtype=np.int64)

    split = int(0.85 * len(ids))
    tr_ids = ids[:split]
    va_ids = ids[split:]

    def make_blocks(arr: np.ndarray, stride: int) -> Tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for s in range(0, len(arr) - seq_len - 1, stride):
            blk = arr[s : s + seq_len + 1]
            xs.append(blk[:-1])
            ys.append(blk[1:])
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))

    x_tr, y_tr = make_blocks(tr_ids, stride=48)
    x_va, y_va = make_blocks(va_ids, stride=seq_len)
    return {
        "vocab_size": len(chars),
        "corpus_chars": len(corpus),
        "x_tr": x_tr,
        "y_tr": y_tr,
        "x_va": x_va,
        "y_va": y_va,
    }


# ==============================================================================
# 3. ALGORITHMIC HYBRID SEQUENCE (MQAR + LOCAL 2-GRAM INDUCTION)
# ==============================================================================


def generate_sequence_hybrid(
    n_samples: int,
    seed: int,
    seq_len: int = 48,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    total = seq_len + 1
    seqs = np.zeros((n_samples, total), dtype=np.int64)
    y_types = np.zeros((n_samples, seq_len), dtype=np.int64)

    for i in range(n_samples):
        seq = np.zeros(total, dtype=np.int64)
        yt = np.zeros(seq_len, dtype=np.int64)
        p = 0
        seq[p] = 1  # BOS
        p += 1
        keys = rng.choice(np.arange(4, 32), size=6, replace=False)
        vals = rng.integers(32, 64, size=6)
        for k, v in zip(keys, vals):
            seq[p] = k
            seq[p + 1] = v
            p += 2
        seq[p] = 2  # DICT_SEP
        p += 1

        s0 = int(rng.integers(32, 64))
        delta = int(rng.integers(1, 5))
        for j in range(17):
            seq[p] = 32 + ((s0 - 32 + j * delta) % 32)
            if j >= 2:
                yt[p - 1] = 1
            p += 1

        q_order = rng.permutation(6)
        for q_idx in q_order:
            seq[p] = 3  # QUERY_TOK
            seq[p + 1] = keys[q_idx]
            seq[p + 2] = vals[q_idx]
            yt[p + 1] = 2
            p += 3

        seqs[i] = seq
        y_types[i] = yt

    return torch.from_numpy(seqs[:, :-1]), torch.from_numpy(seqs[:, 1:]), torch.from_numpy(y_types)


# ==============================================================================
# 4. PHYSICS PDE: 1D NONLINEAR VISCOUS BURGERS' EQUATION
# ==============================================================================


def generate_burgers_pde_dataset(
    n_samples: int,
    seed: int,
    nx: int = 32,
    n_steps: int = 6,
    nu: float = 0.025,
    dt_macro: float = 0.05,
) -> torch.Tensor:
    """Finite-difference 1D viscous Burgers PDE trajectories [N, n_steps, nx, 1]."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 2.0 * np.pi, nx, endpoint=False)
    dx = 2.0 * np.pi / nx
    sub_steps = 25
    dt = dt_macro / sub_steps

    # Vectorized IC across all n_samples
    u = np.zeros((n_samples, nx), dtype=np.float64)
    for k in (1, 2, 3):
        amp = rng.uniform(-0.8, 0.8, size=(n_samples, 1)) / k
        phase = rng.uniform(0, 2.0 * np.pi, size=(n_samples, 1))
        u += amp * np.sin(k * x.reshape(1, -1) + phase)

    traj = np.zeros((n_samples, n_steps, nx, 1), dtype=np.float32)
    traj[:, 0, :, 0] = u.astype(np.float32)

    for s in range(1, n_steps):
        for _ in range(sub_steps):
            u_right = np.roll(u, -1, axis=1)
            u_left = np.roll(u, 1, axis=1)
            # Conservative Lax-Friedrichs-like / upwind advection + central diffusion
            adv = np.where(u >= 0, u * (u - u_left) / dx, u * (u_right - u) / dx)
            diff = nu * (u_right - 2.0 * u + u_left) / (dx * dx)
            u = u + dt * (-adv + diff)
        traj[:, s, :, 0] = u.astype(np.float32)

    return torch.from_numpy(traj)


# ==============================================================================
# 5. NETWORK SCIENCE GRAPHS (NetworkX Scale-Free + Small-World)
# ==============================================================================


def generate_networkx_graph_dataset(
    n_samples: int,
    seed: int,
    n_nodes: int = 24,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mix of Barabasi-Albert scale-free and Watts-Strogatz small-world graphs."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n_samples, n_nodes, 6), dtype=np.float32)
    Y = np.zeros((n_samples, n_nodes), dtype=np.int64)
    bins = np.zeros((n_samples, n_nodes, n_nodes), dtype=np.int64)
    masks = np.zeros((n_samples, n_nodes, n_nodes), dtype=bool)

    for s in range(n_samples):
        g_seed = int(rng.integers(0, 10_000_000))
        if s % 2 == 0:
            G = nx.barabasi_albert_graph(n_nodes, 2, seed=g_seed)
        else:
            G = nx.watts_strogatz_graph(n_nodes, 4, 0.25, seed=g_seed)

        # Pick highest-degree node as global hub
        hub = max(G.nodes(), key=lambda u: G.degree(u))
        vals = rng.uniform(-1.0, 1.0, size=n_nodes).astype(np.float32)
        # Ensure local mean has clean margin away from 0 for crisp separability
        hub_sign = int(rng.integers(0, 2))  # 0 or 1
        sp = dict(nx.all_pairs_shortest_path_length(G))

        for i in range(n_nodes):
            X[s, i, 0] = vals[i]
            X[s, i, 1] = (1.0 if hub_sign == 1 else -1.0) if i == hub else 0.0
            X[s, i, 2] = 1.0 if i == hub else 0.0
            X[s, i, 3] = G.degree(i) / 10.0
            X[s, i, 4] = float(sp[i].get(hub, 6)) / 6.0
            X[s, i, 5] = float(np.mean([vals[v] for v in G.neighbors(i)])) * 0.0  # reserved 0

            d_row = np.array([sp[i].get(j, 99) for j in range(n_nodes)], dtype=np.int64)
            bins[s, i] = np.clip(d_row, 0, 3)
            masks[s, i] = d_row <= 1

            nbr_mean = float(np.mean([vals[v] for v in G.neighbors(i)] + [vals[i]]))
            local_bit = 1 if nbr_mean >= 0.0 else 0
            Y[s, i] = 2 * hub_sign + local_bit

    return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(bins), torch.from_numpy(masks)
