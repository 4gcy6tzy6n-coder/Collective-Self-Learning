"""MetaPhase 3.0 Environments: (nu, sigma) Regime Grid & 4-Stage Lifelong Arena."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch


class RegimeEnvironment:
    """Associative classification task parameterized by:
      - nu (non-stationarity rate): probability per step that the class-prototype mapping permutes/rotates
      - sigma (feedback sparsity): probability per step that only non-differentiable scalar reward is given
    """

    def __init__(
        self,
        in_dim: int = 16,
        n_classes: int = 6,
        batch_size: int = 32,
        nu: float = 0.0,
        sigma: float = 0.0,
        noise_std: float = 0.22,
        seed: int = 42,
    ) -> None:
        self.in_dim = in_dim
        self.n_classes = n_classes
        self.batch_size = batch_size
        self.nu = float(nu)
        self.sigma = float(sigma)
        self.noise_std = float(noise_std)
        self.rng = np.random.default_rng(seed)

        # Deep nonlinear compositional clusters: each class is a XOR-like bimodal pair (+p, -p)
        # so NO linear readout on raw x can separate classes; requires nonlinear W1 feature learning
        # (where Backprop excels) OR fast-weight readout adaptation once W1 features exist!
        raw = self.rng.standard_normal((n_classes, in_dim)).astype(np.float32)
        raw /= np.linalg.norm(raw, axis=1, keepdims=True) + 1e-8
        self.base_prototypes = raw * 2.4
        self.label_perm = np.arange(n_classes, dtype=np.int64)
        self.saved_stage1_perm = self.label_perm.copy()
        self.drift_count = 0

    def trigger_shift(self) -> None:
        """Abruptly permute class assignments (non-stationary concept drift)."""
        prev = self.label_perm.copy()
        while True:
            cand = self.rng.permutation(self.n_classes)
            if not np.array_equal(cand, prev):
                self.label_perm = cand
                break
        self.drift_count += 1

    def restore_stage1(self) -> None:
        self.label_perm = self.saved_stage1_perm.copy()

    def sample_step(self, step: int) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        """Return (x, y, is_sparse_reward) for one online step."""
        if step > 0 and self.nu > 0.0 and self.rng.random() < self.nu:
            self.trigger_shift()

        proto_idx = self.rng.integers(0, self.n_classes, size=self.batch_size)
        # Antipodal (XOR-like) sign flip makes each class nonlinearly separable!
        signs = self.rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(self.batch_size, 1))
        x = signs * self.base_prototypes[proto_idx] + self.noise_std * self.rng.standard_normal(
            (self.batch_size, self.in_dim)
        ).astype(np.float32)
        y = self.label_perm[proto_idx]
        is_sparse = bool(self.rng.random() < self.sigma)
        return torch.from_numpy(x), torch.from_numpy(y).long(), is_sparse


class LifelongRegimeArena:
    """800-step continuous lifetime with 4 unannounced abrupt regime transitions (H9):
      Stage 1 [0..200):   Stationary differentiable supervised (nu=0.0, sigma=0.0, lam=0.35)
      Stage 2 [200..400): Rapid non-stationary drift          (nu=0.12, sigma=0.0, lam=0.35)
      Stage 3 [400..600): Pure non-differentiable scalar RL   (nu=0.01, sigma=1.0, lam=0.35)
      Stage 4 [600..800): Severe metabolic crunch + Stage-1   (nu=0.0, sigma=0.0, lam=1.60)
    """

    STAGES = (
        {"name": "S1: Stationary Diff", "start": 0, "end": 200, "nu": 0.0, "sigma": 0.0, "lam": 0.35},
        {"name": "S2: Rapid Drift", "start": 200, "end": 400, "nu": 0.12, "sigma": 0.0, "lam": 0.35},
        {"name": "S3: Sparse Scalar RL", "start": 400, "end": 600, "nu": 0.01, "sigma": 1.0, "lam": 0.35},
        {"name": "S4: Energy Crunch", "start": 600, "end": 800, "nu": 0.0, "sigma": 0.0, "lam": 1.60},
    )

    def __init__(self, in_dim: int = 16, n_classes: int = 6, batch_size: int = 32, seed: int = 42) -> None:
        self.env = RegimeEnvironment(in_dim=in_dim, n_classes=n_classes, batch_size=batch_size, seed=seed)

    def sample_step(self, step: int) -> Tuple[torch.Tensor, torch.Tensor, bool, float, int]:
        stage_idx = 0
        for idx, st in enumerate(self.STAGES):
            if st["start"] <= step < st["end"]:
                stage_idx = idx
                break
        st = self.STAGES[stage_idx]
        self.env.nu = st["nu"]
        self.env.sigma = st["sigma"]
        if step == 200 or step == 400:
            self.env.trigger_shift()
        elif step == 600:
            self.env.restore_stage1()
        x, y, is_sparse = self.env.sample_step(step)
        return x, y, is_sparse, float(st["lam"]), stage_idx
