"""Stage 3: 100% Prior-Free Physical 3D Wiring & Metabolic Alignment (De-Prioritized H10).

Addresses the neuroscience referee critique of the original H10:
  - REMOVES all hand-crafted depth priors, hardcoded increasing reference sequences,
    and synthetic exponential distance kernels.
  - Embeds a 5-layer recurrent-gated network in a physical 3D cortical slab
    (layer l at x=l, neurons uniformly placed in y,z in [0,1]).
  - The ONLY difference between Bio and Silicon is physical cost:
      * Bio:     L_task + lambda_wire * mean(d_3D * |W|) + lambda_fire * mean(|h|)
      * Silicon: L_task (dense GPU, zero 3D spatial penalty)
  - Trains 10 independent seeds from scratch on a multi-timescale sequence integration
    + associative recall benchmark, and measures PURELY EMERGENT:
      1. Empirical activation autocorrelation timescale tau_1..tau_5 vs. external
         Murray et al. (Nature Neuroscience 2014) macaque cortical hierarchy.
      2. Empirical weight magnitude |W_ij| vs. true 3D Euclidean distance d_ij
         fit to Exponential Distance Rule W(d) ~ exp(-lambda * d) (R^2).
      3. Task recall accuracy trade-off (Bio vs. Silicon).
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase.trainer import get_device

MURRAY_2014_TAU_MS = [55.0, 110.0, 165.0, 235.0, 320.0]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_multitimescale_dataset(n_samples: int = 1200, seq_len: int = 48, n_classes: int = 8, seed: int = 42):
    """Multi-timescale temporal integration + delayed cue-recall task (fast local + slow global cues)."""
    g = torch.Generator().manual_seed(seed)
    # Input: 16-dim continuous stream with fast sensory bursts + slow drifting context + delayed cue
    x = torch.randn(n_samples, seq_len, 16, generator=g) * 0.45
    y = torch.randint(0, n_classes, (n_samples,), generator=g)

    # Embed class-specific slow context across early tokens (t=4..12) AND fast query at end (t=42..47)
    class_protos = torch.randn(n_classes, 16, generator=g) * 0.9
    for i in range(n_samples):
        c = int(y[i].item())
        x[i, 4:12] += 0.85 * class_protos[c]
        # Add distractor bursts in middle (t=18..34)
        d_c = (c + int(torch.randint(1, n_classes, (1,), generator=g).item())) % n_classes
        x[i, 20:24] += 0.65 * class_protos[d_c]
        # Fast recall trigger at t=44..47
        x[i, 44:48, :4] += 1.2
    return x, y


class Physical3DCorticalNet(nn.Module):
    """5-layer recurrent-gated hierarchy embedded in true 3D Euclidean space (ZERO depth priors!)."""

    def __init__(self, in_dim: int = 16, hidden_dim: int = 48, out_dim: int = 8, n_layers: int = 5, seed: int = 42) -> None:
        super().__init__()
        self.n_layers = n_layers
        self.hidden_dim = hidden_dim
        self.in_proj = nn.Linear(in_dim, hidden_dim)

        # Identical initial parameters across ALL 5 layers (zero depth prior!)
        self.W_in = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=True) for _ in range(n_layers)])
        self.W_rec = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(n_layers)])
        # Learnable per-neuron leak logit initialized IDENTICALLY at 0.0 (tau ~ 2 steps) across all layers
        self.leak_logits = nn.ParameterList([nn.Parameter(torch.zeros(hidden_dim)) for _ in range(n_layers)])
        self.head = nn.Linear(hidden_dim, out_dim)

        # True 3D spatial coordinates: each layer is a 2D sheet in (y, z) placed at x = l
        g = torch.Generator().manual_seed(seed)
        coords = []
        for l in range(n_layers):
            yz = torch.rand(hidden_dim, 2, generator=g)
            x_coord = torch.full((hidden_dim, 1), float(l) * 0.5)
            coords.append(torch.cat([x_coord, yz], dim=-1))  # [D, 3]
        self.register_buffer("coords", torch.stack(coords, dim=0))  # [L, D, 3]

        # Precompute true 3D Euclidean distance matrices for intra-layer recurrent & inter-layer feedforward weights
        rec_dists = [torch.cdist(self.coords[l], self.coords[l]) for l in range(n_layers)]
        ff_dists = [torch.cdist(self.coords[l], self.coords[max(0, l - 1)]) for l in range(n_layers)]
        self.register_buffer("rec_dists", torch.stack(rec_dists, dim=0))  # [L, D, D]
        self.register_buffer("ff_dists", torch.stack(ff_dists, dim=0))    # [L, D, D]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        # x: [B, T, in_dim]
        B, T, _ = x.shape
        h_seq = F.silu(self.in_proj(x))  # [B, T, D]
        layer_hists: List[torch.Tensor] = []

        for l in range(self.n_layers):
            alpha = torch.sigmoid(self.leak_logits[l]).view(1, -1)  # retention in (0, 1)
            u_seq = self.W_in[l](h_seq)  # [B, T, D]
            h_t = torch.zeros(B, self.hidden_dim, device=x.device, dtype=x.dtype)
            outs = []
            for t in range(T):
                drive = u_seq[:, t, :] + self.W_rec[l](h_t)
                h_t = alpha * h_t + (1.0 - alpha) * torch.tanh(drive)
                outs.append(h_t)
            h_seq = torch.stack(outs, dim=1)  # [B, T, D]
            layer_hists.append(h_seq)

        logits = self.head(h_seq[:, -4:, :].mean(dim=1))
        return logits, layer_hists

    def physical_wiring_cost(self) -> torch.Tensor:
        """Pure 3D Euclidean axonal wiring length: mean(d_3D * |W|) across all layers (identical weight per layer)."""
        total = torch.tensor(0.0, device=self.coords.device)
        for l in range(self.n_layers):
            total = total + (self.rec_dists[l] * self.W_rec[l].weight.abs()).mean()
            total = total + (self.ff_dists[l] * self.W_in[l].weight.abs()).mean()
        return total / (2.0 * self.n_layers)


@torch.no_grad()
def empirical_autocorr_timescale(h: torch.Tensor, max_lag: int = 12) -> float:
    """Purely empirical activation autocorrelation decay tau from hidden states [B, T, D]."""
    x = h.detach().float()
    x = x - x.mean(dim=1, keepdim=True)
    var = (x ** 2).mean(dim=(0, 1)).clamp(min=1e-6)
    lags, log_acfs = [], []
    pos_sum = 0.0
    for lag in range(1, max_lag + 1):
        r = float(((x[:, :-lag, :] * x[:, lag:, :]).mean(dim=(0, 1)) / var).mean().item())
        if r > 0.0:
            pos_sum += r
        if r > 0.05:
            lags.append(float(lag))
            log_acfs.append(math.log(r))
    if len(lags) >= 3:
        slope, _, _, _, _ = stats.linregress(lags, log_acfs)
        if slope < -1e-4:
            return float(min(-1.0 / slope, 40.0))
    return float(max(0.5, pos_sum))


@torch.no_grad()
def empirical_edr_fit(model: Physical3DCorticalNet, n_bins: int = 10) -> Tuple[float, float]:
    """Bin actual learned |W_ij| by true 3D Euclidean distance d_ij and fit log(|W|) = -lambda*d + c."""
    all_d, all_w = [], []
    for l in range(model.n_layers):
        all_d.append(model.rec_dists[l].reshape(-1).cpu().numpy())
        all_w.append(model.W_rec[l].weight.abs().reshape(-1).cpu().numpy())
        all_d.append(model.ff_dists[l].reshape(-1).cpu().numpy())
        all_w.append(model.W_in[l].weight.abs().reshape(-1).cpu().numpy())
    d_arr = np.concatenate(all_d)
    w_arr = np.concatenate(all_w)

    # Exclude exact self-connections d=0
    mask = d_arr > 1e-4
    d_arr, w_arr = d_arr[mask], w_arr[mask]
    edges = np.linspace(d_arr.min(), d_arr.max(), n_bins + 1)
    bx, by = [], []
    for i in range(n_bins):
        m = (d_arr >= edges[i]) & (d_arr < edges[i + 1])
        if np.sum(m) >= 20:
            mw = float(np.mean(w_arr[m]))
            if mw > 1e-6:
                bx.append(0.5 * (edges[i] + edges[i + 1]))
                by.append(math.log(mw))
    if len(bx) < 3:
        return 0.0, 0.0
    slope, _, r_val, _, _ = stats.linregress(bx, by)
    # R^2 only counts if decay is actually negative (stronger at short range)
    r2 = float(r_val ** 2) if slope < 0 else 0.0
    return r2, float(-slope)


def train_condition(
    condition: str,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    seed: int,
    steps: int,
    device: torch.device,
) -> Dict[str, Any]:
    set_seed(seed)
    model = Physical3DCorticalNet(in_dim=16, hidden_dim=48, out_dim=8, n_layers=5, seed=seed).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)

    is_bio = condition == "bio"
    lam_wire = 0.85 if is_bio else 0.0
    lam_fire = 0.08 if is_bio else 0.0

    n_tr = x_tr.shape[0]
    bs = 64
    for step in range(steps):
        idx = torch.randint(0, n_tr, (bs,))
        xb, yb = x_tr[idx].to(device), y_tr[idx].to(device)
        opt.zero_grad(set_to_none=True)
        logits, hists = model(xb)
        loss = F.cross_entropy(logits, yb)
        if is_bio:
            w_cost = model.physical_wiring_cost()
            f_cost = sum(h.abs().mean() for h in hists) / len(hists)
            loss = loss + lam_wire * w_cost + lam_fire * f_cost
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    with torch.no_grad():
        logits_te, hists_te = model(x_te.to(device))
        acc = float((logits_te.argmax(dim=-1) == y_te.to(device)).float().mean().item())
        taus = [empirical_autocorr_timescale(h) for h in hists_te]
        rho_murray = float(stats.spearmanr(taus, MURRAY_2014_TAU_MS).statistic)
        if math.isnan(rho_murray):
            rho_murray = 0.0
        edr_r2, edr_lambda = empirical_edr_fit(model)
        mean_wiring = float(model.physical_wiring_cost().item())

    return {
        "acc": acc,
        "taus": taus,
        "rho_murray": rho_murray,
        "edr_r2": edr_r2,
        "edr_lambda": edr_lambda,
        "mean_wiring": mean_wiring,
    }


def main() -> None:
    t0 = time.time()
    device = get_device()
    seeds = list(range(100, 110))  # 10 pre-registered seeds
    steps = 220
    print(f"[Stage 3: Prior-Free H10] device={device}, n_seeds={len(seeds)}, steps={steps}")

    x_all, y_all = make_multitimescale_dataset(n_samples=1600, seq_len=48, n_classes=8, seed=42)
    x_tr, y_tr = x_all[:1200], y_all[:1200]
    x_te, y_te = x_all[1200:], y_all[1200:]

    bio_runs, sil_runs = [], []
    for s in seeds:
        rb = train_condition("bio", x_tr, y_tr, x_te, y_te, s, steps, device)
        rs = train_condition("silicon", x_tr, y_tr, x_te, y_te, s, steps, device)
        bio_runs.append(rb)
        sil_runs.append(rs)
        print(
            f"  seed={s} | Bio: rho={rb['rho_murray']:+.3f}, EDR_R2={rb['edr_r2']:.3f}, acc={rb['acc']*100:4.1f}% | "
            f"Sil: rho={rs['rho_murray']:+.3f}, EDR_R2={rs['edr_r2']:.3f}, acc={rs['acc']*100:4.1f}%",
            flush=True,
        )

    b_rho = [r["rho_murray"] for r in bio_runs]
    s_rho = [r["rho_murray"] for r in sil_runs]
    b_edr = [r["edr_r2"] for r in bio_runs]
    s_edr = [r["edr_r2"] for r in sil_runs]
    b_acc = [r["acc"] for r in bio_runs]
    s_acc = [r["acc"] for r in sil_runs]

    _, p_rho = stats.ttest_rel(b_rho, s_rho)
    _, p_edr = stats.ttest_rel(b_edr, s_edr)
    _, p_acc = stats.ttest_rel(b_acc, s_acc)

    out = {
        "meta": {"n_seeds": len(seeds), "seeds": seeds, "steps": steps, "prior_free": True},
        "bio": bio_runs,
        "silicon": sil_runs,
        "summary": {
            "bio_rho_mean": float(np.mean(b_rho)),
            "sil_rho_mean": float(np.mean(s_rho)),
            "rho_t_p": float(p_rho),
            "bio_edr_r2_mean": float(np.mean(b_edr)),
            "sil_edr_r2_mean": float(np.mean(s_edr)),
            "edr_t_p": float(p_edr),
            "bio_acc_mean": float(np.mean(b_acc)),
            "sil_acc_mean": float(np.mean(s_acc)),
            "acc_t_p": float(p_acc),
            "bio_mean_taus": [float(x) for x in np.mean([r["taus"] for r in bio_runs], axis=0)],
            "sil_mean_taus": [float(x) for x in np.mean([r["taus"] for r in sil_runs], axis=0)],
        },
    }
    os.makedirs("results_v3", exist_ok=True)
    out_path = "results_v3/h10_priorfree.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[Prior-Free H10] Completed in {time.time()-t0:.1f}s -> {out_path}")
    print(json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
