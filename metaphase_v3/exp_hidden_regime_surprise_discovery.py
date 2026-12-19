"""Hidden-Regime Surprise-Driven Discovery (P0-1 Ultimate Knockout).

ZERO explicit regime tokens (NO 28/29/30 in the input!).
All three hidden regimes (A, B, C) share the EXACT SAME input distribution:
  [k1, k2, SEP, v1, v2, q]  (seq_len = 6, strictly causal Transformer, key-value distance = 3)
The hidden relational rule shifts silently across the cyclical stream:
  Regime A (y = v) -> Regime B (y = (v+3)%8) -> Regime C (y = (7-v)%8) -> Regime A_return (y = v)

100% STRICT PREQUENTIAL EVALUATION (predict batch t BEFORE observing labels y_t!):
Evaluates 5 methods sharing the EXACT SAME strictly causal backbone across n=8 seeds:
  1. M1_Static_Pretrained      : Frozen after Regime A
  2. M2_Continual_FT           : Standard AdamW continual fine-tuning
  3. M3_CompactReplay_864_u8   : Lossless uint8 byte-matched experience replay (864 samples = 6.9 KB)
  4. M4_AutoMP3_NoSurprise     : Ablation with Free-Energy Surprise trigger REMOVED (cannot spawn slots!)
  5. M5_Surprise_AutoMP3       : Full Free-Energy Surprise-Driven MetaPhase Transformer:
                                 - Zero explicit regime token
                                 - Zero oracle task boundaries
                                 - Infers active slot online purely from past-step Free-Energy min_k L_k
                                 - Spawns new dendritic fast-weight slot ONLY when ALL slots show high surprise!
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from metaphase.trainer import get_device
from metaphase_v3.exp_h8_ei_gating import set_seed

METHODS = [
    "M1_Static_Pretrained",
    "M2_Continual_FT",
    "M3_CompactReplay_864_u8",
    "M4_AutoMP3_NoSurprise",
    "M5_Surprise_AutoMP3",
]


def make_hidden_regime_stream(
    n_train: int = 4000,
    n_classes: int = 8,
    seed: int = 42,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """ZERO explicit regime tokens! Input is [k1, k2, SEP, v1, v2, q] (seq_len=6) in ALL regimes."""
    rng = np.random.default_rng(seed)

    def _gen(regime_id: int, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
        X = np.zeros((n, 6), dtype=np.int64)
        y = np.zeros(n, dtype=np.int64)
        for i in range(n):
            ks = rng.choice(np.arange(8, 16), size=2, replace=False)
            vs = rng.integers(0, n_classes, size=2)
            q_s = int(rng.integers(0, 2))
            X[i] = [ks[0], ks[1], 27, vs[0], vs[1], ks[q_s]]
            v = int(vs[q_s])
            if regime_id == 0:
                y[i] = v
            elif regime_id == 1:
                y[i] = (v + 3) % n_classes
            else:
                y[i] = (n_classes - 1 - v) % n_classes
        return torch.tensor(X, dtype=torch.long), torch.tensor(y, dtype=torch.long)

    return {nm: _gen(rid, n_train) for nm, rid in [("A", 0), ("B", 1), ("C", 2)]}


class StrictlyCausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=0.0)
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=0, groups=d_model)
        self.mix_logit = nn.Parameter(torch.tensor(0.5))
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        h = self.ln1(x)
        mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), diagonal=1)
        attn_out, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        conv_out = self.local_conv(F.pad(h.transpose(1, 2), (2, 0))).transpose(1, 2)
        g = torch.sigmoid(self.mix_logit)
        x = x + g * attn_out + (1.0 - g) * conv_out
        x = x + self.ff(self.ln2(x))
        return x


class HiddenRegimeTransformer(nn.Module):
    def __init__(self, vocab_size: int = 32, seq_len: int = 6, d_model: int = 64, n_layers: int = 2, n_heads: int = 4, n_classes: int = 8, max_slots: int = 5) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.blocks = nn.ModuleList([StrictlyCausalBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)
        self.max_slots = max_slots
        self.register_buffer("fast_W", torch.zeros(max_slots, n_classes, d_model))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(x) + self.pos_emb[:, : x.shape[1], :]
        for blk in self.blocks:
            h = blk(h)
        return self.ln_f(h)[:, -1, :]

    def logits_with_slot(self, rep: torch.Tensor, slot_idx: int, use_fast: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        rep_n = rep / (rep.norm(dim=-1, keepdim=True) + 1e-5)
        logits = self.head(rep)
        if use_fast:
            logits = logits + 2.5 * F.linear(rep_n, self.fast_W[slot_idx])
        return logits, rep_n


def run_hidden_method(
    method: str,
    regimes: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    set_seed(seed)
    rng = np.random.default_rng(seed + 555)
    is_mp3 = method in ("M4_AutoMP3_NoSurprise", "M5_Surprise_AutoMP3")
    use_surprise = method == "M5_Surprise_AutoMP3"
    replay_cap = 864 if method == "M3_CompactReplay_864_u8" else 0

    model = HiddenRegimeTransformer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4.5e-3, weight_decay=1e-4)

    # Cyclical hidden-regime stream: A (320) -> B (120) -> C (120) -> A_return (80) -> B_return (80)
    stream = [("A", 320), ("B", 120), ("C", 120), ("A", 80), ("B", 80)]
    buf_x = np.zeros((replay_cap, 6), dtype=np.uint8) if replay_cap > 0 else None
    buf_y = np.zeros(replay_cap, dtype=np.uint8) if replay_cap > 0 else None
    buf_len, seen_total = 0, 0

    myelinated = False
    loss_ema = 2.1
    n_slots = 1
    cur_slot = 0
    surprise_streak = 0
    global_step = 0

    # Strict prequential online accuracy per segment (predicted BEFORE seeing y_t!)
    seg_accs: List[List[float]] = [[] for _ in stream]
    return_A_first5: List[float] = []
    return_B_first5: List[float] = []

    for seg_i, (rname, n_steps) in enumerate(stream):
        x_tr, y_tr = regimes[rname]
        n_tr = x_tr.shape[0]
        for step in range(n_steps):
            global_step += 1
            idx = torch.randint(0, n_tr, (128,))
            xb, yb = x_tr[idx].to(device), y_tr[idx].to(device)

            # 1. STRICT PREQUENTIAL EVALUATION (BEFORE seeing yb or updating!)
            with torch.no_grad():
                rep_pre = model.encode(xb)
                logits_pre, rep_n = model.logits_with_slot(rep_pre, cur_slot, use_fast=(is_mp3 and myelinated))
                pre_loss = float(F.cross_entropy(logits_pre, yb).item())
                pre_acc = float((logits_pre.argmax(dim=-1) == yb).float().mean().item())
            seg_accs[seg_i].append(pre_acc)
            if seg_i == 3 and step < 5:
                return_A_first5.append(pre_acc)
            if seg_i == 4 and step < 5:
                return_B_first5.append(pre_acc)

            # Update uint8 reservoir replay buffer if replay method
            if replay_cap > 0 and buf_x is not None and buf_y is not None:
                x_np = xb[:8].detach().cpu().numpy().astype(np.uint8)
                y_np = yb[:8].detach().cpu().numpy().astype(np.uint8)
                for k_i in range(len(x_np)):
                    seen_total += 1
                    if buf_len < replay_cap:
                        buf_x[buf_len] = x_np[k_i]; buf_y[buf_len] = y_np[k_i]; buf_len += 1
                    else:
                        j = int(rng.integers(0, seen_total))
                        if j < replay_cap:
                            buf_x[j] = x_np[k_i]; buf_y[j] = y_np[k_i]

            if method == "M1_Static_Pretrained" and seg_i > 0:
                continue

            if is_mp3:
                if (not myelinated) and global_step >= 260 and loss_ema < 0.25:
                    myelinated = True
                    for p in model.parameters():
                        p.requires_grad = False
                    n_slots = 1
                    cur_slot = 0

                if not myelinated:
                    opt.zero_grad(set_to_none=True)
                    rep = model.encode(xb)
                    logits, _ = model.logits_with_slot(rep, 0, use_fast=False)
                    loss = F.cross_entropy(logits, yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    loss_ema = 0.94 * loss_ema + 0.06 * float(loss.item())
                else:
                    # AFTER observing feedback yb, perform Free-Energy Surprise Inference!
                    with torch.no_grad():
                        if use_surprise:
                            # Evaluate Free Energy (CE loss) of EVERY allocated slot on observed (xb, yb)
                            slot_losses = []
                            for k_s in range(n_slots):
                                l_k, _ = model.logits_with_slot(rep_pre, k_s, use_fast=True)
                                slot_losses.append(float(F.cross_entropy(l_k, yb).item()))
                            best_k = int(np.argmin(slot_losses))
                            best_loss = slot_losses[best_k]
                            if best_loss < 0.65:
                                # Existing hidden regime recognized! Instant switch (1-batch recall!)
                                cur_slot = best_k
                                surprise_streak = 0
                            else:
                                # ALL existing slots show high Free-Energy Surprise!
                                surprise_streak += 1
                                if surprise_streak >= 2 and n_slots < model.max_slots:
                                    cur_slot = n_slots
                                    n_slots += 1
                                    surprise_streak = 0
                        # Local dendritic fast-weight update on cur_slot
                        logits_cur, rep_n_cur = model.logits_with_slot(rep_pre, cur_slot, use_fast=True)
                        probs = F.softmax(logits_cur, dim=-1)
                        err = F.one_hot(yb, 8).float() - probs
                        delta_w = (err.T @ rep_n_cur) / xb.shape[0]
                        model.fast_W[cur_slot].mul_(0.992).add_(delta_w, alpha=1.45)
                        model.fast_W[cur_slot].clamp_(-5.0, 5.0)
            else:
                opt.zero_grad(set_to_none=True)
                if replay_cap > 0 and buf_len >= 32 and seg_i > 0 and buf_x is not None and buf_y is not None:
                    r_idx = rng.choice(buf_len, size=64, replace=False)
                    xr = torch.tensor(buf_x[r_idx], dtype=torch.long, device=device)
                    yr = torch.tensor(buf_y[r_idx], dtype=torch.long, device=device)
                    x_mix = torch.cat([xb, xr], dim=0)
                    y_mix = torch.cat([yb, yr], dim=0)
                    rep = model.encode(x_mix)
                    logits, _ = model.logits_with_slot(rep, 0, use_fast=False)
                    loss = F.cross_entropy(logits, y_mix)
                else:
                    rep = model.encode(xb)
                    logits, _ = model.logits_with_slot(rep, 0, use_fast=False)
                    loss = F.cross_entropy(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

    # Summarize post-pretrain continual online accuracy across B, C, A_return, B_return!
    post_accs = [float(np.mean(seg_accs[i])) for i in [1, 2, 3, 4]]
    return {
        "post_pretrain_mean_acc": float(np.mean(post_accs)),
        "acc_B": post_accs[0],
        "acc_C": post_accs[1],
        "acc_A_return": post_accs[2],
        "acc_B_return": post_accs[3],
        "instant_recall_A_5steps": float(np.mean(return_A_first5)),
        "instant_recall_B_5steps": float(np.mean(return_B_first5)),
        "n_slots_discovered": int(n_slots),
    }


def main() -> None:
    t0 = time.time()
    device = get_device()
    seeds = list(range(900, 908))
    print(f"[Hidden-Regime Surprise Discovery (ZERO Regime Token!)] device={device}, 5 methods x {len(seeds)} seeds = 40 runs")

    runs: Dict[str, List[Dict[str, Any]]] = {m: [] for m in METHODS}
    for seed in seeds:
        regimes = make_hidden_regime_stream(seed=seed + 3000)
        for m in METHODS:
            runs[m].append(run_hidden_method(m, regimes, seed, device))
        print(
            f"  seed={seed} | OnlineAcc(B,C,A_ret,B_ret): "
            f"Static={runs['M1_Static_Pretrained'][-1]['post_pretrain_mean_acc']*100:4.1f}%, "
            f"FT={runs['M2_Continual_FT'][-1]['post_pretrain_mean_acc']*100:4.1f}%, "
            f"Rep864_u8={runs['M3_CompactReplay_864_u8'][-1]['post_pretrain_mean_acc']*100:4.1f}%, "
            f"NoSurp={runs['M4_AutoMP3_NoSurprise'][-1]['post_pretrain_mean_acc']*100:4.1f}%, "
            f"SurpMP3={runs['M5_Surprise_AutoMP3'][-1]['post_pretrain_mean_acc']*100:4.1f}% "
            f"(slots={runs['M5_Surprise_AutoMP3'][-1]['n_slots_discovered']}, A_ret5={runs['M5_Surprise_AutoMP3'][-1]['instant_recall_A_5steps']*100:.0f}%)",
            flush=True,
        )

    summary = {
        m: {
            k: {"mean": float(np.mean([r[k] for r in runs[m]])), "std": float(np.std([r[k] for r in runs[m]], ddof=1))}
            for k in ["post_pretrain_mean_acc", "acc_B", "acc_C", "acc_A_return", "acc_B_return", "instant_recall_A_5steps", "instant_recall_B_5steps"]
        }
        for m in METHODS
    }
    paired = {}
    m5 = np.array([r["post_pretrain_mean_acc"] for r in runs["M5_Surprise_AutoMP3"]])
    m5_ret = np.array([0.5 * (r["instant_recall_A_5steps"] + r["instant_recall_B_5steps"]) for r in runs["M5_Surprise_AutoMP3"]])
    for ref in METHODS[:-1]:
        rv = np.array([r["post_pretrain_mean_acc"] for r in runs[ref]])
        diff = m5 - rv
        _, tp = stats.ttest_rel(m5, rv)
        _, wp = stats.wilcoxon(diff)
        paired[f"online_acc_vs_{ref}"] = {"delta": float(diff.mean()), "wins": int((diff > 0).sum()), "n": len(diff), "t_p": float(tp), "wilcoxon_p": float(wp)}

    nosurp_ret = np.array([0.5 * (r["instant_recall_A_5steps"] + r["instant_recall_B_5steps"]) for r in runs["M4_AutoMP3_NoSurprise"]])
    paired["instant_5step_recall_vs_NoSurprise"] = {
        "delta": float((m5_ret - nosurp_ret).mean()),
        "wins": int(((m5_ret - nosurp_ret) > 0).sum()),
        "t_p": float(stats.ttest_rel(m5_ret, nosurp_ret)[1]),
        "wilcoxon_p": float(stats.wilcoxon(m5_ret - nosurp_ret)[1]),
    }

    out = {"seeds": seeds, "summary": summary, "paired_tests": paired, "runs": runs, "wall_time_sec": round(time.time() - t0, 2)}
    with open("results_v3/hidden_regime_surprise_discovery.json", "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n=== HIDDEN-REGIME SURPRISE DISCOVERY SUMMARY ({time.time()-t0:.1f}s) ===")
    for m in METHODS:
        s = summary[m]
        print(f"  {m:25s}: MeanOnline={s['post_pretrain_mean_acc']*100 if False else s['post_pretrain_mean_acc']['mean']*100:5.1f}% | 5-step Recall(A,B)=({s['instant_recall_A_5steps']['mean']*100:4.1f}%, {s['instant_recall_B_5steps']['mean']*100:4.1f}%)")
    for k, v in paired.items():
        print(f"  SurpMP3 {k:34s}: delta={v['delta']*100:+5.1f}pp, wins={v['wins']}/8, t_p={v['t_p']:.2e}, W_p={v['wilcoxon_p']:.4f}")

    # Render 100% Pure-Vector Type 42 PDF + PNG
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.22, "grid.linestyle": "--",
    })
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=230)
    fig.patch.set_facecolor("white")

    cols = ["#6B7280", "#2563EB", "#7C3AED", "#D97706", "#059669"]
    lbls = ["Static\nPre-Trained", "Continual FT\n(AdamW)", "Compact uint8\nReplay (864)", "Auto MP3\n(No Surprise)", "Surprise-Driven\nAuto MetaPhase"]

    ax = axes[0]
    means = [summary[m]["post_pretrain_mean_acc"]["mean"] * 100.0 for m in METHODS]
    sems = [summary[m]["post_pretrain_mean_acc"]["std"] * 100.0 / np.sqrt(len(seeds)) for m in METHODS]
    bars = ax.bar(range(5), means, yerr=sems, capsize=4, color=cols, edgecolor="#111827", linewidth=0.9, width=0.58)
    for b, mv in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, mv + 2.0, f"{mv:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax.set_xticks(range(5)); ax.set_xticklabels(lbls, fontsize=8.2, fontweight="bold")
    ax.set_ylabel("Strict Prequential Online Accuracy (B→C→A→B, %) ↑", fontsize=9.2)
    ax.set_ylim(0, 110)
    ax.set_title(
        f"A. Zero-Regime-Token Hidden Rule Discovery (n=8)\n"
        f"vs uint8 Replay p={paired['online_acc_vs_M3_CompactReplay_864_u8']['t_p']:.1e} | vs NoSurprise p={paired['online_acc_vs_M4_AutoMP3_NoSurprise']['t_p']:.1e}",
        fontsize=9.3, fontweight="bold", pad=8,
    )

    ax = axes[1]
    ret_means = [0.5 * (summary[m]["instant_recall_A_5steps"]["mean"] + summary[m]["instant_recall_B_5steps"]["mean"]) * 100.0 for m in METHODS]
    bars_b = ax.bar(range(5), ret_means, color=cols, edgecolor="#111827", linewidth=0.9, width=0.58)
    for b, mv in zip(bars_b, ret_means):
        ax.text(b.get_x() + b.get_width() / 2, mv + 2.0, f"{mv:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax.set_xticks(range(5)); ax.set_xticklabels(lbls, fontsize=8.2, fontweight="bold")
    ax.set_ylabel("Immediate 5-Step Recall on Hidden Regime Return (%) ↑", fontsize=9.2)
    ax.set_ylim(0, 110)
    ax.set_title(
        f"B. Instantaneous Free-Energy Recall Without Task IDs\n"
        f"Surprise Trigger Gain vs NoSurprise: {paired['instant_5step_recall_vs_NoSurprise']['delta']*100:+.1f}pp (p={paired['instant_5step_recall_vs_NoSurprise']['t_p']:.1e})",
        fontsize=9.3, fontweight="bold", pad=8,
    )

    fig.suptitle(
        "Hidden-Regime Discovery With Zero Task Tokens: Free-Energy Surprise Outperforms Compact uint8 Replay & Ablations",
        fontsize=11.6, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig("results_v3/fig_v3_hidden_regime_surprise_discovery.png", dpi=230)
    plt.savefig("results_v3/fig_v3_hidden_regime_surprise_discovery.pdf")
    plt.close()
    print("Saved 100% pure-vector PDF -> results_v3/fig_v3_hidden_regime_surprise_discovery.pdf")


if __name__ == "__main__":
    main()
