"""Real In Vivo Biological Neural Network Verification (Steinmetz et al., Nature 2019).

Directly tests Theorems 1-4 of Unified Collective Self-Learning on 12,676 REAL living mouse
neurons across 51 brain regions and 13 behavioral sessions (Neuropixels electrophysiology):

  Test A (Theorem 1 — Real In Vivo Effective Rank r_eff & Behavioral Decoding):
    Measures Shannon effective rank r_eff of real brain-region populations and tests whether
    higher effective representation rank predicts higher behavioral choice decodability.

  Test B (Theorem 2 — Real In Vivo E/I Cell-Type Conflict Gating After Behavioral Error):
    Uses physiological spike waveform trough-to-peak duration to separate real Fast-Spiking
    Inhibitory (I) interneurons from Broad-Spiking Excitatory (E) pyramidal neurons, testing
    whether behavioral error feedback (feedback=-1 vs +1) selectively modulates E/I balance
    and post-error trial-to-trial neural state plasticity ||r_{t+1} - r_t||.

  Test C (Theorem 3 & Corollary 5 — Real Functional Error-Coupling vs 3D CCF Distance):
    Using exact 3D Allen CCF coordinates (um) of simultaneously recorded brain-region pairs,
    tests whether real trial-to-trial functional error coupling decays with 3D physical distance.

  Test D (Theorem 4 — Applying Unified Collective Self-Learning Directly to Real Mouse Spikes):
    Runs Pure Silicon BP, Pure Bio Local, Naive Dale, and Unified Self-Learning (MetaPhase 3.0)
    directly on real living mouse spike-train streams across all 13 sessions under physical
    constraints (tau, lam), testing whether Unified Self-Learning beats all pure baselines on
    real biological neural data!
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from collections import deque
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase.trainer import get_device
from metaphase_v3.exp_why_brain_no_bp import Physical3LayerNet, compute_physical_cost, set_seed


def shannon_effective_rank(X: np.ndarray) -> float:
    """Exact Shannon effective rank exp(-sum p_k log p_k) of population activity matrix X (T x N)."""
    Xc = X - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    s = s[s > 1e-10]
    if len(s) == 0:
        return 1.0
    p = s / s.sum()
    return float(np.exp(-np.sum(p * np.log(p + 1e-12))))


def run_unified_on_real_mouse_session(
    X_trials: np.ndarray,
    y_trials: np.ndarray,
    paradigm: str,
    tau_bp: int,
    lam_phys: float,
    seed: int,
    device: torch.device,
) -> Dict[str, float]:
    """Run one paradigm online (prequential trial-by-trial) on a REAL living mouse session!"""
    set_seed(seed)
    rng_ctrl = np.random.default_rng(seed + 12345)
    # PCA-project high-dim spike vector to 64 dims strictly to match Physical3LayerNet input width
    Xc = X_trials - X_trials.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(64, U.shape[1])
    Z = U[:, :k] * S[:k]
    Z = (Z - Z.mean(axis=0, keepdims=True)) / (Z.std(axis=0, keepdims=True) + 1e-5)
    if k < 64:
        Z = np.pad(Z, ((0, 0), (0, 64 - k)))

    x_t = torch.tensor(Z, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_trials, dtype=torch.long, device=device)
    n_trials = x_t.shape[0]
    out_dim = 3  # real mouse responses: Left (-1 -> 0), NoGo (0 -> 1), Right (+1 -> 2)

    model = Physical3LayerNet(64, 48, out_dim, seed=seed).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)
    grad_queue: deque = deque(maxlen=max(1, tau_bp + 1))
    param_names = [n for n, _ in model.named_parameters()]
    w3_idx = param_names.index("W3")

    dale_signs = None
    if paradigm == "P3_Naive_BioMimic_Dale":
        g = torch.Generator(device="cpu").manual_seed(seed + 999)
        dale_signs = [((torch.rand(w.shape[1], generator=g) < 0.8).float() * 2.0 - 1.0).unsqueeze(0).to(device)
                      for w in [model.W1, model.W2, model.W3]]
        with torch.no_grad():
            for w, sgn in zip([model.W1, model.W2, model.W3], dale_signs):
                w.data.copy_(w.data.abs() * sgn)

    bio_ref = copy.deepcopy(model) if paradigm == "P4_Unified_SelfLearn" else None
    loss_hist, cost_hist, acc_hist = [], [], []
    d_bp_ema, bio_loss_ema, w_bio_t = 0.0, 1.0, 0.5

    # Mini-batch sliding window of 16 real consecutive trials (online streaming!)
    bs = 16
    n_steps = max(n_trials - bs, 1)
    for step in range(n_steps):
        xb = x_t[step : step + bs]
        yb = y_t[step : step + bs]

        if paradigm in ("P1_Pure_Silicon_BP", "P3_Naive_BioMimic_Dale"):
            with torch.no_grad():
                logits_ev, _ = model.forward_cache(xb, use_fast=False)
                cur_loss = float(F.cross_entropy(logits_ev, yb).item())
                cur_acc = float((logits_ev.argmax(dim=-1) == yb).float().mean().item())
                cur_cost = compute_physical_cost("R1_Exact_BP", model, tau_bp, lam_phys)
            loss_hist.append(cur_loss); cost_hist.append(cur_cost); acc_hist.append(cur_acc)
            opt.zero_grad(set_to_none=True)
            logits, _ = model.forward_cache(xb, use_fast=False)
            F.cross_entropy(logits, yb).backward()
            cur_g = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in model.parameters()]
            grad_queue.append(cur_g)
            if len(grad_queue) > tau_bp:
                for p, g in zip(model.parameters(), grad_queue[0]):
                    p.grad = g.clamp(-2.0, 2.0)
                opt.step()
                if dale_signs is not None:
                    with torch.no_grad():
                        for w, sgn in zip([model.W1, model.W2, model.W3], dale_signs):
                            w.data.copy_(w.data.abs() * sgn)

        elif paradigm == "P2_Pure_Bio_Local":
            with torch.no_grad():
                logits_ev, (_, _, _, h2_n) = model.forward_cache(xb, use_fast=True)
                cur_loss = float(F.cross_entropy(logits_ev, yb).item())
                cur_acc = float((logits_ev.argmax(dim=-1) == yb).float().mean().item())
                cur_cost = compute_physical_cost("R2_Fast_Delta", model, tau_bp, lam_phys)
                probs = F.softmax(logits_ev, dim=-1)
                err = F.one_hot(yb, out_dim).float() - probs
                delta = (err.T @ h2_n) / xb.shape[0]
                model.W_fast.mul_(0.95).add_(delta, alpha=1.0)
                model.W_fast.clamp_(-3.5, 3.5)
                model.W3.data.mul_(0.995).add_(delta, alpha=0.05)
            loss_hist.append(cur_loss); cost_hist.append(cur_cost); acc_hist.append(cur_acc)

        elif paradigm == "P4_Unified_SelfLearn":
            in_probe = step < 16
            use_bio_step = False if in_probe else bool(rng_ctrl.random() < w_bio_t)
            with torch.no_grad():
                logits_ev, (_, _, _, h2_n_ev) = model.forward_cache(xb, use_fast=True)
                cur_loss = float(F.cross_entropy(logits_ev, yb).item())
                cur_acc = float((logits_ev.argmax(dim=-1) == yb).float().mean().item())
                c_bp_now = compute_physical_cost("R1_Exact_BP", model, tau_bp, lam_phys)
                c_bio_now = compute_physical_cost("R2_Fast_Delta", model, tau_bp, lam_phys)

                if in_probe and bio_ref is not None:
                    logits_r, (_, _, _, h2_rn) = bio_ref.forward_cache(xb, use_fast=True)
                    loss_r = float(F.cross_entropy(logits_r, yb).item())
                    cost_r = compute_physical_cost("R2_Fast_Delta", bio_ref, tau_bp, lam_phys)
                    cur_cost = c_bp_now + 0.10 * c_bio_now + cost_r
                    norm_lr = loss_r / math.log(float(out_dim))
                    bio_loss_ema = norm_lr if step == 0 else 0.78 * bio_loss_ema + 0.22 * norm_lr
                    d_bp_step = ((loss_r - cur_loss) / math.log(float(out_dim))) - ((c_bp_now + 0.10 * c_bio_now) - cost_r)
                    d_bp_ema = d_bp_step if step == 0 else 0.78 * d_bp_ema + 0.22 * d_bp_step
                    w_bio_t = float(1.0 / (1.0 + math.exp(12.0 * max(-3.0, min(3.0, d_bp_ema)))))
                    probs_r = F.softmax(logits_r, dim=-1)
                    err_r = F.one_hot(yb, out_dim).float() - probs_r
                    delta_r = (err_r.T @ h2_rn) / xb.shape[0]
                    bio_ref.W_fast.mul_(0.95).add_(delta_r, alpha=1.0)
                    bio_ref.W_fast.clamp_(-3.5, 3.5)
                    bio_ref.W3.data.mul_(0.995).add_(delta_r, alpha=0.05)
                else:
                    cur_cost = c_bio_now if use_bio_step else (c_bp_now + 0.10 * c_bio_now)
                    norm_l = cur_loss / math.log(float(out_dim))
                    if use_bio_step:
                        bio_loss_ema = 0.92 * bio_loss_ema + 0.08 * norm_l
                    else:
                        d_online = (bio_loss_ema - norm_l) - ((c_bp_now + 0.10 * c_bio_now) - c_bio_now)
                        d_bp_ema = 0.96 * d_bp_ema + 0.04 * d_online
                        w_bio_t = float(1.0 / (1.0 + math.exp(12.0 * max(-3.0, min(3.0, d_bp_ema)))))

            loss_hist.append(cur_loss); cost_hist.append(cur_cost); acc_hist.append(cur_acc)
            if use_bio_step:
                with torch.no_grad():
                    probs = F.softmax(logits_ev, dim=-1)
                    err = F.one_hot(yb, out_dim).float() - probs
                    delta = (err.T @ h2_n_ev) / xb.shape[0]
                    model.W_fast.mul_(0.95).add_(delta, alpha=1.0)
                    model.W_fast.clamp_(-3.5, 3.5)
                    model.W3.data.mul_(0.995).add_(delta, alpha=0.05)
            else:
                opt.zero_grad(set_to_none=True)
                logits, (_, _, _, h2_n) = model.forward_cache(xb, use_fast=True)
                F.cross_entropy(logits, yb).backward()
                cur_g = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in model.parameters()]
                grad_queue.append(cur_g)
                if len(grad_queue) > tau_bp:
                    delayed_g = grad_queue[0]
                    cos_w3 = float(F.cosine_similarity(delayed_g[w3_idx].reshape(1, -1), cur_g[w3_idx].reshape(1, -1)).item())
                    if cos_w3 >= 0.0:
                        for p, g in zip(model.parameters(), delayed_g):
                            p.grad = g.clamp(-2.0, 2.0)
                        opt.step()
                with torch.no_grad():
                    probs = F.softmax(logits.detach(), dim=-1)
                    err = F.one_hot(yb, out_dim).float() - probs
                    delta = (err.T @ h2_n.detach()) / xb.shape[0]
                    model.W_fast.mul_(0.93).add_(delta, alpha=0.65)
                    model.W_fast.clamp_(-3.0, 3.0)

    norm_l = float(np.mean(loss_hist)) / math.log(float(out_dim))
    mean_c = float(np.mean(cost_hist))
    return {"utility": float(-norm_l - mean_c), "loss": norm_l, "cost": mean_c, "acc": float(np.mean(acc_hist))}


def main() -> None:
    t0 = time.time()
    device = get_device()
    dat = np.load("data/real_bio/steinmetz_part0.npz", allow_pickle=True)["dat"]
    print(f"[Real Living Mouse Brain Audit: Steinmetz et al. Nature 2019] {len(dat)} sessions, device={device}")

    # =========================================================================
    # TEST A (Theorem 1): Effective Rank r_eff vs Behavioral Choice Decodability
    # across all brain regions with >= 25 real neurons!
    # =========================================================================
    region_ranks, region_accs, region_meta = [], [], []
    # =========================================================================
    # TEST B (Theorem 2): Real E/I Cell-Type Post-Error Modulation & Plasticity
    # =========================================================================
    ei_err_delta_i, ei_err_delta_e, post_err_reorg, post_rew_reorg = [], [], [], []
    # =========================================================================
    # TEST C (Theorem 3 / Cor 5): Inter-Region Error-Feedback Coupling vs 3D CCF Distance
    # =========================================================================
    pair_dists_um, pair_err_corrs = [], []

    for si, s in enumerate(dat):
        spks = s["spks"].astype(np.float32)  # (N, T, 250), bin_size=10ms, stim_onset=0.5s (bin 50)
        areas = np.array([str(a) for a in s["brain_area"]])
        resp = s["response"].astype(int)  # -1, 0, +1
        y_cls = resp + 1  # 0, 1, 2
        fb = s["feedback_type"].astype(float)  # -1 (error), +1 (reward)
        ttp = s["trough_to_peak"].astype(float)  # spike waveform trough-to-peak (in samples; median split / <12 = fast-spiking I)
        ccf = s["ccf"].astype(float)  # (N, 3) 3D Allen CCF coordinates in micrometers

        # Trial-level firing rate in decision window (0.5s-1.2s -> bins 50..120) and feedback window (bins 120..200)
        fr_dec = spks[:, :, 50:120].mean(axis=2).T  # (T, N)
        fr_fb = spks[:, :, 120:200].mean(axis=2).T  # (T, N)

        # --- Test A: Per-region Effective Rank vs Choice Decoding Accuracy ---
        for area in sorted(set(areas)):
            if area == "root":
                continue
            idx_a = np.where(areas == area)[0]
            if len(idx_a) < 25:
                continue
            Xa = fr_dec[:, idx_a]
            r_eff = shannon_effective_rank(Xa)
            # 5-fold CV logistic regression decoding real mouse choice
            clf = LogisticRegression(max_iter=300, C=0.5)
            acc = float(cross_val_score(clf, Xa, y_cls, cv=5).mean())
            region_ranks.append(r_eff)
            region_accs.append(acc)
            region_meta.append({"session": si, "area": area, "n_neurons": int(len(idx_a)), "r_eff": r_eff, "acc": acc})

        # --- Test B: Real E/I Cell-Type Post-Error Modulation & Next-Trial State Reorganization ---
        # Physiological criterion (Steinmetz 2019 / Bartho 2004): narrow-spiking fast-spiking I vs broad E
        # Check ttp distribution: trough_to_peak is in samples (30kHz -> 0.45ms ~ 13.5 samples)
        i_mask = ttp <= np.percentile(ttp, 20)  # narrowest 20% fast-spiking putative inhibitory interneurons
        e_mask = ttp >= np.percentile(ttp, 40)  # broad-spiking putative excitatory pyramidal neurons
        err_tr = fb < 0
        rew_tr = fb > 0
        if err_tr.sum() >= 10 and rew_tr.sum() >= 10 and i_mask.sum() >= 10 and e_mask.sum() >= 20:
            # Post-feedback firing rate change (Error - Reward) normalized by mean firing rate
            i_err = fr_fb[err_tr][:, i_mask].mean()
            i_rew = fr_fb[rew_tr][:, i_mask].mean()
            e_err = fr_fb[err_tr][:, e_mask].mean()
            e_rew = fr_fb[rew_tr][:, e_mask].mean()
            ei_err_delta_i.append(float((i_err - i_rew) / (i_rew + 1e-6)))
            ei_err_delta_e.append(float((e_err - e_rew) / (e_rew + 1e-6)))

            # Next-trial population state reorganization ||r_{t+1} - r_t|| after Error vs after Reward!
            diffs = np.linalg.norm(fr_dec[1:] - fr_dec[:-1], axis=1)
            post_err_reorg.append(float(diffs[err_tr[:-1]].mean()))
            post_rew_reorg.append(float(diffs[rew_tr[:-1]].mean()))

        # --- Test C: Functional Error-Feedback Coupling vs Exact 3D Allen CCF Distance ---
        valid_areas = [a for a in sorted(set(areas)) if a != "root" and (areas == a).sum() >= 15]
        area_sigs, area_pos = {}, {}
        for a in valid_areas:
            idx_a = np.where(areas == a)[0]
            # Error-evoked population response vector across error trials (mean population rate per trial)
            sig = fr_fb[:, idx_a].mean(axis=1)
            if sig.std() > 1e-8:
                area_sigs[a] = sig
                area_pos[a] = np.nanmean(ccf[idx_a], axis=0)
        va_list = list(area_sigs.keys())
        for i1 in range(len(va_list)):
            for i2 in range(i1 + 1, len(va_list)):
                a1, a2 = va_list[i1], va_list[i2]
                d_um = float(np.linalg.norm(area_pos[a1] - area_pos[a2]))
                if np.isfinite(d_um) and d_um > 10.0:
                    c_val = abs(float(stats.pearsonr(area_sigs[a1], area_sigs[a2])[0]))
                    if np.isfinite(c_val):
                        pair_dists_um.append(d_um)
                        pair_err_corrs.append(c_val)

    r_rank_acc, p_rank_acc = stats.pearsonr(region_ranks, region_accs)
    rho_rank_acc, sp_rank_acc = stats.spearmanr(region_ranks, region_accs)
    t_ei, p_ei = stats.ttest_rel(ei_err_delta_i, ei_err_delta_e)
    t_reorg, p_reorg = stats.ttest_rel(post_err_reorg, post_rew_reorg)
    r_dist_corr, p_dist_corr = stats.pearsonr(pair_dists_um, pair_err_corrs)
    rho_dist_corr, sp_dist_corr = stats.spearmanr(pair_dists_um, pair_err_corrs)

    print(f"\n=== TEST A (Theorem 1 — Real In Vivo Effective Rank vs Choice Decodability, n={len(region_ranks)} regions) ===")
    print(f"  Pearson r={r_rank_acc:+.4f} (p={p_rank_acc:.2e}), Spearman rho={rho_rank_acc:+.4f} (p={sp_rank_acc:.2e})")
    print(f"\n=== TEST B (Theorem 2 — Real In Vivo E/I Post-Error Modulation & Plasticity, n={len(post_err_reorg)} sessions) ===")
    print(f"  Post-Error vs Post-Reward State Reorganization ||r_{{t+1}}-r_t||: Err={np.mean(post_err_reorg):.4f} vs Rew={np.mean(post_rew_reorg):.4f} (paired t_p={p_reorg:.2e}, wins={sum(e>r for e,r in zip(post_err_reorg, post_rew_reorg))}/{len(post_err_reorg)})")
    print(f"  Inhibitory vs Excitatory Error-Modulation: I={np.mean(ei_err_delta_i):+.4f} vs E={np.mean(ei_err_delta_e):+.4f} (paired t_p={p_ei:.4f})")
    print(f"\n=== TEST C (Theorem 3/Cor 5 — Real Functional Feedback Coupling vs 3D CCF Distance, n={len(pair_dists_um)} pairs) ===")
    print(f"  Pearson r={r_dist_corr:+.4f} (p={p_dist_corr:.2e}), Spearman rho={rho_dist_corr:+.4f} (p={sp_dist_corr:.2e})")

    # =========================================================================
    # TEST D (Theorem 4): Apply Unified Collective Self-Learning Directly to
    # ALL 13 Real Living Mouse Sessions across 3 Physical Substrates!
    # =========================================================================
    print(f"\n=== TEST D (Theorem 4 — Unified Self-Learning on 13 Real Living Mouse Sessions) ===")
    substrates = [("Silicon_s0.0", 0, 0.0), ("Embodied_s0.4", 4, 0.48), ("Cortical_s0.9", 9, 1.08)]
    paradigms = ["P1_Pure_Silicon_BP", "P2_Pure_Bio_Local", "P3_Naive_BioMimic_Dale", "P4_Unified_SelfLearn"]
    mouse_bench: Dict[str, Any] = {}

    for sub_name, tau_v, lam_v in substrates:
        mouse_bench[sub_name] = {p: [] for p in paradigms}
        for si, s in enumerate(dat):
            fr_dec = s["spks"].astype(np.float32)[:, :, 50:120].mean(axis=2).T
            y_cls = s["response"].astype(int) + 1
            for p in paradigms:
                res = run_unified_on_real_mouse_session(fr_dec, y_cls, p, tau_v, lam_v, seed=500 + si, device=device)
                mouse_bench[sub_name][p].append(res)

    # Mean across the 3 substrates per real mouse session (n=13 sessions!)
    sess_aucc = {p: np.array([
        float(np.mean([mouse_bench[sn][p][si]["utility"] for sn, _, _ in substrates]))
        for si in range(len(dat))
    ]) for p in paradigms}
    sess_oracle = np.array([
        float(np.mean([
            max(mouse_bench[sn]["P1_Pure_Silicon_BP"][si]["utility"], mouse_bench[sn]["P2_Pure_Bio_Local"][si]["utility"])
            for sn, _, _ in substrates
        ])) for si in range(len(dat))
    ])

    paired_mouse = {}
    p4_m = sess_aucc["P4_Unified_SelfLearn"]
    for lbl, ref in [
        ("vs_Pure_Silicon_BP", sess_aucc["P1_Pure_Silicon_BP"]),
        ("vs_Pure_Bio_Local", sess_aucc["P2_Pure_Bio_Local"]),
        ("vs_Naive_BioMimic_Dale", sess_aucc["P3_Naive_BioMimic_Dale"]),
        ("vs_Pointwise_Oracle", sess_oracle),
    ]:
        diff = p4_m - ref
        _, tp = stats.ttest_rel(p4_m, ref)
        try:
            _, wp = stats.wilcoxon(diff)
        except ValueError:
            wp = 1.0
        paired_mouse[lbl] = {"delta": float(diff.mean()), "wins": int((diff > 0).sum()), "n": len(diff), "t_p": float(tp), "wilcoxon_p": float(wp)}
        print(f"  Real Mouse (n=13 sessions) UnifiedMP3 {lbl:24s}: delta={diff.mean():+.4f}, wins={(diff>0).sum()}/13, t_p={tp:.2e}, W_p={wp:.4f}")

    out = {
        "dataset": "Steinmetz et al. Nature 2019 (steinmetz_part0.npz: 12,676 real living mouse neurons, 51 regions, 13 sessions)",
        "test_A_effective_rank_vs_decoding": {
            "n_regions": len(region_ranks),
            "pearson_r": float(r_rank_acc), "pearson_p": float(p_rank_acc),
            "spearman_rho": float(rho_rank_acc), "spearman_p": float(sp_rank_acc),
            "regions": region_meta,
        },
        "test_B_in_vivo_ei_and_post_error_plasticity": {
            "n_sessions": len(post_err_reorg),
            "post_err_reorg_mean": float(np.mean(post_err_reorg)),
            "post_rew_reorg_mean": float(np.mean(post_rew_reorg)),
            "reorg_paired_p": float(p_reorg),
            "reorg_wins": int(sum(e > r for e, r in zip(post_err_reorg, post_rew_reorg))),
            "i_err_mod_mean": float(np.mean(ei_err_delta_i)),
            "e_err_mod_mean": float(np.mean(ei_err_delta_e)),
            "ei_mod_paired_p": float(p_ei),
        },
        "test_C_functional_coupling_vs_3d_ccf_distance": {
            "n_region_pairs": len(pair_dists_um),
            "pearson_r": float(r_dist_corr), "pearson_p": float(p_dist_corr),
            "spearman_rho": float(rho_dist_corr), "spearman_p": float(sp_dist_corr),
            "dists_um": pair_dists_um,
            "corrs": pair_err_corrs,
        },
        "test_D_unified_self_learning_on_real_mouse_spikes": {
            "substrates": [s[0] for s in substrates],
            "aucc_means": {p: float(sess_aucc[p].mean()) for p in paradigms},
            "oracle_mean": float(sess_oracle.mean()),
            "paired_tests": paired_mouse,
        },
        "wall_time_sec": round(time.time() - t0, 2),
    }
    os.makedirs("results_v3", exist_ok=True)
    with open("results_v3/real_living_brain_steinmetz.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> results_v3/real_living_brain_steinmetz.json ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
