"""Fixed-budget pruning comparison, seeds 9601–9608. Track immutable slot IDs."""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import normalized_mutual_info_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from metaphase_v3.exp_virtual_spine_p0_closure import (
    encode_stream_from_spec,
    make_coupled_slot,
    make_strictly_disjoint_splits,
    measure_actual_runtime_bytes,
    pretrain_backbone,
)
from metaphase_v3.exp_theorem8_effective_complexity import DISTINCT_POOL


def build_exact_15_switch_order(chosen: List[int], rng: np.random.Generator) -> List[int]:
    """Build 16-segment sequence (8 initial + 8 return) with EXACTLY 15 actual rule switches (no adjacent duplicates!)."""
    ke = len(chosen)
    base_8 = [chosen[i % ke] for i in range(8)]
    for _ in range(500):
        r1 = rng.permutation(base_8).tolist()
        r2 = rng.permutation(base_8).tolist()
        seq = r1 + r2
        if all(seq[i] != seq[i + 1] for i in range(15)):
            return seq
    # Deterministic fallback guaranteed 15 switches (alternating)
    seq = [chosen[i % ke] for i in range(16)]
    assert all(seq[i] != seq[i + 1] for i in range(15))
    return seq


def run_lifecycle(
    encoded_stream: List[Tuple[int, bool, torch.Tensor, torch.Tensor, torch.Tensor]],
    seed: int,
    use_pruning: bool,
    h_cal: float = 0.142597,
    gamma: float = 0.15,
    t_prune: int = 60,
) -> Dict[str, Any]:
    lr = 2.0e-2
    L_UNIFORM = math.log(8.0)
    learned_slots: List[torch.nn.Sequential] = []
    learned_opts: List[torch.optim.Optimizer] = []
    last_used: List[int] = []   # for learned_slots (slot 0 is frozen pretrained head, never pruned)
    usage_cnt: List[int] = []   # total updates (distinguishes transient filopodia vs consolidated mushroom spines!)
    slot_ids = [0]
    next_id = 1

    active_slot = 0
    total_created = 1
    total_pruned = 0
    total_evals = 0
    all_correct, all_total = 0, 0
    ret_true: List[int] = []
    ret_pre_s: List[int] = []
    ret_post_s: List[int] = []

    for step_i, (rid, is_ret, base_l, cat3, yb) in enumerate(encoded_stream):
        if is_ret:
            ret_true.append(int(rid))
            ret_pre_s.append(slot_ids[active_slot])
        with torch.no_grad():
            pred_logits = base_l if active_slot == 0 else learned_slots[active_slot - 1](cat3)
            corr = int((pred_logits.argmax(dim=-1) == yb).sum().item())
        all_correct += corr
        all_total += int(yb.shape[0])

        n_cur = 1 + len(learned_slots)
        total_evals += n_cur
        with torch.no_grad():
            losses = [float(F.cross_entropy(base_l, yb).item())] + [
                float(F.cross_entropy(s(cat3), yb).item()) for s in learned_slots
            ]

        best_s = int(np.argmin(losses))
        raw_adv = losses[best_s] - L_UNIFORM
        adv = min(raw_adv, 3.50)
        thresh = h_cal + gamma * math.log(1.0 + n_cur)

        if adv > thresh:
            ns = make_coupled_slot(next_id, seed)
            no = torch.optim.AdamW(ns.parameters(), lr=lr, weight_decay=1e-4)
            learned_slots.append(ns)
            learned_opts.append(no)
            last_used.append(step_i)
            usage_cnt.append(1)
            slot_ids.append(next_id)
            next_id += 1
            total_created += 1
            active_slot = len(learned_slots)
        else:
            active_slot = best_s
            if active_slot >= 1:
                last_used[active_slot - 1] = step_i
                usage_cnt[active_slot - 1] += 1

        if is_ret:
            ret_post_s.append(slot_ids[active_slot])

        if active_slot >= 1:
            idx = active_slot - 1
            learned_opts[idx].zero_grad()
            F.cross_entropy(learned_slots[idx](cat3), yb).backward()
            torch.nn.utils.clip_grad_norm_(learned_slots[idx].parameters(), 2.0)
            learned_opts[idx].step()

        # Biological filopodia pruning: prune ONLY unconsolidated exploratory spines
        # (usage_cnt < 15 AND idle >= 60 batches), protecting mature consolidated spines!
        if use_pruning and len(learned_slots) > 0 and (step_i % 30 == 0):
            keep = [
                i for i in range(len(learned_slots))
                if (i + 1 == active_slot) or (usage_cnt[i] >= 15) or ((step_i - last_used[i]) < t_prune)
            ]
            if len(keep) < len(learned_slots):
                total_pruned += len(learned_slots) - len(keep)
                new_active = 0 if active_slot == 0 else (keep.index(active_slot - 1) + 1)
                slot_ids = [0] + [slot_ids[i + 1] for i in keep]
                learned_slots = [learned_slots[i] for i in keep]
                learned_opts = [learned_opts[i] for i in keep]
                last_used = [last_used[i] for i in keep]
                usage_cnt = [usage_cnt[i] for i in keep]
                active_slot = new_active

    nmi_pre = float(normalized_mutual_info_score(ret_true, ret_pre_s)) if ret_true else 0.0
    nmi_post = float(normalized_mutual_info_score(ret_true, ret_post_s)) if ret_true else 0.0
    mem = measure_actual_runtime_bytes(learned_slots, learned_opts)
    return {
        "m_allocated_cum": int(total_created),
        "m_pruned": int(total_pruned),
        "m_final": int(1 + len(learned_slots)),
        "m_active_return": int(len(set(ret_post_s))),
        "batch_acc": float(all_correct / max(1, all_total)),
        "nmi_pre": nmi_pre,
        "nmi_post": nmi_post,
        "mean_evals": float(total_evals / max(1, len(encoded_stream))),
        "actual_kb": float(mem["total_persistent_bytes"] / 1024.0),
    }


def main() -> None:
    seeds = list(range(9601, 9609))
    k_effs = [2, 4, 6, 8]
    out: Dict[str, Any] = {
        "seeds": seeds, "K_effs": k_effs, "fixed_switches": 15, "fixed_batches": 960,
        "NoPrune": {f"Keff{ke}": [] for ke in k_effs},
        "WithPrune": {f"Keff{ke}": [] for ke in k_effs},
    }

    print(f"=== FINAL LIFECYCLE CLOSURE (Fixed 15 switches, Fixed T=960, seeds={seeds}) ===", flush=True)
    for seed in seeds:
        t0 = time.perf_counter()
        splits = make_strictly_disjoint_splits(seed + 61)
        backbone = pretrain_backbone(splits, seed + 61)
        for ke in k_effs:
            rng = np.random.default_rng(seed + 950 + ke * 41)
            chosen = [0] + rng.choice(DISTINCT_POOL[1:], size=ke - 1, replace=False).tolist()
            seq16 = build_exact_15_switch_order(chosen, rng)
            spec = [(int(r), 60, idx >= 8) for idx, r in enumerate(seq16)]
            enc, _ = encode_stream_from_spec(backbone, splits, spec, batch_size=16, seed=seed + ke)
            r_no = run_lifecycle(enc, seed=seed, use_pruning=False)
            r_pr = run_lifecycle(enc, seed=seed, use_pruning=True)
            r_no["seed"], r_no["K_eff"] = seed, ke
            r_pr["seed"], r_pr["K_eff"] = seed, ke
            out["NoPrune"][f"Keff{ke}"].append(r_no)
            out["WithPrune"][f"Keff{ke}"].append(r_pr)
        print(f"[Lifecycle s={seed} {time.perf_counter()-t0:.1f}s] done", flush=True)

    for mode in ["NoPrune", "WithPrune"]:
        print(f"\n=== {mode} (Fixed 15 switches, Fixed T=960, n=8) ===")
        all_k, all_m, all_acc, all_pre, all_post, all_kb, all_ev = [], [], [], [], [], [], []
        exact_tot = 0
        for ke in k_effs:
            recs = out[mode][f"Keff{ke}"]
            ms = [r["m_final"] for r in recs]
            ac = [r["batch_acc"]*100 for r in recs]
            pr = [r["nmi_pre"] for r in recs]
            po = [r["nmi_post"] for r in recs]
            kb = [r["actual_kb"] for r in recs]
            ev = [r["mean_evals"] for r in recs]
            ex = sum(m == ke for m in ms)
            exact_tot += ex
            print(f"  K_eff={ke}: m_final={np.mean(ms):.2f}±{np.std(ms,ddof=1):.2f} (exact={ex}/8, pruned={np.mean([r['m_pruned'] for r in recs]):.2f}) | Acc={np.mean(ac):.2f}% | NMI_pre={np.mean(pr):.3f} | NMI_post={np.mean(po):.3f} | KB={np.mean(kb):5.1f}")
            all_k.extend([ke]*8); all_m.extend(ms); all_acc.extend(ac); all_pre.extend(pr); all_post.extend(po); all_kb.extend(kb); all_ev.extend(ev)
        sl, ic, rv, pv, _ = stats.linregress(all_k, all_m)
        mae = np.mean(np.abs(np.array(all_m) - np.array(all_k)))
        print(f"  -> m_final = {sl:.3f}*K_eff + {ic:+.3f} (r={rv:.4f}, R^2={rv**2:.4f}) | MAE={mae:.3f} | Exact={exact_tot}/32 ({exact_tot/32*100:.1f}%) | Acc={np.mean(all_acc):.2f}% | NMI_pre={np.mean(all_pre):.3f} | KB={np.mean(all_kb):.1f}")

    # Paired tests WithPrune vs NoPrune across 8 seeds
    print("\n=== PAIRED TESTS: WithPrune vs NoPrune (n=8 seeds) ===")
    for lbl, fn in [
        ("MAE|m-K|", lambda r, k: abs(r["m_final"] - k)),
        ("Live_KB",  lambda r, k: r["actual_kb"]),
        ("Evals",    lambda r, k: r["mean_evals"]),
        ("Acc_pp",   lambda r, k: r["batch_acc"]*100),
        ("NMI_pre",  lambda r, k: r["nmi_pre"]),
    ]:
        v_pr = np.array([np.mean([fn(out["WithPrune"][f"Keff{k}"][i], k) for k in k_effs]) for i in range(8)])
        v_no = np.array([np.mean([fn(out["NoPrune"][f"Keff{k}"][i], k) for k in k_effs]) for i in range(8)])
        diff = v_pr - v_no
        wp = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
        print(f"  {lbl:9s}: Prune={v_pr.mean():.3f} vs NoPrune={v_no.mean():.3f} (diff={diff.mean():+.3f}, t_p={stats.ttest_rel(v_pr,v_no).pvalue:.4g}, w_p={wp:.4g})")

    out_path = "results_v3/final_lifecycle_stable_ids.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved lifecycle closure results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
