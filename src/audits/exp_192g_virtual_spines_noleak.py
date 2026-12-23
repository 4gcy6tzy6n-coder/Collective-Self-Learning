#!/usr/bin/env python3
"""
Strict Zero-Leakage Prequential Virtual-Spine Continual Learning Re-Audit
Fixes the label-leakage bug caught in independent audit:
  - At every step t, the model MUST predict y_hat_t BEFORE seeing true label yt!
  - Routing at prediction time uses ONLY past EMA losses (ema_loss[s] updated strictly from steps <= t-1)
    — ZERO access to yt during prediction!
  - Prediction accuracy (y_hat_t == yt) is logged FIRST.
  - ONLY AFTER prediction is scored, yt is revealed to evaluate the counterfactual virtual-spine
    creation rule D_t = min_s L_t(s) - L_virtual,t > b0 + gamma * ln(1 + m_t), update the selected
    slot's weights, and update past EMA losses for step t+1.

Runs on all saved extracted_*.npz hidden states in /mnt/workspace and writes strict RFC 8259 JSON to
/mnt/workspace/exp_192g_virtual_spines_noleak.json.
"""
import os, glob, json, time
import numpy as np
import torch
import torch.nn.functional as F

WORK_DIR = "/mnt/workspace"
OUT_PATH = os.path.join(WORK_DIR, "exp_192g_virtual_spines_noleak.json")


def run_prequential_virtual_spines(H, y):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H_t = torch.tensor(H, dtype=torch.float32, device=device)
    H_t = torch.clamp((H_t - H_t.mean(0, keepdim=True)) / (H_t.std(0, keepdim=True) + 1e-5), -5.0, 5.0)
    y_t = torch.tensor(y, dtype=torch.long, device=device)
    D = H.shape[1]
    phases = [0, 1, 2, 0, 1]  # 5 phases, 60 steps each; return phases = phases 3 & 4
    res = {k: {"online_acc": [], "return_acc": [], "slots": [], "evals": []}
           for k in ["Static", "SingleSlot_FT", "Fixed_8_Prequential", "VirtualSpines_FE_Prequential"]}

    for seed in range(5):
        torch.manual_seed(300 + seed)
        rng = np.random.default_rng(300 + seed)
        sx, sy, sp = [], [], []
        for p_idx, reg in enumerate(phases):
            idx = rng.choice(len(H), size=60, replace=False)
            sx.append(H_t[idx]); sy.append((y_t[idx] + reg) % 3); sp.extend([p_idx] * 60)
        X_s, Y_s = torch.cat(sx, dim=0), torch.cat(sy, dim=0)
        is_ret = np.array(sp) >= 3

        # 1. Static (trained on first 30 steps of phase 0 only, then frozen)
        w_st = torch.zeros(D, 3, device=device)
        for t in range(30):
            x, yt = X_s[t:t + 1], Y_s[t:t + 1]
            pr = F.softmax(x @ w_st, dim=1); pr[0, yt] -= 1.0
            w_st -= 0.01 * (x.T @ pr)
        pst = (X_s @ w_st).argmax(dim=1)
        res["Static"]["online_acc"].append(float((pst == Y_s).float().mean().item() * 100))
        res["Static"]["return_acc"].append(float((pst[is_ret] == Y_s[is_ret]).float().mean().item() * 100))
        res["Static"]["slots"].append(1.0); res["Static"]["evals"].append(1.0)

        # 2. Single-Slot Continual FT (strictly prequential: predict -> reveal -> update)
        w_ft = torch.zeros(D, 3, device=device)
        cft = []
        for t in range(len(X_s)):
            x, yt = X_s[t:t + 1], Y_s[t:t + 1]
            lg = x @ w_ft
            cft.append(float((lg.argmax(dim=1) == yt).item()))  # PREDICT BEFORE UPDATE
            pr = F.softmax(lg, dim=1); pr[0, yt] -= 1.0
            w_ft -= 0.02 * (x.T @ pr)
        cft = np.array(cft)
        res["SingleSlot_FT"]["online_acc"].append(float(cft.mean() * 100))
        res["SingleSlot_FT"]["return_acc"].append(float(cft[is_ret].mean() * 100))
        res["SingleSlot_FT"]["slots"].append(1.0); res["SingleSlot_FT"]["evals"].append(1.0)

        # 3 & 4. Strict Prequential Multi-Slot (Fixed_8 vs VirtualSpines_FE)
        # ZERO label leakage: prediction uses slot with lowest PAST EMA loss (from steps <= t-1)!
        for name, max_s, b0, gc_w in [
            ("Fixed_8_Prequential", 8, 0.0, 0.0),
            ("VirtualSpines_FE_Prequential", 8, 0.35, 0.12),
        ]:
            n_init = max_s if name == "Fixed_8_Prequential" else 1
            slots = [torch.zeros(D, 3, device=device) for _ in range(n_init)]
            ema_losses = [float(np.log(3.0)) for _ in range(n_init)]
            corr, evs = [], []

            for t in range(len(X_s)):
                x, yt = X_s[t:t + 1], Y_s[t:t + 1]

                # STEP A: PREDICT STRICTLY BEFORE SEEING yt (route via past EMA loss only!)
                pred_slot = int(np.argmin(ema_losses))
                pred_logit = x @ slots[pred_slot]
                corr.append(float((pred_logit.argmax(dim=1) == yt).item()))

                # STEP B: REVEAL yt, evaluate all active slots, update EMA & counterfactual creation
                losses = [float(F.cross_entropy(x @ w, yt).item()) for w in slots]
                evs.append(len(slots))
                for s_i in range(len(slots)):
                    ema_losses[s_i] = 0.70 * ema_losses[s_i] + 0.30 * losses[s_i]

                bi = int(np.argmin(losses))
                if (
                    name == "VirtualSpines_FE_Prequential"
                    and len(slots) < max_s
                    and (losses[bi] - float(np.log(3.0))) > (b0 + gc_w * float(np.log(1.0 + len(slots))))
                ):
                    slots.append(torch.zeros(D, 3, device=device))
                    ema_losses.append(float(np.log(3.0)) * 0.9)
                    act = len(slots) - 1
                else:
                    act = bi

                # STEP C: Update active slot weights
                lg_act = x @ slots[act]
                pr = F.softmax(lg_act, dim=1); pr[0, yt] -= 1.0
                slots[act] -= 0.025 * (x.T @ pr)

            corr = np.array(corr)
            res[name]["online_acc"].append(float(corr.mean() * 100))
            res[name]["return_acc"].append(float(corr[is_ret].mean() * 100))
            res[name]["slots"].append(float(len(slots)))
            res[name]["evals"].append(float(np.mean(evs)))

    summary = {k: {m: round(float(np.mean(a)), 2) for m, a in v.items()} for k, v in res.items()}
    summary["mem_reduction_vs_fixed8_pct"] = round(
        100.0 * (1.0 - summary["VirtualSpines_FE_Prequential"]["slots"] / summary["Fixed_8_Prequential"]["slots"]), 1
    )
    summary["eval_reduction_vs_fixed8_pct"] = round(
        100.0 * (1.0 - summary["VirtualSpines_FE_Prequential"]["evals"] / summary["Fixed_8_Prequential"]["evals"]), 1
    )
    return summary


def main():
    t0 = time.time()
    out = {
        "protocol": "strict_prequential_zero_label_leakage",
        "routing_rule": "argmin_past_ema_loss_before_label_reveal",
        "models": {},
    }
    for npz_p in sorted(glob.glob(os.path.join(WORK_DIR, "extracted_*.npz"))):
        if os.path.getsize(npz_p) < 1024:
            continue
        tag = os.path.basename(npz_p).replace("extracted_", "").replace(".npz", "")
        d = np.load(npz_p)
        s = run_prequential_virtual_spines(d["H"], d["y"])
        out["models"][tag] = s
        print(
            f"[NoLeak VS {tag}] Static={s['Static']['return_acc']}% | FT={s['SingleSlot_FT']['return_acc']}% | "
            f"Fixed8={s['Fixed_8_Prequential']['return_acc']}% | VS={s['VirtualSpines_FE_Prequential']['return_acc']}% "
            f"(slots={s['VirtualSpines_FE_Prequential']['slots']}, -{s['mem_reduction_vs_fixed8_pct']}% mem, -{s['eval_reduction_vs_fixed8_pct']}% evals)",
            flush=True,
        )
    out["elapsed_sec"] = round(time.time() - t0, 1)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    print(f"[NoLeak VS DONE] Saved {OUT_PATH} ({len(out['models'])} models) in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
