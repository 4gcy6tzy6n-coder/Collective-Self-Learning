"""Exploratory controls. From project root: python3 -m metaphase_v3.exp_dynamic_transformer_controls
Uses original seeded generator, model and optimizers. No mutation of original files.
"""
import json
from pathlib import Path
from copy import deepcopy
import torch
from torch.nn import functional as F
from metaphase_v3.exp_dynamic_transformer_paradigm import (
    CausalTransformerModel, make_nonstationary_seq_regimes, set_seed,
)

OUT = Path("results_v3/dynamic_transformer_controls.json")
MODES = ("replica", "fixed_mix", "no_conv", "causal", "no_id", "matched_ft", "replay")


def make_model(mode):
    model = CausalTransformerModel(dynamic_mode=True)
    for block in model.blocks:
        if mode == "no_conv":
            block.dynamic_gate = False
        if mode == "causal":
            mask = torch.ones(10, 10, dtype=torch.bool).triu(1)
            def mask_future(module, args, kwargs):
                kwargs["attn_mask"] = mask
                return args, kwargs
            block.attn.register_forward_pre_hook(mask_future, with_kwargs=True)
            block.local_conv.padding = (0,)
            block.local_conv.register_forward_pre_hook(lambda module, args: (F.pad(args[0], (2, 0)),))
    return model


@torch.no_grad()
def write(model, slot, features, context, error):
    key = context.mean(0)
    if model.fast_counts[slot] == 0:
        model.fast_keys[slot].copy_(key)
    else:
        model.fast_keys[slot].mul_(.95).add_(key, alpha=.05)
    model.fast_W[slot].mul_(.992).add_(error.T @ features / len(features), alpha=1.4).clamp_(-5, 5)
    model.fast_counts[slot] += 1


@torch.no_grad()
def evaluate(model, sets, fast, heads=None):
    scores = []
    for i, (_, _, x, y) in enumerate(sets):
        logits, rep, _ = model.forward_with_rep(x, use_fast=fast)
        if heads is not None:
            logits = rep.double() @ heads[i]
        scores.append((logits.argmax(1) == y).float().mean().item())
    return scores


def run(seed, sets, mode):
    set_seed(seed)
    model = make_model(mode)
    gates = [b.mix_logit for b in model.blocks]
    opt = torch.optim.AdamW([p for n,p in model.named_parameters() if 'mix_logit' not in n],
                            lr=.003, weight_decay=.0001)
    gate_opt = torch.optim.SGD(gates, lr=.05, momentum=.5)
    fast = mode not in ('matched_ft', 'replay')
    if mode == 'no_id':
        sets = deepcopy(sets)
        for x, _, test, _ in sets:
            x[:,0] = test[:,0] = 28
    trace, heads = [], []
    for stage, (x,y,_,_) in enumerate(sets):
        if mode == "replay":
            # Full replay upper control: one 64-example batch from all seen data per step.
            x,y = [torch.cat([s[j] for s in sets[:stage+1]]) for j in range(2)]
        for step in range(120):
            ix = torch.randint(len(x), (64,))
            adapt = stage == 0 or not fast
            with torch.set_grad_enabled(adapt):
                logits, rep, ctx = model.forward_with_rep(x[ix], use_fast=fast)
                if adapt:
                    opt.zero_grad(set_to_none=True)
                    gate_opt.zero_grad(set_to_none=True)
                    F.cross_entropy(logits, y[ix]).backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
                    opt.step()
                    if mode != 'fixed_mix' and norm < 1.8:
                        gate_opt.step()
            if fast:
                write(model, stage, rep.detach(), ctx.detach(),
                      F.one_hot(y[ix], 8).float() - logits.detach().softmax(1))
        trace.append(evaluate(model, sets[:stage+1], fast))
        if mode == "replica":
            # Same A encoder. A task-aware head per stage, fit from that stage's training data only.
            with torch.no_grad():
                rep = model.forward_with_rep(x)[1].double()
                heads.append(torch.linalg.solve(rep.T @ rep + .01*torch.eye(rep.size(1)),
                                                 rep.T @ F.one_hot(y, 8).double()))
    result = dict(trace=trace, gates=[p.sigmoid().item() for p in gates])
    if mode == 'replica':
        result['ridge_heads'] = evaluate(model, sets, False, heads)
        result['fast_off'] = evaluate(model, sets, False)
        with torch.no_grad():
            model.fast_W.copy_(model.fast_W.roll(1,0))
        result['permuted_values'] = evaluate(model, sets, True)
    return result


def main(seeds=range(700,710)):
    torch.set_num_threads(1)
    rows = json.loads(OUT.read_text()) if OUT.exists() else {}
    for seed in seeds:
        sets = list(make_nonstationary_seq_regimes(seed=seed+1000).values())
        row = rows.setdefault(str(seed), {})
        row["exact_train_test_overlap"] = [len(set(map(tuple,x.tolist())) & set(map(tuple,t.tolist()))) for x,_,t,_ in sets]
        for mode in MODES:
            if mode not in row:
                row[mode] = run(seed, sets, mode)
                tmp = OUT.with_suffix(".tmp")
                tmp.write_text(json.dumps(rows, indent=2))
                tmp.replace(OUT)
                print(seed, mode, sum(row[mode]['trace'][-1])/3, flush=True)


if __name__ == "__main__":
    main()
