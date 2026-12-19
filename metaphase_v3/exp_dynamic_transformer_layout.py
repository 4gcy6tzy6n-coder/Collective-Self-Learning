"""Additional tests for local adjacency dependence, task-aware readouts, and prefix invariance."""
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from metaphase_v3.exp_dynamic_transformer_controls import (
    evaluate, make_model, make_nonstationary_seq_regimes, run, set_seed,
)

OUT = Path('results_v3/dynamic_transformer_layout.json')


def separate_pairs(sets):
    # Invertible permutation. Still 4 ordered keys and their 4 ordered values.
    order = [0, 1, 3, 5, 7, 2, 4, 6, 8, 9]
    return [(x[:, order], y, t[:, order], u) for x,y,t,u in sets]


def readout(seed, sets):
    # No fast memory, trainable mixing, or B/C backprop. Uses visible regime token.
    set_seed(seed)
    model = make_model('fixed_mix')
    opt = torch.optim.AdamW([p for n,p in model.named_parameters() if 'mix_logit' not in n],
                            lr=.003, weight_decay=.0001)
    x, y = sets[0][:2]
    for _ in range(120):
        ix = torch.randint(len(x), (64,))
        model.zero_grad(set_to_none=True)
        logits = model.forward_with_rep(x[ix])[0]
        F.cross_entropy(logits, y[ix]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
        opt.step()
    with torch.no_grad():
        heads = []
        for x, y, _, _ in sets:
            rep = model.forward_with_rep(x)[1].double()
            heads.append(torch.linalg.solve(rep.T @ rep + .01*torch.eye(rep.size(1)),
                                             rep.T @ F.one_hot(y, 8).double()))
        return evaluate(model, sets, False, heads)


def lookup(sets):
    # Task-specific positive control. Uses format and observed labels, never the label transforms.
    def extract(x):
        key, value = x[:,1:9:2], x[:,2:9:2]
        return value[key == x[:,-1:]]
    out = []
    table = torch.zeros(32,8,8)
    for x,y,t,u in sets:
        table.index_put_((x[:,0], extract(x), y), torch.ones(len(y)), accumulate=True)
        assert (table[x[0,0]].sum(1)>0).all()
        out.append((table[t[:,0],extract(t)].argmax(1)==u).float().mean().item())
    return out


def main(seeds=range(700,710)):
    torch.set_num_threads(1)
    rows = json.loads(OUT.read_text()) if OUT.exists() else {}
    for seed in seeds:
        sets = list(make_nonstationary_seq_regimes(seed=seed+1000).values())
        if str(seed) in rows:
            continue
        x = sets[0][0][:32]
        shifted = x.clone()
        shifted[:,5:] = shifted.flip(0)[:,5:]
        prefix = {}
        for mode in ('replica', 'causal'):
            set_seed(seed)
            model = make_model(mode)
            with torch.no_grad():
                prefix[mode] = (model.encode(x)[1]-model.encode(shifted)[1]).abs().max().item()
        assert prefix['causal'] < 1e-5 and prefix['replica'] > 1e-5
        row = {'prefix_max_error':prefix, 'lookup':lookup(sets), 'plain_heads':readout(seed,sets)}
        alt = separate_pairs(sets)
        for mode in ('replica','no_conv'):
            row[mode] = run(seed, alt, mode)['trace'][-1]
        rows[str(seed)] = row
        tmp = OUT.with_suffix('.tmp')
        tmp.write_text(json.dumps(rows,indent=2))
        tmp.replace(OUT)
        print(seed,row,flush=True)


if __name__ == '__main__':
    main()
