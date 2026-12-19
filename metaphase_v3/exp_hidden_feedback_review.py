"""Exploratory CPU controls. Run python3 -m metaphase_v3.exp_hidden_feedback_review."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
from scipy import stats
from metaphase_v3.exp_hidden_regime_surprise_discovery import (
    HiddenRegimeTransformer, make_hidden_regime_stream, set_seed)

OUT = Path(__file__).resolve().parents[1] / 'results_v3' / 'hidden_feedback_review.json'
STREAM = [('A',320),('B',120),('C',120),('A',80),('B',80)]


class Slots:
    def __init__(self, cap, cooldown=0):
        self.w = torch.zeros(cap,8,64)
        self.active = self.streak = 0
        self.spawn = [0]
        self.cooldown = cooldown

    def predict(self, base, h):
        self.base = base
        self.logits = torch.stack([base + 2.5 * F.linear(h,w) for w in self.w[:len(self.spawn)]])
        return self.logits[self.active].argmax(1)

    def update(self, h, y, step):
        if len(self.w)>1:
            loss, k = torch.stack([F.cross_entropy(z,y) for z in self.logits]).min(0)
            if loss < .65:
                self.active, self.streak = int(k), 0
            elif step - self.spawn[-1] > self.cooldown:
                self.streak += 1
                if self.streak >= 2 and len(self.spawn)<len(self.w):
                    self.active, self.streak = len(self.spawn), 0
                    self.spawn.append(step)
        # Newly created slots have zero weights
        z = self.logits[self.active] if self.active<len(self.logits) else self.base
        err = F.one_hot(y,8).float() - z.softmax(-1)
        self.w[self.active].mul_(.992).add_(err.T @ h / len(y),alpha=1.45).clamp_(-5,5)


def run(seed):
    torch.set_num_threads(1)
    regimes = make_hidden_regime_stream(seed=seed+3000)
    set_seed(seed)
    model = HiddenRegimeTransformer()
    opt = torch.optim.AdamW(model.parameters(),lr=.0045,weight_decay=.0001)
    slots = {'original':Slots(5),'single':Slots(1),'cooldown32':Slots(5,32)}
    scores = {name: [[] for _ in STREAM] for name in [*slots,'last_batch_map']}
    mapping = torch.arange(8)
    ema, t, frozen = 2.1, 0, None
    for i,(name,n) in enumerate(STREAM):
        x,y = regimes[name]
        for _ in range(n):
            t += 1
            idx = torch.randint(0,len(x),(128,))
            xb,yb = x[idx],y[idx]
            if frozen is None and t>=260 and ema<.25:
                frozen=t
                model.requires_grad_(False)
            if frozen is None:
                assert i==0
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model.head(model.encode(xb)),yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                opt.step()
                ema=.94*ema+.06*loss.item()
                continue
            rep=model.encode(xb)
            base=model.head(rep)
            h=rep/(rep.norm(dim=-1,keepdim=True)+1e-5)
            a=base.argmax(1)
            pred={k:s.predict(base,h) for k,s in slots.items()}
            pred['last_batch_map']=mapping[a]
            for k,p in pred.items():
                scores[k][i].append((p==yb).float().mean().item())
            for s in slots.values():
                s.update(h,yb,t)
            counts=torch.bincount(8*a+yb,minlength=64).view(8,8)
            mapping=torch.where(counts.sum(1)>0,counts.argmax(1),mapping)
    rows={}
    for k,v in scores.items():
        rows[k]=dict(macro=np.mean([np.mean(z) for z in v[1:]]),
                     micro=np.mean(sum(v[1:],[])),A5=v[3][:5],B5=v[4][:5],
                     spawn=slots[k].spawn[1:] if k in slots else [])
    return dict(seed=seed,freeze=frozen,rows=rows)


if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        runs=list(pool.map(run,range(900,908)))
    means={}
    for k in runs[0]['rows']:
        means[k]={m:np.mean([r['rows'][k][m] for r in runs],axis=0).tolist()
                  for m in ('macro','micro','A5','B5')}
        d=np.array([r['rows'][k]['macro']-r['rows']['original']['macro'] for r in runs])
        if d.any():
            means[k].update(delta=d.mean(),wins=int(sum(d>0)),wilcoxon=stats.wilcoxon(d).pvalue)
    OUT.write_text(json.dumps(dict(runs=runs,means=means),indent=2))
    print(means)
