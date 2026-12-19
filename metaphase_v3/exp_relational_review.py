"""Post hoc paired CPU controls. Run python3 -m metaphase_v3.exp_relational_review."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import copy
import json
import numpy as np
import torch
from torch.nn import functional as F
from scipy import stats
from metaphase_v3.exp_relational_hidden_rule_knockout import (
    set_seed, RelationalCausalTransformer, make_relational_hidden_regimes)

OUT = Path(__file__).resolve().parents[1]/'results_v3'/'relational_review.json'


def stream(seed):
    rng = np.random.default_rng(seed+9999)
    return list(zip('ABCBAC',[320,*rng.integers(140,190,2).tolist(),*rng.integers(80,120,3).tolist()]))


class Policy:
    def __init__(self, slots, mode):
        self.mode = mode
        self.slots = copy.deepcopy(slots)
        self.opts = [torch.optim.AdamW(s.parameters(),lr=.015,weight_decay=.0001) for s in self.slots]
        self.k = self.cool = self.streak = 0
        self.n = 5 if mode.startswith('fixed') else 1
        self.spawn = []

    def predict(self, base, d):
        self.z = [base+s(d) for s in self.slots[:self.n]]
        return self.z[self.k].detach().argmax(1)

    def train(self, base, d, y, t):
        self.cool = max(0,self.cool-1)
        losses = [F.cross_entropy(z,y) for z in self.z]
        vals = [l.item() for l in losses]
        best = int(np.argmin(vals))
        if self.mode == 'fixed_acc':
            self.k = int(np.argmax([(z.detach().argmax(1)==y).sum().item() for z in self.z]))
        elif self.mode == 'fixed_ce' or vals[best]<.70:
            self.k, self.streak = best, 0
        elif not self.cool:
            self.streak += 1
            cap = 3 if self.mode=='cap3' else 5
            if self.streak>=3 and self.n<cap:
                self.k, self.n, self.streak = self.n, self.n+1, 0
                self.cool = 0 if self.mode=='no_pause' else 110
                self.spawn.append(t)
                losses.append(F.cross_entropy(base+self.slots[self.k](d),y))
        opt = self.opts[self.k]
        opt.zero_grad(set_to_none=True)
        losses[self.k].backward()
        torch.nn.utils.clip_grad_norm_(self.slots[self.k].parameters(),2.)
        opt.step()


def run(seed):
    torch.set_num_threads(1)
    data = make_relational_hidden_regimes(seed=seed+5000)
    set_seed(seed)
    model = RelationalCausalTransformer()
    params = [p for n,p in model.named_parameters() if 'dend_slots' not in n]
    opt = torch.optim.AdamW(params,lr=.0045,weight_decay=.0001)
    policies = {m:Policy(model.dend_slots,m) for m in ('original','fixed_ce','fixed_acc','no_pause','cap3')}
    scores = {m:[[] for _ in range(6)] for m in [*policies,'modular_probe']}
    # Structured diagnostic with privileged feature design, independent of Transformer.
    a,b = torch.arange(8).repeat_interleave(8),torch.arange(8).repeat(8)
    chosen = 0
    t,ema,freeze = 0,2.1,None
    for i,(key,n) in enumerate(stream(seed)):
        x0,y0=data[key]
        for _ in range(n):
            t+=1
            idx = torch.randint(0,len(x0),(16 if i else 128,))
            x,y=x0[idx],y0[idx]
            match=x[:,0]==x[:,5]
            u,v=torch.where(match,x[:,3],x[:,4]),torch.where(match,x[:,4],x[:,3])
            candidates=(a[:,None]*u+b[:,None]*v)%8
            scores['modular_probe'][i].append((candidates[chosen]==y).float().mean().item())
            chosen=int((candidates==y).sum(1).argmax())
            if freeze is None and t>=260 and ema<.25:
                freeze=t
                model.requires_grad_(False)
            q,d=model.encode(x)
            base=model.head(q)
            if freeze is None:
                assert i==0
                opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(base,y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,2.)
                opt.step()
                ema=.94*ema+.06*loss.item()
                continue
            predictions={m:p.predict(base,d) for m,p in policies.items()}
            for m,p in policies.items():
                scores[m][i].append((predictions[m]==y).float().mean().item())
                p.train(base,d,y,t)
    rows={}
    for m,s in scores.items():
        rows[m]=dict(macro=np.mean([np.mean(z) for z in s[1:]]),micro=np.mean(sum(s[1:],[])),
                     recall=np.mean([z[:10] for z in s[3:]]),first10=[z[:10] for z in s[3:]],
                     spawn=policies[m].spawn if m in policies else [])
    return dict(seed=seed,freeze=freeze,stream=stream(seed),rows=rows)


if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        runs=list(pool.map(run,range(1100,1108)))
    summary={}
    for m in runs[0]['rows']:
        summary[m]={}
        for metric in ('macro','micro','recall'):
            x=np.array([r['rows'][m][metric] for r in runs])
            d=x-np.array([r['rows']['original'][metric] for r in runs])
            summary[m][metric]=dict(mean=x.mean(),delta=d.mean(),wins=int(sum(d>0)),
                                    wilcoxon=stats.wilcoxon(d).pvalue if d.any() else None)
    OUT.write_text(json.dumps(dict(summary=summary,runs=runs),indent=2))
    print(summary)
