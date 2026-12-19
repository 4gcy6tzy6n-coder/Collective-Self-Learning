"""Follow-up P0 controls. Run from project root: python3 -m metaphase_v3.exp_p0_review
The four model comparisons share training batches. Each seed has its own CPU worker.
"""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import torch
import numpy as np
from torch.nn import functional as F
from metaphase_v3.exp_dynamic_transformer_p0_knockout import (
    make_separated_nonadjacent_regimes, StrictlyCausalMetaPhaseTransformer, set_seed
)

OUT = Path("results_v3/p0_review")
STAGES = (("A",320), ("B",120), ("C",120), ("A",60))


def update(model,opt,x,y):
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model.forward_with_rep(x)[0],y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
    opt.step()
    return loss.item()


@torch.no_grad()
def score(model, sets, fast, hidden=False, heads=None):
    out={}
    for tag,(_,_,x,y,novel) in sets.items():
        if hidden:
            x=x.clone()
            x[:,0]=28
        logits,rep,_=model.forward_with_rep(x,use_fast=fast)
        if heads is not None:
            logits=rep@heads[x[0,0].item()].T
        right=(logits.argmax(1)==y).float()
        out[tag]=[right.mean().item(),right[novel].mean().item()]
    return out


def replay(base, optimizer, data, batches, capacity, seed):
    # First 320 calls use exactly the same batches and AdamW state.
    model,opt=deepcopy((base,optimizer))
    assert opt.param_groups[0]['params'][0] is next(model.parameters())
    rng=np.random.default_rng(seed+777)
    buf=torch.empty(capacity,8,dtype=torch.uint8)
    seen=0
    result={}
    for step,(x,y) in enumerate(batches,1):
        for item in range(4):
            seen+=1
            j=seen-1 if seen<=capacity else int(rng.integers(0,seen))
            if j<capacity:
                buf[j,:7]=x[item]
                buf[j,7]=y[item]
        if step<=320:
            continue
        r=buf[rng.choice(capacity,32,replace=False)].long()
        update(model,opt,torch.cat((x,r[:,:7])),torch.cat((y,r[:,7])))
        if step in (560,620):
            result[str(step)]=score(model,data,False)
    return result


@torch.no_grad()
def auto(base, data, batches, mode, trigger):
    model=deepcopy(base)
    n=0
    events=[]
    result={}
    routes=[]
    heads={}
    for step,(x,y) in enumerate(batches[trigger-1:],trigger):
        if mode=='hidden':
            x=x.clone()
            x[:,0]=28
        logits,rep,ctx=model.forward_with_rep(x,use_fast=True)
        key=ctx.mean(0)
        key=key/(key.norm()+1.e-6)
        if step==trigger:
            model.fast_keys[0].copy_(key)
            model.fast_counts[0]=1.
            n=1
        norm=model.fast_keys[:n]/(model.fast_keys[:n].norm(dim=-1,keepdim=True)+1.e-6)
        sim=norm@key
        idx=int(sim.argmax())
        if sim.max()<.85 and (mode=='novelty_only' or F.cross_entropy(logits,y)>.65) and n<model.max_slots:
            idx=n
            n+=1
            model.fast_keys[idx].copy_(key)
            model.fast_counts[idx]=1.
            events.append(step)
        else:
            model.fast_keys[idx].mul_(.96).add_(key,alpha=.04)
        routes.append(idx)
        err=F.one_hot(y,8).float()-logits.softmax(1)
        model.fast_W[idx].mul_(.992).add_(err.T@rep/len(x),alpha=1.35).clamp_(-5,5)
        model.fast_counts[idx]+=1
        if mode=='auto':
            # Task-aware linear softmax heads on the identical frozen representation.
            token=int(x[0,0])
            W=heads.setdefault(token,torch.zeros(8,64))
            residual=F.one_hot(y,8).float()-(rep@W.T).softmax(1)
            W.add_(residual.T@rep/len(x),alpha=1.35)
        if step in (320,440,560,620):
            result[str(step)]=score(model,data,True,mode=='hidden')
            if mode=='auto' and step>=560:
                result['linear'+str(step)]=score(model,data,False,heads=heads)
    result.update(new_slot_steps=events,slots=n,return_slots=sorted(set(routes[-60:])))
    return result


def one_seed(seed):
    torch.set_num_threads(1)
    target=OUT/f'{seed}.json'
    if target.exists():
        return
    sets={}
    row={'seed':seed,'overlap':{}}
    for label,(x,y,t,u) in make_separated_nonadjacent_regimes(seed=seed+2000).items():
        train=set(map(tuple,x.tolist()))
        novel=torch.tensor([tuple(v) not in train for v in t.tolist()])
        sets[label]=x,y,t,u,novel
        row['overlap'][label]=int((~novel).sum())
    set_seed(seed)
    model=StrictlyCausalMetaPhaseTransformer()
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.0001)
    batches=[]
    for tag,count in STAGES:
        x,y=sets[tag][:2]
        for _ in range(count):
            idx=torch.randint(len(x),(128,))
            batches.append((x[idx],y[idx]))
    ema=2.1
    for step,(x,y) in enumerate(batches[:320],1):
        if step>=260 and ema<.25 and 'auto' not in row:
            row['trigger']=step
            for mode in ('auto','novelty_only','hidden'):
                row[mode]=auto(model,sets,batches,mode,step)
        ema=.94*ema+.06*update(model,opt,x,y)
    assert 'auto' in row, 'trigger did not occur during A'
    row['initial']=score(model,sets,False)['A']
    for cap in (123,864):
        row[f'replay{cap}']=replay(model,opt,sets,batches,cap,seed)
    tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps(row,indent=2))
    tmp.replace(target)
    print(seed,row['auto']['new_slot_steps'],row['initial'],flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(one_seed,range(800,808)))
