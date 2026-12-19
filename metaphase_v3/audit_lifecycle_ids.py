"""Trace the original runner without altering its predictions or policy."""
from pathlib import Path
import json
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import torch
import numpy as np
from metaphase_v3 import exp_final_lifecycle_closure as e

ROOT=Path(__file__).resolve().parents[1]/'results_v3'
ARCH=json.loads((ROOT/'final_lifecycle_closure.json').read_text())

def trace(enc,seed):
    # Every learned adapter is evaluated once in routing. An optional extra
    # first no-grad call is the predictive adapter. Only the selected adapter
    # has a gradient-enabled forward, and no such call implies slot zero.
    frames={id(x):[[],0] for _,_,_,x,_ in enc}
    assert len(frames)==len(enc)
    factory=e.make_coupled_slot
    def record(slot_id,*args,**kwargs):
        s=factory(slot_id,*args,**kwargs)
        def hook(module,inputs):
            f=frames[id(inputs[0])]
            if torch.is_grad_enabled():
                assert f[1]==0
                f[1]=slot_id
            else:
                f[0].append(slot_id)
        s.register_forward_pre_hook(hook)
        return s
    with patch.object(e,'make_coupled_slot',record):
        rec=e.run_lifecycle(enc,seed,True)
    pre=[];post=[];labels=[];positions=[];previous=0;deleted=[]
    last=set()
    for t,(r,ret,_,x,_) in enumerate(enc):
        calls,selected=frames[id(x)]
        if previous:
            assert calls[0]==previous
        ids=calls[int(previous>0):]
        assert ids==sorted(set(ids))
        if last-set(ids):
            deleted.append([t,sorted(last-set(ids))])
        last=set(ids)|({selected} if selected else set())
        if ret:
            labels.append(r);pre.append(previous);post.append(selected)
            positions.append(ids.index(previous)+1 if previous else 0)
        previous=selected
    f=e.normalized_mutual_info_score
    assert np.isclose(rec['nmi_pre'],f(labels,positions))
    assert rec['m_allocated_cum']-rec['m_pruned']==rec['m_final']
    rec.update(stable_pre=float(f(labels,pre)),stable_post=float(f(labels,post)),
               stable_active=len(set(post)),deletions=deleted)
    return rec

def run(seed):
    torch.set_num_threads(1)
    splits=e.make_strictly_disjoint_splits(seed+61)
    assert len(np.unique(np.concatenate([v[0] for v in splits.values()]),axis=0))==7168
    bb=e.pretrain_backbone(splits,seed+61)
    out=[]
    for k in ARCH['K_effs']:
        rng=np.random.default_rng(seed+950+k*41)
        chosen=[0]+rng.choice(e.DISTINCT_POOL[1:],size=k-1,replace=False).tolist()
        seq=e.build_exact_15_switch_order(chosen,rng)
        assert sum(a!=b for a,b in zip(seq,seq[1:]))==15
        enc,_=e.encode_stream_from_spec(bb,splits,[(r,60,i>=8) for i,r in enumerate(seq)],16,seed+k)
        assert len(enc)==960
        out.append(dict(seed=seed,k=k,seq=seq,prune=trace(enc,seed),control=e.run_lifecycle(enc,seed,False)))
    return out

if __name__=='__main__':
    rows=[]
    with ProcessPoolExecutor(3) as pool:
        for group in pool.map(run,ARCH['seeds']):
            rows.extend(group)
            (ROOT/'lifecycle_id_review.json').write_text(json.dumps(rows,indent=2))
            print(group[0]['seed'],flush=True)
