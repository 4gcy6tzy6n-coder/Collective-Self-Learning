"""Exploratory timing and repeated-return checks. Run as a module."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,math
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import normalized_mutual_info_score as nmi
from sklearn.metrics.cluster import contingency_matrix
from scipy.optimize import linear_sum_assignment
from metaphase_v3 import exp_theorem8_complexity_recovery as e

OUT=Path(__file__).resolve().parents[1]/'results_v3'/'t8_route_audit.json'

def metrics(r,s):
    mat=contingency_matrix(r,s)
    idx=linear_sum_assignment(-mat)
    return dict(nmi=float(nmi(r,s)),purity=e.compute_purity(r,s),
                one_to_one=float(mat[idx].sum()/len(r)),active=len(set(s)))

def run(seed):
    torch.set_num_threads(1)
    splits=e.make_strictly_disjoint_splits(seed+41)
    assert len(np.unique(np.concatenate([v[0] for v in splits.values()]),axis=0))==7168
    bb=e.pretrain_backbone(splits,seed+41)
    rows=[]
    for K in (2,4,6,8,10):
        rng=np.random.default_rng(seed+800+K*23)
        order=rng.permutation(np.arange(1,K)).tolist()
        ret=rng.permutation(np.arange(K)).tolist()
        if ret[0]==order[-1]:ret=ret[1:]+ret[:1]
        spec=[(r,int(rng.integers(50,95)),False) for r in order]
        for cycle in range(3):
            if cycle:
                ret=rng.permutation(K).tolist()
                if ret[0]==spec[-1][0]:ret=ret[1:]+ret[:1]
            spec.extend((r,int(rng.integers(50,95)),True) for r in ret)
        enc,_=e.encode_stream_from_spec(bb,splits,spec,16,seed+K)
        slots=[]; opts=[]
        def add():
            slots.append(e.make_coupled_slot(len(slots),seed))
            opts.append(torch.optim.AdamW(slots[-1].parameters(),lr=.02,weight_decay=1e-4))
        add()
        cur=0; seen={0}; first=[]; start=0; times=[]; correct=0
        for cycle in range(4):
            pre=[]; post=[]; labels=[]; gaps=[]
            end=sum(n for _,n,_ in spec[:K-1+cycle*K])
            for rid,isret,base,x,y in enc[start:end]:
                pre.append(cur);labels.append(rid)
                with torch.no_grad():
                    logits=[base+s(x) for s in slots]
                    correct+=int((logits[cur].argmax(-1)==y).sum())
                    losses=[float(F.cross_entropy(z,y)) for z in logits]
                    cur=int(np.argmin(losses))
                    adv=losses[cur]-float(F.cross_entropy(base,y))
                h=.25+.4*math.log1p(len(slots))
                gap=min(adv,3.5)-h
                if rid not in seen:
                    first.append(dict(rule=rid,adv=adv,h=h,created=gap>0))
                    seen.add(rid)
                if gap>0:
                    cur=len(slots);add()
                post.append(cur);gaps.append(gap)
                opts[cur].zero_grad()
                F.cross_entropy(base+slots[cur](x),y).backward()
                torch.nn.utils.clip_grad_norm_(slots[cur].parameters(),2.)
                opts[cur].step()
            if cycle:
                times.append(dict(m=len(slots),pre=metrics(labels,pre),post=metrics(labels,post),
                                  creations=sum(g>0 for g in gaps),max_gap=max(gaps)))
            if cycle==1:
                acc=correct/(16*end)
                if seed==7001:
                    ref=e.run_identifiability_regime('InsideBand_Thm8',enc[:end],seed)
                    assert (ref['batch_acc'],ref['n_slots_final'],ref['nmi'])==(acc,len(slots),times[0]['post']['nmi'])
            start=end
        rows.append(dict(seed=seed,K=K,first=first,cycles=times,original_acc=acc))
    return rows

if __name__=='__main__':
    all_rows=[]
    with ProcessPoolExecutor(3) as pool:
        for rows in pool.map(run,range(7001,7009)):
            all_rows.extend(rows)
            OUT.write_text(json.dumps(all_rows,indent=2))
            print(rows[0]['seed'],flush=True)
