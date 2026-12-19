"""Exploratory paired controls for the fixed-budget effective-rule experiment."""
from pathlib import Path
import json, math
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics.cluster import contingency_matrix
from scipy.optimize import linear_sum_assignment
from metaphase_v3 import exp_theorem8_effective_complexity as e

ROOT=Path(__file__).resolve().parents[1]/'results_v3'
J=json.loads((ROOT/'theorem8_effective_complexity.json').read_text())
CAL=J['calibration']
H=CAL['frozen_h_cal']
MODES=['log','constant','in_band','residual']

def run_policy(enc,seed,mode):
    slots=[];opts=[];cur=0;correct=0;pre=[];post=[];rules=[];seen={0}
    new=hits=extra=0
    for rid,ret,base,x,y in enc:
        with torch.no_grad():
            def output(s):
                return base+s(x) if mode=='residual' else s(x)
            z=[base]+[output(s) for s in slots]
            correct+=int((z[cur].argmax(1)==y).sum())
            if ret:
                pre.append(cur);rules.append(rid)
            loss=[float(F.cross_entropy(l,y)) for l in z]
        cur=int(np.argmin(loss))
        adv=loss[cur]-(loss[0] if mode=='residual' else math.log(8))
        h=H+.15*math.log1p(len(z))
        if mode=='constant':
            h=H
        if mode=='in_band':
            h=min(h,CAL['cross_adv_p10']-1e-6)
        create=min(adv,3.5)>h
        if rid not in seen:
            new+=1; hits+=int(create);seen.add(rid)
        elif create:
            extra+=1
        if create:
            cur=len(z)
            slots.append(e.make_coupled_slot(cur,seed))
            opts.append(torch.optim.AdamW(slots[-1].parameters(),lr=.02,weight_decay=1e-4))
        if ret:post.append(cur)
        if cur:
            s,opt=slots[cur-1],opts[cur-1]
            opt.zero_grad()
            F.cross_entropy(output(s),y).backward()
            torch.nn.utils.clip_grad_norm_(s.parameters(),2.)
            opt.step()
    def score(route):
        mat=contingency_matrix(rules,route)
        return float(mat[linear_sum_assignment(-mat)].sum()/len(route))
    return dict(n_slots_final=len(slots)+1,active_slots_return=len(set(post)),
                batch_acc=correct/(16*len(enc)),nmi_pre=float(e.normalized_mutual_info_score(rules,pre)),
                nmi_post=float(e.normalized_mutual_info_score(rules,post)),first_new=new,first_created=hits,
                later_created=extra,pre_assignment=score(pre),post_assignment=score(post))

def run(seed):
    torch.set_num_threads(1)
    splits=e.make_strictly_disjoint_splits(seed+51)
    assert len(np.unique(np.concatenate([v[0] for v in splits.values()]),axis=0))==7168
    bb=e.pretrain_backbone(splits,seed+51)
    rows=[]
    for k in J['K_effs']:
        rng=np.random.default_rng(seed+900+k*37)
        chosen=[0]+rng.choice(e.DISTINCT_POOL[1:],size=k-1,replace=False).tolist()
        nom=[chosen[i%k] for i in range(8)]
        seq=rng.permutation(nom).tolist()+rng.permutation(nom).tolist()
        enc,_=e.encode_stream_from_spec(bb,splits,[(r,60,i>=8) for i,r in enumerate(seq)],16,seed+k)
        assert len(enc)==960
        metrics={m:run_policy(enc,seed,m) for m in MODES}
        if seed==9101:
            ref=e.run_blind_effective_stream(enc,seed,H)
            assert all(metrics['log'][key]==v for key,v in ref.items() if key!='actual_kb')
        rows.append(dict(seed=seed,k=k,seq=seq,metrics=metrics))
    return rows

if __name__=='__main__':
    rows=[]
    with ProcessPoolExecutor(3) as pool:
        for group in pool.map(run,J['test_seeds']):
            rows.extend(group)
            (ROOT/'t8_effective_controls.json').write_text(json.dumps(rows,indent=2))
            print(group[0]['seed'],flush=True)
