"""Exploratory audit. Run python3 -m metaphase_v3.exp_virtual_spine_review."""
import itertools
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from scipy import stats
from metaphase_v3 import exp_confirmatory_dynamic_vs_fixed_nonlinear as exp

ROOT = Path(__file__).resolve().parents[1]/'results_v3'
F,D='M4_Fixed12_CE','M5_Dynamic_MP3'


def separated(K,n_pretrain,n_init,n_return,seed):
    # Split by complete input, common partition across all rules. Reuse only within a phase.
    rng=np.random.default_rng(seed)
    x=np.array([[i,j,27,u,v,q] for i,j in itertools.permutations(range(8,16),2)
                for u,v in itertools.product(range(8),repeat=2) for q in (i,j)])
    rng.shuffle(x)
    pre,first,ret=np.split(x,[2048,4608])
    assert len(np.unique(x,axis=0))==len(x)==7168
    def label(pool,r):
        z=rng.permutation(pool)
        y=[exp.eval_rule(r,a,b) if i==q else exp.eval_rule(r,b,a) for i,j,_,a,b,q in z]
        return torch.tensor(z),torch.tensor(y)
    assert n_init-64<=len(first) and n_return-64<=len(ret)
    return label(pre,0),{r:label(first,r) for r in range(K)},{r:label(ret,r) for r in range(K)}


def rerun(seed):
    cpu=torch.device('cpu')
    with patch.object(exp,'generate_disjoint_pools',separated):
        _,encoded,spec=exp.build_stream_and_encode(12,seed,cpu)
    row={'seed':seed,'segments':spec}
    for policy in (F,D):
        row[policy]=exp.run_neural_policy(policy,encoded,seed,cpu)
    print(seed,row[D]['batch_acc'],row[F]['batch_acc'],flush=True)
    return row


def overlap(K,seed):
    rng=np.random.default_rng(seed+1000+K*37)
    first=rng.permutation(np.arange(1,K)).tolist()
    ret=rng.permutation(np.arange(K)).tolist()
    if ret[0]==first[-1]:
        ret=ret[1:]+ret[:1]
    pre,init,back=exp.generate_disjoint_pools(K,6000,2624,2624,seed+K*97)
    def keys(x):
        return [tuple(row) for row in x.tolist()]
    seen={0:set(keys(pre[0]))}
    for r in first:
        seen[r]=set(keys(init[r][0][:16*int(rng.integers(35,161))]))
    all_seen=set.union(*seen.values())
    counts=np.zeros(3,dtype=int)
    for r in ret:
        rows=keys(back[r][0][:16*int(rng.integers(35,161))])
        counts += [len(rows),sum(x in seen[r] for x in rows),sum(x in all_seen for x in rows)]
    return counts.tolist()


def audit():
    j=json.loads((ROOT/'confirmatory_dynamic_vs_fixed_nonlinear.json').read_text())
    forms={tuple((a*i+b*k+c)%8 for i,k in itertools.product(range(8),repeat=2))
           for a,b,c in itertools.product(range(8),repeat=3)}
    outside=[r for r in range(12) if tuple(exp.eval_rule(r,i,k) for i,k in
             itertools.product(range(8),repeat=2)) not in forms]
    tables=list(j['multi_k'].values())
    def avg(m,key):
        return np.mean([[r[key] for r in t[m]] for t in tables],axis=0)
    out={'outside':outside,'tests':{},'overlap':{}}
    for m in tables[0]:
        if m==D:continue
        for key in ['batch_acc','return_recall_10','mean_slot_evals_per_step','peak_bytes','latency_ms_per_100','U02']:
            if m.startswith('M1') and key not in ['batch_acc','return_recall_10']:continue
            def value(name):
                if key!='U02':return avg(name,key)
                return avg(name,'batch_acc')-.02*(avg(name,'mean_slot_evals_per_step')+avg(name,'n_slots_final'))/24
            d=value(D)-value(m)
            out['tests'][m+'_'+key]=dict(dynamic=value(D).mean(),ref=value(m).mean(),delta=d.mean(),
                positive=int(sum(d>0)),p=stats.ttest_1samp(d,0).pvalue,w=stats.wilcoxon(d).pvalue)
    for K in j['Ks']:
        out['overlap'][K]=[overlap(K,s) for s in j['seeds']]
    return out


if __name__=='__main__':
    torch.set_num_threads(1)
    results={'strict_K12':[]}
    path=ROOT/'virtual_spine_review.json'
    for seed in range(3001,3009):
        results['strict_K12'].append(rerun(seed))
        path.write_text(json.dumps(results,indent=2))
    results.update(audit())
    path.write_text(json.dumps(results,indent=2))
