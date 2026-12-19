"""Exploratory comparison with a lazily evaluated capacity-12 bank. Run as module."""
from pathlib import Path
import json
import numpy as np
import torch
from scipy import stats
from metaphase_v3 import exp_virtual_spine_p0_closure as e

ROOT=Path(__file__).resolve().parents[1]/'results_v3'
OUT=ROOT/'spine_lazy12_audit.json'
NAMES=['fixed12','lazy12','beta32']
METRICS=['batch_acc','return_recall','mean_route_evals','actual_total_bytes','online_ms_per_100','n_slots_final']


def compare(rows,method,ref):
    result={}
    for key in METRICS:
        a,b=[np.array([[r[m][key] for r in rows if r['seed']==s] for s in sorted({r['seed'] for r in rows})]).mean(1) for m in (method,ref)]
        d=a-b
        result[key]=dict(mean=a.mean(),ref=b.mean(),delta=d.mean(),wins=int((d>0).sum()),
                         ci=stats.t.interval(.95,len(d)-1,loc=d.mean(),scale=stats.sem(d)) if d.std() else None,
                         t=stats.ttest_1samp(d,0).pvalue if d.std() else None,
                         w=stats.wilcoxon(d).pvalue if d.any() else None)
    return result


def run(seed):
    splits=e.make_strictly_disjoint_splits(seed)
    assert len(np.unique(np.concatenate([v[0] for v in splits.values()]),axis=0))==7168
    model=e.pretrain_backbone(splits,seed)
    for K in (3,6,12):
        rng=np.random.default_rng(seed+500+K*31)
        first=rng.permutation(np.arange(1,K)).tolist()
        ret=rng.permutation(np.arange(K)).tolist()
        if ret[0]==first[-1]:
            ret=ret[1:]+ret[:1]
        spec=[(r,int(rng.integers(35,161)),i>=len(first)) for i,r in enumerate(first+ret)]
        enc,ms=e.encode_stream_from_spec(model,splits,spec,16,seed+K)
        row=dict(seed=seed,K=K,steps=len(enc))
        order=np.random.default_rng(seed+K).permutation(NAMES).tolist()
        for name in order:
            row[name]=e.run_coupled_policy({'fixed12':'fixed','lazy12':'lazy_exact','beta32':'free_energy'}[name],
                enc,seed,ms,fixed_n=12,max_slots=12 if name=='lazy12' else 32,
                beta_struct=.25 if name=='beta32' else 0.)
        assert all(row['lazy12'][k]==row['fixed12'][k] for k in ('batch_acc','return_recall'))
        yield row


if __name__=='__main__':
    torch.set_num_threads(1)
    out={'runs':[]}
    for seed in range(4001,4009):
        out['runs'].extend(run(seed))
        OUT.write_text(json.dumps(out,indent=2))
        print(seed,flush=True)
    out['beta_minus_lazy12']=compare(out['runs'],'beta32','lazy12')
    out['lazy12_minus_fixed12']=compare(out['runs'],'lazy12','fixed12')
    OUT.write_text(json.dumps(out,indent=2))
