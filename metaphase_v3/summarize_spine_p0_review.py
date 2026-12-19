"""Recompute seed-paired contrasts from archived P0 rows. No model training."""
from pathlib import Path
import json
import numpy as np
from scipy import stats

ROOT=Path(__file__).resolve().parents[1]/'results_v3'
FE='FreeEnergy_b025'


def contrast(groups,ref,metric):
    def vector(name):
        def read(r):
            if metric=='late_growth':
                return r['slot_count_by_seg'][-1]-r['slot_count_by_seg'][19]
            return r[metric]
        return np.mean([[read(r) for r in sorted(g[name],key=lambda r:r['seed'])] for g in groups],axis=0)
    a,b=vector(FE),vector(ref)
    d=a-b
    return dict(beta=a.mean(),baseline=b.mean(),delta=d.mean(),positive=int(sum(d>0)),
                ci95=stats.t.interval(.95,len(d)-1,loc=d.mean(),scale=stats.sem(d)) if d.std() else None,
                paired_t=stats.ttest_1samp(d,0).pvalue if d.std() else None,
                wilcoxon=stats.wilcoxon(d).pvalue if d.any() else None)


if __name__=='__main__':
    j=json.loads((ROOT/'virtual_spine_p0_closure.json').read_text())
    eq=j['part1_exact_equivalence']
    assert {(r['seed'],r['K']) for r in eq}=={(s,k) for s in j['seeds'] for k in (3,6,12)}
    assert all(r['max_logit_diff']==r['acc_diff']==0 and r['route_match_rate']==1 for r in eq)
    results={'steps':sum(r['n_steps'] for r in eq)}
    main=j['part3_disjoint_resource_audit']
    groups={'mean_K':list(main.values()),'single':[j['part2_b1_single_sample']]}
    for k,g in {**main,**j['part2_long_horizon_noise']}.items():
        groups[k]=[g]
    for key,gs in groups.items():
        metrics=['batch_acc','return_recall','mean_route_evals','actual_total_bytes','n_slots_final',
                 'e2e_ms_per_100','e2e_flops_per_sample']
        if 'noise' in key:
            metrics.append('late_growth')
        for g in gs:
            for v in g.values():
                assert sorted(r['seed'] for r in v)==j['seeds']
        results[key]={m:{t:contrast(gs,m,t) for t in metrics} for m in gs[0] if m!=FE}
    (ROOT/'spine_p0_review_stats.json').write_text(json.dumps(results,indent=2))
