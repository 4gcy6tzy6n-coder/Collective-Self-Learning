"""Seed-paired comparisons, archival and independently traced results separately."""
from pathlib import Path
import json
import numpy as np
from scipy import stats

ROOT=Path(__file__).resolve().parents[1]/'results_v3'
j=json.loads((ROOT/'final_lifecycle_closure.json').read_text())
K=np.array(j['K_effs'])
def analyze(a,b,stable=False):
    def vals(rows):
        x={k:np.array([r[k] for r in rows]).reshape(8,4) for k in
           ['m_final','m_pruned','m_allocated_cum','batch_acc','mean_evals','actual_kb','nmi_pre','nmi_post']}
        assert np.all(x['m_final']==x['m_allocated_cum']-x['m_pruned'])
        x['mae']=np.abs(x['m_final']-K)
        x['exact']=(x['m_final']==K).astype(float)
        x['batch_acc']*=100
        return x
    x,y=vals(a),vals(b)
    if stable:
        for k in ['pre','post']:
            y['nmi_'+k]=np.array([r['stable_'+k] for r in b]).reshape(8,4)
    out={}
    for k in x:
        d=(y[k]-x[k]).mean(1)
        out[k]=dict(no=x[k].mean(),prune=y[k].mean(),delta=d.mean(),
                    ci=stats.t.interval(.95,7,loc=d.mean(),scale=stats.sem(d)) if d.std() else None,
                    t=stats.ttest_1samp(d,0).pvalue if d.std() else None,
                    w=stats.wilcoxon(d).pvalue if d.any() else None,
                    by_k=[x[k].mean(0).tolist(),y[k].mean(0).tolist()])
    if stable:
        out['affected']={k:sum(abs(r[orig]-r[k])>1e-10 for r in b) for orig,k in [
            ('nmi_pre','stable_pre'),('nmi_post','stable_post'),('m_active_return','stable_active')]}
    return out

if __name__=='__main__':
    groups=[[j[m][f'Keff{k}'][i] for i in range(8) for k in K] for m in ['NoPrune','WithPrune']]
    for g in groups:assert [(r['seed'],r['K_eff']) for r in g]==[(s,k) for s in j['seeds'] for k in K]
    out={'archive':analyze(*groups)}
    rows=json.loads((ROOT/'lifecycle_id_review.json').read_text())
    if len(rows)==32:
        a,b=([r[m] for r in rows] for m in ('control','prune'))
        out.update(rerun_index=analyze(a,b),rerun_stable=analyze(a,b,True))
    (ROOT/'lifecycle_paired_review.json').write_text(json.dumps(out,indent=2))
    for name,g in out.items():
        print(name,g.get('affected'))
        for k in (['mae','exact','m_allocated_cum','m_pruned','actual_kb','mean_evals','batch_acc','nmi_pre'] if name=='archive' else ['mae','batch_acc','nmi_pre','nmi_post']):
            print(k,g[k])
