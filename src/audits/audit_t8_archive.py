"""Paired inference using seed as unit, descriptive count recovery by K."""
from pathlib import Path
import json
import numpy as np
from scipy import stats
ROOT=Path(__file__).resolve().parents[1]/'results_v3'
j=json.loads((ROOT/'theorem8_complexity_recovery.json').read_text())
K=np.array(j['Ks'])
def matrix(m,key):
    rows=[j['results'][m][f'K{k}'] for k in K]
    assert all([r['seed'] for r in a]==j['seeds'] for a in rows)
    return np.array([[r[key] for r in a] for a in rows]).T

def estimate(x):
    return dict(mean=x.mean(),ci95=stats.t.interval(.95,len(x)-1,loc=x.mean(),scale=stats.sem(x)) if x.std() else None)

def metrics(m):
    n=matrix(m,'n_slots_final')
    pooled=stats.linregress(np.tile(K,len(n)),n.ravel())
    slopes=np.array([stats.linregress(K,r).slope for r in n])
    return dict(slope=estimate(slopes),intercept=pooled.intercept,r=pooled.rvalue,
                slope_vs_one_p=stats.ttest_1samp(slopes,1).pvalue,
                exact_count=(n==K).sum(0).tolist(),under=(n<K).sum(0).tolist(),
                joint_exact=int(((n==K)&np.isclose(matrix(m,'nmi'),1)).sum()),
                mae=np.abs(n-K).mean(),average_by_k=n.mean(0).tolist())

def compare(m,ref):
    result={}
    for key in ['n_slots_final','nmi','purity','batch_acc','actual_kb']:
        a,b=matrix(m,key),matrix(ref,key)
        if key=='n_slots_final':
            a,b=np.abs(a-K),np.abs(b-K)
            key='mae'
        d=(a-b).mean(1)
        result[key]=dict(**estimate(d),positive=int(sum(d>0)),negative=int(sum(d<0)),
                         t=stats.ttest_1samp(d,0).pvalue,w=stats.wilcoxon(d).pvalue)
    return result

if __name__=='__main__':
    a,m,b=j['regimes']
    result={r:metrics(r) for r in j['regimes']}
    for ref in (a,b): result['vs_'+ref]=compare(m,ref)
    (ROOT/'t8_archive_review.json').write_text(json.dumps(result,indent=2))
    print(result)
