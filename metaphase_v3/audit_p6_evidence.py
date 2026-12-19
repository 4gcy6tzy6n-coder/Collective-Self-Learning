"""Archive checks plus exploratory interpolation with held-out seeds and penalty values."""
from pathlib import Path
import json
from itertools import combinations
import numpy as np
from scipy import stats

ROOT=Path(__file__).resolve().parents[1]/'results_v3'
j=json.loads((ROOT/'proposition6_grand_slam.json').read_text())

def paired(rows,ref):
    assert [r['seed'] for r in rows]==[r['seed'] for r in ref]==j['seeds']
    out={}
    for k in ('batch_acc','return_recall_10','n_slots_final','mean_route_evals','actual_total_bytes','online_ms_per_100'):
        x,y=[np.array([r[k] for r in v]) for v in (rows,ref)]
        d=x-y
        out[k]=dict(mean=float(x.mean()),ref=float(y.mean()),delta=d.mean(),positive=int(sum(d>0)),
                    ci95=stats.t.interval(.95,7,loc=d.mean(),scale=stats.sem(d)) if d.std() else None,
                    p=stats.ttest_1samp(d,0).pvalue if d.std() else None,
                    w=stats.wilcoxon(d).pvalue if d.any() else None)
    return out

def repeats(seed):
    rng=np.random.default_rng(seed+700)
    a=rng.permutation([1,2,3,4]).tolist()
    b=rng.permutation([0,1,2,3,4]).tolist()
    if b[0]==a[-1]: b=b[1:]+b[:1]
    sizes=rng.integers(40,71,9)*32
    out=[]
    for n,lens in [(20000,sizes[:4]),(10000,sizes[4:])]:
        ids=np.concatenate([rng.permutation(n)[:s] for s in lens])
        out.append([len(ids),len(ids)-len(set(ids))])
    return out

def proxy(pb):
    b=np.array(pb['betas'])
    def get(k):
        return np.array([[r[k] for r in pb['by_beta'][f'{v:.2f}']] for v in b])
    acc=get('acc')
    cost=.5*(get('evals')/12+get('actual_kb')/905.6)
    lam=np.linspace(.005,.30,12)
    winners=b[(acc.mean(1)-lam[:,None]*cost.mean(1)).argmax(1)]
    rho,p=stats.spearmanr(lam,winners)
    rows=[]
    for pair in combinations(range(1,7),2):
        anchors=[0,*pair,7]
        held=np.setdiff1d(np.arange(8),anchors)
        errors=[]; targets=[]; regrets=[]
        for s in range(8):
            def pred(grid):
                train=np.delete(grid,s,axis=1).mean(1)
                return np.interp(b,b[anchors],train[anchors])
            c=pred(cost)
            errors.extend(c[held]-cost[held,s])
            targets.extend(cost[held,s])
            idx=(pred(acc)-lam[:,None]*c).argmax(1)
            actual=acc[:,s]-lam[:,None]*cost[:,s]
            regrets.extend(actual.max(1)-actual[np.arange(12),idx])
        rows.append(dict(anchors=b[anchors].tolist(),r2=1-np.mean(np.square(errors))/np.var(targets),regret=np.mean(regrets)))
    return dict(winners=winners.tolist(),rho=rho,p=p,leave_seed_out_interpolation=rows)

if __name__=='__main__':
    a=j['partA_400seg_unbounded']; c=j['partC_fashion_real_drift']
    assert all(r['ckpt_slots']['200']==r['ckpt_slots']['400'] for r in a['MDL_b020_g025'])
    out=dict(long={k:paired(a['MDL_b020_g025'],a[k]) for k in ['Unreg_b0','Const_b025']},
             vision={k:paired(c['FreeEnergy_MDL'],c[k]) for k in ['Lazy_Fixed12','SingleSlot_FT']},
             repeated_source_rows=[repeats(s) for s in j['seeds']],proxy=proxy(j['partB_beta_calibration']))
    if (ROOT/'p6_matched_threshold.json').exists():
        rows=json.loads((ROOT/'p6_matched_threshold.json').read_text())['runs']
        if len(rows)==8:
            out['extended']=paired(*[[dict(seed=r['seed'],**r[k]) for r in rows] for k in ('mdl','constant')])
    (ROOT/'p6_evidence_audit.json').write_text(json.dumps(out,indent=2))
