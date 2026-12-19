"""Seed-level descriptive estimates and paired comparisons for effective K."""
from pathlib import Path
from scipy import stats
import numpy as np
import json
root=Path(__file__).resolve().parents[1]/'results_v3'
j=json.loads((root/'theorem8_effective_complexity.json').read_text())
rows=json.loads((root/'t8_effective_controls.json').read_text())
K=np.array(j['K_effs'])
assert [(r['seed'],r['k']) for r in rows]==[(s,k) for s in j['test_seeds'] for k in K]
def estimate(a,mu=0):
    return dict(mean=a.mean(),ci95=stats.t.interval(.95,7,loc=a.mean(),scale=stats.sem(a)) if a.std() else None,
                p=stats.ttest_1samp(a,mu).pvalue if a.std() else None)

def get(m,key):
    if m=='archive':
        return np.array([[r[key] for r in j['results'][f'Keff{k}']] for k in K],float).T
    return np.array([r['metrics'][m][key] for r in rows],float).reshape(8,4)

def summary(m):
    out={}
    for key in ['n_slots_final','active_slots_return']:
        x=get(m,key)
        slope,intercept=np.polyfit(K,x.T,1)
        out[key]=dict(slope_vs_one=estimate(slope,1),intercept=estimate(intercept),bias=estimate((x-K).mean(1)),
                      mae=abs(x-K).mean(),exact=(x==K).sum(0).tolist(),means=x.mean(0).tolist(),
                      under=int((x<K).sum()),over=int((x>K).sum()))
    keys=['batch_acc','nmi_pre','nmi_post']
    if m!='archive':
        keys+=['pre_assignment','post_assignment','first_created','later_created']
    for key in keys:out[key]=get(m,key).mean()
    if m not in ['archive','log']:
        for key in ['batch_acc','nmi_pre','nmi_post','n_slots_final','active_slots_return']:
            x,y=[get(v,key) for v in ['log',m]]
            if 'slots' in key:x,y=abs(x-K),abs(y-K)
            out['log_minus_'+key]=estimate((x-y).mean(1))
    return out

out={m:summary(m) for m in ['archive',*rows[0]['metrics']]}
out['switches_per_stream']=np.array([sum(a!=b for a,b in zip(r['seq'],r['seq'][1:])) for r in rows]).reshape(8,4).mean(0).tolist()
(root/'t8_effective_summary.json').write_text(json.dumps(out,indent=2))
for m,v in out.items():
    if isinstance(v,dict):
        print(m,*[v[k]['mae'] for k in ['n_slots_final','active_slots_return']],v['n_slots_final']['exact'],v['n_slots_final']['slope_vs_one']['mean'],*[v.get(k) for k in ['batch_acc','nmi_pre','nmi_post','first_created','later_created','pre_assignment']])
        if m not in ['archive','log']:print(v['log_minus_n_slots_final'],v['log_minus_batch_acc'])
    else:print(m,v)
path=root/'t8_switch_control.json'
if path.exists():
    runs=json.loads(path.read_text())
    assert len(runs)==128
    result={}; arrays={}
    for design in ['original','equal']:
        for policy in ['log','matched']:
            subset=[r for r in runs if r['policy']==policy and r['design']==design]
            assert [(r['seed'],r['k']) for r in subset]==[(s,k) for s in j['test_seeds'] for k in K]
            def values(key):return np.array([r[key] for r in subset]).reshape(8,4)
            x=values('n_slots_final')
            slopes=np.polyfit(K,x.T,1)[0]
            vals={'mae':abs(x-K).mean(1),'slope':slopes,**{q:values(q).mean(1) for q in ['batch_acc','nmi_pre','nmi_post']}}
            name=design+'_'+policy
            arrays[name]=vals
            result[name]={**{q:estimate(v,1 if q=='slope' else 0) for q,v in vals.items()},'exact':int((x==K).sum()),'counts':x.mean(0).tolist()}
            print(name,{q:round(v.mean(),5) for q,v in vals.items()},result[name]['exact'],x.mean(0),result[name]['slope']['ci95'])
    for a,b in [('equal_log','original_log'),('equal_log','equal_matched'),('original_log','original_matched')]:
        delta={q:estimate(v-arrays[b][q]) for q,v in arrays[a].items()}
        result[a+'_vs_'+b]=delta
        print(a,b,delta['mae'],delta['batch_acc'])
    (root/'t8_switch_summary.json').write_text(json.dumps(result,indent=2))
