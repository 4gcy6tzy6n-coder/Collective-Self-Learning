"""Recompute paired effects and the upper envelope of measured accuracy-time lines."""
import json,math
from pathlib import Path
import numpy as np
from scipy import stats
ROOT=Path(__file__).resolve().parents[1]/'results_v3'
j=json.loads((ROOT/'theorem7_homeostasis_and_hardware.json').read_text())

def paired(a,b):
    d=np.array(a)-np.array(b)
    return dict(delta=d.mean(),positive=int(sum(d>0)),negative=int(sum(d<0)),
                ci=stats.t.interval(.95,7,loc=d.mean(),scale=stats.sem(d)) if d.std() else None,
                p=stats.ttest_1samp(d,0).pvalue if d.std() else None,
                w=stats.wilcoxon(d).pvalue if d.any() else None)

def envelope(betas,a,t):
    lines=[]
    for b,x,y in zip(betas,a,t):
        lo,hi=0.,math.inf
        for u,v in zip(a,t):
            if y<v:lo=max(lo,(x-u)/(y-v))
            if y>v:hi=min(hi,(x-u)/(y-v))
            if y==v and x<u:hi=-1
        if lo<=hi:lines.append([b,lo,hi if math.isfinite(hi) else None])
    return lines

def fit(x,y):
    z=stats.linregress(x,y)
    return dict(slope=z.slope,r2=z.rvalue**2)

def hardware():
    p=j['part2_real_hardware']
    out={}
    for device,runs in p['runs'].items():
        rows=[runs[f'{b:.2f}'] for b in p['betas']]
        assert all([r['seed'] for r in row]==j['seeds'] for row in rows)
        x,t,a,k=[np.array([[r[key] for r in row] for row in rows]) for key in
                 ('evals','real_wall_ms_per_100','acc','actual_kb')]
        loo=[p['betas'][int(np.delete(a-.0001*t,i,axis=1).mean(1).argmax())] for i in range(8)]
        out[device]=dict(means_fit=fit(x.mean(1),t.mean(1)),pooled_fit=fit(x.ravel(),t.ravel()),
            mean_envelope=envelope(p['betas'],a.mean(1),t.mean(1)),loo_winners_at_1e_4=loo,
            beta025_minus_zero={m:paired(z[1],z[0]) for m,z in [('ms',t),('acc',a),('KiB',k)]})
    return out

def contrast(rows,base):
    return {k:paired([r[k] for r in rows],[r[k] for r in base]) for k in
            ('batch_acc','n_slots_final','mean_route_evals','actual_total_bytes')}

if __name__=='__main__':
    g=j['part1_600seg_homeostasis']
    b=g['Bounded_MDL_Thm7A']
    assert all(.25+math.log1p(r['max_slots_ever'])<2.5 for r in b)
    assert all(r['total_pruned']==0 for r in g['Bounded_MDL_Prune_Thm7B'])
    out=dict(hardware=hardware(),archive={k:contrast(b,v) for k,v in g.items() if v!=b})
    path=ROOT/'t7_strength_control.json'
    if path.exists():
        rows=json.loads(path.read_text())['rows']
        if len(rows)==8:
            out['rerun']=contrast([r['unclipped'] for r in rows],[r['constant'] for r in rows])
    (ROOT/'t7_audit.json').write_text(json.dumps(out,indent=2))
    print(out['hardware'])
    for k,v in out['archive'].items():print(k,v['batch_acc']['p'],v['n_slots_final'])
