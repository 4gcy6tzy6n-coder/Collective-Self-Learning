"""Paired seed-level checks for exp_p0_review. All contrasts are exploratory."""
import json
from pathlib import Path
import numpy as np
from scipy import stats

folder=Path('results_v3/p0_review')
original=json.loads((folder.parent/'dynamic_transformer_p0_knockout.json').read_text())
rows=[json.loads((folder/f'{seed}.json').read_text()) for seed in original['seeds']]
assert [r['seed'] for r in rows]==original['seeds']
out={'seeds':original['seeds'],'test_rows_with_train_match':sum(sum(r['overlap'].values()) for r in rows),
     'total_test_rows':len(rows)*1200}
def paired(z):
    if np.ptp(z)==0:
        return dict(mean=z.mean(),ci95=[z.mean()]*2,p_t=None,p_w=None)
    return dict(mean=z.mean(),wins=int(sum(z>0)),ci95=list(stats.ttest_1samp(z,0).confidence_interval()),
                p_t=stats.ttest_1samp(z,0).pvalue,p_w=stats.wilcoxon(z).pvalue)

archive={m:np.array([v["mean_acc_ABC"] for v in a]) for m,a in original['runs'].items()}
out['archived_contrast']=paired(list(archive.values())[-1]-list(archive.values())[-2])
for tag in ['auto','novelty_only','hidden']:
    out[tag+'_routing']=[(r[tag]['new_slot_steps'],r[tag]['return_slots']) for r in rows]
for step in ['560','620']:
    scores={}
    for tag in ['auto','replay123','replay864','novelty_only','hidden','linear']:
        scores[tag]=np.array([list((r[tag][step] if tag!='linear' else r['auto']['linear'+step]).values()) for r in rows])
    for i,split in enumerate(['all','novel']):
        out[step+'_'+split]={}
        for tag,v in scores.items():
            z=(scores['auto'][:,:,i]-v[:,:,i]).mean(1)
            out[step+'_'+split][tag]=dict(mean=v[:,:,i].mean(),abc=v[:,:,i].mean(0).tolist(),auto_minus=paired(z))
            print(step,split,tag,round(v[:,:,i].mean(),5),v[:,:,i].mean(0).round(4),round(z.mean(),4),paired(z)['p_t'])
out['retention_A_before_return']=paired(np.array([r['auto']['320']['A'][0]-r['auto']['560']['A'][0] for r in rows]))
print(out['test_rows_with_train_match'],out['auto_routing'],out['hidden_routing'],out['retention_A_before_return'])
(folder/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False))
