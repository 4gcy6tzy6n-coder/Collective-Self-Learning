"""Generate paired seed-level results and a LaTeX supplement table after both controls."""
from pathlib import Path
import json
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results_v3'
SEEDS = list(range(700,710))


def summarize():
    original, controls, layout = [json.loads((DATA/f'dynamic_transformer_{k}.json').read_text())
                                   for k in ('paradigm','controls','layout')]
    assert SEEDS == original['seeds'] == sorted(map(int,controls)) == sorted(map(int,layout))
    c = [controls[str(i)] for i in SEEDS]
    l = [layout[str(i)] for i in SEEDS]
    assert not any(sum(row['exact_train_test_overlap']) for row in c)
    perf = {}
    forgetting = {}
    for k in ['replica','fixed_mix','no_conv','causal','no_id','matched_ft','replay']:
        perf[k] = np.array([r[k]['trace'][-1] for r in c])
        forgetting[k] = np.array([r[k]['trace'][0][0] for r in c])-perf[k][:,0]
    for k in ['ridge_heads','fast_off','permuted_values']:
        perf[k] = np.array([r['replica'][k] for r in c])
    for k in ['plain_heads','lookup','replica','no_conv']:
        perf['separated_'+k if k in ['replica','no_conv'] else k] = np.array([r[k] for r in l])
    def ci(z):
        if not np.ptp(z):
            return [float(z[0])]*2
        return list(stats.t.interval(.95,len(z)-1,loc=z.mean(),scale=stats.sem(z)))
    def compare(z):
        return dict(mean=float(z.mean()),ci95=ci(z),paired_t_p=float(stats.ttest_1samp(z,0).pvalue) if np.ptp(z) else None,
                    wilcoxon_p=float(stats.wilcoxon(z).pvalue) if np.any(z) else 1.0)
    ref=perf['replica'].mean(1)
    results={}
    for k,v in perf.items():
        assert v.shape==(10,3) and np.all((0<=v)&(v<=1))
        results[k]=dict(abc=v.mean(0).tolist(),mean=float(v.mean()),sd=float(v.mean(1).std(ddof=1)),
                        forgetting_A=float(forgetting[k].mean()) if k in forgetting else None,
                        replica_minus_control=compare(ref-v.mean(1)))
        print(k,round(100*v.mean(),3),results[k]['replica_minus_control'])
    old = np.array([r['mean_acc_ABC'] for r in original['runs']['T4_Dynamic_MetaPhase']])
    metrics = dict(seeds=SEEDS,results=results,replica_max_abs_error=float(abs(old-ref).max()),
                   layout_contrast=compare((perf['separated_replica']-perf['separated_no_conv']).mean(1)))
    (DATA/'dynamic_transformer_controls_summary.json').write_text(json.dumps(metrics,indent=2,allow_nan=False))
    labels=['Dynamic MP3 (CPU rerun)','Fixed 50:50 mixing','Attention only with slots','Causal mask and left convolution',
            'Constant context token','Same architecture, continual FT','Same architecture, full replay',
            'MP3 features, ridge heads','Fast memory off at test','Slot values permuted at test',
            'Fixed mixing, ridge heads','Format-aware lookup','Separated pairs, MP3','Separated pairs, attention only']
    rows=[]
    for name,r in zip(labels,results.values(),strict=True):
        vals=[*r['abc'],r['mean'],r['sd'],r['forgetting_A']]
        rows.append(' & '.join([name]+['--' if x is None else f'{100*x:.2f}' for x in vals])+r' \\')
    contrasts=[]
    for k,label in [('fixed_mix','Fixed 50:50 mixing'),('no_conv','Attention only with slots'),
                    ('causal','Causal model'),('matched_ft','Continual FT with learned mixing'),
                    ('replay','Full replay'),('ridge_heads','MP3 features with ridge heads'),('plain_heads','Fixed mixing with ridge heads'),
                    ('separated_replica','MP3 on separated pairs'),
                    ('layout_contrast','Separated pairs, MP3 minus attention only')]:
        values=metrics[k] if k=='layout_contrast' else results[k]['replica_minus_control']
        low,high=values['ci95']
        contrasts.append(f"{label} & {100*values['mean']:+.2f} & [{100*low:+.2f}, {100*high:+.2f}]"+r' \\')
    (ROOT/'paper/nature_submission/transformer_contrasts.tex').write_text('\n'.join(contrasts)+'\n')
    (ROOT/'paper/nature_submission/transformer_controls_table.tex').write_text('\n'.join(rows)+'\n')


if __name__=='__main__':
    summarize()
