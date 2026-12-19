"""Exploratory continuation and constant threshold matched at m=4."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json, math
import numpy as np
import torch
from metaphase_v3 import exp_proposition6_grand_slam as e

OUT=Path(__file__).resolve().parents[1]/'results_v3'/'p6_matched_threshold.json'
MATCH=.2+.25*math.log(5)

def run(seed):
    torch.set_num_threads(1)
    splits=e.make_strictly_disjoint_splits(seed+11)
    model=e.pretrain_backbone(splits,seed+11)
    rng=np.random.default_rng(seed+400)
    spec=[]
    prev=-1
    for i in range(600):
        r=int(rng.choice([x for x in range(3) if x!=prev]))
        spec.append((r,int(rng.integers(35,56)),i>=3))
        prev=r
    enc,_=e.encode_stream_from_spec(model,splits,spec,16,seed+11,noise_rate=.15)
    out=dict(seed=seed,n=len(enc))
    for name,b,g in [('mdl',.20,.25),('constant',MATCH,0)]:
        out[name]=e.run_spine_policy('mdl_beta' if g else 'const_beta',enc,seed,
                beta0=b,gamma=g,checkpoints=[40,100,200,300,400,500,600])
    return out

if __name__=='__main__':
    rows=[]
    with ProcessPoolExecutor(3) as pool:
        for row in pool.map(run,range(5001,5009)):
            rows.append(row)
            OUT.write_text(json.dumps(dict(matched_beta=MATCH,runs=rows),indent=2))
            print(row['seed'],row['mdl']['ckpt_slots'],row['constant']['ckpt_slots'],flush=True)
