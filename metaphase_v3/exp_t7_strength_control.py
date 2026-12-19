"""Post hoc paired 600-segment sensitivity at matched strength m=3."""
from concurrent.futures import ProcessPoolExecutor
import json, math
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from metaphase_v3 import exp_theorem7_homeostasis_and_hardware as e
from metaphase_v3.exp_proposition6_grand_slam import run_spine_policy

MATCH=.25+math.log(4)
OUT=Path(__file__).resolve().parents[1]/'results_v3'/'t7_strength_control.json'

def run(seed):
    torch.set_num_threads(1)
    splits=e.make_strictly_disjoint_splits(seed+31)
    model=e.pretrain_backbone(splits,seed+31)
    rng=np.random.default_rng(seed+600)
    spec=[]
    prev=-1
    for i in range(600):
        r=int(rng.choice([x for x in range(3) if x!=prev]))
        spec.append((r,int(rng.integers(35,56)),i>=3))
        prev=r
    enc,_=e.encode_stream_from_spec(model,splits,spec,16,seed+31,noise_rate=.15)
    checks=[100,200,400,500,600]
    with patch.object(e,'B_CLIP',math.inf):
        raw=e.run_homeostasis_policy('Bounded_MDL_Thm7A',enc,seed,checkpoints=checks)
    # All visited thresholds below B imply equal decisions by induction.
    assert .25+math.log1p(raw['max_slots_ever']) < e.B_CLIP
    const=run_spine_policy('const_beta',enc,seed,beta0=MATCH,checkpoints=checks)
    return dict(seed=seed,steps=len(enc),unclipped=raw,constant=const)

if __name__=='__main__':
    rows=[]
    with ProcessPoolExecutor(3) as pool:
        for r in pool.map(run,range(6001,6009)):
            rows.append(r)
            OUT.write_text(json.dumps(dict(beta=MATCH,rows=rows),indent=2))
            print(r['seed'],r['unclipped']['n_slots_final'],r['constant']['n_slots_final'],flush=True)
