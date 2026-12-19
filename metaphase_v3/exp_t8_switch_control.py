"""Control actual switch count by rejecting adjacent functional duplicates."""
import json,math
from concurrent.futures import ProcessPoolExecutor
import torch
import numpy as np
from metaphase_v3.exp_t8_effective_audit import ROOT,J,H,e
OUT=ROOT/'t8_switch_control.json'

def run(seed):
    torch.set_num_threads(1)
    splits=e.make_strictly_disjoint_splits(seed+51)
    bb=e.pretrain_backbone(splits,seed+51)
    rows=[]
    for k in J['K_effs']:
        rng=np.random.default_rng(seed+900+k*37)
        chosen=[0]+rng.choice(e.DISTINCT_POOL[1:],size=k-1,replace=False).tolist()
        nom=[chosen[i%k] for i in range(8)]
        old=rng.permutation(nom).tolist()+rng.permutation(nom).tolist()
        equal=[]
        for _ in range(2):
            while True:
                part=rng.permutation(nom).tolist()
                seq=equal+part
                if all(a!=b for a,b in zip(seq,seq[1:])):
                    equal=seq
                    break
        assert len(equal)==16
        for design,seq in [('original',old),('equal',equal)]:
            enc,_=e.encode_stream_from_spec(bb,splits,[(r,60,i>=8) for i,r in enumerate(seq)],16,seed+k)
            for name,h,gamma in [('log',H,.15),('matched',H+.15*math.log(6),0)]:
                r=e.run_blind_effective_stream(enc,seed,h,gamma=gamma)
                rows.append(dict(seed=seed,k=k,design=design,policy=name,seq=seq,**r))
    return rows

if __name__=='__main__':
    rows=[]
    with ProcessPoolExecutor(3) as pool:
        for group in pool.map(run,J['test_seeds']):
            rows.extend(group)
            OUT.write_text(json.dumps(rows,indent=2))
            print(group[0]['seed'],flush=True)
