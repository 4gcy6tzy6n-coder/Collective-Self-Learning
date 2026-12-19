"""Count allocated adapter tensors and compare routing traces without editing benchmark."""
import json
from unittest.mock import patch
import torch
from metaphase_v3.exp_virtual_spine_review import exp, ROOT, F, D

def measure(stream,seed,batch,policy):
    slots,opts,trace=[],[],[]
    make=exp.make_dendritic_slot
    adam=torch.optim.AdamW
    def construct(*args,**kwargs):
        slot=make(*args,**kwargs)
        idx=len(slots)
        def record(module,inputs):
            if not torch.is_grad_enabled():
                trace.append((id(inputs[0]),idx))
        slot.register_forward_pre_hook(record)
        slots.append(slot)
        return slot
    def create(*args,**kwargs):
        opt=adam(*args,**kwargs)
        opts.append(opt)
        return opt
    with patch.object(exp,'make_dendritic_slot',construct),patch.object(torch.optim,'AdamW',create):
        rec=exp.run_neural_policy(policy,stream,seed,torch.device('cpu'),batch_size=batch)
    params=sum(p.nbytes for s in slots for p in s.parameters())
    states=sum(t.nbytes for opt in opts for st in opt.state.values() for t in st.values() if torch.is_tensor(t))
    # In every batch, the prediction slot is followed by all instantiated slots in order.
    from itertools import groupby
    selected=[]
    for identity,entries in groupby(trace,key=lambda item:item[0]):
        assert identity==id(stream[len(selected)][3])
        seq=[idx for _,idx in entries]
        assert seq[1:]==list(range(len(seq)-1))
        selected.append(seq[0])
    assert len(selected)==len(stream)
    return dict(params=params,states=states,allocated=params+states,formula=rec['peak_bytes'],
                updates_initialized=sum(bool(o.state) for o in opts),acc=rec['batch_acc']),selected

if __name__=='__main__':
    torch.set_num_threads(1)
    out=[]
    for k,seed,b in [(3,3001,16),(12,3002,16),(3,3501,1)]:
        _,stream,_=exp.build_stream_and_encode(k,seed,torch.device('cpu'),b,(35,160) if b==16 else (180,320))
        f,x=measure(stream,seed,b,F)
        d,y=measure(stream,seed,b,D)
        row=dict(K=k,seed=seed,batch=b,fixed=f,dynamic=d,first_different_prediction_slot=next((i for i,(a,c) in enumerate(zip(x,y)) if a!=c),None))
        out.append(row)
        print(row,flush=True)
        (ROOT/'virtual_spine_state.json').write_text(json.dumps(out,indent=2))
