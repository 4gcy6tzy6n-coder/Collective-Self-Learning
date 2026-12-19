"""Mechanical checks for the P0 data, causal model, context readout and replay payload."""
import torch
from metaphase_v3.exp_dynamic_transformer_p0_knockout import (
    make_separated_nonadjacent_regimes, StrictlyCausalMetaPhaseTransformer, set_seed
)


@torch.no_grad()
def check():
    torch.set_num_threads(1)
    for seed in range(800,808):
        set_seed(seed)
        model=StrictlyCausalMetaPhaseTransformer()
        assert sum(b.numel()*b.element_size() for b in model.buffers())==9232
        for name,(x,y,t,u) in make_separated_nonadjacent_regimes(seed=seed+2000).items():
            for a,b in [(x,y),(t,u)]:
                z=torch.cat([a,b[:,None]],dim=1)
                assert torch.equal(z,z.byte().long())
                v=a[:,4:6][a[:,1:3]==a[:,-1:]]
                assert torch.equal(b,{'A':v,'B':(v+3)%8,'C':7-v}[name])
            for k in range(1,7):
                q=x[:24].clone()
                q[:,k:]=q.flip(0)[:,k:]
                h=model.tok_emb(torch.cat([x[:24],q]))+model.pos_emb
                for block in model.blocks:
                    h=block(h)
                    torch.testing.assert_close(h[:24,:k],h[24:,:k],atol=1e-5,rtol=1e-5)
            ctx=model.encode(t)[1]
            torch.testing.assert_close(ctx,ctx[:1].expand_as(ctx),atol=1e-5,rtol=1e-5)
    print('PASS: all 8 seeds, 3 regimes, 6 prefix cuts, both layers, labels and uint8 round-trip.')


if __name__=='__main__':
    check()
