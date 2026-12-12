"""Exact reference checks for the source-bound packed route. No GPU/CI."""
from fractions import Fraction as F
from itertools import product
from random import Random
from models.x369_ternary_source_route import pack, planes, reduce, pull

def test_exhaustive_pull():
    for x in product((-1,0,1),repeat=3):
        for h in product((-1,0,1),repeat=3):
            for w in product((-1,0,1),repeat=3):
                a,b,c=x; A,B,C=h; u,v,z=w
                assert sum(q*r for q,r in zip(pull(x,w),h)) == (
                    u*(b*A+c*B+a*C)+v*(b*B+c*C+a*A)+z*(b*C+c*A+a*B))

def test_weighted_planes():
    rng=Random(369)
    for n in (3,30,33,63,96,384):
        for _ in range(200):
            x=[rng.randrange(-1,2) for _ in range(n)]
            h=[rng.randrange(-1,2) for _ in range(n)]
            coeff=[[F(rng.randint(-1000,1000),2**rng.randrange(25)) for _ in range(n)] for _ in range(3)]
            rows=[coeff[0],pull(x,coeff[1]),coeff[2]]
            scale,p=planes(rows); H=pack(h)
            for i in range(3):
                assert F(reduce(H,p[i],i==0),scale)==sum(
                    v*(abs(t) if i==0 else t) for v,t in zip(rows[i],h))

def test_actual_source_adapter():
    import torch
    from models.history_orbit_moe import HistoryOrbitMoE
    model=HistoryOrbitMoE(d_model=6,num_experts=4,top_k=2,route_geometry="c2_c3_residual").double()
    with torch.no_grad():
        model.router.weight.zero_(); model.router.bias.fill_(7)
        model.c3_residual_weight.fill_(0.5)
        model.orientation.weight.fill_(0.25)
        model.expert_bias.copy_(torch.tensor([0.,20.,40.,60.]))
        x=(1,0,-1,1,1,0)
        h=((-1,0,1,0,0,0),(1,1,1,1,1,1),(-1,-1,-1,-1,-1,-1),(0,0,0,0,0,0))
        ids,signs,scores=model.compile_ternary_route(x).decisions(h)
        X=torch.tensor([x],dtype=torch.double)
        H=torch.tensor([h],dtype=torch.double)
        source_ids,_=model.select_source_experts(X,H)
        assert tuple(source_ids[0].tolist())==ids
        for e,s in zip(ids,signs):
            _,_,sign=model.local_transport(e,X,H[:,e])
            assert sign.item()==s
