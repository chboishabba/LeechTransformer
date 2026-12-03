import pytest
import torch
from models.x369_connectome_directional_cut import geometry,full_at,box_step

@pytest.mark.parametrize("rank",[24,48,96])
@pytest.mark.parametrize("corrected",[False,True])
def test_reciprocal_input_box(rank,corrected):
    g=torch.Generator().manual_seed(rank)
    def rnd(*shape):return torch.randn(*shape,generator=g,dtype=torch.float64)*.1
    chart=dict(M=rnd(rank,rank),C=rnd(rank,rank),B=rnd(rank,13),
               R=rnd(6,rank),H=rnd(4,rank))
    if corrected:chart.update(B=torch.zeros_like(chart["B"]),D=rnd(13,rank),P=rnd(rank,13))
    geom=geometry(chart);alpha=.6
    for _ in range(12):
        z,u=rnd(rank,1),rnd(13,1);r,du=rnd(rank,1).abs(),rnd(13,1).abs()
        center,_,_=full_at(geom,z,u,alpha);hot=center+rnd(rank,1)*.01
        bound=box_step(geom,z,u,r,hot,alpha,du)
        for _ in range(16):
            def perturb(t):return (2*torch.rand(t.shape,generator=g,dtype=t.dtype)-1)*t
            exact,_,_=full_at(geom,z+perturb(r),u+perturb(du),alpha)
            assert bool(((exact-hot).abs()<=bound+1e-12).all())
        with pytest.raises(ValueError):box_step(geom,z,u,r,hot,alpha,-du)
