import pytest
import torch
from models.x369_reduced_connectome import (
    to_wave,from_wave,conjugate,split_tiles,E8TileAction,ReducedConnectome)


@pytest.mark.parametrize("rank",[24,48,96])
def test_wave_and_tiles(rank):
    g=torch.Generator().manual_seed(rank)
    a=torch.randn(rank,rank,generator=g,dtype=torch.float64)
    x=torch.randn(rank,3,generator=g,dtype=a.dtype)
    torch.testing.assert_close(from_wave(to_wave(x.T)),x.T,rtol=1e-12,atol=1e-12)
    hot,cold=split_tiles(a,(rank//8)**2//2)
    y=E8TileAction(hot)(to_wave(x.T).T)+E8TileAction(cold)(to_wave(x.T).T)
    torch.testing.assert_close(from_wave(y.T).T,a@x,rtol=1e-12,atol=1e-12)
    assert not set(hot["ids"].tolist())&set(cold["ids"].tolist())
    err=(E8TileAction(cold)(to_wave(x.T).T)).norm()
    assert float(err)<=cold["omitted_frobenius"]*float(x.norm())+1e-10


@pytest.mark.parametrize("rank",[24,48])
def test_recurrent_compact_equivalence(rank):
    g=torch.Generator().manual_seed(7)
    def rand(*shape):return torch.randn(*shape,generator=g,dtype=torch.float64)*.1
    M,C=rand(rank,rank),rand(rank,rank)
    B,R,H=rand(rank,13),rand(6,rank),rand(4,rank)
    tiles=(rank//8)**2
    model=ReducedConnectome(split_tiles(M,tiles)[0],split_tiles(C,tiles)[0],B,R,H,
        alpha=.6,source_identity="finite fixture")
    x=rand(rank,2);z=to_wave(x.T).T
    for _ in range(5):
        u=rand(13,2)
        x=.4*x+.6*(M@torch.tanh(C@x+B@u))
        z,logits=model.sensor_step(z,u)
        torch.testing.assert_close(from_wave(z.T).T,x,rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(logits,R@x,rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(model.read_state(z),(H@x).T,rtol=1e-12,atol=1e-12)
    logits.square().sum().backward()
    assert model.M.values.grad is not None and model.C.values.grad is not None
    assert model.M.values.grad.abs().sum()>0 and model.C.values.grad.abs().sum()>0
