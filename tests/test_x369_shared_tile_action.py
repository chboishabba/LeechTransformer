import pytest
import torch
from models.x369_shared_tile_action import share_exact,expand,SharedTileAction,words

@pytest.mark.parametrize("rank",[24,48,96,192,384])
@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
def test_exact_shared_action(rank,dtype):
    for seed in range(5):
        g=torch.Generator().manual_seed(rank+seed);k=rank//8
        ids=torch.arange(k*k);ids=ids[torch.rand(k*k,generator=g)<.8]
        base=torch.randn(2,8,8,generator=g,dtype=dtype)*.1;base[0,0,0]=-0.
        v=base[ids%2].clone();v[-1]=torch.randn(8,8,generator=g,dtype=dtype)*.1
        p=dict(rank=rank,ids=ids,values=v);q,info=share_exact(p)
        assert q.get("layout")=="exact_dictionary_v1"
        assert torch.equal(words(expand(q)["values"]),words(v))
        a=SharedTileAction(q);x=torch.randn(rank,3,generator=g,dtype=dtype);z=x.reshape(k,8,-1)
        y=a(x);ref=torch.zeros_like(z).index_add(0,ids//k,torch.bmm(v,z[ids%k])).reshape_as(x)
        tol=1e-5 if dtype==torch.float32 else 1e-12
        torch.testing.assert_close(y,ref,atol=tol,rtol=tol)
        b=a.values.detach().clone().requires_grad_();idx=q["gen"][q["group"]]
        ry=torch.zeros_like(z).index_add(0,ids//k,torch.bmm(b[idx],z[ids%k])).reshape_as(x)
        probe=torch.randn(y.shape,generator=g,dtype=dtype)
        gg=torch.autograd.grad((y*probe).sum(),a.values)[0];rg=torch.autograd.grad((ry*probe).sum(),b)[0]
        torch.testing.assert_close(gg,rg,atol=tol*10,rtol=tol*10)
        expected=torch.zeros_like(b).index_add(0,idx,torch.bmm(probe.reshape(k,8,-1)[ids//k],z[ids%k].transpose(1,2))/3)
        torch.testing.assert_close(a.local_activity(x,probe),expected,atol=tol*10,rtol=tol*10)
        assert a.bytes()==info["selected_bytes"]
        p["values"]=torch.randn(v.shape,generator=g,dtype=dtype)
        assert share_exact(p)[1]["mode"]=="literal"

def test_private_signed_zero_and_invalid_support():
    v=torch.zeros(9,8,8);v[0,0,0]=-0.
    p=dict(rank=24,ids=torch.arange(9),values=v)
    q,info=share_exact(p)
    assert info["generators"]==2
    assert torch.equal(words(expand(q)["values"]),words(v))
    bad=dict(q,src=q["src"].clone());bad["src"][1]=bad["src"][2]
    with pytest.raises(ValueError):SharedTileAction(bad)
