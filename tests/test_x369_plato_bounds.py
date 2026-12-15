import itertools
import pytest
import torch
from scripts.x369_plato_bounds import (finite_key_ceiling,linear_rank_frontier,
    fit_reduced_rank_map,predict_reduced_rank,affine_margin_certificate)


def test_finite_oracle_and_collisions_exhaustively():
    for bits in itertools.product((False,True),repeat=6):
        a=torch.tensor(bits).reshape(3,2)
        result=finite_key_ceiling(a,[0,0,1])
        expected=max(sum(int(a[i,k if i<2 else l]) for i in range(3))
                     for k,l in itertools.product(range(2),repeat=2))
        assert result["fibre_oracle"]==expected
        assert result["independent_oracle"]>=expected
    with pytest.raises(ValueError):finite_key_ceiling(torch.ones(3,2))


def test_rank_frontier_exact_fixture():
    a=torch.diag(torch.tensor([4.,3.,1.],dtype=torch.float64))
    r=linear_rank_frontier(a,[0,1,2,3])
    assert [v["minimum_squared_error"] for v in r]==[26.,10.,1.,0.]
    assert r[2]["retained_energy"]==25/26


def test_reduced_rank_optimal_error_and_heldout():
    g=torch.Generator().manual_seed(369)
    x=torch.randn(40,8,generator=g,dtype=torch.float64)
    u=torch.randn(8,3,generator=g,dtype=x.dtype)
    v=torch.randn(3,6,generator=g,dtype=x.dtype)
    y=x@u@v+2
    fit=fit_reduced_rank_map(x[:30],y[:30],3)
    torch.testing.assert_close(predict_reduced_rank(fit,x[30:]),y[30:])
    one=fit_reduced_rank_map(x[:30],y[:30],1)
    pred=predict_reduced_rank(one,x[:30])
    torch.testing.assert_close((pred-y[:30]).square().sum(),one["train_minimum_squared_error"])
    assert one["rank_tail_squared_error"]>0


def test_unreachable_output_component():
    x=torch.tensor([[-1.],[0.],[1.]],dtype=torch.float64)
    y=torch.tensor([[1.],[-2.],[1.]],dtype=x.dtype)
    p=fit_reduced_rank_map(x,y,1)
    torch.testing.assert_close(p["train_minimum_squared_error"],y.square().sum())
    torch.testing.assert_close(predict_reduced_rank(p,x),torch.zeros_like(y),atol=1e-12,rtol=0)


def test_strict_margin_certificate():
    logits=torch.tensor([[3.,1.],[2.,1.],[1.,1.]])
    result=affine_margin_certificate(logits,torch.tensor([0,0,0]),torch.tensor([.9,.5,0.]))
    assert result.tolist()==[True,False,False]
