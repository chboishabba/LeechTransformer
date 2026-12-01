import torch
import pytest
from scripts.x369_teacher_geometry import (
    gram_readout, relational_loss, fit_charts, split, transport, cycle_defect,
    topk_bucket_loss, student_objective)


def test_gram_rotation_and_sign_collision():
    g=torch.Generator().manual_seed(42)
    x=torch.randn(12,6,generator=g,dtype=torch.float64)
    q,_=torch.linalg.qr(torch.randn(6,6,generator=g,dtype=x.dtype))
    assert relational_loss(x,x@q)<1e-28
    assert torch.equal(gram_readout(x),gram_readout(-x))
    assert not torch.equal(x,-x)


def test_unequal_width_fit_and_signed_residual():
    g=torch.Generator().manual_seed(12)
    x=torch.randn(24,4,generator=g,dtype=torch.float64)
    q,_=torch.linalg.qr(torch.randn(7,4,generator=g,dtype=x.dtype))
    y=x@q.T
    a,b=fit_charts(x[:16],y[:16],4)
    torch.testing.assert_close(transport(a,b,x[16:]),y[16:])
    z,r=split(b,y[16:]+0.1)
    torch.testing.assert_close(b.decode(z)+r,y[16:]+0.1)
    torch.testing.assert_close(cycle_defect(a,b,a,x[16:]),torch.zeros_like(x[16:]))


def test_bucket_mass_and_gradient():
    l=torch.tensor([[1.,2.,3.,4.]],requires_grad=True)
    p=l.detach().softmax(-1)
    ids=torch.tensor([[3,2]])
    loss=topk_bucket_loss(l,ids,p.gather(-1,ids),p[:,:2].sum(-1))
    assert abs(float(loss))<1e-6
    loss.backward()
    assert torch.isfinite(l.grad).all()
    with pytest.raises(ValueError):
        topk_bucket_loss(l,ids,p.gather(-1,ids),torch.zeros(1))


def test_student_gradient_with_different_width():
    class Mock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.e=torch.nn.Embedding(8,6)
            self.head=torch.nn.Linear(6,8)
        def forward(self,inputs,targets):
            h=self.e(inputs); l=self.head(h)
            return l,h,torch.nn.functional.cross_entropy(l.flatten(0,1),targets.flatten()),None
    m=Mock()
    x=torch.tensor([[0,1,2]])
    t=torch.randn(3,4,requires_grad=True)
    a=torch.tensor([[0,0],[0,1],[0,2]])
    loss,_=student_objective(m,x,x,a,t)
    loss.backward()
    assert t.grad is None
    assert m.e.weight.grad is not None
    assert torch.isfinite(m.e.weight.grad).all()


def test_operator_cut_and_direct_head_seed():
    from scripts.x369_teacher_geometry import pullback_attention_head, leech_head_seed
    from types import SimpleNamespace
    g = torch.Generator().manual_seed(91)
    def rand(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float64)
    dt, ds, dh = 32, 24, 24
    lift, project = rand(dt, ds), rand(ds, dt)
    wq, wk, wv, wo = rand(28, dt), rand(28, dt), rand(26, dt), rand(dt, 26)
    scale = 28**-0.5
    args = (wq, wk, wv, wo, lift, project)
    kw = dict(source_scale=scale, source_kind="linear_biasfree_position_independent")
    score, value = pullback_attention_head(*args, 8, **kw)
    expected_qk = (wq @ lift).T @ (wk @ lift) * scale
    expected_ov = (project @ wo) @ (wv @ lift)
    torch.testing.assert_close(score.retained()+score.residual(), expected_qk)
    torch.testing.assert_close(value.retained()+value.residual(), expected_ov)
    assert torch.linalg.matrix_rank(score.retained()) <= 8
    x = rand(ds, 3)
    torch.testing.assert_close(score.apply(x, True), expected_qk @ x)
    with pytest.raises(ValueError):
        pullback_attention_head(*args, 8, source_scale=scale, source_kind="rope")
    score, value = pullback_attention_head(*args, dh, **kw)
    kernel = torch.eye(24, dtype=torch.float64) + rand(24,24)*0.01
    m = SimpleNamespace(head_dim=dh, num_blocks=1, scale=dh**-0.5,
                        W_leech=kernel, qkv=SimpleNamespace(in_features=ds, bias=None),
                        out=SimpleNamespace(bias=None))
    q,k,v,o = leech_head_seed(m, score, value)
    torch.testing.assert_close(q.T @ kernel @ kernel.T @ k * m.scale, expected_qk)
    torch.testing.assert_close(o @ v, expected_ov)
    # Consumer, not merely factor parity: causal attention and value readout.
    history = rand(ds, 7)
    mask = torch.ones(7, 7, dtype=torch.bool).tril()
    a = (history.T @ expected_qk @ history).masked_fill(~mask, -torch.inf).softmax(-1)
    b = (history.T @ q.T @ kernel @ kernel.T @ k @ history*m.scale).masked_fill(~mask, -torch.inf).softmax(-1)
    torch.testing.assert_close(expected_ov @ history @ a.T, o @ v @ history @ b.T)


def test_plato_key_original_scale_and_heldout_rotation():
    from scripts.x369_teacher_geometry import fit_plato_key
    g=torch.Generator().manual_seed(77)
    x=torch.randn(30,6,generator=g,dtype=torch.float64)
    q,_=torch.linalg.qr(torch.randn(6,6,generator=g,dtype=x.dtype))
    y=3*x@q+2
    m=fit_plato_key(x[:20],y[:20])
    torch.testing.assert_close(m.scale,x.new_tensor(3.))
    torch.testing.assert_close(m(x[20:]),y[20:])


def test_jepa_spectral_whitening_and_nonunique_refusal():
    from scripts.x369_teacher_geometry import spectral_positive_chart
    # symmetric stochastic graph with nonconstant eigenvalues .6,.2,0
    a=torch.tensor([[1,1,1,1],[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]],dtype=torch.float64)/2
    p=(a @ torch.diag(torch.tensor([1.,.6,.2,0.],dtype=a.dtype)) @ a.T)/4
    f,gap,K=spectral_positive_chart(p,1)
    torch.testing.assert_close(gap,a.new_tensor(.4))
    torch.testing.assert_close(f.mean(0),a.new_zeros(1))
    torch.testing.assert_close(f.T@f/4,a.new_ones(1,1))
    torch.testing.assert_close(K@f,.6*f)
    with pytest.raises(ValueError):
        spectral_positive_chart(torch.ones_like(p)/16,1)


def test_teacher_fusion_mandatory_specialist_and_residual_reopening():
    from scripts.x369_teacher_geometry import fuse_teacher_consumers
    v=torch.tensor([[1.,0.],[-1.,0.],[0.,4.]])
    q=torch.tensor([5.,4.,-2.])
    available=torch.tensor([True,True,True])
    mandatory=torch.tensor([False,False,True])
    f=fuse_teacher_consumers(v,q,available,2,mandatory)
    assert f.weights[2]>0 and f.weights[1]==0
    for i in range(3):
        torch.testing.assert_close(f.reopen(i),v[i])
    with pytest.raises(ValueError):
        fuse_teacher_consumers(v,q,available,1,torch.tensor([True,False,True]))
    with pytest.raises(ValueError):
        fuse_teacher_consumers(v,q,~available,2)
