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
