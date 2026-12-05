import itertools
import torch
from scripts.x369_availability_prior import AvailabilityPrior, observed_loss, calibration


def test_censoring_and_gradient():
    x=torch.tensor([[0.,1.,2.],[-1.,0.,1.]],requires_grad=True)
    y=torch.tensor([[1.,float('nan'),0.],[float('nan'),1.,float('nan')]])
    m=torch.isfinite(y)
    loss=observed_loss(x,y,m);loss.backward()
    assert torch.equal(x.grad[~m],torch.zeros_like(x.grad[~m]))
    assert (x.grad[m]!=0).all()
    assert observed_loss(x,y,torch.zeros_like(m)).item()==0
    r=calibration(x,y,m)
    assert [a['observed'] for a in r]==[1,1,1]


def test_low_dim_parallel_head():
    torch.manual_seed(369)
    head=AvailabilityPrior(8,4,5,rank=3)
    h=torch.randn(12,8,requires_grad=True);o=torch.randn(12,4)
    z,logits=head(h,o)
    assert z.shape==(12,3) and logits.shape==(12,5)
    y=(torch.randn_like(logits)>0).float()
    observed_loss(logits,y,torch.ones_like(y,dtype=torch.bool)).backward()
    assert h.grad is not None and h.grad.norm()>0
    assert sum(p.numel() for p in head.parameters())==59


def test_every_censor_pattern():
    for bits in itertools.product([False,True],repeat=6):
        mask=torch.tensor(bits).reshape(2,3)
        a=torch.zeros(2,3,requires_grad=True)
        y=torch.where(mask,torch.ones_like(a),torch.full_like(a,float('nan')))
        loss=observed_loss(a,y,mask);loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(a.grad).all()
        assert torch.equal(a.grad[~mask],torch.zeros_like(a.grad[~mask]))
        assert sum(r['observed'] for r in calibration(a,y,mask))==sum(bits)
