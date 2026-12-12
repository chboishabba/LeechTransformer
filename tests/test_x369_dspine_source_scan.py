import itertools
import math
import torch
import pytest
from scripts.x369_dspine_source import SourceInjection,transfer_table,unit,embedding_loss,dist_loss
from scripts.x369_dspine_transition_scan import compact_rows,serial,scan,tiled_maps


def fixture():
    torch.manual_seed(369)
    head=torch.randn(23,8,dtype=torch.float64)
    table,p,mu,e=transfer_table(head,4)
    return head,table,p,mu,e,SourceInjection(p,3,5)


def test_transfer_and_source_write():
    head,c,p,mu,e,m=fixture()
    torch.testing.assert_close(c,unit(((unit(head)-mu)@p.T)/e.sqrt()))
    w=((unit(head)-mu)@p.T)/e.sqrt()
    torch.testing.assert_close(w.T@w,torch.eye(4,dtype=head.dtype))
    u=torch.randn(2,7,8,dtype=head.dtype)
    anchor=2*c[torch.tensor([0,1])]
    assert torch.equal(m(0,u,anchor),u)
    with torch.no_grad():
        m.write[0].weight.normal_();m.Gp.weight.normal_()
    z=m.feature(0,u)
    pred=torch.cat((anchor[:,None],z[:,1:-1]),1)
    expected=u[:,1:]+u[:,1:].square().mean(-1,keepdim=True).sqrt()*m.write[0](torch.sigmoid(m.Gq(z[:,1:])+m.Gp(pred)+m.b)*m.A(pred))
    got=m(0,u,anchor)
    torch.testing.assert_close(got[:,1:],expected)
    assert torch.equal(got[:,0],u[:,0])
    changed=u.clone();changed[:,4]+=1
    torch.testing.assert_close(m(0,changed,anchor)[:,:4],got[:,:4])
    substitution=2*c[torch.arange(12).reshape(2,6)]
    mask=torch.ones(2,6,dtype=torch.bool)
    torch.testing.assert_close(m(0,u,anchor,substitution,mask)[:,1:],m.last_write(0,u[:,1:],z[:,1:],substitution))


def test_losses_and_guard():
    f=torch.randn(3,2,4,dtype=torch.float64,requires_grad=True)
    t=torch.randn(2,4,dtype=f.dtype,requires_grad=True)
    w=torch.tensor([1.,.5],dtype=f.dtype)
    loss=embedding_loss(f,t,w)
    expected=sum((w*(1-torch.nn.functional.cosine_similarity(v,t,dim=-1))).sum() for v in f)
    torch.testing.assert_close(loss,expected)
    loss.backward();assert t.grad is None and f.grad is not None
    logits=torch.tensor([[1.,2.,3.],[2.,4.,1.]],requires_grad=True)
    p=torch.tensor([[.1,.2,.3],[.3,.1,.2]],requires_grad=True)
    y=torch.tensor([2,0]);a=.4
    d=dist_loss(logits,p,y,w.float(),a)
    q=logits.softmax(-1)
    torch.testing.assert_close(d,(w.float()*(-a*q[range(2),y].log()+(1-a)*(q-p/p.sum(-1,keepdim=True)).abs().sum(-1))).sum())
    d.backward();assert p.grad is None and logits.grad is not None
    with pytest.raises(ValueError):dist_loss(logits,p,torch.tensor([3,0]),w.float(),a)


def test_ordered_scan_exhaustive_and_random():
    all_maps=list(itertools.product(range(2),repeat=2))
    for b in range(1,6):
        for rows in itertools.product(all_maps,repeat=b):
            m=torch.tensor(rows)
            for start in range(2):assert torch.equal(scan(m,start),serial(m,start))
    g=torch.Generator().manual_seed(369)
    for b in (1,2,3,5,8,9,17,33):
        for k in (1,2,3,7,16):
            for _ in range(4):
                m=torch.randint(k,(b,k),generator=g)
                for start in range(k):assert torch.equal(scan(m,start),serial(m,start))


def test_tiled_source_cache():
    head,c,p,mu,e,m=fixture()
    with torch.no_grad():
        m.write[-1].weight.normal_();m.Gp.weight.normal_()
    norm=lambda x:x/(x.square().mean(-1,keepdim=True)+1e-6).sqrt()
    for b in (1,3,7,16):
        for k in (1,2,5,8):
            u=torch.randn(b,8,dtype=head.dtype)
            z=m.feature(2,u)
            current=torch.stack([torch.randperm(len(head))[:k] for _ in range(b)])
            previous=torch.cat((torch.zeros(1,k,dtype=torch.long),current[:-1]),0)
            scores=torch.stack([m.pair_scores(2,u[i],z[i],previous[i],current[i],c,head,norm) for i in range(b)])
            dense=compact_rows(scores)
            for tile in (1,3,8):
                compact=tiled_maps(m,2,u,z,previous,current,c,head,norm,tile)
                assert torch.equal(compact,dense)
                assert torch.equal(scan(compact,0),serial(dense,0))
