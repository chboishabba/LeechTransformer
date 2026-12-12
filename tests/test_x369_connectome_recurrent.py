import pytest
import torch
from models.x369_connectome_recurrent import ConnectomeRecurrent


def fixture(group,device):
    q=3 if group=="c3" else 9
    n=q+2
    # Complete directed translation orbit, one exceptional source word.
    # Incomplete cross-block edges and partial final block stay private.
    c=list(range(q))
    r=[(i+1)%3 if q==3 else ((i//3+1)%3)*3+i%3 for i in c]
    r += [q,q+1,0]; c += [0,q,q+1]
    w=[0.25]*(q-1)+[-0.75,0.5,-0.0,-0.125]
    rows=torch.tensor(r,device=device); cols=torch.tensor(c,device=device)
    w=torch.tensor(w,dtype=torch.float64,device=device)
    ports=torch.eye(n,dtype=w.dtype,device=device)[:2]
    m=ConnectomeRecurrent(rows,cols,w,ports,source_identity="finite-fixture",
                         alpha=.6,group=group)
    return m,w


def sparse(m,x,w):
    return torch.zeros_like(x).index_add(0,m.rows,w[:,None]*x[m.cols])


@pytest.mark.parametrize("device",["cpu"]+["cuda"]*int(torch.cuda.is_available()))
@pytest.mark.parametrize("group",["c3","c3xc3"])
def test_source_and_trajectory(group,device):
    m,w=fixture(group,device)
    assert m.gen.numel()==1
    assert torch.equal(m.weights().view(torch.int64),w.view(torch.int64))
    x=torch.arange(m.n*2,dtype=w.dtype,device=device).reshape(m.n,2)/10
    d=torch.sin(torch.arange(7*m.n*2,dtype=w.dtype,device=device)).reshape(7,m.n,2)
    z=x; expected=[]
    for u in d:
        z=(1-m.alpha)*z+m.alpha*torch.tanh(sparse(m,z,w)+u)
        expected.append(m.ports@z)
    actual,outputs=m(d,x)
    torch.testing.assert_close(actual,z,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(outputs,torch.stack(expected),rtol=1e-12,atol=1e-12)
    middle,first=m(d[:3],x)
    final,last=m(d[3:],middle)
    # GPU indexed accumulation need not be bitwise deterministic.
    tol=0 if device=='cpu' else 1e-12
    torch.testing.assert_close(final,actual,rtol=tol,atol=tol)
    torch.testing.assert_close(torch.cat((first,last)),outputs,rtol=tol,atol=tol)
    reset,_=m(d[3:])
    assert not torch.allclose(reset,final)


@pytest.mark.parametrize("group",["c3","c3xc3"])
def test_generator_and_private_gradient(group):
    m,w=fixture(group,"cpu")
    x=torch.arange(1,m.n+1,dtype=w.dtype)[:,None]
    loss=m.action(x).sum()
    gg,rg=torch.autograd.grad(loss,(m.gen,m.res))
    expected=torch.zeros_like(m.gen).index_add(0,m.tied_gen,x[m.cols[m.tied_ids],0])
    torch.testing.assert_close(gg,expected,rtol=0,atol=0)
    torch.testing.assert_close(rg,x[m.cols[m.res_ids],0],rtol=0,atol=0)
    with torch.no_grad():
        m.gen.add_(.125);m.res.sub_(.0625)
    torch.testing.assert_close(m.action(x),sparse(m,x,m.weights()),rtol=1e-12,atol=1e-12)


def test_empty_and_invalid_graph():
    ids=torch.empty(0,dtype=torch.long)
    w=torch.empty(0,dtype=torch.float64)
    p=torch.ones((1,2),dtype=w.dtype)
    m=ConnectomeRecurrent(ids,ids,w,p,source_identity="empty",alpha=1)
    assert torch.equal(m.action(p.T),torch.zeros_like(p.T))
    with pytest.raises(ValueError):
        ConnectomeRecurrent(torch.tensor([0,0]),torch.tensor([1,1]),
            torch.ones(2,dtype=w.dtype),p,source_identity="duplicate",alpha=1)


def test_state_dict_roundtrip():
    m,w=fixture("c3xc3","cpu");n,_=fixture("c3xc3","cpu")
    with torch.no_grad():
        m.gen.add_(.1);m.res.sub_(.2)
    n.load_state_dict(m.state_dict())
    assert torch.equal(n.weights().view(torch.int64),m.weights().view(torch.int64))
