import torch
import pytest
from models.x369_dyadic_e8_tiles import encode,decode,reopen,payload,archive_words,restore_archive
from models.x369_reduced_connectome import ReducedConnectome,split_tiles,to_wave,from_wave
from models.x369_packed_e8_action import PackedE8Action
from models.x369_connectome_consumer_cut import envelope,replay_cut

def test_exact_archive_and_packed():
    g=torch.Generator().manual_seed(369)
    x=torch.randn(9,8,8,generator=g);x[0].zero_();x[0,0,0]=-0.
    h,c=encode(x);a=archive_words(x,h)
    assert torch.equal(reopen(h,c).view(torch.int32),x.view(torch.int32))
    assert torch.equal(restore_archive(h,a).view(torch.int32),x.view(torch.int32))
    assert len(a["payload"])<=x.numel()*4
    bad=h["code"].clone();bad[0,0,0]+=1
    with pytest.raises(ValueError):decode(bad,h["exponent"])
    with torch.no_grad():
        p=PackedE8Action(torch.arange(9),h["code"],h["exponent"],24,chunk=3).eval()
        v=torch.randn(24,2,generator=g)
        m=decode(h["code"],h["exponent"]).reshape(3,3,8,8).transpose(1,2).reshape(24,24)
        torch.testing.assert_close(p(v),m@v,atol=2e-5,rtol=2e-5)
        assert p.bytes()<x.numel()*4+9*8

@pytest.mark.parametrize("rank",[24,48,96])
def test_sensory_increment_and_cut(rank):
    g=torch.Generator().manual_seed(rank)
    def rnd(*shape):return .1*torch.randn(*shape,generator=g,dtype=torch.float64)
    q=torch.linalg.qr(rnd(rank*2+3,rank)).Q
    w=rnd(q.shape[0],q.shape[0]);s=torch.arange(13)
    D=(w@q)[s];P=q[s].T
    z=rnd(rank,1);u=rnd(13,1);v=w@q@z;forced=v.clone();forced[s]+=u
    torch.testing.assert_close(P@(torch.tanh(D@z+u)-torch.tanh(D@z)),
        q.T@(torch.tanh(forced)-torch.tanh(v)),atol=1e-12,rtol=1e-12)
    M,C=rnd(rank,rank),rnd(rank,rank);B=torch.zeros(rank,13,dtype=z.dtype)
    R,H=rnd(6,rank),rnd(4,rank);k=(rank//8)**2
    full={n:split_tiles(v,k)[0] for n,v in (("M",M),("C",C))}
    hot={n:split_tiles(v,k-1)[0] for n,v in (("M",M),("C",C))}
    def core(t):return ReducedConnectome(t["M"],t["C"],B,R,H,alpha=.6,source_identity="fixture",D=D,P=P)
    original=core(full);compact=core(hot);state=to_wave(z.T).T
    y,logits=original.sensor_step(state,u)
    expected=.4*z+.6*(M@torch.tanh(C@z)+P@(torch.tanh(D@z+u)-torch.tanh(D@z)))
    torch.testing.assert_close(from_wave(y.T).T,expected,atol=1e-12,rtol=1e-12)
    env=envelope(full,hot)
    _,rec=replay_cut(compact,[u]*5,state,env,readback_limit=100.)
    a=b=state
    for step in rec:
        a,la=original.sensor_step(a,u);b,lb=compact.sensor_step(b,u)
        assert float((a-b).norm())<=step["state_error_bound"]+1e-12
        if step["paid"]:assert la.argmax()==lb.argmax()
