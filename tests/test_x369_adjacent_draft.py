import itertools
import torch
from scripts.x369_adjacent_draft import AdjacentWrite,greedy_commit,verified_round


def test_zero_write_and_local_dependency():
    torch.manual_seed(369)
    m=AdjacentWrite(6,3)
    x=torch.randn(1,7,6)
    y,z=m(x,2)
    assert torch.equal(y,x)
    with torch.no_grad():m.gain.fill_(1)
    y,_=m(x,2)
    assert torch.equal(y[:,:3],x[:,:3])
    changed=x.clone();changed[:,4]+=2
    other,_=m(changed,2)
    assert torch.equal(y[:,:4],other[:,:4])
    assert torch.equal(y[:,6:],other[:,6:])
    assert not torch.equal(y[:,5],other[:,5])
    target=torch.randn_like(z,requires_grad=True)
    m.embedding_loss(z,target).backward()
    assert target.grad is None and m.predict.weight.grad is not None


def test_exhaustive_commit():
    # Independent oracle, finite drafts, every target choice and budget.
    for n in range(4):
        for d in itertools.product(range(3),repeat=n):
            for t in itertools.product(range(3),repeat=n+1):
                for budget in range(1,n+2):
                    stop=next((i for i in range(n) if d[i]!=t[i] or t[i]==2),n)
                    consumed=t[:min(stop+1,budget)]
                    eos=2 in consumed
                    if eos:consumed=consumed[:consumed.index(2)]
                    out,accepted,ended=greedy_commit(d,t,2,budget)
                    assert out==list(consumed) and ended==eos
                    assert accepted==min(stop,len(consumed))


def test_real_causal_logit_boundary():
    # Causal transition depending on cumulative prefix, not only last token.
    def forward(x):
        next_token=x.cumsum(-1).remainder(4)
        return torch.nn.functional.one_hot(next_token,5).float()
    prefix=torch.tensor([[1,2]])
    for d in itertools.product(range(5),repeat=3):
        draft=torch.tensor([d])
        for budget in range(1,5):
            out,_,ended=verified_round(forward,prefix,draft,4,budget)
            serial=prefix.clone()
            expected=[]
            for _ in range(len(out)):
                token=int(forward(serial)[0,-1].argmax())
                expected.append(token)
                serial=torch.cat((serial,torch.tensor([[token]])),1)
            assert out==expected and not ended and len(out)>0
