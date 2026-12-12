import math
import pytest
import torch
from scripts.x369_cns_temporal_alignment import spike_features,audit
from scripts.x369_route_symbol_bank import make,SYMBOLS

def test_spikes_strict_boundary_and_causal_trace():
    t=torch.tensor([0,1,2,2,4,6,7]);n=torch.tensor([0,1,0,2,1,2,0])
    b=torch.tensor([0,2,4,8]);p=torch.tensor([0,1,-1])
    taus=[.2,.9];s=.1
    x=spike_features(t,n,b,p,start=0,tick_seconds=s,taus=taus)
    prev=0
    for i,hi in enumerate(b.tolist()):
        expected=[]
        for g in range(2):
            expected.append(sum(prev<=j<hi and int(p[k])==g for j,k in zip(t.tolist(),n.tolist())))
        for tau in taus:
            for g in range(2):
                expected.append(sum(math.exp(-(hi-j)*s/tau) for j,k in zip(t.tolist(),n.tolist()) if j<hi and int(p[k])==g))
        torch.testing.assert_close(x[i],torch.tensor(expected,dtype=x.dtype),atol=1e-12,rtol=1e-12)
        prev=hi
    # Changing future events cannot change earlier features.
    y=spike_features(t,n.roll(1),b,p,start=0,tick_seconds=s,taus=taus)
    assert torch.equal(x[0],y[0])
    n2=n.clone();n2[-1]=1
    z=spike_features(t,n2,b,p,start=0,tick_seconds=s,taus=taus)
    assert torch.equal(x[:-1],z[:-1])
    with pytest.raises(ValueError):spike_features(t.flip(0),n,b,p,start=0,tick_seconds=s,taus=taus)

def test_conditional_lag_and_split():
    gen=torch.Generator().manual_seed(19);episodes=[]
    def rnd(*shape):return torch.randn(*shape,generator=gen,dtype=torch.float64)
    for i in range(9):
        n=96;c=rnd(n,3);o=rnd(n,2);a=rnd(n,2);h=c.roll(1,0)+.1*rnd(n,3)
        h[:,:2]+=o;h[0]=0
        y=c.roll(1,0)[:,:2]+.1*rnd(n,2)
        episodes.append(dict(id=str(i),family=str(i),split="train" if i<6 else "dev",
            ticks=list(range(0,10*n,10)),cns=c,lila=h,observation=o,command=a,consequence=y,
            cns_revision="fixture",lila_revision="fixture",port_revision="fixture",
            signal_kind="continuous_model",clock_revision="fixture"))
    z=audit(episodes,lag=1,rank=3,ridge=.01,device="cpu")
    assert z["learner"]["cns_mse"]<.1*z["learner"]["baseline_mse"]
    assert z["learner"]["cns_mse"]<.1*z["learner"]["shuffled_mse"]
    assert z["consequence"]["cns_mse"]<.1*z["consequence"]["baseline_mse"]
    assert z["causal_effect_certified"] is False
    with pytest.raises(ValueError):audit(episodes+[dict(episodes[-1],id="leak",split="train")],
        lag=1,rank=3,ridge=.01,device="cpu")

def test_route_bank():
    bank=make()
    assert len(bank)==4092
    assert {s:sum(r["split"]==s for r in bank) for s in ("train","dev","heldout")}=={
        "train":252,"dev":768,"heldout":3072}
    assert len({tuple(r["prefix"]) for r in bank})==len(bank)
    for r in bank:
        words=[SYMBOLS[i] for i in r["prefix"]]
        answer=[SYMBOLS[i] for i in r["answer"]]
        if r["domain"]=="count":assert answer==[str(len(words)-3)]
        if r["domain"]=="displace":
            p=words[2:-1]
            assert list(map(int,answer))==[p.count("east")-p.count("west"),p.count("north")-p.count("south")]
