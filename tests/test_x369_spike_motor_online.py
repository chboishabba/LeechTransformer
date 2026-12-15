"""Strict-past event boundary and address-transport regression (CPU reference)."""
import math
import torch
from scripts.x369_spike_motor import OnlinePopulation
from scripts.x369_cns_temporal_alignment import spike_features

def test_online_offline_and_transport():
    rng=torch.Generator().manual_seed(369)
    for trial in range(64):
        n=19;g=4;dt=.0001;taus=[.001,.01,.04]
        pop=torch.arange(n)%g;pop[::7]=-1
        t=torch.arange(1,101).repeat_interleave(n);j=torch.arange(n).repeat(100)
        keep=torch.rand(len(t),generator=rng)<.08;t=t[keep];j=j[keep]
        perm=torch.randperm(n,generator=rng);pop2=torch.empty_like(pop);pop2[perm]=pop
        a=OnlinePopulation(pop,taus,dt);b=OnlinePopulation(pop2,taus,dt)
        assert torch.equal(a.key,b.key)
        bounds=torch.arange(0,101,5);k=t<100
        offline=spike_features(t[k],j[k],bounds,pop,start=0,tick_seconds=dt,taus=taus)
        assert torch.equal(a.key,offline[0])
        prev=0
        for idx,end in enumerate(range(5,101,5),1):
            take=(t>prev)&(t<=end)
            out=a.advance(end,t[take],j[take]);other=b.advance(end,t[take],perm[j[take]])
            assert torch.equal(out,other)
            torch.testing.assert_close(out,offline[idx],atol=1e-12,rtol=0)
            oracle=[]
            for p in range(g):oracle.append(float(((t>=prev)&(t<end)&(pop[j]==p)).sum()))
            for tau in taus:
                for p in range(g):
                    oracle.append(math.fsum(math.exp(-(end-int(k))*dt/tau) for k in t[(t<end)&(pop[j]==p)]))
            torch.testing.assert_close(out,torch.tensor(oracle,dtype=torch.float64),atol=1e-11,rtol=0)
            prev=end

def test_fixed_readout_does_not_commute_with_untransported_addresses():
    a=OnlinePopulation(torch.tensor([0,1]),[.01],.001)
    b=OnlinePopulation(torch.tensor([0,1]),[.01],.001)
    x=a.advance(2,torch.tensor([1]),torch.tensor([0]))
    y=b.advance(2,torch.tensor([1]),torch.tensor([1]))
    assert x[0]==1 and y[0]==0
    assert x[:2].sum()==y[:2].sum()


def test_synchronous_block_population_multiplicity():
    rng=torch.Generator().manual_seed(369)
    sizes=torch.tensor([2,3,5,7]);p=torch.tensor([0,1,0,-1])
    colour=torch.arange(4).repeat_interleave(sizes);pop=p[colour]
    full=OnlinePopulation(pop,[.001,.01,.04],.0001)
    small=OnlinePopulation(p,[.001,.01,.04],.0001,sizes)
    for before in range(0,100,5):
        t=torch.arange(before+1,before+6).repeat_interleave(4);j=torch.arange(4).repeat(5)
        keep=torch.rand(len(t),generator=rng)<.4;t=t[keep];j=j[keep]
        fi=torch.cat([torch.where(colour==k)[0] for k in j]) if len(j) else j
        ft=t.repeat_interleave(sizes[j])
        x=full.advance(before+5,ft,fi);y=small.advance(before+5,t,j)
        torch.testing.assert_close(x,y,atol=1e-11,rtol=0)
