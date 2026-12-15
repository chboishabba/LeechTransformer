import math
import pytest
import torch
from torch.nn import functional as F
from scripts.x369_architecture_donors import (
    carving_pressure,carving_gate_step,grn3,dca_linear_candidates,
    search_native_ce,tail_memory,shared_memory_attention,
    merge_identical_neurons,memory_budget,packed_parameter_ceiling)
from scripts.x369_deployment_tiers import resident_inventory,tier_frontier


def test_carving_compute_and_zero_absorption():
    rho,phi,v=.6,.2,.3
    assert carving_pressure(v,rho,phi)==pytest.approx(v*math.log(1+rho*phi/(1-phi)))
    assert carving_pressure(v,0,phi)==0
    assert carving_gate_step(0,-10,1,1,.1,1e-8)==0
    assert carving_gate_step(.01,0,1,1,.1,1e-8)==0
    assert carving_gate_step(.1,-1,1,0,.1,1e-8)>.1


def test_grn3_and_rank_bounds():
    g=torch.Generator().manual_seed(369)
    h=torch.randn(2,4,6,generator=g,dtype=torch.float64)
    b=torch.randn(4,6,generator=g,dtype=h.dtype)
    w=torch.randn(6,generator=g,dtype=h.dtype)
    expected=sum(h[:,i]*(b[i]+F.relu(h[:,i]@w)[:,None]) for i in range(4))
    torch.testing.assert_close(grn3(h,b,w),expected)
    for a in (torch.diag(torch.tensor([4.,3.,2.,1.],dtype=h.dtype)),
              torch.randn(4,4,generator=g,dtype=h.dtype)):
        for rank in range(4):
            c=dca_linear_candidates(a,rank)
            torch.testing.assert_close(c["grn1_error"],c["resnet_error"]-c["scalar_gain"],atol=1e-10,rtol=1e-10)
            assert c["grn2_error"]<=c["grn1_error"]+1e-10
            assert c["grn2_error"]<=c["resnet_error"]-c["diagonal_gain"]+1e-10


def test_search_masks_targets_not_context():
    logits=torch.randn(1,5,8,dtype=torch.float64,requires_grad=True)
    ids=torch.tensor([[0,1,2,3,4]])
    mask=torch.tensor([[True,True,False,False,True]])
    loss=search_native_ce(logits,ids,mask)
    torch.testing.assert_close(loss,F.cross_entropy(logits[0,[0,3]],ids[0,[1,4]]))
    loss.backward()
    assert torch.count_nonzero(logits.grad[0,1:3])==0
    with pytest.raises(ValueError):search_native_ce(logits,ids,~torch.ones_like(mask))


def test_mem_direct_and_duplicate_neurons():
    g=torch.Generator().manual_seed(369)
    def r(*s):return torch.randn(*s,generator=g,dtype=torch.float64)
    m=tail_memory([r(8,6),r(4,6)],2)
    q,wk,wv=r(3,4),r(4,6),r(5,6)
    mask=torch.ones(3,len(m),dtype=torch.bool);mask[1,0]=False
    dense=((q@(m@wk.T).T*.5).masked_fill(~mask,-torch.inf).softmax(-1))@(m@wv.T)
    torch.testing.assert_close(shared_memory_attention(q,m,wk,wv,mask,scale=.5),dense)
    w=r(4,3);b=r(4);v=r(2,4);x=r(7,3)
    w[2]=w[0];b[2]=b[0];w[3]=w[1] # different bias: not redundant
    u,c,o,_=merge_identical_neurons(w,b,v)
    assert len(u)==3
    torch.testing.assert_close(F.gelu(x@w.T+b)@v.T,F.gelu(x@u.T+c)@o.T)


def test_budget_and_tied_storage():
    GiB=2**30
    assert packed_parameter_ceiling(8,2*GiB,16)==3*GiB
    assert not memory_budget(8,reserve_bytes=2*GiB,resident_weight_bytes=7*GiB,
                             active_state_bytes=0,workspace_bytes=0,runtime_bytes=0)["fits"]
    m=torch.nn.Module()
    m.a=torch.nn.Linear(3,4,bias=False)
    m.b=torch.nn.Linear(3,4,bias=False);m.b.weight=m.a.weight
    assert resident_inventory(m)["resident_bytes_by_device"]["cpu"]==48
    def candidate(id,gb,correct,speed):
        z=dict(reserve_bytes=GiB,resident_weight_bytes=gb*GiB,active_state_bytes=0,
               workspace_bytes=0,runtime_bytes=0,residual_bytes=0)
        return dict(id=id,evaluation="fixed",context_tokens=512,runtime="test",
                    host_cap_gib=16,teacher_free=True,measured=True,
                    correct=correct,demands=100,tokens_per_second=speed,
                    gpu=z,host=dict(z,resident_weight_bytes=0))
    q=tier_frontier([candidate("small",4,80,30),candidate("large",10,90,15)],(8,16))
    assert q[0]["pareto"]==["small"] and q[1]["pareto"]==["small","large"]
