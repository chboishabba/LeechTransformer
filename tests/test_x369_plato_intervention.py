import pytest
import torch
from scripts.x369_plato_intervention import (
    Fact,validate_facts,matched_position,capture_key,patched_forward,
    completion,choose_layer_pair,aligned_key_barycentre,layer_map)


def test_subject_boundaries_and_leakage():
    f=[Fact("A","r","A is",1,"x","train"),Fact("B","r","B is",1,"y","dev"),
       Fact("é","r","é is",2,"z","heldout")]
    validate_facts(f)
    with pytest.raises(ValueError):validate_facts(f+[Fact("A","s","A was",1,"q","heldout")])
    assert matched_position(lambda x:list(x.encode()),"é is",2)[1]==1
    with pytest.raises(ValueError):matched_position(lambda x:[len(x)],"A is",1)


def test_actual_hook_replaces_only_subject_and_removes_it():
    class Block(torch.nn.Module):
        def forward(self,x):return x+1,"side"
    b=Block()
    x=torch.zeros(1,3,4)
    run=lambda:b(x)
    assert torch.equal(capture_key(b,run,1),torch.ones(4))
    y,s=patched_forward(b,run,1,torch.arange(4.))
    assert s=="side" and torch.equal(y[0,1],torch.arange(4.))
    assert torch.equal(y[0,0],torch.ones(4))
    assert torch.equal(y[0,2],torch.ones(4))
    assert torch.equal(run()[0],torch.ones_like(x))
    with pytest.raises(ValueError):patched_forward(b,run,3,torch.ones(4))
    assert len(b._forward_hooks)==0


def test_functional_transfer_and_fusion():
    # Known rotated donor and recipient keys; real downstream readout.
    g=torch.Generator().manual_seed(27)
    donor=torch.randn(30,4,generator=g,dtype=torch.float64)
    r,_=torch.linalg.qr(torch.randn(4,4,generator=g,dtype=donor.dtype))
    recipient=donor@r*2+3
    m=layer_map(donor,recipient,list(range(20)))
    torch.testing.assert_close(m(donor[20:]),recipient[20:])
    b=torch.nn.Identity()
    def run(ids):
        h=b(torch.zeros(1,ids.shape[1],4,dtype=donor.dtype))
        # Every next token consumes the subject state.
        return h[:,1:2].expand(1,ids.shape[1],4)
    ids=torch.tensor([[0,1,2]])
    keys=torch.stack((m(donor[20]),recipient[20]))
    common,residual=aligned_key_barycentre(keys,keys.new_tensor([.5,.5]))
    torch.testing.assert_close(common+residual,keys)
    got=completion(b,run,ids,1,common,max_tokens=2,eos=-1)
    assert got==[int(recipient[20].argmax())]*2
    assert choose_layer_pair({(0,1):(3,4),(1,2):(5,6)})==(1,2)


def test_persistent_key_gradients_only_into_recipient():
    from scripts.x369_plato_intervention import persistent_key_objective
    b=torch.nn.Linear(4,4)
    x=torch.ones(1,3,4)
    t=torch.full((4,),3.,requires_grad=True)
    loss,parts=persistent_key_objective(b,lambda:b(x),1,t,lambda y:y.square().mean())
    loss.backward()
    assert b.weight.grad is not None and torch.isfinite(b.weight.grad).all()
    assert t.grad is None and parts["key"]>=0 and not b._forward_hooks
