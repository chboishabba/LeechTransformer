import torch
import pytest
from scripts.x369_bidirectional_geometry import audit,positive_pair_audit
from scripts.x369_teacher_geometry import fit_charts
from models.x369_reduced_connectome import ReducedConnectome,split_tiles
from models.x369_cns_symbol_recipient import CnsSymbolRecipient,reverse_objective,generate

def fixture():
    g=torch.Generator().manual_seed(369)
    x=torch.randn(48,4,dtype=torch.float64,generator=g)
    R=torch.linalg.qr(torch.randn(4,4,dtype=x.dtype,generator=g)).Q
    a=torch.randn(48,2,dtype=x.dtype,generator=g)
    n=.7*x+.2*a[:,0:1]
    m=torch.arange(4,dtype=x.dtype)
    return [dict(event_id=str(i),family="fit" if i<32 else "dev",
        split="train" if i<32 else "dev",cns_revision="c",lila_revision="l",port_revision="p",
        cns=x[i].tolist(),lila=(2*x[i]@R+m).tolist(),
        cns_next=n[i].tolist(),lila_next=(2*n[i]@R+m).tolist(),
        action=a[i].tolist(),consumer=(x[i,:2]+a[i]).tolist()) for i in range(48)]

def test_bidirectional_geometry():
    bank=fixture();r=audit(bank,4,device="cpu")
    assert r["cns_to_lila"]<1e-12 and r["lila_to_cns"]<1e-12
    assert r["forward_null"]>.1 and r["reverse_null"]>.1
    assert abs(r["centered_gram_alignment"]-1)<1e-12
    assert r["cns_to_lila_transition_probe"]<1e-4 and r["lila_to_cns_transition_probe"]<1e-4
    assert r["cns_to_lila_consumer_probe"]<1e-4 and r["lila_to_cns_consumer_probe"]<1e-4
    with pytest.raises(ValueError):audit(bank+[dict(bank[-1],event_id="new",split="train")],4,device="cpu")

def test_positive_graph_comparator():
    bank=fixture()
    edges=[dict(left=str(i),right=str(i+1),weight=1.,pair_ref="finite path fixture") for i in range(31)]
    r=positive_pair_audit(bank,edges,edges,2,device="cpu")
    assert r["projector_difference"]<1e-12 and min(r["principal_cosines"])>1-1e-12
    assert r["good_views_certified"] is False

@pytest.mark.parametrize("train_core",[False,True])
def test_reverse_recipient(train_core):
    g=torch.Generator().manual_seed(21)
    def rnd(*shape):return torch.randn(*shape,generator=g)*.1
    n=24;k=(n//8)**2
    core=ReducedConnectome(split_tiles(rnd(n,n),k)[0],split_tiles(rnd(n,n),k)[0],
        rnd(n,13),rnd(6,n),rnd(4,n),alpha=.6,source_identity="fixture")
    model=CnsSymbolRecipient(core,12,train_core=train_core)
    ids=torch.tensor([[1,2,3,4],[2,3,5,6]])
    y=torch.tensor([[2,3,4,5],[3,5,6,7]])
    logits,states,last=model(ids)
    left,_,z=model(ids[:,:2]);right,_,_=model(ids[:,2:],z)
    torch.testing.assert_close(torch.cat((left,right),1),logits)
    teacher=rnd(2,4,8)
    tc,cc=fit_charts(teacher.flatten(0,1),states.detach().flatten(0,1),4)
    loss,terms=reverse_objective(model,ids,y,teacher_keys=teacher,teacher_chart=tc,cns_chart=cc,
        geometry_weight=.2,relation_weight=.1,core_identity="fixture")
    loss.backward()
    assert model.output_map.weight.grad is not None and model.input_map.weight.grad is not None
    assert (model.core.M.values.grad is not None)==train_core
    assert (model.core.C.values.grad is not None)==train_core
    assert core.M.values.grad is None and model.core is not core
    assert generate(model,ids[:,:1],3).shape==(2,3)


def test_reverse_preserves_body_interface_and_replays_old_targets():
    from models.x369_fly_student import FlyTeacher
    from models.x369_cns_symbol_recipient import body_retention_loss
    g=torch.Generator().manual_seed(47)
    def rnd(*shape):return torch.randn(*shape,generator=g)*.1
    n=24;k=(n//8)**2
    core=ReducedConnectome(split_tiles(rnd(n,n),k)[0],split_tiles(rnd(n,n),k)[0],
        rnd(n,13),rnd(6,n),rnd(4,n),alpha=.6,source_identity="fixture")
    teacher=FlyTeacher(core,4).eval()
    recipient=CnsSymbolRecipient.from_body_teacher(teacher,12,train_core=True)
    source_state=teacher.reset();state=recipient.core.reset()
    obs=rnd(3,4).tanh();records=[]
    for i in range(3):
        x=obs[i:i+1]
        with torch.no_grad():
            source_state,command=teacher.step(x,source_state)
            state,y=recipient.body_step(x,state)
        torch.testing.assert_close(y,command)
        records.append(dict(episode_id="body",step=i,split="train",observation=x[0].tolist(),
            next_observation=obs[min(i+1,2)].tolist(),teacher_revision="prior",
            teacher_command=command[0].tolist(),terminal=i==2))
    assert float(body_retention_loss(recipient,records,retention_revision="prior"))<1e-12
    with torch.no_grad():recipient.core.M.values.add_(.01)
    loss=body_retention_loss(recipient,records,retention_revision="prior")
    loss.backward()
    assert recipient.core.M.values.grad is not None
    assert recipient.body_input.weight.grad is None and recipient.body_output.weight.grad is None
    assert teacher.core.M.values.grad is None
    with pytest.raises(ValueError):body_retention_loss(recipient,records,retention_revision="wrong")
