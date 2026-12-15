import pytest
import torch
from models.model import LeechConfig,LeechGPT
from models.x369_fly_student import FlyStudent,transfer_objective

def test_donor_absent_student_and_fixed_word():
    torch.manual_seed(42)
    backbone=LeechGPT(LeechConfig(vocab_size=32,d_model=24,n_layers=1,n_heads=1,
                                  block_size=32,dropout=0.,lambda_geo=0.))
    model=FlyStudent(backbone,[1,2,3],4,8).eval()
    state=model.reset();obs=torch.tensor([[.1,.2,.3,.4]])
    z,a=model.step(obs,state)
    assert z.shape==(1,8) and a.shape==(1,2) and bool((a.abs()<=1).all())
    assert not any("teacher" in name or "core." in name for name,_ in model.named_parameters())
    records=[dict(episode_id="finite",step=i,split="train",observation=[.1]*4,
                  next_observation=[.1]*4,command=[.2,.3],credit=.5,
                  teacher_command=[.4,.5],teacher_revision="fixture",terminal=i==1) for i in range(2)]
    loss=transfer_objective(model,records,arm="teacher_ooda");loss.backward()
    assert model.motor.weight.grad is not None and model.predict.weight.grad is not None
    clean=[dict(r,teacher_command=None,teacher_revision=None) for r in records]
    torch.testing.assert_close(transfer_objective(model,records,arm="task_ooda"),
                               transfer_objective(model,clean,arm="task_ooda"))
    with pytest.raises(ValueError):transfer_objective(model,[dict(records[0],split="heldout")],arm="teacher_ooda")
    with pytest.raises(ValueError):transfer_objective(model,[records[0],dict(records[1],teacher_revision="changed")],arm="teacher_ooda")
