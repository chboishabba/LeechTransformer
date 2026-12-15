import json,copy
import pytest
import torch
from types import SimpleNamespace
from models.x369_reduced_connectome import ReducedConnectome
from models.x369_shared_tile_action import share_exact
from models.x369_cns_symbol_recipient import CnsSymbolRecipient,reverse_objective,body_retention_loss
from models.x369_fly_student import FlyTeacher
from scripts.x369_capture_reverse_keys import read_bank,tensors,capture_keys
from scripts.x369_reverse_campaign import architecture,restore,teacher_word,evaluate

class Probe(torch.nn.Module):
    def __init__(self):
        super().__init__();self.tok_emb=torch.nn.Embedding(100,4)
        self.cfg=SimpleNamespace(block_size=64);self.inputs=[]
    def forward(self,x,**kw):
        self.inputs.append(x[0].tolist())
        return None,torch.stack((x.cumsum(1),x,x*0,x*0),-1).float(),None,None

def test_causal_boundaries_and_refusals(tmp_path):
    bank=[dict(id="a",family="A",domain="symbol",split="train",prefix=[1,2],answer=[3,4]),
          dict(id="b",family="B",domain="symbol",split="dev",prefix=[2,3],answer=[5])]
    p=tmp_path/"bank.json";p.write_text(json.dumps(bank))
    assert read_bank(p,6,8)==bank
    x,y=tensors(bank[0],"cpu")
    assert x.tolist()==[[1,2,3]] and y.tolist()==[[-100,3,4]]
    probe=Probe();mapping=[[i+10,i+20] for i in range(6)]
    keys=capture_keys(probe,x[0].tolist(),mapping,{})
    assert probe.inputs==[[11,21],[11,21,12,22],[11,21,12,22,13,23]]
    assert keys[:,0].tolist()==[32.,66.,102.]
    for change in (dict(family="A"),dict(prefix=[1,2]),dict(answer=[True]),dict(id="a")):
        bad=copy.deepcopy(bank);bad[1].update(change);p.write_text(json.dumps(bad))
        with pytest.raises(ValueError):read_bank(p,6,8)

@pytest.mark.parametrize("dictionary",[False,True])
@pytest.mark.parametrize("train_core",[False,True])
def test_standalone_compact_checkpoint(dictionary,train_core,tmp_path):
    g=torch.Generator().manual_seed(369)
    def rnd(*shape):return torch.randn(*shape,generator=g)*.1
    n=24
    def packet():
        v=rnd(1,8,8).expand(9,-1,-1).clone() if dictionary else rnd(9,8,8)
        p=dict(rank=n,ids=torch.arange(9),values=v)
        return share_exact(p)[0] if dictionary else p
    core=ReducedConnectome(packet(),packet(),torch.zeros(n,13),rnd(6,n),rnd(4,n),
        alpha=.6,source_identity="finite",D=rnd(13,n),P=rnd(n,13))
    teacher=FlyTeacher(core,4).eval()
    m=CnsSymbolRecipient.from_body_teacher(teacher,12,train_core=train_core).eval()
    x=torch.tensor([[1,2,3]]);y=torch.tensor([[-100,3,4]])
    loss,_=reverse_objective(m,x,y,core_identity="finite")
    loss.backward()
    assert (m.core.M.values.grad is not None)==train_core
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.01);opt.step()
    path=tmp_path/"cp.pt";torch.save(dict(architecture=architecture(m),model=m.state_dict()),path)
    cp=torch.load(path,weights_only=True);r=restore(cp,"cpu")
    for k,v in m.state_dict().items():
        if isinstance(v,torch.Tensor):assert torch.equal(v,r.state_dict()[k])
        else:assert v==r.state_dict()[k]
    torch.testing.assert_close(m(x)[0],r(x)[0],rtol=0,atol=0)
    obs=rnd(1,4)
    torch.testing.assert_close(m.body_step(obs,m.core.reset())[1],
                               r.body_step(obs,r.core.reset())[1],rtol=0,atol=0)
    assert architecture(r)==architecture(m)
    assert not r.body_input.weight.requires_grad
    assert not r.body_output.weight.requires_grad
    row=dict(id="q",family="Q",domain="arithmetic",split="dev",prefix=[1,2],answer=[3,4])
    assert evaluate(r,row)["live_donor"] is False

def test_matched_length_shuffle():
    rows=[dict(id="a",split="train",answer=[1]),dict(id="b",split="train",answer=[2])]
    keys={"a":torch.ones(3,4),"b":torch.zeros(5,4)}
    x=teacher_word(rows[0],rows,keys,"shuffled",torch.zeros(1))
    assert torch.equal(x[0,:-1],keys["a"][:-1]) and not x[0,-1].any()
    with pytest.raises(ValueError):teacher_word(rows[0],rows[:1],keys,"shuffled",torch.zeros(1))
