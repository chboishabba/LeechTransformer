import pytest
import torch
from models.model import LeechConfig,LeechGPT
from models.x369_connectome_recurrent import ConnectomeRecurrent
from models.x369_embodied_lila import EmbodiedLila,collect,train_episode
from scripts.x369_egocentric_maze import Arena,Maze,shortest,validate_splits

def corridor(goal):
    return Maze("corridor","train",("#######",goal,"#######"),1)

def test_alias_and_active_inquiry():
    left=Arena(corridor("#G.S..#"))
    right=Arena(corridor("#..S.G#"))
    assert left.observe()==right.observe()
    assert shortest(left.maze)==shortest(right.maze)==2
    a,_=left.step("look");b,_=right.step("look")
    assert a!=b and a[-1]==0 and b[-1]==1
    for _ in range(2):
        left.step("down");right.step("up")
    assert left.score()["success"] and right.score()["success"]
    assert left.score()["efficiency"]==right.score()["efficiency"]==2/3

def test_split_layout_and_family():
    m=corridor("#G.S..#")
    reflected=Maze("other","heldout",("#######","#..S.G#","#######"),3)
    assert m.fingerprint()==reflected.fingerprint()
    with pytest.raises(ValueError,match="cross-split"):
        validate_splits([m,reflected])
    dev=Maze("corner","dev",("#####","#S..#","###G#","#####"))
    held=Maze("loop","heldout",("#####","#S..#","#.#G#","#...#","#####"))
    validate_splits([m,dev,held])

def fixture():
    torch.manual_seed(3)
    backbone=LeechGPT(LeechConfig(vocab_size=32,d_model=24,n_layers=1,n_heads=1,
                                 block_size=32,dropout=0.,lambda_geo=0.))
    n=15
    rows=torch.arange(n);cols=(rows+1)%n
    w=torch.full((n,),.3)
    ports=torch.eye(n)[:6]
    core=ConnectomeRecurrent(rows,cols,w,ports,source_identity="finite-fixture",alpha=.5)
    return EmbodiedLila(backbone,core,list(range(13)),[0,1,2],lambda text:[1,2,3])

def test_actual_backbone_and_episode():
    net=fixture();net.eval();ids=torch.tensor([[1,2,3]])
    direct=net.backbone(ids)[0]
    torch.testing.assert_close(net.language(ids,net.reset())[0],direct,rtol=0,atol=0)
    obs=Arena(corridor("#..S.G#")).observe()
    z,_,_=net.observe(obs,net.reset())
    carried,_,_=net.observe(obs,z)
    reset,_,_=net.observe(obs,net.reset())
    assert not torch.equal(carried,reset)
    # Nonzero learned coupling must affect actual backbone language logits.
    with torch.no_grad():net.state_to_hidden.weight.normal_(std=.1)
    assert not torch.allclose(net.language(ids,z)[0],direct)
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    prior=net.predictor.weight.detach().clone()
    result=train_episode(net,opt,corridor("#..S.G#"),max_steps=4,
                         arm="full_ooda",seed=0,truncation=2)
    assert result["process_loss"]>0 and not torch.equal(prior,net.predictor.weight)
    held=Maze("corner","heldout",("#####","#S..#","###G#","#####"))
    with pytest.raises(ValueError,match="train-only"):
        train_episode(net,opt,held,max_steps=2,arm="full_ooda",seed=0)
    before={k:v.clone() for k,v in net.state_dict().items() if isinstance(v,torch.Tensor)}
    collect(net,held,max_steps=4,greedy=True)
    assert all(torch.equal(net.state_dict()[k],v) for k,v in before.items())
