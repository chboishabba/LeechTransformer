"""Reciprocal native LILA/connectome observation port and episode objective.
No new optimizer, planner or proof authority. The caller owns optimizer,
source manifests and revision checkpoints. Engineering sensor addresses are
explicit, not claimed biological mappings. Native language default unchanged.
"""
import math,time
import torch
from torch import nn
from torch.nn import functional as F
from models.model import LeechGPT
from models.x369_connectome_recurrent import ConnectomeRecurrent
from models.x369_reduced_connectome import ReducedConnectome
from scripts.x369_egocentric_maze import ACTIONS, FEATURES, Arena

ARMS=("baseline","answer_only","full_ooda","shuffled_feedback")

def deadline_guard(deadline):
    if deadline is not None and time.monotonic()>=deadline:
        raise TimeoutError("episode deadline; replay from last durable boundary")

class EmbodiedLila(nn.Module):
    def __init__(self, backbone, core, sensors, readback, encode, *, mode_kwargs=None):
        super().__init__()
        if not isinstance(backbone,LeechGPT) or not isinstance(core,(ConnectomeRecurrent,ReducedConnectome)):
            raise TypeError("actual native recipient and backbone required")
        if core.ports.shape[0]!=len(ACTIONS):
            raise ValueError("six explicit motor ports")
        self.compact=isinstance(core,ReducedConnectome)
        for ids in (sensors,readback):
            if not ids or len(set(ids))!=len(ids) or any(type(i)is not int or i<0 or (not self.compact and i>=core.n) for i in ids):
                raise ValueError("explicit chart addresses")
        if self.compact and (core.B.shape[1]!=len(sensors) or core.H.shape[0]!=len(readback)):
            raise ValueError("compiled port arity")
        if len(sensors)!=len(FEATURES):raise ValueError("sensor arity")
        ref=backbone.tok_emb.weight
        core_ref=next(core.parameters())
        if ref.device!=core_ref.device or ref.dtype!=core_ref.dtype:
            raise ValueError("common native dtype/device")
        self.backbone=backbone;self.core=core;self.encode=encode
        self.kw=dict(mode_kwargs or {})
        if set(self.kw)-{"student_only","student_only_layers","use_resonator"}:
            raise ValueError("fresh causal mode only")
        self.register_buffer("sensors",torch.tensor(sensors,device=ref.device))
        self.register_buffer("readback",torch.tensor(readback,device=ref.device))
        self.state_to_hidden=nn.Linear(len(readback),backbone.cfg.d_model,bias=False).to(ref)
        self.hidden_to_sensor=nn.Linear(backbone.cfg.d_model,len(sensors),bias=False).to(ref)
        # A bounded action-conditioned predictor, no external checker inside.
        self.predictor=nn.Linear(backbone.cfg.d_model+len(readback)+len(ACTIONS),len(FEATURES)).to(ref)
        nn.init.zeros_(self.state_to_hidden.weight)
        nn.init.zeros_(self.hidden_to_sensor.weight)

    def reset(self):
        return self.core.reset(1)

    def read_state(self,state):
        return self.core.read_state(state) if self.compact else state[self.readback].T

    def language(self,ids,state,targets=None):
        # This same backbone receives the embodied state in a language task.
        return self.backbone(ids,targets=targets,
            connectome_bias=self.state_to_hidden(self.read_state(state)),**self.kw)

    def observe_with_drive(self,obs,state):
        if len(obs)!=len(FEATURES) or any(v not in (0,1) for v in obs):
            raise ValueError("local binary observation")
        text=" ".join(name+(" yes" if v else " no") for name,v in zip(FEATURES,obs))
        ids=self.encode(text)
        if not ids or len(ids)>self.backbone.cfg.block_size:
            raise ValueError("observation context budget")
        ids=torch.tensor([ids],dtype=torch.long,device=state.device)
        _,h,_,_=self.language(ids,state)
        h=h[:,-1]
        sensor=state.new_tensor(obs)[None,:]+torch.tanh(self.hidden_to_sensor(h))
        if self.compact:
            z,logits=self.core.sensor_step(state,sensor.T)
        else:
            drive=torch.zeros_like(state).index_copy(0,self.sensors,sensor.T)
            z,logits=self.core.step(state,drive)
        key=torch.cat((h,self.read_state(z)),dim=-1)
        return z,logits.T[0],key,sensor.T

    def observe(self,obs,state):
        z,logits,key,_=self.observe_with_drive(obs,state)
        return z,logits,key

    def prediction(self,key,action):
        one=F.one_hot(torch.tensor([action],device=key.device),len(ACTIONS)).to(key)
        return self.predictor(torch.cat((key,one),-1))[0]

@torch.no_grad()
def collect(model,maze,*,max_steps,carry=True,greedy=False,seed=0,deadline=None):
    if type(max_steps)is not int or max_steps<1:raise ValueError("bounded episode")
    model.eval()  # deterministic dropout policy for replay and inference
    gen=torch.Generator(device=next(model.core.parameters()).device).manual_seed(seed)
    arena=Arena(maze);state=model.reset();records=[]
    for _ in range(max_steps):
        deadline_guard(deadline)
        obs=arena.observe()
        if not carry:state=model.reset()
        state,logits,key=model.observe(obs,state)
        if not torch.isfinite(logits).all():raise ValueError("nonfinite policy")
        action=int(logits.argmax()) if greedy else int(torch.multinomial(logits.softmax(-1),1,generator=gen))
        predicted=model.prediction(key,action).sigmoid()
        if not torch.isfinite(predicted).all():raise ValueError("nonfinite prediction")
        next_obs,done=arena.step(ACTIONS[action])
        records.append(dict(step=len(records),obs=obs,action=action,
                            predicted_next=predicted.cpu().tolist(),policy_logits=logits.cpu().tolist(),
                            next_obs=next_obs,terminal=done))
        if done:break
    # Evaluator invoked after all action selection; not a policy feature.
    deadline_guard(deadline)
    return records,arena.score()

def episode_targets(records,arm,seed,gamma):
    if not records or arm not in ARMS or not 0<gamma<=1:raise ValueError("fixed learning word")
    # Baseline uses observed step/collision rewards plus terminal outcome.
    # Answer-only uses terminal goal feedback; full/shuffled use same baseline
    # rewards and equal-weight action-conditioned sensory prediction targets.
    returns=[];g=0.
    for r in reversed(records):
        reward=float(r["terminal"])
        if arm!="answer_only":reward-=.01+.05*r["next_obs"][9]
        g=reward+gamma*g;returns.append(g)
    returns.reverse()
    targets=[r["next_obs"] for r in records]
    # Nontrivial deterministic cyclic correspondence control when possible.
    if arm=="shuffled_feedback" and len(targets)>1:
        shift=1+seed%(len(targets)-1);targets=targets[shift:]+targets[:shift]
    return returns,targets

def train_episode(model,optimizer,maze,*,max_steps,arm,seed,carry=True,
                  gamma=.98,process_weight=.25,truncation=4,grad_clip=1.,deadline=None):
    if maze.split!="train" or arm not in ARMS:raise ValueError("train-only policy")
    if not (0<gamma<=1 and 0<=process_weight<math.inf and 0<grad_clip<math.inf
            and type(truncation)is int and truncation>=1):
        raise ValueError("learning policy")
    records,score=collect(model,maze,max_steps=max_steps,carry=carry,seed=seed,deadline=deadline)
    returns,targets=episode_targets(records,arm,seed,gamma)
    params=[p for p in model.parameters() if p.requires_grad]
    registered=[p for group in optimizer.param_groups for p in group["params"]]
    if not params or len(registered)!=len(params) or {id(p) for p in registered}!={id(p) for p in params}:
        raise ValueError("optimizer must own all and only trainable joint parameters")
    optimizer.zero_grad(set_to_none=True)
    state=model.reset();total=0.;process=0.;loss=None
    # Parameters fixed across replay; detach at declared truncation boundaries.
    # This is truncated policy-gradient learning, not full BPTT or existing
    # forward-only eligibility parity. No shortest-path demonstrations.
    for i,(r,g,target) in enumerate(zip(records,returns,targets)):
        deadline_guard(deadline)
        if not carry:state=model.reset()
        state,logits,key=model.observe(r["obs"],state)
        term=-F.log_softmax(logits,-1)[r["action"]]*g
        if arm in ("full_ooda","shuffled_feedback"):
            aux=F.binary_cross_entropy_with_logits(model.prediction(key,r["action"]),logits.new_tensor(target))
            term=term+process_weight*aux;process+=float(aux.detach())
        if not torch.isfinite(term):raise ValueError("nonfinite objective")
        total+=float(term.detach());loss=term/len(records) if loss is None else loss+term/len(records)
        if (i+1)%truncation==0 or i+1==len(records):
            loss.backward();loss=None;state=state.detach()
    norm=torch.nn.utils.clip_grad_norm_(params,grad_clip,error_if_nonfinite=True)
    deadline_guard(deadline)
    optimizer.step()
    if not all(bool(torch.isfinite(p).all()) for p in params):raise ValueError("nonfinite updated parameter")
    return dict(**score,arm=arm,loss=total/len(records),process_loss=process/len(records),
                gradient_norm=float(norm),trajectory_length=len(records),
                shuffle_nontrivial=arm=="shuffled_feedback" and targets!=[r["next_obs"] for r in records],
                trajectory=records,proof_authority=False,donor_assisted=False)
