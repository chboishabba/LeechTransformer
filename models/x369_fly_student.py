"""Native LILA student for embodied motor transfer, donor absent by design.

E8CNS targets are detached training evidence, never an input to student.
The same LILA backbone used for language accepts a continuous local sensor
and recurrent memory bias. Fixed engineering ports, no biological identity.
The first body contract is bounded two-channel descending control; lower
level gait controller remains external and identical across all arms.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from models.model import LeechGPT
from models.x369_reduced_connectome import ReducedConnectome

class FlyStudent(nn.Module):
    def __init__(self,backbone,token_ids,sensor_dim,memory_dim,*,mode_kwargs=None):
        super().__init__()
        if not isinstance(backbone,LeechGPT) or min(sensor_dim,memory_dim)<1:
            raise ValueError("native backbone and explicit sensor/memory dimensions")
        ref=backbone.tok_emb.weight
        ids=torch.as_tensor(token_ids,dtype=torch.long,device=ref.device)
        if ids.ndim!=1 or not 0<ids.numel()<=backbone.cfg.block_size:
            raise ValueError("fixed task prefix")
        self.backbone=backbone;self.sensor_dim=sensor_dim;self.memory_dim=memory_dim
        self.kw=dict(mode_kwargs or {})
        if set(self.kw)-{"student_only","student_only_layers","use_resonator"}:
            raise ValueError("fresh causal mode only")
        self.register_buffer("token_ids",ids.clone())
        self.sensory=nn.Linear(sensor_dim+memory_dim,backbone.cfg.d_model,bias=False).to(ref)
        self.memory=nn.Linear(backbone.cfg.d_model+memory_dim,memory_dim).to(ref)
        self.motor=nn.Linear(backbone.cfg.d_model+memory_dim,2).to(ref)
        self.predict=nn.Linear(memory_dim+2,sensor_dim).to(ref)

    def reset(self,batch=1):
        return self.sensory.weight.new_zeros((batch,self.memory_dim))

    def step_with_key(self,obs,state):
        if (obs.ndim!=2 or obs.shape!=(state.shape[0],self.sensor_dim)
                or state.shape!=(obs.shape[0],self.memory_dim)
                or obs.dtype!=self.sensory.weight.dtype or obs.device!=self.sensory.weight.device
                or not torch.isfinite(obs).all() or not torch.isfinite(state).all()
                or bool((obs.abs()>1).any())):raise ValueError("normalized local body observation")
        bias=self.sensory(torch.cat((obs,state),-1))
        _,h,_,_=self.backbone(self.token_ids[None,:].expand(obs.shape[0],-1),
                              connectome_bias=bias,**self.kw)
        h=h[:,-1];key=torch.cat((h,state),-1)
        z=torch.tanh(self.memory(key))
        return z,self.motor(key).tanh(),h

    def step(self,obs,state):
        z,a,_=self.step_with_key(obs,state)
        return z,a

    def consequence(self,state,command):
        return self.predict(torch.cat((state,command),-1)).tanh()

class FlyTeacher(nn.Module):
    """Calibratable E8CNS body readout, not an already competent fly.
    Input/readout bridge must be fit against attributed locomotor data.
    The original maze port is not silently interpreted as joint commands.
    """
    def __init__(self,core,sensor_dim):
        super().__init__()
        if not isinstance(core,ReducedConnectome) or sensor_dim<1:
            raise ValueError("admitted compact teacher")
        self.core=core;self.core.requires_grad_(False)
        self.input_map=nn.Linear(sensor_dim,core.B.shape[1]).to(core.B)
        self.output_map=nn.Linear(core.H.shape[0]+core.ports.shape[0],2).to(core.B)
    def reset(self,batch=1):return self.core.reset(batch)
    def step(self,obs,state):
        z,y=self.core.sensor_step(state,self.input_map(obs).tanh().T)
        key=torch.cat((self.core.read_state(z),y.T),-1)
        return z,self.output_map(key).tanh()

def transfer_objective(student,records,*,arm,teacher_weight=1.,process_weight=.25):
    """Fixed experienced word, train-only. Teacher never called here.
    Targets must be acquired before body action and associated with the
    actual student-visited observation. Replay memory from episode reset.
    Continuous action labels in normalized [-1,1] body command chart.
    Caller owns optimizer or existing native adaptive proposal mechanism.
    """
    if arm not in ("task_only","teacher_action","teacher_ooda","shuffled_teacher","shuffled_ooda","task_ooda") or not records:
        raise ValueError("transfer arm")
    if any(not math.isfinite(w) or w<0 for w in (teacher_weight,process_weight)):
        raise ValueError("objective weights")
    ref=student.sensory.weight;state=student.reset();total=ref.new_zeros(())
    episode=records[0]["episode_id"]
    if any(r["episode_id"]!=episode or r["step"]!=i or (i and records[i-1]["next_observation"]!=r["observation"]) or (i and records[i-1]["terminal"]) for i,r in enumerate(records)):
        raise ValueError("contiguous same episode word")
    teachers=[r.get("teacher_command") for r in records]
    targets=[r["next_observation"] for r in records]
    if arm=="shuffled_teacher":teachers=teachers[1:]+teachers[:1]
    if arm=="shuffled_ooda":targets=targets[1:]+targets[:1]
    assisted=arm not in ("task_only","task_ooda")
    if assisted and (not records[0].get("teacher_revision") or any(r.get("teacher_revision")!=records[0]["teacher_revision"] for r in records)):
        raise ValueError("fixed attributed teacher revision")
    for r,t,target in zip(records,teachers,targets):
        if r["split"]!="train" or not r.get("episode_id"):
            raise ValueError("train only experienced word")
        obs=ref.new_tensor(r["observation"])[None,:]
        actual=ref.new_tensor(r["command"])[None,:]
        nxt=ref.new_tensor(target)[None,:]
        if actual.shape!=(1,2) or nxt.shape!=obs.shape or not all(bool(torch.isfinite(a).all()) for a in (actual,nxt)) or bool((actual.abs()>1).any()) or bool((nxt.abs()>1).any()):
            raise ValueError("body word")
        state,pred=student.step(obs,state)
        # Reward-weighted regression on experienced commands; not an
        # unbiased continuous policy gradient. Explicitly label this control.
        credit=float(r["credit"])
        if not math.isfinite(credit) or credit<0:raise ValueError("nonnegative task credit")
        loss=credit*F.mse_loss(pred,actual)
        if assisted:
            if t is None:raise ValueError("missing detached teacher target")
            t=ref.new_tensor(t)[None,:]
            if t.shape!=(1,2) or not torch.isfinite(t).all() or bool((t.abs()>1).any()):
                raise ValueError("teacher command")
            loss=loss+teacher_weight*F.mse_loss(pred,t)
        if arm in ("teacher_ooda","shuffled_ooda","task_ooda"):
            loss=loss+process_weight*F.mse_loss(student.consequence(state,actual),nxt)
        total=total+loss
    return total/len(records)


def teacher_calibration_objective(teacher,records):
    """Fit only the explicit sensor and motor maps against an attributed
    expert body-control word. Frozen E8CNS core, no hidden goal input.
    Heldout competence still requires independently rolled body episodes.
    """
    if not records or any(p.requires_grad for p in teacher.core.parameters()):
        raise ValueError("frozen teacher calibration")
    state=teacher.reset();loss=teacher.core.B.new_zeros(())
    episode=records[0]["episode_id"]
    for i,r in enumerate(records):
        if (r["split"]!="train" or r["episode_id"]!=episode or r["step"]!=i
                or not r.get("expert_revision") or r["expert_revision"]!=records[0]["expert_revision"]
                or (i and (records[i-1]["terminal"] or records[i-1]["next_observation"]!=r["observation"]))):
            raise ValueError("attributed contiguous train expert word")
        obs=teacher.core.B.new_tensor(r["observation"])[None,:]
        target=teacher.core.B.new_tensor(r["command"])[None,:]
        if (obs.shape!=(1,teacher.input_map.in_features) or target.shape!=(1,2)
                or not torch.isfinite(obs).all() or not torch.isfinite(target).all()
                or bool((obs.abs()>1).any()) or bool((target.abs()>1).any())):
            raise ValueError("normalized expert body word")
        state,command=teacher.step(obs,state)
        loss=loss+F.mse_loss(command,target)
    return loss/len(records)
