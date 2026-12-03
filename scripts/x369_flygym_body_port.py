"""FlyGym 2.1 two-channel body bridge using the upstream hybrid controller.
Caller constructs/pins the actual simulation, fly and controller, and
supplies an explicitly local sensor extractor. No backend installation,
global pose, goal coordinates, solver or donor in this bridge.
"""
import math
import numpy as np
import torch

class FlyGymBody:
    def __init__(self,sim,fly_name,controller,observe_local,*,substeps,drive_low=0.,drive_high=1.2):
        from flygym_demo.complex_terrain import HybridControllerObservation,apply_locomotion_action
        if type(substeps)is not int or substeps<1 or not 0<=drive_low<drive_high or not math.isfinite(drive_high):
            raise ValueError("bounded body control clock")
        self.sim=sim;self.fly_name=fly_name;self.controller=controller
        self.observe_local=observe_local;self.substeps=substeps
        self.low=drive_low;self.high=drive_high
        self.tick=0;self.tick_seconds=float(sim.timestep)
        self.wall_ids=frozenset();self.wall_contact_ticks=0
        if not math.isfinite(self.tick_seconds) or self.tick_seconds<=0:raise ValueError("physics clock")
        self.hybrid_obs=HybridControllerObservation;self.apply=apply_locomotion_action
    def observe(self):
        x=np.asarray(self.observe_local(self.sim,self.fly_name),dtype=np.float32)
        if x.ndim!=1 or not np.isfinite(x).all() or np.any(np.abs(x)>1):
            raise ValueError("declared normalized local body sensor")
        return x
    def step(self,command):
        a=np.asarray(command,dtype=np.float64)
        if a.shape!=(2,) or not np.isfinite(a).all() or np.any(np.abs(a)>1):
            raise ValueError("normalized descending command")
        signal=self.low+(a+1)*.5*(self.high-self.low)
        for _ in range(self.substeps):
            obs=self.hybrid_obs.from_sim(self.sim,self.fly_name)
            action=self.controller.step(signal,obs)
            self.apply(self.sim,self.fly_name,action)
            self.sim.step_with_profile()
            self.tick+=1
            if self.wall_ids:
                contacts=self.sim.mj_data.contact
                self.wall_contact_ticks+=int(any(int(contacts[i].geom1) in self.wall_ids or int(contacts[i].geom2) in self.wall_ids
                                                 for i in range(self.sim.mj_data.ncon)))
        return self.observe()

@torch.no_grad()
def collect_body(student,body,*,steps,episode_id,split,score_transition,teacher=None,
                 teacher_revision=None,seed=0,exploration=0.,deadline=None):
    from models.x369_embodied_lila import deadline_guard
    if (type(steps)is not int or steps<1 or not episode_id or split not in ("train","dev","heldout")
            or not math.isfinite(exploration) or not 0<=exploration<=1):
        raise ValueError("episode contract")
    if split!="train" and (teacher is not None or teacher_revision is not None or exploration!=0):
        raise ValueError("donor absent frozen evaluation")
    if (teacher is None)!=(teacher_revision is None):raise ValueError("teacher revision")
    student.eval()
    if teacher is not None:teacher.eval()
    ref=student.sensory.weight;z=student.reset();t=teacher.reset() if teacher is not None else None
    gen=torch.Generator(device=ref.device).manual_seed(seed)
    records=[];obs=body.observe()
    for i in range(steps):
        deadline_guard(deadline)
        x=ref.new_tensor(obs)[None,:];z,a,h=student.step_with_key(x,z)
        target=None
        if teacher is not None:
            t,b=teacher.step(x,t);target=b[0].cpu().tolist()
        if exploration:
            a=(a+exploration*torch.randn(a.shape,generator=gen,device=a.device,dtype=a.dtype)).clamp(-1,1)
        command=a[0].cpu().tolist()
        before=body.tick
        nxt=body.step(command)
        # Evaluator may observe private world state but returns only credit
        # and termination AFTER action. Caller must audit this boundary.
        credit,done=score_transition()
        if not math.isfinite(credit) or credit<0:raise ValueError("task credit")
        records.append(dict(episode_id=episode_id,step=i,split=split,
            observation=obs.tolist(),command=command,next_observation=nxt.tolist(),
            teacher_command=target,teacher_revision=teacher_revision,credit=float(credit),terminal=bool(done),
            tick=before,next_tick=body.tick,tick_seconds=body.tick_seconds,phase="post_observation_pre_action",
            learner_state=z[0].cpu().tolist(),learner_hidden=h[0].cpu().tolist(),teacher_state=None if t is None else t[:,0].cpu().tolist()))
        obs=nxt
        if done:break
    return records
