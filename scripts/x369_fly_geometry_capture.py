"""Offline body-event capture and actual two-way state intervention.

No body or teacher participates in donor-absent policy evaluation.
Replay a retained observation word offline; future observations are
targets only, not supplied when computing the preceding anchor.
The state swap is a finite functional test, not closed-loop equivalence.
"""
import torch
from scripts.x369_teacher_geometry import fit_plato_key,chart_loss,relational_loss
from scripts.x369_bidirectional_geometry import validate,rows,normalized_error

@torch.no_grad()
def capture(student,teacher,records,*,family,cns_revision,lila_revision,port_revision):
    if len(records)<2 or not all((family,cns_revision,lila_revision,port_revision)):
        raise ValueError("bounded attributed body word")
    student.eval();teacher.eval()
    sr=student.sensory.weight;cr=teacher.core.B
    if sr.device!=cr.device or sr.dtype!=cr.dtype:raise ValueError("same local precision")
    ep=records[0]["episode_id"];split=records[0]["split"]
    s=student.reset();c=teacher.reset();keys=[]
    for i,r in enumerate(records):
        if (r["episode_id"]!=ep or r["split"]!=split or r["step"]!=i or
                (i and (records[i-1]["terminal"] or records[i-1]["next_observation"]!=r["observation"]))):
            raise ValueError("contiguous causal word")
        x=sr.new_tensor(r["observation"])[None,:]
        s,a=student.step(x,s);c,b=teacher.step(x,c)
        keys.append((s[0].cpu().tolist(),c[:,0].cpu().tolist(),
                     a[0].cpu().tolist(),b[0].cpu().tolist()))
    out=[]
    for i,r in enumerate(records[:-1]):
        s,c,sa,ca=keys[i];sn,cn,san,can=keys[i+1]
        out.append(dict(event_id=f"{ep}:{i}",family=family,split=split,
             cns_revision=cns_revision,lila_revision=lila_revision,port_revision=port_revision,
             cns=c,lila=s,cns_next=cn,lila_next=sn,action=r["command"],
             consumer=r["next_observation"],next_observation=r["next_observation"],
             lila_next_command=san,cns_next_command=can))
    validate(out)
    return out

@torch.no_grad()
def interventions(student,teacher,bank,*,evaluate="dev"):
    """Map independently in both directions, then apply recipient native
    step to the SAME next observation. Compare self-state and shuffled
    donor state on the same events. No optimizer, no environment advance.
    """
    validate(bank)
    if evaluate not in ("dev","heldout"):raise ValueError("evaluation split")
    student.eval();teacher.eval();ref=student.sensory.weight
    tr=rows(bank,"train",ref.device);ev=[r for r in bank if r["split"]==evaluate]
    if len(ev)<2:raise ValueError("matched heldout cohort")
    cl=fit_plato_key(tr["cns"],tr["lila"]);lc=fit_plato_key(tr["lila"],tr["cns"])
    values={k:[] for k in ("lila_self","lila_swap","lila_shuffle","cns_self","cns_swap","cns_shuffle","lila_target","cns_target")}
    for i,r in enumerate(ev):
        other=ev[(i+1)%len(ev)];x=ref.new_tensor(r["next_observation"])[None,:]
        s=ref.new_tensor(r["lila"])[None,:];c=ref.new_tensor(r["cns"])[None,:]
        alt_s=ref.new_tensor(other["lila"])[None,:];alt_c=ref.new_tensor(other["cns"])[None,:]
        for name,st in (("lila_self",s),("lila_swap",cl(c.double()).to(ref)),
                        ("lila_shuffle",cl(alt_c.double()).to(ref))):
            _,y=student.step(x,st);values[name].append(y)
        for name,st in (("cns_self",c),("cns_swap",lc(s.double()).to(ref)),
                        ("cns_shuffle",lc(alt_s.double()).to(ref))):
            _,y=teacher.step(x,st.T);values[name].append(y)
        values["lila_target"].append(ref.new_tensor(r["lila_next_command"])[None,:])
        values["cns_target"].append(ref.new_tensor(r["cns_next_command"])[None,:])
    result={}
    for name in ("lila","cns"):
        target=torch.cat(values[name+"_target"])
        for arm in ("self","swap","shuffle"):
            y=torch.cat(values[name+"_"+arm])
            result[name+"_"+arm+"_command_mae"]=float((y-target).abs().mean())
    return dict(**result,events=len(ev),split=evaluate,paired_native_step=True,
                closed_loop_certified=False,teacher_absent_learning_certified=False)

def body_geometry_objective(student,records,teacher_keys,teacher_chart,student_chart,*,chart_weight=1.,relation_weight=0.):
    """Detached teacher state at same post-observation boundary, with
    recipient recurrent replay. Add to existing task/action objective.
    Charts frozen on train anchors; bounded local Gram, no global bank.
    """
    if not records or len(records)>256 or any(not 0<=w<float("inf") for w in (chart_weight,relation_weight)):
        raise ValueError("bounded train word")
    ref=student.sensory.weight;state=student.reset();keys=[]
    ep=records[0]["episode_id"]
    for i,r in enumerate(records):
        if (r["split"]!="train" or r["episode_id"]!=ep or r["step"]!=i or
                (i and (records[i-1]["terminal"] or records[i-1]["next_observation"]!=r["observation"]))):
            raise ValueError("train-only contiguous word")
        state,_=student.step(ref.new_tensor(r["observation"])[None,:],state)
        keys.append(state)
    h=torch.cat(keys);t=teacher_keys.detach()
    loss=chart_weight*chart_loss(h,t,teacher_chart,student_chart)
    if relation_weight:loss=loss+relation_weight*relational_loss(h,t)
    return loss
