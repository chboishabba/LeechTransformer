"""Native signed local trace proposal for the existing adaptive learner.
The objective is a frozen experienced action/observation word. This
is not an exact policy gradient, e-prop equality, or proof authority.
No candidate may change the word or retain trial-mutated state.
"""
import math
import torch
from torch.nn import functional as F
from models.x369_embodied_lila import collect,episode_targets,deadline_guard
from scripts.x369_adaptive_forward import adaptive_parameter,adaptive_step,native_coordinate

@torch.no_grad()
def fixed_objective(model,records,returns,targets,arm,carry,process_weight,deadline=None):
    state=model.reset();policy=state.new_zeros(());aux=policy.clone()
    for r,g,target in zip(records,returns,targets):
        deadline_guard(deadline)
        if not carry:state=model.reset()
        state,logits,key=model.observe(r["obs"],state)
        policy=policy-F.log_softmax(logits,-1)[r["action"]]*g
        if arm in ("full_ooda","shuffled_feedback"):
            aux=aux+F.binary_cross_entropy_with_logits(model.prediction(key,r["action"]),logits.new_tensor(target))
    deadline_guard(deadline)
    policy=policy/len(records);aux=aux/len(records);loss=policy+process_weight*aux
    return loss,policy,len(records),dict(policy=float(policy),prediction=float(aux))

@torch.no_grad()
def trace_rows(model,layer,records,returns,*,carry,rho=.9,clip=5.,deadline=None):
    """Only existing tile incidences are visited; signed pre/post
    products from actual forward tensors, not fabricated edge labels.
    Store two tile-sized arrays, not time x full-graph eligibility.
    Trace belongs to this parameter revision and fixed word only.
    """
    if not 0<=rho<=1 or not math.isfinite(clip) or clip<=0:
        raise ValueError("eligibility policy")
    trace=torch.zeros_like(layer.values);credit=torch.zeros_like(trace)
    visits=0;signal=0.
    def observe(_m,args,out):
        nonlocal visits
        local=layer.local_activity(args[0],out)
        trace.mul_(rho).add_(local).clamp_(-clip,clip)
        credit.add_(trace,alpha=signal);visits+=1
    hook=layer.register_forward_hook(observe)
    try:
        state=model.reset();baseline=sum(returns)/len(returns)
        for r,g in zip(records,returns):
            deadline_guard(deadline)
            signal=g-baseline
            if not carry:state=model.reset()
            state,_,_=model.observe(r["obs"],state)
    finally:hook.remove()
    if visits!=len(records) or not torch.isfinite(trace).all() or not torch.isfinite(credit).all():
        raise ValueError("trace traversal")
    return torch.stack((credit.flatten(),trace.flatten())),dict(
        visits=visits,rho=rho,clip=clip,trace_norm=float(trace.norm()),
        credit_norm=float(credit.norm()),trace_bytes=2*trace.numel()*trace.element_size(),
        signal="centered discounted experienced return")

def forward_episode(model,maze,*,max_steps,arm,seed,visit,sigma,carry=True,
                    gamma=.98,process_weight=.25,rho=.9,clip=5.,trace_mode="ordered",deadline=None,collective_proposals=False):
    if type(collective_proposals) is not bool:raise ValueError("explicit collective proposal policy")
    if (maze.split!="train" or not model.compact or trace_mode not in ("ordered","none","shuffled")
            or not math.isfinite(process_weight) or process_weight<0):
        raise ValueError("native compact train-only forward objective")
    model.eval()
    records,score=collect(model,maze,max_steps=max_steps,carry=carry,seed=seed,deadline=deadline)
    returns,targets=episode_targets(records,arm,seed,gamma)
    name,p,coordinate,_=adaptive_parameter(model,visit)
    layer={"core.M.values":model.core.M,"core.C.values":model.core.C}.get(name)
    rows=None;receipt=None
    if layer is not None and trace_mode!="none":
        signals=returns
        if trace_mode=="shuffled" and len(returns)>1:
            shift=1+seed%(len(returns)-1);signals=returns[shift:]+returns[:shift]
        rows,receipt=trace_rows(model,layer,records,signals,carry=carry,rho=rho,clip=clip,deadline=deadline)
        receipt["mode"]=trace_mode
        receipt["shuffled_signal_changed"]=signals!=returns
    if layer is not None and rows is None:
        rows=torch.stack([native_coordinate(p,coordinate+j).flatten() for j in (1,2)])
    objective=lambda:fixed_objective(model,records,returns,targets,arm,carry,process_weight,deadline)
    trial=adaptive_step(model,None,visit,sigma,objective=objective,proposal_rows=rows,
                        collective=collective_proposals)
    # Source owner restores the old parameter on refusal. Always discard
    # local trace after proposal; never attach old certificate to new weights.
    return dict(**score,arm=arm,learning="native_forward_eligibility",trajectory=records,
        trial=trial,eligibility=receipt,trace_retained_after_revision=False,
        core_updated=trial["accepted"] and name.startswith("core."),
        proof_authority=False,donor_assisted=False)
