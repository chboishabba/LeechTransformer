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
    return forward_word(model,records,score,arm=arm,seed=seed,visit=visit,sigma=sigma,
        carry=carry,gamma=gamma,process_weight=process_weight,rho=rho,clip=clip,
        trace_mode=trace_mode,deadline=deadline,collective_proposals=collective_proposals)


def forward_word(model,records,score,*,arm,seed,visit,sigma,carry=True,gamma=.98,
                 process_weight=.25,rho=.9,clip=5.,trace_mode="ordered",deadline=None,
                 collective_proposals=False):
    """Same existing proposal owner, on one already acquired training word."""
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


@torch.no_grad()
def choose_objective_update(p,candidates,propose,assess):
    """Bounded single-parameter transaction. Outer criterion stays fixed.

    propose must use the existing single-parameter adaptive owner. assess
    returns finite, JSON-compatible records with a common loss coordinate.
    Every candidate begins with the exact same parameter; no trial history
    or optimizer state is carried into another candidate.
    """
    old=p.clone();best_tensor=None;best=None;rows=[];committed=False;replay=None
    base=assess()
    if not math.isfinite(base["loss"]):raise ValueError("nonfinite outer baseline")
    try:
        for i,candidate in enumerate(candidates):
            p.copy_(old)
            inner=propose(candidate)
            accepted=inner["trial"]["accepted"]
            q=assess() if accepted else None
            if q is not None and not math.isfinite(q["loss"]):raise ValueError("nonfinite outer candidate")
            rows.append(dict(objective=candidate,trial=inner["trial"],eligibility=inner["eligibility"],
                             outer=q))
            if q is not None and q["loss"]<base["loss"] and (
                    best is None or q["loss"]<rows[best]["outer"]["loss"]):
                best=i;best_tensor=p.clone()
        if best is not None:
            p.copy_(best_tensor);replay=assess()
            if not math.isfinite(replay["loss"]):raise ValueError("nonfinite outer replay")
            committed=replay==rows[best]["outer"] and replay["loss"]<base["loss"]
        return dict(before=base,candidates=rows,proposed_index=best,
                    selected_index=best if committed else None,replay=replay,
                    accepted=committed,outer_calls=1+sum(q["outer"] is not None for q in rows)+int(replay is not None),
                    current_semantic_authority=False,outer_criterion_revised=False)
    finally:
        if not committed:p.copy_(old)


@torch.no_grad()
def meta_forward_episode(model,maze,assessment_maze,*,candidates,assessment,max_steps,
                         seed,visit,sigma,carry=True,trace_mode="ordered",deadline=None,
                         collective_proposals=False,rechart=None,prior_assessment=None):
    if (not model.compact or maze.split!="train" or assessment_maze.split!="train" or
            maze.family==assessment_maze.family or maze.fingerprint()==assessment_maze.fingerprint() or
            trace_mode not in ("ordered","none","shuffled")):
        raise ValueError("separate registered training-only assessment family/layout")
    model.eval()
    records,score=collect(model,maze,max_steps=max_steps,carry=carry,seed=seed,deadline=deadline)
    other,other_score=collect(model,assessment_maze,max_steps=max_steps,carry=carry,
                              seed=seed+104729,deadline=deadline)
    decision=None
    if rechart is not None:
        from scripts.x369_egocentric_maze import replay_word,assessment_decision
        decision=assessment_decision(rechart,prior_assessment,
            replay_word(assessment_maze,other,other_score,max_steps))
        assessment=decision["chosen"]
    returns,targets=episode_targets(other,assessment["arm"],seed+104729,.98)
    name,p,_,_=adaptive_parameter(model,visit)
    def propose(candidate):
        return forward_word(model,records,score,**candidate,seed=seed,visit=visit,sigma=sigma,
                            carry=carry,trace_mode=trace_mode,deadline=deadline,
                            collective_proposals=collective_proposals)
    def assess():
        loss,policy,n,components=fixed_objective(model,other,returns,targets,assessment["arm"],
                                                carry,assessment["process_weight"],deadline)
        return dict(loss=float(loss),policy=float(policy),target_tokens=n,components=components)
    selection=choose_objective_update(p,candidates,propose,assess)
    decision_fields=dict(assessment_rechart=decision) if decision is not None else {}
    return dict(**score,**decision_fields,learning="native_forward_objective_selection",trajectory=records,
        assessment_trajectory=other,assessment_score=other_score,assessment_objective=assessment,
        selection=selection,parameter=name,trace_retained_after_revision=False,
        core_updated=selection["accepted"] and name.startswith("core."),
        proof_authority=False,donor_assisted=False)
