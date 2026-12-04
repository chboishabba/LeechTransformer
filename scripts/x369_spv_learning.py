"""Native whole-model forward proposal lane with original-source acceptance.

Uses the existing signed adaptive coupled-secant proposal and head
sufficient statistic. The arm is a new explicitly registered schedule;
not falsely labelled the existing Fisher/retained-suffix optimizer.
Every accepted change must lower the ORIGINAL model objective on the
same fit rows. No reverse AD. No CPU model or implicit backend fallback.
"""
import math,time,torch,numpy as np
from scripts.x369_geometric_learning import forward,shared_readout
from scripts.x369_adaptive_forward import adaptive_step,adaptive_parameter

@torch.no_grad()
def source_observe(model,problem,*,literal=False):
    from scripts.x369_geometric_learning import kwargs,loss
    modes=[getattr(b.moe,"_fixed_executor","source") for b in model.blocks]
    hooks=[];rows=[]
    for b in model.blocks:
        if literal:b.moe._fixed_executor="source"
        hooks.append(b.moe.register_forward_hook(lambda _,a,o:rows.append((o[2].detach(),o[3].detach()))))
    try:
        x,y,attn,mask,prefix=problem
        z,h,_,_=model(x,**kwargs(model))
        obj=loss(model,h,z,y,None)
        # One packed observation transfer per dtype, not a per-layer sync.
        ids=torch.cat([a.reshape(-1) for a,b in rows]).cpu().numpy()
        signs=torch.cat([b.reshape(-1) for a,b in rows]).cpu().numpy()
        offset=0;out=[]
        for a,b in rows:
            n=a.numel();out.append((ids[offset:offset+n].reshape(tuple(a.shape)),signs[offset:offset+n].reshape(tuple(b.shape))))
            offset+=n
        return obj,out
    finally:
        for hook in hooks:hook.remove()
        for b,mode in zip(model.blocks,modes):b.moe._fixed_executor=mode

def matches(source,routes,native):
    obj,ce,n=source
    return (n==native["targets"] and len(routes)==len(native["routes"])
        and math.isclose(float(obj),native["objective"],rel_tol=2e-3,abs_tol=5e-4)
        and math.isclose(float(ce),native["ce"],rel_tol=2e-3,abs_tol=5e-4)
        and all(np.array_equal(a,x) and np.array_equal(b,y)
            for (a,b),(x,y) in zip(routes,native["routes"])))

@torch.no_grad()
def step(backend,model,problem,t,lr,sigma,*,coupled=True):
    if not (type(t) is int and t>=1 and math.isfinite(lr) and lr>0 and math.isfinite(sigma) and sigma>0):
        raise ValueError("explicit native forward update policy")
    before=backend.receipt();tic=time.perf_counter()
    source,routes=source_observe(model,problem);base,ce,n=source
    r=backend.run(problem)
    if not matches(source,routes,r):raise ValueError("native baseline source route/sign/objective mismatch")
    source_calls=1
    # Alternating original head sufficient-statistic and full active
    # parameter-family visits. All source proposals use same actual rows.
    # Scope differs from Fisher schedule; registered separately.
    if t%2==1:
        p=model.head.weight
        if not p.requires_grad:raise ValueError("trainable source head")
        name="head.weight";old=p.clone()
        try:
            grad,credit=backend.head_credit(problem)
            v=(base.new_tensor(backend.last["objective"]),)
            p.copy_(old-lr*grad)
            q=backend.objective(problem)
            resident_accept=bool(torch.isfinite(q[0]) and q[0]<v[0])
        except BaseException:
            p.copy_(old);raise
        proposal=dict(parameter=name,head_credit=credit,native_head_proposal=True,
            tied_readout=shared_readout(model),native_objective_before=float(v[0]),
            native_objective_after=float(q[0]),native_accepted=resident_accept)
    else:
        visit=t//2-1;name,p,_,_=adaptive_parameter(model,visit);old=p.clone()
        try:
            proposal=adaptive_step(model,problem,visit,sigma,
                objective=lambda:backend.objective(problem),coupled=coupled)
            resident_accept=bool(proposal["accepted"])
        except BaseException:
            p.copy_(old);raise
    accepted=False;winning_guard=None
    try:
        if resident_accept and not torch.equal(p,old):
            current,ordered=source_observe(model,problem);source_calls+=1
            actual,actual_ce,nn=current
            if nn!=n:raise ValueError("source target coverage changed")
            winning_guard=matches(current,ordered,backend.last)
            accepted=winning_guard and bool(torch.isfinite(actual) and actual<base)
    finally:
        if not accepted:p.copy_(old)
    end=actual if accepted else base;end_ce=actual_ce if accepted else ce
    after=backend.receipt()
    if after["calls"]<=before["calls"]:raise ValueError("native proposal not exercised")
    return dict(parameter=name,accepted=accepted,source_reopened=source_calls>1,
        original_source_objective_acceptance=all(getattr(b.moe,"_fixed_executor","source")=="source" for b in model.blocks),
        registered_source_objective_acceptance=True,source_guard_executor=getattr(model.blocks[0].moe,"_fixed_executor","source"),baseline_route_guard=True,winning_route_guard=winning_guard,source_forward_calls=source_calls,
        native_model_calls=after["calls"]-before["calls"],
        native_executed_segments=after["executed_segments"]-before["executed_segments"],
        native_reused_segments=after["reused_segments"]-before["reused_segments"],
        native_cache_hits=after["cache_hits"]-before["cache_hits"],
        native_revision_uploads=after["revision_uploads"]-before["revision_uploads"],
        native_revision_bytes=after["revision_bytes"]-before["revision_bytes"],
        native_seconds=after["wall_seconds"]-before["wall_seconds"],
        native_proposal=proposal,spv_forward=after,train_ce_before=float(ce),
        train_ce_after=float(end_ce),objective_before=float(base),objective_after=float(end),
        target_tokens=n,backward_calls=0,full_gradient_claimed=False,
        schedule="alternating_head_full_adaptive_v1",parameter_delta_norm=float((p-old).norm()),
        source_guard_seconds=time.perf_counter()-tic-(after["wall_seconds"]-before["wall_seconds"]))
