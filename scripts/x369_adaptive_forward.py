"""Signed, bounded forward-subspace contraction of the actual source.
Original Leech-LILA Kornienko; DASHI hyperfabric, existing Fisher,
prefix/suffix and coordinate owners. Secants are measured finite
proposals, not derivatives at routing discontinuities.
"""
import math
from types import MethodType
import torch
from scripts.x369_geometric_learning import prefix_state,suffix,forward,direction
from models.x369_binary_hyperfabric import score_features

def adaptive_family_visit(step,layers):
    """Common absolute period, disjoint from all dedicated slot3/5 visits."""
    if type(step) is not int or type(layers) is not int or step<1 or layers<1:
        raise ValueError("absolute schedule")
    period=max(8,2*layers)
    return (step-7)//period if step%period==7 else None

def native_coordinate(p,k):
    # All tensor ranks, including scalar and positional endpoints.
    # Native complement is retained even when observed rows are deficient.
    u=torch.zeros_like(p, memory_format=torch.contiguous_format)
    u.reshape(-1)[k%p.numel()]=1
    return u

def adaptive_parameter(model,visit):
    """Absolute cursor over all active parameter families; no rank cutoff.
    Each successive full family cycle advances the native coordinate.
    Separate dedicated route/Fisher slots are retained.
    """
    if type(visit) is not int or visit<0:raise ValueError("absolute visit")
    arms=[(name,p) for name,p in model.named_parameters() if p.requires_grad and p.numel()]
    if not arms:raise ValueError("no active parameters")
    name,p=arms[visit%len(arms)]
    return name,p,visit//len(arms),len(arms)

@torch.no_grad()
def signed_basis(p,rows,visit):
    """Small signed observed subspace, plus a deterministic native axis.
    Modified Gram-Schmidt only for the chosen directions. No global rank
    claim; near-dependent candidates are refused, never erase source.
    """
    candidates=[("native",native_coordinate(p,visit))]
    if rows is not None and rows.numel():
        for k in range(min(2,rows.shape[0])):
            candidates.append(("signed_relative",rows[(2*visit+k)%rows.shape[0]].reshape_as(p)))
    elif p.ndim in (1,2):
        candidates.append(("geometric",direction(p,visit)))
    basis=[];kinds=[]
    for kind,q in candidates:
        v=q.clone()
        if not bool(torch.isfinite(v).all()):raise ValueError("nonfinite direction")
        scale=v.norm()
        if float(scale)==0:continue
        v=v/scale
        for _ in range(2):
            for b in basis:v=v-(v*b).sum()*b
        norm=v.norm()
        if float(norm)>32*torch.finfo(p.dtype).eps:
            basis.append(v/norm);kinds.append(kind)
    return basis,kinds

@torch.no_grad()
def adaptive_step(model,problem,visit,sigma,layer=None):
    """Earlier router or general parameter family. Recompute complete
    affected suffix for every trial. Full source verifies baseline and
    winning objective; no route-cell or derivative assumption.
    """
    if model.training or type(visit) is not int or visit<0 or not math.isfinite(sigma) or sigma<=0:
        raise ValueError("adaptive scope")
    source=forward(model,problem)
    if not bool(torch.isfinite(source[0])):raise ValueError("nonfinite source")
    rows=[];families=None
    if layer is not None:
        if not 0<=layer<len(model.blocks)-1:raise ValueError("earlier route")
        core=model.blocks[layer].moe;p=core.hyperfabric_weight
        name=f"blocks.{layer}.moe.hyperfabric_weight";coordinate=visit
        if not p.requires_grad or core.hyperfabric_residual not in ("pair","e8"):
            raise ValueError("active signed route")
        if "select_source_experts" in core.__dict__ or getattr(core,"route_probe_action",None) is not None:
            raise ValueError("unmodified route")
        boundary=prefix_state(model,problem,layer);original=core.select_source_experts
        def observe(_self,x,h):
            ids,w=original(x,h)
            if ids.shape[1]!=2:raise ValueError("top-two source")
            f=score_features(x[:,None,:].expand_as(h),h,core.hyperfabric_residual)
            a=f[torch.arange(x.shape[0],device=x.device)[:,None],ids]
            rows.append(a[:,0]-a[:,1]);return ids,w
        core.select_source_experts=MethodType(observe,core)
        try:base=suffix(model,problem,layer,boundary)
        finally:delattr(core,"select_source_experts")
        if not rows:raise ValueError("no source rows")
        design=torch.cat(rows)
        evaluate=lambda:suffix(model,problem,layer,boundary)
    else:
        name,p,coordinate,families=adaptive_parameter(model,visit)
        design=None
        if name.startswith("blocks."):
            layer=int(name.split(".")[1]);boundary=prefix_state(model,problem,layer)
            evaluate=lambda:suffix(model,problem,layer,boundary)
        else:
            # Token/position/readout and any nonblock active parameter:
            # do not reuse a boundary which may depend on the proposal.
            evaluate=lambda:forward(model,problem)
        base=evaluate()
    if base[2]!=source[2] or not all(torch.equal(a,b) for a,b in zip(base[:2],source[:2])):
        raise ValueError("retained boundary disagreement")
    old=p.clone();directions,kinds=signed_basis(p,design,coordinate)
    base_value=float(base[0]);best=None;best_tensor=None;best_label=None
    trials=[];slopes=[];curves=[];accepted=False;replayed=False
    def trial(candidate,label):
        nonlocal best,best_tensor,best_label
        p.copy_(candidate)
        if torch.equal(p,old):
            trials.append(dict(label=label,changed=False));return base_value
        q=evaluate();v=float(q[0])
        trials.append(dict(label=label,changed=True,objective=v if math.isfinite(v) else None))
        if math.isfinite(v) and v<base_value and (best is None or v<float(best[0])):
            best=q;best_tensor=p.clone();best_label=label
        return v
    try:
        for i,u in enumerate(directions):
            lo=trial(old-sigma*u,f"axis{i}-")
            hi=trial(old+sigma*u,f"axis{i}+")
            slopes.append((hi-lo)/(2*sigma))
            curves.append((hi+lo-2*base_value)/(sigma*sigma))
        # Diagonal secant model in the signed observed plane. Negative
        # curvature is not promoted to positive Fisher curvature.
        # Regularized positive scaling is only a proposal heuristic.
        if slopes and all(math.isfinite(v) for v in slopes+curves):
            coeff=p.new_tensor([-g/max(abs(c),1e-6) for g,c in zip(slopes,curves)])
            if bool(torch.isfinite(coeff).all()) and float(coeff.norm())>0:
                coeff=coeff/coeff.norm()
                u=sum((c*b for c,b in zip(coeff,directions)),torch.zeros_like(p))
                norm=float(u.norm())
                if math.isfinite(norm) and norm>0:
                    u=u/norm
                    for scale in (sigma/2,sigma):
                        trial(old+scale*u,f"contracted:{scale:.17g}")
        if best_tensor is not None:
            p.copy_(best_tensor);actual=forward(model,problem);replayed=True
            accepted=actual[2]==best[2] and all(torch.equal(a,b) for a,b in zip(actual[:2],best[:2])) and float(actual[0])<base_value
    finally:
        if not accepted:p.copy_(old)
    q=actual if accepted else source
    return dict(train_ce_before=float(source[1]),train_ce_after=float(q[1]),target_tokens=source[2],
        objective_before=base_value,objective_after=float(q[0]),parameter=name,layer=layer,
        native_coordinate=coordinate,active_parameter_families=families,direction_kinds=kinds,
        observed_rows=0 if design is None else design.shape[0],subspace_dimension=len(directions),
        secant_slopes=[v if math.isfinite(v) else None for v in slopes],
        secant_curvatures=[v if math.isfinite(v) else None for v in curves],
        trials=trials,accepted=accepted,accepted_label=best_label if accepted else None,
        parameter_delta_norm=float((p-old).norm()),full_source_replay=replayed,
        trial_source_calls=sum(t["changed"] for t in trials),route_cell_fixed=False,
        native_complement_scheduled=True,full_gradient_claimed=False,backward_calls=0)
