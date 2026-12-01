"""Explicit warm C3 -> binary/T27 residual extension and forward-only credit.

Original Leech-LILA Kornienko; reuse actual source route-cell replay,
total CE+resonance differential, mixed hyperfabric score producers.
No change to old registration or trained C3 coefficient meaning.
"""
import dataclasses,math
import torch
from models.x369_binary_hyperfabric import score_features

@torch.no_grad()
def transplant_hyperfabric(source,kind,probe,device):
    old=source.cfg.moe_hyperfabric_residual
    if old==kind:return source,dict(hyperfabric_transplant=False,kind=kind)
    if old is not None or kind not in ("pair","e8") or source.cfg.d_model!=384 or source.cfg.moe_route_geometry!="c2_c3_residual" or source.resonator is not None:
        raise ValueError("explicit C3 -> zero hyperfabric residual required")
    if source.training or next(source.parameters()).device.type!="cpu":
        raise ValueError("source eval CPU transplant")
    from models.model import LeechGPT
    from scripts.x369_geometric_learning import task,kwargs
    with torch.random.fork_rng(devices=[]):
        new=LeechGPT(dataclasses.replace(source.cfg,moe_hyperfabric_residual=kind)).to(
            dtype=next(source.parameters()).dtype).eval()
    mismatch=new.load_state_dict(source.state_dict(),strict=False)
    expected={f"blocks.{i}.moe.hyperfabric_weight" for i in range(len(source.blocks))}
    if set(mismatch.missing_keys)!=expected or mismatch.unexpected_keys:
        raise ValueError("unexpected hyperfabric transplant layout")
    for k,v in source.state_dict().items():
        if not torch.equal(v,new.state_dict()[k]):raise ValueError("inherited tensor changed")
    for a,b in zip(source.blocks,new.blocks):
        if bool(torch.count_nonzero(b.moe.hyperfabric_weight)):
            raise ValueError("nonzero initial residual")
        if (a.moe.history_cap,a.even_output_scale)!=(b.moe.history_cap,b.even_output_scale):
            raise ValueError("source history/even contract")
        b.moe.router_selection=a.moe.router_selection;b.moe.temperature=a.moe.temperature
    def observe(m):
        m.to(device)
        try:
            out=[]
            for objective in ("ar","block"):
                x,_,attn,mask,p=task(probe.to(device),objective,max(1,probe.shape[1]//2),369,2)
                z=m(x,attention_mask=attn,denoise_mask=mask,refinement_prefix=p,
                    return_expert_histories=True,**kwargs(m))
                out.extend([z[0].cpu(),z[1].cpu()]+[h.cpu() for h in z[4]])
            return out
        finally:m.to("cpu")
    a=observe(source);b=observe(new)
    if len(a)!=len(b) or not all(torch.equal(x,y) for x,y in zip(a,b)):
        raise ValueError("native AR/block zero residual transplant refused")
    return new,dict(hyperfabric_transplant=True,kind=kind,
        original_tensors_retained=True,ar_block_logits_hidden_history_bitwise=True,
        extra_parameters=384*len(new.blocks),probe_shape=list(probe.shape))

@torch.no_grad()
def hyperfabric_step(model,problem,lr,sigma):
    from scripts.x369_geometric_learning import (prefix_state,route_boundary,route_reweight,
        final_route_observe,final_raw_credit,RouteCellChanged)
    from scripts.x369_route_geometry384 import fisher_direction
    j=len(model.blocks)-1;core=model.blocks[j].moe;p=core.hyperfabric_weight
    if not p.requires_grad or core.hyperfabric_residual not in ("pair","e8") or not all(math.isfinite(v) and v>0 for v in (lr,sigma)):
        raise ValueError("hyperfabric step budget")
    boundary=prefix_state(model,problem,j);ctx=route_boundary(model,problem,boundary);base=ctx[0]
    raw,logits,_,_,n,records=base;_,y,_,mask,prefix=problem
    g=final_raw_credit(model,raw,logits,y,mask,n,include_resonance=True)
    B,T,D=g.shape;pre=T if prefix is None else prefix
    groups=[g[:,i] for i in range(pre)]
    if pre<T:groups.append(g[:,pre:].reshape(B*(T-pre),D))
    if len(groups)!=len(records):raise ValueError("source observation count")
    cache=[];ds=[];ws=[];cs=[];grad=g.new_zeros(D)
    for a,(ids,h,_,w,values,_,x,_) in zip(groups,records):
        if w.shape[1]!=2:raise ValueError("top-two relative credit required")
        all_f=score_features(x[:,None,:].expand_as(h),h,core.hyperfabric_residual)
        if not bool(torch.isfinite(all_f).all()):raise ValueError("nonfinite hyperfabric features")
        cache.append(all_f)
        f=all_f[torch.arange(x.shape[0],device=x.device)[:,None],ids]
        v=(values*a[:,None,:]).sum(-1)
        credit=w*(v-(w*v).sum(-1,keepdim=True))
        grad+=(credit[...,None]*f).sum((0,1))
        ds.append(f[:,0]-f[:,1]);ws.append(w[:,0]*w[:,1]);cs.append(v[:,0]-v[:,1])
    # The feature coefficients are ALREADY in the outer/inner invariant
    # chart (not native triads). Do not apply the hidden chart a second time.
    replay=route_reweight(model,problem,ctx,score_cache=cache)
    if not all(torch.equal(a,b) for a,b in zip(base[:4],replay[:4])):
        raise ValueError("hyperfabric retained baseline differs")
    D=torch.cat(ds);w=torch.cat(ws)
    if core.hyperfabric_residual=="pair":
        delta,solve=signed_pair_fisher(D,w,torch.cat(cs),grad)
    else:delta,solve=fisher_direction(D,w,grad)
    old=p.clone();best=None;chosen=None;accepted=False;full=False;trials=[]
    norm=float(delta.norm())
    if solve["converged"] and norm>0:
        cap=sigma/norm
        try:
            for scale in sorted(set((min(lr,cap),cap/4,cap/2,cap))):
                p.copy_(old-scale*delta[None])
                if torch.equal(old,p):
                    trials.append(dict(scale=scale,changed=False));continue
                try:q=route_reweight(model,problem,ctx,score_cache=cache)
                except RouteCellChanged:
                    trials.append(dict(scale=scale,changed=True,cell=False));continue
                v=float(q[2])
                trials.append(dict(scale=scale,changed=True,cell=True,objective=v if math.isfinite(v) else None))
                if math.isfinite(v) and v<float(base[2]) and (best is None or v<float(best[2])):
                    best=q;chosen=scale
            if best is not None:
                p.copy_(old-chosen*delta[None]);actual=final_route_observe(model,problem,boundary);full=True
                cell=len(actual[5])==len(base[5]) and all(all(torch.equal(a,b) for a,b in zip(u[:3],v[:3]))
                    for u,v in zip(actual[5],base[5]))
                accepted=cell and all(torch.equal(a,b) for a,b in zip(actual[:4],best[:4])) and float(actual[2])<float(base[2])
        finally:
            if not accepted:p.copy_(old)
    q=actual if accepted else base
    orientation=None
    if core.hyperfabric_residual=="e8":
        from models.x369_binary_hyperfabric import e8_orientation_receipt
        # Last actual source site can contain developed history, unlike
        # the initial all-zero expert state. Explicitly label zero history.
        _,h,_,_,_,_,x,_=records[-1]
        orientation=e8_orientation_receipt(x[:,None,:].expand_as(h),h,p)
        orientation.update(source_site=len(records)-1,nonzero_history=bool(torch.count_nonzero(h)))
    if core.hyperfabric_residual=="pair":
        from models.x369_binary_hyperfabric import pair_orientation_receipt
        orientation=pair_orientation_receipt(D,p,w)
    return dict(train_ce_before=float(base[3]),train_ce_after=float(q[3]),target_tokens=n,
        objective_before=float(base[2]),objective_after=float(q[2]),layer=j,
        parameter="moe.hyperfabric_weight",hyperfabric_kind=core.hyperfabric_residual,
        route_accepted=accepted,route_trials=trials,metric_solve=solve,
        orientation_observation=orientation,
        route_parameter_delta_norm=float((p-old).norm()),selected_route_scale=chosen if accepted else None,
        full_source_replay=full,full_expert_suffix_calls=1+int(full),
        retained_reweight_calls=1+sum(t.get("changed",False) for t in trials),
        all_expert_feature_cache_sites=len(cache),backward_calls=0,full_gradient_claimed=False)


@torch.no_grad()
def signed_pair_fisher(D,w,contrast,g,damping=1e-3,iters=128,tolerance=1e-5):
    """Solve the full even+oriented relative feature system.

    For exact top2 local credit g=D^T diag(w) contrast, let
    A=diag(sqrt(w))D, b=diag(sqrt(w))contrast. The identity
    (A^T A+ridge I)^-1 A^T = A^T (A A^T+ridge I)^-1
    lets us solve on the observed rows, NOT the ambient feature width.
    The even and oriented contributions both enter AA^T. The original
    gradient expression and original ridge remain authority: rounding,
    zero/nonpositive direction or poor residual triggers an explicit
    primal fallback, not sign loss. No CPU solver or backwards call.
    """
    from scripts.x369_route_geometry384 import fisher_direction
    if (D.ndim!=2 or D.shape[1]%2 or not D.shape[0] or
        w.shape!=(D.shape[0],) or contrast.shape!=w.shape or g.shape!=(D.shape[1],)
        or not math.isfinite(damping) or damping<=0 or not all(bool(torch.isfinite(x).all())
        for x in (D,w,contrast,g)) or bool((w<0).any())):
        raise ValueError("signed relative system")
    norm=float(g.norm())
    attempt=None
    if D.shape[0]<D.shape[1] and norm>0:
        ridge=max(float((w[:,None]*D.square()).sum(0).mean())*damping,1e-8)
        A=w.sqrt()[:,None]*D;b=w.sqrt()*contrast
        # A retains both even and signed columns; do not use |D|.
        rhs_error=float((A.T@b-g).norm())/norm
        # Only enter the reduced solver when the actual differential
        # agrees with the exact-real row-space credit within tolerance.
        attempt=dict(rhs_relative_error=rhs_error,rows=D.shape[0],
                     full_width=D.shape[1],ridge=ridge,converged=False)
        if math.isfinite(rhs_error) and rhs_error<=tolerance:
            y,info=fisher_direction(A.T,torch.ones_like(g),b,iters=iters,
                                    tolerance=tolerance,ridge_override=ridge)
            delta=A.T@y
            residual=float((D.T@(w*(D@delta))+ridge*delta-g).norm())/norm
            accepted=info["converged"] and math.isfinite(residual) and residual<=tolerance and bool(torch.isfinite(delta).all()) and float(delta@g)>0
            attempt.update(iterations=info["iterations"],native_residual_relative=residual,
                           converged=accepted)
            if accepted:
                return delta,dict(converged=True,iterations=info["iterations"],ridge=ridge,
                    residual_relative=residual,solver="signed_row_dual",dual_attempt=attempt,
                    observed_rows=D.shape[0],parameter_width=D.shape[1],
                    rank_upper_bound=min(D.shape),actual_rank_certified=False,
                    orientation_retained=True)
    x,info=fisher_direction(D,w,g,damping=damping,iters=iters,tolerance=tolerance)
    info.update(solver="full_signed_primal",dual_attempt=attempt,orientation_retained=True)
    return x,info


def hyperfabric_layer_at(step,layers):
    """Late-to-early absolute schedule; single-layer slot is reachable."""
    if type(step) is not int or type(layers) is not int or step<1 or layers<1:
        raise ValueError("absolute step and layers")
    period=max(8,2*layers)
    return layers-1-((step-3)//period)%layers if step%period==3 else None


@torch.no_grad()
def hyperfabric_suffix_step(model,problem,layer,visit,sigma):
    """Earlier-layer signed source rows and retained native complement.
    Recompute all downstream routes/history; no derivative transport claim.
    """
    from types import MethodType
    from scripts.x369_geometric_learning import prefix_state,suffix,forward
    if (model.training or not 0<=layer<len(model.blocks)-1 or
        type(visit) is not int or visit<0 or not math.isfinite(sigma) or sigma<=0):
        raise ValueError("earlier-layer replay budget")
    core=model.blocks[layer].moe;p=core.hyperfabric_weight
    if not p.requires_grad or core.hyperfabric_residual not in ("pair","e8"):
        raise ValueError("active hyperfabric source")
    if ("select_source_experts" in core.__dict__ or
        getattr(core,"route_probe_action",None) is not None or
        hasattr(core,"_retained_hyperfabric_features")):
        raise ValueError("unmodified source required")
    old=p.clone();boundary=prefix_state(model,problem,layer)
    source=forward(model,problem);rows=[]
    original=core.select_source_experts
    def observe(_self,x,h):
        ids,w=original(x,h)
        if ids.shape[1]!=2:raise ValueError("top-two relative source")
        f=score_features(x[:,None,:].expand_as(h),h,core.hyperfabric_residual)
        chosen=f[torch.arange(x.shape[0],device=x.device)[:,None],ids]
        d=chosen[:,0]-chosen[:,1]
        if not bool(torch.isfinite(d).all()):raise ValueError("nonfinite source rows")
        rows.append(d)
        return ids,w
    core.select_source_experts=MethodType(observe,core)
    try:base=suffix(model,problem,layer,boundary)
    finally:delattr(core,"select_source_experts")
    if not rows or source[2]!=base[2] or not all(torch.equal(a,b) for a,b in zip(source[:2],base[:2])):
        raise ValueError("full source and retained prefix disagree")
    if not bool(torch.isfinite(base[0])):raise ValueError("nonfinite source objective")
    D=torch.cat(rows);norms=D.norm(dim=-1)
    active=(norms>0).nonzero(as_tuple=False).flatten()
    # Already in coefficient chart. Preserve all signs; no second transform.
    u=torch.zeros_like(p);coordinate=None;row=None
    if visit%2==0 and active.numel():
        row=int(active[(visit//2)%active.numel()]);u[0]=D[row]/norms[row]
        direction_kind="source_signed_relative"
    else:
        coordinate=(visit//2)%p.shape[-1];u[0,coordinate]=1
        direction_kind="retained_native_coordinate"
    if not bool(torch.isfinite(u).all()):raise ValueError("nonfinite direction")
    trials=[];best=None;chosen=0;accepted=False;replayed=False
    try:
        for sign in (-1,1):
            p.copy_(old+sign*sigma*u)
            if torch.equal(p,old):
                trials.append(dict(sign=sign,changed=False));continue
            q=suffix(model,problem,layer,boundary);v=float(q[0])
            trials.append(dict(sign=sign,changed=True,objective=v if math.isfinite(v) else None))
            if math.isfinite(v) and v<float(base[0]) and (best is None or v<float(best[0])):
                best=q;chosen=sign
        if best is not None:
            p.copy_(old+chosen*sigma*u)
            actual=forward(model,problem);replayed=True
            accepted=(actual[2]==best[2] and all(torch.equal(a,b) for a,b in zip(actual[:2],best[:2]))
                and float(actual[0])<float(source[0]))
    finally:
        if not accepted:p.copy_(old)
    q=actual if accepted else source
    return dict(train_ce_before=float(source[1]),train_ce_after=float(q[1]),
        objective_before=float(source[0]),objective_after=float(q[0]),target_tokens=source[2],
        layer=layer,parameter="moe.hyperfabric_weight",hyperfabric_kind=core.hyperfabric_residual,
        direction_kind=direction_kind,observed_rows=D.shape[0],nonzero_rows=active.numel(),
        observed_row=row,coordinate=coordinate,route_accepted=accepted,route_trials=trials,
        accepted_sign=chosen if accepted else 0,route_parameter_delta_norm=float((p-old).norm()),
        full_source_replay=replayed,full_source_calls=1+int(replayed),prefix_blocks=layer,
        suffix_blocks=(1+sum(t["changed"] for t in trials))*(len(model.blocks)-layer),
        orientation_discarded=False,route_cell_fixed=False,backward_calls=0,
        full_gradient_claimed=False,actual_rank_certified=False)


@torch.no_grad()
def endpoint_step(model,problem,visit,sigma):
    """Complete-input forward proposals for previously excluded endpoints.
    Embedding rows are indexed by actual unmasked token occurrences;
    position rows by actual sequence sites; final norm weight/bias by native axis.
    No prefix cache survives a changed endpoint. All other tensors fixed.
    """
    from scripts.x369_geometric_learning import forward,axis
    if model.training or type(visit) is not int or visit<0 or not math.isfinite(sigma) or sigma<=0:
        raise ValueError("endpoint replay budget")
    x,_,_,mask,_=problem;kind=visit%4;k=visit//4
    if kind==0:
        p=model.tok_emb.weight
        if p is model.head.weight:raise ValueError("tied embedding/head")
        observed=torch.unique(x if mask is None else x[~mask],sorted=True)
        if not observed.numel():
            base=forward(model,problem)
            if not bool(torch.isfinite(base[0])):raise ValueError("nonfinite baseline")
            return dict(train_ce_before=float(base[1]),train_ce_after=float(base[1]),
                target_tokens=base[2],objective_before=float(base[0]),objective_after=float(base[0]),
                parameter="tok_emb.weight",row=None,coordinate=None,accepted_sign=0,
                endpoint_accepted=False,endpoint_trials=[],parameter_delta_norm=0.,
                full_source_replay=False,full_source_calls=1,backward_calls=0,
                full_gradient_claimed=False,reason="all_input_embeddings_masked")
        row=int(observed[k%observed.numel()]);j=k//observed.numel()%p.shape[-1]
        u=axis(p.shape[-1],j,p);view=p[row];name="tok_emb.weight"
    elif kind==1:
        p=model.pos_emb;row=k%x.shape[1];j=k//x.shape[1]%p.shape[-1]
        u=axis(p.shape[-1],j,p);view=p[0,row];name="pos_emb"
    else:
        p=model.final_norm.weight if kind==2 else model.final_norm.bias
        row=None;j=k%p.numel()
        u=axis(p.numel(),j,p);view=p
        name="final_norm.weight" if kind==2 else "final_norm.bias"
    if not p.requires_grad:raise ValueError("frozen endpoint")
    old=view.clone();base=forward(model,problem)
    if not bool(torch.isfinite(base[0])):raise ValueError("nonfinite baseline")
    best=None;chosen=0;accepted=False;replay=False;trials=[]
    try:
        for sign in (-1,1):
            view.copy_(old+sign*sigma*u)
            if torch.equal(old,view):continue
            q=forward(model,problem);v=float(q[0])
            trials.append(dict(sign=sign,objective=v if math.isfinite(v) else None))
            if math.isfinite(v) and v<float(base[0]) and (best is None or v<float(best[0])):
                best=q;chosen=sign
        if best is not None:
            view.copy_(old+chosen*sigma*u);actual=forward(model,problem);replay=True
            accepted=actual[2]==best[2] and all(torch.equal(a,b) for a,b in zip(actual[:2],best[:2])) and float(actual[0])<float(base[0])
    finally:
        if not accepted:view.copy_(old)
    q=actual if accepted else base
    return dict(train_ce_before=float(base[1]),train_ce_after=float(q[1]),target_tokens=base[2],
        objective_before=float(base[0]),objective_after=float(q[0]),parameter=name,row=row,
        coordinate=j,accepted_sign=chosen if accepted else 0,endpoint_accepted=accepted,
        endpoint_trials=trials,parameter_delta_norm=float((view-old).norm()),full_source_replay=replay,
        full_source_calls=1+len(trials)+int(replay),backward_calls=0,full_gradient_claimed=False)
