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
from scripts.x369_stage_trace import mark,span,traced

@torch.no_grad()
@traced("pytorch.source_evaluation")
def source_observe(model,problem,*,literal=False,retained=None,start=0):
    from scripts.x369_geometric_learning import kwargs,loss,suffix_hidden
    modes=[getattr(b.moe,"_fixed_executor","source") for b in model.blocks]
    hooks=[];rows=[];boundaries=[];route_core=None;route_sites=[]
    if start and (retained is None or "boundaries" not in retained):
        raise ValueError("complete source boundary required")
    if start==0 and retained is not None:
        if retained.get("want_final_route"):
            b=model.blocks[-1];route_core=b.moe
            if hasattr(route_core,"_selected_credit_observer"):raise ValueError("nested route observer")
            route_core._selected_credit_observer=lambda x,h,ids,w,values,h1:route_sites.append(
                tuple(v.detach() for v in (x,h,ids,w,values,h1)))
            hooks.append(b.attn.register_forward_hook(lambda _,a,o:retained.setdefault("route_attention",[]).append(o[0].detach())))
            hooks.append(b.register_forward_hook(lambda _,a,o:retained.setdefault("route_raw",[]).append(o[0].detach())))
            if b.even_student is not None:
                hooks.append(b.even_student.register_forward_hook(lambda _,a,o:retained.setdefault("route_even",[]).append(o.detach())))
        if retained.get("want_final_affine"):
            b=model.blocks[-1]
            hooks.append(b.even_student[-1].register_forward_pre_hook(lambda _,a:retained.setdefault("affine_inputs",[]).append(a[0].detach())))
            hooks.append(b.register_forward_hook(lambda _,a,o:retained.setdefault("affine_raw",[]).append(o[0].detach())))
            hooks.append(b.attn.register_forward_hook(lambda _,a,o:retained.setdefault("affine_attention",[]).append(o[0].detach())))
            hooks.append(b.moe.register_forward_hook(lambda _,a,o:retained.setdefault("affine_expert",[]).append(o[0].detach())))
        for b in model.blocks:
            hooks.append(b.register_forward_pre_hook(lambda _,a:boundaries.append(a[0].detach().clone())))
    for b in model.blocks[start:]:
        if literal:b.moe._fixed_executor="source"
        hooks.append(b.moe.register_forward_hook(lambda _,a,o:rows.append((o[2].detach(),o[3].detach()))))
    try:
        x,y,attn,mask,prefix=problem
        if start==0:
            z,h,_,_=model(x,**kwargs(model))
        elif start==len(model.blocks):
            h=retained["hidden"];z=model.head(h)
        else:
            h=suffix_hidden(model,problem,start,retained["boundaries"][start]);z=model.head(h)
        obj=loss(model,h,z,y,None)
        # One packed observation transfer per dtype, not a per-layer sync.
        with span("pytorch.route_sign_readback"):
            ids=torch.cat([a.reshape(-1) for a,b in rows]).cpu().numpy() if rows else None
            signs=torch.cat([b.reshape(-1) for a,b in rows]).cpu().numpy() if rows else None
        offset=0;out=[] if start==0 else list(retained["routes"][:start])
        for a,b in rows:
            n=a.numel();out.append((ids[offset:offset+n].reshape(tuple(a.shape)),signs[offset:offset+n].reshape(tuple(b.shape))))
            offset+=n
        if start==0 and retained is not None:
            if len(boundaries)!=len(model.blocks):raise ValueError("source boundary coverage")
            retained.update(boundaries=boundaries,hidden=h.detach().clone(),routes=out)
            if retained.get("want_final_affine"):
                if any(len(retained.get(k,[]))!=1 for k in ("affine_inputs","affine_raw","affine_attention","affine_expert")):
                    raise ValueError("literal final affine source observation")
                retained["affine_logits"]=z.detach()
            if route_core is not None:
                from models.trialectic_wave_prior import rotate3,directed_trialectic_invariants
                if len(route_sites)!=x.shape[1] or len(retained["route_raw"])!=1 or len(retained["route_attention"])!=1:
                    raise ValueError("actual complete route capture")
                records=[];signs=rows[-1][1]
                u=torch.stack([v[0] for v in route_sites]);hist=torch.stack([v[1] for v in route_sites])
                ids=torch.stack([v[2] for v in route_sites])
                selected=hist.gather(2,ids[...,None].expand(-1,-1,-1,hist.shape[-1]))
                features=directed_trialectic_invariants(rotate3(u)[:,:,None,:].expand_as(selected),selected)
                for i,(u,h0,ids,w,values,h1) in enumerate(route_sites):
                    records.append((ids,h0,h1,w,values,features[i],u,signs[:,i]))
                raw=retained["route_raw"][0];residual=boundaries[-1]+retained["route_attention"][0]
                even=None if not retained.get("route_even") else model.blocks[-1].even_output_scale*retained["route_even"][0]
                retained["route_context"]=((raw,z,*obj,records),residual,even)
        return obj,out
    finally:
        for hook in hooks:hook.remove()
        if route_core is not None:delattr(route_core,"_selected_credit_observer")
        for b,mode in zip(model.blocks,modes):b.moe._fixed_executor=mode

@torch.no_grad()
@traced("pytorch.source_final_even")
def source_final_even(model,problem,retained,p):
    """Actual final affine consumer, with the original two additions.
    Only an exclusive final linear weight/bias revision is admitted.
    """
    from scripts.x369_geometric_learning import loss
    b=model.blocks[-1];linear=b.even_student[-1]
    aliases=[n for n,q in model.named_parameters(remove_duplicate=False)
        if q.untyped_storage().data_ptr()==p.untyped_storage().data_ptr()]
    expected=f"blocks.{len(model.blocks)-1}.even_student.{len(b.even_student)-1}."+("weight" if p is linear.weight else "bias")
    if (not retained.get("want_final_affine") or aliases!=[expected]
        or not (p is linear.weight or p is linear.bias)):
        return None
    residual=retained["boundaries"][-1]+retained["affine_attention"][0]
    delta=retained["affine_expert"][0]+b.even_output_scale*linear(retained["affine_inputs"][0])
    raw=residual+delta
    h=model.final_norm(raw);z=model.head(h)
    return loss(model,h,z,problem[1],None),retained["routes"]

def source_cut(model,p):
    # A complete source suffix is valid only if every alias starts at or
    # after this boundary. Unknown consumers force the full source.
    names=[n for n,q in model.named_parameters(remove_duplicate=False)
        if q.untyped_storage().data_ptr()==p.untyped_storage().data_ptr()]
    if not names:return 0
    cuts=[]
    for n in names:
        if n.startswith("blocks."):cuts.append(int(n.split(".")[1]))
        elif n.startswith("head."):cuts.append(len(model.blocks))
        else:return 0
    return min(cuts)

def mismatch_details(source,routes,native):
    """Diagnose exact discrete mismatches; a small gap is not a waiver."""
    obj,ce,n=source
    details=dict(source_objective=float(obj),native_objective=native["objective"],
        source_ce=float(ce),native_ce=native["ce"],source_targets=n,native_targets=native["targets"],
        source_layers=len(routes),native_layers=len(native["routes"]),layers=[])
    gaps=native.get("route_gaps",[])
    for j,((ids,signs),(a,b)) in enumerate(zip(routes,native["routes"])):
        if ids.shape!=a.shape or signs.shape!=b.shape:
            details["layers"].append(dict(layer=j,shape_mismatch=True));continue
        bad_id=(ids!=a).any(axis=-1);bad_sign=(signs!=b).any(axis=-1)
        bad=bad_id|bad_sign
        if not bad.any():continue
        i,t=map(int,np.argwhere(bad)[0])
        gap=float(gaps[j][i,t]) if j<len(gaps) else None
        details["layers"].append(dict(layer=j,route_sites=int(bad_id.sum()),sign_sites=int(bad_sign.sum()),
            first_row=i,first_site=t,source_ids=ids[i,t].tolist(),native_ids=a[i,t].tolist(),
            source_signs=signs[i,t].tolist(),native_signs=b[i,t].tolist(),native_score_gap=gap))
    return details

def require_baseline(source,routes,native):
    if not matches(source,routes,native):
        raise ValueError("native baseline source route/sign/objective mismatch: "+repr(mismatch_details(source,routes,native)))

@traced("source.acceptance_compare")
def matches(source,routes,native):
    obj,ce,n=source
    # These are the original scalar conversions; do not synchronize again.
    return (n==native["targets"] and len(routes)==len(native["routes"])
        and math.isclose(float(obj),native["objective"],rel_tol=2e-3,abs_tol=5e-4)
        and math.isclose(float(ce),native["ce"],rel_tol=2e-3,abs_tol=5e-4)
        and all(np.array_equal(a,x) and np.array_equal(b,y)
            for (a,b),(x,y) in zip(routes,native["routes"])))

@torch.no_grad()
def step(backend,model,problem,t,lr,sigma,*,coupled=True):
    if not (type(t) is int and t>=1 and math.isfinite(lr) and lr>0 and math.isfinite(sigma) and sigma>0):
        raise ValueError("explicit native forward update policy")
    if backend.kind=="resident_ar_consumer_cut_v2":return consumer_cut_step(backend,model,problem,t,lr,sigma)
    before=backend.receipt();tic=time.perf_counter()
    retained={};source,routes=source_observe(model,problem,retained=retained);base,ce,n=source
    r=backend.run(problem)
    require_baseline(source,routes,r)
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
    accepted=False;winning_guard=None;reopened_blocks=0
    try:
        if resident_accept and not torch.equal(p,old):
            cut=source_cut(model,p)
            current,ordered=source_observe(model,problem,retained=retained if cut else None,start=cut);source_calls+=1
            reopened_blocks=len(model.blocks)-cut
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
        source_guard_reopened_blocks=reopened_blocks,source_guard_baseline_blocks=len(model.blocks),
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


@torch.no_grad()
@traced("learning.consumer_cut")
def consumer_cut_step(backend,model,problem,t,lr,sigma):
    """Bounded demand: find one verified improving update, not an optimum
    over a mixed secant stencil. No skipped trial is certified inferior.
    Deterministic work cap and cursor, independent of measured clocks.
    """
    from scripts.x369_adaptive_forward import native_coordinate
    from scripts.x369_geometric_learning import direction,final_raw_credit
    before=backend.receipt();tic=time.perf_counter()
    final=model.blocks[-1].even_student;core=model.blocks[-1].moe
    route_p=core.c3_residual_weight
    route_aliases=[n for n,p in model.named_parameters(remove_duplicate=False)
        if p.untyped_storage().data_ptr()==route_p.untyped_storage().data_ptr()]
    has_route=core.top_k==2 and route_p.requires_grad and route_aliases==[
        f"blocks.{len(model.blocks)-1}.moe.c3_residual_weight"]
    route_visit=has_route and t%8==4
    has_affine=final is not None and final[-1].weight.requires_grad
    affine_visit=has_affine and t%4==2
    retained={"want_final_affine":affine_visit,"want_final_route":route_visit};source,routes=source_observe(model,problem,retained=retained)
    base,ce,n=source
    if getattr(backend,"isolated_revision_protocol",False):backend.begin_step(t,source,routes)
    native=backend.run(problem)
    require_baseline(source,routes,native)
    calls=1;accepted=False;winning_guard=None;reopened_blocks=0;trials=[];credit=None
    if t%2:
        name="head.weight";p=model.head.weight;kind="native_head_credit";count=1
        if not p.requires_grad:raise ValueError("trainable source head")
        proposals=(None,)
    elif affine_visit:
        p=final[-1].weight;name=f"blocks.{len(model.blocks)-1}.even_student.final.weight"
        kind="retained_final_affine";count=1;proposals=(None,)
        y=problem[1];raw=retained["affine_raw"][0];a=retained["affine_inputs"][0]
        g=final_raw_credit(model,raw,retained["affine_logits"],y,None,n,include_resonance=True)*model.blocks[-1].even_output_scale
        affine_gradient=g.flatten(0,1).T@a.flatten(0,1)
        if affine_gradient.shape!=p.shape or not bool(torch.isfinite(affine_gradient).all()):raise ValueError("finite source affine credit")
        credit=dict(kind="existing_final_raw_credit",weight_gradient_norm=float(affine_gradient.norm()),additional_baseline_forwards=0)
    elif route_visit:
        from scripts.x369_route_geometry384 import fisher_direction
        p=core.c3_residual_weight;name=f"blocks.{len(model.blocks)-1}.moe.c3_residual_weight"
        kind="retained_route_credit";count=1;proposals=(None,)
        observed=retained["route_context"][0]
        g,D,w=relative_credit(model,problem,observed)
        # PNP batch-or-bypass: fixed bounded work, original residual
        # remains the authority. Unpaid metric uses explicitly labelled
        # analytic source direction, never claims Fisher convergence.
        v,solve=fisher_direction(D,w,g,iters=8)
        metric=bool(solve["converged"])
        if not metric:v=g
        norm=float(v.norm())
        if not math.isfinite(norm):raise ValueError("finite route proposal")
        route_delta=v*min(lr,sigma/max(norm,1e-30))
        credit=dict(kind="bounded_relative_fisher" if metric else "analytic_route_bypass",
            metric_solve=solve,additional_baseline_forwards=0)
    else:
        if has_affine:visit=t//8-1 if has_route else t//4-1
        else:visit=t//2-1-((t+3)//8 if has_route else 0)
        name,p,epoch,families=adaptive_parameter(model,visit)
        # Every two complete family rounds visit the next native axis.
        # Interleave the existing C3 rank-one chart without dropping the
        # native complement; other tensor ranks keep their native axis.
        coordinate=epoch//2
        kind="geometric" if epoch%2 and p.ndim in (1,2) else "native"
        u=direction(p,coordinate) if kind=="geometric" else native_coordinate(p,coordinate)
        u=u/u.norm()
        if not bool(torch.isfinite(u).all()):raise ValueError("finite signed proposal")
        count=2;sign=1 if coordinate%2==0 else -1
        proposals=(sign,-sign)
    old=p.clone();cut=source_cut(model,p)
    end, end_ce=base,ce
    try:
        for signed in proposals:
            sparse=False
            with span("learning.parameter_proposal",kind=kind,parameter=name):
                if kind=="native_head_credit":credit=backend.head_propose(problem,lr)
                elif kind=="retained_final_affine":p.copy_(old-lr*affine_gradient)
                elif kind=="retained_route_credit":p[0,p.shape[-1]//2:].copy_(old[0,p.shape[-1]//2:]-route_delta)
                elif kind=="native" and p.is_contiguous():
                    idx=coordinate%p.numel()
                    # Preserve every other bitword, including signed zero.
                    p.view(-1)[idx].copy_(old.view(-1)[idx]+signed*sigma)
                    if not torch.equal(p,old):sparse=backend.patch_coordinate(p,idx)
                else:p.copy_(old+(signed*sigma)*u)
            if torch.equal(p,old):
                trials.append(dict(sign=signed,changed=False,status="rounded_noop"));continue
            r=backend.run(problem,route_parameter=p if route_visit else None)
            if r is None:
                trials.append(dict(sign=signed,changed=True,status="route_cell_unresolved"));continue
            v=r["objective"]
            trial=dict(sign=signed,changed=True,native_objective=v,status="native_nonimproving",resident_coordinate_patch=sparse)
            if math.isfinite(v) and v<native["objective"]:
                local=source_final_even(model,problem,retained,p) if affine_visit else None
                if route_visit:
                    from scripts.x369_geometric_learning import route_reweight,RouteCellChanged
                    try:
                        with span("pytorch.source_route_reweight"):
                            q=route_reweight(model,problem,retained["route_context"])
                        local=(q[2:5],retained["routes"])
                    except RouteCellChanged:
                        calls+=1;trial["status"]="source_route_cell_unresolved";trials.append(trial);continue
                if local is not None:current,ordered=local
                else:
                    current,ordered=source_observe(model,problem,retained=retained if cut else None,start=cut)
                    reopened_blocks+=len(model.blocks)-cut
                calls+=1
                actual,actual_ce,nn=current
                if nn!=n:raise ValueError("source target coverage changed")
                winning_guard=matches(current,ordered,r)
                trial.update(source_objective=float(actual),source_guard=winning_guard,
                    status="source_refused")
                with span("source.acceptance_decision",parameter=name):
                    if winning_guard and bool(torch.isfinite(actual) and actual<base):
                        accepted=True;end,end_ce=actual,actual_ce;trial["status"]="accepted"
            trials.append(trial)
            if accepted:break
    finally:
        if not accepted:
            with span("learning.rollback",parameter=name):p.copy_(old)
    if getattr(backend,"isolated_revision_protocol",False):
        backend.finish_step(accepted,current if accepted else None,ordered if accepted else None)
    after=backend.receipt()
    return dict(parameter=name,accepted=accepted,source_reopened=calls>1,
        original_source_objective_acceptance=all(getattr(b.moe,"_fixed_executor","source")=="source" for b in model.blocks),
        registered_source_objective_acceptance=True,source_guard_executor=getattr(model.blocks[0].moe,"_fixed_executor","source"),
        baseline_route_guard=True,winning_route_guard=winning_guard,source_forward_calls=calls,
        source_guard_reopened_blocks=reopened_blocks,source_guard_baseline_blocks=len(model.blocks),
        native_model_calls=after["calls"]-before["calls"],
        native_executed_segments=after["executed_segments"]-before["executed_segments"],
        native_reused_segments=after["reused_segments"]-before["reused_segments"],
        native_cache_hits=after["cache_hits"]-before["cache_hits"],
        native_revision_uploads=after["revision_uploads"]-before["revision_uploads"],
        native_revision_bytes=after["revision_bytes"]-before["revision_bytes"],
        native_head_updates=after["native_head_updates"]-before["native_head_updates"],
        native_coordinate_patches=after["coordinate_patches"]-before["coordinate_patches"],
        native_retained_route_calls=after["retained_route_calls"]-before["retained_route_calls"],
        native_retained_route_refusals=after["retained_route_refusals"]-before["retained_route_refusals"],
        native_seconds=after["wall_seconds"]-before["wall_seconds"],
        native_proposal=dict(kind=kind,trials=trials,proposal_cap=count,
            skipped=count-len(trials),mixed_secants_evaluated=0,
            terminal="verified_improvement" if accepted else "unresolved",
            final_affine_available=has_affine,final_route_available=has_route,
            global_optimum_claimed=False,unvisited_candidates_ruled_out=False,credit=credit),
        spv_forward=after,train_ce_before=float(ce),train_ce_after=float(end_ce),
        objective_before=float(base),objective_after=float(end),target_tokens=n,
        backward_calls=0,full_gradient_claimed=False,schedule="alternating_head_consumer_cut_v2",
        parameter_delta_norm=float((p-old).norm()),
        source_guard_seconds=time.perf_counter()-tic-(after["wall_seconds"]-before["wall_seconds"]))


@torch.no_grad()
@traced("pytorch.relative_credit")
def relative_credit(model,problem,observed):
    """Same top2 selected-score differential, contracted over all sites.
    Proposal arithmetic may regroup sums; actual source acceptance stays.
    """
    from scripts.x369_geometric_learning import final_raw_credit
    raw,z,_,_,n,records=observed
    a=final_raw_credit(model,raw,z,problem[1],None,n,include_resonance=True).transpose(0,1)
    phi=torch.stack([r[5] for r in records]);values=torch.stack([r[4] for r in records])
    w=torch.stack([r[3] for r in records])
    if phi.shape[2]!=2 or values.shape[:3]!=phi.shape[:3] or a.shape[:2]!=phi.shape[:2]:
        raise ValueError("actual top2 source credit sites")
    D=(phi[:,:,0]-phi[:,:,1]).flatten(0,1)
    weight=(w[:,:,0]*w[:,:,1]).flatten()
    contrast=((values[:,:,0]-values[:,:,1])*a).sum(-1).flatten()
    return D.T@(weight*contrast),D,weight
