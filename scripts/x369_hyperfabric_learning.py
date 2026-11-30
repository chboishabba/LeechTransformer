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
    cache=[];ds=[];ws=[];grad=g.new_zeros(D)
    for a,(ids,h,_,w,values,_,x,_) in zip(groups,records):
        if w.shape[1]!=2:raise ValueError("top-two relative credit required")
        all_f=score_features(x[:,None,:].expand_as(h),h,core.hyperfabric_residual)
        if not bool(torch.isfinite(all_f).all()):raise ValueError("nonfinite hyperfabric features")
        cache.append(all_f)
        f=all_f[torch.arange(x.shape[0],device=x.device)[:,None],ids]
        v=(values*a[:,None,:]).sum(-1)
        credit=w*(v-(w*v).sum(-1,keepdim=True))
        grad+=(credit[...,None]*f).sum((0,1))
        ds.append(f[:,0]-f[:,1]);ws.append(w[:,0]*w[:,1])
    # The feature coefficients are ALREADY in the outer/inner invariant
    # chart (not native triads). Do not apply the hidden chart a second time.
    replay=route_reweight(model,problem,ctx,score_cache=cache)
    if not all(torch.equal(a,b) for a,b in zip(base[:4],replay[:4])):
        raise ValueError("hyperfabric retained baseline differs")
    D=torch.cat(ds);w=torch.cat(ws);delta,solve=fisher_direction(D,w,grad)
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
    return dict(train_ce_before=float(base[3]),train_ce_after=float(q[3]),target_tokens=n,
        objective_before=float(base[2]),objective_after=float(q[2]),layer=j,
        parameter="moe.hyperfabric_weight",hyperfabric_kind=core.hyperfabric_residual,
        route_accepted=accepted,route_trials=trials,metric_solve=solve,
        route_parameter_delta_norm=float((p-old).norm()),selected_route_scale=chosen if accepted else None,
        full_source_replay=full,full_expert_suffix_calls=1+int(full),
        retained_reweight_calls=1+sum(t.get("changed",False) for t in trials),
        all_expert_feature_cache_sites=len(cache),backward_calls=0,full_gradient_claimed=False)
