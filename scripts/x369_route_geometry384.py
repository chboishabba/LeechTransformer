"""384 source-relative geometry; original Leech-LILA Kornienko, DASHI.

Reuse native contiguous C3 triads and punctured-nine wave owners. Their
layouts are distinct: transpose explicitly, never relabel a native
checkpoint or claim its original action is the transported action.
"""
import math
import torch
from models.trialectic_wave_prior import wave3,unwave3
from models.punctured_nine_wave_prior import real_fourier9_basis

def lanes(x):
    if x.shape[-1]%24:raise ValueError("24D blocks required")
    return x.reshape(*x.shape[:-1],-1,8,3).transpose(-1,-2)

def reopen_lanes(x):
    if x.shape[-2:]!=(3,8):raise ValueError("3 by 8")
    return x.transpose(-1,-2).reshape(*x.shape[:-3],-1)

def chart(x,dual=False):
    """C3 channel Fourier, then puncture chart on each channel lane.
    For row-vector primal map A, coefficient map is A^{-T}.
    Puncture centre gauge is nonorthogonal; use actual inverse, not A^T.
    """
    z=lanes(wave3(x))
    B=real_fourier9_basis(device=x.device,dtype=x.dtype)
    A=B[1:];inv=B[1:].T-B[:1].T
    return z@(inv.T if dual else A)

def unchart(z,dual=False):
    B=real_fourier9_basis(device=z.device,dtype=z.dtype)
    A=B[1:];inv=B[1:].T-B[:1].T
    return unwave3(reopen_lanes(z@(A.T if dual else inv)))

def metric_chart(x):
    """Euclidean-isometric SOLVER chart, distinct from the raw puncture
    wave action. F F^T=I-J/9; multiply the constant site axis by 3
    before F, leaving its seven-dimensional orthogonal complement.
    No metric distortion silently introduced into the trust radius.
    """
    z=lanes(wave3(x));z=z+2*z.mean(-1,keepdim=True)
    F=real_fourier9_basis(device=x.device,dtype=x.dtype)[1:]
    return (z@F).reshape(x.shape)

def metric_reopen(x):
    z=x.reshape(*x.shape[:-1],-1,3,8)
    F=real_fourier9_basis(device=x.device,dtype=x.dtype)[1:]
    z=z@F.T;z=z+2*z.mean(-1,keepdim=True)
    return unwave3(reopen_lanes(z))

def channel_sectors(x):
    z=wave3(x).reshape(*x.shape[:-1],-1,3)
    return dict(dc=float(z[...,0].square().sum()),phase=float(z[...,1:].square().sum()))

def relative_design(observed):
    """Actual selected top2 design, one covector per site/row.
    Score difference is a native 384-vector; zero or dependent rows
    are not additional degrees of freedom.
    """
    ds=[];ps=[]
    for _,_,_,w,_,phi,_,_ in observed[5]:
        if w.shape[1]!=2 or phi.shape[-1]%24:raise ValueError("top2 / 24D geometry")
        ds.append(phi[:,0]-phi[:,1])
        ps.append(w[:,0]*w[:,1])
    return torch.cat(ds),torch.cat(ps)

def fisher_direction(design,weights,g,damping=1e-3,iters=128,tolerance=1e-5,*,ridge_override=None):
    """Damped selected-score Fisher contraction, matrix-free native CG.
    H = D^T diag(w1*w2) D + damping I. This is the selected router
    distribution metric, NOT the full language-loss Hessian.
    Damping is relative to mean diagonal; nullspace is not discarded.
    The scalar solve stays on the source device, no CPU/SVD fallback.
    """
    if (design.ndim!=2 or weights.shape!=(design.shape[0],) or g.shape!=(design.shape[1],)
        or damping<=0 or iters<1 or tolerance<=0 or not all(bool(torch.isfinite(x).all())
        for x in (design,weights,g)) or bool((weights<0).any())):
        raise ValueError("Fisher system")
    if not design.shape[0]:raise ValueError("empty design")
    D=design;w=weights;d=D.shape[1]
    diagonal=(w[:,None]*D.square()).sum(0)
    ridge=max(float(diagonal.mean())*damping,1e-8) if ridge_override is None else float(ridge_override)
    if not math.isfinite(ridge) or ridge<=0:raise ValueError("Fisher ridge")
    def matvec(v):return D.T@(w*(D@v))+ridge*v
    norm=float(g.norm())
    if norm==0:return g.clone(),dict(converged=True,iterations=0,residual_relative=0.,ridge=ridge)
    x=torch.zeros_like(g);r=g.clone();z=r/(diagonal+ridge);p=z.clone();rz=(r*z).sum()
    count=0;restarts=0
    for i in range(iters):
        Ap=matvec(p);den=(p*Ap).sum()
        if not bool(torch.isfinite(den)) or float(den)<=0:break
        alpha=rz/den;x=x+alpha*p;r=r-alpha*Ap;count=i+1
        # Recursive residual can drift from the original system in FP32.
        # Refresh on apparent convergence or a periodic restart, then
        # restart PCG in the same SPD metric; never relax the gate.
        if float(r.norm())<=tolerance*norm or count%32==0:
            r=g-matvec(x)
            if float(r.norm())<=tolerance*norm:break
            z=r/(diagonal+ridge);p=z.clone();rz=(r*z).sum();restarts+=1
            if not bool(torch.isfinite(rz)) or float(rz)<=0:break
            continue
        z=r/(diagonal+ridge);new=(r*z).sum()
        if not bool(torch.isfinite(new)) or float(rz)<=0:break
        p=z+(new/rz)*p;rz=new
    residual=float((matvec(x)-g).norm())/norm
    good=math.isfinite(residual) and residual<=tolerance and bool(torch.isfinite(x).all()) and float((x*g).sum())>0
    return x,dict(converged=good,iterations=count,residual_relative=residual,ridge=ridge,
        iteration_budget=iters,residual_restarts=restarts,
        observed_rows=D.shape[0],parameter_width=d,rank_upper_bound=min(D.shape),
        actual_rank_certified=False)

@torch.no_grad()
def metric_route_step(model,problem,lr,sigma,solver_chart="fisher384"):
    """New optional optimizer, separate warm registration. Retained
    whole-block trust trials; original source replay is authority.
    Refuse a nonconverged metric solve; no fabricated update or fallback.
    """
    from scripts.x369_geometric_learning import (prefix_state,route_boundary,route_reweight,
        final_route_observe,final_route_credit,RouteCellChanged)
    j=len(model.blocks)-1;p=model.blocks[j].moe.c3_residual_weight
    if not p.requires_grad or not math.isfinite(lr) or not math.isfinite(sigma) or min(lr,sigma)<=0:
        raise ValueError("route update budget")
    h=prefix_state(model,problem,j);ctx=route_boundary(model,problem,h);base=ctx[0]
    replay=route_reweight(model,problem,ctx)
    if not all(torch.equal(a,b) for a,b in zip(base[:4],replay[:4])):
        raise ValueError("retained baseline differs")
    g=final_route_credit(model,problem,base,include_resonance=True)[0,p.shape[-1]//2:]
    D,w=relative_design(base)
    # Solve in the actual tensor chart with native-Euclidean metric.
    # D and g transform together; reopen and verify the source system.
    if solver_chart=="fisher_hyperfabric":
        from models.x369_binary_hyperfabric import hyper_chart,hyper_reopen,degree_energy
        A=hyper_chart(D);v=hyper_chart(g)
        z,solve=fisher_direction(A,w,v)
        delta=hyper_reopen(z)
        solve["degree_gradient_energy"]=degree_energy(v)
        solve["degree_proposal_energy"]=degree_energy(z)
        # Full observed Fisher, including all cross-degree couplings.
        solve["degree_truncation"]=False
    elif solver_chart=="fisher384":
        z,solve=fisher_direction(metric_chart(D),w,metric_chart(g))
        delta=metric_reopen(z)
    else:raise ValueError("unknown metric chart")
    gn=float(g.norm())
    native_residual=float((D.T@(w*(D@delta))+solve["ridge"]*delta-g).norm())/gn if gn else 0.
    solve["native_residual_relative"]=native_residual
    solve["converged"]=solve["converged"] and math.isfinite(native_residual) and native_residual<=2e-5
    solve["solver_chart"]=solver_chart
    old=p.clone();accepted=False;full=False;trials=[];best=None;chosen=None
    norm=float(delta.norm())
    if solve["converged"] and norm>0:
        cap=sigma/norm
        scales=sorted(set((min(lr,cap),cap/4,cap/2,cap)))
        try:
            for scale in scales:
                p.copy_(old);p[0,p.shape[-1]//2:].sub_(scale*delta)
                if torch.equal(p,old):
                    trials.append(dict(scale=scale,changed=False));continue
                try:q=route_reweight(model,problem,ctx)
                except RouteCellChanged:
                    trials.append(dict(scale=scale,cell=False,changed=True));continue
                v=float(q[2]);finite=math.isfinite(v)
                trials.append(dict(scale=scale,cell=True,changed=True,objective=v if finite else None))
                if finite and v<float(base[2]) and (best is None or v<float(best[2])):
                    best=q;chosen=scale
            if best is not None:
                p.copy_(old);p[0,p.shape[-1]//2:].sub_(chosen*delta)
                actual=final_route_observe(model,problem,h);full=True
                cell=len(actual[5])==len(base[5]) and all(all(torch.equal(a,b) for a,b in zip(u[:3],v[:3]))
                    for u,v in zip(actual[5],base[5]))
                accepted=cell and all(torch.equal(a,b) for a,b in zip(actual[:4],best[:4])) and float(actual[2])<float(base[2])
        finally:
            if not accepted:p.copy_(old)
    q=actual if accepted else base
    return dict(train_ce_before=float(base[3]),train_ce_after=float(q[3]),target_tokens=base[4],
        objective_before=float(base[2]),objective_after=float(q[2]),layer=j,
        parameter="moe.c3_residual_weight",route_accepted=accepted,route_trials=trials,
        route_parameter_delta_norm=float((p-old).norm()),gradient_sectors=channel_sectors(g),
        proposal_sectors=channel_sectors(delta),metric_solve=solve,
        selected_route_scale=chosen if accepted else None,full_source_replay=full,
        full_expert_suffix_calls=1+int(full),retained_reweight_calls=1+sum(t.get("changed",False) for t in trials),
        prefix_blocks=j,suffix_blocks=1+int(full),backward_calls=0,full_gradient_claimed=False,
        metric="selected_top2_relative_fisher",whole_loss_hessian_claimed=False)
