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

def native_spd_solve(matrix,rhs):
    """Small FP64 positive-definite system. Native device only.
    Prefer installed native Cholesky; retain a device-local LDL
    elimination for backends without that operation. No explicit
    inverse, CPU factorization, or diagonal-only approximation.
    """
    try:
        L,info=torch.linalg.cholesky_ex(matrix,check_errors=False)
        if int(info)==0:
            y=torch.cholesky_solve(rhs[:,None],L).squeeze(-1)
            if bool(torch.isfinite(y).all()):return y,"native_cholesky"
    except (RuntimeError,NotImplementedError) as exc:
        if "out of memory" in str(exc).lower():raise
    # SPD Schur elimination with unit lower triangular factors.
    S=matrix.clone();b=rhs.clone();cols=[];pivots=[];transformed=[]
    for i in range(len(b)):
        pivot=S[i,i].clone()
        if not bool(torch.isfinite(pivot)) or float(pivot)<=0:raise ValueError("nonpositive native SPD pivot")
        v=S[i+1:,i]/pivot
        cols.append(v);pivots.append(pivot);transformed.append(b[i].clone())
        if v.numel():
            S[i+1:,i+1:]-=pivot*v[:,None]*v[None,:]
            b[i+1:]-=v*b[i]
    y=torch.stack(transformed)/torch.stack(pivots)
    for i in range(len(b)-1,-1,-1):
        y[i]-=cols[i]@y[i+1:]
    return y,"native_ldl"

@torch.no_grad()
def observed_row_direction(D,w,g,ridge,tolerance,*,row_cap=128):
    """Full signed source system in the smaller observed-row chart.
    A = sqrt(w) D; (A^T A + ridge I)x=g. General Woodbury RHS,
    not only g in row space. FP64 avoids cancellation in the lift.
    Gate the returned source-dtype direction against the unchanged
    original FP source matvec, not just the reduced residual.
    """
    m,d=D.shape
    if not 0<m<d or m>row_cap:return None,dict(attempted=False,reason="row_budget")
    a=D.double()*w.double().sqrt()[:,None];b=g.double()
    gram=a@a.T
    gram.diagonal().add_(ridge)
    try:
        z,backend=native_spd_solve(gram,a@b)
    except (ValueError,RuntimeError,NotImplementedError) as exc:
        if "out of memory" in str(exc).lower():raise
        return None,dict(attempted=True,converged=False,reason="native_factorization_failed",rows=m,error=str(exc)[:240])
    x64=(b-a.T@z)/ridge
    # Check the lifted equation in FP64 and separately in source dtype.
    # No claim that FP32 rounding can always meet the original gate.
    norm64=float(b.norm())
    if not norm64:return g.clone(),dict(attempted=True,converged=True,backend=backend,rows=m,residual_relative=0.)
    true64=float((a.T@(a@x64)+ridge*x64-b).norm())/norm64
    x=x64.to(g.dtype)
    residual=float((D.T@(w*(D@x))+ridge*x-g).norm())/float(g.norm())
    good=math.isfinite(residual) and residual<=tolerance and bool(torch.isfinite(x).all()) and float(x@g)>0
    return x,dict(attempted=True,converged=good,backend=backend,rows=m,parameter_width=d,
        residual_relative=residual,fp64_residual_relative=true64,original_dtype=str(g.dtype),
        signed_cross_couplings_retained=True)

def fisher_direction(design,weights,g,damping=1e-3,iters=128,tolerance=1e-5,*,ridge_override=None):
    """Damped selected-score Fisher contraction, native observed rows or CG.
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
    direct,attempt=observed_row_direction(D,w,g,ridge,tolerance)
    if attempt.get("converged",False):
        return direct,dict(converged=True,iterations=0,residual_relative=attempt["residual_relative"],ridge=ridge,
            iteration_budget=iters,residual_restarts=0,solver="observed_row_direct",direct_attempt=attempt,
            observed_rows=D.shape[0],parameter_width=d,rank_upper_bound=min(D.shape),actual_rank_certified=False)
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
        iteration_budget=iters,residual_restarts=restarts,solver="native_cg",direct_attempt=attempt,
        observed_rows=D.shape[0],parameter_width=d,rank_upper_bound=min(D.shape),
        actual_rank_certified=False)

@torch.no_grad()
def metric_route_step(model,problem,lr,sigma,solver_chart="fisher384",*,spectral_observer=None):
    """New optional optimizer, separate warm registration. Retained
    whole-block trust trials; original source replay is authority.
    Refuse a nonconverged metric solve; no fabricated update or fallback.
    """
    from scripts.x369_geometric_learning import (prefix_state,route_boundary,route_reweight,
        final_route_observe,final_route_credit,RouteCellChanged,route_cell_equal)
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
                cell=route_cell_equal(actual[5],base[5])
                accepted=cell and all(torch.equal(a,b) for a,b in zip(actual[:4],best[:4])) and float(actual[2])<float(base[2])
        finally:
            if not accepted:p.copy_(old)
    q=actual if accepted else base
    spectral_receipt=None
    if spectral_observer is not None:
        # Observe the actual accepted/reverted source, not the trial proposal.
        # Original full route replay remains the only learning authority.
        try:
            current_design,_=relative_design(q)
            spectral_receipt=spectral_observer.observe(current_design,p[0,p.shape[-1]//2:])
        except BaseException:
            p.copy_(old)
            spectral_observer.close()
            raise
    result=dict(train_ce_before=float(base[3]),train_ce_after=float(q[3]),target_tokens=base[4],
        objective_before=float(base[2]),objective_after=float(q[2]),layer=j,
        parameter="moe.c3_residual_weight",route_accepted=accepted,route_trials=trials,
        route_parameter_delta_norm=float((p-old).norm()),gradient_sectors=channel_sectors(g),
        proposal_sectors=channel_sectors(delta),metric_solve=solve,
        selected_route_scale=chosen if accepted else None,full_source_replay=full,
        full_expert_suffix_calls=1+int(full),retained_reweight_calls=1+sum(t.get("changed",False) for t in trials),
        prefix_blocks=j,suffix_blocks=1+int(full),backward_calls=0,full_gradient_claimed=False,
        metric="selected_top2_relative_fisher",whole_loss_hessian_claimed=False)
    if spectral_observer is not None:result["native_spectral_observation"]=spectral_receipt
    return result
