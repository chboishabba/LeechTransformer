"""Coordinate-wise consumer geometry for a fixed compact chart.
Offline train/dev compiler/referee; no full biological graph or new
optimizer. FP64 estimates of exact-real inequalities, not certified
floating-point intervals. The actual hot successor is the box center.
"""
import math
import torch
from models.x369_reduced_connectome import to_wave,conjugate

@torch.no_grad()
def geometry(chart):
    m,c=(conjugate(chart[k].double()) for k in ("M","C"))
    r=m.shape[0];F=to_wave(torch.eye(r,device=m.device,dtype=m.dtype)).T
    b=to_wave(chart["B"].double().T).T
    R,H=(to_wave(chart[k].double()) for k in ("R","H"))
    D=to_wave(chart["D"].double()) if "D" in chart else None
    P=to_wave(chart["P"].double().T).T if "P" in chart else None
    if (D is None)!=(P is None) or (D is not None and bool(b.count_nonzero())):
        raise ValueError("paired sensory correction")
    return dict(M=m,C=c,F=F,B=b,R=R,H=H,D=D,P=P)

def full_at(g,z,u,alpha):
    a=g["F"].T@(g["C"]@z+g["B"]@u)
    p=a.tanh();v=g["M"]@(g["F"]@p)
    if g["D"] is not None:
        a0=g["D"]@z
        v=v+g["P"]@((a0+u).tanh()-a0.tanh())
    return (1-alpha)*z+alpha*v,a,p

def correction_slope(u):
    # tanh' in [0,1], |tanh''|<=2, hence difference derivative
    # bounded by min(1,2|u|). Exact real; numerical estimate here.
    return (2*u.abs()).clamp_max(1)

@torch.no_grad()
def box_step(g,z,u,radius,actual_next,alpha,input_radius=None):
    center,a,p=full_at(g,z,u,alpha)
    q=(g["F"].T@g["C"]).abs()@radius
    if input_radius is not None:
        if input_radius.shape!=u.shape or not torch.isfinite(input_radius).all() or bool((input_radius<0).any()):
            raise ValueError("input uncertainty")
        q=q+(g["F"].T@g["B"]).abs()@input_radius
    variation=torch.maximum((a+q).tanh()-p,p-(a-q).tanh()).clamp_min(0)
    # Signed multiplication is performed before taking the absolute.
    bound=(1-alpha)*radius+alpha*((g["M"]@g["F"]).abs()@variation)
    if g["D"] is not None:
        # Split the state variation at fixed center input from the
        # input variation at the perturbed state (tanh is 1-Lipschitz).
        term=correction_slope(u)*(g["D"].abs()@radius)
        if input_radius is not None:term=term+input_radius
        bound=bound+alpha*(g["P"].abs()@term)
    # Local signed defect relative to actual hot execution, includes its
    # observed numerical discrepancy from this FP64 ideal evaluation.
    # FP64 arithmetic and transform rounding still not enclosed.
    return bound+(center-actual_next).abs()

@torch.no_grad()
def replay_box(core,chart,drives,initial,*,readback_limit,radius=None):
    if not drives or initial.shape!=(core.n,1) or not math.isfinite(readback_limit) or readback_limit<0:
        raise ValueError("one bounded trajectory")
    g=geometry(chart);z=initial.clone()
    r=torch.zeros_like(z,dtype=torch.float64) if radius is None else radius.double().clone()
    if r.shape!=z.shape or not torch.isfinite(r).all() or bool((r<0).any()):
        raise ValueError("initial uncertainty box")
    # Native readout rows may be rounded relative to FP64 chart transform;
    # compare actual native logits to the full ideal consumer explicitly.
    records=[]
    for u in drives:
        zn,logits=core.sensor_step(z,u)
        r=box_step(g,z.double(),u.double(),r,zn.double(),core.alpha)
        scores=g["R"]@zn.double();w=int(logits[:,0].argmax())
        contrast=g["R"][w]-g["R"]
        slack=(scores[w]-scores).flatten()-(contrast.abs()@r).flatten()
        mask=torch.arange(scores.shape[0],device=z.device)!=w
        native_h=core.read_state(zn).T
        read=(g["H"].abs()@r+(g["H"]@zn.double()-native_h.double()).abs()).max()
        finite=bool(torch.isfinite(r).all() and torch.isfinite(slack).all() and torch.isfinite(read))
        records.append(dict(winner=w,state_radius_max=float(r.max()),state_radius_l2=float(r.norm()),
            readback_error=float(read),minimum_slack=float(slack[mask].min()),
            paid=finite and bool((slack[mask]>0).all()) and float(read)<=readback_limit,
            motor=logits[:,0].cpu().tolist(),readback=native_h[:,0].cpu().tolist()))
        z=zn
    return z,r,records

@torch.no_grad()
def demand_scores(chart,drives,alpha,initial=None):
    """Reverse finite-horizon tile proposal; all consumers are charged.
    Full ideal train trace only. Absolute adjoints are conservative
    influence proxies, normalized per time to avoid overflow. Ranking
    is not a certificate; separately replay the selected cut on dev.
    """
    g=geometry(chart);r=g["M"].shape[0];k=r//8
    z=g["M"].new_zeros((r,1)) if initial is None else initial.double().clone()
    if not drives or z.shape!=(r,1):raise ValueError("train trajectory")
    trace=[]
    A=(g["M"]@g["F"]).abs();T=g["F"].T.abs()
    for u in drives:
        u=u.double();n,a,p=full_at(g,z,u,alpha)
        trace.append((z,u,a,p));z=n
    # Motor contrasts, not merely raw output energy; include readback.
    R=g["R"];d=(R[:,None]-R[None,:]).abs().amax((0,1))+g["H"].abs().amax(0)
    m=g["M"].reshape(k,8,k,8).permute(0,2,1,3)
    c=g["C"].reshape(k,8,k,8).permute(0,2,1,3)
    sm=torch.zeros((k,k),dtype=z.dtype,device=z.device);sc=torch.zeros_like(sm)
    v=torch.zeros_like(d)
    for state,u,a,p in reversed(trace):
        q=d+v;q=q/q.max().clamp_min(1)
        # Actual signed tile action before absolute, preserving local
        # cancellation. Nonlinearity slope is a local ranking heuristic.
        phase=g["F"]@p
        mm=torch.einsum("ijab,jb->ija",m,phase.reshape(k,8)).abs()
        cc=torch.einsum("ijab,jb->ija",c,state.reshape(k,8)).abs()
        cm=T.T@((1-p.flatten().square()).clamp_min(0)*(A.T@q))
        sm+=torch.einsum("ia,ija->ij",q.reshape(k,8),mm)
        sc+=torch.einsum("ia,ija->ij",cm.reshape(k,8),cc)
        v=(1-alpha)*q+alpha*((g["F"].T@g["C"]).abs().T@(A.T@q))
        if g["D"] is not None:
            v+=alpha*(g["D"].abs().T@(correction_slope(u).flatten()*(g["P"].abs().T@q)))
    if not torch.isfinite(sm).all() or not torch.isfinite(sc).all():raise ValueError("nonfinite demand")
    return {"M":sm.flatten(),"C":sc.flatten()}
