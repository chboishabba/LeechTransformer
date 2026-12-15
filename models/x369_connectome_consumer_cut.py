"""Paper 9 inspired consumer cuts of a FIXED reduced recurrent operator.
All bounds here are real-arithmetic inequalities evaluated in FP64;
no directed-rounding or source-graph fidelity certification. A cut may
refuse. Reopening starts from the SAME initial state and input word.
"""
import math
import torch
from models.x369_reduced_connectome import ReducedConnectome,split_tiles,to_wave

def merged_packet(hot,cold):
    if hot["rank"]!=cold["rank"]:raise ValueError("rank")
    r=hot["rank"];ids=torch.cat((hot["ids"],cold["ids"]))
    values=torch.cat((hot["values"],cold["values"]))
    order=ids.argsort()
    if not torch.equal(ids[order],torch.arange((r//8)**2,device=ids.device)):
        raise ValueError("exact complementary tile cover")
    return dict(rank=r,ids=ids[order],values=values[order])

def dense(packet):
    r=packet["rank"];k=r//8;v=packet["values"]
    blocks=v.new_zeros((k*k,8,8)).index_copy(0,packet["ids"],v)
    return blocks.reshape(k,k,8,8).transpose(1,2).reshape(r,r)

@torch.no_grad()
def envelope(full,hot):
    # Use the actual paired full and hot reduced tensors, no assumed
    # zero signed residual or inferred operator equivariance.
    fM,fC=(dense(full[k]).double() for k in ("M","C"))
    hM,hC=(dense(hot[k]).double() for k in ("M","C"))
    return dict(rank=fM.shape[0],M=float(fM.norm()),C=float(fC.norm()),
                hotM=float(hM.norm()),deltaM=float((fM-hM).norm()),
                deltaC=float((fC-hC).norm()))

def advance_error(e,state_norm,alpha,env,correction_lipschitz=0.):
    """One step: full Lipschitz constant times prior error plus local
    truncation defect at hot state. Frobenius bounds induced norms."""
    return ((1-alpha)+alpha*(env["M"]*env["C"]+correction_lipschitz))*e+alpha*(
        env["deltaM"]*math.sqrt(env["rank"])+env["hotM"]*env["deltaC"]*state_norm)

@torch.no_grad()
def consumer_margin(logits,ports,e):
    """Pairwise covector differences, tighter than two global output bounds.
    Candidate's score must strictly exceed every competitor even after
    adverse residual. Return diagnostic, never a safety/authority receipt."""
    if logits.ndim!=2 or logits.shape[1]!=1 or ports.shape[0]!=logits.shape[0]:
        raise ValueError("single consumer trajectory")
    w=int(logits[:,0].argmax());g=logits[:,0].double()
    gap=g[w]-g
    radius=(ports.double()[w]-ports.double()).norm(dim=1)*e
    mask=torch.arange(g.numel(),device=g.device)!=w
    valid=bool(torch.isfinite(g).all() and torch.isfinite(radius).all() and (gap[mask]>radius[mask]).all())
    return dict(winner=w,margin_paid_real_estimate=valid,
        minimum_slack=float((gap-radius)[mask].min()))

@torch.no_grad()
def replay_cut(core,drives,initial,env,*,readback_limit,state_error=0.):
    if (not math.isfinite(readback_limit) or readback_limit<0
            or not math.isfinite(state_error) or state_error<0 or not drives):
        raise ValueError("declared replay budget")
    z=initial.clone();e=state_error;records=[]
    correction=0. if core.D is None else 2*float(core.D.double().norm())*float(core.P.double().norm())
    for u in drives:
        e=advance_error(e,float(z.double().norm()),core.alpha,env,correction)
        z,logits=core.sensor_step(z,u)
        m=consumer_margin(logits,core.ports,e)
        readback=float(core.H.double().norm())*e
        finite=math.isfinite(e) and math.isfinite(readback) and bool(torch.isfinite(z).all())
        records.append(dict(**m,state_error_bound=e,readback_error_bound=readback,
             paid=finite and m["margin_paid_real_estimate"] and readback<=readback_limit))
    return z,records

@torch.no_grad()
def adaptive_replay(full,chart,drives,initial,budgets,*,alpha,source_identity,readback_limit):
    """Finite registered cut ladder. No global policy or exact source claim.
    Every retry replays same word from same initial FULL-reduced state.
    No automatic mid-trajectory carrier mutation. Cold tiles are opened
    only at the episode boundary, currently as complete reference matrices
    for this offline calibration planner, NOT ordinary donor-absent runtime.
    """
    if not budgets or budgets!=sorted(set(budgets)) or any(not 0<=v<=1 for v in budgets):
        raise ValueError("ordered cut fractions")
    n=chart["M"].shape[0];total=(n//8)**2;attempts=[]
    for f in budgets:
        k=math.ceil(total*f)
        hot={name:split_tiles(chart[name],k)[0] for name in ("M","C")}
        env=envelope(full,hot)
        core=ReducedConnectome(hot["M"],hot["C"],*(chart[k] for k in ("B","R","H")),
                               alpha=alpha,source_identity=source_identity,
                               **{k:chart[k] for k in ("D","P") if k in chart})
        z,records=replay_cut(core,drives,initial,env,readback_limit=readback_limit)
        ok=all(r["paid"] for r in records)
        attempts.append(dict(fraction=f,tiles_per_operator=k,bytes=core.resident_bytes(),
                             envelope=env,paid=ok,records=records))
        if ok:return core,z,attempts
    return None,None,attempts
