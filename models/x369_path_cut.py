"""Nonperiodic path Hamiltonian for consumer-relative fine reopening.
DASHI geometry, original Leech-LILA Kornienko. Structural donors:
Base369Ternary27PathCubeSpectralBandsExact (path != torus),
Bi-fractal graph-port Schur and indexed signed-debt cuts. Classical
weighted graph Laplacian / binary Potts / finite dynamic programming.
Not a quantum Hamiltonian, Hamiltonian-cycle solver or global
neural error certificate. All score/cost arithmetic on source device.
"""
import math
import torch

def energy(debt,site,edge,mask):
    """Old sites and edges to next site; current endpoint is forced open.
    E = residual debt + site cost + weighted graph cut. No wrap edge.
    """
    u=mask.to(debt.dtype)
    v=torch.cat((u[:,1:],torch.ones_like(u[:,:1])),1)
    return ((1-u)*debt+site*u+edge*(u-v).square()).sum(-1)

@torch.no_grad()
def minimize_path(debt,site,edge,cap,minimum):
    """Batched min-plus path contraction, fixed endpoint=1.
    State (previous bit, exact reopened-old count). Return one
    minimizing candidate across minimum..cap, deterministic ties.
    O(H*N*cap) work/pointers; no dense graph or spectral inverse.
    In floating point this is a candidate, not an exact optimum claim.
    """
    H,N=debt.shape
    if N<1 or site.shape!=debt.shape or edge.shape!=debt.shape or minimum.shape!=(H,) or not 0<=cap<=N:
        raise ValueError("path DP scope")
    inf=float("inf")
    zero=debt.new_full((H,cap+1),inf);one=zero.clone()
    zero[:,0]=debt[:,0]
    if cap:one[:,1]=site[:,0]
    ptr=[]
    for i in range(1,N):
        e=edge[:,i-1:i]
        stay0=zero;switch0=one+e
        from1_to0=switch0<stay0
        next0=torch.minimum(stay0,switch0)+debt[:,i:i+1]
        switch1=zero+e;stay1=one
        # Previous one only on strict improvement: stable ties.
        from1_to1=stay1<switch1
        raw1=torch.minimum(switch1,stay1)+site[:,i:i+1]
        next1=torch.cat((debt.new_full((H,1),inf),raw1[:,:cap]),1)
        ptr.append((from1_to0,from1_to1))
        zero,one=next0,next1
    # Last edge connects to mandatory current token, not a ring.
    from1=one<zero+edge[:,-1:]
    final=torch.minimum(one,zero+edge[:,-1:])
    ks=torch.arange(cap+1,device=debt.device)[None,:]
    final=final.masked_fill(ks<minimum[:,None],inf)
    k=final.argmin(-1)
    bit=from1.gather(1,k[:,None]).squeeze(1)
    out=[]
    for i in range(N-1,-1,-1):
        out.append(bit)
        before=(k-bit.long()).clamp_min(0)
        if i:
            p0,p1=ptr[i-1]
            bit=torch.where(bit,p1.gather(1,before[:,None]).squeeze(1),
                            p0.gather(1,k[:,None]).squeeze(1))
        k=before
    return torch.stack(out[::-1],1)

def boundaries(mask):
    nxt=torch.cat((mask[:,1:],torch.ones_like(mask[:,:1])),1)
    return (mask!=nxt).sum(-1)

@torch.no_grad()
def path_candidate(debt,limit,coarse_scores,z,order,counts,cap,coupling,site_cost):
    """Compare graph action with the existing minimum-count ledger.
    Edge weights are inverse local signed coarse-coordinate and
    pulled-score squared differences (no periodic assumption).
    Graph parameters expressed in units of average old debt.
    Never admit a candidate that fails the unchanged scalar bound.
    """
    if not all(math.isfinite(v) and v>=0 for v in (coupling,site_cost)):
        raise ValueError("path policy")
    H,N=debt.shape
    if N==0 or cap==0:return order,counts,dict(eligible=0,chosen=0,changed=0,baseline_edges=0,chosen_edges=0,dp_cells=0)
    if z.ndim!=2 or len(z)!=N+1 or coarse_scores.shape!=(H,N+1):
        raise ValueError("path incidence")
    valid=(counts>=0)&torch.isfinite(debt).all(-1)&torch.isfinite(limit)&(limit>=0)
    base=torch.zeros_like(debt,dtype=torch.bool)
    base.scatter_(1,order,torch.arange(N,device=debt.device)[None,:]<counts[:,None])
    # Invalid rows remain invalid; safe values only for bounded candidate arithmetic.
    safe=torch.where(valid[:,None],debt,torch.zeros_like(debt))
    unit=safe.mean(-1,keepdim=True)
    dz=(z[1:].float()-z[:-1].float()).square().mean(-1)
    ds=(coarse_scores[:,1:].float()-coarse_scores[:,:-1].float()).square()
    edge=(unit*coupling)/(1+dz[None,:]+ds)
    site=(unit*site_cost).expand_as(safe)
    valid=valid&torch.isfinite(edge).all(-1)&torch.isfinite(site).all(-1)
    edge=torch.where(valid[:,None],edge,torch.zeros_like(edge))
    site=torch.where(valid[:,None],site,torch.zeros_like(site))
    cand=minimize_path(safe,site,edge,cap,counts.clamp(0,cap))
    # Sum unpaid contributions directly; no total-minus-paid cancellation.
    left=torch.where(cand,torch.zeros_like(debt),debt).sum(-1)
    ec=energy(safe,site,edge,cand);eb=energy(safe,site,edge,base)
    use=valid&(cand.sum(-1)<=cap)&(left<=limit)&torch.isfinite(ec)&(ec<eb)
    mask=torch.where(use[:,None],cand,base)
    new_counts=torch.where(valid,mask.sum(-1),counts)
    # Original invalid baseline remains -1; numerical path failure
    # keeps the original baseline rather than changing acceptance.
    idx=torch.argsort(mask.to(torch.int32),dim=-1,descending=True,stable=True)
    return idx,new_counts,dict(eligible=int(valid.sum()),chosen=int(use.sum()),
        changed=int((use&(mask!=base).any(-1)).sum()),
        baseline_edges=int(boundaries(base)[valid].sum()),
        chosen_edges=int(boundaries(mask)[valid].sum()),
        dp_cells=2*H*N*(cap+1))
