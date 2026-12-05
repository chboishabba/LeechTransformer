"""Bounded ceilings for geometric key transfer and linear compression.

Prior art: Cheng/Liu/Yau/Ré, Plato's Key (2026), frozen intervention;
Eckart–Young (1936), Mirsky (1960), reduced-rank approximation.
Original Leech-LILA: Anatolii Kornienko. DASHI consumer-relative extension.
No finite-bank oracle is an unrestricted nonlinear neural ceiling.
"""
import math
import torch


def finite_key_ceiling(success, fibres=None):
    """Boolean [demand,key] table of actual consumer outcomes.

    All columns must be available to every demand in the stated bank.
    Optional fibres require one common key choice within each fibre.
    Returns exact maxima over this finite hypothesis class, with witnesses.
    The per-demand oracle relaxes any shared geometric map constraint.
    """
    if success.ndim!=2 or success.dtype!=torch.bool or min(success.shape)<1:
        raise ValueError("nonempty boolean demand/key table")
    n,k=success.shape
    if fibres is None:fibres=list(range(n))
    if len(fibres)!=n:raise ValueError("one fibre per demand")
    groups={}
    for i,f in enumerate(fibres):groups.setdefault(f,[]).append(i)
    hits=0;choice=[]
    for rows in groups.values():
        count=success[rows].sum(0)
        best=int(count.argmax())
        hits+=int(count[best])
        choice.append(dict(rows=rows,key=best,correct=int(count[best])))
    return dict(demands=n,keys=k,independent_oracle=int(success.any(1).sum()),
                fibre_oracle=hits,choices=choice,
                scope="exact optimum over declared finite bank and fibre constraints")


def linear_rank_frontier(matrix, ranks):
    """Eckart–Young–Mirsky optimal Frobenius error for rank-r matrices.

    Input must be the actual declared linear operator or observed output
    matrix; singular energy is not factual accuracy or universal capacity.
    """
    if matrix.ndim!=2 or min(matrix.shape)<1 or not matrix.is_floating_point() or not bool(torch.isfinite(matrix).all()):
        raise ValueError("finite real matrix")
    s=torch.linalg.svdvals(matrix)
    e=s.square()
    if not bool(torch.isfinite(e).all()):raise ValueError("spectral overflow")
    total=e.sum()
    out=[]
    for r in ranks:
        if type(r)is not int or not 0<=r<=min(matrix.shape):
            raise ValueError("rank budget")
        tail=e[r:].sum()
        out.append(dict(rank=r,minimum_squared_error=float(tail),
                        retained_energy=float(1-tail/total) if bool(total>0) else 1.,
                        next_singular_value=float(s[r]) if r<len(s) else 0.))
    return out


@torch.no_grad()
def fit_reduced_rank_map(x,y,rank,*,rtol=None):
    """Best rank-r linear prediction of centered train Y from centered X.

    Solve min ||X B - Y||_F over rank(B)<=r. SVD of X identifies reachable
    column space; Eckart–Young on U_x^T Y solves the remaining cut.
    Numerical rank tolerance scopes the claim. Never fit heldout rows.
    Returns factorized B and affine means; no dense teacher-width square.
    """
    if (x.ndim!=2 or y.ndim!=2 or x.shape[0]!=y.shape[0] or x.shape[0]<2
        or min(x.shape[1],y.shape[1])<1 or x.device!=y.device or x.dtype!=y.dtype
        or not x.is_floating_point() or not bool(torch.isfinite(x).all() and torch.isfinite(y).all())):
        raise ValueError("paired finite train matrices")
    if type(rank)is not int or not 1<=rank<=min(x.shape[1],y.shape[1]):
        raise ValueError("rank")
    mx,my=x.mean(0),y.mean(0)
    a,b=x-mx,y-my
    u,s,vh=torch.linalg.svd(a,full_matrices=False)
    tol=max(a.shape)*torch.finfo(a.dtype).eps if rtol is None else rtol
    if not math.isfinite(tol) or tol<0:raise ValueError("rank tolerance")
    k=int((s>s[0]*tol).sum())
    if k==0:raise ValueError("no observed source variation")
    u,s,vh=u[:,:k],s[:k],vh[:k]
    z=u.T@b
    p,t,qh=torch.linalg.svd(z,full_matrices=False)
    r=min(rank,len(t))
    left=(vh.T/s)@p[:,:r]
    right=t[:r,None]*qh[:r]
    irreducible=(b-u@z).square().sum()
    discarded=t[r:].square().sum()
    return dict(source_mean=mx,target_mean=my,left=left,right=right,
                observed_source_rank=k,retained_rank=r,
                unreachable_squared_error=irreducible,rank_tail_squared_error=discarded,
                train_minimum_squared_error=irreducible+discarded)


def predict_reduced_rank(packet,x):
    return ((x-packet["source_mean"])@packet["left"])@packet["right"]+packet["target_mean"]


def affine_margin_certificate(logits,reference,epsilon):
    """Sufficient argmax agreement from actual per-logit uniform error.

    epsilon must bound every output logit discrepancy, independently
    obtained. Not a bound on arbitrary nonlinear decoder from key norm.
    Strict margins avoid claiming tie preservation.
    """
    if (logits.ndim!=2 or logits.shape[1]<2 or reference.shape!=(len(logits),)
        or reference.dtype!=torch.long or epsilon.shape!=(len(logits),)
        or not bool(torch.isfinite(logits).all() and torch.isfinite(epsilon).all() and (epsilon>=0).all())
        or not bool(((reference>=0)&(reference<logits.shape[1])).all())):
        raise ValueError("finite logits and rowwise error bounds")
    chosen=logits.gather(1,reference[:,None]).squeeze(1)
    other=logits.scatter(1,reference[:,None],-torch.inf).amax(1)
    return chosen-other>2*epsilon
