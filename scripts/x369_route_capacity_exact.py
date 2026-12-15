"""Shared-head route capacity: structural quotients and finite design basis.

Reuse actual source feature order. Exact rank is of the stored feature
matrix AFTER expert-relative subtraction in rational arithmetic. It is
not neural Jacobian rank, nominal count, or universal FP equivalence.
"""
from fractions import Fraction as Q

GEOMETRIES=("c2_invariant","c2c3_wave","punctured9_wave",
            "punctured9_wave_matched","e8_root_invariant")

def structural_columns(width,geometry):
    if type(width) is not int or width<=0 or geometry not in GEOMETRIES:
        raise ValueError("source geometry width")
    d=width
    if geometry in GEOMETRIES[:2]:
        if geometry=="c2c3_wave" and d%3:raise ValueError("triads")
        return 2*d,tuple(range(d,2*d))
    if geometry in GEOMETRIES[2:4]:
        if d%24:raise ValueError("24D alignment")
        compact=3*d//2
        keep=[i for i in range(compact) if i%3!=0]
        if geometry=="punctured9_wave_matched":
            # The source tail is sign(t)*log1p(abs(t)) on first d/2
            # compact entries, NOT padded zero or new independent axes.
            keep.extend(compact+i for i in range(d//2) if i%3!=0)
            return 2*d,tuple(keep)
        return compact,tuple(keep)
    if d%8:raise ValueError("E8 blocks")
    # (x2,h2,cross,xroot,hroot,sumroot,xmoment,hmoment).
    return d,tuple(i for i in range(d) if i%8 in (1,2,4,5,7))

def design(samples,width,geometry):
    """samples: [site][expert][feature], exact finite stored values."""
    n,active=structural_columns(width,geometry)
    rows=[]
    for experts in samples:
        if len(experts)<2 or any(len(v)!=n for v in experts):raise ValueError("feature shape")
        raw=[list(map(Q,v)) for v in experts]
        for e in raw[1:]:
            row=[a-b for a,b in zip(e,raw[0])]
            if any(v for i,v in enumerate(row) if i not in active):
                raise ValueError("source unary equality not admitted")
            rows.append(tuple(row[i] for i in active))
    if not rows:raise ValueError("empty design")
    return rows,active

def basis(rows):
    """Exact RREF; bounded pilot matrices, not an unbounded corpus solver."""
    if not rows or not rows[0] or any(len(r)!=len(rows[0]) for r in rows):
        raise ValueError("rectangular nonempty design")
    if len(rows)*len(rows[0])>32768:raise ValueError("bounded exact pilot design")
    a=[list(map(Q,r)) for r in rows];m=len(a);n=len(a[0]);piv=[]
    for j in range(n):
        i=next((k for k in range(len(piv),m) if a[k][j]),None)
        if i is None:continue
        k=len(piv);a[k],a[i]=a[i],a[k]
        v=a[k][j];a[k]=[x/v for x in a[k]]
        for i in range(m):
            if i!=k and a[i][j]:
                v=a[i][j];a[i]=[x-v*y for x,y in zip(a[i],a[k])]
        piv.append(j)
        if len(piv)==m:break
    coeff=a[:len(piv)]
    # B is the ORIGINAL design restricted to pivot columns. RREF gives
    # D=B*C. Check every entry rather than assume the elimination owner.
    for r in rows:
        for j in range(n):
            if sum(Q(r[p])*coeff[i][j] for i,p in enumerate(piv))!=Q(r[j]):
                raise AssertionError("column reconstruction")
    return dict(rank=len(piv),pivots=tuple(piv),coeff=coeff,width=n)

def transport(weights,certificate):
    """D*w = B*(C*w) on the admitted design; weights are active columns."""
    c=certificate["coeff"]
    if len(weights)!=certificate["width"]:raise ValueError("weight width")
    return tuple(sum(Q(w)*v for w,v in zip(weights,row)) for row in c)

def matched_designs(designs):
    """Equal independent trainable columns on declared design only.
    A lower common rank intentionally restricts higher-rank arms.
    It does NOT preserve every old head in those restricted arms.
    """
    if len(designs)<2:raise ValueError("multiple arms")
    results={k:basis(rows) for k,rows in designs.items()}
    r=min(x["rank"] for x in results.values())
    if not r:raise ValueError("zero common design rank")
    return dict(rank=r,arms={k:dict(full_design_rank=v["rank"],
        selected_columns=v["pivots"][:r],all_old_heads_representable=v["rank"]==r)
        for k,v in results.items()},unseen_rank_certified=False)

def source_features(x,h,geometry):
    """Original feature functions only; no model training or hook mutation."""
    import torch
    from models.trialectic_wave_prior import trialectic_router_invariants,directed_trialectic_invariants
    from models.punctured_nine_wave_prior import pair_wave_router_features,punctured_blocks_to_wave_blocks
    from models.e8_root_prior import e8_router_invariants
    if x.ndim!=2 or h.ndim!=3 or h.shape[0]!=len(x) or h.shape[-1]!=x.shape[-1]:
        raise ValueError("source x/history shape")
    d=x.shape[-1];n,_=structural_columns(d,geometry)
    a=x[:,None,:].expand_as(h)
    if geometry==GEOMETRIES[0]:out=torch.cat((a.abs(),h.abs()),-1)
    elif geometry==GEOMETRIES[1]:
        out=torch.cat((trialectic_router_invariants(a),directed_trialectic_invariants(a,h)),-1)
    elif geometry==GEOMETRIES[4]:out=e8_router_invariants(a,h)
    else:
        out=pair_wave_router_features(punctured_blocks_to_wave_blocks(a),
                                     punctured_blocks_to_wave_blocks(h),compact=True)
        if geometry==GEOMETRIES[3]:
            tail=out[...,:d//2]
            out=torch.cat((out,tail.sign()*torch.log1p(tail.abs())),-1)
    if out.shape[-1]!=n or not bool(torch.isfinite(out).all()):raise ValueError("feature contract")
    return out

def audit(x,h,geometries=GEOMETRIES):
    """Small predeclared probe: exact rational rank of actual stored features.

    Use training-only states for basis selection. Unary native differences
    refuse instead of being silently removed. No claim of source authority
    from these input tensors alone.
    """
    designs={};columns={}
    for g in geometries:
        rows,active=design(source_features(x,h,g).detach().cpu().tolist(),x.shape[-1],g)
        designs[g]=rows;columns[g]=active
    out=matched_designs(designs)
    for g,v in out["arms"].items():
        v["selected_source_columns"]=[columns[g][i] for i in v["selected_columns"]]
        v["structural_active_upper_bound"]=len(columns[g])
    return out
