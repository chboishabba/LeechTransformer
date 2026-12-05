"""Conditional exact guard enclosure for original R4 source geometry.

All intervals represent real values. Native evaluation-error enclosures
are supplied by an independent owner, never inferred from a tolerance.
Reuse existing rational interval, fused score and selection constructors.
"""
from fractions import Fraction as Q
from scripts.x369_r4_interval_certificate import (
    Interval,point,total,dot,fused_activation,selection_certificate,selected_softmax)

def square(x):
    lo=min(x.lo*x.lo,x.hi*x.hi) if x.lo*x.hi>0 else Q(0)
    return Interval(lo,max(x.lo*x.lo,x.hi*x.hi))

def absolute(x):
    return Interval(min(abs(x.lo),abs(x.hi)) if x.lo*x.hi>0 else Q(0),
                    max(abs(x.lo),abs(x.hi)))

def triads(x):
    if not x or len(x)%3:raise ValueError("complete triads required")
    return [tuple(x[i:i+3]) for i in range(0,len(x),3)]

def q_intervals(x):
    return [point(Q(1,2))*(square(a-b)+square(b-c)+square(c-a))
            for a,b,c in triads(x)]

def gate_from_q(qs,base,comparison_errors):
    """Enclose n*q_j - sum(q), cancel its own repeated term.

    comparison_errors enclose the *scaled* native comparison defect
    n*(native q_j - native mean) minus the exact expression. Equality
    belongs to the non-flip branch (strict > in the source).
    """
    n=len(qs)
    if n<2 or len(base)!=n or len(comparison_errors)!=n or any(type(x) is not bool for x in base):
        raise ValueError("gate shape")
    guards=[point(n-1)*v-total(qs[k] for k in range(n) if k!=j)+comparison_errors[j]
            for j,v in enumerate(qs)]
    flips=[True if v.lo>0 else False if v.hi<=0 else None for v in guards]
    orientations=[None if f is None else (1 if b^f else -1) for b,f in zip(base,flips)]
    return orientations,guards

def orientation(x,h,w,error):
    """Strict odd sign or exact zero with certified first-nonzero fallback.

    error encloses native odd linear evaluation minus exact 2*w dot z.
    Coordinate intervals must enclose actual input coordinates.
    """
    z=list(x)+list(h)
    s=point(2)*dot(w,z)+error
    if s.lo>0:return 1,s
    if s.hi<0:return -1,s
    if s.lo!=0 or s.hi!=0:return None,s
    for a in z:
        if a.lo>0:return 1,s
        if a.hi<0:return -1,s
        if a.lo!=0 or a.hi!=0:return None,s
    return 0,s

def cap_branch(h,cap,norm_squared_error=Interval(0,0)):
    """Conditional branch certificate in squared-norm coordinates.

    Error must enclose native computed norm squared minus exact squared
    norm (not a norm error or arbitrary epsilon). This classifies the
    ideal comparison using the source binary64 denominator floor, not
    the native rounded division, cast or multiplication.
    """
    cap=Q(cap)
    if cap<=0:raise ValueError("positive cap")
    n=total(square(v) for v in h)+norm_squared_error
    floor=Q(float(1e-30))**2
    # Original norm denominator is clamped before the cap comparison.
    n=Interval(max(n.lo,floor),max(n.hi,floor))
    guard=n-point(cap*cap)
    return ("clipped" if guard.lo>0 else "unchanged" if guard.hi<=0 else None),guard

def route(x,histories,w0,w1,bias,geometry,base,gate_errors,score_errors,order):
    """Real score enclosures and exact pairwise softmax intervals.

    score_errors are absolute score errors relative to the ideal score
    after removing one common ideal activation-only offset. Include
    all native unary/linear additions and gate arithmetic as appropriate.
    Returned softmax encloses real exp of enclosed logits, NOT the
    native softmax kernel absent its own error certificate.
    """
    d=len(x);n=len(histories)
    if not d or d%3 or n<1 or len(w0)!=2*d or len(w1)!=2*d or len(bias)!=n or len(score_errors)!=n:
        raise ValueError("route shape")
    if any(len(h)!=d for h in histories):raise ValueError("history width")
    if geometry=="c2_c2_residual":
        phases=[];guards=[];z=None
    elif geometry=="c2_c3_residual":
        phases=[1]*(d//3);guards=[]
    elif geometry=="c2_c3_mixed_null_residual":
        phases,guards=gate_from_q(q_intervals(x),base,gate_errors)
        if any(p is None for p in phases):
            return dict(status="unresolved_gate",phases=phases,gate_guards=guards)
    else:raise ValueError("R4 geometry")
    if phases:
        turned=[v for a,p in zip(triads(x),phases) for v in a[p%3:]+a[:p%3]]
        z=fused_activation(turned,w1[d:])
    def pair(i,j):
        if i==j:return point(0)
        ah=[absolute(a)-absolute(b) for a,b in zip(histories[i],histories[j])]
        rel=dot(w0[d:],ah)
        if z is None:rel=rel+dot(w1[d:],ah)
        else:rel=rel+dot(z,[a-b for a,b in zip(histories[i],histories[j])])
        return bias[i]-bias[j]+rel+score_errors[i]-score_errors[j]
    membership,ordered=selection_certificate(order,n,pair)
    return dict(status="strict_order" if ordered else "strict_membership" if membership else "unresolved_route",
        phases=phases,gate_guards=guards,pairwise=[[pair(i,j) for j in range(n)] for i in range(n)],
        membership=membership,ordered=ordered,
        real_softmax=selected_softmax(order,pair) if ordered else None,
        native_softmax_certified=False)
