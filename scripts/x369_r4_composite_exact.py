"""Exact rational R4 composite feature and relative score laws.

Original feature owners: HistoryOrbitMoE, trialectic_wave_prior and
X369OriginalDirectedTriadC3PolynomialCandidate. No native rounding claim.
"""
from fractions import Fraction as Q
from scripts.x369_r4_interval_certificate import Interval,selection_certificate,selected_softmax

GEOMETRIES=("c2_c2_residual","c2_c3_residual","c2_c3_mixed_null_residual")
def blocks(x):
    x=tuple(map(Q,x))
    if not x or len(x)%3:raise ValueError("triad width")
    return tuple(x[i:i+3] for i in range(0,len(x),3))
def q(x):
    a,b,c=x
    return ((a-b)**2+(b-c)**2+(c-a)**2)/2
def rot(x,n):
    n=n%3;return x[n:]+x[:n]
def T(x,h):
    return tuple(sum(x[i]*h[(i+j)%3] for i in range(3)) for j in range(3))
def sq(x,y):
    return sum((a-b)**2 for a,b in zip(x,y))
def dot(x,y):
    if len(x)!=len(y):raise ValueError("dot width")
    return sum(a*b for a,b in zip(x,y))
def flat(xs):
    return tuple(v for x in xs for v in x)

def gate(x,base):
    if len(x)<2 or len(base)!=len(x) or any(type(v) is not bool for v in base):
        raise ValueError("mixed gate shape")
    qs=list(map(q,x));mean=sum(qs)/len(qs)
    return tuple(1 if b^(v>mean) else -1 for b,v in zip(base,qs))

def metric(x,h,orientation,geometry,base=()):
    x,h=blocks(x),blocks(h)
    if len(x)!=len(h) or len(x)!=len(orientation) or any(s not in (-1,1) for s in orientation):
        raise ValueError("matched blocks and +/- action")
    if geometry not in GEOMETRIES:raise ValueError("geometry")
    y=tuple(rot(a,s) for a,s in zip(x,orientation))
    abs_energy=sum(sq(tuple(map(abs,a)),tuple(map(abs,c))) for a,c in zip(x,y))
    c2=2*sum(q(tuple(map(abs,a))) for a in x)
    if abs_energy!=c2:raise AssertionError("absolute cycle law")
    if geometry==GEOMETRIES[0]:
        return dict(base=c2,residual=c2,total=2*c2)
    phase=(1,)*len(x) if geometry==GEOMETRIES[1] else gate(x,base)
    phase_y=(1,)*len(x) if geometry==GEOMETRIES[1] else gate(y,base)
    if phase!=phase_y:raise AssertionError("q gate invariance")
    direct=sum(sq(T(rot(a,p),b),T(rot(c,p),b))
               for a,c,b,p in zip(x,y,h,phase))
    expected=2*sum(q(a)*q(b) for a,b in zip(x,h))
    if direct!=expected:raise AssertionError("directed cycle law")
    # Unary wave invariants are ideal-real invariant under each rotation;
    # history abs block is fixed. These zero-displacement terms are omitted.
    return dict(base=c2,residual=expected,total=c2+expected)

def relative_scores(x,histories,w0,w1,bias,geometry,base=()):
    """Exact centered scores (subtract expert 0), omit COMMON unary terms.

    Retain DC contributions of directed history channels; no zero-DC
    assumption. Inputs are rational stored-value coordinates.
    """
    X=blocks(x);d=len(x);w0=tuple(map(Q,w0));w1=tuple(map(Q,w1))
    if len(w0)!=2*d or len(w1)!=2*d or len(histories)!=len(bias) or not histories:
        raise ValueError("score shape")
    if geometry not in GEOMETRIES:raise ValueError("geometry")
    phase=(1,)*len(X) if geometry!=GEOMETRIES[2] else gate(X,base)
    scores=[]
    for h,b in zip(histories,bias):
        H=blocks(h)
        if len(H)!=len(X):raise ValueError("history width")
        ha=flat(tuple(map(abs,a)) for a in H)
        feature=ha if geometry==GEOMETRIES[0] else flat(T(rot(a,p),c) for a,c,p in zip(X,H,phase))
        scores.append(Q(b)+dot(w0[d:],ha)+dot(w1[d:],feature))
    return tuple(s-scores[0] for s in scores)

def route_certificate(scores,order,errors):
    """Externally supplied absolute score-error intervals, not derived FP bounds.

    Reuse prior B2--B6 interval owner. Errors enclose actual score minus
    ideal score after removing one COMMON ideal unary offset.
    """
    if len(scores)!=len(errors) or not all(isinstance(x,Interval) for x in errors):
        raise ValueError("score interval shape")
    values=[Interval(Q(s)+e.lo,Q(s)+e.hi) for s,e in zip(scores,errors)]
    pair=lambda i,j:values[i]-values[j] if i!=j else Interval(Q(0),Q(0))
    membership,ordered=selection_certificate(order,len(scores),pair)
    return dict(membership=membership,ordered=ordered,
        selected_softmax=selected_softmax(order,pair) if ordered else None)

def separating_example():
    x=(1,0,0,1,0,0);h=((1,0,0,0,0,0),(0,1,0,0,0,0))
    w0=(0,)*12;w1=(0,)*6+(1,0,0,0,0,0)
    a=(1,1);b=(-1,1);g=GEOMETRIES[1]
    y=flat(rot(t,s) for t,s in zip(blocks(x),a))
    z=flat(rot(t,s) for t,s in zip(blocks(x),b))
    return dict(coherent_metric=[metric(x,v,a,g) for v in h],
                mixed_metric=[metric(x,v,b,g) for v in h],
                coherent_scores=relative_scores(y,h,w0,w1,(0,0),g),
                mixed_scores=relative_scores(z,h,w0,w1,(0,0),g))
