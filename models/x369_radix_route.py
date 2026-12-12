"""Exact coherent-C3 source scores on finite balanced-radix paths.
Reuse the source static coefficient ABI. Integer numerator paths with a
positive common denominator; never infer a fitted encoding or FP replay.
Original Leech-LILA: Anatolii Kornienko; DASHI path/codec extension.
"""
from fractions import Fraction as F
from .x369_ternary_source_route import pack, reduce, rotate_words, product_words


def radix_path(values):
    """Little-endian balanced ternary digits, each a packed trit field."""
    v = tuple(values)
    if not v or any(type(t) is not int for t in v):
        raise ValueError('integer source numerator required')
    out = []
    while not out or any(v):
        d = tuple((t+1)%3-1 for t in v)
        out.append(pack(d))
        v = tuple((t-u)//3 for t,u in zip(v,d))
    return tuple(out)


def leading_masks(path):
    """Sign of the represented integer, not sign of its low digit."""
    seen = [0]*len(path[0]); pos = seen.copy()
    for digit in reversed(path):
        for j,(s,p) in enumerate(digit):
            pos[j] |= p & ~seen[j]
            seen[j] |= s
    return tuple(zip(seen,pos))


def magnitude_path(path):
    lead = leading_masks(path)
    return tuple(tuple((s,p^(s & (ls^lp))) for (s,p),(ls,lp) in zip(d,lead))
                 for d in path)


def fallback(x,h):
    for s,p in leading_masks(x)+leading_masks(h):
        if s:
            return 1 if p & (s & -s) else -1
    return 0


def path_decisions(bank,x,history,xden=1,hden=1):
    """Exact ideal-real relative logits for existing StaticRoute.
    Decode neither paths nor dyadic coefficients for the contractions.
    Use positive denominators for source values, and refuse selected ties.
    The full learned mixture and recurrent next-state remain separate.
    """
    if any(type(d) is not int or d<=0 for d in (xden,hden)):
        raise ValueError('positive integer path denominator required')
    x=tuple(x); history=tuple(tuple(h) for h in history)
    if len(x)!=bank.width or len(history)!=len(bank.bias) or any(len(h)!=len(x) for h in history):
        raise ValueError('source path shape')
    X=radix_path(x); H=tuple(radix_path(h) for h in history)
    n=(bank.width+31)//32; B=bank.bits; C=bank.coefficient
    def row(k):
        return tuple(C[(k*B+b)*n:(k*B+b+1)*n] for b in range(B))
    rows=tuple(row(k) for k in range(6))
    def linear(path,k):
        return sum(3**i*reduce(d,rows[k]) for i,d in enumerate(path))
    Q=tuple(rotate_words(d,bank.width) for d in X)
    ox=F(linear(X,4),bank.scale*xden)
    scores=[]; signs=[]
    for e,h in enumerate(H):
        rotated=tuple((d,rotate_words(d,bank.width),rotate_words(d,bank.width,True)) for d in h)
        directed=sum(3**(i+j)*sum(reduce(product_words(q,v),rows[k+1])
                    for k,v in enumerate(hs)) for i,q in enumerate(Q) for j,hs in enumerate(rotated))
        scores.append(bank.bias[e]+F(linear(magnitude_path(h),0),bank.scale*hden)
                      +F(directed,bank.scale*xden*hden))
        z=ox+F(linear(h,5),bank.scale*hden)
        signs.append((1 if z>0 else -1) if z else fallback(X,h))
    ids=sorted(range(len(scores)),key=lambda e:scores[e],reverse=True)
    if any(scores[ids[i]]==scores[ids[i+1]] for i in range(min(bank.k,len(ids)-1))):
        raise ValueError('unresolved source top-k tie')
    ids=tuple(ids[:bank.k])
    return ids,tuple(signs[e] for e in ids),tuple(scores)


def fixture_bucket_planes(loads):
    """Original reset R4 Nat-cell observer on loads 0,1,2,3 only.
    A compact two-selector lowering, not fitted source or mixture values.
    The existing source proof certifies floor(10*y) = (0,2,9,0).
    """
    loads=tuple(loads)
    if not loads or any(type(t) is not int or not 0<=t<=3 for t in loads):
        raise ValueError('outside original four-load fixture')
    path=radix_path(loads)
    low=path[0]; high=path[1] if len(path)>1 else ((0,0),)*len(low)
    result=[[],[],[]]
    for (ls,lp),(hs,hp) in zip(low,high):
        a=lp & ~hs       # load 1: (+1,0)
        b=(ls^lp) & hp   # load 2: (-1,+1)
        result[0].append((a,0))  # 2 = -1 + 3
        result[1].append((a,a))
        result[2].append((b,b))  # 9 = 0 + 0 + 9
    return tuple(map(tuple,result))
