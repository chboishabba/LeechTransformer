"""Exact source-bound coherent C3 router on already ternary states.

Reuse dashiCORE native_fourier/src/packed.rs SignedWord and the
DASHI X369TernarySupportOrientationConsumerExact phase/support square.
Original Leech-LILA: Anatolii Kornienko. This is an opt-in CPU oracle and
GPU coefficient ABI, NOT a quantizer or replacement for learned GELU.
"""
from fractions import Fraction as F
from dataclasses import dataclass


def trits(xs):
    xs = tuple(xs)
    if not xs or any(type(v) is not int or v not in (-1, 0, 1) for v in xs):
        raise ValueError("nonempty canonical balanced trit vector required")
    return xs


def pack(xs):
    xs = trits(xs)
    return tuple((sum((v != 0) << i for i, v in enumerate(xs[j:j+32])),
                  sum((v == 1) << i for i, v in enumerate(xs[j:j+32])))
                 for j in range(0, len(xs), 32))


def planes(rows, extra=()):
    # Exact finite source dyadics, including subnormal operands.
    rows = tuple(tuple(F(v) for v in row) for row in rows)
    if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("rectangular nonempty coefficient bank")
    values = tuple(v for r in rows for v in r) + tuple(F(v) for v in extra)
    if any(v.denominator & (v.denominator-1) for v in values):
        raise ValueError("source coefficients must be dyadic")
    scale = max(v.denominator for v in values)
    ints = [[int(v*scale) for v in r] for r in rows]
    bits = max(1, max(abs(int(v*scale)).bit_length() for v in values))
    return scale, tuple(tuple(pack([((v > 0)-(v < 0)) if (abs(v)>>b)&1 else 0
                                  for v in r]) for b in range(bits)) for r in ints)


def reduce(h, ps, even=False):
    if any(len(row) != len(h) for row in ps):
        raise ValueError("packed word count mismatch")
    return sum((1<<b)*sum(
        (2*(s&q).bit_count()-(s&t).bit_count()) if even else
        ((s&t).bit_count()-2*((p^q)&s&t).bit_count())
        for (s,p),(t,q) in zip(h,word)) for b,word in enumerate(ps))


def pull(x,w):
    # directed_trialectic_invariants(rotate3(x), h), same source ordering.
    if len(x) != len(w) or len(x)%3:
        raise ValueError("whole source triads")
    out=[]
    for j in range(0,len(x),3):
        a,b,c=x[j:j+3]; u,v,z=w[j:j+3]
        out.extend((u*b+v*a+z*c,u*c+v*b+z*a,u*a+v*c+z*b))
    return out


def _bank(tensor):
    return tuple(F(float(v)) for v in tensor.detach().cpu().reshape(-1).tolist())


@dataclass(frozen=True)
class Route:
    x: tuple
    scale: int
    rows: tuple
    bias: tuple
    orient_x: F
    k: int

    def coefficient_words(self):
        # std430 uvec2 order: channel, bit, word. Same donor support/positive ABI.
        return tuple(pair for channel in self.rows for bit in channel for pair in bit)

    def device_packet(self, histories):
        """Literal shared ABI for the two integer shader stages.

        One input revision, all expert histories. No host float reduction.
        Source offset digits use the same denominator/bit count as weights.
        The checked native receiver must validate the packet before dispatch.
        """
        histories=tuple(trits(h) for h in histories)
        d=len(self.x); e=len(self.bias); bits=len(self.rows[0])
        if (len(histories)!=e or any(len(h)!=d for h in histories)
            or not 1<=self.k<=e<=16 or d>1<<20 or not 1<=bits<=512):
            raise ValueError("unsupported packed route dispatch")
        def digit(v,b):
            v=F(v)*self.scale
            if v.denominator!=1 or abs(v.numerator).bit_length()>bits:
                raise ValueError("source offset outside declared bank")
            n=v.numerator
            return ((n>0)-(n<0)) if (abs(n)>>b)&1 else 0
        return dict(width=d, words=(d+31)//32, bits=bits, experts=e,
                    top_k=self.k, x=pack(self.x),
                    history=tuple(p for h in histories for p in pack(h)),
                    coefficient=self.coefficient_words(),
                    offsets=tuple((digit(bias,b),digit(self.orient_x,b))
                                  for bias in self.bias for b in range(bits)))

    def decisions(self, histories):
        histories=tuple(trits(h) for h in histories)
        if len(histories)!=len(self.bias) or any(len(h)!=len(self.x) for h in histories):
            raise ValueError("source expert history shape")
        scores=[]; signs=[]
        for h,bias in zip(histories,self.bias):
            H=pack(h)
            scores.append(bias+F(reduce(H,self.rows[0],True)+reduce(H,self.rows[1]),self.scale))
            z=self.orient_x+F(reduce(H,self.rows[2]),self.scale)
            fallback=next((v for v in self.x+h if v),0)
            signs.append((1 if z>0 else -1) if z else fallback)
        ids=sorted(range(len(scores)),key=lambda e:scores[e],reverse=True)
        if any(scores[ids[i]]==scores[ids[i+1]] for i in range(min(self.k,len(ids)-1))):
            raise ValueError("unresolved source top-k tie")
        ids=tuple(ids[:self.k])
        return ids,tuple(signs[i] for i in ids),tuple(scores)


def _source_bank(model,d):
    if (model.route_geometry!="c2_c3_residual" or model.hyperfabric_residual is not None
        or getattr(model,"route_probe_action",None) is not None
        or d!=model.d_model or d%3):
        raise ValueError("unsupported original source configuration")
    alpha=_bank(model.router.weight)[d:]
    w=_bank(model.c3_residual_weight)[d:]
    orient=_bank(model.orientation.weight)
    bias=_bank(model.expert_bias)
    if len(alpha)!=d or len(w)!=d or len(orient)!=2*d or len(bias)!=model.num_experts:
        raise ValueError("source coefficient shape mismatch")
    return alpha,w,orient,bias


def compile_source(model,x):
    """Read the actual model's registered parameters; refuse other routes.
    Scores omit only expert-common terms. This preserves ideal-real score
    differences, NOT source FP32 rounding or softmax bytes. Recompile after
    every source parameter or activation revision; no persistent cache.
    """
    x=trits(x); d=len(x)
    alpha,w,orient,bias=_source_bank(model,d)
    orient_x=sum((v*t for v,t in zip(orient[:d],x)),F(0))
    scale,rows=planes((alpha,pull(x,w),orient[d:]),bias+(orient_x,))
    return Route(x,scale,rows,bias,orient_x,model.top_k)

def carry_sign(terms):
    """N = remainder + 2**bits * carry.  No wide integer required."""
    carry=0; nonzero=False
    for term in terms:
        carry,r=divmod(carry+term,2)
        nonzero=nonzero or bool(r)
    return -1 if carry<0 else int(carry>0 or nonzero)


def packet_partials(packet):
    """Reference to x369_ternary_route_bits.comp, without shifts/carry."""
    n=packet["words"]; bits=packet["bits"]; e=packet["experts"]
    c=packet["coefficient"]; h=packet["history"]
    out=[]
    for j in range(e):
        H=h[j*n:(j+1)*n]
        for b in range(bits):
            row=lambda k:c[(k*bits+b)*n:(k*bits+b+1)*n]
            out.append((reduce(H,(row(0),),True)+reduce(H,(row(1),)),
                        reduce(H,(row(2),))))
    return tuple(out)


def packet_decisions(packet,partials):
    """Reference to x369_ternary_route_select.comp; compare exact signs."""
    from functools import cmp_to_key
    e=packet["experts"]; k=packet["top_k"]; bits=packet["bits"]
    n=packet["words"]; off=packet["offsets"]
    if len(partials)!=e*bits:
        raise ValueError("partial buffer length")
    def value(j,b,c):
        i=j*bits+b
        return partials[i][c]+off[i][c]
    def compare(a,b):
        return carry_sign(value(a,i,0)-value(b,i,0) for i in range(bits))
    ids=sorted(range(e),key=cmp_to_key(lambda a,b:-compare(a,b)))
    if any(compare(ids[i],ids[i+1])==0 for i in range(min(k,e-1))):
        raise ValueError("unresolved source top-k tie")
    def fallback(j):
        for s,p in packet["x"]+packet["history"][j*n:(j+1)*n]:
            if s:
                low=s&-s
                return 1 if p&low else -1
        return 0
    return tuple(ids[:k]),tuple(carry_sign(value(j,i,1) for i in range(bits)) or fallback(j)
                                for j in ids[:k])


# Static coefficient receiver. The interleaved source word layout is
# retained for exact first-nonzero fallback and other existing consumers.
_MASK32=(1<<32)-1
_MOD3=(0x49249249,0x92492492,0x24924924)


def rotate_words(field,width,inverse=False):
    """Original rotate3 (a,b,c)->(b,c,a), or its inverse.
    Two cross-word shifts and phase masks, no per-coordinate unpacking.
    """
    n=(width+31)//32
    if width<3 or width%3 or len(field)!=n:
        raise ValueError("original whole triads")
    out=[]
    for i,c in enumerate(field):
        prev=field[i-1] if i else (0,0)
        nxt=field[i+1] if i+1<n else (0,0)
        valid=(1<<min(32,width-32*i))-1
        mask=_MOD3[((0 if inverse else 2)-32*i)%3]
        if inverse:
            r=lambda k:(((c[k]<<1)|(prev[k]>>31))&~mask |
                        ((c[k]>>2)|(nxt[k]<<30))&mask)&valid
        else:
            r=lambda k:(((c[k]>>1)|(nxt[k]<<31))&~mask |
                        ((c[k]<<2)|(prev[k]>>30))&mask)&valid
        out.append((r(0),r(1)))
    return tuple(out)


def product_words(a,b):
    if len(a)!=len(b):
        raise ValueError("product word shape")
    return tuple((s&t,s&t&~(p^q)) for (s,p),(t,q) in zip(a,b))


@dataclass(frozen=True)
class StaticRoute:
    width: int
    bits: int
    scale: int
    coefficient: tuple
    bias: tuple
    offsets: tuple
    k: int
    revision: str

    def device_packet(self,x,histories,revision):
        if revision!=self.revision:
            raise ValueError("stale static coefficient bank")
        x=trits(x); histories=tuple(trits(h) for h in histories)
        if len(x)!=self.width or len(histories)!=len(self.bias) or any(len(h)!=self.width for h in histories):
            raise ValueError("static route source shape")
        return dict(width=self.width,words=(self.width+31)//32,
                    bits=self.bits,experts=len(histories),top_k=self.k,
                    x=pack(x),history=tuple(p for h in histories for p in pack(h)),
                    coefficient=self.coefficient,offsets=self.offsets,
                    revision=self.revision)


def static_bank(alpha,w,orient,bias,k,revision):
    """Freeze the original source coefficient bank; no token-dependent pull.
    The resident source owner must supply/check its actual revision identity.
    This function does not authenticate a digest or read mutable state later.
    """
    d=len(alpha); e=len(bias)
    if (d<3 or d%3 or d>1<<20 or len(w)!=d or len(orient)!=2*d
        or not 1<=k<=e<=16 or not isinstance(revision,str) or not revision):
        raise ValueError("static route carrier")
    alpha,w,orient,bias=tuple(alpha),tuple(w),tuple(orient),tuple(F(v) for v in bias)
    directed=tuple(tuple(w[j+t] for j in range(0,d,3) for _ in range(3)) for t in range(3))
    scale,rows=planes((alpha,*directed,orient[:d],orient[d:]),bias)
    bits=len(rows[0])
    if bits>512:
        raise ValueError("unsupported static coefficient bit count")
    def digit(v,b):
        n=int(v*scale)
        return ((n>0)-(n<0)) if (abs(n)>>b)&1 else 0
    offsets=tuple((digit(v,b),0) for v in bias for b in range(bits))
    coefficient=tuple(p for row in rows for bit in row for p in bit)
    return StaticRoute(d,bits,scale,coefficient,bias,offsets,k,revision)


def compile_static_source(model,revision):
    alpha,w,orient,bias=_source_bank(model,model.d_model)
    return static_bank(alpha,w,orient,bias,model.top_k,revision)


def static_packet_partials(packet):
    """Reference to x369_ternary_route_static.comp (same second stage ABI)."""
    n=packet["words"]; bits=packet["bits"]; e=packet["experts"]; d=packet["width"]
    X=packet["x"]; Q=rotate_words(X,d)
    c=packet["coefficient"]; h=packet["history"]
    out=[]
    for j in range(e):
        H=h[j*n:(j+1)*n]
        products=tuple(product_words(Q,v) for v in (H,rotate_words(H,d),rotate_words(H,d,True)))
        for b in range(bits):
            row=lambda k:c[(k*bits+b)*n:(k*bits+b+1)*n]
            score=reduce(H,(row(0),),True)+sum(reduce(v,(row(k+1),)) for k,v in enumerate(products))
            orient=reduce(X,(row(4),))+reduce(H,(row(5),))
            out.append((score,orient))
    return tuple(out)


def capture_source_port(model,e,x,h):
    """Admission of original local_transport values, not a quantizer.

    Single unweighted selected port only. The zero orientation has no
    recoverable canonical label. No future/path or IEEE byte equivalence
    is claimed. Refuse a nontrit instead of rounding it into the table.
    """
    import torch
    x,h=trits(x),trits(h)
    _source_bank(model,len(x))
    if (model.training or model.history_cap is not None or
        len(h)!=len(x) or type(e) is not int or not 0<=e<model.num_experts or
        "local_transport" in model.__dict__):
        raise ValueError("unsupported source port admission")
    w=model.orientation.weight
    X=torch.tensor([x],dtype=w.dtype,device=w.device)
    H=torch.tensor([h],dtype=w.dtype,device=w.device)
    with torch.no_grad():
        y,new_h,sign=model.local_transport(e,X,H,train_sign=False)
    def admitted(name,values):
        result=[]
        for j,v in enumerate(values.detach().cpu().reshape(-1).tolist()):
            if v not in (-1,0,1):
                raise ValueError(f"nontrit source {name} at {j}: {v!r}")
            result.append(int(v))
        return tuple(result)
    y=admitted("output",y); new_h=admitted("history",new_h)
    (sigma,)=admitted("orientation",sign)
    if len(y)!=len(x) or len(new_h)!=len(h):
        raise ValueError("source port shape")
    return dict(orientation=sigma,output=y,history=new_h,
                canonical=None if sigma==0 else
                (tuple(sigma*v for v in x),tuple(sigma*v for v in h),
                 tuple(sigma*v for v in y),tuple(sigma*v for v in new_h)))
