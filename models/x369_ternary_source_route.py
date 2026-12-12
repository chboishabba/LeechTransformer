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


def planes(rows):
    # Exact finite source dyadics, including subnormal operands.
    rows = tuple(tuple(F(v) for v in row) for row in rows)
    if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("rectangular nonempty coefficient bank")
    if any(v.denominator & (v.denominator-1) for r in rows for v in r):
        raise ValueError("source coefficients must be dyadic")
    scale = max(v.denominator for r in rows for v in r)
    ints = [[int(v*scale) for v in r] for r in rows]
    bits = max(1, max(abs(v).bit_length() for r in ints for v in r))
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


def compile_source(model,x):
    """Read the actual model's registered parameters; refuse other routes.
    Scores omit only expert-common terms. This preserves ideal-real score
    differences, NOT source FP32 rounding or softmax bytes. Recompile after
    every source parameter or activation revision; no persistent cache.
    """
    x=trits(x); d=len(x)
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
    scale,rows=planes((alpha,pull(x,w),orient[d:]))
    return Route(x,scale,rows,bias,sum((v*t for v,t in zip(orient[:d],x)),F(0)),model.top_k)
