"""Ternary-primary, dependent support/sign address atlas.

Original DASHI BalancedTritBitFibre, BalancedTernaryC2C3DihedralCodecBridgeExact
and indexed consumer descent; original Leech-LILA Kornienko.
Binary address integers are storage readouts, never substitute for sign.
"""
from dataclasses import dataclass
from itertools import product

@dataclass(frozen=True)
class SignedFibre:
    support: tuple[bool,...]
    negative: tuple[bool,...]  # only at occupied coordinates, in axis order
    def __post_init__(self):
        if (type(self.support) is not tuple or type(self.negative) is not tuple
            or any(type(b) is not bool for b in self.support+self.negative)
            or sum(self.support)!=len(self.negative)):
            raise ValueError("dependent sign residual must match occupied coordinates")

def encode(address):
    address=tuple(address)
    if any(type(t) is not int or t not in (-1,0,1) for t in address):
        raise ValueError("signed trit address")
    return SignedFibre(tuple(t!=0 for t in address),tuple(t<0 for t in address if t))

def reopen(fibre):
    signs=iter(fibre.negative)
    return tuple((-1 if next(signs) else 1) if b else 0 for b in fibre.support)

def support_readout(fibre):
    return sum(int(b)<<i for i,b in enumerate(fibre.support))

def antipode(fibre,axes):
    """Coordinate C2 sign reflection, leaves the support mask invariant."""
    axes=tuple(axes)
    if len(set(axes))!=len(axes) or any(type(i) is not int or not 0<=i<len(fibre.support) for i in axes):
        raise ValueError("reflection axes")
    return encode(-t if i in axes else t for i,t in enumerate(reopen(fibre)))

def cycle(fibre,axes):
    """Original SSP C3 successor: zero -> plus -> minus -> zero."""
    axes=tuple(axes)
    if len(set(axes))!=len(axes) or any(type(i) is not int or not 0<=i<len(fibre.support) for i in axes):
        raise ValueError("cycle axes")
    return encode((t+2)%3-1 if i in axes else t for i,t in enumerate(reopen(fibre)))

def support_fibre(mask):
    """All possible signs over the given support, not a chosen representative."""
    mask=tuple(mask)
    if any(type(b) is not bool for b in mask):raise ValueError("support mask")
    return tuple(SignedFibre(mask,s) for s in product((False,True),repeat=sum(mask)))

def corner_from_storage(index,depth):
    """Legacy native block chart: all axes occupied. Integer encodes SIGNS,
    not support. Bit1 -> positive; bit0 -> negative, LSB first.
    """
    if type(depth) is not int or depth<0 or type(index) is not int or not 0<=index<2**depth:
        raise ValueError("corner storage readout")
    return encode(1 if index&(1<<i) else -1 for i in range(depth))

def corner_storage(fibre):
    if not all(fibre.support):raise ValueError("noncorner needs dependent support fibre, not native corner slot")
    return sum(int(not b)<<i for i,b in enumerate(fibre.negative))

def atlas(depth):
    """Readout of all support fibres; no fabricated field values."""
    if type(depth) is not int or depth<0:raise ValueError("depth")
    return tuple(f for mask in product((False,True),repeat=depth) for f in support_fibre(mask))

def consumer_descends(fibres,consumer):
    """Finite, declared consumer equality test. Not a future sufficiency proof."""
    seen={}
    for f in fibres:
        value=consumer(reopen(f))
        if f.support in seen:
            old,other=seen[f.support]
            if value!=other:return False,(old,f)
        else:seen[f.support]=(f,value)
    return True,None


def two_reads(fibre):
    """Current and next support under the DECLARED original C3 successor."""
    return fibre.support,cycle(fibre,range(len(fibre.support))).support

def reopen_two_reads(current,following):
    """Exact reverse of two_reads, not a generic learned-history decoder.
    The pair (False,False) is impossible for this transition.
    """
    current,following=tuple(current),tuple(following)
    if len(current)!=len(following) or any(type(b) is not bool for b in current+following):
        raise ValueError("matched support words required")
    if any(not a and not b for a,b in zip(current,following)):
        raise ValueError("two reads incompatible with original C3 successor")
    return encode((1 if b else -1) if a else 0 for a,b in zip(current,following))
