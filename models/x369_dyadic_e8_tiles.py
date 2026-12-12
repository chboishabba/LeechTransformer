"""Dyadic E8 row code with an exact source-word residual ledger.
Paper 9 scale peeling is the architectural donor, not a claim that integer
pi arithmetic and approximate neural arithmetic are identical. E8 nearest
point formula reuses dashiBRAIN malecns_e8_teacher._even_coset.
FP32 source, doubled int16 lattice coordinates, per-tile binary exponent.
Cold XOR corrections are exact relative to the decoded FP32 word. This
is an archive / frozen quantized candidate, not packed native training.
"""
import torch

def _even_coset(x):
    q=x.round()
    residual=x-q
    j=residual.abs().argmax(-1,keepdim=True)
    change=torch.where(residual.gather(-1,j)<0,-torch.ones_like(j),torch.ones_like(j))
    odd=q.sum(-1,keepdim=True).remainder(2)!=0
    return q.scatter_add(-1,j,change.to(x)*odd.to(x))

@torch.no_grad()
def decode(code,exponent):
    if (code.dtype!=torch.int16 or code.ndim!=3 or code.shape[1:]!=(8,8)
            or exponent.dtype!=torch.int16 or exponent.shape!=(code.shape[0],)
            or exponent.device!=code.device):
        raise ValueError("dyadic tile layout")
    if not ((exponent>=-149)&(exponent<=120)).all():raise ValueError("dyadic exponent")
    q=code.to(torch.int32)
    parity=q.remainder(2)
    if not ((parity==parity[...,:1]).all() and (q.sum(-1).remainder(4)==0).all()):
        raise ValueError("E8 coset")
    # Decode in double to avoid intermediate underflow, then round once.
    out=torch.ldexp(code.double(),exponent.to(torch.int32)[:,None,None]-1).float()
    if not torch.isfinite(out).all():raise ValueError("nonfinite decoded words")
    return out

@torch.no_grad()
def encode(values):
    if values.dtype!=torch.float32 or values.ndim!=3 or values.shape[1:]!=(8,8) or not torch.isfinite(values).all():
        raise ValueError("finite FP32 tiles")
    # Shared scale is a power of two; select by max magnitude, leaving
    # headroom for coset correction. No logarithm of a zero tile.
    mx=values.double().abs().amax((1,2))
    _,exp=torch.frexp(mx)
    e=torch.where(mx==0,torch.zeros_like(exp),exp-13).clamp(min=-149,max=120)
    x=torch.ldexp(values.double(),-e[:,None,None])
    a=_even_coset(x);b=_even_coset(x-.5)+.5
    lattice=torch.where((x-b).square().sum(-1,keepdim=True)<(x-a).square().sum(-1,keepdim=True),b,a)
    doubled=2*lattice
    if not ((doubled>=-32768)&(doubled<=32767)).all():raise ValueError("int16 coordinate overflow")
    code=doubled.to(torch.int16);e=e.to(torch.int16)
    restored=decode(code,e)
    # Word XOR rather than rounded floating subtraction, including -0.
    xor=torch.bitwise_xor(restored.contiguous().view(torch.int32),values.contiguous().view(torch.int32)).flatten()
    ids=(xor!=0).nonzero().flatten()
    # For r <= usual compact ranks these fit; reject rather than wrap.
    if xor.numel()>2**31-1:raise ValueError("residual index extent")
    hot=dict(code=code,exponent=e)
    cold=dict(ids=ids.to(torch.int32),words=xor[ids])
    return hot,cold

@torch.no_grad()
def reopen(hot,cold):
    x=decode(hot["code"],hot["exponent"])
    words=x.contiguous().view(torch.int32).flatten()
    ids=cold["ids"];xor=cold["words"]
    if (ids.dtype!=torch.int32 or xor.dtype!=torch.int32 or ids.ndim!=1 or ids.shape!=xor.shape
            or ids.device!=words.device or xor.device!=words.device
            or not ((ids>=0)&(ids<words.numel())).all()
            or torch.unique(ids).numel()!=ids.numel() or not (xor!=0).all()):
        raise ValueError("exact residual ledger")
    i=ids.long();words[i]=torch.bitwise_xor(words[i],xor)
    return words.view(torch.float32).reshape(x.shape)

def payload(packet):
    return sum(v.numel()*v.element_size() for v in packet.values())


def archive_words(values,hot):
    """Lossless cold archive; byte-plane XOR, raw compressed or literal.
    Host byte packing only, not neural arithmetic. Choose shortest payload
    before metadata; archive plus separately resident hot may still cost
    more than source alone. Exact source words remain recoverable.
    """
    import sys,zlib
    if sys.byteorder!="little":raise ValueError("little-endian archive")
    x=values.detach().cpu().contiguous()
    base=decode(hot["code"].cpu(),hot["exponent"].cpu()).contiguous()
    if x.shape!=base.shape or x.dtype!=torch.float32:raise ValueError("source archive layout")
    raw=x.numpy().tobytes()
    xor=torch.bitwise_xor(x.view(torch.int32),base.view(torch.int32))
    planes=xor.view(torch.uint8).reshape(-1,4).T.contiguous().numpy().tobytes()
    candidates=[("raw",raw),("zlib-raw",zlib.compress(raw,1)),("zlib-xor-planes",zlib.compress(planes,1))]
    mode,payload=min(candidates,key=lambda p:len(p[1]))
    return dict(mode=mode,payload=payload,shape=list(x.shape))

def restore_archive(hot,archive):
    import sys,zlib,math
    if sys.byteorder!="little":raise ValueError("little-endian archive")
    shape=tuple(archive["shape"]);base=decode(hot["code"].cpu(),hot["exponent"].cpu()).contiguous()
    if shape!=tuple(base.shape):raise ValueError("archive shape")
    n=4*math.prod(shape);mode=archive["mode"];data=archive["payload"]
    if mode in ("zlib-raw","zlib-xor-planes"):
        obj=zlib.decompressobj()
        data=obj.decompress(data,n+1)
        if len(data)!=n or not obj.eof or obj.unused_data or obj.unconsumed_tail:
            raise ValueError("invalid compressed archive extent")
    elif mode!="raw":raise ValueError("archive mode")
    if len(data)!=n:raise ValueError("archive byte extent")
    if n==0:return base
    b=torch.frombuffer(bytearray(data),dtype=torch.uint8)
    if mode=="zlib-xor-planes":
        v=b.reshape(4,-1).T.contiguous().view(torch.int32).reshape(shape)
        return torch.bitwise_xor(base.view(torch.int32),v).view(torch.float32)
    return b.view(torch.float32).reshape(shape)
