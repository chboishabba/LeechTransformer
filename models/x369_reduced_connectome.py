"""Resident reduced CNS transition in LILA's real C3 wave / E8 tile chart.

Reuse trialectic_wave_prior.wave3/unwave3 and the existing CNS POD/DEIM
M,C,B,R construction. Eight real coordinates per phase are the E8-wise
tile carrier; this does not assert lattice membership or equivariance of
learned coefficients. No full source graph, Q basis or dense reconstruction
in forward. Omitted tiles are signed cold residuals of the reduced operator,
not a certificate that the original biological model factors through it.
"""
import torch
from torch import nn
from models.trialectic_wave_prior import wave3,unwave3
from models.x369_shared_tile_action import SharedTileAction


def to_wave(x):
    """Last dimension: eight triads per 24D block -> three 8D phase lanes."""
    if x.shape[-1]<24 or x.shape[-1]%24:raise ValueError("24D chart")
    return wave3(x).reshape(*x.shape[:-1],-1,8,3).transpose(-1,-2).reshape(x.shape)


def from_wave(x):
    if x.shape[-1]<24 or x.shape[-1]%24:raise ValueError("24D chart")
    return unwave3(x.reshape(*x.shape[:-1],-1,3,8).transpose(-1,-2).reshape(x.shape))


def conjugate(a):
    return to_wave(to_wave(a).T).T.contiguous()


def split_tiles(a,keep):
    """Select strongest E8 tiles of a *frozen train-fit* reduced matrix.
    Retain omitted signed blocks, including off-diagonal phase couplings.
    Both index sets and values can be independently archived.
    """
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or a.shape[0]%24 or not torch.isfinite(a).all():
        raise ValueError("finite square reduced matrix")
    k=a.shape[0]//8
    if type(keep)is not int or not 0<=keep<=k*k:raise ValueError("tile budget")
    v=conjugate(a).reshape(k,8,k,8).permute(0,2,1,3).reshape(k*k,8,8)
    order=v.double().square().sum((1,2)).argsort(descending=True,stable=True)
    hot,cold=order[:keep].sort().values,order[keep:].sort().values
    # Frobenius of the omitted matrix bounds its induced 2-norm.
    return dict(rank=a.shape[0],ids=hot,values=v[hot]),dict(
        rank=a.shape[0],ids=cold,values=v[cold],
        omitted_frobenius=float(v[cold].double().norm()))


class E8TileAction(nn.Module):
    def __init__(self,packet):
        super().__init__()
        r=packet["rank"];ids=packet["ids"];v=packet["values"]
        if (type(r)is not int or r<24 or r%24 or ids.dtype!=torch.long
                or ids.ndim!=1 or v.shape!=(ids.numel(),8,8)
                or v.dtype not in (torch.float32,torch.float64)
                or ids.device!=v.device or not torch.isfinite(v).all()
                or torch.unique(ids).numel()!=ids.numel()
                or not ((ids>=0)&(ids<(r//8)**2)).all()):
            raise ValueError("tile packet")
        self.rank=r;self.k=r//8
        self.register_buffer("ids",ids.clone())
        self.values=nn.Parameter(v.detach().clone())
        # Full tile cover is cheaper as one native dense GEMM than
        # gather, batched GEMM and scatter. This uses the same parameter
        # coordinates (and gradients), not a second trainable matrix.
        self.full_cover=bool(ids.numel()==self.k*self.k and torch.equal(ids,torch.arange(ids.numel(),device=ids.device)))

    def forward(self,x):
        if x.ndim!=2 or x.shape[0]!=self.rank or x.dtype!=self.values.dtype or x.device!=self.values.device:
            raise ValueError("wave state")
        if self.full_cover:
            return self.values.reshape(self.k,self.k,8,8).transpose(1,2).reshape(self.rank,self.rank)@x
        z=x.reshape(self.k,8,-1)
        # Indexed native 8x8 action; off-diagonal and signed values retained.
        a=torch.bmm(self.values,z[self.ids%self.k])
        out=torch.zeros_like(z).index_add(0,self.ids//self.k,a)
        return out.reshape_as(x)

    def local_activity(self,x,y):
        pre=x.reshape(self.k,8,-1)[self.ids%self.k]
        post=y.reshape(self.k,8,-1)[self.ids//self.k]
        return torch.bmm(post,pre.transpose(1,2))/x.shape[-1]

    def bytes(self):
        return self.ids.numel()*self.ids.element_size()+self.values.numel()*self.values.element_size()


class ReducedConnectome(nn.Module):
    """Compact nonlinear state carrier, no source-sized parameters.

    Frozen source chart is an initializer. Updated hot tiles define new
    learned dynamics; old cold residuals cannot certify those updates.
    Explicit state is carried across actions. B,R,H are the compiled
    sensor, motor and readback port operators.
    """
    def __init__(self,m,c,b,r,h,*,alpha,source_identity,D=None,P=None):
        super().__init__()
        if not 0<alpha<=1 or not source_identity:raise ValueError("source dynamics")
        self.M=SharedTileAction(m) if m.get('layout')=='exact_dictionary_v1' else E8TileAction(m)
        self.C=SharedTileAction(c) if c.get('layout')=='exact_dictionary_v1' else E8TileAction(c)
        n=self.M.rank
        if self.C.rank!=n or b.ndim!=2 or b.shape[0]!=n or r.ndim!=2 or r.shape!=(6,n) or h.ndim!=2 or h.shape[1]!=n:
            raise ValueError("compact ports")
        ref=self.M.values
        if any(t.dtype!=ref.dtype or t.device!=ref.device or not torch.isfinite(t).all()
               for t in (self.C.values,b,r,h)):
            raise ValueError("aligned native chart")
        self.alpha=float(alpha);self.source_identity=source_identity;self.n=n
        self.register_buffer("B",to_wave(b.T).T.contiguous())
        self.register_buffer("ports",to_wave(r))
        self.register_buffer("H",to_wave(h))
        if (D is None)!=(P is None):raise ValueError("paired sensory correction")
        if D is not None:
            if (D.shape!=(b.shape[1],n) or P.shape!=(n,b.shape[1]) or
                    any(t.dtype!=ref.dtype or t.device!=ref.device or not torch.isfinite(t).all() for t in (D,P))
                    or bool(torch.count_nonzero(b))):raise ValueError("exact sparse sensory increment carrier")
        self.register_buffer("D",None if D is None else to_wave(D))
        self.register_buffer("P",None if P is None else to_wave(P.T).T.contiguous())

    def reset(self,batch=1):
        if type(batch)is not int or batch<1:raise ValueError("batch")
        return self.B.new_zeros((self.n,batch))

    def read_state(self,state):
        return (self.H@state).T

    def sensor_step(self,state,sensor):
        if sensor.ndim!=2 or sensor.shape!=(self.B.shape[1],state.shape[1]):
            raise ValueError("compiled sensor port")
        a=self.C(state)+self.B@sensor
        # tanh in original sample coordinates, never componentwise on modes.
        phi=to_wave(torch.tanh(from_wave(a.T))).T
        successor=self.M(phi)
        if self.D is not None:
            a0=self.D@state
            successor=successor+self.P@(torch.tanh(a0+sensor)-torch.tanh(a0))
        z=(1-self.alpha)*state+self.alpha*successor
        return z,self.ports@z

    def get_extra_state(self):
        return dict(source_identity=self.source_identity,alpha=self.alpha,rank=self.n)

    def set_extra_state(self,state):
        if state!=self.get_extra_state():raise ValueError("source chart mismatch")

    def resident_bytes(self):
        return self.M.bytes()+self.C.bytes()+sum(t.numel()*t.element_size() for t in (self.B,self.ports,self.H,self.D,self.P) if t is not None)
