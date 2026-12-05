"""Direct fibre and recurrent 369 attention on original Leech-LILA weights.
Original Leech-LILA: Anatolii Kornienko. DASHI signed/triad geometry.
Absorbed latent attention: prior art DeepSeek MLA; recurrent kernel
attention: Katharopoulos et al. 2020. Neither mode claims original
FP32 bit parity. Moment kernel is a different trained consumer.
"""
from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F

MODES=("kv","fibre","moment369")

@dataclass(frozen=True)
class FibreState:
    x: torch.Tensor

@dataclass(frozen=True)
class MomentState:
    mass: torch.Tensor       # [B,H,F], normalized by total count
    mixed: torch.Tensor      # [B,H,F,head_dim], normalized by total count
    length: int              # position within current segment
    total: int               # independent historical count
    feature: str = "369"

def rollover(state):
    if not isinstance(state,MomentState) or state.total<state.length:
        raise ValueError("moment rollover")
    return MomentState(state.mass,state.mixed,0,state.total,state.feature)

def length(state):
    if state is None:return 0
    if isinstance(state,FibreState):return state.x.shape[1]
    if isinstance(state,MomentState):return state.length
    if getattr(state,"rank_residual_state",False):return state.z.shape[1]
    if getattr(state,"fibre_tree_state",False):return state.length
    return state[0].shape[2]

def state_tensors(state):
    if isinstance(state,FibreState):return (state.x,)
    if isinstance(state,MomentState):return (state.mass,state.mixed)
    if getattr(state,"rank_residual_state",False):return tuple(state.x.chunks if hasattr(state.x,"chunks") else (state.x,))+(state.z,state.anchor,state.key_radius,state.value_radius,state.value_norm)
    if getattr(state,"radix_fibre_state",False):
        from models.x369_fibre_tree import radix_state_tensors
        return radix_state_tensors(state)
    if getattr(state,"fibre_tree_state",False):return tuple(t for b in state.blocks for t in (b.x,b.mean,b.radius))
    return tuple(state)

def state_bytes(state):
    if getattr(state,"radix_fibre_state",False):
        # Full ternary forest: n leaves, r roots, (n-r)/2 internal nodes.
        # Every node carries equal-sized mean and radius tensors. Do not
        # enumerate all leaves at each decode tick merely for telemetry.
        n,r=state.length,len(state.roots)
        if n<1 or r<1 or n<r or (n-r)%2:raise ValueError("radix forest count")
        node=state.roots[0]
        size=lambda t:t.numel()*t.element_size()
        return ((3*n-r)//2)*(size(node.mean)+size(node.radius))+size(state.max_norm)
    return sum(t.numel()*t.element_size() for t in state_tensors(state))

def visible_mask(module,T,past,explicit,device):
    if explicit is not None:
        if explicit.shape!=(T,past+T) or explicit.dtype!=torch.bool or explicit.device!=device or not bool(explicit.any(-1).all()):
            raise ValueError("fibre attention mask")
        return explicit
    return module.causal_mask[0,0,past:past+T,:past+T]!=0

def projected_output(module,y):
    y=y.permute(0,2,1,3).contiguous().flatten(-2)
    y=torch.matmul(y,module.out.weight.t())
    if module.out.bias is not None:y=y+module.out.bias
    return y

def metric_query(module,x):
    B,T,D=x.shape;H=module.n_heads;d=module.head_dim
    wq,wk,_=module.qkv.weight.split(D,0)
    bq=None if module.qkv.bias is None else module.qkv.bias[:D]
    q=F.linear(x,wq,bq).reshape(B,T,H,d).transpose(1,2)
    R=module.W_leech[:24,:24]
    q=q.reshape(B,H,T,-1,24)
    q=((q@R)@R.t()).reshape(B,H,T,d)
    return q.contiguous()

def pull_query(module,x,key_weight=None):
    D=x.shape[-1];H=module.n_heads;d=module.head_dim
    W=module.qkv.weight[D:2*D] if key_weight is None else key_weight
    return torch.matmul(metric_query(module,x),W.reshape(1,H,d,-1))

def read_values(module,a,X):
    D=X.shape[-1];H=module.n_heads;d=module.head_dim
    wv=module.qkv.weight[2*D:].reshape(H,d,D)
    y=torch.matmul(a@X[:,None],wv.transpose(-1,-2).contiguous().unsqueeze(0))
    if module.qkv.bias is not None:
        y=y+a.sum(-1,keepdim=True)*module.qkv.bias[2*D:].reshape(1,H,1,d)
    return projected_output(module,y)

def direct(module,x,past,use_cache,mask):
    """One historical normalized activation, no materialized K/V."""
    credit_owner=getattr(module,"_sparse_credit_owner",None)
    if credit_owner is not None:
        return credit_owner.forward(module,x,past,use_cache,mask)
    rank_owner=getattr(module,"_rank_fibre_owner",None)
    if rank_owner is not None:return rank_owner.forward(module,x,past,use_cache,mask)
    owner=getattr(module,"_fibre_tree_owner",None)
    if owner is not None and use_cache:
        return owner.forward(module,x,past,mask)
    B,T,D=x.shape
    if past is not None and (not use_cache or not isinstance(past,FibreState)):
        raise ValueError("direct fibre state required")
    n=length(past);X=x if past is None else torch.cat((past.x,x),1)
    scores=(pull_query(module,x)@X[:,None].transpose(-2,-1))*module.scale
    scores=scores.masked_fill(~visible_mask(module,T,n,mask,x.device),float("-inf"))
    a=module.dropout(F.softmax(scores,dim=-1))
    return read_values(module,a,X),FibreState(X) if use_cache else None

def phi369(x):
    """Positive finite feature kernel: DC, signed first-order and local
    symmetric quadratic triad moments. Unit-ball normalization bounds
    the signed dot; quadratic feature dot is sum of squared triad dots.
    kappa >= 3/4 in exact reals. Not exponential softmax.
    """
    d=x.shape[-1]
    if d%3:raise ValueError("complete moment triads")
    u=x.float()/torch.linalg.vector_norm(x.float(),dim=-1,keepdim=True).clamp_min(1.)
    a,b,c=u.reshape(*u.shape[:-1],d//3,3).unbind(-1)
    q=torch.stack((a*a,b*b,c*c,math.sqrt(2)*a*b,math.sqrt(2)*b*c,math.sqrt(2)*c*a),-1).flatten(-2)
    return torch.cat((torch.ones_like(u[...,:1]),.5*u,.5*q),-1)

def phi_signed2(x):
    """Compact positive sign-split quadratic diagonal chart.
    Simultaneous C2 swaps the two signed banks; C3 permutes them.
    Normalized squared coordinates retain orientation without
    cancellation. Kernel range [1/32,33/32] in real arithmetic.
    No cross-triad mixed quadratics: compare, do not assume quality.
    """
    u=x.float()
    u=u/torch.linalg.vector_norm(u,dim=-1,keepdim=True).clamp_min(1.)
    v=torch.cat((u.clamp_min(0).square(),(-u).clamp_min(0).square()),-1)
    v=v/torch.linalg.vector_norm(v,dim=-1,keepdim=True).clamp_min(1.e-6)
    return torch.cat((torch.full_like(v[...,:1],math.sqrt(1./32)),v),-1)

def moment_feature(model,feature):
    if feature not in ("369","signed2"):raise ValueError("moment feature")
    model.cfg.moment_feature=feature
    for block in model.blocks:block.attn.moment_feature=feature

def causal_moment_scan(Q,K,V,prior_mass=None,prior_mixed=None,prior_total=0,*,chunk=32):
    """Chronological finite-feature kernel, not exponential softmax.

    All tensors stay on their source device. No query-by-history matrix.
    Fixed-size blocks cap temporary prefix-moment storage. Cache moments
    are normalized by their historical count; use a common scale for all
    prefix numerators and denominators so the exact-real quotient is
    unchanged. FP reduction order differs from the dense reference.
    """
    if type(chunk) is not int or chunk<1 or Q.shape!=K.shape or Q.ndim!=4 or V.ndim!=4 or V.shape[:-1]!=K.shape[:-1] or Q.shape[-2]<1:
        raise ValueError("causal moment scan layout")
    if type(prior_total) is not int or prior_total<0 or ((prior_mass is None)!=(prior_mixed is None)) or (prior_total==0)!=(prior_mass is None):
        raise ValueError("causal moment scan history")
    T=K.shape[-2]; scale=1./(prior_total+T)
    mass=K.new_zeros(K.shape[:-2]+(K.shape[-1],))
    mixed=K.new_zeros(K.shape[:-2]+(K.shape[-1],V.shape[-1]))
    if prior_total:
        if prior_mass.shape!=mass.shape or prior_mixed.shape!=mixed.shape:
            raise ValueError("causal moment scan history shape")
        mass=prior_mass*(prior_total*scale)
        mixed=prior_mixed*(prior_total*scale)
    nums=[];dens=[]
    for start in range(0,T,chunk):
        end=min(T,start+chunk)
        k=K[...,start:end,:]*scale
        v=V[...,start:end,:]
        q=Q[...,start:end,:]
        pm=k.cumsum(-2)+mass.unsqueeze(-2)
        pv=(k.unsqueeze(-1)*v.unsqueeze(-2)).cumsum(-3)+mixed.unsqueeze(-3)
        nums.append((q.unsqueeze(-2)@pv).squeeze(-2))
        dens.append((q*pm).sum(-1,keepdim=True))
        mass=pm[...,-1,:]
        mixed=pv[...,-1,:,:]
    return torch.cat(nums,-2),torch.cat(dens,-2)


def moment(module,x,past,use_cache,mask):
    """Fixed-size active recurrent state. Current chunk uses its exact
    finite feature kernel; past uses additive mass and mixed moments.
    Causal or source block mask; cached prefix is immutable and every
    cached query must see all prefix sites. No token KV retained.
    """
    if module.training:raise ValueError("moment369 uses frozen/eval-mode forward; gradients may still be enabled")
    B,T,D=x.shape;H=module.n_heads;d=module.head_dim
    if past is not None and (not use_cache or not isinstance(past,MomentState)):
        raise ValueError("moment state required")
    feature=module.moment_feature
    if past is not None and past.feature!=feature:raise ValueError("moment feature changed")
    n=length(past)
    # Ordinary causal input does not require materializing a query/key mask.
    # Preserve the old registered segment limit pending checkpoint-compatible
    # removal of the quadratic static buffer in LeechAttention.
    if mask is None:
        if n+T>module.causal_mask.shape[-1]:raise ValueError("moment segment capacity")
        allowed=None
    else:
        allowed=visible_mask(module,T,n,mask,x.device)
        if n and not bool(allowed[:,:n].all()):raise ValueError("moment state cannot reopen masked historical subset")
    if past is not None and mask is not None and past.total!=n:
        raise ValueError("explicit mask cannot address cross-segment aggregate")
    q,k,v=module.qkv(x).reshape(B,T,3,H,d).permute(2,0,3,1,4).unbind(0)
    R=module.W_leech[:24,:24]
    def rotate(z):return (z.reshape(B,H,T,-1,24)@R).reshape(B,H,T,d)
    phi=phi369 if feature=="369" else phi_signed2
    Q=phi(rotate(q));K=phi(rotate(k));V=v.float()
    total=0 if past is None else past.total
    if past is not None and (total<n or total<1):raise ValueError("moment clock")
    if allowed is None:
        num,den=causal_moment_scan(Q,K,V,
            None if past is None else past.mass,
            None if past is None else past.mixed,total)
    else:
        # Explicit block/refinement masks retain the old exact kernel
        # consumer. Arbitrary masks are NOT covered by the linear claim.
        weights=(Q@K.transpose(-2,-1)).masked_fill(~allowed[:,n:],0.)
        num=weights@V;den=weights.sum(-1,keepdim=True)
        if past is not None:
            w=total/(total+T);local=1./(total+T)
            num=num*local+w*(Q@past.mixed)
            den=den*local+w*(Q@past.mass.unsqueeze(-1))
    y=(num/den.clamp_min(torch.finfo(den.dtype).tiny)).to(x.dtype)
    owner=getattr(module,"_moment_fine_owner",None)
    if owner is not None:
        if not use_cache or mask is not None:raise ValueError("hybrid requires chronological AR cache")
        y=owner.refine(module,x,y,total)
        owner.capture(x,total)
    present=None
    if use_cache:
        mass=K.mean(-2);mixed=(K.transpose(-2,-1)@V)/T
        if past is not None:
            w=total/(total+T);local=T/(total+T)
            mass=local*mass+w*past.mass;mixed=local*mixed+w*past.mixed
        present=MomentState(mass,mixed,n+T,total+T,feature)
    return projected_output(module,y),present

def attention_mode(model,mode):
    """Explicit warm mode switch; same parameters, new registered rule."""
    if mode not in MODES:raise ValueError("attention mode")
    model.cfg.attention_mode=mode
    for block in model.blocks:block.attn.attention_mode=mode
