"""Query-relative coarse/fine original-softmax fibre execution.
Original Leech-LILA Kornienko; DASHI signed residual contraction.
Real-arithmetic envelope, not a certified native FP error bound.
Retain all fine source coordinates. No historical K/V projections.
"""
from dataclasses import dataclass
from contextlib import contextmanager
import math
import torch
from models.x369_fibre_attention import pull_query,read_values,visible_mask

@dataclass(frozen=True)
class Block:
    x: torch.Tensor
    mean: torch.Tensor
    radius: torch.Tensor # [B,1], native estimated max Euclidean defect

@dataclass(frozen=True)
class TreeState:
    blocks: tuple
    length: int
    fibre_tree_state=True

def block(x):
    mean=x.mean(1,keepdim=True)
    radius=torch.linalg.vector_norm((x-mean).float(),dim=-1).amax(1,keepdim=True)
    return Block(x,mean,radius)

class FibreTree:
    def __init__(self,width,tolerance):
        if type(width) is not int or width<1 or not math.isfinite(tolerance) or not 0<=tolerance<=.25:
            raise ValueError("declared fibre tree policy")
        self.width=width;self.tolerance=tolerance
        self.calls=0;self.original_sites=0;self.active_sites=0;self.coarse_tokens=0
        self.refined_tokens=0;self.max_delta=0.;self.max_real_envelope_estimate=0.
    def append(self,x,past):
        if past is not None and not isinstance(past,TreeState):raise ValueError("tree state")
        old=[] if past is None else list(past.blocks);n=0 if past is None else past.length
        if old and old[-1].x.shape[1]<self.width:
            tail=old.pop().x;x=torch.cat((tail,x),1)
        old.extend(block(x[:,i:i+self.width]) for i in range(0,x.shape[1],self.width))
        return TreeState(tuple(old),sum(b.x.shape[1] for b in old))
    def forward(self,module,x,past,mask):
        if module.training or torch.is_grad_enabled():raise ValueError("frozen tree inference only")
        T=x.shape[1];n=0 if past is None else past.length
        state=self.append(x,past);p=pull_query(module,x)
        allowed=visible_mask(module,T,n,mask,x.device)
        if T!=1 or mask is not None:
            # Prefill and arbitrary masks refine every original site.
            X=torch.cat([b.x for b in state.blocks],1)
            logits=(p@X[:,None].transpose(-2,-1))*module.scale
            return read_values(module,logits.masked_fill(~allowed,float("-inf")).softmax(-1),X),state
        qnorm=torch.linalg.vector_norm(p.float(),dim=-1) # B,H,1
        radii=torch.cat([b.radius for b in state.blocks],1) # B,G
        delta=qnorm*radii[:,None,:]*module.scale
        bounds=delta.amax(dim=(0,1))
        if not bool(torch.isfinite(bounds).all()):raise ValueError("nonfinite fibre envelope")
        use=(bounds<=self.tolerance).tolist()
        sites=[];offsets=[];coarse=refined=0
        for b,accept in zip(state.blocks,use):
            size=b.x.shape[1]
            if accept and size>1:
                sites.append(b.mean);offsets.append(x.new_full((1,),math.log(size)));coarse+=size
            else:
                sites.append(b.x);offsets.append(x.new_zeros(size));refined+=size
        X=torch.cat(sites,1);offset=torch.cat(offsets)
        logits=(p@X[:,None].transpose(-2,-1))*module.scale+offset
        y=read_values(module,logits.softmax(-1),X)
        # Real arithmetic: uniform block logits imply the exact mean
        # value. Softmax L1 <= min(2, exp(2 delta)-1); choose origin
        # reference, bound each V without bias by ||Wv||F ||X||.
        # The common value bias cancels, final output norm <=
        # ||Wo||F times concatenated head envelope.
        used=bounds.new_tensor(use,dtype=torch.bool)
        err=float(bounds.masked_fill(~used,0.).max())
        maxx=max(float(torch.linalg.vector_norm(b.mean.float(),dim=-1).max()+b.radius.max()) for b in state.blocks)
        D=x.shape[-1];wv=module.qkv.weight[2*D:].float()
        bound=min(2.,math.expm1(2*err))*maxx*float(wv.norm())*float(module.out.weight.float().norm())
        self.calls+=1;self.original_sites+=state.length;self.active_sites+=X.shape[1]
        self.coarse_tokens+=coarse;self.refined_tokens+=refined
        self.max_delta=max(self.max_delta,err);self.max_real_envelope_estimate=max(self.max_real_envelope_estimate,bound)
        return y,state
    def receipt(self):
        return dict(calls=self.calls,original_sites=self.original_sites,active_sites=self.active_sites,
            coarse_tokens=self.coarse_tokens,refined_tokens=self.refined_tokens,
            max_score_radius_estimate=self.max_delta,max_real_output_envelope_estimate=self.max_real_envelope_estimate,
            native_rounding_certified=False,fine_fibres_retained=True,score_tolerance=self.tolerance,block_width=self.width)

@contextmanager
def attach_tree(model,width,tolerance):
    if model.training or model.cfg.attention_mode!="fibre":raise ValueError("fibre source required")
    owners=[];installed=[]
    try:
        for b in model.blocks:
            a=b.attn
            if hasattr(a,"_fibre_tree_owner"):raise ValueError("existing fibre tree")
            o=FibreTree(width,tolerance);a._fibre_tree_owner=o;owners.append(o);installed.append(a)
        yield owners
    finally:
        for a in installed:delattr(a,"_fibre_tree_owner")
