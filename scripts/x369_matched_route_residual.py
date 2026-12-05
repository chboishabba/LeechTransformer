"""Source-compatible equal finite-design-rank zero-residual routing adapter.

Original Leech-LILA: Anatolii Kornienko. DASHI source extension.
No replacement expert, history update or base router. This module owns
only the additional score and its selected source-feature columns.
"""
from contextlib import contextmanager
from types import MethodType
import torch
from torch import nn
from scripts.x369_route_capacity_exact import structural_columns,source_features

class RelativeResidual(nn.Module):
    def __init__(self,width,geometry,columns,*,device=None,dtype=None):
        super().__init__()
        _,allowed=structural_columns(width,geometry)
        if (not columns or len(set(columns))!=len(columns) or
                any(type(i) is not int or i not in allowed for i in columns)):
            raise ValueError("expert-relative source columns")
        self.width=width;self.geometry=geometry
        self.register_buffer("columns",torch.tensor(columns,dtype=torch.long,device=device))
        self.weight=nn.Parameter(torch.zeros(len(columns),device=device,dtype=dtype))
    def forward(self,x,h):
        if x.shape[-1]!=self.width:raise ValueError("residual width")
        f=source_features(x,h,self.geometry).index_select(-1,self.columns)
        # Expert-relative chart: exact common shift is a gauge. Native
        # subtraction is a distinct rounded computation, not the old F6.
        f=f-f[:,:1]
        return torch.nn.functional.linear(f,self.weight[None]).squeeze(-1)

def source_logits(m,x,h):
    if m.route_geometry!="c2_invariant" or getattr(m,"route_probe_action",None) is not None:
        raise ValueError("unperturbed original C2 source required")
    f=torch.cat((x[:,None,:].expand_as(h),h),dim=-1).abs()
    return m.router(f).squeeze(-1)+m.expert_bias

def select(m,x,h,adapter):
    if (x.ndim!=2 or x.shape[1]!=m.d_model or
            h.shape!=(len(x),m.num_experts,m.d_model)):
        raise ValueError("source x/history shape")
    base=source_logits(m,x,h);extra=adapter(x,h)
    if not bool(torch.isfinite(base).all() and torch.isfinite(extra).all()):
        raise ValueError("nonfinite route score")
    logits=base+extra
    if m.router_selection=="topk":values,ids=torch.topk(logits,m.top_k,dim=-1)
    else:
        values,ids=torch.sort(logits,dim=-1,descending=True)
        values,ids=values[...,:m.top_k],ids[...,:m.top_k]
    return ids,torch.softmax(values,dim=-1)

@contextmanager
def attach(m,adapter):
    """Explicit scoped adapter; no persistent mutation of original owner.
    The caller owns optimizer and adapter state_dict separately.
    Native model step continues to use the same selected executor.
    """
    if adapter.width!=m.d_model or m.route_geometry!="c2_invariant":
        raise ValueError("source model geometry")
    if getattr(m,"route_probe_action",None) is not None:
        raise ValueError("cannot combine probe hook with new adapter")
    if "select_source_experts" in m.__dict__:
        raise ValueError("instance selector already overridden")
    def bound(self,x,h):return select(self,x,h,adapter)
    m.select_source_experts=MethodType(bound,m)
    try:yield adapter
    finally:
        delattr(m,"select_source_experts")

@torch.no_grad()
def zero_parity(m,adapter,x,h):
    """Actual source same-step parity on declared probe, before training."""
    if bool((adapter.weight!=0).any()):raise ValueError("zero residual required")
    base=m.step(x,h,train_sign=False)
    with attach(m,adapter):other=m.step(x,h,train_sign=False)
    def same(a,b):
        return (a.shape==b.shape and a.dtype==b.dtype and
                torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)))
    if len(base)!=len(other) or not all(same(a,b) for a,b in zip(base,other)):
        raise ValueError("native zero-residual step changed")
    return True
