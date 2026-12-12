"""Source-owned fixed-cut differentiable replay; no derivative of selector.
Original Leech-LILA: Anatolii Kornienko. DASHI residual extension,
SubQ-inspired, not proprietary SSA. Estimates are not FP certificates.
"""
from contextlib import contextmanager
import math
import torch
from models.x369_fibre_attention import pull_query,read_values,visible_mask
from models.x369_fibre_tree import RadixFibreTree

def fixed_cut(module,x,p,indices):
    # Re-gather from the live differentiable source, not detached leaves.
    X=x.index_select(1,torch.as_tensor(indices,device=x.device,dtype=torch.long))
    scores=(p@X[:,None].transpose(-2,-1))*module.scale
    return read_values(module,scores.softmax(-1),X)

class SparseCredit:
    def __init__(self,max_nodes,tolerance,mass):
        if not math.isfinite(mass) or not 0<=mass<1:raise ValueError("credit mass")
        self.tree=RadixFibreTree(max_nodes,tolerance)
        self.mass=mass;self.max_mass=0.;self.dense_mask_sites=0;self.replayed_sites=0
    def forward(self,module,x,past,use_cache,mask):
        if past is not None or use_cache or module.training:
            raise ValueError("fixed-cut credit requires uncached eval-mode source")
        if x.ndim!=3 or x.shape[1]<1 or x.shape[1]>module.causal_mask.shape[-1]:
            raise ValueError("source extent")
        p=pull_query(module,x)
        if mask is not None:
            allowed=visible_mask(module,x.shape[1],0,mask,x.device)
            scores=(p@x[:,None].transpose(-2,-1))*module.scale
            self.dense_mask_sites+=x.shape[1]**2
            return read_values(module,scores.masked_fill(~allowed,float("-inf")).softmax(-1),x),None
        state=None;out=[]
        D=x.shape[-1]
        with torch.no_grad():
            dtype=torch.float64 if x.dtype==torch.float64 else torch.float32
            projection=module.qkv.weight[2*D:].to(dtype).norm()*module.out.weight.to(dtype).norm()
        for i in range(x.shape[1]):
            with torch.no_grad():
                z=x[:,i:i+1].detach()
                indices,mass,fallback=self.tree._query(module,z,state,projection,credit_mass=self.mass)
                state=self.tree.append(z,state)
                self.max_mass=max(self.max_mass,mass)
            self.replayed_sites+=len(indices)
            out.append(fixed_cut(module,x,p[:,:,i:i+1],indices))
        return torch.cat(out,1),None
    def receipt(self):
        return dict(**self.tree.receipt(),max_omitted_mass_estimate=self.max_mass,
            credit_mass_tolerance=self.mass,replayed_sites=self.replayed_sites,
            dense_mask_sites=self.dense_mask_sites,fixed_selector_derivative=True,
            whole_network_credit_certified=False)

@contextmanager
def attach_sparse_credit(model,max_nodes,tolerance,mass):
    if model.training or model.cfg.attention_mode!="fibre":
        raise ValueError("explicit eval-mode fibre source required")
    installed=[];owners=[]
    try:
        for b in model.blocks:
            a=b.attn
            if any(hasattr(a,k) for k in ("_sparse_credit_owner","_rank_fibre_owner","_fibre_tree_owner")):
                raise ValueError("existing attention owner")
            o=SparseCredit(max_nodes,tolerance,mass)
            a._sparse_credit_owner=o;installed.append(a);owners.append(o)
        yield owners
    finally:
        for a in installed:delattr(a,"_sparse_credit_owner")
