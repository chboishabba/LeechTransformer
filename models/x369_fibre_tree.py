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


# A real ternary carry forest over the SAME retained activation source.
# The original flat FibreTree remains the comparison control.
@dataclass(frozen=True)
class RadixNode:
    height: int
    count: int
    mean: torch.Tensor
    radius: torch.Tensor
    children: tuple

@dataclass(frozen=True)
class RadixState:
    roots: tuple
    length: int
    max_norm: torch.Tensor
    fibre_tree_state=True
    radix_fibre_state=True

def _radix_dtype(x):
    return torch.float64 if x.dtype==torch.float64 else torch.float32

def _radix_norm(x):
    return torch.linalg.vector_norm(x.to(_radix_dtype(x)),dim=-1)

def _radix_leaf(x):
    # A new immutable packet, never a view into a mutable candidate prefix.
    y=x.detach().clone()
    return RadixNode(0,1,y,_radix_norm(y).new_zeros(y.shape[:2]),())

def _radix_merge(children):
    a,b,c=children
    if a.height!=b.height or b.height!=c.height:raise ValueError("radix carry")
    mean=(a.mean+b.mean+c.mean)/3.
    # Exact-real enclosing radius; native arithmetic is an estimate.
    radius=torch.stack([_radix_norm(z.mean-mean)+z.radius for z in children]).amax(0)
    return RadixNode(a.height+1,a.count+b.count+c.count,mean,radius,children)

def _radix_leaves(node):
    if not node.children:
        yield node.mean
    else:
        for child in node.children:yield from _radix_leaves(child)

def radix_state_tensors(state):
    def walk(node):
        yield node.mean
        yield node.radius
        for child in node.children:yield from walk(child)
    return (state.max_norm,)+tuple(t for r in state.roots for t in walk(r))

class RadixFibreTree:
    """Query-directed original-softmax cut over an append-only ternary forest.

    Every historical leaf remains available. A capped search pays actual
    selected logits and bounds all omitted disjoint cylinders. Unpaid caps
    fall back to the exact original source; never silently truncate history.
    Root scans are logarithmic, and the worst case including fallback is
    quadratic prefill. Estimates are NOT directed-rounding certificates.
    Frozen source only; no gradient, training or full-model error claim.
    """
    def __init__(self,max_nodes,tolerance):
        if type(max_nodes) is not int or max_nodes<1 or not math.isfinite(tolerance) or tolerance<0:
            raise ValueError("radix fibre policy")
        self.max_nodes=max_nodes;self.tolerance=tolerance
        self.queries=self.original_sites=self.bound_nodes=self.merges=0
        self.candidate_sites=self.accepted_sites=self.fallback_sites=0
        self.fallbacks=self.mask_fallbacks=self.cap_hits=self.sync_reads=0
        self.max_frontier=0;self.max_accepted_envelope=0.
    def append(self,x,past):
        if past is not None and not isinstance(past,RadixState):raise ValueError("radix state")
        if x.ndim!=3 or x.shape[1]!=1:raise ValueError("single radix packet")
        roots=[] if past is None else list(past.roots)
        z=_radix_leaf(x);roots.append(z)
        while len(roots)>=3 and roots[-1].height==roots[-2].height==roots[-3].height:
            roots[-3:]=[_radix_merge(tuple(roots[-3:]))];self.merges+=1
        m=_radix_norm(z.mean).amax()
        if past is not None:m=torch.maximum(m,past.max_norm)
        return RadixState(tuple(roots),1+(0 if past is None else past.length),m)
    def _full(self,past,x):
        if past is None:return x
        return torch.cat([z for r in past.roots for z in _radix_leaves(r)]+[x],1)
    def _query(self,module,x,past,projection,*,credit_mass=None):
        n=0 if past is None else past.length
        self.queries+=1;self.original_sites+=n+1
        p=pull_query(module,x)
        def score(z):
            return (p@z[:,None].transpose(-2,-1))*module.scale
        current=score(x);sites=[x];scores=[current]
        self.candidate_sites+=1
        if past is None:
            self.accepted_sites+=1
            if credit_mass is not None:return [0],0.,False
            return read_values(module,current.softmax(-1),x)
        dtype=_radix_dtype(p);qnorm=_radix_norm(p)
        magnitude=torch.maximum(_radix_norm(x).amax(),past.max_norm)*projection
        frontier=[];used=0;indices=[n]
        def fallback(cap=False):
            self.fallbacks+=1;self.fallback_sites+=n+1
            self.cap_hits+=int(cap)
            if credit_mass is not None:return list(range(n+1)),0.,True
            X=self._full(past,x)
            return read_values(module,score(X).softmax(-1),X)
        def offer(node,start):
            nonlocal used
            upper=score(node.mean).to(dtype)+qnorm.unsqueeze(-1)*node.radius[:,None,None,:]*module.scale+math.log(node.count)
            priority=float(upper.amax());self.sync_reads+=1
            self.bound_nodes+=1;used+=1
            if not math.isfinite(priority):return False
            frontier.append((node,upper,priority,start))
            self.max_frontier=max(self.max_frontier,len(frontier))
            return True
        # A root scan is explicitly charged. No per-site index or sort.
        if len(past.roots)>self.max_nodes:return fallback(True)
        start=0
        for root in past.roots:
            if not offer(root,start):return fallback()
            start+=root.count
        while True:
            if not frontier:
                envelope=0.;mass=0.
            else:
                logA=torch.logsumexp(torch.cat(scores,-1).to(dtype),-1,keepdim=True)
                logU=torch.logsumexp(torch.stack([e[1] for e in frontier],0),0)
                eps=torch.sigmoid(logU-logA)
                envelope=float((2*magnitude*eps).amax());self.sync_reads+=1
                mass=float(eps.amax()) if credit_mass is not None else 0.
                self.sync_reads+=int(credit_mass is not None)
            if math.isfinite(envelope) and envelope<=self.tolerance and (credit_mass is None or mass<=credit_mass):
                self.accepted_sites+=len(sites)
                self.max_accepted_envelope=max(self.max_accepted_envelope,envelope)
                if credit_mass is not None:return indices,mass,False
                X=torch.cat(sites,1);a=torch.cat(scores,-1).softmax(-1)
                return read_values(module,a,X)
            if not math.isfinite(envelope):return fallback()
            # Priorities were computed only on visited cylinder summaries.
            # Ties preserve insertion order, not an unrecorded random choice.
            j=max(range(len(frontier)),key=lambda i:frontier[i][2])
            node,_,_,start=frontier.pop(j)
            if node.children:
                if used+len(node.children)>self.max_nodes:return fallback(True)
                for child in node.children:
                    if not offer(child,start):return fallback()
                    start+=child.count
            else:
                sites.append(node.mean);scores.append(score(node.mean))
                indices.append(start)
                self.candidate_sites+=1
    def forward(self,module,x,past,mask):
        if module.training or torch.is_grad_enabled():raise ValueError("frozen radix inference only")
        if past is not None and not isinstance(past,RadixState):raise ValueError("radix state")
        n=0 if past is None else past.length;T=x.shape[1]
        if T<1 or (mask is None and n+T>module.causal_mask.shape[-1]):raise ValueError("radix segment capacity")
        if mask is not None:
            # Arbitrary masks have their own full-source consumer.
            X=self._full(past,x)
            allowed=visible_mask(module,T,n,mask,x.device)
            s=(pull_query(module,x)@X[:,None].transpose(-2,-1))*module.scale
            self.mask_fallbacks+=1;self.queries+=T
            self.original_sites+=T*(n+T);self.fallback_sites+=T*(n+T)
            state=past
            for i in range(T):state=self.append(x[:,i:i+1],state)
            return read_values(module,s.masked_fill(~allowed,float("-inf")).softmax(-1),X),state
        D=x.shape[-1]
        Wv=module.qkv.weight[2*D:].to(_radix_dtype(x))
        Wo=module.out.weight.to(_radix_dtype(x))
        projection=Wv.norm()*Wo.norm()
        outputs=[];state=past
        for i in range(T):
            z=x[:,i:i+1]
            outputs.append(self._query(module,z,state,projection))
            state=self.append(z,state)
        return torch.cat(outputs,1),state
    def receipt(self):
        return dict(queries=self.queries,original_sites=self.original_sites,
            bound_nodes=self.bound_nodes,merges=self.merges,candidate_sites=self.candidate_sites,
            accepted_sites=self.accepted_sites,fallback_sites=self.fallback_sites,
            fallbacks=self.fallbacks,mask_fallbacks=self.mask_fallbacks,cap_hits=self.cap_hits,
            host_scalar_reads=self.sync_reads,peak_frontier=self.max_frontier,
            max_accepted_real_envelope_estimate=self.max_accepted_envelope,
            max_nodes_per_query=self.max_nodes,output_tolerance=self.tolerance,
            native_rounding_certified=False,fine_fibres_retained=True,
            worst_case_quadratic=True)

@contextmanager
def attach_radix_tree(model,max_nodes,tolerance):
    if model.training or model.cfg.attention_mode!="fibre":raise ValueError("fibre source required")
    owners=[];installed=[]
    try:
        for b in model.blocks:
            a=b.attn
            if hasattr(a,"_fibre_tree_owner") or hasattr(a,"_rank_fibre_owner"):
                raise ValueError("existing fibre owner")
            o=RadixFibreTree(max_nodes,tolerance)
            a._fibre_tree_owner=o;owners.append(o);installed.append(a)
        yield owners
    finally:
        for a in installed:delattr(a,"_fibre_tree_owner")
