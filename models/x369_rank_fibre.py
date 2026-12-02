"""Frozen native joint-K/V row-space assay, not an exact rank claim.
Fit a shared generating subspace from original learned projection
rows, with signed complement measured (not silently called zero).
Original Leech-LILA Kornienko; latent attention absorption prior art
MLA; DASHI consumer-relative coarse/fine geometry.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import math,time
import torch
from torch.nn import functional as F
from models.x369_fibre_attention import (FibreState,attention_mode,
    pull_query,metric_query,visible_mask,projected_output,state_bytes,read_values)
from scripts.x369_geometric_learning import kwargs

@torch.no_grad()
def fit_basis(W,rank):
    if W.ndim!=2 or not 1<=rank<=W.shape[1] or W.dtype not in (torch.float32,torch.float64):
        raise ValueError("native rank scope")
    D=W.shape[1]
    if rank==D:return torch.eye(D,device=W.device,dtype=W.dtype)
    # Greedy residual-row pivot with two reorthogonalization passes.
    # Native tensor indexing; no SVD/CPU solver fallback. Zero residual
    # directions retain zero columns; report effective nonzero count.
    scale=W.norm().clamp_min(torch.finfo(W.dtype).tiny)
    R=W.clone();rows=[]
    for _ in range(rank):
        v=R.index_select(0,R.square().sum(-1).argmax().reshape(1)).squeeze(0)
        if rows:
            U=torch.stack(rows)
            for _ in range(2):v=v-(U@v)@U
        n=v.norm();floor=scale*torch.finfo(W.dtype).eps
        v=torch.where(n>floor,v/n.clamp_min(torch.finfo(W.dtype).tiny),torch.zeros_like(v))
        rows.append(v)
        R=R-(R@v).unsqueeze(-1)*v
    return torch.stack(rows)

class RankFibre:
    def __init__(self,module,rank):
        self.D=module.qkv.weight.shape[1];self.rank=rank
        W=module.qkv.weight[self.D:].detach()
        self.U=fit_basis(W,rank)
        self.K,self.V=(W@self.U.T).split(self.D,0)
        self.K=self.K.contiguous();self.V=self.V.contiguous()
        residual=W-torch.cat((self.K,self.V),0)@self.U
        self.residual_norm=float(residual.norm())
        self.relative_residual=self.residual_norm/max(float(W.norm()),1e-30)
        self.effective=int((self.U.norm(dim=-1)>.5).sum())
        diag=self.U.square().sum(-1)
        self.orthogonality=float((self.U@self.U.T-torch.diag(diag)).abs().max())
    def forward(self,module,x,past,use_cache,mask):
        if module.training or torch.is_grad_enabled():raise ValueError("frozen rank assay only")
        if past is not None and (not use_cache or not isinstance(past,FibreState) or past.x.shape[-1]!=self.rank):
            raise ValueError("rank-specific fibre boundary")
        z=x@self.U.T;n=0 if past is None else past.x.shape[1]
        Z=z if past is None else torch.cat((past.x,z),1)
        H=module.n_heads;d=module.head_dim;T=x.shape[1]
        scores=(pull_query(module,x,self.K)@Z[:,None].transpose(-2,-1))*module.scale
        a=F.softmax(scores.masked_fill(~visible_mask(module,T,n,mask,x.device),float("-inf")),dim=-1)
        y=torch.matmul(a@Z[:,None],self.V.reshape(H,d,self.rank).transpose(-1,-2).contiguous().unsqueeze(0))
        if module.qkv.bias is not None:y=y+a.sum(-1,keepdim=True)*module.qkv.bias[2*self.D:].reshape(1,H,1,d)
        return projected_output(module,y),FibreState(Z) if use_cache else None
    def receipt(self):
        return dict(rank=self.rank,nonzero_basis_rows=self.effective,source_width=self.D,
            joint_projection_residual_frobenius=self.residual_norm,
            joint_projection_relative_residual=self.relative_residual,
            off_diagonal_gram_max=self.orthogonality,
            extra_parameter_bytes=sum(t.numel()*t.element_size() for t in (self.U,self.K,self.V)),
            exact_rank_certified=False,retained_fine_residual=False)

@dataclass(frozen=True)
class RankResidualState:
    # Original signed source bytes are authority; the coarse chart
    # and consumer-radius fields are independently derived.
    x: torch.Tensor
    z: torch.Tensor
    key_radius: torch.Tensor    # B,H,N, head 24D blocks
    value_radius: torch.Tensor  # B,H,N
    value_norm: torch.Tensor    # B,H,N, coarse value without bias
    rank_residual_state=True

def output_envelope(weights,delta,epsilon,value_norm,y_norm):
    """Exact-real quotient bound, evaluated numerically as an estimate.
    For each site, score error <= delta, value error <= epsilon.
    Reopened sites have both zero. The common value bias cancels.
    """
    upper=delta.exp()
    lower=(weights*(-delta).exp()).sum(-1)
    defect=(weights*(torch.expm1(delta)*(value_norm+y_norm)+upper*epsilon)).sum(-1)
    return defect/lower.clamp_min(torch.finfo(lower.dtype).tiny)

class SelectiveRankFibre(RankFibre):
    """Original source retained. Use *both* signed score and value
    defects, query-specific metric and softmax mass, not ambient radius.
    One batched indexed reopen; full original fallback on unpaid bound.
    No native rounding certificate, no global model error certificate.
    """
    def __init__(self,module,rank,tolerance,fraction):
        super().__init__(module,rank)
        if not math.isfinite(tolerance) or tolerance<0 or not math.isfinite(fraction) or not 0<=fraction<=1:
            raise ValueError("selective fibre policy")
        self.tolerance=tolerance;self.fraction=fraction
        self.calls=self.admitted=self.fallbacks=self.original_sites=self.reopened_sites=0
        self.max_accepted_envelope=0.;self.max_active_bytes=0;self.max_retained_bytes=0
        self.max_candidate_envelope=0.;self.nonfinite_envelopes=0
        self.out_norm=float(module.out.weight.detach().float().norm())
    def append(self,module,x,past):
        z=x@self.U.T;residual=x-z@self.U
        B,T,D=x.shape;H=module.n_heads;d=module.head_dim
        W=module.qkv.weight
        # Only consumer norms retained, not derived historical K/V.
        kr=F.linear(residual,W[D:2*D]).reshape(B,T,H,-1,24).float().norm(dim=-1).permute(0,2,1,3)
        vr=F.linear(residual,W[2*D:]).reshape(B,T,H,d).float().norm(dim=-1).transpose(1,2)
        vn=F.linear(z,self.V).reshape(B,T,H,d).float().norm(dim=-1).transpose(1,2)
        if past is None:q=RankResidualState(x,z,kr,vr,vn)
        else:
            if not isinstance(past,RankResidualState) or past.z.shape[-1]!=self.rank:raise ValueError("retained rank fibre state")
            q=RankResidualState(torch.cat((past.x,x),1),torch.cat((past.z,z),1),
                torch.cat((past.key_radius,kr),2),torch.cat((past.value_radius,vr),2),torch.cat((past.value_norm,vn),2))
        retained=state_bytes(q);fine=q.x.numel()*q.x.element_size()
        self.max_active_bytes=max(self.max_active_bytes,retained-fine)
        self.max_retained_bytes=max(self.max_retained_bytes,retained)
        return q
    def forward(self,module,x,past,use_cache,mask):
        if module.training or torch.is_grad_enabled():raise ValueError("frozen rank assay only")
        if past is not None and not use_cache:raise ValueError("rank cache required")
        state=self.append(module,x,past);B,T,D=x.shape;H=module.n_heads;d=module.head_dim
        n=0 if past is None else past.x.shape[1];N=n+T
        allowed=visible_mask(module,T,n,mask,x.device)
        q=metric_query(module,x);p=torch.matmul(q,module.qkv.weight[D:2*D].reshape(1,H,d,D))
        def original():
            s=(p@state.x[:,None].transpose(-2,-1))*module.scale
            return read_values(module,s.masked_fill(~allowed,float("-inf")).softmax(-1),state.x)
        # Do not approximate arbitrary mask or prefill; exact original
        # direct fibre consumer remains authoritative.
        if T!=1 or mask is not None:
            return original(),state if use_cache else None
        self.calls+=1;self.original_sites+=N
        def fallback():
            self.fallbacks+=1;self.reopened_sites+=N
            return original(),state if use_cache else None
        coarse_p=torch.matmul(q,self.K.reshape(1,H,d,self.rank))
        scores=(coarse_p@state.z[:,None].transpose(-2,-1))*module.scale
        # q is already pulled through the actual numerical Leech metric.
        # Sum local 24D Cauchy bounds, preserving independent head lanes.
        qrad=q.float().reshape(B,H,1,-1,24).norm(dim=-1)
        delta=(qrad@state.key_radius.transpose(-2,-1))*module.scale
        eps=state.value_radius.unsqueeze(-2);vn=state.value_norm.unsqueeze(-2)
        a=scores.softmax(-1).float()
        if not all(bool(torch.isfinite(v).all()) for v in (delta,eps,vn,a)):return fallback()
        # Softmax mass times uncertainty, not largest ambient residual.
        # Clamp only the ranking surrogate, never the acceptance bound.
        impact=a*(2*vn.amax(-1,keepdim=True)*torch.expm1(delta.clamp(max=40))+delta.clamp(max=40).exp()*eps)
        k=min(n,math.ceil(n*self.fraction))
        selected=torch.topk(impact[...,:n].amax(dim=(0,1,2)),k,sorted=False).indices if k else torch.empty(0,device=x.device,dtype=torch.long)
        selected=torch.cat((selected,torch.tensor([N-1],device=x.device))).sort().values
        fine=state.x.index_select(1,selected);Z=state.z.index_select(1,selected)
        idx=selected.reshape(1,1,1,-1).expand(B,H,1,-1)
        # Pay exact selected score and signed value complement without
        # materializing *any* historical K/V tensor.
        exact=(p@fine[:,None].transpose(-2,-1))*module.scale
        scores=scores.scatter(-1,idx,exact)
        delta=delta.scatter(-1,idx,0.);eps=eps.scatter(-1,idx,0.)
        a=scores.softmax(-1)
        y=torch.matmul(a@state.z[:,None],self.V.reshape(H,d,self.rank).transpose(-1,-2).contiguous().unsqueeze(0))
        correction=a.gather(-1,idx)@(fine-Z@self.U)[:,None]
        y=y+torch.matmul(correction,module.qkv.weight[2*D:].reshape(H,d,D).transpose(-1,-2).contiguous().unsqueeze(0))
        # Center around actual approximate output to bound quotient
        # defect. Combine independent head bounds by Euclidean norm.
        bound=output_envelope(a.float(),delta,eps,vn,y.float().norm(dim=-1,keepdim=True))
        envelope=float(bound.norm(dim=1).max())*self.out_norm
        if not math.isfinite(envelope):
            self.nonfinite_envelopes+=1;return fallback()
        self.max_candidate_envelope=max(self.max_candidate_envelope,envelope)
        if envelope>self.tolerance:return fallback()
        self.admitted+=1;self.reopened_sites+=selected.numel()
        self.max_accepted_envelope=max(self.max_accepted_envelope,envelope)
        if module.qkv.bias is not None:y=y+a.sum(-1,keepdim=True)*module.qkv.bias[2*D:].reshape(1,H,1,d)
        return projected_output(module,y),state if use_cache else None
    def receipt(self):
        q=super().receipt()
        return dict(q,retained_fine_residual=True,selective=True,local_output_tolerance=self.tolerance,
            requested_reopen_fraction=self.fraction,calls=self.calls,admitted=self.admitted,
            full_fallbacks=self.fallbacks,original_sites=self.original_sites,reopened_sites=self.reopened_sites,
            max_accepted_real_envelope_estimate=self.max_accepted_envelope,max_candidate_real_envelope_estimate=self.max_candidate_envelope,
            nonfinite_envelopes=self.nonfinite_envelopes,peak_coarse_and_bound_bytes=self.max_active_bytes,
            peak_total_retained_state_bytes=self.max_retained_bytes,native_rounding_certified=False,
            fine_resident_on_source_device=True)

@contextmanager
def attach_rank(model,rank,selective=None):
    if model.training or model.cfg.attention_mode!="fibre":raise ValueError("frozen fibre model")
    owners=[];installed=[]
    try:
        for b in model.blocks:
            a=b.attn
            if hasattr(a,"_rank_fibre_owner") or hasattr(a,"_fibre_tree_owner"):raise ValueError("existing fibre owner")
            o=RankFibre(a,rank) if selective is None else SelectiveRankFibre(a,rank,*selective);a._rank_fibre_owner=o;installed.append(a);owners.append(o)
        yield owners
    finally:
        for a in installed:delattr(a,"_rank_fibre_owner")

@torch.no_grad()
def rank_assay(model,ids,rank,block,selective=None):
    T=ids.shape[1]-1;device=ids.device
    if ids.ndim!=2 or ids.shape[0]!=1 or not 1<=block<T<=64 or not 1<=rank<=model.cfg.d_model:
        raise ValueError("bounded rank assay")
    previous=model.cfg.attention_mode
    def sync():
        if device.type=="cuda":torch.cuda.synchronize(device)
    def run():
        p=h=None;zs=[];peak=0
        sync();tic=time.perf_counter()
        if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
        for start,end in [(0,block)]+[(i,i+1) for i in range(block,T)]:
            q=model(ids[:,start:end],use_cache=True,past_key_values=p,past_expert_histories=h,
                return_expert_histories=True,**kwargs(model))
            p,h=q[3],q[4];zs.append(q[0]);peak=max(peak,sum(state_bytes(v) for v in p))
        sync();secs=time.perf_counter()-tic
        gpu_peak=None if device.type!="cuda" else torch.cuda.max_memory_allocated(device)
        z=torch.cat(zs,1)
        if not bool(torch.isfinite(z).all()):raise ValueError("rank assay nonfinite")
        return z,dict(seconds=secs,tokens_per_second=T/max(secs,1e-12),logical_attention_bytes=peak,
            peak_gpu_bytes=gpu_peak,ce_nats=float(F.cross_entropy(z.flatten(0,1),ids[:,1:].flatten())))
    try:
        attention_mode(model,"fibre");ref,base=run()
        sync();tic=time.perf_counter()
        with attach_rank(model,rank,selective) as owners:
            sync();fit_seconds=time.perf_counter()-tic
            z,trial=run();layers=[o.receipt() for o in owners]
        return dict(rank=rank,target_tokens=T,reference=base,trial=trial,fit_seconds=fit_seconds,
            layers=layers,extra_parameter_bytes=sum(v["extra_parameter_bytes"] for v in layers),
            max_logit_abs_delta=float((z-ref).abs().max()),
            matching_top1=int((z.argmax(-1)==ref.argmax(-1)).sum()),same_teacher_forced_tokens=True,
            fit_from_weights_only=True,order_rotated=False,approximation=True,selective_policy=selective,release_admitted=False)
    finally:attention_mode(model,previous)
