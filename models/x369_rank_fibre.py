"""Frozen native joint-K/V row-space assay, not an exact rank claim.
Fit a shared generating subspace from original learned projection
rows, with signed complement measured (not silently called zero).
Original Leech-LILA Kornienko; latent attention absorption prior art
MLA; DASHI consumer-relative coarse/fine geometry.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import time
import torch
from torch.nn import functional as F
from models.x369_fibre_attention import (FibreState,attention_mode,
    pull_query,visible_mask,projected_output,state_bytes)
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

@contextmanager
def attach_rank(model,rank):
    if model.training or model.cfg.attention_mode!="fibre":raise ValueError("frozen fibre model")
    owners=[];installed=[]
    try:
        for b in model.blocks:
            a=b.attn
            if hasattr(a,"_rank_fibre_owner") or hasattr(a,"_fibre_tree_owner"):raise ValueError("existing fibre owner")
            o=RankFibre(a,rank);a._rank_fibre_owner=o;installed.append(a);owners.append(o)
        yield owners
    finally:
        for a in installed:delattr(a,"_rank_fibre_owner")

@torch.no_grad()
def rank_assay(model,ids,rank,block):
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
        with attach_rank(model,rank) as owners:
            sync();fit_seconds=time.perf_counter()-tic
            z,trial=run();layers=[o.receipt() for o in owners]
        return dict(rank=rank,target_tokens=T,reference=base,trial=trial,fit_seconds=fit_seconds,
            layers=layers,extra_parameter_bytes=sum(v["extra_parameter_bytes"] for v in layers),
            max_logit_abs_delta=float((z-ref).abs().max()),
            matching_top1=int((z.argmax(-1)==ref.argmax(-1)).sum()),same_teacher_forced_tokens=True,
            fit_from_weights_only=True,order_rotated=False,approximation=True,release_admitted=False)
    finally:attention_mode(model,previous)
