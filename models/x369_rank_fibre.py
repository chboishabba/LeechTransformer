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
    pull_query,metric_query,visible_mask,projected_output,state_bytes,state_tensors,read_values)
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
class ColdFineSource:
    """Immutable chronological exact logical tensor bytes on host.
    Host operations are indexing/copies only, never neural arithmetic.
    This is the uncompressed cold-store control; no codec ratio claimed.
    """
    chunks: tuple
    def append(self,x):
        if self.chunks and (x.shape[0]!=self.chunks[0].shape[0] or x.shape[2]!=self.chunks[0].shape[2] or x.dtype!=self.chunks[0].dtype):
            raise ValueError("cold source layout")
        return ColdFineSource(self.chunks+(x.detach().to("cpu",copy=True).contiguous(),))
    def gather(self,indices,device):
        # One union transfer, then native head incidence reconstructed.
        if indices.ndim!=1 or indices.device.type!="cpu" or indices.dtype!=torch.long:
            raise ValueError("cold index layout")
        first=self.chunks[0];out=first.new_empty((first.shape[0],indices.numel(),first.shape[-1]))
        lo=0;covered=0
        for c in self.chunks:
            hi=lo+c.shape[1];pos=((indices>=lo)&(indices<hi)).nonzero().flatten()
            if pos.numel():
                out.index_copy_(1,pos,c.index_select(1,indices.index_select(0,pos)-lo))
                covered+=pos.numel()
            lo=hi
        if covered!=indices.numel():raise ValueError("cold source address")
        return out.to(device)
    def full(self,device):
        return torch.cat(self.chunks,1).to(device)

@dataclass(frozen=True)
class RankResidualState:
    # Original signed source bytes are authority; the coarse chart
    # and consumer-radius fields are independently derived.
    x: torch.Tensor | ColdFineSource
    z: torch.Tensor
    anchor: torch.Tensor       # B,1,D, common signed DC residual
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
    return defect/lower  # zero/underflow is unresolved, not a paid denominator

class SelectiveRankFibre(RankFibre):
    """Original source retained. Use *both* signed score and value
    defects, query-specific metric and softmax mass, not ambient radius.
    One batched indexed reopen; full original fallback on unpaid bound.
    No native rounding certificate, no global model error certificate.
    """
    def __init__(self,module,rank,tolerance,fraction):
        super().__init__(module,rank)
        self.cold=False;self.cold_written_bytes=0;self.cold_read_bytes=0;self.cold_read_calls=0
        if not math.isfinite(tolerance) or tolerance<0 or not math.isfinite(fraction) or not 0<=fraction<=1:
            raise ValueError("selective fibre policy")
        self.tolerance=tolerance;self.fraction=fraction
        self.calls=self.admitted=self.fallbacks=self.original_sites=self.reopened_sites=0
        self.max_accepted_envelope=0.;self.max_active_bytes=0;self.max_retained_bytes=0
        self.max_candidate_envelope=0.;self.nonfinite_envelopes=0
        self.original_head_sites=0;self.reopened_head_sites=0;self.exact_head_fallbacks=0
        self.candidate_head_sites=0;self.fallback_head_sites=0
        self.out_norm=float(module.out.weight.detach().float().norm())
    def append(self,module,x,past):
        z=x@self.U.T;residual=x-z@self.U
        # A fixed common residual is invisible to softmax scores;
        # value readout receives it once. Use only first observed
        # chunk to fit the anchor. Never refit a cached prefix.
        anchor=residual.mean(1,keepdim=True) if past is None else past.anchor
        residual=residual-anchor
        B,T,D=x.shape;H=module.n_heads;d=module.head_dim
        W=module.qkv.weight
        # Only consumer norms retained, not derived historical K/V.
        kr=F.linear(residual,W[D:2*D]).reshape(B,T,H,-1,24).float().norm(dim=-1).permute(0,2,1,3)
        vr=F.linear(residual,W[2*D:]).reshape(B,T,H,d).float().norm(dim=-1).transpose(1,2)
        vn=F.linear(z,self.V).reshape(B,T,H,d).float().norm(dim=-1).transpose(1,2)
        if self.cold:
            fine=(ColdFineSource(()) if past is None else past.x).append(x)
            self.cold_written_bytes+=x.numel()*x.element_size()
        else:fine=x if past is None else torch.cat((past.x,x),1)
        if past is None:q=RankResidualState(fine,z,anchor,kr,vr,vn)
        else:
            if not isinstance(past,RankResidualState) or past.z.shape[-1]!=self.rank:raise ValueError("retained rank fibre state")
            q=RankResidualState(fine,torch.cat((past.z,z),1),anchor,
                torch.cat((past.key_radius,kr),2),torch.cat((past.value_radius,vr),2),torch.cat((past.value_norm,vn),2))
        retained=state_bytes(q);fine=sum(v.numel()*v.element_size() for v in q.x.chunks) if self.cold else q.x.numel()*q.x.element_size()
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
        self.calls+=1;self.original_sites+=N;self.original_head_sites+=B*H*N
        def fallback():
            self.fallbacks+=1;self.reopened_sites+=N
            self.reopened_head_sites+=B*H*N;self.fallback_head_sites+=B*H*N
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
        # Independent head/query incidence, not a common all-head union.
        # Batch dimension also retains its own selected source addresses.
        idx=torch.topk(impact[...,:n],k,dim=-1,sorted=False).indices if k else torch.empty((B,H,1,0),device=x.device,dtype=torch.long)
        idx=torch.cat((idx,torch.full((B,H,1,1),N-1,device=x.device,dtype=torch.long)),-1).sort(-1).values
        def gather_sites(v):
            return torch.gather(v[:,None].expand(-1,H,-1,-1),2,idx.transpose(-1,-2).expand(-1,-1,-1,v.shape[-1]))
        fine=gather_sites(state.x);Z=gather_sites(state.z)
        self.candidate_head_sites+=B*H*(k+1)
        # Pay the common score gauge only once. The selected scores
        # use the same centered chart as the unopened projected sites.
        gauge=(p@state.anchor[:,None].transpose(-2,-1))*module.scale
        exact=(p@fine.transpose(-2,-1))*module.scale-gauge
        scores=scores.scatter(-1,idx,exact)
        delta=delta.scatter(-1,idx,0.);eps=eps.scatter(-1,idx,0.)
        a=scores.softmax(-1)
        Wv=module.qkv.weight[2*D:].reshape(H,d,D).transpose(-1,-2).contiguous().unsqueeze(0)
        y=torch.matmul(a@state.z[:,None],self.V.reshape(H,d,self.rank).transpose(-1,-2).contiguous().unsqueeze(0))
        correction=a.gather(-1,idx)@(fine-Z@self.U-state.anchor[:,None])
        y=y+torch.matmul(correction,Wv)
        bound=output_envelope(a.float(),delta,eps,vn,y.float().norm(dim=-1,keepdim=True))
        envelope=float(bound.norm(dim=1).max())*self.out_norm
        if not math.isfinite(envelope):
            self.nonfinite_envelopes+=1;return fallback()
        self.max_candidate_envelope=max(self.max_candidate_envelope,envelope)
        # Charge each head independently. Pay largest unpaid head
        # defects until the remaining global Euclidean budget fits.
        # This is a sufficient estimated envelope, not a proof that
        # the chosen number of heads is optimal for the actual error.
        failed=torch.empty(0,dtype=torch.long,device=x.device)
        if envelope>self.tolerance:
            b=bound.amax(dim=(0,2))
            ordered,heads=b.sort(descending=True)
            # Reverse sum avoids cancellation of total minus prefix.
            tails=ordered.flip(0).square().cumsum(0).flip(0)
            remaining=torch.cat((tails[1:],tails.new_zeros(1))).sqrt()*self.out_norm
            count=int((remaining>self.tolerance).sum())+1
            failed=heads[:count]
            bound=bound.index_fill(1,failed,0.)
            envelope=float(bound.norm(dim=1).max())*self.out_norm
            if not math.isfinite(envelope) or envelope>self.tolerance:return fallback()
        # Restore the common signed DC value for every head. Exact
        # fine heads instead use the original uncentered consumer.
        y=y+torch.matmul(state.anchor[:,None],Wv)
        if failed.numel():
            s=(p.index_select(1,failed)@state.x[:,None].transpose(-2,-1))*module.scale
            w=s.softmax(-1)
            exact_y=torch.matmul(w@state.x[:,None],Wv.index_select(1,failed))
            y=y.index_copy(1,failed,exact_y)
            self.exact_head_fallbacks+=failed.numel()
            self.fallback_head_sites+=B*failed.numel()*N
        self.admitted+=1
        self.reopened_head_sites+=B*((H-failed.numel())*(k+1)+failed.numel()*N)
        # Legacy site count: charge the union of final fine source
        # addresses, not a misleading sum of per-head sites.
        self.reopened_sites+=N if failed.numel() else idx.unique().numel()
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
            fine_resident_on_source_device=True,common_signed_dc_retained=True,
            original_head_sites=self.original_head_sites,reopened_head_sites=self.reopened_head_sites,
            candidate_head_sites=self.candidate_head_sites,fallback_head_sites=self.fallback_head_sites,
            exact_head_fallbacks=self.exact_head_fallbacks)

def planned_head_cut(weights,delta,epsilon,value_norm,budget,max_old,*,path=None):
    """A priori debt on the SAME source sites. Fix a coarse reference
    distribution before any reopening. Exact selected scores can
    change normalization, but both original and partially reopened
    mass are >= sum a exp(-delta). The partially reopened mean lies
    in the ball max(||vhat||+epsilon). Thus the unselected centered
    numerator is bounded by the following nonnegative debts.
    Descending debt gives minimum count for this sufficient scalar
    ledger, not minimum support for the true signed error.
    Returns ordered old indices and per-batch/head required counts.
    Current token always exact. Unpaid cap is marked -1.
    """
    lower=(weights*(-delta).exp()).sum(-1,keepdim=True)
    radius=(value_norm+epsilon).amax(-1,keepdim=True)
    debt=weights*(torch.expm1(delta)*(value_norm+radius)+delta.exp()*epsilon)
    debt=debt[...,:-1]
    old=debt.shape[-1];cap=min(old,max_old)
    ordered,idx=debt.sort(dim=-1,descending=True,stable=True)
    # Remaining debt for k=0..old, without cancellation.
    tails=torch.cat((ordered.flip(-1).cumsum(-1).flip(-1),weights.new_zeros((*weights.shape[:-1],1))),-1)
    limit=budget*lower
    valid=torch.isfinite(debt).all(-1)&torch.isfinite(lower.squeeze(-1))&(lower.squeeze(-1)>0)&torch.isfinite(radius.squeeze(-1))
    paid=tails[...,:cap+1]<=limit
    count=(~paid).sum(-1)
    count=torch.where(valid & (count<=cap),count,torch.full_like(count,-1))
    if path is not None:
        from models.x369_path_cut import path_candidate
        scores,z,coupling,site_cost,receipt=path
        if debt.shape[0]!=1 or debt.shape[2]!=1:raise ValueError("bounded path head layout")
        H=debt.shape[1]
        idx2,k2,stats=path_candidate(debt.reshape(H,old),limit.reshape(H),scores.reshape(H,old+1),z[0],idx.reshape(H,old),count.reshape(H),cap,coupling,site_cost)
        for key,value in stats.items():receipt[key]=receipt.get(key,0)+value
        return idx2.reshape_as(idx),k2.reshape_as(count)
    return idx,count

class BudgetedRankFibre(SelectiveRankFibre):
    """Demand-driven support, one original source per temporal site.
    Group heads by actual required support count. Unpaid heads skip
    speculative fine gathering and immediately use original action.
    Exact fine source remains device-resident; no storage claim.
    """
    def __init__(self,module,rank,tolerance,fraction,cold=False,path_policy=None):
        super().__init__(module,rank,tolerance,fraction)
        self.cold=bool(cold)
        self.path_policy=path_policy;self.path_stats={}
        if path_policy is not None and (len(path_policy)!=2 or not all(math.isfinite(v) and v>=0 for v in path_policy)):
            raise ValueError("path Hamiltonian policy")
        self.groups=0;self.planned_full_heads=0;self.postcheck_full_heads=0
        self.cold_union_sites=0;self.cold_candidate_old_requests=0;self.cold_current_native_sites=0
        self.zero_old_heads=0;self.query_head_sites=0
    def forward(self,module,x,past,use_cache,mask):
        if module.training or torch.is_grad_enabled():raise ValueError("frozen rank assay only")
        if past is not None and not use_cache:raise ValueError("rank cache required")
        state=self.append(module,x,past)
        B,T,D=x.shape;H=module.n_heads;d=module.head_dim
        n=0 if past is None else past.z.shape[1];N=n+T
        allowed=visible_mask(module,T,n,mask,x.device)
        q=metric_query(module,x)
        Wk=module.qkv.weight[D:2*D].reshape(1,H,d,D)
        Wv=module.qkv.weight[2*D:].reshape(H,d,D).transpose(-1,-2).contiguous().unsqueeze(0)
        bias=None if module.qkv.bias is None else module.qkv.bias[2*D:].reshape(1,H,1,d)
        full_source=None;opened=None;addresses=None
        def read_old(indices):
            if past is None or indices.numel()==0:raise ValueError("nonempty old source demand")
            fine=past.x.gather(indices.cpu(),x.device)
            self.cold_read_bytes+=fine.numel()*fine.element_size()
            self.cold_read_calls+=1
            return fine
        def original_source():
            nonlocal full_source
            if not self.cold:return state.x
            if full_source is None:
                # Current chunk is already native, never round-trip it.
                if not n:full_source=x
                elif opened is None:
                    old=past.x.full(x.device)
                    self.cold_read_bytes+=old.numel()*old.element_size()
                    self.cold_read_calls+=1
                    full_source=torch.cat((old,x),1)
                else:
                    # A failed postcheck can require full source after a
                    # partial cut. Pay only the missing old addresses.
                    missing=torch.ones(n,dtype=torch.bool,device=x.device)
                    missing.index_fill_(0,addresses,False)
                    missing=missing.nonzero(as_tuple=False).flatten()
                    old=x.new_empty((B,n,D))
                    old.index_copy_(1,addresses,opened)
                    if missing.numel():old.index_copy_(1,missing,read_old(missing))
                    full_source=torch.cat((old,x),1)
            return full_source
        def exact(heads):
            original=original_source()
            pulled=q.index_select(1,heads)@Wk.index_select(1,heads)
            s=(pulled@original[:,None].transpose(-2,-1))*module.scale
            w=s.masked_fill(~allowed,float("-inf")).softmax(-1)
            y=(w@original[:,None])@Wv.index_select(1,heads)
            if bias is not None:y=y+w.sum(-1,keepdim=True)*bias.index_select(1,heads)
            return y
        all_heads=torch.arange(H,device=x.device)
        if T!=1 or mask is not None or B!=1:
            return projected_output(module,exact(all_heads)),state if use_cache else None
        self.calls+=1;self.original_sites+=N;self.original_head_sites+=H*N
        K=self.K.reshape(1,H,d,self.rank)
        V=self.V.reshape(H,d,self.rank).transpose(-1,-2).contiguous().unsqueeze(0)
        s=((q@K)@state.z[:,None].transpose(-2,-1))*module.scale
        delta=(q.float().reshape(B,H,1,-1,24).norm(dim=-1)@state.key_radius.transpose(-2,-1))*module.scale
        eps=state.value_radius.unsqueeze(-2);vn=state.value_norm.unsqueeze(-2)
        a=s.softmax(-1).float()
        cap=min(n,math.ceil(n*self.fraction))
        # Independent equal head budgets imply the final Euclidean
        # output budget through the actual output operator's norm bound.
        budget=self.tolerance/(max(self.out_norm,1e-30)*math.sqrt(H))
        path=None if self.path_policy is None else (s,state.z,*self.path_policy,self.path_stats)
        order,counts=planned_head_cut(a,delta,eps,vn,budget,cap,path=path)
        # One host read of count indices. Group equal-size cuts to
        # avoid padded gather work and all-head support union.
        counts=counts.reshape(H).tolist();groups={}
        for h,k in enumerate(counts):groups.setdefault(k,[]).append(h)
        # Graph-native source memoization: union across all paid head
        # groups, but retain each consumer incidence separately.
        if self.cold:
            self.cold_candidate_old_requests+=sum(k for k in counts if k>=0)
            self.cold_current_native_sites+=sum(k>=0 for k in counts)
            if -1 in groups:
                # Known full head already pays the entire old source.
                # All paid groups reuse this exact same materialization.
                original_source()
            else:
                requests=[order[0,h,0,:k] for h,k in enumerate(counts) if k>0]
                if requests:
                    addresses=torch.cat(requests).unique(sorted=True)
                    opened=read_old(addresses)
                    self.cold_union_sites+=addresses.numel()
        result=x.new_empty((1,H,1,d));paid=[];union=[];full=[]
        for k,hs in groups.items():
            heads=torch.tensor(hs,device=x.device,dtype=torch.long)
            if k<0:
                self.planned_full_heads+=len(hs);full.extend(hs);continue
            self.groups+=1
            if k==0:self.zero_old_heads+=len(hs)
            idx=order.index_select(1,heads)[...,:k]
            idx=torch.cat((idx,torch.full((1,len(hs),1,1),N-1,device=x.device,dtype=torch.long)),-1).sort(-1).values
            def gather(v):
                return torch.gather(v[:,None].expand(-1,len(hs),-1,-1),2,idx.transpose(-1,-2).expand(-1,-1,-1,v.shape[-1]))
            if self.cold:
                if full_source is not None:fine=gather(full_source)
                elif k:
                    # Current endpoint is last in sorted original
                    # addresses; all old sites are in the shared union.
                    old_idx=idx[...,:k].reshape(-1)
                    loc=torch.searchsorted(addresses,old_idx)
                    old=opened.index_select(1,loc).reshape(1,len(hs),k,D)
                    fine=torch.cat((old,x[:,None].expand(-1,len(hs),-1,-1)),2)
                else:fine=x[:,None].expand(-1,len(hs),-1,-1)
            else:fine=gather(state.x)
            Z=gather(state.z)
            pulled=q.index_select(1,heads)@Wk.index_select(1,heads)
            gauge=(pulled@state.anchor[:,None].transpose(-2,-1))*module.scale
            scores=s.index_select(1,heads).scatter(-1,idx,(pulled@fine.transpose(-2,-1))*module.scale-gauge)
            dw=delta.index_select(1,heads).scatter(-1,idx,0.)
            ev=eps.index_select(1,heads).scatter(-1,idx,0.)
            w=scores.softmax(-1)
            v=(w@state.z[:,None])@V.index_select(1,heads)
            v=v+(w.gather(-1,idx)@(fine-Z@self.U-state.anchor[:,None]))@Wv.index_select(1,heads)
            self.candidate_head_sites+=len(hs)*(k+1)
            b=output_envelope(w.float(),dw,ev,vn.index_select(1,heads),v.float().norm(dim=-1,keepdim=True)).reshape(-1)
            # Actual recomputed normalized bound is still authoritative
            # for this estimated real admission. Numerical failures
            # reopen original head, never clip debt to force acceptance.
            ok=(torch.isfinite(b)&(b<=budget)).tolist()
            v=v+state.anchor[:,None]@Wv.index_select(1,heads)
            if bias is not None:v=v+w.sum(-1,keepdim=True)*bias.index_select(1,heads)
            result.index_copy_(1,heads,v)
            for j,(h,good) in enumerate(zip(hs,ok)):
                if good:
                    paid.append(float(b[j]));union.append(idx[:,j].reshape(-1))
                    self.reopened_head_sites+=k+1
                else:full.append(h);self.postcheck_full_heads+=1
        if full:
            heads=torch.tensor(full,device=x.device,dtype=torch.long)
            result.index_copy_(1,heads,exact(heads))
            self.exact_head_fallbacks+=len(full);self.fallback_head_sites+=len(full)*N
            self.reopened_head_sites+=len(full)*N
        self.reopened_sites+=N if full else torch.cat(union).unique().numel()
        self.admitted+=1;self.fallbacks+=int(len(full)==H)
        self.max_accepted_envelope=max(self.max_accepted_envelope,math.sqrt(sum(v*v for v in paid))*self.out_norm)
        return projected_output(module,result),state if use_cache else None
    def receipt(self):
        return dict(super().receipt(),adaptive_budget=True,grouped_head_calls=self.groups,
            planned_exact_heads=self.planned_full_heads,postcheck_exact_heads=self.postcheck_full_heads,
            zero_old_reopen_heads=self.zero_old_heads,
            actual_fine_head_work=self.candidate_head_sites+self.fallback_head_sites,
            fine_resident_on_source_device=not self.cold,cold_host_source=self.cold,
            cold_write_payload_bytes=self.cold_written_bytes,cold_read_payload_bytes=self.cold_read_bytes,
            cold_read_calls=self.cold_read_calls,cold_union_old_sites=self.cold_union_sites,
            cold_candidate_old_head_sites=self.cold_candidate_old_requests,cold_current_native_head_sites=self.cold_current_native_sites,
            path_hamiltonian_policy=self.path_policy,path_hamiltonian=self.path_stats,
            plan_scope="minimum count ledger; optional lower graph-energy paid candidate; not optimal true error")

@contextmanager
def attach_rank(model,rank,selective=None):
    if model.training or model.cfg.attention_mode!="fibre":raise ValueError("frozen fibre model")
    owners=[];installed=[]
    try:
        for b in model.blocks:
            a=b.attn
            if hasattr(a,"_rank_fibre_owner") or hasattr(a,"_fibre_tree_owner"):raise ValueError("existing fibre owner")
            o=RankFibre(a,rank) if selective is None else (BudgetedRankFibre(a,rank,*selective[:2],cold=bool(selective[3]) if len(selective)>3 else False,path_policy=selective[4] if len(selective)>4 else None) if len(selective)>=3 and selective[2] else SelectiveRankFibre(a,rank,*selective[:2]));a._rank_fibre_owner=o;installed.append(a);owners.append(o)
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
        p=h=None;zs=[];peak=0;peak_native=0;peak_cold=0
        sync();tic=time.perf_counter()
        if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
        for start,end in [(0,block)]+[(i,i+1) for i in range(block,T)]:
            q=model(ids[:,start:end],use_cache=True,past_key_values=p,past_expert_histories=h,
                return_expert_histories=True,**kwargs(model))
            p,h=q[3],q[4];zs.append(q[0]);peak=max(peak,sum(state_bytes(v) for v in p))
            tensors=[v for state in p for v in state_tensors(state)]
            peak_native=max(peak_native,sum(v.numel()*v.element_size() for v in tensors if v.device==device))
            peak_cold=max(peak_cold,sum(v.numel()*v.element_size() for v in tensors if v.device!=device))
        sync();secs=time.perf_counter()-tic
        gpu_peak=None if device.type!="cuda" else torch.cuda.max_memory_allocated(device)
        z=torch.cat(zs,1)
        if not bool(torch.isfinite(z).all()):raise ValueError("rank assay nonfinite")
        return z,dict(seconds=secs,tokens_per_second=T/max(secs,1e-12),logical_attention_bytes=peak,logical_native_attention_bytes=peak_native,logical_off_device_attention_bytes=peak_cold,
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
