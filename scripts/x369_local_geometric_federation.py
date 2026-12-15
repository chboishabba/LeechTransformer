"""Same-card logical federation using independent selected-expert instances.

Original Leech-LILA: Anatolii Kornienko. Reuse PR4's source-selected,
unweighted executor. This is actual local partitioned execution, not a
claim of separate physical GPUs, network throughput, or durable RPC.
"""
import copy
from contextlib import contextmanager
from types import MethodType
import torch
from torch import nn
from models.history_orbit_moe import HistoryOrbitMoE

class Unowned(nn.Module):
    def forward(self,*args,**kwargs):raise ValueError("unowned expert")

class Partition:
    def __init__(self,source,owners,device):
        if not isinstance(source,HistoryOrbitMoE) or source.training:
            raise ValueError("independent-history eval source")
        if next(source.parameters()).device.type!="cpu":
            raise ValueError("partition on CPU before GPU placement")
        flat=[e for g in owners for e in g]
        if len(owners)<2 or any(not g for g in owners) or sorted(flat)!=list(range(source.num_experts)):
            raise ValueError("complete unique expert ownership")
        self.source=source;self.map={};self.workers=[];self.calls=[0]*len(owners)
        self.expert_calls=[0]*source.num_experts
        self.device=device
        for i,g in enumerate(owners):
            m=copy.deepcopy(source).eval()
            # Source retains router and weights; worker owns orientation
            # and actual selected FFN/transition only. Other modules cannot run.
            m.router=Unowned()
            m.c3_residual_weight=None
            if hasattr(m,"hyperfabric_weight"):m.hyperfabric_weight=None
            m.hyperfabric_residual=None
            m.expert_bias=None
            for e in range(m.num_experts):
                if e in g:self.map[e]=i
                else:m.experts[e]=Unowned();m.transitions[e]=Unowned()
            m.requires_grad_(False);self.workers.append(m.to(device))
        self.worker_parameter_bytes=sum(p.numel()*p.element_size()
             for m in self.workers for p in m.parameters())
    @torch.no_grad()
    def step(self,x,h,train_sign=False):
        if train_sign or self.source.training:raise ValueError("frozen federation only")
        ids,w=self.source.select_source_experts(x,h)
        result=x.new_zeros(x.shape);new=h.clone();signs=x.new_zeros(ids.shape)
        # Same grouping and reduction order as original HistoryOrbitMoE.step.
        # Source is sole authority for weights and inactive histories.
        for e in range(self.source.num_experts):
            pos=(ids==e).nonzero(as_tuple=False)
            if not pos.numel():continue
            rows,slots=pos.unbind(1);i=self.map[e];worker=self.workers[i]
            y,h1,s=worker.execute_selected_subset(x.index_select(0,rows).to(self.device),
                 ids[rows,slots,None].to(self.device),h[rows,e,None,:].to(self.device))
            y=y[:,0].to(x.device);h1=h1[:,0].to(x.device);s=s[:,0].to(x.device)
            result=result.index_add(0,rows,y*w[rows,slots,None])
            new[rows,e]=h1;signs[rows,slots]=s
            self.calls[i]+=len(rows);self.expert_calls[e]+=len(rows)
        return result,new,ids,signs,w

@contextmanager
def attach(partitions):
    attached=[]
    try:
        for p in partitions:
            m=p.source
            if "step" in m.__dict__:raise ValueError("existing step override")
            def step(_self,x,h,train_sign=False,owner=p):
                return owner.step(x,h,train_sign)
            m.step=MethodType(step,m);attached.append(m)
        yield
    finally:
        for m in attached:delattr(m,"step")

@torch.no_grad()
def compare(model,ids,owners,device,refinement=None,**kwargs):
    """Actual entire recurrent rollout, not just zero-history rows.
    Multiple independently allocated expert instances on one native card.
    Same source checkpoint for both; retain actual FP residual.
    """
    import time
    if model.training:raise ValueError("eval model")
    parts=[Partition(b.moe,owners,device) for b in model.blocks]
    model.to(device);ids=ids.to(device)
    def sync():
        if ids.is_cuda:torch.cuda.synchronize()
    def run(partitioned):
        from contextlib import nullcontext
        with (attach(parts) if partitioned else nullcontext()):
            sync();tic=time.perf_counter()
            out=model(ids,return_expert_histories=True,**kwargs)
            sync();return out,time.perf_counter()-tic
    # Warm each path; then ABBA order on the same card, no network.
    run(False);run(True)
    for p in parts:p.calls=[0]*len(p.calls)
    samples=[[],[]];a=b=None
    for partitioned in (False,True,True,False):
        out,seconds=run(partitioned);samples[int(partitioned)].append(seconds)
        if partitioned:b=out
        else:a=out
    base=sum(samples[0])/len(samples[0]);elapsed=sum(samples[1])/len(samples[1])
    round_result=None
    if refinement is not None:
        from scripts.x369_geometric_learning import refine
        prefix,block,rounds=refinement
        prefix=prefix.to(device)
        sync();tic=time.perf_counter()
        local,local_trace=refine(model,prefix,block,rounds)
        sync();full_seconds=time.perf_counter()-tic
        with attach(parts):
            sync();tic=time.perf_counter()
            remote,remote_trace=refine(model,prefix,block,rounds)
            sync();partitioned_seconds=time.perf_counter()-tic
        round_result=dict(exact_tokens=torch.equal(local,remote),
            same_revision_trace=local_trace==remote_trace,
            local_seconds=full_seconds,partitioned_seconds=partitioned_seconds,
            local_tokens=local.cpu().tolist(),partitioned_tokens=remote.cpu().tolist(),
            local_trace=local_trace,partitioned_trace=remote_trace)
    def err(x,y):return float((x.double()-y.double()).abs().max())
    return dict(logit_max_error=err(a[0],b[0]),hidden_max_error=err(a[1],b[1]),
        history_max_error=max(err(x,y) for x,y in zip(a[4],b[4])),
        exact_logits=torch.equal(a[0],b[0]),
        exact_histories=all(torch.equal(x,y) for x,y in zip(a[4],b[4])),
        same_argmax=torch.equal(a[0].argmax(-1),b[0].argmax(-1)),
        local_seconds=base,partitioned_seconds=elapsed,abba_seconds=samples,
        worker_rows_include_two_timed_rollouts_and_optional_refinement=True,
        worker_parameter_bytes=sum(p.worker_parameter_bytes for p in parts),
        calls_by_layer=[p.calls for p in parts],owner_groups=owners,
        refinement=round_result,physical_devices=1,independent_processes=False,network_measured=False,
        same_card_speedup_causally_established=False)


@torch.no_grad()
def owned_step(model,problem,part,layer,step,sigma):
    """One actual owner-local coordinate update with source replay admission.
    Source/worker share a frozen revision except the proposed owned tensor.
    No remote reverse graph, no averaging incomparable histories.
    Same-process local transaction; durable RPC remains a separate weld.
    """
    from scripts.x369_geometric_learning import prefix_state,suffix,direction
    if (model.training or part.source is not model.blocks[layer].moe or
            step<1 or sigma<=0):raise ValueError("owner step boundary")
    h=prefix_state(model,problem,layer)
    base,ce,n=suffix(model,problem,layer,h)
    part.expert_calls=[0]*part.source.num_experts
    with attach([part]):remote_base,_,_=suffix(model,problem,layer,h)
    active=[e for e,v in enumerate(part.expert_calls) if v>0]
    if not active:raise ValueError("no actual owner work")
    # Pick actual active expert; deterministic absolute step, not dev scores.
    e=active[(step-1)%len(active)];worker=part.workers[part.map[e]]
    source_params=dict(part.source.named_parameters())
    params=[(name,p) for name,p in worker.named_parameters()
        if name in source_params and source_params[name].requires_grad and p.ndim in (1,2)
        and (name.startswith(f"experts.{e}.") or name.startswith(f"transitions.{e}."))]
    if not params:raise ValueError("no eligible owned coordinate")
    name,p=params[(step-1)//len(active)%len(params)];src=source_params[name]
    if not torch.equal(p,src):raise ValueError("stale owner tensor")
    old=p.clone();u=direction(p,(step-1)//max(1,len(active)*len(params)))
    best=float(remote_base);sign=0
    try:
        for s in (-1,1):
            p.copy_(old+s*sigma*u)
            with attach([part]):v,_,_=suffix(model,problem,layer,h)
            if bool(torch.isfinite(v)) and float(v)<best:best=float(v);sign=s
    finally:p.copy_(old)
    accepted=False;after,after_ce=base,ce
    if sign:
        try:
            src.copy_(old+sign*sigma*u)
            after,after_ce,_=suffix(model,problem,layer,h)
            accepted=bool(torch.isfinite(after) and after<base)
        finally:
            if accepted:p.copy_(src)
            else:src.copy_(old);p.copy_(old)
    if not accepted:after,after_ce=base,ce
    if not torch.equal(p,src):raise AssertionError("owner/source revision not joined")
    return dict(train_ce_before=float(ce),train_ce_after=float(after_ce),
        objective_before=float(base),objective_after=float(after),target_tokens=n,
        layer=layer,parameter=name,expert=e,owner=part.map[e],active_experts=active,
        accepted_sign=sign if accepted else 0,worker_proposal_accepted=accepted,
        local_partition_objective_delta=float(remote_base-base),
        source_replay_admitted=accepted,backward_calls=0,full_gradient_claimed=False,
        prefix_blocks=layer,suffix_blocks=(5 if sign else 4)*(len(model.blocks)-layer),
        durable_rpc_commit=False)
