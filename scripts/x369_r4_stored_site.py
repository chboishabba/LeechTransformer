"""Bounded native R4 source-point reopening; NOT a predictive FP bound.

The enclosing ordinary R4 causal runner authenticates model/input bytes.
Here the original selector and recurrent step are returned unchanged.
Retain exact rational stored values and observed score residuals. A
recomputed native score is admitted only if its selected IDs and mixture
weights reopen the actual source step. This is same-site replay, not an
independently certified interval for unseen states or fused kernels.
"""
from fractions import Fraction as Q
import torch
from scripts.x369_r4_composite_exact import blocks,gate,relative_scores,route_certificate
from scripts.x369_r4_interval_certificate import point

def rational(v):
    if isinstance(v,list):return [rational(x) for x in v]
    return str(Q(v))

def same(a,b):
    return (a.shape==b.shape and a.dtype==b.dtype and
            torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)))

@torch.no_grad()
def snapshot(m,x,h,actual,position,features):
    # Only baseline source paths; no active interventions or training.
    if getattr(m,"route_probe_action",None) is not None or m.training:
        raise ValueError("unperturbed eval source required")
    _,_,mask,logits=features(m,x,h)
    _,_,ids,signs,weights=actual
    if not all(bool(torch.isfinite(t).all()) for t in (x,h,logits,weights,signs)):
        raise ValueError("nonfinite source")
    if m.router_selection=="topk":v,j=torch.topk(logits,m.top_k,dim=-1)
    else:
        v,j=torch.sort(logits,dim=-1,descending=True)
        v,j=v[...,:m.top_k],j[...,:m.top_k]
    if not same(ids,j) or not same(weights,torch.softmax(v,dim=-1)):
        raise ValueError("recomputed scores do not reopen selected source step")
    w0=m.router.weight[0].detach().cpu().tolist()
    w1=m.c3_residual_weight[0].detach().cpu().tolist()
    bias=m.expert_bias.detach().cpu().tolist()
    base=[] if mask is None else m._c3_mixed_null_mask.detach().cpu().tolist()
    entries=[]
    for i,(X,H,L,order) in enumerate(zip(x.cpu().tolist(),h.cpu().tolist(),
                                       logits.cpu().tolist(),ids.cpu().tolist())):
        ideal=relative_scores(X,H,w0,w1,bias,m.route_geometry,base)
        exact=[Q(a)-Q(L[0]) for a in L]
        error=[a-b for a,b in zip(exact,ideal)]
        observed_phase=None;ideal_phase=None;gate_matches=None
        if mask is not None:
            u=mask[i].cpu()
            if not bool((u==u[:1]).all()):raise ValueError("expert-dependent q gate")
            observed_phase=[1 if a else -1 for a in u[0].tolist()]
            ideal_phase=list(gate(blocks(X),base))
            gate_matches=observed_phase==ideal_phase
        # These point error intervals are computed FROM the replayed scores.
        # They validate the same-site algebra, not predictive FP arithmetic.
        cert=route_certificate(ideal,order,[point(e) for e in error])
        entries.append(dict(batch_index=i,activation=rational(X),histories=rational(H),
            native_logits=rational(L),native_relative_logits=rational(exact),
            ideal_relative_logits=rational(ideal),observed_relative_error=rational(error),
            selected_ids=order,selected_weights=rational(weights[i].cpu().tolist()),
            signs=rational(signs[i].cpu().tolist()),observed_phase=observed_phase,
            ideal_phase=ideal_phase,gate_matches=gate_matches,
            strict_observed_membership=cert["membership"],strict_observed_order=cert["ordered"],
            native_softmax_error_bound_certified=False))
    return dict(position=position,geometry=m.route_geometry,w0=rational(w0),
                w1=rational(w1),expert_bias=rational(bias),base_mask=base,entries=entries,
                native_route_reopened=True,independent_fp_enclosure=False)

@torch.no_grad()
def capture(model,rows,layer,limit,device,features):
    if type(limit) is not int or not 1<=limit<=8:raise ValueError("bounded 1..8 sites")
    m=model.blocks[layer].moe;original=m.step;result=[];position=0
    had="step" in m.__dict__;prior=m.__dict__.get("step")
    if had:raise ValueError("source step already overridden")
    def hook(x,h,train_sign=False):
        nonlocal position
        if train_sign:raise ValueError("eval capture only")
        actual=original(x,h,train_sign=False)
        if len(result)<limit:result.append(snapshot(m,x,h,actual,position,features))
        position+=1
        return actual
    try:
        m.step=hook
        for row in rows:
            t=torch.as_tensor(row.copy(),device=device,dtype=torch.long)[None]
            model(t,student_only=True)
            if len(result)>=limit:break
    finally:
        delattr(m,"step")
    if not result:raise ValueError("no source sites")
    return dict(schema="x369.r4-stored-site-replay.v1",sites=result,requested_sites=limit,
                actual_sites=len(result),source_steps_observed=position,
                all_expert_histories_retained=True,independent_fp_enclosure=False,
                arbitrary_future_consumer_certified=False,release_admitted=False)
