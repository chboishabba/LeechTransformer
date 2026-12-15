"""Optional bounded source-path preflight before expensive native learning.
No checkpoint or optimizer state published. Same registered model,
one small training row, no held-out selection. Per-case invocations
fit the existing <=90s external campaign timeout. Numerical cached
drift reported, never promoted to universal equivalence.
"""
import torch
from scripts.x369_geometric_learning import (task,kwargs,forward,prefix_state,suffix_hidden,
    committed_prefix,candidate_logits,geometric_step,shared_readout)
from scripts.x369_p0_cache_probe import stream_language_value
from scripts.x369_source_acceptance import model_digest
from models.x369_fibre_attention import state_bytes,length

def error(a,b):
    return dict(max_abs=float((a-b).abs().max()),bitwise=bool(torch.equal(a,b)),
        same_top1=bool(torch.equal(a.argmax(-1),b.argmax(-1))))

@torch.no_grad()
def preflight(model,ids,objective,case,seed,rounds,lr,sigma,retrieval=None):
    if model.training or ids.ndim!=2 or ids.shape[0]!=1 or not 4<=ids.shape[1]<=9:
        raise ValueError("bounded native preflight")
    before=model_digest(model);p=min(2,ids.shape[1]-2)
    pr=task(ids,objective,p,seed,rounds)
    x,y,mask,denoise,prefix=pr
    if case=="forward":
        q=model(x,attention_mask=mask,denoise_mask=denoise,refinement_prefix=prefix,
            return_expert_histories=True,**kwargs(model))
        layer=len(model.blocks)//2;h=suffix_hidden(model,pr,layer,prefix_state(model,pr,layer))
        v,ce,n=forward(model,pr)
        if not bool(torch.isfinite(v)) or not torch.equal(q[1],h):
            raise ValueError("native source prefix/suffix preflight")
        result=dict(source_prefix_suffix_exact=True,ce=float(ce),target_tokens=n,
            histories_finite=all(bool(torch.isfinite(a).all()) for a in q[4]))
        if not result["histories_finite"]:raise ValueError("nonfinite native histories")
    elif case=="cache":
        full=model(x,attention_mask=mask,denoise_mask=denoise,refinement_prefix=prefix,**kwargs(model))[0]
        context=committed_prefix(model,x[:,:p])
        if objective=="ar":
            a,h,n=context
            q=model(x[:,p:],use_cache=True,past_key_values=a,past_expert_histories=h,return_expert_histories=True,**kwargs(model))
            z=q[0]
            if any(length(v)!=x.shape[1] for v in q[3]):raise ValueError("cache clock")
            size=sum(state_bytes(v) for v in q[3])
        else:
            z=candidate_logits(model,x[:,p:],denoise[:,p:],context)
            size=sum(state_bytes(v) for v in context[0])
        if not bool(torch.isfinite(z).all()):raise ValueError("nonfinite cached readout")
        result=dict(cached_vs_full=error(z,full[:,p:]),attention_state_bytes=size,
            prefix_immutable=all(length(v)==p for v in context[0]))
        if not result["prefix_immutable"]:raise ValueError("prefix mutation")
    elif case=="memory":
        if model.cfg.attention_mode!="moment369":raise ValueError("moment memory preflight")
        ar=task(ids,"ar",0,seed,rounds)
        w=2
        a,k,n=stream_language_value(model,ar,w,True,True)
        b,z,m=stream_language_value(model,ar,w,True,True,retrieval) if retrieval is not None else (a,k,n)
        if n!=m or not bool(torch.isfinite(a) and torch.isfinite(b)):raise ValueError("moment targets")
        result=dict(moment_ce=float(k),hybrid_ce=float(z) if retrieval is not None else None,target_tokens=n,
            fixture_window=w,registered_window_not_tested=True)
    elif case=="update":
        # Step 2 exercises ordinary head and block proposal, including
        # tied input/output weights. This is a disposable in-memory
        # source update, not the user's actual sampler/training step.
        result=geometric_step(model,pr,2,lr,sigma)
        if result["objective_after"]>result["objective_before"]:raise ValueError("source update did not descend")
    else:raise ValueError("preflight case")
    after=model_digest(model)
    if case!="update" and before!=after:raise ValueError("read-only preflight mutated model")
    return dict(case=case,objective=objective,attention_mode=model.cfg.attention_mode,
        moment_feature=model.cfg.moment_feature,shared_readout=shared_readout(model),
        model_before_sha256=before,disposable_model_after_sha256=after,
        checkpoint_written=False,release_admitted=False,result=result)
