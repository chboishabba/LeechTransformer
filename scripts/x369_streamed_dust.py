"""Stream the ORIGINAL restricted Dust producer through synchronized KV and
independent expert histories; consume the complete probe population per tile.

One baseline lane and K noisy lanes, no reverse AD. This is the original
C2 even-readout credit, NOT general network training, not a reset-window
objective, and not the same RNG draw order as unchunked Dust.
"""
import math,torch
from torch.nn import functional as F
from models.x369_fibre_attention import length,state_bytes
from scripts.x369_temporal_credit import TemporalCredit

@torch.no_grad()
def streamed_credit(model,linear,ids,*,k,gamma,sigma,tile,generator,antithetic,
                    max_state_bytes,max_cache_bytes,probes=None,observe=None):
    if (model.training or model.cfg.attention_mode!="kv" or ids.ndim!=2
        or ids.shape[1]<2 or ids.shape[1]>model.cfg.block_size
        or type(tile) is not int or tile<1 or type(k) is not int or k<2
        or (antithetic and k%2) or type(max_cache_bytes) is not int or max_cache_bytes<=0):
        raise ValueError("ordinary causal student KV stream and explicit population budget")
    B,N=ids.shape;T=N-1;D=linear.out_features;H=linear.in_features
    dtype=linear.weight.dtype;device=ids.device
    if probes is not None and (probes.shape!=(k,B,T,D) or probes.device!=device or probes.dtype!=dtype):
        raise ValueError("admission probe layout")
    owner=TemporalCredit(k,B,D,H,gamma=gamma,sigma=sigma,device=device,dtype=dtype,
        max_state_bytes=max_state_bytes)
    # Keep source activation only for the current population tile.
    # Guard identical upstream activation across the baseline and noisy
    # lanes; perturbed output must not change the upstream readout input.
    captured=[];noise=None
    def before(_m,args):
        if captured:raise ValueError("multiple source readout calls per tile")
        captured.append(args[0])
    def after(_m,args,value):
        if noise is None or value.shape!=((k+1)*B,noise.shape[2],D):
            raise ValueError("original source readout population layout")
        q=value.reshape(k+1,B,noise.shape[2],D)
        return torch.cat((q[:1],q[1:]+sigma*noise),0).reshape_as(value)
    hi=linear.register_forward_pre_hook(before);ho=linear.register_forward_hook(after)
    kv=hist=None;baseline=linear.weight.new_zeros(());guards=[];cache_peak=0;calls=0
    try:
        for lo in range(0,T,tile):
            hi_t=min(T,lo+tile);n=hi_t-lo
            if probes is None:
                z=torch.randn((k//2 if antithetic else k,B,n,D),
                    generator=generator,device=device,dtype=dtype)
                noise=torch.cat((z,-z),0) if antithetic else z
            else:noise=probes[:,:,lo:hi_t]
            inp=ids[:,lo:hi_t].repeat(k+1,1);target=ids[:,lo+1:hi_t+1].repeat(k+1,1)
            captured.clear()
            q=model(inp,student_only=True,use_cache=True,past_key_values=kv,
                past_expert_histories=hist,return_expert_histories=True)
            kv,hist=q[3],q[4]
            if len(captured)!=1 or captured[0].shape!=((k+1)*B,n,H):
                raise ValueError("actual source activation tile")
            a=captured[0].reshape(k+1,B,n,H)
            guards.append((a[1:]==a[:1]).all())
            if (kv is None or hist is None or len(kv)!=len(model.blocks) or len(hist)!=len(model.blocks)
                or any(length(v)!=hi_t for v in kv)
                or any(v is None or v.shape[0]!=(k+1)*B for v in hist)):
                raise ValueError("synchronized complete causal continuation")
            live=sum(state_bytes(v) for v in kv)+sum(v.numel()*v.element_size() for v in hist)
            cache_peak=max(cache_peak,live)
            if live>max_cache_bytes:raise ValueError("registered live KV/history budget")
            losses=F.cross_entropy(q[0].transpose(1,2),target,reduction="none").reshape(k+1,B,n)
            baseline+=losses[0].sum()
            owner.push(a[0],noise,losses[1:])
            if observe is not None:observe(a[0],noise,losses)
            calls+=1
            # Do not retain logits, historical probe losses, activation or
            # output hook arrays; complete KV/history are explicitly live.
            del q,losses,a,inp,target
            captured.clear();noise=None
        if not bool(torch.stack(guards).all()):raise ValueError("upstream readout differs across probe lanes")
        dw,db=owner.result()
        if not bool(torch.isfinite(baseline)):raise ValueError("finite original baseline")
        return dw,db,dict(train_ce_before=float(baseline/(B*T)),
            gradient_norm=float(dw.norm()),forward_calls=calls,backward_calls=0,
            probe_scheme="antithetic" if antithetic else "independent",
            credit_scope="population_centered_immediate_and_discounted_future",
            producer_still_full_probe=False,credit_reverse_time_pass=False,
            producer_tile_tokens=tile,credit_chunks=owner.chunks,credit_state_bytes=owner.state_bytes,
            live_cache_history_peak_bytes=cache_peak,credit_token_positions=T,
            probe_target_token_evaluations=(k+1)*B*T,probe_input_token_evaluations=(k+1)*B*T,
            attention_reset=False,complete_population_per_tile=True,
            rng_policy="explicit_admission_probes" if probes is not None else "tile_ordered_population_v1")
    finally:
        hi.remove();ho.remove()

@torch.no_grad()
def step(model,linear,ids,*,lr,**kw):
    if not math.isfinite(lr) or lr<=0:raise ValueError("positive original update rate")
    dw,db,q=streamed_credit(model,linear,ids,**kw)
    linear.weight.add_(dw,alpha=-lr)
    if linear.bias is not None:linear.bias.add_(db,alpha=-lr)
    return q


@torch.no_grad()
def admit_streamed(model,linear,ids,*,k,gamma,sigma,tile,generator,antithetic,
                   max_state_bytes,max_cache_bytes):
    """Actual registered source-window guard, paid before any update."""
    import time
    from scripts.compare_c2_forward_only_optimizer import batch_loss,probe_source_future
    tic=time.perf_counter()
    B,N=ids.shape;T=N-1;D=linear.out_features
    z=torch.randn((k//2 if antithetic else k,B,T,D),generator=generator,
        device=ids.device,dtype=linear.weight.dtype)
    probes=torch.cat((z,-z),0) if antithetic else z
    captured=[];noise=[None]
    def before(_m,args):
        if not captured:captured.append(args[0].detach().clone())
    def after(_m,args,out):return out if noise[0] is None else out+sigma*noise[0]
    hi=linear.register_forward_pre_hook(before);ho=linear.register_forward_hook(after)
    try:
        baseline=batch_loss(model,ids);ls=[]
        for j in range(k):
            noise[0]=torch.cat((probes[j],torch.zeros_like(probes[j,:,:1])),1)
            ls.append(batch_loss(model,ids))
    finally:hi.remove();ho.remove()
    losses=torch.stack(ls);future=probe_source_future(losses-losses.mean(0,keepdim=True),gamma)
    g=(future[...,None]*probes).mean(0)/sigma
    expected_w=torch.einsum("btd,bth->dh",g,captured[0][:,:-1])/(B*T)
    expected_b=g.mean((0,1));observed=[]
    w,b,q=streamed_credit(model,linear,ids,k=k,gamma=gamma,sigma=sigma,tile=tile,generator=None,
        antithetic=antithetic,max_state_bytes=max_state_bytes,max_cache_bytes=max_cache_bytes,
        probes=probes,observe=lambda a,n,l:observed.append(l.clone()))
    tol=(2e-9,2e-8) if w.dtype==torch.float64 else (5e-5,5e-3)
    errs={}
    for name,v,r in (("losses",torch.cat(observed,2),torch.cat((baseline[None],losses),0)),
                     ("weight_credit",w,expected_w),("bias_credit",b,expected_b)):
        torch.testing.assert_close(v,r,atol=tol[0],rtol=tol[1],equal_nan=False,msg=name)
        errs[name]=float((v-r).abs().max())
    if ids.device.type=="cuda":torch.cuda.synchronize(ids.device)
    return dict(passed=True,source_population=k,source_target_tokens=B*T,
        atol=tol[0],rtol=tol[1],max_abs=errs,elapsed_seconds=time.perf_counter()-tic,
        original_full_probe_forwards=k+1,streamed=q,backward_calls=0,
        same_probe_values=True,source_written_weights_unchanged=True)
