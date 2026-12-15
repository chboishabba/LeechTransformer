"""Compare actual cached and full-prefix generation on a pinned active checkpoint.

Use the existing LeechGPT KV + expert-history continuation, never KV alone.
No general cache correctness inferred from a finite prompt. If token
choices differ, the existing full-prefix path remains authoritative.
"""
import argparse,json,time,math
from pathlib import Path
from models.x369_fibre_attention import length as attention_length,state_bytes,rollover
if __package__:
    from .x369_p0_pinned_eval import owners,context
else:
    from x369_p0_pinned_eval import owners,context

def decode(model,context_ids,budget,eos,kwargs,device,cached):
    import torch
    result=[];observations=[];kv=hist=None
    current=list(context_ids);stop="budget"
    with torch.no_grad():
        for _ in range(budget):
            x=torch.tensor([current],dtype=torch.long,device=device)
            if cached:
                out=model(x,use_cache=True,past_key_values=kv,
                    past_expert_histories=hist,return_expert_histories=True,**kwargs)
                kv,hist=out[3],out[4]
                if len(kv)!=len(model.blocks) or len(hist)!=len(model.blocks):
                    raise ValueError("unsynchronized cache/history")
                expected=len(context_ids)+len(result)
                if any(attention_length(p)!=expected for p in kv):
                    raise ValueError("cache length")
            else:out=model(x,return_expert_histories=True,**kwargs)
            logits=out[0][0,-1]
            if not bool(torch.isfinite(logits).all()):raise ValueError("nonfinite logits")
            v=int(logits.argmax());top=torch.topk(logits,2).values
            observations.append(dict(logits=logits.detach().cpu().clone(),
                margin=float(top[0].double()-top[1].double()),choice=v,
                histories=[h.detach().cpu().clone() for h in out[4]]))
            if v==eos:stop="eos";break
            result.append(v)
            current=[v] if cached else current+[v]
    return result,stop,observations

def generate(model,context_ids,budget,eos,kwargs,device,cached):
    """Practical greedy generation, without per-token CPU tensor copies.
    Cached mode is explicit and experimental; no universal parity claim.
    """
    import torch
    if not context_ids or budget<1 or len(context_ids)+budget>model.cfg.block_size:
        raise ValueError("generation context/budget")
    model.eval()
    ids=[];kv=hist=None;current=list(context_ids);stop="budget"
    from scripts.x369_runtime_metrics import DecodeClock
    clock=DecodeClock()
    min_margin=None
    with torch.inference_mode():
        for i in range(budget):
            x=torch.tensor([current],dtype=torch.long,device=device)
            if cached:
                out=model(x,use_cache=True,past_key_values=kv,
                    past_expert_histories=hist,return_expert_histories=True,**kwargs)
                kv,hist=out[3],out[4]
                expected=len(context_ids)+i
                if (kv is None or hist is None or len(kv)!=len(model.blocks) or
                    len(hist)!=len(model.blocks) or any(
                        attention_length(p)!=expected for p in kv) or
                    any(h.shape[0]!=1 or not bool(torch.isfinite(h).all()) for h in hist)):
                    raise ValueError("invalid synchronized cache/history")
            else:out=model(x,**kwargs)
            logits=out[0][0,-1]
            if not bool(torch.isfinite(logits).all()):raise ValueError("nonfinite logits")
            top=torch.topk(logits,2).values
            margin=float(top[0].double()-top[1].double())
            min_margin=margin if min_margin is None else min(min_margin,margin)
            v=int(logits.argmax())
            clock.decision(v!=eos)
            if v==eos:stop="eos";break
            ids.append(v)
            current=[v] if cached else current+[v]
    return dict(ids=ids,stop=stop,min_observed_top1_margin=min_margin,
                cache_equivalence_certified=False,latency=clock.receipt())

def stream_language_value(model,problem,window,retain_history=True,retain_attention=False,retrieval=None):
    """Teacher-forced original AR source under explicit segmented policy.
    Every token target counted once, including the cross-segment target
    from the last position before reset. No hidden-state detachment claim
    is needed for forward-only proposals; this runs the actual model.
    """
    import torch
    from scripts.x369_geometric_learning import kwargs,loss
    x,y,attn,mask,prefix=problem
    if (model.training or attn is not None or mask is not None or prefix is not None
        or x.shape!=y.shape or x.ndim!=2 or not x.shape[1]
        or type(window) is not int or not 1<=window<=model.cfg.block_size
        or type(retain_history) is not bool or model.cfg.moe_experts<2):
        raise ValueError("segmented AR objective")
    if retain_attention and model.cfg.attention_mode!="moment369":raise ValueError("only moment state spans attention segments")
    from contextlib import nullcontext
    from scripts.x369_moment_hybrid import attach_hybrid,seal
    if retrieval is not None and not retain_attention:raise ValueError("retrieval requires retained moments")
    h=None;attention=None;vs=[];cs=[];ns=[]
    with torch.no_grad(),(attach_hybrid(model,retrieval) if retrieval is not None else nullcontext([])) as owners:
        for begin in range(0,x.shape[1],window):
            z=x[:,begin:begin+window].contiguous();target=y[:,begin:begin+window].contiguous()
            prior=h if retain_history else (None if attention is None else [torch.zeros_like(v) for v in h])
            q=model(z,return_expert_histories=True,past_expert_histories=prior,
                use_cache=retain_attention,past_key_values=attention,**kwargs(model))
            if retain_attention:attention=[rollover(v) for v in q[3]]
            seal(owners)
            h=q[4]
            if len(h)!=len(model.blocks) or any(a is None or not bool(torch.isfinite(a).all()) for a in h):
                raise ValueError("invalid segmented recurrent state")
            v,ce,n=loss(model,q[1],q[0],target,None)
            vs.append(v*n);cs.append(ce*n);ns.append(n)
    n=sum(ns)
    if n!=y.numel():raise ValueError("segmented target coverage")
    return sum(vs)/n,sum(cs)/n,n

def stream_generate(model,context_ids,budget,eos,kwargs,device,window,retain_history=True,archive=None,observer=None,retain_attention=False,fine_owners=()):
    """Actual native recurrent continuation with explicitly segmented KV.
    A segment restart resets absolute positional embedding and attention
    KV, but may retain ALL expert histories. This is a declared new
    inference policy, NOT equal to unlimited full-prefix attention.
    Keep the complete input/generated token path, segment boundaries and
    separate logical clock. All model operations run on the supplied device.
    """
    import torch
    if (model.training or not context_ids or type(budget) is not int or budget<1
        or type(window) is not int or not 1<=window<=model.cfg.block_size
        or model.cfg.moe_experts<2 or type(retain_history) is not bool
        or any(type(v) is not int or not 0<=v<model.cfg.vocab_size for v in context_ids)):
        raise ValueError("stream scope")
    if retain_attention and model.cfg.attention_mode!="moment369":raise ValueError("only recurrent moments may span segments")
    if fine_owners and not retain_attention:raise ValueError("fine owners require retained moments")
    from scripts.x369_moment_hybrid import seal
    if archive is not None and model.cfg.attention_mode!="kv":raise ValueError("KV1 archive requires KV source")
    from scripts.x369_runtime_metrics import DecodeClock
    timer=DecodeClock()
    peak_attention_bytes=0
    kv=hist=None;position=clock=0;resets=[];chunks=[];out=None;generated=[];stop="budget";segment_tokens=[];segment_chunks=[]
    def consume(tokens):
        nonlocal kv,hist,position,clock,out,peak_attention_bytes
        if not tokens or position+len(tokens)>window:raise ValueError("segment bounds")
        x=torch.tensor([tokens],dtype=torch.long,device=device)
        out=model(x,use_cache=True,past_key_values=kv,past_expert_histories=hist,
            return_expert_histories=True,**kwargs)
        kv,hist=out[3],out[4];position+=len(tokens);clock+=len(tokens)
        if (len(kv)!=len(model.blocks) or len(hist)!=len(model.blocks)
            or any(attention_length(p)!=position for p in kv)
            or any(h is None or h.shape[0]!=1 or not bool(torch.isfinite(h).all()) for h in hist)):
            raise ValueError("native stream synchronization")
        peak_attention_bytes=max(peak_attention_bytes,sum(state_bytes(p) for p in kv))
        chunks.append(len(tokens));segment_tokens.extend(tokens);segment_chunks.append(len(tokens))
        if observer is not None:observer(out,clock)
    def reopen_segment():
        nonlocal kv,hist,position
        if position!=window:raise ValueError("premature rollover")
        if archive is not None:archive.capture(kv,hist,out[0][:,-1],clock,segment_tokens,segment_chunks)
        seal(fine_owners)
        segment_tokens.clear();segment_chunks.clear()
        resets.append(clock);kv=[rollover(v) for v in kv] if retain_attention else None;position=0
        if not retain_history:hist=[torch.zeros_like(v) for v in hist] if retain_attention else None
    with torch.inference_mode():
        for begin in range(0,len(context_ids),window):
            if position==window:reopen_segment()
            consume(context_ids[begin:begin+window])
        for j in range(budget):
            z=out[0][0,-1]
            if not bool(torch.isfinite(z).all()):raise ValueError("nonfinite stream logits")
            v=int(z.argmax())
            timer.decision(v!=eos)
            if v==eos:stop="eos";break
            generated.append(v)
            if j+1==budget:break
            if position==window:reopen_segment()
            consume([v])
    if archive is not None:archive.capture(kv,hist,out[0][:,-1],clock,segment_tokens,segment_chunks)
    seal(fine_owners)
    return dict(ids=generated,stop=stop,latency=timer.receipt(),prompt_ids=list(context_ids),prompt_tokens=len(context_ids),
        consumed_tokens=clock,unconsumed_generated_suffix=len(context_ids)+len(generated)-clock,
        segment_reset_times=resets,source_chunk_lengths=chunks,attention_window=window,
        final_segment_position=position,retained_recurrent_history=retain_history,
        full_context_equivalence_claimed=False,unbounded_attention_claimed=False,
        attention_mode=model.cfg.attention_mode,peak_logical_attention_state_bytes=peak_attention_bytes,
        retained_attention_moments=retain_attention,
        fine_retrieval=[o.receipt() for o in fine_owners],
        moment_history_tokens=None if model.cfg.attention_mode!="moment369" else [v.total for v in kv],
        kv_archive=None if archive is None else archive.summary())

def compare(full,cached):
    import torch
    a,stop,obs=full;b,other,new=cached
    rows=[]
    for i,(x,y) in enumerate(zip(obs,new)):
        # Stop comparing same-prefix values at first differing next token.
        error=float((x["logits"].double()-y["logits"].double()).abs().max())
        he=max(float((u.double()-v.double()).abs().max()) for u,v in zip(x["histories"],y["histories"]))
        rows.append(dict(index=i,full_choice=x["choice"],cached_choice=y["choice"],
            logit_max_error=error,history_max_error=he,
            bitwise_logits=torch.equal(x["logits"],y["logits"]),
            full_margin=x["margin"],observed_margin_sufficient=x["margin"]>2*error))
        if x["choice"]!=y["choice"]:break
    return dict(same_generated_ids=a==b and stop==other,
        comparable_prefixes=len(rows),prefixes=rows,
        universal_cache_equivalence_certified=False)

def run(a):
    if __package__:raise ValueError("invoke by script path to import the old pinned source, not -m")
    source_identity,require,read,sha=owners(a.checkout)
    import torch,sentencepiece as spm
    from scripts.x369_p0_active import load_model,mode_contract,read_chain,admission,initialise
    from scripts.x369_source_acceptance import model_digest
    from scripts.train_lila_dense_gpu_smoke import assert_gpu
    from scripts.x369_p0_learner import run_lock
    from scripts.run_x369_ordered_campaign import exclusive_json
    a.shard_rows=1
    with run_lock(a.run):
        s,reg,p,cp,identity=context(a)
        end,_=read_chain(a.run/"training",s,reg["settings"])
        require(0<a.step<=end,"committed trained checkpoint")
        assets=admission(s,a.spec.parent)
        model=load_model(cp).eval()
        require(mode_contract(model,s["mode"])==identity["execution"],"execution identity")
        gpu=assert_gpu();gpu["torch"]=str(gpu["torch"])
        require(gpu==identity["runtime"],"native runtime")
        tok=spm.SentencePieceProcessor(model_file=str(assets["tokenizer"]))
        require(tok.get_piece_size()==model.cfg.vocab_size and
            0<a.max_tokens<model.cfg.block_size,"generation scope")
        ids=list(tok.encode(a.prompt)) or [tok.bos_id()]
        require(all(0<=v<model.cfg.vocab_size for v in ids),"prompt IDs")
        prefix=ids[-(model.cfg.block_size-a.max_tokens):]
        model.to("cuda:0")
        kwargs=identity["execution"]["forward_kwargs"]
        if a.mode!="probe":
            torch.cuda.synchronize();start=time.perf_counter()
            q=generate(model,prefix,a.max_tokens,tok.eos_id(),kwargs,"cuda:0",a.mode=="cached")
            torch.cuda.synchronize();elapsed=time.perf_counter()-start
            q.update(schema="x369.p0-generation.v1",identity=identity,mode=a.mode,
                prompt_ids=prefix,dropped_prompt_tokens=len(ids)-len(prefix),
                text=tok.decode(q["ids"]),seconds=elapsed,
                tokens_per_second=len(q["ids"])/max(elapsed,1e-12),
                full_prefix_reference_compared=False,release_admitted=False)
            require(source_identity(a.checkout,s["source_head"])==reg["settings"]["source"]
                and sha(cp)==identity["checkpoint_sha256"] and admission(s,a.spec.parent)==assets,
                "source changed")
            exclusive_json(a.output,q)
            print(json.dumps(q,ensure_ascii=False,allow_nan=False))
            return
        durations=[];results=[]
        for cached in (False,True):
            torch.cuda.synchronize();start=time.perf_counter()
            results.append(decode(model,prefix,a.max_tokens,tok.eos_id(),kwargs,"cuda:0",cached))
            torch.cuda.synchronize();durations.append(time.perf_counter()-start)
        q=compare(*results)
        q.update(schema="x369.p0-cache-probe.v1",identity=identity,
            prompt_ids=prefix,dropped_prompt_tokens=len(ids)-len(prefix),
            full_ids=results[0][0],cached_ids=results[1][0],
            full_text=tok.decode(results[0][0]),cached_text=tok.decode(results[1][0]),
            full_seconds=durations[0],cached_seconds=durations[1],
            timing_includes_cpu_observation_copies=True,
            recommended_output="cached" if q["same_generated_ids"] else "full_prefix",
            release_admitted=False)
        require(source_identity(a.checkout,s["source_head"])==reg["settings"]["source"]
            and sha(cp)==identity["checkpoint_sha256"] and admission(s,a.spec.parent)==assets,
            "source changed")
        exclusive_json(a.output,q)
        print(json.dumps(q,ensure_ascii=False,allow_nan=False))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("checkout","spec","run","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--step",type=int,required=True);p.add_argument("--prompt",required=True)
    p.add_argument("--max-tokens",type=int,default=16)
    p.add_argument("--mode",choices=("probe","cached","full"),default="probe")
    a=p.parse_args()
    for k in ("checkout","spec","run","output"):setattr(a,k,getattr(a,k).resolve())
    run(a)
if __name__=="__main__":main()
