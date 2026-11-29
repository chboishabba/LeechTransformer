"""Compare actual cached and full-prefix generation on a pinned active checkpoint.

Use the existing LeechGPT KV + expert-history continuation, never KV alone.
No general cache correctness inferred from a finite prompt. If token
choices differ, the existing full-prefix path remains authoritative.
"""
import argparse,json,time,math
from pathlib import Path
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
                if any(k.shape[2]!=expected or v.shape[2]!=expected for k,v in kv):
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
                        k.shape[2]!=expected or v.shape[2]!=expected for k,v in kv) or
                    any(h.shape[0]!=1 or not bool(torch.isfinite(h).all()) for h in hist)):
                    raise ValueError("invalid synchronized cache/history")
            else:out=model(x,**kwargs)
            logits=out[0][0,-1]
            if not bool(torch.isfinite(logits).all()):raise ValueError("nonfinite logits")
            top=torch.topk(logits,2).values
            margin=float(top[0].double()-top[1].double())
            min_margin=margin if min_margin is None else min(min_margin,margin)
            v=int(logits.argmax())
            if v==eos:stop="eos";break
            ids.append(v)
            current=[v] if cached else current+[v]
    return dict(ids=ids,stop=stop,min_observed_top1_margin=min_margin,
                cache_equivalence_certified=False)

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
