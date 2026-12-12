"""Matched full-domain phase intervention and warmed same-checkpoint decoding.

Direct script path imports the old pinned source, not the authoring tree.
No model selection, no fit updates, no heldout, no physical-network claim.
A child evaluates one contiguous dev shard or one bounded decode probe.
Original Leech-LILA: Anatolii Kornienko; DASHI extensions.
"""
import argparse,json,math,sys,time
from pathlib import Path
if __package__:
    from .x369_geometric_pinned_observer import context,load_step
else:
    from x369_geometric_pinned_observer import context,load_step

def paired_shard(model,dev,s,reg,start,end,device):
    import torch
    from torch.nn import functional as F
    from scripts.x369_geometric_learning import task,kwargs
    params=[b.moe.c3_residual_weight for b in model.blocks]
    original=[w.detach().clone() for w in params]
    rows=[]
    @torch.no_grad()
    def observe(pr):
        x,y,attn,mask,p=pr
        z=model(x,attention_mask=attn,denoise_mask=mask,refinement_prefix=p,**kwargs(model))[0]
        z=z.flatten(0,1) if mask is None else z[mask]
        y=y.flatten() if mask is None else y[mask]
        if not bool(torch.isfinite(z).all()):raise ValueError("nonfinite logits")
        return z,float(F.cross_entropy(z,y,reduction="sum")),int((z.argmax(-1)==y).sum()),y.numel()
    with torch.no_grad():
        try:
            for i in range(start,end):
                ids=torch.as_tensor(dev[i:i+1].copy(),device=device,dtype=torch.long)
                pr=task(ids,reg["objective"],reg["prefix"],s["seed"]+1000003+i,reg["rounds"])
                base=observe(pr);arms={}
                for arm in ("dc_only","zero_residual"):
                    for w,v in zip(params,original):
                        w.copy_(v)
                        if arm=="zero_residual":w.zero_()
                        else:
                            d=w.shape[-1]//2
                            u=v[:,d:].reshape(-1,3).double()
                            w[:,d:].copy_(u.mean(-1,keepdim=True).expand_as(u).reshape(1,d).to(w.dtype))
                    trial=observe(pr)
                    if trial[3]!=base[3]:raise ValueError("target mismatch")
                    arms[arm]=dict(loss_sum=trial[1],top1_correct=trial[2],
                        logit_max_error=float((trial[0].double()-base[0].double()).abs().max()))
                for w,v in zip(params,original):w.copy_(v)
                rows.append(dict(row=i,target_tokens=base[3],full_loss_sum=base[1],
                    full_top1_correct=base[2],interventions=arms))
        finally:
            for w,v in zip(params,original):w.copy_(v)
    return rows

def merge(parts,identity,nrows):
    rows=[]
    for q in parts:
        if q["identity"]!=identity or q["start"]!=len(rows) or q["end"]!=min(len(rows)+identity["shard_rows"],nrows):
            raise ValueError("shard identity/coverage")
        if len(q["rows"])!=q["end"]-q["start"]:raise ValueError("shard length")
        for v in q["rows"]:
            if v["row"]!=len(rows) or type(v["target_tokens"]) is not int or v["target_tokens"]<=0:
                raise ValueError("row identity")
            n=v["target_tokens"]
            vals=[(v["full_loss_sum"],v["full_top1_correct"])]+[
                (v["interventions"][k]["loss_sum"],v["interventions"][k]["top1_correct"])
                for k in ("dc_only","zero_residual")]
            if any(not math.isfinite(x) or x<0 or not 0<=c<=n for x,c in vals):
                raise ValueError("invalid scores")
            if any(not math.isfinite(v["interventions"][k]["logit_max_error"]) or v["interventions"][k]["logit_max_error"]<0
                   for k in ("dc_only","zero_residual")):raise ValueError("invalid logit discrepancy")
            rows.append(v)
    if len(rows)!=nrows:raise ValueError("incomplete development coverage")
    n=sum(v["target_tokens"] for v in rows)
    base=math.fsum(v["full_loss_sum"] for v in rows)/n
    arms={}
    for k in ("dc_only","zero_residual"):
        deltas=[v["interventions"][k]["loss_sum"]-v["full_loss_sum"] for v in rows]
        arms[k]=dict(ce_minus_full=math.fsum(deltas)/n,
            ce_nats=math.fsum(v["interventions"][k]["loss_sum"] for v in rows)/n,
            rows_worse=sum(d>0 for d in deltas),rows_better=sum(d<0 for d in deltas),
            rows_equal=sum(d==0 for d in deltas),
            logit_max_error=max(v["interventions"][k]["logit_max_error"] for v in rows),
            top1_correct=sum(v["interventions"][k]["top1_correct"] for v in rows))
    return dict(identity=identity,rows=nrows,target_tokens=n,full_ce_nats=base,
        full_top1_correct=sum(v["full_top1_correct"] for v in rows),
        interventions=arms,complete=True,release_admitted=False)

def decode_probe(model,tok,reg,a):
    import torch
    from scripts.x369_geometric_learning import refine,kwargs
    from scripts.x369_p0_cache_probe import generate
    ids=list(tok.encode(a.prompt)) or [tok.bos_id()]
    if not ids or not all(0<=i<model.cfg.vocab_size for i in ids) or not 0<a.max_tokens<model.cfg.block_size:
        raise ValueError("prompt budget")
    ids=ids[-(model.cfg.block_size-a.max_tokens):]
    x=torch.tensor([ids],device="cuda:0",dtype=torch.long)
    def once(kind):
        torch.cuda.synchronize();tic=time.perf_counter()
        if kind=="ar_cached":
            q=generate(model,ids,a.max_tokens,tok.eos_id(),kwargs(model),"cuda:0",True)
            out=q["ids"];stop=q["stop"]
        else:
            z,trace=refine(model,x,a.max_tokens,reg["rounds"],cached=(kind=="block_cached"))
            out=z[0].tolist();stop="budget"
        torch.cuda.synchronize();secs=time.perf_counter()-tic
        return dict(ids=out,stop=stop,seconds=secs,generated_tokens=len(out),text=tok.decode(out))
    # Pair cached block with cached AR, both warmed, ABBA order.
    # Separate full block parity control, not pooled into throughput.
    once("ar_cached");once("block_cached")
    results={"ar_cached":[],"block_cached":[]}
    for kind in ("ar_cached","block_cached","block_cached","ar_cached"):
        results[kind].append(once(kind))
    full=once("block_full")
    for kind,q in results.items():
        if q[0]["ids"]!=q[1]["ids"] or q[0]["stop"]!=q[1]["stop"]:
            raise ValueError("nonrepeatable decode")
    return dict(prompt_ids=ids,budget=a.max_tokens,rounds=reg["rounds"],abba=results,
        cached_block_full_same_ids=full["ids"]==results["block_cached"][0]["ids"],
        full_block_reference=full,
        throughput={k:sum(x["generated_tokens"] for x in q)/sum(x["seconds"] for x in q)
                    for k,q in results.items()},
        quality_equivalent=False,early_ar_eos_possible=True,network_measured=False)

def main():
    if __package__:raise ValueError("invoke by direct script path for pinned source isolation")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("phase-shard","phase-merge","decode"))
    for k in ("checkout","spec","run","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--step",type=int,required=True);p.add_argument("--objective",choices=("ar","block"),default="block")
    p.add_argument("--shard-rows",type=int,default=4);p.add_argument("--start",type=int,default=0)
    p.add_argument("--prompt",default="Once upon a time");p.add_argument("--max-tokens",type=int,default=8)
    a=p.parse_args()
    for k in ("checkout","spec","run","output"):setattr(a,k,getattr(a,k).resolve())
    if a.output.is_relative_to(a.run):raise ValueError("separate output")
    sys.path.insert(0,str(a.checkout))
    from scripts.x369_p0_learner import run_lock
    from scripts.x369_p0_active import admission
    from scripts.x369_source_acceptance import model_digest
    from scripts.train_lila_dense_gpu_smoke import assert_gpu
    from scripts.x369_corpus_admission import require,strict_json
    from scripts.run_x369_ordered_campaign import exclusive_json
    from scripts.gfx803_moe_gpu_gate import file_sha256 as sha
    import numpy as np,sentencepiece as spm
    with run_lock(a.run):
        s,reg,registration,_=context(a)
        assets=admission(s,a.spec.parent)
        dev=np.load(assets["dev_ids"],mmap_mode="r",allow_pickle=False)
        require(1<=a.shard_rows<=128,"shard budget")
        cp=a.run/f"step_{a.step:06d}.pt"
        identity=dict(registration_sha256=registration,checkpoint_sha256=sha(cp),step=a.step,
            source_head=s["source_head"],objective=a.objective,ids_sha256=s["dev_ids"]["sha256"],
            shard_rows=a.shard_rows)
        if a.action=="phase-merge":
            result=merge([strict_json((a.output/f"rows_{i:06d}.json").read_bytes())
                for i in range(0,len(dev),a.shard_rows)],identity,len(dev))
            exclusive_json(a.output/"summary.json",result)
        else:
            m,q=load_step(a,s,reg,registration,a.step)
            gpu=assert_gpu();gpu["torch"]=str(gpu["torch"])
            require(gpu==reg["runtime"],"native runtime")
            m.to("cuda:0").eval()
            if a.action=="phase-shard":
                lo=a.start;hi=min(lo+a.shard_rows,len(dev))
                require(0<=lo<hi and lo%a.shard_rows==0,"shard boundary")
                rows=paired_shard(m,dev,s,dict(reg,objective=a.objective),lo,hi,"cuda:0")
                result=dict(identity=identity,start=lo,end=hi,rows=rows)
                require(model_digest(m)==q["model_sha256"],"original model restored")
                a.output.mkdir(parents=True,exist_ok=True)
                exclusive_json(a.output/f"rows_{lo:06d}.json",result)
            else:
                tok=spm.SentencePieceProcessor(model_file=str(assets["tokenizer"]))
                result=dict(identity=identity,**decode_probe(m,tok,reg,a))
                require(model_digest(m)==q["model_sha256"],"model identity")
                exclusive_json(a.output,result)
        require(sha(cp)==identity["checkpoint_sha256"] and sha(a.run/"registration.json")==registration,
                "source changed")
        print(json.dumps(result,allow_nan=False))
if __name__=="__main__":main()
