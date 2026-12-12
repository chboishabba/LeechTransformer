"""Bounded local Plato-key experiment on the original active LeechGPT.

External donors are captured separately; recipient never loads teacher
weights. Each invocation handles one admitted prompt range. This is an
experiment runner, not an original Stanford dataset reproduction.
"""
import argparse, hashlib, json, time
from pathlib import Path
import torch
from scripts.x369_plato_intervention import (
    Fact, validate_facts, matched_position, capture_key, completion, layer_map,
    choose_layer_pair, aligned_key_barycentre)
from scripts.x369_p0_active import load_model, mode_contract
from scripts.train_lila_dense_gpu_smoke import assert_gpu


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()


def pinned(base,spec):
    p=(base/spec["path"]).resolve()
    if digest(p)!=spec["sha256"]:raise ValueError("source hash mismatch")
    return p


def atomic_save(path,obj):
    # Exclusive final name; do not overwrite existing receipt.
    import os
    temp=path.with_name(path.name+".partial")
    with temp.open("xb") as f:
        torch.save(obj,f);f.flush();os.fsync(f.fileno())
    os.link(temp,path);temp.unlink()


def progress(start,n,total):
    elapsed=max(time.monotonic()-start,1e-9)
    print(json.dumps(dict(completed=n,total=total,rate=n/elapsed,
                          eta_seconds=(total-n)*elapsed/max(n,1))),flush=True)


def open_source(spec,base):
    assert_gpu()
    device=torch.device("cuda:0")
    if spec["kind"]=="lila":
        import sentencepiece as spm
        model=load_model(pinned(base,spec["checkpoint"]),
                         pinned(base,spec["config"]) if spec.get("config") else None).to(device)
        kw=mode_contract(model,spec["mode"])["forward_kwargs"]
        tok=spm.SentencePieceProcessor(model_file=str(pinned(base,spec["tokenizer"])))
        if tok.get_piece_size()!=model.cfg.vocab_size:raise ValueError("vocabulary mismatch")
        return model,model.blocks,lambda x:model(x,**kw)[0],tok.encode,tok.decode,tok.eos_id(),model.cfg.block_size
    if spec["kind"]!="hf":raise ValueError("source kind")
    # The explicit inventory must cover the entire local directory. No
    # trust_remote_code, no downloads, no unpinned adapter/config/tokenizer.
    root=(base/spec["directory"]).resolve()
    files=spec["files"]
    if set(files)!={str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}:
        raise ValueError("incomplete teacher file inventory")
    if not files or any(digest(root/p)!=h for p,h in files.items()):
        raise ValueError("teacher bytes mismatch")
    from transformers import AutoModelForCausalLM,AutoTokenizer
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    dtype={"float32":torch.float32,"float16":torch.float16}[spec["dtype"]]
    model=AutoModelForCausalLM.from_pretrained(root,local_files_only=True,trust_remote_code=False,
                    torch_dtype=dtype,attn_implementation="eager",use_safetensors=True).to(device).eval()
    layers=model.get_submodule(spec["layers"])
    eos=tok.eos_token_id
    if type(eos)is not int:raise ValueError("explicit single EOS required")
    return model,layers,lambda x:model(input_ids=x,use_cache=False).logits,lambda t:tok.encode(t,add_special_tokens=False),lambda x:tok.decode(x,skip_special_tokens=True),eos,int(spec["context_limit"])


def mapped_key(m,index):
    if "left" in m:
        from scripts.x369_plato_bounds import predict_reduced_rank
        return predict_reduced_rank(m,m["keys"][index])
    return m["recipient_mean"]+m["scale"]*((m["keys"][index]-m["donor_mean"])@m["rotation"])


def run(a):
    spec=json.loads(a.manifest.read_bytes())
    if spec["schema"]!="x369.plato-local.v1":raise ValueError("manifest schema")
    base=a.manifest.parent
    facts_path=pinned(base,spec["facts"])
    facts=[Fact(**f) for f in json.loads(facts_path.read_bytes())]
    validate_facts(facts)
    if a.action=="fit":
        fit_packet(a,spec,facts,base)
        return
    if a.action=="targets":
        from scripts.x369_plato_persistent import train_targets
        import sentencepiece as spm
        packet=torch.load(pinned(base,spec["fit"]),map_location="cpu",weights_only=True)
        if packet["schema"]!="x369.plato-fit.v1" or packet["facts_sha256"]!=spec["facts"]["sha256"]:
            raise ValueError("target fit identity")
        selected=torch.load(pinned(base,spec["selection"]),map_location="cpu",weights_only=True)
        if (selected["schema"]!="x369.plato-selection.v1" or selected["selection_split"]!="dev"
            or selected["facts_sha256"]!=spec["facts"]["sha256"]
            or selected["selected_fit_sha256"]!=spec["fit"]["sha256"]):
            raise ValueError("target export requires frozen dev selection")
        source=packet["recipient_source"]
        if source["kind"]!="lila" or source["tokenizer"]["sha256"]!=spec["tokenizer"]["sha256"]:
            raise ValueError("target recipient tokenizer")
        tok=spm.SentencePieceProcessor(model_file=str(pinned(base,spec["tokenizer"])))
        result=train_targets(packet,facts,tok.encode)
        result.update(fit_sha256=spec["fit"]["sha256"],selection_sha256=spec["selection"]["sha256"])
        atomic_save(a.output,result)
        return
    model,layers,forward,encode,decode,eos,limit=open_source(spec["source"],base)
    indices=spec["layers"]
    if not indices or len(set(indices))!=len(indices) or any(type(i)is not int or not 0<=i<len(layers) for i in indices):
        raise ValueError("source layers")
    if a.start is None or a.stop is None or not 0<=a.start<a.stop<=len(facts):raise ValueError("bounded row range")
    device=next(model.parameters()).device
    packet=None
    if a.action=="evaluate":
        packet=torch.load(pinned(base,spec["fit"]),map_location="cpu",weights_only=True)
        if spec["evaluate_split"]=="heldout":
            selected=torch.load(pinned(base,spec["selection"]),map_location="cpu",weights_only=True)
            if (selected["schema"]!="x369.plato-selection.v1" or selected["selection_split"]!="dev" or
                selected["facts_sha256"]!=spec["facts"]["sha256"] or selected["selected_fit_sha256"]!=spec["fit"]["sha256"]):
                raise ValueError("heldout requires frozen dev selection")
        elif spec["evaluate_split"]!="dev":raise ValueError("evaluation split")
    started=time.monotonic()
    rows=[]
    for i in range(a.start,a.stop):
        f=facts[i]
        ids,pos=matched_position(encode,f.text,f.end)
        if len(ids)+spec["max_tokens"]>limit:raise ValueError("context length")
        ids=torch.tensor([ids],device=device,dtype=torch.long)
        if a.action=="capture":
            keys={l:capture_key(layers[l],lambda:forward(ids),pos).float().cpu() for l in indices}
            out=completion(layers[indices[0]],forward,ids,pos,None,max_tokens=spec["max_tokens"],eos=eos)
            rows.append(dict(index=i,keys=keys,baseline=decode(out)))
        elif a.action=="standalone":
            if spec["source"]["kind"]!="lila" or f.split!=spec["evaluate_split"] or f.split not in ("dev","heldout"):
                raise ValueError("standalone recipient and evaluation split")
            out=completion(layers[indices[0]],forward,ids,pos,None,max_tokens=spec["max_tokens"],eos=eos)
            rows.append(dict(index=i,completion=decode(out),target=f.answer))
        else:
            # Fit and selection packets are precomputed from disjoint shards.
            if packet["schema"]!="x369.plato-fit.v1" or packet["facts_sha256"]!=spec["facts"]["sha256"]:raise ValueError("fact identity")
            if packet["recipient_capture_manifest_sha256"]!=spec["recipient_capture_manifest_sha256"]:raise ValueError("recipient identity")
            if packet["recipient_source"]!=spec["source"]:raise ValueError("recipient source mismatch")
            if f.split!=spec["evaluate_split"]:raise ValueError("evaluation split mismatch")
            # Each entry: frozen map tensors and all donor keys in fact order.
            donor_i=packet["swap_indices"][i]
            g=facts[donor_i]
            if g.relation!=f.relation or g.subject==f.subject or g.split!=f.split or g.answer==f.answer:
                raise ValueError("same-relation distinct-answer swap")
            l=packet["recipient_layer"]
            if l not in indices:raise ValueError("recipient layer not admitted")
            keys=[]
            for m in packet["maps"]:
                key=mapped_key(m,donor_i)
                keys.append(key.to(device))
            common,_=aligned_key_barycentre(torch.stack(keys),torch.tensor(packet["weights"],device=device))
            baseline=completion(layers[l],forward,ids,pos,None,max_tokens=spec["max_tokens"],eos=eos)
            result=completion(layers[l],forward,ids,pos,common,max_tokens=spec["max_tokens"],eos=eos)
            selfkey=packet["recipient_keys"][donor_i].to(device)
            selfswap=completion(layers[l],forward,ids,pos,selfkey,max_tokens=spec["max_tokens"],eos=eos)
            controls=[completion(layers[l],forward,ids,pos,key,max_tokens=spec["max_tokens"],eos=eos) for key in keys]
            # A fixed shuffled source-row control: unrelated to target subject.
            wrong=packet["shuffle_indices"][i]
            shuffled=[]
            for m in packet["maps"]:
                key=mapped_key(m,wrong)
                shuffled.append(key.to(device))
            noise,_=aligned_key_barycentre(torch.stack(shuffled),torch.tensor(packet["weights"],device=device))
            randomswap=completion(layers[l],forward,ids,pos,noise,max_tokens=spec["max_tokens"],eos=eos)
            bank=[]
            if "bank_indices" in spec:
                bank_ids=spec["bank_indices"]
                if not bank_ids or len(set(bank_ids))!=len(bank_ids) or any(type(j)is not int or j not in packet["fit_ids"] for j in bank_ids):
                    raise ValueError("fixed train-only bank indices")
                for j in bank_ids:
                    bank_keys=[mapped_key(m,j).to(device) for m in packet["maps"]]
                    bank_mean,_=aligned_key_barycentre(torch.stack(bank_keys),torch.tensor(packet["weights"],device=device))
                    candidates=[("recipient",packet["recipient_keys"][j].to(device)),
                                ("fused",bank_mean)]+[(str(k),v) for k,v in enumerate(bank_keys)]
                    for name,value in candidates:
                        result_bank=completion(layers[l],forward,ids,pos,value,max_tokens=spec["max_tokens"],eos=eos)
                        bank.append(dict(index=j,kind=name,text=decode(result_bank)))
            rows.append(dict(index=i,donor_index=donor_i,baseline=decode(baseline),patched=decode(result),
                selfswap=decode(selfswap),individual=[decode(x) for x in controls],
                shuffled=decode(randomswap),target=g.answer,
                recipient_donor_baseline=packet["recipient_baseline"][donor_i],
                donor_baselines=[m["baseline"][donor_i] for m in packet["maps"]],bank=bank))
        progress(started,len(rows),a.stop-a.start)
    atomic_save(a.output,dict(schema="x369.plato-shard.v1",manifest_sha256=digest(a.manifest),
                  facts_sha256=spec["facts"]["sha256"],source=spec["source"],action=a.action,
                  start=a.start,stop=a.stop,rows=rows,
                  fit_sha256=spec["fit"]["sha256"] if a.action=="evaluate" else None))


def fit_packet(a,spec,facts,base):
    from scripts.x369_teacher_geometry import fit_plato_key
    def reopen(group):
        rows={}
        for ref in group["shards"]:
            x=torch.load(pinned(base,ref),map_location="cpu",weights_only=True)
            if (x["schema"]!="x369.plato-shard.v1" or x["action"]!="capture" or
                    x["facts_sha256"]!=spec["facts"]["sha256"] or x["manifest_sha256"]!=group["capture_manifest_sha256"] or
                    x["source"]!=group["source"]):
                raise ValueError("capture shard identity")
            if [r["index"] for r in x["rows"]]!=list(range(x["start"],x["stop"])):
                raise ValueError("capture index coverage")
            for row in x["rows"]:
                i=row["index"]
                if i in rows:raise ValueError("overlapping capture shard")
                rows[i]=row
        if set(rows)!=set(range(len(facts))):raise ValueError("incomplete capture")
        return (torch.stack([rows[i]["keys"][group["layer"]] for i in range(len(facts))]),
                [rows[i]["baseline"] for i in range(len(facts))])
    fit_ids=[i for i,f in enumerate(facts) if f.split=="train"]
    recipient=spec["recipient"]
    rk,rb=reopen(recipient)
    rk=rk.double()
    maps=[]
    for group in spec["donors"]:
        dk,db=reopen(group)
        dk=dk.double()
        metadata=dict(keys=dk.float(),baseline=db,source=group["source"],layer=group["layer"])
        if "rank" in group:
            from scripts.x369_plato_bounds import fit_reduced_rank_map
            m=fit_reduced_rank_map(dk[fit_ids],rk[fit_ids],group["rank"])
            metadata.update({k:v.float() if isinstance(v,torch.Tensor) else v for k,v in m.items()})
            metadata["map_kind"]="reduced_rank_regression"
        else:
            m=fit_plato_key(dk[fit_ids],rk[fit_ids])
            metadata.update(donor_mean=m.donor_mean.float(),
                recipient_mean=m.recipient_mean.float(),rotation=m.rotation.float(),scale=m.scale.float(),
                map_kind="stanford_scaled_procrustes")
        maps.append(metadata)
    weights=torch.tensor(spec["weights"],dtype=torch.float32)
    if not maps or weights.shape!=(len(maps),) or not bool(torch.isfinite(weights).all() and (weights>=0).all()) or not torch.allclose(weights.sum(),weights.new_tensor(1.)):
        raise ValueError("admitted convex donor weights")
    swap=[];shuffled=[]
    for i,f in enumerate(facts):
        peers=[j for j,g in enumerate(facts) if g.split==f.split and g.relation==f.relation and g.subject!=f.subject and g.answer!=f.answer]
        if len(peers)<2:raise ValueError("need two distinct-answer peer facts per relation/split")
        swap.append(peers[0]);shuffled.append(peers[1])
    atomic_save(a.output,dict(schema="x369.plato-fit.v1",facts_sha256=spec["facts"]["sha256"],
        recipient_capture_manifest_sha256=recipient["capture_manifest_sha256"],recipient_source=recipient["source"],
        recipient_layer=recipient["layer"],recipient_keys=rk.float(),recipient_baseline=rb,maps=maps,weights=weights.tolist(),
        swap_indices=swap,shuffle_indices=shuffled,fit_ids=fit_ids,
        fit_manifest_sha256=digest(a.manifest)))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["capture","fit","evaluate","targets","standalone"])
    p.add_argument("--manifest",required=True,type=Path)
    p.add_argument("--start",type=int)
    p.add_argument("--stop",type=int)
    p.add_argument("--output",required=True,type=Path)
    run(p.parse_args())

if __name__=="__main__":main()
