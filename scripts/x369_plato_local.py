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
                    torch_dtype=dtype,attn_implementation="eager").to(device).eval()
    layers=model.get_submodule(spec["layers"])
    eos=tok.eos_token_id
    if type(eos)is not int:raise ValueError("explicit single EOS required")
    return model,layers,lambda x:model(input_ids=x,use_cache=False).logits,lambda t:tok.encode(t,add_special_tokens=False),lambda x:tok.decode(x,skip_special_tokens=True),eos,int(spec["context_limit"])


def run(a):
    spec=json.loads(a.manifest.read_bytes())
    if spec["schema"]!="x369.plato-local.v1":raise ValueError("manifest schema")
    base=a.manifest.parent
    facts_path=pinned(base,spec["facts"])
    facts=[Fact(**f) for f in json.loads(facts_path.read_bytes())]
    validate_facts(facts)
    model,layers,forward,encode,decode,eos,limit=open_source(spec["source"],base)
    indices=spec["layers"]
    if not indices or len(set(indices))!=len(indices) or any(type(i)is not int or not 0<=i<len(layers) for i in indices):
        raise ValueError("source layers")
    if not 0<=a.start<a.stop<=len(facts):raise ValueError("bounded row range")
    device=next(model.parameters()).device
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
        else:
            # Fit and selection packets are precomputed from disjoint shards.
            fit_path=pinned(base,spec["fit"])
            packet=torch.load(fit_path,map_location="cpu",weights_only=True)
            if packet["facts_sha256"]!=spec["facts"]["sha256"]:raise ValueError("fact identity")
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
                key=m["recipient_mean"]+m["scale"]*((m["keys"][donor_i]-m["donor_mean"])@m["rotation"])
                keys.append(key.to(device))
            common,_=aligned_key_barycentre(torch.stack(keys),torch.tensor(packet["weights"],device=device))
            baseline=completion(layers[l],forward,ids,pos,None,max_tokens=spec["max_tokens"],eos=eos)
            result=completion(layers[l],forward,ids,pos,common,max_tokens=spec["max_tokens"],eos=eos)
            rows.append(dict(index=i,donor_index=donor_i,baseline=decode(baseline),patched=decode(result),target=g.answer))
        progress(started,len(rows),a.stop-a.start)
    atomic_save(a.output,dict(schema="x369.plato-shard.v1",manifest_sha256=digest(a.manifest),
                  facts_sha256=spec["facts"]["sha256"],source=spec["source"],action=a.action,
                  start=a.start,stop=a.stop,rows=rows))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["capture","evaluate"])
    p.add_argument("--manifest",required=True,type=Path)
    p.add_argument("--start",required=True,type=int)
    p.add_argument("--stop",required=True,type=int)
    p.add_argument("--output",required=True,type=Path)
    run(p.parse_args())

if __name__=="__main__":main()
