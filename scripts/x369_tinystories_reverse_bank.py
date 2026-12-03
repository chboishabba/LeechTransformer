"""Use the same ordinary packed TinyStories tokens in the existing CNS recipient.
Identity symbol mapping: no extra tokenizer or labels. Short continuations
are a bounded next-token/completion experiment, not full story pretraining.
Preparation reads all split arrays to exclude exact duplicate prompts; the
existing trainer samples only declared train rows, not a security lockbox.
"""
import argparse,json,random
from collections import Counter
from pathlib import Path
import numpy as np
from scripts.x369_corpus_admission import require,digest,strict_json
from scripts.gfx803_moe_gpu_gate import file_sha256 as sha

def build(root,prov,manifest,*,prefix,length,counts,seed):
    m=strict_json(manifest);p=strict_json(prov)
    require(m["schema"]=="x369.corpus.v1" and p["schema"]=="x369.local-token-windows.v1"
        and p["manifest_sha256"]==digest(manifest) and p["known_lineage_isolation"] is True,"admitted packed corpus")
    require(type(prefix)is int and type(length)is int and 1<=prefix<length<=p["length"]
        and length<=256 and set(counts)=={"train","development","heldout"}
        and all(type(v)is int and 1<=v<=4096 for v in counts.values()),"bounded registered task bank")
    assets={a["id"]:a for a in m["assets"]}
    require(len(assets)==len(m["assets"]),"unique assets")
    owners={};candidates={};freq=Counter();group_split={}
    for split in counts:
        path=root/(split+"_ids.npy");require(sha(path)==p["array_sha256"][split],"same token array")
        x=np.load(path,mmap_mode="r",allow_pickle=False);ix=p["index"][split]
        require(x.dtype==np.int64 and x.shape==(p["counts"][split],p["length"]) and len(ix)==len(x),"packed word shape")
        rows=[]
        for i,r in enumerate(ix):
            a=assets[r["asset"]]
            require(a["split"]==split and r["family"]==a["family"],"same source family and split")
            require(group_split.setdefault(a["group"],split)==split,"group leakage")
            if a["family"]!="tinystories":continue
            w=tuple(map(int,x[i,:length]));require(all(0<=z<p["vocab"] for z in w),"token IDs")
            key=w[:prefix];freq[key]+=1
            owners.setdefault(key,set()).add(split)
            rows.append((i,a,r,w))
        candidates[split]=rows
    bank=[];sources=[];selected={}
    for n,split in enumerate(counts):
        rows=[v for v in candidates[split] if freq[v[3][:prefix]]==1]
        random.Random(seed+104729*n).shuffle(rows)
        require(len(rows)>=counts[split],"insufficient distinct story prompts")
        selected[split]=counts[split]
        for i,a,r,w in rows[:counts[split]]:
            j="ts-"+digest((p["array_sha256"][split]+":"+str(i)).encode())
            bank.append(dict(id=j,family="tinystories:"+a["group"],domain="tinystories",
                split="dev" if split=="development" else split,prefix=list(w[:prefix]),answer=list(w[prefix:])))
            sources.append(dict(id=j,asset=r["asset"],token_start=r["token_start"],row=i,split=split))
    vocabulary=dict(schema="x369.tinystories-identity-vocab.v1",tokenizer_sha256=p["tokenizer_sha256"],
        lila_token_ids=[[i] for i in range(p["vocab"])])
    report=dict(schema="x369.tinystories-reverse-bank.v1",provenance_sha256=digest(prov),
        manifest_sha256=digest(manifest),tokenizer_sha256=p["tokenizer_sha256"],counts=selected,
        prefix=prefix,length=length,seed=seed,rows=sources,duplicate_prompt_count=sum(v>1 for v in freq.values()),
        unknown_near_duplicates_excluded=False,donor_pretraining_overlap_unknown=True)
    return bank,vocabulary,report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("corpus","manifest","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--provenance-sha",required=True);p.add_argument("--manifest-sha",required=True)
    p.add_argument("--prefix",type=int,default=16);p.add_argument("--length",type=int,default=32)
    p.add_argument("--seed",type=int,default=41)
    for k,n in (("train",128),("development",32),("heldout",64)):p.add_argument("--"+k+"-rows",type=int,default=n)
    a=p.parse_args();prov=(a.corpus/"provenance.json").read_bytes();m=a.manifest.read_bytes()
    require(digest(prov)==a.provenance_sha and digest(m)==a.manifest_sha,"input bytes")
    bank,vocab,r=build(a.corpus,prov,m,prefix=a.prefix,length=a.length,seed=a.seed,
        counts={k:getattr(a,k+"_rows") for k in ("train","development","heldout")})
    a.output.mkdir(mode=0o700,parents=True,exist_ok=False)
    for name,value in (("bank.json",bank),("vocabulary.json",vocab)):
        raw=(json.dumps(value,sort_keys=True)+"\n").encode()
        with (a.output/name).open("xb") as f:f.write(raw)
        r[name+"_sha256"]=digest(raw)
    with (a.output/"receipt.json").open("x") as f:json.dump(r,f,sort_keys=True,indent=2)
    print(json.dumps(dict(counts=r["counts"],bank_sha=r["bank.json_sha256"])),flush=True)
if __name__=="__main__":main()
