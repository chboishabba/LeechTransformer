"""Revision-bound symbolic words and causal native LILA key capture.
Only the capture process opens LILA. A finite engineering symbol dictionary
maps each symbol to a nonempty sequence of *actual* LILA tokenizer IDs.
This explicit concatenated-token protocol is not ordinary text tokenization.
Answer tokens are never part of their own predicting prefix.
"""
import argparse,json,time
from pathlib import Path
import torch
from scripts.x369_plato_local import pinned,digest,atomic_save,open_source,progress
from scripts.x369_p0_active import mode_contract

def read_bank(path,vocab_size,max_symbols):
    bank=json.loads(path.read_bytes());ids=set();families={};words=set();prompts=set()
    if not isinstance(bank,list) or not bank or type(max_symbols)is not int or max_symbols<2:
        raise ValueError("registered finite word bank")
    for r in bank:
        if (not r["id"] or r["id"] in ids or not r["family"] or not r["domain"]
                or r["split"] not in ("train","dev","heldout")):raise ValueError("word identity")
        ids.add(r["id"])
        if families.setdefault(r["family"],r["split"])!=r["split"]:raise ValueError("family leakage")
        word=r["prefix"]+r["answer"]
        if (not r["prefix"] or not r["answer"] or len(word)>max_symbols
                or any(type(i)is not int or not 0<=i<vocab_size for i in word)):
            raise ValueError("bounded symbol word")
        k=(tuple(r["prefix"]),tuple(r["answer"]))
        if k in words or k[0] in prompts:raise ValueError("duplicate or conflicting symbolic prompt")
        words.add(k);prompts.add(k[0])
    return bank

def tensors(row,device):
    p=row["prefix"];a=row["answer"];w=p+a
    return (torch.tensor([w[:-1]],dtype=torch.long,device=device),
            torch.tensor([[-100]*(len(p)-1)+a],dtype=torch.long,device=device))

@torch.no_grad()
def capture_keys(model,word,mapping,kw):
    # One fresh forward per causal boundary: no future hidden-state
    # leakage even if a source mode has unusual within-block attention.
    ids=[];keys=[]
    for symbol in word:
        ids.extend(mapping[symbol])
        if len(ids)>model.cfg.block_size:raise ValueError("source context budget")
        x=torch.tensor([ids],device=model.tok_emb.weight.device,dtype=torch.long)
        _,h,_,_=model(x,**kw)
        if h.ndim!=3 or h.shape[:2]!=x.shape:raise ValueError("native hidden boundary")
        keys.append(h[0,-1].detach().cpu())
    return torch.stack(keys)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--manifest-sha",required=True)
    p.add_argument("--start",type=int,required=True);p.add_argument("--stop",type=int,required=True)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if digest(a.manifest)!=a.manifest_sha:raise ValueError("capture manifest")
    s=json.loads(a.manifest.read_bytes());base=a.manifest.parent
    if s["schema"]!="x369.reverse-capture.v1" or s["lila"]["kind"]!="lila":raise ValueError("native source")
    vocab=json.loads(pinned(base,s["vocabulary"]).read_bytes());mapping=vocab["lila_token_ids"]
    if (not isinstance(mapping,list) or len(mapping)<2 or any(not isinstance(m,list) or not m for m in mapping)
            or len({tuple(m) for m in mapping})!=len(mapping)):raise ValueError("explicit distinct symbol mapping")
    if vocab.get("schema")=="x369.tinystories-identity-vocab.v1":
        if vocab["tokenizer_sha256"]!=s["lila"]["tokenizer"]["sha256"] or mapping!=[[i] for i in range(len(mapping))]:
            raise ValueError("same native TinyStories tokenizer and identity mapping")
    bank=read_bank(pinned(base,s["bank"]),len(mapping),s["max_symbols"])
    if not 0<=a.start<a.stop<=len(bank) or a.stop-a.start>64:raise ValueError("bounded row shard")
    if any(r["split"]!="train" for r in bank[a.start:a.stop]):raise ValueError("train targets only")
    model,*_=open_source(s["lila"],base);model.eval()
    if any(type(i)is not int or not 0<=i<model.cfg.vocab_size for m in mapping for i in m):
        raise ValueError("source tokenizer range")
    # Different symbol prompts must not collapse to identical LILA input.
    expanded=set()
    for r in bank:
        key=tuple(i for sym in r["prefix"] for i in mapping[sym])
        if key in expanded:raise ValueError("tokenized causal prompt collision")
        expanded.add(key)
    kw=mode_contract(model,s["lila"]["mode"])["forward_kwargs"]
    started=time.monotonic();rows=[]
    for r in bank[a.start:a.stop]:
        w=(r["prefix"]+r["answer"])[:-1]
        keys=capture_keys(model,w,mapping,kw)
        rows.append(dict(id=r["id"],word=w,keys=keys))
        progress(started,len(rows),a.stop-a.start)
    atomic_save(a.output,dict(schema="x369.reverse-keys.v1",manifest_sha=a.manifest_sha,
        bank_sha=s["bank"]["sha256"],vocabulary_sha=s["vocabulary"]["sha256"],
        source=s["lila"],rows=rows))
if __name__=="__main__":main()
