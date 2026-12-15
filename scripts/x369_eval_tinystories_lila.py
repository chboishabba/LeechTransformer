"""One pinned TinyStories completion row on actual LILA, matched to CNS.
Ordinary native token IDs and causal next-token CE; same prefix, targets
and greedy length as the existing x369_reverse_campaign.evaluate.
No teacher assistance at inference. Separate frozen evaluation process.
"""
import argparse,json,math,time
from pathlib import Path
import torch
from scripts.x369_plato_local import pinned,digest,open_source
from scripts.x369_capture_reverse_keys import read_bank,tensors
from scripts.x369_flybody_b0 import publish

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--manifest-sha",required=True);p.add_argument("--index",type=int,required=True)
    p.add_argument("--split",choices=("dev","heldout"),required=True);a=p.parse_args()
    start=time.monotonic()
    if digest(a.manifest)!=a.manifest_sha:raise ValueError("manifest identity")
    s=json.loads(a.manifest.read_bytes());base=a.manifest.parent
    if s["schema"]!="x369.tinystories-lila-eval.v1" or s["lila"]["kind"]!="lila":
        raise ValueError("registered native comparator")
    vocab=json.loads(pinned(base,s["vocabulary"]).read_bytes());mapping=vocab["lila_token_ids"]
    if (vocab["schema"]!="x369.tinystories-identity-vocab.v1"
        or vocab["tokenizer_sha256"]!=s["lila"]["tokenizer"]["sha256"]
        or mapping!=[[i] for i in range(len(mapping))]):raise ValueError("identical tokenizer")
    bank=read_bank(pinned(base,s["bank"]),len(mapping),s["max_symbols"])
    if not 0<=a.index<len(bank) or bank[a.index]["split"]!=a.split or bank[a.index]["domain"]!="tinystories":
        raise ValueError("registered evaluation row")
    row=bank[a.index];model,_,forward,_,decode,_,limit=open_source(s["lila"],base);model.eval()
    if len(mapping)!=model.cfg.vocab_size or len(row["prefix"])+len(row["answer"])>limit:
        raise ValueError("source context/vocabulary")
    torch.cuda.reset_peak_memory_stats()
    x,y=tensors(row,"cuda:0");logits=forward(x);mask=y!=-100
    ce=float(torch.nn.functional.cross_entropy(logits[mask],y[mask]))
    word=list(row["prefix"]);pred=[]
    for _ in row["answer"]:
        z=forward(torch.tensor([word],device=x.device,dtype=torch.long))
        token=int(z[0,-1].argmax());pred.append(token);word.append(token)
    if not math.isfinite(ce):raise ValueError("nonfinite score")
    torch.cuda.synchronize()
    publish(a.output,dict(schema="x369.tinystories-lila.eval.v1",manifest_sha=a.manifest_sha,
        bank_sha=s["bank"]["sha256"],vocabulary_sha=s["vocabulary"]["sha256"],source=s["lila"],
        index=a.index,id=row["id"],family=row["family"],domain=row["domain"],split=a.split,
        teacher_forced_ce=ce,target_tokens=len(row["answer"]),prediction=pred,answer=row["answer"],
        exact=pred==row["answer"],decoded_prediction=decode(pred),decoded_answer=decode(row["answer"]),
        live_donor=False,seconds=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated()))
if __name__=="__main__":main()
