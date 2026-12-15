"""Independent full effective-weight source symbol evaluation.
Same learned symbol ports in original and patched arms; source graph
streamed on native GPU, no LILA or compact recurrent step at inference.
One held-out word per process; do not promote to upstream theta parity.
"""
import argparse,json,time
from pathlib import Path
import torch
from scripts.x369_plato_local import pinned,digest
from scripts.x369_reverse_campaign import restore,SCHEMA
from scripts.x369_capture_reverse_keys import read_bank
from scripts.x369_replay_reduced_connectome import source_step
from scripts.train_lila_dense_gpu_smoke import assert_gpu
from models.x369_reduced_connectome import to_wave
from scripts.x369_flybody_b0 import publish

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    for k in ("manifest","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--manifest-sha",required=True);p.add_argument("--arm",choices=("original","overlay"),required=True)
    p.add_argument("--index",type=int,required=True);p.add_argument("--split",choices=("dev","heldout"),required=True)
    p.add_argument("--soft-seconds",type=float,default=75.);a=p.parse_args();start=time.monotonic()
    if digest(a.manifest)!=a.manifest_sha or not 0<a.soft_seconds<=85:raise ValueError("registered evaluation")
    s=json.loads(a.manifest.read_bytes());base=a.manifest.parent
    if s["schema"]!="x369.full-source-symbol.v1" or not 1<=s["edge_chunk"]<=262144:raise ValueError("bounded source evaluation")
    mp=pinned(base,s["reverse_manifest"]);m=json.loads(mp.read_bytes());mb=mp.parent
    def load(k):return torch.load(pinned(base,s[k]),map_location="cpu",weights_only=True,mmap=True)
    cp,src,basis,target=load("learned"),load("source"),load("basis"),load("target")
    if (m["schema"]!="x369.reverse-campaign.v1" or cp["schema"]!=SCHEMA or cp["revision"]!=len(m["schedule"])
        or cp["manifest_sha"]!=s["reverse_manifest"]["sha256"] or cp["architecture"]["source_identity"]!=m["compact"]["hot"]["sha256"]
        or src["schema"]!="dashi.cns.lila.transport.v1" or basis["schema"]!="cns.compact.basis.v1"
        or target["schema"]!="malecns.sampled-writeback-target.v1" or target["learned_sha"]!=s["learned"]["sha256"]
        or target["source_sha"]!=s["source"]["sha256"] or target["basis_sha"]!=s["basis"]["sha256"]
        or basis["source_sha"]!=s["source"]["sha256"] or m["compact"]["connectome"]["sha256"]!=s["source"]["sha256"]):
        raise ValueError("same source recipient revision")
    overlay=None
    if a.arm=="overlay":
        ov=load("overlay")
        if (ov["schema"]!="malecns.sampled-weight-overlay.v1" or ov["complete_sampled_row_family"] is not True
            or ov["source_sha"]!=s["source"]["sha256"] or ov["basis_sha"]!=s["basis"]["sha256"]
            or ov["target_sha"]!=s["target"]["sha256"]):raise ValueError("same complete sampled overlay")
        ids=ov["edge_ids"];w=src["weights"]
        if (ids.dtype!=torch.long or ids.ndim!=1 or bool(((ids<0)|(ids>=len(w))).any())
            or bool((ids[1:]<=ids[:-1]).any()) or ov["before"].dtype!=w.dtype or ov["after"].dtype!=w.dtype
            or ov["after"].shape!=ids.shape or ov["before"].shape!=ids.shape
            or not torch.equal(w[ids].contiguous().view(torch.uint8),ov["before"].contiguous().view(torch.uint8))
            or not bool(torch.isfinite(ov["after"]).all())):raise ValueError("original source edge words")
        overlay=(ids,ov["after"])
    vocab=json.loads(pinned(mb,m["vocabulary"]).read_bytes())
    bank=read_bank(pinned(mb,m["bank"]),len(vocab["lila_token_ids"]),m["max_symbols"])
    if not 0<=a.index<len(bank) or bank[a.index]["split"]!=a.split:raise ValueError("frozen evaluation cohort")
    row=bank[a.index];assert_gpu();torch.cuda.reset_peak_memory_stats()
    model=restore(cp,"cuda:0");Q=basis["basis"]["Q"].to("cuda:0");order=src["order"]
    if order.dtype!=torch.long or not torch.equal(order.sort().values,torch.arange(len(order))) or Q.shape!=(len(order),model.core.n):
        raise ValueError("source order")
    inv=torch.empty_like(order);inv[order]=torch.arange(len(order))
    sensors=inv[torch.tensor(target["ports"]["sensors"],dtype=torch.long)].to(Q.device)
    if len(sensors)!=model.input_map.embedding_dim or Q.dtype!=src["weights"].dtype or Q.dtype!=model.core.B.dtype:
        raise ValueError("same source sensory chart")
    x=Q.new_zeros((len(order),1))
    def step(token,x):
        u=model.input_map(torch.tensor([token],device=Q.device)).tanh().T
        x=source_step(x,u,sensors,src["rows"],src["cols"],src["weights"],src["identity"]["alpha"],
            s["edge_chunk"],deadline=start+a.soft_seconds,overlay=overlay)
        return x,model.output_map(to_wave((Q.T@x).T))
    for token in row["prefix"]:x,logits=step(token,x)
    pred=[]
    for i in range(len(row["answer"])):
        token=int(logits.argmax(-1).item());pred.append(token)
        if i+1<len(row["answer"]):x,logits=step(token,x)
    torch.cuda.synchronize()
    result=dict(schema="x369.full-source-symbol.eval.v1",manifest_sha=a.manifest_sha,arm=a.arm,
        source_sha=s["source"]["sha256"],overlay_sha=s["overlay"]["sha256"] if overlay is not None else None,
        learned_sha=s["learned"]["sha256"],id=row["id"],domain=row["domain"],split=a.split,
        prediction=pred,answer=row["answer"],exact=pred==row["answer"],live_lila=False,
        compact_recurrence_used=False,upstream_theta_written=False,seconds=time.monotonic()-start,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    publish(a.output,result)
if __name__=="__main__":main()
