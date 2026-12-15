"""Export clock-matched neural targets for the existing FlyStudent learner.
Spike traces are detached geometry supervision, not motor action labels.
Only zero-lag causal boundaries in this first training contract. The lag
audit may diagnose delayed correspondence, but does not select training
labels from future events. No live CNS or LILA opened here.
"""
import argparse,json,time
from pathlib import Path
import torch
from scripts.x369_plato_local import digest,pinned,atomic_save
from scripts.x369_audit_timed_cns import join
from scripts.train_lila_dense_gpu_smoke import assert_gpu

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--manifest-sha",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cuda");a=p.parse_args();start=time.monotonic()
    if digest(a.manifest)!=a.manifest_sha:raise ValueError("manifest identity")
    s=json.loads(a.manifest.read_bytes());base=a.manifest.parent
    if s["schema"]!="x369.temporal-alignment.v1" or s["lag"]!=0:
        raise ValueError("zero-lag causal training boundary only")
    if torch.device(a.device).type=="cuda":assert_gpu()
    bank=json.loads(pinned(base,s["training_bank"]).read_bytes())
    ids=[e["id"] for e in bank if e["split"]=="train"]
    if not ids or len(set(ids))!=len(ids):raise ValueError("unique train episodes")
    if any(q["word"]["sha256"]!=s["training_bank"]["sha256"] for q in s["episodes"]):
        raise ValueError("same exact body word bank")
    if set(q["episode_id"] for q in s["episodes"])!=set(ids) or len(s["episodes"])!=len(ids):
        raise ValueError("exact train coverage; exclude heldout events")
    eps=join(base,s,a.device)
    rows=[];width=None;total=0
    for e in eps:
        x=torch.as_tensor(e["cns"]).detach().cpu().float()
        if e["split"]!="train" or x.ndim!=2 or not 0<x.shape[1]<=2048 or not torch.isfinite(x).all():
            raise ValueError("finite compact train geometry")
        if width is None:width=x.shape[1]
        if width!=x.shape[1]:raise ValueError("same signal chart")
        total+=len(x)
        if total>4096:raise ValueError("bounded target bank")
        rows.append(dict(id=e["id"],keys=x))
    atomic_save(a.output,dict(schema="x369.fly-timed-geometry-keys.v1",
        bank_sha=s["training_bank"]["sha256"],manifest_sha=a.manifest_sha,
        signal_kind=s["signal_kind"],cns_revision=s["cns_revision"],
        clock_revision=s["clock_revision"],port_revision=s["port_revision"],
        lag_decisions=0,rows=rows,geometry_only=True,seconds=time.monotonic()-start))
    print(json.dumps(dict(rows=total,width=width,sha256=digest(a.output))),flush=True)
if __name__=="__main__":main()
