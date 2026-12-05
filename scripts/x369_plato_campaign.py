"""Resumable bounded Plato capture/evaluation; reuses P0's hard child limit.

Each shard is a separately published output. No background execution,
no network, no hidden teacher/student simultaneous residency.
"""
import argparse,json,time
from pathlib import Path
import torch
from scripts.x369_p0_learner import child,run_lock
from scripts.run_x369_ordered_campaign import exclusive_json
from scripts.x369_plato_local import digest,pinned
from scripts.x369_plato_intervention import Fact,validate_facts


def ranges(indices,chunk):
    out=[]
    for i in indices:
        if out and i==out[-1][1] and out[-1][1]-out[-1][0]<chunk:
            out[-1]=(out[-1][0],i+1)
        else:out.append((i,i+1))
    return out


def run(a):
    if not 0<a.timeout<=90 or a.chunk<1 or a.max_children<1:
        raise ValueError("bounded campaign")
    manifest=a.manifest.resolve();ms=digest(manifest)
    spec=json.loads(manifest.read_bytes())
    facts=[Fact(**r) for r in json.loads(pinned(manifest.parent,spec["facts"]).read_bytes())]
    validate_facts(facts)
    indices=[i for i,f in enumerate(facts) if a.action=="capture" or f.split==spec["evaluate_split"]]
    jobs=ranges(indices,a.chunk)
    if not jobs:raise ValueError("no rows")
    d=a.output.resolve()
    reg=dict(schema="x369.plato-campaign.v1",manifest_sha256=ms,
             action=a.action,chunk=a.chunk,ranges=[list(j) for j in jobs])
    with run_lock(d):
        d.mkdir(parents=True,exist_ok=True)
        rp=d/"registration.json"
        if rp.exists():
            if json.loads(rp.read_bytes())!=reg:raise ValueError("campaign registration changed")
        else:
            if any(d.iterdir()):raise ValueError("unregistered output")
            exclusive_json(rp,reg)
        start=time.monotonic();count=0;refs=[]
        for lo,hi in jobs:
            path=d/f"rows_{lo:08d}_{hi:08d}.pt"
            receipt=path.with_suffix(".json")
            if receipt.exists():
                rec=json.loads(receipt.read_bytes())
                if not path.exists() or rec["sha256"]!=digest(path) or rec["manifest_sha256"]!=ms or rec["range"]!=[lo,hi]:
                    raise ValueError("changed shard receipt")
            else:
                if path.exists() or path.with_name(path.name+".partial").exists():
                    raise ValueError("orphan output; preserve and inspect before a fresh run")
                if count>=a.max_children:break
                if digest(manifest)!=ms:raise ValueError("changed manifest")
                child("scripts.x369_plato_local",[a.action,"--manifest",manifest,
                      "--start",lo,"--stop",hi,"--output",path],a.timeout)
                count+=1
                q=torch.load(path,map_location="cpu",weights_only=True)
                if (q["schema"]!="x369.plato-shard.v1" or q["manifest_sha256"]!=ms
                    or q["action"]!=a.action or q["facts_sha256"]!=spec["facts"]["sha256"]
                    or q["source"]!=spec["source"] or [q["start"],q["stop"]]!=[lo,hi]
                    or [r["index"] for r in q["rows"]]!=list(range(lo,hi))):
                    raise ValueError("child artifact identity")
                rec=dict(sha256=digest(path),manifest_sha256=ms,range=[lo,hi])
                exclusive_json(receipt,rec)
            refs.append(dict(path=str(path),sha256=rec["sha256"]))
            elapsed=max(time.monotonic()-start,1e-9)
            print(json.dumps(dict(shards_done=len(refs),shards_total=len(jobs),
                  new_children=count,children_per_second=count/elapsed,
                  eta_seconds=(len(jobs)-len(refs))*elapsed/count if count else None)),flush=True)
        print(json.dumps(dict(status="complete" if len(refs)==len(jobs) else "in_progress",
                              shards=refs,manifest_sha256=ms)))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["capture","evaluate","standalone"])
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--chunk",type=int,default=1);p.add_argument("--max-children",type=int,default=8)
    p.add_argument("--timeout",type=float,default=90)
    run(p.parse_args())

if __name__=="__main__":main()
