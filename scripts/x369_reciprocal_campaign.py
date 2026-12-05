"""Hard-bounded sequential supervisor for reciprocal learning stages.
Reuse the existing P0 child timeout and exclusive run lock. No CI, no
background work. One committed checkpoint per complete update; orphan
artifacts refuse rather than being silently promoted or deleted.
"""
import argparse,json,time
from pathlib import Path
import torch
from scripts.x369_p0_learner import child,run_lock
from scripts.run_x369_ordered_campaign import exclusive_json
from scripts.x369_plato_local import digest

OWNERS={
    "calibration":("x369.fly-calibration.v1","scripts.x369_calibrate_fly_teacher","x369.fly-calibration.checkpoint.v1"),
    "fly":("x369.fly-transfer.v1","scripts.x369_fly_transfer_campaign","x369.fly-transfer.checkpoint.v1"),
    "reverse":("x369.reverse-campaign.v1","scripts.x369_reverse_campaign","x369.reverse.checkpoint.v1"),
}

def run(a):
    if not 0<a.timeout<=90 or not 1<=a.max_children<=128:raise ValueError("hard child budget")
    manifest=a.manifest.resolve();ms=digest(manifest);s=json.loads(manifest.read_bytes())
    schema,module,checkpoint=OWNERS[a.kind]
    if s["schema"]!=schema or not s["schedule"]:raise ValueError("registered learning owner")
    d=a.directory.resolve()
    reg=dict(schema="x369.reciprocal-supervisor.v1",manifest_sha=ms,kind=a.kind,
             updates=len(s["schedule"]),timeout=a.timeout)
    with run_lock(d):
        d.mkdir(parents=True,exist_ok=True);p=d/"registration.json"
        if p.exists():
            if json.loads(p.read_bytes())!=reg:raise ValueError("registration changed")
        else:
            if any(d.iterdir()):raise ValueError("unregistered output directory")
            exclusive_json(p,reg)
        parent=None;previous=None;new=0;start=time.monotonic();done=-1
        for revision in range(len(s["schedule"])+1):
            dest=d/f"revision_{revision:08d}.pt";receipt=dest.with_suffix(".json")
            if receipt.exists():
                r=json.loads(receipt.read_bytes())
                if (not dest.is_file() or r["manifest_sha"]!=ms or r["revision"]!=revision
                        or r["parent_sha"]!=parent or r["sha256"]!=digest(dest)):
                    raise ValueError("changed receipt chain")
            else:
                if dest.exists() or dest.with_name(dest.name+".partial").exists():
                    raise ValueError("orphan checkpoint; preserve and inspect")
                if new>=a.max_children:break
                if digest(manifest)!=ms:raise ValueError("changed manifest")
                args=["init" if revision==0 else "train","--manifest",manifest,
                      "--manifest-sha",ms,"--output",dest]
                if revision:args+=["--previous",previous,"--previous-sha",parent]
                if a.kind!="calibration":args+=["--soft-seconds",max(.01,a.timeout*.8)]
                child(module,args,a.timeout);new+=1
                if not dest.is_file():
                    print(json.dumps(dict(status="unpaid_child",last_revision=done,parent_sha=parent)),flush=True)
                    return
                q=torch.load(dest,map_location="cpu",weights_only=True,mmap=True)
                if (q["schema"]!=checkpoint or q["manifest_sha"]!=ms or q["revision"]!=revision
                        or q["parent_sha"]!=parent):raise ValueError("child checkpoint identity")
                if revision and q["result"].get("index")!=s["schedule"][revision-1]:
                    raise ValueError("child schedule mismatch")
                r=dict(manifest_sha=ms,revision=revision,parent_sha=parent,sha256=digest(dest),
                       bytes=dest.stat().st_size)
                del q
                exclusive_json(receipt,r)
            parent=r["sha256"];previous=dest;done=revision
            dt=max(time.monotonic()-start,1e-9)
            print(json.dumps(dict(revision=revision,total=len(s["schedule"]),new_children=new,
                rate=new/dt,eta_seconds=(len(s["schedule"])-revision)*dt/new if new else None,
                checkpoint_sha=parent)),flush=True)
        print(json.dumps(dict(status="complete" if done==len(s["schedule"]) else "in_progress",
            revision=done,checkpoint=str(previous) if previous else None,sha256=parent)),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("kind",choices=tuple(OWNERS))
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--directory",type=Path,required=True)
    p.add_argument("--timeout",type=float,default=90.);p.add_argument("--max-children",type=int,default=4)
    run(p.parse_args())
if __name__=="__main__":main()
