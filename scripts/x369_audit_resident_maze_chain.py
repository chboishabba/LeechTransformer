"""Independent durable episode-chain audit; no GPU or model construction.
Hashes read actual checkpoint bytes. mmap opens metadata without
publishing a second model; no checkpoint mutation or orphan repair.
"""
import argparse,json,re
from pathlib import Path
import torch
from scripts.x369_plato_local import digest

def audit(manifest,manifest_sha,directory):
    if digest(manifest)!=manifest_sha:raise ValueError("manifest identity")
    s=json.loads(manifest.read_bytes());schedule=s["train_schedule"]
    files=sorted(directory.glob("episode_*.pt"))
    parent=None;rows=[];accepted=0
    for i,p in enumerate(files,1):
        if i>len(schedule) or p.name!=f"episode_{i:06d}.pt":raise ValueError("episode chain gap")
        h=digest(p)
        cp=torch.load(p,map_location="cpu",weights_only=True,mmap=True)
        if (cp["schema"]!="x369.connectome-resident.v1" or cp["manifest_sha"]!=manifest_sha
                or cp["revision"]!=i or cp["index"]!=schedule[i-1] or cp["parent_sha"]!=parent
                or cp["learning"]!=s["learning"] or cp["control"]!=s.get("initialization_control","source")
                or cp["source_calibration_scope"]!="initialization_only"
                or cp["current_source_fidelity_certified"] is not False
                or not accepted<=cp["accepted_updates"]<=accepted+1):
            raise ValueError("checkpoint ledger mismatch")
        accepted=cp["accepted_updates"]
        if (s["learning"]=="forward" and cp["optimizer"] is not None) or (s["learning"]=="adamw" and cp["optimizer"] is None):
            raise ValueError("optimizer ledger")
        rows.append(dict(revision=i,sha256=h,bytes=p.stat().st_size))
        parent=h;del cp
    partials=sorted(p.name for p in directory.glob("*.partial"))
    return dict(schema="x369.connectome-resident.audit.v1",manifest_sha=manifest_sha,
        records=rows,latest_sha=parent,complete=len(rows)==len(schedule),
        partial_artifacts=partials,clean=not partials,accepted_updates=accepted)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--manifest-sha",required=True)
    p.add_argument("--directory",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();r=audit(a.manifest,a.manifest_sha,a.directory)
    with a.output.open("x") as f:json.dump(r,f,allow_nan=False,indent=2)
    print(json.dumps(dict(revisions=len(r["records"]),complete=r["complete"],clean=r["clean"])))
    if not r["clean"]:raise SystemExit(1)

if __name__=="__main__":main()
