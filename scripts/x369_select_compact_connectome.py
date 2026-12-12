"""Select the smallest affordable *admitted* compact carrier on dev only.
Paper 9 matched performance/acceptance pattern. Candidate-bank selection
is conditional on trusted independently hash-bound replay/resource files.
No held-out tuning, no universal sufficiency or hardware record claim.
"""
import argparse,json,math
from pathlib import Path
from scripts.x369_plato_local import pinned,digest

def select(spec,base):
    if spec["schema"]!="cns.compact.selection.v1":raise ValueError("selection manifest")
    lim=spec["limits"];names=("state_max_error","motor_max_error","readback_max_error")
    if (any(not math.isfinite(lim[k]) or lim[k]<0 for k in names+("max_float_reference_error","max_seconds"))
            or not 0<lim["min_action_agreement"]<=1
            or type(lim["max_peak_allocated"])is not int or lim["max_peak_allocated"]<=0
            or type(lim["min_steps"])is not int or lim["min_steps"]<1):
        raise ValueError("explicit resource and accuracy limits")
    rows=[];seen=set();trace_set=None;profile_trace=None
    for c in spec["candidates"]:
        hot=c["hot_sha"];mode=c["mode"]
        if (hot,mode) in seen or mode not in ("float","packed"):raise ValueError("candidate identity")
        seen.add((hot,mode));steps=agree=0;errors={k:0. for k in names};traces=set()
        for s in c["replays"]:
            r=json.loads(pinned(base,s).read_bytes())
            if (r["schema"]!="cns.compact.replay.v1" or r["hot_sha"]!=hot
                    or r["source_sha"]!=spec["source_sha"] or r["split"]!="dev"
                    or r["trace_sha"] in traces or not r["records"]):
                raise ValueError("matched replay")
            traces.add(r["trace_sha"])
            for row in r["records"]:
                for k in names:
                    v=row[k]
                    if not math.isfinite(v) or v<0:raise ValueError("invalid replay error")
                    errors[k]=max(errors[k],v)
                steps+=1;agree+=int(row["action_agreement"] is True)
        if not traces:raise ValueError("nonempty dev trace set")
        if trace_set is None:trace_set=traces
        if trace_set!=traces:raise ValueError("unmatched dev trace bank")
        r=json.loads(pinned(base,c["resource"]).read_bytes())
        if (r["schema"]!="cns.compact.resource.v1" or r["hot_sha"]!=hot or r["mode"]!=mode
                or r["native_gpu"] is not True or not str(r["architecture"]).startswith("gfx803")
                or r["trace_sha"] not in traces or r["steps"]<1):
            raise ValueError("native matched resource receipt")
        if profile_trace is None:profile_trace=(r["trace_sha"],r["steps"])
        if profile_trace!=(r["trace_sha"],r["steps"]):raise ValueError("unmatched resource word")
        for k in ("median_seconds","peak_allocated","resident_bytes","max_float_reference_error"):
            if not math.isfinite(r[k]) or r[k]<0:raise ValueError("invalid resource measurement")
        feasible=(steps>=lim["min_steps"] and agree/steps>=lim["min_action_agreement"]
            and all(errors[k]<=lim[k] for k in names)
            and r["max_float_reference_error"]<=lim["max_float_reference_error"]
            and r["median_seconds"]<=lim["max_seconds"]
            and r["peak_allocated"]<=lim["max_peak_allocated"])
        rows.append(dict(hot_sha=hot,mode=mode,steps=steps,agreement=agree/steps,
            errors=errors,seconds=r["median_seconds"],peak=r["peak_allocated"],
            resident=r["resident_bytes"],feasible=feasible))
    def key(r):return (r["seconds"],r["peak"],r["resident"],r["hot_sha"])
    feasible=[r for r in rows if r["feasible"]]
    # Packed is frozen-only. Trainable carrier selected independently.
    training=min((r for r in feasible if r["mode"]=="float"),key=key,default=None)
    inference=min(feasible,key=key,default=None)
    return dict(schema="cns.compact.selected.v1",source_sha=spec["source_sha"],
        selection_split="dev",candidates=rows,training=training,inference=inference,
        heldout_acceptance=False,whole_lila_peak=False)

def main():
    p=argparse.ArgumentParser();p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--manifest-sha",required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if digest(a.manifest)!=a.manifest_sha:raise ValueError("selection manifest bytes")
    result=select(json.loads(a.manifest.read_bytes()),a.manifest.parent)
    result["manifest_sha"]=a.manifest_sha
    with a.output.open("x") as f:json.dump(result,f,allow_nan=False,indent=2)
    print(json.dumps(result),flush=True)
    if result["training"] is None:raise SystemExit(1)

if __name__=="__main__":main()
