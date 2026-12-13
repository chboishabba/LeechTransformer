"""Offline route discrepancy classification of PR #9's existing source witness.

No torch, no Vulkan, no device lease changes. Never admit a run. The prior
registered guard already asserts native == fixed ordered routes/signs;
this audit checks the stored literal vs fixed HIP source observations.
"""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np

SOURCE="bc6649c9e4c6f9b42ca446b7af26f515a8e88e11"
MODEL="78ddd16b889b94ec09c42fa8a96df625d586d4b286efd90fd4dc28abc3281f73"
PLAN="3fb16fe9fd791187923603d21998b678403877be626173b00a1d05ca97cf09a2"
PHASES=("hip_before","vulkan_forward","hip_after")

def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_bytes())

def classify(a,b,s,t):
    a,b,s,t=map(np.asarray,(a,b,s,t))
    need(a.shape==b.shape==s.shape==t.shape and a.ndim==3 and a.shape[-1]>0,"complete [row,time,slot] arrays")
    need(a.dtype.kind in "iu" and b.dtype.kind in "iu","integer expert IDs")
    need(np.isfinite(s).all() and np.isfinite(t).all(),"finite sign observations")
    ai=np.argsort(a,axis=-1);bi=np.argsort(b,axis=-1)
    aa=np.take_along_axis(a,ai,-1);bb=np.take_along_axis(b,bi,-1)
    need(np.all(np.diff(aa,axis=-1)>0) and np.all(np.diff(bb,axis=-1)>0),"unique selected IDs")
    slot_bad=np.any(a!=b,axis=-1)
    set_bad=np.any(aa!=bb,axis=-1)
    slot_sign_bad=np.any(s!=t,axis=-1)
    aligned_sign_bad=(~set_bad)&np.any(np.take_along_axis(s,ai,-1)!=np.take_along_axis(t,bi,-1),axis=-1)
    return dict(order_only=slot_bad&~set_bad,selection_changed=set_bad,
                slot_id_changed=slot_bad,slot_sign_changed=slot_sign_bad,
                aligned_sign_changed_on_same_set=aligned_sign_bad)

def summarize(values,rows):
    indices=sorted(int(k[4:]) for k in values if k.startswith("ids_"))
    need(indices==list(range(len(indices))) and bool(indices),"complete source layer inventory")
    need(len(rows)==len(set(rows)),"unique registered corpus rows")
    layers=[];first_by_row={};totals={}
    for j in indices:
        a,b,s,t=[values[f"{k}_{j}"] for k in ("ids","fixed_ids","signs","fixed_signs")]
        masks=classify(a,b,s,t)
        need(a.shape[0]==len(rows),"registered input rows")
        counts={k:int(v.sum()) for k,v in masks.items()}
        for k,n in counts.items():totals[k]=totals.get(k,0)+n
        bad=masks["slot_id_changed"]|masks["slot_sign_changed"]
        sites=[]
        for r,i in np.argwhere(bad):
            r,i=int(r),int(i)
            w=dict(layer=j,batch_row=r,corpus_row=int(rows[r]),time=i,
                literal_ids=a[r,i].tolist(),fixed_ids=b[r,i].tolist(),
                literal_signs=s[r,i].tolist(),fixed_signs=t[r,i].tolist(),
                classification="selection_changed" if masks["selection_changed"][r,i] else
                    "order_only" if masks["order_only"][r,i] else "sign_only",
                aligned_sign_changed=bool(masks["aligned_sign_changed_on_same_set"][r,i]))
            # Layer-first causal ordering, then time. Not proof of root cause:
            # floating-point drift may precede the first discrete divergence.
            first_by_row.setdefault(r,w)
            if len(sites)<8:sites.append(w)
        layers.append(dict(layer=j,sites=int(a.shape[0]*a.shape[1]),counts=counts,first_examples=sites))
    return dict(layers=layers,totals=totals,first_by_batch_row=list(first_by_row.values()),
                layer_site_count=sum(v["sites"] for v in layers),
                literal_fixed_ordered_ids_exact=totals["slot_id_changed"]==0,
                literal_fixed_slot_signs_exact=totals["slot_sign_changed"]==0)

def audit(root):
    root=Path(root).resolve(strict=True)
    plan=read(root/"plan.json");result=read(root/"result.json");start=read(root/"run-start.json")
    need(sha(root/"plan.json")==PLAN==result["plan_sha256"]==start["plan_sha256"]
        and plan["source_head"]==result["source_head"]==SOURCE
        and result["schema"]=="x369.step8-isolated-fenced-forward-result.v1","exact PR9 prepared authority")
    p={}
    for phase in PHASES:
        path=root/(phase+".json");r=read(path);e=read(root/(phase+".exit.json"))
        need(sha(path)==result["phase_receipts"][phase]==e["receipt_sha256"]
            and r["identity"]==e["identity"]
            and r["identity"]["phase"]==phase and r["identity"]["source_head"]==SOURCE
            and r["identity"]["plan_sha256"]==PLAN and r["identity"]["boot_id"]==start["boot_id"]
            and r["identity"]["model_sha256"]==MODEL
            and r["pid"]==e["pid"] and e["status"]=="complete" and e["returncode"]==0
            and e["physical_retirement_certified"] is False
            and sha(root/(phase+".lease.json"))==e["lease_copy_sha256"],
            "observed phase evidence "+phase)
        p[phase]=r
    a,v,b=(p[k] for k in PHASES)
    n=v["numerical"]
    need(result["numerical"]==n and result["passed"] is False
        and n["registered_source_guard_verified"] is True
        and n["route_ids_exact"] is False and n["signs_exact"] is True
        and n["failed_numeric_fields"]==[] and v["fences_retired"] is True
        and v["vulkan_submissions"]>0 and v["closed"] is True
        and a["seal"]==v["seal"]==b["seal"] and a["inputs"]==v["inputs"]==b["inputs"],
        "reported narrow route mismatch and successful native retirement")
    path=Path(start["local_capture"])/"source-reference.npz";ref=a["reference"]
    need(path.stat().st_size==ref["bytes"] and sha(path)==ref["sha256"],"exact local HIP witness")
    with np.load(path,allow_pickle=False) as z:
        need(len(z.files)==ref["arrays"],"reference array inventory")
        route_arrays={k:z[k] for k in z.files if k.startswith(("ids_","signs_","fixed_ids_","fixed_signs_"))}
    report=summarize(route_arrays,a["inputs"]["rows"])
    need(not report["literal_fixed_ordered_ids_exact"] and report["literal_fixed_slot_signs_exact"],
        "transitive equality inconsistent with reported native comparison")
    return dict(schema="x369.offline-literal-fixed-route-audit.v1",source_head=SOURCE,
        plan_sha256=PLAN,result_sha256=sha(root/"result.json"),reference_sha256=ref["sha256"],
        boot_id=start["boot_id"],model_sha256=MODEL,registered_native_fixed_exact_reported=True,
        gpu_children_started=0,release_admitted=False,**report)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();r=audit(a.run)
    with a.output.open("x") as f:
        json.dump(r,f,allow_nan=False,indent=2);f.write("\n");f.flush();os.fsync(f.fileno())
    print(json.dumps({k:r[k] for k in ("totals","layer_site_count","literal_fixed_ordered_ids_exact","literal_fixed_slot_signs_exact")}))
if __name__=="__main__":main()
