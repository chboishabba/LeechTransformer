"""Non-admitting certificate: lossless signed-port permutation vs raw order.

Consumes the already captured source arrays and crossed-score receipt.
No route selection, model evaluation, device access or acceptance changes.
"""
import argparse,json,os
from pathlib import Path
import numpy as np
from x369_offline_route_audit import audit,read,sha,need,SOURCE,PLAN,MODEL
from x369_route_score_cross import score_row

def transport(literal_ids,literal_signs,registered_ids,registered_signs):
    a,s,b,t=map(np.asarray,(literal_ids,literal_signs,registered_ids,registered_signs))
    need(a.shape==b.shape==s.shape==t.shape and a.ndim==3 and a.shape[-1]>0,
        "complete signed ordered port chart")
    need(a.dtype.kind in "iu" and b.dtype.kind in "iu" and np.isfinite(s).all() and np.isfinite(t).all(),
        "integer IDs and finite signs")
    # P maps each literal slot to its unique registered slot. Derive it
    # from actual identities, never sort or replace an ordered observation.
    relation=a[..., :,None]==b[...,None,:]
    need(np.all(relation.sum(-1)==1) and np.all(relation.sum(-2)==1),
        "bijective selected expert identity transport")
    p=np.argmax(relation,axis=-1)
    inverse=np.argsort(p,axis=-1)
    need(np.array_equal(np.take_along_axis(b,p,-1),a)
        and np.array_equal(np.take_along_axis(t,p,-1),s)
        and np.array_equal(np.take_along_axis(a,inverse,-1),b)
        and np.array_equal(np.take_along_axis(s,inverse,-1),t),
        "exact signed BIDI port transport")
    return p,inverse

def score_certificate(score):
    m=score["matrix"]
    need(score["selector"]=="topk" and score["layer"]==2 and score["batch_row"]==21
        and score["time"]==54 and score["corpus_row"]==2288,"exact captured site")
    for label in ("literal_state","factored_state"):
        for feature in ("literal_features","prepared_features"):
            q=m[label][feature]
            bits=np.array([int(v,16) for v in q["fp32_bits"]],dtype=np.uint32)
            v=bits.view(np.float32)
            r=score_row(v,np.asarray(q["ids"],dtype=np.int64),np.asarray(q["weights"],dtype=np.float32))
            need(r==q,"actual FP32 score receipt consistency")
        need(m[label]["literal_features"]==m[label]["prepared_features"],"feature path exact at crossed state")
        need(score["replayed"][label]["same_full_batch"] is True,"actual original selector replay")
        diagonal="literal_features" if label=="literal_state" else "prepared_features"
        need(score["replayed"][label]["actual"]==m[label][diagonal],"actual diagonal observation")
    a=m["literal_state"]["literal_features"];b=m["factored_state"]["prepared_features"]
    need(a["ids"]==[0,3] and b["ids"]==[3,0] and a["exact_0_3_tie"] is True
        and b["gap_0_minus_3"]<0 and a["cutoff_gap"]>0 and b["cutoff_gap"]>0,"exact tie and strict order reversal")
    raw_a=np.array([int(v,16) for v in a["fp32_bits"]],dtype=np.uint32)
    raw_b=np.array([int(v,16) for v in b["fp32_bits"]],dtype=np.uint32)
    need(raw_a[0]==raw_a[3] and int(raw_b[0])-int(raw_b[3])==13,"actual thirteen-ULP gap")
    return dict(literal_tie=True,factored_strict_reversal=True,feature_path_bitwise_equal_at_site=True,
        ordered_dual_reference_satisfiable=False,literal_ids=a["ids"],registered_ids=b["ids"],
        signed_gap=b["gap_0_minus_3"],cutoff_margin=min(a["cutoff_gap"],b["cutoff_gap"]),
        cutoff_to_internal_gap=min(a["cutoff_gap"],b["cutoff_gap"])/abs(b["gap_0_minus_3"]),
        registered_selected_weights_in_literal_chart=list(reversed(b["weights"])),
        literal_selected_weights=a["weights"],weight_bitwise_equivalence_claimed=False)

def certificate(run,cross):
    run=Path(run).resolve(strict=True);cross=Path(cross).resolve(strict=True)
    prior=audit(run);r=read(cross/"score-receipt.json");q=read(cross/"result.json")
    l=read(cross/"lease-copy.json");start=read(cross/"run-start.json")
    need(r["schema"]=="x369.route-score-cross.v1" and q["schema"]=="x369.route-score-cross-result.v1"
        and q["passed"] is True and r["passed"] is True and r["exact_prior_route_reproduction"] is True
        and r["failed_route_arrays"]==[] and r["source_head"]==SOURCE
        and r["prior_plan_sha256"]==PLAN and r["prior_result_sha256"]==prior["result_sha256"]
        and r["reference_sha256"]==prior["reference_sha256"] and r["boot_id"]==prior["boot_id"]
        and r["checkpoint_written"] is False and r["vulkan_submissions"]==q["vulkan_submissions"]==0
        and q["gpu_children_started"]==1 and q["score_receipt_sha256"]==sha(cross/"score-receipt.json")
        and q["lease_copy_sha256"]==sha(cross/"lease-copy.json")
        and l["pid"]==r["pid"] and l["boot_id"]==r["boot_id"] and l["status"]=="complete"
        and l["exit_returncode"]==0 and l["physical_retirement_certified"] is False
        and l["kernel_observation"]["complete"] is True and not l["kernel_observation"]["fault_lines"]
        and start["lease_state_sha256"]==read(run/"hip_after.exit.json")["lease_state_sha256"],
        "actual prior bound crossed-score and observed exit evidence")
    score=score_certificate(r["score"])
    witness=Path(read(run/"run-start.json")["local_capture"])/"source-reference.npz"
    sites=0;nonidentity=[]
    with np.load(witness,allow_pickle=False) as z:
        for j in range(len(prior["layers"])):
            a,s,b,t=[z[f"{k}_{j}"] for k in ("ids","signs","fixed_ids","fixed_signs")]
            p,inv=transport(a,s,b,t)
            sites+=int(a.shape[0]*a.shape[1])
            for row,site in np.argwhere(np.any(p!=np.arange(a.shape[-1]),axis=-1)):
                row,site=int(row),int(site)
                nonidentity.append(dict(layer=j,batch_row=row,time=site,
                    literal_ids=a[row,site].tolist(),registered_ids=b[row,site].tolist(),
                    forward=p[row,site].tolist(),inverse=inv[row,site].tolist()))
    need(sites==48384 and nonidentity==[dict(layer=2,batch_row=21,time=54,
        literal_ids=[0,3],registered_ids=[3,0],forward=[1,0],inverse=[1,0])],
        "exact observed support of nonidentity port chart")
    return dict(schema="x369.signed-port-bidi-obstruction.v1",model_sha256=MODEL,source_head=SOURCE,
        prior_result_sha256=prior["result_sha256"],score_receipt_sha256=q["score_receipt_sha256"],
        sites=sites,exact_signed_bidi_transport=True,nonidentity=nonidentity,score=score,
        raw_ordered_gate_passed=False,consumer_equivalence_proved=False,release_admitted=False,
        gpu_children_started=0)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("run","cross","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();r=certificate(a.run,a.cross)
    with a.output.open("x") as f:json.dump(r,f,indent=2,allow_nan=False);f.write("\n");f.flush();os.fsync(f.fileno())
    print(json.dumps(r,allow_nan=False))
if __name__=="__main__":main()
