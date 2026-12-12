"""Reopen one matched-pilot checkpoint and run original six-regime diagnostics.
Separate bounded post-training audit; no optimizer step or phase classification.
"""
import argparse,copy,json
from pathlib import Path
import torch
from scripts.x369_translate_paired_checkpoint import restore,exclusive
from scripts.x369_source_acceptance import source_identity,model_digest
from scripts.x369_ordered_checkpoint import trace_probe
from scripts.audit_x369_learning_phases import phase_audit
from scripts.audit_x369_joint_action import task_digest
from scripts.x369_corpus_admission import require,strict_json,digest
from scripts.run_x369_ordered_campaign import sha

def verify_checkpoint(q,r,i):
    require(q["kind"]==i["kind"]=="x369_historical_seed_training.v1"
            and q["identity"]==r["identity"]==i and q["step"]==r["step"]
            and q["step"] in i["schedule"] and q["probe"]==r["probe"],
            "pilot checkpoint identity")
    return q["step"]

def run(a):
    require(not a.output.exists() and min(a.contexts,a.pairs)>0 and 1<=a.horizon<=3,
            "audit scope")
    require(torch.cuda.is_available() and bool(torch.version.hip) and
            torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx803"),"native gfx803 required")
    for path,h in ((a.phase_receipt,a.phase_receipt_sha256),
                   (a.pilot_manifest,a.pilot_manifest_sha256),
                   (a.pilot_receipt,a.pilot_receipt_sha256)):
        require(sha(path)==h,"input digest")
    i=strict_json(a.pilot_manifest.read_bytes());r=strict_json(a.pilot_receipt.read_bytes())
    require(i["donor_sha256"]==a.sha256 and i["phase_manifest_sha256"]==a.phase_manifest_sha256
            and i["phase_receipt_sha256"]==a.phase_receipt_sha256 and
            i["release_admitted"] is False,"pilot donor binding")
    root=Path(__file__).resolve().parents[1];src=source_identity(root,a.source_head)
    require(i["source"]==src,"pilot source identity")
    dev=torch.device("cuda",0);old,meta,rows,_=restore(a,root,dev)
    require(i["task_sha256"]==task_digest(rows),"pilot task identity")
    require(i["runtime"]==dict(torch=str(torch.__version__),hip=torch.version.hip,
              arch=torch.cuda.get_device_properties(0).gcnArchName),"pilot runtime")
    before=model_digest(old);data=a.pilot_checkpoint.read_bytes()
    require(digest(data)==r["sha256"],"pilot checkpoint digest")
    import io
    q=torch.load(io.BytesIO(data),map_location="cpu",weights_only=True)
    step=verify_checkpoint(q,r,i)
    model=copy.deepcopy(old);model.load_state_dict(q["model"],strict=True);model.eval()
    frames=dict(model.named_buffers())
    require(all(torch.equal(v,frames[k]) for k,v in old.named_buffers() if k.endswith(".frame")),
            "pilot frame identity")
    tr=[x for x in rows if x["split"]=="train"]
    require(trace_probe(model,tr,dev,torch.float32)==r["probe"],"pilot trace replay")
    del q,data
    audit=phase_audit(model,rows,dev,torch.float32,contexts=a.contexts,pairs=a.pairs,horizon=a.horizon)
    require(model_digest(old)==before and source_identity(root,a.source_head)==src,"donor/source mutation")
    out=dict(schema="x369.historical-pilot-phase.v1",pilot_manifest_sha256=a.pilot_manifest_sha256,
        pilot_receipt_sha256=a.pilot_receipt_sha256,pilot_checkpoint_sha256=r["sha256"],
        scope=i["scope"],arm=i["arm"],seed=i["seed"],step=step,contexts=a.contexts,
        pairs=a.pairs,horizon=a.horizon,task_sha256=i["task_sha256"],
        phase=audit,training_steps=0,phase_sequence_certified=False,release_admitted=False)
    exclusive(a.output,(json.dumps(out,sort_keys=True,allow_nan=False)+"\n").encode())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","phase-manifest","phase-receipt","pilot-manifest","pilot-receipt","pilot-checkpoint","output"):
        p.add_argument("--"+k,type=Path,required=True)
    for k in ("sha256","source-head","phase-manifest-sha256","phase-receipt-sha256",
              "pilot-manifest-sha256","pilot-receipt-sha256"):
        p.add_argument("--"+k,required=True)
    for k,v in (("contexts",2),("pairs",16),("horizon",1)):
        p.add_argument("--"+k,type=int,default=v)
    run(p.parse_args())
if __name__=="__main__":main()
