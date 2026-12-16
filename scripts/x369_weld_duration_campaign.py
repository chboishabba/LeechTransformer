"""One resident 15/30/60-minute X369 categorical TRAIN campaign.

Registration is CPU-only. Execution is one supervised GPU child with one
Vulkan handle owner, one ResidentX369 discovery workspace and one independent
observer session. The child consumes the exact sequential prepared campaign
until the requested charged duration is reached, source is exhausted, or a
tranche falls below 900 target tok/s. No retry, reset, delta reuse, CPU
fallback or heldout-driven selection.

A 60-minute execution records immutable 15- and 30-minute observed checkpoint
milestones before the final 60-minute receipt.
"""
from __future__ import annotations
import argparse,json,subprocess,sys
from pathlib import Path
from types import SimpleNamespace
from scripts.x369_packed_display_plan import require,sha,git
from scripts.x369_weld_example import verified,publish,native_gate,reopen_gate
from scripts.x369_discovery_generation import CHAIN_CORE,parent_native_identity

ROOT=Path(__file__).resolve().parents[1]
MIN_RATE=900.
TARGETS=(900,1800,3600)

def command(v):
    args=[sys.executable,"-m","scripts.x369_resident_supervised_acceptance",
        "--core",v["core"],"--core-head",v["core_head"],
        "--preflight",v["preflight"],"--preflight-sha256",v["preflight_sha256"],
        "--gfx803-observer-root",v["observer_root"],"--gfx803-observer-head",v["observer_head"],
        "--generation-prepared",v["prepared"],"--generation-prepared-sha256",v["prepared_sha256"],
        "--generation-checkpoint",v["checkpoint"],"--generation-checkpoint-sha256",v["checkpoint_sha256"],
        "--weld-qualification",v["prior"],"--weld-qualification-sha256",v["prior_sha256"],
        "--weld-parent-prepared",v["parent_prepared"],"--weld-discovery","--weld-reuse-workspace",
        "--weld-duration-campaign",v["campaign"],"--weld-duration-campaign-sha256",v["campaign_sha256"],
        "--weld-duration-seconds",str(v["duration_seconds"])]
    if v.get("generation_prior") is not None:
        args.extend(["--weld-generation-prior",v["generation_prior"],
            "--weld-generation-prior-sha256",v["generation_prior_sha256"]])
    return args

def prepare(a):
    core=a.core.resolve(strict=True);require(git(core,"rev-parse","HEAD")==CHAIN_CORE,"exact duration core")
    handoff=a.handoff.resolve(strict=True);h=verified(handoff,a.handoff_sha256)
    require(h["schema"]=="x369.bounded-resident-handoff.v1" and
        h["status"] in ("PASS_BOUNDED_HOST_CANDIDATE","PASS_BOUNDED_HOST_AND_DISPLAY_REGISTERED"),
        "original native handoff")
    gate=native_gate(core,h,a.streamed_preflight.resolve(strict=True),a.streamed_preflight_sha256)
    require(gate["core_head"]==CHAIN_CORE,"duration successor host gate")
    campaign_path=a.prepared_campaign.resolve(strict=True)
    campaign=verified(campaign_path,a.prepared_campaign_sha256)
    require(campaign["schema"]=="x369.prepared-duration-campaign.v1" and
        campaign["minimum_rate"]==900 and isinstance(campaign["extensions"],list) and len(campaign["extensions"])>=2,
        "prepared duration campaign")
    require(a.duration_seconds in TARGETS and campaign["total_new_transitions"]>=a.duration_seconds*MIN_RATE,
        "campaign source covers requested duration at 900 tok/s")
    first=campaign["extensions"][0]
    parent=Path(campaign["initial_base"]).resolve(strict=True)
    prepared=Path(first["prepared"]).resolve(strict=True)
    require(first["parent_prepared"]==str(parent) and first["parent_sha256"]==campaign["initial_base_sha256"] and
        first["prepared_sha256"]==sha(prepared/"manifest.json"),"duration first extension")
    m=verified(prepared/"manifest.json",first["prepared_sha256"])
    pm=verified(parent/"manifest.json",campaign["initial_base_sha256"])
    require(m["training_identity"]==first["training_identity"] and
        m["extension"]["parent_training_identity"]==pm["training_identity"],"duration first source identity")
    prior=a.prior.resolve(strict=True);r=verified(prior/"receipt.json",a.prior_sha256)
    parent_native_identity(SimpleNamespace(core=core,**gate),r)
    require(r["status"]=="PASS_DEVICE_HISTORY_DISCOVERY" and r.get("terminal_acquisition",True) is True and
        r["prepared_sha256"]==campaign["initial_base_sha256"] and r["training_identity"]==pm["training_identity"],
        "actual terminal observed duration predecessor")
    require((a.generation_prior is None)==(a.generation_prior_sha256 is None),"paired read-only generation predecessor")
    bridge=None if a.generation_prior is None else str(a.generation_prior.resolve(strict=True))
    out=a.output.resolve()
    require(not out.exists() and not out.is_relative_to(ROOT) and not out.is_relative_to(core),
        "fresh external duration registration")
    v=dict(core=str(core),**gate,observer_root=str(a.gfx803_observer_root.resolve(strict=True)),
        observer_head=a.gfx803_observer_head,parent_prepared=str(parent),prepared=str(prepared),
        prepared_sha256=first["prepared_sha256"],checkpoint=str(prior/"weld-model.x369"),
        checkpoint_sha256=r["model_sha256"],prior=str(prior),prior_sha256=a.prior_sha256,
        campaign=str(campaign_path),campaign_sha256=a.prepared_campaign_sha256,
        duration_seconds=a.duration_seconds,generation_prior=bridge,generation_prior_sha256=a.generation_prior_sha256)
    out.mkdir(parents=True,exist_ok=False)
    subprocess.run([*command(v),"--output",str(out/"candidate"),"--prepare-display-plan",
        "--display-icd",str(a.display_icd.resolve(strict=True)),"--display-driver",str(a.display_driver.resolve(strict=True)),
        "--display-driver-sha256",a.display_driver_sha256],cwd=ROOT,check=True)
    candidate=out/"candidate"/"candidate.json";c=verified(candidate,sha(candidate))
    require("duration_chain" in c and c["duration_chain"]["target_seconds"]==a.duration_seconds and
        c["duration_chain"]["minimum_rate"]==MIN_RATE and c["discovery_workspace_capacity"],
        "registered duration resident campaign")
    plan=dict(schema="x369.weld-duration-plan.v1",source_head=git(ROOT,"rev-parse","HEAD"),
        handoff=str(handoff),handoff_sha256=a.handoff_sha256,inputs=v,
        candidate=str(candidate),candidate_sha256=sha(candidate),
        campaign_total_new_transitions=campaign["total_new_transitions"],
        duration_seconds=a.duration_seconds,minimum_rate=MIN_RATE,gpu_executed=False)
    publish(out/"duration-plan.json",plan)
    print(json.dumps(dict(plan=str(out/"duration-plan.json"),plan_sha256=sha(out/"duration-plan.json"),
        candidate_sha256=plan["candidate_sha256"],duration_seconds=a.duration_seconds,
        available_transitions=campaign["total_new_transitions"],gpu_executed=False),sort_keys=True))

def execute(a):
    plan_path=a.plan.resolve(strict=True);plan=verified(plan_path,a.plan_sha256)
    require(plan["schema"]=="x369.weld-duration-plan.v1" and plan["gpu_executed"] is False and
        plan["source_head"]==git(ROOT,"rev-parse","HEAD") and a.accept_residual_gpu_risk,
        "exact duration plan and explicit operational review")
    v=plan["inputs"];h=verified(Path(plan["handoff"]),plan["handoff_sha256"]);reopen_gate(v,h)
    campaign=verified(Path(v["campaign"]),v["campaign_sha256"])
    require(campaign["total_new_transitions"]==plan["campaign_total_new_transitions"] and
        v["duration_seconds"]==plan["duration_seconds"] and campaign["total_new_transitions"]>=v["duration_seconds"]*MIN_RATE,
        "duration source still covers target")
    c=verified(Path(plan["candidate"]),plan["candidate_sha256"])
    require(c["source_head"]==plan["source_head"] and c["duration_chain"]["target_seconds"]==v["duration_seconds"] and
        c["duration_chain"]["campaign_sha256"]==v["campaign_sha256"] and
        c["workload"]["counts_as_new_training"] is True and
        c["workload"]["discovery_receipt_sha256"]==v["prior_sha256"] and
        c["workload"].get("generation_receipt_sha256")==v.get("generation_prior_sha256") and
        c["workload"]["checkpoint_sha256"]==v["checkpoint_sha256"],
        "registered duration candidate scope")
    out=a.output.resolve()
    require(not out.exists() and not out.is_relative_to(ROOT) and not out.is_relative_to(Path(v["core"])),
        "fresh external duration execution")
    subprocess.run([*command(v),"--output",str(out),"--display-candidate",plan["candidate"],
        "--display-candidate-sha256",plan["candidate_sha256"],"--accept-residual-gpu-risk"],cwd=ROOT,check=False)
    result=out/"duration-chain-result.json"
    require(result.is_file(),"duration child must publish observed disposition")
    r=json.loads(result.read_bytes())
    require(r["schema"]=="x369.duration-acquisition-result.v1" and r["candidate_sha256"]==plan["candidate_sha256"] and
        r["target_seconds"]==plan["duration_seconds"] and r["minimum_target_tokens_per_second"]==MIN_RATE and
        r["discovery_workspace_builds"]==1 and r["discovery_full_table_readbacks"]==0 and
        r["completed_acquisitions"]==len(r["receipts"])>0,
        "observed duration campaign result")
    for i,q in enumerate(r["receipts"],1):
        receipt=out/f"acquisition-{i:03d}"/"receipt.json"
        require(Path(q["path"])==receipt and sha(receipt)==q["sha256"],"duration receipt identity")
        x=json.loads(receipt.read_bytes())
        require(x["chain_ordinal"]==i and x["chain_count"]==r["completed_acquisitions"] and
            x["terminal_acquisition"]==(i==r["completed_acquisitions"]) and
            x["chain_candidate_sha256"]==plan["candidate_sha256"],"duration receipt chain disposition")
    expected=[x for x in TARGETS if x<=plan["duration_seconds"]]
    got=[x["target_seconds"] for x in r["milestones"]]
    if r["sustained_900_pass"]:require(got==expected and r["active_seconds"]>=plan["duration_seconds"] and
        r["average_target_tokens_per_second"]>=MIN_RATE,"complete duration milestone coverage")
    print(json.dumps(r,sort_keys=True))
    return 0 if r["sustained_900_pass"] else 2

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    q=sub.add_parser("prepare")
    for n in ("prepared-campaign","core","handoff","streamed-preflight","prior","gfx803-observer-root","display-icd","display-driver","output"):
        q.add_argument("--"+n,type=Path,required=True)
    for n in ("prepared-campaign-sha256","handoff-sha256","streamed-preflight-sha256","prior-sha256","gfx803-observer-head","display-driver-sha256"):
        q.add_argument("--"+n,required=True)
    q.add_argument("--duration-seconds",type=int,choices=TARGETS,default=3600)
    q.add_argument("--generation-prior",type=Path);q.add_argument("--generation-prior-sha256")
    q=sub.add_parser("execute");q.add_argument("--plan",type=Path,required=True);q.add_argument("--plan-sha256",required=True)
    q.add_argument("--output",type=Path,required=True);q.add_argument("--accept-residual-gpu-risk",action="store_true")
    a=p.parse_args()
    return prepare(a) if a.command=="prepare" else execute(a)
if __name__=="__main__":raise SystemExit(main())
