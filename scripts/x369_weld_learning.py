"""Bounded disjoint-source device continuation for the runnable weld example.

Use the already admitted chronological extension, actual preceding device
checkpoint and existing supervised runner. No training replay, CPU fallback,
lease recovery or automatic execution of a newly registered device plan.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from scripts.x369_packed_display_plan import git, require, sha
from scripts.x369_weld_example import verified, publish, native_gate, reopen_gate
from scripts.x369_discovery_generation import training_completion, parent_native_identity, STREAMED_CORES, CHAIN_CORE
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]

def command(v):
    args=[sys.executable,"-m","scripts.x369_resident_supervised_acceptance",
        "--core",v["core"],"--core-head",v["core_head"],
        "--preflight",v["preflight"],"--preflight-sha256",v["preflight_sha256"],
        "--gfx803-observer-root",v["observer_root"],"--gfx803-observer-head",v["observer_head"],
        "--generation-prepared",v["prepared"],"--generation-prepared-sha256",v["prepared_sha256"],
        "--generation-checkpoint",v["checkpoint"],"--generation-checkpoint-sha256",v["checkpoint_sha256"],
        "--weld-qualification",v["prior"],"--weld-qualification-sha256",v["prior_sha256"],
        "--weld-parent-prepared",v["parent_prepared"],"--weld-discovery"]
    if v["core_head"] in STREAMED_CORES:
        args.append("--weld-reuse-workspace")
    if v.get("next_prepared") is not None:
        args.extend(["--weld-next-prepared",v["next_prepared"],"--weld-next-prepared-sha256",v["next_prepared_sha256"]])
    if v.get("generation_prior") is not None:
        args.extend(["--weld-generation-prior",v["generation_prior"],
                     "--weld-generation-prior-sha256",v["generation_prior_sha256"]])
    return args

def prepare(a):
    core=a.core.resolve(strict=True);out=a.output.resolve()
    handoff=a.handoff.resolve(strict=True)
    h=verified(handoff,a.handoff_sha256)
    require(h["schema"]=="x369.bounded-resident-handoff.v1" and
        h["status"] in ("PASS_BOUNDED_HOST_CANDIDATE","PASS_BOUNDED_HOST_AND_DISPLAY_REGISTERED"),
        "original native preflight handoff")
    gate=native_gate(core,h,a.streamed_preflight,a.streamed_preflight_sha256)
    parent=a.parent_prepared.resolve(strict=True);prepared=a.prepared.resolve(strict=True)
    m=verified(prepared/"manifest.json",a.prepared_sha256)
    e=m["extension"]
    pm=verified(parent/"manifest.json",e["parent_prepared_sha256"])
    prior=a.prior.resolve(strict=True);r=verified(prior/"receipt.json",a.prior_sha256)
    parent_native_identity(SimpleNamespace(core=core,**gate),r)
    require(r["status"]=="PASS_DEVICE_HISTORY_DISCOVERY" and r["prepared_sha256"]==e["parent_prepared_sha256"] and
        r["training_identity"]==pm["training_identity"]==e["parent_training_identity"] and
        e["new_transitions"]>0 and e["new_asset_groups"]>0,"actual observed disjoint parent")
    require((a.generation_prior is None)==(a.generation_prior_sha256 is None),"paired optional generation return")
    bridge=None if a.generation_prior is None else str(a.generation_prior.resolve(strict=True))
    require((a.next_prepared is None)==(a.next_prepared_sha256 is None),"paired second prepared extension")
    require(a.next_prepared is None or gate["core_head"]==CHAIN_CORE,"exact chained native successor")
    require(not out.is_relative_to(ROOT) and not out.is_relative_to(core),"fresh external output")
    v=dict(core=str(core),**gate,
        observer_root=str(a.gfx803_observer_root.resolve(strict=True)),observer_head=a.gfx803_observer_head,
        parent_prepared=str(parent),prepared=str(prepared),prepared_sha256=a.prepared_sha256,
        checkpoint=str(prior/"weld-model.x369"),checkpoint_sha256=r["model_sha256"],
        prior=str(prior),prior_sha256=a.prior_sha256,
        generation_prior=bridge,generation_prior_sha256=a.generation_prior_sha256,
        next_prepared=None if a.next_prepared is None else str(a.next_prepared.resolve(strict=True)),
        next_prepared_sha256=a.next_prepared_sha256)
    out.mkdir(parents=True,exist_ok=False)
    subprocess.run([*command(v),"--output",str(out/"candidate"),"--prepare-display-plan",
        "--display-icd",str(a.display_icd.resolve(strict=True)),"--display-driver",str(a.display_driver.resolve(strict=True)),
        "--display-driver-sha256",a.display_driver_sha256],cwd=ROOT,check=True)
    c=out/"candidate"/"candidate.json"
    plan=dict(schema="x369.weld-learning-example.v1",source_head=git(ROOT,"rev-parse","HEAD"),
        handoff=str(handoff),handoff_sha256=a.handoff_sha256,inputs=v,candidate=str(c),candidate_sha256=sha(c),
        training_identity=m["training_identity"],delta_sha256=e["delta_sha256"],
        new_transitions=e["new_transitions"],new_asset_groups=e["new_asset_groups"],gpu_executed=False)
    publish(out/"learning-plan.json",plan)
    print(json.dumps(dict(plan=str(out/"learning-plan.json"),plan_sha256=sha(out/"learning-plan.json"),
        candidate_sha256=sha(c),new_target_tokens=e["new_transitions"],gpu_executed=False),sort_keys=True))

def execute(a):
    p=a.plan.resolve(strict=True);plan=verified(p,a.plan_sha256)
    require(plan["schema"]=="x369.weld-learning-example.v1" and plan["gpu_executed"] is False and
        plan["source_head"]==git(ROOT,"rev-parse","HEAD") and a.accept_residual_gpu_risk,
        "exact registered plan and explicit current operational review")
    v=plan["inputs"];h=verified(Path(plan["handoff"]),plan["handoff_sha256"])
    reopen_gate(v,h)
    m=verified(Path(v["prepared"])/"manifest.json",v["prepared_sha256"]);e=m["extension"]
    require(plan["training_identity"]==m["training_identity"] and all(plan[k]==e[k] for k in
        ("delta_sha256","new_transitions","new_asset_groups")),"exact registered delta")
    c=verified(Path(plan["candidate"]),plan["candidate_sha256"]);w=c["workload"]
    require(c["source_head"]==plan["source_head"] and w["counts_as_new_training"] is True and
        w["delta_sha256"]==plan["delta_sha256"] and w["training_identity"]==plan["training_identity"] and
        w["discovery_receipt_sha256"]==v["prior_sha256"] and
        w.get("generation_receipt_sha256")==v.get("generation_prior_sha256") and
        w["checkpoint_sha256"]==v["checkpoint_sha256"] and
        bool(w.get("reuse_discovery_workspace"))==(v["core_head"] in STREAMED_CORES),
        "registered device continuation scope")
    out=a.output.resolve()
    require(not out.exists() and not out.is_relative_to(ROOT) and not out.is_relative_to(Path(v["core"])),
        "fresh external output")
    # The original supervisor owns all timeouts, observation and cleanup.
    subprocess.run([*command(v),"--output",str(out),"--display-candidate",plan["candidate"],
        "--display-candidate-sha256",plan["candidate_sha256"],"--accept-residual-gpu-risk"],cwd=ROOT,check=True)
    if v.get("next_prepared") is not None:
        receipt=out/"chain-result.json";r=json.loads(receipt.read_bytes())
        require(r["schema"]=="x369.two-acquisition-result.v1" and
            r["status"]=="PASS_OBSERVED_TWO_ACQUISITIONS" and r["candidate_sha256"]==plan["candidate_sha256"] and
            r["discovery_workspace_builds"]==1 and r["new_target_tokens"]==sum(c["chain"]["new_transitions"]) and
            r["bounded_rate_pass"]==(r["charged_target_tokens_per_second"]>=900) and len(r["receipts"])==2,
            "actual bounded chained acquisition result")
        for i,q in enumerate(r["receipts"],1):
            f=out/f"acquisition-{i}"/"receipt.json"
            require(Path(q["path"])==f and sha(f)==q["sha256"],"actual chain receipt identity")
            x=json.loads(f.read_bytes())
            require(x["chain_ordinal"]==i and x["terminal_acquisition"]==(i==2) and
                x["chain_candidate_sha256"]==plan["candidate_sha256"] and
                x["discovery_workspace_builds"]==int(i==1),"actual observed chain disposition")
        print(json.dumps(r,sort_keys=True))
        return 0 if r["bounded_rate_pass"] else 2
    receipt=out/"receipt.json";r=json.loads(receipt.read_bytes())
    d=verified(out/"history-discovery-diagnostic.json",r["diagnostic_sha256"])
    require(r["status"]=="PASS_DEVICE_HISTORY_DISCOVERY" and r["candidate_sha256"]==plan["candidate_sha256"] and
        r["parent_device_receipt_sha256"]==v["prior_sha256"] and
        r["parent_generation_receipt_sha256"]==v.get("generation_prior_sha256") and
        r["training_identity"]==plan["training_identity"] and r["delta_sha256"]==plan["delta_sha256"] and
        r["new_transitions"]==plan["new_transitions"] and r["new_asset_groups"]==plan["new_asset_groups"] and
        sha(out/"weld-model.x369")==r["model_sha256"] and sha(out/"weld-model.credit")==r["credit_sha256"] and
        sha(p)==a.plan_sha256,"observed device delta result")
    rate=training_completion(d,plan["new_transitions"])
    require(all(r[k]==value for k,value in rate.items()),"learning acceptance rate parity")
    result=dict(schema="x369.weld-learning-example-result.v1",
        status="PASS_BOUNDED_DEVICE_LEARNING_RATE" if rate["bounded_rate_pass"] else "REFUSE_BOUNDED_DEVICE_LEARNING_RATE",
        plan_sha256=a.plan_sha256,receipt=str(receipt),receipt_sha256=sha(receipt),
        model_sha256=r["model_sha256"],credit_sha256=r["credit_sha256"],training_identity=r["training_identity"],
        delta_sha256=r["delta_sha256"],new_asset_groups=r["new_asset_groups"],**rate)
    if v["core_head"] in STREAMED_CORES:
        require(r.get("stream_credit_audit")==d.get("stream_credit_audit") and isinstance(r.get("stream_credit_audit"),dict) and r["discovery_workspace_builds"]==1,"streamed learning evidence")
        result.update(stream_credit_audit=r["stream_credit_audit"],discovery_workspace_builds=1,
            discovery_full_table_readbacks=r["discovery_full_table_readbacks"],
            discovery_terminal_decision_readbacks=r.get("discovery_terminal_decision_readbacks",0))
    publish(out/"learning-result.json",result)
    print(json.dumps(result,sort_keys=True))
    # Operationally accepted learning remains a valid checkpoint even if
    # the bounded speed target fails. Never rerun this delta as new data.
    return 0 if rate["bounded_rate_pass"] else 2

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    q=sub.add_parser("prepare")
    for n in ("core","handoff","parent-prepared","prepared","prior","gfx803-observer-root","display-icd","display-driver","output"):
        q.add_argument("--"+n,type=Path,required=True)
    for n in ("handoff-sha256","prepared-sha256","prior-sha256","gfx803-observer-head","display-driver-sha256"):
        q.add_argument("--"+n,required=True)
    q.add_argument("--generation-prior",type=Path)
    q.add_argument("--generation-prior-sha256")
    q.add_argument("--next-prepared",type=Path,help="second genuine disjoint extension, same bounded workspace")
    q.add_argument("--next-prepared-sha256")
    q.add_argument("--streamed-preflight",type=Path)
    q.add_argument("--streamed-preflight-sha256")
    q=sub.add_parser("execute")
    q.add_argument("--plan",type=Path,required=True)
    q.add_argument("--plan-sha256",required=True)
    q.add_argument("--output",type=Path,required=True)
    q.add_argument("--accept-residual-gpu-risk",action="store_true")
    a=p.parse_args()
    return prepare(a) if a.command=="prepare" else execute(a)

if __name__=="__main__":
    raise SystemExit(main())
