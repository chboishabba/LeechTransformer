"""Resumable 15/30/60-minute X369 categorical TRAIN campaign.

Registration is CPU-only. Run consumes sequential already-prepared, disjoint
history extensions in pairs through x369_weld_learning. One pair is one
observed resident transaction; no retry, data reuse, lease reset or heldout
selection. A failed 900 tok/s acceptance stops immediately while preserving
the accepted terminal checkpoint. Milestones retain immutable receipt hashes.
"""
from __future__ import annotations
import argparse,json,subprocess,sys,time
from pathlib import Path
from scripts.x369_packed_display_plan import require,sha,git
from scripts.x369_weld_example import verified,native_gate
from scripts.x369_discovery_generation import CHAIN_CORE

ROOT=Path(__file__).resolve().parents[1]
TARGETS=(15*60,30*60,60*60)
MIN_RATE=900.

def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def registration(a):
    prepared=verified(a.prepared_campaign.resolve(strict=True),a.prepared_campaign_sha256)
    require(prepared["schema"]=="x369.prepared-duration-campaign.v1" and len(prepared["extensions"])>=2,
        "prepared duration source")
    ex=prepared["extensions"]
    require(all(x["ordinal"]==i+1 for i,x in enumerate(ex)) and
        all(ex[i+1]["parent_sha256"]==ex[i]["prepared_sha256"] for i in range(len(ex)-1)),
        "exact sequential extension chain")
    base=Path(prepared["initial_base"]).resolve(strict=True)
    bm=verified(base/"manifest.json",prepared["initial_base_sha256"])
    prior=a.prior.resolve(strict=True);r=verified(prior/"receipt.json",a.prior_sha256)
    require(r["schema"]=="x369.history-device-discovery.v1" and r["status"]=="PASS_DEVICE_HISTORY_DISCOVERY" and
        r["prepared_sha256"]==prepared["initial_base_sha256"] and r["training_identity"]==bm["training_identity"] and
        r.get("terminal_acquisition",True) is True,"actual terminal campaign predecessor")
    h=verified(a.handoff.resolve(strict=True),a.handoff_sha256)
    core=a.core.resolve(strict=True)
    gate=native_gate(core,h,a.streamed_preflight.resolve(strict=True),a.streamed_preflight_sha256)
    require(gate["core_head"]==CHAIN_CORE,"exact duration-campaign native core")
    require((a.generation_prior is None)==(a.generation_prior_sha256 is None),"paired optional generation return")
    output=a.output.resolve();require(not output.exists() and not output.is_relative_to(ROOT) and not output.is_relative_to(core),
        "fresh external campaign output")
    total=sum(x["new_transitions"] for x in ex)
    require(total>=int(TARGETS[-1]*MIN_RATE),"source campaign does not cover 60-minute 900 tok/s floor")
    reg=dict(schema="x369.weld-duration-campaign.v1",source_head=git(ROOT,"rev-parse","HEAD"),
        prepared_campaign=str(a.prepared_campaign.resolve(strict=True)),prepared_campaign_sha256=a.prepared_campaign_sha256,
        core=str(core),**gate,handoff=str(a.handoff.resolve(strict=True)),handoff_sha256=a.handoff_sha256,
        prior=str(prior),prior_sha256=a.prior_sha256,initial_base=str(base),initial_base_sha256=prepared["initial_base_sha256"],
        observer_root=str(a.gfx803_observer_root.resolve(strict=True)),observer_head=a.gfx803_observer_head,
        display_icd=str(a.display_icd.resolve(strict=True)),display_driver=str(a.display_driver.resolve(strict=True)),
        display_driver_sha256=a.display_driver_sha256,generation_prior=None if a.generation_prior is None else str(a.generation_prior.resolve(strict=True)),
        generation_prior_sha256=a.generation_prior_sha256,targets_seconds=list(TARGETS),minimum_rate=MIN_RATE,
        extensions=ex,total_available_transitions=total,gpu_executed=False)
    output.mkdir(parents=True);write(output/"registration.json",reg)
    state=dict(schema="x369.weld-duration-progress.v1",registration_sha256=sha(output/"registration.json"),
        next_extension=0,cumulative_charged_seconds=0.,cumulative_new_target_tokens=0,
        current_prepared=str(base),current_prepared_sha256=prepared["initial_base_sha256"],
        current_prior=str(prior),current_prior_sha256=a.prior_sha256,milestones=[],pairs=[],status="REGISTERED")
    write(output/"progress.json",state)
    print(json.dumps(dict(registration=str(output/"registration.json"),registration_sha256=sha(output/"registration.json"),
        progress=str(output/"progress.json"),extensions=len(ex),available_transitions=total,
        floor_seconds=total/MIN_RATE),sort_keys=True))

def reopen(root):
    reg=json.loads((root/"registration.json").read_bytes());state=json.loads((root/"progress.json").read_bytes())
    require(reg["schema"]=="x369.weld-duration-campaign.v1" and state["schema"]=="x369.weld-duration-progress.v1" and
        state["registration_sha256"]==sha(root/"registration.json") and reg["source_head"]==git(ROOT,"rev-parse","HEAD"),
        "exact registered campaign")
    verified(Path(reg["prepared_campaign"]),reg["prepared_campaign_sha256"])
    verified(Path(state["current_prior"])/"receipt.json",state["current_prior_sha256"])
    verified(Path(state["current_prepared"])/"manifest.json",state["current_prepared_sha256"])
    return reg,state

def pair_command(reg,state,first,second,plan_root):
    cmd=[sys.executable,"-m","scripts.x369_weld_learning","prepare",
        "--core",reg["core"],"--handoff",reg["handoff"],"--handoff-sha256",reg["handoff_sha256"],
        "--parent-prepared",state["current_prepared"],"--prepared",first["prepared"],
        "--prepared-sha256",first["prepared_sha256"],"--prior",state["current_prior"],
        "--prior-sha256",state["current_prior_sha256"],"--gfx803-observer-root",reg["observer_root"],
        "--gfx803-observer-head",reg["observer_head"],"--display-icd",reg["display_icd"],
        "--display-driver",reg["display_driver"],"--display-driver-sha256",reg["display_driver_sha256"],
        "--output",str(plan_root),"--streamed-preflight",reg["preflight"],"--streamed-preflight-sha256",reg["preflight_sha256"]]
    if second is not None:
        cmd.extend(["--next-prepared",second["prepared"],"--next-prepared-sha256",second["prepared_sha256"]])
    if state["next_extension"]==0 and reg.get("generation_prior") is not None:
        cmd.extend(["--generation-prior",reg["generation_prior"],"--generation-prior-sha256",reg["generation_prior_sha256"]])
    return cmd

def consume(root,reg,state):
    ex=reg["extensions"];i=state["next_extension"]
    require(i<len(ex),"campaign source exhausted")
    # Duration campaign uses paired acquisitions only; never hide a final
    # singleton's different charge semantics. Source builder should provide enough.
    require(i+1<len(ex),"unpaired final extension; prepare an additional disjoint source batch")
    first,second=ex[i],ex[i+1]
    require(first["parent_sha256"]==state["current_prepared_sha256"] and
        second["parent_sha256"]==first["prepared_sha256"],"next prepared chain")
    ordinal=len(state["pairs"])+1;plan_root=root/f"pair-{ordinal:03d}-plan";run_root=root/f"pair-{ordinal:03d}-run"
    before=time.monotonic()
    p=subprocess.run(pair_command(reg,state,first,second,plan_root),cwd=ROOT)
    require(p.returncode==0,"pair registration failed; no GPU attempt made")
    plan=plan_root/"learning-plan.json";plan_sha=sha(plan)
    r=subprocess.run([sys.executable,"-m","scripts.x369_weld_learning","execute",
        "--plan",str(plan),"--plan-sha256",plan_sha,"--output",str(run_root),"--accept-residual-gpu-risk"],cwd=ROOT)
    result=verified(run_root/"chain-result.json",sha(run_root/"chain-result.json"))
    require(result["schema"]=="x369.two-acquisition-result.v1" and result["status"]=="PASS_OBSERVED_TWO_ACQUISITIONS" and
        result["new_target_tokens"]==first["new_transitions"]+second["new_transitions"] and len(result["receipts"])==2,
        "actual paired acquisition return")
    terminal=run_root/"acquisition-2";receipt=terminal/"receipt.json";receipt_sha=sha(receipt);q=verified(receipt,receipt_sha)
    require(q["terminal_acquisition"] is True and q["prepared_sha256"]==second["prepared_sha256"] and
        q["training_identity"]==second["training_identity"],"terminal pair checkpoint")
    charged=float(result["charged_seconds"]);tokens=int(result["new_target_tokens"])
    state["next_extension"]=i+2;state["cumulative_charged_seconds"]+=charged
    state["cumulative_new_target_tokens"]+=tokens
    state["current_prepared"]=second["prepared"];state["current_prepared_sha256"]=second["prepared_sha256"]
    state["current_prior"]=str(terminal);state["current_prior_sha256"]=receipt_sha
    row=dict(ordinal=ordinal,first_extension=i+1,second_extension=i+2,plan_sha256=plan_sha,
        result_sha256=sha(run_root/"chain-result.json"),terminal_receipt_sha256=receipt_sha,
        new_target_tokens=tokens,charged_seconds=charged,rate=tokens/charged,
        bounded_rate_pass=result["bounded_rate_pass"],wall_seconds=time.monotonic()-before)
    state["pairs"].append(row)
    for target in reg["targets_seconds"]:
        if not any(m["target_seconds"]==target for m in state["milestones"]) and state["cumulative_charged_seconds"]>=target:
            state["milestones"].append(dict(target_seconds=target,actual_seconds=state["cumulative_charged_seconds"],
                cumulative_new_target_tokens=state["cumulative_new_target_tokens"],prepared=state["current_prepared"],
                prepared_sha256=state["current_prepared_sha256"],receipt=str(receipt),receipt_sha256=receipt_sha,
                pair_ordinal=ordinal))
    state["status"]="RATE_REFUSED" if not result["bounded_rate_pass"] or r.returncode!=0 else (
        "COMPLETE_60M" if state["cumulative_charged_seconds"]>=reg["targets_seconds"][-1] else "IN_PROGRESS")
    write(root/"progress.json",state)
    return result["bounded_rate_pass"] and r.returncode==0

def run(a):
    root=a.directory.resolve(strict=True);reg,state=reopen(root)
    require(a.accept_residual_gpu_risk,"explicit current operational review and residual GPU risk acceptance")
    require(state["status"] not in ("RATE_REFUSED","SOURCE_EXHAUSTED"),"campaign previously refused")
    while state["cumulative_charged_seconds"]<reg["targets_seconds"][-1]:
        if state["next_extension"]+1>=len(reg["extensions"]):
            state["status"]="SOURCE_EXHAUSTED";write(root/"progress.json",state);break
        if not consume(root,reg,state):break
        reg,state=reopen(root)
        print(json.dumps(dict(status=state["status"],pairs=len(state["pairs"]),
            charged_minutes=state["cumulative_charged_seconds"]/60,
            cumulative_new_target_tokens=state["cumulative_new_target_tokens"],
            milestones=[m["target_seconds"]//60 for m in state["milestones"]]),sort_keys=True),flush=True)
    final=dict(schema="x369.weld-duration-result.v1",status=state["status"],
        registration_sha256=state["registration_sha256"],cumulative_charged_seconds=state["cumulative_charged_seconds"],
        cumulative_new_target_tokens=state["cumulative_new_target_tokens"],
        average_charged_tokens_per_second=(state["cumulative_new_target_tokens"]/state["cumulative_charged_seconds"]
            if state["cumulative_charged_seconds"] else 0.),milestones=state["milestones"],pairs=state["pairs"],
        final_prepared=state["current_prepared"],final_prepared_sha256=state["current_prepared_sha256"],
        final_receipt=state["current_prior"],final_receipt_sha256=state["current_prior_sha256"],
        sustained_900_pass=state["status"]=="COMPLETE_60M" and all(p["bounded_rate_pass"] for p in state["pairs"]))
    write(root/"result.json",final);print(json.dumps(final,sort_keys=True))
    return 0 if final["sustained_900_pass"] else 2

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    q=sub.add_parser("register")
    for n in ("prepared-campaign","core","handoff","streamed-preflight","prior","gfx803-observer-root","display-icd","display-driver","output"):
        q.add_argument("--"+n,type=Path,required=True)
    for n in ("prepared-campaign-sha256","handoff-sha256","streamed-preflight-sha256","prior-sha256","gfx803-observer-head","display-driver-sha256"):
        q.add_argument("--"+n,required=True)
    q.add_argument("--generation-prior",type=Path);q.add_argument("--generation-prior-sha256")
    q=sub.add_parser("run");q.add_argument("--directory",type=Path,required=True);q.add_argument("--accept-residual-gpu-risk",action="store_true")
    a=p.parse_args()
    return registration(a) if a.command=="register" else run(a)
if __name__=="__main__":raise SystemExit(main())
