"""Separate source-bound authority for the original step8 persistent experiment.

Never changes the old serial diagnostic source seal or lease recovery policy.
"""
import json
from pathlib import Path
from scripts.x369_queue_transition import (ORIGINAL,CHANGED,ADDED,require,git,sha,read,
    CORE,CHECKPOINT,MODEL)

ANCHOR="b9fefdbceead1d196c178702ca2a37aeea24bce2"
SEAL="docs/receipts/x369_step8_persistent_source.json"
EVIDENCE="be32214018bb00361d859c83bf2ac93dd4ee3d97"
OLD_FENCED="bc6649c9e4c6f9b42ca446b7af26f515a8e88e11"
BOOT="c1543976-2823-47b7-ba16-588a969aeeda"
PHASES=("spv_model","spv_local","uninterrupted","split12","split16")
STABILITY_SCHEMA="x369.step8-stability-plan.v1"
STABILITY_PRIOR_PLAN="9702e66ffb81ff385029dd69da242c9aa8f470fec984440783ac12170e7d681a"
STABILITY_PRIOR_HEAD="be88b5dd18be7a3be36ec7520c31d1d52d12621d"

def phase_order(plan):
    if plan.get("schema")==STABILITY_SCHEMA:
        require(plan["steps"]==[8,20] and set(plan["specs"])=={"uninterrupted"},"fixed 12-update stability scope")
        return PHASES[:3]
    return PHASES

def phase_end(plan,phase):
    require(phase in phase_order(plan),"registered phase")
    return 20 if plan.get("schema")==STABILITY_SCHEMA else (12 if phase=="split12" else 16)

EXTRA_CHANGED={"scripts/x369_spv_learning.py","scripts/x369_device_lease.py","scripts/x369_shader_admission.py"}
EXTRA_ADDED={"models/x369_signed_port_observation.py","scripts/x369_isolated_learning.py",
    "scripts/x369_group_supervision.py","scripts/x369_persistent_transition.py",
    "scripts/x369_persistent_owner.py","scripts/run_x369_step8_persistent.py"}

def persistent_source_seal(old,src,root):
    require(old["head"]==ORIGINAL,"original accepted source")
    before=old["files"];after=src["files"]
    require(not (set(before)-set(after)) and set(after)-set(before)==ADDED|EXTRA_ADDED,
            "exact persistent added executable inventory")
    require({k for k in before if before[k]!=after[k]}==CHANGED|EXTRA_CHANGED,
            "exact persistent changed executable inventory")
    seal=json.loads(git(root,"show",src["head"]+":"+SEAL))
    require(set(seal)=={"schema","implementation_head","anchor"}
            and seal["schema"]=="x369.persistent-transition-source.v1" and seal["anchor"]==ANCHOR,
            "distinct persistent source seal")
    impl=seal["implementation_head"]
    require(isinstance(impl,str) and len(impl)==40,"sealed implementation head")
    # Reject unreviewed executable changes after the separate seal commit.
    require(not git(root,"diff","--name-only",impl,src["head"],"--","models","scripts","spv/comp","tests").strip(),
            "unsealed persistent executable change")
    import subprocess
    require(subprocess.run(["git","-C",str(root),"merge-base","--is-ancestor",ANCHOR,impl],
            timeout=20).returncode==0,"reviewed persistent ancestry")
    return impl

def phase_scope(root,phase):
    require(phase in PHASES,"explicit persistent phase")
    label="split" if phase.startswith("split") else "uninterrupted"
    case=phase if phase in ("spv_model","spv_local") else None
    return root/(label+".json"),root/label,case,12 if phase=="split16" else 8

def previous_hash(root,plan,phase):
    phases=phase_order(plan);i=phases.index(phase)
    if i==0:return plan["predecessor"].get("operational",plan["predecessor"])["lease_state_sha256"]
    q=read(root/(phases[i-1]+".observed.json"))
    require(q["schema"]=="x369.persistent-group-observed.v1" and q["phase"]==phases[i-1]
            and q["plan_sha256"]==sha(root/"plan.json") and q["passed"] is True,
            "actual previous observed group")
    old=phases[i-1];r=read(root/(old+".returned.json"));state=read(root/(old+".lease.json"))
    j=state["kernel_observation"];group=j["process_group_observation"]
    require(q["returned_sha256"]==sha(root/(old+".returned.json"))
            and q["lease_copy_sha256"]==sha(root/(old+".lease.json"))
            and r["schema"]=="x369.persistent-group-returned.v1" and r["phase"]==old
            and r["plan_sha256"]==q["plan_sha256"] and r["passed"] is True
            and r["artifact_sha256"]==q["artifact_sha256"] and r["checkpoint_sha256"]==q["checkpoint_sha256"]
            and r["pid"]==state["pid"]==group["pgid"] and group["group_absent"] is True
            and group["leader_reaped"] is True and group["abnormal"] is False
            and state["status"]=="complete" and state["exit_returncode"]==0
            and j["complete"] is True and not j["fault_lines"],"actual observed predecessor evidence chain")
    return q["lease_state_sha256"]

def score_predecessor(fenced,cross,evidence):
    """Execute the exact evidence certificate from pinned Git blobs on CPU.
    Never copy local tensor witnesses into Git or synthesize a receipt."""
    import os,subprocess,sys,tempfile
    fenced=Path(fenced).resolve(strict=True);cross=Path(cross).resolve(strict=True)
    evidence=Path(evidence).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="x369-score-certificate-") as tmp:
        tmp=Path(tmp)
        for name in ("x369_offline_route_audit.py","x369_route_score_cross.py","x369_signed_port_obstruction.py"):
            (tmp/name).write_bytes(git(evidence,"show",EVIDENCE+":docs/tools/"+name))
        out=tmp/"certificate.json"
        subprocess.run([sys.executable,str(tmp/"x369_signed_port_obstruction.py"),
            "--run",str(fenced),"--cross",str(cross),"--output",str(out)],
            cwd=tmp,env=dict(os.environ,PYTHONNOUSERSITE="1",PYTHONPATH=""),check=True,timeout=90,
            stdout=subprocess.DEVNULL)
        cert=read(out)
    score=read(cross/"score-receipt.json");result=read(cross/"result.json");state=read(cross/"lease-copy.json")
    require(score["pid"]==state["pid"]==47013 and state["boot_id"]==score["boot_id"]==BOOT
            and state["device"]=="0000:01:00.0" and state["source_head"]==OLD_FENCED
            and cert["raw_ordered_gate_passed"] is False and cert["exact_signed_bidi_transport"] is True
            and cert["sites"]==48384 and result["lease_copy_sha256"]==sha(cross/"lease-copy.json"),
            "actual score-cross predecessor, not historical fenced-forward lease")
    return dict(fenced=str(fenced),cross=str(cross),evidence=str(evidence),boot_id=BOOT,pid=47013,
        fenced_result_sha256=sha(fenced/"result.json"),score_result_sha256=sha(cross/"result.json"),
        score_receipt_sha256=sha(cross/"score-receipt.json"),lease_copy_sha256=sha(cross/"lease-copy.json"),
        lease_state_sha256=result["lease_state_sha256"])

def admitted_new_boot():
    """Read-only snapshot of the independently admitted fresh OS lifetime."""
    from scripts.x369_device_lease import local_lease
    lease=local_lease()
    with lease.lock():
        state=lease.check_current_cold_boot()
        require(lease.boot_id!=BOOT and lease.device=="0000:01:00.0"
                and state.get("stage") in ("cold_boot_operational_candidate","new_boot_operational_candidate")
                and state.get("pid") is None and state.get("real_recovery_admitted") is False,
                "fresh independent operational admission; not historical score lease")
        return dict(boot_id=lease.boot_id,lease_state_sha256=sha(lease.state),state=state)

def observed_stability_prior(lease, prior):
    """Reopen only the exact clean, already-complete performance refusal."""
    prior=Path(prior).resolve(strict=True)
    require(sha(prior/"plan.json")==STABILITY_PRIOR_PLAN,"exact prior physical attempt")
    p=read(prior/"plan.json")
    require(p["source_head"]==STABILITY_PRIOR_HEAD and p["schema"]=="x369.step8-persistent-plan.v1"
            and p["predecessor"]["operational"]["boot_id"]==lease.boot_id,"same observed operational boot")
    state=lease.check_current_cold_boot()
    q=read(prior/"uninterrupted.observed.json");copy=prior/"uninterrupted.lease.json"
    j=state["kernel_observation"];group=j["process_group_observation"]
    require(state==read(copy) and state["status"]=="complete" and state["exit_returncode"]==0
            and state["workload_disposition"]=="performance_refused" and state["source_head"]==STABILITY_PRIOR_HEAD
            and state["output"]==str(prior/"uninterrupted") and state["device"]==lease.device=="0000:01:00.0"
            and state["boot_id"]==lease.boot_id and state["requires_passive_observer"] is True
            and state["physical_retirement_certified"] is False and j["complete"] is True and not j["fault_lines"]
            and group["pgid"]==state["pid"] and group["leader_reaped"] is True
            and group["group_absent"] is True and group["abnormal"] is False
            and q["schema"]=="x369.persistent-group-observed.v1" and q["phase"]=="uninterrupted"
            and q["passed"] is False and q["checkpoint_sha256"] is None
            and q["plan_sha256"]==STABILITY_PRIOR_PLAN and q["lease_copy_sha256"]==sha(copy)
            and q["lease_state_sha256"]==sha(lease.state)
            and q["artifact_sha256"]==state["performance_guard_receipt"]["artifact_sha256"]
            and q["returned_sha256"]==sha(prior/"uninterrupted.returned.json")
            and lease.verify_performance_return(state),"exact clean observed performance-only predecessor")
    return dict(boot_id=lease.boot_id,lease_state_sha256=sha(lease.state),state=state)

def execution_boot(plan):
    return plan["predecessor"].get("operational",{}).get("boot_id",BOOT)

def validate_live_predecessor(lease,root,plan,phase):
    require(lease.boot_id==execution_boot(plan)
            and lease.device=="0000:01:00.0" and sha(lease.state)==previous_hash(root,plan,phase),
            "current complete observed predecessor; no intervening GPU attempt")
    state=lease.read()
    phases=phase_order(plan);i=phases.index(phase)
    operational=plan["predecessor"].get("operational") if i==0 else None
    if i==0 and plan.get("schema")==STABILITY_SCHEMA:
        require(operational==observed_stability_prior(lease,plan["predecessor"]["stability_prior"]),
                "unchanged exact prior clean group")
    elif operational is not None:
        require(state==operational["state"] and lease.boot_id!=BOOT
                and state.get("stage") in ("cold_boot_operational_candidate","new_boot_operational_candidate")
                and state.get("pid") is None and state.get("real_recovery_admitted") is False,
                "exact independently admitted fresh boot state")
    else:
        copy=(Path(plan["predecessor"]["cross"])/"lease-copy.json" if i==0 else root/(phases[i-1]+".lease.json"))
        require(state==read(copy) and state["exit_returncode"]==0,"live state agrees with actual observed lease copy")
    require(state["status"]=="complete"
            and state["requires_passive_observer"] is True
            and state["kernel_observation"]["complete"] is True and not state["kernel_observation"]["fault_lines"],
            "live monitored admission")
    lease._verify_boot_receipt(state)
    return state
