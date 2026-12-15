"""Separate source-bound authority for the original step8 persistent experiment.

Never changes the old serial diagnostic source seal or lease recovery policy.
"""
import json
from pathlib import Path
from scripts.x369_queue_transition import (ORIGINAL,CHANGED,ADDED,require,git,sha,read,
    CORE,CHECKPOINT,MODEL,STABILITY_BY_PLAN,stability_profile)

ANCHOR="b9fefdbceead1d196c178702ca2a37aeea24bce2"
SEAL="docs/receipts/x369_step8_persistent_source.json"
EVIDENCE="be32214018bb00361d859c83bf2ac93dd4ee3d97"
OLD_FENCED="bc6649c9e4c6f9b42ca446b7af26f515a8e88e11"
BOOT="c1543976-2823-47b7-ba16-588a969aeeda"
PHASES=("spv_model","spv_local","uninterrupted","split12","split16")
STABILITY_SCHEMA="x369.step8-stability-plan.v1"
STABILITY_PRIOR_PLAN="9702e66ffb81ff385029dd69da242c9aa8f470fec984440783ac12170e7d681a"
STABILITY_PRIOR_HEAD="be88b5dd18be7a3be36ec7520c31d1d52d12621d"
STABILITY16_SCHEMA="x369.step8-stability16-plan.v1"
STABILITY5M_SCHEMA="x369.step8-stability5m-plan.v1"
STABILITY_SCHEMAS=tuple(STABILITY_BY_PLAN)
STABILITY5M_PRIOR_PLAN="05f8f5e52688ea73d2c7c6cb32aff50004b074b0212e2c14d89c0cf45fc6f779"
STABILITY5M_PRIOR_HEAD="3cfcecf9d58d4203523847a4f3bd3fdbceb699de"
STABILITY16_PRIOR_PLAN="bfff56d18240f9ace388fa88af0ad7a4d2faa0e1b8738caabda77152118a5daa"
STABILITY16_PRIOR_HEAD="294a2d8cc12c0d70277c97b678b5751a1ba6f6c3"

def phase_order(plan):
    if plan.get("schema") in STABILITY_SCHEMAS:
        profile=STABILITY_BY_PLAN[plan["schema"]]
        require(plan["steps"]==[profile["start"],profile["end"]] and set(plan["specs"])=={"uninterrupted"},"fixed stability scope")
        return PHASES[:3]
    return PHASES

def phase_end(plan,phase):
    require(phase in phase_order(plan),"registered phase")
    return STABILITY_BY_PLAN[plan["schema"]]["end"] if plan.get("schema") in STABILITY_SCHEMAS else (12 if phase=="split12" else 16)

EXTRA_CHANGED={"scripts/x369_spv_learning.py","scripts/x369_device_lease.py","scripts/x369_shader_admission.py","spv/comp/x369_live_c3_parallel2.comp"}
EXTRA_ADDED={"models/x369_signed_port_observation.py","scripts/x369_isolated_learning.py",
    "scripts/x369_group_supervision.py","scripts/x369_persistent_transition.py",
    "scripts/x369_persistent_owner.py","scripts/run_x369_step8_persistent.py",
    "scripts/x369_orientation_precision_cut.py"}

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
    plan=read(root/"plan.json") if (root/"plan.json").is_file() else {}
    profile=STABILITY_BY_PLAN.get(plan.get("schema"))
    return root/(label+".json"),root/label,case,profile["start"] if profile else 12 if phase=="split16" else 8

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

def historical_sequential_parent(prior,successor,head):
    """Reopen immutable evidence separately from the current lease check.
    Used inside the isolated child after the supervisor has advanced it."""
    require(successor["sequential"] is True,"explicit sequential successor")
    previous={176:88,528:176}[successor["updates"]]
    profile=stability_profile(previous,sequential=previous==176)
    prior=Path(prior).resolve(strict=True);p=read(prior/"plan.json");r=read(prior/"result.json")
    end=profile["end"];run=prior/"uninterrupted"
    reg_path=run/"registration.json";rp=run/f"receipt_{end:06d}.json";cp=run/f"step_{end:06d}.pt"
    reg=read(reg_path);receipt=read(rp)
    observed=read(prior/"uninterrupted.observed.json");returned=read(prior/"uninterrupted.returned.json")
    lease_copy=prior/"uninterrupted.lease.json";state=read(lease_copy)
    native_path=prior/"uninterrupted.native.json";native=read(native_path)
    life_path=prior/"uninterrupted.lifetime.json";life=read(life_path)
    pin=sha(prior/"plan.json");checkpoint_sha=sha(cp);artifact=sha(rp)
    j=state["kernel_observation"];group=j["process_group_observation"]
    require(p["schema"]==profile["plan"] and p["steps"]==[profile["start"],end] and
        end==successor["start"] and p["source_head"]==r["source_head"]==head and
        r["schema"]=="x369.step8-stability-result.v1" and r["plan_sha256"]==pin and
        all(r.get(k) is True for k in ("passed","stability_execution_passed","performance_passed","memory_samples_complete")) and
        r["updates"]==previous and r["charged_tok_s"]>=900 and
        p["specs"]["uninterrupted"]==sha(prior/"uninterrupted.json") and
        reg["spec"]==read(prior/"uninterrupted.json") and reg["source"]["head"]==head and
        reg["spec"]["queue_transition"]["schema"]==profile["transition"] and
        receipt["registration_sha256"]==sha(reg_path) and receipt["step"]==end and
        receipt["start_step"]==profile["start"] and len(receipt["trace"])==end and
        receipt["checkpoint_sha256"]==checkpoint_sha==r["checkpoint_sha256"] and
        reg["spec"]["steps"]==end and reg["spec"]["chunk_steps"]==previous and
        reg["spec"]["batch"]==64 and reg["spec"]["spv_forward"]["tile_tokens"]==16 and
        reg["spec"]["spv_forward"]["port_mode"]=="parallel2" and reg["spec"]["min_training_tok_s"]>=900,
        "actual preceding sequential original checkpoint")
    rows=receipt["trace"][profile["start"]:end]
    require([v["step"] for v in rows]==list(range(profile["start"]+1,end+1)) and
        all(v["baseline_route_guard"] is True and v["registered_source_objective_acceptance"] is True and
            v["native_model_calls"]>0 and v["backward_calls"]==0 and
            type(v["target_tokens"]) is int and v["target_tokens"]>0 and v["seconds"]>0 for v in rows) and
        any(v["accepted"] is True and v["parameter_delta_norm"]>0 for v in rows) and
        sum(v["target_tokens"] for v in rows)==r["target_tokens"] and
        sum(v["seconds"] for v in rows)==r["charged_seconds"] and
        r["charged_tok_s"]==r["target_tokens"]/r["charged_seconds"],
        "exact original productive trace and charged rate")
    require(r["groups"]["uninterrupted"]==sha(prior/"uninterrupted.observed.json") and
        r["lifetime_receipts"]["uninterrupted"]==sha(life_path) and
        life["plan_sha256"]==pin and life["observed_sha256"]==r["groups"]["uninterrupted"] and
        observed["schema"]=="x369.persistent-group-observed.v1" and observed["phase"]=="uninterrupted" and
        observed["passed"] is True and observed["plan_sha256"]==pin and
        observed["lease_copy_sha256"]==sha(lease_copy) and
        observed["returned_sha256"]==sha(prior/"uninterrupted.returned.json") and
        returned["schema"]=="x369.persistent-group-returned.v1" and returned["passed"] is True and
        returned["phase"]=="uninterrupted" and returned["plan_sha256"]==pin and
        observed["artifact_sha256"]==returned["artifact_sha256"]==artifact and
        observed["checkpoint_sha256"]==returned["checkpoint_sha256"]==checkpoint_sha and
        returned["native_sha256"]==sha(native_path) and native["model_sha256"]==receipt["model_sha256"] and
        native["closed"] is True and native["fences_retired"] is True and native["hip_initialized"] is False and
        native["settled"]["step"]==end and
        returned["pid"]==state["pid"]==group["pgid"]==native["pgid"] and
        state["source_head"]==head and state["output"]==str(run) and state["status"]=="complete" and
        state["exit_returncode"]==0 and r["boot_id"]==state["boot_id"]==returned["boot_id"] and
        state["device"]=="0000:01:00.0" and state["requires_passive_observer"] is True and
        state["physical_retirement_certified"] is False and
        j["complete"] is True and not j["fault_lines"] and bool(j["observer_session_id"]) and
        group["leader_reaped"] is True and group["group_absent"] is True and group["abnormal"] is False,
        "exact preceding independently observed original native return")
    return dict(link=dict(run=str(run),step=end,registration_sha256=sha(reg_path),receipt_sha256=artifact),
        checkpoint=str(cp),checkpoint_sha256=checkpoint_sha,model_sha256=receipt["model_sha256"],
        plan_sha256=pin,result_sha256=sha(prior/"result.json"))

def observed_long_stability_prior(lease,prior,updates,*,sequential=False):
    """Only a successful immediately preceding duration on the same sealed
    source and current observed lease may authorize a longer independent
    step8-start qualification. No restart of a failed attempt."""
    previous={176:88,528:176}[updates]
    profile=stability_profile(previous,sequential=sequential and previous==176);successor=stability_profile(updates,sequential=sequential)
    prior=Path(prior).resolve(strict=True);pin=sha(prior/"plan.json")
    p=read(prior/"plan.json");r=read(prior/"result.json")
    head=git(Path(__file__).resolve().parents[1],"rev-parse","HEAD").decode().strip()
    state=lease.check_current_cold_boot();copy=prior/"uninterrupted.lease.json"
    q=read(prior/"uninterrupted.observed.json");returned=read(prior/"uninterrupted.returned.json")
    life=read(prior/"uninterrupted.lifetime.json")
    end=profile["end"];cp=prior/"uninterrupted"/f"step_{end:06d}.pt"
    artifact=prior/"uninterrupted"/f"receipt_{end:06d}.json"
    j=state["kernel_observation"];group=j["process_group_observation"]
    require(p["schema"]==profile["plan"] and p["steps"]==[profile["start"],end] and
        p["source_head"]==r["source_head"]==head and
        p["predecessor"]["operational"]["boot_id"]==lease.boot_id==r["boot_id"] and
        phase_order(p)==PHASES[:3] and
        p["specs"]["uninterrupted"]==sha(prior/"uninterrupted.json") and
        r["schema"]=="x369.step8-stability-result.v1" and r["plan_sha256"]==pin and
        all(r.get(k) is True for k in ("passed","stability_execution_passed","performance_passed","memory_samples_complete")) and
        r["updates"]==previous and r["charged_tok_s"]>=900 and
        r["groups"]["uninterrupted"]==sha(prior/"uninterrupted.observed.json") and
        r["lifetime_receipts"]["uninterrupted"]==sha(prior/"uninterrupted.lifetime.json") and
        life["plan_sha256"]==pin and life["phase"]=="uninterrupted" and
        life["observed_sha256"]==sha(prior/"uninterrupted.observed.json") and
        life["child_wait_limit_seconds"]==profile["wait"],
        "complete preceding duration and original performance gate")
    require(state==read(copy) and state["status"]=="complete" and state["exit_returncode"]==0 and
        state["source_head"]==head and state["output"]==str(prior/"uninterrupted") and
        state["device"]==lease.device=="0000:01:00.0" and state["boot_id"]==lease.boot_id and
        state["requires_passive_observer"] is True and state["physical_retirement_certified"] is False and
        j["complete"] is True and not j["fault_lines"] and bool(j.get("observer_session_id")) and
        group["pgid"]==state["pid"] and group["leader_reaped"] is True and
        group["group_absent"] is True and group["abnormal"] is False and
        q["schema"]=="x369.persistent-group-observed.v1" and q["phase"]=="uninterrupted" and
        q["passed"] is True and q["plan_sha256"]==pin and
        q["lease_copy_sha256"]==sha(copy) and q["lease_state_sha256"]==sha(lease.state) and
        q["returned_sha256"]==sha(prior/"uninterrupted.returned.json") and
        returned["schema"]=="x369.persistent-group-returned.v1" and
        returned["passed"] is True and returned["pid"]==state["pid"] and
        returned["plan_sha256"]==pin and returned["phase"]=="uninterrupted" and
        q["checkpoint_sha256"]==returned["checkpoint_sha256"]==r["checkpoint_sha256"]==sha(cp) and
        q["artifact_sha256"]==returned["artifact_sha256"]==sha(artifact),
        "current independently observed complete predecessor, exact checkpoint")
    active=r["charged_seconds"]-r["setup_seconds"]-r["close_seconds"]
    whole=life["supervisor_call_seconds"]
    estimate=whole+(updates-previous)*active/previous
    require(0<active<=r["charged_seconds"]<=whole<=profile["wait"]+15 and
        estimate<=successor["wait"]-60,"longer profile needs measured timing margin")
    out=dict(boot_id=lease.boot_id,lease_state_sha256=sha(lease.state),state=state,
        timing_projection=dict(prior_result_sha256=sha(prior/"result.json"),projection_only=True,
            modeled_supervisor_call_seconds=estimate,child_wait_limit_seconds=successor["wait"]))
    if sequential:out["sequential_parent"]=historical_sequential_parent(prior,successor,head)
    return out

def observed_stability_prior(lease, prior, *, updates=12,sequential=False):
    """Reopen only the exact clean, already-complete performance refusal."""
    if updates in (176,528):return observed_long_stability_prior(lease,prior,updates,sequential=sequential)
    require(not sequential,"only longer profiles can be sequential")
    prior=Path(prior).resolve(strict=True)
    require(updates in (12,16,88),"fixed successor profile")
    pin,head,schema={
        12:(STABILITY_PRIOR_PLAN,STABILITY_PRIOR_HEAD,"x369.step8-persistent-plan.v1"),
        16:(STABILITY16_PRIOR_PLAN,STABILITY16_PRIOR_HEAD,STABILITY_SCHEMA),
        88:(STABILITY5M_PRIOR_PLAN,STABILITY5M_PRIOR_HEAD,STABILITY16_SCHEMA)}[updates]
    require(sha(prior/"plan.json")==pin,"exact prior physical attempt")
    p=read(prior/"plan.json")
    require(p["source_head"]==head and p["schema"]==schema
            and p["predecessor"]["operational"]["boot_id"]==lease.boot_id,"same observed operational boot")
    state=lease.check_current_cold_boot()
    q=read(prior/"uninterrupted.observed.json");copy=prior/"uninterrupted.lease.json"
    j=state["kernel_observation"];group=j["process_group_observation"]
    require(state==read(copy) and state["status"]=="complete" and state["exit_returncode"]==0
            and state["workload_disposition"]=="performance_refused" and state["source_head"]==head
            and state["output"]==str(prior/"uninterrupted") and state["device"]==lease.device=="0000:01:00.0"
            and state["boot_id"]==lease.boot_id and state["requires_passive_observer"] is True
            and state["physical_retirement_certified"] is False and j["complete"] is True and not j["fault_lines"]
            and group["pgid"]==state["pid"] and group["leader_reaped"] is True
            and group["group_absent"] is True and group["abnormal"] is False
            and q["schema"]=="x369.persistent-group-observed.v1" and q["phase"]=="uninterrupted"
            and q["passed"] is False and q["checkpoint_sha256"] is None
            and q["plan_sha256"]==pin and q["lease_copy_sha256"]==sha(copy)
            and q["lease_state_sha256"]==sha(lease.state)
            and q["artifact_sha256"]==state["performance_guard_receipt"]["artifact_sha256"]
            and q["returned_sha256"]==sha(prior/"uninterrupted.returned.json")
            and lease.verify_performance_return(state),"exact clean observed performance-only predecessor")
    out=dict(boot_id=lease.boot_id,lease_state_sha256=sha(lease.state),state=state)
    if updates==16:
        result=read(prior/"result.json");rr=read(prior/"uninterrupted.performance-refusal.json")
        require(result["schema"]=="x369.step8-stability-result.v1" and result["plan_sha256"]==pin
                and result["source_head"]==head and result["boot_id"]==lease.boot_id
                and result["stability_execution_passed"] is True and result["performance_passed"] is False
                and result["updates"]==12 and result["memory_samples_complete"] is True
                and result["groups"]["uninterrupted"]==sha(prior/"uninterrupted.observed.json")
                and rr["start"]==8 and rr["end"]==20 and rr["target_tokens"]==48384,
                "actual prior twelve-update stability result")
        arm=(state["exit_observed_ns"]-state["realtime_ns"])/1e9
        resident=rr["seconds"]-sum(v.get("resident_setup_seconds",0)+v.get("resident_close_seconds",0) for v in rr["trace"])
        require(0<resident<=rr["seconds"]<=arm<90,"consistent prior measured intervals")
        estimate=arm+4*resident/12
        require(estimate<=80,"insufficient modeled margin for fixed 16-update profile")
        out["timing_projection"]=dict(prior_arm_to_observed_exit_seconds=arm,prior_resident_seconds=resident,
            modeled_arm_to_observed_exit_seconds=estimate,unmeasured_prearm_reserve_seconds=90-estimate,
            projection_only=True,prior_result_sha256=sha(prior/"result.json"))
    if updates==88:
        result=read(prior/"result.json");rr=read(prior/"uninterrupted.performance-refusal.json")
        life=read(prior/"uninterrupted.lifetime.json")
        require(result["schema"]=="x369.step8-stability-result.v1" and result["plan_sha256"]==pin
                and result["source_head"]==head and result["boot_id"]==lease.boot_id
                and result["stability_execution_passed"] is True and result["performance_passed"] is False
                and result["updates"]==16 and result["memory_samples_complete"] is True
                and result["groups"]["uninterrupted"]==sha(prior/"uninterrupted.observed.json")
                and result["lifetime_receipts"]["uninterrupted"]==sha(prior/"uninterrupted.lifetime.json")
                and life["phase"]=="uninterrupted" and life["plan_sha256"]==pin
                and life["observed_sha256"]==sha(prior/"uninterrupted.observed.json")
                and life["child_wait_limit_seconds"]==90
                and rr["start"]==8 and rr["end"]==24 and rr["target_tokens"]==64512,
                "actual prior sixteen-update stability result")
        resident=rr["seconds"]-sum(v.get("resident_setup_seconds",0)+v.get("resident_close_seconds",0) for v in rr["trace"])
        whole=life["supervisor_call_seconds"]
        require(0<resident<=rr["seconds"]<=whole<120,"consistent prior measured intervals")
        active=88*resident/16
        estimate=whole+72*resident/16
        require(280<=active<=340 and estimate<=380,"five-minute profile outside modeled envelope")
        out["timing_projection"]=dict(prior_supervisor_call_seconds=whole,prior_resident_seconds=resident,
            modeled_active_seconds=active,modeled_supervisor_call_seconds=estimate,
            child_wait_limit_seconds=420,projection_only=True,prior_result_sha256=sha(prior/"result.json"))
    return out

FAILED5M_PLAN="0d2770e541458e0bacc1df66eda1234c3fd7490fe2e3c1d4af2794c9d2397e69"
FAILED5M_HEAD="055565a555f4017b0bb6499cecb813707f3a7d1e"
FAILED5M_BOOT="84a41ff2-4eab-4a01-8df0-8360affdc1fc"
FAILED5M_LEASE="133eaceaecfbf6dcd7e31f1d505d0a90d8d513bebe777ce6f42da9a38243e5bd"

REPLAY63_PLAN="59602816c66cd7ec4234e54638a248bc42d058439b5213d70cb41117393090d6"
REPLAY63_HEAD="99713001596a4b3826e7b618781f910a2946fa21"
REPLAY63_BOOT="cd8b3386-aedc-4f8b-bbf8-044cf7f61428"
REPLAY63_PID=9760
REPLAY63_WITNESS="19ca45161e1d34982f1913ffb10bb224e2c9e34c1f38f79d1be840e8d52eddf0"

def replay63_cold_boot(lease,prior):
    """Bind the latest exact failed replay to the existing cold checker.
    No new admission mechanism, latch removal, or fabricated fault hash."""
    require(sha(prior/"plan.json")==REPLAY63_PLAN,"exact step63 replay plan")
    p=read(prior/"plan.json");start=read(prior/"run-start.json")
    require(p["source_head"]==REPLAY63_HEAD and p["schema"]==STABILITY5M_SCHEMA
        and p["steps"]==[8,96] and start["plan_sha256"]==REPLAY63_PLAN
        and start["boot_id"]==REPLAY63_BOOT and not (prior/"result.json").exists()
        and not (prior/"uninterrupted"/"step_000096.pt").exists(),
        "exact failed step63 replay with no terminal promotion")
    witness=Path(start["local_capture"])/"uninterrupted.failed-baseline-host.pt"
    require(sha(witness)==REPLAY63_WITNESS,"actual retained step63 witness bytes")
    state=lease.check_current_cold_boot()
    require(lease.boot_id!=REPLAY63_BOOT and lease.device=="0000:01:00.0"
        and state["stage"]=="cold_boot_operational_candidate" and state["pid"] is None
        and state["real_recovery_admitted"] is False,"existing independent cold admission")
    receipt=lease._verify_boot_receipt(state)
    require(receipt["operator_cold_power_cycle_confirmed"] is True
        and receipt["physical_retirement_certified"] is False,"actual cold-power checker")
    archive=Path(state["cold_boot_receipt"]["path"]).parent;raw=[]
    for i,digest in enumerate(receipt["fault_sha256"]):
        path=archive/f"fault-{i}.json"
        require(sha(path)==digest,"exact archived incident bytes")
        raw.append((digest,read(path)))
    old=[(h,v) for h,v in raw if v.get("schema")=="x369.device-lease.v1"
        and v.get("boot_id")==REPLAY63_BOOT and v.get("pid")==REPLAY63_PID]
    require(len(old)==1,"latest blocked lease present in independent archive")
    digest,v=old[0];j=v["kernel_observation"];group=j["process_group_observation"]
    require(v["status"]=="blocked" and v["device"]==lease.device and v["source_head"]==REPLAY63_HEAD
        and v["output"]==str(prior/"uninterrupted") and v["error_type"]=="ValueError"
        and v["exit_returncode"]==1 and j["complete"] is True and not j["fault_lines"]
        and group["pgid"]==REPLAY63_PID and group["leader_reaped"] is True
        and group["group_absent"] is True,"actual independently archived numerical refusal")
    latches=[h for h,v in raw if v.get("schema")=="x369.supervisor-fault.v1"
        and v.get("boot_id")==REPLAY63_BOOT and v.get("pid")==REPLAY63_PID
        and v.get("pgid")==REPLAY63_PID]
    require(bool(latches),"latest independent supervisor latch in archive")
    return dict(boot_id=lease.boot_id,lease_state_sha256=sha(lease.state),state=state,
        failed_plan_sha256=REPLAY63_PLAN,failed_lease_sha256=digest,
        archived_latch_sha256=latches,witness_sha256=REPLAY63_WITNESS,
        physical_retirement_certified=False)

def diagnostic_cold_boot(lease,prior):
    """Read existing independent cold admission and the exact archived incident.
    Never changes a lease, clears a latch, or certifies physical retirement.
    """
    prior=Path(prior).resolve(strict=True)
    if sha(prior/"plan.json")==REPLAY63_PLAN:return replay63_cold_boot(lease,prior)
    require(sha(prior/"plan.json")==FAILED5M_PLAN,"exact failed five-minute plan")
    p=read(prior/"plan.json");start=read(prior/"run-start.json")
    require(p["source_head"]==FAILED5M_HEAD and p["schema"]==STABILITY5M_SCHEMA
            and p["steps"]==[8,96] and start["plan_sha256"]==FAILED5M_PLAN
            and start["boot_id"]==FAILED5M_BOOT
            and not (prior/"result.json").exists()
            and not (prior/"uninterrupted"/"step_000096.pt").exists(),"exact failed run without terminal promotion")
    state=lease.check_current_cold_boot()
    require(lease.boot_id!=FAILED5M_BOOT and lease.device=="0000:01:00.0"
            and state["stage"]=="cold_boot_operational_candidate" and state["pid"] is None
            and state["real_recovery_admitted"] is False,"independent new cold-power operational admission")
    receipt=lease._verify_boot_receipt(state)
    require(receipt["operator_cold_power_cycle_confirmed"] is True
            and receipt["physical_retirement_certified"] is False
            and FAILED5M_LEASE in receipt["fault_sha256"],"cold checker bound the exact blocked state")
    archive=Path(state["cold_boot_receipt"]["path"]).parent
    raw=[]
    for i,digest in enumerate(receipt["fault_sha256"]):
        path=archive/f"fault-{i}.json"
        require(sha(path)==digest,"exact archived fault bytes")
        raw.append((digest,read(path)))
    old=next(v for h,v in raw if h==FAILED5M_LEASE)
    require(old["status"]=="blocked" and old["boot_id"]==FAILED5M_BOOT and old["pid"]==519248
            and old["source_head"]==FAILED5M_HEAD and old["output"]==str(prior/"uninterrupted")
            and old["error_type"]=="ValueError" and old["exit_returncode"]==1
            and old["kernel_observation"]["complete"] is True and not old["kernel_observation"]["fault_lines"]
            and old["kernel_observation"]["process_group_observation"]["group_absent"] is True,
            "actual prior numerical refusal, not recovery authority")
    latches=[h for h,v in raw if v.get("schema")=="x369.supervisor-fault.v1"
        and v.get("boot_id")==FAILED5M_BOOT and v.get("pid")==519248 and v.get("pgid")==519248]
    require(bool(latches),"original independent supervisor latch archived by existing checker")
    return dict(boot_id=lease.boot_id,lease_state_sha256=sha(lease.state),state=state,
        failed_plan_sha256=FAILED5M_PLAN,failed_lease_sha256=FAILED5M_LEASE,
        archived_latch_sha256=latches,physical_retirement_certified=False)

def execution_boot(plan):
    return plan["predecessor"].get("operational",{}).get("boot_id",BOOT)

def validate_live_predecessor(lease,root,plan,phase):
    require(lease.boot_id==execution_boot(plan)
            and lease.device=="0000:01:00.0" and sha(lease.state)==previous_hash(root,plan,phase),
            "current complete observed predecessor; no intervening GPU attempt")
    state=lease.read()
    phases=phase_order(plan);i=phases.index(phase)
    operational=plan["predecessor"].get("operational") if i==0 else None
    if i==0 and "diagnostic_prior" in plan["predecessor"]:
        require(plan.get("schema")==STABILITY5M_SCHEMA and "stability_prior" not in plan["predecessor"]
                and operational==diagnostic_cold_boot(lease,plan["predecessor"]["diagnostic_prior"]),
                "unchanged independently admitted diagnostic cold boot")
    elif i==0 and plan.get("schema") in STABILITY_SCHEMAS:
        require(operational==observed_stability_prior(lease,plan["predecessor"]["stability_prior"],
                    updates=STABILITY_BY_PLAN[plan["schema"]]["updates"],
                    sequential=STABILITY_BY_PLAN[plan["schema"]]["sequential"]),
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
