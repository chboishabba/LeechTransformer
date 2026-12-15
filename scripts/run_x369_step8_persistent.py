"""One-shot original step8->16 persistent HIP/Vulkan qualification.

CPU prepare, then explicit residual-risk consent. Two original preflights
and three actual bounded learning groups; no checkpoint promotion.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from scripts.x369_queue_transition import require,sha,read,git,GFX,OBSERVER,RADV,STABILITY_BY_PLAN
from scripts.x369_persistent_transition import PHASES,phase_scope,phase_order,phase_end,STABILITY_SCHEMAS,STABILITY16_SCHEMA,STABILITY5M_SCHEMA,score_predecessor,validate_live_predecessor,admitted_new_boot,observed_stability_prior,diagnostic_cold_boot
from scripts.run_x369_step8_queue_transition import prepare,final_payload,rate,publish
ROOT=Path(__file__).resolve().parents[1]

MODULES=("tests.test_x369_queue_transition","tests.test_x369_runtime_phase_isolation",
    "tests.test_x369_bank_snapshot","tests.test_x369_isolated_forward",
    "tests.test_x369_isolated_learning","tests.test_x369_group_supervision",
    "tests.test_x369_persistent_transition","tests.test_x369_spv_model",
    "tests.test_x369_startup","tests.test_x369_parallel2_contract",
    "tests.test_x369_bounded_supervision","tests.test_x369_gfx803_observer",
    "tests.test_x369_resident_decision_parity","tests.test_x369_gate_f_readiness",
    "tests.test_x369_setup_inventory","tests.test_x369_native_orientation_exact")

def test_inventory():
    # Tests are not part of source_identity's executable root set, so
    # separately require the exact tracked test inventory and file hashes.
    tracked={n for n in git(ROOT,"ls-files","-z","--","tests").decode().split("\x00") if n.endswith(".py")}
    actual={str(p.relative_to(ROOT)) for p in (ROOT/"tests").rglob("*.py")}
    require(actual==tracked and not git(ROOT,"status","--porcelain","--untracked-files=no","--","tests").strip()
            and not any((ROOT/n).is_symlink() for n in tracked),"exact clean tracked CPU test inventory")
    return {n:sha(ROOT/n) for n in sorted(tracked)}

def prepare_persistent(a):
    from scripts.x369_gate_f_run import source_gate
    from scripts.x369_shader_admission import validate
    from scripts.x369_source_acceptance import source_identity
    predecessor=score_predecessor(a.prior_fenced,a.score_cross,a.evidence_root)
    diagnostic=getattr(a,"diagnostic_prior",None)
    stability=getattr(a,"stability_updates",12) if getattr(a,"stability_prior",None) is not None or diagnostic is not None else False
    require(stability or getattr(a,"stability_updates",12)==12,"extended profile requires exact prior")
    sequential=getattr(a,"sequential_stability",False)
    require(not sequential or (stability in (176,528) and a.stability_prior is not None and diagnostic is None),
            "sequential successor needs exact successful prior")
    if diagnostic is not None:
        require(a.admitted_new_boot and stability==88 and a.stability_prior is None,
                "explicit fixed five-minute diagnostic from independently admitted cold boot")
        from scripts.x369_device_lease import local_lease
        l=local_lease()
        with l.lock():predecessor["operational"]=diagnostic_cold_boot(l,diagnostic)
        predecessor["diagnostic_prior"]=str(diagnostic.resolve(strict=True))
    elif stability:
        require(not a.admitted_new_boot,"distinct exact prior complete lease, not a new boot claim")
        from scripts.x369_device_lease import local_lease
        l=local_lease()
        with l.lock():predecessor["operational"]=observed_stability_prior(l,a.stability_prior,updates=stability,sequential=sequential)
        predecessor["stability_prior"]=str(a.stability_prior.resolve(strict=True))
    elif a.admitted_new_boot:predecessor["operational"]=admitted_new_boot()
    prepare(a,predecessor=predecessor,stability=stability,sequential=sequential)
    root=a.output.resolve();plan=read(root/"plan.json")
    src=source_identity(ROOT,plan["source_head"]);tests=test_inventory()
    shader=dict(validate(binary_dir=root/"shader-binaries"),source_head=src["head"],core_head=read(root/"uninterrupted.json")["spv_forward"]["core_head"])
    publish(root/"persistent-shader-admission.json",shader)
    source_gate(root,{"source_head":src["head"]},"persistent",MODULES)
    core=Path(read(root/"uninterrupted.json")["spv_forward"]["core_root"])
    for name in ("test_admitted_spirv.py","test_setup_reuse.py","test_pipeline_cache.py"):
        subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p",name],cwd=core,check=True,timeout=90)
    subprocess.run([sys.executable,"-c","import vulkan as v; assert callable(v.lib.vkGetPipelineCacheData) and callable(v.vkCreatePipelineCache) and callable(v.vkDestroyPipelineCache); assert v.ffi.sizeof('size_t')>0"],cwd=core,check=True,timeout=30)
    publish(root/"persistent-core-cache-tests.json",dict(core_head=shader["core_head"],passed=True,gpu_children_started=0,
        tests={name:sha(core/"tests"/name) for name in ("test_admitted_spirv.py","test_setup_reuse.py","test_pipeline_cache.py")}))
    require(source_identity(ROOT,plan["source_head"])==src and test_inventory()==tests,"unchanged source during CPU readiness")
    publish(root/"persistent-readiness.json",dict(schema="x369.persistent-readiness.v1",passed=True,
        source_head=src["head"],plan_sha256=sha(root/"plan.json"),tests=tests,modules=list(MODULES),
        source_gate_sha256=sha(root/"source_gate_persistent.json"),
        shader_sha256=sha(root/"persistent-shader-admission.json"),
        core_cache_test_sha256=sha(root/"persistent-core-cache-tests.json"),gpu_children_started=0))

def check_readiness(root,plan):
    q=read(root/"persistent-readiness.json")
    gate=read(root/"source_gate_persistent.json");shader=read(root/"persistent-shader-admission.json")
    require(q["schema"]=="x369.persistent-readiness.v1" and q["passed"] is True
            and q["source_head"]==plan["source_head"] and q["plan_sha256"]==sha(root/"plan.json")
            and q["tests"]==test_inventory() and q["modules"]==list(MODULES)
            and q["source_gate_sha256"]==sha(root/"source_gate_persistent.json")
            and q["shader_sha256"]==sha(root/"persistent-shader-admission.json") and q["gpu_children_started"]==0
            and gate["source_head"]==plan["source_head"] and gate["modules"]==list(MODULES) and gate["passed"] is True
            and shader["source_head"]==plan["source_head"] and shader["passed"] is True and shader["gpu_executed"] is False
            and shader["core_head"]==read(root/"uninterrupted.json")["spv_forward"]["core_head"],
            "actual source-bound CPU readiness and shader compilation")
    core=Path(read(root/"uninterrupted.json")["spv_forward"]["core_root"]);cache=read(root/"persistent-core-cache-tests.json")
    require(q["core_cache_test_sha256"]==sha(root/"persistent-core-cache-tests.json")
        and cache==dict(core_head=shader["core_head"],passed=True,gpu_children_started=0,
            tests={name:sha(core/"tests"/name) for name in ("test_admitted_spirv.py","test_setup_reuse.py","test_pipeline_cache.py")}),"exact core cache CPU tests")
    versions={tool:subprocess.check_output([tool,"--version"],text=True,timeout=10).strip()
        for tool in ("glslc","spirv-val")}
    from scripts.x369_shader_admission import tool_identity
    require(versions==shader["tools"] and tool_identity()==shader["tool_identity"],"unchanged admitted shader toolchain")
    for row in shader["shaders"]:
        blob=root/"shader-binaries"/(row["spv_sha256"]+".spv")
        require(not blob.is_symlink() and sha(blob)==row["spv_sha256"] and sha(ROOT/row["path"])==row["sha256"],"exact retained admitted SPIR-V")

def check_artifact(root,phase,plan):
    from scripts.x369_geometric_p0 import chain
    spec,out,case,start=phase_scope(root,phase);s=read(spec)
    reg=read(out/"registration.json")
    require(reg["spec"]==s and reg["source"]["head"]==plan["source_head"],
            "actual persistent registration")
    # Registration model identity is the original model digest, not the
    # serialized checkpoint file digest.
    from scripts.x369_queue_transition import MODEL
    initial_model=plan.get("initial_model_sha256",MODEL)
    require(reg["initial_model_sha256"]==initial_model and reg["method"]=="adaptive_unified"
            and reg["objective"]=="ar","actual original registered owners")
    if case:
        path=out/f"preflight_{start:06d}_{case}.json";q=read(path);r=q["result"]
        require(q["case"]==case and q["step"]==start and q["registration_sha256"]==sha(out/"registration.json")
                and q["model_before_sha256"]==initial_model and q["disposable_model_after_sha256"]==initial_model
                and q["checkpoint_written"] is False and r["passed"] is True
                and r["isolated_forced_restore"]["restored_bitwise"] is True,"actual restored preflight")
        if case=="spv_model":
            from models.x369_signed_port_observation import verify
            v=r["literal_signed_port_observation"]
            require(len(v["layers"])==12 and all(x["shape"]==[64,63,2] for x in v["layers"])
                and verify(v,allow_transport=True,batch=s["batch"])
                and r["route_ids_exact"] is all(x["raw_ids_exact"] for x in v["layers"])
                and r["signs_exact"] is all(x["raw_signs_exact"] for x in v["layers"])
                and all(r[k] is True for k in ("registered_ordered_routes_exact","registered_ordered_signs_exact",
                    "registered_source_guard_verified","replay_bitwise","retained_suffix_bitwise",
                    "retained_source_guard_bitwise","native_head_update_verified","coordinate_patch_verified",
                    "live_weight_revision_verified")),"complete original model preflight")
        else:
            require(r["restored_bitwise"] is True and (not r["route_available"] or r["route_cut_verified"] is True)
                    and (not r["even_available"] or r["even_cut_verified"] is True),"complete original local preflight")
        return sha(path),None
    end=phase_end(plan,phase)
    cursor,q=chain(out,reg)
    require(cursor==end and q["step"]==end and q["start_step"]==start,"actual original chunk chain")
    rows=q["trace"][start:end]
    require(len(rows)==end-start and [r["step"] for r in rows]==list(range(start+1,end+1))
            and all(r["baseline_route_guard"] is True and r["registered_source_objective_acceptance"] is True
                and r["backward_calls"]==0 and r["native_model_calls"]>0 and r["seconds"]>0 for r in rows),
            "actual original registered update trace")
    require(sum(r["target_tokens"] for r in rows)/sum(r["seconds"] for r in rows)>=s["min_training_tok_s"],
            "registered throughput floor")
    cp=out/f"step_{end:06d}.pt"
    require(q["checkpoint_sha256"]==sha(cp),"actual diagnostic checkpoint bytes")
    return sha(out/f"receipt_{end:06d}.json"),sha(cp)

def run(a):
    from scripts import x369_device_lease as lease
    from scripts.x369_group_supervision import supervised_group_run
    from scripts.x369_gfx803_observer import passive_observation
    from scripts.x369_source_acceptance import source_identity
    from scripts.x369_p0_learner import run_lock
    from scripts.x369_queue_transition import validate_transition
    from scripts.x369_resume_parity import match_payloads,match_learning_decisions
    root=a.output.resolve(strict=True);plan=read(root/"plan.json")
    stability=plan["schema"] in STABILITY_SCHEMAS
    phases=phase_order(plan)
    require(a.accept_residual_gpu_risk and plan["schema"] in ("x369.step8-persistent-plan.v1",*STABILITY_SCHEMAS)
            and not os.environ.get("RADV_QUEUE_DISABLE"),"explicit persistent changed-runtime risk")
    src=source_identity(ROOT,plan["source_head"])
    check_readiness(root,plan)
    pred=plan["predecessor"]
    require(score_predecessor(pred["fenced"],pred["cross"],pred["evidence"])=={k:v for k,v in pred.items() if k not in ("operational","stability_prior","diagnostic_prior")},"reopened exact local score certificate")
    # Check the complete registered environment before any supervised child.
    s=read(root/"uninterrupted.json");link=s["continuation"]
    parent=Path(link["run"])/"registration.json"
    require(sha(parent)==link["registration_sha256"],"registered parent identity")
    expected=read(parent)["runtime"]["startup_runtime"]
    require(expected["kernel"]==os.uname().release and all(os.environ.get(k)==v for k,v in expected["env"].items()),
            "registered runtime environment mismatch before GPU initialization")
    gfx=a.gfx803_root.resolve(strict=True);local=a.local_output.resolve(strict=True)
    require(local.is_dir() and not local.is_relative_to(root) and not root.is_relative_to(local),
            "separate local observer capture")
    l=lease.local_lease()
    with l.lock():validate_live_predecessor(l,root,plan,phases[0])
    with run_lock(root):
        require(not (root/"run-start.json").exists() and not (root/"result.json").exists()
                and not any((root/k).exists() for k in ("uninterrupted","split")),
                "one-shot persistent qualification; no retry")
        for label in (("uninterrupted",) if stability else ("uninterrupted","split")):
            sp=root/(label+".json")
            require(sha(sp)==plan["specs"][label] and validate_transition(read(sp),src,ROOT,persistent=True)==plan["authorities"][label],
                    "sealed actual registered spec")
        require(sha(root/"initial-bank-snapshot.json")==plan["initial_bank_snapshot_sha256"],"prepared bank snapshot")
        session=local/("persistent-"+sha(root/"plan.json")[:16]);session.mkdir(mode=0o700,exist_ok=False)
        watcher=session/"watcher.py";watcher.write_bytes(git(gfx,"show",GFX+":scripts/gfx803_bounded_devcoredump.py"))
        os.environ.update(X369_STAGE_TRACE="1",X369_RADV_SHA256=RADV,
            X369_TRANSITION_PLAN_SHA=sha(root/"plan.json"),DASHI_VULKAN_SETUP_TRACE="1",
            X369_ADMITTED_SPIRV_MANIFEST=str(root/"persistent-shader-admission.json"),
            X369_ADMITTED_SPIRV_SHA256=sha(root/"persistent-shader-admission.json"))
        publish(root/"run-start.json",dict(schema="x369.persistent-run-start.v1",plan_sha256=sha(root/"plan.json"),
            boot_id=l.boot_id,initial_lease_state_sha256=pred.get("operational",pred)["lease_state_sha256"],local_capture=str(session),
            physical_recovery_certified=False,release_admitted=False))
        profile=STABILITY_BY_PLAN.get(plan["schema"])
        observer_seconds=profile["observer"] if profile else 900
        obs=SimpleNamespace(output=session,gfx803_observer_root=gfx,gfx803_observer_head=OBSERVER,gfx803_observer_seconds=observer_seconds)
        with (session/"watcher.log").open("xb") as log:
            w=subprocess.Popen([sys.executable,str(watcher),"--bdf",l.device,"--output",str(session),"--seconds",str(observer_seconds)],
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                deadline=time.monotonic()+5
                while time.monotonic()<deadline:
                    ready=list(session.glob("devcoredump-*/ready.json"))
                    if len(ready)==1:break
                    require(w.poll() is None,"independent dump watcher ended");time.sleep(.1)
                require(len(ready)==1 and read(ready[0])["boot_id"]==l.boot_id and w.poll() is None,
                        "independent dump watcher ready")
                with passive_observation(obs,sha(root/"plan.json")):
                    lease.GATE_OBSERVER=obs._gfx803_observer
                    try:
                        cache_seed=None
                        for phase in phases:
                            require(w.poll() is None,"watcher ended before group")
                            with l.lock():validate_live_predecessor(l,root,plan,phase)
                            dispatch=session/phase;dispatch.mkdir(mode=0o700)
                            os.environ["X369_DISPATCH_PLAN_DIR"]=str(dispatch)
                            os.environ["X369_DRIVER_PIPELINE_CACHE"]="1"
                            os.environ.pop("X369_PIPELINE_CACHE_SEED",None);os.environ.pop("X369_PIPELINE_CACHE_SEED_SHA",None)
                            if cache_seed is not None:
                                os.environ["X369_PIPELINE_CACHE_SEED"]=str(cache_seed[0])
                                os.environ["X369_PIPELINE_CACHE_SEED_SHA"]=cache_seed[1]
                            extended=profile is not None and profile["updates"]>=16
                            wait_limit=profile["wait"] if profile and phase=="uninterrupted" else 90
                            if extended:
                                def memory_sample():
                                    dev=Path("/sys/bus/pci/devices")/l.device
                                    row={}
                                    for name in ("mem_info_vram_used","mem_info_vram_total","mem_info_gtt_used","mem_info_gtt_total"):
                                        try:row[name]=int((dev/name).read_text())
                                        except (OSError,ValueError):row[name]=None
                                    return row
                                before_memory=memory_sample();group_start=time.monotonic_ns()
                            supervised_group_run([sys.executable,"-m","scripts.x369_persistent_owner",
                                "--root",str(root),"--phase",phase],cwd=ROOT,timeout=wait_limit)
                            if extended:
                                group_elapsed=(time.monotonic_ns()-group_start)/1e9
                                after_memory=memory_sample()
                            returned=read(root/(phase+".returned.json"));native=read(root/(phase+".native.json"))
                            refused=returned.get("disposition")=="performance_refused"
                            if refused:
                                rp=root/(phase+".performance-refusal.json");rr=read(rp)
                                spec,out,case,start=phase_scope(root,phase);end=phase_end(plan,phase)
                                require(case is None and rr["schema"]=="x369.persistent-performance-refusal.v1"
                                    and rr["phase"]==phase and rr["start"]==start and rr["end"]==end
                                    and rr["passed"] is False and rr["checkpoint_written"] is False
                                    and rr["plan_sha256"]==sha(root/"plan.json") and rr["native_sha256"]==sha(root/(phase+".native.json"))
                                    and rr["pid"]==returned["pid"] and rr["native_pid"]==native["pid"]
                                    and rr["session"]==native["session"] and native["settled"]["step"]==end
                                    and rr["hip_synchronized"] is True
                                    and rr["floor"]==read(spec)["min_training_tok_s"]
                                    and [v["step"] for v in rr["trace"]]==list(range(start+1,end+1))
                                    and sum(v["target_tokens"] for v in rr["trace"])==rr["target_tokens"]
                                    and sum(v["seconds"] for v in rr["trace"])==rr["seconds"]
                                    and 0<rr["target_tok_s"]==rr["target_tokens"]/rr["seconds"]<rr["floor"]
                                    and not (out/f"step_{end:06d}.pt").exists() and not (out/f"receipt_{end:06d}.json").exists(),
                                    "exact performance-only refusal")
                                artifact,cp=sha(rp),None
                            else:artifact,cp=check_artifact(root,phase,plan)
                            plans=list(dispatch.glob("plan-*.json"))
                            require(len(plans)==1 and sha(plans[0])==native["dispatch_plan_sha256"],"actual durable native dispatch plan")
                            from scripts.x369_dispatch_plan import setup_inventory
                            dp=read(plans[0]);require(dp["setup_reuse"]==setup_inventory(dp["programs"]),
                                "actual exact setup reuse inventory")
                            cache_path=dispatch/"pipeline-cache.json";cache=read(cache_path);blob=dispatch/"pipeline-cache.bin"
                            require(cache==native["pipeline_cache"] and cache["schema"]=="dashi.vulkan.pipeline-cache.v1"
                                and cache["driver_returned"] is True and cache["identity"]["driver_sha256"]==RADV
                                and cache["identity"]["plan_sha256"]==sha(root/"plan.json")
                                and cache["identity"]["shader_manifest_sha256"]==sha(root/"persistent-shader-admission.json")
                                and cache["seed_receipt_sha256"]==(None if cache_seed is None else cache_seed[1])
                                and not blob.is_symlink() and not cache_path.is_symlink()
                                and 32<=blob.stat().st_size==cache["bytes"]<=64*1024*1024 and sha(blob)==cache["sha256"],
                                "actual returned compatible pipeline cache bytes")
                            with l.lock():
                                state=l.read();j=state["kernel_observation"];group=j["process_group_observation"]
                                require(state["status"]=="complete" and state["exit_returncode"]==0
                                        and state["pid"]==returned["pid"]==group["pgid"]==native["pgid"]
                                        and returned["native_pid"]==native["pid"]!=state["pid"]
                                        and group["leader_reaped"] is True and group["group_absent"] is True
                                        and group["abnormal"] is False and state["boot_id"]==l.boot_id
                                        and state["source_head"]==src["head"] and j["complete"] is True and not j["fault_lines"]
                                        and j["observer_session_id"]==obs._gfx803_observer.id
                                        and state["physical_retirement_certified"] is False
                                        and returned["schema"]=="x369.persistent-group-returned.v1"
                                        and returned["plan_sha256"]==sha(root/"plan.json") and returned["phase"]==phase
                                        and returned["session"]==native["session"] and returned["passed"] is (not refused)
                                        and (not refused or (state.get("workload_disposition")=="performance_refused"
                                            and state["performance_guard_receipt"]["artifact_sha256"]==artifact))
                                        and returned["artifact_sha256"]==artifact and returned["checkpoint_sha256"]==cp
                                        and returned["native_sha256"]==sha(root/(phase+".native.json"))
                                        and native["closed"] is True and native["hip_initialized"] is False
                                        and native["fences_retired"] is True and w.poll() is None,
                                        "independently observed settled group and original artifact")
                                publish(root/(phase+".lease.json"),state)
                                publish(root/(phase+".observed.json"),dict(schema="x369.persistent-group-observed.v1",
                                    phase=phase,passed=not refused,plan_sha256=sha(root/"plan.json"),
                                    artifact_sha256=artifact,checkpoint_sha256=cp,lease_state_sha256=sha(l.state),
                                    lease_copy_sha256=sha(root/(phase+".lease.json")),
                                    returned_sha256=sha(root/(phase+".returned.json")),pipeline_cache_receipt_sha256=sha(cache_path),release_admitted=False))
                            if extended:
                                publish(root/(phase+".lifetime.json"),dict(schema="x369.stability-group-lifetime.v1",
                                    phase=phase,plan_sha256=sha(root/"plan.json"),
                                    observed_sha256=sha(root/(phase+".observed.json")),
                                    supervisor_call_seconds=group_elapsed,child_wait_limit_seconds=wait_limit,
                                    board_memory_before=before_memory,board_memory_after_observed_return=after_memory,
                                    scope="supervisor call wall time includes observation; board-wide read-only memory",
                                    physical_retirement_certified=False))
                            if refused:
                                if stability:break
                                raise ValueError("performance floor refused after clean observed group; no checkpoint or further group")
                            cache_seed=(cache_path,sha(cache_path))
                        if stability:
                            require(phase=="uninterrupted","all stability phases executed")
                            observed=read(root/"uninterrupted.observed.json")
                            end=phase_end(plan,phase)
                            rr=read(root/"uninterrupted.performance-refusal.json") if refused else read(root/"uninterrupted"/f"receipt_{end:06d}.json")
                            start=profile["start"]
                            rows=[v for v in rr["trace"] if start<v["step"]<=end]
                            require([v["step"] for v in rows]==list(range(start+1,end+1))
                                    and all("stability_memory_after_step" in v for v in rows),"complete stability trace")
                            if not refused:require(any(v["accepted"] is True and v["parameter_delta_norm"]>0 for v in rows),"actual productive stability learning")
                            seconds=sum(v["seconds"] for v in rows);tokens=sum(v["target_tokens"] for v in rows)
                            setup=sum(v.get("resident_setup_seconds",0) for v in rows);close=sum(v.get("resident_close_seconds",0) for v in rows)
                            require(seconds>setup+close,"positive resident learning time")
                            result=dict(schema="x369.step8-stability-result.v1",passed=not refused,
                                stability_execution_passed=True,performance_passed=not refused,terminal_parity_paid=False,
                                memory_samples_complete=all(all(x is not None for x in v["stability_memory_after_step"].values()) for v in rows),
                                plan_sha256=sha(root/"plan.json"),source_head=src["head"],boot_id=l.boot_id,
                                groups={p:sha(root/(p+".observed.json")) for p in phases},
                                updates=end-start,target_tokens=tokens,charged_seconds=seconds,setup_seconds=setup,close_seconds=close,
                                charged_tok_s=tokens/seconds,resident_tok_s=tokens/(seconds-setup-close),
                                checkpoint_sha256=observed["checkpoint_sha256"],production_checkpoint_promoted=False,
                                physical_recovery_certified=False,release_admitted=False)
                            if profile["sequential"]:
                                result.update(start_step=start,end_step=end,
                                    parent_checkpoint_sha256=plan["input_checkpoint_sha256"],
                                    sequential_continuation=True)
                            if profile is not None and profile["updates"]>=16:
                                result["lifetime_receipts"]={p:sha(root/(p+".lifetime.json")) for p in phases}
                        else:
                            ar,ap,ah=final_payload(root,"uninterrupted");br,bp,bh=final_payload(root,"split")
                            for k in ("source","runtime","objective","method","prefix","rounds","sigma",
                                    "initial_model_sha256","transfer","execution","trainable"):
                                require(ar[k]==br[k],"original paired registration "+k)
                            checks=match_payloads(ap,bp);checks["learning_decisions"]=match_learning_decisions(ap,bp)
                            rates={"uninterrupted":rate(ap),"split":rate(bp)}
                            require(all(checks.values()) and all(x>=900 for x in rates.values()),"actual split resume and throughput")
                            result=dict(schema="x369.step8-persistent-result.v1",passed=True,
                                plan_sha256=sha(root/"plan.json"),source_head=src["head"],boot_id=l.boot_id,
                                groups={p:sha(root/(p+".observed.json")) for p in PHASES},
                                checks=checks,target_tok_s=rates,checkpoint_sha256={"uninterrupted":ah,"split":bh},
                                production_checkpoint_promoted=False,physical_recovery_certified=False,release_admitted=False)
                    finally:
                        lease.GATE_OBSERVER=None
                        for key in ("X369_DRIVER_PIPELINE_CACHE","X369_PIPELINE_CACHE_SEED","X369_PIPELINE_CACHE_SEED_SHA"):
                            os.environ.pop(key,None)
                require(w.poll() is None,"watcher ended before result")
            finally:
                if sys.exc_info()[0] is None and w.poll() is None:w.terminate();w.wait(timeout=5)
        publish(root/"result.json",result)
        print(json.dumps(result,allow_nan=False))
    if not result["passed"]:raise SystemExit(1)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="action",required=True)
    a=sub.add_parser("prepare")
    for key in ("spec","parent-run","old-checkout","core-root","output","prior-fenced","score-cross","evidence-root"):
        a.add_argument("--"+key,type=Path,required=True)
    a.add_argument("--admitted-new-boot",action="store_true",help="bind existing independent fresh-boot admission; never admit or clear a lease")
    a.add_argument("--stability-prior",type=Path,help="fixed 12-update stability profile from exact clean observed prior; no lease override")
    a.add_argument("--stability-updates",type=int,choices=(12,16,88,176,528),default=12)
    a.add_argument("--sequential-stability",action="store_true",help="resume actual observed five/ten-minute checkpoint; no step8 replay")
    a.add_argument("--diagnostic-prior",type=Path,help="exact failed five-minute run; requires independent cold boot and archived latch")
    b=sub.add_parser("run")
    for key in ("output","gfx803-root","local-output"):b.add_argument("--"+key,type=Path,required=True)
    b.add_argument("--accept-residual-gpu-risk",action="store_true",required=True)
    a=p.parse_args();(prepare_persistent if a.action=="prepare" else run)(a)
if __name__=="__main__":main()
