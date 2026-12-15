"""Source-bound one-shot graphics+compute continuation, original step8 to 16.
Prepare is CPU-only. Run is explicitly operator-armed, never retries.
"""
import argparse,json,os,shutil,subprocess,sys,time
from pathlib import Path
from types import SimpleNamespace
from scripts.x369_queue_transition import (ORIGINAL,CORE,CHECKPOINT,RADV,FAILED_BOOT,GFX,OBSERVER,
    require,sha,read,git,construct_spec,validate_transition,check_preflight,failed_boot,stability_profile)
ROOT=Path(__file__).resolve().parents[1]

def publish(path,row):
    from scripts.x369_process_owner_learning import durable_receipt
    durable_receipt(path,row)

def prepare(a,*,predecessor=None,stability=False,sequential=False):
    from scripts.x369_source_acceptance import source_identity
    from scripts.x369_p0_learner import run_lock
    original=a.spec.resolve(strict=True);parent=a.parent_run.resolve(strict=True)
    old_checkout=a.old_checkout.resolve(strict=True);core=a.core_root.resolve(strict=True)
    output=a.output.resolve();src=source_identity(ROOT,git(ROOT,"rev-parse","HEAD").decode().strip())
    require(not output.exists() and not output.is_relative_to(parent) and not parent.is_relative_to(output),
            "fresh separate diagnostic output")
    probe="""import json,sys
from pathlib import Path
from scripts.x369_p0_active import admission
from scripts.x369_source_acceptance import source_identity
from scripts.x369_geometric_p0 import chain
from scripts.x369_corpus_admission import strict_json,require
p=Path(sys.argv[1]);d=Path(sys.argv[2]);s=strict_json(p.read_bytes());r=strict_json((d/'registration.json').read_bytes())
require(s==r['spec'] and source_identity(Path.cwd(),s['source_head'])==r['source'],'original registered source')
end,_=chain(d,r)
require(end==8,'original latest committed cursor must be 8')
print(json.dumps({k:str(v) for k,v in admission(s,p.parent).items()}))
"""
    from contextlib import ExitStack
    with ExitStack() as locks:
        locks.enter_context(run_lock(parent))
        assets=json.loads(subprocess.check_output([sys.executable,"-c",probe,str(original),str(parent)],
            cwd=old_checkout,timeout=90,text=True))
        old=read(original)
        if "evaluation_plan" in old:
            p=(original.parent/old["evaluation_plan"]["path"]).resolve(strict=True)
            require(sha(p)==old["evaluation_plan"]["sha256"],"evaluation plan bytes");assets["evaluation_plan"]=str(p)
        link=dict(run=str(parent),step=8,registration_sha256=sha(parent/"registration.json"),
            receipt_sha256=sha(parent/"receipt_000008.json"))
        original_sha=sha(original);specs={};authorities={}
        profile=stability_profile(stability,sequential=sequential) if stability else None
        if sequential:
            from scripts.x369_queue_transition import construct_sequential_spec
            prior=predecessor["operational"]["sequential_parent"];link=prior["link"]
            current_parent=Path(link["run"]).resolve(strict=True)
            require(not output.is_relative_to(current_parent) and not current_parent.is_relative_to(output),
                "fresh separate sequential output")
            locks.enter_context(run_lock(current_parent))
            ps=read(current_parent/"registration.json")["spec"]
            require(ps["queue_transition"]["original_spec"]==str(original) and
                ps["queue_transition"]["original_spec_sha256"]==original_sha and
                ps["spv_forward"]["core_root"]==str(core),"same original spec and core")
            s=construct_sequential_spec(ps,src["head"],current_parent,link,profile)
            authorities["uninterrupted"]=validate_transition(s,src,ROOT,persistent=True);specs["uninterrupted"]=s
        else:
            for label in (("uninterrupted",) if stability else ("uninterrupted","split")):
                s=construct_spec(old,src["head"],assets,parent,link,original,original_sha,core,label,persistent=predecessor is not None,stability=stability)
                authorities[label]=validate_transition(s,src,ROOT,persistent=predecessor is not None);specs[label]=s
        # Exact CPU literal source bank materialization; no HIP or Vulkan.
        from scripts.x369_p0_active import load_model,initialise
        from scripts.x369_queue_transition import MODEL
        from models.x369_bank_snapshot import InitialBanks
        from scripts.x369_startup import host_admission
        cp=Path(specs["uninterrupted"]["teacher"]["path"])
        initial_model=authorities["uninterrupted"].get("model_sha256",MODEL)
        host_admission(cp,extra_bytes=old["spv_forward"]["allocation_bytes"])
        model,_=initialise(load_model(cp,mmap=True),specs["uninterrupted"])
        model.eval()
        snapshot=InitialBanks(model,initial_model)
        # Three retained payloads; charge actual checkpoint size plus a
        # conservative extra checkpoint and 4 GiB free reserve.
        need=4*cp.stat().st_size+4*2**30
        require(shutil.disk_usage(output.parent).free>=need,"diagnostic payload reserve")
        output.mkdir(mode=0o700,exist_ok=False)
        for label,s in specs.items():publish(output/(label+".json"),s)
        publish(output/"initial-bank-snapshot.json",snapshot.manifest)
        plan=dict(schema="x369.step8-queue-diagnostic-plan.v1",source_head=src["head"],
            original_spec_sha256=original_sha,original_checkpoint_sha256=CHECKPOINT,
            initial_bank_snapshot_sha256=sha(output/"initial-bank-snapshot.json"),
            specs={label:sha(output/(label+".json")) for label in specs},authorities=authorities,
            steps=[profile["start"],profile["end"]] if profile else [8,12,16],gpu_children_started=0,release_admitted=False)
        if sequential:plan.update(input_checkpoint_sha256=sha(cp),initial_model_sha256=initial_model)
        if predecessor is not None:
            plan.update(schema=profile["plan"] if profile else "x369.step8-persistent-plan.v1",predecessor=predecessor)
        publish(output/"plan.json",plan)
    print(json.dumps(dict(status="prepared_cpu_only",output=str(output),plan_sha256=sha(output/"plan.json"),
        gpu_children_started=0,release_admitted=False)))

def final_payload(root,label):
    import torch
    from scripts.x369_geometric_p0 import chain
    from scripts.x369_corpus_admission import trace_equal
    p=root/label;reg=read(p/"registration.json");end,r=chain(p,reg)
    require(end==16 and reg["spec"]==read(root/(label+".json")),"actual terminal diagnostic chain")
    cp=p/"step_000016.pt";payload=torch.load(cp,map_location="cpu",weights_only=True)
    require(payload["step"]==16 and payload["registration_sha256"]==sha(p/"registration.json")
            and trace_equal(payload["trace"],r["trace"]),"actual terminal payload")
    return reg,payload,sha(cp)

def rate(payload):
    rows=payload["trace"][8:16]
    require(len(rows)==8 and [q["step"] for q in rows]==list(range(9,17)) and
            all(q["baseline_route_guard"] is True and q["backward_calls"]==0 and q["native_model_calls"]>0
                and q["seconds"]>0 for q in rows),"actual registered native update trace")
    require(any(q["accepted"] and q["parameter_delta_norm"]>0 for q in rows),"actual accepted learning")
    return sum(q["target_tokens"] for q in rows)/sum(q["seconds"] for q in rows)

def run(a):
    from scripts.x369_source_acceptance import source_identity
    from scripts.x369_p0_learner import run_lock
    from scripts.x369_gfx803_observer import passive_observation
    from scripts import x369_device_lease as lease
    from scripts.x369_resume_parity import match_payloads,match_learning_decisions
    from scripts.x369_corpus_admission import trace_equal
    root=a.output.resolve(strict=True);plan=read(root/"plan.json")
    require(a.fenced_forward_only and a.accept_residual_gpu_risk and plan["schema"]=="x369.step8-queue-diagnostic-plan.v1"
            and not os.environ.get("RADV_QUEUE_DISABLE"),"explicit changed-topology risk and single queue variable")
    src=source_identity(ROOT,plan["source_head"]);gfx=a.gfx803_root.resolve(strict=True)
    local=a.local_output.resolve(strict=True)
    require(local.is_dir() and not local.is_relative_to(root),"separate local observer directory")
    # No changes to host admission or lease semantics.
    l=lease.local_lease()
    require(l.device=="0000:01:00.0" and not failed_boot(l.boot_id),"distinct admitted operational boot")
    with l.lock():
        state=l.read()
        require(state is not None and state["status"]=="complete" and state.get("cold_boot_receipt")
                and state["boot_id"]==l.boot_id,"existing independent new-boot admission")
        l._verify_boot_receipt(state)
        initial_lease_state_sha256=sha(l.state)
        from scripts.x369_runtime_phase_worker import checked_predecessor
        prior=a.prior_isolation.resolve(strict=True);prior_plan=read(prior/"plan.json");prior_result=read(prior/"result.json")
        require(prior_plan["source_head"]=="b3e5d0fcb06fcc8a38b610007c9f7cf4674e7785" and prior_result["source_head"]==prior_plan["source_head"]
                and prior_result["schema"]=="x369.step8-runtime-phase-isolation-result.v1"
                and prior_result["passed"] is True and prior_result["vulkan_submissions"]==0
                and prior_result["plan_sha256"]==sha(prior/"plan.json")
                and prior_plan["initial_bank_snapshot_sha256"]==plan["initial_bank_snapshot_sha256"],"actual prior serial isolation authority")
        for phase in ("hip_before","vulkan_record","hip_after"):
            checked_predecessor(prior,prior_plan,phase,l.boot_id)
            require(prior_result["phase_receipts"][phase]==sha(prior/(phase+".json")),"prior phase receipt digest")
        require(read(prior/"hip_after.exit.json")["lease_state_sha256"]==initial_lease_state_sha256,
                "same admitted boot and no intervening GPU workload")
    with run_lock(root):
        require(not (root/"run-start.json").exists() and not (root/"result.json").exists()
                and not any((root/k).exists() for k in ("uninterrupted","split")),
                "one shot only; preserve interrupted diagnostic, no retry")
        for label in ("uninterrupted","split"):
            p=root/(label+".json");require(sha(p)==plan["specs"][label],"prepared spec digest")
            require(validate_transition(read(p),src,ROOT)==plan["authorities"][label],"prepared authority")
        require(sha(root/"initial-bank-snapshot.json")==plan["initial_bank_snapshot_sha256"],"prepared CPU snapshot manifest")
        # The pinned collector and watcher are independent of GPU children.
        session=local/("step8-"+sha(root/"plan.json")[:16]);session.mkdir(mode=0o700,exist_ok=False)
        watcher=session/"watcher.py"
        raw=git(gfx,"show",GFX+":scripts/gfx803_bounded_devcoredump.py")
        with watcher.open("xb") as f:f.write(raw)
        os.environ.update(X369_STAGE_TRACE="1",X369_RADV_SHA256=RADV,
            X369_DISPATCH_PLAN_DIR=str(session),X369_TRANSITION_PLAN_SHA=sha(root/"plan.json"),
            DASHI_VULKAN_SETUP_TRACE="1")
        publish(root/"run-start.json",dict(plan_sha256=sha(root/"plan.json"),boot_id=l.boot_id,
            local_capture=str(session),fenced_forward_only=True,phase_isolation=True,prior_isolation_sha256=sha(prior/"result.json"),
            initial_lease_state_sha256=initial_lease_state_sha256,physical_recovery_certified=False,release_admitted=False))
        obs=SimpleNamespace(output=session,gfx803_observer_root=gfx,gfx803_observer_head=OBSERVER,gfx803_observer_seconds=900)
        with (session/"watcher.log").open("xb") as log:
            w=subprocess.Popen([sys.executable,str(watcher),"--bdf",l.device,"--output",str(session),
                "--seconds","900"],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                deadline=time.monotonic()+5
                ready=[]
                while time.monotonic()<deadline:
                    ready=list(session.glob("devcoredump-*/ready.json"))
                    if len(ready)==1:break
                    require(w.poll() is None,"devcoredump watcher exited")
                    time.sleep(.1)
                require(len(ready)==1 and read(ready[0])["boot_id"]==l.boot_id and w.poll() is None,
                        "independent devcoredump watcher ready")
                old=read(Path(read(root/"uninterrupted.json")["continuation"]["run"])/"registration.json")
                with passive_observation(obs,sha(root/"plan.json")):
                    lease.GATE_OBSERVER=obs._gfx803_observer
                    try:
                        from scripts.x369_runtime_phase_worker import PHASES,identity,checked_predecessor
                        for phase in PHASES:
                            require(w.poll() is None,"dump watcher ended; refuse next phase")
                            lease.check_available()
                            cmd=[sys.executable,"-m","scripts.x369_runtime_phase_worker",
                                 "--output",str(root),"--phase",phase]
                            lease.supervised_run(cmd,cwd=ROOT,timeout=90)
                            lease.check_available()
                            with l.lock():
                                state=l.read()
                                rp=root/(phase+".json");receipt=read(rp)
                                require(state["status"]=="complete" and state["boot_id"]==l.boot_id
                                    and state["pid"]==receipt["pid"] and state["source_head"]==src["head"]
                                    and state["exit_returncode"]==0 and state["physical_retirement_certified"] is False
                                    and state["kernel_observation"]["complete"] is True and not state["kernel_observation"]["fault_lines"]
                                    and receipt["identity"]==identity(root,plan,phase,l.boot_id)
                                    and receipt["passed"] is True and receipt["checkpoint_written"] is False,
                                    "supervisor-observed phase return")
                                # Preserve the actual state, not only a claimed hash.
                                publish(root/(phase+".lease.json"),state)
                                publish(root/(phase+".exit.json"),dict(identity=receipt["identity"],
                                    receipt_sha256=sha(rp),pid=state["pid"],status=state["status"],
                                    returncode=state["exit_returncode"],lease_state_sha256=sha(l.state),
                                    lease_copy_sha256=sha(root/(phase+".lease.json")),
                                    physical_retirement_certified=False))
                            require(w.poll() is None,"dump watcher ended after phase")
                        pre=checked_predecessor(root,plan,"hip_before",l.boot_id)
                        recorded=checked_predecessor(root,plan,"vulkan_forward",l.boot_id)
                        post=checked_predecessor(root,plan,"hip_after",l.boot_id)
                        require(len({r["pid"] for r in (pre,recorded,post)})==3
                            and pre["seal"]==recorded["seal"]==post["seal"]
                            and pre["basis_hex"]==post["basis_hex"] and pre["runtime"]==post["runtime"]
                            and pre["radv_mapped"] is False and post["radv_mapped"] is False
                            and recorded["hip_initialized"] is False and recorded["closed"] is True
                            and recorded["vulkan_submissions"]>0 and recorded["vulkan_dispatches"]>0
                            and recorded["fences_retired"] is True and pre["inputs"]==recorded["inputs"]==post["inputs"]
                            and recorded["device"]["queue_policy"]=="graphics_compute_required"
                            and recorded["device"]["queue_flags"]&3==3,"three isolated phase returns")
                        plans=list(session.glob("plan-*.json"))
                        require(len(plans)==1 and sha(plans[0])==recorded["dispatch_plan_sha256"]
                            and read(plans[0])["initial_bank_seal"]==recorded["seal"],"durable isolated dispatch plan")
                        result=dict(schema="x369.step8-isolated-fenced-forward-result.v1",passed=recorded["numerical"]["passed"],
                            fenced_forward_only=True,source_head=src["head"],core_head=CORE,
                            plan_sha256=sha(root/"plan.json"),phase_receipts={p:sha(root/(p+".json")) for p in PHASES},
                            numerical=recorded["numerical"],vulkan_submissions=recorded["vulkan_submissions"],
                            vulkan_dispatches=recorded["vulkan_dispatches"],gpu_children_started=3,
                            local_capture=str(session),observer_session=obs._gfx803_observer.id,
                            physical_recovery_certified=False,release_admitted=False,
                            production_checkpoint_promoted=False)
                    finally:lease.GATE_OBSERVER=None
                require(w.poll() is None,"dump watcher ended before acceptance")
            finally:
                # This is a passive watcher, not a GPU child. Do not kill
                # it during a fault capture; let its bounded session finish.
                if sys.exc_info()[0] is None and w.poll() is None:
                    w.terminate();w.wait(timeout=5)
        publish(root/"result.json",result)
        print(json.dumps(result,allow_nan=False))
        if not result["passed"]:raise SystemExit(1)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="action",required=True)
    q=sub.add_parser("prepare")
    for k in ("spec","old-checkout","parent-run","core-root","output"):q.add_argument("--"+k,type=Path,required=True)
    q=sub.add_parser("run")
    for k in ("output","gfx803-root","local-output"):q.add_argument("--"+k,type=Path,required=True)
    q.add_argument("--accept-residual-gpu-risk",action="store_true")
    q.add_argument("--prior-isolation",type=Path,required=True)
    q.add_argument("--fenced-forward-only",action="store_true",required=True,help="one original step9 forward and head credit; no proposals or learning")
    a=p.parse_args();(prepare if a.action=="prepare" else run)(a)

if __name__=="__main__":main()
