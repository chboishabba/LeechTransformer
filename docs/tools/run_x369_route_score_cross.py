"""Single HIP-only source-score witness on unchanged prior PR9 complete lease.

Execute from evidence worktree; import original code from exact sealed PR9.
No editing execution source, no Vulkan initialization, no learning, no retry.
"""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from types import SimpleNamespace
from x369_offline_route_audit import audit,SOURCE,MODEL,PLAN,need,sha,read

SCRIPT=Path(__file__).resolve()
EXPECTED_BOOT="c1543976-2823-47b7-ba16-588a969aeeda"

def setup(a):
    source=a.source_root.resolve(strict=True)
    sys.path.insert(0,str(source))
    from scripts.x369_source_acceptance import source_identity
    src=source_identity(source,SOURCE)
    root=a.run.resolve(strict=True);plan=read(root/"plan.json")
    from scripts.x369_queue_transition import validate_transition
    spec=read(root/"uninterrupted.json")
    need(sha(root/"uninterrupted.json")==plan["specs"]["uninterrupted"]
        and sha(root/"initial-bank-snapshot.json")==plan["initial_bank_snapshot_sha256"]
        and validate_transition(spec,src,source)==plan["authorities"]["uninterrupted"],
        "unchanged sealed PR9 source and assets")
    prior=audit(root)
    need(prior["boot_id"]==EXPECTED_BOOT and prior["totals"]==dict(order_only=1,selection_changed=0,
        slot_id_changed=1,slot_sign_changed=0,aligned_sign_changed_on_same_set=0),"actual single order discrepancy")
    return source,root,plan,spec,prior

def check_lease(l,root):
    e=read(root/"hip_after.exit.json")
    need(l.boot_id==EXPECTED_BOOT and l.device=="0000:01:00.0"
        and sha(l.state)==e["lease_state_sha256"],"unchanged prior complete lease; no intervening GPU work")
    l._verify_boot_receipt(l.read())

def worker(a):
    source,root,plan,s,prior=setup(a)
    from scripts.x369_device_lease import device_session,write_atomic
    from scripts.x369_runtime_phase_worker import no_radv
    from scripts.x369_p0_active import admission,load_model,initialise,validate_data
    from scripts.x369_startup import host_admission,model_bytes,upload_complete,buffer_digest
    from scripts.x369_source_acceptance import source_identity,model_digest
    from models.x369_bank_snapshot import InitialBanks
    from models.x369_fixed_recurrent_executor import set_mode
    from scripts.train_lila_dense_gpu_smoke import assert_gpu,deterministic_indices
    from scripts.x369_geometric_learning import task
    from scripts.x369_isolated_forward import input_identity,load_reference
    from models.x369_spv_model import policy
    from x369_route_score_cross import capture
    import numpy as np
    import torch
    out=a.output.resolve(strict=True);start=read(out/"run-start.json")
    need(start["source_head"]==SOURCE and start["prior_plan_sha256"]==PLAN
        and start["prior_result_sha256"]==prior["result_sha256"] and start["boot_id"]==EXPECTED_BOOT
        and not (out/"score-receipt.json").exists() and not (out/"result.json").exists(),
        "one-shot score witness")
    old=read(Path(s["continuation"]["run"])/"registration.json")
    previous=read(root/"hip_before.json")
    with device_session() as l:
        check_lease(l,root)
        need(sha(l.state)==start["lease_state_sha256"] and not torch.cuda.is_initialized() and no_radv(),
            "fresh HIP process and exact predecessor")
        assets=admission(s,root);p=policy(s)
        torch.use_deterministic_algorithms(True)
        host_admission(assets["teacher"],extra_bytes=p["allocation_bytes"])
        m,mode=initialise(load_model(assets["teacher"],assets.get("config"),mmap=True),s);m.eval()
        set_mode(m,s["recurrent_executor"])
        need(s["recurrent_executor"]=="factored_bmm" and mode==old["execution"]
            and [n for n,v in m.named_parameters() if v.requires_grad]==old["trainable"],"original owners")
        tr,_,_=validate_data(m,assets,s,prior_validation=old.get("data_validation"))
        snapshot=InitialBanks(m,MODEL);expected=read(root/"initial-bank-snapshot.json")
        need(snapshot.manifest==expected and not torch.cuda.is_initialized() and no_radv(),"exact CPU snapshot")
        rows=deterministic_indices(len(tr),s["batch"],9,s["seed"])
        pr=task(torch.as_tensor(tr[rows].copy(),dtype=torch.long),"ar",old["prefix"],s["seed"]+9,old["rounds"])
        need(input_identity(pr,rows)==previous["inputs"] and rows[21]==2288,"actual step9 inputs")
        witness=Path(read(root/"run-start.json")["local_capture"])/"source-reference.npz"
        ref=load_reference(witness,previous["reference"])
        check_lease(l,root)
        l.arm(source_head=SOURCE,spec_sha256=sha(root/"uninterrupted.json"),output=str(out),stage="hip.score_cross")
        gpu=assert_gpu();gpu["torch"]=str(gpu["torch"])
        gpu["startup_runtime"]=dict(kernel=os.uname().release,device_pci=l.device,
            torch_git_version=str(torch.version.git_version),
            fill_policy_before=bool(torch.utils.deterministic.fill_uninitialized_memory),
            env={k:os.environ.get(k) for k in ("HSA_OVERRIDE_GFX_VERSION","ROC_ENABLE_PRE_VEGA","HIP_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES","CUDA_VISIBLE_DEVICES","HIP_LAUNCH_BLOCKING","HSA_ENABLE_SDMA","HSA_ENABLE_INTERRUPT")})
        gpu["deterministic_algorithms"]=torch.are_deterministic_algorithms_enabled()
        need(gpu==old["runtime"]==previous["runtime"],"exact original HIP runtime")
        dev=Path("/sys/bus/pci/devices")/l.device
        need(model_bytes(m)+p["allocation_bytes"]<=min(p["combined_budget_bytes"],gpu["memory_bytes"],
            int((dev/"mem_info_vram_total").read_text())-int((dev/"mem_info_vram_used").read_text())),"original resource envelope")
        upload_complete(m,"cuda:0",before=lambda:l.stage("hip.model_upload.begin"),after=lambda:l.stage("hip.model_upload.end"))
        seal=snapshot.seal_native(m,expected)
        need(seal==previous["seal"],"exact prior native bank seal")
        pr=tuple(t.to("cuda:0") if isinstance(t,torch.Tensor) else t for t in pr)
        l.stage("hip.score_cross.begin")
        observed,score=capture(m,pr)
        routes=[k for k in ref if k.startswith(("ids_","signs_","fixed_ids_","fixed_signs_"))]
        reproduction={k:bool(np.array_equal(ref[k],observed[k])) for k in routes}
        same=all(reproduction.values()) and all(v["same_full_batch"] for v in score["replayed"].values())
        need(no_radv() and model_digest(m)==MODEL and buffer_digest(m)==expected["buffer_sha256"]
            and source_identity(source,SOURCE)["head"]==SOURCE and admission(s,root)==assets,"unchanged HIP source; no RADV")
        torch.cuda.synchronize(pr[0].device)
        l.stage("hip.score_cross.end")
        write_atomic(out/"score-receipt.json",dict(schema="x369.route-score-cross.v1",pid=os.getpid(),
            source_head=SOURCE,prior_plan_sha256=PLAN,prior_result_sha256=prior["result_sha256"],
            reference_sha256=prior["reference_sha256"],boot_id=l.boot_id,
            exact_prior_route_reproduction=all(reproduction.values()),
            failed_route_arrays=[k for k,v in reproduction.items() if not v],
            passed=same,score=score,checkpoint_written=False,vulkan_submissions=0,release_admitted=False))

def parent(a):
    source,root,plan,s,prior=setup(a)
    from scripts import x369_device_lease as lease
    from scripts.x369_queue_transition import GFX,OBSERVER,git
    from scripts.x369_gfx803_observer import passive_observation
    from scripts.x369_device_lease import write_atomic
    l=lease.local_lease()
    with l.lock():
        check_lease(l,root);state_sha=sha(l.state)
    out=a.output.resolve()
    need(not out.is_relative_to(root) and not root.is_relative_to(out),"separate new evidence directory")
    out.mkdir(mode=0o700,parents=False,exist_ok=False)
    start=dict(source_head=SOURCE,prior_plan_sha256=PLAN,prior_result_sha256=prior["result_sha256"],
        boot_id=l.boot_id,lease_state_sha256=state_sha,release_admitted=False)
    write_atomic(out/"run-start.json",start)
    gfx=a.gfx803_root.resolve(strict=True)
    watcher=out/"watcher.py"
    watcher.write_bytes(git(gfx,"show",GFX+":scripts/gfx803_bounded_devcoredump.py"))
    obs=SimpleNamespace(output=out,gfx803_observer_root=gfx,gfx803_observer_head=OBSERVER,gfx803_observer_seconds=900)
    os.environ["X369_STAGE_TRACE"]="1"
    with (out/"watcher.log").open("xb") as log:
        w=subprocess.Popen([sys.executable,str(watcher),"--bdf",l.device,"--output",str(out),"--seconds","900"],
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            deadline=time.monotonic()+5
            while time.monotonic()<deadline:
                ready=list(out.glob("devcoredump-*/ready.json"))
                if len(ready)==1:break
                need(w.poll() is None,"watcher exited");time.sleep(.1)
            need(len(ready)==1 and read(ready[0])["boot_id"]==l.boot_id and w.poll() is None,"independent watcher ready")
            with passive_observation(obs,sha(out/"run-start.json")):
                lease.GATE_OBSERVER=obs._gfx803_observer
                try:
                    cmd=[sys.executable,str(SCRIPT),"--source-root",str(source),"--run",str(root),"--output",str(out),
                        "--gfx803-root",str(gfx),"--accept-hip-only-risk","--worker"]
                    lease.supervised_run(cmd,cwd=source,timeout=90)
                    with l.lock():
                        r=read(out/"score-receipt.json");state=l.read()
                        need(state["pid"]==r["pid"] and state["boot_id"]==EXPECTED_BOOT and state["source_head"]==SOURCE
                            and state["status"]=="complete" and state["exit_returncode"]==0
                            and state["kernel_observation"]["complete"] is True and not state["kernel_observation"]["fault_lines"]
                            and state["physical_retirement_certified"] is False,"observed score child return")
                        write_atomic(out/"lease-copy.json",state)
                        result=dict(schema="x369.route-score-cross-result.v1",passed=r["passed"],gpu_children_started=1,
                            vulkan_submissions=0,score_receipt_sha256=sha(out/"score-receipt.json"),
                            lease_state_sha256=sha(l.state),lease_copy_sha256=sha(out/"lease-copy.json"),
                            observer_session=obs._gfx803_observer.id,release_admitted=False)
                finally:lease.GATE_OBSERVER=None
            need(w.poll() is None,"watcher ended before result")
        finally:
            if sys.exc_info()[0] is None and w.poll() is None:w.terminate();w.wait(timeout=5)
    write_atomic(out/"result.json",result)
    print(json.dumps(result,allow_nan=False))
    if not result["passed"]:raise SystemExit(1)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source-root","run","output","gfx803-root"):p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--accept-hip-only-risk",action="store_true",required=True)
    p.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    a=p.parse_args();(worker if a.worker else parent)(a)
if __name__=="__main__":main()
