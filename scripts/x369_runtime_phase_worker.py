"""Three serial runtime lifetimes; one fenced forward, no learning.
Each phase runs under the existing independent lease supervisor.
"""
import argparse,json,os,sys
from pathlib import Path
from scripts.x369_queue_transition import CORE,MODEL,RADV,require,sha,read,validate_transition,failed_boot
from scripts.x369_device_lease import device_session,write_atomic
ROOT=Path(__file__).resolve().parents[1]
PHASES=("hip_before","vulkan_forward","hip_after")

def identity(root,plan,phase,boot_id):
    return dict(schema="x369.runtime-phase.v1",phase=phase,plan_sha256=sha(root/"plan.json"),
                source_head=plan["source_head"],core_head=CORE,boot_id=boot_id,model_sha256=MODEL)

def checked_predecessor(root,plan,phase,boot_id):
    receipt=root/(phase+".json");exit_path=root/(phase+".exit.json")
    r=read(receipt);e=read(exit_path)
    require(r["identity"]==identity(root,plan,phase,boot_id) and r["passed"] is True
            and e["identity"]==r["identity"] and e["receipt_sha256"]==sha(receipt)
            and e["pid"]==r["pid"] and e["status"]=="complete"
            and e["returncode"]==0 and e["physical_retirement_certified"] is False
            and e["lease_copy_sha256"]==sha(root/(phase+".lease.json")),
            "prior independently observed phase exit")
    state=read(root/(phase+".lease.json"))
    require(state["status"]=="complete" and state["pid"]==r["pid"] and state["boot_id"]==boot_id
            and state["source_head"]==plan["source_head"] and state["exit_returncode"]==0
            and state["kernel_observation"]["complete"] is True and not state["kernel_observation"]["fault_lines"]
            and state["physical_retirement_certified"] is False,"actual predecessor lease observation")
    return r

def require_current_predecessor(root,phase,lease,begin):
    expected=(begin["initial_lease_state_sha256"] if phase=="hip_before" else
              read(root/(PHASES[PHASES.index(phase)-1]+".exit.json"))["lease_state_sha256"])
    require(sha(lease.state)==expected,"intervening lease attempt or changed boot admission")

def no_radv():
    return "libvulkan_radeon.so" not in Path("/proc/self/maps").read_text()

def run(root,phase,lease):
    import torch
    from models.x369_bank_snapshot import InitialBanks
    from scripts.x369_source_acceptance import source_identity,model_digest
    from scripts.x369_p0_active import admission,load_model,initialise,validate_data
    from scripts.x369_startup import host_admission,model_bytes,upload_complete,buffer_digest
    from scripts.x369_stage_trace import span,mark
    from models.x369_fixed_recurrent_executor import set_mode
    from scripts.train_lila_dense_gpu_smoke import assert_gpu,deterministic_indices
    from scripts.x369_geometric_learning import task
    from scripts.x369_isolated_forward import input_identity,source_reference,save_reference,load_reference,compare_reference
    from models.x369_spv_model import ResidentAR,policy
    spec=root/"uninterrupted.json";plan=read(root/"plan.json");s=read(spec)
    ident=identity(root,plan,phase,lease.boot_id)
    begin=read(root/"run-start.json")
    require(not failed_boot(lease.boot_id) and lease.device=="0000:01:00.0"
            and begin["boot_id"]==lease.boot_id and begin["plan_sha256"]==ident["plan_sha256"]
            and begin.get("phase_isolation") is True and begin.get("fenced_forward_only") is True
            and os.environ.get("X369_TRANSITION_PLAN_SHA")==ident["plan_sha256"]
            and os.environ.get("X369_RADV_SHA256")==RADV and os.environ.get("X369_STAGE_TRACE")=="1"
            and os.environ.get("DASHI_VULKAN_SETUP_TRACE")=="1" and not os.environ.get("RADV_QUEUE_DISABLE")
            and not (root/"result.json").exists() and not (root/(phase+".json")).exists(),
            "one-shot isolated runtime phase")
    require(sha(spec)==plan["specs"]["uninterrupted"]
            and sha(root/"initial-bank-snapshot.json")==plan["initial_bank_snapshot_sha256"],
            "exact prepared phase inputs")
    src=source_identity(ROOT,plan["source_head"])
    require(validate_transition(s,src,ROOT)==plan["authorities"]["uninterrupted"],"original transition authority")
    previous=None
    if phase!="hip_before":
        previous=checked_predecessor(root,plan,"hip_before",lease.boot_id)
    if phase=="hip_after":
        recorded=checked_predecessor(root,plan,"vulkan_forward",lease.boot_id)
        require(recorded["seal"]==previous["seal"],"recorded source bank identity")
    require_current_predecessor(root,phase,lease,begin)
    require(not torch.cuda.is_initialized() and no_radv(),"fresh process, no initialized HIP or mapped RADV")
    assets=admission(s,root);p=policy(s)
    torch.use_deterministic_algorithms(True)
    host_admission(assets["teacher"],extra_bytes=p["allocation_bytes"])
    m,mode=initialise(load_model(assets["teacher"],assets.get("config"),mmap=True),s);m.eval()
    set_mode(m,s["recurrent_executor"])
    old=read(Path(s["continuation"]["run"])/"registration.json")
    require(mode==old["execution"] and [n for n,v in m.named_parameters() if v.requires_grad]==old["trainable"],
            "actual original execution and trainable owners")
    tr,_,_=validate_data(m,assets,s,prior_validation=old.get("data_validation"))
    snapshot=InitialBanks(m,MODEL);expected=read(root/"initial-bank-snapshot.json")
    require(snapshot.manifest==expected,"exact prepared CPU bank manifest")
    require(not torch.cuda.is_initialized() and no_radv(),"CPU preparation must not initialize either runtime")
    require_current_predecessor(root,phase,lease,begin)
    lease.arm(source_head=s["source_head"],spec_sha256=sha(spec),output=str(root),
              stage="runtime_phase."+phase)
    rows=deterministic_indices(len(tr),s["batch"],9,s["seed"])
    cpu_problem=task(torch.as_tensor(tr[rows].copy(),dtype=torch.long),"ar",old["prefix"],s["seed"]+9,old["rounds"])
    inputs=input_identity(cpu_problem,rows)
    witness=Path(begin["local_capture"])/"source-reference.npz"
    if previous is not None:require(inputs==previous["inputs"],"exact original step9 input rows")
    if phase=="vulkan_forward":
        basis=bytes.fromhex(previous["basis_hex"])
        snapshot.adopt_retired_hip_seal(m,previous["seal"],basis)
        reference=load_reference(witness,previous["reference"])
        with span("phase.vulkan.fenced_forward"):
            with ResidentAR(m,s["batch"],tr.shape[1]-1,p,initial_banks=snapshot,isolated_forward=True) as backend:
                require(not backend.s.setup_only and backend.plan_sha is not None,"explicit isolated forward boundary")
                native=backend.run(cpu_problem,full=True)
                credit,credit_receipt=backend.head_credit(cpu_problem)
                require(backend.s.submissions>0 and backend.s.dispatches>0
                        and backend.s.submission_state=="retired" and not backend.s.poisoned,
                        "all actual Vulkan work returned from fences")
                r=dict(seal=snapshot.receipt,device=backend.s.device_info,
                       dispatch_plan_sha256=backend.plan_sha,programs=len(backend.s.programs),
                       allocated_bytes=backend.s.allocated,initial_bind_bytes=backend.snapshot_bind_bytes,
                       vulkan_submissions=backend.s.submissions,vulkan_dispatches=backend.s.dispatches,
                       initial_upload=backend.isolated_bind_receipt,initial_dummy_upload=backend.isolated_init_receipt,
                       forward_receipt=native["receipt"],full_receipt=native["full_receipt"],head_credit_receipt=credit_receipt,
                       fences_retired=True)
                obs=tuple(backend.observations)
            require(backend.s.closed and not backend.s.poisoned,"Vulkan native close")
        r["numerical"]=compare_reference(reference,native,credit,obs)
        require(not torch.cuda.is_initialized() and model_digest(m)==MODEL
                and buffer_digest(m)==expected["buffer_sha256"],"CPU source unchanged; HIP uninitialized")
        r.update(hip_initialized=False,closed=True)
    else:
        # No Vulkan import or device operation in either HIP lifetime.
        gpu=assert_gpu();gpu["torch"]=str(gpu["torch"])
        gpu["startup_runtime"]=dict(kernel=os.uname().release,device_pci=lease.device,
            torch_git_version=str(torch.version.git_version),
            fill_policy_before=bool(torch.utils.deterministic.fill_uninitialized_memory),
            env={k:os.environ.get(k) for k in ("HSA_OVERRIDE_GFX_VERSION","ROC_ENABLE_PRE_VEGA",
                "HIP_VISIBLE_DEVICES","ROCR_VISIBLE_DEVICES","CUDA_VISIBLE_DEVICES","HIP_LAUNCH_BLOCKING",
                "HSA_ENABLE_SDMA","HSA_ENABLE_INTERRUPT")})
        gpu["deterministic_algorithms"]=torch.are_deterministic_algorithms_enabled()
        require(gpu==old["runtime"] and str(gpu["architecture"]).startswith("gfx803"),"original HIP runtime identity")
        need=model_bytes(m)+p["allocation_bytes"]
        dev=Path("/sys/bus/pci/devices")/lease.device
        total=int((dev/"mem_info_vram_total").read_text());used=int((dev/"mem_info_vram_used").read_text())
        require(need<=min(p["combined_budget_bytes"],gpu["memory_bytes"],total-used),"original resource envelope")
        with span("phase.hip.upload",phase=phase):
            upload_complete(m,"cuda:0",before=lambda:lease.stage("hip.model_upload.begin"),
                            after=lambda:lease.stage("hip.model_upload.end"))
        with span("phase.hip.seal",phase=phase):
            seal=snapshot.seal_native(m,expected)
        require(no_radv(),"HIP phase unexpectedly mapped RADV")
        r=dict(seal=seal,basis_hex=snapshot.export_native_basis().hex(),runtime=gpu,
               radv_mapped=False)
        if phase=="hip_before":
            pr=tuple(t.to("cuda:0") if isinstance(t,torch.Tensor) else t for t in cpu_problem)
            with span("phase.hip.original_reference"):
                ref=source_reference(m,pr)
            require(model_digest(m)==MODEL and buffer_digest(m)==expected["buffer_sha256"],"source reference unchanged")
            require(no_radv(),"HIP reference must not map RADV")
            r["reference"]=save_reference(witness,ref)
        if previous is not None:
            require(seal==previous["seal"] and r["basis_hex"]==previous["basis_hex"]
                    and gpu==previous["runtime"],"fresh HIP phase exact parity")
    require(source_identity(ROOT,s["source_head"])==src and admission(s,root)==assets,"source or assets changed")
    write_atomic(root/(phase+".json"),dict(identity=ident,pid=os.getpid(),passed=True,
        checkpoint_written=False,release_admitted=False,inputs=inputs,**r))
    mark("phase.return","observed",phase=phase)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--phase",choices=PHASES,required=True)
    a=p.parse_args()
    with device_session() as lease:run(a.output.resolve(strict=True),a.phase,lease)
if __name__=="__main__":main()
