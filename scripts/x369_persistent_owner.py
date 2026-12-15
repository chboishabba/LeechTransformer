"""Private inherited-FD persistent HIP/Vulkan owners. No network listener.

The lease-owning HIP group leader uses the original geometric runner.
The fresh exec child uses the sealed CPU structural mirror and only RADV.
The external bounded group supervisor, not this IPC, owns the deadline.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from multiprocessing.connection import Connection
from scripts.x369_queue_transition import require,read,sha,RADV,CORE,CHECKPOINT,MODEL,STABILITY_BY_PLAN
from scripts.x369_persistent_transition import phase_scope,phase_end,phase_order,STABILITY_SCHEMAS,STABILITY16_SCHEMA,STABILITY5M_SCHEMA,validate_live_predecessor,execution_boot
from scripts.x369_group_supervision import group_identity
from scripts.x369_device_lease import local_lease,write_atomic

ROOT=Path(__file__).resolve().parents[1]

def group_guard():
    fd=int(os.environ["X369_GROUP_SUPERVISOR_FD"])
    ident=group_identity(os.getsid(0),fd)
    st=os.fstat(fd);expected=(local_lease().root/"supervisor.lock").stat()
    require((st.st_dev,st.st_ino)==(expected.st_dev,expected.st_ino),"actual inherited supervisor lock FD")
    return fd,ident

def scope(root,phase):
    from scripts.x369_source_acceptance import source_identity
    from scripts.x369_queue_transition import validate_transition
    plan=read(root/"plan.json");spec,out,case,start=phase_scope(root,phase)
    label=spec.stem;s=read(spec)
    expected_schema={"x369.step8-persistent-plan.v1":"x369.step8-queue-transition.v1",
        **{k:v["transition"] for k,v in STABILITY_BY_PLAN.items()}}
    require(plan["schema"] in expected_schema and phase in phase_order(plan)
            and s["queue_transition"]["schema"]==expected_schema[plan["schema"]]
            and plan["source_head"]==s["source_head"] and sha(spec)==plan["specs"][label]
            and sha(root/"initial-bank-snapshot.json")==plan["initial_bank_snapshot_sha256"]
            and os.environ.get("X369_TRANSITION_PLAN_SHA")==sha(root/"plan.json")
            and os.environ.get("X369_RADV_SHA256")==RADV and not os.environ.get("RADV_QUEUE_DISABLE")
            and read(root/"run-start.json")["plan_sha256"]==sha(root/"plan.json")
            and not (root/"result.json").exists(),"exact one-shot persistent group inputs")
    readiness=read(root/"persistent-readiness.json")
    require(os.environ.get("X369_ADMITTED_SPIRV_MANIFEST")==str(root/"persistent-shader-admission.json")
            and os.environ.get("X369_ADMITTED_SPIRV_SHA256")==readiness["shader_sha256"]==sha(root/"persistent-shader-admission.json"),
            "exact admitted SPIR-V manifest in owner")
    src=source_identity(ROOT,s["source_head"])
    authority=validate_transition(s,src,ROOT,persistent=True)
    require(authority==plan["authorities"][label],"actual sealed continuation authority")
    return plan,spec,out,case,start,s,src,authority

def session_id(root,phase,attempt,model_sha):
    return hashlib.sha256(json.dumps([sha(root/"plan.json"),phase,attempt,model_sha],
        separators=(",",":")).encode()).hexdigest()

def checkpoint_identity(root,phase,s,out,start):
    plan=read(root/"plan.json")
    profile=STABILITY_BY_PLAN.get(plan.get("schema"))
    if profile is not None and profile["sequential"]:
        authority=plan["authorities"]["uninterrupted"];link=s["continuation"]
        parent=Path(link["run"]);cp=Path(s["teacher"]["path"]).resolve(strict=True)
        rp=parent/f"receipt_{start:06d}.json";q=read(rp)
        require(start==profile["start"]==link["step"] and cp==parent/f"step_{start:06d}.pt" and
            sha(parent/"registration.json")==link["registration_sha256"]==authority["registration_sha256"] and
            sha(rp)==link["receipt_sha256"]==authority["receipt_sha256"] and
            sha(cp)==s["teacher"]["sha256"]==q["checkpoint_sha256"]==authority["checkpoint_sha256"]==plan["input_checkpoint_sha256"] and
            q["model_sha256"]==authority["model_sha256"]==plan["initial_model_sha256"],"actual observed sequential checkpoint")
        return cp,q["checkpoint_sha256"],q["model_sha256"]
    if start==8:
        cp=Path(s["teacher"]["path"]).resolve(strict=True)
        require(sha(cp)==CHECKPOINT,"actual original checkpoint")
        return cp,CHECKPOINT,MODEL
    reg=read(out/"registration.json");rp=out/"receipt_000012.json"
    cp=out/"step_000012.pt";q=read(rp)
    observed=read(root/"split12.observed.json")
    require(reg["spec"]==s and q["step"]==12 and q["start_step"]==8
            and q["registration_sha256"]==sha(out/"registration.json")
            and q["checkpoint_sha256"]==sha(cp)
            and observed["artifact_sha256"]==sha(rp) and observed["checkpoint_sha256"]==sha(cp),
            "actual independently observed split checkpoint")
    return cp,q["checkpoint_sha256"],q["model_sha256"]

class PersistentFactory:
    def __init__(self,root,phase,lease):
        self.root=root;self.phase=phase;self.lease=lease
        self.plan,self.spec,self.out,self.case,self.start,self.s,self.src,self.authority=scope(root,phase)
        self.fd,self.group=group_guard()
        require(self.group["pid"]==self.group["pgid"]==self.group["sid"],"HIP lease-owning group leader")
        self.prior=validate_live_predecessor(lease,root,self.plan,phase)
        self.cp,self.cp_sha,self.model_sha=checkpoint_identity(root,phase,self.s,self.out,self.start)
        self.snapshot=None;self.proxy=None;self.child=None;self.closed=False;self.native_receipt=None;self.refusal=None

    def validate_child(self,s,spec,a,lease,authority):
        require(s==self.s and spec==self.spec and a.output.resolve()==self.out and lease is self.lease
                and authority==self.authority and a.method=="adaptive_unified" and a.objective=="ar"
                and a.resident_chunks==1 and ((self.case is None and a.action=="train") or
                    (self.case is not None and a.action=="preflight" and a.preflight_case==self.case)),
                "dedicated persistent runner scope")
        validate_live_predecessor(lease,self.root,self.plan,self.phase)

    def capture(self,model,step,checkpoint):
        from models.x369_bank_snapshot import InitialBanks
        from scripts.x369_runtime_phase_worker import no_radv
        require(step==self.start and Path(checkpoint).resolve()==self.cp and sha(self.cp)==self.cp_sha
                and no_radv(),"exact CPU model before final source upload")
        self.snapshot=InitialBanks(model,self.model_sha)
        if step==self.s["continuation"]["step"]:
            require(self.snapshot.manifest==read(self.root/"initial-bank-snapshot.json"),"exact initial bank manifest")

    def open(self,model,B,T,policy):
        import torch
        from scripts.x369_runtime_phase_worker import no_radv
        from scripts.x369_isolated_learning import RemoteResident
        require(self.proxy is None and self.snapshot is not None and self.lease.armed and no_radv(),
                "one isolated owner per group")
        seal=self.snapshot.seal_native(model,self.snapshot.manifest)
        reserved=int(torch.cuda.memory_reserved(model.head.weight.device))
        dev=Path("/sys/bus/pci/devices")/self.lease.device
        free=int((dev/"mem_info_vram_total").read_text())-int((dev/"mem_info_vram_used").read_text())
        require(reserved>0 and reserved+policy["allocation_bytes"]<=policy["combined_budget_bytes"]
                and policy["allocation_bytes"]<=free,"actual live HIP reserve and physical headroom plus Vulkan cap")
        attempt=self.lease.row["attempt_id"]
        ident=session_id(self.root,self.phase,attempt,self.model_sha)
        a,b=socket.socketpair()
        try:
            self.child=subprocess.Popen([sys.executable,"-m","scripts.x369_persistent_owner","--root",str(self.root),
                "--phase",self.phase,"--native-fd",str(b.fileno())],cwd=ROOT,pass_fds=(self.fd,b.fileno()))
            conn=Connection(a.detach())
        finally:
            a.close();b.close()
        try:
            conn.send(dict(session=ident,attempt_id=attempt,leader=self.group["pid"],manifest=self.snapshot.manifest,
                seal=seal,basis=self.snapshot.export_native_basis(),checkpoint_sha256=self.cp_sha,
                hip_reserved=reserved,B=B,T=T))
            require(conn.poll(90),"bounded initial native owner join")
            ready=conn.recv()
            require(ready["session"]==ident and ready["pid"]==self.child.pid and ready["pgid"]==self.group["pgid"]
                    and ready["seal"]==seal and ready["hip_initialized"] is False,"actual isolated native owner ready")
            self.proxy=RemoteResident(model,conn,ident,seal,self.start+1,preflight=self.case is not None,
                source_snapshot=self.snapshot)
        except BaseException:
            conn.close();raise
        self.session=ident
        # Native child already reconstructed and verified the complete seal.
        # Do not retain a second host-side packed bank snapshot in HIP.
        self.snapshot=None
        return JoinedResident(self)

    def close(self):
        import torch
        from scripts.x369_runtime_phase_worker import no_radv
        require(self.proxy is not None and not self.closed,"one settled native close")
        settled=self.proxy.shutdown()
        require(self.child.wait(timeout=90)==0,"native owner joined")
        r=read(self.root/(self.phase+".native.json"))
        require(r["session"]==self.session and r["pid"]==self.child.pid and r["pgid"]==self.group["pgid"]
                and r["settled"]==settled and r["closed"] is True and r["hip_initialized"] is False
                and r["fences_retired"] is True and no_radv(),"actual native fence and close evidence")
        torch.cuda.synchronize()
        self.native_receipt=r;self.closed=True

    def performance_refusal(self,model,rows,end,floor):
        import math,torch
        from scripts.x369_source_acceptance import model_digest
        require(self.case is None and self.closed and self.native_receipt is not None and self.refusal is None
                and self.native_receipt["model_sha256"]==model_digest(model)
                and self.native_receipt["settled"]["step"]==end and sha(self.cp)==self.cp_sha,
                "actual settled native and HIP model; unchanged input checkpoint")
        require(not (self.out/f"step_{end:06d}.pt").exists() and not (self.out/f"receipt_{end:06d}.json").exists()
                and floor==self.s["min_training_tok_s"] and floor>=900
                and [v["step"] for v in rows]==list(range(self.start+1,end+1))
                and all(v["baseline_route_guard"] is True and v["registered_source_objective_acceptance"] is True
                        and v["backward_calls"]==0 and v["native_model_calls"]>0
                        and type(v["target_tokens"]) is int and v["target_tokens"]>0
                        and math.isfinite(v["seconds"]) and v["seconds"]>0 for v in rows),"original failed rate only")
        torch.cuda.synchronize()
        total=sum(v["target_tokens"] for v in rows);seconds=sum(v["seconds"] for v in rows)
        require(total/seconds<floor,"actual rate refusal")
        path=self.root/(self.phase+".performance-refusal.json")
        from scripts.x369_corpus_admission import canonical_trace
        row=dict(schema="x369.persistent-performance-refusal.v1",phase=self.phase,
            start=self.start,end=end,target_tokens=total,seconds=seconds,target_tok_s=total/seconds,
            floor=floor,trace=canonical_trace(rows),plan_sha256=sha(self.root/"plan.json"),
            native_sha256=sha(self.root/(self.phase+".native.json")),input_checkpoint_sha256=self.cp_sha,
            pid=os.getpid(),native_pid=self.child.pid,session=self.session,
            checkpoint_written=False,passed=False,hip_synchronized=True,release_admitted=False)
        write_atomic(path,row);self.refusal=(path,row)
        self.lease.record_performance_refusal(row,sha(path))

class JoinedResident:
    """Delegate the actual existing learner API; only this owns process join."""
    def __init__(self,factory):self.factory=factory
    def __getattr__(self,name):return getattr(self.factory.proxy,name)
    def __enter__(self):return self
    def __exit__(self,kind,value,tb):
        if kind is None:self.close()
        else:self.factory.proxy.connection.close()
    def close(self):self.factory.close()

def native_worker(root,phase,fd):
    from models.x369_bank_snapshot import InitialBanks
    from models.x369_fixed_recurrent_executor import set_mode
    from models.x369_spv_model import ResidentAR,policy
    from scripts.x369_p0_active import admission,load_model,initialise
    from scripts.x369_source_acceptance import model_digest,source_identity
    from scripts.x369_startup import host_admission
    from scripts.x369_runtime_phase_worker import no_radv
    from scripts.x369_isolated_learning import NativeOwner
    import torch
    _,group=group_guard()
    require(group["pid"]!=group["pgid"] and not torch.cuda.is_initialized() and no_radv(),"fresh exec native owner")
    plan,spec,out,case,start,s,src,authority=scope(root,phase)
    lease=local_lease();cp,cp_sha,model_sha=checkpoint_identity(root,phase,s,out,start)
    with Connection(fd) as conn:
        require(conn.poll(90),"bounded source seal receive")
        hello=conn.recv();state=lease.read()
        require(lease.boot_id==execution_boot(plan) and state["status"]=="active" and state["pid"]==group["pgid"]==hello["leader"]
                and state["attempt_id"]==hello["attempt_id"] and state["source_head"]==src["head"]
                and state["spec_sha256"]==sha(spec) and state["output"]==str(out)
                and hello["session"]==session_id(root,phase,state["attempt_id"],model_sha)
                and hello["checkpoint_sha256"]==cp_sha,"actual supervised HIP owner and source revision")
        assets=admission(s,root);p=policy(s)
        host_admission(cp,extra_bytes=p["allocation_bytes"])
        torch.use_deterministic_algorithms(True)
        m,mode=initialise(load_model(cp,mmap=True),s);m.eval();set_mode(m,s["recurrent_executor"])
        old=read(Path(s["continuation"]["run"])/"registration.json")
        require(mode==old["execution"] and [n for n,v in m.named_parameters() if v.requires_grad]==old["trainable"]
                and model_digest(m)==model_sha and sha(cp)==cp_sha,"actual CPU structural mirror")
        snap=InitialBanks(m,model_sha)
        require(snap.manifest==hello["manifest"] and hello["B"]==s["batch"]==64
                and hello["T"]==63,"exact live HIP bank ABI and original B64/T63")
        snap.adopt_live_hip_seal(m,hello["seal"],hello["basis"])
        require(not torch.cuda.is_initialized() and no_radv(),"no native runtime before sealed setup")
        with ResidentAR(m,hello["B"],hello["T"],p,initial_banks=snap,isolated_forward=True,
                peer_hip_reserved=hello["hip_reserved"]) as b:
            def save_failure(witness):
                # One failure-only artifact in the existing local capture;
                # not a checkpoint, not a release or retirement receipt.
                import shutil
                from scripts.x369_process_owner_learning import durable_publish
                local=Path(read(root/"run-start.json")["local_capture"]).resolve(strict=True)
                require(local.is_dir() and local.name=="persistent-"+sha(root/"plan.json")[:16]
                        and not local.is_relative_to(root) and not root.is_relative_to(local),
                        "exact separate diagnostic capture")
                path=local/(phase+".failed-baseline-host.pt")
                limit=256*1024*1024
                require(shutil.disk_usage(local).free>=limit+256*1024*1024,"failure witness disk reserve")
                witness.update(plan_sha256=sha(root/"plan.json"),source_head=src["head"],phase=phase,
                    boot_id=lease.boot_id,native_pid=group["pid"],hip_pid=group["pgid"],
                    input_checkpoint_sha256=cp_sha)
                def write(f):
                    torch.save(witness,f)
                    require(f.tell()<=limit,"bounded failure witness bytes")
                durable_publish(path,write)
                from scripts.x369_stage_trace import mark
                mark("isolated.baseline_witness","observed",absolute_step=witness["step"],
                     path=str(path),sha256=sha(path),bytes=path.stat().st_size)
            owner=NativeOwner(b,hello["session"],start+1,preflight=case is not None,
                evidence_sink=save_failure)
            conn.send(dict(session=hello["session"],pid=group["pid"],pgid=group["pgid"],
                seal=hello["seal"],hip_initialized=False))
            owner.serve(conn)
            require(owner.shutdown and not owner.active and b.s.submission_state=="retired" and not b.s.poisoned,
                    "explicit settled native shutdown")
            receipt=dict(session=hello["session"],pid=group["pid"],pgid=group["pgid"],
                settled=dict(step=owner.step,bank_hashes=owner.committed.copy()),
                fences_retired=True,model_sha256=model_digest(m),dispatch_plan_sha256=b.plan_sha,
                native=b.receipt())
            b.s.seal_pipeline_cache()
        require(b.s.closed and not b.s.poisoned and not torch.cuda.is_initialized()
                and source_identity(ROOT,s["source_head"])==src and admission(s,root)==assets
                and sha(cp)==cp_sha,"actual clean isolated native return")
        require(b.s.pipeline_cache_receipt is not None,"actual settled pipeline cache output")
        receipt.update(closed=True,hip_initialized=False,physical_retirement_certified=False,pipeline_cache=b.s.pipeline_cache_receipt)
        write_atomic(root/(phase+".native.json"),receipt)

def hip_worker(root,phase):
    from scripts.x369_geometric_p0 import main_run,parse_args
    from scripts.x369_device_lease import device_session
    from scripts.x369_p0_learner import run_lock
    with device_session() as lease:
        f=PersistentFactory(root,phase,lease)
        old=read(Path(f.s["continuation"]["run"])/"registration.json")
        cmd=["preflight" if f.case else "train","--spec",str(f.spec),"--output",str(f.out)]
        for k in ("geometry","objective","method","prefix","rounds","sigma","eval_rows"):
            cmd += ["--"+k.replace("_","-"),str(old[k])]
        if f.case:cmd+=["--preflight-case",f.case]
        a=parse_args(cmd)
        with run_lock(f.out):main_run(a,lease,persistent_owner=f)
        require(f.closed and f.native_receipt is not None,"actual joined resident owner")
        if f.refusal is not None:
            artifact,row=f.refusal
            write_atomic(root/(phase+".returned.json"),dict(schema="x369.persistent-group-returned.v1",
                phase=phase,pid=os.getpid(),native_pid=f.child.pid,session=f.session,boot_id=lease.boot_id,
                plan_sha256=sha(root/"plan.json"),artifact_sha256=sha(artifact),checkpoint_sha256=None,
                native_sha256=sha(root/(phase+".native.json")),passed=False,
                disposition="performance_refused",release_admitted=False))
            return
        if f.case:
            artifact=f.out/f"preflight_{f.start:06d}_{f.case}.json";cp_hash=None
            require(f.native_receipt["model_sha256"]==f.model_sha,"disposable preflight native mirror restored")
        else:
            end=phase_end(f.plan,phase)
            artifact=f.out/f"receipt_{end:06d}.json"
            q=read(artifact);cp_hash=sha(f.out/f"step_{end:06d}.pt")
            require(q["checkpoint_sha256"]==cp_hash and q["model_sha256"]==f.native_receipt["model_sha256"],
                    "actual native mirror and original checkpoint agree")
        write_atomic(root/(phase+".returned.json"),dict(schema="x369.persistent-group-returned.v1",
            phase=phase,pid=os.getpid(),native_pid=f.child.pid,session=f.session,boot_id=lease.boot_id,
            plan_sha256=sha(root/"plan.json"),artifact_sha256=sha(artifact),checkpoint_sha256=cp_hash,
            native_sha256=sha(root/(phase+".native.json")),passed=True,release_admitted=False))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--phase",required=True)
    p.add_argument("--native-fd",type=int)
    a=p.parse_args();root=a.root.resolve(strict=True)
    if a.native_fd is None:hip_worker(root,a.phase)
    else:native_worker(root,a.phase,a.native_fd)
if __name__=="__main__":main()
