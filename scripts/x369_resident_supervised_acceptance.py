"""Bounded diagnostic resident X369 attachment to existing gfx803 lease.
Source-written; native/shader/device acceptance required separately.
No reset, recovery override, CPU fallback or independent device owner.
Original Leech-LILA: Anatolii Kornienko; DASHI extension.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import x369_device_lease as lease
from scripts.x369_gfx803_observer import passive_observation

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def preflight(a):
    core=a.core.resolve();d=a.preflight.resolve()
    if subprocess.check_output(["git","rev-parse","HEAD"],cwd=core,text=True,timeout=5).strip()!=a.core_head:
        raise ValueError("wrong native source checkout")
    if sha(d/"receipt.json")!=a.preflight_sha256:raise ValueError("preflight receipt identity")
    r=json.loads((d/"receipt.json").read_text())
    if (r.get("schema")!="x369.host-preflight.v1" or r.get("status")!="PASS_HOST_PREFLIGHT_ONLY"
        or r.get("gpu_executed") is not False or r.get("device_created") is not False):
        raise ValueError("host preflight not accepted")
    required={"rust-tests","rust-release","native-sign-zero-boundary","conditional-reference",
        "junction-reference","constituent-reference","bidi-credit-reference","reconciliation-reference",
        "persistent-credit-reference","native-corpus-functional","learned-dispatch-packet","host-packet-admission",
        "shader-build","shader-validation"}
    if not required<={s["name"] for s in r["steps"] if s["status"]=="PASS"}:
        raise ValueError("preflight acceptance incomplete")
    for name,expected in r["owners"].items():
        p=(core/name).resolve()
        if not p.is_relative_to(core) or sha(p)!=expected:raise ValueError("preflight source mismatch: "+name)
    for filename,key in [("dispatch.json","dispatch_sha256"),("oracle.json","oracle_sha256"),
                         ("x369_selected_ports.spv","spv_sha256"),("shader-receipt.json","shader_receipt_sha256")]:
        if sha(d/filename)!=r[key]:raise ValueError("preflight artifact mismatch: "+filename)
    return core,d,r

def child(a):
    # The existing supervisor passes its locked open file description.
    # Reject accidental direct child invocation without the inherited guard.
    import fcntl
    core,d,r=preflight(a)
    local=lease.local_lease()
    p=local.root/"supervisor.lock"
    if a.guard_fd is None or not os.path.samestat(os.fstat(a.guard_fd),p.stat()):
        raise ValueError("inherited existing supervisor guard required")
    fcntl.flock(a.guard_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sys.path.insert(0,str(core))
    from gpu_dashi_x369_packet import validate_packet
    from gpu_dashi_shader_build import build
    packet=json.loads((d/"dispatch.json").read_text())
    validate_packet(packet)
    code,s=build("x369_ternary_selected_ports","u32")
    if hashlib.sha256(code).hexdigest()!=r["spv_sha256"]:
        raise ValueError("runtime shader identity differs from host preflight")
    # No oracle values enter the production dispatch object or shader.
    from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
    from gpu_dashi_x369_resident import ResidentX369
    with lease.device_session() as owner:
        owner.arm(stage="resident_x369_device_create",packet_sha256=r["dispatch_sha256"],
                  shader_sha256=r["spv_sha256"],source_head=a.core_head)
        handles=create_vulkan_handles(VulkanDispatchConfig(device_index=a.device_index,
            memory_mode="device_local",expected_pci_bdf=owner.device))
        owner.stage("resident_x369_build")
        resident=ResidentX369(handles,packet,diagnostic=True,
            expected_shader_sha256=r["spv_sha256"])
        owner.stage("resident_x369_submit_retire")
        result=resident.run()
        owner.stage("resident_x369_close")
        # If close refuses, retain resources; never force a destroy/reset.
        resident.close()
        handles.close()
        owner.stage("resident_x369_independent_oracle")
        expected=json.loads((d/"oracle.json").read_text())
        y=[v.tolist() for v in result.pop("outputs")]
        h=[v.tolist() for v in result.pop("histories")]
        if y!=expected["outputs"] or h!=expected["histories"]:
            raise RuntimeError("resident selected output/history parity mismatch")
        lease.write_atomic(a.output/"diagnostic.json",dict(schema="x369.resident.diagnostic.v1",
            preflight_sha256=a.preflight_sha256,output_parity=True,history_parity=True,
            native_device_execution=True,physical_retirement_certified=False,
            matched_language_quality=False,**{k:v for k,v in result.items() if k!="physical_retirement_certified"}))

def parent(a):
    preflight(a)
    if a.guard_fd is not None:raise ValueError("guard is supervisor-owned")
    a.output.mkdir(parents=True,exist_ok=False)
    # Preserve existing headless and observer gates; no recovery override.
    os.environ["X369_REQUIRE_HEADLESS"]="1"
    obs=SimpleNamespace(output=a.output,gfx803_observer_root=a.gfx803_observer_root,
        gfx803_observer_head=a.gfx803_observer_head,gfx803_observer_seconds=180)
    with passive_observation(obs,a.preflight_sha256):
        lease.GATE_OBSERVER=obs._gfx803_observer
        try:
            with lease.begin_supervision() as token:
                cmd=[sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],
                     "--child","--guard-fd",str(token.guard.fileno())]
                p=token.spawn(cmd,cwd=ROOT)
                try:
                    rc=p.wait(timeout=90)
                    if rc:raise subprocess.CalledProcessError(rc,cmd)
                finally:
                    primary=sys.exc_info()[1]
                    _,errors=lease.cleanup_supervised(p,token,primary=primary)
                    lease.require_cleanup(errors,primary)
        finally:lease.GATE_OBSERVER=None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("core","preflight","output","gfx803-observer-root"):
        p.add_argument("--"+n,type=Path,required=True)
    for n in ("core-head","preflight-sha256","gfx803-observer-head"):
        p.add_argument("--"+n,required=True)
    p.add_argument("--device-index",type=int,default=0)
    p.add_argument("--child",action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--guard-fd",type=int,help=argparse.SUPPRESS)
    a=p.parse_args()
    for name in ("core","preflight","output","gfx803_observer_root"):
        setattr(a,name,getattr(a,name).resolve())
    if a.child:child(a)
    else:parent(a)
if __name__=="__main__":main()
