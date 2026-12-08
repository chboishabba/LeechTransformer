"""Read-only audit of the retained PID6415 RADV pipeline failure.
No device open, IOCTL, reset, recovery, lease mutation, or admission.
"""
import argparse,fcntl,hashlib,json,os,subprocess,sys
from pathlib import Path

LEASE_HEAD="be88b5dd18be7a3be36ec7520c31d1d52d12621d"
INCIDENT_BOOT="c788885e-448f-49f0-83bc-a2349c3a6581"
INCIDENT_SOURCE="8ab698030d30c6bef55c63131500c2c4a668d809"
RADV="0580ed99c59877b82218f842bbbc3625ee5e3b1230d0290176b016cc51bb445b"
def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def git(root,*args):
    return subprocess.check_output(["git","-C",str(root),*args],timeout=20)
def exact_checkout(root,head):
    root=Path(root).resolve(strict=True)
    need(git(root,"rev-parse","HEAD").decode().strip()==head and
        not git(root,"status","--porcelain","--untracked-files=no"),"exact clean tracked checkout "+head)
    return root
def classify(state,summary):
    need(state["status"]=="blocked" and state["boot_id"]==INCIDENT_BOOT
        and state["pid"]==6415 and state["exit_returncode"]==-11
        and state["source_head"]==INCIDENT_SOURCE
        and state["physical_retirement_certified"] is False,"actual retained incident")
    need(summary["pid"]==6415 and summary["boot_id"]==INCIDENT_BOOT
        and summary["dashiCORE_head"]==INCIDENT_SOURCE and summary["radv_sha256"]==RADV
        and "vkCreateComputePipelines" in summary["python_call_boundary"],"bound crash localization")
    return dict(failure_class="native_userspace_pipeline_crash",
        process_exit_observed=True,application_submit_count_proved=False,
        internal_driver_work_retirement_proved=False,vm_and_backing_retirement_proved=False,
        historical_generation_witness_available=False,same_boot_admitted=False,
        physical_retirement_certified=False,release_admitted=False)
def capture(root,summary):
    source=exact_checkout(root,LEASE_HEAD)
    sys.path.insert(0,str(source))
    from scripts.x369_device_lease import local_lease,kernel_full_boot,kernel_since
    l=local_lease()
    # Existing locks only; do not create files or change the state.
    with (l.root/"supervisor.lock").open("rb") as g,(l.root/"lease.lock").open("rb") as f:
        fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(l.boot_id==INCIDENT_BOOT,"retained incident boot only")
        before=sha(l.state);state=l.read();r=classify(state,read(summary))
        l._verify_boot_receipt(state)
        k=state["kernel_observation"]
        need(k["complete"] is True and not k["fault_lines"] and k.get("end_cursor"),"actual complete incident observation")
        full=kernel_full_boot(l.device,l.boot_id);gap=kernel_since(k["end_cursor"])
        dev=Path("/sys/bus/pci/devices")/l.device
        kr=Path("/sys/class/kfd/kfd/proc")
        # Missing interfaces are unknown, not empty inventories.
        procs=sorted(p.name for p in kr.iterdir()) if kr.is_dir() else None
        dc=Path("/sys/class/devcoredump")
        dumps=sorted(p.name for p in dc.iterdir()) if dc.is_dir() else None
        gpu_dump_paths=[str(p) for p in dev.glob("devcoredump*")]
        sidecars={p.name:sha(p) for p in sorted(l.root.glob("supervisor-fault-*.json"))}
        need(sha(l.state)==before,"unchanged blocked lease")
        return dict(schema="gfx803.native-crash-passive-audit.v1",device=l.device,boot_id=l.boot_id,
            state_sha256=before,summary_sha256=sha(summary),pid=6415,
            pid_present=Path("/proc/6415").exists(),kfd_proc_inventory=procs,
            devcoredump_class_inventory=dumps,device_dump_paths=gpu_dump_paths,
            active_sidecars=sidecars,full_boot=full,journal_gap=gap,
            gpu_commands=0,lease_modified=False,**r)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lease-root",type=Path,required=True);p.add_argument("--summary",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    q=capture(a.lease_root,a.summary)
    with a.output.open("x") as f:json.dump(q,f,indent=2,allow_nan=False);f.write("\n");f.flush();os.fsync(f.fileno())
    print(json.dumps(q,allow_nan=False))
if __name__=="__main__":main()
