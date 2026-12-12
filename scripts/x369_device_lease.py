"""Cooperative host-local gfx803 execution lease and persistent refusal.

A workload return remains pending until its supervisor observes exit. An armed process disappearing leaves a blocked
device. Never clear by PID expiry, reboot, or a successful reset alone.
Independent same-boot recovery is external. A separate cold-start operational
admission never certifies physical retirement.
"""
import contextlib,fcntl,hashlib,json,os,time,uuid,subprocess,re
from pathlib import Path

def identity():
    cards=[]
    for p in Path("/sys/class/drm").glob("card*"):
        if p.name[4:].isdigit() and (p/"device/vendor").is_file() and (p/"device/vendor").read_text().strip()=="0x1002":
            cards.append((p/"device").resolve())
    if len(cards)!=1:raise ValueError("one physical AMD GPU required for LILA device lease")
    return cards[0].name

def boot():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_atomic(path,row):
    tmp=path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    with tmp.open("x") as f:
        json.dump(row,f,allow_nan=False);f.write("\n");f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
    fd=os.open(path.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)

def root_for(device):
    return Path.home()/".local/state/x369/device-leases"/device

class Lease:
    def __init__(self,root,device,boot_id):
        self.root=Path(root);self.device=device;self.boot_id=boot_id
        self.state=self.root/"state.json";self.armed=False;self._numerical_refusal=None;self._performance_refusal=None
    def read(self):
        return json.loads(self.state.read_text()) if self.state.exists() else None
    def check(self):
        if any(self.root.glob("supervisor-fault-*.json")):
            raise ValueError("LILA device blocked: unresolved supervisor fault; independent recovery required")
        old=self.read()
        if old is not None and (old.get("status")!="complete" or old.get("device")!=self.device
                or old.get("boot_id")!=self.boot_id or old.get("physical_retirement_certified") is not False):
            raise ValueError(f"LILA device blocked: {self.state}; independent recovery admission required")
    @contextlib.contextmanager
    def lock(self,*,check=True):
        self.root.mkdir(parents=True,exist_ok=True,mode=0o700)
        with (self.root/"lease.lock").open("a") as fd:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if check:self.check()
            yield self
    def persist(self):
        # Publish completion only after durable event history. If the
        # final state write fails, the older active state still refuses.
        with (self.root/("attempt-"+self.row["attempt_id"]+".jsonl")).open("a") as f:
            f.write(json.dumps(self.row,allow_nan=False)+"\n");f.flush();os.fsync(f.fileno())
        write_atomic(self.state,self.row)
    def arm(self,**fields):
        if self.armed:raise ValueError("device already armed")
        previous=self.read() or {}
        self.row=dict(schema="x369.device-lease.v1",status="active",device=self.device,
            requires_passive_observer=previous.get("requires_passive_observer",False),
            cold_boot_receipt=previous.get("cold_boot_receipt"),
            boot_id=self.boot_id,pid=os.getpid(),attempt_id=uuid.uuid4().hex,reset_generation=None,
            realtime_ns=time.time_ns(),monotonic_ns=time.monotonic_ns(),**fields)
        self.persist();self.armed=True
    def stage(self,name):
        if not self.armed:raise ValueError("device lease not armed")
        self.row.update(stage=name,stage_monotonic_ns=time.monotonic_ns(),stage_realtime_ns=time.time_ns())
        self.persist()
    def record_retained_route_refusal(self,error,report):
        """Called ONLY after checked Vulkan close and HIP synchronization.
        This is operational return evidence, never a physical recovery receipt.
        """
        if (not self.armed or type(error).__name__!="RetainedRouteBaselineRefusal"
                or not report.get("flag_counts")
                or not set(report["flag_counts"])<={"2","16","18"}):
            raise ValueError("unqualified numerical refusal")
        self._numerical_refusal=(error,report)
    def record_performance_refusal(self,row,digest):
        if (not self.armed or self._performance_refusal is not None
                or row.get("schema")!="x369.persistent-performance-refusal.v1"
                or row.get("pid")!=os.getpid() or row.get("passed") is not False
                or row.get("checkpoint_written") is not False or row.get("hip_synchronized") is not True
                or not 0<row["target_tok_s"]<row["floor"] or row["floor"]<900):
            raise ValueError("unqualified performance refusal")
        self._performance_refusal=dict(kind="performance_floor",artifact_sha256=digest,
            native_pid=row["native_pid"],session=row["session"],phase=row["phase"],gate_passed=False,
            hip_synchronized=True,checkpoint_written=False)

    def finish(self,error=None):
        if not self.armed:return
        clean_refusal=(error is not None and self._numerical_refusal is not None
                       and self._numerical_refusal[0] is error)
        self.row.update(status=("numerical_guard_returned" if clean_refusal else
                                "workload_returned" if error is None else "blocked"),
            error_type=None if error is None else type(error).__name__,finished_ns=time.time_ns())
        if clean_refusal:
            self.row["numerical_guard_receipt"]=dict(kind="retained_route_baseline",
                fault=self._numerical_refusal[1],vulkan_closed_without_poison=True,
                hip_synchronized=True,gate_passed=False)
        if error is None and self._performance_refusal is not None:
            self.row.update(status="performance_guard_returned",performance_guard_receipt=self._performance_refusal)
        self.persist()
    def adopt_fault(self,evidence,incident_boot_id):
        # Import an already preserved incident predating this owner.
        # This cannot admit recovery or replace an unresolved fault.
        old=self.read()
        if old is not None and old.get("status") not in ("complete","recovered"):
            raise ValueError("existing unresolved fault retained")
        self.row=dict(schema="x369.device-lease.v1",status="blocked",device=self.device,
            boot_id=incident_boot_id,pid=None,attempt_id=uuid.uuid4().hex,reset_generation=None,
            realtime_ns=time.time_ns(),stage="external_incident",
            incident_evidence_sha256=sha(evidence),incident_evidence_path=str(evidence.resolve()))
        self.persist()
    def recover(self,receipt,evidence):
        """External worker/operator attestation, not an automatic reset test."""
        old=self.read()
        if old is None or old["status"] not in ("active","blocked","workload_returned"):
            raise ValueError("no pending fault to release")
        # No physical retirement/admission authority is deployed yet.
        # A caller-authored passed boolean (v1 or otherwise) must never clear a fault.
        raise ValueError("physical recovery authority unavailable; fault retained")

    def _verify_boot_receipt(self,old):
        if not old or old.get("requires_passive_observer") is not True:
            raise ValueError("no existing monitored cold-boot admission")
        link=old.get("cold_boot_receipt") or {}
        if (link.get("checker_head"),link.get("checker_blob")) not in (
                (COLD_BOOT_CHECKER_HEAD,COLD_BOOT_CHECKER_BLOB),
                (NEW_BOOT_CHECKER_HEAD,NEW_BOOT_CHECKER_BLOB)):
            raise ValueError("boot checker identity mismatch")
        path=Path(link["path"])
        raw=path.read_bytes()
        q=json.loads(raw)
        if (hashlib.sha256(raw).hexdigest()!=link.get("sha256")
                or not operational_boot_scope(q,link["checker_head"])
                or q.get("device")!=self.device or q.get("boot_id")!=self.boot_id
                or q.get("operational_candidate") is not True
                or q.get("physical_retirement_certified") is not False
                or q.get("recovery_admitted") is not False
                or sha(path.parent/"kernel.jsonl")!=q.get("journal_sha256")
                or not (old.get("kernel_observation") or {}).get("end_cursor")):
            raise ValueError("existing cold-boot receipt not admitted")
        return q

    def check_current_cold_boot(self):
        """Read-only eligibility check; never replace or clear a lease.

        The next supervised child must independently close the journal gap
        under the existing supervisor lock and have a live passive observer.
        """
        self.check()
        old=self.read()
        self._verify_boot_receipt(old)
        return old

    def requalify_software_refusal(self,*,accept_missing_teardown_risk=False,
            proc_root=Path("/proc"),kfd_proc_root=Path("/sys/class/kfd/kfd/proc"),
            pci_root=Path("/sys/bus/pci/devices")):
        """Scoped same-boot operational requalification for a prior software-only
        refusal whose historical teardown receipt was not recorded.

        Preserves original blocked state bytes and attempt history; never
        fabricates a teardown receipt or certifies physical retirement.
        """
        if accept_missing_teardown_risk is not True:
            raise ValueError("explicit missing-teardown risk acknowledgement required")
        if any(self.root.glob("supervisor-fault-*.json")):
            raise ValueError("unresolved supervisor fault cannot be requalified")
        old=self.read()
        if (old is None or old.get("status")!="blocked"
                or old.get("device")!=self.device or old.get("boot_id")!=self.boot_id
                or old.get("physical_retirement_certified") is not False):
            raise ValueError("same-boot blocked software refusal required for requalification")
        self._verify_boot_receipt(old)
        if (old.get("exit_returncode")!=1
                or old.get("error_type") not in ("ValueError","RetainedRouteBaselineRefusal")
                or not old.get("finished_ns") or not old.get("exit_observed_ns")):
            raise ValueError("prior exit is not an ordinary Python software refusal")
        pid=old.get("pid")
        if type(pid) is not int or pid<=0 or (Path(proc_root)/str(pid)).exists():
            raise ValueError("prior child process is not confirmed reaped")
        ko=old.get("kernel_observation") or {}
        if (ko.get("complete") is not True or ko.get("fault_lines")
                or not ko.get("observer_session_id") or not ko.get("end_cursor")
                or (ko.get("coredump_info") or {}).get("returncode",1)==0):
            raise ValueError("prior kernel or coredump observation does not support software-only refusal")
        kfd_root=Path(kfd_proc_root)
        if kfd_root.exists() and any(kfd_root.iterdir()):
            raise ValueError("active KFD process ownership remains; refuse requalification")
        dev_dir=Path(pci_root)/self.device
        if (dev_dir/"devcoredump").exists() or any((dev_dir/"drm").glob("card*/device/devcoredump")):
            raise ValueError("AMDGPU devcoredump present; refuse requalification")
        full_boot=kernel_full_boot(self.device,self.boot_id)
        gap=kernel_since(ko["end_cursor"])
        if gap.get("complete") is not True or gap.get("fault_lines"):
            raise ValueError("intervening kernel fault prevents requalification")
        prior_sha=sha(self.state)
        archive=self.root/("same-boot-requal-"+uuid.uuid4().hex+".json")
        receipt=dict(schema="x369.same-boot-software-requal.v1",device=self.device,
            boot_id=self.boot_id,prior_attempt_id=old.get("attempt_id"),prior_pid=pid,
            prior_state_sha256=prior_sha,prior_error_type=old.get("error_type"),
            prior_exit_returncode=old.get("exit_returncode"),
            pid_reaped=True,kfd_active_procs=0,devcoredump_present=False,
            full_boot_kernel_rows=full_boot["rows"],full_boot_kernel_faults=0,
            historical_teardown_receipt_missing=True,
            operator_missing_teardown_risk_accepted=True,
            physical_retirement_certified=False,real_recovery_admitted=False,
            gpu_commands=0,realtime_ns=time.time_ns(),
            scope="same-boot operational requalification after software-only refusal with zero observed GPU faults; not physical retirement")
        write_atomic(archive,receipt)
        self.row=dict(schema="x369.device-lease.v1",status="complete",device=self.device,
            boot_id=self.boot_id,pid=None,attempt_id=uuid.uuid4().hex,reset_generation=None,
            stage="same_boot_software_refusal_requalified",
            physical_retirement_certified=False,requires_passive_observer=True,
            real_recovery_admitted=False,historical_teardown_receipt_missing=True,
            cold_boot_receipt=old["cold_boot_receipt"],
            same_boot_requal_receipt=dict(path=str(archive),sha256=sha(archive)),
            kernel_observation=gap,realtime_ns=time.time_ns())
        self.persist()
        return self.row

    def admit_cold_boot(self,gfx_root,evidence,incident_boot_id,*,new_boot=False):
        """New OS lifetime only; never clear same-boot recovery or invent proof.

        Caller holds both supervisor and lease locks. Execute the pinned
        independent checker; never accept a user-authored positive receipt.
        """
        if not incident_boot_id or incident_boot_id==self.boot_id:
            raise ValueError("cold start after the retained fault required")
        old=self.read()
        if old is None:
            if new_boot:
                raise ValueError("retained lease inventory required for reboot admission")
            self.adopt_fault(evidence,incident_boot_id)
            old=self.read()
        if old.get("device")!=self.device or old.get("boot_id")==self.boot_id:
            raise ValueError("same-boot or foreign state cannot be cleared")
        sidecars=sorted(self.root.glob("supervisor-fault-*.json"))
        paths=[self.state,*sidecars]
        # Bind original incident even if a later fault superseded it.
        incident=self.root/("cold-incident-"+uuid.uuid4().hex+".json")
        write_atomic(incident,dict(schema="x369.external-incident.v1",device=self.device,
            boot_id=incident_boot_id,incident_evidence_sha256=sha(evidence),
            incident_evidence_path=str(evidence.resolve())))
        paths.append(incident)
        if new_boot:
            # Independently bind the second known incident, even if it was
            # accidentally omitted from the current lease/sidecar inventory.
            second_boot="6ad08eab-b1c6-4eb5-a0da-1b81ea28237c"
            second_raw=subprocess.run(["git","-C",str(gfx_root),"show",
                "993a55cbf92bc64c3e2199806d97f764fa280c5c:docs/receipts/gfx803_x369_display_reset_20261205.json"],
                capture_output=True,timeout=5,check=True).stdout
            second=self.root/("new-boot-incident-"+uuid.uuid4().hex+".json")
            with second.open("xb") as f:
                f.write(second_raw);f.flush();os.fsync(f.fileno())
            record=self.root/("new-boot-fault-"+uuid.uuid4().hex+".json")
            write_atomic(record,dict(schema="x369.external-incident.v1",device=self.device,
                boot_id=second_boot,incident_evidence_sha256=sha(second),
                incident_evidence_path=str(second.resolve())))
            paths.append(record)
        head,blob,script,flag=(NEW_BOOT_CHECKER_HEAD,NEW_BOOT_CHECKER_BLOB,
            "gfx803_new_boot_admission.py","--accept-residual-state-risk") if new_boot else (
            COLD_BOOT_CHECKER_HEAD,COLD_BOOT_CHECKER_BLOB,
            "gfx803_cold_boot_admission.py","--cold-power-cycle-confirmed")
        raw=[p.read_bytes() for p in paths]
        checker=subprocess.run(["git","-C",str(gfx_root),"show",
            head+":scripts/"+script],
            capture_output=True,timeout=5,check=True).stdout
        if hashlib.sha1(b"blob "+str(len(checker)).encode()+b"\0"+checker).hexdigest()!=blob:
            raise ValueError("independent boot checker identity")
        archive=self.root/(("new-boot-" if new_boot else "cold-boot-")+uuid.uuid4().hex)
        source=self.root/(archive.name+".py")
        with source.open("xb") as f:f.write(checker);f.flush();os.fsync(f.fileno())
        import sys
        cmd=[sys.executable,str(source),"--device",self.device,"--output",str(archive),
             flag]
        for p in paths:cmd.extend(["--fault",str(p)])
        q=subprocess.run(cmd,capture_output=True,timeout=20)
        if q.returncode:
            raise ValueError("independent cold-boot checker refused: "+q.stderr.decode(errors="replace")[-4000:])
        receipt=json.loads(q.stdout)
        if (receipt!=json.loads((archive/"receipt.json").read_bytes())
                or not operational_boot_scope(receipt,head)
                or receipt.get("device")!=self.device or receipt.get("boot_id")!=self.boot_id
                or receipt.get("operational_candidate") is not True
                or receipt.get("physical_retirement_certified") is not False
                or receipt.get("recovery_admitted") is not False
                or receipt.get("fault_sha256")!=[hashlib.sha256(b).hexdigest() for b in raw]
                or receipt.get("journal_sha256")!=sha(archive/"kernel.jsonl")
                or any(p.read_bytes()!=b for p,b in zip(paths,raw))
                or sorted(self.root.glob("supervisor-fault-*.json"))!=sidecars
                or boot()!=self.boot_id):
            raise ValueError("cold-boot admission identity changed")
        gap=kernel_since(receipt["end_cursor"])
        if gap.get("complete") is not True or gap.get("fault_lines"):
            raise ValueError("new fault during cold-boot admission")
        # Old state remains blocked by boot identity until final publish.
        # Archive original fault sidecars; exact copies already fsynced.
        for i,p in enumerate(sidecars):os.replace(p,archive/("original-sidecar-%d.json"%i))
        fd=os.open(archive,os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
        self.row=dict(schema="x369.device-lease.v1",status="complete",device=self.device,
            boot_id=self.boot_id,pid=None,attempt_id=uuid.uuid4().hex,reset_generation=None,
            stage="new_boot_operational_candidate" if new_boot else "cold_boot_operational_candidate",physical_retirement_certified=False,
            requires_passive_observer=True,real_recovery_admitted=False,
            cold_boot_receipt=dict(path=str(archive/"receipt.json"),sha256=sha(archive/"receipt.json"),
                checker_head=head,checker_blob=blob),
            kernel_observation=gap,realtime_ns=time.time_ns())
        self.persist()

    def verify_performance_return(self,old):
        """Reopen actual source-owned artifacts before recording operational return."""
        try:
            out=Path(old["output"]);root=out.parent
            proof=old["performance_guard_receipt"]
            phase=proof["phase"]
            if phase not in ("uninterrupted","split12","split16"):return False
            spec=root/("uninterrupted.json" if phase=="uninterrupted" else "split.json")
            if out!=spec.with_suffix("") or sha(spec)!=old["spec_sha256"]:return False
            rp=root/(phase+".performance-refusal.json");np=root/(phase+".native.json")
            rr=json.loads(rp.read_bytes());native=json.loads(np.read_bytes())
            returned=json.loads((root/(phase+".returned.json")).read_bytes())
            s=json.loads(spec.read_bytes());plan_sha=sha(root/"plan.json")
            plan=json.loads((root/"plan.json").read_bytes())
            stability=plan.get("schema") in ("x369.step8-stability-plan.v1","x369.step8-stability16-plan.v1","x369.step8-stability5m-plan.v1")
            horizon=96 if plan.get("schema")=="x369.step8-stability5m-plan.v1" else (24 if plan.get("schema")=="x369.step8-stability16-plan.v1" else 20)
            transition="x369.step8-stability5m-transition.v1" if horizon==96 else ("x369.step8-stability16-transition.v1" if horizon==24 else "x369.step8-stability-transition.v1")
            if stability and (phase!="uninterrupted" or plan.get("steps")!=[8,horizon]
                    or s.get("steps")!=horizon or s.get("chunk_steps")!=horizon-8
                    or s.get("queue_transition",{}).get("schema")!=transition):return False
            start=12 if phase=="split16" else 8;end=horizon if stability else (12 if phase=="split12" else 16)
            from math import isfinite
            rows=rr["trace"]
            return (sha(rp)==proof["artifact_sha256"]==returned["artifact_sha256"]
                and rr["schema"]=="x369.persistent-performance-refusal.v1"
                and returned["schema"]=="x369.persistent-group-returned.v1"
                and rr["phase"]==returned["phase"]==phase
                and rr["pid"]==returned["pid"]==native["pgid"]==old["pid"]
                and rr["native_pid"]==native["pid"]==proof["native_pid"]==returned["native_pid"]
                and rr["session"]==native["session"]==returned["session"]==proof["session"]
                and rr["plan_sha256"]==returned["plan_sha256"]==plan_sha
                and plan["source_head"]==old["source_head"]==s["source_head"]
                and plan["specs"][spec.stem]==sha(spec)
                and rr["native_sha256"]==returned["native_sha256"]==sha(np)
                and native["closed"] is True and native["fences_retired"] is True
                and native["hip_initialized"] is False and native["settled"]["step"]==end
                and rr["hip_synchronized"] is True and returned["boot_id"]==old["boot_id"]
                and rr["passed"] is False and returned["passed"] is False
                and rr["release_admitted"] is False and returned["release_admitted"] is False
                and native["physical_retirement_certified"] is False
                and returned["disposition"]=="performance_refused"
                and rr["checkpoint_written"] is False and returned["checkpoint_sha256"] is None
                and rr["start"]==start and rr["end"]==end
                and rr["floor"]==s["min_training_tok_s"] and rr["floor"]>=900
                and [v["step"] for v in rows]==list(range(start+1,end+1))
                and all(v["baseline_route_guard"] is True and v["registered_source_objective_acceptance"] is True
                    and v["backward_calls"]==0 and v["native_model_calls"]>0
                    and type(v["target_tokens"]) is int and v["target_tokens"]>0
                    and isfinite(v["seconds"]) and v["seconds"]>0 for v in rows)
                and rr["target_tokens"]==sum(v["target_tokens"] for v in rows)
                and rr["seconds"]==sum(v["seconds"] for v in rows)
                and 0<rr["target_tok_s"]==rr["target_tokens"]/rr["seconds"]<rr["floor"]
                and rr["input_checkpoint_sha256"]==sha(out/"step_000012.pt" if start==12 else Path(s["teacher"]["path"]))
                and not (out/f"step_{end:06d}.pt").exists() and not (out/f"receipt_{end:06d}.json").exists())
        except (OSError,ValueError,KeyError,TypeError,ArithmeticError):return False

    def observe_exit(self,pid,returncode,attempt_before,journal):
        """Called by the parent after wait(), under the same device lock."""
        old=self.read()
        if old is None or old.get("attempt_id")==attempt_before:
            if returncode!=0 and journal.get("complete") is True and not journal.get("fault_lines"):
                return  # CPU-only refusal before arm
            self.row=dict(schema="x369.device-lease.v1",status="blocked",device=self.device,
                boot_id=self.boot_id,pid=pid,attempt_id=uuid.uuid4().hex,
                stage="missing_child_attempt",exit_returncode=returncode,kernel_observation=journal,
                physical_retirement_certified=False)
            self.persist()
            raise ValueError("missing GPU child attempt; device blocked")
        if old.get("pid")!=pid or old.get("boot_id")!=self.boot_id:
            raise ValueError("child lease identity mismatch")
        self.row=dict(old,exit_returncode=returncode,exit_observed_ns=time.time_ns(),
            kernel_observation=journal,physical_retirement_certified=False,reset_generation=None)
        refusal=old.get("numerical_guard_receipt") or {}
        numerical=(returncode==1 and old["status"]=="numerical_guard_returned"
            and old.get("error_type")=="RetainedRouteBaselineRefusal"
            and old.get("requires_passive_observer") is True
            and bool(journal.get("observer_session_id"))
            and refusal.get("kind")=="retained_route_baseline"
            and refusal.get("vulkan_closed_without_poison") is True
            and refusal.get("hip_synchronized") is True and refusal.get("gate_passed") is False)
        performance=old.get("performance_guard_receipt") or {}
        group=journal.get("process_group_observation") or {}
        performance_ok=(returncode==0 and old["status"]=="performance_guard_returned"
            and old.get("requires_passive_observer") is True and bool(journal.get("observer_session_id"))
            and group.get("pgid")==pid and group.get("leader_reaped") is True and group.get("group_absent") is True
            and group.get("abnormal") is False and performance.get("kind")=="performance_floor"
            and performance.get("gate_passed") is False and performance.get("checkpoint_written") is False
            and performance.get("hip_synchronized") is True and type(performance.get("native_pid")) is int
            and performance["native_pid"]!=pid and self.verify_performance_return(old))
        clean=(type(returncode) is int and ((returncode==0 and old["status"]=="workload_returned") or numerical or performance_ok)
            and journal.get("complete") is True and not journal.get("fault_lines")
            and not any(self.root.glob("supervisor-fault-*.json")))
        if clean and numerical:self.row["workload_disposition"]="numerical_guard_refused"
        if clean and performance_ok:self.row["workload_disposition"]="performance_refused"
        self.row["status"]="complete" if clean else "blocked"
        self.persist()
        if not clean:raise ValueError("GPU child exit not admitted; device blocked")

COLD_BOOT_CHECKER_HEAD="0d320de39ff19073bfd14c0de2fe3bf878b74c3d"
COLD_BOOT_CHECKER_BLOB="1adf0b305f9fbb852b40f753df13cf50eddc4daa"
NEW_BOOT_CHECKER_HEAD="0a1fc480e53f6f002acdd5a05178dd1ef980e345"
NEW_BOOT_CHECKER_BLOB="939e67dd558977d94d1a4560bbab4bc7080bf944"

def operational_boot_scope(receipt,head):
    if head==COLD_BOOT_CHECKER_HEAD:
        return (receipt.get("schema")=="gfx803.cold-boot-operational.v1"
                and receipt.get("operator_cold_power_cycle_confirmed") is True)
    if head==NEW_BOOT_CHECKER_HEAD:
        return (receipt.get("schema")=="gfx803.new-boot-operational.v1"
                and receipt.get("operator_residual_state_risk_accepted") is True
                and receipt.get("power_removal_verified") is False
                and receipt.get("hardware_generation") is None
                and receipt.get("gpu_commands")==0)
    return False

GATE_OBSERVER=None

FAULT_PATTERN=re.compile(r"amdgpu.*(?:timeout|timed out|GPU reset|GPU fault|page fault|VM fault|VRAM.*lost|failed to (?:evict|preempt|quiesce))|\bkfd\b.*(?:timeout|timed out|failed|hang)|QCM.*(?:timeout|timed out)",re.I)

# Cold journal pages may require disk I/O; this is an evidence-read bound,
# not an extension of the registered GPU child execution deadline.
KERNEL_JOURNAL_TIMEOUT_SECONDS=20

def kernel_full_boot(device,boot_id):
    q=subprocess.run(["journalctl","-k","-b","-o","json","--no-pager"],
        capture_output=True,text=True,timeout=KERNEL_JOURNAL_TIMEOUT_SECONDS,check=True)
    rows=[json.loads(line) for line in q.stdout.splitlines() if line.strip()]
    if not rows:raise ValueError("current boot kernel journal required")
    if any(r.get("_BOOT_ID","").replace("-","")!=boot_id.replace("-","") for r in rows):
        raise ValueError("journal boot mismatch")
    if not any("Linux version " in str(r.get("MESSAGE","")) for r in rows):
        raise ValueError("kernel boot-start record missing; journal coverage not admitted")
    if not any(device in str(r.get("MESSAGE","")) and "amdgpu" in str(r.get("MESSAGE","")).lower() for r in rows):
        raise ValueError("selected device initialization evidence missing")
    if any(FAULT_PATTERN.search(str(r.get("MESSAGE",""))) for r in rows):
        raise ValueError("current boot contains GPU fault/reset evidence")
    return dict(complete=True,rows=len(rows),end_cursor=rows[-1].get("__CURSOR"))

def kernel_cursor():
    q=subprocess.run(["journalctl","-k","-b","-n","1","-o","json","--no-pager"],
        capture_output=True,text=True,timeout=KERNEL_JOURNAL_TIMEOUT_SECONDS,check=True)
    return json.loads(q.stdout.strip().splitlines()[-1])["__CURSOR"]

def kernel_since(cursor,*,include_rows=False):
    # Inclusive read must reopen the exact previous cursor. If journal
    # rotation/vacuum makes it unavailable, refuse rather than silently
    # treating the surviving suffix as complete.
    q=subprocess.run(["journalctl","-k","-b","--cursor",cursor,"-o","json","--no-pager"],
        capture_output=True,text=True,timeout=KERNEL_JOURNAL_TIMEOUT_SECONDS,check=True)
    records=[json.loads(line) for line in q.stdout.splitlines() if line.strip()]
    if not records or records[0].get("__CURSOR")!=cursor:
        raise ValueError("previous kernel journal cursor not reopened")
    end_cursor=records[-1]["__CURSOR"]
    rows=records[1:]
    faults=[r for r in rows if FAULT_PATTERN.search(str(r.get("MESSAGE","")))]
    result=dict(complete=True,cursor=cursor,end_cursor=end_cursor,rows=len(rows),fault_lines=faults,
        scope="same-boot journal observation; not physical retirement or complete hardware detection")
    if include_rows:result["records"]=records
    return result

class SupervisionToken:
    """Exclusive parent admission, inherited by the child until its exit.

    The independent guard never holds the child's ordinary lease lock.
    """
    def __init__(self,lease,guard,previous,cursor):
        self.lease=lease;self.guard=guard
        self.previous=previous;self.cursor=cursor
    def __getitem__(self,index):return (self.previous,self.cursor)[index]
    def __enter__(self):return self
    def __exit__(self,*exc):self.guard.close()
    def spawn(self,cmd,*,cwd):
        return subprocess.Popen(cmd,cwd=cwd,pass_fds=(self.guard.fileno(),))

def begin_supervision(*,observer_timeout=90):
    lease=local_lease()
    lease.root.mkdir(parents=True,exist_ok=True,mode=0o700)
    guard=(lease.root/"supervisor.lock").open("a")
    try:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with lease.lock():
            old=lease.read()
            if old is not None and old.get("requires_passive_observer") and GATE_OBSERVER is None:
                raise ValueError("cold-boot acceptance requires independent passive observer")
            if GATE_OBSERVER is not None:GATE_OBSERVER.admit(observer_timeout)
            # Close the interval between the previous observed child exit and
            # this admission. Older complete receipts have only a start cursor;
            # conservatively replay the prior interval as well.
            if old is None:
                cursor=kernel_cursor()
            else:
                prior=old.get("kernel_observation") or {}
                cursor=prior.get("end_cursor") or prior.get("cursor")
                try:
                    if not cursor:raise ValueError("missing previous kernel cursor")
                    gap=kernel_since(cursor)
                    if gap.get("complete") is not True or gap.get("fault_lines"):
                        raise ValueError("inter-child kernel fault")
                except Exception as exc:
                    lease.row=dict(old,status="blocked",stage="inter_child_observation",
                        inter_child_observation=locals().get("gap",dict(complete=False,error=type(exc).__name__)),
                        physical_retirement_certified=False)
                    lease.persist()
                    raise ValueError("inter-child journal not admitted; device blocked") from exc
                cursor=gap["end_cursor"]
            if os.environ.get("X369_REQUIRE_HEADLESS")=="1":
                from scripts.x369_headless_admission import admit
                if GATE_OBSERVER is None:raise ValueError("headless acceptance requires passive observer")
                q=admit(lease.device)
                write_atomic(GATE_OBSERVER.root/("headless-before-"+uuid.uuid4().hex+".json"),q)
        return SupervisionToken(lease,guard,None if old is None else old["attempt_id"],cursor)
    except BaseException:
        guard.close();raise

def end_supervision(pid,returncode,token):
    lease=token.lease if isinstance(token,SupervisionToken) else local_lease()
    try:
        journal=kernel_since(token[1],include_rows=True)
        records=journal.pop("records")
        destination=(GATE_OBSERVER.root if GATE_OBSERVER is not None else lease.root)
        path=destination/("kernel-child-"+str(pid)+"-"+uuid.uuid4().hex+".json")
        write_atomic(path,dict(device=lease.device,boot_id=lease.boot_id,records=records))
        journal.update(kernel_capture_path=str(path),kernel_capture_sha256=sha(path))
    except Exception as exc:
        if "journal" not in locals():journal={}
        journal.update(complete=False,error=repr(exc))
    if GATE_OBSERVER is not None:
        journal.update(observer_session_id=GATE_OBSERVER.id,observer_path=str(GATE_OBSERVER.root))
        try:GATE_OBSERVER.admit(0)
        except Exception as exc:journal.update(complete=False,observer_error=repr(exc))
    if os.environ.get("X369_REQUIRE_HEADLESS")=="1":
        try:
            from scripts.x369_headless_admission import admit
            q=admit(lease.device)
            path=GATE_OBSERVER.root/("headless-after-"+str(pid)+"-"+uuid.uuid4().hex+".json")
            write_atomic(path,q)
            journal.update(headless_capture_path=str(path),headless_capture_sha256=sha(path))
        except Exception as exc:journal.update(complete=False,headless_error=repr(exc))
    # Collect post-exit core metadata without submitting a GPU command.
    if returncode!=0 or journal.get("fault_lines") or journal.get("complete") is not True:
        try:
            q=subprocess.run(["coredumpctl","--no-pager","info",str(pid)],
                capture_output=True,text=True,timeout=5)
            journal["coredump_info"]=dict(returncode=q.returncode,stdout=q.stdout[-65536:],stderr=q.stderr[-4096:])
        except Exception as exc:journal["coredump_info_error"]=repr(exc)
    group=getattr(token,"group_observation",None)
    if group is not None:journal["process_group_observation"]=group
    if getattr(token,"cleanup_failed",False):
        journal.update(complete=False,supervisor_cleanup_failed=True)
    with lease.lock(check=False):
        lease.observe_exit(pid,returncode,token[0],journal)

def terminate_bounded(p,token,*,grace=2.0,deadline_exceeded=False):
    """Persist parent-owned refusal before signalling a still-live child.

    The child may hold lease.lock in uninterruptible kernel sleep. The
    independent fault file cannot wait for that lock or be overwritten
    by a later Lease.finish.
    """
    observed=p.poll()
    if observed is not None and not deadline_exceeded:return
    lease=token.lease if isinstance(token,SupervisionToken) else local_lease()
    lease.root.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_atomic(lease.root/("supervisor-fault-"+uuid.uuid4().hex+".json"),
        dict(schema="x369.supervisor-fault.v1",device=lease.device,
             boot_id=lease.boot_id,pid=p.pid,previous_attempt_id=token[0],
             kernel_cursor=token[1],reason="termination_required",
             deadline_exceeded=deadline_exceeded,exit_at_latch=observed,
             realtime_ns=time.time_ns(),physical_retirement_certified=False))
    if observed is not None:return
    try:p.kill()
    except ProcessLookupError:pass
    # No exit receipt can be fabricated while the task is unreaped.
    p.wait(timeout=grace)

def cleanup_supervised(p,token,monitor=None,primary=None):
    """Attempt all independent cleanup obligations, preserving failures."""
    errors=[];resources=None
    try:terminate_bounded(p,token,deadline_exceeded=isinstance(primary,subprocess.TimeoutExpired))
    except BaseException as exc:errors.append(exc)
    if monitor is not None:
        try:resources=monitor.finish()
        except BaseException as exc:errors.append(exc)
    if p.poll() is not None:
        if errors and isinstance(token,SupervisionToken):token.cleanup_failed=True
        try:end_supervision(p.pid,p.returncode,token)
        except BaseException as exc:errors.append(exc)
    return resources,errors

def require_cleanup(errors,primary=None):
    if not errors:return
    if primary is None:raise errors[0]
    # Preserve the original timeout/exit classification; the independently
    # durable fault and cleanup notes are not a successful teardown.
    for error in errors:
        if hasattr(primary,"add_note"):primary.add_note("supervision cleanup: "+repr(error))

def supervised_run(cmd,*,cwd,timeout):
    import sys
    with begin_supervision() as token:
        p=token.spawn(cmd,cwd=cwd)
        try:
            rc=p.wait(timeout=timeout)
            if rc:raise subprocess.CalledProcessError(rc,cmd)
        finally:
            primary=sys.exc_info()[1]
            _,errors=cleanup_supervised(p,token,primary=primary)
            require_cleanup(errors,primary)

def local_lease():
    d=identity();return Lease(root_for(d),d,boot())

def check_available():
    with local_lease().lock():pass

@contextlib.contextmanager
def device_session():
    with local_lease().lock() as lease:
        try:yield lease
        except BaseException as exc:
            lease.finish(exc);raise
        else:lease.finish()

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("status","adopt-fault","recover","admit-cold-boot","admit-new-boot","check-cold-boot","requalify-software-refusal"))
    p.add_argument("--receipt",type=Path);p.add_argument("--evidence",type=Path)
    p.add_argument("--incident-boot-id")
    p.add_argument("--gfx803-root",type=Path)
    p.add_argument("--cold-power-cycle-confirmed",action="store_true")
    p.add_argument("--accept-residual-state-risk",action="store_true")
    p.add_argument("--accept-missing-teardown-risk",action="store_true")
    a=p.parse_args();lease=local_lease()
    if a.action=="requalify-software-refusal":
        if not a.accept_missing_teardown_risk:
            p.error("explicit missing-teardown risk acknowledgement (--accept-missing-teardown-risk) required")
        lease.root.mkdir(parents=True,exist_ok=True,mode=0o700)
        with (lease.root/"supervisor.lock").open("a") as guard:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with lease.lock(check=False):
                lease.requalify_software_refusal(accept_missing_teardown_risk=True)
        print(json.dumps(dict(state_path=str(lease.state),state=lease.read()),indent=2))
        raise SystemExit(0)
    if a.action in ("admit-cold-boot","admit-new-boot"):
        new_boot=a.action=="admit-new-boot"
        if not (a.gfx803_root and a.evidence and a.incident_boot_id
                and (a.accept_residual_state_risk if new_boot else a.cold_power_cycle_confirmed)):
            p.error("explicit operational scope acknowledgement, pinned gfx803 checkout, incident evidence and boot ID required")
        lease.root.mkdir(parents=True,exist_ok=True,mode=0o700)
        with (lease.root/"supervisor.lock").open("a") as guard:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with lease.lock(check=False):
                if new_boot:
                    lease.admit_cold_boot(a.gfx803_root,a.evidence,a.incident_boot_id,new_boot=True)
                else:
                    lease.admit_cold_boot(a.gfx803_root,a.evidence,a.incident_boot_id)
        print(json.dumps(dict(state_path=str(lease.state),state=lease.read()),indent=2))
        raise SystemExit(0)
    with lease.lock(check=False):
        if a.action=="check-cold-boot":lease.check_current_cold_boot()
        if a.action=="adopt-fault":
            if a.evidence is None or not a.incident_boot_id:p.error("preserved fault evidence and incident boot ID required")
            lease.adopt_fault(a.evidence,a.incident_boot_id)
        if a.action=="recover":
            if a.receipt is None or a.evidence is None:p.error("external receipt and evidence required")
            lease.recover(a.receipt,a.evidence)
        print(json.dumps(dict(state_path=str(lease.state),state=lease.read()),indent=2))
