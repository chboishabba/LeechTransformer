"""Cooperative host-local gfx803 execution lease and persistent refusal.

An armed process disappearing without completion leaves a blocked
device. Never clear by PID expiry, reboot, or a successful reset alone.
Independent recovery admission is external to this LILA owner.
"""
import contextlib,fcntl,hashlib,json,os,time,uuid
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
        self.state=self.root/"state.json";self.armed=False
    def read(self):
        return json.loads(self.state.read_text()) if self.state.exists() else None
    def check(self):
        old=self.read()
        if old is not None and old["status"] not in ("complete","recovered"):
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
        self.row=dict(schema="x369.device-lease.v1",status="active",device=self.device,
            boot_id=self.boot_id,pid=os.getpid(),attempt_id=uuid.uuid4().hex,
            realtime_ns=time.time_ns(),monotonic_ns=time.monotonic_ns(),**fields)
        self.persist();self.armed=True
    def stage(self,name):
        if not self.armed:raise ValueError("device lease not armed")
        self.row.update(stage=name,stage_monotonic_ns=time.monotonic_ns(),stage_realtime_ns=time.time_ns())
        self.persist()
    def finish(self,error=None):
        if not self.armed:return
        self.row.update(status="complete" if error is None else "blocked",
            error_type=None if error is None else type(error).__name__,finished_ns=time.time_ns())
        self.persist()
    def adopt_fault(self,evidence,incident_boot_id):
        # Import an already preserved incident predating this owner.
        # This cannot admit recovery or replace an unresolved fault.
        self.check()
        self.row=dict(schema="x369.device-lease.v1",status="blocked",device=self.device,
            boot_id=incident_boot_id,pid=None,attempt_id=uuid.uuid4().hex,
            realtime_ns=time.time_ns(),stage="external_incident",
            incident_evidence_sha256=sha(evidence),incident_evidence_path=str(evidence.resolve()))
        self.persist()
    def recover(self,receipt,evidence):
        """External worker/operator attestation, not an automatic reset test."""
        old=self.read()
        if old is None or old["status"] not in ("active","blocked"):
            raise ValueError("no pending fault to release")
        q=json.loads(receipt.read_text())
        expected=dict(schema="x369.external-recovery.v1",device=self.device,
            boot_id=self.boot_id,fault_state_sha256=sha(self.state),
            evidence_sha256=sha(evidence),passed=True)
        if q!=expected:raise ValueError("recovery evidence identity mismatch")
        # Keep the exact blocked bytes and external admission, even
        # after this device's current state changes.
        archive=self.root/("fault-"+old["attempt_id"])
        archive.mkdir()
        write_atomic(archive/"fault.json",old)
        write_atomic(archive/"recovery.json",q)
        write_atomic(self.state,dict(old,status="recovered",recovery_sha256=sha(receipt),
            recovery_boot_id=self.boot_id))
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
    p.add_argument("action",choices=("status","adopt-fault","recover"))
    p.add_argument("--receipt",type=Path);p.add_argument("--evidence",type=Path)
    p.add_argument("--incident-boot-id")
    a=p.parse_args();lease=local_lease()
    with lease.lock(check=False):
        if a.action=="adopt-fault":
            if a.evidence is None or not a.incident_boot_id:p.error("preserved fault evidence and incident boot ID required")
            lease.adopt_fault(a.evidence,a.incident_boot_id)
        if a.action=="recover":
            if a.receipt is None or a.evidence is None:p.error("external receipt and evidence required")
            lease.recover(a.receipt,a.evidence)
        print(json.dumps(dict(state_path=str(lease.state),state=lease.read()),indent=2))
