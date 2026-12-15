"""Thin campaign adapter for the existing pinned gfx803 passive host collector.

No GPU commands, GPU sysfs polling, recovery or duplicate sampler. The
collector is independent of child lifetimes and runs for one bounded session.
"""
import contextlib,hashlib,json,re,subprocess,sys,time,uuid
from pathlib import Path
from scripts.x369_device_lease import boot,write_atomic

PATH="scripts/gfx803_host_progress.py"
MAX_GAP_NS=3_000_000_000

def pinned_source(root,head):
    if not isinstance(head,str) or re.fullmatch(r"[0-9a-f]{40}",head) is None:
        raise ValueError("exact gfx803 collector commit required")
    return subprocess.run(["git","-C",str(root),"show",head+":"+PATH],
        capture_output=True,timeout=5,check=True).stdout

def sample_identity(row,boot_id):
    if (not isinstance(row,dict) or row.get("event")!="host_sample" or row.get("boot_id")!=boot_id
            or type(row.get("monotonic_ns")) is not int
            or type(row.get("end_ns")) is not int
            or row["end_ns"]<row["monotonic_ns"]
            or type(row.get("seq")) is not int or row["seq"]<0
            or row.get("dropped_before")!=0
            or not isinstance(row.get("raw"),dict)
            or not all(row["raw"].get(k) for k in ("pressure/memory","meminfo","stat"))):
        raise ValueError("incomplete passive host sample")
    return row["monotonic_ns"]

def last_sample(path):
    with path.open("rb") as f:
        f.seek(0,2);size=f.tell();offset=max(0,size-2**20)
        f.seek(offset);raw=f.read()
    # A partially written final line is not evidence.
    lines=raw.splitlines()
    if raw and not raw.endswith(b"\n"):lines=lines[:-1]
    if offset:lines=lines[1:]
    if not lines:raise ValueError("no complete passive sample")
    return json.loads(lines[-1])

def audit_capture(path,boot_id,ready_ns,stop_ns):
    """Read exact final collector bytes once; never infer missing samples."""
    digest=hashlib.sha256();first=None;last=None;count=0;closed=False
    with path.open("rb") as f:
        for raw in f:
            digest.update(raw)
            if not raw.endswith(b"\n"):raise ValueError("partial host capture line")
            row=json.loads(raw)
            if not isinstance(row,dict):raise ValueError("invalid host capture record")
            if closed:raise ValueError("host data after end receipt")
            if row.get("event")=="host_capture_end":
                if row.get("samples_attempted")!=count or row.get("dropped")!=0:
                    raise ValueError("host sample accounting")
                closed=True;continue
            now=sample_identity(row,boot_id)
            if row["seq"]!=count or (last is not None and not 0<now-last<=MAX_GAP_NS):
                raise ValueError("host sample sequence or coverage gap")
            if first is None:first=now
            last=now;count+=1
    if not closed or first is None or not first<=ready_ns<=stop_ns or stop_ns-last>MAX_GAP_NS:
        raise ValueError("host capture did not cover session")
    return dict(capture_sha256=digest.hexdigest(),samples=count,first_sample_ns=first,
        last_sample_ns=last,coverage_start_ns=ready_ns,coverage_end_ns=stop_ns,
        max_allowed_gap_ns=MAX_GAP_NS,host_observation_complete=True)

class PassiveObserver:
    def __init__(self,root,source,head,campaign_sha,seconds):
        self.id=uuid.uuid4().hex
        self.root=root/("observer_"+self.id);self.root.mkdir(parents=True,exist_ok=False)
        self.source=self.root/"collector.py";self.capture=self.root/"host.jsonl"
        self.stop=self.root/"stop";self.boot_id=boot()
        with self.source.open("xb") as f:f.write(source)
        self.record=dict(schema="x369.gfx803-passive-session.v1",session_id=self.id,
            campaign_sha256=campaign_sha,source_head=head,source_path=PATH,
            source_sha256=hashlib.sha256(source).hexdigest(),boot_id=self.boot_id,
            budget_seconds=seconds,interval_seconds=1,gpu_commands=0,
            recovery_admitted=False,started_ns=time.monotonic_ns())
        self.deadline=time.monotonic()+seconds
        write_atomic(self.root/"start.json",self.record)
        self.proc=None;self.ready_ns=None
        with (self.root/"collector.log").open("xb") as log:
            self.proc=subprocess.Popen([sys.executable,str(self.source),"--output",str(self.capture),
                "--seconds",str(seconds),"--interval","1","--stop-file",str(self.stop)],
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    def await_ready(self):
        deadline=time.monotonic()+5.
        while time.monotonic()<deadline:
            if self.proc.poll() is not None:raise ValueError("passive collector exited before admission")
            if self.capture.exists():
                try:
                    row=last_sample(self.capture)
                    stamp=sample_identity(row,self.boot_id)
                    now=time.monotonic_ns()
                    if self.record["started_ns"]<=stamp<=now and now-stamp<=MAX_GAP_NS:
                        self.ready_ns=now;return
                except (OSError,ValueError):pass
            time.sleep(.1)
        raise ValueError("passive collector did not become ready")
    def admit(self,timeout):
        if self.ready_ns is None or self.proc.poll() is not None:
            raise ValueError("passive collector unavailable; refuse next GPU child")
        if time.monotonic()+timeout+8>self.deadline:
            raise ValueError("passive observation session budget insufficient for child")
        stamp=sample_identity(last_sample(self.capture),self.boot_id)
        if not 0<=time.monotonic_ns()-stamp<=MAX_GAP_NS:
            raise ValueError("stale passive observation; refuse next GPU child")
    def finish(self):
        stop_ns=time.monotonic_ns();errors=[];audit={}
        if self.proc is None:errors.append("collector not launched")
        else:
            if self.proc.poll() is not None:errors.append("collector exited before session end")
            try:self.stop.touch(exist_ok=False)
            except OSError as exc:errors.append(repr(exc))
            try:self.proc.wait(timeout=3.)
            except subprocess.TimeoutExpired:
                errors.append("collector stop timeout")
                try:self.proc.kill()
                except ProcessLookupError:pass
                try:self.proc.wait(timeout=2.)
                except subprocess.TimeoutExpired:errors.append("collector remains unreaped")
            if self.proc.poll()!=0:errors.append("collector nonzero or unobserved exit")
        if not errors and self.ready_ns is not None:
            try:audit=audit_capture(self.capture,self.boot_id,self.ready_ns,stop_ns)
            except (OSError,ValueError) as exc:errors.append(repr(exc))
        else:
            if self.ready_ns is None:errors.append("collector never ready")
        result=dict(self.record,stop_requested_ns=stop_ns,
            collector_pid=None if self.proc is None else self.proc.pid,
            collector_returncode=None if self.proc is None else self.proc.poll(),
            errors=errors,host_observation_complete=False)
        result.update(audit)
        write_atomic(self.root/"finish.json",result)
        if errors:raise ValueError("passive observation incomplete; inspect "+str(self.root))

@contextlib.contextmanager
def passive_observation(a,campaign_sha):
    root=getattr(a,"gfx803_observer_root",None);head=getattr(a,"gfx803_observer_head",None)
    if (root is None)!=(head is None):raise ValueError("paired gfx803 observer checkout and commit required")
    if root is None:
        yield;return
    seconds=getattr(a,"gfx803_observer_seconds",3600)
    if type(seconds) is not int or not 10<=seconds<=3600:
        raise ValueError("bounded observer session, 10 to 3600 seconds")
    source=pinned_source(root,head)
    o=PassiveObserver(a.output/"runtime",source,head,campaign_sha,seconds)
    try:
        o.await_ready();a._gfx803_observer=o
        yield
    finally:
        primary=sys.exc_info()[1]
        a._gfx803_observer=None
        try:o.finish()
        except Exception as exc:
            if primary is None:raise
            if hasattr(primary,"add_note"):primary.add_note("passive observer: "+repr(exc))

def observation_summary(root,campaign_sha):
    out=[]
    for p in sorted((root/"runtime").glob("observer_*/start.json")):
        start=json.loads(p.read_bytes())
        if start.get("campaign_sha256")!=campaign_sha or p.parent.name!="observer_"+start.get("session_id",""):
            raise ValueError("observer campaign identity")
        finish=p.with_name("finish.json")
        q=json.loads(finish.read_bytes()) if finish.exists() else None
        if q is not None and any(q.get(k)!=v for k,v in start.items()):
            raise ValueError("observer finish identity")
        out.append(dict(start=start,finish=q,scope="passive host capture, not physical recovery"))
    return out
