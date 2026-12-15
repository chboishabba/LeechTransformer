"""Read-only display-active evidence for the existing supervised packed runner.

No service mutation, reset, alternative lease or claim of scanout/recovery.
A KWin DRM graphics-engine counter is a conservative activity proxy.
Unsupported counters, ambiguous clients and gaps refuse qualification.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import stat
import time
from scripts.x369_packed_display_plan import (
    QUEUE_POLICY,OBSERVER_HEAD,WINDOWS,require,sha,git,exact_tree,runtime_identity,
    validate_packet_extent,credit_mode,
)

def require_new_host_gate(r):
    passed={s["name"] for s in r["steps"] if s["status"]=="PASS"}
    require({"packed-queue-policy","resident-fence-policy","credit-batch-functional","x369-integer-carrier-policy"}<=passed
            and r.get("x369_integer_spirv") is True,
            "new exact packed queue/fence host acceptance required")
    require({"gpu_dashi_fourier_resident.py","gpu_dashi_x369_resident.py",
        "gpu_vulkan_dispatcher.py","native_fourier/src/bin/x369_corpus.rs",
        "native_fourier/src/x369_credit_batch.rs","gpu_dashi_shader_build.py",
        "tests/test_x369_integer_spirv.py"}<=set(r["owners"]),
        "complete packed execution owner identity")

def query(*args):
    return subprocess.check_output(args,text=True,timeout=2).strip()

def engine_rows(text,device):
    fields={}
    for line in text.splitlines():
        if ":" in line:
            k,v=line.split(":",1);fields[k.strip()]=v.strip()
    if fields.get("drm-pdev")!=device or fields.get("drm-driver")!="amdgpu":
        return None
    client=fields.get("drm-client-id","")
    value=fields.get("drm-engine-gfx","")
    m=re.fullmatch(r"(\d+) ns",value)
    if not client.isdecimal() or m is None:return None
    return client,int(m.group(1))

KWIN_HELPER=Path("/usr/local/libexec/x369-kwin-fdinfo")
KWIN_HELPER_SOURCE=Path(__file__).with_name("x369_kwin_fdinfo_helper.py")

def validate_counter_reply(q,pid,generation,device,uid):
    require(isinstance(q,dict) and q.get("schema")=="x369.kwin-counter-read.v1"
        and q.get("pid")==pid and q.get("generation")==generation and q.get("device")==device
        and type(q.get("uid")) is int and q["uid"]==uid and isinstance(q.get("counters"),dict),
        "privileged KWin counter identity mismatch")
    require(all(isinstance(k,str) and re.fullmatch(r"[0-9]+",k) and type(v) is int and v>=0
        for k,v in q["counters"].items()),"invalid privileged KWin counter values")
    return q["counters"]

def privileged_counters(pid,generation,device):
    require(os.getuid()!=0 and os.geteuid()==os.getuid(),"normal user required")
    for p in (KWIN_HELPER,*KWIN_HELPER.parents):
        require(not p.is_symlink(),"symlink in installed KWin helper path")
        try:s=p.stat()
        except FileNotFoundError as exc:
            raise ValueError("KWin fdinfo access denied; install pinned read-only helper") from exc
        require(s.st_uid==0 and not s.st_mode&0o022,"KWin helper path ownership")
    mode=KWIN_HELPER.stat().st_mode
    require(stat.S_ISREG(mode) and not mode&(stat.S_ISUID|stat.S_ISGID)
        and sha(KWIN_HELPER)==sha(KWIN_HELPER_SOURCE),"installed helper differs from pinned source")
    try:
        raw=subprocess.check_output(["/usr/bin/sudo","-n","--",str(KWIN_HELPER),
            pid,generation,device],text=True,timeout=2,stderr=subprocess.PIPE)
    except (OSError,subprocess.SubprocessError) as exc:
        raise ValueError("KWin counter helper refused; authenticate sudo in operator terminal") from exc
    return validate_counter_reply(json.loads(raw),pid,generation,device,os.getuid())

def direct_counters(p,device):
    counters={}
    for fd in (p/"fdinfo").iterdir():
        try:row=engine_rows(fd.read_text(),device)
        except FileNotFoundError:continue
        if row is not None:
            k,n=row;counters[k]=max(counters.get(k,0),n)
    return counters

def snapshot(device,proc=Path("/proc")):
    require(query("systemctl","show","display-manager.service","--property=ActiveState","--value")=="active",
            "display manager is not active")
    sessions=[]
    for row in query("loginctl","list-sessions","--no-legend","--no-pager").splitlines():
        sid=row.split()[0]
        attrs=dict(line.split("=",1) for line in query("loginctl","show-session",sid,
            "-p","Active","-p","Type","-p","User","-p","Remote").splitlines() if "=" in line)
        if attrs=={"Active":"yes","Type":"wayland","User":str(os.getuid()),"Remote":"no"}:
            sessions.append(sid)
    require(len(sessions)==1,"one active local operator Wayland session required")
    clients=[]
    for p in proc.iterdir():
        if not p.name.isdecimal():continue
        try:
            if (p/"comm").read_text().strip()!="kwin_wayland":continue
            uid=next(x for x in (p/"status").read_text().splitlines() if x.startswith("Uid:")).split()[1]
            if uid!=str(os.getuid()):continue
            generation=(p/"stat").read_text().rsplit(")",1)[1].split()[19]
            reader="direct"
            try:counters=direct_counters(p,device)
            except PermissionError:
                require(proc==Path("/proc"),"fixture fdinfo access denied")
                counters=privileged_counters(p.name,generation,device)
                reader="sudo:"+sha(KWIN_HELPER_SOURCE)
            if counters:clients.append((p.name,generation,counters,reader))
        except (FileNotFoundError,ProcessLookupError,PermissionError):continue
    require(len(clients)==1,"observable KWin graphics-engine client required")
    pid,generation,counters,reader=clients[0]
    return dict(session=sessions[0],pid=pid,generation=generation,device=device,
        counters=counters,counter_reader=reader,monotonic_ns=time.monotonic_ns())

def delta(a,b):
    require(all(a[k]==b[k] for k in ("session","pid","generation","device")) and
        a.get("counter_reader","direct")==b.get("counter_reader","direct") and
        set(a["counters"])==set(b["counters"]) and b["monotonic_ns"]>=a["monotonic_ns"],
        "desktop owner changed or clock reversed")
    require(all(b["counters"][k]>=v for k,v in a["counters"].items()),
        "desktop graphics counter reversed")
    return sum(b["counters"][k]-v for k,v in a["counters"].items())

class DisplayProgress:
    def __init__(self,device,output,*,sampler=snapshot):
        self.device=device;self.output=output;self.sampler=sampler
        self.rows=[];self.last=None;self.last_movement=None;self.during=False
    def take(self,phase):
        row=self.sampler(self.device)
        change=0 if self.last is None else delta(self.last,row)
        self.rows.append(dict(phase=phase,delta_gfx_ns=change,**row))
        if change:self.last_movement=row["monotonic_ns"]
        if phase=="during" and change:self.during=True
        self.last=row
        return change
    def before(self):
        self.take("before")
        end=time.monotonic()+5
        while time.monotonic()<end:
            time.sleep(.25)
            if self.take("before"):return
        raise ValueError("no positive pre-run KWin graphics activity")
    def poll(self):
        previous=self.last["monotonic_ns"]
        self.take("during")
        # An idle desktop is not a driver fault. Require continuous sample
        # coverage and positive observed activity across the actual run;
        # do not invent a required animation rate.
        require(self.last["monotonic_ns"]-previous<=5_000_000_000,
            "KWin graphics observation gap")
    def finish(self):
        from scripts.x369_device_lease import write_atomic
        after=False
        end=time.monotonic()+5
        try:
            while time.monotonic()<end:
                if self.take("after"):after=True;break
                time.sleep(.25)
            require(self.during and after,"positive during and post-run KWin activity required")
        finally:
            write_atomic(self.output/"display-progress.json",dict(schema="x369.display-progress.v1",
                device=self.device,samples=self.rows,positive_during=self.during,positive_after=after,
                scanout_verified=False,physical_retirement_certified=False))
        return dict(positive_during=self.during,positive_after=after)

def loaded_runtime(handles,runtime):
    # Actual mapping and actual selected family, before the first submission.
    from gpu_vulkan_dispatcher import vk
    driver=Path(runtime["driver"]).resolve(strict=True)
    maps=[]
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts=line.split(None,5)
        if len(parts)==6 and parts[5].startswith("/") and "libvulkan_radeon.so" in parts[5]:
            require(not parts[5].endswith(" (deleted)"),"deleted mapped RADV")
            maps.append(Path(parts[5]).resolve(strict=True))
    require(maps and set(maps)=={driver} and sha(driver)==runtime["driver_sha256"],
            "actual mapped RADV differs from registration")
    from scripts.x369_nix_radv_runtime import loaded_identity
    closure=loaded_identity(runtime,driver_required=True)
    q=vk.vkGetPhysicalDeviceQueueFamilyProperties(handles.physical_device)[handles.queue_family_index]
    require(q.queueCount>0 and (q.queueFlags & vk.VK_QUEUE_GRAPHICS_BIT) and
            (q.queueFlags & vk.VK_QUEUE_COMPUTE_BIT),"actual graphics+compute family required")
    return dict(driver=str(driver),driver_sha256=sha(driver),queue_family=handles.queue_family_index,
        graphics_compute_verified=True,nix_closure_verified=True,closure_mappings=closure)

def duration_disposition(minutes,active_seconds,cursor,max_windows):
    import math
    require(type(minutes) is int and minutes in (5,10,30) and
        type(active_seconds) in (int,float) and math.isfinite(active_seconds) and active_seconds>=0 and
        type(cursor) is int and type(max_windows) is int and 0<cursor<=max_windows,
        "bounded campaign duration and cursor")
    completed=active_seconds>=minutes*60
    require(completed or cursor==max_windows,"campaign stopped without duration or source limit")
    return dict(duration_completed=completed,
        stop_reason="duration_budget" if completed else "source_prefix_limit")

def generation_scope(a,local,source_head,cp):
    """Only a checkpoint from the current independently observed credit return."""
    schema,_,_,_=credit_mode(a)
    prior=cp.parent.parent
    receipt=prior/"display-accepted.json"
    q=json.loads(receipt.read_bytes())
    diag=prior/"credit-diagnostic.json";v=json.loads(diag.read_bytes())
    require(q["schema"]=="x369.packed-display-accepted.v1" and
        q["source_head"]==source_head and q["core_head"]==a.core_head and
        q["prepared_sha256"]==a.generation_prepared_sha256 and q["boot_id"]==local.boot_id and
        q["lease_sha256"]==sha(local.state) and q["diagnostic_sha256"]==sha(diag) and
        q["display_sha256"]==sha(prior/"display-progress.json") and
        q["runtime_sha256"]==sha(prior/"display-runtime.json") and
        q["observer_finish_sha256"]==sha(prior/"runtime"/("observer_"+q["observer_id"])/"finish.json") and
        q["checkpoint_sha256"]==v["checkpoint_sha256"]==a.generation_checkpoint_sha256==sha(cp) and
        cp==(prior/"checkpoint"/v["checkpoint"]).resolve(strict=True) and
        cp.is_relative_to(prior/"checkpoint") and v["full_table_parity"] is True and
        v["native_device_execution"] is True and q["table_sha256"]==sha(prior/"gpu-credit.u32") and
        v.get("credit_packet_schema","x369.credit-batch.v2")==schema,
        "generation requires actual currently observed native credit checkpoint")
    scope=dict(minutes=0,kind="generation",credit_prior=str(prior),credit_acceptance_sha256=sha(receipt),
        checkpoint_sha256=sha(cp),prompt=list(a.generation_prompt),steps=a.generation_steps)
    if schema!="x369.credit-batch.v2":scope["credit_objective"]=schema
    return scope

def generation_bridge(a,local,source_head,prior,credit_digest,prepared_sha256=None):
    """Generation is a separately observed read-only checkpoint consumer.
    Permit its exact return between training profiles without treating an
    arbitrary intervening GPU job as an accepted credit predecessor.
    """
    path=getattr(a,"credit_campaign_generation_prior",None)
    pin=getattr(a,"credit_campaign_generation_prior_sha256",None)
    if path is None:
        require(pin is None,"paired generation bridge")
        return None
    path=path.resolve(strict=True)
    f=path/"display-generation-accepted.json"
    require(sha(f)==pin,"exact generation bridge receipt")
    q=json.loads(f.read_bytes())
    diag=path/"generation-diagnostic.json";v=json.loads(diag.read_bytes())
    require(q["schema"]=="x369.packed-display-generation-accepted.v1" and
        q["source_head"]==source_head and q["core_head"]==a.core_head and
        q["prepared_sha256"]==(prepared_sha256 or a.credit_prepared_sha256) and q["boot_id"]==local.boot_id and
        q["lease_sha256"]==sha(local.state) and q["credit_prior"]==str(prior) and
        q["credit_acceptance_sha256"]==credit_digest and q["diagnostic_sha256"]==sha(diag) and
        q["checkpoint_sha256"]==v["checkpoint_sha256"] and
        v["native_device_execution"] is True and v["output_parity"] is True and v["history_parity"] is True and
        q["display_sha256"]==sha(path/"display-progress.json") and
        q["runtime_sha256"]==sha(path/"display-runtime.json") and
        q["observer_finish_sha256"]==sha(path/"runtime"/("observer_"+q["observer_id"])/"finish.json"),
        "current observed generation must consume the same accepted credit")
    return dict(path=str(path),sha256=pin,checkpoint_sha256=q["checkpoint_sha256"])

def verify_source_append(a,prior_prepared_sha256,cursor):
    """Exact byte-prefix and original occurrence lineage admission.

    The existing reviewed window producer checks the original asset and
    occurrence keys. This gate reopens both prepared sources and checks
    their exact bytes, not just cumulative histogram equality. It does
    not prove unknown near-duplicate independence.
    """
    from types import SimpleNamespace
    from scripts.x369_resident_supervised_acceptance import credit_source
    old_root=getattr(a,"credit_campaign_prior_prepared",None)
    if prior_prepared_sha256==a.credit_prepared_sha256:
        require(old_root is None,"unnecessary append source")
        return None
    require(old_root is not None,"changed prepared source requires original pinned predecessor")
    old_root=old_root.resolve(strict=True)
    old,old_stream=credit_source(SimpleNamespace(credit_prepared=old_root,
        credit_prepared_sha256=prior_prepared_sha256,credit_windows=cursor))
    new,new_stream=credit_source(a)
    lineage=new.get("source_append")
    require(isinstance(lineage,dict) and lineage.get("prior_provenance_sha256")==old["source_provenance_sha256"] and
        lineage.get("prior_manifest_sha256")==old["manifest_sha256"] and
        lineage.get("retained_occurrence_index") is True and lineage.get("original_eval_arrays_unchanged") is True,
        "reviewed original occurrence append lineage required")
    for key in ("architecture","vocab","tokenizer_sha256","episode_steps","reset_policy","objective",
                "axis_names","evidence_ablation","source_admission","alignment_supplied"):
        require(old.get(key)==new.get(key),"append changed source contract: "+key)
    old_n=old["splits"]["train"]["windows"];new_n=new["splits"]["train"]["windows"]
    require(cursor<=old_n<new_n and new_n<=1_000_000,"strictly extended original training source")
    # Holdout bytes remain frozen; overlap diagnostics may legitimately
    # change when new train micro-windows are acquired.
    for split in ("development","heldout"):
        for base,manifest in ((old_root,old),(a.credit_prepared,new)):
            require(sha(base/(split+".tokens"))==manifest["splits"][split]["sha256"],
                "append evaluation split byte identity")
        require(old["splits"][split]["sha256"]==new["splits"][split]["sha256"],
            "append changed evaluation stream")
    with old_stream.open("rb") as x,new_stream.open("rb") as y:
        require(x.readline(4096).split()==[b"X369PARALLEL2",str(old["vocab"]).encode(),b"384",str(old_n).encode()]
            and y.readline(4096).split()==[b"X369PARALLEL2",str(new["vocab"]).encode(),b"384",str(new_n).encode()],
            "append original stream header")
        for _ in range(old_n):
            line=x.readline(4096)
            require(line.endswith(b"\n") and line==y.readline(4096),"append original row changed")
        require(not x.read(1),"append original trailing bytes")
        for _ in range(new_n-old_n):
            require(y.readline(4096).endswith(b"\n"),"append missing new source row")
        require(not y.read(1),"append new trailing bytes")
    require(sha(old_stream)==old["splits"]["train"]["sha256"] and
            sha(new_stream)==new["splits"]["train"]["sha256"],"append source changed during comparison")
    return dict(prior_prepared=str(old_root),prior_prepared_sha256=prior_prepared_sha256,
        old_train_sha256=old["splits"]["train"]["sha256"],new_train_sha256=new["splits"]["train"]["sha256"],
        old_windows=old_n,new_windows=new_n,old_training_identity=old["training_identity"],
        new_training_identity=new["training_identity"],known_occurrence_prefix_preserved=True,
        unknown_near_duplicate_independence=False)

def campaign_scope(a,local,source_head):
    """Successive measured scopes, with an immutable prior cumulative prefix.
    No automatic retry, epoch replay or promotion of incomplete diagnostics."""
    schema,rows,_,_=credit_mode(a)
    minutes=getattr(a,"credit_campaign_minutes",None)
    prior=getattr(a,"credit_campaign_prior",None)
    digest=getattr(a,"credit_campaign_prior_sha256",None)
    if minutes is None:
        require(prior is None and digest is None and a.credit_windows==WINDOWS and
            getattr(a,"credit_campaign_generation_prior",None) is None and
            getattr(a,"credit_campaign_prior_prepared",None) is None,
            "first qualification is exactly credit256")
        scope=dict(minutes=0,start=0,max_windows=WINDOWS,first_end=WINDOWS,prior=None)
        if schema!="x369.credit-batch.v2":scope["credit_objective"]=schema
        return scope
    require(minutes in (5,10,30) and prior is not None and digest is not None,
        "explicit fixed campaign and accepted predecessor")
    prior=prior.resolve(strict=True);receipt=prior/"display-accepted.json"
    require(sha(receipt)==digest,"exact previous accepted display receipt")
    p=json.loads(receipt.read_bytes())
    bridge=generation_bridge(a,local,source_head,prior,digest,p["prepared_sha256"])
    q=json.loads((prior/"credit-diagnostic.json").read_bytes())
    display=json.loads((prior/"display-progress.json").read_bytes())
    expected={5:0,10:5,30:10}[minutes]
    cp=(prior/"checkpoint"/q["checkpoint"]).resolve(strict=True)
    table=prior/"gpu-credit.u32"
    require(p["schema"]=="x369.packed-display-accepted.v1" and p["campaign_minutes"]==expected and
        p["source_head"]==source_head and p["core_head"]==a.core_head and
        p["prepared_sha256"]==q["prepared_sha256"] and p["boot_id"]==local.boot_id and
        (p["lease_sha256"]==sha(local.state) if bridge is None else bridge["checkpoint_sha256"]==p["checkpoint_sha256"]) and
        p["diagnostic_sha256"]==sha(prior/"credit-diagnostic.json") and
        p["display_sha256"]==sha(prior/"display-progress.json") and
        p["runtime_sha256"]==sha(prior/"display-runtime.json") and
        p["observer_finish_sha256"]==sha(prior/"runtime"/("observer_"+p["observer_id"])/"finish.json") and
        p["checkpoint_sha256"]==q["checkpoint_sha256"]==sha(cp) and cp.is_relative_to(prior/"checkpoint") and
        p["table_sha256"]==q["table_sha256"]==sha(table) and table.stat().st_size==4*7*rows and
        q.get("credit_packet_schema","x369.credit-batch.v2")==schema and
        q["native_device_execution"] is True and q["full_table_parity"] is True and
        display["positive_during"] is True and display["positive_after"] is True and
        type(p["windows"]) is int and p["windows"]==q["windows"] and WINDOWS<=p["windows"]<a.credit_windows,
        "previous duration, original cumulative prefix and current observed lease required")
    if expected:
        outcome=duration_disposition(expected,q["active_seconds"],q["windows"],q["max_windows"])
        require(outcome["duration_completed"] is True and q["duration_completed"] is True
            and p["duration_completed"] is True,"preceding full training duration not achieved")
    start=p["windows"]
    append=verify_source_append(a,p["prepared_sha256"],start)
    scope=dict(minutes=minutes,start=start,max_windows=a.credit_windows,
        first_end=min(start+WINDOWS,a.credit_windows),prior=str(prior),
        prior_acceptance_sha256=digest,prior_table_sha256=p["table_sha256"],generation_bridge=bridge)
    if append is not None:scope["source_append"]=append
    if schema!="x369.credit-batch.v2":scope["credit_objective"]=schema
    return scope

def validate_execution(a,core,d,r,root):
    from scripts import x369_device_lease as lease
    from scripts.x369_gfx803_observer import pinned_source
    from scripts.x369_resident_supervised_acceptance import credit_source,generation_source
    require_new_host_gate(r)
    path=a.display_candidate.resolve(strict=True)
    require(not a.display_candidate.is_symlink() and sha(path)==a.display_candidate_sha256,
        "exact reviewed candidate bytes")
    p=json.loads(path.read_bytes())
    current=git(root,"rev-parse","HEAD");exact_tree(root,current);exact_tree(core,a.core_head)
    generation=a.generation_prepared is not None
    runtime=p["runtime"];local=lease.local_lease();state=local.check_current_cold_boot()
    if generation:
        manifest,stream,cp=generation_source(a)
        work=generation_scope(a,local,current,cp)
        prepared=a.generation_prepared_sha256;shader=r["generation_spv_sha256"]
    else:
        manifest,stream=credit_source(a)
        work=campaign_scope(a,local,current)
        prepared=a.credit_prepared_sha256;shader=r["credit_spv_sha256"]
    require(p["schema"]=="x369.packed-display-candidate.v2" and p["source_head"]==current
        and p["core_head"]==a.core_head and p["preflight_sha256"]==a.preflight_sha256
        and p["prepared_sha256"]==prepared and p["training_identity"]==manifest["training_identity"]
        and p["workload"]==work
        and (p["requested_steps"]==work["steps"] if generation else p["windows"]==work["first_end"]-work["start"])
        and p["queue_policy"]==QUEUE_POLICY
        and p["device"]==local.device and p["boot_id"]==local.boot_id and p["lease_sha256"]==sha(local.state)
        and p["lease_status"]==state["status"]=="complete"
        and p["observer_head"]==a.gfx803_observer_head==OBSERVER_HEAD
        and p["observer_sha256"]==hashlib.sha256(pinned_source(a.gfx803_observer_root,OBSERVER_HEAD)).hexdigest()
        and p["shader_sha256"]==shader and p["binary_sha256"]==sha(d/"rust"/"release"/"x369_corpus")
        and p["display_manager"]=="active" and p["gpu_run_admitted"] is False
        and p["device_created"] is False and p["gpu_executed"] is False,
        "packed candidate source, runtime, lease or workload mismatch")
    require(runtime_identity(runtime["icd"],runtime["driver"],runtime["driver_sha256"],os.environ)==runtime,
            "current exact isolated ICD/RADV identity")
    packet=path.parent/"dispatch.json"
    require(sha(packet)==p["packet_sha256"],"registered dispatch bytes")
    if generation:
        q=json.loads(packet.read_bytes())
        require(q["schema"]=="x369.generation.v1" and q["steps"]==work["steps"] and
            sha(path.parent/"oracle.json")==p["oracle_sha256"],"registered generation dispatch and oracle")
    else:validate_packet_extent(json.loads(packet.read_bytes()),p["windows"],schema=credit_mode(a)[0])
    require(os.environ.get("X369_REQUIRE_HEADLESS")!="1","explicit headless policy cannot be overridden")
    live=snapshot(local.device)
    delta(p["display_client"],live)  # same compositor/client lifetime, read-only
    return p

def wait_observed(process,monitor,observer,timeout):
    deadline=time.monotonic()+timeout
    while True:
        rc=process.poll()
        if rc is not None:return rc
        left=deadline-time.monotonic()
        if left<=0:raise subprocess.TimeoutExpired(process.args,timeout)
        observer.admit(0)
        monitor.poll()
        try:return process.wait(timeout=min(.5,left))
        except subprocess.TimeoutExpired:pass

def publish_acceptance(a,p,pid,observer_id):
    from scripts import x369_device_lease as lease
    local=lease.local_lease()
    if p["workload"].get("kind")=="generation":
        return publish_generation_acceptance(a,p,pid,observer_id,local,lease)
    q=json.loads((a.output/"credit-diagnostic.json").read_bytes())
    display=json.loads((a.output/"display-progress.json").read_bytes())
    cp=(a.output/"checkpoint"/q["checkpoint"]).resolve(strict=True)
    require(cp.is_relative_to(a.output/"checkpoint") and sha(cp)==q["checkpoint_sha256"] and
        sha(a.output/"gpu-credit.u32")==q["table_sha256"] and q["native_device_execution"] is True and
        q["full_table_parity"] is True and q["source_head"]==p["core_head"] and
        q.get("credit_packet_schema","x369.credit-batch.v2")==credit_mode(a)[0] and
        q["prepared_sha256"]==p["prepared_sha256"] and
        (p["workload"]["minutes"]!=0 or q["windows"]==WINDOWS) and
        p["workload"]["start"]<q["windows"]<=p["workload"]["max_windows"] and
        q.get("campaign_minutes",0)==p["workload"]["minutes"] and
        q.get("prior_windows",0)==p["workload"]["start"] and
        display["positive_during"] is True and display["positive_after"] is True,
        "actual original checkpoint/table and independent display evidence")
    runtime_path=a.output/"display-runtime.json";runtime=json.loads(runtime_path.read_bytes())
    require(runtime["graphics_compute_verified"] is True and runtime["driver_sha256"]==p["runtime"]["driver_sha256"] and
        runtime["driver"]==p["runtime"]["driver"],"actual display runtime identity")
    observer_path=a.output/"runtime"/("observer_"+observer_id)/"finish.json"
    observation=json.loads(observer_path.read_bytes())
    require(observation["session_id"]==observer_id and observation["boot_id"]==local.boot_id
        and observation["host_observation_complete"] is True and not observation["errors"],
        "completed independent host observation")
    minutes=p["workload"]["minutes"]
    duration_completed=None
    if minutes:
        outcome=duration_disposition(minutes,q["active_seconds"],q["windows"],p["workload"]["max_windows"])
        require(q["max_windows"]==p["workload"]["max_windows"] and
            q["duration_completed"] is outcome["duration_completed"] and q["stop_reason"]==outcome["stop_reason"],
            "actual measured duration disposition")
        duration_completed=outcome["duration_completed"]
    with local.lock():
        state=local.read();j=state["kernel_observation"]
        require(state["status"]=="complete" and state["exit_returncode"]==0 and state["pid"]==pid and
            j["complete"] is True and not j["fault_lines"] and j["observer_session_id"]==observer_id,
            "actual independent observed process return")
        lease.write_atomic(a.output/"display-accepted.json",dict(schema="x369.packed-display-accepted.v1",
            candidate_sha256=a.display_candidate_sha256,source_head=p["source_head"],core_head=p["core_head"],
            prepared_sha256=p["prepared_sha256"],lease_sha256=sha(local.state),boot_id=local.boot_id,
            diagnostic_sha256=sha(a.output/"credit-diagnostic.json"),
            display_sha256=sha(a.output/"display-progress.json"),runtime_sha256=sha(runtime_path),checkpoint_sha256=q["checkpoint_sha256"],
            table_sha256=q["table_sha256"],windows=q["windows"],campaign_minutes=minutes,
            duration_completed=duration_completed,observer_id=observer_id,observer_finish_sha256=sha(observer_path),
            physical_retirement_certified=False))


def publish_generation_acceptance(a,p,pid,observer_id,local,lease):
    w=p["workload"];out=a.output
    diag=out/"generation-diagnostic.json";q=json.loads(diag.read_bytes())
    display=out/"display-progress.json";v=json.loads(display.read_bytes())
    runtime=out/"display-runtime.json";x=json.loads(runtime.read_bytes())
    observer=out/"runtime"/("observer_"+observer_id)/"finish.json";o=json.loads(observer.read_bytes())
    require(q["source_head"]==p["core_head"] and q["prepared_sha256"]==p["prepared_sha256"] and
        q["checkpoint_sha256"]==w["checkpoint_sha256"]==sha(a.generation_checkpoint) and
        q["packet_sha256"]==p["packet_sha256"] and q["oracle_sha256"]==p["oracle_sha256"] and
        q["native_device_execution"] is True and q["output_parity"] is True and q["history_parity"] is True and
        q["prompt"]==w["prompt"] and q["requested_steps"]==w["steps"] and
        v["positive_during"] is True and v["positive_after"] is True and
        x["graphics_compute_verified"] is True and x["driver_sha256"]==p["runtime"]["driver_sha256"] and
        x["driver"]==p["runtime"]["driver"] and o["session_id"]==observer_id and o["boot_id"]==local.boot_id and
        o["host_observation_complete"] is True and not o["errors"],
        "actual generation parity and observed runtime required")
    with local.lock():
        state=local.read();j=state["kernel_observation"]
        require(state["status"]=="complete" and state["exit_returncode"]==0 and state["pid"]==pid and
            j["complete"] is True and not j["fault_lines"] and j["observer_session_id"]==observer_id,
            "actual independently observed generation return")
        lease.write_atomic(out/"display-generation-accepted.json",dict(
            schema="x369.packed-display-generation-accepted.v1",candidate_sha256=a.display_candidate_sha256,
            source_head=p["source_head"],core_head=p["core_head"],prepared_sha256=p["prepared_sha256"],
            lease_sha256=sha(local.state),boot_id=local.boot_id,credit_prior=w["credit_prior"],
            credit_acceptance_sha256=w["credit_acceptance_sha256"],checkpoint_sha256=w["checkpoint_sha256"],
            diagnostic_sha256=sha(diag),display_sha256=sha(display),runtime_sha256=sha(runtime),
            observer_id=observer_id,observer_finish_sha256=sha(observer),generated_tokens=q["generated_tokens"],
            invalid_readout_stop=q["invalid_readout_stop"],physical_retirement_certified=False))
