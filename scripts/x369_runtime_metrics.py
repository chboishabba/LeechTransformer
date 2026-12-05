"""Read-only runtime evidence helpers; no optimizer or model mutation.
Linux GPU telemetry is device-wide and optional; missing sensors are not zero.
"""
import math,time,statistics,threading
from pathlib import Path

def quality_metrics(logits,target):
    import torch
    original=logits.detach().reshape(-1,logits.shape[-1])
    z=original if original.dtype in (torch.float32,torch.float64) else original.float()
    y=target.reshape(-1)
    if len(y)!=len(z) or len(y)==0 or not bool(torch.isfinite(z).all()):
        raise ValueError("finite aligned token logits")
    logp=z.log_softmax(-1)
    confidence=logp.max(-1).values.exp()
    correct=original.argmax(-1)==y
    top5=(z.topk(min(5,z.shape[-1]),dim=-1).indices==y[:,None]).any(-1)
    bins=(confidence*10).long().clamp(0,9)
    # Fixed ten bins, bounded by the evaluated shard; no atomics or
    # extra network forwards. Aggregate sufficient statistics, not ECEs.
    mask=bins[:,None]==torch.arange(10,device=z.device)[None,:]
    counts=mask.sum(0);hits=(mask&correct[:,None]).sum(0)
    sums=(confidence[:,None].double()*mask).sum(0)
    # One small host transfer, not a scalar read per bin.
    packed=torch.cat((top5.sum().double().reshape(1),counts.double(),hits.double(),sums)).cpu().tolist()
    return dict(top5_correct=int(packed[0]),calibration_count=[int(v) for v in packed[1:11]],
        calibration_correct=[int(v) for v in packed[11:21]],calibration_confidence_sum=packed[21:31])

def quality_join(parts):
    n=sum(p["target_tokens"] for p in parts)
    if n<=0:raise ValueError("nonempty quality coverage")
    def aggregate(key):
        if any(len(p[key])!=10 for p in parts):raise ValueError("ten calibration bins")
        return [sum(p[key][j] for p in parts) for j in range(10)]
    count=aggregate("calibration_count");hit=aggregate("calibration_correct")
    conf=aggregate("calibration_confidence_sum");top5=sum(p["top5_correct"] for p in parts)
    if (sum(count)!=n or sum(hit)!=sum(p["top1_correct"] for p in parts)
            or not 0<=top5<=n or any(not 0<=h<=c or not math.isfinite(v) or not 0<=v<=c+1e-6 for c,h,v in zip(count,hit,conf))):
        raise ValueError("quality coverage")
    return dict(top5_correct=top5,top5_accuracy=top5/n,calibration_count=count,
        calibration_correct=hit,calibration_confidence_sum=conf,
        expected_calibration_error=sum(abs(h-v) for h,v in zip(hit,conf))/n,
        mean_top1_confidence=sum(conf)/n)

def distribution(values):
    if not values:return None
    v=sorted(values)
    def quantile(p):return v[math.ceil(p*len(v))-1]
    return dict(count=len(v),mean=statistics.fmean(v),p50=quantile(.5),p95=quantile(.95),p99=quantile(.99),max=v[-1])

class DecodeClock:
    """Host-observed greedy decision times, after existing scalar read.
    No added device synchronization; EOS is a decision, not a text token.
    Starts after model load, before prompt execution.
    """
    def __init__(self):self.start=time.perf_counter();self.times=[];self.emitted=[]
    def decision(self,emitted):
        t=time.perf_counter()-self.start;self.times.append(t)
        if emitted:self.emitted.append(t)
    def receipt(self):
        v=self.emitted
        return dict(time_to_first_token_seconds=v[0] if v else None,
            time_to_first_decision_seconds=self.times[0] if self.times else None,
            emitted_intertoken_seconds=distribution([b-a for a,b in zip(v,v[1:])]),
            emitted_tokens=len(v),decision_count=len(self.times),
            scope="host-observed token decisions, includes prompt forward and existing synchronization; excludes model load and tokenizer")

def read_int(p):
    try:return int(p.read_text().strip())
    except (OSError,ValueError):return None

class ChildMonitor:
    """Low-rate Linux child RSS/HWM and optional unique AMD card telemetry.
    Device power is NOT isolated child energy. Integral covers sampled span
    only; no extrapolation to unobserved endpoints. Missing reads stay null.
    """
    def __init__(self,pid,interval=.5,sysroot=Path("/sys/class/drm"),procroot=Path("/proc")):
        self.pid=pid;self.interval=interval;self.procroot=Path(procroot)
        self.stop_event=threading.Event();self.rss=[];self.hwm=[];self.power=[];self.busy=[]
        cards=[p for p in sorted(Path(sysroot).glob("card*")) if p.name[4:].isdigit()
            and read_int_hex(p/"device/vendor")==0x1002]
        self.device=cards[0] if len(cards)==1 else None
        self.power_path=None
        if self.device is not None:
            hwmon=self.device/"device/hwmon"
            paths=sorted(hwmon.glob("hwmon*/power1_average"))
            # Polaris exposes instantaneous PPT rather than average power.
            # Preserve unique-card and unique-sensor admission; never guess
            # between ambiguous hardware-averaged channels.
            if not paths:paths=sorted(hwmon.glob("hwmon*/power1_input"))
            if len(paths)==1:self.power_path=paths[0]
        self.thread=threading.Thread(target=self.run,daemon=True)
    def sample(self):
        try:
            for line in (self.procroot/str(self.pid)/"status").read_text().splitlines():
                k,_,v=line.partition(":")
                if k in ("VmRSS","VmHWM"):
                    n=int(v.split()[0])*1024
                    (self.rss if k=="VmRSS" else self.hwm).append(n)
        except (OSError,ValueError,IndexError):pass
        if self.device is not None:
            q=read_int(self.device/"device/gpu_busy_percent")
            if q is not None and 0<=q<=100:self.busy.append(q)
        if self.power_path is not None:
            p=read_int(self.power_path)
            if p is not None and p>=0:self.power.append((time.monotonic(),p/1e6))
    def run(self):
        while not self.stop_event.is_set():
            self.sample()
            if self.stop_event.wait(self.interval):break
    def start(self):self.thread.start()
    def finish(self):
        self.stop_event.set();self.thread.join(timeout=1.0)
        if self.thread.is_alive():
            # Do not read lists concurrently with a blocked sysfs sample.
            return dict(sample_interval_seconds=self.interval,
                observation_complete=False,monitor_join_timeout=True,
                energy_full_interval_measured=False,process_energy_attributed=False)
        span=self.power[-1][0]-self.power[0][0] if len(self.power)>1 else 0.
        energy=sum((b[0]-a[0])*(a[1]+b[1])/2 for a,b in zip(self.power,self.power[1:])) if span else None
        return dict(sample_interval_seconds=self.interval,observation_complete=True,
            child_rss_peak_sampled_bytes=max(self.rss,default=None),
            child_hwm_peak_observed_bytes=max(self.hwm,default=None),rss_samples=len(self.rss),
            device=None if self.device is None else str(self.device),
            power_sensor=None if self.power_path is None else str(self.power_path),
            power_sensor_kind=None if self.power_path is None else (
                "hardware_average" if self.power_path.name=="power1_average" else "instantaneous_input"),
            device_power_integration="trapezoidal_sampled_span",
            device_power_samples=len(self.power),device_power_sampled_span_seconds=span,
            device_power_mean_watts=energy/span if span else None,
            device_energy_sampled_estimate_joules=energy,
            gpu_busy_mean_percent=statistics.fmean(self.busy) if self.busy else None,
            gpu_busy_samples=len(self.busy),process_energy_attributed=False,
            descendant_ram_included=False,energy_full_interval_measured=False)

def read_int_hex(p):
    try:return int(p.read_text().strip(),16)
    except (OSError,ValueError):return None


def evaluation_plan(spec,base):
    """Pinned read-only retention/competence cohorts, never heldout tuning.
    Same tokenizer. A cohort name is an operator registration, not proof
    of semantic validity or historical training independence.
    """
    import re,json
    from scripts.gfx803_moe_gpu_gate import file_sha256 as sha
    ref=spec.get("evaluation_plan")
    if ref is None:return None
    p=(Path(base)/ref["path"]).resolve(strict=True)
    if sha(p)!=ref["sha256"]:raise ValueError("evaluation plan identity")
    m=json.loads(p.read_bytes())
    if m["schema"]!="x369.runtime-evaluation-plan.v1" or m["tokenizer_sha256"]!=spec["tokenizer"]["sha256"]:
        raise ValueError("same registered tokenizer")
    domains={};tasks={}
    def pin(r):
        q=(p.parent/r["path"]).resolve(strict=True)
        if sha(q)!=r["sha256"]:raise ValueError("cohort bytes")
        return q
    for v in m.get("retention",[]):
        name=v["name"]
        if not isinstance(name,str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,48}",name) or name in domains:
            raise ValueError("unique safe cohort name")
        pr=pin(v["provenance"]);q=json.loads(pr.read_bytes())
        if (q["schema"] not in ("x369.local-token-windows.v1","x369.legacy-tinystories-windows.v1")
                or q["tokenizer_sha256"]!=m["tokenizer_sha256"]
                or q["array_sha256"]["development"]!=v["array"]["sha256"]
                or not 1<=q["counts"]["development"]<=4096):
            raise ValueError("registered development provenance")
        array=pin(v["array"])
        domains[name]=dict(path=array,sha256=v["array"]["sha256"],rows=q["counts"]["development"],
            length=q["length"],vocab=q["vocab"],provenance_sha256=v["provenance"]["sha256"])
    for v in m.get("competence",[]):
        name=v["name"]
        if (not isinstance(name,str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,48}",name)
                or name in tasks or v["reviewed"] is not True or not 2<=v["max_symbols"]<=256):
            raise ValueError("registered reviewed task cohort")
        bank=pin(v["bank"])
        from scripts.x369_capture_reverse_keys import read_bank
        rows=read_bank(bank,v["vocab"],v["max_symbols"])
        dev=[x for x in rows if x["split"]=="dev"]
        if not 1<=len(dev)<=4096:raise ValueError("bounded development tasks")
        tasks[name]=dict(path=bank,sha256=v["bank"]["sha256"],rows=dev,
            vocab=v["vocab"],max_symbols=v["max_symbols"])
    if not domains and not tasks:raise ValueError("nonempty evaluation plan")
    return dict(sha256=ref["sha256"],retention=domains,competence=tasks)

def retention_delta(points):
    """Signed forgetting relative to initial and best previously observed
    checkpoint, on exactly the same fixed domain cohort."""
    if not points:return []
    base=points[0];best=base["ce_nats"];best_acc=base["top1_accuracy"];out=[]
    for p in points:
        if p["identity"]["ids_sha256"]!=base["identity"]["ids_sha256"] or p["target_tokens"]!=base["target_tokens"]:
            raise ValueError("same retention cohort")
        ce=p["ce_nats"];acc=p["top1_accuracy"]
        out.append(dict(step=p["identity"]["step"],ce_nats=ce,perplexity=math.exp(ce),
            top1_accuracy=acc,ce_change_from_first=ce-base["ce_nats"],
            ce_forgetting_from_best_prior=max(0.,ce-best),
            top1_drop_from_first=base["top1_accuracy"]-acc,
            top1_forgetting_from_best_prior=max(0.,best_acc-acc)))
        best=min(best,ce);best_acc=max(best_acc,acc)
    return out
