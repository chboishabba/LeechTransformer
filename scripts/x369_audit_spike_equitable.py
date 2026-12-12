"""Matched independent source vs equitable replay on the same physical word.
Run each arm in a separate bounded native child. No simulator, no live
teacher and no inference of physical competence from replay. Compare both
actual motor words and event features; a small error is not exact equality.
"""
import argparse,json,math,time,subprocess,sys
from pathlib import Path
import torch
from scripts.x369_plato_local import pinned,digest
from scripts.x369_flybody_b0 import publish
from scripts.x369_spike_motor import SpikeMotor,SpikeRefinementRequired
from scripts.train_lila_dense_gpu_smoke import assert_gpu


def ladder(a,s,base):
    """Dev-only candidate selection. Each finer cut starts from reset.
    No invented fine state and no use of held-out trajectories to select.
    Separate process per candidate, bounded by 90 seconds.
    """
    cuts=s["cuts"]
    if not 1<=len(cuts)<=8 or len({v["sha256"] for v in cuts})!=len(cuts):
        raise ValueError("bounded distinct registered cuts")
    bank=json.loads(pinned(base,s["word"]).read_bytes())
    matches=[e for e in bank if e["id"]==s["episode_id"]]
    if len(matches)!=1 or matches[0]["split"]!="dev":raise ValueError("dev-only ladder")
    limits=s["selection"]
    for key in ("max_key_error","max_command_error"):
        if not math.isfinite(limits[key]) or limits[key]<0:raise ValueError("registered tolerance")
    if not 0<limits["max_peak_ratio"]<=1 or not 0<limits["max_work_ratio"]<=1:
        raise ValueError("registered resource gates")
    if a.output.exists():raise ValueError("exclusive selection receipt")
    d=a.output.with_name(a.output.stem+".arms");d.mkdir(exist_ok=True)
    def child(arm,index=0):
        path=d/("full.json" if arm=="full" else f"cut-{index:02d}.json")
        if not path.exists():
            cmd=[sys.executable,"-m","scripts.x369_audit_spike_equitable",arm,
                "--manifest",str(a.manifest.resolve()),"--manifest-sha",a.manifest_sha,
                "--soft-seconds",str(min(a.soft_seconds,70.)),"--output",str(path.resolve()),"--cut-index",str(index)]
            try:subprocess.run(cmd,check=True,timeout=90)
            except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as e:
                return None,dict(arm=arm,index=index,status=type(e).__name__)
        r=json.loads(path.read_bytes())
        if (r["schema"]!="x369.spike-equitable-arm.v1" or r["manifest_sha"]!=a.manifest_sha
                or r["episode_id"]!=s["episode_id"] or r["arm"]!=arm
                or r["quotient_sha"]!=(cuts[index]["sha256"] if arm=="cut" else None)):
            raise ValueError("same registered replay arm")
        return r,dict(arm=arm,index=index,sha256=digest(path),path=str(path.resolve()))
    f,full_receipt=child("full")
    if f is None or not f["complete"]:
        publish(a.output,dict(schema="x369.spike-cut-selection.v1",manifest_sha=a.manifest_sha,
            status="unpaid_full_reference",full=full_receipt,selected=None));return
    attempts=[];selected=None
    for i,ref in enumerate(cuts):
        r,receipt=child("cut",i)
        if r is None:attempts.append(receipt);continue
        if not r["complete"]:
            receipt.update(status="refinement_required",refinement=r["refinement_required"]);attempts.append(receipt);continue
        if r["ticks"]!=f["ticks"]:raise ValueError("same decision word")
        def error(k):
            x=torch.tensor(f[k],dtype=torch.float64);y=torch.tensor(r[k],dtype=torch.float64)
            if x.shape!=y.shape or not bool(torch.isfinite(x).all() and torch.isfinite(y).all()):raise ValueError("finite readout")
            return float((x-y).abs().max())
        ke,ce=error("keys"),error("commands")
        peak=r["peak_allocated_bytes"]/max(1,f["peak_allocated_bytes"])
        work=r["edge_actions"]/max(1,f["edge_actions"])
        ok=ke<=limits["max_key_error"] and ce<=limits["max_command_error"] and peak<=limits["max_peak_ratio"] and work<=limits["max_work_ratio"]
        receipt.update(status="admitted_dev" if ok else "resource_or_readout_refusal",
            max_key_error=ke,max_command_error=ce,peak_ratio=peak,work_ratio=work,
            seconds=r["seconds"],nodes=r["nodes"],max_voltage_radius=r["max_voltage_radius"])
        attempts.append(receipt)
        if ok:selected=dict(index=i,cut_sha=ref["sha256"],receipt_sha=receipt["sha256"]);break
    publish(a.output,dict(schema="x369.spike-cut-selection.v1",manifest_sha=a.manifest_sha,
        status="selected_dev" if selected else "retain_full",full=full_receipt,attempts=attempts,selected=selected,
        floating_point_certified=False,physical_competence_certified=False))

def main():
    p=argparse.ArgumentParser();p.add_argument("arm",choices=("full","equitable","cut","adaptive","compare","ladder"))
    for k in ("manifest","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--manifest-sha",required=True);p.add_argument("--soft-seconds",type=float,default=75.)
    p.add_argument("--full",type=Path);p.add_argument("--full-sha")
    p.add_argument("--equitable",type=Path);p.add_argument("--equitable-sha")
    p.add_argument("--cut-index",type=int,default=0);p.add_argument("--candidate-arm",choices=("equitable","cut"),default="equitable")
    a=p.parse_args();started=time.monotonic()
    if digest(a.manifest)!=a.manifest_sha or not 0<a.soft_seconds<=85:raise ValueError("registered replay")
    s=json.loads(a.manifest.read_bytes());base=a.manifest.parent
    if s["schema"]!="x369.spike-equitable-replay.v1":raise ValueError("replay schema")
    if a.arm=="ladder":
        ladder(a,s,base);return
    if a.arm=="compare":
        if not all((a.full,a.full_sha,a.equitable,a.equitable_sha)):raise ValueError("two pinned independent receipts")
        if digest(a.full)!=a.full_sha or digest(a.equitable)!=a.equitable_sha:raise ValueError("receipt bytes")
        f=json.loads(a.full.read_bytes());q=json.loads(a.equitable.read_bytes())
        for r,arm in ((f,"full"),(q,a.candidate_arm)):
            if (r["schema"]!="x369.spike-equitable-arm.v1" or r["arm"]!=arm or r["manifest_sha"]!=a.manifest_sha
                    or r["complete"] is not True or r["episode_id"]!=s["episode_id"]):raise ValueError("same completed word")
        if q["quotient_sha"]!=(s["equitable"] if a.candidate_arm=="equitable" else s["cuts"][a.cut_index])["sha256"] or f["quotient_sha"] is not None or f["ticks"]!=q["ticks"]:
            raise ValueError("same complete boundaries")
        def compare(k):
            x=torch.tensor(f[k],dtype=torch.float64);y=torch.tensor(q[k],dtype=torch.float64)
            if x.shape!=y.shape or not bool(torch.isfinite(x).all() and torch.isfinite(y).all()):raise ValueError("finite same output")
            err=(x-y).abs();return float(err.max()),bool(torch.equal(x,y))
        keyerr,keyexact=compare("keys");cmd,cmdexact=compare("commands")
        result=dict(schema="x369.spike-equitable-comparison.v1",manifest_sha=a.manifest_sha,
            full_sha=a.full_sha,equitable_sha=a.equitable_sha,max_key_error=keyerr,max_command_error=cmd,
            exact_key_words=keyexact,exact_command_words=cmdexact,
            nodes=[f["nodes"],q["nodes"]],edges=[f["edges"],q["edges"]],
            edge_actions=[f["edge_actions"],q["edge_actions"]],seconds=[f["seconds"],q["seconds"]],
            peak_allocated_bytes=[f["peak_allocated_bytes"],q["peak_allocated_bytes"]],
            peak_reserved_bytes=[f["peak_reserved_bytes"],q["peak_reserved_bytes"]],
            dtype=[f["dtype"],q["dtype"]],physical_competence_certified=False,
            floating_point_certified=False)
        publish(a.output,result);print(json.dumps(result),flush=True);return
    mp=pinned(base,s["motor_manifest"]);m=json.loads(mp.read_bytes())
    cp=torch.load(pinned(base,s["motor_checkpoint"]),map_location="cpu",weights_only=True,mmap=True)
    if cp["schema"]!="x369.spike-motor.checkpoint.v1" or cp["manifest_sha"]!=s["motor_manifest"]["sha256"]:
        raise ValueError("same calibrated readout")
    if cp["model_sha"]!=m["model"]["sha256"] or cp["population_sha"]!=m["population"]["sha256"]:
        raise ValueError("same registered source")
    bank=json.loads(pinned(base,s["word"]).read_bytes())
    matches=[e for e in bank if e["id"]==s["episode_id"]]
    if len(matches)!=1:raise ValueError("unique physical word")
    ep=matches[0];r=ep["records"]
    if (ep.get("physical_chart_sha")!=m["physical_chart_sha"] or not 3<=len(r)<=256 or r[0]["tick"]!=0
            or any(v["step"]!=i or v["phase"]!="post_observation_pre_action" or v["tick_seconds"]!=cp["tick_seconds"]
                or v["next_tick"]!=v["tick"]+m["substeps"] or len(v["observation"])!=len(m["sensor_names"])
                or any(not math.isfinite(x) or abs(x)>1 for x in v["observation"])
                or (i and (r[i-1]["terminal"] or r[i-1]["next_tick"]!=v["tick"] or r[i-1]["next_observation"]!=v["observation"]))
                for i,v in enumerate(r))):raise ValueError("same causal physical chart")
    eq=None;cut=None;adaptive=[]
    if a.arm=="equitable":eq=dict(path=str(pinned(base,s["equitable"])),sha256=s["equitable"]["sha256"])
    if a.arm in ("cut","adaptive"):
        if not 0<=a.cut_index<len(s["cuts"]):raise ValueError("registered cut index")
        ref=s["cuts"][a.cut_index];cut=dict(path=str(pinned(base,ref)),sha256=ref["sha256"])
    if a.arm=="adaptive":
        adaptive=[dict(path=str(pinned(base,r)),sha256=r["sha256"]) for r in s["cuts"][a.cut_index+1:]]
        if not adaptive:raise ValueError("registered nested cut ladder")
    assert_gpu();torch.cuda.reset_peak_memory_stats()
    motor=SpikeMotor(mp.parent,m,cp,"cuda:0",equitable=eq,defect_cut=cut,guard_mv=s.get("guard_mv",0.),adaptive_cuts=adaptive,history_bytes=s.get("history_bytes",64*1024*1024))
    ticks=[];keys=[];commands=[];refusal=None
    for i,v in enumerate(r):
        if time.monotonic()-started>=a.soft_seconds:raise TimeoutError("unpaid complete replay")
        if motor.state["tick"]!=v["tick"]:raise ValueError("same carried boundary")
        ticks.append(v["tick"]);keys.append(motor.enc.key.cpu().tolist());commands.append(motor.command())
        if i+1<len(r):
            try:motor.advance(v["observation"],v["next_tick"],started+a.soft_seconds)
            except SpikeRefinementRequired as e:
                refusal=dict(tick=e.tick,addresses=e.addresses,detail=e.receipt);break
        if i%8==0:
            elapsed=max(time.monotonic()-started,1e-9)
            print(json.dumps(dict(done=i+1,total=len(r),rate=(i+1)/elapsed,eta_seconds=(len(r)-i-1)*elapsed/(i+1))),flush=True)
    torch.cuda.synchronize()
    result=dict(schema="x369.spike-equitable-arm.v1",manifest_sha=a.manifest_sha,arm=a.arm,
        episode_id=ep["id"],ticks=ticks,keys=keys,commands=commands,complete=refusal is None,refinement_required=refusal,cut_index=a.cut_index if a.arm=="cut" else None,
        quotient_sha=motor.quotient_sha,initial_cut_sha=cut["sha256"] if cut is not None else None,
        local_promotions=motor.promotions,history_bytes=motor.history.bytes if motor.history is not None else 0,nodes=motor.e.n,edges=len(motor.e.w),edge_actions=motor.work,
        defect_edges=len(motor.shadow.defect.w) if motor.defect_cut else 0,
        max_voltage_radius=motor.max_voltage_radius,max_synaptic_radius=motor.max_synaptic_radius,
        dtype=str(motor.e.w.dtype),seconds=time.monotonic()-started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        floating_point_certified=False)
    publish(a.output,result)
if __name__=="__main__":main()
