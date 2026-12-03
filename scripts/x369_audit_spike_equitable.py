"""Matched independent source vs equitable replay on the same physical word.
Run each arm in a separate bounded native child. No simulator, no live
teacher and no inference of physical competence from replay. Compare both
actual motor words and event features; a small error is not exact equality.
"""
import argparse,json,math,time
from pathlib import Path
import torch
from scripts.x369_plato_local import pinned,digest
from scripts.x369_flybody_b0 import publish
from scripts.x369_spike_motor import SpikeMotor
from scripts.train_lila_dense_gpu_smoke import assert_gpu

def main():
    p=argparse.ArgumentParser();p.add_argument("arm",choices=("full","equitable","compare"))
    for k in ("manifest","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--manifest-sha",required=True);p.add_argument("--soft-seconds",type=float,default=75.)
    p.add_argument("--full",type=Path);p.add_argument("--full-sha")
    p.add_argument("--equitable",type=Path);p.add_argument("--equitable-sha")
    a=p.parse_args();started=time.monotonic()
    if digest(a.manifest)!=a.manifest_sha or not 0<a.soft_seconds<=85:raise ValueError("registered replay")
    s=json.loads(a.manifest.read_bytes());base=a.manifest.parent
    if s["schema"]!="x369.spike-equitable-replay.v1":raise ValueError("replay schema")
    if a.arm=="compare":
        if not all((a.full,a.full_sha,a.equitable,a.equitable_sha)):raise ValueError("two pinned independent receipts")
        if digest(a.full)!=a.full_sha or digest(a.equitable)!=a.equitable_sha:raise ValueError("receipt bytes")
        f=json.loads(a.full.read_bytes());q=json.loads(a.equitable.read_bytes())
        for r,arm in ((f,"full"),(q,"equitable")):
            if (r["schema"]!="x369.spike-equitable-arm.v1" or r["arm"]!=arm or r["manifest_sha"]!=a.manifest_sha
                    or r["complete"] is not True or r["episode_id"]!=s["episode_id"]):raise ValueError("same completed word")
        if q["quotient_sha"]!=s["equitable"]["sha256"] or f["quotient_sha"] is not None or f["ticks"]!=q["ticks"]:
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
    eq=None
    if a.arm=="equitable":eq=dict(path=str(pinned(base,s["equitable"])),sha256=s["equitable"]["sha256"])
    assert_gpu();torch.cuda.reset_peak_memory_stats()
    motor=SpikeMotor(mp.parent,m,cp,"cuda:0",equitable=eq)
    ticks=[];keys=[];commands=[]
    for i,v in enumerate(r):
        if time.monotonic()-started>=a.soft_seconds:raise TimeoutError("unpaid complete replay")
        if motor.state["tick"]!=v["tick"]:raise ValueError("same carried boundary")
        ticks.append(v["tick"]);keys.append(motor.enc.key.cpu().tolist());commands.append(motor.command())
        if i+1<len(r):motor.advance(v["observation"],v["next_tick"],started+a.soft_seconds)
        if i%8==0:
            elapsed=max(time.monotonic()-started,1e-9)
            print(json.dumps(dict(done=i+1,total=len(r),rate=(i+1)/elapsed,eta_seconds=(len(r)-i-1)*elapsed/(i+1))),flush=True)
    torch.cuda.synchronize()
    result=dict(schema="x369.spike-equitable-arm.v1",manifest_sha=a.manifest_sha,arm=a.arm,
        episode_id=ep["id"],ticks=ticks,keys=keys,commands=commands,complete=True,
        quotient_sha=motor.quotient_sha,nodes=motor.e.n,edges=len(motor.e.w),edge_actions=motor.work,
        dtype=str(motor.e.w.dtype),seconds=time.monotonic()-started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        floating_point_certified=False)
    publish(a.output,result)
if __name__=="__main__":main()
