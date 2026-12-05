"""Detached spike teacher labels on the same student-experienced word.
Reuse calibrated readout and strict-past source join; no CNS or expert
intervenes in the original physical execution. Only train keys exported.
"""
import argparse,json,time
from pathlib import Path
import torch
from scripts.x369_plato_local import pinned,digest,atomic_save,progress
from scripts.x369_flybody_b0 import publish
from scripts.train_lila_dense_gpu_smoke import assert_gpu
from scripts.x369_spike_motor import model_inputs,episode_features,predict

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    for k in ("manifest","output","key-output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--manifest-sha",required=True);a=p.parse_args();start=time.monotonic()
    if digest(a.manifest)!=a.manifest_sha:raise ValueError("manifest bytes")
    s=json.loads(a.manifest.read_bytes());base=a.manifest.parent
    if s["schema"]!="x369.spike-body-targets.v1":raise ValueError("target manifest")
    mp=pinned(base,s["motor_manifest"]);m=json.loads(mp.read_bytes())
    cp=torch.load(pinned(base,s["motor_checkpoint"]),map_location="cpu",weights_only=True,mmap=True)
    if (m["schema"]!="x369.spike-motor.v1" or cp["schema"]!="x369.spike-motor.checkpoint.v1"
            or cp["manifest_sha"]!=s["motor_manifest"]["sha256"] or cp["model_sha"]!=m["model"]["sha256"]
            or cp["population_sha"]!=m["population"]["sha256"] or cp["physical_chart_sha"]!=m["physical_chart_sha"]
            or cp["taus"]!=m["taus"] or cp["substeps"]!=m["substeps"]):
        raise ValueError("same frozen motor chart")
    assert_gpu();device="cuda:0"
    model,graph,pop,order,mode=model_inputs(mp.parent,m);pop=pop.to(device)
    if cp["physical_model"]!=mode or cp["tick_seconds"]!=model["lif"]["dt"]:raise ValueError("same source lane")
    # Source refs owned by the calibration manifest; event refs by this manifest.
    bank=json.loads(pinned(base,s["bank"]).read_bytes())
    ids={e["id"] for e in bank if e["split"]=="train"}
    specs={q["episode_id"]:q for q in s["episodes"]}
    if (not ids or len(specs)!=len(s["episodes"]) or set(specs)!=ids
            or any(q["word"]["sha256"]!=s["bank"]["sha256"] for q in specs.values())):
        raise ValueError("exact train word coverage")
    total=sum(len(e["records"]) for e in bank if e["split"]=="train")
    if not 0<total<=4096 or len({e["id"] for e in bank})!=len(bank):raise ValueError("bounded unique word bank")
    families=dict(cp["families"]);layouts=dict(cp["layouts"])
    for e in bank:
        if (e["split"] not in ("train","dev","heldout") or e.get("physical_chart_sha")!=m["physical_chart_sha"]
                or not e.get("layout") or families.setdefault(e["family"],e["split"])!=e["split"]
                or layouts.setdefault(e["layout"],e["split"])!=e["split"]):raise ValueError("motor calibration split identity")
    w,mu,scale=[cp[k].to(device) for k in ("w","mu","scale")]
    if not all(bool(torch.isfinite(v).all()) for v in (w,mu,scale)) or not bool((scale>0).all()):
        raise ValueError("finite motor chart")
    n=0;rows=[]
    for e in bank:
        if e["split"]!="train":continue
        x=episode_features(base,m,model,mode,pop,specs[e["id"]],e,device)
        y=predict(w,(x-mu)/scale).clamp(-1,1).cpu()
        for r,b in zip(e["records"],y):
            r["teacher_command"]=b.tolist();r["teacher_revision"]=s["motor_checkpoint"]["sha256"]
        rows.append(dict(id=e["id"],keys=x.float().cpu()))
        n+=len(x);progress(start,n,total)
    if a.output==a.key_output or a.output.exists() or a.key_output.exists():raise ValueError("exclusive outputs")
    publish(a.output,bank)
    atomic_save(a.key_output,dict(schema="x369.fly-timed-geometry-keys.v1",
        bank_sha=digest(a.output),input_bank_sha=s["bank"]["sha256"],manifest_sha=a.manifest_sha,
        signal_kind="simulated_spikes",cns_revision=m["model"]["sha256"],
        clock_revision=model["clock_revision"],port_revision=model["port_revision"],
        lag_decisions=0,rows=rows,geometry_only=True,teacher_revision=s["motor_checkpoint"]["sha256"],
        physical_competence_certified=False))
    print(json.dumps(dict(bank_sha=digest(a.output),keys_sha=digest(a.key_output),steps=n)),flush=True)
if __name__=="__main__":main()
