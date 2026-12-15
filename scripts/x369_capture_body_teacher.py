"""Offline target acquisition from the actual frozen calibrated E8CNS.
Never run LILA simultaneously. Capture teacher action and state after
the current observation and before consuming next observation. Retain
original experienced body commands; no teacher intervention in physics.
"""
import argparse,json,os,time
from pathlib import Path
import torch
from scripts.x369_plato_local import pinned,digest,atomic_save,progress
from scripts.train_lila_dense_gpu_smoke import assert_gpu
from scripts.x369_run_connectome_maze import open_compact_core
from scripts.x369_calibrate_fly_teacher import load_words
from models.x369_fly_student import FlyTeacher

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    for k in ("manifest","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--key-output",type=Path);p.add_argument("--evaluate-split",choices=("dev","heldout"))
    p.add_argument("--manifest-sha",required=True);a=p.parse_args()
    if digest(a.manifest)!=a.manifest_sha:raise ValueError("manifest")
    s=json.loads(a.manifest.read_bytes());base=a.manifest.parent
    if s["schema"]!="x369.body-targets.v1" or s["compact"].get("require_port_anchor") is not True:
        raise ValueError("target acquisition scope")
    if (a.evaluate_split is None)!=(a.key_output is not None):raise ValueError("train keys vs independent evaluator-only targets")
    bank=load_words(base,s["bank"]);tr=[e for e in bank if e["split"]==(a.evaluate_split or "train")]
    if a.evaluate_split:bank=tr
    if not tr or sum(len(e["records"]) for e in tr)>s["max_steps"] or not 0<s["max_steps"]<=4096:
        raise ValueError("bounded train target bank")
    assert_gpu();device=torch.device("cuda:0")
    core=open_compact_core(s["compact"],base,device)
    cp=torch.load(pinned(base,s["calibration"]),map_location="cpu",weights_only=True)
    if (cp["schema"]!="x369.fly-calibration.checkpoint.v1" or cp["complete"] is not True
            or cp["hot_sha"]!=s["compact"]["hot"]["sha256"]):raise ValueError("calibration identity")
    teacher=FlyTeacher(core,cp["sensor_dim"]).eval();teacher.load_state_dict(cp["teacher"],strict=True)
    revision=s["calibration"]["sha256"];rows=[];start=time.monotonic();n=0
    for e in tr:
        state=teacher.reset();keys=[]
        for r in e["records"]:
            x=core.B.new_tensor(r["observation"])[None,:]
            if x.shape!=(1,cp["sensor_dim"]) or not torch.isfinite(x).all() or bool((x.abs()>1).any()):
                raise ValueError("declared local body observation")
            state,a0=teacher.step(x,state)
            r["teacher_command"]=a0[0].cpu().tolist();r["teacher_revision"]=revision
            if a.key_output is not None:keys.append(state[:,0].cpu())
        if keys:rows.append(dict(id=e["id"],keys=torch.stack(keys)))
        n+=len(e["records"])
        progress(start,n,sum(len(q["records"]) for q in tr))
    # Publish the enriched bank and bind exact bytes in the key packet.
    # A failure between two immutable publications is an orphan, not
    # a complete receipt; rerun with new output names after inspection.
    if a.output==a.key_output or a.output.exists() or (a.key_output is not None and a.key_output.exists()):raise ValueError("exclusive outputs")
    tmp=a.output.with_name(a.output.name+".partial")
    with tmp.open("x") as f:
        json.dump(bank,f,allow_nan=False,indent=2);f.flush();os.fsync(f.fileno())
    os.link(tmp,a.output);tmp.unlink()
    if a.key_output is not None:atomic_save(a.key_output,dict(schema="x369.fly-geometry-keys.v1",
        bank_sha=digest(a.output),input_bank_sha=s["bank"]["sha256"],teacher_revision=revision,
        rows=rows,physical_competence_certified=False))
    print(json.dumps(dict(bank_sha=digest(a.output),keys_sha=None if a.key_output is None else digest(a.key_output),split=a.evaluate_split or "train",steps=n)),flush=True)
if __name__=="__main__":main()
