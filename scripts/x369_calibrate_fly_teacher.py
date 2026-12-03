"""Native frozen-core body port calibration, separate from symbolic training.
One bounded expert episode per optimizer step, exclusive checkpoints.
Offline command replay is NOT competent physical closed-loop control.
"""
import argparse,json,math,time
from pathlib import Path
import torch
from scripts.x369_plato_local import pinned,digest,atomic_save
from scripts.x369_run_connectome_maze import open_compact_core
from scripts.train_lila_dense_gpu_smoke import assert_gpu
from models.x369_fly_student import FlyTeacher,teacher_calibration_objective

def load_words(base,spec):
    bank=json.loads(pinned(base,spec).read_bytes());seen=set();families={}
    if not bank:raise ValueError("body word bank")
    for e in bank:
        r=e["records"];split=e["split"]
        if (not e["family"] or not e["id"] or e["id"] in seen or split not in ("train","dev","heldout")
                or not 0<len(r)<=256 or any(v["split"]!=split or v["episode_id"]!=e["id"] or v["step"]!=i
                   or (i and (r[i-1]["terminal"] or r[i-1]["next_observation"]!=v["observation"])) for i,v in enumerate(r))):
            raise ValueError("contiguous attributed body word")
        seen.add(e["id"])
        if families.setdefault(e["family"],split)!=split:raise ValueError("body family leakage")
    return bank

@torch.no_grad()
def replay(model,records,*,recipient=False):
    state=model.core.reset();ref=model.core.B;errors=[]
    for r in records:
        obs=ref.new_tensor(r["observation"])[None,:]
        target=ref.new_tensor(r.get("teacher_command",r["command"]))[None,:]
        if target.shape!=(1,2) or not torch.isfinite(target).all() or bool((target.abs()>1).any()):
            raise ValueError("body command target")
        state,command=(model.body_step(obs,state) if recipient else model.step(obs,state))
        errors.append(float((command-target).abs().mean()))
    return dict(command_mae=sum(errors)/len(errors),steps=len(errors),
                physical_rollout=False,live_teacher=False)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("init","train","evaluate"))
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--manifest-sha",required=True)
    p.add_argument("--previous",type=Path);p.add_argument("--previous-sha")
    p.add_argument("--index",type=int);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();start=time.monotonic()
    if digest(a.manifest)!=a.manifest_sha:raise ValueError("manifest bytes")
    s=json.loads(a.manifest.read_bytes());base=a.manifest.parent
    if (s["schema"]!="x369.fly-calibration.v1" or s["compact"].get("require_port_anchor") is not True
            or type(s["seed"])is not int or type(s["sensor_dim"])is not int or s["sensor_dim"]<1
            or not math.isfinite(s["lr"]) or s["lr"]<=0):raise ValueError("calibration policy")
    if (a.previous is None)!=(a.previous_sha is None) or (a.action=="init")!=(a.previous is None):
        raise ValueError("checkpoint chain")
    bank=load_words(base,s["bank"]);schedule=s["schedule"]
    if not schedule or any(type(i)is not int or not 0<=i<len(bank) or bank[i]["split"]!="train" for i in schedule):
        raise ValueError("train schedule")
    assert_gpu();torch.manual_seed(s["seed"]);dev=torch.device("cuda:0")
    core=open_compact_core(s["compact"],base,dev)
    teacher=FlyTeacher(core,s["sensor_dim"]).eval()
    opt=torch.optim.AdamW([v for v in teacher.parameters() if v.requires_grad],lr=s["lr"])
    rev=0
    if a.previous is not None:
        if digest(a.previous)!=a.previous_sha:raise ValueError("parent bytes")
        cp=torch.load(a.previous,map_location="cpu",weights_only=True)
        if cp["schema"]!="x369.fly-calibration.checkpoint.v1" or cp["manifest_sha"]!=a.manifest_sha:
            raise ValueError("checkpoint identity")
        teacher.load_state_dict(cp["teacher"],strict=True);rev=cp["revision"]
        if a.action=="train":opt.load_state_dict(cp["optimizer"])
    if a.action=="evaluate":
        if rev!=len(schedule) or a.index is None or not 0<=a.index<len(bank) or bank[a.index]["split"] not in ("dev","heldout"):
            raise ValueError("frozen calibration evaluation")
        r=replay(teacher,bank[a.index]["records"])
        r.update(schema="x369.fly-calibration.replay.v1",checkpoint_sha=a.previous_sha,
                 split=bank[a.index]["split"],index=a.index,manifest_sha=a.manifest_sha)
        with a.output.open("x") as f:json.dump(r,f,allow_nan=False,indent=2)
    else:
        r=dict(initialized=True)
        if a.action=="train":
            if not 0<=rev<len(schedule):raise ValueError("schedule complete")
            opt.zero_grad(set_to_none=True)
            loss=teacher_calibration_objective(teacher,bank[schedule[rev]]["records"])
            if not torch.isfinite(loss):raise ValueError("nonfinite calibration")
            loss.backward();torch.nn.utils.clip_grad_norm_([v for v in teacher.parameters() if v.requires_grad],1.,error_if_nonfinite=True)
            opt.step();rev+=1;r=dict(loss=float(loss.detach()),index=schedule[rev-1])
        atomic_save(a.output,dict(schema="x369.fly-calibration.checkpoint.v1",
            manifest_sha=a.manifest_sha,parent_sha=a.previous_sha,revision=rev,complete=rev==len(schedule),
            hot_sha=s["compact"]["hot"]["sha256"],sensor_dim=s["sensor_dim"],teacher=teacher.state_dict(),
            optimizer=opt.state_dict(),result=r,physical_competence_certified=False))
    print(json.dumps(dict(revision=rev,seconds=time.monotonic()-start,output_sha=digest(a.output)),allow_nan=False),flush=True)
if __name__=="__main__":main()
