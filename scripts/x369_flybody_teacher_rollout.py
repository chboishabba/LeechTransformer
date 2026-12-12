"""Independent free physical rollout of a calibrated compact CNS.
No expert action substitution, LILA, or global position in the policy.
Same B0 cue and local proxy as scripted and student comparators.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from scripts.x369_plato_local import digest
from scripts.x369_run_connectome_maze import open_compact_core
from scripts.train_lila_dense_gpu_smoke import assert_gpu
from scripts.x369_flybody_b0 import build,publish
from models.x369_fly_student import FlyTeacher

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    for k in ("manifest","checkpoint","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--manifest-sha",required=True);p.add_argument("--checkpoint-sha",required=True)
    p.add_argument("--episode",required=True);p.add_argument("--family",required=True)
    p.add_argument("--split",choices=("dev","heldout"),required=True);p.add_argument("--seed",type=int,required=True)
    p.add_argument("--cue",nargs=2,type=float,required=True);p.add_argument("--steps",type=int,default=32)
    p.add_argument("--substeps",type=int,default=100);p.add_argument("--sensor-scale",type=float,default=2.)
    p.add_argument("--soft-seconds",type=float,default=75.);a=p.parse_args();start=time.monotonic()
    if (digest(a.manifest)!=a.manifest_sha or digest(a.checkpoint)!=a.checkpoint_sha
            or not 1<=a.steps<=256 or not 1<=a.substeps<=1000 or not 0<a.soft_seconds<=90):
        raise ValueError("pinned body rollout")
    s=json.loads(a.manifest.read_bytes());cp=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    if (s["schema"]!="x369.fly-calibration.v1" or cp["schema"]!="x369.fly-calibration.checkpoint.v1"
            or cp["manifest_sha"]!=a.manifest_sha or cp["complete"] is not True
            or cp["hot_sha"]!=s["compact"]["hot"]["sha256"]
            or s["compact"].get("require_port_anchor") is not True):raise ValueError("frozen calibrated CNS")
    assert_gpu();core=open_compact_core(s["compact"],a.manifest.parent,"cuda:0")
    teacher=FlyTeacher(core,cp["sensor_dim"]).eval();teacher.load_state_dict(cp["teacher"],strict=True);del cp
    body,evaluator,names=build(a.seed,a.substeps,a.cue,a.sensor_scale)
    if len(names)!=teacher.input_map.in_features or s.get("sensor_names")!=names or s.get("sensor_scale")!=a.sensor_scale:
        raise ValueError("pinned local sensor chart")
    state=teacher.reset();obs=body.observe();positions=[evaluator().tolist()];records=[]
    for i in range(a.steps):
        if time.monotonic()-start>=a.soft_seconds:raise TimeoutError("unpaid partial body episode")
        state,command=teacher.step(core.B.new_tensor(obs)[None,:],state)
        cmd=command[0].cpu().tolist();tick=body.tick;nxt=body.step(cmd)
        positions.append(evaluator().tolist())
        records.append(dict(episode_id=a.episode,step=i,split=a.split,
            observation=obs.tolist(),command=cmd,next_observation=nxt.tolist(),
            teacher_state=state[:,0].cpu().tolist(),teacher_revision=a.checkpoint_sha,
            tick=tick,next_tick=body.tick,tick_seconds=body.tick_seconds,
            phase="post_observation_pre_action",terminal=i==a.steps-1))
        obs=nxt
    publish(a.output,[dict(id=a.episode,family=a.family,split=a.split,records=records)])
    xyz=np.asarray(positions)
    publish(a.output.with_suffix(".metrics.json"),dict(episode=a.episode,split=a.split,
        teacher_sha=a.checkpoint_sha,seed=a.seed,cue=a.cue,sensor_names=names,
        path_length_mm=float(np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum()),
        displacement_mm=(xyz[-1]-xyz[0]).tolist(),thorax_path_mm=positions,
        command_mae=float(np.abs(np.asarray([r["command"] for r in records])-a.cue).mean()),
        seconds=time.monotonic()-start,live_lila=False,physical_rollout=True,
        navigation_certified=False))
if __name__=="__main__":main()
