"""Actual frozen student-controlled flat-ground rollout, separate from expert.
Uses the same FlyBody plant and local sensor geometry as B0. Only the
student controls the body. No teacher, ground truth pose or future input
in policy. Scripted cues specify tasks, not demonstrated navigation.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from scripts.x369_plato_local import digest,pinned
from scripts.x369_flybody_b0 import build,publish
from scripts.x369_fly_transfer_campaign import open_student,SCHEMA
from scripts.x369_flygym_body_port import collect_body

def main():
    p=argparse.ArgumentParser()
    for k in ("manifest","checkpoint","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--manifest-sha",required=True);p.add_argument("--checkpoint-sha",required=True)
    p.add_argument("--episode",required=True);p.add_argument("--family",required=True)
    p.add_argument("--split",choices=("train","dev","heldout"),required=True);p.add_argument("--seed",type=int,required=True)
    p.add_argument("--cue",nargs=2,type=float,required=True);p.add_argument("--steps",type=int,default=32)
    p.add_argument("--substeps",type=int,default=100);p.add_argument("--sensor-scale",type=float,default=2.)
    p.add_argument("--soft-seconds",type=float,default=75.);a=p.parse_args();start=time.monotonic()
    if (digest(a.manifest)!=a.manifest_sha or digest(a.checkpoint)!=a.checkpoint_sha
            or not 1<=a.steps<=256 or not 1<=a.substeps<=1000 or not 0<a.soft_seconds<=90):
        raise ValueError("pinned body rollout")
    s=json.loads(a.manifest.read_bytes());cp=torch.load(a.checkpoint,map_location="cpu",weights_only=True,mmap=True)
    if (s["schema"]!="x369.fly-transfer.v1" or cp["schema"]!=SCHEMA or cp["manifest_sha"]!=a.manifest_sha
            or (a.split!="train" and cp["revision"]!=len(s["schedule"]))):raise ValueError("student checkpoint")
    student=open_student(s,a.manifest.parent);student.load_state_dict(cp["model"],strict=True);del cp
    body,evaluator,names=build(a.seed,a.substeps,a.cue,a.sensor_scale)
    if len(names)!=student.sensor_dim:raise ValueError("same sensor chart")
    # The caller's preregistered sensor chart must match the actual body.
    if s.get("sensor_names")!=names or s.get("sensor_scale")!=a.sensor_scale:
        raise ValueError("pinned local sensor order and scale")
    positions=[evaluator().tolist()]
    def score():
        positions.append(evaluator().tolist())
        # Fixed task credit for collecting experienced words only. No
        # claim of RL or optimality; evaluator metrics stored separately.
        return 1.,False
    rows=collect_body(student,body,steps=a.steps,episode_id=a.episode,split=a.split,
        score_transition=score,seed=a.seed,deadline=start+a.soft_seconds)
    rows[-1]["terminal"]=True
    for r in rows:r["learner_revision"]=a.checkpoint_sha
    publish(a.output,[dict(id=a.episode,family=a.family,split=a.split,records=rows)])
    xyz=np.asarray(positions)
    publish(a.output.with_suffix(".metrics.json"),dict(episode=a.episode,split=a.split,
        student_sha=a.checkpoint_sha,seed=a.seed,cue=a.cue,sensor_names=names,
        path_length_mm=float(np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum()),
        displacement_mm=(xyz[-1]-xyz[0]).tolist(),thorax_path_mm=positions,
        command_mae=float(np.abs(np.asarray([r["command"] for r in rows])-a.cue).mean()),
        seconds=time.monotonic()-start,live_teacher=False,physical_rollout=True,
        navigation_certified=False))
if __name__=="__main__":main()
