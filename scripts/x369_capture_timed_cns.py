"""Replay the calibrated continuous CNS on a student's actual timed word.
Same observed inputs, frozen teacher; no physical intervention or spike
claim. The learner state was captured in the original student rollout.
"""
import argparse,json,time
from pathlib import Path
import torch
from scripts.x369_plato_local import pinned,digest,atomic_save
from scripts.train_lila_dense_gpu_smoke import assert_gpu
from scripts.x369_run_connectome_maze import open_compact_core
from models.x369_fly_student import FlyTeacher

@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--manifest-sha",required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if digest(a.manifest)!=a.manifest_sha:raise ValueError("manifest")
    s=json.loads(a.manifest.read_bytes());base=a.manifest.parent
    if s["schema"]!="x369.timed-cns-capture.v1" or s["compact"].get("require_port_anchor") is not True:
        raise ValueError("admitted continuous source")
    bank=json.loads(pinned(base,s["word"]).read_bytes())
    e=[e for e in bank if e["id"]==s["episode_id"]]
    if len(e)!=1 or not 3<=len(e[0]["records"])<=256:raise ValueError("bounded episode")
    e=e[0];r=e["records"]
    if any(v["episode_id"]!=e["id"] or v["split"]!=e["split"] or v["step"]!=i
            or v["phase"]!="post_observation_pre_action" or v["tick_seconds"]!=s["tick_seconds"]
            or (i and (r[i-1]["terminal"] or r[i-1]["next_observation"]!=v["observation"]
                       or r[i-1]["next_tick"]!=v["tick"])) for i,v in enumerate(r)):
        raise ValueError("same causal observation history")
    assert_gpu();core=open_compact_core(s["compact"],base,"cuda:0")
    cp=torch.load(pinned(base,s["calibration"]),map_location="cpu",weights_only=True)
    if (cp["schema"]!="x369.fly-calibration.checkpoint.v1" or cp["complete"] is not True
            or cp["hot_sha"]!=s["compact"]["hot"]["sha256"]):raise ValueError("teacher identity")
    teacher=FlyTeacher(core,cp["sensor_dim"]).eval();teacher.load_state_dict(cp["teacher"],strict=True)
    z=teacher.reset();states=[];start=time.monotonic()
    for v in r:
        obs=core.B.new_tensor(v["observation"])[None,:]
        if obs.shape!=(1,cp["sensor_dim"]) or not torch.isfinite(obs).all() or bool((obs.abs()>1).any()):
            raise ValueError("local observation")
        z,_=teacher.step(obs,z);states.append(z[:,0].cpu())
    atomic_save(a.output,dict(schema="x369.timed-cns-state.v1",signal_kind="continuous_model",
        episode_id=e["id"],word_sha=s["word"]["sha256"],cns_revision=s["calibration"]["sha256"],
        port_revision=s["port_revision"],clock_revision=s["clock_revision"],tick_seconds=s["tick_seconds"],
        ticks=[v["tick"] for v in r],states=torch.stack(states),spikes=False,seconds=time.monotonic()-start))
if __name__=="__main__":main()
