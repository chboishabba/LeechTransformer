"""Matched physical maze rollouts on the same FlyBody plant.
Expert=local reactive range controller, not oracle BFS. Teacher/student
receive identical local sensor chart and no pose/map. Capture their actual
pre-action recurrent states and post-action consequences. A native run
must establish wall collision and heading convention before promotion.
"""
import argparse,json,math,time,hashlib
from pathlib import Path
import numpy as np
import torch
from scripts.x369_plato_local import digest,pinned
from scripts.x369_flybody_b0 import build,publish
from scripts.x369_physical_maze_geometry import Maze,validate_splits,center,local_expert

@torch.no_grad()
def run(s,base,index,policy,checkpoint,checkpoint_sha,deadline):
    ms=[Maze(m["family"],m["split"],tuple(m["grid"]),m.get("heading",0)) for m in s["mazes"]]
    validate_splits(ms)
    if not 0<=index<len(ms):raise ValueError("maze index")
    maze=ms[index];seed=s["seed"];cell=s["cell_mm"];limit=s["range_mm"]
    if type(seed)is not int or not 0<s["goal_radius_mm"]<cell/2 or not 1<=s["steps"]<=256 or not 1<=s["substeps"]<=1000:
        raise ValueError("registered plant")
    body,pose,names=build(seed,s["substeps"],[0.,0.],s["sensor_scale"],
        maze=maze,cell_mm=cell,range_mm=limit,wall_height_mm=s["wall_height_mm"])
    chart=dict(plant="flygym-v2.1.0-flybody-42dof-hybrid",sensor_names=names,
        sensor_scale=s["sensor_scale"],cell_mm=cell,range_mm=limit,wall_height_mm=s["wall_height_mm"],
        substeps=s["substeps"],tick_seconds=body.tick_seconds,drive_low=body.low,drive_high=body.high)
    chart_sha=hashlib.sha256(json.dumps(chart,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    if policy!="expert" or s.get("physical_chart_sha") is not None:
        if names!=s["sensor_names"] or chart_sha!=s["physical_chart_sha"]:
            raise ValueError("physical maze chart bytes")
    elif s.get("sensor_names") is not None and s["sensor_names"]!=names:
        raise ValueError("physical maze sensor chart")
    model=None;state=None;rev=None;spike=None
    if policy!="expert":
        mpath=pinned(base,s["policy_manifest"]);m=json.loads(mpath.read_bytes())
        if m["sensor_names"]!=names or m["sensor_scale"]!=s["sensor_scale"] or m.get("physical_chart_sha")!=chart_sha:
            raise ValueError("same calibrated physical chart")
        if checkpoint is None or digest(checkpoint)!=checkpoint_sha:raise ValueError("pinned recipient revision")
        cp=torch.load(checkpoint,map_location="cpu",weights_only=True,mmap=True)
        if cp["manifest_sha"]!=s["policy_manifest"]["sha256"]:raise ValueError("policy manifest identity")
        if policy=="student":
            from scripts.x369_fly_transfer_campaign import open_student,SCHEMA
            if cp["schema"]!=SCHEMA or (maze.split!="train" and cp["revision"]!=len(m["schedule"])):
                raise ValueError("frozen student checkpoint")
            model=open_student(m,mpath.parent);model.load_state_dict(cp["model"],strict=True)
        elif policy in ("spike","spike_equitable","spike_cut","spike_adaptive"):
            from scripts.x369_spike_motor import SpikeMotor
            from scripts.train_lila_dense_gpu_smoke import assert_gpu
            if (cp["schema"]!="x369.spike-motor.checkpoint.v1" or m["schema"]!="x369.spike-motor.v1"
                    or cp["physical_chart_sha"]!=chart_sha or cp["model_sha"]!=m["model"]["sha256"]
                    or cp["population_sha"]!=m["population"]["sha256"] or cp["taus"]!=m["taus"]
                    or cp["substeps"]!=body.substeps or cp["tick_seconds"]!=body.tick_seconds):
                raise ValueError("same admitted spiking motor chart")
            if (cp["families"].get(maze.family,maze.split)!=maze.split
                    or cp["layouts"].get(maze.fingerprint(),maze.split)!=maze.split):
                raise ValueError("spiking motor split leakage")
            eq=None;cut=None;adaptive=[]
            if policy=="spike_equitable":
                eq=dict(path=str(pinned(base,s["equitable"])),sha256=s["equitable"]["sha256"])
            if policy in ("spike_cut","spike_adaptive"):
                cut=dict(path=str(pinned(base,s["defect_cut"])),sha256=s["defect_cut"]["sha256"])
            if policy=="spike_adaptive":
                adaptive=[dict(path=str(pinned(base,r)),sha256=r["sha256"]) for r in s["adaptive_cuts"]]
                if not adaptive:raise ValueError("registered nested cut ladder")
            assert_gpu();torch.cuda.reset_peak_memory_stats();spike=SpikeMotor(mpath.parent,m,cp,"cuda:0",equitable=eq,defect_cut=cut,guard_mv=s.get("guard_mv",0.),adaptive_cuts=adaptive,history_bytes=s.get("history_bytes",64*1024*1024))
        else:
            from scripts.x369_run_connectome_maze import open_compact_core
            from scripts.train_lila_dense_gpu_smoke import assert_gpu
            from models.x369_fly_student import FlyTeacher
            if cp["schema"]!="x369.fly-calibration.checkpoint.v1" or cp["complete"] is not True or cp["hot_sha"]!=m["compact"]["hot"]["sha256"]:
                raise ValueError("frozen teacher checkpoint")
            assert_gpu();core=open_compact_core(m["compact"],mpath.parent,"cuda:0")
            model=FlyTeacher(core,cp["sensor_dim"]);model.load_state_dict(cp["teacher"],strict=True)
        if model is not None:model.eval();state=model.reset()
        rev=checkpoint_sha;del cp
    ep=f"{s['run_id']}:{index}:{policy}";goal=center(maze.find("G"),cell)
    positions=[pose().tolist()];obs=body.observe();records=[];success=False;wall_center_entries=0
    try:
        for i in range(s["steps"]):
            if time.monotonic()>=deadline:raise TimeoutError("unpaid partial physical maze")
            h=None;spike_key=None
            if spike is not None:
                spike_key=spike.enc.key.cpu().tolist();command=spike.command()
            elif model is None:command=local_expert(obs)
            elif policy=="student":
                state,a,h=model.step_with_key(model.sensory.weight.new_tensor(obs)[None,:],state)
                command=a[0].cpu().tolist()
            else:
                state,a=model.step(model.core.B.new_tensor(obs)[None,:],state)
                command=a[0].cpu().tolist()
            tick=body.tick;nxt=body.step(command);p=pose();positions.append(p.tolist())
            # Evaluator-only coordinates, never appended to observation.
            at=(int(math.floor(p[0]/cell)),int(math.floor(-p[1]/cell)))
            wall_center_entries+=int(maze.cell(at)=="#")
            success=float(np.linalg.norm(p[:2]-goal))<=s["goal_radius_mm"]
            records.append(dict(episode_id=ep,step=i,split=maze.split,observation=obs.tolist(),
                command=command,next_observation=nxt.tolist(),credit=1. if success else 0.,
                terminal=success or i==s["steps"]-1,tick=tick,next_tick=body.tick,tick_seconds=body.tick_seconds,
                phase="post_observation_pre_action",expert_revision="local_range_reactive_v1" if policy=="expert" else None,
                learner_revision=rev if policy=="student" else None,
                learner_state=state[0].cpu().tolist() if policy=="student" else None,
                learner_hidden=h[0].cpu().tolist() if h is not None else None,
                teacher_state=state[:,0].cpu().tolist() if policy=="teacher" else None,
                teacher_revision=rev if policy in ("teacher","spike","spike_equitable","spike_cut","spike_adaptive") else None,
                spike_population_key=spike_key))
            if success or i==s["steps"]-1:break
            if spike is not None:spike.advance(obs,body.tick,deadline)
            obs=nxt
    finally:body.sim.close()
    xyz=np.asarray(positions)
    return [dict(id=ep,family=maze.family,split=maze.split,records=records)],dict(episode=ep,policy=policy,
        split=maze.split,layout=maze.fingerprint(),seed=seed,steps=len(records),success=success,
        path_length_mm=float(np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum()),
        final_goal_distance_mm=float(np.linalg.norm(xyz[-1,:2]-goal)),
        wall_center_entries=wall_center_entries,wall_contact_ticks=body.wall_contact_ticks,
        wall_geometry_count=len(body.wall_ids),thorax_path_mm=positions,sensor_names=names,
        physical_chart=chart,physical_chart_sha=chart_sha,
        physical_rollout=True,contact_geometry_certified=False,live_donor_in_student=False,
        spike_edge_actions=spike.work if spike is not None else None,
        spike_nodes=spike.e.n if spike is not None else None,
        spike_edges=len(spike.e.w) if spike is not None else None,
        spike_dtype=str(spike.e.w.dtype) if spike is not None else None,
        equitable_sha=spike.quotient_sha if spike is not None else None,
        spike_peak_allocated_bytes=torch.cuda.max_memory_allocated() if spike is not None else None,
        spike_peak_reserved_bytes=torch.cuda.max_memory_reserved() if spike is not None else None,
        source_defect_cut=spike.defect_cut if spike is not None else None,
        local_promotions=spike.promotions if spike is not None else [],
        history_bytes=spike.history.bytes if spike is not None and spike.history is not None else 0,
        max_voltage_radius=spike.max_voltage_radius if spike is not None else None,
        max_synaptic_radius=spike.max_synaptic_radius if spike is not None else None,
        floating_point_certified=False)

def main():
    p=argparse.ArgumentParser()
    for k in ("manifest","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--manifest-sha",required=True);p.add_argument("--index",type=int,required=True)
    p.add_argument("--policy",choices=("expert","teacher","student","spike","spike_equitable","spike_cut","spike_adaptive"),required=True)
    p.add_argument("--checkpoint",type=Path);p.add_argument("--checkpoint-sha")
    p.add_argument("--soft-seconds",type=float,default=75.);a=p.parse_args();start=time.monotonic()
    if digest(a.manifest)!=a.manifest_sha or not 0<a.soft_seconds<=90:raise ValueError("registered run")
    s=json.loads(a.manifest.read_bytes())
    if s["schema"]!="x369.physical-maze.v1":raise ValueError("physical maze contract")
    bank,r=run(s,a.manifest.parent,a.index,a.policy,a.checkpoint,a.checkpoint_sha,start+a.soft_seconds)
    r.update(manifest_sha=a.manifest_sha,checkpoint_sha=a.checkpoint_sha,seconds=time.monotonic()-start)
    publish(a.output,bank);publish(a.output.with_suffix(".metrics.json"),r)
    print(json.dumps({k:v for k,v in r.items() if k!="thorax_path_mm"},allow_nan=False),flush=True)
if __name__=="__main__":main()
