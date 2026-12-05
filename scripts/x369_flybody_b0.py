"""FlyGym 2.1 flat-ground B0 baseline (upstream tutorial 5b).
Local geometry proxy: segment distances from thorax, normalized, and
explicit task cue. Not recorded biological proprioceptor activity.
Global position is evaluator-only. No renderer or Warp requirement.
"""
import argparse,json,math,time,os
from pathlib import Path
import numpy as np
from scripts.x369_flygym_body_port import FlyGymBody

def build(seed,substeps,cue,scale,*,maze=None,cell_mm=8.,range_mm=12.,wall_height_mm=4.):
    from importlib.metadata import version
    if version("flygym")!="2.1.0":raise ValueError("pin FlyGym 2.1.0 tutorial API")
    from flygym import Simulation
    from flygym.anatomy import BodySegment,JointDOF,RotationAxis
    from flygym.compose import ActuatorType,FlatGroundWorld,KinematicPosePreset
    from flygym.compose.fly import FlyBody
    from flygym.flybody import (FlyBodyActuatedDOFPreset,FlyBodyAxisOrder,
        FlyBodyContactBodiesPreset,FlyBodyJointPreset,FlyBodySkeleton,FlyBodyBodySegment)
    from flygym.utils.math import Rotation3D
    from flygym_demo.complex_terrain import HybridTurningController,FlyBodyPreprogrammedSteps,apply_locomotion_action
    from flygym_demo.complex_terrain.common import LocomotionAction
    if not math.isfinite(scale) or scale<=0:raise ValueError("sensor scale")
    cue=np.asarray(cue,dtype=np.float32)
    if cue.shape!=(2,) or not np.isfinite(cue).all() or np.any(np.abs(cue)>1):raise ValueError("task cue")
    fly=FlyBody(name="flybody")
    fly.add_joints(FlyBodySkeleton(axis_order=FlyBodyAxisOrder.YAW_ROLL_PITCH,
        joint_preset=FlyBodyJointPreset.LEGS_ONLY),KinematicPosePreset.FLYBODY_NEUTRAL)
    fly.add_actuators(fly.skeleton.get_actuated_dofs_from_preset(
        FlyBodyActuatedDOFPreset.LEGS_ACTIVE_ONLY),ActuatorType.POSITION,kp=100)
    fly.add_leg_adhesion()
    world=FlatGroundWorld()
    if maze is None:
        spawn,quat=[0,0,.7],[1,0,0,0];walls=[]
    else:
        import mujoco
        from scripts.x369_physical_maze_geometry import boxes,start_pose,center
        if not math.isfinite(wall_height_mm) or wall_height_mm<=0:raise ValueError("wall height")
        walls=boxes(maze,cell_mm);spawn,quat=start_pose(maze,cell_mm)
        goal=center(maze.find("G"),cell_mm)
        for i,(x0,x1,y0,y1) in enumerate(walls):
            geom=world.mjcf_root.worldbody.add_geom(name=f"maze_wall_{i}",type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=((x0+x1)/2,(y0+y1)/2,wall_height_mm/2),
                size=((x1-x0)/2,(y1-y0)/2,wall_height_mm/2),contype=0,conaffinity=0)
            # Existing ground-contact owner creates explicit contact pairs.
            world.ground_geoms.append(geom)
    world.add_fly(fly,spawn,Rotation3D("quat",quat),
        bodysegs_with_ground_contact=FlyBodyContactBodiesPreset.TIBIA_TARSUS_ONLY,
        add_ground_contact_sensors=False)
    sim=Simulation(world)
    dofs=fly.get_actuated_jointdofs_order(ActuatorType.POSITION)
    if len(dofs)!=42:raise ValueError("upstream actuator layout changed")
    order=[JointDOF(BodySegment(d.parent.name),BodySegment(d.child.name),RotationAxis(d.axis.value)) for d in dofs]
    steps=FlyBodyPreprogrammedSteps()
    ctl=HybridTurningController(timestep=sim.timestep,preprogrammed_steps=steps,
        output_dof_order=order,enable_adhesion=False)
    sim.reset();ctl.reset(seed=seed)
    apply_locomotion_action(sim,fly.name,LocomotionAction(
        joint_angles=steps.default_pose_by_dof_order(order),adhesion_onoff=np.ones(6,dtype=bool)))
    sim.warmup()
    names=fly.get_bodysegs_order();thorax=names.index(FlyBodyBodySegment("c_thorax"))
    def pos(s,name):return np.asarray(s.get_body_positions(name),dtype=np.float64)
    def observe(s,name):
        p=pos(s,name)
        if p.shape!=(len(names),3):raise ValueError("body segment layout")
        distances=np.linalg.norm(p-p[thorax],axis=1)
        if maze is None:local=cue
        else:
            from scripts.x369_physical_maze_geometry import sense,heading
            q=np.asarray(s.get_body_rotations(name))[thorax]
            local=sense(p[thorax,:2],heading(q),walls,goal,range_mm)
        return np.concatenate((local,np.tanh(distances/scale))).astype(np.float32)
    body=FlyGymBody(sim,fly.name,ctl,observe,substeps=substeps)
    if maze is not None:
        model=sim.mj_model
        wall_ids={i for i in range(model.ngeom) if (mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,i) or '').split('/')[-1].startswith('maze_wall_')}
        if len(wall_ids)!=len(walls):raise ValueError('compiled physical wall identity')
        # The ground-contact owner creates explicit pairs with selected fly geoms.
        paired=set()
        for a,b in zip(model.pair_geom1,model.pair_geom2):
            if (int(a) in wall_ids)!=(int(b) in wall_ids):paired.add(int(a) if int(a) in wall_ids else int(b))
        if paired!=wall_ids:raise ValueError('unpaid physical wall contact pairs')
        body.wall_ids=frozenset(wall_ids)
    def evaluator():return pos(sim,fly.name)[thorax].copy()
    if maze is None:prefix=["cue_left","cue_right"]
    else:
        from scripts.x369_physical_maze_geometry import NAMES
        prefix=NAMES
    return body,evaluator,prefix+[str(n) for n in names]

def publish(path,obj):
    temp=path.with_name(path.name+".partial")
    with temp.open("x") as f:
        json.dump(obj,f,allow_nan=False,indent=2);f.flush();os.fsync(f.fileno())
    os.link(temp,path);temp.unlink()

def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True);p.add_argument("--split",choices=("train","dev","heldout"),required=True)
    p.add_argument("--family",required=True);p.add_argument("--episode",required=True)
    p.add_argument("--cue",nargs=2,type=float,required=True);p.add_argument("--steps",type=int,default=32)
    p.add_argument("--substeps",type=int,default=100);p.add_argument("--sensor-scale",type=float,default=2.)
    p.add_argument("--soft-seconds",type=float,default=75.);a=p.parse_args();start=time.monotonic()
    if not 1<=a.steps<=256 or not 1<=a.substeps<=1000 or not 0<a.soft_seconds<=90:raise ValueError("bounded body word")
    body,evaluator,names=build(a.seed,a.substeps,a.cue,a.sensor_scale)
    initial=evaluator();records=[];positions=[initial.tolist()];obs=body.observe()
    for i in range(a.steps):
        if time.monotonic()-start>=a.soft_seconds:raise TimeoutError("unpaid partial body episode")
        tick=body.tick;nxt=body.step(a.cue);p0=evaluator();positions.append(p0.tolist())
        records.append(dict(episode_id=a.episode,step=i,split=a.split,
            observation=obs.tolist(),command=a.cue,next_observation=nxt.tolist(),
            tick=tick,next_tick=body.tick,tick_seconds=body.tick_seconds,phase="post_observation_pre_action",
            expert_revision="flygym-v2.1.0-tutorial5b-scripted-cue-v1",credit=1.,terminal=i==a.steps-1))
        obs=nxt
    # Positions never enter the training bank; keep separate evaluator receipt.
    publish(a.output,[dict(id=a.episode,family=a.family,split=a.split,records=records)])
    publish(a.output.with_suffix(".metrics.json"),dict(episode=a.episode,sensor_names=names,
        sensor_scale=a.sensor_scale,seed=a.seed,tick_seconds=body.tick_seconds,flygym_version="2.1.0",
        path_length_mm=float(np.linalg.norm(np.diff(np.asarray(positions),axis=0),axis=1).sum()),
        displacement_mm=(np.asarray(positions[-1])-initial).tolist(),thorax_path_mm=positions,
        seconds=time.monotonic()-start,scripted_gait=True,teacher_competence_certified=False))
if __name__=="__main__":main()
