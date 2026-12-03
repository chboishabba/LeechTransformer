"""Physical maze geometry donor: reuse the existing finite grid and split law.
Static wall boxes, local idealized horizontal range rays and gated goal
beacon. Sensors are engineering proxies, not measured visual/odor spikes.
No map/pose/goal coordinates exposed to neural policy. Actual MuJoCo
collision and body-axis admission still require native simulator runs.
"""
import math
import numpy as np
from scripts.x369_egocentric_maze import Maze,DIRS,validate_splits

ANGLES=tuple(math.pi*i/4 for i in range(8))
NAMES=["range_"+str(i) for i in range(8)]+["goal_visible","goal_forward","goal_left","goal_range"]

def boxes(maze,cell):
    if not math.isfinite(cell) or cell<4:raise ValueError("physical cell width in mm")
    if len(maze.grid)>32 or len(maze.grid[0])>32 or any(v!="#" for v in maze.grid[0]+maze.grid[-1]) or any(r[0]!="#" or r[-1]!="#" for r in maze.grid):
        raise ValueError("bounded closed physical maze")
    return [(x*cell,(x+1)*cell,-(y+1)*cell,-y*cell)
            for y,row in enumerate(maze.grid) for x,c in enumerate(row) if c=="#"]

def center(p,cell):return np.array([(p[0]+.5)*cell,-(p[1]+.5)*cell],dtype=float)

def start_pose(maze,cell):
    p=center(maze.find("S"),cell);dx,dy=DIRS[maze.heading];yaw=math.atan2(-dy,dx)
    return [*p,.7],[math.cos(yaw/2),0,0,math.sin(yaw/2)]

def heading(quat):
    q=np.asarray(quat,dtype=float)
    if q.shape!=(4,) or not np.isfinite(q).all() or not np.linalg.norm(q)>1e-12:raise ValueError("body quaternion")
    w,x,y,z=q/np.linalg.norm(q)
    # Body +x axis projected into horizontal plane. Admit convention
    # against actual forward gait before scoring physical navigation.
    v=np.array([1-2*(y*y+z*z),2*(x*y+w*z)])
    norm=np.linalg.norm(v)
    if norm<1e-8:raise ValueError("body horizontal heading undefined")
    return v/norm

def ray(p,v,walls,limit):
    best=limit
    for x0,x1,y0,y1 in walls:
        near=0.;far=best
        for j,(lo,hi) in enumerate(((x0,x1),(y0,y1))):
            if abs(v[j])<1e-12:
                if not lo<=p[j]<=hi:far=-1.;break
            else:
                a,b=sorted(((lo-p[j])/v[j],(hi-p[j])/v[j]))
                near=max(near,a);far=min(far,b)
            if far<near:break
        if far>=near:best=min(best,near)
    return best

def sense(p,forward,walls,goal,limit):
    p=np.asarray(p,dtype=float);f=np.asarray(forward,dtype=float)
    if p.shape!=(2,) or f.shape!=(2,) or not np.isfinite(p).all() or not np.isfinite(f).all() or not math.isfinite(limit) or limit<=0 or abs(np.linalg.norm(f)-1)>1e-6:
        raise ValueError("local range geometry")
    left=np.array([-f[1],f[0]])
    dist=[ray(p,math.cos(a)*f+math.sin(a)*left,walls,limit)/limit for a in ANGLES]
    d=np.asarray(goal)-p;r=float(np.linalg.norm(d));unit=d/max(r,1e-12)
    visible=r<=limit and (r<=1e-12 or ray(p,unit,walls,limit)>=r-1e-9)
    return np.asarray(dist+([1.,float(unit@f),float(unit@left),r/limit] if visible else [0.,0.,0.,0.]),dtype=np.float32)

def local_expert(obs):
    """Reactive range-only comparator, not guaranteed maze solver.
    Output normalized left/right amplitudes in the existing body port.
    No global coordinates or BFS. Goal-bearing used only when visible.
    """
    x=np.asarray(obs)[:12]
    if x.shape!=(12,) or not np.isfinite(x).all():raise ValueError("local maze sensor")
    if x[8]>0.5 and x[11]<.08:return [-1.,-1.]
    if x[0]<.15:
        return [-1.,.8] if x[2]>=x[6] else [.8,-1.]
    turn=float(np.clip(x[10],-1,1)) if x[8]>.5 else float(np.clip(.5*(x[1]-x[7]),-1,1))
    return [float(np.clip(.6-.9*turn,-1,1)),float(np.clip(.6+.9*turn,-1,1))]
