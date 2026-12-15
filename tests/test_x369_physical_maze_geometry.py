import math
import numpy as np
from scripts.x369_physical_maze_geometry import ray,sense,heading,local_expert

def test_physical_local_ray_oracle():
    rng=np.random.default_rng(369)
    for _ in range(128):
        p=rng.normal(size=2)*5;a=rng.uniform(-math.pi,math.pi)
        v=np.array([math.cos(a),math.sin(a)])
        walls=[];hits=[]
        for _ in range(5):
            x,y=rng.uniform(-8,8,2);dx,dy=rng.uniform(.1,4,2)
            walls.append((x,x+dx,y,y+dy))
            if x<=p[0]<=x+dx and y<=p[1]<=y+dy:hits.append(0.)
            for axis,edge,lo,hi in [(0,x,y,y+dy),(0,x+dx,y,y+dy),(1,y,x,x+dx),(1,y+dy,x,x+dx)]:
                if abs(v[axis])>1e-12:
                    t=(edge-p[axis])/v[axis];other=p[1-axis]+t*v[1-axis]
                    if t>=0 and lo<=other<=hi:hits.append(t)
        assert abs(ray(p,v,walls,20.)-min([20.]+hits))<1e-10
        goal=rng.uniform(-8,8,2);off=rng.uniform(-100,100,2)
        x=sense(p,v,walls,goal,20.)
        moved=[(a+off[0],b+off[0],c+off[1],d+off[1]) for a,b,c,d in walls]
        np.testing.assert_allclose(x,sense(p+off,v,moved,goal+off,20.),rtol=0,atol=1e-6)
        assert np.all(np.abs(local_expert(x))<=1)
        np.testing.assert_allclose(heading([math.cos(a/2),0,0,math.sin(a/2)]),v,atol=1e-12)
    assert sense([0,0],[1,0],[(1,2,-1,1)],[3,0],4)[8]==0
    assert sense([0,0],[1,0],[],[3,0],4)[8]==1
