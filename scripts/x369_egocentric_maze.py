"""Finite egocentric maze world; no map, position or solver in observation.
Engineering fixture, not biological sensory equivalence. Johl Brown embodied
OODA proposal; DASHI implementation. Evaluation BFS is separate from policy.
"""
from dataclasses import dataclass
from collections import deque
import hashlib
import json

ACTIONS=("left","right","up","down","look","wait")
# left/right turn; up/down move relative to current heading.
DIRS=((0,-1),(1,0),(0,1),(-1,0))
FEATURES=("front_open","right_open","back_open","left_open",
          "front_goal","right_goal","back_goal","left_goal",
          "at_goal","collision","scan_known","scan_open","scan_goal")

@dataclass(frozen=True)
class Maze:
    family: str
    split: str
    grid: tuple
    heading: int=0
    def __post_init__(self):
        if (not self.family or self.split not in ("train","dev","heldout")
                or type(self.heading) is not int or not 0<=self.heading<4
                or len(self.grid)<3 or not all(isinstance(r,str) and len(r)==len(self.grid[0]) for r in self.grid)
                or len(self.grid[0])<3):
            raise ValueError("maze shape")
        s="".join(self.grid)
        if set(s)-set("#.SG") or s.count("S")!=1 or s.count("G")!=1:
            raise ValueError("maze cells")
        if shortest(self) is None:raise ValueError("unreachable goal")
    def cell(self,p):
        x,y=p
        return self.grid[y][x] if 0<=y<len(self.grid) and 0<=x<len(self.grid[0]) else "#"
    def find(self,c):
        return next((x,y) for y,row in enumerate(self.grid) for x,v in enumerate(row) if v==c)
    def fingerprint(self):
        # Wall layout only: prevent target/start changes or dihedral duplicates
        # of the same map crossing the split. Family label remains caller-owned.
        rows=tuple(r.replace("S",".").replace("G",".") for r in self.grid)
        variants=[]
        for _ in range(4):
            variants.extend((rows,tuple(r[::-1] for r in rows)))
            rows=tuple("".join(r) for r in zip(*rows[::-1]))
        return hashlib.sha256(json.dumps(min(variants)).encode()).hexdigest()

def advance(maze,p,h,action):
    if action not in ACTIONS:raise ValueError("action")
    if action=="left":return p,(h-1)%4,False
    if action=="right":return p,(h+1)%4,False
    if action in ("up","down"):
        dx,dy=DIRS[(h+(2 if action=="down" else 0))%4]
        q=p[0]+dx,p[1]+dy
        if maze.cell(q)=="#":return p,h,True
        return q,h,False
    return p,h,False

def shortest(maze):
    """Independent evaluator only, action count including turns."""
    p=maze.find("S");g=maze.find("G")
    queue=deque([(p,maze.heading,0)]);seen={(p,maze.heading)}
    while queue:
        p,h,d=queue.popleft()
        if p==g:return d
        for a in ACTIONS[:4]:
            q,k,_=advance(maze,p,h,a)
            if (q,k) not in seen:
                seen.add((q,k));queue.append((q,k,d+1))
    return None

def validate_splits(mazes):
    if not mazes:raise ValueError("empty manifest")
    families={};layouts={}
    for m in mazes:
        for ledger,key in ((families,m.family),(layouts,m.fingerprint())):
            if key in ledger and ledger[key]!=m.split:raise ValueError("cross-split family/layout")
            ledger[key]=m.split
    if set(families.values())!={"train","dev","heldout"}:raise ValueError("all splits required")

class Arena:
    def __init__(self,maze):
        self.maze=maze;self.p=maze.find("S");self.h=maze.heading
        self.collision=False;self.scanned=False;self.done=False;self.steps=0
        self.collisions=0;self.looks=0;self.revisits=0;self.visited={self.p}
    def observe(self):
        # No episode ID, absolute coordinates, family, dimensions or goal bearing.
        x,y=self.p
        cells=[self.maze.cell((x+dx,y+dy)) for dx,dy in
               (DIRS[(self.h+i)%4] for i in range(4))]
        dx,dy=DIRS[self.h]
        known=self.scanned and cells[0]!="#"
        far=self.maze.cell((x+2*dx,y+2*dy)) if known else "#"
        return tuple(map(int,([c!="#" for c in cells]+[c=="G" for c in cells]+
            [self.maze.cell(self.p)=="G",self.collision,known,known and far!="#",known and far=="G"])))
    def step(self,a):
        if self.done:raise ValueError("episode already terminal")
        old=self.p
        self.p,self.h,self.collision=advance(self.maze,self.p,self.h,a)
        self.collisions+=int(self.collision);self.looks+=int(a=="look")
        if self.p!=old:
            self.revisits+=int(self.p in self.visited);self.visited.add(self.p)
        self.scanned=a=="look";self.steps+=1
        self.done=self.maze.cell(self.p)=="G"
        return self.observe(),self.done
    def score(self):
        optimum=shortest(self.maze)
        return dict(success=self.done,steps=self.steps,optimal_steps=optimum,
                    efficiency=optimum/max(self.steps,1) if self.done else 0.,
                    collisions=self.collisions,looks=self.looks,revisits=self.revisits,
                    unique_positions=len(self.visited))
