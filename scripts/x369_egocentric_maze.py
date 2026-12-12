"""Finite egocentric maze world; no map, position or solver in observation.
Engineering fixture, not biological sensory equivalence. Johl Brown embodied
OODA proposal; DASHI implementation. Evaluation BFS is separate from policy.
"""
from dataclasses import dataclass
from collections import deque
import hashlib
import json
import math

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


def replay_word(maze,records,score,max_steps):
    """Check actual deterministic environment transitions, not model logits."""
    if type(max_steps) is not int or not 1<=len(records)<=max_steps:
        raise ValueError("bounded experienced word")
    arena=Arena(maze)
    squares=[]
    for i,r in enumerate(records):
        obs=r["obs"];after=r["next_obs"];action=r["action"];pred=r["predicted_next"]
        if (arena.done or type(r["step"]) is not int or r["step"]!=i or
                type(action) is not int or not 0<=action<len(ACTIONS) or
                not all(type(v) is int and v in (0,1) for v in (*obs,*after)) or
                tuple(obs)!=arena.observe() or
                len(pred)!=len(FEATURES) or
                not all(type(v) in (float,int) and math.isfinite(v) and 0<=v<=1 for v in pred)):
            raise ValueError("experienced source observation")
        nxt,done=arena.step(ACTIONS[action])
        if tuple(after)!=nxt or r["terminal"] is not done:
            raise ValueError("experienced source transition")
        squares.extend((p-y)**2 for p,y in zip(pred,nxt))
    if (not arena.done and len(records)!=max_steps) or arena.score()!=score:
        raise ValueError("complete experienced word and score")
    return dict(observations=len(records),prediction_components=len(squares),
                brier=math.fsum(squares)/len(squares))


def validate_rechart(policy):
    if (type(policy) is not dict or set(policy)!={"mode","lower","upper","process_weight"} or
            policy["mode"] not in ("adaptive","sham") or
            not all(type(policy[k]) in (float,int) and math.isfinite(policy[k])
                    for k in ("lower","upper","process_weight")) or
            not 0<=policy["lower"]<policy["upper"]<=1 or policy["process_weight"]<=0):
        raise ValueError("registered prediction reliability rechart")
    return policy


def assessment_decision(policy,prior,evidence):
    """Hysteresis on a retained observation, never on candidate/heldout loss."""
    validate_rechart(policy)
    low=dict(arm="baseline",process_weight=0)
    high=dict(arm="full_ooda",process_weight=policy["process_weight"])
    brier=evidence["brier"]
    if prior not in (low,high) or type(brier) not in (int,float) or not math.isfinite(brier) or not 0<=brier<=1:
        raise ValueError("prior assessment and reliability evidence")
    recommended=high if brier>=policy["upper"] else low if brier<=policy["lower"] else prior
    chosen=recommended if policy["mode"]=="adaptive" else low
    return dict(prior=prior,recommended=recommended,chosen=chosen,changed=chosen!=prior,
                evidence=evidence,policy=policy,semantic_authority=False)
