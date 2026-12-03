"""Emit one deterministic, local-only train/dev drive trace for source fit.
No solver, global map input or learned policy in acquisition. A local
exploration heuristic is a declared calibration donor, not maze acceptance.
"""
import argparse,json,random
from pathlib import Path
from scripts.x369_plato_local import digest
from scripts.x369_egocentric_maze import Maze,Arena,validate_splits,ACTIONS

def main():
    p=argparse.ArgumentParser();p.add_argument("--curriculum",type=Path,required=True)
    p.add_argument("--curriculum-sha",required=True);p.add_argument("--index",type=int,required=True)
    p.add_argument("--seed",type=int,required=True);p.add_argument("--steps",type=int,required=True)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if digest(a.curriculum)!=a.curriculum_sha or a.steps<1:raise ValueError("pinned bounded curriculum")
    ms=[Maze(m["family"],m["split"],tuple(m["grid"]),m.get("heading",0))
        for m in json.loads(a.curriculum.read_bytes())];validate_splits(ms)
    if not 0<=a.index<len(ms) or ms[a.index].split not in ("train","dev"):raise ValueError("calibration split")
    m=ms[a.index];arena=Arena(m);rng=random.Random(a.seed);drives=[];actions=[]
    for _ in range(a.steps):
        obs=arena.observe();drives.append(list(obs))
        # Turn/look/wait are always available; movement only if locally open.
        available=["left","right","look","wait"]+[a for a,k in (("up",0),("down",2)) if obs[k]]
        action=rng.choice(available);actions.append(action);_,done=arena.step(action)
        if done:break
    with a.output.open("x") as f:json.dump(dict(schema="cns.maze-drive.v1",
        family=m.family,split=m.split,layout=m.fingerprint(),curriculum_sha=a.curriculum_sha,
        index=a.index,seed=a.seed,drives=drives,actions=actions,
        policy="local-random-open-actions",solver_assisted=False),f,indent=2)
    print(dict(output_sha=digest(a.output),steps=len(drives)))

if __name__=="__main__":main()
