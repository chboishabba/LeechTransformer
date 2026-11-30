"""Native bounded integrated C3 campaign on a new explicit registration.

Four matched arms use the same warm language weights and fixed sampler.
Each subprocess has a hard <=90s deadline. No holdout, no original model
requirement, no score-based model selection. Original runs are immutable.
"""
import argparse,json,subprocess,sys
from pathlib import Path
import numpy as np
from scripts.x369_corpus_admission import require,strict_json
from scripts.gfx803_moe_gpu_gate import file_sha256 as sha
from scripts.x369_p0_learner import run_lock
from scripts.x369_source_acceptance import source_identity
from scripts.run_x369_ordered_campaign import exclusive_json
ROOT=Path(__file__).resolve().parents[1]
ARMS=("ar_geometric","ar_adamw","block_geometric","block_adamw")
OPTIONAL_ARMS=("ar_federated","block_federated")

def prepare(a):
    """Rebind an explicitly prepared old-source warm spec, not an old run.
    Use x369_p0_stability first for a receipt-bound committed parent.
    """
    s=strict_json(a.spec.read_bytes())
    probe="""import json,sys
from pathlib import Path
from scripts.x369_p0_active import admission
from scripts.x369_source_acceptance import source_identity
from scripts.x369_corpus_admission import strict_json
p=Path(sys.argv[1]);s=strict_json(p.read_bytes())
source_identity(Path.cwd(),s['source_head'])
print(json.dumps({k:str(v) for k,v in admission(s,p.parent).items()}))
"""
    q=subprocess.run([sys.executable,"-c",probe,str(a.spec.resolve())],cwd=a.old_checkout.resolve(),
        capture_output=True,text=True,check=True,timeout=90)
    assets=json.loads(q.stdout)
    require(s["initialization"]=="warm" and s.get("train_scope","all_active")=="all_active",
            "explicit all-active warm spec")
    source_identity(ROOT,a.source_head)
    new=dict(s,source_head=a.source_head,steps=a.steps,chunk_steps=a.chunk_steps)
    require(type(a.steps) is int and a.steps>=a.chunk_steps>0,"budget")
    for k,p in assets.items():new[k]=dict(s[k],path=p)
    a.output.mkdir(mode=0o700,parents=True,exist_ok=False)
    exclusive_json(a.output/"spec.json",new)
    exclusive_json(a.output/"lineage.json",dict(old_spec_sha256=sha(a.spec),
        old_source_head=s["source_head"],new_source_head=a.source_head,
        warm_asset_sha256=s["teacher"]["sha256"],old_run_changed=False,
        optimizer_reset=True,release_admitted=False))
    print(json.dumps(dict(spec=str(a.output/"spec.json"),source=a.source_head)))

def invoke(a,arm,action,*extra):
    objective,method=arm.split("_")
    cmd=[sys.executable,"-m","scripts.x369_geometric_p0",action,
        "--spec",str(a.spec.resolve()),"--output",str((a.output/arm).resolve()),
        "--objective",objective,"--method",method,"--prefix",str(a.prefix),
        "--rounds",str(a.rounds),"--sigma",str(a.sigma),"--eval-rows",str(a.eval_rows),
        "--workers",str(a.workers),*extra]
    subprocess.run(cmd,cwd=ROOT,check=True,timeout=a.timeout)

def advance(a):
    s=strict_json(a.spec.read_bytes());source_identity(ROOT,s["source_head"])
    require(0<a.timeout<=90 and 1<=a.chunks<=100 and 1<=a.eval_rows<=128 and a.every>=1,"budget")
    selected=tuple(a.arm or ARMS);require(len(set(selected))==len(selected),"duplicate arms")
    schedule=list(range(s["chunk_steps"],s["steps"],s["chunk_steps"]))+[s["steps"]]
    milestones=[0]+[t for i,t in enumerate(schedule,1) if i%a.every==0 or i==len(schedule)]
    dev=np.load((a.spec.parent/s["dev_ids"]["path"]).resolve(),mmap_mode="r",allow_pickle=False)
    n=(len(dev)+a.eval_rows-1)//a.eval_rows
    require(n>0,"empty development")
    reg=dict(schema="x369.geometric-campaign.v1",spec_sha256=sha(a.spec),
        source_head=s["source_head"],arms=list(selected),schedule=schedule,milestones=milestones,
        prefix=a.prefix,rounds=a.rounds,sigma=a.sigma,eval_rows=a.eval_rows,workers=a.workers,
        comparison="same AR domain and same masked domain separately",
        heldout_selection=False,release_admitted=False)
    def progress(arm):
        root=a.output/arm
        step=0
        for t in schedule:
            rp=root/f"receipt_{t:06d}.json"
            if not rp.exists():break
            step=t
        return step
    def evaluate(arm,step):
        if step not in milestones:return
        for kind in ("ar","block"):
            out=a.output/arm/f"dev_{kind}_{step:06d}.json"
            for _ in range(n):
                if out.exists():break
                invoke(a,arm,"eval","--eval-objective",kind)
            require(out.exists(),"complete fixed dev coverage before advance")
            q=strict_json(out.read_bytes())
            require(q["complete"] is True and q["identity"]["step"]==step and
                q["identity"]["objective"]==kind and q["identity"]["ids_sha256"]==s["dev_ids"]["sha256"],
                "evaluation identity")
    with run_lock(a.output.resolve()):
        a.output.mkdir(parents=True,exist_ok=True);mp=a.output/"campaign.json"
        if mp.exists():require(strict_json(mp.read_bytes())==reg,"campaign changed")
        else:
            require(not any(a.output.iterdir()),"new campaign directory")
            exclusive_json(mp,reg)
        for arm in selected:evaluate(arm,progress(arm))
        # One bounded child per arm in each round; never choose by scores.
        for _ in range(a.chunks):
            for arm in selected:
                t=progress(arm)
                if t==s["steps"]:continue
                invoke(a,arm,"train");end=progress(arm)
                require(end==(schedule[0] if t==0 else schedule[schedule.index(t)+1]),"unexpected progress")
                evaluate(arm,end)
        print(json.dumps(dict(progress={arm:progress(arm) for arm in selected},
            target=s["steps"],milestones=milestones,release_admitted=False)))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    z=sub.add_parser("prepare")
    for k in ("spec","old-checkout","output"):z.add_argument("--"+k,type=Path,required=True)
    z.add_argument("--source-head",required=True);z.add_argument("--steps",type=int,default=20)
    z.add_argument("--chunk-steps",type=int,default=1)
    z=sub.add_parser("advance")
    for k in ("spec","output"):z.add_argument("--"+k,type=Path,required=True)
    z.add_argument("--arm",action="append",choices=ARMS+OPTIONAL_ARMS)
    z.add_argument("--prefix",type=int,default=32);z.add_argument("--rounds",type=int,default=4)
    z.add_argument("--sigma",type=float,default=.001);z.add_argument("--eval-rows",type=int,default=4)
    z.add_argument("--workers",type=int,default=2)
    z.add_argument("--chunks",type=int,default=1);z.add_argument("--every",type=int,default=5)
    z.add_argument("--timeout",type=float,default=90)
    a=p.parse_args();(prepare if a.action=="prepare" else advance)(a)
if __name__=="__main__":main()
