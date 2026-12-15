"""Bounded fixed 3 x 3 ordinary corpus route-architecture campaign."""
import argparse,json,subprocess,sys
from pathlib import Path
from models.x369_fair_c3_residual import R4_GEOMETRIES
from scripts.x369_corpus_admission import require,strict_json
from scripts.gfx803_moe_gpu_gate import file_sha256
from scripts.run_x369_ordered_campaign import exclusive_json

ROOT=Path(__file__).resolve().parents[1]
SEEDS=(41,42,43)
def registration(a):
    return dict(schema="x369.ordinary-r4-registration.v1",head=a.source_head,
        donor_sha256=a.teacher_sha256,config_sha256=a.config_sha256,
        train_sha256=a.train_ids_sha256,dev_sha256=a.dev_ids_sha256,
        arms=list(R4_GEOMETRIES),seeds=list(SEEDS),lr=a.lr,clip=a.clip,
        schedule=list(range(a.chunk_steps,a.steps,a.chunk_steps))+[a.steps],
        release_admitted=False)

def inspect(d,reg,arm,seed):
    m=d/"manifest.json"
    if not m.exists():
        require(not d.exists() or not any(d.iterdir()),"unregistered nonempty arm")
        return 0,None
    s=strict_json(m.read_bytes())
    require(s["schema"]=="x369.ordinary-r4.v1" and s["geometry"]==arm and s["seed"]==seed
            and s["source"]["head"]==reg["head"] and s["release_admitted"] is False
            and all(s[k]==reg[k] for k in ("donor_sha256","config_sha256","train_sha256",
                "dev_sha256","schedule","lr","clip")),"arm registration changed")
    prev=0;gap=False
    for t in reg["schedule"]:
        rp=d/f"receipt_{t:06d}.json";cp=d/f"delta_{t:06d}.pt"
        if not rp.exists():
            require(not cp.exists(),"orphan delta");gap=True;continue
        require(not gap and cp.exists(),"noncontiguous receipts")
        q=strict_json(rp.read_bytes())
        require(q["identity"]==s and q["start_step"]==prev and q["step"]==t and
                q["sha256"]==file_sha256(cp) and q["release_admitted"] is False,"arm receipt identity")
        prev=t
    return prev,s

def run(a):
    require(min(a.steps,a.chunk_steps,a.chunks)>0 and 0<a.hard_timeout<=90,"budget")
    for p,h in ((a.teacher,a.teacher_sha256),(a.train_ids,a.train_ids_sha256),(a.dev_ids,a.dev_ids_sha256)):
        require(file_sha256(p)==h,"input identity")
    require(bool(a.config)==bool(a.config_sha256) and
            (not a.config or file_sha256(a.config)==a.config_sha256),"config identity")
    reg=registration(a);a.output.mkdir(parents=True,exist_ok=True)
    mp=a.output/"registration.json"
    if mp.exists():require(strict_json(mp.read_bytes())==reg,"registration changed")
    else:exclusive_json(mp,reg)
    keys=[(arm,seed) for seed in SEEDS for arm in R4_GEOMETRIES]
    for _ in range(a.chunks):
        states=[inspect(a.output/f"{arm}_{seed}",reg,arm,seed) for arm,seed in keys]
        signatures={(s["initial_probe_sha256"],s["frozen_sha256"],s["parameter_count"],
                     json.dumps(s["runtime"],sort_keys=True)) for _,s in states if s is not None}
        require(len(signatures)<=1,"initial function/base/capacity/runtime mismatch")
        if all(t==a.steps for t,_ in states):
            print(json.dumps(dict(status="COMPLETE",trajectories=len(keys))),flush=True);return
        k=min(range(len(keys)),key=lambda i:states[i][0]);arm,seed=keys[k]
        cmd=[sys.executable,"-m","scripts.x369_ordinary_r4","--geometry",arm,
             "--seed",str(seed),"--output",str((a.output/f"{arm}_{seed}").resolve())]
        for name in ("teacher","teacher_sha256","config","config_sha256","train_ids",
                     "train_ids_sha256","dev_ids","dev_ids_sha256","source_head",
                     "steps","chunk_steps","lr","clip"):
            v=getattr(a,name)
            if v is not None:cmd.extend(["--"+name.replace("_","-"),str(v.resolve() if isinstance(v,Path) else v)])
        try:subprocess.run(cmd,cwd=ROOT,check=True,timeout=a.hard_timeout)
        except subprocess.TimeoutExpired as e:raise RuntimeError("hard deadline; inspect any orphan") from e
        t,_=inspect(a.output/f"{arm}_{seed}",reg,arm,seed)
        require(t>states[k][0],"child did not advance")
        print(json.dumps(dict(status="IN_PROGRESS",geometry=arm,seed=seed,step=t)),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("teacher","config","train-ids","dev-ids","output"):
        p.add_argument("--"+k,type=Path,required=k!="config")
    for k in ("teacher","config","train-ids","dev-ids"):
        p.add_argument("--"+k+"-sha256",required=k!="config")
    p.add_argument("--source-head",required=True)
    for k,v in (("steps",200),("chunk-steps",10),("chunks",9)):
        p.add_argument("--"+k,type=int,default=v)
    for k,v in (("lr",1e-4),("clip",1.),("hard-timeout",90.)):
        p.add_argument("--"+k,type=float,default=v)
    run(p.parse_args())
if __name__=="__main__":main()
