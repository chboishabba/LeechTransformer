"""Fixed fresh/warm x geometry loss pilot, 3 seeds, bounded child execution."""
import argparse,json,subprocess,sys
from pathlib import Path
from scripts.x369_corpus_admission import require,strict_json
from scripts.gfx803_moe_gpu_gate import file_sha256
from scripts.run_x369_ordered_campaign import exclusive_json
ARMS=("fresh_off","fresh_on","warm_off","warm_on")
SEEDS=(41,42,43)
ROOT=Path(__file__).resolve().parents[1]

def registration(a):
    return dict(schema="x369.matched-dense-registration.v1",head=a.source_head,
        teacher_sha256=a.teacher_sha256,config_sha256=a.config_sha256,
        train_ids_sha256=a.train_ids_sha256,arms=list(ARMS),seeds=list(SEEDS),
        schedule=list(range(a.chunk_steps,a.steps,a.chunk_steps))+[a.steps],
        batch=a.batch,learning_rate=a.learning_rate,grad_clip=a.grad_clip,
        geometry_weight=a.geometry_weight,heldout_selection=False)

def inspect(d,reg,arm,seed):
    m=d/"manifest.json"
    if not m.exists():
        require(not d.exists() or not any(d.iterdir()),"unregistered nonempty child")
        return 0,None
    x=strict_json(m.read_bytes());s=x["settings"]
    require(x["schedule"]==reg["schedule"] and s["kind"]=="x369.matched-dense-corpus.v1"
            and s["arm"]==arm and s["seed"]==seed and s["source"]["head"]==reg["head"]
            and s["teacher_sha256"]==reg["teacher_sha256"]
            and s["train_tokens_sha256"]==reg["train_ids_sha256"]
            and s["config_sha256"]==reg["config_sha256"] and s["batch"]==reg["batch"]
            and s["lr"]==reg["learning_rate"] and s["grad_clip"]==reg["grad_clip"]
            and s["geometry_weight"]==reg["geometry_weight"]
            and s["lambda_geo"]==(reg["geometry_weight"] if arm.endswith("_on") else 0.)
            and s["heldout_selection"] is False,"child registration mismatch")
    prev=0;gap=False;last=None
    for t in reg["schedule"]:
        rp=d/f"receipt_{t:06d}.json";cp=d/f"dense_step_{t:06d}.pt"
        if not rp.exists():
            require(not cp.exists(),"orphan checkpoint");gap=True;continue
        require(not gap and cp.exists(),"noncontiguous receipt")
        q=strict_json(rp.read_bytes())
        require(q["settings"]==s and q["start_step"]==prev and q["end_step"]==t
                and q["checkpoints_written"][-1]["sha256"]==file_sha256(cp)
                and q["heldout_selection"] is False,"child receipt mismatch")
        prev=t;last=q
    return prev,s

def run(a):
    require(min(a.steps,a.chunk_steps,a.batch,a.chunks)>0 and 0<a.hard_timeout<=90,"scope")
    for p,h in ((a.teacher,a.teacher_sha256),(a.train_ids,a.train_ids_sha256)):
        require(file_sha256(p)==h,"input identity")
    require(bool(a.config)==bool(a.config_sha256) and
            (not a.config or file_sha256(a.config)==a.config_sha256),"config identity")
    reg=registration(a);a.output.mkdir(parents=True,exist_ok=True)
    mp=a.output/"registration.json"
    if mp.exists():require(strict_json(mp.read_bytes())==reg,"registration changed")
    else:exclusive_json(mp,reg)
    keys=[(arm,seed) for seed in SEEDS for arm in ARMS]
    for _ in range(a.chunks):
        states=[inspect(a.output/f"{arm}_{seed}",reg,arm,seed) for arm,seed in keys]
        initial={}
        for (arm,seed),(_,s) in zip(keys,states):
            if s is None:continue
            k=(arm.split("_")[0],seed)
            val=(s["initial_model_sha256"],s["parameter_count"])
            require(initial.setdefault(k,val)==val,"geometry pair initial state differs")
        if all(t==a.steps for t,_ in states):
            print(json.dumps(dict(status="COMPLETE",trajectories=len(keys))),flush=True);return
        k=min(range(len(keys)),key=lambda j:states[j][0]);arm,seed=keys[k]
        cmd=[sys.executable,"-m","scripts.x369_matched_dense_corpus","--arm",arm,
             "--seed",str(seed),"--output",str((a.output/f"{arm}_{seed}").resolve())]
        for name in ("teacher","teacher_sha256","config","config_sha256","train_ids",
                     "train_ids_sha256","source_head","steps","chunk_steps","batch",
                     "learning_rate","grad_clip","geometry_weight"):
            v=getattr(a,name)
            if v is not None:cmd.extend(["--"+name.replace("_","-"),str(v.resolve() if isinstance(v,Path) else v)])
        try:subprocess.run(cmd,cwd=ROOT,check=True,timeout=a.hard_timeout)
        except subprocess.TimeoutExpired as e:raise RuntimeError("hard deadline; retain and inspect any orphan") from e
        t,_=inspect(a.output/f"{arm}_{seed}",reg,arm,seed)
        require(t>states[k][0],"child did not advance")
        print(json.dumps(dict(status="IN_PROGRESS",arm=arm,seed=seed,step=t)),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("teacher","config","train-ids","output"):
        p.add_argument("--"+k,type=Path,required=k!="config")
    for k in ("teacher","config","train-ids"):
        p.add_argument("--"+k+"-sha256",required=k!="config")
    p.add_argument("--source-head",required=True)
    for k,v in (("steps",200),("chunk-steps",25),("batch",2),("chunks",12)):
        p.add_argument("--"+k,type=int,default=v)
    for k,v in (("learning-rate",3e-4),("grad-clip",1.),("geometry-weight",.01),("hard-timeout",90.)):
        p.add_argument("--"+k,type=float,default=v)
    run(p.parse_args())
if __name__=="__main__":main()
