"""Fixed 5-arm x 3-seed driver for the historical seed training pilot.
No selection from composition scores; one hard-bounded child per chunk.
"""
import argparse,json,subprocess,sys
from pathlib import Path
from scripts.x369_corpus_admission import require
from scripts.run_x369_ordered_campaign import exclusive_json,sha
ARMS=("fresh","warm","equivariant","residual","equivariant_plus_null")
AFFINE_ARMS=("fresh","warm","equivariant","residual","relative_phase")
SCOPES=("seed","experts","transitions","readout","joint")
SEEDS=(41,42,43)
ROOT=Path(__file__).resolve().parents[1]

def plan(a):
    schedule=sorted({0,a.steps,*range(a.chunk_steps,a.steps,a.chunk_steps)})
    return dict(schema="x369.historical-seed-pilot.v1",head=a.source_head,
        donor_sha256=a.sha256,phase_manifest_sha256=a.phase_manifest_sha256,
        phase_receipt_sha256=a.phase_receipt_sha256,scope=getattr(a,"scope","seed"),arms=list(ARMS if getattr(a,"scope","seed")=="seed" else AFFINE_ARMS),seeds=list(SEEDS),
        schedule=schedule,batch_size=a.batch_size,contexts=a.contexts,null_seed=a.null_seed,
        optimizer_policy="reset_all_arms",heldout_selection=False)

def progress(d,registration,arm,seed):
    from scripts.run_x369_phase_trajectory_gpu import receipts
    m=d/"manifest.json"
    if not m.exists():
        require(not d.exists() or not any(d.iterdir()),"unregistered nonempty arm")
        return -1
    i=json.loads(m.read_text())
    require(i["kind"]=="x369_historical_seed_training.v1" and i["arm"]==arm and i["seed"]==seed
       and i["source"]["head"]==registration["head"] and i["scope"]==registration["scope"]
       and all(i[k]==registration[k] for k in ("donor_sha256","phase_manifest_sha256",
            "phase_receipt_sha256","schedule","batch_size","contexts","null_seed","optimizer_policy")),
            "foreign child registration")
    found=receipts(d,registration["schedule"],i)
    return found[-1]["step"] if found else -1

def run(a):
    require(min(a.steps,a.chunk_steps,a.batch_size,a.contexts,a.chunks)>0 and
            0<a.hard_timeout<=90,"bounded campaign")
    for p,h in ((a.checkpoint,a.sha256),(a.phase_manifest,a.phase_manifest_sha256),
                (a.phase_receipt,a.phase_receipt_sha256)):
        require(sha(p)==h,"input digest")
    a.output.mkdir(parents=True,exist_ok=True);m=a.output/"registration.json";reg=plan(a)
    if m.exists():require(json.loads(m.read_text())==reg,"registration changed")
    else:exclusive_json(m,reg)
    keys=[(arm,seed) for seed in SEEDS for arm in reg["arms"]]
    for _ in range(a.chunks):
        states=[progress(a.output/f"{arm}_{seed}",reg,arm,seed) for arm,seed in keys]
        if all(t==a.steps for t in states):
            print(json.dumps(dict(status="COMPLETE",completed_steps=sum(states))),flush=True);return
        k=min(range(len(keys)),key=lambda i:states[i]);arm,seed=keys[k]
        cmd=[sys.executable,"-m","scripts.x369_historical_seed_training",
             "--arm",arm,"--seed",str(seed),"--output",str((a.output/f"{arm}_{seed}").resolve())]
        for name in ("checkpoint","phase_manifest","phase_receipt","sha256","source_head",
                     "phase_manifest_sha256","phase_receipt_sha256","steps","chunk_steps",
                     "batch_size","contexts","null_seed","scope"):
            val=getattr(a,name)
            cmd.extend(["--"+name.replace("_","-"),str(val.resolve() if isinstance(val,Path) else val)])
        try:subprocess.run(cmd,cwd=ROOT,check=True,timeout=a.hard_timeout)
        except subprocess.TimeoutExpired as e:
            raise RuntimeError("hard deadline; preserve and inspect any orphan before retry") from e
        t=progress(a.output/f"{arm}_{seed}",reg,arm,seed)
        require(t>states[k],"child did not advance")
        print(json.dumps(dict(status="IN_PROGRESS",arm=arm,seed=seed,step=t)),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","phase-manifest","phase-receipt","output"):
        p.add_argument("--"+k,type=Path,required=True)
    for k in ("sha256","source-head","phase-manifest-sha256","phase-receipt-sha256"):
        p.add_argument("--"+k,required=True)
    for k,v in (("steps",2000),("chunk-steps",100),("batch-size",128),("contexts",2),
                ("null-seed",719),("chunks",15)):
        p.add_argument("--"+k,type=int,default=v)
    p.add_argument("--scope",choices=SCOPES,default="seed")
    p.add_argument("--hard-timeout",type=float,default=90)
    run(p.parse_args())
if __name__=="__main__":main()
