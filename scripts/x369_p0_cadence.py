"""Run the accepted geometric learner at fixed sparse evaluation cadence.

This is a local orchestrator, not a second trainer. Old learner source
and private registration are immutable; eval receipts remain separate.
Every training child and every evaluation shard has a <=90s deadline.
"""
import argparse,json,math,subprocess,sys
from pathlib import Path

EVAL=Path(__file__).resolve().with_name("x369_p0_pinned_eval.py")

def milestones(schedule,every):
    if not schedule or every<1:raise ValueError("evaluation cadence")
    return [0]+[t for i,t in enumerate(schedule,1) if i%every==0 or i==len(schedule)]

def coverage(trace,nrows):
    """Count the actual registered sampler draws, not inferred epochs."""
    if type(nrows) is not int or nrows<=0:raise ValueError("training row count")
    seen=set();draws=0
    for v in trace:
        indices=v["row_indices"]
        if not indices or any(type(i) is not int or not 0<=i<nrows for i in indices):
            raise ValueError("invalid sampler draw")
        seen.update(indices);draws+=len(indices)
    return dict(training_rows=nrows,row_draws=draws,distinct_rows_seen=len(seen),
                row_coverage=len(seen)/nrows,equivalent_passes=draws/nrows)

def run(a):
    from scripts.x369_corpus_admission import strict_json,require
    from scripts.gfx803_moe_gpu_gate import file_sha256 as sha
    from scripts.run_x369_ordered_campaign import exclusive_json
    from scripts.x369_p0_learner import run_lock
    s=strict_json(a.spec.read_bytes())
    require(s["schema"]=="x369.p0-active.v1" and 1<=a.chunks<=100 and
            0<a.timeout<=90 and a.every>0 and a.shard_rows>0,"budget")
    sched=list(range(s["chunk_steps"],s["steps"],s["chunk_steps"]))+[s["steps"]]
    ev=milestones(sched,a.every)
    require(a.output!=a.run and not a.output.is_relative_to(a.run) and
            not a.run.is_relative_to(a.output),"separate observer directory")
    reg=dict(schema="x369.p0-cadence.v1",spec_sha256=sha(a.spec),
        source_head=s["source_head"],run=str(a.run),schedule=sched,evaluate_steps=ev,
        shard_rows=a.shard_rows,release_admitted=False)
    probe="""import json,sys
from pathlib import Path
from scripts.x369_p0_learner import active_state
from scripts.x369_corpus_admission import strict_json,require
from scripts.x369_source_acceptance import source_identity
s=strict_json(Path(sys.argv[1]).read_bytes())
source_identity(Path.cwd(),s['source_head'])
step,last,reg=active_state(Path(sys.argv[2]),s)
print(json.dumps({'step':step,'registered':reg is not None,
 'trace':[] if last is None else last['trace']}))
"""
    def state():
        q=subprocess.run([sys.executable,"-c",probe,str(a.spec),str(a.run)],
            cwd=a.checkout,check=True,capture_output=True,text=True,timeout=a.timeout)
        return json.loads(q.stdout)
    def train():
        subprocess.run([sys.executable,"-m","scripts.x369_p0_learner","train",
            "--spec",str(a.spec),"--output",str(a.run),"--timeout",str(a.timeout)],
            cwd=a.checkout,check=True)
    def evaluate(t):
        d=a.output/f"dev_{t:06d}"
        # The evaluator itself bounds each shard, so do not wrap the
        # whole multi-shard operation in a second 90-second deadline.
        subprocess.run([sys.executable,str(EVAL),"--checkout",str(a.checkout),
            "--spec",str(a.spec),"--run",str(a.run),"--step",str(t),
            "--output",str(d),"--shard-rows",str(a.shard_rows),
            "--timeout",str(a.timeout)],cwd=a.checkout,check=True)
    with run_lock(a.output):
        a.output.mkdir(parents=True,exist_ok=True);mp=a.output/"cadence.json"
        if mp.exists():require(strict_json(mp.read_bytes())==reg,"cadence changed")
        else:
            require(not any(a.output.iterdir()),"unregistered observer output")
            exclusive_json(mp,reg)
        q=state()
        # A fresh old-source registration is created by first train.
        # Baseline eval then reconstructs exact initial warm state.
        # No dev-based decisions or updates to that state occur.
        def pending(q):
            if not q["registered"]:return
            for t in ev:
                if t<=q["step"] and not (a.output/f"dev_{t:06d}"/"development.json").exists():
                    evaluate(t)
        pending(q)
        for _ in range(a.chunks):
            if q["step"]==s["steps"]:break
            old=q["step"];train();q=state()
            require(q["step"]==sched[sched.index(old)+1] if old else q["step"]==sched[0],
                    "unexpected concurrent progress")
            pending(q)
        require(sha(a.spec)==reg["spec_sha256"],"spec changed")
        points=[];tokens=0;train_seconds=0.
        for v in q["trace"]:
            tokens+=v["target_tokens"];train_seconds+=v["train_step_seconds"]
            points.append(dict(step=v["step"],tokens=tokens,train_seconds=train_seconds,ce=v["train_loss_nats"],
                perplexity=math.exp(v["train_loss_nats"]),tokens_per_second=v["train_tokens_per_second"],
                peak_bytes=v["gpu_peak_allocated_bytes"]))
        development=[]
        for t in ev:
            p=a.output/f"dev_{t:06d}"/"development.json"
            if not p.exists():continue
            v=strict_json(p.read_bytes());i=v["identity"]
            h=None if t==0 else sha(a.run/"training"/f"dense_step_{t:06d}.pt")
            require(t<=q["step"] and i["step"]==t and i["checkpoint_sha256"]==h and
                    i["registration_sha256"]==sha(a.run/"p0-registration.json") and
                    i["ids_sha256"]==s["dev_ids"]["sha256"] and
                    v["full_development_coverage"] is True,"evaluation identity")
            development.append(dict(step=t,ce=v["ce_nats"],perplexity=v["perplexity"],
                target_tokens=v["target_tokens"],top1=v["top1_correct"]/v["target_tokens"]))
        import numpy as np
        tr=(a.spec.parent/s["train_ids"]["path"]).resolve(strict=True)
        require(sha(tr)==s["train_ids"]["sha256"],"training array identity")
        rows=np.load(tr,mmap_mode="r",allow_pickle=False)
        require(rows.ndim==2 and rows.shape[0]>0,"training array shape")
        result=dict(schema="x369.p0-cadence-curves.v1",cadence_sha256=sha(mp),
            step=q["step"],target=s["steps"],training=points,development=development,
            sampler_coverage=coverage(q["trace"],len(rows)),
            planned_development_steps=ev,release_admitted=False)
        out=a.output/f"curves_{q['step']:06d}.json"
        if out.exists():require(strict_json(out.read_bytes())==result,"curve snapshot changed")
        else:exclusive_json(out,result)
        print(json.dumps(result,allow_nan=False))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("checkout","spec","run","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--chunks",type=int,default=5);p.add_argument("--every",type=int,default=5)
    p.add_argument("--shard-rows",type=int,default=4);p.add_argument("--timeout",type=float,default=90)
    a=p.parse_args()
    for k in ("checkout","spec","run","output"):setattr(a,k,getattr(a,k).resolve())
    run(a)
if __name__=="__main__":main()
