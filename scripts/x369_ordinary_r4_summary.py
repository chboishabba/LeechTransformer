"""Reconcile ordinary route-pilot receipts without selecting on development."""
import argparse,json
from pathlib import Path
from scripts.run_x369_ordinary_r4 import inspect,SEEDS,R4_GEOMETRIES
from scripts.train_lila_dense_gpu_smoke import deterministic_indices
from scripts.x369_corpus_admission import require,strict_json
from scripts.gfx803_moe_gpu_gate import file_sha256
from scripts.run_x369_ordered_campaign import exclusive_json

def summarize(root,reg,nrows):
    require(nrows>0,"training row count")
    series=[];table={};sig=set();token_counts={}
    for seed in SEEDS:
        for arm in R4_GEOMETRIES:
            d=root/f"{arm}_{seed}"
            last,s=inspect(d,reg,arm,seed)
            records=[];elapsed=0.;tokens=0
            if s is not None:
                sig.add((s["initial_probe_sha256"],s["frozen_sha256"],s["parameter_count"],
                         json.dumps(s["runtime"],sort_keys=True)))
            prev=0
            for t in reg["schedule"]:
                if t>last:break
                q=strict_json((d/f"receipt_{t:06d}.json").read_bytes())
                trace=q["chunk_trace"]
                require(len(trace)==t-prev and all(v["step"]==prev+i+1 and
                         v["row"]==deterministic_indices(nrows,1,prev+i+1,seed)[0]
                         for i,v in enumerate(trace)),"sampling mismatch")
                for v in trace:
                    k=(seed,v["step"])
                    require(token_counts.setdefault(k,v["target_tokens"])==v["target_tokens"],"token budget")
                    tokens+=v["target_tokens"]
                elapsed+=q["train_seconds"];prev=t
                score=q["development"]
                record=dict(step=t,delta_sha256=q["sha256"],development=score,
                            train_seconds=elapsed,target_tokens=tokens,
                            peak_allocated_bytes=q["peak_allocated_bytes"])
                records.append(record);table[arm,seed,t]=record
            series.append(dict(geometry=arm,seed=seed,records=records,
                           missing_steps=[t for t in reg["schedule"] if t>last]))
    require(len(sig)<=1,"initial parity/capacity/runtime mismatch")
    pairs=[]
    for seed in SEEDS:
        for t in reg["schedule"]:
            keys=[(arm,seed,t) for arm in R4_GEOMETRIES]
            if not all(k in table for k in keys):continue
            a,b,c=[table[k] for k in keys]
            require(len({x["target_tokens"] for x in (a,b,c)})==1,"token budget")
            scores=[x["development"] for x in (a,b,c)]
            require(len({(x["target_tokens"],len(x["per_row_ce_nats"])) for x in scores})==1,
                    "development domain")
            x,y,z=[s["ce_nats"] for s in scores]
            pairs.append(dict(seed=seed,step=t,coherent_minus_c2_ce=y-x,
                mixed_minus_c2_ce=z-x,coherent_minus_mixed_ce=y-z,
                coherent_minus_mixed_per_row=[u-v for u,v in zip(
                scores[1]["per_row_ce_nats"],scores[2]["per_row_ce_nats"])]))
    return dict(schema="x369.ordinary-r4-summary.v1",trajectories=series,paired_comparisons=pairs,
                complete=all(not x["missing_steps"] for x in series),
                semantic_action_certified=False,release_admitted=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--registration-sha256",required=True)
    p.add_argument("--training-rows",type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();mp=a.root/"registration.json"
    require(file_sha256(mp)==a.registration_sha256,"registration identity")
    reg=strict_json(mp.read_bytes());require(reg["schema"]=="x369.ordinary-r4-registration.v1"
        and reg["arms"]==list(R4_GEOMETRIES) and reg["seeds"]==list(SEEDS),"registration schema")
    out=summarize(a.root,reg,a.training_rows);out["registration_sha256"]=a.registration_sha256
    exclusive_json(a.output,out)
if __name__=="__main__":main()
