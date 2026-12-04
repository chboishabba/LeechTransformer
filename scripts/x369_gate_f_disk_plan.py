"""Read-only Gate F checkpoint budget, from ACTUAL completed pilot receipts.

No deletion, checkpoint relocation, sparse-file assumptions or automatic
promotion. The full-chain reader still requires every committed .pt.
The estimate is a planning allowance, not an upper bound on future file size.
"""
import argparse,json,math,shutil
from pathlib import Path
from scripts.x369_geometric_p0 import chain
from scripts.x369_corpus_admission import require,strict_json
from scripts.gfx803_moe_gpu_gate import file_sha256 as sha
from scripts.x369_p0_learner import run_lock

def chain_work(sizes,count):
    """Nominal logical checkpoint bytes for one full prior-chain scan per
    training child, at fixed checkpoint sizes. No physical I/O or time claim.
    Evaluation, extra startup/report scans, receipt/trace parsing and model
    loads are excluded; later checkpoint sizes can differ.
    """
    require(type(count)is int and count>0 and bool(sizes)
        and all(type(v)is int and v>0 for v in sizes),"chain work")
    scans=count*(count-1)//2
    return dict(training_child_prior_checkpoint_hashes_per_arm=scans,
        training_child_nominal_hash_bytes=[scans*v for v in sizes],
        last_training_child_nominal_prior_hash_bytes=[(count-1)*v for v in sizes],
        full_chain_nominal_hash_bytes=[count*v for v in sizes],
        fixed_checkpoint_size_assumption=True,physical_io_certified=False,
        includes_evaluation_or_trace_cost=False,timeout_fit_certified=False)

def plan(sizes,steps,chunk,free,reserve=4*1024**3,margin=1.25):
    require(bool(sizes) and all(type(v)is int and v>0 for v in sizes)
        and type(steps)is int and type(chunk)is int and steps>=chunk>0
        and type(free)is int and free>=0 and type(reserve)is int and reserve>=0
        and math.isfinite(margin) and margin>=1,"disk budget")
    count=(steps+chunk-1)//chunk
    per_arm=[math.ceil(v*margin) for v in sizes]
    # One extra largest checkpoint for temporary publication allowance.
    total=count*sum(per_arm)+max(per_arm)
    return dict(checkpoints_per_arm=count,observed_checkpoint_sizes=sizes,
        planned_checkpoint_sizes=per_arm,planned_checkpoint_bytes=total,
        reserve_bytes=reserve,free_bytes=free,estimated_remaining_bytes=free-total,
        estimated_fits=free>=total+reserve,margin=margin,
        upper_bound_certified=False,includes_existing_run_bytes=False,
        future_receipt_bytes_in_reserve=True,deleted=False,
        observed_size_chain_work=chain_work(sizes,count),
        planning_size_chain_work=chain_work(per_arm,count))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent-run",type=Path,action="append",required=True)
    p.add_argument("--destination",type=Path,required=True)
    p.add_argument("--steps",type=int,default=1000);p.add_argument("--chunk-steps",type=int,default=2)
    p.add_argument("--reserve-gib",type=int,default=4);p.add_argument("--margin",type=float,default=1.25)
    a=p.parse_args();sizes=[];parents=[]
    for root in a.parent_run:
        root=root.resolve(strict=True)
        with run_lock(root):
            r=strict_json((root/"registration.json").read_bytes());end,q=chain(root,r)
            require(q is not None and end==r["schedule"][-1],"completed parent chain")
            cp=root/f"step_{end:06d}.pt"
            sizes.append(cp.stat().st_size);parents.append(dict(run=str(root),step=end,checkpoint_sha256=q["checkpoint_sha256"]))
    d=a.destination.resolve()
    while not d.exists():d=d.parent
    result=plan(sizes,a.steps,a.chunk_steps,shutil.disk_usage(d).free,a.reserve_gib*1024**3,a.margin)
    result.update(schema="x369.gate-f-disk-plan.v1",parents=parents,destination=str(a.destination.resolve()),
        filesystem_probe=str(d),scope="estimated new checkpoint bytes; no changes to existing runs")
    print(json.dumps(result,indent=2,allow_nan=False))
    if not result["estimated_fits"]:raise SystemExit(2)
if __name__=="__main__":main()
