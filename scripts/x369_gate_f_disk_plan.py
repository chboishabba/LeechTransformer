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

def cadence_options(sizes,steps,chunks,free,observations,*,reserve=4*1024**3,margin=1.25,clock_budget=70.):
    """Planning estimates only, not an execution or timeout certificate.
    The rate is measured from a full-chain audit (includes receipt parse).
    Extrapolation assumes fixed checkpoint size and linear per-checkpoint
    audit cost; cumulative trace growth, loads, GPU startup and source
    admission can violate that assumption. Preserve all historical bytes.
    """
    require(len(sizes)==len(observations) and bool(chunks)
        and all(type(c) is int and 1<=c<=steps for c in chunks)
        and math.isfinite(clock_budget) and 0<clock_budget<=90,"cadence options")
    rows=[]
    for c in sorted(set(chunks)):
        q=plan(sizes,steps,c,free,reserve,margin)
        n=q["checkpoints_per_arm"];est=[]
        for o in observations:
            # Missing observations cannot silently become zero.
            keys=("max_step_seconds","audit_seconds_per_checkpoint","max_publish_seconds")
            if not all(type(o.get(k)) in (int,float) and math.isfinite(o[k]) and o[k]>=0 for k in keys):
                est.append(None);continue
            # Worst nominal combination is conservative for shorter final
            # chunks, but NOT a bound on future costs or throughput.
            est.append(margin*(c*o["max_step_seconds"]+(n-1)*o["audit_seconds_per_checkpoint"]+o["max_publish_seconds"]))
        rows.append(dict(chunk_steps=c,checkpoints_per_arm=n,planned_checkpoint_bytes=q["planned_checkpoint_bytes"],
            estimated_disk_fits=q["estimated_fits"],nominal_last_child_seconds=est,
            partial_clock_estimate_fits=None if any(x is None for x in est) else all(x<=clock_budget for x in est),
            timeout_fit_certified=False))
    return dict(options=rows,clock_budget_seconds=clock_budget,observed_costs=observations,
        scope="partial extrapolation: excludes startup/load/admission and future cumulative-trace growth",
        automatic_cadence_selection=False)

def codec_probe(path,expected,base=None,base_expected=None,chunk=1024*1024):
    """Read-only bounded byte codec measurement. No .pt mutation or new
    storage authority. Independent zlib frames (+8 byte frame length)
    model exact bytes, including optimizer/RNG and serialization metadata.
    XOR is optional and only on equal-length actual checkpoints.
    """
    import hashlib,time,zlib,numpy as np
    require(type(chunk) is int and chunk>0,"codec chunk")
    from contextlib import nullcontext
    if base is not None:
        require(base_expected is not None and base.stat().st_size==path.stat().st_size,"codec base")
    raw=hashlib.sha256();reopened=hashlib.sha256();prior=hashlib.sha256()
    xor_open=hashlib.sha256();n=full=delta=frames=0;full_enc=full_dec=xor_enc=xor_dec=0.
    with path.open("rb") as src,(base.open("rb") if base is not None else nullcontext()) as parent:
        while True:
            b=src.read(chunk)
            if not b:break
            n+=len(b);frames+=1;raw.update(b)
            t=time.perf_counter();c=zlib.compress(b,level=1);full_enc+=time.perf_counter()-t
            full+=len(c)+8
            t=time.perf_counter();r=zlib.decompress(c);full_dec+=time.perf_counter()-t
            require(r==b,"full codec replay");reopened.update(r)
            if parent is not None:
                p=parent.read(len(b));require(len(p)==len(b),"codec base extent");prior.update(p)
                t=time.perf_counter()
                x=np.bitwise_xor(np.frombuffer(b,dtype=np.uint8),np.frombuffer(p,dtype=np.uint8)).tobytes()
                c=zlib.compress(x,level=1);xor_enc+=time.perf_counter()-t;delta+=len(c)+8
                t=time.perf_counter();x=zlib.decompress(c)
                r=np.bitwise_xor(np.frombuffer(x,dtype=np.uint8),np.frombuffer(p,dtype=np.uint8)).tobytes()
                xor_dec+=time.perf_counter()-t
                require(r==b,"delta codec replay");xor_open.update(r)
        if parent is not None:require(not parent.read(1),"codec base trailing bytes")
    require(n>0 and raw.hexdigest()==expected==reopened.hexdigest(),"codec checkpoint identity")
    if base is not None:require(prior.hexdigest()==base_expected and xor_open.hexdigest()==expected,"codec delta identity")
    return dict(raw_bytes=n,frames=frames,full_frame_bytes=full,full_encode_seconds=full_enc,full_decode_seconds=full_dec,
        xor_frame_bytes=None if base is None else delta,xor_encode_seconds=None if base is None else xor_enc,
        xor_decode_seconds=None if base is None else xor_dec,chunk_bytes=chunk,checkpoint_sha256=expected,
        base_sha256=base_expected,byte_roundtrip=True,archive_header_bytes_excluded=True,storage_changed=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent-run",type=Path,action="append",required=True)
    p.add_argument("--destination",type=Path,required=True)
    p.add_argument("--steps",type=int,default=1000);p.add_argument("--chunk-steps",type=int,default=2)
    p.add_argument("--reserve-gib",type=int,default=4);p.add_argument("--margin",type=float,default=1.25)
    p.add_argument("--probe-codec",action="store_true",help="read-only actual parent byte roundtrip and compression estimate")
    p.add_argument("--candidate-chunk",action="append",type=int,help="read-only cadence alternatives")
    p.add_argument("--planning-clock",type=float,default=70.)
    a=p.parse_args();sizes=[];parents=[];observations=[]
    for root in a.parent_run:
        root=root.resolve(strict=True)
        with run_lock(root):
            r=strict_json((root/"registration.json").read_bytes());audit={};end,q=chain(root,r,metrics=audit)
            require(q is not None and end==r["schedule"][-1],"completed parent chain")
            cp=root/f"step_{end:06d}.pt"
            sizes.append(cp.stat().st_size);parents.append(dict(run=str(root),step=end,checkpoint_sha256=q["checkpoint_sha256"]))
            trace=q["trace"][r.get("continuation",{}).get("step",0):]
            published=[strict_json((root/f"receipt_{t:06d}.json").read_bytes()).get("checkpoint_metrics") for t in r["schedule"]]
            pub=[v["write_and_serialize_seconds"]+v["reopen_verify_seconds"] for v in published
                if v is not None and all(k in v for k in ("write_and_serialize_seconds","reopen_verify_seconds"))]
            observations.append(dict(max_step_seconds=max((v["seconds"] for v in trace),default=None),
                audit_seconds_per_checkpoint=audit["full_chain_seconds"]/audit["checkpoint_hash_visits"] if audit["checkpoint_hash_visits"] else None,
                max_publish_seconds=max(pub) if len(pub)==len(published) and pub else None))
            parents[-1]["observed_full_chain"]=audit
            if a.probe_codec:
                previous=r["schedule"][-2] if len(r["schedule"])>1 else None
                base=None if previous is None else root/f"step_{previous:06d}.pt"
                digest=None
                if base is not None:
                    if base.stat().st_size!=cp.stat().st_size:base=None
                    else:digest=strict_json((root/f"receipt_{previous:06d}.json").read_bytes())["checkpoint_sha256"]
                parents[-1]["codec_probe"]=codec_probe(cp,q["checkpoint_sha256"],base,digest)
    d=a.destination.resolve()
    while not d.exists():d=d.parent
    result=plan(sizes,a.steps,a.chunk_steps,shutil.disk_usage(d).free,a.reserve_gib*1024**3,a.margin)
    result.update(schema="x369.gate-f-disk-plan.v1",parents=parents,destination=str(a.destination.resolve()),
        filesystem_probe=str(d),scope="estimated new checkpoint bytes; no changes to existing runs")
    if a.candidate_chunk:
        result["cadence"]=cadence_options(sizes,a.steps,a.candidate_chunk,result["free_bytes"],observations,
            reserve=result["reserve_bytes"],margin=a.margin,clock_budget=a.planning_clock)
    print(json.dumps(result,indent=2,allow_nan=False))
    if not result["estimated_fits"]:raise SystemExit(2)
if __name__=="__main__":main()
