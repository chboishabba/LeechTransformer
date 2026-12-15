"""Exact actual-learner continuation comparison, not synthetic optimizer parity.

The two probe campaigns start from the same admitted warm source and
registered learning settings. One executes the horizon in one child,
the other in two fresh children. Clocks are intentionally not equated.
"""
import argparse,copy,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def exact_tree(a,b):
    import torch
    if isinstance(a,torch.Tensor) or isinstance(b,torch.Tensor):
        if not (isinstance(a,torch.Tensor) and isinstance(b,torch.Tensor)
                and a.dtype==b.dtype and a.shape==b.shape and a.layout==b.layout):
            return False
        return torch.equal(a.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
                           b.detach().cpu().contiguous().reshape(-1).view(torch.uint8))
    if type(a) is not type(b):return False
    if isinstance(a,dict):return a.keys()==b.keys() and all(exact_tree(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(exact_tree(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        import struct
        return struct.pack("!d",a)==struct.pack("!d",b)
    return a==b

def match_payloads(a,b):
    keys=("model_state_dict","optimizer_state_dict","rng_state","config","step")
    out={k:exact_tree(a[k],b[k]) for k in keys}
    # Trace timing is intentionally not identical; compare actual sampler
    # and observed token count, with state equality paying update parity.
    def sampling(p):
        return [(q["step"],q["row_indices"],q["target_tokens"]) for q in p["trace"]]
    out["sampler"]=sampling(a)==sampling(b)
    return out

def match_learning_decisions(a,b):
    """Exact registered proposal/decision projection, excluding work clocks
    and cache telemetry. Checkpoint state remains the primary authority.
    """
    fields=("step","row_indices","target_tokens","parameter","accepted",
        "train_ce_before","train_ce_after","objective_before","objective_after",
        "parameter_delta_norm","baseline_route_guard","winning_route_guard","schedule")
    trial_fields=("sign","changed","status","native_objective","source_objective","source_guard")
    def project(payload):
        out=[]
        for q in payload["trace"]:
            v={k:q[k] for k in fields if k in q}
            p=q.get("native_proposal")
            if p is not None:
                v["native_proposal"]={k:p[k] for k in ("kind","terminal","proposal_cap","skipped") if k in p}
                v["native_proposal"]["trials"]=[{k:t[k] for k in trial_fields if k in t} for t in p.get("trials",[])]
            out.append(v)
        return out
    from scripts.x369_corpus_admission import trace_equal
    return trace_equal(project(a),project(b))

def run(a):
    from scripts.x369_corpus_admission import strict_json,require,trace_equal
    from scripts.gfx803_moe_gpu_gate import file_sha256 as sha
    from scripts.x369_geometric_p0 import chain
    from scripts.x369_p0_active import admission
    from scripts.x369_source_acceptance import source_identity
    from scripts.run_x369_ordered_campaign import exclusive_json
    from scripts.x369_p0_learner import run_lock
    import torch
    s=strict_json(a.spec.read_bytes())
    require("continuation" not in s and 1<=a.split<a.steps<=32 and 0<a.timeout<=90
        and a.steps==2*a.split and a.method not in ("process_federated","federated"),
        "fresh actual parity probe, two equal split chunks")
    source_identity(ROOT,s["source_head"])
    paths=admission(s,a.spec.resolve().parent)
    root=a.output.resolve()
    with run_lock(root):
        root.mkdir(parents=True,exist_ok=True)
        plan=dict(spec_sha256=sha(a.spec),source_head=s["source_head"],steps=a.steps,
            split=a.split,method=a.method,objective=a.objective,prefix=a.prefix,
            rounds=a.rounds,sigma=a.sigma,eval_rows=a.eval_rows,timeout=a.timeout)
        if getattr(a,"resident_checkpoint_parity",False):plan["resident_checkpoint_parity"]=True
        mp=root/"probe.json"
        if mp.exists():require(strict_json(mp.read_bytes())==plan,"resume probe changed")
        else:
            require(not any(root.iterdir()),"new resume probe directory")
            exclusive_json(mp,plan)
        results={}
        resident_trial=getattr(a,"resident_checkpoint_parity",False)
        if resident_trial:
            require(a.method=="adaptive_unified" and a.objective=="ar"
                and (s.get("spv_forward") or {}).get("kind")=="resident_ar_consumer_cut_v2",
                "resident parity uses original consumer-cut AR")
        variants=[("uninterrupted",a.steps),("split",a.split)]
        if resident_trial:variants.append(("resident_split",a.split))
        for label,chunk in variants:
            spec=copy.deepcopy(s);spec.pop("checkpoint_retention",None)
            # Timing is not a state equivalence obligation; actual registered
            # update and production chunks enforce the original floor.
            spec.pop("min_training_tok_s",None)
            spec.update(steps=a.steps,chunk_steps=chunk)
            for k,v in paths.items():spec[k]["path"]=str(v)
            for k in ("paired_training","evaluation_plan"):
                if k in spec:
                    path=(a.spec.resolve().parent/spec[k]["path"]).resolve(strict=True)
                    require(sha(path)==spec[k]["sha256"],"probe auxiliary asset")
                    spec[k]["path"]=str(path)
            sp=root/(label+".json");d=root/label
            if sp.exists():require(strict_json(sp.read_bytes())==spec,"probe variant changed")
            else:exclusive_json(sp,spec)
            regp=d/"registration.json"
            for _ in range(a.steps//chunk):
                end=chain(d,strict_json(regp.read_bytes()))[0] if regp.exists() else 0
                if end==a.steps:break
                cmd=[sys.executable,"-m","scripts.x369_geometric_p0","train",
                    "--spec",str(sp),"--output",str(d),"--method",a.method,
                    "--objective",a.objective,"--prefix",str(a.prefix),
                    "--rounds",str(a.rounds),"--sigma",str(a.sigma),"--eval-rows",str(a.eval_rows)]
                if label=="resident_split":
                    require(end==0,"resident parity must run both chunks in one child; use new output after interruption")
                    cmd+=["--resident-chunks","2"]
                from scripts.x369_device_lease import check_available,supervised_run
                check_available()
                supervised_run(cmd,cwd=ROOT,timeout=a.timeout)
            reg=strict_json(regp.read_bytes());end,q=chain(d,reg)
            require(end==a.steps,"probe incomplete")
            cp=d/f"step_{end:06d}.pt"
            payload=torch.load(cp,map_location="cpu",weights_only=True)
            require(payload["registration_sha256"]==sha(regp) and payload["step"]==end
                    and trace_equal(payload["trace"],q["trace"]),"probe state identity")
            results[label]=(reg,payload,sha(cp))
        ar,ap,ah=results["uninterrupted"];br,bp,bh=results["split"]
        for k in ("source","runtime","objective","method","prefix","rounds","sigma",
                  "initial_model_sha256","transfer","execution","trainable"):
            require(ar[k]==br[k],"probe registered mismatch "+k)
        matches=match_payloads(ap,bp)
        q=dict(plan=plan,checks=matches,passed=all(matches.values()),native_registered_paths=True,
            checkpoint_sha256=dict(uninterrupted=ah,split=bh),
            full_horizon_competence_claimed=False,release_admitted=False)
        if resident_trial:
            rr,rp,rh=results["resident_split"]
            for k in ("source","runtime","objective","method","prefix","rounds","sigma",
                      "initial_model_sha256","transfer","execution","trainable","schedule"):
                require(rr[k]==br[k],"resident probe registered mismatch "+k)
            midpoint={}
            for label in ("split","resident_split"):
                d=root/label
                cp=d/f"step_{a.split:06d}.pt"
                receipt=strict_json((d/f"receipt_{a.split:06d}.json").read_bytes())
                require(receipt["checkpoint_sha256"]==sha(cp),"resident midpoint bytes")
                midpoint[label]=torch.load(cp,map_location="cpu",weights_only=True)
                require(midpoint[label]["registration_sha256"]==sha(d/"registration.json")
                    and midpoint[label]["step"]==a.split
                    and trace_equal(midpoint[label]["trace"],receipt["trace"]),"resident midpoint authority")
            d=root/"resident_split"
            first=strict_json((d/f"receipt_{a.split:06d}.json").read_bytes()).get("resident_session")
            final_session=strict_json((d/f"receipt_{a.steps:06d}.json").read_bytes()).get("resident_session")
            require(isinstance(first,dict) and isinstance(final_session,dict)
                and first.get("backend_retained_after_checkpoint") is True
                and final_session.get("backend_retained_after_checkpoint") is False
                and first.get("targets")==[a.split,a.steps] and first.get("first_step")==0
                and bool(first.get("session_id")) and bool(first.get("lease_attempt_id"))
                and {k:v for k,v in first.items() if k!="backend_retained_after_checkpoint"}
                    =={k:v for k,v in final_session.items() if k!="backend_retained_after_checkpoint"},
                "same resident session evidence at both checkpoints")
            mid=match_payloads(midpoint["split"],midpoint["resident_split"])
            final=match_payloads(bp,rp)
            mid["learning_decisions"]=match_learning_decisions(midpoint["split"],midpoint["resident_split"])
            final["learning_decisions"]=match_learning_decisions(bp,rp)
            q.update(resident_midpoint_checks=mid,resident_final_checks=final,
                passed=q["passed"] and all(mid.values()) and all(final.values()))
            q["checkpoint_sha256"]["resident_split"]=rh
        out=root/"result.json"
        if out.exists():require(strict_json(out.read_bytes())==q,"probe result changed")
        else:exclusive_json(out,q)
        print(json.dumps(q,allow_nan=False))
        require(q["passed"],"actual native resumed state differs")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("spec","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--method",default="adamw");p.add_argument("--objective",default="ar")
    p.add_argument("--steps",type=int,default=2);p.add_argument("--split",type=int,default=1)
    p.add_argument("--prefix",type=int,default=32);p.add_argument("--rounds",type=int,default=4)
    p.add_argument("--sigma",type=float,default=.001);p.add_argument("--eval-rows",type=int,default=4)
    p.add_argument("--timeout",type=float,default=90)
    p.add_argument("--resident-checkpoint-parity",action="store_true")
    run(p.parse_args())
if __name__=="__main__":main()
