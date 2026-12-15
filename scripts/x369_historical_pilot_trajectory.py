"""Join matched-pilot phase audits with independently hashed training receipts.
No interpolation, automatic phase classification, or heldout-based selection.
"""
import argparse,json
from pathlib import Path
from scripts.x369_corpus_admission import digest,require,strict_json
from scripts.x369_phase_geometry import cross_time
from scripts.x369_phase_reverse_solve import summarize
from scripts.run_x369_ordered_campaign import exclusive_json

def join(pairs,expected):
    require(expected and expected==sorted(set(expected)) and
            all(type(t) is int and t>=0 for t in expected),"ordered schedule")
    identity=None;scope=None;seen=set();records=[];previous=None
    for audit,receipt,receipt_hash in sorted(pairs,key=lambda x:x[0]["step"]):
        i=receipt["identity"];t=receipt["step"]
        require(audit["schema"]=="x369.historical-pilot-phase.v1" and
                audit["pilot_receipt_sha256"]==receipt_hash and
                audit["pilot_checkpoint_sha256"]==receipt["sha256"] and
                i["kind"]=="x369_historical_seed_training.v1" and
                all(audit[k]==i[k] for k in ("scope","arm","seed","task_sha256")) and
                audit["step"]==t and t in expected and t not in seen and
                audit["training_steps"]==0 and audit["release_admitted"] is False and
                receipt["release_admitted"] is False,"phase/training receipt binding")
        key=(audit["pilot_manifest_sha256"],audit["contexts"],audit["pairs"],audit["horizon"])
        if identity is None:identity=i;scope=key
        require(identity==i and scope==key,"mixed trajectory")
        seen.add(t)
        phase=audit["phase"]
        delta=None if previous is None else dict(from_step=previous[0],
                    **cross_time(previous[1],phase))
        record=summarize(dict(step=t,phase=phase,train=receipt["train"],
                    composition=receipt["composition"],cross_time=delta))
        record.update(checkpoint_sha256=receipt["sha256"],
                    train_seconds=receipt["train_seconds"],
                    peak_allocated_bytes=receipt["peak_allocated_bytes"])
        records.append(record);previous=(t,phase)
    return dict(schema="x369.historical-pilot-trajectory.v1",identity=identity,
        expected_steps=expected,missing_steps=[t for t in expected if t not in seen],
        complete=len(seen)==len(expected),records=records,
        phase_sequence_certified=False,causal_learning_mechanism_certified=False,
        release_admitted=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection",type=Path,required=True)
    p.add_argument("--selection-sha256",required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();raw=a.selection.read_bytes()
    require(digest(raw)==a.selection_sha256,"selection identity")
    s=strict_json(raw)
    require(s["schema"]=="x369.historical-pilot-trajectory-selection.v1","selection schema")
    pairs=[]
    for row in s["pairs"]:
        x=Path(row["audit"]).read_bytes();y=Path(row["receipt"]).read_bytes()
        require(digest(x)==row["audit_sha256"] and digest(y)==row["receipt_sha256"],"receipt identity")
        pairs.append((strict_json(x),strict_json(y),digest(y)))
    result=join(pairs,s["expected_steps"])
    result["selection_sha256"]=a.selection_sha256
    exclusive_json(a.output,result)
if __name__=="__main__":main()
