"""Join independently hashed frozen seed intervention receipts in time.
No training, interpolation, phase classifier, or release selection.
"""
from __future__ import annotations
import argparse
from fractions import Fraction as Q
import json
from pathlib import Path
from scripts.x369_corpus_admission import digest, require, strict_json

def vec(m):
    return tuple(Q(x) for row in m for x in row)

def energy(x):
    return sum((v*v for v in x),Q(0))

def join(receipts, expected_steps):
    require(expected_steps==sorted(set(expected_steps)) and expected_steps
            and all(type(t) is int and t>0 for t in expected_steps),"positive ordered steps")
    seen={}; identity=None; previous=None; records=[]
    for r in sorted(receipts,key=lambda x:x["step"]):
        require(r["schema"]=="x369.historical-seed-intervention.v1"
                and r["training_steps"]==0 and r["release_admitted"] is False
                and r["step"] in expected_steps and r["step"] not in seen,"receipt scope")
        key=(r["phase_manifest_sha256"],r["arm"],r["contexts"],r["null_seed"],
             r["seed"]["constructed_basis"],r["seed"]["constructed_coordinates"])
        if identity is None:identity=key
        require(identity==key,"incompatible time-indexed chart")
        seen[r["step"]]=r["checkpoint_sha256"]
        B=vec(r["seed"]["historical_basis"])
        E=vec(r["split"]["equivariant_basis"]);R=vec(r["split"]["retained_residual"])
        require(len(B)==len(E)==len(R) and tuple(x+y for x,y in zip(E,R))==B
                and sum(x*y for x,y in zip(E,R))==0,"split reopening or orthogonality")
        for k,v in (("original_energy",B),("equivariant_energy",E),("residual_energy",R)):
            require(Q(r["split"][k])==energy(v),"energy mismatch")
        d=None
        if previous is not None:
            t,pB,pE,pR=previous
            changes=[tuple(x-y for x,y in zip(a,b)) for a,b in ((B,pB),(E,pE),(R,pR))]
            require(tuple(x+y for x,y in zip(changes[1],changes[2]))==changes[0]
                    and energy(changes[0])==energy(changes[1])+energy(changes[2]),
                    "cross-time residual weld")
            d=dict(from_step=t,total_delta_energy=str(energy(changes[0])),
                   equivariant_delta_energy=str(energy(changes[1])),
                   residual_delta_energy=str(energy(changes[2])))
        previous=(r["step"],B,E,R)
        records.append(dict(step=r["step"],checkpoint_sha256=r["checkpoint_sha256"],
                            equivariant_energy=str(energy(E)),residual_energy=str(energy(R)),
                            residual_fraction=str(energy(R)/energy(B)) if energy(B) else None,
                            change=d,scores=r["scores"]))
    return dict(schema="x369.warm-seed-time.v1",expected_steps=expected_steps,
                missing_steps=[t for t in expected_steps if t not in seen],records=records,
                complete=len(seen)==len(expected_steps),phase_sequence_certified=False,
                learning_speed_identified=False,release_admitted=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection",type=Path,required=True)
    p.add_argument("--selection-sha256",required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    raw=a.selection.read_bytes()
    require(digest(raw)==a.selection_sha256,"selection identity")
    s=strict_json(raw)
    require(s["schema"]=="x369.warm-seed-time-selection.v1","selection schema")
    receipts=[]
    for f in s["receipts"]:
        path=Path(f["path"]);data=path.read_bytes()
        require(digest(data)==f["sha256"],"receipt identity")
        receipts.append(strict_json(data))
    result=join(receipts,s["expected_steps"]);result["selection_sha256"]=a.selection_sha256
    with a.output.open("x",encoding="utf-8") as f:json.dump(result,f,sort_keys=True,indent=2)

if __name__=="__main__":main()
