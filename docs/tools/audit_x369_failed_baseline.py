#!/usr/bin/env python3
"""CPU-only reuse of the existing route/score evidence owners on a new refusal witness."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
EVIDENCE="be32214018bb00361d859c83bf2ac93dd4ee3d97"

def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--witness",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--evidence-root",type=Path,required=True)
    a=p.parse_args()
    if digest(a.witness)!=a.sha256:raise ValueError("witness identity")
    sys.path.insert(0,str(ROOT))
    import torch
    import numpy as np
    from scripts.x369_source_acceptance import model_digest
    from scripts.x369_spv_learning import matches,mismatch_details
    w=torch.load(a.witness,map_location="cpu",weights_only=True)
    if (w["schema"]!="x369.failed-baseline-host-witness.v1" or w["training_checkpoint"] is not False
            or w["release_admitted"] is not False or w["physical_retirement_certified"] is not False
            or model_digest(SimpleNamespace(state_dict=lambda:w["cpu_mirror_state"]))!=w["model_sha256"]):
        raise ValueError("actual local host witness identity")
    native=w["native"]
    routes=[(ids.numpy(),signs.numpy()) for ids,signs in w["source_routes"]]
    banks=w["committed_bank_hashes"];reported=w["reported_bank_hashes"]
    cached=w["cached_host_bank_hashes"];literal=w["literal_cpu_bank_hashes"]
    result=dict(schema="x369.failed-baseline-prior-owner-audit.v1",step=w["step"],witness_sha256=a.sha256,
        model_sha256=w["model_sha256"],native_result_present=native is not None,bank_hashes_exact=banks==reported,
        cached_host_bank_differences=[k for k in sorted(set(cached)|set(reported)) if cached.get(k)!=reported.get(k)],
        literal_cpu_bank_differences=[k for k in sorted(literal) if literal[k]!=reported.get(k)],
        derived_banks_not_literal=sorted(set(reported)-set(literal)),gpu_executed=False,
        lease_modified=False,release_admitted=False,physical_retirement_certified=False)
    if native is not None:
        native=dict(native,routes=[(i.numpy(),s.numpy()) for i,s in native["routes"]],
            route_gaps=[g.numpy() for g in native["route_gaps"]])
        result["original_matches"]=matches(w["source"],routes,native)
        result["original_mismatch_details"]=mismatch_details(w["source"],routes,native)
        with tempfile.TemporaryDirectory() as td:
            for name in ("x369_offline_route_audit.py","x369_route_score_cross.py","x369_signed_port_obstruction.py"):
                raw=subprocess.check_output(["git","-C",str(a.evidence_root),"show",
                    EVIDENCE+":docs/tools/"+name],timeout=20)
                (Path(td)/name).write_bytes(raw)
            sys.path.insert(0,td)
            from x369_offline_route_audit import classify
            from x369_signed_port_obstruction import transport
            layers=[]
            for j,((i,s),(ni,ns)) in enumerate(zip(routes,native["routes"])):
                try:
                    masks=classify(i,ni,s,ns)
                    row=dict(layer=j,counts={k:int(v.sum()) for k,v in masks.items()})
                    try:
                        forward,inverse=transport(i,s,ni,ns)
                        row["exact_signed_bidi"]=True
                        row["nonidentity_sites"]=int(np.any(forward!=np.arange(i.shape[-1]),axis=-1).sum())
                    except ValueError as exc:row.update(exact_signed_bidi=False,transport_refusal=str(exc))
                except ValueError as exc:row=dict(layer=j,classification_refusal=str(exc))
                layers.append(row)
            result["historical_classifier_layers"]=layers
            result["historical_classifier_head"]=EVIDENCE
    result["scope"]="Host witness only. Signed-port transport is diagnostic, not a waiver; mixture, recurrent-state cross and physical memory readback are not established."
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=="__main__":main()
