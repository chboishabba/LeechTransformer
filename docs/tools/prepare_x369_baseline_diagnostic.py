#!/usr/bin/env python3
"""Recover exact original inputs for CPU-only five-minute diagnostic preparation after independent cold admission."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
PRIOR="0d2770e541458e0bacc1df66eda1234c3fd7490fe2e3c1d4af2794c9d2397e69"
ORIGINAL="ca603439528ed5137b2506f9df64f6e3e27b5080"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("prior","old-checkout","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    prior=a.prior.resolve(strict=True)
    if sha(prior/"plan.json")!=PRIOR:raise ValueError("exact prior plan required")
    plan=json.loads((prior/"plan.json").read_bytes())
    spec=prior/"uninterrupted.json"
    if sha(spec)!=plan["specs"]["uninterrupted"]:raise ValueError("exact retained spec required")
    s=json.loads(spec.read_bytes());pred=plan["predecessor"]
    old=a.old_checkout.resolve(strict=True)
    if subprocess.check_output(["git","-C",str(old),"rev-parse","HEAD"],text=True,timeout=20).strip()!=ORIGINAL:
        raise ValueError("exact original checkout required")
    if a.output.exists():raise ValueError("fresh output only; preserve prior attempts")
    args={"spec":s["queue_transition"]["original_spec"],"parent-run":s["continuation"]["run"],
          "old-checkout":str(old),"core-root":s["spv_forward"]["core_root"],"output":str(a.output.resolve()),
          "prior-fenced":pred["fenced"],"score-cross":pred["cross"],"evidence-root":pred["evidence"],
          "diagnostic-prior":str(prior)}
    cmd=[sys.executable,"-m","scripts.run_x369_step8_persistent","prepare","--stability-updates","88","--admitted-new-boot"]
    for k,v in args.items():cmd.extend(("--"+k,v))
    # Only the CPU prepare action is exposed. The original validators re-open every input.
    subprocess.run(cmd,cwd=ROOT,check=True)

if __name__=="__main__":main()
