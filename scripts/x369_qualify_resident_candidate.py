"""One bounded host handoff for the resident history learning candidate.

Build and qualify the exact native source, persist/reopen/continue the
same original corpus, and optionally REGISTER a supervised display
candidate. Never submit GPU work or imply sustained-training acceptance.
"""
from pathlib import Path
import argparse, hashlib, json, shlex, subprocess, sys

ROOT=Path(__file__).resolve().parents[1]
CORE_HEAD="4e9f02bbbc873e3b4d3fe0ae8e08ad247128da74"

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()

def require(ok,why):
    if not ok:raise RuntimeError(why)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("core","prepared","output"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--prepared-sha256",required=True)
    p.add_argument("--tokenizer",type=Path)
    p.add_argument("--register-display",action="store_true")
    for name in ("gfx803-observer-root","display-icd","display-driver"):p.add_argument("--"+name,type=Path)
    for name in ("gfx803-observer-head","display-driver-sha256"):p.add_argument("--"+name)
    a=p.parse_args()
    core=a.core.resolve(strict=True);prepared=a.prepared.resolve(strict=True);out=a.output.resolve()
    runtime=[a.gfx803_observer_root,a.gfx803_observer_head,a.display_icd,a.display_driver,a.display_driver_sha256]
    require((a.register_display and all(runtime)) or (not a.register_display and not any(runtime)),"all exact runtime/observer arguments are registration-only")
    require(subprocess.check_output(["git","rev-parse","HEAD"],cwd=core,text=True,timeout=5).strip()==CORE_HEAD,"wrong pinned core checkout")
    require(not out.is_relative_to(core) and not out.is_relative_to(ROOT),"output must be outside both source checkouts")
    require(sha(prepared/"manifest.json")==a.prepared_sha256,"prepared manifest identity")
    manifest=json.loads((prepared/"manifest.json").read_text())
    require(manifest["architecture"]=="history-v1" and manifest["original_splits_unchanged"] is True,"admitted original chronological source")
    out.mkdir(parents=True,exist_ok=False)
    host=out/"preflight";integrated=out/"integrated"
    subprocess.run([sys.executable,str(core/"scripts/check_x369_forward_run_gate.py"),"--output",str(host)],cwd=core,check=True)
    g=json.loads((host/"receipt.json").read_text())
    require(g["status"]=="PASS_HOST_PREFLIGHT_ONLY" and g["gpu_executed"] is False and g["device_created"] is False,"complete host preflight")
    require("resident-decision-reference" in {r["name"] for r in g["steps"] if r["status"]=="PASS"},"resident reference not accepted")
    common=["--core",str(core),"--core-head",CORE_HEAD,"--preflight",str(host),"--preflight-sha256",sha(host/"receipt.json")]
    args=[sys.executable,"-m","scripts.x369_integrated_qualification",*common,
        "--prepared",str(prepared),"--prepared-sha256",a.prepared_sha256,"--output",str(integrated)]
    if a.tokenizer is not None:args.extend(["--tokenizer",str(a.tokenizer.resolve(strict=True))])
    subprocess.run(args,cwd=ROOT,check=True)
    q=json.loads((integrated/"receipt.json").read_text())
    require(q["status"]=="PASS_HOST_INTEGRATED_ONLY" and q["gpu_executed"] is False and q["heldout_read"] is False,"integrated host acceptance")
    scope=q["discovery_plan"]
    require(scope["score_rows"]>0 and scope["decision_rows"]>0 and scope["discovery_pages"]>=2,"source did not exercise nonlinear device decision stage")
    model=integrated/"persist"/"weld-model.x369"
    require(sha(model)==q["model_sha256"] and sha(model.with_suffix(".credit"))==q["credit_sha256"],"integrated checkpoint identity")
    receipt=dict(schema="x369.bounded-resident-handoff.v1",status="PASS_BOUNDED_HOST_CANDIDATE",
        core_head=CORE_HEAD,preflight=str(host),preflight_sha256=sha(host/"receipt.json"),
        integrated=str(integrated),integrated_sha256=sha(integrated/"receipt.json"),
        prepared=str(prepared),prepared_sha256=a.prepared_sha256,model=str(model),
        model_sha256=q["model_sha256"],scope=scope,gpu_executed=False,
        physical_training_qualified=False,counts_as_new_training=False)
    if a.register_display:
        candidate=out/"display-candidate";run=out/"device-qualification"
        base=[sys.executable,"-m","scripts.x369_resident_supervised_acceptance",*common,
            "--gfx803-observer-root",str(a.gfx803_observer_root.resolve(strict=True)),
            "--gfx803-observer-head",a.gfx803_observer_head,
            "--generation-prepared",str(prepared),"--generation-prepared-sha256",a.prepared_sha256,
            "--generation-checkpoint",str(model),"--generation-checkpoint-sha256",q["model_sha256"],
            "--weld-qualification",str(integrated),"--weld-qualification-sha256",sha(integrated/"receipt.json"),"--weld-discovery"]
        register=[*base,"--output",str(candidate),"--prepare-display-plan",
            "--display-icd",str(a.display_icd.resolve(strict=True)),
            "--display-driver",str(a.display_driver.resolve(strict=True)),
            "--display-driver-sha256",a.display_driver_sha256]
        subprocess.run(register,cwd=ROOT,check=True)
        c=candidate/"candidate.json"
        receipt.update(status="PASS_BOUNDED_HOST_AND_DISPLAY_REGISTERED",candidate=str(c),candidate_sha256=sha(c),
            execute_only_after_current_operational_review=shlex.join([*base,"--output",str(run),
                "--display-candidate",str(c),"--display-candidate-sha256",sha(c),"--accept-residual-gpu-risk"]))
    with (out/"handoff.json").open("x") as f:json.dump(receipt,f,indent=2,sort_keys=True);f.write("\n")
    print(json.dumps(receipt,sort_keys=True))

if __name__=="__main__":main()
