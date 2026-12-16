"""Consolidated local TRAIN/RUN handoff; delegate to the existing owners.

Audit and build never create a GPU device. Execution consumes one exact
registered plan under the existing supervisor, not an automatic campaign
or a lease reset. Original B64 and categorical receipts remain distinct.
"""
import argparse,json,shutil,subprocess,sys
from pathlib import Path
from scripts.x369_packed_display_plan import exact_tree,git,require,sha
from scripts.x369_discovery_generation import BASE_CORE,STREAMED_CORES,CHAIN_CORE

ROOT=Path(__file__).resolve().parents[1]
ORIGINAL_HEAD="331370bc915f5e986972f3d524551ac55d9712c9"
ORIGINAL_IMPL="bfb58ebde8fb1d2c886a681246385b8c3788c2ec"

def original_source(root):
    exact_tree(root,ORIGINAL_HEAD)
    seal=json.loads((root/"docs/receipts/x369_step8_persistent_source.json").read_bytes())
    require(seal["schema"]=="x369.persistent-transition-source.v1" and
        seal["implementation_head"]==ORIGINAL_IMPL and
        not git(root,"diff","--name-only",ORIGINAL_IMPL,ORIGINAL_HEAD,"--","models","scripts","spv/comp","tests"),
        "exact sealed original sequential source")
    return ORIGINAL_HEAD

def toolchain():
    return {x:shutil.which(x) for x in ("cargo","rustc","glslc","spirv-val")}

def audit(a):
    core=a.core.resolve(strict=True);original=a.original_root.resolve(strict=True)
    exact_tree(core,CHAIN_CORE);original_source(original)
    source=git(ROOT,"rev-parse","HEAD");exact_tree(ROOT,source)
    tools=toolchain()
    result=dict(schema="x369.train-run-readiness.v1",source_head=source,original_head=ORIGINAL_HEAD,
        original_impl=ORIGINAL_IMPL,chain_core=CHAIN_CORE,qualified_generation_core=BASE_CORE,
        tools=tools,can_build_native=all(tools.values()),source_seal_verified=True,
        native_build_verified=False,actual_lease_verified=False,physical_acceptance=False,gpu_executed=False)
    if a.preflight is not None:
        require(a.preflight_sha256 is not None,"exact optional native preflight receipt digest")
        rpath=a.preflight.resolve(strict=True)/"receipt.json"
        require(sha(rpath)==a.preflight_sha256,"native receipt digest")
        r=json.loads(rpath.read_bytes())
        require(r["schema"]=="x369.host-preflight.v1" and r["status"]=="PASS_HOST_PREFLIGHT_ONLY" and
            r["gpu_executed"] is False and r["device_created"] is False and
            {"rust-tests","rust-release","native-corpus-functional","event-fabric-reference",
             "resident-fence-policy","history-discovery-shader-validation"}<=
                {v["name"] for v in r["steps"] if v["status"]=="PASS"},
            "complete native preflight")
        require(all((core/k).resolve().is_relative_to(core) and sha(core/k)==v for k,v in r["owners"].items()) and
            sha(rpath.parent/"rust"/"release"/"x369_corpus")==r["corpus_binary_sha256"],
            "exact native artifacts")
        result["native_build_verified"]=True
    else:require(a.preflight_sha256 is None,"paired optional native preflight")
    print(json.dumps(result,sort_keys=True,indent=2))
    return 0 if result["native_build_verified"] or result["can_build_native"] else 2

def build(a):
    core=a.core.resolve(strict=True);exact_tree(core,CHAIN_CORE)
    out=a.output.resolve()
    require(not out.exists() and not out.is_relative_to(core) and not out.is_relative_to(ROOT),"fresh external native gate")
    require(all(toolchain().values()),"native toolchain missing; do not relabel a previous build")
    subprocess.run([sys.executable,str(core/"scripts/check_x369_forward_run_gate.py"),"--output",str(out)],cwd=core,check=True)
    rpath=out/"receipt.json";r=json.loads(rpath.read_bytes())
    require(r["status"]=="PASS_HOST_PREFLIGHT_ONLY" and r["gpu_executed"] is False and r["device_created"] is False,
            "native host gate result")
    print(json.dumps(dict(preflight=str(out),preflight_sha256=sha(rpath),gpu_executed=False),sort_keys=True))
    return 0

def execute(a):
    plan=a.plan.resolve(strict=True);require(sha(plan)==a.plan_sha256,"exact reviewed plan")
    p=json.loads(plan.read_bytes())
    require(a.accept_residual_gpu_risk,"explicit current operational review and residual risk acceptance")
    if a.lane=="original":
        root=a.original_root.resolve(strict=True);original_source(root)
        require(p["source_head"]==ORIGINAL_HEAD and plan.name=="plan.json" and a.output.resolve()==plan.parent and
            a.gfx803_root is not None and a.local_output is not None,"exact original prepared owner")
        cmd=[sys.executable,"-m","scripts.run_x369_step8_persistent","run","--output",str(plan.parent),
            "--gfx803-root",str(a.gfx803_root.resolve(strict=True)),"--local-output",str(a.local_output.resolve(strict=True)),
            "--accept-residual-gpu-risk"]
    else:
        root=ROOT;exact_tree(root,p["source_head"])
        require(a.original_root is None and a.gfx803_root is None and a.local_output is None,"categorical owner arguments")
        name,schema={
            "generation":("x369_weld_example","x369.weld-runnable-example.v1"),
            "learning":("x369_weld_learning","x369.weld-learning-example.v1")}[a.lane]
        require(p["schema"]==schema and p["gpu_executed"] is False,"exact registered lane")
        cmd=[sys.executable,"-m","scripts."+name,"execute","--plan",str(plan),"--plan-sha256",a.plan_sha256,
            "--output",str(a.output.resolve()),"--accept-residual-gpu-risk"]
    # Existing owners retain deadlines, independent observation and
    # teardown. Never kill, auto-retry, or advance the next plan here.
    return subprocess.run(cmd,cwd=root,check=False).returncode

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    q=sub.add_parser("audit")
    q.add_argument("--core",type=Path,required=True);q.add_argument("--original-root",type=Path,required=True)
    q.add_argument("--preflight",type=Path);q.add_argument("--preflight-sha256")
    q=sub.add_parser("build")
    q.add_argument("--core",type=Path,required=True);q.add_argument("--output",type=Path,required=True)
    q=sub.add_parser("execute")
    q.add_argument("--lane",choices=("original","generation","learning"),required=True)
    q.add_argument("--plan",type=Path,required=True);q.add_argument("--plan-sha256",required=True)
    q.add_argument("--output",type=Path,required=True)
    for n in ("original-root","gfx803-root","local-output"):q.add_argument("--"+n,type=Path)
    q.add_argument("--accept-residual-gpu-risk",action="store_true")
    a=p.parse_args()
    if a.command=="execute" and a.lane=="original" and a.original_root is None:p.error("original exact checkout required")
    return {"audit":audit,"build":build,"execute":execute}[a.command](a)
if __name__=="__main__":raise SystemExit(main())
