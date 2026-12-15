"""One actual-checkpoint natural-language generation example.

Registration is CPU-only. Execute requires the exact registered plan and
explicit operational risk acceptance; all device work is delegated to the
existing supervised runner. No retry, fallback, discovery replay or reset.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from scripts.x369_packed_display_plan import git, require, sha
from scripts.x369_discovery_generation import completion

ROOT = Path(__file__).resolve().parents[1]
STEPS = 128

def verified(path, pin):
    require(sha(path) == pin, "exact input digest: " + str(path))
    return json.loads(path.read_bytes())

def native_gate(core,h,streamed_preflight=None,streamed_sha256=None):
    from scripts.x369_discovery_generation import BASE_CORE,STREAMED_CORES
    require((streamed_preflight is None)==(streamed_sha256 is None),"paired streamed host preflight")
    head=git(core,"rev-parse","HEAD")
    if streamed_preflight is None:
        require(head==h["core_head"],"original exact native core")
        return dict(core_head=head,preflight=h["preflight"],preflight_sha256=h["preflight_sha256"])
    gate=Path(streamed_preflight).resolve(strict=True)
    q=verified(gate/"receipt.json",streamed_sha256)
    require(h["core_head"] in (BASE_CORE,*STREAMED_CORES) and head in STREAMED_CORES and
        subprocess.run(["git","-C",str(core),"merge-base","--is-ancestor",h["core_head"],head],
            timeout=5,check=False).returncode==0 and
        q["schema"]=="x369.host-preflight.v1" and q["status"]=="PASS_HOST_PREFLIGHT_ONLY" and
        q["gpu_executed"] is False and q["device_created"] is False and
        {"rust-tests","resident-fence-policy"}<={v["name"] for v in q["steps"] if v["status"]=="PASS"},
        "exact streamed successor host qualification")
    return dict(core_head=head,preflight=str(gate),preflight_sha256=streamed_sha256)

def reopen_gate(v,h):
    from scripts.x369_discovery_generation import STREAMED_CORES
    core=Path(v["core"])
    kwargs=([Path(v["preflight"]),v["preflight_sha256"]] if v["core_head"] in STREAMED_CORES and h["core_head"]!=v["core_head"] else [])
    require(all(v[k]==value for k,value in native_gate(core,h,*kwargs).items()),"exact registered native gate")

def publish(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, sort_keys=True, indent=2, ensure_ascii=False)
        f.write("\n")

# The isolated RADV interpreter need not contain SentencePiece. If the
# operator already has it in a local CPU Python, use that exact executable
# only for tokenization/decoding. Never change the supervised GPU interpreter.
TOKENIZER_HELPER = """
import hashlib,json,sys
from pathlib import Path
import sentencepiece as spm
v=json.load(sys.stdin)
raw=Path(v["path"]).read_bytes()
if hashlib.sha256(raw).hexdigest()!=v["pin"]:raise ValueError("original tokenizer bytes")
tok=spm.SentencePieceProcessor(model_proto=raw)
if tok.get_piece_size()!=v["vocab"]:raise ValueError("original vocabulary")
op=v["op"]
if op=="size":out=tok.get_piece_size()
elif op=="encode":out=tok.encode(v["value"],out_type=int)
elif op=="decode":out=tok.decode(v["value"])
else:raise ValueError("tokenizer operation")
print(json.dumps(out,ensure_ascii=True))
"""

class LocalTokenizerProcess:
    def __init__(self,path,pin,vocab,python,python_pin):
        self.path,self.pin,self.vocab=path,pin,vocab
        self.python,self.python_pin=python,python_pin
        require(self._invoke("size",None)==vocab,"original vocabulary")
    def _invoke(self,op,value):
        require(sha(self.python)==self.python_pin,"exact local CPU tokenizer interpreter")
        raw=subprocess.check_output([str(self.python),"-c",TOKENIZER_HELPER],
            input=json.dumps(dict(path=str(self.path),pin=self.pin,vocab=self.vocab,op=op,value=value)),
            text=True,timeout=30)
        return json.loads(raw)
    def encode(self,text,out_type=int):
        require(out_type is int,"integer token IDs only")
        return self._invoke("encode",text)
    def decode(self,ids):
        return self._invoke("decode",ids)

def tokenizer(path, pin, vocab, python=None, python_pin=None):
    require(sha(path) == pin, "original tokenizer bytes")
    require((python is None)==(python_pin is None),"paired local CPU tokenizer interpreter")
    if python is not None:
        return LocalTokenizerProcess(path,pin,vocab,python,python_pin)
    import sentencepiece as spm
    tok = spm.SentencePieceProcessor(model_proto=path.read_bytes())
    require(tok.get_piece_size() == vocab, "original vocabulary")
    return tok

def common(plan):
    v = plan["inputs"]
    args=[sys.executable, "-m", "scripts.x369_resident_supervised_acceptance",
        "--core", v["core"], "--core-head", v["core_head"],
        "--preflight", v["preflight"], "--preflight-sha256", v["preflight_sha256"],
        "--gfx803-observer-root", v["observer_root"], "--gfx803-observer-head", v["observer_head"],
        "--generation-prepared", v["prepared"], "--generation-prepared-sha256", v["prepared_sha256"],
        "--generation-checkpoint", v["checkpoint"], "--generation-checkpoint-sha256", v["checkpoint_sha256"],
        "--weld-qualification", v["integrated"], "--weld-qualification-sha256", v["integrated_sha256"],
        "--weld-discovery-prior", v["discovery"], "--weld-discovery-prior-sha256", v["discovery_sha256"],
        "--generation-steps", str(plan["steps"]), "--generation-prompt", *map(str, plan["prompt_ids"])]
    if v.get("parent_prepared") is not None:
        args.extend(["--weld-parent-prepared",v["parent_prepared"]])
    if v.get("generation_prior") is not None:
        args.extend(["--weld-generation-prior",v["generation_prior"],
            "--weld-generation-prior-sha256",v["generation_prior_sha256"]])
    return args

def prepare(a):
    out = a.output.resolve()
    core = a.core.resolve(strict=True)
    handoff = a.handoff.resolve(strict=True)
    h = verified(handoff, a.handoff_sha256)
    require(h["schema"] == "x369.bounded-resident-handoff.v1" and
            h["status"] in ("PASS_BOUNDED_HOST_CANDIDATE", "PASS_BOUNDED_HOST_AND_DISPLAY_REGISTERED"),
            "original host handoff")
    gate=native_gate(core,h,a.streamed_preflight,a.streamed_preflight_sha256)
    discovery = a.discovery.resolve(strict=True)
    q = verified(discovery/"receipt.json", a.discovery_sha256)
    extended=[a.extended_prepared,a.parent_prepared,a.parent_device,a.parent_device_sha256]
    require(all(x is None for x in extended) or all(x is not None for x in extended),
            "complete extended source and observed parent arguments")
    if a.extended_prepared is None:
        prepared=Path(h["prepared"]).resolve(strict=True)
        prepared_pin=h["prepared_sha256"]
        prior=h["integrated"];prior_pin=h["integrated_sha256"];parent_prepared=None
        require(q["counts_as_new_training"] is False and q["model_sha256"]==h["model_sha256"],
                "actual fixed-source discovery and host lineage")
    else:
        prepared=a.extended_prepared.resolve(strict=True)
        prepared_pin=q["prepared_sha256"]
        prior=str(a.parent_device.resolve(strict=True));prior_pin=a.parent_device_sha256
        parent_prepared=str(a.parent_prepared.resolve(strict=True))
        previous=verified(Path(prior)/"receipt.json",prior_pin)
        require(previous["status"]=="PASS_DEVICE_HISTORY_DISCOVERY" and
                q["counts_as_new_training"] is True,"actual extended device checkpoint")
    m=verified(prepared/"manifest.json",prepared_pin)
    require(q["parent_receipt_sha256"]==prior_pin and q["core_head"]==gate["core_head"] and
            q["preflight_sha256"]==gate["preflight_sha256"] and q["training_identity"]==m["training_identity"],
            "actual discovery source and checkpoint parent")
    require((a.generation_prior is None)==(a.generation_prior_sha256 is None),
            "paired observed read-only generation predecessor")
    bridge=None if a.generation_prior is None else str(a.generation_prior.resolve(strict=True))
    tp = a.tokenizer.resolve(strict=True)
    py = a.tokenizer_python.absolute() if a.tokenizer_python is not None else None
    # Keep the venv's executable path (resolving the symlink can change
    # its Python environment). Bind the actual executable bytes.
    py_pin=sha(py) if py is not None else None
    tok = tokenizer(tp, m["tokenizer_sha256"], m["vocab"],py,py_pin)
    ids = tok.encode(a.prompt, out_type=int)
    require(0 < len(ids) <= 64 and all(0 <= x < m["vocab"] for x in ids), "bounded original prompt")
    require(not out.is_relative_to(ROOT) and not out.is_relative_to(core), "fresh external output")
    require(0 < a.steps <= 4096, "bounded generation steps")
    plan = dict(schema="x369.weld-runnable-example.v1",source_head=git(ROOT,"rev-parse","HEAD"),
        handoff=str(handoff),handoff_sha256=a.handoff_sha256,tokenizer=str(tp),
        tokenizer_sha256=m["tokenizer_sha256"],tokenizer_python=str(py) if py is not None else None,
        tokenizer_python_sha256=py_pin,vocab=m["vocab"],prompt=a.prompt,
        prompt_ids=ids,steps=a.steps,inputs=dict(core=str(core),**gate,integrated=prior,
        integrated_sha256=prior_pin,prepared=str(prepared),prepared_sha256=prepared_pin,parent_prepared=parent_prepared,
        checkpoint=str(discovery/"weld-model.x369"),checkpoint_sha256=q["model_sha256"],
        discovery=str(discovery),discovery_sha256=a.discovery_sha256,
        generation_prior=bridge,generation_prior_sha256=a.generation_prior_sha256,
        observer_root=str(a.gfx803_observer_root.resolve(strict=True)),observer_head=a.gfx803_observer_head))
    out.mkdir(parents=True,exist_ok=False)
    candidate = out/"candidate"
    subprocess.run([*common(plan),"--output",str(candidate),"--prepare-display-plan",
        "--display-icd",str(a.display_icd.resolve(strict=True)),"--display-driver",str(a.display_driver.resolve(strict=True)),
        "--display-driver-sha256",a.display_driver_sha256],cwd=ROOT,check=True)
    c = candidate/"candidate.json"
    plan.update(candidate=str(c),candidate_sha256=sha(c),gpu_executed=False)
    publish(out/"example-plan.json",plan)
    print(json.dumps(dict(plan=str(out/"example-plan.json"),plan_sha256=sha(out/"example-plan.json"),
        candidate=str(c),candidate_sha256=sha(c),gpu_executed=False),sort_keys=True))

def execute(a):
    p = a.plan.resolve(strict=True)
    plan = verified(p,a.plan_sha256)
    require(plan["schema"]=="x369.weld-runnable-example.v1" and plan["gpu_executed"] is False and
            plan["source_head"]==git(ROOT,"rev-parse","HEAD") and 1 <= plan["steps"] <= 4096,
            "exact registered example")
    require(a.accept_residual_gpu_risk,"explicit current operational review and risk acceptance")
    h=verified(Path(plan["handoff"]),plan["handoff_sha256"])
    v=plan["inputs"]
    m=verified(Path(v["prepared"])/"manifest.json",v["prepared_sha256"])
    reopen_gate(v,h)
    require(m["vocab"]==plan["vocab"] and m["tokenizer_sha256"]==plan["tokenizer_sha256"],
            "original handoff and tokenizer lineage")
    if v.get("parent_prepared") is None:
        require(h["model_sha256"]==v["checkpoint_sha256"] and h["prepared_sha256"]==v["prepared_sha256"] and
                h["integrated_sha256"]==v["integrated_sha256"],"fixed-source host lineage")
    else:
        q=verified(Path(v["discovery"])/"receipt.json",v["discovery_sha256"])
        require(q["counts_as_new_training"] is True and q["parent_receipt_sha256"]==v["integrated_sha256"] and
                q["model_sha256"]==v["checkpoint_sha256"] and q["prepared_sha256"]==v["prepared_sha256"],
                "actual extended checkpoint lineage")
    py=Path(plan["tokenizer_python"]) if plan["tokenizer_python"] is not None else None
    tok=tokenizer(Path(plan["tokenizer"]),plan["tokenizer_sha256"],plan["vocab"],py,plan["tokenizer_python_sha256"])
    require(tok.encode(plan["prompt"],out_type=int)==plan["prompt_ids"] and 0<len(plan["prompt_ids"])<=64,
            "original prompt encoding")
    c=verified(Path(plan["candidate"]),plan["candidate_sha256"])
    require(c["source_head"]==plan["source_head"] and c["workload"]["prompt"]==plan["prompt_ids"] and
            c["workload"]["steps"]==plan["steps"] and c["workload"]["discovery_receipt_sha256"]==v["discovery_sha256"] and
            c["workload"]["checkpoint_sha256"]==v["checkpoint_sha256"] and
            c["workload"].get("generation_prior")==v.get("generation_prior") and
            c["workload"].get("generation_receipt_sha256")==v.get("generation_prior_sha256"),
            "exact registered example scope")
    out=a.output.resolve()
    require(not out.exists() and not out.is_relative_to(ROOT) and not out.is_relative_to(Path(v["core"])),
            "fresh external execution output")
    # The existing parent owns child deadlines, observation, cleanup and
    # refusal. Never impose an outer kill/retry on that supervisor.
    subprocess.run([*common(plan),"--output",str(out),"--display-candidate",plan["candidate"],
        "--display-candidate-sha256",plan["candidate_sha256"],"--accept-residual-gpu-risk"],cwd=ROOT,check=True)
    accepted=out/"display-weld-generation-accepted.json"
    r=json.loads(accepted.read_bytes())
    d=verified(out/"generation-diagnostic.json",r["diagnostic_sha256"])
    require(r["schema"]=="x369.packed-display-weld-generation-accepted.v1" and
            r["candidate_sha256"]==plan["candidate_sha256"] and
            r["checkpoint_sha256"]==v["checkpoint_sha256"] and
            r["discovery_receipt_sha256"]==v["discovery_sha256"] and
            r.get("generation_receipt_sha256")==v.get("generation_prior_sha256") and
            r.get("generation_prior")==v.get("generation_prior") and
            d["prompt"]==plan["prompt_ids"] and sha(p)==a.plan_sha256 and
            sha(Path(plan["tokenizer"]))==plan["tokenizer_sha256"],"observed actual example identity")
    result=completion(d,plan["steps"],plan["vocab"])
    require(all(r[k]==result[k] for k in result),"example acceptance parity")
    report=dict(schema="x369.weld-runnable-example-result.v1",
        status="PASS_BOUNDED_RESIDENT_GENERATION_EXAMPLE" if result["bounded_example_pass"] else "REFUSE_BOUNDED_GENERATION_TARGET",
        plan_sha256=a.plan_sha256,acceptance_sha256=sha(accepted),diagnostic_sha256=r["diagnostic_sha256"],
        prompt=plan["prompt"],prompt_ids=plan["prompt_ids"],generated_ids=d["generated"],
        full_text=tok.decode(plan["prompt_ids"]+d["generated"]),continuation=tok.decode(d["generated"]),
        **result)
    publish(out/"example-result.json",report)
    print(json.dumps(report,sort_keys=True,ensure_ascii=False))
    return 0 if result["bounded_example_pass"] else 2

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    q=sub.add_parser("prepare")
    for n in ("core","handoff","discovery","tokenizer","gfx803-observer-root","display-icd","display-driver","output"):
        q.add_argument("--"+n,type=Path,required=True)
    for n in ("handoff-sha256","discovery-sha256","gfx803-observer-head","display-driver-sha256","prompt"):
        q.add_argument("--"+n,required=True)
    q.add_argument("--steps",type=int,default=STEPS)
    q.add_argument("--tokenizer-python",type=Path,help="existing local CPU Python with SentencePiece; never used for GPU execution")
    for n in ("extended-prepared","parent-prepared","parent-device"):
        q.add_argument("--"+n,type=Path)
    q.add_argument("--parent-device-sha256")
    q.add_argument("--generation-prior",type=Path,help="actual most recent observed read-only generation on the same checkpoint")
    q.add_argument("--generation-prior-sha256")
    q.add_argument("--streamed-preflight",type=Path)
    q.add_argument("--streamed-preflight-sha256")
    q=sub.add_parser("execute")
    q.add_argument("--plan",type=Path,required=True)
    q.add_argument("--plan-sha256",required=True)
    q.add_argument("--output",type=Path,required=True)
    q.add_argument("--accept-residual-gpu-risk",action="store_true")
    a=p.parse_args()
    return prepare(a) if a.command=="prepare" else execute(a)

if __name__=="__main__":
    raise SystemExit(main())
