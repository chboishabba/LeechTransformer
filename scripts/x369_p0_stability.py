"""Prepare a new stable-budget warm run from our admitted DASHI language run.

No training, score-based checkpoint selection or changes to existing runs.
Use the old accepted source checkout explicitly. A changed learning rate,
train scope or corpus is a NEW optimizer registration, not exact resume.
"""
import argparse,json,math
from pathlib import Path
from scripts.x369_corpus_admission import require,strict_json
from scripts.gfx803_moe_gpu_gate import file_sha256 as sha
from scripts.run_x369_ordered_campaign import exclusive_json

def asset(base,v):
    p=(base/v["path"]).resolve(strict=True)
    require(sha(p)==v["sha256"],"asset identity")
    return dict(path=str(p),sha256=v["sha256"])

def make_spec(s,donor,config,train,dev,tokenizer,scale,scope,steps,chunk):
    require(math.isfinite(scale) and 0<scale<=1 and scope in ("all_active","moe_only"),
            "stable budget")
    require(type(steps) is int and type(chunk) is int and steps>=chunk>0,"steps")
    require(train["sha256"]!=dev["sha256"],"same train/dev bytes")
    return dict(s,teacher=donor,config=config,train_ids=train,dev_ids=dev,tokenizer=tokenizer,
        initialization="warm",learning_rate=s["learning_rate"]*scale,train_scope=scope,
        steps=steps,chunk_steps=chunk)

def run(a):
    import sys
    # This utility's own helper modules are loaded from the new checkout;
    # use a separate old-checkout subprocess for source admission/chain.
    from subprocess import run as child
    old=a.checkout.resolve(strict=True);spec=a.spec.resolve(strict=True);d=a.run.resolve(strict=True)
    s=strict_json(spec.read_bytes());reg=strict_json((d/"p0-registration.json").read_bytes())
    require(s["schema"]=="x369.p0-active.v1" and s["initialization"]=="warm"
            and reg["spec"]==s,"original warm registration")
    probe="""import json,sys
from pathlib import Path
from scripts.x369_p0_active import read_chain,admission
from scripts.x369_source_acceptance import source_identity
from scripts.x369_corpus_admission import strict_json,require
root=Path.cwd();spec=Path(sys.argv[1]);run=Path(sys.argv[2])
s=strict_json(spec.read_bytes());r=strict_json((run/'p0-registration.json').read_bytes())
require(r['spec']==s and source_identity(root,s['source_head'])==r['settings']['source'],'source')
admission(s,spec.parent)
step,_=read_chain(run/'training',s,r['settings'])
print(json.dumps({'step':step}))
"""
    q=child([sys.executable,"-c",probe,str(spec),str(d)],cwd=old,
            capture_output=True,text=True,check=True,timeout=90)
    last=json.loads(q.stdout)["step"]
    require(a.parent_step==0 or (a.parent_step in reg["schedule"] and a.parent_step<=last),
            "explicit committed parent required")
    if a.parent_step==0:
        donor=asset(spec.parent,s["teacher"])
        config=asset(spec.parent,s["config"]) if s.get("config") else None
    else:
        p=d/"training"/f"dense_step_{a.parent_step:06d}.pt"
        receipt=strict_json((d/"training"/f"receipt_{a.parent_step:06d}.json").read_bytes())
        donor=dict(path=str(p),sha256=sha(p));config=None
        require(receipt["checkpoints_written"][-1]["sha256"]==donor["sha256"],"parent digest")
    tok=asset(spec.parent,s["tokenizer"])
    provenance=None
    if a.corpus:
        p=a.corpus.resolve(strict=True)
        raw=(p/"provenance.json").read_bytes()
        require(sha(p/"provenance.json")==a.corpus_sha256,"packed corpus receipt")
        m=strict_json(raw)
        require(m["schema"]=="x369.local-token-windows.v1" and
                m["tokenizer_sha256"]==tok["sha256"] and m["known_lineage_isolation"] is True,
                "corpus identity")
        train=asset(p,dict(path="train_ids.npy",sha256=m["array_sha256"]["train"]))
        dev=asset(p,dict(path="development_ids.npy",sha256=m["array_sha256"]["development"]))
        provenance=dict(sha256=a.corpus_sha256,counts=m["counts"],length=m["length"],
                        unknown_near_duplicates_excluded=False)
    else:
        require(a.corpus_sha256 is None,"corpus receipt without corpus")
        train=asset(spec.parent,s["train_ids"]);dev=asset(spec.parent,s["dev_ids"])
    out=make_spec(s,donor,config,train,dev,tok,a.lr_scale,a.scope,a.steps,a.chunk_steps)
    lineage=dict(parent_registration_sha256=sha(d/"p0-registration.json"),parent_step=a.parent_step,
        parent_checkpoint_sha256=donor["sha256"],parent_source=s["source_head"],
        optimizer_reset=True,absolute_cursor_reset=True,learning_rate_scale=a.lr_scale,
        prior_learning_rate=s["learning_rate"],new_learning_rate=out["learning_rate"],
        corpus=provenance,heldout_opened=False,release_admitted=False)
    a.output.mkdir(mode=0o700,parents=True,exist_ok=False)
    exclusive_json(a.output/"p0-spec.json",out)
    exclusive_json(a.output/"lineage.json",lineage)
    print(json.dumps(dict(spec=str(a.output/"p0-spec.json"),learning_rate=out["learning_rate"],
        parent_step=a.parent_step,train_scope=a.scope,optimizer_reset=True)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("checkout","spec","run","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--parent-step",type=int,required=True)
    p.add_argument("--corpus",type=Path);p.add_argument("--corpus-sha256")
    p.add_argument("--lr-scale",type=float,default=.1)
    p.add_argument("--scope",choices=("all_active","moe_only"),default="all_active")
    p.add_argument("--steps",type=int,default=100);p.add_argument("--chunk-steps",type=int,default=2)
    run(p.parse_args())
if __name__=="__main__":main()
