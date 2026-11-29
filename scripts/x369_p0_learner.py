"""P0 local native learner: one registered run, train/resume/evaluate/generate.
Dispatches original LeechGPT dense control or active geometric configuration. No heldout selection.
Original Leech-LILA: Anatolii Kornienko, DOI 10.5281/zenodo.18784424.
"""
import argparse,json,math,subprocess,sys,time
from pathlib import Path
from scripts.x369_corpus_admission import require,strict_json
from scripts.gfx803_moe_gpu_gate import file_sha256
from scripts.run_x369_ordered_campaign import exclusive_json
ROOT=Path(__file__).resolve().parents[1]

def resolve(spec,base):
    require(spec["schema"]=="x369.p0-learner.v1","run schema")
    paths={}
    for k in ("teacher","tokenizer","train_ids","dev_ids","config"):
        v=spec.get(k)
        if k=="config" and v is None:continue
        p=(base/v["path"]).resolve(strict=True)
        require(file_sha256(p)==v["sha256"],"input identity "+k)
        paths[k]=p
    require(paths["train_ids"]!=paths["dev_ids"] and spec["train_ids"]["sha256"]!=spec["dev_ids"]["sha256"],"development isolation")
    require(spec["arm"] in ("fresh_off","fresh_on","warm_off","warm_on")
        and all(type(spec[k]) is int and spec[k]>0 for k in ("steps","chunk_steps","batch"))
        and 0<spec["geometry_weight"]<1 and spec["learning_rate"]>0 and spec["grad_clip"]>0,"run settings")
    return paths

def schedule(s):
    return list(range(s["chunk_steps"],s["steps"],s["chunk_steps"]))+[s["steps"]]

def state(root,s):
    start=0;gap=False;last=None
    for t in schedule(s):
        cp=root/f"dense_step_{t:06d}.pt";rp=root/f"receipt_{t:06d}.json"
        if not rp.exists():
            require(not cp.exists(),"orphan checkpoint: preserve and inspect")
            gap=True;continue
        require(not gap and cp.exists(),"noncontiguous training history")
        q=strict_json(rp.read_bytes());settings=q["settings"]
        require(q["start_step"]==start and q["end_step"]==t and
                q["checkpoints_written"][-1]["sha256"]==file_sha256(cp) and
                settings["teacher_sha256"]==s["teacher"]["sha256"] and
                settings["train_tokens_sha256"]==s["train_ids"]["sha256"] and
                settings["arm"]==s["arm"] and settings["seed"]==s["seed"] and
                settings["source"]["head"]==s["source_head"] and
                settings["target_steps"]==s["steps"] and settings["save_every"]==s["chunk_steps"] and
                settings["batch"]==s["batch"] and settings["lr"]==s["learning_rate"] and
                settings["grad_clip"]==s["grad_clip"] and settings["geometry_weight"]==s["geometry_weight"] and
                settings["config_sha256"]==(s.get("config") or {}).get("sha256") and
                settings["heldout_selection"] is False,"training receipt identity")
        start=t;last=q
    return start,last

def child(module,args,timeout):
    require(0<timeout<=90,"hard child deadline")
    subprocess.run([sys.executable,"-m",module,*map(str,args)],cwd=ROOT,check=True,timeout=timeout)

def flags(s,p,keys):
    out=[]
    for k in keys:
        if k in p:out.extend(["--"+k.replace("_","-"),p[k],"--"+k.replace("_","-")+"-sha256",s[k]["sha256"]])
    return out

def run(a):
    s=strict_json(a.spec.read_bytes())
    if s.get("schema")=="x369.p0-active.v1":
        def invoke(action):
            args=[action,"--spec",a.spec.resolve(),"--output",a.output.resolve(),
                  "--max-tokens",a.max_tokens]
            if a.prompt is not None:args.extend(["--prompt",a.prompt])
            child("scripts.x369_p0_active",args,a.timeout)
        if a.action=="smoke":
            require(a.prompt is not None and s["steps"]>s["chunk_steps"],"smoke requires prompt and two chunks")
            d=a.output.resolve()
            require(not d.exists() or not any(d.iterdir()),"smoke requires fresh run; resume using train after interruption")
            invoke("preflight")
            for _ in range(2):
                invoke("train");invoke("eval")
            invoke("generate")
            reg=strict_json((d/"p0-registration.json").read_bytes())
            end=reg["schedule"][1];root=d/"training"
            receipt=strict_json((root/f"receipt_{end:06d}.json").read_bytes())
            require(receipt["resume_verified"] is True and receipt["active_moe_updated"] is True,
                    "second process did not resume/update")
            print(json.dumps(dict(status="smoke_completed",step=end,
                checkpoint_resume_observed=True,uninterrupted_parity_certified=False,
                quality_or_release_admitted=False)))
        else:invoke(a.action)
        return
    require(a.action!="smoke","smoke is the active geometric P0 readiness path")
    p=resolve(s,a.spec.resolve().parent)
    from scripts.x369_source_acceptance import source_identity
    source_identity(ROOT,s["source_head"])
    d=a.output.resolve()
    if a.action in ("preflight","train"):
        from scripts.lila_dense_training_parity import load_dense_teacher,validate_tokens
        from scripts.train_lila_dense_gpu_smoke import assert_gpu
        import numpy as np, sentencepiece as spm
        gpu=assert_gpu();model=load_dense_teacher(p["teacher"],p.get("config"))
        tok=spm.SentencePieceProcessor(model_file=str(p["tokenizer"]))
        require(tok.get_piece_size()==model.cfg.vocab_size,"tokenizer vocabulary")
        tr=np.load(p["train_ids"],allow_pickle=False);dev=np.load(p["dev_ids"],allow_pickle=False)
        validate_tokens(tr,model,s["batch"]);validate_tokens(dev,model,1)
        require(tr.shape[1]==dev.shape[1] and not ({tuple(x) for x in tr}&{tuple(x) for x in dev}),"window overlap")
        print(json.dumps(dict(status="preflight_pass",gpu=gpu,train_rows=len(tr),dev_rows=len(dev),
              width=model.cfg.d_model,parameters=sum(x.numel() for x in model.parameters()),
              tokenizer_identity="operator_pinned",native_forward_backward_executed=False)))
        if a.action=="preflight":return
    d.mkdir(parents=True,exist_ok=True);mp=d/"p0-registration.json"
    if mp.exists():require(strict_json(mp.read_bytes())==s,"registration changed")
    else:
        require(a.action=="train" and not any(d.iterdir()),"register empty output via train")
        exclusive_json(mp,s)
    root=d/"training";step,last=state(root,s)
    if a.action=="train":
        if step==s["steps"]:print("Training complete.");return
        args=flags(s,p,("teacher","config","train_ids"))
        for k in ("source_head","arm","seed","steps","chunk_steps","batch","learning_rate","grad_clip","geometry_weight"):
            args.extend(["--"+k.replace("_","-"),s[k]])
        args.extend(["--output",root])
        child("scripts.x369_matched_dense_corpus",args,a.timeout)
        end,last=state(root,s);require(end>step,"no committed progress")
        trace=last["trace"];elapsed=sum(v["train_step_seconds"] for v in trace)
        print(json.dumps(dict(step=end,target=s["steps"],train_ce=trace[-1]["train_loss_nats"],
          train_perplexity=math.exp(trace[-1]["train_loss_nats"]),train_seconds=elapsed,
          estimated_remaining_train_seconds=elapsed/end*(s["steps"]-end),
          estimate_excludes_io_and_evaluation=True,checkpoint_resume_verified=last["resume_verified"])))
        return
    if a.action=="status" and step==0:
        print(json.dumps(dict(step=0,target=s["steps"],trace=[])));return
    require(step>0,"no trained checkpoint")
    cp=root/f"dense_step_{step:06d}.pt";h=file_sha256(cp)
    if a.action=="eval":
        out=d/f"development_{step:06d}.json"
        if not out.exists():
            child("scripts.x369_dense_corpus_eval",["--checkpoint",cp,"--checkpoint-sha256",h,
                "--ids",p["dev_ids"],"--ids-sha256",s["dev_ids"]["sha256"],"--batch",s["batch"],"--output",out],a.timeout)
        q=strict_json(out.read_bytes());require(q["checkpoint_sha256"]==h and q["ids_sha256"]==s["dev_ids"]["sha256"],"evaluation identity")
        print(json.dumps(dict(step=step,development_ce=q["ce_nats"],development_perplexity=math.exp(q["ce_nats"]),target_tokens=q["target_tokens"],top1=q["top1_correct"]/q["target_tokens"],geometry_receipt=str(out))))
    elif a.action=="generate":
        require(a.prompt is not None,"prompt required")
        child("scripts.x369_p0_generate",["--checkpoint",cp,"--checkpoint-sha256",h,
            "--tokenizer",p["tokenizer"],"--tokenizer-sha256",s["tokenizer"]["sha256"],
            "--prompt",a.prompt,"--max-tokens",a.max_tokens],a.timeout)
    else:
        print(json.dumps(dict(step=step,target=s["steps"],trace=last["trace"])))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("preflight","train","eval","generate","status","smoke"))
    p.add_argument("--spec",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--timeout",type=float,default=90)
    p.add_argument("--prompt");p.add_argument("--max-tokens",type=int,default=32)
    run(p.parse_args())
if __name__=="__main__":main()
