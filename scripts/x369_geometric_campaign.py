"""Native bounded integrated C3 campaign on a new explicit registration.

Four matched arms use the same warm language weights and fixed sampler.
Each subprocess has a hard <=90s deadline. No holdout, no original model
requirement, no score-based model selection. Original runs are immutable.
"""
import argparse,json,math,subprocess,sys,time
from pathlib import Path
import numpy as np
from scripts.x369_corpus_admission import require,strict_json
from scripts.gfx803_moe_gpu_gate import file_sha256 as sha
from scripts.x369_p0_learner import run_lock
from scripts.x369_source_acceptance import source_identity
from scripts.run_x369_ordered_campaign import exclusive_json
from scripts.x369_geometric_p0 import segment_schedule,segment_start,chain,same_learning_sources
ROOT=Path(__file__).resolve().parents[1]
ARMS=("ar_geometric","ar_adamw","block_geometric","block_adamw")
OPTIONAL_ARMS=("ar_federated","block_federated","ar_adaptive","block_adaptive","ar_process_federated","block_process_federated","ar_adaptive_paired","block_adaptive_paired","ar_adaptive_cached","block_adaptive_cached","ar_adaptive_stream","ar_adaptive_unified","block_adaptive_unified","ar_adaptive_fibre","block_adaptive_fibre","ar_adaptive_moment","block_adaptive_moment")

def prepare(a):
    """Rebind an explicitly prepared old-source warm spec, not an old run.
    Use x369_p0_stability first for a receipt-bound committed parent.
    """
    s=strict_json(a.spec.read_bytes())
    parent=getattr(a,"warm_parent_run",None);t=getattr(a,"warm_parent_step",None)
    require((parent is None)==(t is None),"explicit warm parent and step")
    require(parent is None or a.corpus is not None,"warm parent expansion requires admitted replacement corpus; same rule uses extend")
    probe="""import json,sys
from pathlib import Path
from scripts.x369_p0_active import admission
from scripts.x369_source_acceptance import source_identity
from scripts.x369_corpus_admission import strict_json
p=Path(sys.argv[1]);s=strict_json(p.read_bytes())
source_identity(Path.cwd(),s['source_head'])
print(json.dumps({k:str(v) for k,v in admission(s,p.parent).items()}))
"""
    q=subprocess.run([sys.executable,"-c",probe,str(a.spec.resolve())],cwd=a.old_checkout.resolve(),
        capture_output=True,text=True,check=True,timeout=90)
    assets=json.loads(q.stdout)
    warm_parent=None
    if parent is not None:
        parent=parent.resolve(strict=True)
        mp=parent/"registration.json"
        old=strict_json(mp.read_bytes())
        require(old["spec"]==s and type(t) is int and t in old["schedule"],"explicit committed warm parent")
        parent_probe="""import json,sys
from pathlib import Path
from scripts.x369_geometric_p0 import chain
from scripts.x369_source_acceptance import source_identity
from scripts.x369_corpus_admission import strict_json,require
p=Path(sys.argv[1]);d=Path(sys.argv[2]);s=strict_json(p.read_bytes());r=strict_json((d/'registration.json').read_bytes())
require(r['spec']==s and source_identity(Path.cwd(),s['source_head'])==r['source'],'parent source')
end,_=chain(d,r)
print(json.dumps(dict(end=end)))
"""
        with run_lock(parent):
            z=subprocess.run([sys.executable,"-c",parent_probe,str(a.spec.resolve()),str(parent)],
                cwd=a.old_checkout.resolve(),capture_output=True,text=True,check=True,timeout=90)
            require(t<=json.loads(z.stdout)["end"],"committed warm parent cursor")
            cp=parent/f"step_{t:06d}.pt";rp=parent/f"receipt_{t:06d}.json"
            receipt=strict_json(rp.read_bytes());h=sha(cp)
            require(receipt["checkpoint_sha256"]==h and receipt["registration_sha256"]==sha(mp),"warm parent bytes")
            warm_parent=dict(run=str(parent),step=t,arm=old["objective"]+"_"+old["method"],
                registration_sha256=sha(mp),receipt_sha256=sha(rp),checkpoint_sha256=h,
                model_sha256=receipt["model_sha256"])
    require(s["initialization"]=="warm" and s.get("train_scope","all_active")=="all_active",
            "explicit all-active warm spec")
    source_identity(ROOT,a.source_head)
    require("continuation" not in s,"use explicit extend for continuation; warm reset needs a new spec")
    new=dict(s,source_head=a.source_head,steps=a.steps,chunk_steps=a.chunk_steps,
        deterministic_algorithms=True)
    require(type(a.steps) is int and a.steps>=a.chunk_steps>0,"budget")
    new.pop("checkpoint_retention",None);new.pop("campaign_milestones",None)
    milestones=getattr(a,"milestone",None)
    if milestones is not None:
        schedule=segment_schedule(0,a.steps,a.chunk_steps)
        require(len(set(milestones))==len(milestones) and 0 not in milestones
            and a.steps in milestones and set(milestones)<=set(schedule),"milestones on actual checkpoint boundaries")
        new["campaign_milestones"]=sorted(milestones)
    retain=getattr(a,"retain_milestones",False)
    max_bytes=getattr(a,"max_checkpoint_mib",None)
    if retain:
        require(milestones is not None and type(max_bytes) is int and max_bytes>0
            and type(a.reserve_gib) is int and a.reserve_gib>=0,"explicit milestone retention byte budget")
        new["checkpoint_retention"]=dict(kind="milestone_latest_v1",anchors=sorted(milestones),
            reserve_bytes=a.reserve_gib*1024**3,max_checkpoint_bytes=max_bytes*1024**2)
    else:require(max_bytes is None,"checkpoint limit requires explicit milestone retention")
    if a.route_metric is not None:new["route_metric"]=a.route_metric
    if getattr(a,"recurrent_executor",None) is not None:new["recurrent_executor"]=a.recurrent_executor
    if getattr(a,"batch",None) is not None:
        require(type(a.batch) is int and a.batch>0,"explicit fresh batch")
        new["batch"]=a.batch
    if getattr(a,"eval_batch",None) is not None:
        require(type(a.eval_batch) is int and a.eval_batch>0,"explicit fresh dev batch")
        new["eval_batch"]=a.eval_batch
    # These are fresh optimizer/attention experiments, not same-rule
    # continuations. Keep each variant in a separate campaign spec.
    if getattr(a,"adamw_fibre",False):new["adamw_fibre"]=True
    if getattr(a,"joint_secant",False):new["joint_secant"]=True
    muon_lr=getattr(a,"muon_lr",None)
    if muon_lr is not None:
        require(math.isfinite(muon_lr) and muon_lr>0,"Muon learning rate")
        new["optimizer_control"]=dict(kind="muon",muon_lr=muon_lr)
    sparse=(getattr(a,"sparse_max_nodes",None),getattr(a,"sparse_output_tolerance",None),getattr(a,"sparse_mass_tolerance",None))
    if any(v is not None for v in sparse):
        nodes,output,mass=sparse
        require(type(nodes) is int and nodes>=1 and output is not None and mass is not None
            and math.isfinite(output) and output>=0 and math.isfinite(mass) and 0<=mass<1
            and new.get("adamw_fibre") is True and new.get("optimizer_control") is None,"sparse policy")
        new["sparse_credit"]=dict(max_nodes=nodes,output_tolerance=output,mass_tolerance=mass)
    if a.hyperfabric_residual is not None:new["hyperfabric_residual"]=a.hyperfabric_residual
    if a.stream_training_window is not None:new["stream_training_window"]=a.stream_training_window
    if a.moment_feature is not None:new["moment_feature"]=a.moment_feature
    if a.moment_catalog is not None:
        from scripts.x369_moment_hybrid import policy
        require(new.get("stream_training_window") is not None,"hybrid needs stream window")
        new["moment_retrieval"]=policy(dict(catalog=a.moment_catalog,mix=a.moment_mix,temperature=a.moment_temperature))
    for k,p in assets.items():new[k]=dict(s[k],path=p)
    if warm_parent is not None:
        new["teacher"]=dict(path=str(parent/f"step_{t:06d}.pt"),sha256=warm_parent["checkpoint_sha256"])
        new["config"]=None
    if "paired_training" in s:
        p=(a.spec.resolve().parent/s["paired_training"]["path"]).resolve(strict=True)
        require(sha(p)==s["paired_training"]["sha256"],"paired corpus bytes")
        new["paired_training"]=dict(s["paired_training"],path=str(p))
    if "evaluation_plan" in s:
        p=(a.spec.resolve().parent/s["evaluation_plan"]["path"]).resolve(strict=True)
        require(sha(p)==s["evaluation_plan"]["sha256"],"previous evaluation plan bytes")
        new["evaluation_plan"]=dict(s["evaluation_plan"],path=str(p))
    if getattr(a,"evaluation_plan",None) is not None:
        p=a.evaluation_plan.resolve(strict=True)
        require(sha(p)==a.evaluation_plan_sha256,"new evaluation plan bytes")
        new["evaluation_plan"]=dict(path=str(p),sha256=a.evaluation_plan_sha256)
    else:require(getattr(a,"evaluation_plan_sha256",None) is None,"plan hash without plan")
    from scripts.x369_runtime_metrics import evaluation_plan
    evaluation_plan(new,a.output.resolve())
    corpus=None
    if getattr(a,"corpus",None) is not None:
        require(not any(k in s for k in ("paired_training","plato_keys","moment_retrieval")),"re-register corpus-bound teacher/retrieval assets separately")
        root=a.corpus.resolve(strict=True);pr=root/"provenance.json"
        require(sha(pr)==a.corpus_sha256,"packed corpus receipt identity")
        m=strict_json(pr.read_bytes())
        legacy=m["schema"]=="x369.legacy-tinystories-windows.v1"
        require(m["tokenizer_sha256"]==s["tokenizer"]["sha256"] and (
            (m["schema"]=="x369.local-token-windows.v1" and m["known_lineage_isolation"] is True) or
            (legacy and m["exact_train_development_window_isolation"] is True and m["heldout_opened"] is False and m["release_admitted"] is False)),
            "same tokenizer and admitted corpus")
        for k,split in (("train_ids","train"),("dev_ids","development")):
            p=root/(split+"_ids.npy");h=m["array_sha256"][split]
            require(sha(p)==h,"packed corpus bytes")
            x=np.load(p,mmap_mode="r",allow_pickle=False)
            require(x.dtype==np.int64 and x.shape==(m["counts"][split],m["length"]) and len(x)>0,"packed corpus shape")
            new[k]=dict(path=str(p),sha256=h)
        require(new["train_ids"]["sha256"]!=new["dev_ids"]["sha256"],"distinct train/dev")
        corpus=dict(provenance_sha256=a.corpus_sha256,counts=m["counts"],length=m["length"],heldout_opened=False,
            schema=m["schema"],historical_train_only=legacy,prior_development_exposure_unknown=legacy,
            known_lineage_isolation=m["known_lineage_isolation"])
    else:require(getattr(a,"corpus_sha256",None) is None,"corpus receipt without corpus")
    a.output.mkdir(mode=0o700,parents=True,exist_ok=False)
    exclusive_json(a.output/"spec.json",new)
    exclusive_json(a.output/"lineage.json",dict(old_spec_sha256=sha(a.spec),
        old_source_head=s["source_head"],new_source_head=a.source_head,
        warm_asset_sha256=new["teacher"]["sha256"],warm_parent=warm_parent,old_run_changed=False,corpus=corpus,
        optimizer_reset=True,release_admitted=False))
    print(json.dumps(dict(spec=str(a.output/"spec.json"),source=a.source_head)))

def extend(a):
    """Prepare a same-rule continuation from a specified committed parent.
    All paths and the parent revision are bound before creating output.
    No data/objective changes; a new corpus is a separate warm branch.
    """
    parent=a.parent_run.resolve(strict=True);p=a.spec.resolve(strict=True)
    s=strict_json(p.read_bytes());mp=parent/"registration.json"
    old=strict_json(mp.read_bytes());t=a.parent_step
    require(old["spec"]==s and t in old["schedule"] and a.steps>t,"parent and new absolute horizon")
    require(a.chunk_steps>0,"chunk budget")
    # Ask the original pinned checkout to attest its exact Python bytes
    # and resolve the original assets; never import new code in that child.
    probe="""import json,sys
from pathlib import Path
from scripts.x369_p0_active import admission
from scripts.x369_source_acceptance import source_identity
from scripts.x369_corpus_admission import strict_json,require
from scripts.x369_geometric_p0 import chain
p=Path(sys.argv[1]);d=Path(sys.argv[2]);s=strict_json(p.read_bytes());r=strict_json((d/'registration.json').read_bytes())
require(r['spec']==s and source_identity(Path.cwd(),s['source_head'])==r['source'],'parent source')
end,_=chain(d,r)
print(json.dumps(dict(end=end,assets={k:str(v) for k,v in admission(s,p.parent).items()})))
"""
    with run_lock(parent):
        out=subprocess.run([sys.executable,"-c",probe,str(p),str(parent)],cwd=a.old_checkout.resolve(),
            capture_output=True,text=True,check=True,timeout=90)
        q=json.loads(out.stdout);require(t<=q["end"],"committed parent")
        src=source_identity(ROOT,a.source_head)
        require(same_learning_sources(old["source"],src,ROOT),
                "learning owner changed")
        cp=parent/f"step_{t:06d}.pt";rp=parent/f"receipt_{t:06d}.json"
        receipt=strict_json(rp.read_bytes());h=sha(cp)
        require(receipt["checkpoint_sha256"]==h and receipt["registration_sha256"]==sha(mp),"parent bytes")
        new=dict(s,source_head=a.source_head,steps=a.steps,chunk_steps=a.chunk_steps)
        old_retention=new.pop("checkpoint_retention",None)
        new.pop("campaign_milestones",None)
        milestones=getattr(a,"milestone",None)
        if milestones is not None:
            schedule=segment_schedule(t,a.steps,a.chunk_steps)
            require(len(set(milestones))==len(milestones) and a.steps in milestones
                and set(milestones)<=set(schedule),"extension milestone boundaries")
            new["campaign_milestones"]=sorted(milestones)
        if getattr(a,"retain_milestones",False):
            require(milestones is not None and type(a.max_checkpoint_mib) is int and a.max_checkpoint_mib>0
                and type(a.reserve_gib) is int and a.reserve_gib>=0,"extension retention budget")
            new["checkpoint_retention"]=dict(kind="milestone_latest_v1",anchors=sorted(milestones),
                reserve_bytes=a.reserve_gib*1024**3,max_checkpoint_bytes=a.max_checkpoint_mib*1024**2)
        else:
            require(old_retention is None and getattr(a,"max_checkpoint_mib",None) is None,
                "retained parent needs explicitly registered extension anchors and budget")
        for k,v in q["assets"].items():new[k]=dict(s[k],path=v)
        if "evaluation_plan" in s:
            p0=(p.parent/s["evaluation_plan"]["path"]).resolve(strict=True)
            require(sha(p0)==s["evaluation_plan"]["sha256"],"same evaluation plan")
            new["evaluation_plan"]=dict(s["evaluation_plan"],path=str(p0))
        new["teacher"]=dict(path=str(cp),sha256=h);new["config"]=None
        new["continuation"]=dict(run=str(parent),step=t,registration_sha256=sha(mp),receipt_sha256=sha(rp))
        d=a.output.resolve()
        require(d!=parent and not d.is_relative_to(parent) and not parent.is_relative_to(d),"separate output")
        d.mkdir(mode=0o700,parents=True,exist_ok=False)
        exclusive_json(d/"spec.json",new)
        exclusive_json(d/"lineage.json",dict(parent=new["continuation"],parent_source=old["source"]["head"],
            new_source=a.source_head,absolute_horizon=a.steps,
            same_learning_owners=True,parent_cursor=t,optimizer_reset=False,release_admitted=False))
    print(json.dumps(dict(spec=str(d/"spec.json"),start_step=t,target=a.steps,
        arm=old["objective"]+"_"+old["method"],prefix=old["prefix"],rounds=old["rounds"],
        sigma=old["sigma"],eval_rows=old["eval_rows"],
        workers=len(old["training_owner_groups"] or []) or 2)))

def invoke(a,arm,action,*extra):
    observer=getattr(a,"_gfx803_observer",None)
    if observer is not None:observer.admit(a.timeout)
    objective,method=arm.split("_",1)
    cmd=[sys.executable,"-m","scripts.x369_geometric_p0",action,
        "--spec",str(a.spec.resolve()),"--output",str((a.output/arm).resolve()),
        "--objective",objective,"--method",method,"--prefix",str(a.prefix),
        "--rounds",str(a.rounds),"--sigma",str(a.sigma),"--eval-rows",str(a.eval_rows),
        "--workers",str(a.workers),*extra]
    # Sidecar instrumentation does not change checkpoint or optimizer identity.
    root=a.output/"runtime";root.mkdir(exist_ok=True)
    attempt=max([int(p.name.split("_")[1]) for p in root.glob("attempt_*_start.json")],default=-1)+1
    stem=root/f"attempt_{attempt:08d}"
    campaign=strict_json((a.output/"campaign.json").read_bytes())
    reg_sha=sha(a.output/"campaign.json")
    event=dict(schema="x369.campaign.child.v1",campaign_sha256=reg_sha,attempt=attempt,
        arm=arm,action=action,args=list(extra),timeout_seconds=a.timeout)
    if observer is not None:event["gfx803_observer_session"]=observer.id
    if campaign.get("clock_version")==2:
        # Scope each attempt to the committed milestone it was intended
        # to advance. Failed retries pay the same target, not zero cost.
        steps=campaign["schedule"];start=campaign["milestones"][0]
        d=a.output/arm;at=start
        for t in steps:
            if not (d/f"receipt_{t:06d}.json").is_file():break
            at=t
        target=next((t for t in steps if t>at),at) if action=="train" else at
        event.update(step_before=at,target_step=target)
    exclusive_json(Path(str(stem)+"_start.json"),event)
    tic=time.perf_counter();status="complete";code=0
    print(json.dumps(dict(status="child_start",**event)),flush=True)
    monitor=None;resources=None;proc=None;cleanup_errors=[]
    try:
        from scripts.x369_runtime_metrics import ChildMonitor
        from scripts.x369_device_lease import begin_supervision,cleanup_supervised,require_cleanup
        with begin_supervision() as token:
            proc=token.spawn(cmd,cwd=ROOT)
            try:
                monitor=ChildMonitor(proc.pid);monitor.start()
                code=proc.wait(timeout=max(0.,a.timeout-(time.perf_counter()-tic)))
                if code:raise subprocess.CalledProcessError(code,cmd)
            finally:
                primary=sys.exc_info()[1]
                resources,errors=cleanup_supervised(proc,token,monitor,primary)
                cleanup_errors=[dict(kind=type(exc).__name__,message=str(exc)) for exc in errors]
                require_cleanup(errors,primary)
    except subprocess.TimeoutExpired:
        status="timeout";code=None;raise
    except subprocess.CalledProcessError as e:
        status="failed";code=e.returncode;raise
    except BaseException:
        status="interrupted";code=None;raise
    finally:
        done=dict(event,status=status,returncode=code,elapsed_seconds=time.perf_counter()-tic,resources=resources,cleanup_errors=cleanup_errors)
        exclusive_json(Path(str(stem)+"_finish.json"),done)
        print(json.dumps(dict(done,event="child_finish")),flush=True)

def audit_inputs(a):
    """CPU-only input admission, no model forward, training or output writes."""
    from scripts.x369_p0_active import admission,load_model,validate_data
    from scripts.x369_runtime_metrics import evaluation_plan
    s=strict_json(a.spec.read_bytes())
    source_identity(ROOT,s["source_head"])
    require(s["initialization"]=="warm" and s.get("train_scope","all_active")=="all_active","warm all-active spec")
    assets=admission(s,a.spec.resolve().parent)
    startup=getattr(a,"startup_memory",None) or s.get("spv_forward")
    if startup is not None:
        from scripts.x369_startup import host_admission
        host_admission(assets["teacher"],extra_bytes=startup["allocation_bytes"])
    model=load_model(assets["teacher"],assets.get("config"),mmap=startup is not None)
    require(model.cfg.moe_guarded_ffn==(s["mode"]=="student"),"checkpoint mode")
    require(model.cfg.moe_route_geometry in ("c2_invariant","c2_c3_residual"),"compatible C2/C3 source")
    tr,dev,tok=validate_data(model,assets,s)
    require(tr.shape[1]>=4 and tr.shape[1]-1<=model.cfg.block_size,"bounded AR preflight context")
    plan=evaluation_plan(s,a.spec.parent)
    if plan is not None:
        for v in plan["retention"].values():
            x=np.load(v["path"],mmap_mode="r",allow_pickle=False)
            require(x.dtype==np.int64 and x.shape==(v["rows"],v["length"])
                and 2<=x.shape[1]<=model.cfg.block_size+1 and v["vocab"]==model.cfg.vocab_size
                and int(x.min())>=0 and int(x.max())<model.cfg.vocab_size,"retention cohort bounds")
        for v in plan["competence"].values():
            require(v["vocab"]==model.cfg.vocab_size and v["max_symbols"]<=model.cfg.block_size,"task cohort bounds")
    print(json.dumps(dict(schema="x369.language-input-audit.v1",spec_sha256=sha(a.spec),
        source_head=s["source_head"],assets={k:dict(path=str(v),sha256=sha(v)) for k,v in assets.items()},
        train_shape=list(tr.shape),dev_shape=list(dev.shape),vocab=tok.get_piece_size(),
        source_geometry=model.cfg.moe_route_geometry,attention_mode=model.cfg.attention_mode,
        evaluation_plan_registered=plan is not None,native_tested=False,training_started=False,
        release_admitted=False),allow_nan=False))

def require_dev_identity(q,*,step,objective,ids_sha,model_sha,registration_sha,targets=None):
    i=q["identity"]
    require(q["complete"] is True and i["step"]==step and i["objective"]==objective
        and i["ids_sha256"]==ids_sha and i["model_sha256"]==model_sha
        and i["registration_sha256"]==registration_sha
        and type(q["target_tokens"]) is int and q["target_tokens"]>0
        and (targets is None or q["target_tokens"]==targets)
        and math.isfinite(q["ce_nats"]) and q["ce_nats"]>=0,"complete checkpoint-bound development identity")

def generation_jobs(plan,arm,step):
    """Keep legacy eight-token timing filenames; long assays are separate."""
    policies=plan["fibre"] if arm=="ar_adaptive_fibre" else [plan["ordinary"]]
    for i,prompt in enumerate(plan["prompts"]):
        for decode in policies:
            yield i,prompt,decode,plan["max_tokens"],f"generation_{step:06d}_{i:02d}_{decode}.json"
        if step in plan.get("long_steps",[]):
            decode=plan["long_decode"];budget=plan["long_max_tokens"]
            yield i,prompt,decode,budget,f"generation_long_{step:06d}_{i:02d}_{decode}_{budget}.json"

def advance(a):
    s=strict_json(a.spec.read_bytes());source_identity(ROOT,s["source_head"])
    from scripts.x369_p0_active import admission
    admission(s,a.spec.resolve().parent)
    baseline_only=getattr(a,"baseline_only",False)
    preflight_only=getattr(a,"preflight_only",False)
    require(not (baseline_only and preflight_only),"distinct admission and baseline evaluation modes")
    require(0<a.timeout<=90 and 1<=a.chunks<=100 and 1<=a.eval_rows<=128 and a.every>=1,"budget")
    selected=tuple(a.arm or ARMS);require(len(set(selected))==len(selected),"duplicate arms")
    existing=a.output/"campaign.json"
    prior=strict_json(existing.read_bytes()) if existing.exists() else None
    language=getattr(a,"language_quality",False) or (prior.get("language_quality",False) if prior is not None else all(v.startswith("ar_") for v in selected))
    require(not language or all(v.startswith("ar_") for v in selected),"language-only cadence requires AR arms")
    start=s.get("continuation",{}).get("step",0)
    schedule=segment_schedule(start,s["steps"],s["chunk_steps"])
    milestones=[start]+[t for i,t in enumerate(schedule,1) if i%a.every==0 or i==len(schedule)]
    explicit=s.get("campaign_milestones")
    if explicit is not None:
        require(isinstance(explicit,list) and explicit==sorted(set(explicit))
            and set(explicit)<=set(schedule) and s["steps"] in explicit,"registered milestones")
        milestones=[start]+explicit
    retention=s.get("checkpoint_retention")
    if retention is not None:
        require(set(milestones[1:])<=set(retention["anchors"]),
            "all evaluation checkpoints retained")
    if start:
        parent=Path(s["continuation"]["run"])
        old=strict_json((parent/"registration.json").read_bytes())
        require(selected==(old["objective"]+"_"+old["method"],),"continuation must retain its original arm")
    dev=np.load((a.spec.parent/s["dev_ids"]["path"]).resolve(),mmap_mode="r",allow_pickle=False)
    n=(len(dev)+a.eval_rows-1)//a.eval_rows
    require(n>0 and dev.ndim==2 and dev.dtype==np.int64 and dev.shape[1]>=4,"valid development preflight words")
    pair_n=0
    if "paired_training" in s:
        p=(a.spec.resolve().parent/s["paired_training"]["path"]).resolve(strict=True)
        require(sha(p)==s["paired_training"]["sha256"],"paired corpus bytes")
        pair_n=sum(q["split"]=="development" for q in strict_json(p.read_bytes())["cases"])
        require(pair_n>0,"empty paired development")
    reg=dict(schema="x369.geometric-campaign.v1",spec_sha256=sha(a.spec),
        source_head=s["source_head"],arms=list(selected),schedule=schedule,milestones=milestones,
        prefix=a.prefix,rounds=a.rounds,sigma=a.sigma,eval_rows=a.eval_rows,workers=a.workers,
        comparison="same AR domain and same masked domain separately",
        heldout_selection=False,release_admitted=False)
    registered_preflight=getattr(a,"registered_update_preflight",False)
    if prior is not None:
        registered_preflight=registered_preflight or prior.get("registered_update_preflight",False)
    if registered_preflight:
        require(start==0 and all(not v.endswith("process_federated") for v in selected),"fresh registered preflight arms")
        reg["registered_update_preflight"]=True
    if prior is None or prior.get("clock_version")==2:reg["clock_version"]=2
    if language:reg["language_quality"]=True
    if language and (prior is None or prior.get("quality_version")==2):reg["quality_version"]=2
    extended=reg.get("quality_version")==2
    # A new AR campaign gets a small fixed inference assay at each dev milestone.
    # An existing registration is never retrofitted with a changed policy.
    if prior is not None:
        if "generation_plan" in prior:reg["generation_plan"]=prior["generation_plan"]
    elif language:
        reg["generation_plan"]=dict(prompts=["Once upon a time, a little girl found","The dog looked at the little bird and"],max_tokens=8,
            ordinary="cached",fibre=["stream","stream_fibre_radix"],fibre_max_nodes=64,fibre_tolerance=.02)
        long_tokens=getattr(a,"long_generation_tokens",None)
        if long_tokens is not None:
            require(type(long_tokens) is int and 8<long_tokens<=256,"long generation budget")
            long_steps=getattr(a,"long_generation_step",None) or [start,milestones[-1]]
            require(len(set(long_steps))==len(long_steps) and set(long_steps)<=set(milestones),"long generation milestones")
            reg["generation_plan"].update(long_max_tokens=long_tokens,long_steps=sorted(long_steps),long_decode="stream")
    plan=reg.get("generation_plan")
    if prior is not None and getattr(a,"long_generation_tokens",None) is not None:
        require(plan is not None and plan.get("long_max_tokens")==a.long_generation_tokens
            and (getattr(a,"long_generation_step",None) is None or
                 sorted(a.long_generation_step)==plan.get("long_steps")),"generation policy immutable")
    from scripts.x369_runtime_metrics import evaluation_plan
    assays=evaluation_plan(s,a.spec.parent)
    require(assays is None or all(v.startswith("ar_") for v in selected),"AR evaluation plan")
    def progress(arm):
        root=a.output/arm
        step=start
        for t in schedule:
            rp=root/f"receipt_{t:06d}.json"
            if not rp.exists():break
            step=t
        return step
    def preflight(arm):
        # Read-only except registration and receipts; the disposable
        # update case never publishes a checkpoint. Only at warm start.
        if not (a.preflight or baseline_only or registered_preflight) or progress(arm)!=start:return
        cases=["forward","cache","registered_update" if registered_preflight else "update"]
        if arm=="ar_adaptive_moment":cases.append("memory")
        if s.get("recurrent_executor","source")!="source" and s.get("spv_forward") is None:
            require(registered_preflight,"fixed executor requires actual registered update preflight")
            cases.insert(0,"executor_parity")
        if s.get("spv_forward") is not None:
            require(registered_preflight,"whole SPIR-V requires actual registered update")
            cases.insert(0,"spv_model")
            if s["spv_forward"]["kind"]=="resident_ar_consumer_cut_v2":cases.insert(1,"spv_local")
        root=a.output/arm;mp=root/"registration.json"
        for case in cases:
            out=root/f"preflight_{start:06d}_{case}.json"
            if not out.exists():invoke(a,arm,"preflight","--preflight-case",case)
            q=strict_json(out.read_bytes());reg=strict_json(mp.read_bytes())
            require(q["case"]==case and q["step"]==start and q["registration_sha256"]==sha(mp)
                and q["model_before_sha256"]==reg["initial_model_sha256"] and q["checkpoint_written"] is False,
                "preflight receipt identity")
            if case=="spv_model":
                from models.x369_signed_port_observation import verify as verify_port_observation
                rr=q["result"];port=rr["literal_signed_port_observation"]
                require(verify_port_observation(port,allow_transport=s.get("recurrent_executor")=="factored_bmm",batch=s["batch"])
                    and rr["route_ids_exact"] is all(v["raw_ids_exact"] for v in port["layers"])
                    and rr["signs_exact"] is all(v["raw_signs_exact"] for v in port["layers"])
                    and rr["registered_ordered_routes_exact"] is True and rr["registered_ordered_signs_exact"] is True
                    and rr["registered_source_guard_verified"] is True
                    and rr["passed"] is True and rr["replay_bitwise"] is True
                    and q["result"]["retained_suffix_bitwise"] is True and q["result"]["retained_source_guard_bitwise"] is True,
                    "whole resident model actual source parity")
                if s["spv_forward"]["kind"]=="resident_ar_consumer_cut_v2":
                    require(q["result"]["native_head_update_verified"] and q["result"]["coordinate_patch_verified"],"resident native update and patch source admission")
            if case=="spv_local":
                rr=q["result"]
                require(rr["passed"] and rr["restored_bitwise"] and (not rr["route_available"] or rr["route_cut_verified"]),
                    "actual local native/source consumer parity")
            if case=="executor_parity":
                require(q["result"]["passed"] is True and q["result"]["mode"]==s["recurrent_executor"]
                    and q["result"]["batch"]==s["batch"],"actual fixed executor parity")
                if s.get("resident_forward") is not None:
                    require(q["result"]["resident_forward"]["passed"] is True,"actual live resident replay parity")
            if case=="registered_update":
                result=q["result"]
                require(q["method"]==arm.split("_",1)[1] and result["actual_registered_dispatch"] is True
                    and result["first_chunk_end"]==schedule[0]
                    and [v["step"] for v in result["trace"]]==list(range(start+1,schedule[0]+1)),
                    "registered preflight dispatch and chunk")
                if s.get("resident_forward") is not None:
                    require(all(v["backward_calls"]==0 for v in result["trace"]) and
                        any(o["replays"]>0 for v in result["trace"] for o in v["resident_forward"]),
                        "actual registered update exercised resident forward")
                if s.get("spv_forward") is not None:
                    require(all(v["backward_calls"]==0 and v["native_model_calls"]>0
                        and v["baseline_route_guard"] is True for v in result["trace"]),
                        "actual whole resident forward update")
                    if s["spv_forward"]["kind"]=="resident_ar_consumer_cut_v2":
                        require(len(result["trace"])>=8 and len(result["trace"])%8==0 and all(v["schedule"]=="alternating_head_consumer_cut_v2" for v in result["trace"])
                            and any(v["native_head_updates"]>0 for v in result["trace"])
                            and any(v["native_proposal"]["kind"] in ("native","geometric") for v in result["trace"])
                            and (not result["trace"][0]["native_proposal"]["final_affine_available"] or any(v["native_proposal"]["kind"]=="retained_final_affine" for v in result["trace"]))
                            and (not result["trace"][0]["native_proposal"]["final_route_available"] or any(v["native_proposal"]["kind"]=="retained_route_credit" for v in result["trace"]))
                            and any(v["accepted"] and v["parameter_delta_norm"]>0 for v in result["trace"]),
                            "actual accepted learning and all available consumer-cut visits")
                minimum=s.get("min_training_tok_s")
                if minimum is not None:
                    require(type(minimum) in (int,float) and math.isfinite(minimum) and minimum>0,
                        "positive registered throughput threshold")
                    tokens=sum(v["target_tokens"] for v in result["trace"])
                    secs=sum(v["seconds"] for v in result["trace"])
                    measured=tokens/max(secs,1e-12)
                    print(json.dumps(dict(status="throughput_admission",arm=arm,
                        measured_target_tokens_per_second=measured,minimum=minimum,
                        passed=measured>=minimum,scope="actual disposable first registered chunk inner training")),flush=True)
                    require(measured>=minimum,"registered first-chunk throughput below floor; no sustained launch")
        print(json.dumps(dict(status="preflight_complete",arm=arm,cases=cases,step=start)),flush=True)
    def evaluate(arm,step):
        if step not in milestones:return
        for kind in (("ar",) if language else ("ar","block")):
            label=("quality_v2_" if extended else "quality_" if language else "")+kind
            out=a.output/arm/f"dev_{label}_{step:06d}.json"
            for _ in range(n):
                if out.exists():break
                invoke(a,arm,"quality_eval_v2" if extended else "quality_eval" if language else "eval","--eval-objective",kind)
            require(out.exists(),"complete fixed dev coverage before advance")
            q=strict_json(out.read_bytes())
            d=a.output/arm;mp=d/"registration.json";m=strict_json(mp.read_bytes())
            expected=m["initial_model_sha256"] if step==start else strict_json((d/f"receipt_{step:06d}.json").read_bytes())["model_sha256"]
            require_dev_identity(q,step=step,objective=kind,ids_sha=s["dev_ids"]["sha256"],model_sha=expected,
                registration_sha=sha(mp),targets=len(dev)*(dev.shape[1]-1) if kind=="ar" else None)
            if language:require(type(q["top1_correct"]) is int and 0<=q["top1_correct"]<=q["target_tokens"],"language quality coverage")
        if pair_n:
            out=a.output/arm/f"paired_dev_{step:06d}.json"
            for _ in range(pair_n):
                if out.exists():break
                invoke(a,arm,"paired_eval")
            require(out.exists(),"complete matched paired development")
            q=strict_json(out.read_bytes())
            require(q["complete"] is True and q["identity"]["step"]==step and
                q["identity"]["manifest_sha256"]==s["paired_training"]["sha256"],"paired development identity")
        if s.get("stream_training_window") is not None:
            out=a.output/arm/f"stream_dev_{step:06d}.json"
            for _ in range(len(dev)):
                if out.exists():break
                invoke(a,arm,"stream_eval")
            require(out.exists(),"complete matched streaming development")
            q=strict_json(out.read_bytes())
            require(q["complete"] is True and q["identity"]["step"]==step and
                q["identity"]["window"]==s["stream_training_window"],"stream development identity")
    def additional_assays(arm,step):
        if assays is None or step not in milestones:return
        d=a.output/arm;mp=d/"registration.json"
        m=strict_json(mp.read_bytes())
        expected=m["initial_model_sha256"] if step==start else strict_json((d/f"receipt_{step:06d}.json").read_bytes())["model_sha256"]
        for kind in ("retention","competence"):
            for name,v in assays[kind].items():
                count=(v["rows"]+a.eval_rows-1)//a.eval_rows if kind=="retention" else len(v["rows"])
                prefix="dev_retention" if kind=="retention" else "competence"
                out=d/f"{prefix}_{name}_{step:06d}.json"
                for _ in range(count):
                    if out.exists():break
                    invoke(a,arm,kind+"_eval","--cohort",name)
                require(out.exists(),"complete registered "+kind)
                q=strict_json(out.read_bytes());i=q["identity"]
                require(q["complete"] is True and i["step"]==step and i["model_sha256"]==expected
                    and i["registration_sha256"]==sha(mp) and i["plan_sha256"]==assays["sha256"] and i["cohort"]==name
                    and i["ids_sha256" if kind=="retention" else "bank_sha256"]==v["sha256"],"cohort identity")
    def generation(arm,step):
        missing=[]
        if plan is None or step not in milestones:return missing
        d=a.output/arm;mp=d/"registration.json"
        m=strict_json(mp.read_bytes())
        expected=m["initial_model_sha256"] if step==start else strict_json((d/f"receipt_{step:06d}.json").read_bytes())["model_sha256"]
        for i,prompt,decode,budget,name in generation_jobs(plan,arm,step):
            out=d/name
            if not out.exists():
                try:invoke(a,arm,"generate","--prompt",prompt,"--max-tokens",str(budget),
                    "--decode",decode,"--fibre-max-nodes",str(plan["fibre_max_nodes"]),
                    "--fibre-tolerance",str(plan["fibre_tolerance"]),"--generation-receipt",str(out.resolve()))
                except (subprocess.TimeoutExpired,subprocess.CalledProcessError):
                    missing.append(dict(arm=arm,step=step,prompt_index=i,policy=decode,max_tokens=budget))
                    print(json.dumps(dict(status="generation_unpaid",**missing[-1])),flush=True)
                    import os
                    from scripts.x369_device_lease import check_available
                    check_available()
                    if os.environ.get("X369_STOP_ON_CHILD_FAILURE")=="1":raise
                    continue
            q=strict_json(out.read_bytes());g=q["generation_policy"]
            require(q["step"]==step and q["model_sha256"]==expected and q["registration_sha256"]==sha(mp)
                and g["prompt"]==prompt and g["decode"]==decode and g["max_tokens"]==budget,"generation identity")
        return missing
    with run_lock(a.output.resolve()):
        a.output.mkdir(parents=True,exist_ok=True);mp=a.output/"campaign.json"
        if mp.exists():require(strict_json(mp.read_bytes())==reg,"campaign changed")
        else:
            require(not any(a.output.iterdir()),"new campaign directory")
            if retention is not None:
                import shutil
                from scripts.x369_checkpoint_retention import planned_payload_budget
                budget=planned_payload_budget(len(retention["anchors"]),len(selected),
                    retention["max_checkpoint_bytes"],retention["reserve_bytes"])
                require(shutil.disk_usage(a.output).free>=budget["total_allowance_bytes"],
                    "registered milestone payload allowance does not fit")
            exclusive_json(mp,reg)
        from scripts.x369_gfx803_observer import passive_observation
        with passive_observation(a,sha(a.output/"campaign.json")):
            baseline_missing=[]
            for arm in selected:
                d=a.output/arm;mp=d/"registration.json"
                if mp.exists():
                    actual,_=chain(d,strict_json(mp.read_bytes()))
                    require(actual==progress(arm),"validated checkpoint chain")
                if baseline_only or preflight_only:require(progress(arm)==start,"admission-only requires initial segment cursor")
                preflight(arm)
                if preflight_only:continue
                evaluate(arm,progress(arm));baseline_missing.extend(generation(arm,progress(arm)));additional_assays(arm,progress(arm))
            # Ordinary AR controls must start from the identical actual model.
            ordinary=[v for v in selected if v in ("ar_adamw","ar_geometric","ar_adaptive_unified")]
            require(len({strict_json((a.output/v/"registration.json").read_bytes())["initial_model_sha256"] for v in ordinary})<=1,"matched warm model identity")
            if preflight_only:
                print(json.dumps(dict(status="preflight_only_complete",progress={v:progress(v) for v in selected},training_started=False,release_admitted=False)),flush=True);return
            if baseline_only:
                print(json.dumps(dict(status="baseline_only_incomplete" if baseline_missing else "baseline_only_complete",progress={v:progress(v) for v in selected},
                    missing_generation=baseline_missing,training_started=False,release_admitted=False)),flush=True);return
            # One bounded child per arm in each round; never choose by scores.
            tic=time.perf_counter();initial=sum(progress(arm) for arm in selected)
            for _ in range(a.chunks):
                for arm in selected:
                    t=progress(arm)
                    if t==s["steps"]:continue
                    invoke(a,arm,"train");end=progress(arm)
                    require(end==(schedule[0] if t==start else schedule[schedule.index(t)+1]),"unexpected progress")
                    evaluate(arm,end);generation(arm,end);additional_assays(arm,end)
                    current={name:progress(name) for name in selected}
                    elapsed=time.perf_counter()-tic;done=sum(current.values())-initial
                    remaining=sum(s["steps"]-v for v in current.values())
                    rate=done/max(elapsed,1e-12)
                    print(json.dumps(dict(status="committed_chunk",progress=current,target=s["steps"],
                        session_steps=done,session_elapsed_seconds=elapsed,session_steps_per_second=rate,
                        remaining_steps=remaining,estimated_remaining_seconds=remaining/rate if rate else None,
                        eta_includes_observed_eval_overhead_only=True)),flush=True)
            print(json.dumps(dict(progress={arm:progress(arm) for arm in selected},
                target=s["steps"],milestones=milestones,release_admitted=False)))
def family_learning_summary(trace):
    """Locate weak update families without inferring dev causality.
    Within-batch measured gain only, weighted by actual target exposure.
    A missing metric remains unobserved, not zero gain.
    """
    groups={}
    for q in trace:
        name=q.get("parameter") or q.get("active_family_objective") or "unlabelled"
        k=str(name);g=groups.setdefault(k,dict(visits=0,seconds=0.,target_tokens=0,
            ce_gain_weighted_sum=0.,ce_observed_tokens=0,positive_ce_visits=0,nonpositive_ce_visits=0,
            metric_solve_visits=0,metric_converged_visits=0))
        g["visits"]+=1;g["seconds"]+=q["seconds"];g["target_tokens"]+=q["target_tokens"]
        x,y=q.get("train_ce_before"),q.get("train_ce_after")
        if isinstance(x,(int,float)) and isinstance(y,(int,float)) and math.isfinite(x) and math.isfinite(y):
            gain=x-y;n=q["target_tokens"]
            g["ce_gain_weighted_sum"]+=gain*n;g["ce_observed_tokens"]+=n
            g["positive_ce_visits" if gain>0 else "nonpositive_ce_visits"]+=1
        m=q.get("metric_solve")
        if isinstance(m,dict):
            g["metric_solve_visits"]+=1;g["metric_converged_visits"]+=int(m.get("converged") is True)
    for g in groups.values():
        n=g["ce_observed_tokens"];sec=g["seconds"]
        g["mean_within_batch_ce_gain"]=g["ce_gain_weighted_sum"]/n if n else None
        g["targets_per_second"]=g["target_tokens"]/sec if sec>0 else None
    return dict(groups=groups,scope="within-batch diagnostics; not development gain or causal attribution")

def trace_summary(trace):
    if not trace:return dict(steps=0,target_tokens=0,seconds=0.,tokens_per_second=None,
        peak_allocated_bytes=None,train_ce_before=None,train_ce_after=None,points=[])
    n=0;secs=0.;points=[];seen=set();draws=0
    for q in trace:
        n+=q["target_tokens"];secs+=q["seconds"]
        seen.update(q["row_indices"]);draws+=len(q["row_indices"])
        points.append(dict(step=q["step"],tokens=n,seconds=secs,row_draws=draws,distinct_rows=len(seen),
            ce_before=q.get("train_ce_before"),ce_after=q.get("train_ce_after"),
            objective_before=q.get("objective_before"),objective_after=q.get("objective_after"),
            tokens_per_second=q["tokens_per_second"],peak_allocated_bytes=q["peak_bytes"]))
    flags={k:dict(observed=sum(type(q.get(k)) is bool for q in trace),accepted=sum(q.get(k) is True for q in trace))
        for k in ("accepted","head_accepted","route_accepted","affine_accepted")}
    work={k:dict(observed=sum(type(q.get(k)) is int for q in trace),total=sum(q[k] for q in trace if type(q.get(k)) is int))
        for k in ("backward_calls","full_source_calls","model_forward_calls","suffix_blocks","full_expert_suffix_calls")}
    return dict(steps=len(trace),target_tokens=n,seconds=secs,tokens_per_second=n/max(secs,1e-12),
        steps_per_second=len(trace)/max(secs,1e-12),proposal_flags=flags,work_counters=work,
        family_learning=family_learning_summary(trace),
        peak_reserved_bytes=max((q["peak_reserved_bytes"] for q in trace if "peak_reserved_bytes" in q),default=None),
        peak_incremental_allocated_bytes=max((q["peak_incremental_allocated_bytes"] for q in trace if "peak_incremental_allocated_bytes" in q),default=None),
        peak_allocated_bytes=max(q["peak_bytes"] for q in trace),
        train_ce_before=trace[0].get("train_ce_before"),train_ce_after=trace[-1].get("train_ce_after"),
        points=points)


def language_curve(arm,train_rows):
    """Attach actual cumulative compute and coverage to complete AR dev points.
    Segment-relative counters: an extended run does not pretend to include
    the parent segment's compute. No interpolation or heldout selection.
    """
    start=arm["start"];trace=arm["training"]["points"]
    by_step={q["step"]:q for q in trace}
    out=[]
    for q in sorted(arm["development"],key=lambda q:q["identity"]["step"]):
        if q["identity"]["objective"]!="ar":continue
        t=q["identity"]["step"]
        require(t==start or t in by_step,"quality point has no committed compute")
        p=by_step.get(t,dict(tokens=0,seconds=0.,row_draws=0,distinct_rows=0))
        n=q["target_tokens"];correct=q.get("top1_correct")
        require(type(n)is int and n>0 and math.isfinite(q["ce_nats"]),"finite language point")
        if correct is not None:
            require(type(correct)is int and 0<=correct<=n and q["top1_accuracy"]==correct/n,"accuracy accounting")
        draws=p["row_draws"];distinct=p["distinct_rows"]
        out.append(dict(step=t,segment_target_tokens=p["tokens"],segment_train_seconds=p["seconds"],
            segment_row_draws=draws,segment_distinct_rows=distinct,
            segment_row_coverage=distinct/train_rows,segment_equivalent_passes=draws/train_rows,
            dev_target_tokens=n,dev_ce_nats=q["ce_nats"],dev_perplexity=math.exp(q["ce_nats"]),
            dev_bits_per_token=q["ce_nats"]/math.log(2),dev_top5_accuracy=q.get("top5_accuracy"),
            dev_expected_calibration_error=q.get("expected_calibration_error"),
            dev_mean_top1_confidence=q.get("mean_top1_confidence"),dev_top1_accuracy=None if correct is None else correct/n,
            model_sha256=q["identity"]["model_sha256"]))
    if out and out[0]["step"]==start:
        baseline=out[0]
        for q in out:
            delta=baseline["dev_ce_nats"]-q["dev_ce_nats"]
            n=q["segment_target_tokens"];sec=q["segment_train_seconds"]
            q.update(ce_reduction_from_baseline=delta,perplexity_reduction_fraction=-math.expm1(-delta),
                top1_change=None if q["dev_top1_accuracy"] is None or baseline["dev_top1_accuracy"] is None else q["dev_top1_accuracy"]-baseline["dev_top1_accuracy"],
                ce_reduction_per_million_targets=delta*1e6/n if n else None,
                ce_reduction_per_training_hour=delta*3600/sec if sec else None)
    return out

def matched_language(arms,train_rows):
    require(type(train_rows)is int and train_rows>0,"positive registered train size")
    curves={k:language_curve(v,train_rows) for k,v in arms.items() if "development" in v}
    # Match only actual complete observations at equal segment start and
    # target-token exposure; different optimizer costs remain visible.
    groups={}
    for name,curve in curves.items():
        for q in curve:
            key=(arms[name]["start"],q["step"],q["segment_target_tokens"],q["dev_target_tokens"])
            groups.setdefault(key,{})[name]=q
    return dict(curves=curves,matched=[dict(start=k[0],step=k[1],segment_target_tokens=k[2],
        dev_target_tokens=k[3],arms=v) for k,v in sorted(groups.items()) if len(v)>1],
        scope="same campaign, segment-relative compute, no heldout, no interpolation",
        generation_quality_measured=False,release_admitted=False)


def child_summary(root,reg_sha):
    """Sum observed child elapsed times, including failures; no invented
    durations for killed supervisors or historical uninstrumented runs."""
    by={};unfinished=[]
    for p in sorted((root/"runtime").glob("attempt_*_start.json")):
        s=strict_json(p.read_bytes())
        require(s["campaign_sha256"]==reg_sha and s["schema"]=="x369.campaign.child.v1","child identity")
        finish=p.with_name(p.name.replace("_start.json","_finish.json"))
        if not finish.exists():unfinished.append(s);continue
        q=strict_json(finish.read_bytes())
        require(all(q[k]==v for k,v in s.items()) and q["status"] in ("complete","timeout","failed","interrupted")
            and math.isfinite(q["elapsed_seconds"]) and q["elapsed_seconds"]>=0,"child finish identity")
        a=by.setdefault(q["arm"],{}).setdefault(q["action"],dict(attempts=0,seconds=0.,completed=0,failed=0,timeouts=0,interrupted=0))
        a["attempts"]+=1;a["seconds"]+=q["elapsed_seconds"]
        v=q.get("resources") or {}
        for key in ("child_rss_peak_sampled_bytes","child_hwm_peak_observed_bytes"):
            if v.get(key) is not None:a[key]=max(a.get(key,0),v[key])
        if v.get("device_energy_sampled_estimate_joules") is not None:
            a["device_energy_sampled_estimate_joules"]=a.get("device_energy_sampled_estimate_joules",0.)+v["device_energy_sampled_estimate_joules"]
            a["device_power_sampled_span_seconds"]=a.get("device_power_sampled_span_seconds",0.)+v["device_power_sampled_span_seconds"]
            a["device_energy_observed_attempts"]=a.get("device_energy_observed_attempts",0)+1
        a[dict(complete="completed",failed="failed",timeout="timeouts",interrupted="interrupted")[q["status"]]]+=1
    from scripts.x369_gfx803_observer import observation_summary
    return dict(by_arm_action=by,unfinished=unfinished,
        passive_observation=observation_summary(root,reg_sha),
        observed_child_seconds=sum(v["seconds"] for a in by.values() for v in a.values()),
        scope="observed child wall time including load, evaluation and failed work; excludes supervisor downtime, unrecorded history and unfinished duration")

def report(a,*,emit=True):
    # No GPU work, no scoring-driven selection and no training changes.
    s=strict_json(a.spec.read_bytes());root=a.output.resolve()
    with run_lock(root):
        reg=strict_json((root/"campaign.json").read_bytes())
        require(reg["spec_sha256"]==sha(a.spec) and reg["source_head"]==s["source_head"],"campaign spec identity")
        source_identity(ROOT,s["source_head"])
        from scripts.x369_runtime_metrics import evaluation_plan,retention_delta
        assays=evaluation_plan(s,a.spec.parent)
        result={};match_ids={}
        for arm in reg["arms"]:
            d=root/arm;mp=d/"registration.json"
            if not mp.exists():
                result[arm]=dict(status="not_registered");continue
            m=strict_json(mp.read_bytes());obj,method=arm.split("_",1)
            require(m["spec"]==s and m["objective"]==obj and m["method"]==method
                and m["schedule"]==reg["schedule"]
                and all(m[k]==reg[k] for k in ("prefix","rounds","sigma","eval_rows")),
                "arm registration identity")
            step,last=chain(d,m);start=segment_start(m)
            match_ids[arm]=dict(initial_model_sha256=m["initial_model_sha256"],
                source_head=m["source"]["head"],runtime=m["runtime"],execution=m["execution"],
                trainable=m["trainable"],geometry=m["geometry"],objective=m["objective"],
                prefix=m["prefix"],rounds=m["rounds"],eval_rows=m["eval_rows"],
                start=start,initial_attention=m.get("transfer",{}).get("attention_mode","kv"),
                assets={k:s[k]["sha256"] for k in ("teacher","tokenizer","train_ids","dev_ids","config","paired_training","plato_keys")
                    if s.get(k) is not None},
                settings={k:s.get(k) for k in ("seed","batch","grad_clip","lambda_geo","mode",
                    "train_scope","use_resonator","hyperfabric_residual","stream_training_window","recurrent_executor","eval_batch",
                    "moment_feature","moment_retrieval")},
                evaluation_plan_sha256=s.get("evaluation_plan",{}).get("sha256") if s.get("evaluation_plan") else None,
                comparison_policy=dict(method=m["method"],learning_rate=s["learning_rate"],sigma=m["sigma"],
                    route_metric=s.get("route_metric","source_euclidean"),joint_secant=s.get("joint_secant",False),
                    optimizer_control=s.get("optimizer_control"),sparse_credit=s.get("sparse_credit"),
                    resident_forward=s.get("resident_forward"),spv_forward=s.get("spv_forward"),
                    checkpoint_retention=s.get("checkpoint_retention")))
            points=[];stream=[];paired=[];generations=[];missing_generation=[];checkpoints=[]
            extra={"retention":{},"competence":{}};missing_assays=[]
            for t in [start]+[v for v in m["schedule"] if v<=step]:
                expected=m["initial_model_sha256"] if t==start else strict_json((d/f"receipt_{t:06d}.json").read_bytes())["model_sha256"]
                if t!=start:
                    cp=d/f"step_{t:06d}.pt";receipt=strict_json((d/f"receipt_{t:06d}.json").read_bytes())
                    publication=receipt.get("checkpoint_metrics")
                    checkpoints.append(dict(step=t,bytes=cp.stat().st_size if cp.exists() else None,
                        original_bytes=None if publication is None else publication.get("bytes"),
                        payload_retired=not cp.exists(),publication=publication))
                if assays is not None and t in reg["milestones"]:
                    for kind in extra:
                        for name,v in assays[kind].items():
                            prefix="dev_retention" if kind=="retention" else "competence"
                            p=d/f"{prefix}_{name}_{t:06d}.json"
                            if not p.exists():missing_assays.append(dict(kind=kind,cohort=name,step=t));continue
                            q=strict_json(p.read_bytes());i=q["identity"]
                            require(q["complete"] is True and i["step"]==t and i["model_sha256"]==expected
                                and i["registration_sha256"]==sha(mp) and i["plan_sha256"]==assays["sha256"]
                                and i["cohort"]==name and i["ids_sha256" if kind=="retention" else "bank_sha256"]==v["sha256"],"cohort report identity")
                            extra[kind].setdefault(name,[]).append(q)
                plan=reg.get("generation_plan")
                if plan is not None and t in reg["milestones"]:
                    for j,prompt,decode,budget,name in generation_jobs(plan,arm,t):
                        p=d/name
                        if not p.exists():missing_generation.append(dict(step=t,prompt_index=j,policy=decode,max_tokens=budget));continue
                        q=strict_json(p.read_bytes());g=q["generation_policy"]
                        require(q["step"]==t and q["model_sha256"]==expected and q["registration_sha256"]==sha(mp)
                            and g["prompt"]==prompt and g["decode"]==decode and g["max_tokens"]==budget,"generation report identity")
                        generations.append(q)
                for kind in (("ar",) if reg.get("language_quality") else ("ar","block")):
                    label=("quality_v2_" if reg.get("quality_version")==2 else "quality_" if reg.get("language_quality") else "")+kind
                    p=d/f"dev_{label}_{t:06d}.json"
                    if not p.exists():continue
                    q=strict_json(p.read_bytes());i=q["identity"]
                    require(q["complete"] is True and i["step"]==t and i["model_sha256"]==expected
                        and i["registration_sha256"]==sha(mp) and i["objective"]==kind
                        and i["ids_sha256"]==s["dev_ids"]["sha256"],"dev report identity")
                    points.append(q)
                for label,collection in (("stream_dev",stream),("paired_dev",paired)):
                    p=d/f"{label}_{t:06d}.json"
                    if not p.exists():continue
                    q=strict_json(p.read_bytes());i=q["identity"]
                    require(q["complete"] is True and i["step"]==t and i["model_sha256"]==expected
                        and i["registration_sha256"]==sha(mp),"auxiliary report identity")
                    if label=="stream_dev":require(i["ids_sha256"]==s["dev_ids"]["sha256"] and i["window"]==s["stream_training_window"],"stream report scope")
                    else:require(i["manifest_sha256"]==s["paired_training"]["sha256"],"paired report scope")
                    collection.append(q)
            result[arm]=dict(step=step,target=s["steps"],start=start,execution=m["execution"],
                training=trace_summary([] if last is None else last["trace"][start:]),development=points,
                stream_development=stream,paired_development=paired,generation=generations,
                missing_generation=missing_generation,checkpoint_sizes=checkpoints,
                retention={k:retention_delta(v) for k,v in extra["retention"].items()},
                competence=extra["competence"],missing_assays=missing_assays,evaluation_plan_registered=assays is not None)
        summary=dict(schema="x369.geometric-campaign.report.v1",campaign=reg,
            arms=result,match_identity=match_ids,heldout_opened=False,release_admitted=False,
            runtime=child_summary(root,sha(root/"campaign.json")))
        if reg.get("language_quality"):
            train=(a.spec.parent/s["train_ids"]["path"]).resolve(strict=True)
            require(sha(train)==s["train_ids"]["sha256"],"report train bytes")
            arr=np.load(train,mmap_mode="r",allow_pickle=False)
            summary["language_quality"]=matched_language(result,len(arr))
            if reg.get("clock_version")==2:
                from scripts.x369_gate_f_compare import milestone_clock
                summary["milestone_clock"]=milestone_clock(root,sha(root/"campaign.json"),reg,result)
        if emit:print(json.dumps(summary,allow_nan=False))
        return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    z=sub.add_parser("prepare")
    for k in ("spec","old-checkout","output"):z.add_argument("--"+k,type=Path,required=True)
    z.add_argument("--source-head",required=True);z.add_argument("--steps",type=int,default=20)
    z.add_argument("--chunk-steps",type=int,default=1)
    z.add_argument("--milestone",action="append",type=int)
    z.add_argument("--retain-milestones",action="store_true",help="NEW run: retain anchors/latest, deliberately retire superseded nonanchor payloads")
    z.add_argument("--max-checkpoint-mib",type=int);z.add_argument("--reserve-gib",type=int,default=4)
    z.add_argument("--corpus",type=Path);z.add_argument("--corpus-sha256")
    z.add_argument("--warm-parent-run",type=Path);z.add_argument("--warm-parent-step",type=int)
    z.add_argument("--evaluation-plan",type=Path);z.add_argument("--evaluation-plan-sha256")
    z.add_argument("--route-metric",choices=("source_euclidean","fisher384","fisher_hyperfabric"))
    z.add_argument("--hyperfabric-residual",choices=("pair","e8"))
    z.add_argument("--adamw-fibre",action="store_true")
    z.add_argument("--recurrent-executor",choices=("source","packed_bmm","masked_linear","factored_bmm"))
    z.add_argument("--batch",type=int)
    z.add_argument("--eval-batch",type=int)
    z.add_argument("--joint-secant",action="store_true")
    z.add_argument("--muon-lr",type=float)
    z.add_argument("--sparse-max-nodes",type=int)
    z.add_argument("--sparse-output-tolerance",type=float)
    z.add_argument("--sparse-mass-tolerance",type=float)
    z.add_argument("--stream-training-window",type=int)
    z.add_argument("--moment-feature",choices=("369","signed2"))
    z.add_argument("--moment-catalog",type=int);z.add_argument("--moment-mix",type=float,default=.25)
    z.add_argument("--moment-temperature",type=float,default=1.)
    z=sub.add_parser("extend")
    for k in ("spec","old-checkout","parent-run","output"):z.add_argument("--"+k,type=Path,required=True)
    z.add_argument("--parent-step",type=int,required=True);z.add_argument("--source-head",required=True)
    z.add_argument("--steps",type=int,required=True);z.add_argument("--chunk-steps",type=int,default=2)
    z.add_argument("--milestone",action="append",type=int)
    z.add_argument("--retain-milestones",action="store_true")
    z.add_argument("--max-checkpoint-mib",type=int);z.add_argument("--reserve-gib",type=int,default=4)
    z=sub.add_parser("audit-inputs");z.add_argument("--spec",type=Path,required=True)
    z=sub.add_parser("advance")
    for k in ("spec","output"):z.add_argument("--"+k,type=Path,required=True)
    z.add_argument("--arm",action="append",choices=ARMS+OPTIONAL_ARMS)
    z.add_argument("--prefix",type=int,default=32);z.add_argument("--rounds",type=int,default=4)
    z.add_argument("--sigma",type=float,default=.001);z.add_argument("--eval-rows",type=int,default=4)
    z.add_argument("--workers",type=int,default=2)
    z.add_argument("--chunks",type=int,default=1);z.add_argument("--every",type=int,default=5)
    z.add_argument("--timeout",type=float,default=90)
    z.add_argument("--gfx803-observer-root",type=Path)
    z.add_argument("--gfx803-observer-head")
    z.add_argument("--gfx803-observer-seconds",type=int,default=3600)
    z.add_argument("--language-quality",action="store_true",help="new AR-only cadence with separate CE/top1 receipts")
    z.add_argument("--baseline-only",action="store_true",help="native preflight and baseline receipts only; no persistent updates")
    z.add_argument("--preflight",action="store_true",help="bounded disposable source checks at initial warm step")
    z.add_argument("--registered-update-preflight",action="store_true",help="new campaign: actual first registered training chunk without checkpoint publication")
    z.add_argument("--long-generation-tokens",type=int)
    z.add_argument("--long-generation-step",action="append",type=int)
    z=sub.add_parser("report")
    for k in ("spec","output"):z.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();{"prepare":prepare,"extend":extend,"audit-inputs":audit_inputs,"advance":advance,"report":report}[a.action](a)
if __name__=="__main__":main()
