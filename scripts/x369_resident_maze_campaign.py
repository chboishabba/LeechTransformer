"""Resident multi-episode compact maze campaign.
Reuse the admitted model loader and native adaptive/AdamW learning owners.
Only immutable episode boundaries are durable; a hard kill mid-episode
requires replay of that episode. No original graph in the compact loop.
"""
import argparse,json,math,time,os
from pathlib import Path
import torch
from scripts.x369_plato_local import digest,atomic_save
from scripts.x369_run_connectome_maze import open_maze_model
from scripts.x369_egocentric_maze import Maze,validate_splits
from models.x369_embodied_lila import ARMS,train_episode,collect
from models.x369_embodied_eligibility import forward_episode,meta_forward_episode
from scripts.x369_audit_resident_maze_chain import (
    audit,objective_plan,phase_at,phase_reset,evaluation_path,objective_selection)

SCHEMA="x369.connectome-resident.v1"

def frozen_names(net):
    return {k for k,p in net.named_parameters(remove_duplicate=False) if not p.requires_grad}

def delta(net):
    """Do not republish pinned immutable parameters. Persistent buffers
    and extra state are retained. No duplicated previous episode history."""
    frozen=frozen_names(net)
    return {k:v for k,v in net.state_dict().items() if k not in frozen}

def restore(net,checkpoint):
    expected=set(delta(net))
    if set(checkpoint)!=expected:raise ValueError("exact delta ownership")
    result=net.load_state_dict(checkpoint,strict=False)
    if set(result.missing_keys)!=frozen_names(net) or result.unexpected_keys:
        raise ValueError("immutable source restoration")

@torch.no_grad()
def initialize_control(net,s):
    control=s.get("initialization_control","source")
    if control not in ("source","signed_tile_null"):raise ValueError("control family")
    if control=="signed_tile_null":
        # Preserve tile addresses and absolute coefficient magnitudes,
        # disrupt signed directional geometry. Not a biological rewire.
        gen=torch.Generator(device=next(net.core.parameters()).device).manual_seed(s["seed"]+731)
        for layer in (net.core.M,net.core.C):
            v=layer.values;sign=torch.randint(0,2,v.shape,device=v.device,generator=gen)
            v.mul_(sign.mul(2).sub(1))
    scope=s.get("core_scope","trainable")
    if scope=="frozen":net.core.requires_grad_(False)
    elif scope=="sampled_C_only":
        if control!="source":raise ValueError("sampled writeback requires original signed source")
        net.core.requires_grad_(False);net.core.C.requires_grad_(True)
    elif scope!="trainable":raise ValueError("core scope")
    if not any(p.requires_grad for p in net.parameters()):raise ValueError("no active learner")
    return control

def main():
    p=argparse.ArgumentParser();p.add_argument("action",choices=("train","evaluate","language-evaluate"))
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--manifest-sha",required=True)
    p.add_argument("--directory",type=Path,required=True)
    p.add_argument("--previous",type=Path);p.add_argument("--previous-sha")
    p.add_argument("--final-sha",help="completed chain identity for phased evaluation")
    p.add_argument("--max-episodes",type=int,default=4);p.add_argument("--soft-seconds",type=float,default=75)
    a=p.parse_args();start=time.monotonic()
    if (digest(a.manifest)!=a.manifest_sha or not 1<=a.max_episodes<=128
            or not math.isfinite(a.soft_seconds) or not 0<a.soft_seconds<=90
            or (a.previous is None)!=(a.previous_sha is None)):raise ValueError("campaign identity/budget")
    deadline=start+a.soft_seconds
    s=json.loads(a.manifest.read_bytes());base=a.manifest.parent
    if (s["schema"]!="x369.connectome-maze.v1" or s["carrier"]!="compact"
            or s["lila"]["kind"]!="lila" or s["arm"] not in ARMS or type(s["carry"])is not bool
            or s["learning"] not in ("adamw","forward") or type(s["seed"])is not int
            or type(s["max_steps"])is not int or s["max_steps"]<1):
        raise ValueError("registered resident campaign")
    collective=s.get("collective_proposals",False)
    if type(collective) is not bool or (collective and s["learning"]!="forward"):
        raise ValueError("collective probes require explicit forward-only campaign")
    if s.get("backbone_scope","all_active") not in ("all_active","moe_only","frozen"):
        raise ValueError("backbone scope")
    ms=[Maze(m["family"],m["split"],tuple(m["grid"]),m.get("heading",0)) for m in s["mazes"]]
    validate_splits(ms)
    schedule=s["train_schedule"];evaluation=s["evaluation_schedule"]
    if (not schedule or not evaluation
            or any(type(i)is not int or not 0<=i<len(ms) or ms[i].split!="train" for i in schedule)
            or any(type(i)is not int or not 0<=i<len(ms) or ms[i].split not in ("dev","heldout") for i in evaluation)
            or len(set(evaluation))!=len(evaluation)):raise ValueError("split-bound schedule")
    plan=objective_plan(s);meta=objective_selection(s)
    rechart=meta.get("assessment_rechart") if meta else None
    current_assessment=meta["assessment"] if meta else None
    if rechart and a.action=="train":
        ledger=audit(a.manifest,a.manifest_sha,a.directory)
        if not ledger["clean"] or ledger["latest_sha"]!=a.previous_sha:
            raise ValueError("rechart resume requires clean audited latest chain")
        current_assessment=ledger["current_assessment"]
    language_eval=a.action=="language-evaluate"
    phased_eval=bool(plan and a.action=="evaluate")
    if language_eval or phased_eval:
        if language_eval and "language_retention" not in s:raise ValueError("registered language retention required")
        if (phased_eval and a.previous is None) or not a.final_sha:
            raise ValueError("evaluation requires milestone and final pins")
        ledger=audit(a.manifest,a.manifest_sha,a.directory)
        if not ledger["complete"] or not ledger["clean"] or ledger["latest_sha"]!=a.final_sha:
            raise ValueError("evaluate only after complete clean frozen training")
    elif a.final_sha is not None:raise ValueError("final pin only for phased evaluation")
    a.directory.mkdir(parents=True,exist_ok=True)
    if s.get("require_port_anchor") is not True:raise ValueError("resident production requires anchored unforced chart")
    net=open_maze_model(s,base);control=initialize_control(net,s)
    track_language="language_retention" in s
    if track_language:
        from scripts.x369_source_acceptance import model_digest
        initial_backbone_sha=model_digest(net.backbone)
        current_backbone_sha=initial_backbone_sha
    dev=next(net.parameters()).device
    if dev.type!="cuda":raise ValueError("native GPU required")
    opt=None
    if s["learning"]=="adamw" and not language_eval:
        if not math.isfinite(s["lr"]) or s["lr"]<=0:raise ValueError("learning rate")
        opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=s["lr"])
    revision=0;accepted=0;parent=None
    if a.previous is not None:
        if digest(a.previous)!=a.previous_sha:raise ValueError("parent bytes")
        cp=torch.load(a.previous,map_location="cpu",weights_only=True)
        if (cp["schema"]!=SCHEMA or cp["manifest_sha"]!=a.manifest_sha
                or cp["control"]!=control or cp["learning"]!=s["learning"]
                or not 1<=cp["revision"]<=len(schedule) or cp["index"]!=schedule[cp["revision"]-1]):
            raise ValueError("checkpoint identity")
        # Require the immediate predecessor in this same durable directory.
        # Older ancestry is checked by the separate receipt-chain audit.
        if a.previous.resolve()!= (a.directory/f"episode_{cp['revision']:06d}.pt").resolve():
            raise ValueError("resume from canonical checkpoint path")
        if cp["revision"]==1:
            if cp["parent_sha"] is not None:raise ValueError("first parent")
        else:
            pred=a.directory/f"episode_{cp['revision']-1:06d}.pt"
            if not pred.is_file() or digest(pred)!=cp["parent_sha"]:raise ValueError("predecessor bytes")
        if plan and (cp.get("objective_phase")!=phase_at(plan,cp["revision"]) or
                cp.get("optimizer_reset") is not phase_reset(plan,cp["revision"],s["learning"])):
            raise ValueError("resume objective phase identity")
        if not (phased_eval or language_eval) and cp["revision"]<len(schedule) and (a.directory/f"episode_{cp['revision']+1:06d}.pt").exists():
            raise ValueError("resume from latest committed boundary")
        restore(net,cp["delta"])
        if track_language:
            current_backbone_sha=model_digest(net.backbone)
            if cp.get("initial_backbone_sha256")!=initial_backbone_sha or cp.get("backbone_sha256")!=current_backbone_sha:
                raise ValueError("retained backbone identity")
        if opt is not None:opt.load_state_dict(cp["optimizer"])
        elif s["learning"]=="forward" and cp["optimizer"] is not None:raise ValueError("forward-only state")
        revision=cp["revision"];accepted=cp["accepted_updates"];parent=a.previous_sha
        del cp
    if language_eval:
        milestones={0,len(schedule)}|{p["end"] for p in plan}
        if revision not in milestones or (revision and ledger["records"][revision-1]["sha256"]!=parent):
            raise ValueError("registered frozen language milestone")
        def source_guard():
            if (digest(a.manifest)!=a.manifest_sha or
                    digest(a.directory/f"episode_{len(schedule):06d}.pt")!=a.final_sha or
                    (revision and digest(a.previous)!=parent)):
                raise ValueError("changed evaluation source")
        from scripts.x369_resident_language_retention import run
        run(net,s,base,a.directory,a.manifest_sha,revision,parent,a.final_sha,deadline,source_guard,current_backbone_sha)
        return
    if a.action=="evaluate":
        if phased_eval:
            if revision not in {p["end"] for p in plan} or ledger["records"][revision-1]["sha256"]!=parent:
                raise ValueError("registered frozen objective milestone required")
        elif revision!=len(schedule):raise ValueError("evaluate only frozen complete schedule")
        for i in evaluation:
            if time.monotonic()-start>=a.soft_seconds:break
            dest=evaluation_path(a.directory,revision,i,plan)
            if dest.exists():
                old=json.loads(dest.read_bytes())
                if old["checkpoint_sha"]!=parent or old["manifest_sha"]!=a.manifest_sha or old["index"]!=i:
                    raise ValueError("existing evaluation identity")
                continue
            try:
                _,r=collect(net,ms[i],max_steps=s["max_steps"],carry=s["carry"],greedy=True,deadline=deadline)
            except TimeoutError:
                print(json.dumps(dict(stage="deadline",revision=revision,checkpoint_sha=parent,index=i)),flush=True)
                return
            r.update(index=i,split=ms[i].split,checkpoint_sha=parent,manifest_sha=a.manifest_sha,
                     control=control,learning=False,donor_assisted=False)
            if phased_eval:r.update(revision=revision,final_checkpoint_sha=a.final_sha)
            tmp=dest.with_name(dest.name+".partial")
            with tmp.open("x") as f:
                json.dump(r,f,allow_nan=False,indent=2);f.flush();os.fsync(f.fileno())
            os.link(tmp,dest);tmp.unlink()
        return
    start_revision=revision
    for _ in range(a.max_episodes):
        if revision>=len(schedule) or time.monotonic()-start>=a.soft_seconds:break
        i=schedule[revision];seed=s["seed"]+revision
        dest=a.directory/f"episode_{revision+1:06d}.pt"
        if dest.exists() or dest.with_name(dest.name+".partial").exists():
            raise ValueError("existing episode; resume with independently pinned checkpoint")
        torch.cuda.synchronize(dev);torch.cuda.reset_peak_memory_stats(dev)
        t=time.monotonic()
        phase=phase_at(plan,revision+1) if plan else None
        reset=phase_reset(plan,revision+1,s["learning"])
        if reset:opt.state.clear()
        kw=dict(max_steps=s["max_steps"],arm=phase["arm"] if phase else s["arm"],
                seed=seed,carry=s["carry"],deadline=deadline)
        if phase:kw["process_weight"]=phase["process_weight"]
        try:
            if meta:
                j=meta["assessment_schedule"][revision]
                r=meta_forward_episode(net,ms[i],ms[j],candidates=meta["candidates"],
                    assessment=meta["assessment"],max_steps=s["max_steps"],seed=seed,visit=revision,
                    sigma=s["sigma"],carry=s["carry"],deadline=deadline,
                    trace_mode=s.get("trace_mode","ordered"),collective_proposals=collective,
                    rechart=rechart,prior_assessment=current_assessment)
                if rechart:current_assessment=r["assessment_rechart"]["chosen"]
                r["assessment_index"]=j
                accepted+=int(r["selection"]["accepted"])
            elif opt is None:
                r=forward_episode(net,ms[i],**kw,visit=revision,sigma=s["sigma"],
                                  trace_mode=s.get("trace_mode","ordered"),collective_proposals=collective)
                accepted+=int(r["trial"]["accepted"])
            else:
                r=train_episode(net,opt,ms[i],**kw,truncation=s["truncation"])
                accepted+=1 # optimizer step, not necessarily nonzero update
        except TimeoutError:
            # Process exits; no partial parameter/optimizer state is published.
            # Resume by reopening the last committed boundary and same seed.
            print(json.dumps(dict(stage="deadline",revision=revision,checkpoint_sha=parent,
                replay_index=i,elapsed=time.monotonic()-start)),flush=True)
            return
        language_fields={}
        if track_language:
            language_fields=dict(initial_backbone_sha256=initial_backbone_sha,
                                 backbone_sha256=model_digest(net.backbone))
        torch.cuda.synchronize(dev)
        resource=dict(episode_seconds=time.monotonic()-t,
            peak_allocated=torch.cuda.max_memory_allocated(dev),
            peak_reserved=torch.cuda.max_memory_reserved(dev))
        revision+=1
        # Initialization calibration never represents learned-revision
        # fidelity. It remains evidence about the pinned starting carrier.
        phase_fields=dict(objective_phase=phase,optimizer_reset=reset) if plan else {}
        atomic_save(dest,dict(**phase_fields,**language_fields,schema=SCHEMA,manifest_sha=a.manifest_sha,
            parent_sha=parent,revision=revision,index=i,accepted_updates=accepted,
            control=control,learning=s["learning"],delta=delta(net),
            optimizer=None if opt is None else opt.state_dict(),episode=r,resource=resource,
            source_calibration_scope="initialization_only",current_source_fidelity_certified=False))
        parent=digest(dest);dt=time.monotonic()-start
        print(json.dumps(dict(revision=revision,total=len(schedule),checkpoint_sha=parent,
            resource=resource,checkpoint_bytes=dest.stat().st_size,elapsed=dt,
            rate=(revision-start_revision)/max(dt,1e-9),eta=(len(schedule)-revision)*dt/max(revision-start_revision,1)),allow_nan=False),flush=True)

if __name__=="__main__":main()
