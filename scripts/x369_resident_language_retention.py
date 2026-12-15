"""Retrospective language retention on the actual resident backbone.

Use the original active P0 dev token windows and next-token shard evaluator.
No body bias, donor, training or source authority. Initialization is the
same warm resident construction, not a substituted external checkpoint.
"""
import json,math,time
from pathlib import Path

def contract(s,original):
    p=s["language_retention"]
    if (type(p) is not dict or set(p)!={"p0_spec","shard_rows"} or
            type(p["shard_rows"]) is not int or not 1<=p["shard_rows"]<=128):
        raise ValueError("language retention scope")
    if (original["schema"]!="x369.p0-active.v1" or
            original["tokenizer"]["sha256"]!=s["lila"]["tokenizer"]["sha256"] or
            original["mode"]!=s["lila"]["mode"] or original["use_resonator"] is not False or
            original["train_ids"]["sha256"]==original["dev_ids"]["sha256"] or
            type(original["batch"]) is not int or original["batch"]<1 or
            p["shard_rows"]%original["batch"]):
        raise ValueError("same original token and execution contract")
    return dict(p0_spec_sha=p["p0_spec"]["sha256"],ids_sha256=original["dev_ids"]["sha256"],
        tokenizer_sha256=original["tokenizer"]["sha256"],mode=original["mode"],
        batch=original["batch"],shard_rows=p["shard_rows"])


def identity_for(common,manifest_sha,revision,checkpoint_sha,final_sha):
    return dict(**common,schema="x369.resident-language-retention.v1",manifest_sha=manifest_sha,
        revision=revision,checkpoint_sha=checkpoint_sha,final_checkpoint_sha=final_sha,
        consumer="original_unconditioned_backbone",training=False)


def read_prefix(directory,identity,nrows,width):
    """Reopen exact contiguous shard coverage. No partial promotion."""
    pos=0;receipts=[]
    for p in sorted(directory.glob("rows_*.json")):
        if p.name!=f"rows_{pos:06d}.json" or pos>=nrows:raise ValueError("language shard gap or excess")
        q=json.loads(p.read_bytes());end=min(pos+identity["shard_rows"],nrows)
        if (q["identity"]!=identity or q["start"]!=pos or q["end"]!=end or
                type(q["target_tokens"]) is not int or q["target_tokens"]!=(end-pos)*(width-1) or
                type(q["top1_correct"]) is not int or not 0<=q["top1_correct"]<=q["target_tokens"] or
                not math.isfinite(q["loss_sum"]) or q["loss_sum"]<0 or
                not math.isfinite(q["seconds"]) or q["seconds"]<0):
            raise ValueError("language shard identity/count")
        receipts.append(q);pos=end
    return pos,receipts


def run(net,s,base,root,manifest_sha,revision,checkpoint_sha,final_sha,deadline,source_guard,expected_backbone_sha):
    import numpy as np,torch
    from scripts.x369_plato_local import pinned
    from scripts.x369_p0_active import mode_contract
    from scripts.x369_source_acceptance import model_digest
    from scripts.lila_dense_training_parity import validate_tokens
    from scripts.x369_p0_pinned_eval import evaluate_slice,merge
    from scripts.run_x369_ordered_campaign import exclusive_json
    from models.x369_embodied_lila import deadline_guard
    spec=pinned(base,s["language_retention"]["p0_spec"])
    original=json.loads(spec.read_bytes());common=contract(s,original)
    ids=pinned(spec.parent,original["dev_ids"])
    pinned(spec.parent,original["tokenizer"])
    rows=np.load(ids,mmap_mode="r",allow_pickle=False)
    validate_tokens(rows,net.backbone,1)
    model=net.backbone.eval()
    kw=mode_contract(model,common["mode"])["forward_kwargs"]
    if kw!=net.kw:raise ValueError("same backbone execution kwargs")
    common["backbone_sha256"]=model_digest(model)
    if common["backbone_sha256"]!=expected_backbone_sha:raise ValueError("reopened backbone digest")
    common["execution_kwargs"]=kw
    ident=identity_for(common,manifest_sha,revision,checkpoint_sha,final_sha)
    directory=root/f"language_r{revision:06d}"
    directory.mkdir(exist_ok=True)
    mp=directory/"manifest.json"
    if mp.exists():
        if json.loads(mp.read_bytes())!=ident:raise ValueError("changed language registration")
    else:
        if any(directory.iterdir()):raise ValueError("unregistered language output")
        exclusive_json(mp,ident)
    if list(directory.glob("*.partial")):raise ValueError("partial language publication; inspect before resume")
    pos,receipts=read_prefix(directory,ident,len(rows),rows.shape[1])
    if (directory/"development.json").exists() and pos!=len(rows):raise ValueError("premature language summary")
    device=next(model.parameters()).device
    while pos<len(rows):
        if time.monotonic()>=deadline:return
        end=min(pos+ident["shard_rows"],len(rows))
        torch.cuda.synchronize(device);tic=time.monotonic()
        try:
            counts=evaluate_slice(model,rows,pos,end,ident["batch"],kw,device,
                                  guard=lambda:deadline_guard(deadline))
        except TimeoutError:return
        torch.cuda.synchronize(device)
        source_guard()
        pinned(base,s["language_retention"]["p0_spec"]);pinned(spec.parent,original["dev_ids"])
        pinned(spec.parent,original["tokenizer"])
        q=dict(identity=ident,start=pos,end=end,**counts,seconds=time.monotonic()-tic)
        exclusive_json(directory/f"rows_{pos:06d}.json",q)
        receipts.append(q);pos=end
    source_guard()
    if model_digest(model)!=common["backbone_sha256"]:raise ValueError("evaluation mutated backbone")
    result=merge(receipts,ident,len(rows),rows.shape[1])
    result.update(seconds=sum(q["seconds"] for q in receipts),
                  original_dev_windows=True,body_bias_used=False)
    out=directory/"development.json"
    if out.exists():
        if json.loads(out.read_bytes())!=result:raise ValueError("changed language summary")
    else:exclusive_json(out,result)


def audit_language(s,base,root,manifest_sha,ledger):
    """Independent CPU byte/coverage audit, not native inference replay."""
    import numpy as np
    from scripts.x369_plato_local import pinned
    from scripts.x369_p0_pinned_eval import merge
    if not ledger["complete"] or not ledger["clean"]:raise ValueError("complete clean chain")
    spec=pinned(base,s["language_retention"]["p0_spec"])
    original=json.loads(spec.read_bytes());common=contract(s,original)
    pinned(spec.parent,original["tokenizer"])
    rows=np.load(pinned(spec.parent,original["dev_ids"]),mmap_mode="r",allow_pickle=False)
    if rows.ndim!=2 or len(rows)<1 or rows.shape[1]<2 or not np.issubdtype(rows.dtype,np.integer):
        raise ValueError("original dev window shape")
    milestones=[0]+([p["phase"]["end"] for p in ledger["objective_phases"]]
                     if ledger["objective_phases"] else [len(ledger["records"])])
    results=[];initial=None
    for rev in milestones:
        directory=root/f"language_r{rev:06d}"
        if not directory.exists():
            results.append(dict(revision=rev,complete=False,rows=0));continue
        if list(directory.glob("*.partial")):raise ValueError("partial language publication")
        cp=ledger["records"][rev-1] if rev else None
        model_sha=cp["backbone_sha256"] if cp else ledger["initial_backbone_sha256"]
        ident=identity_for(dict(common,backbone_sha256=model_sha,
            execution_kwargs=dict(student_only=common["mode"]=="student",use_resonator=False)),
            manifest_sha,rev,cp["sha256"] if cp else None,ledger["latest_sha"])
        if json.loads((directory/"manifest.json").read_bytes())!=ident:raise ValueError("language milestone identity")
        pos,receipts=read_prefix(directory,ident,len(rows),rows.shape[1])
        out=directory/"development.json"
        if not out.exists():
            results.append(dict(revision=rev,complete=False,rows=pos));continue
        expected=merge(receipts,ident,len(rows),rows.shape[1])
        expected.update(seconds=sum(q["seconds"] for q in receipts),original_dev_windows=True,body_bias_used=False)
        if json.loads(out.read_bytes())!=expected:raise ValueError("language summary readback")
        if rev==0:initial=expected
        results.append(dict(revision=rev,complete=True,rows=pos,ce_nats=expected["ce_nats"],
            top1_correct=expected["top1_correct"],target_tokens=expected["target_tokens"],
            seconds=expected["seconds"],
            ce_change_from_initial=None if initial is None else expected["ce_nats"]-initial["ce_nats"],
            accuracy_change_from_initial=None if initial is None else
                (expected["top1_correct"]-initial["top1_correct"])/expected["target_tokens"]))
    return dict(milestones=results,complete=all(q["complete"] for q in results),
                recorded_shard_seconds=sum(q.get("seconds",0.) for q in results),
                actual_model_replay_performed=False)
