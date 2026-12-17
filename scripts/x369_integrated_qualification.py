"""One coordinated host qualification for the combined LILA architecture.
No device creation, automatic physical submission, heldout inspection or
claim of sustained GPU training. Reuse the existing admitted runner.
"""
from __future__ import annotations
import argparse, hashlib, json, struct, subprocess, sys
from pathlib import Path
from types import SimpleNamespace
from scripts.x369_native_corpus_run import admitted, invoke, digest, require, publish, canonical

def wire(raw):
    head,sep,body=raw.partition(b"\n")
    require(sep and len(head)<=128,"history wire header")
    tag,vocab,n,length=head.decode("ascii").split()
    vocab,n,length=map(int,(vocab,n,length))
    require(tag=="X369HISTORY1" and 2<=vocab<=65536 and 2<=length<=4096 and 0<n*length<=2_000_000,
        "history wire extent")
    stride=4+2*length
    require(len(body)==n*stride,"history wire size")
    rows=[body[i:i+stride] for i in range(0,len(body),stride)]
    return vocab,length,rows

def encode(vocab,length,rows):
    require(rows and len(rows)*length<=2_000_000 and all(len(r)==4+2*length for r in rows),
        "history shard extent")
    return f"X369HISTORY1 {vocab} {len(rows)} {length}\n".encode("ascii")+b"".join(rows)

def group(row):return struct.unpack_from("<I",row)[0]

def shard(raw):
    vocab,length,rows=wire(raw)
    ids=sorted(set(map(group,rows)))
    # Choose whole-group split without renumbering role IDs. Preserve
    # original source order within each side. The counted learner is
    # order invariant, so the result must equal the original union.
    mid=len(ids)//2;old=set(ids[:mid]);new=set(ids[mid:])
    for q in (old,new):
        require(all(sum((g%5==i if i<2 else g%5>=2) for g in q)>=2 for i in range(3)),
            "insufficient disjoint roles for continuation qualification")
    return encode(vocab,length,[r for r in rows if group(r) in old]),encode(vocab,length,[r for r in rows if group(r) in new])

def qualify(a):
    p,b,prepared,g=admitted(a)
    require(p["architecture"]=="history-v1" and p["original_splits_unchanged"] is True,"admitted chronological source")
    out=a.output.resolve();out.mkdir(mode=0o700,parents=True,exist_ok=False)
    require(0<a.timeout_seconds<=90,"stage timeout")
    identity=p["training_identity"];limits=[str(a.cells),str(a.work),str(a.scope)]
    state=dict(schema="x369.integrated-host-qualification.v1",status="INCOMPLETE",
        core_head=a.core_head,preflight_sha256=a.preflight_sha256,prepared_sha256=a.prepared_sha256,
        training_identity=identity,budget=dict(cells=a.cells,work=a.work,scope=a.scope),stages=[],gpu_executed=False,heldout_read=False,
        continuation="partition of existing admitted train; not additional training data")
    # Existing publish is create-only; use an atomic local replacement
    # for this progress receipt, never an accepted native checkpoint.
    def save():
        tmp=out/"receipt.tmp";tmp.write_text(json.dumps(state,sort_keys=True,allow_nan=False)+"\n")
        tmp.replace(out/"receipt.json")
    def stage(name,fn):
        record=dict(name=name,status="RUNNING");state["stages"].append(record);save()
        try:result=fn()
        except BaseException as exc:
            record.update(status="FAILED",error=str(exc));state["status"]="FAILED";save();raise
        record["status"]="PASS";save();return result
    def native(name,args):
        dest=out/(name+".stdout.jsonl");err=out/(name+".stderr.log")
        with dest.open("xb") as f,err.open("xb") as e:
            subprocess.run([str(b),*map(str,args)],stdout=f,stderr=e,check=True,timeout=a.timeout_seconds)
        return dest
    def normal(command,dir,cp=None):
        v=SimpleNamespace(**vars(a));v.command=command;v.output=dir
        v.checkpoint=cp;v.checkpoint_sha256=digest(cp) if cp else None
        invoke(v);return json.loads((dir/"receipt.json").read_text())
    train=prepared/"train.tokens";dev=prepared/"development.tokens"
    require(digest(train)==p["splits"]["train"]["sha256"] and digest(dev)==p["splits"]["development"]["sha256"],"source identity")
    # Test the actual full-source discovery capacity first. The former
    # late refusal wasted a completed persistence and continuation run.
    # This stage still uses the exact admitted binary and source, never
    # an old preflight receipt or a development/heldout-derived plan.
    import importlib.util
    spec=importlib.util.spec_from_file_location("admitted_x369_packet",a.core/"gpu_dashi_x369_packet.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    def discovery_capacity():
        discovery=out/"discovery-plan.bin"
        native("discovery-plan",["history-discovery-plan",train,discovery,*limits])
        packet=mod.decode_history_discovery(discovery.read_bytes());_,extent=mod.history_discovery_shards(packet)
        state["discovery_plan"]=dict(filename=discovery.name,sha256=digest(discovery),packet_schema=packet["schema"],
            candidates=extent["candidate_count"],weighted_rows=extent["weighted_rows"],
            discovery_pages=extent["discovery_pages"],discovery_shards=extent["discovery_shards"],
            score_rows=extent["score_rows"],
            decision_rows=extent["decision_rows"],physical_qualification="OPEN")
    stage("resident-discovery-capacity",discovery_capacity)
    persist=stage("persist-combined",lambda:normal("history-weld-persist",out/"persist"))
    model=out/"persist"/persist["weld_model"]["path"]
    credit=out/"persist"/persist["weld_credit"]["path"]
    report=out/"persist"/"stdout.jsonl"
    with credit.open("rb") as f:header=f.readline(161)
    tag,pin,vocab,keys,mass=header.decode("ascii").split()
    keys,mass=int(keys),int(mass)
    require(tag=="X369ECREDIT1" and pin==identity and int(vocab)==p["vocab"] and
        0<keys<=mass==p["splits"]["train"]["transitions"],"counted acquisition mass")
    state["weighted_acquisition"]=dict(distinct_observations=keys,logical_observations=mass)
    def reopen():
        r=normal("history-weld-reopen",out/"reopen",model)
        require(r["stdout_sha256"]==persist["stdout_sha256"],"bit-identical combined reopen")
    stage("reopen-combined",reopen)
    def continuation():
        first,delta=shard(train.read_bytes())
        old=out/"prefix.tokens";new=out/"delta.tokens"
        old.write_bytes(first);new.write_bytes(delta)
        prior_id=hashlib.sha256(canonical(dict(parent=identity,prefix=digest(old)))).hexdigest()
        prefix=out/"prefix.x369";joined=out/"continued.x369"
        native("prefix",["history-weld-persist",old,dev,prior_id,prefix,*limits])
        result=native("continued",["history-credit-extend",prefix.with_suffix(".credit"),new,dev,prior_id,identity,joined,*limits,"disjoint-assets"])
        require(digest(joined)==digest(model) and digest(joined.with_suffix(".credit"))==digest(credit)
            and digest(result)==digest(report),"one-shot versus counted continuation parity")
        state["continuation_checkpoint_sha256"]=digest(joined)
        local=out/"local-continued.x369"
        result=native("local-continued",["history-credit-extend-local",prefix.with_suffix(".credit"),prefix,
            new,dev,prior_id,identity,local,*limits,"admitted-prior-disjoint-assets"])
        require(digest(local)==digest(model) and digest(local.with_suffix(".credit"))==digest(credit)
            and digest(result)==digest(report),"local versus one-shot counted continuation parity")
        local_audit=json.loads((out/"local-continued.stderr.log").read_text())
        require(local_audit["schema"]=="x369.local-fibre-reuse.v1" and
            local_audit["affected_fibres"]>0 and local_audit["unchanged_fibres"]>=0,"local reuse audit")
        state["local_continuation"]=dict(checkpoint_sha256=digest(local),**local_audit)
    stage("counted-continuation",continuation)
    def packet():
        _,length,rows=wire(dev.read_bytes())
        prompt=list(struct.unpack_from("<"+"H"*min(4,length-1),rows[0],4))
        plan=out/"device-plan"
        native("device-plan",["history-weld-device-plan",identity,model,plan,128,*limits,*prompt])
        # Use the same content-bound packet validator as the capacity stage.
        packet=json.loads((plan/"packet.json").read_text());oracle=json.loads((plan/"oracle.json").read_text())
        mod.validate_weld_generation_packet(packet)
        require(len(oracle["outputs"])==1 and len(oracle["outputs"][0])==128 and len(oracle["histories"][0])==12,
            "original native port oracle coverage")
        state["device_plan"]=dict(packet_sha256=digest(plan/"packet.json"),oracle_sha256=digest(plan/"oracle.json"),
            prompt=prompt,steps=128,physical_qualification="OPEN")
    stage("resident-device-plan",packet)
    def final():
        p2,b2,_,_=admitted(a)
        require(p2==p and b2==b and digest(train)==p["splits"]["train"]["sha256"] and
            digest(dev)==p["splits"]["development"]["sha256"] and
            digest(out/"discovery-plan.bin")==state["discovery_plan"]["sha256"],"admitted input or discovery plan changed")
        require(digest(model)==persist["weld_model"]["sha256"] and digest(credit)==persist["weld_credit"]["sha256"],
            "published model/credit changed")
    stage("identity",final)
    state.update(status="PASS_HOST_INTEGRATED_ONLY",model_sha256=digest(model),credit_sha256=digest(credit),
        development_report_sha256=digest(report),resident_gpu_qualified=False,physical_training_qualified=False)
    save();print(json.dumps(state,sort_keys=True))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("core","preflight","prepared","output"):p.add_argument("--"+k,type=Path,required=True)
    for k in ("core-head","preflight-sha256","prepared-sha256"):p.add_argument("--"+k,required=True)
    p.add_argument("--tokenizer",type=Path)
    p.add_argument("--timeout-seconds",type=float,default=90)
    for k,v in (("cells",4_000_000),("work",800_000_000),("scope",16)):p.add_argument("--"+k,type=int,default=v)
    qualify(p.parse_args())
if __name__=="__main__":main()
