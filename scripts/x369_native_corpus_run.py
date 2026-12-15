"""Native LILA corpus workflow: existing admitted token windows -> Rust.
No model arithmetic, new tokenizer, GPU device, private corpus traversal,
or train/heldout reshuffling. Original Leech-LILA: Anatolii Kornienko,
DOI 10.5281/zenodo.18784424. DASHI extension.
"""
import argparse
from collections import Counter
import hashlib
import json
import re
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.x369_corpus_admission import require,strict_json
ARCH="radix-local-v1"
SPLITS=("train","development","heldout")

def digest(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def canonical(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
def publish(path,obj):
    with path.open("xb") as f:f.write(canonical(obj))
def verified(path,expected):
    require(digest(path)==expected,"byte identity: "+path.name)
    return strict_json(path.read_bytes())

def prepare(a):
    import numpy as np
    source=a.windows.resolve(strict=True)
    p=verified(source/"provenance.json",a.provenance_sha256)
    require(p["schema"]=="x369.local-token-windows.v1" and p["objective"]=="ordinary next-token prediction",
            "existing native corpus window contract")
    require(type(p["vocab"]) is int and 2<=p["vocab"]<=65536 and 1<=a.episode_steps<=64,"episode/vocabulary scope")
    require(set(p["counts"])==set(SPLITS) and set(p["array_sha256"])==set(SPLITS),"split identities")
    require(p["known_lineage_isolation"] is True,"missing original split admission")
    out=a.output.resolve();out.mkdir(mode=0o700,parents=True,exist_ok=False)
    manifest=dict(schema="x369.native-corpus.v1",architecture=ARCH,source_provenance_sha256=a.provenance_sha256,
        manifest_sha256=p["manifest_sha256"],tokenizer_sha256=p["tokenizer_sha256"],vocab=p["vocab"],
        episode_steps=a.episode_steps,reset_policy="each contiguous micro-window resets history",
        objective="per-trit Hamming loss; exact token accuracy separate",splits={},
        original_splits_unchanged=True,unknown_near_duplicates_excluded=False)
    if "source_append" in p:
        # Preserve the original window producer's reviewed occurrence
        # ancestry. Campaign admission independently compares prepared
        # rows and the exact prior provenance; this is not authority
        # to claim unknown near-duplicate or semantic independence.
        manifest["source_append"]=p["source_append"]
    train_windows=set();train_targets=Counter()
    for split in SPLITS:
        path=source/(split+"_ids.npy")
        require(digest(path)==p["array_sha256"][split],"original array identity")
        rows=np.load(path,allow_pickle=False)
        require(rows.ndim==2 and rows.shape==(p["counts"][split],p["length"]) and rows.dtype.kind in "iu",
                "original token array shape")
        require(len(rows)>0 and int(rows.min())>=0 and int(rows.max())<p["vocab"],"nonempty original token split")
        windows=[]
        for row in rows:
            # Stride in transitions, not tokens: adjacent segments share
            # one boundary token and cover each original transition once.
            for start in range(0,len(row)-1,a.episode_steps):
                w=tuple(map(int,row[start:start+a.episode_steps+1]))
                windows.append(w)
        require(sum(len(w)-1 for w in windows)==len(rows)*(p["length"]-1),"transition coverage")
        if split=="train":
            train_windows=set(windows)
            for w in windows:train_targets.update(w[1:])
        overlap=0 if split=="train" else sum(w in train_windows for w in windows)
        target=out/(split+".tokens")
        with target.open("x",encoding="ascii") as f:
            f.write(f"X369TOKENS1 {p['vocab']} {len(windows)}\n")
            for w in windows:f.write(f"{len(w)} "+" ".join(map(str,w))+"\n")
        require(digest(path)==p["array_sha256"][split],"source changed during export")
        manifest["splits"][split]=dict(sha256=digest(target),source_array_sha256=p["array_sha256"][split],
            windows=len(windows),transitions=sum(len(w)-1 for w in windows),exact_train_micro_window_overlap=overlap)
    manifest["majority_train_token"]=min(train_targets,key=lambda t:(-train_targets[t],t))
    # Training identity uses training only. Heldout labels never select a
    # chart, coefficient, checkpoint, or stopping rule.
    manifest["training_identity"]=hashlib.sha256(canonical(dict(
        architecture=ARCH,vocab=manifest["vocab"],tokenizer_sha256=manifest["tokenizer_sha256"],
        episode_steps=a.episode_steps,train=manifest["splits"]["train"]))).hexdigest()
    publish(out/"manifest.json",manifest)
    print(json.dumps({"prepared_sha256":digest(out/"manifest.json"),"training_identity":manifest["training_identity"],
        "splits":manifest["splits"]}))

def admitted(a):
    core=a.core.resolve(strict=True);prepared=a.prepared.resolve(strict=True);gate=a.preflight.resolve(strict=True)
    p=verified(prepared/"manifest.json",a.prepared_sha256)
    require(p["schema"]=="x369.native-corpus.v1" and (p["architecture"]==ARCH or
        re.fullmatch(r"parallel-panel-v[12]-w[1-9][0-9]{0,3}",p["architecture"]) is not None),
        "native corpus manifest")
    g=verified(gate/"receipt.json",a.preflight_sha256)
    require(g.get("status") in ("PASS_NATIVE_CPU_ONLY","PASS_HOST_PREFLIGHT_ONLY") and
        g.get("gpu_executed") is False and g.get("device_created") is False,"host-only acceptance required")
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=core,text=True,timeout=5).strip()
    require(head==a.core_head,"native source head")
    for rel,h in g["owners"].items():
        f=(core/rel).resolve()
        require(f.is_relative_to(core) and digest(f)==h,"native source changed")
    b=(gate/"rust"/"release"/"x369_corpus").resolve(strict=True)
    require(digest(b)==g["corpus_binary_sha256"],"native corpus binary identity")
    return p,b,prepared,g

def invoke(a):
    p,b,prepared,g=admitted(a)
    identity=p["training_identity"];limits=[str(a.cells),str(a.work),str(a.scope)]
    parallel=p["architecture"]!=ARCH
    require(not parallel or a.command in ("train","evaluate"),
        "parallel generation requires independently supplied causal source context; no silent lexical fallback")
    if parallel:require(g.get("parallel_corpus_functional") is True,
        "parallel native functional acceptance missing")
    semantic=getattr(a,"semantic_future",False)
    horizon=getattr(a,"future_horizon",1);weight=getattr(a,"future_weight",1)
    if semantic:
        require(parallel and a.command in ("train","evaluate") and p.get("alignment_supplied") is True
            and p.get("evidence_ablation") is False and p.get("source_admission")=="archival_native_context_readback"
            and p.get("alignment_sha256") and p.get("alignment_provenance")
            and p["splits"]["train"]["authenticated_support_axes"]>0
            and type(horizon) is int and 1<=horizon<=64 and type(weight) is int and weight>0,
            "semantic future objective requires reviewed causal source alignment")
        require("credit-batch-functional" in {s["name"] for s in g["steps"] if s["status"]=="PASS"},
            "future native acceptance missing")
    panel_path=getattr(a,"target_panel",None);panel_hash=getattr(a,"target_panel_sha256",None)
    require((panel_path is None)==(panel_hash is None),"paired native SLR target panel identity")
    panel=None
    if panel_path is not None:
        require(semantic and p["architecture"].startswith("parallel-panel-v2-"),"target panel requires transported semantic future mode")
        panel=verified(panel_path,panel_hash)
        mask=panel.get("selected_mask");fit=panel.get("fit_prefix")
        mandatory=panel.get("mandatory_mask");varying=panel.get("varying_authenticated_mask")
        cap=panel.get("group_budget")
        require(panel.get("schema")=="slr.observed-future-support-panel.v1" and
            panel.get("source_sha256")==p["splits"]["train"]["sha256"] and
            panel.get("horizon")==horizon and panel.get("train_only") is True and
            panel.get("observed_consumer_sufficient") is True and
            all(type(x) is int for x in (mask,fit,mandatory,varying,cap)) and
            0<mask<8192 and 0<=mandatory<8192 and 0<varying<8192 and 0<cap<=13 and
            mask&mandatory==mandatory and mask&varying!=0 and mask.bit_count()<=cap and
            1<=fit<=min(4096,p["splits"]["train"]["windows"]),"native source-bound target panel")
        require(digest(prepared/"train.tokens")==panel["source_sha256"],"target panel original train source changed")
        # CORE independently verifies the panel on the original training
        # prefix, and refuses a later collision before credit publication.
        # No fit on development/heldout, no loss-equivalence claim.
    out=a.output.resolve();out.mkdir(mode=0o700,parents=True,exist_ok=False)
    checkpoint=None
    if a.checkpoint:
        checkpoint=a.checkpoint.resolve(strict=True)
        require(a.checkpoint_sha256 and digest(checkpoint)==a.checkpoint_sha256,"explicit checkpoint identity")
    if a.command=="train":
        path=prepared/"train.tokens"
        require(digest(path)==p["splits"]["train"]["sha256"],"train stream changed")
        cmd=[b,"parallel-semantic-future-train" if semantic else "parallel-train" if parallel else "train",path,identity,out,str(a.max_new),*limits,checkpoint or "-"]
        if semantic:cmd.extend([str(horizon),str(weight)])
        if panel:cmd.extend([str(mask),str(fit)])
    elif a.command=="evaluate":
        require(checkpoint is not None,"evaluation checkpoint required")
        path=prepared/(a.split+".tokens")
        require(digest(path)==p["splits"][a.split]["sha256"],"evaluation stream changed")
        cmd=[b,"parallel-semantic-future-eval" if semantic else "parallel-eval" if parallel else "eval",path,identity,checkpoint,str(p["majority_train_token"]),*limits]
        if semantic:cmd.extend([str(horizon),str(weight)])
        if panel:cmd.extend([str(mask),str(fit)])
    elif a.command=="audit":
        require(checkpoint is not None,"audit checkpoint required")
        for key in ("train","development"):
            require(digest(prepared/(key+".tokens"))==p["splits"][key]["sha256"],"audit stream changed")
        cmd=[b,"audit",prepared/"train.tokens",prepared/"development.tokens",identity,checkpoint,*limits]
    else:
        require(checkpoint is not None and a.prompt,"generation requires checkpoint and prompt token IDs")
        cmd=[b,"generate",identity,str(p["vocab"]),checkpoint,str(a.steps),*limits,*map(str,a.prompt)]
    registration=dict(schema="x369.native-corpus-run.v1",command=a.command,core_head=a.core_head,
        preflight_sha256=a.preflight_sha256,prepared_sha256=a.prepared_sha256,training_identity=identity,
        binary_sha256=g["corpus_binary_sha256"],checkpoint_sha256=a.checkpoint_sha256,
        budget=dict(cells=a.cells,work=a.work,scope=a.scope),gpu_executed=False,
        heldout_used_for_training=False,architecture=p['architecture'])
    if semantic:registration.update(future_objective="authenticated-support-five-trit-v1",future_horizon=horizon,
        future_weight=weight,source_alignment_sha256=p["alignment_sha256"],
        pre_target_alignment_independently_proved=p.get("pre_target_alignment_independently_proved",False))
    if panel:registration.update(target_panel_sha256=panel_hash,selected_target_mask=mask,
        target_fit_prefix=fit,target_selection_train_only=True,full_loss_equivalence_claimed=False)
    if a.command=="evaluate":registration["split"]=a.split
    if a.command=="audit":registration["split"]="development"
    if a.command=="generate":registration.update(prompt=a.prompt,steps=a.steps)
    if a.command=="train":registration["max_new"]=a.max_new
    # The existing native owner checkpoints after each complete window.
    # No automatic retry, no hidden training, and no GPU fallback.
    timeout=getattr(a,"timeout_seconds",90.0)
    require(type(timeout) in (int,float) and 0<timeout<=90,"native invocation timeout budget")
    registration["timeout_seconds"]=timeout
    publish(out/"registration.json",registration)
    status="FAILED";rc=None
    with (out/"stdout.jsonl").open("xb") as stdout,(out/"stderr.log").open("xb") as stderr:
        try:
            p0=subprocess.run(list(map(str,cmd)),stdout=stdout,stderr=stderr,timeout=timeout)
            rc=p0.returncode;status="PASS" if rc==0 else "FAILED"
        except subprocess.TimeoutExpired:status="TIMEOUT"
    p2,b2,_,_=admitted(a)
    require(p2==p and b2==b,"source changed during invocation")
    if checkpoint:require(digest(checkpoint)==a.checkpoint_sha256,"input checkpoint changed")
    if a.command in ("train","evaluate"):
        key="train" if a.command=="train" else a.split
        require(digest(prepared/(key+".tokens"))==p["splits"][key]["sha256"],"token stream changed")
    if a.command=="audit":
        for key in ("train","development"):
            require(digest(prepared/(key+".tokens"))==p["splits"][key]["sha256"],"audit stream changed")
    reports=[]
    for line in (out/"stdout.jsonl").read_bytes().splitlines():
        try:reports.append(strict_json(line))
        except (ValueError,UnicodeError):
            # A process killed during a log write cannot certify that row.
            if status=="PASS":raise
            break
    receipt=dict(registration,status=status,returncode=rc,reported_rows=len(reports),
        stdout_sha256=digest(out/"stdout.jsonl"),stderr_sha256=digest(out/"stderr.log"))
    if a.command=="train":
        completed=[]
        for row in reports:
            name=row["checkpoint"]
            require(name==f"credit_{row['windows']:08d}.x369","native checkpoint report")
            f=out/name;require(f.is_file(),"reported checkpoint missing")
            completed.append(dict(windows=row["windows"],path=name,sha256=digest(f)))
        receipt["reported_checkpoints"]=completed
        receipt["unreported_checkpoints"]=sorted(f.name for f in out.glob("credit_*.x369")
            if f.name not in {x["path"] for x in completed})
    publish(out/"receipt.json",receipt);print(json.dumps(receipt))
    if status!="PASS":raise SystemExit(2)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    q=sub.add_parser("prepare")
    for name in ("windows","output"):q.add_argument("--"+name,type=Path,required=True)
    q.add_argument("--provenance-sha256",required=True)
    q.add_argument("--episode-steps",type=int,default=2)
    for name in ("train","evaluate","generate","audit"):
        q=sub.add_parser(name)
        for k in ("core","preflight","prepared","output"):q.add_argument("--"+k,type=Path,required=True)
        for k in ("core-head","preflight-sha256","prepared-sha256"):q.add_argument("--"+k,required=True)
        q.add_argument("--checkpoint",type=Path);q.add_argument("--checkpoint-sha256")
        q.add_argument("--timeout-seconds",type=float,default=90.0)
        for k,v in (("cells",2000000),("work",100000000),("scope",16)):q.add_argument("--"+k,type=int,default=v)
        if name in ("train","evaluate"):
            q.add_argument("--semantic-future",action="store_true")
            q.add_argument("--future-horizon",type=int,default=1)
            q.add_argument("--future-weight",type=int,default=1)
            q.add_argument("--target-panel",type=Path,help="native SLR observed future-support-panel receipt")
            q.add_argument("--target-panel-sha256")
        if name=="train":q.add_argument("--max-new",type=int,default=8)
        elif name=="evaluate":q.add_argument("--split",choices=SPLITS,required=True)
        elif name=="generate":
            q.add_argument("--prompt",nargs="+",type=int,required=True);q.add_argument("--steps",type=int,default=32)
    a=p.parse_args()
    if a.command=="prepare":prepare(a)
    else:invoke(a)
if __name__=="__main__":main()
