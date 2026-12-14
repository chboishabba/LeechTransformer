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
import struct

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.x369_corpus_admission import require,strict_json
ARCH="radix-local-v1"
SPLITS=("train","development","heldout")
HISTORY_COMMANDS=("history-quality","history-fusion-quality","history-persist-quality","history-reopen-quality","history-event-quality","history-event-confirmed-quality","history-weld-quality","history-weld-persist","history-weld-reopen")
REOPEN_COMMANDS=("history-reopen-quality","history-weld-reopen")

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

def history_prepare(a):
    """Reopen original chronological arrays, never shuffled micro-windows."""
    import numpy as np
    source=a.windows.resolve(strict=True)
    p=verified(source/"provenance.json",a.provenance_sha256)
    require(p["schema"]=="x369.local-token-windows.v1" and
        p["objective"]=="ordinary next-token prediction" and p["known_lineage_isolation"] is True,
        "original admitted window provenance")
    vocab=p["vocab"];length=p["length"]
    require(type(vocab) is int and 2<=vocab<=65536 and type(length) is int and 2<=length<=4096,
        "chronological source shape")
    require(all(set(p[k])==set(SPLITS) for k in ("counts","index","array_sha256")),"split index identity")
    groups={};seen={}
    # Validate the actual asset/position identities before any publication.
    # Group selection stays within train assets, not individual transitions.
    for split in SPLITS:
        n=p["counts"][split];index=p["index"][split]
        require(type(n) is int and n>0 and n*length<=2_000_000 and len(index)==n,"history extent")
        for row in index:
            asset=row["asset"];start=row["token_start"]
            require(type(asset) is str and asset and type(start) is int and start>=0,"source asset/position")
            require(asset not in groups or groups[asset]==split,"asset crossing original split")
            groups[asset]=split
            seen.setdefault(asset,[]).append(start)
    for starts in seen.values():
        starts.sort()
        require(all(y-x>=length for x,y in zip(starts,starts[1:])),"overlapping original row addresses")
    # Training group numbering independent of development/heldout assets.
    ids={split:{asset:i for i,asset in enumerate(sorted(k for k,v in groups.items() if v==split))}
         for split in SPLITS}
    out=a.output.resolve();out.mkdir(mode=0o700,parents=True,exist_ok=False)
    manifest=dict(schema="x369.native-corpus.v1",architecture="history-v1",
        source_provenance_sha256=a.provenance_sha256,manifest_sha256=p["manifest_sha256"],
        tokenizer_sha256=p["tokenizer_sha256"],vocab=vocab,original_row_length=length,
        retained_history=8,reset_policy="original chronological row boundary only",
        internal_validation="train-only asset group index mod 4 equals zero",
        objective="whole-token exact prediction",original_splits_unchanged=True,
        unknown_near_duplicates_excluded=False,splits={})
    for split in SPLITS:
        f=source/(split+"_ids.npy");n=p["counts"][split]
        require(digest(f)==p["array_sha256"][split],"original array identity")
        rows=np.load(f,allow_pickle=False,mmap_mode="r")
        require(rows.shape==(n,length) and rows.dtype.kind in "iu" and int(rows.min())>=0
            and int(rows.max())<vocab,"original address array")
        target=out/(split+".tokens")
        with target.open("xb") as g:
            g.write(f"X369HISTORY1 {vocab} {n} {length}\n".encode("ascii"))
            for row,loc in zip(rows,p["index"][split]):
                g.write(struct.pack("<I",ids[split][loc["asset"]]))
                g.write(row.astype("<u2",copy=False).tobytes())
        require(digest(f)==p["array_sha256"][split],"source changed during export")
        manifest["splits"][split]=dict(sha256=digest(target),source_array_sha256=p["array_sha256"][split],
            windows=n,transitions=n*(length-1),asset_groups=len(ids[split]))
    require(digest(source/"provenance.json")==a.provenance_sha256,"source provenance changed")
    manifest["training_identity"]=hashlib.sha256(canonical(dict(
        architecture=manifest["architecture"],vocab=vocab,tokenizer_sha256=p["tokenizer_sha256"],
        original_row_length=length,train=manifest["splits"]["train"]))).hexdigest()
    publish(out/"manifest.json",manifest)
    print(json.dumps(dict(prepared_sha256=digest(out/"manifest.json"),training_identity=manifest["training_identity"],
        splits=manifest["splits"])))

def admitted(a):
    core=a.core.resolve(strict=True);prepared=a.prepared.resolve(strict=True);gate=a.preflight.resolve(strict=True)
    p=verified(prepared/"manifest.json",a.prepared_sha256)
    require(p["schema"]=="x369.native-corpus.v1" and (p["architecture"] in (ARCH,"history-v1") or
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

def decode_quality_reports(reports,tokenizer,vocab):
    """Decode only bounded registered sample IDs with the original tokenizer."""
    def decode(ids):
        require(type(ids) is list and len(ids)<=32 and
            all(type(x) is int and 0<=x<vocab for x in ids),"quality sample address")
        return tokenizer.decode(ids)
    result=[]
    for report in reports:
        schema=report.get("schema")
        if schema not in ("x369.context-quality.v1","x369.joint-quality.v1","x369.projected-quality.v1","x369.history-quality.v1","x369.history-fusion-quality.v1","x369.history-recurrent-quality.v1","x369.history-event-quality.v1","x369.history-event-confirmed-quality.v1","x369.history-weld-quality.v1"):continue
        for row in report["samples"]:
            ids=row["prompt_ids"] if schema in ("x369.history-quality.v1","x369.history-fusion-quality.v1","x369.history-recurrent-quality.v1","x369.history-event-quality.v1","x369.history-event-confirmed-quality.v1","x369.history-weld-quality.v1") else [row["prompt"]]
            item=dict(schema=schema,prompt_ids=ids,prompt=decode(ids))
            if len(ids)==1:item["prompt_id"]=ids[0]
            for key in ("native","candidate","tokens"):
                if key in row:item[key+"_text"]=decode(row[key])
            result.append(item)
    return result

def invoke(a):
    p,b,prepared,g=admitted(a)
    identity=p["training_identity"];limits=[str(a.cells),str(a.work),str(a.scope)]
    history=p["architecture"]=="history-v1"
    require(history==(a.command in HISTORY_COMMANDS),"history source and command must match")
    parallel=p["architecture"].startswith("parallel-panel-")
    require(not parallel or a.command in ("train","evaluate","quality"),
        "parallel generation requires independently supplied causal source context; no silent lexical fallback")
    if parallel:require(g.get("parallel_corpus_functional") is True,
        "parallel native functional acceptance missing")
    tokenizer=None
    if getattr(a,"tokenizer",None) is not None:
        require(a.command in ("quality",*HISTORY_COMMANDS),"tokenizer decoding is quality-only")
        raw=a.tokenizer.read_bytes()
        require(hashlib.sha256(raw).hexdigest()==p["tokenizer_sha256"],"original tokenizer identity")
        import sentencepiece as spm
        tokenizer=spm.SentencePieceProcessor(model_proto=raw)
        require(tokenizer.get_piece_size()==p["vocab"],"original tokenizer vocabulary")
    out=a.output.resolve();out.mkdir(mode=0o700,parents=True,exist_ok=False)
    checkpoint=None
    if a.checkpoint:
        checkpoint=a.checkpoint.resolve(strict=True)
        require(a.checkpoint_sha256 and digest(checkpoint)==a.checkpoint_sha256,"explicit checkpoint identity")
    if a.command in HISTORY_COMMANDS:
        keys=("development",) if a.command in REOPEN_COMMANDS else ("train","development")
        for key in keys:
            require(digest(prepared/(key+".tokens"))==p["splits"][key]["sha256"],"history source changed")
        if a.command in REOPEN_COMMANDS:
            require(checkpoint is not None,"explicit history inference checkpoint required")
            cmd=[b,a.command,"-",prepared/"development.tokens",identity,checkpoint,*limits]
        else:
            require(checkpoint is None and a.checkpoint_sha256 is None,"history assay does not migrate an old checkpoint")
            if a.command in ("history-persist-quality","history-weld-persist"):
                model_name="weld-model.x369" if a.command=="history-weld-persist" else "history-model.x369"
                cmd=[b,a.command,prepared/"train.tokens",prepared/"development.tokens",identity,out/model_name,*limits]
            else:
                cmd=[b,a.command,prepared/"train.tokens",prepared/"development.tokens",*limits]
    elif a.command=="train":
        path=prepared/"train.tokens"
        require(digest(path)==p["splits"]["train"]["sha256"],"train stream changed")
        cmd=[b,"parallel-train" if parallel else "train",path,identity,out,str(a.max_new),*limits,checkpoint or "-"]
    elif a.command=="evaluate":
        require(checkpoint is not None,"evaluation checkpoint required")
        path=prepared/(a.split+".tokens")
        require(digest(path)==p["splits"][a.split]["sha256"],"evaluation stream changed")
        cmd=[b,"parallel-eval" if parallel else "eval",path,identity,checkpoint,str(p["majority_train_token"]),*limits]
    elif a.command=="quality":
        require(checkpoint is not None and parallel and p["architecture"].startswith("parallel-panel-v2-")
            and p.get("evidence_ablation") is True,"quality requires actual all-missing V2 checkpoint")
        for key in ("train","development"):
            require(digest(prepared/(key+".tokens"))==p["splits"][key]["sha256"],"quality stream changed")
        cmd=[b,"parallel-quality",prepared/"train.tokens",prepared/"development.tokens",identity,checkpoint,*limits]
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
    if a.command=="evaluate":registration["split"]=a.split
    if a.command in ("audit","quality",*HISTORY_COMMANDS):registration["split"]="development"
    if tokenizer is not None:registration["decoded_tokenizer_sha256"]=p["tokenizer_sha256"]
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
    if a.command in ("audit","quality",*HISTORY_COMMANDS):
        for key in (("development",) if a.command in REOPEN_COMMANDS else ("train","development")):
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
    if status=="PASS" and tokenizer is not None:
        require(digest(a.tokenizer)==p["tokenizer_sha256"],"tokenizer changed during evaluation")
        decoded=decode_quality_reports(reports,tokenizer,p["vocab"])
        publish(out/"decoded-samples.json",decoded)
        receipt["decoded_samples_sha256"]=digest(out/"decoded-samples.json")
    if a.command in ("history-event-quality","history-event-confirmed-quality","history-weld-quality","history-weld-persist","history-weld-reopen") and status=="PASS":
        schema="x369.history-weld-quality.v1" if a.command in ("history-weld-persist","history-weld-reopen") else "x369."+a.command+".v1"
        require(len(reports)==1 and reports[0]["schema"]==schema,"event report schema")
        q=reports[0]
        require(q["tokens"]==p["splits"]["development"]["transitions"]==q["packed_ft_parity_tokens"] and
            q["exact"]+q["geometry_loss"]==q["geometry_exact"]+q["geometry_gain"] and
            q["exact"]+q["suffix_loss"]==q["long_suffix_exact"]+q["suffix_gain"] and
            q["physical_repeated_state_prompts_128"]<=q["repeated_state_prompts_128"]<=q["prompt_count"] and
            q["repeated_state_prompts_32"]<=q["repeated_state_prompts_128"] and
            len(q["active_event_banks"])==3 and all(type(v) is bool for v in q["active_event_banks"]),
            "event signed parity and recurrent cycle accounting")
        if a.command in ("history-event-confirmed-quality","history-weld-quality","history-weld-persist","history-weld-reopen"):
            require(len(q["confirmation_asset_counts"])==3 and min(q["confirmation_asset_counts"])>=2 and
                q["confirmed_leaves"]<=q["proposed_leaves"] and q["selected_fibres"]<=q["discovered_fibres"] and
                q["confirmation_gain"]>=q["confirmation_loss"],"disjoint event confirmation accounting")
            receipt["event_confirmation"]=dict(asset_counts=q["confirmation_asset_counts"],
                proposed_leaves=q["proposed_leaves"],confirmed_leaves=q["confirmed_leaves"],
                gain=q["confirmation_gain"],loss=q["confirmation_loss"])
        if a.command in ("history-weld-quality","history-weld-persist","history-weld-reopen"):
            require(q["exact"]+q["weld_vs_event_loss"]==q["confirmed_event_exact"]+q["weld_vs_event_gain"] and
                q["exact"]+q["weld_vs_fusion_loss"]==q["fusion_exact"]+q["weld_vs_fusion_gain"] and
                q["base_weld_exact"]+q["base_weld_vs_event_loss"]==q["confirmed_event_exact"]+q["base_weld_vs_event_gain"] and
                q["base_weld_vs_event_gain"]+q["base_weld_vs_event_loss"]<=q["fusion_on_event_idle"] and
                q["exact"]+q["recursive_loss"]==q["base_weld_exact"]+q["recursive_gain"] and
                q["recursive_confirmed_leaves"]<=q["recursive_proposed_leaves"] and
                q["recursive_confirmation_gain"]>=q["recursive_confirmation_loss"] and
                q["intervention_conflicts"]<=q["intervention_overlap"]<=q["tokens"],
                "weld disjoint intervention accounting")
            receipt["history_weld"]=dict(confirmed_event_exact=q["confirmed_event_exact"],fusion_exact=q["fusion_exact"],
                exact=q["exact"],intervention_overlap=q["intervention_overlap"],intervention_conflicts=q["intervention_conflicts"],
                fusion_on_event_idle=q["fusion_on_event_idle"])
        if a.command in ("history-weld-persist","history-weld-reopen"):
            model=out/"weld-model.x369" if a.command=="history-weld-persist" else checkpoint
            require(model.is_file(),"combined inference checkpoint missing")
            receipt["weld_model"]=dict(path=model.name,sha256=digest(model),bytes=model.stat().st_size,
                kind="combined-inference-and-fit-cache-v3",training_identity=identity)
            if a.command=="history-weld-persist":
                evidence=model.with_suffix(".evidence");credit=model.with_suffix(".credit")
                require(evidence.is_file() and credit.is_file() and digest(evidence)==p["splits"]["train"]["sha256"],
                    "combined acquisition evidence identity")
                receipt["weld_credit"]=dict(path=credit.name,sha256=digest(credit),bytes=credit.stat().st_size,
                    evidence_sha256=digest(evidence),kind="exact-causal-counts-v1")
        receipt["event_memory"]=dict(selected_fibres=q["selected_fibres"],active_event_banks=q["active_event_banks"],
            consumer_event_digits=q["consumer_event_digits"],packed_ft_parity_tokens=q["packed_ft_parity_tokens"],
            repeated_state_prompts_128=q["repeated_state_prompts_128"],geometry_exact=q["geometry_exact"],
            long_suffix_exact=q["long_suffix_exact"],exact=q["exact"])
    if a.command in ("history-persist-quality","history-reopen-quality") and status=="PASS":
        require(len(reports)==2 and reports[0]["schema"]=="x369.history-quality.v1" and
            reports[1]["schema"]=="x369.history-recurrent-quality.v1" and
            reports[0]["tokens"]==reports[1]["tokens"]==reports[1]["packed_ft_parity_tokens"] and
            reports[0]["exact"]==reports[1]["exact"],"persistent native F/T report parity")
        live=reports[1]
        ages=live["last_live_lag_by_digit"]
        require(type(ages) is list and ages and all(type(v) is int and 1<=v<8 for v in ages) and
            max(ages)==live["last_live_presence_lag"] and
            live["retained_history_sites"]==sum(v+1 for v in ages)+max(ages)+1 and
            live["full_history_sites"]==8*(len(ages)+1) and
            live["retained_history_sites"]<=live["full_history_sites"]<=live["carrier_width"]==384 and
            live["projected_state_parity_tokens"]==live["tokens"],"consumer-relative recurrent T parity")
        receipt["retained_transition"]=dict(retained_history_sites=live["retained_history_sites"],
            full_history_sites=live["full_history_sites"],last_live_lag_by_digit=ages,
            projected_state_parity_tokens=live["projected_state_parity_tokens"])
        model=out/"history-model.x369" if a.command=="history-persist-quality" else checkpoint
        require(model.is_file(),"history inference checkpoint missing")
        receipt["history_model"]=dict(path=model.name,sha256=digest(model),bytes=model.stat().st_size,
            kind="frozen-inference-only",training_identity=identity)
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
    q=sub.add_parser("history-prepare")
    for name in ("windows","output"):q.add_argument("--"+name,type=Path,required=True)
    q.add_argument("--provenance-sha256",required=True)
    for name in ("train","evaluate","generate","audit","quality",*HISTORY_COMMANDS):
        q=sub.add_parser(name)
        for k in ("core","preflight","prepared","output"):q.add_argument("--"+k,type=Path,required=True)
        for k in ("core-head","preflight-sha256","prepared-sha256"):q.add_argument("--"+k,required=True)
        q.add_argument("--checkpoint",type=Path);q.add_argument("--checkpoint-sha256")
        q.add_argument("--timeout-seconds",type=float,default=90.0)
        defaults=(("cells",4000000),("work",800000000 if name in ("history-weld-quality","history-weld-persist","history-weld-reopen") else 300000000),("scope",16)) if name in HISTORY_COMMANDS else (("cells",2000000),("work",100000000),("scope",16))
        for k,v in defaults:q.add_argument("--"+k,type=int,default=v)
        if name=="train":q.add_argument("--max-new",type=int,default=8)
        elif name=="evaluate":q.add_argument("--split",choices=SPLITS,required=True)
        elif name in ("quality",*HISTORY_COMMANDS):q.add_argument("--tokenizer",type=Path,help="optional original SentencePiece model for local sample decoding")
        elif name=="generate":
            q.add_argument("--prompt",nargs="+",type=int,required=True);q.add_argument("--steps",type=int,default=32)
    a=p.parse_args()
    if a.command=="prepare":prepare(a)
    elif a.command=="history-prepare":history_prepare(a)
    else:invoke(a)
if __name__=="__main__":main()
