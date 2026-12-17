"""Bounded genuine-source extension of admitted chronological LILA credit.

Reuse reviewed corpus union, original tokenizer and stable asset groups.
No new source acquisition, unreviewed traversal, synthetic corpus, device
creation, or heldout model evaluation. The current cap is explicit.
"""
from __future__ import annotations
import argparse, hashlib, json, struct, subprocess
from pathlib import Path
import numpy as np
from scripts.x369_corpus_union import combine
from scripts.x369_corpus_admission import strict_json, require
from scripts.x369_native_corpus_run import admitted, canonical, digest, publish, verified, SPLITS
from scripts.x369_integrated_qualification import wire, encode, group

# Logical chronological archive policy; each new native delta remains
# bounded by the original 2M-address wire/packet limit.
MAX_ARCHIVE_MASS=64_000_000

def archive_rows(path,pin,vocab,length,windows,*,validate_tokens=True):
    require(type(windows) is int and windows>0 and 2<=vocab<=65536 and 2<=length<=4096 and
            windows*(length-1)<=MAX_ARCHIVE_MASS,"chronological archive extent")
    header=f"X369HISTORY1 {vocab} {windows} {length}\n".encode("ascii")
    stride=4+2*length;h=hashlib.sha256()
    with Path(path).open("rb") as f:
        require(f.read(len(header))==header,"canonical chronological archive header")
        h.update(header)
        for _ in range(windows):
            row=f.read(stride)
            require(len(row)==stride and (not validate_tokens or all(x<vocab for (x,) in struct.iter_unpack("<H",row[4:]))),
                    "chronological archive row")
            h.update(row);yield row
        require(not f.read(1) and h.hexdigest()==pin,"chronological archive extent/digest")

INDEX_SCHEMA="x369.normalized-window-index.v1"
INDEX_NAME="normalized-window-index.bin"
INDEX_HEADER=b"X369WINDOWINDEX1\n"

def index_rows(path,meta):
    require(meta["schema"]==INDEX_SCHEMA and type(meta["entries"]) is int and
        0<meta["entries"]<=3*MAX_ARCHIVE_MASS,"normalized index extent")
    h=hashlib.sha256();previous=None
    with Path(path).open("rb") as f:
        require(f.read(len(INDEX_HEADER))==INDEX_HEADER,"normalized index header")
        h.update(INDEX_HEADER)
        for _ in range(meta["entries"]):
            row=f.read(32)
            require(len(row)==32 and (previous is None or previous<row),"canonical normalized index order")
            h.update(row);previous=row;yield row
        require(not f.read(1) and h.hexdigest()==meta["sha256"],"exact normalized index digest")

def index_merge(old,new,output=None):
    # Both carriers are canonical sorted unique digests. Equality is a
    # source collision, not a second observation eligible for learning.
    import heapq
    h=hashlib.sha256(INDEX_HEADER);n=0;previous=None
    if output is not None:output.write(INDEX_HEADER)
    for key in heapq.merge(old,new):
        require(len(key)==32 and (previous is None or previous<key),"new normalized window collision")
        h.update(key);n+=1;previous=key
        if output is not None:output.write(key)
    require(0<n<=3*MAX_ARCHIVE_MASS,"normalized index extent")
    return dict(schema=INDEX_SCHEMA,entries=n,sha256=h.hexdigest())

def archive_union(base,manifest,added,output=None,*,index_output=None,reuse_index=False):
    """Exact old+delta stream; reuse only receipt-attested old collision index.

    Canonical source hashing is still linear in retained bytes. Reuse
    removes repeated per-window hashing, SQLite rebuild and token-level
    validation of already admitted unchanged source. No source is replayed
    as training. A fresh candidate index never authorizes its own reuse.
    """
    import sqlite3,tempfile
    v=manifest["vocab"];l=manifest["original_row_length"]
    n=manifest["splits"]["train"]["windows"]
    require(added and len(added)*l<=2_000_000 and (n+len(added))*(l-1)<=MAX_ARCHIVE_MASS,
            "bounded delta and logical archive mass")
    header=f"X369HISTORY1 {v} {n+len(added)} {l}\n".encode("ascii")
    h=hashlib.sha256(header)
    if output is not None:output.write(header)
    old_groups=set();new_groups=set();new_keys=[]
    for row in added:
        require(len(row)==4+2*l and all(x<v for (x,) in struct.iter_unpack("<H",row[4:])),
                "original delta row")
        new_groups.add(group(row));new_keys.append(hashlib.sha256(row[4:]).digest())
    new_keys.sort()
    require(all(a<b for a,b in zip(new_keys,new_keys[1:])),"new normalized window collision")
    def train_row(row):
        old_groups.add(group(row));h.update(row)
        if output is not None:output.write(row)
    def finish_source():
        require(old_groups==set(range(len(old_groups))) and
                len(old_groups)==manifest["splits"]["train"]["asset_groups"],"prior stable group coverage")
        require(new_groups and new_groups==set(range(len(old_groups),len(old_groups)+len(new_groups))),
                "exact appended group addresses")
        for row in added:
            h.update(row)
            if output is not None:output.write(row)
    if reuse_index:
        meta=manifest["window_index"]
        require(meta["entries"]<=sum(manifest["splits"][k]["windows"] for k in SPLITS),"retained index entry bound")
        for split in SPLITS:
            q=manifest["splits"][split]
            require(q["transitions"]==q["windows"]*(l-1),"original archive transition count")
            f=base/(split+".tokens")
            if split=="train":
                for row in archive_rows(f,q["sha256"],v,l,q["windows"],validate_tokens=False):train_row(row)
            else:require(digest(f)==q["sha256"],"exact frozen evaluation bytes")
        finish_source()
        index=index_merge(index_rows(base/INDEX_NAME,meta),new_keys,index_output)
    else:
        with tempfile.TemporaryDirectory(prefix="x369-source-index-") as tmp:
            db=sqlite3.connect(str(Path(tmp)/"normalized.sqlite"))
            try:
                db.execute("PRAGMA cache_size=-8192")
                db.execute("PRAGMA temp_store=FILE")
                db.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY) WITHOUT ROWID")
                batch=[]
                def flush():
                    if batch:
                        db.executemany("INSERT OR IGNORE INTO seen VALUES (?)",batch);batch.clear()
                for split in SPLITS:
                    q=manifest["splits"][split]
                    require(q["transitions"]==q["windows"]*(l-1),"original archive transition count")
                    for row in archive_rows(base/(split+".tokens"),q["sha256"],v,l,q["windows"]):
                        batch.append((hashlib.sha256(row[4:]).digest(),))
                        if len(batch)>=4096:flush()
                        if split=="train":train_row(row)
                flush();finish_source()
                index=index_merge((r[0] for r in db.execute("SELECT digest FROM seen ORDER BY digest")),new_keys,index_output)
            finally:db.close()
    return h.hexdigest(),old_groups,new_groups,n+len(added),index

def provenance(root,sha):
    p=verified(root/"provenance.json",sha)
    require(p["schema"]=="x369.local-token-windows.v1" and p["known_lineage_isolation"] is True
        and p["objective"]=="ordinary next-token prediction","original window provenance")
    require(set(p["index"])==set(p["counts"])==set(p["array_sha256"])==set(SPLITS),"original split index")
    return p

def rows(root,p,split,ids,inventory):
    f=root/(split+"_ids.npy")
    require(digest(f)==p["array_sha256"][split],"original array digest")
    arr=np.load(f,allow_pickle=False,mmap_mode="r")
    n=p["counts"][split];length=p["length"]
    require(arr.shape==(n,length) and arr.dtype.kind in "iu" and n>0 and len(p["index"][split])==n
        and n*length<=2_000_000 and int(arr.min())>=0 and int(arr.max())<p["vocab"],"original array extent")
    out=[];starts={}
    for r,loc in zip(arr,p["index"][split]):
        asset=loc["asset"];start=loc["token_start"]
        require(asset in ids and asset in inventory and inventory[asset]["split"]==split and
            type(start) is int and start>=0,"original asset position")
        starts.setdefault(asset,[]).append(start)
        out.append(struct.pack("<I",ids[asset])+r.astype("<u2",copy=False).tobytes())
    for vv in starts.values():
        vv.sort();require(all(y-x>=length for x,y in zip(vv,vv[1:])),"overlapping original rows")
    require(digest(f)==p["array_sha256"][split],"original array changed")
    return out

def prepare(a):
    base=a.base_prepared.resolve(strict=True);m=verified(base/"manifest.json",a.base_sha256)
    require(m["schema"]=="x369.native-corpus.v1" and m["architecture"]=="history-v1","base history manifest")
    new=a.new_windows.resolve(strict=True);q=provenance(new,a.new_provenance_sha256)
    require(q["vocab"]==m["vocab"] and q["length"]==m["original_row_length"] and
        q["tokenizer_sha256"]==m["tokenizer_sha256"],"extension cannot change tokenizer or chronological chart")
    spec=a.union_spec.read_bytes();require(hashlib.sha256(spec).hexdigest()==a.union_spec_sha256,"reviewed union spec")
    _,inventory=combine(a.union_root,spec)
    assets={r["id"]:r for r in inventory["assets"]}
    manifests={x["sha256"] for x in strict_json(spec)["batches"]}
    require(q["manifest_sha256"] in manifests,"new windows missing reviewed source batch")
    if "asset_ledger_sha256" in m:
        ledger=verified(base/"asset-ledger.json",m["asset_ledger_sha256"])
        require(ledger["schema"]=="x369.history-asset-ledger.v1" and set(ledger["source_manifests"])<=manifests,
            "retained reviewed source batches")
        require(all(assets.get(k)==v for k,v in ledger["assets"].items()),"retained original asset identity")
        old_ids=ledger["train_ids"];old_assets=ledger["assets"];old_manifests=ledger["source_manifests"]
    else:
        require(a.base_windows is not None and a.base_provenance_sha256==m["source_provenance_sha256"],
            "original base window provenance required for first extension")
        w=a.base_windows.resolve(strict=True);p=provenance(w,a.base_provenance_sha256)
        require(p["manifest_sha256"]==m["manifest_sha256"] and p["manifest_sha256"] in manifests and
            p["vocab"]==m["vocab"] and p["length"]==m["original_row_length"] and
            p["tokenizer_sha256"]==m["tokenizer_sha256"],"base original identity")
        original={split:sorted({r["asset"] for r in p["index"][split]}) for split in SPLITS}
        old_assets={k:assets[k] for names in original.values() for k in names}
        old_manifests=[p["manifest_sha256"]]
        for split in SPLITS:
            ids={k:i for i,k in enumerate(original[split])}
            exact=encode(p["vocab"],p["length"],rows(w,p,split,ids,assets))
            require(hashlib.sha256(exact).hexdigest()==m["splits"][split]["sha256"],"original prepared identity")
        old_ids={k:i for i,k in enumerate(original["train"])}
    require(sorted(old_ids.values())==list(range(len(old_ids))),"stable original group addresses")
    require(q["manifest_sha256"] not in old_manifests,"source batch already acquired")
    new_names=sorted({r["asset"] for r in q["index"]["train"]})
    require(new_names and all(k in assets and k not in old_assets for k in new_names),"new whole assets required")
    # Refuse reused known relatives or byte-identical source assets even
    # within train: they would not be independent confirmation groups.
    old_keys={(field,r[field]) for r in old_assets.values() for field in ("sha256","lineage","group")}
    require(all((field,assets[k][field]) not in old_keys for k in new_names for field in ("sha256","lineage","group")),
        "new assets overlap known prior identity/lineage/group")
    new_ids={k:len(old_ids)+i for i,k in enumerate(new_names)}
    added=rows(new,q,"train",new_ids,assets)
    length=m["original_row_length"]
    delta=encode(m["vocab"],length,added)
    out=a.output.resolve();out.mkdir(mode=0o700,parents=True,exist_ok=False)
    import os
    with (out/"train.tokens").open("xb") as f,(out/INDEX_NAME).open("xb") as ix:
        joined_sha,old_groups,new_groups,joined_windows,index=archive_union(base,m,added,f,
            index_output=ix,reuse_index="window_index" in m)
        f.flush();os.fsync(f.fileno());ix.flush();os.fsync(ix.fileno())
    require(old_groups==set(old_ids.values()) and new_groups==set(new_ids.values()) and
            digest(out/"train.tokens")==joined_sha,"exact original streamed source union")
    (out/"delta.tokens").write_bytes(delta)
    import shutil
    for split in ("development","heldout"):
        shutil.copyfile(base/(split+".tokens"),out/(split+".tokens"))
        require(digest(out/(split+".tokens"))==m["splits"][split]["sha256"],"frozen evaluation split")
    ledger=dict(schema="x369.history-asset-ledger.v1",source_manifests=old_manifests+[q["manifest_sha256"]],
        assets={**old_assets,**{k:assets[k] for k in new_names}},train_ids={**old_ids,**new_ids})
    publish(out/"asset-ledger.json",ledger)
    extension=dict(parent_prepared_sha256=a.base_sha256,parent_training_identity=m["training_identity"],
        parent_train_sha256=m["splits"]["train"]["sha256"],delta_sha256=digest(out/"delta.tokens"),
        new_provenance_sha256=a.new_provenance_sha256,reviewed_union_sha256=inventory["manifest_sha256"],
        new_asset_groups=len(new_ids),new_transitions=len(added)*(length-1))
    splits={k:dict(v) for k,v in m["splits"].items()}
    splits["train"]=dict(sha256=joined_sha,windows=joined_windows,
        transitions=joined_windows*(length-1),asset_groups=len(old_ids)+len(new_ids))
    manifest={**m,"manifest_sha256":inventory["manifest_sha256"],"asset_ledger_sha256":digest(out/"asset-ledger.json"),
        "splits":splits,"extension":extension,"window_index":index}
    manifest["training_identity"]=hashlib.sha256(canonical(dict(architecture="history-v1",vocab=m["vocab"],
        tokenizer_sha256=m["tokenizer_sha256"],original_row_length=length,train=splits["train"],
        parent=m["training_identity"],delta=extension["delta_sha256"],assets=manifest["asset_ledger_sha256"]))).hexdigest()
    publish(out/"manifest.json",manifest)
    print(json.dumps(dict(prepared_sha256=digest(out/"manifest.json"),training_identity=manifest["training_identity"],
        extension=extension,splits=splits)))

def admit_extension(a):
    p,b,prepared,g=admitted(a)
    require(p["architecture"]=="history-v1" and "extension" in p,"admitted source extension required")
    e=p["extension"];parent=verified(a.parent_prepared/"manifest.json",e["parent_prepared_sha256"])
    require(parent["training_identity"]==e["parent_training_identity"] and
        parent["splits"]["train"]["sha256"]==e["parent_train_sha256"] and
        p["tokenizer_sha256"]==parent["tokenizer_sha256"],"extension parent identity")
    ledger=verified(prepared/"asset-ledger.json",p["asset_ledger_sha256"])
    require(ledger["schema"]=="x369.history-asset-ledger.v1","asset ledger schema")
    prior=a.prior.resolve(strict=True);r=verified(prior/"receipt.json",a.prior_sha256)
    if r.get("schema")=="x369.integrated-host-qualification.v1":
        require(r["status"]=="PASS_HOST_INTEGRATED_ONLY","accepted integrated predecessor")
        owner=prior/"persist";m=json.loads((owner/"receipt.json").read_text())
        model=owner/m["weld_model"]["path"];credit=owner/m["weld_credit"]["path"]
        require(digest(model)==r["model_sha256"] and digest(credit)==r["credit_sha256"],"prior integrated checkpoint")
    else:
        require((r.get("schema")=="x369.history-credit-extension.v1" and r.get("status")=="PASS_HOST_CONTINUATION_ONLY") or
            (r.get("schema")=="x369.history-device-discovery.v1" and r.get("status")=="PASS_DEVICE_HISTORY_DISCOVERY" and
            r.get("native_device_execution") is True and r.get("full_score_parity") is True),
            "accepted continuation predecessor")
        model=prior/"weld-model.x369";credit=prior/"weld-model.credit"
        require(digest(model)==r["model_sha256"] and digest(credit)==r["credit_sha256"],"prior continuation checkpoint")
    if r["core_head"]!=a.core_head:
        from scripts.x369_discovery_generation import parent_native_identity
        parent_native_identity(a,r)
    require(r["prepared_sha256"]==e["parent_prepared_sha256"] and
        r["training_identity"]==e["parent_training_identity"],"prior exact model source")
    delta,dev=validate_source_union(prepared,p,a.parent_prepared,parent,a.core_head,r.get("window_index"))
    return p,b,prepared,g,e,parent,r,model,credit,delta,dev

# Process-local reuse of a completed canonical merge. A hit still reopens
# the current bytes of every input. No persisted memo can authorize itself.
_UNION_RESULTS={}

def checked_union(base,parent,rows,reuse_index):
    h=hashlib.sha256(canonical(parent))
    h.update(bytes([reuse_index]))
    for row in rows:h.update(row)
    key=h.digest()
    cached=_UNION_RESULTS.get(key)
    if cached is not None:
        for split in SPLITS:
            require(digest(base/(split+".tokens"))==parent["splits"][split]["sha256"],
                    "retained archive changed after admission")
        if reuse_index:
            require(digest(base/INDEX_NAME)==parent["window_index"]["sha256"],
                    "retained collision index changed after admission")
        union,old_count,new_count,n,index=cached
        return union,set(range(old_count)),set(range(old_count,old_count+new_count)),n,dict(index)
    result=archive_union(base,parent,rows,reuse_index=reuse_index)
    union,old,new,n,index=result
    if len(_UNION_RESULTS)>=4:_UNION_RESULTS.pop(next(iter(_UNION_RESULTS)))
    _UNION_RESULTS[key]=(union,len(old),len(new),n,dict(index))
    return result

def validate_source_union(prepared,p,parent_prepared,parent,core_head,admitted_index=None):
    """Source admission only. Does not admit a model or device predecessor."""
    e=p["extension"]
    require(p["architecture"]==parent["architecture"]=="history-v1" and
        digest(parent_prepared/"manifest.json")==e["parent_prepared_sha256"] and
        parent["training_identity"]==e["parent_training_identity"] and
        parent["splits"]["train"]["sha256"]==e["parent_train_sha256"] and
        p["tokenizer_sha256"]==parent["tokenizer_sha256"],"exact source union predecessor")
    ledger=verified(prepared/"asset-ledger.json",p["asset_ledger_sha256"])
    require(ledger["schema"]=="x369.history-asset-ledger.v1","asset ledger schema")
    if "asset_ledger_sha256" in parent:
        previous=verified(parent_prepared/"asset-ledger.json",parent["asset_ledger_sha256"])
        require(previous["schema"]==ledger["schema"] and
            all(ledger["assets"].get(k)==v for k,v in previous["assets"].items()) and
            all(ledger["train_ids"].get(k)==v for k,v in previous["train_ids"].items()) and
            len(set(ledger["train_ids"].values()))==len(ledger["train_ids"]) and
            ledger["source_manifests"][:-1]==previous["source_manifests"] and
            ledger["source_manifests"][-1] not in previous["source_manifests"],
            "retained asset identities and appended source batch")
        added=set(ledger["train_ids"])-set(previous["train_ids"])
        require(added==set(ledger["assets"])-set(previous["assets"]) and len(added)==e["new_asset_groups"],
            "exact newly acquired asset group domain")
        old_keys={(field,r[field]) for r in previous["assets"].values() for field in ("sha256","lineage","group")}
        require(all((field,ledger["assets"][k][field]) not in old_keys for k in added for field in ("sha256","lineage","group")),
            "genuinely disjoint new asset identities")
    delta=prepared/"delta.tokens";dev=prepared/"development.tokens";train=prepared/"train.tokens"
    require(digest(delta)==e["delta_sha256"] and digest(dev)==p["splits"]["development"]["sha256"]==
        parent["splits"]["development"]["sha256"] and digest(train)==p["splits"]["train"]["sha256"],
        "new source and frozen development identity")
    # Prove the original source union; do not rely on a new manifest
    # label alone. No old chronological processing in the native learner.
    v,l,new=wire(delta.read_bytes())
    require(v==p["vocab"]==parent["vocab"] and l==p["original_row_length"]==parent["original_row_length"],
            "actual delta/parent chart")
    reuse_index=parent.get("window_index") is not None and admitted_index==parent["window_index"]
    union_sha,old_groups,new_groups,joined_windows,index=checked_union(parent_prepared,parent,new,reuse_index)
    if "window_index" in p:
        require(p["window_index"]==index and digest(prepared/INDEX_NAME)==index["sha256"],
                "independently derived canonical source index")
    from scripts.x369_discovery_generation import STREAMED_CORES
    require(joined_windows*l<=2_000_000 or core_head in STREAMED_CORES,"larger archives require exact streamed native successor")
    require(e["new_asset_groups"]==len(new_groups) and e["new_transitions"]==len(new)*(l-1) and
        p["splits"]["train"]["windows"]==joined_windows and
        p["splits"]["train"]["transitions"]==joined_windows*(l-1) and
        p["splits"]["train"]["asset_groups"]==len(old_groups)+len(new_groups) and
        set(ledger["train_ids"].values())==old_groups|new_groups and
        union_sha==p["splits"]["train"]["sha256"],"actual streamed disjoint source union and target-token extent")
    for split in ("development","heldout"):
        require(digest(prepared/(split+".tokens"))==p["splits"][split]["sha256"]==parent["splits"][split]["sha256"],
                "frozen evaluation stream")
    require(p["training_identity"]==hashlib.sha256(canonical(dict(architecture="history-v1",vocab=v,
        tokenizer_sha256=p["tokenizer_sha256"],original_row_length=l,train=p["splits"]["train"],
        parent=parent["training_identity"],delta=e["delta_sha256"],assets=p["asset_ledger_sha256"]))).hexdigest(),
        "canonical continuation identity")
    return delta,dev


def extend(a):
    p,b,prepared,g,e,parent,r,model,credit,delta,dev=admit_extension(a)
    require(p["splits"]["train"]["windows"]*p["original_row_length"]<=2_000_000,"host in-memory continuation retains original bound")
    out=a.output.resolve();out.mkdir(mode=0o700,parents=True,exist_ok=False)
    checkpoint=out/"weld-model.x369";limits=[str(a.cells),str(a.work),str(a.scope)]
    require(0<a.timeout_seconds<=90,"native stage budget")
    # The predecessor's model and credit hashes have been admitted
    # above. Native local reuse is conditional on that exact binding.
    cmd=[b,"history-credit-extend-local",credit,model,delta,dev,parent["training_identity"],p["training_identity"],
        checkpoint,*limits,"admitted-prior-disjoint-assets"]
    with (out/"stdout.jsonl").open("xb") as f,(out/"stderr.log").open("xb") as err:
        subprocess.run(list(map(str,cmd)),check=True,timeout=a.timeout_seconds,stdout=f,stderr=err)
    with (out/"reopen.jsonl").open("xb") as f:
        subprocess.run(list(map(str,[b,"history-weld-reopen","-",dev,p["training_identity"],checkpoint,*limits])),
            check=True,timeout=a.timeout_seconds,stdout=f)
    require(digest(out/"stdout.jsonl")==digest(out/"reopen.jsonl"),"extended inference reopen parity")
    report=json.loads((out/"stdout.jsonl").read_text())
    require(report["schema"]=="x369.history-weld-quality.v1" and report["tokens"]==report["packed_ft_parity_tokens"]==
        p["splits"]["development"]["transitions"],"continued native parity")
    p2,b2,_,_=admitted(a)
    require(p2==p and b2==b and digest(delta)==e["delta_sha256"] and digest(dev)==p["splits"]["development"]["sha256"]
        and digest(credit)==r["credit_sha256"] and digest(model)==r["model_sha256"],"continuation inputs changed")
    audit=json.loads((out/"stderr.log").read_text())
    require(audit["schema"]=="x369.local-fibre-reuse.v1" and audit["affected_fibres"]>0 and
        audit["unchanged_fibres"]>=0,"local continuation audit")
    receipt=dict(schema="x369.history-credit-extension.v1",status="PASS_HOST_CONTINUATION_ONLY",core_head=a.core_head,
        local_fibre_reuse=audit,
        prepared_sha256=a.prepared_sha256,training_identity=p["training_identity"],parent_receipt_sha256=a.prior_sha256,
        model_sha256=digest(checkpoint),credit_sha256=digest(checkpoint.with_suffix(".credit")),
        new_transitions=e["new_transitions"],new_asset_groups=e["new_asset_groups"],gpu_executed=False,
        heldout_used_for_training=False,stdout_sha256=digest(out/"stdout.jsonl"))
    if "window_index" in p:
        require(digest(prepared/INDEX_NAME)==p["window_index"]["sha256"],"unchanged admitted source index")
        receipt["window_index"]=p["window_index"]
    publish(out/"receipt.json",receipt);print(json.dumps(receipt))

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    q=sub.add_parser("prepare")
    for k in ("base-prepared","new-windows","union-root","union-spec","output"):
        q.add_argument("--"+k,type=Path,required=True)
    q.add_argument("--base-windows",type=Path);q.add_argument("--base-provenance-sha256")
    for k in ("base-sha256","new-provenance-sha256","union-spec-sha256"):q.add_argument("--"+k,required=True)
    q=sub.add_parser("extend")
    for k in ("core","preflight","prepared","parent-prepared","prior","output"):
        q.add_argument("--"+k,type=Path,required=True)
    for k in ("core-head","preflight-sha256","prepared-sha256","prior-sha256"):q.add_argument("--"+k,required=True)
    for k,v in (("cells",10_000_000),("work",1_000_000_000),("scope",16)):q.add_argument("--"+k,type=int,default=v)
    q.add_argument("--timeout-seconds",type=float,default=90)
    a=p.parse_args();prepare(a) if a.command=="prepare" else extend(a)
if __name__=="__main__":main()
