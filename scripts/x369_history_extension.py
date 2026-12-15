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
    prior={}
    for split in SPLITS:
        f=base/(split+".tokens");require(digest(f)==m["splits"][split]["sha256"],"prior stream identity")
        vocab,length,prior[split]=wire(f.read_bytes())
        require(vocab==m["vocab"] and length==m["original_row_length"],"prior stream chart")
    require({group(r) for r in prior["train"]}==set(old_ids.values()),"prior group address coverage")
    # Admission-only normalized row collision check. Heldout bytes are
    # never passed to a learner, scored, decoded or selected here.
    old_windows={hashlib.sha256(r[4:]).digest() for rr in prior.values() for r in rr}
    new_windows=[hashlib.sha256(r[4:]).digest() for r in added]
    require(len(set(new_windows))==len(new_windows) and not old_windows.intersection(new_windows),
        "new normalized window duplicates prior split or itself")
    joined=encode(m["vocab"],m["original_row_length"],prior["train"]+added)
    delta=encode(m["vocab"],m["original_row_length"],added)
    out=a.output.resolve();out.mkdir(mode=0o700,parents=True,exist_ok=False)
    (out/"train.tokens").write_bytes(joined);(out/"delta.tokens").write_bytes(delta)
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
    splits["train"]=dict(sha256=digest(out/"train.tokens"),windows=len(prior["train"])+len(added),
        transitions=(len(prior["train"])+len(added))*(length-1),asset_groups=len(old_ids)+len(new_ids))
    manifest={**m,"manifest_sha256":inventory["manifest_sha256"],"asset_ledger_sha256":digest(out/"asset-ledger.json"),
        "splits":splits,"extension":extension}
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
    require(r["core_head"]==a.core_head and r["prepared_sha256"]==e["parent_prepared_sha256"] and
        r["training_identity"]==e["parent_training_identity"],"prior exact model source")
    delta=prepared/"delta.tokens";dev=prepared/"development.tokens";train=prepared/"train.tokens"
    require(digest(delta)==e["delta_sha256"] and digest(dev)==p["splits"]["development"]["sha256"]==
        parent["splits"]["development"]["sha256"] and digest(train)==p["splits"]["train"]["sha256"],
        "new source and frozen development identity")
    # Prove the original source union; do not rely on a new manifest
    # label alone. No old chronological processing in the native learner.
    prior_train=a.parent_prepared/"train.tokens"
    require(digest(prior_train)==e["parent_train_sha256"],"parent stream hash")
    v,l,old=wire(prior_train.read_bytes());v2,l2,new=wire(delta.read_bytes())
    old_groups={group(r) for r in old};new_groups={group(r) for r in new}
    require((v,l)==(v2,l2) and v==p["vocab"] and l==p["original_row_length"] and
        old_groups==set(range(len(old_groups))) and
        new_groups==set(range(len(old_groups),len(old_groups)+len(new_groups))) and new_groups and
        e["new_asset_groups"]==len(new_groups) and e["new_transitions"]==len(new)*(l-1) and
        p["splits"]["train"]["windows"]==len(old)+len(new) and
        p["splits"]["train"]["transitions"]==(len(old)+len(new))*(l-1) and
        p["splits"]["train"]["asset_groups"]==len(old_groups)+len(new_groups) and
        set(ledger["train_ids"].values())==old_groups|new_groups and
        hashlib.sha256(encode(v,l,old+new)).hexdigest()==p["splits"]["train"]["sha256"],
        "actual disjoint source union and target-token extent")
    # Independent admission-side collision check and frozen heldout bytes.
    # Heldout never becomes a learner input or a quality target.
    old_windows={hashlib.sha256(row[4:]).digest() for row in old}
    for split in ("development","heldout"):
        f=prepared/(split+".tokens")
        require(digest(f)==p["splits"][split]["sha256"]==parent["splits"][split]["sha256"],
                "frozen evaluation stream")
        vv,ll,rr=wire(f.read_bytes())
        require((vv,ll)==(v,l),"frozen evaluation chart")
        old_windows.update(hashlib.sha256(row[4:]).digest() for row in rr)
    new_windows=[hashlib.sha256(row[4:]).digest() for row in new]
    require(len(set(new_windows))==len(new_windows) and not old_windows.intersection(new_windows),
            "new normalized window collision")
    require(p["training_identity"]==hashlib.sha256(canonical(dict(architecture="history-v1",vocab=v,
        tokenizer_sha256=p["tokenizer_sha256"],original_row_length=l,train=p["splits"]["train"],
        parent=parent["training_identity"],delta=e["delta_sha256"],assets=p["asset_ledger_sha256"]))).hexdigest(),
        "canonical continuation identity")
    return p,b,prepared,g,e,parent,r,model,credit,delta,dev

def extend(a):
    p,b,prepared,g,e,parent,r,model,credit,delta,dev=admit_extension(a)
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
