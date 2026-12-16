"""Prepare a leakage-safe TinyStories TRAIN source for the X369 duration campaign.

CPU/source preparation only. No GPU execution, model arithmetic, network
download or corpus split relabeling. The official GPT-4 train file is bound
by SHA256. Validation data is deliberately not accepted as training here.
Each emitted batch is a new reviewed source manifest of whole stories and
exact non-overlapping 64-token windows, with global normalized-window
deduplication across this campaign. Cumulative union specs extend an existing
reviewed union; x369_history_extension remains the sole history-union owner.

Original Leech-LILA: Anatolii Kornienko, DOI 10.5281/zenodo.18784424.
"""
from __future__ import annotations
import argparse,hashlib,json,math,os,shutil,subprocess,sys
from pathlib import Path
import numpy as np
from scripts.x369_corpus_admission import require,digest,strict_json
from scripts.x369_native_corpus_run import canonical,verified

TRAIN_SHA256="6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443"
MARKER=b"<|endoftext|>"
ARCHIVE_MASS=16_000_000
MIN_RATE=900
TARGET_MINUTES=(15,30,60)

def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):h.update(b)
    return h.hexdigest()

def write_json(path,obj):
    with Path(path).open("xb") as f:f.write(canonical(obj))

def window_digest(row):
    return hashlib.sha256(np.asarray(row,dtype="<u2").tobytes()).digest()

def targets(length):
    step=length-1
    return {str(m):dict(minutes=m,minimum_rate=MIN_RATE,
        transitions=m*60*MIN_RATE,windows=math.ceil(m*60*MIN_RATE/step))
        for m in TARGET_MINUTES}

def stories(path):
    """Stream exact marker-delimited stories; broken leading/trailing fragments drop."""
    current=bytearray();seen_marker=False
    with Path(path).open("rb") as f:
        for line in f:
            rest=line
            while MARKER in rest:
                before,_,rest=rest.partition(MARKER)
                current.extend(before)
                if seen_marker:
                    raw=bytes(current).strip()
                    if raw:yield raw
                seen_marker=True;current=bytearray()
            current.extend(rest)
    # Deliberately do not emit trailing fragment after the final marker.

def source(a):
    root=a.union_root.resolve(strict=True);source=a.source.resolve(strict=True)
    require(a.source_sha256==TRAIN_SHA256,"duration training requires exact official TinyStories GPT-4 train SHA256")
    tok_raw=a.tokenizer.read_bytes()
    require(hashlib.sha256(tok_raw).hexdigest()==a.tokenizer_sha256,"tokenizer bytes")
    base=verified(a.base_prepared.resolve(strict=True)/"manifest.json",a.base_sha256)
    require(base["schema"]=="x369.native-corpus.v1" and base["architecture"]=="history-v1" and
        base["tokenizer_sha256"]==a.tokenizer_sha256 and base["original_row_length"]==a.length and
        base["vocab"]==a.vocab,"exact base history/tokenizer chart")
    remaining=ARCHIVE_MASS-base["splits"]["train"]["transitions"]
    per=a.windows_per_batch*(a.length-1)
    maximum=remaining//per
    require(maximum>0,"no duration campaign archive headroom")
    paired_max=maximum-(maximum%2)
    batches=paired_max if a.batches is None else a.batches
    require(type(batches) is int and 2<=batches<=maximum and batches%2==0,
        "duration campaign requires an even number of paired source batches inside retained archive policy")
    require(a.windows_per_batch*a.length<=2_000_000 and a.windows_per_batch>0,
        "each extension remains inside original 2M-address bound")
    out=(root/a.output_relative).resolve()
    require(out.is_relative_to(root) and not out.exists(),"fresh campaign directory inside existing union root")
    if a.prior_union_spec is not None:
        require(a.prior_union_spec_sha256 is not None,"paired prior union spec digest")
        prior_raw=a.prior_union_spec.read_bytes()
        require(hashlib.sha256(prior_raw).hexdigest()==a.prior_union_spec_sha256,"prior union spec identity")
        prior=strict_json(prior_raw)
        require(set(prior)=={"schema","batches"} and prior["schema"]=="x369.corpus-union.v1" and prior["batches"],
            "existing reviewed union spec")
    else:
        require(a.prior_union_spec_sha256 is None and "asset_ledger_sha256" in base,
            "ledgered base or explicit prior union spec required")
        ledger=verified(a.base_prepared.resolve(strict=True)/"asset-ledger.json",base["asset_ledger_sha256"])
        wanted=set(ledger["source_manifests"]);found={}
        for p in sorted(root.rglob("manifest.json")):
            if not p.is_file():continue
            raw=p.read_bytes();q=hashlib.sha256(raw).hexdigest()
            if q in wanted:
                require(q not in found,"duplicate reviewed source manifest inside explicit union root")
                found[q]=p
        require(set(found)==wanted,"missing reviewed source manifest inside explicit union root")
        prior=dict(schema="x369.corpus-union.v1",batches=[
            dict(manifest=str(found[q].relative_to(root)),sha256=q) for q in ledger["source_manifests"]])
    # Resolve prior manifests before writing anything.
    for b in prior["batches"]:
        p=(root/b["manifest"]).resolve(strict=True)
        require(p.is_relative_to(root) and digest(p.read_bytes())==b["sha256"],"prior union manifest")
    import sentencepiece as spm
    tok=spm.SentencePieceProcessor(model_proto=tok_raw)
    require(tok.get_piece_size()==a.vocab,"tokenizer vocabulary")
    partial=out.with_name(out.name+".partial")
    partial.mkdir(mode=0o700,parents=True,exist_ok=False)
    selected=set();batch_rows=[];batch_assets=[];records=[];story_id=0
    h=hashlib.sha256();source_bytes=0;finished=False
    # We must hash the entire 2.23GB source in the same pass. The generator
    # itself streams it, so wrap the file separately only if its parser ended.
    # To avoid a second 2.23GB pass, use a local marker parser with hashing.
    def finalize_batch(number):
        nonlocal batch_rows,batch_assets
        require(len(batch_rows)==a.windows_per_batch and batch_assets,"complete source batch")
        d=partial/f"batch-{number:03d}";d.mkdir()
        assets=[]
        for sid,raw,indices in batch_assets:
            rel=Path("assets")/f"story-{sid:09d}.txt";p=d/rel;p.parent.mkdir(exist_ok=True)
            p.write_bytes(raw)
            q=hashlib.sha256(raw).hexdigest();name=f"tinystories-train-{sid:09d}"
            assets.append(dict(id=name,family="tinystories",revision="v2-gpt4-"+TRAIN_SHA256[:16],
                lineage=name,split="train",path=str(rel),sha256=q,parents=[],group=name,reviewed=True))
        manifest=dict(schema="x369.corpus.v1",assets=assets)
        manifest_raw=canonical(manifest);(d/"manifest.json").write_bytes(manifest_raw)
        arr=np.asarray([row for _,row,_ in batch_rows],dtype=np.int64).reshape(-1,a.length)
        for split,data in (("train",arr),("development",np.empty((0,a.length),dtype=np.int64)),
                           ("heldout",np.empty((0,a.length),dtype=np.int64))):
            with (d/(split+"_ids.npy")).open("xb") as f:np.save(f,data,allow_pickle=False)
        index=[dict(asset=name, family="tinystories", token_start=start) for name,_,start in batch_rows]
        provenance=dict(schema="x369.local-token-windows.v1",manifest_sha256=hashlib.sha256(manifest_raw).hexdigest(),
            seed=0,length=a.length,vocab=a.vocab,counts=dict(train=a.windows_per_batch,development=0,heldout=0),
            index=dict(train=index,development=[],heldout=[]),dropped_duplicate_or_cross_split=dict(train=0,development=0,heldout=0),
            source_counts=[dict(family="tinystories",split="train",kind="documents",value=len(assets))],
            known_lineage_isolation=True,unknown_near_duplicates_excluded=False,
            objective="ordinary next-token prediction",world_interpretation=False,gpt_format="plain-text",
            tokenizer_sha256=a.tokenizer_sha256,sentencepiece_version=spm.__version__,
            numpy_version=np.__version__,array_sha256={})
        for split in ("train","development","heldout"):
            provenance["array_sha256"][split]=sha_file(d/(split+"_ids.npy"))
        write_json(d/"provenance.json",provenance)
        final_d=out/f"batch-{number:03d}"
        rel_manifest=str((final_d/"manifest.json").relative_to(root))
        cumulative=[*prior["batches"],*[r["union_entry"] for r in records],
            dict(manifest=rel_manifest,sha256=hashlib.sha256(manifest_raw).hexdigest())]
        union=dict(schema="x369.corpus-union.v1",batches=cumulative)
        write_json(d/"union-spec.json",union)
        rec=dict(ordinal=number,manifest=str(final_d/"manifest.json"),manifest_sha256=hashlib.sha256(manifest_raw).hexdigest(),
            windows=str(final_d),provenance_sha256=sha_file(d/"provenance.json"),
            union_spec=str(final_d/"union-spec.json"),union_spec_sha256=sha_file(d/"union-spec.json"),
            windows_count=a.windows_per_batch,transitions=a.windows_per_batch*(a.length-1),
            assets=len(assets),union_entry=dict(manifest=rel_manifest,sha256=hashlib.sha256(manifest_raw).hexdigest()))
        records.append(rec);batch_rows=[];batch_assets=[]
    current=bytearray();seen_marker=False;batch=1
    with source.open("rb") as f:
        for line in f:
            h.update(line);source_bytes+=len(line);rest=line
            while MARKER in rest:
                before,_,rest=rest.partition(MARKER);current.extend(before)
                if seen_marker and batch<=batches:
                    raw=bytes(current).strip()
                    if raw:
                        text=raw.decode("utf-8")
                        ids=tok.encode(text,out_type=int)
                        candidates=[]
                        for start in range(0,len(ids)-a.length+1,a.length):
                            row=tuple(ids[start:start+a.length])
                            require(all(type(x) is int and 0<=x<a.vocab for x in row),"token address")
                            key=window_digest(row)
                            if key in selected:continue
                            selected.add(key);candidates.append((start,row))
                        need=a.windows_per_batch-len(batch_rows)
                        take=candidates[:need]
                        if take:
                            name=f"tinystories-train-{story_id:09d}"
                            batch_assets.append((story_id,raw,take))
                            batch_rows.extend((name,row,start) for start,row in take)
                        story_id+=1
                        if len(batch_rows)==a.windows_per_batch:
                            finalize_batch(batch);batch+=1
                seen_marker=True;current=bytearray()
            current.extend(rest)
    require(h.hexdigest()==a.source_sha256 and source_bytes==source.stat().st_size,"official train source changed")
    require(batch==batches+1 and not batch_rows,"insufficient unique source windows for requested campaign")
    total=sum(r["transitions"] for r in records)
    report=dict(schema="x369.tinystories-duration-source.v1",source_sha256=a.source_sha256,
        source_bytes=source_bytes,tokenizer_sha256=a.tokenizer_sha256,vocab=a.vocab,length=a.length,
        base_prepared=str(a.base_prepared.resolve(strict=True)),base_sha256=a.base_sha256,
        base_transitions=base["splits"]["train"]["transitions"],archive_mass_limit=ARCHIVE_MASS,
        windows_per_batch=a.windows_per_batch,batches=batches,new_windows=batches*a.windows_per_batch,
        new_transitions=total,final_archive_transitions=base["splits"]["train"]["transitions"]+total,
        floor_content_seconds=total/MIN_RATE,max_average_rate_for_60_minutes=total/(60*60),
        targets=targets(a.length),batches_manifest=records,
        validation_used_for_training=False,heldout_used_for_training=False)
    require(report["final_archive_transitions"]<=ARCHIVE_MASS and
        report["new_transitions"]>=TARGET_MINUTES[-1]*60*MIN_RATE,
        "campaign does not cover 60-minute minimum-rate target")
    write_json(partial/"campaign.json",report)
    os.replace(partial,out)
    print(json.dumps(dict(campaign=str(out/"campaign.json"),campaign_sha256=sha_file(out/"campaign.json"),
        batches=batches,new_transitions=total,floor_content_seconds=report["floor_content_seconds"]),sort_keys=True))

def prepare_history(a):
    c=verified(a.campaign.resolve(strict=True),a.campaign_sha256)
    require(c["schema"]=="x369.tinystories-duration-source.v1" and c["validation_used_for_training"] is False,
        "exact duration source campaign")
    root=a.union_root.resolve(strict=True);base=a.base_prepared.resolve(strict=True);pin=a.base_sha256
    require(str(base)==c["base_prepared"] and pin==c["base_sha256"],"campaign base identity")
    out=a.output.resolve();out.mkdir(mode=0o700,parents=True,exist_ok=False)
    results=[]
    for i,b in enumerate(c["batches_manifest"],1):
        target=out/f"extension-{i:03d}"
        cmd=[sys.executable,"-m","scripts.x369_history_extension","prepare",
            "--base-prepared",str(base),"--base-sha256",pin,
            "--new-windows",b["windows"],"--new-provenance-sha256",b["provenance_sha256"],
            "--union-root",str(root),"--union-spec",b["union_spec"],"--union-spec-sha256",b["union_spec_sha256"],
            "--output",str(target)]
        if i==1 and "asset_ledger_sha256" not in verified(base/"manifest.json",pin):
            require(a.base_windows is not None and a.base_provenance_sha256 is not None,
                "first extension from unledgered base needs original windows")
            cmd.extend(["--base-windows",str(a.base_windows.resolve(strict=True)),
                "--base-provenance-sha256",a.base_provenance_sha256])
        subprocess.run(cmd,cwd=Path(__file__).resolve().parents[1],check=True)
        manifest=target/"manifest.json";m=json.loads(manifest.read_bytes());newpin=sha_file(manifest)
        require(m["extension"]["parent_prepared_sha256"]==pin and
            m["extension"]["new_transitions"]==b["transitions"],"sequential prepared extension")
        results.append(dict(ordinal=i,prepared=str(target),prepared_sha256=newpin,
            parent_prepared=str(base),parent_sha256=pin,training_identity=m["training_identity"],
            new_transitions=m["extension"]["new_transitions"],new_asset_groups=m["extension"]["new_asset_groups"]))
        base=target;pin=newpin
    report=dict(schema="x369.prepared-duration-campaign.v1",source_campaign=str(a.campaign.resolve(strict=True)),
        source_campaign_sha256=a.campaign_sha256,initial_base=c["base_prepared"],initial_base_sha256=c["base_sha256"],
        extensions=results,targets=c["targets"],minimum_rate=MIN_RATE,
        total_new_transitions=sum(x["new_transitions"] for x in results))
    write_json(out/"prepared-campaign.json",report)
    print(json.dumps(dict(prepared_campaign=str(out/"prepared-campaign.json"),
        prepared_campaign_sha256=sha_file(out/"prepared-campaign.json"),extensions=len(results),
        total_new_transitions=report["total_new_transitions"]),sort_keys=True))

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    q=sub.add_parser("source")
    for n in ("source","tokenizer","union-root","base-prepared"):q.add_argument("--"+n,type=Path,required=True)
    q.add_argument("--prior-union-spec",type=Path)
    q.add_argument("--source-sha256",default=TRAIN_SHA256)
    q.add_argument("--tokenizer-sha256",required=True);q.add_argument("--prior-union-spec-sha256")
    q.add_argument("--base-sha256",required=True);q.add_argument("--output-relative",type=Path,required=True)
    q.add_argument("--vocab",type=int,default=2048);q.add_argument("--length",type=int,default=64)
    q.add_argument("--windows-per-batch",type=int,default=2048);q.add_argument("--batches",type=int)
    q=sub.add_parser("prepare-history")
    for n in ("campaign","union-root","base-prepared","output"):q.add_argument("--"+n,type=Path,required=True)
    q.add_argument("--campaign-sha256",required=True);q.add_argument("--base-sha256",required=True)
    q.add_argument("--base-windows",type=Path);q.add_argument("--base-provenance-sha256")
    a=p.parse_args()
    source(a) if a.command=="source" else prepare_history(a)
if __name__=="__main__":main()
