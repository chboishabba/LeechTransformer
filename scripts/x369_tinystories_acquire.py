"""Admit a bounded reviewed local TinyStories JSONL shard, no remote download.

Input rows {"text": str, "id": str, "split": "train"|"development"|"heldout",
"group": str}. Split assignments must be predeclared from the source release,
including known duplicates/lineages; never repartition an evaluated lockbox.
Use existing corpus union and local-token-window owners after acquisition.
"""
import argparse,json,time
from pathlib import Path
from scripts.x369_corpus_admission import admit,digest,require,strict_json

def acquire(raw,s,root):
    require(s["schema"]=="x369.tinystories-shard.v1" and s["reviewed"] is True
            and isinstance(s["revision"],str) and bool(s["revision"].strip())
            and isinstance(s["license"],str) and bool(s["license"].strip())
            and digest(raw)==s["sha256"],"reviewed pinned source shard")
    require(len(raw)<=64*1024*1024,"bounded source bytes")
    mode=s.get("format","reviewed-rows")
    require(mode in ("reviewed-rows","official-jsonl"),"source format")
    if mode=="official-jsonl":
        require(s["official_split"] in ("train","validation") and s["new_pool_attested"] is True
            and type(s["validation_seed"]) is int and type(s["heldout_percent"]) is int
            and 1<=s["heldout_percent"]<=99,"explicit new official split registration")
    rows=[];seen=set();splits={};payload={}
    for line_no,line in enumerate(raw.splitlines()):
        if not line.strip():continue
        r=strict_json(line)
        if mode=="official-jsonl":
            require(set(r)=={"text"} and isinstance(r["text"],str) and bool(r["text"].strip()),"official text projection")
            h=digest(r["text"].encode("utf-8"))
            value=int(digest((str(s["validation_seed"])+":"+h).encode())[:16],16)%100
            split="train" if s["official_split"]=="train" else ("heldout" if value<s["heldout_percent"] else "development")
            r=dict(text=r["text"],id=s["sha256"]+":"+str(line_no),group=h,split=split)
        require(set(r)=={"text","id","split","group"} and all(isinstance(r[k],str) and r[k].strip() for k in r)
            and r["split"] in ("train","development","heldout") and r["id"] not in seen,
            "explicit story/split/group identity")
        seen.add(r["id"])
        b=r["text"].encode("utf-8");h=digest(b)
        for key in (("content",h),("group",r["group"])):
            require(splits.setdefault(key,r["split"])==r["split"],"cross-split duplicate/group")
        aid="tinystories-"+digest((s["revision"]+"\0"+r["id"]).encode())
        rel="assets/"+h+".txt";payload.setdefault(rel,b)
        rows.append(dict(id=aid,family="tinystories",revision=s["revision"],
            lineage=aid,group="tinystories:"+r["group"],split=r["split"],path=rel,
            sha256=h,parents=[],reviewed=True))
        require(len(rows)<=20000,"bounded shard rows")
    require(bool(rows),"nonempty shard")
    root.mkdir(mode=0o700,parents=True,exist_ok=False);(root/"assets").mkdir()
    for rel,b in payload.items():
        with (root/rel).open("xb") as f:f.write(b)
    manifest=(json.dumps(dict(schema="x369.corpus.v1",assets=rows),sort_keys=True)+"\n").encode()
    report=admit(manifest,root)
    with (root/"manifest.json").open("xb") as f:f.write(manifest)
    with (root/"shard-receipt.json").open("x") as f:
        json.dump(dict(schema="x369.tinystories-shard.receipt.v1",source_sha=s["sha256"],
            revision=s["revision"],license=s["license"],inventory=report,
            format=mode,official_split=s.get("official_split"),validation_seed=s.get("validation_seed"),
            heldout_percent=s.get("heldout_percent"),
            unknown_near_duplicates_excluded=False,donor_pretraining_overlap_unknown=True),f,indent=2)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("spec","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--spec-sha",required=True);a=p.parse_args();t=time.monotonic()
    raw=a.spec.read_bytes();require(digest(raw)==a.spec_sha,"spec identity")
    s=strict_json(raw);src=(a.spec.parent/s["path"]).resolve(strict=True)
    require(src.stat().st_size<=64*1024*1024,"bounded source bytes")
    r=acquire(src.read_bytes(),s,a.output)
    print(json.dumps(dict(counts=r["counts"],manifest_sha256=r["manifest_sha256"],seconds=time.monotonic()-t)),flush=True)
if __name__=="__main__":main()
