"""Assign NEW reviewed ordinary-text assets by connected lineage groups.

Do not re-split an existing evaluated corpus or an original lockbox.
Caller supplies reviewed local files and known lineage/duplicate relations.
No traversal of private exports, no remote access, no semantic labels.
"""
import argparse,hashlib,json,random
from pathlib import Path
from scripts.x369_corpus_admission import admit,require,strict_json,digest,FIELDS

def split_manifest(raw,root,seed,development_fraction,heldout_fraction):
    m=strict_json(raw)
    require(set(m)=={"schema","assets","new_pool_attested"} and
            m["schema"]=="x369.corpus-unsplit.v1" and m["new_pool_attested"] is True,
            "new reviewed pool only; never reshuffle old holdout")
    require(0<development_fraction<1 and 0<heldout_fraction<1 and
            development_fraction+heldout_fraction<1,"split fractions")
    rows=m["assets"];require(isinstance(rows,list) and rows,"assets")
    ids={}
    for i,a in enumerate(rows):
        require(set(a)==FIELDS-{"split"} and a["reviewed"] is True and
                a["id"] not in ids,"unsplit asset contract")
        ids[a["id"]]=i
    # Reuse existing byte, graph and metadata checks before choosing splits.
    initial=dict(schema="x369.corpus.v1",assets=[dict(a,split="train") for a in rows])
    canonical=lambda x:(json.dumps(x,sort_keys=True,ensure_ascii=False,indent=2)+"\n").encode()
    admit(canonical(initial),root)
    parent=list(range(len(rows)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(i,j):
        a,b=find(i),find(j)
        if a!=b:parent[max(a,b)]=min(a,b)
    seen={}
    for i,a in enumerate(rows):
        for k in ("sha256","lineage","group"):
            key=(k,a[k]);union(i,seen.setdefault(key,i))
        for p in a["parents"]:union(i,ids[p])
    groups={}
    for i,a in enumerate(rows):groups.setdefault(find(i),[]).append(a)
    components=sorted([sorted(g,key=lambda a:a["id"]) for g in groups.values()],
                      key=lambda g:g[0]["id"])
    require(len(components)>=3,"need at least three independent known groups")
    random.Random(seed).shuffle(components)
    n=len(components)
    nd=max(1,round(n*development_fraction));nh=max(1,round(n*heldout_fraction))
    require(nd+nh<n,"not enough training groups")
    out=[]
    counts={}
    for i,g in enumerate(components):
        split="development" if i<nd else "heldout" if i<nd+nh else "train"
        counts[split]=counts.get(split,0)+1
        out.extend(dict(a,split=split) for a in g)
    result=canonical(dict(schema="x369.corpus.v1",assets=sorted(out,key=lambda a:a["id"])))
    receipt=admit(result,root)
    return result,dict(schema="x369.group-split.v1",input_sha256=digest(raw),
        manifest_sha256=receipt["manifest_sha256"],seed=seed,group_counts=counts,
        fractions_are_group_targets_not_token_quotas=True,unknown_lineage_excluded=False,
        old_holdout_reused=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","selection","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--selection-sha256",required=True)
    p.add_argument("--seed",type=int,default=41)
    p.add_argument("--development-fraction",type=float,default=.1)
    p.add_argument("--heldout-fraction",type=float,default=.1)
    a=p.parse_args();raw=a.selection.read_bytes()
    require(digest(raw)==a.selection_sha256,"selection identity")
    result,report=split_manifest(raw,a.root,a.seed,a.development_fraction,a.heldout_fraction)
    a.output.mkdir(mode=0o700,exist_ok=False)
    for name,data in (("manifest.json",result),("split.json",json.dumps(report,sort_keys=True).encode())):
        with (a.output/name).open("xb") as f:f.write(data)
    print(json.dumps(report))
if __name__=="__main__":main()
