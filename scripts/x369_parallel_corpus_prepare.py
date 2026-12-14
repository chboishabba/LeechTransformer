"""Prepare original LILA token windows plus reviewed independent SLR context.

No semantic parser, no retrieval from target labels, no new native owner.
Archived native SLR context bytes are reopened by the existing adapters.
A source-owned pre-target alignment declaration is required for evidence;
its provenance is retained, not independently proved by token hashes.
The explicit all-missing control needs no context source or alignment.
Original Leech-LILA: Anatolii Kornienko, DOI 10.5281/zenodo.18784424.
"""
import argparse
from functools import lru_cache
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys
import struct

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.x369_native_corpus_run import canonical,digest,verified,publish,SPLITS
from scripts.x369_corpus_admission import require,strict_json
from scripts.x369_whole_source_indexed_transport import read_context
from scripts.x369_slr_signed_support_stage import source_support_views,reopen_support

AXES=13
MISSING=(0,0,0,0,0)

def support_trits(view):
    value=reopen_support((view.value,view.residual))
    if value is None:
        require(not view.authenticated,"missing support authentication")
        return MISSING
    p=int(value["positive"]);n=int(value["negative"])
    require(view.value==p-n,"support sign/residual mismatch")
    return (p-n,1,p,n,int(view.authenticated))

def prefix_digest(tokens):
    return hashlib.sha256(canonical(list(tokens))).hexdigest()

def prepare(a):
    base=a.prepared.resolve(strict=True)
    p=verified(base/"manifest.json",a.prepared_sha256)
    require(p["schema"]=="x369.native-corpus.v1" and p["architecture"]=="radix-local-v1",
        "original prepared token stream required")
    vocab=p["vocab"];require(type(vocab) is int and 2<=vocab<=65536,"vocabulary")
    digits=1
    while 3**digits<vocab:digits+=1
    require(digits+65<=a.width<=2048 and 2*a.width+digits+5<=4096,
        "parallel panel width outside native owner budget")
    supplied=(a.alignment is not None,a.alignment_sha256 is not None,a.context_root is not None)
    require(all(supplied) or (a.ablate and not any(supplied)),
        "provide all alignment arguments, or explicitly ablate without any")
    compact=getattr(a,"compact_missing",False)
    require(not compact or (a.ablate and a.transported_history and not any(supplied)
        and p["episode_steps"]==2),"compact transport requires all-missing two-step V2 source")
    alignment=a.alignment.resolve(strict=True) if all(supplied) else None
    root=a.context_root.resolve(strict=True) if alignment is not None else None
    if alignment is not None:
        require(alignment.stat().st_size<=128<<20 and digest(alignment)==a.alignment_sha256,
            "alignment identity/budget")
    out=a.output.resolve()
    # The alignment is JSONL: first a governed axis manifest, followed by
    # one ordered record for every original transition, including missing.
    # The source binding must use the input prefix, never the next target.
    @lru_cache(maxsize=128)
    def views(rel,sha,cap,family,query):
        f=(root/rel).resolve(strict=True)
        require(f.is_relative_to(root) and f.is_file() and f.stat().st_size<=32<<20,
            "context path/byte budget")
        c=read_context(f.read_bytes(),expected_sha=sha,expected_capsule=cap,
            family=family,query=query)
        return source_support_views(c)
    with (alignment.open("rb") if alignment is not None else nullcontext(None)) as stream:
        if stream is not None:
            header=strict_json(stream.readline())
            require(header["schema"]=="x369.parallel-context-alignment.v1" and
                header["prepared_sha256"]==a.prepared_sha256 and
                header["source_owned_pre_target_alignment"] is True and
                isinstance(header["alignment_provenance"],str) and header["alignment_provenance"],
                "reviewed causal alignment declaration required")
            names=header["axis_names"]
            provenance=header["alignment_provenance"]
        else:
            # Positional placeholders only; no semantic axis names,
            # source attestation or authenticated evidence is invented.
            names=[f"unbound-axis-{i:02d}" for i in range(AXES)]
            provenance=None
        require(type(names) is list and len(names)==AXES and
            all(type(n) is str and n for n in names) and len(set(names))==AXES,
            "independent ordered axis names")
        out.mkdir(mode=0o700,parents=True,exist_ok=False)
        version=2 if a.transported_history else 1
        manifest=dict(p,architecture=f"parallel-panel-v{version}-w{a.width}",
            source_prepared_sha256=a.prepared_sha256,alignment_sha256=a.alignment_sha256,
            alignment_provenance=provenance,axis_names=names,
            source_admission="archival_native_context_readback" if alignment is not None else "explicit_all_missing_control",
            alignment_supplied=alignment is not None,
            pre_target_alignment_independently_proved=False,
            original_stage13_truth_interpretation_certified=False,
            creates_semantic_authority=False,world_truth_paid=False,
            evidence_ablation=a.ablate,splits={})
        for split in SPLITS:
            src=base/(split+".tokens")
            require(digest(src)==p["splits"][split]["sha256"],"original stream identity")
            transitions=0;present=0;authenticated=0;nonmissing=0
            split_alignment=hashlib.sha256()
            dst=out/(split+".tokens")
            with src.open("r",encoding="ascii") as f,dst.open("xb") as g:
                fields=f.readline().split()
                require(len(fields)==3 and fields[0]=="X369TOKENS1" and int(fields[1])==vocab,
                    "original token header")
                count=int(fields[2]);require(count==p["splits"][split]["windows"],"window count")
                carrier=f"X369PARALLEL{version}"+("M" if compact else "")
                g.write(f"{carrier} {vocab} {a.width} {count}\n".encode("ascii"))
                for row_index in range(count):
                    row=list(map(int,f.readline().split()))
                    require(row and row[0]==len(row)-1 and 2<=row[0]<=65 and
                        all(0<=t<vocab for t in row[1:]),"original token row")
                    tokens=row[1:]
                    if compact:
                        require(2<=len(tokens)<=3,"compact two-step episode scope")
                        g.write(struct.pack("<B"+"H"*len(tokens),len(tokens)-1,*tokens))
                        transitions+=len(tokens)-1
                        continue
                    parts=[str(len(tokens)-1)]
                    for step,(x,y) in enumerate(zip(tokens,tokens[1:])):
                        context=None
                        if stream is not None:
                            line=stream.readline()
                            require(bool(line),"alignment missing transition")
                            record=strict_json(line);split_alignment.update(canonical(record))
                            require(record["split"]==split and record["window"]==row_index and
                                record["step"]==step and record["prefix_sha256"]==prefix_digest(tokens[:step+1]),
                                "context prefix/window alignment")
                            require(record["available_before_target"] is True,"source cutoff declaration")
                            context=record["context"]
                        if context is None:
                            values=[MISSING]*AXES
                        else:
                            require(type(context) is dict,"context source record")
                            bound=context["bindings"]
                            require(type(bound) is list and len(bound)==AXES and
                                all(type(k) is list and len(k)==3 and all(type(x) is str for x in k) for k in bound),
                                "governed support bindings")
                            keys=[tuple(k) for k in bound]
                            require(len(set(keys))==AXES,"duplicate independent support binding")
                            v=views(context["path"],context["sha256"],context["capsule_digest"],
                                context["family"],context["query"])
                            require(all(k in v for k in keys),"support binding absent in source context")
                            values=[support_trits(v[k]) for k in keys]
                            nonmissing+=1
                        if a.ablate:values=[MISSING]*AXES
                        present+=sum(v[1] for v in values);authenticated+=sum(v[4] for v in values)
                        parts.extend([str(x),str(y)])
                        parts.extend(str(t) for v in values for t in v)
                        transitions+=1
                    g.write((" ".join(parts)+"\n").encode("ascii"))
                require(not f.read().strip(),"original stream trailing data")
            require(transitions==p["splits"][split]["transitions"] and
                digest(src)==p["splits"][split]["sha256"],"original transition coverage")
            manifest["splits"][split]=dict(p["splits"][split],sha256=digest(dst),
                original_token_stream_sha256=p["splits"][split]["sha256"],
                alignment_sha256=split_alignment.hexdigest() if stream is not None else None,context_rows=nonmissing,
                present_support_axes=present,authenticated_support_axes=authenticated)
        if stream is not None:require(not stream.read().strip(),"extra context alignment rows")
    if alignment is not None:require(digest(alignment)==a.alignment_sha256,"alignment changed during preparation")
    if compact:manifest["source_wire_format"]="X369PARALLEL2M"
    manifest["training_identity"]=hashlib.sha256(canonical(dict(
        architecture=manifest["architecture"],vocab=vocab,axis_names=names,
        tokenizer_sha256=p["tokenizer_sha256"],episode_steps=p["episode_steps"],
        train=manifest["splits"]["train"],evidence_ablation=a.ablate))).hexdigest()
    publish(out/"manifest.json",manifest)
    print(json.dumps({"prepared_sha256":digest(out/"manifest.json"),
        "training_identity":manifest["training_identity"],"splits":manifest["splits"]}))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("prepared","output"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("alignment","context-root"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--prepared-sha256",required=True)
    p.add_argument("--alignment-sha256")
    p.add_argument("--width",type=int,default=384)
    p.add_argument("--transported-history",action="store_true",help="version 2 sparse recurrent transport comparison")
    p.add_argument("--ablate",action="store_true",help="explicit matched missing-evidence comparison")
    p.add_argument("--compact-missing",action="store_true",help="lossless binary transport for two-step all-missing V2 only")
    prepare(p.parse_args())
if __name__=="__main__":main()
