"""Seeded local formal completion tasks; private reference answers.

No semantic annotation, kernel acceptance, or automatic execution of generated
code. Public prefix/suffix are an explicit infilling prompt, not a causal
next-token training objective. Original proof policy remains independent.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
from scripts.x369_corpus_admission import admit, digest, require, strict_json, text_id
from scripts.x369_formal_source_spans import reopen_span

def canonical(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),
                      allow_nan=False).encode("utf-8")

def make_tasks(root,manifest,spec,seed):
    root=Path(root).resolve(strict=True)
    inv=admit(manifest,root)
    assets={a["id"]:a for a in strict_json(manifest)["assets"]}
    s=strict_json(spec)
    require(isinstance(s,dict) and set(s)=={"schema","manifest_sha256","selections"}
            and s["schema"]=="x369.mask-selections.v1" and
            s["manifest_sha256"]==inv["manifest_sha256"] and
            isinstance(s["selections"],list) and s["selections"],"mask selection identity")
    public=[]; private=[]; seen=set()
    for v in sorted(s["selections"],key=lambda x:x["id"]):
        require(isinstance(v,dict) and set(v)=={"id","asset","start","end","span_sha256","mode","chars"}
                and all(text_id(v[k]) for k in ("id","asset","span_sha256"))
                and v["id"] not in seen and v["asset"] in assets,"mask selection fields")
        seen.add(v["id"]);a=assets[v["asset"]]
        require(a["family"] in {"agda","lean"},"formal source only")
        path=(root/a["path"]).resolve(strict=True)
        require(path.is_relative_to(root),"source outside root")
        raw=path.read_bytes()
        require(digest(raw)==a["sha256"],"source byte mismatch")
        left,span,right=reopen_span(raw,v["start"],v["end"])
        require(digest(span)==v["span_sha256"],"selected span mismatch")
        if v["mode"]=="random-span":
            text=span.decode("utf-8");n=v["chars"]
            require(type(n) is int and 0<n<=len(text),"invalid mask length")
            rng=random.Random(int(digest(canonical([seed,v["id"]])),16))
            i=rng.randrange(len(text)-n+1)
            left+=text[:i].encode();right=text[i+n:].encode()+right;span=text[i:i+n].encode()
        else:
            require(v["mode"]=="proof-body" and v["chars"] is None,"unknown mask mode")
        require(left+span+right==raw,"original reconstruction")
        task=dict(id=v["id"],family=a["family"],split=a["split"],mode=v["mode"],
                  prefix=left.decode("utf-8"),suffix=right.decode("utf-8"))
        public.append(task)
        private.append(dict(id=v["id"],task_sha256=digest(canonical(task)),asset=a["id"],
                  revision=a["revision"],source_sha256=a["sha256"],target=span.decode("utf-8"),
                  original_target_in_visible_context=span in left or span in right,
                  kernel_acceptance=False))
    prompts={"schema":"x369.formal-completion-prompts.v1","tasks":public}
    key={"schema":"x369.formal-completion-private.v1","manifest_sha256":digest(manifest),
         "spec_sha256":digest(spec),"seed":seed,"prompts_sha256":digest(canonical(prompts)),
         "references":private}
    return prompts,key

def candidate_source(task,reference,answer):
    require(task["id"]==reference["id"] and digest(canonical(task))==reference["task_sha256"],
            "task/reference mismatch")
    require(isinstance(answer,str),"text answer required")
    baseline=(task["prefix"]+reference["target"]+task["suffix"]).encode()
    require(digest(baseline)==reference["source_sha256"],"reference reconstruction mismatch")
    raw=(task["prefix"]+answer+task["suffix"]).encode()
    return raw,dict(id=task["id"],exact_match=answer==reference["target"],
                    candidate_sha256=digest(raw),original_reopened=True,
                    kernel_acceptance=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","manifest","spec","output"):
        p.add_argument("--"+k,type=Path,required=True)
    for k in ("manifest","spec"):
        p.add_argument("--"+k+"-sha256",required=True)
    p.add_argument("--seed",type=int,default=41)
    a=p.parse_args()
    m,s=a.manifest.read_bytes(),a.spec.read_bytes()
    require(digest(m)==a.manifest_sha256 and digest(s)==a.spec_sha256,"input identity")
    prompts,key=make_tasks(a.root,m,s,a.seed)
    a.output.mkdir(mode=0o700)
    for name,obj in (("prompts.json",prompts),("PRIVATE-reference.json",key)):
        with (a.output/name).open("xb") as f:f.write(canonical(obj))
    # Keep the private reference out of all trainer/model input.
if __name__=="__main__":main()
