"""Ordinary local corpus windows for the existing LILA next-token trainer.

No world interpretation, training, or tokenizer replacement. Reuse the
admitted local document manifest, but no trajectory or semantic labels.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import numpy as np
from scripts.x369_corpus_admission import admit, digest, require, strict_json

def windows(root, raw, tokenizer, *, length, counts, seed, gpt_format='reviewed-json', prior=None):
    root = Path(root).resolve(strict=True)
    receipt = admit(raw, root)
    require(type(length) is int and length >= 2 and set(counts) == {"train", "development", "heldout"}
            and all(type(n) is int and n >= 0 for n in counts.values())
            and counts["train"] > 0, "window contract")
    require(gpt_format in {'reviewed-json','plain-text'}, 'GPT input format')
    vocab = tokenizer.get_piece_size()
    pools = {k: [] for k in counts}
    audit = Counter()
    # One deterministic, non-overlapping partition per document. Short
    # documents are skipped instead of joining unrelated documents/padding.
    rows = sorted(strict_json(raw)["assets"], key=lambda a: a["id"])
    for a in rows:
        path = (root / a["path"]).resolve(strict=True)
        require(path.is_relative_to(root), "asset outside root")
        data = path.read_bytes()
        require(digest(data) == a["sha256"], "source changed after admission")
        text = data.decode("utf-8")
        # Reviewed chat projections store role and text parts as JSON.
        # Plain-text reviewed GPT exports can explicitly opt out of JSON.
        if a["family"] == "gpt" and gpt_format == 'reviewed-json':
            j = strict_json(data)
            require(isinstance(j, dict) and set(j) == {"role", "parts"}
                    and j["role"] in {"user", "assistant"}
                    and isinstance(j["parts"], list)
                    and all(isinstance(p, str) for p in j["parts"]), "reviewed GPT text projection")
            text = j["role"] + ":\n" + "\n".join(j["parts"])
        ids = list(tokenizer.encode(text))
        require(all(type(x) is int and 0 <= x < vocab for x in ids), "token IDs out of range")
        for start in range(0, len(ids) - length + 1, length):
            w = tuple(ids[start:start+length])
            pools[a["split"]].append((a["id"], a["family"], start, w))
        audit[(a["family"], a["split"], "documents")] += 1
        audit[(a["family"], a["split"], "tokens")] += len(ids)
        audit[(a["family"], a["split"], "unknown_tokens")] += sum(x == tokenizer.unk_id() for x in ids)
    # Tokenizer normalization can make different raw documents identical.
    # Drop exact window collisions across split pools, before sampling.
    owners = {}
    for split, pool in pools.items():
        for _, _, _, w in pool:
            owners.setdefault(w, set()).add(split)
    arrays, index, dropped = {}, {}, {}
    if prior is not None:
        p,old_arrays=prior
        require(p['length']==length and p['vocab']==vocab and p['seed']==seed and p['gpt_format']==gpt_format and
            p['known_lineage_isolation'] is True and counts['train']>p['counts']['train'] and
            all(counts[s]==p['counts'][s] for s in ('development','heldout')),
            'append requires fixed tokenization and evaluation splits, strictly larger train source')
    for i, (split, pool) in enumerate(pools.items()):
        rng = random.Random(seed + 104729*i)
        rng.shuffle(pool)
        selected, seen = [], set()
        if prior is not None:
            # Original occurrence keys, not a new shuffle's convenient prefix.
            original={(d,f,s):w for d,f,s,w in pool}
            p,old_arrays=prior
            old=old_arrays[split]
            require(old.shape==(p['counts'][split],length) and len(p['index'][split])==len(old),
                'prior window extent')
            for j,k in enumerate(p['index'][split]):
                key=(k['asset'],k['family'],k['token_start']);w=original.get(key)
                require(w is not None and tuple(map(int,old[j]))==w and len(owners[w])==1 and w not in seen,
                    'prior occurrence changed, duplicated or cross-split collision')
                selected.append((*key,w));seen.add(w)
        for doc, family, start, w in pool:
            if len(owners[w]) != 1 or w in seen:
                continue
            seen.add(w)
            if len(selected) < counts[split]:
                selected.append((doc, family, start, w))
        require(len(selected) == counts[split], "insufficient unique windows in "+split)
        arrays[split] = np.asarray([w for _,_,_,w in selected], dtype=np.int64).reshape(-1, length)
        index[split] = [{"asset":d,"family":f,"token_start":s} for d,f,s,_ in selected]
        dropped[split] = len(pool)-len(seen)
    return arrays, {"schema":"x369.local-token-windows.v1",
                    "manifest_sha256":receipt["manifest_sha256"], "seed":seed,
                    "length":length,"vocab":vocab,"counts":counts,
                    "index":index,"dropped_duplicate_or_cross_split":dropped,
                    "source_counts":[{"family":f,"split":s,"kind":k,"value":v}
                                     for (f,s,k),v in sorted(audit.items())],
                    "known_lineage_isolation":True,"unknown_near_duplicates_excluded":False,
                    "objective":"ordinary next-token prediction","world_interpretation":False,
                    "gpt_format":gpt_format}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root","manifest","tokenizer","output"):
        p.add_argument("--"+k, type=Path, required=True)
    for k in ("manifest","tokenizer"):
        p.add_argument("--"+k+"-sha256", required=True)
    p.add_argument("--length",type=int,default=128)
    p.add_argument("--vocab",type=int,default=2048)
    p.add_argument("--seed",type=int,default=41)
    p.add_argument("--gpt-format",choices=("reviewed-json","plain-text"),default="reviewed-json")
    for k,n in (("train",1024),("development",128),("heldout",256)):
        p.add_argument("--"+k+"-rows",type=int,default=n)
    p.add_argument('--prior-windows',type=Path)
    p.add_argument('--prior-provenance-sha256')
    p.add_argument('--prior-manifest',type=Path)
    a=p.parse_args()
    raw=a.manifest.read_bytes(); tok=a.tokenizer.read_bytes()
    require(digest(raw)==a.manifest_sha256 and digest(tok)==a.tokenizer_sha256,"input identity")
    import sentencepiece as spm
    tokenizer=spm.SentencePieceProcessor(model_proto=tok)
    require(tokenizer.get_piece_size()==a.vocab,"checkpoint tokenizer vocabulary")
    prior=None;append=None
    flags=(a.prior_windows,a.prior_provenance_sha256,a.prior_manifest)
    require(all(flags) or not any(flags),'explicit prior source/provenance/manifest triple')
    if all(flags):
        old_root=a.prior_windows.resolve(strict=True)
        old_raw=(old_root/'provenance.json').read_bytes();p0=strict_json(old_raw)
        require(digest(old_raw)==a.prior_provenance_sha256 and p0['schema']=='x369.local-token-windows.v1' and
            p0['tokenizer_sha256']==a.tokenizer_sha256,'prior tokenization identity')
        old_manifest=a.prior_manifest.read_bytes()
        require(digest(old_manifest)==p0['manifest_sha256'],'prior original asset manifest identity')
        # The new admitted corpus must contain the same original assets
        # and lineage. Paths may be rebased by the existing union owner.
        old_assets={x['id']:{k:v for k,v in x.items() if k!='path'} for x in strict_json(old_manifest)['assets']}
        new_assets={x['id']:{k:v for k,v in x.items() if k!='path'} for x in strict_json(raw)['assets']}
        require(all(new_assets.get(k)==v for k,v in old_assets.items()),'prior asset revision/lineage changed')
        old_arrays={}
        for split in ('train','development','heldout'):
            payload=(old_root/(split+'_ids.npy')).read_bytes()
            require(digest(payload)==p0['array_sha256'][split],'prior array identity')
            import io
            old_arrays[split]=np.load(io.BytesIO(payload),allow_pickle=False)
            require(old_arrays[split].dtype.kind in 'iu','prior token array type')
        prior=(p0,old_arrays)
        append=dict(prior_provenance_sha256=a.prior_provenance_sha256,
            prior_manifest_sha256=p0['manifest_sha256'],prior_train_rows=p0['counts']['train'],
            retained_occurrence_index=True,original_eval_arrays_unchanged=True)
    arrays,report=windows(a.root,raw,tokenizer,length=a.length,seed=a.seed,
        counts={k:getattr(a,k+"_rows") for k in ("train","development","heldout")},
        gpt_format=a.gpt_format,prior=prior)
    if append is not None:report["source_append"]=append
    a.output.mkdir(mode=0o700)
    for split,arr in arrays.items():
        path=a.output/(split+"_ids.npy")
        with path.open("xb") as f: np.save(f,arr,allow_pickle=False)
        report.setdefault("array_sha256",{})[split]=digest(path.read_bytes())
    report["tokenizer_sha256"]=a.tokenizer_sha256
    report["sentencepiece_version"]=spm.__version__
    report["numpy_version"]=np.__version__
    with (a.output/"provenance.json").open("x",encoding="utf-8") as f:
        json.dump(report,f,sort_keys=True,indent=2)

if __name__=="__main__":
    main()
