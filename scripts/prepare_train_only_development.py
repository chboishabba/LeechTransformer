"""Disjoint TRAIN-ONLY fit/development split for diagnostic student sweeps.

Consumes the existing source-audited preparation's one-row-per-distinct
document train_ids.npy. Does NOT touch, load or split heldout_ids.npy.
Preserves original train-split bytes and records row indices and SHA-256.

Do not relabel the development partition as independent final heldout.
Original source preparation: scripts/prepare_real_leech_tokens.py.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def _sha_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _sha_file(path:Path) -> str:
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1 << 20),b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_train_only_development(dataset:Path, output:Path, *,
                                  seed:int=41,development_fraction:float=.2):
    if not 0<development_fraction<.5:
        raise ValueError("development fraction must be strictly between 0 and .5")
    metadata_path=dataset/"provenance.json"
    train_path=dataset/"train_ids.npy"
    metadata=json.loads(metadata_path.read_text())
    if (metadata.get("not_random_token_smoke") is not True or
        metadata.get("real_dataset_samples") is not True or
        "duplicate text SHA256" not in metadata.get("record_separation","")):
        raise ValueError("source-audited real preparation required")
    audit=metadata.get("split_audit",{}).get("train",{})
    rows=np.load(train_path,allow_pickle=False)
    if (rows.ndim!=2 or len(rows)<10 or rows.shape[1]<2 or
        not np.issubdtype(rows.dtype,np.integer) or
        audit.get("rows")!=len(rows) or
        _sha_bytes(rows.tobytes())!=audit.get("window_array_sha256")):
        raise ValueError("source train data do not match provenance")
    # prepare_real_leech_tokens uses one distinct document per row, with
    # duplicate text hashes rejected at ingestion. This inherits that
    # SOURCE process claim; the audit lacks individual document hashes.
    count=max(2,int(round(len(rows)*development_fraction)))
    if len(rows)-count<8:
        raise ValueError("insufficient development fit rows")
    perm=np.random.default_rng(seed).permutation(len(rows))
    dev_indices=np.sort(perm[:count])
    fit_indices=np.sort(perm[count:])
    fit=rows[fit_indices].copy()
    dev=rows[dev_indices].copy()
    if set(fit_indices.tolist()) & set(dev_indices.tolist()):
        raise AssertionError("train/dev index overlap")
    if {row.tobytes() for row in fit} & {row.tobytes() for row in dev}:
        raise ValueError("train/dev token windows are duplicated")
    output.mkdir(parents=True,exist_ok=True)
    fit_path=output/"train_only_fit.npy"
    dev_path=output/"train_only_development.npy"
    if fit_path.resolve()==train_path.resolve() or dev_path.resolve()==train_path.resolve():
        raise ValueError("refuse to overwrite original full train split")
    np.save(fit_path,fit)
    np.save(dev_path,dev)
    receipt={
        "scope":"training-only development split, NOT final heldout",
        "origin_provenance_sha256":_sha_file(metadata_path),
        "origin_train_file_sha256":_sha_file(train_path),
        "origin_train_array_sha256":_sha_bytes(rows.tobytes()),
        "origin_one_distinct_document_per_row":
            "inherited from prepare_real_leech_tokens.py source sampling; not independently reconstructed from per-document identifiers",
        "seed":seed,"development_fraction":development_fraction,
        "original_train_rows":len(rows),
        "fit_rows":len(fit),"development_rows":len(dev),
        "fit_indices":fit_indices.tolist(),
        "development_indices":dev_indices.tolist(),
        "fit_array_sha256":_sha_bytes(fit.tobytes()),
        "development_array_sha256":_sha_bytes(dev.tobytes()),
        "fit_file_sha256":_sha_file(fit_path),
        "development_file_sha256":_sha_file(dev_path),
        "source":"original token IDs: no synthetic tokens; no final heldout read",
        "not_final_model_quality_evidence":True}
    (output/"train_only_dev_provenance.json").write_text(
        json.dumps(receipt,indent=2))
    return receipt



def register_legacy_tinystories(dataset,split_dir,output,*,provenance_sha256,split_sha256):
    """Reopen an EXISTING train-only split of original real TinyStories.
    No resampling, new heldout, tokenizer replacement or donor-independence
    claim. The original evaluated heldout is never opened.
    """
    dataset=Path(dataset).resolve(strict=True);split_dir=Path(split_dir).resolve(strict=True)
    mp=dataset/"provenance.json";rp=split_dir/"train_only_dev_provenance.json"
    if _sha_file(mp)!=provenance_sha256 or _sha_file(rp)!=split_sha256:
        raise ValueError("pinned original receipts required")
    m=json.loads(mp.read_bytes());r=json.loads(rp.read_bytes())
    if (m.get("source",{}).get("dataset")!="roneneldan/TinyStories"
        or m.get("source",{}).get("train_split")!="train"
        or m.get("source",{}).get("heldout_split")!="validation"
        or m.get("not_random_token_smoke") is not True or m.get("real_dataset_samples") is not True
        or "duplicate text SHA256" not in m.get("record_separation","")
        or r.get("scope")!="training-only development split, NOT final heldout"
        or r.get("origin_provenance_sha256")!=provenance_sha256
        or r.get("not_final_model_quality_evidence") is not True):
        raise ValueError("actual original TinyStories train-only source")
    vocab=m["tokenizer_vocab"];tok=m["tokenizer_sha256"];length=m["length"]
    if type(vocab)is not int or vocab<2 or type(length)is not int or length<2 or len(tok)!=64:
        raise ValueError("original tokenizer and word shape")
    src=dataset/"train_ids.npy";x=np.load(src,mmap_mode="r",allow_pickle=False)
    h=_sha_bytes(x.tobytes());audit=m["split_audit"]["train"]
    if (x.dtype!=np.int64 or x.shape!=(audit["rows"],length) or h!=audit["window_array_sha256"]
        or h!=r["origin_train_array_sha256"] or _sha_file(src)!=r["origin_train_file_sha256"]
        or len(x)!=r["original_train_rows"] or x.min()<0 or x.max()>=vocab):
        raise ValueError("original source train words")
    indices=[];arrays={}
    for side,name,key in (("train","train_only_fit.npy","fit"),("development","train_only_development.npy","development")):
        p=split_dir/name;y=np.load(p,mmap_mode="r",allow_pickle=False);j=np.asarray(r[key+"_indices"])
        if (j.ndim!=1 or not np.issubdtype(j.dtype,np.integer) or len(j)==0
            or len(j)!=r[key+"_rows"] or np.any((j<0)|(j>=len(x))) or len(np.unique(j))!=len(j)
            or y.dtype!=np.int64 or y.shape!=(len(j),length)
            or _sha_file(p)!=r[key+"_file_sha256"] or _sha_bytes(y.tobytes())!=r[key+"_array_sha256"]
            or not np.array_equal(y,x[j])):
            raise ValueError("existing split indices and bytes")
        arrays[side]=y;indices.extend(j.tolist())
    if sorted(indices)!=list(range(len(x))):
        raise ValueError("complete disjoint original training partition")
    if {w.tobytes() for w in arrays["train"]}&{w.tobytes() for w in arrays["development"]}:
        raise ValueError("exact window collision")
    output=Path(output);output.mkdir(mode=0o700,parents=True,exist_ok=False)
    report=dict(schema="x369.legacy-tinystories-windows.v1",tokenizer_sha256=tok,vocab=vocab,length=length,
        counts={k:len(v) for k,v in arrays.items()},array_sha256={},
        original_provenance_sha256=provenance_sha256,original_split_sha256=split_sha256,
        original_train_file_sha256=r["origin_train_file_sha256"],
        exact_train_development_window_isolation=True,known_lineage_isolation=False,
        original_document_identity_inherited_only=True,prior_development_exposure_unknown=True,
        donor_pretraining_overlap_unknown=True,heldout_opened=False,release_admitted=False)
    for side,y in arrays.items():
        p=output/(side+"_ids.npy")
        with p.open("xb") as f:np.save(f,y,allow_pickle=False)
        report["array_sha256"][side]=_sha_file(p)
    with (output/"provenance.json").open("x") as f:json.dump(report,f,sort_keys=True,indent=2)
    return report

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--dataset",type=Path,required=True,
                        help="saved real token-preparation directory")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--register-existing-split",type=Path)
    parser.add_argument("--provenance-sha256");parser.add_argument("--split-sha256")
    parser.add_argument("--seed",type=int,default=41)
    parser.add_argument("--development-fraction",type=float,default=.2)
    args=parser.parse_args()
    if args.register_existing_split is not None:
        report=register_legacy_tinystories(args.dataset,args.register_existing_split,args.output,
            provenance_sha256=args.provenance_sha256,split_sha256=args.split_sha256)
        print(json.dumps(report,indent=2));return
    if args.provenance_sha256 is not None or args.split_sha256 is not None:
        raise ValueError("receipt hashes require existing split")
    report=create_train_only_development(
        args.dataset,args.output,seed=args.seed,
        development_fraction=args.development_fraction)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
