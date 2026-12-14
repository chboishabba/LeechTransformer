"""Exact weighted device fitting, discovery and confirmation bridge, no device creation here.

The existing supervisor owns device creation, fence, observer, display
continuity and publication. Native commit verifies the complete actual
score table before a new checkpoint is accepted.
"""
from pathlib import Path
from types import SimpleNamespace
import json, subprocess
from scripts.x369_native_corpus_run import require, digest

LIMITS=("10000000","1000000000","24")

def requested(a):return getattr(a,"weld_discovery",False) is True

def extension(a):return getattr(a,"weld_parent_prepared",None) is not None

def source(a):
    from scripts.x369_history_extension import admit_extension
    from scripts.x369_resident_supervised_acceptance import weld_source
    if not extension(a):return weld_source(a)
    v=SimpleNamespace(core=a.core,core_head=a.core_head,preflight=a.preflight,preflight_sha256=a.preflight_sha256,
        prepared=a.generation_prepared,prepared_sha256=a.generation_prepared_sha256,
        parent_prepared=a.weld_parent_prepared,prior=a.weld_qualification,prior_sha256=a.weld_qualification_sha256)
    p,b,prepared,g,e,parent,r,model,credit,delta,dev=admit_extension(v)
    cp=a.generation_checkpoint.resolve(strict=True)
    require(cp==model.resolve(strict=True) and cp.with_suffix(".credit")==credit.resolve(strict=True) and
        digest(cp)==a.generation_checkpoint_sha256,"exact prior model for device continuation")
    return p,delta,cp

def scope(a,m,cp):
    return dict(minutes=0,kind="history-discovery",qualification_sha256=a.weld_qualification_sha256,
        checkpoint_sha256=digest(cp),credit_sha256=digest(cp.with_suffix(".credit")),
        counts_as_new_training=extension(a),training_identity=m["training_identity"],
        delta_sha256=m["extension"]["delta_sha256"] if extension(a) else None)

def plan(a,binary,m,stream,cp,path):
    if extension(a):
        cmd=[binary,"history-local-discovery-plan",cp.with_suffix(".credit"),cp,stream,
            m["extension"]["parent_training_identity"],path,*LIMITS]
    else:
        from scripts.x369_native_corpus_run import verified
        root=a.weld_qualification.resolve(strict=True)
        q=verified(root/"receipt.json",a.weld_qualification_sha256)
        source=root/"discovery-plan.json"
        require(digest(source)==q["discovery_plan"]["sha256"],"exact qualified discovery packet")
        raw=source.read_bytes()
        with path.open("xb") as f:f.write(raw)
        return raw
    subprocess.run(list(map(str,cmd)),check=True,timeout=75)
    return path.read_bytes()

def commit(a,binary,m,stream,cp,table,out):
    dev=a.generation_prepared/"development.tokens";target=out/"weld-model.x369"
    if extension(a):
        cmd=[binary,"history-local-discovery-commit",cp.with_suffix(".credit"),cp,stream,dev,
            m["extension"]["parent_training_identity"],m["training_identity"],table,target,*LIMITS]
    else:
        cmd=[binary,"history-discovery-commit",stream,dev,m["training_identity"],table,target,*LIMITS]
    with (out/"discovery-quality.jsonl").open("xb") as f,(out/"discovery-commit.stderr").open("xb") as err:
        subprocess.run(list(map(str,cmd)),stdout=f,stderr=err,check=True,timeout=75)
    r=json.loads((out/"discovery-quality.jsonl").read_text())
    require(r["schema"]=="x369.history-weld-quality.v1" and r["tokens"]==r["packed_ft_parity_tokens"]==
        m["splits"]["development"]["transitions"],"actual native discovery quality parity")
    if not extension(a):
        require(digest(target)==digest(cp) and digest(target.with_suffix(".credit"))==digest(cp.with_suffix(".credit")),
            "fixed-source device commit differs from qualified host model")
    m2,stream2,cp2=source(a)
    require(m2==m and stream2==stream and cp2==cp,"discovery source changed")
    return dict(model_sha256=digest(target),credit_sha256=digest(target.with_suffix(".credit")),
        stdout_sha256=digest(out/"discovery-quality.jsonl"),full_score_parity=True,
        counts_as_new_training=extension(a),new_transitions=m["extension"]["new_transitions"] if extension(a) else 0,
        new_asset_groups=m["extension"]["new_asset_groups"] if extension(a) else 0)
