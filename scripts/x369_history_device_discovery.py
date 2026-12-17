"""Exact weighted device fitting, discovery and confirmation bridge, no device creation here.

The existing supervisor owns device creation, fence, observer, display
continuity and publication. Native commit verifies the complete actual
score table before a new checkpoint is accepted.
"""
from pathlib import Path
from types import SimpleNamespace
import json, subprocess
from scripts.x369_native_corpus_run import require, digest

LIMITS=("64000000","16000000000","24")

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

def reopen_predecessor(a,binary,m,cp):
    # Source successor must independently reopen the actual old model
    # on its frozen development receiver before a new plan is emitted.
    from scripts.x369_native_corpus_run import verified
    from scripts.x369_discovery_generation import parent_native_identity
    import hashlib
    parent=verified(a.weld_qualification/"receipt.json",a.weld_qualification_sha256)
    old_core,_=parent_native_identity(a,parent)
    if old_core!=a.core_head:
        original=subprocess.check_output([str(binary),"history-weld-reopen","-",
            str(a.weld_parent_prepared/"development.tokens"),m["extension"]["parent_training_identity"],
            str(cp),*LIMITS],timeout=300)
        require(hashlib.sha256(original).hexdigest()==parent["stdout_sha256"],
                "streamed core exact predecessor development replay")

def plan(a,binary,m,stream,cp,path):
    if extension(a):
        reopen_predecessor(a,binary,m,cp)
        cmd=[binary,"history-local-discovery-plan",cp.with_suffix(".credit"),cp,stream,
            m["extension"]["parent_training_identity"],path,*LIMITS]
    else:
        from scripts.x369_native_corpus_run import verified
        root=a.weld_qualification.resolve(strict=True)
        q=verified(root/"receipt.json",a.weld_qualification_sha256)
        require(q["discovery_plan"].get("filename")=="discovery-plan.bin",
            "legacy JSON discovery qualification: requalify with the packed native producer")
        source=root/"discovery-plan.bin"
        require(digest(source)==q["discovery_plan"]["sha256"],"exact qualified discovery packet")
        raw=source.read_bytes()
        require(raw.startswith(b"X369DP01"),"qualified packed discovery magic")
        with path.open("xb") as f:f.write(raw)
        return raw
    subprocess.run(list(map(str,cmd)),check=True,timeout=300)
    return path.read_bytes()

def stream_audit(path,m):
    rows=[]
    with path.open() as f:
        for line in f:
            try:q=json.loads(line)
            except json.JSONDecodeError:continue
            if isinstance(q,dict) and q.get("schema")=="x369.stream-credit-audit.v1":rows.append(q)
    require(len(rows)==1,"exact streamed native audit")
    q=rows[0]
    keys=("retained_mass","retained_distinct","delta_mass","affected_old_distinct","affected_new_distinct","active_cells","active_work","cumulative_mass")
    require(all(type(q.get(k)) is int and q[k]>=0 for k in keys),"streamed audit integer extents")
    require(q["delta_mass"]==m["extension"]["new_transitions"] and
        q["retained_mass"]+q["delta_mass"]==q["cumulative_mass"]==m["splits"]["train"]["transitions"] and
        q["affected_old_distinct"]<=q["retained_distinct"] and
        q["affected_new_distinct"]>=q["affected_old_distinct"] and
        0<q["active_cells"]<=64_000_000 and 0<q["active_work"]<=64_000_000*4096,"streamed native mass and active budget")
    return q

def commit(a,binary,m,stream,cp,table,out,*,source_reopen=None):
    dev=a.generation_prepared/"development.tokens";target=out/"weld-model.x369"
    if extension(a):
        cmd=[binary,"history-local-discovery-commit",cp.with_suffix(".credit"),cp,stream,dev,
            m["extension"]["parent_training_identity"],m["training_identity"],table,target,*LIMITS]
    else:
        cmd=[binary,"history-discovery-commit",stream,dev,m["training_identity"],table,target,*LIMITS]
    with (out/"discovery-quality.jsonl").open("xb") as f,(out/"discovery-commit.stderr").open("xb") as err:
        subprocess.run(list(map(str,cmd)),stdout=f,stderr=err,check=True,timeout=300)
    r=json.loads((out/"discovery-quality.jsonl").read_text())
    require(r["schema"]=="x369.history-weld-quality.v1" and r["tokens"]==r["packed_ft_parity_tokens"]==
        m["splits"]["development"]["transitions"],"actual native discovery quality parity")
    if not extension(a):
        require(digest(target)==digest(cp) and digest(target.with_suffix(".credit"))==digest(cp.with_suffix(".credit")),
            "fixed-source device commit differs from qualified host model")
    m2,stream2,cp2=source(a) if source_reopen is None else source_reopen()
    require(m2==m and stream2==stream and cp2==cp,"discovery source changed")
    from scripts.x369_discovery_generation import STREAMED_CORES
    audit={"stream_credit_audit":stream_audit(out/"discovery-commit.stderr",m)} if extension(a) and a.core_head in STREAMED_CORES else {}
    return dict(model_sha256=digest(target),credit_sha256=digest(target.with_suffix(".credit")),
        stdout_sha256=digest(out/"discovery-quality.jsonl"),full_score_parity=True,
        counts_as_new_training=extension(a),new_transitions=m["extension"]["new_transitions"] if extension(a) else 0,
        new_asset_groups=m["extension"]["new_asset_groups"] if extension(a) else 0,**audit)

# A registered native preview is kept apart from GPU inputs. Only an
# exact actual transcript permits publication of the corresponding state.
SEALED_FILES=("weld-model.x369","weld-model.credit","discovery-quality.jsonl","discovery-commit.stderr")

def seal(binary,m,delta,dev,cp,old_id,out):
    import time
    start=time.perf_counter()
    out.mkdir()
    packet=out/"dispatch.bin"
    table=out/"expected-table.u32"
    with (out/SEALED_FILES[2]).open("xb") as stdout,(out/SEALED_FILES[3]).open("xb") as stderr:
        subprocess.run(list(map(str,[binary,"history-local-discovery-seal",cp.with_suffix(".credit"),
            cp,delta,dev,old_id,m["training_identity"],packet,out/SEALED_FILES[0],*LIMITS,table])),
            check=True,stdout=stdout,stderr=stderr,timeout=600)
    verify_quality(out,m)
    raw=packet.read_bytes()
    require(raw.startswith(b"X369DP01"),"packed discovery required")
    packet.unlink()
    import hashlib
    rec=dict(packet_sha256=hashlib.sha256(raw).hexdigest(),training_identity=m["training_identity"],
        old_id=old_id,prior_model=digest(cp),prior_credit=digest(cp.with_suffix(".credit")),
        delta=digest(delta),dev=digest(dev),expected_table_sha256=digest(table),
        model_sha256=digest(out/SEALED_FILES[0]),credit_sha256=digest(out/SEALED_FILES[1]),
        stdout_sha256=digest(out/SEALED_FILES[2]),stderr_sha256=digest(out/SEALED_FILES[3]),
        preview_seconds=time.perf_counter()-start)
    table.unlink()
    return rec,raw

def verify_quality(root,m):
    q=json.loads((root/SEALED_FILES[2]).read_bytes())
    require(q["schema"]=="x369.history-weld-quality.v1" and q["tokens"]==q["packed_ft_parity_tokens"]==
        m["splits"]["development"]["transitions"],"sealed preview development parity")
    return stream_audit(root/SEALED_FILES[3],m)

def commit_sealed(a,m,stream,cp,table,out,root,record,extent,source_reopen=None):
    import os,shutil
    keys=("model_sha256","credit_sha256","stdout_sha256","stderr_sha256")
    require(record["training_identity"]==m["training_identity"] and
        record["old_id"]==m["extension"]["parent_training_identity"] and
        record["delta"]==m["extension"]["delta_sha256"]==digest(stream) and
        record["dev"]==m["splits"]["development"]["sha256"]==digest(a.generation_prepared/"development.tokens") and
        record["prior_model"]==digest(cp) and record["prior_credit"]==digest(cp.with_suffix(".credit")) and
        record["packet_sha256"]==extent["packet_sha256"] and
        table.stat().st_size==12*(extent["candidate_count"]+int(extent["decision_rows"]>0)) and
        digest(table)==record["expected_table_sha256"],"sealed native inputs or actual device transcript changed")
    require((source_reopen or (lambda:source(a)))()==(m,stream,cp),"changed source before sealed publication")
    for name,key in zip(SEALED_FILES,keys):
        src=root/name
        require(not src.is_symlink() and digest(src)==record[key],"changed sealed preview")
    for name,key in zip(SEALED_FILES,keys):
        with (root/name).open("rb") as src,(out/name).open("xb") as dst:
            shutil.copyfileobj(src,dst,1<<20)
            dst.flush()
            os.fsync(dst.fileno())
        require(digest(out/name)==record[key],"changed sealed publication")
    return dict(model_sha256=record["model_sha256"],credit_sha256=record["credit_sha256"],
        stdout_sha256=record["stdout_sha256"],full_score_parity=True,commit_mode="sealed_native_transcript",
        counts_as_new_training=True,new_transitions=m["extension"]["new_transitions"],
        new_asset_groups=m["extension"]["new_asset_groups"],stream_credit_audit=verify_quality(out,m))

def publish_timing(a,display):
    """Measure the entire observed interval, including registration and publication."""
    import time
    from scripts import x369_device_lease as lease
    root=a.output
    chain="chain" in display
    roots=[root/"acquisition-1",root/"acquisition-2"] if chain else [root]
    reports=[]
    for path in roots:
        receipt=json.loads((path/"receipt.json").read_bytes())
        diagnostic=path/"history-discovery-diagnostic.json"
        require(receipt["status"]=="PASS_DEVICE_HISTORY_DISCOVERY" and
                receipt["counts_as_new_training"] is True and digest(diagnostic)==receipt["diagnostic_sha256"],
                "published discovery timing source")
        reports.append(json.loads(diagnostic.read_bytes()))
    end=time.monotonic_ns()
    start=display["registration_start_ns"]
    require(type(start) is int and 0<start<=display["captured_monotonic_ns"]<end,"discovery clock order")
    elapsed=(end-start)/1e9
    targets=sum(q["new_transitions"] for q in reports)
    totals={k:sum(q[k] for q in reports) for k in ("host_upload_copy_bytes","host_readback_copy_bytes",
            "discovery_workspace_builds","discovery_full_table_readbacks","submit_to_fence_ms","submissions")}
    lease.write_atomic(root/"discovery-wall.json",dict(schema="x369.discovery-wall.v1",
        candidate_sha256=a.display_candidate_sha256,boot_id=display["boot_id"],
        start_monotonic_ns=start,end_monotonic_ns=end,wall_seconds=elapsed,
        new_target_transitions=targets,transitions_per_wall_second=targets/elapsed,
        registration_seconds=(display["captured_monotonic_ns"]-start)/1e9,
        campaign_target_per_second=700_000,campaign_qualified=False,**totals))
