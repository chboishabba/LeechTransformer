"""Two exact disjoint acquisitions in one independently observed workspace.

Host previews seal future packet identities and a separate exact native
oracle. Actual device tables must equal that oracle byte for byte before
publishing the next checkpoint. No oracle data enters a dispatch.
Only the terminal independently observed receipt can admit new GPU work.
"""
import hashlib,json,os,shutil,struct,subprocess,time
from pathlib import Path
from types import SimpleNamespace
from scripts.x369_packed_display_plan import require,sha
from scripts import x369_history_device_discovery as owner
from scripts.x369_discovery_generation import CHAIN_CORE,training_completion
from scripts.x369_history_extension import validate_source_union

def requested(a):return getattr(a,"weld_next_prepared",None) is not None

def source(a,m,*,admission=True):
    p=a.weld_next_prepared.resolve(strict=True)
    from scripts.x369_native_corpus_run import verified
    n=verified(p/"manifest.json",a.weld_next_prepared_sha256)
    if admission:
        delta,dev=validate_source_union(p,n,a.generation_prepared,m,a.core_head,m.get("window_index"))
    else:
        # Registration already proved the union. Reopen all immutable
        # bytes rather than rebuilding its normalized-key relation.
        parent=a.generation_prepared
        require(verified(parent/"manifest.json",a.generation_prepared_sha256)==m and
            n["extension"]["parent_prepared_sha256"]==a.generation_prepared_sha256 and
            n["extension"]["parent_training_identity"]==m["training_identity"],
            "exact registered source union identity")
        for root,manifest in ((parent,m),(p,n)):
            for split in ("train","development","heldout"):
                require(sha(root/(split+".tokens"))==manifest["splits"][split]["sha256"],"registered source bytes")
            if "asset_ledger_sha256" in manifest:require(sha(root/"asset-ledger.json")==manifest["asset_ledger_sha256"],"registered source assets")
            if "window_index" in manifest:
                from scripts.x369_history_extension import INDEX_NAME
                require(sha(root/INDEX_NAME)==manifest["window_index"]["sha256"],"registered source index")
        delta=p/"delta.tokens";dev=p/"development.tokens"
        require(sha(delta)==n["extension"]["delta_sha256"],"registered delta bytes")
    return n,delta,dev

CACHE_NAME="weld-model.features"
INDEX_NAME="weld-model.index"

def feature_audit(path):
    found=[];event=[];index=[]
    for line in path.read_text().splitlines():
        try:q=json.loads(line)
        except json.JSONDecodeError:continue
        if not isinstance(q,dict):continue
        if q.get("schema")=="x369.feature-cache-audit.v1":found.append(q)
        elif q.get("schema")=="x369.event-cache-audit.v1":event.append(q)
        elif q.get("schema")=="x369.credit-index-use.v1":index.append(q)
    require(len(found)==1 and len(event)==1 and len(index)==1,"one exact native history/event/index audit")
    q=found[0];e=event[0]
    fields=("hits","misses","reused_rows","delta_rows","rebuilt_rows","retained_cells","dropped","capacity")
    fields2=("fit_hits","discovery_hits","confirmation_hits","fit_misses","discovery_misses","confirmation_misses","suffix_rebases","reused_rows")
    require(all(type(q.get(k)) is int and q[k]>=0 for k in fields) and
        all(type(e.get(k)) is int and e[k]>=0 for k in fields2) and
        q["retained_cells"]<=q["capacity"]<=250000 and
        sum(e[k] for k in fields2[:3])<=q["hits"] and
        sum(e[k] for k in fields2[3:6])<=q["misses"] and
        e["suffix_rebases"]<=sum(e[k] for k in fields2[3:6]) and e["reused_rows"]<=q["reused_rows"],
        "bounded native feature and event cache audit")
    i=index[0]
    require(set(i)=={"schema","indexed","retained_distinct","affected_old_distinct"} and
        type(i["indexed"]) is bool and type(i["retained_distinct"]) is int and i["retained_distinct"]>0 and
        type(i["affected_old_distinct"]) is int and 0<=i["affected_old_distinct"]<=i["retained_distinct"],
        "bounded reverse index audit")
    return {**q,"event":e,"credit_index":i}

def prior_cache(a,cp):
    from scripts.x369_native_corpus_run import verified
    r=verified(a.weld_qualification/"receipt.json",a.weld_qualification_sha256)
    index=cp.parent/INDEX_NAME;index_pin=r.get("credit_index_sha256")
    require((index_pin is None and not index.exists()) or
        (index_pin is not None and index.is_file() and sha(index)==index_pin),
        "observed prior reverse-index presence and identity")
    pin=r.get("feature_cache_sha256")
    if pin is None:
        # A historical checkpoint may predate the cache. Never silently
        # reuse a sidecar whose bytes are not in its actual receipt.
        return None
    p=cp.parent/CACHE_NAME
    require(sha(p)==pin,"observed prior feature cache identity")
    return p

def sealed_decisions(table,out):
    raw=table.read_bytes()
    require(len(raw)>=24 and len(raw)%12==0,"sealed decision transcript extent")
    magic,scores,decisions=struct.unpack("<III",raw[:12])
    require(magic==0x58334450 and scores>0 and decisions>0 and
        len(raw)==12*(1+scores+decisions),"sealed decision transcript header")
    data=raw[12*(1+scores):]
    require(len(data)==12*decisions,"sealed decision suffix coverage")
    with out.open("xb") as f:f.write(data);f.flush();os.fsync(f.fileno())
    return scores,decisions

def preview(binary,m,delta,dev,cp,old_id,out,cache=None):
    out.mkdir()
    target=out/"weld-model.x369";packet=out/"dispatch.json"
    started=time.perf_counter()
    transcript=out/"expected-table.u32"
    report=out/"discovery-quality.jsonl";stderr=out/"discovery-commit.stderr"
    with report.open("xb") as f,stderr.open("xb") as err:
        subprocess.run(list(map(str,[binary,"history-local-discovery-seal-cached",cp.with_suffix(".credit"),
            cp,delta,dev,old_id,m["training_identity"],packet,target,*owner.LIMITS,transcript,
            cache if cache is not None else "-",out/CACHE_NAME])),
            stdout=f,stderr=err,check=True,timeout=90)
    q=json.loads(report.read_bytes())
    require(q["schema"]=="x369.history-weld-quality.v1" and q["tokens"]==q["packed_ft_parity_tokens"]==
        m["splits"]["development"]["transitions"],"native preview reopen parity")
    audit=owner.stream_audit(stderr,m)
    feature=feature_audit(stderr)
    score_rows,decision_rows=sealed_decisions(transcript,out/"expected-decisions.u32")
    return dict(feature_cache_sha256=sha(out/CACHE_NAME),feature_cache_audit=feature,
        credit_index_sha256=sha(out/INDEX_NAME),credit_index_use=feature["credit_index"],
        expected_decisions_sha256=sha(out/"expected-decisions.u32"),
        expected_score_rows=score_rows,expected_decision_rows=decision_rows,
        input_feature_cache_sha256=None if cache is None else sha(cache),packet_sha256=sha(packet),model_sha256=sha(target),credit_sha256=sha(target.with_suffix(".credit")),
        stdout_sha256=sha(report),stderr_sha256=sha(stderr),expected_table_sha256=sha(transcript),
        input_model_sha256=sha(cp),input_credit_sha256=sha(cp.with_suffix(".credit")),
        input_delta_sha256=sha(delta),input_dev_sha256=sha(dev),
        stream_credit_audit=audit,preview_seconds=time.perf_counter()-started)

def describe(a,m,n,first,second):
    return dict(schema="x369.two-acquisition-workspace.v1",next_prepared=str(a.weld_next_prepared),
        next_prepared_sha256=a.weld_next_prepared_sha256,first_training_identity=m["training_identity"],
        next_training_identity=n["training_identity"],next_delta_sha256=n["extension"]["delta_sha256"],
        new_transitions=[m["extension"]["new_transitions"],n["extension"]["new_transitions"]],
        new_asset_groups=[m["extension"]["new_asset_groups"],n["extension"]["new_asset_groups"]],
        previews=[first,second])

def register(a,binary,m,delta,cp,tmp):
    require(a.core_head==CHAIN_CORE and owner.extension(a) and a.weld_reuse_workspace,
        "exact chained native successor and disjoint extension")
    n,delta2,dev2=source(a,m)
    # The native preview calls exactly the same scan/record receiver as
    # the old redundant plan. Preserve cross-core checkpoint replay,
    # generate the first packet once, and still verify every actual GPU row.
    owner.verify_predecessor(a,binary,m,cp)
    old_cache=prior_cache(a,cp)
    old_pin=None if old_cache is None else sha(old_cache)
    first=preview(binary,m,delta,a.generation_prepared/"development.tokens",cp,
        m["extension"]["parent_training_identity"],tmp/"first",old_cache)
    require(prior_cache(a,cp)==old_cache and first["input_feature_cache_sha256"]==old_pin,
        "authenticated previous feature credit unchanged during planning")
    original=(tmp/"first"/"dispatch.json").read_bytes()
    require(hashlib.sha256(original).hexdigest()==first["packet_sha256"],"first native preview packet identity")
    second=preview(binary,n,delta2,dev2,tmp/"first"/"weld-model.x369",m["training_identity"],tmp/"second",tmp/"first"/CACHE_NAME)
    return describe(a,m,n,first,second),original,(tmp/"second"/"dispatch.json").read_bytes()

def packets(a,p,m,packet_module,first_raw,second_raw):
    n,_,_=source(a,m,admission=False)
    c=p["chain"];first,second=c["previews"]
    require(c==describe(a,m,n,first,second) and
        all(type(x["preview_seconds"]) in (int,float) and 0<x["preview_seconds"]<=90 for x in (first,second)) and
        hashlib.sha256(first_raw).hexdigest()==p["packet_sha256"]==first["packet_sha256"] and
        hashlib.sha256(second_raw).hexdigest()==second["packet_sha256"],"sealed chained preview and source extent")
    stages=[packet_module.history_discovery_shards(json.loads(raw)) for raw in (first_raw,second_raw)]
    require(all(extent["candidate_count"]>0 for _,extent in stages),"nonempty actual acquisitions")
    root=(a.display_candidate.parent if getattr(a,"display_candidate",None) is not None else a.output)/"preview"
    for directory,expected,(_,extent),manifest in zip(("first","second"),(first,second),stages,(m,n)):
        verify_preview(root/directory,expected,extent,manifest)
    require(second["input_model_sha256"]==first["model_sha256"] and second["input_credit_sha256"]==first["credit_sha256"] and
        second["input_feature_cache_sha256"]==first["feature_cache_sha256"],
        "sealed second native input identity")
    cap=packet_module.discovery_workspace_capacity(shard["packet"] for shards,_ in stages for shard,_ in shards)
    return n,stages,list(cap)

PREVIEW_FILES={"dispatch.json":"packet_sha256","weld-model.x369":"model_sha256",
    "weld-model.credit":"credit_sha256","discovery-quality.jsonl":"stdout_sha256",
    "discovery-commit.stderr":"stderr_sha256","expected-table.u32":"expected_table_sha256",
    "expected-decisions.u32":"expected_decisions_sha256",CACHE_NAME:"feature_cache_sha256",
    INDEX_NAME:"credit_index_sha256"}

def verify_preview(root,p,extent,m):
    require(all(sha(root/name)==p[key] for name,key in PREVIEW_FILES.items()),"immutable native preview bytes")
    require((root/"expected-table.u32").stat().st_size==12*(extent["candidate_count"]+int(extent["decision_rows"]>0)) and
        extent["decision_rows"]>0 and
        (root/"expected-decisions.u32").stat().st_size==12*extent["decision_rows"] and
        p["expected_score_rows"]==extent["score_rows"] and p["expected_decision_rows"]==extent["decision_rows"] and
        owner.stream_audit(root/"discovery-commit.stderr",m)==p["stream_credit_audit"] and
        feature_audit(root/"discovery-commit.stderr")==p["feature_cache_audit"],
        "complete sealed transcript and original audit")

def commit_sealed(a,binary,m,stream,cp,decisions,out,root,expected,extent,reopen):
    verify_preview(root,expected,extent,m)
    dev=a.generation_prepared/"development.tokens"
    require(sha(cp)==expected["input_model_sha256"] and sha(cp.with_suffix(".credit"))==expected["input_credit_sha256"] and
        sha(stream)==expected["input_delta_sha256"] and sha(dev)==expected["input_dev_sha256"],"actual staged checkpoint/source binding")
    cache=cp.parent/CACHE_NAME
    require(expected["input_feature_cache_sha256"] is None or
        sha(cache)==expected["input_feature_cache_sha256"],"actual prior feature cache")
    # Ordinary candidate scores never leave the device. Every nonlinear
    # decision that can alter the checkpoint must equal the independently
    # sealed native suffix before publication.
    raw=subprocess.check_output([str(binary),"history-discovery-verify-decisions",
        str(root/"expected-table.u32"),str(decisions)],timeout=90)
    verified=json.loads(raw)
    require(verified==dict(schema="x369.sealed-device-decisions.v1",
        decision_rows=extent["decision_rows"],bytes=12*extent["decision_rows"],terminal_decision_parity=True) and
        sha(decisions)==expected["expected_decisions_sha256"],
        "exact actual terminal device decisions")
    m2,s2,cp2=reopen()
    require((m2,s2,cp2)==(m,stream,cp),"actual source changed")
    # Deterministic replay of the same scores selects the same model.
    # Publish the already reopened native model and canonical credit,
    # only after complete actual device parity and source revalidation.
    for name in ("weld-model.x369","weld-model.credit","discovery-quality.jsonl","discovery-commit.stderr",CACHE_NAME,INDEX_NAME):
        with (root/name).open("rb") as f,(out/name).open("xb") as dst:
            shutil.copyfileobj(f,dst,1<<20);dst.flush();os.fsync(dst.fileno())
        require(sha(out/name)==expected[PREVIEW_FILES[name]],"exact verified native publication")
    with (out/"sealed-device-decisions.json").open("xb") as f:f.write(raw);f.flush();os.fsync(f.fileno())
    require(sha(cp)==expected["input_model_sha256"] and sha(cp.with_suffix(".credit"))==expected["input_credit_sha256"] and
        sha(stream)==expected["input_delta_sha256"] and sha(dev)==expected["input_dev_sha256"],"actual source changed during publication")
    require(expected["input_feature_cache_sha256"] is None or sha(cache)==expected["input_feature_cache_sha256"],
        "prior feature credit changed during publication")
    return dict(model_sha256=expected["model_sha256"],credit_sha256=expected["credit_sha256"],
        stdout_sha256=expected["stdout_sha256"],full_score_parity=False,terminal_decision_parity=True,
        device_evidence_sha256=sha(decisions),device_evidence_kind="terminal-decisions",
        counts_as_new_training=True,
        new_transitions=m["extension"]["new_transitions"],new_asset_groups=m["extension"]["new_asset_groups"],
        stream_credit_audit=expected["stream_credit_audit"],feature_cache_sha256=expected["feature_cache_sha256"],
        feature_cache_audit=expected["feature_cache_audit"],credit_index_sha256=expected["credit_index_sha256"],
        credit_index_use=expected["credit_index_use"],commit_mode="sealed_terminal_decisions",
        sealed_device_decisions_sha256=sha(out/"sealed-device-decisions.json"))

def stage_args(a,out,cp,*,second=False,prior_pin=None):
    v=SimpleNamespace(**vars(a))
    v.output=out
    if second:
        v.weld_parent_prepared=a.generation_prepared
        v.generation_prepared=a.weld_next_prepared
        v.generation_prepared_sha256=a.weld_next_prepared_sha256
        v.generation_checkpoint=cp;v.generation_checkpoint_sha256=sha(cp)
        v.weld_qualification=cp.parent;v.weld_qualification_sha256=prior_pin
        v.weld_generation_prior=None;v.weld_generation_prior_sha256=None
    v.weld_next_prepared=None;v.weld_next_prepared_sha256=None
    return v

def run_acquisition(resident,create,shards,extent,stage):
    import numpy as np
    score_rows=extent["score_rows"];decision_rows=extent["decision_rows"]
    require(decision_rows>0,"chained learning requires terminal decision evidence")
    values=np.empty((decision_rows,3),dtype="<u4")
    counters=dict(submissions=0,fence_waits=0,discovery_workspace_builds=0,
        discovery_full_table_readbacks=0,discovery_terminal_decision_readbacks=0,
        host_upload_copy_bytes=0,host_readback_copy_bytes=0,
        allocated_payload_bytes=0,submit_to_fence_ms=0.,wall_ms=0.)
    for shard,e in shards:
        fresh=resident is None
        if fresh:
            stage("resident_x369_build");resident=create(shard["packet"])
            stage("resident_x369_submit_retire");part=resident.run()
        else:
            stage("resident_x369_submit_retire");part=resident.run_next_discovery(shard["packet"])
        y=part["outputs"];h=part["histories"];n=e["score_rows"];m=e["decision_rows"]
        require(m>0 and len(y)==1 and not h and y[0].shape==(m,3) and
            part["submissions"]==e["discovery_pages"]==part["fence_waits"] and
            part["discovery_workspace_builds"]==int(fresh) and
            part["discovery_full_table_readbacks"]==0 and
            part["discovery_terminal_decision_readbacks"]==1 and
            part["discovery_readback_mode"]=="terminal-decisions" and
            part["discovery_score_rows"]==n and part["discovery_decision_rows"]==m and
            part["host_readback_copy_bytes"]==12*m,"actual chained terminal-decision coverage")
        j=shard["decision_start"];values[j:j+m]=y[0]
        for k in counters:
            counters[k]=max(counters[k],part[k]) if k=="allocated_payload_bytes" else counters[k]+part[k]
    require(counters["submissions"]==counters["fence_waits"]==extent["discovery_pages"] and
        counters["discovery_full_table_readbacks"]==0 and
        counters["discovery_terminal_decision_readbacks"]==extent["discovery_shards"] and
        counters["host_readback_copy_bytes"]==12*extent["decision_rows"],"complete terminal acquisition coverage")
    return resident,values,counters

def run(a,binary,m,delta,cp,p,handles,device_owner,packet_module,resident_class,shader_sha,began):
    from scripts import x369_device_lease as lease
    first=(a.display_candidate.parent/"dispatch.json").read_bytes()
    second=(a.display_candidate.parent/"next-dispatch.json").read_bytes()
    n,stages,cap=packets(a,p,m,packet_module,first,second)
    require(cap==p["discovery_workspace_capacity"] and all(p.get(k)==v for k,v in stages[0][1].items()) and
        p["next_extent"]==stages[1][1],"exact shared allocation and registered stage extents")
    manifests=(m,n);root=a.output;resident=None
    def create(packet):return resident_class(handles,packet,diagnostic=False,
        expected_shader_sha256=shader_sha,fence_timeout_ns=p["queue_policy"]["fence_timeout_ns"],
        discovery_capacity=tuple(cap),terminal_decision_readback=True)
    staged=cp
    for i,((shards,extent),manifest,expected) in enumerate(zip(stages,manifests,p["chain"]["previews"])):
        started=began if i==0 else time.perf_counter()
        out=root/f"acquisition-{i+1}";out.mkdir()
        v=stage_args(a,out,staged,second=bool(i))
        if i:
            def reopen():
                actual,stream,_=source(a,m,admission=False)
                require(sha(staged)==p["chain"]["previews"][0]["model_sha256"] and
                    sha(staged.with_suffix(".credit"))==p["chain"]["previews"][0]["credit_sha256"],
                    "actual preceding acquisition state")
                return actual,stream,staged
            manifest2,stream,_=reopen();require(manifest2==manifest,"exact second source")
        else:
            stream=delta
            def reopen():return owner.source(v)
        gpu_started=time.perf_counter()
        resident,values,counters=run_acquisition(resident,create,shards,extent,device_owner.stage)
        require(counters["discovery_workspace_builds"]==int(i==0),"one workspace across acquisitions")
        gpu_seconds=time.perf_counter()-gpu_started
        device_owner.stage("resident_x369_independent_oracle")
        commit_started=time.perf_counter()
        decisions=out/"gpu-history-decisions.u32"
        with decisions.open("xb") as f:
            f.write(values.astype("<u4",copy=False).tobytes());f.flush();os.fsync(f.fileno())
        del values
        proof=a.display_candidate.parent/"preview"/("second" if i else "first")
        result=commit_sealed(v,binary,manifest,stream,staged,decisions,out,proof,expected,extent,reopen)
        require(all(result[k]==expected[k] for k in ("model_sha256","credit_sha256","stdout_sha256")),
            "actual GPU replay must equal sealed native preview before next acquisition")
        staged=out/"weld-model.x369"
        lease.write_atomic(out/"history-discovery-diagnostic.json",dict(
            schema="x369.resident.history-discovery.v1",source_head=a.core_head,
            prepared_sha256=v.generation_prepared_sha256,training_identity=manifest["training_identity"],
            preflight_sha256=a.preflight_sha256,packet_sha256=expected["packet_sha256"],
            native_device_execution=True,physical_retirement_certified=False,**extent,**result,**counters,
            discovery_workspace_capacity=cap,device_acquisition_seconds=gpu_seconds,
            table_and_native_commit_seconds=time.perf_counter()-commit_started,
            end_to_end_seconds=time.perf_counter()-started))
    device_owner.stage("resident_x369_close");resident.close();handles.close()
    lease.write_atomic(root/"chain-child.json",dict(schema="x369.two-acquisition-child.v1",
        candidate_sha256=a.display_candidate_sha256,stage_diagnostics=[sha(root/f"acquisition-{i}"/"history-discovery-diagnostic.json") for i in (1,2)],
        discovery_workspace_builds=1,end_to_end_seconds=time.perf_counter()-began,
        physical_retirement_certified=False))

def publish(a,p,pid,observer_id,local,lease,publish_one):
    root=a.output
    child=json.loads((root/"chain-child.json").read_bytes())
    require(child["schema"]=="x369.two-acquisition-child.v1" and child["candidate_sha256"]==a.display_candidate_sha256 and
        child["discovery_workspace_builds"]==1 and child["end_to_end_seconds"]>0,"complete shared child return")
    # The common independently observed return is shared; each actual
    # acquisition's own table/model/credit and diagnostic are retained.
    for i in (1,2):
        out=root/f"acquisition-{i}"
        require(sha(out/"history-discovery-diagnostic.json")==child["stage_diagnostics"][i-1],
            "unchanged staged native evidence")
        q=json.loads((out/"history-discovery-diagnostic.json").read_bytes())
        expected=p["chain"]["previews"][i-1]
        require(all(q[k]==expected[k] for k in ("model_sha256","credit_sha256","stdout_sha256","packet_sha256")) and
            q["commit_mode"]=="sealed_terminal_decisions" and
            q["terminal_decision_parity"] is True and q["full_score_parity"] is False and
            q["device_evidence_sha256"]==expected["expected_decisions_sha256"]==
                sha(out/"gpu-history-decisions.u32") and
            sha(out/CACHE_NAME)==q["feature_cache_sha256"]==expected["feature_cache_sha256"] and
            sha(out/INDEX_NAME)==q["credit_index_sha256"]==expected["credit_index_sha256"] and
            q["credit_index_use"]==expected["credit_index_use"] and
            q["feature_cache_audit"]==expected["feature_cache_audit"] and
            sha(out/"sealed-device-decisions.json")==q["sealed_device_decisions_sha256"] and
            json.loads((out/"sealed-device-decisions.json").read_bytes())==dict(
                schema="x369.sealed-device-decisions.v1",decision_rows=q["decision_rows"],
                bytes=(out/"gpu-history-decisions.u32").stat().st_size,terminal_decision_parity=True),
            "sealed preview/actual parity at observation")
        for name in ("display-progress.json","display-runtime.json"):shutil.copyfile(root/name,out/name)
        relative=Path("runtime")/("observer_"+observer_id)/"finish.json"
        (out/relative).parent.mkdir(parents=True);shutil.copyfile(root/relative,out/relative)
    cp=a.generation_checkpoint
    first=stage_args(a,root/"acquisition-1",cp)
    publish_one(first,p,pid,observer_id,local,lease,chain_ordinal=1)
    prior=first.output/"receipt.json";cp=first.output/"weld-model.x369"
    second=stage_args(a,root/"acquisition-2",cp,second=True,prior_pin=sha(prior))
    m,_,_=owner.source(second)
    scope=owner.scope(second,m,cp)
    scope.update(discovery_receipt_sha256=sha(prior),discovery_driver_sha256=p["runtime"]["driver_sha256"],reuse_discovery_workspace=True)
    s={**p,**p["next_extent"],"prepared_sha256":a.weld_next_prepared_sha256,"training_identity":m["training_identity"],
        "packet_sha256":p["chain"]["previews"][1]["packet_sha256"],"workload":scope}
    publish_one(second,s,pid,observer_id,local,lease,chain_ordinal=2)
    receipts=[root/f"acquisition-{i}"/"receipt.json" for i in (1,2)]
    totals=sum(p["chain"]["new_transitions"])
    # Preview and packet registration costs are not hidden as training.
    seconds=child["end_to_end_seconds"]+p["chain_registration_seconds"]
    lease.write_atomic(root/"chain-result.json",dict(schema="x369.two-acquisition-result.v1",
        status="PASS_OBSERVED_TWO_ACQUISITIONS",candidate_sha256=a.display_candidate_sha256,
        receipts=[dict(path=str(f),sha256=sha(f)) for f in receipts],
        new_target_tokens=totals,charged_seconds=seconds,charged_target_tokens_per_second=totals/seconds,
        bounded_rate_pass=totals/seconds>=900,discovery_workspace_builds=1,
        registration_seconds=p["chain_registration_seconds"],child_seconds=child["end_to_end_seconds"],
        native_preview_seconds=[v["preview_seconds"] for v in p["chain"]["previews"]],
        feature_cache_audits=[v["feature_cache_audit"] for v in p["chain"]["previews"]],
        acquisition_seconds=[json.loads((root/f"acquisition-{i}"/"history-discovery-diagnostic.json").read_bytes())["device_acquisition_seconds"] for i in (1,2)],
        commit_seconds=[json.loads((root/f"acquisition-{i}"/"history-discovery-diagnostic.json").read_bytes())["table_and_native_commit_seconds"] for i in (1,2)],
        commit_mode="sealed_terminal_decisions",
        sustained_training_qualified=False,original_b64_qualified=False,physical_retirement_certified=False))
