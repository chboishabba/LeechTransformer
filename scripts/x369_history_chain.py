"""Two exact disjoint acquisitions in one independently observed workspace.

Host previews seal future packet identities, never supply device scores.
Actual replay must produce the previewed bytes before the next packet.
Only the terminal independently observed receipt can admit new GPU work.
"""
import hashlib,json,os,shutil,struct,subprocess,time
from pathlib import Path
from types import SimpleNamespace
from scripts.x369_packed_display_plan import require,sha
from scripts import x369_history_device_discovery as owner
from scripts.x369_discovery_generation import CHAIN_CORE,PREV_DOMAIN_CORE,PACKED_DISCOVERY_CORE,LEGACY_PACKED_CORE,PREV_WIRE_CORE,training_completion
from scripts.x369_history_extension import validate_source_union

def requested(a):return getattr(a,"weld_next_prepared",None) is not None

def source(a,m):
    p=a.weld_next_prepared.resolve(strict=True)
    from scripts.x369_native_corpus_run import verified
    n=verified(p/"manifest.json",a.weld_next_prepared_sha256)
    delta,dev=validate_source_union(p,n,a.generation_prepared,m,a.core_head,m.get("window_index"))
    return n,delta,dev

def preview(binary,m,delta,dev,cp,old_id,out,*,packed=False):
    out.mkdir()
    target=out/"weld-model.x369";packet=out/("dispatch.bin" if packed else "dispatch.json")
    started=time.perf_counter()
    raw=subprocess.check_output(list(map(str,[binary,"history-local-discovery-preview",cp.with_suffix(".credit"),
        cp,delta,dev,old_id,m["training_identity"],packet,target,*owner.LIMITS])),timeout=600)
    q=json.loads(raw)
    require(q["schema"]=="x369.history-weld-quality.v1" and q["tokens"]==q["packed_ft_parity_tokens"]==
        m["splits"]["development"]["transitions"],"native preview reopen parity")
    return dict(packet_sha256=sha(packet),model_sha256=sha(target),credit_sha256=sha(target.with_suffix(".credit")),
        stdout_sha256=hashlib.sha256(raw).hexdigest(),preview_seconds=time.perf_counter()-started)

def describe(a,m,n,first,second):
    return dict(schema="x369.two-acquisition-workspace.v1",next_prepared=str(a.weld_next_prepared),
        next_prepared_sha256=a.weld_next_prepared_sha256,first_training_identity=m["training_identity"],
        next_training_identity=n["training_identity"],next_delta_sha256=n["extension"]["delta_sha256"],
        new_transitions=[m["extension"]["new_transitions"],n["extension"]["new_transitions"]],
        new_asset_groups=[m["extension"]["new_asset_groups"],n["extension"]["new_asset_groups"]],
        previews=[first,second])

def register(a,binary,m,delta,cp,tmp):
    require(a.core_head in (CHAIN_CORE,LEGACY_PACKED_CORE,PREV_WIRE_CORE,PREV_DOMAIN_CORE) and owner.extension(a) and a.weld_reuse_workspace,
        "exact chained native successor and disjoint extension")
    n,delta2,dev2=source(a,m)
    # A preview is already the original native learner in record mode.
    # Reopen the predecessor independently, but do not run that same
    # learner a second time just to rediscover the first packet.
    packed=a.core_head in (PACKED_DISCOVERY_CORE,LEGACY_PACKED_CORE,PREV_WIRE_CORE)
    owner.reopen_predecessor(a,binary,m,cp)
    if a.core_head==PACKED_DISCOVERY_CORE:
        first,raw=owner.seal(binary,m,delta,a.generation_prepared/"development.tokens",cp,
            m["extension"]["parent_training_identity"],tmp/"first")
        second,next_raw=owner.seal(binary,n,delta2,dev2,tmp/"first"/"weld-model.x369",
            m["training_identity"],tmp/"second")
        return describe(a,m,n,first,second),raw,next_raw
    first=preview(binary,m,delta,a.generation_prepared/"development.tokens",cp,
        m["extension"]["parent_training_identity"],tmp/"first",packed=packed)
    second=preview(binary,n,delta2,dev2,tmp/"first"/"weld-model.x369",m["training_identity"],tmp/"second",packed=packed)
    name="dispatch.bin" if packed else "dispatch.json"
    return describe(a,m,n,first,second),(tmp/"first"/name).read_bytes(),(tmp/"second"/name).read_bytes()

def packets(a,p,m,packet_module,first_raw,second_raw,*,first_stage=None):
    n,_,_=source(a,m)
    c=p["chain"];first,second=c["previews"]
    require(c==describe(a,m,n,first,second) and
        all(type(x["preview_seconds"]) in (int,float) and 0<x["preview_seconds"]<=600 for x in (first,second)) and
        hashlib.sha256(first_raw).hexdigest()==p["packet_sha256"]==first["packet_sha256"] and
        hashlib.sha256(second_raw).hexdigest()==second["packet_sha256"],"sealed chained preview and source extent")
    if a.core_head==PACKED_DISCOVERY_CORE:
        require(first_raw.startswith(b"X369DP01") and second_raw.startswith(b"X369DP01"),"packed chain required")
    decode=getattr(packet_module,"decode_history_discovery",json.loads)
    stages=[first_stage if first_stage is not None else packet_module.history_discovery_shards(decode(first_raw)),
        packet_module.history_discovery_shards(decode(second_raw))]
    require(all(extent["candidate_count"]>0 for _,extent in stages),"nonempty actual acquisitions")
    cap=(packet_module.admitted_discovery_capacity(stages) if hasattr(packet_module,"admitted_discovery_capacity") else
        packet_module.discovery_workspace_capacity(shard["packet"] for shards,_ in stages for shard,_ in shards))
    return n,stages,list(cap)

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
    values=np.empty((score_rows+decision_rows,3),dtype="<u4")
    counters=dict(submissions=0,fence_waits=0,discovery_workspace_builds=0,
        discovery_full_table_readbacks=0,host_upload_copy_bytes=0,host_readback_copy_bytes=0,
        allocated_payload_bytes=0,submit_to_fence_ms=0.,wall_ms=0.)
    for shard,e in shards:
        fresh=resident is None
        if fresh:
            stage("resident_x369_build");resident=create(shard["packet"])
            stage("resident_x369_submit_retire");part=resident.run()
        else:
            stage("resident_x369_submit_retire");part=resident.run_next_discovery(shard["packet"])
        y=part["outputs"];h=part["histories"];n=e["score_rows"];m=e["decision_rows"]
        require(len(y)==1 and not h and y[0].shape==(n+m,3) and
            part["submissions"]==e["discovery_pages"]==part["fence_waits"] and
            part["discovery_workspace_builds"]==int(fresh) and part["discovery_full_table_readbacks"]==1 and
            part["host_readback_copy_bytes"]==12*(n+m),"actual chained shard coverage")
        i=shard["score_start"];j=score_rows+shard["decision_start"]
        values[i:i+n]=y[0][:n];values[j:j+m]=y[0][n:]
        for k in counters:
            counters[k]=max(counters[k],part[k]) if k=="allocated_payload_bytes" else counters[k]+part[k]
    require(counters["submissions"]==counters["fence_waits"]==extent["discovery_pages"] and
        counters["discovery_full_table_readbacks"]==extent["discovery_shards"] and
        counters["host_readback_copy_bytes"]==12*extent["candidate_count"],"complete acquisition coverage")
    return resident,values,counters

def run(a,binary,m,delta,cp,p,handles,device_owner,packet_module,resident_class,shader_sha,began,*,prepared=None):
    from scripts import x369_device_lease as lease
    if prepared is None:
        first=(a.display_candidate.parent/"dispatch.json").read_bytes()
        second=(a.display_candidate.parent/"next-dispatch.json").read_bytes()
        n,stages,cap=packets(a,p,m,packet_module,first,second)
    else:n,stages,cap=prepared
    require(cap==p["discovery_workspace_capacity"] and all(p.get(k)==v for k,v in stages[0][1].items()) and
        p["next_extent"]==stages[1][1],"exact shared allocation and registered stage extents")
    manifests=(m,n);root=a.output;resident=None
    def create(packet):return resident_class(handles,packet,diagnostic=False,
        expected_shader_sha256=shader_sha,fence_timeout_ns=p["queue_policy"]["fence_timeout_ns"],
        discovery_capacity=tuple(cap))
    staged=cp
    for i,((shards,extent),manifest,expected) in enumerate(zip(stages,manifests,p["chain"]["previews"])):
        started=began if i==0 else time.perf_counter()
        out=root/f"acquisition-{i+1}";out.mkdir()
        v=stage_args(a,out,staged,second=bool(i))
        if i:
            def reopen():
                actual,stream,_=source(a,m)
                require(sha(staged)==p["chain"]["previews"][0]["model_sha256"] and
                    sha(staged.with_suffix(".credit"))==p["chain"]["previews"][0]["credit_sha256"],
                    "actual preceding acquisition state")
                return actual,stream,staged
            manifest2,stream,_=reopen();require(manifest2==manifest,"exact second source")
        else:stream=delta
        resident,values,counters=run_acquisition(resident,create,shards,extent,device_owner.stage)
        require(counters["discovery_workspace_builds"]==int(i==0),"one workspace across acquisitions")
        device_owner.stage("resident_x369_independent_oracle")
        table=out/"gpu-history-discovery.u32"
        with table.open("xb") as f:
            if extent["decision_rows"]:f.write(struct.pack("<III",0x58334450,extent["score_rows"],extent["decision_rows"]))
            f.write(values.astype("<u4",copy=False).tobytes());f.flush();os.fsync(f.fileno())
        del values
        if a.core_head==PACKED_DISCOVERY_CORE:
            root_dir=a.display_candidate.parent/"preview"/("second" if i else "first")
            result=owner.commit_sealed(v,manifest,stream,staged,table,out,root_dir,expected,
                dict(extent,packet_sha256=p["packet_sha256"] if i==0 else expected["packet_sha256"]),reopen if i else None)
        else:
            result=owner.commit(v,binary,manifest,stream,staged,table,out,source_reopen=reopen if i else None)
        require(all(result[k]==expected[k] for k in ("model_sha256","credit_sha256","stdout_sha256")),
            "actual GPU replay must equal sealed native preview before next acquisition")
        staged=out/"weld-model.x369"
        lease.write_atomic(out/"history-discovery-diagnostic.json",dict(
            schema="x369.resident.history-discovery.v1",source_head=a.core_head,
            prepared_sha256=v.generation_prepared_sha256,training_identity=manifest["training_identity"],
            preflight_sha256=a.preflight_sha256,packet_sha256=expected["packet_sha256"],table_sha256=sha(table),
            native_device_execution=True,physical_retirement_certified=False,**extent,**result,**counters,
            discovery_workspace_capacity=cap,end_to_end_seconds=time.perf_counter()-started))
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
        require(all(q[k]==p["chain"]["previews"][i-1][k] for k in ("model_sha256","credit_sha256","stdout_sha256","packet_sha256")),
            "sealed preview/actual parity at observation")
        if a.core_head==PACKED_DISCOVERY_CORE:
            require(q.get("commit_mode")=="sealed_native_transcript" and
                q["table_sha256"]==p["chain"]["previews"][i-1]["expected_table_sha256"],"observed transcript parity")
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
        sustained_training_qualified=False,original_b64_qualified=False,physical_retirement_certified=False))
