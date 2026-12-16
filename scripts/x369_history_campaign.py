"""N-acquisition resident X369 duration campaign.

This owner generalizes the already qualified two-acquisition mechanics without
changing their mathematical receiver: every source extension is admitted
before device creation, every native preview seals the exact terminal decision
suffix, one ResidentX369 workspace is retained across all stages, and only
accepted checkpoints are published. The campaign stops on the first <900
target-tok/s tranche, on source exhaustion, or after the registered duration.
No retry, reset, delta relabeling or heldout-driven selection.

15/30-minute milestones are immutable observed checkpoint receipts within the
same 60-minute supervised child. The final published acquisition alone may
authorize later GPU work.
"""
from __future__ import annotations
import json,os,shutil,time
from pathlib import Path
from types import SimpleNamespace
from scripts.x369_packed_display_plan import require,sha
from scripts.x369_native_corpus_run import verified
from scripts.x369_history_extension import validate_source_union
from scripts import x369_history_device_discovery as owner
from scripts import x369_history_chain as pair
from scripts.x369_discovery_generation import CHAIN_CORE

MILESTONES=(900,1800,3600)
MIN_RATE=900.0

def requested(a):
    return getattr(a,"weld_duration_campaign",None) is not None

def spec(a):
    path=a.weld_duration_campaign.resolve(strict=True)
    require(sha(path)==a.weld_duration_campaign_sha256,"duration campaign digest")
    q=json.loads(path.read_bytes())
    require(q.get("schema")=="x369.prepared-duration-campaign.v1" and
        isinstance(q.get("extensions"),list) and len(q["extensions"])>=2 and
        q.get("minimum_rate")==900 and q.get("total_new_transitions",0)>0,
        "prepared duration campaign schema")
    require(q["initial_base"]==str(a.weld_parent_prepared.resolve(strict=True)) and
        q["initial_base_sha256"]==sha(a.weld_parent_prepared/"manifest.json"),
        "duration campaign exact initial base")
    ex=q["extensions"]
    require(all(x.get("ordinal")==i+1 for i,x in enumerate(ex)) and
        all(ex[i+1]["parent_prepared"]==ex[i]["prepared"] and
            ex[i+1]["parent_sha256"]==ex[i]["prepared_sha256"] for i in range(len(ex)-1)),
        "duration campaign sequential prepared chain")
    require(ex[0]["prepared"]==str(a.generation_prepared.resolve(strict=True)) and
        ex[0]["prepared_sha256"]==a.generation_prepared_sha256 and
        ex[0]["parent_prepared"]==str(a.weld_parent_prepared.resolve(strict=True)),
        "duration campaign first extension")
    return q

def sources(a,first_manifest,first_delta):
    q=spec(a);out=[];parent_path=a.weld_parent_prepared.resolve(strict=True)
    parent=verified(parent_path/"manifest.json",q["initial_base_sha256"])
    for i,e in enumerate(q["extensions"]):
        prepared=Path(e["prepared"]).resolve(strict=True)
        m=verified(prepared/"manifest.json",e["prepared_sha256"])
        require(m["training_identity"]==e["training_identity"] and
            m["extension"]["new_transitions"]==e["new_transitions"] and
            m["extension"]["new_asset_groups"]==e["new_asset_groups"] and
            m["extension"]["parent_prepared_sha256"]==e["parent_sha256"] and
            str(parent_path)==e["parent_prepared"] and
            m["extension"]["parent_training_identity"]==parent["training_identity"],
            "duration prepared extension identity")
        if i==0:
            require(m==first_manifest and sha(prepared/"delta.tokens")==m["extension"]["delta_sha256"],
                "duration first source equals registered discovery source")
            delta=first_delta
        else:
            delta,_=validate_source_union(prepared,m,parent_path,parent,a.core_head,parent.get("window_index"))
        require(delta.resolve(strict=True)==(prepared/"delta.tokens").resolve(strict=True),
            "duration canonical delta path")
        out.append(dict(ordinal=i+1,prepared=prepared,prepared_sha256=e["prepared_sha256"],
            parent_prepared=parent_path,parent_sha256=e["parent_sha256"],manifest=m,delta=delta,
            dev=prepared/"development.tokens",new_transitions=e["new_transitions"],
            new_asset_groups=e["new_asset_groups"]))
        parent_path=prepared;parent=m
    require(sum(x["new_transitions"] for x in out)==q["total_new_transitions"],
        "duration source transition coverage")
    return q,out

def register(a,binary,first_manifest,first_delta,cp,proof_root):
    require(a.core_head==CHAIN_CORE and owner.extension(a) and a.weld_reuse_workspace,
        "exact duration native successor and streamed workspace")
    q,stages=sources(a,first_manifest,first_delta)
    target=getattr(a,"weld_duration_seconds",None)
    require(target in MILESTONES,"registered duration target")
    required=int(target*MIN_RATE)
    require(sum(x["new_transitions"] for x in stages)>=required,
        "insufficient prepared transitions for registered duration at 900 tok/s")
    owner.verify_predecessor(a,binary,first_manifest,cp)
    old_cache=pair.prior_cache(a,cp);old_pin=None if old_cache is None else sha(old_cache)
    previous_cp=cp;previous_cache=old_cache;previews=[]
    for stage in stages:
        proof=proof_root/f"acquisition-{stage['ordinal']:03d}"
        p=pair.preview(binary,stage["manifest"],stage["delta"],stage["dev"],previous_cp,
            stage["manifest"]["extension"]["parent_training_identity"],proof,previous_cache)
        if stage["ordinal"]==1:
            require(pair.prior_cache(a,cp)==old_cache and p["input_feature_cache_sha256"]==old_pin,
                "duration prior feature credit unchanged during planning")
        else:
            require(p["input_model_sha256"]==previews[-1]["model_sha256"] and
                p["input_credit_sha256"]==previews[-1]["credit_sha256"] and
                p["input_feature_cache_sha256"]==previews[-1]["feature_cache_sha256"],
                "duration native preview state chain")
        previews.append({**p,prepared=str(stage["prepared"]),prepared_sha256=stage["prepared_sha256"],
            parent_prepared=str(stage["parent_prepared"]),parent_sha256=stage["parent_sha256"],
            training_identity=stage["manifest"]["training_identity"],
            new_transitions=stage["new_transitions"],new_asset_groups=stage["new_asset_groups"]})
        previous_cp=proof/"weld-model.x369";previous_cache=proof/pair.CACHE_NAME
    info=dict(schema="x369.duration-acquisition-workspace.v1",
        campaign=str(a.weld_duration_campaign),campaign_sha256=a.weld_duration_campaign_sha256,
        target_seconds=target,milestones=[x for x in MILESTONES if x<=target],
        minimum_rate=MIN_RATE,total_available_transitions=sum(x["new_transitions"] for x in stages),
        stages=previews)
    return info,(proof_root/"acquisition-001"/"dispatch.json").read_bytes()

def packets(a,p,first_manifest,packet_module):
    q,src=sources(a,first_manifest,a.generation_prepared/"delta.tokens")
    info=p["duration_chain"]
    require(info["schema"]=="x369.duration-acquisition-workspace.v1" and
        info["campaign_sha256"]==a.weld_duration_campaign_sha256 and
        info["target_seconds"]==a.weld_duration_seconds and len(info["stages"])==len(src),
        "registered duration chain")
    proof_root=(a.display_candidate.parent if getattr(a,"display_candidate",None) is not None else a.output)/"preview"
    stages=[];packets=[]
    for s,expected in zip(src,info["stages"]):
        require(expected["prepared"]==str(s["prepared"]) and expected["prepared_sha256"]==s["prepared_sha256"] and
            expected["training_identity"]==s["manifest"]["training_identity"] and
            expected["new_transitions"]==s["new_transitions"],"registered duration stage source")
        pair.verify_preview(proof_root/f"acquisition-{s['ordinal']:03d}",expected,
            packet_module.history_discovery_shards(json.loads((proof_root/f"acquisition-{s['ordinal']:03d}"/"dispatch.json").read_bytes()))[1],
            s["manifest"])
        raw=(proof_root/f"acquisition-{s['ordinal']:03d}"/"dispatch.json").read_bytes()
        require(sha(proof_root/f"acquisition-{s['ordinal']:03d}"/"dispatch.json")==expected["packet_sha256"],
            "duration dispatch identity")
        admitted=packet_module.history_discovery_shards(json.loads(raw))
        require(admitted[1]["candidate_count"]>0 and admitted[1]["decision_rows"]>0,
            "nonempty duration acquisition decisions")
        stages.append(admitted);packets.extend(x["packet"] for x,_ in admitted[0])
    cap=list(packet_module.discovery_workspace_capacity(packets))
    return q,src,stages,cap

def stage_namespace(a,s,out,cp,prior,prior_sha):
    v=SimpleNamespace(**vars(a));v.output=out
    v.generation_prepared=s["prepared"];v.generation_prepared_sha256=s["prepared_sha256"]
    v.weld_parent_prepared=s["parent_prepared"]
    v.generation_checkpoint=cp;v.generation_checkpoint_sha256=sha(cp)
    v.weld_qualification=prior;v.weld_qualification_sha256=prior_sha
    v.weld_next_prepared=None;v.weld_next_prepared_sha256=None
    v.weld_duration_campaign=None;v.weld_duration_campaign_sha256=None
    return v

def source_reopen(a,s,cp):
    parent=verified(s["parent_prepared"]/"manifest.json",s["parent_sha256"])
    m=verified(s["prepared"]/"manifest.json",s["prepared_sha256"])
    delta,_=validate_source_union(s["prepared"],m,s["parent_prepared"],parent,a.core_head,parent.get("window_index"))
    require(delta==s["delta"] and sha(cp)==s["preview"]["input_model_sha256"] if "preview" in s else True,
        "duration source/checkpoint reopen")
    return m,delta,cp

def run(a,binary,first_manifest,first_delta,cp,p,handles,device_owner,packet_module,resident_class,shader_sha,began):
    from scripts import x369_device_lease as lease
    q,src,stages,cap=packets(a,p,first_manifest,packet_module)
    require(cap==p["discovery_workspace_capacity"] and p["duration_extents"]==[x[1] for x in stages],
        "duration shared allocation and registered extents")
    root=a.output;resident=None;staged=cp;prior=a.weld_qualification;prior_sha=a.weld_qualification_sha256
    campaign_started=time.perf_counter();diagnostics=[];milestones=[];tokens=0;status="SOURCE_EXHAUSTED"
    def create(packet):
        return resident_class(handles,packet,diagnostic=False,expected_shader_sha256=shader_sha,
            fence_timeout_ns=p["queue_policy"]["fence_timeout_ns"],discovery_capacity=tuple(cap))
    for s,(shards,extent),expected in zip(src,stages,p["duration_chain"]["stages"]):
        if time.perf_counter()-campaign_started>=p["duration_chain"]["target_seconds"]:
            status="DURATION_COMPLETE";break
        out=root/f"acquisition-{s['ordinal']:03d}";out.mkdir()
        v=stage_namespace(a,s,out,staged,prior,prior_sha)
        def reopen(s=s,staged=staged):
            parent=verified(s["parent_prepared"]/"manifest.json",s["parent_sha256"])
            m=verified(s["prepared"]/"manifest.json",s["prepared_sha256"])
            delta,_=validate_source_union(s["prepared"],m,s["parent_prepared"],parent,a.core_head,parent.get("window_index"))
            require(delta==s["delta"] and sha(staged)==expected["input_model_sha256"],
                "duration staged source/model identity")
            return m,delta,staged
        stage_started=time.perf_counter();gpu_started=time.perf_counter()
        resident,values,counters=pair.run_acquisition(resident,create,shards,extent,device_owner.stage)
        gpu_seconds=time.perf_counter()-gpu_started
        require(counters["discovery_workspace_builds"]==int(s["ordinal"]==1),
            "one duration workspace build")
        device_owner.stage("resident_x369_independent_oracle");commit_started=time.perf_counter()
        decisions=out/"gpu-history-decisions.u32"
        with decisions.open("xb") as f:
            f.write(values.astype("<u4",copy=False).tobytes());f.flush();os.fsync(f.fileno())
        del values
        proof=a.display_candidate.parent/"preview"/f"acquisition-{s['ordinal']:03d}"
        result=pair.commit_sealed(v,binary,s["manifest"],s["delta"],staged,decisions,out,proof,expected,extent,reopen)
        require(all(result[k]==expected[k] for k in ("model_sha256","credit_sha256","stdout_sha256")),
            "duration actual device return equals sealed native successor")
        elapsed=time.perf_counter()-stage_started;rate=s["new_transitions"]/elapsed;tokens+=s["new_transitions"]
        staged=out/"weld-model.x369";diagnostics.append(str(out/"history-discovery-diagnostic.json"))
        lease.write_atomic(out/"history-discovery-diagnostic.json",dict(
            schema="x369.resident.history-discovery.v1",source_head=a.core_head,
            prepared_sha256=s["prepared_sha256"],training_identity=s["manifest"]["training_identity"],
            preflight_sha256=a.preflight_sha256,packet_sha256=expected["packet_sha256"],
            native_device_execution=True,physical_retirement_certified=False,**extent,**result,**counters,
            discovery_workspace_capacity=cap,device_acquisition_seconds=gpu_seconds,
            table_and_native_commit_seconds=time.perf_counter()-commit_started,
            end_to_end_seconds=elapsed,duration_ordinal=s["ordinal"],duration_stage_rate=rate))
        active=time.perf_counter()-campaign_started
        for target in p["duration_chain"]["milestones"]:
            if target<=active and not any(x["target_seconds"]==target for x in milestones):
                milestones.append(dict(target_seconds=target,actual_seconds=active,ordinal=s["ordinal"],
                    cumulative_new_target_tokens=tokens,checkpoint_sha256=sha(staged),
                    prepared_sha256=s["prepared_sha256"]))
        if rate<MIN_RATE:
            status="RATE_REFUSED";break
        if active>=p["duration_chain"]["target_seconds"]:
            status="DURATION_COMPLETE";break
        prior=out;prior_sha=None  # filled only during parent publication
    active=time.perf_counter()-campaign_started
    device_owner.stage("resident_x369_close")
    if resident is not None:resident.close()
    handles.close()
    if status=="SOURCE_EXHAUSTED" and active>=p["duration_chain"]["target_seconds"]:status="DURATION_COMPLETE"
    lease.write_atomic(root/"duration-chain-child.json",dict(schema="x369.duration-acquisition-child.v1",
        candidate_sha256=a.display_candidate_sha256,status=status,target_seconds=p["duration_chain"]["target_seconds"],
        active_seconds=active,cumulative_new_target_tokens=tokens,completed_acquisitions=len(diagnostics),
        stage_diagnostics=[sha(Path(x)) for x in diagnostics],milestones=milestones,
        discovery_workspace_builds=int(bool(diagnostics)),physical_retirement_certified=False))

def publish(a,p,pid,observer_id,local,lease,publish_one):
    q,src,stages,cap=packets(a,p,verified(a.generation_prepared/"manifest.json",a.generation_prepared_sha256),
        __import__("gpu_dashi_x369_packet"))
    root=a.output;child=json.loads((root/"duration-chain-child.json").read_bytes())
    count=child["completed_acquisitions"]
    require(child["schema"]=="x369.duration-acquisition-child.v1" and
        child["candidate_sha256"]==a.display_candidate_sha256 and 0<count<=len(src) and
        len(child["stage_diagnostics"])==count and child["active_seconds"]>0,
        "complete duration child return")
    cp=a.generation_checkpoint;prior=a.weld_qualification;prior_sha=a.weld_qualification_sha256
    receipts=[]
    for i in range(count):
        s=src[i];out=root/f"acquisition-{i+1:03d}";expected=p["duration_chain"]["stages"][i]
        require(sha(out/"history-discovery-diagnostic.json")==child["stage_diagnostics"][i],
            "unchanged duration stage diagnostic")
        d=json.loads((out/"history-discovery-diagnostic.json").read_bytes())
        require(d["device_evidence_sha256"]==expected["expected_decisions_sha256"] and
            d["terminal_decision_parity"] is True and d["full_score_parity"] is False and
            sha(out/pair.CACHE_NAME)==expected["feature_cache_sha256"] and
            sha(out/pair.INDEX_NAME)==expected["credit_index_sha256"],
            "duration stage sealed evidence")
        for name in ("display-progress.json","display-runtime.json"):shutil.copyfile(root/name,out/name)
        relative=Path("runtime")/("observer_"+observer_id)/"finish.json"
        (out/relative).parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/relative,out/relative)
        v=stage_namespace(a,s,out,cp,prior,prior_sha)
        m,_,actual=owner.source(v);require(actual==cp,"duration publish exact prior checkpoint")
        scope=owner.scope(v,m,cp)
        scope.update(discovery_receipt_sha256=prior_sha,discovery_driver_sha256=p["runtime"]["driver_sha256"],
            reuse_discovery_workspace=True)
        stage_plan={**p,**stages[i][1],"prepared_sha256":s["prepared_sha256"],
            "training_identity":m["training_identity"],"packet_sha256":expected["packet_sha256"],"workload":scope}
        publish_one(v,stage_plan,pid,observer_id,local,lease,chain_ordinal=i+1,chain_count=count)
        receipt=out/"receipt.json";receipt_sha=sha(receipt);receipts.append(dict(path=str(receipt),sha256=receipt_sha))
        cp=out/"weld-model.x369";prior=out;prior_sha=receipt_sha
    milestones=[]
    for m in child["milestones"]:
        ordinal=m["ordinal"];require(1<=ordinal<=count,"duration milestone ordinal")
        receipt=root/f"acquisition-{ordinal:03d}"/"receipt.json"
        milestones.append({**m,"receipt":str(receipt),"receipt_sha256":sha(receipt)})
    average=child["cumulative_new_target_tokens"]/child["active_seconds"]
    sustained=(child["status"]=="DURATION_COMPLETE" and child["active_seconds"]>=child["target_seconds"] and
        average>=MIN_RATE and all(json.loads((root/f"acquisition-{i:03d}"/"history-discovery-diagnostic.json").read_bytes())
            ["duration_stage_rate"]>=MIN_RATE for i in range(1,count+1)))
    lease.write_atomic(root/"duration-chain-result.json",dict(schema="x369.duration-acquisition-result.v1",
        status="PASS_SUSTAINED_DURATION_TRAIN" if sustained else child["status"],
        candidate_sha256=a.display_candidate_sha256,target_seconds=child["target_seconds"],
        active_seconds=child["active_seconds"],cumulative_new_target_tokens=child["cumulative_new_target_tokens"],
        average_target_tokens_per_second=average,minimum_target_tokens_per_second=MIN_RATE,
        sustained_900_pass=sustained,completed_acquisitions=count,receipts=receipts,milestones=milestones,
        final_receipt_sha256=receipts[-1]["sha256"],final_prepared_sha256=src[count-1]["prepared_sha256"],
        discovery_workspace_builds=1,discovery_full_table_readbacks=0,
        physical_retirement_certified=False))
