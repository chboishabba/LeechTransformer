"""Bounded diagnostic resident X369 attachment to existing gfx803 lease.
Source-written; native/shader/device acceptance required separately.
No reset, recovery override, CPU fallback or independent device owner.
Original Leech-LILA: Anatolii Kornienko; DASHI extension.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import x369_device_lease as lease
from scripts.x369_gfx803_observer import passive_observation

def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def preflight(a):
    core=a.core.resolve();d=a.preflight.resolve()
    if subprocess.check_output(["git","rev-parse","HEAD"],cwd=core,text=True,timeout=5).strip()!=a.core_head:
        raise ValueError("wrong native source checkout")
    if sha(d/"receipt.json")!=a.preflight_sha256:raise ValueError("preflight receipt identity")
    r=json.loads((d/"receipt.json").read_text())
    if (r.get("schema")!="x369.host-preflight.v1" or r.get("status")!="PASS_HOST_PREFLIGHT_ONLY"
        or r.get("gpu_executed") is not False or r.get("device_created") is not False):
        raise ValueError("host preflight not accepted")
    required={"rust-tests","rust-release","native-sign-zero-boundary","conditional-reference",
        "junction-reference","constituent-reference","bidi-credit-reference","reconciliation-reference",
        "persistent-credit-reference","native-corpus-functional","learned-dispatch-packet","host-packet-admission",
        "shader-build","shader-validation"}
    if not required<={s["name"] for s in r["steps"] if s["status"]=="PASS"}:
        raise ValueError("preflight acceptance incomplete")
    for name,expected in r["owners"].items():
        p=(core/name).resolve()
        if not p.is_relative_to(core) or sha(p)!=expected:raise ValueError("preflight source mismatch: "+name)
    for filename,key in [("dispatch.json","dispatch_sha256"),("oracle.json","oracle_sha256"),
                         ("x369_selected_ports.spv","spv_sha256"),("shader-receipt.json","shader_receipt_sha256")]:
        if sha(d/filename)!=r[key]:raise ValueError("preflight artifact mismatch: "+filename)
    if a.credit_prepared is not None:
        if not {"credit-batch-functional","credit-shader-build","credit-shader-validation"}<={s["name"] for s in r["steps"] if s["status"]=="PASS"}:
            raise ValueError("credit kernel acceptance incomplete")
        for filename,key in [("x369_credit_batch.spv","credit_spv_sha256"),
                             ("credit-shader-receipt.json","credit_shader_receipt_sha256")]:
            if sha(d/filename)!=r[key]:raise ValueError("credit shader identity")
        if sha(d/"rust"/"release"/"x369_corpus")!=r["corpus_binary_sha256"]:
            raise ValueError("credit native binary identity")
    if a.generation_prepared is not None:
        if getattr(a,"weld_discovery",False):
            required={"integrated-reference","weighted-discovery-reference","group-confirmation-reference","histogram-fibre-reference","raw-fit-packet-reference","resident-decision-reference","local-fibre-reference",
                "event-locality-reference","event-fabric-reference","fusion-locality-reference","credit-batch-functional",
                "history-discovery-shader-build","history-discovery-shader-validation"}
            if not required<={v["name"] for v in r["steps"] if v["status"]=="PASS"}:
                raise ValueError("weighted discovery host acceptance incomplete")
            for filename,key in (("x369_history_discovery.spv","history_discovery_spv_sha256"),
                ("history-discovery-shader-receipt.json","history_discovery_shader_receipt_sha256")):
                if sha(d/filename)!=r[key]:raise ValueError("weighted discovery shader identity")
        if weld_requested(a):
            required={"integrated-reference","credit-batch-functional","weld-generation-shader-build","weld-generation-shader-validation"}
            if not required<={v["name"] for v in r["steps"] if v["status"]=="PASS"}:
                raise ValueError("combined native generation acceptance incomplete")
            for filename,key in (("x369_weld_generation.spv","weld_generation_spv_sha256"),
                ("weld-generation-shader-receipt.json","weld_generation_shader_receipt_sha256")):
                if sha(d/filename)!=r[key]:raise ValueError("combined shader identity")
        if not {"generation-packet-functional","generation-shader-build","generation-shader-validation"}<={s["name"] for s in r["steps"] if s["status"]=="PASS"}:
            raise ValueError("generation acceptance incomplete")
        for filename,key in [("x369_generation.spv","generation_spv_sha256"),
                             ("generation-shader-receipt.json","generation_shader_receipt_sha256")]:
            if sha(d/filename)!=r[key]:raise ValueError("generation shader identity")
        if sha(d/"rust"/"release"/"x369_corpus")!=r["corpus_binary_sha256"]:
            raise ValueError("generation native binary identity")
    if a.block_input is not None:
        if not {"block-section-functional","block-shader-build","block-shader-validation"}<={s["name"] for s in r["steps"] if s["status"]=="PASS"}:
            raise ValueError("block-section acceptance incomplete")
        for filename,key in [("x369_block_section.spv","block_spv_sha256"),
                             ("block-shader-receipt.json","block_shader_receipt_sha256")]:
            if sha(d/filename)!=r[key]:raise ValueError("block shader identity")
    if a.repair_requests is not None:
        if not {"device-repair-reference","block-section-functional","repair-shader-build","repair-shader-validation"}<={s["name"] for s in r["steps"] if s["status"]=="PASS"}:
            raise ValueError("fused repair acceptance incomplete")
        for filename,key in [("x369_block_repair.spv","repair_spv_sha256"),
                             ("repair-shader-receipt.json","repair_shader_receipt_sha256")]:
            if sha(d/filename)!=r[key]:raise ValueError("repair shader identity")
    return core,d,r

def credit_source(a):
    path=a.credit_prepared.resolve(strict=True)
    if sha(path/"manifest.json")!=a.credit_prepared_sha256:
        raise ValueError("credit prepared manifest identity")
    m=json.loads((path/"manifest.json").read_text())
    if (m.get("schema")!="x369.native-corpus.v1" or
        m.get("architecture")!="parallel-panel-v2-w384" or m.get("evidence_ablation") is not True or
        m.get("episode_steps")!=2 or not 1<=a.credit_windows<=m["splits"]["train"]["windows"] or
        m["splits"]["train"]["present_support_axes"]!=0 or
        m["splits"]["train"]["authenticated_support_axes"]!=0):
        raise ValueError("credit batch requires admitted 384-wide all-missing transported source")
    stream=path/"train.tokens"
    if sha(stream)!=m["splits"]["train"]["sha256"]:raise ValueError("credit source stream changed")
    if a.credit_windows>131072 and getattr(a,"credit_one_shot",False):
        if m.get("source_wire_format")!="X369PARALLEL2M":
            raise ValueError("larger one-shot source requires compact missing-support transport")
        with stream.open("rb") as f:
            if not f.readline(129).startswith(b"X369PARALLEL2M "):
                raise ValueError("larger one-shot compact source header")
    return m,stream

def weld_requested(a):
    return getattr(a,"weld_qualification",None) is not None

def weld_source(a):
    from scripts.x369_native_corpus_run import verified, require
    prepared=a.generation_prepared.resolve(strict=True)
    m=verified(prepared/"manifest.json",a.generation_prepared_sha256)
    require(m["schema"]=="x369.native-corpus.v1" and m["architecture"]=="history-v1" and
        m["original_splits_unchanged"] is True,"weld requires admitted chronology")
    if getattr(a,"weld_parent_prepared",None) is not None and not getattr(a,"weld_discovery",False):
        from scripts import x369_discovery_generation as device_generation
        from scripts.x369_history_extension import admit_extension
        require(device_generation.requested(a),"extended generation needs actual device output")
        v=SimpleNamespace(core=a.core,core_head=a.core_head,preflight=a.preflight,preflight_sha256=a.preflight_sha256,
            prepared=prepared,prepared_sha256=a.generation_prepared_sha256,parent_prepared=a.weld_parent_prepared,
            prior=a.weld_qualification,prior_sha256=a.weld_qualification_sha256)
        p,_,_,_,_,_,parent,_,_,_,_=admit_extension(v)
        cp=a.generation_checkpoint.resolve(strict=True)
        device_generation.admit(a,parent,p,cp)
        require(a.block_input is None and a.repair_requests is None and type(a.generation_steps) is int and
            1<=a.generation_steps<=4096 and a.generation_prompt and len(a.generation_prompt)<=64 and
            all(type(x) is int and 0<=x<p["vocab"] for x in a.generation_prompt),"bounded extended generation scope")
        return p,prepared/"train.tokens",cp
    root=a.weld_qualification.resolve(strict=True)
    q=verified(root/"receipt.json",a.weld_qualification_sha256)
    require(q["schema"]=="x369.integrated-host-qualification.v1" and
        q["status"]=="PASS_HOST_INTEGRATED_ONLY" and q["gpu_executed"] is False and
        q["heldout_read"] is False and q["core_head"]==a.core_head and
        q["preflight_sha256"]==a.preflight_sha256 and q["prepared_sha256"]==a.generation_prepared_sha256 and
        q["training_identity"]==m["training_identity"],"exact integrated host predecessor")
    required={"resident-discovery-capacity","persist-combined","reopen-combined","counted-continuation","resident-device-plan","identity"}
    require(required=={x["name"] for x in q["stages"] if x["status"]=="PASS"} and
        len(q["stages"])==len(required),"complete integrated host stage receipt")
    cp=a.generation_checkpoint.resolve(strict=True)
    host_cp=(root/"persist"/"weld-model.x369").resolve(strict=True)
    require(host_cp.is_relative_to(root/"persist") and sha(host_cp)==q["model_sha256"]==a.generation_checkpoint_sha256 and
        sha(host_cp.with_suffix(".credit"))==q["credit_sha256"] and
        sha(root/"persist"/"stdout.jsonl")==q["development_report_sha256"],
        "combined checkpoint and retained credit identity")
    from scripts import x369_discovery_generation as device_generation
    if device_generation.requested(a):
        require(not getattr(a,"weld_discovery",False),"device predecessor is generation only")
        device_generation.admit(a,q,m,cp)
    else:
        require(cp==host_cp,"exact integrated host checkpoint")
    stream=prepared/"train.tokens"
    require(sha(stream)==m["splits"]["train"]["sha256"] and
        sha(prepared/"development.tokens")==m["splits"]["development"]["sha256"],
        "weld source identity")
    from scripts.x369_history_device_discovery import requested
    require(a.block_input is None and a.repair_requests is None,"combined scope excludes other native owners")
    if requested(a):
        require(a.generation_steps is None and a.generation_prompt is None,"discovery does not generate")
        require(sha(root/"discovery-plan.json")==q["discovery_plan"]["sha256"],"qualified weighted discovery packet identity")
    else:
        require(type(a.generation_steps) is int and 1<=a.generation_steps<=4096 and
            a.generation_prompt and len(a.generation_prompt)<=64 and
            all(type(x) is int and 0<=x<m["vocab"] for x in a.generation_prompt),"bounded weld generation scope")
    return m,stream,cp

def generation_plan(a,binary,manifest,stream,cp,plan):
    if weld_requested(a):
        cmd=[binary,"history-weld-device-plan",manifest["training_identity"],cp,plan,
            a.generation_steps,"10000000","1000000000","24",*a.generation_prompt]
    else:
        cmd=[binary,"parallel-generation-plan",stream,manifest["training_identity"],cp,
            a.generation_steps,plan,"10000000","1000000000","24",*a.generation_prompt]
    subprocess.run(list(map(str,cmd)),check=True,timeout=45)
    if weld_requested(a):
        (plan/"packet.json").rename(plan/"dispatch.json")

def generation_source(a):
    from scripts.x369_history_device_discovery import requested,source
    if requested(a):return source(a)
    if weld_requested(a):return weld_source(a)
    src=SimpleNamespace(credit_prepared=a.generation_prepared,
        credit_prepared_sha256=a.generation_prepared_sha256,credit_windows=1)
    m,stream=credit_source(src)
    cp=a.generation_checkpoint.resolve(strict=True)
    if sha(cp)!=a.generation_checkpoint_sha256:raise ValueError("generation checkpoint identity")
    if a.block_input is not None:
        if not a.block_input.is_file() or a.block_input.stat().st_size>8<<20 or sha(a.block_input)!=a.block_input_sha256:
            raise ValueError("block anchor source identity")
    else:
        if not 1<=a.generation_steps<=64 or not a.generation_prompt or len(a.generation_prompt)+a.generation_steps-1>64:
            raise ValueError("bounded resident generation length")
        if any(not 0<=x<m["vocab"] for x in a.generation_prompt):
            raise ValueError("prompt outside original vocabulary")
    if a.repair_requests is not None:
        for path,digest in [(a.repair_witness,a.repair_witness_sha256),(a.repair_requests,a.repair_requests_sha256)]:
            if not path.is_file() or path.stat().st_size>1<<20 or sha(path)!=digest:
                raise ValueError("repair source identity")
    return m,stream,cp

def child(a):
    # The existing supervisor passes its locked open file description.
    # Reject accidental direct child invocation without the inherited guard.
    import fcntl
    core,d,r=preflight(a)
    local=lease.local_lease()
    p=local.root/"supervisor.lock"
    if a.guard_fd is None or not os.path.samestat(os.fstat(a.guard_fd),p.stat()):
        raise ValueError("inherited existing supervisor guard required")
    fcntl.flock(a.guard_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    display=None
    if a.display_candidate is not None:
        from scripts.x369_packed_display_execution import validate_execution
        display=validate_execution(a,core,d,r,ROOT)
    sys.path.insert(0,str(core))
    if display is not None and display["workload"]["minutes"]:
        from scripts.x369_packed_credit_campaign import execute
        execute(a,core,d,r,display)
        return
    from gpu_dashi_x369_packet import validate_packet,validate_credit_packet,validate_generation_packet,validate_weld_generation_packet,history_discovery_shards
    from gpu_dashi_shader_build import build
    credit=a.credit_prepared is not None
    block=a.block_input is not None
    repair=a.repair_requests is not None
    from scripts import x369_history_device_discovery as history_device
    discovery=history_device.requested(a)
    generation=a.generation_prepared is not None and not block and not discovery
    began=time.perf_counter()
    one_shot=display is not None and display["workload"].get("kind")=="one-shot-benchmark"
    if credit:
        manifest,stream=credit_source(a)
        binary=d/"rust"/"release"/"x369_corpus"
        # A one-shot benchmark consumes the already sealed histogram. The
        # independent terminal full-source reference below remains mandatory.
        # No repeated source planning in the timed GPU execution path.
        raw=(a.display_candidate.parent/"dispatch.json").read_bytes() if one_shot else subprocess.check_output(
            [str(binary),"parallel-credit-plan",str(stream),str(a.credit_windows)],timeout=30)
        if display is not None and hashlib.sha256(raw).hexdigest()!=display["packet_sha256"]:
            raise ValueError("actual credit dispatch differs from registered bytes")
        packet=json.loads(raw)
        validate_credit_packet(packet)
        lease.write_atomic(a.output/"credit-dispatch.json",packet)
        packet_sha=sha(a.output/"credit-dispatch.json")
        kind="x369_ternary_credit_batch";shader_sha=r["credit_spv_sha256"]
    elif repair:
        from gpu_dashi_x369_packet import validate_repair_packet
        manifest,stream,cp=generation_source(a)
        binary=d/"rust"/"release"/"x369_corpus"
        plan=a.output/"repair-plan"
        subprocess.run([str(binary),"parallel-block-repair-plan",str(stream),manifest["training_identity"],
            str(cp),str(a.block_input),str(a.repair_witness),str(a.repair_requests),str(plan),
            "10000000","1000000000","24"],check=True,timeout=45)
        packet=json.loads((plan/"dispatch.json").read_text());validate_repair_packet(packet)
        packet_sha=sha(plan/"dispatch.json");oracle_sha=sha(plan/"oracle.json")
        kind="x369_ternary_block_repair";shader_sha=r["repair_spv_sha256"]
    elif block:
        from gpu_dashi_x369_packet import validate_block_packet
        manifest,stream,cp=generation_source(a)
        binary=d/"rust"/"release"/"x369_corpus"
        dispatch=a.output/"block-dispatch.json"
        subprocess.run([str(binary),"parallel-block-plan",str(stream),manifest["training_identity"],
            str(cp),str(a.block_input),str(dispatch),"10000000","1000000000","24"],check=True,timeout=45)
        packet=json.loads(dispatch.read_text())
        validate_block_packet(packet)
        packet_sha=sha(dispatch)
        kind="x369_ternary_block_section";shader_sha=r["block_spv_sha256"]
    elif discovery:
        if display is None or display["workload"]["kind"]!="history-discovery":
            raise ValueError("weighted discovery requires reviewed display candidate")
        manifest,stream,cp=generation_source(a)
        binary=d/"rust"/"release"/"x369_corpus"
        raw=(a.display_candidate.parent/"dispatch.json").read_bytes()
        packet_sha=hashlib.sha256(raw).hexdigest()
        if packet_sha!=display["packet_sha256"]:raise ValueError("weighted discovery dispatch identity")
        packet=json.loads(raw);shards,discovery_extent=history_discovery_shards(packet)
        if any(display.get(k)!=v for k,v in discovery_extent.items()):
            raise ValueError("registered weighted discovery page extent")
        kind="x369_ternary_history_discovery";shader_sha=r["history_discovery_spv_sha256"]
    elif generation:
        manifest,stream,cp=generation_source(a)
        binary=d/"rust"/"release"/"x369_corpus"
        plan=a.output/"generation-plan"
        generation_plan(a,binary,manifest,stream,cp,plan)
        packet=json.loads((plan/"dispatch.json").read_text())
        if weld_requested(a):
            if display is None:raise ValueError("combined device generation requires supervised display registration")
            validate_weld_generation_packet(packet)
            kind="x369_ternary_weld_generation";shader_sha=r["weld_generation_spv_sha256"]
        else:
            validate_generation_packet(packet)
            kind="x369_ternary_generation";shader_sha=r["generation_spv_sha256"]
        packet_sha=sha(plan/"dispatch.json")
        oracle_sha=sha(plan/"oracle.json")
        if display is not None and (packet_sha!=display["packet_sha256"] or oracle_sha!=display["oracle_sha256"]):
            raise ValueError("actual generation plan differs from registered bytes")
    else:
        packet=json.loads((d/"dispatch.json").read_text())
        validate_packet(packet)
        packet_sha=r["dispatch_sha256"];kind="x369_ternary_selected_ports";shader_sha=r["spv_sha256"]
    code,s=build(kind,"u32")
    if hashlib.sha256(code).hexdigest()!=shader_sha:
        raise ValueError("runtime shader identity differs from host preflight")
    # No oracle values enter the production dispatch object or shader.
    from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
    from gpu_dashi_x369_resident import ResidentX369
    if display is not None:
        from scripts.x369_nix_radv_runtime import loaded_identity
        loaded_identity(display["runtime"],driver_required=False)
    with lease.device_session() as owner:
        owner.arm(stage="resident_x369_device_create",packet_sha256=packet_sha,
                  shader_sha256=shader_sha,source_head=a.core_head)
        handles=create_vulkan_handles(VulkanDispatchConfig(device_index=a.device_index,
            memory_mode="device_local",expected_pci_bdf=owner.device,
            **({"queue_policy":display["queue_policy"]["policy"]} if display is not None else {})))
        if display is not None:
            from scripts.x369_packed_display_execution import loaded_runtime
            try:identity=loaded_runtime(handles,display["runtime"])
            except BaseException:
                handles.close();raise
            lease.write_atomic(a.output/"display-runtime.json",identity)
        owner.stage("resident_x369_build")
        resident_start=time.perf_counter()
        if discovery and getattr(a,"weld_duration_campaign",None) is not None:
            from scripts import x369_history_campaign as campaign
            import gpu_dashi_x369_packet as packet_module
            campaign.run(a,binary,manifest,stream,cp,display,handles,owner,packet_module,ResidentX369,shader_sha,began)
            return
        if discovery and getattr(a,"weld_next_prepared",None) is not None:
            from scripts import x369_history_chain as chain
            import gpu_dashi_x369_packet as packet_module
            chain.run(a,binary,manifest,stream,cp,display,handles,owner,packet_module,ResidentX369,shader_sha,began)
            return
        if discovery:
            # Every shard is validated before the lease is armed. The
            # complete original score and decision intervals are assembled
            # from actual readbacks only; no partial model publication.
            import numpy as np
            score_rows=discovery_extent["score_rows"]
            decision_rows=discovery_extent["decision_rows"]
            values=np.empty((score_rows+decision_rows,3),dtype="<u4")
            submissions=waits=readback=uploads=builds=reads=0
            allocated=0;submit_ms=wall_ms=0
            reuse=display["workload"].get("reuse_discovery_workspace",False)
            capacity=tuple(display["discovery_workspace_capacity"]) if reuse else None
            resident=None
            for ordinal,(shard,extent) in enumerate(shards):
                if resident is None:
                    owner.stage("resident_x369_build")
                    kwargs={"discovery_capacity":capacity} if reuse else {}
                    resident=ResidentX369(handles,shard["packet"],diagnostic=False,
                        expected_shader_sha256=shader_sha,
                        fence_timeout_ns=display["queue_policy"]["fence_timeout_ns"],**kwargs)
                    owner.stage("resident_x369_submit_retire")
                    part=resident.run()
                else:
                    owner.stage("resident_x369_submit_retire")
                    part=resident.run_next_discovery(shard["packet"])
                if not reuse:
                    owner.stage("resident_x369_close")
                    resident.close();resident=None
                y=part["outputs"];h=part["histories"];n=extent["score_rows"];m=extent["decision_rows"]
                if (len(y)!=1 or h or y[0].shape!=(n+m,3) or
                    part["submissions"]!=extent["discovery_pages"] or
                    part["fence_waits"]!=part["submissions"] or
                    part["discovery_workspace_builds"]!=int(not reuse or ordinal==0) or part["discovery_full_table_readbacks"]!=1 or
                    part["host_readback_copy_bytes"]!=12*(n+m)):
                    raise RuntimeError("discovery shard physical coverage")
                i=shard["score_start"];j=score_rows+shard["decision_start"]
                values[i:i+n]=y[0][:n];values[j:j+m]=y[0][n:]
                submissions+=part["submissions"];waits+=part["fence_waits"]
                readback+=part["host_readback_copy_bytes"];uploads+=part["host_upload_copy_bytes"]
                builds+=part["discovery_workspace_builds"];reads+=part["discovery_full_table_readbacks"]
                allocated=max(allocated,part["allocated_payload_bytes"])
                submit_ms+=part["submit_to_fence_ms"];wall_ms+=part["wall_ms"]
            if resident is not None:
                owner.stage("resident_x369_close")
                resident.close()
            result=dict(outputs=[values],histories=[],submissions=submissions,fence_waits=waits,
                discovery_workspace_builds=builds,discovery_full_table_readbacks=reads,
                host_upload_copy_bytes=uploads,host_readback_copy_bytes=readback,
                allocated_payload_bytes=allocated,submit_to_fence_ms=submit_ms,wall_ms=wall_ms,
                fence_timeout_ns=display["queue_policy"]["fence_timeout_ns"],diagnostic=False,
                physical_retirement_certified=False)
            if reuse:result["discovery_workspace_capacity"]=list(capacity)
        else:
            resident=ResidentX369(handles,packet,diagnostic=not (credit or block),
                expected_shader_sha256=shader_sha,
                **({"fence_timeout_ns":display["queue_policy"]["fence_timeout_ns"]} if display is not None else {}))
            owner.stage("resident_x369_submit_retire")
            result=resident.run()
            owner.stage("resident_x369_close")
            # If close refuses, retain resources; never force a destroy/reset.
            resident.close()
        handles.close()
        resident_seconds=time.perf_counter()-resident_start
        owner.stage("resident_x369_independent_oracle")
        if discovery:
            # Real readback only. The native receiver checks each score
            # and publishes the new learned checkpoint from that table.
            y=result.pop("outputs");h=result.pop("histories")
            if len(y)!=1 or h or y[0].shape!=(discovery_extent["candidate_count"],3):
                raise RuntimeError("weighted discovery device table extent")
            if (result["submissions"]!=discovery_extent["discovery_pages"] or
                result["fence_waits"]!=result["submissions"] or
                result["discovery_workspace_builds"]!=(1 if reuse else discovery_extent["discovery_shards"]) or
                result["discovery_full_table_readbacks"]!=discovery_extent["discovery_shards"] or
                result["host_readback_copy_bytes"]!=12*discovery_extent["candidate_count"]):
                raise RuntimeError("weighted discovery retained table coverage")
            table=a.output/"gpu-history-discovery.u32"
            with table.open("xb") as f:
                if discovery_extent["decision_rows"]:
                    import struct
                    # Transport-only count header. Every score and
                    # nonlinear result following it is actual GPU readback.
                    f.write(struct.pack("<III",0x58334450,discovery_extent["score_rows"],discovery_extent["decision_rows"]))
                f.write(y[0].astype("<u4",copy=False).tobytes());f.flush();os.fsync(f.fileno())
            verified=history_device.commit(a,binary,manifest,stream,cp,table,a.output)
            lease.write_atomic(a.output/"history-discovery-diagnostic.json",dict(
                schema="x369.resident.history-discovery.v1",source_head=a.core_head,
                prepared_sha256=a.generation_prepared_sha256,training_identity=manifest["training_identity"],
                preflight_sha256=a.preflight_sha256,packet_sha256=packet_sha,table_sha256=sha(table),
                **discovery_extent,
                native_device_execution=True,physical_retirement_certified=False,
                end_to_end_seconds=time.perf_counter()-began,**verified,
                **{k:v for k,v in result.items() if k!="physical_retirement_certified"}))
            return
        if credit:
            verify_start=time.perf_counter()
            # No CPU-computed values enter the shader. After physical
            # readback verify every GPU row with the original native
            # consumer reference before publishing a normal checkpoint.
            values=result.pop("outputs");histories=result.pop("histories")
            if len(values)!=1 or histories or values[0].shape!=(packet["digits"],81 if packet["schema"]=="x369.credit-batch.v2" else 39366):
                raise RuntimeError("resident credit table extent")
            table=a.output/"gpu-credit.u32"
            with table.open("xb") as f:
                f.write(values[0].astype("<u4",copy=False).tobytes());f.flush();os.fsync(f.fileno())
            manifest2,stream2=credit_source(a)
            if manifest2!=manifest or stream2!=stream:raise RuntimeError("credit source changed")
            raw=subprocess.check_output([str(binary),"parallel-credit-commit",str(stream),
                manifest["training_identity"],str(a.credit_windows),str(table),str(a.output/"checkpoint"),
                "10000000","1000000000","24"],timeout=60)
            accepted=json.loads(raw)
            cp=a.output/"checkpoint"/accepted["checkpoint"]
            elapsed=time.perf_counter()-began
            lease.write_atomic(a.output/"credit-diagnostic.json",dict(schema="x369.resident.credit.v1",
                preflight_sha256=a.preflight_sha256,prepared_sha256=a.credit_prepared_sha256,
                source_head=a.core_head,packet_sha256=packet_sha,table_sha256=sha(table),
                checkpoint_sha256=sha(cp),native_device_execution=True,
                full_table_parity=True,credit_packet_schema=packet["schema"],physical_retirement_certified=False,
                end_to_end_seconds=elapsed,actual_training_transitions_per_second=accepted["tokens"]/elapsed,
                one_shot_benchmark=one_shot,counts_as_new_training=False if one_shot else None,
                source_plan_seconds=display.get("source_plan_seconds") if display is not None else None,
                resident_create_run_close_seconds=resident_seconds,
                terminal_verification_seconds=time.perf_counter()-verify_start,
                preparation_plus_child_seconds=elapsed+display["source_plan_seconds"] if one_shot else None,
                acceptance_includes_cpu_reference=True,**accepted,
                **{k:v for k,v in result.items() if k!="physical_retirement_certified"}))
            return
        if repair:
            if sha(plan/"dispatch.json")!=packet_sha or sha(plan/"oracle.json")!=oracle_sha:
                raise RuntimeError("repair plan changed")
            m2,s2,cp2=generation_source(a)
            if m2!=manifest or s2!=stream or cp2!=cp:raise RuntimeError("repair source changed")
            expected=json.loads((plan/"oracle.json").read_text())
            y=[v.tolist() for v in result.pop("outputs")];h=[v.tolist() for v in result.pop("histories")]
            if y!=expected["outputs"] or h!=expected["histories"]:
                raise RuntimeError("resident repair original frontier parity mismatch")
            rows=[row[i:i+4] for row in y[0] for i in range(0,len(row),4)]
            elapsed=time.perf_counter()-began
            accepted=sum(row[0]==1 for row in rows)
            lease.write_atomic(a.output/"repair-diagnostic.json",dict(schema="x369.resident.repair.v1",
                source_head=a.core_head,preflight_sha256=a.preflight_sha256,prepared_sha256=a.generation_prepared_sha256,
                checkpoint_sha256=a.generation_checkpoint_sha256,anchors_sha256=a.block_input_sha256,
                witness_sha256=a.repair_witness_sha256,requests_sha256=a.repair_requests_sha256,
                packet_sha256=packet_sha,oracle_sha256=oracle_sha,output_parity=True,
                native_device_execution=True,native_triples_checked=expected["native_triples_checked"],
                blocks=packet["blocks"],rounds=packet["rounds"],accepted_requests=accepted,
                empty_requests=sum(row[0]==2 for row in rows),frontier_refusals=sum(row[0]==3 for row in rows),
                not_attempted=sum(row[0]==0 for row in rows),changed_original_factors=sum(row[1] for row in rows if row[0]==1),
                zero_change_requests=sum(row[0]==1 and row[1]==0 for row in rows),
                end_to_end_seconds=elapsed,accepted_requests_per_second=accepted/elapsed,
                physical_retirement_certified=False,**{k:v for k,v in result.items() if k!="physical_retirement_certified"}))
            return
        if block:
            if sha(dispatch)!=packet_sha:raise RuntimeError("block dispatch changed")
            m2,s2,cp2=generation_source(a)
            if m2!=manifest or s2!=stream or cp2!=cp:raise RuntimeError("block source changed")
            values=result.pop("outputs");histories=result.pop("histories")
            if len(values)!=1 or histories or values[0].shape!=(packet["blocks"],packet["digits"]):
                raise RuntimeError("resident block root-mask extent")
            table=a.output/"gpu-block-masks.u32"
            with table.open("xb") as f:
                f.write(values[0].astype("<u4",copy=False).tobytes());f.flush();os.fsync(f.fileno())
            raw=subprocess.check_output([str(binary),"parallel-block-commit",str(stream),
                manifest["training_identity"],str(cp),str(a.block_input),str(table),
                "10000000","1000000000","24"],timeout=60)
            accepted=json.loads(raw);elapsed=time.perf_counter()-began
            lease.write_atomic(a.output/"block-diagnostic.json",dict(schema="x369.resident.block.v1",
                preflight_sha256=a.preflight_sha256,prepared_sha256=a.generation_prepared_sha256,
                checkpoint_sha256=a.generation_checkpoint_sha256,anchors_sha256=a.block_input_sha256,
                packet_sha256=packet_sha,table_sha256=sha(table),source_head=a.core_head,
                native_device_execution=True,root_mask_parity=True,physical_retirement_certified=False,
                blocks=packet["blocks"],length=packet["length"],end_to_end_seconds=elapsed,
                completed_unknown_tokens_per_second=accepted["completed_unknown_tokens"]/elapsed,
                **accepted,**{k:v for k,v in result.items() if k!="physical_retirement_certified"}))
            return
        if generation:
            if sha(plan/"oracle.json")!=oracle_sha or sha(plan/"dispatch.json")!=packet_sha:
                raise RuntimeError("generation plan changed")
            m2,s2,cp2=generation_source(a)
            if m2!=manifest or s2!=stream or cp2!=cp:raise RuntimeError("generation source changed")
            expected=json.loads((plan/"oracle.json").read_text())
            y=[v.tolist() for v in result.pop("outputs")]
            h=[v.tolist() for v in result.pop("histories")]
            if y!=expected["outputs"] or h!=expected["histories"]:
                raise RuntimeError("resident generation token/history parity mismatch")
            generated=[id for id,status in y[0] if status==1]
            gpu_seconds=result["submit_to_fence_ms"]/1000
            wall_seconds=result["wall_ms"]/1000
            lease.write_atomic(a.output/"generation-diagnostic.json",dict(schema="x369.resident.weld-generation.v1" if weld_requested(a) else "x369.resident.generation.v1",
                preflight_sha256=a.preflight_sha256,prepared_sha256=a.generation_prepared_sha256,
                checkpoint_sha256=a.generation_checkpoint_sha256,packet_sha256=packet_sha,oracle_sha256=oracle_sha,
                source_head=a.core_head,output_parity=True,history_parity=True,native_device_execution=True,
                prompt=a.generation_prompt,generated=generated,invalid_readout_stop=any(status==2 for _,status in y[0]),
                requested_steps=a.generation_steps,generated_tokens=len(generated),
                actual_generated_tokens_per_second=len(generated)/gpu_seconds if gpu_seconds>0 else None,
                resident_wall_tokens_per_second=len(generated)/wall_seconds if wall_seconds>0 else None,
                end_to_end_seconds=time.perf_counter()-began,physical_retirement_certified=False,
                **{k:v for k,v in result.items() if k!="physical_retirement_certified"}))
            return
        expected=json.loads((d/"oracle.json").read_text())
        y=[v.tolist() for v in result.pop("outputs")]
        h=[v.tolist() for v in result.pop("histories")]
        if y!=expected["outputs"] or h!=expected["histories"]:
            raise RuntimeError("resident selected output/history parity mismatch")
        lease.write_atomic(a.output/"diagnostic.json",dict(schema="x369.resident.diagnostic.v1",
            preflight_sha256=a.preflight_sha256,output_parity=True,history_parity=True,
            native_device_execution=True,physical_retirement_certified=False,
            matched_language_quality=False,**{k:v for k,v in result.items() if k!="physical_retirement_certified"}))

def parent(a):
    core,d,r=preflight(a)
    if a.credit_prepared is not None:credit_source(a)
    if a.generation_prepared is not None:generation_source(a)
    if a.guard_fd is not None:raise ValueError("guard is supervisor-owned")
    display=None;monitor=None
    if a.display_candidate is not None:
        from scripts.x369_packed_display_execution import validate_execution,DisplayProgress,wait_observed,publish_acceptance
        display=validate_execution(a,core,d,r,ROOT)
    a.output.mkdir(parents=True,exist_ok=False)
    # Old headless path is unchanged. The display path has independent
    # candidate/runtime/desktop evidence, not a caller-controlled env bypass.
    if display is None:os.environ["X369_REQUIRE_HEADLESS"]="1"
    else:
        monitor=DisplayProgress(display["device"],a.output)
    minutes=display["workload"]["minutes"] if display is not None else 0
    # Two bounded native acquisitions, with the original one-second fence
    # and unchanged per-native-command timeout; whole group gets its own bound.
    wait_limit=(display["duration_chain"]["target_seconds"]+180 if display is not None and "duration_chain" in display
        else 360 if display is not None and "chain" in display else 90 if not minutes else minutes*60+180)
    obs=SimpleNamespace(output=a.output,gfx803_observer_root=a.gfx803_observer_root,
        gfx803_observer_head=a.gfx803_observer_head,gfx803_observer_seconds=wait_limit+90)
    with passive_observation(obs,a.preflight_sha256):
        lease.GATE_OBSERVER=obs._gfx803_observer
        observer_id=obs._gfx803_observer.id
        try:
            if display is not None:obs._gfx803_observer.admit(wait_limit)
            with lease.begin_supervision() as token:
                if display is not None and validate_execution(a,core,d,r,ROOT)!=display:
                    raise ValueError("candidate changed under supervision")
                if monitor is not None:monitor.before()
                cmd=[sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],
                     "--child","--guard-fd",str(token.guard.fileno())]
                p=token.spawn(cmd,cwd=ROOT)
                try:
                    rc=p.wait(timeout=90) if monitor is None else wait_observed(p,monitor,obs._gfx803_observer,wait_limit)
                    if rc:raise subprocess.CalledProcessError(rc,cmd)
                finally:
                    primary=sys.exc_info()[1]
                    _,errors=lease.cleanup_supervised(p,token,monitor=monitor,primary=primary)
                    lease.require_cleanup(errors,primary)
        finally:
            lease.GATE_OBSERVER=None
            if monitor is not None:
                primary=sys.exc_info()[1]
                try:monitor.close()
                except Exception as exc:
                    if primary is None:raise
                    if hasattr(primary,"add_note"):primary.add_note("counter session cleanup: "+repr(exc))
    if display is not None:publish_acceptance(a,display,p.pid,observer_id)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("core","preflight","output","gfx803-observer-root"):
        p.add_argument("--"+n,type=Path,required=True)
    for n in ("core-head","preflight-sha256","gfx803-observer-head"):
        p.add_argument("--"+n,required=True)
    p.add_argument("--device-index",type=int,default=0)
    p.add_argument("--credit-prepared",type=Path)
    p.add_argument("--credit-prepared-sha256")
    p.add_argument("--credit-windows",type=int)
    p.add_argument("--credit-one-shot",action="store_true",help="explicit single-dispatch fixed-source benchmark; never new credit lineage")
    p.add_argument("--credit-campaign-minutes",type=int,choices=(5,10,30))
    p.add_argument("--credit-campaign-prior",type=Path)
    p.add_argument("--credit-campaign-prior-sha256")
    p.add_argument("--credit-campaign-generation-prior",type=Path)
    p.add_argument("--credit-campaign-generation-prior-sha256")
    p.add_argument("--generation-prepared",type=Path)
    p.add_argument("--generation-prepared-sha256")
    p.add_argument("--generation-checkpoint",type=Path)
    p.add_argument("--generation-checkpoint-sha256")
    p.add_argument("--generation-prompt",type=int,nargs="+")
    p.add_argument("--generation-steps",type=int)
    p.add_argument("--weld-qualification",type=Path)
    p.add_argument("--weld-qualification-sha256")
    p.add_argument("--weld-discovery",action="store_true")
    p.add_argument("--weld-reuse-workspace",action="store_true",help="exact streamed native successor, one retired workspace across shards")
    p.add_argument("--weld-discovery-prior",type=Path,help="actual fixed-source device discovery result directory")
    p.add_argument("--weld-discovery-prior-sha256",help="trusted exact device discovery receipt digest")
    p.add_argument("--weld-parent-prepared",type=Path)
    p.add_argument("--weld-next-prepared",type=Path,help="second genuine prepared extension in one bounded resident transaction")
    p.add_argument("--weld-next-prepared-sha256")
    p.add_argument("--weld-duration-campaign",type=Path,help="prepared N-acquisition campaign for one resident supervised child")
    p.add_argument("--weld-duration-campaign-sha256")
    p.add_argument("--weld-duration-seconds",type=int,choices=(900,1800,3600))
    p.add_argument("--weld-generation-prior",type=Path,help="observed read-only return before another prompt or a new device delta")
    p.add_argument("--weld-generation-prior-sha256")
    p.add_argument("--block-input",type=Path)
    p.add_argument("--block-input-sha256")
    p.add_argument("--repair-witness",type=Path)
    p.add_argument("--repair-witness-sha256")
    p.add_argument("--repair-requests",type=Path)
    p.add_argument("--repair-requests-sha256")
    p.add_argument("--prepare-display-plan",action="store_true",help="register bounded credit or actual-checkpoint generation; no GPU or lease mutation")
    p.add_argument("--display-candidate",type=Path)
    p.add_argument("--display-candidate-sha256")
    p.add_argument("--accept-residual-gpu-risk",action="store_true")
    p.add_argument("--display-icd",type=Path)
    p.add_argument("--display-driver",type=Path)
    p.add_argument("--display-driver-sha256")
    p.add_argument("--child",action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--guard-fd",type=int,help=argparse.SUPPRESS)
    a=p.parse_args()
    supplied=[a.credit_prepared is not None,a.credit_prepared_sha256 is not None,a.credit_windows is not None]
    if any(supplied) and not all(supplied):p.error('credit mode requires all three credit arguments')
    if a.credit_prepared is not None:a.credit_prepared=a.credit_prepared.resolve()
    common=[getattr(a,k) is not None for k in ('generation_prepared','generation_prepared_sha256',
        'generation_checkpoint','generation_checkpoint_sha256')]
    gen=[a.generation_prompt is not None,a.generation_steps is not None]
    block=[a.block_input is not None,a.block_input_sha256 is not None]
    if any(common+gen+block):
        if not all(common) or any(supplied) or not ((all(gen) and not any(block) and not a.weld_discovery) or (all(block) and not any(gen) and not a.weld_discovery) or
            (a.weld_discovery and not any(gen+block))):
            p.error('provide generation checkpoint/source plus either prompt/steps or block-input/hash, exclusive of credit mode')
        a.generation_prepared=a.generation_prepared.resolve();a.generation_checkpoint=a.generation_checkpoint.resolve()
        if a.block_input is not None:a.block_input=a.block_input.resolve()
    repair=[getattr(a,k) is not None for k in ("repair_witness","repair_witness_sha256","repair_requests","repair_requests_sha256")]
    if any(repair):
        if not all(repair) or not all(block) or not all(common) or any(gen+supplied):
            p.error("repair requires actual checkpoint, initial block anchors, complete witness and sparse request source")
        a.repair_witness=a.repair_witness.resolve();a.repair_requests=a.repair_requests.resolve()
    for name in ("core","preflight","output","gfx803_observer_root"):
        setattr(a,name,getattr(a,name).resolve())
    display=[a.display_icd is not None,a.display_driver is not None,a.display_driver_sha256 is not None]
    execution=[a.display_candidate is not None,a.display_candidate_sha256 is not None,a.accept_residual_gpu_risk]
    campaign=[a.credit_campaign_minutes is not None,a.credit_campaign_prior is not None,a.credit_campaign_prior_sha256 is not None]
    if any(campaign) and (not all(campaign) or not (a.prepare_display_plan or all(execution)) or not all(supplied)):
        p.error("campaign requires exact preceding accepted output and display plan")
    bridge=[a.credit_campaign_generation_prior is not None,a.credit_campaign_generation_prior_sha256 is not None]
    if any(bridge) and (not all(bridge) or not all(campaign)):
        p.error("generation bridge requires accepted campaign predecessor")
    if a.credit_one_shot and (not all(supplied) or any(campaign+bridge+common+gen+block+repair)
            or not (a.prepare_display_plan or all(execution))):
        p.error("one-shot benchmark requires display credit only, no campaign/predecessor")
    display_credit=all(supplied) and (all(campaign) or a.credit_windows==256 or a.credit_one_shot) and not any(common+gen+block+repair)
    display_generation=all(common) and (all(gen) or a.weld_discovery) and not any(supplied+block+repair+campaign+bridge)
    weld=[a.weld_qualification is not None,a.weld_qualification_sha256 is not None]
    if a.weld_discovery and not all(weld):p.error("weighted discovery requires exact combined predecessor")
    if a.weld_reuse_workspace:
        from scripts.x369_discovery_generation import STREAMED_CORES
        if not a.weld_discovery or a.core_head not in STREAMED_CORES:
            p.error("shared workspace requires exact streamed native discovery source")
    device_prior=[a.weld_discovery_prior is not None,a.weld_discovery_prior_sha256 is not None]
    if any(device_prior):
        if not all(device_prior+weld+gen+common) or a.weld_discovery or not display_generation or not (a.prepare_display_plan or all(execution)):
            p.error("actual device discovery predecessor requires exact integrated host lineage and supervised generation")
        a.weld_discovery_prior=a.weld_discovery_prior.resolve(strict=True)
    if a.weld_parent_prepared is not None:
        if not (a.weld_discovery or all(device_prior)):p.error("parent source requires device continuation or its observed generation")
        a.weld_parent_prepared=a.weld_parent_prepared.resolve(strict=True)
    duration_scope=[a.weld_duration_campaign is not None,a.weld_duration_campaign_sha256 is not None,
        a.weld_duration_seconds is not None]
    if any(duration_scope):
        from scripts.x369_discovery_generation import CHAIN_CORE
        if not all(duration_scope) or a.weld_next_prepared is not None or not a.weld_discovery or
            a.weld_parent_prepared is None or not a.weld_reuse_workspace or a.core_head!=CHAIN_CORE or
            not (a.prepare_display_plan or all(execution)):
            p.error("duration campaign requires exact streamed chained core, parent source and reviewed display path")
        a.weld_duration_campaign=a.weld_duration_campaign.resolve(strict=True)
    next_scope=[a.weld_next_prepared is not None,a.weld_next_prepared_sha256 is not None]
    if any(next_scope):
        from scripts.x369_discovery_generation import CHAIN_CORE
        if not all(next_scope) or not a.weld_discovery or a.weld_parent_prepared is None or not a.weld_reuse_workspace or a.core_head!=CHAIN_CORE or not (a.prepare_display_plan or all(execution)):
            p.error("two acquisitions require exact chained core and reviewed disjoint streamed continuation")
        a.weld_next_prepared=a.weld_next_prepared.resolve(strict=True)
    gen_bridge=[a.weld_generation_prior is not None,a.weld_generation_prior_sha256 is not None]
    if any(gen_bridge):
        if not all(gen_bridge) or not ((a.weld_discovery and a.weld_parent_prepared is not None) or all(device_prior)) or not (a.prepare_display_plan or all(execution)):
            p.error("read-only generation bridge requires a supervised device delta or actual-checkpoint generation")
        a.weld_generation_prior=a.weld_generation_prior.resolve(strict=True)
    if any(weld):
        if not all(weld) or not display_generation or not (a.prepare_display_plan or all(execution)):
            p.error("combined generation requires exact host qualification and existing supervised display path")
        a.weld_qualification=a.weld_qualification.resolve(strict=True)
    if any(execution) and (not all(execution) or a.prepare_display_plan or any(display)
            or not (display_credit or display_generation)):
        p.error("reviewed display credit/generation candidate, hash and explicit residual-risk consent required")
    if a.prepare_display_plan:
        if not all(display) or a.child or a.guard_fd is not None or not (display_credit or display_generation):
            p.error("display registration requires bounded credit or generation, explicit ICD/driver/hash, no child or guard")
        from scripts.x369_packed_display_plan import prepare
        print(json.dumps(prepare(a),sort_keys=True))
        return
    if any(display):p.error("display runtime arguments are registration-only")
    if a.child:child(a)
    else:parent(a)
if __name__=="__main__":main()
