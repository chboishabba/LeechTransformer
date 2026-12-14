"""Timed native credit acquisition over new, disjoint source ranges.

The GPU owns the per-range loss computation; Rust verifies and adds the
complete compact table. Python is orchestration only. A normal checkpoint
is published by the existing Rust terminal prefix/parity owner.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from scripts.x369_packed_display_plan import require,sha,validate_packet_extent,WINDOWS
from scripts.x369_packed_display_execution import loaded_runtime,duration_disposition
from scripts.x369_credit_session import CreditSession

def save_table(path,raw):
    with path.open("xb") as f:
        f.write(raw);f.flush();os.fsync(f.fileno())

def execute(a,core,d,r,display):
    from scripts import x369_device_lease as lease
    from scripts.x369_resident_supervised_acceptance import credit_source
    from gpu_dashi_x369_packet import validate_credit_packet
    from gpu_dashi_x369_resident import ResidentX369
    from gpu_dashi_shader_build import build
    from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
    from scripts.x369_nix_radv_runtime import loaded_identity
    loaded_identity(display["runtime"],driver_required=False)

    manifest,stream=credit_source(a)
    w=display["workload"];start=w["start"];cursor=start
    prior=Path(w["prior"])/"gpu-credit.u32"
    require(sha(prior)==w["prior_table_sha256"],"exact original cumulative predecessor")
    cumulative=prior;digest=sha(prior)
    binary=d/"rust"/"release"/"x369_corpus"
    shader_sha=r["credit_spv_sha256"]
    code,_=build("x369_ternary_credit_batch","u32")
    require(hashlib.sha256(code).hexdigest()==shader_sha,"runtime credit shader identity")
    began=time.perf_counter();new_transitions=0;gpu_ms=0.;count=0
    batch_root=a.output/"ranges";batch_root.mkdir(exist_ok=False)
    timings={k:0.0 for k in ("native_plan","packet_validation_io","resident_create","resident_run","resident_close","delta_io","native_merge","receipt_io")}
    session_start=time.perf_counter()
    with CreditSession([binary,"parallel-credit-session",stream,batch_root,start,w["max_windows"],prior],start,w["max_windows"]) as session, lease.device_session() as owner:
        session_setup_seconds=time.perf_counter()-session_start
        owner.arm(stage="resident_x369_campaign_create",packet_sha256=display["packet_sha256"],
            shader_sha256=shader_sha,source_head=a.core_head)
        handles=create_vulkan_handles(VulkanDispatchConfig(device_index=a.device_index,
            memory_mode="device_local",expected_pci_bdf=owner.device,
            queue_policy=display["queue_policy"]["policy"]))
        try:identity=loaded_runtime(handles,display["runtime"])
        except BaseException:
            handles.close();raise
        lease.write_atomic(a.output/"display-runtime.json",identity)
        active_start=time.perf_counter();deadline=active_start+w["minutes"]*60
        while cursor<w["max_windows"] and time.perf_counter()<deadline:
            end=min(cursor+WINDOWS,w["max_windows"])
            sub=batch_root/f"{cursor:08d}-{end:08d}";sub.mkdir(exist_ok=False)
            t=time.perf_counter()
            raw=session.request("plan")
            phase=time.perf_counter();timings["native_plan"]+=phase-t
            if count==0:
                require(hashlib.sha256(raw).hexdigest()==display["packet_sha256"],
                    "first actual range differs from registered bytes")
            packet=json.loads(raw);validate_packet_extent(packet,end-cursor);validate_credit_packet(packet)
            save_table(sub/"dispatch.json",raw)
            timings["packet_validation_io"]+=time.perf_counter()-phase
            owner.stage("resident_x369_campaign_submit")
            phase=time.perf_counter()
            resident=ResidentX369(handles,packet,diagnostic=False,
                expected_shader_sha256=shader_sha,
                fence_timeout_ns=display["queue_policy"]["fence_timeout_ns"])
            timings["resident_create"]+=time.perf_counter()-phase
            phase=time.perf_counter()
            result=resident.run()
            timings["resident_run"]+=time.perf_counter()-phase
            owner.stage("resident_x369_campaign_retire")
            phase=time.perf_counter()
            resident.close()
            timings["resident_close"]+=time.perf_counter()-phase
            phase=time.perf_counter()
            values=result.pop("outputs");histories=result.pop("histories")
            require(len(values)==1 and not histories and values[0].shape==(7,81),"actual GPU range table extent")
            delta_path=sub/"delta.u32";save_table(delta_path,values[0].astype("<u4",copy=False).tobytes())
            require(sha(cumulative)==digest,"previous cumulative table changed")
            merged=sub/"cumulative.u32"
            timings["delta_io"]+=time.perf_counter()-phase
            owner.stage("resident_x369_campaign_native_merge")
            phase=time.perf_counter()
            raw=session.request("merge")
            verified=json.loads(raw)
            timings["native_merge"]+=time.perf_counter()-phase
            phase=time.perf_counter()
            require(verified["start"]==cursor and verified["end"]==end and
                verified["new_windows"]==end-cursor and verified["new_transitions"]==packet["transitions"] and
                verified["verified_gpu_rows"]==567 and merged.stat().st_size==2268,
                "exact native range verification and merge")
            cumulative=merged;digest=sha(merged)
            lease.write_atomic(sub/"receipt.json",dict(schema="x369.resident.credit-range.v1",
                start=cursor,end=end,dispatch_sha256=sha(sub/"dispatch.json"),
                delta_sha256=sha(delta_path),cumulative_sha256=digest,
                new_transitions=packet["transitions"],seconds=time.perf_counter()-t,
                device_submit_to_fence_ms=result["submit_to_fence_ms"],
                physical_retirement_certified=False))
            timings["receipt_io"]+=time.perf_counter()-phase
            cursor=end;new_transitions+=packet["transitions"];count+=1
            gpu_ms+=result["submit_to_fence_ms"]
        active_seconds=time.perf_counter()-active_start
        outcome=duration_disposition(w["minutes"],active_seconds,cursor,w["max_windows"])
        finish_start=time.perf_counter()
        session.finish(cursor)
        session_finish_seconds=time.perf_counter()-finish_start
        owner.stage("resident_x369_campaign_close")
        handles.close()
        require(count>0 and cursor>start and sha(cumulative)==digest,"nonempty new training evidence")
        manifest2,stream2=credit_source(a)
        require(manifest2==manifest and stream2==stream,"actual source changed during campaign")
        table=a.output/"gpu-credit.u32";save_table(table,cumulative.read_bytes())
        owner.stage("resident_x369_campaign_terminal_replay")
        raw=subprocess.check_output([str(binary),"parallel-credit-commit",str(stream),
            manifest["training_identity"],str(cursor),str(table),str(a.output/"checkpoint"),
            "10000000","1000000000","24"],timeout=90)
        accepted=json.loads(raw);cp=a.output/"checkpoint"/accepted["checkpoint"]
        require(accepted["windows"]==cursor and accepted["tokens"]>=new_transitions and cp.is_file(),
            "actual original cumulative terminal checkpoint")
        elapsed=time.perf_counter()-began
        lease.write_atomic(a.output/"credit-diagnostic.json",dict(schema="x369.resident.credit.v1",
            preflight_sha256=a.preflight_sha256,prepared_sha256=a.credit_prepared_sha256,
            source_head=a.core_head,packet_sha256=display["packet_sha256"],table_sha256=sha(table),
            checkpoint_sha256=sha(cp),native_device_execution=True,full_table_parity=True,
            credit_packet_schema="x369.credit-batch.v2",campaign_minutes=w["minutes"],
            prior_windows=start,new_windows=cursor-start,new_transitions=new_transitions,
            disjoint_ranges=count,active_seconds=active_seconds,end_to_end_seconds=elapsed,
            actual_training_transitions_per_second=new_transitions/elapsed,
            active_training_transitions_per_second=new_transitions/active_seconds,
            device_submit_to_fence_ms=gpu_ms,
            native_credit_session="x369.credit-session.v1",
            session_setup_seconds=session_setup_seconds,session_finish_seconds=session_finish_seconds,
            active_phase_seconds=timings,
            active_unattributed_seconds=active_seconds-sum(timings.values()),
            max_windows=w["max_windows"],**outcome,
            acceptance_includes_cpu_reference=True,physical_retirement_certified=False,
            **accepted))
