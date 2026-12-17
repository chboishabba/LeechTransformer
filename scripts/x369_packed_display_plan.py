"""Host-only registration of the first packed display-active qualification.

Reuse the pinned graphics_compute_required policy from the original
x369_queue_transition owner. This candidate is NOT admission. The old
headless execution path is deliberately untouched. No Vulkan calls,
lease mutations, driver loads or display service changes.
"""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

QUEUE_POLICY={"policy":"graphics_compute_required","fence_timeout_ns":1_000_000_000}
OBSERVER_HEAD="0d320de39ff19073bfd14c0de2fe3bf878b74c3d"
WINDOWS=256
ENV_KEYS=("VK_DRIVER_FILES","VK_ICD_FILENAMES","VK_ADD_DRIVER_FILES",
          "VK_LOADER_DRIVERS_SELECT","VK_LOADER_DRIVERS_DISABLE","RADV_QUEUE_DISABLE",
          "LD_LIBRARY_PATH","LD_PRELOAD")

def require(ok,message):
    if not ok:raise ValueError(message)

def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def git(root,*args):
    return subprocess.check_output(["git","-C",str(root),*args],timeout=10,text=True).strip()

def exact_tree(root,head):
    require(git(root,"rev-parse","HEAD")==head,"exact source head required")
    require(not git(root,"status","--porcelain","--untracked-files=no"),"tracked source modified")
    return head

def runtime_identity(icd,driver,driver_sha,env,*,require_nix=True):
    """Bind explicit on-disk runtime, not a claim about loaded libraries."""
    icd=Path(icd).resolve(strict=True);driver=Path(driver).resolve(strict=True)
    require(not env.get("RADV_QUEUE_DISABLE"),"queue override is not the donor policy")
    require(not any(env.get(k) for k in ("VK_ADD_DRIVER_FILES","VK_LOADER_DRIVERS_SELECT",
          "VK_LOADER_DRIVERS_DISABLE","LD_PRELOAD")),"unexpected runtime override")
    declared=[env.get(k) for k in ("VK_DRIVER_FILES","VK_ICD_FILENAMES") if env.get(k)]
    require(declared and all(v==str(icd) for v in declared),"explicit single ICD required")
    manifest=json.loads(icd.read_text())
    library=Path(manifest["ICD"]["library_path"])
    require(library.is_absolute() and library.resolve(strict=True)==driver,"ICD driver identity")
    require(sha(driver)==driver_sha,"RADV bytes differ from requested runtime")
    runtime=dict(icd=str(icd),icd_sha256=sha(icd),driver=str(driver),driver_sha256=driver_sha,
                env={k:env.get(k) for k in ENV_KEYS},kernel=os.uname().release,
                loaded_library_verified=False)
    if require_nix:
        from scripts.x369_nix_radv_runtime import read_runtime
        runtime["nix_closure"]=read_runtime(env,icd,driver)
    return runtime

ONE_SHOT_LIMIT=1_000_000  # same exact native packet and credit bound; larger source not yet qualified

def validate_packet_extent(packet, windows=WINDOWS, *, one_shot=False):
    require(packet.get("schema")=="x369.credit-batch.v2" and
        packet.get("vocab")==2048 and packet.get("width")==384 and
        packet.get("digits")==7 and packet.get("windows")==windows and
        type(windows) is int and 1<=windows<=(ONE_SHOT_LIMIT if one_shot else WINDOWS) and
        type(packet.get("transitions")) is int and windows<=packet["transitions"]<=2*windows,
        "bounded original ablated credit range")
    counts=packet.get("counts")
    require(isinstance(counts,list) and len(counts)==252 and
        all(type(v) is int and 0<=v<=windows for v in counts),"packed histogram extent")
    for i in range(7):
        require(sum(counts[i*36:i*36+9])==windows and
            sum(counts[i*36+9:(i+1)*36])==packet["transitions"]-windows,"histogram mass")

def prepare(a):
    import tempfile
    with tempfile.TemporaryDirectory(prefix="x369-discovery-") as tmp:
        return _prepare(a,Path(tmp))

def _prepare(a,stage):
    # Import existing receipt/source admission owners. They do not load
    # Vulkan. Display execution is separately supervised and qualified.
    from scripts.x369_resident_supervised_acceptance import preflight,credit_source,generation_source,generation_plan,weld_requested,ROOT
    from scripts.x369_gfx803_observer import pinned_source
    from scripts import x369_device_lease as lease
    registration_start=time.perf_counter()
    registration_start_ns=time.monotonic_ns()
    core,d,r=preflight(a)
    from scripts.x369_packed_display_execution import require_new_host_gate,campaign_scope,generation_scope,snapshot
    require_new_host_gate(r)
    subprocess.run([__import__("sys").executable,"-m","unittest",
        "tests.test_x369_packed_display_plan","tests.test_x369_packed_display_execution","tests.test_x369_kwin_fdinfo_helper","tests.test_x369_nix_radv_runtime","tests.test_x369_discovery_generation","tests.test_x369_history_archive","tests.test_x369_history_chain"],
        cwd=ROOT,check=True,timeout=90)
    source_head=git(ROOT,"rev-parse","HEAD")
    exact_tree(ROOT,source_head);exact_tree(core,a.core_head)
    tree=ast.parse((core/"gpu_vulkan_dispatcher.py").read_text())
    require(any(isinstance(n,ast.FunctionDef) and n.name=="select_compute_family" for n in tree.body),
        "restored explicit queue policy required")
    require(a.gfx803_observer_head==OBSERVER_HEAD,"existing exact observer owner")
    generation=a.generation_prepared is not None
    require(not generation or (a.block_input is None and a.repair_requests is None),"generation, not block repair")
    if generation:manifest,stream,cp=generation_source(a)
    else:manifest,stream=credit_source(a)
    runtime=runtime_identity(a.display_icd,a.display_driver,a.display_driver_sha256,os.environ)
    binary=d/"rust"/"release"/"x369_corpus"
    # Read-only snapshot; do not lock, recover or mutate the lease.
    local=lease.local_lease();before=local.check_current_cold_boot()
    require(isinstance(before,dict) and local.state.is_file(),"existing lease receipt required")
    lease_sha=sha(local.state)
    from scripts import x369_history_device_discovery as history_device
    discovery=history_device.requested(a)
    from scripts import x369_history_chain as chain
    chained=chain.requested(a)
    if discovery:
        import tempfile
        workload=generation_scope(a,local,source_head,cp,admitted_source=(manifest,stream,cp))
        if "discovery_driver_sha256" in workload:
            require(runtime["driver_sha256"]==workload["discovery_driver_sha256"],"same admitted discovery driver")
        from scripts.x369_discovery_generation import PACKED_DISCOVERY_CORE,LEGACY_PACKED_CORE,PREV_WIRE_CORE
        sealed=a.core_head==PACKED_DISCOVERY_CORE and history_device.extension(a)
        if sealed:
            if chained:chain_info,raw,next_raw=chain.register(a,binary,manifest,stream,cp,stage)
            else:
                history_device.reopen_predecessor(a,binary,manifest,cp)
                record,raw=history_device.seal(binary,manifest,stream,a.generation_prepared/"development.tokens",
                    cp,manifest["extension"]["parent_training_identity"],stage/"first")
        else:
            tmp=stage
            if chained:chain_info,raw,next_raw=chain.register(a,binary,manifest,stream,cp,Path(tmp))
            else:
                from scripts.x369_discovery_generation import PACKED_DISCOVERY_CORE,LEGACY_PACKED_CORE
                name="dispatch.bin" if a.core_head in (PACKED_DISCOVERY_CORE,LEGACY_PACKED_CORE,PREV_WIRE_CORE) else "dispatch.json"
                raw=history_device.plan(a,binary,manifest,stream,cp,Path(tmp)/name)
        import importlib.util
        spec=importlib.util.spec_from_file_location("admitted_history_discovery_packet",core/"gpu_dashi_x369_packet.py")
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        if a.core_head==PACKED_DISCOVERY_CORE:require(raw.startswith(b"X369DP01"),"packed discovery required")
        packet=getattr(mod,"decode_history_discovery",json.loads)(raw)
        shards,scope=mod.history_discovery_shards(packet)
        if chained:
            n,stages,cap=chain.packets(a,dict(chain=chain_info,packet_sha256=hashlib.sha256(raw).hexdigest()),manifest,mod,raw,next_raw,first_stage=(shards,scope))
            scope.update(chain=chain_info,next_extent=stages[1][1],discovery_workspace_capacity=cap)
        elif workload.get("reuse_discovery_workspace"):
            scope["discovery_workspace_capacity"]=list(mod.admitted_discovery_capacity([(shards,scope)]) if hasattr(mod,"admitted_discovery_capacity") else mod.discovery_workspace_capacity(s["packet"] for s,_ in shards))
        prepared=a.generation_prepared_sha256;shader=r["history_discovery_spv_sha256"]
    elif generation:
        import tempfile
        workload=generation_scope(a,local,source_head,cp)
        if "discovery_driver_sha256" in workload:
            require(runtime["driver_sha256"]==workload["discovery_driver_sha256"],"same admitted discovery driver")
        with tempfile.TemporaryDirectory(prefix="x369-display-generation-") as tmp:
            plan_dir=Path(tmp)/"plan"
            generation_plan(a,binary,manifest,stream,cp,plan_dir)
            raw=(plan_dir/"dispatch.json").read_bytes();oracle=(plan_dir/"oracle.json").read_bytes()
        packet=json.loads(raw)
        require(packet["schema"]==("x369.weld-generation.v1" if weld_requested(a) else "x369.generation.v1") and packet["steps"]==a.generation_steps,
            "actual bounded generation plan")
        prepared=a.generation_prepared_sha256;shader=r["weld_generation_spv_sha256" if weld_requested(a) else "generation_spv_sha256"]
        scope=dict(requested_steps=a.generation_steps,oracle_sha256=hashlib.sha256(oracle).hexdigest())
    else:
        workload=campaign_scope(a,local,source_head)
        first=workload["first_end"]-workload["start"]
        cmd=[str(binary),"parallel-credit-range-plan",str(stream),str(workload["start"]),str(workload["first_end"])] if workload["minutes"] else [
            str(binary),"parallel-credit-plan",str(stream),str(first)]
        plan_start=time.perf_counter()
        raw=subprocess.check_output(cmd,timeout=30)
        plan_seconds=time.perf_counter()-plan_start
        packet=json.loads(raw);validate_packet_extent(packet,first,one_shot=workload.get("kind")=="one-shot-benchmark")
        prepared=a.credit_prepared_sha256;shader=r["credit_spv_sha256"]
        scope=dict(windows=first,transitions=packet["transitions"],input_bytes=1008,output_bytes=2268,source_plan_seconds=plan_seconds)
    require(local.check_current_cold_boot()==before and sha(local.state)==lease_sha,"lease changed during capture")
    desktop=subprocess.check_output(["systemctl","show","display-manager.service",
        "--property=ActiveState","--value"],timeout=5,text=True).strip()
    require(desktop=="active","display continuity required for this candidate")
    display_client=snapshot(local.device)  # fail before any GPU initialization if unsupported
    observer=pinned_source(a.gfx803_observer_root,a.gfx803_observer_head)
    # Reopen source and all runtime bytes before publishing. This is not
    # independently witnessed desktop progress or operational authority.
    require(runtime_identity(a.display_icd,a.display_driver,a.display_driver_sha256,os.environ)==runtime,
        "runtime changed during capture")
    exact_tree(ROOT,source_head);exact_tree(core,a.core_head)
    preflight(a)
    if generation:generation_source(a)
    else:credit_source(a)
    require(local.check_current_cold_boot()==before and sha(local.state)==lease_sha,
        "lease changed before candidate publication")
    a.output.mkdir(parents=True,exist_ok=False)
    # Keep the established receipt-relative filename; X369DP01 magic selects
    # the packed decoder. No JSON serialization of packed numeric rows.
    if discovery and sealed:
        import shutil
        shutil.copytree(stage,a.output/"preview")
        scope["registration_start_ns"]=registration_start_ns
        if not chained:scope["native_preview"]=record
    packet_path=a.output/"dispatch.json"
    with packet_path.open("xb") as f:f.write(raw)
    if chained:
        with (a.output/"next-dispatch.json").open("xb") as f:f.write(next_raw)
        scope["chain_registration_seconds"]=time.perf_counter()-registration_start
    if generation and not discovery:
        with (a.output/"oracle.json").open("xb") as f:f.write(oracle)
    plan=dict(schema="x369.packed-display-candidate.v2",source_head=source_head,core_head=a.core_head,
        preflight_sha256=a.preflight_sha256,prepared_sha256=prepared,
        training_identity=manifest["training_identity"],packet_sha256=sha(packet_path),
        shader_sha256=shader,binary_sha256=sha(binary),
        queue_policy=QUEUE_POLICY,device=local.device,boot_id=local.boot_id,
        lease_sha256=lease_sha,lease_status=before.get("status"),runtime=runtime,
        observer_head=OBSERVER_HEAD,observer_sha256=hashlib.sha256(observer).hexdigest(),
        display_manager=desktop,display_client=display_client,captured_monotonic_ns=time.monotonic_ns(),
        workload=workload,**scope,
        gpu_executed=False,device_created=False,gpu_run_admitted=False,
        physical_retirement_certified=False,desktop_progress_verified=False,
        scope="registration only; needs independent current operational review")
    lease.write_atomic(a.output/"candidate.json",plan)
    return plan
