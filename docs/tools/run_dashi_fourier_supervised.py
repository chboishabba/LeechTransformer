"""One exact physical Fourier correctness child under the existing host-wide lease.

Use only after independent operational admission. No recovery or lease clearing.
Trace actual pipeline inputs before the driver call; no GPU fallback.
"""
import argparse,contextlib,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from types import SimpleNamespace
from x369_native_crash_audit import need,sha,read,git,exact_checkout,LEASE_HEAD,RADV

CORE="59fe9d50f21ac4c78a8bc455897e930a38ac79ea"
SIZES=(27,4096,729,17,127,1009,19683,65536)
def build_identity(path):
    path=Path(path).resolve(strict=True);q=read(path)
    need(q["status"]=="PASS_NATIVE_BUILD_ONLY" and q["physical_execution"] is False
        and q["vkfft"]["strict_contract_version"]==4,"fresh strict native build receipt")
    need([s["name"] for s in q["steps"]]==["rust-test","rust-release","rust-cli","vkfft-build","vkfft-import"]
        and all(s["status"]=="PASS" for s in q["steps"]),"complete native build steps")
    for key in ("rust","vkfft"):
        p=Path(q[key]["path"]).resolve(strict=True)
        need(p.is_file() and p.is_relative_to(path.parent) and sha(p)==q[key]["sha256"],"actual freshly built "+key)
    return dict(receipt_sha256=sha(path),rust=q["rust"],vkfft=q["vkfft"])
def icd_identity(path):
    p=Path(path).resolve(strict=True);q=read(p);lib=Path(q["ICD"]["library_path"])
    need(lib.is_absolute() and lib.is_file() and sha(lib)==RADV,"exact isolated RADV binary")
    return dict(icd=str(p),icd_sha256=sha(p),library=str(lib.resolve()),library_sha256=RADV)
def result_check(row,n,fp64):
    dtype="complex128" if fp64 else "complex64";tol=3e-12 if fp64 else 3e-5
    need(row["status"]=="PASS" and row["backend"]=="vulkan" and row["dtype"]==dtype
        and row["checks"]==18 and row["refusals"]==22
        and 0<=row["max_relative_l2"]<=tol,"original Fourier full correctness and lifetime receiver")
    return row
def setup(a):
    l=exact_checkout(a.lease_root,LEASE_HEAD);c=exact_checkout(a.core_root,CORE)
    sys.path[:0]=[str(l),str(c)]
    b=build_identity(a.native_receipt);i=icd_identity(a.icd)
    return l,c,b,i
def append(path,row):
    with path.open("a") as f:
        f.write(json.dumps(row,allow_nan=False)+"\n");f.flush();os.fsync(f.fileno())
def instrument(vk,trace,device,driver):
    """Observe actual Vulkan API calls; not a kernel submission inventory."""
    modules={};descriptors={};layouts={};seq=0;counts={"submit":0,"wait":0,"idle":0,"destroy_device":0}
    def event(kind,**kw):
        nonlocal seq
        seq+=1;append(trace,dict(seq=seq,kind=kind,pid=os.getpid(),monotonic_ns=time.monotonic_ns(),**kw))
    def ptr(v):return int(vk.ffi.cast("uintptr_t",v))
    original_instance=vk.vkCreateInstance
    def instance(*args,**kw):
        event("vkCreateInstance.begin");r=original_instance(*args,**kw)
        event("vkCreateInstance.return");return r
    vk.vkCreateInstance=instance
    original_device=vk.vkCreateDevice
    def create_device(physical,info,allocator,*args,**kw):
        need(int(info.queueCreateInfoCount)==1,"one original device queue")
        q=info.pQueueCreateInfos[0];family=int(q.queueFamilyIndex)
        props=vk.vkGetPhysicalDeviceQueueFamilyProperties(physical)
        need(0<=family<len(props) and int(q.queueCount)==1,"actual queue family")
        flags=int(props[family].queueFlags)
        both=vk.VK_QUEUE_GRAPHICS_BIT|vk.VK_QUEUE_COMPUTE_BIT
        # Refuse instead of changing the original receiver's selection.
        need(family==0 and flags&both==both,"previously qualified graphics/compute family 0")
        event("vkCreateDevice.begin",queue_family=family,queue_flags=flags,
            shader_float64=bool(info.pEnabledFeatures!=vk.ffi.NULL and info.pEnabledFeatures.shaderFloat64))
        r=original_device(physical,info,allocator,*args,**kw)
        event("vkCreateDevice.return");return r
    vk.vkCreateDevice=create_device
    original_descriptor=vk.vkCreateDescriptorSetLayout
    def descriptor(d,info,allocator):
        need(info.pNext==vk.ffi.NULL,"unextended original descriptor layout")
        bindings=[]
        for i in range(int(info.bindingCount)):
            b=info.pBindings[i]
            need(b.pImmutableSamplers==vk.ffi.NULL,"original storage-buffer binding")
            bindings.append(dict(binding=int(b.binding),descriptor_type=int(b.descriptorType),
                count=int(b.descriptorCount),stage_flags=int(b.stageFlags)))
        row=dict(flags=int(info.flags),bindings=bindings)
        event("descriptor_layout.begin",description=row)
        h=original_descriptor(d,info,allocator);descriptors[ptr(h)]=row
        event("descriptor_layout.return",handle=ptr(h));return h
    vk.vkCreateDescriptorSetLayout=descriptor
    original_layout=vk.vkCreatePipelineLayout
    def layout(d,info,allocator):
        need(info.pNext==vk.ffi.NULL,"unextended original pipeline layout")
        row=dict(flags=int(info.flags),sets=[descriptors[ptr(info.pSetLayouts[i])] for i in range(int(info.setLayoutCount))],
            push_ranges=[dict(stage_flags=int(info.pPushConstantRanges[i].stageFlags),
                offset=int(info.pPushConstantRanges[i].offset),size=int(info.pPushConstantRanges[i].size))
                for i in range(int(info.pushConstantRangeCount))])
        event("pipeline_layout.begin",description=row)
        h=original_layout(d,info,allocator);layouts[ptr(h)]=row
        event("pipeline_layout.return",handle=ptr(h));return h
    vk.vkCreatePipelineLayout=layout
    original_enum=vk.vkEnumeratePhysicalDevices
    def enumerate_devices(instance):
        devices=original_enum(instance)
        need(len(devices)==1,"exact single Vulkan physical device")
        p=vk.vkGetPhysicalDeviceProperties(devices[0]);sysdev=Path("/sys/bus/pci/devices")/device
        need(p.vendorID==0x1002 and p.deviceID==int((sysdev/"device").read_text(),16),"AMD physical device identity")
        # The lease already requires one AMD DRM card. Reject alternate ICDs.
        mapped={line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
            if "libvulkan_radeon.so" in line and line.split()[-1].startswith("/")}
        need(mapped=={driver["library"]} and sha(driver["library"])==RADV,"actual mapped RADV identity")
        event("physical_device",vendor=int(p.vendorID),device_id=int(p.deviceID))
        return devices
    vk.vkEnumeratePhysicalDevices=enumerate_devices
    original_shader=vk.vkCreateShaderModule
    def shader(d,info,allocator):
        code=bytes(vk.ffi.buffer(info.pCode,int(info.codeSize)))
        need(len(code)>=20 and code[:4]==b"\x03\x02\x23\x07","actual shader module bytes")
        h=hashlib.sha256(code).hexdigest();p=trace.parent/(h+".spv")
        if p.exists():need(sha(p)==h,"existing shader artifact")
        else:
            with p.open("xb") as f:f.write(code);f.flush();os.fsync(f.fileno())
        event("shader_module.begin",sha256=h,bytes=len(code))
        m=original_shader(d,info,allocator);modules[ptr(m)]=h
        event("shader_module.return",sha256=h);return m
    vk.vkCreateShaderModule=shader
    original_pipeline=vk.vkCreateComputePipelines
    def pipeline(d,cache,count,infos,allocator,*args,**kw):
        q=[]
        for i in range(count):
            stage=infos[i].stage
            need(infos[i].pNext==vk.ffi.NULL and stage.pNext==vk.ffi.NULL
                and stage.pSpecializationInfo==vk.ffi.NULL,"original unextended compute pipeline")
            q.append(dict(shader_sha256=modules[ptr(stage.module)],entry=vk.ffi.string(stage.pName).decode(),
                stage=int(stage.stage),stage_flags=int(stage.flags),flags=int(infos[i].flags),
                layout=layouts[ptr(infos[i].layout)],specialization_present=False))
        event("compute_pipeline.begin",pipelines=q)
        r=original_pipeline(d,cache,count,infos,allocator,*args,**kw)
        event("compute_pipeline.return",pipelines=q);return r
    vk.vkCreateComputePipelines=pipeline
    pending=set()
    def success(r,key):
        need(r is None or r==vk.VK_SUCCESS,"successful original "+key)
    original_submit=vk.vkQueueSubmit
    def submit(queue,count,infos,fence):
        f=ptr(fence);need(f!=0 and f not in pending,"fresh application fence")
        event("submit.begin",fence=f,submit_count=int(count))
        # Mark debt before entering the driver, never after an ambiguous return.
        pending.add(f)
        r=original_submit(queue,count,infos,fence);success(r,"submit")
        counts["submit"]+=1;event("submit.return",fence=f);return r
    vk.vkQueueSubmit=submit
    original_wait=vk.vkWaitForFences
    def wait(d,count,fences,wait_all,timeout):
        fs=[ptr(fences[i]) for i in range(int(count))]
        need(fs and len(fs)==len(set(fs)) and set(fs)<=pending and wait_all==vk.VK_TRUE
            and 0<int(timeout)<=90_000_000_000,"bounded exact application fence debt")
        event("wait.begin",fences=fs,timeout_ns=int(timeout))
        r=original_wait(d,count,fences,wait_all,timeout);success(r,"wait")
        pending.difference_update(fs);counts["wait"]+=1;event("wait.return",fences=fs);return r
    vk.vkWaitForFences=wait
    original_idle=vk.vkDeviceWaitIdle
    def idle(d):
        need(not pending,"all original application fences already retired")
        event("idle.begin");r=original_idle(d);success(r,"idle")
        counts["idle"]+=1;event("idle.return");return r
    vk.vkDeviceWaitIdle=idle
    original_destroy=vk.vkDestroyDevice
    def destroy(d,allocator):
        need(not pending and counts["idle"]==1,"checked idle before device destroy")
        event("destroy_device.begin");r=original_destroy(d,allocator)
        counts["destroy_device"]+=1;event("destroy_device.return");return r
    vk.vkDestroyDevice=destroy
    return event,counts
def worker(a):
    lroot,core,b,driver=setup(a);out=a.output.resolve(strict=True);start=read(out/"run-start.json")
    from scripts.x369_device_lease import device_session,write_atomic
    from scripts.x369_group_supervision import group_identity
    group_identity(os.getpid(),int(os.environ["X369_GROUP_SUPERVISOR_FD"]))
    need(start["core_head"]==CORE and start["lease_head"]==LEASE_HEAD and start["build"]==b
        and start["driver"]==driver and start["size"]==a.size and start["fp64"]==a.fp64
        and not (out/"child.json").exists(),"exact one-child authority")
    with device_session() as l:
        l.check_current_cold_boot()
        need(sha(l.state)==start["prior_lease_sha256"] and l.boot_id==start["boot_id"],"exact predecessor lease")
        # Arm BEFORE importing Vulkan or any native Fourier entry point.
        l.arm(source_head=CORE,spec_sha256=sha(out/"run-start.json"),output=str(out),stage="fourier.physical.begin")
        import gpu_vulkan_dispatcher as dispatch
        import check_dashi_fourier_gpu as receiver
        need(Path(dispatch.__file__).resolve().is_relative_to(core) and Path(receiver.__file__).resolve().is_relative_to(core),"exact native receiver imports")
        vk=dispatch.vk;need(vk is not None,"actual Vulkan binding")
        event,counts=instrument(vk,out/"vulkan-api.jsonl",l.device,driver)
        close=dispatch.VulkanHandles.close
        def checked_close(h):
            # Generation seal remains in original close. Additional checked
            # idle return provides explicit positive ordinary teardown evidence.
            vk.vkDeviceWaitIdle(h.device)
            close(h)
            event("handles.closed")
        dispatch.VulkanHandles.close=checked_close
        sys.argv=[str(core/"check_dashi_fourier_gpu.py"),"--rust",b["rust"]["path"],"--device","0","--sizes",str(a.size)]
        if a.fp64:sys.argv.append("--fp64")
        with (out/"receiver.jsonl").open("x") as f,contextlib.redirect_stdout(f):
            receiver.main();f.flush();os.fsync(f.fileno())
        rows=[json.loads(s) for s in (out/"receiver.jsonl").read_text().splitlines() if s.strip()]
        r=result_check(rows[-1],a.size,a.fp64)
        need(counts["submit"]>0 and counts["wait"]==counts["submit"] and counts["idle"]==counts["destroy_device"]==1,
            "actual compute and checked device teardown")
        need(build_identity(a.native_receipt)==b and icd_identity(a.icd)==driver,"unchanged native identities")
        exact_checkout(core,CORE)
        l.stage("fourier.physical.return")
        write_atomic(out/"child.json",dict(schema="dashi.supervised-fourier-child.v1",pid=os.getpid(),
            boot_id=l.boot_id,core_head=CORE,plan_sha256=sha(out/"run-start.json"),
            receiver=r,api_counts=counts,api_trace_sha256=sha(out/"vulkan-api.jsonl"),
            driver=driver,checked_teardown=True,physical_retirement_certified=False,release_admitted=False))
def parent(a):
    lroot,core,b,driver=setup(a)
    from scripts import x369_device_lease as lease
    from scripts.x369_group_supervision import supervised_group_run
    from scripts.x369_gfx803_observer import passive_observation
    from scripts.x369_queue_transition import GFX,OBSERVER
    l=lease.local_lease()
    with l.lock():
        l.check_current_cold_boot();prior=sha(l.state)
    out=a.output.resolve();out.mkdir(mode=0o700,parents=False,exist_ok=False)
    start=dict(core_head=CORE,lease_head=LEASE_HEAD,build=b,driver=driver,size=a.size,fp64=a.fp64,
        boot_id=l.boot_id,prior_lease_sha256=prior,release_admitted=False)
    lease.write_atomic(out/"run-start.json",start)
    gfx=a.gfx803_root.resolve(strict=True)
    watcher=out/"watcher.py";watcher.write_bytes(git(gfx,"show",GFX+":scripts/gfx803_bounded_devcoredump.py"))
    obs=SimpleNamespace(output=out,gfx803_observer_root=gfx,gfx803_observer_head=OBSERVER,gfx803_observer_seconds=180)
    # Use only the pinned ICD in this child. No global driver change.
    os.environ["VK_DRIVER_FILES"]=driver["icd"];os.environ["VK_ICD_FILENAMES"]=driver["icd"]
    need(not os.environ.get("VK_ADD_DRIVER_FILES") and not os.environ.get("RADV_QUEUE_DISABLE"),"unmodified explicit ICD scope")
    with (out/"watcher.log").open("xb") as log:
        w=subprocess.Popen([sys.executable,str(watcher),"--bdf",l.device,"--output",str(out),"--seconds","180"],
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            deadline=time.monotonic()+5;ready=[]
            while time.monotonic()<deadline:
                ready=list(out.glob("devcoredump-*/ready.json"))
                if len(ready)==1:break
                need(w.poll() is None,"watcher exited");time.sleep(.1)
            need(len(ready)==1 and read(ready[0])["boot_id"]==l.boot_id and w.poll() is None,"independent watcher ready")
            with passive_observation(obs,sha(out/"run-start.json")):
                lease.GATE_OBSERVER=obs._gfx803_observer
                try:
                    cmd=[sys.executable,str(Path(__file__).resolve()),"--lease-root",str(lroot),"--core-root",str(core),
                        "--native-receipt",str(a.native_receipt.resolve()),"--icd",str(a.icd.resolve()),
                        "--gfx803-root",str(gfx),"--output",str(out),"--size",str(a.size),
                        "--accept-residual-gpu-risk","--worker"]
                    if a.fp64:cmd.append("--fp64")
                    supervised_group_run(cmd,cwd=core,timeout=90)
                    with l.lock():
                        r=read(out/"child.json");state=l.read();j=state["kernel_observation"];g=j["process_group_observation"]
                        need(state["status"]=="complete" and state["source_head"]==CORE and state["pid"]==r["pid"]==g["pgid"]
                            and state["boot_id"]==r["boot_id"]==l.boot_id and state["exit_returncode"]==0
                            and j["complete"] is True and not j["fault_lines"] and g["group_absent"] is True
                            and g["leader_reaped"] is True and g["abnormal"] is False
                            and r["checked_teardown"] is True and r["plan_sha256"]==sha(out/"run-start.json")
                            and r["api_trace_sha256"]==sha(out/"vulkan-api.jsonl") and w.poll() is None,
                            "actual observed child and checked retirement boundary")
                        result_check(r["receiver"],a.size,a.fp64)
                        lease.write_atomic(out/"lease-copy.json",state)
                        result=dict(schema="dashi.supervised-fourier-result.v1",passed=True,
                            child_sha256=sha(out/"child.json"),lease_state_sha256=sha(l.state),
                            lease_copy_sha256=sha(out/"lease-copy.json"),observer_session=obs._gfx803_observer.id,
                            physical_retirement_certified=False,release_admitted=False)
                finally:lease.GATE_OBSERVER=None
        finally:
            if w.poll() is None:w.terminate();w.wait(timeout=5)
    lease.write_atomic(out/"result.json",result);print(json.dumps(result))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("lease-root","core-root","native-receipt","icd","gfx803-root","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--size",type=int,choices=SIZES,required=True);p.add_argument("--fp64",action="store_true")
    p.add_argument("--accept-residual-gpu-risk",action="store_true",required=True)
    p.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    a=p.parse_args();(worker if a.worker else parent)(a)
if __name__=="__main__":main()
