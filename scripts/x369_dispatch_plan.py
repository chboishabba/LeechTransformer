"""Durable diagnostic plan, written once before first compute submission."""
import hashlib,json,os,re,uuid
from pathlib import Path
from scripts.x369_stage_trace import span

def setup_inventory(programs):
    """Independent exact resource cardinalities on the recorded plan."""
    stages=[s for p in programs for s in p["stages"]]
    def abi(s):return len(s["ports"]),len(bytes.fromhex(s["push_hex"]))
    pipelines={(s["shader"],abi(s)) for s in stages}
    layouts={abi(s) for s in stages}
    descriptors={(abi(s),tuple(p["name"] for p in s["ports"])) for s in stages}
    return dict(descriptor_requests=len(stages),descriptor_creates=len(descriptors),
        layout_requests=len(pipelines),layout_creates=len(layouts),
        command_pool_requests=len(programs),command_pool_creates=int(bool(programs)))

def save_plan(stream,segments,layers,core_head,*,initial_bank_seal=None):
    dest=Path(os.environ["X369_DISPATCH_PLAN_DIR"]).resolve(strict=True)
    if not dest.is_dir():raise ValueError("existing local diagnostic directory required")
    expected=os.environ["X369_RADV_SHA256"]
    if not re.fullmatch("[0-9a-f]{64}",expected):raise ValueError("exact RADV SHA256 required")
    # Check the mapped driver, not just the ICD JSON or a guessed system path.
    paths=set()
    with span("vulkan.setup.proc_maps"):
        maps=Path("/proc/self/maps").read_text()
    for line in maps.splitlines():
        fields=line.split(maxsplit=5)
        if len(fields)==6 and "libvulkan_radeon.so" in fields[5]:
            if fields[5].endswith(" (deleted)"):raise ValueError("deleted RADV mapping")
            paths.add(Path(fields[5]).resolve(strict=True))
    if len(paths)!=1:raise ValueError("unique mapped RADV driver required")
    driver=paths.pop()
    with span("vulkan.setup.driver_hash",driver=str(driver)):
        with driver.open("rb") as f:actual=hashlib.file_digest(f,"sha256").hexdigest()
    if actual!=expected:raise ValueError("mapped RADV driver identity mismatch")
    if len(segments)!=len(layers):raise ValueError("segment layer ledger")
    body=dict(schema="x369.dispatch-plan.v1",core_head=core_head,pid=os.getpid(),
        driver_path=str(driver),driver_sha256=actual,queue=stream.device_info,
        segments=[dict(segment=i,layer=layers[i],stages=list(p.shaders)) for i,p in enumerate(segments)],
        initial_bank_seal=initial_bank_seal,
        programs=[dict(index=i,uploads=list(p.uploads),downloads=list(p.downloads),stages=list(p.shaders))
            for i,p in enumerate(stream.programs)])
    if getattr(stream,"reuse_setup",False):
        expected=setup_inventory(body["programs"])
        if stream.setup_counts!=expected:raise ValueError("exact immutable resource reuse inventory")
        body["setup_reuse"]=dict(expected)
    with span("vulkan.setup.plan_encode"):
        raw=json.dumps(body,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    digest=hashlib.sha256(raw).hexdigest()
    path=dest/("plan-"+str(os.getpid())+"-"+uuid.uuid4().hex+".json")
    with span("vulkan.setup.plan_file_fsync",bytes=len(raw)):
        with path.open("xb") as f:
            f.write(raw);f.flush();os.fsync(f.fileno())
    with span("vulkan.setup.plan_directory_fsync"):
        fd=os.open(dest,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
    return digest,str(path)
