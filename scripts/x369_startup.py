"""Scoped startup resources for the ordinary resident C3 lane.

CPU construction is not native acceptance. All admitted model uploads
are complete dense same-dtype copies. No GPU workload is run here on CPU
fixtures; no global change to deterministic algorithm policy.
"""
import contextlib, dataclasses, hashlib, json, os, zipfile
from pathlib import Path
import torch
from scripts.x369_stage_trace import span
from scripts.x369_geometric_learning import kwargs
from scripts.x369_source_acceptance import model_digest
from models.x369_fair_c3_residual import clone_c2_with_zero_c3_residual

MIB=1024**2
def require(ok,why):
    if not ok:raise ValueError(why)

def storage_bytes(tensors):
    seen={}
    for t in tensors:
        st=t.untyped_storage();seen[(str(t.device),st.data_ptr())]=st.nbytes()
    return sum(seen.values())

def model_bytes(m):
    return storage_bytes(list(m.parameters())+list(m.buffers()))

def host_admission(checkpoint,*,live_bytes=0,extra_bytes=0,proc=Path("/proc")):
    # Read the archive directory only; never deserialize merely to estimate.
    # Charge all uncompressed entries, including optimizer tensors.
    # Non-ZIP checkpoints are outside this bounded lane.
    with zipfile.ZipFile(checkpoint) as z:
        archive=sum(v.file_size for v in z.infolist())
    mem={k:int(v.split()[0])*1024 for k,v in
        (line.split(":",1) for line in (proc/"meminfo").read_text().splitlines())
        if k in ("MemAvailable","MemTotal","SwapFree","SwapTotal")}
    # Admission envelope, not a measured process RSS bound: includes
    # payload, two model-sized carriers, temporary copy/validation and
    # explicit reserve for Python/runtime/desktop. Never count swap as RAM.
    need=4*archive+live_bytes+extra_bytes+1024*MIB
    require(mem["MemAvailable"]>=need,
        f"startup host memory admission: available={mem['MemAvailable']} required={need}")
    return dict(archive_uncompressed_bytes=archive,live_model_bytes=live_bytes,
        extra_budget_bytes=extra_bytes,estimated_required_bytes=need,**mem,
        estimate_only=True)

def entries(m):
    return [(mod,table,key,t) for mod in m.modules()
        for table in (mod._parameters,mod._buffers)
        for key,t in table.items() if t is not None]

def dense_storage(t):
    # QR basis is column-major; permit a dense permutation of axes,
    # but refuse overlap, holes, offsets and partial backing.
    stride=1
    for step,size in sorted((s,n) for n,s in zip(t.shape,t.stride()) if n>1):
        if step!=stride:return False
        stride*=size
    return t.numel()==0 or stride==t.numel()

def copy_plan(m):
    rows=entries(m);storages={}
    for _,_,_,t in rows:
        require(t.device.type=="cpu" and t.layout==torch.strided and dense_storage(t)
            and t.storage_offset()==0 and t.untyped_storage().nbytes()==t.numel()*t.element_size()
            and not t.is_conj() and not t.is_neg() and (not isinstance(t,torch.nn.Parameter) or t.grad is None),
            "startup copy requires complete ordinary dense CPU storage")
        if t.numel():
            k=t.untyped_storage().data_ptr()
            # Exact identical full-storage aliases can be shared. No
            # distinct views, mixed dtype aliases or partial storage.
            signature=(tuple(t.shape),tuple(t.stride()),t.dtype)
            require(k not in storages or storages[k]==signature,"unsupported startup storage alias")
            storages[k]=signature
    return rows

@torch.no_grad()
def upload_complete(m,device,*,before=lambda:None,after=lambda:None):
    rows=copy_plan(m);copies={};objects={}
    before()
    with span("startup.complete_model_upload",bytes=model_bytes(m),device=str(device)):
        prior=torch.utils.deterministic.fill_uninitialized_memory
        try:
            # Only this audited, complete destination copy is in scope.
            torch.utils.deterministic.fill_uninitialized_memory=False
            for _,table,key,t in rows:
                if id(t) not in objects:
                    k=t.untyped_storage().data_ptr() if t.numel() else ("empty",id(t))
                    if k not in copies:
                        flat=t.detach().as_strided((t.numel(),),(1,),0)
                        dest=flat.to(device=device,copy=True,non_blocking=False)
                        copies[k]=dest.as_strided(t.shape,t.stride(),0)
                    dst=copies[k]
                    require(dst.shape==t.shape and dst.stride()==t.stride() and dst.dtype==t.dtype,
                        "complete copy layout changed")
                    objects[id(t)]=torch.nn.Parameter(dst,requires_grad=t.requires_grad) if isinstance(t,torch.nn.Parameter) else dst
                table[key]=objects[id(t)]
        finally:
            torch.utils.deterministic.fill_uninitialized_memory=prior
    after()
    return m

@torch.no_grad()
def observe(m,probe):
    q=m(probe,return_expert_histories=True,**kwargs(m))
    return [q[0].cpu(),q[1].cpu()]+[x.cpu() for x in q[4]]

def equal(a,b):
    return len(a)==len(b) and all(torch.equal(x,y) for x,y in zip(a,b))

def buffer_digest(m):
    h=hashlib.sha256()
    for k,t in sorted(m.named_buffers(remove_duplicate=False)):
        a=t.detach().cpu().contiguous()
        h.update(json.dumps([k,str(a.dtype),list(a.shape)]).encode()+b"\\0")
        h.update(a.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

@torch.no_grad()
def prepare_c3(donor,geometry,probe):
    if donor.cfg.moe_route_geometry==geometry:return donor,dict(transplant=False)
    require(donor.cfg.moe_route_geometry=="c2_invariant" and geometry=="c2_c3_residual",
        "ordinary coherent C2/C3 startup only")
    new=clone_c2_with_zero_c3_residual(donor,geometry).eval()
    require(buffer_digest(donor)==buffer_digest(new),"inherited nonpersistent buffers differ")
    # Check actual inherited layout and alias partition before the donor
    # is released. The native view must refer to the same carrier.
    def signature(m):
        rows=list(m.named_parameters(remove_duplicate=False))+list(m.named_buffers(remove_duplicate=False))
        groups={};out={}
        for name,t in rows:
            if name.endswith(".c3_residual_weight"):continue
            key=t.untyped_storage().data_ptr();first=groups.setdefault(key,name)
            out[name]=(tuple(t.shape),tuple(t.stride()),str(t.dtype),t.storage_offset(),first)
        return out
    require(signature(donor)==signature(new),"inherited startup storage topology differs")
    require([type(v) for v in donor.modules()]==[type(v) for v in new.modules()],"C2/C3 module topology differs")
    copy_plan(new)
    require(equal(observe(donor,probe),observe(new,probe)),"CPU C2/C3 same-function probe")
    return new,dict(transplant=True,cpu_exact_probe=True,native_probe_separate=True,
        probe_shape=list(probe.shape),probe_sha256=hashlib.sha256(probe.numpy().tobytes()).hexdigest(),
        donor_sha256=model_digest(donor),buffer_sha256=buffer_digest(new),
        learned_c3_residual_at_initialisation=False)

@contextlib.contextmanager
def original_c2_view(m):
    # The admitted clone differs only by the zero residual and route
    # selector. Execute the original literal C2 branch over the same
    # inherited storage; no second GPU model and no parameter mutation.
    require(m.cfg.moe_route_geometry=="c2_c3_residual" and not m.cfg.moe_shared_e8_history
        and m.cfg.moe_hyperfabric_residual is None,"ordinary C3 only")
    cores=[b.moe for b in m.blocks]
    require(all(c.route_geometry=="c2_c3_residual" and c.hyperfabric_residual is None
        and not hasattr(c,"_fixed_route_site") and not getattr(c,"route_probe_action",None) for c in cores),
        "literal route view")
    modes=[getattr(c,"_fixed_executor","source") for c in cores]
    try:
        m.cfg.moe_route_geometry="c2_invariant"
        for c in cores:c.route_geometry="c2_invariant";c._fixed_executor="source"
        yield
    finally:
        m.cfg.moe_route_geometry="c2_c3_residual"
        for c,mode in zip(cores,modes):c.route_geometry="c2_c3_residual";c._fixed_executor=mode

@torch.no_grad()
def native_probe(m,probe):
    require(next(m.parameters()).device.type=="cuda" and not m.training
        and all(not bool(b.moe.c3_residual_weight.count_nonzero()) for b in m.blocks),
        "native probe requires actual zero-residual initial model")
    x=probe.to(next(m.parameters()).device)
    modes=[getattr(b.moe,"_fixed_executor","source") for b in m.blocks]
    with span("startup.native_c2_c3_equivalence"):
        try:
            for b in m.blocks:b.moe._fixed_executor="source"
            with original_c2_view(m):a=observe(m,x)
            b=observe(m,x)
            require(equal(a,b),"native initial C3 same-function probe failed")
        finally:
            for block,mode in zip(m.blocks,modes):block.moe._fixed_executor=mode
    return dict(native_exact_probe=True,one_uploaded_model=True,original_c2_literal_branch=True,
        probe_shape=list(probe.shape))
