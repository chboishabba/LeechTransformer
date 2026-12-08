"""Native SPIR-V port of the actual signed C3 recurrent layer.

DASHICORE owns the resident command/buffer lifecycle. This module owns
only the source weight ABI and actual neural boundary observations.
Explicit Torch<->Vulkan staged bridge for admission; never a CPU model
fallback, never claimed zero-copy or installed as an implicit learner.
"""
from __future__ import annotations
import hashlib, importlib, math, struct, subprocess, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
SHADER="x369_live_c3_recurrence"

def core_module(root,head):
    root=Path(root).resolve(strict=True)
    if len(head)!=40 or subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()!=head:
        raise ValueError("pinned DASHICORE source head")
    if subprocess.check_output(["git","-C",str(root),"status","--porcelain","--untracked-files=no"],text=True).strip():
        raise ValueError("clean tracked DASHICORE source")
    sys.path.insert(0,str(root))
    try:m=importlib.import_module("gpu_vulkan_stream")
    finally:sys.path.remove(str(root))
    for n in ("gpu_vulkan_stream","gpu_vulkan_dispatcher","gpu_common_methods"):
        if Path(sys.modules[n].__file__).resolve()!=root/(n+".py"):
            raise ValueError("wrong pinned DASHICORE module: "+n)
    if hasattr(m,"pipeline_bytes") and Path(m.pipeline_bytes.__file__).resolve()!=root/"gpu_pipeline_cache.py":
        raise ValueError("wrong pinned DASHICORE pipeline cache module")
    return m

def layout(m):
    D,E,K,R=m.d_model,m.num_experts,m.top_k,m.transition_rank or 0
    W=m.experts[0][0].out_features
    if (m.training or m.route_geometry!="c2_c3_residual" or m.hyperfabric_residual is not None
        or getattr(m,"route_probe_action",None) is not None
        or D%3 or not 3<=D<=384 or not 2<=E<=16 or K not in (1,2)
        or not 1<=W<=1536 or not 0<=R<=D):
        raise ValueError("explicit coherent C3 FP32 selected-port shader domain")
    cap=0. if m.history_cap is None else float(m.history_cap)
    if not math.isfinite(cap) or cap<0 or (m.history_cap is not None and cap<=0):
        raise ValueError("source history cap")
    return D,E,K,W,R,cap

def packed_layout(m,*,device_type="cuda"):
    """Single source ABI owner: ordered original tensor, transposed flag."""
    if device_type not in ("cpu","cuda"):raise ValueError("explicit literal packing device")
    D,E,K,W,R,cap=layout(m)
    tensors=[]
    def add(p,shape,transpose=False):
        if tuple(p.shape)!=shape or p.dtype!=torch.float32 or p.device.type!=device_type:
            raise ValueError("actual FP32 weight ABI")
        tensors.append((p,transpose))
    def linear(p,i,o,bias=True,transpose=True):
        if not isinstance(p,nn.Linear) or (p.bias is not None)!=bias:
            raise ValueError("original affine owner")
        add(p.weight,(o,i),transpose)
        if bias:add(p.bias,(o,))
    linear(m.router,2*D,1,transpose=False);add(m.expert_bias,(E,))
    add(m.c3_residual_weight,(1,2*D));add(m.orientation.weight,(1,2*D))
    for e,t in zip(m.experts,m.transitions):
        if len(e)!=3 or not isinstance(e[1],nn.GELU) or e[1].approximate!="none":
            raise ValueError("original GELU port")
        linear(e[0],2*D,W);linear(e[2],W,D)
        if R:
            linear(t[0],3*D,R,False);linear(t[1],R,D)
        else:linear(t,3*D,D)
    return tuple(tensors)

def packed_weights(m):
    D,E,K,W,R,cap=layout(m)
    w=torch.cat([(p.detach().T if transpose else p.detach()).reshape(-1)
        for p,transpose in packed_layout(m)]).cpu().numpy()
    expected=6*D+1+E+E*(W*2*D+W+D*W+D+(D*3*D+D if not R else R*3*D+D*R+D))
    if w.size!=expected or not np.isfinite(w).all():raise ValueError("complete finite source ABI")
    return w

class C3Port:
    def __init__(self,core,stream,owner,name,batch,context,tile):
        self.core,self.stream,self.owner=core,stream,owner
        self.name=name;self.B=batch;self.T=context;self.tile=tile
        self.layout=layout(owner);D,E,K,W,R,cap=self.layout
        if not 1<=tile<=context:raise ValueError("bounded recurrence tile")
        size=6*D+1+E+E*(W*2*D+W+D*W+D+(D*3*D+D if not R else R*3*D+D*R+D))
        self.p=name+"_p";self.h=name+"_h"
        stream.buffer(self.p,(size,),np.float32);stream.buffer(self.h,(batch,E,D),np.float32)
        self.load_weights=stream.record((),uploads=(self.p,))
        self.load_history=stream.record((),uploads=(self.h,))
        self.read_history=stream.record((),downloads=(self.h,))
        self.programs={}
        for length in sorted({context,tile,context%tile}-{0}):
            x=f"{name}_x{length}";y=f"{name}_y{length}";o=f"{name}_obs{length}"
            stream.buffer(x,(batch,length,D),np.float32);stream.buffer(y,(batch,length,D),np.float32)
            stream.buffer(o,(batch,length,3*K+2),np.uint32)
            s=core.Stage(SHADER,(core.Port(x,"r"),core.Port(self.p,"r"),core.Port(self.h,"rw"),
                core.Port(y,"w"),core.Port(o,"w")),(batch,1,1),struct.pack("<7If",batch,length,D,E,K,W,R,cap))
            self.programs[length]=(x,y,o,stream.record((s,),uploads=(x,),downloads=(y,o)))
        self.weight_sha=None

    def bind(self):
        if layout(self.owner)!=self.layout:raise ValueError("source layout revision")
        w=packed_weights(self.owner);digest=hashlib.sha256(w.tobytes()).hexdigest()
        if digest==self.weight_sha:return dict(weight_sha256=digest,weight_upload=False)
        _,q=self.load_weights.run({self.p:w});self.weight_sha=digest
        return dict(weight_sha256=digest,weight_upload=True,receipt=q)

    @torch.no_grad()
    def run(self,x,h,*,tiled=True):
        D,E,K,W,R,cap=self.layout
        if (x.shape!=(self.B,self.T,D) or h.shape!=(self.B,E,D) or
            x.dtype!=torch.float32 or h.dtype!=x.dtype or x.device.type!="cuda" or h.device!=x.device):
            raise ValueError("actual recurrent boundary layout")
        if self.weight_sha is None:raise ValueError("bind live source weights")
        # One staged source boundary, then all live histories remain in
        # Vulkan storage across successive input tiles.
        a=x.detach().contiguous().cpu().numpy();initial=h.detach().contiguous().cpu().numpy()
        if not np.isfinite(a).all() or not np.isfinite(initial).all():raise ValueError("finite actual source boundary")
        _,q=self.load_history.run({self.h:initial})
        records=[q];ys=[];obs=[];tile=self.tile if tiled else self.T
        for lo in range(0,self.T,tile):
            v=a[:,lo:lo+tile];xn,yn,on,program=self.programs[v.shape[1]]
            z,r=program.run({xn:v});ys.append(z[yn]);obs.append(z[on]);records.append(r)
        state,r=self.read_history.run();records.append(r)
        o=np.concatenate(obs,axis=1)
        if np.any(o[...,3*K+1]):raise ValueError("SPIR-V route tie or numerical fault")
        def to(a):return torch.from_numpy(np.ascontiguousarray(a)).to(x.device)
        out=(to(np.concatenate(ys,axis=1)),to(state[self.h]),
            to(o[...,:K].astype(np.int64)),to(o[...,K:2*K].copy().view(np.float32)),
            to(o[...,2*K:3*K].copy().view(np.float32)))
        return out,dict(tile_tokens=tile,weight_sha256=self.weight_sha,
            min_route_gap=float(o[...,3*K].copy().view(np.float32).min()),
            submissions=len(records),dispatches=sum(q["dispatches"] for q in records),
            upload_bytes=sum(q["upload_bytes"] for q in records),download_bytes=sum(q["download_bytes"] for q in records),
            submit_to_fence_seconds=sum(q["submit_to_fence_seconds"] for q in records),
            device_history_carried=True,torch_vulkan_staged_bridge=True,receipts=records)

@torch.no_grad()
def actual_model_parity(model,problem,*,core_root,core_head,device_index,cap,tile,layer=None):
    """Actual registered warm-source recurrent consumers, not toy weights.

    Run the complete original model once with hooks. For each recurrent
    layer, compare original output/history/ordered routes/signs/weights,
    full vs tiled SPIR-V, repeated state reopen, and an in-place source
    weight revision. Original learner remains authoritative.
    """
    import time
    from scripts.x369_geometric_learning import kwargs
    from scripts.x369_source_acceptance import model_digest
    from scripts.x369_executor_admission import compare_tensor
    from models.x369_resident_forward import _bitwise
    from models.x369_fixed_recurrent_executor import set_mode
    if model.training or problem[2:]!=(None,None,None):raise ValueError("ordinary AR parity")
    core=core_module(core_root,core_head)
    before=model_digest(model);x=problem[0]
    modes=[getattr(b.moe,"_fixed_executor","source") for b in model.blocks]
    rows=[];hooks=[]
    for b in model.blocks:
        def save(m,a,out):
            tokens=a[0];h=a[1] if len(a)>1 else None
            if h is None:h=tokens.new_zeros(tokens.shape[0],m.num_experts,m.d_model)
            rows.append((m,tokens.detach(),h.detach(),tuple(t.detach() for t in out)))
        hooks.append(b.moe.register_forward_hook(save))
    try:
        set_mode(model,"source");model(x,**kwargs(model));torch.cuda.synchronize()
    finally:
        for hook in hooks:hook.remove()
        for b,mode in zip(model.blocks,modes):b.moe._fixed_executor=mode
    if len(rows)!=len(model.blocks):raise ValueError("actual layer coverage")
    if layer is not None and (type(layer) is not int or not 0<=layer<len(rows)):
        raise ValueError("actual layer shard")
    checks=[]
    with core.ResidentStream(device_index=device_index,max_allocation_bytes=cap,vendor_id=0x1002,
            shader_dir=ROOT/"spv"/"comp") as stream:
        def compare(a,b):
            return {n:compare_tensor(u,v,name=n,exact=i in (2,3))
                for i,(n,u,v) in enumerate(zip(("output","history","route_ids","signs","weights"),a,b))}
        for i,(m,tokens,h,source) in enumerate(rows):
            if layer is not None and i!=layer:continue
            port=C3Port(core,stream,m,f"layer{i}",tokens.shape[0],tokens.shape[1],min(tile,tokens.shape[1]))
            bind=port.bind();tic=time.perf_counter();full,r=port.run(tokens,h,tiled=False);torch.cuda.synchronize()
            full_wall=time.perf_counter()-tic;tic=time.perf_counter()
            tiled,q=port.run(tokens,h,tiled=True);torch.cuda.synchronize();tile_wall=time.perf_counter()-tic
            e=compare(source,full)
            if not all(_bitwise(a,b) for a,b in zip(full,tiled)):
                raise ValueError("native SPIR-V chunk boundary changed readouts")
            old=[e[2].bias.detach().clone() for e in m.experts];mode=m._fixed_executor
            try:
                # Change actual output ports, so the effect is observable
                # even if the selected router is top1 and does not change.
                for e in m.experts:e[2].bias.add_(.125)
                m._fixed_executor="source";ref=m(tokens,h)
                bind2=port.bind()
                updated,u=port.run(tokens,h)
                errors2=compare(ref,updated)
                if bind2["weight_sha256"]==bind["weight_sha256"] or _bitwise(ref[0],source[0]):
                    raise ValueError("observable source revision not rebound")
            finally:
                for e,v in zip(m.experts,old):e[2].bias.copy_(v)
                m._fixed_executor=mode
            restored=port.bind();back,v=port.run(tokens,h)
            if restored["weight_sha256"]!=bind["weight_sha256"] or not all(_bitwise(a,b) for a,b in zip(full,back)):
                raise ValueError("restored source replay")
            checks.append(dict(layer=i,source_error=e,changed_weight_error=errors2,
                full= r,tiled=q,changed=u,restored=v,full_wall_seconds=full_wall,tiled_wall_seconds=tile_wall,
                chunk_bitwise=True,source_route_exact=True,source_sign_exact=True,weight_revision_rebound=True))
            print({"spv_layer":i,"full_wall_seconds":full_wall,"tiled_wall_seconds":tile_wall},flush=True)
    if model_digest(model)!=before:raise ValueError("SPIR-V parity mutated source")
    return dict(passed=True,core_head=core_head,layer_count=len(rows),layer_shard=layer,layer_checks=checks,backward_calls=0,
        source_restored=True,whole_model_spv=False,zero_copy=False,
        native_throughput_certified=False,source_shader_math="FP32 with erf approximation and FP32 norm")
