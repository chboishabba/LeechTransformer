"""DASHICORE-style device-resident forward recurrence on the native HIP stream.

Capture the existing factored/packed recurrence, not a replacement model.
Graph replay has no Python per-token dispatch, no AD tape and no host
history transfer. Internal kernels and the true time dependence remain.
One registered full-batch shape per layer; observers/other shapes are
explicit eager consumers of the same arithmetic. Native capture failure
refuses the graph arm. No CPU fallback.
"""
import time
import torch
from models.x369_fixed_recurrent_executor import fixed_forward

def _layout(t):
    return (tuple(t.shape),tuple(t.stride()),t.dtype,t.device)

def _bitwise(a,b):
    return (_layout(a)[:1]==_layout(b)[:1] and a.dtype==b.dtype and
        torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)))

def policy(spec):
    p=spec.get("resident_forward")
    if p is None:return None
    if (not isinstance(p,dict) or set(p) not in ({"kind","reserved_cap_bytes"},{"kind","reserved_cap_bytes","tile_tokens"})
        or p["kind"]!="hip_graph_v1" or type(p["reserved_cap_bytes"]) is not int
        or p["reserved_cap_bytes"]<=0
        or (p.get("tile_tokens") is not None and (type(p["tile_tokens"]) is not int or p["tile_tokens"]<1))):
        raise ValueError("explicit native forward graph policy")
    return p

class ResidentRecurrence:
    def __init__(self,owner,batch,context,cap,tile=None):
        self.owner=owner;self.shape=(batch,context,owner.d_model);self.cap=cap
        self.tile=context if tile is None else tile
        if not 1<=self.tile<=context:raise ValueError("resident tile within registered context")
        self.eager_tail=0
        self.graph=None;self.signature=None;self.inputs=None;self.outputs=None
        self.captures=0;self.replays=0;self.eager_observed=0;self.eager_shape=0
        self.capture_seconds=0.;self.capture_reserved_bytes=None
        self.enabled=True

    def signature_for(self,x,h,mode):
        m=self.owner
        return (_layout(x),_layout(h),mode,m.route_geometry,m.router_selection,
            m.temperature,m.history_cap,m.top_k,m.transition_rank,
            tuple((n,id(p),p.data_ptr(),_layout(p)) for n,p in m.named_parameters()),
            tuple((n,id(p),p.data_ptr(),_layout(p)) for n,p in m.named_buffers()))

    def observed(self):
        m=self.owner
        # Original route observers and retained local consumers require
        # their actual per-site hooks. Never suppress them in a graph.
        if any(k in m.__dict__ for k in ("step","local_transport","select_source_experts",
            "_selected_credit_observer","_retained_hyperfabric_features","_active_fixed_ports")):
            return True
        if getattr(m,"route_probe_action",None) is not None:return True
        # Forward hooks on the MoE itself execute outside this owner.
        return any(v._forward_hooks or v._forward_pre_hooks or v._backward_hooks
            for v in m.modules() if v is not m)

    @torch.no_grad()
    def run(self,x,h,train_sign,mode):
        m=self.owner
        if not self.enabled:return fixed_forward(m,x,h,train_sign,mode)
        if m.training or train_sign or mode not in ("factored_bmm","packed_bmm","masked_linear"):
            raise ValueError("resident forward-only fixed source")
        if tuple(x.shape)!=self.shape:
            self.eager_shape+=1;return fixed_forward(m,x,h,train_sign,mode)
        if self.observed():
            self.eager_observed+=1;return fixed_forward(m,x,h,train_sign,mode)
        if (x.device.type!="cuda" or h.device!=x.device or not torch.version.hip
            or m.hyperfabric_residual is not None or m.route_geometry!="c2_c3_residual"):
            raise ValueError("native HIP coherent C3 resident execution required")
        # Concatenate only the actual downstream layer readouts. The
        # complete live expert history crosses every tile boundary on
        # device, never reset or inferred from a lossy summary.
        if self.tile==self.shape[1]:return self.replay_tile(x,h,mode)
        parts=[]
        for lo in range(0,x.shape[1],self.tile):
            z=x[:,lo:lo+self.tile]
            if z.shape[1]==self.tile:q=self.replay_tile(z,h,mode)
            else:
                self.eager_tail+=1;q=fixed_forward(m,z,h,False,mode)
            h=q[1];parts.append(q)
        return (torch.cat([q[0] for q in parts],1),h,
            *(torch.cat([q[i] for q in parts],1) for i in (2,3,4)))

    def replay_tile(self,x,h,mode):
        signature=self.signature_for(x,h,mode)
        if self.graph is None:
            self.capture(x,h,mode,signature)
        elif signature!=self.signature:
            raise ValueError("resident source storage or layout changed; no stale replay")
        # Same stream orders parameter writes, input copies and graph
        # replay. Each result is independently owned: no static output
        # alias escapes into retained proposal or history consumers.
        self.inputs[0].copy_(x);self.inputs[1].copy_(h)
        self.graph.replay();self.replays+=1
        return tuple(t.clone() for t in self.outputs)

    def capture(self,x,h,mode,signature):
        tic=time.perf_counter();m=self.owner
        device=x.device
        with torch.cuda.device(device):
            caller=torch.cuda.current_stream(device);side=torch.cuda.Stream(device=device)
            # Keep original live parameter addresses. Stacking and input
            # affine contractions are INSIDE the graph, so all subsequent
            # in-place optimizer/proposal writes are read on replay.
            static_x=x.clone(memory_format=torch.preserve_format)
            static_h=h.clone(memory_format=torch.preserve_format)
            side.wait_stream(caller)
            with torch.cuda.stream(side):
                reference=fixed_forward(m,static_x,static_h,False,mode)
                # Warm the same kernels/library workspace before capture.
                fixed_forward(m,static_x,static_h,False,mode)
            caller.wait_stream(side);torch.cuda.synchronize(device)
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=side):
                out=fixed_forward(m,static_x,static_h,False,mode)
            caller.wait_stream(side)
            g.replay();torch.cuda.synchronize(device)
            if not all(_bitwise(a,b) for a,b in zip(reference,out)):
                raise ValueError("captured recurrence differs from same native eager source")
            reserved=torch.cuda.memory_reserved(device)
            if reserved>self.cap:raise ValueError("resident graph reserved VRAM cap exceeded")
            self.graph=g;self.inputs=(static_x,static_h);self.outputs=out
            self.signature=signature;self.capture_reserved_bytes=reserved
            self.captures+=1;self.capture_seconds+=time.perf_counter()-tic

    def receipt(self):
        return dict(captures=self.captures,replays=self.replays,
            eager_observer_calls=self.eager_observed,eager_shape_calls=self.eager_shape,
            capture_seconds=self.capture_seconds,capture_reserved_bytes=self.capture_reserved_bytes,
            registered_shape=list(self.shape),tile_tokens=self.tile,eager_tail_calls=self.eager_tail,
            complete_history_carried=True,backward_tape=False,
            internal_device_kernels_fused=False,static_output_alias_escaped=False)

def attach(model,batch,context,cap,tile=None):
    for b in model.blocks:
        m=b.moe
        if m is None or hasattr(m,"_resident_recurrence"):
            raise ValueError("one resident owner per original recurrent layer")
        m._resident_recurrence=ResidentRecurrence(m,batch,context,cap,tile)

def owners(model):
    return [b.moe._resident_recurrence for b in model.blocks
        if hasattr(b.moe,"_resident_recurrence")]

def receipt(model):
    return [o.receipt() for o in owners(model)]
