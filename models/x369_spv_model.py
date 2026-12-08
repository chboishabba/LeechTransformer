"""Whole ordinary AR model on one DASHICORE resident SPIR-V program.

Original Leech-LILA Kornienko; DASHI C3 source port. Source tensors
remain the checkpoint authority. Explicit weight revisions and token
uploads are the ONLY producer boundaries; no Torch intermediate bridge.
FP32 numerical implementation, not a bitwise Torch replacement.
"""
from __future__ import annotations
import hashlib,math,struct,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from models.x369_spv_recurrence import core_module,layout,packed_weights,packed_layout,ROOT
from scripts.x369_stage_trace import mark,span,traced

def policy(spec):
    p=spec.get("spv_forward")
    if p is None:return None
    keys={"kind","core_root","core_head","device_index","allocation_bytes","combined_budget_bytes"}
    if isinstance(p,dict) and p.get("kind")=="resident_ar_consumer_cut_v2":
        keys.add("tile_tokens")
        if "port_mode" in p:keys.add("port_mode")
        if "queue_diagnostic" in p:keys.add("queue_diagnostic")
    if (not isinstance(p,dict) or set(p)!=keys
        or p["kind"] not in ("resident_ar_v1","resident_ar_consumer_cut_v2") or not isinstance(p["core_root"],str)
        or not Path(p["core_root"]).is_absolute() or not isinstance(p["core_head"],str)
        or len(p["core_head"])!=40 or type(p["device_index"]) is not int or p["device_index"]<0
        or type(p["allocation_bytes"]) is not int or p["allocation_bytes"]<=0
        or type(p["combined_budget_bytes"]) is not int or p["combined_budget_bytes"]<p["allocation_bytes"]):
        raise ValueError("explicit pinned resident AR policy")
    if p["kind"]=="resident_ar_consumer_cut_v2" and (type(p["tile_tokens"]) is not int or not 1<=p["tile_tokens"]<=512):
        raise ValueError("explicit bounded recurrent critical-path tile")
    if p.get("port_mode","serial") not in ("serial","parallel2"):raise ValueError("explicit selected-port mode")
    if "queue_diagnostic" in p:
        q=p["queue_diagnostic"]
        if (not isinstance(q,dict) or set(q)!={"policy","fence_timeout_ns"}
                or q["policy"]!="graphics_compute_required" or type(q["fence_timeout_ns"]) is not int
                or not 500_000_000<=q["fence_timeout_ns"]<=2_000_000_000
                or p["core_head"] not in ("bfb15a466bc3a8825d5eaa2fbb5112b6b46b2fda","2fce981d1a8f872a94d898d766fd5b7e1d2663a0") or p.get("port_mode")!="parallel2"
                or p.get("tile_tokens")!=16):
            raise ValueError("pinned changed-topology diagnostic policy")
    return p

def cpu_array(t):
    if t.dtype!=torch.float32 or t.device.type!="cuda":raise ValueError("native FP32 source tensor")
    a=t.detach().contiguous().cpu().numpy().reshape(-1)
    if not np.isfinite(a).all():raise ValueError("finite source tensor")
    return a

def mirror_array(t):
    # Exact layout transport on an isolated CPU structural mirror only.
    if t.dtype!=torch.float32 or t.device.type!="cpu":raise ValueError("literal FP32 mirror tensor")
    a=t.detach().contiguous().numpy().reshape(-1)
    if not np.isfinite(a).all():raise ValueError("finite mirror tensor")
    return a

def fingerprint(t):
    # Valid under exclusive source owner: all admitted updates use copy_
    # or add_, never .data / foreign alias writes. Full checkpoint digest
    # is checked by the runner. A fresh child rebuilds all resident banks.
    return (id(t),t.data_ptr(),t._version,tuple(t.shape),tuple(t.stride()),str(t.dtype),str(t.device))

def changed_bank_closure(banks,previous,current):
    """Exact affected storage incidence under the exclusive revision owner.

    Missing previous signature is an explicit full-repack request, not
    evidence that every other bank is dirty. Retain all aliases of each
    genuinely changed storage owner and all explicitly requested banks.
    This is structural acquisition coverage, not a numerical equality
    claim; affected packed bytes are still independently hashed.
    """
    if set(current)!=set(banks) or not set(previous)<=set(banks):
        raise ValueError("complete bank signature inventory")
    storage=set();forced=set()
    for n,(ts,_) in banks.items():
        now=current[n];old=previous.get(n)
        if len(now)!=len(ts) or (old is not None and len(old)!=len(ts)):
            raise ValueError("bank signature extent")
        if old is None:
            forced.add(n)
            # A forced repack may also follow a source mutation whose
            # prior signature was removed. Conservatively charge aliases.
            storage.update(t.untyped_storage().data_ptr() for t in ts)
        else:
            storage.update(t.untyped_storage().data_ptr()
                for t,a,b in zip(ts,old,now) if a!=b)
    return forced|{n for n,(ts,_) in banks.items()
                   if any(t.untyped_storage().data_ptr() in storage for t in ts)}

def retained_route_fault_report(obs,k,limit=8):
    """Decode the existing uint32 observation ABI without another GPU read."""
    if obs.ndim!=3 or obs.shape[-1]!=3*k+2 or obs.dtype!=np.uint32:
        raise ValueError("retained route observation ABI")
    flags=obs[...,3*k+1]
    sites=np.argwhere(flags!=0)
    values,counts=np.unique(flags[flags!=0],return_counts=True)
    return dict(failed_sites=int(len(sites)),
        flag_counts={str(int(v)):int(n) for v,n in zip(values,counts)},
        samples=[dict(row=int(b),site=int(t),flags=int(flags[b,t]),
            original_ids=[int(v) for v in obs[b,t,:k]],
            original_gap_bits=int(obs[b,t,3*k])) for b,t in sites[:limit]],
        observation_sha256=hashlib.sha256(obs.tobytes()).hexdigest())

class RetainedRouteBaselineRefusal(ValueError):
    """Only the unchanged-weight, already-fenced route guard rejected."""
    pass

class ResidentAR:
    def __init__(self,model,B,T,p,*,setup_only=False,initial_banks=None,isolated_forward=False,peer_hip_reserved=None):
        if (model.training or model.cfg.attention_mode!="kv"
                or not 1<=T<=min(model.cfg.block_size,512) or B<1):
            raise ValueError("ordinary original KV AR source domain")
        self.model=model;self.B=B;self.T=T;self.N=B*T
        self.kind=p["kind"];self.tile_tokens=p.get("tile_tokens");self.port_mode=p.get("port_mode","serial");self.pending_cut=None;self.head_updates={};self.native_head_updates=0
        self.D=model.cfg.d_model;self.V=model.cfg.vocab_size;self.H=model.cfg.n_heads
        if self.D%24 or self.D//self.H%24:raise ValueError("source Leech head chart")
        # Before opening/allocating the Vulkan owner, account for the
        # actual current HIP reservation and full registered Vulkan cap.
        if type(isolated_forward) is not bool or (setup_only and isolated_forward):
            raise ValueError("exclusive isolated forward authority")
        self.isolated_forward=isolated_forward
        if peer_hip_reserved is not None and (not isolated_forward or type(peer_hip_reserved) is not int or peer_hip_reserved<=0):
            raise ValueError("explicit live peer reservation")
        self._peer_hip_reserved=peer_hip_reserved or 0
        self.cpu_record_phase=((setup_only or isolated_forward) and initial_banks is not None
            and getattr(initial_banks,"_phase_imported",False) is True
            and model.head.weight.device.type=="cpu")
        if isolated_forward and not self.cpu_record_phase:raise ValueError("isolated forward requires imported CPU bank seal")
        if peer_hip_reserved is not None and not getattr(initial_banks,"_live_peer_imported",False):
            raise ValueError("persistent owner requires active isolated peer seal")
        if self.cpu_record_phase:
            if torch.cuda.is_initialized():raise ValueError("record worker must not initialize HIP")
            if self._peer_hip_reserved+p["allocation_bytes"]>p["combined_budget_bytes"]:raise ValueError("isolated peer HIP reservation plus Vulkan cap")
        elif torch.cuda.memory_reserved(model.head.weight.device)+p["allocation_bytes"]>p["combined_budget_bytes"]:
            raise ValueError("startup HIP reservation plus Vulkan cap exceeds combined budget")
        self.setup_only=setup_only
        self.initial_banks=initial_banks
        if setup_only and initial_banks is None:raise ValueError("sealed pre-Vulkan initial bank snapshot required")
        if initial_banks is not None:
            if not (setup_only or isolated_forward) or initial_banks._model is not model or initial_banks._signatures is None:
                raise ValueError("snapshot authorized only for sealed record-only experiment")
        with span("vulkan.setup.core_import"):
            self.core=core_module(p["core_root"],p["core_head"])
        self.queue_diagnostic=p.get("queue_diagnostic")
        opts={} if self.queue_diagnostic is None else dict(queue_policy=self.queue_diagnostic["policy"],
            fence_timeout_ns=self.queue_diagnostic["fence_timeout_ns"])
        if self.queue_diagnostic is not None and B!=64:raise ValueError("original B64 diagnostic")
        if setup_only or isolated_forward:
            if self.queue_diagnostic is None:raise ValueError("explicit isolated diagnostic policy")
            opts["setup_only"]=setup_only
        with span("vulkan.setup.stream_create",queue_policy=opts.get("queue_policy","auto")):
            self.s=self.core.ResidentStream(device_index=p["device_index"],max_allocation_bytes=p["allocation_bytes"],
                vendor_id=0x1002,shader_dir=ROOT/"spv"/"comp",**opts)
        mark("vulkan.setup.queue","observed",device=self.s.device_info)
        self.core_head=p["core_head"];self.stage_layers=[];self.current_layer=None;self.plan_sha=None
        self.banks={};self.stages=[];self.observations=[];self.signatures={};self.weight_hashes={}
        self.bank_layouts={};self.bank_bytes={};self.patch_programs={};self.coordinate_patches=0
        self.combined_budget=p["combined_budget_bytes"];self.device=model.head.weight.device
        self.combined_peak=0
        self.calls=0;self.revision_uploads=0;self.revision_bytes=0;self.submissions=0;self.wall_seconds=0.
        self.cuts=[];self.bank_phase={};self.valid=False;self.input_key=None
        self.executed_segments=0;self.reused_segments=0;self.cache_hits=0;self.max_submit_seconds=0.
        self.route_cut_calls=0;self.route_cut_refusals=0;self.route_program=None
        try:
            with span("vulkan.setup.build"):
                self.build()
            with span("vulkan.setup.budget"):
                self.check_budget()
        except BaseException:self.s.close();raise

    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
    def close(self):self.s.close()

    def check_budget(self):
        # Conservative: charge all Vulkan allocations incl host-visible
        # staging plus Torch reserve; driver overhead separately monitored.
        paid=self.s.allocated+(getattr(self,"_peer_hip_reserved",0) if getattr(self,"cpu_record_phase",False) else torch.cuda.memory_reserved(self.device))
        self.combined_peak=max(self.combined_peak,paid)
        if paid>self.combined_budget:raise ValueError("combined Vulkan/Torch resident allocation budget")

    def buf(self,n,shape,dtype=np.float32):
        if n not in self.s.slots:
            with span("vulkan.setup.buffer",name=n,shape=list(shape)):
                self.s.buffer(n,shape,dtype)
        else:
            if self.s.slots[n][2]!=tuple(shape):raise ValueError("fixed resident slot shape")
        return n

    def bank(self,n,tensors,pack,packed=None):
        if n in self.banks:raise ValueError("unique resident parameter port")
        snapshot=getattr(self,"initial_banks",None)
        if snapshot is not None:
            with span("vulkan.setup.consume_snapshot",bank=n):
                a=snapshot.array(n,tensors,packed)
        else:
            with span("vulkan.setup.pack_bank",bank=n):
                a=pack()
        self.buf(n,a.shape)
        self.banks[n]=(tuple(tensors),pack)
        self.bank_phase[n]=len(self.cuts)
        if packed is not None:
            if sum(t.numel() for t,_ in packed)!=a.size:raise ValueError("literal bank packing extent")
            self.bank_layouts[n]=tuple(packed)
        return n

    def linear_bank(self,n,m):
        if not isinstance(m,nn.Linear):raise ValueError("source Linear")
        ts=[m.weight]+([] if m.bias is None else [m.bias])
        return self.bank(n,ts,lambda:np.concatenate([cpu_array(m.weight.T)]+([] if m.bias is None else [cpu_array(m.bias)])),
            [(m.weight,True)]+([] if m.bias is None else [(m.bias,False)]))

    def norm_bank(self,n,m):
        if not isinstance(m,nn.LayerNorm) or tuple(m.normalized_shape)!=(self.D,) or m.weight is None or m.bias is None:
            raise ValueError("original affine LayerNorm")
        return self.bank(n,[m.weight,m.bias],lambda:np.concatenate([cpu_array(m.weight),cpu_array(m.bias)]),[(m.weight,False),(m.bias,False)])

    def stage(self,shader,ports,groups,push):
        stage=self.core.Stage(shader,tuple(self.core.Port(n,a) for n,a in ports),groups if isinstance(groups,tuple) else (groups,1,1),push)
        if getattr(self,"queue_diagnostic",None) is not None:
            if shader=="x369_live_c3_parallel2":
                from scripts.x369_parallel2_contract import validate_parallel2
                validate_parallel2(stage,self.s.slots,self.s.limits)
            self.stage_layers.append(self.current_layer)
        self.stages.append(stage)

    def cut(self):
        if not self.cuts or self.cuts[-1]!=len(self.stages):self.cuts.append(len(self.stages))

    def op(self,op,a,w,c,b,N,I,O,*,flags=0,scale=1.,extra=0):
        # Distinct initialized dummy ports for unused bindings. The shader
        # never reads them on those branches, but the core ledger is strict.
        used={n for n in (a,w,c,b) if n is not None}
        dummy=iter(n for n in self.dummies if n not in used)
        a,w,b=(next(dummy) if n is None else n for n in (a,w,b))
        g=(N*O+63)//64;gx=min(g,int(self.s.limits.maxComputeWorkGroupCount[0]))
        self.stage("x369_model_ops",[(a,"r"),(w,"r"),(c,"w"),(b,"r")],
            (gx,(g+gx-1)//gx,1),struct.pack("<6IfI",op,N,I,O,0,flags,scale,extra))

    def affine(self,a,c,n,m,gelu=False):
        w=self.linear_bank(n,m);self.buf(c,(self.N,m.out_features))
        self.stage("x369_affine_tiled",[(a,"r"),(w,"r"),(c,"w")],
            ((m.out_features+7)//8,(self.N+7)//8,1),
            struct.pack("<4If",self.N,m.out_features,m.in_features,int(m.bias is not None)+2*int(gelu),1.))
        return c

    def norm(self,a,c,n,m):
        w=self.norm_bank(n,m);self.buf(c,(self.N,self.D))
        self.stage("x369_layernorm",[(a,"r"),(w,"r"),(c,"w")],self.N,
            struct.pack("<2If",self.N,self.D,m.eps));return c

    def build(self):
        m=self.model;B,T,N,D,V,H=self.B,self.T,self.N,self.D,self.V,self.H
        self.dummies=[self.buf("dummy"+str(i),(1,)) for i in range(3)]
        self.buf("tokens",(B,T),np.uint32);self.buf("targets",(B,T),np.uint32)
        self.buf("state0",(N,D))
        emb=self.bank("embedding",[m.tok_emb.weight,m.pos_emb],
            lambda:np.concatenate([cpu_array(m.tok_emb.weight),cpu_array(m.pos_emb)]),[(m.tok_emb.weight,False),(m.pos_emb,False)])
        g=(N*D+63)//64;gx=min(g,int(self.s.limits.maxComputeWorkGroupCount[0]))
        self.stage("x369_embedding",[("tokens","r"),(emb,"r"),("state0","w")],
            (gx,(g+gx-1)//gx,1),struct.pack("<4I",N,D,V,T))
        self.cut();x="state0"
        for j,b in enumerate(m.blocks):
            self.current_layer=j
            layer_phase=len(self.cuts)
            pre="l"+str(j)+"_";moe=b.moe
            v2=getattr(self,"kind","resident_ar_v1")=="resident_ar_consumer_cut_v2"
            retain_route=v2 and j==len(m.blocks)-1
            retain_even=v2 and b.even_student is not None
            residual=self.buf(pre+"residual" if retain_even else "residual",(N,D))
            expert=self.buf(pre+"expert" if retain_even else "expert",(N,D))
            local_cuts={};
            if moe is None:raise ValueError("actual recurrent source required")
            D0,E,K,W,R,cap=layout(moe)
            if D0!=D:raise ValueError("layer width")
            n1=self.norm(x,"norm1",pre+"ln1",b.ln1)
            qkv=self.affine(n1,"qkv",pre+"qkv",b.attn.qkv)
            chart=self.bank(pre+"chart",[b.attn.W_leech],lambda b=b:cpu_array(b.attn.W_leech[:24,:24]))
            self.buf("charted",(N,3*D));self.op(5,qkv,chart,"charted",None,N,3*D,3*D)
            self.buf("attention",(N,D))
            self.stage("x369_causal_attention",[("charted","r"),("attention","w")],N*H,struct.pack("<4I",B,T,D,H))
            a=self.affine("attention","attn_out",pre+"attn_out",b.attn.out)
            self.op(3,x,None,residual,a,N,D,D)
            n2=self.norm(residual,"norm2",pre+"ln2",b.ln2)
            # All active original recurrent parameters incl C3, orientation,
            # selected ports and cap. No frozen candidate map replacement.
            p=self.bank(pre+"ports",list(moe.parameters()),lambda moe=moe:packed_weights(moe),
                (packed_layout(moe,device_type="cpu") if getattr(self,"cpu_record_phase",False) else packed_layout(moe))
                if getattr(self,"kind","resident_ar_v1")=="resident_ar_consumer_cut_v2" else None)
            h=self.buf(pre+"history",(B,E,D));obs=self.buf(pre+"obs",(B,T,3*K+2),np.uint32)
            self.op(6,None,None,h,None,B*E,D,D)
            # Input-only expert projections in parallel across rows and
            # expert banks; independent live histories stay on device.
            rows=R or D;pull=self.buf("pullback",(N,E,W+rows))
            self.stage("x369_recurrent_input_pullback",[(n2,"r"),(p,"r"),(pull,"w")],
                ((W+rows+7)//8,(N+7)//8,E),struct.pack("<5I",N,D,E,W,R))
            self.cut()
            route_pull=self.buf("route_pullback",(N,D+2))
            self.stage("x369_router_input_pullback",[(n2,"r"),(p,"r"),(route_pull,"w")],N,struct.pack("<3I",N,D,E))
            route_stage=self.stages[-1]
            if retain_route:
                retained=self.buf("final_route_history",(N,E+K,D))
                self.op(6,None,None,retained,None,N*(E+K),D,D)
            self.op(6,None,None,expert,None,N,D,D)
            self.op(6,None,None,obs,None,N,3*K+2,3*K+2)
            self.cut()
            # Short submissions prevent one long recurrent command from
            # monopolizing the display GPU. Full history and trace offsets
            # are retained; no host state copy between tiles.
            # Independent sequence workgroups run in parallel. Bound the
            # serial path length explicitly, not aggregate B*T work;
            # actual segment admission still refuses slow submissions.
            tile=min(T,self.tile_tokens) if self.tile_tokens is not None else min(T,max(1,32//B)*2)
            for lo in range(0,T,tile):
                ports=[(n2,"r"),(p,"r"),(h,"rw"),(expert,"rw"),(obs,"rw"),(pull,"r"),(route_pull,"r")]
                parallel=getattr(self,"port_mode","serial")=="parallel2" and K==2
                if parallel:
                    ports.append((retained if retain_route else self.dummies[0],"rw"))
                    self.stage("x369_live_c3_parallel2",ports,B,
                        struct.pack("<7If3I",B,T,D,E,K,W,R,cap,lo,min(tile,T-lo),int(retain_route)))
                else:
                    if retain_route:ports.append((retained,"rw"))
                    self.stage("x369_live_c3_retained" if retain_route else "x369_live_c3_factored",ports,B,
                        struct.pack("<7If2I",B,T,D,E,K,W,R,cap,lo,min(tile,T-lo)))
                self.cut()
            self.observations.append((h,obs,K))
            delta=expert
            if b.even_student is not None:
                e=b.even_student
                if len(e)!=3 or not isinstance(e[1],nn.GELU) or e[1].approximate!="none":raise ValueError("original even channel")
                ein=self.buf(pre+"even_input" if retain_even else "even_input",(N,D))
                self.op(4,n2,None,ein,None,N,D,D)
                if retain_even:
                    self.cut();local_cuts[pre+"even0"]=len(self.cuts)
                a=self.affine(ein,pre+"even_hidden" if retain_even else "even_hidden",pre+"even0",e[0],True)
                if retain_even:
                    self.cut();local_cuts[pre+"even1"]=len(self.cuts)
                a=self.affine(a,"even_output",pre+"even1",e[2])
                if retain_route:self.cut();self.route_finish=len(self.cuts)
                self.buf("student",(N,D));self.op(3,delta,None,"student",a,N,D,D,scale=b.even_output_scale)
                delta="student"
            # kwargs(model) selects the teacher-erased student when guarded.
            # Unconditional residual is exactly source for ordinary AR.
            if retain_route:
                if b.even_student is None:self.cut();self.route_finish=len(self.cuts)
                reweight=self.core.Stage("x369_retained_route_reweight",tuple(self.core.Port(n,access) for n,access in
                    ((p,"r"),(route_pull,"r"),(retained,"r"),(obs,"rw"),(expert,"w"))),(N,1,1),struct.pack("<4I",N,D,E,K))
                self.route_program=self.s.record((route_stage,reweight),downloads=(obs,))
                self.route_obs=obs;self.route_k=K;self.route_bank=p
            target=self.buf("state"+str(j+1),(N,D))
            self.op(3,residual,None,target,delta,N,D,D);x=target
            self.cut()
            # Only complete layer boundaries survive later layers. Local
            # scratch is overwritten; never reopen an interior segment
            # from an earlier layer even for an even/readout-only change.
            for name in self.banks:
                if name.startswith(pre):self.bank_phase[name]=local_cuts.get(name,layer_phase)
        self.current_layer=None
        self.norm(x,"hidden","final_norm_bank",m.final_norm);self.cut()
        self.affine("hidden","logits","head_bank",m.head);self.cut()
        basis=self.bank("basis",[m.resonance_loss_fn.basis],lambda:cpu_array(F.normalize(m.resonance_loss_fn.basis,dim=-1)))
        self.buf("stats",(N,2))
        self.stage("x369_loss_readout",[("logits","r"),("hidden","r"),("targets","r"),(basis,"r"),("stats","w")],
            N,struct.pack("<3If",N,V,D,m.cfg.lambda_geo))
        # Read compact loss and route evidence only in production. Complete
        # hidden/logits/history are a separate admission-only boundary.
        base=("stats",)+tuple(o for h,o,k in self.observations)
        self.cut()
        self.input_program=self.s.record((),uploads=("tokens","targets"))
        self.segments=[self.s.record(self.stages[lo:hi]) for lo,hi in zip([0]+self.cuts[:-1],self.cuts)]
        self.read_program=self.s.record((),downloads=base)
        self.full_program=self.s.record((),downloads=("hidden","logits")+tuple(h for h,o,k in self.observations))
        self.buf("head_credit",(D,V))
        self.buf("ce_residual",(N,V))
        g=(N*V+63)//64;gx=min(g,int(self.s.limits.maxComputeWorkGroupCount[0]))
        residual=self.core.Stage("x369_softmax_credit",tuple(self.core.Port(n,a) for n,a in
            (("logits","r"),("targets","r"),("stats","r"),("ce_residual","w"))),
            (gx,(g+gx-1)//gx,1),struct.pack("<2I",N,V))
        credit=self.core.Stage("x369_affine_tiled",tuple(self.core.Port(n,a) for n,a in
            (("hidden","r"),("ce_residual","r"),("head_credit","w"))),
            ((V+7)//8,(D+7)//8,1),struct.pack("<4If",D,V,N,4,1./N))
        self.residual_program=self.s.record((residual,))
        self.credit_program=self.s.record((credit,),downloads=("head_credit",))
        self.resident_credit_program=self.s.record((credit,))
        self.init_program=self.s.record((),uploads=tuple(self.dummies))
        if getattr(self,"setup_only",False) or getattr(self,"isolated_forward",False):
            self.initial_banks.complete()
            # Exercise the exact initial bind input materialization without
            # calling Program.run or repacking any source tensor.
            values=self.initial_banks.initial_values(self.banks,self.bank_layouts)
            if set(values)!=set(self.banks) or any(v.nbytes!=self.s.slots[n][-1] or v.flags.writeable for n,v in values.items()):
                raise ValueError("immutable complete initial upload inputs")
            self.snapshot_bind_bytes=sum(v.nbytes for v in values.values())
            mark("vulkan.setup.initial_bind_ready","observed",banks=len(values),bytes=self.snapshot_bind_bytes)
            self.loaders={n:self.s.record((),uploads=(n,)) for n in self.banks}
            self.initial_loader=self.s.record((),uploads=tuple(self.banks))
            if self.kind=="resident_ar_consumer_cut_v2":self.buf("coordinate_patch",(2,),np.uint32)
        if getattr(self,"queue_diagnostic",None) is not None:
            from scripts.x369_dispatch_plan import save_plan
            layers=[]
            for lo,hi in zip([0]+self.cuts[:-1],self.cuts):
                owners=set(self.stage_layers[lo:hi])
                if len(owners)!=1:raise ValueError("ambiguous segment layer")
                layers.append(owners.pop())
            with span("vulkan.setup.persist_plan"):
                self.plan_sha,path=save_plan(self.s,self.segments,layers,self.core_head,
                    initial_bank_seal=None if getattr(self,"initial_banks",None) is None else self.initial_banks.receipt)
            mark("vulkan.dispatch_plan","observed",plan_sha256=self.plan_sha,path=path)
        if getattr(self,"setup_only",False):
            mark("vulkan.setup.no_submit_boundary","observed",programs=len(self.s.programs),allocated_bytes=self.s.allocated)
            return
        _,init_receipt=self.init_program.run({n:np.zeros(1,dtype=np.float32) for n in self.dummies});self.submissions+=1
        if getattr(self,"isolated_forward",False):
            self.isolated_init_receipt=init_receipt
            return
        self.loaders={n:self.s.record((),uploads=(n,)) for n in self.banks}
        self.initial_loader=self.s.record((),uploads=tuple(self.banks))
        if getattr(self,"kind","resident_ar_v1")=="resident_ar_consumer_cut_v2":
            self.buf("coordinate_patch",(2,),np.uint32)

    @traced("vulkan.bind")
    def bind(self):
        if getattr(self,"setup_only",False):raise RuntimeError("setup-only forbids binding or learning")
        earliest=len(self.segments)
        signatures={n:tuple(fingerprint(t) for t in ts) for n,(ts,_) in self.banks.items()}
        isolated=getattr(self,"isolated_forward",False)
        if isolated and (torch.cuda.is_initialized() or self.model.head.weight.device.type!="cpu"):
            raise ValueError("isolated forward cannot initialize HIP")
        if not self.weight_hashes:
            sealed=isolated and getattr(self,"_isolated_revision_owner",False)
            if sealed:
                values,hashes=self.initial_banks.initial_values_and_hashes(self.banks,self.bank_layouts)
            elif isolated:
                values=self.initial_banks.initial_values(self.banks,self.bank_layouts)
            else:
                with span("interop.hip.initial_bank_readback"):
                    values={n:pack() for n,(_,pack) in self.banks.items()}
            _,q=self.initial_loader.run(values)
            if isolated:self.isolated_bind_receipt=q
            self.submissions+=1;self.revision_uploads+=len(values);self.revision_bytes+=q["upload_bytes"]
            self.weight_hashes=hashes if sealed else {n:hashlib.sha256(a.tobytes()).hexdigest() for n,a in values.items()}
            if getattr(self,"kind","resident_ar_v1")=="resident_ar_consumer_cut_v2":
                self.bank_bytes=dict(values) if sealed else {n:a.copy() for n,a in values.items()}
            self.signatures=signatures
            return 0
        if isolated and not getattr(self,"_isolated_revision_owner",False):
            if signatures!=self.signatures:raise ValueError("isolated immutable source revision changed")
            return earliest
        if isolated:
            affected=changed_bank_closure(self.banks,self.signatures,signatures)
        else:
            dirty_storage={t.untyped_storage().data_ptr() for n,(ts,_) in self.banks.items()
                if self.signatures.get(n)!=signatures[n] for t in ts}
            affected={n for n,(ts,_) in self.banks.items()
                if any(t.untyped_storage().data_ptr() in dirty_storage for t in ts)}
        for n,(ts,pack) in self.banks.items():
            sig=signatures[n]
            if n not in affected:continue
            if isolated:
                # The persistent owner received exact source tensor bytes.
                # Only literal ABI packing is legal on this structural mirror.
                # Never recompute native basis or other derived banks on CPU.
                if n not in self.bank_layouts:raise ValueError("isolated derived bank revision refused")
                a=np.concatenate([mirror_array(t.T if tr else t) for t,tr in self.bank_layouts[n]])
            else:
                with span("interop.hip.dirty_bank_readback",bank=n):
                    a=pack()
            digest=hashlib.sha256(a.tobytes()).hexdigest()
            if self.weight_hashes.get(n)!=digest:
                _,q=self.loaders[n].run({n:a})
                if isolated and q["submit_to_fence_seconds"]>.5:raise ValueError("isolated bank revision exceeded submission budget")
                self.revision_uploads+=1;self.revision_bytes+=q["upload_bytes"];self.submissions+=1
                self.weight_hashes[n]=digest
                if getattr(self,"kind","resident_ar_v1")=="resident_ar_consumer_cut_v2":self.bank_bytes[n]=a.copy()
                earliest=min(earliest,self.bank_phase[n])
            self.signatures[n]=sig
        return earliest

    @torch.no_grad()
    @traced("vulkan.evaluation")
    def run(self,problem,*,full=False,force=False,route_parameter=None):
        self.last_route_fault=None
        tic=time.perf_counter()
        x,y,attn,mask,prefix=problem
        if getattr(self,"isolated_forward",False) and (x.device.type!="cpu" or y.device.type!="cpu" or
                (route_parameter is not None and not getattr(self,"_isolated_revision_owner",False))):
            raise ValueError("isolated forward requires host token carrier and no proposal")
        if any(v is not None for v in (attn,mask,prefix)) or x.shape!=(self.B,self.T) or y.shape!=x.shape:
            raise ValueError("registered ordinary causal source rows")
        if self.model.training:raise ValueError("eval source only")
        with span("interop.hip.input_readback"):
            a=x.detach().cpu().numpy();b=y.detach().cpu().numpy()
        if np.any(a<0) or np.any(a>=self.V) or np.any(b<0) or np.any(b>=self.V):raise ValueError("source token range")
        key=(a.tobytes(),b.tobytes());fresh=key!=self.input_key
        was_valid=self.valid;self.valid=False
        route_ok=False
        if route_parameter is not None and self.route_program is not None and was_valid and not fresh and not force and self.pending_cut is None:
            p=route_parameter;owner=self.model.blocks[-1].moe.c3_residual_weight
            storage=p.untyped_storage().data_ptr()
            aliases=[n for n,(ts,_) in self.banks.items() if any(t.untyped_storage().data_ptr()==storage for t in ts)]
            route_ok=(p is owner and aliases==[self.route_bank] and all(
                t is p or fingerprint(t)==sig for n,(ts,_) in self.banks.items() for t,sig in zip(ts,self.signatures.get(n,()))
            ) and all(n in self.signatures for n in self.banks)
                and all(t is p for t in self.banks[self.route_bank][0] if t.untyped_storage().data_ptr()==storage))
        earliest=self.bind();self.check_budget()
        if self.pending_cut is not None:
            earliest=min(earliest,self.pending_cut);self.pending_cut=None
        if force or fresh or not was_valid:earliest=0
        self.calls+=1
        receipts=[]
        if route_ok:
            o,q=self.route_program.run();receipts.append(q);self.route_cut_calls+=1
            if q["submit_to_fence_seconds"]>.5:raise ValueError("retained route segment exceeded submission budget")
            if np.any(o[self.route_obs][...,3*self.route_k+1]):
                report=retained_route_fault_report(o[self.route_obs],self.route_k)
                self.last_route_fault=report
                mark("vulkan.retained_route_refusal","observed",**report,
                    submit_to_fence_seconds=q["submit_to_fence_seconds"])
                self.route_cut_refusals+=1;self.submissions+=1
                self.wall_seconds+=time.perf_counter()-tic
                return None # explicitly unresolved; next call must rebuild
            earliest=self.route_finish
        if earliest==len(self.segments) and not full:
            # No mutation or input revision: exact resident readout is
            # already materialized. Do not submit a redundant readback.
            self.cache_hits+=1;self.reused_segments+=earliest
            result={k:v for k,v in self.last.items() if k not in ("readout","full_receipt","receipt")}
            result["receipt"]=dict(queue_submits=0,dispatches=0,upload_bytes=0,download_bytes=0,
                submit_to_fence_seconds=0.,max_submit_seconds=0.,reused_segments=earliest,
                executed_segments=0,segments=[])
            self.last=result;self.valid=True;self.wall_seconds+=time.perf_counter()-tic
            return result
        if fresh or not was_valid:
            _,r=self.input_program.run({"tokens":a.astype(np.uint32),"targets":b.astype(np.uint32)})
            receipts.append(r)
        for index,program in enumerate(self.segments[earliest:],start=earliest):
            with span("vulkan.segment",segment=index,**({"plan_sha256":self.plan_sha} if getattr(self,"plan_sha",None) else {})):
                _,r=program.run()
                mark("vulkan.segment_receipt","observed",segment=index,
                    submit_to_fence_seconds=r["submit_to_fence_seconds"],dispatches=r["dispatches"],
                    upload_bytes=r["upload_bytes"],download_bytes=r["download_bytes"])
            receipts.append(r)
            if r["submit_to_fence_seconds"]>.5:
                raise ValueError("resident segment exceeded 0.5s measured submission budget")
        self.executed_segments+=len(self.segments)-earliest
        self.reused_segments+=earliest
        if earliest==len(self.segments):self.cache_hits+=1
        with span("vulkan.objective_route_readback"):
            out,r=self.read_program.run()
        receipts.append(r)
        self.submissions+=len(receipts)
        self.max_submit_seconds=max(self.max_submit_seconds,max(q["submit_to_fence_seconds"] for q in receipts))
        q=dict(queue_submits=len(receipts),dispatches=sum(v["dispatches"] for v in receipts),
            upload_bytes=sum(v["upload_bytes"] for v in receipts),download_bytes=sum(v["download_bytes"] for v in receipts),
            submit_to_fence_seconds=sum(v["submit_to_fence_seconds"] for v in receipts),
            max_submit_seconds=max(v["submit_to_fence_seconds"] for v in receipts),
            reused_segments=earliest,executed_segments=len(self.segments)-earliest,segments=receipts)
        stats=out["stats"]
        if not np.isfinite(stats).all():raise ValueError("nonfinite native objective")
        for j,(h,o,k) in enumerate(self.observations):
            v=out[o];fault=v[...,3*k+1]
            if np.any(fault):
                b,t=map(int,np.argwhere(fault!=0)[0]);gap=float(v[...,3*k].copy().view(np.float32)[b,t])
                raise ValueError(f"native route fault layer={j} row={b} site={t} flags={int(fault[b,t])} gap={gap!r}")
        ce,obj=stats.mean(axis=0,dtype=np.float64)
        result=dict(objective=float(obj),ce=float(ce),targets=self.N,receipt=q,
            routes=[(out[o][...,:k].copy(),out[o][...,k:2*k].copy().view(np.float32))
                for h,o,k in self.observations],
            route_gaps=[out[o][...,3*k].copy().view(np.float32) for h,o,k in self.observations])
        if full:
            extra,r=self.full_program.run();out.update(extra);self.submissions+=1
            result["readout"]=out;result["full_receipt"]=r
        self.wall_seconds+=time.perf_counter()-tic
        self.last=result;self.input_key=key;self.valid=True
        return result

    @traced("vulkan.head_credit")
    def head_credit(self,problem):
        # The baseline already produced resident logits/hidden/stats.
        # Reopen only if exact tokens or source revision changed.
        x,y,*_=problem
        key=(x.detach().cpu().numpy().tobytes(),y.detach().cpu().numpy().tobytes())
        same=self.valid and key==self.input_key and all(self.signatures.get(n)==tuple(fingerprint(t) for t in ts)
            for n,(ts,_) in self.banks.items())
        if not same:self.run(problem)
        tic=time.perf_counter()
        _,res=self.residual_program.run();self.submissions+=1
        if res["submit_to_fence_seconds"]>.5:raise ValueError("resident softmax credit exceeded submission budget")
        a,q=self.credit_program.run();self.submissions+=1
        self.max_submit_seconds=max(self.max_submit_seconds,q["submit_to_fence_seconds"],res["submit_to_fence_seconds"])
        if q["submit_to_fence_seconds"]>.5:raise ValueError("resident head credit exceeded submission budget")
        q=dict(q,residual_receipt=res)
        g=a["head_credit"]
        if not np.isfinite(g).all():raise ValueError("finite native head credit")
        if getattr(self,"isolated_forward",False):
            out=torch.from_numpy(g.T.copy())
        else:
            with span("interop.hip.credit_upload"):
                out=torch.from_numpy(g.T.copy()).to(problem[0].device)
                torch.cuda.synchronize(out.device)
        self.wall_seconds+=time.perf_counter()-tic;self.check_budget()
        return out,q

    @torch.no_grad()
    @traced("vulkan.head_proposal")
    def head_propose(self,problem,lr):
        """Produce candidate bytes on device, then mirror once to source.
        Tied aliases are updated together. Original source guard still
        decides whether to commit; rollback invalidates the candidate.
        """
        if getattr(self,"isolated_forward",False) and not getattr(self,"_isolated_revision_owner",False):raise ValueError("isolated baseline forbids head proposals")
        if self.kind!="resident_ar_consumer_cut_v2" or not self.valid:
            raise ValueError("admitted resident consumer-cut baseline")
        x,y,*_=problem
        if (x.detach().cpu().numpy().tobytes(),y.detach().cpu().numpy().tobytes())!=self.input_key or self.pending_cut is not None:
            raise ValueError("exact resident head consumer input")
        m=self.model;p=m.head.weight;emb=m.tok_emb.weight
        if m.head.bias is not None or not math.isfinite(lr) or lr<=0:
            raise ValueError("bias-free actual head update")
        if not all(self.signatures.get(n)==tuple(fingerprint(t) for t in ts) for n,(ts,_) in self.banks.items()):
            raise ValueError("head proposal source revision differs")
        tied=p.untyped_storage().data_ptr()==emb.untyped_storage().data_ptr()
        if tied and (p is not emb):
            raise ValueError("nonidentical head/embedding alias requires original proposal")
        owners={n for n,(ts,_) in self.banks.items() if any(
            t.untyped_storage().data_ptr()==p.untyped_storage().data_ptr() for t in ts)}
        expected={"head_bank","embedding"} if tied else {"head_bank"}
        if owners!=expected:raise ValueError("unadmitted head alias")
        key=(float(lr),tied)
        if key not in self.head_updates:
            D,V=self.D,self.V;g=(D*V+63)//64;gx=min(g,int(self.s.limits.maxComputeWorkGroupCount[0]))
            update=self.core.Stage("x369_head_update",tuple(self.core.Port(n,a) for n,a in
                (("head_credit","r"),("head_bank","rw"),("embedding" if tied else self.dummies[0],"rw"))),
                (gx,(g+gx-1)//gx,1),struct.pack("<3If",D,V,int(tied),lr))
            self.head_updates[key]=self.s.record((update,),downloads=("head_bank",))
        tic=time.perf_counter()
        _,a=self.residual_program.run();_,b=self.resident_credit_program.run()
        # Once the update is dispatched, device/source correspondence is
        # provisional until the exact returned bytes are mirrored.
        for n in expected:
            self.signatures.pop(n,None);self.weight_hashes.pop(n,None)
        self.pending_cut=min(self.bank_phase[n] for n in expected)
        with span("vulkan.head_candidate_readback"):
            out,c=self.head_updates[key].run()
        self.submissions+=3
        self.max_submit_seconds=max(self.max_submit_seconds,*(q["submit_to_fence_seconds"] for q in (a,b,c)))
        if any(q["submit_to_fence_seconds"]>.5 for q in (a,b,c)):
            raise ValueError("resident head proposal exceeded submission budget")
        flat=out["head_bank"]
        if not np.isfinite(flat).all():raise ValueError("finite resident head candidate")
        with span("interop.hip.candidate_mirror"):
            p.copy_(torch.from_numpy(flat.reshape(self.D,self.V).T.copy()).to(p.device))
        # Bank bytes are the shader-produced candidate, not a new upload.
        self.weight_hashes["head_bank"]=hashlib.sha256(flat.tobytes()).hexdigest()
        self.bank_bytes["head_bank"]=flat.copy()
        if tied:
            with span("interop.hip.tied_embedding_tail_readback"):
                tail=mirror_array(m.pos_emb) if getattr(self,"isolated_forward",False) else cpu_array(m.pos_emb)
                packed=np.concatenate([flat.reshape(self.D,self.V).T.copy().reshape(-1),tail])
            self.weight_hashes["embedding"]=hashlib.sha256(packed.tobytes()).hexdigest()
            self.bank_bytes["embedding"]=packed.copy()
        for n in expected:self.signatures[n]=tuple(fingerprint(t) for t in self.banks[n][0])
        self.native_head_updates+=1;self.wall_seconds+=time.perf_counter()-tic
        self.check_budget()
        return dict(native_candidate=True,tied_embedding=tied,head_candidate_readback_bytes=c["download_bytes"],
            proposal_upload_bytes=0,receipts=[a,b,c])

    @torch.no_grad()
    @traced("vulkan.coordinate_patch")
    def patch_coordinate(self,p,index):
        """Literal one-word source replacement. Caller owns proof that
        only this coordinate changed; all other revision identities are
        checked here. Unknown/derived layouts use the original full bind.
        """
        if getattr(self,"isolated_forward",False) and not getattr(self,"_isolated_revision_owner",False):raise ValueError("isolated baseline forbids coordinate proposals")
        if self.kind!="resident_ar_consumer_cut_v2" or not self.valid or self.pending_cut is not None:
            return False
        if not p.is_contiguous() or not 0<=index<p.numel():return False
        storage=p.untyped_storage().data_ptr();owners=[]
        for n,(ts,_) in self.banks.items():
            sig=tuple(fingerprint(t) for t in ts);prev=self.signatures.get(n)
            if prev is None:return False
            for t,a,b in zip(ts,prev,sig):
                if a!=b and t is not p:return False
            if not any(t.untyped_storage().data_ptr()==storage for t in ts):continue
            if n not in self.bank_layouts or n not in self.bank_bytes:return False
            if any(t.untyped_storage().data_ptr()==storage and t is not p for t in ts):return False
            offset=0;locations=[]
            for t,tr in self.bank_layouts[n]:
                if t is p:
                    j=(index%t.shape[1])*t.shape[0]+index//t.shape[1] if tr else index
                    locations.append(offset+j)
                offset+=t.numel()
            if len(locations)!=1:return False
            owners.append((n,locations[0],sig))
        if not owners:return False
        with span("interop.hip.coordinate_readback"):
            word=p.detach().view(-1)[index:index+1].cpu().numpy().view(np.uint32)[0]
        if not np.isfinite(np.asarray(word,dtype=np.uint32).view(np.float32)):raise ValueError("finite coordinate")
        tic=time.perf_counter()
        for n,j,_ in owners:
            if n not in self.patch_programs:
                stage=self.core.Stage("x369_bank_coordinate_patch",tuple(self.core.Port(a,b) for a,b in
                    (("coordinate_patch","r"),(n,"rw"))),(1,1,1),b"")
                self.patch_programs[n]=self.s.record((stage,),uploads=("coordinate_patch",))
        self.pending_cut=min(self.bank_phase[n] for n,_,_ in owners)
        for n,_,_ in owners:self.signatures.pop(n,None);self.weight_hashes.pop(n,None)
        for n,j,sig in owners:
            _,q=self.patch_programs[n].run({"coordinate_patch":np.array([j,word],dtype=np.uint32)})
            self.submissions+=1;self.revision_uploads+=1;self.revision_bytes+=q["upload_bytes"]
            self.coordinate_patches+=1
            self.max_submit_seconds=max(self.max_submit_seconds,q["submit_to_fence_seconds"])
            if q["submit_to_fence_seconds"]>.5:raise ValueError("coordinate patch exceeded submission budget")
            from models.x369_bank_snapshot import writable_bank
            self.bank_bytes[n]=writable_bank(self.bank_bytes[n])
            self.bank_bytes[n].reshape(-1).view(np.uint32)[j]=word
            self.weight_hashes[n]=hashlib.sha256(self.bank_bytes[n].tobytes()).hexdigest()
            self.signatures[n]=sig
        self.wall_seconds+=time.perf_counter()-tic
        self.check_budget()
        return True

    def objective(self,problem):
        r=self.run(problem)
        device=problem[0].device
        # Existing adaptive_step expects scalar native tensor readouts and
        # stable objective-component identity; no per-token host callbacks.
        return (torch.tensor(r["objective"],device=device,dtype=torch.float64),
            torch.tensor(r["ce"],device=device,dtype=torch.float64),r["targets"],
            {"owner":self.kind})

    def receipt(self):
        return dict(calls=self.calls,revision_uploads=self.revision_uploads,revision_bytes=self.revision_bytes,
            submissions=self.submissions,wall_seconds=self.wall_seconds,allocated_bytes=self.s.allocated,
            executed_segments=self.executed_segments,reused_segments=self.reused_segments,
            cache_hits=self.cache_hits,max_submit_seconds=self.max_submit_seconds,native_head_updates=self.native_head_updates,
            recurrent_tile_tokens=self.tile_tokens,selected_port_mode=self.port_mode,coordinate_patches=self.coordinate_patches,
            retained_route_calls=self.route_cut_calls,retained_route_refusals=self.route_cut_refusals,
            retained_host_bank_bytes=sum(a.nbytes for a in self.bank_bytes.values()),
            device=self.s.device_info,combined_peak_bytes=self.combined_peak,
            combined_budget_bytes=self.combined_budget,whole_model_spv=True,intermediate_host_transfers=0,
            backward_calls=0,weight_revision_owner="exclusive source tensor copy/add",kernel_stages=len(self.stages))


@torch.no_grad()
def admit(backend,problem):
    """Actual source full forward, all route IDs/signs and terminal histories."""
    from scripts.x369_geometric_learning import kwargs,loss,head_credit
    from scripts.x369_source_acceptance import model_digest
    from models.x369_resident_forward import _bitwise
    m=backend.model;x,y,_,_,_=problem;before=model_digest(m);rows=[];hooks=[]
    # Keep source executor independent of SPIR-V and avoid retaining
    # a monkeypatched route observer across proposal calls.
    modes=[getattr(b.moe,"_fixed_executor","source") for b in m.blocks]
    for b in m.blocks:
        b.moe._fixed_executor="source"
        hooks.append(b.moe.register_forward_hook(lambda _,a,out:rows.append(tuple(v.detach() for v in out))))
    try:
        z,h,_,_,hist=m(x,return_expert_histories=True,**kwargs(m))
        obj,ce,n=loss(m,h,z,y,None)
        g=head_credit(m,h,y,None,proposal_only=True)
    finally:
        for hook in hooks:hook.remove()
        for b,mode in zip(m.blocks,modes):b.moe._fixed_executor=mode
    r=backend.run(problem,full=True);o=r["readout"];errors={}
    def compare(name,a,b):
        if isinstance(b,np.ndarray):b=torch.from_numpy(np.ascontiguousarray(b)).to(a.device)
        # Changed FMA, GELU, reductions and norm: observed numerical parity.
        torch.testing.assert_close(a,b.reshape_as(a),atol=5e-4,rtol=2e-3,equal_nan=False,msg=name)
        errors[name]=float((a-b.reshape_as(a)).abs().max())
    compare("logits",z,o["logits"]);compare("hidden",h,o["hidden"])
    compare("ce",ce,ce.new_tensor(r["ce"]));compare("objective",obj,obj.new_tensor(r["objective"]))
    if n!=r["targets"] or len(rows)!=len(backend.observations):raise ValueError("actual source coverage")
    port_layers=[]
    transport=getattr(backend,"literal_transport_preflight",False)
    if transport:
        from models.x369_signed_port_observation import layer as port_layer,receipt as port_receipt
        if not all(mode=="factored_bmm" for mode in modes):raise ValueError("registered factored observation scope")
    for j,(hn,on,k) in enumerate(backend.observations):
        q=o[on];ids=torch.from_numpy(q[...,:k].astype(np.int64)).to(x.device)
        signs=torch.from_numpy(q[...,k:2*k].copy().view(np.float32)).to(x.device)
        weights=q[...,2*k:3*k].copy().view(np.float32)
        if transport:
            weights,witness=port_layer(*(v.cpu().numpy() for v in rows[j][2:5]),
                q[...,:k],q[...,k:2*k].copy().view(np.float32),weights,allow_transport=True)
            port_layers.append(witness)
        elif not torch.equal(ids,rows[j][2]) or not torch.equal(signs,rows[j][3]):
            raise ValueError("native ordered route or sign differs at layer "+str(j))
        compare("history_"+str(j),hist[j],o[hn])
        compare("mixture_"+str(j),rows[j][4],weights)
    native_g,credit=backend.head_credit(problem);compare("head_credit",g,native_g)
    from scripts.x369_spv_learning import source_observe,matches,source_cut
    retained={};fixed_source,fixed_routes=source_observe(m,problem,retained=retained)
    if not matches(fixed_source,fixed_routes,r):raise ValueError("registered factored source guard differs")
    port_witness=port_receipt(port_layers,fixed_routes,allow_transport=True) if transport else None
    revision=backend.weight_hashes["head_bank"]
    p=m.head.weight;d=int(h.abs().amax((0,1)).argmax());old=p[0,d].clone()
    try:
        p[0,d].add_(.125)
        current,ordered=source_observe(m,problem)
        cut=source_cut(m,p)
        reopened,reopened_routes=source_observe(m,problem,retained=retained if cut else None,start=cut)
        if (current[2]!=reopened[2] or not all(torch.equal(a,b) for a,b in zip(current[:2],reopened[:2]))
                or any(not np.array_equal(a,b) or not np.array_equal(c,d) for (a,c),(b,d) in zip(ordered,reopened_routes))):
            raise ValueError("retained source head guard differs")
        changed=backend.run(problem,full=True)
        if (backend.weight_hashes["head_bank"]==revision or
            not matches(current,ordered,changed) or
            o["logits"].tobytes()==changed["readout"]["logits"].tobytes()):
            raise ValueError("whole native live head revision not observed")
    finally:p[0,d].copy_(old)
    repeated=backend.run(problem,full=True)["readout"]
    forced=backend.run(problem,full=True,force=True)["readout"]
    if any(repeated[n].tobytes()!=forced[n].tobytes() for n in repeated):
        raise ValueError("retained suffix differs from full resident replay")
    if backend.weight_hashes["head_bank"]!=revision or any(o[n].tobytes()!=repeated[n].tobytes() for n in o):
        raise ValueError("resident program replay bytes changed")
    # Also reopen a genuine interior layer revision (not merely head).
    j=len(m.blocks)-1;p=m.blocks[j].ln2.bias;old=p[0].clone();coordinate_patch_verified=False
    try:
        p[0].add_(.001)
        current,ordered=source_observe(m,problem)
        cut=source_cut(m,p)
        reopened,reopened_routes=source_observe(m,problem,retained=retained if cut else None,start=cut)
        if current[2]!=reopened[2] or not all(torch.equal(a,b) for a,b in zip(current[:2],reopened[:2])) or any(
                not np.array_equal(a,b) or not np.array_equal(c,d) for (a,c),(b,d) in zip(ordered,reopened_routes)):
            raise ValueError("retained source layer guard differs")
        if backend.kind=="resident_ar_consumer_cut_v2":
            bytes_before=backend.revision_bytes
            if not backend.patch_coordinate(p,0) or backend.revision_bytes-bytes_before!=8:
                raise ValueError("actual one-word revision did not use literal patch")
        inc=backend.run(problem,full=True)
        if backend.kind=="resident_ar_consumer_cut_v2":
            bank=f"l{j}_ln2";digest=backend.weight_hashes[bank]
            if transport:backend.repack_for_verification(bank)
            else:backend.signatures.pop(bank);backend.weight_hashes.pop(bank)
        complete=backend.run(problem,full=True,force=True)
        if backend.kind=="resident_ar_consumer_cut_v2":
            if backend.weight_hashes[bank]!=digest:raise ValueError("literal patch differs from independent full pack")
            coordinate_patch_verified=True
        if not matches(current,ordered,inc) or any(inc["readout"][n].tobytes()!=complete["readout"][n].tobytes() for n in inc["readout"]):
            raise ValueError("retained native layer suffix differs")
    finally:p[0].copy_(old)
    restored=backend.run(problem,full=True)["readout"]
    if any(o[n].tobytes()!=restored[n].tobytes() for n in o):raise ValueError("layer source restoration differs")
    native_head_verified=False
    if backend.kind=="resident_ar_consumer_cut_v2":
        p=m.head.weight;old=p.clone();before_uploads=backend.revision_uploads
        # Compare the actual resident candidate to the original native
        # credit rule, then verify candidate/source and full suffix replay.
        grad,_=backend.head_credit(problem)
        lr=.001
        try:
            receipt=backend.head_propose(problem,lr)
            compare("resident_head_candidate",p,old-lr*grad)
            changed=backend.run(problem,full=True)
            current,ordered=source_observe(m,problem)
            if not matches(current,ordered,changed):raise ValueError("resident head candidate source mismatch")
            full=backend.run(problem,full=True,force=True)
            if backend.revision_uploads!=before_uploads or any(
                changed["readout"][n].tobytes()!=full["readout"][n].tobytes() for n in changed["readout"]):
                raise ValueError("resident head candidate ownership or replay")
            native_head_verified=True
        finally:p.copy_(old)
        restored=backend.run(problem,full=True)["readout"]
        if any(o[n].tobytes()!=restored[n].tobytes() for n in o):raise ValueError("resident head rollback")
    if model_digest(m)!=before:raise ValueError("admission mutated original source")
    return dict(passed=True,source_model_sha256=before,max_abs=errors,
        route_ids_exact=all(q["raw_ids_exact"] for q in port_layers) if transport else True,
        signs_exact=all(q["raw_signs_exact"] for q in port_layers) if transport else True,
        literal_signed_port_observation=port_witness,registered_ordered_routes_exact=True,
        registered_ordered_signs_exact=True,replay_bitwise=True,native_head_update_verified=native_head_verified,coordinate_patch_verified=coordinate_patch_verified,retained_suffix_bitwise=True,retained_source_guard_bitwise=True,registered_source_guard_verified=True,live_weight_revision_verified=True,backward_calls=0,head_credit_receipt=credit,
        native=backend.receipt(),atol=5e-4,rtol=2e-3)


@torch.no_grad()
def admit_local(backend,problem):
    """Actual source and native local cut parity, independently bounded.
    An actual changed-route cell may refuse; it is never called equal.
    """
    from scripts.x369_spv_learning import source_observe,source_final_even,matches
    from scripts.x369_geometric_learning import route_reweight
    from scripts.x369_source_acceptance import model_digest
    m=backend.model;b=m.blocks[-1];before=model_digest(m)
    has_even=b.even_student is not None
    ctx={"want_final_affine":has_even,"want_final_route":True}
    source,routes=source_observe(m,problem,retained=ctx)
    ref=backend.run(problem,full=True)
    if not matches(source,routes,ref):raise ValueError("local cut source baseline")
    def exact(a,b):
        return all(a[n].tobytes()==b[n].tobytes() for n in a)
    def source_exact(a,b):
        return a[2]==b[2] and all(torch.equal(u,v) for u,v in zip(a[:2],b[:2]))
    def route_exact(a,b):
        return len(a)==len(b) and all(np.array_equal(u,x) and np.array_equal(v,y)
            for (u,v),(x,y) in zip(a,b))
    even_verified=False;route_verified=False
    if has_even:
        p=b.even_student[-1].weight;old=p[0,0].clone()
        local=source_final_even(m,problem,ctx,p)
        if local is not None:
            if not source_exact(source,local[0]):raise ValueError("source even baseline differs")
            try:
                p[0,0].add_(.001)
                local=source_final_even(m,problem,ctx,p)
                current,ordered=source_observe(m,problem)
                if not source_exact(current,local[0]) or not route_exact(ordered,local[1]):
                    raise ValueError("changed even source cut differs")
                inc=backend.run(problem,full=True);full=backend.run(problem,full=True,force=True)
                if not matches(current,ordered,inc) or not exact(inc["readout"],full["readout"]):
                    raise ValueError("changed even native cut differs")
                if inc["receipt"]["reused_segments"]!=backend.bank_phase[f"l{len(m.blocks)-1}_even1"]:
                    raise ValueError("even cut not used")
                even_verified=True
            finally:p[0,0].copy_(old)
            restored=backend.run(problem,full=True)
            if not exact(ref["readout"],restored["readout"]):raise ValueError("even restoration")
    p=b.moe.c3_residual_weight
    names=[n for n,q in m.named_parameters(remove_duplicate=False)
        if q.untyped_storage().data_ptr()==p.untyped_storage().data_ptr()]
    route_available=b.moe.top_k==2 and p.requires_grad and names==[f"blocks.{len(m.blocks)-1}.moe.c3_residual_weight"]
    if route_available:
        local=route_reweight(m,problem,ctx["route_context"])
        if not source_exact(source,local[2:5]):raise ValueError("source route baseline differs")
        inc=backend.run(problem,full=True,route_parameter=p)
        if inc is None:
            report=getattr(backend,"last_route_fault",None)
            # A nonfinite or unknown fault is NOT the typed clean guard refusal.
            if report and report["flag_counts"] and set(report["flag_counts"])<={"2","16","18"}:
                raise RetainedRouteBaselineRefusal("native retained route baseline differs")
            raise ValueError("native retained route baseline differs")
        if not exact(ref["readout"],inc["readout"]):raise ValueError("native retained route baseline differs")
        # Exercise an actual changed relative coefficient, not common gauge.
        k=p.shape[-1]//2;old=p[0,k].clone()
        from scripts.x369_geometric_learning import RouteCellChanged
        refusals=0
        for delta in (.001,.0001,.00001):
            try:
                p[0,k].copy_(old+delta)
                if torch.equal(p[0,k],old):continue
                inc=backend.run(problem,full=True,route_parameter=p)
                if inc is None:refusals+=1;continue
                try:local=route_reweight(m,problem,ctx["route_context"])
                except RouteCellChanged:refusals+=1;continue
                actual,ordered=source_observe(m,problem)
                full=backend.run(problem,full=True,force=True)
                if not source_exact(actual,local[2:5]) or not route_exact(ordered,routes) or not matches(actual,ordered,inc) or not exact(inc["readout"],full["readout"]):
                    raise ValueError("actual changed relative route cut differs")
                route_verified=True
                break
            finally:
                p[0,k].copy_(old)
                restored=backend.run(problem,full=True,force=True)
                if not exact(ref["readout"],restored["readout"]):raise ValueError("route rollback")
        if not route_verified:raise ValueError("no admitted changed relative route cell")
    if has_even and b.even_student[-1].weight.requires_grad and not even_verified:
        # Aliased even parameters are refused by the local optimization,
        # and would use a full source suffix. Do not admit this as a cut.
        raise ValueError("trainable final even cut unavailable")
    if model_digest(m)!=before:raise ValueError("local source changed")
    return dict(passed=True,even_available=has_even,even_cut_verified=even_verified,
        route_available=route_available,route_cut_verified=route_verified,
        source_model_sha256=before,restored_bitwise=True,native=backend.receipt())
