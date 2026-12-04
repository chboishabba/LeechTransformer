"""Fixed-shape contraction of the original HistoryOrbitMoE selected ports.

Original Leech-LILA: Anatolii Kornienko. DASHI executor extension.
Same ideal-real recurrence; native floating-point order can differ.
No time-axis independence or bitwise legacy equivalence claimed.
"""
import torch
from torch import nn
from torch.nn import functional as F

MODES=("source","packed_bmm","masked_linear","factored_bmm")

def weighted_selected(values,weights):
    # For k<=2 the original expert-ID order has the same real sum as
    # score-slot order; numerical legacy equivalence is separately gated.
    # Keep this exact same arithmetic for fresh and retained replay.
    contribution=values*weights[...,None]
    if values.shape[1]==1:return contribution[:,0]
    if values.shape[1]==2:return contribution[:,0]+contribution[:,1]
    raise ValueError("small selected contraction")

def mix_dense(y,ids,weights):
    # Source expert-ID accumulation, no selected-port nonzero or host read.
    dense_w=torch.zeros_like(y[...,0]).scatter(1,ids,weights)
    active=torch.zeros_like(y[...,0],dtype=torch.bool).scatter(1,ids,True)
    result=torch.zeros_like(y[:,0])
    for e in range(y.shape[1]):
        result=torch.where(active[:,e,None],result+y[:,e]*dense_w[:,e,None],result)
    return result

def mix_selected(owner,x,ids,weights,values):
    # Retained local consumers must use the exact SAME reduction as their
    # corresponding native executor, not a different arithmetic order.
    if getattr(owner,"_fixed_executor","source")!="source":
        if ids.shape[1]<=2:return weighted_selected(values,weights)
        dense=x.new_zeros(x.shape[0],owner.num_experts,owner.d_model).scatter(
            1,ids[...,None].expand_as(values),values)
        return mix_dense(dense,ids,weights)
    result=x.new_zeros(x.shape)
    for e in range(owner.num_experts):
        pos=(ids==e).nonzero(as_tuple=False)
        if pos.numel():
            rows,slots=pos.unbind(1)
            result=result.index_add(0,rows,values[rows,slots]*weights[rows,slots,None])
    return result

class PackedPorts:
    def __init__(self,owner,mode):
        if mode not in MODES[1:]:raise ValueError("explicit fixed-shape mode")
        self.owner=owner;self.mode=mode
        # Keep actual Parameter identities. A live stack is acquired once
        # per forward, never across optimizer updates or candidate trials.
        groups=[tuple(e[0] for e in owner.experts),tuple(e[2] for e in owner.experts)]
        if owner.transition_rank is None:groups.append(tuple(owner.transitions))
        else:groups.extend(tuple(t[i] for t in owner.transitions) for i in (0,1))
        if any(not all(isinstance(p,nn.Linear) for p in g) for g in groups):
            raise ValueError("original homogeneous linear port family required")
        if any(not isinstance(e[1],nn.GELU) or e[1].approximate!="none" for e in owner.experts):
            raise ValueError("original exact-form GELU required")
        self.groups=groups
        self.banks=[(torch.stack([p.weight for p in g]),
            None if g[0].bias is None else torch.stack([p.bias for p in g])) for g in groups] if mode!="masked_linear" else None

    def prepare(self,tokens):
        """Pull the input-only affine terms back to the common token chart.

        For source sign s, A(sx,sh)+b = s(A_x x+A_h h)+b.
        For transition T(sh,sx,y_c)+c, T_x x is input-only; the
        history/output joint contraction stays live and serial.
        The live parameter stack and input contractions are scoped to
        ONE forward/candidate; no stale reuse across optimizer updates.
        """
        if self.mode!="factored_bmm":return
        B,T,D=tokens.shape;E=self.owner.num_experts
        x=tokens.reshape(B*T,D)[None].expand(E,-1,-1)
        first,b=self.banks[0];transition,c=self.banks[2]
        def projected(w):
            return torch.bmm(x,w.transpose(1,2)).transpose(0,1).reshape(B,T,E,w.shape[1])
        self.input_first=projected(first[...,:D])
        self.input_transition=projected(transition[...,D:2*D])
        self.history_first=first[...,D:]
        self.history_output_transition=torch.cat((transition[...,:D],transition[...,2*D:]),-1)
        self.first_bias=b;self.transition_bias=c
        self.site=0

    @staticmethod
    def product(z,w):
        return torch.bmm(z.transpose(0,1),w.transpose(1,2)).transpose(0,1)

    def contracted_ports(self,x,history,sign):
        if not hasattr(self,"input_first"):
            self.prepare(x[:,None,:])
        j=self.site
        p=sign*(self.input_first[:,j]+self.product(history,self.history_first))
        if self.first_bias is not None:p=p+self.first_bias
        yc=self.linear(1,F.gelu(p))
        hc=self.product(torch.cat((sign*history,yc),-1),self.history_output_transition)
        hc=hc+sign*self.input_transition[:,j]
        if self.transition_bias is not None:hc=hc+self.transition_bias
        if self.owner.transition_rank is not None:hc=self.linear(3,hc)
        return yc,hc

    def linear(self,i,z):
        # z=[B,E,I], each expert owns its own matrix.
        if self.banks is None:
            return torch.stack([p(z[:,e]) for e,p in enumerate(self.groups[i])],dim=1)
        w,b=self.banks[i];x=z.transpose(0,1)
        if b is None:y=torch.bmm(x,w.transpose(1,2))
        else:y=torch.baddbmm(b[:,None,:].expand(-1,x.shape[1],-1),x,w.transpose(1,2))
        return y.transpose(0,1)

    def step(self,x,history,train_sign=False):
        m=self.owner
        ids,weights=m.select_source_experts(x,history)
        # top-k indices are unique by construction. No host read/validation
        # of device IDs; all selected and inactive slots have fixed shape.
        active=torch.zeros_like(history[...,0],dtype=torch.bool).scatter(1,ids,True)
        raw=x[:,None,:].expand_as(history)
        z=torch.cat((raw,history),-1)
        if m.route_geometry!="raw":
            score=2*F.linear(z,m.orientation.weight,None)
            first=(z!=0).to(torch.int64).argmax(-1,keepdim=True)
            sign=torch.where(score==0,torch.sign(z.gather(-1,first)),torch.sign(score))
        else:
            score=m.orientation(z)-m.orientation(-z)
            sign=torch.where(score>=0,torch.ones_like(score),-torch.ones_like(score))
        if train_sign:
            soft=torch.tanh(score/m.temperature);sign=sign.detach()+(soft-soft.detach())
        if self.mode=="factored_bmm":yc,hc=self.contracted_ports(x,history,sign)
        else:
            cx,ch=sign*raw,sign*history
            yc=self.linear(1,F.gelu(self.linear(0,torch.cat((cx,ch),-1))))
            hc=self.linear(2,torch.cat((ch,cx,yc),-1))
            if m.transition_rank is not None:hc=self.linear(3,hc)
        y=sign*yc;updated=m.cap_history(sign*hc)
        next_h=torch.where(active[...,None],updated,history)
        # Preserve source expert-ID reduction ordering, including untouched
        # inactive rows. Static small expert loop, no device-dependent branch.
        gather=ids[...,None].expand(-1,-1,m.d_model)
        selected=y.gather(1,gather)
        result=weighted_selected(selected,weights) if m.top_k<=2 else mix_dense(y,ids,weights)
        signs=sign.squeeze(-1).gather(1,ids).detach()
        observer=getattr(m,"_selected_credit_observer",None)
        if observer is not None:observer(x,history,ids,weights,selected,next_h)
        return result,next_h,ids,signs,weights,active

def fixed_forward(owner,tokens,history,train_sign,mode):
    ports=PackedPorts(owner,mode)
    outputs=[];ids=[];signs=[];weights=[];active=[]
    if hasattr(owner,"_active_fixed_ports") or "local_transport" in owner.__dict__:
        raise ValueError("nested or incompatible fixed expert port")
    owner._active_fixed_ports=ports
    try:
        ports.prepare(tokens)
        # Input-only C3 features are independent of the recursively
        # evolving expert histories. Use original pointwise constructors,
        # retain native shared score projection and native top-k authority.
        prepared=None
        if (owner.route_geometry=="c2_c3_residual" and owner.hyperfabric_residual is None
                and getattr(owner,"route_probe_action",None) is None):
            from models.trialectic_wave_prior import rotate3,trialectic_router_invariants
            phase=rotate3(tokens)
            prepared=(tokens.abs(),phase,trialectic_router_invariants(phase))
        for t in range(tokens.shape[1]):
            # Preserve original step observer/replay monkeypatch owners.
            x=tokens[:,t]
            if mode=="factored_bmm":ports.site=t
            if prepared is not None:
                owner._fixed_route_site=(x,*(v[:,t] for v in prepared))
            y,history,i,s,w=owner.step(x,history,train_sign)
            outputs.append(y);ids.append(i);signs.append(s);weights.append(w)
            if getattr(owner,"_track_fixed_activity",False) and torch.is_grad_enabled():
                active.append(torch.zeros_like(history[...,0],dtype=torch.bool).scatter(1,i,True))
    finally:
        del owner._active_fixed_ports
        if hasattr(owner,"_fixed_route_site"):del owner._fixed_route_site
    # Only the ordinary full-AR learner consumes this ledger. Its final
    # history is discarded: transitions selected solely at the final
    # token have no objective path in the original source.
    if getattr(owner,"_track_fixed_activity",False) and torch.is_grad_enabled():
        if getattr(owner,"_fixed_activity",None) is not None:
            raise ValueError("multiple grad-enabled calls in ordinary AR activity scope")
        a=torch.stack(active,0)
        owner._fixed_activity=(a.any(dim=(0,1)),a[:-1].any(dim=(0,1)))
    return torch.stack(outputs,1),history,torch.stack(ids,1),torch.stack(signs,1),torch.stack(weights,1)

def set_mode(model,mode):
    if mode not in MODES:raise ValueError("registered recurrent executor")
    if mode!="source":
        # The absent-gradient ledger assumes disjoint original expert
        # Parameter identities and storage. Refuse aliases, not just names.
        all_params=list(model.named_parameters(remove_duplicate=False))
        owned=[(n,p) for n,p in all_params if ".moe.experts." in n or ".moe.transitions." in n]
        counts={}
        for _,p in all_params:
            key=p.untyped_storage().data_ptr()
            counts[key]=counts.get(key,0)+1
        if any(counts[p.untyped_storage().data_ptr()]!=1 for _,p in owned):
            raise ValueError("fixed executor requires independent original expert parameter storage")
    for b in model.blocks:
        if b.moe is None:raise ValueError("actual history-bearing MoE required")
        b.moe._fixed_executor=mode

def begin_activity(model):
    for b in model.blocks:
        m=b.moe;m._track_fixed_activity=True;m._fixed_activity=None

def finish_activity(model):
    """Restore original absent gradient semantics before clip/optimizer.
    One combined small host transfer per model, not per expert/token.
    No use for objectives consuming terminal history, shared expert
    parameters or multiple calls per layer (ordinary AR only).
    """
    owners=[b.moe for b in model.blocks]
    if len({m.num_experts for m in owners})!=1:raise ValueError("homogeneous activity ledger")
    if any(m._fixed_activity is None for m in owners):raise ValueError("missing AR activity")
    flags=torch.stack([torch.stack(m._fixed_activity) for m in owners]).cpu().tolist()
    inactive=0
    for m,(expert,transition) in zip(owners,flags):
        for group,mask in ((m.experts,expert),(m.transitions,transition)):
            for e,active in enumerate(mask):
                if not active:
                    for p in group[e].parameters():
                        p.grad=None;inactive+=1
        m._track_fixed_activity=False;m._fixed_activity=None
    return dict(inactive_parameter_tensors_restored=inactive,activity_host_transfers=1,
        terminal_history_consumed=False)
