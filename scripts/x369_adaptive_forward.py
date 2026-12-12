"""Signed, bounded forward-subspace contraction of the actual source.
Original Leech-LILA Kornienko; DASHI hyperfabric, existing Fisher,
prefix/suffix and coordinate owners. Secants are measured finite
proposals, not derivatives at routing discontinuities.
"""
import itertools
import math
from types import MethodType
from contextlib import contextmanager
import torch
from scripts.x369_geometric_learning import suffix,forward,direction
from models.x369_binary_hyperfabric import score_features

def adaptive_family_visit(step,layers):
    """Common absolute period, disjoint from all dedicated slot3/5 visits."""
    if type(step) is not int or type(layers) is not int or step<1 or layers<1:
        raise ValueError("absolute schedule")
    return (step-7)//8 if step%8==7 else None

def adaptive_layer_at(step,layers):
    if type(step) is not int or type(layers) is not int or step<1 or layers<1:
        raise ValueError("absolute schedule")
    return layers-1-((step-3)//8)%layers if step%8==3 else None

def unified_family_slot(visit,paired=False,stream=False):
    """Same model, independently cycling active objective families.
    Optional supervision does not block ordinary native learning.
    """
    if type(visit) is not int or visit<0:raise ValueError("absolute family visit")
    modes=["ordinary"]+(["paired"] if paired else [])+(["stream"] if stream else [])
    return modes[visit%len(modes)],visit//len(modes)

def native_coordinate(p,k):
    # All tensor ranks, including scalar and positional endpoints.
    # Native complement is retained even when observed rows are deficient.
    u=torch.zeros_like(p, memory_format=torch.contiguous_format)
    u.reshape(-1)[k%p.numel()]=1
    return u

def adaptive_parameter(model,visit):
    """Absolute cursor over all active parameter families; no rank cutoff.
    Each successive full family cycle advances the native coordinate.
    Separate dedicated route/Fisher slots are retained.
    """
    if type(visit) is not int or visit<0:raise ValueError("absolute visit")
    arms=[(name,p) for name,p in model.named_parameters() if p.requires_grad and p.numel()]
    if not arms:raise ValueError("no active parameters")
    name,p=arms[visit%len(arms)]
    return name,p,visit//len(arms),len(arms)

@torch.no_grad()
def signed_basis(p,rows,visit):
    """Small signed observed subspace, plus a deterministic native axis.
    Modified Gram-Schmidt only for the chosen directions. No global rank
    claim; near-dependent candidates are refused, never erase source.
    """
    candidates=[("native",native_coordinate(p,visit))]
    if rows is not None and rows.numel():
        for k in range(min(2,rows.shape[0])):
            candidates.append(("signed_relative",rows[(2*visit+k)%rows.shape[0]].reshape_as(p)))
    elif p.ndim in (1,2):
        candidates.append(("geometric",direction(p,visit)))
    basis=[];kinds=[]
    for kind,q in candidates:
        v=q.clone()
        if not bool(torch.isfinite(v).all()):raise ValueError("nonfinite direction")
        scale=v.norm()
        if float(scale)==0:continue
        v=v/scale
        for _ in range(2):
            for b in basis:v=v-(v*b).sum()*b
        norm=v.norm()
        if float(norm)>32*torch.finfo(p.dtype).eps:
            basis.append(v/norm);kinds.append(kind)
    return basis,kinds

class RetainedLocalTransport:
    """Bounded native cache within ONE route-parameter proposal step.
    Only expert-local inputs are reusable. Routing, mixture reduction,
    all history transitions and later layers remain original source.
    Cache key includes ordered batch layout and exact input bytes;
    output/next-history/sign are from the same original port.
    """
    def __init__(self,core,max_bytes=32*1024*1024):
        self.core=core;self.max_bytes=max_bytes;self.entries={};self.bytes=0
        self.hits=0;self.misses=0;self.capture_calls=0
    @staticmethod
    def same(x,y):
        return (x.shape==y.shape and x.dtype==y.dtype and x.device==y.device
            and x.stride()==y.stride() and
            torch.equal(x.contiguous().reshape(-1).view(torch.uint8),
                        y.contiguous().reshape(-1).view(torch.uint8)))
    @contextmanager
    def attach(self,capture=False):
        c=self.core
        if c.training or "local_transport" in c.__dict__:raise ValueError("unmodified local transport")
        original=c.local_transport;cursor={}
        def port(_self,e,x,h,train_sign=False):
            if train_sign:raise ValueError("native eval transport only")
            i=cursor.get(e,0);cursor[e]=i+1;key=(e,i)
            if capture:
                q=original(e,x,h,False);self.capture_calls+=1
                n=sum(v.numel()*v.element_size() for v in (x,h,*q))
                # Gathered input layout is retained only for contiguous
                # tensors; no changing GEMM shape or signed zero policy.
                if self.bytes+n<=self.max_bytes and all(v.is_contiguous() for v in (x,h,*q)):
                    self.entries[key]=tuple(v.detach().clone() for v in (x,h,*q));self.bytes+=n
                return q
            old=self.entries.get(key)
            if old is not None and self.same(x,old[0]) and self.same(h,old[1]):
                self.hits+=1
                return old[2:]
            self.misses+=1
            return original(e,x,h,False)
        c.local_transport=MethodType(port,c)
        try:yield
        finally:delattr(c,"local_transport")
    def receipt(self):
        return dict(retained_bytes=self.bytes,retained_calls=len(self.entries),
            baseline_calls=self.capture_calls,reused_calls=self.hits,recomputed_calls=self.misses,
            bytes_cap=self.max_bytes,original_winner_replay=True)

@torch.no_grad()
def capture_baseline(model,problem,layer,core=None):
    """One actual source forward, retain the complete input of the chosen
    block and (if requested) signed route rows from that SAME traversal.
    No recomputed prefix, no second baseline suffix, no cached history
    across a changed candidate. Fresh histories as in source forward().
    """
    boundaries=[];rows=[];hook=None;patched=False
    def capture(_module,args):
        if not args or len(boundaries):raise ValueError("unexpected source block invocation")
        boundaries.append(args[0].detach().clone())
    if core is not None:
        if ("select_source_experts" in core.__dict__ or
            getattr(core,"route_probe_action",None) is not None or
            hasattr(core,"_retained_hyperfabric_features")):
            raise ValueError("unmodified route")
        original=core.select_source_experts
        def observe(_self,x,h):
            ids,w=original(x,h)
            if ids.shape[1]!=2:raise ValueError("top-two source")
            f=score_features(x[:,None,:].expand_as(h),h,core.hyperfabric_residual)
            a=f[torch.arange(x.shape[0],device=x.device)[:,None],ids]
            rows.append(a[:,0]-a[:,1]);return ids,w
    try:
        if layer is not None:hook=model.blocks[layer].register_forward_pre_hook(capture)
        if core is not None:
            core.select_source_experts=MethodType(observe,core);patched=True
        base=forward(model,problem)
    finally:
        if patched:delattr(core,"select_source_experts")
        if hook is not None:hook.remove()
    if layer is not None and len(boundaries)!=1:raise ValueError("missing source boundary")
    if core is not None and not rows:raise ValueError("no source rows")
    return base,(boundaries[0] if boundaries else None),(torch.cat(rows) if rows else None)

def collective_corners(old, directions, sigma):
    """Eight signed three-axis corners at the same Euclidean trial radius.

    Caller supplies the existing orthonormal signed basis. This is a finite
    source probe, not a bound, semantic face inference or global optimum.
    """
    if len(directions)!=3:return
    step=sigma/math.sqrt(3.)
    for a,b,c in itertools.product((-1,1),repeat=3):
        signs=''.join('+' if v>0 else '-' for v in (a,b,c))
        yield old+step*(a*directions[0]+b*directions[1]+c*directions[2]),'collective:'+signs


@torch.no_grad()
def adaptive_step(model,problem,visit,sigma,layer=None,objective=None,reuse_local=False,proposal_rows=None,coupled=False,collective=False):
    """Earlier router or general parameter family. Recompute complete
    affected suffix for every trial. Full source verifies baseline and
    winning objective; no route-cell or derivative assumption.
    """
    if model.training or type(visit) is not int or visit<0 or not math.isfinite(sigma) or sigma<=0:
        raise ValueError("adaptive scope")
    if type(collective) is not bool:raise ValueError("explicit collective proposal policy")
    if objective is not None and layer is not None:raise ValueError("joint objective uses full source trials")
    if proposal_rows is not None and (objective is None or layer is not None):
        raise ValueError("external signed rows require full joint objective replay")
    if reuse_local and layer is None:raise ValueError("only explicit route-weight updates may reuse local ports")
    families=None;core=None
    if layer is not None:
        if not 0<=layer<len(model.blocks)-1:raise ValueError("earlier route")
        core=model.blocks[layer].moe;p=core.hyperfabric_weight
        name=f"blocks.{layer}.moe.hyperfabric_weight";coordinate=visit
        if not p.requires_grad or core.hyperfabric_residual not in ("pair","e8"):
            raise ValueError("active signed route")
    else:
        name,p,coordinate,families=adaptive_parameter(model,visit)
        if name.startswith("blocks."):layer=int(name.split(".")[1])
    # A shared parameter may also affect an earlier block or endpoint.
    # Fall back to complete source trials for any alias, never reuse its
    # potentially stale boundary. Normal unified network is untied.
    # Distinct Parameter objects can share storage; be conservative.
    aliases=[n for n,q in model.named_parameters(remove_duplicate=False)
             if q is p or q.untyped_storage().data_ptr()==p.untyped_storage().data_ptr()]
    full_trials=objective is not None or layer is None or len(aliases)!=1
    full=lambda:forward(model,problem) if objective is None else objective()
    retained=RetainedLocalTransport(core) if reuse_local and not full_trials else None
    if retained is not None:
        with retained.attach(capture=True):
            source,boundary,design=capture_baseline(model,problem,layer,core)
    elif objective is None:
        source,boundary,design=capture_baseline(model,problem,None if full_trials else layer,core)
    else:source,boundary,design=full(),None,None
    if not bool(torch.isfinite(source[0])):raise ValueError("nonfinite source")
    def evaluate():
        if full_trials:return full()
        if retained is None:return suffix(model,problem,layer,boundary)
        with retained.attach():return suffix(model,problem,layer,boundary)
    base=source
    if proposal_rows is not None:
        if (proposal_rows.ndim!=2 or proposal_rows.shape[1]!=p.numel()
                or proposal_rows.device!=p.device or proposal_rows.dtype!=p.dtype
                or not torch.isfinite(proposal_rows).all()):
            raise ValueError("selected parameter proposal row layout")
        design=proposal_rows
    old=p.clone();directions,kinds=signed_basis(p,design,coordinate)
    base_value=float(base[0]);best=None;best_tensor=None;best_label=None
    trials=[];slopes=[];curves=[];accepted=False;replayed=False;coupling=None
    def trial(candidate,label):
        nonlocal best,best_tensor,best_label
        p.copy_(candidate)
        if torch.equal(p,old):
            trials.append(dict(label=label,changed=False));return base_value
        q=evaluate();v=float(q[0])
        trials.append(dict(label=label,changed=True,objective=v if math.isfinite(v) else None))
        if math.isfinite(v) and v<base_value and (best is None or v<float(best[0])):
            best=q;best_tensor=p.clone();best_label=label
        return v
    try:
        for i,u in enumerate(directions):
            lo=trial(old-sigma*u,f"axis{i}-")
            hi=trial(old+sigma*u,f"axis{i}+")
            slopes.append((hi-lo)/(2*sigma))
            curves.append((hi+lo-2*base_value)/(sigma*sigma))
        # Diagonal secant model in the signed observed plane. Negative
        # curvature is not promoted to positive Fisher curvature.
        # Regularized positive scaling is only a proposal heuristic.
        if slopes and all(math.isfinite(v) for v in slopes+curves):
            coeff=p.new_tensor([-g/max(abs(c),1e-6) for g,c in zip(slopes,curves)])
            if bool(torch.isfinite(coeff).all()) and float(coeff.norm())>0:
                coeff=coeff/coeff.norm()
                u=sum((c*b for c,b in zip(coeff,directions)),torch.zeros_like(p))
                norm=float(u.norm())
                if math.isfinite(norm) and norm>0:
                    u=u/norm
                    for scale in (sigma/2,sigma):
                        trial(old+scale*u,f"contracted:{scale:.17g}")
        if coupled and len(directions)>1 and all(math.isfinite(v) for v in slopes+curves):
            from scripts.x369_route_geometry384 import native_spd_solve
            H=torch.diag(torch.tensor(curves,device=p.device,dtype=torch.float64))
            for i,u in enumerate(directions):
                for j in range(i):
                    w=directions[j]
                    pp=trial(old+sigma*(u+w),f"mixed{i},{j}++")
                    pm=trial(old+sigma*(u-w),f"mixed{i},{j}+-")
                    mp=trial(old+sigma*(-u+w),f"mixed{i},{j}-+")
                    mm=trial(old-sigma*(u+w),f"mixed{i},{j}--")
                    H[i,j]=H[j,i]=(pp-pm-mp+mm)/(4*sigma*sigma)
            coupling=dict(attempted=True,accepted_solve=False,mixed_pairs=len(directions)*(len(directions)-1)//2)
            if bool(torch.isfinite(H).all()):
                # Gershgorin lower bound -> strictly positive metric.
                diagonal=H.diagonal()
                lower=float((diagonal-(H.abs().sum(1)-diagonal.abs())).min())
                floor=max(1e-6,1e-4*float(H.abs().max()))
                shift=max(0.,floor-lower)
                H=H+shift*torch.eye(len(directions),device=p.device,dtype=H.dtype)
                g=torch.tensor(slopes,device=p.device,dtype=H.dtype)
                if bool(torch.isfinite(H).all()) and float(g.norm())>0:
                    try:
                        c,backend=native_spd_solve(H,-g)
                        error=float((H@c+g).norm()/g.norm())
                        coupling.update(shift=shift,backend=backend,residual_relative=error if math.isfinite(error) else None)
                        if math.isfinite(error) and error<=1e-6 and float(g@c)<0:
                            u=sum((v.to(p.dtype)*b for v,b in zip(c,directions)),torch.zeros_like(p))
                            norm=float(u.norm())
                            if math.isfinite(norm) and norm>0:
                                coupling["accepted_solve"]=True
                                u=u/norm
                                for scale in (sigma/2,sigma):
                                    trial(old+scale*u,f"coupled:{scale:.17g}")
                    except (ValueError,RuntimeError,NotImplementedError) as exc:
                        if "out of memory" in str(exc).lower():raise
                        coupling["solve_error"]=str(exc)[:160]
        # Independent full three-direction probes, not inferred from
        # marginal or pair secants. Preserve all orientations and charge
        # each actual trial to the existing source-call counters.
        if collective:
            for candidate,label in collective_corners(old,directions,sigma):
                trial(candidate,label)
        if best_tensor is not None:
            p.copy_(best_tensor);actual=full();replayed=True
            accepted=actual[2:]==best[2:] and all(torch.equal(a,b) for a,b in zip(actual[:2],best[:2])) and float(actual[0])<base_value
    finally:
        if not accepted:p.copy_(old)
    q=actual if accepted else source
    collective_trials=[t for t in trials if t["label"].startswith("collective:")] if collective else []
    collective_receipt=dict(collective_probe=dict(
        dimension=len(directions),attempted=len(collective_trials),
        evaluated=sum(t["changed"] for t in collective_trials),
        winning_orientation=best_label if accepted and best_label.startswith("collective:") else None,
        radius=sigma,global_optimum_certified=False)) if collective else {}
    return dict(**collective_receipt,local_transport_cache=None if retained is None else retained.receipt(),joint_objective=objective is not None,objective_components_before=source[3] if objective is not None else None,
        objective_components_after=q[3] if objective is not None else None,train_ce_before=float(source[1]),train_ce_after=float(q[1]),target_tokens=source[2],
        objective_before=base_value,objective_after=float(q[0]),parameter=name,layer=layer,
        native_coordinate=coordinate,active_parameter_families=families,direction_kinds=kinds,
        observed_rows=0 if design is None else design.shape[0],subspace_dimension=len(directions),
        secant_slopes=[v if math.isfinite(v) else None for v in slopes],
        secant_curvatures=[v if math.isfinite(v) else None for v in curves],
        trials=trials,accepted=accepted,accepted_label=best_label if accepted else None,
        coupled_secant=coupling,
        parameter_delta_norm=float((p-old).norm()),full_source_replay=replayed,
        trial_source_calls=sum(t["changed"] for t in trials),route_cell_fixed=False,
        baseline_source_calls=1,baseline_prefix_recomputations=0,baseline_suffix_recomputations=0,
        full_source_calls=1+int(replayed)+(sum(t["changed"] for t in trials) if full_trials else 0),
        trial_suffix_blocks=0 if full_trials else sum(t["changed"] for t in trials)*(len(model.blocks)-layer),
        aliased_parameter_full_source=full_trials and len(aliases)!=1,
        native_complement_scheduled=True,full_gradient_claimed=False,backward_calls=0)
