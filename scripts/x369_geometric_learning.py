"""Geometric forward-only and masked block learning on actual LeechGPT.

Kornienko original Leech-LILA; DASHI signed/C3 extensions. Dust activation
credit: Dahal, Mandal, Gulbahar, Vegesna. The coordinate line search here
is NOT literal Dust or an unbiased full gradient estimator.
"""
import math
from types import MethodType
import torch
from models.x369_fibre_attention import length as attention_length
from torch.nn import functional as F
from models.trialectic_wave_prior import unwave3,rotate3,directed_trialectic_invariants

def block_mask(length,prefix,device):
    if not 0<=prefix<length:raise ValueError("nonempty refinement block")
    i=torch.arange(length,device=device)
    return (i[None,:]<=i[:,None]) | ((i[:,None]>=prefix)&(i[None,:]>=prefix))

def corrupt(ids,prefix,seed,rounds):
    if not 0<=prefix<ids.shape[1] or rounds<1:raise ValueError("corruption")
    g=torch.Generator(device="cpu").manual_seed(seed)
    # Explicit discrete absorbing-mask forward process; uniform noise level.
    level=int(torch.randint(1,rounds+1,(),generator=g))
    n=ids.shape[1]-prefix;k=max(1,math.ceil(n*level/rounds))
    mask=torch.zeros(ids.shape,dtype=torch.bool)
    for row in mask:
        row[prefix+torch.randperm(n,generator=g)[:k]]=True
    return mask.to(ids.device),level

def task(ids,kind,prefix,seed,rounds):
    if kind=="ar":
        return ids[:,:-1].contiguous(),ids[:,1:].contiguous(),None,None,None
    if kind!="block":raise ValueError("objective")
    mask,_=corrupt(ids,prefix,seed,rounds)
    # Erase target token IDs at masked sites as well as their embeddings.
    return ids.masked_fill(mask,0),ids,block_mask(ids.shape[1],prefix,ids.device),mask,prefix

def loss(model,hidden,logits,targets,mask):
    y=logits.flatten(0,1) if mask is None else logits[mask]
    t=targets.flatten() if mask is None else targets[mask]
    ce=F.cross_entropy(y,t)
    objective=ce+model.cfg.lambda_geo*model.resonance_loss_fn(hidden) if model.cfg.lambda_geo>0 else ce
    return objective,ce,t.numel()

def kwargs(model):
    return dict(student_only=model.cfg.moe_guarded_ffn,use_resonator=False)

def forward(model,problem):
    x,y,attn,mask,prefix=problem
    logits,h,_,_=model(x,attention_mask=attn,denoise_mask=mask,refinement_prefix=prefix,**kwargs(model))
    return loss(model,h,logits,y,mask)

@torch.no_grad()
def prefix_state(model,problem,layer):
    """Exact source block-boundary factorization for frozen earlier blocks.
    No dropout, cache, stale history or parameter update in the prefix.
    Retain complete hidden field (not a lossy Fourier magnitude).
    """
    if model.training or not 0<=layer<=len(model.blocks):raise ValueError("eval prefix")
    x,_,attn,mask,prefix=problem
    h=model.tok_emb(x)
    if mask is not None:h=h.masked_fill(mask[...,None],0.)
    h=h+model.pos_emb[:,:x.shape[1]]
    for b in model.blocks[:layer]:
        h,_,_=b(h,return_expert_history=True,student_only=model.cfg.moe_guarded_ffn,
                attention_mask=attn,refinement_prefix=prefix)
    return h

@torch.no_grad()
def suffix_hidden(model,problem,layer,h):
    _,_,attn,_,prefix=problem
    for b in model.blocks[layer:]:
        h,_,_=b(h,return_expert_history=True,student_only=model.cfg.moe_guarded_ffn,
                attention_mask=attn,refinement_prefix=prefix)
    return model.final_norm(h)

@torch.no_grad()
def suffix(model,problem,layer,h):
    _,y,_,mask,_=problem
    h=suffix_hidden(model,problem,layer,h)
    return loss(model,h,model.head(h),y,mask)

@torch.no_grad()
def shared_readout(model):
    return (model.head.weight is model.tok_emb.weight or
        model.head.weight.untyped_storage().data_ptr()==model.tok_emb.weight.untyped_storage().data_ptr())

def head_credit(model,h,targets,mask,proposal_only=False):
    """Exact real CE derivative via forward sufficient statistics.
    No backprop; resonance loss is independent of this untied head.
    """
    if shared_readout(model) and not proposal_only:raise ValueError("tied head requires complete source replay")
    x=h.reshape(-1,h.shape[-1]) if mask is None else h[mask]
    y=targets.flatten() if mask is None else targets[mask]
    p=torch.softmax(model.head(x),-1)
    p.scatter_add_(1,y[:,None],-torch.ones_like(y[:,None],dtype=p.dtype))
    g=p.T@x/len(y)
    if not bool(torch.isfinite(g).all()):raise ValueError("nonfinite readout credit")
    return g

def axis(n,index,ref):
    """Complete orthogonal C3 triad chart; retain DC and signed phase.
    Nontriadic dimensions use original coordinate axes.
    """
    q=ref.new_zeros(n);q[index%n]=1
    return unwave3(q) if n%3==0 else q

def direction(p,index):
    if p.ndim==1:return axis(p.numel(),index,p)
    if p.ndim==2:
        a=axis(p.shape[0],index%p.shape[0],p)
        b=axis(p.shape[1],index//p.shape[0],p)
        return a[:,None]*b[None,:]
    raise ValueError("unsupported parameter geometry")

def candidates(model):
    """All affine/vector parameters in active blocks, excluding frozen
    gates/teacher and source-frozen parameters. Embeddings and positions
    are not part of this restricted forward-only coordinate optimizer.
    """
    out=[]
    for i,b in enumerate(model.blocks):
        for name,p in b.named_parameters():
            if p.requires_grad and p.ndim in (1,2) and not name.startswith("ffn.") and name!="quality_gate":
                out.append((i,name,p))
    if not out:raise ValueError("no block parameters")
    return out

def resonance_credit(model,h):
    """Selected-cosine differential on the actual source resonance basis.
    At max ties use the source torch.max first-index branch; at the norm
    clamp boundary use the native clamp convention. Away from these
    boundaries this is the ordinary real derivative.
    """
    v=h.reshape(*h.shape[:2],h.shape[-1]//24,24)
    norm=torch.linalg.vector_norm(v,dim=-1,keepdim=True)
    eps=1e-12 # F.normalize default in LeechResonanceLoss
    denom=norm.clamp_min(eps);u=v/denom
    basis=F.normalize(model.resonance_loss_fn.basis,dim=-1)
    scores=u@basis.T
    winners=scores.max(-1).indices
    selected=basis[winners]
    radial=u*(u*selected).sum(-1,keepdim=True)
    g=-(selected-torch.where(norm>=eps,radial,torch.zeros_like(radial)))/denom
    return (g/(v.numel()//24)).reshape_as(h)

def final_raw_credit(model,raw,z,y,mask,n,include_resonance=False):
    """Final pre-LayerNorm CE, optionally actual resonance differential."""
    prob=z.softmax(-1)
    prob.scatter_add_(-1,y[...,None],-torch.ones_like(y[...,None],dtype=prob.dtype))
    if mask is not None:prob=prob.masked_fill(~mask[...,None],0.)
    v=(prob@model.head.weight)/n
    ln=model.final_norm
    if include_resonance and model.cfg.lambda_geo>0:
        v=v+model.cfg.lambda_geo*resonance_credit(model,ln(raw))
    g=v*ln.weight if ln.weight is not None else v
    c=raw-raw.mean(-1,keepdim=True)
    inv=(c.square().mean(-1,keepdim=True)+ln.eps).rsqrt()
    u=c*inv
    return inv*(g-g.mean(-1,keepdim=True)-u*(g*u).mean(-1,keepdim=True))

class RouteCellChanged(ValueError):
    pass

@torch.no_grad()
def final_route_observe(model,problem,boundary,retained=None):
    """Actual final-layer selected execution, once. The route cell
    includes all ordered IDs and both incoming and outgoing histories.
    """
    b=model.blocks[-1];m=b.moe;_,y,attn,mask,prefix=problem
    if m.route_geometry!="c2_c3_residual" or getattr(m,"route_probe_action",None) is not None:
        raise ValueError("coherent unperturbed C3 required")
    records=[]
    def observe(x,h,ids,w,values,h1):
        rows=torch.arange(x.shape[0],device=x.device)[:,None]
        selected=h[rows,ids]
        phase=rotate3(x)[:,None,:].expand_as(selected)
        phi=directed_trialectic_invariants(phase,selected)
        records.append((ids.clone(),h.clone(),h1.clone(),w.clone(),values,phi,x.clone()))
    if hasattr(m,"_selected_credit_observer") or "step" in m.__dict__:
        raise ValueError("nested credit observer")
    original=m.step
    def step(_self,x,h,train_sign=False):
        if train_sign:raise ValueError("fixed cell eval only")
        if retained is None:
            q=original(x,h,train_sign=False)
            records[-1]=records[-1]+(q[3].clone(),)
            return q
        i=len(records)
        if i>=len(retained):raise RouteCellChanged("extra site")
        ids0,h0,h1,_,values,phi,x0,signs=retained[i]
        if not torch.equal(x,x0) or not torch.equal(h,h0):
            raise RouteCellChanged("incoming boundary")
        ids,w=m.select_source_experts(x,h)
        if not torch.equal(ids,ids0):raise RouteCellChanged("ordered route IDs")
        # Preserve the actual original expert-ID reduction order.
        from models.x369_fixed_recurrent_executor import mix_selected
        result=mix_selected(m,x,ids,w,values)
        records.append((ids,h,h1,w,values,phi,x,signs))
        return result,h1.clone(),ids,signs,w
    if retained is None:m._selected_credit_observer=observe
    m.step=MethodType(step,m)
    try:
        raw,_,_=b(boundary,return_expert_history=True,student_only=model.cfg.moe_guarded_ffn,
                   attention_mask=attn,refinement_prefix=prefix)
        if retained is not None and len(records)!=len(retained):
            raise RouteCellChanged("missing site")
    finally:
        delattr(m,"step")
        if retained is None:delattr(m,"_selected_credit_observer")
    norm=model.final_norm(raw);z=model.head(norm)
    base,ce,n=loss(model,norm,z,y,mask)
    return raw,z,base,ce,n,records

@torch.no_grad()
def final_route_credit(model,problem,observed,include_resonance=False):
    raw,z,_,_,n,records=observed
    _,y,_,mask,prefix=problem
    g=final_raw_credit(model,raw,z,y,mask,n,include_resonance)
    B,T,D=g.shape
    p=T if prefix is None else prefix
    groups=[g[:,i] for i in range(p)]
    if p<T:groups.append(g[:,p:].reshape(B*(T-p),D))
    if len(groups)!=len(records):raise ValueError("route observation site count")
    grad=g.new_zeros(D)
    for a,(_,_,_,w,values,phi,_,_) in zip(groups,records):
        if a.shape[0]!=w.shape[0]:raise ValueError("route observation row count")
        v=(values*a[:,None,:]).sum(-1)
        credit=w*(v-(w*v).sum(-1,keepdim=True))
        grad+=(credit[...,None]*phi).sum((0,1))
    # Unary contribution is a common score gauge in exact arithmetic.
    return torch.cat((torch.zeros_like(grad),grad))[None]

@torch.no_grad()
def route_boundary(model,problem,boundary):
    """Observe the actual attention and even channel exactly once.
    Valid only for the standalone student/teacher-free eval contract.
    """
    b=model.blocks[-1];att=[];even=[]
    if model.training:raise ValueError("eval route boundary")
    hooks=[b.attn.register_forward_hook(lambda _m,_a,v:att.append(v[0].detach()))]
    if b.even_student is not None:
        hooks.append(b.even_student.register_forward_hook(lambda _m,_a,v:even.append(v.detach())))
    try:base=final_route_observe(model,problem,boundary)
    finally:
        for hook in hooks:hook.remove()
    if len(att)!=1 or len(even)!=int(b.even_student is not None):
        raise ValueError("route boundary occurrence")
    residual=boundary+att[0]
    return base,residual,None if not even else b.even_output_scale*even[0]

@torch.no_grad()
def route_reweight(model,problem,context,score_cache=None):
    """Retain all invariant final-block work. Source routes and exact
    expert-ID accumulation order are recomputed; a changed cell refuses.
    Incoming histories stay fixed by induction on prefix sites and by
    the independent candidate fan-out from the last prefix history.
    """
    base,residual,even=context
    m=model.blocks[-1].moe;_,y,_,mask,prefix=problem
    B,T,D=residual.shape;p=T if prefix is None else prefix
    if len(base[5])!=p+int(p<T):raise ValueError("route site count")
    outputs=[];records=[];guards=[]
    fixed=getattr(m,"_fixed_executor","source")!="source"
    if score_cache is not None and len(score_cache)!=len(base[5]):
        raise ValueError("retained score cache site count")
    for i,(ids0,h,h1,_,values,phi,x,signs) in enumerate(base[5]):
        if score_cache is None:ids,w=m.select_source_experts(x,h)
        else:
            if hasattr(m,"_retained_hyperfabric_features"):
                raise ValueError("nested hyperfabric score cache")
            m._retained_hyperfabric_features=(x,h,score_cache[i])
            try:ids,w=m.select_source_experts(x,h)
            finally:delattr(m,"_retained_hyperfabric_features")
        # Independent frozen-history rows can be checked collectively.
        # If any ordered route differs, all provisional output is refused
        # before it reaches the objective or any source update.
        if fixed:guards.append((ids==ids0).all())
        elif not torch.equal(ids,ids0):raise RouteCellChanged("ordered route IDs")
        from models.x369_fixed_recurrent_executor import mix_selected
        result=mix_selected(m,x,ids,w,values)
        outputs.append(result);records.append((ids,h,h1,w,values,phi,x,signs))
    if guards and not bool(torch.stack(guards).all()):raise RouteCellChanged("ordered route IDs")
    pre=torch.stack(outputs[:p],dim=1) if p else residual[:,:0]
    expert=torch.cat((pre,outputs[-1].reshape(B,T-p,D)),dim=1) if p<T else pre
    delta=expert if even is None else expert+even
    raw=residual+delta
    norm=model.final_norm(raw);z=model.head(norm)
    objective,ce,n=loss(model,norm,z,y,mask)
    return raw,z,objective,ce,n,records

def route_cell_equal(a,b):
    """One host admission for all original route/history witnesses."""
    if len(a)!=len(b):return False
    checks=[]
    for u,v in zip(a,b):
        for x,y in zip(u[:3],v[:3]):
            if x.shape!=y.shape or x.device!=y.device:return False
            checks.append((x==y).all())
    return not checks or bool(torch.stack(checks).all())

@torch.no_grad()
def final_route_step(model,problem,lr,sigma=None):
    """Trust-radius line search in the complete relative C3 direction.

    Probe only score reweighting on the fixed selected-history cell.
    Check baseline native replay bitwise; independently reopen a chosen
    proposal through the original expert executor before committing.
    """
    j=len(model.blocks)-1;b=model.blocks[j];p=b.moe.c3_residual_weight
    if not p.requires_grad or not math.isfinite(lr) or lr<=0 or (
            sigma is not None and (not math.isfinite(sigma) or sigma<=0)):
        raise ValueError("route update budget")
    boundary=prefix_state(model,problem,j)
    context=route_boundary(model,problem,boundary)
    base=context[0]
    replay=route_reweight(model,problem,context)
    if not all(torch.equal(x,y) for x,y in zip(base[:4],replay[:4])):
        raise ValueError("native retained route replay differs from source")
    grad=final_route_credit(model,problem,base,include_resonance=True)
    if not bool(torch.isfinite(grad).all()):raise ValueError("nonfinite route credit")
    norm=float(grad.norm())
    old=p.clone();accepted=False;cell=False;changed=False
    # Existing sigma is a radius in coefficient space, not a learning
    # rate. The gradient step is clipped to the declared radius.
    scales=[lr]
    if sigma is not None and norm>0:
        radius_scale=sigma/norm
        scales=[min(lr,radius_scale),radius_scale,radius_scale/2,radius_scale/4]
    scales=sorted(set(scales))
    if not all(math.isfinite(v) and v>0 for v in scales):
        raise ValueError("route scale")
    trials=[];best=None;best_scale=None;full_replay=False
    try:
        for scale in scales:
            p.copy_(old-scale*grad)
            differs=not torch.equal(old,p);changed|=differs
            if not differs:
                trials.append(dict(scale=scale,changed=False,cell=None,objective=None));continue
            try:
                trial=route_reweight(model,problem,context)
            except RouteCellChanged:
                trials.append(dict(scale=scale,changed=True,cell=False,objective=None));continue
            cell=True
            finite=bool(torch.isfinite(trial[2]))
            v=float(trial[2]) if finite else None
            trials.append(dict(scale=scale,changed=True,cell=True,objective=v))
            if finite and v<float(base[2]) and (best is None or v<float(best[2])):
                best=trial;best_scale=scale
        if best is not None:
            p.copy_(old-best_scale*grad)
            actual=final_route_observe(model,problem,boundary);full_replay=True
            same_cell=route_cell_equal(base[5],actual[5])
            accepted=same_cell and all(torch.equal(x,y) for x,y in zip(best[:4],actual[:4])) and bool(
                torch.isfinite(actual[2]) and actual[2]<base[2])
    finally:
        if not accepted:p.copy_(old)
    result=actual if accepted else base
    return dict(train_ce_before=float(base[3]),train_ce_after=float(result[3]),
        objective_before=float(base[2]),objective_after=float(result[2]),target_tokens=base[4],
        layer=j,parameter="moe.c3_residual_weight",route_cell_retained=cell,
        route_proposal_changed=changed,route_accepted=accepted,route_gradient_norm=norm,
        route_parameter_delta_norm=float((p-old).norm()),route_trials=trials,
        selected_route_scale=best_scale if accepted else None,
        retained_baseline_exact=True,full_source_replay=full_replay,
        full_expert_suffix_calls=1+int(full_replay),
        prefix_blocks=j,suffix_blocks=1+int(full_replay),
        retained_reweight_calls=1+sum(q["changed"] for q in trials),
        retained_attention_and_even=True,
        backward_calls=0,full_gradient_claimed=False,
        proposal="fixed-route relative C3 trust-radius; retained expert values, full source acceptance")

@torch.no_grad()
def final_affine_step(model,problem,lr):
    """Contract the complete final even affine CE derivative from the
    observed boundary, no model backward and no per-coordinate probes.
    Both CE and source resonance contribute to the proposal differential.
    Real piecewise identities; native full last-block replay governs.
    """
    b=model.blocks[-1];j=len(model.blocks)-1
    if b.even_student is None or not b.even_student[-1].weight.requires_grad:
        raise ValueError("trainable final even affine required")
    linear=b.even_student[-1];_,y,attn,mask,prefix=problem
    h=prefix_state(model,problem,j);captured=[]
    hook=linear.register_forward_pre_hook(lambda _m,args:captured.append(args[0].detach()))
    try:
        raw,_,_=b(h,return_expert_history=True,student_only=model.cfg.moe_guarded_ffn,
                   attention_mask=attn,refinement_prefix=prefix)
    finally:hook.remove()
    if len(captured)!=1:raise ValueError("final affine occurrence")
    a=captured[0];norm=model.final_norm(raw);z=model.head(norm)
    base,ce,n=loss(model,norm,z,y,mask)
    dr=final_raw_credit(model,raw,z,y,mask,n,include_resonance=True)*b.even_output_scale
    dw=dr.flatten(0,1).T@a.flatten(0,1)
    db=dr.sum((0,1))
    if not bool(torch.isfinite(dw).all() and torch.isfinite(db).all()):
        raise ValueError("nonfinite affine contraction")
    old=linear.weight.clone();bias=linear.bias
    oldb=None if bias is None else bias.clone()
    accepted=False
    try:
        linear.weight.copy_(old-lr*dw)
        if bias is not None and bias.requires_grad:bias.copy_(oldb-lr*db)
        final,final_ce,_=suffix(model,problem,j,h)
        accepted=bool(torch.isfinite(final) and final<=base)
    finally:
        if not accepted:
            linear.weight.copy_(old)
            if bias is not None:bias.copy_(oldb)
    if not accepted:final,final_ce=base,ce
    return dict(train_ce_before=float(ce),train_ce_after=float(final_ce),
        objective_before=float(base),objective_after=float(final),target_tokens=n,
        layer=j,parameter="even_student.final_affine",affine_accepted=accepted,
        affine_gradient_norm=float(dw.norm()),prefix_blocks=j,suffix_blocks=2,
        backward_calls=0,full_gradient_claimed=False,
        proposal="piecewise real CE+resonance local differential; native replay")

@torch.no_grad()
def geometric_step(model,problem,step,lr,sigma):
    """One exact head update + one deterministic signed C3 coordinate
    line search on a source block. Recompute affected suffix only.
    Objective acceptance uses fit batch alone; no dev selection.
    """
    model.eval()
    if lr<=0 or sigma<=0 or step<1 or not model.head.weight.requires_grad:raise ValueError("update budget/head")
    x,y,_,mask,_=problem
    if step%(2*len(model.blocks))==1:
        return final_route_step(model,problem,lr,sigma)
    if step%4==0 and model.blocks[-1].even_student is not None:
        return final_affine_step(model,problem,lr)
    arms=candidates(model)
    # Route coordinates first: common activation-only scores cancel.
    # Alternate actual C3 relational weights with the remaining hidden
    # operators. Visit late layers first for the smallest causal suffix.
    routes=[v for v in reversed(arms) if v[1]=="moe.c3_residual_weight"]
    other=[v for v in reversed(arms) if v[1]!="moe.c3_residual_weight"]
    selected=routes if step%2 and routes else other
    if not selected:selected=arms
    k=(step-1)//2 if step%2 else (step-2)//4
    layer,name,p=selected[k%len(selected)]
    coordinate=k//len(selected)
    boundary=prefix_state(model,problem,layer)
    h=suffix_hidden(model,problem,layer,boundary)
    z=model.head(h);base,ce,n=loss(model,h,z,y,mask)
    old=model.head.weight.clone();shared=shared_readout(model)
    grad=head_credit(model,h,y,mask,proposal_only=shared)
    head_accept=False
    try:
        model.head.weight.copy_(old-lr*grad)
        # For tied embeddings this is only a readout-derived proposal:
        # input embeddings and every block change, so full source
        # evaluation is necessary before retaining any update.
        trial=forward(model,problem)[0] if shared else loss(model,h,model.head(h),y,mask)[0]
        head_accept=bool(torch.isfinite(trial) and trial<=base)
    finally:
        if not head_accept:model.head.weight.copy_(old)
    if shared and head_accept:
        boundary=prefix_state(model,problem,layer)
        h=suffix_hidden(model,problem,layer,boundary)
    if name=="moe.c3_residual_weight":
        # Prior exact relative-score weld: remove only common unary gauge.
        # Keep every signed/DC relational coordinate. Phase axes first.
        d=p.shape[-1]//2;j=(coordinate+1)%d
        u=torch.cat((p.new_zeros(d),axis(d,j,p)))[None]
    else:u=direction(p,coordinate)
    old=p.clone()
    baseline,_,_=loss(model,h,model.head(h),y,mask)
    best=float(baseline);chosen=0
    try:
        for sign in (-1,1):
            p.copy_(old+sign*sigma*u)
            v,_,_=suffix(model,problem,layer,boundary)
            if bool(torch.isfinite(v)) and float(v)<best:best=float(v);chosen=sign
    finally:p.copy_(old)
    if chosen:p.copy_(old+chosen*sigma*u)
    final,final_ce,_=suffix(model,problem,layer,boundary)
    if not bool(torch.isfinite(final)) or float(final)>float(baseline):
        p.copy_(old);raise ValueError("line search replay failed")
    return dict(train_ce_before=float(ce),train_ce_after=float(final_ce),
        objective_before=float(base),objective_after=float(final),target_tokens=n,
        head_accepted=head_accept,tied_readout_full_source_proposal=shared,layer=layer,parameter=name,coordinate=coordinate,
        accepted_sign=chosen,prefix_blocks=layer,
        suffix_blocks=4*(len(model.blocks)-layer),backward_calls=0,
        full_gradient_claimed=False)

@torch.no_grad()
def committed_prefix(model,ids):
    if model.training or ids.ndim!=2 or ids.shape[1]<1:
        raise ValueError("nonempty immutable eval prefix")
    q=model(ids,use_cache=True,return_expert_histories=True,**kwargs(model))
    return q[3],q[4],ids.shape[1]

@torch.no_grad()
def candidate_logits(model,ids,mask,context):
    kv,hist,p=context
    B,T=ids.shape
    if (model.training or mask.shape!=ids.shape or mask.dtype!=torch.bool or
        p+T>model.cfg.block_size or len(kv)!=len(model.blocks) or len(hist)!=len(model.blocks)):
        raise ValueError("candidate boundary")
    h=model.tok_emb(ids).masked_fill(mask[...,None],0.)+model.pos_emb[:,p:p+T]
    attn=torch.ones((T,p+T),device=ids.device,dtype=torch.bool)
    for i,b in enumerate(model.blocks):
        if attention_length(kv[i])!=p or hist[i].shape[0]!=B:
            raise ValueError("prefix history/KV mismatch")
        h,_,_=b(h,past_kv=kv[i],use_cache=True,expert_history=hist[i],
                return_expert_history=True,student_only=model.cfg.moe_guarded_ffn,
                attention_mask=attn,refinement_prefix=0)
    return model.head(model.final_norm(h))

@torch.no_grad()
def refine(model,prefix_ids,block,rounds,cached=False):
    """Monotone absorbing-mask reverse refinement, not AR relabeling.
    Each round predicts every still-masked position from the same
    revision; commit the most confident fixed number. Fresh histories
    from complete current revision; no stale autoregressive KV reuse.
    """
    if prefix_ids.ndim!=2 or prefix_ids.shape[0]!=1 or block<1 or rounds<1:
        raise ValueError("single block refinement")
    p=prefix_ids.shape[1];n=p+block
    if n>model.cfg.block_size:raise ValueError("block budget")
    model.eval();ids=torch.cat((prefix_ids,prefix_ids.new_zeros(1,block)),1)
    mask=torch.zeros_like(ids,dtype=torch.bool);mask[:,p:]=True
    attn=block_mask(n,p,ids.device);trace=[]
    context=committed_prefix(model,prefix_ids) if cached else None
    for i in range(min(rounds,block)):
        if cached:
            z=candidate_logits(model,ids[:,p:],mask[:,p:],context)
            logits=torch.cat((z.new_zeros((1,p,z.shape[-1])),z),1)
        else:logits=model(ids,attention_mask=attn,denoise_mask=mask,refinement_prefix=p,**kwargs(model))[0]
        prob=logits.softmax(-1);conf,choices=prob.max(-1)
        if not bool(torch.isfinite(conf).all()):raise ValueError("nonfinite refinement")
        remaining=int(mask.sum());k=math.ceil(remaining/(min(rounds,block)-i))
        pos=conf[0].masked_fill(~mask[0],-1).topk(k).indices
        ids[0,pos]=choices[0,pos];mask[0,pos]=False
        trace.append(dict(round=i+1,committed=k,remaining=int(mask.sum()),
                          positions=pos.tolist(),ids=ids[0,pos].tolist()))
    if bool(mask.any()):raise AssertionError("incomplete refinement")
    return ids[:,p:],trace
