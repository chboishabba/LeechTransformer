"""Actual native executor admission on the registered warm language batch.

Comparisons are numerical (not legacy bitwise claims) with exact ordered
route IDs, signs, absent-gradient topology, and native source digest.
No optimizer updates, no holdout, no CPU model fallback.
"""
import time,torch
from models.x369_fixed_recurrent_executor import set_mode,begin_activity,finish_activity
from scripts.x369_geometric_learning import kwargs,loss
from scripts.x369_source_acceptance import model_digest
from scripts.train_lila_dense_gpu_smoke import _capture_rng,_restore_rng

def compare_tensor(a,b,*,name,exact=False):
    if a.shape!=b.shape or a.dtype!=b.dtype:raise ValueError("executor layout "+name)
    if exact:
        if not torch.equal(a,b):raise ValueError("executor discrete route differs "+name)
        return 0.
    # Native output and gradient measurements; not a rounding enclosure.
    if not a.is_floating_point():raise ValueError("expected floating comparison")
    tol=(2e-10,2e-9) if a.dtype==torch.float64 else (2e-5,3e-4)
    torch.testing.assert_close(a,b,atol=tol[0],rtol=tol[1],equal_nan=False,msg=name)
    return float((a-b).abs().max()) if a.numel() else 0.

def executor_parity(model,problem,mode):
    if model.training or mode=="source" or problem[2:]!=(None,None,None):
        raise ValueError("fresh ordinary AR executor parity")
    x,y,_,_,_=problem
    before=model_digest(model);rng=_capture_rng()
    params=list(model.named_parameters())
    def run(policy):
        set_mode(model,policy);model.zero_grad(set_to_none=True);_restore_rng(rng)
        records=[];hooks=[];events=[];pending={}
        def start(m,_a):
            try:
                e=torch.cuda.Event(enable_timing=True);e.record();pending[id(m)]=e
            except (RuntimeError,NotImplementedError):pending[id(m)]=None
        def save(m,_a,out):
            first=pending.pop(id(m),None);last=None
            if first is not None:
                try:last=torch.cuda.Event(enable_timing=True);last.record()
                except (RuntimeError,NotImplementedError):last=None
            events.append((first,last))
            records.append(tuple(v.detach().clone() for v in out))
        for b in model.blocks:
            hooks.append(b.moe.register_forward_pre_hook(start))
            hooks.append(b.moe.register_forward_hook(save))
        try:
            if policy!="source":begin_activity(model)
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();tic=time.perf_counter()
            z,h,_,_=model(x,**kwargs(model))
            v,ce,n=loss(model,h,z,y,None)
            torch.cuda.synchronize();fwd=time.perf_counter()-tic
            tic=time.perf_counter();v.backward()
            activity=None if policy=="source" else finish_activity(model)
            torch.cuda.synchronize();bwd=time.perf_counter()-tic
            peak=torch.cuda.max_memory_allocated()
            layer_ms=[]
            for a,b in events:
                try:layer_ms.append(a.elapsed_time(b) if a is not None and b is not None else None)
                except (RuntimeError,NotImplementedError):layer_ms.append(None)
            # Host copies are comparison evidence only, after measured span.
            grads={k:None if p.grad is None else p.grad.detach().cpu().clone() for k,p in params}
            return dict(records=[tuple(t.cpu() for t in r) for r in records],
                logits=z.detach().cpu(),hidden=h.detach().cpu(),objective=v.detach().cpu(),
                ce=ce.detach().cpu(),targets=n,grads=grads,forward_seconds=fwd,backward_seconds=bwd,
                peak_bytes=peak,activity=activity,layer_ms=layer_ms)
        finally:
            for hook in hooks:hook.remove()
            model.zero_grad(set_to_none=True)
    try:
        old=run("source");new=run(mode)
        if len(old["records"])!=len(model.blocks) or len(new["records"])!=len(old["records"]):
            raise ValueError("executor layer coverage")
        maxima={};layers=[]
        for key in ("logits","hidden","objective","ce"):
            maxima[key]=compare_tensor(old[key],new[key],name=key)
        for i,(a,b) in enumerate(zip(old["records"],new["records"])):
            errors={}
            for j,name in enumerate(("output","history","route_ids","signs","weights")):
                errors[name]=compare_tensor(a[j],b[j],name=f"layer {i} {name}",exact=j in (2,3))
            layers.append(dict(layer=i,max_abs=errors,ordered_ids_exact=True,signs_exact=True,
                source_moe_device_span_ms=old["layer_ms"][i],fixed_moe_device_span_ms=new["layer_ms"][i],
                source_dynamic_expert_nonzero_calls=x.shape[1]*model.blocks[i].moe.num_experts,
                fixed_dynamic_expert_nonzero_calls=0))
        if old["targets"]!=new["targets"]:raise ValueError("target coverage")
        gradient_max=0.;present=0;absent=0
        for key in old["grads"]:
            a,b=old["grads"][key],new["grads"][key]
            if (a is None)!=(b is None):raise ValueError("absent gradient changed: "+key)
            if a is None:absent+=1;continue
            present+=1;gradient_max=max(gradient_max,compare_tensor(a,b,name="gradient "+key))
        def clock(q):
            secs=q["forward_seconds"]+q["backward_seconds"]
            return dict(forward_seconds=q["forward_seconds"],backward_seconds=q["backward_seconds"],
                instrumented_forward_backward_target_tokens_per_second=q["targets"]/max(secs,1e-12),
                peak_gpu_bytes=q["peak_bytes"])
        return dict(passed=True,mode=mode,target_tokens=old["targets"],batch=x.shape[0],
            context=x.shape[1],layers=layers,max_abs=maxima,gradient_max_abs=gradient_max,
            gradient_present=present,gradient_absent=absent,source=clock(old),fixed=clock(new),
            activity=new["activity"],optimizer_step_measured=False,legacy_bitwise_claim=False,
            layer_clock_scope="device event span around each actual recurrent MoE forward, null if unavailable",
            scope="actual warm batch; instrumented forward/backward only; separate registered update measures optimizer")
    finally:
        set_mode(model,mode);model.zero_grad(set_to_none=True);_restore_rng(rng)
        if model_digest(model)!=before:raise ValueError("disposable parity mutated source")


@torch.no_grad()
def resident_parity(model,problem):
    """Check actual full-model no-grad replay, changed input AND live weights.
    Same executor arithmetic must remain bitwise equal on the observed
    rows; the existing source-vs-fixed numerical gate remains separate.
    """
    from models.x369_resident_forward import owners,receipt,_bitwise
    x,y,_,_,_=problem;graphs=owners(model)
    if not graphs or model.training:raise ValueError("resident parity scope")
    before=model_digest(model);p=model.blocks[-1].moe.expert_bias
    original=p.detach().clone()
    def run(z,enabled):
        for o in graphs:o.enabled=enabled
        records=[];hooks=[]
        for b in model.blocks:
            hooks.append(b.moe.register_forward_hook(lambda _m,_a,v:records.append(v)))
        try:
            torch.cuda.synchronize();tic=time.perf_counter()
            q=model(z,return_expert_histories=True,**kwargs(model))
            torch.cuda.synchronize();elapsed=time.perf_counter()-tic
            if len(records)!=len(graphs):raise ValueError("resident layer coverage")
            return [q[0],q[1],*q[4],*(t for r in records for t in r)],elapsed
        finally:
            for h in hooks:h.remove()
    def same(a,b):
        return len(a)==len(b) and all(_bitwise(u,v) for u,v in zip(a,b))
    try:
        a,ea=run(x,False);b,capture=run(x,True);c,replay=run(x,True)
        if not same(a,b) or not same(a,c):raise ValueError("resident first/repeated replay parity")
        # Preserve prior outputs across the next replay. Change actual
        # parameter values in place, not Parameter identity.
        saved=[t.clone() for t in c];p.add_(torch.arange(p.numel(),device=p.device,dtype=p.dtype)*.125)
        d,ed=run(x,False);e,er=run(x,True)
        if not same(d,e) or not same(saved,c):raise ValueError("resident live weights or output ownership")
        # Prove the perturbation was visible to the actual source, not
        # merely compare two unchanged paths.
        if same(a,d):raise ValueError("resident weight perturbation unobserved")
        p.copy_(original)
        z=x.roll(1,dims=-1)
        if torch.equal(z,x):raise ValueError("resident parity requires varying token row")
        f,ef=run(z,False);g,eg=run(z,True)
        if not same(f,g) or same(a,f):raise ValueError("resident changed-input replay")
        h,eh=run(x,True)
        if not same(a,h):raise ValueError("resident restored live source")
        evidence=receipt(model)
        if any(o["captures"]!=1 or o["replays"]<4 for o in evidence):
            raise ValueError("resident replay not exercised at every layer")
        return dict(passed=True,bitwise_same_executor_observed=True,live_parameter_write_observed=True,
            changed_input_observed=True,independent_output_storage=True,source_restored=True,
            eager_seconds=ea,capture_inclusive_seconds=capture,replay_seconds=replay,
            changed_weight_eager_seconds=ed,changed_weight_replay_seconds=er,
            changed_input_eager_seconds=ef,changed_input_replay_seconds=eg,
            restored_replay_seconds=eh,targets=y.numel(),layers=evidence,
            backward_calls=0,sustained_throughput_certified=False)
    finally:
        p.copy_(original)
        for o in graphs:o.enabled=True
        if model_digest(model)!=before:raise ValueError("resident parity mutated source")


@torch.no_grad()
def forward_only_parity(model,problem,mode):
    """No backward even at admission for the resident forward-only arm."""
    from models.x369_resident_forward import owners
    x,y,attn,mask,prefix=problem
    if model.training or any(v is not None for v in (attn,mask,prefix)):
        raise ValueError("ordinary forward-only AR parity")
    before=model_digest(model);graphs=owners(model)
    def run(policy):
        set_mode(model,policy)
        records=[];hooks=[]
        for b in model.blocks:
            hooks.append(b.moe.register_forward_hook(lambda _m,_a,v:records.append(v)))
        try:
            torch.cuda.synchronize();tic=time.perf_counter()
            z,h,_,_=model(x,**kwargs(model));obj,ce,n=loss(model,h,z,y,None)
            torch.cuda.synchronize();elapsed=time.perf_counter()-tic
            return (z,h,obj,ce),records,n,elapsed
        finally:
            for h in hooks:h.remove()
    try:
        for g in graphs:g.enabled=False
        a,ar,n,at=run("source");b,br,m,bt=run(mode)
        if n!=m or len(ar)!=len(br) or len(ar)!=len(model.blocks):
            raise ValueError("source parity coverage")
        errors={name:compare_tensor(u,v,name=name)
            for name,u,v in zip(("logits","hidden","objective","ce"),a,b)}
        layers=[]
        for i,(u,v) in enumerate(zip(ar,br)):
            layers.append(dict(layer=i,max_abs={name:compare_tensor(p,q,name=name,exact=j in (2,3))
                for j,(name,p,q) in enumerate(zip(("output","history","route_ids","signs","weights"),u,v))},
                ordered_ids_exact=True,signs_exact=True))
        return dict(passed=True,mode=mode,batch=x.shape[0],context=x.shape[1],target_tokens=n,
            max_abs=errors,layers=layers,source_forward_seconds=at,fixed_forward_seconds=bt,
            backward_calls=0,gradient_parity_claimed=False)
    finally:
        set_mode(model,mode)
        for g in graphs:g.enabled=True
        if model_digest(model)!=before:raise ValueError("forward-only parity mutated source")
