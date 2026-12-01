"""Proof-bearing bounded pair reachability on the original learned source.
DASHI network decidability donor PR1560; original Leech-LILA Kornienko.
The target is separation of a declared chart or observation, not halting.
Retain exact pair state, path and open frontier; no universal decider.
"""
from collections import deque
from time import monotonic
from scripts.x369_future_realization import pack,unpack

def search_pair(left,right,controls,chart,step,*,budget=16,seconds=30,prior=None):
    controls=tuple(controls)
    if not controls or len(set(controls))!=len(controls) or type(budget) is not int or budget<1 or not 0<seconds<=90:
        raise ValueError("finite declared search scope")
    if chart(left)!=chart(right):raise ValueError("not a same-chart pair")
    seed=(left,right);states=[seed];ids={seed:0};parents=[None];edges=[]
    # BFS over exact paired states; ordered paths survive converging edges.
    # A chart collision is never treated as a repeated exact state.
    i=j=0;hit=None;reason=None
    if prior is not None:
        # Verify old edges against the original source before extending.
        # No untrusted frontier can license an omitted edge.
        verify_pair(prior,left,right,controls,chart,step)
        if prior["trit"]!=0:return prior
        states=[unpack(p) for p in prior["states"]]
        ids={p:k for k,p in enumerate(states)}
        parents=[None if p is None else tuple(p) for p in prior["parents"]]
        edges=[dict(e) for e in prior["edges"]]
        i,j=divmod(len(edges),len(controls))
    prior_edges=len(edges);deadline=monotonic()+seconds
    while i<len(states):
        if len(edges)-prior_edges>=budget or monotonic()>=deadline:
            reason="edge_budget" if len(edges)-prior_edges>=budget else "time_budget";break
        a,b=states[i];u=controls[j];A,x=step(a,u);B,y=step(b,u)
        fields=[]
        if A!=B:fields.append("consumer")
        if chart(x)!=chart(y):fields.append("successor_chart")
        pair=(x,y)
        if pair not in ids:
            ids[pair]=len(states);states.append(pair);parents.append((i,j))
        k=ids[pair]
        edges.append(dict(source=i,control=j,target=k,fields=fields))
        if fields:
            hit=len(edges)-1;break
        j+=1
        if j==len(controls):i+=1;j=0
    trit=1 if hit is not None else (-1 if i==len(states) else 0)
    # An ordered frontier is a residual, not a negative certificate.
    frontier=[] if trit else [[k,u] for k in range(i,len(states))
                              for u in range(j if k==i else 0,len(controls))]
    return dict(schema="x369.future-pair.v1",trit=trit,controls=[pack(u) for u in controls],
        states=[pack(p) for p in states],parents=parents,edges=edges,hit=hit,
        frontier=frontier,stop=reason or ("separated" if trit==1 else "closed_relation"),
        domain="fixed finite alphabet, same frozen source",universal_input_claimed=False)

def verify_pair(receipt,left,right,controls,chart,step):
    """Independent original source callback replay, not table-only trust.
    Every accepted negative must cover every reachable pair/control.
    """
    def require(v,msg):
        if not v:raise ValueError(msg)
    controls=tuple(controls);states=[unpack(p) for p in receipt["states"]]
    require(receipt["schema"]=="x369.future-pair.v1" and controls and len(set(controls))==len(controls)
            and tuple(map(unpack,receipt["controls"]))==controls,"scope")
    require(states and states[0]==(left,right) and len(set(states))==len(states)
            and chart(left)==chart(right),"seed/carrier")
    parents=[None];reachable={0};checked=set();hit=None
    for n,e in enumerate(receipt["edges"]):
        i,j,k=(e[q] for q in ("source","control","target"))
        require(type(i) is int and i in reachable and type(j) is int and 0<=j<len(controls)
                and type(k) is int and 0<=k<len(states) and (i,j) not in checked and hit is None
                and (i,j)==divmod(n,len(controls)),"edge incidence/order")
        a,b=states[i];A,x=step(a,controls[j]);B,y=step(b,controls[j])
        fields=(["consumer"] if A!=B else [])+(["successor_chart"] if chart(x)!=chart(y) else [])
        require((x,y)==states[k] and e["fields"]==fields,"source edge changed")
        checked.add((i,j))
        if k not in reachable:
            require(k==len(parents),"discovery order")
            parents.append([i,j]);reachable.add(k)
        if fields:hit=n
    require(len(reachable)==len(states) and [None if p is None else list(p) for p in receipt["parents"]]==parents,"path provenance")
    missing={(i,j) for i in reachable for j in range(len(controls))}-checked
    trit=1 if hit is not None else (-1 if not missing else 0)
    require(type(receipt["trit"]) is int and receipt["trit"]==trit and receipt["hit"]==hit,"decision mismatch")
    expected=sorted(missing) if trit==0 else []
    require(receipt["frontier"]==[list(p) for p in expected],"frontier mismatch")
    word=None
    if hit is not None:
        e=receipt["edges"][hit];i=e["source"];word=[e["control"]]
        while parents[i] is not None:
            i,j=parents[i];word.append(j)
        word=list(reversed(word))
    return dict(trit=trit,checked_edges=len(checked),pairs=len(states),separator_word_indices=word,
        closed_pair_relation=trit==-1,unresolved_edges=len(missing) if trit==0 else 0,
        scope="declared deterministic callbacks and finite alphabet")

def source_pair(core,x,h,*,budget,seconds,prior=None):
    """Actual single-row native source; zero/observed/negative activation.
    The chart is exact numeric E8 features at zero input, signed zero
    canonicalized ONLY in chart. Fine state and consumer retain IEEE bytes.
    """
    import torch
    from models.x369_binary_hyperfabric import e8_features
    from scripts.native_federated_selected_worker import encode_float,decode_float
    from scripts.audit_x369_actual_leech_neural_action import rawbytes
    if x.shape!=(1,384) or h.shape!=(1,core.num_experts,384) or x.dtype!=torch.float32 or h.dtype!=torch.float32:
        raise ValueError("single-row FP32 source")
    controls=("zero","observed","negative")
    inputs=(torch.zeros_like(x),x,-x);zero=inputs[0]
    def reopen(raw):return decode_float(raw,h.numel(),h.device).reshape(h.shape)
    def key(v):
        if v.is_floating_point() and not bool(torch.isfinite(v).all()):raise ValueError("nonfinite source")
        return str(v.dtype),tuple(v.shape),rawbytes(v).cpu().numpy().tobytes()
    def chart(raw):
        v=e8_features(zero[:,None,:].expand_as(h),reopen(raw))
        return key(torch.where(v==0,torch.zeros_like(v),v))
    def once(raw,u):
        q=core.step(inputs[controls.index(u)],reopen(raw),False)
        return tuple((n,key(q[i])) for i,n in ((0,"output"),(2,"ids"),(3,"signs"),(4,"weights"))),encode_float(q[1])
    def step(raw,u):
        a=once(raw,u)
        if a!=once(raw,u):raise ValueError("nonrepeatable learned edge")
        return a
    left,right=encode_float(h),encode_float(-h)
    if chart(left)!=chart(right):
        return dict(status="not_same_chart",trit=None,activation=pack(encode_float(x)),seeds=[pack(left),pack(right)])
    r=search_pair(left,right,controls,chart,step,budget=budget,seconds=seconds,prior=prior)
    verified=verify_pair(r,left,right,controls,chart,step)
    return dict(status="verified_declared_pair",trit=r["trit"],activation=pack(encode_float(x)),
        input_shape=list(x.shape),history_shape=list(h.shape),receipt=r,verification=verified,
        consumer="output, ordered ids, signs, weights plus zero-input E8 successor chart",
        source_scope="single recurrent layer, single row, fixed finite activation alphabet",
        global_codec_admitted=False)

def audit_model(model,problem,*,budget=16,seconds=30,prior=None):
    import torch
    from types import MethodType
    from scripts.x369_geometric_learning import kwargs
    from scripts.x369_process_geometric_federation import source_revision
    from scripts.x369_unified_source_replay import same_step
    from scripts.native_federated_selected_worker import encode_float
    if model.training or model.cfg.d_model!=384 or not 0<seconds<=60:
        raise ValueError("frozen width384 source and bounded discovery")
    revision=source_revision(model);captures={};installed=[];counts=[0]*len(model.blocks)
    if prior is not None and prior.get("source_revision")!=revision:
        raise ValueError("stale future decision source revision")
    x,_,attn,mask,prefix=problem
    def run():return model(x,attention_mask=attn,denoise_mask=mask,refinement_prefix=prefix,
                           return_expert_histories=True,**kwargs(model))
    def observe(j,original):
        def step(_self,a,h,train_sign=False):
            if train_sign:raise ValueError("frozen source")
            if j not in captures:
                rows=(h!=0).reshape(h.shape[0],-1).any(-1).nonzero(as_tuple=False).flatten()
                if rows.numel():
                    row=int(rows[0]);captures[j]=(counts[j],row,a[row:row+1].clone(),h[row:row+1].clone())
            counts[j]+=1
            return original(a,h,False)
        return step
    with torch.no_grad():
        base=run()
        try:
            for j,b in enumerate(model.blocks):
                c=b.moe
                if "step" in c.__dict__ or getattr(c,"route_probe_action",None) is not None:
                    raise ValueError("unmodified source")
                c.step=MethodType(observe(j,c.step),c);installed.append(c)
            q=run()
        finally:
            for c in installed:delattr(c,"step")
        if not same_step([base[0],base[1]]+list(base[4]),[q[0],q[1]]+list(q[4])):
            raise ValueError("capture changed rollout")
        old={}
        if prior is not None:
            for r in prior["results"]:
                j=r["layer"]
                if j in old or j not in captures:raise ValueError("prior layer identity")
                site,row,a,h=captures[j]
                if r["site"]!=site or r["row"]!=row or unpack(r["activation"])!=encode_float(a):
                    raise ValueError("prior source capture identity")
                if r["status"]=="verified_declared_pair":
                    if r["input_shape"]!=list(a.shape) or r["history_shape"]!=list(h.shape):
                        raise ValueError("prior capture shape")
                    if unpack(r["receipt"]["states"][0])!=(encode_float(h),encode_float(-h)):
                        raise ValueError("prior source seed bytes")
                elif r["status"]=="time_budget":
                    if unpack(r["history"])!=encode_float(h):raise ValueError("prior unresolved history")
                elif r["status"]=="not_same_chart":
                    if tuple(map(unpack,r["seeds"]))!=(encode_float(h),encode_float(-h)):
                        raise ValueError("prior noncollision seed")
                else:raise ValueError("unknown prior status")
                old[j]=r
            if set(old)!=set(captures):raise ValueError("prior capture coverage")
        results=[];deadline=monotonic()+seconds
        for j,(site,row,a,h) in sorted(captures.items()):
            remaining=deadline-monotonic()
            prev=old.get(j)
            if remaining<=0 and prev is None:
                results.append(dict(layer=j,site=site,row=row,status="time_budget",trit=None,
                    activation=pack(encode_float(a)),history=pack(encode_float(h))))
                continue
            if remaining<=0 and prev is not None:
                # Do not advertise un-replayed prior decisions as new verification.
                # Retain the full prior receipt as an explicitly deferred residual.
                results.append(dict(layer=j,site=site,row=row,status="time_budget",trit=None,
                    activation=pack(encode_float(a)),history=pack(encode_float(h)),
                    deferred_prior=prev.get("receipt",prev.get("deferred_prior"))))
                continue
            prior_receipt=None if prev is None else prev.get("receipt",prev.get("deferred_prior"))
            out=source_pair(model.blocks[j].moe,a,h,budget=budget,
                seconds=min(remaining,seconds/max(1,len(captures))),prior=prior_receipt)
            results.append(dict(layer=j,site=site,row=row,**out))
    if source_revision(model)!=revision:raise ValueError("source revision changed")
    return dict(source_revision=revision,results=results,missing_developed_layers=[j for j in range(len(model.blocks)) if j not in captures],
        exact_capture_rollout=True,original_history_retained=True,global_codec_admitted=False,
        discovery_seconds_budget=seconds,verification_time_excluded=True,release_admitted=False)
