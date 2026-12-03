"""Causal CNS event -> population -> learner alignment, native tensors.
A connectome is not a spike recording. Only explicitly attributed spike
events enter the spike encoder; signed continuous states are a separate
lane. Integer clock ticks are shared by both models, never inferred from
wall clock or hidden similarity. No neuron-square or time-neuron matrix.
"""
import math
import torch

@torch.no_grad()
def population_interval(trace,tau,group,age,elapsed,multiplicity=None):
    """One strict-past interval. Shared offline/online accumulation.
    group excludes -1; age in seconds, strictly positive.
    """
    trace.mul_(torch.exp(-elapsed/tau))
    mass=torch.ones_like(age) if multiplicity is None else multiplicity.to(age)
    count=trace.new_zeros(trace.shape[1]).index_add_(0,group,mass)
    trace.index_add_(1,group,torch.exp(-age[None,:]/tau)*mass[None,:])
    return torch.cat((count,trace.flatten()))

@torch.no_grad()
def spike_features(ticks,neurons,boundaries,population,*,start,tick_seconds,taus,max_events=2_000_000):
    """Encode events in [previous boundary, current boundary).
    population: [neuron] long, -1 excludes a neuron, contiguous group IDs.
    For each time constant, keep sum exp(-(boundary-event)/tau).
    Output [decision, group*(1+len(taus))], counts then traces.
    Raw spikes stay cold. Boundary-equal events belong to NEXT interval.
    """
    if (type(start)is not int or not math.isfinite(tick_seconds) or tick_seconds<=0
            or not taus or any(not math.isfinite(t) or t<=0 for t in taus)
            or len(set(taus))!=len(taus) or len(taus)>8):
        raise ValueError("clock and fixed temporal scales")
    if any(v.ndim!=1 or v.dtype!=torch.long or v.device!=ticks.device
           for v in (ticks,neurons,boundaries,population)):
        raise ValueError("integer event addresses on same device")
    if (ticks.shape!=neurons.shape or ticks.numel()>max_events or not boundaries.numel()
            or not population.numel() or int(boundaries[0])<start
            or bool((boundaries[1:]<=boundaries[:-1]).any())
            or bool((ticks[1:]<ticks[:-1]).any())
            or bool(((ticks<start)|(ticks>=boundaries[-1])).any())
            or bool(((neurons<0)|(neurons>=population.numel())).any())
            or bool((population< -1).any())):
        raise ValueError("bounded ordered event support")
    g=int(population.max())+1
    if not 1<=g<=4096 or torch.unique(population[population>=0]).numel()!=g:
        raise ValueError("explicit population partition")
    if boundaries.numel()*g*(1+len(taus))>4_194_304:raise ValueError("population output budget")
    ends=torch.searchsorted(ticks,boundaries,right=False).cpu().tolist()
    bs=boundaries.cpu().tolist();trace=torch.zeros((len(taus),g),device=ticks.device,dtype=torch.float64)
    tau=trace.new_tensor(taus)[:,None];out=[];lo=0;prev=start
    for hi,b in zip(ends,bs):
        group=population[neurons[lo:hi]];keep=group>=0;group=group[keep]
        age=(b-ticks[lo:hi][keep]).double()*tick_seconds
        out.append(population_interval(trace,tau,group,age,(b-prev)*tick_seconds))
        lo=hi;prev=b
    return torch.stack(out)

def fit(x,y,ridge):
    x=torch.cat((x,torch.ones_like(x[:,:1])),1)
    if x.shape[1]<=x.shape[0]:
        a=x.T@x
        return torch.linalg.solve(a+ridge*torch.eye(a.shape[0],device=x.device,dtype=x.dtype),x.T@y)
    a=x@x.T
    return x.T@torch.linalg.solve(a+ridge*torch.eye(a.shape[0],device=x.device,dtype=x.dtype),y)

def predict(w,x):return torch.cat((x,torch.ones_like(x[:,:1])),1)@w

def cka(x,y):
    x=x-x.mean(0);y=y-y.mean(0)
    d=(x.T@x).norm()*(y.T@y).norm()
    return None if not bool(d>0) else float((x.T@y).square().sum()/d)

@torch.no_grad()
def audit(episodes,*,lag,rank,ridge,device="cuda",evaluate="dev",max_rows=4096,common_start=None):
    """Nonnegative lag: CNS at i, learner at i+lag, same episode only.
    Control for local observation and previous executed commands at the
    *target* boundary, plus previous learner state. Compare same rows.
    Train-only scale/POD/fit. Null rotates CNS residuals within each
    episode, preserving residual marginals; no cross-split leakage.
    Diagnostic predictive association, not causality or native transfer.
    """
    from scripts.x369_teacher_geometry import fit_charts
    if (type(lag)is not int or lag<0 or type(rank)is not int or rank<1
            or not 0<ridge<float("inf") or evaluate not in ("dev","heldout")
            or not 1<=max_rows<=4096):raise ValueError("registered audit")
    common_start=max(1,lag) if common_start is None else common_start
    if type(common_start)is not int or common_start<max(1,lag):raise ValueError("common lag cohort")
    groups={"train":[],"dev":[],"heldout":[]};ids=set();families={};clock=None;identity=None;total=0
    for e in episodes:
        sp=e["split"];rev=tuple(e[k] for k in ("cns_revision","lila_revision","port_revision","signal_kind","clock_revision"))
        if (sp not in groups or not e["id"] or e["id"] in ids or not e["family"] or not all(rev)
                or e["signal_kind"] not in ("continuous_model","simulated_spikes","recorded_spikes")):
            raise ValueError("attributed signal kind")
        if identity is None:identity=rev
        if identity!=rev:raise ValueError("mixed signal/revision")
        ids.add(e["id"])
        if families.setdefault(e["family"],sp)!=sp:raise ValueError("family leakage")
        t=torch.as_tensor(e["ticks"])
        if t.ndim!=1 or t.dtype!=torch.long or len(t)<common_start+2 or not bool((t[1:]>t[:-1]).all()):
            raise ValueError("decision clock")
        dt=t[1:]-t[:-1]
        if not bool((dt==dt[0]).all()):raise ValueError("uniform decision ticks for lag audit")
        if clock is None:clock=int(dt[0])
        if int(dt[0])!=clock:raise ValueError("mixed decision clock")
        c,h,o,a,y=(torch.as_tensor(e[k],device=device,dtype=torch.float64) for k in ("cns","lila","observation","command","consequence"))
        if any(v.ndim!=2 or len(v)!=len(t) or not v.shape[1] or not torch.isfinite(v).all() for v in (c,h,o,a,y)):
            raise ValueError("paired boundary features")
        j=torch.arange(common_start,len(t),device=device);i=j-lag
        # No target command or future consequence in nuisance features.
        b=torch.cat((o[j],a[j-1],h[j-1]),1)
        groups[sp].append((c[i],h[j],b,y[j],a[j]));total+=len(j)
        if total>max_rows or max(c.shape[1],h.shape[1],b.shape[1],y.shape[1])>2048:
            raise ValueError("bounded audit rows/features; compress population first")
    def merge(sp):
        if not groups[sp]:raise ValueError("missing split")
        return tuple(torch.cat(x) for x in zip(*groups[sp]))
    tr=merge("train");ev=merge(evaluate)
    # Frozen training normalization, including nuisance features.
    def norm(i,x):
        z=tr[i];return (x-z.mean(0))/z.std(0,unbiased=False).clamp_min(1e-8)
    ct,ht,bt,yt,at=[norm(i,v) for i,v in enumerate(tr)]
    ce,he,be,ye,ae=[norm(i,v) for i,v in enumerate(ev)]
    wc,wh=fit(bt,ct,ridge),fit(bt,ht,ridge)
    rc,rl=ct-predict(wc,bt),ht-predict(wh,bt)
    ec,el=ce-predict(wc,be),he-predict(wh,be)
    for v in (rc,rl):
        s=torch.linalg.svdvals(v-v.mean(0))
        if rank>len(s) or not bool(s[rank-1]>s[0]*1e-9):raise ValueError("uninhabited residual rank")
    cc,lc=fit_charts(rc,rl,rank)
    zt,ztl=cc.encode(rc),lc.encode(rl);ze,zel=cc.encode(ec),lc.encode(el)
    # Causal matched and rotated residual controls with equal feature count.
    def rotate(z,sp):
        return torch.cat([p.roll(max(1,len(p)//2),0) for p in z.split([len(q[0]) for q in groups[sp]])])
    def mse(a,b):return float((a-b).square().mean())
    def score(target_t,target_e,base_t=bt,base_e=be):
        baseline=predict(fit(base_t,target_t,ridge),base_e)
        def augmented(z,v):
            return predict(fit(torch.cat((base_t,z),1),target_t,ridge),torch.cat((base_e,v),1))
        return dict(baseline_mse=mse(baseline,target_e),
            cns_mse=mse(augmented(zt,ze),target_e),
            shuffled_mse=mse(augmented(rotate(zt,"train"),rotate(ze,evaluate)),target_e))
    return dict(signal_kind=identity[3],revisions=list(identity),lag_decisions=lag,
        decision_ticks=clock,common_start=common_start,rank=rank,split=evaluate,train_rows=len(ct),eval_rows=len(ce),
        raw_cka=cka(ce,he),conditional_cka=cka(ec,el),chart_mse=mse(ze,zel),
        shuffled_chart_mse=mse(rotate(ze,evaluate),zel),learner=score(ht,he),
        consequence=score(yt,ye),
        consequence_given_action=score(yt,ye,torch.cat((bt,at),1),torch.cat((be,ae),1)),
        causal_effect_certified=False,biological_spikes_certified=False)
