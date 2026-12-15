"""Strict-past neural motor chart: one feature owner offline and online.
Fit on attributed expert words, not on learner hidden state. The readout
receives spike features only; local sensors enter the registered CNS ports.
No expert at inference. This is an engineered motor inverse, not anatomical
motor-neuron identification or established teacher competence.
"""
import argparse,json,math,time
from pathlib import Path
import torch
from scripts.x369_plato_local import pinned,digest,atomic_save
from scripts.x369_cns_temporal_alignment import spike_features,population_interval,fit,predict
from scripts.train_lila_dense_gpu_smoke import assert_gpu

def model_inputs(base,s):
    mp=pinned(base,s["model"]);m=json.loads(mp.read_bytes())
    if m["schema"]!="malecns.spike-model.v1" or not all(m.get(k) for k in ("port_revision","clock_revision")):
        raise ValueError("registered source")
    if "conductance_shadow" in m and "conductance_reference" in m:raise ValueError("one physical lane")
    mode="shadow" if "conductance_shadow" in m else "reference" if "conductance_reference" in m else "current"
    graph=pinned(mp.parent,m["graph"])
    pop=torch.load(pinned(base,s["population"]),map_location="cpu",weights_only=True)
    order=json.loads(pinned(base,s["neuron_order"]).read_bytes())
    receipt=json.loads(pinned(base,s["population_receipt"]).read_bytes())
    if (receipt["schema"]!="malecns.spike-population.receipt.v1" or receipt["graph_sha"]!=m["graph"]["sha256"]
            or receipt["order_sha"]!=s["neuron_order"]["sha256"] or receipt["population_sha"]!=s["population"]["sha256"]
            or pop.dtype!=torch.long or pop.shape!=(len(order),) or not len(order)
            or bool((pop< -1).any())):raise ValueError("actual population chart")
    g=int(pop.max())+1;taus=s["taus"]
    if (not taus or len(taus)>8 or len(set(taus))!=len(taus) or any(not math.isfinite(x) or x<=0 for x in taus)
            or g<1 or g*(1+len(taus))>2048 or torch.unique(pop[pop>=0]).numel()!=g):
        raise ValueError("bounded declared temporal chart")
    if m["sensor_dim"]!=len(s["sensor_names"]) or not s["physical_chart_sha"] or not 1<=s["substeps"]<=1000:
        raise ValueError("registered body chart")
    return m,graph,pop,order,mode

@torch.no_grad()
def episode_features(base,s,m,mode,pop,spec,e,device):
    r=e["records"];dt=m["lif"]["dt"]
    if (e.get("physical_chart_sha")!=s["physical_chart_sha"] or not 3<=len(r)<=256
            or r[0]["tick"]!=0 or any(v["step"]!=i or v["episode_id"]!=e["id"]
               or v["split"]!=e["split"] or v["phase"]!="post_observation_pre_action"
               or v["tick_seconds"]!=dt or type(v["tick"])is not int
               or v["next_tick"]!=v["tick"]+s["substeps"]
               or (i and (r[i-1]["terminal"] or r[i-1]["next_tick"]!=v["tick"]
                      or r[i-1]["next_observation"]!=v["observation"])) for i,v in enumerate(r))):
        raise ValueError("same causal physical word")
    q=torch.load(pinned(base,spec["neural"]),map_location="cpu",weights_only=True,mmap=True)
    if (q["schema"]!="x369.timed-cns-spikes.v1" or q["signal_kind"]!="simulated_spikes"
            or q["episode_id"]!=e["id"] or q["word_sha"]!=spec["word"]["sha256"]
            or q["cns_revision"]!=s["model"]["sha256"] or q["population_sha"]!=s["population"]["sha256"]
            or q["neuron_order_sha"]!=s["neuron_order"]["sha256"] or q.get("physical_model","current")!=mode
            or q["port_revision"]!=m["port_revision"] or q["clock_revision"]!=m["clock_revision"]
            or q["tick_seconds"]!=dt or q["start"]!=0):raise ValueError("same attributed neural word")
    x=spike_features(q["ticks"].to(device),q["neurons"].to(device),
        torch.tensor([v["tick"] for v in r],device=device),pop,start=0,tick_seconds=dt,taus=s["taus"])
    return x

@torch.no_grad()
def calibrate(base,s,device):
    m,graph,pop,order,mode=model_inputs(base,s);dt=m["lif"]["dt"]
    if s["schema"]!="x369.spike-motor.v1" or not 0<s["ridge"]<float("inf"):
        raise ValueError("calibration manifest")
    data={"train":[],"dev":[]};families={};layouts={};ids=set();total=0
    pop=pop.to(device)
    for spec in s["episodes"]:
        bank=json.loads(pinned(base,spec["word"]).read_bytes())
        e=[x for x in bank if x["id"]==spec["episode_id"]]
        if len(e)!=1:raise ValueError("unique word")
        e=e[0];r=e["records"];sp=e["split"]
        if (sp not in data or e["id"] in ids or not 3<=len(r)<=256
                or e.get("physical_chart_sha")!=s["physical_chart_sha"] or not e.get("layout")
                or families.setdefault(e["family"],sp)!=sp or layouts.setdefault(e["layout"],sp)!=sp):
            raise ValueError("split and actual body identity")
        ids.add(e["id"]);total+=len(r)
        if total>4096:raise ValueError("bounded motor bank")
        if any(v["step"]!=i or v["episode_id"]!=e["id"] or v["split"]!=sp
               or v["phase"]!="post_observation_pre_action" or v["tick_seconds"]!=dt
               or type(v["tick"])is not int or v["next_tick"]!=v["tick"]+s["substeps"]
               or (i and (r[i-1]["terminal"] or r[i-1]["next_tick"]!=v["tick"]
                      or r[i-1]["next_observation"]!=v["observation"]))
               or not v.get("expert_revision") for i,v in enumerate(r)) or r[0]["tick"]!=0:
            raise ValueError("causal expert physical word")
        x=episode_features(base,s,m,mode,pop,spec,e,device)
        y=x.new_tensor([v["command"] for v in r]);obs=x.new_tensor([v["observation"] for v in r])
        if y.shape!=(len(r),2) or obs.shape!=(len(r),m["sensor_dim"]) or not all(bool(torch.isfinite(v).all() and (v.abs()<=1).all()) for v in (y,obs)):
            raise ValueError("bounded local data")
        data[sp].append((x,y,obs))
    if not all(data.values()):raise ValueError("train and dev required")
    train,dev=[tuple(torch.cat(z) for z in zip(*data[k])) for k in ("train","dev")]
    x,y,o=train;a,b,c=dev
    mu=x.mean(0);scale=x.std(0,unbiased=False).clamp_min(1e-6);z=(x-mu)/scale
    w=fit(z,y,s["ridge"]);pred=predict(w,(a-mu)/scale).clamp(-1,1)
    # Nuisance baseline on observation, NOT part of spiking motor output.
    om=o.mean(0);os=o.std(0,unbiased=False).clamp_min(1e-6)
    baseline=predict(fit((o-om)/os,y,s["ridge"]),(c-om)/os).clamp(-1,1)
    null=y.mean(0).expand_as(b)
    # Shift within each separate episode: same marginals, broken event/action
    # pairing. Diagnostic control, not a significance test.
    shuffled={k:torch.cat([v[0].roll(max(1,len(v[0])//2),0) for v in data[k]]) for k in data}
    shuffled_pred=predict(fit((shuffled["train"]-mu)/scale,y,s["ridge"]),
        (shuffled["dev"]-mu)/scale).clamp(-1,1)
    metrics=dict(train_rows=len(x),dev_rows=len(a),dev_mse=float((pred-b).square().mean()),
        observation_mse=float((baseline-b).square().mean()),constant_mse=float((null-b).square().mean()),
        shifted_spike_mse=float((shuffled_pred-b).square().mean()),
        nonzero_feature_fraction=float((x!=0).double().mean()),feature_width=x.shape[1])
    if not all(math.isfinite(v) for v in metrics.values()):raise ValueError("finite calibration")
    return dict(schema="x369.spike-motor.checkpoint.v1",model_sha=s["model"]["sha256"],
        physical_model=mode,physical_chart_sha=s["physical_chart_sha"],population_sha=s["population"]["sha256"],
        taus=s["taus"],substeps=s["substeps"],tick_seconds=dt,mu=mu.cpu(),scale=scale.cpu(),w=w.cpu(),
        families=families,layouts=layouts,metrics=metrics,physical_competence_certified=False)

class OnlinePopulation:
    """Causal bounded state. Boundary-equal events are pending, not visible."""
    def __init__(self,pop,taus,dt,multiplicity=None):
        self.multiplicity=multiplicity
        if multiplicity is not None and (multiplicity.shape!=pop.shape or multiplicity.device!=pop.device or multiplicity.dtype!=torch.long or bool((multiplicity<1).any())):
            raise ValueError('positive source multiplicity')
        self.pop=pop;self.dt=dt;self.tau=torch.tensor(taus,device=pop.device,dtype=torch.float64)[:,None]
        self.trace=self.tau.new_zeros((len(taus),int(pop.max())+1))
        self.tick=0;self.pending=torch.empty(0,device=pop.device,dtype=torch.long)
        self.key=self.trace.new_zeros((1+len(taus))*self.trace.shape[1])
    def advance(self,end,ticks,neurons):
        if (end<=self.tick or ticks.shape!=neurons.shape or ticks.dtype!=torch.long or neurons.dtype!=torch.long
                or bool(((ticks<=self.tick)|(ticks>end)).any()) or bool((ticks[1:]<ticks[:-1]).any())
                or bool(((neurons<0)|(neurons>=len(self.pop))).any())):raise ValueError("bounded online event interval")
        mass=self.trace.new_ones(len(neurons)) if self.multiplicity is None else self.multiplicity[neurons].to(self.trace)
        return self.advance_population(end,ticks,self.pop[neurons],mass)

    def advance_population(self,end,ticks,groups,mass):
        if (end<=self.tick or ticks.shape!=groups.shape or ticks.shape!=mass.shape
                or ticks.dtype!=torch.long or groups.dtype!=torch.long
                or bool(((ticks<=self.tick)|(ticks>end)).any()) or bool((ticks[1:]<ticks[:-1]).any())
                or bool(((groups< -1)|(groups>=self.trace.shape[1])).any())
                or not bool(torch.isfinite(mass).all() and (mass>0).all())):
            raise ValueError("bounded population event interval")
        t=torch.cat((torch.full_like(self.pending,self.tick),ticks))
        g=torch.cat((self.pending,groups));m=torch.cat((self.pending_mass,mass.to(self.trace)))
        self.pending=g[t==end].clone();self.pending_mass=m[t==end].clone()
        mask=(t<end)&(g>=0);age=(end-t[mask]).double()*self.dt
        self.key=population_interval(self.trace,self.tau,g[mask],age,(end-self.tick)*self.dt,m[mask])
        self.tick=end
        return self.key

class SpikeRefinementRequired(RuntimeError):
    def __init__(self,tick,receipt,addresses):
        super().__init__('unpaid source refinement at tick '+str(tick))
        self.tick=tick;self.receipt=receipt;self.addresses=addresses

class SpikeMotor:
    def __init__(self,base,s,cp,device,*,equitable=None,defect_cut=None,guard_mv=0.,adaptive_cuts=(),history_bytes=64*1024*1024):
        from dashi.analysis.malecns_spike_source import registered_engine
        from dashi.analysis.malecns_conductance_shadow import ConductanceShadow,ConductanceReference
        m,graph,pop,order,mode=model_inputs(base,s)
        if cp["physical_model"]!=mode:raise ValueError("same physical model lane")
        self.quotient_sha=None;multiplicity=None;cut=None;self.cut_chart=None
        self.history=None;self.promotions=[];self.adaptive_cuts=list(adaptive_cuts)
        if self.adaptive_cuts and (defect_cut is None or len(self.adaptive_cuts)>7):raise ValueError("bounded nested cut ladder")
        self._base,self._spec,self._cp,self._device,self._guard=base,s,cp,device,guard_mv
        self._graph,self._model=graph,m
        if equitable is not None and defect_cut is not None:raise ValueError("one registered cut")
        ref=equitable if defect_cut is None else defect_cut
        if ref is None:
            q=torch.load(graph,map_location="cpu",weights_only=True,mmap=True)
            if q["ids"]!=order:raise ValueError("same anatomical node order")
            self.e,self.addr,self.feat,self.gain,_=registered_engine(m,q,device);del q
        else:
            from dashi.analysis.malecns_spike_equitable import open_quotient
            q=torch.load(pinned(base,ref),map_location="cpu",weights_only=True,mmap=True)
            if (q["schema"]!=("malecns.spike-equitable.v1" if defect_cut is None else "malecns.spike-defect-cut.v1") or q["model_sha"]!=s["model"]["sha256"]
                    or q["graph_sha"]!=m["graph"]["sha256"] or q["population_sha"]!=s["population"]["sha256"]
                    or q["neuron_order_sha"]!=s["neuron_order"]["sha256"]
                    or q["population_receipt_sha"]!=s["population_receipt"]["sha256"]
                    or q["source_nodes"]!=len(order) or q["real_arithmetic_only"] is not True):
                raise ValueError("same registered equitable source")
            colour=q["colour"];mult=q["multiplicity"];k=len(mult);p=q["population"]
            if (colour.dtype!=torch.long or colour.shape!=pop.shape or mult.dtype!=torch.long
                    or p.dtype!=torch.long or p.shape!=(k,) or k<1 or bool(((colour<0)|(colour>=k)).any())
                    or not torch.equal(torch.bincount(colour,minlength=k),mult)
                    or not torch.equal(p[colour],pop)):
                raise ValueError("source multiplicity and population transport")
            if defect_cut is None:self.e,self.addr,self.feat,self.gain=open_quotient(m,q,device)
            else:
                from dashi.analysis.malecns_spike_defect_cut import open_cut
                self.e,self.addr,self.feat,self.gain,cut=open_cut(m,q,device,guard_mv)
            pop=p;multiplicity=mult.to(device);self.quotient_sha=ref["sha256"]
            if defect_cut is not None:self.cut_chart={k:q[k] for k in ("colour","representatives")}
            del q
        self.shadow=cut
        self.defect_cut=cut is not None
        self.max_voltage_radius=0.;self.max_synaptic_radius=0.
        if mode=="shadow":self.shadow=ConductanceShadow(self.e,**m["conductance_shadow"])
        elif mode=="reference":self.shadow=ConductanceReference(self.e,**m["conductance_reference"],
            **{k:m["lif"][k] for k in ("dt","tau_m","tau_s")})
        self.state=(self.shadow or self.e).reset()
        self.enc=OnlinePopulation(pop.to(device),s["taus"],m["lif"]["dt"],multiplicity)
        self.drive=self.e.w.new_zeros(self.e.n);self.work=0
        self.mu,self.scale,self.w=[cp[k].to(device) for k in ("mu","scale","w")]
        if self.mu.shape!=self.enc.key.shape or self.scale.shape!=self.mu.shape or self.w.shape!=(len(self.mu)+1,2) or not bool((self.scale>0).all()) or not all(bool(torch.isfinite(x).all()) for x in (self.mu,self.scale,self.w)):
            raise ValueError("motor chart shape")
        self.substeps=s["substeps"]
        if self.adaptive_cuts:
            from dashi.analysis.malecns_spike_local_reopen import PaidHistory
            self.history=PaidHistory(self.e.n,history_bytes)
    @torch.no_grad()
    def promote_next(self,deadline):
        from dashi.analysis.malecns_spike_local_reopen import promote
        if not self.adaptive_cuts or self.history is None:raise ValueError("no registered reopening")
        ref=self.adaptive_cuts[0]
        candidate=SpikeMotor(self._base,self._spec,self._cp,self._device,defect_cut=ref,guard_mv=self._guard)
        if candidate.e.n<=self.e.n:raise ValueError("strictly finer cut required")
        graph=torch.load(self._graph,map_location="cpu",weights_only=True,mmap=True)
        weights=graph["counts"]*self._model["synapse_mv"]
        state,h,metrics=promote(self.e,self.state,self.history,self.cut_chart,candidate.cut_chart,
            graph["ptr"].numpy(),graph["dst"].numpy(),weights.numpy(),deadline=deadline)
        del graph,weights
        if time.monotonic()>=deadline:raise TimeoutError("local promotion budget")
        metrics.update(tick=state["tick"],old_sha=self.quotient_sha,new_sha=candidate.quotient_sha)
        # The readout trace and pending event masses are population-addressed.
        # Retain them, change only the future block-to-population chart.
        self.enc.pop=candidate.enc.pop;self.enc.multiplicity=candidate.enc.multiplicity
        self.e,self.addr,self.feat,self.gain=candidate.e,candidate.addr,candidate.feat,candidate.gain
        self.shadow,self.state,self.history=candidate.shadow,state,h
        self.cut_chart,self.quotient_sha=candidate.cut_chart,candidate.quotient_sha
        self.drive=self.e.w.new_zeros(self.e.n)
        self.adaptive_cuts.pop(0);self.promotions.append(metrics)

    @torch.no_grad()
    def command(self):
        return predict(self.w,((self.enc.key-self.mu)/self.scale)[None,:])[0].clamp(-1,1).cpu().tolist()
    @torch.no_grad()
    def advance(self,obs,end,deadline):
        if end-self.state["tick"]!=self.substeps:raise ValueError("same body decision clock")
        x=self.drive.new_tensor(obs);self.drive.zero_();self.drive.index_add_(0,self.addr,self.gain*x[self.feat])
        ts=[];gs=[];ms=[];n=0
        while self.state["tick"]<end:
            if time.monotonic()>=deadline:raise TimeoutError("unpaid spiking body interval")
            if self.shadow is None:j,work=self.e.step(self.state,self.drive)
            else:
                if self.defect_cut:nxt,j,receipt=self.shadow.step(self.state,self.drive,history=self.history)
                else:nxt,j,receipt=self.shadow.step(self.state,self.drive)
                if self.defect_cut:
                    self.max_voltage_radius=max(self.max_voltage_radius,receipt["max_voltage_radius"])
                    self.max_synaptic_radius=max(self.max_synaptic_radius,receipt["max_synaptic_radius"])
                if nxt is None:
                    self.work+=receipt["edge_actions"]
                    if not self.adaptive_cuts:raise SpikeRefinementRequired(self.state["tick"],receipt,j.cpu().tolist())
                    self.promote_next(deadline)
                    x=self.drive.new_tensor(obs);self.drive.index_add_(0,self.addr,self.gain*x[self.feat])
                    continue
                self.state=nxt;work=receipt["edge_actions"]
            self.work+=work
            n+=len(j)
            if n>2_000_000:raise ValueError("bounded online event interval")
            if len(j):
                ts.append(torch.full_like(j,self.state["tick"]));gs.append(self.enc.pop[j])
                ms.append(self.enc.trace.new_ones(len(j)) if self.enc.multiplicity is None else self.enc.multiplicity[j].to(self.enc.trace))
        empty=self.addr.new_empty(0)
        self.enc.advance_population(end,torch.cat(ts) if ts else empty,torch.cat(gs) if gs else empty,
            torch.cat(ms) if ms else self.enc.trace.new_empty(0))

def main():
    p=argparse.ArgumentParser()
    for k in ("manifest","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--manifest-sha",required=True);a=p.parse_args()
    if digest(a.manifest)!=a.manifest_sha:raise ValueError("manifest bytes")
    assert_gpu();s=json.loads(a.manifest.read_bytes())
    cp=calibrate(a.manifest.parent,s,"cuda:0");cp["manifest_sha"]=a.manifest_sha
    atomic_save(a.output,cp);print(json.dumps(cp["metrics"],allow_nan=False),flush=True)
if __name__=="__main__":main()
