"""Persistent isolated resident receiver and HIP proxy for original consumer_cut_step.

Use only inside a source-bound, bounded process-group supervisor. Transport is
an inherited private local multiprocessing Connection, never an external
listener. This module does not launch processes, admit a boot, or publish
checkpoints. Old immutable diagnostic workers never instantiate these owners.
"""
import hashlib
import math
import numpy as np
import torch
from models.x369_bank_snapshot import names_and_aliases,signature
from scripts.x369_source_acceptance import model_digest
from scripts.x369_spv_learning import matches

def require(ok,msg):
    if not ok:raise ValueError(msg)

def sha(raw):return hashlib.sha256(raw).hexdigest()

def source_tuple(source):
    return float(source[0]),float(source[1]),int(source[2])

def source_routes(routes):
    return [(np.asarray(a).copy(),np.asarray(b).copy()) for a,b in routes]

def tensor_bytes(t):
    require(t.dtype==torch.float32,"actual FP32 mutable owner")
    a=t.detach().contiguous().cpu().numpy()
    require(np.isfinite(a).all(),"finite actual owner")
    return a.tobytes()

def named(model,device):
    names,topology=names_and_aliases(model,device)
    items=list(model.named_parameters(remove_duplicate=False))+list(model.named_buffers(remove_duplicate=False))
    owners={names[id(t)]:t for _,t in items}
    mutable={}
    for n,t in owners.items():
        if isinstance(t,torch.nn.Parameter) and t.requires_grad:
            group=topology[n]["alias"]
            if all(row["object_alias"]==n for row in topology.values() if row["alias"]==group):
                mutable[n]=t
    return owners,mutable,topology

def token_carrier(problem):
    x,y,a,b,c=problem
    require(a is None and b is None and c is None,"original ordinary AR carrier")
    return (x.detach().cpu().numpy().copy(),y.detach().cpu().numpy().copy())

def token_key(tokens):
    return tuple((tuple(a.shape),str(a.dtype),sha(a.tobytes())) for a in tokens)

def problem_from(tokens):
    require(len(tokens)==2 and all(isinstance(a,np.ndarray) and a.dtype==np.int64 and a.ndim==2 for a in tokens),"exact token carrier")
    return torch.from_numpy(tokens[0].copy()),torch.from_numpy(tokens[1].copy()),None,None,None

def baseline_refusal_evidence(source,routes,native,committed,actual):
    """Explain the existing failed conjunction; never authorize another evaluation."""
    row=dict(native_result_present=native is not None,
        bank_hashes_exact=actual==committed,
        bank_differences=[dict(bank=k,expected=committed.get(k),actual=actual.get(k))
            for k in sorted(set(committed)|set(actual)) if committed.get(k)!=actual.get(k)])
    if native is None:return row
    obj,ce,n=source
    def scalar(x,y):
        x,y=float(x),float(y)
        return dict(source=x if math.isfinite(x) else None,native=y if math.isfinite(y) else None,
            exact_guard=math.isclose(x,y,rel_tol=2e-3,abs_tol=5e-4),
            absolute_difference=abs(x-y) if math.isfinite(x-y) else None)
    row.update(objective=scalar(obj,native["objective"]),ce=scalar(ce,native["ce"]),
        targets=dict(source=int(n),native=int(native["targets"]),exact=n==native["targets"]),
        source_layers=len(routes),native_layers=len(native["routes"]),layers=[])
    for j,((a,b),(x,y)) in enumerate(zip(routes,native["routes"])):
        a,b,x,y=map(np.asarray,(a,b,x,y))
        d=dict(layer=j,source_id_shape=list(a.shape),source_sign_shape=list(b.shape),
            native_id_shape=list(x.shape),native_sign_shape=list(y.shape),
            ids_exact=bool(np.array_equal(a,x)),signs_exact=bool(np.array_equal(b,y)))
        if a.shape==b.shape==x.shape==y.shape and a.ndim>=1 and a.size:
            ids=np.any(a!=x,axis=-1);signs=np.any(b!=y,axis=-1)
            d.update(id_mismatch_sites=int(ids.sum()),sign_mismatch_sites=int(signs.sum()))
            sa=np.argsort(a,axis=-1,kind="stable");sx=np.argsort(x,axis=-1,kind="stable")
            aligned_ids=np.take_along_axis(a,sa,-1)==np.take_along_axis(x,sx,-1)
            aligned_signs=np.take_along_axis(b,sa,-1)==np.take_along_axis(y,sx,-1)
            d["sorted_ids_equal_sites"]=int(np.all(aligned_ids,axis=-1).sum())
            d["sorted_signed_equal_sites"]=int(np.all(aligned_ids & aligned_signs,axis=-1).sum())
            d["site_count"]=int(ids.size)
            bad=np.argwhere(ids|signs)
            if len(bad):
                site=tuple(int(v) for v in bad[0])
                d["first_mismatch"]=dict(site=list(site),source_ids=a[site].tolist(),
                    native_ids=x[site].tolist(),source_signs=b[site].tolist(),native_signs=y[site].tolist())
                gaps=native.get("route_gaps",[])
                if j<len(gaps) and np.asarray(gaps[j]).shape==ids.shape:
                    gap=float(gaps[j][site])
                    d["first_mismatch"]["native_gap"]=gap if math.isfinite(gap) else None
        row["layers"].append(d)
    return row

def baseline_witness(owner, tokens, native, summary):
    """Existing host data only; no device query, retry or training checkpoint."""
    import dataclasses
    from models.x369_spv_model import mirror_array
    b=owner.b
    require(not torch.cuda.is_initialized()
            and all(t.device.type=="cpu" for t in b.model.state_dict().values()),
            "CPU-only structural mirror witness")
    literal={}
    cached={}
    for name in b.banks:
        if name in b.bank_layouts:
            arr=np.concatenate([mirror_array(t.T if tr else t) for t,tr in b.bank_layouts[name]])
            literal[name]=sha(arr.tobytes())
        if name in getattr(b,"bank_bytes",{}):
            cached[name]=sha(b.bank_bytes[name].tobytes())
    # Hash comparison is a host-side consistency test, not a readback
    # of physical GPU memory or proof of physical retirement.
    def route_arrays(routes):
        return [(torch.from_numpy(np.asarray(a,dtype=np.int64).copy()),
                 torch.from_numpy(np.asarray(z,dtype=np.float32).copy())) for a,z in routes]
    return dict(schema="x369.failed-baseline-host-witness.v1",step=owner.step,session=owner.session,
        model_sha256=model_digest(b.model),cpu_mirror_state=b.model.state_dict(),
        model_config=dataclasses.asdict(b.model.cfg) if hasattr(b.model,"cfg") else None,
        source=list(owner.source_before),source_routes=route_arrays(owner.routes_before),
        tokens=[torch.from_numpy(np.asarray(v).copy()) for v in tokens],
        native=None if native is None else dict(objective=float(native["objective"]),ce=float(native["ce"]),
            targets=int(native["targets"]),routes=route_arrays(native["routes"]),
            route_gaps=[torch.from_numpy(np.asarray(v).copy()) for v in native.get("route_gaps",[])]),
        committed_bank_hashes=owner.committed.copy(),reported_bank_hashes=dict(b.weight_hashes),
        literal_cpu_bank_hashes=literal,cached_host_bank_hashes=cached,summary=summary,
        training_checkpoint=False,release_admitted=False,physical_retirement_certified=False)

class NativeOwner:
    """One CPU structural mirror, one already sealed Vulkan ResidentAR.
    Only actual source proposals or native shader candidates modify banks.
    Failure poisons the conversation; no retry/compensating GPU operation.
    """
    def __init__(self,backend,session,first_step,*,preflight=False,evidence_sink=None):
        require(isinstance(session,str) and len(session)==64 and all(c in "0123456789abcdef" for c in session)
                and type(first_step) is int and first_step>=1,"source-bound owner identity")
        require(backend.isolated_forward and not backend.setup_only
                and backend.kind=="resident_ar_consumer_cut_v2"
                and not torch.cuda.is_initialized() and not getattr(backend,"_isolated_revision_owner",False)
                and getattr(backend,"_peer_hip_reserved",0)>0,
                "fresh isolated consumer-cut owner")
        require(type(preflight) is bool,"explicit preflight authority")
        self.preflight=preflight;self.shutdown=False
        self.evidence_sink=evidence_sink
        self.b=backend;self.session=session;self.first_step=first_step;self.seq=0
        self.step=first_step-1;self.active=False;self.poisoned=False;self.hello=False
        self.owners,self.mutable,self.topology=named(backend.model,"cpu")
        seal=backend.initial_banks.receipt
        require(model_digest(backend.model)==seal["model_sha256"],"initial structural mirror identity")
        self.seal=seal;self.committed=dict(seal["bank_hashes"])
        backend._isolated_revision_owner=True

    def parameter(self,name):
        require(self.active and self.baseline is not None and name in self.mutable,"active actual parameter owner")
        require(self.parameter_name in (None,name) or
                (self.preflight and model_digest(self.b.model)==self.seal["model_sha256"]),
                "one original parameter per transaction or restored disposable preflight")
        p=self.mutable[name]
        banks=[n for n,(ts,_) in self.b.banks.items() if any(t is p for t in ts)]
        require(banks and all(n in self.b.bank_layouts and any(t is p for t,_ in self.b.bank_layouts[n]) for n in banks),
                "complete literal affected bank owner")
        self.parameter_name=name;self.candidate=None
        return p

    def check_native(self):
        require(not torch.cuda.is_initialized() and not self.b.s.poisoned and not self.b.s.closed,"isolated native owner alive")
        self.b.check_budget()

    def retired(self):
        self.check_native()
        require(self.b.s.submission_state=="retired","actual native fence retirement")

    @torch.no_grad()
    def dispatch(self,op,a):
        b=self.b
        if op=="hello":
            require(not self.hello and not self.active and a["seal"]==self.seal and a["topology"]==self.topology,"exact initial source seal and aliases")
            self.hello=True
            return {"first_step":self.first_step,"bank_hashes":self.committed.copy()}
        require(self.hello,"source owner hello required")
        if op=="receipt":return b.receipt()
        if op=="state":
            require(self.preflight,"disposable preflight metadata only")
            return dict(kind=b.kind,observations=b.observations,weight_hashes=dict(b.weight_hashes),
                revision_uploads=b.revision_uploads,revision_bytes=b.revision_bytes,
                bank_phase=dict(b.bank_phase),last_route_fault=b.last_route_fault)
        if op=="shutdown":
            require(not self.active and self.hello,"settled owner shutdown")
            self.retired()
            self.shutdown=True
            return dict(step=self.step,bank_hashes=self.committed.copy())
        if op=="begin":
            require(not self.active and a["step"]==self.step+1,"monotone absolute learning step")
            self.active=True;self.step=a["step"];self.baseline=None;self.candidate=None
            self.parameter_name=None;self.source_before=a["source"];self.routes_before=a["routes"];self.tokens=None
            return True
        require(self.active,"explicit open learning transaction")
        if op=="run":
            pr=problem_from(a["tokens"]);key=token_key(a["tokens"])
            require(self.tokens is None or self.tokens==key,"immutable learning step token carrier")
            self.tokens=key
            route=None if a["route"] is None else self.mutable[a["route"]]
            require(route is None or (route is b.model.blocks[-1].moe.c3_residual_weight
                    and (a["route"]==self.parameter_name or self.preflight)),"actual retained route owner")
            q=b.run(pr,full=a["full"],force=a["force"],route_parameter=route)
            self.retired()
            if self.baseline is None:
                exact=q is not None and matches(self.source_before,self.routes_before,q) and b.weight_hashes==self.committed
                if not exact:
                    # Already-returned CPU arrays and metadata only; no new
                    # GPU work, retry, model mutation, or relaxed predicate.
                    from scripts.x369_stage_trace import mark
                    try:
                        summary=baseline_refusal_evidence(self.source_before,self.routes_before,q,
                            self.committed,b.weight_hashes)
                        mark("isolated.baseline_refusal","observed",absolute_step=self.step,**summary)
                        if self.evidence_sink is not None and not self.preflight:
                            self.evidence_sink(baseline_witness(self,a["tokens"],q,summary))
                    except Exception as exc:
                        try:mark("isolated.baseline_evidence_error","observed",absolute_step=self.step,error_type=type(exc).__name__)
                        except Exception:pass
                require(exact,"exact registered baseline and committed banks")
                self.baseline=q
            else:self.candidate=q
            return q
        if op=="head_credit":
            require(self.preflight and self.baseline is not None and self.tokens==token_key(a["tokens"]),
                "disposable baseline native head credit")
            g,q=b.head_credit(problem_from(a["tokens"]));self.retired()
            return dict(credit=g.numpy().copy(),receipt=q)
        if op=="repack":
            require(self.preflight and self.baseline is not None and self.parameter_name is not None
                    and a["bank"] in b.bank_layouts
                    and any(t is self.mutable[self.parameter_name] for t,_ in b.bank_layouts[a["bank"]]),
                "independent full literal affected bank repack")
            b.signatures.pop(a["bank"]);b.weight_hashes.pop(a["bank"])
            return True
        if op=="finish_preflight":
            require(self.preflight and self.baseline is not None and self.tokens==token_key(a["tokens"])
                    and model_digest(b.model)==self.seal["model_sha256"],"restored actual preflight source")
            out=b.run(problem_from(a["tokens"]),full=True,force=True);self.retired()
            base=self.baseline["readout"];now=out["readout"]
            require(set(base)==set(now) and all(base[n].tobytes()==now[n].tobytes() for n in base)
                    and b.weight_hashes==self.committed and matches(self.source_before,self.routes_before,out),
                    "complete native forced replay and bank restoration")
            self.active=False;self.baseline=None;self.candidate=None
            return dict(restored_bitwise=True,bank_hashes=self.committed.copy())
        if op=="replace":
            p=self.parameter(a["name"]);raw=a["raw"]
            require(type(raw) is bytes and len(raw)==p.numel()*4 and sha(raw)==a["sha256"],"exact source proposal bytes")
            v=np.frombuffer(raw,dtype=np.float32)
            require(np.isfinite(v).all(),"finite actual proposal")
            p.copy_(torch.from_numpy(v.copy().reshape(tuple(p.shape))))
            require(tensor_bytes(p)==raw,"exact structural mirror")
            return a["sha256"]
        if op=="patch":
            p=self.parameter(a["name"]);index=a["index"];word=a["word"]
            require(p.is_contiguous() and type(index) is int and 0<=index<p.numel()
                    and type(word) is int and 0<=word<2**32,"literal coordinate ABI")
            raw=bytearray(tensor_bytes(p));raw[index*4:index*4+4]=word.to_bytes(4,"little")
            require(sha(raw)==a["sha256"],"single word change reconstructs entire actual source parameter")
            v=np.frombuffer(raw,dtype=np.float32)
            require(np.isfinite(v[index]),"finite actual coordinate")
            p.view(-1)[index].copy_(torch.from_numpy(v[index:index+1].copy())[0])
            result=b.patch_coordinate(p,index)
            if result:self.retired()
            return bool(result)
        if op=="head":
            p=self.parameter(a["name"])
            require(p is b.model.head.weight and self.tokens==token_key(a["tokens"]),"native head owner and immutable input")
            q=b.head_propose(problem_from(a["tokens"]),a["lr"])
            self.retired();raw=tensor_bytes(p)
            return dict(receipt=q,raw=raw,sha256=sha(raw))
        if op=="finish":
            require(not self.preflight and type(a["accepted"]) is bool and self.baseline is not None,"actual baseline and decision")
            if a["accepted"]:
                require(self.candidate is not None and self.parameter_name is not None
                        and self.candidate["objective"]<self.baseline["objective"]
                        and a["source"][0]<self.source_before[0]
                        and matches(a["source"],a["routes"],self.candidate),
                        "unchanged registered native/source improving decision")
                self.retired()
                from models.x369_spv_model import fingerprint
                require(all(b.signatures.get(n)==tuple(fingerprint(t) for t in ts)
                            for n,(ts,_) in b.banks.items()),"candidate actual bank ownership")
                self.committed=dict(b.weight_hashes)
            else:
                # Source has already restored its exact original bytes.
                # Consume the restoration now, not after the next proposal.
                b.bind();self.retired()
                require(b.weight_hashes==self.committed,"restored original bank byte hashes")
                b.valid=False;b.pending_cut=None;b.input_key=None
            self.active=False;self.baseline=None;self.candidate=None
            return dict(step=self.step,accepted=a["accepted"],bank_hashes=self.committed.copy())
        raise ValueError("unknown isolated learning operation")

    def exchange(self,q):
        require(not self.poisoned and not self.shutdown,"isolated transaction poisoned or closed")
        try:
            require(q["session"]==self.session and type(q["seq"]) is int and q["seq"]==self.seq+1
                    and type(q["hip_reserved"]) is int and q["hip_reserved"]>0,"exact owner sequence and peer reservation")
            self.seq=q["seq"];self.b._peer_hip_reserved=q["hip_reserved"]
            self.check_native()
            v=self.dispatch(q["op"],q["args"])
            self.check_native()
            return dict(session=self.session,seq=self.seq,ok=True,value=v)
        except BaseException:
            self.poisoned=True
            raise

    def serve(self,connection):
        # Private inherited channel only; enclosing supervisor owns deadline
        # and whole-process-group retirement. Never reopen or retry on error.
        while True:
            try:q=connection.recv()
            except EOFError:
                raise ValueError("isolated channel lost before explicit shutdown")
            try:r=self.exchange(q)
            except BaseException as exc:
                connection.send(dict(session=self.session,seq=self.seq,ok=False,error=repr(exc)))
                raise
            connection.send(r)
            if self.shutdown:return

class RemoteResident:
    """HIP-authoritative adapter for the EXISTING consumer_cut_step API."""
    isolated_revision_protocol=True

    def __init__(self,model,connection,session,seal,first_step,*,response_timeout=90,preflight=False,source_snapshot=None):
        if source_snapshot is None:
            source_sha=model_digest(model)
        else:
            from models.x369_bank_snapshot import InitialBanks
            require(type(source_snapshot) is InitialBanks,"actual initial snapshot authority")
            source_sha=source_snapshot.verify_live_join(model,seal)
        require(model.head.weight.device.type=="cuda" and source_sha==seal["model_sha256"],
                "exact actual HIP model authority")
        require(0<response_timeout<=90,"bounded owner response")
        require(type(preflight) is bool,"explicit disposable preflight")
        self.literal_transport_preflight=preflight
        self.kind="resident_ar_consumer_cut_v2"
        self.model=model;self.connection=connection;self.session=session;self.timeout=response_timeout
        self.seq=0;self.poisoned=False;self.step=first_step-1;self.active=False
        self.owners,self.mutable,self.topology=named(model,"cuda")
        self.known=self.signatures();self.names={id(t):n for n,t in self.mutable.items()}
        self.bank_hashes=dict(seal["bank_hashes"])
        require(self.call("hello",seal=seal,topology=self.topology)==dict(first_step=first_step,bank_hashes=self.bank_hashes),"joined owner initial seal")

    def signatures(self):return {n:signature(t) for n,t in self.owners.items()}

    def check_topology(self):
        owners,mutable,topology=named(self.model,"cuda")
        require(topology==self.topology and set(owners)==set(self.owners) and set(mutable)==set(self.mutable)
                and all(owners[n] is t for n,t in self.owners.items()),"unchanged actual source alias topology")

    def changed(self):
        now=self.signatures();changed=[n for n in now if now[n]!=self.known[n]]
        require(all(n in self.mutable for n in changed) and len(changed)<=1,"only one actual mutable source owner")
        return now,changed

    def call(self,op,**args):
        require(not self.poisoned,"isolated source proxy poisoned")
        self.seq+=1
        try:
            self.connection.send(dict(session=self.session,seq=self.seq,op=op,args=args,
                hip_reserved=int(torch.cuda.memory_reserved(self.model.head.weight.device))))
            require(self.connection.poll(self.timeout),"isolated owner response timeout")
            r=self.connection.recv()
            require(r.get("session")==self.session and r.get("seq")==self.seq and r.get("ok") is True,
                    "isolated owner refusal: "+str(r.get("error","identity")))
            return r["value"]
        except BaseException:
            self.poisoned=True
            raise

    def sync(self):
        now,changed=self.changed()
        for n in changed:
            raw=tensor_bytes(self.mutable[n]);digest=sha(raw)
            require(self.call("replace",name=n,raw=raw,sha256=digest)==digest,"exact candidate mirror acknowledgement")
        self.known=now

    def receipt(self):return self.call("receipt")

    @property
    def observations(self):return self.call("state")["observations"]
    @property
    def weight_hashes(self):return self.call("state")["weight_hashes"]
    @property
    def revision_bytes(self):return self.call("state")["revision_bytes"]
    @property
    def revision_uploads(self):return self.call("state")["revision_uploads"]
    @property
    def bank_phase(self):return self.call("state")["bank_phase"]
    @property
    def last_route_fault(self):return self.call("state")["last_route_fault"]

    def head_credit(self,problem):
        q=self.call("head_credit",tokens=token_carrier(problem))
        g=torch.from_numpy(q["credit"].copy()).to(problem[0].device)
        torch.cuda.synchronize(g.device)
        return g,q["receipt"]

    def repack_for_verification(self,bank):
        require(self.call("repack",bank=bank) is True,"independent full repack")

    def finish_preflight(self,problem):
        require(self.literal_transport_preflight and self.active,"active disposable preflight")
        self.check_topology();self.sync()
        q=self.call("finish_preflight",tokens=token_carrier(problem))
        require(q==dict(restored_bitwise=True,bank_hashes=self.bank_hashes),"exact preflight rollback")
        self.active=False
        return q

    def shutdown(self):
        require(not self.active and not self.changed()[1],"settled actual source before native close")
        q=self.call("shutdown")
        require(q["step"]==self.step and q["bank_hashes"]==self.bank_hashes,"final native transaction identity")
        self.connection.close()
        return q

    def begin_step(self,t,source,routes):
        self.check_topology()
        require(not self.active and t==self.step+1 and not self.changed()[1],"exact next source transaction")
        require(self.call("begin",step=t,source=source_tuple(source),routes=source_routes(routes)) is True,"native transaction begin")
        self.active=True;self.step=t

    def run(self,problem,*,full=False,force=False,route_parameter=None):
        self.sync()
        return self.call("run",tokens=token_carrier(problem),full=full,force=force,
            route=None if route_parameter is None else self.names[id(route_parameter)])

    def patch_coordinate(self,p,index):
        now,changed=self.changed();name=self.names[id(p)]
        require(changed==[name],"actual one-word source owner")
        raw=tensor_bytes(p);word=int.from_bytes(raw[index*4:index*4+4],"little")
        q=self.call("patch",name=name,index=index,word=word,sha256=sha(raw))
        self.known=now
        return q

    @torch.no_grad()
    def head_propose(self,problem,lr):
        require(not self.changed()[1] and math.isfinite(lr) and lr>0,"exact native head baseline")
        p=self.model.head.weight;name=self.names[id(p)]
        q=self.call("head",name=name,tokens=token_carrier(problem),lr=lr)
        raw=q["raw"]
        require(type(raw) is bytes and len(raw)==p.numel()*4 and sha(raw)==q["sha256"],"actual shader candidate bytes")
        p.copy_(torch.from_numpy(np.frombuffer(raw,dtype=np.float32).copy().reshape(tuple(p.shape))).to(p.device))
        require(tensor_bytes(p)==raw and self.changed()[1]==[name],"exact native candidate HIP mirror")
        self.known=self.signatures()
        return q["receipt"]

    def finish_step(self,accepted,source,routes):
        self.check_topology()
        require(self.active and type(accepted) is bool,"active source decision")
        if accepted:require(not self.changed()[1],"accepted source must equal last native candidate")
        else:self.sync()
        q=self.call("finish",accepted=accepted,source=source_tuple(source) if accepted else None,
            routes=source_routes(routes) if accepted else None)
        require(q["step"]==self.step and q["accepted"] is accepted
                and (accepted or q["bank_hashes"]==self.bank_hashes),"native transaction completion")
        self.bank_hashes=q["bank_hashes"];self.active=False
