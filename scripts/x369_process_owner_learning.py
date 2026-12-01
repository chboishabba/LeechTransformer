"""Source-owned commit of a stateless independent owner proposal.
Original Leech-LILA Kornienko; reuse geometric signed directions,
FAS1 authenticated source snapshots and existing immutable P0 chain.
Owner process computes only its selected parameter proposals; it never
mutates an authoritative model or claims a committed revision.
"""
import math
import multiprocessing as mp
import secrets
from types import MethodType
import torch
from scripts.federated_authenticated_session import seal,SessionReceiver,MAX_PAYLOAD_BYTES
from scripts.native_federated_selected_worker import encode_float,decode_float,encode_message,decode_message
from scripts.x369_process_geometric_federation import sha,source_revision,recv,LIMIT
from scripts.x369_geometric_learning import prefix_state,suffix,forward,direction

def proposal_worker(pipe,key,session,expected,device):
    """One immutable parent revision, one owned tensor, two signed proposals."""
    try:
        rx=SessionReceiver(key,b"proposal-"+session,b"parent")
        packet=pipe.recv_bytes(LIMIT)
        meta,raw=decode_message(rx.verify(packet))
        if meta!=expected or sha(raw)!=expected["parent_tensor_sha256"]:
            raise ValueError("stale or unauthorised parameter proposal")
        shape=meta["shape"];n=math.prod(shape)
        if len(shape) not in (1,2) or n<1 or 8*n>MAX_PAYLOAD_BYTES-8192:
            raise ValueError("bounded owner tensor")
        if not math.isfinite(meta["sigma"]) or meta["sigma"]<=0:
            raise ValueError("invalid proposal radius")
        p=decode_float(raw,n,device).reshape(shape)
        with torch.no_grad():
            u=direction(p,meta["coordinate"])
            a,b=(p+s*meta["sigma"]*u for s in (-1,1))
        if not all(bool(torch.isfinite(v).all()) for v in (a,b)):
            raise ValueError("nonfinite owner proposal")
        body=encode_float(a)+encode_float(b)
        m=dict(meta,kind="owner-proposal-response",request_sha256=sha(packet))
        pipe.send_bytes(seal(key,b"candidate-"+session,0,b"parent",encode_message(m,body)))
        # Session ends: no worker model/optimizer/history commit.
    finally:pipe.close()

@torch.no_grad()
def request_candidates(p,meta,device,timeout=10.):
    if p.dtype!=torch.float32 or p.ndim not in (1,2) or 8*p.numel()>MAX_PAYLOAD_BYTES-8192:
        raise ValueError("bounded FP32 owned parameter required")
    raw=encode_float(p);m=dict(meta,kind="owner-proposal-request",
        shape=list(p.shape),parent_tensor_sha256=sha(raw))
    key=secrets.token_bytes(32);session=secrets.token_hex(12).encode()
    ctx=mp.get_context("spawn");parent,child=ctx.Pipe()
    proc=ctx.Process(target=proposal_worker,args=(child,key,session,m,device),daemon=True)
    try:proc.start()
    except BaseException:
        parent.close();child.close();raise
    child.close()
    try:
        packet=seal(key,b"proposal-"+session,0,b"parent",encode_message(m,raw))
        parent.send_bytes(packet)
        response=recv(parent,timeout)
        meta2,body=decode_message(SessionReceiver(key,b"candidate-"+session,b"parent").verify(response))
        if meta2!=dict(m,kind="owner-proposal-response",request_sha256=sha(packet)) or len(body)!=8*p.numel():
            raise ValueError("candidate origin/length mismatch")
        a,b=(decode_float(body[i*4*p.numel():(i+1)*4*p.numel()],p.numel(),p.device).reshape(p.shape)
             for i in range(2))
        # Source verifies the declared geometry and the exact parent.
        u=direction(p,m["coordinate"])
        for s,q in ((-1,a),(1,b)):
            v=p+s*m["sigma"]*u
            if not torch.equal(q.contiguous().view(torch.uint8),v.contiguous().view(torch.uint8)):
                raise ValueError("candidate differs from declared signed geometry")
        return (a,b),dict(worker_pid=proc.pid,request_sha256=sha(packet),
            response_sha256=sha(response),parent_tensor_sha256=m["parent_tensor_sha256"],
            candidate_tensor_sha256=[sha(encode_float(a)),sha(encode_float(b))])
    finally:
        parent.close();proc.join(1)
        if proc.is_alive():proc.terminate();proc.join(2)

@torch.no_grad()
def process_owned_step(model,problem,owners,layer,step,sigma,timeout=10.):
    """The actual source chooses an active owner/tensor and retains all
    histories. Independent worker proposes, source alone runs the full
    affected suffix and admits the exact winning candidate. Durable
    admission belongs to the existing outer checkpoint/receipt chain.
    """
    if (model.training or type(step) is not int or step<1 or
        not 0<=layer<len(model.blocks) or not math.isfinite(sigma) or sigma<=0):
        raise ValueError("owner proposal boundary")
    core=model.blocks[layer].moe
    flat=[e for g in owners for e in g]
    if len(owners)<2 or any(not g for g in owners) or sorted(flat)!=list(range(core.num_experts)):
        raise ValueError("unique complete owner partition")
    if "select_source_experts" in core.__dict__ or getattr(core,"route_probe_action",None) is not None:
        raise ValueError("unmodified source route required")
    mapping={e:i for i,g in enumerate(owners) for e in g}
    parent=source_revision(model);boundary=prefix_state(model,problem,layer);source=forward(model,problem)
    if not bool(torch.isfinite(source[0])):raise ValueError("nonfinite source objective")
    active=set();original=core.select_source_experts
    def observe(_self,x,h):
        ids,w=original(x,h);active.update(ids.flatten().tolist());return ids,w
    core.select_source_experts=MethodType(observe,core)
    try:base=suffix(model,problem,layer,boundary)
    finally:delattr(core,"select_source_experts")
    if source[2]!=base[2] or not all(torch.equal(a,b) for a,b in zip(source[:2],base[:2])):
        raise ValueError("source retained boundary mismatch")
    active=sorted(active)
    if not active:raise ValueError("no actual active owner")
    e=active[(step-1)%len(active)]
    params=[(name,p) for name,p in core.named_parameters() if p.requires_grad and p.ndim in (1,2)
        and (name.startswith(f"experts.{e}.") or name.startswith(f"transitions.{e}."))]
    if not params:raise ValueError("no eligible owned parameter")
    name,p=params[(step-1)//len(active)%len(params)]
    coordinate=(step-1)//(len(active)*len(params))
    meta=dict(model=parent,layer=layer,expert=e,owner=mapping[e],step=step,
        parameter=name,coordinate=coordinate,sigma=sigma)
    old=p.clone()
    proposals,wire=request_candidates(p,meta,str(p.device),timeout)
    if source_revision(model)!=parent:raise ValueError("source revision changed during proposal")
    best=None;chosen=None;accepted=False;replay=False;trials=[]
    try:
        for i,candidate in enumerate(proposals):
            if torch.equal(candidate,old):continue
            p.copy_(candidate);q=suffix(model,problem,layer,boundary);v=float(q[0])
            trials.append(dict(sign=(-1,1)[i],objective=v if math.isfinite(v) else None))
            if math.isfinite(v) and v<float(base[0]) and (best is None or v<float(best[0])):
                best=q;chosen=i
        if chosen is not None:
            p.copy_(proposals[chosen]);actual=forward(model,problem);replay=True
            accepted=(actual[2]==best[2] and all(torch.equal(a,b) for a,b in zip(actual[:2],best[:2]))
                and float(actual[0])<float(source[0]))
    finally:
        if not accepted:p.copy_(old)
    q=actual if accepted else source
    revision=source_revision(model)
    if not accepted and revision!=parent:raise ValueError("owner rollback changed source")
    return dict(train_ce_before=float(source[1]),train_ce_after=float(q[1]),target_tokens=source[2],
        objective_before=float(source[0]),objective_after=float(q[0]),layer=layer,parameter=name,
        expert=e,owner=mapping[e],active_experts=active,coordinate=coordinate,accepted_sign=(-1,1)[chosen] if accepted else 0,
        worker_proposal_accepted=accepted,source_replay_admitted=accepted,full_source_replay=replay,
        proposal_trials=trials,parent_source_revision=parent,candidate_source_revision=revision,
        selected_candidate_sha256=wire["candidate_tensor_sha256"][chosen] if accepted else None,
        wire=wire,backward_calls=0,full_gradient_claimed=False,worker_commit=False,
        durable_rpc_commit=False,outer_checkpoint_receipt_required=True)


def durable_publish(path,write):
    """Linux same-directory no-overwrite publication under existing run lock.
    Fsync file before link, fsync directory before returning. A crash
    between checkpoint and receipt deliberately leaves an unadmitted orphan.
    """
    import os,tempfile
    fd,tmp=tempfile.mkstemp(prefix="."+path.name+".",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f:
            write(f);f.flush();os.fsync(f.fileno())
        os.link(tmp,path)
        dirfd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(dirfd)
        finally:os.close(dirfd)
    finally:
        os.unlink(tmp)

def durable_checkpoint(path,payload):
    durable_publish(path,lambda f:torch.save(payload,f))

def durable_receipt(path,payload):
    from scripts.x369_process_geometric_federation import canonical
    durable_publish(path,lambda f:f.write(canonical(payload)+b"\n"))
