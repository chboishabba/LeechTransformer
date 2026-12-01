"""Frozen multi-layer process federation; original Leech-LILA Kornienko.
Reuse PR4 JQ1 exact selected bytes, FAS1 authenticated sequencing,
FXW1 framing and original unweighted executor. Source retains all E
histories and weights. Separate OS processes, trusted local spawn,
not durable distributed training or WAN throughput.
"""
import hashlib
import dataclasses
import json
import multiprocessing as mp
import secrets
import time
import torch
from scripts.federated_authenticated_session import seal,SessionReceiver,MAX_PAYLOAD_BYTES
from scripts.federated_joint_state_quotient import JointState,pack_joint_selected,unpack_joint_selected
from scripts.native_federated_selected_worker import (encode_float,decode_float,
    encode_message,decode_message,history_revision)
from scripts.x369_source_acceptance import model_digest
from scripts.x369_local_geometric_federation import Partition,attach

LIMIT=MAX_PAYLOAD_BYTES+1024

def sha(raw):return hashlib.sha256(raw).hexdigest()

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def owner_contract(core):
    # The original history cap, selection and temperature are not all
    # stored in state_dict; tensor identity alone is not source identity.
    return {k:getattr(core,k) for k in ("d_model","num_experts","top_k",
        "route_geometry","transition_rank","router_selection","temperature",
        "history_cap","hyperfabric_residual")}

def owner_revision(core):
    return sha(canonical(dict(tensors=model_digest(core),contract=owner_contract(core))))

def source_revision(model):
    return sha(canonical(dict(tensors=model_digest(model),config=dataclasses.asdict(model.cfg),
        layers=[owner_contract(b.moe) for b in model.blocks])))

def recv(pipe,timeout):
    if not pipe.poll(timeout):raise TimeoutError("selected owner response")
    return pipe.recv_bytes(LIMIT)

def request_payload(x,h,e,core,model,revision,compress=False):
    return pack_joint_selected(JointState(encode_float(x),{e:encode_float(h)}),
        selected=(e,),expert_count=core.num_experts,itemsize=4,block_width=core.d_model,
        model_revision=model,history_revision=revision,permit_compression=compress,
        use_site_actions=False,use_e8_actions=False)

def worker(pipe,modules,owned,key,session,revision,digests,device):
    """Only owned selected FFNs/transition; no routing or persistent history."""
    try:
        if [owner_revision(m) for m in modules]!=digests:raise ValueError("worker snapshot mismatch")
        modules=[m.to(device).eval() for m in modules]
        rx=SessionReceiver(key,b"request-"+session,history_revision(0))
        while True:
            packet=pipe.recv_bytes(LIMIT)
            if not packet:break
            meta,data=decode_message(rx.verify(packet));seq=rx.next_sequence
            j=meta.get("layer");e=meta.get("expert");n=meta.get("rows")
            if (meta.get("kind")!="batch-request" or meta.get("model")!=revision
                or meta.get("sequence")!=seq or type(j) is not int or not 0<=j<len(modules)
                or type(e) is not int or e not in owned or type(n) is not int or n<1
                or not isinstance(meta.get("history"),str) or len(meta["history"])!=64
                or meta.get("owner_digest")!=digests[j]
                or type(meta.get("site")) is not int or meta["site"]<0
                or not isinstance(meta.get("row_slot_sha256"),str) or len(meta["row_slot_sha256"])!=64):
                raise ValueError("invalid owner request")
            m=modules[j];d=m.d_model
            if n*d*4>MAX_PAYLOAD_BYTES//4:raise ValueError("batch bound")
            joint=unpack_joint_selected(data,expected_model=revision,
                expected_history=meta["history"],expected_selected=(e,))
            x=decode_float(joint.activation,n*d,device).reshape(n,d)
            h=decode_float(joint.histories[e],n*d,device).reshape(n,1,d)
            ids=torch.full((n,1),e,device=device,dtype=torch.long)
            with torch.no_grad():y,h1,s=m.execute_selected_subset(x,ids,h)
            payload=encode_float(y)+encode_float(h1)+encode_float(s)
            reply=encode_message(dict(meta,kind="batch-response",request_sha256=sha(packet)),payload)
            pipe.send_bytes(seal(key,b"response-"+session,seq,history_revision(seq),reply))
            rx.commit(history_revision(seq+1))
    finally:pipe.close()

class Peer:
    def __init__(self,ctx,modules,owned,revision,device,timeout,compress=False):
        self.key=secrets.token_bytes(32);self.session=secrets.token_hex(12).encode()
        self.digests=[owner_revision(m) for m in modules]
        self.revision=revision;self.timeout=timeout;self.requests=0;self.bytes=0
        self.compress=compress;self.raw_request_bytes=0;self.packed_request_bytes=0;self.codec_seconds=0.
        self.rx=SessionReceiver(self.key,b"response-"+self.session,history_revision(0))
        self.pipe,child=ctx.Pipe()
        self.proc=ctx.Process(target=worker,args=(child,modules,tuple(owned),self.key,
            self.session,revision,self.digests,device),daemon=True)
        try:self.proc.start()
        except BaseException:
            self.pipe.close();child.close();raise
        child.close()
    def execute(self,j,e,x,h,core,history,site,row_slot_sha256):
        n,d=x.shape;seq=self.rx.next_sequence
        meta=dict(kind="batch-request",model=self.revision,layer=j,expert=e,rows=n,
            sequence=seq,history=history,owner_digest=self.digests[j],site=site,row_slot_sha256=row_slot_sha256)
        tic=time.perf_counter()
        raw=request_payload(x,h,e,core,self.revision,history)
        packed=request_payload(x,h,e,core,self.revision,history,True) if self.compress else raw
        self.raw_request_bytes+=len(raw);self.packed_request_bytes+=len(packed)
        self.codec_seconds+=time.perf_counter()-tic
        packet=seal(self.key,b"request-"+self.session,seq,history_revision(seq),
            encode_message(meta,packed))
        self.pipe.send_bytes(packet)
        response=recv(self.pipe,self.timeout)
        m,data=decode_message(self.rx.verify(response))
        if m!=dict(meta,kind="batch-response",request_sha256=sha(packet)) or len(data)!=4*n*(2*d+1):
            raise ValueError("response origin or payload mismatch")
        y=decode_float(data[:4*n*d],n*d,x.device).reshape(n,d)
        h1=decode_float(data[4*n*d:8*n*d],n*d,x.device).reshape(n,d)
        s=decode_float(data[8*n*d:],n,x.device)
        if not all(bool(torch.isfinite(v).all()) for v in (y,h1,s)):
            raise ValueError("nonfinite owner payload")
        self.rx.commit(history_revision(seq+1));self.requests+=1;self.bytes+=len(packet)+len(response)
        return y,h1,s
    def close(self):
        try:
            if self.proc.is_alive():self.pipe.send_bytes(b"")
        except (OSError,EOFError):pass
        finally:self.pipe.close()
        self.proc.join(1)
        if self.proc.is_alive():self.proc.terminate();self.proc.join(2)

class ProcessPart:
    def __init__(self,source,layer,owners,peers):
        self.source=source;self.layer=layer;self.peers=peers
        self.mapping={e:i for i,g in enumerate(owners) for e in g}
        self.original=source.step;self.steps=0
    @torch.no_grad()
    def step(self,x,h,train_sign=False):
        if train_sign or self.source.training:raise ValueError("frozen revision only")
        if x.dtype!=torch.float32 or h.dtype!=torch.float32:raise ValueError("exact FP32 wire")
        # Full source hash retains inactive histories, signed zeros and row order.
        # Source alone owns this commitment; peer echoes it under authenticated session.
        history=sha(canonical(dict(layer=self.layer,site=self.steps,x_shape=list(x.shape),
            h_shape=list(h.shape)))+encode_float(x)+encode_float(h))
        ids,w=self.source.select_source_experts(x,h)
        result=x.new_zeros(x.shape);new=h.clone();signs=x.new_zeros(ids.shape)
        # Preserve original per-expert batching/reduction order; do not
        # change GEMM shape by sending one independent request per row.
        for e in range(self.source.num_experts):
            pos=(ids==e).nonzero(as_tuple=False)
            if not pos.numel():continue
            rows,slots=pos.unbind(1)
            y,h1,s=self.peers[self.mapping[e]].execute(self.layer,e,
                x.index_select(0,rows),h[rows,e],self.source,history,self.steps,
                sha(canonical([rows.tolist(),slots.tolist()])))
            result=result.index_add(0,rows,y*w[rows,slots,None])
            new[rows,e]=h1;signs[rows,slots]=s
        actual=(result,new,ids,signs,w)
        reference=self.original(x,h,False)
        # Exact byte comparison (torch.equal alone forgets negative zero).
        for a,b in zip(actual,reference):
            if a.shape!=b.shape or a.dtype!=b.dtype or not torch.equal(
                a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)):
                raise ValueError("source recurrent observation/transition mismatch")
        self.steps+=1
        return actual

@torch.no_grad()
def compare_process(model,ids,owners,device,refinement=None,timeout=10.,compress=False,**kwargs):
    """All visited full-state source squares, fail closed on any mismatch.
    One independent OS process per owner across ALL layers. No durable
    retry or weight updates; a failed session must restart from the
    authoritative source revision. Deliberately double-executes reference.
    """
    if model.training or next(model.parameters()).device.type!="cpu" or next(model.parameters()).dtype!=torch.float32:
        raise ValueError("frozen CPU snapshot FP32 source")
    if timeout<=0:raise ValueError("positive timeout")
    if any(getattr(b.moe,"route_probe_action",None) is not None for b in model.blocks):
        raise ValueError("unmodified source routing required")
    weights_sha=model_digest(model);revision=source_revision(model);ctx=mp.get_context("spawn");peers=[]
    parts=[Partition(b.moe,owners,"cpu") for b in model.blocks]
    worker_bytes=sum(p.worker_parameter_bytes for p in parts)
    try:
        for i,g in enumerate(owners):
            peers.append(Peer(ctx,[p.workers[i] for p in parts],g,revision,device,timeout,compress))
        del parts
        actual_parts=[ProcessPart(b.moe,j,owners,peers) for j,b in enumerate(model.blocks)]
        model.to(device);ids=ids.to(device)
        def run():
            return model(ids,return_expert_histories=True,**kwargs)
        tic=time.perf_counter();base=run()
        with attach(actual_parts):actual=run()
        for a,b in zip([base[0],base[1]]+list(base[4]),[actual[0],actual[1]]+list(actual[4])):
            if not torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)):
                raise ValueError("full rollout byte mismatch")
        rounds=None
        if refinement is not None:
            from scripts.x369_geometric_learning import refine
            prefix,block,n=refinement;prefix=prefix.to(device)
            a,at=refine(model,prefix,block,n,cached=True)
            with attach(actual_parts):b,bt=refine(model,prefix,block,n,cached=True)
            if not torch.equal(a,b) or at!=bt:raise ValueError("refinement revision mismatch")
            rounds=dict(tokens_equal=True,revision_trace_equal=True,trace=bt)
        if source_revision(model)!=revision:raise ValueError("source revision changed")
        return dict(model_sha256=weights_sha,source_revision_sha256=revision,owner_groups=owners,
            independent_processes=True,worker_pids=[p.proc.pid for p in peers],
            exact_logits=True,exact_histories=True,exact_source_step_bytes=True,
            full_history_retained=True,source_step_checks=sum(p.steps for p in actual_parts),
            steps_by_layer=[p.steps for p in actual_parts],requests=sum(p.requests for p in peers),
            authenticated_wire_bytes=sum(p.bytes for p in peers),worker_parameter_bytes=worker_bytes,
            compression_enabled=compress,raw_request_bytes=sum(p.raw_request_bytes for p in peers),
            packed_request_bytes=sum(p.packed_request_bytes for p in peers),codec_seconds=sum(p.codec_seconds for p in peers),
            refinement=rounds,seconds_including_reference=time.perf_counter()-tic,
            durable_rpc_commit=False,network_measured=False,universal_future_descent_claimed=False)
    finally:
        for p in peers:p.close()
