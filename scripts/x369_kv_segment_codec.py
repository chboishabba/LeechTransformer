"""Exact predictive archive of actual native KV/recurrent segment states.
Original Leech-LILA Kornienko; DASHI retained residual transport. Reuse
JQ1 bounded decompression and original immutable publication. Archive
compression is host byte work, not CPU neural execution. No active
attention approximation, no implicit lattice action or global quotient.
"""
import hashlib, json, math, struct, time, zlib
from pathlib import Path
import numpy as np
import torch
from scripts.federated_joint_state_quotient import _unzip, MAX_UNCOMPRESSED
from scripts.x369_corpus_admission import strict_json
from scripts.x369_process_owner_learning import durable_publish,durable_receipt
from scripts.x369_process_geometric_federation import canonical,sha

MAGIC=b"KV1!"
MAX_HEADER=65536
MAX_SEGMENT=256*1024*1024
DTYPES={"float32":(np.dtype("<u4"),torch.float32),"float16":(np.dtype("<u2"),torch.float16)}

def require(ok,why):
    if not ok:raise ValueError(why)

def frame(m,body):
    h=canonical(m)
    require(len(h)<=MAX_HEADER,"KV header cap")
    return MAGIC+struct.pack("<I",len(h))+h+body

def unframe(packet):
    require(isinstance(packet,bytes) and len(packet)>=8 and packet[:4]==MAGIC,"KV framing")
    n=struct.unpack("<I",packet[4:8])[0]
    require(0<n<=MAX_HEADER and len(packet)>=8+n,"KV header size")
    m=strict_json(packet[8:8+n])
    require(isinstance(m,dict),"KV header type")
    return m,packet[8+n:]

def layout(shape,dtype):
    require(dtype in DTYPES and isinstance(shape,(list,tuple)) and 1<=len(shape)<=4
        and all(type(x) is int and x>0 for x in shape),"KV layout")
    d=DTYPES[dtype][0];n=math.prod(shape)*d.itemsize
    require(n<=MAX_UNCOMPRESSED,"KV tensor cap")
    return d,n

def bytes_of(t):
    require(t.dtype in (torch.float16,torch.float32),"native KV precision")
    return t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()

def as_words(raw,shape,dtype):
    d,n=layout(shape,dtype);require(len(raw)==n,"KV byte count")
    return np.frombuffer(raw,dtype=d).reshape(shape)

def planes(a):
    return np.ascontiguousarray(a).view(np.uint8).reshape(-1,a.dtype.itemsize).T.copy().tobytes()

def unplanes(raw,shape,dtype):
    d,n=layout(shape,dtype)
    require(len(raw)==n,"KV plane count")
    return np.frombuffer(raw,dtype=np.uint8).reshape(d.itemsize,-1).T.copy().view(d).reshape(shape)

def prediction(base,mode):
    if mode=="previous":return base
    if mode=="previous_neg":
        return np.bitwise_xor(base,np.array(1<<(8*base.dtype.itemsize-1),dtype=base.dtype))
    if mode=="previous_c3":
        require(base.shape[-1]%3==0,"complete predictor triads")
        return np.roll(base.reshape(*base.shape[:-1],-1,3),-1,axis=-1).reshape(base.shape)
    raise ValueError("unknown KV predictor")

def pack_tensor(raw,shape,dtype,*,identity,baseline=None,baseline_id=None,centroid=None,temporal=False,fitted=None,fit_id=None):
    """Choose smallest COMPLETE framed packet; fitted centroid bytes charged.
    A signed/C3 predictor is a storage candidate, not a semantic action.
    """
    a=as_words(raw,shape,dtype);d,n=layout(shape,dtype)
    require((baseline is None)==(baseline_id is None),"paired baseline identity")
    require((fitted is None)==(fit_id is None),"fitted baseline identity")
    m=dict(version=1,identity=identity,shape=list(shape),dtype=dtype,sha256=sha(raw))
    packets=[frame(dict(m,codec="raw"),raw),frame(dict(m,codec="planes"),zlib.compress(planes(a),3))]
    if temporal and len(shape)==4 and shape[-2]>1:
        r=a.copy()
        r[...,1:,:]=a[...,1:,:]^a[...,:-1,:]
        packets.append(frame(dict(m,codec="lag"),zlib.compress(planes(r),3)))
    if baseline is not None:
        b=as_words(baseline,shape,dtype)
        for mode in ("previous","previous_neg","previous_c3"):
            if mode=="previous_c3" and shape[-1]%3:continue
            delta=a^prediction(b,mode)
            packets.append(frame(dict(m,codec=mode,baseline_id=baseline_id,baseline_sha256=sha(baseline)),
                zlib.compress(planes(delta),3)))
    if fitted is not None:
        f=as_words(fitted,shape,dtype)
        packets.append(frame(dict(m,codec="fitted",fit_id=fit_id,fit_bytes_sha256=sha(fitted)),
            zlib.compress(planes(a^f),3)))
    if centroid is not None:
        require(temporal and len(shape)==4,"centroid only for KV")
        cshape=list(shape);cshape[-2]=1
        c=as_words(centroid,cshape,dtype)
        delta=a^c
        packets.append(frame(dict(m,codec="centroid",centroid_bytes=len(centroid)),
            centroid+zlib.compress(planes(delta),3)))
    return min(packets,key=len),{unframe(p)[0]["codec"]:len(p) for p in packets}

def unpack_tensor(packet,*,identity,baseline=None,baseline_id=None,fitted=None,fit_id=None):
    m,body=unframe(packet)
    require(m.get("version")==1 and m.get("identity")==identity,"KV tensor identity")
    shape=m.get("shape");dtype=m.get("dtype")
    d,n=layout(shape,dtype);mode=m.get("codec")
    if mode=="raw":raw=body
    elif mode=="planes":raw=unplanes(_unzip(body,n),shape,dtype).tobytes()
    elif mode=="lag":
        require(len(shape)==4 and shape[-2]>1,"lag layout")
        r=unplanes(_unzip(body,n),shape,dtype)
        raw=np.bitwise_xor.accumulate(r,axis=-2).tobytes()
    elif mode in ("previous","previous_neg","previous_c3"):
        require(baseline is not None and baseline_id is not None and m.get("baseline_id")==baseline_id
            and sha(baseline)==m.get("baseline_sha256"),"wrong KV baseline")
        r=unplanes(_unzip(body,n),shape,dtype)
        raw=(r^prediction(as_words(baseline,shape,dtype),mode)).tobytes()
    elif mode=="fitted":
        require(fitted is not None and fit_id is not None and m.get("fit_id")==fit_id
            and sha(fitted)==m.get("fit_bytes_sha256"),"wrong fitted KV baseline")
        raw=(unplanes(_unzip(body,n),shape,dtype)^as_words(fitted,shape,dtype)).tobytes()
    elif mode=="centroid":
        require(len(shape)==4,"centroid layout")
        cshape=list(shape);cshape[-2]=1;_,nc=layout(cshape,dtype)
        require(m.get("centroid_bytes")==nc and len(body)>nc,"centroid bytes")
        c=as_words(body[:nc],cshape,dtype)
        raw=(unplanes(_unzip(body[nc:],n),shape,dtype)^c).tobytes()
    else:raise ValueError("unknown KV codec")
    require(len(raw)==n and sha(raw)==m.get("sha256"),"KV exact reopening")
    return m,raw

def native_tensor(m,raw,device):
    # Reopens logical bytes. Original view strides/allocator addresses are
    # not serialized; native consumer parity is an explicit separate test.
    d,n=layout(m["shape"],m["dtype"]);require(len(raw)==n,"native tensor length")
    x=torch.from_numpy(np.frombuffer(raw,dtype=np.uint8).copy())
    return x.view(DTYPES[m["dtype"]][1]).reshape(m["shape"]).to(device)

def names(layers):
    return [f"{j}/{kind}" for j in range(layers) for kind in ("k","v","h")]+["logits"]

def port_identity(identity,name):
    # Bind the complete index without duplicating the whole token path in every port.
    return dict(segment_sha256=sha(canonical(identity)),port=name)

def read_segment(path,expected,previous=None,fit=None):
    require(path.stat().st_size<=MAX_SEGMENT+MAX_HEADER+8,"segment file cap")
    raw_file=path.read_bytes();m,body=unframe(raw_file)
    require(m.get("schema")=="x369.kv.segment.v1" and m.get("identity")==expected,"segment identity")
    entries=m.get("entries");layers=expected["layers"]
    require(isinstance(entries,list) and len(entries)==3*layers+1,"complete KV/history/logit ports")
    cursor=0;result={};total=0;prior_id=None if previous is None else previous["segment_id"]
    for name,e in zip(names(layers),entries):
        require(isinstance(e,dict) and e.get("name")==name and type(e.get("bytes")) is int
            and 8<=e["bytes"]<=MAX_UNCOMPRESSED+MAX_HEADER+8 and cursor+e["bytes"]<=len(body),"segment port framing")
        packet=body[cursor:cursor+e["bytes"]];cursor+=e["bytes"]
        require(sha(packet)==e.get("packet_sha256"),"port packet digest")
        old=None if previous is None else previous["ports"].get(name)
        base=None if old is None else old[1]
        pm,_=unframe(packet);_,size=layout(pm.get("shape"),pm.get("dtype"));total+=size
        require(total<=MAX_SEGMENT,"aggregate decoded segment cap")
        if name.endswith(("/k","/v")):
            require(len(pm["shape"])==4 and pm["shape"][-2]==len(expected["token_ids"]),"KV port time")
        f=None if fit is None else fit.predict(name,pm["shape"],pm["dtype"])
        result[name]=unpack_tensor(packet,identity=port_identity(expected,name),baseline=base,baseline_id=prior_id,
            fitted=f,fit_id=None if f is None else fit.digest)
    require(cursor==len(body),"segment trailing data")
    return dict(segment_id=sha(raw_file),ports=result,identity=expected)

def restore(segment,device):
    q=segment["ports"];L=segment["identity"]["layers"]
    kv=[tuple(native_tensor(*q[f"{j}/{k}"],device) for k in ("k","v")) for j in range(L)]
    hist=[native_tensor(*q[f"{j}/h"],device) for j in range(L)]
    return kv,hist,native_tensor(*q["logits"],device)

class SegmentArchive:
    """Local immutable archive; one prior decoded segment at most.
    Periodic independent anchors bound reopening depth. All dependencies
    and complete bytes (including fitted baseline, framing and receipts)
    charged. Files are private run outputs, never checked into source.
    """
    def __init__(self,root,authority,layers,anchor_every=4,fit=None):
        require(type(anchor_every) is int and 1<=anchor_every<=32 and type(layers) is int and layers>0,"archive bounds")
        self.root=Path(root);self.root.mkdir(mode=0o700,parents=False,exist_ok=False)
        self.authority=authority;self.layers=layers;self.anchor_every=anchor_every
        self.previous=None;self.rows=[];self.clock=0;self.fit=fit
        if fit is not None:
            fit.check_scope(authority,layers)
            durable_publish(self.root/"fit.kv1",lambda f:f.write(fit.packet))
        durable_receipt(self.root/"archive.json",dict(schema="x369.kv.archive.v1",authority=authority,
            layers=layers,anchor_every=anchor_every,fit_sha256=None if fit is None else fit.digest))
    @torch.no_grad()
    def capture(self,kv,hist,logits,clock,tokens,chunks):
        tic=time.perf_counter();i=len(self.rows);anchor=i%self.anchor_every==0
        require(len(kv)==len(hist)==self.layers and len(tokens)>0 and clock==self.clock+len(tokens),"segment clock")
        require(isinstance(chunks,list) and chunks and all(type(n) is int and n>0 for n in chunks)
            and sum(chunks)==len(tokens),"original segment chunk cover")
        identity=dict(authority=self.authority,layers=self.layers,index=i,start=self.clock,end=clock,
            anchor=anchor,previous_segment_sha256=None if self.previous is None else self.previous["segment_id"],
            token_ids=list(tokens),source_chunks=list(chunks))
        prior=None if anchor else self.previous
        tensors={f"{j}/{k}":t for j,(pair,h) in enumerate(zip(kv,hist)) for k,t in zip(("k","v","h"),(*pair,h))}
        tensors["logits"]=logits
        packets=[];entries=[];raw_n=0;raw_frame_n=0;all_options={};original={};fit_savings=0
        require(sum(t.numel()*t.element_size() for t in tensors.values())<=MAX_SEGMENT,"archive segment size")
        for name,t in tensors.items():
            dtype=str(t.dtype).split(".")[-1];shape=list(t.shape);raw=bytes_of(t)
            temporal=name.endswith(("/k","/v"))
            if temporal:require(t.ndim==4 and t.shape[-2]==len(tokens),"KV segment layout")
            old=None if prior is None else prior["ports"].get(name)
            base=old[1] if old is not None and old[0]["shape"]==shape and old[0]["dtype"]==dtype else None
            # Native fitted head prototype; exact stored predictor bytes.
            # It is a per-segment statistic of learned activations, not a
            # newly trained predictor network.
            center=bytes_of(t.mean(dim=-2,keepdim=True)) if temporal else None
            f=None if self.fit is None else self.fit.predict(name,shape,dtype)
            packet,options=pack_tensor(raw,shape,dtype,identity=port_identity(identity,name),
                baseline=base,baseline_id=None if base is None else prior["segment_id"],centroid=center,temporal=temporal,
                fitted=f,fit_id=None if f is None else self.fit.digest)
            fit_savings+=min(v for k,v in options.items() if k!="fitted")-len(packet)
            m,_=unframe(packet);packets.append(packet);raw_n+=len(raw);raw_frame_n+=options["raw"]
            entries.append(dict(name=name,bytes=len(packet),packet_sha256=sha(packet),codec=m["codec"]))
            all_options[name]=options;original[name]=raw
        packed=frame(dict(schema="x369.kv.segment.v1",identity=identity,entries=entries),b"".join(packets))
        require(len(packed)<=MAX_SEGMENT+MAX_HEADER+8,"packed segment cap")
        path=self.root/f"segment_{i:06d}.kv1"
        durable_publish(path,lambda f:f.write(packed))
        opened=read_segment(path,identity,prior,self.fit)
        require(all(opened["ports"][k][1]==v for k,v in original.items()),"archive readback bytes")
        row=dict(identity=identity,segment_sha256=opened["segment_id"],raw_tensor_bytes=raw_n,
            raw_port_packet_bytes=raw_frame_n,packed_segment_bytes=len(packed),options=all_options,
            selected={e["name"]:e["codec"] for e in entries},archive_seconds=time.perf_counter()-tic,
            fit_packet_savings=fit_savings,exact_logical_bytes=True)
        rp=self.root/f"segment_{i:06d}.json";durable_receipt(rp,row)
        self.rows.append(row);self.previous=opened;self.clock=clock
        return row
    def summary(self):
        return dict(segments=len(self.rows),raw_tensor_bytes=sum(r["raw_tensor_bytes"] for r in self.rows),
            raw_port_packet_bytes=sum(r["raw_port_packet_bytes"] for r in self.rows),
            packed_segment_bytes=sum(r["packed_segment_bytes"] for r in self.rows),
            total_disk_bytes=sum(p.stat().st_size for p in self.root.iterdir() if p.is_file()),
            archive_seconds=sum(r["archive_seconds"] for r in self.rows),
            selected_codecs=[r["selected"] for r in self.rows],segment_sha256=[r["segment_sha256"] for r in self.rows],anchor_every=self.anchor_every,
            fit_snapshot_bytes=0 if self.fit is None else len(self.fit.packet),
            fit_seconds=None if self.fit is None else self.fit.meta["fit_seconds"],
            fit_packet_savings=sum(r["fit_packet_savings"] for r in self.rows),
            fit_net_packet_savings=sum(r["fit_packet_savings"] for r in self.rows)-(0 if self.fit is None else len(self.fit.packet)),
            exact_logical_bytes=True,active_attention_compressed=False,host_archive_codec=True)

def reopen_archive(root,authority,index):
    root=Path(root);meta=strict_json((root/"archive.json").read_bytes())
    require(meta.get("schema")=="x369.kv.archive.v1" and meta.get("authority")==authority
        and type(index) is int and index>=0,"archive authority")
    period=meta["anchor_every"];require(type(period) is int and 1<=period<=32,"archive anchor period")
    fit=None
    if meta.get("fit_sha256") is not None:
        from scripts.x369_kv_fit import FittedKV
        fit=FittedKV.read(root/"fit.kv1",meta["fit_sha256"]);fit.check_scope(authority,meta["layers"])
    start=index-index%period;previous=None
    for i in range(start,index+1):
        row=strict_json((root/f"segment_{i:06d}.json").read_bytes());identity=row["identity"]
        require(identity["authority"]==authority and identity["index"]==i and identity["layers"]==meta["layers"]
            and identity["anchor"]==(i%period==0) and identity["end"]-identity["start"]==len(identity["token_ids"]),"archive receipt scope")
        require(isinstance(identity.get("source_chunks"),list) and identity["source_chunks"]
            and all(type(n) is int and n>0 for n in identity["source_chunks"])
            and sum(identity["source_chunks"])==len(identity["token_ids"]),"original chunk cover")
        if previous is not None:
            require(identity["previous_segment_sha256"]==previous["segment_id"]
                and identity["start"]==previous["identity"]["end"],"archive chain")
        previous=read_segment(root/f"segment_{i:06d}.kv1",identity,previous,fit)
        require(previous["segment_id"]==row["segment_sha256"],"archive receipt digest")
    return previous


@torch.no_grad()
def replay_archive(model,root,authority,index,expected_sha,device,token_budget=128):
    """Reconstruct original source with exact original chunk shapes.
    Bounded diagnostic, not a requirement to decode a storage packet.
    Compare actual reopened next-step consumer to the original native
    cache and histories, including at a segment rollover.
    """
    from scripts.x369_geometric_learning import kwargs
    from scripts.x369_native_kv_slab import observe_source
    require(not model.training and type(token_budget) is int and 1<=token_budget<=512
        and type(index) is int and 0<=index<token_budget,"bounded archive reference replay")
    root=Path(root);target=reopen_archive(root,authority,index)
    require(target["segment_id"]==expected_sha and 0<target["identity"]["end"]<=token_budget,"pinned segment/replay budget")
    window=authority["window"];require(1<=window<=model.cfg.block_size and authority["retain_history"] is True,"retained stream policy")
    hist=None;last=None;clock=0;checks=[]
    for i in range(index+1):
        seg=reopen_archive(root,authority,i);q=seg["identity"];tokens=q["token_ids"];chunks=q["source_chunks"]
        require(q["start"]==clock and 1<=len(tokens)<=window and (i==index or len(tokens)==window)
            and all(type(v) is int and 0<=v<model.cfg.vocab_size for v in tokens),"original source segment scope")
        kv=None;cursor=0
        for n in chunks:
            x=torch.tensor([tokens[cursor:cursor+n]],device=device,dtype=torch.long);cursor+=n
            last=model(x,use_cache=True,past_key_values=kv,past_expert_histories=hist,
                return_expert_histories=True,**kwargs(model));kv,hist=last[3],last[4]
        clock+=cursor
        actual={f"{j}/{k}":t for j,(pair,h) in enumerate(zip(kv,hist)) for k,t in zip(("k","v","h"),(*pair,h))}
        actual["logits"]=last[0][:,-1]
        mismatches=[name for name,t in actual.items() if bytes_of(t)!=seg["ports"][name][1]]
        checks.append(dict(index=i,exact=not mismatches,mismatched_ports=mismatches))
    reopened_kv,reopened_h,logits=restore(target,device)
    original_logits=last[0][:,-1]
    require(bool(torch.isfinite(original_logits).all()) and bool(torch.isfinite(logits).all()),"finite next readout")
    next_token=int(original_logits.argmax(-1).item());candidate_token=int(logits.argmax(-1).item())
    rollover=len(target["identity"]["token_ids"])==window
    x=torch.tensor([[next_token]],device=device,dtype=torch.long)
    def advance(k,h):
        return model(x,use_cache=True,past_key_values=None if rollover else k,past_expert_histories=h,
            return_expert_histories=True,**kwargs(model))
    ref=observe_source(advance(kv,hist),clock+1)
    trial=observe_source(advance(reopened_kv,reopened_h),clock+1)
    exact=all(c["exact"] for c in checks) and next_token==candidate_token and ref==trial
    return dict(segment_sha256=expected_sha,segment_index=index,original_chunks_replayed=True,
        original_tokens_replayed=clock,segment_checks=checks,rollover=rollover,
        original_next_token=next_token,archived_next_token=candidate_token,next_step_exact=ref==trial,
        all_visited_bytes_equal=exact,source_reference_selected=not exact,
        selected_next_step=trial if exact else ref,universal_equivalence_certified=False,
        reference_replay_cost_excluded_from_storage_claim=True)
