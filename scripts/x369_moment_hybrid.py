"""Native recurrent moments plus selectively reopened exact fine fibres.
Original Leech-LILA Kornienko; DASHI retained signed geometry. Base
moment kernel follows finite feature attention (Katharopoulos et al.);
direct projection absorption has MLA prior art. Retrieval is an explicit
learned-consumer policy, NOT an exact softmax reconstruction.

Only completed segments are retrieval candidates. Archive all source
activation bytes independently, but keep only a bounded recent catalog
on device. Training uses the same bounded catalog in memory; generation
can store compressed fine packets on disk. No historical K/V materialized.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import math
import torch
from models.x369_fibre_attention import pull_query
from scripts.x369_kv_segment_codec import pack_tensor,unpack_tensor,native_tensor,bytes_of
from scripts.x369_process_geometric_federation import sha
from scripts.x369_process_owner_learning import durable_publish,durable_receipt

def policy(cfg):
    if cfg is None:return None
    if (not isinstance(cfg,dict) or set(cfg)!={"catalog","mix","temperature"}
        or type(cfg["catalog"]) is not int or not 1<=cfg["catalog"]<=8
        or any(type(cfg[k]) not in (int,float) or not math.isfinite(cfg[k]) for k in ("mix","temperature"))
        or not 0<cfg["mix"]<=1 or not .125<=cfg["temperature"]<=8):
        raise ValueError("explicit bounded moment retrieval policy")
    return dict(cfg)

@dataclass
class Entry:
    identity: dict
    mean: torch.Tensor
    count: int
    raw: torch.Tensor | None
    path: Path | None
    digest: str | None

def reopen_fibre(path,identity,digest,device):
    # Independent packet: no chain to traverse; digest and source index
    # supplied by the immutable receipt/catalog, not by the payload alone.
    path=Path(path)
    if path.stat().st_size>65*1024*1024:raise ValueError("fine packet cap")
    packet=path.read_bytes()
    if sha(packet)!=digest:raise ValueError("fine archive digest")
    m,raw=unpack_tensor(packet,identity=identity)
    if len(m["shape"])!=4 or m["shape"][1]!=1 or m["shape"][2]!=identity["end"]-identity["start"]:
        raise ValueError("fine archive shape")
    return native_tensor(m,raw,device).squeeze(1)

class FineOwner:
    def __init__(self,cfg,layer,scope,root):
        self.cfg=policy(cfg);self.layer=layer;self.scope=scope;self.root=root
        self.catalog=[];self.pending=[];self.clock=0;self.start=0
        self.segments=0;self.raw_bytes=0;self.packet_bytes=0;self.opened=0
        self.queries=0;self.retrieved_queries=0;self.max_device_bytes=0;self.max_working_bytes=0
        self.hot=None;self.hot_hits=0
    def resident_bytes(self):
        return (0 if self.hot is None else self.hot[1].numel()*self.hot[1].element_size())+sum(t.numel()*t.element_size() for t in self.pending)+sum(
            e.mean.numel()*e.mean.element_size()+(0 if e.raw is None else e.raw.numel()*e.raw.element_size()) for e in self.catalog)
    def measure(self):
        self.max_device_bytes=max(self.max_device_bytes,self.resident_bytes())
    def capture(self,x,total):
        if total!=self.clock:raise ValueError("fine/moment clock mismatch")
        self.pending.append(x.detach().clone());self.clock+=x.shape[1];self.measure()
    def seal(self):
        if not self.pending:return
        x=torch.cat(self.pending,1)
        if x.shape[1]!=self.clock-self.start:raise ValueError("fine source coverage")
        identity=dict(schema="x369.moment.fine.v1",authority=self.scope,layer=self.layer,index=self.segments,start=self.start,end=self.clock)
        mean=x.mean(1,keepdim=True);raw=x.numel()*x.element_size()
        path=digest=None
        if self.root is not None:
            tensor=x[:,None];dtype=str(tensor.dtype).split(".")[-1]
            packet,_=pack_tensor(bytes_of(tensor),list(tensor.shape),dtype,identity=identity,
                centroid=bytes_of(mean[:,None]),temporal=True)
            digest=sha(packet);path=self.root/f"layer_{self.layer:03d}_segment_{self.segments:06d}.fine"
            durable_publish(path,lambda f:f.write(packet))
            restored=reopen_fibre(path,identity,digest,x.device)
            if bytes_of(restored)!=bytes_of(x):raise ValueError("fine archive readback")
            durable_receipt(path.with_suffix(".json"),dict(identity=identity,sha256=digest,packet_bytes=len(packet),raw_bytes=raw))
            self.packet_bytes+=len(packet)
        self.catalog.append(Entry(identity,mean,x.shape[1],x if path is None else None,path,digest))
        self.catalog=self.catalog[-self.cfg["catalog"]:]
        if self.hot is not None and not any(e.digest==self.hot[0] for e in self.catalog):self.hot=None
        self.raw_bytes+=raw;self.segments+=1;self.pending.clear();self.start=self.clock;self.measure()
    def refine(self,module,x,base,total):
        if total!=self.clock:raise ValueError("fine retrieval clock")
        B,H,T,d=base.shape;self.queries+=B*H*T
        if not self.catalog:return base
        D=x.shape[-1];p=pull_query(module,x)
        means=torch.cat([e.mean for e in self.catalog],1)
        scores=(p@means[:,None].transpose(-2,-1))*module.scale
        # Per batch/head/query selection; stable first-index argmax.
        # Selection is over the bounded catalog, not all disk history.
        choices=scores.argmax(-1);selected=choices.unique().tolist()
        result=base;wv=module.qkv.weight[2*D:].reshape(H,d,D)
        for i in selected:
            e=self.catalog[i]
            if e.raw is not None:fine=e.raw
            elif self.hot is not None and self.hot[0]==e.digest:
                fine=self.hot[1];self.hot_hits+=1
            else:
                fine=reopen_fibre(e.path,e.identity,e.digest,x.device);self.opened+=1
                self.hot=(e.digest,fine);self.measure()
            self.max_working_bytes=max(self.max_working_bytes,fine.numel()*fine.element_size())
            a=((p@fine[:,None].transpose(-2,-1))*module.scale/self.cfg["temperature"]).softmax(-1)
            value=torch.einsum("bhtf,hdf->bhtd",a@fine[:,None],wv)
            if module.qkv.bias is not None:value=value+a.sum(-1,keepdim=True)*module.qkv.bias[2*D:].reshape(1,H,1,d)
            mixed=(1-self.cfg["mix"])*base+self.cfg["mix"]*value
            result=torch.where((choices==i).unsqueeze(-1),mixed,result)
        self.retrieved_queries+=B*H*T
        return result
    def receipt(self):
        return dict(layer=self.layer,logical_tokens=self.clock,sealed_segments=self.segments,
            catalog_segments=len(self.catalog),raw_fine_bytes=self.raw_bytes,packet_bytes=self.packet_bytes,
            reopened_segments=self.opened,hot_fibre_hits=self.hot_hits,queries=self.queries,retrieved_queries=self.retrieved_queries,
            peak_retained_device_bytes=self.max_device_bytes,max_opened_fibre_bytes=self.max_working_bytes,
            bounded_catalog=self.cfg["catalog"],fine_history_on_disk=self.root is not None)

@contextmanager
def attach_hybrid(model,cfg,root=None,scope=None):
    cfg=policy(cfg)
    if cfg is None or model.training or model.cfg.attention_mode!="moment369":
        raise ValueError("hybrid moment source")
    if root is not None:
        if not isinstance(scope,dict) or not scope:raise ValueError("pinned archive authority")
        root=Path(root);root.mkdir(mode=0o700,exist_ok=False)
        durable_receipt(root/"archive.json",dict(schema="x369.moment.archive.v1",authority=scope,policy=cfg,layers=len(model.blocks)))
    owners=[];installed=[]
    try:
        for j,b in enumerate(model.blocks):
            a=b.attn
            if hasattr(a,"_moment_fine_owner"):raise ValueError("existing fine owner")
            o=FineOwner(cfg,j,scope,root);a._moment_fine_owner=o;owners.append(o);installed.append(a)
        yield owners
    finally:
        for a in installed:delattr(a,"_moment_fine_owner")

def seal(owners):
    for o in owners:o.seal()
