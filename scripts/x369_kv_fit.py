"""Fit a shared exact predictor from actual training-token KV segments.
Position-aligned mean, fit-only, source-revision bound. No trainable
language parameters changed and no dev/heldout rows read by fitter.
Predictor is a reference, not the authoritative attention state.
"""
import time
from pathlib import Path
import torch
import numpy as np
from scripts.x369_kv_segment_codec import (frame,unframe,pack_tensor,unpack_tensor,
    bytes_of,as_words,layout,require,MAX_SEGMENT,MAX_HEADER)
from scripts.x369_process_geometric_federation import sha,canonical
from scripts.x369_process_owner_learning import durable_publish

class FittedKV:
    def __init__(self,packet):
        require(len(packet)<=MAX_SEGMENT+MAX_HEADER+8,"fit snapshot cap")
        self.packet=packet;self.digest=sha(packet);m,body=unframe(packet);self.meta=m
        require(m.get("schema")=="x369.kv.fit.v1" and isinstance(m.get("scope"),dict)
            and type(m.get("layers")) is int and 1<=m["layers"]<=256
            and type(m.get("segments")) is int and m["segments"]>0
            and isinstance(m.get("entries"),list) and len(m["entries"])==2*m["layers"],"fit metadata")
        self.ports={};cursor=total=0
        for name,e in zip((f"{j}/{k}" for j in range(m["layers"]) for k in ("k","v")),m["entries"]):
            require(e.get("name")==name and type(e.get("bytes")) is int and 8<=e["bytes"]
                and cursor+e["bytes"]<=len(body),"fit port framing")
            p=body[cursor:cursor+e["bytes"]];cursor+=e["bytes"]
            pm,_=unframe(p);_,n=layout(pm.get("shape"),pm.get("dtype"));total+=n
            require(total<=MAX_SEGMENT and len(pm["shape"])==4 and pm["shape"][0]==1
                and pm["shape"][-2]==m["scope"]["window"],"fit layout")
            self.ports[name]=unpack_tensor(p,identity=dict(scope_sha256=sha(canonical(m["scope"])),port=name))
        require(cursor==len(body),"fit trailing data")
    @classmethod
    def read(cls,path,digest):
        path=Path(path);require(path.stat().st_size<=MAX_SEGMENT+MAX_HEADER+8,"fit file cap")
        q=cls(path.read_bytes());require(q.digest==digest,"fit snapshot digest");return q
    def check_scope(self,authority,layers):
        require(self.meta["layers"]==layers and all(self.meta["scope"].get(k)==authority.get(k)
            and authority.get(k) is not None for k in ("source_revision","registration_sha256","step","window","train_ids_sha256")),
            "fitted baseline source/registration/train/window mismatch")
    def predict(self,name,shape,dtype):
        if name not in self.ports:return None
        m,raw=self.ports[name];s=m["shape"]
        if (len(shape)!=4 or dtype!=m["dtype"] or list(shape[:2])!=s[:2]
            or shape[-1]!=s[-1] or not 1<=shape[-2]<=s[-2]):return None
        return as_words(raw,s,dtype)[...,:shape[-2],:].copy().tobytes()

@torch.no_grad()
def fit_model(model,train_ids,scope,rows,device):
    from scripts.x369_geometric_learning import kwargs
    window=scope["window"]
    require(not model.training and type(rows) is int and 1<=rows<=min(8,len(train_ids))
        and type(window) is int and 1<=window<=model.cfg.block_size
        and 1<=rows*((train_ids.shape[1]-1)//window)<=32,"bounded fit-only segments")
    tic=time.perf_counter();sums={};dtypes={};count=0
    # Same segmented prefill policy as native stream. Each row starts
    # independently; complete windows only, no development data or
    # language model updates. Accumulation on the original device.
    for i in range(rows):
        h=None;row=train_ids[i,:-1]
        for start in range(0,len(row)-window+1,window):
            x=torch.as_tensor(row[start:start+window].copy(),dtype=torch.long,device=device)[None]
            q=model(x,use_cache=True,past_expert_histories=h,return_expert_histories=True,**kwargs(model))
            h=q[4];count+=1
            for j,pair in enumerate(q[3]):
                for k,v in zip(("k","v"),pair):
                    name=f"{j}/{k}"
                    require(bool(torch.isfinite(v).all()),"finite fit KV")
                    if name not in sums:sums[name]=v.float().clone();dtypes[name]=v.dtype
                    else:sums[name].add_(v.float())
    require(count>0 and len(sums)==2*len(model.blocks),"complete fit ports")
    packets=[];entries=[]
    for j in range(len(model.blocks)):
        for k in ("k","v"):
            name=f"{j}/{k}";v=(sums[name]/count).to(dtypes[name])
            require(bool(torch.isfinite(v).all()),"finite fitted template")
            p,_=pack_tensor(bytes_of(v),list(v.shape),str(v.dtype).split(".")[-1],
                identity=dict(scope_sha256=sha(canonical(scope)),port=name))
            packets.append(p);entries.append(dict(name=name,bytes=len(p)))
    if str(device).startswith("cuda"):torch.cuda.synchronize()
    return FittedKV(frame(dict(schema="x369.kv.fit.v1",scope=scope,layers=len(model.blocks),
        rows=list(range(rows)),segments=count,entries=entries,fit_seconds=time.perf_counter()-tic,
        fit_source="training IDs only; aligned native KV mean",model_parameters_changed=False),b"".join(packets)))

def publish_fit(path,fit):
    durable_publish(Path(path),lambda f:f.write(fit.packet))
