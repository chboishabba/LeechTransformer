"""Native bounded append for the original LeechAttention KV consumer.
No CPU neural execution, no compression of active K/V values, no
change to scores/softmax/projection. Prefix views have new strides;
native arithmetic parity MUST be measured, not inferred.
"""
from contextlib import contextmanager
import torch
import hashlib

class NativeKVAppend:
    def __init__(self,window):
        if type(window) is not int or window<1:raise ValueError("positive native KV window")
        self.window=window;self.storage=None;self.position=0;self.last=None
        self.calls=0;self.resets=0;self.old_prefix_bytes=0;self.new_bytes=0
        self.allocations=0;self.peak_storage_bytes=0
    def append(self,k,v,past):
        if k.ndim!=4 or k.shape!=v.shape or k.dtype!=v.dtype or k.device!=v.device or not 1<=k.shape[2]<=self.window:
            raise ValueError("native KV layout")
        if torch.is_grad_enabled():raise ValueError("frozen native KV append")
        if past is None:
            if self.last is not None:self.resets+=1
            self.position=0;self.last=None
            shape=list(k.shape);shape[2]=self.window
            if (self.storage is None or list(self.storage[0].shape)!=shape
                or self.storage[0].dtype!=k.dtype or self.storage[0].device!=k.device):
                self.storage=(k.new_empty(shape),v.new_empty(shape));self.allocations+=1
                self.peak_storage_bytes=max(self.peak_storage_bytes,sum(t.numel()*t.element_size() for t in self.storage))
        elif (self.last is None or len(past)!=2 or any(a is not b for a,b in zip(past,self.last))):
            raise ValueError("stale native KV append boundary")
        start=self.position;end=start+k.shape[2]
        if end>self.window:raise ValueError("native KV append overflow")
        self.old_prefix_bytes+=sum(t[:,:,:start].numel()*t.element_size() for t in self.storage)
        self.new_bytes+=k.numel()*k.element_size()+v.numel()*v.element_size()
        self.storage[0][:,:,start:end].copy_(k);self.storage[1][:,:,start:end].copy_(v)
        self.position=end;self.calls+=1
        self.last=tuple(t[:,:,:end] for t in self.storage)
        return self.last
    def receipt(self):
        return dict(calls=self.calls,resets=self.resets,allocations=self.allocations,
            reserved_bytes=self.peak_storage_bytes,appended_bytes=self.new_bytes,
            avoided_prefix_concat_payload_bytes=self.old_prefix_bytes,
            theoretical_copy_count_only=True)

@contextmanager
def attach_native_slab(model,window):
    if model.training or not 1<=window<=model.cfg.block_size:raise ValueError("native slab policy")
    installed=[];owners=[]
    try:
        for b in model.blocks:
            a=b.attn
            if hasattr(a,"_native_kv_append_owner"):raise ValueError("existing append owner")
            owner=NativeKVAppend(window)
            a._native_kv_append_owner=owner;installed.append(a);owners.append(owner)
        yield owners
    finally:
        for a in installed:delattr(a,"_native_kv_append_owner")

def digest_tensor(t):
    x=t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return (str(t.dtype),list(t.shape),hashlib.sha256(x).hexdigest())

def observe_source(out,clock):
    # Expensive diagnostic. Do not compare its elapsed time to ordinary
    # inference; copies all visited source state for exact logical hashes.
    return dict(clock=clock,logits=digest_tensor(out[0]),hidden=digest_tensor(out[1]),
        kv=[[digest_tensor(k),digest_tensor(v)] for k,v in out[3]],
        histories=[digest_tensor(h) for h in out[4]])

@torch.no_grad()
def probe_stream(model,context,budget,eos,kwargs,device,window):
    from scripts.x369_p0_cache_probe import stream_generate
    reference=[];candidate=[]
    base=stream_generate(model,context,budget,eos,kwargs,device,window,True,
        observer=lambda out,clock:reference.append(observe_source(out,clock)))
    with attach_native_slab(model,window) as owners:
        trial=stream_generate(model,context,budget,eos,kwargs,device,window,True,
            observer=lambda out,clock:candidate.append(observe_source(out,clock)))
        stats=[o.receipt() for o in owners]
    equal=reference==candidate and base["ids"]==trial["ids"] and base["stop"]==trial["stop"]
    mismatch=next((i for i,(a,b) in enumerate(zip(reference,candidate)) if a!=b),None)
    if mismatch is None and len(reference)!=len(candidate):mismatch=min(len(reference),len(candidate))
    return dict(reference=base,trial=trial,selected=trial if equal else base,
        all_visited_logical_bytes_equal=equal,first_mismatch_site=mismatch,
        reference_sites=len(reference),trial_sites=len(candidate),native_slab=stats,
        original_source_fallback=not equal,universal_equivalence_certified=False,
        timing_comparison_admitted=False)
