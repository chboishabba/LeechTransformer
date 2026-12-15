"""Matched actual frozen attention consumer assay, same teacher-forced
tokens, native device. Rank proxy not an exact rank certificate.
"""
from contextlib import nullcontext
import math,time
import torch
from models.x369_fibre_attention import attention_mode,moment_feature,state_bytes
from models.x369_fibre_tree import attach_tree
from scripts.x369_geometric_learning import kwargs
from torch.nn import functional as F

@torch.no_grad()
def rank_profile(model):
    rows=[]
    for j,b in enumerate(model.blocks):
        a=b.attn;D=a.qkv.weight.shape[1]
        # Actual stored real-valued matrices, not a claimed exact rank
        # from floating threshold. Gram participation ratio <= rank in reals.
        W=a.qkv.weight[D:].float();G=W.T@W
        tr=G.diagonal().sum();sq=G.square().sum()
        value=float(tr.square()/sq) if float(sq)>0 else 0.
        rows.append(dict(layer=j,source_dimension=D,joint_rows=2*D,joint_gram_participation_ratio=value,
            exact_rank_certified=False))
    return rows

@torch.no_grad()
def assay(model,ids,block,tolerance):
    if model.training or ids.ndim!=2 or ids.shape[0]!=1 or not 3<=ids.shape[1]<=min(model.cfg.block_size,65):
        raise ValueError("bounded matched native attention assay")
    previous=model.cfg.attention_mode;previous_feature=model.cfg.moment_feature;device=ids.device;T=ids.shape[1]-1
    if not 1<=block<T:raise ValueError("fibre block must expose incremental sites")
    ref=None;results={}
    def sync():
        if device.type=="cuda":torch.cuda.synchronize(device)
    try:
        for name,mode,feature in (("kv","kv",previous_feature),("fibre","fibre",previous_feature),("fibre_tree","fibre",previous_feature),("moment369","moment369","369"),("moment_signed2","moment369","signed2")):
            attention_mode(model,mode);moment_feature(model,feature)
            ctx=attach_tree(model,block,tolerance) if name=="fibre_tree" else nullcontext([])
            with ctx as owners:
                p=h=None;logits=[];peak=0
                sync()
                if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
                tic=time.perf_counter()
                for start,end in [(0,block)]+[(i,i+1) for i in range(block,T)]:
                    q=model(ids[:,start:end],use_cache=True,past_key_values=p,past_expert_histories=h,
                        return_expert_histories=True,**kwargs(model))
                    p,h=q[3],q[4];logits.append(q[0]);peak=max(peak,sum(state_bytes(s) for s in p))
                sync();elapsed=time.perf_counter()-tic
                gpu_peak=None if device.type!="cuda" else torch.cuda.max_memory_allocated(device)
                z=torch.cat(logits,1)
                if not bool(torch.isfinite(z).all()):raise ValueError("nonfinite source attention")
                if ref is None:ref=z.clone()
                diff=(z-ref).abs()
                results[name]=dict(seconds=elapsed,tokens_per_second=T/max(elapsed,1e-12),
                    logical_attention_bytes=peak,peak_gpu_bytes=gpu_peak,
                    ce_nats=float(F.cross_entropy(z.flatten(0,1),ids[:,1:].flatten())),
                    max_logit_abs_delta_from_kv=float(diff.max()),
                    matching_top1=int((z.argmax(-1)==ref.argmax(-1)).sum()),
                    target_tokens=T,tree=[o.receipt() for o in owners])
    finally:attention_mode(model,previous);moment_feature(model,previous_feature)
    return dict(results=results,joint_rank_profile=rank_profile(model),same_teacher_forced_tokens=True,
        order_rotated=False,one_pass_timing_includes_tree_diagnostics=True,
        moment_is_different_kernel=True,exact_native_parity_certified=False)
