"""Budget actual resident model inventory and select measured deployment tiers.
No parameter-to-VRAM promotion. Original Leech-LILA Kornienko; DASHI extension.
"""
import torch
from scripts.x369_architecture_donors import memory_budget

TIERS=(4,8,12,16,24,32,48,64)


def resident_inventory(model):
    """Count all unique backing storages for parameters and buffers.
    Tied weights count once; a view charges the entire resident storage.
    Not allocator/workspace/optimizer overhead or other process VRAM.
    """
    seen=set();by_device={}
    for t in list(model.parameters())+list(model.buffers()):
        if t.device.type=="meta" or t.layout!=torch.strided:
            raise ValueError("real strided resident tensors required")
        s=t.untyped_storage()
        ident=(str(t.device),s.data_ptr(),s.nbytes())
        if ident not in seen:
            seen.add(ident)
            by_device[str(t.device)]=by_device.get(str(t.device),0)+s.nbytes()
    return dict(resident_bytes_by_device=by_device,
                unique_parameter_elements=sum(p.numel() for p in model.parameters()))


def tier_frontier(candidates,tiers=TIERS):
    """Select from comparable measured candidates; no universal optimum.
    A candidate is a complete standalone model/precision/context artifact,
    not an adapter rank. Bytes are independently charged per GPU and host.
    Require same evaluation identity, context and device/runtime scope.
    """
    if not candidates:raise ValueError("no candidates")
    first=candidates[0]
    ids=set()
    keys=("reserve_bytes","resident_weight_bytes","active_state_bytes",
          "workspace_bytes","runtime_bytes","residual_bytes")
    for c in candidates:
        if c["id"] in ids or any(c[k]!=first[k] for k in ("evaluation","context_tokens","runtime","host_cap_gib")):
            raise ValueError("matched comparison and unique identity")
        if c["teacher_free"] is not True or c["measured"] is not True:
            raise ValueError("standalone measured candidates only")
        if type(c["context_tokens"]) is not int or c["context_tokens"]<1 or type(c["correct"]) is not int or type(c["demands"]) is not int or not 0<=c["correct"]<=c["demands"] or c["demands"]!=first["demands"] or c["demands"]<=0:
            raise ValueError("common finite cohort")
        import math
        if not math.isfinite(c["tokens_per_second"]) or c["tokens_per_second"]<=0:
            raise ValueError("measured speed")
        for k in ("gpu","host"):
            if set(c[k])!=set(keys):raise ValueError("complete address space charges")
        ids.add(c["id"])
    result=[]
    for tier in tiers:
        fits=[]
        for c in candidates:
            gpu=memory_budget(tier,**c["gpu"])
            host=memory_budget(c["host_cap_gib"],**c["host"])
            if gpu["fits"] and host["fits"]:fits.append(c)
        # Pareto on accuracy and decode speed; ties retain distinct models.
        frontier=[c["id"] for c in fits if not any(
            d["correct"]>=c["correct"] and d["tokens_per_second"]>=c["tokens_per_second"]
            and (d["correct"]>c["correct"] or d["tokens_per_second"]>c["tokens_per_second"])
            for d in fits)]
        result.append(dict(gpu_gib=tier,admitted=[c["id"] for c in fits],pareto=frontier))
    return result
