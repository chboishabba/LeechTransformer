"""Original R4 fitted-edge path acquisition, not a replacement learner.
Original Leech-LILA: Anatolii Kornienko; DASHI packed path extension.
"""
import math
from fractions import Fraction
from models.x369_radix_route import radix_path

def encode_values(values, negative_zero=()):
    values=tuple(Fraction(v) for v in values)
    zeros=tuple(negative_zero)
    if not values or any(v.denominator & (v.denominator-1) for v in values):
        raise ValueError("finite dyadic source required")
    if tuple(sorted(set(zeros)))!=zeros or any(type(i) is not int or not 0<=i<len(values) or values[i] for i in zeros):
        raise ValueError("invalid signed-zero positions")
    den=max(v.denominator for v in values)
    return dict(width=len(values),denominator=den,planes=radix_path(tuple(int(v*den) for v in values)),negative_zero=zeros)

def decode_values(packet):
    n=packet["width"]; den=packet["denominator"]; planes=packet["planes"]
    if type(n) is not int or n<1 or type(den) is not int or den<1 or den & (den-1) or not planes:
        raise ValueError("invalid packed path dimensions")
    nums=[0]*n
    for digit in reversed(planes):
        if len(digit)!=(n+31)//32: raise ValueError("packed path width")
        for j,(s,p) in enumerate(digit):
            limit=(1<<min(32,n-32*j))-1
            if type(s) is not int or type(p) is not int or not 0<=s<=limit or not 0<=p<=limit or p & ~s:
                raise ValueError("invalid support/positive mask")
            for k in range(min(32,n-32*j)):
                i=32*j+k
                nums[i]=3*nums[i]+2*((p>>k)&1)-((s>>k)&1)
    values=tuple(Fraction(v,den) for v in nums)
    zeros=tuple(packet["negative_zero"])
    canonical=encode_values(values,zeros)
    if canonical["denominator"]!=den or canonical["planes"]!=tuple(tuple(tuple(w) for w in d) for d in planes):
        raise ValueError("noncanonical path")
    return values,zeros

def tensor_path(t):
    import torch
    from scripts.x369_r4_execution_device import bitwise_equal
    if t.dtype not in (torch.float32,torch.float64) or not bool(torch.isfinite(t).all()):
        raise ValueError("finite float32/64 source tensor required")
    xs=t.detach().cpu().reshape(-1).tolist()
    packet=encode_values(xs,tuple(i for i,v in enumerate(xs) if v==0 and math.copysign(1,v)<0))
    packet.update(shape=tuple(t.shape),dtype=str(t.dtype).split(".")[-1])
    if not bitwise_equal(t,reopen_tensor(packet)):
        raise RuntimeError("source path byte roundtrip failed")
    return packet

def reopen_tensor(packet):
    import torch
    dt={"float32":torch.float32,"float64":torch.float64}[packet["dtype"]]
    shape=tuple(packet["shape"])
    if any(type(v) is not int or v<1 for v in shape) or math.prod(shape)!=packet["width"]:
        raise ValueError("source tensor shape")
    values,zeros=decode_values(packet)
    v=[float(x) for x in values]
    for i in zeros:v[i]=-0.0
    t=torch.tensor(v,dtype=dt).reshape(shape)
    actual=t.reshape(-1).tolist()
    if any(not math.isfinite(x) or Fraction(x)!=y for x,y in zip(actual,values)):
        raise ValueError("path not exactly representable in source dtype")
    return t

def acquire_edge(model,x,h):
    """Observe actual selected and aggregate ports. Reject divergent replay."""
    import torch
    from scripts.observe_x369_r4_original_topk import source_selected_with_logits
    from scripts.probe_x369_r4_kink_checkpoint import strict_source_order_margin,gather_history
    from scripts.x369_r4_execution_device import bitwise_equal
    if model.training or x.shape!=(1,model.d_model) or h.shape!=(1,model.num_experts,model.d_model):
        raise ValueError("single original evaluation row required")
    def same(a,b):
        if not bitwise_equal(a,b): raise RuntimeError("original selected/source byte replay mismatch")
    with torch.no_grad():
        ids,w,logits=source_selected_with_logits(model,x,h)
        margin=strict_source_order_margin(logits,ids)[0]
        y,n,actual_ids,s,actual_w=model.step(x,h,train_sign=False)
        same(ids,actual_ids); same(w,actual_w)
        for a,b in zip((y,n,ids,s,w),model.step(x,h,train_sign=False)):same(a,b)
        old=gather_history(h,ids)
        ports,updated,signs=model.execute_selected(x,ids,old,selected_weights=None,train_sign=False)
        mixed,updated2,signs2=model.execute_selected(x,ids,old,selected_weights=w,train_sign=False)
        same(mixed,y);same(signs,s);same(signs2,s);same(updated,updated2)
        for slot,e in enumerate(ids[0].tolist()):same(updated[:,slot],n[:,e])
        inactive=tuple(e for e in range(model.num_experts) if e not in ids[0].tolist())
        for e in inactive:same(h[:,e],n[:,e])
    fields=dict(x=x,history=h,logits=logits,weights=w,signs=s,output=y,next_history=n,
                selected_history=old,selected_output=ports,selected_next_history=updated)
    return dict(ids=tuple(ids[0].tolist()),inactive=inactive,strict_source_margin=margin,
                paths={k:tensor_path(v) for k,v in fields.items()})

def observed_port(edge,slot,x,history,orientation):
    """Finite receipt lookup only; no interpolation or invented source cell."""
    p=edge["paths"]
    if type(slot) is not int or not 0<=slot<len(edge["ids"]):raise ValueError("unknown selected slot")
    from scripts.x369_r4_execution_device import bitwise_equal
    if not all(bitwise_equal(a,b) for a,b in ((x,reopen_tensor(p["x"])),
        (history,reopen_tensor(p["selected_history"])[:,slot]),
        (orientation,reopen_tensor(p["signs"])[:,slot]))):
        raise ValueError("unobserved selected port")
    return (reopen_tensor(p["selected_output"])[:,slot],reopen_tensor(p["selected_next_history"])[:,slot])
