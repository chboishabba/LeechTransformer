"""Original source observations transported across isolated runtime lifetimes.
No CPU forward or proposal arithmetic. Comparisons use the original gates.
"""
import hashlib,os
from pathlib import Path
import numpy as np
import torch
from scripts.x369_queue_transition import require,sha

ATOL=5e-4
RTOL=2e-3

def array(t):
    return t.detach().cpu().contiguous().numpy().copy()

def input_identity(problem,rows):
    x,y,*_=problem
    return dict(rows=[int(v) for v in rows],
        x_sha256=hashlib.sha256(array(x).tobytes()).hexdigest(),
        y_sha256=hashlib.sha256(array(y).tobytes()).hexdigest(),
        shape=list(x.shape),dtype=str(x.dtype))

@torch.no_grad()
def source_reference(m,problem):
    from scripts.x369_geometric_learning import kwargs,loss,head_credit
    from scripts.x369_spv_learning import source_observe
    x,y,*_=problem;rows=[];hooks=[]
    modes=[getattr(b.moe,"_fixed_executor","source") for b in m.blocks]
    for b in m.blocks:
        b.moe._fixed_executor="source"
        hooks.append(b.moe.register_forward_hook(lambda _,a,out:rows.append(tuple(v.detach() for v in out))))
    try:
        z,h,_,_,hist=m(x,return_expert_histories=True,**kwargs(m))
        obj,ce,n=loss(m,h,z,y,None)
        g=head_credit(m,h,y,None,proposal_only=True)
        require(len(rows)==len(hist)==len(m.blocks),"literal full source coverage")
        values=dict(logits=array(z),hidden=array(h),ce=array(ce),objective=array(obj),
                    head_credit=array(g),targets=np.array(n,dtype=np.int64))
        for j,row in enumerate(rows):
            for key,t in (("history",hist[j]),("ids",row[2]),("signs",row[3]),("mixture",row[4])):
                values[f"{key}_{j}"]=array(t)
    finally:
        for hook in hooks:hook.remove()
        for b,mode in zip(m.blocks,modes):b.moe._fixed_executor=mode
    fixed,routes=source_observe(m,problem,retained={})
    values.update(fixed_objective=array(fixed[0]),fixed_ce=array(fixed[1]),
                  fixed_targets=np.array(fixed[2],dtype=np.int64))
    require(len(routes)==len(m.blocks),"registered fixed source coverage")
    for j,(ids,signs) in enumerate(routes):
        values[f"fixed_ids_{j}"]=ids.copy();values[f"fixed_signs_{j}"]=signs.copy()
    torch.cuda.synchronize(x.device)
    return values

def save_reference(path,values):
    # Local numeric evidence only, never committed to the repo.
    with Path(path).open("xb") as f:
        np.savez(f,**values);f.flush();os.fsync(f.fileno())
    fd=os.open(Path(path).parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    return dict(sha256=sha(path),bytes=Path(path).stat().st_size,arrays=len(values))

def load_reference(path,receipt):
    require(Path(path).stat().st_size==receipt["bytes"] and sha(path)==receipt["sha256"],
            "exact source witness payload")
    with np.load(path,allow_pickle=False) as z:
        values={n:z[n] for n in z.files}
    require(len(values)==receipt["arrays"],"source witness array count")
    return values

def compare_reference(ref,native,credit,observations,*,observation_contract=None):
    from scripts.x369_spv_learning import matches,mismatch_details
    from models.x369_signed_port_observation import SCHEMA,layer,receipt
    require(observation_contract is None or observation_contract==SCHEMA,"explicit observation contract")
    transport=observation_contract==SCHEMA
    o=native["readout"];errors={};failures=[];witnesses=[];port_error=None
    def compare(name,a,b):
        a=np.asarray(a);b=np.asarray(b)
        require(a.size==b.size,"source witness extent "+name)
        # Comparison only. Preserve original dtype and original tolerances.
        x=torch.from_numpy(a.copy());y=torch.from_numpy(b.astype(a.dtype,copy=False).reshape(a.shape).copy())
        try:torch.testing.assert_close(x,y,atol=ATOL,rtol=RTOL,equal_nan=False,msg=name)
        except AssertionError:failures.append(name)
        delta=float((x-y).abs().max())
        errors[name]=delta if np.isfinite(delta) else None
    compare("logits",ref["logits"],o["logits"]);compare("hidden",ref["hidden"],o["hidden"])
    compare("ce",ref["ce"],native["ce"]);compare("objective",ref["objective"],native["objective"])
    compare("head_credit",ref["head_credit"],array(credit))
    require(int(ref["targets"])==native["targets"],"actual target coverage")
    route_ids=True;signs=True;fixed=[]
    for j,(hn,on,k) in enumerate(observations):
        v=o[on];a=v[...,:k].astype(np.int64);b=v[...,k:2*k].copy().view(np.float32)
        if not np.array_equal(a,ref[f"ids_{j}"]):route_ids=False
        if not np.array_equal(b,ref[f"signs_{j}"]):signs=False
        compare(f"history_{j}",ref[f"history_{j}"],o[hn])
        weights=v[...,2*k:3*k].copy().view(np.float32)
        if transport:
            try:
                aligned,witness=layer(ref[f"ids_{j}"],ref[f"signs_{j}"],ref[f"mixture_{j}"],
                    a,b,weights,allow_transport=True)
                witnesses.append(witness)
                compare(f"mixture_{j}",ref[f"mixture_{j}"],aligned)
            except ValueError as exc:
                port_error=str(exc);failures.append(f"signed_ports_{j}")
        else:compare(f"mixture_{j}",ref[f"mixture_{j}"],weights)
        fixed.append((ref[f"fixed_ids_{j}"],ref[f"fixed_signs_{j}"]))
    src=(float(ref["fixed_objective"]),float(ref["fixed_ce"]),int(ref["fixed_targets"]))
    fixed_ok=matches(src,fixed,native)
    port=None
    if transport and port_error is None and fixed_ok:
        try:port=receipt(witnesses,fixed,allow_transport=True)
        except ValueError as exc:port_error=str(exc)
    return dict(passed=not failures and fixed_ok and (port is not None if transport else route_ids and signs),
                raw_ordered_gate_passed=route_ids and signs,observation_contract=observation_contract,
                literal_signed_port_observation=port,port_refusal=port_error,
                route_ids_exact=route_ids,signs_exact=signs,registered_source_guard_verified=fixed_ok,
                max_abs=errors,failed_numeric_fields=failures,atol=ATOL,rtol=RTOL,
                mismatch=None if fixed_ok else mismatch_details(src,fixed,native))
