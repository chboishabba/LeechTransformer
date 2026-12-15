"""Exact C3 coordinate projection of historical effective affine operators.

Original Leech-LILA: Anatolii Kornienko; DASHI extension.
The action on hidden coordinate triads is a declared candidate, not a
learned chart or nonlinear recurrence conjugacy. Output labels for the
readout use the original independent class-permutation owner.
"""
from fractions import Fraction as Q
import torch

def require(ok,msg):
    if not ok: raise ValueError(msg)

def triad_perm(n):
    require(type(n) is int and n>0 and n%3==0,"complete triads")
    return tuple(3*(i//3)+(i+1)%3 for i in range(n))

def check_perm(p,n):
    p=tuple(p)
    require(sorted(p)==list(range(n)) and all(p[p[p[i]]]==i for i in range(n)),
            "C3 permutation")
    return p

def affine_split(W,b,pout,pin):
    """Exact rational stored-value projection and relative-input-phase control.

    P(W) = (W + G W + G^2 W)/3 with G acting on BOTH coordinate
    indices. For bias use only the output action. Rotate the complement
    on its input index alone: this commutes with G, preserves its norm
    and stays in ker(P). Bias complement remains unchanged in this null.
    """
    n,m=len(W),len(W[0])
    require(n>0 and m>0 and all(len(row)==m for row in W),"matrix shape")
    p=check_perm(pout,n);q=check_perm(pin,m)
    W=[[Q(x) for x in row] for row in W]
    E=[[(W[i][j]+W[p[i]][q[j]]+W[p[p[i]]][q[q[j]]])/3
        for j in range(m)] for i in range(n)]
    R=[[W[i][j]-E[i][j] for j in range(m)] for i in range(n)]
    N=[[R[i][q[j]] for j in range(m)] for i in range(n)]
    require(all(E[i][j]==E[p[i]][q[j]] for i in range(n) for j in range(m)),
            "projection invariance")
    require(all(A[i][j]+A[p[i]][q[j]]+A[p[p[i]]][q[q[j]]]==0
                for A in (R,N) for i in range(n) for j in range(m)),"complement")
    def dot(A,B):
        return sum(x*y for a,c in zip(A,B) for x,y in zip(a,c))
    require(dot(E,R)==dot(E,N)==0 and dot(R,R)==dot(N,N),"orthogonal null")
    C=[[E[i][j]+N[i][j] for j in range(m)] for i in range(n)]
    if b is None: B=BE=BR=None
    else:
        require(len(b)==n,"bias shape")
        B=list(map(Q,b));BE=[(B[i]+B[p[i]]+B[p[p[i]]])/3 for i in range(n)]
        BR=[x-y for x,y in zip(B,BE)]
        require(all(BE[i]==BE[p[i]] and BR[i]+BR[p[i]]+BR[p[p[i]]]==0
                    for i in range(n)),"bias projection")
    report=dict(weight_energy=str(dot(W,W)),equivariant_energy=str(dot(E,E)),
        residual_energy=str(dot(R,R)),phase_null_energy=str(dot(N,N)),
        null_displacement_energy=str(dot([[N[i][j]-R[i][j] for j in range(m)] for i in range(n)],
                                         [[N[i][j]-R[i][j] for j in range(m)] for i in range(n)])),
        null_degenerate=N==R,bias_residual_energy=None if BR is None else str(sum(x*x for x in BR)),
        exact_stored_value=True)
    return {"full":(W,B),"equivariant":(E,BE),"residual":(R,BR),
            "relative_phase":(C,B)},report

def source_affines(model):
    from scripts.x369_source_geometry import label_permutations
    from scripts.train_x369_ordered_action import HEADS
    from models.geometric_reflection_fibre import GROUP
    g=GROUP.index((1,0,0))
    label=[];offset=0
    for p,n in zip(label_permutations()[g],HEADS):
        label.extend(offset+i for i in p);offset+=n
    for name,layer in model.named_modules():
        if not isinstance(layer,torch.nn.Linear):continue
        if name.startswith("history.source.experts."):kind="experts"
        elif name.startswith("history.source.transitions."):kind="transitions"
        elif name=="readout":kind="readout"
        else:continue
        pin=triad_perm(layer.in_features)
        pout=tuple(label) if kind=="readout" else triad_perm(layer.out_features)
        yield name,kind,layer,pout,pin

@torch.no_grad()
def edit(model,scope,arm):
    require(scope in {"experts","transitions","readout","joint"} and
            arm in {"full","equivariant","residual","relative_phase"},"edit scope")
    report={}
    for name,kind,layer,pout,pin in source_affines(model):
        if scope!="joint" and scope!=kind:continue
        w=layer.weight.detach().cpu()
        b=None if layer.bias is None else layer.bias.detach().cpu()
        require(bool(torch.isfinite(w).all()) and (b is None or bool(torch.isfinite(b).all())),"finite affine")
        arms,receipt=affine_split(w.tolist(),None if b is None else b.tolist(),pout,pin)
        target,tb=arms[arm]
        def cast(values,ref):
            return torch.tensor((
                [[float(v) for v in row] for row in values] if ref.ndim==2
                else [float(v) for v in values]),dtype=ref.dtype,device=ref.device)
        # Full control uses the untouched bytes, including signed zero.
        if arm!="full":
            layer.weight.copy_(cast(target,layer.weight))
            if tb is not None:layer.bias.copy_(cast(tb,layer.bias))
        realised=layer.weight.detach().cpu().tolist()
        receipt["max_native_weight_cast_error"]=max(float(abs(Q(x)-y)) for row,t in zip(realised,target)
                                                       for x,y in zip(row,t))
        if tb is not None:
            receipt["max_native_bias_cast_error"]=max(float(abs(Q(x)-y)) for x,y in
                zip(layer.bias.detach().cpu().tolist(),tb))
        report[name]=receipt
    require(bool(report),"no eligible affine operators")
    return report


@torch.no_grad()
def compensate_base(layer,target):
    """Retain frame, quantized coefficients and their trainable coordinates.
    Only the frozen dense base changes. The native sum can round differently
    from target, so return its actual error instead of promising exactness.
    """
    require(not layer.training and target.shape==layer.base.shape,"eval/base shape")
    delta=layer.delta()
    layer.base.copy_(target-delta)
    realised=layer.base+layer.delta()
    require(bool(torch.isfinite(realised).all()),"nonfinite base compensation")
    return float((realised.double()-target.double()).abs().max())

@torch.no_grad()
def install_trainable(model,scope,arm):
    """Use the original FairResidualLinear parameterization, not a new dense
    trainable architecture. Bias/readout edits are real parameter edits;
    expert/transition effective edits shift frozen base with coefficients
    and frames unchanged. This is an initialization intervention, not
    optimizer-state transport or a proof of matching nonlinear functions.
    """
    from models.geometric_fair_residual import FairResidualLinear
    from scripts.x369_translate_paired_checkpoint import effective_dense
    model.eval()
    target,_=effective_dense(model)
    report=edit(target,scope,arm)
    for name,info in report.items():
        src=model.get_submodule(name);dst=target.get_submodule(name)
        if type(src) is FairResidualLinear:
            info["native_effective_install_error"]=compensate_base(src,dst.weight)
            info["coefficients_retained"]=True
        elif isinstance(src,torch.nn.Linear):
            src.weight.copy_(dst.weight)
            info["native_effective_install_error"]=0.
            info["coefficients_retained"]=False
        else:raise ValueError("unsupported original affine")
        if src.bias is not None:src.bias.copy_(dst.bias)
    return report
