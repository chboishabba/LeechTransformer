"""Source-attributed bounded algebra for four architecture donors.
Zheng/Sharma, Model Carving arXiv:2611.27962, eqs 1,5,8.
Ponkshe/Je/Taga/Raffel/Jaggi, Search From the Start arXiv:2611.26809.
Nie/Fu/Liu/Hu/Shan, MemOnce arXiv:2611.27973, eqs 5–10.
Heddes/Javanmard/Axiotis/Fu/Bateni/Mirrokni, DCA ICML 2025,
arXiv:2502.06785v2 sec 3, theorem 4.2 and proposition 4.4.
Original Leech-LILA: Anatolii Kornienko, DOI 10.5281/zenodo.18784424.
DASHI extensions below are bounded baselines, not full source reproductions.
"""
import math
import torch
from torch.nn import functional as F


def carving_pressure(end_rate, remaining_fraction, flop_fraction):
    if not all(math.isfinite(x) for x in (end_rate,remaining_fraction,flop_fraction)) or not (
        end_rate>=0 and 0<=remaining_fraction<=1 and 0<=flop_fraction<1):
        raise ValueError("admitted forecast and FLOP shares")
    return end_rate*math.log1p(remaining_fraction*flop_fraction/(1-flop_fraction))


def carving_gate_step(gate, moment, variance, pressure, lr, eps):
    """Eq. 8, separate bias-corrected Adam moments, no weight decay.
    An already removed sublayer remains removed. Forecast supplied by caller.
    """
    if not all(math.isfinite(x) for x in (gate,moment,variance,pressure,lr,eps)) or not (
        gate>=0 and variance>=0 and pressure>=0 and lr>0 and eps>0):
        raise ValueError("gate update domain")
    if gate==0:return 0.
    return max(0.,gate-lr*(moment+pressure/(math.log(20)*gate))/(math.sqrt(variance)+eps))


def grn3(history, static, query):
    """DCA sec 3.1, input stack [...,depth,width]; independent Q/K/V calls.
    ReLU, no softmax. Returns the weighted sum, not projected attention.
    """
    if history.ndim<2 or static.shape!=history.shape[-2:] or query.shape!=(history.shape[-1],):
        raise ValueError("GRN source shapes")
    return (history*(static+F.relu(history@query).unsqueeze(-1))).sum(-2)


def dca_linear_candidates(target, rank):
    """Constructive upper bounds for theorem 4.2 v1/v2, isotropic linear scope.
    Fit SVD of A-I; remove trace or diagonal residual via adjusted skip.
    These are witnesses, NOT global optimal GRN parameter fits.
    """
    if target.ndim!=2 or target.shape[0]!=target.shape[1] or not target.is_floating_point() or not bool(torch.isfinite(target).all()):
        raise ValueError("square real target")
    d=target.shape[0]
    if type(rank)is not int or not 0<=rank<d:raise ValueError("collective rank below width")
    eye=torch.eye(d,device=target.device,dtype=target.dtype)
    u,s,vh=torch.linalg.svd(target-eye,full_matrices=False)
    low=(u[:,:rank]*s[:rank])@vh[:rank]
    delta=target-eye-low
    alpha=delta.trace()/(d-rank)
    # Scalar skip changes the low-rank block on its LEFT singular subspace.
    # For nonsymmetric A the proof uses this projection, not a new SVD.
    projector=u[:,:rank]@u[:,:rank].T
    # Optimize along I-P: inner product trace(delta), because P delta=0.
    scalar=eye+low+alpha*(eye-projector)
    diag=eye+low+torch.diag(delta.diag())
    e=lambda x:(target-x).square().sum()
    return dict(resnet=eye+low,grn1=scalar,grn2=diag if bool(e(diag)<=e(scalar)) else scalar,
                resnet_error=e(eye+low),grn1_error=e(scalar),
                grn2_error=torch.minimum(e(diag),e(scalar)),
                scalar_gain=delta.trace().square()/(d-rank),
                diagonal_gain=delta.diag().square().sum())


def search_native_ce(logits, tokens, supervised):
    """Already tokenized causal augmented document.
    supervised marks document/query tokens incl query delimiters; response
    delimiters and text remain in context but are not prediction targets.
    Native SLR is external authority; this function adds no semantics.
    """
    if (tokens.ndim!=2 or logits.ndim!=3 or logits.shape[:2]!=tokens.shape
        or tokens.dtype!=torch.long or supervised.shape!=tokens.shape or supervised.dtype!=torch.bool
        or logits.device!=tokens.device or supervised.device!=tokens.device):
        raise ValueError("causal sequence and target mask")
    labels=tokens[:,1:].masked_fill(~supervised[:,1:],-100)
    if not bool(supervised[:,1:].any()):raise ValueError("no supervised targets")
    return F.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]),labels.reshape(-1),ignore_index=-100)


def tail_memory(segments, ratio):
    """MemOnce Eq.6, explicit per-segment rounding; no cross-segment state claim."""
    if type(ratio)is not int or ratio<1 or not segments:raise ValueError("memory ratio")
    d=segments[0].shape[-1]
    if any(x.ndim!=2 or x.shape[1]!=d or len(x)<ratio or len(x)%ratio for x in segments):
        raise ValueError("equal width and positive divisible segment lengths")
    return torch.cat([x[-(len(x)//ratio):] for x in segments],0)


def shared_memory_attention(query,memory,wk,wv,visible,*,scale):
    """DASHI linear, bias-free special case of MemOnce layer decode.
    Consume shared memory directly, no dense K/V materialization.
    q:[T,H], memory:[N,D], wk:[H,D], wv:[V,D], mask:[T,N].
    Original MemOnce uses layer-specific MLPs: nonlinear decoder needs
    a different factorization. Reuse algebra of x369_fibre_attention.
    """
    if (query.ndim!=2 or memory.ndim!=2 or wk.shape!=(query.shape[1],memory.shape[1])
        or wv.ndim!=2 or wv.shape[1]!=memory.shape[1] or visible.shape!=(len(query),len(memory))
        or visible.dtype!=torch.bool or not bool(visible.any(-1).all()) or not math.isfinite(scale) or scale<=0):
        raise ValueError("linear memory consumer layout")
    score=((query@wk)@memory.T*scale).masked_fill(~visible,-torch.inf)
    return (score.softmax(-1)@memory)@wv.T


@torch.no_grad()
def merge_identical_neurons(in_weight,in_bias,out_weight):
    """Exact real-algebra duplicate unit collapse for elementwise activation.
    No tolerance merge. Same activation, identical incoming row AND bias.
    Sum outgoing columns; actual floating reduction order changes.
    Does not cover SwiGLU pairs, normalization or recurrent hidden units.
    """
    if (in_weight.ndim!=2 or out_weight.ndim!=2 or out_weight.shape[1]!=len(in_weight)
        or (in_bias is not None and in_bias.shape!=(len(in_weight),))
        or not bool(torch.isfinite(in_weight).all() and torch.isfinite(out_weight).all())
        or (in_bias is not None and not bool(torch.isfinite(in_bias).all()))):
        raise ValueError("finite elementwise MLP")
    rows=in_weight if in_bias is None else torch.cat((in_weight,in_bias[:,None]),1)
    unique,index=torch.unique(rows,dim=0,return_inverse=True)
    out=torch.zeros((out_weight.shape[0],len(unique)),device=out_weight.device,dtype=out_weight.dtype)
    # Avoid nondeterministic GPU scatter; explicit fixed order sums.
    for j in range(len(unique)):out[:,j]=out_weight[:,index==j].sum(1)
    return unique[:,:in_weight.shape[1]],None if in_bias is None else unique[:,-1],out,index


def memory_budget(gib, *, reserve_bytes, resident_weight_bytes, active_state_bytes,
                  workspace_bytes, runtime_bytes, residual_bytes=0):
    """Capacity is bytes, not active parameter count. One address space.
    Inputs measured or conservatively bounded, never inferred from bitwidth.
    """
    amounts=(reserve_bytes,resident_weight_bytes,active_state_bytes,workspace_bytes,runtime_bytes,residual_bytes)
    if type(gib)is not int or gib<1 or any(type(x)is not int or x<0 for x in amounts):
        raise ValueError("integer byte budget")
    capacity=gib*2**30
    total=sum(amounts)
    return dict(capacity_bytes=capacity,charged_bytes=total,headroom_bytes=capacity-total,
                fits=total<=capacity)


def packed_parameter_ceiling(gib,reserve_bytes,bits):
    """Ideal bit-packed weight-only ceiling, excludes format overhead."""
    if type(gib)is not int or gib<1 or type(reserve_bytes)is not int or not 0<=reserve_bytes<=gib*2**30 or type(bits)is not int or bits<1:
        raise ValueError("ideal packing budget")
    return (gib*2**30-reserve_bytes)*8//bits
