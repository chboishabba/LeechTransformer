"""Actual C3² translation / E8 Weyl intertwiner for source 384 charts.

Classical finite Fourier / E8 A2 root subsystems; original Leech-LILA
Kornienko; reuse DASHI original torus, first-Tits, zeta and E8 owners.
This is an ambient orthogonal representation, not an assertion that
arbitrary learned layers or the original Leech glue preserve it.
"""
from itertools import product
import math
import torch
from models.punctured_nine_wave_prior import (SITES,FREQUENCY_PAIRS,
    real_fourier9_basis,translate_wave8,nine_to_wave_and_centre,wave_and_centre_to_nine,
    pair_wave_router_features)
from models.e8_root_prior import e8_roots,e8_router_invariants
from scripts.x369_route_geometry384 import lanes,reopen_lanes,metric_chart,metric_reopen
from models.trialectic_wave_prior import rotate3,wave3,unwave3

# Doubled actual E8 roots, four mutually orthogonal A2 planes.
# Deterministically chosen from original root enumeration.
A2_ROOT_PAIRS=(
 ((-2,-2,0,0,0,0,0,0),(2,0,-2,0,0,0,0,0)),
 ((0,0,0,-2,-2,0,0,0),(0,0,0,2,0,-2,0,0)),
 ((0,0,0,0,0,0,-2,-2),(-1,1,-1,-1,1,-1,1,1)),
 ((0,0,0,0,0,0,-2,2),(-1,1,-1,1,-1,1,1,-1)),
)

def root_pairs(ref):
    return ref.new_tensor(A2_ROOT_PAIRS)/2

def a2_frame(ref):
    roots=root_pairs(ref);a,b=roots.unbind(1)
    # Columns are the orthonormal oriented bases of four A2 planes.
    return torch.stack((a/math.sqrt(2),(a+2*b)/math.sqrt(6)),dim=1).reshape(8,8).T

def to_e8(waves):
    if waves.shape[-1]!=8:raise ValueError("four Fourier pairs")
    return waves@a2_frame(waves).T

def from_e8(x):
    if x.shape[-1]!=8:raise ValueError("E8 rank eight")
    return x@a2_frame(x)

def weyl_translation(x,shift):
    """Actual E8 reflections, not a renamed arbitrary rotation.
    Product S_a S_b is +120 degrees in the selected oriented plane.
    Row application therefore reflects in b first, then a.
    """
    if x.shape[-1]!=8 or len(shift)!=2 or not all(type(v) is int for v in shift):
        raise ValueError("E8 translation domain")
    roots=root_pairs(x);out=x
    for i,(k,l) in enumerate(FREQUENCY_PAIRS):
        for _ in range((k*shift[0]+l*shift[1])%3):
            for v in (roots[i,1],roots[i,0]):
                out=out-(out*v).sum(-1,keepdim=True)*v
    return out

def shift_indices(shift):
    # Active site translation: moved[x] = original[x-shift].
    # For the +sin Fourier basis this gives +phase in translate_wave8.
    return [next(j for j,(u,v) in enumerate(SITES)
        if (u-x+shift[0])%3==0 and (v-y+shift[1])%3==0) for x,y in SITES]

def full_sheet_translate(sheet,shift):
    if sheet.shape[-1]!=9:raise ValueError("completed nine sheet")
    return sheet[...,shift_indices(shift)]

def pointed_translate(offsets,centre,shift):
    """The moving spatial centre is carried separately, never guessed."""
    if offsets.shape[-1]!=8 or centre.shape!=offsets.shape[:-1]+(1,):
        raise ValueError("pointed eight plus centre")
    full=torch.cat((centre,offsets+centre),-1)
    moved=full_sheet_translate(full,shift)
    return moved[...,1:]-moved[...,:1],moved[...,:1]

def encode_completed(sheet):
    """Eight nonconstant orthogonal coefficients plus actual DC."""
    if sheet.shape[-1]!=9:raise ValueError("completed nine sheet")
    B=real_fourier9_basis(device=sheet.device,dtype=sheet.dtype)
    return sheet@B,sheet.mean(-1,keepdim=True)

def decode_completed(waves,mean):
    if waves.shape[-1]!=8 or mean.shape!=waves.shape[:-1]+(1,):
        raise ValueError("waves plus independent mean")
    B=real_fourier9_basis(device=waves.device,dtype=waves.dtype)
    return waves@B.T+mean

def native_to_e8(x):
    return to_e8(metric_chart(x).reshape(*x.shape[:-1],-1,3,8))

def e8_to_native(z):
    if z.shape[-2:]!=(3,8):raise ValueError("3 E8 lanes per block")
    w=from_e8(z).reshape(*z.shape[:-3],-1)
    return metric_reopen(w)

def native_translate(x,shift):
    """Transport full torus action onto actual native Euclidean carrier."""
    w=metric_chart(x).reshape(*x.shape[:-1],-1,3,8)
    return metric_reopen(translate_wave8(w,shift).reshape(x.shape))

def native_e8_translate(x,shift):
    return e8_to_native(weyl_translation(native_to_e8(x),shift))

def native_torus_features(x,h):
    """Actual consumer in transported Euclidean wave chart.
    Shared unary + dot/wedge owner; not the old C2/C3 full router.
    """
    if x.shape!=h.shape:raise ValueError("paired state")
    return pair_wave_router_features(metric_chart(x),metric_chart(h),compact=True)

def native_e8_features(x,h):
    """Actual existing E8 root consumer on the same transported chart."""
    a=native_to_e8(x).reshape(x.shape)
    b=native_to_e8(h).reshape(h.shape)
    return e8_router_invariants(a,b)

def audit(device="cpu",dtype=torch.float64):
    ref=torch.zeros(8,device=device,dtype=dtype)
    R=e8_roots(device=device,dtype=dtype)
    roots=root_pairs(ref).reshape(8,8)
    for v in roots:
        if not bool((R==v).all(-1).any()):raise AssertionError("root membership")
    g=torch.Generator(device="cpu").manual_seed(369)
    x=torch.randn(2,384,generator=g,dtype=dtype).to(device)
    h=torch.randn(2,384,generator=g,dtype=dtype).to(device)
    sheet=torch.randn(2,16,3,9,generator=g,dtype=dtype).to(device)
    z,m=encode_completed(sheet)
    def err(a,b):return float((a-b).abs().max())
    errors=dict(full_roundtrip=err(decode_completed(z,m),sheet),
        e8_roundtrip=err(e8_to_native(native_to_e8(x)),x))
    counts=dict(translation=0,composition=0,root_images=0)
    shifts=list(product(range(3),repeat=2))
    for t in shifts:
        moved=full_sheet_translate(sheet,t);w,mean=encode_completed(moved)
        a=native_translate(x,t)
        for k,e in [
            ("fourier_square",err(w,translate_wave8(z,t))),
            ("dc_retention",err(mean,m)),
            ("native_e8_square",err(a,native_e8_translate(x,t))),
            ("channel_cycle_commute",err(native_translate(rotate3(x),t),rotate3(a))),
            ("native_norm",err(a.norm(dim=-1),x.norm(dim=-1))),
            ("torus_consumer",err(native_torus_features(a,native_translate(h,t)),native_torus_features(x,h))),
            ("e8_consumer",err(native_e8_features(a,native_translate(h,t)),native_e8_features(x,h)))]:
            errors[k]=max(errors.get(k,0.),e)
        off=sheet[...,1:]-sheet[...,:1]
        d,c=pointed_translate(off,sheet[...,:1],t)
        errors["pointed_square"]=max(errors.get("pointed_square",0.),err(torch.cat((c,d+c),-1),moved))
        M=weyl_translation(R,t)
        # Root coordinates are half integers; exact dyadic arithmetic.
        if not bool((M[:,None,:]==R[None,:,:]).all(-1).any(-1).all()):
            raise AssertionError("Weyl root closure")
        counts["root_images"]+=len(R);counts["translation"]+=1
        for u in shifts:
            v=((t[0]+u[0])%3,(t[1]+u[1])%3)
            errors["composition"]=max(errors.get("composition",0.),
                err(native_translate(a,u),native_translate(x,v)))
            counts["composition"]+=1
    return dict(errors=errors,counts=counts,actual_model_equivariance=False,
        root_system_action=True,zero_frequency_modes=48,nonconstant_dimensions=384,
        completed_dimensions=432)


def transported_score(features,weight):
    """Conjugate existing learned linear score, not an invariant score
    under changing features alone. Native Euclidean metric chart is
    orthogonal, so transform both covector and vector by the same Q.
    """
    if features.shape[-1]!=weight.shape[-1]:raise ValueError("score width")
    f=native_to_e8(features).reshape(features.shape)
    w=native_to_e8(weight).reshape(weight.shape)
    return torch.nn.functional.linear(f,w)

@torch.no_grad()
def transported_source_step(core,x_e8,h_e8):
    """Full actual learned selected-history consumer in new coordinates.
    Reopen source activations/histories, use the original executor
    (including sign, topk, weights), and transport output and next
    histories. No quotient is substituted for expert payload.
    Coordinate conjugacy is not learned equivariance under a group.
    """
    if core.training:raise ValueError("frozen source consumer")
    x=e8_to_native(x_e8);h=e8_to_native(h_e8)
    y,next_h,ids,signs,w=core.step(x,h,train_sign=False)
    return native_to_e8(y),native_to_e8(next_h),ids,signs,w

@torch.no_grad()
def source_consumer_probe(core,x,h):
    """Observed native replay for actual learned source consumer."""
    if core.training:raise ValueError("eval source")
    y,next_h,ids,signs,w=core.step(x,h,train_sign=False)
    yy,hh,ii,ss,ww=transported_source_step(core,native_to_e8(x),native_to_e8(h))
    return dict(ordered_ids_equal=torch.equal(ids,ii),signs_equal=torch.equal(signs,ss),
        mixture_max_error=float((w-ww).abs().max()),
        output_max_error=float((y-e8_to_native(yy)).abs().max()),
        history_max_error=float((next_h-e8_to_native(hh)).abs().max()),
        full_history_retained=True,learned_group_equivariance_claimed=False)


def channel_chart27(sheet,inverse=False):
    """Three first-Tits sectors, each with actual nine source sites."""
    if sheet.shape[-2:]!=(3,9):raise ValueError("3x9 first-Tits chart")
    a=sheet.transpose(-1,-2)
    a=(unwave3 if inverse else wave3)(a)
    return a.transpose(-1,-2)

def complete_native(x,mean):
    """Native 24D block + three independent means -> full 27 slots.
    Mean is in spatial sector order; the solver uses channel Fourier
    coordinates internally. No new learned weights or guessed payload.
    """
    if x.shape[-1]%24 or mean.shape!=x.shape[:-1]+(x.shape[-1]//24,3,1):
        raise ValueError("native blocks plus three means each")
    w=metric_chart(x).reshape(*x.shape[:-1],-1,3,8)
    B=real_fourier9_basis(device=x.device,dtype=x.dtype)
    return channel_chart27(w@B.T,inverse=True)+mean

def reopen_native_completed(sheet):
    if sheet.ndim<3 or sheet.shape[-2:]!=(3,9):raise ValueError("completed first-Tits blocks")
    mean=sheet.mean(-1,keepdim=True)
    B=real_fourier9_basis(device=sheet.device,dtype=sheet.dtype)
    w=channel_chart27(sheet-mean)@B
    return metric_reopen(w.reshape(*sheet.shape[:-3],-1)),mean

def completed_action(sheet,sector_shift,torus_shift):
    """Three independent C3 cycles: sector, row, column."""
    if type(sector_shift) is not int:raise ValueError("sector phase")
    return full_sheet_translate(sheet.roll(-sector_shift,dims=-2),torus_shift)

def native_action(x,sector_shift,torus_shift):
    for _ in range(sector_shift%3):x=rotate3(x)
    return native_translate(x,torus_shift)


@torch.no_grad()
def certified_transported_score(features, weight, *, tolerance, native_executable):
    """Opt-in certified consumer on the original real Fourier-pair chart.
    Not a drop-in replacement for transported_score or the ordered router.
    The full represented chart is read to pay the residual certificate.
    """
    from models.x369_native_spectral_consumer import native_pair_scores
    return native_pair_scores(features, weight, tolerance=tolerance,
                              executable=native_executable)


def persistent_transported_score_source(features, weight):
    """Explicit frozen chart source for the native selective session.
    Does not change the original transported score or learning router.
    """
    from models.x369_persistent_spectral_session import FrozenChartSource
    return FrozenChartSource(features,weight)
