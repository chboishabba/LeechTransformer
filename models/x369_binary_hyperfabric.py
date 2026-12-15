"""Outer binary 369 hyperfabric on the original sixteen 24D blocks.

DASHI Base369BinaryTernaryRefinement, Subset4 Walsh/inversion and
IndexedCubeMaskSignExact are the source owners. Classical Boolean Fourier
(O'Donnell); original Leech-LILA Kornienko. No physical YM identification.
"""
from itertools import product
import torch

def _check(x):
    if x.ndim<1 or x.shape[-1]!=384:raise ValueError("16 native 24D blocks")

def binary_fibre_step(x,axis,*,normalization="sum"):
    """One signed endpoint fibre -> shared and oriented detail.

    Axis is a storage coordinate for a chosen typed binary direction.
    Zero in the resulting shared/detail channel is a value, not a
    missing endpoint or a face wildcard. Sum mode defers normalization
    for historical floating point operation order.
    """
    if x.shape[axis]!=2:raise ValueError("binary fibre has two endpoints")
    a,b=x.unbind(axis)
    y=torch.stack((a+b,a-b),dim=axis)
    if normalization=="sum":return y
    if normalization=="average":return y*.5
    if normalization=="metric":return y*2**-.5
    raise ValueError("binary fibre normalization")

def binary_fibre_transform(x,axes,*,normalization="metric",inverse=False):
    """Tensor product of local fibre steps on explicit ordered axes.
    Depth is a readout of the axis tuple. No primitive H16 matrix.
    For average mode the inverse is the unnormalized local sum;
    metric mode is self-inverse. Sum mode is used internally only.
    """
    axes=tuple(axes)
    if any(type(a) is not int or not -x.ndim<=a<x.ndim for a in axes):
        raise ValueError("binary fibre axes")
    axes=tuple(a%x.ndim for a in axes)
    if len(set(axes))!=len(axes) or normalization not in ("average","metric","sum"):
        raise ValueError("distinct binary fibre axes / normalization")
    if inverse and normalization=="sum":raise ValueError("sum is an internal chart")
    y=x
    # Apply the identical local addition/subtraction in source axis order.
    for a in axes:
        y=binary_fibre_step(y,a,normalization="sum")
    # Defer the commuting scalar factors to the storage readout: the
    # old four-axis metric path retains its exact .25 multiplication.
    if normalization=="sum" or (inverse and normalization=="average"):return y
    factor=2.**(-len(axes) if normalization=="average" else -len(axes)/2)
    return y*factor

def walsh16(x,axis=-2):
    """Legacy native adapter: flatten/unflatten the four signed axes.
    The actual operation is the repeated binary fibre map above.
    LSB first, matching the original block-index butterfly order.
    """
    y=x.movedim(axis,-1)
    if y.shape[-1]!=16:raise ValueError("native adapter requires four binary axes")
    shape=y.shape
    z=y.reshape(*shape[:-1],2,2,2,2)
    return binary_fibre_transform(z,(-1,-2,-3,-4)).reshape(shape).movedim(-1,axis)

def outer_shift(x,mask):
    _check(x)
    if type(mask) is not int or not 0<=mask<16:raise ValueError("binary translation")
    return x.reshape(*x.shape[:-1],16,24)[...,[i^mask for i in range(16)],:].reshape(x.shape)

def face_vertices(face):
    """Signed trit FACE address: -1/1 fixed endpoints, 0 free axis.
    Face zero is not a scalar-zero amplitude or an absent block.
    """
    if len(face)!=4 or any(type(v) is not int or v not in (-1,0,1) for v in face):
        raise ValueError("four signed face coordinates")
    from models.x369_signed_fibre import corner_from_storage,reopen
    return tuple(i for i in range(2**len(face))
        if all(v==0 or v==t for v,t in zip(face,reopen(corner_from_storage(i,len(face))))))

def face_split(x,face):
    _check(x);inside=face_vertices(face);outside=tuple(i for i in range(16) if i not in inside)
    z=x.reshape(*x.shape[:-1],16,24)
    return z[...,list(inside),:],z[...,list(outside),:]

def face_reopen(inside,outside,face):
    a=face_vertices(face);b=tuple(i for i in range(16) if i not in a)
    if inside.shape[-2:]!=(len(a),24) or outside.shape[-2:]!=(len(b),24) or inside.shape[:-2]!=outside.shape[:-2]:
        raise ValueError("complete face and complement required")
    z=torch.cat((inside,outside),dim=-2)
    order=sorted(range(16),key=lambda i:(a+b)[i])
    return z[...,order,:].reshape(*z.shape[:-2],384)

def face_children(face,axis):
    face=tuple(face);face_vertices(face)
    if type(axis) is not int or not 0<=axis<4 or face[axis]!=0:raise ValueError("refine free axis")
    return tuple(face[:axis]+(v,)+face[axis+1:] for v in (-1,1))

def hyper_chart(x):
    from scripts.x369_route_geometry384 import metric_chart
    _check(x)
    z=metric_chart(x).reshape(*x.shape[:-1],16,24)
    return walsh16(z).reshape(x.shape)

def hyper_reopen(z):
    from scripts.x369_route_geometry384 import metric_reopen
    _check(z)
    return metric_reopen(walsh16(z.reshape(*z.shape[:-1],16,24)).reshape(z.shape))

def degree_energy(z):
    _check(z);v=z.reshape(*z.shape[:-1],16,24)
    return [float(v[...,[i for i in range(16) if i.bit_count()==k],:].square().sum())
            for k in range(5)]

def edge_energy(x):
    """Sum once over each of the original 32 undirected edges."""
    _check(x);z=x.reshape(*x.shape[:-1],16,24)
    return sum((z[...,i,:]-z[...,i^(1<<k),:]).square().sum()
               for k in range(4) for i in range(16) if not i&(1<<k))

def mixed_action(x,mask,sector,shift):
    from models.x369_completed_torus_e8 import native_action
    return native_action(outer_shift(x,mask),sector,shift)

def complete(x,mean):
    from models.x369_completed_torus_e8 import complete_native
    _check(x)
    return complete_native(x,mean)

def completed_action(sheet,mask,sector,shift):
    from models.x369_completed_torus_e8 import completed_action as inner
    if sheet.shape[-3:]!=(16,3,9) or type(mask) is not int or not 0<=mask<16:
        raise ValueError("completed 16x27")
    return inner(sheet[...,[i^mask for i in range(16)],:,:],sector,shift)

def invariant_features(x,h):
    """Actual relative consumer for simultaneous outer XOR and inner
    row/column translation. The retained lane chart is channel-Fourier;
    no sector-C3 invariance claimed for individual output coordinates.
    Do not substitute these invariants for the complete expert payload.
    """
    from models.punctured_nine_wave_prior import pair_wave_router_features
    if x.shape!=h.shape:raise ValueError("paired source")
    return pair_wave_router_features(hyper_chart(x),hyper_chart(h),compact=True)

def e8_features(x,h):
    from models.x369_completed_torus_e8 import to_e8
    from models.e8_root_prior import e8_router_invariants
    if x.shape!=h.shape:raise ValueError("paired source")
    def e(v):return to_e8(hyper_chart(v).reshape(*v.shape[:-1],16,3,8)).reshape(v.shape)
    return e8_router_invariants(e(x),e(h))

def gram_cross_degree(design,weights):
    """Receipt of discarded-coupling cost IF a degree quotient were used.
    Never assume a sampled Fisher is translation invariant or diagonal.
    """
    _check(design)
    if design.ndim!=2 or weights.shape!=(design.shape[0],):raise ValueError("design")
    z=hyper_chart(design).reshape(-1,16,24)
    parts=[z[:,[i for i in range(16) if i.bit_count()==k],:].reshape(z.shape[0],-1)
           for k in range(5)]
    return [[float((a.T@(weights[:,None]*b)).square().sum()) for b in parts] for a in parts]


def face_translate(face,mask):
    face_vertices(face)
    if type(mask) is not int or not 0<=mask<16:raise ValueError("binary translation")
    return tuple(-v if mask&(1<<i) else v for i,v in enumerate(face))

def coarse_fine(x,axis):
    """Binary coarsening plus retained signed detail. Orthogonal pair
    transform, not a mean-only quotient. Axis is the native bit index.
    """
    _check(x)
    if type(axis) is not int or not 0<=axis<4:raise ValueError("binary axis")
    ids=[i for i in range(16) if not i&(1<<axis)]
    z=x.reshape(*x.shape[:-1],16,24)
    a=z[...,ids,:];b=z[...,[i^(1<<axis) for i in ids],:]
    return (a+b)*2**-.5,(a-b)*2**-.5

def reopen_coarse_fine(coarse,detail,axis):
    if coarse.shape!=detail.shape or coarse.shape[-2:]!=(8,24) or type(axis) is not int or not 0<=axis<4:
        raise ValueError("coarse and detail retained")
    ids=[i for i in range(16) if not i&(1<<axis)]
    order=ids+[i^(1<<axis) for i in ids]
    z=torch.cat(((coarse+detail)*2**-.5,(coarse-detail)*2**-.5),dim=-2)
    return z[...,sorted(range(16),key=order.__getitem__),:].reshape(*z.shape[:-2],384)

def score_features(x,h,kind):
    """A new explicitly registered additive SCORE residual, not a
    replacement for existing C3 features. Each compact pair supplies
    dot/wedge; the shared unary energy is a common-logit gauge.
    E8 feature branch is separate (expensive root observation).
    """
    if kind=="pair":
        z=invariant_features(x,h).reshape(*x.shape[:-1],-1,3)
        dot,wedge=z[...,1],z[...,2]
        return join_pair_score(dot,wedge)
    if kind=="e8":return e8_features(x,h)
    raise ValueError("unknown hyperfabric residual kind")


def split_pair_score(features):
    """Conjugation-even dot and conjugation-odd oriented wedge.
    Neither a scalar sign nor a support bit substitutes for the payload.
    """
    if features.shape[-1]%2:raise ValueError("paired score layout")
    return features[...,0::2],features[...,1::2]

def join_pair_score(dot,wedge):
    if dot.shape!=wedge.shape:raise ValueError("even and oriented residual")
    return torch.stack((dot,wedge),dim=-1).flatten(-2)

def conjugate_pair_score(features):
    dot,wedge=split_pair_score(features)
    return join_pair_score(dot,-wedge)

def conjugate_spatial_chart(x):
    """Actual Fourier conjugation on every inner pair, lifted through
    the original native hyperfabric chart. Not a learned-network symmetry.
    """
    z=hyper_chart(x)
    a,b=split_pair_score(z)
    return hyper_reopen(join_pair_score(a,-b))

@torch.no_grad()
def pair_orientation_receipt(design,weight,probability):
    """Observed relative design. Preserve both even and odd channels.
    Binary/conjugation-even-only score can erase the signed consumer;
    measure the actual odd term and cross-coupling without altering it.
    """
    d,r=split_pair_score(design);a,b=split_pair_score(weight)
    a=a.reshape(-1);b=b.reshape(-1)
    if design.ndim!=2 or probability.shape!=(design.shape[0],) or a.shape!=(d.shape[1],):
        raise ValueError("relative design and coefficient layout")
    even=d@a;odd=r@b
    coupling=d.T@(probability[:,None]*r)
    return dict(even_relative_score_norm=float(even.norm()),
        oriented_relative_score_norm=float(odd.norm()),
        reflection_relative_score_change_max=float((2*odd).abs().max()),
        even_only_relative_score_error_max=float(odd.abs().max()),
        cross_fisher_frobenius=float(coupling.norm()),
        observed_rows=design.shape[0],orientation_discarded=False,
        universal_consumer_descent_claimed=False)


def native_corner_field(x):
    """Expose the actual observed native signed endpoints with full payload.
    Missing ternary midpoints are NOT zero-valued observations.
    Returns views, not invented samples or a dense 81-cell tensor.
    """
    from models.x369_signed_fibre import corner_from_storage
    _check(x);z=x.reshape(*x.shape[:-1],2**4,24)
    return {corner_from_storage(i,4):z[...,i,:] for i in range(z.shape[-2])}

def reopen_native_corner_field(field):
    """Complete native corner chart required; unknown or extra signed
    locations refuse rather than dropping the complement.
    """
    from models.x369_signed_fibre import corner_from_storage
    keys=[corner_from_storage(i,4) for i in range(2**4)]
    if set(field)!=set(keys):raise ValueError("exact native signed endpoint field required")
    values=[field[k] for k in keys]
    v=values[0]
    if v.shape[-1:]!=(24,) or any(x.shape!=v.shape or x.dtype!=v.dtype or x.device!=v.device for x in values):
        raise ValueError("native payload mismatch")
    return torch.stack(values,dim=-2).reshape(*v.shape[:-1],384)


def e8_spatial_reflection(x):
    """Conjugate all four oriented A2 planes in the actual E8 chart.
    In E8 coordinates this is -I times four orthogonal root reflections.
    -I preserves the centrally symmetric E8 root set. The native chart
    transport is floating point, not a bitwise storage action.
    """
    from models.x369_completed_torus_e8 import to_e8,from_e8,root_pairs
    z=to_e8(hyper_chart(x).reshape(*x.shape[:-1],16,3,8))
    for a in root_pairs(z)[:,0]:
        z=z-(z*a).sum(-1,keepdim=True)*a
    return hyper_reopen(from_e8(-z).reshape(x.shape))


@torch.no_grad()
def e8_orientation_receipt(x,h,weight):
    """Actual E8 feature consumer, not the pair-score wedge chart.
    Compare diagonal reflection and fixed-activation history reflection.
    Retain the full input payload; the observed defect is not a proof
    about all future learned transitions or selected top-k stability.
    """
    f=e8_features(x,h)
    xr,hr=e8_spatial_reflection(x),e8_spatial_reflection(h)
    both=e8_features(xr,hr);one=e8_features(x,hr)
    if not all(bool(torch.isfinite(v).all()) for v in (f,both,one,weight)):
        raise ValueError("nonfinite E8 orientation observation")
    # Source passes [B,E,D]; retain all expert comparisons, including
    # unselected candidates. A common score offset does not change routing.
    if f.ndim!=3 or weight.shape!=(1,f.shape[-1]):
        raise ValueError("E8 source score layout")
    def relative(v):
        s=torch.nn.functional.linear(v,weight).squeeze(-1)
        return s-s[:,:1]
    return dict(diagonal_feature_error_max=float((both-f).abs().max()),
        fixed_activation_feature_change_max=float((one-f).abs().max()),
        diagonal_relative_score_error_max=float((relative(both)-relative(f)).abs().max()),
        fixed_activation_relative_score_change_max=float((relative(one)-relative(f)).abs().max()),
        original_history_retained=True,universal_descent_claimed=False)


@torch.no_grad()
def e8_fixed_activation_separator(ref):
    """Two equal zero-input observations with a separating next probe.
    Identity/frozen history is the declared transition for this witness;
    no assumption about a fitted recurrent update is made.
    """
    h=torch.zeros_like(ref);h[...,0]=1
    z=torch.zeros_like(h)
    return dict(initial_error=float((e8_features(z,h)-e8_features(z,-h)).abs().max()),
        fixed_probe_change=float((e8_features(h,h)-e8_features(h,-h)).abs().max()),
        declared_transition="identity",learned_transition_claimed=False)


# Stalk incidence is separate from a signed spatial address. A free
# face axis is not an observed midpoint or zero amplitude.
from dataclasses import dataclass

@dataclass(frozen=True)
class NativeFace:
    axes: tuple
    def __post_init__(self):
        if type(self.axes) is not tuple:raise ValueError("typed face axes")
        face_vertices(self.axes)

@dataclass(frozen=True)
class IndexedFaceRestriction:
    index: tuple
    face: NativeFace
    incident: dict
    complement: dict

def restrict_native_stalks(x,face,index):
    """Existing actual native signed corner stalks restricted by incidence.
    Index retains source revision/time/history/refinement chosen by caller.
    The returned payloads are views; callers must keep the source immutable
    or clone it before constructing a persistent receipt.
    """
    from models.x369_signed_fibre import corner_storage
    if not isinstance(face,NativeFace) or type(index) is not tuple or not index:
        raise ValueError("explicit typed face and source index")
    field=native_corner_field(x);ids=set(face_vertices(face.axes))
    a={k:v for k,v in field.items() if corner_storage(k) in ids}
    b={k:v for k,v in field.items() if corner_storage(k) not in ids}
    return IndexedFaceRestriction(index,face,a,b)

def reopen_native_stalks(r,index):
    """BIDI requires exact same index, incidence and full complement."""
    from models.x369_signed_fibre import corner_storage
    if not isinstance(r,IndexedFaceRestriction) or r.index!=index:
        raise ValueError("source index mismatch")
    ids=set(face_vertices(r.face.axes))
    if (set(r.incident)&set(r.complement) or
        {corner_storage(k) for k in r.incident}!=ids or
        any(corner_storage(k) in ids for k in r.complement)):
        raise ValueError("incidence/complement mismatch")
    return reopen_native_corner_field({**r.incident,**r.complement})


def glue_native_face_cover(restrictions,index):
    """Same-index gluing on actual signed corner incidences.
    Only the incident payloads count toward coverage. Complement data
    are deliberately not used to fill a missing face. Overlaps must
    agree in exact bytes, including signed zero; no averaging and no
    fabricated interior trit sample. This pays the native address
    restriction, not arbitrary nonproduct learned port compatibility.
    """
    from models.x369_signed_fibre import corner_from_storage
    if type(index) is not tuple or not index:raise ValueError("explicit source index")
    merged={};overlap=0;used=0
    for r in restrictions:
        if not isinstance(r,IndexedFaceRestriction) or r.index!=index:
            raise ValueError("face cover source index mismatch")
        expected={corner_from_storage(i,4) for i in face_vertices(r.face.axes)}
        if set(r.incident)!=expected:raise ValueError("invalid incident stalk coverage")
        for k,v in r.incident.items():
            if not isinstance(v,torch.Tensor) or v.ndim<1 or v.shape[-1]!=24:
                raise ValueError("actual native 24D stalk")
            if k in merged:
                a=merged[k]
                if (a.shape!=v.shape or a.dtype!=v.dtype or a.device!=v.device or
                    not torch.equal(a.contiguous().reshape(-1).view(torch.uint8),
                                    v.contiguous().reshape(-1).view(torch.uint8))):
                    raise ValueError("incompatible overlapping source stalk")
                overlap+=1
            else:merged[k]=v
        used+=1
    result=reopen_native_corner_field(merged)
    return result,dict(faces=used,covered_corners=len(merged),exact_overlap_checks=overlap,
        complement_used_to_fill=False,interior_samples_invented=False)
