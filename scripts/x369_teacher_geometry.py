"""Frozen teacher targets for the original LeechGPT learner.

Original Leech-LILA: Anatolii Kornienko (10.5281/zenodo.18784424).
DASHI extension. Orthogonal Procrustes and relational distillation are
prior art; Stanford Hazy Research, Plato's Key (2026-11-25), motivates
functional cross-model transport. This is not their hidden-key protocol.
No teacher execution or model download inside the student optimizer.
"""
from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F
from scripts.audit_x369_ordered_signed_task import gram as gram369


def _matrix(x):
    if x.ndim != 2 or min(x.shape) < 1 or not x.is_floating_point():
        raise ValueError("nonempty floating [matched anchors,features]")
    if not bool(torch.isfinite(x).all()):
        raise ValueError("nonfinite anchor")
    return x


def _paired(x, y):
    _matrix(x); _matrix(y)
    if x.shape[0] != y.shape[0] or x.device != y.device or x.dtype != y.dtype:
        raise ValueError("matched anchors/device/precision required")


def gram_readout(x):
    """Same six polynomial coordinates as existing exact 369 task."""
    if x.shape[-1] % 3:
        raise ValueError("complete triads required")
    d = x.reshape(*x.shape[:-1], -1, 3).unbind(-1)
    return torch.stack(gram369(d), dim=-1)


def relational_loss(student, teacher):
    """Rotation-invariant sample relations, including unequal widths.
    Local anchor batches only; not a global Gram materialization.
    """
    _paired(student, teacher)
    s = F.normalize(student, dim=-1)
    t = F.normalize(teacher.detach(), dim=-1)
    return F.mse_loss(s @ s.T, t @ t.T)


@dataclass(frozen=True)
class Chart:
    mean: torch.Tensor
    basis: torch.Tensor

    def encode(self, x):
        return (x - self.mean) @ self.basis

    def decode(self, z):
        return z @ self.basis.T + self.mean


@torch.no_grad()
def fit_charts(teacher, student, rank):
    """Train anchors ONLY. Shared rank, independent PCA, then Procrustes.
    Caller owns split admission; not permitted to fit on evaluation rows.
    """
    _paired(teacher, student)
    if type(rank) is not int or not 1 <= rank <= min(
            teacher.shape[0]-1, teacher.shape[1], student.shape[1]):
        raise ValueError("shared centered rank")
    def pca(x):
        m = x.mean(0)
        _, _, vh = torch.linalg.svd(x-m, full_matrices=False)
        return Chart(m, vh[:rank].T.contiguous())
    t, s = pca(teacher), pca(student)
    u, _, vh = torch.linalg.svd(t.encode(teacher).T @ s.encode(student),
                               full_matrices=False)
    # Rotate the teacher basis so its coordinates agree with student.
    return Chart(t.mean, t.basis @ (u @ vh)), s


def split(chart, x):
    z = chart.encode(x)
    residual = x-chart.decode(z)
    return z, residual


def transport(source, target, x):
    return target.decode(source.encode(x))


def cycle_defect(a, b, c, x):
    return transport(b,c,transport(a,b,x))-transport(a,c,x)


def chart_loss(student, teacher, teacher_chart, student_chart):
    _paired(student, teacher)
    z, _ = split(student_chart, student)
    ref, _ = split(teacher_chart, teacher.detach())
    return F.mse_loss(z, ref)


def structured_triads_loss(student, teacher):
    """Matched chart coordinates only; Gram cannot observe global sign."""
    _paired(student, teacher)
    if student.shape != teacher.shape:
        raise ValueError("same structured chart required")
    return F.mse_loss(gram_readout(student), gram_readout(teacher.detach()))


def topk_bucket_loss(logits, ids, probs, other, temperature=1.):
    """KL over named common-vocabulary tokens plus one complement bucket.
    NOT exact full-vocabulary KL. No renormalization of top-k alone.
    Caller must prove identical tokenizer and token order first.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("positive temperature")
    _matrix(logits)
    if ids.ndim != 2 or ids.dtype != torch.long or ids.shape != probs.shape or ids.shape[0] != logits.shape[0] or other.shape != logits.shape[:1] or not 0 < ids.shape[1] < logits.shape[1]:
        raise ValueError("topk layout")
    if any(v.device != logits.device for v in (ids,probs,other)):
        raise ValueError("same device")
    if not bool(((ids >= 0)&(ids < logits.shape[1])).all()):
        raise ValueError("token range")
    ordered=ids.sort(-1).values
    if bool((ordered[:,1:] == ordered[:,:-1]).any()):
        raise ValueError("duplicate token")
    p = torch.cat((probs.detach(),other.detach()[:,None]),-1)
    if not bool(torch.isfinite(p).all() and (p >= 0).all()) or not torch.allclose(p.sum(-1),torch.ones_like(other),atol=1e-5,rtol=1e-5):
        raise ValueError("probability mass")
    l = logits.float()/temperature
    logz = l.logsumexp(-1,keepdim=True)
    selected = l.gather(-1,ids)-logz
    excluded = l.scatter(-1,ids,float("-inf"))
    tail = excluded.logsumexp(-1,keepdim=True)-logz
    logq = torch.cat((selected,tail),-1)
    return temperature**2 * (torch.xlogy(p,p)-p*logq).sum(-1).mean()


def student_objective(model, inputs, targets, anchors, teacher_hidden,
                      *, geometry_weight=1., teacher_chart=None,
                      student_chart=None, chart_weight=0.,
                      soft=None, soft_weight=0., forward_kwargs=None):
    """Actual original model forward; differentiable student loss.
    anchors: [N,2] admitted batch/position coordinates paired to teacher.
    Teacher targets must be pre-extracted on the exact same causal prefix,
    aligned by text boundary, not by unrelated tokenizer token indices.
    Does not mutate model, optimizer, sampler, or registered run identity.
    """
    if anchors.ndim != 2 or anchors.shape[1] != 2 or anchors.dtype != torch.long or not len(anchors):
        raise ValueError("anchor indices")
    if inputs.ndim != 2 or anchors.device != inputs.device or not bool(((anchors>=0)&(anchors<anchors.new_tensor(inputs.shape))).all()):
        raise ValueError("anchor range/device")
    if any(not math.isfinite(w) or w<0 for w in (geometry_weight,chart_weight,soft_weight)):
        raise ValueError("nonnegative finite weights")
    logits, hidden, base, _ = model(inputs, targets=targets, **(forward_kwargs or {}))
    if base is None or hidden.ndim!=3:
        raise ValueError("original LeechGPT output")
    rows=hidden[anchors[:,0],anchors[:,1]]
    rel=relational_loss(rows,teacher_hidden)
    total=base+geometry_weight*rel
    if chart_weight:
        if teacher_chart is None or student_chart is None:
            raise ValueError("frozen fit charts required")
        total=total+chart_weight*chart_loss(rows,teacher_hidden,teacher_chart,student_chart)
    if soft_weight:
        if soft is None:
            raise ValueError("common-tokenizer target required")
        total=total+soft_weight*topk_bucket_loss(logits[anchors[:,0],anchors[:,1]],*soft)
    if not bool(torch.isfinite(total)):
        raise FloatingPointError("nonfinite student distillation")
    return total, {"base":base.detach(),"relational":rel.detach()}


# Direct operator transport (column-vector convention). Unlike activation
# distillation, this gives a weight initialization before any student update.
# Linear, bias-free, position-independent source operators only. A teacher
# with RoPE, input-dependent Q/K normalization or other position/state
# dependence needs an explicit effective operator adapter before admission.

@dataclass(frozen=True)
class OperatorCut:
    left: torch.Tensor
    right: torch.Tensor
    tail_left: torch.Tensor
    tail_right: torch.Tensor

    def retained(self):
        return self.left @ self.right

    def residual(self):
        return self.tail_left @ self.tail_right

    def apply(self, x, include_residual=False):
        y = self.left @ (self.right @ x)
        if include_residual:
            y = y + self.tail_left @ (self.tail_right @ x)
        return y


@torch.no_grad()
def factor_operator(left, right, rank):
    """SVD via skinny QR factors; retain signed discarded operator factors.

    left @ right is the target operator. No teacher-width square product.
    The residual reconstructs the projected operator, not missing teacher
    coordinates. Floating reconstruction is numerical, not bitwise.
    """
    _matrix(left); _matrix(right)
    if (left.shape[1] != right.shape[0] or left.device != right.device
            or left.dtype != right.dtype or type(rank) is not int
            or not 1 <= rank <= min(left.shape[0], right.shape[1])):
        raise ValueError("operator factors/rank")
    qa, ra = torch.linalg.qr(left, mode="reduced")
    qb, rb = torch.linalg.qr(right.T, mode="reduced")
    u, s, vh = torch.linalg.svd(ra @ rb.T, full_matrices=False)
    a = (qa @ u) * s.sqrt()
    b = s.sqrt()[:, None] * (vh @ qb.T)
    k = min(rank, s.numel())
    # Pad retained factors to actual student head capacity.
    return OperatorCut(F.pad(a[:, :k], (0, rank-k)),
                       F.pad(b[:k], (0, 0, 0, rank-k)),
                       a[:, k:], b[k:])


@torch.no_grad()
def pullback_attention_head(wq, wk, wv, wo, lift, project, rank, *,
                            source_scale, source_kind):
    """Transport one admitted linear source head into student coordinates.

    Teacher x = lift @ student x; student output = project @ teacher output.
    GQA callers must supply the actual corresponding shared KV head.
    Source biases, RoPE, QK normalization and nonlinearity are NOT silently
    ignored. source_kind is a caller admission assertion, not certification.
    """
    if source_kind != "linear_biasfree_position_independent":
        raise ValueError("source needs effective positional/nonlinear adapter")
    if not math.isfinite(source_scale) or source_scale <= 0:
        raise ValueError("positive source scale")
    for x in (wq, wk, wv, wo, lift, project):
        _matrix(x)
        if x.dtype != lift.dtype or x.device != lift.device:
            raise ValueError("matched operator dtype/device")
    dt, ds = lift.shape
    if (wq.shape != wk.shape or wq.shape[1] != dt or
            wv.shape[1] != dt or wo.shape != (dt, wv.shape[0]) or
            project.shape != (ds, dt)):
        raise ValueError("source head/chart shapes")
    q, k = wq @ lift, wk @ lift
    score = factor_operator(q.T * source_scale, k, rank)
    value = factor_operator(project @ wo, wv @ lift, rank)
    return score, value


@torch.no_grad()
def leech_head_seed(module, score, value):
    """Return actual LeechAttention head parameter candidates, no mutation.

    Includes its source-owned 24D Q/K kernel and score scale. Biasful
    modules are refused rather than changing affine terms silently.
    Caller must select layer/head and evaluate on an independent split.
    """
    d = module.head_dim
    width = module.qkv.in_features
    if module.qkv.bias is not None or module.out.bias is not None:
        raise ValueError("biasful target requires affine transport")
    if d % 24 or module.num_blocks != d // 24:
        raise ValueError("Leech block geometry")
    for cut in (score, value):
        if cut.left.shape != (width, d) or cut.right.shape != (d, width):
            raise ValueError("student operator dimensions")
    kernel = module.W_leech[:24, :24].to(score.left)
    metric = torch.block_diag(*([kernel @ kernel.T] * module.num_blocks))
    q = torch.linalg.solve(metric.T, score.left.T)
    k = score.right / module.scale
    v, o = value.right, value.left
    if not all(bool(torch.isfinite(x).all()) for x in (q, k, v, o)):
        raise FloatingPointError("nonfinite seed")
    return q, k, v, o


# Multi-teacher union is not raw parameter averaging. Every candidate is
# already transported to the SAME typed consumer and causal boundary.
@dataclass(frozen=True)
class TeacherFusion:
    common: torch.Tensor
    residuals: torch.Tensor
    weights: torch.Tensor
    admitted: torch.Tensor

    def reopen(self, index):
        return self.common + self.residuals[index]


def fuse_teacher_consumers(values, quality, admitted, k, required=None):
    """One demand, comparable consumer readouts, dev-calibrated scores.

    values: [teacher,...]; quality and admitted: [teacher].
    required marks unique-capability donors for this demand. Top-k is a
    budget, not proof of coverage. Reject if it cannot fit required donors.
    Residuals retain all admitted alternatives, even unselected ones.
    Teacher/source IDs and independent semantic admission belong to caller.
    """
    if values.ndim < 2:
        raise ValueError("typed teacher fusion layout")
    n = values.shape[0]
    if (values.ndim < 2 or n < 1 or not values.is_floating_point()
            or quality.shape != (n,) or not quality.is_floating_point()
            or admitted.shape != (n,) or admitted.dtype != torch.bool
            or quality.device != values.device or admitted.device != values.device
            or type(k) is not int or not 1 <= k <= n):
        raise ValueError("typed teacher fusion layout")
    if not bool(torch.isfinite(values).all() and torch.isfinite(quality).all()):
        raise ValueError("finite teacher observations")
    if required is None:
        required = torch.zeros_like(admitted)
    if required.shape != (n,) or required.dtype != torch.bool or required.device != admitted.device:
        raise ValueError("required teacher mask")
    if bool((required & ~admitted).any()) or int(required.sum()) > k:
        raise ValueError("uncovered required teacher")
    if not bool(admitted.any()):
        raise ValueError("no admitted teacher for demand")
    remaining = admitted & ~required
    count = min(k-int(required.sum()), int(remaining.sum()))
    selected = required.clone()
    if count:
        # Stable tie ordering by input index. Caller pins donor order.
        order = torch.argsort(quality.masked_fill(~remaining, -torch.inf),
                              descending=True, stable=True)
        selected[order[:count]] = True
    weights = quality.masked_fill(~selected, -torch.inf).softmax(0)
    common = (values * weights.reshape(n, *([1]*(values.ndim-1)))).sum(0)
    return TeacherFusion(common, values-common, weights, admitted.clone())


@torch.no_grad()
def spectral_positive_chart(pairs, rank):
    """Balestriero/LeCun 2026 section 2.1 finite whitened MSE oracle.

    pairs is the symmetric nonnegative joint probability table Pi;
    row sums are p>0. Returns weighted spectral coordinates and gap.
    A nonpositive boundary gap refuses a unique chart claim. Does not
    implement the full SIGReg distributional objective or noninjective
    observation alignment. The dense oracle is for bounded fixture only.
    """
    _matrix(pairs)
    n = pairs.shape[0]
    if (pairs.shape != (n,n) or type(rank) is not int or not 1 <= rank < n-1
            or not bool((pairs>=0).all()) or not torch.allclose(pairs,pairs.T)
            or not torch.allclose(pairs.sum(),pairs.new_tensor(1.))):
        raise ValueError("symmetric joint probability and nonconstant rank")
    p = pairs.sum(1)
    if not bool((p>0).all()):
        raise ValueError("full marginal support")
    # Explicit orthogonal complement of sqrt(p), even if eigenvalue 1
    # is degenerate. Do not simply discard arbitrary top eigenvector.
    root = p.sqrt()
    q,_ = torch.linalg.qr(root[:,None],mode="complete")
    h = q[:,1:]
    kernel = pairs/root[:,None]/root[None,:]
    lam,v = torch.linalg.eigh(h.T @ kernel @ h)
    gap = lam[-rank]-lam[-rank-1]
    if not bool(gap > torch.finfo(pairs.dtype).eps*32):
        raise ValueError("nonunique or numerically unresolved spectral cut")
    coordinates = (h @ v[:,-rank:])/root[:,None]
    return coordinates, gap, kernel


@dataclass(frozen=True)
class PlatoKeyMap:
    donor_mean: torch.Tensor
    recipient_mean: torch.Tensor
    rotation: torch.Tensor  # [donor width, recipient width], row convention
    scale: torch.Tensor

    def __call__(self, keys):
        return self.recipient_mean + self.scale*((keys-self.donor_mean) @ self.rotation)


@torch.no_grad()
def fit_plato_key(donor, recipient):
    """Cheng/Liu/Yau/Re (Stanford 2026), centered scaled Procrustes.

    Rows are matched TRAIN facts, last subject token at selected layers.
    Uses the spread ratio, NOT least-squares-optimal scale.
    This only fits their map; caller supplies source-layer intervention,
    subject-disjoint split, dev layer search and actual generation.
    """
    _paired(donor, recipient)
    if donor.shape[0] < 2:
        raise ValueError("at least two fit facts")
    ma, mb = donor.mean(0), recipient.mean(0)
    a,b = donor-ma, recipient-mb
    na,nb = a.norm(),b.norm()
    if not bool((na>0)&(nb>0)):
        raise ValueError("nonzero spread")
    # Economy QR reduces the cross-covariance to the anchor rank.
    qa,ra = torch.linalg.qr(a.T, mode="reduced")
    qb,rb = torch.linalg.qr(b.T, mode="reduced")
    u,_,vh = torch.linalg.svd(ra @ rb.T, full_matrices=False)
    return PlatoKeyMap(ma,mb,(qa @ u) @ (vh @ qb.T),nb/na)
