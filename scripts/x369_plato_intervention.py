"""Actual frozen last-subject-token intervention, not raw KV replacement.

Source: Cheng, Liu, Yau, Ré, Plato's Key (Stanford Hazy Research, 2026-11-25).
Original Leech-LILA: Anatolii Kornienko (10.5281/zenodo.18784424).
DASHI extension: source-aligned LILA hooks, subject split, independent
functional selection, shared-coordinate fusion. No remote execution.
"""
from dataclasses import dataclass
import torch
from scripts.x369_teacher_geometry import fit_plato_key


@dataclass(frozen=True)
class Fact:
    subject: str
    relation: str
    # Full prompt and exact subject end in its original UTF-8 bytes.
    text: str
    end: int
    answer: str
    split: str


def validate_facts(facts):
    groups = {}
    keys = set()
    for f in facts:
        if not all(isinstance(v,str) and v for v in (f.subject,f.relation,f.text,f.answer)):
            raise ValueError("explicit fact")
        if f.split not in ("train","dev","heldout"):
            raise ValueError("split")
        if type(f.end) is not int or not 0 < f.end <= len(f.text.encode()):
            raise ValueError("subject boundary")
        prefix=f.text.encode()[:f.end].decode()
        if not prefix.endswith(f.subject):
            raise ValueError("subject is not at declared end")
        if groups.setdefault(f.subject,f.split)!=f.split:
            raise ValueError("subject leakage")
        key=(f.subject,f.relation)
        if key in keys: raise ValueError("duplicate fact")
        keys.add(key)
    if set(groups.values())!={"train","dev","heldout"}:
        raise ValueError("three nonempty subject-disjoint splits")


def matched_position(encode, text, end):
    """Conservative exact causal prefix match, no token-index assumption.

    encode must use the same special-token policy for prefix/full text.
    Reject token merges crossing the boundary instead of shifting keys.
    """
    p=tuple(encode(text.encode()[:end].decode()))
    full=tuple(encode(text))
    if not p or full[:len(p)]!=p:
        raise ValueError("tokenization crosses subject boundary")
    return full,len(p)-1


def _hidden(output):
    x=output[0] if isinstance(output,tuple) else output
    if not isinstance(x,torch.Tensor) or x.ndim!=3:
        raise ValueError("explicit tensor/tuple residual stream")
    return x


@torch.no_grad()
def capture_key(layer, forward, position):
    """Capture actual output of selected block (LILA or HF decoder layer)."""
    rows=[]
    def hook(_module,_inputs,output):
        h=_hidden(output)
        if h.shape[0]!=1 or not 0<=position<h.shape[1]:
            raise ValueError("single prompt subject anchor")
        rows.append(h[0,position].detach().clone())
    handle=layer.register_forward_hook(hook)
    try:
        forward()
    finally:
        handle.remove()
    if len(rows)!=1 or not bool(torch.isfinite(rows[0]).all()):
        raise ValueError("one finite source observation required")
    return rows[0]


def patched_forward(layer, forward, position, key):
    """Single hidden-key swap; preserve actual block side outputs.

    Gradients through recipient after the swap are allowed. Donor key is
    detached. For generation with full-prefix replay patch each invocation
    at the same absolute subject index. No cached continuation semantics.
    """
    calls=[]
    def hook(_module,_inputs,output):
        h=_hidden(output)
        if h.shape[0]!=1 or not 0<=position<h.shape[1] or key.shape!=h.shape[-1:]:
            raise ValueError("subject patch shape")
        v=key.detach().to(h)
        if not bool(torch.isfinite(v).all()):raise ValueError("finite patch")
        z=h.clone()
        z[0,position]=v
        calls.append(1)
        return (z,*output[1:]) if isinstance(output,tuple) else z
    handle=layer.register_forward_hook(hook)
    try:
        y=forward()
    finally:
        handle.remove()
    if len(calls)!=1:raise ValueError("one block invocation required")
    return y


def layer_map(donor,recipient,fit_ids):
    """Rows all correspond to the same admitted fact order; fit only train."""
    if not fit_ids or len(set(fit_ids))!=len(fit_ids):
        raise ValueError("unique train indices")
    if donor.shape[0]!=recipient.shape[0] or any(type(i)is not int or not 0<=i<len(donor) for i in fit_ids):
        raise ValueError("matched anchors")
    return fit_plato_key(donor[fit_ids],recipient[fit_ids])


@torch.no_grad()
def completion(layer, model_forward, ids, position, key, *, max_tokens, eos):
    """Greedy full-prefix recipient completion; forward returns [1,T,V]."""
    if type(max_tokens)is not int or max_tokens<1:raise ValueError("budget")
    if ids.ndim!=2 or ids.shape[0]!=1:raise ValueError("one prompt")
    out=[]
    for _ in range(max_tokens):
        run=lambda: model_forward(ids)
        logits=run() if key is None else patched_forward(layer,run,position,key)
        if logits.ndim!=3 or logits.shape[:2]!=ids.shape or not bool(torch.isfinite(logits[:,-1]).all()):
            raise ValueError("recipient logits")
        token=int(logits[0,-1].argmax())
        if token==eos:break
        out.append(token)
        ids=torch.cat((ids,ids.new_tensor([[token]])),dim=1)
    return out


def choose_layer_pair(dev_scores):
    """Select using actual independent dev interventions, never heldout."""
    if not dev_scores or any(type(n)is not int or type(d)is not int or not 0<=n<=d or d==0
                             for n,d in dev_scores.values()):
        raise ValueError("nonempty dev receipts")
    from fractions import Fraction
    return min(dev_scores,key=lambda p:(-Fraction(*dev_scores[p]),p))


def aligned_key_barycentre(keys, weights):
    """Geometric multi-teacher transfer, all maps into same recipient layer.

    No model/task routing required. Weights must be fixed on train/dev;
    retained residuals are numerical coordinates, not additional knowledge.
    """
    if keys.ndim!=2 or weights.shape!=keys.shape[:1] or weights.device!=keys.device or not keys.is_floating_point() or not weights.is_floating_point():
        raise ValueError("common recipient coordinates")
    if not bool(torch.isfinite(keys).all() and torch.isfinite(weights).all() and (weights>=0).all()) or not torch.allclose(weights.sum(),weights.new_tensor(1.)):
        raise ValueError("convex weights")
    common=(weights[:,None]*keys).sum(0)
    return common,keys-common


def persistent_key_objective(layer, forward, position, target_key, base_loss, *,
                             key_weight=1.0):
    """DASHI extension, not Stanford's frozen intervention theorem.

    Train ordinary recipient to emit an already transported donor key at
    its actual layer. No teacher runtime, no raw parameter averaging.
    forward returns the ordinary unpatched original model output;
    base_loss is the caller's existing objective on that output.
    Target must be for the SAME subject and prefix, not the counterfactual
    swap used in heldout retrieval. Gradients go into the recipient only.
    """
    import math
    if not math.isfinite(key_weight) or key_weight<0:
        raise ValueError("nonnegative finite key weight")
    rows=[]
    def hook(_m,_i,output):
        h=_hidden(output)
        if h.shape[0]!=1 or not 0<=position<h.shape[1]:
            raise ValueError("actual layer anchor")
        rows.append(h[0,position])
    handle=layer.register_forward_hook(hook)
    try:
        output=forward()
    finally:
        handle.remove()
    if len(rows)!=1 or rows[0].shape!=target_key.shape:
        raise ValueError("one matched target")
    target=target_key.detach().to(rows[0])
    if not bool(torch.isfinite(target).all()):raise ValueError("finite target")
    key_loss=(rows[0]-target).square().mean()
    base=base_loss(output)
    loss=base+key_weight*key_loss
    if loss.ndim or not bool(torch.isfinite(loss)):raise ValueError("finite scalar objective")
    return loss,dict(base=base.detach(),key=key_loss.detach())
