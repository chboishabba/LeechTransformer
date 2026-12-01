"""DSpine-inspired native draft primitives, not a source reproduction.
Zhang et al., arXiv:2609.36173v2 (10 Oct 2026), adjacent injection and
output-embedding supervision. Original Leech-LILA: Anatolii Kornienko.
Greedy verification follows speculative decoding prior art (Leviathan,
Kalman, Matias; Chen et al., 2023). DASHI extension uses existing
masked block and immutable prefix histories. No new default layers.
"""
import torch
from torch import nn
from torch.nn import functional as F


class AdjacentWrite(nn.Module):
    """Low-rank transfer chart, independent simultaneous writes.
    A DASHI candidate, not DSpine's exact gate parameterization.
    Only draft positions after the first receive an adjacent message.
    No mutation of prefix or ordinary causal target.
    """
    def __init__(self,width,rank):
        super().__init__()
        if not 1<=rank<=width:raise ValueError("rank")
        self.predict=nn.Linear(width,rank,bias=False)
        self.lift=nn.Linear(rank,width,bias=False)
        self.gate=nn.Linear(width,rank,bias=False)
        self.gain=nn.Parameter(torch.zeros(()))

    def forward(self,h,prefix):
        if h.ndim!=3 or not 0<=prefix<h.shape[1]:raise ValueError("draft boundary")
        features=self.predict(h[:,prefix:])
        prev=features[:,:-1]
        current=h[:,prefix+1:]
        changed=current+self.gain*self.lift(prev*torch.sigmoid(self.gate(current)))
        return torch.cat((h[:,:prefix+1],changed),dim=1),features

    def embedding_loss(self,features,target_embeddings):
        # Freeze the target chart for this loss; the target is a supplied
        # rank-dimensional output-embedding coordinate, not a learned
        # self-target. A corpus-derived fixed chart must be fitted separately.
        target=target_embeddings.detach().to(features)
        if target.shape!=features.shape:raise ValueError("matched embedding targets")
        return (1-F.cosine_similarity(features,target,dim=-1)).mean()


def greedy_commit(draft,target_choices,eos,budget):
    """Longest verified prefix, then target correction/bonus.
    choices[j] must be the target greedy choice on prefix+draft[:j].
    First mismatch and EOS terminate the candidate branch.
    """
    if type(budget)is not int or budget<1 or len(target_choices)!=len(draft)+1:
        raise ValueError("verification shape")
    emitted=[];accepted=0
    for i in range(min(len(draft)+1,budget)):
        t=target_choices[i]
        if t==eos:return emitted,accepted,True
        emitted.append(t)
        if i==len(draft) or t!=draft[i]:break
        accepted+=1
    return emitted,accepted,False


@torch.no_grad()
def verified_round(forward,prefix,draft,eos,budget):
    """Full causal target replay, no provisional cache survives.
    forward must produce ordinary causal logits, same fixed position
    origin as the serial reference. One target forward per round.
    Exact greedy equivalence conditional on prefix-consistent argmax.
    """
    if prefix.ndim!=2 or prefix.shape[0]!=1 or not prefix.shape[1] or draft.ndim!=2 or draft.shape[0]!=1 or draft.device!=prefix.device or draft.dtype!=prefix.dtype:
        raise ValueError("one immutable prefix and candidate block")
    ids=torch.cat((prefix,draft),1);y=forward(ids)
    if y.ndim!=3 or y.shape[:2]!=ids.shape or not bool(torch.isfinite(y).all()):
        raise ValueError("finite causal logits")
    choices=y[0,prefix.shape[1]-1:].argmax(-1).tolist()
    return greedy_commit(draft[0].tolist(),choices,eos,budget)


@torch.no_grad()
def native_draft(model,prefix,block,rounds,writes=None):
    """Reuse existing full masked block refinement; optional draft-only hooks.
    No cached hooks: the candidate-only source bypasses the full block
    boundary. Hook state is always restored, also on failure.
    """
    from scripts.x369_geometric_learning import refine
    handles=[];p=prefix.shape[1]
    try:
        if writes is not None:
            if len(writes)!=len(model.blocks):raise ValueError("one write per depth")
            def hook(write):
                def apply(_module,_args,out):
                    h,_=write(out[0],p)
                    return (h,*out[1:])
                return apply
            for layer,write in zip(model.blocks,writes):
                handles.append(layer.register_forward_hook(hook(write)))
        return refine(model,prefix,block,rounds,cached=False)
    finally:
        for h in handles:h.remove()
