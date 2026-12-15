"""Optional low-dimensional availability prior; no search policy or semantics.
Original Leech-LILA: Anatolii Kornienko, DOI 10.5281/zenodo.18784424.
DASHI extension: advisory bottleneck on existing PNF/world-model/OODA ports.
Source/ontology features and trial eligibility are externally supplied.
"""
import torch
from torch import nn
from torch.nn import functional as F


class AvailabilityPrior(nn.Module):
    def __init__(self, width, ontology_width, channels, rank=3):
        super().__init__()
        if any(type(x) is not int or x<1 for x in (width, ontology_width, channels, rank)):
            raise ValueError('positive dimensions')
        self.project=nn.Linear(width+ontology_width,rank)
        self.read=nn.Linear(rank,channels)

    def forward(self, hidden, ontology):
        # No semantic parsing here. Ontology coordinates are optional in
        # practice: use a pinned all-zero feature vector for the ablation.
        if hidden.shape[:-1]!=ontology.shape[:-1]:
            raise ValueError('matched external features')
        z=self.project(torch.cat((hidden,ontology),dim=-1))
        return z,self.read(z)


def observed_loss(logits, outcomes, eligible):
    """Score only actual adjudicated attempts in the declared channel.
    A denied, censored, or unattempted source is NOT a negative label.
    Zero = failed eligible attempt, not proof of nonexistence. Targets
    describe findability within a declared time, access and cost budget.
    """
    if logits.shape!=outcomes.shape or logits.shape!=eligible.shape or eligible.dtype!=torch.bool:
        raise ValueError('matched trial fields')
    if not bool(torch.isfinite(logits).all()):raise ValueError('finite predictions')
    y=outcomes[eligible].detach().to(logits)
    if not bool(((y==0)|(y==1)).all()):raise ValueError('binary adjudicated outcomes')
    if not y.numel():return logits.sum()*0
    return F.binary_cross_entropy_with_logits(logits[eligible],y)


def calibration(logits, outcomes, eligible):
    """Return channel-specific denominators; no penalty on unknown cells."""
    observed_loss(logits,outcomes,eligible)
    if logits.ndim!=2:raise ValueError('rows by channel')
    p=logits.detach().sigmoid();result=[]
    for c in range(logits.shape[1]):
        mask=eligible[:,c];n=int(mask.sum())
        result.append(dict(observed=n,total=len(mask),brier=float((p[mask,c]-outcomes[mask,c].to(p)).square().mean()) if n else None))
    return result
