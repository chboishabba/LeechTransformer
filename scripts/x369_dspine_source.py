"""DSpine v2 source-equation reference, separate from DASHI adaptations.
Zhang, Chen, Sun, Gu, Qiao, Sun, Jiang, arXiv:2609.36173v2,
sections 4.1-4.5 and Appendix A. No upstream code copied.
Original Leech-LILA: Anatolii Kornienko. This is not full drafter training,
target-feature fusion, serving kernels or the authors' sampled decoder.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def unit(x):
    n=x.norm(dim=-1,keepdim=True)
    if not bool(torch.isfinite(n).all() and (n>0).all()):
        raise ValueError("nonzero finite direction")
    return x/n


@torch.no_grad()
def transfer_table(head,rank):
    if head.ndim!=2 or type(rank)is not int or not 1<=rank<=min(head.shape):
        raise ValueError("head and rank")
    x=unit(head)
    mu=x.mean(0)
    x=x-mu
    _,s,vh=torch.linalg.svd(x,full_matrices=False)
    if not bool((s[:rank]>s[0]*max(x.shape)*torch.finfo(x.dtype).eps).all()):
        raise ValueError("positive resolved retained scatter spectrum")
    p=vh[:rank]
    return unit((x@p.T)/s[:rank]),p,mu,s[:rank].square()


class SourceInjection(nn.Module):
    """Equations 4-5: shared A,Gq,Gp,b and layer-specific R,W.
    Message dimension explicitly supplied; RMS is literal no-epsilon
    formula, normalization refuses zero feature. Numerical source epsilon
    and exact other initializers are not asserted.
    """
    def __init__(self,projection,depth,message_width):
        super().__init__()
        r,d=projection.shape
        if depth<1 or message_width<1:raise ValueError("width/depth")
        self.rank=r
        kw=dict(device=projection.device,dtype=projection.dtype)
        self.read=nn.ModuleList(nn.Linear(d,r,bias=False,**kw) for _ in range(depth))
        self.write=nn.ModuleList(nn.Linear(message_width,d,bias=False,**kw) for _ in range(depth))
        self.A=nn.Linear(r,message_width,bias=False,**kw)
        self.Gq=nn.Linear(r,message_width,bias=False,**kw)
        self.Gp=nn.Linear(r,message_width,bias=False,**kw)
        self.b=nn.Parameter(torch.zeros(message_width,**kw))
        with torch.no_grad():
            for m in self.read:m.weight.copy_(projection)
            for m in self.write:m.weight.zero_()
            self.Gp.weight.zero_()

    def feature(self,l,u):
        return math.sqrt(self.rank)*unit(self.read[l](u))

    def last_write(self,l,u,z,pred):
        gate=torch.sigmoid(self.Gq(z)+self.Gp(pred)+self.b)
        return u+u.square().mean(-1,keepdim=True).sqrt()*self.write[l](gate*self.A(pred))

    def forward(self,l,u,anchor,substitute=None,mask=None):
        # u includes anchor at position zero; anchor is unchanged.
        z=self.feature(l,u)
        pred=torch.cat((anchor.unsqueeze(-2),z[...,1:-1,:]),-2)
        if substitute is not None:
            if substitute.shape!=pred.shape or mask is None or mask.shape!=pred.shape[:-1] or mask.dtype!=torch.bool:
                raise ValueError("explicit scheduled substitution mask")
            pred=torch.where(mask[...,None],substitute,pred)
        h=self.last_write(l,u[...,1:,:],z[...,1:,:],pred)
        return torch.cat((u[...,:1,:],h),-2)

    def pair_scores(self,l,u,z,predecessors,candidates,table,head,final_norm):
        """Last-write cache for one position, rows predecessor candidates.
        Keep original u and z; recompute BOTH gate and message.
        Return scores on the supplied initial candidate vocabulary rows.
        """
        pred=math.sqrt(self.rank)*table[predecessors]
        h=self.last_write(l,u,z,pred)
        return final_norm(h)@head[candidates].T


def embedding_loss(features,targets,weights):
    """Eq6; features are post-injection projected states [L,...,r]."""
    if features.shape[1:]!=targets.shape or weights.shape!=targets.shape[:-1]:
        raise ValueError("matched positions")
    return ((1-(unit(features)*unit(targets.detach())[None]).sum(-1))*weights).sum()


def dist_loss(logits,target_prob,labels,weights,alpha):
    """Eq7; labels are LOCAL candidate indices for restricted scores.
    Target probability may be restricted unnormalized mass. Refuse zero
    mass and absent/out-of-range truth; source policy for missing label
    not recovered. No implicit padding or candidate expansion.
    """
    if logits.shape!=target_prob.shape or labels.shape!=logits.shape[:-1] or weights.shape!=labels.shape or labels.dtype!=torch.long or not 0<=alpha<=1:
        raise ValueError("loss layout")
    p=target_prob.detach()
    mass=p.sum(-1,keepdim=True)
    if not bool(torch.isfinite(p).all() and (p>=0).all() and (mass>0).all() and ((labels>=0)&(labels<logits.shape[-1])).all()):
        raise ValueError("admitted probability and local labels")
    logq=logits.log_softmax(-1)
    ce=-logq.gather(-1,labels[...,None]).squeeze(-1)
    return (weights*(alpha*ce+(1-alpha)*(logq.exp()-p/mass).abs().sum(-1))).sum()
