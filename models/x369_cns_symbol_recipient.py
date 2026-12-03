"""Reverse transfer into the same compact CNS recurrent operator.

The recipient consumes only its own causal symbol stream. A finite, pinned
common token/event dictionary is an engineering interface, not fly speech.
No LILA call or teacher tensor is needed for ordinary forward. Core learning
is optional and uses the actual retained shared/tile parameters; no change
to topology or claims about a living animal.
"""
import copy,math
import torch
from torch import nn
from torch.nn import functional as F
from models.x369_reduced_connectome import ReducedConnectome
from scripts.x369_teacher_geometry import chart_loss,relational_loss

class CnsSymbolRecipient(nn.Module):
    def __init__(self,source_core,vocab_size,*,train_core=False):
        super().__init__()
        if not isinstance(source_core,ReducedConnectome) or type(vocab_size)is not int or vocab_size<2 or type(train_core)is not bool:
            raise ValueError("admitted compact source and explicit common vocabulary")
        # Never overwrite the original teacher or the embodied checkpoint.
        self.core=copy.deepcopy(source_core);self.core.requires_grad_(train_core)
        self.vocab_size=vocab_size
        ref=self.core.B
        self.input_map=nn.Embedding(vocab_size,ref.shape[1]).to(ref)
        self.output_map=nn.Linear(self.core.n,vocab_size).to(ref)

    def forward(self,ids,state=None):
        if (ids.ndim!=2 or not ids.numel() or ids.dtype!=torch.long
                or ids.device!=self.core.B.device or not ((ids>=0)&(ids<self.vocab_size)).all()):
            raise ValueError("causal symbol word")
        b,t=ids.shape
        z=self.core.reset(b) if state is None else state
        if z.shape!=(self.core.n,b) or not torch.isfinite(z).all():raise ValueError("carried CNS state")
        keys=[];logits=[]
        for i in range(t):
            z,_=self.core.sensor_step(z,self.input_map(ids[:,i]).tanh().T)
            key=z.T;keys.append(key);logits.append(self.output_map(key))
        return torch.stack(logits,1),torch.stack(keys,1),z

def reverse_objective(recipient,ids,targets,*,teacher_keys=None,teacher_chart=None,
                      cns_chart=None,geometry_weight=0.,relation_weight=0.,
                      core_identity=None):
    """Causal next-symbol CE plus optional detached LILA state geometry.
    Caller binds source revision, train-only event anchors and tokenizer.
    No answer tokens in the corresponding causal teacher key. No teacher
    optimizer or live donor. Returned loss is suitable for existing
    gradient or signed objective replay, not a separate optimizer.
    """
    if not core_identity or any(not math.isfinite(x) or x<0 for x in (geometry_weight,relation_weight)):
        raise ValueError("pinned training revision and weights")
    if targets.shape!=ids.shape or targets.dtype!=torch.long or targets.device!=ids.device:
        raise ValueError("shifted symbol targets")
    mask=targets!=-100
    if not bool(mask.any()) or not bool(((targets[mask]>=0)&(targets[mask]<recipient.vocab_size)).all()):
        raise ValueError("registered next-symbol targets")
    logits,keys,_=recipient(ids)
    base=F.cross_entropy(logits.flatten(0,1),targets.flatten())
    loss=base;terms=dict(symbol_ce=base.detach())
    if geometry_weight or relation_weight:
        if (teacher_keys is None or teacher_keys.ndim!=3 or teacher_keys.shape[:2]!=ids.shape
                or teacher_keys.device!=keys.device or teacher_keys.dtype!=keys.dtype
                or not torch.isfinite(teacher_keys).all()):
            raise ValueError("matched detached causal LILA keys")
        h=keys[mask];t=teacher_keys.detach()[mask]
        if geometry_weight:
            if teacher_chart is None or cns_chart is None:raise ValueError("frozen train chart")
            g=chart_loss(h,t,teacher_chart,cns_chart)
            loss=loss+geometry_weight*g;terms["chart"]=g.detach()
        if relation_weight:
            r=relational_loss(h,t)
            loss=loss+relation_weight*r;terms["relation"]=r.detach()
    if not torch.isfinite(loss):raise FloatingPointError("nonfinite reverse objective")
    return loss,terms

@torch.no_grad()
def generate(recipient,prefix,steps):
    """Standalone greedy symbol continuation, no LILA or alignment asset."""
    if type(steps)is not int or steps<1:raise ValueError("bounded continuation")
    logits,_,z=recipient(prefix)
    out=[]
    for i in range(steps):
        token=logits[:,-1].argmax(-1,keepdim=True);out.append(token)
        if i+1<steps:logits,_,z=recipient(token,z)
    return torch.cat(out,1)
