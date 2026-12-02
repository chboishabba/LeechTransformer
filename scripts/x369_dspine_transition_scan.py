"""Paper9-inspired ordered scan of frozen DSpine candidate transitions.
DASHI extension; original DSpine Zhang et al. arXiv:2609.36173v2.
Classical associative parallel prefix scan (Blelloch); not prime arithmetic.
"""
import torch


def compact_rows(scores):
    if scores.ndim!=3 or scores.shape[0]<1 or scores.shape[1]!=scores.shape[2] or scores.shape[1]<1 or not bool(torch.isfinite(scores).all()):
        raise ValueError("finite [positions,K,K] cache")
    return scores.argmax(-1)


def check(maps,start):
    if maps.ndim!=2 or min(maps.shape)<1 or maps.dtype!=torch.long or type(start)is not int or not 0<=start<maps.shape[1] or not bool(((maps>=0)&(maps<maps.shape[1])).all()):
        raise ValueError("fixed finite index carrier")


def serial(maps,start):
    check(maps,start)
    out=[]
    for row in maps:
        start=int(row[start])
        out.append(start)
    return maps.new_tensor(out)


def scan(maps,start):
    """Work-efficient balanced up/down scan, ordered noncommutative maps.
    O(BK) gather elements, O(log B) dependency levels, padded identities.
    Scores frozen; same deterministic row argmax policy as serial.
    All map buffers and GPU launch overhead must be charged.
    """
    check(maps,start)
    b,k=maps.shape
    n=1<<(b-1).bit_length()
    identity=torch.arange(k,device=maps.device,dtype=maps.dtype)
    leaves=torch.cat((maps,identity.expand(n-b,k)),0)
    levels=[leaves]
    while len(levels[-1])>1:
        left,right=levels[-1][::2],levels[-1][1::2]
        levels.append(right.gather(1,left))
    prefix=identity[None]
    for level in reversed(levels[:-1]):
        right=level[::2].gather(1,prefix)
        prefix=torch.stack((prefix,right),1).reshape(-1,k)
    return maps.gather(1,prefix[:b,start:start+1]).squeeze(1)


@torch.no_grad()
def tiled_maps(source,l,states,features,previous_ids,current_ids,table,head,norm,tile):
    """Score only candidate columns; retain row winners, not dense scores.
    source is x369_dspine_source.SourceInjection, receiver state fixed.
    previous/current IDs each [B,K], including repeated anchor if needed.
    Tile predecessor rows; do not commute RMSNorm through the head.
    """
    if previous_ids.shape!=current_ids.shape or previous_ids.ndim!=2 or len(states)!=len(previous_ids) or len(features)!=len(states) or type(tile)is not int or tile<1:
        raise ValueError("fixed candidate sets and tile")
    b,k=previous_ids.shape
    if not b or not k:raise ValueError("nonempty bank")
    rows=[]
    for lo in range(0,k,tile):
        pred=table[previous_ids[:,lo:lo+tile]]*(source.rank**.5)
        h=source.last_write(l,states[:,None],features[:,None],pred)
        scores=norm(h)@head[current_ids].transpose(-1,-2)
        if not bool(torch.isfinite(scores).all()):raise ValueError("nonfinite score")
        rows.append(scores.argmax(-1))
    return torch.cat(rows,1)
