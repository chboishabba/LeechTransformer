"""Exact bitwise tile dictionary and grouped directed action.

Paper 9 stable factor/bypass and CNS GeneratorMemory donor patterns.
Only identical complete FP words share a trainable generator. Singleton
words are private parameters; no new support, no approximate orbit claim.
Grouping by (destination,generator) reduces applications when reuse is
local; numerical accumulation order changes and requires native parity.
"""
import torch
from torch import nn

def payload(p):
    return sum(v.numel()*v.element_size() for v in p.values() if isinstance(v,torch.Tensor))

def words(v):
    return v.contiguous().view(torch.int32 if v.dtype==torch.float32 else torch.int64)

@torch.no_grad()
def share_exact(packet):
    r=packet["rank"];ids=packet["ids"];v=packet["values"];k=r//8
    if (type(r)is not int or r<24 or r%24 or ids.dtype!=torch.long or ids.ndim!=1
            or v.shape!=(ids.numel(),8,8) or v.dtype not in (torch.float32,torch.float64)
            or ids.device!=v.device or not torch.isfinite(v).all()
            or torch.unique(ids).numel()!=ids.numel() or not ((ids>=0)&(ids<k*k)).all()):
        raise ValueError("literal tile packet")
    if not ids.numel():return packet,dict(mode="literal",literal_bytes=payload(packet),shared_bytes=payload(packet),applications=0)
    w=words(v).reshape(-1,64)
    g,inverse=torch.unique(w,dim=0,sorted=True,return_inverse=True)
    values=g.contiguous().view(v.dtype).reshape(-1,8,8)
    key=(ids//k)*values.shape[0]+inverse
    keys,group=torch.unique(key,sorted=True,return_inverse=True)
    shared=dict(rank=r,layout="exact_dictionary_v1",values=values,
        src=ids%k,group=group,dst=keys//values.shape[0],gen=keys%values.shape[0])
    recovered=expand(shared)
    if not torch.equal(recovered["ids"],ids) or not torch.equal(words(recovered["values"]),words(v)):
        raise ValueError("source tile words")
    before,after=payload(packet),payload(shared)
    use=after<before
    return (shared if use else packet),dict(mode="dictionary" if use else "literal",
        literal_bytes=before,shared_bytes=after,incidences=ids.numel(),generators=values.shape[0],
        applications=keys.numel(),selected_bytes=after if use else before)

def expand(p):
    if p.get("layout")!="exact_dictionary_v1":return p
    k=p["rank"]//8;g=p["group"]
    return dict(rank=p["rank"],ids=p["dst"][g]*k+p["src"],values=p["values"][p["gen"][g]])

class SharedTileAction(nn.Module):
    def __init__(self,p):
        super().__init__()
        r=p["rank"];v=p["values"];k=r//8
        if (type(r)is not int or r<24 or r%24 or p.get("layout")!="exact_dictionary_v1"
                or v.ndim!=3 or v.shape[1:]!=(8,8) or not v.shape[0]
                or v.dtype not in (torch.float32,torch.float64) or not torch.isfinite(v).all()):
            raise ValueError("dictionary layout")
        src,group,dst,gen=(p[n] for n in ("src","group","dst","gen"))
        if (any(a.ndim!=1 or a.dtype!=torch.long or a.device!=v.device for a in (src,group,dst,gen))
                or src.shape!=group.shape or dst.shape!=gen.shape or not dst.numel()
                or not ((src>=0)&(src<k)).all() or not ((dst>=0)&(dst<k)).all()
                or not ((group>=0)&(group<dst.numel())).all()
                or not ((gen>=0)&(gen<v.shape[0])).all()
                or torch.unique(group).numel()!=dst.numel() or torch.unique(gen).numel()!=v.shape[0]
                or torch.unique(dst*v.shape[0]+gen).numel()!=dst.numel()
                or torch.unique(dst[group]*k+src).numel()!=src.numel()):
            raise ValueError("dictionary support")
        self.rank=r;self.k=k
        self.values=nn.Parameter(v.detach().clone())
        for name,t in zip(("src","group","dst","gen"),(src,group,dst,gen)):
            self.register_buffer(name,t.clone())

    def grouped_inputs(self,x):
        z=x.reshape(self.k,8,-1)
        return z.new_zeros((self.dst.numel(),8,z.shape[-1])).index_add(0,self.group,z[self.src])

    def forward(self,x):
        if x.ndim!=2 or x.shape[0]!=self.rank or x.dtype!=self.values.dtype or x.device!=self.values.device:
            raise ValueError("wave state")
        a=torch.bmm(self.values[self.gen],self.grouped_inputs(x))
        return x.new_zeros((self.k,8,x.shape[-1])).index_add(0,self.dst,a).reshape_as(x)

    def local_activity(self,x,y):
        # Pull the actual local post/pre products back to the shared
        # generator. No per-incidence 8x8 eligibility tensor.
        pre=self.grouped_inputs(x);post=y.reshape(self.k,8,-1)[self.dst]
        return torch.zeros_like(self.values).index_add(0,self.gen,torch.bmm(post,pre.transpose(1,2))/x.shape[-1])

    def bytes(self):
        return sum(a.numel()*a.element_size() for a in (self.values,self.src,self.group,self.dst,self.gen))
