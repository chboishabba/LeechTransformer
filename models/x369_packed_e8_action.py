"""Frozen packed E8 operator execution comparator, native device.
No master FP32 weights retained. Decode only bounded tile slabs.
This is a bandwidth/storage candidate, not a fused kernel speed claim.
"""
import torch
from torch import nn

class PackedE8Action(nn.Module):
    def __init__(self,ids,code,exponent,rank,chunk=256):
        super().__init__()
        from models.x369_dyadic_e8_tiles import decode
        k=rank//8
        if (type(rank)is not int or rank<24 or rank%24 or type(chunk)is not int or chunk<1
                or ids.ndim!=1 or ids.dtype!=torch.long or code.shape!=(ids.numel(),8,8)
                or ids.device!=code.device or not ((ids>=0)&(ids<k*k)).all()
                or torch.unique(ids).numel()!=ids.numel()):
            raise ValueError("packed tile carrier")
        # Validate code once, not on every recurrent action.
        decode(code,exponent)
        self.rank=rank;self.k=k;self.chunk=chunk
        self.register_buffer("ids",ids.clone())
        self.register_buffer("code",code.clone())
        self.register_buffer("exponent",exponent.clone())

    def forward(self,x):
        if self.training or torch.is_grad_enabled():raise ValueError("frozen packed execution only")
        if x.dtype!=torch.float32 or x.ndim!=2 or x.shape[0]!=self.rank or x.device!=self.code.device:
            raise ValueError("packed state layout")
        z=x.reshape(self.k,8,-1);out=torch.zeros_like(z)
        for lo in range(0,self.ids.numel(),self.chunk):
            hi=min(lo+self.chunk,self.ids.numel());ids=self.ids[lo:hi]
            # Float32 result; FP64 decode avoids intermediate overflow/
            # underflow. Actual device rounding is separately measured.
            v=torch.ldexp(self.code[lo:hi].double(),
                self.exponent[lo:hi].to(torch.int32)[:,None,None]-1).float()
            out.index_add_(0,ids//self.k,torch.bmm(v,z[ids%self.k]))
        return out.reshape_as(x)

    def bytes(self):
        return sum(v.numel()*v.element_size() for v in (self.ids,self.code,self.exponent))
