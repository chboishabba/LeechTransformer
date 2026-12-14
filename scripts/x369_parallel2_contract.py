"""CPU-only parallel2 ABI proof obligations; original Leech-LILA / DASHI port."""
import math, struct

def parallel2_extents(push,groups):
    if len(push)!=44:raise ValueError("parallel2 push ABI")
    B,T,D,E,K,W,R,cap,start,count,capture=struct.unpack("<7If3I",push)
    if not (B>0 and T>0 and 3<=D<=384 and D%3==0 and 2<=E<=16 and K==2
            and 1<=W<=1536 and 0<=R<=D and math.isfinite(cap) and cap>=0
            and start<T and 0<count<=T-start and capture in (0,1) and tuple(groups)==(B,1,1)):
        raise ValueError("parallel2 source geometry")
    bank=3*D*W+W+D+(3*D*D+D if R==0 else 4*D*R+D)
    N=B*T
    words=(N*D,6*D+1+E+E*bank,B*E*D,N*D,N*(3*K+2),
           N*E*(W+(R or D)),N*(D+2),N*(E+K)*D if capture else 1)
    # All nonnegative intermediates used by the GLSL are bounded by
    # the corresponding full extent, with the inactive retained address
    # still evaluated as uint before its branch.
    if max(*words,N*(E+K)*D,start+count)>=2**32:
        raise ValueError("parallel2 uint32 address domain")
    return words

SHARED_BYTES=4*(16+2+2+2+2*1536+3*2*384+128+1+1+2*2*18)

def validate_parallel2(stage,slots,limits):
    if len(stage.ports)!=8:raise ValueError("parallel2 eight binding ABI")
    words=parallel2_extents(stage.push,stage.groups)
    for i,(port,n) in enumerate(zip(stage.ports,words)):
        _,_,_,dtype,size=slots[port.name]
        if str(dtype)!=("uint32" if i==4 else "float32") or size!=4*n:
            raise ValueError("parallel2 descriptor extent/type binding "+str(i))
        if port.access!=("r" if i in (0,1,5,6) else "rw"):
            raise ValueError("parallel2 descriptor access binding "+str(i))
    if (limits.maxComputeSharedMemorySize<SHARED_BYTES or limits.maxComputeWorkGroupInvocations<128
            or limits.maxComputeWorkGroupSize[0]<128):
        raise ValueError("parallel2 shared/workgroup device limit")
    return words
