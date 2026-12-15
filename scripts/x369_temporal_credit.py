"""Causal streamed contraction of original restricted Dust activation credit.

Let L_s = loss_s - population_mean_s and Z_t = noise_t outer [x_t,1].
Original discounted future credit sum_t Z_t sum_{s>=t} gamma^(s-t)L_s
equals sum_s L_s E_s with E_s=gamma E_{s-1}+Z_s.
Use tiled triangular contraction within each chunk and carry only E and
the accumulated update across chunks. No reverse-time pass or AD tape.
Not a full-model gradient or a new training objective.
"""
import math
import torch

class TemporalCredit:
    def __init__(self,k,b,out_width,in_width,*,gamma,sigma,device,dtype,max_state_bytes):
        if not all(type(v) is int and v>0 for v in (k,b,out_width,in_width,max_state_bytes)):
            raise ValueError("positive credit dimensions and state budget")
        if k<2 or not math.isfinite(gamma) or not 0<=gamma<=1 or not math.isfinite(sigma) or sigma<=0:
            raise ValueError("original temporal credit policy")
        self.k,self.b,self.d,self.h=k,b,out_width,in_width
        self.gamma,self.sigma=gamma,sigma
        size=torch.empty((),dtype=dtype).element_size()
        # State plus update accumulator; temporary contractions separately
        # charged by actual GPU peak and the selected chunk size.
        self.state_bytes=(k*b*out_width*(in_width+1)+out_width*(in_width+1))*size
        if self.state_bytes>max_state_bytes:raise ValueError("temporal credit state exceeds budget")
        self.E=torch.zeros(k,b,out_width,in_width+1,device=device,dtype=dtype)
        self.G=torch.zeros(out_width,in_width+1,device=device,dtype=dtype)
        self.count=0;self.chunks=0

    @torch.no_grad()
    def push(self,x,noise,losses):
        # Complete population at each temporal tile is essential for
        # the original centered loss. Never center individual lanes.
        if x.ndim!=3:raise ValueError("activation tile")
        m=x.shape[1]
        if (m<1 or x.shape!=(self.b,m,self.h) or noise.shape!=(self.k,self.b,m,self.d)
            or losses.shape!=(self.k,self.b,m) or any(t.device!=self.E.device or
                t.dtype!=self.E.dtype for t in (x,noise,losses))):
            raise ValueError("matched temporal credit tile")
        aug=torch.cat((x,torch.ones_like(x[...,:1])),-1)
        centered=losses-losses.mean(dim=0,keepdim=True)
        t=torch.arange(m,device=x.device)
        g=x.new_tensor(self.gamma)
        # Incoming eligibility contributes gamma^(s+1) at local s.
        incoming=(centered*g.pow(t+1)).sum(-1)
        self.G.add_(torch.einsum("kb,kbdh->dh",incoming,self.E))
        # Triangular within-tile credit, matrix multiplication rather
        # than a Python reverse-time loop. No cross-chunk loss storage.
        gap=t[:,None]-t[None,:]
        triangle=g.pow(gap.clamp_min(0))*(gap>=0)
        local=centered@triangle
        a=torch.einsum("kbt,kbtd->btd",local,noise)
        self.G.add_(torch.einsum("btd,bth->dh",a,aug))
        decay=g.pow(m-1-t)
        self.E.mul_(self.gamma**m).add_(torch.einsum("kbtd,bth->kbdh",noise*decay[None,None,:,None],aug))
        self.count+=m;self.chunks+=1

    def result(self):
        if not self.count:raise ValueError("empty temporal credit")
        out=self.G/(self.k*self.b*self.count*self.sigma)
        if not bool(torch.isfinite(out).all()):raise ValueError("nonfinite temporal credit")
        return out[:,:-1],out[:,-1]

def contract(x,noise,losses,gamma,sigma,chunk,max_state_bytes=256*1024**2):
    if type(chunk) is not int or chunk<1 or x.ndim!=3 or noise.ndim!=4:
        raise ValueError("explicit credit chunk")
    if x.shape[1]!=noise.shape[2] or losses.shape!=noise.shape[:3]:
        raise ValueError("full temporal source layout")
    owner=TemporalCredit(noise.shape[0],x.shape[0],noise.shape[-1],x.shape[-1],
        gamma=gamma,sigma=sigma,device=x.device,dtype=x.dtype,max_state_bytes=max_state_bytes)
    for lo in range(0,x.shape[1],chunk):
        owner.push(x[:,lo:lo+chunk],noise[:,:,lo:lo+chunk],losses[:,:,lo:lo+chunk])
    a,b=owner.result()
    return a,b,dict(credit_chunks=owner.chunks,credit_state_bytes=owner.state_bytes,
        credit_token_positions=owner.count,credit_reverse_time_pass=False,
        producer_still_full_probe=True)
