"""Independent CPU recurrence fixture for the fixed executor.
Run locally with python -m scripts.check_x369_fixed_executor_reference.
Not the full HistoryOrbitMoE integration or gfx803 acceptance.
"""
import copy,json,torch
from torch import nn
from torch.nn import functional as F
from models.trialectic_wave_prior import rotate3,trialectic_router_invariants,directed_trialectic_invariants
from models.x369_fixed_recurrent_executor import PackedPorts,fixed_forward,begin_activity,finish_activity,set_mode
class MoE(nn.Module):
    def __init__(self,d=12,e=4,k=2,rank=None):
        super().__init__();self.d_model=d;self.num_experts=e;self.top_k=k;self.transition_rank=rank;self.route_geometry='c2_c3_residual';self.hyperfabric_residual=None;self.temperature=1.;self.history_cap=.8
        self.router=nn.Linear(2*d,1);self.orientation=nn.Linear(2*d,1);self.orientation.bias.requires_grad_(False);self.c3_residual_weight=nn.Parameter(torch.randn(1,2*d)*.02);self.expert_bias=nn.Parameter(torch.tensor([10.,8.,-8.,-10.]))
        self.experts=nn.ModuleList([nn.Sequential(nn.Linear(2*d,16),nn.GELU(),nn.Linear(16,d)) for _ in range(e)])
        self.transitions=nn.ModuleList([nn.Linear(3*d,d) if rank is None else nn.Sequential(nn.Linear(3*d,rank,bias=False),nn.Linear(rank,d)) for _ in range(e)])
    def select_source_experts(self,x,h):
        p=getattr(self,'_fixed_route_site',None)
        if p is not None and p[0] is x:
            _,ax,ph,u=p;base=torch.cat((ax[:,None,:].expand_as(h),h.abs()),-1);res=torch.cat((u[:,None,:].expand_as(h),directed_trialectic_invariants(ph[:,None,:].expand_as(h),h)),-1)
        else:
            z=torch.cat((x[:,None,:].expand_as(h),h),-1);base=z.abs();ph=rotate3(z[...,:self.d_model]);res=torch.cat((trialectic_router_invariants(ph),directed_trialectic_invariants(ph,h)),-1)
        score=self.router(base).squeeze(-1)+self.expert_bias;score=score+F.linear(res,self.c3_residual_weight).squeeze(-1);v,i=score.topk(self.top_k,dim=-1);return i,v.softmax(-1)
    def cap_history(self,h):
        return h*(self.history_cap/torch.linalg.vector_norm(h.double(),dim=-1,keepdim=True).clamp_min(1e-30)).clamp(max=1.).to(h.dtype)
    def local_transport(self,e,x,h,train_sign=False):
        z=torch.cat((x,h),-1);score=2*F.linear(z,self.orientation.weight,None);first=(z!=0).to(torch.int64).argmax(-1,keepdim=True);sign=torch.where(score==0,torch.sign(z.gather(-1,first)),torch.sign(score))
        if train_sign:
            soft=torch.tanh(score/self.temperature);sign=sign.detach()+(soft-soft.detach())
        cx,ch=sign*x,sign*h;yc=self.experts[e](torch.cat((cx,ch),-1));hc=self.transitions[e](torch.cat((ch,cx,yc),-1));return sign*yc,self.cap_history(sign*hc),sign
    def step(self,x,h,train_sign=False):
        mode=getattr(self,'_fixed_executor','source')
        if mode!='source':return (getattr(self,'_active_fixed_ports',None) or PackedPorts(self,mode)).step(x,h,train_sign)[:5]
        i,w=self.select_source_experts(x,h);out=torch.zeros_like(x);h1=h.clone();s=x.new_zeros(i.shape)
        for e in range(self.num_experts):
            p=(i==e).nonzero(as_tuple=False)
            if p.numel()==0:continue
            rows,slots=p.unbind(1);y,hh,ss=self.local_transport(e,x.index_select(0,rows),h[rows,e],train_sign);out=out.index_add(0,rows,y*w[rows,slots,None]);h1[rows,e]=hh;s[rows,slots]=ss.squeeze(-1).detach()
        return out,h1,i,s,w
    def forward(self,x,h=None,train_sign=False):
        if h is None:h=x.new_zeros(x.shape[0],self.num_experts,self.d_model)
        mode=getattr(self,'_fixed_executor','source')
        if mode!='source':return fixed_forward(self,x,h,train_sign,mode)
        a=[];b=[];c=[];d=[]
        for t in range(x.shape[1]):
            y,h,i,s,w=self.step(x[:,t],h,train_sign);a.append(y);b.append(i);c.append(s);d.append(w)
        return torch.stack(a,1),h,torch.stack(b,1),torch.stack(c,1),torch.stack(d,1)
class Block(nn.Module):
    def __init__(self,m):super().__init__();self.moe=m
class Owner(nn.Module):
    def __init__(self,m):super().__init__();self.blocks=nn.ModuleList([Block(m)])
    def forward(self,x):return self.blocks[0].moe(x)[0]
def main():
    torch.set_num_threads(1);torch.manual_seed(41);checks=0;maxerr=0.;cases=0
    def equal(a,b):
        nonlocal checks
        assert a==b;checks+=1
    def close(a,b,exact=False):
        nonlocal checks,maxerr
        if exact:assert torch.equal(a,b)
        else:
            torch.testing.assert_close(a,b,atol=2e-10,rtol=2e-9);maxerr=max(maxerr,float((a-b).detach().abs().max()))
        checks+=1
    for mode in ('packed_bmm','masked_linear','factored_bmm'):
     for rank in (None,4):
      for ste in (False,True):
       for batch in (1,3):
        for T in (1,5):
         a=MoE(rank=rank).double();b=copy.deepcopy(a);b._fixed_executor=mode
         x=torch.randn(batch,T,12,dtype=torch.float64);h=torch.randn(batch,4,12,dtype=torch.float64);x[0,0]=0;h[0]=0
         u=x.clone().requires_grad_();v=x.clone().requires_grad_();h0=h.clone().requires_grad_();h1=h.clone().requires_grad_();q=a(u,h0,ste);r=b(v,h1,ste)
         for j in range(5):close(q[j],r[j],j in (2,3))
         close(r[1][:,2:],h[:,2:],True)
         (q[0].square().sum()+q[1].square().sum()).backward();(r[0].square().sum()+r[1].square().sum()).backward();close(u.grad,v.grad);close(h0.grad,h1.grad)
         for (n,p),(_,z) in zip(a.named_parameters(),b.named_parameters()):
          if p.grad is None:equal(z.grad is None or bool((z.grad==0).all()),True)
          else:close(p.grad,z.grad)
         cases+=1
     for T in (1,4):
      a=Owner(MoE().double());b=copy.deepcopy(a);set_mode(b,mode);oa=torch.optim.AdamW(a.parameters(),lr=.001,weight_decay=.1);ob=torch.optim.AdamW(b.parameters(),lr=.001,weight_decay=.1)
      for j in range(2):
       x=torch.randn(2,T,12,dtype=torch.float64);oa.zero_grad(set_to_none=True);ob.zero_grad(set_to_none=True);a(x).square().sum().backward();begin_activity(b);b(x).square().sum().backward();finish_activity(b)
       for (n,p),(_,z) in zip(a.named_parameters(),b.named_parameters()):
        equal(p.grad is None,z.grad is None)
        if p.grad is not None:close(p.grad,z.grad)
       oa.step();ob.step()
       for (n,p),(_,z) in zip(a.named_parameters(),b.named_parameters()):close(p,z);equal(p in oa.state,z in ob.state)
       cases+=1
    print(json.dumps(dict(cases=cases,checks=checks,max_abs=maxerr,torch=str(torch.__version__),scope='isolated reproduced C3 source fixture; CPU only')))
if __name__=="__main__":main()
