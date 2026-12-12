"""Independent FP32 arithmetic check for resident model shader equations.

Not a SPIR-V compiler, physical Vulkan execution or full-model parity.
Original Leech-LILA Kornienko; DASHI source-port numerical fixture.
"""
import numpy as np, torch
from torch.nn import functional as F

def main():
    rng=np.random.default_rng(41);torch.set_num_threads(1)
    checks=0;maxerr={}
    def check(n,a,b,atol=5e-4,rtol=2e-3):
        nonlocal checks
        a=np.asarray(a);b=np.asarray(b)
        np.testing.assert_allclose(a,b,atol=atol,rtol=rtol)
        checks+=1;maxerr[n]=max(maxerr.get(n,0.),float(np.max(np.abs(a-b))))
    def tiled(a,b):
        M,K=a.shape;K2,N=b.shape;assert K==K2
        c=np.zeros((M,N),np.float32)
        for i in range(0,M,8):
            for j in range(0,N,8):
                d=np.zeros((min(M-i,8),min(N-j,8)),np.float32)
                for k in range(0,K,8):
                    for z in range(k,min(k+8,K)):
                        d+=a[i:i+8,z,None]*b[None,z,j:j+8]
                c[i:i+8,j:j+8]=d
        return c
    for B in (1,3):
      for T in (1,5,17):
       for D,H in ((24,1),(48,2),(72,3)):
        for V in (13,33,65):
            N=B*T;x=rng.normal(size=(N,D)).astype("f")
            w=rng.normal(scale=.05,size=(D,V)).astype("f");bias=rng.normal(scale=.05,size=V).astype("f")
            z=tiled(x,w)+bias;check("tiled_affine",z,x@w+bias)
            g=rng.normal(size=(N,D)).astype("f");ln_w=rng.normal(loc=1,scale=.1,size=D).astype("f")
            ln_b=rng.normal(scale=.1,size=D).astype("f")
            mu=g.mean(1,keepdims=True);var=((g-mu)**2).mean(1,keepdims=True)
            h=(g-mu)/np.sqrt(var+1e-5)*ln_w+ln_b
            check("layernorm",h,F.layer_norm(torch.from_numpy(g),(D,),torch.from_numpy(ln_w),torch.from_numpy(ln_b),1e-5).numpy())
            qkv=rng.normal(size=(B,T,3,D)).astype("f")
            A=np.linalg.qr(rng.normal(size=(24,24)))[0].astype("f")
            qkv[:,:,:2,:]=(qkv[:,:,:2,:].reshape(B,T,2,D//24,24)@A).reshape(B,T,2,D)
            q,k,v=[qkv[:,:,j,:].reshape(B,T,H,D//H).transpose(0,2,1,3) for j in range(3)]
            q0,k0,v0=map(torch.from_numpy,(q,k,v))
            target=F.scaled_dot_product_attention(q0,k0,v0,is_causal=True).numpy()
            actual=np.zeros_like(target)
            for t in range(T):
                score=(q[:,:,t:t+1,:]@k[:,:,:t+1,:].transpose(0,1,3,2))/np.sqrt(np.float32(D//H))
                p=np.exp(score-score.max(-1,keepdims=True));p/=p.sum(-1,keepdims=True)
                actual[:,:,t:t+1,:]=p@v[:,:,:t+1,:]
            check("causal_attention",actual,target)
            zz=tiled(h,w);y=rng.integers(V,size=N);mx=zz.max(1)
            ce=np.log(np.exp(zz-mx[:,None]).sum(1))+mx-zz[np.arange(N),y]
            zt=torch.from_numpy(zz);yt=torch.from_numpy(y)
            check("ce",ce,F.cross_entropy(zt,yt,reduction="none").numpy())
            e=np.exp(zz-(ce+zz[np.arange(N),y])[:,None]);e[np.arange(N),y]-=1
            grad=tiled(h.T,e)/N;et=zt.softmax(-1);et[torch.arange(N),yt]-=1
            check("head_credit",grad,(torch.from_numpy(h).T@et/N).numpy())
            bn=A/np.linalg.norm(A,axis=-1,keepdims=True);hh=h.reshape(N,D//24,24)
            geo=1-(hh/np.maximum(np.linalg.norm(hh,axis=-1,keepdims=True),1e-12)@bn.T).max(-1).mean(-1)
            tgeo=1-(F.normalize(torch.from_numpy(hh),dim=-1)@F.normalize(torch.from_numpy(A),dim=-1).T).max(-1).values.mean(-1)
            check("resonance",geo,tgeo.numpy())
    print(dict(cases=54,assertions=checks,max_abs=maxerr,scope="independent FP32 host formula transcription, not shader execution or repository tests"))

if __name__=="__main__":main()
