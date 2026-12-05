"""Independent FP64 pullback and complete layer-boundary reference.
Not a native shader execution or integrated repository test.
"""
import numpy as np

def main():
    rng=np.random.default_rng(41);checks=0;maxerr=0.
    def check(a,b):
        nonlocal checks,maxerr
        np.testing.assert_allclose(a,b,atol=2e-10,rtol=2e-10)
        maxerr=max(maxerr,float(np.max(np.abs(a-b))));checks+=1
    for D in (3,12,24,72):
      for W in (7,16):
       for R in (0,5):
        for E in (2,4):
         for B in (1,3):
          for T in (1,7):
            x=rng.normal(size=(B,T,D));h=rng.normal(size=(B,T,E,D));s=rng.choice([-1.,0.,1.],size=(B,T,E,1))
            a,b,c=np.moveaxis(np.roll(x.reshape(B,T,D//3,3),-1,axis=-1),-1,0)
            A,Bh,C=np.moveaxis(h.reshape(B,T,E,D//3,3),-1,0)
            u,v,z=rng.normal(size=(3,D//3))
            old=(u*(a[:,:,None,:]*A+b[:,:,None,:]*Bh+c[:,:,None,:]*C)+v*(a[:,:,None,:]*Bh+b[:,:,None,:]*C+c[:,:,None,:]*A)+z*(a[:,:,None,:]*C+b[:,:,None,:]*A+c[:,:,None,:]*Bh)).sum(-1)
            q=np.stack((u*a+v*c+z*b,u*b+v*a+z*c,u*c+v*b+z*a),-1).reshape(B,T,D)
            check(old,np.einsum('btd,bted->bte',q,h))
            ax=rng.normal(size=(E,D,W));ah=rng.normal(size=(E,D,W));bias=rng.normal(size=(E,W))
            first=np.einsum('bted,edw->btew',s*x[:,:,None,:],ax)+np.einsum('bted,edw->btew',s*h,ah)+bias
            check(first,s*(np.einsum('btd,edw->btew',x,ax)+np.einsum('bted,edw->btew',h,ah))+bias)
            n=R or D;th,tx,ty=rng.normal(size=(3,E,D,n));y=rng.normal(size=h.shape)
            original=np.einsum('bted,edr->bter',s*h,th)+np.einsum('bted,edr->bter',s*x[:,:,None,:],tx)+np.einsum('bted,edr->bter',y,ty)
            factored=np.einsum('bted,edr->bter',s*h,th)+np.einsum('bted,edr->bter',y,ty)+s*np.einsum('btd,edr->bter',x,tx)
            check(original,factored)
            matrices=rng.normal(scale=.1,size=(5,D,D));initial=x[:,0];states=[initial]
            for m in matrices:states.append(np.tanh(states[-1]@m))
            for k in range(len(matrices)):
                changed=matrices.copy();changed[k,0,0]+=.01
                full=initial
                for m in changed:full=np.tanh(full@m)
                suffix=states[k]
                for m in changed[k:]:suffix=np.tanh(suffix@m)
                check(full,suffix)
    print(dict(cases=128,checks=checks,max_abs=maxerr,scope='independent ideal-real FP64 transcription; no shader or kernel execution'))
if __name__=='__main__':main()
