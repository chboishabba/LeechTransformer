"""Independent FP32 local-cut recurrence and FP64 relative credit reference.
Not compiled SPIR-V, actual LILA integration, or a performance benchmark.
"""
import numpy as np
from itertools import product


def main():
    rng=np.random.default_rng(369);checks=stable=refused=0;maxerr=0.
    def routes(x,h,theta,bias,k):
        score=(h*(x[:,None,:]*theta)).sum(-1)+bias
        ids=np.argsort(-score,axis=1,kind='stable')[:,:k]
        logits=np.take_along_axis(score,ids,axis=1)
        q=np.exp(logits-logits[:,:1]);q/=q.sum(-1,keepdims=True)
        return ids,q
    def mix(ids,values,w):
        out=np.zeros_like(values[:,0])
        for k in range(ids.shape[1]):
            slot=np.argsort(ids,axis=1)[:,k];row=np.arange(len(ids))
            out+=values[row,slot]*w[row,slot,None]
        return out
    def run(x,h,theta,bias,k):
        h=h.copy();states=[];ys=[]
        for u in x:
            ids,w=routes(u,h,theta,bias,k);row=np.arange(len(ids))[:,None]
            old=h[row,ids];v=np.tanh(u[:,None,:]+old)
            ys.append(mix(ids,v,w));states.append((u,h.copy(),ids,v))
            h[row,ids]=np.tanh(old+v)
        return np.stack(ys),h,states
    for B,T,E,D,K in product((1,3),(1,7,17),(2,4),(6,24),(1,2)):
        x=rng.normal(size=(T,B,D)).astype('f');h=rng.normal(size=(B,E,D)).astype('f')
        theta=rng.normal(size=D).astype('f');bias=rng.normal(size=E).astype('f')
        y,end,retained=run(x,h,theta,bias,K)
        for delta in (0.,.0001,.1,3.):
            q=theta.copy();q[0]+=delta
            actual,actual_end,actual_sites=run(x,h,q,bias,K)
            candidate=[];valid=True
            for u,h0,ids,values in retained:
                ii,w=routes(u,h0,q,bias,K)
                if not np.array_equal(ii,ids):valid=False;break
                candidate.append(mix(ii,values,w))
            same=all(np.array_equal(a[2],b[2]) for a,b in zip(retained,actual_sites))
            assert valid==same;checks+=1
            if valid:
                assert np.stack(candidate).tobytes()==actual.tobytes();checks+=1
                assert end.tobytes()==actual_end.tobytes();checks+=1;stable+=1
            else:refused+=1
        a=rng.normal(size=(T,B,11)).astype('f');r=rng.normal(size=y.shape).astype('f')
        W=rng.normal(size=(11,D)).astype('f');b=rng.normal(size=D).astype('f');W[0,0]+=.001
        full_y,_,_=run(x,h,theta,bias,K)
        actual=r+(full_y+np.float32(.6)*(a@W+b))
        reopened=r+(y+np.float32(.6)*(a@W+b))
        assert actual.tobytes()==reopened.tobytes();checks+=1
        if K==2:
            phi=rng.normal(size=(T,B,2,D));values=rng.normal(size=phi.shape)
            g=rng.normal(size=(T,B,D));w=rng.uniform(.01,.99,size=(T,B));ww=np.stack((w,1-w),-1)
            q=(values*g[:,:,None,:]).sum(-1);c=ww*(q-(ww*q).sum(-1,keepdims=True))
            direct=(c[...,None]*phi).sum((0,1,2))
            design=(phi[:,:,0]-phi[:,:,1]).reshape(-1,D)
            contrast=((values[:,:,0]-values[:,:,1])*g).sum(-1).ravel()
            folded=design.T@(w.ravel()*(1-w).ravel()*contrast)
            np.testing.assert_allclose(direct,folded,atol=1e-11,rtol=1e-11);checks+=1
            maxerr=max(maxerr,float(np.max(np.abs(direct-folded))))
    assert stable and refused;checks+=1
    print(dict(assertions=checks,stable_cells=stable,refused_cells=refused,max_credit_abs=maxerr))
if __name__=='__main__':main()
