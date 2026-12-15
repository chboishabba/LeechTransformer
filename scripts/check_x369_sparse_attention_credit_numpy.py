"""Independent real-arithmetic attention-credit reference (NumPy FP64 sanity).
Original Leech-LILA: Anatolii Kornienko; DASHI SubQ-inspired residual
extension; no proprietary SSA identity or native training claim.
"""
import numpy as np

def evaluate(K,V,scale,idx,q):
    s=scale*K[idx]@q; p=np.exp(s-s.max()); p/=p.sum()
    v=p@V[idx]; k=p@K[idx]
    J=scale*((V[idx]-v).T*p)@(K[idx]-k)
    return v,k,J

def main():
    rng=np.random.default_rng(369)
    nchecks=0; maxratio=0.; maxfd=0.
    for _ in range(512):
        n=int(rng.integers(2,80)); d=int(rng.integers(1,13)); m=int(rng.integers(1,13))
        K=rng.normal(size=(n,d)); V=rng.normal(size=(n,m)); q=rng.normal(size=d); scale=float(rng.uniform(.1,2))
        R=rng.permutation(n)[:int(rng.integers(1,n))]; O=np.setdiff1d(np.arange(n),R)
        s=scale*K@q; p=np.exp(s-s.max()); p/=p.sum(); delta=p[O].sum()
        y,k,J=evaluate(K,V,scale,np.arange(n),q)
        yr,kr,Jr=evaluate(K,V,scale,R,q); yo,ko,Jo=evaluate(K,V,scale,O,q)
        vcap=np.linalg.norm(V,axis=1).max(); kcap=np.linalg.norm(K,axis=1).max()
        bound=scale*vcap*kcap*(2*delta+4*delta*(1-delta))
        err=np.linalg.norm(J-Jr,2)
        mix=(1-delta)*Jr+delta*Jo+scale*delta*(1-delta)*np.outer(yr-yo,kr-ko)
        assert np.allclose(J,mix,rtol=1e-10,atol=1e-10); nchecks+=1
        assert err<=bound+1e-10; nchecks+=1
        assert np.linalg.norm(y-yr)<=2*vcap*delta+1e-10; nchecks+=1
        u=rng.normal(size=d); u/=np.linalg.norm(u)
        fd=(evaluate(K,V,scale,np.arange(n),q+1e-5*u)[0]-evaluate(K,V,scale,np.arange(n),q-1e-5*u)[0])/2e-5
        e=np.linalg.norm(fd-J@u); assert e<1e-6; nchecks+=1
        maxratio=max(maxratio,err/bound); maxfd=max(maxfd,e)
    print(nchecks,maxratio,maxfd)

if __name__=="__main__":
    main()
