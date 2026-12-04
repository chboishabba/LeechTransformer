import numpy as np
rng=np.random.default_rng(369)
count=0; maxfd=0.; maxratio=0.; maxkey=0.; maxvalue=0.
for _ in range(512):
    n=int(rng.integers(2,80)); d=int(rng.integers(1,13)); m=int(rng.integers(1,13)); sig=float(rng.uniform(.1,2))
    K=rng.normal(size=(n,d)); V=rng.normal(size=(n,m)); q=rng.normal(size=d)
    Kd=rng.normal(size=K.shape); Vd=rng.normal(size=V.shape); qd=rng.normal(size=q.shape); sd=float(rng.normal())
    R=rng.permutation(n)[:int(rng.integers(1,n))]; O=np.setdiff1d(np.arange(n),R); a=rng.normal(size=m)
    s=sig*K@q; ds=sd*(K@q)+sig*(Kd@q+K@qd)
    def bank(I):
        p=np.exp(s[I]-s[I].max()); p/=p.sum(); y=p@V[I]; z=p@Vd[I]; mu=p@ds[I]; C=(p*(ds[I]-mu))@V[I]
        vg=np.zeros_like(V); kg=np.zeros_like(K); vg[I]=p[:,None]*a; kg[I]=sig*(p*((V[I]-y)@a))[:,None]*q
        return p,y,z,mu,C,vg,kg
    p,y,z,mu,C,vg,kg=bank(np.arange(n)); pr,yr,zr,mur,Cr,vgr,kgr=bank(R); po,yo,zo,muo,Co,_,_=bank(O)
    delta=p[O].sum(); vcap=np.linalg.norm(V,axis=1).max(); scap=np.abs(ds).max(); dcap=np.linalg.norm(Vd,axis=1).max(); Q=np.linalg.norm(q); A=np.linalg.norm(a)
    mixed=(zr+Cr)+delta*(zo-zr)+delta*(Co-Cr)+delta*(1-delta)*(yr-yo)*(mur-muo)
    assert np.allclose(z+C,mixed,rtol=1e-10,atol=1e-10); count+=1
    b=(2*dcap+6*vcap*scap)*delta; e=np.linalg.norm(z+C-zr-Cr); assert e<=b+1e-10; count+=1; maxratio=max(maxratio,e/b)
    def val(t):
        ss=(sig+t*sd)*(K+t*Kd)@(q+t*qd); pp=np.exp(ss-ss.max()); pp/=pp.sum(); return pp@(V+t*Vd)
    fd=(val(1e-6)-val(-1e-6))/2e-6; e=np.linalg.norm(fd-z-C); assert e<1e-6; count+=1; maxfd=max(maxfd,e)
    e=np.linalg.norm(vg-vgr,axis=1).sum(); b=2*A*delta; assert e<=b+1e-10; count+=1; maxvalue=max(maxvalue,e/b)
    e=np.linalg.norm(kg-kgr,axis=1).sum(); b=6*sig*Q*vcap*A*delta; assert e<=b+1e-10; count+=1; maxkey=max(maxkey,e/b)
    assert np.linalg.norm(y-yr)<=2*vcap*delta+1e-10; count+=1
print(dict(checks=count,maxfd=maxfd,maxratio=maxratio,maxkey=maxkey,maxvalue=maxvalue))
