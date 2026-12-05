"""Independent algebraic/numerical fixture, not a native model test.
Reproduces the exact rational general-RHS identity and the synthetic
adaptive-cut bound/minimum-count checks recorded Dec 2. No checkpoints,
neural execution, GPU, Agda or CI. Run with a 90s external timeout.
"""
import itertools,json
import numpy as np
import sympy as sp

def check():
    rng=np.random.default_rng(369)
    exact=0
    for m,d in ((1,3),(2,5),(3,6)):
        for k in range(16):
            A=sp.Matrix(rng.integers(-3,4,size=(m,d)).tolist())
            if k%4==0 and m>1:A[1,:]=A[0,:]
            g=sp.Matrix(rng.integers(-5,6,size=d).tolist());lam=sp.Rational(k+1,7)
            z=(A*A.T+lam*sp.eye(m)).inv()*A*g
            x=(g-A.T*z)/lam
            assert (A.T*A+lam*sp.eye(d))*x==g
            exact+=1
    checks=optimal=0;max_ratio=0.
    for n in range(1,17):
        for _ in range(128):
            s=rng.normal(0,2,n);v=rng.normal(size=(n,5))
            delta=rng.uniform(0,2,n);eps=rng.uniform(0,2,n)
            e=rng.uniform(-1,1,n)*delta
            dv=rng.normal(size=v.shape)
            dv=dv/np.maximum(np.linalg.norm(dv,axis=1,keepdims=True),1e-30)*eps[:,None]*rng.uniform(0,1,(n,1))
            a=np.exp(s-s.max());a/=a.sum()
            rad=np.linalg.norm(v,axis=1);M=(rad+eps).max()
            debt=a*(np.expm1(delta)*(rad+M)+np.exp(delta)*eps)
            lower=(a*np.exp(-delta)).sum()
            order=np.argsort(-debt[:-1],kind="stable")
            k=int(rng.integers(n))
            mask=np.zeros(n,dtype=bool);mask[-1]=True;mask[order[:k]]=True
            w=a*np.exp(e*mask)
            y=(w[:,None]*(v+dv*mask[:,None])).sum(0)/w.sum()
            w0=a*np.exp(e);y0=(w0[:,None]*(v+dv)).sum(0)/w0.sum()
            bound=debt[~mask].sum()/lower
            err=np.linalg.norm(y-y0)
            assert err<=bound+1e-11
            if bound>0:max_ratio=max(max_ratio,err/bound)
            checks+=1
            if n<=8:
                tails=np.r_[np.cumsum(debt[order][::-1])[::-1],0.]
                b=rng.uniform(0,1)*tails[0] if n>1 else 0.
                want=int(np.sum(tails>b))
                actual=min(j for j in range(n) if any(
                    sum(debt[i] for i in range(n-1) if i not in sub)<=b+1e-14
                    for sub in itertools.combinations(range(n-1),j)))
                assert want==actual
                optimal+=1
    return dict(exact_rational_general_rhs=exact,randomized_cut_bounds=checks,
        exhaustive_support_min_count=optimal,max_actual_over_bound=float(max_ratio),
        native_model_executed=False,kernel_accepted=False)
if __name__=="__main__":print(json.dumps(check(),indent=2))
