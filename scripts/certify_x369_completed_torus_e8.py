"""Exact source-derived Fourier and E8 Weyl certificate (SymPy, CPU).
Original Leech-LILA Kornienko; classical Fourier and root reflections.
No repository regression, Agda kernel or learned-network receipt implied.
"""
from itertools import product
import sympy as s
import torch
from models.x369_completed_torus_e8 import A2_ROOT_PAIRS
from models.punctured_nine_wave_prior import SITES,FREQUENCY_PAIRS
from models.e8_root_prior import e8_roots

def certify():
    I=s.eye(8); J=s.ones(8); rt=s.sqrt(3); half=s.Rational(1,2)
    cos=[1,-half,-half]; sin=[0,rt/2,-rt/2]
    B=s.Matrix([[v*s.sqrt(2)/3 for a,b in FREQUENCY_PAIRS
        for v in (cos[(a*x+b*y)%3],sin[(a*x+b*y)%3])] for x,y in SITES])
    F=B[1:,:]; Q=(I+J/4)*F
    simp=lambda x:x.applyfunc(s.simplify)
    assert simp(B.T*B)==I and simp(B*B.T)==s.eye(9)-s.ones(9)/9
    assert simp(Q*Q.T)==I
    cols=[]; Ws=[]
    roots={tuple(int(v) for v in row) for row in (2*e8_roots(dtype=torch.float64)).tolist()}
    assert len(roots)==240
    for aa,bb in A2_ROOT_PAIRS:
        assert aa in roots and bb in roots
        a=s.Matrix(aa)/2;b=s.Matrix(bb)/2
        assert a.dot(a)==2 and b.dot(b)==2 and a.dot(b)==-1
        cols.extend([a/s.sqrt(2),(a+2*b)/s.sqrt(6)])
        Ws.append((I-a*a.T)*(I-b*b.T))
    U=s.Matrix.hstack(*cols);assert simp(U.T*U)==I
    W={};P={};shifts=list(product(range(3),repeat=2))
    for t in shifts:
        powers=[(a*t[0]+b*t[1])%3 for a,b in FREQUENCY_PAIRS]
        T=s.diag(*[s.Matrix([[cos[e],-sin[e]],[sin[e],cos[e]]]) for e in powers])
        w=I
        for z,e in zip(Ws,powers):w=w*z**e
        W[t]=w
        p=s.zeros(9)
        for i,(x,y) in enumerate(SITES):
            j=next(j for j,(u,v) in enumerate(SITES)
                   if (u-x+t[0])%3==0 and (v-y+t[1])%3==0)
            p[i,j]=1
        P[t]=p
        assert simp(p*B-B*T)==s.zeros(9,8)
        assert simp(w*U-U*T)==s.zeros(8)
        assert w.T*w==I
        assert all(tuple(w*s.Matrix(v)) in roots for v in roots)
        assert w.trace()==(8 if t==(0,0) else -1)
    for t,u in product(shifts,repeat=2):
        v=tuple((a+b)%3 for a,b in zip(t,u))
        assert W[t]*W[u]==W[v] and P[t]*P[u]==P[v]
    assert len({tuple(w) for w in W.values()})==9
    return dict(fourier_squares=9,weyl_squares=9,root_images=2160,
        group_compositions=81,faithful=True,nonidentity_trace=-1)

if __name__=="__main__":print(certify())
