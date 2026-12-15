"""Source-owner parity for the directed triadic spectral credit weld.

No production Fourier backend or native FP32 equivalence claim.
"""
import math,unittest
from itertools import product
import torch
from models.trialectic_wave_prior import wave3,directed_trialectic_invariants

class FourierCredit(unittest.TestCase):
    def test_exact_eisenstein_orientation(self):
        for x in product(range(-2,3),repeat=3):
            for y in product(range(-2,3),repeat=3):
                a,b,c=x;A,B,C=y
                u,v=a-c,b-c;U,V=A-C,B-C
                q0=u*(U-V)+v*V
                q1=v*(U-V)-u*V+v*V
                dc=sum(x)*sum(y)
                actual=(dc+2*q0-q1,dc-q0-q1,dc-q0+2*q1)
                expected=(3*(a*A+b*B+c*C),3*(a*B+b*C+c*A),3*(a*C+b*A+c*B))
                self.assertEqual(actual,expected)
    def test_original_phase_and_credit(self):
        g=torch.Generator().manual_seed(369)
        x=torch.randn(64,12,3,dtype=torch.float64,generator=g,requires_grad=True)
        y=torch.randn(64,12,3,dtype=torch.float64,generator=g,requires_grad=True)
        w=torch.randn(64,12,3,dtype=torch.float64,generator=g)
        actual=directed_trialectic_invariants(x,y)
        d,e,f=wave3(x).unbind(-1);D,E,F=wave3(y).unbind(-1)
        u=e*E+f*F;v=e*F-f*E
        reconstructed=torch.stack((d*D+u,d*D-.5*u+math.sqrt(3)/2*v,
            d*D-.5*u-math.sqrt(3)/2*v),-1)
        torch.testing.assert_close(actual,reconstructed,atol=1e-13,rtol=1e-13)
        a=torch.autograd.grad((actual*w).sum(),(x,y),retain_graph=True)
        b=torch.autograd.grad((reconstructed*w).sum(),(x,y))
        for p,q in zip(a,b):torch.testing.assert_close(p,q,atol=1e-13,rtol=1e-13)
if __name__=="__main__":unittest.main()
