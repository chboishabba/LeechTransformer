import unittest
import numpy as np
from x369_signed_port_obstruction import transport
class SignedPortObstruction(unittest.TestCase):
    def test_bidi_transposition(self):
        a=np.array([[[0,3],[1,2]]]);b=np.array([[[3,0],[1,2]]])
        s=np.array([[[-1,1],[1,-1]]]);t=np.array([[[1,-1],[1,-1]]])
        p,q=transport(a,s,b,t)
        self.assertEqual(p.tolist(),[[[1,0],[0,1]]]);self.assertEqual(q.tolist(),p.tolist())
    def test_membership_and_orientation_refuse(self):
        a=np.array([[[0,3]]]);s=np.array([[[-1,1]]])
        with self.assertRaises(ValueError):transport(a,s,np.array([[[0,2]]]),s)
        with self.assertRaises(ValueError):transport(a,s,a[...,::-1],s)
    def test_duplicate_refused(self):
        a=np.array([[[0,0]]]);s=np.ones_like(a)
        with self.assertRaises(ValueError):transport(a,s,a,s)

    def test_all_small_permutations_and_payload_contraction(self):
        from itertools import permutations
        from fractions import Fraction as F
        count=0
        for k in range(1,7):
            a=np.arange(k).reshape(1,1,k);s=2*(a%2)-1
            w=[F(i+1,k*(k+1)//2) for i in range(k)]
            v=[F(i*i-2,7) for i in range(k)]
            for order in permutations(range(k)):
                b=a[...,list(order)];t=s[...,list(order)]
                p,q=transport(a,s,b,t);p=p.ravel();q=q.ravel()
                self.assertTrue(np.array_equal(q[p],np.arange(k)))
                self.assertTrue(np.array_equal(p[q],np.arange(k)))
                wb=[w[j] for j in order];vb=[v[j] for j in order]
                self.assertEqual([wb[j] for j in p],w)
                self.assertEqual([vb[j] for j in p],v)
                self.assertEqual(sum(x*y for x,y in zip(w,v)),sum(x*y for x,y in zip(wb,vb)))
                count+=1
        self.assertEqual(count,873)

    def test_transport_does_not_prove_weight_or_value_equivalence(self):
        from itertools import product
        from fractions import Fraction as F
        d=F(13,2**25);wL=[F(1,2),F(1,2)];wF=[F(1,2)-d/4,F(1,2)+d/4]
        v=[F(1),F(0)]
        self.assertNotEqual(sum(x*y for x,y in zip(wL,v)),sum(x*y for x,y in zip(wF,v)))
        count=0
        for l0,l1,f0,f1 in product(range(-2,3),repeat=4):
            vl=[F(l0,7),F(l1,7)];vf=[F(f0,9),F(f1,9)]
            residual=sum(wF[j]*vf[j]-wL[j]*vl[j] for j in range(2))
            split=sum(wF[j]*(vf[j]-vl[j])+(wF[j]-wL[j])*vl[j] for j in range(2))
            bound=sum(abs(wF[j])*abs(vf[j]-vl[j])+abs(wF[j]-wL[j])*abs(vl[j]) for j in range(2))
            self.assertEqual(residual,split)
            self.assertLessEqual(abs(residual),bound)
            count+=1
        self.assertEqual(count,625)
