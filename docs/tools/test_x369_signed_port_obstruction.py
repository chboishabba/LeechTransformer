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
