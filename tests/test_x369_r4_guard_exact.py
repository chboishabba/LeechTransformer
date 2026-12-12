import unittest
from fractions import Fraction as Q
from scripts.x369_r4_guard_exact import *
class Guards(unittest.TestCase):
    def test_gate_equality_and_ambiguity(self):
        a,g=gate_from_q([point(1),point(1)],[True,False],[point(0)]*2)
        self.assertEqual(a,[1,-1])
        a,g=gate_from_q([point(1),point(1)],[True,False],[Interval(-1,1),point(0)])
        self.assertEqual(a,[None,-1])
    def test_orientation(self):
        self.assertEqual(orientation([point(0),point(-2)],[point(1)],[point(0)]*3,point(0))[0],-1)
        self.assertIsNone(orientation([Interval(-1,1),point(-2)],[point(1)],[point(0)]*3,point(0))[0])
    def test_cap(self):
        self.assertEqual(cap_branch([point(3),point(4)],5)[0],"unchanged")
        self.assertEqual(cap_branch([point(3),point(4)],4)[0],"clipped")
        self.assertIsNone(cap_branch([Interval(2,4),point(4)],5)[0])
    def test_route(self):
        x=list(map(point,[1,0,0,1,0,0]))
        h=[list(map(point,v)) for v in ((1,0,0,0,0,0),(0,1,0,0,0,0))]
        w0=[point(0)]*12;w1=list(map(point,[0]*6+[1,0,0,0,0,0]))
        args=(x,h,w0,w1,[point(0)]*2,"c2_c3_residual",[],[])
        # Internal coherent turn maps e0/e1 to zero on the self channel:
        # a strict order cannot be proved at that tie.
        self.assertEqual(route(*args,[point(0)]*2,[0])["status"],"unresolved_route")
        args=(x,h,w0,w1,[point(2),point(0)],"c2_c3_residual",[],[])
        self.assertTrue(route(*args,[point(0)]*2,[0])["ordered"])
