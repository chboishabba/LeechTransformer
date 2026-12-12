import unittest,itertools
from fractions import Fraction as Q
from scripts.x369_r4_composite_exact import *
from scripts.x369_r4_interval_certificate import point
class Composite(unittest.TestCase):
    def test_signed_triads_and_dynamic_gate(self):
        triads=list(itertools.product((-1,0,1),repeat=3))
        for x,h in itertools.product(triads,repeat=2):
            X=x+(2,0,-1);H=h+(1,2,0)
            for g in GEOMETRIES:
                baseline=metric(X,H,(1,1),g,(True,False))
                for mask in itertools.product((-1,1),repeat=2):
                    self.assertEqual(metric(X,H,mask,g,(True,False)),baseline)
    def test_score_separation(self):
        r=separating_example()
        self.assertEqual(r["coherent_metric"],r["mixed_metric"])
        self.assertEqual(r["coherent_scores"],(0,1))
        self.assertEqual(r["mixed_scores"],(0,-1))
        self.assertTrue(route_certificate(r["coherent_scores"],[1],[point(0)]*2)["ordered"])
        self.assertFalse(route_certificate(r["coherent_scores"],[0],[point(0)]*2)["membership"])
    def test_unary_cancel(self):
        x=(1,2,3);h=((0,1,2),(3,2,1))
        g=GEOMETRIES[1]
        a=relative_scores(x,h,(0,)*6,(0,0,0,1,2,3),(0,0),g)
        b=relative_scores(x,h,(5,6,7,0,0,0),(7,8,9,1,2,3),(0,0),g)
        self.assertEqual(a,b)
