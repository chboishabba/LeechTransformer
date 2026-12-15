import unittest
from fractions import Fraction as Q
from scripts.x369_route_capacity_exact import *
class Capacity(unittest.TestCase):
    def test_source_counts(self):
        self.assertEqual([(structural_columns(384,g)[0],len(structural_columns(384,g)[1])) for g in GEOMETRIES],
                         [(768,384),(768,384),(576,384),(768,512),(384,240)])
    def test_bidi(self):
        rows=[[1,2,3],[2,4,6],[0,1,1]]
        c=basis(rows);self.assertEqual(c["rank"],2)
        w=[3,4,5];v=transport(w,c)
        self.assertEqual([sum(x*y for x,y in zip(r,w)) for r in rows],
                         [sum(r[p]*t for p,t in zip(c["pivots"],v)) for r in rows])
        a=matched_designs({"a":rows,"b":[[1,2],[2,4]]})
        self.assertEqual(a["rank"],1)
        self.assertFalse(a["arms"]["a"]["all_old_heads_representable"])
    def test_unary_refusal(self):
        with self.assertRaisesRegex(ValueError,"unary"):
            design([[[0]*6,[1,0,0,0,0,0]]],3,"c2_invariant")
