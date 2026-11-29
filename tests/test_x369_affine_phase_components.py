import unittest
from fractions import Fraction as Q
from scripts.x369_affine_phase_components import affine_split,triad_perm
class AffinePhase(unittest.TestCase):
    def test_exact(self):
        w=[[1,2,3],[4,5,6],[7,8,10]];b=[1,2,4];p=triad_perm(3)
        a,r=affine_split(w,b,p,p)
        e,eb=a["equivariant"];d,db=a["residual"]
        self.assertEqual([[x+y for x,y in zip(u,v)] for u,v in zip(e,d)],w)
        self.assertEqual([x+y for x,y in zip(eb,db)],b)
        self.assertEqual(Q(r["weight_energy"]),Q(r["equivariant_energy"])+Q(r["residual_energy"]))
        self.assertEqual(r["residual_energy"],r["phase_null_energy"])
        self.assertFalse(r["null_degenerate"])
    def test_label_orbit_fixed_point(self):
        a,r=affine_split([[1,2,3],[4,5,6],[7,8,9],[1,0,2]],None,(1,2,0,3),(1,2,0))
        self.assertEqual(a["equivariant"][0][3],[Q(1)]*3)
    def test_invalid(self):
        with self.assertRaisesRegex(ValueError,"permutation"):affine_split([[1,2],[3,4]],None,(1,0),(0,1))
