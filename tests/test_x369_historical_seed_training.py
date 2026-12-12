import unittest
import sympy as S
from scripts.x369_historical_seed_training import inverse_seed
class SeedInverse(unittest.TestCase):
    def test_exact_and_refuse(self):
        B=S.Matrix([[1,1],[2,2],[3,3],[4,-4],[5,-5],[6,-6]])
        m,d=inverse_seed(B,1,1)
        self.assertEqual(m,S.Matrix([1,2,3]))
        self.assertEqual(d,S.Matrix([4,5,6]))
        B[0,1]=0
        with self.assertRaisesRegex(ValueError,"mean branch parity"):inverse_seed(B,1,1)
    def test_multiple_experts(self):
        B=S.Matrix([[1,1,2,2],[0,0,0,0],[0,0,0,0],
                    [3,-3,4,-4],[0,0,0,0],[0,0,0,0]])
        m,d=inverse_seed(B,2,1)
        self.assertEqual(list(m[0,:]),[1,2])
        self.assertEqual(list(d[0,:]),[3,4])
