import unittest
from scripts.x369_p0_cadence import milestones
class Cadence(unittest.TestCase):
    def test_fixed(self):
        self.assertEqual(milestones([2,4,6,8,10,12],5),[0,10,12])
        self.assertEqual(milestones([2,4],1),[0,2,4])
        with self.assertRaises(ValueError):milestones([2],0)
