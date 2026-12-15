import unittest
from scripts.x369_p0_stability import make_spec
class Stability(unittest.TestCase):
    def test_new_budget(self):
        s=dict(learning_rate=.0003,source_head="old",seed=41,mode="student",lambda_geo=.01)
        a=make_spec(s,{"sha256":"donor"},None,{"sha256":"train"},{"sha256":"dev"},
                    {"sha256":"tok"},.1,"all_active",100,2)
        self.assertAlmostEqual(a["learning_rate"],.00003)
        self.assertEqual(a["source_head"],"old")
        self.assertEqual(a["initialization"],"warm")
        self.assertEqual(s["learning_rate"],.0003)
        with self.assertRaises(ValueError):
            make_spec(s,{},None,{"sha256":"same"},{"sha256":"same"},{},.1,"all_active",100,2)
