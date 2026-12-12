import unittest
from scripts.x369_matched_dense_summary import join
class Summary(unittest.TestCase):
    def test_missing(self):
        s=join([],"d",[25,50],32)
        self.assertEqual(len(s["trajectories"]),12)
        self.assertFalse(s["complete"])
        self.assertEqual(s["trajectories"][0]["missing_steps"],[25,50])
        self.assertEqual(s["paired_comparisons"],[])
