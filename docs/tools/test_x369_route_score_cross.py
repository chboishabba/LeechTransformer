import unittest
import numpy as np
from x369_route_score_cross import score_row,classify_matrix
class ScoreCross(unittest.TestCase):
    def row(self,s,ids):
        return score_row(np.array(s,np.float32),np.array(ids,np.int64),np.array([.5,.5],np.float32))
    def test_tie_and_cutoff(self):
        a=self.row([1.,0.,-1.,1.],[0,3])
        self.assertTrue(a["exact_0_3_tie"]);self.assertEqual(a["internal_gap"],0.)
        self.assertEqual(a["cutoff_gap"],1.);self.assertEqual(a["fp32_bits"][0],"3f800000")
    def test_one_ulp_strict_reverse(self):
        x=np.nextafter(np.float32(1),np.float32(2))
        a=self.row([x,0.,-1.,1.],[0,3]);b=self.row([1.,0.,-1.,x],[3,0])
        self.assertGreater(a["gap_0_minus_3"],0);self.assertLess(b["gap_0_minus_3"],0)
        q=classify_matrix(dict(literal_state=dict(literal_features=a,prepared_features=a),
            factored_state=dict(literal_features=b,prepared_features=b)))
        self.assertTrue(q["state_switch_literal_features"]);self.assertFalse(q["feature_switch_literal_state"])
        self.assertTrue(q["all_selected_sets_equal"]);self.assertFalse(q["any_exact_tie"])
    def test_impossible_selection_refused(self):
        with self.assertRaises(ValueError):self.row([2.,0.,-1.,1.],[3,0])
