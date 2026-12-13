"""CPU-only controls for offline route classification."""
import unittest
import numpy as np
from x369_offline_route_audit import classify,summarize
class RouteAudit(unittest.TestCase):
    def test_order_vs_membership_and_aligned_sign(self):
        a=np.array([[[0,1],[0,1],[0,1],[0,1]]])
        b=np.array([[[1,0],[0,2],[1,0],[0,1]]])
        s=np.array([[[1,-1],[1,-1],[1,-1],[1,-1]]])
        t=np.array([[[-1,1],[1,-1],[1,-1],[1,-1]]])
        q=classify(a,b,s,t)
        self.assertEqual(q["order_only"].tolist(),[[True,False,True,False]])
        self.assertEqual(q["selection_changed"].tolist(),[[False,True,False,False]])
        self.assertEqual(q["aligned_sign_changed_on_same_set"].tolist(),[[False,False,True,False]])
    def test_first_layer_and_counts(self):
        a=np.array([[[0,1]]]);b=a[...,::-1].copy();s=np.ones_like(a)
        q=summarize(dict(ids_0=a,fixed_ids_0=b,signs_0=s,fixed_signs_0=s,
                         ids_1=a,fixed_ids_1=b,signs_1=s,fixed_signs_1=s),[77])
        self.assertEqual(q["totals"]["order_only"],2)
        self.assertEqual(q["first_by_batch_row"][0]["layer"],0)
        self.assertEqual(q["first_by_batch_row"][0]["corpus_row"],77)
        self.assertTrue(q["literal_fixed_slot_signs_exact"])
    def test_duplicate_ids_refused(self):
        a=np.array([[[0,0]]]);s=np.ones_like(a)
        with self.assertRaises(ValueError):classify(a,a,s,s)
