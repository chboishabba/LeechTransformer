import unittest,torch
from models.history_orbit_moe import HistoryOrbitMoE
from scripts.x369_language_fixed_route import compare
class FixedRoute(unittest.TestCase):
    def test_selected_baseline(self):
        torch.manual_seed(41)
        m=HistoryOrbitMoE(6,3,2,12,route_geometry="c2_invariant").eval()
        x=torch.randn(2,6);h=torch.randn(2,3,6)
        with torch.no_grad():base=m.step(x,h,train_sign=False)
        r=compare(m,x,h,base,41)
        self.assertTrue(r["baseline_reopened"])
        for k in ("geometry","nuisance"):
            self.assertTrue(r[k]["inactive_histories_retained"])
            self.assertLess(r[k]["symmetric_difference_patch_error"],1e-5)
