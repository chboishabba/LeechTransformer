import unittest,torch
from models.history_orbit_moe import HistoryOrbitMoE
from scripts.x369_ordinary_r4_causal import composite_features
from scripts.x369_r4_stored_site import snapshot
class StoredSite(unittest.TestCase):
    def test_reopen(self):
        torch.manual_seed(41)
        m=HistoryOrbitMoE(6,3,2,12,route_geometry="c2_c3_mixed_null_residual").eval()
        x=torch.randn(1,6);h=torch.randn(1,3,6)
        with torch.no_grad():
            r=snapshot(m,x,h,m.step(x,h),0,composite_features)
        self.assertTrue(r["native_route_reopened"])
        self.assertEqual(len(r["entries"][0]["histories"]),3)
        self.assertFalse(r["independent_fp_enclosure"])
