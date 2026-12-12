import unittest
import torch
from models.history_orbit_moe import HistoryOrbitMoE
from scripts.x369_matched_route_residual import RelativeResidual,attach,zero_parity
class Residual(unittest.TestCase):
    def test_zero_parity_and_grad(self):
        torch.manual_seed(41)
        m=HistoryOrbitMoE(24,3,2,48,route_geometry="c2_invariant").eval()
        for p in m.parameters():p.requires_grad_(False)
        x=torch.randn(2,24);h=torch.randn(2,3,24)
        for g,cols in (("c2_invariant",[24,25]),("c2c3_wave",[24,25]),
                       ("punctured9_wave_matched",[1,2]),("e8_root_invariant",[1,2])):
            a=RelativeResidual(24,g,cols,dtype=x.dtype)
            self.assertTrue(zero_parity(m,a,x,h))
            with attach(m,a):
                ids,w=m.select_source_experts(x,h)
                w[:,0].sum().backward()
            self.assertIsNotNone(a.weight.grad)
            self.assertTrue(torch.isfinite(a.weight.grad).all())
        self.assertNotIn("select_source_experts",m.__dict__)
