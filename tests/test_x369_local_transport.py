import unittest
import torch
from models.history_orbit_moe import HistoryOrbitMoE

class LocalTransport(unittest.TestCase):
    def test_actual_selected_and_source_ports(self):
        torch.manual_seed(43)
        for route in ("raw","c2_invariant","c2_c3_residual"):
            m=HistoryOrbitMoE(d_model=24,num_experts=4,top_k=2,route_geometry=route).eval()
            for zero in (False,True):
                x=torch.zeros(3,24) if zero else torch.randn(3,24)
                h=torch.zeros(3,4,24) if zero else torch.randn(3,4,24)
                with torch.no_grad():
                    y,h1,ids,sgn,w=m.step(x,h)
                    rows=torch.arange(3)[:,None]
                    z,h2,s2=m.execute_selected(x,ids,h[rows,ids],w)
                    for a,b in ((y,z),(h1[rows,ids],h2),(sgn,s2)):
                        self.assertTrue(torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)))
                    inactive=torch.ones(3,4,dtype=torch.bool);inactive[rows,ids]=False
                    self.assertTrue(torch.equal(h[inactive],h1[inactive]))
