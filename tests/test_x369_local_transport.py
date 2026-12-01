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


    def test_local_cache_exact_and_signed_zero_miss(self):
        from scripts.x369_adaptive_forward import RetainedLocalTransport
        m=HistoryOrbitMoE(d_model=24,num_experts=2,top_k=2,route_geometry="c2_invariant").eval()
        x=torch.zeros(2,24);h=torch.ones_like(x)
        with torch.no_grad():
            cache=RetainedLocalTransport(m)
            with cache.attach(capture=True):a=m.local_transport(0,x,h)
            with cache.attach():b=m.local_transport(0,x.clone(),h.clone())
            self.assertEqual(cache.hits,1)
            self.assertTrue(all(torch.equal(v.contiguous().view(torch.uint8),w.contiguous().view(torch.uint8)) for v,w in zip(a,b)))
            x[0,0]=-0.
            with cache.attach():b=m.local_transport(0,x,h)
            self.assertEqual(cache.misses,1)
            self.assertNotIn("local_transport",m.__dict__)
