import unittest
import torch
from models.model import LeechConfig,LeechGPT
from models.x369_fair_c3_residual import R4_GEOMETRIES,clone_c2_with_zero_c3_residual
from scripts.x369_ordinary_r4 import freeze,frozen_hash,probe,probe_hash
class OrdinaryR4(unittest.TestCase):
    def test_equal_initial_function_and_frozen_source(self):
        source=LeechGPT(LeechConfig(vocab_size=32,d_model=24,n_heads=1,n_layers=1,
              block_size=8,moe_experts=2,moe_route_geometry="c2_invariant",
              moe_guarded_ffn=True)).eval()
        import numpy as np
        x=np.array([[1,2,3]],dtype=np.int64)
        h=probe_hash(probe(source,x,"cpu"))
        for g in R4_GEOMETRIES:
            m=clone_c2_with_zero_c3_residual(source,g)
            self.assertEqual(probe_hash(probe(m,x,"cpu")),h)
            ps=freeze(m);before=frozen_hash(m)
            self.assertEqual(sum(p.numel() for p in ps.values()),48)
            with torch.no_grad():
                for p in ps.values():p.fill_(1.)
            self.assertEqual(frozen_hash(m),before)
