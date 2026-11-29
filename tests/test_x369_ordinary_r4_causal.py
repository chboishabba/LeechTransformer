import unittest
import torch,numpy as np
from models.model import LeechConfig,LeechGPT
from models.x369_fair_c3_residual import clone_c2_with_zero_c3_residual
from scripts.x369_ordinary_r4_causal import local_audit
class OrdinaryCausal(unittest.TestCase):
    def test_local_scope(self):
        source=LeechGPT(LeechConfig(vocab_size=32,d_model=24,n_heads=1,n_layers=1,
              block_size=8,moe_experts=2,moe_route_geometry="c2_invariant",
              moe_guarded_ffn=True)).eval()
        m=clone_c2_with_zero_c3_residual(source,"c2_c3_residual")
        stats=local_audit(m,np.array([[1,2,3]]),0,41,"cpu")
        self.assertEqual(len(stats),3)
        self.assertTrue(all(s["states"]==3 for s in stats.values()))
        self.assertIsNone(getattr(m.blocks[0].moe,"route_probe_action",None))
