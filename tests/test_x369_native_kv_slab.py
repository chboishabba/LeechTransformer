import unittest
import torch
from models.model import LeechConfig,LeechGPT
from scripts.x369_geometric_learning import kwargs
from scripts.x369_native_kv_slab import NativeKVAppend,probe_stream

class NativeKVSlab(unittest.TestCase):
    def test_exact_append_and_stale_boundary(self):
        with torch.no_grad():
            owner=NativeKVAppend(5)
            x=torch.randn(1,2,2,24);v=torch.randn_like(x)
            p=owner.append(x,v,None)
            y=torch.randn(1,2,1,24);w=torch.randn_like(y)
            q=owner.append(y,w,p)
            self.assertTrue(torch.equal(q[0],torch.cat((x,y),2)))
            self.assertTrue(torch.equal(q[1],torch.cat((v,w),2)))
            with self.assertRaises(ValueError):owner.append(y,w,p)
            z=owner.append(y,w,None)
            self.assertTrue(torch.equal(z[0],y))
            self.assertEqual(owner.receipt()["allocations"],1)
    def test_actual_source_probe(self):
        m=LeechGPT(LeechConfig(vocab_size=16,d_model=48,n_heads=2,n_layers=2,block_size=8,
            dropout=0.,moe_experts=2,moe_top_k=2,moe_expert_width=12,moe_route_geometry="c2_c3_residual")).eval()
        q=probe_stream(m,[1,2,3,4,5,6,7],4,-1,kwargs(m),"cpu",3)
        self.assertEqual(q["selected"]["ids"],q["reference"]["ids"])
        self.assertTrue(all(not hasattr(b.attn,"_native_kv_append_owner") for b in m.blocks))
        self.assertGreater(sum(r["avoided_prefix_concat_payload_bytes"] for r in q["native_slab"]),0)
        self.assertFalse(q["universal_equivalence_certified"])
